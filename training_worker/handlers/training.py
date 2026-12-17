"""Training handler for the queue runner.

Runs ``training_worker.py`` (Ultralytics YOLO fine-tune) as a child process,
exactly as the legacy poller did, but with private scratch files and the
:class:`RunContext` for progress, epoch metrics and cancellation. The script
already reads its dataset from blob and publishes ``best.pt`` itself, so the
handler only supervises it.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from cvf_core.domain.training_errors import classify_training_error
from cvf_core.domain.training_results import (
    LIVE_POINTS,
    MAX_DOCUMENT_BYTES,
    MAX_EPOCH_POINTS,
    MAX_PREDICTION_BYTES,
    SAMPLE_PREDICTIONS,
    downsample,
    parse_result_document,
)
from cvf_core.worker.children import child_command
from cvf_core.worker.events import legacy_sink
from cvf_core.worker.runner import Cancelled, NonRetryable, RunContext
from training_worker import predictions
from training_worker import training_service as legacy

KILL_GRACE_SECONDS = 15
POLL_SECONDS = 1.0
RESULTS_MANIFEST = "results.json"
# How long the training process may stay once it has written a completed result (it still draws the sample predictions).
AFTER_RESULT_SECONDS = 180
JPEG_SIGNATURE = b"\xff\xd8\xff"


def run_training(ctx: RunContext) -> dict:
    legacy.EVENT_SINK = legacy_sink(ctx.emit, "training")
    try:
        return _run_training(ctx)
    finally:
        legacy.EVENT_SINK = None


def _run_training(ctx: RunContext) -> dict:
    request = dict(ctx.request)
    run_id = str(request["run_id"])
    tenant_id = request.get("tenant_id")

    with tempfile.TemporaryDirectory(prefix=f"train-{run_id}-") as scratch:
        scratch_dir = Path(scratch)
        request_file = scratch_dir / "request.json"
        result_file = scratch_dir / "result.json"
        log_file = scratch_dir / "worker.log.jsonl"

        ctx.report("preparing", 0.0)
        ctx.check_cancel()
        data_dir, label_count = prepare_training_data(request, scratch_dir, ctx)
        request["local_data_dir"] = str(data_dir)
        _fetch_source_video(request, scratch_dir, run_id)
        # The training process touches no storage: it leaves the best weights here and this handler uploads them.
        model_out = scratch_dir / "model-out"
        request["local_model_dir"] = str(model_out)
        request_file.write_text(json.dumps(request), encoding="utf-8")
        ctx.emit({
            "scope": "training", "type": "log", "level": "info", "event": "training.prepared",
            "message": f"Prepared {label_count} labelled frames; rebuilding images from the source video.",
        })

        ctx.report("training", 0.0)
        ctx.check_cancel()
        process = subprocess.Popen(
            child_command("training_worker.train_yolo", legacy.WORKER_SCRIPT, str(request_file), str(result_file), str(log_file)),
            start_new_session=os.name != "nt",
        )
        tail_state = {"offset": 0, "seq": 0}
        metrics: list[dict] = []
        percent = 0.0
        stop_at = None
        try:
            while process.poll() is None:
                if ctx.cancelled:
                    legacy._terminate_worker(process)
                    raise Cancelled()
                percent = _consume_log(ctx, run_id, log_file, tenant_id, tail_state, metrics, percent)
                if stop_at is None and _read_result(result_file).get("status") == "completed":
                    stop_at = time.monotonic() + AFTER_RESULT_SECONDS
                if stop_at is not None and time.monotonic() >= stop_at:
                    print(f"[training {run_id}] the training process stayed after its result and was stopped", flush=True)
                    _kill(process)
                    break
                time.sleep(POLL_SECONDS)
            _consume_log(ctx, run_id, log_file, tenant_id, tail_state, metrics, percent)
        finally:
            if process.poll() is None:
                _kill(process)

        if ctx.cancelled:
            raise Cancelled()
        result = _read_result(result_file)
        status = result.get("status")
        if status == "cancelled":
            raise Cancelled()
        if status == "completed" or (status is None and process.returncode == 0):
            _publish_weights(request, run_id, result)
            uploaded = _publish_results(request, run_id, model_out)
            return {
                "modelPath": result.get("modelPath"),
                "metrics": downsample(metrics, LIVE_POINTS, 20),
                "metrics_final": result.get("metrics"),
                "results": uploaded,
            }
        # The raw error may hold paths or internals: log it here, send only a
        # categorised message to the API.
        raw_error = str(result.get("error") or f"training worker exited with code {process.returncode}")
        print(f"[training {run_id}] failed: {raw_error}", flush=True)
        raise NonRetryable(classify_training_error(raw_error))


NO_LABELS = (
    "The dataset has no usable labels after review overrides - every annotated frame was excluded or "
    "had all of its objects deleted. Restore frames in Review before training."
)


def prepare_training_data(request: dict, scratch_dir: Path, ctx: RunContext) -> tuple[Path, int]:
    """Build the training data from the published version: its final labels, its classes and its own split.

    Returns the prepared directory and the number of label files. Raises :class:`NonRetryable` when the version
    has no labels. (Runs queued before versions existed carry no ``version_prefix``; they train on the draft, as before.)
    """
    from cvf_core.blob import StagingArea
    from cvf_core.domain import training_prep
    from cvf_core.settings import load_worker_settings

    settings = load_worker_settings()
    if not request.get("version_prefix"):
        return _prepare_from_draft(request, scratch_dir, ctx, settings)
    container = request.get("version_container") or settings.blob.dataset_version_container
    version_dir = scratch_dir / "version"
    client = legacy_blob_client()
    prefix = str(request["version_prefix"])
    # The version is read the way the workload declaration grants it: the two files by name and the labels folder
    # as a listing, never the whole prefix (a run on a user's machine may not list it).
    staged = StagingArea(client, settings).stage_prefix(container, f"{prefix}labels/", version_dir / "labels")
    version_dir.mkdir(parents=True, exist_ok=True)
    for name in ("objects.json", "split.json"):
        if client.get_size(container, f"{prefix}{name}") is not None:
            client.download(container, f"{prefix}{name}", version_dir / name)
            staged += 1
    if staged == 0:
        raise NonRetryable("The version has no files to train on.")
    ctx.report("preparing", 3.0)
    ctx.check_cancel()
    data_dir = scratch_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    label_count = training_prep.copy_version_labels(version_dir, data_dir)
    if label_count == 0:
        raise NonRetryable(NO_LABELS)
    training_prep.write_training_data_yaml(data_dir, version_dir)
    ctx.report("preparing", 5.0)
    return data_dir, label_count


def _prepare_from_draft(request: dict, scratch_dir: Path, ctx: RunContext, settings) -> tuple[Path, int]:
    from cvf_core.blob import StagingArea, keys
    from cvf_core.domain import training_prep

    container = request.get("dataset_container") or settings.blob.dataset_container
    dataset_dir = scratch_dir / "dataset"
    staged = StagingArea(legacy_blob_client(), settings).stage_prefix(
        container, keys.dataset_prefix(str(request["dataset_job_id"])), dataset_dir
    )
    if staged == 0:
        raise NonRetryable("The job has no dataset to train on.")
    ctx.report("preparing", 3.0)
    ctx.check_cancel()
    data_dir = scratch_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    label_count, _ = training_prep.copy_dataset_labels(dataset_dir, data_dir)
    if label_count == 0:
        raise NonRetryable(NO_LABELS)
    training_prep.write_training_data_yaml(data_dir, dataset_dir)
    ctx.report("preparing", 5.0)
    return data_dir, label_count


def _fetch_source_video(request: dict, scratch_dir: Path, run_id: str) -> None:
    """Download the source video, pinned to the version the media check validated, for the training process to cut frames from."""
    source_video = request.get("source_video")
    if not source_video:
        return
    from cvf_core.blob.client import BlobModifiedError

    target = scratch_dir / "source-video-file"
    try:
        legacy_blob_client().download(
            str(source_video["container"]), str(source_video["key"]), target, etag=source_video.get("etag") or None,
        )
    except BlobModifiedError as exc:
        raise NonRetryable(classify_training_error("The source video changed after it was checked (video.modified).")) from exc
    request["source_video"] = {**source_video, "local_path": str(target)}


def _publish_weights(request: dict, run_id: str, result: dict) -> None:
    """Upload the best weights the training process left behind, to the key the run id dictates."""
    from cvf_core.blob import StagingArea, keys
    from cvf_core.settings import load_worker_settings

    weights = result.get("bestWeightsFile")
    if not weights:
        return  # an older training process published them itself
    artifact_key = keys.training_key(run_id, "models/best.pt")
    container = str(request.get("artifact_container") or request.get("data_container") or "")
    if request.get("artifact_key") != artifact_key or not container:
        raise NonRetryable("The training result does not match this run.")
    StagingArea(legacy_blob_client(), load_worker_settings()).publish_file(container, artifact_key, Path(str(weights)))


def legacy_blob_client():
    from cvf_core.worker import job_io as tracking_service

    return tracking_service._blob_client()


def _publish_results(request: dict, run_id: str, out_dir: Path) -> list[str]:
    """Upload the result documents the training process listed in its manifest; return the types uploaded.

    The manifest and the documents are data from the training process (on a user's machine, from anyone):
    each file is read from ``out_dir`` only, checked by core's ``parse_result_document`` and written to the
    key the run id and the type dictate. The images the sample predictions list are uploaded before their document.
    A document that fails any step is logged and left out; the run, whose weights are already published, is not
    failed by it.
    """
    from cvf_core.blob import StagingArea, keys
    from cvf_core.domain.training_contract import load_training_contract
    from cvf_core.settings import load_worker_settings

    uploaded: list[str] = []
    try:
        try:
            listed = json.loads((out_dir / RESULTS_MANIFEST).read_text(encoding="utf-8")).get("documents", [])
        except (OSError, ValueError, AttributeError):
            return []
        container = str(request.get("artifact_container") or request.get("data_container") or "")
        if not container or not isinstance(listed, list):
            return []
        contract = load_training_contract()
        staging = StagingArea(legacy_blob_client(), load_worker_settings())
        for entry in listed:
            doc_type = entry.get("type") if isinstance(entry, dict) else None
            name = entry.get("file") if isinstance(entry, dict) else None
            try:
                if not isinstance(doc_type, str) or not isinstance(name, str) or Path(name).name != name or doc_type in uploaded:
                    raise ValueError("the manifest entry is not usable")
                path = out_dir / name
                if path.is_symlink():
                    raise ValueError("the document is a symlink")
                if path.stat().st_size > MAX_DOCUMENT_BYTES:
                    raise ValueError("the document is too large")
                document = parse_result_document(contract, doc_type, path.read_bytes())
                if document is None:
                    raise ValueError("the document does not fit its type")
                if doc_type == SAMPLE_PREDICTIONS:
                    _publish_predictions(staging, container, run_id, out_dir, document)
                staging.publish_file(container, keys.training_results_key(run_id, doc_type), path)
            except Exception as exc:  # noqa: BLE001 - a result document never fails a run whose weights are published
                print(f"[training {run_id}] result document {str(doc_type)[:40]!r} left out: {type(exc).__name__}", flush=True)
                continue
            uploaded.append(doc_type)
    except Exception as exc:  # noqa: BLE001 - a result document never fails a run whose weights are published
        print(f"[training {run_id}] result documents left out: {type(exc).__name__}", flush=True)
    return uploaded


def _publish_predictions(staging, container: str, run_id: str, out_dir: Path, document: dict) -> None:
    """Upload the images a parsed sample-predictions document lists, or none of them if any is not acceptable.

    Each must be a regular JPEG file within the size cap, inside ``out_dir/predictions`` itself (no link leads
    elsewhere); its key comes from the run id and its number.
    """
    from cvf_core.blob import keys

    folder = out_dir.resolve() / predictions.FOLDER
    images: list[tuple[str, Path]] = []
    for item in document["items"]:
        path = out_dir / predictions.FOLDER / item["file"]
        if path.is_symlink() or path.resolve() != folder / item["file"] or not path.is_file():
            raise ValueError("a prediction image is missing or is a link")
        if path.stat().st_size > MAX_PREDICTION_BYTES:
            raise ValueError("a prediction image is too large")
        with path.open("rb") as stream:
            if stream.read(len(JPEG_SIGNATURE)) != JPEG_SIGNATURE:
                raise ValueError("a prediction image is not a JPEG")
        images.append((keys.training_prediction_key(run_id, item["index"]), path))
    for key, path in images:
        staging.publish_file(container, key, path)


def _live_points(metrics: list[dict]) -> list[dict]:
    """The points a heartbeat carries: at most ``LIVE_POINTS`` of them, each in the shortest form.

    The API keeps heartbeat details only up to 24,000 bytes and the design budgets 15,000 for these points, so a
    live point has 4 decimals and leaves out the legacy ``boxLoss`` (it repeats ``trainBoxLoss``, and the final
    result still carries it). The documents keep the full values.
    """
    return [
        {k: round(v, 4) if isinstance(v, float) else v for k, v in point.items() if k != "boxLoss"}
        for point in downsample(metrics, LIVE_POINTS, 20)
    ]


def _consume_log(ctx, run_id, log_file, tenant_id, tail_state, metrics, percent) -> float:
    """Forward new log lines to NATS, collect each epoch's metrics, report progress."""
    legacy._tail_training_log(run_id, log_file, tenant_id, tail_state)
    # Re-read the structured records once more for progress/metrics. The tail
    # helper advances its own offset, so track a separate one here.
    offset = tail_state.setdefault("report_offset", 0)
    try:
        with log_file.open("r", encoding="utf-8") as stream:
            stream.seek(offset)
            for raw in stream:
                if not raw.endswith("\n"):
                    break
                offset += len(raw.encode("utf-8"))
                try:
                    record = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                value = record.get("percent")
                if isinstance(value, (int, float)):
                    percent = max(percent, float(value))
                point = record.get("epochMetrics")
                if isinstance(point, dict) and isinstance(point.get("epoch"), int):
                    if not metrics or metrics[-1]["epoch"] < point["epoch"]:
                        metrics.append(point)
                        del metrics[:-MAX_EPOCH_POINTS]
        tail_state["report_offset"] = offset
    except OSError:
        pass
    ctx.report("training", min(percent, 99.0), details={"metrics": _live_points(metrics)})
    return percent


def _read_result(result_file: Path) -> dict:
    try:
        return json.loads(result_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _kill(process: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(KILL_GRACE_SECONDS)
    except Exception:  # noqa: BLE001 - best effort
        pass
