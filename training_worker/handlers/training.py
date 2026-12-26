"""Training handler for the queue runner.

Picks the family's runner from the worker's own training contract, stages the dataset view the family
trains on, starts the runner as a child process with private scratch files and the :class:`RunContext`
for progress, epoch metrics and cancellation, and uploads what it leaves behind. The Ultralytics runner
(``train_yolo.py``) starts exactly as it always has; an external runner starts with no credentials and
gets a ready dataset and a request of local paths only. Everything a runner writes (events, result,
manifest, documents, weights) is untrusted data: it goes through core's runner-protocol parsers and
stays inside the run's output folder.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from cvf_core.domain.catalog import load_catalog
from cvf_core.domain.class_labels import safe_class_label
from cvf_core.domain.model_package import (
    MANIFEST_FILE,
    MAX_METRICS,
    PACKAGE_DIR,
    FileEntry,
    build_manifest,
    model_class_names,
    sha256_file,
)
from cvf_core.domain.runner_protocol import (
    MAX_EVENT_LINE_BYTES,
    external_request,
    parse_event_line,
    parse_manifest,
    parse_result,
)
from cvf_core.domain.training_contract import (
    DEFAULT_FAMILY,
    load_training_contract,
    resolve_parameters,
    validate_parameters,
)
from cvf_core.domain.training_errors import classify_training_error
from cvf_core.domain.training_results import (
    CROP_SUMMARY,
    LEGACY_BOX_LOSS,
    LIVE_POINTS,
    MAX_DOCUMENT_BYTES,
    MAX_EPOCH_POINTS,
    MAX_PREDICTION_BYTES,
    SAMPLE_PREDICTIONS,
    crop_summary_document,
    downsample,
    parse_result_document,
)
from cvf_core.downloads import DownloadRefused, DownloadTransportError, ensure_file, file_sha256
from cvf_core.worker.envconfig import child_env, env_str
from cvf_core.worker.events import legacy_sink
from cvf_core.worker.runner import Cancelled, NonRetryable, RunContext
from training_worker import predictions, sandbox
from training_worker import training_service as legacy
from training_worker.checkpoint import unsafe_checkpoint
from training_worker.runners import UnsupportedFamilyError, resolve_family
from training_worker.train_yolo import MODEL_NOT_AVAILABLE

KILL_GRACE_SECONDS = 15
POLL_SECONDS = 1.0
RESULTS_MANIFEST = "results.json"
# Result documents only this worker writes, from what it measured itself: a runner's manifest entry of these types is never used.
HANDLER_DOCUMENT_TYPES = frozenset({CROP_SUMMARY})
# How long the training process may stay once it has written a completed result (it still draws the sample predictions).
AFTER_RESULT_SECONDS = 180
# The most time an external runner may take before the run is stopped and failed as non-retryable.
MAX_EXTERNAL_RUN_SECONDS = 12 * 3600
JPEG_SIGNATURE = b"\xff\xd8\xff"
# The part of the API's 24,000-byte heartbeat limit the live metric points may use.
LIVE_POINTS_BYTES = 15_000
# Event lines read per poll, so a runner that floods its events file cannot starve the heartbeat.
MAX_EVENT_LINES_PER_POLL = 5000
# Events an external runner may publish per poll; the rest of its lines still count for progress and metrics.
MAX_EXTERNAL_EVENTS_PER_POLL = 50
DEFAULT_LAYOUT = "yolo-boxes"
# Where a family whose base weights come from the catalogue keeps them when the connector gives no model folder.
IMAGE_MODEL_DIR = "/opt"
RESULT_MISMATCH = "The training result does not match this run."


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

    # The family, its task, layout and runner come from this worker's own contract, never from the request, and an
    # unknown family or runner fails here, before anything is downloaded.
    contract = load_training_contract()
    try:
        plan = resolve_family(contract, str(request.get("family") or DEFAULT_FAMILY))
    except UnsupportedFamilyError as exc:
        print(f"[training {run_id}] {exc}", flush=True)
        raise NonRetryable(UNSUPPORTED_FAMILY) from exc
    runner = plan.runner
    if runner.external and not env_str("OCCIPLAB_RUN_DIR") and isinstance(request.get("source_video"), dict):
        # In the cloud the worker fetches the video itself; a path a message carries is never cut into a runner's data.
        request["source_video"] = {key: value for key, value in request["source_video"].items() if key != "local_path"}
    if runner.external:
        # Fail closed (1 of 2): an external runner never starts on a machine that cannot confine it, and nothing is downloaded first.
        status = sandbox.available(connector=bool(env_str("OCCIPLAB_RUN_DIR")))
        if not status.available:
            print(f"[training {run_id}] {status.line()}", flush=True)
            raise NonRetryable(SANDBOX_UNAVAILABLE_CONNECTOR if env_str("OCCIPLAB_RUN_DIR") else SANDBOX_UNAVAILABLE)
    request["task"] = plan.task
    metric_ids = _event_metric_ids(contract, plan.family)

    boundary = None  # Windows: the run's AppContainer, closed when the run ends
    with contextlib.ExitStack() as cleanup, tempfile.TemporaryDirectory(prefix=f"train-{run_id}-") as scratch:
        cleanup.callback(lambda: _close_boundary(boundary, run_id))
        scratch_dir = Path(scratch)
        # An external runner works inside ``scratch/runner`` only (it may write there and nowhere else) and reads ``scratch/data``;
        # the Ultralytics runner keeps its layout at the scratch root.
        work_dir = scratch_dir / "runner" if runner.external else scratch_dir
        if runner.external:
            # The worker creates everything the runner writes to, so the runner never has to (and may not) create, replace or link
            # a name in this folder: three folders, and the result and events files it may only write into.
            for name in ("model-out", "tmp", "home"):
                (work_dir / name).mkdir(parents=True, exist_ok=True)
            for name in ("result.json", "events.jsonl"):
                (work_dir / name).touch()
            # Windows: the run's own container gets its two folders now, while they are empty, so what is staged inherits the
            # access. Fail closed (2 of 3): a boundary that cannot be made means the runner is never started.
            (scratch_dir / "data").mkdir(exist_ok=True)
            try:
                boundary = sandbox.prepare_run(run_id, scratch_dir / "data", work_dir)
            except sandbox.SandboxUnavailableError as exc:
                print(f"[training {run_id}] sandbox not prepared: {exc}", flush=True)
                raise NonRetryable(SANDBOX_UNAVAILABLE_CONNECTOR if env_str("OCCIPLAB_RUN_DIR") else SANDBOX_UNAVAILABLE) from exc
        request_file = work_dir / "request.json"
        result_file = work_dir / "result.json"
        log_file = work_dir / ("events.jsonl" if runner.external else "worker.log.jsonl")

        ctx.report("preparing", 0.0)
        ctx.check_cancel()
        base_weights = _stage_base_weights(request, plan)
        # Always the staged value (None clears what a queue message carried): this path is a grant for the runner to read.
        request.pop("base_weights", None)
        if base_weights:
            request["base_weights"] = base_weights
        if plan.layout in FRAME_SIZE_LAYOUTS:
            # These views need the frame size, which the version's manifest holds but a machine run may not read:
            # the source video says the same thing, in the pixels the boxes are in.
            _fetch_source_video(request, scratch_dir, run_id)
        staged = stage_training_view(request, scratch_dir, ctx, plan.layout)
        data_dir = staged.data_dir
        request["local_data_dir"] = str(data_dir)
        if not (request.get("source_video") or {}).get("local_path"):
            _fetch_source_video(request, scratch_dir, run_id)
        crop_report = None
        if plan.layout == CLASSIFICATION_LAYOUT:
            # The pictures are cut here, by core, before either runner starts: a runner is handed ready folders and never the video.
            crop_report = _cut_classification_pictures(request, staged, ctx)
            request["images"] = "ready"
            if not runner.external:
                request["class_names"] = list(crop_report.classes)  # the Ultralytics classify run names its classes from here
                request.pop("source_video", None)  # the Ultralytics runner has nothing left to rebuild from the video
        # The training process touches no storage: it leaves the best weights here and this handler uploads them.
        model_out = work_dir / "model-out"
        request["local_model_dir"] = str(model_out)
        if runner.external:
            run_request = _prepare_external_request(request, plan, contract, staged, scratch_dir, ctx)
            ctx.emit({
                "scope": "training", "type": "log", "level": "info", "event": "training.prepared",
                "message": "Training data is ready.", "data": {"frames": staged.summary.label_files},
            })
        else:
            run_request = request
            ctx.emit({
                "scope": "training", "type": "log", "level": "info", "event": "training.prepared",
                "message": "Training data is ready.", "data": {"frames": staged.summary.label_files},
            })
        request_file.write_text(json.dumps(run_request), encoding="utf-8")

        ctx.report("training", 0.0)
        ctx.check_cancel()
        process = None
        deadline = None
        runner_output = None
        shm_before = sandbox.shm_snapshot() if runner.external and getattr(runner, "shared_memory", False) else None
        if not runner.external:
            process = subprocess.Popen(
                runner.command(request_file, result_file, log_file),
                env=runner.environment(child_env()),
                start_new_session=os.name != "nt",
            )
        tail_state = {"offset": 0, "seq": 0}
        metrics: list[dict] = []
        percent = 0.0
        stop_at = None
        try:
            if runner.external:
                # Started inside the try, so a cancel or an error right after the launcher reports still stops and cleans up.
                runner_output = (scratch_dir / "runner-output.log").open("wb")  # what the runner prints; the worker owns it
                if request.get("base_weights"):
                    # The last step before the grant: a cached file that changed since it was fetched (or was planted) is caught here.
                    _recheck_cached_weights(Path(request["base_weights"]), _pinned_sha256(request), run_id)
                process = _start_sandboxed(
                    ctx, runner, run_id, request_file, result_file, log_file, work_dir, staged.data_dir, request, runner_output, boundary
                )
                deadline = time.monotonic() + (plan.max_run_seconds or MAX_EXTERNAL_RUN_SECONDS)
            while process.poll() is None:
                if ctx.cancelled:
                    _stop(process, graceful=True)
                    raise Cancelled()
                if deadline is not None and time.monotonic() >= deadline:
                    print(f"[training {run_id}] the training run exceeded the maximum duration and was stopped", flush=True)
                    _stop(process)
                    raise NonRetryable("The training run took longer than the allowed time and was stopped.")
                percent = _consume_log(ctx, run_id, log_file, tenant_id, tail_state, metrics, percent, metric_ids, runner.external)
                if stop_at is None and _completed(result_file, model_out):
                    stop_at = time.monotonic() + AFTER_RESULT_SECONDS
                if stop_at is not None and time.monotonic() >= stop_at:
                    print(f"[training {run_id}] the training process stayed after its result and was stopped", flush=True)
                    _stop(process)
                    break
                time.sleep(POLL_SECONDS)
            _consume_log(ctx, run_id, log_file, tenant_id, tail_state, metrics, percent, metric_ids, runner.external)
        finally:
            if runner.external:
                # Always end the whole group, also when the leader exited on its own: a child it left behind must not outlive the run.
                if process is not None:
                    process.stop()
                if runner_output is not None:
                    runner_output.close()
                # Nothing the runner left in the shared memory folder may reach the next run (or be linked into its output).
                shm_clean = sandbox.shm_cleanup(shm_before)
                if not shm_clean:  # sticky: this worker runs no further external runner until it is restarted
                    sandbox.mark_unsafe("shared memory left by a runner could not be removed")
                    print(f"[training {run_id}] files the runner left in shared memory could not be removed", flush=True)
                if process is not None and process.returncode not in (0, None):
                    _log_runner_output(run_id, scratch_dir / "runner-output.log")
                if not shm_clean:
                    raise NonRetryable(RUNNER_NOT_STOPPED)  # replaces a cancel or an error: a failed cleanup is not hidden
            elif process.poll() is None:
                _stop(process)

        if ctx.cancelled:
            raise Cancelled()
        if runner.external:
            if not process.group_clean:
                print(f"[training {run_id}] a process of the runner could not be stopped", flush=True)
                raise NonRetryable(RUNNER_NOT_STOPPED)
            if getattr(process, "disk_limit_exceeded", False):
                raise NonRetryable("The model family's run wrote too much to the disk, so it was stopped.")
            # Nothing of the runner is alive now. The folder it wrote to must still hold plain files and folders only.
            _check_runner_output(work_dir, run_id)
        result = _parse_runner_result(result_file, model_out)
        status = result.status if result is not None else None
        if status == "cancelled":
            raise Cancelled()
        if status == "completed" or (status is None and process.returncode == 0):
            weights = result.best_weights_file if result is not None else None
            if weights is None and runner.external:
                raise NonRetryable(RESULT_MISMATCH)
            if runner.external:
                _check_external_weights(weights, run_id)
            weights_path = _publish_weights(request, run_id, {"bestWeightsFile": str(weights)} if weights else {}, model_out)
            uploaded = _publish_results(request, run_id, model_out)
            uploaded += _publish_handler_documents(request, run_id, _crop_summary_documents(crop_report, run_id))
            _publish_package(request, run_id, plan, contract, staged, weights_path, result, scratch_dir)
            container = str(request.get("artifact_container") or request.get("data_container") or "")
            return {
                "modelPath": f"blob://{container}/{request.get('artifact_key')}",
                "metrics": downsample(metrics, LIVE_POINTS, 20),
                "metrics_final": result.metrics if result is not None and result.metrics else None,
                "results": uploaded,
            }
        # The raw error may hold paths or internals: log it here, send only a
        # categorised message to the API.
        raw_error = (result.error if result is not None else None) or f"training worker exited with code {process.returncode}"
        print(f"[training {run_id}] failed: {raw_error}", flush=True)
        # The worker's own fixed refusal reaches the user; core's categories do not know it.
        if raw_error == MODEL_NOT_AVAILABLE:
            raise NonRetryable(MODEL_NOT_AVAILABLE)
        raise NonRetryable(classify_training_error(raw_error))


SANDBOX_UNAVAILABLE = "This model family cannot run safely on this worker, so the run did not start."
SANDBOX_UNAVAILABLE_CONNECTOR = (
    "This model family cannot run safely on this computer yet, so the run did not start. Move the run to the cloud."
)
RUNNER_NOT_STOPPED = "The training run could not be stopped cleanly and was failed."
# How long the launcher may take to report that the sandbox is in force.
SANDBOX_APPLIED_SECONDS = sandbox.APPLIED_SECONDS
UNSUPPORTED_FAMILY = "This worker cannot train that model family. Update the training component, or choose another model."
# The views whose builder reads the frame size (the version's manifest.json): a run cannot read that file everywhere.
FRAME_SIZE_LAYOUTS = ("yolo-polygons", "yolo-obb", "coco-boxes", "classification-folders")
# The view whose pictures the handler cuts itself, before either runner starts.
CLASSIFICATION_LAYOUT = "classification-folders"


def _event_metric_ids(contract, family_id: str) -> tuple[str, ...]:
    """The metric ids a family's events may carry; the legacy ``boxLoss`` rides along with ``trainBoxLoss``."""
    ids = contract.metric_ids_for(family_id)
    return (*ids, LEGACY_BOX_LOSS) if "trainBoxLoss" in ids else ids


def _parse_runner_result(result_file: Path, out_dir: Path):
    """The runner's result as core reads it. None when there is no result file; a refused one fails the run."""
    parsed = parse_result(result_file, out_dir)
    if parsed is None and result_file.exists() and result_file.stat().st_size > 0:
        raise NonRetryable(RESULT_MISMATCH)
    return parsed


def _start_sandboxed(ctx, runner, run_id: str, request_file, result_file, log_file, work_dir: Path, data_dir: Path, request: dict, output, boundary=None):
    """Start an external runner inside the sandbox; fail closed (2 of 2) unless the launcher reports it applied."""
    policy = sandbox.runner_policy(
        data_dir, work_dir, request.get("base_weights"), getattr(runner, "read_paths", ()), getattr(runner, "shared_memory", False),
        getattr(runner, "devices", True),
    )
    env = runner.environment(child_env())
    for name in ("TMPDIR", "TMP", "TEMP"):
        env[name] = str(work_dir / "tmp")
    env["HOME"] = str(work_dir / "home")
    env["USERPROFILE"] = str(work_dir / "home")  # Windows: Path.home() reads this, not HOME
    refused = SANDBOX_UNAVAILABLE_CONNECTOR if env_str("OCCIPLAB_RUN_DIR") else SANDBOX_UNAVAILABLE
    begun = time.monotonic()
    try:
        process = sandbox.start(policy, runner.command(request_file, result_file, log_file), env, work_dir, child_env(), output, **({'run': boundary} if boundary is not None else {}))
    except sandbox.SandboxUnavailableError as exc:
        print(f"[training {run_id}] sandbox not started: {exc}", flush=True)
        raise NonRetryable(refused) from exc
    try:
        report = process.wait_applied(SANDBOX_APPLIED_SECONDS, lambda: ctx.cancelled)
    except Exception as exc:
        process.stop()  # whatever went wrong while waiting, nothing may keep running
        print(f"[training {run_id}] sandbox status unreadable: {type(exc).__name__}", flush=True)
        raise NonRetryable(refused) from exc
    except BaseException:
        process.stop()
        raise
    if not report.applied:
        process.stop()
        if ctx.cancelled:
            raise Cancelled()
        print(f"[training {run_id}] sandbox refused: {report.reason}", flush=True)
        raise NonRetryable(refused)
    print(
        f"[training {run_id}] sandbox applied{'' if report.mode is None else f' mode={report.mode}'} abi={report.abi} net={report.net} start_ms={round((time.monotonic() - begun) * 1000)}",
        flush=True,
    )
    return process


def _close_boundary(boundary, run_id: str) -> None:
    """End of a run: remove its AppContainer (Windows). A leftover is also removed when the worker next starts."""
    if boundary is not None and not boundary.close():
        print(f"[training {run_id}] the run's container could not be fully removed; it is removed when the worker restarts", flush=True)


def _log_runner_output(run_id: str, path: Path, limit: int = 1024) -> None:
    """The end of what a failed runner printed, to the worker's own log (never to the run's events).

    It is third-party text: control characters are dropped and every line is prefixed, so it cannot pose as a log line.
    """
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - limit))
            tail = stream.read(limit).decode("utf-8", "replace")
    except OSError:
        return
    lines = ["".join(ch for ch in line if ch.isprintable()) for line in tail.splitlines()]
    text = "\n".join(f"  runner> {line}" for line in lines if line.strip())
    if text:
        print(f"[training {run_id}] the runner's last output:\n{text}", flush=True)


def _is_reparse(path) -> bool:
    """A Windows junction or other reparse point (``os.lstat`` reports a junction as a plain folder)."""
    return bool(getattr(os.lstat(path), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _check_runner_output(work_dir: Path, run_id: str) -> None:
    """After the runner is dead: its output folder is a real folder holding plain files and folders, no links of any kind.

    Landlock already denies the runner the right to make a link, so this is the worker's own check before it uploads
    anything (a link out of ``model-out`` would make the worker read a file the runner may not).
    """
    problem = None
    try:
        root = os.lstat(work_dir / "model-out")
        if not stat.S_ISDIR(root.st_mode) or _is_reparse(work_dir / "model-out"):
            problem = "the output folder is not a folder"
        for name in ("result.json", "events.jsonl"):
            if problem is None and (not stat.S_ISREG(os.lstat(work_dir / name).st_mode) or _is_reparse(work_dir / name)):
                problem = f"{name} is not a plain file"
        def unreadable(error: OSError) -> None:
            raise error  # a folder that cannot be listed is a folder that was not checked

        for folder, dirs, files in os.walk(work_dir / "model-out", followlinks=False, onerror=unreadable):
            if problem:
                break
            for name in (*dirs, *files):
                mode = os.lstat(os.path.join(folder, name)).st_mode
                if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)) or _is_reparse(os.path.join(folder, name)):
                    problem = "the output folder holds a link or a special file"
                    break
    except OSError:
        problem = "the output folder is missing"
    if problem:
        print(f"[training {run_id}] runner output refused: {problem}", flush=True)
        raise NonRetryable(RESULT_MISMATCH)


def _stage_base_weights(request: dict, plan) -> str | None:
    """The local path of the model's base weights for a family whose weights the catalogue pins; None for the others.

    The file is fetched once into ``{OCCIPLAB_MODEL_DIR or /opt}/weights``, checked against its pinned SHA-256, and
    found there on the next run. A missing catalogue entry, a refused address or a wrong digest fails the run for good; a
    failed fetch (network, server) is raised as a plain error so the run is retried.
    """
    if plan.weights != "catalog":
        return None
    model = load_catalog().training_model(request.get("modelId"))
    if model is None or model.weights is None:
        raise NonRetryable(WEIGHTS_UNAVAILABLE)
    folder = Path(env_str("OCCIPLAB_MODEL_DIR", IMAGE_MODEL_DIR)) / "weights"
    try:
        staged = ensure_file(str(folder / model.weights.file), model.weights.url, model.weights.sha256)
        try:
            Path(staged).resolve().relative_to(folder.resolve())
        except (OSError, ValueError):
            raise NonRetryable(WEIGHTS_UNAVAILABLE) from None
        return staged
    except DownloadRefused as exc:
        print(f"[training {request.get('run_id')}] base weights: {exc}", flush=True)
        raise NonRetryable(WEIGHTS_UNAVAILABLE) from exc
    except DownloadTransportError as exc:
        # The fetch itself failed (network, server): not NonRetryable, so the run is tried again later.
        print(f"[training {request.get('run_id')}] base weights: {exc}", flush=True)
        raise RuntimeError("The base weights could not be downloaded.") from exc


PICTURES_NOT_CUT = "The pictures of the objects could not be cut from this dataset and video. Check the version and try again."
WEIGHTS_UNAVAILABLE = "The base weights for this model are not available or did not match their checksum."


def _pinned_sha256(request: dict) -> str:
    model = load_catalog().training_model(request.get("modelId"))
    if model is None or model.weights is None:
        raise NonRetryable(WEIGHTS_UNAVAILABLE)
    return model.weights.sha256


def _recheck_cached_weights(path: Path, pinned: str, run_id: str) -> None:
    """A file found on disk is only trusted when it still hashes to its pin: a third-party runner is about to be granted it.

    ``ensure_file`` checks a download once, when it arrives; a cache that changed since (or was planted) is caught here. The
    file is removed so the next attempt fetches it again.
    """
    try:
        matches = file_sha256(path).lower() == str(pinned).lower()
    except OSError:
        matches = False
    if not matches:
        print(f"[training {run_id}] base weights: the cached file does not match its pinned checksum and was removed", flush=True)
        with contextlib.suppress(OSError):
            path.unlink()
        raise NonRetryable(WEIGHTS_UNAVAILABLE)


def _prepare_external_request(request: dict, plan, contract, staged, scratch_dir: Path, ctx: RunContext) -> dict:
    """Cut the view's images and build the reduced request an external runner gets: local paths only."""
    from cvf_core.domain.dataset_views import materialize_view_images
    from cvf_core.domain.training_prep import dataset_class_names

    if plan.layout != CLASSIFICATION_LAYOUT:  # the classification pictures were cut before this point, by the handler
        video = (request.get("source_video") or {}).get("local_path")
        if not video:
            raise NonRetryable("The run has no source video to cut the images from.")

        def progress(done: int, total: int) -> None:
            ctx.report("preparing", 5.0 + 4.0 * done / max(total, 1))
            ctx.check_cancel()

        materialize_view_images(plan.layout, staged.data_dir, Path(video), progress)
    try:
        parameters = validate_parameters(
            contract, plan.family, resolve_parameters(contract, plan.family, None, request.get("parameters"))[0]
        )
        names = dataset_class_names(staged.version_dir)
        return external_request(
            run_id=str(request["run_id"]),
            family=plan.family,
            task=plan.task,
            layout=plan.layout,
            local_data_dir=str(staged.data_dir),
            local_model_dir=str(request["local_model_dir"]),
            images="ready",
            parameters=parameters,
            # Names are a user's text and go to third-party code: for classification each is cleaned the way the result documents clean it.
            class_names=[safe_class_label(names[key]) if plan.task == "classify" else names[key] for key in sorted(names)],
            base_weights=request.get("base_weights"),
        )
    except ValueError as exc:
        print(f"[training {request['run_id']}] the request is not valid: {exc}", flush=True)
        raise NonRetryable("The training settings for this run are not valid.") from exc


@dataclass(frozen=True)
class CropReport:
    """What the handler knows of a classification run's pictures: the class names (cleaned, in class-id order), core's report and the count cut."""

    classes: list[str]
    details: dict
    written: int


def _cut_classification_pictures(request: dict, staged, ctx: RunContext) -> CropReport:
    """Cut the crops of the staged ``classification-folders`` view out of the source video, report them, and return the report.

    Core cuts them in one pass with its own budgets (bytes, deadline, free disk space), a progress report from 5 to 9% and a
    cancel check per frame. A refusal from the view fails the run with a fixed message (the detail goes to the worker log); a cancel is the run's cancel.
    """
    from cvf_core.domain.dataset_views import materialize_view_images
    from cvf_core.domain.training_prep import dataset_class_names

    video = (request.get("source_video") or {}).get("local_path")
    details = getattr(staged.summary, "details", None)
    if not video or not isinstance(details, dict):
        raise NonRetryable("The run has no source video to cut the images from.")

    def progress(done: int, total: int) -> None:
        ctx.report("preparing", 5.0 + 4.0 * done / max(total, 1))

    try:
        written = materialize_view_images(
            CLASSIFICATION_LAYOUT, staged.data_dir, Path(video), progress, check_cancel=ctx.check_cancel,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"[training {request.get('run_id')}] the pictures could not be cut: {exc}", flush=True)
        raise NonRetryable(PICTURES_NOT_CUT) from exc
    names = dataset_class_names(staged.version_dir)
    report = CropReport([safe_class_label(names[key]) for key in sorted(names)], details, int(written))
    line, numbers = crop_summary_message(report)
    ctx.emit({"scope": "training", "type": "log", "level": "info", "event": "training.prepared", "message": line, "data": numbers})
    ctx.report("preparing", 9.0)
    return report


def _count(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _plural(count: int, one: str, many: str) -> str:
    return f"{count:,} {one if count == 1 else many}"


def crop_summary_message(report: CropReport) -> tuple[str, dict[str, int]]:
    """The one log line about the pictures cut, with the numbers the screen can render.

    Class names come from a user's dataset: they go through ``safe_class_label`` (no line break, no control or direction
    character, at most 100 characters), so the sentence stays one line.
    """
    details = report.details
    padding = details.get("padding")
    percent = round(padding * 100) if isinstance(padding, (int, float)) and not isinstance(padding, bool) and math.isfinite(padding) else 0
    shape = details.get("shape") if details.get("shape") == "square" else "square"
    parts = [f"Cut {_plural(report.written, 'object picture', 'object pictures')} ({percent}% padding, {shape})."]
    skipped = details.get("skipped") if isinstance(details.get("skipped"), dict) else {}
    too_small, degenerate, no_object = (_count(skipped.get(key)) for key in ("tooSmall", "degenerate", "noObject"))
    min_side = _count(details.get("minSide"))
    if too_small:
        parts.append(f"{_plural(too_small, 'box was', 'boxes were')} under {min_side} px and skipped.")
    if degenerate:
        parts.append(f"{_plural(degenerate, 'box', 'boxes')} had no usable size and {'was' if degenerate == 1 else 'were'} skipped.")
    if no_object:
        parts.append(f"{_plural(no_object, 'box', 'boxes')} belonged to no tracked object and {'was' if no_object == 1 else 'were'} skipped.")
    rows = [row for row in details.get("perClass", []) if isinstance(row, dict)] if isinstance(details.get("perClass"), list) else []
    train_objects, val_objects = sum(_count(row.get("trainObjects")) for row in rows), sum(_count(row.get("valObjects")) for row in rows)
    parts.append(f"Split by object: {_plural(train_objects, 'object', 'objects')} for training, {val_objects:,} for validation.")
    thinned = _count(details.get("thinned"))
    if thinned:
        parts.append(f"{_plural(thinned, 'picture was', 'pictures were')} left out to keep each object to {_count(details.get('maxPerObject')):,} at most.")
    without = [i for i in details.get("classesWithoutValidation", []) if isinstance(i, int) and not isinstance(i, bool)] if isinstance(
        details.get("classesWithoutValidation"), list
    ) else []
    if without:
        names = [safe_class_label(report.classes[i]) if 0 <= i < len(report.classes) else "?" for i in without[:5]]
        more = len(without) - len(names)
        listed = ", ".join(names) + (f" and {more:,} more" if more else "")
        parts.append(f"{_plural(len(without), 'class has', 'classes have')} no validation pictures: {listed}.")
    numbers = {
        "pictures": report.written, "tooSmall": too_small, "degenerate": degenerate, "noObject": no_object,
        "trainObjects": train_objects, "valObjects": val_objects, "classesWithoutValidation": len(without),
    }
    return " ".join(parts), numbers


def _crop_summary_documents(report: CropReport | None, run_id: str) -> dict[str, bytes]:
    """The ``crop-summary`` document, made here from core's report once the runner has ended and its output has been checked.

    It is never read from the runner: a ``crop-summary`` the runner lists is dropped by ``_publish_results``. A report core
    would refuse leaves the document out; it does not fail a run whose weights are ready.
    """
    if report is None:
        return {}
    try:
        document = crop_summary_document(report.classes, report.details)
    except ValueError as exc:
        print(f"[training {run_id}] the crop summary was left out: {exc}", flush=True)
        return {}
    return {CROP_SUMMARY: json.dumps(document).encode("utf-8")}


NO_LABELS = (
    "The dataset has no usable labels after review overrides - every annotated frame was excluded or "
    "had all of its objects deleted. Restore frames in Review before training."
)
NO_OUTLINES = (
    "None of the frames could be used for outlines: their masks and boxes do not agree. "
    "Check the objects in Review, or train a detection model instead."
)
VIEW_NOT_BUILT = "The dataset view could not be built from this version."
NO_MASKS = "This model needs the version's masks, and the run does not carry them."
NEEDS_VERSION = "This model needs a published dataset version. Publish one and start the run again."


@dataclass(frozen=True)
class StagedView:
    """A dataset view built on this machine: where it is, what core says about it, and the version it came from."""

    data_dir: Path
    summary: object  # core's ViewSummary
    version_dir: Path


def prepare_training_data(request: dict, scratch_dir: Path, ctx: RunContext, layout: str = DEFAULT_LAYOUT) -> tuple[Path, int]:
    """Build the training data from the published version: its final labels, its classes and its own split.

    Returns the prepared directory and the number of label files. Raises :class:`NonRetryable` when the version
    has no labels. (Runs queued before versions existed carry no ``version_prefix``; they train on the draft, as before.)
    """
    staged = stage_training_view(request, scratch_dir, ctx, layout)
    return staged.data_dir, staged.summary.label_files


def stage_training_view(request: dict, scratch_dir: Path, ctx: RunContext, layout: str = DEFAULT_LAYOUT) -> StagedView:
    """Stage what ``layout`` consumes from the published version, then have core build the view from it.

    Labels are always staged, ``masks/`` only when the layout needs them and the request carries ``dataset_masks``
    (the workload grant opens that folder only then).
    """
    from cvf_core.blob import StagingArea
    from cvf_core.domain.dataset_views import build_view, layout_needs
    from cvf_core.settings import load_worker_settings

    settings = load_worker_settings()
    if not request.get("version_prefix"):
        if layout != DEFAULT_LAYOUT:
            raise NonRetryable(NEEDS_VERSION)
        return _prepare_from_draft(request, scratch_dir, ctx, settings)
    needs = layout_needs(layout)
    # The workload grant opens masks/ only when the request holds dataset_masks as text; ask for the same here.
    if "masks" in needs and not isinstance(request.get("dataset_masks"), str):
        raise NonRetryable(NO_MASKS)
    container = request.get("version_container") or settings.blob.dataset_version_container
    version_dir = scratch_dir / "version"
    client = legacy_blob_client()
    prefix = str(request["version_prefix"])
    # The version is read the way the workload declaration grants it: the files by name and the labels (and masks)
    # folders as listings, never the whole prefix (a run on a user's machine may not list it).
    staging = StagingArea(client, settings)
    staged = staging.stage_prefix(container, f"{prefix}labels/", version_dir / "labels")
    if "masks" in needs:
        staging.stage_prefix(container, f"{prefix}masks/", version_dir / "masks")
    version_dir.mkdir(parents=True, exist_ok=True)
    for name in ("objects.json", "split.json"):
        if client.get_size(container, f"{prefix}{name}") is not None:
            client.download(container, f"{prefix}{name}", version_dir / name)
            staged += 1
    if staged == 0:
        raise NonRetryable("The version has no files to train on.")
    if layout in FRAME_SIZE_LAYOUTS:
        _write_frame_manifest(version_dir, request)
    ctx.report("preparing", 3.0)
    ctx.check_cancel()
    data_dir = scratch_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        summary = build_view(layout, version_dir, data_dir)
    except ValueError as exc:
        if "left out" in str(exc):
            raise NonRetryable(NO_OUTLINES) from exc
        # The exception text may hold paths or internals: it goes to the worker log, never to the user.
        print(f"[training {request.get('run_id')}] {exc}", flush=True)
        raise NonRetryable(VIEW_NOT_BUILT) from exc
    if summary.label_files == 0:
        raise NonRetryable(NO_OUTLINES if summary.left_out else NO_LABELS)
    if layout in ("yolo-polygons", "yolo-obb"):
        for line, numbers in outline_summary_lines(summary, layout):
            ctx.emit({"scope": "training", "type": "log", "level": "info", "event": "training.prepared", "message": line, "data": numbers})
    ctx.report("preparing", 5.0)
    return StagedView(data_dir, summary, version_dir)


# The reason core gives for a frame it left out -> the data key that counts it and the words for it.
_LEFT_OUT_REASONS = {
    "unusable-mask": ("leftOutUnusableMask", "a mask could not be traced to an outline"),
    "box-without-outline": ("leftOutBoxWithoutOutline", "a corrected box has no matching outline"),
    "missing-mask": ("leftOutMissingMask", "the number of masks and boxes differs"),
}


def outline_summary_lines(summary, layout: str = "yolo-polygons") -> list[tuple[str, dict[str, int]]]:
    """The log lines about the outlines made from masks: how many and how well they match, the mask part counts, what was left out.

    For ``yolo-obb`` the first line is about the rotated boxes: how many, and how much of its box an object fills.

    Each line comes with its numbers: the API shows none of the text and writes the sentence itself from them.
    """
    lines: list[tuple[str, dict[str, int]]] = []
    mean_iou = summary.mean_iou
    if layout == "yolo-obb":
        fill = getattr(summary, "mean_fill", None)
        upright = getattr(summary, "mean_upright_fill", None)
        if _is_number(fill) and _is_number(upright):
            fill_percent, upright_percent = round(fill * 100), round(upright * 100)
            lines.append((
                f"Rotated boxes made from {summary.instances:,} masks; the objects fill {fill_percent}% of their box on average "
                f"({upright_percent}% of an upright box).",
                {"maskCount": summary.instances, "boxFillPercent": fill_percent, "uprightFillPercent": upright_percent},
            ))
        else:
            lines.append((f"Rotated boxes made from {summary.instances:,} masks.", {"maskCount": summary.instances}))
    elif mean_iou is None or not math.isfinite(mean_iou):
        lines.append((f"Outlines made from {summary.instances:,} masks.", {"maskCount": summary.instances}))
    else:
        percent = round(mean_iou * 100)
        lines.append((
            f"Outlines made from {summary.instances:,} masks; they match the masks at {percent}% on average.",
            {"maskCount": summary.instances, "maskMatchPercent": percent},
        ))
    # The part counts exist only in newer core: read them without assuming the attribute is there.
    dropped = getattr(summary, "parts_dropped", 0)
    multi = getattr(summary, "multi_part", 0)
    if dropped or multi:
        halves = []
        if dropped:
            halves.append("1 mask had specks removed" if dropped == 1 else f"{dropped:,} masks had specks removed")
        if multi:
            if dropped:
                # The first half already named the masks: the second half reads "31 were in several pieces...".
                halves.append("1 was in several pieces and was joined" if multi == 1 else f"{multi:,} were in several pieces and were joined")
            else:
                halves.append(
                    "1 mask was in several pieces and was joined" if multi == 1
                    else f"{multi:,} masks were in several pieces and were joined"
                )
        lines.append(("; ".join(halves) + ".", {"masksSpecked": dropped, "masksMultiPart": multi}))
    total = sum(summary.left_out.values())
    if total:
        # An unknown key is never shown as it is: its frames read "of another reason", after the known reasons.
        reasons = [
            (*_LEFT_OUT_REASONS[name], count)
            for name, count in sorted(summary.left_out.items())
            if name in _LEFT_OUT_REASONS
        ]
        unknown = sum(count for name, count in summary.left_out.items() if name not in _LEFT_OUT_REASONS)
        if unknown:
            reasons.append(("leftOutOtherReason", "of another reason", unknown))
        frames = "1 frame" if total == 1 else f"{total:,} frames"
        if len(reasons) == 1:
            line = f"{frames} left out because {reasons[0][1]}."
        else:
            line = f"{frames} left out: " + ", ".join(f"{count:,} because {words}" for _, words, count in reasons) + "."
        lines.append((line, {"framesLeftOut": total, **{key: count for key, _, count in reasons}}))
    return lines


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _write_frame_manifest(version_dir: Path, request: dict) -> None:
    """Write the ``manifest.json`` the polygon and COCO views read the frame size from, measured on the source video."""
    video = (request.get("source_video") or {}).get("local_path")
    if not video:
        raise NonRetryable("The run has no source video to measure the frames of.")
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if width <= 0 or height <= 0:
        raise NonRetryable("The source video could not be read.")
    (version_dir / "manifest.json").write_text(json.dumps({"frame": {"width": width, "height": height}}), encoding="utf-8")


def _prepare_from_draft(request: dict, scratch_dir: Path, ctx: RunContext, settings) -> StagedView:
    from cvf_core.blob import StagingArea, keys
    from cvf_core.domain import training_prep
    from cvf_core.domain.dataset_views import ViewSummary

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
    return StagedView(data_dir, ViewSummary(label_count, 0, None, None, {}), dataset_dir)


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


MAX_EXTERNAL_WEIGHTS_BYTES = 1024 ** 3
_ZIP_MAGIC = b"PK\x03\x04"


def _check_external_weights(path, run_id: str) -> None:
    """An external runner's weights file is third-party output that users download: a zip archive (what ``torch.save`` writes) of at most 1 GiB."""
    reason = None
    try:
        if path is None or not Path(path).is_file():
            reason = "there is no weights file"
        elif Path(path).stat().st_size > MAX_EXTERNAL_WEIGHTS_BYTES:
            reason = "the weights file is larger than 1 GiB"
        else:
            with open(path, "rb") as stream:
                if stream.read(4) != _ZIP_MAGIC:
                    reason = "the weights file is not a zip archive"
            if reason is None:
                reason = unsafe_checkpoint(Path(path))
    except OSError:
        reason = "the weights file cannot be read"
    if reason:
        print(f"[training {run_id}] runner output refused: {reason}", flush=True)
        raise NonRetryable(RESULT_MISMATCH)


def _publish_weights(request: dict, run_id: str, result: dict, out_dir: Path | None = None) -> Path | None:
    """Upload the best weights the training process left behind, to the key the run id dictates.

    With ``out_dir`` (the run's output folder) the file must be a regular file inside it, whatever runner wrote the path.
    Returns the path that was uploaded (the package hashes exactly that file), or None when no weights were handed over.
    """
    from cvf_core.blob import StagingArea, keys
    from cvf_core.settings import load_worker_settings

    weights = result.get("bestWeightsFile")
    if not weights:
        return None  # an older training process published them itself
    path = Path(str(weights))
    if out_dir is not None:
        if path.is_symlink():
            raise NonRetryable(RESULT_MISMATCH)
        try:
            path.resolve().relative_to(out_dir.resolve())
        except (OSError, ValueError):
            raise NonRetryable(RESULT_MISMATCH) from None
        if not path.is_file():
            raise NonRetryable(RESULT_MISMATCH)
    artifact_key = keys.training_key(run_id, "models/best.pt")
    container = str(request.get("artifact_container") or request.get("data_container") or "")
    if request.get("artifact_key") != artifact_key or not container:
        raise NonRetryable(RESULT_MISMATCH)
    StagingArea(legacy_blob_client(), load_worker_settings()).publish_file(container, artifact_key, path)
    return path


PACKAGE_FAILED = "The trained model could not be saved with its details, so the run failed. Start it again."
# Each small package upload is tried this many times; the pauses between tries (a run can hold hours of training).
PACKAGE_UPLOAD_TRIES = 3
PACKAGE_RETRY_SECONDS = (1.0, 3.0)
PACKAGE_WEIGHTS_BLOB = "models/best.pt"


def _upload_package_file(client, container: str, key: str, source: Path | bytes, content_type: str) -> None:
    """Upload one small file of the package, trying again after a short pause; the last failure is raised."""
    for attempt in range(PACKAGE_UPLOAD_TRIES):
        try:
            if isinstance(source, bytes):
                client.upload_stream(io.BytesIO(source), container, key, content_type=content_type, size_hint=len(source))
            else:
                with source.open("rb") as stream:
                    client.upload_stream(stream, container, key, content_type=content_type, size_hint=source.stat().st_size)
            return
        except Exception:  # noqa: BLE001 - tried again, then the caller fails the run with a fixed message
            if attempt + 1 >= PACKAGE_UPLOAD_TRIES:
                raise
            time.sleep(PACKAGE_RETRY_SECONDS[min(attempt, len(PACKAGE_RETRY_SECONDS) - 1)])


def _package_metrics(contract, family_id: str, result) -> dict[str, float]:
    """The result's metrics the contract names for the family: finite numbers, at most MAX_METRICS of them."""
    allowed = set(contract.metric_ids_for(family_id))
    found = getattr(result, "metrics", None) or {}
    kept: dict[str, float] = {}
    for key, value in found.items():
        if key in allowed and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and abs(value) < 2**53:
            kept[key] = float(value)
        if len(kept) >= MAX_METRICS:
            break
    return kept


def _package_class_names(plan, names: dict[int, str]) -> dict[int, str]:
    """The class names the package states: a classification model's are cleaned like the documents' (a user's text, shown to others)."""
    return {key: safe_class_label(value) for key, value in names.items()} if plan.task == "classify" else names


def _publish_package(request: dict, run_id: str, plan, contract, staged, weights_path: Path | None, result, scratch_dir: Path) -> None:
    """Write the run's model package: its licence files, then ``model.json`` last. A failure fails the run.

    Everything in the document comes from this worker's side (the plan, the request, the staged version and the bytes
    uploaded as weights); nothing the runner wrote except those weights is read, and any ``model.json`` or ``licence.json`` it
    left behind is ignored. Nothing is written when no weights were handed over or the run has no dataset version.
    """
    if weights_path is None:
        return
    if not request.get("version_id"):
        print(f"[training {run_id}] no model package: the run has no dataset version", flush=True)
        return
    from cvf_core.blob import keys
    from cvf_core.domain.catalog import load_catalog as core_catalog
    from cvf_core.domain.licences import licence_files
    from cvf_core.domain.training_prep import dataset_class_names

    staging = Path(tempfile.mkdtemp(dir=scratch_dir, prefix="package-"))
    try:
        container = str(request.get("artifact_container") or request.get("data_container") or "")
        if not container:
            raise ValueError("no container")
        client = legacy_blob_client()
        artifact = contract.family(plan.family).artifact
        parameters = validate_parameters(
            contract, plan.family, resolve_parameters(contract, plan.family, None, request.get("parameters"))[0]
        )
        size, digest = sha256_file(weights_path)
        files = [FileEntry(f"weights/{artifact.weights_file}", PACKAGE_WEIGHTS_BLOB, size, digest, "weights")]
        # A model this worker's catalogue does not know gets no licence entries (the API regenerates the licence anyway);
        # any other failure of the licence files (a text that is not bundled) fails the run.
        known = core_catalog().training_model(str(request["modelId"])) is not None
        documents = licence_files(str(request["modelId"]), run_id) if known else {}
        for name, data in documents.items():
            target = staging / name
            target.write_bytes(data)
            file_size, file_digest = sha256_file(target)
            rel = f"licence/{name}"
            files.append(FileEntry(rel, PACKAGE_DIR + rel, file_size, file_digest, "licence"))
            kind = "application/json" if name.endswith(".json") else "text/plain; charset=utf-8"
            _upload_package_file(client, container, keys.package_key(run_id, rel), target, kind)
        manifest = build_manifest(
            run_id=run_id,
            base_model=str(request["modelId"]),
            family=plan.family,
            task=plan.task,
            weights_file=artifact.weights_file,
            weights_format=artifact.format,
            class_names=model_class_names(_package_class_names(plan, dataset_class_names(staged.version_dir))),
            input_size=parameters["imageSize"],
            metrics=_package_metrics(contract, plan.family, result),
            job_id=str(request["dataset_job_id"]),
            version_id=str(request["version_id"]),
            files=files,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        body = json.dumps(manifest).encode("utf-8")
        _upload_package_file(client, container, keys.package_key(run_id, MANIFEST_FILE), body, "application/json")
    except Exception as exc:  # noqa: BLE001 - the run id and the class only: a storage error's text can carry a URL
        print(f"[training {run_id}] the model package could not be written: {type(exc).__name__}", flush=True)
        raise NonRetryable(PACKAGE_FAILED) from None
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def legacy_blob_client():
    from cvf_core.worker import job_io as tracking_service

    return tracking_service._blob_client()


def _publish_results(request: dict, run_id: str, out_dir: Path) -> list[str]:
    """Upload the result documents the training process listed in its manifest; return the types uploaded.

    A manifest entry of a type in ``HANDLER_DOCUMENT_TYPES`` is always dropped: those documents are made by this worker
    (``_publish_handler_documents``), never by a runner.

    The manifest and the documents are data from the training process (on a user's machine, from anyone):
    each file is read from ``out_dir`` only, checked by core's ``parse_result_document`` and written to the
    key the run id and the type dictate. The images the sample predictions list are uploaded before their document.
    A document that fails any step is logged and left out; the run, whose weights are already published, is not
    failed by it.
    """
    from cvf_core.blob import StagingArea, keys
    from cvf_core.settings import load_worker_settings

    uploaded: list[str] = []
    try:
        container = str(request.get("artifact_container") or request.get("data_container") or "")
        if not container:
            return []
        # Core reads the manifest (bounded, never through a link) and decides which entries may be used at all: a listed
        # type, once, with a file inside the folder. The checks below add the ones this handler cares about.
        entries = parse_manifest(out_dir / RESULTS_MANIFEST, out_dir)
        root = out_dir.resolve()
        links = {child.resolve() for child in out_dir.iterdir() if child.is_symlink()}
        contract = load_training_contract()
        staging = StagingArea(legacy_blob_client(), load_worker_settings())
        for entry in entries:
            doc_type = entry.type
            path = entry.file
            if doc_type in HANDLER_DOCUMENT_TYPES:
                continue
            try:
                if path.parent != root or path in links:
                    raise ValueError("the document is not a plain file of the output folder")
                if not path.is_file() or path.stat().st_size > MAX_DOCUMENT_BYTES:
                    raise ValueError("the document is missing or too large")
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


def _publish_handler_documents(request: dict, run_id: str, documents: dict[str, bytes]) -> list[str]:
    """Upload the documents this worker made itself (type -> JSON bytes), each checked by core's parser first; return the types uploaded.

    Like the runner's documents, one that fails any step is logged and left out, and never fails a run whose weights are published.
    """
    from cvf_core.blob import StagingArea, keys
    from cvf_core.settings import load_worker_settings

    uploaded: list[str] = []
    container = str(request.get("artifact_container") or request.get("data_container") or "")
    if not container or not documents:
        return uploaded
    try:
        contract = load_training_contract()
        staging = StagingArea(legacy_blob_client(), load_worker_settings())
        for doc_type, body in documents.items():
            try:
                if parse_result_document(contract, doc_type, body) is None:
                    raise ValueError("the document does not fit its type")
                with tempfile.TemporaryDirectory(prefix="document-") as folder:
                    path = Path(folder) / f"{doc_type}.json"
                    path.write_bytes(body)
                    staging.publish_file(container, keys.training_results_key(run_id, doc_type), path)
            except Exception as exc:  # noqa: BLE001
                print(f"[training {run_id}] result document {str(doc_type)[:40]!r} left out: {type(exc).__name__}", flush=True)
                continue
            uploaded.append(doc_type)
    except Exception as exc:  # noqa: BLE001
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
    """The points a heartbeat carries: as many as fit in ``LIVE_POINTS_BYTES``, at most ``LIVE_POINTS``, each in the shortest form.

    The API keeps heartbeat details only up to 24,000 bytes and the design budgets 15,000 for these points, so a
    live point has 4 decimals and leaves out the legacy ``boxLoss`` (it repeats ``trainBoxLoss``, and the final
    result still carries it). A family with more metrics per point (segmentation) gets fewer points; detection
    keeps 80. The documents keep every epoch and every value.
    """
    short = [
        {k: round(v, 4) if isinstance(v, float) else v for k, v in point.items() if k != LEGACY_BOX_LOSS}
        for point in metrics
    ]
    limit = LIVE_POINTS
    while True:
        points = downsample(short, limit, min(20, limit // 2))
        if limit <= 2 or len(json.dumps(points).encode("utf-8")) <= LIVE_POINTS_BYTES:
            return points
        limit = max(2, limit - max(1, limit // 10))


# The most bytes of the events file read in one poll, so a runner (or a link it planted) cannot keep the loop busy.
MAX_EVENT_BYTES_PER_POLL = 4 * 1024 * 1024


def _open_events(log_file: Path):
    """The events file as a binary stream, or None when it is not a plain file: never through a link, never a device or pipe."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(log_file, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode) or stat.S_ISLNK(os.lstat(log_file).st_mode):
            os.close(fd)
            return None
        return os.fdopen(fd, "rb")
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _read_events(log_file: Path, state: dict) -> list[bytes]:
    """The complete new lines of the events file, each at most ``MAX_EVENT_LINE_BYTES`` (longer ones are skipped, never held in memory).

    Reads at most ``MAX_EVENT_BYTES_PER_POLL`` bytes per call and only from a plain file.
    """
    lines: list[bytes] = []
    budget = MAX_EVENT_BYTES_PER_POLL
    try:
        stream = _open_events(log_file)
        if stream is None:
            return lines
        with stream:
            stream.seek(state.setdefault("report_offset", 0))
            while len(lines) < MAX_EVENT_LINES_PER_POLL and budget > 0:
                chunk = stream.readline(MAX_EVENT_LINE_BYTES + 2)
                if not chunk:
                    break
                budget -= len(chunk)
                complete = chunk.endswith(b"\n")
                if state.get("discarding"):
                    state["report_offset"] += len(chunk)
                    state["discarding"] = not complete
                    continue
                if complete:
                    state["report_offset"] += len(chunk)
                    lines.append(chunk)
                elif len(chunk) > MAX_EVENT_LINE_BYTES:
                    state["report_offset"] += len(chunk)  # a line that is too long: skip the rest of it
                    state["discarding"] = True
                else:
                    break  # the runner is still writing this line
    except OSError:
        pass
    return lines


def _external_event(record: dict) -> tuple[str, str, dict] | None:
    """What an external runner's line may publish: a progress tick or a plain log line, never a lifecycle event.

    The Ultralytics runner's lines are mapped by their message (``training.started``, ``training.failed`` and so on);
    for third-party code that would let any message pose as the worker's own lifecycle, so it gets two events only.
    """
    if not record.get("curated"):
        return None
    percent = record.get("percent")
    if isinstance(percent, (int, float)):
        return "info", "training.progress", {"percent": float(percent)}
    if record.get("message"):
        return "warning" if record.get("level") in ("warn", "warning", "error") else "info", "worker.output", {}
    return None


TRAINING_LINES = {
    "training.started": "Training started.",
    "training.progress": "Training in progress.",
    "training.completed": "Training finished.",
    "training.failed": "Training failed.",
}


def _with_timing(tail_state: dict, event: str, metadata: dict) -> dict:
    """Add the time the run has taken and what is left, and mark a finished epoch as a line of its own."""
    if event != "training.progress":
        return metadata
    started = tail_state.setdefault("started_at", time.monotonic())
    elapsed = time.monotonic() - started
    out = {**metadata, "stage": "training", "elapsed_seconds": round(elapsed)}
    percent = metadata.get("percent")
    if isinstance(percent, (int, float)) and 1.0 <= percent < 100.0:
        out["eta_seconds"] = round(elapsed * (100.0 - percent) / percent)
    epoch = metadata.get("epoch")
    if isinstance(epoch, int) and epoch > tail_state.get("last_epoch", 0):
        tail_state["last_epoch"] = epoch
        out["milestone"] = True
    return out


def _consume_log(ctx, run_id, log_file, tenant_id, tail_state, metrics, percent, metric_ids, external: bool = False) -> float:
    """Forward new event lines to the live stream, collect each epoch's metrics, report progress.

    Every line goes through core's ``parse_event_line``: a line that is too long, not an object or not a finite
    number is ignored, and an epoch point keeps only the family's metric ids. For an external runner at most
    ``MAX_EXTERNAL_EVENTS_PER_POLL`` events are published per poll and only progress and log events are mapped.
    """
    published = 0
    for raw in _read_events(log_file, tail_state):
        if ctx.cancelled:
            break
        record = parse_event_line(raw, metric_ids)
        if record is None:
            continue
        mapped = _external_event(record) if external else legacy._map_training_line(record)
        if mapped is not None and mapped[1] == "training.completed":
            # The API announces the end of a run itself when it records the result; a second line from here
            # showed "Training finished." twice (#588).
            mapped = None
        if mapped is not None and not (external and published >= MAX_EXTERNAL_EVENTS_PER_POLL):
            level, event, metadata = mapped
            tail_state["seq"] += 1
            published += 1
            # The runner's own text never reaches the user (it can hold paths and exception text): a fixed sentence
            # per event goes out, with the numbers the screen renders.
            metadata = _with_timing(tail_state, event, metadata)
            legacy._publish_training_event(
                run_id, level, event, TRAINING_LINES.get(event, ""), tenant_id=tenant_id, seq=tail_state["seq"], **metadata,
            )
        value = record.get("percent")
        if isinstance(value, (int, float)):
            percent = max(percent, float(value))
        point = record.get("epochMetrics")
        if point is not None and (not metrics or metrics[-1]["epoch"] < point["epoch"]):
            metrics.append(point)
            del metrics[:-MAX_EPOCH_POINTS]
    ctx.report("training", min(percent, 99.0), details={"metrics": _live_points(metrics)})
    return percent


def _completed(result_file: Path, out_dir: Path) -> bool:
    """Whether the runner has written a completed result (read through core: bounded, an object, never through a link)."""
    parsed = parse_result(result_file, out_dir)
    return parsed is not None and parsed.status == "completed"


def _stop(process, graceful: bool = False) -> None:
    """Stop a runner: a sandboxed one with everything it started; the Ultralytics one as it always was."""
    if hasattr(process, "stop"):
        process.stop()
    elif graceful:
        legacy._terminate_worker(process)
    else:
        _kill(process)


def _kill(process: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(KILL_GRACE_SECONDS)
    except Exception:  # noqa: BLE001 - best effort
        pass
