"""Model evaluation handler for the queue runner (workspace #264): a trained model scored on a dataset version's frames.

The weights file is a pickle, so it is loaded only by the predict runner (``cvf_runners/predict/run_predict.py``) inside the OS sandbox,
never in this process. The handler checks the request against the worker's own contract and key rules before anything is downloaded,
stages the weights (checked against the API's SHA-256 before a single frame is cut), the version's labels and split and the frames
(cut from the source video by core), starts the runner and reads what it left behind as untrusted data: core parses the predictions with
caps, the model's class names must equal the request's, and core scores them against the version's labels. The worst frames are
re-encoded here from the worker's own cut frames, so no byte of the runner becomes a picture. Only the closed texts below leave this
worker as failure reasons. Logs carry the evaluation id, the split, the frame count and the exception class.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import stat
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from cvf_core.blob import keys
from cvf_core.domain.class_labels import safe_class_label
from cvf_core.domain.evaluation import MAX_CLASS_NAME, MAX_CLASSES, MAX_FRAMES, SPLITS
from cvf_core.domain.evaluation_scoring import FrameData, build_class_map, evaluation_document
from cvf_core.domain.model_package import sha256_file
from cvf_core.domain.predictions import MAX_LINE_BYTES, MAX_PREDICTION_FILE_BYTES, read_prediction_file
from cvf_core.domain.runner_protocol import parse_event_line, parse_result
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_images import cut_frames
from cvf_core.domain.training_prep import class_id_remap, dataset_class_names
from cvf_core.worker.envconfig import env_str
from cvf_core.worker.runner import Cancelled, NonRetryable, RunContext
from training_worker import predictions, sandbox
from training_worker.adapters import PredictUnsupported, adapter_for
from training_worker.handlers import training as training_handler
from training_worker.handlers.export import _used_bytes
from training_worker.handlers.training import (
    MAX_EXTERNAL_WEIGHTS_BYTES,
    _check_runner_output,
    _close_boundary,
    _log_runner_output,
    _start_sandboxed,
    _upload_package_file,
    legacy_blob_client,
)
from training_worker.runners import PREDICT_RUNNER_ID, RUNNERS

# The failure reasons, a closed set: the API accepts only these, and a runner's own text is never sent.
EVALUATION_UNSUPPORTED = "This kind of model cannot be evaluated yet."
WEIGHTS_CHANGED = "The weights changed since the evaluation was requested. Open the model and try again."
NO_FRAMES = "This split of the version has no frames to score."
VIDEO_UNAVAILABLE = "The source video of this version is no longer available."
EVALUATION_FAILED = "The model could not be evaluated."
SANDBOX_UNAVAILABLE_EVALUATION = "The evaluation could not be confined on the cloud worker, so it did not start."
SANDBOX_UNAVAILABLE_EVALUATION_MACHINE = (
    "This machine cannot confine the evaluation. Evaluations of models trained on your machines need a Windows machine with the connector."
)

# The settings every evaluation predicts with: a low confidence so the scorer sees every box it may count, Ultralytics' own match threshold.
COLLECT_CONFIDENCE = 0.001
PREDICT_IOU = 0.7
MAX_DETECTIONS = 100
WEIGHTS_FILE = "best.pt"
DOCUMENT_FILE = "evaluation.json"
DOCUMENT_TYPE = "application/json"
FRAME_TYPE = "image/jpeg"
EVALUATION_DEADLINE_SECONDS = 15 * 60
MAX_MODEL_OUT_BYTES = 256 * 1024 * 1024
POLL_SECONDS = 1.0
MAX_EVENTS_BYTES = 64 * 1024
MAX_NAMES_BYTES = 256 * 1024
MAX_RESULT_BYTES = 1024 * 1024
MAX_SPLIT_BYTES = 32 * 1024 * 1024
MAX_LABEL_BYTES = 1024 * 1024
MAX_JSON_BYTES = 64 * 1024 * 1024  # objects.json
MAX_LABEL_FILES = 200_000
MAX_LABELS_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_VIDEO_BYTES = 20 * 1024 * 1024 * 1024
WORKER_STAGES = ("predicting",)
DEVICES = ("cpu", "cuda:0")
RUN_ID = re.compile(r"train-[0-9a-f]{32}", re.ASCII)
VERSION_ID = re.compile(r"dsv_[0-9a-f]{12}", re.ASCII)
SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)
CONTAINER = re.compile(r"[a-z0-9][a-z0-9-]{1,62}", re.ASCII)
WEIGHTS_ORIGINS = ("cloud", "machine")


@dataclass(frozen=True)
class EvaluationRequest:
    """The fields of a ``model.evaluate`` message after the worker's own checks."""

    job_id: str
    evaluation_id: str
    model_run_id: str
    family: str
    task: str
    class_names: tuple[str, ...]
    image_size: int
    weights_key: str
    weights_sha256: str
    weights_origin: str
    version_id: str
    version_container: str
    version_prefix: str
    source_video: dict
    split: str
    evaluation_prefix: str
    artifact_container: str
    max_frames: int
    metrics: tuple[str, ...]


def run_evaluation(ctx: RunContext) -> dict:
    parsed = check_request(ctx)
    label = parsed.evaluation_id
    in_connector = bool(env_str("OCCIPLAB_RUN_DIR"))
    refused = SANDBOX_UNAVAILABLE_EVALUATION_MACHINE if in_connector else SANDBOX_UNAVAILABLE_EVALUATION
    # Fail closed (1 of 3): the weights are loaded only inside a sandbox, so a machine that cannot confine the runner downloads nothing.
    runner = RUNNERS.get(PREDICT_RUNNER_ID)
    if runner is None:
        print(f"[evaluation {label}] the predict runner is not installed in this image or bundle", flush=True)
        raise NonRetryable(EVALUATION_FAILED)
    status = sandbox.available(connector=in_connector)
    if not status.available:
        print(f"[evaluation {label}] {status.line()}", flush=True)
        raise NonRetryable(refused)

    boundary = None  # Windows: the run's AppContainer, closed when the evaluation ends
    with contextlib.ExitStack() as cleanup, tempfile.TemporaryDirectory(prefix=f"evaluation-{label}-") as scratch:
        cleanup.callback(lambda: _close_boundary(boundary, label))
        scratch_dir = Path(scratch)
        work_dir = scratch_dir / "runner"
        data_dir = scratch_dir / "data"
        for name in ("model-out", "tmp", "home"):
            (work_dir / name).mkdir(parents=True, exist_ok=True)
        for name in ("result.json", "events.jsonl"):
            (work_dir / name).touch()
        data_dir.mkdir(exist_ok=True)
        try:
            boundary = sandbox.prepare_run(label, data_dir, work_dir)  # Fail closed (2 of 3)
        except sandbox.SandboxUnavailableError as exc:
            print(f"[evaluation {label}] sandbox not prepared: {_clean(exc)}", flush=True)
            raise NonRetryable(refused) from exc

        ctx.report("preparing", 0.0)
        ctx.check_cancel()
        client = legacy_blob_client()
        ctx.report("downloading", 0.0)
        weights = _stage_weights(client, parsed, data_dir)  # before any frame is cut: another file wastes no time
        ctx.report("downloading", 100.0)
        ctx.check_cancel()
        ctx.report("staging", 0.0)
        version_dir, version_names, frames, in_split = _stage_version(client, parsed, scratch_dir)
        ctx.report("staging", 100.0)
        images_dir = data_dir / "images"
        ctx.report("cutting", 0.0)
        names = _cut_frames(ctx, client, parsed, scratch_dir, frames, images_dir)
        ctx.report("cutting", 100.0)
        ctx.check_cancel()
        print(f"[evaluation {label}] run={parsed.model_run_id} split={parsed.split} frames={len(frames)} of {in_split}", flush=True)

        adapter = adapter_for(parsed.family)
        try:
            runner_request = adapter.predict_request(
                weights, images_dir, names, parsed.image_size, confidence=COLLECT_CONFIDENCE, iou=PREDICT_IOU, max_detections=MAX_DETECTIONS,
            )
        except (PredictUnsupported, ValueError) as exc:
            raise _refuse(label, f"the predict request could not be built: {type(exc).__name__}", EVALUATION_UNSUPPORTED) from exc
        runner_request.update({"model_dir": str(work_dir / "model-out"), "home_dir": str(work_dir / "home")})
        request_file, result_file, events_file = work_dir / "request.json", work_dir / "result.json", work_dir / "events.jsonl"
        request_file.write_text(json.dumps(runner_request), encoding="utf-8")

        ctx.report("predicting", 0.0)
        runner_output = (scratch_dir / "runner-output.log").open("wb")
        process = None
        try:
            try:
                process = _start_sandboxed(ctx, runner, label, request_file, result_file, events_file, work_dir, data_dir, {}, runner_output, boundary)
            except NonRetryable as exc:  # the training texts say to move the run to the cloud, which an evaluation never does
                raise NonRetryable(refused) from exc
            _wait(ctx, process, work_dir, events_file, label, scratch_dir / "runner-output.log")
        finally:
            if process is not None:
                process.stop()  # always the whole group, also when the leader exited on its own
            runner_output.close()
            if process is not None and process.returncode not in (0, None):
                _log_runner_output(label, scratch_dir / "runner-output.log")
        if ctx.cancelled:
            raise Cancelled()
        if not process.group_clean:
            print(f"[evaluation {label}] a process of the runner could not be stopped", flush=True)
            raise NonRetryable(EVALUATION_FAILED)
        if getattr(process, "disk_limit_exceeded", False):
            print(f"[evaluation {label}] the runner wrote too much to the disk", flush=True)
            raise NonRetryable(EVALUATION_FAILED)
        if process.returncode != 0:
            print(f"[evaluation {label}] the runner exited with code {process.returncode}", flush=True)
            raise NonRetryable(EVALUATION_FAILED)

        ctx.report("scoring", 0.0)
        found, device = _read_outcome(parsed, work_dir, result_file, names, images_dir, label)
        document = _score(parsed, version_dir, version_names, found, in_split, device, label)
        ctx.check_cancel()

        ctx.report("uploading", 0.0)
        pictures = _worst_pictures(document, images_dir, label)
        for index, data in pictures:
            _upload_package_file(client, parsed.artifact_container, keys.evaluation_frame_key(parsed.job_id, parsed.evaluation_id, index), data, FRAME_TYPE)
        raw = json.dumps(document, allow_nan=False, separators=(",", ":")).encode("utf-8")
        _upload_package_file(client, parsed.artifact_container, keys.evaluation_document_key(parsed.job_id, parsed.evaluation_id), raw, DOCUMENT_TYPE)
        print(f"[evaluation {label}] uploaded frames={len(pictures)} size={len(raw)}", flush=True)
        ctx.report("uploading", 100.0)
        return {
            "document": DOCUMENT_FILE,
            "frames": len(pictures),
            "sampled": bool(document["frames"]["sampled"]),
            "metrics": dict(document["metrics"]),
        }


# -- the request ------------------------------------------------------------------------------------------------------------------


def _clean(value, limit: int = 300) -> str:
    """Text that came from the request or from an exception, safe for one log line: printable characters only, quoted, and short."""
    return repr("".join(c if c.isprintable() else "?" for c in str(value)[:limit]))


def _refuse(label: str, reason: str, text: str) -> NonRetryable:
    print(f"[evaluation {_clean(label, 60)}] refused: {reason}", flush=True)
    return NonRetryable(text)


def check_request(ctx: RunContext) -> EvaluationRequest:
    """The message's fields checked against this worker's own contract and key rules. Every refusal is NonRetryable, before any blob call."""
    request = ctx.request
    label = str(request.get("evaluation_id"))[:40]

    def text(name: str, pattern: re.Pattern | None = None, limit: int = 300) -> str:
        value = request.get(name)
        if not isinstance(value, str) or not value or len(value) > limit or (pattern is not None and pattern.fullmatch(value) is None):
            raise _refuse(label, f"'{name}' is missing or not valid", EVALUATION_FAILED)
        return value

    evaluation_id = text("evaluation_id", keys.EVALUATION_ID)
    model_run_id = text("model_run_id", RUN_ID)
    family_id, task = text("family", limit=100), text("task", limit=40)
    container, version_container = text("artifact_container", CONTAINER), text("version_container", CONTAINER)
    version_id, split = text("version_id", VERSION_ID), text("split", limit=10)
    weights_key, weights_sha256 = text("weights_key"), text("weights_sha256", SHA256)
    origin, version_prefix, evaluation_prefix = text("weights_origin", limit=20), text("version_prefix"), text("evaluation_prefix")
    if ctx.attempt_id != evaluation_id:
        raise _refuse(evaluation_id, "the evaluation id is not the one this run was started for", EVALUATION_FAILED)
    size, max_frames = request.get("image_size"), request.get("max_frames")
    if isinstance(size, bool) or not isinstance(size, int) or not 32 <= size <= 4096:
        raise _refuse(evaluation_id, "the image size is not valid", EVALUATION_FAILED)
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or not 1 <= max_frames <= MAX_FRAMES:
        raise _refuse(evaluation_id, "the frame limit is not valid", EVALUATION_FAILED)
    if split not in SPLITS:
        raise _refuse(evaluation_id, "the split is not known", EVALUATION_FAILED)
    if origin not in WEIGHTS_ORIGINS:
        raise _refuse(evaluation_id, "the weights origin is not known", EVALUATION_FAILED)
    if origin == "machine" and not env_str("OCCIPLAB_RUN_DIR"):
        # Weights a user's machine wrote are never unpickled in the cloud, whatever the message says.
        raise _refuse(evaluation_id, "weights written on a machine are not evaluated in the cloud", EVALUATION_FAILED)
    names = request.get("class_names")
    if not isinstance(names, list) or not 1 <= len(names) <= MAX_CLASSES or len(set(map(str, names))) != len(names) or any(
        not isinstance(n, str) or not 0 < len(n) <= MAX_CLASS_NAME or n != safe_class_label(n) for n in names
    ):
        raise _refuse(evaluation_id, "the class names are not valid", EVALUATION_FAILED)
    from cvf_core.settings import load_worker_settings

    configured = load_worker_settings().blob
    # The containers are the worker's own, never the message's: the workload grant opens exactly these.
    if container != configured.training_container or version_container != configured.dataset_version_container:
        raise _refuse(evaluation_id, "a container is not the one this worker is configured for", EVALUATION_FAILED)
    video = request.get("source_video")
    if not isinstance(video, dict) or not _plain_blob(video.get("container"), video.get("key")) or not (
        video.get("etag") is None or (isinstance(video["etag"], str) and 0 < len(video["etag"]) <= 200)
    ):
        raise _refuse(evaluation_id, "the source video is not valid", VIDEO_UNAVAILABLE)
    if video["container"] != configured.video_container:
        raise _refuse(evaluation_id, "the source video is not in the video container", VIDEO_UNAVAILABLE)

    # The family and what it can do come from this worker's own contract, never from the message.
    family = load_training_contract().family(family_id)
    if family is None or family.evaluation is None or family.task != task:
        raise _refuse(evaluation_id, f"family {_clean(family_id, 60)} is not evaluated", EVALUATION_UNSUPPORTED)
    try:
        adapter_for(family_id).predict_request(
            Path("weights"), Path("images"), ["000000.jpg"], size, confidence=COLLECT_CONFIDENCE, iou=PREDICT_IOU, max_detections=MAX_DETECTIONS,
        )  # the adapter must agree with the contract
    except (PredictUnsupported, ValueError) as exc:
        raise _refuse(evaluation_id, f"the adapter of {_clean(family_id, 60)} does not predict", EVALUATION_UNSUPPORTED) from exc
    try:
        expected_weights = keys.training_key(model_run_id, "models/best.pt")
        expected_prefix = keys.evaluation_prefix(ctx.job_id, evaluation_id)
        expected_version = keys.version_prefix(ctx.job_id, version_id)
    except ValueError as exc:
        raise _refuse(evaluation_id, "the keys cannot be derived", EVALUATION_FAILED) from exc
    if weights_key != expected_weights or evaluation_prefix != expected_prefix or version_prefix != expected_version:
        raise _refuse(evaluation_id, "a key does not belong to the run, the job or the version", EVALUATION_FAILED)
    return EvaluationRequest(
        ctx.job_id, evaluation_id, model_run_id, family_id, task, tuple(names), size, weights_key, weights_sha256, origin, version_id,
        version_container, version_prefix, {"container": video["container"], "key": video["key"], "etag": video.get("etag")}, split,
        evaluation_prefix, container, max_frames, tuple(family.evaluation.metrics),
    )


def _plain_blob(container, key) -> bool:
    """A container name and a blob key that are plain text: no control character, backslash or ``..`` segment."""
    if not isinstance(container, str) or CONTAINER.fullmatch(container) is None:
        return False
    return (
        isinstance(key, str) and 0 < len(key) <= 1024 and key.isprintable() and "\\" not in key and not key.startswith("/")
        and ".." not in key.split("/")
    )


# -- staging -----------------------------------------------------------------------------------------------------------------------


def _stage_weights(client, parsed: EvaluationRequest, data_dir: Path) -> Path:
    """Download ``models/best.pt`` into the run's data folder (at most 1 GiB) and check it is the file the API hashed."""
    folder = data_dir / "weights"
    folder.mkdir(exist_ok=True)
    target = folder / WEIGHTS_FILE
    label = parsed.evaluation_id
    size = client.get_size(parsed.artifact_container, parsed.weights_key)
    if size is None:
        raise _refuse(label, "the weights blob is missing", EVALUATION_FAILED)
    if size > MAX_EXTERNAL_WEIGHTS_BYTES:
        raise _refuse(label, "the weights blob is larger than 1 GiB", EVALUATION_FAILED)
    try:
        client.download(parsed.artifact_container, parsed.weights_key, target)
    except FileNotFoundError as exc:
        raise _refuse(label, "the weights blob is missing", EVALUATION_FAILED) from exc
    if not target.is_file() or target.is_symlink() or target.stat().st_size > MAX_EXTERNAL_WEIGHTS_BYTES:
        target.unlink(missing_ok=True)
        raise _refuse(label, "the downloaded weights are not acceptable", EVALUATION_FAILED)
    _, digest = sha256_file(target)
    if digest != parsed.weights_sha256:
        target.unlink(missing_ok=True)
        raise _refuse(label, "the weights do not match the checksum the API sent", WEIGHTS_CHANGED)
    return target


def _bounded_download(client, container: str, key: str, target: Path, cap: int, label: str, what: str, text: str, **kwargs) -> bool:
    """Download one blob after its size is checked against ``cap`` and check the file again once it is on disk. False when the blob is absent."""
    size = client.get_size(container, key)
    if size is None:
        return False
    if size > cap:
        raise _refuse(label, f"{what} is larger than {cap} bytes", text)
    try:
        client.download(container, key, target, **kwargs)
    except FileNotFoundError:
        return False
    if not target.is_file() or target.is_symlink() or target.stat().st_size > cap:
        target.unlink(missing_ok=True)
        raise _refuse(label, f"{what} is not acceptable once downloaded", text)
    return True


def _read_json(path: Path, limit: int):
    try:
        if path.is_symlink() or path.stat().st_size > limit:
            return None
        return json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        return None


def _split_frames(split_file: Path, which: str) -> set[int] | None:
    """The frame numbers of ``which`` (``val``, ``train`` or both for ``all``) in the version's ``split.json``; None when it cannot be read."""
    document = _read_json(split_file, MAX_SPLIT_BYTES)
    if not isinstance(document, dict):
        return None
    found: set[int] = set()
    for name in ("train", "val") if which == "all" else (which,):
        listed = document.get(name)
        if not isinstance(listed, list) or any(isinstance(f, bool) or not isinstance(f, int) or f < 0 for f in listed):
            return None
        found.update(listed)
    return found


def _spread(frames: list[int], limit: int) -> list[int]:
    """At most ``limit`` of the sorted ``frames``, evenly spaced and always the same ones."""
    if len(frames) <= limit:
        return frames
    return [frames[(i * len(frames)) // limit] for i in range(limit)]


def _stage_version(client, parsed: EvaluationRequest, scratch_dir: Path) -> tuple[Path, list[str], list[int], int]:
    """The version's labels, split and objects staged by the names the workload grant opens; returns the folder, the version's class names,
    the frames to evaluate (the split's frames that have a label file, spread evenly above ``max_frames``) and how many the split holds."""
    from cvf_core.blob import StagingArea
    from cvf_core.settings import load_worker_settings

    label = parsed.evaluation_id
    version_dir = scratch_dir / "version"
    version_dir.mkdir(parents=True, exist_ok=True)
    container, prefix = parsed.version_container, parsed.version_prefix
    staging = StagingArea(client, load_worker_settings())
    listed = [
        b for b in client.list_blobs(container, f"{prefix}labels/")
        if "/" not in str(b["name"])[len(prefix) + 7:] and str(b["name"]).endswith(".txt")
    ]
    if len(listed) > MAX_LABEL_FILES or sum(int(b["size"]) for b in listed) > MAX_LABELS_TOTAL_BYTES or any(int(b["size"]) > MAX_LABEL_BYTES for b in listed):
        raise _refuse(label, "the version's labels are larger than the limits", EVALUATION_FAILED)
    staging.stage_prefix(container, f"{prefix}labels/", version_dir / "labels", include=lambda rel: "/" not in rel and rel.endswith(".txt"))
    staged = [p for p in (version_dir / "labels").glob("*.txt")]
    if any(p.is_symlink() or p.stat().st_size > MAX_LABEL_BYTES for p in staged) or sum(p.stat().st_size for p in staged) > MAX_LABELS_TOTAL_BYTES:
        raise _refuse(label, "the staged labels are larger than the limits", EVALUATION_FAILED)
    for name, cap in (("objects.json", MAX_JSON_BYTES), ("split.json", MAX_SPLIT_BYTES)):
        _bounded_download(client, container, f"{prefix}{name}", version_dir / name, cap, label, name, EVALUATION_FAILED)
    names = dataset_class_names(version_dir)
    version_names = [names[raw] for raw in sorted(names)]
    try:
        build_class_map(list(parsed.class_names), version_names)
    except ValueError as exc:
        raise _refuse(label, f"the model and the version cannot be matched: {_clean(exc)}", EVALUATION_FAILED) from exc
    wanted = _split_frames(version_dir / "split.json", parsed.split)
    labelled = {int(path.stem) for path in (version_dir / "labels").glob("*.txt") if path.stem.isdigit()}
    frames = sorted(labelled & wanted) if wanted is not None else []
    if not frames:
        raise _refuse(label, "the split has no frame with a label file", NO_FRAMES)
    return version_dir, version_names, _spread(frames, parsed.max_frames), len(frames)


def _cut_frames(ctx: RunContext, client, parsed: EvaluationRequest, scratch_dir: Path, frames: list[int], images_dir: Path) -> list[str]:
    """The source video pinned to its version, and the frames cut from it by core: returns the picture names, in frame order."""
    from cvf_core.blob.client import BlobModifiedError

    label = parsed.evaluation_id
    video = parsed.source_video
    target = scratch_dir / "source-video-file"
    try:
        found = _bounded_download(
            client, video["container"], video["key"], target, MAX_VIDEO_BYTES, label, "the source video", VIDEO_UNAVAILABLE,
            etag=video.get("etag") or None,
        )
    except BlobModifiedError as exc:
        raise _refuse(label, f"the source video cannot be fetched ({type(exc).__name__})", VIDEO_UNAVAILABLE) from exc
    if not found:
        raise _refuse(label, "the source video cannot be fetched (missing)", VIDEO_UNAVAILABLE)

    def progress(done: int, total: int) -> None:
        ctx.check_cancel()
        ctx.report("cutting", 100.0 * done / max(total, 1))

    try:
        cut_frames(target, frames, images_dir, progress)
    except RuntimeError as exc:
        raise _refuse(label, f"the frames could not be cut: {type(exc).__name__}", VIDEO_UNAVAILABLE) from exc
    finally:
        target.unlink(missing_ok=True)
    names = [f"{frame:06d}.jpg" for frame in frames]
    if any(not (images_dir / name).is_file() for name in names):
        raise _refuse(label, "a frame was not written", VIDEO_UNAVAILABLE)
    return names


# -- running the runner ------------------------------------------------------------------------------------------------------------


def _stage_from_events(events_file: Path) -> tuple[str, float] | None:
    """The runner's latest progress line, only when its message is the one stage this worker reports for it."""
    try:
        with events_file.open("rb") as stream:
            data = stream.read(MAX_EVENTS_BYTES)
    except OSError:
        return None
    latest = None
    for line in data.splitlines():
        record = parse_event_line(line, ())
        if record is not None and record.get("message") in WORKER_STAGES:
            latest = (record["message"], float(record.get("percent", 0.0)))
    return latest


def _wait(ctx: RunContext, process, work_dir: Path, events_file: Path, label: str, log_file: Path | None = None) -> None:
    """Poll the runner until it ends. Cancel, the deadline and a ``model-out`` over its size cap each stop the whole group."""
    deadline = time.monotonic() + EVALUATION_DEADLINE_SECONDS
    reported = None
    while process.poll() is None:
        if ctx.cancelled:
            process.stop()
            raise Cancelled()
        if time.monotonic() >= deadline:
            process.stop()
            print(f"[evaluation {label}] the runner exceeded {EVALUATION_DEADLINE_SECONDS} seconds and was stopped", flush=True)
            raise NonRetryable(EVALUATION_FAILED)
        if _used_bytes(work_dir, log_file) > MAX_MODEL_OUT_BYTES:
            process.stop()
            print(f"[evaluation {label}] the runner's output grew past its limit and it was stopped", flush=True)
            raise NonRetryable(EVALUATION_FAILED)
        stage = _stage_from_events(events_file)
        if stage is not None and stage != reported:
            reported = stage
            ctx.report(stage[0], stage[1])
        time.sleep(POLL_SECONDS)
    stage = _stage_from_events(events_file)
    if stage is not None and stage != reported:
        ctx.report(stage[0], stage[1])


# -- what the runner left ----------------------------------------------------------------------------------------------------------


def _plain_file(path: Path) -> bool:
    """A regular file with one name, not a link or a reparse point."""
    try:
        info = os.lstat(path)
        return stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and not training_handler._is_reparse(path)
    except OSError:
        return False


def _device_of(result_file: Path) -> str | None:
    """The device the runner says it used, when it is one of the two this worker knows; None otherwise."""
    document = _read_json(result_file, MAX_RESULT_BYTES)
    device = document.get("device") if isinstance(document, dict) else None
    return device if device in DEVICES else None


def _read_outcome(parsed: EvaluationRequest, work_dir: Path, result_file: Path, names: list[str], images_dir: Path, label: str) -> tuple[dict, str | None]:
    """Everything the worker accepts from the runner, or a NonRetryable with the closed text. Nothing is scored or uploaded before this passes."""
    from PIL import Image

    model_out = work_dir / "model-out"
    try:
        _check_runner_output(work_dir, label)  # a real folder of plain files and folders, no link of any kind
    except NonRetryable:
        raise NonRetryable(EVALUATION_FAILED) from None
    result = parse_result(result_file, model_out)
    if result is None or result.status != "completed":
        raise _refuse(label, "the result file is missing, refused or not completed", EVALUATION_FAILED)
    names_file, predictions_file = model_out / "names.json", model_out / "predictions.jsonl"
    if not _plain_file(names_file) or not _plain_file(predictions_file):
        raise _refuse(label, "names.json or predictions.jsonl is not one plain file", EVALUATION_FAILED)
    reported = _read_json(names_file, MAX_NAMES_BYTES)
    if not isinstance(reported, dict) or set(reported) != {"names"} or reported["names"] != list(parsed.class_names):
        # In order, not as a set: a permuted list would score the right numbers against the wrong names.
        raise _refuse(label, "the model's class names are not the ones the evaluation was started with", EVALUATION_FAILED)
    limit = min(MAX_PREDICTION_FILE_BYTES, len(names) * MAX_LINE_BYTES)
    found = read_prediction_file(predictions_file, names, len(parsed.class_names), MAX_DETECTIONS, max_bytes=limit)
    if found is None:
        raise _refuse(label, "the predictions file is not one valid line per picture", EVALUATION_FAILED)
    for name, line in found.items():
        # The size in a line is the runner's word; the picture the worker cut is the truth.
        try:
            with Image.open(images_dir / name) as picture:
                real = picture.size
        except (OSError, ValueError) as exc:
            raise _refuse(label, f"a cut frame cannot be read ({type(exc).__name__})", EVALUATION_FAILED) from exc
        if real != (line["width"], line["height"]):
            raise _refuse(label, "a predictions line gives a size other than the frame's", EVALUATION_FAILED)
    return found, _device_of(result_file)


def _truths(path: Path, remap: dict[int, int]) -> list[tuple[int, tuple[float, float, float, float]]]:
    """The version's boxes of one frame as ``(version class id, (x1, y1, x2, y2))`` in 0..1; rows of an unknown class or with no area are left out."""
    try:
        if path.is_symlink() or path.stat().st_size > MAX_LABEL_BYTES:
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    rows = []
    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            raw, cx, cy, w, h = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            continue
        if raw not in remap or not all(v == v and abs(v) != float("inf") for v in (cx, cy, w, h)):
            continue
        box = tuple(min(1.0, max(0.0, v)) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        if box[0] < box[2] and box[1] < box[3]:
            rows.append((remap[raw], box))
    return rows


def _score(
    parsed: EvaluationRequest, version_dir: Path, version_names: list[str], found: dict, in_split: int, device: str | None, label: str,
) -> dict:
    """Core's scorer over the staged labels and the parsed predictions; the returned document has passed core's own reader."""
    remap = class_id_remap(version_dir)
    frames = []
    for name in sorted(found):
        line = found[name]
        frames.append(FrameData(
            frame=int(name.split(".")[0]), width=line["width"], height=line["height"],
            truths=_truths(version_dir / "labels" / f"{int(name.split('.')[0]):06d}.txt", remap),
            predictions=[(d["classId"], d["confidence"], tuple(d["box"])) for d in line["detections"]],
        ))
    try:
        return evaluation_document(
            evaluation_id=parsed.evaluation_id, split=parsed.split, model_names=list(parsed.class_names), version_names=version_names,
            frames=frames, frames_in_split=in_split, collect_confidence=COLLECT_CONFIDENCE, max_detections=MAX_DETECTIONS,
            image_size=parsed.image_size, metric_ids=list(parsed.metrics), device=device,
        )
    except ValueError as exc:
        raise _refuse(label, f"the scorer refused the frames: {_clean(exc)}", EVALUATION_FAILED) from exc


def _worst_pictures(document: dict, images_dir: Path, label: str) -> list[tuple[int, bytes]]:
    """The document's worst frames as clean JPEGs of at most 1,280 px, re-encoded from the frames this worker cut itself."""
    from PIL import Image

    pictures = []
    for row in document["worst"]:
        try:
            with Image.open(images_dir / f"{row['frame']:06d}.jpg") as picture:
                data = predictions.clean_jpeg(picture)
        except (OSError, ValueError) as exc:
            raise _refuse(label, f"a worst frame cannot be read ({type(exc).__name__})", EVALUATION_FAILED) from exc
        if data is None:
            raise _refuse(label, "a worst frame does not fit the size limit", EVALUATION_FAILED)
        pictures.append((row["index"], data))
    return pictures
