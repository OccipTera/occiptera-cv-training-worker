"""Model export handler for the queue runner (workspace #236): a run's weights to ONNX, checked, then uploaded.

The weights file is a pickle, so it is loaded only by the export runner (``cvf_runners/export/run_export.py``) inside the OS
sandbox, never in this process. The handler checks the request against the worker's own contract before anything is downloaded,
stages the weights (checked against the API's SHA-256) and a few sample pictures in the run's ``scratch/data``, starts the runner and
reads what it left behind as untrusted data: a strict result file, one plain ``model.onnx``, a parity record that says ``passed``.
The file is uploaded only when every check holds. The worker never parses the ONNX.

Only the closed texts below leave this worker as failure reasons. Logs carry the run id, the export id, the format and the exception class.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import stat
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from cvf_core.blob import keys
from cvf_core.domain.model_package import EXPORT_ID, export_name, sha256_file
from cvf_core.domain.runner_protocol import parse_event_line, parse_result
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.worker.envconfig import env_str
from cvf_core.worker.runner import Cancelled, NonRetryable, RunContext
from training_worker import sandbox
from training_worker.adapters import ExportUnsupported, adapter_for
from training_worker.handlers import training as training_handler
from training_worker.handlers.training import (
    MAX_EXTERNAL_WEIGHTS_BYTES,
    _check_runner_output,
    _close_boundary,
    _log_runner_output,
    _start_sandboxed,
    _upload_package_file,
    legacy_blob_client,
)
from training_worker.runners import EXPORT_RUNNER_ID, RUNNERS

# The failure reasons, a closed set: the API accepts only these, and a runner's own text is never sent.
EXPORT_UNSUPPORTED = "This model family cannot be exported to this format."
WEIGHTS_CHANGED = "The weights changed since the export was requested. Open the model page and try again."
PARITY_FAILED = "The ONNX model did not reproduce the trained model's predictions, so it is not offered."
EXPORT_FAILED = "The model could not be exported."
SANDBOX_UNAVAILABLE_EXPORT = "The export could not be confined on the cloud worker, so it did not start."
SANDBOX_UNAVAILABLE_EXPORT_MACHINE = (
    "This machine cannot confine the export. Exports of models trained on your machines need a Windows machine with the connector."
)

MODEL_FILE = "model.onnx"
CONTENT_TYPE = "application/octet-stream"
SAMPLES_PREFIX = "results/predictions/"
SAMPLE_EXTENSIONS = (".jpg", ".jpeg", ".png")
MAX_LISTED_SAMPLES = 200
MAX_SAMPLES = 8
MAX_SAMPLE_BYTES = 5 * 1024 * 1024
MAX_SAMPLES_BYTES = 40 * 1024 * 1024
MAX_ONNX_BYTES = 2 * 1024 ** 3
MAX_MODEL_OUT_BYTES = int(2.2 * 1024 ** 3)
EXPORT_DEADLINE_SECONDS = 10 * 60
POLL_SECONDS = 1.0
MAX_RESULT_BYTES = 1024 * 1024
MAX_EVENTS_BYTES = 64 * 1024
RTOL = 0.001
ATOL = 0.001
WORKER_STAGES = ("converting", "verifying")
FRAMEWORKS = ("ultralytics", "torch", "onnx", "onnxruntime")
VERSION_TEXT = re.compile(r"[A-Za-z0-9._+-]{1,40}", re.ASCII)
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", re.ASCII)
SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)
CONTAINER = re.compile(r"[a-z0-9][a-z0-9-]{1,62}", re.ASCII)
WEIGHTS_ORIGINS = ("cloud", "machine")
MAX_OPSET = 40


@dataclass(frozen=True)
class ExportRequest:
    """The fields of a ``model.export`` message after the worker's own checks."""

    training_run_id: str
    export_id: str
    family: str
    format: str
    extension: str
    base_model: str
    image_size: int
    weights_key: str
    weights_sha256: str
    export_key: str
    weights_origin: str
    container: str


def run_export(ctx: RunContext) -> dict:
    request = dict(ctx.request)
    parsed = check_request(request)
    adapter = adapter_for(parsed.family)
    label = parsed.export_id
    in_connector = bool(env_str("OCCIPLAB_RUN_DIR"))
    refused = SANDBOX_UNAVAILABLE_EXPORT_MACHINE if in_connector else SANDBOX_UNAVAILABLE_EXPORT
    # Fail closed (1 of 3): the weights are loaded only inside a sandbox, so a machine that cannot confine the runner downloads nothing.
    runner = RUNNERS.get(EXPORT_RUNNER_ID)
    if runner is None:
        print(f"[export {label}] the export runner is not installed in this image or bundle", flush=True)
        raise NonRetryable(EXPORT_FAILED)
    status = sandbox.available(connector=in_connector)
    if not status.available:
        print(f"[export {label}] {status.line()}", flush=True)
        raise NonRetryable(refused)

    boundary = None  # Windows: the run's AppContainer, closed when the export ends
    with contextlib.ExitStack() as cleanup, tempfile.TemporaryDirectory(prefix=f"export-{parsed.export_id}-") as scratch:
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
            print(f"[export {label}] sandbox not prepared: {exc}", flush=True)
            raise NonRetryable(refused) from exc

        ctx.report("converting", 0.0)
        ctx.check_cancel()
        client = legacy_blob_client()
        weights = _stage_weights(client, parsed, data_dir)
        samples = _stage_samples(client, parsed, data_dir)
        ctx.check_cancel()

        runner_request = adapter.export_request(parsed.format, weights, samples, parsed.image_size)
        runner_request.update({
            "protocol": 1,
            "run_id": parsed.training_run_id,
            "weights_sha256": parsed.weights_sha256,
            "licence": _licence_code(parsed.base_model),
            "model_dir": str(work_dir / "model-out"),
            "home_dir": str(work_dir / "home"),
        })
        request_file, result_file, events_file = work_dir / "request.json", work_dir / "result.json", work_dir / "events.jsonl"
        request_file.write_text(json.dumps(runner_request), encoding="utf-8")

        runner_output = (scratch_dir / "runner-output.log").open("wb")
        process = None
        try:
            try:
                process = _start_sandboxed(ctx, runner, label, request_file, result_file, events_file, work_dir, data_dir, {}, runner_output, boundary)
            except NonRetryable as exc:  # the training texts say to move the run to the cloud, which an export never does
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
            print(f"[export {label}] a process of the runner could not be stopped", flush=True)
            raise NonRetryable(EXPORT_FAILED)
        if getattr(process, "disk_limit_exceeded", False):
            print(f"[export {label}] the runner wrote too much to the disk", flush=True)
            raise NonRetryable(EXPORT_FAILED)

        if process.returncode != 0:
            print(f"[export {label}] the runner exited with code {process.returncode}", flush=True)
            raise NonRetryable(EXPORT_FAILED)
        ctx.report("verifying", 95.0)
        outcome = _read_outcome(parsed, work_dir, result_file, len(samples), label)
        onnx_file = work_dir / "model-out" / MODEL_FILE
        size, digest = sha256_file(onnx_file)  # the bytes that are uploaded; nothing of the runner is alive to change them
        _upload_package_file(client, parsed.container, parsed.export_key, onnx_file, CONTENT_TYPE)
        print(f"[export {label}] uploaded format={parsed.format} run={parsed.training_run_id} size={size}", flush=True)
        return {
            "file": export_name(parsed.export_id, parsed.extension),
            "size": size,
            "sha256": digest,
            **outcome,
        }


# -- the request ------------------------------------------------------------------------------------------------------------------


def _refuse(label: str, reason: str, text: str) -> NonRetryable:
    print(f"[export {label}] refused: {reason}", flush=True)
    return NonRetryable(text)


def check_request(request: dict) -> ExportRequest:
    """The message's fields checked against this worker's own contract and key rules. Every refusal is NonRetryable, before any download."""
    def text(name: str, pattern: re.Pattern | None = None, limit: int = 300) -> str:
        value = request.get(name)
        if not isinstance(value, str) or not value or len(value) > limit or (pattern is not None and pattern.fullmatch(value) is None):
            raise _refuse(str(request.get("export_id"))[:40], f"'{name}' is missing or not valid", EXPORT_FAILED)
        return value

    export_id = text("export_id", EXPORT_ID)
    run_id = text("training_run_id", RUN_ID)
    family_id, fmt = text("family", limit=100), text("format", limit=40)
    base_model, container = text("base_model", limit=200), text("artifact_container", CONTAINER)
    weights_key, export_key = text("weights_key"), text("export_key")
    weights_sha256, origin = text("weights_sha256", SHA256), text("weights_origin", limit=20)
    size = request.get("image_size")
    if isinstance(size, bool) or not isinstance(size, int) or not 32 <= size <= 2048 or size % 32:
        raise _refuse(export_id, "the image size is not valid", EXPORT_FAILED)
    if origin not in WEIGHTS_ORIGINS:
        raise _refuse(export_id, "the weights origin is not known", EXPORT_FAILED)
    if origin == "machine" and not env_str("OCCIPLAB_RUN_DIR"):
        # Weights a user's machine wrote are never unpickled in the cloud, whatever the message says.
        raise _refuse(export_id, "weights written on a machine are not exported in the cloud", EXPORT_FAILED)

    # The family and its formats come from this worker's own contract, never from the message.
    family = load_training_contract().family(family_id)
    entry = next((e for e in family.exports if e.format == fmt), None) if family is not None else None
    if entry is None:
        raise _refuse(export_id, f"family {family_id[:60]!r} does not export to {fmt[:20]!r}", EXPORT_UNSUPPORTED)
    try:
        adapter_for(family_id).export_request(fmt, Path("weights"), [], size)  # the adapter must agree with the contract
    except (ExportUnsupported, ValueError) as exc:
        raise _refuse(export_id, f"the adapter of {family_id} does not export to {fmt}", EXPORT_UNSUPPORTED) from exc
    try:
        expected_weights = keys.training_key(run_id, "models/best.pt")
        expected_export = keys.package_key(run_id, export_name(export_id, entry.extension))
    except ValueError as exc:
        raise _refuse(export_id, "the keys cannot be derived", EXPORT_FAILED) from exc
    if weights_key != expected_weights or export_key != expected_export:
        raise _refuse(export_id, "a key does not belong to the training run", EXPORT_FAILED)
    return ExportRequest(run_id, export_id, family_id, fmt, entry.extension, base_model, size, weights_key, weights_sha256, export_key, origin, container)


def _licence_code(base_model: str) -> str:
    """The base model's licence id from this worker's own catalogue, for the file's metadata; ``unknown`` when it has none."""
    try:
        from cvf_core.domain.licences import effective_licence

        licence = effective_licence(base_model)
        return licence.code if licence is not None else "unknown"
    except Exception:  # noqa: BLE001 - a model this catalogue does not know still exports
        return "unknown"


# -- staging -----------------------------------------------------------------------------------------------------------------------


def _stage_weights(client, parsed: ExportRequest, data_dir: Path) -> Path:
    """Download ``models/best.pt`` into the run's data folder (at most 1 GiB) and check it is the file the API hashed."""
    folder = data_dir / "weights"
    folder.mkdir(exist_ok=True)
    target = folder / "best.pt"
    label = parsed.export_id
    size = client.get_size(parsed.container, parsed.weights_key)
    if size is None:
        raise _refuse(label, "the weights blob is missing", EXPORT_FAILED)
    if size > MAX_EXTERNAL_WEIGHTS_BYTES:
        raise _refuse(label, "the weights blob is larger than 1 GiB", EXPORT_FAILED)
    try:
        client.download(parsed.container, parsed.weights_key, target)
    except FileNotFoundError as exc:
        raise _refuse(label, "the weights blob is missing", EXPORT_FAILED) from exc
    if not target.is_file() or target.is_symlink() or target.stat().st_size > MAX_EXTERNAL_WEIGHTS_BYTES:
        target.unlink(missing_ok=True)
        raise _refuse(label, "the downloaded weights are not acceptable", EXPORT_FAILED)
    _, digest = sha256_file(target)
    if digest != parsed.weights_sha256:
        target.unlink(missing_ok=True)
        raise _refuse(label, "the weights do not match the checksum the API sent", WEIGHTS_CHANGED)
    return target


def _stage_samples(client, parsed: ExportRequest, data_dir: Path) -> list[Path]:
    """Up to 8 of the run's stored sample pictures in the data folder. None is fine: the runner then makes its own.

    Listed names are capped at 200 and kept only as ``.jpg``, ``.jpeg`` or ``.png`` directly under the prefix; each picture is
    at most 5 MiB and all together at most 40 MiB. The local names are numbers, never the blob's.
    """
    prefix = keys.training_key(parsed.training_run_id, SAMPLES_PREFIX)
    candidates: list[tuple[str, str, int]] = []
    for item in list(client.list_blobs(parsed.container, prefix))[:MAX_LISTED_SAMPLES]:
        name, size = str(item.get("name", "")), item.get("size")
        rest = name[len(prefix):] if name.startswith(prefix) else ""
        suffix = Path(rest).suffix.lower()
        if not rest or "/" in rest or "\\" in rest or suffix not in SAMPLE_EXTENSIONS:
            continue
        if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= MAX_SAMPLE_BYTES:
            continue
        candidates.append((rest, suffix, size))
    folder = data_dir / "samples"
    staged: list[Path] = []
    total = 0
    for rest, suffix, size in sorted(candidates)[:MAX_SAMPLES]:
        if total + size > MAX_SAMPLES_BYTES:
            break
        target = folder / f"{len(staged) + 1}{suffix}"
        try:
            client.download(parsed.container, prefix + rest, target)
        except FileNotFoundError:
            continue  # it went away since the listing
        if not target.is_file() or target.is_symlink() or target.stat().st_size > MAX_SAMPLE_BYTES:
            target.unlink(missing_ok=True)
            continue
        total += target.stat().st_size
        staged.append(target)
    return staged


# -- running the runner --------------------------------------------------------------------------------------------------------


def _folder_bytes(path: Path) -> int:
    """The apparent size of what is under ``path`` (a sparse file counts in full); links are not followed."""
    total = 0
    for folder, dirs, files in os.walk(path, followlinks=False):
        for name in (*dirs, *files):
            try:
                total += os.lstat(os.path.join(folder, name)).st_size
            except OSError:
                continue
    return total


def _used_bytes(work_dir: Path, log_file: Path | None) -> int:
    """Everything the runner can fill: its whole runner folder (output, temp, home) and what it prints."""
    total = _folder_bytes(work_dir)
    try:
        total += os.lstat(log_file).st_size if log_file is not None else 0
    except OSError:
        pass
    return total


def _stage_from_events(events_file: Path) -> tuple[str, float] | None:
    """The runner's latest progress line, only when its message is one of the two stages this worker reports."""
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
    deadline = time.monotonic() + EXPORT_DEADLINE_SECONDS
    reported = None
    while process.poll() is None:
        if ctx.cancelled:
            process.stop()
            raise Cancelled()
        if time.monotonic() >= deadline:
            process.stop()
            print(f"[export {label}] the runner exceeded {EXPORT_DEADLINE_SECONDS} seconds and was stopped", flush=True)
            raise NonRetryable(EXPORT_FAILED)
        if _used_bytes(work_dir, log_file) > MAX_MODEL_OUT_BYTES:
            process.stop()
            print(f"[export {label}] the runner's output grew past its limit and it was stopped", flush=True)
            raise NonRetryable(EXPORT_FAILED)
        stage = _stage_from_events(events_file)
        if stage is not None and stage != reported:
            reported = stage
            ctx.report(stage[0], stage[1])
        time.sleep(POLL_SECONDS)
    stage = _stage_from_events(events_file)
    if stage is not None and stage != reported:
        ctx.report(stage[0], stage[1])


# -- what the runner left ----------------------------------------------------------------------------------------------------------


def _number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _reject_constant(_name: str):
    raise ValueError("not a finite number")


def _read_export_document(result_file: Path) -> dict | None:
    """The ``export`` object of ``result.json``: bounded, not a link, no NaN or infinity; None when it is anything else."""
    try:
        if result_file.is_symlink() or result_file.stat().st_size > MAX_RESULT_BYTES:
            return None
        document = json.loads(result_file.read_bytes().decode("utf-8"), parse_constant=_reject_constant)
    except (OSError, ValueError, RecursionError):
        return None
    export = document.get("export") if isinstance(document, dict) else None
    return export if isinstance(export, dict) else None


def _read_outcome(parsed: ExportRequest, work_dir: Path, result_file: Path, staged: int, label: str) -> dict:
    """Everything the worker accepts from the runner, or a NonRetryable with one of the closed texts. Nothing is uploaded before this passes."""
    model_out = work_dir / "model-out"
    try:
        _check_runner_output(work_dir, label)  # a real folder of plain files and folders, no link of any kind
    except NonRetryable:
        raise NonRetryable(EXPORT_FAILED) from None
    result = parse_result(result_file, model_out)
    if result is None or result.status != "completed" or result.best_weights_file is None:
        raise _refuse(label, "the result file is missing, refused or not completed", EXPORT_FAILED)
    onnx_file = model_out / MODEL_FILE
    if result.best_weights_file != onnx_file.resolve():
        raise _refuse(label, "the result names another file than model.onnx", EXPORT_FAILED)
    try:
        info = os.lstat(onnx_file)
        plain = stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and not training_handler._is_reparse(onnx_file)
    except OSError:
        plain, info = False, None
    if not plain or info is None or not 0 < info.st_size <= MAX_ONNX_BYTES:
        raise _refuse(label, "model.onnx is not one plain file of an acceptable size", EXPORT_FAILED)

    export = _read_export_document(result_file)
    if export is None or set(export) != {"format", "opset", "imageSize", "parity", "frameworkVersions"}:
        raise _refuse(label, "the export record is missing or has other fields", EXPORT_FAILED)
    opset, versions = export["opset"], export["frameworkVersions"]
    if export["format"] != parsed.format or export["imageSize"] != parsed.image_size or isinstance(export["imageSize"], bool):
        raise _refuse(label, "the export record does not match the request", EXPORT_FAILED)
    if isinstance(opset, bool) or not isinstance(opset, int) or not 7 <= opset <= MAX_OPSET:
        raise _refuse(label, "the opset is not valid", EXPORT_FAILED)
    if (
        not isinstance(versions, dict) or set(versions) != set(FRAMEWORKS)
        or any(not isinstance(v, str) or VERSION_TEXT.fullmatch(v) is None for v in versions.values())
    ):
        raise _refuse(label, "the framework versions are not valid", EXPORT_FAILED)

    parity = export["parity"]
    if not isinstance(parity, dict) or set(parity) != {"passed", "images", "source", "maxAbsDiff", "rtol", "atol"}:
        raise _refuse(label, "the parity record has other fields", EXPORT_FAILED)
    images, source, largest = parity["images"], parity["source"], parity["maxAbsDiff"]
    if isinstance(images, bool) or not isinstance(images, int) or not 1 <= images <= MAX_SAMPLES or source not in ("stored", "generated"):
        raise _refuse(label, "the parity record counts or names its pictures wrongly", EXPORT_FAILED)
    if source == "stored" and images > staged:
        raise _refuse(label, "the parity record claims more stored pictures than were staged", EXPORT_FAILED)
    if parity["rtol"] != RTOL or parity["atol"] != ATOL or isinstance(parity["rtol"], bool) or isinstance(parity["atol"], bool):
        raise _refuse(label, "the parity tolerance is not the worker's", EXPORT_FAILED)
    # An output of a YOLO head is a coordinate (up to the image size), a score or a mask value, so a difference that passes the
    # tolerance cannot exceed atol + rtol * image size by much; a larger number is a record that does not add up.
    bound = ATOL + RTOL * 2 * parsed.image_size
    if parity["passed"] is not True or not _number(largest) or largest < 0 or largest > bound:
        raise _refuse(label, "the parity check did not pass", PARITY_FAILED)
    return {
        "format": parsed.format,
        "opset": opset,
        "imageSize": parsed.image_size,
        "parity": {"passed": True, "images": images, "source": source, "maxAbsDiff": float(largest), "rtol": RTOL, "atol": ATOL},
        "frameworkVersions": {name: versions[name] for name in FRAMEWORKS},
    }
