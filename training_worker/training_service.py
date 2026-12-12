"""Long-running GPU training service.

Watches the shared ``tracking_jobs`` volume for ``*.train.json`` request files
written by the API, claims each with a ``.running`` marker, and invokes the
one-shot ``training_worker.py`` (ultralytics YOLO fine-tune). The worker
streams progress to ``<run_id>.log.jsonl`` and writes ``<run_id>.result.json``;
the API tails/polls those files.

Mirrors the structure of ``tracking_service.py`` so the two services feel like
siblings and share the same request/result/log file contract.
"""

import json
import os
import re
import signal
import subprocess
from pathlib import Path

from cvf_core.logging.worker_log import get_worker_publisher
from cvf_core.worker.envconfig import env_str

# The one-shot YOLO training script it spawns is its sibling in this package.
SERVICE_DIR = Path(__file__).resolve().parent
WORKER_SCRIPT = Path(env_str("TRAINING_WORKER_SCRIPT", str(SERVICE_DIR / "train_yolo.py")))

TRAINING_LOG_SERVICE = "training-worker"

_EPOCH_HEAD_RE = re.compile(r"^Epoch\s+(\d+)\s*/\s*(\d+)")


EVENT_SINK = None  # queue mode: see tracking_service.EVENT_SINK


def _publish_training_event(
    run_id: str,
    level: str,
    event: str,
    message: str,
    *,
    tenant_id: str | None = None,
    seq: int = 0,
    **metadata,
) -> None:
    """Forward one curated training event to the common logging client.

    Never raises — a publish failure degrades to the JSONL file (which the
    worker writes regardless) and the API-side tail (dual-run window).
    """
    sink = EVENT_SINK
    if sink is not None:
        try:
            sink(level, event, message, tenant_id, seq, metadata)
        except Exception:  # noqa: BLE001
            pass
        return
    try:
        get_worker_publisher(TRAINING_LOG_SERVICE).log(
            level,
            event,
            message,
            job_id=run_id,
            tenant_id=tenant_id,
            seq=seq,
            **metadata,
        )
    except Exception:  # noqa: BLE001 - logging must never take the worker down
        pass


def _terminate_worker(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        process.terminate()
    else:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _map_training_line(record: dict) -> tuple[str, str, dict] | None:
    """Map one curated worker log record to (level, catalogue event, metadata).

    Returns None for lines that carry no user-facing event (the raw line is
    still preserved in the JSONL file and the API-side tail).
    """
    if not record.get("curated"):
        return None
    message = str(record.get("message", "")).strip()
    level = str(record.get("level", "info"))
    percent = record.get("percent")
    if not message:
        return None

    if level == "error" or message.startswith("Training failed:") or message.startswith("Training aborted:"):
        return "error", "training.failed", {"error_category": "unknown"}
    if message.startswith("Training worker starting"):
        return "info", "training.started", {}
    if message.startswith("Training completed"):
        return "info", "training.completed", {}
    if message.startswith("Best checkpoint published"):
        return "info", "worker.output", {}
    if message.startswith("Worker finished successfully"):
        return "info", "worker.output", {}
    # What the run is using, so a user can see the settings that were applied.
    if message.startswith(("Device:", "GPU:", "Training settings:")):
        return "info", "worker.output", {}

    epoch_head = _EPOCH_HEAD_RE.match(message)
    if epoch_head:
        epoch = int(epoch_head.group(1))
        epochs_total = int(epoch_head.group(2))
        metadata: dict = {"epoch": epoch, "epochs_total": epochs_total}
        if isinstance(percent, (int, float)):
            metadata["percent"] = float(percent)
        if "completed" in message:
            return "info", "training.progress", metadata
        # Batch/epoch-start lines: progress ticks when they carry a percent.
        if isinstance(percent, (int, float)):
            return "info", "training.progress", metadata
        return None

    if isinstance(percent, (int, float)):
        # Percent-only ticks (no structured head): forward as progress.
        return "info", "training.progress", {"percent": float(percent)}
    return None


def _tail_training_log(run_id: str, log_file: Path, tenant_id: str | None, state: dict) -> None:
    """Forward new curated lines from the worker's JSONL to NATS.

    The worker subprocess stays untouched (plan §3.6): it writes the file,
    the poller tails it. The API keeps its own tail for the in-memory
    stream during the dual-run window.
    """
    if not log_file.exists():
        return
    try:
        with log_file.open("r", encoding="utf-8") as stream:
            stream.seek(state["offset"])
            for raw in stream:
                line = raw.rstrip("\n")
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                mapped = _map_training_line(record)
                if mapped is None:
                    continue
                level, event, metadata = mapped
                state["seq"] += 1
                _publish_training_event(
                    run_id, level, event, str(record.get("message", "")),
                    tenant_id=tenant_id, seq=state["seq"], **metadata,
                )
            state["offset"] = stream.tell()
    except OSError:
        pass  # file may be mid-write or removed; retry next tick
