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
import sys
import time
from pathlib import Path

from workers.envconfig import env_flag, jobs_dir
from common_logging.worker_log import get_worker_publisher

# This file lives in backend/workers/services/; the one-shot worker it spawns
# is its sibling one level up in backend/workers/.
SERVICE_DIR = Path(__file__).resolve().parent
WORKERS_DIR = SERVICE_DIR.parent
JOBS_DIR = jobs_dir()
WORKER_SCRIPT = Path(
    os.environ.get("TRAINING_WORKER_SCRIPT", str(WORKERS_DIR / "training_worker.py"))
)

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


def _result_file(run_id: str) -> Path:
    return JOBS_DIR / f"{run_id}.result.json"


def _write_result(run_id: str, payload: dict) -> None:
    result_file = _result_file(run_id)
    temporary_file = result_file.with_name(f"{result_file.name}.tmp")
    temporary_file.write_text(json.dumps(payload), encoding="utf-8")
    temporary_file.replace(result_file)


def _log_file(run_id: str) -> Path:
    return JOBS_DIR / f"{run_id}.log.jsonl"


def _stop_file(run_id: str) -> Path:
    return JOBS_DIR / f"{run_id}.stop"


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


def _abandon_runs_from_previous_run() -> None:
    """Mark runs left by an interrupted service as terminal (no retry)."""
    for train_file in JOBS_DIR.glob("*.train.json"):
        run_id = train_file.name.removesuffix(".train.json")
        _write_result(run_id, {
            "status": "failed",
            "returncode": 130,
            "error": "Run abandoned after training service restart",
        })
        train_file.unlink(missing_ok=True)
        (JOBS_DIR / f"{run_id}.running").unlink(missing_ok=True)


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


def run_train(train_file: Path) -> None:
    request = json.loads(train_file.read_text(encoding="utf-8"))
    run_id = request["run_id"]
    result_file = _result_file(run_id)
    log_file = _log_file(run_id)
    log_file.unlink(missing_ok=True)
    tenant_id = request.get("tenant_id")

    try:
        if _stop_file(run_id).exists():
            _write_result(run_id, {
                "status": "cancelled",
                "returncode": 130,
                "error": "Training stopped by user",
            })
            return
        process = subprocess.Popen(
            [
                sys.executable,
                str(WORKER_SCRIPT),
                str(train_file),
                str(result_file),
                str(log_file),
            ],
            start_new_session=os.name != "nt",
        )
        tail_state = {"offset": 0, "seq": 0}
        while process.poll() is None:
            if _stop_file(run_id).exists():
                _terminate_worker(process)
                _write_result(run_id, {
                    "status": "cancelled",
                    "returncode": 130,
                    "error": "Training stopped by user",
                })
                return
            _tail_training_log(run_id, log_file, tenant_id, tail_state)
            time.sleep(0.5)
        _tail_training_log(run_id, log_file, tenant_id, tail_state)
    except Exception as exc:  # noqa: BLE001 - a crash still yields a result file
        _write_result(run_id, {
            "status": "failed",
            "returncode": 1,
            "error": f"Training worker could not be started: {exc}",
        })
    finally:
        # One-shot queue entry: never leave it available for retry.
        train_file.unlink(missing_ok=True)
        (JOBS_DIR / f"{run_id}.running").unlink(missing_ok=True)
        _stop_file(run_id).unlink(missing_ok=True)


def main() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    # Start the process-wide log publisher (NATS). Never raises; when
    # disabled or unreachable, the JSONL file + API-side tail cover it.
    get_worker_publisher(
        TRAINING_LOG_SERVICE,
        enabled=env_flag("LOG_NATS_ENABLED", True),
    )
    _abandon_runs_from_previous_run()

    def signal_handler(sig, frame):  # noqa: ARG001 - graceful shutdown
        print(f"Received signal {sig}, stopping training service", flush=True)
        sys.exit(0)

    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    print("Training service started; watching for *.train.json", flush=True)
    while True:
        for train_file in sorted(JOBS_DIR.glob("*.train.json")):
            run_id = train_file.name.removesuffix(".train.json")
            run_flag = JOBS_DIR / f"{run_id}.running"
            # Claim before processing so a second loop/process can't double-run.
            try:
                run_flag.touch(exist_ok=False)
            except FileExistsError:
                continue
            try:
                run_train(train_file)
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                print(f"Training service error for {run_id}: {exc}", flush=True)
                _write_result(run_id, {
                    "status": "failed",
                    "returncode": 1,
                    "error": str(exc),
                })
                train_file.unlink(missing_ok=True)
                run_flag.unlink(missing_ok=True)
        time.sleep(1.0)


if __name__ == "__main__":
    main()
