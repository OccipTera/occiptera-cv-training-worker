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
import signal
import subprocess
import sys
import time
from pathlib import Path

# This file lives in backend/workers/services/; the one-shot worker it spawns
# is its sibling one level up in backend/workers/.
SERVICE_DIR = Path(__file__).resolve().parent
WORKERS_DIR = SERVICE_DIR.parent
JOBS_DIR = Path(os.environ.get("TRACKING_JOBS_DIR", "/opt/tracking_jobs"))
WORKER_SCRIPT = Path(
    os.environ.get("TRAINING_WORKER_SCRIPT", str(WORKERS_DIR / "training_worker.py"))
)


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


def run_train(train_file: Path) -> None:
    request = json.loads(train_file.read_text(encoding="utf-8"))
    run_id = request["run_id"]
    result_file = _result_file(run_id)
    log_file = _log_file(run_id)
    log_file.unlink(missing_ok=True)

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
        while process.poll() is None:
            if _stop_file(run_id).exists():
                _terminate_worker(process)
                _write_result(run_id, {
                    "status": "cancelled",
                    "returncode": 130,
                    "error": "Training stopped by user",
                })
                return
            time.sleep(0.5)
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
