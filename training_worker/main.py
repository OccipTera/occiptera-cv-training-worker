"""The training worker: YOLO fine-tuning on a GPU.

    python -m training_worker.main
"""

from __future__ import annotations

from cvf_core.queue.messages import JobKind
from cvf_core.worker.main import run_worker

DEFAULT_QUEUES = "jobs-training"


def load_handlers() -> dict:
    from cvf_core.worker.envconfig import env_str
    from training_worker import sandbox
    from training_worker.handlers.training import run_training

    # One line at start-up: can this worker confine an external runner (a run of one fails closed when it cannot).
    print(f"[training worker] {sandbox.available(connector=bool(env_str("FOUNDRY_RUN_DIR"))).line()}", flush=True)
    return {
        JobKind.TRAINING_RUN: run_training,
    }


def main() -> None:
    run_worker(DEFAULT_QUEUES, load_handlers)


if __name__ == "__main__":
    main()
