"""The training worker: YOLO fine-tuning on a GPU.

    python -m training_worker.main
"""

from __future__ import annotations

from cvf_core.queue.messages import JobKind
from cvf_core.worker.main import run_worker

DEFAULT_QUEUES = "jobs-training"


def load_handlers() -> dict:
    # No output here: the bundle build reads the handled workloads from what this function's module prints.
    from training_worker.handlers.training import run_training

    return {
        JobKind.TRAINING_RUN: run_training,
    }


def announce_sandbox() -> None:
    """One line at start-up: can this worker confine an external runner (a run of one fails closed when it cannot)."""
    from cvf_core.worker.envconfig import env_str
    from training_worker import sandbox

    print(f"[training worker] {sandbox.available(connector=bool(env_str("FOUNDRY_RUN_DIR"))).line()}", flush=True)


def main() -> None:
    announce_sandbox()
    run_worker(DEFAULT_QUEUES, load_handlers)


if __name__ == "__main__":
    main()
