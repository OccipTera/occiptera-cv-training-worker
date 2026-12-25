"""The training worker: YOLO fine-tuning on a GPU.

    python -m training_worker.main
"""

from __future__ import annotations

from cvf_core.queue.messages import JobKind
from cvf_core.worker.main import run_worker

DEFAULT_QUEUES = "jobs-training"


def load_handlers() -> dict:
    # No output here: the bundle build reads the handled workloads from what this function's module prints.
    from training_worker.handlers.evaluation import run_evaluation
    from training_worker.handlers.export import run_export
    from training_worker.handlers.training import run_training

    return {
        JobKind.TRAINING_RUN: run_training,
        JobKind.MODEL_EXPORT: run_export,
        JobKind.MODEL_EVALUATE: run_evaluation,
    }


def announce_sandbox() -> None:
    """One line at start-up: can this worker confine an external runner (a run of one fails closed when it cannot)."""
    from cvf_core.worker.envconfig import env_str
    from training_worker import sandbox

    removed = sandbox.remove_leftovers()  # a crashed run's container profile (Windows); nothing elsewhere
    if removed:
        print(f"[training worker] removed {removed} runner container(s) a crashed run left behind", flush=True)
    print(f"[training worker] {sandbox.available(connector=bool(env_str("OCCIPLAB_RUN_DIR"))).line()}", flush=True)


def main() -> None:
    announce_sandbox()
    run_worker(DEFAULT_QUEUES, load_handlers)


if __name__ == "__main__":
    main()
