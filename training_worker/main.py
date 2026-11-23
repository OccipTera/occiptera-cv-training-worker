"""The training worker: YOLO fine-tuning on a GPU.

    python -m training_worker.main
"""

from __future__ import annotations

from cvf_core.queue.messages import JobKind
from cvf_core.worker.main import run_worker

DEFAULT_QUEUES = "jobs-training"


def load_handlers() -> dict:
    from training_worker.handlers.training import run_training
    return {
        JobKind.TRAINING_RUN: run_training,
    }


def main() -> None:
    run_worker(DEFAULT_QUEUES, load_handlers)


if __name__ == "__main__":
    main()
