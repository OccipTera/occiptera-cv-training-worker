"""The neutral seam between the training handler and any framework runner.

A training family (``cvf_core.domain.training_contract``) describes its parameters framework
neutrally; an adapter maps those values onto one framework's own training arguments and reads
the framework's results back. The worker holds no framework knowledge beyond its adapter.
"""

from pathlib import Path
from typing import Protocol


class TrainingAdapter(Protocol):
    """Maps the neutral training parameters of one family onto a framework, and reads results back."""

    family: str

    def framework_args(self, parameters: dict) -> dict:
        """The framework's own training arguments, from the neutral ``parameters`` map."""
        ...

    def epoch_metrics(self, trainer) -> dict[str, float]:
        """Contract metric ids to numbers for one finished epoch."""
        ...

    def result_documents(self, trainer, class_names: list[str], out_dir: Path | None = None) -> list[dict]:
        """The typed result documents the trainer produced.

        The files a document lists go under ``out_dir``; without it, documents that need files are left out. A
        document that cannot be made is left out rather than raised.
        """
        ...
