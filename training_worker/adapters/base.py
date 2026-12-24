"""The neutral seam between the training handler and any framework runner.

A training family (``cvf_core.domain.training_contract``) describes its parameters framework
neutrally; an adapter maps those values onto one framework's own training arguments and reads
the framework's results back. The worker holds no framework knowledge beyond its adapter.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class ExportUnsupported(ValueError):  # noqa: N818 - the name the design gives it
    """The adapter's framework cannot export the family's weights to the requested format."""


class TrainingAdapter(Protocol):
    """Maps the neutral training parameters of one family onto a framework, and reads results back."""

    family: str

    def framework_args(self, parameters: dict) -> dict:
        """The framework's own training arguments, from the neutral ``parameters`` map."""
        ...

    def epoch_metrics(self, trainer) -> dict[str, float]:
        """Contract metric ids to numbers for one finished epoch."""
        ...

    def result_documents(self, trainer, class_names: list[str]) -> list[dict]:
        """The typed result documents the trainer produced."""
        ...

    def sample_predictions(self, trainer, class_names: list[str], weights: Path, out_dir: Path) -> list[dict]:
        """Predict a few frames with ``weights`` after training: the images go under ``out_dir``, the document is returned.

        Called once the run's result is already written, so whatever happens here the run is complete.
        """
        ...

    def export_request(self, fmt: str, weights: Path, samples: Sequence[Path], image_size: int) -> dict:
        """The export runner's request for ``fmt``: the contract's exporter id, the export arguments and the outputs to compare.

        Pure: it reads no file. The framework code that carries it out lives in the export runner, keyed by the exporter id.
        Raises :class:`ExportUnsupported` for a format this adapter does not export to.
        """
        ...
