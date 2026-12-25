"""The Ultralytics oriented-box adapter: the ``ultralytics.obb`` family.

Oriented boxes share the detection adapter's framework arguments, confusion matrix and sample predictions (the
drawing already follows a result's rotated corners); the family adds the angle loss.
"""

from collections.abc import Sequence
from pathlib import Path

from training_worker.adapters.base import ExportUnsupported
from training_worker.adapters.ultralytics import UltralyticsDetectAdapter


class UltralyticsObbAdapter(UltralyticsDetectAdapter):
    """Maps the neutral parameters of the ``ultralytics.obb`` family onto YOLO training arguments."""

    family = "ultralytics.obb"
    predict_task = None  # not evaluated yet: its family declares no 'evaluation'
    # The detection tables widened with the angle loss; the ``(B)`` metrics keep their names for rotated boxes.
    _train_losses = {**UltralyticsDetectAdapter._train_losses, "angle_loss": "trainAngleLoss"}
    _validation_metrics = {**UltralyticsDetectAdapter._validation_metrics, "val/angle_loss": "valAngleLoss"}

    def export_request(self, fmt: str, weights: Path, samples: Sequence[Path], image_size: int) -> dict:
        """The export runner only knows detection and segmentation outputs, so an oriented-box model is not exported yet."""
        raise ExportUnsupported(f"{self.family} cannot be exported yet")
