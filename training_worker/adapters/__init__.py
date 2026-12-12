"""Training adapters: map the neutral training parameters onto a framework.

``adapter_for`` picks the adapter for a request's training family; a request without a family
means the default family, Ultralytics detection.
"""

from training_worker.adapters.base import TrainingAdapter
from training_worker.adapters.ultralytics import UltralyticsDetectAdapter

__all__ = ["TrainingAdapter", "UltralyticsDetectAdapter", "adapter_for"]


def adapter_for(family: str | None) -> TrainingAdapter:
    """The adapter for ``family``; ``None`` means the default family, Ultralytics detection."""
    if family is None or family == "ultralytics.detect":
        return UltralyticsDetectAdapter()
    raise ValueError(f"unknown training family '{family}'")
