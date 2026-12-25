"""Training adapters: map the neutral training parameters onto a framework.

``adapter_for`` picks the adapter for a request's training family; a request without a family
means the default family, Ultralytics detection.
"""

from collections.abc import Callable

from training_worker.adapters.base import ExportUnsupported, PredictUnsupported, TrainingAdapter
from training_worker.adapters.ultralytics import UltralyticsDetectAdapter
from training_worker.adapters.ultralytics_classify import UltralyticsClassifyAdapter
from training_worker.adapters.ultralytics_obb import UltralyticsObbAdapter
from training_worker.adapters.ultralytics_segment import UltralyticsSegmentAdapter

__all__ = [
    "ADAPTERS",
    "DEFAULT_FAMILY",
    "ExportUnsupported",
    "PredictUnsupported",
    "TrainingAdapter",
    "UltralyticsClassifyAdapter",
    "UltralyticsDetectAdapter",
    "UltralyticsObbAdapter",
    "UltralyticsSegmentAdapter",
    "adapter_for",
]


DEFAULT_FAMILY = "ultralytics.detect"

# The registry: one factory per training family. A new family is one entry here plus its adapter module.
ADAPTERS: dict[str, Callable[[], TrainingAdapter]] = {
    DEFAULT_FAMILY: UltralyticsDetectAdapter,
    "ultralytics.segment": UltralyticsSegmentAdapter,
    "ultralytics.obb": UltralyticsObbAdapter,
    "ultralytics.classify": UltralyticsClassifyAdapter,
}


def adapter_for(family: str | None) -> TrainingAdapter:
    """The adapter for ``family``; ``None`` means the default family, Ultralytics detection."""
    factory = ADAPTERS.get(DEFAULT_FAMILY if family is None else family)
    if factory is None:
        raise ValueError(f"unknown training family '{family}'")
    return factory()
