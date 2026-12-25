"""The Ultralytics segmentation adapter: the ``ultralytics.segment`` family.

Segmentation shares the detection adapter's framework arguments and confusion matrix; it adds the mask losses
and the ``(M)`` metrics, and its sample predictions are clean frames plus a ``sample-masks`` document holding
the normalised polygons the model found.
"""

import math
import time
from pathlib import Path

from cvf_core.domain.training_results import (
    MAX_MASK_DETECTIONS,
    MAX_POLYGON_POINTS,
    MIN_POLYGON_POINTS,
    sample_masks_document,
    sample_predictions_document,
)
from training_worker import predictions
from training_worker.adapters.ultralytics import UltralyticsDetectAdapter


class UltralyticsSegmentAdapter(UltralyticsDetectAdapter):
    """Maps the neutral parameters of the ``ultralytics.segment`` family onto YOLO training arguments."""

    family = "ultralytics.segment"
    export_task = "segment"
    predict_task = None  # not evaluated yet: its family declares no 'evaluation'
    export_outputs = ("output0", "output1")  # the predictions and the mask prototypes
    # The detection tables widened with the segmentation's own: the mask loss and the ``(M)`` metrics.
    _train_losses = {**UltralyticsDetectAdapter._train_losses, "seg_loss": "trainSegLoss"}
    _validation_metrics = {
        **UltralyticsDetectAdapter._validation_metrics,
        "val/seg_loss": "valSegLoss",
        "metrics/precision(M)": "maskPrecision",
        "metrics/recall(M)": "maskRecall",
        "metrics/mAP50(M)": "maskMap50",
        "metrics/mAP50-95(M)": "maskMap5095",
    }

    def sample_predictions(self, trainer, class_names: list[str], weights: Path, out_dir: Path) -> list[dict]:
        """Write the clean frames ``weights`` finds on into ``out_dir``; return the documents, if any.

        The same frames, time budget and confidence as detection, but nothing is drawn on the JPEGs: the outlines
        travel beside them as a ``sample-masks`` document of normalised polygons. Frames the model trained on are
        never used. A frame that fails, or does not fit the size limit, is left out, and no frame is started once
        the time budget is spent. Raises only for what stops the whole step.
        """
        frames = predictions.sample_frames(trainer.data["val"], trainer.data["train"]) if weights.is_file() else []
        if not frames:
            return []
        deadline = time.monotonic() + predictions.TIME_BUDGET_SECONDS
        from PIL import Image
        from ultralytics import YOLO

        model = YOLO(str(weights), task=trainer.args.task)
        folder = out_dir / predictions.FOLDER
        indexes: list[int] = []
        items: list[dict] = []
        for frame in frames:
            if time.monotonic() >= deadline:
                print("The time for sample predictions is spent; the rest are left out.", flush=True)
                break
            try:
                with Image.open(frame) as opened:
                    image = opened.convert("RGB")
                (found,) = model.predict(
                    source=image, conf=predictions.CONFIDENCE, imgsz=trainer.args.imgsz, device=trainer.device,
                    save=False, verbose=False,
                )
                data = predictions.clean_jpeg(image)
                if data is None:
                    print("A sample prediction is over the size limit and was left out.", flush=True)
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                index = len(indexes) + 1
                path = folder / f"{index}.jpg"
                path.write_bytes(data)
                indexes.append(index)
                with Image.open(path) as written:
                    items.append(_mask_item(index, found, written.size))
            except Exception as exc:  # noqa: BLE001 - the other frames are still worth showing
                print(f"A sample prediction was left out: {type(exc).__name__}: {exc}", flush=True)
        if not indexes:
            return []
        return [sample_predictions_document(indexes), sample_masks_document(class_names, items)]


def _mask_item(index: int, found, size: tuple[int, int]) -> dict:
    """One frame's item: the written JPEG's size and the model's detections, highest confidence first."""
    detections = _detections(found)
    detections.sort(key=lambda detection: detection["confidence"], reverse=True)
    return {"index": index, "width": size[0], "height": size[1], "detections": detections[:MAX_MASK_DETECTIONS]}


def _detections(found) -> list[dict]:
    """The model's detections on one result, each in 0..1 of the frame: class id, confidence, box and polygon.

    A detection whose polygon has fewer than ``MIN_POLYGON_POINTS`` points is dropped; each polygon keeps at most
    ``MAX_POLYGON_POINTS`` points. A result without masks gives no detections.
    """
    masks = getattr(found, "masks", None)
    boxes = getattr(found, "boxes", None)
    if masks is None or boxes is None:
        return []
    polygons = _values(getattr(masks, "xyn", None))
    classes = _values(getattr(boxes, "cls", None))
    confidences = _values(getattr(boxes, "conf", None))
    xyxyn = _values(getattr(boxes, "xyxyn", None))
    detections = []
    for position, polygon in enumerate(polygons):
        points = _polygon(polygon)
        if len(points) < MIN_POLYGON_POINTS:
            continue
        detections.append({
            "classId": int(classes[position]),
            "confidence": float(confidences[position]),
            "box": _box(xyxyn[position]),
            "polygon": points,
        })
    return detections


def _values(tensor) -> list:
    """A tensor's values as a plain list; the fakes hold objects with ``tolist``."""
    if tensor is None:
        return []
    return tensor.tolist() if hasattr(tensor, "tolist") else list(tensor)


def _polygon(points) -> list[list[float]]:
    """One polygon as at most ``MAX_POLYGON_POINTS`` points in 0..1, rounded to the document's decimals.

    A polygon with more points than the limit keeps every k-th point (k = ceil(n / limit)), the first one included,
    so the outline keeps its shape.
    """
    values = [[_unit(x), _unit(y)] for x, y in points]
    keep = max(1, math.ceil(len(values) / MAX_POLYGON_POINTS))
    return values[::keep]


def _unit(value) -> float:
    """``value`` clamped to 0..1 and rounded to the document's 4 decimals."""
    return min(1.0, max(0.0, round(float(value), 4)))


def _box(row) -> list[float]:
    """One box ``[x1, y1, x2, y2]`` in 0..1 of the frame, rounded to the document's decimals."""
    return [_unit(value) for value in row]
