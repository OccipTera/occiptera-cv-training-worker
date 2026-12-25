"""The Ultralytics adapter: the only place the neutral parameters become Ultralytics arguments.

The mapping is the design table of workspace issue #168: ``epochs``/``batchSize``/``imageSize``
become ``epochs``/``batch``/``imgsz``; an automatic learning rate keeps ``optimizer="auto"`` (a
number becomes ``lr0`` with ``optimizer="SGD"``, because Ultralytics ignores ``lr0`` under
``auto``); an augmentation level becomes the Ultralytics hyperparameters of that level; a patience
is passed through. Only the keys present in ``parameters`` are mapped, so a request that leaves a
parameter out keeps Ultralytics' own behaviour.
"""

import time
from collections.abc import Sequence
from pathlib import Path

from cvf_core.domain.predictions import predict_request
from cvf_core.domain.training_results import confusion_matrix_document, sample_predictions_document
from training_worker import predictions
from training_worker.adapters.base import ExportUnsupported, PredictUnsupported

# The augmentation levels as Ultralytics hyperparameters. 'standard' is Ultralytics' own default,
# so it maps to nothing; 'off' turns every augmentation argument off.
_AUGMENTATION_OFF = {
    "hsv_h": 0, "hsv_s": 0, "hsv_v": 0, "degrees": 0, "translate": 0,
    "scale": 0, "fliplr": 0, "mosaic": 0, "mixup": 0,
}
_AUGMENTATION_LIGHT = {
    "hsv_h": 0.0075, "hsv_s": 0.35, "hsv_v": 0.2, "translate": 0.05,
    "scale": 0.25, "fliplr": 0.5, "mosaic": 0.5,
}
_AUGMENTATION_STRONG = {"degrees": 10, "scale": 0.7, "mixup": 0.15}

# Ultralytics' own names for what the contract calls trainBoxLoss and so on; they live here only.
_TRAIN_LOSSES = {"box_loss": "trainBoxLoss", "cls_loss": "trainClsLoss"}
_VALIDATION_METRICS = {
    "val/box_loss": "valBoxLoss",
    "val/cls_loss": "valClsLoss",
    "metrics/precision(B)": "precision",
    "metrics/recall(B)": "recall",
    "metrics/mAP50(B)": "map50",
    "metrics/mAP50-95(B)": "map5095",
}


class UltralyticsDetectAdapter:
    """Maps the neutral parameters of the ``ultralytics.detect`` family onto YOLO training arguments."""

    family = "ultralytics.detect"
    # The metric mapping is an overridable hook: the segment adapter widens both tables with its mask keys.
    _train_losses = _TRAIN_LOSSES
    _validation_metrics = _VALIDATION_METRICS
    # What the export runner compares: the model's task and the names of the ONNX outputs to check against PyTorch.
    export_task = "detect"
    export_outputs = ("output0",)
    # What the predict runner is asked for; a family that cannot be evaluated yet sets this to None.
    predict_task: str | None = "detect"

    def predict_request(
        self, weights: Path, image_dir: Path, images: Sequence[str], image_size: int, *, confidence: float, iou: float, max_detections: int,
    ) -> dict:
        """The predict runner's request: Ultralytics, one task, boxes only. Core checks every value (``ValueError`` for a bad one)."""
        if self.predict_task is None:
            raise PredictUnsupported(f"{self.family} cannot predict yet")
        return predict_request(
            predictor="ultralytics", task=self.predict_task, weights=str(weights), image_dir=str(image_dir), images=list(images),
            image_size=image_size, confidence=confidence, iou=iou, max_detections=max_detections,
        )

    def export_request(self, fmt: str, weights: Path, samples: Sequence[Path], image_size: int) -> dict:
        """The export runner's request: Ultralytics' ONNX export, FP32 at a fixed size, raw outputs (``nms=None``: no NMS in the file, no simplify), on the CPU."""
        if fmt != "onnx":
            raise ExportUnsupported(f"{self.family} cannot be exported to {fmt!r}")
        if isinstance(image_size, bool) or not isinstance(image_size, int) or not 32 <= image_size <= 2048:
            raise ValueError("the image size must be a whole number from 32 to 2048")
        return {
            "exporter": "ultralytics",
            "format": fmt,
            "task": self.export_task,
            "weights": str(weights),
            "samples": [str(path) for path in samples],
            "image_size": image_size,
            "arguments": {"imgsz": image_size, "dynamic": False, "half": False, "simplify": False, "nms": None, "device": "cpu"},
            "outputs": list(self.export_outputs),
        }

    def framework_args(self, parameters: dict) -> dict:
        args: dict = {}
        if "epochs" in parameters:
            args["epochs"] = parameters["epochs"]
        if "batchSize" in parameters:
            args["batch"] = parameters["batchSize"]
        if "imageSize" in parameters:
            args["imgsz"] = parameters["imageSize"]
        learning_rate = parameters.get("learningRate", "auto")
        if learning_rate == "auto":
            args["optimizer"] = "auto"
        else:
            args["lr0"] = learning_rate
            args["optimizer"] = "SGD"
        args.update(self._augmentation_args(parameters.get("augmentation", "standard")))
        patience = parameters.get("patience")
        if patience is not None:
            args["patience"] = patience
        return args

    def _augmentation_args(self, augmentation: str) -> dict:
        """The framework's augmentation arguments for one augmentation level; a subclass swaps the table."""
        if augmentation == "off":
            return dict(_AUGMENTATION_OFF)
        if augmentation == "light":
            return dict(_AUGMENTATION_LIGHT)
        if augmentation == "strong":
            return dict(_AUGMENTATION_STRONG)
        return {}

    def epoch_metrics(self, trainer) -> dict[str, float]:
        """The finished epoch's numbers keyed by contract metric id (those Ultralytics reported)."""
        values: dict[str, float] = {}
        losses = _named_values(getattr(trainer, "tloss", None), getattr(trainer, "loss_names", None))
        for name, metric_id in self._train_losses.items():
            if name in losses:
                values[metric_id] = losses[name]
        metrics = getattr(trainer, "metrics", None) or {}
        for name, metric_id in self._validation_metrics.items():
            value = _as_float(metrics.get(name)) if hasattr(metrics, "get") else None
            if value is not None:
                values[metric_id] = value
        return values

    def sample_predictions(self, trainer, class_names: list[str], weights: Path, out_dir: Path) -> list[dict]:
        """Draw what ``weights`` find on a spread of validation frames into ``out_dir``; return the document, if any.

        Frames the model trained on are never used. A frame that fails, or does not fit the size limit, is left out, and
        no frame is started once the time budget is spent. Raises only for what stops the whole step.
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
                data = predictions.annotated_jpeg(image, _boxes(found), class_names)
                if data is None:
                    print("A sample prediction is over the size limit and was left out.", flush=True)
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{len(indexes) + 1}.jpg").write_bytes(data)
                indexes.append(len(indexes) + 1)
            except Exception as exc:  # noqa: BLE001 - the other frames are still worth showing
                print(f"A sample prediction was left out: {type(exc).__name__}: {exc}", flush=True)
        return [sample_predictions_document(indexes)] if indexes else []

    def result_documents(self, trainer, class_names: list[str]) -> list[dict]:
        """The confusion matrix of the final validation of ``best.pt``, or nothing when there is none.

        Ultralytics fills ``matrix[predicted][true]`` with the last row and column for background (a
        missed object, a false alarm); the contract wants true classes in rows, so it is transposed.
        """
        validator = getattr(trainer, "validator", None)
        matrix = getattr(getattr(validator, "confusion_matrix", None), "matrix", None)
        if matrix is None:
            return []
        try:
            rows = [[int(round(float(cell))) for cell in row] for row in matrix.T.tolist()]
        except (AttributeError, TypeError, ValueError, OverflowError):
            return []
        classes = [*class_names, "background"]
        if len(rows) != len(classes) or any(len(row) != len(classes) for row in rows):
            return []
        return [confusion_matrix_document(classes, rows)]


def _boxes(found) -> list[tuple[int, list[tuple[float, float]]]]:
    """One result's boxes as (class id, corners) in the frame's pixels; oriented boxes keep their four corners."""
    oriented = getattr(found, "obb", None)
    if oriented is not None:
        return [
            (int(class_id), [(float(x), float(y)) for x, y in corners])
            for class_id, corners in zip(oriented.cls.tolist(), oriented.xyxyxyxy.tolist())
        ]
    return [
        (int(class_id), [(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
        for class_id, (x1, y1, x2, y2) in zip(found.boxes.cls.tolist(), found.boxes.xyxy.tolist())
    ]


def _as_float(value) -> float | None:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "item"):
        value = value.item()
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _named_values(values, names) -> dict[str, float]:
    if hasattr(values, "items"):  # Ultralytics 8.4 keeps the running losses as a name-to-value map
        return {str(n): v for n, raw in values.items() if (v := _as_float(raw)) is not None}
    if values is None or names is None:
        return {}
    try:
        values = values.tolist() if hasattr(values, "tolist") else list(values)
        names = list(names)
    except TypeError:
        return {}
    return {str(n): v for n, raw in zip(names, values) if (v := _as_float(raw)) is not None}
