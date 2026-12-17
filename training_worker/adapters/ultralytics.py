"""The Ultralytics adapter: the only place the neutral parameters become Ultralytics arguments.

The mapping is the design table of workspace issue #168: ``epochs``/``batchSize``/``imageSize``
become ``epochs``/``batch``/``imgsz``; an automatic learning rate keeps ``optimizer="auto"`` (a
number becomes ``lr0`` with ``optimizer="SGD"``, because Ultralytics ignores ``lr0`` under
``auto``); an augmentation level becomes the Ultralytics hyperparameters of that level; a patience
is passed through. Only the keys present in ``parameters`` are mapped, so a request that leaves a
parameter out keeps Ultralytics' own behaviour.
"""

from pathlib import Path

from cvf_core.domain.training_results import confusion_matrix_document, sample_predictions_document
from training_worker import predictions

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


class UltralyticsDetectAdapter:
    """Maps the neutral parameters of the ``ultralytics.detect`` family onto YOLO training arguments."""

    family = "ultralytics.detect"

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
        augmentation = parameters.get("augmentation", "standard")
        if augmentation == "off":
            args.update(_AUGMENTATION_OFF)
        elif augmentation == "light":
            args.update(_AUGMENTATION_LIGHT)
        elif augmentation == "strong":
            args.update(_AUGMENTATION_STRONG)
        patience = parameters.get("patience")
        if patience is not None:
            args["patience"] = patience
        return args

    def epoch_metrics(self, trainer) -> dict[str, float]:
        """The finished epoch's numbers keyed by contract metric id (those Ultralytics reported)."""
        values: dict[str, float] = {}
        losses = _named_values(getattr(trainer, "tloss", None), getattr(trainer, "loss_names", None))
        for name, metric_id in _TRAIN_LOSSES.items():
            if name in losses:
                values[metric_id] = losses[name]
        metrics = getattr(trainer, "metrics", None) or {}
        for name, metric_id in _VALIDATION_METRICS.items():
            value = _as_float(metrics.get(name)) if hasattr(metrics, "get") else None
            if value is not None:
                values[metric_id] = value
        return values

    def result_documents(self, trainer, class_names: list[str], out_dir: Path | None = None) -> list[dict]:
        """The confusion matrix of the final validation of ``best.pt`` and, given ``out_dir``, the sample predictions.

        Either is left out when there is none. The sample predictions' images are written to ``out_dir``.
        """
        documents = self._confusion_matrix(trainer, class_names)
        if out_dir is None:
            return documents
        try:
            indexes = self._write_predictions(trainer, class_names, out_dir / predictions.FOLDER)
            if indexes:
                documents.append(sample_predictions_document(indexes))
        except Exception as exc:  # noqa: BLE001 - a picture never fails a training run
            print(f"Sample predictions left out: {type(exc).__name__}: {exc}", flush=True)
        return documents

    def _write_predictions(self, trainer, class_names: list[str], folder: Path) -> list[int]:
        """Draw what ``best.pt`` finds on a spread of validation frames; return the image numbers written.

        A frame that fails, or does not fit the size limit, is left out.
        """
        best = Path(trainer.best)
        frames = predictions.sample_frames(trainer.data["val"]) if best.is_file() else []
        if not frames:
            return []
        from PIL import Image
        from ultralytics import YOLO

        model = YOLO(str(best), task=trainer.args.task)
        indexes: list[int] = []
        for frame in frames:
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
        return indexes

    def _confusion_matrix(self, trainer, class_names: list[str]) -> list[dict]:
        """Ultralytics fills ``matrix[predicted][true]`` with the last row and column for background (a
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
