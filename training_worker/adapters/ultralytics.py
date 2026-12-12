"""The Ultralytics adapter: the only place the neutral parameters become Ultralytics arguments.

The mapping is the design table of workspace issue #168: ``epochs``/``batchSize``/``imageSize``
become ``epochs``/``batch``/``imgsz``; an automatic learning rate keeps ``optimizer="auto"`` (a
number becomes ``lr0`` with ``optimizer="SGD"``, because Ultralytics ignores ``lr0`` under
``auto``); an augmentation level becomes the Ultralytics hyperparameters of that level; a patience
is passed through. Only the keys present in ``parameters`` are mapped, so a request that leaves a
parameter out keeps Ultralytics' own behaviour.
"""

from cvf_core.domain.training_results import confusion_matrix_document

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
