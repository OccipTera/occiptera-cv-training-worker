"""The Ultralytics adapter: the only place the neutral parameters become Ultralytics arguments.

The mapping is the design table of workspace issue #168: ``epochs``/``batchSize``/``imageSize``
become ``epochs``/``batch``/``imgsz``; an automatic learning rate keeps ``optimizer="auto"`` (a
number becomes ``lr0`` with ``optimizer="SGD"``, because Ultralytics ignores ``lr0`` under
``auto``); an augmentation level becomes the Ultralytics hyperparameters of that level; a patience
is passed through. Only the keys present in ``parameters`` are mapped, so a request that leaves a
parameter out keeps Ultralytics' own behaviour.
"""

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
        raise NotImplementedError("epoch metrics arrive with the results work (#169)")

    def result_documents(self, trainer, class_names: list[str]) -> list[dict]:
        raise NotImplementedError("result documents arrive with the results work (#169)")
