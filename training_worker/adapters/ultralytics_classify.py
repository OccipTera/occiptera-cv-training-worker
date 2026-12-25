"""The Ultralytics classification adapter: the ``ultralytics.classify`` family.

Classification shares the detection adapter's framework arguments except for the augmentation table
(the classification hyperparameters, with no mosaic/mixup/degrees/translate), and reads the trainer's
own metric names back. Its confusion matrix has no background class, and its sample predictions are
clean validation pictures plus a ``sample-classes`` document holding the model's top guesses.
"""

import os
import time
from collections.abc import Sequence
from pathlib import Path

from cvf_core.domain.class_labels import safe_class_label
from cvf_core.domain.training_results import (
    MAX_CLASS_NAME,
    confusion_matrix_document,
    sample_classes_document,
    sample_predictions_document,
)
from training_worker import predictions
from training_worker.adapters.base import ExportUnsupported
from training_worker.adapters.ultralytics import UltralyticsDetectAdapter

# The augmentation levels as Ultralytics classification hyperparameters. Every level is applied (there is
# no "maps to nothing" level as in detection); the detection-only keys (mosaic, mixup, degrees, translate)
# never appear here.
_CLASSIFY_AUGMENTATION = {
    "off": {"fliplr": 0, "hsv_h": 0, "hsv_s": 0, "hsv_v": 0, "erasing": 0, "auto_augment": None, "scale": 0},
    "light": {"fliplr": 0.5, "hsv_h": 0.01, "hsv_s": 0.3, "hsv_v": 0.2, "erasing": 0, "auto_augment": None, "scale": 0.3},
    "standard": {"fliplr": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "erasing": 0.2, "auto_augment": "randaugment", "scale": 0.5},
    "strong": {"fliplr": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "erasing": 0.4, "auto_augment": "randaugment", "scale": 0.65},
}

# Ultralytics reports top-5 accuracy only when it is meaningful: with five classes or fewer it is always 100%.
_TOP5_MIN_CLASSES = 6


class UltralyticsClassifyAdapter(UltralyticsDetectAdapter):
    """Maps the neutral parameters of the ``ultralytics.classify`` family onto YOLO training arguments."""

    family = "ultralytics.classify"
    # The contract's ultralytics.classify family lists no exports yet, so this adapter supports none (as the
    # oriented-box adapter does); export_task / export_outputs are the values it will carry once it does.
    export_task = "classify"
    predict_task = None  # not evaluated yet: its family declares no 'evaluation'
    export_outputs = ("output0",)
    # The classification tables: the single train loss and the validation loss / accuracy metrics.
    _train_losses = {"loss": "trainLoss"}
    _validation_metrics = {
        "val/loss": "valLoss",
        "metrics/accuracy_top1": "top1Accuracy",
        "metrics/accuracy_top5": "top5Accuracy",
    }

    def export_request(self, fmt: str, weights: Path, samples: Sequence[Path], image_size: int) -> dict:
        """The export runner does not handle classification outputs yet, so a classification model is not exported."""
        raise ExportUnsupported(f"{self.family} cannot be exported yet")

    def _augmentation_args(self, augmentation: str) -> dict:
        return dict(_CLASSIFY_AUGMENTATION.get(augmentation, _CLASSIFY_AUGMENTATION["standard"]))

    def epoch_metrics(self, trainer) -> dict[str, float]:
        """The finished epoch's numbers keyed by contract metric id, without top-5 when it is always 100%."""
        values = super().epoch_metrics(trainer)
        class_count = _class_count(trainer)
        if class_count is not None and class_count < _TOP5_MIN_CLASSES:
            values.pop("top5Accuracy", None)
        return values

    def result_documents(self, trainer, class_names: list[str]) -> list[dict]:
        """The n x n confusion matrix of the final validation of ``best.pt``, or nothing when there is none.

        Ultralytics fills ``matrix[predicted][true]``; the contract wants true classes in rows, so it is
        transposed. There is no background class: a classification model only ever names one of the classes.
        """
        validator = getattr(trainer, "validator", None)
        matrix = getattr(getattr(validator, "confusion_matrix", None), "matrix", None)
        if matrix is None:
            return []
        try:
            rows = [[int(round(float(cell))) for cell in row] for row in matrix.T.tolist()]
        except (AttributeError, TypeError, ValueError, OverflowError):
            return []
        classes = [name[:MAX_CLASS_NAME] for name in class_names]
        if len(rows) != len(classes) or any(len(row) != len(classes) for row in rows):
            return []
        return [confusion_matrix_document(classes, rows)]

    def sample_predictions(self, trainer, class_names: list[str], weights: Path, out_dir: Path) -> list[dict]:
        """Write up to six validation pictures ``weights`` classifies into ``out_dir``; return the documents, if any.

        The pictures the model gets wrong come first (up to three), then the correct ones round-robin over the
        classes. A picture that fails, or does not fit the size limit, is left out, and no picture is started once
        the time budget is spent. Raises only for what stops the whole step.
        """
        candidates = _validation_candidates(trainer.data["val"], len(class_names)) if weights.is_file() else []
        if not candidates:
            return []
        deadline = time.monotonic() + predictions.TIME_BUDGET_SECONDS
        from PIL import Image
        from ultralytics import YOLO

        model = YOLO(str(weights), task="classify")
        records: list[dict] = []
        for class_id, path in candidates:
            if time.monotonic() >= deadline:
                print("The time for sample predictions is spent; the rest are left out.", flush=True)
                break
            try:
                with Image.open(path) as opened:
                    image = opened.convert("RGB")
                (found,) = model.predict(
                    source=image, imgsz=trainer.args.imgsz, device=trainer.device, save=False, verbose=False,
                )
                top = _top_guesses(found)
                if not top:
                    continue  # no probabilities: nothing to show for this picture
                records.append({
                    "trueClassId": class_id,
                    "predictedClassId": _top_class(found),
                    "top": top,
                    "path": path,
                })
            except Exception as exc:  # noqa: BLE001 - the other pictures are still worth showing
                print(f"A sample prediction was left out: {type(exc).__name__}: {exc}", flush=True)
        picked = _choose_samples(records, predictions.MAX_PREDICTIONS)
        if not picked:
            return []
        folder = out_dir / predictions.FOLDER
        indexes: list[int] = []
        items: list[dict] = []
        for record in picked:
            if time.monotonic() >= deadline:
                print("The time for sample predictions is spent; the rest are left out.", flush=True)
                break
            try:
                with Image.open(record["path"]) as opened:
                    image = opened.convert("RGB")
                data = predictions.clean_jpeg(image)
                if data is None:
                    print("A sample prediction is over the size limit and was left out.", flush=True)
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                index = len(indexes) + 1
                (folder / f"{index}.jpg").write_bytes(data)
                indexes.append(index)
                items.append({"index": index, "trueClassId": record["trueClassId"], "top": record["top"]})
            except Exception as exc:  # noqa: BLE001 - the other pictures are still worth showing
                print(f"A sample prediction was left out: {type(exc).__name__}: {exc}", flush=True)
        if not indexes:
            return []
        return [sample_predictions_document(indexes), sample_classes_document(class_names, items)]


def _class_count(trainer) -> int | None:
    """The number of classes the trainer reports, from ``data["nc"]`` or ``data["names"]``; None when unknown."""
    data = getattr(trainer, "data", None)
    if not hasattr(data, "get"):
        return None
    nc = data.get("nc")
    if nc is not None:
        try:
            return int(nc)
        except (TypeError, ValueError):
            pass
    names = data.get("names")
    if names is not None:
        try:
            return len(names)
        except TypeError:
            pass
    return None


def _validation_candidates(val_dir, class_count: int) -> list[tuple[int, Path]]:
    """The validation pictures as ``(true class id, path)``, classes by id and files by name within a class.

    ``val_dir`` holds one subfolder per class, named with the zero-padded class id. A folder whose name is not
    an integer below ``class_count`` is skipped, as is any picture that is not a file.
    """
    val_dir = Path(val_dir)
    if not val_dir.is_dir():
        return []
    folders: list[tuple[int, Path]] = []
    for folder in val_dir.iterdir():
        if not folder.is_dir():
            continue
        try:
            class_id = int(folder.name)
        except ValueError:
            continue
        if 0 <= class_id < class_count:
            folders.append((class_id, folder))
    folders.sort(key=lambda pair: pair[0])
    candidates: list[tuple[int, Path]] = []
    for class_id, folder in folders:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in predictions.IMAGE_SUFFIXES:
                candidates.append((class_id, path))
    return candidates


def _top_class(found) -> int | None:
    """The class id the model is most sure of, or None when the result carries no probabilities."""
    guesses = _top_guesses(found, limit=1)
    return guesses[0]["classId"] if guesses else None


def _top_guesses(found, limit: int = 3) -> list[dict]:
    """The model's ``limit`` best guesses as ``{classId, confidence}``, highest confidence first."""
    probs = getattr(found, "probs", None)
    if probs is None:
        return []
    top5 = getattr(probs, "top5", None)
    top5conf = getattr(probs, "top5conf", None)
    if top5 is None or top5conf is None:
        return []
    ids = top5.tolist() if hasattr(top5, "tolist") else list(top5)
    confs = top5conf.tolist() if hasattr(top5conf, "tolist") else list(top5conf)
    guesses: list[dict] = []
    for class_id, confidence in zip(ids, confs):
        guesses.append({"classId": int(class_id), "confidence": float(confidence)})
        if len(guesses) >= limit:
            break
    return guesses


def _choose_samples(records: list[dict], limit: int) -> list[dict]:
    """The pictures to show: up to three the model got wrong, then the correct ones round-robin over the classes.

    The correct ones are taken one class at a time (classes by id, files by name within a class) so no class
    crowds out the others; a class that runs out is simply skipped.
    """
    wrong = [r for r in records if r["trueClassId"] != r["predictedClassId"]][:3]
    by_class: dict[int, list[dict]] = {}
    for record in records:
        if record["trueClassId"] == record["predictedClassId"]:
            by_class.setdefault(record["trueClassId"], []).append(record)
    picked = list(wrong)
    while len(picked) < limit and any(by_class.values()):
        for class_id in sorted(by_class):
            if len(picked) >= limit:
                break
            if by_class[class_id]:
                picked.append(by_class[class_id].pop(0))
    return picked[:limit]


def relabel_best_weights(best: Path, model_dir: Path, class_names: list[str]) -> None:
    """Rewrite ``best``'s class names to ``class_names`` in place, so the handed-over weights carry the run's labels.

    ``best`` must be a real, non-empty file inside ``model_dir`` and not a symbolic link; anything else is a
    ValueError. The number of names must match the model's own, or the relabelling is refused.
    """
    best = Path(best)
    model_dir = Path(model_dir)
    if best.is_symlink():
        raise ValueError("the best weights must not be a symbolic link")
    if not best.is_file():
        raise ValueError("the best weights file is not a regular file")
    if best.stat().st_size == 0:
        raise ValueError("the best weights file is empty")
    if not best.resolve().is_relative_to(model_dir.resolve()):
        raise ValueError("the best weights file is outside the model folder")
    import torch

    temporary = best.with_name(best.name + ".relabel.tmp")
    try:
        # This is the run's own fresh output, never any other file.
        checkpoint = torch.load(best, map_location="cpu", weights_only=False)
        model = checkpoint["model"]
        if len(class_names) != len(model.names):
            raise ValueError("the number of class names does not match the model's")
        model.names = {index: safe_class_label(name) for index, name in enumerate(class_names)}
        torch.save(checkpoint, temporary)
        os.replace(temporary, best)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise