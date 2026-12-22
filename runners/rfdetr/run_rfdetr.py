"""The RF-DETR training runner: an external runner (runner protocol v1) for the family ``rfdetr.detect``.

Started by the worker as ``python -I run_rfdetr.py <request.json> <result.json> <events.jsonl>`` inside the OS sandbox: it reads the run's
data, writes only ``model-out/``, ``tmp/`` and ``home/``, and has no network. ``python -I run_rfdetr.py --self-check`` imports rfdetr and
prints its version (the image build runs it).

It imports nothing from the worker or from core. The standard library is all this module needs at import time; rfdetr, torch and Pillow
are imported inside ``main`` so the pure functions can be tested without them. rfdetr and its own dependencies live in the ``site``
folder beside this file; torch, numpy, Pillow and the rest come from the worker's own environment.
"""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

HOME = Path(__file__).resolve().parent

# Windows sandbox: the data loader's worker processes (spawned, with their queues and shared memory) fail to start inside the AppContainer
# (the first real run stopped in the data loader's set-up). The training frames are small; load them in the training process there.
DATALOADER_WORKERS = 0 if sys.platform == "win32" else 2

# The four catalogue base weights and the rfdetr class that trains each (the size comes from the file name, never from free text).
SIZE_BY_WEIGHTS = {
    "rf-detr-nano.pth": "RFDETRNano",
    "rf-detr-small.pth": "RFDETRSmall",
    "rf-detr-medium.pth": "RFDETRMedium",
    "rf-detr-large-2026.pth": "RFDETRLarge",
}
FAMILY = "rfdetr.detect"
GPU_MEMORY_MESSAGE = "The GPU ran out of memory. Lower the batch size or the image size."
MAX_SAMPLE_BYTES = 250 * 1024
MAX_SAMPLES = 6
MAX_MATRIX_FRAMES = 300
MAX_CLASSES = 100
MAX_LABEL = 40


class RequestError(ValueError):
    """The request is outside what this runner accepts; the message is shown (cut) as the run's reason."""


# --- environment ------------------------------------------------------------------------------------------------------------------


def prepare_environment(home: Path = HOME) -> None:
    """Before anything is imported: no telemetry or hub lookups, and this runner's own libraries first on ``sys.path``."""
    for name, value in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("DO_NOT_TRACK", "1"), ("WANDB_DISABLED", "true"),
                        ("PYTHONDONTWRITEBYTECODE", "1")):
        os.environ[name] = value
    site_packages = str(home.parent.parent)
    site = str(home / "site")
    for path in (site_packages, site):  # site ends first in the list
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)


def install_shims() -> None:
    """The two calls rfdetr makes that the sandbox refuses: ``shutil.copy2`` (it copies the file's mode) and ``os.chmod`` in its file helper."""
    def copy2(src, dst, *, follow_symlinks=True):
        if os.path.isdir(dst):
            dst = os.path.join(dst, os.path.basename(src))
        return shutil.copyfile(src, dst, follow_symlinks=follow_symlinks)

    shutil.copy2 = copy2
    import rfdetr.utilities.files as files

    class _Os:
        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def chmod(*args, **kwargs):
            try:
                os.chmod(*args, **kwargs)
            except PermissionError:
                pass

    files.os = _Os()
    print("rfdetr: shutil.copy2 copies data only; os.chmod in rfdetr.utilities.files ignores PermissionError", file=sys.stderr, flush=True)


# --- the request ------------------------------------------------------------------------------------------------------------------


def _whole(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise RequestError(f"{name} must be a whole number from {low} to {high}")
    return value


def check_request(request) -> dict:
    """The settings of a run, or :class:`RequestError`. Every value the contract allows is checked again here: the request is data."""
    if not isinstance(request, dict) or request.get("family") != FAMILY:
        raise RequestError("this runner trains only the family rfdetr.detect")
    for name in ("local_data_dir", "local_model_dir", "base_weights"):
        if not isinstance(request.get(name), str) or not request[name]:
            raise RequestError(f"the request has no {name}")
    weights_name = os.path.basename(request["base_weights"].replace("\\", "/"))
    cls = SIZE_BY_WEIGHTS.get(weights_name)
    if cls is None:
        raise RequestError("the base weights are not one of the RF-DETR models")
    p = request.get("parameters")
    if not isinstance(p, dict):
        raise RequestError("the request has no parameters")
    epochs = _whole(p.get("epochs"), 1, 1000, "epochs")
    batch = _whole(p.get("batchSize"), 1, 256, "batchSize")
    size = _whole(p.get("imageSize"), 32, 2048, "imageSize")
    if size % 32:
        raise RequestError("imageSize must be a multiple of 32")
    lr = p.get("learningRate", "auto")
    if lr != "auto":
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or not 1e-4 <= lr <= 0.1:
            raise RequestError("learningRate must be auto or a number from 0.0001 to 0.1")
        lr = float(lr)
    patience = p.get("patience")
    if patience is not None:
        patience = _whole(patience, 0, 300, "patience")
    names = request.get("class_names")
    if not isinstance(names, list) or not names or any(not isinstance(n, str) for n in names):
        raise RequestError("the request has no class names")
    return {
        "cls": cls, "epochs": epochs, "batch_size": batch, "resolution": size, "lr": 1e-4 if lr == "auto" else lr,
        "patience": patience or 0, "class_names": list(names), "grad_accum_steps": grad_accum_steps(batch),
        "weights": request["base_weights"], "data_dir": Path(request["local_data_dir"]), "model_dir": Path(request["local_model_dir"]),
    }


def grad_accum_steps(batch_size: int) -> int:
    """Gradient accumulation that keeps the effective batch near 16 whatever batch fits the GPU."""
    return max(1, round(16 / batch_size))


# --- the dataset ------------------------------------------------------------------------------------------------------------------


def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or not isinstance(data.get("images"), list) or not isinstance(data.get("categories"), list):
        raise RequestError("the dataset's annotation file is not a COCO file")
    return data


def build_roboflow_layout(data_dir: Path, out_root: Path) -> dict:
    """Write ``{train,valid,test}/_annotations.coco.json`` under ``out_root`` from the view's ``annotations/instances_{train,val}.json``.

    ``file_name`` becomes the absolute path of the image in the read-only data folder, so no image is copied. ``test`` is the validation
    split (rfdetr evaluates on it at the end); a view with no validation frames validates on the training frames. Returns the frame counts.
    """
    data_dir = Path(data_dir)
    train = _read_json(data_dir / "annotations" / "instances_train.json")
    val_path = data_dir / "annotations" / "instances_val.json"
    val = _read_json(val_path) if val_path.is_file() else {"images": [], "categories": train["categories"], "annotations": []}
    if not val["images"]:
        val = train
        valid_split = "train"
    else:
        valid_split = "val"
    counts = {}
    for target, document, split in (("train", train, "train"), ("valid", val, valid_split), ("test", val, valid_split)):
        images = []
        for image in document["images"]:
            name = str(image["file_name"]).replace("\\", "/")
            if name.startswith("/") or ".." in name.split("/") or (len(name) > 1 and name[1] == ":"):
                raise RequestError("an image name leaves the data folder")
            resolved = (data_dir / name).resolve()
            if data_dir.resolve() not in resolved.parents:
                raise RequestError("an image name leaves the data folder")
            images.append({**image, "file_name": str(resolved)})
        folder = Path(out_root) / target
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "_annotations.coco.json", "w", encoding="utf-8") as stream:
            json.dump({"images": images, "annotations": document["annotations"], "categories": train["categories"]}, stream)
        counts[target] = len(images)
    return counts


# --- metrics ----------------------------------------------------------------------------------------------------------------------


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def map_metrics(callback_metrics) -> dict:
    """The contract's metric ids from rfdetr's ``callback_metrics`` (tensors or numbers). Only finite values are kept."""
    def get(key):
        return _number(callback_metrics.get(key)) if key in callback_metrics else None

    def total(prefix, keys):
        values = [get(f"{prefix}/{k}") for k in keys]
        return None if any(v is None for v in values) else sum(values)

    result = {
        "trainBoxLoss": total("train", ("loss_bbox", "loss_giou")), "trainClsLoss": get("train/loss_ce"),
        "valBoxLoss": total("val", ("loss_bbox", "loss_giou")), "valClsLoss": get("val/loss_ce"),
        "precision": get("val/precision"), "recall": get("val/recall"), "map50": get("val/mAP_50"), "map5095": get("val/mAP_50_95"),
    }
    return {k: v for k, v in result.items() if v is not None}


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Reporter:
    """Appends events to the events file and keeps the per-epoch series."""

    def __init__(self, events_file: str, total_epochs: int) -> None:
        self.events_file = events_file
        self.total = total_epochs
        self.points: list[dict] = []

    def event(self, message: str, **fields) -> None:
        record = {"timestamp": _now(), "level": "info", "message": message, **fields}
        with open(self.events_file, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

    def epoch(self, number: int, metrics: dict) -> None:
        point = {"epoch": number, **{k: round(v, 5) for k, v in metrics.items()}}
        self.points.append(point)
        self.event(f"Epoch {number} of {self.total}", curated=True, percent=min(100.0, 100.0 * number / self.total), epochMetrics=point)


def metrics_series(points: list[dict]) -> dict:
    """The ``metrics-series`` document: the points, the last epoch's values and the epoch with the best box mAP."""
    best = None
    scored = [p for p in points if "map5095" in p]
    if scored:
        best = max(scored, key=lambda p: p["map5095"])["epoch"]
    final = {k: v for k, v in (points[-1] if points else {}).items() if k != "epoch"}
    return {"type": "metrics-series", "version": 1, "epochs": points, "final": final, "bestEpoch": best}


def confusion_document(classes: list[str], matrix) -> dict:
    return {"type": "confusion-matrix", "version": 1, "classes": [c[:100] or "?" for c in classes], "matrix": [[int(c) for c in row] for row in matrix]}


# --- results ----------------------------------------------------------------------------------------------------------------------


def write_json(path: Path, data) -> None:
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(data, stream)


def finish(result_file: str, status: str, **extra) -> None:
    write_json(Path(result_file), {"status": status, **extra})


def safe_label(name: str) -> str:
    """A class name as drawn on a picture: printable, short. It is never used in a path or a command."""
    text = "".join(ch for ch in str(name) if ch.isprintable())[:MAX_LABEL]
    return text or "?"


def _checkpoint_to_best(source: Path, destination: Path, class_names: list[str]) -> None:
    import torch

    checkpoint = torch.load(source, map_location="cpu", weights_only=False)  # a file this run just wrote
    args = checkpoint.get("args")
    if not isinstance(args, dict):
        args = vars(args) if args is not None else {}
    plain = {k: v for k, v in args.items() if isinstance(k, str) and (v is None or isinstance(v, (bool, int, float, str)))
             or (isinstance(k, str) and isinstance(v, (list, tuple)) and all(isinstance(i, (bool, int, float, str)) for i in v))}
    plain = {k: (list(v) if isinstance(v, tuple) else v) for k, v in plain.items()}
    torch.save({"model": checkpoint["model"], "args": plain, "class_names": [safe_label(n) for n in class_names]}, destination)


def _evaluation_documents(model, class_names: list[str], data_root: Path, model_dir: Path) -> list[dict]:
    """The confusion matrix and the sample predictions from the validation frames. Anything that fails here is left out, never fatal."""
    import numpy as np
    import supervision as sv
    from PIL import Image, ImageDraw

    split = "test"
    document = _read_json(data_root / split / "_annotations.coco.json")
    by_image: dict = {}
    for ann in document["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    cat_order = {c["id"]: i for i, c in enumerate(sorted(document["categories"], key=lambda c: c["id"]))}
    frames = sorted(document["images"], key=lambda im: im["file_name"])
    documents: list[dict] = []

    def targets(image):
        anns = [a for a in by_image.get(image["id"], []) if a["category_id"] in cat_order]
        xyxy = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns], dtype=float).reshape(-1, 4)
        return sv.Detections(xyxy=xyxy, class_id=np.array([cat_order[a["category_id"]] for a in anns], dtype=int))

    if 0 < len(class_names) <= MAX_CLASSES:
        try:
            chosen = frames if len(frames) <= MAX_MATRIX_FRAMES else [frames[round(i * (len(frames) - 1) / (MAX_MATRIX_FRAMES - 1))] for i in range(MAX_MATRIX_FRAMES)]
            predictions, truths = [], []
            for image in chosen:
                with Image.open(image["file_name"]) as picture:
                    detections = model.predict(picture.convert("RGB"), threshold=0.001)
                predictions.append(detections[detections.class_id < len(class_names)])  # a barely trained head can emit the spare slot
                truths.append(targets(image))
            matrix = sv.ConfusionMatrix.from_detections(predictions=predictions, targets=truths, classes=list(class_names), conf_threshold=0.001, iou_threshold=0.5).matrix
            write_json(model_dir / "confusion-matrix.json", confusion_document(list(class_names) + ["background"], matrix))
            documents.append({"type": "confusion-matrix", "file": "confusion-matrix.json"})
        except Exception as exc:  # noqa: BLE001 - a missing optional document must not fail a trained run
            print(f"rfdetr: no confusion matrix ({type(exc).__name__})", file=sys.stderr, flush=True)

    try:
        picks = frames if len(frames) <= MAX_SAMPLES else [frames[round(i * (len(frames) - 1) / (MAX_SAMPLES - 1))] for i in range(MAX_SAMPLES)]
        folder = model_dir / "predictions"
        folder.mkdir(parents=True, exist_ok=True)
        items = []
        for index, image in enumerate(picks, start=1):
            with Image.open(image["file_name"]) as picture:
                rgb = picture.convert("RGB")
            detections = model.predict(rgb, threshold=0.25)
            detections = detections[detections.class_id < len(class_names)]
            canvas = rgb.copy()
            canvas.thumbnail((1280, 1280))
            scale = canvas.width / rgb.width
            draw = ImageDraw.Draw(canvas)
            for box, class_id in zip(detections.xyxy, detections.class_id):
                x1, y1, x2, y2 = (float(v) * scale for v in box)
                draw.rectangle([x1, y1, x2, y2], outline=(230, 25, 75), width=2)
                label = safe_label(class_names[int(class_id)] if 0 <= int(class_id) < len(class_names) else "?")
                draw.text((x1 + 2, max(0.0, y1 - 11)), label, fill=(230, 25, 75))
            for quality in (80, 70, 60, 50, 40, 30):
                path = folder / f"{index}.jpg"
                canvas.save(path, "JPEG", quality=quality)
                if path.stat().st_size <= MAX_SAMPLE_BYTES:
                    items.append({"index": index, "file": f"{index}.jpg"})
                    break
            else:
                (folder / f"{index}.jpg").unlink(missing_ok=True)
        if items:
            write_json(model_dir / "sample-predictions.json", {"type": "sample-predictions", "version": 1, "items": items})
            documents.append({"type": "sample-predictions", "file": "sample-predictions.json"})
    except Exception as exc:  # noqa: BLE001
        print(f"rfdetr: no sample predictions ({type(exc).__name__})", file=sys.stderr, flush=True)
    return documents


def _is_out_of_memory(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"


# --- the run ----------------------------------------------------------------------------------------------------------------------


def run(request_file: str, result_file: str, events_file: str) -> int:
    try:
        with open(request_file, encoding="utf-8") as stream:
            settings = check_request(json.load(stream))
    except (OSError, ValueError) as exc:
        finish(result_file, "failed", error=f"The request is not valid: {str(exc)[:200]}")
        return 1

    reporter = Reporter(events_file, settings["epochs"])
    model_dir: Path = settings["model_dir"]
    try:
        model_dir.mkdir(parents=True, exist_ok=True)
        work = Path(os.environ.get("TMPDIR") or model_dir.parent / "tmp")
        data_root, out_dir = work / "rfdetr-data", work / "rfdetr-out"
        out_dir.mkdir(parents=True, exist_ok=True)
        counts = build_roboflow_layout(settings["data_dir"], data_root)
        reporter.event(f"RF-DETR: {counts['train']} training frames and {counts['valid']} validation frames.", curated=True)

        import pytorch_lightning as pl  # noqa: F401  (the training stack; fails early with a clear error when missing)
        import rfdetr
        import rfdetr.training as training

        install_shims()
        started = time.monotonic()

        class EpochReport(pl.Callback):
            def on_train_epoch_end(self, trainer, pl_module):
                metrics = map_metrics(trainer.callback_metrics)
                reporter.epoch(int(trainer.current_epoch) + 1, metrics)

        original = training.build_trainer

        def build_trainer(*args, **kwargs):
            kwargs["extra_callbacks"] = [*kwargs.get("extra_callbacks", ()), EpochReport()]
            return original(*args, **kwargs)

        training.build_trainer = build_trainer
        # rfdetr creates the folder of a weights path it is given (os.makedirs), and the sandbox cannot look at the folders above the weights it
        # may read, so makedirs climbs to the drive root and fails with "Access is denied: 'C:\\'". Hand it a copy in this run's own folder.
        weights_dir = work / "rfdetr-weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        staged = weights_dir / os.path.basename(str(settings["weights"]).replace("\\", "/"))
        shutil.copyfile(settings["weights"], staged)
        model = getattr(rfdetr, settings["cls"])(pretrain_weights=str(staged), resolution=settings["resolution"])
        reporter.event("Training started.", curated=True, percent=0.0)
        lr = settings["lr"]
        model.train(
            dataset_dir=str(data_root), output_dir=str(out_dir), epochs=settings["epochs"], batch_size=settings["batch_size"],
            grad_accum_steps=settings["grad_accum_steps"], lr=lr, lr_encoder=1.5 * lr, early_stopping=settings["patience"] > 0,
            early_stopping_patience=max(1, settings["patience"]), tensorboard=False, wandb=False, mlflow=False, progress_bar=None,
            num_workers=DATALOADER_WORKERS, compute_val_loss=True,
            eval_backend="faster_coco_eval",  # Apache-2.0, in the lock; the default backend (vernier) is not shipped
        )
        best_source = out_dir / "checkpoint_best_total.pth"
        if not best_source.is_file():
            raise RuntimeError("training finished without a best checkpoint")
        documents = []
        series = metrics_series(reporter.points)
        write_json(model_dir / "metrics-series.json", series)
        documents.append({"type": "metrics-series", "file": "metrics-series.json"})
        documents += _evaluation_documents(model, settings["class_names"], data_root, model_dir)
        write_json(model_dir / "results.json", {"documents": documents})
        _checkpoint_to_best(best_source, model_dir / "best.pth", settings["class_names"])
        reporter.event(f"Training finished in {time.monotonic() - started:.0f}s.", curated=True, percent=100.0)
        finish(result_file, "completed", bestWeightsFile="best.pth", metrics=series["final"])
        return 0
    except RequestError as exc:
        finish(result_file, "failed", error=str(exc)[:300])
    except Exception as exc:  # noqa: BLE001 - every failure becomes a result, not a traceback the worker has to parse
        if _is_out_of_memory(exc):
            finish(result_file, "failed", error=GPU_MEMORY_MESSAGE)
        else:
            gc.collect()  # a half-built object's noisy __del__ would otherwise print after these lines, which are all the worker keeps
            print(f"rfdetr runner failed: {type(exc).__name__}: {str(exc)[:500]}", file=sys.stderr, flush=True)
            print("rfdetr runner traceback: " + " | ".join(line.strip() for line in traceback.format_tb(exc.__traceback__)[-4:])[:700], file=sys.stderr, flush=True)
            finish(result_file, "failed", error=f"RF-DETR training failed: {type(exc).__name__}")
    return 1


def self_check() -> int:
    prepare_environment()
    import importlib.metadata as metadata

    import rfdetr  # noqa: F401

    print(f"rfdetr {metadata.version('rfdetr')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--self-check"]:
        return self_check()
    if len(argv) != 3:
        print("usage: run_rfdetr.py <request.json> <result.json> <events.jsonl>", file=sys.stderr)
        return 2
    prepare_environment()
    for stream in (sys.stdout, sys.stderr):  # rfdetr prints tables with box characters; a Windows console code page cannot encode them
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    return run(*argv)


if __name__ == "__main__":
    sys.exit(main())
