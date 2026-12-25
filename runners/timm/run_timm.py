"""The timm classification training runner: an external runner (runner protocol v1) for the family ``timm.classify``.

Started by the worker as ``python -I run_timm.py <request.json> <result.json> <events.jsonl>`` inside the OS sandbox: it reads the run's
data, writes only ``model-out/``, ``tmp/`` and ``home/``, and has no network. ``python -I run_timm.py --self-check`` imports timm and
prints its version (the image build runs it).

It imports nothing from the worker or from core. The standard library is all this module needs at import time; timm, torch, safetensors and
Pillow are imported inside ``main`` and the functions that need them, so the pure functions can be tested without them. timm and its own
dependencies live in the ``site`` folder beside this file; torch, numpy, Pillow and the rest come from the worker's own environment.

The pretrained backbone is read from the local safetensors file the worker staged (``base_weights``) and never from a hub: the request's
file name decides the architecture, and any other name is refused before timm is imported.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
import traceback
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

HOME = Path(__file__).resolve().parent

# Windows sandbox: the data loader's worker processes (spawned, with their queues and shared memory) fail to start inside the AppContainer.
DATALOADER_WORKERS = 0 if sys.platform == "win32" else min(4, os.cpu_count() or 1)

# The three catalogue base weights and the timm architecture that trains each (the architecture comes from the file name, never from free text).
ARCH_BY_WEIGHTS = {
    "efficientnet_b0.ra_in1k.safetensors": "efficientnet_b0",
    "convnext_tiny.fb_in22k_ft_in1k.safetensors": "convnext_tiny",
    "vit_small_patch16_224.augreg_in21k_ft_in1k.safetensors": "vit_small_patch16_224",
}
FAMILY = "timm.classify"
AUGMENTATIONS = ("off", "light", "standard", "strong")
# A safetensors header is a few hundred kilobytes at most; a length past this is not one of ours.
MAX_HEADER_BYTES = 100 * 1024 * 1024
MAX_SAMPLE_BYTES = 250 * 1024
MAX_SAMPLES = 6
MAX_WRONG_SAMPLES = 3
MAX_SAMPLE_SIDE = 512
MAX_CLASSES = 100
MAX_LABEL = 100
MAX_TOP_GUESSES = 3
# The cosine decay ends at this fraction of the peak learning rate.
END_LR_FRACTION = 0.01
# The warm-up starts at this fraction of the peak learning rate, so no step is taken at a rate of zero.
WARMUP_START_FRACTION = 0.01
# The learning rate an "auto" request gets at a batch of 64, the size the contract's preset uses.
AUTO_LR = 2.5e-4
AUTO_LR_BATCH = 64
LABEL_SMOOTHING = 0.1
WEIGHT_DECAY = 0.05
GPU_MEMORY_MESSAGE = "The GPU ran out of memory. Lower the batch size or the image size."


class RequestError(ValueError):
    """The request is outside what this runner accepts; the message is shown (cut) as the run's reason."""


# --- environment ------------------------------------------------------------------------------------------------------------------


def prepare_environment(home: Path = HOME) -> None:
    """Before anything is imported: no telemetry or hub lookups, and this runner's own libraries first on ``sys.path``."""
    for name, value in (("HF_HUB_OFFLINE", "1"), ("HF_HUB_DISABLE_TELEMETRY", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("DO_NOT_TRACK", "1"),
                        ("PYTHONDONTWRITEBYTECODE", "1")):
        os.environ[name] = value
    site_packages = str(home.parent.parent)
    site = str(home / "site")
    for path in (site_packages, site):  # site ends first in the list
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)


# --- the request ------------------------------------------------------------------------------------------------------------------


def _whole(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise RequestError(f"{name} must be a whole number from {low} to {high}")
    return value


def check_request(request) -> dict:
    """The settings of a run, or :class:`RequestError`. Every value the contract allows is checked again here: the request is data."""
    if not isinstance(request, dict) or request.get("family") != FAMILY:
        raise RequestError("this runner trains only the family timm.classify")
    for name in ("local_data_dir", "local_model_dir", "base_weights"):
        if not isinstance(request.get(name), str) or not request[name]:
            raise RequestError(f"the request has no {name}")
    weights_name = os.path.basename(request["base_weights"].replace("\\", "/"))
    arch = ARCH_BY_WEIGHTS.get(weights_name)
    if arch is None:
        raise RequestError("the base weights are not one of the timm models this runner trains")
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
    augmentation = p.get("augmentation", "standard")
    if augmentation not in AUGMENTATIONS:
        raise RequestError(f"augmentation must be one of {', '.join(AUGMENTATIONS)}")
    patience = p.get("patience")
    if patience is not None:
        patience = _whole(patience, 0, 300, "patience")
    names = request.get("class_names")
    if not isinstance(names, list) or not 2 <= len(names) <= MAX_CLASSES or any(not isinstance(n, str) for n in names):
        raise RequestError(f"the request has 2 to {MAX_CLASSES} class names")
    return {
        "arch": arch, "epochs": epochs, "batch_size": batch, "image_size": size, "lr": lr,
        "augmentation": augmentation, "patience": patience or 0, "class_names": list(names),
        "weights": request["base_weights"], "data_dir": Path(request["local_data_dir"]), "model_dir": Path(request["local_model_dir"]),
    }


def check_weights_header(path) -> None:
    """The base weights must be a safetensors file: an 8-byte little-endian header length, then a JSON object. Refused before timm is imported."""
    try:
        with open(path, "rb") as stream:
            header = stream.read(9)
    except OSError as exc:
        raise RequestError(f"the base weights cannot be read: {type(exc).__name__}") from exc
    if len(header) < 9:
        raise RequestError("the base weights are not a safetensors file")
    length = int.from_bytes(header[:8], "little")
    if not 0 < length < MAX_HEADER_BYTES or header[8:9] != b"{":
        raise RequestError("the base weights are not a safetensors file")


def check_folders(data_dir, class_count: int) -> dict:
    """The picture folders of both splits are exactly ``000``..``{class_count - 1:03d}``; returns the picture counts."""
    data_dir = Path(data_dir)
    wanted = {f"{i:03d}" for i in range(class_count)}
    counts = {}
    for split in ("train", "val"):
        folder = data_dir / split
        try:
            found = {entry.name for entry in folder.iterdir()}
        except OSError as exc:
            raise RequestError(f"the dataset has no {split} folder: {type(exc).__name__}") from exc
        if found != wanted:
            missing, extra = sorted(wanted - found), sorted(found - wanted)
            raise RequestError(f"the {split} folder does not hold exactly the {class_count} class folders (missing {missing[:5]}, extra {extra[:5]})")
        counts[split] = sum(1 for entry in folder.iterdir() for _ in entry.glob("*.jpg"))
    return counts


# --- the training settings ----------------------------------------------------------------------------------------------------------------


def learning_rate(lr, batch_size: int) -> float:
    """The peak learning rate: an "auto" request scales with the batch (2.5e-4 at 64), an explicit one is used as it stands."""
    if lr == "auto":
        return AUTO_LR * batch_size / AUTO_LR_BATCH
    return float(lr)


def lr_factor(epoch_fraction: float, total_epochs: int) -> float:
    """The learning-rate multiplier at a point in the run: a linear warm-up from a small non-zero start across the first epoch, then a cosine decay to 1% of the peak."""
    if total_epochs <= 1:
        return 1.0
    fraction = min(1.0, max(0.0, float(epoch_fraction)))
    warmup = 1.0 / total_epochs
    if fraction <= warmup:
        return WARMUP_START_FRACTION + (1.0 - WARMUP_START_FRACTION) * fraction / warmup
    progress = (fraction - warmup) / (1.0 - warmup)
    return END_LR_FRACTION + (1.0 - END_LR_FRACTION) * 0.5 * (1.0 + math.cos(math.pi * progress))


def transform_options(augmentation: str, is_training: bool) -> dict:
    """The keyword arguments ``timm.data.create_transform`` gets for one of the four augmentation levels."""
    if not is_training:
        return {"is_training": False, "crop_pct": 1.0}
    if augmentation == "off":
        return {"is_training": False, "crop_pct": 1.0}
    if augmentation == "light":
        return {"is_training": True, "hflip": 0.5, "scale": (0.6, 1.0)}
    if augmentation == "standard":
        return {"is_training": True, "hflip": 0.5, "scale": (0.5, 1.0), "auto_augment": "rand-m6-mstd0.5"}
    if augmentation == "strong":
        return {"is_training": True, "hflip": 0.5, "scale": (0.35, 1.0), "auto_augment": "rand-m9-mstd0.5-inc1", "re_prob": 0.25}
    raise RequestError(f"augmentation must be one of {', '.join(AUGMENTATIONS)}")


def epoch_metrics(class_count: int, train_loss: float, val_loss: float, top1: float, top5: float) -> dict:
    """The contract's metric ids for one epoch. The top-5 accuracy is left out with five classes or fewer, where it is always 100%."""
    point = {"trainLoss": float(train_loss), "valLoss": float(val_loss), "top1Accuracy": float(top1)}
    if class_count > 5:
        point["top5Accuracy"] = float(top5)
    return point


# --- the documents ----------------------------------------------------------------------------------------------------------------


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
    """The ``metrics-series`` document: the points, the last epoch's values and the epoch with the best top-1 accuracy."""
    best = None
    scored = [p for p in points if "top1Accuracy" in p]
    if scored:
        best = max(scored, key=lambda p: p["top1Accuracy"])["epoch"]
    final = {k: v for k, v in (points[-1] if points else {}).items() if k != "epoch"}
    return {"type": "metrics-series", "version": 1, "epochs": points, "final": final, "bestEpoch": best}


def safe_label(name) -> str:
    """A class name as a document carries it: printable, at most 100 characters, never empty."""
    text = unicodedata.normalize("NFC", name if isinstance(name, str) else str(name))
    cleaned = "".join(c for c in text if c.isprintable())[:MAX_LABEL].strip()
    return cleaned or "?"


def confusion_document(classes: list[str], matrix) -> dict:
    return {"type": "confusion-matrix", "version": 1, "classes": [safe_label(c) for c in classes], "matrix": [[int(c) for c in row] for row in matrix]}


def sample_classes_document(classes: list[str], records: list[dict]) -> dict:
    """The ``sample-classes`` document: the class names and, per sample picture in the order given, the true class and its best three guesses.

    The index of an item is its position, 1 upwards: it names the sample-prediction JPEG written beside it.
    """
    return {
        "type": "sample-classes", "version": 1, "classes": [safe_label(c) for c in classes],
        "items": [{"index": index, "trueClassId": int(record["trueClassId"]),
                   "top": [{"classId": int(g["classId"]), "confidence": round(float(g["confidence"]), 4)} for g in record["top"]]}
                  for index, record in enumerate(records, start=1)],
    }


def sample_predictions_document(indexes: list[int]) -> dict:
    return {"type": "sample-predictions", "version": 1, "items": [{"index": index, "file": f"{index}.jpg"} for index in indexes]}


def write_json(path: Path, data) -> None:
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(data, stream)


def finish(result_file: str, status: str, **extra) -> None:
    write_json(Path(result_file), {"status": status, **extra})


def choose_samples(records: list[dict], limit: int = MAX_SAMPLES) -> list[dict]:
    """The validation pictures to show: up to three the model got wrong, then the correct ones round-robin over the classes, each group by file name."""
    ordered = sorted(records, key=lambda r: str(r["file"]))
    wrong = [r for r in ordered if r["trueClassId"] != r["predictedClassId"]][:MAX_WRONG_SAMPLES]
    by_class: dict = {}
    for record in ordered:
        if record["trueClassId"] == record["predictedClassId"]:
            by_class.setdefault(record["trueClassId"], []).append(record)
    picked = list(wrong)
    while len(picked) < limit and any(by_class.values()):
        for class_id in sorted(by_class):
            if len(picked) >= limit:
                break
            picked.append(by_class[class_id].pop(0))
    return picked[:limit]


def confusion_matrix(records: list[dict], class_count: int) -> list[list[int]]:
    """True class in rows by predicted class in columns, over every validation picture; there is no background row."""
    matrix = [[0] * class_count for _ in range(class_count)]
    for record in records:
        true, predicted = record["trueClassId"], record["predictedClassId"]
        if 0 <= true < class_count and 0 <= predicted < class_count:
            matrix[true][predicted] += 1
    return matrix


# --- the model and the data --------------------------------------------------------------------------------------------------


def build_model(arch: str, class_count: int, image_size: int, weights=None):
    """The timm model for this run: the pretrained backbone from the local safetensors file, never from a hub."""
    import timm

    overlay = None
    if weights is not None:
        overlay = {"file": str(weights), "custom_load": False, "url": None, "hf_hub_id": None}
    kwargs = {"num_classes": class_count}
    if arch.startswith("vit"):
        kwargs["img_size"] = image_size
    return timm.create_model(arch, pretrained=weights is not None, pretrained_cfg_overlay=overlay, **kwargs)


def make_transform(image_size: int, mean, std, options: dict):
    """The picture transform for one split: the model's own mean and standard deviation, then the augmentation's options."""
    import timm

    return timm.data.create_transform(input_size=image_size, mean=mean, std=std, **options)


def make_dataset(data_dir: Path, split: str, transform):
    """A dataset over ``{data_dir}/{split}/{class:03d}/*.jpg``: the label is the folder's number."""
    from torch.utils.data import Dataset

    class PictureFolder(Dataset):
        def __init__(self) -> None:
            self.paths: list[Path] = []
            self.labels: list[int] = []
            for folder in sorted(Path(data_dir, split).iterdir()):
                if not folder.is_dir():
                    continue
                for picture in sorted(folder.glob("*.jpg")):
                    self.paths.append(picture)
                    self.labels.append(int(folder.name))

        def __len__(self) -> int:
            return len(self.paths)

        def __getitem__(self, index: int):
            import torch
            from PIL import Image

            with Image.open(self.paths[index]) as picture:
                image = transform(picture.convert("RGB"))
            return image, int(torch.tensor(self.labels[index], dtype=torch.long))

    return PictureFolder()


def make_loader(dataset, batch_size: int, shuffle: bool):
    from torch.utils.data import DataLoader

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=DATALOADER_WORKERS)


def load_best(path) -> dict:
    """The checkpoint this run wrote, read back the safe way: tensors and plain values only, never arbitrary objects."""
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


# --- the run ----------------------------------------------------------------------------------------------------------------------


def _is_out_of_memory(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"


def _evaluate(model, loader, device, dataset) -> dict:
    """One pass over the validation pictures: the plain cross-entropy loss, the top-1 and top-5 accuracy, and every picture's true class and guesses."""
    import torch

    model.eval()
    loss_total = 0.0
    correct = top5_total = 0
    records: list[dict] = []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            probabilities = model(images).float().softmax(dim=-1)
            loss_total += float(torch.nn.functional.cross_entropy(probabilities.log(), labels)) * len(labels)
            top = probabilities.topk(min(MAX_TOP_GUESSES, probabilities.shape[-1]), dim=-1)
            correct += int((top.indices[:, 0] == labels).sum())
            top5_total += int((probabilities.topk(min(5, probabilities.shape[-1]), dim=-1).indices == labels.unsqueeze(1)).any(dim=1).sum())
            offset = len(records)
            for path, label, row, score in zip(dataset.paths[offset:offset + len(labels)], labels.tolist(), top.indices.tolist(), top.values.tolist()):
                records.append({"file": path.name, "trueClassId": int(label), "predictedClassId": int(row[0]),
                                "top": [{"classId": int(cid), "confidence": float(value)} for cid, value in zip(row, score)]})
    count = max(1, len(dataset.paths))
    return {"loss": loss_total / count, "top1": correct / count, "top5": top5_total / count, "count": len(dataset.paths), "records": records}


def _sample_pictures(records: list[dict], data_dir: Path, model_dir: Path) -> list[dict]:
    """The chosen validation pictures, re-encoded as JPEGs of at most ``MAX_SAMPLE_BYTES`` under ``model-out/predictions``."""
    from PIL import Image

    folder = model_dir / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for index, record in enumerate(records, start=1):
        source = next(path for path in (data_dir / "val" / f"{record['trueClassId']:03d}").glob("*.jpg") if path.name == record["file"])
        with Image.open(source) as picture:
            rgb = picture.convert("RGB")
        rgb.thumbnail((MAX_SAMPLE_SIDE, MAX_SAMPLE_SIDE))
        for quality in (85, 75, 65, 55, 45, 35, 25, 15):
            path = folder / f"{index}.jpg"
            rgb.save(path, "JPEG", quality=quality)
            if path.stat().st_size <= MAX_SAMPLE_BYTES:
                items.append({"index": index, "file": f"{index}.jpg"})
                break
        else:
            (folder / f"{index}.jpg").unlink(missing_ok=True)
    return items


def _evaluation_documents(records: list[dict], class_names: list[str], data_dir: Path, model_dir: Path) -> list[dict]:
    """The confusion matrix, the sample pictures and the sample classes. Anything that fails here is left out, never fatal."""
    documents: list[dict] = []
    try:
        matrix = confusion_matrix(records, len(class_names))
        write_json(model_dir / "confusion-matrix.json", confusion_document(class_names, matrix))
        documents.append({"type": "confusion-matrix", "file": "confusion-matrix.json"})
    except Exception as exc:  # noqa: BLE001 - a missing optional document must not fail a trained run
        print(f"timm: no confusion matrix ({type(exc).__name__})", file=sys.stderr, flush=True)
    try:
        picked = choose_samples(records)
        items = _sample_pictures(picked, data_dir, model_dir)
        if items:
            write_json(model_dir / "sample-predictions.json", sample_predictions_document([item["index"] for item in items]))
            documents.append({"type": "sample-predictions", "file": "sample-predictions.json"})
            write_json(model_dir / "sample-classes.json", sample_classes_document(class_names, [picked[item["index"] - 1] for item in items]))
            documents.append({"type": "sample-classes", "file": "sample-classes.json"})
    except Exception as exc:  # noqa: BLE001
        print(f"timm: no sample predictions ({type(exc).__name__})", file=sys.stderr, flush=True)
    return documents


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
        check_weights_header(settings["weights"])
        counts = check_folders(settings["data_dir"], len(settings["class_names"]))
        reporter.event(f"timm: {counts['train']} training and {counts['val']} validation pictures.", curated=True)

        import torch

        started = time.monotonic()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(settings["arch"], len(settings["class_names"]), settings["image_size"], settings["weights"]).to(device)
        train_loader = make_loader(make_dataset(settings["data_dir"], "train", _split_transform(model, settings, True)), settings["batch_size"], True)
        val_loader = make_loader(make_dataset(settings["data_dir"], "val", _split_transform(model, settings, False)), settings["batch_size"], False)

        peak = learning_rate(settings["lr"], settings["batch_size"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=WEIGHT_DECAY)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        smoothing = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
        best_top1, best_state, bad_epochs = -1.0, None, 0

        for epoch in range(1, settings["epochs"] + 1):
            model.train()
            train_loss = train_seen = 0
            batches = max(1, len(train_loader))
            for step, (images, labels) in enumerate(train_loader):
                for group in optimizer.param_groups:
                    group["lr"] = peak * lr_factor((epoch - 1 + step / batches) / settings["epochs"], settings["epochs"])
                images, labels = images.to(device), labels.to(device)
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    loss = smoothing(model(images), labels)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_loss += float(loss.detach()) * len(labels)
                train_seen += len(labels)
            evaluation = _evaluate(model, val_loader, device, val_loader.dataset)
            reporter.epoch(epoch, epoch_metrics(len(settings["class_names"]), train_loss / max(1, train_seen), evaluation["loss"],
                                               evaluation["top1"], evaluation["top5"]))
            if evaluation["top1"] > best_top1:
                best_top1, bad_epochs = evaluation["top1"], 0
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
                if settings["patience"] and bad_epochs >= settings["patience"]:
                    break

        if best_state is None:
            raise RuntimeError("training finished without a best epoch")
        torch.save({"arch": settings["arch"], "class_names": [safe_label(n) for n in settings["class_names"]], "image_size": settings["image_size"],
                    "mean": [float(v) for v in model.pretrained_cfg["mean"]], "std": [float(v) for v in model.pretrained_cfg["std"]],
                    "state_dict": best_state}, model_dir / "best.pth")
        reporter.event(f"Training finished in {time.monotonic() - started:.0f}s.", curated=True, percent=100.0)

        # The documents come from the weights the run keeps, read back the safe way: what is published is what the user gets.
        checkpoint = load_best(model_dir / "best.pth")
        final = build_model(checkpoint["arch"], len(settings["class_names"]), checkpoint["image_size"], None).to(device)
        final.load_state_dict(checkpoint["state_dict"])
        records = _evaluate(final, val_loader, device, val_loader.dataset)["records"]
        series = metrics_series(reporter.points)
        documents = [{"type": "metrics-series", "file": "metrics-series.json"}]
        write_json(model_dir / "metrics-series.json", series)
        documents += _evaluation_documents(records, settings["class_names"], settings["data_dir"], model_dir)
        write_json(model_dir / "results.json", {"documents": documents})
        finish(result_file, "completed", bestWeightsFile="best.pth", metrics=series["final"])
        return 0
    except RequestError as exc:
        finish(result_file, "failed", error=str(exc)[:300])
    except Exception as exc:  # noqa: BLE001 - every failure becomes a result, not a traceback the worker has to parse
        if _is_out_of_memory(exc):
            finish(result_file, "failed", error=GPU_MEMORY_MESSAGE)
        else:
            gc.collect()  # a half-built object's noisy __del__ would otherwise print after these lines, which are all the worker keeps
            print(f"timm runner failed: {type(exc).__name__}: {str(exc)[:500]}", file=sys.stderr, flush=True)
            print("timm runner traceback: " + " | ".join(line.strip() for line in traceback.format_tb(exc.__traceback__)[-4:])[:700], file=sys.stderr, flush=True)
            finish(result_file, "failed", error=f"timm training failed: {type(exc).__name__}")
    return 1


def _split_transform(model, settings: dict, is_training: bool):
    """The transform of one split, built from the model's own mean and standard deviation."""
    cfg = model.pretrained_cfg
    return make_transform(settings["image_size"], cfg["mean"], cfg["std"], transform_options(settings["augmentation"], is_training))


def self_check() -> int:
    prepare_environment()
    import importlib.metadata as metadata

    import timm  # noqa: F401

    print(f"timm {metadata.version('timm')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--self-check"]:
        return self_check()
    if len(argv) != 3:
        print("usage: run_timm.py <request.json> <result.json> <events.jsonl>", file=sys.stderr)
        return 2
    prepare_environment()
    for stream in (sys.stdout, sys.stderr):  # timm prints tables with box characters; a Windows console code page cannot encode them
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    return run(*argv)


if __name__ == "__main__":
    sys.exit(main())
