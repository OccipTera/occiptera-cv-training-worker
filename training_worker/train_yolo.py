"""One-shot YOLO fine-tuning worker.

Invoked by ``training_service.py`` as:

    python training_worker.py <train_request_json> <result_json> <log_jsonl>

The request JSON carries Blob input/output keys, the base model id, epochs and
batch size. The worker stages input data and publishes the best weights
directly to Blob Storage; local files are disposable scratch only.

Log lines are JSONL records of the shape
``{timestamp, run_id, level, source, message, percent?}`` — the API tails this
file and forwards each line to the client's terminal/progress bar.
"""

import contextlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from cvf_core.domain.class_labels import safe_class_label
from cvf_core.domain.training_results import (
    MAX_EPOCH_POINTS,
    downsample,
    epoch_point,
    metrics_series_document,
)
from training_worker.adapters import adapter_for
from training_worker.adapters.ultralytics_classify import relabel_best_weights

SHARED_MEMORY_PER_WORKER = 1024 * 1024 * 1024

# The handler passes this one message on to the user as it is.
MODEL_NOT_AVAILABLE = (
    "This model is not available in this training component. Update the connector, or choose another model."
)

# The segmentation mask metrics the trainer reports, in the order the log lines show them.
MASK_METRICS = (("mask mAP50-95", "metrics/mAP50-95(M)"), ("mask mAP50", "metrics/mAP50(M)"))


def _base_weights_name(model_id: object, family_id: str, task_type: str) -> str:
    """The base weights file of the requested model, named by this worker's own catalogue.

    The id comes from a queue message and the name ends up in a file path, a download address and a pickle load,
    so nothing is built from the request string: the model must be in the catalogue, under the family being trained.
    """
    from cvf_core.domain.catalog import load_catalog
    from cvf_core.domain.training_contract import load_training_contract

    model = load_catalog().training_model(model_id)
    if model is None or model.family != family_id or load_training_contract().family(model.family).task != task_type:
        raise ValueError(MODEL_NOT_AVAILABLE)
    return f"{model.id}.pt"


def _localize_data_yaml(data_yaml: Path, data_dir: Path) -> None:
    """Point ``data.yaml`` at this worker's copy of the dataset.

    The API writes an absolute ``path`` from its own filesystem. That only
    resolved when the API and the worker shared an identical path layout;
    after downloading the dataset the worker must use its own directory.
    """
    import yaml

    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    config["path"] = str(data_dir.resolve())
    data_yaml.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _rebuild_images(source_video: dict, data_dir: Path, data_yaml: Path, scratch_dir: Path, blob,
                    log_file: Path, run_id: str) -> None:
    """Cut the annotated frames out of the source video and create the train/val split.

    The API only prepares labels (it never decodes video). The video is fetched
    pinned to the version the media check validated, used, and deleted again.
    """
    from cvf_core.blob.client import BlobModifiedError
    from cvf_core.domain.training_images import ensure_train_val_split, materialize_training_images

    local_video = source_video.get("local_path")
    video_path = Path(str(local_video)) if local_video else scratch_dir / "source-video"
    if not local_video:
        # No parent handed us a copy: fetch it here, pinned to the version the media check validated.
        _log(log_file, run_id, "Downloading the source video.", curated=True)
        try:
            blob.download(str(source_video["container"]), str(source_video["key"]), video_path,
                          etag=source_video.get("etag") or None)
        except BlobModifiedError as exc:
            raise RuntimeError("The source video changed after it was checked (video.modified).") from exc
    try:
        _log(log_file, run_id, "Rebuilding training images from the source video.", curated=True)
        image_count, _ = materialize_training_images(data_dir, video_path)
        _log(log_file, run_id, f"Prepared {image_count} training images.", curated=True)
        validation_count, independent = ensure_train_val_split(data_dir, data_yaml)
    finally:
        # Free the disk as soon as the frames are cut, whoever downloaded the video: it can be several GB and training
        # runs for hours afterwards. (A handed-over copy is also removed with the handler's scratch folder; a missing
        # file is no problem there.)
        video_path.unlink(missing_ok=True)
    if independent:
        _log(log_file, run_id,
             f"Created a train/validation split ({image_count - validation_count} train, "
             f"{validation_count} validation images).", curated=True)
    else:
        _log(log_file, run_id,
             "Only one labelled image is available; it is used for both training and validation, "
             "so validation metrics will not show generalisation.", level="warn", curated=True)


def _log(log_file: Path, run_id: str, message: str, level: str = "info",
         percent: float | None = None, curated: bool = False, epoch_metrics: dict | None = None) -> None:
    """Append one JSONL record to the run's log file.

    ``curated`` marks the human-readable, high-level lines that the API is
    allowed to forward to its console and the client terminal. The key is
    omitted when ``curated`` is false so older readers keep working. ``epoch_metrics`` is a finished
    epoch's point (``epoch`` plus contract metric ids), written as ``epochMetrics``.
    """
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "level": level,
        "source": "training-worker",
        "message": message.rstrip("\r\n"),
    }
    if percent is not None:
        record["percent"] = round(float(percent), 2)
    if curated:
        record["curated"] = True
    if epoch_metrics:
        record["epochMetrics"] = epoch_metrics
    with log_file.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
        stream.flush()
    print(json.dumps(record), flush=True)


def _metric_value(metrics, *keys: str) -> float | None:
    for key in keys:
        value = metrics.get(key) if hasattr(metrics, "get") else None
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return None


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


def _training_losses(trainer) -> dict[str, float]:
    values = getattr(trainer, "tloss", None)
    names = getattr(trainer, "loss_names", None)
    if hasattr(values, "items"):  # Ultralytics 8.4 keeps the running losses as a name-to-value map
        return {str(n): v for n, raw in values.items() if (v := _as_float(raw)) is not None}
    if values is None or names is None:
        return {}
    try:
        values = values.tolist() if hasattr(values, "tolist") else list(values)
        names = list(names)
    except TypeError:
        return {}
    return {
        str(name): value
        for name, raw_value in zip(names, values)
        if (value := _as_float(raw_value)) is not None
    }


def _learning_rates(trainer) -> dict[str, float]:
    rates = getattr(trainer, "lr", None)
    if isinstance(rates, dict):
        return {
            str(name): value
            for name, raw_value in rates.items()
            if (value := _as_float(raw_value)) is not None
        }
    optimizer = getattr(trainer, "optimizer", None)
    groups = getattr(optimizer, "param_groups", [])
    return {
        f"lr/pg{index}": value
        for index, group in enumerate(groups)
        if (value := _as_float(group.get("lr"))) is not None
    }


def _class_names(data_yaml: Path) -> list[str]:
    """The class names ``data.yaml`` lists, in class-id order (it holds a list or an id-to-name map)."""
    import yaml

    names = (yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}).get("names") or []
    if isinstance(names, dict):
        try:
            names = [name for _, name in sorted(names.items(), key=lambda item: int(item[0]))]
        except (TypeError, ValueError):
            return []
    return [str(name) for name in names]


def _best_epoch(points: list[dict], metric_id: str) -> int | None:
    """The epoch with the highest value of ``metric_id`` (the first of equals), or None when no point has it."""
    candidates = [p for p in points if metric_id in p]
    return max(candidates, key=lambda p: p[metric_id])["epoch"] if candidates else None


def _write_results(out_dir: Path, adapter, points: list[dict], documents: list[dict]) -> list[str]:
    """Write the metrics series, the adapter's documents and the ``results.json`` manifest into ``out_dir``.

    Returns the document types written. The handler reads the manifest and nothing else.
    """
    from cvf_core.domain.training_contract import load_training_contract

    contract = load_training_contract()
    family = contract.family(adapter.family)
    best_id = (family.best if family is not None else None) or contract.best
    best_epoch = _best_epoch(points, best_id)
    best_point = next((p for p in points if p["epoch"] == best_epoch), {})
    final = {k: v for k, v in best_point.items() if k not in ("epoch", "boxLoss")}
    series = metrics_series_document(downsample(points, MAX_EPOCH_POINTS, 20), final, best_epoch)
    manifest = []
    for document in [series, *documents]:
        name = f"{document['type']}.json"
        (out_dir / name).write_text(json.dumps(document), encoding="utf-8")
        manifest.append({"type": document["type"], "file": name})
    _write_manifest(out_dir, manifest)
    return [entry["type"] for entry in manifest]


def _write_manifest(out_dir: Path, manifest: list[dict]) -> None:
    """Replace ``results.json`` in one step: this process may be stopped at any moment once the result is written."""
    temporary = out_dir / "results.json.tmp"
    temporary.write_text(json.dumps({"documents": manifest}), encoding="utf-8")
    temporary.replace(out_dir / "results.json")


def _add_sample_predictions(out_dir: Path, adapter, trainer, class_names: list[str], log_file: Path, run_id: str) -> None:
    """Add the sample predictions to the results already written. Never raises: the run is complete without them."""
    try:
        documents = adapter.sample_predictions(trainer, class_names, out_dir / "best.pt", out_dir)
        if not documents:
            _log(log_file, run_id, "No sample predictions are available for this run.", curated=True)
            return
        manifest = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))["documents"]
        for document in documents:
            name = f"{document['type']}.json"
            (out_dir / name).write_text(json.dumps(document), encoding="utf-8")
            manifest.append({"type": document["type"], "file": name})
        _write_manifest(out_dir, manifest)
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - the pictures are optional
        # Neither report may raise: a cp1252 console cannot print the message, a full disk cannot log it.
        with contextlib.suppress(Exception):
            print(f"Sample predictions left out: {exc}", flush=True)
        with contextlib.suppress(Exception):
            _log(log_file, run_id, f"No sample predictions are available for this run ({type(exc).__name__}).",
                 level="warn", curated=True)


def _dataset_summary(data_dir: Path) -> tuple[dict[str, int], int]:
    split_images = {
        split: sum(
            1
            for path in (data_dir / "images" / split).rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        for split in ("train", "val")
    }
    class_ids: set[int] = set()
    labels_dir = data_dir / "labels"
    for label_file in labels_dir.rglob("*.txt") if labels_dir.is_dir() else ():
        for line in label_file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            try:
                class_ids.add(int(parts[0]))
            except ValueError:
                continue
    return split_images, len(class_ids)


def _classify_dataset_summary(data_dir: Path) -> tuple[dict[str, int], int]:
    """The classification dataset's counts: the pictures in each split and the number of class folders under train.

    The handler lays the pictures out as ``train/NNN/*.jpg`` and ``val/NNN/*.jpg`` (NNN the zero-padded class id),
    so a split's count is every picture under it and the class count is the number of class folders under ``train``.
    """
    split_images = {
        split: sum(
            1
            for path in (data_dir / split).rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        for split in ("train", "val")
    }
    train_dir = data_dir / "train"
    class_count = sum(1 for path in train_dir.iterdir() if path.is_dir()) if train_dir.is_dir() else 0
    return split_images, class_count


def _select_dataloader_workers(cpu_count: int | None, shared_memory_bytes: int) -> int:
    cpu_limit = max(0, (cpu_count or 1) - 1)
    memory_limit = max(0, shared_memory_bytes // SHARED_MEMORY_PER_WORKER)
    from cvf_core.settings.tunables import get_tunables

    return min(get_tunables().training_max_dataloader_workers, cpu_limit, memory_limit)


def main() -> None:
    if len(sys.argv) != 4:
        print(
            "Usage: python training_worker.py <train_request_json> <result_json> <log_jsonl>",
            file=sys.stderr,
        )
        sys.exit(2)

    request_path, result_path, log_path = (Path(p) for p in sys.argv[1:4])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    run_id = request["run_id"]
    model_id = request.get("modelId", "yolov8n")
    task_type = request.get("task", "detect")

    log_file = log_path
    log_file.unlink(missing_ok=True)
    _log(log_file, run_id, "Training worker starting.", curated=True)

    result_file = Path(result_path)

    def finish(status: str, model_path: str | None = None, error: str | None = None,
               metrics: dict | None = None, best_weights_file: str | None = None) -> None:
        payload: dict = {
            "status": status,
            "returncode": 0 if status == "completed" else 1,
            "modelPath": model_path,
        }
        if best_weights_file:
            payload["bestWeightsFile"] = best_weights_file
        if metrics:
            payload["metrics"] = metrics
        if error:
            payload["error"] = error
        temporary_file = result_file.with_name(f"{result_file.name}.tmp")
        temporary_file.write_text(json.dumps(payload), encoding="utf-8")
        temporary_file.replace(result_file)

    scratch_dir: Path | None = None
    data_dir: Path | None = None
    model_dir: Path | None = None
    completed = False
    try:
        family = request.get("family")
        adapter = adapter_for(family)
        if task_type not in {"detect", "segment", "obb", "classify"}:
            raise ValueError(f"Unsupported YOLO task type: {task_type}")
        weights_name = _base_weights_name(model_id, adapter.family, task_type)
        if "parameters" in request:
            from cvf_core.domain.training_contract import load_training_contract, validate_parameters

            parameters = validate_parameters(load_training_contract(), adapter.family, request["parameters"])
        else:
            parameters = {
                "epochs": int(request.get("epochs", 50)),
                "batchSize": int(request.get("batchSize", 16)),
                "imageSize": int(request.get("imgsz", 640)),
            }
        epochs = parameters.get("epochs", 50)
        batch = parameters.get("batchSize", 16)
        image_size = parameters.get("imageSize", 640)
        framework_args = adapter.framework_args(parameters)
        from cvf_core.blob import StagingArea, keys
        from cvf_core.settings import load_worker_settings
        from cvf_core.worker.artifacts import worker_blob_client

        settings = load_worker_settings()
        if not run_id.startswith("train-") or "/" in run_id or "\\" in run_id or ".." in run_id:
            raise ValueError("Invalid training run id")
        artifact_key = keys.training_key(run_id, "models/best.pt")
        if request.get("artifact_key") != artifact_key:
            raise ValueError("Training artifact key does not match the run id")
        container = str(request["data_container"])
        if request.get("artifact_container") != container:
            raise ValueError("Training input and output containers must match")

        scratch_dir = Path(settings.upload_dir) / "training" / run_id
        model_dir = scratch_dir / "models"
        # The handler that spawned this process does the storage work (stages the data, hands over the source video,
        # publishes the weights), so this process normally touches no storage at all and holds no credential.
        staging: StagingArea | None = None
        local_data_dir = request.get("local_data_dir")
        if local_data_dir:
            # The handler already prepared the dataset on this machine.
            data_dir = Path(str(local_data_dir))
        else:
            input_prefix = keys.training_key(run_id, "input/")
            if request.get("data_prefix") != input_prefix:
                raise ValueError("Training input prefix does not match the run id")
            data_dir = scratch_dir / "data"
            staging = StagingArea(worker_blob_client(), settings)
            staged_count = staging.stage_prefix(container, input_prefix, data_dir)
            if staged_count == 0:
                raise FileNotFoundError(f"No training data found at {container}/{input_prefix}")
        if not data_dir.is_dir():
            raise FileNotFoundError(f"Exported dataset dir not found: {data_dir}")
        data_yaml: Path | None = None
        if task_type == "classify":
            # The handler has already cut and labelled the pictures into train/NNN and val/NNN folders; there is no
            # data.yaml and no source video to rebuild from.
            if request.get("images") != "ready":
                raise ValueError("a classification run needs the prepared pictures (images=ready)")
            _log(log_file, run_id, f"Preparing training dataset from '{data_dir}'.", curated=True)
            split_images, class_count = _classify_dataset_summary(data_dir)
        else:
            data_yaml = data_dir / "data.yaml"
            if not data_yaml.is_file():
                raise FileNotFoundError(f"Dataset has no data.yaml: {data_yaml}")
            _localize_data_yaml(data_yaml, data_dir)
            source_video = request.get("source_video")
            if source_video:
                _rebuild_images(source_video, data_dir, data_yaml, scratch_dir,
                                None if source_video.get("local_path") else worker_blob_client(), log_file, run_id)
            _log(log_file, run_id, f"Preparing training dataset from '{data_yaml}'.", curated=True)
            split_images, class_count = _dataset_summary(data_dir)
        _log(
            log_file,
            run_id,
            "Validated dataset: "
            f"{split_images['train']} training images, {split_images['val']} validation images, "
            f"{class_count} labeled classes.",
            curated=True,
        )

        model_dir.mkdir(parents=True, exist_ok=True)

        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            shared_memory_bytes = shutil.disk_usage("/dev/shm").total
        except OSError:
            shared_memory_bytes = 0
        workers = _select_dataloader_workers(os.cpu_count(), shared_memory_bytes)
        amp = device == "cuda"
        _log(log_file, run_id, f"Device: {device}", curated=True)
        _log(
            log_file,
            run_id,
            f"Shared memory: {shared_memory_bytes / (1024 ** 3):.1f} GiB; "
            f"data-loader workers: {workers}.",
            curated=True,
        )
        if device == "cuda":
            _log(log_file, run_id, f"GPU: {torch.cuda.get_device_name(0)}", curated=True)
        learning_rate = parameters.get("learningRate", "auto")
        augmentation = parameters.get("augmentation", "standard")
        patience = parameters.get("patience")
        _log(
            log_file,
            run_id,
            f"Training settings: epochs={epochs}, image size={image_size}, batch={batch}, "
            f"learning rate={learning_rate}, augmentation={augmentation}, "
            f"early stopping={'off' if patience is None else patience}, "
            f"workers={workers}, pretrained=True, mixed precision={amp}, "
            f"optimizer={framework_args['optimizer']}.",
            curated=True,
        )

        _log(log_file, run_id, f"Loading base model '{weights_name}'…", curated=True)
        from training_worker.weights import base_weights_reference, configure_ultralytics
        configure_ultralytics()
        from ultralytics import YOLO
        model = YOLO(base_weights_reference(weights_name), task=task_type)
        _log(log_file, run_id, f"Loaded {task_type.upper()} base model '{weights_name}'.", curated=True)

        # Ultralytics emits fit-epoch callbacks after validation metrics update.
        total_epochs = epochs
        epoch_state = {"done": 0}
        progress_state = {"epoch_started": time.monotonic(), "last_batch_log": 0}
        final_metrics: dict[str, float] = {}
        mask_final: dict[str, float] = {}  # the segmentation mask metrics, kept out of the result and the epoch points
        if task_type == "classify":
            if "class_names" not in request:
                raise ValueError("a classification run needs the class names")
            class_names = [safe_class_label(name) for name in request["class_names"]]
        else:
            class_names = _class_names(data_yaml)
        epoch_points: list[dict] = []
        result_documents: list[dict] = []
        finished: dict = {}

        def on_fit_epoch_end(trainer) -> None:
            completed = max(epoch_state["done"] + 1, int(getattr(trainer, "epoch", -1)) + 1)
            epoch_state["done"] = completed
            actual_total = max(1, int(getattr(trainer, "epochs", total_epochs)))
            percent = 100.0 * min(completed, actual_total) / actual_total
            metrics = getattr(trainer, "metrics", {}) or {}
            epoch_details: dict[str, float] = {}
            if task_type == "classify":
                # A classification trainer reports one train loss and the accuracy metrics; the detection aliases
                # (precision, recall, mAP) do not apply.
                for name, value in _training_losses(trainer).items():
                    epoch_details[f"train {name}"] = value
                for label, key in (
                    ("val loss", "val/loss"),
                    ("top-1 accuracy", "metrics/accuracy_top1"),
                    ("top-5 accuracy", "metrics/accuracy_top5"),
                ):
                    value = _metric_value(metrics, key)
                    if value is not None:
                        epoch_details[label] = value
                for name, final_name in (("top-1 accuracy", "val_top1_accuracy"), ("top-5 accuracy", "val_top5_accuracy")):
                    if name in epoch_details:
                        final_metrics[final_name] = epoch_details[name]
            else:
                aliases = {
                    "precision": ("metrics/precision(B)",),
                    "recall": ("metrics/recall(B)",),
                    "mAP50": ("metrics/mAP50(B)",),
                    "mAP50-95": ("metrics/mAP50-95(B)",),
                    "val box loss": ("val/box_loss",),
                    "val cls loss": ("val/cls_loss",),
                    "val dfl loss": ("val/dfl_loss",),
                }
                for label, keys in aliases.items():
                    value = _metric_value(metrics, *keys)
                    if value is not None:
                        epoch_details[label] = value
                for name, value in _training_losses(trainer).items():
                    epoch_details[f"train {name}"] = value
                for name in ("precision", "recall", "mAP50", "mAP50-95"):
                    if name in epoch_details:
                        final_metrics[f"val_{name.replace('-', '_')}"] = epoch_details[name]
            epoch_details.update(_learning_rates(trainer))
            mask_details: list[tuple[str, float]] = []
            if task_type == "segment":
                for label, key in MASK_METRICS:
                    value = _metric_value(metrics, key)
                    if value is not None:
                        mask_details.append((label, value))
                        mask_final[label] = value
            logged_epoch = min(completed, actual_total)
            point = None
            if not epoch_points or logged_epoch > epoch_points[-1]["epoch"]:
                # The final validation of best.pt fires this callback once more; only the first report of an epoch counts.
                point = epoch_point(logged_epoch, adapter.epoch_metrics(trainer))
                epoch_points.append(point)
                del epoch_points[:-MAX_EPOCH_POINTS]
            elapsed = time.monotonic() - progress_state["epoch_started"]
            entries = list(epoch_details.items())
            if mask_details:
                # The mask entries sit directly after the box mAP50-95 entry, before the val losses.
                position = next(
                    (index + 1 for index, (name, _) in enumerate(entries) if name == "mAP50-95"),
                    next((index for index, (name, _) in enumerate(entries) if name == "val box loss"), len(entries)),
                )
                entries[position:position] = mask_details
            detail_text = ", ".join(f"{name} {value:.4f}" for name, value in entries)
            suffix = f" — {detail_text}" if detail_text else ""
            _log(
                log_file, run_id,
                f"Epoch {min(completed, actual_total)}/{actual_total} completed in "
                f"{elapsed:.1f}s{suffix}",
                percent=percent,
                curated=True,
                epoch_metrics=point,
            )

        def on_train_end(trainer) -> None:
            # The final validation of best.pt has run: its confusion matrix is on the trainer's validator.
            finished["trainer"] = trainer
            result_documents.extend(adapter.result_documents(trainer, class_names))
            if not result_documents:
                _log(log_file, run_id, "No confusion matrix is available for this run.", curated=True)

        def on_train_epoch_start(trainer) -> None:
            epoch = int(getattr(trainer, "epoch", epoch_state["done"]))
            actual_total = max(1, int(getattr(trainer, "epochs", total_epochs)))
            progress_state["epoch_started"] = time.monotonic()
            progress_state["last_batch_log"] = 0
            _log(
                log_file,
                run_id,
                f"Epoch {epoch + 1}/{actual_total}: training batches started "
                f"({getattr(trainer, 'nb', 'unknown')} batches).",
                curated=True,
            )

        def on_train_batch_end(trainer) -> None:
            batch_index = int(getattr(trainer, "batch_i", -1)) + 1
            batch_count = int(getattr(trainer, "nb", 0) or 0)
            if batch_index <= 0 or batch_count <= 0:
                return
            interval = max(1, (batch_count + 9) // 10)
            now = time.monotonic()
            if batch_index != batch_count and batch_index % interval and now - progress_state["last_batch_log"] < 10:
                return
            progress_state["last_batch_log"] = now
            epoch = int(getattr(trainer, "epoch", epoch_state["done"]))
            actual_total = max(1, int(getattr(trainer, "epochs", total_epochs)))
            percent = 100.0 * (epoch + min(batch_index / batch_count, 1.0)) / actual_total
            losses = _training_losses(trainer)
            loss_text = ", ".join(f"{name} {value:.4f}" for name, value in losses.items())
            elapsed = now - progress_state["epoch_started"]
            suffix = f"; {loss_text}" if loss_text else ""
            _log(
                log_file,
                run_id,
                f"Epoch {epoch + 1}/{actual_total}: batch {batch_index}/{batch_count} "
                f"({100.0 * batch_index / batch_count:.0f}%), {elapsed:.1f}s elapsed{suffix}",
                percent=percent,
                curated=True,
            )

        def on_train_start(trainer) -> None:
            _log(
                log_file,
                run_id,
                f"Ultralytics training initialized: {getattr(trainer, 'nb', 'unknown')} "
                f"batches per epoch, {getattr(trainer, 'epochs', total_epochs)} epochs.",
                curated=True,
            )

        def on_val_start(trainer) -> None:  # noqa: ARG001
            if epoch_state["done"] >= total_epochs:
                return  # the final validation of best.pt after the last epoch is not an epoch of its own
            completed = epoch_state["done"] + 1
            _log(
                log_file,
                run_id,
                f"Epoch {completed}/{total_epochs}: validation started.",
                curated=True,
            )

        def on_val_end(trainer) -> None:  # noqa: ARG001
            if epoch_state["done"] >= total_epochs:
                return  # the final validation of best.pt after the last epoch is not an epoch of its own
            completed = epoch_state["done"] + 1
            _log(
                log_file,
                run_id,
                f"Epoch {completed}/{total_epochs}: validation completed.",
                curated=True,
            )

        def on_model_save(trainer) -> None:
            save_dir = getattr(trainer, "save_dir", None)
            checkpoint = Path(save_dir) / "weights" / "last.pt" if save_dir else None
            if checkpoint and checkpoint.is_file():
                _log(
                    log_file,
                    run_id,
                    f"Checkpoint saved after epoch {int(getattr(trainer, 'epoch', 0)) + 1}: "
                    f"{checkpoint}",
                    curated=True,
                )

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.add_callback("on_train_epoch_start", on_train_epoch_start)
        model.add_callback("on_train_batch_end", on_train_batch_end)
        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_val_start", on_val_start)
        model.add_callback("on_val_end", on_val_end)
        model.add_callback("on_model_save", on_model_save)
        model.add_callback("on_train_end", on_train_end)

        _log(
            log_file, run_id,
            f"Starting {task_type.upper()} training: {weights_name}, {epochs} epochs, batch {batch}.",
            curated=True,
        )
        results = model.train(
            data=str(data_dir) if task_type == "classify" else str(data_yaml),
            project=str(model_dir),
            name=run_id,
            exist_ok=True,
            pretrained=True,
            device=device,
            workers=workers,
            amp=amp,
            verbose=False,
            save=True,
            **framework_args,
        )

        _log(log_file, run_id, "Training epochs finished; locating the best checkpoint.", curated=True)
        # Locate the best weights.
        best_pt: Path | None = None
        save_dir = getattr(results, "save_dir", None)
        if save_dir:
            candidate = Path(save_dir) / "weights" / "best.pt"
            if candidate.is_file():
                best_pt = candidate
        if best_pt is None:
            fallback = model_dir / run_id / "weights" / "best.pt"
            if fallback.is_file():
                best_pt = fallback
        if best_pt is None:
            raise RuntimeError("Training finished but no best.pt weights were produced")
        if task_type == "classify":
            # The handed-over weights must carry the run's own class names, not the base model's; a failure here
            # fails the run (it is not optional).
            relabel_best_weights(best_pt, model_dir, class_names)

        # Copy best weights to a stable path so the API can report one location.
        stable = model_dir / "best.pt"
        shutil.copy2(best_pt, stable)
        model_reference = f"blob://{container}/{artifact_key}"
        weights_out = request.get("local_model_dir")
        results_written = False
        if weights_out:
            # The parent publishes: leave the weights where it can read them (this process's scratch is removed).
            Path(str(weights_out)).mkdir(parents=True, exist_ok=True)
            handed_over = Path(str(weights_out)) / "best.pt"
            shutil.copy2(stable, handed_over)
            best_weights_file = str(handed_over)
            if epoch_points:
                try:
                    _write_results(Path(str(weights_out)), adapter, epoch_points, result_documents)
                    results_written = True
                except Exception as exc:  # noqa: BLE001 - the weights are what matters; the results are optional
                    _log(log_file, run_id, f"The result documents could not be written: {exc}", level="warn", curated=True)
            _log(log_file, run_id, "Best checkpoint saved; uploading it next.", curated=True)
        else:
            if staging is None:
                staging = StagingArea(worker_blob_client(), settings)
            staging.publish_file(container, artifact_key, stable)
            best_weights_file = None
            _log(log_file, run_id, f"Best checkpoint published to '{model_reference}'.", curated=True)

        metrics = dict(final_metrics)
        if task_type == "classify":
            # A classification run has no mAP; the top-1 accuracy is the headline number.
            top1 = _metric_value(results, "metrics/accuracy_top1")
            if top1 is not None:
                metrics["val_top1_accuracy"] = top1
        else:
            map50 = _metric_value(results, "metrics/mAP50(B)")
            map5095 = _metric_value(results, "metrics/mAP50-95(B)")
            if map50 is not None:
                metrics["val_mAP50"] = map50
            if map5095 is not None:
                metrics["val_mAP50_95"] = map5095
        metric_summary = ", ".join(f"{name}={value:.4f}" for name, value in metrics.items())
        mask_summary_parts: list[str] = []
        if task_type == "segment":
            for label, key in MASK_METRICS:
                value = _metric_value(results, key)
                if value is None:
                    value = mask_final.get(label)
                if value is not None:
                    mask_summary_parts.append(f"{label} {value:.4f}")
        if mask_summary_parts:
            mask_summary = ", ".join(mask_summary_parts)
            metric_summary = f"{metric_summary}, {mask_summary}" if metric_summary else mask_summary
        save_dir = Path(save_dir) if save_dir else model_dir / run_id
        completion = (
            f"Training completed. Results saved to: {save_dir}. "
            f"Best weights: {model_reference}"
        )
        if metric_summary:
            completion += f" ({metric_summary})"
        _log(log_file, run_id, completion,
             percent=100.0, curated=True)
        finish("completed", model_path=model_reference, metrics=metrics, best_weights_file=best_weights_file)
        completed = True
        # The pictures come last: the weights are handed over and the result is written, so a crash or a stall here
        # loses only them (the parent stops a process that stays too long after its result).
        if results_written and "trainer" in finished:
            if not data_dir.resolve().is_relative_to(scratch_dir.resolve()):
                shutil.rmtree(scratch_dir, ignore_errors=True)  # now, in case this process is stopped
            _add_sample_predictions(Path(str(weights_out)), adapter, finished["trainer"], class_names, log_file, run_id)
        _log(log_file, run_id, f"Worker finished successfully for run {run_id}.",
             curated=True)
    except Exception as exc:  # noqa: BLE001 - any failure is a FAILED result
        if completed:
            # The result is already written: nothing may replace it with "failed" or change the exit code.
            with contextlib.suppress(Exception):
                _log(log_file, run_id, f"Training problem after the result was written: {type(exc).__name__}",
                     level="warn", curated=True)
            return
        message = (
            f"Training aborted: {exc}"
            if isinstance(exc, FileNotFoundError)
            else f"Training failed: {exc}"
        )
        _log(log_file, run_id, message, level="error", curated=True)
        finish("failed", error=str(exc))
        sys.exit(1)
    finally:
        if scratch_dir is not None:
            shutil.rmtree(scratch_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
