import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from cvf_core.domain.catalog import load_catalog
from cvf_core.domain.training_contract import load_training_contract
from training_worker.adapters import ADAPTERS, UltralyticsDetectAdapter
from training_worker.train_yolo import MODEL_NOT_AVAILABLE, _select_dataloader_workers, main


class _Matrix:
    """A numpy-like matrix: ``.T`` and ``.tolist()``."""

    def __init__(self, rows):
        self.rows = rows

    @property
    def T(self):  # noqa: N802 - numpy's name
        return _Matrix([list(column) for column in zip(*self.rows)])

    def tolist(self):
        return self.rows


def _run_worker(tmp_path, monkeypatch, worker_env, request, matrix=None, epochs_run=None, extra_metrics=None):
    """Run the worker's main() over a fake torch/ultralytics and a request file.

    Returns ``(recorded, result, records, exit_code)``: what ``model.train`` received, the result
    payload, the log records and the ``SystemExit`` code (``None`` when main() returned).
    ``matrix`` is the confusion matrix the fake validator holds (none by default); ``epochs_run`` is how many epochs
    the fake trains (None: one report of a 2-epoch run; a number: that many, then the final validation of best.pt reports once more, as Ultralytics does);
    ``extra_metrics`` are extra keys the fake trainer's metrics hold (none by default).
    ``recorded`` has no ``train_options`` when the run fails before training starts.
    """
    from cvf_core.blob import keys

    settings = worker_env.settings
    monkeypatch.setattr(
        "cvf_core.blob.build_blob_client", lambda _: worker_env.blob_client
    )
    run_id = request["run_id"]
    input_prefix = keys.training_key(run_id, "input/")
    artifact_key = keys.training_key(run_id, "models/best.pt")
    data_dir = tmp_path / "dataset"
    for split in ("train", "val"):
        (data_dir / "images" / split).mkdir(parents=True)
        (data_dir / "labels" / split).mkdir(parents=True)
        (data_dir / "images" / split / "frame.jpg").write_bytes(b"image")
        (data_dir / "labels" / split / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (data_dir / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: car\n  1: bus\n")
    worker_env.staging.publish_directory(
        settings.blob.training_container, input_prefix, data_dir
    )

    recorded = {}

    class FakeModel:
        def __init__(self, weights, task):
            recorded["weights"] = weights
            recorded["task"] = task
            self.callbacks = {}

        def add_callback(self, name, callback):
            self.callbacks[name] = callback

        def train(self, **kwargs):
            recorded["train_options"] = kwargs
            save_dir = Path(kwargs["project"]) / kwargs["name"]
            weights_dir = save_dir / "weights"
            weights_dir.mkdir(parents=True)
            (weights_dir / "best.pt").write_bytes(b"weights")
            trainer = SimpleNamespace(
                epoch=0,
                epochs=2,
                nb=2,
                batch_i=0,
                tloss=[0.123, 0.456, 0.789],
                loss_names=["box_loss", "cls_loss", "dfl_loss"],
                lr={"lr/pg0": 0.001, "lr/pg1": 0.002},
                metrics={
                    "metrics/precision(B)": 0.8,
                    "metrics/recall(B)": 0.7,
                    "metrics/mAP50(B)": 0.75,
                    "metrics/mAP50-95(B)": 0.5,
                    "val/box_loss": 0.2,
                    "val/cls_loss": 0.3,
                    "val/dfl_loss": 0.4,
                    **(extra_metrics or {}),
                },
            )
            self.callbacks["on_train_start"](trainer)
            self.callbacks["on_train_epoch_start"](trainer)
            self.callbacks["on_train_batch_end"](trainer)
            self.callbacks["on_val_start"](trainer)
            self.callbacks["on_val_end"](trainer)
            trainer.validator = SimpleNamespace(
                confusion_matrix=None if matrix is None else SimpleNamespace(matrix=matrix)
            )
            if epochs_run is None:
                self.callbacks["on_fit_epoch_end"](trainer)
            else:
                for index in range(epochs_run):
                    trainer.epoch = index
                    trainer.epochs = epochs_run
                    trainer.tloss = [0.5 - 0.1 * index, 0.456, 0.789]
                    trainer.metrics["metrics/mAP50-95(B)"] = 0.2 + 0.1 * index
                    self.callbacks["on_fit_epoch_end"](trainer)
                # Ultralytics validates best.pt once more and reports it as one more epoch.
                trainer.epoch = epochs_run
                self.callbacks["on_fit_epoch_end"](trainer)
            self.callbacks["on_train_end"](trainer)
            return SimpleNamespace(save_dir=save_dir)

    class FakeCuda:
        @staticmethod
        def is_available():
            return False

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=FakeCuda()))
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeModel))
    monkeypatch.setattr("training_worker.train_yolo.os.cpu_count", lambda: 16)
    monkeypatch.setattr(
        "training_worker.train_yolo.shutil.disk_usage",
        lambda _: SimpleNamespace(total=8 * 1024 ** 3),
    )
    request_file = tmp_path / "request.json"
    result_file = tmp_path / "result.json"
    log_file = tmp_path / "worker.jsonl"
    request_file.write_text(json.dumps(request))
    monkeypatch.setattr(sys, "argv", [
        "train_yolo.py", str(request_file), str(result_file), str(log_file)
    ])

    exit_code = None
    try:
        main()
    except SystemExit as exc:
        exit_code = exc.code
    result = json.loads(result_file.read_text())
    records = [json.loads(line) for line in log_file.read_text().splitlines()]
    return recorded, result, records, exit_code


def test_worker_preserves_training_options_and_emits_migrated_logs(
    tmp_path, monkeypatch, capsys, worker_env
):
    from cvf_core.blob import keys

    container = worker_env
    settings = container.settings
    run_id = "train-worker-test"
    input_prefix = keys.training_key(run_id, "input/")
    artifact_key = keys.training_key(run_id, "models/best.pt")
    expected_data_dir = Path(settings.upload_dir) / "training" / run_id / "data"
    recorded, result, records, _ = _run_worker(tmp_path, monkeypatch, worker_env, {
        "run_id": run_id,
        "data_container": settings.blob.training_container,
        "data_prefix": input_prefix,
        "artifact_container": settings.blob.training_container,
        "artifact_key": artifact_key,
        "modelId": "yolo26n",
        "task": "detect",
        "epochs": 2,
        "batchSize": 4,
        "imgsz": 960,
    })
    console_output = capsys.readouterr().out

    options = recorded["train_options"]
    assert recorded["weights"] == "yolo26n.pt"
    assert options["imgsz"] == 960
    assert options["pretrained"] is True
    assert options["epochs"] == 2
    assert options["batch"] == 4
    assert options["workers"] == 4
    assert result["status"] == "completed"
    assert result["modelPath"] == (
        f"blob://{settings.blob.training_container}/{artifact_key}"
    )
    assert container.blob_client.download_bytes(
        settings.blob.training_container, artifact_key
    ) == b"weights"
    assert not expected_data_dir.exists()
    assert result["metrics"] == {
        "val_precision": 0.8,
        "val_recall": 0.7,
        "val_mAP50": 0.75,
        "val_mAP50_95": 0.5,
    }

    messages = [record["message"] for record in records]
    assert any("1 training images, 1 validation images, 1 labeled classes" in item for item in messages)
    assert any("pretrained=True" in item and "image size=960" in item for item in messages)
    assert any("Epoch 1/2: batch 1/2" in item and "box_loss 0.1230" in item for item in messages)
    assert any("Epoch 1/2 completed in" in item and "val box loss 0.2000" in item for item in messages)
    assert any("precision 0.8000" in item and "lr/pg0 0.0010" in item for item in messages)
    assert any("Training completed. Results saved to:" in item for item in messages)
    assert all(record.get("curated") is True for record in records)
    assert '"message": "Epoch 1/2: batch 1/2' in console_output


def test_worker_passes_exactly_the_legacy_arguments_to_model_train(
    tmp_path, monkeypatch, worker_env
):
    """A request with only the legacy keys trains exactly as before: the same argument set."""
    from cvf_core.blob import keys

    settings = worker_env.settings
    run_id = "train-worker-legacy-options"
    input_prefix = keys.training_key(run_id, "input/")
    artifact_key = keys.training_key(run_id, "models/best.pt")
    recorded, result, _, exit_code = _run_worker(tmp_path, monkeypatch, worker_env, {
        "run_id": run_id,
        "data_container": settings.blob.training_container,
        "data_prefix": input_prefix,
        "artifact_container": settings.blob.training_container,
        "artifact_key": artifact_key,
        "modelId": "yolo26n",
        "task": "detect",
        "epochs": 2,
        "batchSize": 4,
        "imgsz": 960,
    })

    assert result["status"] == "completed"
    assert exit_code is None
    scratch = Path(settings.upload_dir) / "training" / run_id
    assert recorded["train_options"] == {
        "data": str(scratch / "data" / "data.yaml"),
        "epochs": 2,
        "imgsz": 960,
        "batch": 4,
        "project": str(scratch / "models"),
        "name": run_id,
        "exist_ok": True,
        "pretrained": True,
        "device": "cpu",
        "workers": 4,
        "optimizer": "auto",
        "amp": False,
        "verbose": False,
        "save": True,
    }


def test_worker_passes_the_neutral_parameters_to_model_train(
    tmp_path, monkeypatch, worker_env
):
    """A request with neutral parameters reaches model.train through the adapter."""
    from cvf_core.blob import keys

    settings = worker_env.settings
    run_id = "train-worker-parameters"
    input_prefix = keys.training_key(run_id, "input/")
    artifact_key = keys.training_key(run_id, "models/best.pt")
    recorded, result, records, _ = _run_worker(tmp_path, monkeypatch, worker_env, {
        "run_id": run_id,
        "data_container": settings.blob.training_container,
        "data_prefix": input_prefix,
        "artifact_container": settings.blob.training_container,
        "artifact_key": artifact_key,
        "modelId": "yolo26n",
        "task": "detect",
        "parameters": {
            "epochs": 3,
            "batchSize": 8,
            "imageSize": 320,
            "learningRate": 0.01,
            "augmentation": "strong",
            "patience": 5,
        },
    })

    assert result["status"] == "completed"
    options = recorded["train_options"]
    assert options["epochs"] == 3
    assert options["batch"] == 8
    assert options["imgsz"] == 320
    assert options["lr0"] == 0.01
    assert options["optimizer"] == "SGD"
    assert options["degrees"] == 10
    assert options["scale"] == 0.7
    assert options["mixup"] == 0.15
    assert options["patience"] == 5
    messages = [record["message"] for record in records]
    assert any(
        "epochs=3" in item and "image size=320" in item and "batch=8" in item
        and "learning rate=0.01" in item and "augmentation=strong" in item
        and "early stopping=5" in item and "optimizer=SGD" in item
        for item in messages
    )


@pytest.mark.parametrize(
    ("augmentation", "expected"),
    [
        ("off", {"hsv_h": 0, "hsv_s": 0, "hsv_v": 0, "degrees": 0, "translate": 0,
                 "scale": 0, "fliplr": 0, "mosaic": 0, "mixup": 0}),
        ("light", {"hsv_h": 0.0075, "hsv_s": 0.35, "hsv_v": 0.2, "translate": 0.05,
                   "scale": 0.25, "fliplr": 0.5, "mosaic": 0.5}),
    ],
)
def test_worker_passes_the_augmentation_level_to_model_train(
    tmp_path, monkeypatch, worker_env, augmentation, expected
):
    from cvf_core.blob import keys

    settings = worker_env.settings
    run_id = f"train-worker-augmentation-{augmentation}"
    input_prefix = keys.training_key(run_id, "input/")
    artifact_key = keys.training_key(run_id, "models/best.pt")
    recorded, result, _, _ = _run_worker(tmp_path, monkeypatch, worker_env, {
        "run_id": run_id,
        "data_container": settings.blob.training_container,
        "data_prefix": input_prefix,
        "artifact_container": settings.blob.training_container,
        "artifact_key": artifact_key,
        "modelId": "yolo26n",
        "task": "detect",
        "parameters": {"augmentation": augmentation},
    })

    assert result["status"] == "completed"
    options = recorded["train_options"]
    for key, value in expected.items():
        assert options[key] == value
    # Only the keys present in the request are mapped: the run leaves the rest to the framework.
    assert "epochs" not in options
    assert "batch" not in options
    assert "imgsz" not in options
    assert options["optimizer"] == "auto"
    assert options["data"].endswith("data.yaml")
    assert options["name"] == run_id


@pytest.mark.parametrize(
    ("parameters", "error"),
    [
        ({"learningRate": 5}, "learningRate"),
        ({"bogus": 1}, "bogus"),
    ],
)
def test_worker_fails_before_downloading_for_invalid_parameters(
    tmp_path, monkeypatch, worker_env, parameters, error
):
    """Invalid parameters fail the run before any download: model.train is never reached."""
    from cvf_core.blob import keys

    settings = worker_env.settings
    run_id = "train-worker-invalid-parameters"
    input_prefix = keys.training_key(run_id, "input/")
    artifact_key = keys.training_key(run_id, "models/best.pt")
    recorded, result, records, exit_code = _run_worker(tmp_path, monkeypatch, worker_env, {
        "run_id": run_id,
        "data_container": settings.blob.training_container,
        "data_prefix": input_prefix,
        "artifact_container": settings.blob.training_container,
        "artifact_key": artifact_key,
        "modelId": "yolo26n",
        "task": "detect",
        "parameters": parameters,
    })

    assert result["status"] == "failed"
    assert exit_code == 1
    assert error in result["error"]
    assert "train_options" not in recorded
    messages = [record["message"] for record in records]
    assert any(record["level"] == "error" for record in records)
    assert not any("Downloading" in item for item in messages)


def test_worker_fails_before_downloading_for_an_unknown_family(
    tmp_path, monkeypatch, worker_env
):
    """An unknown family fails the run before any download: model.train is never reached."""
    from cvf_core.blob import keys

    settings = worker_env.settings
    run_id = "train-worker-unknown-family"
    input_prefix = keys.training_key(run_id, "input/")
    artifact_key = keys.training_key(run_id, "models/best.pt")
    recorded, result, records, exit_code = _run_worker(tmp_path, monkeypatch, worker_env, {
        "run_id": run_id,
        "data_container": settings.blob.training_container,
        "data_prefix": input_prefix,
        "artifact_container": settings.blob.training_container,
        "artifact_key": artifact_key,
        "modelId": "yolo26n",
        "task": "detect",
        "family": "nope",
    })

    assert result["status"] == "failed"
    assert exit_code == 1
    assert "unknown training family 'nope'" in result["error"]
    assert "train_options" not in recorded
    messages = [record["message"] for record in records]
    assert any(record["level"] == "error" for record in records)
    assert not any("Downloading" in item for item in messages)


def test_the_task_gate_accepts_segment_and_refuses_anything_else(
    tmp_path, monkeypatch, worker_env
):
    """The runner accepts the segment task the handler sets for the segment family, and nothing else."""
    _, result, _, exit_code = _run_worker(
        tmp_path / "segment", monkeypatch, worker_env,
        _worker_request(
            worker_env, "train-gate-segment", task="segment", family="ultralytics.segment", modelId="yolo26n-seg"
        ),
    )
    assert result["status"] == "completed" and exit_code is None

    _, result, _, exit_code = _run_worker(
        tmp_path / "classify", monkeypatch, worker_env, _worker_request(worker_env, "train-gate-classify", task="classify")
    )
    assert result["status"] == "failed" and exit_code == 1
    assert "Unsupported YOLO task type: classify" in result["error"]


def test_worker_preserves_aborted_message_for_missing_dataset(
    tmp_path, monkeypatch, worker_env
):
    from cvf_core.blob import keys

    container = worker_env
    settings = container.settings
    monkeypatch.setattr(
        "cvf_core.blob.build_blob_client", lambda _: container.blob_client
    )
    run_id = "train-worker-missing-dataset"
    input_prefix = keys.training_key(run_id, "input/")
    artifact_key = keys.training_key(run_id, "models/best.pt")
    request_file = tmp_path / "request.json"
    result_file = tmp_path / "result.json"
    log_file = tmp_path / "worker.jsonl"
    request_file.write_text(json.dumps({
        "run_id": run_id,
        "data_container": settings.blob.training_container,
        "data_prefix": input_prefix,
        "artifact_container": settings.blob.training_container,
        "artifact_key": artifact_key,
    }))
    monkeypatch.setattr(sys, "argv", [
        "train_yolo.py", str(request_file), str(result_file), str(log_file)
    ])

    with pytest.raises(SystemExit) as exc:
        main()

    records = [json.loads(line) for line in log_file.read_text().splitlines()]
    assert exc.value.code == 1
    assert any(
        record["message"].startswith("Training aborted: No training data found at")
        for record in records
    )
    assert json.loads(result_file.read_text())["status"] == "failed"


@pytest.mark.parametrize(
    ("cpu_count", "shared_memory_bytes", "expected"),
    [
        (16, 64 * 1024 ** 2, 0),
        (16, 2 * 1024 ** 3, 2),
        (3, 8 * 1024 ** 3, 2),
        (16, 8 * 1024 ** 3, 4),
    ],
)
def test_dataloader_workers_respect_cpu_and_shared_memory(
    cpu_count, shared_memory_bytes, expected
):
    assert _select_dataloader_workers(cpu_count, shared_memory_bytes) == expected


def test_data_yaml_is_pointed_at_the_workers_own_copy(tmp_path):
    """The API writes its own absolute path; the worker must override it."""
    import yaml

    from training_worker.train_yolo import _localize_data_yaml

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    data_yaml = data_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"path": "C:\\Users\\someone\\training\\data", "train": "images/train",
                        "val": "images/val", "nc": 1, "names": {0: "square"}}),
        encoding="utf-8",
    )
    _localize_data_yaml(data_yaml, data_dir)
    loaded = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert loaded["path"] == str(data_dir.resolve())
    assert loaded["names"] == {0: "square"} and loaded["train"] == "images/train"


def _write_clip(path: Path, frames: int = 4) -> None:
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), 40 * i, dtype=np.uint8))
    writer.release()


def _labelled_dataset(tmp_path: Path, frames=(0, 2)) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    (data_dir / "labels").mkdir(parents=True)
    for frame in frames:
        (data_dir / "labels" / f"{frame:06d}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    data_yaml = data_dir / "data.yaml"
    data_yaml.write_text("path: .\nnames:\n  0: thing\n")
    return data_dir, data_yaml


def test_rebuild_images_cuts_the_labelled_frames_out_of_the_source_video(tmp_path, worker_env):
    from training_worker import train_yolo as tw

    blob = worker_env.blob_client
    blob.ensure_containers(["source-videos"])
    clip = tmp_path / "clip.mp4"
    _write_clip(clip)
    blob.upload_bytes(clip.read_bytes(), "source-videos", "1001/clip.mp4")
    etag = blob.get_properties("source-videos", "1001/clip.mp4")["etag"]
    data_dir, data_yaml = _labelled_dataset(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    tw._rebuild_images(
        {"container": "source-videos", "key": "1001/clip.mp4", "etag": etag},
        data_dir, data_yaml, scratch, blob, tmp_path / "log.jsonl", "train-x",
    )
    images = sorted(p.relative_to(data_dir).as_posix() for p in (data_dir / "images").rglob("*.jpg"))
    assert len(images) == 2 and all(i.startswith(("images/train/", "images/val/")) for i in images)
    assert "train: images/train" in data_yaml.read_text()
    assert not (scratch / "source-video").exists()  # the downloaded video is not kept


def test_rebuild_images_refuses_a_video_that_changed_after_it_was_checked(tmp_path, worker_env):
    from training_worker import train_yolo as tw

    blob = worker_env.blob_client
    blob.ensure_containers(["source-videos"])
    clip = tmp_path / "clip.mp4"
    _write_clip(clip)
    blob.upload_bytes(clip.read_bytes(), "source-videos", "1001/clip.mp4")
    data_dir, data_yaml = _labelled_dataset(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pytest.raises(RuntimeError, match="video.modified"):
        tw._rebuild_images(
            {"container": "source-videos", "key": "1001/clip.mp4", "etag": "not-the-current-version"},
            data_dir, data_yaml, scratch, blob, tmp_path / "log.jsonl", "train-x",
        )
    assert not (data_dir / "images").exists()


def _worker_request(worker_env, run_id, **extra):
    from cvf_core.blob import keys

    settings = worker_env.settings
    return {
        "run_id": run_id,
        "data_container": settings.blob.training_container,
        "data_prefix": keys.training_key(run_id, "input/"),
        "artifact_container": settings.blob.training_container,
        "artifact_key": keys.training_key(run_id, "models/best.pt"),
        "modelId": "yolo26n", "task": "detect", "epochs": 3, "batchSize": 4, "imgsz": 640,
        **extra,
    }


def test_an_epoch_record_carries_the_neutral_metrics(tmp_path, monkeypatch, worker_env):
    _, result, records, _ = _run_worker(tmp_path, monkeypatch, worker_env, _worker_request(worker_env, "train-epoch-metrics"))

    assert result["status"] == "completed"
    (point,) = [r["epochMetrics"] for r in records if "epochMetrics" in r]
    assert point == {
        "epoch": 1, "trainBoxLoss": 0.123, "trainClsLoss": 0.456, "valBoxLoss": 0.2, "valClsLoss": 0.3,
        "precision": 0.8, "recall": 0.7, "map50": 0.75, "map5095": 0.5, "boxLoss": 0.123,
    }
    # the human sentence stays
    assert any("Epoch 1/2 completed in" in r["message"] and "train box_loss 0.1230" in r["message"] for r in records)


def test_a_segmentation_run_shows_the_mask_metrics_in_the_log_lines(tmp_path, monkeypatch, worker_env):
    """The epoch and completion lines carry the mask entries; the result's metrics carry no mask key."""
    _, result, records, exit_code = _run_worker(
        tmp_path, monkeypatch, worker_env,
        _worker_request(worker_env, "train-seg-mask-metrics", modelId="yolo26n-seg", family="ultralytics.segment", task="segment"),
        extra_metrics={"metrics/mAP50-95(M)": 0.55, "metrics/mAP50(M)": 0.8},
    )

    assert result["status"] == "completed" and exit_code is None
    messages = [record["message"] for record in records]
    (epoch_line,) = [item for item in messages if "Epoch 1/2 completed in" in item]
    # The mask entries sit directly after the box mAP50-95 entry, before the val losses.
    assert "mAP50-95 0.5000, mask mAP50-95 0.5500, mask mAP50 0.8000, val box loss 0.2000" in epoch_line
    (completion,) = [item for item in messages if item.startswith("Training completed.")]
    assert "val_mAP50_95=0.5000, mask mAP50-95 0.5500, mask mAP50 0.8000)" in completion
    # The result and the heartbeat contract are unchanged: no mask key in the result's metrics.
    assert result["metrics"] == {"val_precision": 0.8, "val_recall": 0.7, "val_mAP50": 0.75, "val_mAP50_95": 0.5}


def test_a_detection_run_never_shows_mask_entries_even_when_the_metrics_hold_them(tmp_path, monkeypatch, worker_env):
    """The mask entries are for the segment task only: a detect run's lines stay as they are."""
    _, result, records, _ = _run_worker(
        tmp_path, monkeypatch, worker_env,
        _worker_request(worker_env, "train-detect-mask-keys-held"),
        extra_metrics={"metrics/mAP50-95(M)": 0.55, "metrics/mAP50(M)": 0.8},
    )

    assert result["status"] == "completed"
    assert result["metrics"] == {"val_precision": 0.8, "val_recall": 0.7, "val_mAP50": 0.75, "val_mAP50_95": 0.5}
    messages = [record["message"] for record in records]
    assert not any("mask mAP50" in item for item in messages)


def test_results_are_written_beside_the_weights(tmp_path, monkeypatch, worker_env):
    out_dir = tmp_path / "handed-over"
    matrix = _Matrix([[3.0, 1.0, 0.0], [0.0, 4.0, 2.0], [1.0, 0.0, 0.0]])
    request = _worker_request(worker_env, "train-results-out", local_model_dir=str(out_dir))
    _, result, records, _ = _run_worker(tmp_path, monkeypatch, worker_env, request, matrix=matrix, epochs_run=3)

    assert result["status"] == "completed"
    manifest = json.loads((out_dir / "results.json").read_text())
    assert manifest == {"documents": [
        {"type": "metrics-series", "file": "metrics-series.json"},
        {"type": "confusion-matrix", "file": "confusion-matrix.json"},
    ]}
    series = json.loads((out_dir / "metrics-series.json").read_text())
    # the extra report of the final validation is not a fourth epoch
    assert [p["epoch"] for p in series["epochs"]] == [1, 2, 3]
    assert series["bestEpoch"] == 3 and series["final"]["map5095"] == 0.4
    assert "boxLoss" not in series["epochs"][0]
    cm = json.loads((out_dir / "confusion-matrix.json").read_text())
    assert cm["classes"] == ["car", "bus", "background"]
    assert cm["matrix"] == [[3, 0, 1], [1, 4, 0], [0, 2, 0]]


def test_a_run_without_a_confusion_matrix_writes_only_the_series(tmp_path, monkeypatch, worker_env):
    out_dir = tmp_path / "handed-over"
    request = _worker_request(worker_env, "train-no-matrix", local_model_dir=str(out_dir))
    _, result, records, _ = _run_worker(tmp_path, monkeypatch, worker_env, request, matrix=None, epochs_run=2)

    assert result["status"] == "completed"
    assert json.loads((out_dir / "results.json").read_text()) == {
        "documents": [{"type": "metrics-series", "file": "metrics-series.json"}]
    }
    assert not (out_dir / "confusion-matrix.json").exists()
    assert any("No confusion matrix" in r["message"] for r in records)


def test_the_sample_predictions_are_drawn_after_the_weights_and_the_result_are_written(tmp_path, monkeypatch, worker_env):
    from training_worker.adapters.ultralytics import UltralyticsDetectAdapter

    out_dir = tmp_path / "handed-over"
    seen = {}

    def draw(self, trainer, class_names, weights, folder):
        seen["result"] = json.loads((tmp_path / "result.json").read_text())["status"]
        seen["manifest"] = json.loads((folder / "results.json").read_text())["documents"]
        seen["weights"] = (weights, weights.is_file())
        return [{"type": "sample-predictions", "version": 1, "items": [{"index": 1, "file": "1.jpg"}]}]

    monkeypatch.setattr(UltralyticsDetectAdapter, "sample_predictions", draw)
    request = _worker_request(worker_env, "train-samples", local_model_dir=str(out_dir))
    _, result, records, _ = _run_worker(tmp_path, monkeypatch, worker_env, request)

    assert result["status"] == "completed"
    assert seen == {
        "result": "completed",
        "manifest": [{"type": "metrics-series", "file": "metrics-series.json"}],
        "weights": (out_dir / "best.pt", True),
    }
    listed = json.loads((out_dir / "results.json").read_text())["documents"]
    assert [d["type"] for d in listed] == ["metrics-series", "sample-predictions"]
    assert not any("No sample predictions" in r["message"] for r in records)


@pytest.mark.parametrize("error", [RuntimeError("secret /scratch/path"), SystemExit(3)], ids=["error", "exit"])
def test_a_failing_prediction_step_leaves_the_run_complete(tmp_path, monkeypatch, worker_env, capsys, error):
    from training_worker.adapters.ultralytics import UltralyticsDetectAdapter

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(UltralyticsDetectAdapter, "sample_predictions", fail)
    out_dir = tmp_path / "handed-over"
    request = _worker_request(worker_env, "train-samples-fail", local_model_dir=str(out_dir))
    _, result, records, exit_code = _run_worker(tmp_path, monkeypatch, worker_env, request)

    assert result["status"] == "completed" and exit_code is None
    assert (out_dir / "best.pt").is_file()
    listed = json.loads((out_dir / "results.json").read_text())["documents"]
    assert [d["type"] for d in listed] == ["metrics-series"]
    # the user sees the kind of failure; the detail goes to the console only
    (line,) = [r["message"] for r in records if "No sample predictions" in r["message"]]
    assert type(error).__name__ in line and "secret" not in line
    assert str(error) in capsys.readouterr().out


def test_a_console_that_cannot_print_the_left_out_message_leaves_the_run_complete(
    tmp_path, monkeypatch, worker_env
):
    """A cp1252 stdout raises UnicodeEncodeError on the left-out message; the run still completes and the log record is written."""
    import builtins

    from training_worker.adapters.ultralytics import UltralyticsDetectAdapter

    def fail(*args, **kwargs):
        raise RuntimeError("自転車")

    monkeypatch.setattr(UltralyticsDetectAdapter, "sample_predictions", fail)

    real_print = builtins.print

    def cp1252_print(*args, **kwargs):
        # A cp1252 console cannot encode text outside cp1252; printing it raises, other prints still work.
        for arg in args:
            str(arg).encode("cp1252")
        real_print(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", cp1252_print)

    out_dir = tmp_path / "handed-over"
    request = _worker_request(worker_env, "train-samples-print-fail", local_model_dir=str(out_dir))
    _, result, records, exit_code = _run_worker(tmp_path, monkeypatch, worker_env, request)

    assert result["status"] == "completed" and exit_code is None
    (line,) = [r["message"] for r in records if "No sample predictions" in r["message"]]
    assert "RuntimeError" in line


def test_a_full_disk_after_the_result_is_written_leaves_the_run_complete(tmp_path, monkeypatch, worker_env):
    """A full disk makes every later log call raise OSError; the completed result is never replaced."""
    import training_worker.train_yolo as train_yolo
    from training_worker.adapters.ultralytics import UltralyticsDetectAdapter

    def fail(*args, **kwargs):
        raise RuntimeError("prediction step failed")

    monkeypatch.setattr(UltralyticsDetectAdapter, "sample_predictions", fail)

    real_log = train_yolo._log
    result_file = tmp_path / "result.json"

    def full_disk_log(*args, **kwargs):
        real_log(*args, **kwargs)
        if result_file.exists() and json.loads(result_file.read_text()).get("status") == "completed":
            raise OSError("No space left on device")

    monkeypatch.setattr(train_yolo, "_log", full_disk_log)

    out_dir = tmp_path / "handed-over"
    request = _worker_request(worker_env, "train-full-disk", local_model_dir=str(out_dir))
    _, result, records, exit_code = _run_worker(tmp_path, monkeypatch, worker_env, request)

    assert result["status"] == "completed" and exit_code is None


def _assert_refused_before_yolo(recorded, result, records, exit_code):
    assert result["status"] == "failed" and exit_code == 1
    assert result["error"] == MODEL_NOT_AVAILABLE
    assert "weights" not in recorded  # YOLO was never constructed
    assert any(r["level"] == "error" and MODEL_NOT_AVAILABLE in r["message"] for r in records)
    assert not any("base model" in r["message"] for r in records)


@pytest.mark.parametrize(
    "model_id",
    ["../x", "/abs/x", "C:\\x", "https://h/x", "nope", "yolo26n.pt", "../yolo26n", "", None, ["yolo26n"]],
)
def test_a_model_the_catalogue_does_not_name_never_reaches_yolo(tmp_path, monkeypatch, worker_env, model_id):
    _assert_refused_before_yolo(*_run_worker(
        tmp_path, monkeypatch, worker_env, _worker_request(worker_env, "train-unknown-model", modelId=model_id)
    ))


@pytest.mark.parametrize(
    "extra",
    [
        {"modelId": "yolo26n-seg", "family": "ultralytics.detect"},
        {"modelId": "yolo26n-seg"},
        {"modelId": "yolo26n", "family": "ultralytics.segment", "task": "segment"},
        {"modelId": "rfdetr-nano"},
        {"modelId": "yolo26n-seg", "family": "ultralytics.segment", "task": "detect"},
        {"modelId": "yolo26n", "task": "obb"},
    ],
    ids=["segment-model-as-detect", "segment-model-no-family", "detect-model-as-segment", "other-framework",
         "task-not-the-familys", "detect-model-as-obb"],
)
def test_a_model_of_another_family_or_task_never_reaches_yolo(tmp_path, monkeypatch, worker_env, extra):
    _assert_refused_before_yolo(*_run_worker(
        tmp_path, monkeypatch, worker_env, _worker_request(worker_env, "train-wrong-family", **extra)
    ))


@pytest.mark.parametrize("model_folder", [False, True], ids=["image", "model-folder"])
def test_a_segment_run_loads_the_catalogue_file(tmp_path, monkeypatch, worker_env, model_folder):
    monkeypatch.delenv("OCCIPLAB_MODEL_DIR", raising=False)
    monkeypatch.delenv("YOLO_CONFIG_DIR", raising=False)
    folder = tmp_path / "models-on-this-machine"
    if model_folder:
        monkeypatch.setenv("OCCIPLAB_MODEL_DIR", str(folder))
        monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "config"))
    recorded, result, _, _ = _run_worker(tmp_path, monkeypatch, worker_env, _worker_request(
        worker_env, "train-segment-name", modelId="yolo26n-seg", family="ultralytics.segment", task="segment"
    ))

    assert result["status"] == "completed"
    expected = str(folder / "weights" / "yolo26n-seg.pt") if model_folder else "yolo26n-seg.pt"
    assert (recorded["weights"], recorded["task"]) == (expected, "segment")


def test_a_request_without_a_model_id_keeps_the_default(tmp_path, monkeypatch, worker_env):
    monkeypatch.delenv("OCCIPLAB_MODEL_DIR", raising=False)
    request = _worker_request(worker_env, "train-default-model")
    del request["modelId"]
    recorded, result, _, _ = _run_worker(tmp_path, monkeypatch, worker_env, request)

    assert result["status"] == "completed"
    assert recorded["weights"] == "yolov8n.pt"


def test_a_catalogue_id_ending_in_obb_loads_exactly_that_file(tmp_path, monkeypatch, worker_env):
    """No suffix is added: the pinned core has no oriented-box family yet, so the catalogue and contract are fixtures."""
    contract = load_training_contract()
    detect = contract.family("ultralytics.detect")
    with_obb = replace(contract, families=(*contract.families, replace(detect, id="ultralytics.obb", task="obb")))
    catalog = load_catalog()
    model = replace(catalog.training_models[0], id="yolo26n-obb", family="ultralytics.obb")
    with_model = replace(catalog, training_models=(*catalog.training_models, model))

    class ObbAdapter(UltralyticsDetectAdapter):
        family = "ultralytics.obb"

    monkeypatch.setitem(ADAPTERS, "ultralytics.obb", ObbAdapter)
    monkeypatch.setattr("cvf_core.domain.training_contract.load_training_contract", lambda: with_obb)
    monkeypatch.setattr("cvf_core.domain.catalog.load_catalog", lambda: with_model)
    monkeypatch.delenv("OCCIPLAB_MODEL_DIR", raising=False)
    recorded, result, _, _ = _run_worker(tmp_path, monkeypatch, worker_env, _worker_request(
        worker_env, "train-obb-name", modelId="yolo26n-obb", family="ultralytics.obb", task="obb"
    ))

    assert result["status"] == "completed"
    assert (recorded["weights"], recorded["task"]) == ("yolo26n-obb.pt", "obb")

