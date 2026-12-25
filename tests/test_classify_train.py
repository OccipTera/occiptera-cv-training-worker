"""The classification path of the runner script ``training_worker/train_yolo.py`` (#461).

No Ultralytics and no network: the dataset summary is counted over a temp folder, the relabelling runs against a
fake ``torch``, and the end-to-end test runs ``main()`` over a fake Ultralytics the way ``tests/test_training_worker.py``
does for detection.
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from training_worker.adapters.ultralytics_classify import relabel_best_weights
from training_worker.train_yolo import _classify_dataset_summary, main

CLASS_NAMES = ["cat", "dog", "bird"]


class _Matrix:
    """A numpy-like matrix: ``.T`` and ``.tolist()``."""

    def __init__(self, rows):
        self.rows = rows

    @property
    def T(self):  # noqa: N802 - numpy's name
        return _Matrix([list(column) for column in zip(*self.rows)])

    def tolist(self):
        return self.rows


def _picture(path: Path, colour: tuple[int, int, int]) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), colour).save(path, "JPEG")


def _classify_view(root: Path) -> Path:
    """The layout the handler leaves behind: ``train/NNN`` and ``val/NNN`` folders of pictures, no ``data.yaml``."""
    for class_id in range(3):
        for number in range(2):
            _picture(root / "train" / f"{class_id:03d}" / f"{number:04d}.jpg", (class_id * 60 + 10, 5, 5))
    for class_id in range(2):
        for number in range(2):
            _picture(root / "val" / f"{class_id:03d}" / f"{number:04d}.jpg", (class_id * 60 + 10, 200, 5))
    (root / "val" / "002").mkdir(parents=True, exist_ok=True)
    return root


# --- B.1 the dataset summary --------------------------------------------------------------------------------


def test_the_classification_summary_counts_the_pictures_and_the_class_folders(tmp_path):
    data_dir = _classify_view(tmp_path / "data")
    split_images, class_count = _classify_dataset_summary(data_dir)
    assert split_images == {"train": 6, "val": 4}
    assert class_count == 3


def test_a_missing_dataset_folder_counts_nothing(tmp_path):
    split_images, class_count = _classify_dataset_summary(tmp_path / "nowhere")
    assert split_images == {"train": 0, "val": 0}
    assert class_count == 0


def test_a_file_beside_the_split_folders_is_not_a_class(tmp_path):
    data_dir = _classify_view(tmp_path / "data")
    (data_dir / "train" / "notes.txt").write_text("0 cat\n", encoding="utf-8")
    _, class_count = _classify_dataset_summary(data_dir)
    assert class_count == 3


# --- B.2 the relabelling of the handed-over weights ----------------------------------------------------------------


class _FakeTorch:
    """Stands in for ``torch``: ``load`` hands back a checkpoint the test builds, ``save`` writes bytes."""

    def __init__(self, checkpoint, save_error=None):
        self.checkpoint = checkpoint
        self.save_error = save_error
        self.loaded: list[dict] = []
        self.saved: list[object] = []

    def load(self, path, map_location=None, weights_only=True):
        self.loaded.append({"path": Path(path), "map_location": map_location, "weights_only": weights_only})
        return self.checkpoint

    def save(self, obj, path):
        self.saved.append(obj)
        if self.save_error is not None:
            raise self.save_error
        Path(path).write_bytes(b"relabelled")


def _checkpoint(names):
    return {"model": SimpleNamespace(names=dict(names))}


def _relabel(tmp_path, monkeypatch, fake, best=None, model_dir=None, class_names=None):
    """Run ``relabel_best_weights`` over the fake torch; return the path it was asked about."""
    monkeypatch.setitem(sys.modules, "torch", fake)
    model_dir = tmp_path / "models" if model_dir is None else model_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    best = model_dir / "best.pt" if best is None else best
    best.parent.mkdir(parents=True, exist_ok=True)
    best.write_bytes(b"original")
    relabel_best_weights(best, model_dir, CLASS_NAMES if class_names is None else class_names)
    return best


def test_the_handed_over_weights_carry_the_runs_own_class_names(tmp_path, monkeypatch):
    fake = _FakeTorch(_checkpoint({0: "cat", 1: "dog", 2: "bird"}))
    best = _relabel(tmp_path, monkeypatch, fake)
    assert best.read_bytes() == b"relabelled"
    (checkpoint,) = fake.saved
    assert checkpoint["model"].names == {0: "cat", 1: "dog", 2: "bird"}
    assert fake.loaded[0]["map_location"] == "cpu" and fake.loaded[0]["weights_only"] is False
    assert not list(tmp_path.glob("*.relabel.tmp"))


def test_a_class_name_is_cleaned_before_it_is_written(tmp_path, monkeypatch):
    fake = _FakeTorch(_checkpoint({0: "cat", 1: "dog", 2: "bird"}))
    _relabel(tmp_path, monkeypatch, fake, class_names=["  cat  ", "dog\x00", "bird"])
    (checkpoint,) = fake.saved
    assert checkpoint["model"].names == {0: "cat", 1: "dog", 2: "bird"}


def test_weights_outside_the_model_folder_are_never_loaded(tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    best = elsewhere / "best.pt"
    best.write_bytes(b"weights")
    fake = _FakeTorch(_checkpoint({0: "cat", 1: "dog", 2: "bird"}))
    monkeypatch.setitem(sys.modules, "torch", fake)
    with pytest.raises(ValueError, match="outside the model folder"):
        relabel_best_weights(best, tmp_path / "models", CLASS_NAMES)
    assert fake.loaded == []


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="the platform cannot make a symbolic link")
def test_a_symbolic_link_is_refused(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    real = tmp_path / "real.pt"
    real.write_bytes(b"weights")
    link = model_dir / "best.pt"
    try:
        os.symlink(real, link)
    except (OSError, NotImplementedError) as exc:  # a Windows account without the right
        pytest.skip(f"the platform refused the symbolic link: {exc}")
    fake = _FakeTorch(_checkpoint({0: "cat", 1: "dog", 2: "bird"}))
    monkeypatch.setitem(sys.modules, "torch", fake)
    with pytest.raises(ValueError, match="symbolic link"):
        relabel_best_weights(link, model_dir, CLASS_NAMES)
    assert fake.loaded == []


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda path: (path.write_bytes(b""), path)[1], "is empty"),
        (lambda path: (path.mkdir(), path)[1], "is not a regular file"),
    ],
    ids=["empty-file", "a-directory"],
)
def test_a_file_that_is_not_a_real_checkpoint_is_refused(tmp_path, monkeypatch, make, match):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    best = make(model_dir / "best.pt")
    fake = _FakeTorch(_checkpoint({0: "cat", 1: "dog", 2: "bird"}))
    monkeypatch.setitem(sys.modules, "torch", fake)
    with pytest.raises(ValueError, match=match):
        relabel_best_weights(best, model_dir, CLASS_NAMES)
    assert fake.loaded == []


def test_a_name_count_that_does_not_match_the_model_leaves_the_weights_alone(tmp_path, monkeypatch):
    fake = _FakeTorch(_checkpoint({0: "cat", 1: "dog"}))
    best = tmp_path / "models" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"original")
    monkeypatch.setitem(sys.modules, "torch", fake)
    with pytest.raises(ValueError, match="does not match the model"):
        relabel_best_weights(best, tmp_path / "models", CLASS_NAMES)
    assert best.read_bytes() == b"original"
    assert fake.saved == []
    assert not list((tmp_path / "models").glob("*.relabel.tmp"))


def test_a_failed_save_leaves_the_original_weights_and_no_temporary_file(tmp_path, monkeypatch):
    fake = _FakeTorch(_checkpoint({0: "cat", 1: "dog", 2: "bird"}), save_error=OSError("the disk is full"))
    best = tmp_path / "models" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"original")
    monkeypatch.setitem(sys.modules, "torch", fake)
    with pytest.raises(OSError, match="the disk is full"):
        relabel_best_weights(best, tmp_path / "models", CLASS_NAMES)
    assert best.read_bytes() == b"original"
    assert not list((tmp_path / "models").glob("*.relabel.tmp"))


# --- B.3 the runner end to end ---------------------------------------------------------------------------------------


def _run_worker(tmp_path, monkeypatch, worker_env, request, matrix=None):
    """Run the worker's ``main()`` over a fake torch and Ultralytics; return what training received and the run's output.

    The fake trainer holds what a classification trainer holds: one train loss, the validation loss and the two
    accuracy metrics, and ``data`` with the class count and the validation folder.
    """
    monkeypatch.setattr("cvf_core.blob.build_blob_client", lambda _: worker_env.blob_client)
    data_dir = _classify_view(tmp_path / "dataset")
    recorded: dict = {}
    relabelled: list[tuple] = []

    class FakeModel:
        def __init__(self, weights, task):
            # The sample-prediction step builds a second model; the run's own base model is the first one.
            recorded.setdefault("weights", weights)
            recorded.setdefault("task", task)
            self.callbacks = {}

        def add_callback(self, name, callback):
            self.callbacks[name] = callback

        def predict(self, source=None, **kwargs):
            colour = source.getpixel((0, 0))
            class_id = colour[0] // 60
            return [SimpleNamespace(probs=SimpleNamespace(top5=[class_id], top5conf=[0.9]))]

        def train(self, **kwargs):
            recorded["train_options"] = kwargs
            save_dir = Path(kwargs["project"]) / kwargs["name"]
            weights_dir = save_dir / "weights"
            weights_dir.mkdir(parents=True)
            (weights_dir / "best.pt").write_bytes(b"weights")
            trainer = SimpleNamespace(
                epoch=0,
                epochs=kwargs["epochs"],
                nb=2,
                batch_i=0,
                tloss={"loss": 0.4},
                lr={"lr/pg0": 0.001},
                metrics={
                    "val/loss": 0.5,
                    "metrics/accuracy_top1": 0.9,
                    "metrics/accuracy_top5": 1.0,
                },
                data={"nc": 3, "val": str(data_dir / "val")},
                args=SimpleNamespace(imgsz=32, task="classify"),
                device="cpu",
                save_dir=save_dir,
            )
            self.callbacks["on_train_start"](trainer)
            self.callbacks["on_train_epoch_start"](trainer)
            self.callbacks["on_train_batch_end"](trainer)
            self.callbacks["on_val_start"](trainer)
            self.callbacks["on_val_end"](trainer)
            trainer.validator = SimpleNamespace(
                confusion_matrix=None if matrix is None else SimpleNamespace(matrix=matrix)
            )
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
        "training_worker.train_yolo.shutil.disk_usage", lambda _: SimpleNamespace(total=8 * 1024 ** 3)
    )
    monkeypatch.setattr(
        "training_worker.train_yolo.relabel_best_weights",
        lambda best, model_dir, class_names: relabelled.append((Path(best), Path(model_dir), list(class_names))),
    )

    request_file = tmp_path / "request.json"
    result_file = tmp_path / "result.json"
    log_file = tmp_path / "worker.jsonl"
    request_file.write_text(json.dumps(request), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train_yolo.py", str(request_file), str(result_file), str(log_file)])

    exit_code = None
    try:
        main()
    except SystemExit as exc:
        exit_code = exc.code
    result = json.loads(result_file.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    return recorded, relabelled, result, records, exit_code


def _classify_request(worker_env, run_id, **extra):
    from cvf_core.blob import keys

    settings = worker_env.settings
    return {
        "run_id": run_id,
        "data_container": settings.blob.training_container,
        "data_prefix": keys.training_key(run_id, "input/"),
        "artifact_container": settings.blob.training_container,
        "artifact_key": keys.training_key(run_id, "models/best.pt"),
        "modelId": "yolo26n-cls",
        "family": "ultralytics.classify",
        "task": "classify",
        "images": "ready",
        "class_names": CLASS_NAMES,
        "parameters": {"epochs": 1, "batchSize": 4, "imageSize": 32, "learningRate": "auto",
                       "augmentation": "standard"},
        **extra,
    }


def test_a_classification_run_trains_on_the_folder_and_hands_over_the_runs_class_names(
    tmp_path, monkeypatch, worker_env
):
    out_dir = tmp_path / "handed-over"
    matrix = _Matrix([[5.0, 1.0, 0.0], [2.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
    request = _classify_request(
        worker_env, "train-classify-e2e", local_data_dir=str(tmp_path / "dataset"), local_model_dir=str(out_dir)
    )
    recorded, relabelled, result, records, exit_code = _run_worker(
        tmp_path, monkeypatch, worker_env, request, matrix=matrix
    )

    assert result["status"] == "completed" and exit_code is None
    assert (recorded["weights"], recorded["task"]) == ("yolo26n-cls.pt", "classify")

    options = recorded["train_options"]
    # Ultralytics classification training takes the dataset folder itself, not a yaml file.
    assert Path(options["data"]) == tmp_path / "dataset"
    assert not options["data"].endswith(".yaml")
    assert not {"mosaic", "mixup", "degrees", "translate"} & set(options)
    assert options["imgsz"] == 32 and options["batch"] == 4 and options["epochs"] == 1

    # The handed-over weights are relabelled with the run's own class names, inside the model folder.
    assert len(relabelled) == 1
    best, model_dir, names = relabelled[0]
    assert names == CLASS_NAMES
    assert model_dir == tmp_path / "uploads" / "training" / "train-classify-e2e" / "models"
    assert model_dir in best.parents
    assert (out_dir / "best.pt").is_file()

    manifest = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert [entry["type"] for entry in manifest["documents"]] == [
        "metrics-series", "confusion-matrix", "sample-predictions", "sample-classes",
    ]
    # A classification run's log never mentions a data.yaml, and no detection metric appears in it.
    assert not any("data.yaml" in record["message"] for record in records)
    assert not any("mAP" in record["message"] for record in records)


def test_a_classification_run_without_the_prepared_pictures_fails(tmp_path, monkeypatch, worker_env):
    request = _classify_request(worker_env, "train-classify-no-images", local_data_dir=str(tmp_path / "dataset"))
    del request["images"]
    _, _, result, records, exit_code = _run_worker(tmp_path, monkeypatch, worker_env, request)
    assert result["status"] == "failed" and exit_code == 1
    assert "prepared pictures" in result["error"]
    assert any(record["level"] == "error" for record in records)


def test_a_classification_run_without_class_names_fails(tmp_path, monkeypatch, worker_env):
    request = _classify_request(worker_env, "train-classify-no-names", local_data_dir=str(tmp_path / "dataset"))
    del request["class_names"]
    _, _, result, records, exit_code = _run_worker(tmp_path, monkeypatch, worker_env, request)
    assert result["status"] == "failed" and exit_code == 1
    assert "class names" in result["error"]