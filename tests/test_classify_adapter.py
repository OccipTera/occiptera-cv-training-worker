"""Unit tests for the Ultralytics classification adapter (family ``ultralytics.classify``, #461).

No Ultralytics and no network: the adapter maps plain dictionaries and files on a temp folder. The fake
trainer holds what a real classification trainer holds (one train loss, the accuracy metrics, ``data["nc"]``),
and the fake ``ultralytics`` module answers ``predict`` with the probabilities a test chooses per picture.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import training_worker.adapters as adapter_registry
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import MAX_CLASS_NAME, parse_result_document
from training_worker.adapters import adapter_for
from training_worker.adapters.base import ExportUnsupported
from training_worker.adapters.ultralytics import UltralyticsDetectAdapter
from training_worker.adapters.ultralytics_classify import (
    _CLASSIFY_AUGMENTATION,
    UltralyticsClassifyAdapter,
)

CLASS_NAMES = ["cat", "dog", "bird"]


def _trainer(data=None, metrics=None, tloss=None):
    """A fake classification trainer: the numbers the adapter reads back, nothing else."""
    return SimpleNamespace(
        tloss={"loss": 0.4} if tloss is None else tloss,
        metrics={"val/loss": 0.5, "metrics/accuracy_top1": 0.9, "metrics/accuracy_top5": 1.0}
        if metrics is None
        else metrics,
        data={} if data is None else data,
    )


class _Matrix:
    """Stands in for the numpy matrix Ultralytics keeps: ``.T`` and ``.tolist()``."""

    def __init__(self, rows):
        self.rows = rows

    @property
    def T(self):  # noqa: N802 - numpy's name
        return _Matrix([list(column) for column in zip(*self.rows)])

    def tolist(self):
        return self.rows


def _validator_trainer(matrix):
    return SimpleNamespace(validator=SimpleNamespace(confusion_matrix=SimpleNamespace(matrix=matrix)))


# --- A.1 the epoch metrics ---------------------------------------------------------------


@pytest.mark.parametrize("class_count", [3, 5])
def test_top5_accuracy_is_dropped_while_it_is_always_one(class_count):
    """Ultralytics reports a top-5 accuracy of 100% for five classes or fewer, so it is not a metric of the run."""
    values = UltralyticsClassifyAdapter().epoch_metrics(_trainer(data={"nc": class_count}))
    assert values == {"trainLoss": 0.4, "valLoss": 0.5, "top1Accuracy": 0.9}


def test_top5_accuracy_is_kept_from_six_classes():
    values = UltralyticsClassifyAdapter().epoch_metrics(_trainer(data={"nc": 6}))
    assert values == {
        "trainLoss": 0.4, "valLoss": 0.5, "top1Accuracy": 0.9, "top5Accuracy": 1.0,
    }


def test_the_class_count_can_come_from_the_names_when_there_is_no_nc():
    """A trainer that names its classes but reports no ``nc`` still decides on the top-5 accuracy."""
    adapter = UltralyticsClassifyAdapter()
    six = {index: f"class-{index}" for index in range(6)}
    assert "top5Accuracy" in adapter.epoch_metrics(_trainer(data={"names": six}))
    assert "top5Accuracy" not in adapter.epoch_metrics(_trainer(data={"names": {0: "a", 1: "b", 2: "c"}}))


def test_the_top5_accuracy_is_kept_when_the_class_count_is_unknown():
    """Nothing to decide on: the trainer's own number is passed through rather than dropped."""
    values = UltralyticsClassifyAdapter().epoch_metrics(_trainer(data={}))
    assert values == {"trainLoss": 0.4, "valLoss": 0.5, "top1Accuracy": 0.9, "top5Accuracy": 1.0}


def test_every_epoch_metric_id_is_a_contract_metric_of_the_family():
    contract = load_training_contract()
    allowed = {metric.id for metric in contract.metrics_for("ultralytics.classify")}
    for data in ({"nc": 3}, {"nc": 6}, {"names": {0: "a", 1: "b", 2: "c", 3: "d", 4: "e", 5: "f"}}, {}):
        assert set(UltralyticsClassifyAdapter().epoch_metrics(_trainer(data=data))) <= allowed


def test_the_detection_aliases_of_a_classification_run_are_not_mapped():
    """A classification trainer reports no box loss and no mAP; the detection table must not invent them."""
    metrics = {
        "val/loss": 0.5, "metrics/accuracy_top1": 0.9,
        "val/box_loss": 0.2, "metrics/mAP50(B)": 0.8,
    }
    values = UltralyticsClassifyAdapter().epoch_metrics(_trainer(data={"nc": 3}, metrics=metrics))
    assert set(values) == {"trainLoss", "valLoss", "top1Accuracy"}


# --- A.2 the framework arguments ----------------------------------------------------------

# The four augmentation levels as the classification hyperparameters, written out here so a change in the
# module's table shows up as a failure rather than being copied into the test.
EXPECTED_AUGMENTATION = {
    "off": {"fliplr": 0, "hsv_h": 0, "hsv_s": 0, "hsv_v": 0, "erasing": 0, "auto_augment": None, "scale": 0},
    "light": {"fliplr": 0.5, "hsv_h": 0.01, "hsv_s": 0.3, "hsv_v": 0.2, "erasing": 0, "auto_augment": None, "scale": 0.3},
    "standard": {"fliplr": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "erasing": 0.2, "auto_augment": "randaugment", "scale": 0.5},
    "strong": {"fliplr": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "erasing": 0.4, "auto_augment": "randaugment", "scale": 0.65},
}


@pytest.mark.parametrize("level", ["off", "light", "standard", "strong"])
def test_every_augmentation_level_maps_to_its_classification_hyperparameters(level):
    args = UltralyticsClassifyAdapter().framework_args({"augmentation": level})
    assert {key: value for key, value in args.items() if key not in ("optimizer",)} == EXPECTED_AUGMENTATION[level]


@pytest.mark.parametrize("level", ["off", "light", "standard", "strong"])
def test_no_detection_only_augmentation_key_reaches_a_classification_run(level):
    """mosaic, mixup, degrees and translate are detection arguments; a classification trainer ignores them."""
    args = UltralyticsClassifyAdapter().framework_args({"augmentation": level})
    assert not {"mosaic", "mixup", "degrees", "translate"} & set(args)


def test_the_module_table_and_the_test_agree_on_every_level():
    assert {level: dict(table) for level, table in _CLASSIFY_AUGMENTATION.items()} == EXPECTED_AUGMENTATION


def test_an_unknown_augmentation_level_falls_back_to_the_standard_one():
    args = UltralyticsClassifyAdapter().framework_args({"augmentation": "nonsense"})
    assert {key: value for key, value in args.items() if key != "optimizer"} == EXPECTED_AUGMENTATION["standard"]


def test_framework_args_maps_the_size_and_length_parameters():
    args = UltralyticsClassifyAdapter().framework_args({"epochs": 2, "batchSize": 4, "imageSize": 32})
    assert args == {"epochs": 2, "batch": 4, "imgsz": 32, "optimizer": "auto", **EXPECTED_AUGMENTATION["standard"]}


def test_an_automatic_learning_rate_sends_no_lr0():
    args = UltralyticsClassifyAdapter().framework_args({"learningRate": "auto"})
    assert "lr0" not in args
    assert args["optimizer"] == "auto"


def test_a_learning_rate_number_becomes_lr0_with_sgd():
    args = UltralyticsClassifyAdapter().framework_args({"learningRate": 0.01})
    assert args["lr0"] == 0.01
    assert args["optimizer"] == "SGD"


def test_patience_is_sent_only_when_it_is_given():
    adapter = UltralyticsClassifyAdapter()
    assert adapter.framework_args({"patience": 5})["patience"] == 5
    assert "patience" not in adapter.framework_args({"patience": None})
    assert "patience" not in adapter.framework_args({})


@pytest.mark.parametrize(
    ("augmentation", "expected"),
    [
        ("off", {"hsv_h": 0, "hsv_s": 0, "hsv_v": 0, "degrees": 0, "translate": 0,
                 "scale": 0, "fliplr": 0, "mosaic": 0, "mixup": 0}),
        ("light", {"hsv_h": 0.0075, "hsv_s": 0.35, "hsv_v": 0.2, "translate": 0.05,
                   "scale": 0.25, "fliplr": 0.5, "mosaic": 0.5}),
        ("strong", {"degrees": 10, "scale": 0.7, "mixup": 0.15}),
        ("standard", {}),
    ],
)
def test_the_detection_adapter_keeps_its_own_augmentation_table(augmentation, expected):
    """Adding the classification family did not change what a detection run is sent."""
    args = UltralyticsDetectAdapter().framework_args({"augmentation": augmentation})
    assert {key: value for key, value in args.items() if key != "optimizer"} == expected


# --- A.3 the confusion matrix ----------------------------------------------------------------


def test_the_confusion_matrix_has_no_background_class_and_true_classes_in_rows():
    """Ultralytics fills matrix[predicted][true]; the contract wants true in rows, and there is no background."""
    matrix = _Matrix([[5.0, 1.0, 0.0], [2.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
    (document,) = UltralyticsClassifyAdapter().result_documents(_validator_trainer(matrix), CLASS_NAMES)
    assert document["classes"] == CLASS_NAMES
    # matrix[0][1] counted a cat predicted on a true dog; after the transpose it sits in row 'dog', column 'cat'.
    assert document["matrix"] == [[5, 2, 0], [1, 4, 0], [0, 0, 0]]


def test_the_confusion_matrix_document_parses():
    contract = load_training_contract()
    matrix = _Matrix([[5.0, 1.0, 0.0], [2.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
    (document,) = UltralyticsClassifyAdapter().result_documents(_validator_trainer(matrix), CLASS_NAMES)
    assert parse_result_document(contract, document["type"], json.dumps(document).encode()) == document


def test_a_class_name_over_the_limit_is_cut_to_it():
    contract = load_training_contract()
    matrix = _Matrix([[1.0, 0.0], [0.0, 1.0]])
    (document,) = UltralyticsClassifyAdapter().result_documents(
        _validator_trainer(matrix), ["x" * 250, "dog"]
    )
    assert document["classes"] == ["x" * MAX_CLASS_NAME, "dog"]
    assert parse_result_document(contract, document["type"], json.dumps(document).encode()) == document


@pytest.mark.parametrize(
    ("matrix", "class_names"),
    [
        (_Matrix([[1.0, 0.0], [0.0, 1.0]]), ["cat", "dog", "bird"]),  # the wrong size
        (_Matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), ["cat", "dog", "bird"]),  # ragged rows
        (None, ["cat", "dog", "bird"]),  # no matrix at all
        (_Matrix([["a", "0"], ["0", "b"]]), ["cat", "dog"]),  # not numbers
    ],
    ids=["wrong-size", "ragged", "missing", "non-numeric"],
)
def test_a_confusion_matrix_that_is_not_the_class_count_is_not_guessed_at(matrix, class_names):
    trainer = SimpleNamespace() if matrix is None else _validator_trainer(matrix)
    assert UltralyticsClassifyAdapter().result_documents(trainer, class_names) == []


# --- A.4 the sample predictions -------------------------------------------------------------------


def _picture(path: Path, colour: tuple[int, int, int]) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), colour).save(path, "JPEG")


def _view(root: Path, per_class: int = 3) -> Path:
    """Three class folders of tiny JPEGs, each picture a colour of its own so a test can tell them apart."""
    val = root / "val"
    for class_id in range(3):
        for number in range(per_class):
            _picture(val / f"{class_id:03d}" / f"{number:04d}.jpg", (class_id * 60 + 10, number * 60 + 10, 200))
    return val


class _FakeProbs:
    def __init__(self, class_ids, confidences):
        self.top5 = list(class_ids)
        self.top5conf = list(confidences)


class _FakeFound:
    def __init__(self, probs):
        self.probs = probs


class _FakeClassifier:
    """Stands in for ``ultralytics.YOLO``: ``predict`` answers with the probabilities the test chooses."""

    def __init__(self, weights, task=None):
        self.weights = weights
        self.task = task
        self.seen: list[tuple[int, int, int]] = []

    def predict(self, source=None, **kwargs):
        colour = source.getpixel((0, 0))
        self.seen.append(colour)
        return [_FakeFound(self.guess(colour))]


def _fake_ultralytics(monkeypatch, guess):
    """Put a fake ``ultralytics`` in ``sys.modules`` whose classifier answers with ``guess(colour)``."""

    class FakeModel(_FakeClassifier):
        pass

    FakeModel.guess = staticmethod(guess)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeModel))
    return FakeModel


def _trainer_for(val: Path) -> SimpleNamespace:
    return SimpleNamespace(
        data={"val": str(val)},
        args=SimpleNamespace(imgsz=32),
        device="cpu",
    )


def test_the_sample_pictures_are_written_and_both_documents_parse(tmp_path, monkeypatch):
    """Up to six pictures: the ones the model got wrong first, then the correct ones round-robin over the classes."""
    val = _view(tmp_path / "data")
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    out_dir = tmp_path / "out"

    def guess(colour):
        class_id = colour[0] // 60
        predicted = class_id if class_id == 0 else (class_id + 1) % 3
        return _FakeProbs([predicted, class_id], [0.9, 0.05])

    _fake_ultralytics(monkeypatch, guess)
    documents = UltralyticsClassifyAdapter().sample_predictions(
        _trainer_for(val), CLASS_NAMES, weights, out_dir
    )

    assert [document["type"] for document in documents] == ["sample-predictions", "sample-classes"]
    pictures = sorted((out_dir / "predictions").glob("*.jpg"))
    assert [path.name for path in pictures] == [f"{index}.jpg" for index in range(1, len(pictures) + 1)]
    assert len(pictures) == 6
    # No picture is shown twice: every written file is a different picture.
    assert len({path.read_bytes() for path in pictures}) == len(pictures)

    contract = load_training_contract()
    for document in documents:
        assert parse_result_document(contract, document["type"], json.dumps(document).encode()) == document

    (predictions_document, classes_document) = documents
    assert [item["index"] for item in predictions_document["items"]] == [1, 2, 3, 4, 5, 6]
    # The three wrong ones (class 1, predicted as class 2) come first, then class 0 round-robin.
    assert [item["trueClassId"] for item in classes_document["items"]] == [1, 1, 1, 0, 0, 0]
    assert all(len(item["top"]) <= 3 for item in classes_document["items"])
    assert classes_document["classes"] == CLASS_NAMES


def test_a_picture_the_model_cannot_read_is_left_out(tmp_path, monkeypatch):
    val = _view(tmp_path / "data")
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")

    def guess(colour):
        if colour[1] // 60 == 1:  # the second picture of every class
            raise RuntimeError("the model cannot use this one")
        return _FakeProbs([colour[0] // 60], [0.9])

    _fake_ultralytics(monkeypatch, guess)
    documents = UltralyticsClassifyAdapter().sample_predictions(
        _trainer_for(val), CLASS_NAMES, weights, tmp_path / "out"
    )

    # Nine candidates, three of them refused by the model: the six that are left are shown, one per class in turn.
    assert len(list((tmp_path / "out" / "predictions").glob("*.jpg"))) == 6
    (_, classes_document) = documents
    assert [item["trueClassId"] for item in classes_document["items"]] == [0, 1, 2, 0, 1, 2]


def test_a_result_without_probabilities_shows_nothing(tmp_path, monkeypatch):
    val = _view(tmp_path / "data")
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")

    class _NoProbs:
        def predict(self, source=None, **kwargs):
            return [SimpleNamespace()]

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda weights, task=None: _NoProbs()))
    assert UltralyticsClassifyAdapter().sample_predictions(
        _trainer_for(val), CLASS_NAMES, weights, tmp_path / "out"
    ) == []


def test_no_weights_file_means_no_sample_predictions(tmp_path):
    val = _view(tmp_path / "data")
    assert UltralyticsClassifyAdapter().sample_predictions(
        _trainer_for(val), CLASS_NAMES, tmp_path / "missing.pt", tmp_path / "out"
    ) == []


def test_an_empty_validation_folder_means_no_sample_predictions(tmp_path, monkeypatch):
    val = tmp_path / "val"
    val.mkdir()
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    _fake_ultralytics(monkeypatch, lambda colour: _FakeProbs([0], [0.9]))
    assert UltralyticsClassifyAdapter().sample_predictions(
        _trainer_for(val), CLASS_NAMES, weights, tmp_path / "out"
    ) == []


def test_a_folder_that_is_not_a_class_id_is_not_a_sample(tmp_path, monkeypatch):
    val = _view(tmp_path / "data")
    _picture(val / "not-a-class" / "0000.jpg", (10, 10, 200))
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    _fake_ultralytics(monkeypatch, lambda colour: _FakeProbs([colour[0] // 60], [0.9]))
    (_, classes_document) = UltralyticsClassifyAdapter().sample_predictions(
        _trainer_for(val), CLASS_NAMES, weights, tmp_path / "out"
    )
    assert {item["trueClassId"] for item in classes_document["items"]} == {0, 1, 2}


# --- A.5 the registry ---------------------------------------------------------------------------------


def test_the_registry_resolves_the_classification_family():
    assert isinstance(adapter_for("ultralytics.classify"), UltralyticsClassifyAdapter)
    assert "ultralytics.classify" in adapter_registry.ADAPTERS
    assert adapter_registry.ADAPTERS["ultralytics.classify"] is UltralyticsClassifyAdapter


def test_a_classification_model_is_not_exported_yet():
    with pytest.raises(ExportUnsupported):
        adapter_for("ultralytics.classify").export_request("onnx", Path("best.pt"), [], 32)