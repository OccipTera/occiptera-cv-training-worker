"""Unit tests for the training adapters: the neutral parameters become framework arguments.

No Ultralytics, no network: the adapters map plain dictionaries. The shared test runs against
every adapter in ``ADAPTERS``; #169 extends that list and the shared tests follow.
"""

import json
from types import SimpleNamespace

import pytest

from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import parse_result_document
from training_worker.adapters import adapter_for
from training_worker.adapters.base import TrainingAdapter
from training_worker.adapters.ultralytics import UltralyticsDetectAdapter

# Every adapter the worker ships; the shared tests below run against each one.
ADAPTERS: list[TrainingAdapter] = [UltralyticsDetectAdapter()]


def _valid_value(parameter) -> object:
    """A value the contract accepts for ``parameter``: its default, or the minimum for numbers."""
    if parameter.type == "choice":
        return parameter.choices[0].id
    if parameter.type == "autoFloat":
        return parameter.min
    if parameter.default is not None:
        return parameter.default
    return parameter.min


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda adapter: adapter.family)
def test_every_contract_parameter_is_mapped_by_framework_args(adapter):
    """No parameter the family supports is silently unknown to framework_args."""
    contract = load_training_contract()
    empty = adapter.framework_args({})
    assert empty == {"optimizer": "auto"}
    for parameter in contract.parameters_for(adapter.family):
        args = adapter.framework_args({parameter.id: _valid_value(parameter)})
        assert args != empty, f"parameter '{parameter.id}' is silently dropped by framework_args"


def test_framework_args_maps_the_size_and_length_parameters():
    args = UltralyticsDetectAdapter().framework_args({"epochs": 2, "batchSize": 4, "imageSize": 960})
    assert args == {"epochs": 2, "batch": 4, "imgsz": 960, "optimizer": "auto"}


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
def test_augmentation_level_maps_to_the_exact_ultralytics_arguments(augmentation, expected):
    args = UltralyticsDetectAdapter().framework_args({"augmentation": augmentation})
    assert {key: value for key, value in args.items() if key != "optimizer"} == expected


def test_learning_rate_auto_sends_no_lr0():
    args = UltralyticsDetectAdapter().framework_args({"learningRate": "auto"})
    assert "lr0" not in args
    assert args["optimizer"] == "auto"


def test_learning_rate_number_becomes_lr0_with_sgd():
    args = UltralyticsDetectAdapter().framework_args({"learningRate": 0.01})
    assert args["lr0"] == 0.01
    assert args["optimizer"] == "SGD"


def test_patience_is_sent_only_when_given():
    adapter = UltralyticsDetectAdapter()
    assert adapter.framework_args({"patience": 5})["patience"] == 5
    assert "patience" not in adapter.framework_args({"patience": None})
    assert "patience" not in adapter.framework_args({})


def test_adapter_for_resolves_the_family():
    assert isinstance(adapter_for(None), UltralyticsDetectAdapter)
    assert isinstance(adapter_for("ultralytics.detect"), UltralyticsDetectAdapter)
    with pytest.raises(ValueError, match="unknown training family 'nope'"):
        adapter_for("nope")


class _Matrix:
    """Stands in for the numpy matrix Ultralytics keeps: ``.T`` and ``.tolist()``."""

    def __init__(self, rows):
        self.rows = rows

    @property
    def T(self):  # noqa: N802 - numpy's name
        return _Matrix([list(column) for column in zip(*self.rows)])

    def tolist(self):
        return self.rows


def _trainer(matrix=None):
    return SimpleNamespace(
        tloss=[0.1, 0.2, 0.3],
        loss_names=["box_loss", "cls_loss", "dfl_loss"],
        metrics={
            "metrics/precision(B)": 0.8, "metrics/recall(B)": 0.7, "metrics/mAP50(B)": 0.75,
            "metrics/mAP50-95(B)": 0.5, "val/box_loss": 0.4, "val/cls_loss": 0.5, "val/dfl_loss": 0.6,
        },
        validator=SimpleNamespace(confusion_matrix=None if matrix is None else SimpleNamespace(matrix=matrix)),
    )


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda adapter: adapter.family)
def test_every_epoch_metric_id_is_in_the_contract(adapter):
    contract = load_training_contract()
    values = adapter.epoch_metrics(_trainer())
    assert values and set(values) <= set(contract.metric_ids)
    assert {m.id for m in contract.metrics_for(adapter.family)} == set(values)


def test_epoch_metrics_map_the_ultralytics_names():
    values = UltralyticsDetectAdapter().epoch_metrics(_trainer())
    assert values == {
        "trainBoxLoss": 0.1, "trainClsLoss": 0.2, "valBoxLoss": 0.4, "valClsLoss": 0.5,
        "precision": 0.8, "recall": 0.7, "map50": 0.75, "map5095": 0.5,
    }


def test_epoch_metrics_read_losses_kept_as_a_name_to_value_map():
    trainer = _trainer()
    trainer.tloss = {"box_loss": 0.7, "cls_loss": 0.6, "dfl_loss": 0.5}
    values = UltralyticsDetectAdapter().epoch_metrics(trainer)
    assert values["trainBoxLoss"] == 0.7 and values["trainClsLoss"] == 0.6


def test_epoch_metrics_skip_what_the_trainer_did_not_report():
    adapter = UltralyticsDetectAdapter()
    assert adapter.epoch_metrics(SimpleNamespace()) == {}
    assert adapter.epoch_metrics(SimpleNamespace(tloss=None, loss_names=None, metrics={"metrics/recall(B)": 0.3})) == {"recall": 0.3}


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda adapter: adapter.family)
def test_every_result_document_parses(adapter):
    contract = load_training_contract()
    # Ultralytics: matrix[predicted][true], background last. Two real classes, three rows.
    documents = adapter.result_documents(_trainer(_Matrix([[5.0, 1.0, 0.0], [2.0, 4.0, 0.0], [3.0, 0.0, 0.0]])), ["car", "bus"])
    assert documents
    for document in documents:
        assert parse_result_document(contract, document["type"], json.dumps(document).encode()) == document


def test_the_confusion_matrix_is_transposed_to_true_by_predicted():
    (document,) = UltralyticsDetectAdapter().result_documents(
        _trainer(_Matrix([[5.0, 1.0, 0.0], [2.0, 4.0, 0.0], [3.0, 0.0, 0.0]])), ["car", "bus"]
    )
    assert document["classes"] == ["car", "bus", "background"]
    # matrix[0][1] counted a car predicted on a true bus; after the transpose it sits in row 'bus', column 'car'.
    assert document["matrix"] == [[5, 2, 3], [1, 4, 0], [0, 0, 0]]


def test_no_confusion_matrix_means_no_document():
    adapter = UltralyticsDetectAdapter()
    assert adapter.result_documents(_trainer(), ["car"]) == []
    assert adapter.result_documents(SimpleNamespace(), ["car"]) == []
    # a matrix whose size does not match the class names is not guessed at
    assert adapter.result_documents(_trainer(_Matrix([[1.0, 0.0], [0.0, 0.0]])), ["car", "bus"]) == []
