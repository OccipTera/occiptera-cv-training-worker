"""Unit tests for the training adapters: the neutral parameters become framework arguments.

No Ultralytics, no network: the adapters map plain dictionaries. The shared test runs against
every adapter in ``ADAPTERS``; #169 extends that list and the shared tests follow.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import training_worker.adapters as adapter_registry
from cvf_core.domain.training_contract import load_training_contract, parse_training_contract
from cvf_core.domain.training_results import parse_result_document
from training_worker.adapters import adapter_for
from training_worker.adapters.base import TrainingAdapter
from training_worker.adapters.ultralytics import UltralyticsDetectAdapter
from training_worker.adapters.ultralytics_obb import UltralyticsObbAdapter
from training_worker.adapters.ultralytics_segment import UltralyticsSegmentAdapter

# Every adapter the worker ships; the shared tests below run against each one.
ADAPTERS: list[TrainingAdapter] = [UltralyticsDetectAdapter(), UltralyticsSegmentAdapter(), UltralyticsObbAdapter()]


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
    assert isinstance(adapter_for("ultralytics.segment"), UltralyticsSegmentAdapter)
    assert isinstance(adapter_for("ultralytics.obb"), UltralyticsObbAdapter)
    with pytest.raises(ValueError, match="unknown training family 'nope'"):
        adapter_for("nope")


# A second, fictional family beside Ultralytics detection (core's tests/domain/training_contract_two_families.yaml).
_TWO_FAMILIES_CONTRACT = """
version: 1
tasks:
  - {id: detect, label: Detection, help: Finds objects.}
  - {id: classify, label: Classification, help: Names what is in a frame.}
families:
  - {id: ultralytics.detect, label: Detection, help: Finds objects., task: detect, layout: yolo-boxes, runner: ultralytics, weights: framework}
  - {id: example.classify, label: Classification, help: Names what is in a frame., task: classify, layout: yolo-boxes, runner: ultralytics, weights: framework}
parameters:
  - {id: epochs, label: Epochs, help: How long., type: int, min: 1, max: 100, step: 1, default: 10,
     families: [ultralytics.detect, example.classify]}
  - id: backbone
    label: Backbone
    help: Classification only.
    type: choice
    choices: [{id: small, label: Small}, {id: large, label: Large}]
    default: small
    families: [example.classify]
presets:
  - {id: normal, label: Normal, help: Normal., relativeTime: 1, default: true, values: {epochs: 10, backbone: large}}
metrics:
  - {id: loss, label: Loss, help: Lower is better., unit: loss, better: lower, families: [example.classify]}
best: loss
charts:
  - {id: loss, title: Loss, help: Falls., y: auto, metrics: [loss]}
tiles: [loss]
documents:
  - {id: metrics-series, title: History, help: Every epoch.}
"""


class ClassifyAdapter:
    """A fake adapter for the fictional family ``example.classify``."""

    family = "example.classify"

    def framework_args(self, parameters: dict) -> dict:
        args: dict = {"epochs": parameters.get("epochs", 10)}
        if "backbone" in parameters:
            args["model"] = f"classifier-{parameters['backbone']}"
        return args

    def epoch_metrics(self, trainer) -> dict[str, float]:
        return {"loss": trainer.loss}

    def result_documents(self, trainer, class_names: list[str]) -> list[dict]:
        return []

    def sample_predictions(self, trainer, class_names, weights, out_dir) -> list[dict]:
        return []


@pytest.fixture
def two_families(monkeypatch):
    """A test-local registry holding the default family and the fictional one."""
    monkeypatch.setattr(
        adapter_registry, "ADAPTERS",
        {"ultralytics.detect": UltralyticsDetectAdapter, "example.classify": ClassifyAdapter},
    )


def test_a_second_family_is_resolved_without_touching_the_first(two_families):
    assert isinstance(adapter_for("example.classify"), ClassifyAdapter)
    assert isinstance(adapter_for("ultralytics.detect"), UltralyticsDetectAdapter)
    assert isinstance(adapter_for(None), UltralyticsDetectAdapter)
    with pytest.raises(ValueError, match="unknown training family 'nope'"):
        adapter_for("nope")


def test_the_second_family_maps_its_own_parameters(two_families):
    adapter = adapter_for("example.classify")
    assert adapter.framework_args({"epochs": 3, "backbone": "large"}) == {"epochs": 3, "model": "classifier-large"}
    # the first family ignores a parameter it does not know
    assert "model" not in adapter_for("ultralytics.detect").framework_args({"backbone": "large"})


def test_the_shared_adapter_checks_hold_for_the_second_family(two_families):
    contract = parse_training_contract(_TWO_FAMILIES_CONTRACT)
    adapter = adapter_for("example.classify")
    for parameter in contract.parameters_for(adapter.family):
        value = parameter.min if parameter.type == "int" else _valid_value(parameter)
        assert adapter.framework_args({parameter.id: value}) != adapter.framework_args({}), parameter.id
    values = adapter.epoch_metrics(SimpleNamespace(loss=0.4))
    assert set(values) == {m.id for m in contract.metrics_for(adapter.family)} <= set(contract.metric_ids)
    assert adapter.result_documents(SimpleNamespace(), []) == []


class _Matrix:
    """Stands in for the numpy matrix Ultralytics keeps: ``.T`` and ``.tolist()``."""

    def __init__(self, rows):
        self.rows = rows

    @property
    def T(self):  # noqa: N802 - numpy's name
        return _Matrix([list(column) for column in zip(*self.rows)])

    def tolist(self):
        return self.rows


def _trainer(matrix=None, family="ultralytics.detect"):
    """A fake trainer; ``family`` adds the losses and metrics that family's models report (segment adds the mask ones)."""
    segment = family == "ultralytics.segment"
    obb = family == "ultralytics.obb"
    metrics = {
        "metrics/precision(B)": 0.8, "metrics/recall(B)": 0.7, "metrics/mAP50(B)": 0.75,
        "metrics/mAP50-95(B)": 0.5, "val/box_loss": 0.4, "val/cls_loss": 0.5, "val/dfl_loss": 0.6,
    }
    if segment:
        metrics.update({
            "metrics/precision(M)": 0.85, "metrics/recall(M)": 0.75, "metrics/mAP50(M)": 0.8,
            "metrics/mAP50-95(M)": 0.55, "val/seg_loss": 0.45,
        })
    if obb:
        metrics["val/angle_loss"] = 0.35
    extra_loss = ["seg_loss"] if segment else ["angle_loss"] if obb else []
    return SimpleNamespace(
        tloss=[0.1, 0.2, 0.3] + ([0.4] if extra_loss else []),
        loss_names=["box_loss", "cls_loss", "dfl_loss"] + extra_loss,
        metrics=metrics,
        validator=SimpleNamespace(confusion_matrix=None if matrix is None else SimpleNamespace(matrix=matrix)),
    )


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda adapter: adapter.family)
def test_every_epoch_metric_id_is_in_the_contract(adapter):
    contract = load_training_contract()
    values = adapter.epoch_metrics(_trainer(family=adapter.family))
    assert values and set(values) <= set(contract.metric_ids)
    assert {m.id for m in contract.metrics_for(adapter.family)} == set(values)


def test_epoch_metrics_map_the_ultralytics_names():
    values = UltralyticsDetectAdapter().epoch_metrics(_trainer())
    assert values == {
        "trainBoxLoss": 0.1, "trainClsLoss": 0.2, "valBoxLoss": 0.4, "valClsLoss": 0.5,
        "precision": 0.8, "recall": 0.7, "map50": 0.75, "map5095": 0.5,
    }


def test_epoch_metrics_map_the_segment_names():
    """The segment adapter adds the mask losses and the ``(M)`` metrics beside the detection ones."""
    values = UltralyticsSegmentAdapter().epoch_metrics(_trainer(family="ultralytics.segment"))
    assert values == {
        "trainBoxLoss": 0.1, "trainClsLoss": 0.2, "trainSegLoss": 0.4,
        "valBoxLoss": 0.4, "valClsLoss": 0.5, "valSegLoss": 0.45,
        "precision": 0.8, "recall": 0.7, "map50": 0.75, "map5095": 0.5,
        "maskPrecision": 0.85, "maskRecall": 0.75, "maskMap50": 0.8, "maskMap5095": 0.55,
    }


def test_epoch_metrics_map_the_obb_names():
    """The oriented-box adapter adds the angle losses beside the detection ones."""
    values = UltralyticsObbAdapter().epoch_metrics(_trainer(family="ultralytics.obb"))
    assert values == {
        "trainBoxLoss": 0.1, "trainClsLoss": 0.2, "trainAngleLoss": 0.4,
        "valBoxLoss": 0.4, "valClsLoss": 0.5, "valAngleLoss": 0.35,
        "precision": 0.8, "recall": 0.7, "map50": 0.75, "map5095": 0.5,
    }


def test_a_metric_of_another_family_is_dropped():
    """An angle metric in a detect run and a mask loss in an oriented-box run are not mapped."""
    obb_trainer = _trainer(family="ultralytics.obb")
    assert "trainAngleLoss" not in UltralyticsDetectAdapter().epoch_metrics(obb_trainer)
    assert "valAngleLoss" not in UltralyticsDetectAdapter().epoch_metrics(obb_trainer)
    segment_trainer = _trainer(family="ultralytics.segment")
    obb_values = UltralyticsObbAdapter().epoch_metrics(segment_trainer)
    assert not {"trainSegLoss", "valSegLoss", "maskMap50"} & set(obb_values)


def test_an_obb_model_is_not_exported_yet():
    from training_worker.adapters.base import ExportUnsupported

    with pytest.raises(ExportUnsupported):
        UltralyticsObbAdapter().export_request("onnx", Path("best.pt"), [], 640)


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
