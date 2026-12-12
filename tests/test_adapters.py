"""Unit tests for the training adapters: the neutral parameters become framework arguments.

No Ultralytics, no network: the adapters map plain dictionaries. The shared test runs against
every adapter in ``ADAPTERS``; #169 extends that list and the shared tests follow.
"""

import pytest

from cvf_core.domain.training_contract import load_training_contract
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


def test_epoch_metrics_and_result_documents_are_not_implemented_yet():
    adapter = UltralyticsDetectAdapter()
    with pytest.raises(NotImplementedError):
        adapter.epoch_metrics(None)
    with pytest.raises(NotImplementedError):
        adapter.result_documents(None, [])