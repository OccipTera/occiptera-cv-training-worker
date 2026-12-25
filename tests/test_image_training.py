"""The training image build files agree with the code they package, and a real segment run produces the documents."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _dockerfile() -> Path:
    return ROOT / "Dockerfile"


def test_the_training_image_runs_as_an_unprivileged_user():
    text = _dockerfile().read_text(encoding="utf-8")
    users = re.findall(r"^USER (\S+)$", text, re.M)
    assert users and users[-1] != "root", "the training Dockerfile must end as a non-root user"


def test_the_training_image_does_not_ship_the_cuda_toolkit():
    text = _dockerfile().read_text(encoding="utf-8")
    assert "nvidia/cuda" not in text and "build-essential" not in text


def _polygon_dataset(tmp_path):
    """A polygon fixture dataset: four training frames and two differently named validation frames.

    The YOLO-seg labels hold ``class x1 y1 x2 y2 ...`` in 0..1; the data.yaml points at this folder.
    """
    import yaml
    from PIL import Image

    data_dir = tmp_path / "data"
    for split, names in (("train", [f"frame_{index:03d}" for index in range(4)]),
                         ("val", [f"held_{index:03d}" for index in range(2)])):
        (data_dir / "images" / split).mkdir(parents=True)
        (data_dir / "labels" / split).mkdir(parents=True)
        for index, name in enumerate(names):
            Image.new("RGB", (64, 64), (index * 40, 80, 80)).save(data_dir / "images" / split / f"{name}.jpg")
            (data_dir / "labels" / split / f"{name}.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n")
    data_yaml = data_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"path": str(data_dir), "train": "images/train", "val": "images/val",
                        "names": {0: "thing"}}, sort_keys=False),
        encoding="utf-8",
    )
    return data_yaml


@pytest.mark.slow
def test_a_segment_run_trains_on_a_polygon_dataset_and_produces_the_documents(tmp_path):
    """A real 1-epoch segment run on CPU: the adapter's metric ids, the documents and the sample predictions.

    Skips when ultralytics is missing or the segment weights cannot be loaded offline.
    """
    pytest.importorskip("ultralytics", reason="ultralytics is not installed")
    from ultralytics import YOLO

    from cvf_core.domain.training_contract import load_training_contract
    from cvf_core.domain.training_results import parse_result_document
    from training_worker.adapters.ultralytics_segment import UltralyticsSegmentAdapter

    adapter = UltralyticsSegmentAdapter()
    data_yaml = _polygon_dataset(tmp_path)
    try:
        model = YOLO("yolo26n-seg.pt", task="segment")
    except Exception:  # noqa: BLE001 - offline or no weights: the smoke test skips
        pytest.skip("the segment weights cannot be loaded offline")

    seen = {}
    model.add_callback("on_train_end", lambda trainer: seen.update(trainer=trainer))
    # The worker reads the epoch's numbers when the epoch ends; at the end of training the metrics are those of the final
    # validation of best.pt, which carry no losses.
    model.add_callback("on_fit_epoch_end", lambda trainer: seen.setdefault("values", adapter.epoch_metrics(trainer)))
    model.train(
        data=str(data_yaml), project=str(tmp_path / "runs"), name="seg", exist_ok=True,
        device="cpu", workers=0,
        **adapter.framework_args({"epochs": 1, "batchSize": 2, "imageSize": 64, "augmentation": "off"}),
    )
    trainer = seen["trainer"]

    contract = load_training_contract()
    values = seen["values"]
    assert set(values) == {metric.id for metric in contract.metrics_for(adapter.family)}

    for document in adapter.result_documents(trainer, ["thing"]):
        assert parse_result_document(contract, document["type"], json.dumps(document).encode()) == document

    best = tmp_path / "runs" / "seg" / "weights" / "best.pt"
    assert best.is_file()
    (predictions_document, masks_document) = adapter.sample_predictions(trainer, ["thing"], best, tmp_path / "out")
    for document in (predictions_document, masks_document):
        assert parse_result_document(contract, document["type"], json.dumps(document).encode()) == document
    assert predictions_document["type"] == "sample-predictions"
    assert masks_document["type"] == "sample-masks"
    assert masks_document["classes"] == ["thing"]
    assert [item["index"] for item in masks_document["items"]] == [1, 2]
    for item in masks_document["items"]:
        assert set(item) == {"index", "width", "height", "detections"}
        for detection in item["detections"]:
            assert set(detection) == {"classId", "confidence", "box", "polygon"}
            assert 0 <= detection["confidence"] <= 1
            assert len(detection["polygon"]) <= 200
            for x, y in detection["polygon"]:
                assert 0 <= x <= 1 and 0 <= y <= 1


@pytest.mark.slow
def test_an_obb_run_trains_on_a_rotated_box_dataset_and_produces_the_documents(tmp_path):
    """A real 1-epoch oriented-box run on CPU: the adapter's metric ids, the documents and the sample predictions.

    The fixture's labels are four-corner rows, the shape the ``yolo-obb`` view writes. Skips when ultralytics is
    missing or the oriented-box weights are not baked in or cached (nothing is downloaded here).
    """
    pytest.importorskip("ultralytics", reason="ultralytics is not installed")
    from ultralytics import YOLO

    from cvf_core.domain.training_contract import load_training_contract
    from cvf_core.domain.training_results import parse_result_document
    from training_worker.adapters.ultralytics_obb import UltralyticsObbAdapter

    adapter = UltralyticsObbAdapter()
    data_yaml = _polygon_dataset(tmp_path)
    try:
        model = YOLO("yolo26n-obb.pt", task="obb")
    except Exception:  # noqa: BLE001 - offline or no weights: the smoke test skips
        pytest.skip("the oriented-box weights cannot be loaded offline")

    seen = {}
    model.add_callback("on_train_end", lambda trainer: seen.update(trainer=trainer))
    model.add_callback("on_fit_epoch_end", lambda trainer: seen.setdefault("values", adapter.epoch_metrics(trainer)))
    model.train(
        data=str(data_yaml), project=str(tmp_path / "runs"), name="obb", exist_ok=True,
        device="cpu", workers=0,
        **adapter.framework_args({"epochs": 1, "batchSize": 2, "imageSize": 64, "augmentation": "off"}),
    )
    trainer = seen["trainer"]

    contract = load_training_contract()
    values = seen["values"]
    assert {"trainAngleLoss", "valAngleLoss"} <= set(values)
    assert set(values) == {metric.id for metric in contract.metrics_for(adapter.family)}

    for document in adapter.result_documents(trainer, ["thing"]):
        assert parse_result_document(contract, document["type"], json.dumps(document).encode()) == document
    best = tmp_path / "runs" / "obb" / "weights" / "best.pt"
    assert best.is_file()
    (document,) = adapter.sample_predictions(trainer, ["thing"], best, tmp_path / "out")
    assert document["type"] == "sample-predictions"
    assert parse_result_document(contract, document["type"], json.dumps(document).encode()) == document


def test_the_image_builds_the_timm_runner_and_bakes_the_classifiers_but_not_the_timm_weights():
    text = _dockerfile().read_text(encoding="utf-8")
    assert "runners/timm/requirements.lock" in text and "--require-hashes" in text
    assert "run_timm.py" in text and '"$R/timm/run_timm.py" --self-check' in text
    assert "yolo26{s}-cls.pt" in text, "the three YOLO26 classifiers are baked"
    assert "check_timm_weights.py" in text and "rm -rf /tmp/timm-check" in text, "the timm weights are checked at build time and not kept"
    assert "bake_weights.py /tmp/catalog.yaml /opt/weights rfdetr-nano rfdetr-small" in text and "/opt/weights timm" not in text


def test_the_bundle_ships_the_timm_runner_in_the_role_layer():
    import yaml

    config = yaml.safe_load((ROOT / "bundle.yaml").read_text(encoding="utf-8"))
    environments = {e["id"]: e for e in config["runnerEnvironments"]}
    assert environments["timm"] == {"id": "timm", "lockFile": "runners/timm/requirements.lock", "to": "site-packages/cvf_runners/timm/site"}
    assert {"from": "runners/timm/run_timm.py", "to": "site-packages/cvf_runners/timm/"} in config["extraFiles"]
    assert "timm" not in config["codePackages"]
