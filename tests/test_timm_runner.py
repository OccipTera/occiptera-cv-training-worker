"""The timm classification runner's pure parts (no timm, torch or GPU needed), its request checks and its lock file."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

from cvf_core.domain.runner_protocol import parse_event_line
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import parse_result_document

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "runners" / "timm" / "run_timm.py"
spec = importlib.util.spec_from_file_location("run_timm", SCRIPT)
runner = importlib.util.module_from_spec(spec)
sys.modules["run_timm"] = runner
spec.loader.exec_module(runner)

WEIGHTS = {
    "efficientnet_b0.ra_in1k.safetensors": "efficientnet_b0",
    "convnext_tiny.fb_in22k_ft_in1k.safetensors": "convnext_tiny",
    "vit_small_patch16_224.augreg_in21k_ft_in1k.safetensors": "vit_small_patch16_224",
}


def _request(**parameters):
    return {
        "family": "timm.classify", "local_data_dir": "/d", "local_model_dir": "/m",
        "base_weights": "/opt/weights/efficientnet_b0.ra_in1k.safetensors", "class_names": ["cat", "dog", "bird"],
        "parameters": {"epochs": 5, "batchSize": 4, "imageSize": 224, "learningRate": "auto", "augmentation": "standard", "patience": None, **parameters},
    }


def _safetensors(path: Path, header: bytes = b'{"__metadata__": {}}') -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"\x00" * 16)
    return path


# --- the request ------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("file, arch", list(WEIGHTS.items()))
def test_the_architecture_comes_from_the_base_weights_file_name(file, arch):
    request = _request()
    request["base_weights"] = "C:\\weights\\" + file
    assert runner.check_request(request)["arch"] == arch
    request["base_weights"] = "/opt/weights/" + file
    assert runner.check_request(request)["arch"] == arch


@pytest.mark.parametrize("change, message", [
    ({"epochs": 0}, "epochs"), ({"epochs": 1001}, "epochs"), ({"epochs": True}, "epochs"), ({"epochs": 1.5}, "epochs"),
    ({"batchSize": 0}, "batchSize"), ({"batchSize": 257}, "batchSize"),
    ({"imageSize": 0}, "imageSize"), ({"imageSize": 2080}, "imageSize"), ({"imageSize": 100}, "multiple of 32"),
    ({"learningRate": 0.00001}, "learningRate"), ({"learningRate": 0.5}, "learningRate"), ({"learningRate": "fast"}, "learningRate"),
    ({"learningRate": float("nan")}, "learningRate"), ({"patience": -1}, "patience"), ({"patience": 301}, "patience"),
    ({"augmentation": "heavy"}, "augmentation"), ({"augmentation": None}, "augmentation"),
])
def test_every_value_outside_the_contract_is_refused(change, message):
    with pytest.raises(runner.RequestError, match=message):
        runner.check_request(_request(**change))


@pytest.mark.parametrize("edit", [
    lambda r: r.update(family="ultralytics.classify"), lambda r: r.update(family="rfdetr.detect"),
    lambda r: r.update(base_weights="/opt/weights/rf-detr-small.pth"), lambda r: r.update(base_weights="/opt/weights/model.pth"),
    lambda r: r.update(base_weights="/opt/weights/model.bin"), lambda r: r.update(base_weights="/opt/weights/efficientnet_b3.ra_in1k.safetensors"),
    lambda r: r.pop("local_data_dir"), lambda r: r.pop("local_model_dir"), lambda r: r.pop("base_weights"),
    lambda r: r.update(parameters=None), lambda r: r.pop("parameters"), lambda r: r.update(class_names=[]),
    lambda r: r.update(class_names=["only one"]), lambda r: r.update(class_names=[1]),
])
def test_a_request_for_another_family_or_weights_or_with_a_missing_field_is_refused(edit):
    request = _request()
    edit(request)
    with pytest.raises(runner.RequestError):
        runner.check_request(request)


def test_a_request_that_is_not_a_mapping_is_refused():
    for request in (None, [], "timm.classify", 3):
        with pytest.raises(runner.RequestError):
            runner.check_request(request)


# --- the base weights ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("file", list(WEIGHTS))
def test_a_real_safetensors_header_is_accepted(tmp_path, file):
    runner.check_weights_header(_safetensors(tmp_path / file))


@pytest.mark.parametrize("header", [b"", b"short", b"not-a-header-at-all"])
def test_a_file_that_is_not_a_safetensors_file_is_refused(tmp_path, header):
    path = tmp_path / "weights.pth"
    path.write_bytes(header)
    with pytest.raises(runner.RequestError, match="safetensors"):
        runner.check_weights_header(path)


def test_a_header_length_that_is_impossible_is_refused(tmp_path):
    path = tmp_path / "weights.safetensors"
    path.write_bytes((100 * 1024 * 1024 + 1).to_bytes(8, "little") + b"{}")
    with pytest.raises(runner.RequestError, match="safetensors"):
        runner.check_weights_header(path)
    path.write_bytes((16).to_bytes(8, "little") + b"[1, 2, 3]")  # a JSON array, not an object
    with pytest.raises(runner.RequestError, match="safetensors"):
        runner.check_weights_header(path)


def test_a_missing_weights_file_is_refused(tmp_path):
    with pytest.raises(runner.RequestError, match="base weights"):
        runner.check_weights_header(tmp_path / "no-such-file.safetensors")


# --- the dataset folders ---------------------------------------------------------------------------------------------------------


def _folders(root: Path, classes: int = 3, splits: tuple[str, ...] = ("train", "val"), per_class: int = 2):
    for split in splits:
        for index in range(classes):
            folder = root / split / f"{index:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            for number in range(per_class):
                (folder / f"{number:04d}.jpg").write_bytes(b"not-really-a-jpeg")


def test_the_class_folders_are_counted(tmp_path):
    _folders(tmp_path / "data")
    assert runner.check_folders(tmp_path / "data", 3) == {"train": 6, "val": 6}


@pytest.mark.parametrize("broken", ["missing", "extra-folder", "extra-entry", "wrong-name"])
def test_a_dataset_whose_folders_are_not_exactly_the_classes_is_refused(tmp_path, broken):
    _folders(tmp_path / "data")
    if broken == "missing":
        shutil.rmtree(tmp_path / "data" / "val" / "002")
    elif broken == "extra-folder":
        (tmp_path / "data" / "train" / "003").mkdir()
    elif broken == "extra-entry":
        (tmp_path / "data" / "train" / "notes.txt").write_text("x", encoding="utf-8")
    else:
        (tmp_path / "data" / "val" / "002").rename(tmp_path / "data" / "val" / "2")
    with pytest.raises(runner.RequestError, match="class folders"):
        runner.check_folders(tmp_path / "data", 3)


def test_a_dataset_with_no_split_folder_is_refused(tmp_path):
    _folders(tmp_path / "data", splits=("train",))
    with pytest.raises(runner.RequestError, match="val"):
        runner.check_folders(tmp_path / "data", 3)


# --- the training settings ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("batch, expected", [(1, 2.5e-4 / 64), (4, 2.5e-4 * 4 / 64), (64, 2.5e-4), (256, 2.5e-4 * 4)])
def test_an_auto_learning_rate_scales_with_the_batch(batch, expected):
    assert runner.learning_rate("auto", batch) == pytest.approx(expected)


@pytest.mark.parametrize("lr", [1e-4, 0.01, 0.1])
def test_an_explicit_learning_rate_is_used_as_it_stands(lr):
    assert runner.learning_rate(lr, 256) == lr


def test_the_schedule_warms_up_over_the_first_epoch_and_decays_cosinely_to_one_percent():
    assert runner.lr_factor(0.0, 10) == pytest.approx(runner.WARMUP_START_FRACTION)  # small, but never zero
    assert runner.lr_factor(0.1, 10) == pytest.approx(1.0)  # the end of the warm-up epoch
    # after the warm-up the multiplier follows a cosine of the progress through the rest of the run
    assert runner.lr_factor(0.55, 10) == pytest.approx(runner.END_LR_FRACTION + (1 - runner.END_LR_FRACTION) * 0.5)
    assert runner.lr_factor(1.0, 10) == pytest.approx(runner.END_LR_FRACTION)
    assert runner.lr_factor(0.0, 1) == 1.0  # a one-epoch run has nothing to warm up or decay
    factors = [runner.lr_factor(i / 100, 50) for i in range(101)]
    assert all(0.0 <= f <= 1.0 for f in factors)
    assert factors[2] == pytest.approx(1.0)  # the peak is reached at the end of the warm-up epoch (1/50 of the run)
    assert factors[-1] == pytest.approx(runner.END_LR_FRACTION)
    assert all(later <= earlier for earlier, later in zip(factors[2:], factors[3:]))  # the cosine part only falls


def test_no_batch_of_a_five_epoch_run_trains_at_a_learning_rate_of_zero():
    epochs, batches = 5, 20
    factors = [runner.lr_factor((epoch + step / batches) / epochs, epochs) for epoch in range(epochs) for step in range(batches)]
    assert min(factors) > 0.0
    assert factors[0] == pytest.approx(runner.WARMUP_START_FRACTION)
    assert all(later >= earlier for earlier, later in zip(factors[:batches], factors[1:batches]))  # the first epoch only rises


def test_an_auto_learning_rate_stays_auto_through_the_request_and_scales_with_the_batch():
    settings = runner.check_request(_request(batchSize=128))
    assert settings["lr"] == "auto"
    assert runner.learning_rate(settings["lr"], settings["batch_size"]) == pytest.approx(5e-4)


@pytest.mark.parametrize("augmentation, expected", [
    ("off", {"is_training": False, "crop_pct": 1.0}),
    ("light", {"is_training": True, "hflip": 0.5, "scale": (0.6, 1.0)}),
    ("standard", {"is_training": True, "hflip": 0.5, "scale": (0.5, 1.0), "auto_augment": "rand-m6-mstd0.5"}),
    ("strong", {"is_training": True, "hflip": 0.5, "scale": (0.35, 1.0), "auto_augment": "rand-m9-mstd0.5-inc1", "re_prob": 0.25}),
])
def test_the_augmentation_table(augmentation, expected):
    assert runner.transform_options(augmentation, True) == expected


@pytest.mark.parametrize("augmentation", list(runner.AUGMENTATIONS))
def test_validation_pictures_are_never_augmented(augmentation):
    assert runner.transform_options(augmentation, False) == {"is_training": False, "crop_pct": 1.0}


def test_an_unknown_augmentation_is_refused():
    with pytest.raises(runner.RequestError, match="augmentation"):
        runner.transform_options("wild", True)


@pytest.mark.parametrize("class_count, has_top5", [(2, False), (5, False), (6, True), (100, True)])
def test_the_top5_accuracy_is_left_out_with_five_classes_or_fewer(class_count, has_top5):
    point = runner.epoch_metrics(class_count, 1.0, 0.5, 0.75, 1.0)
    assert point == {"trainLoss": 1.0, "valLoss": 0.5, "top1Accuracy": 0.75, **({"top5Accuracy": 1.0} if has_top5 else {})}
    assert set(point) <= set(load_training_contract().metric_ids_for("timm.classify"))


# --- the documents ---------------------------------------------------------------------------------------------------------------


def _records(counts: dict[int, int]) -> list[dict]:
    """Synthetic validation records: ``counts`` maps a true class to the class the model called it."""
    return [{"file": f"{true:03d}.jpg", "trueClassId": true, "predictedClassId": predicted} for true, predicted in counts.items()]


def test_the_confusion_matrix_counts_every_validation_picture_and_has_no_background_row():
    records = [{"file": f"{true:03d}-{number:03d}.jpg", "trueClassId": true, "predictedClassId": predicted}
               for number, (true, predicted) in enumerate(((0, 0), (0, 1), (1, 1), (2, 0), (2, 2), (2, 2)))]
    matrix = runner.confusion_matrix(records, 3)
    assert matrix == [[1, 1, 0], [0, 1, 0], [1, 0, 2]]
    assert sum(sum(row) for row in matrix) == len(records)


def test_the_sample_pictures_are_the_wrong_ones_first_then_the_correct_ones_round_robin():
    records = []
    for class_id in range(3):
        for number in range(4):
            records.append({"file": f"{class_id:03d}-{number:04d}.jpg", "trueClassId": class_id, "predictedClassId": class_id if number else (class_id + 1) % 3})
    picked = runner.choose_samples(records)
    assert len(picked) == runner.MAX_SAMPLES
    assert [r["trueClassId"] for r in picked[:3]] == [0, 1, 2]  # the three wrong ones, by file name
    assert [r["trueClassId"] for r in picked[3:]] == [0, 1, 2]  # then one correct picture per class
    assert len({r["file"] for r in picked}) == len(picked)


def test_the_sample_pictures_are_ordered_by_file_name_and_capped():
    records = [{"file": f"{number:04d}.jpg", "trueClassId": number % 3, "predictedClassId": number % 3} for number in range(40)]
    picked = runner.choose_samples(records)
    assert len(picked) == 6
    assert [r["file"] for r in picked] == sorted(r["file"] for r in picked)
    assert runner.choose_samples([]) == []
    assert len(runner.choose_samples(records, limit=2)) == 2


def test_the_four_documents_pass_cores_parser(tmp_path):
    contract = load_training_contract()
    reporter = runner.Reporter(str(tmp_path / "events.jsonl"), 2)
    reporter.epoch(1, runner.epoch_metrics(3, 1.0, 0.5, 0.2, 1.0))
    reporter.epoch(2, runner.epoch_metrics(3, 0.5, 0.25, 0.8, 1.0))
    series = runner.metrics_series(reporter.points)
    parsed = parse_result_document(contract, "metrics-series", json.dumps(series).encode())
    assert parsed is not None and parsed["bestEpoch"] == 2 and parsed["final"]["top1Accuracy"] == 0.8
    assert "top5Accuracy" not in parsed["final"]  # three classes: the contract does not record it

    matrix = runner.confusion_document(["cat", "dog", "bird"], [[1, 0, 0], [0, 2, 0], [1, 0, 1]])
    assert parse_result_document(contract, "confusion-matrix", json.dumps(matrix).encode()) is not None

    predictions = runner.sample_predictions_document([1, 2])
    assert parse_result_document(contract, "sample-predictions", json.dumps(predictions).encode()) is not None

    classes = runner.sample_classes_document(["cat", "dog", "bird"], [
        {"trueClassId": 0, "top": [{"classId": 0, "confidence": 0.912345}, {"classId": 1, "confidence": 0.05}]},
        {"trueClassId": 1, "top": [{"classId": 2, "confidence": 0.5}]},
    ])
    parsed_classes = parse_result_document(contract, "sample-classes", json.dumps(classes).encode())
    assert parsed_classes is not None and parsed_classes["items"][0]["top"][0]["confidence"] == 0.9123
    assert parsed_classes["classes"] == ["cat", "dog", "bird"]


def test_the_events_lines_carry_only_the_familys_metric_ids(tmp_path):
    contract = load_training_contract()
    allowed = contract.metric_ids_for("timm.classify")
    reporter = runner.Reporter(str(tmp_path / "events.jsonl"), 1)
    reporter.event("timm: 6 training and 6 validation pictures.", curated=True)
    reporter.epoch(1, runner.epoch_metrics(8, 1.0, 0.5, 0.2, 0.9))
    lines = [parse_event_line(line, allowed) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines[0]["message"] == "timm: 6 training and 6 validation pictures." and "epochMetrics" not in lines[0]
    assert lines[1]["epochMetrics"] == {"epoch": 1, "trainLoss": 1.0, "valLoss": 0.5, "top1Accuracy": 0.2, "top5Accuracy": 0.9}
    assert lines[1]["percent"] == 100.0


@pytest.mark.parametrize("name", ["", "a" * 200, "ünï-код-猫", "x\u202ey", "  padded  ", "a/b\\c"])
def test_class_names_stay_data(name):
    label = runner.safe_label(name)
    assert 0 < len(label) <= runner.MAX_LABEL and label.isprintable()
    document = runner.confusion_document([name], [[0]])
    assert all(len(c) <= 100 for c in document["classes"])
    assert parse_result_document(load_training_contract(), "confusion-matrix", json.dumps(document).encode()) is not None


def test_the_environment_is_offline_and_the_runners_site_comes_first(monkeypatch, tmp_path):
    home = tmp_path / "site-packages" / "cvf_runners" / "timm"
    monkeypatch.setattr(sys, "path", list(sys.path))
    runner.prepare_environment(home)
    assert sys.path[0] == str(home / "site") and sys.path[1] == str(home.parent.parent)
    import os
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["DO_NOT_TRACK"] == "1" and os.environ["PYTHONDONTWRITEBYTECODE"] == "1"


def test_a_bad_request_file_gives_a_failed_result(tmp_path):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"family": "other"}), encoding="utf-8")
    code = runner.run(str(request), str(tmp_path / "result.json"), str(tmp_path / "events.jsonl"))
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert code == 1 and result["status"] == "failed" and "timm.classify" in result["error"]


def test_a_request_whose_weights_are_not_a_safetensors_file_fails_before_timm_is_imported(tmp_path):
    request = _request()
    request["local_model_dir"] = str(tmp_path / "model")
    request["base_weights"] = str(tmp_path / "efficientnet_b0.ra_in1k.safetensors")
    (tmp_path / "efficientnet_b0.ra_in1k.safetensors").write_bytes(b"w" * 64)
    (tmp_path / "request.json").write_text(json.dumps(request), encoding="utf-8")
    code = runner.run(str(tmp_path / "request.json"), str(tmp_path / "result.json"), str(tmp_path / "events.jsonl"))
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert code == 1 and result["status"] == "failed" and "safetensors" in result["error"]


# --- the lock ------------------------------------------------------------------------------------------------------------------------


LOCK = ROOT / "runners" / "timm" / "requirements.lock"
WORKER_PACKAGES = {"torch", "torchvision", "numpy", "pillow", "pil", "pyyaml", "yaml", "rfdetr", "huggingface-hub", "opencv-python",
                   "opencv-python-headless", "ultralytics"}


@pytest.mark.skipif(not LOCK.exists(), reason="the lock is generated with scripts/make_timm_lock.py")
def test_the_lock_hashes_every_line_and_holds_nothing_the_worker_already_provides():
    text = LOCK.read_text(encoding="utf-8")
    entries = [e for e in re.split(r"\n(?=[A-Za-z0-9_.-]+==)", text) if "==" in e]
    assert entries
    for entry in entries:
        assert "--hash=sha256:" in entry, entry.splitlines()[0]
    names = {re.match(r"[A-Za-z0-9_.-]+", entry).group(0).lower().replace("_", "-") for entry in entries}
    assert not names & WORKER_PACKAGES, sorted(names & WORKER_PACKAGES)
    assert not any(n.startswith("opencv") or n.startswith("huggingface") for n in names)
    assert "timm" in names and "safetensors" in names


def test_requirements_in_asks_only_for_timm_and_safetensors():
    text = (ROOT / "runners" / "timm" / "requirements.in").read_text(encoding="utf-8")
    pinned = [line.split("==")[0].strip().lower() for line in text.splitlines() if line and line[0] not in "#"]
    assert sorted(pinned) == ["safetensors", "timm"]
    assert not re.search(r"^\s*huggingface[-_]hub", text, re.IGNORECASE | re.MULTILINE)


# --- the model, with the real timm -------------------------------------------------------------------------------------------------


def _have_timm() -> bool:
    from importlib.util import find_spec

    try:
        return all(find_spec(name) is not None for name in ("timm", "torch", "safetensors"))
    except (ImportError, ValueError):
        return False


@pytest.mark.skipif(not _have_timm(), reason="timm, torch and safetensors are not in this environment")
def test_the_model_is_built_from_the_local_safetensors_file_and_nothing_reaches_the_network(tmp_path, monkeypatch):
    import urllib.request

    import safetensors.torch
    import timm
    import torch

    weights = tmp_path / "efficientnet_b0.ra_in1k.safetensors"
    # the real checkpoints carry a 1000-class head, so the loader has to reset it to the request's class count
    safetensors.torch.save_file(timm.create_model("efficientnet_b0", pretrained=False, num_classes=1000).state_dict(), str(weights))

    loaded: list = []
    real_load = torch.load
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: loaded.append(kwargs.get("weights_only")) or real_load(*args, **kwargs))

    def no_network(*args, **kwargs):
        raise AssertionError("the runner reached the network")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    try:
        import huggingface_hub

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", no_network)
    except ImportError:
        pass

    model = runner.build_model("efficientnet_b0", 3, 224, weights)
    assert model.get_classifier().out_features == 3  # timm reset the 1000-class head of the file to the request's class count
    assert loaded == []  # a safetensors file is read with safetensors, never with torch.load
    transform = runner.make_transform(224, model.pretrained_cfg["mean"], model.pretrained_cfg["std"], runner.transform_options("light", True))
    from PIL import Image

    assert transform(Image.new("RGB", (64, 64))).shape == (3, 224, 224)
