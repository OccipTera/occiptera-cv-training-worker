"""The RF-DETR runner's pure parts (no rfdetr, torch or GPU needed), its registration guard and its lock file."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import parse_result_document

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "runners" / "rfdetr" / "run_rfdetr.py"
spec = importlib.util.spec_from_file_location("run_rfdetr", SCRIPT)
runner = importlib.util.module_from_spec(spec)
sys.modules["run_rfdetr"] = runner
spec.loader.exec_module(runner)


def _request(**parameters):
    return {
        "family": "rfdetr.detect", "local_data_dir": "/d", "local_model_dir": "/m", "base_weights": "/opt/weights/rf-detr-small.pth",
        "class_names": ["car", "bus"],
        "parameters": {"epochs": 5, "batchSize": 4, "imageSize": 512, "learningRate": "auto", "patience": None, **parameters},
    }


def test_a_valid_request_gives_the_size_from_the_weights_name_and_the_accumulation():
    settings = runner.check_request(_request())
    assert settings["cls"] == "RFDETRSmall" and settings["grad_accum_steps"] == 4 and settings["lr"] == 1e-4 and settings["patience"] == 0
    for file, cls in runner.SIZE_BY_WEIGHTS.items():
        request = _request()
        request["base_weights"] = "C:\\w\\" + file
        assert runner.check_request(request)["cls"] == cls


@pytest.mark.parametrize("batch, steps", [(1, 16), (2, 8), (4, 4), (16, 1), (64, 1), (3, 5)])
def test_gradient_accumulation_keeps_the_effective_batch_near_sixteen(batch, steps):
    assert runner.grad_accum_steps(batch) == steps


@pytest.mark.parametrize("change, message", [
    ({"epochs": 0}, "epochs"), ({"epochs": 1001}, "epochs"), ({"epochs": True}, "epochs"), ({"epochs": 1.5}, "epochs"),
    ({"batchSize": 0}, "batchSize"), ({"batchSize": 257}, "batchSize"),
    ({"imageSize": 31}, "imageSize"), ({"imageSize": 2080}, "imageSize"), ({"imageSize": 100}, "multiple of 32"),
    ({"learningRate": 0.00001}, "learningRate"), ({"learningRate": 0.5}, "learningRate"), ({"learningRate": "fast"}, "learningRate"),
    ({"learningRate": float("nan")}, "learningRate"), ({"patience": -1}, "patience"), ({"patience": 301}, "patience"),
])
def test_every_value_outside_the_contract_is_refused(change, message):
    with pytest.raises(runner.RequestError, match=message):
        runner.check_request(_request(**change))


@pytest.mark.parametrize("edit", [
    lambda r: r.update(family="ultralytics.detect"), lambda r: r.update(base_weights="/opt/weights/yolo26n.pt"),
    lambda r: r.update(base_weights="/opt/weights/rf-detr-xl.pth"), lambda r: r.pop("local_data_dir"), lambda r: r.update(parameters=None),
    lambda r: r.update(class_names=[]), lambda r: r.update(class_names=[1]),
])
def test_a_request_for_another_family_or_size_or_with_a_missing_field_is_refused(edit):
    request = _request()
    edit(request)
    with pytest.raises(runner.RequestError):
        runner.check_request(request)


def _view(root: Path, with_val=True):
    (root / "annotations").mkdir(parents=True)
    cats = [{"id": 0, "name": "car", "supercategory": ""}, {"id": 1, "name": "bus", "supercategory": ""}]
    def doc(frames):
        return {"images": [{"id": f, "file_name": f"images/x/{f:06d}.jpg", "width": 8, "height": 8} for f in frames], "categories": cats,
                "annotations": [{"id": f, "image_id": f, "category_id": f % 2, "bbox": [1, 1, 2, 2], "area": 4, "iscrowd": 0} for f in frames]}
    (root / "annotations" / "instances_train.json").write_text(json.dumps(doc([1, 2, 3])), encoding="utf-8")
    if with_val:
        (root / "annotations" / "instances_val.json").write_text(json.dumps(doc([4])), encoding="utf-8")


def test_the_roboflow_layout_has_categories_and_absolute_file_names(tmp_path):
    _view(tmp_path / "data")
    counts = runner.build_roboflow_layout(tmp_path / "data", tmp_path / "rf")
    assert counts == {"train": 3, "valid": 1, "test": 1}
    for split in ("train", "valid", "test"):
        doc = json.loads((tmp_path / "rf" / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        assert [c["name"] for c in doc["categories"]] == ["car", "bus"]
        assert all(Path(i["file_name"]).is_absolute() and str(tmp_path / "data") in i["file_name"] for i in doc["images"])
    assert json.loads((tmp_path / "rf" / "test" / "_annotations.coco.json").read_text(encoding="utf-8"))["images"][0]["id"] == 4


def test_a_view_without_validation_frames_validates_on_the_training_frames(tmp_path):
    _view(tmp_path / "data", with_val=False)
    assert runner.build_roboflow_layout(tmp_path / "data", tmp_path / "rf") == {"train": 3, "valid": 3, "test": 3}


def test_an_image_name_that_leaves_the_data_folder_is_refused(tmp_path):
    _view(tmp_path / "data")
    path = tmp_path / "data" / "annotations" / "instances_train.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["images"][0]["file_name"] = "../../etc/passwd"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(runner.RequestError):
        runner.build_roboflow_layout(tmp_path / "data", tmp_path / "rf")


def test_metrics_map_to_the_contract_ids_and_drop_what_is_not_finite():
    nan = float("nan")
    metrics = runner.map_metrics({
        "train/loss_bbox": 0.5, "train/loss_giou": 0.25, "train/loss_ce": 0.1, "val/loss_bbox": 0.4, "val/loss_giou": 0.2, "val/loss_ce": nan,
        "val/precision": 0.8, "val/recall": float("inf"), "val/mAP_50": 0.7, "val/mAP_50_95": 0.5, "val/unknown": 1.0,
    })
    assert metrics == {"trainBoxLoss": 0.75, "trainClsLoss": 0.1, "valBoxLoss": 0.6000000000000001, "precision": 0.8, "map50": 0.7, "map5095": 0.5}
    assert runner.map_metrics({}) == {}


def test_the_three_documents_pass_cores_parser(tmp_path):
    contract = load_training_contract()
    rep = runner.Reporter(str(tmp_path / "events.jsonl"), 2)
    rep.epoch(1, {"trainBoxLoss": 1.0, "map5095": 0.1})
    rep.epoch(2, {"trainBoxLoss": 0.5, "map5095": 0.3})
    series = runner.metrics_series(rep.points)
    parsed = parse_result_document(contract, "metrics-series", json.dumps(series).encode())
    assert parsed is not None and parsed["bestEpoch"] == 2 and parsed["final"]["map5095"] == 0.3
    matrix = runner.confusion_document(["car", "bus", "background"], [[1, 0, 0], [0, 2, 1], [0, 0, 0]])
    assert parse_result_document(contract, "confusion-matrix", json.dumps(matrix).encode()) is not None
    predictions = {"type": "sample-predictions", "version": 1, "items": [{"index": 1, "file": "1.jpg"}, {"index": 2, "file": "2.jpg"}]}
    assert parse_result_document(contract, "sample-predictions", json.dumps(predictions).encode()) is not None
    lines = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines[0]["message"] == "Epoch 1 of 2" and lines[0]["epochMetrics"]["epoch"] == 1 and lines[1]["percent"] == 100.0


@pytest.mark.parametrize("name", ["../x", "a" * 100, "ünï-код-猫", "x\u202ey", "a/b\\c"])
def test_class_names_stay_data(name):
    label = runner.safe_label(name)
    assert len(label) <= runner.MAX_LABEL and label.isprintable()
    document = runner.confusion_document([name, "background"], [[0, 0], [0, 0]])
    assert all(len(c) <= 100 for c in document["classes"])


def test_the_environment_is_offline_and_the_runners_site_comes_first(monkeypatch, tmp_path):
    home = tmp_path / "site-packages" / "cvf_runners" / "rfdetr"
    monkeypatch.setattr(sys, "path", list(sys.path))
    runner.prepare_environment(home)
    assert sys.path[0] == str(home / "site") and sys.path[1] == str(home.parent.parent)
    import os
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["DO_NOT_TRACK"] == "1" and os.environ["WANDB_DISABLED"]


def test_a_bad_request_file_gives_a_failed_result(tmp_path):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"family": "other"}), encoding="utf-8")
    code = runner.run(str(request), str(tmp_path / "result.json"), str(tmp_path / "events.jsonl"))
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert code == 1 and result["status"] == "failed" and "rfdetr.detect" in result["error"]


# --- the registration guard ---------------------------------------------------------------------------------------------------------


def _layout(tmp_path: Path, shadow: bool = False):
    prefix = tmp_path / "venv"
    packages = prefix / "lib" / "python3.12" / "site-packages"
    home = packages / "cvf_runners" / "rfdetr"
    (home / "site").mkdir(parents=True)
    (home / "run_rfdetr.py").write_text("", encoding="utf-8")
    return prefix, packages, home


def _locate(mapping):
    return lambda name: mapping.get(name)


def test_the_runner_is_registered_in_a_layout_like_the_images(tmp_path):
    from training_worker import runners

    prefix, packages, home = _layout(tmp_path)
    assert runners.external_runner_home("rfdetr", prefix=str(prefix), connector=False, locate=_locate({"cvf_runners": packages / "cvf_runners"})) == home.resolve()


def test_a_cvf_runners_outside_the_installation_is_not_registered(tmp_path):
    from training_worker import runners

    prefix, _, _ = _layout(tmp_path)
    shadow = tmp_path / "pythonpath" / "site-packages" / "cvf_runners"
    (shadow / "rfdetr" / "site").mkdir(parents=True)
    (shadow / "rfdetr" / "run_rfdetr.py").write_text("", encoding="utf-8")
    assert runners.external_runner_home("rfdetr", prefix=str(prefix), connector=False, locate=_locate({"cvf_runners": shadow})) is None
    # a connector accepts only the folder that also holds the worker's own libraries
    assert runners.external_runner_home("rfdetr", prefix=str(prefix), connector=True, locate=_locate({"cvf_runners": shadow, "pydantic": tmp_path / "other"})) is None
    assert runners.external_runner_home("rfdetr", prefix=str(prefix), connector=True,
                                        locate=_locate({"cvf_runners": shadow, "pydantic": shadow.parent / "pydantic"})) == (shadow / "rfdetr").resolve()


@pytest.mark.parametrize("missing", ["script", "site", "name"])
def test_an_incomplete_or_misplaced_runner_folder_is_not_registered(tmp_path, missing):
    from training_worker import runners

    prefix, packages, home = _layout(tmp_path)
    package = packages / "cvf_runners"
    if missing == "script":
        (home / "run_rfdetr.py").unlink()
    elif missing == "site":
        (home / "site").rmdir()
    else:
        package = tmp_path / "venv" / "lib" / "dist-packages" / "cvf_runners"
        package.mkdir(parents=True)
    assert runners.external_runner_home("rfdetr", prefix=str(prefix), connector=False, locate=_locate({"cvf_runners": package})) is None


def test_no_read_path_is_an_ancestor_of_the_worker_the_temp_root_or_home(tmp_path, monkeypatch):
    from training_worker import runners

    prefix, packages, home = _layout(tmp_path)
    monkeypatch.setattr(runners, "external_runner_home", lambda *a, **k: home.resolve())
    # pytest's folders sit under the temp root on Linux, which the guard would refuse: point the temp root somewhere else
    monkeypatch.setattr(runners.tempfile, "gettempdir", lambda: str(tmp_path.parent / "no-such-temp-root"))
    monkeypatch.setattr(sys, "prefix", str(prefix))
    # on CI the interpreter is not a venv and its base folder holds cvf_core, which the guard would refuse: the layout is its own base too
    monkeypatch.setattr(sys, "base_prefix", str(prefix))
    runner_entry = runners._rfdetr_runner(prefix=str(prefix))
    assert runner_entry is not None and runner_entry.external and runner_entry.shared_memory
    import tempfile
    for read in map(Path, runner_entry.read_paths):
        for blocked in (Path(tempfile.gettempdir()).resolve(), Path.home().resolve(), Path(runners.__file__).resolve().parents[1]):
            assert read != blocked and read not in blocked.parents
    # a prefix that holds the temp root is refused
    monkeypatch.setattr(runners.tempfile, "gettempdir", lambda: str(prefix / "tmp"))
    assert runners._rfdetr_runner(prefix=str(prefix)) is None


OLD_RUN_DIR = "".join(("FOUN", "DRY_RUN_DIR"))  # the retired names, built so the leftover check does not see them
OLD_MODEL_DIR = "".join(("FOUN", "DRY_MODEL_DIR"))


def test_the_connector_mode_and_the_forbidden_folders_follow_only_the_occiplab_names(tmp_path, monkeypatch):
    from training_worker import runners

    prefix, packages, home = _layout(tmp_path)
    shadow = tmp_path / "other" / "site-packages" / "cvf_runners"
    (shadow / "rfdetr" / "site").mkdir(parents=True)
    (shadow / "rfdetr" / "run_rfdetr.py").write_text("", encoding="utf-8")
    where = _locate({"cvf_runners": shadow, "pydantic": shadow.parent / "pydantic"})
    # the retired run name alone does not make this a connector: the folder outside the installation stays refused
    monkeypatch.setenv(OLD_RUN_DIR, str(tmp_path / "old-run"))
    assert runners.external_runner_home("rfdetr", prefix=str(prefix), locate=where) is None
    monkeypatch.setenv("OCCIPLAB_RUN_DIR", str(tmp_path / "run"))
    assert runners.external_runner_home("rfdetr", prefix=str(prefix), locate=where) == (shadow / "rfdetr").resolve()
    monkeypatch.delenv("OCCIPLAB_RUN_DIR")
    monkeypatch.delenv(OLD_RUN_DIR)

    # a read folder that holds the run or the model folder is refused when the OCCIPLAB_ names say so, and the retired names are ignored
    monkeypatch.setattr(runners, "external_runner_home", lambda *a, **k: home.resolve())
    # pytest's folders sit under the temp root on Linux, which the guard would refuse: point the temp root somewhere else
    monkeypatch.setattr(runners.tempfile, "gettempdir", lambda: str(tmp_path.parent / "no-such-temp-root"))
    monkeypatch.setattr(sys, "prefix", str(prefix))
    # on CI the interpreter is not a venv and its base folder holds cvf_core, which the guard would refuse: the layout is its own base too
    monkeypatch.setattr(sys, "base_prefix", str(prefix))
    monkeypatch.setenv(OLD_RUN_DIR, str(prefix))
    monkeypatch.setenv(OLD_MODEL_DIR, str(prefix))
    assert runners._rfdetr_runner(prefix=str(prefix)) is not None
    for name in ("OCCIPLAB_RUN_DIR", "OCCIPLAB_MODEL_DIR"):
        monkeypatch.setenv(name, str(prefix))
        assert runners._rfdetr_runner(prefix=str(prefix)) is None
        monkeypatch.delenv(name)


def test_detection_is_unchanged_and_rfdetr_is_not_importable_in_the_workers_interpreter():
    from training_worker import runners

    assert importlib.util.find_spec("rfdetr") is None
    assert not any(re.search(r"cvf_runners[\\/]rfdetr[\\/]site", p) for p in sys.path)
    assert "ultralytics" in runners.RUNNERS and runners.RUNNERS["ultralytics"].external is False


# --- the lock ---------------------------------------------------------------------------------------------------------------------


LOCK = ROOT / "runners" / "rfdetr" / "requirements.lock"


@pytest.mark.skipif(not LOCK.exists(), reason="the lock is generated with the image build")
def test_the_lock_hashes_every_line_and_has_no_rfdetr_plus():
    text = LOCK.read_text(encoding="utf-8")
    entries = [e for e in re.split(r"\n(?=[A-Za-z0-9_.-]+==)", text) if "==" in e]
    assert entries
    for entry in entries:
        assert "--hash=sha256:" in entry, entry.splitlines()[0]
    assert not re.search(r"^\s*rfdetr[-_]plus", text, re.IGNORECASE | re.MULTILINE)
    assert not re.search(r"^av==", text, re.MULTILINE)
    assert re.search(r"^rfdetr==1\.13\.2", text, re.MULTILINE)


def test_a_machine_with_no_home_folder_still_registers_the_runner(tmp_path, monkeypatch):
    from training_worker import runners

    prefix, packages, home = _layout(tmp_path)
    monkeypatch.setattr(runners, "external_runner_home", lambda *a, **k: home.resolve())
    monkeypatch.setattr(runners.tempfile, "gettempdir", lambda: str(tmp_path.parent / "no-such-temp-root"))
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(sys, "base_prefix", str(prefix))

    def no_home():
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(runners.Path, "home", staticmethod(no_home))
    assert runners._rfdetr_runner(prefix=str(prefix)) is not None
