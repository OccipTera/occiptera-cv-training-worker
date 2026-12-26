"""The predict runner script: its pure parts (no torch needed), its refusals, and a real run of the baked YOLO26 weights.

The real runs are marked ``slow`` (the default run deselects them) and skip when torch, Ultralytics or the weights are missing. Point
``CVF_TEST_WEIGHTS`` at a folder holding ``yolo26n.pt`` (the image has it in ``/opt/weights``). The same runner in the real sandbox, with a
hostile weights file, is ``test_predict_sandbox_linux.py``; the handler's scores against Ultralytics' own validation are in
``test_predict_parity.py``.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from predict_support import SCRIPT, stack_missing, weights_dir

spec = importlib.util.spec_from_file_location("run_predict", SCRIPT)
runner = importlib.util.module_from_spec(spec)
sys.modules["run_predict"] = runner
spec.loader.exec_module(runner)


def _request(tmp_path: Path, **changes) -> dict:
    request = {
        "protocol": 1, "mode": "predict", "predictor": "ultralytics", "task": "detect", "weights": str(tmp_path / "best.pt"),
        "image_dir": str(tmp_path / "images"), "images": ["000001.jpg", "000002.jpg"], "image_size": 640, "confidence": 0.001, "iou": 0.7,
        "max_detections": 100, "device": "auto", "batch": 16, "model_dir": str(tmp_path / "model-out"), "home_dir": str(tmp_path / "home"),
    }
    request.update(changes)
    return request


def _write(tmp_path: Path, request: dict) -> str:
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    return str(path)


# -- self-containment ---------------------------------------------------------------------------------------------------------------


def test_the_script_imports_nothing_of_the_worker_or_core():
    source = SCRIPT.read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"training_worker", "cvf_core", "occiplab_api"}
    assert imported <= {"__future__", "json", "math", "os", "sys", "warnings", "pathlib", "numpy", "PIL", "ultralytics", "torch", "cv2"}
    assert "os.environ[" not in source.replace("os.environ.update", "")  # it reads no setting, only sets its own


def test_the_script_has_no_site_folder_and_no_sibling_module():
    assert sorted(p.name for p in SCRIPT.parent.iterdir() if p.name != "__pycache__") == ["run_predict.py"]


def test_the_runner_is_registered_under_one_fixed_id():
    from training_worker.runners import PREDICT_RUNNER_ID

    assert PREDICT_RUNNER_ID == "predict"


# -- the request -----------------------------------------------------------------------------------------------------------------------


def test_a_request_the_adapter_builds_is_accepted(tmp_path):
    from cvf_core.domain.predictions import predict_request

    built = predict_request(
        predictor="ultralytics", task="detect", weights="w.pt", image_dir="i", images=["000001.jpg"], image_size=640, confidence=0.001, iou=0.7,
        max_detections=100,
    )
    built.update({"model_dir": str(tmp_path / "m"), "home_dir": str(tmp_path / "h")})
    assert runner.read_request(_write(tmp_path, built))["images"] == ["000001.jpg"]
    assert runner.read_request(_write(tmp_path, _request(tmp_path)))["image_size"] == 640


@pytest.mark.parametrize("change", [
    {"protocol": 2}, {"mode": "export"}, {"predictor": "torch"}, {"task": "segment"}, {"image_size": 31}, {"image_size": True},
    {"confidence": 2}, {"confidence": float("nan")}, {"iou": -0.1}, {"max_detections": 0}, {"max_detections": 301}, {"batch": 0}, {"device": "cuda:1"},
    {"images": []}, {"images": "a.jpg"}, {"images": ["../x.jpg"]}, {"images": ["a/b.jpg"]}, {"images": ["a\\b.jpg"]}, {"images": ["a.jpg", "a.jpg"]},
    {"images": [""]}, {"images": [".."]}, {"images": [3]}, {"weights": ""}, {"image_dir": None}, {"model_dir": "x\x00"}, {"home_dir": 3},
], ids=repr)
def test_a_request_that_is_not_exactly_what_the_worker_builds_is_refused(tmp_path, change):
    with pytest.raises((runner.PredictError, ValueError)):
        runner.read_request(_write(tmp_path, _request(tmp_path, **change)))


def test_a_request_file_that_is_a_link_or_too_big_or_not_an_object_is_refused(tmp_path):
    path = _write(tmp_path, _request(tmp_path))
    big = tmp_path / "big.json"
    big.write_bytes(b" " * (runner.MAX_REQUEST_BYTES + 1))
    (tmp_path / "list.json").write_text("[]", encoding="utf-8")
    for refused in (str(big), str(tmp_path / "list.json")):
        with pytest.raises(runner.PredictError):
            runner.read_request(refused)
    link = tmp_path / "link.json"
    try:
        link.symlink_to(path)
    except OSError:
        return  # no symbolic links on this machine
    with pytest.raises(runner.PredictError):
        runner.read_request(str(link))


# -- the detections ----------------------------------------------------------------------------------------------------------------------


class _Boxes:
    def __init__(self, rows):
        self._rows = rows
        self.cls = SimpleNamespace(tolist=lambda: [r[0] for r in rows])
        self.conf = SimpleNamespace(tolist=lambda: [r[1] for r in rows])
        self.xyxy = SimpleNamespace(tolist=lambda: [list(r[2]) for r in rows])

    def __len__(self):
        return len(self._rows)


def _result(*rows):
    return SimpleNamespace(boxes=_Boxes(list(rows)))


def test_boxes_are_normalised_to_the_picture_and_rounded_to_four_decimals():
    found = runner.detections_of(_result((1, 0.123456, (10.0, 20.0, 110.0, 70.0))), 200, 100, 3, 100)
    assert found == [{"classId": 1, "confidence": 0.1235, "box": [0.05, 0.2, 0.55, 0.7]}]


def test_a_box_past_the_picture_is_clamped_and_one_with_no_area_is_left_out():
    found = runner.detections_of(_result((0, 0.5, (-5.0, -5.0, 250.0, 120.0)), (0, 0.5, (10.0, 10.0, 10.00001, 50.0))), 200, 100, 1, 100)
    assert found == [{"classId": 0, "confidence": 0.5, "box": [0.0, 0.0, 1.0, 1.0]}]


def test_no_boxes_is_an_empty_list_and_the_limit_is_kept():
    assert runner.detections_of(_result(), 10, 10, 1, 5) == [] and runner.detections_of(SimpleNamespace(boxes=None), 10, 10, 1, 5) == []
    many = [(0, 0.5, (i, 0.0, i + 1.0, 5.0)) for i in range(8)]
    assert len(runner.detections_of(_result(*many), 100, 10, 1, 5)) == 5


@pytest.mark.parametrize("row", [(5, 0.5, (0, 0, 5, 5)), (-1, 0.5, (0, 0, 5, 5)), (0, float("nan"), (0, 0, 5, 5)), (0, 0.5, (0, 0, float("inf"), 5))], ids=repr)
def test_a_class_without_a_name_or_a_number_that_is_not_finite_is_an_error(row):
    with pytest.raises(runner.PredictError):
        runner.detections_of(_result(row), 10, 10, 2, 100)


def test_names_must_be_ids_zero_to_n_minus_one_in_text():
    assert runner.model_names(SimpleNamespace(names={0: "car", 1: "clip"})) == ["car", "clip"]
    for names in ({1: "car"}, {0: "car", 2: "clip"}, {0: ""}, {0: 3}, {}, ["car"], None):
        with pytest.raises(runner.PredictError):
            runner.model_names(SimpleNamespace(names=names))


def test_a_picture_must_be_a_plain_jpeg_or_png_file_inside_the_folder(tmp_path):
    pytest.importorskip("PIL")
    import numpy as np
    from PIL import Image

    folder = tmp_path / "images"
    folder.mkdir()
    Image.fromarray(np.zeros((6, 8, 3), dtype=np.uint8)).save(folder / "a.jpg")
    Image.fromarray(np.zeros((6, 8, 3), dtype=np.uint8)).save(folder / "b.bmp")
    (folder / "c.jpg").write_bytes(b"not a picture")
    array = runner.load_picture(folder, "a.jpg")
    assert array.shape == (6, 8, 3) and array.dtype == np.uint8
    for name in ("b.bmp", "c.jpg", "missing.jpg", "../a.jpg", ".."):
        with pytest.raises((runner.PredictError, OSError, ValueError)):
            runner.load_picture(folder, name)
    assert runner.load_picture(folder, "a.jpg", ) is not None
    big = Image.new("RGB", (1, 1))
    big.save(folder / "d.png")
    runner.MAX_PIXELS, kept = 0, runner.MAX_PIXELS
    try:
        with pytest.raises(runner.PredictError):
            runner.load_picture(folder, "d.png")
    finally:
        runner.MAX_PIXELS = kept


def test_main_reports_a_refused_request_in_the_result_file(tmp_path):
    (tmp_path / "request.json").write_text("{}", encoding="utf-8")
    (tmp_path / "result.json").write_text("", encoding="utf-8")
    code = runner.main(["run_predict.py", str(tmp_path / "request.json"), str(tmp_path / "result.json"), str(tmp_path / "events.jsonl")])
    document = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert code == 1 and document["status"] == "failed" and "predict request" in document["error"]
    assert runner.main(["run_predict.py"]) == 2


def test_a_result_with_a_nan_is_never_written(tmp_path):
    with pytest.raises(ValueError):
        runner.write_result(str(tmp_path / "result.json"), {"v": float("nan")})


# -- a real run (slow) -------------------------------------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.skipif(stack_missing() is not None, reason=stack_missing() or "")
def test_the_real_runner_writes_one_line_per_picture_that_core_reads(tmp_path):
    import subprocess

    import numpy as np
    from PIL import Image

    from cvf_core.domain.predictions import read_prediction_file

    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(3)
    names = []
    for index in range(3):
        name = f"{index:06d}.jpg"
        Image.fromarray(rng.integers(0, 256, (240 + 20 * index, 320, 3), dtype=np.uint8)).save(images / name)
        names.append(name)
    work = tmp_path / "runner"
    for folder in ("model-out", "home"):
        (work / folder).mkdir(parents=True)
    weights = weights_dir() / "yolo26n.pt"
    request = _request(tmp_path, weights=str(weights), image_dir=str(images), images=names, model_dir=str(work / "model-out"), home_dir=str(work / "home"), batch=2)
    request_file = _write(tmp_path, request)
    done = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), request_file, str(work / "result.json"), str(work / "events.jsonl")], capture_output=True, text=True, timeout=600,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads((work / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "completed" and result["metrics"] == {"classCount": 80, "images": 3} and result["device"] in ("cpu", "cuda:0")
    names_found = json.loads((work / "model-out" / "names.json").read_text(encoding="utf-8"))["names"]
    assert len(names_found) == 80 and names_found[0] == "person"
    found = read_prediction_file(work / "model-out" / "predictions.jsonl", names, 80, 100)
    assert found is not None and sorted(found) == names
    assert [(found[n]["width"], found[n]["height"]) for n in names] == [(320, 240), (320, 260), (320, 280)]
    events = [json.loads(line) for line in (work / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[-1]["percent"] == 99.0 and {e["message"] for e in events} == {"predicting"}


def test_self_check_without_a_home(tmp_path):
    """Sandboxed on Windows the run has no home folder; the self-check must still import Ultralytics (#637)."""
    import os
    import subprocess

    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name in ("cv2", "numpy", "PIL"):
        (stubs / f"{name}.py").write_text("")
    (stubs / "torch.py").write_text("__version__ = '0'\n")
    (stubs / "ultralytics.py").write_text(
        "import os\n"
        "if not os.environ.get('YOLO_CONFIG_DIR'):\n    raise RuntimeError('Could not determine home directory.')\n"
        "__version__ = '0'\n"
    )
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    env = {"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"), "TEMP": str(tmp), "PYTHONPATH": str(stubs)}
    done = subprocess.run([sys.executable, str(SCRIPT), "--self-check"], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["ultralytics"] == "0"
