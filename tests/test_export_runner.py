"""The export runner script: its pure parts (no torch needed), its refusals, and a real export of the baked YOLO26 weights.

The real exports are marked ``slow`` (the default run deselects them) and skip when torch, Ultralytics, onnx, onnxruntime or the weights
are missing. Point ``CVF_TEST_WEIGHTS`` at a folder holding ``yolo26n.pt`` and ``yolo26n-seg.pt`` (the image has them in ``/opt/weights``).
They start the runner as a plain child process; the same runner in the real sandbox is ``test_export_sandbox_linux.py``.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "runners" / "export" / "run_export.py"
spec = importlib.util.spec_from_file_location("run_export", SCRIPT)
runner = importlib.util.module_from_spec(spec)
sys.modules["run_export"] = runner
spec.loader.exec_module(runner)


def _request(tmp_path: Path, **changes) -> dict:
    request = {
        "protocol": 1, "exporter": "ultralytics", "format": "onnx", "task": "detect", "weights": str(tmp_path / "best.pt"), "samples": [],
        "image_size": 640, "arguments": runner._arguments(640), "outputs": ["output0"], "model_dir": str(tmp_path / "model-out"),
        "home_dir": str(tmp_path / "home"), "run_id": "train-1", "weights_sha256": "a" * 64, "licence": "AGPL-3.0",
    }
    request.update(changes)
    return request


def _write(tmp_path: Path, request: dict) -> str:
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    return str(path)


# -- self-containment ---------------------------------------------------------------------------------------------------------------


def test_the_script_imports_nothing_of_the_worker_or_core():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"training_worker", "cvf_core", "occiplab_api"}
    assert imported <= {
        "__future__", "json", "math", "os", "shutil", "sys", "warnings", "pathlib", "numpy", "PIL", "ultralytics", "onnx", "onnxruntime",
        "torch", "cv2",
    }
    assert "os.environ[" not in SCRIPT.read_text(encoding="utf-8").replace("os.environ.update", "")  # it reads no setting, only sets its own


def test_the_script_has_no_site_folder_and_no_sibling_module():
    assert sorted(p.name for p in SCRIPT.parent.iterdir() if p.name != "__pycache__") == ["run_export.py"]


# -- the request ---------------------------------------------------------------------------------------------------------------------


def test_a_request_the_worker_builds_is_accepted(tmp_path):
    assert runner.read_request(_write(tmp_path, _request(tmp_path)))["image_size"] == 640
    seg = _request(tmp_path, task="segment", outputs=["output0", "output1"])
    assert runner.read_request(_write(tmp_path, seg))["task"] == "segment"


@pytest.mark.parametrize("change", [
    {"protocol": 2}, {"exporter": "torch"}, {"format": "tflite"}, {"task": "obb"}, {"task": "classify"}, {"image_size": 31},
    {"image_size": 100}, {"image_size": 4096}, {"image_size": True}, {"image_size": "640"},
    {"arguments": {**runner._arguments(640), "half": True}}, {"arguments": {**runner._arguments(640), "dynamic": True}},
    {"arguments": {**runner._arguments(640), "device": "cuda"}}, {"arguments": {**runner._arguments(640), "nms": True}},
    {"arguments": {**runner._arguments(640), "quantize": 8}}, {"arguments": {**runner._arguments(320)}},
    {"outputs": ["output1"]}, {"outputs": ["output0", "output1"]}, {"samples": "no"}, {"samples": ["a"] * 9}, {"samples": [3]},
    {"weights": ""}, {"weights": "a\x00b"}, {"weights": "x" * 2000}, {"home_dir": None}, {"run_id": ""}, {"licence": 5},
])
def test_a_request_that_is_not_exactly_what_the_worker_builds_is_refused(tmp_path, change):
    with pytest.raises(runner.ExportError):
        runner.read_request(_write(tmp_path, _request(tmp_path, **change)))


def test_a_request_that_is_not_an_object_or_has_a_nan_is_refused(tmp_path):
    for text in ("[]", '"x"', '{"image_size": NaN}'):
        (tmp_path / "request.json").write_text(text, encoding="utf-8")
        with pytest.raises((runner.ExportError, ValueError)):
            runner.read_request(str(tmp_path / "request.json"))


def test_the_export_arguments_are_raw_outputs_at_a_fixed_size_in_fp32_on_the_cpu():
    assert runner._arguments(320) == {"imgsz": 320, "dynamic": False, "half": False, "simplify": False, "nms": None, "device": "cpu"}


# -- the samples -------------------------------------------------------------------------------------------------------------------


def _png(path: Path, width: int, height: int) -> None:
    """A valid PNG of one grey colour, written by hand so a huge picture costs a few kilobytes."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    row = b"\x00" + b"\x80" * width
    pixels = zlib.compress(row * height, 9)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)) + chunk(b"IDAT", pixels) + chunk(b"IEND", b""))


def test_a_stored_png_and_jpeg_are_read(tmp_path):
    pytest.importorskip("numpy")
    from PIL import Image

    _png(tmp_path / "a.png", 40, 30)
    Image.new("RGB", (50, 20), (200, 10, 10)).save(tmp_path / "b.jpg")
    a, b = runner.load_sample(str(tmp_path / "a.png")), runner.load_sample(str(tmp_path / "b.jpg"))
    assert a.shape == (30, 40, 3) and b.shape == (20, 50, 3) and a.dtype.name == "uint8"


def test_samples_that_are_not_acceptable_are_left_out(tmp_path):
    pytest.importorskip("numpy")
    from PIL import Image

    Image.new("RGB", (8, 8)).save(tmp_path / "x.gif", format="GIF")
    (tmp_path / "text.jpg").write_text("not a picture", encoding="utf-8")
    (tmp_path / "empty.png").write_bytes(b"")
    good = tmp_path / "good.png"
    _png(good, 16, 16)
    truncated = tmp_path / "cut.png"
    truncated.write_bytes(good.read_bytes()[: len(good.read_bytes()) // 2])
    for name in ("x.gif", "text.jpg", "empty.png", "cut.png", "missing.png"):
        assert runner.load_sample(str(tmp_path / name)) is None, name
    assert runner.load_sample(str(good)) is not None


def test_a_decompression_bomb_is_skipped_before_it_is_decoded(tmp_path):
    pytest.importorskip("numpy")
    bomb = tmp_path / "bomb.png"
    _png(bomb, 6000, 6000)  # 36 million pixels: over the 25 million cap, and a few kilobytes on disk
    assert bomb.stat().st_size < runner.MAX_SAMPLE_BYTES
    assert runner.load_sample(str(bomb)) is None
    huge = tmp_path / "huge.png"
    _png(huge, 40000, 40000)  # beyond what Pillow's own bomb error allows
    assert runner.load_sample(str(huge)) is None


def test_a_file_over_5_mib_is_skipped_even_if_it_is_a_picture(tmp_path):
    pytest.importorskip("numpy")
    from PIL import Image

    big = tmp_path / "big.png"
    Image.new("RGB", (1500, 1500)).save(big)  # tiny when compressed
    with big.open("ab") as stream:
        stream.write(b"\x00" * (6 * 1024 * 1024))
    assert big.stat().st_size > runner.MAX_SAMPLE_BYTES
    assert runner.load_sample(str(big)) is None


def test_a_link_to_a_sample_is_not_followed(tmp_path):
    pytest.importorskip("numpy")
    target = tmp_path / "t.png"
    _png(target, 8, 8)
    try:
        os.symlink(target, tmp_path / "l.png")
    except (OSError, NotImplementedError):
        pytest.skip("this account cannot make a symlink")
    assert runner.load_sample(str(tmp_path / "l.png")) is None


def test_the_generated_samples_are_eight_seeded_pictures_of_different_shapes():
    pytest.importorskip("numpy")
    first, second = runner.generated_samples(), runner.generated_samples()
    assert len(first) == 8 and len({image.shape for image in first}) > 4
    assert all((a == b).all() for a, b in zip(first, second, strict=True))


# -- the comparison ---------------------------------------------------------------------------------------------------------------


def test_the_comparison_allows_atol_plus_rtol_of_the_expected_value():
    np = pytest.importorskip("numpy")
    expected = [np.array([[0.0, 100.0, -50.0]], dtype=np.float32)]
    inside = [np.array([[0.0009, 100.09, -50.0]], dtype=np.float32)]  # 0.09 is within atol + rtol * 100 = 0.101
    outside = [np.array([[0.0021, 100.0, -50.0]], dtype=np.float32)]
    assert runner.compare(expected, inside)[0] is True
    assert runner.compare(expected, outside)[0] is False
    passed, largest = runner.compare(expected, inside)
    assert largest == pytest.approx(0.09, abs=1e-3)


@pytest.mark.parametrize("bad", ["nan", "inf", "shape", "count"])
def test_a_nan_an_infinity_another_shape_or_another_count_never_passes(bad):
    np = pytest.importorskip("numpy")
    expected = [np.ones((1, 4), dtype=np.float32)]
    actual = {
        "nan": [np.array([[1.0, np.nan, 1.0, 1.0]], dtype=np.float32)],
        "inf": [np.array([[1.0, np.inf, 1.0, 1.0]], dtype=np.float32)],
        "shape": [np.ones((1, 5), dtype=np.float32)],
        "count": [np.ones((1, 4), dtype=np.float32)] * 2,
    }[bad]
    assert runner.compare(expected, actual)[0] is False
    assert runner.compare(actual, expected)[0] is False  # on the expected side too


# -- the ONNX file ---------------------------------------------------------------------------------------------------------------------


def _tiny_model(tmp_path: Path, external: bool = False) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    np = pytest.importorskip("numpy")
    weight = numpy_helper.from_array(np.ones((2, 2), dtype=np.float32), "w")
    node = helper.make_node("Add", ["x", "w"], ["y"])
    graph = helper.make_graph(
        [node], "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])], [weight]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    path = tmp_path / "exported.onnx"
    if external:
        onnx.save(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True, location="weights.bin", size_threshold=0)
    else:
        onnx.save(model, str(path))
    return path


def test_the_run_metadata_is_added_and_the_opset_returned(tmp_path):
    onnx = pytest.importorskip("onnx")
    source = _tiny_model(tmp_path)
    final = tmp_path / "model.onnx"
    opset = runner.finish_model(str(source), str(final), _request(tmp_path))
    assert opset == 18
    props = {p.key: p.value for p in onnx.load(str(final)).metadata_props}
    assert props == {"cvf.runId": "train-1", "cvf.weightsSha256": "a" * 64, "cvf.licence": "AGPL-3.0"}


def test_metadata_the_exporter_already_wrote_under_our_keys_is_replaced_not_duplicated(tmp_path):
    onnx = pytest.importorskip("onnx")
    source = _tiny_model(tmp_path)
    model = onnx.load(str(source))
    entry = model.metadata_props.add()
    entry.key, entry.value = "cvf.runId", "someone else"
    onnx.save(model, str(source))
    final = tmp_path / "model.onnx"
    runner.finish_model(str(source), str(final), _request(tmp_path))
    props = [(p.key, p.value) for p in onnx.load(str(final)).metadata_props]
    assert props.count(("cvf.runId", "train-1")) == 1 and not [p for p in props if p[1] == "someone else"]


def test_an_onnx_with_external_data_is_refused(tmp_path):
    pytest.importorskip("onnx")
    source = _tiny_model(tmp_path, external=True)
    assert (tmp_path / "weights.bin").exists()
    with pytest.raises(runner.ExportError, match="external data"):
        runner.finish_model(str(source), str(tmp_path / "model.onnx"), _request(tmp_path))
    assert not (tmp_path / "model.onnx").exists()


def test_external_data_in_a_sub_graph_attribute_is_found(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    np = pytest.importorskip("numpy")
    from onnx import numpy_helper

    inner_const = numpy_helper.from_array(np.ones((2,), dtype=np.float32), "c")
    inner_const.data_location = TensorProto.EXTERNAL
    entry = inner_const.external_data.add()
    entry.key, entry.value = "location", "elsewhere.bin"
    inner = helper.make_graph(
        [helper.make_node("Constant", [], ["o"], value=inner_const)], "inner", [], [helper.make_tensor_value_info("o", TensorProto.FLOAT, [2])]
    )
    cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
    node = helper.make_node("If", ["cond"], ["r"], then_branch=inner, else_branch=inner)
    graph = helper.make_graph([node], "g", [cond], [helper.make_tensor_value_info("r", TensorProto.FLOAT, [2])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    with pytest.raises(runner.ExportError):
        runner.refuse_external_data(model)
    assert onnx is not None


# -- results ------------------------------------------------------------------------------------------------------------------------


def test_a_failure_is_written_as_a_failed_result_and_a_good_run_as_completed(tmp_path):
    runner.write_result(str(tmp_path / "result.json"), {"status": "failed", "error": "x"})
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8")) == {"status": "failed", "error": "x"}
    with pytest.raises(ValueError):
        runner.write_result(str(tmp_path / "result.json"), {"v": float("nan")})  # a NaN is never written


def test_main_reports_a_refused_request_in_the_result_file(tmp_path):
    (tmp_path / "request.json").write_text("{}", encoding="utf-8")
    (tmp_path / "result.json").write_text("", encoding="utf-8")
    code = runner.main(["run_export.py", str(tmp_path / "request.json"), str(tmp_path / "result.json"), str(tmp_path / "events.jsonl")])
    document = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert code == 1 and document["status"] == "failed" and "exporter" in document["error"]
    assert runner.main(["run_export.py"]) == 2


# -- a real export (slow) --------------------------------------------------------------------------------------------------------------


def _weights_dir() -> Path | None:
    for candidate in (os.environ.get("CVF_TEST_WEIGHTS"), "/opt/weights"):
        if candidate and (Path(candidate) / "yolo26n.pt").is_file():
            return Path(candidate)
    return None


def _stack_missing() -> str | None:
    for module in ("torch", "ultralytics", "onnx", "onnxruntime", "numpy", "PIL", "cv2"):
        if importlib.util.find_spec(module) is None:
            return f"{module} is not installed"
    if _weights_dir() is None:
        return "no yolo26n weights (set CVF_TEST_WEIGHTS)"
    return None


REAL = pytest.mark.skipif(_stack_missing() is not None, reason=_stack_missing() or "")
CASES = [("detect", "yolo26n.pt", ["output0"]), ("segment", "yolo26n-seg.pt", ["output0", "output1"])]


def _make_samples(folder: Path, count: int = 3) -> list[str]:
    import numpy as np
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    paths = []
    for index in range(count):
        picture = np.clip(np.asarray(Image.fromarray(rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)).resize((480 + 40 * index, 360), Image.BICUBIC)), 0, 255)
        path = folder / f"{index + 1}.jpg"
        Image.fromarray(picture.astype(np.uint8)).save(path, quality=90)
        paths.append(str(path))
    return paths


def _run_real(tmp_path: Path, task: str, weights: str, outputs: list[str], script: Path = SCRIPT, samples: int = 3):
    work = tmp_path / f"run-{task}"
    for name in ("model-out", "home"):
        (work / name).mkdir(parents=True)
    for name in ("result.json", "events.jsonl"):
        (work / name).touch()
    source = _weights_dir() / weights
    request = _request(
        tmp_path, task=task, outputs=outputs, weights=str(source), samples=_make_samples(work / "samples", samples) if samples else [],
        model_dir=str(work / "model-out"), home_dir=str(work / "home"), weights_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    (work / "request.json").write_text(json.dumps(request), encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "-I", str(script), str(work / "request.json"), str(work / "result.json"), str(work / "events.jsonl")],
        capture_output=True, text=True, timeout=900,
    )
    return work, process


@pytest.mark.slow
@REAL
@pytest.mark.parametrize("task, weights, outputs", CASES)
def test_a_real_yolo26n_exports_and_matches_pytorch(tmp_path, task, weights, outputs):
    import onnxruntime as ort

    work, process = _run_real(tmp_path, task, weights, outputs)
    assert process.returncode == 0, process.stderr[-2000:]
    document = json.loads((work / "result.json").read_text(encoding="utf-8"))
    export = document["export"]
    assert document["status"] == "completed" and export["parity"]["passed"] is True
    assert export["parity"]["source"] == "stored" and export["parity"]["images"] == 3 and export["parity"]["maxAbsDiff"] < 1.0
    assert export["opset"] >= 11 and export["imageSize"] == 640
    assert set(export["frameworkVersions"]) == {"ultralytics", "torch", "onnx", "onnxruntime"}
    assert sorted(p.name for p in (work / "model-out").iterdir()) == ["model.onnx"]  # the copy of the weights and the first file are gone
    session = ort.InferenceSession(str(work / "model-out" / "model.onnx"), providers=["CPUExecutionProvider"])
    assert [o.name for o in session.get_outputs()] == outputs
    meta = session.get_modelmeta().custom_metadata_map
    assert meta["cvf.runId"] == "train-1" and meta["cvf.licence"] == "AGPL-3.0" and len(meta["cvf.weightsSha256"]) == 64


@pytest.mark.slow
@REAL
def test_with_no_samples_the_runner_makes_eight_seeded_pictures_and_says_so(tmp_path):
    work, process = _run_real(tmp_path, "detect", "yolo26n.pt", ["output0"], samples=0)
    assert process.returncode == 0, process.stderr[-2000:]
    parity = json.loads((work / "result.json").read_text(encoding="utf-8"))["export"]["parity"]
    assert parity["source"] == "generated" and parity["images"] == 8 and parity["passed"] is True


@pytest.mark.slow
@REAL
def test_weights_of_another_task_than_the_family_are_refused(tmp_path):
    work, process = _run_real(tmp_path, "segment", "yolo26n.pt", ["output0", "output1"])
    document = json.loads((work / "result.json").read_text(encoding="utf-8"))
    assert process.returncode == 1 and document["status"] == "failed"


TAMPER = '''
import importlib.util, sys
spec = importlib.util.spec_from_file_location("run_export", sys.argv.pop(1))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
real = runner.finish_model

def tampered(exported, final, request):
    import numpy as np
    import onnx
    from onnx import numpy_helper

    model = onnx.load(exported)
    for init in model.graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT and int(np.prod(init.dims)) > 1000:
            values = numpy_helper.to_array(init).copy()
            values += 0.5
            init.CopyFrom(numpy_helper.from_array(values, init.name))
            break
    onnx.save(model, exported)
    return real(exported, final, request)

runner.finish_model = tampered
sys.exit(runner.main(sys.argv))
'''


@pytest.mark.slow
@REAL
def test_an_onnx_with_one_initializer_changed_fails_the_parity(tmp_path):
    wrapper = tmp_path / "tamper.py"
    wrapper.write_text(TAMPER, encoding="utf-8")
    work = tmp_path / "run-tamper"
    for name in ("model-out", "home"):
        (work / name).mkdir(parents=True)
    for name in ("result.json", "events.jsonl"):
        (work / name).touch()
    source = _weights_dir() / "yolo26n.pt"
    request = _request(
        tmp_path, weights=str(source), samples=_make_samples(work / "samples", 2), model_dir=str(work / "model-out"), home_dir=str(work / "home"),
        weights_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    (work / "request.json").write_text(json.dumps(request), encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "-I", str(wrapper), str(SCRIPT), str(work / "request.json"), str(work / "result.json"), str(work / "events.jsonl")],
        capture_output=True, text=True, timeout=900,
    )
    assert process.returncode == 0, process.stderr[-2000:]
    parity = json.loads((work / "result.json").read_text(encoding="utf-8"))["export"]["parity"]
    assert parity["passed"] is False


# -- the runner's libraries on a connector (workspace #571) --------------------------------------------------------------------------
# On a connector the interpreter's layer and the role layer (which holds Ultralytics, onnx and the runner) are different folders.


def _connector_layout(tmp_path: Path):
    base = tmp_path / "layers" / "base"
    site_packages = tmp_path / "layers" / "role" / "site-packages"
    home = site_packages / "cvf_runners" / "export"
    home.mkdir(parents=True)
    base.mkdir(parents=True)
    script = home / "run_export.py"
    script.write_text(SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
    return base, site_packages, home, script


def test_the_runner_finds_the_libraries_of_its_own_site_packages_with_no_pythonpath(tmp_path):
    _, site_packages, _, script = _connector_layout(tmp_path)
    for name in ("onnx", "onnxruntime", "torch", "ultralytics"):
        (site_packages / f"{name}.py").write_text('__version__ = "9.9.9"\n', encoding="utf-8")
    for name in ("cv2", "numpy", "PIL"):
        (site_packages / f"{name}.py").write_text("", encoding="utf-8")
    environment = {key: value for key, value in os.environ.items() if not key.upper().startswith("PYTHON")}
    # -S: the interpreter's own site-packages is not on the path, as the base layer's has none of the role layer's libraries
    done = subprocess.run([sys.executable, "-I", "-S", str(script), "--self-check"], capture_output=True, text=True, env=environment, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["ultralytics"] == "9.9.9"


def test_only_a_folder_named_site_packages_is_added_to_the_path_and_only_once(tmp_path, monkeypatch):
    _, site_packages, _, script = _connector_layout(tmp_path)
    monkeypatch.setattr(sys, "path", ["x"])
    runner.use_own_site_packages(script)
    runner.use_own_site_packages(script)
    assert sys.path == ["x", str(site_packages.resolve())]  # behind the interpreter's folders, once
    elsewhere = tmp_path / "other" / "cvf_runners" / "export"
    elsewhere.mkdir(parents=True)
    monkeypatch.setattr(sys, "path", ["x"])
    runner.use_own_site_packages(elsewhere / "run_export.py")
    assert sys.path == ["x"]


def _registered(tmp_path, monkeypatch, base, home):
    from training_worker import runners

    monkeypatch.setattr(runners, "external_runner_home", lambda *a, **k: home.resolve())
    monkeypatch.setattr(runners.tempfile, "gettempdir", lambda: str(tmp_path.parent / "no-such-temp-root"))
    monkeypatch.setattr(sys, "prefix", str(base))
    monkeypatch.setattr(sys, "base_prefix", str(base))
    return runners


def test_the_registered_command_reads_the_runners_site_packages_on_a_connector_but_not_in_the_image(tmp_path, monkeypatch):
    base, site_packages, home, _ = _connector_layout(tmp_path)
    runners = _registered(tmp_path, monkeypatch, base, home)
    entry = runners._export_runner(prefix=str(base))
    assert entry is not None and entry.argv[1] == "-I"
    assert entry.read_paths == (str(base.resolve()), str(site_packages.resolve()))
    # the image: the runner's site-packages is under the interpreter's prefix, so nothing is added
    image = tmp_path / "venv"
    image_home = image / "lib" / "site-packages" / "cvf_runners" / "export"
    image_home.mkdir(parents=True)
    runners = _registered(tmp_path, monkeypatch, image, image_home)
    assert runners._export_runner(prefix=str(image)).read_paths == (str(image.resolve()),)


@pytest.mark.parametrize("forbidden", ["temp", "home", "run_dir", "worker_code"])
def test_a_connector_site_packages_that_holds_a_forbidden_folder_is_still_refused(tmp_path, monkeypatch, forbidden):
    base, site_packages, home, _ = _connector_layout(tmp_path)
    runners = _registered(tmp_path, monkeypatch, base, home)
    assert runners._export_runner(prefix=str(base)) is not None
    inside = site_packages / "inside"
    if forbidden == "temp":
        monkeypatch.setattr(runners.tempfile, "gettempdir", lambda: str(inside))
    elif forbidden == "home":
        monkeypatch.setattr(runners.Path, "home", staticmethod(lambda: inside))
    elif forbidden == "run_dir":
        monkeypatch.setenv("OCCIPLAB_RUN_DIR", str(inside))
    else:
        monkeypatch.setattr(runners, "_package_dir", lambda name: inside if name == "cvf_core" else None)
    assert runners._export_runner(prefix=str(base)) is None
