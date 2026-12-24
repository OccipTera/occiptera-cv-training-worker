"""The model export runner: converts a trained run's weights to ONNX and checks the result against PyTorch (workspace #236).

    python -I run_export.py <request.json> <result.json> <events.jsonl>
    python -I run_export.py --self-check

This script is a *self-contained* external runner. It runs inside the OS sandbox and loads a stored weights file, which is a pickle:
the sandbox, not this script, is the boundary. So the script

* imports nothing of ``training_worker`` or ``cvf_core`` (only the standard library, numpy, PIL, OpenCV, torch, Ultralytics, onnx
  and onnxruntime, each imported when it is needed), and is installed in the image and the bundle's role layer, never in the code layer;
* reads only the files the request names (the weights and the sample images in the run's data folder), the interpreter's own folders,
  and writes only ``model-out/``, ``home/``, ``result.json`` and ``events.jsonl`` of the run's runner folder;
* has no credentials, no network and no setting of its own: the request is the only input, and everything it writes is untrusted
  data to the worker, which checks it again.

The steps: set the offline environment, copy the weights into ``model-out/``, export with Ultralytics, add the run's metadata,
save and reload the ONNX file (refusing external-data tensors), then run each sample through the PyTorch model and through ONNX
Runtime and compare every output element by element. The result file says ``completed`` with an ``export`` object (format, opset,
image size, parity, framework versions) or ``failed``.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import warnings
from pathlib import Path

PROTOCOL = 1
EXPORTER = "ultralytics"
FORMAT = "onnx"
TASKS = ("detect", "segment")
MODEL_FILE = "model.onnx"
RTOL = 0.001
ATOL = 0.001
MAX_SAMPLES = 8
MAX_SAMPLE_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 25_000_000  # a stored sample larger than this is skipped, before it is decoded
MAX_REQUEST_BYTES = 1024 * 1024
MAX_TEXT = 1024
GENERATED_SEED = 236
GENERATED_IMAGES = 8
SAMPLE_FORMATS = ("JPEG", "PNG")
ERROR_CHARS = 500
PROPS = ("cvf.runId", "cvf.weightsSha256", "cvf.licence")


class ExportError(Exception):
    """The export or its check failed; the text goes to the worker's log only."""


def _arguments(image_size: int) -> dict:
    """The one set of export arguments this runner carries out: FP32, a fixed input size, the model's raw outputs, no simplifier, on the CPU.

    ``nms`` is None, which in the pinned Ultralytics means "no NMS in the file": the dense prediction tensor (and the mask prototypes).
    ``nms=False`` would instead ask a YOLO26 model for its NMS-free head, whose top-300 output reorders rows that score almost the same,
    so two correct runtimes would not agree element by element.
    """
    return {"imgsz": image_size, "dynamic": False, "half": False, "simplify": False, "nms": None, "device": "cpu"}


# -- the request ---------------------------------------------------------------------------------------------------------------


def _text(request: dict, name: str, limit: int = MAX_TEXT) -> str:
    value = request.get(name)
    if not isinstance(value, str) or not value or len(value) > limit or "\x00" in value:
        raise ExportError(f"the request has no valid {name}")
    return value


def read_request(path: str) -> dict:
    """The request, checked field by field. Anything else than exactly what the worker builds is refused."""
    if os.path.islink(path) or os.path.getsize(path) > MAX_REQUEST_BYTES:
        raise ExportError("the request file is not acceptable")
    with open(path, "rb") as stream:
        request = json.loads(stream.read(MAX_REQUEST_BYTES + 1), parse_constant=_no_constants)
    if not isinstance(request, dict):
        raise ExportError("the request is not an object")
    if request.get("protocol") != PROTOCOL or request.get("exporter") != EXPORTER or request.get("format") != FORMAT:
        raise ExportError("the request names an exporter or format this runner does not carry out")
    if request.get("task") not in TASKS:
        raise ExportError("the request names a task this runner does not export")
    size = request.get("image_size")
    if isinstance(size, bool) or not isinstance(size, int) or not 32 <= size <= 2048 or size % 32:
        raise ExportError("the image size is not valid")
    if request.get("arguments") != _arguments(size):
        raise ExportError("the export arguments are not the ones this runner carries out")
    outputs = request.get("outputs")
    expected = ["output0", "output1"] if request["task"] == "segment" else ["output0"]
    if outputs != expected:
        raise ExportError("the outputs to compare do not match the task")
    samples = request.get("samples")
    if not isinstance(samples, list) or len(samples) > MAX_SAMPLES or any(not isinstance(s, str) or not s or len(s) > MAX_TEXT for s in samples):
        raise ExportError("the samples are not valid")
    for name in ("weights", "model_dir", "home_dir", "run_id", "weights_sha256", "licence"):
        _text(request, name)
    return request


def _no_constants(_name: str):
    raise ValueError("not a finite number")


# -- the environment (all of it before Ultralytics is imported) --------------------------------------------------------------


def set_environment(home_dir: str) -> None:
    """Offline, no installs, every writable folder inside the run's own ``home/``, no GPU, and the pixel caps of the image libraries."""
    config = os.path.join(home_dir, "ultralytics")
    os.makedirs(config, exist_ok=True)
    os.environ.update({
        "YOLO_OFFLINE": "True",
        "YOLO_AUTOINSTALL": "False",
        "YOLO_VERBOSE": "False",
        "YOLO_CONFIG_DIR": config,
        "MPLCONFIGDIR": os.path.join(home_dir, "mpl"),
        "CUDA_VISIBLE_DEVICES": "",
        "OPENCV_IO_MAX_IMAGE_PIXELS": str(MAX_PIXELS),
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    warnings.simplefilter("error", Image.DecompressionBombWarning)


# -- the samples ---------------------------------------------------------------------------------------------------------------


def load_sample(path: str):
    """One stored sample as an RGB uint8 array (H, W, 3), or None when it is not an acceptable JPEG or PNG."""
    import numpy as np
    from PIL import Image

    try:
        if os.path.islink(path) or not os.path.isfile(path) or os.path.getsize(path) > MAX_SAMPLE_BYTES:
            return None
        with Image.open(path, formats=SAMPLE_FORMATS) as image:
            width, height = image.size
            if width < 1 or height < 1 or width * height > MAX_PIXELS:
                return None
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    except Exception:  # noqa: BLE001 - a sample that cannot be read is left out, whatever the reason (bomb, truncated, wrong format)
        return None


def generated_samples():
    """Eight seeded pictures of different shapes (smooth colour fields with noise), used when the run has no stored samples."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(GENERATED_SEED)
    shapes = ((640, 480), (480, 640), (640, 640), (800, 600), (320, 240), (1024, 576), (500, 500), (720, 480))
    images = []
    for width, height in shapes[:GENERATED_IMAGES]:
        coarse = rng.integers(0, 256, size=(6, 8, 3), dtype=np.uint8)
        field = np.asarray(Image.fromarray(coarse).resize((width, height), Image.BICUBIC), dtype=np.int16)
        noise = rng.integers(-12, 13, size=field.shape, dtype=np.int16)
        images.append(np.clip(field + noise, 0, 255).astype(np.uint8))
    return images


def letterbox(image, size: int):
    """The model's input tensor for an RGB picture: Ultralytics' own LetterBox to ``size`` x ``size``, FP32, NCHW, 0 to 1."""
    import numpy as np
    from ultralytics.data.augment import LetterBox

    boxed = LetterBox(new_shape=(size, size), auto=False)(image=np.ascontiguousarray(image[:, :, ::-1]))  # it works on BGR, like OpenCV
    rgb = np.ascontiguousarray(boxed[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
    return np.ascontiguousarray(rgb[None])


# -- the ONNX file ---------------------------------------------------------------------------------------------------------------


def _tensors(graph):
    """Every tensor a graph holds: its initializers, the tensors in its nodes' attributes and those of its sub-graphs."""
    yield from graph.initializer
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("t"):
                yield attribute.t
            yield from attribute.tensors
            if attribute.HasField("g"):
                yield from _tensors(attribute.g)
            for sub in attribute.graphs:
                yield from _tensors(sub)


def refuse_external_data(model) -> None:
    """The file must hold all its numbers itself: a tensor that points at another file would make a consumer read that file."""
    import onnx

    for tensor in _tensors(model.graph):
        if tensor.data_location == onnx.TensorProto.EXTERNAL or len(tensor.external_data):
            raise ExportError("the ONNX model refers to external data")


def opset_of(model) -> int:
    for entry in model.opset_import:
        if entry.domain in ("", "ai.onnx"):
            return int(entry.version)
    raise ExportError("the ONNX model has no default opset")


def finish_model(exported: str, final: str, request: dict) -> int:
    """Add the run's metadata to the exported file and save it as ``model.onnx``; returns the opset. External-data tensors are refused."""
    import onnx

    model = onnx.load(exported, load_external_data=False)
    refuse_external_data(model)
    values = {"cvf.runId": request["run_id"], "cvf.weightsSha256": request["weights_sha256"], "cvf.licence": request["licence"]}
    kept = [prop for prop in model.metadata_props if prop.key not in PROPS]
    del model.metadata_props[:]
    model.metadata_props.extend(kept)
    for key in PROPS:
        prop = model.metadata_props.add()
        prop.key, prop.value = key, values[key]
    onnx.save(model, final)
    saved = onnx.load(final, load_external_data=False)
    refuse_external_data(saved)
    onnx.checker.check_model(final)
    return opset_of(saved)


# -- parity ----------------------------------------------------------------------------------------------------------------------


def _flatten(output) -> list:
    """The tensors of a model's output in order: a tensor, or the tensors of a tuple or list (nested ones too)."""
    import torch

    if isinstance(output, torch.Tensor):
        return [output.detach().cpu().numpy()]
    if isinstance(output, (list, tuple)):
        found = []
        for item in output:
            found.extend(_flatten(item))
        return found
    raise ExportError("the PyTorch model returned something other than tensors")


def compare(expected: list, actual: list, rtol: float = RTOL, atol: float = ATOL) -> tuple[bool, float]:
    """Whether every element of every output is within ``atol + rtol * |expected|``, and the largest absolute difference.

    Different shapes, a different number of outputs, or a NaN or infinity on either side never pass.
    """
    import numpy as np

    if len(expected) != len(actual):
        return False, math.inf
    passed, largest = True, 0.0
    for want, got in zip(expected, actual, strict=True):
        if want.shape != got.shape:
            return False, math.inf
        want, got = want.astype(np.float64), got.astype(np.float64)
        if not (np.isfinite(want).all() and np.isfinite(got).all()):
            return False, math.inf
        difference = np.abs(got - want)
        if difference.size:
            largest = max(largest, float(difference.max()))
            if not bool((difference <= atol + rtol * np.abs(want)).all()):
                passed = False
    return passed, largest


def check_parity(final: str, reference, tensors: list, outputs: list[str], size: int) -> tuple[bool, float]:
    """Run each input through the PyTorch ``reference`` and through ONNX Runtime on the CPU; compare every output."""
    import onnxruntime as ort
    import torch

    session = ort.InferenceSession(final, providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1 or list(inputs[0].shape) != [1, 3, size, size]:
        raise ExportError("the ONNX model does not take one 1x3xSxS input")
    if [o.name for o in session.get_outputs()] != outputs:
        raise ExportError("the ONNX model's outputs are not the expected ones")
    everything, largest = True, 0.0
    for tensor in tensors:
        with torch.inference_mode():
            expected = _flatten(reference(torch.from_numpy(tensor)))
        actual = session.run(outputs, {inputs[0].name: tensor})
        ok, biggest = compare(expected, actual)
        everything = everything and ok
        largest = max(largest, biggest)
        if not everything:
            break
    return everything, largest


# -- the run ---------------------------------------------------------------------------------------------------------------------


def _event(events_path: str, message: str, percent: float) -> None:
    line = json.dumps({"level": "info", "message": message, "percent": percent})
    with open(events_path, "a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def _versions() -> dict:
    import onnx
    import onnxruntime
    import torch
    import ultralytics

    return {
        "ultralytics": str(ultralytics.__version__), "torch": str(torch.__version__),
        "onnx": str(onnx.__version__), "onnxruntime": str(onnxruntime.__version__),
    }


def export(request: dict, events_path: str) -> dict:
    set_environment(request["home_dir"])
    import numpy as np  # noqa: F401 - imported after the environment is set, like everything below
    from ultralytics import YOLO

    model_out = Path(request["model_dir"])
    size = request["image_size"]
    _event(events_path, "converting", 5.0)
    copy = model_out / "best.pt"
    shutil.copyfile(request["weights"], copy)  # the bytes only: the sandbox refuses chmod (so not copy or copy2), and Ultralytics writes the .onnx beside the .pt
    yolo = YOLO(str(copy), task=request["task"])
    if getattr(yolo, "task", None) != request["task"]:
        raise ExportError("the weights are not a model of the family's task")
    captured: dict = {}

    def keep(exporter) -> None:
        captured["model"] = exporter.model  # the model as it was traced: fused, in export mode, on the CPU

    yolo.add_callback("on_export_end", keep)
    produced = yolo.export(format=FORMAT, **request["arguments"])
    exported = Path(str(produced)).resolve()
    if exported.parent != model_out.resolve() or not exported.is_file() or "model" not in captured:
        raise ExportError("the exporter did not leave its file where expected")
    final = model_out / MODEL_FILE
    opset = finish_model(str(exported), str(final), request)
    for leftover in (copy, exported):
        try:
            os.remove(leftover)
        except OSError:
            pass

    _event(events_path, "verifying", 60.0)
    images = [load_sample(path) for path in request["samples"]]
    images = [image for image in images if image is not None][:MAX_SAMPLES]
    source = "stored"
    if not images:
        images, source = generated_samples(), "generated"
    tensors = [letterbox(image, size) for image in images]
    passed, largest = check_parity(str(final), captured["model"], tensors, request["outputs"], size)
    _event(events_path, "verifying", 95.0)
    return {
        "format": FORMAT,
        "opset": opset,
        "imageSize": size,
        "parity": {
            "passed": bool(passed), "images": len(images), "source": source,
            "maxAbsDiff": largest if math.isfinite(largest) else None, "rtol": RTOL, "atol": ATOL,
        },
        "frameworkVersions": _versions(),
    }


def write_result(path: str, document: dict) -> None:
    """Write the result file in place (the worker made it and the sandbox allows no new name beside it)."""
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(document, stream, allow_nan=False)


def use_own_site_packages(script: Path | None = None) -> None:
    """Put the ``site-packages`` folder this script is installed in behind the interpreter's own folders on ``sys.path``.

    ``-I`` ignores ``PYTHONPATH``, and on a connector the libraries (Ultralytics, onnx) are in the role layer, not the interpreter's layer.
    Only a folder named ``site-packages`` is added, and only when it is not already there.
    """
    folder = Path(__file__ if script is None else script).resolve().parents[2]
    if folder.name == "site-packages" and str(folder) not in sys.path:
        sys.path.append(str(folder))


def main(argv: list[str]) -> int:
    use_own_site_packages()
    if argv[1:] == ["--self-check"]:
        print(json.dumps(_versions()), flush=True)
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        import PIL  # noqa: F401

        return 0
    if len(argv) != 4:
        print("usage: run_export.py <request.json> <result.json> <events.jsonl>", file=sys.stderr)
        return 2
    _, request_path, result_path, events_path = argv
    try:
        request = read_request(request_path)
        document = export(request, events_path)
        write_result(result_path, {"status": "completed", "bestWeightsFile": MODEL_FILE, "metrics": {}, "export": document})
        return 0
    except BaseException as exc:  # noqa: BLE001 - every failure is reported, none escapes as a crash without a result
        text = f"{type(exc).__name__}: {exc}"[:ERROR_CHARS]
        print(f"export failed: {text}", file=sys.stderr, flush=True)
        try:
            write_result(result_path, {"status": "failed", "error": text})
        except OSError:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
