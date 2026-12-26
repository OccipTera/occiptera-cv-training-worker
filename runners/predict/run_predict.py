"""The predict runner: runs a trained model on a list of pictures and writes the boxes it finds (workspace #264).

    python -I run_predict.py <request.json> <result.json> <events.jsonl>
    python -I run_predict.py --self-check

This script is a *self-contained* external runner, like ``run_export.py``. It runs inside the OS sandbox and loads a stored weights file,
which is a pickle: the sandbox, not this script, is the boundary. So the script

* imports nothing of ``training_worker`` or ``cvf_core`` (only the standard library, numpy, PIL, torch and Ultralytics, each imported
  when it is needed), and is installed in the image and the bundle's role layer, never in the code layer;
* reads only the weights and the pictures the request names (in the run's data folder) and the interpreter's own folders, and writes
  only ``model-out/``, ``home/``, ``result.json`` and ``events.jsonl`` of the run's runner folder;
* has no credentials, no network and no setting of its own: the request is the only input, and everything it writes is untrusted
  data to the worker, which parses it again with caps.

It writes ``model-out/predictions.jsonl`` (one line per picture: ``{image, width, height, detections}``, boxes ``[x1, y1, x2, y2]`` in
0..1 of the picture, 4 decimals), ``model-out/names.json`` (the model's own class names in id order) and ``result.json``.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

PROTOCOL = 1
PREDICTORS = ("ultralytics",)
TASKS = ("detect",)
MAX_PIXELS = 25_000_000  # a picture larger than this is refused before it is decoded
MAX_REQUEST_BYTES = 1024 * 1024
MAX_IMAGES = 20000
MAX_DETECTIONS = 300
MAX_BATCH = 256
MAX_TEXT = 4096
IMAGE_FORMATS = ("JPEG", "PNG")
PREDICTIONS_FILE = "predictions.jsonl"
NAMES_FILE = "names.json"
ERROR_CHARS = 500
DEVICES = ("auto", "cpu", "cuda:0")


class PredictError(Exception):
    """The prediction failed; the text goes to the worker's log only."""


def _no_constants(_name: str):
    raise ValueError("not a finite number")


def _text(request: dict, name: str) -> str:
    value = request.get(name)
    if not isinstance(value, str) or not value or len(value) > MAX_TEXT or "\x00" in value:
        raise PredictError(f"the request has no valid {name}")
    return value


def _whole(request: dict, name: str, low: int, high: int) -> int:
    value = request.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise PredictError(f"'{name}' must be a whole number from {low} to {high}")
    return value


def _unit(request: dict, name: str) -> float:
    value = request.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise PredictError(f"'{name}' must be a number from 0 to 1")
    return float(value)


def read_request(path: str) -> dict:
    """The request, checked field by field. Anything else than what the worker's adapter builds is refused."""
    if os.path.islink(path) or os.path.getsize(path) > MAX_REQUEST_BYTES:
        raise PredictError("the request file is not acceptable")
    with open(path, "rb") as stream:
        request = json.loads(stream.read(MAX_REQUEST_BYTES + 1), parse_constant=_no_constants)
    if not isinstance(request, dict):
        raise PredictError("the request is not an object")
    if request.get("protocol") != PROTOCOL or request.get("mode") != "predict":
        raise PredictError("the request is not a predict request of this protocol")
    if request.get("predictor") not in PREDICTORS or request.get("task") not in TASKS:
        raise PredictError("the request names a predictor or task this runner does not carry out")
    for name in ("weights", "image_dir", "model_dir", "home_dir"):
        _text(request, name)
    images = request.get("images")
    if not isinstance(images, list) or not 1 <= len(images) <= MAX_IMAGES or len(set(map(str, images))) != len(images):
        raise PredictError("the pictures are not a list of 1 to 20000 names")
    for name in images:
        if not isinstance(name, str) or not name or len(name) > 100 or name in (".", "..") or "/" in name or "\\" in name or "\x00" in name:
            raise PredictError("a picture name is not a plain file name")
    _whole(request, "image_size", 32, 4096)
    _unit(request, "confidence")
    _unit(request, "iou")
    _whole(request, "max_detections", 1, MAX_DETECTIONS)
    _whole(request, "batch", 1, MAX_BATCH)
    if request.get("device") not in DEVICES:
        raise PredictError("the device is not one this runner knows")
    return request


# -- the environment (all of it before Ultralytics is imported) --------------------------------------------------------------------


def set_environment(home_dir: str) -> None:
    """Offline, no installs, every writable folder inside the run's own ``home/``, and the pixel caps of the image libraries."""
    config = os.path.join(home_dir, "ultralytics")
    os.makedirs(config, exist_ok=True)
    os.environ.update({
        "YOLO_OFFLINE": "True",
        "YOLO_AUTOINSTALL": "false",
        "YOLO_VERBOSE": "False",
        "YOLO_CONFIG_DIR": config,
        "MPLCONFIGDIR": os.path.join(home_dir, "mpl"),
        "OPENCV_IO_MAX_IMAGE_PIXELS": str(MAX_PIXELS),
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    import warnings

    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    warnings.simplefilter("error", Image.DecompressionBombWarning)


def pick_device(wanted: str) -> str:
    """``cuda:0`` when asked for or (``auto``) when torch sees a GPU, else ``cpu``. A GPU asked for by name and missing is an error."""
    import torch

    available = bool(torch.cuda.is_available())
    if wanted == "cuda:0" and not available:
        raise PredictError("a GPU was asked for and there is none")
    return "cuda:0" if wanted == "cuda:0" or (wanted == "auto" and available) else "cpu"


# -- the pictures ----------------------------------------------------------------------------------------------------------------


def load_picture(folder: Path, name: str):
    """One picture as a BGR uint8 array (H, W, 3) (what Ultralytics expects of an array), only a plain JPEG or PNG inside ``folder``."""
    import numpy as np
    from PIL import Image

    path = folder / name
    if path.parent != folder or path.is_symlink() or not path.is_file():
        raise PredictError("a picture is not a plain file inside the pictures folder")
    try:
        with Image.open(path, formats=IMAGE_FORMATS) as image:
            width, height = image.size
            if width < 1 or height < 1 or width * height > MAX_PIXELS:
                raise PredictError("a picture is empty or too large")
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except PredictError:
        raise
    except Exception as exc:  # noqa: BLE001 - whatever PIL (or a plugin Ultralytics registered) raises, the picture is not one this runner reads
        raise PredictError(f"a picture could not be read ({type(exc).__name__})") from exc
    return np.ascontiguousarray(rgb[:, :, ::-1])


def _unit_round(value: float) -> float:
    return round(min(1.0, max(0.0, float(value))), 4)


def detections_of(result, width: int, height: int, class_count: int, limit: int) -> list[dict]:
    """The boxes of one result as plain detections in 0..1 of the picture; a class id out of range is an error, a box with no area is left out."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    found = []
    for class_id, confidence, (x1, y1, x2, y2) in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True):
        if not all(math.isfinite(v) for v in (class_id, confidence, x1, y1, x2, y2)):
            raise PredictError("the model returned a number that is not finite")
        class_id = int(class_id)
        if not 0 <= class_id < class_count:
            raise PredictError("the model returned a class id it has no name for")
        box = [_unit_round(x1 / width), _unit_round(y1 / height), _unit_round(x2 / width), _unit_round(y2 / height)]
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        found.append({"classId": class_id, "confidence": _unit_round(confidence), "box": box})
    return found[:limit]


# -- the run ---------------------------------------------------------------------------------------------------------------------


def _event(events_path: str, message: str, percent: float) -> None:
    line = json.dumps({"level": "info", "message": message, "percent": percent})
    with open(events_path, "a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def model_names(model) -> list[str]:
    """The model's class names in id order; ids that are not 0..n-1 or a name that is not text is an error."""
    names = getattr(model, "names", None)
    if not isinstance(names, dict) or not names or sorted(names) != list(range(len(names))):
        raise PredictError("the model's class names are not a list of ids 0..n-1")
    ordered = [names[i] for i in range(len(names))]
    if any(not isinstance(n, str) or not n for n in ordered):
        raise PredictError("a class name is not text")
    return ordered


def predict(request: dict, events_path: str) -> dict:
    set_environment(request["home_dir"])
    import numpy as np  # noqa: F401 - imported after the environment is set, like everything below
    from ultralytics import YOLO

    model_out = Path(request["model_dir"])
    folder = Path(request["image_dir"])
    images = list(request["images"])
    device = pick_device(request["device"])
    print(f"predicting on {device}", flush=True)
    _event(events_path, "predicting", 1.0)
    model = YOLO(request["weights"], task=request["task"])
    if getattr(model, "task", None) != request["task"]:
        raise PredictError("the weights are not a model of the family's task")
    names = model_names(model)
    with open(model_out / NAMES_FILE, "w", encoding="utf-8") as stream:
        json.dump({"names": names}, stream, allow_nan=False)

    batch = request["batch"]
    done = 0
    with open(model_out / PREDICTIONS_FILE, "w", encoding="utf-8") as out:
        for start in range(0, len(images), batch):
            chosen = images[start:start + batch]
            pictures = [load_picture(folder, name) for name in chosen]
            results = model.predict(
                source=pictures, conf=request["confidence"], iou=request["iou"], imgsz=request["image_size"], max_det=request["max_detections"],
                device=device, verbose=False, save=False,
            )
            if len(results) != len(chosen):
                raise PredictError("the model returned another number of results than pictures")
            for name, picture, result in zip(chosen, pictures, results, strict=True):
                height, width = picture.shape[:2]
                line = {
                    "image": name, "width": width, "height": height,
                    "detections": detections_of(result, width, height, len(names), request["max_detections"]),
                }
                out.write(json.dumps(line, allow_nan=False, separators=(",", ":")) + "\n")
            done += len(chosen)
            _event(events_path, "predicting", round(1.0 + 98.0 * done / len(images), 1))
    return {"classCount": len(names), "images": done, "device": device}


def write_result(path: str, document: dict) -> None:
    """Write the result file in place (the worker made it and the sandbox allows no new name beside it)."""
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(document, stream, allow_nan=False)


def use_own_site_packages(script: Path | None = None) -> None:
    """Put the ``site-packages`` folder this script is installed in behind the interpreter's own folders on ``sys.path``.

    ``-I`` ignores ``PYTHONPATH``, and on a connector the libraries (Ultralytics) are in the role layer, not the interpreter's layer.
    Only a folder named ``site-packages`` is added, and only when it is not already there.
    """
    folder = Path(__file__ if script is None else script).resolve().parents[2]
    if folder.name == "site-packages" and str(folder) not in sys.path:
        sys.path.append(str(folder))


def main(argv: list[str]) -> int:
    use_own_site_packages()
    if argv[1:] == ["--self-check"]:
        # Ultralytics looks for a home folder on import; a sandboxed run may have none, so give it a writable settings folder.
        os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(os.environ.get("TEMP") or os.environ.get("TMPDIR") or os.getcwd(), "yolo-config"))
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        import PIL  # noqa: F401
        import torch
        import ultralytics

        print(json.dumps({"ultralytics": str(ultralytics.__version__), "torch": str(torch.__version__)}), flush=True)
        return 0
    if len(argv) != 4:
        print("usage: run_predict.py <request.json> <result.json> <events.jsonl>", file=sys.stderr)
        return 2
    _, request_path, result_path, events_path = argv
    try:
        request = read_request(request_path)
        outcome = predict(request, events_path)
        write_result(result_path, {"status": "completed", "metrics": {"classCount": outcome["classCount"], "images": outcome["images"]}, "device": outcome["device"]})
        return 0
    except BaseException as exc:  # noqa: BLE001 - every failure is reported, none escapes as a crash without a result
        text = f"{type(exc).__name__}: {exc}"[:ERROR_CHARS]
        print(f"predict failed: {text}", file=sys.stderr, flush=True)
        try:
            write_result(result_path, {"status": "failed", "error": text})
        except OSError:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
