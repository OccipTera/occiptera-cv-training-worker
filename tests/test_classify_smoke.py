"""One real Ultralytics classification run of the runner script, on the CPU: 1 epoch at 32 px over a tiny three-class folder view.

Marked ``slow``; the default run deselects it. It needs ``ultralytics`` and ``torch`` in the environment and the
base weights ``yolo26n-cls.pt`` on the machine (the Ultralytics cache, ``OCCIPLAB_MODEL_DIR`` or the repository's
own ``weights`` folder); without them the test skips rather than downloading anything:

``PYTHONPATH=<core> python -m pytest -q -m slow tests/test_classify_smoke.py``
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import cvf_core
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import parse_result_document

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["cat", "dog", "bird"]
BASE_WEIGHTS_NAME = "yolo26n-cls.pt"


def _have_ultralytics() -> bool:
    try:
        return all(importlib.util.find_spec(name) is not None for name in ("ultralytics", "torch"))
    except (ImportError, ValueError):
        return False


pytestmark = [pytest.mark.slow, pytest.mark.skipif(not _have_ultralytics(), reason="ultralytics and torch are not in this environment")]


def _base_weights() -> Path | None:
    """The classification base weights already on this machine, or None: the test never downloads them.

    ``training_worker.weights.base_weights_reference`` looks in ``OCCIPLAB_MODEL_DIR/weights`` when that is set and
    otherwise hands the bare name to Ultralytics, which finds it in its own cache; the repository may also bake the
    weights into a ``weights`` folder beside the package.
    """
    candidates = [
        ROOT / "weights" / BASE_WEIGHTS_NAME,
        Path(os.environ.get("OCCIPLAB_MODEL_DIR", "")) / "weights" / BASE_WEIGHTS_NAME if os.environ.get("OCCIPLAB_MODEL_DIR") else None,
        Path.home() / ".cache" / "Ultralytics" / BASE_WEIGHTS_NAME,
        Path(os.environ.get("APPDATA", "")) / "Ultralytics" / BASE_WEIGHTS_NAME if os.environ.get("APPDATA") else None,
    ]
    return next((path for path in candidates if path is not None and path.is_file()), None)


def _view(root: Path) -> None:
    """Three classes of tiny coloured pictures: six to train on each, two to validate on for the first two classes."""
    from PIL import Image, ImageDraw

    colours = ((220, 30, 30), (30, 30, 220), (30, 200, 30))
    for class_id, colour in enumerate(colours):
        for split, count in (("train", 6), ("val", 2 if class_id < 2 else 0)):
            folder = root / split / f"{class_id:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            for number in range(count):
                picture = Image.new("RGB", (32, 32), colour)
                ImageDraw.Draw(picture).rectangle([6 + number, 6, 24, 24 - number], fill=(250, 250, 250))
                picture.save(folder / f"{number:04d}.jpg", "JPEG")


def test_a_one_epoch_classification_run_trains_and_writes_everything_the_worker_reads(tmp_path):
    weights = _base_weights()
    if weights is None:
        pytest.skip(f"the base weights {BASE_WEIGHTS_NAME} are not on this machine")

    data, work = tmp_path / "data", tmp_path / "model-out"
    _view(data)
    # The base weights go where the worker looks for them, so the run never reaches the network for them.
    model_dir = tmp_path / "model-folder"
    (model_dir / "weights").mkdir(parents=True)
    shutil.copy2(weights, model_dir / "weights" / BASE_WEIGHTS_NAME)

    request = {
        "run_id": "train-classify-smoke", "family": "ultralytics.classify", "task": "classify",
        "modelId": "yolo26n-cls", "images": "ready", "class_names": CLASS_NAMES,
        "local_data_dir": str(data), "local_model_dir": str(work),
        "parameters": {"epochs": 1, "batchSize": 4, "imageSize": 32},
    }
    request_file = tmp_path / "request.json"
    request_file.write_text(json.dumps(request), encoding="utf-8")

    env = {
        **os.environ,
        "CVF_SETTINGS_LOADED": "1",
        "UPLOAD_DIR": str(tmp_path / "uploads"),
        "AZURE_BLOB_CONNECTION_STRING": "UseDevelopmentStorage=true",
        "OCCIPLAB_MODEL_DIR": str(model_dir),
        "PYTHONPATH": os.pathsep.join([str(Path(cvf_core.__file__).resolve().parents[1]), str(ROOT)]),
    }
    done = subprocess.run(
        [sys.executable, str(ROOT / "training_worker" / "train_yolo.py"),
         str(request_file), str(tmp_path / "result.json"), str(tmp_path / "worker.jsonl")],
        capture_output=True, text=True, timeout=1800, cwd=ROOT, env=env,
    )
    log = (done.stdout + done.stderr)[-4000:]
    assert done.returncode == 0, log

    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "completed", log
    assert result["bestWeightsFile"] == str(work / "best.pt")

    # The handed-over weights carry the run's own class names, not the base model's.
    from ultralytics import YOLO

    assert YOLO(str(work / "best.pt")).names == {0: "cat", 1: "dog", 2: "bird"}

    contract = load_training_contract()
    manifest = json.loads((work / "results.json").read_text(encoding="utf-8"))["documents"]
    entries = {entry["type"]: entry for entry in manifest}
    assert {"metrics-series", "confusion-matrix", "sample-predictions", "sample-classes"} <= set(entries), list(entries)
    for doc_type, entry in entries.items():
        assert parse_result_document(contract, doc_type, (work / entry["file"]).read_bytes()) is not None, doc_type

    # The validation folder of the third class is empty, so no picture of it can be shown.
    classes = entries["sample-classes"]
    document = parse_result_document(contract, "sample-classes", (work / classes["file"]).read_bytes())
    assert {item["trueClassId"] for item in document["items"]} == {0, 1}
    pictures = sorted((work / "predictions").glob("*.jpg"))
    assert [path.name for path in pictures] == [f"{index}.jpg" for index in range(1, len(pictures) + 1)]
    assert 1 <= len(pictures) <= 6