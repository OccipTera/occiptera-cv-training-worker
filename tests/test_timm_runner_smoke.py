"""One real timm classification run of the runner script, on the CPU: 1 epoch of EfficientNet-B0 at 64 px over a tiny three-class folder view.

Marked ``slow``; the default run deselects it. It needs timm, torch and safetensors in the environment and the runner's own ``site`` folder
to be absent (the runner takes timm from the environment, as it does on a connector that has no bundle):

``PYTHONPATH=<core> python -m pytest -q -m slow tests/test_timm_runner_smoke.py``
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from cvf_core.domain.runner_protocol import parse_event_line, parse_manifest, parse_result
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import parse_result_document

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "runners" / "timm" / "run_timm.py"
CLASS_NAMES = ["cat", "dog", "bird"]


def _have_timm() -> bool:
    try:
        return all(importlib.util.find_spec(name) is not None for name in ("timm", "torch", "safetensors"))
    except (ImportError, ValueError):
        return False


pytestmark = [pytest.mark.slow, pytest.mark.skipif(not _have_timm(), reason="timm, torch and safetensors are not in this environment")]


def _view(root: Path) -> None:
    """Three classes of eight tiny pictures each: six to train on, two to validate on."""
    from PIL import Image, ImageDraw

    colours = ((220, 30, 30), (30, 30, 220), (30, 200, 30))
    for class_id, colour in enumerate(colours):
        for split, count in (("train", 6), ("val", 2)):
            folder = root / split / f"{class_id:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            for number in range(count):
                picture = Image.new("RGB", (64, 64), colour)
                ImageDraw.Draw(picture).rectangle([8 + number, 8, 40, 40 - number], fill=(250, 250, 250))
                picture.save(folder / f"{number:04d}.jpg", "JPEG")


def _weights(path: Path) -> None:
    """A random-weight EfficientNet-B0 with the 1000-class head the real checkpoints carry, as a safetensors file."""
    import safetensors.torch
    import timm

    path.parent.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(timm.create_model("efficientnet_b0", pretrained=False, num_classes=1000).state_dict(), str(path))


def test_a_one_epoch_run_trains_and_writes_everything_the_worker_reads(tmp_path):
    data, work = tmp_path / "data", tmp_path / "model-out"
    _view(data)
    weights = tmp_path / "weights" / "efficientnet_b0.ra_in1k.safetensors"
    _weights(weights)
    request = {
        "protocol": 1, "run_id": "smoke", "family": "timm.classify", "task": "classify", "layout": "classification-folders",
        "local_data_dir": str(data), "local_model_dir": str(work), "images": "ready", "class_names": CLASS_NAMES,
        "base_weights": str(weights), "parameters": {"epochs": 1, "batchSize": 4, "imageSize": 64, "learningRate": "auto",
                                                      "augmentation": "light", "patience": None},
    }
    request_file = tmp_path / "request.json"
    request_file.write_text(json.dumps(request), encoding="utf-8")
    done = subprocess.run([sys.executable, "-I", str(SCRIPT), str(request_file), str(tmp_path / "result.json"), str(tmp_path / "events.jsonl")],
                          capture_output=True, text=True, timeout=1800, cwd=tmp_path)
    log = (done.stdout + done.stderr)[-2000:]
    assert done.returncode == 0, log

    result = parse_result(tmp_path / "result.json", work)
    assert result is not None and result.status == "completed", log
    contract = load_training_contract()

    events = [parse_event_line(line, contract.metric_ids_for("timm.classify")) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e and e.get("epochMetrics", {}).get("top1Accuracy") is not None for e in events), events
    assert any(e and e["message"] == "timm: 18 training and 6 validation pictures." for e in events), [e["message"] for e in events if e]

    entries = {e.type: e for e in parse_manifest(work / "results.json", work, contract.document_type_ids)}
    assert {"metrics-series", "confusion-matrix", "sample-predictions", "sample-classes"} <= set(entries), list(entries)
    for doc_type, entry in entries.items():
        assert parse_result_document(contract, doc_type, entry.file.read_bytes()) is not None, doc_type

    import torch

    checkpoint = torch.load(work / "best.pth", map_location="cpu", weights_only=True)
    assert set(checkpoint) == {"arch", "class_names", "image_size", "mean", "std", "state_dict"}
    assert checkpoint["arch"] == "efficientnet_b0" and checkpoint["class_names"] == CLASS_NAMES and checkpoint["image_size"] == 64
    assert len(checkpoint["mean"]) == 3 and len(checkpoint["std"]) == 3 and all(isinstance(v, float) for v in checkpoint["mean"])

    pictures = sorted((work / "predictions").glob("*.jpg"))
    assert 1 <= len(pictures) <= 6
    for picture in pictures:
        assert picture.stat().st_size <= 250 * 1024, picture
