"""One real RF-DETR training run inside the real sandbox (Linux, in the image): 1 epoch of Nano at 64 px on a tiny COCO view, on the CPU.

Marked ``slow`` and ``sandbox``; run it in the image as uid 10001 (see docs/repositories/occiptera-cv-training-worker.md):
``pytest -m 'slow and sandbox' tests/test_rfdetr_smoke.py``. It needs the runner folder of the image (``cvf_runners/rfdetr``) and the Nano base
weights in ``/opt/weights``; without either it is skipped.
"""

from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

from cvf_core.domain.runner_protocol import parse_event_line, parse_manifest, parse_result
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import parse_result_document
from training_worker import runners, sandbox

pytestmark = [pytest.mark.slow, pytest.mark.sandbox, pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the sandbox is Linux only")]

WEIGHTS = Path(os.environ.get("OCCIPLAB_MODEL_DIR", "/opt")) / "weights" / "rf-detr-nano.pth"


def _view(root: Path) -> None:
    from PIL import Image, ImageDraw

    (root / "annotations").mkdir(parents=True)
    categories = [{"id": 0, "name": "red", "supercategory": ""}, {"id": 1, "name": "blue", "supercategory": ""}]
    for split, frames in (("train", range(1, 9)), ("val", range(101, 103))):
        (root / "images" / split).mkdir(parents=True)
        images, annotations = [], []
        for frame in frames:
            picture = Image.new("RGB", (96, 96), (30, 30, 30))
            ImageDraw.Draw(picture).rectangle([20, 20, 60, 60], fill=(220, 30, 30) if frame % 2 else (30, 30, 220))
            picture.save(root / "images" / split / f"{frame:06d}.jpg")
            images.append({"id": frame, "file_name": f"images/{split}/{frame:06d}.jpg", "width": 96, "height": 96})
            annotations.append({"id": frame, "image_id": frame, "category_id": frame % 2, "bbox": [20, 20, 40, 40], "area": 1600, "iscrowd": 0})
        (root / "annotations" / f"instances_{split}.json").write_text(json.dumps({"images": images, "categories": categories, "annotations": annotations}), encoding="utf-8")


def test_a_one_epoch_run_trains_inside_the_sandbox_and_writes_everything_the_worker_reads(tmp_path):
    runner = runners.RUNNERS.get("rfdetr")
    if runner is None or not WEIGHTS.is_file():
        pytest.skip("the image's RF-DETR runner folder or the Nano weights are not here")
    assert sandbox.available().available
    data, work = tmp_path / "data", tmp_path / "run"
    _view(data)
    for name in ("model-out", "tmp", "home"):
        (work / name).mkdir(parents=True)
    for name in ("result.json", "events.jsonl"):
        (work / name).write_text("", encoding="utf-8")
    request = {
        "protocol": 1, "run_id": "smoke", "family": "rfdetr.detect", "task": "detect", "layout": "coco-boxes", "local_data_dir": str(data),
        "local_model_dir": str(work / "model-out"), "images": "ready", "class_names": ["red", "blue"], "base_weights": str(WEIGHTS),
        "parameters": {"epochs": 1, "batchSize": 2, "imageSize": 64, "learningRate": "auto", "patience": None},
    }
    (work / "request.json").write_text(json.dumps(request), encoding="utf-8")
    policy = sandbox.runner_policy(data, work, str(WEIGHTS), runner.read_paths, runner.shared_memory)
    env = runner.environment(dict(os.environ))
    for name in ("TMPDIR", "TMP", "TEMP"):
        env[name] = str(work / "tmp")
    env["HOME"] = str(work / "home")
    with open(tmp_path / "output.log", "wb") as output:
        process = sandbox.start(policy, runner.command(work / "request.json", work / "result.json", work / "events.jsonl"), env, work, dict(os.environ), output)
        assert process.wait_applied(10.0).applied
        try:
            process.wait(timeout=1500)
        finally:
            process.stop()
    log = (tmp_path / "output.log").read_text(encoding="utf-8", errors="replace")[-1500:]

    model_out = work / "model-out"
    result = parse_result(work / "result.json", model_out)
    assert result is not None and result.status == "completed", log
    contract = load_training_contract()
    events = [parse_event_line(line, contract.metric_ids_for("rfdetr.detect")) for line in (work / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e and "epochMetrics" in e and "map5095" in e["epochMetrics"] for e in events), events
    entries = {e.type: e for e in parse_manifest(model_out / "results.json", model_out, contract.document_type_ids)}
    assert {"metrics-series", "confusion-matrix", "sample-predictions"} <= set(entries), list(entries)
    for doc_type, entry in entries.items():
        assert parse_result_document(contract, doc_type, entry.file.read_bytes()) is not None, doc_type
    best = model_out / "best.pth"
    assert result.best_weights_file == best.resolve() and zipfile.is_zipfile(best)
    import torch

    checkpoint = torch.load(best, map_location="cpu", weights_only=True)
    assert set(checkpoint) == {"model", "args", "class_names"} and checkpoint["class_names"] == ["red", "blue"]
