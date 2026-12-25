"""The evaluation handler's scores against Ultralytics' own metric code and validation of the same weights (workspace #264, acceptance 3).

A real ``yolo26n`` runs through the real handler and the real predict runner (in the Linux sandbox when there is one) on sixteen frames cut
from a video of two real pictures (mirrored, brightened, darkened and cropped). The labels are the model's own confident boxes, moved a
little and with every third one dropped, so the numbers are neither 0 nor 1. Marked ``slow`` and ``sandbox`` (the default run deselects
them); skips without the stack and the weights.

* ``test_the_scorer_agrees_with_ultralytics_metric_code_on_the_predictions_the_handler_got``: the predictions the real runner wrote are
  scored by Ultralytics' own matching and ``ap_per_class``; mAP50 and mAP50-95 agree within 0.01, precision and recall within 0.02.
* ``test_the_scores_stay_near_ultralytics_validation_of_the_same_frames``: the same frames and labels through ``YOLO.val()``. Ultralytics'
  validation and its ``predict()`` do not produce identical boxes (measured here: mAP50 0.826 from ``val()`` against 0.793 from its own metric
  code applied to ``predict()``'s boxes), so this one holds the looser bounds measured on this fixture; the 0.01 bound is not reached by it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from predict_support import (
    EVALUATION_ID,
    JOB,
    register_predict_runner,
    seed_evaluation,
    stack_missing,
    weights_dir,
)

from cvf_core.blob import keys
from cvf_core.worker import job_io
from training_worker.handlers import evaluation as handler

pytestmark = [pytest.mark.slow, pytest.mark.sandbox, pytest.mark.skipif(stack_missing() is not None, reason=stack_missing() or "")]

TOLERANCE = {"map50": 0.01, "map5095": 0.01, "precision": 0.02, "recall": 0.02}
VALIDATION_TOLERANCE = {"map50": 0.05, "map5095": 0.05, "precision": 0.03, "recall": 0.03}


def _assets() -> Path:
    return Path(importlib.util.find_spec("ultralytics").submodule_search_locations[0]) / "assets"


def _pictures() -> list:
    """Sixteen 640 x 480 pictures: the two real ones, mirrored, brighter, darker and cropped in, so there are enough boxes for the numbers to be stable."""
    import cv2
    import numpy as np

    pictures = []
    for name in ("bus.jpg", "zidane.jpg"):
        base = cv2.resize(cv2.imread(str(_assets() / name)), (640, 480))
        crop = cv2.resize(base[48:432, 64:576], (640, 480))
        for variant in (base, cv2.flip(base, 1), crop, cv2.flip(crop, 1)):
            pictures.append(variant)
            pictures.append(np.clip(variant.astype(np.int16) * 0.8 + 10, 0, 255).astype(np.uint8))
    return pictures


def _labels_from_the_model(weights: Path, frames: list[Path]) -> tuple[dict[int, list[str]], dict[int, str], list[str]]:
    """The model's own confident boxes as a version's labels: moved 2% of the width to the right, every third one dropped."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    names = [model.names[i] for i in range(len(model.names))]
    labels: dict[int, list[str]] = {}
    classes: dict[int, str] = {}
    counter = 0
    for index, found in enumerate(model.predict(source=[str(f) for f in frames], conf=0.4, device="cpu", verbose=False)):
        rows = []
        for cls, (cx, cy, w, h) in zip(found.boxes.cls.tolist(), found.boxes.xywhn.tolist(), strict=True):
            counter += 1
            if counter % 3 == 0:
                continue
            cx = min(1.0 - w / 2, cx + 0.02)
            rows.append(f"{int(cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            classes[int(cls)] = names[int(cls)]
        labels[index] = rows
    return labels, classes, names


@pytest.fixture()
def run(worker_env, monkeypatch, tmp_path):
    """The real handler on the sixteen frames; returns what the handler returned and what the reference needs."""
    import yaml
    from predict_support import write_clip

    from cvf_core.domain.training_images import cut_frames

    monkeypatch.setattr(job_io, "_blob_client", lambda: worker_env.blob_client)
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "yolo-config"))
    register_predict_runner(monkeypatch, tmp_path)
    monkeypatch.setattr(handler, "POLL_SECONDS", 0.2)
    weights = weights_dir() / "yolo26n.pt"
    pictures = _pictures()

    # The reference: the very frames the handler will cut, labelled.
    clip = tmp_path / "reference.mp4"
    write_clip(clip, pictures)
    reference = tmp_path / "reference"
    cut_frames(clip, list(range(len(pictures))), reference / "images" / "val")
    frames = sorted((reference / "images" / "val").glob("*.jpg"))
    labels, classes, names = _labels_from_the_model(weights, frames)
    assert sum(len(rows) for rows in labels.values()) >= 20, "the model found too little in the pictures for a meaningful comparison"
    (reference / "labels" / "val").mkdir(parents=True)
    for index, rows in labels.items():
        (reference / "labels" / "val" / f"{index:06d}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (reference / "data.yaml").write_text(yaml.safe_dump({
        "path": str(reference), "train": "images/val", "val": "images/val", "names": dict(enumerate(names)),
    }), encoding="utf-8")

    seen: dict = {}
    real_score = handler._score

    def keep(parsed, version_dir, version_names, found, *rest):
        seen["found"] = found
        return real_score(parsed, version_dir, version_names, found, *rest)

    monkeypatch.setattr(handler, "_score", keep)
    ctx, _, blob, container = seed_evaluation(
        worker_env, tmp_path, pictures=pictures, labels=labels, classes=classes, weights=weights.read_bytes(), class_names=names,
    )
    result = handler.run_evaluation(ctx)
    assert blob.get_size(container, keys.evaluation_document_key(JOB, EVALUATION_ID))
    return {"result": result, "found": seen["found"], "labels": labels, "reference": reference, "weights": weights, "frames": frames}


def _within(measured: dict, expected: dict, tolerance: dict) -> None:
    assert measured.keys() == expected.keys()
    for name, allowed in tolerance.items():
        assert abs(measured[name] - expected[name]) <= allowed, (name, measured[name], expected[name], measured, expected)


def test_the_scorer_agrees_with_ultralytics_metric_code_on_the_predictions_the_handler_got(run, tmp_path):
    import torch
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils.metrics import ap_per_class, box_iou

    validator = DetectionValidator(save_dir=tmp_path / "validator", args={"imgsz": 640})
    hits, confidences, predicted, truth = [], [], [], []
    for index, name in enumerate(sorted(run["found"])):
        line = run["found"][name]
        width, height = line["width"], line["height"]
        scale = torch.tensor([width, height, width, height], dtype=torch.float32)
        rows = [row.split() for row in run["labels"][index]]
        true_classes = torch.tensor([int(r[0]) for r in rows], dtype=torch.long)
        true_boxes = torch.tensor([[float(r[1]) - float(r[3]) / 2, float(r[2]) - float(r[4]) / 2, float(r[1]) + float(r[3]) / 2, float(r[2]) + float(r[4]) / 2] for r in rows], dtype=torch.float32).reshape(-1, 4) * scale
        found = line["detections"]
        classes = torch.tensor([d["classId"] for d in found], dtype=torch.long)
        boxes = torch.tensor([d["box"] for d in found], dtype=torch.float32).reshape(-1, 4) * scale
        if len(found) and len(rows):
            hits.append(validator.match_predictions(classes, true_classes, box_iou(true_boxes, boxes)))
        else:
            hits.append(torch.zeros(len(found), 10, dtype=torch.bool))
        confidences.append(torch.tensor([d["confidence"] for d in found], dtype=torch.float32))
        predicted.append(classes)
        truth.append(true_classes)
    out = ap_per_class(torch.cat(hits).numpy(), torch.cat(confidences).numpy(), torch.cat(predicted).numpy(), torch.cat(truth).numpy())
    expected = {"precision": float(out[2].mean()), "recall": float(out[3].mean()), "map50": float(out[5][:, 0].mean()), "map5095": float(out[5].mean())}
    _within(run["result"]["metrics"], expected, TOLERANCE)
    assert 0 < expected["map50"] < 1, "the comparison would prove nothing at 0 or 1"


def test_the_scores_stay_near_ultralytics_validation_of_the_same_frames(run, tmp_path):
    from ultralytics import YOLO

    metrics = YOLO(str(run["weights"])).val(
        data=str(run["reference"] / "data.yaml"), imgsz=640, batch=1, conf=0.001, iou=0.7, max_det=100, device="cpu", plots=False, verbose=False,
        workers=0, project=str(tmp_path / "val-runs"), name="val",
    )
    expected = {"precision": float(metrics.box.mp), "recall": float(metrics.box.mr), "map50": float(metrics.box.map50), "map5095": float(metrics.box.map)}
    _within(run["result"]["metrics"], expected, VALIDATION_TOLERANCE)
