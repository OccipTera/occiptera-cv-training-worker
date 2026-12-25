"""Test support for the real predict runner: where the weights are, whether the stack is installed, how the runner is registered, and a
dataset version with a source video seeded in the fake blob store (the handler's whole input)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
import threading
from pathlib import Path

import pytest
from stub_support import install_unconfined

from cvf_core.blob import keys
from cvf_core.queue.messages import JobKind
from cvf_core.worker.runner import RunContext
from training_worker import runners, sandbox
from training_worker.runners import ExternalRunner

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "runners" / "predict" / "run_predict.py"
JOB = "1001"
VERSION = "dsv_0123456789ab"
RUN_ID = "train-0123456789abcdef0123456789abcdef"
EVALUATION_ID = "ev_0123456789abcdef"


def weights_dir() -> Path | None:
    for candidate in (os.environ.get("CVF_TEST_WEIGHTS"), "/opt/weights"):
        if candidate and (Path(candidate) / "yolo26n.pt").is_file():
            return Path(candidate)
    return None


def stack_missing() -> str | None:
    for module in ("torch", "ultralytics", "numpy", "PIL", "cv2"):
        if importlib.util.find_spec(module) is None:
            return f"{module} is not installed"
    if weights_dir() is None:
        return "no yolo26n weights (set CVF_TEST_WEIGHTS)"
    return None


def interpreter_folders() -> list[Path]:
    prefix, base = Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()
    return [prefix, *([base] if base != prefix else [])]


def register_predict_runner(monkeypatch, tmp_path: Path) -> None:
    """The predict runner the image installed when there is one, else the repository's script from a folder of its own.

    On Linux the real sandbox is used (the test skips when the kernel has none); elsewhere the runner starts unconfined, which proves
    the predictions and not the confinement."""
    if sys.platform.startswith("linux"):
        status = sandbox.available()
        if not status.available:
            pytest.skip(f"no sandbox here: {status.reason}")
    else:
        install_unconfined(monkeypatch)
    if runners.RUNNERS.get(runners.PREDICT_RUNNER_ID) is not None:
        return
    code = tmp_path / "predict-code"
    code.mkdir(exist_ok=True)
    shutil.copy2(SCRIPT, code / SCRIPT.name)
    monkeypatch.setitem(
        runners.RUNNERS, runners.PREDICT_RUNNER_ID,
        ExternalRunner([sys.executable, "-I", str(code / SCRIPT.name)], read_paths=[*interpreter_folders(), code], drop_env=("OCCIPLAB_MODEL_DIR",)),
    )


def write_clip(path: Path, pictures: list) -> None:
    """A video of the given BGR pictures (all the same size)."""
    import cv2

    height, width = pictures[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (width, height))
    for picture in pictures:
        writer.write(picture)
    writer.release()


def seed_evaluation(
    worker_env, tmp_path: Path, *, pictures: list, labels: dict[int, list[str]], classes: dict[int, str], weights: bytes, class_names: list[str],
    split: str = "val", val_frames: list[int] | None = None, **changes,
):
    """A version (labels, objects, split), its video and the weights in the fake store; returns ``(ctx, request, blob, container)``."""
    blob, settings = worker_env.blob_client, worker_env.settings
    clip = tmp_path / "clip.mp4"
    write_clip(clip, pictures)
    blob.upload_bytes(clip.read_bytes(), settings.blob.video_container, "1001/clip.mp4")
    prefix = keys.version_prefix(JOB, VERSION)
    frames = sorted(labels)
    files = {
        "objects.json": json.dumps([{"object_id": i + 1, "class_id": cid, "class_name": name} for i, (cid, name) in enumerate(sorted(classes.items()))]).encode(),
        "split.json": json.dumps({"train": [], "val": val_frames if val_frames is not None else frames}).encode(),
        **{f"labels/{frame:06d}.txt": ("\n".join(rows) + "\n").encode() for frame, rows in labels.items()},
    }
    for name, data in files.items():
        blob.upload_bytes(data, settings.blob.dataset_version_container, prefix + name)
    container = settings.blob.training_container
    blob.upload_bytes(weights, container, keys.training_key(RUN_ID, "models/best.pt"))
    properties = blob.get_properties(settings.blob.video_container, "1001/clip.mp4")
    request = {
        "evaluation_id": EVALUATION_ID, "model_run_id": RUN_ID, "family": "ultralytics.detect", "task": "detect", "class_names": class_names,
        "image_size": 640, "weights_key": keys.training_key(RUN_ID, "models/best.pt"), "weights_sha256": hashlib.sha256(weights).hexdigest(),
        "weights_origin": "cloud", "version_id": VERSION, "version_container": settings.blob.dataset_version_container,
        "version_prefix": prefix, "source_video": {"container": settings.blob.video_container, "key": "1001/clip.mp4", "etag": properties["etag"]},
        "split": split, "evaluation_prefix": keys.evaluation_prefix(JOB, EVALUATION_ID), "artifact_container": container, "max_frames": 5000,
        "tenant_id": "1",
    }
    request.update(changes)
    return RunContext(JOB, EVALUATION_ID, JobKind.MODEL_EVALUATE, request, threading.Event()), request, blob, container
