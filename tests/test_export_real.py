"""A real export through the handler: the baked ``yolo26n`` detect and segment weights, the real runner script, a real ONNX file.

Marked ``slow`` (the default run deselects them); they skip unless torch, Ultralytics, onnx, onnxruntime and the weights are present.
On Linux they run the runner inside the real sandbox (Landlock and seccomp) and need a kernel that has it, so run them in the image
(see ``docs/repositories/occiptera-cv-training-worker.md``); elsewhere they start the runner without a sandbox, which proves the export
and the parity but not the confinement. ``CVF_TEST_WEIGHTS`` names a folder holding ``yolo26n.pt`` and ``yolo26n-seg.pt``.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

import pytest
from stub_support import install_unconfined
from test_export_runner import SCRIPT, TAMPER, _make_samples, _stack_missing, _weights_dir

from cvf_core.blob import keys
from cvf_core.domain.model_package import export_name
from cvf_core.queue.messages import JobKind
from cvf_core.worker import job_io
from cvf_core.worker.runner import NonRetryable, RunContext
from training_worker import runners, sandbox
from training_worker.handlers import export as export_handler
from training_worker.runners import ExternalRunner

pytestmark = [pytest.mark.slow, pytest.mark.skipif(_stack_missing() is not None, reason=_stack_missing() or "")]

RUN_ID = "train-0123456789abcdef0123456789abcdef"
EXPORT_ID = "mx_0123456789abcdef"
CASES = [("ultralytics.detect", "yolo26n.pt", ["output0"]), ("ultralytics.segment", "yolo26n-seg.pt", ["output0", "output1"])]


def _interpreter_folders() -> list[Path]:
    prefix, base = Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()
    return [prefix, *([base] if base != prefix else [])]


def _register(monkeypatch, tmp_path: Path, wrapper: bool = False) -> None:
    """Register the export runner: the one the image installed when there is one, else the repository's script from a folder of its own."""
    if sys.platform.startswith("linux"):
        status = sandbox.available()
        if not status.available:
            pytest.skip(f"no sandbox here: {status.reason}")
    else:
        install_unconfined(monkeypatch)
    code = tmp_path / "export-code"
    code.mkdir()
    if wrapper:
        (code / "tamper.py").write_text(TAMPER, encoding="utf-8")
        shutil.copy2(SCRIPT, code / SCRIPT.name)
        argv = [sys.executable, "-I", str(code / "tamper.py"), str(code / SCRIPT.name)]
    elif runners.RUNNERS.get("export") is not None:
        return
    else:
        shutil.copy2(SCRIPT, code / SCRIPT.name)
        argv = [sys.executable, "-I", str(code / SCRIPT.name)]
    monkeypatch.setitem(runners.RUNNERS, "export", ExternalRunner(argv, read_paths=[*_interpreter_folders(), code], drop_env=("OCCIPLAB_MODEL_DIR",)))


def _export(worker_env, monkeypatch, tmp_path, family: str, weights: str, wrapper: bool = False, samples: int = 3):
    monkeypatch.setattr(job_io, "_blob_client", lambda: worker_env.blob_client)
    _register(monkeypatch, tmp_path, wrapper)
    monkeypatch.setattr(export_handler, "POLL_SECONDS", 0.2)
    blob, container = worker_env.blob_client, worker_env.settings.blob.training_container
    data = (_weights_dir() / weights).read_bytes()
    blob.upload_bytes(data, container, keys.training_key(RUN_ID, "models/best.pt"))
    for index, path in enumerate(_make_samples(tmp_path / "pictures", samples)):
        blob.upload_bytes(Path(path).read_bytes(), container, keys.training_key(RUN_ID, f"results/predictions/{index + 1}.jpg"))
    export_key = keys.package_key(RUN_ID, export_name(EXPORT_ID, ".onnx"))
    request = {
        "training_run_id": RUN_ID, "export_id": EXPORT_ID, "family": family, "format": "onnx", "base_model": "yolo26n", "image_size": 640,
        "weights_key": keys.training_key(RUN_ID, "models/best.pt"), "weights_sha256": hashlib.sha256(data).hexdigest(),
        "export_key": export_key, "weights_origin": "cloud", "artifact_container": container,
    }
    import threading

    ctx = RunContext(RUN_ID, EXPORT_ID, JobKind.MODEL_EXPORT, request, threading.Event())
    return ctx, blob, container, export_key


@pytest.mark.parametrize("family, weights, outputs", CASES)
def test_a_real_export_is_uploaded_with_its_parity(worker_env, monkeypatch, tmp_path, family, weights, outputs):
    import onnxruntime as ort

    ctx, blob, container, export_key = _export(worker_env, monkeypatch, tmp_path, family, weights)

    result = export_handler.run_export(ctx)

    stored = blob.download_bytes(container, export_key)
    assert result["file"] == f"exports/{EXPORT_ID}.onnx" and result["size"] == len(stored) and result["sha256"] == hashlib.sha256(stored).hexdigest()
    assert result["format"] == "onnx" and result["imageSize"] == 640 and result["opset"] >= 11
    assert result["parity"]["passed"] is True and result["parity"]["source"] == "stored" and result["parity"]["images"] == 3
    # Measured on yolo26n: detect 0.005 to 0.007, segment 0.02 to 0.034. The outputs hold pixel coordinates (up to 640), so the AC's 0.001 is out
    # of reach for the largest difference; what counts is the element-wise rule 0.001 + 0.001 * |torch| that the runner applied.
    assert 0 <= result["parity"]["maxAbsDiff"] < 0.1 and result["parity"]["rtol"] == 0.001 and result["parity"]["atol"] == 0.001
    assert set(result["frameworkVersions"]) == {"ultralytics", "torch", "onnx", "onnxruntime"}
    out = tmp_path / "uploaded.onnx"
    out.write_bytes(stored)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert [o.name for o in session.get_outputs()] == outputs
    assert session.get_modelmeta().custom_metadata_map["cvf.runId"] == RUN_ID


def test_with_no_stored_pictures_the_parity_uses_eight_generated_ones(worker_env, monkeypatch, tmp_path):
    ctx, blob, container, export_key = _export(worker_env, monkeypatch, tmp_path, *CASES[0][:2], samples=0)
    result = export_handler.run_export(ctx)
    assert result["parity"]["source"] == "generated" and result["parity"]["images"] == 8 and result["parity"]["passed"] is True
    assert blob.get_size(container, export_key) == result["size"]


def test_an_onnx_with_one_changed_initializer_fails_the_parity_and_nothing_is_uploaded(worker_env, monkeypatch, tmp_path):
    ctx, blob, container, export_key = _export(worker_env, monkeypatch, tmp_path, *CASES[0][:2], wrapper=True, samples=2)
    with pytest.raises(NonRetryable) as refused:
        export_handler.run_export(ctx)
    assert refused.value.safe_message == export_handler.PARITY_FAILED
    assert blob.get_size(container, export_key) is None
