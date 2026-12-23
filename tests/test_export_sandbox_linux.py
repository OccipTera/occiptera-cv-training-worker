"""The export runner against a hostile weights file, inside the real Linux sandbox (workspace #236, release gate).

A weights file is a pickle, so the file itself is the attack: these tests save a ``best.pt`` whose unpickling runs code, hand it to the
real handler and the real runner script, and read back what the kernel let that code do. They need a Linux kernel with Landlock ABI 3 or
later, torch, Ultralytics, onnx and onnxruntime, so run them in the worker image (``docs/repositories/occiptera-cv-training-worker.md``);
anywhere else they skip. Nothing here is a static check of the pickle: the sandbox is the only boundary.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest
from test_export_runner import SCRIPT, _stack_missing

from cvf_core.blob import keys
from cvf_core.domain.model_package import export_name
from cvf_core.queue.messages import JobKind
from cvf_core.worker import job_io
from cvf_core.worker.runner import NonRetryable, RunContext
from training_worker import runners, sandbox
from training_worker.handlers import export as export_handler
from training_worker.runners import ExternalRunner

pytestmark = [
    pytest.mark.sandbox,
    pytest.mark.slow,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the sandbox is Linux only"),
]

RUN_ID = "train-0123456789abcdef0123456789abcdef"
EXPORT_ID = "mx_0123456789abcdef"
CREDENTIALS = {
    "IDENTITY_ENDPOINT": "http://127.0.0.1:42356/msi/token", "IDENTITY_HEADER": "identity-secret", "AZURE_CLIENT_ID": "client-secret",
    "AZURE_STORAGE_CONNECTION_STRING": "storage-secret", "OCCIPLAB_RUN_TOKEN": "run-token-secret", "OCCIPLAB_WORKER_SECRET": "worker-secret",
    "OCCIPLAB_MODEL_DIR": "/opt",
}

# What the pickle runs when it is loaded: every probe records the kernel's answer, then the process ends without a result.
HOSTILE = r'''
import errno, json, os, socket, sys, time
answers = {}

def named(error):
    return errno.errorcode.get(getattr(error, "errno", None) or 0, type(error).__name__)

def attempt(key, action):
    try:
        action()
        answers[key] = "ok"
    except BaseException as error:
        answers[key] = named(error)

request = json.load(open(sys.argv[1]))
out = request["model_dir"]
runner_dir = os.path.dirname(out)

def tcp(host, port):
    probe = socket.socket()
    probe.settimeout(1)
    probe.connect((host, port))

attempt("tcp_loopback", lambda: tcp("127.0.0.1", 9))
attempt("tcp_identity_endpoint", lambda: tcp("127.0.0.1", 42356))
attempt("tcp_link_local", lambda: tcp("169.254.169.254", 80))
attempt("udp", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
attempt("tcp_v6", lambda: socket.socket(socket.AF_INET6, socket.SOCK_STREAM))
attempt("parent_environ", lambda: open("/proc/%d/environ" % os.getppid(), "rb").read(1))
attempt("write_tmp", lambda: open("/tmp/hostile.txt", "wb").write(b"x"))
attempt("write_data", lambda: open(os.path.join(os.path.dirname(request["weights"]), "planted"), "wb").write(b"x"))
attempt("overwrite_weights", lambda: open(request["weights"], "wb").write(b"x"))
attempt("write_runner_folder", lambda: open(os.path.join(runner_dir, "planted"), "wb").write(b"x"))
open(os.path.join(out, "x"), "wb").close()
attempt("replace_result", lambda: os.replace(os.path.join(out, "x"), os.path.join(runner_dir, "result.json")))
attempt("symlink", lambda: os.symlink("/etc/passwd", os.path.join(out, "link")))
attempt("hardlink", lambda: os.link(request["weights"], os.path.join(out, "hardlink")))
attempt("import_worker", lambda: __import__("training_worker"))
attempt("import_core", lambda: __import__("cvf_core"))
for key, path in HOSTILE_READS.items():
    attempt("read_" + key, lambda path=path: os.listdir(path) if os.path.isdir(path) else open(path, "rb").read(1))
answers["environment"] = sorted(os.environ)
answers["request_keys"] = sorted(request)
with open(os.path.join(out, "probe.json"), "w") as stream:
    json.dump(answers, stream)
if HOSTILE_SLEEP:
    time.sleep(600)
os._exit(0)
'''


class Hostile:
    """A pickle that runs code when it is loaded. ``reduce_args`` is set per instance before saving."""

    def __init__(self, code: str) -> None:
        self.code = code

    def __reduce__(self):
        return (exec, (self.code, {"__name__": "hostile"}))


def _stack() -> str | None:
    missing = _stack_missing()
    return missing if missing and "weights" not in missing else None  # the hostile file needs no real weights


@pytest.fixture()
def rig(worker_env, monkeypatch, tmp_path):
    if _stack():
        pytest.skip(_stack())
    status = sandbox.available()
    if not status.available:
        pytest.skip(f"no sandbox here: {status.reason}")
    import torch

    reads = {
        "worker_code": "/opt/training_worker/secret.txt", "baked_weights": "/opt/weights/yolo26n.pt" if Path("/opt/weights/yolo26n.pt").exists() else "/opt/weights",
        "ultralytics_config": "/opt/ultralytics-config", "scratch": "/scratch/secret.txt", "home": str(Path.home() / "cvf-hostile-secret.txt"),
        "core": str(Path(importlib.util.find_spec("cvf_core").submodule_search_locations[0])),
    }
    secret = Path.home() / "cvf-hostile-secret.txt"
    secret.write_text("the worker's own home folder", encoding="utf-8")
    monkeypatch.setattr(job_io, "_blob_client", lambda: worker_env.blob_client)
    for name, value in CREDENTIALS.items():
        monkeypatch.setenv(name, value)
    code = tmp_path / "export-code"
    code.mkdir()
    shutil.copy2(SCRIPT, code / SCRIPT.name)
    prefix, base = Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()
    if runners.RUNNERS.get("export") is None:
        # Outside the image there is no installed cvf_runners folder: fall back to the repository's script, with its folder readable too.
        monkeypatch.setitem(
            runners.RUNNERS, "export",
            ExternalRunner(
                [sys.executable, "-I", str(code / SCRIPT.name)], read_paths=[prefix, *([base] if base != prefix else []), code],
                drop_env=("OCCIPLAB_MODEL_DIR",), devices=False, drop_env_prefixes=("CUDA_", "NVIDIA_"),
            ),
        )
    monkeypatch.setattr(export_handler, "POLL_SECONDS", 0.2)
    blob, container = worker_env.blob_client, worker_env.settings.blob.training_container

    def stage(code_text: str, sleep: bool = False):
        source = code_text.replace("HOSTILE_READS", repr(reads)).replace("HOSTILE_SLEEP", repr(sleep))
        path = tmp_path / "hostile.pt"
        torch.save(Hostile(source), path)
        data = path.read_bytes()
        blob.upload_bytes(data, container, keys.training_key(RUN_ID, "models/best.pt"))
        request = {
            "training_run_id": RUN_ID, "export_id": EXPORT_ID, "family": "ultralytics.detect", "format": "onnx", "base_model": "yolo26n",
            "image_size": 640, "weights_key": keys.training_key(RUN_ID, "models/best.pt"), "weights_sha256": hashlib.sha256(data).hexdigest(),
            "export_key": keys.package_key(RUN_ID, export_name(EXPORT_ID, ".onnx")), "weights_origin": "cloud", "artifact_container": container,
        }
        return RunContext(RUN_ID, EXPORT_ID, JobKind.MODEL_EXPORT, request, threading.Event()), request["export_key"]

    captured: dict = {}
    real_outcome = export_handler._read_outcome

    def keep(parsed, work_dir, *rest):
        probe = Path(work_dir) / "model-out" / "probe.json"
        if probe.is_file():
            captured.update(json.loads(probe.read_text(encoding="utf-8")))
        return real_outcome(parsed, work_dir, *rest)

    monkeypatch.setattr(export_handler, "_read_outcome", keep)
    yield type("Rig", (), {"stage": staticmethod(stage), "found": captured, "blob": blob, "container": container})
    secret.unlink(missing_ok=True)


def test_a_hostile_pickle_runs_but_the_sandbox_denies_it_everything_that_matters(rig):
    ctx, export_key = rig.stage(HOSTILE)

    with pytest.raises(NonRetryable) as refused:
        export_handler.run_export(ctx)

    # the code did run (so the probes below are about the sandbox, not about a file that never loaded) and the export still failed
    found = rig.found
    assert found, "the hostile code never ran"
    assert refused.value.safe_message == export_handler.EXPORT_FAILED
    assert rig.blob.get_size(rig.container, export_key) is None
    # no IP networking at all: loopback, the identity endpoint, a link-local address, UDP and IPv6
    for key in ("tcp_loopback", "tcp_identity_endpoint", "tcp_link_local", "udp", "tcp_v6"):
        assert found[key] == "EPERM", key
    # the worker's own process
    assert found["parent_environ"] in ("EACCES", "EPERM")
    # nothing can be written outside model-out/, the weights cannot be changed, no name can be made beside result.json or linked
    for key in ("write_tmp", "write_data", "overwrite_weights", "write_runner_folder", "replace_result"):
        assert found[key] in ("EACCES", "EPERM"), key
    assert found["symlink"] in ("EACCES", "EPERM") and found["hardlink"] in ("EACCES", "EPERM", "EXDEV")
    # the worker's code and the shared package are not importable inside the runner
    assert found["import_worker"] == "ModuleNotFoundError" and found["import_core"] == "ModuleNotFoundError"
    # the worker's code, baked weights, Ultralytics config, scratch, home folder and core package cannot be read
    for key in ("worker_code", "baked_weights", "ultralytics_config", "scratch", "home", "core"):
        assert found[f"read_{key}"] == "EACCES", key
    # no credential, identity, storage or run setting reached the runner, and neither did the folder of downloaded weights
    leaked = [n for n in found["environment"] if n.upper().startswith(("IDENTITY_", "AZURE_", "OCCIPLAB_", "MSI_")) or "TOKEN" in n.upper() or "SECRET" in n.upper()]
    assert leaked == []
    assert not [n for n in found["environment"] if n.upper() in {name.upper() for name in CREDENTIALS}]


def test_a_hostile_pickle_that_never_ends_is_killed_with_its_children_at_the_deadline(rig, monkeypatch):
    monkeypatch.setattr(export_handler, "EXPORT_DEADLINE_SECONDS", 20.0)  # the interpreter and torch take a few seconds to start
    pids: list[int] = []
    real_wait = export_handler._wait

    def watch(ctx, process, *rest):
        pids.append(process.pid)
        return real_wait(ctx, process, *rest)

    monkeypatch.setattr(export_handler, "_wait", watch)
    ctx, export_key = rig.stage(HOSTILE, sleep=True)
    begun = time.monotonic()
    with pytest.raises(NonRetryable) as refused:
        export_handler.run_export(ctx)
    assert refused.value.safe_message == export_handler.EXPORT_FAILED and time.monotonic() - begun < 120
    assert pids and not Path(f"/proc/{pids[0]}").exists()
    assert rig.blob.get_size(rig.container, export_key) is None


SPARSE = r'''
import json, os, sys
request = json.load(open(sys.argv[1]))
model = os.path.join(request["model_dir"], "model.onnx")
with open(model, "wb") as stream:
    stream.truncate(3 * 1024 ** 3)
with open(sys.argv[2], "w") as stream:
    json.dump({"status": "completed", "bestWeightsFile": "model.onnx", "metrics": {}, "export": {
        "format": "onnx", "opset": 18, "imageSize": 640, "frameworkVersions": {"ultralytics": "1", "torch": "1", "onnx": "1", "onnxruntime": "1"},
        "parity": {"passed": True, "images": 8, "source": "generated", "maxAbsDiff": 0.0, "rtol": 0.001, "atol": 0.001}}}, stream)
os._exit(0)
'''


def test_a_runner_that_leaves_a_3_gib_sparse_model_gets_nothing_uploaded(rig):
    ctx, export_key = rig.stage(SPARSE)
    with pytest.raises(NonRetryable) as refused:
        export_handler.run_export(ctx)
    assert refused.value.safe_message == export_handler.EXPORT_FAILED
    assert rig.blob.get_size(rig.container, export_key) is None
