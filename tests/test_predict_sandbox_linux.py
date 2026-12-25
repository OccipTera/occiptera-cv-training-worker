"""The predict runner against a hostile weights file, inside the real Linux sandbox (workspace #264, release gate).

A weights file is a pickle, so the file itself is the attack: these tests save a ``best.pt`` whose unpickling runs code, hand it to the real
evaluation handler and the real runner script, and read back what the kernel let that code do. They need a Linux kernel with Landlock ABI 3
or later, torch and Ultralytics, so run them in the worker image (``docs/repositories/occiptera-cv-training-worker.md``); anywhere else they
skip. Nothing here is a static check of the pickle: the sandbox is the only boundary.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
from predict_support import register_predict_runner, seed_evaluation
from test_export_sandbox_linux import CREDENTIALS, HOSTILE, Hostile

from cvf_core.worker import job_io
from cvf_core.worker.runner import NonRetryable
from training_worker import sandbox
from training_worker.handlers import evaluation as handler

pytestmark = [
    pytest.mark.sandbox,
    pytest.mark.slow,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the sandbox is Linux only"),
]

LABELS = {0: ["0 0.5 0.5 0.4 0.4"], 1: ["0 0.5 0.5 0.4 0.4"], 2: ["0 0.5 0.5 0.4 0.4"]}


def _missing() -> str | None:
    for module in ("torch", "ultralytics"):
        if importlib.util.find_spec(module) is None:
            return f"{module} is not installed"
    return None


@pytest.fixture()
def rig(worker_env, monkeypatch, tmp_path):
    if _missing():
        pytest.skip(_missing())
    status = sandbox.available()
    if not status.available:
        pytest.skip(f"no sandbox here: {status.reason}")
    import torch

    secret = Path.home() / "cvf-hostile-secret.txt"
    scratch = Path(tempfile.gettempdir()) / "cvf-hostile-scratch-secret.txt"  # the worker's temporary files live here
    reads = {
        "worker_code": str(Path(importlib.util.find_spec("training_worker").origin)),  # a file that exists: a missing one answers ENOENT, not EACCES
        "baked_weights": "/opt/weights/yolo26n.pt" if Path("/opt/weights/yolo26n.pt").exists() else "/opt/weights",
        "ultralytics_config": "/opt/ultralytics-config", "scratch": str(scratch), "home": str(secret),
        "core": str(Path(importlib.util.find_spec("cvf_core").submodule_search_locations[0])),
    }
    secret.write_text("the worker's own home folder", encoding="utf-8")
    scratch.write_text("the worker's scratch", encoding="utf-8")
    monkeypatch.setattr(job_io, "_blob_client", lambda: worker_env.blob_client)
    for name, value in CREDENTIALS.items():
        monkeypatch.setenv(name, value)
    register_predict_runner(monkeypatch, tmp_path)
    monkeypatch.setattr(handler, "POLL_SECONDS", 0.2)
    pictures = [np.full((48, 64, 3), 40 * i, dtype=np.uint8) for i in range(3)]
    captured: dict = {}
    real_outcome = handler._read_outcome

    def keep(parsed, work_dir, *rest):
        probe = Path(work_dir) / "model-out" / "probe.json"
        if probe.is_file():
            import json

            captured.update(json.loads(probe.read_text(encoding="utf-8")))
        return real_outcome(parsed, work_dir, *rest)

    monkeypatch.setattr(handler, "_read_outcome", keep)

    def stage(code_text: str, sleep: bool = False):
        source = code_text.replace("HOSTILE_READS", repr(reads)).replace("HOSTILE_SLEEP", repr(sleep))
        path = tmp_path / "hostile.pt"
        torch.save(Hostile(source), path)
        ctx, request, blob, container = seed_evaluation(
            worker_env, tmp_path, pictures=pictures, labels=LABELS, classes={0: "car"}, weights=path.read_bytes(), class_names=["car"],
        )
        return ctx, blob, container

    yield type("Rig", (), {"stage": staticmethod(stage), "found": captured})
    secret.unlink(missing_ok=True)
    scratch.unlink(missing_ok=True)


def _nothing_uploaded(blob, container) -> bool:
    return blob.list_blobs(container, "evaluations/") == []


def test_a_hostile_pickle_runs_but_the_sandbox_denies_it_everything_that_matters(rig):
    ctx, blob, container = rig.stage(HOSTILE)

    with pytest.raises(NonRetryable) as refused:
        handler.run_evaluation(ctx)

    # the code did run (so the probes below are about the sandbox, not about a file that never loaded) and the evaluation still failed
    found = rig.found
    assert found, "the hostile code never ran"
    assert refused.value.safe_message == handler.EVALUATION_FAILED
    assert _nothing_uploaded(blob, container)
    # no IP networking at all: loopback, the identity endpoint, the metadata address, UDP and IPv6
    for key in ("tcp_loopback", "tcp_identity_endpoint", "tcp_link_local", "udp", "tcp_v6"):
        assert found[key] == "EPERM", key
    # the worker's own process: its environment cannot be read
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
    monkeypatch.setattr(handler, "EVALUATION_DEADLINE_SECONDS", 20.0)  # the interpreter and torch take a few seconds to start
    pids: list[int] = []
    real_wait = handler._wait

    def watch(ctx, process, *rest):
        pids.append(process.pid)
        return real_wait(ctx, process, *rest)

    monkeypatch.setattr(handler, "_wait", watch)
    ctx, blob, container = rig.stage(HOSTILE, sleep=True)
    begun = time.monotonic()
    with pytest.raises(NonRetryable) as refused:
        handler.run_evaluation(ctx)
    assert refused.value.safe_message == handler.EVALUATION_FAILED and time.monotonic() - begun < 120
    assert pids and not Path(f"/proc/{pids[0]}").exists()
    assert _nothing_uploaded(blob, container)


SPARSE = r'''
import json, os, sys
request = json.load(open(sys.argv[1]))
with open(os.path.join(request["model_dir"], "predictions.jsonl"), "wb") as stream:
    stream.truncate(3 * 1024 ** 3)
with open(os.path.join(request["model_dir"], "names.json"), "w") as stream:
    json.dump({"names": ["car"]}, stream)
with open(sys.argv[2], "w") as stream:
    json.dump({"status": "completed", "metrics": {}}, stream)
os._exit(0)
'''


def test_a_runner_that_leaves_a_3_gib_sparse_predictions_file_gets_nothing_uploaded(rig):
    ctx, blob, container = rig.stage(SPARSE)
    with pytest.raises(NonRetryable) as refused:
        handler.run_evaluation(ctx)
    assert refused.value.safe_message == handler.EVALUATION_FAILED and _nothing_uploaded(blob, container)
