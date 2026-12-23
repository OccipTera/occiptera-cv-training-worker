"""The model export handler: the request checks, the staging, the worker's checks of what the runner leaves, and the upload.

The runner here is a stub (``tests/runners/stub_export_runner.py``) started without a sandbox, so these tests are about the
worker's own checks. The real runner and the real sandbox are in ``test_export_runner.py`` and ``test_export_sandbox_linux.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest
from stub_support import install_unconfined

from cvf_core.blob import keys
from cvf_core.domain.model_package import export_name
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.queue.messages import JobKind
from cvf_core.worker import job_io
from cvf_core.worker.runner import Cancelled, NonRetryable, RunContext
from training_worker import runners, sandbox
from training_worker.adapters import ADAPTERS, ExportUnsupported, adapter_for
from training_worker.handlers import export as export_handler
from training_worker.handlers import training as training_handler
from training_worker.runners import ExternalRunner

STUB = Path(__file__).resolve().parent / "runners" / "stub_export_runner.py"
RUN_ID = "train-0123456789abcdef0123456789abcdef"
EXPORT_ID = "mx_0123456789abcdef"
WEIGHTS = b"stub weights" * 100
WEIGHTS_SHA = hashlib.sha256(WEIGHTS).hexdigest()
PREDICTIONS = keys.training_key(RUN_ID, "results/predictions/")
EXPORT_KEY = keys.package_key(RUN_ID, export_name(EXPORT_ID, ".onnx"))

PARITY_FAILED = export_handler.PARITY_FAILED
EXPORT_FAILED = export_handler.EXPORT_FAILED


class Env:
    def __init__(self, blob, settings, mode: dict, started: list, downloads: list) -> None:
        self.blob, self.settings, self.mode, self.started, self.downloads = blob, settings, mode, started, downloads
        self.container = settings.blob.training_container

    def request(self, **changes) -> dict:
        request = {
            "training_run_id": RUN_ID, "export_id": EXPORT_ID, "family": "ultralytics.detect", "format": "onnx",
            "base_model": "yolo26n", "image_size": 640, "weights_key": keys.training_key(RUN_ID, "models/best.pt"),
            "weights_sha256": WEIGHTS_SHA, "export_key": EXPORT_KEY, "weights_origin": "cloud", "artifact_container": self.container,
        }
        request.update(changes)
        return request

    def context(self, request: dict | None = None, cancel: threading.Event | None = None) -> RunContext:
        return RunContext(RUN_ID, EXPORT_ID, JobKind.MODEL_EXPORT, request or self.request(), cancel or threading.Event())

    def run(self, mode: str = "ok", **changes) -> dict:
        self.mode["value"] = mode
        return export_handler.run_export(self.context(self.request(**changes)))

    def seed_samples(self, *names: str, size: int = 12) -> None:
        for name in names:
            self.blob.upload_bytes(b"x" * size, self.container, PREDICTIONS + name)

    def stored(self, key: str = EXPORT_KEY) -> int | None:
        return self.blob.get_size(self.container, key)


@pytest.fixture()
def env(worker_env, monkeypatch, tmp_path) -> Env:
    monkeypatch.setattr(job_io, "_blob_client", lambda: worker_env.blob_client)
    settings, blob = worker_env.settings, worker_env.blob_client
    blob.upload_bytes(WEIGHTS, settings.blob.training_container, keys.training_key(RUN_ID, "models/best.pt"))
    code = tmp_path / "stub-code"
    code.mkdir()
    shutil.copy2(STUB, code / STUB.name)
    monkeypatch.setitem(runners.RUNNERS, "export", ExternalRunner([sys.executable, "-I", str(code / STUB.name)], read_paths=[code]))
    install_unconfined(monkeypatch)
    monkeypatch.setattr(export_handler, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(training_handler, "PACKAGE_RETRY_SECONDS", (0.0, 0.0))
    monkeypatch.setattr(sandbox, "shm_snapshot", lambda: None)

    mode = {"value": "ok"}
    real_adapter_for = export_handler.adapter_for

    class Staged:
        """The real adapter, with the stub's mode added to the request it builds."""

        def __init__(self, inner) -> None:
            self._inner = inner

        def export_request(self, *args, **kwargs):
            return {**self._inner.export_request(*args, **kwargs), "stub_mode": mode["value"]}

    monkeypatch.setattr(export_handler, "adapter_for", lambda family: Staged(real_adapter_for(family)))

    started, downloads = [], []
    real_start = sandbox.start

    def spy_start(policy, args, environment, cwd, *rest, **kwargs):
        started.append({"request": json.loads(Path(args[-3]).read_text(encoding="utf-8")), "env": dict(environment), "cwd": Path(cwd)})
        return real_start(policy, args, environment, cwd, *rest, **kwargs)

    monkeypatch.setattr(sandbox, "start", spy_start)
    real_download = type(blob).download

    def spy_download(self, container, key, dest, **kwargs):
        downloads.append(key)
        return real_download(self, container, key, dest, **kwargs)

    monkeypatch.setattr(type(blob), "download", spy_download)
    return Env(blob, settings, mode, started, downloads)


# -- the happy path ---------------------------------------------------------------------------------------------------------------


def test_a_good_export_uploads_the_file_and_returns_the_record(env):
    env.seed_samples("1.jpg", "2.jpg", "3.png")
    ctx = env.context()
    env.mode["value"] = "ok"

    result = export_handler.run_export(ctx)

    uploaded = env.blob.download_bytes(env.container, EXPORT_KEY)
    assert uploaded.startswith(b"\x08\x08stub onnx bytes")
    assert result == {
        "file": f"exports/{EXPORT_ID}.onnx",
        "size": len(uploaded),
        "sha256": hashlib.sha256(uploaded).hexdigest(),
        "format": "onnx",
        "opset": 18,
        "imageSize": 640,
        "parity": {"passed": True, "images": 3, "source": "stored", "maxAbsDiff": 0.0004, "rtol": 0.001, "atol": 0.001},
        "frameworkVersions": {"ultralytics": "8.4.175", "torch": "2.13.0+cpu", "onnx": "1.19.0", "onnxruntime": "1.23.0"},
    }
    assert ctx.snapshot()["stage"] == "verifying"


def test_the_runner_gets_the_weights_the_samples_and_a_request_it_can_trust_only_as_data(env):
    env.seed_samples("2.jpg", "1.jpg", "notes.txt", "3.PNG")
    env.run()

    request = env.started[0]["request"]
    assert request["exporter"] == "ultralytics" and request["format"] == "onnx" and request["task"] == "detect"
    assert request["outputs"] == ["output0"] and request["image_size"] == 640
    assert request["arguments"] == {"imgsz": 640, "dynamic": False, "half": False, "simplify": False, "nms": None, "device": "cpu"}
    assert request["run_id"] == RUN_ID and request["weights_sha256"] == WEIGHTS_SHA and request["licence"]
    # the samples are the sorted .jpg, .jpeg and .png names, under numbers of the worker's choosing, beside the weights in the data folder
    assert [Path(s).name for s in request["samples"]] == ["1.jpg", "2.jpg", "3.PNG".lower()]
    assert Path(request["weights"]).parent.parent == Path(request["samples"][0]).parent.parent
    assert request["model_dir"].replace("\\", "/").endswith("/runner/model-out")
    assert {"protocol", "weights", "samples", "model_dir", "home_dir"} <= set(request)


def test_a_segment_family_compares_the_mask_prototypes_too(env):
    env.run(family="ultralytics.segment")
    assert env.started[0]["request"]["task"] == "segment" and env.started[0]["request"]["outputs"] == ["output0", "output1"]


def test_the_runner_environment_holds_no_credential(env, monkeypatch):
    for name in ("AZURE_STORAGE_CONNECTION_STRING", "IDENTITY_ENDPOINT", "IDENTITY_HEADER", "AZURE_CLIENT_ID", "OCCIPLAB_RUN_TOKEN", "OCCIPLAB_WORKER_SECRET"):
        monkeypatch.setenv(name, "secret-value")
    env.run()
    runner_env = env.started[0]["env"]
    assert not [n for n in runner_env if n.upper().startswith(("AZURE_", "IDENTITY_", "OCCIPLAB_RUN", "OCCIPLAB_WORKER"))]
    assert "secret-value" not in " ".join(runner_env.values())
    assert runner_env["HOME"].replace("\\", "/").endswith("/runner/home")


def test_an_export_with_no_stored_samples_still_runs_and_the_runner_is_told_so(env):
    env.run()
    assert env.started[0]["request"]["samples"] == []


def test_the_upload_is_tried_three_times(env, monkeypatch):
    real = type(env.blob).upload_stream
    attempts = []

    def flaky(self, stream, container, key, content_type=None, size_hint=None):
        attempts.append((key, content_type))
        if len(attempts) < 3:
            raise RuntimeError("storage unavailable")
        return real(self, stream, container, key, content_type=content_type, size_hint=size_hint)

    monkeypatch.setattr(type(env.blob), "upload_stream", flaky)
    result = env.run()
    assert [a[0] for a in attempts] == [EXPORT_KEY] * 3 and {a[1] for a in attempts} == {"application/octet-stream"}
    assert result["size"] == env.stored()


def test_an_upload_that_fails_three_times_fails_the_attempt_so_it_can_be_retried(env, monkeypatch):
    def broken(self, *args, **kwargs):
        raise RuntimeError("storage unavailable")

    monkeypatch.setattr(type(env.blob), "upload_stream", broken)
    with pytest.raises(RuntimeError, match="storage unavailable"):
        env.run()


# -- the request, before anything is downloaded ----------------------------------------------------------------------------------


def _other_key(name: str):
    return lambda e: {name: keys.training_key("train-ffffffffffffffffffffffffffffffff", "models/best.pt")}


REFUSED = [
    pytest.param({"weights_key": keys.training_key("train-ffffffffffffffffffffffffffffffff", "models/best.pt")}, EXPORT_FAILED, id="another run's weights key"),
    pytest.param({"weights_key": keys.training_key(RUN_ID, "models/last.pt")}, EXPORT_FAILED, id="another file of the run"),
    pytest.param({"export_key": keys.package_key("train-ffffffffffffffffffffffffffffffff", export_name(EXPORT_ID, ".onnx"))}, EXPORT_FAILED, id="another run's export key"),
    pytest.param({"export_key": keys.package_key(RUN_ID, export_name("mx_ffffffffffffffff", ".onnx"))}, EXPORT_FAILED, id="another export's key"),
    pytest.param({"export_key": keys.training_key(RUN_ID, "models/best.pt")}, EXPORT_FAILED, id="the weights as the export key"),
    pytest.param({"family": "rfdetr.detect"}, export_handler.EXPORT_UNSUPPORTED, id="a family with no exports"),
    pytest.param({"family": "no.such.family"}, export_handler.EXPORT_UNSUPPORTED, id="an unknown family"),
    pytest.param({"format": "tflite"}, export_handler.EXPORT_UNSUPPORTED, id="a format the contract does not list"),
    pytest.param({"format": "ONNX"}, export_handler.EXPORT_UNSUPPORTED, id="a format in another case"),
    pytest.param({"weights_origin": "machine"}, EXPORT_FAILED, id="machine weights in the cloud"),
    pytest.param({"weights_origin": "elsewhere"}, EXPORT_FAILED, id="an unknown origin"),
    pytest.param({"export_id": EXPORT_ID + "\n"}, EXPORT_FAILED, id="an export id with a newline"),
    pytest.param({"export_id": "mx_0123456789ABCDEF"}, EXPORT_FAILED, id="an export id in upper case"),
    pytest.param({"export_id": "../mx_0123456789abcdef"}, EXPORT_FAILED, id="an export id with a path"),
    pytest.param({"training_run_id": RUN_ID + "/.."}, EXPORT_FAILED, id="a run id with a path"),
    pytest.param({"training_run_id": "train-x\n"}, EXPORT_FAILED, id="a run id with a newline"),
    pytest.param({"weights_sha256": WEIGHTS_SHA.upper()}, EXPORT_FAILED, id="a checksum in upper case"),
    pytest.param({"weights_sha256": "abc"}, EXPORT_FAILED, id="a short checksum"),
    pytest.param({"image_size": 100}, EXPORT_FAILED, id="a size that is not a multiple of 32"),
    pytest.param({"image_size": 4096}, EXPORT_FAILED, id="a size over the contract's"),
    pytest.param({"image_size": True}, EXPORT_FAILED, id="a boolean size"),
    pytest.param({"image_size": "640"}, EXPORT_FAILED, id="a size as text"),
    pytest.param({"artifact_container": "Training/../x"}, EXPORT_FAILED, id="a container that is not a name"),
    pytest.param({"base_model": ""}, EXPORT_FAILED, id="an empty base model"),
    pytest.param({"export_id": None}, EXPORT_FAILED, id="no export id"),
]


@pytest.mark.parametrize("change, text", REFUSED)
def test_a_request_that_does_not_fit_the_workers_own_rules_is_refused_before_any_download(env, change, text):
    with pytest.raises(NonRetryable) as refused:
        env.run(**change)
    assert refused.value.safe_message == text
    assert env.downloads == [] and env.started == [] and env.stored() is None


def test_a_missing_field_is_refused(env):
    request = env.request()
    del request["weights_key"]
    with pytest.raises(NonRetryable):
        export_handler.run_export(env.context(request))
    assert env.downloads == []


def test_a_machine_worker_takes_machine_weights_and_a_cloud_worker_does_not(env, monkeypatch):
    monkeypatch.setenv("OCCIPLAB_RUN_DIR", "C:/connector/run" if os.name == "nt" else "/connector/run")
    assert env.run(weights_origin="machine")["file"] == f"exports/{EXPORT_ID}.onnx"


def test_weights_with_another_hash_are_refused_and_nothing_runs_or_is_uploaded(env):
    with pytest.raises(NonRetryable) as refused:
        env.run(weights_sha256="0" * 64)
    assert refused.value.safe_message == export_handler.WEIGHTS_CHANGED
    assert env.started == [] and env.stored() is None


def test_weights_that_changed_in_storage_are_refused(env):
    env.blob.upload_bytes(WEIGHTS + b"!", env.container, keys.training_key(RUN_ID, "models/best.pt"))
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == export_handler.WEIGHTS_CHANGED
    assert env.started == []


def test_missing_weights_fail_without_a_download_or_a_run(env):
    env.blob.delete(env.container, keys.training_key(RUN_ID, "models/best.pt"))
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == EXPORT_FAILED
    assert env.downloads == [] and env.started == []


def test_weights_over_the_cap_are_not_downloaded(env, monkeypatch):
    monkeypatch.setattr(export_handler, "MAX_EXTERNAL_WEIGHTS_BYTES", len(WEIGHTS) - 1)
    with pytest.raises(NonRetryable):
        env.run()
    assert env.downloads == [] and env.started == []


# -- the sandbox ---------------------------------------------------------------------------------------------------------------------


def _refuse_sandbox(monkeypatch, reason="no landlock"):
    monkeypatch.setattr(sandbox, "available", lambda connector=False: sandbox.SandboxStatus(False, sys.platform, "none", reason=reason))


def test_the_cloud_text_when_the_worker_cannot_confine_the_runner_and_nothing_is_downloaded(env, monkeypatch):
    _refuse_sandbox(monkeypatch)
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == export_handler.SANDBOX_UNAVAILABLE_EXPORT
    assert env.downloads == [] and env.started == []


def test_the_machine_text_never_tells_the_user_to_move_the_run_to_the_cloud(env, monkeypatch):
    monkeypatch.setenv("OCCIPLAB_RUN_DIR", "C:/connector/run" if os.name == "nt" else "/connector/run")
    _refuse_sandbox(monkeypatch)
    with pytest.raises(NonRetryable) as refused:
        env.run(weights_origin="machine")
    assert refused.value.safe_message == export_handler.SANDBOX_UNAVAILABLE_EXPORT_MACHINE
    assert "cloud" not in refused.value.safe_message.lower()
    assert env.downloads == [] and env.started == []


def test_a_linux_connector_always_fails_closed(monkeypatch):
    if not sys.platform.startswith("linux"):
        pytest.skip("the connector refusal is Linux's")
    status = sandbox.available(connector=True)
    assert not status.available


def test_a_boundary_that_cannot_be_made_runs_nothing(env, monkeypatch):
    def refuse(run_id, data_dir, runner_dir):
        raise sandbox.SandboxUnavailableError("no container")

    monkeypatch.setattr(sandbox, "prepare_run", refuse)
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == export_handler.SANDBOX_UNAVAILABLE_EXPORT
    assert env.downloads == [] and env.started == []


def test_a_launcher_that_refuses_gives_the_export_text_not_the_training_one(env, monkeypatch):
    def refuse(*args, **kwargs):
        raise sandbox.SandboxUnavailableError("launch refused")

    monkeypatch.setattr(sandbox, "start", refuse)
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == export_handler.SANDBOX_UNAVAILABLE_EXPORT
    assert "Move the run" not in refused.value.safe_message
    assert env.stored() is None


def test_a_worker_with_no_export_runner_installed_fails_closed(env, monkeypatch):
    monkeypatch.delitem(runners.RUNNERS, "export")
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == EXPORT_FAILED
    assert env.downloads == []


# -- what the runner leaves behind ---------------------------------------------------------------------------------------------------


def _can_link(tmp_path: Path) -> bool:
    try:
        os.symlink(tmp_path, tmp_path.parent / "probe-link", target_is_directory=True)
    except (OSError, NotImplementedError):
        return False
    (tmp_path.parent / "probe-link").unlink()
    return True


OUTPUTS = [
    pytest.param("failed", EXPORT_FAILED, id="the runner reports a failure"),
    pytest.param("crash", EXPORT_FAILED, id="the runner crashes"),
    pytest.param("exit-1", EXPORT_FAILED, id="the runner exits non-zero after a good result"),
    pytest.param("no-model", EXPORT_FAILED, id="no model.onnx"),
    pytest.param("folder", EXPORT_FAILED, id="model.onnx is a folder"),
    pytest.param("hardlink", EXPORT_FAILED, id="model.onnx is a hard link"),
    pytest.param("symlink", EXPORT_FAILED, id="model.onnx is a symlink"),
    pytest.param("big", EXPORT_FAILED, id="a file over the size cap (a sparse 3 GiB file in the real run)"),
    pytest.param("not-passed", PARITY_FAILED, id="parity not passed"),
    pytest.param("tampered", PARITY_FAILED, id="a tampered ONNX: the runner says the outputs differ"),
    pytest.param("nan", PARITY_FAILED, id="the difference is not a number"),
    pytest.param("nan-literal", EXPORT_FAILED, id="a NaN literal in the result file"),
    pytest.param("huge-diff", PARITY_FAILED, id="a difference no tolerance could pass"),
    pytest.param("extra-key", EXPORT_FAILED, id="a key the worker does not know"),
    pytest.param("other-format", EXPORT_FAILED, id="another format than asked"),
    pytest.param("other-size", EXPORT_FAILED, id="another image size than asked"),
    pytest.param("bad-version", EXPORT_FAILED, id="a framework version with other characters"),
    pytest.param("more-images", EXPORT_FAILED, id="more pictures than the cap"),
    pytest.param("claims-stored", EXPORT_FAILED, id="stored pictures that were never staged"),
    pytest.param("other-tolerance", EXPORT_FAILED, id="a tolerance that is not the worker's"),
]


@pytest.mark.parametrize("mode, text", OUTPUTS)
def test_nothing_is_uploaded_unless_every_check_passes(env, monkeypatch, tmp_path, mode, text):
    if mode == "symlink" and not _can_link(tmp_path):
        pytest.skip("this account cannot make a symlink")
    if mode == "big":
        monkeypatch.setattr(export_handler, "MAX_ONNX_BYTES", 1024)
    with pytest.raises(NonRetryable) as refused:
        env.run(mode)
    assert refused.value.safe_message == text
    assert env.stored() is None  # not even a partial blob


def test_the_runners_own_error_text_never_leaves_the_worker(env, capsys):
    with pytest.raises(NonRetryable) as refused:
        env.run("failed")
    assert "secret" not in refused.value.safe_message
    assert "secret" not in capsys.readouterr().out


# -- the sample caps ---------------------------------------------------------------------------------------------------------------


def test_only_the_first_200_listed_names_count_and_at_most_8_are_staged(env, monkeypatch):
    names = [f"{PREDICTIONS}{n:04d}.jpg" for n in range(5000)]
    monkeypatch.setattr(
        type(env.blob), "list_blobs", lambda self, container, prefix="": [{"name": n, "size": 10, "last_modified": None} for n in names]
    )
    for n in names[:20]:
        env.blob.upload_bytes(b"x" * 10, env.container, n)
    for n in names[300:310]:
        env.blob.upload_bytes(b"x" * 10, env.container, n)  # listed, but past the 200 names that count
    env.run()
    sample_downloads = [k for k in env.downloads if k.startswith(PREDICTIONS)]
    assert len(sample_downloads) == 8 and sample_downloads == names[:8]
    assert len(env.started[0]["request"]["samples"]) == 8


def test_a_wrong_extension_a_nested_name_and_a_6_mib_file_are_left_out(env):
    env.blob.upload_bytes(b"x", env.container, PREDICTIONS + "ok.jpg")
    env.blob.upload_bytes(b"x", env.container, PREDICTIONS + "anim.gif")
    env.blob.upload_bytes(b"x", env.container, PREDICTIONS + "double.jpg.exe")
    env.blob.upload_bytes(b"x", env.container, PREDICTIONS + "sub/inner.jpg")
    env.blob.upload_bytes(b"x" * (6 * 1024 * 1024), env.container, PREDICTIONS + "huge.jpg")
    env.blob.upload_bytes(b"x", env.container, keys.training_key("train-ffffffffffffffffffffffffffffffff", "results/predictions/other.jpg"))
    env.run()
    assert [Path(s).suffix for s in env.started[0]["request"]["samples"]] == [".jpg"]
    assert [k for k in env.downloads if k.startswith(PREDICTIONS)] == [PREDICTIONS + "ok.jpg"]


def test_a_file_that_grows_after_the_listing_is_dropped(env, monkeypatch):
    env.blob.upload_bytes(b"x" * (6 * 1024 * 1024), env.container, PREDICTIONS + "grew.jpg")
    monkeypatch.setattr(
        type(env.blob), "list_blobs", lambda self, container, prefix="": [{"name": PREDICTIONS + "grew.jpg", "size": 10, "last_modified": None}]
    )
    env.run()
    assert env.started[0]["request"]["samples"] == []


def test_the_total_of_the_samples_is_capped(env, monkeypatch):
    monkeypatch.setattr(export_handler, "MAX_SAMPLES_BYTES", 30)
    env.seed_samples("1.jpg", "2.jpg", "3.jpg", "4.jpg", size=12)
    env.run()
    assert len(env.started[0]["request"]["samples"]) == 2  # 12 + 12 fits in 30, a third does not


def test_a_sample_that_vanishes_is_skipped(env, monkeypatch):
    env.seed_samples("1.jpg", "2.jpg")
    real = type(env.blob).download

    def vanish(self, container, key, dest, **kwargs):
        if key.endswith("1.jpg"):
            raise FileNotFoundError(key)
        return real(self, container, key, dest, **kwargs)

    monkeypatch.setattr(type(env.blob), "download", vanish)
    env.run()
    assert len(env.started[0]["request"]["samples"]) == 1


# -- the runner's lifetime ---------------------------------------------------------------------------------------------------------


def _alive(pid: int) -> bool:
    if os.name == "nt":
        import subprocess

        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_a_runner_past_the_deadline_is_killed_and_the_export_fails(env, monkeypatch):
    monkeypatch.setattr(export_handler, "EXPORT_DEADLINE_SECONDS", 1.0)
    pids = []
    real_wait = export_handler._wait

    def watch(ctx, process, *rest):
        pids.append(process.pid)
        return real_wait(ctx, process, *rest)

    monkeypatch.setattr(export_handler, "_wait", watch)
    with pytest.raises(NonRetryable) as refused:
        env.run("sleep")
    assert refused.value.safe_message == EXPORT_FAILED
    time.sleep(0.3)
    assert pids and not _alive(pids[0])
    assert env.stored() is None


def test_a_cancel_stops_the_runner(env, monkeypatch):
    cancel = threading.Event()
    pids = []
    real_wait = export_handler._wait

    def watch(ctx, process, *rest):
        pids.append(process.pid)
        threading.Timer(0.5, cancel.set).start()
        return real_wait(ctx, process, *rest)

    monkeypatch.setattr(export_handler, "_wait", watch)
    env.mode["value"] = "sleep"
    with pytest.raises(Cancelled):
        export_handler.run_export(env.context(cancel=cancel))
    time.sleep(0.3)
    assert pids and not _alive(pids[0]) and env.stored() is None


def test_a_runner_that_fills_its_output_folder_is_killed(env, monkeypatch):
    monkeypatch.setattr(export_handler, "MAX_MODEL_OUT_BYTES", 1024)
    pids = []
    real_wait = export_handler._wait

    def watch(ctx, process, *rest):
        pids.append(process.pid)
        return real_wait(ctx, process, *rest)

    monkeypatch.setattr(export_handler, "_wait", watch)
    with pytest.raises(NonRetryable) as refused:
        env.run("grow")
    assert refused.value.safe_message == EXPORT_FAILED
    time.sleep(0.3)
    assert not _alive(pids[0])


def test_the_stages_the_runner_reports_reach_the_progress(env):
    ctx = env.context()
    seen = []
    real = ctx.report
    ctx.report = lambda stage="", progress=None, *a, **k: (seen.append(stage), real(stage, progress, *a, **k))[1]
    export_handler.run_export(ctx)
    assert seen[0] == "converting" and "verifying" in seen and set(seen) <= {"converting", "verifying"}


# -- the registry and the adapter seam ---------------------------------------------------------------------------------------------------


def test_every_family_exports_exactly_what_its_adapter_supports_and_rfdetr_lists_none():
    contract = load_training_contract()
    for family in contract.families:
        listed = {e.format for e in family.exports}
        if family.id not in ADAPTERS:
            assert listed == set(), family.id  # no adapter, no export
            continue
        adapter = adapter_for(family.id)
        supported = set()
        for fmt in ("onnx", "tflite", "engine", "openvino", "coreml", "nope"):
            try:
                adapter.export_request(fmt, Path("best.pt"), [], 640)
            except ExportUnsupported:
                continue
            supported.add(fmt)
        assert supported == listed, family.id
    assert contract.family("rfdetr.detect").exports == ()
    assert {e.exporter for f in contract.families for e in f.exports} == {"ultralytics"}


def test_the_adapters_build_the_request_without_reading_a_file():
    request = adapter_for("ultralytics.segment").export_request("onnx", Path("/no/such/best.pt"), [Path("/no/such/1.jpg")], 320)
    assert request["task"] == "segment" and request["image_size"] == 320 and request["arguments"]["imgsz"] == 320
    assert request["weights"].replace("\\", "/") == "/no/such/best.pt"
    with pytest.raises(ExportUnsupported):
        adapter_for("ultralytics.detect").export_request("tflite", Path("best.pt"), [], 640)
    with pytest.raises(ValueError):
        adapter_for("ultralytics.detect").export_request("onnx", Path("best.pt"), [], 31)


def test_the_handler_is_registered_for_the_export_kind():
    from training_worker import main as worker_main

    assert worker_main.load_handlers()[JobKind.MODEL_EXPORT] is export_handler.run_export


# -- the export runner's registry entry -------------------------------------------------------------------------------------------------


def _layout(tmp_path: Path):
    prefix = tmp_path / "venv"
    packages = prefix / "lib" / "python3.12" / "site-packages"
    home = packages / "cvf_runners" / "export"
    home.mkdir(parents=True)
    (home / "run_export.py").write_text("", encoding="utf-8")  # no site folder: the runner uses the worker's own environment
    return prefix, packages, home


def test_the_export_runner_is_registered_in_a_layout_like_the_images_with_the_interpreters_folders_only(tmp_path, monkeypatch):
    prefix, packages, home = _layout(tmp_path)
    monkeypatch.setattr(runners.tempfile, "gettempdir", lambda: str(tmp_path.parent / "no-such-temp-root"))
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(sys, "base_prefix", str(prefix))
    locate = lambda name: {"cvf_runners": packages / "cvf_runners"}.get(name)  # noqa: E731
    assert runners.external_runner_home("export", prefix=str(prefix), connector=False, locate=locate, with_site=False) == home.resolve()
    assert runners.external_runner_home("export", prefix=str(prefix), connector=False, locate=locate) is None  # a site folder is needed unless said
    monkeypatch.setattr(runners, "external_runner_home", lambda *a, **k: home.resolve())
    entry = runners._export_runner(prefix=str(prefix))
    assert entry is not None and entry.external and not entry.shared_memory
    assert entry.read_paths == (str(prefix.resolve()),)
    assert entry.argv[1] == "-I" and entry.argv[2].endswith("run_export.py")
    assert entry.command(Path("a"), Path("b"), Path("c"))[-3:] == ["a", "b", "c"]
    # the folder of downloaded weights is not passed on, though the allow-list has it for the training runners
    assert entry.environment({"OCCIPLAB_MODEL_DIR": "/opt", "PATH": "/bin", "AZURE_X": "1", "IDENTITY_ENDPOINT": "http://x", "CUDA_VISIBLE_DEVICES": ""}) == {
        "PATH": "/bin",
    }


@pytest.mark.parametrize("forbidden", ["temp", "home", "run_dir", "model_dir", "worker_code"])
def test_a_read_path_that_holds_a_forbidden_folder_is_not_registered(tmp_path, monkeypatch, forbidden):
    prefix, packages, home = _layout(tmp_path)
    monkeypatch.setattr(runners, "external_runner_home", lambda *a, **k: home.resolve())
    monkeypatch.setattr(runners.tempfile, "gettempdir", lambda: str(tmp_path.parent / "no-such-temp-root"))
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(sys, "base_prefix", str(prefix))
    assert runners._export_runner(prefix=str(prefix)) is not None
    inside = prefix / "lib" / "inside"
    if forbidden == "temp":
        monkeypatch.setattr(runners.tempfile, "gettempdir", lambda: str(inside))
    elif forbidden == "home":
        monkeypatch.setattr(runners.Path, "home", staticmethod(lambda: inside))
    elif forbidden in ("run_dir", "model_dir"):
        monkeypatch.setenv("OCCIPLAB_RUN_DIR" if forbidden == "run_dir" else "OCCIPLAB_MODEL_DIR", str(inside))
    else:
        monkeypatch.setattr(runners, "_package_dir", lambda name: inside if name == "training_worker" else None)
    assert runners._export_runner(prefix=str(prefix)) is None


def test_the_export_runner_is_not_a_family_runner_and_the_training_runners_are_unchanged():
    contract = load_training_contract()
    assert "export" not in {family.runner for family in contract.families}
    assert runners.RUNNERS["ultralytics"].external is False


def test_a_runner_that_fills_its_temp_folder_or_log_is_also_stopped(env, monkeypatch, tmp_path):
    work = tmp_path / "work"
    (work / "tmp").mkdir(parents=True)
    (work / "tmp" / "big").write_bytes(b"x" * 2048)
    log = tmp_path / "log"
    log.write_bytes(b"y" * 100)
    assert export_handler._used_bytes(work, log) >= 2148
    monkeypatch.setattr(export_handler, "MAX_MODEL_OUT_BYTES", 1024)

    class Alive:
        def poll(self):
            return None

        def stop(self):
            self.stopped = True

    process = Alive()
    with pytest.raises(NonRetryable):
        export_handler._wait(env.context(), process, work, work / "events.jsonl", "mx", log)
    assert process.stopped


def test_the_export_runner_has_no_gpu_device_and_no_cuda_environment(monkeypatch, tmp_path):
    prefix, packages, home = _layout(tmp_path)
    monkeypatch.setattr(runners, "external_runner_home", lambda *a, **k: home.resolve())
    monkeypatch.setattr(runners.tempfile, "gettempdir", lambda: str(tmp_path.parent / "no-such-temp-root"))
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(sys, "base_prefix", str(prefix))
    entry = runners._export_runner(prefix=str(prefix))
    assert entry.devices is False
    assert entry.environment({"PATH": "/bin", "CUDA_VISIBLE_DEVICES": "0", "NVIDIA_VISIBLE_DEVICES": "all"}) == {"PATH": "/bin"}
    assert sandbox.runner_policy(tmp_path, tmp_path, None, (), False, False).devices == ()


def test_a_cloud_linux_worker_with_a_run_folder_set_still_refuses_machine_weights(env, monkeypatch):
    # a connector setting leaking into a cloud container must not open the machine path without the weights origin being honest
    monkeypatch.delenv("OCCIPLAB_RUN_DIR", raising=False)
    with pytest.raises(NonRetryable):
        env.run(weights_origin="machine")
    assert env.downloads == []


def test_a_result_that_passed_with_a_difference_above_the_bound_is_rejected(env):
    # the stub reports passed true with 1e9; the bound is atol + rtol * 2 * image size = 1.281 at 640
    with pytest.raises(NonRetryable) as refused:
        env.run("huge-diff")
    assert refused.value.safe_message == PARITY_FAILED
    assert export_handler.ATOL + export_handler.RTOL * 2 * 640 == pytest.approx(1.281)
    assert env.stored() is None
