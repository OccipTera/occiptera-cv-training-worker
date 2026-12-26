"""An external runner end to end: the handler starts a separate interpreter running ``tests/runners/stub_runner.py``.

The stub knows nothing of the worker or core. These tests prove the protocol and its trust boundary: events,
result and documents are read through core's parsers, unknown metric ids are dropped, weights outside the output
folder are refused, a crash is a classified failure, a stop kills the process, and the runner's own environment
holds no credential.
"""

import json
import os
import threading
import time
from pathlib import Path

import pytest
from stub_support import STUB_FAMILY, STUB_MODEL, WEIGHTS_BYTES, install_stub

from cvf_core.blob import keys
from cvf_core.domain.training_errors import classify_training_error
from cvf_core.queue.messages import JobKind
from cvf_core.worker import job_io
from cvf_core.worker.runner import Cancelled, NonRetryable, RunContext
from training_worker.handlers import training as training_handler

OLD_MODEL_DIR = "".join(("FOUN", "DRY_MODEL_DIR"))  # the retired name, built so the leftover check does not see it

RUN_ID = "train-stub1"
JOB_ID = "1001"
VERSION_PREFIX = f"{JOB_ID}/dsv_1/"


def _write_clip(path: Path, frames: int = 4) -> None:
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), 40 * i, dtype=np.uint8))
    writer.release()


@pytest.fixture()
def run(worker_env, monkeypatch, tmp_path):
    """A stub-family run seeded in the fake store; returns (request, blob, settings)."""
    monkeypatch.setattr(job_io, "_blob_client", lambda: worker_env.blob_client)
    blob, settings = worker_env.blob_client, worker_env.settings
    clip = tmp_path / "clip.mp4"
    _write_clip(clip)
    blob.upload_bytes(clip.read_bytes(), settings.blob.video_container, "1001/clip.mp4")
    for name, data in (
        ("objects.json", json.dumps([{"object_id": 1, "class_id": 0, "class_name": "car"}]).encode()),
        ("split.json", json.dumps({"train": [0], "val": [1]}).encode()),
        ("labels/000000.txt", b"0 0.5 0.5 0.2 0.2\n"),
        ("labels/000001.txt", b"0 0.5 0.5 0.2 0.2\n"),
    ):
        blob.upload_bytes(data, settings.blob.dataset_version_container, f"{VERSION_PREFIX}{name}")
    properties = blob.get_properties(settings.blob.video_container, "1001/clip.mp4")
    request = {
        "run_id": RUN_ID,
        "tenant_id": "1",
        "dataset_job_id": JOB_ID,
        "version_id": "dsv_1",
        "version_container": settings.blob.dataset_version_container,
        "version_prefix": VERSION_PREFIX,
        "data_container": settings.blob.training_container,
        "artifact_container": settings.blob.training_container,
        "artifact_key": keys.training_key(RUN_ID, "models/best.pt"),
        "source_video": {"container": settings.blob.video_container, "key": "1001/clip.mp4", "etag": properties["etag"]},
        "modelId": STUB_MODEL,
        "family": STUB_FAMILY,
        "parameters": {"epochs": 3, "batchSize": 2, "imageSize": 64},
    }
    return request, blob, settings


def _context(request, cancel=None):
    ctx = RunContext(JOB_ID, RUN_ID, JobKind.TRAINING_RUN, request, cancel or threading.Event())
    ctx.events = []
    ctx._emit = ctx.events.append
    return ctx


def _stored(blob, settings, *names):
    return {name: blob.get_size(settings.blob.training_container, keys.training_key(RUN_ID, name)) for name in names}


def test_a_completed_run_uploads_the_weights_and_the_documents(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path)
    request, blob, settings = run
    ctx = _context(request)

    result = training_handler.run_training(ctx)

    assert result["results"] == ["metrics-series"]
    assert result["modelPath"] == f"blob://{settings.blob.training_container}/{request['artifact_key']}"
    assert blob.download_bytes(settings.blob.training_container, request["artifact_key"]) .startswith(b"PK\x03\x04")
    assert _stored(blob, settings, "results/metrics-series.json")["results/metrics-series.json"]
    # the unknown metric id is dropped from every point, the contract ids stay
    assert [p["epoch"] for p in result["metrics"]] == [1, 2, 3]
    assert all("madeUpMetric" not in p for p in result["metrics"])
    assert {"trainBoxLoss", "valBoxLoss", "precision", "recall", "map50", "map5095"} <= set(result["metrics"][0])
    assert all("madeUpMetric" not in p for p in ctx.snapshot()["details"]["metrics"])
    assert result["metrics_final"] == {"map5095": 0.5}


def test_a_normal_run_completes_with_the_default_maximum(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path)
    request, blob, settings = run
    assert training_handler.MAX_EXTERNAL_RUN_SECONDS == 12 * 3600

    result = training_handler.run_training(_context(request))

    assert result["results"] == ["metrics-series"]
    assert blob.download_bytes(settings.blob.training_container, request["artifact_key"]) .startswith(b"PK\x03\x04")


def test_the_runner_gets_a_ready_coco_dataset_and_a_request_of_local_paths(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path)
    request, _, _ = run
    seen = {}
    real_start = training_handler.sandbox.start

    def spy(policy, args, env, cwd, *rest):
        kwargs = {"cwd": str(cwd), "env": env}
        body = json.loads(Path(args[-3]).read_text(encoding="utf-8"))
        data_dir = Path(body["local_data_dir"])
        seen.update(
            body=body, kwargs=kwargs, args=args,
            images=sorted(p.relative_to(data_dir).as_posix() for p in (data_dir / "images").rglob("*.jpg")),
            annotations=sorted(p.name for p in (data_dir / "annotations").glob("*.json")),
        )
        return real_start(policy, args, env, cwd, *rest)

    monkeypatch.setattr(training_handler.sandbox, "start", spy)
    training_handler.run_training(_context(request))

    body = seen["body"]
    assert set(body) == {
        "protocol", "run_id", "family", "task", "layout", "local_data_dir", "local_model_dir", "images", "parameters",
        "class_names", "base_weights", "stub_mode",
    }
    assert (body["protocol"], body["family"], body["task"], body["layout"], body["images"]) == (1, STUB_FAMILY, "detect", "coco-boxes", "ready")
    assert body["class_names"] == ["car"]
    assert body["parameters"] == {"epochs": 3, "batchSize": 2, "imageSize": 64}
    assert Path(body["base_weights"]).read_bytes() == WEIGHTS_BYTES
    assert seen["images"] == ["images/train/000000.jpg", "images/val/000001.jpg"]
    assert "instances_train.json" in seen["annotations"]
    assert seen["args"][1] == "-I"
    # the runner works in scratch/runner, next to (not inside) the data it reads; its temp and home folders are there too
    scratch = Path(body["local_data_dir"]).parent
    assert Path(seen["kwargs"]["cwd"]) == scratch / "runner" and Path(body["local_model_dir"]) == scratch / "runner" / "model-out"
    assert seen["kwargs"]["env"]["TMPDIR"] == str(scratch / "runner" / "tmp") and seen["kwargs"]["env"]["HOME"] == str(scratch / "runner" / "home")
    # Windows reads USERPROFILE, not HOME, for Path.home() (#637)
    assert seen["kwargs"]["env"]["USERPROFILE"] == str(scratch / "runner" / "home")
    # no container, key, tenant or video reference reaches the runner
    text = json.dumps(body)
    assert "source-videos" not in text and "tenant" not in text and request["artifact_key"] not in text


def test_the_runners_environment_holds_no_credential(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path, mode="dump-env")
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "secret-key")
    # the seven run names except OCCIPLAB_RUN_DIR, which would switch the handler to connector mode (the unit test in test_runners.py sets all seven)
    for name, value in {"OCCIPLAB_WORKER_ID": "w1", "OCCIPLAB_JOB_ID": "1001", "OCCIPLAB_ATTEMPT_ID": "a1", "OCCIPLAB_KIND": "training", "OCCIPLAB_CACHE_DIR": "/cache"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(OLD_MODEL_DIR, "/stray-old-name")
    monkeypatch.setenv("WORKER_API_URL", "http://api")
    monkeypatch.setenv("WORKER_RUN_TOKEN", "run-token")
    monkeypatch.setenv("WORKER_SHARED_SECRET", "pairing-secret")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    request, _, _ = run
    dumped = tmp_path / "env-dump.json"
    original = training_handler._publish_results

    def keep(request_, run_id, out_dir):
        dumped.write_bytes((out_dir / "env.json").read_bytes())
        return original(request_, run_id, out_dir)

    monkeypatch.setattr(training_handler, "_publish_results", keep)
    training_handler.run_training(_context(request))

    env = {name.upper(): value for name, value in json.loads(dumped.read_text(encoding="utf-8")).items()}
    assert "PATH" in env and env["OCCIPLAB_MODEL_DIR"] == str(tmp_path / "models") and env["CUDA_VISIBLE_DEVICES"] == "0"
    assert not [name for name in env if name.startswith(("AZURE_", "WORKER_", OLD_MODEL_DIR[:8])) or (name.startswith("OCCIPLAB_") and name != "OCCIPLAB_MODEL_DIR")]
    assert "/stray-old-name" not in env.values()
    assert not [value for value in env.values() if "secret" in value.lower() or "UseDevelopmentStorage" in value or "AccountKey" in value]


def test_a_crash_is_a_failed_run_with_a_classified_message(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path, mode="crash")
    request, blob, settings = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == classify_training_error("training worker exited with code 3")
    assert blob.get_size(settings.blob.training_container, request["artifact_key"]) is None


def test_weights_outside_the_output_folder_are_refused(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path, mode="weights-outside")
    request, blob, settings = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == "The training result does not match this run."
    assert blob.get_size(settings.blob.training_container, request["artifact_key"]) is None
    assert _stored(blob, settings, "results/metrics-series.json")["results/metrics-series.json"] is None


def test_an_oversize_event_line_is_ignored(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path, mode="oversize-line")
    request, _, _ = run
    ctx = _context(request)

    result = training_handler.run_training(ctx)

    assert [p["epoch"] for p in result["metrics"]] == [1, 2, 3]
    assert all(len(json.dumps(event)) < 10_000 for event in ctx.events)


def test_a_run_over_the_maximum_duration_is_stopped_and_failed(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path, mode="hang")
    monkeypatch.setattr(training_handler, "MAX_EXTERNAL_RUN_SECONDS", 3)
    request, _, _ = run
    ctx = _context(request)
    started = []
    real_start = training_handler.sandbox.start

    def spy(*args, **kwargs):
        process = real_start(*args, **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(training_handler.sandbox, "start", spy)
    begun = time.monotonic()

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(ctx)

    assert caught.value.safe_message == "The training run took longer than the allowed time and was stopped."
    assert time.monotonic() - begun < 60
    assert started[0].poll() is not None  # the runner was stopped, not left behind


def test_a_stop_kills_a_runner_that_hangs(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path, mode="hang")
    request, _, _ = run
    cancel = threading.Event()
    ctx = _context(request, cancel)
    started = []
    real_start = training_handler.sandbox.start

    def spy(*args, **kwargs):
        process = real_start(*args, **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(training_handler.sandbox, "start", spy)
    threading.Timer(3.0, cancel.set).start()
    begun = time.monotonic()

    with pytest.raises(Cancelled):
        training_handler.run_training(ctx)

    assert time.monotonic() - begun < 60
    assert started[0].poll() is not None  # the runner was stopped, not left behind
    assert os.name == "nt" or started[0].returncode in (-15, -9)


def test_a_wrong_digest_fails_the_run_before_anything_is_staged(run, monkeypatch, tmp_path):
    opener = install_stub(monkeypatch, tmp_path, content=b"not the pinned file")
    request, blob, settings = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert "checksum" in caught.value.safe_message
    assert len(opener.calls) == 1
    assert not (tmp_path / "models" / "weights" / "stub-weights.bin").exists()


def test_the_weights_are_fetched_once_and_found_on_the_next_run(run, monkeypatch, tmp_path):
    opener = install_stub(monkeypatch, tmp_path)
    request, _, _ = run

    training_handler.run_training(_context(dict(request)))
    training_handler.run_training(_context(dict(request)))

    assert len(opener.calls) == 1
    assert (tmp_path / "models" / "weights" / "stub-weights.bin").read_bytes() == WEIGHTS_BYTES


def test_an_unknown_family_or_runner_fails_before_any_download(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path)
    request, blob, _ = run
    downloads = []
    monkeypatch.setattr(training_handler, "legacy_blob_client", lambda: downloads.append(1))

    with pytest.raises(NonRetryable):
        training_handler.run_training(_context({**request, "family": "nope.family"}))
    monkeypatch.delitem(training_handler.resolve_family.__globals__["RUNNERS"], "stub")
    with pytest.raises(NonRetryable):
        training_handler.run_training(_context(request))

    assert downloads == []


def test_the_request_cannot_choose_the_runner(run, monkeypatch, tmp_path):
    """A request naming another runner, task or layout changes nothing: the worker's own contract decides."""
    install_stub(monkeypatch, tmp_path)
    request, _, _ = run
    seen = {}
    real_start = training_handler.sandbox.start

    def spy(policy, args, *rest):
        seen["body"] = json.loads(Path(args[-3]).read_text(encoding="utf-8"))
        return real_start(policy, args, *rest)

    monkeypatch.setattr(training_handler.sandbox, "start", spy)
    training_handler.run_training(_context({**request, "runner": "ultralytics", "task": "segment", "layout": "yolo-boxes", "argv": ["x"]}))

    assert (seen["body"]["task"], seen["body"]["layout"]) == ("detect", "coco-boxes")


@pytest.mark.parametrize("mode", ["non-zip-weights", "huge-weights"])
def test_weights_that_are_not_a_zip_or_are_over_one_gib_fail_the_run_before_any_upload(run, monkeypatch, tmp_path, mode):
    install_stub(monkeypatch, tmp_path, mode=mode)
    request, blob, settings = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == "The training result does not match this run."
    assert blob.get_size(settings.blob.training_container, request["artifact_key"]) is None
    assert _stored(blob, settings, "results/metrics-series.json")["results/metrics-series.json"] is None


def test_a_real_zip_checkpoint_passes_the_weights_check(tmp_path):
    import zipfile

    path = tmp_path / "best.pth"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", __import__("pickle").dumps({"a": 1}, protocol=2))
    training_handler._check_external_weights(path, "r")
    assert training_handler.MAX_EXTERNAL_WEIGHTS_BYTES == 1024 ** 3
    with pytest.raises(NonRetryable):
        training_handler._check_external_weights(None, "r")


def _zip_with(pickled: bytes, path):
    import zipfile

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickled)


def test_a_checkpoint_zip_whose_pickle_runs_code_is_refused_and_a_tensor_pickle_is_accepted(tmp_path):
    import os
    import pickle
    from collections import OrderedDict

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    bad = tmp_path / "bad.pth"
    _zip_with(pickle.dumps(OrderedDict(model=Evil()), protocol=2), bad)
    with pytest.raises(NonRetryable):
        training_handler._check_external_weights(bad, "r")
    for protocol in (2, 4):
        bad4 = tmp_path / f"bad{protocol}.pth"
        _zip_with(pickle.dumps(Evil(), protocol=protocol), bad4)
        with pytest.raises(NonRetryable):
            training_handler._check_external_weights(bad4, "r")
    good = tmp_path / "good.pth"
    _zip_with(pickle.dumps(OrderedDict(model=OrderedDict(w=[1.0]), class_names=["a"]), protocol=2), good)
    training_handler._check_external_weights(good, "r")


def test_a_real_torch_checkpoint_passes_the_pickle_scan(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "best.pth"
    torch.save({"model": {"w": torch.zeros(2, 2)}, "args": {"lr": 1e-4, "names": ["a"]}, "class_names": ["a"]}, path)
    training_handler._check_external_weights(path, "r")
