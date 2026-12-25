"""The model evaluation handler: the request checks, the staging, the worker's checks of what the runner leaves, scoring and the upload.

The runner here is a stub (``tests/runners/stub_predict_runner.py``) started without a sandbox, so these tests are about the worker's own
checks. The real runner and the real sandbox are in ``test_predict_runner.py`` and ``test_predict_sandbox_linux.py``.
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
from test_stub_runner import _write_clip

from cvf_core.blob import keys
from cvf_core.domain.evaluation import ExpectedEvaluation, parse_evaluation_document
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.queue.messages import JobKind
from cvf_core.worker import job_io
from cvf_core.worker.runner import Cancelled, NonRetryable, RunContext
from training_worker import runners, sandbox
from training_worker.adapters import ADAPTERS, PredictUnsupported, adapter_for
from training_worker.handlers import evaluation as handler
from training_worker.handlers import training as training_handler
from training_worker.runners import ExternalRunner

STUB = Path(__file__).resolve().parent / "runners" / "stub_predict_runner.py"
JOB = "1001"
VERSION = "dsv_0123456789ab"
RUN_ID = "train-0123456789abcdef0123456789abcdef"
EVALUATION_ID = "ev_0123456789abcdef"
WEIGHTS = b"stub weights" * 100
WEIGHTS_SHA = hashlib.sha256(WEIGHTS).hexdigest()
FAILED = handler.EVALUATION_FAILED
BOX_ROW = "0 0.5 0.5 0.4 0.4\n"


class Env:
    def __init__(self, blob, settings, mode: dict, started: list, downloads: list, blob_calls: list) -> None:
        self.blob, self.settings, self.mode, self.started, self.downloads, self.blob_calls = blob, settings, mode, started, downloads, blob_calls
        self.container = settings.blob.training_container
        self.versions = settings.blob.dataset_version_container

    def request(self, **changes) -> dict:
        properties = self.blob.get_properties(self.settings.blob.video_container, "1001/clip.mp4") or {"etag": None}
        request = {
            "evaluation_id": EVALUATION_ID, "model_run_id": RUN_ID, "family": "ultralytics.detect", "task": "detect", "class_names": ["car"],
            "image_size": 640, "weights_key": keys.training_key(RUN_ID, "models/best.pt"), "weights_sha256": WEIGHTS_SHA, "weights_origin": "cloud",
            "version_id": VERSION, "version_container": self.versions, "version_prefix": keys.version_prefix(JOB, VERSION),
            "source_video": {"container": self.settings.blob.video_container, "key": "1001/clip.mp4", "etag": properties["etag"]},
            "split": "val", "evaluation_prefix": keys.evaluation_prefix(JOB, EVALUATION_ID), "artifact_container": self.container,
            "max_frames": 5000, "tenant_id": "1",
        }
        request.update(changes)
        return request

    def context(self, request: dict | None = None, cancel: threading.Event | None = None) -> RunContext:
        return RunContext(JOB, EVALUATION_ID, JobKind.MODEL_EVALUATE, request or self.request(), cancel or threading.Event())

    def run(self, mode: str = "ok", **changes) -> dict:
        self.mode["value"] = mode
        return handler.run_evaluation(self.context(self.request(**changes)))

    def written(self) -> list[str]:
        return sorted(b["name"] for b in self.blob.list_blobs(self.container, "evaluations/"))

    def document(self) -> dict:
        raw = self.blob.download_bytes(self.container, keys.evaluation_document_key(JOB, EVALUATION_ID))
        return json.loads(raw)


@pytest.fixture()
def env(worker_env, monkeypatch, tmp_path) -> Env:
    blob_calls: list = []
    real_client = worker_env.blob_client
    monkeypatch.setattr(job_io, "_blob_client", lambda: (blob_calls.append(1), real_client)[1])
    settings, blob = worker_env.settings, worker_env.blob_client
    blob.upload_bytes(WEIGHTS, settings.blob.training_container, keys.training_key(RUN_ID, "models/best.pt"))
    clip = tmp_path / "clip.mp4"
    _write_clip(clip, frames=4)
    blob.upload_bytes(clip.read_bytes(), settings.blob.video_container, "1001/clip.mp4")
    prefix = keys.version_prefix(JOB, VERSION)
    files = {
        "objects.json": json.dumps([{"object_id": 1, "class_id": 0, "class_name": "car"}]).encode(),
        "split.json": json.dumps({"train": [0, 1], "val": [2, 3]}).encode(),
        **{f"labels/{frame:06d}.txt": BOX_ROW.encode() for frame in range(4)},
    }
    for name, data in files.items():
        blob.upload_bytes(data, settings.blob.dataset_version_container, prefix + name)

    code = tmp_path / "stub-code"
    code.mkdir()
    shutil.copy2(STUB, code / STUB.name)
    monkeypatch.setitem(runners.RUNNERS, "predict", ExternalRunner([sys.executable, "-I", str(code / STUB.name)], read_paths=[code]))
    install_unconfined(monkeypatch)
    monkeypatch.setattr(handler, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(training_handler, "PACKAGE_RETRY_SECONDS", (0.0, 0.0))
    monkeypatch.setattr(sandbox, "shm_snapshot", lambda: None)

    mode = {"value": "ok"}
    real_adapter_for = handler.adapter_for

    class Staged:
        """The real adapter, with the stub's mode added to the request it builds."""

        def __init__(self, inner) -> None:
            self._inner = inner

        def predict_request(self, *args, **kwargs):
            return {**self._inner.predict_request(*args, **kwargs), "stub_mode": mode["value"]}

    monkeypatch.setattr(handler, "adapter_for", lambda family: Staged(real_adapter_for(family)))

    started, downloads = [], []
    real_start = sandbox.start

    def spy_start(policy, args, environment, cwd, *rest, **kwargs):
        process = real_start(policy, args, environment, cwd, *rest, **kwargs)
        request = json.loads(Path(args[-3]).read_text(encoding="utf-8"))
        started.append({
            "request": request, "env": dict(environment), "cwd": Path(cwd), "process": process,
            "pictures": sorted(p.name for p in Path(request["image_dir"]).iterdir()),
        })
        return process

    monkeypatch.setattr(sandbox, "start", spy_start)
    real_download = type(blob).download

    def spy_download(self, container, key, dest, **kwargs):
        downloads.append(key)
        return real_download(self, container, key, dest, **kwargs)

    monkeypatch.setattr(type(blob), "download", spy_download)
    return Env(blob, settings, mode, started, downloads, blob_calls)


# -- the happy path ---------------------------------------------------------------------------------------------------------------


def test_a_good_evaluation_scores_the_split_and_uploads_only_the_document(env):
    ctx = env.context()
    env.mode["value"] = "ok"

    result = handler.run_evaluation(ctx)

    assert result == {"document": "evaluation.json", "frames": 0, "sampled": False, "metrics": {"precision": 1.0, "recall": 1.0, "map50": 1.0, "map5095": 1.0}}
    assert env.written() == [keys.evaluation_document_key(JOB, EVALUATION_ID)]
    raw = env.blob.download_bytes(env.container, keys.evaluation_document_key(JOB, EVALUATION_ID))
    expected = ExpectedEvaluation(EVALUATION_ID, "val", ["car"], ("precision", "recall", "map50", "map5095"))
    document = parse_evaluation_document(raw, expected)
    assert document is not None and document["frames"] == {"evaluated": 2, "inSplit": 2, "sampled": False}
    assert document["settings"]["device"] == "cpu" and document["settings"]["collectConfidence"] == 0.001
    assert ctx.snapshot()["stage"] == "uploading"


def test_the_runner_gets_the_weights_and_the_split_frames_and_a_request_it_can_trust_only_as_data(env):
    env.run()

    request = env.started[0]["request"]
    assert request["mode"] == "predict" and request["predictor"] == "ultralytics" and request["task"] == "detect"
    assert request["confidence"] == 0.001 and request["iou"] == 0.7 and request["max_detections"] == 100 and request["image_size"] == 640
    assert request["images"] == ["000002.jpg", "000003.jpg"]
    assert Path(request["weights"]).name == "best.pt" and Path(request["weights"]).parent.parent == Path(request["image_dir"]).parent
    assert request["model_dir"].replace("\\", "/").endswith("/runner/model-out")
    assert env.started[0]["pictures"] == ["000002.jpg", "000003.jpg"]


@pytest.mark.parametrize("split, frames", [("val", [2, 3]), ("train", [0, 1]), ("all", [0, 1, 2, 3])])
def test_a_split_evaluates_its_own_frames_that_have_labels(env, split, frames):
    env.run(split=split)
    assert env.started[0]["request"]["images"] == [f"{f:06d}.jpg" for f in frames]


def test_a_frame_with_no_label_file_is_not_evaluated(env):
    env.blob.delete(env.versions, keys.version_prefix(JOB, VERSION) + "labels/000003.txt")
    env.run()
    assert env.started[0]["request"]["images"] == ["000002.jpg"]
    assert env.document()["frames"] == {"evaluated": 1, "inSplit": 1, "sampled": False}


def test_above_the_frame_limit_an_even_deterministic_subset_is_scored_and_recorded(env):
    env.run(split="all", max_frames=3)
    first = env.started[0]["request"]["images"]
    assert first == ["000000.jpg", "000001.jpg", "000002.jpg"]
    assert env.document()["frames"] == {"evaluated": 3, "inSplit": 4, "sampled": True}
    env.started.clear()
    env.run(split="all", max_frames=3)
    assert env.started[0]["request"]["images"] == first


def test_the_spread_keeps_the_first_frame_and_never_repeats_one():
    assert handler._spread(list(range(10)), 4) == [0, 2, 5, 7]
    assert handler._spread([5, 6], 5) == [5, 6]
    assert len(set(handler._spread(list(range(1000)), 999))) == 999


def test_a_missed_object_makes_a_worst_frame_that_is_uploaded_as_a_clean_picture(env):
    result = env.run("miss-first")
    document = env.document()
    assert document["worst"][0]["misses"] == 1 and result["frames"] == 1
    frame = env.blob.download_bytes(env.container, keys.evaluation_frame_key(JOB, EVALUATION_ID, 1))
    assert frame.startswith(b"\xff\xd8\xff")
    assert env.written() == [keys.evaluation_document_key(JOB, EVALUATION_ID), keys.evaluation_frame_key(JOB, EVALUATION_ID, 1)]
    assert document["metrics"]["recall"] == 0.5


def test_the_runner_environment_holds_no_credential(env, monkeypatch):
    for name in ("AZURE_STORAGE_CONNECTION_STRING", "IDENTITY_ENDPOINT", "IDENTITY_HEADER", "AZURE_CLIENT_ID", "OCCIPLAB_RUN_TOKEN", "OCCIPLAB_WORKER_SECRET"):
        monkeypatch.setenv(name, "secret-value")
    env.run()
    runner_env = env.started[0]["env"]
    assert not [n for n in runner_env if n.upper().startswith(("AZURE_", "IDENTITY_", "OCCIPLAB_RUN", "OCCIPLAB_WORKER"))]
    assert "secret-value" not in " ".join(runner_env.values())
    assert runner_env["HOME"].replace("\\", "/").endswith("/runner/home")


def test_the_upload_is_tried_three_times(env, monkeypatch):
    real = type(env.blob).upload_stream
    attempts = []

    def flaky(self, stream, container, key, content_type=None, size_hint=None):
        attempts.append(key)
        if len(attempts) < 3:
            raise RuntimeError("storage unavailable")
        return real(self, stream, container, key, content_type=content_type, size_hint=size_hint)

    monkeypatch.setattr(type(env.blob), "upload_stream", flaky)
    env.run()
    assert attempts == [keys.evaluation_document_key(JOB, EVALUATION_ID)] * 3


def test_an_upload_that_fails_three_times_fails_the_attempt_so_it_can_be_retried(env, monkeypatch):
    def broken(self, *args, **kwargs):
        raise RuntimeError("storage unavailable")

    monkeypatch.setattr(type(env.blob), "upload_stream", broken)
    with pytest.raises(RuntimeError, match="storage unavailable"):
        env.run()


def test_the_handler_is_registered_for_the_kind():
    from training_worker.main import load_handlers

    assert load_handlers()[JobKind.MODEL_EVALUATE] is handler.run_evaluation


# -- the request, before any blob call ---------------------------------------------------------------------------------------------


OTHER_RUN = "train-ffffffffffffffffffffffffffffffff"
REFUSED = [
    pytest.param({"weights_key": keys.training_key(OTHER_RUN, "models/best.pt")}, FAILED, id="another run's weights key"),
    pytest.param({"weights_key": keys.training_key(RUN_ID, "models/last.pt")}, FAILED, id="another file of the run"),
    pytest.param({"evaluation_prefix": keys.evaluation_prefix("1002", EVALUATION_ID)}, FAILED, id="another job's prefix"),
    pytest.param({"evaluation_prefix": keys.evaluation_prefix(JOB, "ev_ffffffffffffffff")}, FAILED, id="another evaluation's prefix"),
    pytest.param({"evaluation_prefix": f"evaluations/{JOB}/"}, FAILED, id="the job's whole folder"),
    pytest.param({"version_prefix": keys.version_prefix("1002", VERSION)}, FAILED, id="another job's version"),
    pytest.param({"version_prefix": keys.version_prefix(JOB, "dsv_ffffffffffff")}, FAILED, id="another version than the id"),
    pytest.param({"family": "rfdetr.detect"}, handler.EVALUATION_UNSUPPORTED, id="a family that cannot be evaluated"),
    pytest.param({"family": "ultralytics.segment", "task": "segment"}, handler.EVALUATION_UNSUPPORTED, id="segmentation, not evaluated yet"),
    pytest.param({"family": "no.such.family"}, handler.EVALUATION_UNSUPPORTED, id="an unknown family"),
    pytest.param({"task": "segment"}, handler.EVALUATION_UNSUPPORTED, id="a task that is not the family's"),
    pytest.param({"weights_origin": "machine"}, FAILED, id="machine weights in the cloud"),
    pytest.param({"weights_origin": "elsewhere"}, FAILED, id="an unknown origin"),
    pytest.param({"evaluation_id": EVALUATION_ID + "\n"}, FAILED, id="an evaluation id with a newline"),
    pytest.param({"evaluation_id": "ev_0123456789ABCDEF"}, FAILED, id="an evaluation id in upper case"),
    pytest.param({"evaluation_id": "ev_ffffffffffffffff"}, FAILED, id="an id that is not the run's attempt"),
    pytest.param({"model_run_id": RUN_ID + "/.."}, FAILED, id="a run id with a path"),
    pytest.param({"version_id": "dsv_1"}, FAILED, id="a version id of another shape"),
    pytest.param({"weights_sha256": WEIGHTS_SHA.upper()}, FAILED, id="a checksum in upper case"),
    pytest.param({"image_size": 8}, FAILED, id="a size under the minimum"),
    pytest.param({"image_size": True}, FAILED, id="a boolean size"),
    pytest.param({"image_size": "640"}, FAILED, id="a size as text"),
    pytest.param({"max_frames": 0}, FAILED, id="no frames allowed"),
    pytest.param({"max_frames": 10**9}, FAILED, id="too many frames allowed"),
    pytest.param({"split": "test"}, FAILED, id="an unknown split"),
    pytest.param({"class_names": []}, FAILED, id="no class names"),
    pytest.param({"class_names": ["car", "car"]}, FAILED, id="a repeated class name"),
    pytest.param({"class_names": ["car\n"]}, FAILED, id="a class name with a control character"),
    pytest.param({"class_names": ["x" * 101]}, FAILED, id="a class name that is too long"),
    pytest.param({"class_names": "car"}, FAILED, id="class names as text"),
    pytest.param({"artifact_container": "other-container"}, FAILED, id="an artifact container that is not the worker's"),
    pytest.param({"version_container": "other-container"}, FAILED, id="a version container that is not the worker's"),
    pytest.param({"source_video": {"container": "other-container", "key": "1001/clip.mp4", "etag": None}}, handler.VIDEO_UNAVAILABLE, id="a video container that is not the worker's"),
    pytest.param({"artifact_container": "Training/../x"}, FAILED, id="a container that is not a name"),
    pytest.param({"source_video": {"container": "videos", "key": "../x.mp4", "etag": None}}, handler.VIDEO_UNAVAILABLE, id="a video key with a dot segment"),
    pytest.param({"source_video": None}, handler.VIDEO_UNAVAILABLE, id="no source video"),
    pytest.param({"evaluation_id": None}, FAILED, id="no evaluation id"),
]


@pytest.mark.parametrize("change, text", REFUSED)
def test_a_request_that_does_not_fit_the_workers_own_rules_is_refused_before_any_blob_call(env, change, text):
    with pytest.raises(NonRetryable) as refused:
        env.run(**change)
    assert refused.value.safe_message == text
    assert env.blob_calls == [] and env.downloads == [] and env.started == [] and env.written() == []


def test_a_missing_field_is_refused(env):
    request = env.request()
    del request["weights_key"]
    with pytest.raises(NonRetryable):
        handler.run_evaluation(env.context(request))
    assert env.blob_calls == []


def test_a_machine_worker_takes_machine_weights_and_a_cloud_worker_does_not(env, monkeypatch):
    monkeypatch.setenv("OCCIPLAB_RUN_DIR", "C:/connector/run" if os.name == "nt" else "/connector/run")
    assert env.run(weights_origin="machine")["document"] == "evaluation.json"


# -- the weights and the frames ----------------------------------------------------------------------------------------------------


def test_weights_with_another_hash_are_refused_and_no_frame_is_cut_or_video_fetched(env, monkeypatch):
    cut = []
    monkeypatch.setattr(handler, "cut_frames", lambda *args, **kwargs: cut.append(1))
    with pytest.raises(NonRetryable) as refused:
        env.run(weights_sha256="0" * 64)
    assert refused.value.safe_message == handler.WEIGHTS_CHANGED
    assert cut == [] and "1001/clip.mp4" not in env.downloads and env.started == [] and env.written() == []


def test_weights_that_changed_in_storage_are_refused(env):
    env.blob.upload_bytes(WEIGHTS + b"!", env.container, keys.training_key(RUN_ID, "models/best.pt"))
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == handler.WEIGHTS_CHANGED and env.started == []


def test_missing_weights_fail_without_a_frame_or_a_run(env):
    env.blob.delete(env.container, keys.training_key(RUN_ID, "models/best.pt"))
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == FAILED and env.downloads == [] and env.started == []


def test_weights_over_the_cap_are_not_downloaded(env, monkeypatch):
    monkeypatch.setattr(handler, "MAX_EXTERNAL_WEIGHTS_BYTES", len(WEIGHTS) - 1)
    with pytest.raises(NonRetryable):
        env.run()
    assert env.downloads == [] and env.started == []


def test_a_split_with_no_frame_fails_with_its_own_text_and_fetches_no_video(env):
    env.blob.upload_bytes(json.dumps({"train": [0, 1], "val": [9]}).encode(), env.versions, keys.version_prefix(JOB, VERSION) + "split.json")
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == handler.NO_FRAMES
    assert "1001/clip.mp4" not in env.downloads and env.started == []


def test_a_version_with_no_split_file_has_no_frames(env):
    env.blob.delete(env.versions, keys.version_prefix(JOB, VERSION) + "split.json")
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == handler.NO_FRAMES


def test_a_model_and_a_version_with_no_class_in_common_fail_before_the_video_is_fetched(env):
    with pytest.raises(NonRetryable) as refused:
        env.run(class_names=["truck"])
    assert refused.value.safe_message == FAILED and "1001/clip.mp4" not in env.downloads and env.started == []


def test_a_video_that_is_gone_fails_with_its_own_text(env):
    env.blob.delete(env.settings.blob.video_container, "1001/clip.mp4")
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == handler.VIDEO_UNAVAILABLE and env.started == []


def test_a_video_that_changed_since_it_was_checked_fails_with_its_own_text(env, tmp_path):
    clip = tmp_path / "other.mp4"
    _write_clip(clip, frames=5)
    request = env.request()
    env.blob.upload_bytes(clip.read_bytes(), env.settings.blob.video_container, "1001/clip.mp4")
    request["source_video"]["etag"] = "0" * 32
    with pytest.raises(NonRetryable) as refused:
        handler.run_evaluation(env.context(request))
    assert refused.value.safe_message == handler.VIDEO_UNAVAILABLE and env.started == []


def test_a_video_shorter_than_the_labels_fails_with_the_video_text(env, tmp_path):
    clip = tmp_path / "short.mp4"
    _write_clip(clip, frames=2)
    env.blob.upload_bytes(clip.read_bytes(), env.settings.blob.video_container, "1001/clip.mp4")
    with pytest.raises(NonRetryable) as refused:
        env.run(source_video={"container": env.settings.blob.video_container, "key": "1001/clip.mp4", "etag": None})
    assert refused.value.safe_message == handler.VIDEO_UNAVAILABLE


# -- the sandbox ---------------------------------------------------------------------------------------------------------------------


def _refuse_sandbox(monkeypatch, reason="no landlock"):
    monkeypatch.setattr(sandbox, "available", lambda connector=False: sandbox.SandboxStatus(False, sys.platform, "none", reason=reason))


def test_the_cloud_text_when_the_worker_cannot_confine_the_runner_and_nothing_is_downloaded(env, monkeypatch):
    _refuse_sandbox(monkeypatch)
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == handler.SANDBOX_UNAVAILABLE_EVALUATION
    assert env.blob_calls == [] and env.downloads == [] and env.started == []


def test_the_machine_text_never_tells_the_user_to_move_the_run_to_the_cloud(env, monkeypatch):
    monkeypatch.setenv("OCCIPLAB_RUN_DIR", "C:/connector/run" if os.name == "nt" else "/connector/run")
    _refuse_sandbox(monkeypatch)
    with pytest.raises(NonRetryable) as refused:
        env.run(weights_origin="machine")
    assert refused.value.safe_message == handler.SANDBOX_UNAVAILABLE_EVALUATION_MACHINE
    assert "cloud" not in refused.value.safe_message.lower() and env.blob_calls == [] and env.started == []


def test_a_boundary_that_cannot_be_made_downloads_nothing(env, monkeypatch):
    def refuse(run_id, data_dir, runner_dir):
        raise sandbox.SandboxUnavailableError("no container")

    monkeypatch.setattr(sandbox, "prepare_run", refuse)
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == handler.SANDBOX_UNAVAILABLE_EVALUATION and env.blob_calls == []


def test_a_worker_with_no_predict_runner_fails_closed_before_any_blob_call(env, monkeypatch):
    monkeypatch.delitem(runners.RUNNERS, "predict")
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == FAILED and env.blob_calls == []


def test_a_sandbox_the_launcher_refuses_stops_the_run_with_the_sandbox_text(env, monkeypatch):
    class Refused:
        group_clean = True
        returncode = None

        def wait_applied(self, timeout=10.0, should_stop=None):
            return sandbox.SandboxReport(False, reason="no landlock")

        def stop(self):
            return True

    monkeypatch.setattr(sandbox, "start", lambda *a, **k: Refused())
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == handler.SANDBOX_UNAVAILABLE_EVALUATION and env.written() == []


# -- what the runner leaves behind: everything fails the same closed way and uploads nothing ------------------------------------------


BAD_OUTPUT = [
    "failed", "crash", "missing-line", "repeated-line", "unknown-image", "permuted-names", "other-names", "extra-name", "no-names",
    "bad-class", "bad-box", "nan", "other-size", "too-many", "big-line", "empty",
]


@pytest.mark.parametrize("mode", BAD_OUTPUT)
def test_what_a_runner_leaves_that_does_not_hold_up_fails_the_evaluation_and_uploads_nothing(env, mode):
    with pytest.raises(NonRetryable) as refused:
        env.run(mode)
    assert refused.value.safe_message == FAILED
    assert env.written() == [] and len(env.started) == 1


@pytest.mark.parametrize("mode", ["symlink", "hardlink"])
def test_a_link_in_place_of_the_predictions_fails_the_evaluation(env, mode):
    try:
        with pytest.raises(NonRetryable) as refused:
            env.run(mode)
    except OSError:
        pytest.skip("this machine does not allow the stub to make links")
    assert refused.value.safe_message == FAILED and env.written() == []


def test_a_file_over_its_size_cap_is_refused_before_it_is_read(env, monkeypatch):
    monkeypatch.setattr(handler, "MAX_LINE_BYTES", 20)
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == FAILED and env.written() == []


def test_a_runner_that_never_ends_is_stopped_at_the_deadline(env, monkeypatch):
    monkeypatch.setattr(handler, "EVALUATION_DEADLINE_SECONDS", 0.5)
    with pytest.raises(NonRetryable) as refused:
        env.run("sleep")
    assert refused.value.safe_message == FAILED
    assert env.started[0]["process"].poll() is not None and env.written() == []


def test_a_runner_that_fills_its_output_folder_is_stopped(env, monkeypatch):
    monkeypatch.setattr(handler, "MAX_MODEL_OUT_BYTES", 4096)
    with pytest.raises(NonRetryable) as refused:
        env.run("grow")
    assert refused.value.safe_message == FAILED and env.started[0]["process"].poll() is not None


def test_cancel_stops_the_whole_group_and_uploads_nothing(env):
    env.mode["value"] = "sleep"
    cancel = threading.Event()
    ctx = env.context(cancel=cancel)
    threading.Timer(1.0, cancel.set).start()
    began = time.monotonic()
    with pytest.raises(Cancelled):
        handler.run_evaluation(ctx)
    assert time.monotonic() - began < 30
    assert env.started[0]["process"].poll() is not None and env.written() == []


def test_progress_goes_through_the_named_stages(env):
    stages = []
    ctx = env.context()
    real = ctx.report

    def spy(stage="", *args, **kwargs):
        stages.append(stage)
        return real(stage, *args, **kwargs)

    ctx.report = spy
    handler.run_evaluation(ctx)
    ordered = [s for i, s in enumerate(stages) if i == 0 or s != stages[i - 1]]
    assert ordered == ["preparing", "downloading", "staging", "cutting", "predicting", "scoring", "uploading"]


# -- the family seam -----------------------------------------------------------------------------------------------------------------


def _predicts(family_id: str) -> bool:
    factory = ADAPTERS.get(family_id)
    if factory is None:
        return False
    try:
        factory().predict_request(Path("w.pt"), Path("images"), ["000001.jpg"], 640, confidence=0.001, iou=0.7, max_detections=100)
    except PredictUnsupported:
        return False
    return True


def test_a_family_declares_evaluation_exactly_when_its_adapter_predicts():
    contract = load_training_contract()
    for family in contract.families:
        assert (family.evaluation is not None) == _predicts(family.id), family.id
    assert contract.family("rfdetr.detect").evaluation is None and "rfdetr.detect" not in ADAPTERS
    assert contract.family("ultralytics.detect").evaluation is not None


def test_the_detect_adapter_builds_the_ultralytics_request_and_core_checks_it():
    request = adapter_for("ultralytics.detect").predict_request(
        Path("w/best.pt"), Path("images"), ["000001.jpg", "000002.jpg"], 640, confidence=0.001, iou=0.7, max_detections=100,
    )
    assert request["predictor"] == "ultralytics" and request["task"] == "detect" and request["mode"] == "predict"
    assert request["images"] == ["000001.jpg", "000002.jpg"] and request["device"] == "auto"
    assert request["weights"] == str(Path("w/best.pt")) and request["image_dir"] == str(Path("images"))
    with pytest.raises(ValueError):
        adapter_for("ultralytics.detect").predict_request(Path("w"), Path("i"), ["../x.jpg"], 640, confidence=0.001, iou=0.7, max_detections=100)
    with pytest.raises(ValueError):
        adapter_for("ultralytics.detect").predict_request(Path("w"), Path("i"), ["a.jpg"], 640, confidence=2, iou=0.7, max_detections=100)


@pytest.mark.parametrize("family", ["ultralytics.segment", "ultralytics.obb", "ultralytics.classify"])
def test_the_other_ultralytics_families_do_not_predict_yet(family):
    with pytest.raises(PredictUnsupported):
        adapter_for(family).predict_request(Path("w"), Path("i"), ["a.jpg"], 640, confidence=0.001, iou=0.7, max_detections=100)


def test_a_video_larger_than_the_cap_is_refused_before_it_is_downloaded(env, monkeypatch):
    monkeypatch.setattr(handler, "MAX_VIDEO_BYTES", 10)
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == handler.VIDEO_UNAVAILABLE and "1001/clip.mp4" not in env.downloads and env.started == []


def test_a_split_file_larger_than_the_cap_is_refused_before_it_is_downloaded(env, monkeypatch):
    monkeypatch.setattr(handler, "MAX_SPLIT_BYTES", 2)
    with pytest.raises(NonRetryable) as refused:
        env.run()
    assert refused.value.safe_message == FAILED and not any(k.endswith("split.json") for k in env.downloads) and env.started == []


def test_text_from_the_request_is_quoted_and_printable_in_the_log(env, capsys):
    with pytest.raises(NonRetryable):
        env.run(evaluation_id="bad\nid\x1b[31m")
    out = capsys.readouterr().out
    assert "\x1b" not in out and out.count("\n") == 1
