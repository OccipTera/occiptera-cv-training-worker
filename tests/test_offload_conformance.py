"""Offload conformance: the real training handler runs through core's kit
(``assert_offloadable``) in assigned mode, with the kind's declared scope enforced
by the fake broker (design 01 §2.3). The heavy parts are faked — the YOLO child
process (and with it the frame cutting) — but the dataset staging, the source
video download and the weights publish are the handler's own code against the
kit's scope-enforcing client, so a handler that reaches outside its scope fails
here instead of on a user's machine.
"""

import json
import re
from pathlib import Path

import pytest

from cvf_core.blob import keys
from cvf_core.domain.workloads import WORKLOADS_PATH, parse_workloads, scope_for
from cvf_core.queue.messages import JobKind
from cvf_core.testing.offload import ScopeViolation, assert_offloadable
from training_worker.handlers import training as training_handler

# The real container names the API writes into the request (core defaults).
VIDEO_CONTAINER = "source-videos"
DATASET_CONTAINER = "tracking-datasets"
VERSION_CONTAINER = "dataset-versions"
TRAINING_CONTAINER = "training-artifacts"

JOB_ID = "1001"
RUN_ID = "train-abc123"
VIDEO_KEY = "1001/clip.mp4"
VERSION_ID = "dsv_1"
VERSION_PREFIX = f"{JOB_ID}/{VERSION_ID}/"
ARTIFACT_KEY = keys.training_key(RUN_ID, "models/best.pt")

# A two-frame, one-class dataset: the labels the child would train on, and the
# objects.json the class remap reads.
DATASET_FILES = (
    ("objects.json", json.dumps([{"object_id": 1, "class_id": 0, "class_name": "car"}]).encode()),
    ("labels/000000.txt", b"0 0.5 0.5 0.2 0.2\n"),
    ("labels/000001.txt", b"0 0.5 0.5 0.2 0.2\n"),
)

# The published version's files under dataset-versions/{prefix}: the handler may
# read only objects.json, split.json and labels/ (the descriptor's ``only`` rule).
VERSION_FILES = (
    ("objects.json", json.dumps([{"object_id": 1, "class_id": 0, "class_name": "car"}]).encode()),
    ("split.json", json.dumps({"train": [0], "val": [1]}).encode()),
    ("labels/000000.txt", b"0 0.5 0.5 0.2 0.2\n"),
    ("labels/000001.txt", b"0 0.5 0.5 0.2 0.2\n"),
    # Outside the declared scope: the handler must never read it.
    ("manifest.json", b"{}"),
)


# -- the request fixtures: shaped as the API writes them ----------------------


def _training_request(*, version: bool):
    """The training request document (start_training).

    ``version`` picks the path: a run on a published dataset version (the API's
    current shape) or a run queued before versions existed (no ``version_prefix``;
    it trains on the draft, as before).
    """
    request = {
        "run_id": RUN_ID,
        "tenant_id": "1",
        "dataset_job_id": JOB_ID,
        "dataset_container": DATASET_CONTAINER,
        "data_container": TRAINING_CONTAINER,
        "artifact_container": TRAINING_CONTAINER,
        "artifact_key": ARTIFACT_KEY,
        "source_video": {"container": VIDEO_CONTAINER, "key": VIDEO_KEY, "etag": "etag-1"},
        "modelId": "yolo26n",
        "task": "detect",
        "epochs": 1,
        "batchSize": 4,
        "imgsz": 640,
    }
    if version:
        request.update({
            "version_id": VERSION_ID,
            "version_container": VERSION_CONTAINER,
            "version_prefix": VERSION_PREFIX,
        })
    return request


# -- the fake: the YOLO child process -----------------------------------------


class FakeTrainingProcess:
    """The training child (train_yolo.py as a subprocess): it writes the
    ``result.json`` the handler reads — status completed, the best weights
    pointing at a small file it leaves in the run's scratch — and one log line.
    No model is loaded and no frame is cut."""

    def __init__(self, args):
        self.args = args
        self.returncode = 0
        request_file, result_file, log_file = Path(args[-3]), Path(args[-2]), Path(args[-1])
        request = json.loads(request_file.read_text(encoding="utf-8"))
        model_dir = Path(request["local_model_dir"])
        model_dir.mkdir(parents=True, exist_ok=True)
        weights = model_dir / "best.pt"
        weights.write_bytes(b"fake-weights")
        result_file.write_text(json.dumps({
            "status": "completed",
            "bestWeightsFile": str(weights),
            "modelPath": f"blob://{TRAINING_CONTAINER}/{ARTIFACT_KEY}",
            "metrics": {"val_mAP50": 0.5},
        }), encoding="utf-8")
        log_file.write_text(
            json.dumps({"level": "info", "event": "training.progress", "message": "Epoch 1/1 completed",
                        "percent": 100.0, "curated": True}) + "\n",
            encoding="utf-8",
        )

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9


# -- the conformance tests ----------------------------------------------------


def _seed_inputs(store, request):
    """The run's inputs in the kit's fake store, under the real container names:
    the source video, and the dataset (the draft, or the published version).

    The video's etag is the one the fake store really pins (the handler
    downloads with the request's etag, exactly as the API writes the version
    the media check validated)."""
    store.upload_bytes(b"fake-video-bytes", VIDEO_CONTAINER, VIDEO_KEY)
    request["source_video"] = {
        **request["source_video"],
        "etag": store.get_properties(VIDEO_CONTAINER, VIDEO_KEY)["etag"],
    }
    if request.get("version_prefix"):
        for relative, data in VERSION_FILES:
            store.upload_bytes(data, VERSION_CONTAINER, f"{request['version_prefix']}{relative}")
    else:
        for relative, data in DATASET_FILES:
            store.upload_bytes(data, DATASET_CONTAINER, f"{request['dataset_job_id']}/{relative}")


def _run_and_require_completion(ctx, env):
    """The kit's conformance legs, plus the proof that the happy-path leg really
    completed: the kit reports a crashed handler as a failed run without raising,
    so a fixture whose handler dies early would pass otherwise."""
    _seed_inputs(env.blob._store, ctx.request)
    result = training_handler.run_training(ctx)
    if not ctx.cancelled:
        assert result is not None, "the happy-path leg must complete the run"
        assert result.get("modelPath"), "a completed training run must report its model"
    return result


def _install_fakes(monkeypatch):
    monkeypatch.setattr(
        training_handler.subprocess, "Popen",
        lambda args, **kwargs: FakeTrainingProcess(args),
    )


def test_the_draft_path_training_handler_passes_the_offload_conformance(monkeypatch):
    """The real run_training on a draft dataset (dataset staging, video download,
    weights publish) in assigned mode touches only what training.run declares."""
    _install_fakes(monkeypatch)
    assert_offloadable(JobKind.TRAINING_RUN, _run_and_require_completion,
                       _training_request(version=False), job_id=JOB_ID, run_id=RUN_ID)


@pytest.mark.xfail(
    strict=True,
    reason="the version path stages via list_blobs of the whole version prefix, "
           "but the descriptor grants it only file by file (only: objects.json, "
           "split.json, labels/); training_worker/handlers/training.py:129 "
           "(prepare_training_data) would be refused by the broker on a user's machine",
)
def test_the_version_path_training_handler_passes_the_offload_conformance(monkeypatch):
    """The real run_training on a published dataset version (only objects.json,
    split.json and labels/ of the version prefix) touches only what training.run
    declares."""
    _install_fakes(monkeypatch)
    assert_offloadable(JobKind.TRAINING_RUN, _run_and_require_completion,
                       _training_request(version=True), job_id=JOB_ID, run_id=RUN_ID)


def test_the_version_scope_grants_the_files_but_not_the_prefix_list():
    """What the xfail above pins, as a plain assertion: the descriptor grants the
    version's files by name, but the ``list_blobs`` of the whole prefix the
    handler's staging performs is outside the scope."""
    scope = scope_for(JobKind.TRAINING_RUN, _training_request(version=True), JOB_ID, RUN_ID)
    assert not scope.allows("dataset-versions", VERSION_PREFIX, "read")
    assert scope.allows("dataset-versions", f"{VERSION_PREFIX}objects.json", "read")
    assert scope.allows("dataset-versions", f"{VERSION_PREFIX}split.json", "read")
    assert scope.allows("dataset-versions", f"{VERSION_PREFIX}labels/000000.txt", "read")
    assert not scope.allows("dataset-versions", f"{VERSION_PREFIX}manifest.json", "read")


def test_the_training_fixture_is_not_vacuous_when_the_training_write_rule_is_removed(monkeypatch):
    """With the descriptor's training write rule gone, the same handler run fails
    with the kit's scope error: the fixture really exercises the declared scope."""
    import cvf_core.domain.workloads as workloads

    text = WORKLOADS_PATH.read_text(encoding="utf-8")
    # Empty the training.run write rules (the ``write:`` of the training.run
    # entry, not the tracking entries' first one): the descriptor stays valid
    # but grants no write at all.
    pattern = r"(?m)^(  training\.run:\n(?:^    .*\n)*?)^      write:\n(?:^        - \{.*\}\n)*"
    changed = re.sub(pattern, r"\1      write: []\n", text, count=1)
    assert changed != text
    monkeypatch.setattr(workloads, "load_workloads", lambda: parse_workloads(changed))

    _install_fakes(monkeypatch)
    with pytest.raises(ScopeViolation, match="write .* is outside the scope"):
        assert_offloadable(JobKind.TRAINING_RUN, _run_and_require_completion,
                           _training_request(version=False), job_id=JOB_ID, run_id=RUN_ID)
