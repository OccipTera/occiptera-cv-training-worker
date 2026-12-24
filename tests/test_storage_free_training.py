"""The training process touches no storage: its handler fetches the source video and uploads the weights."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cvf_core.worker.runner import NonRetryable


@pytest.fixture()
def handler(worker_env, monkeypatch):
    from training_worker.handlers import training

    monkeypatch.setattr(training, "legacy_blob_client", lambda: worker_env.blob_client)
    return training


def test_the_source_video_is_fetched_pinned_to_the_checked_version(tmp_path, worker_env, handler):
    blob = worker_env.blob_client
    blob.ensure_containers(["source-videos"])
    blob.upload_bytes(b"video-bytes", "source-videos", "1001/clip.mp4")
    etag = blob.get_properties("source-videos", "1001/clip.mp4")["etag"]
    request = {"source_video": {"container": "source-videos", "key": "1001/clip.mp4", "etag": etag}}
    handler._fetch_source_video(request, tmp_path, "train-x")
    local = Path(request["source_video"]["local_path"])
    assert local.read_bytes() == b"video-bytes" and request["source_video"]["key"] == "1001/clip.mp4"


def test_a_video_that_changed_after_it_was_checked_ends_the_run_with_the_modified_message(tmp_path, worker_env, handler):
    blob = worker_env.blob_client
    blob.ensure_containers(["source-videos"])
    blob.upload_bytes(b"video-bytes", "source-videos", "1001/clip.mp4")
    request = {"source_video": {"container": "source-videos", "key": "1001/clip.mp4", "etag": "not-the-current-version"}}
    with pytest.raises(NonRetryable) as stop:
        handler._fetch_source_video(request, tmp_path, "train-x")
    assert "local_path" not in request["source_video"]
    from cvf_core.domain.training_errors import classify_training_error

    assert stop.value.safe_message == classify_training_error("The source video changed (video.modified).")


def test_no_source_video_means_nothing_to_fetch(tmp_path, worker_env, handler):
    request = {}
    handler._fetch_source_video(request, tmp_path, "train-x")
    assert request == {}


def test_the_weights_are_uploaded_to_the_key_the_run_id_dictates(tmp_path, worker_env, handler):
    from cvf_core.blob import keys

    blob = worker_env.blob_client
    blob.ensure_containers(["models"])
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    key = keys.training_key("train-abc", "models/best.pt")
    request = {"artifact_container": "models", "artifact_key": key}
    handler._publish_weights(request, "train-abc", {"bestWeightsFile": str(weights)})
    assert blob.download_bytes("models", key) == b"weights"


def test_weights_for_another_run_or_without_a_container_are_refused(tmp_path, worker_env, handler):
    from cvf_core.blob import keys

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    other = keys.training_key("train-other", "models/best.pt")
    with pytest.raises(NonRetryable):
        handler._publish_weights({"artifact_container": "models", "artifact_key": other}, "train-abc",
                                 {"bestWeightsFile": str(weights)})
    mine = keys.training_key("train-abc", "models/best.pt")
    with pytest.raises(NonRetryable):
        handler._publish_weights({"artifact_key": mine}, "train-abc", {"bestWeightsFile": str(weights)})


def test_an_older_process_that_published_itself_leaves_nothing_to_upload(tmp_path, worker_env, handler):
    handler._publish_weights({"artifact_container": "models", "artifact_key": "x"}, "train-abc", {"status": "completed"})


def test_a_video_the_parent_handed_over_is_used_and_freed_once_the_frames_are_cut(tmp_path, worker_env):
    from tests.test_training_worker import _labelled_dataset, _write_clip
    from training_worker import train_yolo as tw

    clip = tmp_path / "clip.mp4"
    _write_clip(clip)
    data_dir, data_yaml = _labelled_dataset(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    # blob=None: this process must not need any storage client.
    tw._rebuild_images({"container": "c", "key": "k", "local_path": str(clip)}, data_dir, data_yaml, scratch, None,
                       tmp_path / "log.jsonl", "train-x")
    assert any((data_dir / "images").rglob("*.jpg"))
    assert not clip.exists()  # several GB are not held through hours of training


def test_no_module_of_the_training_worker_builds_a_storage_client_itself():
    root = Path(__file__).resolve().parents[1] / "training_worker"
    offenders = [
        f"{path.name}:{number}"
        for path in root.rglob("*.py")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if re.search(r"\bbuild_blob_client\(", line) and not line.lstrip().startswith("#")
    ]
    assert offenders == []
