"""The training worker prepares its own labels (plan 06 §3.7)."""

import threading
from pathlib import Path

import pytest

from foundry_api.dispatch.messages import JobKind
from foundry_api.tests.test_training_routes import _make_dataset
from workers.handlers.training import NO_LABELS, prepare_training_data
from workers.runner import NonRetryable, RunContext
from workers.services import tracking_service as legacy


def _ctx():
    return RunContext("job-1", "train-x", JobKind.TRAINING_RUN, {}, threading.Event())


def _request(container):
    return {"dataset_job_id": "job-1", "dataset_container": container.settings.blob.dataset_container}


@pytest.fixture()
def blob(fake_container, monkeypatch):
    monkeypatch.setattr(legacy, "_blob_client", lambda: fake_container.blob_client)
    return fake_container


def test_labels_are_built_from_the_dataset_with_review_overrides_applied(blob, tmp_path):
    _make_dataset(blob, Path(blob.settings.upload_dir), "job-1", with_overrides=True)
    data_dir, count = prepare_training_data(_request(blob), tmp_path, _ctx())

    assert count == 2 and (data_dir / "data.yaml").is_file()
    # Frame 0 had overrides: obj1 moved to (20,30,40,50), obj2 deleted.
    lines = [line for line in (data_dir / "labels" / "000000.txt").read_text().splitlines() if line.strip()]
    assert len(lines) == 1
    parts = lines[0].split()
    assert parts[0] == "0" and parts[1:5] == ["0.125000", "0.229167", "0.125000", "0.208333"]
    # Frame 1 had no overrides: copied verbatim.
    assert (data_dir / "labels" / "000001.txt").read_text() == "0 0.078125 0.166667 0.093750 0.166667"
    # Images are not built here: the training worker cuts them from the source video.
    assert not list((data_dir / "images").rglob("*.jpg")) if (data_dir / "images").exists() else True


def test_a_job_without_a_dataset_cannot_be_prepared(blob, tmp_path):
    with pytest.raises(NonRetryable, match="no dataset"):
        prepare_training_data(_request(blob), tmp_path, _ctx())


def test_a_dataset_whose_labels_are_all_overridden_away_is_refused(blob, tmp_path):
    import json

    from foundry_api.blob import keys

    _make_dataset(blob, Path(blob.settings.upload_dir), "job-1")
    # Exclude every frame in Review.
    blob.blob_client.upload_bytes(
        json.dumps({"ignoredFrames": [0, 1]}).encode(), blob.settings.blob.dataset_container,
        keys.dataset_key("job-1", "review/exclusions.json"), "application/json",
    )
    with pytest.raises(NonRetryable) as caught:
        prepare_training_data(_request(blob), tmp_path, _ctx())
    assert caught.value.safe_message == NO_LABELS
