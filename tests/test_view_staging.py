"""What the handler stages for each dataset layout: masks only when the layout needs them, and the view core builds from them."""

import json
import threading

import pytest
from test_stub_runner import _write_clip

from cvf_core.queue.messages import JobKind
from cvf_core.testing.offload import assert_offloadable
from cvf_core.worker import job_io
from cvf_core.worker.runner import NonRetryable, RunContext
from training_worker.handlers import training as training_handler

JOB = "1001"
PREFIX = f"{JOB}/dsv_1/"
# A 20 x 20 square at (10, 10) in a 64 x 48 frame, as a YOLO row.
ROW = "0 0.312500 0.416667 0.312500 0.416667"
MOVED_ROW = "0 0.800000 0.800000 0.100000 0.100000"


def _mask_png() -> bytes:
    import io

    import numpy as np
    from PIL import Image

    array = np.zeros((48, 64), dtype=np.uint8)
    array[10:30, 10:30] = 255
    out = io.BytesIO()
    Image.fromarray(array).save(out, format="PNG")
    return out.getvalue()


def _version_files(*, second_row: str = ROW) -> dict[str, bytes]:
    return {
        "objects.json": json.dumps([{"object_id": 1, "class_id": 0, "class_name": "car"}]).encode(),
        "split.json": json.dumps({"train": [0], "val": [1]}).encode(),
        "labels/000000.txt": (ROW + "\n").encode(),
        "labels/000001.txt": (second_row + "\n").encode(),
        "masks/000000_obj1.png": _mask_png(),
        "masks/000001_obj1.png": _mask_png(),
    }


def _request(container: str, **extra) -> dict:
    return {
        "run_id": "train-seg1", "tenant_id": "1", "dataset_job_id": JOB, "version_container": container,
        "version_prefix": PREFIX, "source_video": {"container": "source-videos", "key": "1001/clip.mp4", "etag": None},
        "dataset_masks": "masks/", **extra,
    }


@pytest.fixture()
def seeded(worker_env, monkeypatch, tmp_path):
    monkeypatch.setattr(job_io, "_blob_client", lambda: worker_env.blob_client)
    blob, settings = worker_env.blob_client, worker_env.settings
    clip = tmp_path / "clip.mp4"
    _write_clip(clip)
    blob.upload_bytes(clip.read_bytes(), settings.blob.video_container, "1001/clip.mp4")

    def seed(files: dict[str, bytes]) -> dict:
        for name, data in files.items():
            blob.upload_bytes(data, settings.blob.dataset_version_container, f"{PREFIX}{name}")
        request = _request(settings.blob.dataset_version_container)
        request["source_video"] = {
            "container": settings.blob.video_container, "key": "1001/clip.mp4",
            "etag": blob.get_properties(settings.blob.video_container, "1001/clip.mp4")["etag"],
        }
        return request

    return seed


def _ctx(request):
    ctx = RunContext(JOB, "train-seg1", JobKind.TRAINING_RUN, request, threading.Event())
    ctx.events = []
    ctx._emit = ctx.events.append
    return ctx


def _stage(request, tmp_path, layout):
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    ctx = _ctx(request)
    training_handler._fetch_source_video(request, scratch, "train-seg1")
    return training_handler.stage_training_view(request, scratch, ctx, layout), ctx, scratch


def test_a_segment_request_stages_masks_and_builds_polygon_labels(seeded, tmp_path):
    request = seeded(_version_files())

    staged, ctx, scratch = _stage(request, tmp_path, "yolo-polygons")

    assert sorted(p.name for p in (scratch / "version" / "masks").glob("*.png")) == ["000000_obj1.png", "000001_obj1.png"]
    rows = (staged.data_dir / "labels" / "000000.txt").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1
    numbers = rows[0].split()
    assert numbers[0] == "0" and len(numbers) >= 7 and len(numbers) % 2 == 1  # a class id and at least three x y pairs
    assert all(0.0 <= float(v) <= 1.0 for v in numbers[1:])
    assert (staged.data_dir / "data.yaml").is_file() and (staged.data_dir / "split.json").is_file()
    assert (staged.summary.label_files, staged.summary.instances, staged.summary.left_out) == (2, 2, {})
    assert staged.summary.mean_iou >= 0.95
    [message] = [e["message"] for e in ctx.events if e["message"].startswith("Outlines")]
    assert message.startswith("Outlines made from 2 masks; they match the masks at ") and message.endswith("% on average.")


def test_a_detect_request_does_not_stage_masks(seeded, tmp_path):
    request = seeded(_version_files())

    staged, ctx, scratch = _stage(request, tmp_path, "yolo-boxes")

    assert not (scratch / "version" / "masks").exists()
    assert sorted(p.name for p in (staged.data_dir / "labels").glob("*.txt")) == ["000000.txt", "000001.txt"]
    assert not [e for e in ctx.events if e["message"].startswith("Outlines")]


def test_a_layout_that_needs_masks_refuses_a_request_without_them(seeded, tmp_path):
    request = seeded(_version_files())
    del request["dataset_masks"]

    with pytest.raises(NonRetryable) as caught:
        _stage(request, tmp_path, "yolo-polygons")

    assert caught.value.safe_message == training_handler.NO_MASKS


def test_a_frame_whose_box_was_corrected_away_from_its_mask_is_left_out_and_said_so(seeded, tmp_path):
    files = _version_files(second_row=MOVED_ROW)
    files["split.json"] = json.dumps({"train": [1], "val": [0]}).encode()
    request = seeded(files)

    staged, ctx, _ = _stage(request, tmp_path, "yolo-polygons")

    assert staged.summary.label_files == 1 and staged.summary.left_out == {"box-without-outline": 1}
    assert not (staged.data_dir / "labels" / "000001.txt").exists()
    [message] = [e["message"] for e in ctx.events if e["message"].startswith("Outlines")]
    assert message.endswith("1 frame left out because a corrected box has no matching outline.")


def test_when_every_frame_is_left_out_the_run_is_refused(seeded, tmp_path):
    files = _version_files()
    files["labels/000000.txt"] = (MOVED_ROW + "\n").encode()
    files["labels/000001.txt"] = (MOVED_ROW + "\n").encode()
    request = seeded(files)

    with pytest.raises(NonRetryable) as caught:
        _stage(request, tmp_path, "yolo-polygons")

    assert caught.value.safe_message == training_handler.NO_OUTLINES


def test_a_draft_dataset_cannot_feed_a_layout_other_than_boxes(seeded, tmp_path):
    request = seeded(_version_files())
    del request["version_prefix"]

    with pytest.raises(NonRetryable) as caught:
        training_handler.stage_training_view(request, tmp_path, _ctx(request), "yolo-polygons")

    assert caught.value.safe_message == training_handler.NEEDS_VERSION


def test_the_outline_message_for_several_reasons_and_for_no_masks():
    from cvf_core.domain.dataset_views import ViewSummary

    several = ViewSummary(10, 1284, 0.971, 0.9, {"box-without-outline": 4, "unusable-mask": 2})
    assert training_handler.outline_summary_message(several) == (
        "Outlines made from 1,284 masks; they match the masks at 97% on average. "
        "6 frames left out: 4 because a corrected box has no matching outline, 2 because a mask could not be traced to an outline."
    )
    assert training_handler.outline_summary_message(ViewSummary(0, 0, None, None, {})) == "Outlines made from 0 masks."


def test_the_segment_staging_reads_only_what_the_workload_grants(tmp_path, monkeypatch):
    """Through core's offload kit: masks are readable with ``dataset_masks``, and manifest.json is never read."""
    from test_offload_conformance import VERSION_CONTAINER

    files = _version_files()
    files["manifest.json"] = b"{}"  # outside the grant: reading it would be a scope violation
    request = _request(VERSION_CONTAINER)
    request["source_video"] = {"container": "source-videos", "key": "1001/clip.mp4", "etag": "x"}
    clip = tmp_path / "clip.mp4"
    _write_clip(clip)
    outcome = {}

    def handler(ctx, env):
        store = env.blob._store
        store.upload_bytes(clip.read_bytes(), "source-videos", "1001/clip.mp4")
        for name, data in files.items():
            store.upload_bytes(data, VERSION_CONTAINER, f"{PREFIX}{name}")
        ctx.request["source_video"]["etag"] = store.get_properties("source-videos", "1001/clip.mp4")["etag"]
        scratch = tmp_path / "kit-scratch"
        scratch.mkdir(exist_ok=True)
        training_handler._fetch_source_video(ctx.request, scratch, "train-seg1")
        staged = training_handler.stage_training_view(ctx.request, scratch, ctx, "yolo-polygons")
        outcome["instances"] = staged.summary.instances
        return {"modelPath": "blob://x/y"}

    assert_offloadable(JobKind.TRAINING_RUN, handler, request, job_id=JOB, run_id="train-seg1")
    assert outcome["instances"] == 2
