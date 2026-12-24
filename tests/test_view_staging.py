"""What the handler stages for each dataset layout: masks only when the layout needs them, and the view core builds from them."""

import json
import threading
from types import SimpleNamespace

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


def _messages(summary):
    return [line for line, _ in training_handler.outline_summary_lines(summary)]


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
    messages = [e["message"] for e in ctx.events if e["event"] == "training.prepared"]
    assert messages[0].startswith("Outlines made from 1 masks; they match the masks at ")
    assert messages[-1] == "1 frame left out because a corrected box has no matching outline."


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


def test_the_outline_messages_for_several_reasons_and_for_no_masks():
    from cvf_core.domain.dataset_views import ViewSummary

    several = ViewSummary(10, 1284, 0.971, 0.9, {"box-without-outline": 4, "unusable-mask": 2})
    assert _messages(several) == [
        "Outlines made from 1,284 masks; they match the masks at 97% on average.",
        "6 frames left out: 4 because a corrected box has no matching outline, 2 because a mask could not be traced to an outline.",
    ]
    assert _messages(ViewSummary(0, 0, None, None, {})) == ["Outlines made from 0 masks."]


def test_the_part_counts_form_their_own_line_between_the_match_line_and_the_left_out_line():
    """12 dropped, 31 multi, one left-out reason x 6: three separate lines, the counts formatted with separators."""
    summary = SimpleNamespace(
        label_files=2, instances=1284, mean_iou=0.97, min_iou=None,
        left_out={"box-without-outline": 6}, parts_dropped=12, multi_part=31,
    )
    assert _messages(summary) == [
        "Outlines made from 1,284 masks; they match the masks at 97% on average.",
        "12 masks had specks removed; 31 were in several pieces and were joined.",
        "6 frames left out because a corrected box has no matching outline.",
    ]


def test_the_three_lines_arrive_as_three_prepared_events(seeded, tmp_path, monkeypatch):
    """stage_training_view emits each summary line as its own training.prepared event, in order."""
    import cvf_core.domain.dataset_views as dataset_views

    summary = SimpleNamespace(
        label_files=2, instances=1284, mean_iou=0.97, min_iou=None,
        left_out={"box-without-outline": 6}, parts_dropped=12, multi_part=31,
    )
    monkeypatch.setattr(dataset_views, "build_view", lambda layout, version_dir, data_dir: summary)
    request = seeded(_version_files())

    staged, ctx, _ = _stage(request, tmp_path, "yolo-polygons")

    assert staged.summary is summary
    prepared = [e for e in ctx.events if e["event"] == "training.prepared"]
    assert [e["message"] for e in prepared] == [
        "Outlines made from 1,284 masks; they match the masks at 97% on average.",
        "12 masks had specks removed; 31 were in several pieces and were joined.",
        "6 frames left out because a corrected box has no matching outline.",
    ]
    assert [e["data"] for e in prepared] == [
        {"maskCount": 1284, "maskMatchPercent": 97},
        {"masksSpecked": 12, "masksMultiPart": 31},
        {"framesLeftOut": 6, "leftOutBoxWithoutOutline": 6},
    ]


def test_the_numbers_of_every_left_out_reason_and_large_counts_with_separators():
    summary = SimpleNamespace(
        label_files=1, instances=3, mean_iou=None, min_iou=None, parts_dropped=0, multi_part=0,
        left_out={"box-without-outline": 1200, "missing-mask": 2, "unusable-mask": 3, "<a>": 4, "<b>": 5},
    )
    lines = training_handler.outline_summary_lines(summary)
    assert lines == [
        ("Outlines made from 3 masks.", {"maskCount": 3}),
        (
            "1,214 frames left out: 1,200 because a corrected box has no matching outline, "
            "2 because the number of masks and boxes differs, 3 because a mask could not be traced to an outline, "
            "9 because of another reason.",
            {
                "framesLeftOut": 1214, "leftOutBoxWithoutOutline": 1200, "leftOutMissingMask": 2,
                "leftOutUnusableMask": 3, "leftOutOtherReason": 9,
            },
        ),
    ]


def test_an_unknown_left_out_reason_reads_of_another_reason_and_the_key_never_appears():
    """A left-out key that is not in _LEFT_OUT_REASONS is summed into one entry, after the known reasons."""
    summary = SimpleNamespace(
        label_files=1, instances=3, mean_iou=None, min_iou=None,
        left_out={"<script>": 2, "box-without-outline": 1}, parts_dropped=0, multi_part=0,
    )
    lines = _messages(summary)
    assert lines == [
        "Outlines made from 3 masks.",
        "3 frames left out: 1 because a corrected box has no matching outline, 2 because of another reason.",
    ]
    assert not any("<script>" in line for line in lines)

    only_unknown = SimpleNamespace(
        label_files=1, instances=1, mean_iou=None, min_iou=None,
        left_out={"<script>": 1}, parts_dropped=0, multi_part=0,
    )
    assert _messages(only_unknown) == [
        "Outlines made from 1 masks.",
        "1 frame left out because of another reason.",
    ]


def test_a_mean_iou_that_is_not_a_number_does_not_raise():
    """NaN and inf read like None: the count line without the match percentage."""
    for mean_iou in (float("nan"), float("inf"), None):
        summary = SimpleNamespace(
            label_files=1, instances=1284, mean_iou=mean_iou, min_iou=None,
            left_out={}, parts_dropped=0, multi_part=0,
        )
        assert _messages(summary) == ["Outlines made from 1,284 masks."]


def test_the_part_line_forms_and_a_summary_without_the_part_counts():
    """Only-dropped, only-multi and singular forms; a summary without the two attributes gives no second line."""
    def summary(**extra):
        fields = {"label_files": 1, "instances": 0, "mean_iou": None, "min_iou": None, "left_out": {}}
        fields.update(extra)
        return SimpleNamespace(**fields)

    assert _messages(summary(parts_dropped=12)) == [
        "Outlines made from 0 masks.", "12 masks had specks removed.",
    ]
    assert _messages(summary(multi_part=31)) == [
        "Outlines made from 0 masks.", "31 masks were in several pieces and were joined.",
    ]
    assert _messages(summary(parts_dropped=1)) == [
        "Outlines made from 0 masks.", "1 mask had specks removed.",
    ]
    assert _messages(summary(multi_part=1)) == [
        "Outlines made from 0 masks.", "1 mask was in several pieces and was joined.",
    ]
    assert _messages(summary(parts_dropped=1, multi_part=1)) == [
        "Outlines made from 0 masks.", "1 mask had specks removed; 1 was in several pieces and was joined.",
    ]
    assert _messages(summary()) == ["Outlines made from 0 masks."]
    assert _messages(summary(parts_dropped=1200, multi_part=3100)) == [
        "Outlines made from 0 masks.", "1,200 masks had specks removed; 3,100 were in several pieces and were joined.",
    ]


def test_a_view_that_cannot_be_built_fails_with_the_fixed_message(seeded, tmp_path, monkeypatch, capsys):
    """A ValueError from build_view that is not about left-out frames fails with the fixed message; its text goes to the worker log only."""
    import cvf_core.domain.dataset_views as dataset_views

    def refuse(layout, version_dir, data_dir):
        raise ValueError("secret text")

    monkeypatch.setattr(dataset_views, "build_view", refuse)
    request = seeded(_version_files())

    with pytest.raises(NonRetryable) as caught:
        _stage(request, tmp_path, "yolo-polygons")

    assert caught.value.safe_message == training_handler.VIEW_NOT_BUILT
    assert "secret text" not in caught.value.safe_message
    assert "[training train-seg1] secret text" in capsys.readouterr().out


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


# -- the oriented-box view ----------------------------------------------------


def test_an_obb_request_stages_masks_and_builds_rotated_box_labels(seeded, tmp_path):
    request = seeded(_version_files())

    staged, ctx, scratch = _stage(request, tmp_path, "yolo-obb")

    assert sorted(p.name for p in (scratch / "version" / "masks").glob("*.png")) == ["000000_obj1.png", "000001_obj1.png"]
    rows = (staged.data_dir / "labels" / "000000.txt").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1
    numbers = rows[0].split()
    assert numbers[0] == "0" and len(numbers) == 9  # a class id and the four corners
    assert all(0.0 <= float(v) <= 1.0 for v in numbers[1:])
    assert (staged.summary.label_files, staged.summary.instances, staged.summary.left_out) == (2, 2, {})
    [message] = [e for e in ctx.events if e["message"].startswith("Rotated boxes")]
    assert message["message"].startswith("Rotated boxes made from 2 masks; the objects fill ")
    assert message["message"].endswith("% of an upright box).")
    assert set(message["data"]) == {"maskCount", "boxFillPercent", "uprightFillPercent"}


def test_an_obb_request_without_masks_is_refused(seeded, tmp_path):
    request = seeded(_version_files())
    del request["dataset_masks"]

    with pytest.raises(NonRetryable) as caught:
        _stage(request, tmp_path, "yolo-obb")

    assert caught.value.safe_message == training_handler.NO_MASKS


def test_an_obb_run_without_a_manifest_in_the_grant_measures_the_frame_size(tmp_path):
    """Through core's offload kit: manifest.json is never read, the frame size comes from the source video."""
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
        staged = training_handler.stage_training_view(ctx.request, scratch, ctx, "yolo-obb")
        outcome["instances"] = staged.summary.instances
        return {"modelPath": "blob://x/y"}

    assert_offloadable(JobKind.TRAINING_RUN, handler, request, job_id=JOB, run_id="train-seg1")
    assert outcome["instances"] == 2


def test_the_obb_view_needs_the_frame_size_like_the_polygon_view():
    assert "yolo-obb" in training_handler.FRAME_SIZE_LAYOUTS


def _obb_summary(**extra):
    fields = {
        "label_files": 1, "instances": 1284, "mean_iou": None, "min_iou": None, "left_out": {},
        "parts_dropped": 0, "multi_part": 0, "mean_fill": 0.912, "mean_upright_fill": 0.634,
    }
    fields.update(extra)
    return SimpleNamespace(**fields)


def test_the_obb_summary_lines_lead_with_the_fill_then_the_parts_and_the_left_out_frames():
    summary = _obb_summary(left_out={"missing-mask": 2}, parts_dropped=12, multi_part=31)
    assert training_handler.outline_summary_lines(summary, "yolo-obb") == [
        (
            "Rotated boxes made from 1,284 masks; the objects fill 91% of their box on average (63% of an upright box).",
            {"maskCount": 1284, "boxFillPercent": 91, "uprightFillPercent": 63},
        ),
        ("12 masks had specks removed; 31 were in several pieces and were joined.", {"masksSpecked": 12, "masksMultiPart": 31}),
        ("2 frames left out because the number of masks and boxes differs.", {"framesLeftOut": 2, "leftOutMissingMask": 2}),
    ]


@pytest.mark.parametrize("fill", [None, float("nan"), float("inf")])
def test_an_obb_summary_with_a_fill_that_is_not_a_number_gives_the_count_line_only(fill):
    for summary in (_obb_summary(mean_fill=fill), _obb_summary(mean_upright_fill=fill)):
        assert _messages_for(summary) == ["Rotated boxes made from 1,284 masks."]


def _messages_for(summary):
    return [line for line, _ in training_handler.outline_summary_lines(summary, "yolo-obb")]


def test_a_summary_without_the_fill_attributes_reads_as_the_count_line():
    summary = SimpleNamespace(label_files=1, instances=3, mean_iou=None, min_iou=None, left_out={})
    assert _messages_for(summary) == ["Rotated boxes made from 3 masks."]


def test_a_contract_without_the_obb_family_refuses_an_obb_request_before_staging(monkeypatch):
    from dataclasses import replace

    from cvf_core.domain.training_contract import load_training_contract

    contract = load_training_contract()
    older = replace(contract, families=tuple(f for f in contract.families if f.id != "ultralytics.obb"))
    monkeypatch.setattr(training_handler, "load_training_contract", lambda: older)

    def staged(*args, **kwargs):
        raise AssertionError("nothing is staged for a family the contract does not have")

    monkeypatch.setattr(training_handler, "stage_training_view", staged)
    monkeypatch.setattr(training_handler, "_stage_base_weights", staged)
    request = {"run_id": "train-obb1", "family": "ultralytics.obb", "modelId": "yolo26n-obb"}

    with pytest.raises(NonRetryable) as caught:
        training_handler._run_training(_ctx(request))

    assert caught.value.safe_message == training_handler.UNSUPPORTED_FAMILY
