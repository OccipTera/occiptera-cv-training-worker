"""A classification run through the handler: the pictures are cut here, the crop summary is the handler's, the base weights are re-checked."""

import io
import json
import threading

import numpy as np
import pytest
from PIL import Image
from stub_support import CLASSIFY_MODEL, CLASSIFY_WEIGHTS, install_classify
from test_stub_runner import _write_clip

from cvf_core.blob import keys
from cvf_core.domain.dataset_views import LAYOUTS
from cvf_core.queue.messages import JobKind
from cvf_core.worker import job_io
from cvf_core.worker.runner import Cancelled, NonRetryable, RunContext
from training_worker.handlers import training as training_handler

RUN_ID = "train-cls1"
JOB_ID = "1001"
PREFIX = f"{JOB_ID}/dsv_1/"
W, H = 64, 48
# (object id, raw class id, x1, y1, x2, y2): two cars and two vans, a lone pallet, and a box under 16 px.
OBJECTS = [(1, 0, 2, 2, 22, 22), (2, 0, 24, 2, 44, 22), (3, 1, 2, 26, 22, 46), (4, 1, 24, 26, 44, 46), (5, 2, 44, 2, 64, 20), (6, 1, 46, 30, 56, 40)]
FRAMES = (0, 1, 2, 3)


def _mask(box) -> bytes:
    array = np.zeros((H, W), dtype=np.uint8)
    x1, y1, x2, y2 = box
    array[y1:y2, x1:x2] = 255
    out = io.BytesIO()
    Image.fromarray(array).save(out, format="PNG")
    return out.getvalue()


def _row(raw_class, x1, y1, x2, y2) -> str:
    return f"{raw_class} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def _version_files(names: dict[int, str]) -> dict[str, bytes]:
    files = {
        "objects.json": json.dumps(
            [{"object_id": oid, "class_id": raw, "class_name": names[raw], "start_frame": 0} for oid, raw, *_ in OBJECTS]
        ).encode(),
        "split.json": json.dumps({"seed": 0, "valShare": 0.5, "train": [], "val": []}).encode(),
    }
    for frame in FRAMES:
        files[f"labels/{frame:06d}.txt"] = ("\n".join(_row(raw, *box) for _, raw, *box in OBJECTS) + "\n").encode()
        for oid, _, *box in OBJECTS:
            files[f"masks/{frame:06d}_obj{oid}.png"] = _mask(box)
    return files


NAMES = {0: "car", 1: "van", 2: "pallet"}


@pytest.fixture()
def classify_run(worker_env, monkeypatch, tmp_path):
    """Seed a classification run in the fake store; returns ``seed(names) -> request``, the blob client and the settings."""
    monkeypatch.setattr(job_io, "_blob_client", lambda: worker_env.blob_client)
    blob, settings = worker_env.blob_client, worker_env.settings
    clip = tmp_path / "clip.mp4"
    _write_clip(clip)
    blob.upload_bytes(clip.read_bytes(), settings.blob.video_container, "1001/clip.mp4")

    def seed(names=NAMES) -> dict:
        for name, data in _version_files(names).items():
            blob.upload_bytes(data, settings.blob.dataset_version_container, f"{PREFIX}{name}")
        return {
            "run_id": RUN_ID, "tenant_id": "1", "dataset_job_id": JOB_ID, "version_id": "dsv_1",
            "version_container": settings.blob.dataset_version_container, "version_prefix": PREFIX, "dataset_masks": "masks/",
            "data_container": settings.blob.training_container, "artifact_container": settings.blob.training_container,
            "artifact_key": keys.training_key(RUN_ID, "models/best.pt"),
            "source_video": {
                "container": settings.blob.video_container, "key": "1001/clip.mp4",
                "etag": blob.get_properties(settings.blob.video_container, "1001/clip.mp4")["etag"],
            },
            "modelId": CLASSIFY_MODEL, "family": "timm.classify", "parameters": {},
        }

    return seed, blob, settings


def _context(request, cancel=None):
    ctx = RunContext(JOB_ID, RUN_ID, JobKind.TRAINING_RUN, request, cancel or threading.Event())
    ctx.events = []
    ctx._emit = ctx.events.append
    return ctx


def _prepared_lines(ctx) -> list[str]:
    return [e["message"] for e in ctx.events if e.get("event") == "training.prepared" and "object picture" in e.get("message", "")]


def _stored_summary(blob, settings) -> dict:
    return json.loads(blob.download_bytes(settings.blob.training_container, keys.training_results_key(RUN_ID, "crop-summary")))


def test_the_view_layout_is_staged_with_the_frame_size_and_cut_by_the_handler():
    assert "classification-folders" in training_handler.FRAME_SIZE_LAYOUTS
    assert "classification-folders" in LAYOUTS


def test_a_classify_run_cuts_logs_and_stores_the_handlers_crop_summary(classify_run, monkeypatch, tmp_path):
    install_classify(monkeypatch, tmp_path)
    seed, blob, settings = classify_run
    request = seed()
    ctx = _context(request)
    seen = {}
    real = training_handler._crop_summary_documents

    def spy(report, run_id):
        seen["documents"] = real(report, run_id)
        seen["report"] = report
        return seen["documents"]

    monkeypatch.setattr(training_handler, "_crop_summary_documents", spy)

    result = training_handler.run_training(ctx)

    # one curated line about the cut, in the plain words of the design
    lines = _prepared_lines(ctx)
    assert len(lines) == 1
    assert lines[0].startswith("Cut 20 object pictures (10% padding, square). 4 boxes were under 16 px and skipped. Split by object: ")
    assert lines[0].endswith("1 class has no validation pictures: pallet.")
    # the stored document is the handler's, not the one the runner listed in its manifest
    stored = _stored_summary(blob, settings)
    assert stored == json.loads(seen["documents"]["crop-summary"])
    assert stored["classes"] == ["car", "van", "pallet"]
    assert stored["classesWithoutValidation"] == [2]
    assert "crop-summary" in result["results"] and result["results"].count("crop-summary") == 1


def test_the_runner_is_handed_ready_folders_and_cleaned_names(classify_run, monkeypatch, tmp_path):
    install_classify(monkeypatch, tmp_path)
    seed, blob, settings = classify_run
    captured = {}
    real = training_handler._publish_results

    def spy(request, run_id, out_dir):
        captured.update(json.loads((out_dir / "seen.json").read_text(encoding="utf-8")))
        return real(request, run_id, out_dir)

    monkeypatch.setattr(training_handler, "_publish_results", spy)
    training_handler.run_training(_context(seed({0: "car", 1: "van", 2: "pal\nlet\u202e"})))

    assert captured["images"] == "ready" and captured["train"] > 0 and captured["val"] > 0
    assert captured["classNames"] == ["car", "van", "pallet"]
    assert "source_video" not in captured["keys"]
    assert captured["baseWeights"].endswith(CLASSIFY_WEIGHTS)


HOSTILE = ["../../etc/passwd", "pal\nlet", "pal\x00let", "pal\u202elet", "p" * 101, "\n\u202e", "\ud83d\ude00" * 60]


@pytest.mark.parametrize("hostile", HOSTILE, ids=["traversal", "newline", "nul", "bidi", "long", "only-hostile", "emoji"])
def test_a_hostile_class_name_gives_one_log_line_and_valid_documents(classify_run, monkeypatch, tmp_path, hostile):
    install_classify(monkeypatch, tmp_path)
    seed, blob, settings = classify_run
    hostile = hostile.encode("utf-16", "surrogatepass").decode("utf-16") if "\ud83d" in hostile else hostile
    ctx = _context(seed({0: "car", 1: "van", 2: hostile}))

    training_handler.run_training(ctx)

    (line,) = _prepared_lines(ctx)
    assert "\n" not in line and "\x00" not in line and "\u202e" not in line
    stored = _stored_summary(blob, settings)
    assert len(stored["classes"]) == 3 and all(0 < len(name) <= 100 and name.isprintable() for name in stored["classes"])
    manifest = json.loads(blob.download_bytes(settings.blob.training_container, keys.package_key(RUN_ID, "model.json")))
    assert all(name.isprintable() and 0 < len(name) <= 100 for name in manifest["classNames"])


def test_a_tampered_cached_weights_file_is_refused_before_the_runner_starts(classify_run, monkeypatch, tmp_path):
    opener = install_classify(monkeypatch, tmp_path)
    seed, blob, settings = classify_run
    cached = tmp_path / "models" / "weights" / CLASSIFY_WEIGHTS
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"swapped after it was downloaded")
    ctx = _context(seed())

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(ctx)

    assert caught.value.safe_message == training_handler.WEIGHTS_UNAVAILABLE
    assert not cached.exists()  # the next attempt fetches it again
    assert opener.calls == []
    assert not [e for e in ctx.events if e.get("event") == "training.prepared"]  # nothing was staged, nothing started
    assert blob.get_size(settings.blob.training_container, keys.training_key(RUN_ID, "models/best.pt")) is None


def test_an_untouched_cached_weights_file_is_granted_and_not_fetched_again(classify_run, monkeypatch, tmp_path):
    opener = install_classify(monkeypatch, tmp_path)
    seed, _, _ = classify_run

    training_handler.run_training(_context(seed()))
    training_handler.run_training(_context(seed()))

    assert len(opener.calls) == 1  # the second run found the file and it still matched its pin


def test_a_cancel_during_the_cut_ends_the_run_as_cancelled(classify_run, monkeypatch, tmp_path):
    install_classify(monkeypatch, tmp_path)
    seed, blob, settings = classify_run
    cancel = threading.Event()
    ctx = _context(seed(), cancel)
    from cvf_core.domain import dataset_views

    real = dataset_views.materialize_view_images

    def cancelling(*args, **kwargs):
        cancel.set()  # the owner presses stop while the pictures are being cut
        return real(*args, **kwargs)

    monkeypatch.setattr(dataset_views, "materialize_view_images", cancelling)

    with pytest.raises(Cancelled):
        training_handler.run_training(ctx)

    assert blob.get_size(settings.blob.training_container, keys.training_key(RUN_ID, "models/best.pt")) is None
    assert not _prepared_lines(ctx)


def test_a_view_that_cannot_be_cut_fails_the_run_with_its_plain_message_and_no_path(classify_run, monkeypatch, tmp_path):
    install_classify(monkeypatch, tmp_path)
    seed, _, _ = classify_run
    from cvf_core.domain import dataset_views

    def refusing(layout, data_dir, video, *args, **kwargs):
        raise RuntimeError(f"Could not open local source video: {video}")

    monkeypatch.setattr(dataset_views, "materialize_view_images", refusing)

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(seed()))

    assert caught.value.safe_message.startswith("Could not open local source video")
    assert str(tmp_path) not in caught.value.safe_message and "train-cls1-" not in caught.value.safe_message


def test_a_crop_summary_core_would_refuse_is_left_out_and_the_run_still_completes(classify_run, monkeypatch, tmp_path):
    install_classify(monkeypatch, tmp_path)
    seed, blob, settings = classify_run
    def refusing(classes, details):
        raise ValueError("a crop summary holds 1 to 100 class names")

    monkeypatch.setattr(training_handler, "crop_summary_document", refusing)

    result = training_handler.run_training(_context(seed()))

    assert "crop-summary" not in result["results"]  # the runner's own entry is dropped too
    assert blob.get_size(settings.blob.training_container, keys.training_results_key(RUN_ID, "crop-summary")) is None


def test_the_crop_summary_line_names_at_most_five_classes_and_one_of_each_skip():
    report = training_handler.CropReport(
        [f"class {i}" for i in range(8)],
        {
            "padding": 0.1, "shape": "square", "minSide": 16, "maxPerObject": 20, "splitBy": "object", "thinned": 3,
            "perClass": [{"classId": 0, "trainPictures": 5, "valPictures": 1, "trainObjects": 1, "valObjects": 1}],
            "skipped": {"tooSmall": 1, "degenerate": 1, "noObject": 2}, "classesWithoutValidation": list(range(7)),
        },
        6240,
    )
    line, numbers = training_handler.crop_summary_message(report)
    assert line.startswith("Cut 6,240 object pictures (10% padding, square). 1 box was under 16 px and skipped. 1 box had no usable size and was skipped. 2 boxes belonged")
    assert "Split by object: 1 object for training, 1 for validation." in line
    assert "7 classes have no validation pictures: class 0, class 1, class 2, class 3, class 4 and 2 more." in line
    assert numbers["pictures"] == 6240 and numbers["classesWithoutValidation"] == 7
