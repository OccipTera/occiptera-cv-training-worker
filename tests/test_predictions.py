"""The sample predictions: the frames chosen, the drawn JPEGs and the adapter that asks the best model for boxes.

No Ultralytics and no GPU: the model is a fake; the drawing is the real one, on real Pillow images.
"""

import io
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import MAX_PREDICTION_BYTES, parse_result_document
from training_worker import predictions
from training_worker.adapters.ultralytics import UltralyticsDetectAdapter


def _frames(folder, count, size=(320, 240)):
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        Image.new("RGB", size, (index * 10, 80, 80)).save(folder / f"frame_{index:03d}.jpg")
    return folder


def _noise(size):
    return Image.frombytes("RGB", size, random.Random(1).randbytes(size[0] * size[1] * 3))


def test_frames_are_spread_evenly_over_the_sorted_images(tmp_path):
    folder = _frames(tmp_path / "val", 21)
    (folder / "notes.txt").write_text("not an image")
    assert [p.name for p in predictions.sample_frames(str(folder), [])] == [f"frame_{i:03d}.jpg" for i in (0, 4, 8, 12, 16, 20)]


def test_fewer_than_six_frames_are_all_taken(tmp_path):
    folder = _frames(tmp_path / "val", 3)
    assert [p.name for p in predictions.sample_frames([str(folder)], [])] == ["frame_000.jpg", "frame_001.jpg", "frame_002.jpg"]
    assert predictions.sample_frames(str(tmp_path / "missing"), []) == []


def test_frames_the_model_trained_on_are_never_taken(tmp_path):
    validation = _frames(tmp_path / "val", 4)
    training = _frames(tmp_path / "train", 2)
    assert [p.name for p in predictions.sample_frames(str(validation), str(training))] == ["frame_002.jpg", "frame_003.jpg"]
    assert predictions.sample_frames(str(validation), str(validation)) == []
    # the same file name in another subfolder is another image
    _frames(tmp_path / "other" / "clip", 4)
    assert len(predictions.sample_frames(str(validation), str(tmp_path / "other"))) == 4


def test_the_bundled_font_is_found_and_keeps_an_accented_name():
    assert Path(predictions._font_file()).name == "DejaVuSans.ttf"
    assert predictions._label(0, ["Fußgänger"]) == "Fußgänger"


@pytest.mark.parametrize(("size", "expected"), [((3840, 2160), (1280, 720)), ((600, 1600), (480, 1280)), ((640, 480), (640, 480))])
def test_the_picture_is_at_most_1280_on_its_long_side_and_never_enlarged(size, expected):
    data = predictions.annotated_jpeg(Image.new("RGB", size), [], [])
    assert Image.open(io.BytesIO(data)).size == expected


def test_the_boxes_are_drawn_in_the_shrunk_pictures_pixels():
    corners = [(400, 800), (1200, 800), (1200, 1600), (400, 1600)]
    data = predictions.annotated_jpeg(Image.new("RGB", (2560, 1920)), [(0, corners)], ["car"])
    picture = Image.open(io.BytesIO(data)).convert("RGB")
    red = picture.getpixel((200, 600))  # the left edge: x 400 / 2
    assert red[0] > 150 and red[1] < 90
    assert picture.getpixel((400, 600)) == (0, 0, 0)  # inside the box nothing is drawn


def test_the_quality_is_lowered_until_the_picture_fits():
    noisy = Image.blend(_noise((1280, 720)), Image.new("RGB", (1280, 720), (128, 128, 128)), 0.6)
    at_80 = io.BytesIO()
    noisy.save(at_80, format="JPEG", quality=80)
    assert at_80.tell() > MAX_PREDICTION_BYTES

    data = predictions.annotated_jpeg(noisy, [], [])

    assert data is not None and len(data) <= MAX_PREDICTION_BYTES


def test_a_picture_that_never_fits_gives_nothing():
    assert predictions.annotated_jpeg(_noise((1280, 1280)), [], []) is None


def test_a_name_is_written_when_the_font_can_and_replaced_when_it_cannot():
    assert predictions._label(0, ["car"]) == "car"
    assert predictions._label(0, ["自転車"]) == "class 0"
    assert predictions._label(1, ["car"]) == "class 1"
    assert predictions._label(0, ["x" * 90]) == "x" * 37 + "..."


class _Array:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


def _found(oriented=False):
    boxes = SimpleNamespace(cls=_Array([1.0]), xyxy=_Array([[10.0, 10.0, 100.0, 90.0]]))
    if not oriented:
        return SimpleNamespace(boxes=boxes, obb=None)
    corners = [[[10.0, 10.0], [100.0, 20.0], [90.0, 90.0], [5.0, 80.0]]]
    return SimpleNamespace(boxes=None, obb=SimpleNamespace(cls=_Array([0.0]), xyxyxyxy=_Array(corners)))


@pytest.fixture
def model(monkeypatch):
    """A fake ``ultralytics.YOLO``; ``fail_on`` holds the calls (from 1) that raise."""
    state = SimpleNamespace(calls=[], loaded=[], fail_on=set(), oriented=False)

    class FakeYolo:
        def __init__(self, weights, task):
            state.loaded.append((weights, task))

        def predict(self, **kwargs):
            state.calls.append(kwargs)
            if len(state.calls) in state.fail_on:
                raise RuntimeError("boom")
            return [_found(state.oriented)]

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeYolo))
    return state


def _trainer(tmp_path, frames):
    best = tmp_path / "best.pt"
    best.write_bytes(b"weights")
    return SimpleNamespace(
        weights=best, data={"val": str(_frames(tmp_path / "val", frames)), "train": str(tmp_path / "train")}, device="cpu",
        args=SimpleNamespace(imgsz=320, task="detect"),
    )


def _documents(tmp_path, trainer):
    documents = UltralyticsDetectAdapter().sample_predictions(trainer, ["car", "bus"], trainer.weights, tmp_path / "out")
    contract = load_training_contract()
    for document in documents:
        assert parse_result_document(contract, document["type"], json.dumps(document).encode()) == document
    return documents


def _written(tmp_path):
    return sorted(p.name for p in (tmp_path / "out" / "predictions").glob("*"))


@pytest.mark.parametrize(("frames", "expected"), [(20, 6), (6, 6), (2, 2), (1, 1)])
def test_up_to_six_frames_are_predicted_with_the_best_weights(tmp_path, model, frames, expected):
    trainer = _trainer(tmp_path, frames)

    (document,) = _documents(tmp_path, trainer)

    assert model.loaded == [(str(trainer.weights), "detect")]
    assert len(model.calls) == expected
    assert model.calls[0]["conf"] == 0.25 and model.calls[0]["imgsz"] == 320 and model.calls[0]["save"] is False
    assert [item["index"] for item in document["items"]] == list(range(1, expected + 1))
    assert _written(tmp_path) == [f"{i}.jpg" for i in range(1, expected + 1)]


def test_a_frame_that_fails_is_left_out(tmp_path, model):
    model.fail_on = {2}
    (document,) = _documents(tmp_path, _trainer(tmp_path, 3))
    assert [item["index"] for item in document["items"]] == [1, 2]
    assert _written(tmp_path) == ["1.jpg", "2.jpg"]


def test_when_every_frame_fails_there_is_no_document(tmp_path, model):
    model.fail_on = {1, 2, 3}
    assert _documents(tmp_path, _trainer(tmp_path, 3)) == []


def test_oriented_boxes_are_drawn(tmp_path, model):
    model.oriented = True
    assert _documents(tmp_path, _trainer(tmp_path, 1))


def test_a_frame_that_does_not_fit_the_size_limit_is_left_out(tmp_path, model, monkeypatch):
    monkeypatch.setattr(predictions, "annotated_jpeg", lambda *args: None)
    assert _documents(tmp_path, _trainer(tmp_path, 3)) == []


def test_without_best_weights_nothing_is_predicted(tmp_path, model):
    trainer = _trainer(tmp_path, 3)
    trainer.weights.unlink()
    assert _documents(tmp_path, trainer) == []
    assert model.loaded == []


def test_a_split_that_validates_on_the_training_frames_gives_no_document(tmp_path, model):
    trainer = _trainer(tmp_path, 3)
    trainer.data["train"] = trainer.data["val"]
    assert _documents(tmp_path, trainer) == []
    assert model.loaded == [] and not (tmp_path / "out").exists()


def test_no_frame_is_started_once_the_time_is_spent(tmp_path, model, monkeypatch):
    clock = iter([0.0, 1.0, 2.0, predictions.TIME_BUDGET_SECONDS + 1])
    monkeypatch.setattr("training_worker.adapters.ultralytics.time.monotonic", lambda: next(clock))
    (document,) = _documents(tmp_path, _trainer(tmp_path, 5))
    assert [item["index"] for item in document["items"]] == [1, 2]
    assert len(model.calls) == 2


def test_a_model_that_cannot_be_loaded_raises_for_the_runner_to_catch(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("bad weights")

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=broken))
    with pytest.raises(RuntimeError):
        _documents(tmp_path, _trainer(tmp_path, 3))
