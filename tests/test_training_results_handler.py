"""The training handler's results: heartbeats of epoch points, and the result documents it uploads.

The training child is faked (it writes the log, the manifest and the documents the way ``train_yolo.py``
does); the handler's own code runs against the offload kit's scope-enforcing store. Nothing here names
a training framework: the handler reads ``epochMetrics`` records and the ``results.json`` manifest only.
"""

import json
import re
import sys
from pathlib import Path

import pytest
from test_offload_conformance import (
    ARTIFACT_KEY,
    JOB_ID,
    RUN_ID,
    TRAINING_CONTAINER,
    FakeTrainingProcess,
    _seed_inputs,
    _training_request,
)

from cvf_core.blob import keys
from cvf_core.domain.training_errors import TRAINING_FAILED
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import (
    MAX_PREDICTION_BYTES,
    confusion_matrix_document,
    epoch_point,
    metrics_series_document,
    parse_result_document,
    sample_predictions_document,
)
from cvf_core.queue.messages import JobKind
from cvf_core.testing.offload import assert_offloadable
from training_worker.handlers import training as training_handler
from training_worker.train_yolo import MODEL_NOT_AVAILABLE


def _point(epoch: int) -> dict:
    return epoch_point(epoch, {
        "trainBoxLoss": 1.0 / epoch, "valBoxLoss": 1.2 / epoch, "trainClsLoss": 0.9 / epoch, "valClsLoss": 1.1 / epoch,
        "precision": 0.5 + epoch / 1000, "recall": 0.4 + epoch / 1000, "map50": 0.3 + epoch / 1000, "map5095": 0.2 + epoch / 1000,
    })


def _series(points: list[dict]) -> dict:
    return metrics_series_document(points, {"map5095": 0.5}, points[-1]["epoch"])


MATRIX = confusion_matrix_document(["car", "background"], [[5, 1], [2, 0]])


class ResultsProcess(FakeTrainingProcess):
    """The conformance child, plus the epoch records and the documents of a finished run."""

    epochs = 3
    documents: dict[str, object] = {}  # file name -> document (dict) or raw bytes
    symlinks: dict[str, str] = {}  # file name -> target file name (a symlink the manifest may name)
    manifest: object = None  # None: list every document

    def __init__(self, args):
        super().__init__(args)
        log_file = Path(args[-1])
        model_dir = Path(json.loads(Path(args[-3]).read_text(encoding="utf-8"))["local_model_dir"])
        lines = [
            json.dumps({"level": "info", "message": f"Epoch {e}/{self.epochs} completed", "percent": 100.0 * e / self.epochs,
                        "curated": True, "epochMetrics": _point(e)})
            for e in range(1, self.epochs + 1)
        ]
        log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        for name, document in self.documents.items():
            data = document if isinstance(document, bytes) else json.dumps(document).encode()
            (model_dir / name).write_bytes(data)
        for name, target in self.symlinks.items():
            try:
                (model_dir / name).symlink_to(target)
            except (OSError, NotImplementedError):
                pytest.skip("the OS refuses to create symlinks")
        manifest = self.manifest if self.manifest is not None else {
            "documents": [{"type": Path(name).stem, "file": name} for name in self.documents]
        }
        if manifest != "none":
            (model_dir / "results.json").write_text(json.dumps(manifest), encoding="utf-8")


def _run(monkeypatch, process, *, epochs=3):
    """Run the handler through the offload kit; return the result, the last heartbeat details and the stored keys."""
    captured = {}
    process.epochs = epochs
    monkeypatch.setattr(training_handler.subprocess, "Popen", lambda args, **kwargs: process(args))
    monkeypatch.setattr(training_handler, "POLL_SECONDS", 0.0)

    def handler(ctx, env):
        _seed_inputs(env.blob._store, ctx.request)
        result = training_handler.run_training(ctx)
        if not ctx.cancelled:
            captured["result"] = result
            captured["details"] = ctx.snapshot()["details"]
            store = env.blob._store
            captured["keys"] = {
                key: store.download_bytes(TRAINING_CONTAINER, key)
                for key in (keys.training_key(RUN_ID, f"results/{t}.json") for t in ("metrics-series", "confusion-matrix"))
                if store.get_size(TRAINING_CONTAINER, key) is not None
            }
        return captured.get("result") or {}

    assert_offloadable(JobKind.TRAINING_RUN, handler, _training_request(version=True), job_id=JOB_ID, run_id=RUN_ID)
    return captured["result"], captured["details"], captured["keys"]


def _key(doc_type: str) -> str:
    return f"{RUN_ID}/results/{doc_type}.json"


def test_a_completed_run_uploads_both_documents_and_lists_them(monkeypatch):
    class Process(ResultsProcess):
        documents = {"metrics-series.json": _series([_point(1), _point(2), _point(3)]), "confusion-matrix.json": MATRIX}

    result, details, stored = _run(monkeypatch, Process)

    contract = load_training_contract()
    assert result["results"] == ["metrics-series", "confusion-matrix"]
    assert set(stored) == {_key("metrics-series"), _key("confusion-matrix")}
    for doc_type in result["results"]:
        assert parse_result_document(contract, doc_type, stored[_key(doc_type)]) is not None
    assert result["modelPath"] == f"blob://{TRAINING_CONTAINER}/{ARTIFACT_KEY}"
    assert [p["epoch"] for p in result["metrics"]] == [1, 2, 3]
    assert [p["epoch"] for p in details["metrics"]] == [1, 2, 3]


def test_a_run_without_a_confusion_matrix_uploads_only_the_series(monkeypatch):
    class Process(ResultsProcess):
        documents = {"metrics-series.json": _series([_point(1), _point(2), _point(3)])}

    result, _, stored = _run(monkeypatch, Process)

    assert result["results"] == ["metrics-series"]
    assert set(stored) == {_key("metrics-series")}


def test_a_run_without_a_manifest_completes_with_no_results(monkeypatch):
    class Process(ResultsProcess):
        manifest = "none"

    result, _, stored = _run(monkeypatch, Process)

    assert result["results"] == [] and stored == {}
    assert result["modelPath"]


def test_a_bad_document_is_left_out_and_the_run_still_completes(monkeypatch):
    class Process(ResultsProcess):
        documents = {
            "metrics-series.json": _series([_point(1), _point(2), _point(3)]),
            "confusion-matrix.json": {"type": "confusion-matrix", "version": 1, "classes": ["a"], "matrix": [[1, 2]]},
        }

    result, _, stored = _run(monkeypatch, Process)

    assert result["results"] == ["metrics-series"]
    assert set(stored) == {_key("metrics-series")}


def test_a_manifest_cannot_name_other_files_or_unknown_types(monkeypatch):
    class Process(ResultsProcess):
        documents = {"metrics-series.json": _series([_point(1), _point(2), _point(3)]), "other.json": {"x": 1}}
        manifest = {"documents": [
            {"type": "metrics-series", "file": "../model-out/metrics-series.json"},
            {"type": "sample-predictions", "file": "other.json"},
            {"type": "metrics-series", "file": "missing.json"},
            "nonsense",
            {"type": "metrics-series", "file": "metrics-series.json"},
        ]}

    result, _, stored = _run(monkeypatch, Process)

    assert result["results"] == ["metrics-series"]
    assert set(stored) == {_key("metrics-series")}


def test_a_broken_manifest_is_ignored(monkeypatch):
    class Process(ResultsProcess):
        documents = {"metrics-series.json": _series([_point(1)])}
        manifest = {"documents": "all of them"}

    result, _, stored = _run(monkeypatch, Process)

    assert result["results"] == [] and stored == {}


def test_a_blob_client_failure_leaves_the_documents_out_and_the_run_still_completes(monkeypatch):
    class Process(ResultsProcess):
        documents = {"metrics-series.json": _series([_point(1), _point(2), _point(3)]), "confusion-matrix.json": MATRIX}

    original = training_handler.legacy_blob_client

    def failing_client():
        # Only the client _publish_results builds fails: the run's inputs and its weights still go through.
        if sys._getframe(1).f_code.co_name == "_publish_results":
            raise RuntimeError("boom")
        return original()

    monkeypatch.setattr(training_handler, "legacy_blob_client", failing_client)
    result, _, stored = _run(monkeypatch, Process)

    assert result["results"] == []
    assert stored == {}
    assert result["modelPath"] == f"blob://{TRAINING_CONTAINER}/{ARTIFACT_KEY}"


def test_a_symlinked_document_is_left_out_and_the_run_still_completes(monkeypatch):
    class Process(ResultsProcess):
        documents = {"metrics-series.json": _series([_point(1), _point(2), _point(3)]), "matrix-source.json": MATRIX}
        symlinks = {"confusion-matrix.json": "matrix-source.json"}
        manifest = {"documents": [
            {"type": "metrics-series", "file": "metrics-series.json"},
            {"type": "confusion-matrix", "file": "confusion-matrix.json"},
        ]}

    result, _, stored = _run(monkeypatch, Process)

    assert result["results"] == ["metrics-series"]
    assert set(stored) == {_key("metrics-series")}


def test_a_heartbeat_for_300_epochs_carries_80_points_under_15_kilobytes(monkeypatch):
    class Process(ResultsProcess):
        documents = {"metrics-series.json": _series([_point(e) for e in range(1, 301)])}

    result, details, stored = _run(monkeypatch, Process, epochs=300)

    points = details["metrics"]
    assert len(points) == 80
    assert [p["epoch"] for p in points[-20:]] == list(range(281, 301))
    assert points[0]["epoch"] == 1
    assert len(json.dumps(details).encode()) < 15_000
    assert len(result["metrics"]) == 80
    assert "boxLoss" not in points[0] and result["metrics"][0]["boxLoss"] == result["metrics"][0]["trainBoxLoss"]
    # the document keeps every epoch
    assert len(json.loads(stored[_key("metrics-series")])["epochs"]) == 300


def test_old_epoch_records_without_metrics_add_no_points(monkeypatch):
    class Process(ResultsProcess):
        epochs = 0  # no epochMetrics lines at all

    result, details, _ = _run(monkeypatch, Process, epochs=0)

    assert result["metrics"] == [] and details["metrics"] == []


# -- the sample predictions ---------------------------------------------------

JPEG = b"\xff\xd8\xff\xe0" + b"jpeg" * 10


def _samples(images: dict[int, bytes], *, indexes=None, link: str | None = None):
    """A child that leaves the series, the images and the sample-predictions document.

    ``indexes`` is what the document lists (the images written by default); ``link`` makes ``"image"`` (1.jpg) or
    ``"folder"`` (predictions/) a symlink to a place outside the listed one.
    """
    listed = indexes or list(images)

    class Process(ResultsProcess):
        documents = {
            "metrics-series.json": _series([_point(1), _point(2), _point(3)]),
            "sample-predictions.json": sample_predictions_document(listed),
        }

        def __init__(self, args):
            super().__init__(args)
            model_dir = Path(json.loads(Path(args[-3]).read_text(encoding="utf-8"))["local_model_dir"])
            folder = model_dir / "predictions"
            real = model_dir / "elsewhere" if link == "folder" else folder
            real.mkdir(exist_ok=True)
            for index, data in images.items():
                (real / f"{index}.jpg").write_bytes(data)
            try:
                if link == "folder":
                    folder.symlink_to(real, target_is_directory=True)
                elif link == "image":
                    (folder / "1.jpg").rename(model_dir / "outside.jpg")
                    (folder / "1.jpg").symlink_to(model_dir / "outside.jpg")
            except (OSError, NotImplementedError):
                pytest.skip("the OS refuses to create symlinks")

    return Process


def _run_samples(monkeypatch, process):
    """As ``_run``, returning the result, the image blobs, whether the document is stored and the upload order."""
    seen = {}
    original = training_handler._publish_predictions
    order: list[str] = []

    def spy(staging, container, run_id, out_dir, document):
        publish = staging.publish_file

        def recording(c, key, source):
            order.append(key)
            return publish(c, key, source)

        monkeypatch.setattr(staging, "publish_file", recording)
        original(staging, container, run_id, out_dir, document)

    monkeypatch.setattr(training_handler, "_publish_predictions", spy)
    monkeypatch.setattr(training_handler.subprocess, "Popen", lambda args, **kwargs: process(args))
    monkeypatch.setattr(training_handler, "POLL_SECONDS", 0.0)

    def handler(ctx, env):
        _seed_inputs(env.blob._store, ctx.request)
        result = training_handler.run_training(ctx)
        if not ctx.cancelled:
            store = env.blob._store
            seen["result"] = result
            seen["images"] = {
                i: store.download_bytes(TRAINING_CONTAINER, keys.training_prediction_key(RUN_ID, i))
                for i in range(1, 7)
                if store.get_size(TRAINING_CONTAINER, keys.training_prediction_key(RUN_ID, i)) is not None
            }
            seen["document"] = store.get_size(TRAINING_CONTAINER, _key("sample-predictions")) is not None
        return seen.get("result") or {}

    assert_offloadable(JobKind.TRAINING_RUN, handler, _training_request(version=True), job_id=JOB_ID, run_id=RUN_ID)
    return seen["result"], seen["images"], seen["document"], order


def test_the_sample_images_are_uploaded_before_their_document(monkeypatch):
    largest = JPEG + bytes(MAX_PREDICTION_BYTES - len(JPEG))
    images = {1: JPEG, 2: largest}

    result, stored, document, order = _run_samples(monkeypatch, _samples(images))

    assert result["results"] == ["metrics-series", "sample-predictions"]
    assert stored == images and document
    assert order == [keys.training_prediction_key(RUN_ID, 1), keys.training_prediction_key(RUN_ID, 2), _key("sample-predictions")]


@pytest.mark.parametrize(
    "process",
    [
        pytest.param(_samples({1: JPEG, 2: JPEG + bytes(MAX_PREDICTION_BYTES)}), id="oversized"),
        pytest.param(_samples({1: JPEG, 2: b"\x89PNG\r\n\x1a\n rest"}), id="not-a-jpeg"),
        pytest.param(_samples({1: JPEG, 2: b""}), id="empty"),
        pytest.param(_samples({1: JPEG}, indexes=[1, 2]), id="missing"),
        pytest.param(_samples({1: JPEG, 2: JPEG}, link="image"), id="symlinked-image"),
        pytest.param(_samples({1: JPEG, 2: JPEG}, link="folder"), id="symlinked-folder"),
    ],
)
def test_an_unacceptable_image_drops_the_document_and_the_run_still_completes(monkeypatch, process):
    result, stored, document, _ = _run_samples(monkeypatch, process)

    assert result["results"] == ["metrics-series"]
    assert stored == {} and not document
    assert result["modelPath"] == f"blob://{TRAINING_CONTAINER}/{ARTIFACT_KEY}"


def test_a_failed_image_upload_drops_the_document_and_the_run_still_completes(monkeypatch):
    from cvf_core.blob import StagingArea

    publish = StagingArea.publish_file

    def failing(self, container, key, source):
        if "/predictions/" in key:
            raise RuntimeError("boom")
        return publish(self, container, key, source)

    monkeypatch.setattr(StagingArea, "publish_file", failing)
    result, stored, document, _ = _run_samples(monkeypatch, _samples({1: JPEG}))

    assert result["results"] == ["metrics-series"]
    assert stored == {} and not document


def test_an_image_the_system_reports_as_a_link_is_refused(monkeypatch):
    # The real links above need a right that Windows does not give by default; this one runs everywhere.
    is_symlink = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "2.jpg" or is_symlink(self))

    result, stored, document, _ = _run_samples(monkeypatch, _samples({1: JPEG, 2: JPEG}))

    assert result["results"] == ["metrics-series"]
    assert stored == {} and not document


# -- a training process that does not end well after its result ---------------


@pytest.mark.parametrize("returncode", [-9, -11, 1], ids=["killed", "segfault", "error-exit"])
def test_a_child_that_dies_after_writing_its_result_still_completes_the_run(monkeypatch, returncode):
    class Process(ResultsProcess):
        documents = {"metrics-series.json": _series([_point(1), _point(2), _point(3)])}

        def __init__(self, args):
            super().__init__(args)
            self.returncode = returncode
            # what it had drawn when it died: an image, no document and no entry in the manifest
            folder = Path(json.loads(Path(args[-3]).read_text(encoding="utf-8"))["local_model_dir"]) / "predictions"
            folder.mkdir()
            (folder / "1.jpg").write_bytes(JPEG)

    result, _, stored = _run(monkeypatch, Process)

    assert result["results"] == ["metrics-series"]
    assert set(stored) == {_key("metrics-series")}
    assert result["modelPath"] == f"blob://{TRAINING_CONTAINER}/{ARTIFACT_KEY}"


def test_a_child_that_stalls_after_its_result_is_stopped_and_the_run_completes(monkeypatch):
    stopped = []

    class Process(ResultsProcess):
        documents = {"metrics-series.json": _series([_point(1), _point(2), _point(3)])}

        def __init__(self, args):
            super().__init__(args)
            self.returncode = None  # still running

    def stop(process):
        stopped.append(process)
        process.returncode = -9

    monkeypatch.setattr(training_handler, "_kill", stop)
    monkeypatch.setattr(training_handler, "AFTER_RESULT_SECONDS", 0.05)
    # The kit's cancel pass keeps a running child until the handler terminates it.
    result, _, stored = _run(monkeypatch, Process)

    assert len(stopped) == 1
    assert result["results"] == ["metrics-series"]
    assert set(stored) == {_key("metrics-series")}
    assert result["modelPath"] == f"blob://{TRAINING_CONTAINER}/{ARTIFACT_KEY}"


@pytest.mark.parametrize(
    ("child_error", "shown"),
    [(MODEL_NOT_AVAILABLE, MODEL_NOT_AVAILABLE), (f"{MODEL_NOT_AVAILABLE} /opt/secret", TRAINING_FAILED)],
    ids=["the-workers-refusal", "any-other-text"],
)
def test_only_the_workers_own_model_refusal_is_shown_as_it_is(monkeypatch, child_error, shown):
    class Process(FakeTrainingProcess):
        def __init__(self, args):
            super().__init__(args)
            self.returncode = 1
            Path(args[-2]).write_text(json.dumps({"status": "failed", "error": child_error}), encoding="utf-8")

    # The kit reports the message the handler failed the run with.
    with pytest.raises(AssertionError, match=f"happy-path run: {re.escape(shown)}$"):
        _run(monkeypatch, Process)
