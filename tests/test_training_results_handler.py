"""The training handler's results: heartbeats of epoch points, and the result documents it uploads.

The training child is faked (it writes the log, the manifest and the documents the way ``train_yolo.py``
does); the handler's own code runs against the offload kit's scope-enforcing store. Nothing here names
a training framework: the handler reads ``epochMetrics`` records and the ``results.json`` manifest only.
"""

import json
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
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import (
    confusion_matrix_document,
    epoch_point,
    metrics_series_document,
    parse_result_document,
)
from cvf_core.queue.messages import JobKind
from cvf_core.testing.offload import assert_offloadable
from training_worker.handlers import training as training_handler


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
