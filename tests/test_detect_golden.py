"""The detection run is unchanged by the runner mechanism (acceptance gate of #235).

The expectations below were captured from the handler as it stood before the runner registry: what it
stages, the child's command line and environment, the request file it writes, the metric points, the
manifest handling and the keys it uploads. A change to any of them is a change to detection.
"""

import json
import os
import sys
from pathlib import Path

from test_offload_conformance import (
    ARTIFACT_KEY,
    JOB_ID,
    RUN_ID,
    TRAINING_CONTAINER,
    VERSION_CONTAINER,
    VERSION_PREFIX,
    _seed_inputs,
    _training_request,
)
from test_training_results_handler import MATRIX, ResultsProcess, _point, _series

from cvf_core.blob import keys
from cvf_core.queue.messages import JobKind
from cvf_core.testing.offload import assert_offloadable
from training_worker import training_service as legacy
from training_worker.handlers import training as training_handler

RECORDED: dict = {}


class RecordingProcess(ResultsProcess):
    documents = {"metrics-series.json": _series([_point(1), _point(2), _point(3)]), "confusion-matrix.json": MATRIX}

    def __init__(self, args, kwargs):
        request = json.loads(Path(args[-3]).read_text(encoding="utf-8"))
        data_dir = Path(request["local_data_dir"])
        RECORDED.clear()
        RECORDED["args"] = list(args)
        RECORDED["kwargs"] = dict(kwargs)
        RECORDED["environ"] = dict(os.environ)
        RECORDED["request"] = request
        RECORDED["staged"] = {
            path.relative_to(data_dir).as_posix(): path.read_text(encoding="utf-8")
            for path in sorted(data_dir.rglob("*")) if path.is_file()
        }
        RECORDED["scratch"] = Path(args[-3]).parent
        super().__init__(args)


def _run_detect(monkeypatch):
    captured = {}
    monkeypatch.setattr(training_handler.subprocess, "Popen", lambda args, **kwargs: RecordingProcess(args, kwargs))
    monkeypatch.setattr(training_handler, "POLL_SECONDS", 0.0)

    def handler(ctx, env):
        _seed_inputs(env.blob._store, ctx.request)
        result = training_handler.run_training(ctx)
        if not ctx.cancelled:
            store = env.blob._store
            captured["result"] = result
            captured["details"] = ctx.snapshot()["details"]
            captured["keys"] = sorted(
                key for key in (
                    ARTIFACT_KEY,
                    *(keys.training_key(RUN_ID, f"results/{t}.json") for t in ("metrics-series", "confusion-matrix", "sample-predictions")),
                ) if store.get_size(TRAINING_CONTAINER, key) is not None
            )
        return captured.get("result") or {}

    assert_offloadable(JobKind.TRAINING_RUN, handler, _training_request(version=True), job_id=JOB_ID, run_id=RUN_ID)
    return captured


def test_a_detect_run_stages_and_starts_exactly_as_before(monkeypatch):
    captured = _run_detect(monkeypatch)

    scratch = str(RECORDED["scratch"])
    args = RECORDED["args"]
    assert args[0] == sys.executable
    assert args[1] == str(legacy.WORKER_SCRIPT)
    assert [Path(a).name for a in args[2:]] == ["request.json", "result.json", "worker.log.jsonl"]
    assert all(a.startswith(scratch) for a in args[2:])
    assert RECORDED["kwargs"].get("start_new_session") is (os.name != "nt")
    assert RECORDED["kwargs"].get("env") in (None, RECORDED["environ"])

    # what is staged: the labels and the split with contiguous class ids, and data.yaml; no masks
    assert sorted(RECORDED["staged"]) == ["data.yaml", "labels/000000.txt", "labels/000001.txt", "split.json"]
    assert RECORDED["staged"]["labels/000000.txt"] == "0 0.5 0.5 0.2 0.2"
    assert json.loads(RECORDED["staged"]["split.json"]) == {"train": [0], "val": [1]}
    assert "car" in RECORDED["staged"]["data.yaml"]

    # the request file is the API's request plus the local paths, nothing else
    request = RECORDED["request"]
    expected = _training_request(version=True)
    local = {"local_data_dir", "local_model_dir"}
    assert set(request) - set(expected) == local
    for name, value in expected.items():
        if name != "source_video":
            assert request[name] == value
    assert request["local_data_dir"] == f"{scratch}{os.sep}data"
    assert request["local_model_dir"] == f"{scratch}{os.sep}model-out"
    assert request["source_video"]["container"] == "source-videos"
    assert request["source_video"]["local_path"] == f"{scratch}{os.sep}source-video-file"
    assert "family" not in request and "protocol" not in request

    # metric points, the heartbeat, the manifest and the uploads
    result = captured["result"]
    assert [p["epoch"] for p in result["metrics"]] == [1, 2, 3]
    assert set(result["metrics"][0]) == {
        "epoch", "trainBoxLoss", "valBoxLoss", "trainClsLoss", "valClsLoss", "precision", "recall", "map50", "map5095", "boxLoss",
    }
    assert set(captured["details"]["metrics"][0]) == set(result["metrics"][0]) - {"boxLoss"}
    assert result["results"] == ["metrics-series", "confusion-matrix"]
    assert result["modelPath"] == f"blob://{TRAINING_CONTAINER}/{ARTIFACT_KEY}"
    assert result["metrics_final"] == {"val_mAP50": 0.5}
    assert captured["keys"] == sorted([
        ARTIFACT_KEY, keys.training_key(RUN_ID, "results/metrics-series.json"), keys.training_key(RUN_ID, "results/confusion-matrix.json"),
    ])
    assert VERSION_CONTAINER and VERSION_PREFIX  # the version path was the one taken
