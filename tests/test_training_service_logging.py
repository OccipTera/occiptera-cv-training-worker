"""Phase 4: the training poller's log tail -> NATS curation."""

import json
import time
from pathlib import Path

import pytest

from cvf_core.logging.worker_log import get_worker_publisher, reset_worker_publisher
from training_worker import training_service as tsv


class FakeTransport:
    def __init__(self) -> None:
        self.published: list[tuple[str, dict]] = []
        self.closed = False

    @property
    def connected(self) -> bool:
        return not self.closed

    async def publish(self, subject: str, data: bytes) -> None:
        self.published.append((subject, json.loads(data)))

    async def close(self) -> None:
        self.closed = True


def _wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"condition not met within {timeout}s")


@pytest.fixture()
def fake_worker_publisher(tmp_path, monkeypatch):
    transport = FakeTransport()
    monkeypatch.setenv("TRACKING_JOBS_DIR", str(tmp_path / "jobs"))
    tsv.JOBS_DIR = Path(str(tmp_path / "jobs"))
    tsv.JOBS_DIR.mkdir(parents=True, exist_ok=True)
    reset_worker_publisher()
    get_worker_publisher(
        tsv.TRAINING_LOG_SERVICE,
        sink=lambda payload: transport.published.append((f"logs.{payload['job_id']}", payload)),
    )
    yield transport
    reset_worker_publisher()


# ---------------------------------------------------------------------------
# _map_training_line
# ---------------------------------------------------------------------------


def test_map_start_line():
    assert tsv._map_training_line(
        {"curated": True, "level": "info", "message": "Training worker starting."}
    ) == ("info", "training.started", {})


def test_map_epoch_completion_line():
    mapped = tsv._map_training_line(
        {
            "curated": True,
            "level": "info",
            "message": "Epoch 2/5 completed in 3.1s — train box 0.5, mAP50-95 0.3",
            "percent": 40.0,
        }
    )
    assert mapped == (
        "info",
        "training.progress",
        {"epoch": 2, "epochs_total": 5, "percent": 40.0},
    )


def test_map_batch_line_without_epoch_head_still_progress():
    mapped = tsv._map_training_line(
        {
            "curated": True,
            "level": "info",
            "message": "Epoch 1/5: batch 3/10 (30%), 1.2s elapsed",
            "percent": 6.0,
        }
    )
    assert mapped == (
        "info",
        "training.progress",
        {"epoch": 1, "epochs_total": 5, "percent": 6.0},
    )


def test_map_completion_and_checkpoint_lines():
    assert tsv._map_training_line(
        {"curated": True, "level": "info", "message": "Training completed. Results saved to: x", "percent": 100.0}
    ) == ("info", "training.completed", {})
    assert tsv._map_training_line(
        {"curated": True, "level": "info", "message": "Best checkpoint published to 'blob://c/k'."}
    ) == ("info", "worker.output", {})


def test_map_device_and_settings_lines_reach_the_terminal():
    for message in (
        "Device: cuda",
        "GPU: NVIDIA GeForce RTX 5080",
        "Training settings: epochs=10, image size=640, batch=16, learning rate=auto, "
        "augmentation=standard, early stopping=off, workers=4, pretrained=True, "
        "mixed precision=True, optimizer=auto.",
    ):
        assert tsv._map_training_line(
            {"curated": True, "level": "info", "message": message}
        ) == ("info", "worker.output", {})


def test_map_error_line():
    mapped = tsv._map_training_line(
        {"curated": True, "level": "error", "message": "Training failed: CUDA OOM"}
    )
    assert mapped == ("error", "training.failed", {"error_category": "unknown"})


def test_map_non_curated_lines_are_ignored():
    assert tsv._map_training_line(
        {"level": "info", "message": "Training worker starting."}
    ) is None
    assert tsv._map_training_line(
        {"curated": True, "level": "info", "message": "Shared memory: 1.0 GiB; data-loader workers: 3."}
    ) is None


# ---------------------------------------------------------------------------
# _tail_training_log (end-to-end with the fake publisher)
# ---------------------------------------------------------------------------


def test_tail_forwards_curated_lines_to_nats(fake_worker_publisher, tmp_path):
    run_id = "train-abc123"
    log_file = tsv.JOBS_DIR / f"{run_id}.log.jsonl"
    lines = [
        {"timestamp": "t", "run_id": run_id, "level": "info", "source": "training-worker",
         "message": "Training worker starting.", "curated": True},
        {"timestamp": "t", "run_id": run_id, "level": "info", "source": "training-worker",
         "message": "Ultralytics internal chatter"},  # not curated: ignored
        {"timestamp": "t", "run_id": run_id, "level": "info", "source": "training-worker",
         "message": "Epoch 1/2 completed in 1.0s", "percent": 50.0, "curated": True},
        {"timestamp": "t", "run_id": run_id, "level": "info", "source": "training-worker",
         "message": "Training completed. Results saved to: /x", "percent": 100.0, "curated": True},
    ]
    with log_file.open("w", encoding="utf-8") as stream:
        for line in lines:
            stream.write(json.dumps(line) + "\n")

    state = {"offset": 0, "seq": 0}
    tsv._tail_training_log(run_id, log_file, "1001", state)
    _wait_for(lambda: len(fake_worker_publisher.published) == 3)

    events = [(s, p["event"], p["seq"]) for s, p in fake_worker_publisher.published]
    assert events == [
        (f"logs.{run_id}", "training.started", 1),
        (f"logs.{run_id}", "training.progress", 2),
        (f"logs.{run_id}", "training.completed", 3),
    ]
    progress = fake_worker_publisher.published[1][1]
    assert progress["epoch"] == 1
    assert progress["percent"] == 50.0
    assert all(p["tenant_id"] == "1001" for _, p in fake_worker_publisher.published)

    # Second tail: no duplicates (offset advanced).
    tsv._tail_training_log(run_id, log_file, "1001", state)
    time.sleep(0.1)
    assert len(fake_worker_publisher.published) == 3

    # New line appended: only the new one is forwarded.
    with log_file.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "timestamp": "t", "run_id": run_id, "level": "error",
            "source": "training-worker", "message": "Training failed: boom", "curated": True,
        }) + "\n")
    tsv._tail_training_log(run_id, log_file, "1001", state)
    _wait_for(lambda: len(fake_worker_publisher.published) == 4)
    assert fake_worker_publisher.published[3][1]["event"] == "training.failed"
    assert fake_worker_publisher.published[3][1]["seq"] == 4


def test_tail_missing_file_is_a_noop(tmp_path):
    state = {"offset": 0, "seq": 0}
    tsv._tail_training_log("train-x", tmp_path / "nope.log.jsonl", None, state)
    assert state == {"offset": 0, "seq": 0}


def test_what_the_runner_says_never_reaches_the_user():
    from training_worker.handlers import training as handler

    sent = []
    handler.legacy._publish_training_event = lambda run_id, level, event, message, **meta: sent.append((event, message, meta))
    import json
    import tempfile
    from pathlib import Path

    log = Path(tempfile.mkdtemp()) / "events.jsonl"
    lines = [
        {"curated": True, "level": "error", "message": "Training failed: CUDA error at /srv/app/train.py line 4 on node-7"},
        {"curated": True, "message": "Epoch 2/10 completed", "percent": 20.0},
    ]
    log.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in lines))
    state = {"offset": 0, "seq": 0}
    ctx = type("C", (), {"cancelled": False, "report": lambda *a, **k: None})()
    handler._consume_log(ctx, "r1", log, None, state, [], 0.0, ("precision",), False)
    assert [e for e, _, _ in sent] == ["training.failed", "training.progress"]
    assert [m for _, m, _ in sent] == ["Training failed.", "Training in progress."]
    assert sent[0][2]["error_category"] == "unknown"
    assert sent[1][2]["milestone"] is True and sent[1][2]["eta_seconds"] >= 0 and sent[1][2]["epoch"] == 2
