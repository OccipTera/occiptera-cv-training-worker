"""The runner registry, the external runner's environment, the heartbeat budget and the confinement of what a runner writes."""

import json
import sys
import threading
from pathlib import Path

import pytest

from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import epoch_point
from cvf_core.queue.messages import JobKind
from cvf_core.worker.runner import NonRetryable, RunContext
from training_worker import runners
from training_worker.handlers import training as training_handler
from training_worker.runners import (
    ExternalRunner,
    ModuleRunner,
    UnsupportedFamilyError,
    resolve_family,
    runner_for,
)


def test_every_runner_the_shipped_contract_names_is_registered():
    contract = load_training_contract()
    assert {family.runner for family in contract.families} <= set(runners.RUNNERS)


def test_the_runner_comes_from_the_contract_family():
    contract = load_training_contract()
    plan = resolve_family(contract, "ultralytics.detect")
    assert (plan.task, plan.layout, plan.weights) == ("detect", "yolo-boxes", "framework")
    assert plan.runner is runners.RUNNERS["ultralytics"] is runner_for("ultralytics.detect")
    assert resolve_family(contract, "ultralytics.segment").layout == "yolo-polygons"


def test_an_unknown_family_and_an_unregistered_runner_are_refused(monkeypatch):
    contract = load_training_contract()
    with pytest.raises(UnsupportedFamilyError):
        resolve_family(contract, "nope")
    monkeypatch.delitem(runners.RUNNERS, "ultralytics")
    with pytest.raises(UnsupportedFamilyError, match="no runner 'ultralytics'"):
        resolve_family(contract, "ultralytics.detect")


def test_the_module_runner_starts_the_training_script_with_the_workers_environment():
    runner = runners.RUNNERS["ultralytics"]
    assert isinstance(runner, ModuleRunner) and runner.external is False
    command = runner.command(Path("req"), Path("res"), Path("log"))
    assert command[0] == sys.executable and command[-3:] == ["req", "res", "log"]
    assert runner.environment({"A": "1", "AZURE_X": "2"}) == {"A": "1", "AZURE_X": "2"}


def test_the_external_runner_command_is_its_argv_plus_the_three_files():
    runner = ExternalRunner(["python", "-I", "runner.py"])
    assert runner.external is True
    assert runner.command(Path("req"), Path("res"), Path("log")) == ["python", "-I", "runner.py", "req", "res", "log"]
    with pytest.raises(ValueError):
        ExternalRunner([])


def test_the_external_runner_environment_is_an_allow_list():
    base = {
        "PATH": "/bin", "SystemRoot": "C:\\Windows", "TEMP": "/t", "TMP": "/t", "TMPDIR": "/t", "HOME": "/h", "USERPROFILE": "C:\\u",
        "CUDA_VISIBLE_DEVICES": "0", "NVIDIA_VISIBLE_DEVICES": "all", "LD_LIBRARY_PATH": "/lib", "FOUNDRY_MODEL_DIR": "/models",
        "FOUNDRY_RUN_DIR": "/run", "FOUNDRY_WORKER_ID": "w", "AZURE_BLOB_CONNECTION_STRING": "UseDevelopmentStorage=true",
        "AZURE_CLIENT_SECRET": "s", "WORKER_SHARED_SECRET": "p", "WORKER_API_URL": "https://api", "HTTPS_PROXY": "http://p",
        "PYTHONPATH": "/code", "SOMETHING_ELSE": "x",
    }
    env = ExternalRunner(["x"]).environment(base)
    assert set(env) == {
        "PATH", "SystemRoot", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
        "LD_LIBRARY_PATH", "FOUNDRY_MODEL_DIR",
    }


# -- the heartbeat budget -----------------------------------------------------


def _point_for(family: str, epoch: int) -> dict:
    """An epoch point with every metric the family records, as long as a real one (values of 4 to 6 digits)."""
    return epoch_point(epoch, {metric: 0.123456789 / (1 + epoch * 0.01) for metric in load_training_contract().metric_ids_for(family)})


def _detect_point(epoch: int) -> dict:
    return _point_for("ultralytics.detect", epoch)


def _segment_point(epoch: int) -> dict:
    return _point_for("ultralytics.segment", epoch)


def test_1000_detection_points_still_send_80():
    points = training_handler._live_points([_detect_point(e) for e in range(1, 1001)])
    assert len(points) == 80
    assert len(json.dumps({"metrics": points}).encode()) <= training_handler.LIVE_POINTS_BYTES


def test_1000_segmentation_points_are_cut_to_fit_the_budget():
    points = training_handler._live_points([_segment_point(e) for e in range(1, 1001)])
    assert 2 < len(points) < 80
    assert len(json.dumps({"metrics": points}).encode()) < training_handler.LIVE_POINTS_BYTES
    assert points[0]["epoch"] == 1 and points[-1]["epoch"] == 1000  # the first and the last survive
    assert all("boxLoss" not in p for p in points)
    assert all(len(str(v).split(".")[-1]) <= 4 for p in points for v in p.values() if isinstance(v, float))


def test_a_short_run_sends_every_point():
    metrics = [_segment_point(e) for e in range(1, 6)]
    assert [p["epoch"] for p in training_handler._live_points(metrics)] == [1, 2, 3, 4, 5]


# -- what the handler accepts from a runner -----------------------------------


def _ctx():
    return RunContext("1", "train-x", JobKind.TRAINING_RUN, {}, threading.Event())


def _consume(tmp_path, content: bytes, metric_ids=("precision",)):
    log = tmp_path / "events.jsonl"
    log.write_bytes(content)
    metrics: list[dict] = []
    state = {"offset": 0, "seq": 0}
    percent = training_handler._consume_log(_ctx(), "train-x", log, None, state, metrics, 0.0, metric_ids)
    return metrics, percent, state


def test_event_lines_are_read_through_core_and_bad_ones_are_ignored(tmp_path):
    lines = [
        b"not json\n",
        b'{"epochMetrics": {"epoch": 1, "precision": 0.5, "other": 2}, "percent": 30}\n',
        b'{"epochMetrics": {"epoch": 2, "precision": NaN}, "percent": 120}\n',
        b"[1, 2]\n",
        b'{"epochMetrics": {"epoch": 3, "precision": 0.7}, "percent": 60}\n',
    ]
    metrics, percent, _ = _consume(tmp_path, b"".join(lines))
    assert metrics == [{"epoch": 1, "precision": 0.5}, {"epoch": 3, "precision": 0.7}]
    assert percent == 60.0


def test_a_line_over_the_limit_is_skipped_and_the_next_one_is_read(tmp_path):
    huge = b'{"message": "' + b"x" * 200_000 + b'"}\n'
    ok = b'{"epochMetrics": {"epoch": 1, "precision": 0.5}}\n'
    metrics, _, state = _consume(tmp_path, huge + ok)
    assert metrics == [{"epoch": 1, "precision": 0.5}]
    assert state["report_offset"] == len(huge) + len(ok)


def test_an_unfinished_last_line_waits_for_its_newline(tmp_path):
    first = b'{"epochMetrics": {"epoch": 1, "precision": 0.5}}\n'
    metrics, _, state = _consume(tmp_path, first + b'{"epochMetrics": {"epoch": 2, "prec')
    assert [p["epoch"] for p in metrics] == [1]
    assert state["report_offset"] == len(first)


def test_an_oversize_line_still_being_written_is_skipped_across_polls(tmp_path):
    log = tmp_path / "events.jsonl"
    metrics: list[dict] = []
    state = {"offset": 0, "seq": 0}
    log.write_bytes(b'{"message": "' + b"x" * 100_000)  # no newline yet
    training_handler._consume_log(_ctx(), "train-x", log, None, state, metrics, 0.0, ("precision",))
    with log.open("ab") as stream:
        stream.write(b"y" * 10 + b'"}\n{"epochMetrics": {"epoch": 1, "precision": 0.5}}\n')
    training_handler._consume_log(_ctx(), "train-x", log, None, state, metrics, 0.0, ("precision",))
    assert metrics == [{"epoch": 1, "precision": 0.5}]


def test_the_legacy_box_loss_is_allowed_only_with_the_box_training_loss():
    contract = load_training_contract()
    assert "boxLoss" in training_handler._event_metric_ids(contract, "ultralytics.detect")
    assert "boxLoss" not in training_handler._event_metric_ids(contract, "ultralytics.segment") or "trainBoxLoss" in contract.metric_ids_for("ultralytics.segment")


def test_weights_must_be_a_regular_file_inside_the_output_folder(worker_env, tmp_path, monkeypatch):
    from cvf_core.blob import keys
    from cvf_core.worker import job_io

    monkeypatch.setattr(job_io, "_blob_client", lambda: worker_env.blob_client)
    out = tmp_path / "out"
    out.mkdir()
    inside = out / "best.pt"
    inside.write_bytes(b"w")
    outside = tmp_path / "elsewhere.pt"
    outside.write_bytes(b"w")
    key = keys.training_key("train-x", "models/best.pt")
    container = worker_env.settings.blob.training_container
    request = {"artifact_container": container, "artifact_key": key}

    training_handler._publish_weights(request, "train-x", {"bestWeightsFile": str(inside)}, out)
    assert worker_env.blob_client.download_bytes(container, key) == b"w"
    with pytest.raises(NonRetryable, match="does not match"):
        training_handler._publish_weights(request, "train-x", {"bestWeightsFile": str(outside)}, out)
    with pytest.raises(NonRetryable, match="does not match"):
        training_handler._publish_weights(request, "train-x", {"bestWeightsFile": str(out / "missing.pt")}, out)
    with pytest.raises(NonRetryable, match="does not match"):
        training_handler._publish_weights(request, "train-x", {"bestWeightsFile": str(out / ".." / "elsewhere.pt")}, out)


def test_a_result_file_core_refuses_fails_the_run_and_a_missing_one_does_not(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    result = tmp_path / "result.json"
    assert training_handler._parse_runner_result(result, out) is None  # no file: the exit code decides
    result.write_text(json.dumps({"status": "completed", "bestWeightsFile": "../x.pt"}), encoding="utf-8")
    with pytest.raises(NonRetryable, match="does not match"):
        training_handler._parse_runner_result(result, out)
    result.write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    assert training_handler._parse_runner_result(result, out).status == "completed"
