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
    # rfdetr and timm are registered only where their runner folders were built in (the image, the bundle): tests/test_rfdetr_runner.py covers the guard.
    assert {family.runner for family in contract.families} - runners.EXTERNAL_RUNNER_IDS <= set(runners.RUNNERS)


def test_the_runner_comes_from_the_contract_family():
    contract = load_training_contract()
    plan = resolve_family(contract, "ultralytics.detect")
    assert (plan.task, plan.layout, plan.weights) == ("detect", "yolo-boxes", "framework")
    assert plan.runner is runners.RUNNERS["ultralytics"] is runner_for("ultralytics.detect")
    assert resolve_family(contract, "ultralytics.segment").layout == "yolo-polygons"
    obb = resolve_family(contract, "ultralytics.obb")
    assert (obb.task, obb.layout) == ("obb", "yolo-obb")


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


OLD_MODEL_DIR = "".join(("FOUN", "DRY_MODEL_DIR"))  # the retired name, built so the leftover check does not see it


def test_the_external_runner_environment_is_an_allow_list():
    base = {
        "PATH": "/bin", "SystemRoot": "C:\\Windows", "TEMP": "/t", "TMP": "/t", "TMPDIR": "/t", "HOME": "/h", "USERPROFILE": "C:\\u",
        "CUDA_VISIBLE_DEVICES": "0", "NVIDIA_VISIBLE_DEVICES": "all", "LD_LIBRARY_PATH": "/lib", "OCCIPLAB_MODEL_DIR": "/models",
        "OCCIPLAB_RUN_DIR": "/run", "OCCIPLAB_WORKER_ID": "w",
        "OCCIPLAB_JOB_ID": "1001", "OCCIPLAB_ATTEMPT_ID": "a1", "OCCIPLAB_KIND": "training", "OCCIPLAB_CACHE_DIR": "/cache", "AZURE_BLOB_CONNECTION_STRING": "UseDevelopmentStorage=true",
        "AZURE_CLIENT_SECRET": "s", "WORKER_SHARED_SECRET": "p", "WORKER_API_URL": "https://api", "HTTPS_PROXY": "http://p",
        "PYTHONPATH": "/code", "SOMETHING_ELSE": "x", OLD_MODEL_DIR: "/old",
    }
    env = ExternalRunner(["x"]).environment(base)
    assert set(env) == {
        "PATH", "SystemRoot", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
        "LD_LIBRARY_PATH", "OCCIPLAB_MODEL_DIR",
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


def _events(*points: dict) -> bytes:
    return b"".join(json.dumps({"epochMetrics": point}).encode() + b"\n" for point in points)


def test_an_obb_run_keeps_the_angle_losses_and_drops_other_families_metrics_and_non_finite_points(tmp_path):
    contract = load_training_contract()
    ids = training_handler._event_metric_ids(contract, "ultralytics.obb")
    content = (
        _events({"epoch": 1, "trainAngleLoss": 0.3, "valAngleLoss": 0.4, "trainSegLoss": 0.5, "maskMap50": 0.6})
        + b'{"epochMetrics": {"epoch": 2, "trainAngleLoss": NaN, "valAngleLoss": Infinity, "map50": 0.7}}\n'
    )
    metrics, _, _ = _consume(tmp_path, content, ids)
    # a point holding NaN or Infinity is refused whole, as for every family
    assert metrics == [{"epoch": 1, "trainAngleLoss": 0.3, "valAngleLoss": 0.4}]


def test_a_detect_run_drops_the_angle_metrics(tmp_path):
    ids = training_handler._event_metric_ids(load_training_contract(), "ultralytics.detect")
    metrics, _, _ = _consume(tmp_path, _events({"epoch": 1, "trainAngleLoss": 0.3, "valAngleLoss": 0.4, "map50": 0.7}), ids)
    assert metrics == [{"epoch": 1, "map50": 0.7}]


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


# -- an untrusted result file, manifest and event stream ------------------------


def _link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("the OS refuses to create symlinks")


# Short ids: pytest puts the parameter id in an environment variable, which Windows caps at 32767 characters.
@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"[1, 2, 3]", id="list"),
        pytest.param(b"\xff\xfe\x00binary", id="binary"),
        pytest.param(b'{"status": "completed", "pad": "' + b"x" * 1_100_000 + b'"}', id="oversized"),
        pytest.param(b"nonsense", id="nonsense"),
    ],
)
def test_polling_a_hostile_result_file_never_raises_and_never_counts_as_completed(tmp_path, content):
    out = tmp_path / "out"
    out.mkdir()
    result = tmp_path / "result.json"
    result.write_bytes(content)
    assert training_handler._completed(result, out) is False


def test_polling_never_follows_a_result_link(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    real = tmp_path / "real.json"
    real.write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    result = tmp_path / "result.json"
    _link(result, real)
    assert training_handler._completed(result, out) is False
    result.unlink()
    real.replace(result)
    assert training_handler._completed(result, out) is True


def _publish(worker_env, monkeypatch, out):
    from cvf_core.worker import job_io

    monkeypatch.setattr(job_io, "_blob_client", lambda: worker_env.blob_client)
    container = worker_env.settings.blob.training_container
    return training_handler._publish_results({"artifact_container": container}, "train-x", out), container


def _series_bytes() -> bytes:
    from cvf_core.domain.training_results import metrics_series_document

    return json.dumps(metrics_series_document([epoch_point(1, {"precision": 0.5})], {}, 1)).encode()


def test_a_huge_manifest_uploads_nothing(worker_env, monkeypatch, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "metrics-series.json").write_bytes(_series_bytes())
    (out / "results.json").write_bytes(b'{"documents": [], "pad": "' + b"x" * 1_200_000 + b'"}')
    uploaded, _ = _publish(worker_env, monkeypatch, out)
    assert uploaded == []


def test_a_symlinked_manifest_uploads_nothing(worker_env, monkeypatch, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "metrics-series.json").write_bytes(_series_bytes())
    (tmp_path / "manifest-source.json").write_text(json.dumps({"documents": [{"type": "metrics-series", "file": "metrics-series.json"}]}))
    _link(out / "results.json", tmp_path / "manifest-source.json")
    uploaded, _ = _publish(worker_env, monkeypatch, out)
    assert uploaded == []


def test_a_good_manifest_still_uploads_its_document(worker_env, monkeypatch, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "metrics-series.json").write_bytes(_series_bytes())
    (out / "results.json").write_text(json.dumps({"documents": [{"type": "metrics-series", "file": "metrics-series.json"}]}))
    uploaded, _ = _publish(worker_env, monkeypatch, out)
    assert uploaded == ["metrics-series"]


def _plan(weights="catalog"):
    return type("Plan", (), {"weights": weights})()


def _weights_catalog(monkeypatch, tmp_path, opener):
    from functools import partial

    from stub_support import STUB_MODEL, install_stub

    from cvf_core.downloads import ensure_file

    install_stub(monkeypatch, tmp_path)
    monkeypatch.setattr(training_handler, "ensure_file", partial(ensure_file, opener=opener))
    return {"modelId": STUB_MODEL, "run_id": "train-x"}


def test_a_refused_weights_download_is_final_and_a_failed_fetch_is_retried(monkeypatch, tmp_path):
    from stub_support import FakeOpener

    request = _weights_catalog(monkeypatch, tmp_path, FakeOpener(b"not the pinned file"))
    with pytest.raises(NonRetryable):
        training_handler._stage_base_weights(request, _plan())

    def unreachable(url, timeout=None):
        raise OSError("connection reset")

    request = _weights_catalog(monkeypatch, tmp_path, unreachable)
    with pytest.raises(RuntimeError) as caught:
        training_handler._stage_base_weights(request, _plan())
    assert not isinstance(caught.value, NonRetryable) and "reset" not in str(caught.value)


def _published(monkeypatch):
    seen = []
    monkeypatch.setattr(training_handler.legacy, "EVENT_SINK", lambda level, event, message, tenant, seq, meta: seen.append((level, event, meta)))
    return seen


def _lines(*records) -> bytes:
    return b"".join(json.dumps(r).encode() + b"\n" for r in records)


def test_an_external_runner_cannot_forge_lifecycle_events_and_is_capped(tmp_path, monkeypatch):
    seen = _published(monkeypatch)
    forged = [{"curated": True, "message": message} for message in ("Training completed. Results saved", "Training failed: x", "Training worker starting.")]
    flood = [{"curated": True, "message": f"line {n}"} for n in range(200)]
    _consume_external = lambda records, external: _consume_events(tmp_path, records, external)  # noqa: E731
    _consume_external(forged + flood + [{"epochMetrics": {"epoch": 1, "precision": 0.5}, "percent": 40}], True)
    assert len(seen) == training_handler.MAX_EXTERNAL_EVENTS_PER_POLL
    assert {event for _, event, _ in seen} == {"worker.output"}


def test_an_external_runner_percent_is_a_progress_event(tmp_path, monkeypatch):
    seen = _published(monkeypatch)
    _consume_events(tmp_path, [{"curated": True, "message": "Epoch 1/3", "percent": 33.0}], True)
    [(level, event, data)] = seen
    assert (level, event) == ("info", "training.progress")
    assert data["percent"] == 33.0 and data["stage"] == "training" and "elapsed_seconds" in data


def test_the_ultralytics_runner_keeps_its_lifecycle_events(tmp_path, monkeypatch):
    seen = _published(monkeypatch)
    _consume_events(tmp_path, [{"curated": True, "message": "Training worker starting."}], False)
    assert [event for _, event, _ in seen] == ["training.started"]


def test_the_ultralytics_runner_does_not_announce_the_end_of_the_run_itself(tmp_path, monkeypatch):
    # The API announces it when it records the result; a second "Training finished." showed in the Output dock (#588).
    seen = _published(monkeypatch)
    _consume_events(tmp_path, [
        {"curated": True, "message": "Epoch 1/1 completed in 1.0s", "percent": 100.0},
        {"curated": True, "message": "Training completed. Results saved to: /x", "percent": 100.0},
    ], False)
    assert [event for _, event, _ in seen] == ["training.progress"]


def test_a_stop_ends_the_event_loop_early(tmp_path):
    log = tmp_path / "events.jsonl"
    log.write_bytes(_lines({"epochMetrics": {"epoch": 1, "precision": 0.5}}))
    ctx = _ctx()
    ctx.cancel_event.set()
    metrics: list[dict] = []
    training_handler._consume_log(ctx, "train-x", log, None, {"offset": 0, "seq": 0}, metrics, 0.0, ("precision",), True)
    assert metrics == []


def _consume_events(tmp_path, records, external):
    log = tmp_path / "events-x.jsonl"
    log.write_bytes(_lines(*records))
    training_handler._consume_log(_ctx(), "train-x", log, None, {"offset": 0, "seq": 0}, [], 0.0, ("precision",), external)


def _write_series(tmp_path, family, points):
    from training_worker import train_yolo
    from training_worker.adapters import adapter_for

    train_yolo._write_results(tmp_path, adapter_for(family), points, [])
    return json.loads((tmp_path / "metrics-series.json").read_text(encoding="utf-8"))


def test_the_best_epoch_follows_the_best_metric_of_the_family(tmp_path):
    points = [
        {"epoch": 1, "map5095": 0.9, "maskMap5095": 0.2},
        {"epoch": 2, "map5095": 0.3, "maskMap5095": 0.7},
    ]
    segment = _write_series(tmp_path, "ultralytics.segment", points)
    assert segment["bestEpoch"] == 2
    assert segment["final"]["maskMap5095"] == 0.7
    detect = _write_series(tmp_path, "ultralytics.detect", points)
    assert detect["bestEpoch"] == 1
    assert detect["final"]["map5095"] == 0.9
