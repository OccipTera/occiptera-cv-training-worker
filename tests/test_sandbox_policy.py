# ruff: noqa: F811  (``run`` is a fixture imported from test_stub_runner and then used as an argument)
"""The parts of the runner sandbox (#298) that do not need a Linux kernel: fail closed, the per-family limit, the filter.

The Linux behaviour itself (a hostile runner confined by Landlock and seccomp) is in ``test_sandbox_linux.py``.
"""

import json
import os
import struct
import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import stub_support
from stub_support import install_stub, install_unconfined
from test_stub_runner import _context, run  # noqa: F401 - ``run`` is a fixture shared with the stub tests

from cvf_core.worker.runner import Cancelled, NonRetryable
from training_worker import runners, sandbox
from training_worker.handlers import training as training_handler
from training_worker.runners import ExternalRunner
from training_worker.sandbox import linux

CLOUD = "This model family cannot run safely on this worker, so the run did not start."
CONNECTOR = "This model family cannot run safely on this computer yet, so the run did not start. Move the run to the cloud."


def _unavailable(monkeypatch):
    status = sandbox.SandboxStatus(False, "test", "none", reason="no sandbox here")
    monkeypatch.setattr(sandbox, "available", lambda connector=False: status)
    monkeypatch.setattr(sandbox, "start", lambda *a, **k: pytest.fail("a runner was started without a sandbox"))


def test_without_a_sandbox_the_run_fails_before_anything_is_downloaded(run, monkeypatch, tmp_path):
    opener = install_stub(monkeypatch, tmp_path)
    _unavailable(monkeypatch)
    downloads = []
    monkeypatch.setattr(training_handler, "legacy_blob_client", lambda: downloads.append(1))
    request, _, _ = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == CLOUD
    assert opener.calls == [] and downloads == []


def test_a_connector_run_is_told_to_move_to_the_cloud(run, monkeypatch, tmp_path):
    opener = install_stub(monkeypatch, tmp_path)
    _unavailable(monkeypatch)
    monkeypatch.setenv("OCCIPLAB_RUN_DIR", str(tmp_path / "runs"))
    request, _, _ = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == CONNECTOR
    assert opener.calls == []


def test_a_sandbox_that_cannot_start_fails_the_run_closed(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path)

    def refuse(*args, **kwargs):
        raise sandbox.SandboxUnavailableError("no launcher")

    monkeypatch.setattr(sandbox, "start", refuse)
    request, _, _ = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == CLOUD


def test_a_launcher_that_does_not_report_applied_stops_the_run(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path)
    stopped = []

    class Refused:
        pid = 1
        returncode = None

        def wait_applied(self, timeout=10.0, should_stop=None):
            return sandbox.SandboxReport(False, reason="Landlock ABI 1 is below the required 3")

        def stop(self):
            stopped.append(True)
            return True

        def poll(self):
            return None

    monkeypatch.setattr(sandbox, "start", lambda *a, **k: Refused())
    request, _, _ = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == CLOUD
    assert stopped == [True]


def _contract_with(minutes):
    family = SimpleNamespace(id="test.stub", task="detect", layout="coco-boxes", weights="catalog", runner="stub")
    if minutes is not Ellipsis:
        family.max_run_minutes = minutes
    return SimpleNamespace(family=lambda family_id: family if family_id == "test.stub" else None)


def test_a_family_limit_in_minutes_becomes_seconds_in_the_plan(monkeypatch):
    monkeypatch.setitem(runners.RUNNERS, "stub", ExternalRunner([sys.executable]))

    assert runners.resolve_family(_contract_with(90), "test.stub").max_run_seconds == 5400
    assert runners.resolve_family(_contract_with(None), "test.stub").max_run_seconds is None
    assert runners.resolve_family(_contract_with(Ellipsis), "test.stub").max_run_seconds is None  # a contract without the field


def test_a_family_limit_replaces_the_default_deadline(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path, mode="hang")
    monkeypatch.setattr(training_handler, "MAX_EXTERNAL_RUN_SECONDS", 3600)
    real = training_handler.resolve_family
    monkeypatch.setattr(training_handler, "resolve_family", lambda contract, family: replace(real(contract, family), max_run_seconds=3))
    request, _, _ = run

    with pytest.raises(NonRetryable) as caught:  # the default would be an hour: only the family's 3 seconds ends it
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == "The training run took longer than the allowed time and was stopped."


# --- the seccomp program, read by a small BPF interpreter (it runs everywhere; the kernel runs it on Linux) -----------------

def _run_filter(nr, arg0=0, arch=linux.AUDIT_ARCH_X86_64):
    data = struct.pack("<IIQ6Q", nr, arch, 0, arg0, 0, 0, 0, 0, 0)
    acc, pc = 0, 0
    program = linux.build_seccomp_program()
    while True:
        code, jt, jf, k = program[pc]
        pc += 1
        if code == 0x20:
            acc = struct.unpack_from("<I", data, k)[0]
        elif code == 0x15:
            pc += jt if acc == k else jf
        elif code == 0x45:
            pc += jt if acc & k else jf
        elif code == 0x06:
            return k
        else:
            raise AssertionError(code)


EPERM = linux.SECCOMP_RET_ERRNO | linux.EPERM
ENOSYS = linux.SECCOMP_RET_ERRNO | linux.ENOSYS
ALLOW = linux.SECCOMP_RET_ALLOW
AF_INET, AF_INET6, AF_NETLINK, AF_UNIX = 2, 10, 16, 1


@pytest.mark.parametrize("family, expected", [(AF_UNIX, ALLOW), (AF_INET, EPERM), (AF_INET6, EPERM), (AF_NETLINK, EPERM)])
@pytest.mark.parametrize("nr", [linux.NR_SOCKET, linux.NR_SOCKETPAIR])
def test_only_unix_sockets_are_allowed(nr, family, expected):
    assert _run_filter(nr, family) == expected


def test_io_uring_clone3_and_the_dangerous_calls_are_refused():
    assert {_run_filter(nr) for nr in linux.NR_IO_URING} == {ENOSYS}
    assert _run_filter(linux.NR_CLONE3) == ENOSYS
    assert {_run_filter(nr) for nr in linux.EPERM_SYSCALLS} == {EPERM}


def test_new_sessions_and_groups_and_the_mount_family_are_refused():
    for nr in (112, 109, 304, 303, 430, 431, 432, 433, 428, 429, 442):  # setsid, setpgid, handle calls, the new mount API
        assert _run_filter(nr) == EPERM


def test_clone_with_a_namespace_flag_is_refused_and_a_thread_clone_is_not():
    assert _run_filter(linux.NR_CLONE, 0x10000000) == EPERM  # CLONE_NEWUSER
    assert _run_filter(linux.NR_CLONE, 0x40000000) == EPERM  # CLONE_NEWNET
    assert _run_filter(linux.NR_CLONE, 0x003D0F00) == ALLOW  # what a thread start passes


def test_ordinary_calls_are_allowed_and_another_architecture_or_x32_is_killed():
    assert _run_filter(0) == ALLOW and _run_filter(1) == ALLOW and _run_filter(257) == ALLOW  # read, write, openat
    assert _run_filter(0, arch=0x40000028) == linux.SECCOMP_RET_KILL_PROCESS  # AArch64 has other numbers
    assert _run_filter(0x40000000 | 1) == linux.SECCOMP_RET_KILL_PROCESS  # the x32 ABI


# --- what the worker checks of a runner's output, with nothing confining the stub -----------------------------------------

MISMATCH = "The training result does not match this run."


def _can_link(tmp_path) -> bool:
    try:
        os.symlink(str(tmp_path), str(tmp_path / "probe-link"))
    except (OSError, NotImplementedError):
        return False
    return True


def _plant(run, monkeypatch, tmp_path, mode, link):
    if not _can_link(tmp_path):
        pytest.skip("this account cannot make links")
    install_stub(monkeypatch, tmp_path, mode=mode)
    install_unconfined(monkeypatch)
    wrapped = training_handler.external_request
    monkeypatch.setattr(training_handler, "external_request", lambda **fields: {**wrapped(**fields), "stub_link": str(link)})
    return run


def test_a_weights_file_that_is_a_link_is_not_published(run, monkeypatch, tmp_path):
    secret = tmp_path / "worker-secret.bin"
    secret.write_bytes(b"not the runner's to give")
    request, blob, settings = _plant(run, monkeypatch, tmp_path, "plant-best", secret)

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == MISMATCH
    assert blob.get_size(settings.blob.training_container, request["artifact_key"]) is None


def test_an_output_folder_replaced_by_a_link_is_not_published(run, monkeypatch, tmp_path):
    leak = tmp_path / "leak"
    leak.mkdir()
    (leak / "best.pt").write_bytes(b"a file the runner may not read")
    request, blob, settings = _plant(run, monkeypatch, tmp_path, "plant-model-out", leak)

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == MISMATCH
    assert blob.get_size(settings.blob.training_container, request["artifact_key"]) is None


def test_a_result_file_that_is_a_link_fails_the_run(run, monkeypatch, tmp_path):
    request, blob, settings = _plant(run, monkeypatch, tmp_path, "plant-result", tmp_path)

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == MISMATCH
    assert blob.get_size(settings.blob.training_container, request["artifact_key"]) is None


def test_an_events_file_that_is_a_link_fails_the_run_and_is_never_read(run, monkeypatch, tmp_path):
    foreign = tmp_path / "foreign.jsonl"
    foreign.write_text(json.dumps({"timestamp": "2026-01-01T00:00:00Z", "level": "info", "message": "x", "curated": True,
                                   "percent": 90.0, "epochMetrics": {"epoch": 9, "map5095": 0.9}}) + "\n")
    request, blob, settings = _plant(run, monkeypatch, tmp_path, "plant-events", foreign)
    ctx = _context(request)

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(ctx)

    assert caught.value.safe_message == MISMATCH
    assert not ctx.snapshot()["details"].get("metrics")  # no line of the linked file was read while the run went on
    assert blob.get_size(settings.blob.training_container, request["artifact_key"]) is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /dev/zero")
def test_an_events_file_linked_to_a_device_does_not_hang_the_run(run, monkeypatch, tmp_path):
    request, _, _ = _plant(run, monkeypatch, tmp_path, "plant-events", "/dev/zero")
    begun = time.monotonic()

    with pytest.raises(NonRetryable):  # the link fails the run; what matters is that the loop is not stuck reading
        training_handler.run_training(_context(request))

    assert time.monotonic() - begun < 60


def test_one_poll_reads_a_bounded_number_of_bytes(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_bytes(b"x" * (3 * training_handler.MAX_EVENT_BYTES_PER_POLL))  # one endless line
    state = {}

    training_handler._read_events(events, state)

    assert state["report_offset"] <= training_handler.MAX_EVENT_BYTES_PER_POLL + 70 * 1024
    training_handler._read_events(events, state)
    assert state["report_offset"] > training_handler.MAX_EVENT_BYTES_PER_POLL  # the next poll goes on from there


def test_a_runner_that_cannot_be_stopped_cleanly_fails_the_run(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path)
    install_unconfined(monkeypatch)
    monkeypatch.setattr(stub_support._PlainProcess, "group_clean", False)
    request, blob, settings = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == "The training run could not be stopped cleanly and was failed."
    assert blob.get_size(settings.blob.training_container, request["artifact_key"]) is None


def test_a_status_that_cannot_be_read_stops_the_runner_and_fails_the_run(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path)
    stopped = []

    class Broken:
        pid = 1
        returncode = None

        def wait_applied(self, timeout=10.0, should_stop=None):
            raise OSError("select failed")

        def stop(self):
            stopped.append(True)
            return True

        def poll(self):
            return None

    monkeypatch.setattr(sandbox, "start", lambda *a, **k: Broken())
    request, _, _ = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == CLOUD and stopped == [True]


def test_a_stop_while_the_sandbox_is_being_applied_cancels_the_run(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path)
    request, _, _ = run
    cancel = threading.Event()
    stopped = []

    class Waiting:
        pid = 1
        returncode = None

        def wait_applied(self, timeout=10.0, should_stop=None):
            cancel.set()
            assert should_stop()  # the handler hands over its own cancel flag
            return sandbox.SandboxReport(False, reason="stopped")

        def stop(self):
            stopped.append(True)
            return True

        def poll(self):
            return None

    monkeypatch.setattr(sandbox, "start", lambda *a, **k: Waiting())

    with pytest.raises(Cancelled):
        training_handler.run_training(_context(request, cancel))

    assert stopped == [True]


def test_a_runner_output_folder_with_a_link_inside_is_refused(tmp_path):
    if not _can_link(tmp_path):
        pytest.skip("this account cannot make links")
    work = tmp_path / "runner"
    (work / "model-out").mkdir(parents=True)
    (work / "result.json").write_text("{}")
    (work / "events.jsonl").write_text("")
    training_handler._check_runner_output(work, "r")  # plain files and folders pass
    (work / "model-out" / "nested").mkdir()
    (work / "model-out" / "nested" / "best.pt").write_bytes(b"w")
    training_handler._check_runner_output(work, "r")
    os.symlink(str(tmp_path), str(work / "model-out" / "nested" / "link"))

    with pytest.raises(NonRetryable):
        training_handler._check_runner_output(work, "r")


def test_shared_memory_cleanup_removes_only_what_is_new(monkeypatch, tmp_path):
    monkeypatch.setattr(sandbox, "SHM_DIR", str(tmp_path))
    (tmp_path / "old").write_text("x")
    before = sandbox.shm_snapshot()
    (tmp_path / "left").write_text("x")
    (tmp_path / "dir").mkdir()
    (tmp_path / "dir" / "inner").write_text("x")

    assert sandbox.shm_cleanup(before) is True
    assert sorted(p.name for p in tmp_path.iterdir()) == ["old"]
    assert sandbox.shm_cleanup(None) is True


def test_a_failed_runners_output_is_logged_without_control_characters(tmp_path, capsys):
    output = tmp_path / "out.log"
    output.write_bytes(b"fine\n\x1b[31m[training r] forged line\x07\n")

    training_handler._log_runner_output("r1", output)

    text = capsys.readouterr().out
    assert "\x1b" not in text and "\x07" not in text
    assert all(line.startswith(("[training r1]", "  runner> ")) for line in text.splitlines())


def _failing_cleanup(monkeypatch):
    monkeypatch.setattr(sandbox, "shm_cleanup", lambda before: False)


def test_a_cleanup_that_fails_fails_the_run_and_no_external_runner_starts_again(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path)
    _failing_cleanup(monkeypatch)
    request, _, _ = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == "The training run could not be stopped cleanly and was failed."
    assert sandbox.available().available is False  # sticky: the worker refuses until it is restarted
    started = []
    monkeypatch.setattr(sandbox, "start", lambda *a, **k: started.append(1))
    with pytest.raises(NonRetryable) as again:
        training_handler.run_training(_context(request))
    assert again.value.safe_message == CLOUD and started == []


def test_a_cleanup_that_fails_after_a_cancel_still_fails_the_run(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path, mode="hang")
    _failing_cleanup(monkeypatch)
    request, _, _ = run
    cancel = threading.Event()
    threading.Timer(2.0, cancel.set).start()

    with pytest.raises(NonRetryable):  # not Cancelled: the leftover is not hidden behind the cancel
        training_handler.run_training(_context(request, cancel))

    assert sandbox.available().available is False


def test_a_message_cannot_point_the_runner_at_a_video_of_its_own_choosing(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path)
    request, _, _ = run
    request["source_video"] = {**request["source_video"], "local_path": str(tmp_path / "somewhere" / "else.mp4")}

    result = training_handler.run_training(_context(request))

    assert result["results"] == ["metrics-series"]  # the worker fetched its own copy
