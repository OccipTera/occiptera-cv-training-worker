# ruff: noqa: F811  (``run`` is a fixture imported from test_stub_runner and then used as an argument)
"""The parts of the runner sandbox (#298) that do not need a Linux kernel: fail closed, the per-family limit, the filter.

The Linux behaviour itself (a hostile runner confined by Landlock and seccomp) is in ``test_sandbox_linux.py``.
"""

import struct
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from stub_support import install_stub
from test_stub_runner import _context, run  # noqa: F401 - ``run`` is a fixture shared with the stub tests

from cvf_core.worker.runner import NonRetryable
from training_worker import runners, sandbox
from training_worker.handlers import training as training_handler
from training_worker.runners import ExternalRunner
from training_worker.sandbox import linux

CLOUD = "This model family cannot run safely on this worker, so the run did not start."
CONNECTOR = "This model family cannot run safely on this computer yet, so the run did not start. Move the run to the cloud."


def _unavailable(monkeypatch):
    status = sandbox.SandboxStatus(False, "test", "none", reason="no sandbox here")
    monkeypatch.setattr(sandbox, "available", lambda: status)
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
    monkeypatch.setenv("FOUNDRY_RUN_DIR", str(tmp_path / "runs"))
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

        def wait_applied(self, timeout=10.0):
            return sandbox.SandboxReport(False, reason="Landlock ABI 1 is below the required 3")

        def stop(self):
            stopped.append(True)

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


def test_clone_with_a_namespace_flag_is_refused_and_a_thread_clone_is_not():
    assert _run_filter(linux.NR_CLONE, 0x10000000) == EPERM  # CLONE_NEWUSER
    assert _run_filter(linux.NR_CLONE, 0x40000000) == EPERM  # CLONE_NEWNET
    assert _run_filter(linux.NR_CLONE, 0x003D0F00) == ALLOW  # what a thread start passes


def test_ordinary_calls_are_allowed_and_another_architecture_or_x32_is_killed():
    assert _run_filter(0) == ALLOW and _run_filter(1) == ALLOW and _run_filter(257) == ALLOW  # read, write, openat
    assert _run_filter(0, arch=0x40000028) == linux.SECCOMP_RET_KILL_PROCESS  # AArch64 has other numbers
    assert _run_filter(0x40000000 | 1) == linux.SECCOMP_RET_KILL_PROCESS  # the x32 ABI
