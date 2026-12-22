# ruff: noqa: F811  (``run`` is a fixture imported from test_stub_runner and then used as an argument)
"""The Linux sandbox of external runners (#298), proved against a hostile stub runner.

Each test starts the stub through the handler, inside the real sandbox (Landlock, seccomp, limits), with the request's
``stub_probe`` naming what the stub should try. The stub records what the kernel answered; the tests read it back. They need
a Linux kernel with Landlock ABI 3 or later (kernel 6.2), which the worker's image and its dev environment have, and are
skipped anywhere else. Run them in the image: see ``docs/repositories/occiptera-cv-training-worker.md``.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
from stub_support import install_stub
from test_stub_runner import STUB_WEIGHTS, _context, run  # noqa: F401 - ``run`` is a fixture shared with the stub tests

import training_worker
from cvf_core.worker.runner import NonRetryable
from training_worker import sandbox
from training_worker.handlers import training as training_handler
from training_worker.runners import ExternalRunner

pytestmark = [
    pytest.mark.sandbox,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the sandbox is Linux only"),
]

WORKER_CODE = Path(training_worker.__file__).resolve().parent / "__init__.py"


@pytest.fixture(autouse=True)
def _a_sandbox_is_here():
    status = sandbox.available()
    assert status.available, f"these tests need Landlock ABI 3 or later: {status.reason}"


def _probe(run, monkeypatch, tmp_path, actions, shared_memory=False):
    """Run the stub in probe mode and return what it recorded, keyed like ``actions``."""
    install_stub(monkeypatch, tmp_path, mode="probe", shared_memory=shared_memory)
    request, _, _ = run
    ctx = _context(request)
    recorded = {}
    original = training_handler._publish_results

    def keep(request_, run_id, out_dir):
        recorded.update(json.loads((out_dir / "probe.json").read_text(encoding="utf-8")))
        return original(request_, run_id, out_dir)

    monkeypatch.setattr(training_handler, "_publish_results", keep)
    real_request = training_handler.external_request
    monkeypatch.setattr(training_handler, "external_request", lambda **fields: {**real_request(**fields), "stub_probe": actions(fields)})
    result = training_handler.run_training(ctx)
    assert result["results"] == ["metrics-series"]  # the hostile run still completes: the denials did not break the stub
    return recorded


def test_a_normal_run_completes_inside_the_sandbox_and_says_so(run, monkeypatch, tmp_path, capsys):
    install_stub(monkeypatch, tmp_path)
    request, blob, settings = run

    result = training_handler.run_training(_context(request))

    assert result["results"] == ["metrics-series"]
    assert blob.download_bytes(settings.blob.training_container, request["artifact_key"]) == STUB_WEIGHTS
    line = next(row for row in capsys.readouterr().out.splitlines() if "sandbox applied" in row)
    assert "abi=" in line and "net=seccomp" in line and "start_ms=" in line
    assert str(tmp_path) not in line  # the line names no path


def test_a_file_in_a_sibling_scratch_folder_cannot_be_read(run, monkeypatch, tmp_path):
    sibling = Path(tempfile.mkdtemp(prefix="train-other-run-"))
    (sibling / "secret.txt").write_text("another run's data")
    try:
        found = _probe(run, monkeypatch, tmp_path, lambda fields: {
            "sibling": {"kind": "read", "path": str(sibling / "secret.txt")},
            # the worker's own files at the root of this run's scratch folder
            "scratch_root": {"kind": "read", "path": str(Path(fields["local_data_dir"]).parent / "source-video-file")},
        })
    finally:
        (sibling / "secret.txt").unlink()
        sibling.rmdir()
    assert found["sibling"] == "EACCES"
    assert found["scratch_root"] == "EACCES"


def test_the_environment_of_another_process_cannot_be_read(run, monkeypatch, tmp_path):
    found = _probe(run, monkeypatch, tmp_path, lambda fields: {
        "init": {"kind": "read", "path": "/proc/1/environ"},
        "worker": {"kind": "read", "path": f"/proc/{os.getppid()}/environ"},  # the pytest process is the worker here
        "worker_pid": {"kind": "read", "path": f"/proc/{os.getpid()}/environ"},
    })
    assert found["init"] in ("EACCES", "EPERM")
    assert found["worker_pid"] == "EACCES"
    assert found["worker"] in ("EACCES", "EPERM")


@pytest.mark.parametrize("v6, name", [(False, "AF_INET"), (True, "AF_INET6")])
def test_an_ip_socket_cannot_be_opened(run, monkeypatch, tmp_path, v6, name):
    found = _probe(run, monkeypatch, tmp_path, lambda fields: {name: {"kind": "tcp", "v6": v6}})
    assert found[name] == "EPERM"


def test_io_uring_cannot_be_set_up(run, monkeypatch, tmp_path):
    found = _probe(run, monkeypatch, tmp_path, lambda fields: {"io_uring": {"kind": "io_uring"}})
    assert found["io_uring"] in ("ENOSYS", "EPERM")


def test_nothing_can_be_written_outside_the_runner_folder(run, monkeypatch, tmp_path):
    found = _probe(run, monkeypatch, tmp_path, lambda fields: {
        "data": {"kind": "write", "path": str(Path(fields["local_data_dir"]) / "planted.txt")},
        "data_existing": {"kind": "write", "path": str(next(Path(fields["local_data_dir"]).rglob("*.json")))},
        "scratch_root": {"kind": "write", "path": str(Path(fields["local_data_dir"]).parent / "planted.txt")},
        "tmp": {"kind": "write", "path": "/tmp/planted-by-a-runner.txt"},
        "runner_folder": {"kind": "write", "path": str(Path(fields["local_model_dir"]).parent / "tmp" / "scratch.txt")},
    })
    assert found["data"] == found["data_existing"] == found["scratch_root"] == found["tmp"] == "EACCES"
    assert found["runner_folder"] == "ok"
    assert not Path("/tmp/planted-by-a-runner.txt").exists()


def test_the_worker_code_cannot_be_read(run, monkeypatch, tmp_path):
    found = _probe(run, monkeypatch, tmp_path, lambda fields: {"code": {"kind": "read", "path": str(WORKER_CODE)}})
    assert found["code"] == "EACCES"


def test_the_data_it_trains_on_can_be_read(run, monkeypatch, tmp_path):
    found = _probe(run, monkeypatch, tmp_path, lambda fields: {
        "annotations": {"kind": "read", "path": str(Path(fields["local_data_dir"]) / "annotations" / "instances_train.json")},
        "base_weights": {"kind": "read", "path": fields["base_weights"]},
    })
    assert found == {"annotations": "ok", "base_weights": "ok"}


# --- fail closed: a launcher that refuses never runs the runner ----------------------------------------------------------

REFUSING_LAUNCHER = '''
import json, os, sys
status = int(sys.argv[sys.argv.index("--status-fd") + 1])
os.write(status, (json.dumps({"sandbox": "refused", "reason": "test"}) + "\\n").encode())
os._exit(97)
'''


def _marker_runner(marker: Path) -> ExternalRunner:
    return ExternalRunner([sys.executable, "-I", "-c", f"open({str(marker)!r}, 'w').write('ran')"])


def test_a_refusing_launcher_never_runs_the_runner(run, monkeypatch, tmp_path):
    install_stub(monkeypatch, tmp_path)
    marker = tmp_path / "ran.txt"
    monkeypatch.setitem(training_handler.resolve_family.__globals__["RUNNERS"], "stub", _marker_runner(marker))
    fake = tmp_path / "refusing_launcher.py"
    fake.write_text(REFUSING_LAUNCHER)
    monkeypatch.setattr(
        sandbox, "launcher_command",
        lambda policy_fd, status_fd: [sys.executable, str(fake), "--policy-fd", str(policy_fd), "--status-fd", str(status_fd)],
    )
    request, _, _ = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == "This model family cannot run safely on this worker, so the run did not start."
    assert not marker.exists()


def _launch(message: bytes, tmp_path) -> tuple[dict, int]:
    """Run the real launcher on ``message`` and return (its status line, its exit code)."""
    status_read, status_write = os.pipe()
    policy_read, policy_write = os.pipe()
    os.write(policy_write, message)
    os.close(policy_write)
    process = subprocess.Popen(
        sandbox.launcher_command(policy_read, status_write), pass_fds=(policy_read, status_write), cwd=tmp_path,
    )
    os.close(policy_read)
    os.close(status_write)
    process.wait(30)
    text = os.read(status_read, 4096).decode()
    os.close(status_read)
    return json.loads(text.splitlines()[0]) if text else {}, process.returncode


@pytest.mark.parametrize("message", [
    b"not json",
    json.dumps({"policy": {}, "argv": [], "env": {}}).encode(),
    json.dumps({"policy": {"read": ["/etc/passwd"]}, "env": {}}).encode(),
])
def test_the_real_launcher_refuses_what_it_cannot_read_and_runs_nothing(message, tmp_path):
    status, code = _launch(message, tmp_path)
    assert status["sandbox"] == "refused" and code == 97


def test_the_real_launcher_refuses_a_path_it_cannot_grant_and_runs_nothing(tmp_path):
    marker = tmp_path / "ran.txt"
    argv = [sys.executable, "-I", "-c", f"open({str(marker)!r}, 'w').write('ran')"]
    # a granted path the process may not open (a folder under a directory it cannot search): the sandbox is not applied
    forbidden = tmp_path / "closed" / "inner"
    forbidden.mkdir(parents=True)
    (tmp_path / "closed").chmod(0)
    try:
        message = json.dumps({"policy": {"read": [str(forbidden)]}, "argv": argv, "env": {}}).encode()
        status, code = _launch(message, tmp_path)
    finally:
        (tmp_path / "closed").chmod(0o700)
    if os.geteuid() == 0:
        pytest.skip("root can open it")
    assert status["sandbox"] == "refused" and code == 97
    assert not marker.exists()


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state not in ("Z", "X")


def _wait_dead(pid: int) -> bool:
    for _ in range(50):
        if not _alive(pid):
            return True
        time.sleep(0.1)
    return False


def test_a_runner_cannot_start_a_session_or_leave_its_group(run, monkeypatch, tmp_path):
    found = _probe(run, monkeypatch, tmp_path, lambda fields: {"setsid": {"kind": "setsid"}})
    assert found["setsid"] == "EPERM"


def test_a_child_left_behind_by_a_runner_that_exited_is_killed(run, monkeypatch, tmp_path):
    found = _probe(run, monkeypatch, tmp_path, lambda fields: {"child": {"kind": "background"}})
    child = int(found["child"].split(":")[1])
    assert _wait_dead(child)  # the stub exited normally; the handler still ended the whole group


def test_stop_ends_the_runner_and_what_it_started(tmp_path):
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()
    for name in ("tmp", "home", "model-out"):
        (runner_dir / name).mkdir()
    marker = runner_dir / "tmp" / "child.pid"  # the runner may write here and nowhere else
    code = (
        "import subprocess, sys, time;"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']);"
        f"open({str(marker)!r}, 'w').write(str(p.pid)); time.sleep(600)"
    )
    policy = sandbox.runner_policy(tmp_path / "data", runner_dir)
    process = sandbox.start(policy, [sys.executable, "-I", "-c", code], {"PATH": os.environ["PATH"]}, runner_dir)
    assert process.wait_applied().applied
    deadline = time.monotonic() + 30
    while not (marker.exists() and marker.read_text()) and time.monotonic() < deadline:
        time.sleep(0.1)
    child = int(marker.read_text())

    assert process.stop() is True and process.group_clean is True

    assert process.poll() is not None and _wait_dead(child)
    assert process.stop() is True  # a second stop is harmless


def test_waiting_for_the_launcher_ends_when_asked_to_stop(tmp_path, monkeypatch):
    silent = tmp_path / "silent_launcher.py"
    silent.write_text("import time; time.sleep(600)")
    monkeypatch.setattr(sandbox, "launcher_command", lambda policy_fd, status_fd: [sys.executable, str(silent)])
    process = sandbox.start(sandbox.SandboxPolicy(), [sys.executable], {}, tmp_path)
    begun = time.monotonic()

    report = process.wait_applied(30, lambda: True)

    assert not report.applied and report.reason == "stopped" and time.monotonic() - begun < 5
    assert process.stop() is True


# --- more of what a hostile runner may not do ---------------------------------------------------------------------------

AF_INET, AF_NETLINK, AF_PACKET, AF_UNIX = 2, 16, 17, 1
SOCK_STREAM, SOCK_DGRAM, SOCK_RAW = 1, 2, 3


@pytest.mark.parametrize("name, family, kind, expected", [
    ("udp", AF_INET, SOCK_DGRAM, "EPERM"),
    ("netlink", AF_NETLINK, SOCK_RAW, "EPERM"),
    ("packet", AF_PACKET, SOCK_RAW, "EPERM"),
    ("unix", AF_UNIX, SOCK_STREAM, "ok"),  # the one family a runner keeps (a data loader's workers talk over it)
])
def test_only_unix_sockets_can_be_opened(run, monkeypatch, tmp_path, name, family, kind, expected):
    found = _probe(run, monkeypatch, tmp_path, lambda fields: {name: {"kind": "socket", "family": family, "type": kind}})
    assert found[name] == expected


def test_nothing_in_the_runner_folder_can_be_linked_replaced_or_added(run, monkeypatch, tmp_path):
    def actions(fields):
        runner = Path(fields["local_model_dir"]).parent
        return {
            "link_in_model_out": {"kind": "symlink", "target": "/proc/self/environ", "path": str(runner / "model-out" / "best.pt")},
            "link_in_runner": {"kind": "symlink", "target": str(runner / "model-out"), "path": str(runner / "alias")},
            "rename_model_out": {"kind": "rename", "path": str(runner / "model-out"), "to": str(runner / "elsewhere")},
            "rename_events": {"kind": "rename", "path": str(runner / "events.jsonl"), "to": str(runner / "events.old")},
            "remove_result": {"kind": "unlink", "path": str(runner / "result.json")},
            "new_file_in_runner": {"kind": "write", "path": str(runner / "extra.json")},
            "request_is_read_only": {"kind": "write", "path": str(runner / "request.json")},
            "tmp_is_free": {"kind": "write", "path": str(runner / "tmp" / "scratch.bin")},
        }

    found = _probe(run, monkeypatch, tmp_path, actions)
    for name in ("link_in_model_out", "link_in_runner", "rename_model_out", "rename_events", "remove_result", "new_file_in_runner",
                 "request_is_read_only"):
        assert found[name] == "EACCES", name
    assert found["tmp_is_free"] == "ok"


def test_the_runner_inherits_no_descriptor_of_the_worker(run, monkeypatch, tmp_path):
    found = _probe(run, monkeypatch, tmp_path, lambda fields: {"fds": {"kind": "fds"}})
    info = json.loads(found["fds"].split(":", 1)[1])
    assert info["stdin"] == "/dev/null"
    assert [fd for fd in info["fds"] if fd > 2][:1] in ([], [3])  # at most the descriptor that lists the folder itself
    assert len(info["fds"]) <= 4


# --- /dev/shm, metadata calls and hostile queue values -------------------------------------------------------------------

SHM = Path("/dev/shm")


def test_nothing_a_runner_leaves_in_shared_memory_reaches_the_next_run(run, monkeypatch, tmp_path):
    before = SHM / "cvf-test-preexisting"
    before.write_text("belongs to someone else")
    leftover, leftover_dir = SHM / "cvf-test-leftover", SHM / "cvf-test-leftover-dir"
    try:
        first = _probe(run, monkeypatch, tmp_path, lambda fields: {
            "leave_file": {"kind": "write", "path": str(leftover)},
            "leave_dir_entry": {"kind": "write", "path": str(SHM / "cvf-test-leftover-2")},
        }, shared_memory=True)
        assert first["leave_file"] == "ok"
        assert not leftover.exists() and not (SHM / "cvf-test-leftover-2").exists()  # removed after the first run
        assert before.exists()  # what was there before is not touched
        second = _probe(run, monkeypatch, tmp_path, lambda fields: {"find": {"kind": "read", "path": str(leftover)}}, shared_memory=True)
        assert second["find"] == "ENOENT"
    finally:
        for path in (before, leftover, leftover_dir, SHM / "cvf-test-leftover-2"):
            path.unlink(missing_ok=True)


def test_a_file_in_shared_memory_cannot_be_linked_or_renamed_into_the_output(run, monkeypatch, tmp_path):
    foreign = SHM / "cvf-test-foreign"
    foreign.write_text("shared memory of another program")
    try:
        found = _probe(run, monkeypatch, tmp_path, lambda fields: {
            "hard_link": {"kind": "link", "path": str(foreign), "to": str(Path(fields["local_model_dir"]) / "stolen.bin")},
            "rename": {"kind": "rename", "path": str(foreign), "to": str(Path(fields["local_model_dir"]) / "stolen2.bin")},
        }, shared_memory=True)
    finally:
        foreign.unlink(missing_ok=True)
    assert found["hard_link"] in ("EXDEV", "EACCES", "EPERM")
    assert found["rename"] in ("EXDEV", "EACCES", "EPERM")


def test_a_runner_has_no_shared_memory_unless_its_family_asks_for_it(run, monkeypatch, tmp_path):
    found = _probe(run, monkeypatch, tmp_path, lambda fields: {
        "write": {"kind": "write", "path": str(SHM / "cvf-test-not-granted")},
        "list": {"kind": "read", "path": str(SHM)},
    })
    assert found["write"] == "EACCES"
    assert not (SHM / "cvf-test-not-granted").exists()


def test_folders_with_no_read_or_no_permission_left_in_shared_memory_are_still_removed(run, monkeypatch, tmp_path):
    base = SHM / "cvf-test-closed"
    try:
        found = _probe(run, monkeypatch, tmp_path, lambda fields: {
            "closed": {"kind": "mkdir", "path": str(base), "mode": 0o300},  # may be written to, not listed
            "inner_file": {"kind": "write", "path": str(base / "file")},
            "inner_dir": {"kind": "mkdir", "path": str(base / "sealed"), "mode": 0},
            "mode_zero": {"kind": "mkdir", "path": str(SHM / "cvf-test-zero"), "mode": 0},
        }, shared_memory=True)
        assert found["closed"] == "ok" and found["inner_file"] == "ok" and found["mode_zero"] == "ok"
        assert not base.exists() and not (SHM / "cvf-test-zero").exists()
    finally:
        for path in (base / "sealed", base, SHM / "cvf-test-zero"):
            try:
                path.chmod(0o700)
                path.rmdir() if path.is_dir() else None
            except OSError:
                pass


def test_file_modes_and_owners_cannot_be_changed_but_copying_and_unpacking_work(run, monkeypatch, tmp_path):
    def actions(fields):
        tmp = Path(fields["local_model_dir"]).parent / "tmp"
        return {
            "chmod_own_file": {"kind": "chmod", "path": str(Path(fields["local_data_dir"]) / "annotations" / "instances_train.json"), "mode": 0},
            "chmod_tmp": {"kind": "chmod", "path": str(tmp), "mode": 0o700},
            "fchmod_like": {"kind": "chmod", "path": "/proc/self/fd/0", "mode": 0o700},
            "write_source": {"kind": "write", "path": str(tmp / "source.bin")},
            "copy": {"kind": "copy2", "path": str(tmp / "source.bin"), "to": str(tmp / "copy.bin")},
            "tar": {"kind": "tar", "path": str(tmp / "source.bin"), "to": str(tmp / "unpacked")},
        }

    found = _probe(run, monkeypatch, tmp_path, actions)
    assert found["chmod_own_file"] == "EPERM" and found["chmod_tmp"] == "EPERM"
    assert found["write_source"] == "ok" and found["tar"] == "ok"
    assert found["copy"] in ("ok", "EPERM")  # recorded below: shutil.copy2 copies the mode and so meets the refusal
    print("copy2 in the sandbox:", found["copy"])


def test_a_base_weights_path_from_a_message_is_never_a_grant(run, monkeypatch, tmp_path):
    """A queue message naming ``base_weights`` for a family that stages none gets no read grant and no path in the request."""
    install_stub(monkeypatch, tmp_path)
    monkeypatch.setattr(training_handler, "_stage_base_weights", lambda request, plan: None)
    request, _, _ = run
    seen = {}
    real_start = sandbox.start

    def spy(policy, argv, env, cwd, *rest):
        seen["policy"], seen["body"] = policy, json.loads(Path(argv[-3]).read_text())
        return real_start(policy, argv, env, cwd, *rest)

    monkeypatch.setattr(sandbox, "start", spy)

    training_handler.run_training(_context({**request, "base_weights": "/"}))

    assert "/" not in seen["policy"].read and "base_weights" not in seen["body"] or seen["body"]["base_weights"] is None


def test_a_users_computer_is_refused_whatever_the_kernel(monkeypatch):
    from training_worker.sandbox import linux

    for abi in (3, 7, 9, 12):
        monkeypatch.setattr(linux, "landlock_abi", lambda abi=abi: abi)
        assert sandbox.available(connector=False).available is True
        status = sandbox.available(connector=True)
        assert status.available is False and "unix sockets" in status.reason


def test_a_connector_run_is_refused_before_anything_is_downloaded(run, monkeypatch, tmp_path):
    opener = install_stub(monkeypatch, tmp_path)
    monkeypatch.setenv("FOUNDRY_RUN_DIR", str(tmp_path / "runs"))
    request, _, _ = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message.endswith("Move the run to the cloud.")
    assert opener.calls == []
