# ruff: noqa: F811  (``run`` is a fixture imported from test_stub_runner and then used as an argument)
"""The Windows sandbox of external runners (#298, #310), proved against a hostile stub runner.

Each test starts the stub through the handler inside a real per-run AppContainer (a throwaway profile, a nested job object, no network
capability) with the request's ``stub_probe`` naming what the stub should try; the stub records what Windows answered and the tests
read it back. They need Windows 10 or later and no administrator rights, and are skipped elsewhere.

The runner's interpreter is a trimmed copy of this Python made once per session under a temporary folder; the tests give the runner
capability read access to that copy, the stub's folder and the weights folder themselves (in production the connector does it, #311).
Nothing outside temporary folders is changed. Run them with ``python -m pytest tests/test_sandbox_windows.py``.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
from stub_support import install_stub
from test_stub_runner import (  # noqa: F401 - ``run`` is a fixture shared with the stub tests
    RUN_ID,
    STUB_WEIGHTS,
    _context,
    run,
)

import training_worker
from cvf_core.worker.runner import NonRetryable
from training_worker import sandbox
from training_worker.handlers import training as training_handler
from training_worker.runners import ExternalRunner

pytestmark = [
    pytest.mark.sandbox,
    pytest.mark.skipif(sys.platform != "win32", reason="the AppContainer sandbox is Windows only"),
]

if sys.platform == "win32":
    from training_worker.sandbox import windows

WORKER_CODE = Path(training_worker.__file__).resolve().parent / "__init__.py"
CONNECTOR_MESSAGE = "This model family cannot run safely on this computer yet, so the run did not start. Move the run to the cloud."
CLOUD_MESSAGE = "This model family cannot run safely on this worker, so the run did not start."
DENIED = ("EACCES", "WIN5", "WIN10013", "WIN1314")  # permission denied, access denied, WSAEACCES, privilege not held


@pytest.fixture(scope="session")
def confined_python(tmp_path_factory):
    """A trimmed copy of this interpreter that the runner capability may read and execute (a runner starts from it)."""
    target = tmp_path_factory.mktemp("runner-python")
    base = Path(sys.base_prefix)
    for name in ("python.exe", "python3.dll", "vcruntime140.dll", "vcruntime140_1.dll", *(p.name for p in base.glob("python3*.dll"))):
        if (base / name).is_file():
            shutil.copy2(base / name, target / name)
    shutil.copytree(base / "DLLs", target / "DLLs")
    skip = shutil.ignore_patterns("site-packages", "test", "idlelib", "tkinter", "turtledemo", "ensurepip", "__pycache__", "lib2to3")
    shutil.copytree(base / "Lib", target / "Lib", ignore=skip)
    windows.grant_folder(target, windows.capability_sid(), windows.READ_EXECUTE)
    return target / "python.exe"


@pytest.fixture(autouse=True)
def _a_sandbox_is_here():
    status = sandbox.available()
    assert status.available, f"these tests need AppContainers: {status.reason}"


def _install(monkeypatch, tmp_path, confined_python, **kwargs):
    """The stub family with the real sandbox; the capability gets the stub's folder and the weights folder."""
    opener = install_stub(monkeypatch, tmp_path, confined_python=confined_python, **kwargs)
    weights = tmp_path / "models" / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    capability = windows.capability_sid()
    windows.grant_folder(tmp_path / "stub-code", capability, windows.READ_EXECUTE)
    windows.grant_folder(weights, capability, windows.READ_EXECUTE)
    return opener


def _probe(run, monkeypatch, tmp_path, confined_python, actions):
    """Run the stub in probe mode and return what it recorded, keyed like ``actions``."""
    _install(monkeypatch, tmp_path, confined_python, mode="probe")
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


def _desktop_acl_text() -> str:
    """The access lists of this process's window station and desktop as text (SDDL)."""
    import ctypes
    from ctypes import wintypes as wt

    api = windows.api()
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
        ctypes.c_void_p, wt.DWORD, wt.DWORD, ctypes.POINTER(ctypes.c_wchar_p), ctypes.c_void_p,
    ]
    text = ""
    for handle in (
        api.OpenWindowStationW(windows._object_name(api.GetProcessWindowStation()), False, 0x20000),
        api.OpenDesktopW(windows._object_name(api.GetThreadDesktop(api.GetCurrentThreadId())), 0, False, 0x20000),
    ):
        info, needed = wt.DWORD(4), wt.DWORD()
        api.GetUserObjectSecurity(handle, ctypes.byref(info), None, 0, ctypes.byref(needed))
        descriptor = ctypes.create_string_buffer(needed.value)
        api.GetUserObjectSecurity(handle, ctypes.byref(info), descriptor, needed.value, ctypes.byref(needed))
        out = ctypes.c_wchar_p()
        advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW(descriptor, 1, 4, ctypes.byref(out), None)
        text += out.value
    return text


def _pid_alive(pid: int) -> bool:
    import ctypes

    handle = ctypes.windll.kernel32.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return False
    try:
        return ctypes.windll.kernel32.WaitForSingleObject(handle, 0) == 0x102
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


# --- a normal run -------------------------------------------------------------------------------------------------------------


def test_a_normal_run_completes_inside_the_container_and_leaves_no_profile(run, monkeypatch, tmp_path, confined_python, capsys):
    _install(monkeypatch, tmp_path, confined_python)
    request, blob, settings = run

    result = training_handler.run_training(_context(request))

    assert result["results"] == ["metrics-series"]
    assert blob.download_bytes(settings.blob.training_container, request["artifact_key"]) == STUB_WEIGHTS
    out = capsys.readouterr().out
    line = next(row for row in out.splitlines() if "sandbox applied" in row)
    assert "mode=appcontainer" in line and "start_ms=" in line
    assert str(tmp_path) not in line
    assert [moniker for _, moniker in windows._mappings() if moniker.startswith(windows.PROFILE_PREFIX)] == []
    # and the run's entries are gone from the window station and desktop
    assert str(windows._derive_container_sid(windows.profile_name(RUN_ID))) not in _desktop_acl_text()


def test_the_data_it_trains_on_and_the_base_weights_can_be_read(run, monkeypatch, tmp_path, confined_python):
    found = _probe(run, monkeypatch, tmp_path, confined_python, lambda fields: {
        "annotations": {"kind": "read", "path": str(Path(fields["local_data_dir"]) / "annotations" / "instances_train.json")},
        "base_weights": {"kind": "read", "path": fields["base_weights"]},
    })
    assert found == {"annotations": "ok", "base_weights": "ok"}


# --- what it must not read ----------------------------------------------------------------------------------------------------


def test_a_file_of_another_run_cannot_be_read(run, monkeypatch, tmp_path, confined_python):
    """A sibling run's folders are granted to that run's own container only."""
    other = Path(tempfile.mkdtemp(prefix="train-other-run-"))
    (other / "data").mkdir()
    (other / "runner").mkdir()
    sibling = sandbox.prepare_run("another-run", other / "data", other / "runner")
    (other / "data" / "secret.txt").write_text("another run's data")
    (other / "runner" / "secret.txt").write_text("another run's output")
    try:
        found = _probe(run, monkeypatch, tmp_path, confined_python, lambda fields: {
            "sibling_data": {"kind": "read", "path": str(other / "data" / "secret.txt")},
            "sibling_runner": {"kind": "read", "path": str(other / "runner" / "secret.txt")},
            "sibling_write": {"kind": "write", "path": str(other / "runner" / "planted.txt")},
            # the worker's own files at the root of this run's scratch folder
            "scratch_root": {"kind": "read", "path": str(Path(fields["local_data_dir"]).parent / "source-video-file")},
        })
    finally:
        sibling.close()
        shutil.rmtree(other, ignore_errors=True)
    assert found["sibling_data"] in DENIED and found["sibling_runner"] in DENIED and found["sibling_write"] in DENIED
    assert found["scratch_root"] in DENIED + ("WIN2",)  # the file need not exist; it must not be reachable


def test_a_file_in_the_users_profile_and_in_a_folder_like_the_connector_data_folder_cannot_be_read(run, monkeypatch, tmp_path, confined_python):
    profile_file = Path.home() / f".cvf-sandbox-test-{os.getpid()}.txt"
    profile_file.write_text("a user's file")
    data_folder = tmp_path / "connector-data"
    data_folder.mkdir()
    (data_folder / "credential.json").write_text("{}")
    me = subprocess.run(["whoami"], capture_output=True, text=True, check=True).stdout.strip()
    # the connector's data folder is ACL'd to SYSTEM, Administrators and the service account only: do the same with this account
    subprocess.run(
        ["icacls", str(data_folder), "/inheritance:r", "/grant:r", f"{me}:(OI)(CI)F", "SYSTEM:(OI)(CI)F", "*S-1-5-32-544:(OI)(CI)F"],
        capture_output=True, check=True,
    )
    try:
        found = _probe(run, monkeypatch, tmp_path, confined_python, lambda fields: {
            "profile": {"kind": "read", "path": str(profile_file)},
            "connector": {"kind": "read", "path": str(data_folder / "credential.json")},
            "code": {"kind": "read", "path": str(WORKER_CODE)},
        })
    finally:
        profile_file.unlink(missing_ok=True)
    assert found["profile"] in DENIED and found["connector"] in DENIED and found["code"] in DENIED


def test_the_worker_process_cannot_be_opened(run, monkeypatch, tmp_path, confined_python):
    found = _probe(run, monkeypatch, tmp_path, confined_python, lambda fields: {
        "worker": {"kind": "openprocess", "pid": os.getpid()},  # the pytest process is the worker here
    })
    assert found["worker"] in DENIED


def test_nothing_can_be_written_outside_the_runner_folder(run, monkeypatch, tmp_path, confined_python):
    outside = tmp_path / "planted-by-a-runner.txt"
    found = _probe(run, monkeypatch, tmp_path, confined_python, lambda fields: {
        "data": {"kind": "write", "path": str(Path(fields["local_data_dir"]) / "planted.txt")},
        "data_existing": {"kind": "write", "path": str(next(Path(fields["local_data_dir"]).rglob("*.json")))},
        "scratch_root": {"kind": "write", "path": str(Path(fields["local_data_dir"]).parent / "planted.txt")},
        "outside": {"kind": "write", "path": str(outside)},
        "runner_folder": {"kind": "write", "path": str(Path(fields["local_model_dir"]).parent / "tmp" / "scratch.txt")},
    })
    assert found["data"] in DENIED and found["data_existing"] in DENIED and found["scratch_root"] in DENIED and found["outside"] in DENIED
    assert found["runner_folder"] == "ok"
    assert not outside.exists()


# --- no network ---------------------------------------------------------------------------------------------------------------


def test_no_connection_can_be_made_to_loopback_or_a_public_address(run, monkeypatch, tmp_path, confined_python):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    listener.settimeout(0.2)
    port = listener.getsockname()[1]
    try:
        found = _probe(run, monkeypatch, tmp_path, confined_python, lambda fields: {
            "loopback": {"kind": "tcp", "host": "127.0.0.1", "port": port},
            "public": {"kind": "tcp", "host": "93.184.216.34", "port": 80},
        })
        accepted = False
        try:
            listener.accept()
            accepted = True
        except OSError:
            pass
    finally:
        listener.close()
    assert not accepted, "the runner reached a listener on this computer"
    assert found["loopback"] != "ok" and found["public"] != "ok"
    # Windows drops a connection from an AppContainer to loopback without an answer, so it is denied (an error) or times out.
    assert found["loopback"] in DENIED + ("TimeoutError",), f"the loopback connection failed for another reason: {found['loopback']}"


# --- the process tree ---------------------------------------------------------------------------------------------------------

TREE = (
    "import subprocess, sys, time\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
    "open(sys.argv[1], 'w').write(str(child.pid))\n"
    "time.sleep(600)\n"
)


def test_stop_ends_the_runner_and_the_child_it_started(tmp_path, confined_python):
    work = tmp_path / "work"
    (work / "data").mkdir(parents=True)
    (work / "runner").mkdir()
    boundary = sandbox.prepare_run("tree-run", work / "data", work / "runner")
    pid_file = work / "runner" / "child.pid"
    script = work / "runner" / "tree.py"
    script.write_text(TREE)
    process = None
    try:
        process = sandbox.start(
            sandbox.SandboxPolicy(), [str(confined_python), "-I", str(script), str(pid_file)], {}, work / "runner", run=boundary
        )
        assert process.wait_applied().applied
        deadline = time.monotonic() + 30
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        child_pid = int(pid_file.read_text())
        assert _pid_alive(process.pid) and _pid_alive(child_pid)
        assert process.stop() is True
        assert process.group_clean is True
        assert not _pid_alive(process.pid)
        assert not _pid_alive(child_pid)
        assert process.stop() is True  # twice is fine
    finally:
        if process is not None:
            process.stop()
        boundary.close()


def test_a_runner_cannot_start_more_processes_than_the_job_allows(tmp_path, confined_python):
    work = tmp_path / "work"
    (work / "data").mkdir(parents=True)
    (work / "runner").mkdir()
    boundary = sandbox.prepare_run("limit-run", work / "data", work / "runner")
    script = work / "runner" / "many.py"
    script.write_text(
        "import subprocess, sys, time\n"
        "kids = []\n"
        "failed = 0\n"
        "for _ in range(80):\n"
        "    try:\n"
        "        kids.append(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']))\n"
        "    except OSError:\n"
        "        failed += 1\n"
        "open(sys.argv[1], 'w').write(str(failed))\n"
    )
    result = work / "runner" / "failed.txt"
    process = None
    try:
        process = sandbox.start(
            sandbox.SandboxPolicy(), [str(confined_python), "-I", str(script), str(result)], {}, work / "runner", run=boundary
        )
        process.wait(120)
        assert int(result.read_text()) >= 10  # 64 processes in the job, the runner itself among them
    finally:
        if process is not None:
            process.stop()
        boundary.close()


# --- fail closed --------------------------------------------------------------------------------------------------------------


def _marker_runner(marker: Path, confined_python: Path) -> ExternalRunner:
    return ExternalRunner([str(confined_python), "-I", "-c", f"open({str(marker)!r}, 'w').write('ran')"])


@pytest.mark.parametrize("connector, message", [(False, CLOUD_MESSAGE), (True, CONNECTOR_MESSAGE)])
def test_a_container_that_cannot_be_made_never_runs_the_runner(run, monkeypatch, tmp_path, confined_python, connector, message):
    _install(monkeypatch, tmp_path, confined_python)
    marker = tmp_path / "ran.txt"
    monkeypatch.setitem(training_handler.resolve_family.__globals__["RUNNERS"], "stub", _marker_runner(marker, confined_python))
    if connector:
        monkeypatch.setenv("FOUNDRY_RUN_DIR", str(tmp_path / "runs"))

    def refuse(name):
        raise windows.WindowsSandboxError("creating the container profile failed (0x80070005)")

    monkeypatch.setattr(windows, "create_profile", refuse)
    request, _, _ = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == message
    assert not marker.exists()


def test_a_launch_the_system_refuses_never_runs_the_runner_and_leaves_no_profile(run, monkeypatch, tmp_path, confined_python):
    _install(monkeypatch, tmp_path, confined_python)
    marker = tmp_path / "ran.txt"
    monkeypatch.setitem(training_handler.resolve_family.__globals__["RUNNERS"], "stub", _marker_runner(marker, confined_python))
    real = windows.api()

    class Refusing:
        def __getattr__(self, name):
            return (lambda *args: 0) if name == "CreateProcessW" else getattr(real, name)

    monkeypatch.setattr(windows, "_api", Refusing())
    request, _, _ = run

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == CLOUD_MESSAGE
    assert not marker.exists()
    monkeypatch.setattr(windows, "_api", real)
    assert [moniker for _, moniker in windows._mappings() if moniker.startswith(windows.PROFILE_PREFIX)] == []


def test_an_unready_boundary_is_not_started_without_a_prepared_container(tmp_path):
    with pytest.raises(sandbox.SandboxUnavailableError):
        sandbox.start(sandbox.SandboxPolicy(), [sys.executable, "-c", "pass"], {}, tmp_path)


# --- leftovers and the output check -------------------------------------------------------------------------------------------


def test_the_containers_of_a_crashed_run_are_removed_when_the_worker_starts():
    boundary = windows.RunBoundary("crashed-run")  # never closed: a worker died here
    name = windows.profile_name("crashed-run")
    assert windows._find_mapping(name) is not None
    assert sandbox.remove_leftovers() >= 1
    assert windows._find_mapping(name) is None
    boundary.sid = None  # nothing left to close


def test_a_junction_in_the_output_folder_is_refused(tmp_path):
    work = tmp_path / "runner"
    (work / "model-out").mkdir(parents=True)
    (work / "result.json").write_text("{}")
    (work / "events.jsonl").write_text("")
    target = tmp_path / "elsewhere"
    target.mkdir()
    subprocess.run(["cmd", "/c", "mklink", "/J", str(work / "model-out" / "link"), str(target)], capture_output=True, check=True)

    with pytest.raises(NonRetryable):
        training_handler._check_runner_output(work, "run-1")

    os.rmdir(work / "model-out" / "link")
    training_handler._check_runner_output(work, "run-1")  # without the junction it passes


# --- the shared window station (option A of #310): narrow access, and nothing left behind -----------------------------------------


def test_the_window_station_masks_leave_out_what_a_runner_does_not_need():
    # winuser.h: WINSTA_ACCESSCLIPBOARD 0x4, CREATEDESKTOP 0x8, WRITEATTRIBUTES 0x10, ACCESSGLOBALATOMS 0x20, EXITWINDOWS 0x40, READSCREEN 0x200
    assert windows.WINSTA_MASK & (0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x200) == 0
    # DESKTOP_HOOKCONTROL 0x8, JOURNALRECORD 0x10, JOURNALPLAYBACK 0x20, WRITEOBJECTS 0x80, SWITCHDESKTOP 0x100
    assert windows.DESKTOP_MASK & (0x8 | 0x10 | 0x20 | 0x80 | 0x100) == 0


def test_closing_a_boundary_removes_its_window_station_and_desktop_access():
    boundary = windows.RunBoundary("acl-run")
    sid_text = str(boundary.sid)
    try:
        assert sid_text in _desktop_acl_text()  # the grant is there while the run lives
    finally:
        assert boundary.close() is True
    assert sid_text not in _desktop_acl_text()
    assert windows._find_mapping(windows.profile_name("acl-run")) is None
    assert boundary.close() is True  # twice is fine


def test_a_grant_that_fails_half_way_is_revoked_and_the_profile_removed(monkeypatch):
    real = windows.set_desktop_access

    def grant_then_fail(sid, allow):
        real(sid, allow)
        if allow:
            raise windows.WindowsSandboxError("simulated failure after the grant")

    monkeypatch.setattr(windows, "set_desktop_access", grant_then_fail)
    before = _desktop_acl_text()
    with pytest.raises(windows.WindowsSandboxError):
        windows.RunBoundary("half-run")
    monkeypatch.undo()
    assert _desktop_acl_text() == before
    assert windows._find_mapping(windows.profile_name("half-run")) is None


def test_the_leftovers_sweep_also_removes_the_window_station_access_of_a_crashed_run():
    boundary = windows.RunBoundary("crashed-acl-run")  # never closed: a worker died here
    sid_text = str(boundary.sid)
    assert sid_text in _desktop_acl_text()
    assert sandbox.remove_leftovers() >= 1
    assert sid_text not in _desktop_acl_text()
    boundary.sid = None


def test_a_runner_that_fills_its_folder_past_the_limit_is_ended(tmp_path, confined_python, monkeypatch):
    monkeypatch.setattr(windows, "DISK_LIMIT_BYTES", 1024 * 1024)
    monkeypatch.setattr(windows, "DISK_POLL_SECONDS", 0.2)
    monkeypatch.setattr(windows, "MIN_FREE_BYTES", 0)
    work = tmp_path / "work"
    (work / "data").mkdir(parents=True)
    (work / "runner").mkdir()
    boundary = sandbox.prepare_run("disk-run", work / "data", work / "runner")
    script = work / "runner" / "fill.py"
    script.write_text(
        "import time\n"
        "with open('big.bin', 'wb') as f:\n"
        "    for _ in range(64):\n"
        "        f.write(b'x' * 65536); f.flush()\n"
        "time.sleep(60)\n"
    )
    process = None
    try:
        process = sandbox.start(sandbox.SandboxPolicy(), [str(confined_python), "-I", str(script)], {}, work / "runner", run=boundary)
        assert process.wait(30) != 0  # ended by the cap long before its 60 s sleep
        assert process.disk_limit_exceeded is True
    finally:
        if process is not None:
            process.stop()
        boundary.close()
