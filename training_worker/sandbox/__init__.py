"""An OS sandbox for external training runners (#298).

``available()`` says whether this machine can confine a runner; ``start()`` starts one inside the sandbox and returns a
:class:`SandboxedProcess`. There is no unsandboxed fallback in this package: a caller that gets ``available()`` false must
not start the runner, and a process whose launcher did not report ``applied`` must be stopped (the handler does both).

On Linux the runner is started through ``launch.py``, which applies resource limits, ``no_new_privs``, Landlock and a seccomp
filter (``linux.py``) and then executes the runner. On Windows the runner is created in a per-run AppContainer and a nested job
object (``windows.py``); ``prepare_run()`` sets that boundary up before the run's folders are filled.
"""

from __future__ import annotations

import ctypes
import glob
import json
import os
import select
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "SandboxPolicy", "SandboxReport", "SandboxStatus", "SandboxUnavailableError", "SandboxedProcess", "available", "prepare_run",
    "remove_leftovers", "runner_policy", "start",
]

LAUNCHER_SCRIPT = Path(__file__).with_name("launch.py")
APPLIED_SECONDS = 10.0  # how long the launcher may take to report; the handler uses the same value
GROUP_GONE_SECONDS = 5.0
MAX_POLICY_BYTES = 60_000  # one pipe buffer: the launcher reads it after the worker has closed its end

SYSTEM_READ_EXEC = ("/usr", "/lib", "/lib64", "/bin", "/sbin")
SYSTEM_READ = (
    "/proc", "/sys", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/localtime", "/etc/passwd", "/etc/group",
    "/etc/nsswitch.conf",
)
RUNNER_WRITABLE = ("model-out", "tmp", "home", "result.json", "events.jsonl")
SYSTEM_READ_WRITE = ("/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom")


class SandboxUnavailableError(RuntimeError):
    """This machine cannot sandbox a runner."""


@dataclass(frozen=True)
class SandboxPolicy:
    """What a runner may touch. Anything not listed is denied. Folders are granted with everything beneath them."""

    read_exec: tuple[str, ...] = ()
    read: tuple[str, ...] = ()
    read_write: tuple[str, ...] = ()
    devices: tuple[str, ...] = ()  # read, write and device ioctls (the GPU)


@dataclass(frozen=True)
class SandboxStatus:
    available: bool
    platform: str
    mode: str  # "landlock+seccomp" or "none"
    abi: int | None = None
    reason: str | None = None

    def line(self) -> str:
        if self.available:
            return f"sandbox available platform={self.platform} mode={self.mode}" + ("" if self.abi is None else f" abi={self.abi}")
        return f"sandbox unavailable platform={self.platform} reason={self.reason}"


@dataclass(frozen=True)
class SandboxReport:
    """What the launcher said: ``applied`` with its Landlock ABI and network layers, or ``refused`` with a reason."""

    applied: bool
    abi: int | None = None
    net: str | None = None
    reason: str | None = None
    mode: str | None = None  # Windows: "appcontainer"


def available(connector: bool = False) -> SandboxStatus:
    """Whether a runner can be confined on this machine. Applies nothing to this process.

    On a user's own Linux computer (``connector``) it is never available yet: the sandbox does not stop a runner from connecting to
    the pathname unix sockets of the user's session (the Docker socket, D-Bus, ssh-agent, a local resolver), so there an
    external runner is refused (fail closed) until that right is handled and tried on a kernel that has it. The cloud image
    has no such sockets and keeps the Landlock ABI 3 minimum.
    """
    if _unsafe:
        return SandboxStatus(False, sys.platform, "none", reason=_unsafe)
    if sys.platform == "win32":
        from training_worker.sandbox import windows

        reason = windows.unavailable_reason()
        if reason:
            return SandboxStatus(False, "windows", "none", reason=reason)
        return SandboxStatus(True, "windows", windows.MODE)
    if not sys.platform.startswith("linux"):
        return SandboxStatus(False, sys.platform, "none", reason="there is no launcher for this platform yet")
    from training_worker.sandbox import linux

    reason = linux.unavailable_reason()
    if reason:
        return SandboxStatus(False, "linux", "none", reason=reason)
    abi = linux.landlock_abi()
    if connector:
        return SandboxStatus(
            False, "linux", "none", abi=abi, reason="unix sockets of a user's session are not confined yet, so a computer is refused"
        )
    return SandboxStatus(True, "linux", "landlock+seccomp", abi=abi)


SHM_DIR = "/dev/shm"
_unsafe: str | None = None  # set when a run left something this worker could not clean up; see mark_unsafe()


def mark_unsafe(reason: str) -> None:
    """From now on this worker runs no external runner (``available()`` is false) until it is restarted. Never reset in code."""
    global _unsafe
    _unsafe = reason


def shm_snapshot() -> set[str] | None:
    """The names in /dev/shm before a run, or None where there is no such folder."""
    try:
        return set(os.listdir(SHM_DIR))
    except OSError:
        return None


def _remove(path: str) -> None:
    """Remove ``path`` without following links. A folder the runner made unreadable (mode 0 or 0300) gets its owner rights back first."""
    mode = os.lstat(path).st_mode
    if stat.S_ISDIR(mode):
        os.chmod(path, mode | 0o700)
        for name in os.listdir(path):
            _remove(os.path.join(path, name))
        os.rmdir(path)
    else:
        os.unlink(path)


def shm_cleanup(before: set[str] | None) -> bool:
    """Remove every name in /dev/shm that was not there before the run (whatever the runner left or linked there).

    Call it after the runner's group is dead. Returns False when something could not be removed: the run must then fail and
    the worker must stop running external runners (``mark_unsafe``), because a leftover must never reach another run. A
    ``before`` of None means the run had no shared memory and nothing is checked.
    """
    if before is None:
        return True
    try:
        names = os.listdir(SHM_DIR)
    except OSError:
        return False
    clean = True
    for name in names:
        if name in before:
            continue
        path = os.path.join(SHM_DIR, name)
        try:
            _remove(path)
        except OSError:
            clean = False
        if os.path.lexists(path):
            clean = False
    return clean


def remove_leftovers() -> int:
    """At worker start: remove what a crashed run left behind (Windows: container profiles and window-station entries). Never raises."""
    if sys.platform != "win32":
        return 0
    try:
        from training_worker.sandbox import windows

        return windows.remove_leftovers()
    except Exception as exc:  # noqa: BLE001 - a start-up chore must not stop the worker
        print(f"[training worker] could not remove leftover runner containers: {type(exc).__name__}", flush=True)
        return 0


def prepare_run(run_id: str, data_dir: Path, runner_dir: Path):
    """Set up the boundary of one run before anything is staged: Windows creates the run's AppContainer and gives it ``data_dir``
    (read) and ``runner_dir`` (modify) through inheritable entries, so every file made there later has them. Both folders must exist
    (what is already in them gets the entries too). Elsewhere there is nothing to prepare and the answer is None. The caller passes the result to ``start()`` and calls
    ``close()`` on it when the run ends. Raises :class:`SandboxUnavailableError` when the boundary cannot be made.
    """
    if sys.platform != "win32":
        return None
    from training_worker.sandbox import windows

    boundary = None
    try:
        boundary = windows.RunBoundary(run_id)
        boundary.grant_read(data_dir)
        boundary.grant_modify(runner_dir)
    except (windows.WindowsSandboxError, OSError, ValueError, TypeError, ctypes.ArgumentError) as exc:
        if boundary is not None:
            boundary.close()
        raise SandboxUnavailableError(f"could not set up the run's container: {exc}") from exc
    return boundary


def runner_policy(
    data_dir: Path,
    runner_dir: Path,
    base_weights: str | None = None,
    read_paths: Sequence[str | Path] = (),
    shared_memory: bool = False,
    devices: bool = True,
) -> SandboxPolicy:
    """The Linux allow-list of decision 7 for one run: its data (read), its output folders (read, write), system libraries.

    The runner folder itself is not granted: the worker creates ``model-out``, ``tmp``, ``home``, ``result.json`` and
    ``events.jsonl`` first, and the runner may write inside the three folders and write to the two files, but cannot create,
    replace, rename or link anything beside them (so ``model-out`` cannot be swapped for a link the worker would follow).
    """
    # ``pyvenv.cfg``: a Python started from a virtual environment (the image's /opt/venv) reads it first and aborts when it cannot.
    read = [*SYSTEM_READ, str(Path(sys.prefix) / "pyvenv.cfg"), str(runner_dir / "request.json"), str(data_dir)]
    if base_weights:
        read.append(str(base_weights))
    return SandboxPolicy(
        read_exec=(*SYSTEM_READ_EXEC, sys.base_prefix, *(str(path) for path in read_paths)),
        read=tuple(read),
        read_write=tuple(str(runner_dir / name) for name in RUNNER_WRITABLE) + SYSTEM_READ_WRITE + ((SHM_DIR,) if shared_memory else ()),
        devices=tuple(sorted(glob.glob("/dev/nvidia*"))) if devices else (),
    )


class SandboxedProcess:
    """A runner started through the launcher. Has the parts of ``subprocess.Popen`` the handler uses, plus ``stop()``.

    The launcher is the leader of a process group of its own and the runner (which cannot ``setsid`` or ``setpgid``: seccomp
    refuses both) and everything it starts stay in it, so killing the group ends the tree.
    """

    def __init__(self, process: subprocess.Popen, status_fd: int) -> None:
        self._process = process
        self._status_fd = status_fd
        self.group_clean: bool | None = None  # set by stop(): whether no process of the group was left alive

    @property
    def pid(self) -> int:
        return self._process.pid

    @property
    def returncode(self) -> int | None:
        return self._process.returncode

    def poll(self) -> int | None:
        return self._process.poll()

    def wait(self, timeout: float | None = None) -> int:
        return self._process.wait(timeout)

    def wait_applied(self, timeout: float = APPLIED_SECONDS, should_stop: Callable[[], bool] | None = None) -> SandboxReport:
        """Read the launcher's one status line. Anything but a clear ``applied`` is a refusal (silence, a crash, garbage).

        ``should_stop`` is asked between short waits; when it says yes the wait ends with a refusal reason of "stopped".
        """
        if self._status_fd < 0:
            return SandboxReport(False, reason="the status was already read")
        deadline = time.monotonic() + timeout
        data = b""
        try:
            while b"\n" not in data:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return SandboxReport(False, reason="the launcher did not answer in time")
                if should_stop is not None and should_stop():
                    return SandboxReport(False, reason="stopped")
                ready, _, _ = select.select([self._status_fd], [], [], min(remaining, 0.25))
                if not ready:
                    continue
                chunk = os.read(self._status_fd, 4096)
                if not chunk:
                    break
                data += chunk
                if len(data) > 4096:
                    return SandboxReport(False, reason="the launcher's answer was too long")
        finally:
            os.close(self._status_fd)
            self._status_fd = -1
        try:
            message = json.loads(data.split(b"\n", 1)[0])
            if message.get("sandbox") == "applied":
                return SandboxReport(True, abi=int(message["abi"]), net=str(message["net"]))
            return SandboxReport(False, reason=str(message.get("reason") or "refused"))
        except (ValueError, KeyError, TypeError, AttributeError):
            return SandboxReport(False, reason="the launcher exited without reporting")

    def stop(self) -> bool:
        """Kill the runner and everything it started, reap the leader and check the group is empty. Safe to call twice.

        Always ends the whole group, also when the leader has already exited (a background child may outlive it). Returns
        whether no live process of the group remains; the answer is also kept in ``group_clean``.
        """
        pgid = self.pid

        def signal_all() -> list[int]:
            """Kill the group and everything below the leader (while it lives) seen right now; the processes still alive."""
            table = _proc_table()
            members = _group_members(table, pgid)
            victims = set(members)
            if self.poll() is None:
                victims |= set(_descendants(table, pgid))
            victims.discard(os.getpid())
            if self.poll() is None or members:  # after the leader is reaped, only a group that still has a member is signalled
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            for pid in victims:
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            return members

        signal_all()
        try:
            self._process.wait(15)
        except subprocess.TimeoutExpired:
            pass
        deadline = time.monotonic() + GROUP_GONE_SECONDS
        while True:
            alive = signal_all()  # again on every pass: a process forked in the race window is signalled too
            if not alive:
                self.group_clean = self.poll() is not None
                break
            if time.monotonic() >= deadline:
                print(f"[sandbox] could not end processes {sorted(alive)[:10]} of group {pgid}", flush=True)
                self.group_clean = False
                break
            time.sleep(0.05)
        if self._status_fd >= 0:
            os.close(self._status_fd)
            self._status_fd = -1
        return bool(self.group_clean)


def _proc_table() -> dict[int, tuple[int, int, str]]:
    """{pid: (parent, process group, state)} for every process in /proc."""
    table: dict[int, tuple[int, int, str]] = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return table
    for name in names:
        if not name.isdigit():
            continue
        try:
            stat = Path(f"/proc/{name}/stat").read_text(encoding="utf-8")
            fields = stat[stat.rindex(")") + 2:].split()
            table[int(name)] = (int(fields[1]), int(fields[2]), fields[0])
        except (OSError, ValueError, IndexError):
            continue
    return table


def _group_members(table: dict[int, tuple[int, int, str]], pgid: int) -> list[int]:
    """The live (not zombie) processes of process group ``pgid``."""
    return [pid for pid, (_, group, state) in table.items() if group == pgid and state not in ("Z", "X")]


def _descendants(table: dict[int, tuple[int, int, str]], root: int) -> list[int]:
    """Every descendant of ``root`` (found through the parent links, so also one that left the group)."""
    children: dict[int, list[int]] = {}
    for pid, (parent, _, _) in table.items():
        children.setdefault(parent, []).append(pid)
    found, queue = [], [root]
    while queue:
        for child in children.get(queue.pop(), ()):
            found.append(child)
            queue.append(child)
    return found


def launcher_command(policy_fd: int, status_fd: int) -> list[str]:
    from cvf_core.worker.children import child_command

    return child_command("training_worker.sandbox.launch", LAUNCHER_SCRIPT, "--policy-fd", str(policy_fd), "--status-fd", str(status_fd))


def start(
    policy: SandboxPolicy,
    argv: Sequence[str],
    env: Mapping[str, str],
    cwd: str | Path,
    launcher_env: Mapping[str, str] | None = None,
    output=None,
    run=None,
):
    """Start ``argv`` inside the sandbox. The caller must still check ``wait_applied()`` and ``stop()`` on anything but applied.

    The runner's standard input is ``/dev/null`` and its standard output and error go to ``output`` (a file the caller owns and
    keeps) or to ``/dev/null``: it never inherits the worker's own descriptors. ``env`` is the runner's environment; ``launcher_env`` is what the launcher itself starts with (it is our own code and is
    replaced by the runner at the ``execve``). Raises :class:`SandboxUnavailableError` where there is no launcher.

    On Windows ``run`` is what ``prepare_run()`` returned (required); the policy's paths are not applied one by one there, the run
    folders were granted by ``prepare_run()`` and the layers and weights by the connector's capability.
    """
    if sys.platform == "win32":
        from training_worker.sandbox import windows

        if run is None:
            raise SandboxUnavailableError("the run's container was not prepared")
        try:
            return windows.start(run, argv, env, cwd, output)
        except (windows.WindowsSandboxError, OSError, ValueError, TypeError, ctypes.ArgumentError) as exc:
            raise SandboxUnavailableError(f"could not start the runner in its container: {exc}") from exc
    if not sys.platform.startswith("linux"):
        raise SandboxUnavailableError("there is no launcher for this platform yet")
    message = json.dumps({
        "policy": {"read_exec": policy.read_exec, "read": policy.read, "read_write": policy.read_write, "devices": policy.devices},
        "argv": list(argv),
        "env": dict(env),
    }).encode("utf-8")
    if len(message) > MAX_POLICY_BYTES:
        raise SandboxUnavailableError("the sandbox policy is too large")
    policy_read, policy_write = os.pipe()
    status_read, status_write = os.pipe()
    try:
        os.write(policy_write, message)
        os.close(policy_write)
        process = subprocess.Popen(
            launcher_command(policy_read, status_write),
            env=dict(os.environ if launcher_env is None else launcher_env),
            cwd=str(cwd),
            pass_fds=(policy_read, status_write),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL if output is None else output,
            stderr=subprocess.DEVNULL if output is None else subprocess.STDOUT,
            start_new_session=True,
        )
    except BaseException:
        os.close(status_read)
        try:
            os.close(policy_write)
        except OSError:
            pass  # already closed after the write
        raise
    finally:
        os.close(policy_read)
        os.close(status_write)
    return SandboxedProcess(process, status_read)
