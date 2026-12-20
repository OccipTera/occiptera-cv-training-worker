"""The launcher: applies the sandbox in its own process, reports on a status pipe, then ``execve``s the runner.

Started by ``training_worker.sandbox.start`` with ``--policy-fd`` (a pipe holding one JSON object: the policy, the
runner's argv and its environment) and ``--status-fd`` (a pipe it answers on). It is single-threaded and uses no
``preexec_fn``. The answer is one JSON line: ``{"sandbox": "applied", "abi": n, "net": ...}`` just before the runner
is executed, or ``{"sandbox": "refused", "reason": ...}`` with exit status 97, and the runner is then never executed.

This file loads its Linux half by path (``linux.py`` is standard library only), so it starts the same way from a
source checkout, the image and the compiled bundle, and imports nothing of the worker.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

REFUSED_EXIT = 97
MAX_POLICY_BYTES = 1_000_000


def _load_linux():
    path = Path(__file__).with_name("linux.py")
    if not path.is_file():  # a compiled bundle has no source file: import it as part of the package
        return importlib.import_module("training_worker.sandbox.linux")
    spec = importlib.util.spec_from_file_location("cvf_sandbox_linux", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _report(fd: int, **fields) -> None:
    os.write(fd, (json.dumps(fields) + "\n").encode("utf-8"))


def _refuse(status_fd: int, reason: str):
    try:
        _report(status_fd, sandbox="refused", reason=reason)
    finally:
        os._exit(REFUSED_EXIT)


def _read_all(fd: int) -> bytes:
    chunks, total = [], 0
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)
        total += len(chunk)
        if total > MAX_POLICY_BYTES:
            raise ValueError("the policy is too large")


def _fd_option(argv: list[str], name: str) -> int:
    return int(argv[argv.index(name) + 1])


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        status_fd = _fd_option(argv, "--status-fd")
        policy_fd = _fd_option(argv, "--policy-fd")
    except (ValueError, IndexError):
        os._exit(REFUSED_EXIT)  # nowhere to report to
    try:
        message = json.loads(_read_all(policy_fd))
        policy = message["policy"]
        runner_argv = [str(part) for part in message["argv"]]
        runner_env = {str(key): str(value) for key, value in message["env"].items()}
        if not runner_argv or not isinstance(policy, dict):
            raise ValueError("no command")
    except Exception:  # noqa: BLE001 - any unreadable message is a refusal, never a start
        _refuse(status_fd, "the launcher could not read its instructions")
    try:
        os.close(policy_fd)
        report = _load_linux().apply(policy)
    except Exception as exc:  # noqa: BLE001 - whatever went wrong, the runner does not start
        name = type(exc).__name__
        _refuse(status_fd, str(exc) if name == "SandboxError" else f"unexpected {name}")
    os.set_inheritable(status_fd, False)  # closed by the execve below
    _report(status_fd, sandbox="applied", abi=report["abi"], net=report["net"])
    try:
        os.execvpe(runner_argv[0], runner_argv, runner_env)
    except OSError:
        os._exit(REFUSED_EXIT)


if __name__ == "__main__":
    main()
