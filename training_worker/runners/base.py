"""How the worker starts a training runner, and what environment the runner gets.

A runner is a child process started as ``<argv> <request.json> <result.json> <events.jsonl>`` (runner
protocol v1, ``cvf_core.domain.runner_protocol``). Two kinds exist:

* ``ModuleRunner``: code that ships in this worker's own image or bundle (``train_yolo.py``). It starts
  exactly as it always has, with the worker's environment, and keeps its own storage-free request.
* ``ExternalRunner``: third-party code. It starts with an allow-listed environment, so it holds no Azure,
  storage, pairing or Foundry credential, and it sees local paths only. Everything it writes is untrusted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

from cvf_core.worker.children import child_command

# The only variables an external runner inherits: where programs and temporary files are, the GPU libraries,
# and the folder the worker keeps downloaded weights in. Nothing else, so no credential and no setting.
EXTERNAL_ENV_NAMES = frozenset({
    "PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "LD_LIBRARY_PATH", "FOUNDRY_MODEL_DIR",
})
EXTERNAL_ENV_PREFIXES = ("CUDA_", "NVIDIA_")


class Runner(Protocol):
    """One way of running a training family's framework."""

    external: bool

    def command(self, request_file: Path, result_file: Path, events_file: Path) -> list[str]:
        """The argument vector that starts the runner on these three files."""
        ...

    def environment(self, base_env: Mapping[str, str]) -> dict[str, str]:
        """The environment the runner starts with, from the worker's own ``base_env``."""
        ...


class ModuleRunner:
    """A runner that is part of this worker: a module with a ``main()`` and, in a source checkout, its script file."""

    external = False

    def __init__(self, module: str, script: Path | str) -> None:
        self.module = module
        self.script = script

    def command(self, request_file: Path, result_file: Path, events_file: Path) -> list[str]:
        return child_command(self.module, self.script, str(request_file), str(result_file), str(events_file))

    def environment(self, base_env: Mapping[str, str]) -> dict[str, str]:
        return dict(base_env)


class ExternalRunner:
    """A runner that is someone else's program. ``argv`` is fixed in code, never taken from a setting or a request.

    The allow-listed environment hides variables only. The boundary is the OS sandbox the handler starts it in
    (``training_worker.sandbox``: Landlock, seccomp and limits on Linux): it reads the run's data and its libraries,
    writes only its own run folder, and has no IP networking. The handler refuses to start it where no sandbox
    can be applied. ``read_paths`` names the folders its own code and libraries live in. It runs for at most the
    family's ``max_run_minutes`` or the worker's default maximum.
    """

    external = True

    def __init__(self, argv: list[str], read_paths: Sequence[str | Path] = ()) -> None:
        if not argv or any(not isinstance(part, str) or not part for part in argv):
            raise ValueError("an external runner needs a command")
        self.argv = list(argv)
        # The folders the runner's own code and libraries live in: the sandbox lets it read and execute them, nothing else.
        self.read_paths = tuple(str(path) for path in read_paths)

    def command(self, request_file: Path, result_file: Path, events_file: Path) -> list[str]:
        return [*self.argv, str(request_file), str(result_file), str(events_file)]

    def environment(self, base_env: Mapping[str, str]) -> dict[str, str]:
        return {
            name: value for name, value in base_env.items()
            if name.upper() in EXTERNAL_ENV_NAMES or name.upper().startswith(EXTERNAL_ENV_PREFIXES)
        }
