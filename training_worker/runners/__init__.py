"""The runner registry: which program trains which family.

The runner id comes from the worker's own training contract (``Family.runner``), never from the request,
and the command behind an id is written here in code, never read from a setting. A family whose runner is
not registered fails before anything is downloaded.
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

from cvf_core.domain.training_contract import TrainingContract
from cvf_core.worker.envconfig import env_str
from training_worker import training_service as legacy
from training_worker.runners.base import EXTERNAL_ENV_PREFIXES, ExternalRunner, ModuleRunner, Runner

EXPORT_RUNNER_ID = "export"
PREDICT_RUNNER_ID = "predict"

__all__ = ["EXPORT_RUNNER_ID", "EXTERNAL_RUNNER_IDS", "ExternalRunner", "FamilyPlan", "ModuleRunner", "PREDICT_RUNNER_ID", "RUNNERS", "Runner", "UnsupportedFamilyError", "resolve_family", "runner_for"]

def _within(path: Path, folder: Path) -> bool:
    return path == folder or folder in path.parents


def _package_dir(name: str) -> Path | None:
    try:
        spec = find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    places = list(spec.submodule_search_locations or []) or ([spec.origin] if spec.origin else [])
    return Path(places[0]).resolve() if places else None


def external_runner_home(
    runner_id: str, *, prefix: str | None = None, connector: bool | None = None, locate=_package_dir, with_site: bool = True
) -> Path | None:
    """The folder of an external runner's own files (``cvf_runners/<id>``), or None when it must not be registered.

    The runner ships inside the image or the bundle's role layer, in its own ``site`` folder beside its script. It is registered only
    when that folder is where the build put it: the package ``cvf_runners`` is in a ``site-packages`` folder that belongs to this
    installation (under ``sys.prefix``, or on a connector the folder that also holds the worker's own libraries), and the script
    and the ``site`` folder exist (``with_site=False`` for a runner that uses the worker's own environment and has no ``site`` folder).
    A ``cvf_runners`` found anywhere else (a ``PYTHONPATH`` entry, a working folder) is never used.
    """
    prefix = sys.prefix if prefix is None else prefix
    connector = bool(env_str("OCCIPLAB_RUN_DIR")) if connector is None else connector
    package = locate("cvf_runners")
    if package is None:
        return None
    home = package / runner_id
    site_packages = package.parent
    if site_packages.name != "site-packages" or not (home / f"run_{runner_id}.py").is_file():
        return None
    if with_site and not (home / "site").is_dir():
        return None
    if not _within(site_packages, Path(prefix).resolve()):
        library = locate("pydantic")  # a package of the worker's own lock: the same folder means the same installation
        if not (connector and library is not None and library.parent == site_packages):
            return None
    return home


def _forbidden_read_paths() -> list[Path]:
    """What no folder a sandbox opens for reading may be, or contain: the run's temporary files, a home folder, this worker's own code."""
    forbidden = [Path(tempfile.gettempdir()).resolve(), Path("/scratch")]
    try:
        forbidden.append(Path.home().resolve())
    except (RuntimeError, OSError):
        pass  # a service account with no profile has no home folder, so there is none to keep out of the read paths
    for variable in ("OCCIPLAB_RUN_DIR", "OCCIPLAB_MODEL_DIR"):
        if env_str(variable):
            forbidden.append(Path(env_str(variable)).resolve())
    for name in ("training_worker", "cvf_core"):
        package = _package_dir(name)
        if package is not None:
            forbidden.append(package)
    return forbidden


def _reads_allowed(read_paths: list[Path]) -> bool:
    forbidden = _forbidden_read_paths()
    return not any(_within(blocked, read) for read in read_paths for blocked in forbidden)


def _interpreter_folders(prefix: str | None) -> list[Path]:
    prefix_path, base = Path(sys.prefix if prefix is None else prefix).resolve(), Path(sys.base_prefix).resolve()
    return [prefix_path, *([base] if base != prefix_path else [])]


# The external training runners this worker may register: the ids are fixed here in code, never taken from a contract or a request.
EXTERNAL_RUNNER_IDS = frozenset({"rfdetr", "timm"})


def _external_runner(runner_id: str, **kwargs) -> ExternalRunner | None:
    """The runner of ``cvf_runners/<runner_id>``, or None when its folder is not where the build put it (see ``external_runner_home``)."""
    if runner_id not in EXTERNAL_RUNNER_IDS or not runner_id.isidentifier():
        raise ValueError(f"'{runner_id}' is not an external runner this worker knows")
    home = external_runner_home(runner_id, **kwargs)
    if home is None:
        return None
    read_paths = [*_interpreter_folders(kwargs.get("prefix")), home.parent.parent]
    # No folder the sandbox opens for reading may be, or contain, this worker's own code, the run's temporary files or a home folder.
    if not _reads_allowed(read_paths):
        return None
    return ExternalRunner([sys.executable, "-I", str(home / f"run_{runner_id}.py")], read_paths=[str(path) for path in read_paths], shared_memory=True)


def _rfdetr_runner(**kwargs) -> ExternalRunner | None:
    return _external_runner("rfdetr", **kwargs)


def _export_runner(**kwargs) -> ExternalRunner | None:
    """The model export runner (``cvf_runners/export/run_export.py``): self-contained, so it reads only the interpreter's folders
    and the ``site-packages`` folder it was installed in.

    It has no ``site`` folder of its own and imports neither ``training_worker`` nor ``cvf_core``. Beside the run's data folder
    (granted by the sandbox policy) its read paths are ``sys.prefix``, ``sys.base_prefix`` and, when the runner's ``site-packages``
    is not under them (a connector: the role layer is not the interpreter's layer), that folder, where its libraries are.
    (On Windows the sandbox grants the layers through the connector, not through ``read_paths``; there the list only decides that the runner registers.)
    """
    home = external_runner_home("export", with_site=False, **kwargs)
    if home is None:
        return None
    read_paths = _interpreter_folders(kwargs.get("prefix"))
    site_packages = home.parent.parent.resolve()
    if not any(_within(site_packages, folder) for folder in read_paths):
        read_paths.append(site_packages)
    if not _reads_allowed(read_paths):
        return None
    # It has no use for the folder of downloaded weights, so that variable is not passed either.
    return ExternalRunner(
        [sys.executable, "-I", str(home / "run_export.py")], read_paths=[str(path) for path in read_paths], drop_env=("OCCIPLAB_MODEL_DIR",),
        devices=False, drop_env_prefixes=EXTERNAL_ENV_PREFIXES,
    )


def _predict_runner(**kwargs) -> ExternalRunner | None:
    """The predict runner (``cvf_runners/predict/run_predict.py``), used by the model evaluation: self-contained, like the export runner.

    No ``site`` folder, no import of ``training_worker`` or ``cvf_core``; it reads only the interpreter's folders and, when the
    runner's ``site-packages`` is not under them (a connector), that folder. Unlike the export runner it uses the GPU when there is one,
    through the same device allow-list as the other runners (no further read path). ``OCCIPLAB_MODEL_DIR`` is not passed: it has no use for it.
    """
    home = external_runner_home("predict", with_site=False, **kwargs)
    if home is None:
        return None
    read_paths = _interpreter_folders(kwargs.get("prefix"))
    site_packages = home.parent.parent.resolve()
    if not any(_within(site_packages, folder) for folder in read_paths):
        read_paths.append(site_packages)
    if not _reads_allowed(read_paths):
        return None
    return ExternalRunner(
        [sys.executable, "-I", str(home / "run_predict.py")], read_paths=[str(path) for path in read_paths], drop_env=("OCCIPLAB_MODEL_DIR",),
    )


# The registry: one entry per runner id the contract may name. A new external runner is one entry here.
RUNNERS: dict[str, Runner] = {
    "ultralytics": ModuleRunner("training_worker.train_yolo", legacy.WORKER_SCRIPT),
}
for _runner_id in sorted(EXTERNAL_RUNNER_IDS):
    try:
        _external = _external_runner(_runner_id)
    except (RuntimeError, OSError):  # a failed check leaves that runner unregistered; it must never stop the worker, or Ultralytics runs would go with it
        _external = None
    if _external is not None:
        RUNNERS[_runner_id] = _external
# The export runner is not a family's training runner: no contract family names it, and only the export handler asks for it.
try:
    _export = _export_runner()
except (RuntimeError, OSError):  # unregistered means exports fail closed; it must never stop the worker
    _export = None
if _export is not None:
    RUNNERS[EXPORT_RUNNER_ID] = _export
# The predict runner is no family's training runner either: only the evaluation handler asks for it.
try:
    _predict = _predict_runner()
except (RuntimeError, OSError):  # unregistered means evaluations fail closed; it must never stop the worker
    _predict = None
if _predict is not None:
    RUNNERS[PREDICT_RUNNER_ID] = _predict


class UnsupportedFamilyError(ValueError):
    """The contract does not list the family, or this worker has no runner for it."""


@dataclass(frozen=True)
class FamilyPlan:
    """What a family needs, from the worker's own contract: its task, dataset layout, weights source and runner."""

    family: str
    task: str
    layout: str
    weights: str
    runner: Runner
    max_run_seconds: int | None = None  # the family's own limit from the contract; None means the worker's default


def resolve_family(contract: TrainingContract, family_id: str) -> FamilyPlan:
    """The plan for ``family_id``; raises :class:`UnsupportedFamilyError` when the contract or the registry lacks it."""
    family = contract.family(family_id)
    if family is None:
        raise UnsupportedFamilyError(f"unknown training family '{family_id}'")
    runner = RUNNERS.get(family.runner)
    if runner is None:
        raise UnsupportedFamilyError(f"no runner '{family.runner}' for training family '{family_id}'")
    minutes = getattr(family, "max_run_minutes", None)  # optional contract field (core #308); absent in older contracts
    seconds = int(minutes) * 60 if isinstance(minutes, int) and not isinstance(minutes, bool) and minutes > 0 else None
    return FamilyPlan(family.id, family.task, family.layout, family.weights, runner, seconds)


def runner_for(family_id: str, contract: TrainingContract | None = None) -> Runner:
    """The runner of ``family_id`` from the worker's own contract (the shipped one when not given)."""
    if contract is None:
        from cvf_core.domain.training_contract import load_training_contract

        contract = load_training_contract()
    return resolve_family(contract, family_id).runner
