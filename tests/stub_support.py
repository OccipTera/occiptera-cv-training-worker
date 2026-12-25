"""Test support for a second training family that runs as an external process (the stub runner).

The family ``test.stub`` exists only here: it copies the shipped detection family's parameters and metrics,
trains on the COCO box layout through the runner ``stub`` and takes its base weights from a catalogue entry
with a pinned digest, served by a fake opener (nothing touches the network).
"""

import hashlib
import io
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import yaml

from cvf_core.domain.catalog import CATALOG_PATH, parse_catalog
from cvf_core.domain.runner_protocol import external_request as core_external_request
from cvf_core.domain.training_contract import TRAINING_CONTRACT_PATH, parse_training_contract
from cvf_core.downloads import ensure_file as core_ensure_file
from training_worker import runners, sandbox
from training_worker.handlers import training as training_handler
from training_worker.runners import ExternalRunner

STUB_FAMILY = "test.stub"
STUB_MODEL = "stub-model"
STUB_PATH = Path(__file__).resolve().parent / "runners" / "stub_runner.py"
WEIGHTS_BYTES = b"stub base weights" * 10


def _add_family(node):
    """Every list of families that names detection names the stub too."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "families" and isinstance(value, list) and "ultralytics.detect" in value:
                value.append(STUB_FAMILY)
            else:
                _add_family(value)
    elif isinstance(node, list):
        for item in node:
            _add_family(item)


def stub_contract():
    data = yaml.safe_load(TRAINING_CONTRACT_PATH.read_text(encoding="utf-8"))
    _add_family(data)
    data["families"].append({
        "id": STUB_FAMILY, "label": "Stub", "help": "A test family.", "task": "detect", "layout": "coco-boxes",
        "runner": "stub", "weights": "catalog", "licence": None, "tier": None,
    })
    return parse_training_contract(yaml.safe_dump(data))


def stub_catalog(contract, sha256: str = hashlib.sha256(WEIGHTS_BYTES).hexdigest()):
    data = yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))
    data["training_models"].append({
        "id": STUB_MODEL, "name": "Stub", "family": STUB_FAMILY,
        "weights": {"file": "stub-weights.bin", "url": "https://weights.example/stub-weights.bin", "sha256": sha256},
    })
    return parse_catalog(yaml.safe_dump(data), contract)


class FakeOpener:
    """Stands in for ``urllib.request.urlopen``: serves ``content`` and counts the downloads."""

    def __init__(self, content: bytes = WEIGHTS_BYTES) -> None:
        self.content = content
        self.calls: list[str] = []

    def __call__(self, url, timeout=None):
        self.calls.append(url)
        return io.BytesIO(self.content)


class _PlainProcess:
    """Where there is no sandbox (Windows), a test runs the stub unconfined through the same interface: tests only."""

    def __init__(self, process: subprocess.Popen) -> None:
        self._process = process
        self.pid = process.pid

    returncode = property(lambda self: self._process.returncode)

    def poll(self):
        return self._process.poll()

    def wait(self, timeout=None):
        return self._process.wait(timeout)

    group_clean = True

    def wait_applied(self, timeout=10.0, should_stop=None):
        return sandbox.SandboxReport(True, abi=0, net="none")

    def stop(self):
        if self._process.poll() is None:
            self._process.kill()
        self._process.wait()
        return True


def _plain_start(policy, argv, env, cwd, launcher_env=None, output=None, run=None):
    return _PlainProcess(subprocess.Popen(list(argv), env=dict(env), cwd=str(cwd), stdout=output, stderr=subprocess.STDOUT if output else None))


def install_unconfined(monkeypatch):
    """Run the stub with no sandbox at all (tests of the worker's own checks of what a runner leaves behind)."""
    status = sandbox.SandboxStatus(True, sys.platform, "test-only passthrough")
    refused = sandbox.SandboxStatus(False, sys.platform, "none", reason="marked unsafe")
    monkeypatch.setattr(sandbox, "available", lambda connector=False: refused if sandbox._unsafe else status)
    monkeypatch.setattr(sandbox, "start", _plain_start)
    monkeypatch.setattr(sandbox, "prepare_run", lambda run_id, data_dir, runner_dir: None)


def install_stub(
    monkeypatch, tmp_path, *, mode: str = "normal", sha256: str | None = None, content: bytes = WEIGHTS_BYTES, shared_memory: bool = False,
    confined_python: Path | None = None,
):
    """Register the stub family and runner in the handler; returns the opener that serves the weights.

    ``confined_python``: on Windows, the interpreter (a copy the test granted to the runner capability) to run the stub with inside the
    real AppContainer; without it a non-Linux test runs the stub unconfined.
    """
    contract = stub_contract()
    catalog = stub_catalog(contract) if sha256 is None else stub_catalog(contract, sha256)
    opener = FakeOpener(content)
    monkeypatch.setattr(training_handler, "load_training_contract", lambda: contract)
    monkeypatch.setattr(training_handler, "load_catalog", lambda: catalog)
    monkeypatch.setattr(training_handler, "ensure_file", partial(core_ensure_file, opener=opener))
    # The stub runs from a copy in the test's own folder: the sandbox grants that folder, and a repository mounted from
    # another filesystem (a 9p share under Docker Desktop) does not take Landlock rules on its subfolders.
    code_dir = tmp_path / "stub-code"
    code_dir.mkdir(exist_ok=True)
    shutil.copy2(STUB_PATH, code_dir / STUB_PATH.name)
    monkeypatch.setitem(
        runners.RUNNERS, "stub", ExternalRunner([str(confined_python or sys.executable), "-I", str(code_dir / STUB_PATH.name)], read_paths=[code_dir], shared_memory=shared_memory)
    )
    if not sys.platform.startswith("linux") and confined_python is None:
        install_unconfined(monkeypatch)
    monkeypatch.setattr(
        training_handler, "external_request", lambda **fields: {**core_external_request(**fields), "stub_mode": mode}
    )
    monkeypatch.setenv("OCCIPLAB_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(training_handler, "POLL_SECONDS", 0.05)
    return opener


CLASSIFY_MODEL = "timm-efficientnet-b0"
CLASSIFY_WEIGHTS = "efficientnet_b0.ra_in1k.safetensors"


def install_classify(monkeypatch, tmp_path, *, content: bytes = WEIGHTS_BYTES):
    """The shipped ``timm.classify`` family, whose runner id ``timm`` runs the stub; its pinned digest is the one of ``content``.

    Returns the opener that serves the base weights. The family, its layout and the catalogue entry are the shipped ones.
    """
    from cvf_core.domain.catalog import parse_catalog
    from cvf_core.domain.training_contract import load_training_contract

    contract = load_training_contract()
    data = yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))
    for model in data["training_models"]:
        if model["id"] == CLASSIFY_MODEL:
            model["weights"]["sha256"] = hashlib.sha256(WEIGHTS_BYTES).hexdigest()
    catalog = parse_catalog(yaml.safe_dump(data), contract)
    opener = FakeOpener(content)
    monkeypatch.setattr(training_handler, "load_training_contract", lambda: contract)
    monkeypatch.setattr(training_handler, "load_catalog", lambda: catalog)
    monkeypatch.setattr(training_handler, "ensure_file", partial(core_ensure_file, opener=opener))
    code_dir = tmp_path / "stub-code"
    code_dir.mkdir(exist_ok=True)
    shutil.copy2(STUB_PATH, code_dir / STUB_PATH.name)
    monkeypatch.setitem(runners.RUNNERS, "timm", ExternalRunner([sys.executable, "-I", str(code_dir / STUB_PATH.name)], read_paths=[code_dir]))
    if not sys.platform.startswith("linux"):
        install_unconfined(monkeypatch)
    monkeypatch.setenv("OCCIPLAB_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(training_handler, "POLL_SECONDS", 0.05)
    return opener
