"""Test support for a second training family that runs as an external process (the stub runner).

The family ``test.stub`` exists only here: it copies the shipped detection family's parameters and metrics,
trains on the COCO box layout through the runner ``stub`` and takes its base weights from a catalogue entry
with a pinned digest, served by a fake opener (nothing touches the network).
"""

import hashlib
import io
import sys
from functools import partial
from pathlib import Path

import yaml

from cvf_core.domain.catalog import CATALOG_PATH, parse_catalog
from cvf_core.domain.runner_protocol import external_request as core_external_request
from cvf_core.domain.training_contract import TRAINING_CONTRACT_PATH, parse_training_contract
from cvf_core.downloads import ensure_file as core_ensure_file
from training_worker import runners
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


def install_stub(monkeypatch, tmp_path, *, mode: str = "normal", sha256: str | None = None, content: bytes = WEIGHTS_BYTES):
    """Register the stub family and runner in the handler; returns the opener that serves the weights."""
    contract = stub_contract()
    catalog = stub_catalog(contract) if sha256 is None else stub_catalog(contract, sha256)
    opener = FakeOpener(content)
    monkeypatch.setattr(training_handler, "load_training_contract", lambda: contract)
    monkeypatch.setattr(training_handler, "load_catalog", lambda: catalog)
    monkeypatch.setattr(training_handler, "ensure_file", partial(core_ensure_file, opener=opener))
    monkeypatch.setitem(runners.RUNNERS, "stub", ExternalRunner([sys.executable, "-I", str(STUB_PATH)]))
    monkeypatch.setattr(
        training_handler, "external_request", lambda **fields: {**core_external_request(**fields), "stub_mode": mode}
    )
    monkeypatch.setenv("FOUNDRY_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(training_handler, "POLL_SECONDS", 0.05)
    return opener
