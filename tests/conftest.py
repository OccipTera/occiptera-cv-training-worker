"""Pytest path setup for the training worker tests.

The ``worker_env`` fixture builds a worker test environment (fake blob over a
temp tree, worker settings, staging area) from ``cvf_core.testing`` — no API import.
"""

import os

# Tests never read the worker's appsettings.json or a settings store: the loaded marker makes core treat the process as done.
os.environ["CVF_SETTINGS_LOADED"] = "1"

import sys
from pathlib import Path

import pytest

# The repository root, which holds the service package.
SERVICE_ROOT = Path(__file__).resolve().parents[1]
for path in (SERVICE_ROOT,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cvf_core.testing.datasets import make_worker_env  # noqa: E402


@pytest.fixture()
def worker_env(tmp_path, monkeypatch):
    return make_worker_env(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def _a_worker_that_is_not_marked_unsafe(monkeypatch):
    """The sticky "no more external runners" flag of the sandbox starts clear in every test."""
    from training_worker import sandbox

    monkeypatch.setattr(sandbox, "_unsafe", None)
