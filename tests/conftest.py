"""Pytest path setup for the training worker tests.

The ``worker_env`` fixture builds a worker test environment (fake blob over a
temp tree, worker settings, staging area) from ``cvf_core.testing`` — no API import.
"""

import sys
from pathlib import Path

import pytest

# The folder that holds the service package: services/<service>/ in the monorepo, the repository root after the split.
SERVICE_ROOT = Path(__file__).resolve().parents[1]
for path in (SERVICE_ROOT,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cvf_core.testing.datasets import make_worker_env  # noqa: E402


@pytest.fixture()
def worker_env(tmp_path, monkeypatch):
    return make_worker_env(tmp_path, monkeypatch)
