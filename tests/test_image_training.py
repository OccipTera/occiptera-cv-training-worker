"""The training image build files agree with the code they package."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _dockerfile() -> Path:
    return ROOT / "Dockerfile"


def test_the_training_image_runs_as_an_unprivileged_user():
    text = _dockerfile().read_text(encoding="utf-8")
    users = re.findall(r"^USER (\S+)$", text, re.M)
    assert users and users[-1] != "root", "the training Dockerfile must end as a non-root user"


def test_the_training_image_does_not_ship_the_cuda_toolkit():
    text = _dockerfile().read_text(encoding="utf-8")
    assert "nvidia/cuda" not in text and "build-essential" not in text
