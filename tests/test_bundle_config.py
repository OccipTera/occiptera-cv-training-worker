"""The bundle's pins agree with the container image's (drift between the two would make the cloud and a user's machine run different stacks)."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _config() -> dict:
    return yaml.safe_load((ROOT / "bundle.yaml").read_text(encoding="utf-8"))


def _pins(text: str) -> dict[str, str]:
    found = {}
    for line in text.splitlines():
        match = re.match(r"^\s*([A-Za-z0-9_.-]+)==([0-9][0-9A-Za-z.+!_-]*)", line)
        if match:
            found[match.group(1).lower().replace("_", "-")] = match.group(2)
    return found


def test_the_torch_pins_are_the_images_pins():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    torch = _config()["torch"]
    assert f"torch=={torch['version']}" in dockerfile
    assert f"torchvision=={torch['vision']}" in dockerfile


def test_every_package_the_image_pins_has_the_same_version_in_the_bundle():
    image = _pins((ROOT / "requirements_training.txt").read_text(encoding="utf-8")) | _pins(
        (ROOT / "requirements_worker.txt").read_text(encoding="utf-8")
    )
    bundle = _pins((ROOT / "bundle.lock.txt").read_text(encoding="utf-8"))
    image.pop("torch", None)
    image.pop("torchvision", None)
    assert image, "the image pins were not read"
    for name, version in image.items():
        assert bundle.get(name) == version, f"{name}: image {version}, bundle {bundle.get(name)}"


def test_the_bundle_config_uses_only_keys_the_builder_knows():
    known = {"role", "entryModule", "python", "lockFile", "torch", "codePackages", "extraFiles", "minConnectorVersion", "requireHashes", "runnerEnvironments"}
    assert set(_config()) <= known


def test_the_bundle_ships_only_the_workers_packages_and_the_shared_core():
    assert _config()["codePackages"] == ["training_worker", "cvf_core"]
    assert (ROOT / "training_worker").is_dir()
    # cvf_core is not in this repository: it is the shared core pinned in requirements_core.txt.
    assert "occiptera-cv-core" in (ROOT / "requirements_core.txt").read_text(encoding="utf-8")
