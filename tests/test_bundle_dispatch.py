"""The bundle release helper reads the version from the tag and the core tag from requirements_core.txt, and refuses anything else."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("bundle_dispatch", ROOT / "scripts" / "bundle_dispatch.py")
bundle_dispatch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bundle_dispatch)

PIN = "occiptera-cv-core @ git+https://github.com/OccipTera/occiptera-cv-core.git@v0.9.0"


def test_the_version_is_the_tag_without_its_prefix():
    assert bundle_dispatch.version_from_tag("bundle-v0.2.0") == "0.2.0"
    assert bundle_dispatch.version_from_tag("bundle-v10.20.30") == "10.20.30"


@pytest.mark.parametrize(
    "tag",
    ["v0.2.0", "bundle-v0.2", "bundle-v0.2.0-rc1", "bundle-v0.2.0\nx", "bundle-v0.2.0$(calc)", "bundle-v0.2.0 ", "xbundle-v0.2.0", ""],
)
def test_a_tag_that_is_not_bundle_vX_Y_Z_is_refused(tag):
    with pytest.raises(ValueError):
        bundle_dispatch.version_from_tag(tag)


def test_the_core_ref_is_the_pinned_release_tag():
    text = "# the shared core\n" + PIN + "\n"
    assert bundle_dispatch.core_ref_from_requirements(text) == "v0.9.0"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "# only a comment\n",
        "occiptera-cv-core @ git+https://github.com/OccipTera/occiptera-cv-core.git@development\n",
        "occiptera-cv-core @ git+https://github.com/OccipTera/occiptera-cv-core.git@v0.9\n",
        "occiptera-cv-core @ git+https://github.com/other/occiptera-cv-core.git@v0.9.0\n",
        PIN + "\n" + PIN.replace("v0.9.0", "v0.9.1") + "\n",
    ],
)
def test_a_missing_ambiguous_or_unpinned_core_is_refused(text):
    with pytest.raises(ValueError):
        bundle_dispatch.core_ref_from_requirements(text)


def test_this_repositorys_requirements_file_is_readable_by_the_helper():
    text = (ROOT / "requirements_core.txt").read_text(encoding="utf-8")
    assert bundle_dispatch.core_ref_from_requirements(text).startswith("v")
