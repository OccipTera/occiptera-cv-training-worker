"""Reads what a bundle release needs from a `bundle-vX.Y.Z` tag and this repository's `requirements_core.txt`.

The workflow `.github/workflows/bundle.yml` runs it, then starts the infrastructure repository's `publish-bundle.yml`
with the values it prints. Standard library only, so the workflow needs no install step.

    python scripts/bundle_dispatch.py <tag> [requirements_core.txt]    ->  prints `version=X.Y.Z` and `core_ref=vX.Y.Z`
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TAG_PATTERN = re.compile(r"^bundle-v([0-9]+\.[0-9]+\.[0-9]+)$")
CORE_PIN_PATTERN = re.compile(
    r"^\s*occiptera-cv-core\s*@\s*git\+https://github\.com/OccipTera/occiptera-cv-core\.git@(v[0-9]+\.[0-9]+\.[0-9]+)\s*$"
)


def version_from_tag(tag: str) -> str:
    """The bundle version in a `bundle-vX.Y.Z` tag name; anything else is refused."""
    match = TAG_PATTERN.fullmatch(tag)
    if match is None:
        raise ValueError("the tag must look like bundle-vX.Y.Z (dotted numbers)")
    return match.group(1)


def core_ref_from_requirements(text: str) -> str:
    """The `vX.Y.Z` tag of the `occiptera-cv-core` git pin; exactly one pin, and it must be a release tag."""
    refs = [m.group(1) for line in text.splitlines() if (m := CORE_PIN_PATTERN.match(line))]
    if len(refs) != 1:
        raise ValueError("requirements_core.txt must pin occiptera-cv-core once, at a vX.Y.Z tag")
    return refs[0]


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    requirements = Path(argv[2] if len(argv) == 3 else "requirements_core.txt")
    try:
        version = version_from_tag(argv[1])
        core_ref = core_ref_from_requirements(requirements.read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"version={version}")
    print(f"core_ref={core_ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
