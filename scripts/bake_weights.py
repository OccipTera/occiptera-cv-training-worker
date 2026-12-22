"""Fetch base weights into the image at build time: ``bake_weights.py <catalog.yaml> <folder> <model id>...``.

The address and the SHA-256 are read from the catalogue core ships (the same pins the worker checks at run time). Only https is used; the file is
written under a temporary name and moved into place only when its digest matches, so a mismatch fails the build and leaves nothing behind.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import yaml


def bake(catalog: Path, folder: Path, model_ids: list[str]) -> list[Path]:
    models = {m["id"]: m for m in yaml.safe_load(catalog.read_text(encoding="utf-8"))["training_models"]}
    written = []
    for model_id in model_ids:
        weights = (models.get(model_id) or {}).get("weights")
        if not weights:
            raise SystemExit(f"{model_id} has no pinned weights in the catalogue")
        url, digest, name = weights["url"], str(weights["sha256"]).lower(), weights["file"]
        if not url.startswith("https://") or "/" in name or "\\" in name or name.startswith("."):
            raise SystemExit(f"{model_id}: refusing {url!r} / {name!r}")
        target, partial = folder / name, folder / f"{name}.part"
        sha = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=120) as response, open(partial, "wb") as stream:  # noqa: S310 - https checked above
            while chunk := response.read(1 << 20):
                sha.update(chunk)
                stream.write(chunk)
        if sha.hexdigest() != digest:
            partial.unlink(missing_ok=True)
            raise SystemExit(f"{model_id}: the downloaded file does not match its pinned SHA-256")
        os.replace(partial, target)
        print(f"{model_id}: {target} ({target.stat().st_size} bytes, sha256 {digest[:12]}...)")
        written.append(target)
    return written


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit("usage: bake_weights.py <catalog.yaml> <folder> <model id>...")
    bake(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
