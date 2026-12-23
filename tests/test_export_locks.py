"""The export packages are pinned the same in the image's lock and the bundle's lock."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _pins(path: Path) -> dict[str, str]:
    return {m.group(1).lower(): m.group(2) for m in re.finditer(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)", path.read_text(encoding="utf-8"), re.MULTILINE)}


def test_onnx_and_onnxruntime_have_the_same_version_in_both_locks():
    image, bundle = _pins(ROOT / "requirements_export.lock"), _pins(ROOT / "bundle.lock.txt")
    for name in ("onnx", "onnxruntime"):
        assert name in image and name in bundle
        assert image[name] == bundle[name], name
    assert "onnxslim" not in image and "onnxruntime-gpu" not in image and "onnxruntime-gpu" not in bundle
