"""Parse per-epoch metrics out of the training worker's curated log lines.

A tiny, dependency-free module: the API and the training worker both use it,
and the worker image must not need the API's services package (OpenCV, PIL,
...) just to read a log line.
"""

from __future__ import annotations

import re
from typing import Any

_EPOCH_COMPLETION_RE = re.compile(r"Epoch\s+(\d+)\s*/\s*(\d+)\s+completed", re.IGNORECASE)


def parse_epoch_metrics(message: str) -> dict[str, Any] | None:
    head = _EPOCH_COMPLETION_RE.search(message)
    if not head:
        return None
    return {
        "epoch": int(head.group(1)),
        "total": int(head.group(2)),
        "boxLoss": named_metric_value(message, "train box"),
        "map5095": named_metric_value(message, "mAP50-95"),
    }


def named_metric_value(message: str, name: str) -> float | None:
    match = re.search(rf"{re.escape(name)}\s+([0-9]+\.?[0-9]*)", message)
    return float(match.group(1)) if match else None
