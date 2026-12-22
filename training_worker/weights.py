"""Where the YOLO base weights and Ultralytics' own files (the plotting font) live.

In the container image they are baked in and the working directory finds them. On a user's machine the connector gives the worker a per-role model
folder (``OCCIPLAB_MODEL_DIR``) that outlives the run: the base weights and the font are fetched into it the first time a run needs them (Ultralytics
downloads a missing release asset itself, over https) and found there afterwards, so each is downloaded once per machine.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping
from pathlib import Path


def _model_folder(env: MutableMapping[str, str]) -> Path | None:
    value = (env.get("OCCIPLAB_MODEL_DIR") or "").strip()
    return Path(value) if value else None


def configure_ultralytics(env: MutableMapping[str, str] = os.environ) -> None:
    """Keep Ultralytics' config folder (its downloaded font) in the model folder. Must run before ``ultralytics`` is imported. The image's own setting wins."""
    folder = _model_folder(env)
    if folder is not None and not env.get("YOLO_CONFIG_DIR"):
        config = folder / "ultralytics"
        config.mkdir(parents=True, exist_ok=True)
        env["YOLO_CONFIG_DIR"] = str(config)


def base_weights_reference(name: str, env: MutableMapping[str, str] = os.environ) -> str:
    """What to give ``YOLO(...)``: the bare name in the image, or a path in the model folder, which Ultralytics fills on first use."""
    folder = _model_folder(env)
    if folder is None:
        return name
    weights = folder / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    return str(weights / name)
