"""The training worker: YOLO fine-tuning on a GPU."""

from pathlib import Path

from cvf_core.settings import register_service

# The worker's own defaults (and the label it reads from the settings store): registered before any setting is read.
register_service(Path(__file__).parent / "appsettings.json", "training-worker")
