"""The worker's committed defaults file is valid, names its own store label, and holds emulator values only."""

from pathlib import Path

import training_worker
from cvf_core.settings.source import read_defaults

FILE = Path(training_worker.__file__).parent / "appsettings.json"


def test_the_defaults_file_is_valid_and_labelled_for_this_worker():
    settings = read_defaults(FILE)
    init = (FILE.parent / "__init__.py").read_text(encoding="utf-8")
    assert 'register_service(Path(__file__).parent / "appsettings.json", "training-worker")' in init
    assert settings["AZURE_BLOB_ACCOUNT_URL"].startswith("http://127.0.0.1")
    assert settings["WORKER_API_URL"] == "http://127.0.0.1:8000"
