"""The image ships no local defaults: given only what the cloud job sets, nothing may point at the emulators."""

import re
from pathlib import Path

from cvf_core.settings.source import apply_settings_sources

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "training_worker"
# What the infrastructure repository's modules/worker-job.bicep sets on the job (with example addresses).
CLOUD_ENV = {
    "AZURE_CLIENT_ID": "00000000-0000-0000-0000-000000000000",
    "WORKER_MODE": "single",
    "WORKER_QUEUES": "jobs-training",
    "WORKER_API_URL": "https://api.example.com",
    "WORKER_API_SCOPE": "api://example/.default",
    "AZURE_QUEUE_ACCOUNT_URL": "https://account.queue.core.windows.net",
    "AZURE_BLOB_ACCOUNT_URL": "https://account.blob.core.windows.net",
    "AZURE_TABLE_AUTH_MODE": "disabled",
}


def _shipped_settings_file() -> Path:
    """What the build leaves at /opt/<package>/appsettings.json, by the Dockerfile and .dockerignore."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    copied = re.findall(rf"^COPY\s+(\S+)\s+/opt/{PACKAGE}/appsettings\.json\s*$", dockerfile, re.M)
    if copied:
        return ROOT / copied[-1]
    return ROOT / PACKAGE / "appsettings.json"


def test_the_cloud_job_gets_no_emulator_setting_from_the_image():
    environ = dict(CLOUD_ENV)
    apply_settings_sources(environ, defaults_file=_shipped_settings_file())
    local = {key: value for key, value in environ.items()
             if any(mark in value for mark in ("127.0.0.1", "localhost", "devstoreaccount1"))}
    assert not local, f"the image's settings file gives the job local values: {sorted(local)}"
    assert "AZURE_QUEUE_CONNECTION_STRING" not in environ and "AZURE_BLOB_CONNECTION_STRING" not in environ
    assert environ.get("AZURE_BLOB_AUTH_MODE") != "connection_string"


def test_the_developer_defaults_file_is_left_out_of_the_build():
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "**/appsettings.json" in ignored
