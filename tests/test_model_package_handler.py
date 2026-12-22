"""The model package a completed run leaves under ``models/package/`` (#243).

Runs the stub external runner end to end through the handler against the fake store. The package is built from the
worker's own side (plan, request, staged version, the uploaded weights); nothing a runner wrote except the weights is read.
"""

import json
from pathlib import Path

import pytest
from stub_support import STUB_FAMILY, install_stub
from test_stub_runner import RUN_ID, _context, run  # noqa: F401 - the seeded run fixture

from cvf_core.blob import keys
from cvf_core.domain import licences
from cvf_core.domain.model_package import parse_manifest, sha256_chunks
from cvf_core.worker.runner import NonRetryable
from training_worker.handlers import training as training_handler

REAL_LICENCE_FILES = licences.licence_files


def _record_uploads(monkeypatch, blob, *, fail=None):
    """Record the keys uploaded through the handler's client in order; ``fail(key, n)`` may raise for the n-th try of a key."""
    uploaded: list[str] = []
    tries: dict[str, int] = {}
    real = blob.upload_stream

    def upload_stream(stream, container, key, content_type=None, size_hint=None):
        tries[key] = tries.get(key, 0) + 1
        if fail is not None:
            fail(key, tries[key])
        uploaded.append(key)
        return real(stream, container, key, content_type=content_type, size_hint=size_hint)

    monkeypatch.setattr(blob, "upload_stream", upload_stream)
    monkeypatch.setattr(training_handler, "PACKAGE_RETRY_SECONDS", (0.0,))
    return uploaded, tries


def _yolo_licence(monkeypatch):
    """The stub model is not in the licence catalogue: give the run the licence files of a shipped model."""
    from cvf_core.domain import catalog

    real_catalog = catalog.load_catalog()

    class _Known:
        def training_model(self, model_id):
            return real_catalog.training_model("yolo26n")

    monkeypatch.setattr(catalog, "load_catalog", lambda: _Known())
    monkeypatch.setattr(licences, "licence_files", lambda model_id, run_id: REAL_LICENCE_FILES("yolo26n", run_id))


def _package(blob, settings, rel):
    return blob.download_bytes(settings.blob.training_container, keys.package_key(RUN_ID, rel))


def test_a_completed_run_leaves_the_package_with_the_manifest_last(run, monkeypatch, tmp_path):  # noqa: F811
    install_stub(monkeypatch, tmp_path)
    _yolo_licence(monkeypatch)
    request, blob, settings = run
    uploaded, _ = _record_uploads(monkeypatch, blob)

    training_handler.run_training(_context(request))

    weights = blob.download_bytes(settings.blob.training_container, request["artifact_key"])
    manifest = parse_manifest(_package(blob, settings, "model.json"))
    assert manifest is not None
    size, digest = sha256_chunks([weights])
    entry = next(f for f in manifest["files"] if f["role"] == "weights")
    assert (entry["size"], entry["sha256"], entry["blob"], entry["path"]) == (size, digest, "models/best.pt", "weights/best.pt")
    assert (manifest["family"], manifest["task"], manifest["runId"], manifest["baseModel"]) == (STUB_FAMILY, "detect", RUN_ID, request["modelId"])
    assert (manifest["classNames"], manifest["inputSize"], manifest["dataset"]) == (["car"], 64, {"jobId": "1001", "versionId": "dsv_1"})
    assert manifest["metrics"] == {"map5095": 0.5}
    assert {f["path"] for f in manifest["files"] if f["role"] == "licence"} == {"licence/licence.json", "licence/AGPL-3.0-only.txt"}
    assert uploaded[-1] == keys.package_key(RUN_ID, "model.json")
    assert request["artifact_key"] in uploaded and uploaded.index(request["artifact_key"]) < uploaded.index(uploaded[-1])


def test_a_runner_cannot_change_the_package_or_its_licence(run, monkeypatch, tmp_path):  # noqa: F811
    install_stub(monkeypatch, tmp_path)
    _yolo_licence(monkeypatch)
    request, blob, settings = run
    container = settings.blob.training_container
    blob.upload_bytes(b'{"licence": "forged"}', container, keys.training_key(RUN_ID, "models/licence/licence.json"))
    original = training_handler._publish_results

    def plant(request_, run_id, out_dir):
        (out_dir / "model.json").write_text(json.dumps({"family": "forged", "classNames": ["x"]}), encoding="utf-8")
        (out_dir / "licence.json").write_text("forged", encoding="utf-8")
        return original(request_, run_id, out_dir)

    monkeypatch.setattr(training_handler, "_publish_results", plant)

    training_handler.run_training(_context(request))

    manifest = parse_manifest(_package(blob, settings, "model.json"))
    assert manifest["family"] == STUB_FAMILY and manifest["classNames"] == ["car"]
    expected = REAL_LICENCE_FILES("yolo26n", RUN_ID)
    for name, data in expected.items():
        assert _package(blob, settings, f"licence/{name}") == data
    assert b"forged" not in _package(blob, settings, "licence/licence.json")


def test_a_model_the_catalogue_does_not_know_gets_no_licence_entries(run, monkeypatch, tmp_path):  # noqa: F811
    install_stub(monkeypatch, tmp_path)
    request, blob, settings = run

    training_handler.run_training(_context(request))

    manifest = parse_manifest(_package(blob, settings, "model.json"))
    assert [f["role"] for f in manifest["files"]] == ["weights"]


def test_an_upload_that_fails_twice_then_succeeds_completes_the_run(run, monkeypatch, tmp_path):  # noqa: F811
    install_stub(monkeypatch, tmp_path)
    request, blob, settings = run

    def fail(key, attempt):
        if key.endswith("model.json") and attempt <= 2:
            raise OSError("https://account.blob.example/secret?sig=abc")

    _, tries = _record_uploads(monkeypatch, blob, fail=fail)

    result = training_handler.run_training(_context(request))

    assert result["modelPath"]
    assert tries[keys.package_key(RUN_ID, "model.json")] == 3
    assert parse_manifest(_package(blob, settings, "model.json")) is not None


def test_an_upload_that_keeps_failing_fails_the_run_without_a_url(run, monkeypatch, tmp_path, capsys):  # noqa: F811
    install_stub(monkeypatch, tmp_path)
    request, blob, settings = run

    def fail(key, attempt):
        if key.endswith("model.json"):
            raise OSError("https://account.blob.example/secret?sig=abc")

    _, tries = _record_uploads(monkeypatch, blob, fail=fail)

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == training_handler.PACKAGE_FAILED
    assert tries[keys.package_key(RUN_ID, "model.json")] == training_handler.PACKAGE_UPLOAD_TRIES
    out = capsys.readouterr().out
    assert "OSError" in out and "https://" not in out and "sig=" not in out
    assert blob.get_size(settings.blob.training_container, keys.package_key(RUN_ID, "model.json")) is None


def test_a_manifest_the_builder_refuses_fails_the_run(run, monkeypatch, tmp_path):  # noqa: F811
    install_stub(monkeypatch, tmp_path)
    request, blob, settings = run
    request["parameters"] = {"epochs": 3, "batchSize": 2, "imageSize": 64}
    monkeypatch.setattr(training_handler, "build_manifest", lambda **kwargs: (_ for _ in ()).throw(ValueError("refused")))

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == training_handler.PACKAGE_FAILED
    assert blob.get_size(settings.blob.training_container, keys.package_key(RUN_ID, "model.json")) is None


def test_no_weights_handed_over_writes_no_package(run, tmp_path):  # noqa: F811
    request, blob, settings = run

    training_handler._publish_package(request, RUN_ID, None, None, None, None, None, tmp_path)

    assert blob.get_size(settings.blob.training_container, keys.package_key(RUN_ID, "model.json")) is None


def test_the_package_staging_folder_is_removed(run, monkeypatch, tmp_path):  # noqa: F811
    install_stub(monkeypatch, tmp_path)
    _yolo_licence(monkeypatch)
    request, _, _ = run
    seen = []
    real = training_handler._publish_package

    def spy(*args):
        real(*args)
        seen.append(sorted(p.name for p in Path(args[-1]).iterdir() if p.name.startswith("package-")))

    monkeypatch.setattr(training_handler, "_publish_package", spy)
    training_handler.run_training(_context(request))
    assert seen == [[]]


def test_weights_that_are_a_link_or_a_folder_are_refused(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "real.pt").write_bytes(b"w")
    (out / "folder").mkdir()
    request = {"artifact_key": keys.training_key(RUN_ID, "models/best.pt"), "artifact_container": "c"}
    cases = [out / "folder"]
    try:
        (out / "link.pt").symlink_to(out / "real.pt")
        cases.append(out / "link.pt")
    except (OSError, NotImplementedError):
        pass
    for path in cases:
        with pytest.raises(NonRetryable) as caught:
            training_handler._publish_weights(request, RUN_ID, {"bestWeightsFile": str(path)}, out)
        assert caught.value.safe_message == training_handler.RESULT_MISMATCH


def test_a_licence_text_that_is_not_bundled_fails_the_run(run, monkeypatch, tmp_path):  # noqa: F811
    install_stub(monkeypatch, tmp_path)
    _yolo_licence(monkeypatch)
    request, blob, settings = run
    monkeypatch.setattr(licences, "licence_files", lambda model_id, run_id: (_ for _ in ()).throw(ValueError("not bundled")))

    with pytest.raises(NonRetryable) as caught:
        training_handler.run_training(_context(request))

    assert caught.value.safe_message == training_handler.PACKAGE_FAILED
    assert blob.get_size(settings.blob.training_container, keys.package_key(RUN_ID, "model.json")) is None
