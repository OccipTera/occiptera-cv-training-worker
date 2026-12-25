"""The external runner registration: the rfdetr and timm runners register by the same guard, and only for ids this worker lists."""

import sys
from pathlib import Path

import pytest

from training_worker import runners


def _install(tmp_path: Path, ids: tuple[str, ...]):
    prefix = tmp_path / "venv"
    packages = prefix / "lib" / "python3.12" / "site-packages"
    for runner_id in ids:
        home = packages / "cvf_runners" / runner_id
        (home / "site").mkdir(parents=True)
        (home / f"run_{runner_id}.py").write_text("", encoding="utf-8")
    return prefix, packages


def _where_installed(monkeypatch, tmp_path: Path, package: Path, prefix: Path):
    """Point the guard at the test's layout: its ``cvf_runners`` folder, an interpreter prefix and a temp root that is not above it."""
    real = runners.external_runner_home
    monkeypatch.setattr(
        runners, "external_runner_home",
        lambda runner_id, **kwargs: real(runner_id, prefix=str(prefix), connector=False, locate=lambda name: package if name == "cvf_runners" else None, **kwargs),
    )
    monkeypatch.setattr(runners.tempfile, "gettempdir", lambda: str(tmp_path.parent / "no-such-temp-root"))
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(sys, "base_prefix", str(prefix))


def test_the_runner_ids_are_fixed_here():
    assert runners.EXTERNAL_RUNNER_IDS == frozenset({"rfdetr", "timm"})
    assert all(runner_id.isidentifier() for runner_id in runners.EXTERNAL_RUNNER_IDS)


@pytest.mark.parametrize("ids", [("rfdetr", "timm"), ("timm",), ("rfdetr",)])
def test_both_runners_register_together_and_alone(tmp_path, monkeypatch, ids):
    prefix, packages = _install(tmp_path, ids)
    _where_installed(monkeypatch, tmp_path, packages / "cvf_runners", prefix)

    for runner_id in ("rfdetr", "timm"):
        entry = runners._external_runner(runner_id)
        if runner_id in ids:
            assert entry is not None and entry.external and entry.shared_memory
            assert entry.command(Path("req"), Path("res"), Path("log"))[2].endswith(f"run_{runner_id}.py")
        else:
            assert entry is None


@pytest.mark.parametrize("runner_id", ["export", "ultralytics", "../timm", "rfdetr ", "", "timm2", "TIMM"])
def test_an_id_outside_the_list_is_refused(tmp_path, monkeypatch, runner_id):
    prefix, packages = _install(tmp_path, ("rfdetr", "timm"))
    _where_installed(monkeypatch, tmp_path, packages / "cvf_runners", prefix)
    with pytest.raises(ValueError):
        runners._external_runner(runner_id)


def test_a_cvf_runners_outside_the_installation_is_not_registered(tmp_path, monkeypatch):
    prefix, _ = _install(tmp_path, ())
    shadow = tmp_path / "pythonpath" / "site-packages" / "cvf_runners"
    (shadow / "timm" / "site").mkdir(parents=True)
    (shadow / "timm" / "run_timm.py").write_text("", encoding="utf-8")
    _where_installed(monkeypatch, tmp_path, shadow, prefix)
    assert runners._external_runner("timm") is None


def test_a_runner_folder_that_holds_the_temp_root_is_not_registered(tmp_path, monkeypatch):
    prefix, packages = _install(tmp_path, ("timm",))
    _where_installed(monkeypatch, tmp_path, packages / "cvf_runners", prefix)
    monkeypatch.setattr(runners.tempfile, "gettempdir", lambda: str(prefix / "tmp"))
    assert runners._external_runner("timm") is None


def test_a_bundle_without_timm_gives_unsupported_family(monkeypatch):
    from cvf_core.domain.training_contract import load_training_contract

    monkeypatch.delitem(runners.RUNNERS, "timm", raising=False)
    with pytest.raises(runners.UnsupportedFamilyError):
        runners.resolve_family(load_training_contract(), "timm.classify")
