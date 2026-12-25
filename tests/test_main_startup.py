"""Start-up output: load_handlers stays silent (the bundle build reads the workload list from stdout); main() prints the sandbox line."""

from __future__ import annotations

from cvf_core.queue.messages import JobKind
from training_worker import main as worker_main


def test_load_handlers_prints_nothing(capsys):
    handlers = worker_main.load_handlers()
    assert set(handlers) == {JobKind.TRAINING_RUN, JobKind.MODEL_EXPORT, JobKind.MODEL_EVALUATE}
    assert capsys.readouterr().out == ""


def test_main_prints_the_sandbox_line_before_running(monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(worker_main, "run_worker", lambda queues, loader: seen.update(queues=queues, loader=loader))
    worker_main.main()
    out = capsys.readouterr().out
    assert out.startswith("[training worker] sandbox")
    assert seen["queues"] == worker_main.DEFAULT_QUEUES and seen["loader"] is worker_main.load_handlers
