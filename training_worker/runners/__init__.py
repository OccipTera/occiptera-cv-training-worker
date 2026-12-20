"""The runner registry: which program trains which family.

The runner id comes from the worker's own training contract (``Family.runner``), never from the request,
and the command behind an id is written here in code, never read from a setting. A family whose runner is
not registered fails before anything is downloaded.
"""

from __future__ import annotations

from dataclasses import dataclass

from cvf_core.domain.training_contract import TrainingContract
from training_worker import training_service as legacy
from training_worker.runners.base import ExternalRunner, ModuleRunner, Runner

__all__ = ["ExternalRunner", "FamilyPlan", "ModuleRunner", "RUNNERS", "Runner", "UnsupportedFamilyError", "resolve_family", "runner_for"]

# The registry: one entry per runner id the contract may name. A new external runner is one entry here.
RUNNERS: dict[str, Runner] = {
    "ultralytics": ModuleRunner("training_worker.train_yolo", legacy.WORKER_SCRIPT),
}


class UnsupportedFamilyError(ValueError):
    """The contract does not list the family, or this worker has no runner for it."""


@dataclass(frozen=True)
class FamilyPlan:
    """What a family needs, from the worker's own contract: its task, dataset layout, weights source and runner."""

    family: str
    task: str
    layout: str
    weights: str
    runner: Runner
    max_run_seconds: int | None = None  # the family's own limit from the contract; None means the worker's default


def resolve_family(contract: TrainingContract, family_id: str) -> FamilyPlan:
    """The plan for ``family_id``; raises :class:`UnsupportedFamilyError` when the contract or the registry lacks it."""
    family = contract.family(family_id)
    if family is None:
        raise UnsupportedFamilyError(f"unknown training family '{family_id}'")
    runner = RUNNERS.get(family.runner)
    if runner is None:
        raise UnsupportedFamilyError(f"no runner '{family.runner}' for training family '{family_id}'")
    minutes = getattr(family, "max_run_minutes", None)  # optional contract field (core #308); absent in older contracts
    seconds = int(minutes) * 60 if isinstance(minutes, int) and not isinstance(minutes, bool) and minutes > 0 else None
    return FamilyPlan(family.id, family.task, family.layout, family.weights, runner, seconds)


def runner_for(family_id: str, contract: TrainingContract | None = None) -> Runner:
    """The runner of ``family_id`` from the worker's own contract (the shipped one when not given)."""
    if contract is None:
        from cvf_core.domain.training_contract import load_training_contract

        contract = load_training_contract()
    return resolve_family(contract, family_id).runner
