"""Tide — an open, state-first protocol, benchmark and model family for computer control."""

from .protocol import (
    ACTION_SCHEMA,
    SCHEMA,
    Action,
    Element,
    Outcome,
    State,
    Window,
    digest,
    state_digest,
    validate_action,
)
from .sim import TideSim
from .tasks import Task, goal_ok, load_tasks
from .runner import run_task, summarize
from .ledger import Ledger, StaleState
from .world import MultiAppWorld
from .schedule import (
    CancelEpoch,
    Node,
    PlanReport,
    plan_from_dict,
    plan_to_dict,
    run_plan,
    validate_plan,
)
from .timeline import Clock
from .executor import LedgerExecutor, run_plan_on_ledger

__version__ = "0.0.1"


def __getattr__(name: str):
    """Lazily expose the Drift bridge (keeps `python -m tide.drift_engine` quiet)."""
    if name in ("DriftEngine", "map_action"):
        from . import drift_engine

        return getattr(drift_engine, name)
    if name in ("MacObserver", "SnapshotTracker"):
        from . import observer

        return getattr(observer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ACTION_SCHEMA",
    "SCHEMA",
    "Action",
    "Element",
    "Outcome",
    "State",
    "Window",
    "digest",
    "state_digest",
    "validate_action",
    "TideSim",
    "Task",
    "goal_ok",
    "load_tasks",
    "run_task",
    "summarize",
    "Ledger",
    "StaleState",
    "MultiAppWorld",
    "CancelEpoch",
    "Node",
    "PlanReport",
    "plan_from_dict",
    "plan_to_dict",
    "run_plan",
    "validate_plan",
    "Clock",
    "LedgerExecutor",
    "run_plan_on_ledger",
    "DriftEngine",
    "map_action",
    "MacObserver",
    "SnapshotTracker",
    "__version__",
]
