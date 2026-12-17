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

__version__ = "0.0.1"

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
    "__version__",
]
