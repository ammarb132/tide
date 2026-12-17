"""Baseline policies for the seed suite.  Deliberately tiny; the real models come later."""

from __future__ import annotations

from typing import Any, Callable

from .tasks import Task


class ScriptedPolicy:
    """Play a fixed action list — used to prove the protocol + runner work."""

    def __init__(self, actions: list[dict]):
        self.actions = list(actions)
        self.i = 0

    def __call__(self, state: dict, task: dict) -> dict:
        if self.i >= len(self.actions):
            return {"op": "done"}
        a = self.actions[self.i]
        self.i += 1
        return a


def zero_policy(state: dict, task: dict) -> dict:
    """Do nothing.  Every task should fail against this baseline."""
    return {"op": "done"}


def scripted_for(task: Task | dict) -> ScriptedPolicy:
    d = task.to_dict() if isinstance(task, Task) else task
    return ScriptedPolicy(d.get("demo_plan") or [])


def simple_heuristic(state: dict, task: dict) -> dict:
    """A deliberately dumb keyword baseline, good enough to show the runner.

    This is **not** a model; it exists so the seed benchmark has a non-oracle
    baseline that fails on purpose in readable ways.
    """
    text = task.get("instruction", "").lower()
    elements = state.get("elements", [])
    if "open notes" in text or "notes" in text and "open" in text:
        return {"op": "open_app", "app": "notes"}
    if "docs" in text:
        for e in elements:
            if e.get("role") == "link" and e.get("label", "").lower() == "docs":
                return {"op": "click", "element_id": e["id"]}
    if "scroll" in text:
        return {"op": "scroll", "direction": "down", "amount": 3}
    if "left" in text:
        return {"op": "set_window", "where": "left"}
    if "search" in text:
        for e in elements:
            if e.get("role") == "textbox" and e.get("label", "").lower() == "search":
                return {"op": "click", "element_id": e["id"]}
    if "hello world" in text:
        return {"op": "type", "text": "hello world"}
    return {"op": "done"}


__all__ = ["ScriptedPolicy", "zero_policy", "scripted_for", "simple_heuristic"]
