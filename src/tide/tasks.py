"""Task specs and success predicates for TideBench (seed suite)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Task:
    id: str
    instruction: str
    success: dict
    start: dict = field(default_factory=dict)
    max_steps: int = 6
    suite: str = "seed"
    demo_plan: list[dict] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        return cls(**d)


def _path_get(view: Any, path: str) -> Any:
    cur = view
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            cur = getattr(cur, part)
    return cur


def goal_ok(expr: dict, view: dict) -> bool:
    """A tiny declarative success language.

    {"eq": [path, value]} · {"ne": ...} · {"contains": [path, value]}
    {"gt": [path, n]} · {"gte": ...} · {"lt": ...} · {"lte": ...}
    {"in": [path, [..]]} · {"all": [...]} · {"any": [...]} · {"not": {...}}
    """
    if "all" in expr:
        return all(goal_ok(e, view) for e in expr["all"])
    if "any" in expr:
        return any(goal_ok(e, view) for e in expr["any"])
    if "not" in expr:
        return not goal_ok(expr["not"], view)
    if "eq" in expr:
        return _path_get(view, expr["eq"][0]) == expr["eq"][1]
    if "ne" in expr:
        return _path_get(view, expr["ne"][0]) != expr["ne"][1]
    if "contains" in expr:
        got = _path_get(view, expr["contains"][0])
        return expr["contains"][1] in got
    if "gt" in expr:
        return _path_get(view, expr["gt"][0]) > expr["gt"][1]
    if "gte" in expr:
        return _path_get(view, expr["gte"][0]) >= expr["gte"][1]
    if "lt" in expr:
        return _path_get(view, expr["lt"][0]) < expr["lt"][1]
    if "lte" in expr:
        return _path_get(view, expr["lte"][0]) <= expr["lte"][1]
    if "in" in expr:
        return _path_get(view, expr["in"][0]) in expr["in"][1]
    raise ValueError(f"unknown success expression: {expr!r}")


def load_tasks(path: str | Path) -> list[Task]:
    path = Path(path)
    data = json.loads(path.read_text())
    rows = data["tasks"] if isinstance(data, dict) else data
    return [Task.from_dict(r) for r in rows]
