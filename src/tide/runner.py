"""Run a policy against TideSim tasks and summarise verified success."""

from __future__ import annotations

import time
from typing import Any, Callable

from .protocol import validate_action
from .sim import TideSim
from .tasks import Task, goal_ok

# A policy is a callable: (state_dict, task_dict) -> action dict.
Policy = Callable[[dict, dict], dict]


def run_task(task: Task, policy: Policy, *, sim: TideSim | None = None, max_steps: int | None = None) -> dict:
    sim = sim or TideSim(task.start)
    limit = task.max_steps if max_steps is None else max_steps
    steps: list[dict] = []
    stopped = "max_steps"

    for i in range(limit):
        state = sim.snapshot().to_dict()
        t0 = time.perf_counter()
        try:
            action = policy(state, task.to_dict())
        except Exception as e:  # a policy crash never breaks the run
            steps.append({"i": i, "action": None, "error": f"policy error: {type(e).__name__}: {e}"})
            stopped = "policy_error"
            break
        dt_ms = (time.perf_counter() - t0) * 1000.0
        errs = validate_action(action)
        if errs:
            steps.append({"i": i, "action": action, "error": "; ".join(errs), "policy_ms": round(dt_ms, 3)})
            stopped = "invalid_action"
            break
        outcome = sim.step(action)
        steps.append(
            {
                "i": i,
                "action": action,
                "ok": outcome.ok,
                "verified": outcome.verified,
                "effect": outcome.effect,
                "error": outcome.error,
                "state_hash": outcome.state_hash,
                "policy_ms": round(dt_ms, 3),
            }
        )
        if goal_ok(task.success, sim.goal_view()):
            stopped = "goal"
            break
        if action.get("op") in ("done", "ask"):
            stopped = action["op"]
            break

    success = goal_ok(task.success, sim.goal_view())
    return {
        "task_id": task.id,
        "suite": task.suite,
        "instruction": task.instruction,
        "success": success,
        "stopped": stopped,
        "steps": steps,
        "final": sim.goal_view(),
    }


def summarize(traces: list[dict]) -> dict:
    n = len(traces)
    done = sum(1 for t in traces if t["success"])
    verified_steps = sum(1 for t in traces for s in t["steps"] if s.get("verified"))
    total_steps = sum(len(t["steps"]) for t in traces)
    return {
        "n": n,
        "success": done,
        "success_pct": round(100.0 * done / n, 1) if n else 0.0,
        "verified_steps": verified_steps,
        "total_steps": total_steps,
        "mean_steps": round(total_steps / n, 2) if n else 0.0,
    }


__all__ = ["Policy", "run_task", "summarize"]
