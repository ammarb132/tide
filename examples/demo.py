#!/usr/bin/env python3
"""Run the Tide seed suite: scripted (oracle-ish) vs zero heuristic vs dumb keyword.

    python examples/demo.py
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.policies import scripted_for, simple_heuristic, zero_policy  # noqa: E402
from tide.runner import run_task, summarize  # noqa: E402
from tide.tasks import load_tasks  # noqa: E402


def main() -> int:
    tasks = load_tasks(ROOT / "bench" / "tasks.json")
    print(f"Tide seed suite · {len(tasks)} tasks\n")

    for name, make in [
        ("scripted demo_plan", lambda t: scripted_for(t)),
        ("dumb keyword heuristic", lambda t: simple_heuristic),
        ("zero policy", lambda t: zero_policy),
    ]:
        traces = [run_task(t, make(t)) for t in tasks]
        s = summarize(traces)
        print(f"{name:24s}  success {s['success']}/{s['n']}  verified steps {s['verified_steps']}/{s['total_steps']}  mean steps {s['mean_steps']}")
        if name != "scripted demo_plan":
            for t in traces:
                if not t["success"]:
                    print(f"    ✗ {t['task_id']}: stopped={t['stopped']} final={json.dumps(t['final'], default=str)[:120]}")

    trace = run_task(tasks[1], scripted_for(tasks[1]))
    print("\nExample trace:", json.dumps(trace, indent=2)[:2200])
    (ROOT / "examples" / "last_trace.json").write_text(json.dumps(traces, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
