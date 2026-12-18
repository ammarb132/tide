#!/usr/bin/env python3
"""Show the DAG scheduler: a 2-launch + tile plan runs its launches in parallel.

    PYTHONPATH=src python3 examples/schedule_demo.py
"""
from __future__ import annotations

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.schedule import Node, run_plan  # noqa: E402


def fake_executor(action):
    """Pretend the app launch takes 250 ms and the tile 50 ms."""
    if action["op"] == "open_app":
        time.sleep(0.25)
        return {"ok": True, "verified": True, "effect": "launched " + action["app"]}
    time.sleep(0.05)
    return {"ok": True, "verified": True, "effect": "tiled"}


def main() -> int:
    plan = [
        Node("launch-chrome", {"op": "open_app", "app": "chrome"}, key="chrome"),
        Node("launch-notes", {"op": "open_app", "app": "notes"}, key="notes"),
        Node("tile", {"op": "set_window", "where": "left"}, deps=("launch-chrome", "launch-notes")),
    ]
    report = run_plan(plan, fake_executor, max_parallel=8)
    print(report.to_dict())
    print(f"\nwall {report.wall_ms:.0f} ms vs serial {report.serial_ms:.0f} ms "
          f"→ speedup {report.speedup:.2f}×")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
