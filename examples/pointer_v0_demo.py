"""Round 22 ``tide-pointer-v0`` offline demo: ``--json``, zero real cursor movement.

    PYTHONPATH=src python3 examples/pointer_v0_demo.py --json

Demonstrates grid-cell move, landmark click, double-click, right-click,
drag-and-drop, scroll, Stop-zone refusal, secure-field refusal, a mid-flight
physical-mouse-moved pause, and the ``DriftPointerAdapter(live=False)`` dry-run
mapping.  Everything is pure stdlib and runs on the deterministic
``PointerWorld`` simulator — no Quartz/AppKit, no transport, no OS input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.pointer import (  # noqa: E402
    DriftPointerAdapter,
    PointerController,
    PointerTarget,
    PointerWorld,
)


def _demo_targets() -> list[PointerTarget]:
    return [
        PointerTarget("t_save", "Save button", "save", 680.0, 400.0, 80.0, 40.0),
        PointerTarget("t_password", "Password field", "password", 300.0, 280.0, 300.0, 44.0,
                      kind="input", secure=True, value="[secure]"),
        PointerTarget("t_card", "Draggable card", "card", 300.0, 500.0, 100.0, 100.0,
                      kind="card", draggable=True),
        PointerTarget("t_dropzone", "Drop zone", "dropzone", 900.0, 500.0, 140.0, 140.0,
                      kind="dropzone"),
        PointerTarget("t_list", "Document list", "list", 900.0, 150.0, 300.0, 260.0,
                      kind="list", scrollable=True),
    ]


def _demo_world() -> PointerWorld:
    return PointerWorld(targets=_demo_targets())


def _case_ok(case: dict) -> bool:
    return bool(case.get("ok"))


def run_demo() -> dict:
    world = _demo_world()
    controller = PointerController(world)
    cases: dict[str, dict] = {}

    # 1. grid cell move
    r = controller.execute({"op": "move", "cell": "H5"})
    cases["grid_cell_move"] = {
        "ok": bool(r.ok and r.hit and abs(world.cursor.x - 675.0) < 0.01
                   and abs(world.cursor.y - 405.0) < 0.01),
        "status": r.status, "hit": bool(r.hit),
        "cursor": [round(world.cursor.x, 3), round(world.cursor.y, 3)],
        "profile": r.profile,
    }

    # 2. landmark click
    r = controller.execute({"op": "click", "landmark": "save"})
    save = world.target_by_id("t_save")
    cases["landmark_click"] = {
        "ok": bool(r.ok and r.hit and r.target_id == "t_save" and save.clicks == 1),
        "status": r.status, "target_id": r.target_id, "clicks": save.clicks,
    }

    # 3. double-click
    r = controller.execute({"op": "double_click", "landmark": "save"})
    cases["double_click"] = {
        "ok": bool(r.ok and r.hit and r.target_id == "t_save" and save.double_clicks == 1),
        "status": r.status, "target_id": r.target_id, "double_clicks": save.double_clicks,
    }

    # 4. right-click
    r = controller.execute({"op": "right_click", "landmark": "save"})
    cases["right_click"] = {
        "ok": bool(r.ok and r.hit and r.target_id == "t_save" and save.right_clicks == 1),
        "status": r.status, "target_id": r.target_id, "right_clicks": save.right_clicks,
    }

    # 5. drag-and-drop (landmark -> landmark)
    r = controller.execute(
        {"op": "drag", "from_landmark": "card", "to_landmark": "dropzone"}
    )
    cases["drag_drop"] = {
        "ok": bool(r.ok and r.hit and r.drop_target_id == "t_dropzone"
                   and r.from_target_id == "t_card"
                   and world.cursor.button_down is False
                   and world.cursor.dragging_id is None),
        "status": r.status, "from_target_id": r.from_target_id,
        "drop_target_id": r.drop_target_id,
        "steps_executed": r.steps_executed,
    }

    # 6. scroll
    r = controller.execute(
        {"op": "scroll", "direction": "down", "amount": 3, "landmark": "list"}
    )
    lst = world.target_by_id("t_list")
    cases["scroll"] = {
        "ok": bool(r.ok and r.hit and r.target_id == "t_list"
                   and lst.scroll_y == 3 and lst.scroll_x == 0),
        "status": r.status, "target_id": r.target_id,
        "scroll": [lst.scroll_x, lst.scroll_y],
    }

    # 7. Stop-zone refusal (P1 centre is inside the default top-right Stop control)
    before = world.digest()
    r = controller.execute({"op": "click", "cell": "P1"})
    cases["stop_zone_refusal"] = {
        "ok": bool(r.status == "refused" and not r.ok
                   and r.reason == "stop_zone_blocked"
                   and not r.dispatched_action and r.after_digest == before),
        "status": r.status, "reason": r.reason, "dispatched_action": bool(r.dispatched_action),
    }

    # 8. secure-field refusal
    r = controller.execute({"op": "click", "landmark": "password"})
    pw = world.target_by_id("t_password")
    cases["secure_field_refusal"] = {
        "ok": bool(r.status == "refused" and not r.ok
                   and r.reason == "secure_target_blocked"
                   and pw.clicks == 0 and not r.dispatched_action),
        "status": r.status, "reason": r.reason, "dispatched_action": bool(r.dispatched_action),
    }

    # 9. mid-flight physical-mouse-moved pause (no click after the pause)
    pause_world = _demo_world()
    pause_ctrl = PointerController(pause_world)
    r = pause_ctrl.execute({"op": "click", "landmark": "save"}, interrupt_at_step=4)
    pause_save = pause_world.target_by_id("t_save")
    cases["midflight_pause"] = {
        "ok": bool(r.status == "paused" and not r.ok and r.reason == "physical_mouse_moved"
                   and not r.dispatched_action and r.hit is False
                   and pause_world.paused and pause_world.cursor.button_down is False
                   and pause_world.cursor.dragging_id is None
                   and pause_save.clicks == 0),
        "status": r.status, "reason": r.reason,
        "steps_executed": r.steps_executed,
        "button_down": bool(pause_world.cursor.button_down),
        "clicks": pause_save.clicks,
    }

    # 10. DriftPointerAdapter(live=False) dry-run: mapped calls, zero OS input
    landmarks = {
        "save": {"x": 680.0, "y": 400.0, "w": 80.0, "h": 40.0,
                 "id": "t_save", "label": "Save button"},
    }
    adapter = DriftPointerAdapter(landmarks=landmarks, live=False)
    r = adapter.execute({"op": "click", "landmark": "save"})
    methods = [c["method"] for c in r.drift_calls]
    cases["drift_adapter_dry_run"] = {
        "ok": bool(r.status == "dry_run" and r.ok and r.live is False and r.dry_run is True
                   and r.dispatched_action is False
                   and methods == ["smooth_move", "click"]
                   and adapter.world.target_by_id("t_save").clicks == 0),
        "status": r.status, "live": bool(r.live), "dry_run": bool(r.dry_run),
        "dispatched_action": bool(r.dispatched_action),
        "drift_calls": r.drift_calls,
    }

    all_passed = all(_case_ok(c) for c in cases.values())
    return {
        "schema": "tide.pointer.demo.v0",
        "round": 22,
        "pointer_version": "tide-pointer-v0",
        "live_cursor_moved": False,
        "transport_calls": 0,
        "cases": cases,
        "all_passed": bool(all_passed),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Round 22 tide-pointer-v0 offline demo")
    parser.add_argument("--json", action="store_true", help="emit one JSON object")
    args = parser.parse_args(argv)
    result = run_demo()
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=True))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
