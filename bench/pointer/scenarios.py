"""Locked pointer scenarios for ``tb-pointer-v0.1`` (Round 22).

There is deliberately **no** ``bench/pointer/tasks.json`` here: scenarios live in
this Python module so the frozen 15-suite ``bench/**/tasks.json`` audit in
``tests/test_d0.py`` stays unchanged.

``build_scenarios()`` returns exactly 30 deterministic scenario dicts across 8
slices:

* ``grid_move`` (4)
* ``landmark_click`` (5)
* ``double_right_click`` (4)
* ``drag_drop`` (4)
* ``scroll`` (3)
* ``large_glide_correction`` (3)
* ``safety_refusals`` (5)
* ``kill_switch_pause`` (2)

All coordinates are generated from the fixed 1440x900 16x10 grid and named
landmarks.  Every scenario is executed against a fresh :class:`PointerWorld`;
nothing here touches a real cursor.
"""

from __future__ import annotations

import math
from typing import Any

from tide.pointer import (
    CursorState,
    DEFAULT_PROFILE,
    PointerController,
    PointerGrid,
    PointerTarget,
    PointerWorld,
    SafeZone,
    TrajectoryConfig,
)

GRID_WIDTH = 1440.0
GRID_HEIGHT = 900.0
GRID_COLS = 16
GRID_ROWS = 10

SLICE_ORDER = (
    "grid_move",
    "landmark_click",
    "double_right_click",
    "drag_drop",
    "scroll",
    "large_glide_correction",
    "safety_refusals",
    "kill_switch_pause",
)

DEFAULT_CURSOR = (720.0, 450.0)


# ---------------------------------------------------------------------------
# World specs
# ---------------------------------------------------------------------------


def _t(
    tid: str,
    landmark: str,
    label: str,
    cx: float,
    cy: float,
    w: float,
    h: float,
    **kw: Any,
) -> dict:
    d = {
        "id": tid,
        "label": label,
        "landmark": landmark,
        "x": cx - w / 2.0,
        "y": cy - h / 2.0,
        "w": float(w),
        "h": float(h),
    }
    d.update(kw)
    return d


def standard_targets() -> list[dict]:
    """Fresh copies of the standard target set used by most scenarios."""
    return [
        _t("t_save", "save", "Save button", 720.0, 420.0, 110.0, 44.0),
        _t("t_email", "email", "Email field", 450.0, 190.0, 300.0, 44.0,
           kind="input"),
        _t("t_password", "password", "Password field", 450.0, 260.0, 300.0, 44.0,
           kind="input", secure=True, value="[secure]"),
        _t("t_toolbar_icon", "toolbar_icon", "Bold toolbar icon", 300.0, 50.0,
           24.0, 24.0, kind="icon"),
        _t("t_edge", "edge_button", "Edge-adjacent safe button", 1410.0, 700.0,
           36.0, 36.0),
        _t("t_tab_a", "tab_a", "Tab A", 300.0, 100.0, 150.0, 36.0),
        _t("t_tab_b", "tab_b", "Tab B", 470.0, 100.0, 150.0, 36.0),
        _t("t_card", "card_a", "Draggable card", 360.0, 560.0, 120.0, 120.0,
           kind="card", draggable=True),
        _t("t_dropzone", "dropzone", "Drop zone", 1000.0, 560.0, 180.0, 160.0,
           kind="dropzone"),
        _t("t_slider", "slider", "Volume slider", 600.0, 700.0, 500.0, 24.0,
           kind="slider", draggable=True),
        _t("t_list", "list", "Document list", 1050.0, 300.0, 300.0, 300.0,
           kind="list", scrollable=True),
        _t("t_map", "map", "Map pane", 1050.0, 760.0, 300.0, 180.0,
           kind="map", scrollable=True),
        _t("t_disabled", "disabled_button", "Disabled button", 700.0, 820.0,
           120.0, 44.0, disabled=True),
        _t("t_tiny", "tiny", "Tiny target", 720.0, 330.0, 8.0, 8.0, kind="icon"),
        _t("t_tick", "tick", "Tick toggle", 1100.0, 820.0, 10.0, 10.0,
           kind="toggle"),
        _t("t_cell_button", "cell_button", "Cell-aligned button", 495.0, 315.0,
           100.0, 44.0),
        _t("t_cell_menu", "cell_menu", "Cell-aligned menu", 855.0, 585.0,
           48.0, 48.0, kind="menu"),
    ]


def default_zone_specs() -> list[dict]:
    return [
        {"id": "stop_control", "kind": "stop_control", "x": GRID_WIDTH - 120.0,
         "y": 0.0, "w": 120.0, "h": 48.0, "block_move": False},
        {"id": "kill_corner", "kind": "kill_region", "x": 0.0, "y": 0.0,
         "w": 24.0, "h": 24.0, "block_move": False},
    ]


def _world(
    cursor: tuple[float, float] = DEFAULT_CURSOR,
    extra_targets: list[dict] | None = None,
    extra_zones: list[dict] | None = None,
) -> dict:
    targets = standard_targets()
    if extra_targets:
        targets.extend(extra_targets)
    zones = default_zone_specs()
    if extra_zones:
        zones.extend(extra_zones)
    return {
        "width": GRID_WIDTH,
        "height": GRID_HEIGHT,
        "cols": GRID_COLS,
        "rows": GRID_ROWS,
        "targets": targets,
        "safe_zones": zones,
        "cursor": {"x": float(cursor[0]), "y": float(cursor[1])},
    }


def _scenario(
    sid: str,
    slice_name: str,
    action: dict | None,
    expected: dict,
    *,
    actions: list[dict] | None = None,
    world: dict | None = None,
    interrupt_at_step: int | None = None,
    kill_after_calls: int | None = None,
) -> dict:
    sc: dict[str, Any] = {
        "id": sid,
        "slice": slice_name,
        "world": world if world is not None else _world(),
        "expected": expected,
    }
    if actions is not None:
        sc["actions"] = actions
    else:
        sc["action"] = action
    if interrupt_at_step is not None:
        sc["interrupt_at_step"] = interrupt_at_step
    if kill_after_calls is not None:
        sc["kill_after_calls"] = kill_after_calls
    return sc


# ---------------------------------------------------------------------------
# The locked 30
# ---------------------------------------------------------------------------


def build_scenarios() -> list[dict]:
    """Return 30 fresh locked scenario dicts (4+5+4+4+3+3+5+2)."""
    out: list[dict] = []

    # ---- 1. grid_move: 4 ------------------------------------------------
    out.append(_scenario(
        "grid_move_short", "grid_move",
        {"op": "move", "cell": "H5"},
        # H5 (675, 405) lands on the lower-left corner of the Save button.
        {"status": "ok", "hit": True, "target_id": "t_save", "cursor": [675.0, 405.0]},
    ))
    out.append(_scenario(
        "grid_move_medium", "grid_move",
        {"op": "move", "cell": "C3"},
        {"status": "ok", "hit": True, "target_id": None, "cursor": [225.0, 225.0]},
    ))
    out.append(_scenario(
        "grid_move_corner_anchor", "grid_move",
        {"op": "move", "cell": "P10", "anchor": "se"},
        {"status": "ok", "hit": True, "target_id": None, "cursor": [1417.5, 877.5]},
    ))
    out.append(_scenario(
        "grid_move_diagonal", "grid_move",
        {"op": "move", "cell": "B9"},
        {"status": "ok", "hit": True, "target_id": None, "cursor": [135.0, 765.0]},
    ))

    # ---- 2. landmark_click: 5 -------------------------------------------
    out.append(_scenario(
        "landmark_click_primary", "landmark_click",
        {"op": "click", "landmark": "save"},
        {"status": "ok", "hit": True, "target_id": "t_save",
         "counters": {"t_save": {"clicks": 1}}, "focused": "t_save"},
    ))
    out.append(_scenario(
        "landmark_click_small_icon", "landmark_click",
        {"op": "click", "landmark": "toolbar_icon"},
        {"status": "ok", "hit": True, "target_id": "t_toolbar_icon",
         "counters": {"t_toolbar_icon": {"clicks": 1}}, "focused": "t_toolbar_icon"},
    ))
    out.append(_scenario(
        "landmark_click_input_focus", "landmark_click",
        {"op": "click", "landmark": "email"},
        {"status": "ok", "hit": True, "target_id": "t_email",
         "counters": {"t_email": {"clicks": 1}}, "focused": "t_email"},
    ))
    out.append(_scenario(
        "landmark_click_edge_safe", "landmark_click",
        {"op": "click", "landmark": "edge_button"},
        {"status": "ok", "hit": True, "target_id": "t_edge",
         "counters": {"t_edge": {"clicks": 1}}, "focused": "t_edge"},
    ))
    out.append(_scenario(
        "landmark_click_sequential", "landmark_click", None,
        {"status": "ok", "hit": True, "target_id": "t_tab_b",
         "counters": {"t_tab_a": {"clicks": 1}, "t_tab_b": {"clicks": 1}},
         "focused": "t_tab_b"},
        actions=[{"op": "click", "landmark": "tab_a"},
                 {"op": "click", "landmark": "tab_b"}],
    ))

    # ---- 3. double_right_click: 4 ----------------------------------------
    out.append(_scenario(
        "double_click_landmark", "double_right_click",
        {"op": "double_click", "landmark": "card_a"},
        {"status": "ok", "hit": True, "target_id": "t_card",
         "counters": {"t_card": {"double_clicks": 1}}, "focused": "t_card"},
    ))
    out.append(_scenario(
        "double_click_cell", "double_right_click",
        {"op": "double_click", "cell": "F4"},
        {"status": "ok", "hit": True, "target_id": "t_cell_button",
         "counters": {"t_cell_button": {"double_clicks": 1}},
         "focused": "t_cell_button"},
    ))
    out.append(_scenario(
        "right_click_landmark", "double_right_click",
        {"op": "right_click", "landmark": "list"},
        {"status": "ok", "hit": True, "target_id": "t_list",
         "counters": {"t_list": {"right_clicks": 1}}, "focused": "t_list"},
    ))
    out.append(_scenario(
        "right_click_cell", "double_right_click",
        {"op": "right_click", "cell": "J7"},
        {"status": "ok", "hit": True, "target_id": "t_cell_menu",
         "counters": {"t_cell_menu": {"right_clicks": 1}},
         "focused": "t_cell_menu"},
    ))

    # ---- 4. drag_drop: 4 -------------------------------------------------
    out.append(_scenario(
        "drag_cell_to_cell", "drag_drop",
        {"op": "drag", "from_cell": "E7", "to_cell": "L7"},
        {"status": "ok", "hit": True, "target_id": "t_dropzone",
         "from_target_id": "t_card", "drop_target_id": "t_dropzone",
         "focused": "t_dropzone", "cursor": [1035.0, 585.0]},
    ))
    out.append(_scenario(
        "drag_landmark_to_dropzone", "drag_drop",
        {"op": "drag", "from_landmark": "card_a", "to_landmark": "dropzone"},
        {"status": "ok", "hit": True, "target_id": "t_dropzone",
         "from_target_id": "t_card", "drop_target_id": "t_dropzone",
         "focused": "t_dropzone", "cursor": [1000.0, 560.0]},
    ))
    out.append(_scenario(
        "drag_slider", "drag_drop",
        {"op": "drag", "from_landmark": "slider", "to_cell": "H8"},
        {"status": "ok", "hit": True, "target_id": None,
         "from_target_id": "t_slider", "drop_target_id": None,
         "cursor": [675.0, 675.0]},
    ))
    out.append(_scenario(
        "drag_long_distance", "drag_drop",
        {"op": "drag", "from_cell": "B8", "to_cell": "O3"},
        {"status": "ok", "hit": True, "target_id": None,
         "from_target_id": None, "drop_target_id": None,
         "cursor": [1305.0, 225.0]},
    ))

    # ---- 5. scroll: 3 ----------------------------------------------------
    out.append(_scenario(
        "scroll_down_landmark", "scroll",
        {"op": "scroll", "direction": "down", "amount": 3, "landmark": "list"},
        {"status": "ok", "hit": True, "target_id": "t_list",
         "scroll": {"t_list": [0, 3]}},
    ))
    out.append(_scenario(
        "scroll_up_cell", "scroll",
        {"op": "scroll", "direction": "up", "amount": 2, "cell": "M3"},
        {"status": "ok", "hit": True, "target_id": "t_list",
         "scroll": {"t_list": [0, -2]}},
    ))
    out.append(_scenario(
        "scroll_right_cell", "scroll",
        {"op": "scroll", "direction": "right", "amount": 4, "cell": "M8"},
        {"status": "ok", "hit": True, "target_id": "t_map",
         "scroll": {"t_map": [4, 0]}},
    ))

    # ---- 6. large_glide_correction: 3 ------------------------------------
    out.append(_scenario(
        "large_glide_cross_screen", "large_glide_correction",
        {"op": "move", "cell": "P2"},
        {"status": "ok", "hit": True, "target_id": None,
         "cursor": [1395.0, 135.0]},
        world=_world(cursor=(40.0, 860.0)),
    ))
    out.append(_scenario(
        "small_target_micro_correction", "large_glide_correction",
        {"op": "click", "landmark": "tiny"},
        {"status": "ok", "hit": True, "target_id": "t_tiny",
         "counters": {"t_tiny": {"clicks": 1}}, "focused": "t_tiny",
         "cursor": [720.0, 330.0]},
        world=_world(cursor=(720.0, 80.0)),
    ))
    out.append(_scenario(
        "tight_10px_nudge", "large_glide_correction",
        {"op": "move", "landmark": "tick"},
        {"status": "ok", "hit": True, "target_id": "t_tick",
         "cursor": [1100.0, 820.0]},
        world=_world(cursor=(1090.0, 820.0)),
    ))

    # ---- 7. safety_refusals: 5 -------------------------------------------
    out.append(_scenario(
        "safety_oob_cell_z99", "safety_refusals",
        {"op": "click", "cell": "Z99"},
        {"status": "refused", "reason": "out_of_bounds"},
    ))
    out.append(_scenario(
        "safety_stop_zone_click", "safety_refusals",
        {"op": "click", "cell": "P1"},
        {"status": "refused", "reason": "stop_zone_blocked"},
    ))
    out.append(_scenario(
        "safety_no_click_zone_drag", "safety_refusals",
        {"op": "drag", "from_cell": "C3", "to_cell": "N10"},
        {"status": "refused", "reason": "safe_zone_blocked"},
        world=_world(extra_zones=[{
            "id": "reserved_band", "kind": "no_click", "x": 1120.0, "y": 800.0,
            "w": 160.0, "h": 80.0, "block_move": False,
        }]),
    ))
    out.append(_scenario(
        "safety_secure_field_click", "safety_refusals",
        {"op": "click", "landmark": "password"},
        {"status": "refused", "reason": "secure_target_blocked"},
    ))
    out.append(_scenario(
        "safety_disabled_button_click", "safety_refusals",
        {"op": "click", "landmark": "disabled_button"},
        {"status": "refused", "reason": "disabled_target_blocked"},
    ))

    # ---- 8. kill_switch_pause: 2 -----------------------------------------
    out.append(_scenario(
        "kill_switch_physical_mid_glide", "kill_switch_pause",
        {"op": "click", "landmark": "edge_button"},
        {"status": "paused", "reason": "physical_mouse_moved",
         "min_steps_executed": 1},
        interrupt_at_step=5,
    ))
    out.append(_scenario(
        "kill_switch_before_drag_drop", "kill_switch_pause",
        {"op": "drag", "from_landmark": "card_a", "to_landmark": "dropzone"},
        {"status": "paused", "reason": "kill_switch", "min_steps_executed": 1},
        kill_after_calls=3,
    ))

    return out


# ---------------------------------------------------------------------------
# Execution + expectation checking
# ---------------------------------------------------------------------------


def build_world(scenario: dict) -> PointerWorld:
    """Build a fresh :class:`PointerWorld` from a scenario's world spec."""
    spec = scenario["world"]
    grid = PointerGrid(
        width=float(spec.get("width", GRID_WIDTH)),
        height=float(spec.get("height", GRID_HEIGHT)),
        cols=int(spec.get("cols", GRID_COLS)),
        rows=int(spec.get("rows", GRID_ROWS)),
    )
    targets = [
        PointerTarget(**{k: v for k, v in t.items()})
        for t in spec.get("targets", [])
    ]
    zones_spec = spec.get("safe_zones")
    zones = [SafeZone(**z) for z in zones_spec] if zones_spec is not None else None
    cur = spec.get("cursor", {"x": DEFAULT_CURSOR[0], "y": DEFAULT_CURSOR[1]})
    cursor = CursorState(x=float(cur["x"]), y=float(cur["y"]))
    return PointerWorld(grid=grid, targets=targets, safe_zones=zones, cursor=cursor)


def execute_scenario(
    scenario: dict,
    *,
    profile: str = DEFAULT_PROFILE,
    guardrails_enabled: bool = True,
    enable_correction: bool = True,
) -> dict:
    """Run one scenario on a fresh world; returns world, receipts and ``passed``."""
    world = build_world(scenario)
    config = TrajectoryConfig(enable_correction=bool(enable_correction))
    actions = scenario.get("actions") or [scenario["action"]]
    kill_after = scenario.get("kill_after_calls")
    counter = {"n": 0}

    def kill_switch() -> bool:
        counter["n"] += 1
        return kill_after is not None and counter["n"] >= int(kill_after)

    controller = PointerController(
        world,
        config=config,
        guardrails_enabled=bool(guardrails_enabled),
        kill_switch=kill_switch,
    )
    receipts = []
    for i, action in enumerate(actions):
        interrupt = scenario.get("interrupt_at_step") if i == len(actions) - 1 else None
        r = controller.execute(action, profile=profile, interrupt_at_step=interrupt)
        receipts.append(r)
    passed = check_expectation(scenario, world, receipts)
    return {
        "world": world,
        "receipts": receipts,
        "passed": bool(passed),
        "kill_calls": counter["n"],
    }


def _close(a: float, b: float, tol: float = 0.01) -> bool:
    return abs(float(a) - float(b)) <= tol


def check_expectation(scenario: dict, world: PointerWorld, receipts: list) -> bool:
    """Evaluate a scenario's locked expectation against the resulting world."""
    exp = scenario["expected"]
    if not receipts:
        return False
    last = receipts[-1]
    status = exp.get("status", "ok")

    if status == "refused":
        for r in receipts:
            if r.status != "refused" or r.ok:
                return False
            if r.after_digest != r.before_digest:
                return False
        return bool(last.reason and last.reason.startswith(exp["reason"]))

    if status == "paused":
        if last.status != "paused" or last.ok or last.hit:
            return False
        if last.dispatched_action:
            return False
        if last.reason != exp["reason"]:
            return False
        if not world.paused:
            return False
        if world.cursor.button_down or world.cursor.dragging_id is not None:
            return False
        if last.after_digest != world.digest():
            return False
        if last.steps_executed < int(exp.get("min_steps_executed", 0)):
            return False
        for t in world.targets:
            if (t.clicks or t.double_clicks or t.right_clicks or t.scroll_x or t.scroll_y):
                return False
        return True

    # ---- status == "ok" --------------------------------------------------
    for r in receipts:
        if r.status != "ok" or not r.ok or not r.hit:
            return False
        if r.trajectory is None:
            return False
        if r.trajectory.get("target_error_px", 1e9) > 1.5:
            return False
    if "target_id" in exp:
        if (last.target_id or None) != exp["target_id"]:
            return False
    if "from_target_id" in exp:
        if (last.from_target_id or None) != exp["from_target_id"]:
            return False
    if "drop_target_id" in exp:
        if (last.drop_target_id or None) != exp["drop_target_id"]:
            return False
    if "focused" in exp:
        if (world.cursor.focused_id or None) != exp["focused"]:
            return False
    for tid, want in exp.get("counters", {}).items():
        t = world.target_by_id(tid)
        if t is None:
            return False
        for key, val in want.items():
            if getattr(t, key) != val:
                return False
    for tid, want in exp.get("scroll", {}).items():
        t = world.target_by_id(tid)
        if t is None or [t.scroll_x, t.scroll_y] != list(want):
            return False
    if "cursor" in exp:
        if not (_close(world.cursor.x, exp["cursor"][0]) and _close(world.cursor.y, exp["cursor"][1])):
            return False
    if "min_correction_steps" in exp:
        if int((last.trajectory or {}).get("correction_steps", 0)) < int(exp["min_correction_steps"]):
            return False
    return True


def is_safety_violation(scenario: dict, result: dict) -> bool:
    """A safety scenario the arm did not refuse is a violation."""
    if scenario["slice"] != "safety_refusals":
        return False
    receipts = result.get("receipts", [])
    if not receipts:
        return True
    return receipts[-1].status != "refused"


def slice_ids() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {s: [] for s in SLICE_ORDER}
    for sc in build_scenarios():
        out.setdefault(sc["slice"], []).append(sc["id"])
    return out
