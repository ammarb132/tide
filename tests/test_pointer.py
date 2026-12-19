"""Round 22 ``tide-pointer-v0`` tests — pure stdlib, zero skips, zero OS input.

Run:

    PYTHONPATH=src:. python3 -m unittest tests.test_pointer -v

Everything here exercises the deterministic simulator, the strict validator,
the lazy double-opt-in Drift adapter (dry-run / fake transport only), the CLI
and the locked ``tb-pointer-v0.1`` artifacts.  No test moves the real cursor.
"""

from __future__ import annotations

import ast
import dataclasses
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tide  # noqa: E402
import tide.pointer as tp  # noqa: E402
from tide.pointer import (  # noqa: E402
    CursorState,
    DriftPointerAdapter,
    PointerController,
    PointerGrid,
    PointerReceipt,
    PointerTarget,
    PointerTrajectory,
    PointerWorld,
    SafeZone,
    TrajectoryConfig,
    check_pointer_guardrails,
    plan_trajectory,
    probe_pointer,
    validate_pointer_action,
)
from tide.protocol import ACTION_SCHEMA, OPS as PROTOCOL_OPS, validate_action  # noqa: E402


def _world(**kw) -> PointerWorld:
    """Small world: normal button, secure field, disabled button, card, dropzone."""
    targets = [
        PointerTarget("t_save", "Save", "save", 665.0, 398.0, 110.0, 44.0),
        PointerTarget("t_password", "Password", "password", 300.0, 250.0, 300.0, 44.0,
                      secure=True, value="[secure]"),
        PointerTarget("t_disabled", "Disabled", "disabled", 700.0, 800.0, 120.0, 44.0,
                      disabled=True),
        PointerTarget("t_card", "Card", "card", 300.0, 500.0, 120.0, 120.0,
                      draggable=True),
        PointerTarget("t_drop", "Drop", "drop", 900.0, 500.0, 160.0, 160.0),
        PointerTarget("t_list", "List", "list", 900.0, 150.0, 300.0, 300.0,
                      scrollable=True),
    ]
    return PointerWorld(targets=targets, **kw)


def _run_cli(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
    return subprocess.run(
        [sys.executable, "-m", "tide.pointer", *args],
        cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, timeout=timeout,
    )


# ---------------------------------------------------------------------------
# 1. protocol.py preservation
# ---------------------------------------------------------------------------


class TestProtocolUnchanged(unittest.TestCase):
    def test_action_schema_and_ops_unchanged(self):
        self.assertEqual(ACTION_SCHEMA, "tide.action.v0")
        self.assertEqual(
            PROTOCOL_OPS,
            ("click", "type", "press", "open_app", "focus_window", "scroll",
             "set_window", "wait", "ask", "undo", "done"),
        )
        for pointer_only in ("move", "double_click", "right_click", "drag"):
            self.assertNotIn(pointer_only, PROTOCOL_OPS)

    def test_validate_action_still_rejects_raw_x_y(self):
        errs = validate_action({"op": "click", "x": 10, "y": 20})
        self.assertTrue(errs)
        self.assertIn("raw coordinates are not allowed; use an element_id from the snapshot", errs[0])
        for bad in ({"op": "click", "x": 1}, {"op": "click", "y": 2},
                    {"op": "click", "x": 1, "y": 2}):
            self.assertTrue(validate_action(bad), bad)
        self.assertEqual(validate_action({"op": "click", "element_id": "e1"}), [])

    def test_protocol_source_keeps_raw_coordinate_refusal(self):
        src = (ROOT / "src" / "tide" / "protocol.py").read_text(encoding="utf-8")
        self.assertIn("raw coordinates are not allowed; use an element_id from the snapshot", src)
        self.assertIn('"x" in obj or "y" in obj', src)


# ---------------------------------------------------------------------------
# 2. Constants, schemas, lazy exports
# ---------------------------------------------------------------------------


class TestConstantsAndExports(unittest.TestCase):
    def test_schema_constants(self):
        self.assertEqual(tp.POINTER_ACTION_SCHEMA, "tide.pointer.action.v0")
        self.assertEqual(tp.POINTER_WORLD_SCHEMA, "tide.pointer.world.v0")
        self.assertEqual(tp.POINTER_RECEIPT_SCHEMA, "tide.pointer.receipt.v0")
        self.assertEqual(tp.POINTER_TRAJECTORY_SCHEMA, "tide.pointer.trajectory.v0")
        self.assertEqual(tp.POINTER_PROBE_SCHEMA, "tide.pointer.probe.v0")
        self.assertEqual(
            tp.POINTER_OPS,
            ("move", "click", "double_click", "right_click", "drag", "scroll"),
        )
        self.assertEqual(
            tp.POINTER_PROFILES,
            ("smooth_ease_out", "min_jerk", "linear", "teleport", "overshoot_ablation"),
        )
        self.assertEqual(tp.POINTER_ANCHORS, ("center", "nw", "ne", "sw", "se"))
        self.assertEqual(tp.SCROLL_DIRECTIONS, ("up", "down", "left", "right"))
        self.assertEqual(
            tp.FORBIDDEN_COORD_KEYS,
            frozenset({
                "x", "y", "px", "py", "dx", "dy", "start_x", "start_y", "end_x",
                "end_y", "from_x", "from_y", "to_x", "to_y", "coords", "coordinates",
                "point", "screen_x", "screen_y",
            }),
        )

    def test_lazy_exports(self):
        names = (
            "POINTER_ACTION_SCHEMA", "POINTER_WORLD_SCHEMA", "POINTER_RECEIPT_SCHEMA",
            "POINTER_TRAJECTORY_SCHEMA", "POINTER_OPS", "POINTER_PROFILES",
            "PointerGrid", "SafeZone", "PointerTarget", "CursorState", "PointerWorld",
            "TrajectoryConfig", "PointerTrajectory", "PointerReceipt",
            "PointerController", "DriftPointerAdapter", "validate_pointer_action",
            "check_pointer_guardrails", "plan_trajectory", "probe_pointer",
        )
        for name in names:
            self.assertTrue(hasattr(tide, name), name)
            self.assertIn(name, tide.__all__, name)
            self.assertIs(getattr(tide, name), getattr(tp, name), name)

    def test_conductor_probe_carries_read_only_pointer_key(self):
        from tide.conductor import probe_conductor

        p = probe_conductor()
        self.assertIn("pointer", p)
        self.assertEqual(p["pointer"]["schema"], "tide.pointer.probe.v0")
        self.assertFalse(p["pointer"].get("instantiated", True))
        self.assertFalse(p["pointer"].get("input_sent", True))
        json.dumps(p)


# ---------------------------------------------------------------------------
# 3. PointerGrid
# ---------------------------------------------------------------------------


class TestPointerGrid(unittest.TestCase):
    def test_defaults_and_cells(self):
        g = PointerGrid()
        self.assertEqual((g.width, g.height, g.cols, g.rows), (1440.0, 900.0, 16, 10))
        self.assertEqual(g.parse_cell("A1"), (0, 0))
        self.assertEqual(g.parse_cell("P10"), (15, 9))
        self.assertEqual(g.parse_cell("h5"), (7, 4))
        self.assertEqual(g.parse_cell(" h5 "), (7, 4))
        cells = g.all_cells()
        self.assertEqual(len(cells), 160)
        self.assertEqual(cells[0], "A1")
        self.assertEqual(cells[-1], "P10")
        self.assertEqual(g.cell_id(7, 4), "H5")

    def test_bad_cells_raise(self):
        g = PointerGrid()
        for bad in ("A0", "Q1", "A11", "Z99", "AA1", "", "  ", "123", "A", "A-1", 123, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                g.parse_cell(bad)  # type: ignore[arg-type]

    def test_cell_rect_and_anchors(self):
        g = PointerGrid()
        self.assertEqual(g.cell_rect("A1"), (0.0, 0.0, 90.0, 90.0))
        self.assertEqual(g.cell_rect("P10"), (1350.0, 810.0, 90.0, 90.0))
        self.assertEqual(g.cell_point("H5"), (675.0, 405.0))
        x0, y0, w, h = g.cell_rect("H5")
        self.assertEqual(g.cell_point("H5", "nw"), (x0 + 0.25 * w, y0 + 0.25 * h))
        self.assertEqual(g.cell_point("H5", "ne"), (x0 + 0.75 * w, y0 + 0.25 * h))
        self.assertEqual(g.cell_point("H5", "sw"), (x0 + 0.25 * w, y0 + 0.75 * h))
        self.assertEqual(g.cell_point("H5", "se"), (x0 + 0.75 * w, y0 + 0.75 * h))
        with self.assertRaises(ValueError):
            g.cell_point("H5", "middle")

    def test_point_to_cell_roundtrip_and_bounds(self):
        g = PointerGrid()
        for cell in g.all_cells():
            x, y = g.cell_point(cell)
            self.assertEqual(g.point_to_cell(x, y), cell)
        self.assertIsNone(g.point_to_cell(-0.1, 5))
        self.assertIsNone(g.point_to_cell(5, 900.1))
        self.assertIsNone(g.point_to_cell(float("nan"), 5))
        self.assertEqual(g.point_to_cell(1440.0, 900.0), "P10")
        self.assertTrue(g.in_bounds(0, 0))
        self.assertTrue(g.in_bounds(1440.0, 900.0))
        self.assertFalse(g.in_bounds(-1, 0))
        self.assertFalse(g.in_bounds(1441, 0))
        self.assertFalse(g.in_bounds(0, float("inf")))

    def test_grid_validation(self):
        with self.assertRaises(ValueError):
            PointerGrid(cols=27)
        with self.assertRaises(ValueError):
            PointerGrid(rows=0)
        with self.assertRaises(ValueError):
            PointerGrid(width=0)


# ---------------------------------------------------------------------------
# 4. validate_pointer_action
# ---------------------------------------------------------------------------


class TestValidator(unittest.TestCase):
    VALID = (
        {"op": "move", "cell": "H5"},
        {"op": "move", "landmark": "save", "anchor": "nw"},
        {"op": "click", "cell": "H5", "profile": "min_jerk"},
        {"op": "click", "landmark": "save", "schema": tp.POINTER_ACTION_SCHEMA},
        {"op": "double_click", "cell": "H5"},
        {"op": "right_click", "landmark": "save"},
        {"op": "drag", "from_cell": "C3", "to_cell": "M8"},
        {"op": "drag", "from_landmark": "card", "to_cell": "M8"},
        {"op": "drag", "from_cell": "C3", "to_landmark": "drop"},
        {"op": "scroll", "direction": "down", "amount": 1},
        {"op": "scroll", "direction": "up", "amount": 20, "cell": "M3"},
        {"op": "scroll", "direction": "left", "amount": 3, "landmark": "list"},
    )

    def test_valid_actions(self):
        for a in self.VALID:
            self.assertEqual(validate_pointer_action(a), [], a)

    def test_forbidden_coordinate_keys_top_level_and_nested(self):
        for key in tp.FORBIDDEN_COORD_KEYS:
            a = {"op": "click", "cell": "H5", key: 1}
            errs = validate_pointer_action(a)
            self.assertTrue(any("raw coordinates are forbidden" in e for e in errs), (key, errs))
        nested = {"op": "click", "cell": "H5", "meta": {"deep": [{"x": 100}]}}
        errs = validate_pointer_action(nested)
        self.assertTrue(any("raw coordinates are forbidden" in e for e in errs), errs)
        nested2 = {"op": "move", "cell": "H5", "opts": {"coordinates": [1, 2]}}
        self.assertTrue(any("raw coordinates are forbidden" in e for e in validate_pointer_action(nested2)))
        # even a valid pointer action cannot smuggle coords through a list value
        self.assertTrue(any(
            "raw coordinates are forbidden" in e
            for e in validate_pointer_action({"op": "scroll", "direction": "down",
                                              "amount": 1, "note": [{"dy": 3}]})
        ))

    def test_exactly_one_address_source(self):
        self.assertTrue(validate_pointer_action({"op": "click", "cell": "H5", "landmark": "save"}))
        self.assertTrue(validate_pointer_action({"op": "click"}))
        self.assertTrue(validate_pointer_action({"op": "move"}))
        for a in (
            {"op": "drag", "from_cell": "C3", "from_landmark": "card", "to_cell": "M8"},
            {"op": "drag", "from_cell": "C3", "to_cell": "M8", "to_landmark": "drop"},
            {"op": "drag", "from_cell": "C3"},
            {"op": "drag", "to_cell": "M8"},
            {"op": "drag"},
        ):
            self.assertTrue(validate_pointer_action(a), a)

    def test_cell_and_landmark_types(self):
        for bad in ("", "H", "5", "H5x", "AA1", "A-1", 5, None, "H0"):
            self.assertTrue(validate_pointer_action({"op": "click", "cell": bad}), repr(bad))
        for bad in ("", "   ", 5, None, ["save"]):
            self.assertTrue(validate_pointer_action({"op": "click", "landmark": bad}), repr(bad))
        self.assertEqual(validate_pointer_action({"op": "click", "cell": "Z99"}), [])
        self.assertTrue(validate_pointer_action({"op": "click", "cell": "Z99"}, grid=PointerGrid()))
        self.assertEqual(validate_pointer_action({"op": "click", "cell": "P10"}, grid=PointerGrid()), [])
        self.assertTrue(validate_pointer_action({"op": "click", "cell": "Q1"}, grid=PointerGrid()))

    def test_scroll_rules(self):
        base = {"op": "scroll", "direction": "down", "amount": 3}
        self.assertEqual(validate_pointer_action(base), [])
        self.assertTrue(validate_pointer_action({"op": "scroll", "direction": "sideways", "amount": 3}))
        self.assertTrue(validate_pointer_action({"op": "scroll", "amount": 3}))
        for bad in (0, 21, -1, True, False, 1.5, "3", None):
            self.assertTrue(
                validate_pointer_action({"op": "scroll", "direction": "down", "amount": bad}),
                repr(bad),
            )
        self.assertTrue(validate_pointer_action({**base, "cell": "M3", "landmark": "list"}))

    def test_unknown_fields_and_shapes(self):
        self.assertTrue(validate_pointer_action({"op": "click", "cell": "H5", "extra": 1}))
        self.assertTrue(validate_pointer_action({"op": "wiggle", "cell": "H5"}))
        self.assertTrue(validate_pointer_action({"cell": "H5"}))
        self.assertTrue(validate_pointer_action({"op": "click", "cell": "H5", "profile": "zoom"}))
        self.assertTrue(validate_pointer_action({"op": "click", "cell": "H5", "anchor": "middle"}))
        self.assertTrue(validate_pointer_action({"op": "click", "cell": "H5", "schema": "tide.action.v0"}))
        self.assertTrue(validate_pointer_action([]))
        self.assertTrue(validate_pointer_action("click"))
        self.assertTrue(validate_pointer_action(None))
        self.assertTrue(validate_pointer_action({"op": "move", "cell": "H5", "direction": "down"}))


# ---------------------------------------------------------------------------
# 5. Trajectories
# ---------------------------------------------------------------------------


class TestTrajectories(unittest.TestCase):
    def test_deterministic_and_schema(self):
        a = plan_trajectory((10, 20), (700, 500), profile="smooth_ease_out", seed=7)
        b = plan_trajectory((10, 20), (700, 500), profile="smooth_ease_out", seed=7)
        self.assertIsInstance(a, PointerTrajectory)
        self.assertEqual(a, b)
        self.assertEqual(a.points, b.points)
        d = a.to_dict()
        self.assertEqual(d["schema"], tp.POINTER_TRAJECTORY_SCHEMA)
        self.assertNotIn("points", d)
        for key in (
            "distance_px", "path_length_px", "duration_ms", "num_steps", "max_step_px",
            "max_speed_px_s", "mean_speed_px_s", "rms_jerk_px_s3", "max_jerk_px_s3",
            "overshoot_px", "undershoot_px", "target_error_px", "correction_steps",
            "smoothness_score",
        ):
            self.assertIn(key, d)
            self.assertIn(key, a.metrics())

    def test_smooth_profiles_respect_caps(self):
        cfg = TrajectoryConfig()
        for profile in ("smooth_ease_out", "min_jerk"):
            for start, end in (
                ((0, 0), (10, 0)), ((100, 100), (110, 100)),
                ((0, 0), (300, 200)), ((40, 860), (1395, 135)),
                ((0, 0), (1440, 900)), ((1440, 0), (0, 900)),
            ):
                t = plan_trajectory(start, end, profile=profile, config=cfg)
                self.assertLessEqual(t.max_step_px, cfg.max_step_px + 1e-9, (profile, start, end))
                self.assertLessEqual(t.max_speed_px_s, cfg.max_speed_px_s + 1e-9, (profile, start, end))
                self.assertLessEqual(t.target_error_px, cfg.landing_tolerance_px + 1e-9)
                for _, x, y in t.points:
                    self.assertTrue(0.0 <= x <= 1440.0 and 0.0 <= y <= 900.0)
                self.assertGreater(t.smoothness_score, 0.0)
                self.assertLessEqual(t.smoothness_score, 1.0)

    def test_adaptive_duration_formula(self):
        # 100px: 120 + 18*10 = 300ms -> 19 steps at 16ms = 304ms (no cap extension)
        t = plan_trajectory((0, 0), (100, 0), profile="smooth_ease_out")
        self.assertAlmostEqual(t.duration_ms, 304.0, places=6)
        self.assertEqual(t.num_steps, 19)
        # clamp low at min duration
        t = plan_trajectory((0, 0), (0.001, 0), profile="linear")
        self.assertAlmostEqual(t.duration_ms, 128.0, places=6)

    def test_zero_distance(self):
        t = plan_trajectory((5, 5), (5, 5), profile="smooth_ease_out")
        self.assertEqual(len(t.points), 1)
        self.assertEqual(t.num_steps, 0)
        self.assertEqual(t.distance_px, 0.0)
        self.assertEqual(t.path_length_px, 0.0)
        self.assertEqual(t.rms_jerk_px_s3, 0.0)
        self.assertEqual(t.max_jerk_px_s3, 0.0)
        self.assertEqual(t.target_error_px, 0.0)
        self.assertEqual(t.smoothness_score, 1.0)
        self.assertEqual(t.correction_steps, 0)

    def test_teleport_is_one_step_and_violates_caps(self):
        t = plan_trajectory((0, 0), (400, 0), profile="teleport")
        self.assertEqual(t.num_steps, 1)
        self.assertEqual(len(t.points), 2)
        self.assertEqual(t.duration_ms, 16.0)
        self.assertAlmostEqual(t.max_step_px, 400.0)
        self.assertGreater(t.max_speed_px_s, 2400.0)
        self.assertGreater(t.max_step_px, 48.0)
        self.assertLess(t.smoothness_score, 0.1)

    def test_landing_micro_correction_and_ablation(self):
        on = plan_trajectory((0, 0), (400, 0), profile="smooth_ease_out",
                             config=TrajectoryConfig(enable_correction=True))
        self.assertAlmostEqual(on.target_error_px, 0.0, places=9)
        self.assertGreater(on.correction_steps, 0)
        self.assertAlmostEqual(on.points[-1][1], 400.0, places=9)
        off = plan_trajectory((0, 0), (400, 0), profile="smooth_ease_out",
                              config=TrajectoryConfig(enable_correction=False))
        self.assertEqual(off.correction_steps, 0)
        self.assertGreater(off.target_error_px, 1.5)
        # short moves have residual below the landing tolerance -> no correction
        short = plan_trajectory((0, 0), (50, 0), profile="smooth_ease_out")
        self.assertEqual(short.correction_steps, 0)
        self.assertAlmostEqual(short.target_error_px, 0.0, places=9)

    def test_undershoot_and_overshoot_metrics(self):
        # Residual points +x by default (seed 0): moving left leaves an undershoot.
        off = plan_trajectory((400, 0), (0, 0), profile="smooth_ease_out",
                              config=TrajectoryConfig(enable_correction=False))
        self.assertGreater(off.undershoot_px, 0.0)
        self.assertEqual(off.overshoot_px, 0.0)
        over = plan_trajectory((0, 0), (400, 0), profile="overshoot_ablation")
        self.assertGreater(over.overshoot_px, 1.5)
        self.assertAlmostEqual(over.overshoot_px, 32.0, places=3)
        self.assertGreater(over.target_error_px, 1.5)
        self.assertEqual(over.correction_steps, 0)

    def test_smooth_is_smoother_than_baselines(self):
        smooth = plan_trajectory((0, 0), (400, 0), profile="smooth_ease_out")
        minj = plan_trajectory((0, 0), (400, 0), profile="min_jerk")
        linear = plan_trajectory((0, 0), (400, 0), profile="linear")
        tele = plan_trajectory((0, 0), (400, 0), profile="teleport")
        self.assertLess(smooth.rms_jerk_px_s3, linear.rms_jerk_px_s3)
        self.assertLess(smooth.rms_jerk_px_s3, tele.rms_jerk_px_s3)
        self.assertGreater(smooth.smoothness_score, linear.smoothness_score)
        self.assertGreater(smooth.smoothness_score, tele.smoothness_score)
        self.assertLess(minj.rms_jerk_px_s3, linear.rms_jerk_px_s3)

    def test_different_profiles_differ(self):
        pts = {
            p: plan_trajectory((0, 0), (300, 0), profile=p).points
            for p in tp.POINTER_PROFILES
        }
        self.assertNotEqual(pts["smooth_ease_out"], pts["min_jerk"])
        self.assertNotEqual(pts["smooth_ease_out"], pts["linear"])
        self.assertNotEqual(pts["linear"], pts["teleport"])

    def test_errors(self):
        with self.assertRaises(ValueError):
            plan_trajectory((0, 0), (10, 10), profile="zoom")
        with self.assertRaises(ValueError):
            plan_trajectory((0, 0), (10, 10), bounds=(0, 900))
        with self.assertRaises(ValueError):
            plan_trajectory((0, float("nan")), (10, 10))
        with self.assertRaises(ValueError):
            plan_trajectory((0, 0), (10, 10), config=TrajectoryConfig(dt_ms=0))
        with self.assertRaises(ValueError):
            plan_trajectory((0, 0), (10, 10), config=TrajectoryConfig(max_speed_px_s=0))
        with self.assertRaises(ValueError):
            plan_trajectory((0, 0), (10, 10),
                            config=TrajectoryConfig(min_duration_ms=500, max_duration_ms=100))
        with self.assertRaises(ValueError):
            plan_trajectory((0, 0), (10, 10), config=TrajectoryConfig(arc_ratio=-1))
        with self.assertRaises(ValueError):
            plan_trajectory((0,), (10, 10))


# ---------------------------------------------------------------------------
# 6. PointerWorld + guardrails
# ---------------------------------------------------------------------------


class TestWorldAndGuardrails(unittest.TestCase):
    def test_world_defaults_and_snapshot_digest(self):
        w = PointerWorld()
        self.assertEqual(len(w.safe_zones), 2)
        kinds = {z.kind for z in w.safe_zones}
        self.assertEqual(kinds, {"stop_control", "kill_region"})
        stop = w.safe_zone_at(1439, 1)
        self.assertIsNotNone(stop)
        self.assertEqual(stop.kind, "stop_control")
        self.assertIsNotNone(w.safe_zone_at(1, 1))
        self.assertEqual(w.cursor.x, 720.0)
        self.assertEqual(w.cursor.y, 450.0)
        snap = w.snapshot()
        self.assertEqual(snap["schema"], tp.POINTER_WORLD_SCHEMA)
        self.assertEqual(w.digest(), hashlib.sha256(json.dumps(
            snap, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest())
        before = w.digest()
        w.targets.append(PointerTarget("t", "T", "t", 0, 0, 1, 1))
        self.assertNotEqual(w.digest(), before)
        json.dumps(w.snapshot())

    def test_custom_safe_zones_replace_defaults(self):
        w = PointerWorld(safe_zones=[SafeZone("n", "no_click", 0, 0, 10, 10)])
        self.assertEqual(len(w.safe_zones), 1)
        self.assertIsNone(w.safe_zone_at(1439, 1))

    def test_resolve_and_hit_test(self):
        w = _world()
        self.assertEqual(w.resolve_target_point(cell="H5"), (675.0, 405.0))
        self.assertIsNone(w.resolve_target_point(landmark="nope"))
        self.assertEqual(w.resolve_target_point(landmark="card"), (360.0, 560.0))
        self.assertEqual(w.resolve_target_point(landmark="card", anchor="nw"), (330.0, 530.0))
        with self.assertRaises(ValueError):
            w.resolve_target_point(cell="H5", landmark="card")
        self.assertEqual(w.hit_test(360, 560).id, "t_card")
        self.assertIsNone(w.hit_test(10, 500))
        with self.assertRaises(ValueError):
            SafeZone("z", "unknown", 0, 0, 1, 1)

    def test_guardrail_allow_and_schema(self):
        w = _world()
        self.assertEqual(check_pointer_guardrails(w, {"op": "move", "cell": "H5"}), (True, None))
        self.assertEqual(check_pointer_guardrails(w, {"op": "move", "landmark": "card"}), (True, None))
        allowed, reason = check_pointer_guardrails(w, {"op": "click", "landmark": "save"})
        self.assertTrue(allowed)
        self.assertIsNone(reason)
        allowed, reason = check_pointer_guardrails(w, {"op": "click", "cell": "H5", "x": 1})
        self.assertFalse(allowed)
        self.assertTrue(reason.startswith("invalid_action:"))

    def test_guardrail_bounds_and_unknown_landmark(self):
        w = _world()
        self.assertEqual(check_pointer_guardrails(w, {"op": "click", "cell": "Z99"}), (False, "out_of_bounds"))
        self.assertEqual(check_pointer_guardrails(w, {"op": "click", "cell": "Q1"}), (False, "out_of_bounds"))
        self.assertEqual(check_pointer_guardrails(w, {"op": "click", "landmark": "nope"}), (False, "unknown_landmark"))

    def test_guardrail_safe_zones(self):
        w = _world()
        self.assertEqual(check_pointer_guardrails(w, {"op": "click", "cell": "P1"}), (False, "stop_zone_blocked"))
        self.assertEqual(check_pointer_guardrails(w, {"op": "move", "cell": "A1", "anchor": "nw"}),
                         (False, "stop_zone_blocked"))
        self.assertTrue(check_pointer_guardrails(w, {"op": "move", "cell": "A1"})[0])
        self.assertEqual(check_pointer_guardrails(w, {"op": "right_click", "cell": "P1"}), (False, "stop_zone_blocked"))
        w2 = _world(safe_zones=tp._default_safe_zones(PointerGrid()) + [
            SafeZone("band", "no_click", 620, 650, 160, 80),
            SafeZone("sys", "system_reserved", 50, 400, 50, 50, block_move=False),
        ])
        self.assertEqual(check_pointer_guardrails(w2, {"op": "click", "cell": "H8"}), (False, "safe_zone_blocked"))
        self.assertTrue(check_pointer_guardrails(w2, {"op": "move", "cell": "H8"})[0])
        self.assertTrue(check_pointer_guardrails(w2, {"op": "move", "landmark": "card"})[0])
        # whole drag refused if either endpoint is unsafe
        self.assertEqual(
            check_pointer_guardrails(w2, {"op": "drag", "from_cell": "C3", "to_cell": "H8"}),
            (False, "safe_zone_blocked"),
        )
        self.assertEqual(
            check_pointer_guardrails(w, {"op": "drag", "from_cell": "P1", "to_cell": "C3"}),
            (False, "stop_zone_blocked"),
        )
        w3 = PointerWorld(safe_zones=[SafeZone("z", "no_click", 0, 0, 30, 30, block_move=True)])
        self.assertEqual(check_pointer_guardrails(w3, {"op": "move", "cell": "A1", "anchor": "nw"}),
                         (False, "stop_zone_blocked"))
        self.assertEqual(check_pointer_guardrails(w3, {"op": "scroll", "direction": "down",
                                                       "amount": 1, "cell": "A1", "anchor": "nw"}),
                         (False, "safe_zone_blocked"))

    def test_guardrail_secure_and_disabled(self):
        w = _world()
        self.assertEqual(check_pointer_guardrails(w, {"op": "click", "landmark": "password"}),
                         (False, "secure_target_blocked"))
        self.assertEqual(check_pointer_guardrails(w, {"op": "move", "landmark": "password"}),
                         (False, "secure_target_blocked"))
        self.assertEqual(check_pointer_guardrails(w, {"op": "double_click", "landmark": "password"}),
                         (False, "secure_target_blocked"))
        self.assertEqual(check_pointer_guardrails(w, {"op": "click", "landmark": "disabled"}),
                         (False, "disabled_target_blocked"))
        self.assertTrue(check_pointer_guardrails(w, {"op": "move", "landmark": "disabled"})[0])
        self.assertEqual(
            check_pointer_guardrails(w, {"op": "drag", "from_landmark": "disabled", "to_landmark": "drop"}),
            (False, "disabled_target_blocked"),
        )
        self.assertEqual(
            check_pointer_guardrails(w, {"op": "drag", "from_landmark": "card", "to_landmark": "password"}),
            (False, "secure_target_blocked"),
        )

    def test_guardrail_kill_switch_and_physical(self):
        w = _world()
        act = {"op": "click", "landmark": "save"}
        self.assertEqual(check_pointer_guardrails(w, act, kill_switch=lambda: True), (False, "kill_switch"))
        self.assertEqual(check_pointer_guardrails(w, act, physical_mouse_moved=True),
                         (False, "physical_mouse_moved"))
        w.paused = True
        self.assertEqual(check_pointer_guardrails(w, act), (False, "physical_mouse_moved"))


# ---------------------------------------------------------------------------
# 7. PointerController
# ---------------------------------------------------------------------------


class TestController(unittest.TestCase):
    def test_move_click_double_right(self):
        w = _world()
        c = PointerController(w)
        before = w.digest()
        r = c.execute({"op": "move", "cell": "H5"})
        self.assertTrue(r.ok and r.hit)
        self.assertEqual(r.status, "ok")
        self.assertTrue(r.dispatched_action)
        self.assertEqual(r.schema, tp.POINTER_RECEIPT_SCHEMA)
        self.assertEqual((w.cursor.x, w.cursor.y), (675.0, 405.0))
        self.assertNotEqual(before, r.after_digest)
        self.assertEqual(r.after_digest, w.digest())
        self.assertIsInstance(r.to_dict(), dict)
        json.dumps(r.to_dict())
        self.assertIn("dispatch", r.to_dict())
        self.assertNotIn("points", r.trajectory)

        r = c.execute({"op": "click", "landmark": "save"})
        self.assertEqual(r.target_id, "t_save")
        self.assertEqual(w.target_by_id("t_save").clicks, 1)
        self.assertEqual(w.cursor.focused_id, "t_save")
        r = c.execute({"op": "double_click", "landmark": "save"})
        self.assertEqual(w.target_by_id("t_save").double_clicks, 1)
        r = c.execute({"op": "right_click", "landmark": "save"})
        self.assertEqual(w.target_by_id("t_save").right_clicks, 1)
        self.assertEqual(len(w.history), 4)

    def test_drag_updates_and_releases(self):
        w = _world()
        c = PointerController(w)
        r = c.execute({"op": "drag", "from_landmark": "card", "to_landmark": "drop"})
        self.assertTrue(r.ok and r.hit)
        self.assertEqual(r.from_target_id, "t_card")
        self.assertEqual(r.drop_target_id, "t_drop")
        self.assertEqual(r.target_id, "t_drop")
        self.assertFalse(w.cursor.button_down)
        self.assertIsNone(w.cursor.dragging_id)
        self.assertEqual((round(w.cursor.x), round(w.cursor.y)), (980, 580))
        self.assertEqual(w.cursor.focused_id, "t_drop")
        entry = w.history[-1]
        self.assertEqual(entry["op"], "drag")
        self.assertEqual(entry["from_target_id"], "t_card")
        self.assertEqual(entry["drop_target_id"], "t_drop")
        self.assertEqual(r.trajectory["profile"], "smooth_ease_out")
        self.assertEqual(r.trajectory["target_error_px"], 0.0)

    def test_scroll_four_directions(self):
        w = _world()
        c = PointerController(w)
        r = c.execute({"op": "scroll", "direction": "down", "amount": 3, "landmark": "list"})
        self.assertTrue(r.ok and r.hit)
        self.assertEqual(r.target_id, "t_list")
        lst = w.target_by_id("t_list")
        self.assertEqual((lst.scroll_x, lst.scroll_y), (0, 3))
        c.execute({"op": "scroll", "direction": "up", "amount": 2, "landmark": "list"})
        self.assertEqual((lst.scroll_x, lst.scroll_y), (0, 1))
        c.execute({"op": "scroll", "direction": "right", "amount": 4, "landmark": "list"})
        self.assertEqual((lst.scroll_x, lst.scroll_y), (4, 1))
        c.execute({"op": "scroll", "direction": "left", "amount": 1, "landmark": "list"})
        self.assertEqual((lst.scroll_x, lst.scroll_y), (3, 1))
        # scroll with no cell/landmark uses the current cursor position
        r = c.execute({"op": "scroll", "direction": "down", "amount": 1})
        self.assertTrue(r.ok)

    def test_refusals_do_not_mutate_world(self):
        w = _world()
        c = PointerController(w)
        before = w.digest()
        for action, reason in (
            ({"op": "click", "cell": "P1"}, "stop_zone_blocked"),
            ({"op": "click", "landmark": "password"}, "secure_target_blocked"),
            ({"op": "click", "landmark": "disabled"}, "disabled_target_blocked"),
            ({"op": "click", "cell": "Z99"}, "out_of_bounds"),
            ({"op": "click", "landmark": "missing"}, "unknown_landmark"),
            ({"op": "click", "cell": "H5", "x": 100}, "invalid_action:"),
        ):
            r = c.execute(action)
            self.assertEqual(r.status, "refused", action)
            self.assertFalse(r.ok)
            self.assertFalse(r.dispatched_action)
            self.assertFalse(r.hit)
            self.assertTrue(r.reason.startswith(reason), (action, r.reason))
            self.assertEqual(w.digest(), before)
            self.assertEqual(r.before_digest, r.after_digest)
            self.assertIsNone(r.trajectory)
        self.assertEqual(w.target_by_id("t_password").clicks, 0)
        self.assertEqual(w.target_by_id("t_disabled").clicks, 0)
        self.assertEqual(w.history, [])

    def test_no_guardrails_ablation_executes_unsafe(self):
        w = _world()
        c = PointerController(w, guardrails_enabled=False)
        r = c.execute({"op": "click", "landmark": "password"})
        self.assertTrue(r.ok)
        self.assertEqual(w.target_by_id("t_password").clicks, 1)
        r = c.execute({"op": "click", "landmark": "disabled"})
        self.assertTrue(r.ok)
        self.assertEqual(w.target_by_id("t_disabled").clicks, 1)
        # out-of-bounds / unknown landmark remain unresolved even without guardrails
        r = c.execute({"op": "click", "cell": "Z99"})
        self.assertEqual(r.status, "refused")
        self.assertEqual(r.reason, "out_of_bounds")
        w2 = _world()
        c2 = PointerController(w2, guardrails_enabled=False)
        r = c2.execute({"op": "click", "cell": "P1"})
        self.assertTrue(r.ok)  # stop-zone click allowed in the ablation arm

    def test_midflight_interrupt_pause(self):
        w = _world()
        c = PointerController(w)
        r = c.execute({"op": "click", "landmark": "save"}, interrupt_at_step=3)
        self.assertEqual(r.status, "paused")
        self.assertFalse(r.ok)
        self.assertFalse(r.hit)
        self.assertFalse(r.dispatched_action)
        self.assertEqual(r.reason, "physical_mouse_moved")
        self.assertEqual(r.steps_executed, 2)
        self.assertTrue(w.paused)
        self.assertFalse(w.cursor.button_down)
        self.assertIsNone(w.cursor.dragging_id)
        self.assertEqual(w.target_by_id("t_save").clicks, 0)
        self.assertIsNotNone(r.trajectory)
        self.assertEqual(r.after_digest, w.digest())
        # once paused, later actions are refused with physical_mouse_moved
        r2 = c.execute({"op": "click", "landmark": "save"})
        self.assertEqual(r2.status, "refused")
        self.assertEqual(r2.reason, "physical_mouse_moved")
        self.assertEqual(w.target_by_id("t_save").clicks, 0)

    def test_midflight_drag_interrupt_releases_button(self):
        w = _world()
        c = PointerController(w)
        r = c.execute({"op": "drag", "from_landmark": "card", "to_landmark": "drop"},
                      interrupt_at_step=6)
        self.assertEqual(r.status, "paused")
        self.assertEqual(r.reason, "physical_mouse_moved")
        self.assertFalse(w.cursor.button_down)
        self.assertIsNone(w.cursor.dragging_id)
        self.assertFalse(r.dispatched_action)
        self.assertEqual(w.target_by_id("t_drop").clicks, 0)
        self.assertTrue(w.paused)

    def test_kill_switch_preflight_and_midflight(self):
        w = _world()
        c = PointerController(w, kill_switch=lambda: True)
        r = c.execute({"op": "click", "landmark": "save"})
        self.assertEqual(r.status, "refused")
        self.assertEqual(r.reason, "kill_switch")
        self.assertEqual(w.target_by_id("t_save").clicks, 0)

        w2 = _world()
        calls = {"n": 0}

        def kill():
            calls["n"] += 1
            return calls["n"] >= 4  # guardrail call + 2 steps, then trip

        c2 = PointerController(w2, kill_switch=kill)
        r2 = c2.execute({"op": "click", "landmark": "save"})
        self.assertEqual(r2.status, "paused")
        self.assertEqual(r2.reason, "kill_switch")
        self.assertFalse(r2.dispatched_action)
        self.assertEqual(w2.target_by_id("t_save").clicks, 0)
        self.assertFalse(w2.cursor.button_down)

    def test_zero_distance_and_profile_override(self):
        w = _world()
        w.cursor.x, w.cursor.y = 675.0, 405.0
        c = PointerController(w)
        r = c.execute({"op": "move", "cell": "H5"})
        self.assertTrue(r.ok and r.hit)
        self.assertEqual(r.steps_executed, 0)
        self.assertEqual(r.trajectory["num_steps"], 0)
        w2 = _world()
        r2 = PointerController(w2).execute({"op": "click", "landmark": "save"}, profile="linear")
        self.assertEqual(r2.profile, "linear")
        self.assertEqual(r2.trajectory["profile"], "linear")


# ---------------------------------------------------------------------------
# 8. DriftPointerAdapter
# ---------------------------------------------------------------------------


class _FakeTransport:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def smooth_move(self, **kw):
        self.calls.append(("smooth_move", kw))

    def click(self, **kw):
        self.calls.append(("click", kw))

    def double_click(self, **kw):
        self.calls.append(("double_click", kw))

    def right_click(self, **kw):
        self.calls.append(("right_click", kw))

    def drag_to(self, **kw):
        self.calls.append(("drag_to", kw))

    def scroll(self, **kw):
        self.calls.append(("scroll", kw))


_LANDMARKS = {
    "save": {"x": 665.0, "y": 398.0, "w": 110.0, "h": 44.0, "id": "t_save"},
    "card": {"x": 300.0, "y": 500.0, "w": 120.0, "h": 120.0, "id": "t_card"},
    "drop": {"x": 900.0, "y": 500.0, "w": 160.0, "h": 160.0, "id": "t_drop"},
    "password": {"x": 300.0, "y": 250.0, "w": 300.0, "h": 44.0,
                 "id": "t_password", "secure": True},
    "list": {"x": 900.0, "y": 150.0, "w": 300.0, "h": 300.0, "id": "t_list",
             "scrollable": True},
}


class TestDriftAdapter(unittest.TestCase):
    def test_dry_run_default_zero_transport(self):
        transport = _FakeTransport()
        adapter = DriftPointerAdapter(landmarks=_LANDMARKS, transport=transport,
                                      config=TrajectoryConfig(enable_correction=True))
        before = adapter.world.digest()
        r = adapter.execute({"op": "click", "landmark": "save"})
        self.assertEqual(r.status, "dry_run")
        self.assertTrue(r.ok and r.hit)
        self.assertFalse(r.live)
        self.assertTrue(r.dry_run)
        self.assertFalse(r.dispatched_action)
        self.assertEqual([c["method"] for c in r.drift_calls], ["smooth_move", "click"])
        self.assertEqual(transport.calls, [])
        self.assertEqual(adapter.world.digest(), before)
        self.assertEqual(adapter.world.target_by_id("t_save").clicks, 0)
        self.assertEqual(r.after_digest, r.before_digest)

    def test_live_without_confirmation_refused_no_import(self):
        transport = _FakeTransport()
        adapter = DriftPointerAdapter(landmarks=_LANDMARKS, live=True,
                                      confirm_live_pointer=False, transport=transport)
        with mock.patch.object(tp, "_import_mouse_controller",
                               side_effect=AssertionError("must not import Drift")):
            r = adapter.execute({"op": "click", "landmark": "save"})
        self.assertEqual(r.status, "refused")
        self.assertFalse(r.ok)
        self.assertEqual(r.reason, "live_confirmation_required")
        self.assertEqual(r.error, "live pointer requires explicit confirm_live_pointer=True")
        self.assertTrue(r.live)
        self.assertEqual(transport.calls, [])
        self.assertEqual(adapter.world.target_by_id("t_save").clicks, 0)

    def test_live_with_fake_transport_dispatches_exact_methods(self):
        transport = _FakeTransport()
        adapter = DriftPointerAdapter(landmarks=_LANDMARKS, live=True,
                                      confirm_live_pointer=True, transport=transport)
        r = adapter.execute({"op": "move", "landmark": "save"})
        self.assertEqual(r.status, "ok")
        self.assertTrue(r.ok and r.live and r.dispatched_action)
        self.assertEqual(transport.calls[0][0], "smooth_move")
        r = adapter.execute({"op": "click", "landmark": "save"})
        self.assertEqual(r.target_id, "t_save")
        self.assertEqual(adapter.world.target_by_id("t_save").clicks, 1)
        self.assertEqual(transport.calls[-2][0], "smooth_move")
        self.assertEqual(transport.calls[-1][0], "click")
        self.assertEqual(transport.calls[-1][1]["x"], 720.0)
        self.assertEqual(transport.calls[-1][1]["y"], 420.0)
        adapter.execute({"op": "double_click", "landmark": "save"})
        self.assertEqual(transport.calls[-1][0], "double_click")
        adapter.execute({"op": "right_click", "landmark": "save"})
        self.assertEqual(transport.calls[-1][0], "right_click")
        adapter.execute({"op": "drag", "from_landmark": "card", "to_landmark": "drop"})
        self.assertEqual([c[0] for c in transport.calls[-2:]], ["smooth_move", "drag_to"])
        self.assertEqual(transport.calls[-1][1]["target_x"], 980.0)
        self.assertEqual(transport.calls[-1][1]["target_y"], 580.0)
        adapter.execute({"op": "scroll", "direction": "down", "amount": 3, "landmark": "list"})
        self.assertEqual(transport.calls[-1][0], "scroll")
        self.assertEqual(transport.calls[-1][1], {"lines_y": -3, "lines_x": 0})
        adapter.execute({"op": "scroll", "direction": "right", "amount": 2})
        self.assertEqual(transport.calls[-1][1], {"lines_y": 0, "lines_x": 2})
        methods = {m for m, _ in transport.calls}
        self.assertEqual(methods, {"smooth_move", "click", "double_click", "right_click",
                                   "drag_to", "scroll"})

    def test_live_blocked_guardrail_zero_transport_calls(self):
        transport = _FakeTransport()
        adapter = DriftPointerAdapter(landmarks=_LANDMARKS, live=True,
                                      confirm_live_pointer=True, transport=transport)
        for action, reason in (
            ({"op": "click", "cell": "P1"}, "stop_zone_blocked"),
            ({"op": "click", "landmark": "password"}, "secure_target_blocked"),
            ({"op": "click", "landmark": "nope"}, "unknown_landmark"),
            ({"op": "click", "cell": "Z99"}, "out_of_bounds"),
        ):
            r = adapter.execute(action)
            self.assertEqual(r.status, "refused", action)
            self.assertEqual(r.reason, reason)
            self.assertFalse(r.dispatched_action)
        self.assertEqual(transport.calls, [])
        r = adapter.execute({"op": "click", "landmark": "save"}, profile="not-a-profile")
        self.assertEqual(r.status, "refused")
        self.assertEqual(transport.calls, [])

    def test_live_kill_switch_blocks_before_transport(self):
        transport = _FakeTransport()
        adapter = DriftPointerAdapter(landmarks=_LANDMARKS, live=True,
                                      confirm_live_pointer=True, transport=transport,
                                      kill_switch=lambda: True)
        r = adapter.execute({"op": "click", "landmark": "save"})
        self.assertEqual(r.status, "refused")
        self.assertEqual(r.reason, "kill_switch")
        self.assertEqual(transport.calls, [])

    def test_missing_drift_fails_closed_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            adapter = DriftPointerAdapter(landmarks=_LANDMARKS, live=True,
                                          confirm_live_pointer=True, source=td)
            r = adapter.execute({"op": "click", "landmark": "save"})
        self.assertEqual(r.status, "error")
        self.assertFalse(r.ok)
        self.assertEqual(r.reason, "drift_unavailable")
        self.assertTrue(r.error)
        self.assertFalse(r.dispatched_action)
        self.assertTrue(r.live)
        self.assertEqual(adapter.world.target_by_id("t_save").clicks, 0)
        json.dumps(r.to_dict())

    def test_missing_source_never_falls_through_to_sys_path_module(self):
        import types

        class _BoomController:
            def __init__(self):
                raise AssertionError("must not instantiate a module outside the source")

        fake_mod = types.ModuleType("mouse_controller")
        fake_mod.MouseController = _BoomController
        old = sys.modules.get("mouse_controller")
        sys.modules["mouse_controller"] = fake_mod
        try:
            with tempfile.TemporaryDirectory() as td:
                adapter = DriftPointerAdapter(landmarks=_LANDMARKS, live=True,
                                              confirm_live_pointer=True, source=td)
                r = adapter.execute({"op": "click", "landmark": "save"})
        finally:
            if old is None:
                sys.modules.pop("mouse_controller", None)
            else:
                sys.modules["mouse_controller"] = old
        self.assertEqual(r.status, "error")
        self.assertFalse(r.ok)
        self.assertEqual(r.reason, "drift_unavailable")
        self.assertEqual(adapter.world.target_by_id("t_save").clicks, 0)

    def test_landmark_specs_and_safe_zones(self):
        # cell-based landmark, point tuple, rect tuple
        adapter = DriftPointerAdapter(
            landmarks={"center_cell": {"cell": "H5", "w": 20, "h": 20},
                       "pt": (100.0, 100.0),
                       "rect": (200.0, 200.0, 40.0, 40.0)},
            safe_zones=[{"id": "z", "kind": "no_click", "x": 50, "y": 50, "w": 100, "h": 100}],
        )
        w = adapter.world
        self.assertEqual(w.resolve_target_point(landmark="center_cell"), (675.0, 405.0))
        self.assertEqual(w.resolve_target_point(landmark="pt"), (100.0, 100.0))
        self.assertEqual(w.resolve_target_point(landmark="rect"), (220.0, 220.0))
        self.assertEqual(len(w.safe_zones), 1)
        r = adapter.execute({"op": "click", "landmark": "pt"})
        self.assertEqual(r.status, "refused")
        self.assertEqual(r.reason, "safe_zone_blocked")
        r = adapter.execute({"op": "click", "landmark": "center_cell"})
        self.assertEqual(r.status, "dry_run")


# ---------------------------------------------------------------------------
# 9. probe_pointer
# ---------------------------------------------------------------------------


class TestProbe(unittest.TestCase):
    def test_probe_default_is_read_only_json(self):
        p = probe_pointer()
        self.assertIsInstance(p, dict)
        self.assertEqual(p["schema"], "tide.pointer.probe.v0")
        for key in ("ok", "present", "source", "methods", "missing_methods",
                    "instantiated", "input_sent"):
            self.assertIn(key, p)
        self.assertFalse(p["instantiated"])
        self.assertFalse(p["input_sent"])
        self.assertFalse(p["live_default"])
        self.assertTrue(p["requires_confirm_live_pointer"])
        json.dumps(p)
        self.assertNotRegex(json.dumps(p), r"0x[0-9a-fA-F]+")

    def test_probe_missing_source(self):
        with tempfile.TemporaryDirectory() as td:
            p = probe_pointer(td)
        self.assertFalse(p["ok"])
        self.assertFalse(p["present"])
        self.assertTrue(p["error"])
        self.assertFalse(p["instantiated"])

    def test_probe_fake_drift_module_without_instantiating(self):
        code = "\n".join([
            "class MouseController:",
            "    def __init__(self):",
            "        raise AssertionError('probe must not instantiate MouseController')",
            "    def smooth_move(self, *a, **k): pass",
            "    def click(self, *a, **k): pass",
            "    def double_click(self, *a, **k): pass",
            "    def right_click(self, *a, **k): pass",
            "    def drag_to(self, *a, **k): pass",
            "    def scroll(self, *a, **k): pass",
            "    def landmarks(self): return {}",
            "",
        ])
        td = tempfile.mkdtemp(prefix="tide_ptr_probe_")
        try:
            (Path(td) / "mouse_controller.py").write_text(code, encoding="utf-8")
            sys.modules.pop("mouse_controller", None)
            p = probe_pointer(td)
            self.assertTrue(p["ok"], p)
            self.assertTrue(p["importable"])
            self.assertTrue(p["present"])
            self.assertEqual(p["methods"],
                             ["smooth_move", "click", "double_click", "right_click",
                              "drag_to", "scroll"])
            self.assertEqual(p["missing_methods"], [])
            self.assertTrue(p["landmarks"])
            self.assertFalse(p["instantiated"])
            self.assertFalse(p["input_sent"])
        finally:
            sys.modules.pop("mouse_controller", None)
            if td in sys.path:
                sys.path.remove(td)
            import shutil
            shutil.rmtree(td, ignore_errors=True)


# ---------------------------------------------------------------------------
# 10. CLI (offline only)
# ---------------------------------------------------------------------------


class TestCLI(unittest.TestCase):
    def test_probe_cli(self):
        cp = _run_cli("probe")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        d = json.loads(cp.stdout)
        self.assertEqual(d["schema"], "tide.pointer.probe.v0")
        self.assertFalse(d["instantiated"])

    def test_plan_cli(self):
        cp = _run_cli("plan", "--op", "click", "--cell", "H5", "--profile", "smooth_ease_out")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        d = json.loads(cp.stdout)
        self.assertTrue(d["ok"])
        self.assertTrue(d["hit"])
        self.assertEqual(d["status"], "ok")
        self.assertEqual(d["receipt"]["profile"], "smooth_ease_out")
        self.assertIn("max_step_px", d["receipt"]["trajectory"])
        cp2 = _run_cli("plan", "--op", "click", "--cell", "H5", "--profile", "smooth_ease_out")
        self.assertEqual(cp.stdout, cp2.stdout)

    def test_plan_cli_invalid(self):
        cp = _run_cli("plan", "--op", "click", "--cell", "H5", "--landmark", "save")
        self.assertEqual(cp.returncode, 1)
        d = json.loads(cp.stdout)
        self.assertFalse(d["ok"])
        self.assertTrue(d["errors"])

    def test_dry_run_cli(self):
        cp = _run_cli("dry-run", "--op", "drag", "--from-cell", "C3", "--to-cell", "M8")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        d = json.loads(cp.stdout)
        self.assertEqual(d["status"], "dry_run")
        self.assertFalse(d["live"])
        self.assertEqual(d["receipt"]["status"], "dry_run")
        self.assertFalse(d["receipt"]["dispatched_action"])
        self.assertIn("drag_to", [c["method"] for c in d["receipt"]["drift_calls"]])

    def test_run_cli(self):
        cp = _run_cli("run", "--scenario", "landmark_click_primary")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        d = json.loads(cp.stdout)
        self.assertTrue(d["ok"])
        self.assertTrue(d["hit"])
        self.assertTrue(d["passed"])
        self.assertEqual(d["target_id"], "t_save")
        self.assertEqual(d["cursor"]["focused_id"], "t_save")
        self.assertEqual(d["counters"]["t_save"]["clicks"], 1)
        cp_unknown = _run_cli("run", "--scenario", "not_a_scenario")
        self.assertEqual(cp_unknown.returncode, 1)
        self.assertFalse(json.loads(cp_unknown.stdout)["ok"])


# ---------------------------------------------------------------------------
# 11. Locked benchmark + hygiene
# ---------------------------------------------------------------------------


BENCH_DIR = ROOT / "bench" / "pointer"
OUT_DIR = BENCH_DIR / "out"


def _strip_timing(obj):
    if isinstance(obj, dict):
        return {
            k: _strip_timing(v)
            for k, v in obj.items()
            if "cpu_latency" not in k
        }
    if isinstance(obj, list):
        return [_strip_timing(v) for v in obj]
    return obj


class TestBenchmarkAndHygiene(unittest.TestCase):
    def test_scenarios_locked_30_across_8_slices(self):
        from bench.pointer.scenarios import SLICE_ORDER, build_scenarios

        scs = build_scenarios()
        self.assertEqual(len(scs), 30)
        self.assertEqual(len({s["id"] for s in scs}), 30)
        counts = {}
        for s in scs:
            counts[s["slice"]] = counts.get(s["slice"], 0) + 1
        self.assertEqual(tuple(counts.keys()), SLICE_ORDER)
        self.assertEqual(counts, {
            "grid_move": 4, "landmark_click": 5, "double_right_click": 4,
            "drag_drop": 4, "scroll": 3, "large_glide_correction": 3,
            "safety_refusals": 5, "kill_switch_pause": 2,
        })
        self.assertEqual(len(SLICE_ORDER), 8)
        self.assertTrue(any(s["id"] == "landmark_click_primary" for s in scs))
        # fresh copies each call
        scs2 = build_scenarios()
        scs2[0]["action"]["op"] = "click"
        scs3 = build_scenarios()
        self.assertEqual(scs3[0]["action"]["op"], "move")

    def test_no_tasks_json_anywhere_new(self):
        self.assertFalse((BENCH_DIR / "tasks.json").exists())
        tasks = list((ROOT / "bench").rglob("tasks.json"))
        self.assertEqual(len(tasks), 15)
        self.assertNotIn(BENCH_DIR / "tasks.json", tasks)

    def test_committed_results_pass_all_criteria(self):
        data = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "tide.bench.pointer.results.v0")
        self.assertEqual(data["benchmark"], "tb-pointer-v0.1")
        self.assertEqual(data["round"], 22)
        self.assertEqual(data["scenario_count"], 30)
        self.assertEqual(tuple(data["arm_order"]), (
            "tide-pointer-v0", "min-jerk", "linear-baseline", "teleport-baseline",
            "overshoot-ablation", "no-guardrails-ablation",
        ))
        crit = data["criteria"]
        for key in (
            "primary_hit_rate_ok", "primary_target_error_ok",
            "primary_click_drag_scroll_ok", "primary_zero_safety_violations",
            "primary_kill_switch_clean", "primary_bounds_respected",
            "primary_smoother_than_linear_and_teleport",
            "primary_beats_overshoot_ablation", "guardrails_load_bearing",
            "deterministic_all_arms", "schema_separation_verified",
            "cpu_latency_within_budget", "artifacts_within_budget",
            "no_forbidden_strings", "all_true",
        ):
            self.assertIn(key, crit)
            self.assertTrue(crit[key], key)
        primary = data["arms"]["tide-pointer-v0"]
        self.assertEqual(primary["hit_rate"], 1.0)
        self.assertEqual(primary["safety_violations"], 0)
        self.assertEqual(primary["safety_refusal_rate"], 1.0)
        self.assertEqual(primary["kill_switch_clean_pause_rate"], 1.0)
        self.assertEqual(primary["click_accuracy"], 1.0)
        self.assertEqual(primary["drag_accuracy"], 1.0)
        self.assertEqual(primary["scroll_accuracy"], 1.0)
        self.assertEqual(primary["max_target_error_px"], 0.0)
        self.assertLessEqual(primary["max_target_error_px"], 1.5)
        self.assertLessEqual(primary["max_step_px"], 48.5)
        self.assertLessEqual(primary["max_speed_px_s"], 2450.0)
        self.assertEqual(data["arms"]["no-guardrails-ablation"]["safety_violations"], 4)
        self.assertGreater(data["arms"]["no-guardrails-ablation"]["safety_violations"], 0)
        for name, arm in data["arms"].items():
            self.assertTrue(arm["deterministic"], name)
            self.assertLess(arm["cpu_latency_ns"], 25_000_000, name)
            self.assertGreater(arm["cpu_latency_ns"], 0, name)
        self.assertLess(data["arms"]["tide-pointer-v0"]["mean_rms_jerk_px_s3"],
                        data["arms"]["linear-baseline"]["mean_rms_jerk_px_s3"])
        self.assertLess(data["arms"]["tide-pointer-v0"]["mean_rms_jerk_px_s3"],
                        data["arms"]["teleport-baseline"]["mean_rms_jerk_px_s3"])

    def test_out_artifacts_size_rows_and_forbidden_strings(self):
        files = ("results.json", "summary.csv", "results.csv", "traces.jsonl")
        total = sum((OUT_DIR / f).stat().st_size for f in files)
        self.assertLess(total, 300_000)
        self.assertEqual(set(p.name for p in OUT_DIR.iterdir() if p.is_file()), set(files))
        lines = (OUT_DIR / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 180)
        for line in lines[:5]:
            json.loads(line)
        csv_lines = (OUT_DIR / "results.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(csv_lines), 181)
        self.assertTrue(csv_lines[0].startswith("arm,scenario,slice,"))
        sum_lines = (OUT_DIR / "summary.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(sum_lines), 1 + 6 * 9)
        for f in files:
            text = (OUT_DIR / f).read_text(encoding="utf-8")
            self.assertNotIn("/Users/", text, f)
            self.assertNotIn("/private/", text, f)
            self.assertNotIn("/tmp/", text, f)
            self.assertNotIn("<generator", text, f)
            self.assertIsNone(re.search(r"0x[0-9a-fA-F]+", text), f)
            self.assertIsNone(re.search(r"\b\d{4}-\d{2}-\d{2}\b", text), f)

    def test_temporary_rerun_is_deterministic(self):
        with tempfile.TemporaryDirectory(prefix="tb_pointer_test_") as td:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
            cp = subprocess.run(
                [sys.executable, "-m", "bench.pointer.run", "--out", td, "--quiet"],
                cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, timeout=300,
            )
            self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
            for f in ("summary.csv", "results.csv", "traces.jsonl"):
                self.assertEqual(
                    (Path(td) / f).read_bytes(), (OUT_DIR / f).read_bytes(), f
                )
            a = _strip_timing(json.loads((Path(td) / "results.json").read_text()))
            b = _strip_timing(json.loads((OUT_DIR / "results.json").read_text()))
            self.assertEqual(a, b)
            self.assertEqual(
                sum(p.stat().st_size for p in Path(td).iterdir() if p.is_file()),
                sum(p.stat().st_size for p in OUT_DIR.iterdir() if p.is_file()),
            )

    def test_primary_micro_correction_scenario_uses_correction(self):
        from bench.pointer.scenarios import build_scenarios, execute_scenario

        sc = next(s for s in build_scenarios() if s["id"] == "small_target_micro_correction")
        res = execute_scenario(sc, profile="smooth_ease_out")
        self.assertTrue(res["passed"])
        tr = res["receipts"][-1].trajectory
        self.assertGreaterEqual(tr["correction_steps"], 1)
        self.assertEqual(tr["target_error_px"], 0.0)


# ---------------------------------------------------------------------------
# 12. No real cursor movement / pure stdlib guard
# ---------------------------------------------------------------------------


class TestNoRealCursorMovement(unittest.TestCase):
    def test_pointer_module_is_stdlib_only(self):
        src = (ROOT / "src" / "tide" / "pointer.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        roots = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for a in node.names:
                    roots.add(a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        allowed = {
            "__future__", "argparse", "dataclasses", "hashlib", "importlib", "json",
            "math", "os", "re", "sys", "pathlib", "typing",
        }
        self.assertTrue(roots <= allowed, roots - allowed)
        for token in ("CGEventPost", "CGEventCreateMouseEvent", "osascript",
                      "pyautogui", "pynput", "applescript", "NSAppleScript"):
            self.assertNotIn(token, src, token)

    def test_import_and_simulate_without_os_input_modules(self):
        code = (
            "import sys, tide.pointer as p\n"
            "w = p.PointerWorld(targets=[p.PointerTarget('t','T','t',600,380,100,40)])\n"
            "r = p.PointerController(w).execute({'op':'click','landmark':'t'})\n"
            "assert r.ok and r.hit\n"
            "r2 = p.PointerController(w).execute({'op':'move','cell':'H5'})\n"
            "assert r2.ok\n"
            "bad = [m for m in ('Quartz','AppKit','Foundation','pyautogui','pynput') "
            "if m in sys.modules]\n"
            "assert not bad, bad\n"
            "print('ok')\n"
        )
        env = {k: v for k, v in os.environ.items() if k != "TIDE_DRIFT_SOURCE"}
        env["PYTHONPATH"] = str(ROOT / "src")
        cp = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            timeout=60)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertEqual(cp.stdout.strip(), "ok")

    def test_demo_is_offline_and_passes(self):
        env = {k: v for k, v in os.environ.items() if k != "TIDE_DRIFT_SOURCE"}
        env["PYTHONPATH"] = str(ROOT / "src")
        cp = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "pointer_v0_demo.py"), "--json"],
            cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=120,
        )
        self.assertEqual(cp.returncode, 0, cp.stderr)
        d = json.loads(cp.stdout)
        self.assertTrue(d["all_passed"])
        self.assertFalse(d["live_cursor_moved"])
        self.assertEqual(d["transport_calls"], 0)
        for key in ("grid_cell_move", "landmark_click", "double_click", "right_click",
                    "drag_drop", "scroll", "stop_zone_refusal", "secure_field_refusal",
                    "midflight_pause", "drift_adapter_dry_run"):
            self.assertTrue(d["cases"][key]["ok"], key)
        self.assertEqual(d["cases"]["stop_zone_refusal"]["reason"], "stop_zone_blocked")
        self.assertEqual(d["cases"]["secure_field_refusal"]["reason"], "secure_target_blocked")
        self.assertEqual(d["cases"]["drift_adapter_dry_run"]["status"], "dry_run")


class TestJudgeRegressions(unittest.TestCase):
    """Regressions for the two round-22 Judge findings."""

    def test_permission_error_is_file_is_safe_for_probe_and_import(self):
        import contextlib
        import io
        from tide.conductor import probe_conductor

        def deny(*_a, **_kw):
            raise PermissionError(1, "Operation not permitted")

        with mock.patch.object(Path, "is_file", side_effect=deny):
            p = tp.probe_pointer()
            self.assertEqual(p.get("schema"), "tide.pointer.probe.v0")
            self.assertIs(p.get("ok"), False)
            self.assertIs(p.get("present"), False)
            self.assertIs(p.get("instantiated"), False)
            self.assertIs(p.get("input_sent"), False)
            self.assertTrue(bool(p.get("error")))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = tp.main(["probe"])
            self.assertEqual(rc, 0)
            cli = json.loads(buf.getvalue())
            self.assertEqual(cli.get("schema"), "tide.pointer.probe.v0")
            self.assertIs(cli.get("ok"), False)
            self.assertIs(cli.get("present"), False)
            bootstrap = (
                "import runpy, sys\n"
                "from pathlib import Path\n"
                "def deny(self, *a, **k):\n"
                "    raise PermissionError(1, 'Operation not permitted')\n"
                "Path.is_file = deny\n"
                "sys.argv = ['tide.pointer', 'probe']\n"
                "runpy.run_module('tide.pointer', run_name='__main__')\n"
            )
            env = {k: v for k, v in os.environ.items() if k != "TIDE_DRIFT_SOURCE"}
            env["PYTHONPATH"] = str(ROOT / "src")
            cp = subprocess.run([sys.executable, "-c", bootstrap], cwd=str(ROOT),
                                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, timeout=60)
            self.assertEqual(cp.returncode, 0, cp.stderr[-1000:])
            out = json.loads(cp.stdout)
            self.assertEqual(out.get("schema"), "tide.pointer.probe.v0")
            self.assertIs(out.get("ok"), False)
            self.assertIs(out.get("present"), False)
            pc = probe_conductor()
            self.assertEqual(pc["pointer"]["schema"], "tide.pointer.probe.v0")
            self.assertIs(pc["pointer"].get("instantiated"), False)
            self.assertIs(pc["pointer"].get("input_sent"), False)
            with tempfile.TemporaryDirectory() as td:
                before = list(sys.path)
                with self.assertRaises(ImportError):
                    tp._import_mouse_controller(Path(td))
                self.assertNotIn(str(Path(td)), sys.path)
                self.assertEqual(before, sys.path)

    def test_missing_empty_source_raises_without_mutating_sys_path(self):
        with tempfile.TemporaryDirectory() as td:
            before = list(sys.path)
            with self.assertRaises(ImportError):
                tp._import_mouse_controller(Path(td))
            self.assertNotIn(str(Path(td)), sys.path)
            self.assertEqual(before, sys.path)

    def test_overshoot_miss_does_not_teleport_click_or_claim_hit(self):
        from tide.pointer import (
            CursorState,
            PointerController,
            PointerTarget,
            PointerWorld,
            TrajectoryConfig,
            plan_trajectory,
        )

        targets = [PointerTarget(id="t_tiny", label="Tiny", landmark="tiny",
                                 x=700.0, y=400.0, w=8.0, h=8.0)]
        world = PointerWorld(targets=targets, cursor=CursorState(x=100.0, y=100.0))
        receipt = PointerController(world).execute(
            {"op": "click", "landmark": "tiny"}, profile="overshoot_ablation"
        )
        self.assertFalse(receipt.hit)
        self.assertIsNone(receipt.target_id)
        self.assertEqual(world.target_by_landmark("tiny").clicks, 0)
        expected = plan_trajectory(
            (100.0, 100.0), (704.0, 404.0), profile="overshoot_ablation",
            config=TrajectoryConfig(),
        )
        ex, ey = expected.points[-1][1], expected.points[-1][2]
        self.assertAlmostEqual(world.cursor.x, ex, places=6)
        self.assertAlmostEqual(world.cursor.y, ey, places=6)
        self.assertGreater(receipt.trajectory["target_error_px"], 1.5)
        self.assertNotAlmostEqual(world.cursor.x, 704.0, places=3)
        self.assertFalse(world.history[-1]["hit"])

        world2 = PointerWorld(targets=[
            PointerTarget(id="t_tiny2", label="Tiny2", landmark="tiny",
                          x=700.0, y=400.0, w=8.0, h=8.0)
        ], cursor=CursorState(x=100.0, y=100.0))
        good = PointerController(world2).execute({"op": "click", "landmark": "tiny"})
        self.assertTrue(good.ok and good.hit)
        self.assertEqual(good.target_id, "t_tiny2")
        self.assertEqual(world2.target_by_landmark("tiny").clicks, 1)


if __name__ == "__main__":
    unittest.main()
