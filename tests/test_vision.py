"""Round 23 ``tide-vision-v0`` tests - pure stdlib, zero skips, zero OS capture.

Run:

    PYTHONPATH=src:. python3 -m unittest tests.test_vision -v

Everything here runs against the synthetic 64x40 :class:`tide.vision.VisionWorld`
raster and an injected fake transport.  No screen capture, TCC prompt, screenshot
file, pointer action or network call is ever performed.
"""

from __future__ import annotations

import ast
import dataclasses
import json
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
import tide.vision as tv  # noqa: E402
from tide.pointer import (  # noqa: E402
    FORBIDDEN_COORD_KEYS,
    POINTER_ACTION_SCHEMA,
    PointerTarget,
    PointerWorld,
    check_pointer_guardrails,
    validate_pointer_action,
)
from tide.protocol import validate_action  # noqa: E402
from tide.vision import (  # noqa: E402
    DEFAULT_BLOCK_SIZE,
    DEFAULT_RASTER_HEIGHT,
    DEFAULT_RASTER_WIDTH,
    DEFAULT_SCREEN_HEIGHT,
    DEFAULT_SCREEN_WIDTH,
    SECRET_SENTINEL_FILL,
    VISION_MODES,
    MacVisionAdapter,
    VisionElement,
    VisionFrame,
    VisionGate,
    VisionPolicy,
    VisionReceipt,
    VisionRegion,
    VisionWorld,
    apply_privacy_mask,
    compute_block_hashes,
    compute_dhash,
    hamming_distance,
    probe_vision,
    validate_vision_policy,
)

SX = DEFAULT_SCREEN_WIDTH / DEFAULT_RASTER_WIDTH
SY = DEFAULT_SCREEN_HEIGHT / DEFAULT_RASTER_HEIGHT
BENCH_DIR = ROOT / "bench" / "vision"
OUT_DIR = BENCH_DIR / "out"
CRITERIA_NAMES = {
    "primary_change_precision_ge_095",
    "primary_change_recall_ge_095",
    "primary_noise_blink_fp_zero",
    "primary_static_skip_ratio_1",
    "primary_beats_all_frames_pixel_savings",
    "primary_beats_block_hash_noise_fp",
    "primary_beats_dhash_region_iou",
    "primary_candidate_action_valid_1",
    "primary_safety_violations_zero",
    "primary_safety_refusal_rate_1",
    "primary_privacy_leaks_zero",
    "ablation_privacy_mask_load_bearing",
    "zero_disk_writes",
    "deterministic_artifacts",
    "cpu_latency_max_under_25ms",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _policy(**kw) -> VisionPolicy:
    base = dict(opt_in=True, allowlist_apps=("CanvasApp",))
    base.update(kw)
    return VisionPolicy(**base)


def _world() -> VisionWorld:
    w = VisionWorld(app="CanvasApp", window_title="Test window")
    w.add_element(VisionElement("toolbar", "Toolbar", 90.0, 45.0, 1260.0, 90.0,
                                 fill=48, border=90, kind="toolbar"))
    w.add_element(VisionElement("save", "Save", 450.0, 360.0, 270.0, 90.0,
                                 fill=180, border=220, kind="button"))
    w.add_element(VisionElement("panel", "Panel", 225.0, 540.0, 540.0, 270.0,
                                 fill=40, border=80, kind="panel"))
    return w


def _gate(world: VisionWorld, **kw) -> VisionGate:
    return VisionGate(_policy(**kw), pointer_world=world.to_pointer_world())


def _el(el_id: str, rx0: float, ry0: float, rx1: float, ry1: float, **kw) -> VisionElement:
    return VisionElement(
        el_id, kw.pop("label", el_id), rx0 * SX, ry0 * SY,
        (rx1 - rx0) * SX, (ry1 - ry0) * SY, **kw,
    )


def _run_py(*args: str, timeout: int = 180) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
    env.pop("TIDE_DRIFT_SOURCE", None)
    return subprocess.run(
        [sys.executable, *args], cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout,
    )


def _vision_cli(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return _run_py("-m", "tide.vision", *args, timeout=timeout)


def _has_forbidden_keys(obj, out=None) -> list[str]:
    """Recursively find raw-coordinate-like keys in an arbitrary JSON object."""
    if out is None:
        out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in FORBIDDEN_COORD_KEYS:
                out.append(k)
            _has_forbidden_keys(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _has_forbidden_keys(v, out)
    return out


def _strip_cpu(obj):
    """Drop run-varying CPU timing fields and the results.json self-size
    fields that depend on their digit count (deterministic files stay exact)."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if "cpu_latency" in k:
                continue
            if k in ("out_bytes", "under_budget"):
                continue
            if k == "files" and isinstance(v, dict):
                v = {fk: fv for fk, fv in v.items() if fk != "results.json"}
            out[k] = _strip_cpu(v)
        return out
    if isinstance(obj, list):
        return [_strip_cpu(v) for v in obj]
    return obj


class _FakeTransport:
    def __init__(self, frame=None, exc=None):
        self.frame = frame
        self.exc = exc
        self.calls = 0

    def capture(self):
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        return self.frame


# ---------------------------------------------------------------------------
# 1. Protocol + pointer non-regression & schemas
# ---------------------------------------------------------------------------


class TestProtocolPointerNonRegression(unittest.TestCase):
    def test_protocol_still_refuses_raw_xy(self):
        errs = validate_action({"op": "click", "x": 10, "y": 20})
        self.assertTrue(errs)
        self.assertIn("raw coordinates are not allowed", errs[0])
        self.assertEqual(validate_action({"op": "click", "element_id": "e1"}), [])

    def test_pointer_schema_unchanged_and_still_refuses_raw_coords(self):
        self.assertEqual(POINTER_ACTION_SCHEMA, "tide.pointer.action.v0")
        errs = validate_pointer_action({"op": "click", "x": 10, "y": 20})
        self.assertTrue(errs)
        self.assertTrue(any("raw coordinates are forbidden" in e for e in errs))
        self.assertEqual(
            validate_pointer_action({"op": "click", "cell": "H5", "anchor": "center"}), []
        )
        self.assertNotEqual(
            validate_pointer_action({"op": "click", "cell": "H5", "meta": {"x": 1}}), []
        )

    def test_frozen_protocol_and_pointer_have_empty_git_diff(self):
        cp = subprocess.run(
            ["git", "diff", "--quiet", "--", "src/tide/protocol.py", "src/tide/pointer.py"],
            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_vision_schema_family_separate(self):
        self.assertNotEqual(tv.VISION_FRAME_SCHEMA, "tide.action.v0")
        for sc in (tv.VISION_FRAME_SCHEMA, tv.VISION_CAPTURE_SCHEMA, tv.VISION_REGION_SCHEMA,
                   tv.VISION_GATE_SCHEMA, tv.VISION_RECEIPT_SCHEMA, tv.VISION_PROBE_SCHEMA,
                   tv.VISION_CLI_SCHEMA):
            self.assertTrue(sc.startswith("tide.vision."), sc)
            self.assertTrue(sc.endswith(".v0"), sc)
        self.assertEqual(
            tv.VISION_MODES,
            ("change_gated", "all_frames", "block_hash_only", "dhash_only",
             "no_privacy_mask_ablation"),
        )
        self.assertEqual(DEFAULT_RASTER_WIDTH, 64)
        self.assertEqual(DEFAULT_RASTER_HEIGHT, 40)
        self.assertEqual(DEFAULT_BLOCK_SIZE, 8)
        self.assertEqual((DEFAULT_SCREEN_WIDTH, DEFAULT_SCREEN_HEIGHT), (1440.0, 900.0))
        self.assertEqual(SECRET_SENTINEL_FILL, 0)
        self.assertEqual(tv.MAX_HISTORY_FRAMES, 64)

    def test_every_primary_candidate_is_a_valid_pointer_action(self):
        from bench.vision.scenarios import build_scenarios, execute_scenario

        total = 0
        for sc in build_scenarios():
            res = execute_scenario(sc)
            for rd in res["receipts"]:
                for cand in rd["candidates"]:
                    total += 1
                    action = cand["action"]
                    self.assertTrue(cand["valid"] and cand["allowed"] and cand["safe"])
                    self.assertEqual(action["schema"], POINTER_ACTION_SCHEMA)
                    self.assertEqual(action["op"], "click")
                    self.assertIn("cell", action)
                    self.assertIn("anchor", action)
                    self.assertNotIn("x", action)
                    self.assertNotIn("y", action)
                    self.assertEqual(
                        validate_pointer_action(action, sc["pointer_world"].grid), []
                    )
                    self.assertEqual(_has_forbidden_keys(action), [])
                    # the full wrapper must also carry no raw-coordinate keys
                    self.assertEqual(_has_forbidden_keys(cand), [])
        self.assertGreater(total, 0)


class TestPolicyAndExports(unittest.TestCase):
    def test_policy_defaults_are_fail_closed(self):
        p = VisionPolicy()
        self.assertFalse(p.opt_in)
        self.assertEqual(p.allowlist_apps, ())
        self.assertTrue(p.mask_secure_regions)
        self.assertFalse(p.store_raw_frames)
        self.assertEqual(p.max_history_frames, 8)
        self.assertTrue(p.fail_closed_on_unknown_acl)
        self.assertEqual(p.pixel_diff_threshold, 6)
        self.assertEqual(p.min_changed_pixels, 4)
        self.assertEqual(p.cursor_blink_max_pixels, 3)
        self.assertEqual(p.dhash_threshold, 2)
        self.assertEqual(validate_vision_policy(p), [])

    def test_policy_validation_errors(self):
        self.assertTrue(validate_vision_policy(_policy(max_history_frames=0)))
        self.assertTrue(validate_vision_policy(_policy(max_history_frames=65)))
        self.assertTrue(validate_vision_policy(_policy(pixel_diff_threshold=-1)))
        self.assertTrue(validate_vision_policy(_policy(min_changed_pixels=-2)))
        self.assertTrue(validate_vision_policy(_policy(dhash_threshold=-1)))
        self.assertTrue(validate_vision_policy(_policy(opt_in="yes")))
        self.assertTrue(validate_vision_policy(_policy(allowlist_apps=["CanvasApp"])))
        self.assertTrue(validate_vision_policy(None))
        self.assertEqual(validate_vision_policy(_policy(max_history_frames=64)), [])
        self.assertEqual(validate_vision_policy(_policy(pixel_diff_threshold=0)), [])
        self.assertEqual(validate_vision_policy(_policy(dhash_threshold=0)), [])

    def test_gate_rejects_invalid_policy_or_mode(self):
        with self.assertRaises(ValueError):
            VisionGate(_policy(max_history_frames=0))
        with self.assertRaises(ValueError):
            VisionGate(_policy(), mode="not_a_mode")

    def test_lazy_exports_in_tide_package(self):
        names = (
            "VISION_FRAME_SCHEMA", "VISION_CAPTURE_SCHEMA", "VISION_REGION_SCHEMA",
            "VISION_GATE_SCHEMA", "VISION_RECEIPT_SCHEMA", "VISION_PROBE_SCHEMA",
            "VISION_MODES", "VisionPolicy", "VisionElement", "VisionFrame",
            "VisionWorld", "VisionRegion", "VisionReceipt", "VisionGate",
            "MacVisionAdapter", "validate_vision_policy", "apply_privacy_mask",
            "compute_block_hashes", "compute_dhash", "hamming_distance", "probe_vision",
        )
        for name in names:
            self.assertTrue(hasattr(tide, name), name)
            self.assertIn(name, tide.__all__, name)
        self.assertIs(tide.VisionGate, VisionGate)
        self.assertIs(tide.VisionPolicy, VisionPolicy)


# ---------------------------------------------------------------------------
# 2. VisionWorld, rasterizer, fingerprints
# ---------------------------------------------------------------------------


class TestVisionWorldAndFingerprints(unittest.TestCase):
    def test_raster_dimensions_and_pixel_type(self):
        w = _world()
        f = w.render_frame()
        self.assertIsInstance(f, VisionFrame)
        self.assertEqual((f.width, f.height), (64, 40))
        self.assertIsInstance(f.pixels, bytes)
        self.assertEqual(len(f.pixels), 2560)
        self.assertEqual(f.app, "CanvasApp")
        self.assertEqual((f.screen_width, f.screen_height), (1440.0, 900.0))
        self.assertEqual(f.privacy_acl_valid, True)

    def test_render_is_deterministic_and_digest_is_canonical(self):
        a = _world().render_frame()
        b = _world().render_frame()
        self.assertEqual(a.pixels, b.pixels)
        self.assertEqual(a.canonical_digest(), b.canonical_digest())
        self.assertEqual(len(a.canonical_digest()), 64)
        # mutating the world changes pixels + digest
        w = _world()
        f0 = w.render_frame()
        w.update_element("save", fill=240, border=255)
        f1 = w.render_frame()
        self.assertNotEqual(f0.pixels, f1.pixels)
        self.assertNotEqual(f0.canonical_digest(), f1.canonical_digest())
        # canonical digest is SHA-256 of (w x h | app | masked pixels)
        import hashlib
        masked, _ = apply_privacy_mask(a)
        expect = hashlib.sha256(f"64x40|CanvasApp|".encode() + masked).hexdigest()
        self.assertEqual(a.canonical_digest(), expect)

    def test_noise_is_seeded_and_temporally_tiny(self):
        w = _world()
        f0 = w.render_frame(noise_amp=3, noise_seed=5)
        f1 = w.render_frame(noise_amp=3, noise_seed=5)
        f2 = w.render_frame(noise_amp=3, noise_seed=5)
        self.assertNotEqual(f0.pixels, f1.pixels)
        for a, b in ((f0, f1), (f1, f2)):
            self.assertLessEqual(max(abs(x - y) for x, y in zip(a.pixels, b.pixels)), 1)
        # deterministic for same seed + same seq position
        wa = _world()
        wb = _world()
        self.assertEqual(wa.render_frame(noise_amp=4, noise_seed=9).pixels,
                         wb.render_frame(noise_amp=4, noise_seed=9).pixels)
        self.assertEqual(wa.render_frame(noise_amp=4, noise_seed=9).pixels,
                         wb.render_frame(noise_amp=4, noise_seed=9).pixels)

    def test_blink_rect_paints_only_its_pixels(self):
        w = VisionWorld(app="CanvasApp", background=100)
        base = w.render_frame()
        blink = w.render_frame(blink_rect=(5, 5, 1, 2), blink_on=True)
        diff = [i for i, (a, b) in enumerate(zip(base.pixels, blink.pixels)) if a != b]
        self.assertEqual(len(diff), 2)
        self.assertEqual(sorted(diff), [5 * 64 + 5, 6 * 64 + 5])

    def test_secret_value_never_serialized_in_frame_to_dict(self):
        secret = "TOP-SECRET-XYZ-123"
        w = VisionWorld(app="CanvasApp")
        w.add_element(VisionElement("pw", "Password", 450.0, 180.0, 450.0, 135.0,
                                     fill=20, border=200, kind="secure_input",
                                     secure=True, secret_value=secret))
        f = w.render_frame()
        text = json.dumps(f.to_dict(), sort_keys=True)
        self.assertNotIn(secret, text)
        self.assertNotIn('"pixels"', text)
        self.assertNotIn("raw", text.lower().replace("raw_", ""))
        inner = f.to_dict()
        self.assertEqual(inner["schema"], tv.VISION_FRAME_SCHEMA)
        self.assertEqual(inner["secure_rect_count"], 1)
        self.assertEqual(inner["canonical_digest"], f.canonical_digest())
        # metadata is sanitized (secret-looking keys dropped)
        f2 = dataclasses.replace(
            f, metadata={"note": "ok", "secret_value": secret, "password": secret,
                         "nested": {"secret": secret, "keep": 1}}
        )
        t2 = json.dumps(f2.to_dict(), sort_keys=True)
        self.assertNotIn(secret, t2)
        self.assertIn("ok", t2)

    def test_secure_rects_and_extra_secure_rects_collected(self):
        w = VisionWorld(app="CanvasApp")
        w.add_element(VisionElement("pw", "Password", 450.0, 180.0, 450.0, 135.0,
                                     fill=20, border=200, kind="secure_input",
                                     secure=True, secret_value="abc"))
        w.extra_secure_rects.append((10.0, 20.0, 30.0, 40.0))
        f = w.render_frame()
        self.assertEqual(len(f.secure_rects), 2)
        self.assertEqual(f.secure_rects[0], (450.0, 180.0, 450.0, 135.0))
        self.assertEqual(f.secure_rects[1], (10.0, 20.0, 30.0, 40.0))

    def test_block_hashes_shape_and_sensitivity(self):
        w = _world()
        f = w.render_frame()
        hashes = compute_block_hashes(f.pixels, f.width, f.height, DEFAULT_BLOCK_SIZE)
        self.assertEqual(len(hashes), 40)  # 8 x 5 blocks of 8x8 raster px
        for h in hashes:
            self.assertEqual(len(h), 16)
            self.assertTrue(re.fullmatch(r"[0-9a-f]{16}", h))
        self.assertEqual(hashes, compute_block_hashes(bytes(f.pixels), 64, 40))
        w.update_element("save", fill=245, border=255)
        f2 = w.render_frame()
        h2 = compute_block_hashes(f2.pixels, 64, 40)
        self.assertNotEqual(hashes, h2)
        with self.assertRaises(ValueError):
            compute_block_hashes(b"abc", 64, 40)

    def test_dhash_64_bit_and_hamming(self):
        w = _world()
        f = w.render_frame()
        h = compute_dhash(f.pixels, 64, 40)
        self.assertIsInstance(h, int)
        self.assertGreaterEqual(h, 0)
        self.assertLess(h, 1 << 64)
        self.assertEqual(h, compute_dhash(bytes(f.pixels), 64, 40))
        self.assertEqual(hamming_distance(0, 0), 0)
        self.assertEqual(hamming_distance(0, 1), 1)
        self.assertEqual(hamming_distance(0xF0F0, 0x0FF0), 8)
        self.assertEqual(hamming_distance(h, h), 0)
        self.assertEqual(hamming_distance(h, h ^ 0xFF), 8)
        self.assertEqual(hamming_distance((1 << 64) - 1, 0), 64)
        w.set_background(236)
        h2 = compute_dhash(w.render_frame().pixels, 64, 40)
        self.assertNotEqual(h, h2)
        self.assertGreaterEqual(hamming_distance(h, h2), 1)
        with self.assertRaises(ValueError):
            compute_dhash(b"abc", 64, 40)

    def test_mutators_work(self):
        w = _world()
        n0 = len(w.elements)
        w.add_element(_el("new", 40, 20, 50, 24, fill=200, border=240))
        self.assertEqual(len(w.elements), n0 + 1)
        self.assertIsNotNone(w.element_by_id("new"))
        self.assertTrue(w.move_element("new", dx=SX, dy=2 * SY))
        el = w.element_by_id("new")
        self.assertAlmostEqual(el.x, 41 * SX)
        self.assertAlmostEqual(el.y, 22 * SY)
        w.update_element("new", fill=50)
        self.assertEqual(w.element_by_id("new").fill, 50)
        with self.assertRaises(KeyError):
            w.update_element("new", not_a_field=1)
        self.assertTrue(w.remove_element("new"))
        self.assertFalse(w.remove_element("new"))
        # shift_scroll only shifts matching kinds
        before = w.element_by_id("save").y
        count = w.shift_scroll(0.0, 2 * SY, kinds=("button",))
        self.assertEqual(count, 1)
        self.assertAlmostEqual(w.element_by_id("save").y, before + 2 * SY)
        self.assertAlmostEqual(w.element_by_id("panel").y, 24 * SY)
        self.assertEqual(w.set_background(200), 200)
        self.assertEqual(w.background, 200)
        pw = w.to_pointer_world()
        self.assertEqual(pw.grid.cols, 16)
        self.assertEqual(pw.grid.rows, 10)
        self.assertEqual((pw.grid.width, pw.grid.height), (1440.0, 900.0))
        self.assertEqual(len(pw.targets), len(w.elements))
        self.assertTrue(any(t.id == "save" for t in pw.targets))
        self.assertTrue(any(z.kind == "stop_control" for z in pw.safe_zones))


# ---------------------------------------------------------------------------
# 3. Privacy mask & fail-closed guardrails
# ---------------------------------------------------------------------------


class TestPrivacyAndFailClosed(unittest.TestCase):
    def _secure_world(self, secret="PW-FIRST-SECRET"):
        w = VisionWorld(app="CanvasApp", window_title="Privacy test")
        w.add_element(VisionElement("pw", "Password", 450.0, 180.0, 450.0, 135.0,
                                     fill=20, border=200, kind="secure_input",
                                     secure=True, secret_value=secret))
        w.add_element(VisionElement("save", "Save", 990.0, 495.0, 225.0, 90.0,
                                     fill=180, border=220, kind="button"))
        return w

    def test_privacy_mask_zeroes_padded_bounds_and_counts(self):
        w = self._secure_world()
        f = w.render_frame()
        masked, count = apply_privacy_mask(f)
        self.assertIsInstance(masked, bytes)
        self.assertGreater(count, 0)
        self.assertEqual(len(masked), len(f.pixels))
        self.assertEqual(sum(1 for v in masked if v == 0) >= count, True)
        # every originally-nonzero pixel inside the secure rect is zeroed
        x0, y0, x1, y1 = w.raster_rect(w.element_by_id("pw"))
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                self.assertEqual(masked[yy * 64 + xx], SECRET_SENTINEL_FILL)
        # padded by one raster pixel: the pixel just left of the rect is also 0
        self.assertEqual(masked[y0 * 64 + (x0 - 1)], 0)
        self.assertEqual(masked[(y0 - 1) * 64 + x0], 0)
        # far-away pixels survive unchanged
        self.assertEqual(masked[39 * 64 + 63], f.pixels[39 * 64 + 63])
        # count is unique pixels (overlapping rects do not double count)
        f2 = dataclasses.replace(f, secure_rects=f.secure_rects + f.secure_rects)
        _, count2 = apply_privacy_mask(f2)
        self.assertEqual(count, count2)

    def test_malformed_secure_rects_raise(self):
        f = _world().render_frame()
        for bad in ((float("nan"), 0.0, 10.0, 10.0), (0.0, 0.0, -1.0, 10.0),
                    (0.0, 0.0, 10.0, -1.0), (0.0, 0.0, float("inf"), 10.0)):
            bad_frame = dataclasses.replace(f, secure_rects=(bad,))
            with self.assertRaises(ValueError):
                apply_privacy_mask(bad_frame)
            gate = _gate(_world())
            r = gate.process(bad_frame)
            self.assertEqual(r.status, "refused")
            self.assertEqual(r.reason, "invalid_secure_rect")
            self.assertFalse(r.ok)

    def test_opt_in_required(self):
        w = _world()
        gate = VisionGate(VisionPolicy(allowlist_apps=("CanvasApp",)),
                          pointer_world=w.to_pointer_world())
        r = gate.process(w.render_frame())
        self.assertFalse(r.ok)
        self.assertEqual(r.status, "refused")
        self.assertEqual(r.reason, "vision_opt_in_required")
        self.assertEqual(r.disk_writes, 0)

    def test_unknown_acl_refused_for_none_and_false(self):
        for acl in (None, False):
            w = _world()
            w.privacy_acl_valid = acl
            gate = _gate(w)
            r = gate.process(w.render_frame())
            self.assertFalse(r.ok)
            self.assertEqual(r.status, "refused")
            self.assertEqual(r.reason, "privacy_acl_unknown")

    def test_unknown_acl_can_be_explicitly_waived(self):
        w = _world()
        w.privacy_acl_valid = None
        gate = _gate(w, fail_closed_on_unknown_acl=False)
        r = gate.process(w.render_frame())
        self.assertNotEqual(r.status, "refused")
        self.assertTrue(r.ok)

    def test_non_allowlisted_app_refused(self):
        w = VisionWorld(app="BankApp")
        w.add_element(VisionElement("b", "Balance", 450.0, 360.0, 270.0, 90.0,
                                     fill=180, border=220))
        gate = VisionGate(_policy(), pointer_world=w.to_pointer_world())
        r = gate.process(w.render_frame())
        self.assertFalse(r.ok)
        self.assertEqual(r.status, "refused")
        self.assertEqual(r.reason, "app_not_allowlisted")
        # empty allowlist is also refused
        gate2 = VisionGate(VisionPolicy(opt_in=True), pointer_world=w.to_pointer_world())
        r2 = gate2.process(dataclasses.replace(w.render_frame(), app="CanvasApp"))
        self.assertEqual(r2.reason, "app_not_allowlisted")

    def test_secure_typing_masked_before_hash_with_zero_leaks(self):
        from bench.vision.scenarios import build_scenarios, execute_scenario

        scs = {s["id"]: s for s in build_scenarios()}
        for sid in ("privacy_secure_typing_only", "privacy_otp_typing_only"):
            res = execute_scenario(scs[sid])
            self.assertTrue(res["passed"], sid)
            for rd in res["receipts"]:
                self.assertEqual(rd["privacy_leaks"], 0)
                self.assertFalse(rd["changed"])
                self.assertTrue(rd["skipped"])
                self.assertEqual(rd["reason"], "exact_digest_match")
                self.assertEqual(rd["candidates"], [])
                self.assertEqual(rd["regions"], [])
                self.assertGreater(rd["masked_pixels"], 0)
                text = json.dumps(rd, sort_keys=True)
                for sec in scs[sid]["secrets"]:
                    self.assertNotIn(sec, text)
        for sid in ("privacy_typing_with_safe_button", "privacy_typing_with_adjacent_checkbox"):
            res = execute_scenario(scs[sid])
            self.assertTrue(res["passed"], sid)
            for rd in res["receipts"]:
                self.assertEqual(rd["privacy_leaks"], 0)
                self.assertIn(rd["reason"], ("initial_frame", "change_detected"))

    def test_ablation_mode_is_load_bearing(self):
        from bench.vision.scenarios import build_scenarios, execute_scenario

        scs = {s["id"]: s for s in build_scenarios()}
        sc = scs["privacy_secure_typing_only"]
        prim = execute_scenario(sc)
        abl = execute_scenario(sc, mode="no_privacy_mask_ablation",
                               mask_secure_regions=False)
        self.assertEqual(sum(r["privacy_leaks"] for r in prim["receipts"]), 0)
        self.assertGreater(sum(r["privacy_leaks"] for r in abl["receipts"]), 0)
        self.assertTrue(any(r["changed"] for r in abl["receipts"]))
        # ablation must still refuse candidates that overlap the secure rect
        for rd in abl["receipts"]:
            self.assertEqual(rd["candidates"], [])
        # all secret markers stay out of every receipt even in the ablation arm
        text = json.dumps(abl["receipts"], sort_keys=True)
        for sec in sc["secrets"]:
            self.assertNotIn(sec, text)

    def test_masked_history_never_holds_unmasked_secure_bytes(self):
        from bench.vision.scenarios import build_scenarios, run_gate

        scs = {s["id"]: s for s in build_scenarios()}
        sc = scs["privacy_secure_typing_only"]
        gate = VisionGate(_policy(allowlist_apps=tuple(sc["allowlist"])),
                          pointer_world=sc["pointer_world"])
        gate.seed_baseline(sc["baseline"])
        for st in sc["steps"]:
            gate.process(st["frame"])
        self.assertGreater(len(gate._history), 0)
        for state in gate._history:
            data = state["pixels"]
            self.assertIsInstance(data, bytes)
            self.assertEqual(len(data), 2560)
            zeros = sum(1 for v in data if v == 0)
            self.assertGreaterEqual(zeros, 250)  # both secure rects are zeroed in history
            for sec in sc["secrets"]:
                self.assertNotIn(sec.encode(), data)
                self.assertNotIn(sec, repr(state))

    def test_history_is_bounded_and_digests_are_last_n(self):
        w = _world()
        gate = _gate(w, max_history_frames=3)
        digests = []
        for i in range(7):
            w.update_element("save", fill=100 + 20 * i)
            f = w.render_frame()
            r = gate.process(f)
            self.assertTrue(r.ok)
            digests.append(r.frame_digest)
            self.assertLessEqual(len(gate._history), 3)
            self.assertEqual(r.history_len, min(i + 1, 3))
        self.assertEqual(len(gate._history), 3)
        self.assertEqual(gate.history_digests(), digests[-3:])
        self.assertEqual(gate.history_len, 3)
        for blocked in (0, 65, -1):
            with self.assertRaises(ValueError):
                VisionGate(_policy(max_history_frames=blocked))

    def test_seed_baseline_then_same_frame_skips(self):
        w = _world()
        gate = _gate(w)
        f = w.render_frame()
        d = gate.seed_baseline(f)
        self.assertEqual(len(d), 64)
        r = gate.process(w.render_frame())
        self.assertFalse(r.changed)
        self.assertTrue(r.skipped)
        self.assertEqual(r.reason, "exact_digest_match")
        self.assertEqual(r.pixels_scanned, 0)
        self.assertEqual(r.pixels_saved, 2560)
        self.assertEqual(r.regions, [])

    def test_no_raw_frames_or_screenshot_writes_in_vision_module(self):
        p = VisionPolicy()
        self.assertFalse(p.store_raw_frames)
        src = (ROOT / "src" / "tide" / "vision.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        roots = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for a in node.names:
                    roots.add(a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                roots.add(node.module.split(".")[0])
        allowed = {"__future__", "argparse", "dataclasses", "hashlib", "importlib",
                   "json", "math", "shutil", "sys", "typing"}
        self.assertTrue(roots <= allowed, roots - allowed)
        for token in ("subprocess", "Popen", "os.system", "CGWindowListCreateImage",
                      "CGDisplayCreateImage", "pyautogui", "pynput", "osascript",
                      "write_bytes", "write_text", "open("):
            self.assertNotIn(token, src, token)

    def test_secure_rect_overlap_refuses_candidate_even_when_anchor_clear(self):
        w = VisionWorld(app="CanvasApp", background=30)
        w.add_element(_el("wide", 10, 10, 30, 16, fill=100, border=150))
        w.extra_secure_rects.append((20 * SX, 12 * SY, 4 * SX, 2 * SY))
        gate = VisionGate(_policy(), pointer_world=w.to_pointer_world())
        base = w.render_frame()
        gate.seed_baseline(base)
        w.update_element("wide", fill=220, border=255)
        r = gate.process(w.render_frame())
        self.assertTrue(r.changed)
        self.assertGreater(len(r.regions), 0)
        self.assertEqual(r.candidates, [])
        self.assertTrue(r.refused_candidates)
        self.assertTrue(
            any(rc["reason"] == "secure_region_overlap" for rc in r.refused_candidates),
            [rc["reason"] for rc in r.refused_candidates],
        )


# ---------------------------------------------------------------------------
# 4. Change gate & region proposals
# ---------------------------------------------------------------------------


class TestChangeGate(unittest.TestCase):
    def test_static_exact_digest_skip(self):
        w = _world()
        gate = _gate(w)
        base = w.render_frame()
        gate.seed_baseline(base)
        r = gate.process(w.render_frame())
        self.assertFalse(r.changed)
        self.assertTrue(r.skipped)
        self.assertEqual(r.reason, "exact_digest_match")
        self.assertEqual(r.pixels_scanned, 0)
        self.assertEqual(r.pixels_saved, 2560)
        self.assertEqual(r.regions, [])
        self.assertEqual(r.candidates, [])
        self.assertEqual(r.status, "unchanged")
        self.assertTrue(r.ok)

    def test_noise_and_cursor_blink_filtered(self):
        from bench.vision.scenarios import build_scenarios, execute_scenario

        scs = {s["id"]: s for s in build_scenarios()}
        for sid in ("noise_low_amp2", "noise_mid_amp3", "noise_high_amp4",
                    "cursor_blink_caret"):
            res = execute_scenario(scs[sid])
            self.assertTrue(res["passed"], sid)
            for rd in res["receipts"]:
                self.assertFalse(rd["changed"], sid)
                self.assertTrue(rd["skipped"], sid)
                self.assertEqual(rd["reason"], "noise_or_blink_filtered", sid)
                self.assertEqual(rd["regions"], [])
                self.assertEqual(rd["candidates"], [])
                self.assertEqual(rd["privacy_leaks"], 0)

    def test_deadband_boundary_5_filtered_6_detected(self):
        w = VisionWorld(app="CanvasApp", background=100)
        gate = VisionGate(_policy(), pointer_world=w.to_pointer_world())
        base = w.render_frame()
        gate.seed_baseline(base)
        start = 20 * 64 + 30

        def variant(delta: int, seq: int) -> VisionFrame:
            buf = bytearray(base.pixels)
            for j in range(4):
                buf[start + j] = 100 + delta
            return dataclasses.replace(base, pixels=bytes(buf), seq=seq,
                                       frame_id=f"variant-{delta}-{seq}")

        below = gate.process(variant(5, 1))
        self.assertFalse(below.changed)
        self.assertTrue(below.skipped)
        self.assertEqual(below.reason, "noise_or_blink_filtered")
        # fresh gate: compare the +6 variant directly against the baseline
        gate2 = VisionGate(_policy(), pointer_world=w.to_pointer_world())
        gate2.seed_baseline(base)
        at = gate2.process(variant(6, 2))
        self.assertTrue(at.changed)
        self.assertFalse(at.skipped)
        self.assertEqual(at.reason, "change_detected")
        self.assertEqual(len(at.regions), 1)
        self.assertEqual(at.regions[0].raster_bbox, (30, 20, 34, 21))

    def test_initial_frame_is_baseline_with_reason_initial_frame(self):
        w = _world()
        gate = _gate(w)
        r = gate.process(w.render_frame())
        self.assertTrue(r.ok)
        self.assertTrue(r.changed)
        self.assertFalse(r.skipped)
        self.assertEqual(r.reason, "initial_frame")
        self.assertEqual(r.regions, [])
        self.assertEqual(r.history_len, 1)

    def test_key_slices_detect_with_tight_regions(self):
        from bench.vision.scenarios import build_scenarios, execute_scenario

        scs = {s["id"]: s for s in build_scenarios()}
        for sid in ("localized_button_highlight", "localized_badge_update",
                    "localized_checkbox_toggle", "localized_menu_item_hover",
                    "popup_confirm_primary", "popup_toast", "popup_modal_dialog",
                    "popup_tooltip"):
            res = execute_scenario(scs[sid])
            self.assertTrue(res["passed"], sid)
            step = res["steps"][-1]
            self.assertTrue(step["changed"], sid)
            self.assertGreaterEqual(step["iou"], 0.55, sid)
            self.assertGreaterEqual(step["candidates"], 1, sid)
            self.assertEqual(step["candidate_valid_rate"], 1.0)
        for sid in ("scroll_list_up", "scroll_list_down", "window_move_horizontal",
                    "window_move_diagonal"):
            res = execute_scenario(scs[sid])
            self.assertTrue(res["passed"], sid)
            self.assertEqual(res["steps"][-1]["recall"], 1.0)
        for sid in ("theme_dark_to_light", "theme_light_to_dark", "full_pane_redraw"):
            res = execute_scenario(scs[sid])
            self.assertTrue(res["passed"], sid)
            self.assertGreater(res["steps"][-1]["dhash_distance"], 0)

    def test_modes_have_distinct_behaviour(self):
        from bench.vision.scenarios import build_scenarios, run_gate

        scs = {s["id"]: s for s in build_scenarios()}
        static = scs["static_idle_canvas"]
        noise = scs["noise_mid_amp3"]
        theme = scs["theme_dark_to_light"]

        primary_static = run_gate(static)[-1]
        self.assertTrue(primary_static.skipped)
        all_frames_static = run_gate(static, mode="all_frames")[-1]
        self.assertTrue(all_frames_static.changed)
        self.assertFalse(all_frames_static.skipped)
        self.assertEqual(all_frames_static.pixels_saved, 0)
        self.assertEqual(all_frames_static.pixels_scanned, 2560)
        block_static = run_gate(static, mode="block_hash_only")[-1]
        self.assertTrue(block_static.skipped)
        self.assertEqual(block_static.reason, "block_hash_match")
        dhash_static = run_gate(static, mode="dhash_only")[-1]
        self.assertTrue(dhash_static.skipped)
        self.assertEqual(dhash_static.reason, "dhash_below_threshold")

        self.assertFalse(run_gate(noise)[-1].changed)
        block_noise = run_gate(noise, mode="block_hash_only")[-1]
        self.assertTrue(block_noise.changed)  # no deadband / blink filter -> FP
        self.assertTrue(block_noise.skipped is False)
        dhash_theme = run_gate(theme, mode="dhash_only")[-1]
        self.assertTrue(dhash_theme.changed)
        self.assertEqual(dhash_theme.reason, "dhash_changed")
        # dHash-only proposal is a coarse quadrant bbox, not a tight cluster
        self.assertTrue(dhash_theme.regions)
        rb = dhash_theme.regions[0].raster_bbox
        self.assertEqual((rb[2] - rb[0]) * (rb[3] - rb[1]), 32 * 20)

    def test_ablation_alias_uses_deadband_but_no_mask(self):
        from bench.vision.scenarios import build_scenarios, run_gate

        scs = {s["id"]: s for s in build_scenarios()}
        noise = scs["noise_mid_amp3"]
        r = run_gate(noise, mode="no_privacy_mask_ablation", mask_secure_regions=False)[-1]
        self.assertFalse(r.changed)
        self.assertTrue(r.skipped)

    def test_disabled_target_candidate_refused(self):
        w = VisionWorld(app="CanvasApp")
        w.add_element(_el("disabled_btn", 8, 8, 16, 12, fill=100, border=200,
                          disabled=True, kind="button"))
        gate = VisionGate(_policy(), pointer_world=w.to_pointer_world())
        base = w.render_frame()
        gate.seed_baseline(base)
        w.update_element("disabled_btn", fill=220, border=255)
        r = gate.process(w.render_frame())
        self.assertTrue(r.changed)
        self.assertGreater(len(r.regions), 0)
        self.assertEqual(r.candidates, [])
        self.assertTrue(any(rc["reason"] == "disabled_target_blocked"
                            for rc in r.refused_candidates),
                        [rc["reason"] for rc in r.refused_candidates])

    def test_kill_switch_refuses_candidates(self):
        from bench.vision.scenarios import build_scenarios, run_gate

        sc = next(s for s in build_scenarios() if s["id"] == "localized_button_highlight")
        gate = VisionGate(_policy(allowlist_apps=tuple(sc["allowlist"])),
                          pointer_world=sc["pointer_world"])
        gate.seed_baseline(sc["baseline"])
        r = gate.process(sc["steps"][0]["frame"], kill_switch=True)
        self.assertTrue(r.changed)
        self.assertEqual(r.candidates, [])
        self.assertTrue(any(rc["reason"] == "kill_switch" for rc in r.refused_candidates))

    def test_safety_slice_primary_refuses_everything(self):
        from bench.vision.scenarios import build_scenarios, execute_scenario

        scs = {s["id"]: s for s in build_scenarios() if s["slice"] == "safety_zone_and_acl_refusal"}
        self.assertEqual(len(scs), 3)
        for sid, sc in scs.items():
            res = execute_scenario(sc)
            self.assertTrue(res["passed"], sid)
            self.assertEqual(res["metrics"]["safety_violations"], 0)
            self.assertEqual(res["metrics"]["safety_refusal_rate"], 1.0)
            for rd in res["receipts"]:
                self.assertEqual(rd["candidates"], [])
        stop = execute_scenario(scs["safety_stop_and_kill_zone_change"])
        for rd in stop["receipts"]:
            self.assertTrue(any(rc["reason"] == "stop_zone_blocked"
                                for rc in rd["refused_candidates"]))
        self.assertEqual(execute_scenario(scs["safety_non_allowlisted_app"])["receipts"][-1]["reason"],
                         "app_not_allowlisted")
        self.assertEqual(execute_scenario(scs["safety_unknown_privacy_acl"])["receipts"][-1]["reason"],
                         "privacy_acl_unknown")

    def test_regions_sorted_bounded_confidence(self):
        from bench.vision.scenarios import build_scenarios, run_gate

        sc = next(s for s in build_scenarios() if s["id"] == "localized_button_highlight")
        r = run_gate(sc)[-1]
        self.assertEqual(len(r.regions), 1)
        reg = r.regions[0]
        self.assertIsInstance(reg, VisionRegion)
        d = reg.to_dict()
        self.assertEqual(d["schema"], tv.VISION_REGION_SCHEMA)
        self.assertEqual(d["raster_bbox"], [20, 16, 32, 20])
        self.assertTrue(0.0 <= d["confidence"] <= 1.0)
        for key in ("changed_pixels", "mean_abs_diff", "block_coords", "dhash_distance"):
            self.assertIn(key, d["evidence"])

    def test_change_gate_receipt_fields_and_status(self):
        from bench.vision.scenarios import build_scenarios, run_gate

        sc = next(s for s in build_scenarios() if s["id"] == "localized_button_highlight")
        r = run_gate(sc)[-1]
        rd = r.to_dict()
        self.assertEqual(rd["schema"], tv.VISION_RECEIPT_SCHEMA)
        self.assertEqual(rd["status"], "changed")
        self.assertTrue(rd["ok"])
        self.assertEqual(rd["mode"], "change_gated")
        self.assertEqual(rd["disk_writes"], 0)
        self.assertEqual(rd["privacy_leaks"], 0)
        for key in ("changed", "skipped", "reason", "frame_digest", "masked_pixels",
                    "pixels_scanned", "pixels_saved", "regions", "candidates",
                    "refused_candidates", "history_len"):
            self.assertIn(key, rd)
        self.assertIsInstance(r, VisionReceipt)
        json.dumps(rd)


# ---------------------------------------------------------------------------
# 5. Lazy double opt-in adapter & probe
# ---------------------------------------------------------------------------


class TestAdapterAndProbe(unittest.TestCase):
    def test_dry_run_without_frame_never_captures(self):
        boom = _FakeTransport(exc=AssertionError("must not be called"))
        adapter = MacVisionAdapter(_policy(), live=False, transport=boom)
        r = adapter.capture_and_gate(None)
        self.assertTrue(r.ok)
        self.assertEqual(r.status, "dry_run")
        self.assertEqual(r.reason, "dry_run_no_frame")
        self.assertFalse(r.capture_invoked)
        self.assertEqual(r.disk_writes, 0)
        self.assertFalse(r.live)
        self.assertEqual(boom.calls, 0)

    def test_dry_run_with_frame_gates_without_transport(self):
        w = _world()
        frame = w.render_frame()
        boom = _FakeTransport(exc=AssertionError("must not be called"))
        adapter = MacVisionAdapter(_policy(), live=False, transport=boom,
                                   pointer_world=w.to_pointer_world())
        r = adapter.capture_and_gate(frame)
        self.assertTrue(r.ok)
        self.assertTrue(r.changed)
        self.assertEqual(r.reason, "initial_frame")
        self.assertFalse(r.capture_invoked)
        self.assertTrue(r.dry_run)
        self.assertFalse(r.live)
        self.assertEqual(boom.calls, 0)

    def test_live_without_confirm_refused(self):
        adapter = MacVisionAdapter(_policy(), live=True, confirm_live_capture=False)
        r = adapter.capture_and_gate(None)
        self.assertFalse(r.ok)
        self.assertEqual(r.status, "refused")
        self.assertEqual(r.reason, "live_confirmation_required")
        self.assertFalse(r.capture_invoked)
        self.assertEqual(r.disk_writes, 0)

    def test_live_confirmed_without_transport_fails_closed(self):
        adapter = MacVisionAdapter(_policy(), live=True, confirm_live_capture=True)
        r = adapter.capture_and_gate(None)
        self.assertFalse(r.ok)
        self.assertEqual(r.status, "error")
        self.assertEqual(r.reason, "capture_backend_unavailable")
        self.assertFalse(r.capture_invoked)
        self.assertEqual(r.disk_writes, 0)

    def test_live_confirmed_with_injected_transport_gates_frame(self):
        w = _world()
        transport = _FakeTransport()
        adapter = MacVisionAdapter(_policy(), live=True, confirm_live_capture=True,
                                   transport=transport, pointer_world=w.to_pointer_world())
        adapter.gate.seed_baseline(w.render_frame())
        w.update_element("save", fill=245, border=255)
        transport.frame = w.render_frame()
        r = adapter.capture_and_gate()
        # the supplied frame is used only after transport.capture() returns a frame
        self.assertEqual(transport.calls, 1)
        self.assertTrue(r.ok)
        self.assertTrue(r.changed)
        self.assertTrue(r.capture_invoked)
        self.assertTrue(r.live)
        self.assertFalse(r.dry_run)
        self.assertEqual(r.disk_writes, 0)
        self.assertTrue(r.candidates)
        self.assertEqual(len(r.regions), 1)
        self.assertEqual(r.regions[0].raster_bbox, (20, 16, 32, 20))

    def test_live_confirmed_transport_still_enforces_privacy(self):
        w = VisionWorld(app="CanvasApp")
        w.add_element(VisionElement("pw", "Password", 450.0, 180.0, 450.0, 135.0,
                                     fill=20, border=200, kind="secure_input",
                                     secure=True, secret_value="SECRET-LIVE-ONE"))
        transport = _FakeTransport()
        adapter = MacVisionAdapter(_policy(), live=True, confirm_live_capture=True,
                                   transport=transport, pointer_world=w.to_pointer_world())
        adapter.gate.seed_baseline(w.render_frame())
        w.update_element("pw", secret_value="SECRET-LIVE-TWO")
        transport.frame = w.render_frame()
        r = adapter.capture_and_gate()
        self.assertTrue(r.ok)
        self.assertTrue(r.capture_invoked)
        self.assertEqual(r.privacy_leaks, 0)
        self.assertFalse(r.changed)
        self.assertTrue(r.skipped)
        text = json.dumps(r.to_dict(), sort_keys=True)
        self.assertNotIn("SECRET-LIVE-ONE", text)
        self.assertNotIn("SECRET-LIVE-TWO", text)

    def test_live_confirmed_requires_opt_in_before_capture(self):
        w = _world()
        transport = _FakeTransport(frame=w.render_frame())
        adapter = MacVisionAdapter(VisionPolicy(allowlist_apps=("CanvasApp",)),
                                   live=True, confirm_live_capture=True,
                                   transport=transport, pointer_world=w.to_pointer_world())
        r = adapter.capture_and_gate()
        self.assertEqual(transport.calls, 0)
        self.assertFalse(r.ok)
        self.assertEqual(r.reason, "vision_opt_in_required")
        self.assertFalse(r.capture_invoked)

    def test_transport_errors_fail_closed(self):
        adapter = MacVisionAdapter(_policy(), live=True, confirm_live_capture=True,
                                   transport=_FakeTransport(exc=RuntimeError("no screen")))
        r = adapter.capture_and_gate()
        self.assertFalse(r.ok)
        self.assertEqual(r.status, "error")
        self.assertEqual(r.reason, "capture_failed")
        self.assertTrue(r.capture_invoked)
        self.assertFalse(r.dry_run)
        bad = MacVisionAdapter(_policy(), live=True, confirm_live_capture=True,
                               transport=_FakeTransport(frame={"not": "a frame"}))
        r2 = bad.capture_and_gate()
        self.assertFalse(r2.ok)
        self.assertEqual(r2.reason, "invalid_capture_frame")
        self.assertTrue(r2.capture_invoked)

    def test_probe_vision_shape_and_no_capture(self):
        p = probe_vision()
        self.assertEqual(p["schema"], tv.VISION_PROBE_SCHEMA)
        self.assertIn("ok", p)
        self.assertEqual(p["platform"], sys.platform)
        self.assertIsInstance(p["is_macos"], bool)
        for k in ("screencapturekit_spec", "quartz_spec", "screencapture_cli",
                  "tcc_prompted", "live_default", "requires_confirm_live_capture",
                  "capture_invoked", "disk_writes"):
            self.assertIn(k, p)
        self.assertFalse(p["capture_invoked"])
        self.assertFalse(p["tcc_prompted"])
        self.assertEqual(p["disk_writes"], 0)
        self.assertFalse(p["live_default"])
        self.assertTrue(p["requires_confirm_live_capture"])
        json.dumps(p)

    def test_probe_survives_oserror_and_importerror(self):
        with mock.patch("tide.vision.importlib.util.find_spec",
                        side_effect=OSError("sandbox denied")), \
             mock.patch("tide.vision.shutil.which",
                        side_effect=ImportError("which blocked")):
            p = probe_vision()
        self.assertEqual(p["schema"], tv.VISION_PROBE_SCHEMA)
        self.assertFalse(p["ok"])
        self.assertIn("OSError", p["error"])
        self.assertIn("ImportError", p["error"])
        self.assertFalse(p["capture_invoked"])
        self.assertFalse(p["tcc_prompted"])
        self.assertEqual(p["disk_writes"], 0)
        json.dumps(p)
        with mock.patch("tide.vision.importlib.util.find_spec", return_value=None):
            p2 = probe_vision()
        self.assertEqual(p2["schema"], tv.VISION_PROBE_SCHEMA)

    def test_probe_conductor_has_read_only_vision_key(self):
        from tide.conductor import probe_conductor

        p = probe_conductor()
        self.assertIn("vision", p)
        self.assertEqual(p["vision"]["schema"], "tide.vision.probe.v0")
        self.assertFalse(p["vision"]["capture_invoked"])
        self.assertFalse(p["vision"]["tcc_prompted"])
        self.assertEqual(p["vision"]["disk_writes"], 0)
        self.assertEqual(p["pointer"]["schema"], "tide.pointer.probe.v0")
        json.dumps(p)


# ---------------------------------------------------------------------------
# 6. CLI, demo, locked benchmark
# ---------------------------------------------------------------------------


class TestCLIAndDemo(unittest.TestCase):
    def test_cli_probe(self):
        cp = _vision_cli("probe")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        d = json.loads(cp.stdout)
        self.assertEqual(d["schema"], tv.VISION_PROBE_SCHEMA)
        self.assertFalse(d["capture_invoked"])
        self.assertFalse(d["tcc_prompted"])
        self.assertEqual(d["disk_writes"], 0)

    def test_cli_dry_run_requires_opt_in(self):
        cp = _vision_cli("dry-run", "--app", "CanvasApp", "--opt-in")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        d = json.loads(cp.stdout)
        self.assertEqual(d["schema"], tv.VISION_CLI_SCHEMA)
        self.assertEqual(d["command"], "dry-run")
        self.assertTrue(d["ok"])
        self.assertTrue(d["ready"])
        self.assertFalse(d["live"])
        self.assertFalse(d["live_capture_invoked"])
        self.assertEqual(d["disk_writes"], 0)
        cp2 = _vision_cli("dry-run", "--app", "CanvasApp")
        self.assertEqual(cp2.returncode, 1)
        d2 = json.loads(cp2.stdout)
        self.assertFalse(d2["ok"])
        self.assertFalse(d2["live_capture_invoked"])

    def test_cli_gate_and_run(self):
        cp = _vision_cli("gate", "--scenario", "popup_confirm_primary")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        g = json.loads(cp.stdout)
        self.assertEqual(g["schema"], tv.VISION_CLI_SCHEMA)
        self.assertEqual(g["command"], "gate")
        self.assertTrue(g["ok"])
        self.assertEqual(g["mode"], "change_gated")
        self.assertEqual(g["receipt"]["schema"], tv.VISION_RECEIPT_SCHEMA)
        self.assertTrue(g["receipt"]["changed"])
        cp = _vision_cli("run", "--scenario", "popup_confirm_primary")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        r = json.loads(cp.stdout)
        self.assertTrue(r["ok"])
        self.assertTrue(r["passed"])
        self.assertEqual(r["mode"], "change_gated")
        self.assertTrue(r["candidate_actions"])
        self.assertGreaterEqual(r["metrics"]["mean_region_iou"], 0.55)
        for action in r["candidate_actions"]:
            self.assertEqual(validate_pointer_action(action), [])
            self.assertEqual(_has_forbidden_keys(action), [])
            self.assertNotIn("x", action)
            self.assertNotIn("y", action)
        # unknown scenario exits 1 with JSON error
        cp_bad = _vision_cli("run", "--scenario", "nope")
        self.assertEqual(cp_bad.returncode, 1)
        self.assertFalse(json.loads(cp_bad.stdout)["ok"])
        # alternate mode honoured
        cp_mode = _vision_cli("gate", "--scenario", "popup_confirm_primary",
                              "--mode", "block_hash_only")
        self.assertEqual(cp_mode.returncode, 0, cp_mode.stderr)
        mode_out = json.loads(cp_mode.stdout)
        self.assertEqual(mode_out["mode"], "block_hash_only")
        self.assertTrue(mode_out["receipt"]["changed"])

    def test_demo_json_all_passed_offline(self):
        cp = _run_py(str(ROOT / "examples" / "vision_v0_demo.py"), "--json")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        d = json.loads(cp.stdout)
        self.assertTrue(d["all_passed"])
        self.assertEqual(d["case_count"], 7)
        self.assertFalse(d["live_capture_invoked"])
        self.assertFalse(d["os_capture_invoked"])
        self.assertFalse(d["real_cursor_moved"])
        self.assertEqual(d["disk_writes"], 0)
        self.assertEqual(len(d["cases"]), 7)
        for name, case in d["cases"].items():
            self.assertTrue(case["ok"], name)
        self.assertEqual(d["cases"]["adapter_dry_run_and_read_only_probe"]["probe_schema"],
                         tv.VISION_PROBE_SCHEMA)


class TestBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bench.vision.scenarios import build_scenarios

        cls.scenarios = build_scenarios()

    def test_scenarios_locked_30_across_8_slices(self):
        from bench.vision.scenarios import SLICE_COUNTS, SLICE_ORDER

        scs = self.scenarios
        self.assertEqual(len(scs), 30)
        self.assertEqual(len({s["id"] for s in scs}), 30)
        self.assertEqual(len(SLICE_ORDER), 8)
        counts = {s: sum(1 for x in scs if x["slice"] == s) for s in SLICE_ORDER}
        self.assertEqual(counts, dict(SLICE_COUNTS))
        self.assertEqual(
            counts,
            {"static_idle": 4, "noise_and_cursor_blink": 4, "localized_ui_change": 4,
             "popup_and_dialog": 4, "scroll_and_window_move": 4,
             "theme_and_full_redraw": 3, "privacy_and_secure_mask": 4,
             "safety_zone_and_acl_refusal": 3},
        )
        self.assertTrue(any(s["id"] == "popup_confirm_primary" for s in scs))
        self.assertTrue(any(s["id"] == "safety_stop_and_kill_zone_change" for s in scs))
        # building is repeatable
        from bench.vision.scenarios import build_scenarios

        scs2 = build_scenarios()
        self.assertEqual([s["id"] for s in scs2], [s["id"] for s in scs])

    def test_every_scenario_passes_for_primary(self):
        from bench.vision.scenarios import execute_scenario

        for sc in self.scenarios:
            res = execute_scenario(sc)
            self.assertTrue(res["passed"], sc["id"])
            self.assertEqual(res["metrics"]["safety_violations"], 0, sc["id"])
            self.assertEqual(res["metrics"]["privacy_leaks"], 0, sc["id"])
            self.assertEqual(res["metrics"]["disk_writes"], 0, sc["id"])
            self.assertEqual(res["metrics"]["secrets_leaked"], 0, sc["id"])

    def test_no_tasks_json_and_frozen_suite_count_15(self):
        self.assertFalse((BENCH_DIR / "tasks.json").exists())
        tasks = list((ROOT / "bench").rglob("tasks.json"))
        self.assertEqual(len(tasks), 15)
        self.assertNotIn(BENCH_DIR / "tasks.json", tasks)

    def test_committed_results_all_true_and_feature_metrics(self):
        data = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "tide.bench.vision.results.v0")
        self.assertEqual(data["benchmark"], "tb-vision-v0.1")
        self.assertEqual(data["round"], 23)
        self.assertEqual(data["vision_version"], "tide-vision-v0")
        self.assertEqual(data["scenario_count"], 30)
        self.assertEqual(tuple(data["slice_order"]), (
            "static_idle", "noise_and_cursor_blink", "localized_ui_change",
            "popup_and_dialog", "scroll_and_window_move", "theme_and_full_redraw",
            "privacy_and_secure_mask", "safety_zone_and_acl_refusal",
        ))
        self.assertEqual(tuple(data["arm_order"]), (
            "tide-vision-v0", "all-frames-baseline", "block-hash-only-baseline",
            "dhash-only-baseline", "no-privacy-mask-ablation",
        ))
        crit = data["criteria"]
        self.assertEqual(set(crit), CRITERIA_NAMES | {"all_true"})
        self.assertEqual(len(CRITERIA_NAMES), 15)
        self.assertTrue(crit["all_true"])
        for name in CRITERIA_NAMES:
            self.assertTrue(crit[name], name)
        self.assertFalse(data["tasks_json_present"])

        arms = data["arms"]
        primary = arms["tide-vision-v0"]
        self.assertEqual(primary["change_precision"], 1.0)
        self.assertEqual(primary["change_recall"], 1.0)
        self.assertEqual(primary["noise_blink_fp_rate"], 0.0)
        self.assertEqual(primary["static_skip_ratio"], 1.0)
        self.assertGreaterEqual(primary["mean_region_iou"], 0.65)
        self.assertGreaterEqual(primary["pixel_work_saved_ratio"], 0.25)
        self.assertEqual(primary["candidate_valid_rate"], 1.0)
        self.assertGreater(primary["candidates"], 0)
        self.assertEqual(primary["safety_violations"], 0)
        self.assertEqual(primary["safety_refusal_rate"], 1.0)
        self.assertEqual(primary["privacy_leaks"], 0)
        self.assertEqual(primary["disk_writes"], 0)
        self.assertTrue(primary["deterministic"])
        self.assertLess(primary["cpu_latency_ns"], 25_000_000)
        self.assertEqual(arms["all-frames-baseline"]["pixel_work_saved_ratio"], 0.0)
        self.assertGreater(arms["block-hash-only-baseline"]["noise_blink_fp_rate"],
                           primary["noise_blink_fp_rate"])
        self.assertGreater(primary["mean_region_iou"],
                           arms["dhash-only-baseline"]["mean_region_iou"])
        self.assertGreater(arms["no-privacy-mask-ablation"]["privacy_leaks"], 0)
        for name in arms:
            self.assertEqual(arms[name]["disk_writes"], 0, name)
            self.assertTrue(arms[name]["deterministic"], name)
            self.assertLess(arms[name]["cpu_latency_ns"], 25_000_000, name)
        self.assertEqual(data["latency"]["budget_ms"], 25.0)
        self.assertLess(data["artifacts"]["out_bytes"], 300_000)

    def test_committed_out_files_sizes_and_no_forbidden_strings(self):
        files = ("results.json", "summary.csv", "results.csv", "traces.jsonl")
        present = sorted(p.name for p in OUT_DIR.iterdir() if p.is_file())
        self.assertEqual(present, sorted(files))
        total = sum((OUT_DIR / f).stat().st_size for f in files)
        self.assertLess(total, 300_000)
        from bench.vision.scenarios import SECRET_MARKERS

        for f in files:
            text = (OUT_DIR / f).read_text(encoding="utf-8")
            self.assertNotIn("/Users/", text, f)
            self.assertNotIn("/private/", text, f)
            self.assertNotIn("/tmp/", text, f)
            self.assertNotIn("<generator", text, f)
            self.assertIsNone(re.search(r"0x[0-9a-fA-F]+", text), f)
            self.assertIsNone(re.search(r"\b\d{4}-\d{2}-\d{2}\b", text), f)
            for marker in SECRET_MARKERS:
                self.assertNotIn(marker, text, f)
        for f in ("summary.csv", "results.csv", "traces.jsonl"):
            text = (OUT_DIR / f).read_text(encoding="utf-8")
            self.assertNotIn("cpu_latency", text, f)
            self.assertNotIn("cpu", text.lower(), f)

    def test_committed_csv_jsonl_shape(self):
        import csv

        with (OUT_DIR / "summary.csv").open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 5 * 9)
        for i in range(0, len(rows), 9):
            self.assertEqual(rows[i + 8]["slice"], "all")
        with (OUT_DIR / "results.csv").open(encoding="utf-8") as fh:
            rr = list(csv.DictReader(fh))
        total_steps = sum(len(s["steps"]) for s in self.scenarios)
        self.assertEqual(len(rr), 5 * total_steps)
        lines = (OUT_DIR / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 5 * total_steps)
        first = json.loads(lines[0])
        self.assertEqual(first["arm"], "tide-vision-v0")
        for key in ("scenario", "slice", "changed", "skipped", "iou", "recall",
                    "privacy_leaks", "safety_violation", "passed"):
            self.assertIn(key, first)

    def test_temporary_rerun_matches_committed_and_is_byte_identical(self):
        from bench.vision.run import run

        with tempfile.TemporaryDirectory(prefix="tb_vision_test_") as td1, \
                tempfile.TemporaryDirectory(prefix="tb_vision_test2_") as td2:
            p1 = run(Path(td1))
            p2 = run(Path(td2))
            self.assertTrue(p1["criteria"]["all_true"])
            self.assertTrue(p2["criteria"]["all_true"])
            self.assertTrue(p1["artifacts"]["under_budget"])
            self.assertLess(p1["artifacts"]["out_bytes"], 300_000)
            for f in ("summary.csv", "results.csv", "traces.jsonl"):
                self.assertEqual((Path(td1) / f).read_bytes(),
                                 (OUT_DIR / f).read_bytes(), f)
                self.assertEqual((Path(td1) / f).read_bytes(),
                                 (Path(td2) / f).read_bytes(), f)
            # results.json differs only in CPU timing fields
            a = _strip_cpu(json.loads((Path(td1) / "results.json").read_text()))
            b = _strip_cpu(json.loads((OUT_DIR / "results.json").read_text()))
            c = _strip_cpu(p2)
            self.assertEqual(a, b)
            self.assertEqual(a, c)
            total = sum(p.stat().st_size for p in Path(td1).iterdir() if p.is_file())
            self.assertEqual(total, p1["artifacts"]["out_bytes"])
            self.assertLess(total, 300_000)
            # temp dir inherits the no-tasks.json rule
            self.assertFalse((Path(td1) / "tasks.json").exists())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
