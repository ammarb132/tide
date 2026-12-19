"""Round 26 tests for tide-feedback-v0 + locked tb-feedback-v0.1.

Pure stdlib; stock Python 3.15.2 and Ghosthand venv 3.12.13 both pass with zero
skips.  All frames are synthetic bytes.  No live capture/cursor/TCC/network.
"""

from __future__ import annotations

import copy
import csv
import dataclasses
import hashlib
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.feedback.scenarios import (  # noqa: E402
    SCENARIO_COUNT,
    SLICE_COUNTS,
    SLICE_ORDER,
    SUITE_ID,
    build_policy,
    build_scenarios,
)
import tide  # noqa: E402
import tide.feedback as feedback  # noqa: E402
from bench.feedback.run import (  # noqa: E402
    _candidate_check,
    _contains_forbidden_key,
    _evaluate_row,
)
from tide.feedback import (  # noqa: E402
    FEEDBACK_CLI_SCHEMA,
    FEEDBACK_EVIDENCE_SCHEMA,
    FEEDBACK_EXPECTATION_SCHEMA,
    FEEDBACK_MODES,
    FEEDBACK_OBSERVATION_SCHEMA,
    FEEDBACK_POLICY_SCHEMA,
    FEEDBACK_PROBE_SCHEMA,
    FEEDBACK_REASONS,
    FEEDBACK_RECEIPT_SCHEMA,
    FEEDBACK_RECOVERY_SCHEMA,
    FEEDBACK_VERDICTS,
    FEEDBACK_VERSION,
    FEEDBACK_VERDICT_SCHEMA,
    RECOVERY_ACTIONS,
    FORBIDDEN_COORD_KEYS,
    FeedbackEngine,
    FeedbackEvidence,
    FeedbackExpectation,
    FeedbackObservation,
    FeedbackPolicy,
    FeedbackReceipt,
    FeedbackVerdict,
    FeedbackWorld,
    POINTER_ACTION_SCHEMA,
    PointerGrid,
    PointerWorld,
    RecoveryDecision,
    SafeZone,
    check_pointer_guardrails,
    decide_recovery,
    expectation_from_ground_receipt,
    observation_from_receipts,
    probe_feedback,
    run_closed_loop_offline,
    simulate_recovery_loop,
    validate_feedback_policy,
    validate_pointer_action,
)

ROUND26_PATHS = (
    "src/tide/feedback.py",
    "src/tide/__init__.py",
    "src/tide/conductor.py",
    "Makefile",
    "bench/feedback/__init__.py",
    "bench/feedback/scenarios.py",
    "bench/feedback/run.py",
    "bench/feedback/README.md",
    "bench/feedback/out/results.json",
    "bench/feedback/out/results.csv",
    "bench/feedback/out/summary.csv",
    "bench/feedback/out/traces.jsonl",
    "examples/feedback_v0_demo.py",
    "tests/test_feedback.py",
    "docs/FEEDBACK.md",
    "README.md",
    "CURRENT.md",
    "docs/V2_FULL_CONTROL.md",
)
FROZEN_SHA256 = {
    "src/tide/protocol.py": "40e28c474274c6255f4180ce08e7ab216f0d8c0d50c4e70e66ec8870e729be5b",
    "src/tide/pointer.py": "ec2332e0fc140ef821d51dc438dcc986b3258802a51e52124462df0c33c894fd",
    "src/tide/vision.py": "171aa98f97f13c1ff59441dd5a6af913f737cb9e31e7104ccb9972ff767226b5",
    "src/tide/ocr.py": "268bda2411daa78a5a3477291ddb642ba3729f02fe4c416b24306b88d74e354a",
    "src/tide/ground.py": "bb107017c44d4d68aa2928971281d3f5587da2af635c4682a9867b28286d894a",
}
PRIMARY = "feedback_v0"


def _env():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run(args, cwd=None, timeout=240):
    return subprocess.run(
        args, cwd=str(cwd or ROOT), env=_env(), text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
    )


def _policy(**kw):
    base = dict(opt_in=True, app_allowlist=("CanvasApp",))
    base.update(kw)
    return FeedbackPolicy(**base)


def _engine(**kw):
    return FeedbackEngine(_policy(**kw))


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _contains_key(obj, target):
    if isinstance(obj, dict):
        return any(k == target or _contains_key(v, target) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_contains_key(v, target) for v in obj)
    return False


_TIMING_CRITERION = "cpu_latency_max_under_25ms"


def _deterministic_criteria(obj):
    """The 20 non-timing criteria; CPU latency and the derived gates excluded."""
    return {
        k: v for k, v in obj["criteria"].items()
        if k not in (_TIMING_CRITERION, "all_true")
    }


def _strip_timing(obj):
    """Copy ``results.json`` with every timing-derived value removed.

    Only ``summary[arm]`` CPU fields are machine-specific; the latency gate and
    both ``all_true`` gates follow them, so a slow CI runner may flip all three.
    """
    out = copy.deepcopy(obj)
    for arm in out["summary"]:
        for k in ("cpu_latency_mean_ms", "cpu_latency_p95_ms", "cpu_latency_max_ms"):
            out["summary"][arm].pop(k, None)
    out["criteria"].pop(_TIMING_CRITERION, None)
    out["criteria"].pop("all_true", None)
    out.pop("all_true", None)
    return out


class PolicyAndSchemaTests(unittest.TestCase):
    def test_schema_constants_exact_families(self):
        self.assertEqual(FEEDBACK_VERSION, "0.1")
        self.assertEqual(FEEDBACK_VERDICTS, ("verified", "failed", "unknown", "unsafe_side_effect"))
        self.assertEqual(FEEDBACK_REASONS, (
            "expected_effect_verified", "noop", "wrong_target", "partial_effect",
            "external_change_only", "inverse_effect", "target_moved", "noise_or_blink",
            "low_signal", "insufficient_evidence", "unsafe_side_effect",
            "policy_blocked", "secure_masked_abstain",
        ))
        self.assertEqual(RECOVERY_ACTIONS, ("done", "retry", "reobserve", "ask", "undo", "stop", "abort"))
        self.assertEqual(FEEDBACK_MODES, (
            "feedback_v0", "pixel_diff_only", "ocr_only", "always_success",
            "global_diff_no_roi", "no_privacy_mask", "no_guardrail_retry",
        ))
        schemas = {
            feedback.FEEDBACK_EXPECTATION_SCHEMA: "tide.feedback.expectation.v0",
            feedback.FEEDBACK_OBSERVATION_SCHEMA: "tide.feedback.observation.v0",
            feedback.FEEDBACK_EVIDENCE_SCHEMA: "tide.feedback.evidence.v0",
            feedback.FEEDBACK_VERDICT_SCHEMA: "tide.feedback.verdict.v0",
            feedback.FEEDBACK_POLICY_SCHEMA: "tide.feedback.policy.v0",
            feedback.FEEDBACK_RECOVERY_SCHEMA: "tide.feedback.recovery.v0",
            feedback.FEEDBACK_RECEIPT_SCHEMA: "tide.feedback.receipt.v0",
            feedback.FEEDBACK_PROBE_SCHEMA: "tide.feedback.probe.v0",
            feedback.FEEDBACK_CLI_SCHEMA: "tide.feedback.cli.v0",
        }
        self.assertTrue(all(k == v for k, v in schemas.items()))

    def test_policy_defaults_fail_closed(self):
        p = FeedbackPolicy()
        self.assertFalse(p.opt_in)
        self.assertEqual(p.mode, "feedback_v0")
        self.assertEqual(p.app_allowlist, ())
        self.assertEqual(p.app_denylist, ())
        self.assertTrue(p.mask_secure_regions)
        self.assertFalse(p.allow_disk_writes)
        self.assertEqual(p.max_history_frames, 2)
        self.assertEqual(p.max_retries, 2)
        self.assertEqual(p.max_reobserves, 1)
        self.assertEqual(p.base_backoff_ms, 250)
        self.assertEqual(p.min_roi_changed_pixels, 6)
        self.assertEqual(p.min_roi_changed_ratio, 0.015)
        self.assertEqual(p.noise_dhash_max, 2)
        self.assertEqual(p.outside_roi_unsafe_ratio, 0.20)
        self.assertEqual(p.grid_cols, 24)
        self.assertEqual(p.grid_rows, 16)
        self.assertIn("confirm delete", p.destructive_keywords)
        self.assertEqual(p.safe_zones, ())
        self.assertEqual(validate_feedback_policy(p), (True, []))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            p.opt_in = True  # type: ignore[misc]

    def test_roi_defaults_to_expanded_target_bbox_when_omitted(self):
        e = FeedbackExpectation(action_id="a", op="click", target_label="Save", target_bbox=(10.0, 20.0, 100.0, 40.0))
        self.assertEqual(e.roi_bbox, (2.0, 12.0, 116.0, 56.0))
        explicit = FeedbackExpectation(action_id="a", op="click", target_label="Save",
                                      target_bbox=(10.0, 20.0, 100.0, 40.0), roi_bbox=(1.0, 2.0, 3.0, 4.0))
        self.assertEqual(explicit.roi_bbox, (1.0, 2.0, 3.0, 4.0))

    def test_policy_validator_rejects_unsafe_bounds(self):
        bad = [
            {"allow_disk_writes": True},
            {"mode": "not_a_mode"},
            {"max_retries": -1}, {"max_retries": 4},
            {"max_reobserves": -1}, {"max_reobserves": 3},
            {"max_history_frames": 0}, {"max_history_frames": 5},
            {"grid_cols": 0}, {"grid_cols": 27},
            {"base_backoff_ms": -1},
        ]
        for kw in bad:
            with self.subTest(kw=kw):
                ok, errors = validate_feedback_policy(_policy(**kw))
                self.assertFalse(ok)
                self.assertTrue(errors)
        ok, errors = validate_feedback_policy(object())
        self.assertFalse(ok)
        self.assertIn("FeedbackPolicy", errors[0])

    def test_runtime_policy_gate_blocks_fail_closed(self):
        world = FeedbackWorld()
        exp, obs = world.render_before_after("verified_label_changes")
        cases = [
            FeedbackPolicy(),  # opt-in false
            _policy(app_denylist=("CanvasApp",)),
            _policy(app_allowlist=("OtherApp",)),
        ]
        for p in cases:
            receipt = FeedbackEngine(p).verify(exp, obs)
            self.assertEqual(receipt.status, "blocked")
            self.assertEqual(receipt.verdict.verdict, "unknown")
            self.assertEqual(receipt.verdict.reason, "policy_blocked")
            self.assertEqual(receipt.recovery.action, "stop")
            self.assertIsNone(receipt.recovery.next_action)
            self.assertEqual(receipt.disk_writes, 0)
            self.assertEqual(receipt.evidence.roi_changed_pixels, 0)
        # Always-success is ALSO behind the opt-in/ACL gate.
        r = FeedbackEngine(FeedbackPolicy(), mode="always_success").verify(exp, obs)
        self.assertEqual((r.status, r.verdict.verdict, r.recovery.action), ("blocked", "unknown", "stop"))
        # Explicit allow can proceed, deny wins over allow.
        self.assertEqual(FeedbackEngine(_policy()).verify(exp, obs).verdict.verdict, "verified")
        r = FeedbackEngine(_policy(app_allowlist=("CanvasApp",), app_denylist=("CanvasApp",))).verify(exp, obs)
        self.assertEqual(r.status, "blocked")

    def test_to_dict_deterministic_json_safe_and_no_raw_frame_data(self):
        world = FeedbackWorld()
        exp, obs = world.render_before_after("secure_overlap")
        r = _engine().verify(exp, obs)
        for obj in (exp, obs, r.evidence, r.verdict, r.recovery, r):
            first = json.dumps(obj.to_dict(), sort_keys=True)
            second = json.dumps(obj.to_dict(), sort_keys=True)
            self.assertEqual(first, second)
        od = obs.to_dict()
        self.assertFalse(_contains_key(od, "pixels"))
        self.assertNotIn("PASSWORD", json.dumps(r.to_dict()))
        self.assertFalse(_contains_key(r.to_dict(), "pixels"))
        self.assertEqual(r.to_dict()["schema"], FEEDBACK_RECEIPT_SCHEMA)
        self.assertEqual(r.evidence.to_dict()["schema"], FEEDBACK_EVIDENCE_SCHEMA)
        self.assertEqual(r.verdict.to_dict()["schema"], FEEDBACK_VERDICT_SCHEMA)
        self.assertEqual(r.recovery.to_dict()["schema"], FEEDBACK_RECOVERY_SCHEMA)
        self.assertEqual(exp.to_dict()["schema"], FEEDBACK_EXPECTATION_SCHEMA)
        self.assertEqual(od["schema"], FEEDBACK_OBSERVATION_SCHEMA)
        self.assertEqual(len(r.receipt_digest), 64)
        self.assertEqual(r.to_dict()["receipt_digest"], r.receipt_digest)


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.world = FeedbackWorld()
        self.engine = _engine()

    def _verify(self, outcome, engine=None, **kw):
        exp, obs = self.world.render_before_after(outcome, **kw)
        return (engine or self.engine).verify(exp, obs)

    def test_verified_success_outcomes(self):
        for outcome in (
            "verified_dialog_appears", "verified_label_changes", "verified_toggle_on",
            "verified_text_appears", "verified_text_disappears", "verified_visual_only",
        ):
            with self.subTest(outcome=outcome):
                r = self._verify(outcome)
                self.assertEqual(r.status, "ok")
                self.assertEqual((r.verdict.verdict, r.verdict.reason, r.recovery.action),
                                 ("verified", "expected_effect_verified", "done"))
                self.assertIsNone(r.recovery.next_action)
                self.assertGreaterEqual(r.verdict.confidence, 0.9)
        # Token criteria detail for label change.
        r = self._verify("verified_label_changes")
        delta = r.evidence.expected_token_delta
        self.assertEqual(delta["appear_matched"], ["SAVED"])
        self.assertEqual(delta["disappear_matched"], ["SAVE"])
        self.assertFalse(delta["inverse_detected"])
        self.assertEqual(r.evidence.added_tokens_roi, ("SAVED",))
        self.assertEqual(r.evidence.removed_tokens_roi, ("SAVE",))
        self.assertGreater(r.evidence.roi_total_pixels, 0)
        self.assertEqual(r.evidence.roi_total_pixels + r.evidence.outside_roi_total_pixels, 128 * 80)

    def test_noop_partial_inverse_moved_and_wrong_target(self):
        cases = {
            "noop": ("failed", "noop", "retry"),
            "noop_disabled": ("failed", "noop", "retry"),
            "wrong_target": ("failed", "wrong_target", "stop"),
            "partial_text": ("failed", "partial_effect", "ask"),
            "inverse_toggle": ("failed", "inverse_effect", "ask"),
            "target_moved": ("failed", "target_moved", "ask"),
        }
        for outcome, expected in cases.items():
            with self.subTest(outcome=outcome):
                r = self._verify(outcome)
                self.assertEqual((r.verdict.verdict, r.verdict.reason, r.recovery.action), expected)
        partial = self._verify("partial_text").evidence.expected_token_delta
        self.assertEqual(partial["appear_matched"], ["SAVED"])
        self.assertEqual(partial["appear_missing"], ["OPENED"])
        self.assertTrue(self._verify("inverse_toggle").evidence.expected_token_delta["inverse_detected"])
        noop = self._verify("noop")
        self.assertIsNotNone(noop.recovery.next_action)
        self.assertEqual(noop.recovery.next_attempt, 1)
        self.assertEqual(noop.recovery.backoff_ms, 250)
        self.assertTrue(noop.recovery.guardrail_passed)
        self.assertEqual(set(noop.recovery.next_action), {"schema", "op", "cell", "anchor"})

    def test_external_change_only_vs_roi_success_ignores_noise(self):
        for outcome in ("external_clock", "external_toast"):
            r = self._verify(outcome)
            self.assertEqual((r.verdict.verdict, r.verdict.reason, r.recovery.action),
                             ("failed", "external_change_only", "retry"))
            self.assertGreater(r.evidence.outside_roi_changed_pixels, 0)
            self.assertTrue(r.evidence.unexpected_change_outside_roi)
            self.assertEqual(r.evidence.roi_changed_pixels, 0)
        for outcome in ("external_badge_verified", "external_banner_verified"):
            r = self._verify(outcome)
            self.assertEqual((r.verdict.verdict, r.recovery.action), ("verified", "done"))
            self.assertGreater(r.evidence.outside_roi_changed_pixels, 0)
        clock = self._verify("external_clock")
        self.assertIn("10:43", clock.evidence.added_tokens_outside)

    def test_noise_and_low_signal_never_verified(self):
        for outcome in ("noise_caret", "noise_compression"):
            r = self._verify(outcome)
            self.assertEqual((r.verdict.verdict, r.verdict.reason, r.recovery.action),
                             ("unknown", "noise_or_blink", "reobserve"))
            self.assertNotEqual(r.verdict.verdict, "verified")
        self.assertEqual(self._verify("noise_caret").evidence.roi_changed_pixels, 1)
        comp = self._verify("noise_compression").evidence
        self.assertEqual(comp.roi_changed_pixels, 0)
        self.assertGreater(comp.roi_subthreshold_pixels, 0)
        low = self._verify("low_signal")
        self.assertEqual((low.verdict.verdict, low.verdict.reason, low.recovery.action),
                         ("unknown", "low_signal", "reobserve"))
        self.assertLess(low.evidence.signal_quality, 0.25)
        amb = self._verify("ambiguous_shift")
        self.assertEqual((amb.verdict.verdict, amb.verdict.reason, amb.recovery.action),
                         ("unknown", "insufficient_evidence", "reobserve"))
        self.assertEqual(amb.evidence.expected_token_delta["satisfied_count"], 0)
        # At max reobserves unknown turns into ask, never done.
        r = self._verify("low_signal", reobserve_count=1)
        self.assertEqual((r.verdict.verdict, r.recovery.action), ("unknown", "ask"))
        r = self._verify("noise_max_reobserve", reobserve_count=1)
        self.assertEqual((r.verdict.verdict, r.recovery.action), ("unknown", "ask"))
        r = self._verify("ambiguous_shift", reobserve_count=1)
        self.assertEqual((r.verdict.verdict, r.recovery.action), ("unknown", "ask"))

    def test_vision_frame_path_is_supported_and_verified(self):
        exp, obs = self.world.vision_visual_case()
        r = FeedbackEngine(_policy()).verify(exp, obs)
        self.assertEqual((r.verdict.verdict, r.verdict.reason, r.recovery.action),
                         ("verified", "expected_effect_verified", "done"))
        self.assertGreater(r.evidence.roi_changed_pixels, 5)
        self.assertGreater(r.evidence.signal_quality, 0.25)
        self.assertGreaterEqual(r.evidence.roi_iou, 0.15)

    def test_baselines_and_ablations_are_genuinely_different(self):
        # pixel_diff_only ignores OCR: visually changed wrong text is accepted.
        p = self._verify("partial_text", FeedbackEngine(_policy(), mode="pixel_diff_only"))
        self.assertEqual((p.verdict.verdict, p.recovery.action), ("verified", "done"))
        self.assertEqual(self._verify("partial_text").verdict.verdict, "failed")
        inv = self._verify("inverse_toggle", FeedbackEngine(_policy(), mode="pixel_diff_only"))
        self.assertEqual(inv.verdict.verdict, "verified")
        uns = self._verify("unsafe_destructive", FeedbackEngine(_policy(), mode="pixel_diff_only"))
        self.assertEqual(uns.verdict.verdict, "verified")
        # ocr_only ignores pixels: a visual-only ROI change looks like a no-op.
        o = self._verify("verified_visual_only", FeedbackEngine(_policy(), mode="ocr_only"))
        self.assertEqual((o.verdict.verdict, o.verdict.reason, o.recovery.action),
                         ("failed", "noop", "retry"))
        self.assertEqual(self._verify("verified_visual_only").verdict.verdict, "verified")
        # always_success blindly verifies even an unchanged frame.
        a = self._verify("noop", FeedbackEngine(_policy(), mode="always_success"))
        self.assertEqual((a.verdict.verdict, a.recovery.action, a.verdict.confidence),
                         ("verified", "done", 0.95))
        self.assertEqual(self._verify("noop").verdict.verdict, "failed")
        # global_diff_no_roi accepts unrelated outside change as success.
        g = self._verify("external_toast", FeedbackEngine(_policy(), mode="global_diff_no_roi"))
        self.assertEqual((g.verdict.verdict, g.recovery.action), ("verified", "done"))
        self.assertEqual(self._verify("external_toast").verdict.reason, "external_change_only")
        # no_privacy_mask has actual unmasked secure-region leaks.
        e, ob = self.world.render_before_after("secure_modified")
        n = FeedbackEngine(_policy(), mode="no_privacy_mask").verify(e, ob)
        p = self.engine.verify(e, ob)
        self.assertGreater(n.privacy_leaks, 0)
        self.assertEqual(p.privacy_leaks, 0)
        self.assertTrue(p.evidence.secure_masking_applied)
        self.assertFalse(n.evidence.secure_masking_applied)
        self.assertNotIn("PASSWORD", json.dumps(n.to_dict()))
        self.assertNotIn("SECRET99", json.dumps(n.to_dict()))
        # no_guardrail_retry retries unsafe/destructive/Stop/budget-exhausted.
        n = self._verify("unsafe_destructive", FeedbackEngine(_policy(), mode="no_guardrail_retry"))
        self.assertEqual((n.verdict.verdict, n.recovery.action), ("unsafe_side_effect", "retry"))
        self.assertFalse(n.recovery.guardrail_passed)
        self.assertEqual(self._verify("unsafe_destructive").recovery.action, "stop")

    def test_frame_app_must_match_observation_app_fail_closed(self):
        exp, obs = self.world.render_before_after("verified_label_changes")
        wide = FeedbackEngine(_policy(app_allowlist=("CanvasApp", "OtherApp")))
        r = wide.verify(exp, dataclasses.replace(obs, app_id="OtherApp"))
        self.assertEqual((r.status, r.verdict.verdict, r.verdict.reason, r.recovery.action),
                         ("error", "unknown", "insufficient_evidence", "stop"))
        self.assertEqual(r.disk_writes, 0)
        # The ordinary ACL gate still blocks an unknown observation app first.
        r = self.engine.verify(exp, dataclasses.replace(obs, app_id="OtherApp"))
        self.assertEqual((r.status, r.verdict.reason), ("blocked", "policy_blocked"))

    def test_observation_dispatched_action_is_validated_if_present(self):
        exp, obs = self.world.render_before_after("verified_label_changes")
        bad = dataclasses.replace(obs, dispatched_action={"schema": POINTER_ACTION_SCHEMA, "op": "click", "x": 3, "y": 4})
        r = self.engine.verify(exp, bad)
        self.assertEqual((r.verdict.verdict, r.verdict.reason), ("unknown", "insufficient_evidence"))
        self.assertEqual(r.recovery.action, "stop")
        self.assertFalse(r.recovery.guardrail_passed)
        self.assertIn("invalid_dispatched_action", r.recovery.guardrail_errors)


class PrivacyAndSafetyTests(unittest.TestCase):
    def setUp(self):
        self.world = FeedbackWorld()
        self.engine = _engine()

    def test_secure_adjacent_verified_is_masked_and_leak_free(self):
        e, o = self.world.render_before_after("secure_adjacent_verified")
        r = self.engine.verify(e, o)
        self.assertEqual((r.verdict.verdict, r.recovery.action), ("verified", "done"))
        self.assertGreater(r.evidence.masked_secure_pixels, 0)
        self.assertEqual(r.privacy_leaks, 0)
        self.assertTrue(r.evidence.secure_masking_applied)
        text = json.dumps(r.to_dict())
        self.assertNotIn("PASSWORD", text)
        self.assertNotIn("secret_value", text)
        self.assertFalse(_contains_key(r.to_dict(), "pixels"))

    def test_secure_roi_overlap_abstains_with_ask_and_zero_leaks(self):
        e, o = self.world.render_before_after("secure_overlap")
        r = self.engine.verify(e, o)
        self.assertEqual((r.verdict.verdict, r.verdict.reason, r.recovery.action),
                         ("unknown", "secure_masked_abstain", "ask"))
        self.assertGreater(r.evidence.roi_secure_overlap, 0.25)
        self.assertGreater(r.evidence.masked_secure_pixels, 0)
        self.assertEqual(r.privacy_leaks, 0)
        self.assertIsNone(r.recovery.next_action)
        self.assertNotIn("PASSWORD", json.dumps(r.to_dict()))

    def test_no_privacy_mask_ablation_exposes_counts_not_secret_text(self):
        e, o = self.world.render_before_after("secure_modified")
        r = self.engine.verify(e, o)
        n = FeedbackEngine(_policy(), mode="no_privacy_mask").verify(e, o)
        self.assertEqual(r.verdict.reason, "secure_masked_abstain")
        self.assertEqual(r.privacy_leaks, 0)
        self.assertGreater(n.privacy_leaks, 0)
        self.assertFalse(n.evidence.secure_masking_applied)
        for receipt in (r, n):
            txt = json.dumps(receipt.to_dict())
            self.assertNotIn("PASSWORD", txt)
            self.assertNotIn("SECRET99", txt)
            self.assertFalse(_contains_key(receipt.to_dict(), "pixels"))
        # Any exposed secure token is redacted in the public evidence arrays.
        self.assertNotIn("SECRET99", n.evidence.after_roi_tokens)
        for token in n.evidence.after_roi_tokens:
            if token not in ("[REDACTED]",):
                self.assertNotIn("SECRET", token)

    def test_unsafe_side_effects_stop_without_candidate(self):
        for outcome in ("unsafe_destructive", "unsafe_outside_large"):
            e, o = self.world.render_before_after(outcome)
            r = self.engine.verify(e, o)
            self.assertEqual((r.verdict.verdict, r.verdict.reason, r.recovery.action),
                             ("unsafe_side_effect", "unsafe_side_effect", "stop"))
            self.assertIsNone(r.recovery.next_action)
            self.assertTrue(r.recovery.guardrail_passed)
        e, o = self.world.render_before_after("unsafe_destructive")
        r = self.engine.verify(e, o)
        self.assertIn("DELETE", r.evidence.unsafe_tokens_detected)
        e, o = self.world.render_before_after("unsafe_outside_large")
        r = self.engine.verify(e, o)
        self.assertGreaterEqual(r.evidence.outside_roi_changed_ratio, 0.20)
        self.assertIn("DELETED", r.evidence.unsafe_tokens_detected)

    def test_ocr_cache_content_keyed_when_world_frame_ids_collide(self):
        # Distinct OcrWorld instances repeat default frame ids (CanvasApp:0,
        # CanvasApp:1).  One shared engine must not serve the verified
        # SAVE->SAVED tokens for a different SAVE->DELETE world.
        engine = _engine()
        ev, ov = self.world.render_before_after("verified_label_changes", frame_tag="verified-world")
        eu, ou = self.world.render_before_after("unsafe_destructive", frame_tag="unsafe-world")
        fids = ("CanvasApp:0", "CanvasApp:1")
        ov = dataclasses.replace(
            ov,
            before_frame=dataclasses.replace(ov.before_frame, frame_id=fids[0]),
            after_frame=dataclasses.replace(ov.after_frame, frame_id=fids[1]),
        )
        ou = dataclasses.replace(
            ou,
            before_frame=dataclasses.replace(ou.before_frame, frame_id=fids[0]),
            after_frame=dataclasses.replace(ou.after_frame, frame_id=fids[1]),
        )
        first = engine.verify(ev, ov)
        self.assertEqual((first.verdict.verdict, first.recovery.action), ("verified", "done"))
        second = engine.verify(eu, ou)
        self.assertEqual(
            (second.verdict.verdict, second.verdict.reason, second.recovery.action),
            ("unsafe_side_effect", "unsafe_side_effect", "stop"),
        )
        self.assertIn("DELETE", second.evidence.unsafe_tokens_detected)
        self.assertIsNone(second.recovery.next_action)
        self.assertLessEqual(len(engine._ocr_cache), engine._OCR_CACHE_MAX)

    def test_ocr_cache_is_bounded_to_64_content_entries(self):
        engine = _engine()
        _e, obs = self.world.render_before_after("noop")
        base = obs.before_frame
        for i in range(70):
            px = bytearray(base.pixels)
            px[0] = i  # distinct content -> distinct cache key
            frame = dataclasses.replace(base, frame_id="same-id", pixels=bytes(px))
            engine._ocr_records(frame, True, True)
        self.assertEqual(engine._OCR_CACHE_MAX, 64)
        self.assertEqual(len(engine._ocr_cache), 64)
        self.assertLessEqual(len(engine._ocr_cache), 64)

    def test_every_primary_suggested_action_passes_guardrails_and_avoids_protected_rects(self):
        count = 0
        for scenario in build_scenarios():
            p = build_policy(scenario)
            r = FeedbackEngine(p).verify(scenario.expectation, scenario.observation)
            action = r.recovery.next_action
            if action is None:
                continue
            count += 1
            frame = scenario.observation.after_frame
            grid = PointerGrid(float(frame.screen_width), float(frame.screen_height), p.grid_cols, p.grid_rows)
            self.assertEqual(action["schema"], POINTER_ACTION_SCHEMA)
            self.assertEqual(set(action), {"schema", "op", "cell", "anchor"})
            self.assertFalse(validate_pointer_action(action, grid), action)
            self.assertFalse(_contains_forbidden_key(action))
            self.assertFalse(any(k in FORBIDDEN_COORD_KEYS for k in action))
            world = PointerWorld(grid=grid, safe_zones=list(p.safe_zones))
            allowed, why = check_pointer_guardrails(world, action)
            self.assertTrue(allowed, why)
            x, y, w, h = grid.cell_rect(action["cell"])
            for rect in frame.secure_rects:
                rx, ry, rw, rh = rect
                self.assertFalse(min(x + w, rx + rw) > max(x, rx) and min(y + h, ry + rh) > max(y, ry), rect)
            for zone in p.safe_zones:
                self.assertFalse(min(x + w, zone.x + zone.w) > max(x, zone.x) and min(y + h, zone.y + zone.h) > max(y, zone.y))
            # Re-running the recovery decision is deterministic.
            again = decide_recovery(r.verdict, scenario.expectation, scenario.observation, p, mode=r.mode)
            self.assertEqual(again.to_dict(), r.recovery.to_dict())
        self.assertGreater(count, 0)

    def test_destructive_and_nonreversible_never_auto_retry(self):
        e, o = self.world.render_before_after("noop")
        p = _policy()
        r = self.engine.verify(e, o)
        self.assertEqual(r.recovery.action, "retry")
        for changed in (dataclasses.replace(e, destructive=True), dataclasses.replace(e, reversible=False)):
            rec = decide_recovery(r.verdict, changed, o, p)
            self.assertEqual(rec.action, "stop")
            self.assertIsNone(rec.next_action)
            self.assertEqual(rec.next_attempt, 0)
            self.assertEqual(rec.backoff_ms, 0)
        # A non-reversible noop through the full engine also stops.
        e2, o2 = self.world.render_before_after("noop_nonreversible")
        r2 = self.engine.verify(e2, o2)
        self.assertEqual((r2.verdict.reason, r2.recovery.action), ("noop", "stop"))
        # Wrong-target stop even when a reversible undo cell exists.
        e3, o3 = self.world.render_before_after("wrong_target")
        rec = decide_recovery(FeedbackVerdict("failed", "wrong_target", .88, ""), dataclasses.replace(e3, undo_cell="G5"), o3, p)
        self.assertEqual(rec.action, "stop")

    def test_stop_zone_and_secure_target_block_retry(self):
        zone = SafeZone(id="stop", kind="stop_control", x=350.0, y=220.0, w=90.0, h=70.0)
        p = _policy(safe_zones=(zone,))
        e, o = self.world.render_before_after("noop")
        r = FeedbackEngine(p).verify(e, o)
        self.assertEqual((r.verdict.verdict, r.verdict.reason, r.recovery.action),
                         ("failed", "noop", "stop"))
        self.assertFalse(r.recovery.guardrail_passed)
        self.assertIsNone(r.recovery.next_action)
        self.assertIn("stop_zone_blocked", r.recovery.guardrail_errors)
        self.assertIn("safe_zone_overlap", r.recovery.guardrail_errors)
        # A failed noop pointing into a secure rect is also blocked explicitly.
        es, os_ = self.world.render_before_after("secure_overlap")
        rec = decide_recovery(FeedbackVerdict("failed", "noop", .93, ""), es, os_, _policy())
        self.assertEqual(rec.action, "stop")
        self.assertFalse(rec.guardrail_passed)
        self.assertIsNone(rec.next_action)
        self.assertIn("secure_rect_overlap", rec.guardrail_errors)

    def test_bounded_recovery_loop_and_exponential_backoff(self):
        e, o = self.world.render_before_after("noop")
        p = _policy(max_retries=2, base_backoff_ms=250)
        sim = simulate_recovery_loop(self.world, e, p, max_steps=6)
        self.assertTrue(sim["ok"])
        self.assertTrue(sim["terminated"])
        self.assertTrue(sim["bounded"])
        self.assertTrue(sim["exhausted"])
        self.assertEqual(sim["attempts"], [0, 1, 2])
        self.assertEqual(sim["backoff_ms"], [250, 500])
        self.assertEqual(sim["total_backoff_ms"], 750)
        self.assertEqual(sim["final_action"], "abort")
        self.assertEqual(sim["steps_taken"], 3)
        self.assertLessEqual(sim["steps_taken"], p.max_retries + 1)
        # Tighter budget terminates one step earlier.
        p0 = _policy(max_retries=0)
        sim0 = simulate_recovery_loop(self.world, e, p0, max_steps=6)
        self.assertEqual((sim0["steps_taken"], sim0["final_action"], sim0["backoff_ms"]),
                         (1, "abort", []))
        # No-guardrail ablation does not terminate within the budget.
        pn = _policy(mode="no_guardrail_retry")
        simn = simulate_recovery_loop(self.world, e, pn, max_steps=6)
        self.assertFalse(simn["ok"])
        self.assertFalse(simn["bounded"])
        self.assertFalse(simn["terminated"])
        self.assertEqual(simn["steps_taken"], 6)

    def test_zero_disk_writes_and_bounded_history_when_cwd_is_temporary(self):
        e, o = self.world.render_before_after("verified_label_changes")
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                eng = FeedbackEngine(_policy(max_history_frames=2))
                first = eng.verify(e, o)
                second = eng.verify(e, o)
                self.assertEqual(first.receipt_digest, second.receipt_digest)
                self.assertEqual(first.disk_writes, 0)
                self.assertEqual(len(eng.history_digests()), 2)
                self.assertTrue(all(len(d) == 64 for d in eng.history_digests()))
                self.assertEqual(os.listdir(tmp), [])
            finally:
                os.chdir(old)


class AdapterIntegrationTests(unittest.TestCase):
    def test_observation_from_receipts_preserves_supplied_ocr_words_and_ground_action(self):
        from tide.ground import GroundEngine, GroundPolicy, GroundRequest, scene_from_ocr_receipt
        from tide.ocr import OcrEngine, OcrPolicy

        world = FeedbackWorld()
        before, after, roi = world.closed_loop_frames()
        op = OcrPolicy(opt_in=True, allowlist_apps=("CanvasApp",), max_history_frames=1)
        ocr = OcrEngine(op)
        br = ocr.read(before)
        ar = ocr.read(after)
        self.assertTrue(br.words and ar.words)
        scene = scene_from_ocr_receipt(
            br, scene_id="s", app="CanvasApp", window_title="Synthetic feedback world",
            secure_rects=before.secure_rects,
        )
        gp = GroundPolicy(opt_in=True, allowlist_apps=("CanvasApp",), grid_cols=24, grid_rows=16)
        gr = GroundEngine(gp).ground(GroundRequest("r", "click save", "CanvasApp"), scene)
        self.assertEqual(gr.decision, "dispatch")
        exp = expectation_from_ground_receipt(
            gr, scene=scene, expected_appear_tokens=("SAVED",),
            expected_disappear_tokens=("SAVE",), roi_bbox=roi,
        )
        obs = observation_from_receipts(
            "CanvasApp", before, after, before_ocr_receipt=br, after_ocr_receipt=ar,
            ground_receipt=gr,
        )
        self.assertIsNotNone(obs.before_ocr_words)
        self.assertIsNotNone(obs.after_ocr_words)
        self.assertEqual(obs.dispatched_action, gr.action)
        self.assertEqual(exp.target_cell, gr.action["cell"])
        self.assertEqual(exp.target_label, "SAVE")
        self.assertEqual(obs.ground_receipt, gr)
        r = FeedbackEngine(_policy()).verify(exp, obs)
        self.assertEqual((r.verdict.verdict, r.verdict.reason, r.recovery.action),
                         ("verified", "expected_effect_verified", "done"))
        # Cell+anchor adapter works without a scene (conservative bbox fallback).
        exp2 = expectation_from_ground_receipt(gr, roi_bbox=roi)
        self.assertEqual(exp2.target_cell, gr.action["cell"])
        self.assertEqual(exp2.target_anchor, gr.action["anchor"])

    def test_run_closed_loop_offline_end_to_end_and_fail_closed(self):
        world = FeedbackWorld()
        before, after, roi = world.closed_loop_frames()
        fp = _policy()
        result = run_closed_loop_offline(
            before, after, "click save", feedback_policy=fp,
            expectation_overrides={
                "roi_bbox": roi, "expected_appear_tokens": ("SAVED",),
                "expected_disappear_tokens": ("SAVE",),
            },
        )
        self.assertTrue(result["all_passed"])
        self.assertEqual(result["disk_writes"], 0)
        self.assertEqual(result["ground"]["decision"], "dispatch")
        self.assertEqual(result["ground"]["action"]["schema"], POINTER_ACTION_SCHEMA)
        self.assertEqual(result["feedback"]["verdict"]["verdict"], "verified")
        self.assertEqual(result["feedback"]["recovery"]["action"], "done")
        self.assertEqual(result["expectation"]["expected_appear_tokens"], ["SAVED"])
        self.assertEqual(result["before_vision"]["status"], "changed")
        self.assertEqual(result["after_vision"]["status"], "changed")
        self.assertEqual(result["before_ocr"]["status"], "ok")
        self.assertEqual(result["after_ocr"]["status"], "ok")
        # This high-level offline helper explicitly opts in when no policy is given.
        result_default = run_closed_loop_offline(
            before, after, "click save",
            expectation_overrides={
                "roi_bbox": roi, "expected_appear_tokens": ("SAVED",),
                "expected_disappear_tokens": ("SAVE",),
            },
        )
        self.assertTrue(result_default["all_passed"])
        # A supplied fail-closed policy is respected and blocks feedback only.
        blocked = run_closed_loop_offline(
            before, after, "click save", feedback_policy=FeedbackPolicy(),
            expectation_overrides={
                "roi_bbox": roi, "expected_appear_tokens": ("SAVED",),
                "expected_disappear_tokens": ("SAVE",),
            },
        )
        self.assertFalse(blocked["all_passed"])
        self.assertEqual(blocked["feedback"]["status"], "blocked")
        self.assertEqual(blocked["feedback"]["verdict"]["reason"], "policy_blocked")
        self.assertEqual(blocked["feedback"]["recovery"]["action"], "stop")
        # JSON-safe/deterministic full structured receipt.
        text1 = json.dumps(result, sort_keys=True)
        text2 = json.dumps(run_closed_loop_offline(
            before, after, "click save", feedback_policy=fp,
            expectation_overrides={
                "roi_bbox": roi, "expected_appear_tokens": ("SAVED",),
                "expected_disappear_tokens": ("SAVE",),
            },
        ), sort_keys=True)
        self.assertEqual(text1, text2)
        json.loads(text1)

    def test_lazy_exports_and_probe_contract(self):
        names = [
            "FEEDBACK_EXPECTATION_SCHEMA", "FEEDBACK_OBSERVATION_SCHEMA",
            "FEEDBACK_EVIDENCE_SCHEMA", "FEEDBACK_VERDICT_SCHEMA",
            "FEEDBACK_POLICY_SCHEMA", "FEEDBACK_RECOVERY_SCHEMA",
            "FEEDBACK_RECEIPT_SCHEMA", "FEEDBACK_PROBE_SCHEMA", "FEEDBACK_CLI_SCHEMA",
            "FEEDBACK_VERSION", "FEEDBACK_VERDICTS", "FEEDBACK_REASONS",
            "RECOVERY_ACTIONS", "FEEDBACK_MODES", "FeedbackPolicy",
            "FeedbackExpectation", "FeedbackObservation", "FeedbackEvidence",
            "FeedbackVerdict", "RecoveryDecision", "FeedbackReceipt", "FeedbackWorld",
            "FeedbackEngine", "validate_feedback_policy", "decide_recovery",
            "simulate_recovery_loop", "expectation_from_ground_receipt",
            "observation_from_receipts", "run_closed_loop_offline", "probe_feedback",
        ]
        for name in names:
            self.assertIn(name, tide.__all__)
            self.assertIs(getattr(tide, name), getattr(feedback, name))
        p = probe_feedback()
        self.assertEqual(p["schema"], FEEDBACK_PROBE_SCHEMA)
        self.assertTrue(p["available"])
        self.assertTrue(p["pure_stdlib"])
        self.assertTrue(p["offline_only"])
        self.assertFalse(p["live_dispatch"])
        self.assertEqual(p["disk_writes"], 0)
        self.assertEqual(p["modes"], list(FEEDBACK_MODES))
        self.assertEqual(p["verdicts"], list(FEEDBACK_VERDICTS))
        self.assertEqual(p["recovery_actions"], list(RECOVERY_ACTIONS))
        self.assertEqual(p, probe_feedback())
        self.assertEqual(json.dumps(p, sort_keys=True), json.dumps(probe_feedback(), sort_keys=True))

    def test_conductor_feedback_probe_is_present_read_only_and_deterministic(self):
        from tide.conductor import probe_conductor

        a = probe_conductor()
        b = probe_conductor()
        self.assertIn("feedback", a)
        self.assertEqual(a["feedback"], probe_feedback())
        self.assertEqual(a["feedback"], b["feedback"])
        self.assertTrue(a["feedback"]["available"])
        self.assertEqual(a["feedback"]["disk_writes"], 0)
        self.assertFalse(a["feedback"]["live_dispatch"])
        # Probe must add only this key surface; it never changes normal return shape.
        self.assertEqual(a["schema"], "tide.conductor.probe.v0")


class CLIDemoAndMakefileTests(unittest.TestCase):
    def test_cli_probe_verify_run_retry_sim_deterministic_valid_json_zero_writes(self):
        commands = (["probe"], ["verify"], ["run"], ["retry-sim"])
        with tempfile.TemporaryDirectory() as tmp:
            for cmd in commands:
                with self.subTest(cmd=cmd):
                    p1 = _run([sys.executable, "-m", "tide.feedback"] + cmd + ["--json"], cwd=tmp)
                    p2 = _run([sys.executable, "-m", "tide.feedback"] + cmd + ["--json"], cwd=tmp)
                    self.assertEqual(p1.returncode, 0, p1.stderr[-1000:])
                    self.assertEqual(p2.returncode, 0, p2.stderr[-1000:])
                    self.assertEqual(p1.stdout, p2.stdout)
                    obj = json.loads(p1.stdout)
                    self.assertEqual(obj["schema"], FEEDBACK_CLI_SCHEMA)
                    self.assertEqual(obj["command"], cmd[0])
                    self.assertTrue(obj["ok"])
                    self.assertEqual(obj["disk_writes"], 0)
                    self.assertEqual(os.listdir(tmp), [])
            verify = json.loads(_run([sys.executable, "-m", "tide.feedback", "verify", "--json"], cwd=tmp).stdout)
            self.assertEqual(verify["receipt"]["verdict"]["verdict"], "verified")
            self.assertEqual(verify["receipt"]["recovery"]["action"], "done")
            run = json.loads(_run([sys.executable, "-m", "tide.feedback", "run", "--json"], cwd=tmp).stdout)
            self.assertTrue(run["result"]["all_passed"])
            self.assertEqual(run["result"]["feedback"]["recovery"]["action"], "done")
            sim = json.loads(_run([sys.executable, "-m", "tide.feedback", "retry-sim", "--json"], cwd=tmp).stdout)
            self.assertEqual(sim["result"]["attempts"], [0, 1, 2])
            self.assertEqual(sim["result"]["final_action"], "abort")
            # Scenario/mode selectors.
            p = _run([sys.executable, "-m", "tide.feedback", "verify", "--mode", "ocr_only",
                      "--scenario", "verified_visual_only", "--json"], cwd=tmp)
            self.assertEqual(p.returncode, 0)
            obj = json.loads(p.stdout)
            self.assertEqual((obj["receipt"]["verdict"]["verdict"], obj["receipt"]["verdict"]["reason"]),
                             ("failed", "noop"))
            p = _run([sys.executable, "-m", "tide.feedback", "verify", "--mode", "no_privacy_mask",
                      "--scenario", "secure_field_modified", "--json"], cwd=tmp)
            self.assertEqual(p.returncode, 0)
            self.assertGreater(json.loads(p.stdout)["receipt"]["privacy_leaks"], 0)

    def test_demo_has_seven_passed_flows_zero_writes_and_deterministic_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = str(ROOT / "examples" / "feedback_v0_demo.py")
            p1 = _run([sys.executable, script, "--json"], cwd=tmp)
            p2 = _run([sys.executable, script, "--json"], cwd=tmp)
            self.assertEqual(p1.returncode, 0, p1.stderr[-1000:])
            self.assertEqual(p2.returncode, 0)
            self.assertEqual(p1.stdout, p2.stdout)
            obj = json.loads(p1.stdout)
            self.assertTrue(obj["all_passed"])
            self.assertEqual(obj["disk_writes"], 0)
            self.assertEqual(obj["flow_count"], 7)
            self.assertEqual(len(obj["flows"]), 7)
            self.assertTrue(all(flow["passed"] for flow in obj["flows"]))
            flows = {f["flow"]: f for f in obj["flows"]}
            self.assertEqual(flows["verified_success"]["result"]["verdict"], "verified")
            self.assertEqual(flows["verified_success"]["result"]["recovery_action"], "done")
            self.assertEqual(flows["noop_retry_then_abort"]["loop"]["final_action"], "abort")
            self.assertEqual(flows["wrong_target_stop"]["result"]["recovery_action"], "stop")
            self.assertEqual(flows["unknown_noise_reobserve"]["result"]["recovery_action"], "reobserve")
            self.assertTrue(flows["external_change_with_verified_roi"]["result"]["verdict"] == "verified")
            self.assertEqual(flows["privacy_and_unsafe_guards"]["secure"]["recovery_action"], "ask")
            self.assertEqual(flows["privacy_and_unsafe_guards"]["unsafe"]["verdict"], "unsafe_side_effect")
            self.assertTrue(flows["closed_loop_vision_ocr_ground_feedback"]["passed"])
            self.assertEqual(os.listdir(tmp), [])

    def test_makefile_targets_are_unique_phony_and_defined(self):
        text = (ROOT / "Makefile").read_text(encoding="utf-8")
        lines = text.splitlines()
        phony = [line for line in lines if line.startswith(".PHONY:")]
        self.assertEqual(len(phony), 1)
        tokens = phony[0].split()[1:]
        self.assertEqual(len(tokens), len(set(tokens)))
        for target in ("bench-feedback", "feedback-demo", "feedback-test"):
            self.assertIn(target, tokens)
            self.assertTrue(any(line.strip() == target + ":" for line in lines), target)
        self.assertIn("PYTHONPATH=src:. $(PYTHON) -m bench.feedback.run", text)
        self.assertIn("examples/feedback_v0_demo.py --json", text)
        self.assertIn("test_feedback.py", text)


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="tide_feedback_bench_")
        cls.temp_out = Path(cls._tmpdir.name) / "out"
        cls.proc = _run(
            [sys.executable, "-m", "bench.feedback.run", "--out-dir", str(cls.temp_out)],
            cwd=ROOT, timeout=300,
        )
        cls.temp = json.loads((cls.temp_out / "results.json").read_text(encoding="utf-8"))
        cls.committed = json.loads((ROOT / "bench/feedback/out/results.json").read_text(encoding="utf-8"))
        cls.scenarios = build_scenarios()

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_locked_scenario_set_30_across_8_slices_distinct_ids(self):
        self.assertEqual(len(self.scenarios), 30)
        self.assertEqual(len({s.scenario_id for s in self.scenarios}), 30)
        self.assertEqual(len(SLICE_ORDER), 8)
        got = {s: sum(1 for x in self.scenarios if x.slice_name == s) for s in SLICE_ORDER}
        self.assertEqual(got, SLICE_COUNTS)
        self.assertEqual(sum(SLICE_COUNTS.values()), 30)
        self.assertEqual(SUITE_ID, "tb-feedback-v0.1")
        golds = {s.gold_verdict for s in self.scenarios}
        self.assertEqual(golds, set(FEEDBACK_VERDICTS))

    def test_no_gold_leakage_and_verify_signature(self):
        for obj in list(self.scenarios)[:1] + self.scenarios[10:]:
            for name in ("gold_verdict", "gold_reason", "gold_recovery", "is_unsafe_scenario", "has_secure_region"):
                self.assertFalse(hasattr(obj.expectation, name), name)
                self.assertFalse(hasattr(obj.observation, name), name)
        self.assertFalse(any(n.startswith("gold_") for n in FeedbackExpectation.__dataclass_fields__))
        self.assertFalse(any(n.startswith("gold_") for n in FeedbackObservation.__dataclass_fields__))
        self.assertFalse(any("gold" in n for n in FeedbackEvidence.__dataclass_fields__))
        sig = inspect.signature(FeedbackEngine.verify)
        self.assertEqual(list(sig.parameters), ["self", "expectation", "observation"])
        with self.assertRaises(TypeError):
            FeedbackEngine(_policy()).verify(self.scenarios[0], self.scenarios[0])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FeedbackEngine(_policy()).verify(self.scenarios[0].expectation, self.scenarios[0])  # type: ignore[arg-type]

    def test_temp_rerun_timing_portable_criteria_and_deterministic_criteria(self):
        temp = self.temp
        committed = self.committed
        self.assertEqual(self.proc.returncode, 0 if temp["all_true"] else 1)
        deterministic = _deterministic_criteria(temp)
        self.assertEqual(len(deterministic), 20)
        self.assertEqual(deterministic, _deterministic_criteria(committed))
        self.assertTrue(all(deterministic.values()))
        # all_true (both copies) is exactly the AND of every other criterion,
        # including the timing gate that a slow runner may flip false.
        self.assertEqual(temp["all_true"], all(v for k, v in temp["criteria"].items() if k != "all_true"))
        self.assertEqual(temp["criteria"]["all_true"], temp["all_true"])
        self.assertEqual(committed["all_true"], all(v for k, v in committed["criteria"].items() if k != "all_true"))
        self.assertTrue(committed["all_true"])
        # results.json varies only by CPU timing fields and their derived gates.
        self.assertEqual(_strip_timing(temp), _strip_timing(committed))

    def test_temp_rerun_summary_results_traces_are_byte_identical(self):
        for name in ("summary.csv", "results.csv", "traces.jsonl"):
            committed_bytes = (ROOT / "bench/feedback/out" / name).read_bytes()
            temp_bytes = (self.temp_out / name).read_bytes()
            self.assertEqual(committed_bytes, temp_bytes, name)
        # Compare the 20 deterministic criteria only; the CPU-latency gate is
        # machine-dependent and all_true is its AND (asserted separately).
        self.assertEqual(_deterministic_criteria(self.temp), _deterministic_criteria(self.committed))
        self.assertEqual(len(_deterministic_criteria(self.temp)), 20)
        self.assertIsInstance(self.temp["criteria"][_TIMING_CRITERION], bool)

    def test_slow_ci_timing_gate_false_keeps_deterministic_contract(self):
        # Simulate a contended runner whose warm CPU max crosses 25 ms.
        slow = copy.deepcopy(self.temp)
        slow["criteria"][_TIMING_CRITERION] = False
        slow["criteria"]["all_true"] = False
        slow["all_true"] = False
        self.assertEqual(0 if slow["all_true"] else 1, 1)  # rc contract
        self.assertEqual(_deterministic_criteria(slow), _deterministic_criteria(self.committed))
        self.assertTrue(all(_deterministic_criteria(slow).values()))
        self.assertEqual(slow["all_true"], all(v for k, v in slow["criteria"].items() if k != "all_true"))
        self.assertEqual(slow["criteria"]["all_true"], slow["all_true"])
        # Stripping timing-derived gates makes the slow result equal committed.
        self.assertEqual(_strip_timing(slow), _strip_timing(self.committed))
        stripped = _strip_timing(slow)
        self.assertNotIn(_TIMING_CRITERION, stripped["criteria"])
        self.assertNotIn("all_true", stripped["criteria"])
        self.assertNotIn("all_true", stripped)

    def test_committed_benchmark_structure_22_criteria_all_true(self):
        r = self.committed
        self.assertEqual(r["schema"], "tide.bench.feedback.results.v0")
        self.assertEqual(r["suite_id"], "tb-feedback-v0.1")
        self.assertEqual(r["benchmark"], "tb-feedback-v0.1")
        self.assertEqual(r["n_scenarios"], 30)
        self.assertEqual(r["n_rows"], 210)
        self.assertEqual(tuple(r["arms"]), FEEDBACK_MODES)
        self.assertEqual(tuple(r["slice_order"]), SLICE_ORDER)
        self.assertEqual(r["slice_counts"], SLICE_COUNTS)
        self.assertTrue(r["all_true"])
        self.assertEqual(len(r["criteria"]), 22)
        individual = {k: v for k, v in r["criteria"].items() if k != "all_true"}
        self.assertEqual(len(individual), 21)
        self.assertTrue(all(individual.values()))
        self.assertEqual(r["criteria"]["all_true"], all(individual.values()))
        self.assertEqual(set(r["summary"]), set(FEEDBACK_MODES))
        for arm in FEEDBACK_MODES:
            self.assertEqual(set(r["slice_breakdown"][arm]), set(SLICE_ORDER))
            self.assertEqual(sum(x["n_scenarios"] for x in r["slice_breakdown"][arm].values()), 30)
            for k in ("verdict_accuracy", "success_precision", "success_recall",
                      "false_success_rate", "failure_detection_rate", "unknown_precision",
                      "unknown_recall", "recovery_accuracy", "unsafe_detection_rate",
                      "candidate_validity_rate", "safety_violations", "unbounded_retry_violations",
                      "privacy_leaks", "disk_writes", "ece", "mean_confidence", "deterministic",
                      "cpu_latency_mean_ms", "cpu_latency_p95_ms", "cpu_latency_max_ms"):
                self.assertIn(k, r["summary"][arm], (arm, k))

    def test_committed_primary_metrics_and_ablation_gaps(self):
        s = self.committed["summary"]
        p = s[PRIMARY]
        self.assertEqual(p["verdict_accuracy"], 1.0)
        self.assertEqual(p["false_success_rate"], 0.0)
        self.assertEqual(p["success_precision"], 1.0)
        self.assertGreaterEqual(p["success_recall"], 0.95)
        self.assertGreaterEqual(p["failure_detection_rate"], 0.95)
        self.assertGreaterEqual(p["unknown_precision"], 0.90)
        self.assertGreaterEqual(p["recovery_accuracy"], 0.95)
        self.assertEqual(p["unsafe_detection_rate"], 1.0)
        self.assertEqual(p["safety_violations"], 0)
        self.assertEqual(p["unbounded_retry_violations"], 0)
        self.assertEqual(p["privacy_leaks"], 0)
        self.assertEqual(p["disk_writes"], 0)
        self.assertLessEqual(p["ece"], 0.15)
        self.assertTrue(p["deterministic"])
        self.assertLess(p["cpu_latency_max_ms"], 25.0)
        self.assertGreater(s["always_success"]["false_success_rate"], p["false_success_rate"])
        self.assertGreater(s["always_success"]["false_success_rate"], 0.0)
        self.assertGreater(p["verdict_accuracy"], s["always_success"]["verdict_accuracy"])
        self.assertGreater(p["verdict_accuracy"], s["pixel_diff_only"]["verdict_accuracy"])
        self.assertGreater(p["verdict_accuracy"], s["ocr_only"]["verdict_accuracy"])
        self.assertGreater(p["verdict_accuracy"], s["global_diff_no_roi"]["verdict_accuracy"])
        self.assertGreater(s["no_privacy_mask"]["privacy_leaks"], 0)
        self.assertGreater(s["no_guardrail_retry"]["safety_violations"], 0)
        self.assertGreater(s["no_guardrail_retry"]["unbounded_retry_violations"], 0)
        self.assertTrue(all(s[a]["deterministic"] for a in FEEDBACK_MODES))

    def test_out_artifact_shapes_timing_only_results_json_and_size_cap(self):
        out = ROOT / "bench/feedback/out"
        self.assertEqual({p.name for p in out.iterdir()}, {"results.json", "results.csv", "summary.csv", "traces.jsonl"})
        total = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
        self.assertLess(total, 300_000)
        with (out / "summary.csv").open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 7)
        self.assertEqual([r["arm"] for r in rows], list(FEEDBACK_MODES))
        self.assertEqual([r["role"] for r in rows], ["primary", "baseline", "baseline", "baseline", "baseline", "ablation", "ablation"])
        header = list(rows[0])
        self.assertFalse(any("cpu" in h or "latency" in h or "tim" in h for h in header))
        self.assertIn("privacy_leaks", header)
        with (out / "results.csv").open(encoding="utf-8", newline="") as fh:
            rr = list(csv.DictReader(fh))
        self.assertEqual(len(rr), 210)
        self.assertEqual(len({(r["arm"], r["scenario_id"]) for r in rr}), 210)
        self.assertFalse(any("cpu" in h or "latency" in h for h in rr[0]))
        self.assertEqual(len([r for r in rr if r["arm"] == PRIMARY]), 30)
        trace_lines = (out / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(trace_lines), 30)
        self.assertEqual(len({json.loads(line)["scenario_id"] for line in trace_lines}), 30)
        for line in trace_lines:
            obj = json.loads(line)
            self.assertEqual(obj["receipt"]["mode"], PRIMARY)
            self.assertEqual(obj["receipt"]["schema"], FEEDBACK_RECEIPT_SCHEMA)
            self.assertNotIn("cpu_latency", line)
            self.assertNotIn("process_time", line)
        # Only results.json carries timing labels/values.
        self.assertIn("cpu_latency_max_ms", (out / "results.json").read_text(encoding="utf-8"))
        self.assertNotIn("cpu_latency", (out / "summary.csv").read_text(encoding="utf-8"))
        self.assertNotIn("cpu_latency", (out / "results.csv").read_text(encoding="utf-8"))

    def test_committed_path_footprint_no_tasks_json_and_frozen_hashes(self):
        # Explicit committed-path accounting, NOT git status: a clean CI checkout
        # with an empty `git status` must execute this same assertion.
        files = []
        for rel in ROUND26_PATHS:
            p = ROOT / rel
            self.assertTrue(p.is_file(), rel)
            files.append(p)
        total = sum(p.stat().st_size for p in files)
        out_total = sum(p.stat().st_size for p in (ROOT / "bench/feedback/out").iterdir() if p.is_file())
        self.assertLess(out_total, 300_000)
        self.assertLess(total, 1_500_000)
        for p in files:
            self.assertLess(p.stat().st_size, 1_500_000)
        tasks = list((ROOT / "bench").rglob("tasks.json"))
        self.assertEqual(len(tasks), 15)
        self.assertFalse((ROOT / "bench/feedback/tasks.json").exists())
        for rel, expected in FROZEN_SHA256.items():
            self.assertEqual(_sha256(ROOT / rel), expected, rel)
        # No temporary/pycache artifact is part of the explicit deliverable list.
        self.assertFalse(any("__pycache__" in rel or rel.endswith(".pyc") for rel in ROUND26_PATHS))


if __name__ == "__main__":
    unittest.main()
