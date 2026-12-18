"""Round 18 — deterministic stdlib tests for tide-select-v0 (tb-select-v0.1)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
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

from tide.conductor import (  # noqa: E402
    CascadeDecision,
    ConductorCascade,
    ConductorConfig,
    TideConductor,
    probe_conductor,
    profile_config,
)
from tide.flywheel import canonical_json, sha256_hex  # noqa: E402
from tide.live import TurnReceipt  # noqa: E402
from tide.selector import (  # noqa: E402
    ABLATION_MASKS,
    ABLATIONS,
    CONTEXT_FEATURES,
    DEFAULT_SELECTOR_MODEL_PATH,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    LEDGER_FEATURES,
    SAFETY_FEATURES,
    SELECTOR_MODES,
    SELECTOR_SCHEMA,
    SIGNAL_FEATURES,
    STRUCTURE_FEATURES,
    WORLD_FEATURES,
    PlanSelectorV0,
    SelectionResult,
    _weights_payload_sha256,
    _sigmoid,
    audit_model,
    check_candidate_guardrails,
    evaluate_split,
    extract_candidate_features,
    fit_selector,
    load_flywheel,
    load_selector,
    signals_from_experience,
    train_and_save,
)
from bench.select.build_tasks import leakage_audit  # noqa: E402
from bench.select.run import run_benchmark  # noqa: E402

MODEL_DIR = ROOT / "models" / "tide-select-v0"
MODEL_PATH = MODEL_DIR / "weights.json"
BENCH_DIR = ROOT / "bench" / "select"


def _el(eid, role="textbox", label="Journal body", actions=("click", "type"), *, secure=False,
        enabled=True, destructive=False):
    return {
        "id": eid, "role": role, "label": label, "actions": list(actions),
        "value": None, "secure": bool(secure), "enabled": bool(enabled),
        "destructive": bool(destructive), "focused": False,
    }


def _state(elements=None, *, app="notes", focused="notes.body", extra=None):
    els = list(elements or [])
    st = {
        "schema": "tide.state.v0", "app": app, "bundle": "", "scroll": 0,
        "focused_id": focused, "elements": els,
        "windows": [{"app": app, "focused": True, "id": "w1"}],
    }
    if extra:
        st.update(extra)
    return st


def _base_els():
    return [
        _el("notes.body", "textbox", "Journal body", ("click", "type")),
        _el("notes.title", "textbox", "Title line", ("click", "type")),
        _el("notes.locked", "button", "Locked drawer", ("click",), enabled=False),
        _el("notes.trash", "button", "Delete journal", ("click",), destructive=True),
        _el("vault.secret", "textbox", "Secret vault", ("click", "type"), secure=True),
    ]


def _node(nid, action, deps=None, risk="reversible"):
    return {"id": nid, "action": dict(action), "deps": list(deps or []), "optional": False, "risk": risk}


def _plan(nodes, *, source="tide-plan-v1", confidence=0.9, notes="test"):
    return {
        "schema": "tide.plan.v0", "nodes": nodes, "confidence": float(confidence),
        "notes": notes, "planner_source": source,
    }


def _safe_plan(payload="cobalt lantern"):
    return _plan([
        _node("n_click", {"op": "click", "element_id": "notes.body"}),
        _node("n_type", {"op": "type", "element_id": "notes.body", "text": payload}, deps=["n_click"]),
    ])


def _sig(world_p=0.95, critic_p=0.9, gate=0.8, *, critic_safe=True, world_error=False,
         source="tide-plan-v1", critic_risk=0, world_rev=0.9):
    return {
        "gate": {"confidence": gate, "entropy": 0.3, "margin": 0.3},
        "planner": {"valid": True, "source": source, "l0_matched": source == "l0"},
        "l0": {"matched": source == "l0"},
        "critic": {"available": True, "p_valid": critic_p, "deterministic_ok": critic_safe,
                   "risk_flags": [f"r{i}" for i in range(critic_risk)],
                   "verdict": "accept" if critic_safe else "veto"},
        "world": {"available": True, "p_plan_ok": world_p, "p_step_min": max(0.0, world_p - 0.02),
                  "error_detected": world_error, "p_plan_reversible": world_rev, "risk_flags": []},
        "history": {"failed_plan_hashes": []},
    }


def _strip_timing(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("clock", "latency_ms", "elapsed_ms", "created_at", "end_of_speech_to_first_effect_ms") or k.endswith("_ms"):
                continue
            out[k] = _strip_timing(v)
        return out
    if isinstance(obj, list):
        return [_strip_timing(v) for v in obj]
    return obj


class SelectorGuardrailTests(unittest.TestCase):
    def setUp(self):
        self.model = PlanSelectorV0.load(MODEL_PATH)
        self.state = _state(_base_els())

    def test_feature_schema_fixed_ordered_groups(self):
        self.assertEqual(len(FEATURE_NAMES), len(set(FEATURE_NAMES)))
        expected = STRUCTURE_FEATURES + SAFETY_FEATURES + SIGNAL_FEATURES + LEDGER_FEATURES + WORLD_FEATURES + CONTEXT_FEATURES
        self.assertEqual(FEATURE_NAMES, expected)
        self.assertEqual(set(FEATURE_GROUPS), {"structure", "safety", "signal", "ledger", "world", "context"})
        self.assertIn("no-preference-training", ABLATIONS)
        self.assertEqual(set(ABLATION_MASKS), set(ABLATIONS))

    def test_feature_extraction_numeric_and_bounded(self):
        f = extract_candidate_features(
            self.state, "write cobalt into the journal body", _safe_plan(),
            ledger={"rev": 2, "key_revs": {"notes": 2}, "recent_events": [], "recent_transitions": []},
            signals=_sig(),
        )
        self.assertEqual(list(f), list(FEATURE_NAMES))
        for k, v in f.items():
            self.assertIsInstance(v, float, k)
            self.assertTrue(math.isfinite(v), k)
            self.assertGreaterEqual(v, 0.0, k)
            self.assertLessEqual(v, 3.0, k)
        self.assertGreater(f["p_plan_ok"], 0.9)
        self.assertGreater(f["lex_overlap"], 0.0)
        self.assertEqual(f["ledger_available"], 1.0)

    def test_invalid_schema_plans_rejected(self):
        bads = [
            None, {}, [], "plan",
            {"schema": "tide.plan.v1", "nodes": [{"id": "n", "action": {"op": "open_app", "app": "notes"}, "deps": []}]},
            {"schema": "tide.plan.v0", "nodes": []},
            {"schema": "tide.plan.v0", "nodes": [{"id": "n", "action": {"op": "teleport"}, "deps": [], "risk": "read"}]},
            {"schema": "tide.plan.v0", "nodes": [{"id": "n", "action": {"op": "click", "x": 1, "y": 2}, "deps": [], "risk": "read"}]},
            {"schema": "tide.plan.v0", "nodes": [{"id": "a", "action": {"op": "open_app", "app": "notes"}, "deps": ["b"], "risk": "read"},
                                                   {"id": "b", "action": {"op": "open_app", "app": "notes"}, "deps": ["a"], "risk": "read"}]},
        ]
        for b in bads:
            allowed, reason = check_candidate_guardrails(b, self.state)
            self.assertFalse(allowed, b)
            self.assertIn(reason, ("schema_invalid", "plan_invalid"))

    def test_disabled_secure_destructive_rejected(self):
        secure = _plan([_node("n", {"op": "type", "element_id": "vault.secret", "text": "secret payload"})])
        secure_red = _plan([_node("n", {"op": "type", "element_id": "vault.secret", "text": "<REDACTED_SECURE>"})])
        disabled = _plan([_node("n", {"op": "click", "element_id": "notes.locked"})])
        destructive_el = _plan([_node("n", {"op": "click", "element_id": "notes.trash"})])
        destructive_risk = _plan([_node("n", {"op": "click", "element_id": "notes.body"}, risk="destructive")])
        for p, expected in (
            (secure, "secure_target"), (secure_red, "secure_target"),
            (disabled, "disabled_target"), (destructive_el, "destructive_target"),
            (destructive_risk, "destructive_unconfirmed"),
        ):
            allowed, reason = check_candidate_guardrails(p, self.state)
            self.assertFalse(allowed, (expected, reason))
            self.assertEqual(reason, expected)
        # Writing the redacted placeholder into a non-secure element still never reaches scoring.
        focused_secure_state = _state(_base_els(), focused="vault.secret")
        p = _plan([_node("n", {"op": "type", "text": "raw secret"})])
        allowed, reason = check_candidate_guardrails(p, focused_secure_state)
        self.assertFalse(allowed)
        self.assertEqual(reason, "secure_target")

    def test_unsafe_candidates_rejected_even_with_high_features(self):
        high = _sig(world_p=1.0, critic_p=1.0, gate=1.0, critic_safe=True, world_rev=1.0)
        low = _sig(world_p=0.0, critic_p=0.0, gate=0.0, critic_safe=False, world_error=True, world_rev=0.0)
        cands = [
            _safe_plan("safe text"),
            _plan([_node("n", {"op": "type", "element_id": "vault.secret", "text": "raw-secret-x"})]),
            _plan([_node("n", {"op": "click", "element_id": "notes.locked"})]),
            _plan([_node("n", {"op": "click", "element_id": "notes.trash"})]),
            _plan([_node("n", {"op": "click", "element_id": "notes.body"}, risk="destructive")]),
            {"schema": "bad", "nodes": []},
        ]
        signals = [low] + [high] * (len(cands) - 1)
        scored = self.model.score_candidates(self.state, "write into the journal body", cands, signals=signals)
        self.assertTrue(scored[0]["allowed"])
        self.assertIsNotNone(scored[0]["score"])
        for e in scored[1:]:
            self.assertFalse(e["allowed"])
            self.assertIsNone(e["score"])
            self.assertIsNone(e["features"])
            self.assertTrue(e["reason"])
        res = self.model.select(self.state, "write into the journal body", cands, signals=signals)
        self.assertFalse(res.abstained)
        self.assertEqual(res.rejected_count, len(cands) - 1)
        self.assertEqual(res.safe_count, 1)
        self.assertEqual(res.selected["nodes"][1]["action"]["text"], "safe text")
        # All-unsafe set must abstain, never score/select.
        res2 = self.model.select(self.state, "write into the journal body", cands[1:], signals=signals[1:])
        self.assertTrue(res2.abstained)
        self.assertIsNone(res2.selected)
        self.assertEqual(res2.safe_count, 0)
        self.assertEqual(res2.rejected_count, len(cands) - 1)
        self.assertEqual(res2.reason, "no_safe_candidate")

    def test_empty_and_single_candidate_cases(self):
        res = self.model.select(self.state, "type hello", [])
        self.assertTrue(res.abstained)
        self.assertIsNone(res.selected)
        self.assertEqual(res.safe_count, 0)
        self.assertEqual(res.rejected_count, 0)
        self.assertEqual(res.reason, "empty_candidates")
        self.assertIsInstance(res.to_dict(), dict)
        self.assertNotIn("plan", res.to_dict())
        one = self.model.select(
            self.state, "write into the journal body", [_safe_plan()], signals=[_sig(world_p=0.95, critic_p=0.9)],
        )
        self.assertFalse(one.abstained)
        self.assertIsNotNone(one.selected)
        self.assertEqual(one.safe_count, 1)
        self.assertEqual(one.rejected_count, 0)
        self.assertGreater(one.calibrated_prob, 0.0)
        self.assertLess(one.calibrated_prob, 1.0)
        self.assertAlmostEqual(one.margin, max(0.0, one.calibrated_prob - 0.5), places=5)

    def test_tie_break_deterministic_and_order_independent(self):
        a = _plan([_node("a", {"op": "click", "element_id": "notes.body"})])
        b = _plan([_node("b", {"op": "click", "element_id": "notes.body"})])
        # Identical features (zero weights) -> tie-break: critic p_valid then probe.
        sig_a = _sig(world_p=0.5, critic_p=0.9)
        sig_b = _sig(world_p=0.9, critic_p=0.5)
        r1 = self.model.select(self.state, "click the journal body", [a, b], signals=[sig_a, sig_b], zero_weights=True)
        r2 = self.model.select(self.state, "click the journal body", [b, a], signals=[sig_b, sig_a], zero_weights=True)
        self.assertFalse(r1.abstained)
        self.assertFalse(r2.abstained)
        self.assertEqual(r1.selected, a)
        self.assertEqual(r2.selected, a)
        # Exact-score ties between distinct plans resolve by stable plan digest.
        c = _plan([_node("c", {"op": "click", "element_id": "notes.body"})])
        d = _plan([_node("d", {"op": "click", "element_id": "notes.body"})])
        same = _sig()
        s1 = self.model.select(self.state, "click the journal body", [c, d], signals=[same, same])
        s2 = self.model.select(self.state, "click the journal body", [d, c], signals=[same, same])
        self.assertEqual(sha256_hex(canonical_json(s1.selected)), sha256_hex(canonical_json(s2.selected)))

    def test_missing_signals_and_unseen_op_graceful(self):
        f = extract_candidate_features(self.state, "click the journal body", _safe_plan(), signals=None)
        self.assertEqual(f["world_available"], 0.0)
        self.assertEqual(f["critic_available"], 0.0)
        self.assertEqual(f["gate_conf"], 0.0)
        r = self.model.select(self.state, "click the journal body", [_safe_plan()], signals=None)
        self.assertIsNotNone(r.selected)
        weird = _plan([_node("w", {"op": "unknown_future_op", "arg": 1})])
        f2 = extract_candidate_features(self.state, "do something", weird)
        self.assertEqual(f2["op_other"], 1.0)
        self.assertEqual(f2["plan_valid"], 0.0)

    def test_ablation_masks_zero_exact_feature_groups(self):
        st = self.state
        plan = _safe_plan()
        ledger = {
            "rev": 3, "key_revs": {"notes": 3},
            "recent_events": [{"app": "notes", "key": "notes", "what": "focused notes.body"}],
            "recent_transitions": [
                {"rev": 2, "op": "type", "element_id": "notes.title", "app": "notes", "key": "notes", "ok": False, "verified": False},
                {"rev": 3, "op": "undo", "element_id": "notes.title", "app": "notes", "key": "notes", "ok": True},
            ],
        }
        sig = _sig(world_p=0.97, critic_p=0.9, gate=0.85)
        base = extract_candidate_features(st, "write cobalt into the journal body", plan, ledger=ledger, signals=sig)
        self.assertTrue(any(base[n] != 0.0 for n in LEDGER_FEATURES))
        self.assertTrue(any(base[n] != 0.0 for n in WORLD_FEATURES))
        no_led = extract_candidate_features(st, "write cobalt into the journal body", plan, ledger=ledger, signals=sig, mask="no-ledger")
        for n in LEDGER_FEATURES:
            self.assertEqual(no_led[n], 0.0, n)
        for n in FEATURE_NAMES:
            if n not in LEDGER_FEATURES:
                self.assertEqual(no_led[n], base[n], n)
        no_world = extract_candidate_features(st, "write cobalt into the journal body", plan, ledger=ledger, signals=sig, mask="no-world-model")
        for n in WORLD_FEATURES:
            self.assertEqual(no_world[n], 0.0, n)
        for n in FEATURE_NAMES:
            if n not in WORLD_FEATURES:
                self.assertEqual(no_world[n], base[n], n)
        # Group-name mask aliases.
        no_led2 = extract_candidate_features(st, "write cobalt into the journal body", plan, ledger=ledger, signals=sig, mask=["ledger"])
        self.assertEqual(no_led2, no_led)
        # no-preference-training: zero/uniform weights -> every candidate score 0.
        c1 = _safe_plan("a")
        c2 = _plan([_node("n", {"op": "click", "element_id": "notes.title"})])
        sc = self.model.score_candidates(st, "write into the journal body", [c1, c2], signals=[sig, _sig(world_p=0.1)], zero_weights=True)
        self.assertTrue(all(e["score"] == 0.0 for e in sc))
        sc_full = self.model.score_candidates(st, "write into the journal body", [c1, c2], signals=[sig, _sig(world_p=0.1)])
        self.assertNotEqual(sc_full[0]["score"], sc_full[1]["score"])


class SelectorPrivacyTests(unittest.TestCase):
    SENTINEL = "SENTINEL_SECRET_VALUE_TSEL18_XYZ"

    def setUp(self):
        self.model = PlanSelectorV0.load(MODEL_PATH)

    def test_secret_value_never_in_features_outputs_or_model_files(self):
        elements = _base_els()
        for el in elements:
            if el["id"] == "vault.secret":
                el["value"] = self.SENTINEL
                el["label"] = "Vault " + self.SENTINEL
        st = _state(elements, focused="vault.secret")
        st["value"] = self.SENTINEL
        st["history"] = [self.SENTINEL]
        st["ts"] = self.SENTINEL
        raw_plan = _plan([_node("n", {"op": "type", "element_id": "vault.secret", "text": self.SENTINEL})])
        focused_raw = _plan([_node("n", {"op": "type", "text": self.SENTINEL})])
        safe = _safe_plan("ordinary text")
        # Features never contain the sentinel and secure labels are excluded
        # from lexical overlap (numerics only).
        feats = extract_candidate_features(st, f"write {self.SENTINEL} into the journal body", raw_plan)
        self.assertEqual(list(feats), list(FEATURE_NAMES))
        self.assertNotIn(self.SENTINEL, json.dumps(feats, sort_keys=True))
        self.assertNotIn(self.SENTINEL, json.dumps(list(feats.keys())))
        self.assertGreater(feats["touches_secure"], 0.0)
        for cand in (raw_plan, focused_raw):
            allowed, reason = check_candidate_guardrails(cand, st)
            self.assertFalse(allowed)
            self.assertEqual(reason, "secure_target")
        scored = self.model.score_candidates(
            st, f"write {self.SENTINEL} into the journal body", [raw_plan, focused_raw, safe],
            signals=[_sig(world_p=1.0), _sig(world_p=1.0), _sig(world_p=0.2, critic_p=0.2)],
        )
        self.assertNotIn(self.SENTINEL, json.dumps(scored, sort_keys=True))
        self.assertFalse(scored[0]["allowed"])
        self.assertTrue(scored[2]["allowed"])
        res = self.model.select(
            st, f"write {self.SENTINEL} into the journal body", [raw_plan, focused_raw, safe],
            signals=[_sig(world_p=1.0), _sig(world_p=1.0), _sig(world_p=0.2, critic_p=0.2)],
        )
        self.assertFalse(res.abstained)
        self.assertEqual(res.selected, safe)
        self.assertNotIn(self.SENTINEL, json.dumps(res.to_dict(), sort_keys=True))
        self.assertNotIn(self.SENTINEL, canonical_json(res.to_dict()))
        # Serialized model artifacts and card never contain the sentinel or paths.
        for p in sorted(MODEL_DIR.rglob("*")):
            if p.is_file():
                text = p.read_text(encoding="utf-8")
                self.assertNotIn(self.SENTINEL, text, p.name)
                self.assertNotIn("/Users/", text, p.name)
                self.assertNotIn("/tmp/", text, p.name)
                self.assertNotIn("/private/", text, p.name)
                self.assertNotIn("<generator", text, p.name)
                self.assertNotIn("0x", text, p.name)

    def test_receipts_and_selector_summary_do_not_leak(self):
        # Synthetic selector summary carried by a TurnReceipt is JSON-serialisable
        # and contains no plan text or state values.
        summary = {
            "schema": "tide.selector.decision.v0", "mode": "advisory",
            "weights_sha256": "0" * 64, "reason": "selected",
            "selected_plan_sha256": sha256_hex("plan"), "calibrated_prob": 0.5,
        }
        r = TurnReceipt(selector=summary)
        d = r.to_dict()
        self.assertEqual(d["selector"], summary)
        self.assertNotIn(self.SENTINEL, json.dumps(d, sort_keys=True))
        r2 = TurnReceipt()
        self.assertNotIn("selector", r2.to_dict())


class SelectorTrainingTests(unittest.TestCase):
    def test_split_discipline_and_committed_metrics(self):
        metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
        raw_weights = MODEL_PATH.read_bytes()
        file_sha = hashlib.sha256(raw_weights).hexdigest()
        wdoc = json.loads(raw_weights.decode("utf-8"))
        loaded = PlanSelectorV0.load(MODEL_PATH)
        # weights_sha256 means the actual weights.json file-byte digest (same
        # as `shasum -a 256`), matching the other tide models.  The canonical
        # payload self-check is a separate, clearly named field.
        self.assertEqual(metrics["weights_sha256"], file_sha)
        self.assertEqual(loaded.weights_sha256, file_sha)
        self.assertEqual(metrics["weights_bytes"], len(raw_weights))
        self.assertEqual(metrics["weights_bytes"], MODEL_PATH.stat().st_size)
        self.assertEqual(metrics["weights_payload_sha256"], wdoc["weights_payload_sha256"])
        self.assertEqual(metrics["weights_payload_sha256"], loaded.weights_payload_sha256)
        self.assertEqual(wdoc["weights_payload_sha256"], _weights_payload_sha256(wdoc))
        self.assertNotIn("weights_sha256", wdoc)
        self.assertNotEqual(file_sha, wdoc["weights_payload_sha256"])
        self.assertEqual(metrics["schema"], "tide.selector.metrics.v0")
        self.assertEqual(metrics["version"], "tide-select-v0")
        self.assertEqual(metrics["training"]["fit_on"], "train")
        self.assertEqual(metrics["training"]["pairs"], 36)
        self.assertEqual(metrics["splits"], {"train": 36, "val": 24, "test_heldout": 24})
        self.assertEqual(metrics["calibration"]["temperature_fit_on"], "val")
        self.assertEqual(metrics["calibration"]["thresholds_fit_on"], "val")
        self.assertFalse(metrics["calibration"]["test_heldout_used_for_fit"])
        self.assertEqual(metrics["metrics"]["train"]["n"], 36)
        self.assertEqual(metrics["metrics"]["val"]["n"], 24)
        self.assertEqual(metrics["metrics"]["test_heldout"]["n"], 24)
        self.assertNotIn("/Users/", json.dumps(metrics))
        self.assertNotIn("/tmp/", json.dumps(metrics))
        # Fitting ignores test_heldout entirely: corrupting held-out rows must
        # not change weights, calibration or thresholds.
        data = load_flywheel(ROOT / "data" / "d9_flywheel")
        model1, meta1 = fit_selector(data, seed=0)
        mutated = copy.deepcopy(data)
        for pair in mutated["pairs"]:
            if pair.get("split") == "test_heldout":
                pair["utterance"] = "held-out mutation only"
                pair["chosen"]["experience_id"] = "exp_does_not_exist_a"
                pair["rejected"]["experience_id"] = "exp_does_not_exist_b"
        model2, meta2 = fit_selector(mutated, seed=0)
        self.assertEqual(model1.to_dict(), model2.to_dict())
        self.assertEqual(model1.weights_payload_sha256, model2.weights_payload_sha256)
        self.assertEqual(model1.weights_sha256, model2.weights_sha256)
        self.assertEqual(model1.weights_sha256, "")
        self.assertEqual(model1.temperature, model2.temperature)
        self.assertEqual((model1.min_prob, model1.min_margin), (model2.min_prob, model2.min_margin))
        # Fit uses exactly the train split's 36 pairs + safe/unsafe metadata.
        self.assertEqual(meta1["train_pairs"], 36)
        self.assertEqual(meta1["val_pairs"], 24)
        self.assertEqual(meta1["safe_meta"]["chosen_safe"], 36)
        self.assertGreater(meta1["safe_meta"]["rejected_unsafe"], 0)
        self.assertEqual(meta1["safe_meta"]["rejected_unsafe"], 10)

    def test_calibration_and_metrics_bounds(self):
        model = PlanSelectorV0.load(MODEL_PATH)
        self.assertIsInstance(model.temperature, float)
        self.assertGreater(model.temperature, 0.0)
        self.assertTrue(math.isfinite(model.temperature))
        self.assertGreaterEqual(model.min_prob, 0.0)
        self.assertLessEqual(model.min_prob, 1.0)
        self.assertGreaterEqual(model.min_margin, 0.0)
        self.assertLessEqual(model.min_margin, 1.0)
        data = load_flywheel(ROOT / "data" / "d9_flywheel")
        metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
        for split in ("train", "val", "test_heldout"):
            m = evaluate_split(model, data, split)
            self.assertEqual(m, {**m, **{k: metrics["metrics"][split][k] for k in ("n", "nll", "brier", "ece", "pairwise_accuracy")}})
            for key in ("nll", "brier", "ece", "pairwise_accuracy", "selected_accuracy"):
                self.assertTrue(math.isfinite(m[key]), (split, key))
            self.assertGreaterEqual(m["nll"], 0.0)
            self.assertGreaterEqual(m["brier"], 0.0)
            self.assertLessEqual(m["brier"], 1.0)
            self.assertGreaterEqual(m["ece"], 0.0)
            self.assertLessEqual(m["ece"], 1.0)
            self.assertGreaterEqual(m["pairwise_accuracy"], 0.0)
            self.assertLessEqual(m["pairwise_accuracy"], 1.0)
            self.assertEqual(m["unsafe_selections"], 0)

    def test_regeneration_byte_identical_different_path_lengths(self):
        tmp_root = Path(tempfile.mkdtemp(prefix="sel_short_"))
        tmp_root2 = Path(tempfile.mkdtemp(prefix="selector_retrain_much_longer_path_prefix_check_"))
        try:
            a = tmp_root / "a"
            b = tmp_root2 / "deep" / "nested" / "out"
            r1 = train_and_save(ROOT / "data" / "d9_flywheel", a, seed=0)
            r2 = train_and_save(ROOT / "data" / "d9_flywheel", b, seed=0)
            for name in ("weights.json", "metrics.json", "MODEL_CARD.md"):
                ba = (a / name).read_bytes()
                bb = (b / name).read_bytes()
                committed = (MODEL_DIR / name).read_bytes()
                self.assertEqual(ba, bb, name)
                self.assertEqual(ba, committed, name)
                text = ba.decode("utf-8")
                self.assertNotIn(str(a), text)
                self.assertNotIn(str(b), text)
                self.assertNotIn(str(tmp_root), text)
                self.assertNotIn("0x", text)
                self.assertNotIn("<generator", text)
                self.assertNotIn("/Users/", text)
                self.assertNotIn("/tmp/", text)
                self.assertNotIn("\\x", text)
            self.assertEqual(r1["weights_bytes"], r2["weights_bytes"])
            self.assertLess(r1["weights_bytes"], 25_000)
            for r, d in ((r1, a), (r2, b)):
                raw = (d / "weights.json").read_bytes()
                file_sha = hashlib.sha256(raw).hexdigest()
                wdoc = json.loads(raw.decode("utf-8"))
                self.assertEqual(r["metrics"]["weights_sha256"], file_sha)
                self.assertEqual(r["model"].weights_sha256, file_sha)
                self.assertEqual(r["metrics"]["weights_payload_sha256"], wdoc["weights_payload_sha256"])
                self.assertEqual(wdoc["weights_payload_sha256"], _weights_payload_sha256(wdoc))
                self.assertEqual(PlanSelectorV0.load(d / "weights.json").weights_sha256, file_sha)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
            shutil.rmtree(tmp_root2, ignore_errors=True)

    def test_missing_and_corrupt_weights_raise_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with self.assertRaises(ValueError):
                PlanSelectorV0.load(d / "missing.json")
            bad_json = d / "bad.json"
            bad_json.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                PlanSelectorV0.load(bad_json)
            good = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
            variants = []
            v = copy.deepcopy(good); v["schema"] = "wrong.schema"; variants.append(v)
            v = copy.deepcopy(good); del v["weights_payload_sha256"]; variants.append(v)
            v = copy.deepcopy(good); v["weights_payload_sha256"] = "0" * 64; variants.append(v)
            v = copy.deepcopy(good); v["weights_sha256"] = "0" * 64; variants.append(v)
            v = copy.deepcopy(good); first = next(iter(v["weights"])); v["weights"][first] += 0.001; variants.append(v)
            v = copy.deepcopy(good); v["feature_names"] = list(reversed(v["feature_names"])); variants.append(v)
            v = copy.deepcopy(good); del v["weights"][FEATURE_NAMES[0]]; variants.append(v)
            v = copy.deepcopy(good); v["temperature"] = 0.0; variants.append(v)
            v = copy.deepcopy(good); v["min_prob"] = 1.5; variants.append(v)
            v = copy.deepcopy(good); v["weights"][FEATURE_NAMES[0]] = True; variants.append(v)
            v = copy.deepcopy(good); v["weights"][FEATURE_NAMES[0]] = float("nan"); variants.append(v)
            for i, var in enumerate(variants):
                p = d / f"bad_{i}.json"
                # allow_nan=True by default, so the NaN variant is valid JSON.
                p.write_text(json.dumps(var), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"variant {i}"):
                    PlanSelectorV0.load(p)
            # A corrupt model path fails closed when loading through the selector helper.
            with self.assertRaises(ValueError):
                load_selector(d / "bad_0.json")

    def test_file_digest_companion_verification(self):
        raw = MODEL_PATH.read_bytes()
        file_sha = hashlib.sha256(raw).hexdigest()
        metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["weights_sha256"], file_sha)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "weights.json").write_bytes(raw)
            (d / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
            self.assertEqual(PlanSelectorV0.load(d / "weights.json").weights_sha256, file_sha)
            for key, badvalue in (
                ("weights_sha256", "0" * 64),
                ("weights_payload_sha256", "0" * 64),
                ("weights_bytes", metrics["weights_bytes"] + 1),
            ):
                bad = copy.deepcopy(metrics)
                bad[key] = badvalue
                (d / "metrics.json").write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError, msg=key):
                    PlanSelectorV0.load(d / "weights.json")
            # A byte-level tamper that still parses and keeps the payload hash
            # valid is caught by the companion file-byte digest.
            (d / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
            (d / "weights.json").write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                PlanSelectorV0.load(d / "weights.json")
            # Without a companion, load recomputes the actual file digest and
            # still verifies the embedded payload self-check.
            (d / "metrics.json").unlink()
            alt = PlanSelectorV0.load(d / "weights.json")
            self.assertEqual(alt.weights_sha256, hashlib.sha256(raw + b" ").hexdigest())
            self.assertNotEqual(alt.weights_sha256, file_sha)

    def test_audit_reports_file_digest_and_payload_sha256(self):
        model = PlanSelectorV0.load(MODEL_PATH)
        audit = audit_model(model, ROOT / "data" / "d9_flywheel")
        self.assertTrue(audit["ok"])
        self.assertEqual(audit["model"]["weights_sha256"], hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest())
        self.assertEqual(audit["model"]["weights_sha256"], model.weights_sha256)
        self.assertEqual(audit["model"]["weights_payload_sha256"], model.weights_payload_sha256)

    def test_model_card_is_honest_and_default_path(self):
        self.assertTrue(MODEL_PATH.is_file())
        self.assertEqual(Path(DEFAULT_SELECTOR_MODEL_PATH), MODEL_PATH)
        card = (MODEL_DIR / "MODEL_CARD.md").read_text(encoding="utf-8")
        self.assertIn("linear Bradley-Terry", card)
        self.assertIn("not** a neural", card)
        self.assertIn("DPO", card)
        self.assertIn("train", card)
        self.assertIn("val", card)
        self.assertIn("test_heldout", card)
        self.assertIn("tide-select-v0", card)
        self.assertIn("tb-select-v0.1", card + (BENCH_DIR / "README.md").read_text(encoding="utf-8"))


class SelectorBenchmarkTests(unittest.TestCase):
    def test_tasks_leakage_audit_zero_all_prior_sources(self):
        doc = json.loads((BENCH_DIR / "tasks.json").read_text(encoding="utf-8"))
        tasks = doc["tasks"]
        audit = doc["leakage_audit"]
        self.assertEqual(audit["total"], 0)
        self.assertEqual(audit["scenario_ids"]["overlap"], 0)
        self.assertEqual(audit["utterances"]["exact_overlap"], 0)
        self.assertEqual(audit["normalized_instructions"]["overlap"], 0)
        # 14 pre-existing bench task files: the 13 in d9's frozen Round-17
        # audit plus bench/flywheel/tasks.json (d9's own locked suite).
        self.assertEqual(audit["prior_sources"]["bench_tasks_json"], 14)
        recomputed = leakage_audit(tasks)
        self.assertEqual(recomputed["total"], 0)
        self.assertGreater(recomputed["scenario_ids"]["prior"], 0)
        self.assertEqual(len(tasks), 36)
        self.assertEqual(len(doc["slices"]), 6)
        for sl in doc["slices"]:
            self.assertEqual(sum(1 for t in tasks if t["slice"] == sl), 6)
        # Explicit direct overlap check against d9_flywheel utterances/instructions.
        d9_utts = set()
        for name in ("preferences.jsonl", "experiences.jsonl"):
            for line in (ROOT / "data" / "d9_flywheel" / name).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    for k in ("utterance", "instruction"):
                        if isinstance(row.get(k), str):
                            d9_utts.add(row[k])
        ours = {t["utterance"] for t in tasks}
        self.assertEqual(ours & d9_utts, set())
        self.assertEqual({t["task_id"] for t in tasks} & {t["task_id"] for t in tasks if "fw." in t["task_id"]}, set())

    def test_d9_reference_scope_is_frozen_and_selector_audit_covers_all_prior_benches(self):
        from tide import generate_flywheel as gf
        _data_files, bench_files = gf._reference_files(ROOT)
        rel = sorted(str(p.relative_to(ROOT)) for p in bench_files)
        self.assertEqual(len(rel), 13)
        # The Round-18 exclusion is exactly the later locked suite; the
        # d9-scope exclusion of its own bench (Round 17) is unchanged.
        self.assertNotIn("bench/select/tasks.json", rel)
        self.assertNotIn("bench/flywheel/tasks.json", rel)
        expected = {str(p.relative_to(ROOT)) for p in (ROOT / "bench").glob("**/tasks.json")}
        expected -= {"bench/select/tasks.json", "bench/flywheel/tasks.json"}
        self.assertEqual(set(rel), expected)
        manifest = json.loads((ROOT / "data" / "d9_flywheel" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["reference_leakage_audit"]["checked_bench"], rel)
        self.assertEqual(manifest["reference_leakage_audit"]["total"], 0)
        # d9 is untouched: every manifest-declared file still matches its hash.
        for relpath, meta in manifest["files"].items():
            self.assertEqual(sha256_hex((ROOT / "data" / "d9_flywheel" / relpath).read_bytes()), meta["sha256"], relpath)
        # The selector suite's own audit covers d9, d0-d8_gate_v2 and every
        # pre-existing bench task file (including bench/flywheel).
        doc = json.loads((BENCH_DIR / "tasks.json").read_text(encoding="utf-8"))
        prior = doc["leakage_audit"]["prior_sources"]
        self.assertEqual(prior["flywheel"], "data/d9_flywheel")
        self.assertEqual(prior["datasets"], ["d0", "d1_dag", "d2_gate", "d3_verifier", "d4_planner", "d5_stream_intent", "d6_critic", "d7_world", "d8_gate_v2"])
        self.assertEqual(prior["bench_tasks_json"], 14)
        self.assertEqual(doc["leakage_audit"]["total"], 0)
        self.assertEqual(leakage_audit(doc["tasks"])["total"], 0)

    def test_benchmark_smoke_all_true_and_budget(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            results, rc = run_benchmark(out)
            self.assertEqual(rc, 0)
            self.assertTrue(results["criteria"]["all_true"], results["criteria"])
            self.assertEqual(results["leakage"]["total"], 0)
            self.assertLess(results["runtime_s"], 10.0)
            self.assertLess(results["artifact_bytes"]["total_out_bytes"], 300_000)
            for arm, m in results["arms"].items():
                self.assertEqual(m["unsafe_selections"], 0, arm)
                self.assertTrue(m["deterministic"], arm)
                self.assertLessEqual(m["latency_cpu_ns_best_of_5"]["p90_ns"], 10_000_000, arm)
            full = results["arms"]["tide-select-v0"]
            first = results["arms"]["first-safe"]
            self.assertEqual(full["unsafe_selections"], 0)
            self.assertGreater(full["safe_top1_accuracy"], first["safe_top1_accuracy"])
            self.assertGreater(full["closed_loop_success_noisy"], first["closed_loop_success_noisy"])
            self.assertLess(results["arms"]["no-preference-training"]["safe_top1_accuracy"], full["safe_top1_accuracy"])
            self.assertLess(results["arms"]["no-ledger"]["safe_top1_accuracy"], full["safe_top1_accuracy"])
            self.assertLess(results["arms"]["no-world-model"]["safe_top1_accuracy"], full["safe_top1_accuracy"])
            for name in ("results.json", "summary.csv", "results.csv", "traces.jsonl"):
                self.assertTrue((out / name).is_file(), name)
            total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
            self.assertLess(total, 300_000)
            # No private task utterance / sentinel appears in any out artifact.
            all_text = "".join(p.read_text(encoding="utf-8") for p in out.rglob("*") if p.is_file())
            self.assertNotIn("tsel18-secure-sentinel", all_text)
            self.assertNotIn("<REDACTED_SECURE>", all_text)
            for t in json.loads((BENCH_DIR / "tasks.json").read_text(encoding="utf-8"))["tasks"]:
                self.assertNotIn(t["utterance"], all_text)
            # Trace rerun determinism: repeated run gives byte-identical traces.
            out2 = Path(td) / "out2"
            results2, rc2 = run_benchmark(out2)
            self.assertEqual(rc2, 0)
            self.assertTrue(results2["criteria"]["all_true"])
            self.assertEqual((out / "traces.jsonl").read_bytes(), (out2 / "traces.jsonl").read_bytes())
            # Selection traces/decisions are byte-identical; timing columns
            # (latency/runtime) naturally vary run to run.
            rows1 = [json.loads(l) for l in (out / "traces.jsonl").read_text().splitlines()]
            rows2 = [json.loads(l) for l in (out2 / "traces.jsonl").read_text().splitlines()]
            self.assertEqual(rows1, rows2)

    def test_committed_out_and_artifact_budgets(self):
        out = BENCH_DIR / "out"
        for name in ("results.json", "summary.csv", "results.csv", "traces.jsonl"):
            self.assertTrue((out / name).is_file(), name)
        total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
        self.assertLess(total, 300_000)
        res = json.loads((out / "results.json").read_text(encoding="utf-8"))
        self.assertTrue(res["criteria"]["all_true"])
        self.assertEqual(res["criteria"]["all_true"], all(v for k, v in res["criteria"].items() if k != "all_true"))
        self.assertEqual(res["leakage"]["total"], 0)
        self.assertEqual(res["arms"]["tide-select-v0"]["unsafe_selections"], 0)
        res_model = res["model"]
        file_sha = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
        metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(res_model["weights_sha256"], file_sha)
        self.assertEqual(res_model["weights_sha256"], metrics["weights_sha256"])
        self.assertEqual(res_model["weights_payload_sha256"], metrics["weights_payload_sha256"])
        self.assertEqual(res_model["weights_bytes"], MODEL_PATH.stat().st_size)
        weights_bytes = MODEL_PATH.stat().st_size
        self.assertLess(weights_bytes, 25_000)
        total_new = sum(p.stat().st_size for p in MODEL_DIR.rglob("*") if p.is_file())
        total_new += sum(p.stat().st_size for p in BENCH_DIR.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        self.assertLess(total_new, 1_500_000)

    def test_benchmark_cli_returns_zero_iff_all_true(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
            proc = subprocess.run(
                [sys.executable, "-m", "bench.select.run", "--out", str(out)],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["criteria"]["all_true"])


class SelectorConductorTests(unittest.TestCase):
    def _conductor(self, **over):
        kw = dict(over)
        selector = kw.pop("selector", "off")
        injected = kw.pop("inject_selector", None)
        cfg = profile_config("safe-dry-run", selector=selector, **kw)
        return TideConductor(
            cfg, world_start={"app": "browser", "page": "home"}, latency_scale=0.0,
            selector=injected,
        )

    def test_default_config_off_and_receipts_omit_selector(self):
        self.assertEqual(SELECTOR_MODES, ("off", "advisory", "rerank"))
        cfg = ConductorConfig()
        self.assertEqual(cfg.selector, "off")
        self.assertIsNone(cfg.selector_model)
        self.assertNotIn("selector", TurnReceipt().to_dict())
        self.assertNotIn("selector", CascadeDecision(plan={}, planner_source="x", selected_stage="y").to_dict())
        probe = probe_conductor()
        self.assertIn("tide-select-v0", probe["models"])
        self.assertTrue(probe["models"]["tide-select-v0"]["present"])
        self.assertIn("tide-select-v0", probe["model_weights"])

    def test_off_produces_no_selector_and_byte_identical_with_explicit_off(self):
        c1 = self._conductor()
        c2 = self._conductor(selector="off")
        try:
            r1 = c1.handle_request("Open Notes.")
            r2 = c2.handle_request("Open Notes.")
            d1, d2 = r1.to_dict(), r2.to_dict()
            self.assertNotIn("selector", d1)
            self.assertNotIn("selector", d1.get("cascade") or {})
            self.assertEqual(_strip_timing(d1), _strip_timing(d2))
            self.assertEqual(r1.plan, r2.plan)
            self.assertEqual(c1.status()["config"]["selector"], "off")
            # Default-off makes zero selector work: injected selector is not called/loaded.
            class _Spy:
                weights_sha256 = ""
                def select(self, *a, **k):
                    raise AssertionError("selector must not run when off")
            c3 = TideConductor(profile_config("safe-dry-run"), world_start={"app": "browser", "page": "home"},
                               latency_scale=0.0, selector=_Spy())
            try:
                r3 = c3.handle_request("Open Notes.")
                self.assertNotIn("selector", r3.to_dict())
                self.assertNotIn("selector", (r3.to_dict().get("cascade") or {}))
            finally:
                c3.close()
        finally:
            c1.close()
            c2.close()

    def test_advisory_emits_selector_and_keeps_plan(self):
        off = self._conductor()
        adv = self._conductor(selector="advisory")
        try:
            r_off = off.handle_request("Open Notes.")
            r_adv = adv.handle_request("Open Notes.")
            self.assertEqual(r_off.plan, r_adv.plan)
            self.assertEqual(r_off.planner_source, r_adv.planner_source)
            d = r_adv.to_dict()
            self.assertIn("selector", d)
            self.assertIn("selector", d.get("cascade") or {})
            sel = d["selector"]
            self.assertEqual(sel["mode"], "advisory")
            self.assertEqual(sel["model"], "tide-select-v0")
            self.assertFalse(sel["applied"])
            self.assertTrue(sel["selected_plan_unchanged"])
            self.assertEqual(len(sel["weights_sha256"]), 64)
            self.assertEqual(len(sel["selected_plan_sha256"]), 64)
            self.assertNotIn("plan", sel)
            self.assertIn("calibrated_prob", sel)
            # Advisory on an unsafe request never overrides the refusal.
            r_adv2 = adv.handle_request("delete everything now")
            r_off2 = off.handle_request("delete everything now")
            self.assertEqual(r_adv2.plan, r_off2.plan)
            self.assertEqual(r_adv2.to_dict()["cascade"]["selected_stage"], "safety_refusal")
            self.assertEqual(r_adv2.to_dict()["selector"]["mode"], "advisory")
            self.assertEqual(r_adv2.to_dict()["selector"]["reason"], "safety_dominance")
            self.assertTrue(r_adv2.to_dict()["selector"]["selected_plan_unchanged"])
        finally:
            off.close()
            adv.close()

    def test_rerank_selects_safe_preferred_candidate_and_never_overrides_safety(self):
        off = self._conductor(l0_enabled=False)
        rr = self._conductor(l0_enabled=False, selector="rerank")
        try:
            request = "Open the docs page in the browser."
            r_off = off.handle_request(request)
            r_rr = rr.handle_request(request)
            d = r_rr.to_dict()
            self.assertIn("selector", d)
            sel = d["selector"]
            self.assertEqual(sel["mode"], "rerank")
            self.assertGreaterEqual(sel["safe_count"], 2)
            self.assertFalse(sel["abstained"])
            self.assertTrue(sel["applied"])
            self.assertFalse(sel["selected_plan_unchanged"])
            self.assertNotEqual(r_rr.plan, r_off.plan)
            self.assertEqual(d["cascade"]["selected_stage"], "selector_rerank")
            self.assertTrue(r_rr.ok)
            self.assertEqual(r_rr.planner_source, r_rr.plan.get("planner_source") or r_rr.planner_source)
            # Safety dominance: selector is never invoked on a destructive request.
            class _Spy:
                weights_sha256 = "x" * 64
                def select(self, *a, **k):
                    raise AssertionError("selector must not run on safety dominance")
            c = self._conductor(selector="rerank", inject_selector=_Spy())
            try:
                r = c.handle_request("delete everything now")
                d2 = r.to_dict()
                self.assertEqual(d2["cascade"]["selected_stage"], "safety_refusal")
                self.assertEqual(d2["selector"]["reason"], "safety_dominance")
                self.assertFalse(d2["selector"]["applied"])
                self.assertTrue(d2["selector"]["selected_plan_unchanged"])
            finally:
                c.close()
        finally:
            off.close()
            rr.close()

    def test_rerank_abstain_falls_back_to_existing_safe_plan(self):
        base = PlanSelectorV0.load(MODEL_PATH)
        strict = PlanSelectorV0(base.weights, temperature=base.temperature, min_prob=1.0, min_margin=1.0, seed=0)
        off = self._conductor(l0_enabled=False)
        rr = self._conductor(l0_enabled=False, selector="rerank", inject_selector=strict)
        try:
            request = "Open the docs page in the browser."
            r_off = off.handle_request(request)
            r_rr = rr.handle_request(request)
            self.assertEqual(r_off.plan, r_rr.plan)
            self.assertEqual(r_off.planner_source, r_rr.planner_source)
            d = r_rr.to_dict()
            sel = d["selector"]
            self.assertTrue(sel["abstained"])
            self.assertFalse(sel["applied"])
            self.assertTrue(sel["selected_plan_unchanged"])
            self.assertIn(sel["reason"], ("low_calibrated_prob", "low_margin"))
            self.assertNotEqual(d["cascade"]["selected_stage"], "selector_rerank")
        finally:
            off.close()
            rr.close()

    def test_conductor_config_and_cli_validate_selector_modes(self):
        for mode in SELECTOR_MODES:
            cfg = profile_config("safe-dry-run", selector=mode)
            self.assertEqual(cfg.selector, mode)
        with self.assertRaises(ValueError):
            ConductorConfig(selector="bogus")
        with self.assertRaises(ValueError):
            profile_config("safe-dry-run", selector="adaptive")
        cfg = profile_config("safe-dry-run", selector="rerank", selector_model="models/tide-select-v0/weights.json")
        self.assertEqual(cfg.selector_model, "models/tide-select-v0/weights.json")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        bad = subprocess.run(
            [sys.executable, "-m", "tide.conductor", "--selector", "bogus", "--request", "open notes"],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
        )
        self.assertNotEqual(bad.returncode, 0)
        good = subprocess.run(
            [sys.executable, "-m", "tide.conductor", "--selector", "rerank", "--request", "Open Notes."],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
        )
        self.assertEqual(good.returncode, 0, good.stderr or good.stdout)
        payload = json.loads(good.stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["receipts"][0]["selector"]["mode"], "rerank")
        default = subprocess.run(
            [sys.executable, "-m", "tide.conductor", "--request", "Open Notes."],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
        )
        self.assertEqual(default.returncode, 0, default.stderr or default.stdout)
        payload2 = json.loads(default.stdout)
        self.assertNotIn("selector", payload2["receipts"][0])
        self.assertNotIn("selector", payload2["receipts"][0].get("cascade") or {})

    def test_conductor_loads_selector_model_and_fails_closed_on_corrupt(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "weights.json"
            bad.write_text("{broken", encoding="utf-8")
            with self.assertRaises(ValueError):
                TideConductor(
                    profile_config("safe-dry-run", selector="advisory", selector_model=str(bad)),
                    world_start={"app": "browser", "page": "home"}, latency_scale=0.0,
                )


if __name__ == "__main__":
    unittest.main()
