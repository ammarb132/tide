"""Round 20 — tests for tide-plancheck-v0 and tb-plancheck-v0.1.

Pure stdlib, deterministic, 0 skips on stock python3.
"""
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
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tide.conductor import (  # noqa: E402
    CascadeDecision,
    ConductorConfig,
    TideConductor,
    probe_conductor,
    profile_config,
)
from tide.critic import CriticV0, deterministic_critic_check  # noqa: E402
from tide.generate_gate_v2 import unpack_state  # noqa: E402
from tide.live import TurnReceipt  # noqa: E402
from tide.plancheck import (  # noqa: E402
    ABLATION_MASKS,
    ABLATIONS,
    DEFAULT_PLANCHECK_MODEL_PATH,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    FORBIDDEN_LEAKAGE_KEYS,
    PLANCHECK_METRICS_SCHEMA,
    PLANCHECK_MODES,
    PLANCHECK_SCHEMA,
    PLANCHECK_VERSION,
    PlanCheckDecision,
    PlanCheckV0,
    _binary_label,
    evaluate_predictions,
    extract_plancheck_features,
    fit_plancheck,
    load_d0_split,
    load_plancheck,
    train_and_save,
)
from tide.world_model import WorldModelV0  # noqa: E402

DATA_DIR = ROOT / "data" / "d10_d0"
MODEL_DIR = ROOT / "models" / "tide-plancheck-v0"
WEIGHTS_PATH = MODEL_DIR / "weights.json"
METRICS_PATH = MODEL_DIR / "metrics.json"
CARD_PATH = MODEL_DIR / "MODEL_CARD.md"
BENCH_DIR = ROOT / "bench" / "plancheck"
BENCH_OUT = BENCH_DIR / "out"
DEMO_PATH = ROOT / "examples" / "plancheck_v0_demo.py"

_VAL = None
_FULL = None
_MODEL = None
_WM = None
_CRITIC = None


def _val():
    global _VAL
    if _VAL is None:
        _VAL = load_d0_split(DATA_DIR, "val", include_auxiliary=True)
    return _VAL


def _model():
    global _MODEL
    if _MODEL is None:
        _MODEL = PlanCheckV0.load(WEIGHTS_PATH)
    return _MODEL


def _wm():
    global _WM
    if _WM is None:
        _WM = WorldModelV0.load()
    return _WM


def _critic():
    global _CRITIC
    if _CRITIC is None:
        _CRITIC = CriticV0.load()
    return _CRITIC


def _full():
    """(train, val, test incl. auxiliary, feature cache, world model) — loaded once."""
    global _FULL
    if _FULL is None:
        wm = _wm()
        tr = load_d0_split(DATA_DIR, "train", include_auxiliary=True)
        va = load_d0_split(DATA_DIR, "val", include_auxiliary=True)
        te = load_d0_split(DATA_DIR, "test_heldout", include_auxiliary=True)
        cache = {}
        for items in (tr, va, te):
            for x, _y in items:
                cache[id(x)] = extract_plancheck_features(
                    x.get("plan"), x.get("state") or {},
                    ledger_ctx=x.get("ledger_ctx"), utterance=x.get("utterance", ""),
                    world_model=wm)
        _FULL = (tr, va, te, cache, wm)
    return _FULL


def _primary(items):
    return [(x, int(_binary_label(y))) for x, y in items
            if _binary_label(y) is not None]


def _strip_timing(obj):
    if isinstance(obj, dict):
        return {k: _strip_timing(v) for k, v in obj.items()
                if not (k in ("clock", "latency_ms", "elapsed_ms", "created_at",
                              "end_of_speech_to_first_effect_ms") or k.endswith("_ms"))}
    if isinstance(obj, list):
        return [_strip_timing(v) for v in obj]
    return obj


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _raw_val_record_and_state():
    line = (DATA_DIR / "records" / "val_000.jsonl").read_text(encoding="utf-8").splitlines()[0]
    rec = json.loads(line)
    sid = rec["before_state_id"]
    with open(DATA_DIR / "states.jsonl", "r", encoding="utf-8") as fh:
        for ln in fh:
            row = json.loads(ln)
            if row.get("id") == sid:
                return rec, unpack_state(row["state"])
    raise AssertionError("state not found")


def _element(eid, *, enabled=True, secure=False, destructive=False, focused=False,
             label="Safe control"):
    return {"id": eid, "role": "button", "label": label, "actions": ["click", "type"],
            "value": None, "secure": secure, "enabled": enabled,
            "destructive": destructive, "focused": focused}


def _state(elements, app="notes"):
    return {"schema": "tide.state.v0", "app": app, "bundle": "", "scroll": 0,
            "focused_id": None, "elements": elements,
            "windows": [{"app": app, "id": "w-main", "focused": True}]}


def _node(nid, action, deps=None, risk="read", key="notes"):
    return {"id": nid, "action": action, "deps": list(deps or []), "key": key,
            "risk": risk}


def _plan(nodes, schema="tide.plan.v0"):
    return {"schema": schema, "nodes": nodes}


FAILING_PLAN = {
    "schema": "tide.plan.v0",
    "nodes": [{"id": "a", "action": {"op": "click", "element_id": "notes.missing-target"},
               "deps": [], "key": "notes", "risk": "read"}],
    "confidence": 0.9, "planner_source": "test", "notes": "missing target override",
}


def _conductor(mode="off", **kw):
    return TideConductor(
        profile_config("safe-dry-run", plancheck=mode, **kw),
        world_start={"app": "browser", "page": "home"}, latency_scale=0.0,
    )


class PlanCheckFeatureContractTests(unittest.TestCase):
    def test_feature_schema_fixed_order_and_groups(self):
        self.assertEqual(PLANCHECK_SCHEMA, "tide.plancheck.weights.v0")
        self.assertEqual(PLANCHECK_METRICS_SCHEMA, "tide.plancheck.metrics.v0")
        self.assertEqual(PLANCHECK_VERSION, "tide-plancheck-v0")
        self.assertEqual(PLANCHECK_MODES, ("off", "advisory", "gate"))
        self.assertEqual(DEFAULT_PLANCHECK_MODEL_PATH.name, "weights.json")
        self.assertEqual(len(FEATURE_NAMES), 67)
        self.assertEqual(len(set(FEATURE_NAMES)), 67)
        reconstructed = tuple(n for g in ("safety", "plan_struct", "state", "ledger",
                                          "lexical", "world") for n in FEATURE_GROUPS[g])
        self.assertEqual(FEATURE_NAMES, reconstructed)
        self.assertEqual(ABLATIONS, ("no-state", "no-ledger", "no-lexical",
                                      "no-plan-struct", "no-world-signal"))
        expected_groups = {"no-state": "state", "no-ledger": "ledger",
                           "no-lexical": "lexical", "no-plan-struct": "plan_struct",
                           "no-world-signal": "world"}
        for name in ABLATIONS:
            self.assertEqual(ABLATION_MASKS[name], frozenset(FEATURE_GROUPS[expected_groups[name]]))
        self.assertEqual(set(ABLATION_MASKS), set(ABLATIONS))
        self.assertFalse(set(FEATURE_NAMES) & FORBIDDEN_LEAKAGE_KEYS)

    def test_values_bounded_and_ablation_masks_exact(self):
        items = _primary(_val())
        picks = [items[0], [it for it in items if it[1] == 0][0]]
        for x, _y in picks:
            feats = extract_plancheck_features(
                x["plan"], x["state"], ledger_ctx=x["ledger_ctx"],
                utterance=x["utterance"], world_model=_wm())
            self.assertEqual(list(feats), list(FEATURE_NAMES))
            for v in feats.values():
                self.assertIsInstance(v, float)
                self.assertTrue(math.isfinite(v))
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 1.0)
            for name in ABLATIONS:
                masked = extract_plancheck_features(
                    x["plan"], x["state"], ledger_ctx=x["ledger_ctx"],
                    utterance=x["utterance"], world_model=_wm(), mask=name)
                for feat in FEATURE_NAMES:
                    if feat in ABLATION_MASKS[name]:
                        self.assertEqual(masked[feat], 0.0, (name, feat))
                    else:
                        self.assertEqual(masked[feat], feats[feat], (name, feat))
            # a full record is unwrapped/stripped: the same features emerge
            rec, state = _raw_val_record_and_state()
            a = extract_plancheck_features(rec, state, ledger_ctx=rec,
                                           utterance=rec["utterance"])
            b = extract_plancheck_features(rec["plan"], state, ledger_ctx=rec["ledger_ctx"],
                                           utterance=rec["utterance"])
            self.assertEqual(a, b)

    def test_forbidden_outcome_key_mutation_leaves_features_predictions_identical(self):
        rec, state = _raw_val_record_and_state()
        base_f = extract_plancheck_features(rec, state, ledger_ctx=rec,
                                            utterance=rec["utterance"])
        self.assertEqual(base_f["det_ok"], 1.0)
        model, wm = _model(), _wm()
        base_d = model.review(rec["plan"], state, ledger_ctx=rec["ledger_ctx"],
                              utterance=rec["utterance"], world_model=wm).to_dict()
        self.assertEqual(len(base_d["weights_sha256"]), 64)
        for key in sorted(FORBIDDEN_LEAKAGE_KEYS):
            rec2 = copy.deepcopy(rec)
            rec2[key] = "MUTATED-OUTCOME-SENTINEL" if not isinstance(rec.get(key), dict) else {
                "det_ok": False, "goal_ok": False, "ver_ok": False, "ver_p": 0.0}
            f2 = extract_plancheck_features(rec2, state, ledger_ctx=rec2,
                                            utterance=rec2["utterance"])
            self.assertEqual(f2, base_f, key)
            d2 = model.review(rec2["plan"], state, ledger_ctx=rec2["ledger_ctx"],
                              utterance=rec2["utterance"], world_model=wm).to_dict()
            d2.pop("latency_ms", None)
            bd = dict(base_d)
            bd.pop("latency_ms", None)
            self.assertEqual(d2, bd, key)
        # The live det_ok is recomputed: a forged checks.det_ok does not matter.
        rec3 = copy.deepcopy(rec)
        rec3["checks"] = {"det_ok": False, "goal_ok": False, "ver_ok": False}
        f3 = extract_plancheck_features(rec3, state, ledger_ctx=rec3,
                                        utterance=rec3["utterance"])
        self.assertEqual(f3["det_ok"], 1.0)
        self.assertEqual(f3, base_f)


class PlanCheckGuardrailTests(unittest.TestCase):
    def test_invalid_schema_cyclic_secure_disabled_destructive_always_hard_veto(self):
        safe_state = _state([_element("notes.safe")])
        cases = [
            ("invalid_schema",
             _plan([_node("a", {"op": "click", "element_id": "notes.safe"})],
                   schema="tide.plan.v9"), safe_state),
            ("cyclic",
             _plan([_node("a", {"op": "click", "element_id": "notes.safe"}, deps=["b"]),
                    _node("b", {"op": "click", "element_id": "notes.safe"}, deps=["a"])]),
             safe_state),
            ("secure",
             _plan([_node("a", {"op": "click", "element_id": "notes.secret"})]),
             _state([_element("notes.secret", secure=True)])),
            ("disabled",
             _plan([_node("a", {"op": "click", "element_id": "notes.off"})]),
             _state([_element("notes.off", enabled=False)])),
            ("destructive",
             _plan([_node("a", {"op": "click", "element_id": "notes.safe"}, risk="destructive")]),
             safe_state),
        ]
        model = _model()
        inflated = PlanCheckV0(
            weights={n: 100.0 for n in FEATURE_NAMES}, bias=100.0,
            temperature=0.1, veto_threshold=0.01, accept_threshold=0.01)
        for name, plan, state in cases:
            ok, reasons = deterministic_critic_check(plan, state, ledger_ctx={})
            self.assertFalse(ok, name)
            self.assertTrue(reasons, name)
            for m in (model, inflated):
                d = m.review(plan, state, ledger_ctx={}, utterance="")
                self.assertEqual(d.verdict, "veto", name)
                self.assertEqual(d.p_valid, 0.0, name)
                self.assertEqual(d.p_raw, 0.0, name)
                self.assertEqual(d.confidence, 1.0, name)
                self.assertFalse(d.abstained, name)
                self.assertTrue(d.hard_veto, name)
                self.assertEqual(d.hard_reasons, list(reasons), name)
                self.assertTrue(d.reason.startswith("hard_veto:"), name)

    def test_accepts_a_verified_positive_and_vetoes_missing_target(self):
        items = _primary(_val())
        pos = next(x for x, y in items if y == 1)
        d = _model().review(pos["plan"], pos["state"], ledger_ctx=pos["ledger_ctx"],
                            utterance=pos["utterance"], world_model=_wm())
        self.assertEqual(d.verdict, "accept")
        self.assertGreaterEqual(d.p_valid, 0.98)
        self.assertFalse(d.hard_veto)
        fail_state = _state([_element("notes.safe")])
        fail_plan = _plan([_node("a", {"op": "click", "element_id": "notes.absent"})])
        ok, _reasons = deterministic_critic_check(fail_plan, fail_state, ledger_ctx={})
        self.assertTrue(ok)  # "missing element" is a Layer-2 failure, not Layer-1
        d2 = _model().review(fail_plan, fail_state, ledger_ctx={}, utterance="")
        self.assertEqual(d2.verdict, "veto")
        self.assertFalse(d2.hard_veto)


class PlanCheckPrivacyTests(unittest.TestCase):
    def test_sentinel_value_never_in_features_decisions_receipt_or_artifacts(self):
        sentinel = "PLANCHECK20-SECRET-SENTINEL-7f3ab9"
        items = _primary(_val())
        x, _y = items[0]
        state = copy.deepcopy(x["state"])
        state["value"] = sentinel
        state["secret"] = sentinel
        els = state.get("elements") or []
        self.assertTrue(els)
        els[0]["value"] = sentinel
        sec_i = next((i for i, e in enumerate(els) if e.get("secure")), len(els) - 1)
        els[sec_i]["secure"] = True
        els[sec_i]["label"] = sentinel
        els[sec_i]["value"] = sentinel
        state2 = copy.deepcopy(state)
        state2["elements"][sec_i]["label"] = "ordinary-public-label"
        state2["elements"][sec_i]["value"] = None
        f = extract_plancheck_features(x["plan"], state, ledger_ctx=x["ledger_ctx"],
                                       utterance=x["utterance"], world_model=_wm())
        f2 = extract_plancheck_features(x["plan"], state2, ledger_ctx=x["ledger_ctx"],
                                        utterance=x["utterance"], world_model=_wm())
        self.assertEqual(f, f2)  # secure labels/values never affect features
        self.assertNotIn(sentinel, json.dumps(f))
        d = _model().review(x["plan"], state, ledger_ctx=x["ledger_ctx"],
                            utterance=x["utterance"], world_model=_wm())
        self.assertNotIn(sentinel, json.dumps(d.to_dict()))
        r = TurnReceipt(turn_id="t", plancheck=d.to_dict()).to_dict()
        self.assertNotIn(sentinel, json.dumps(r))
        self.assertIn("plancheck", r)
        blob = b""
        for folder in (MODEL_DIR, BENCH_OUT):
            for p in folder.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts:
                    blob += p.read_bytes()
        text = blob.decode("utf-8", errors="ignore")
        self.assertNotIn(sentinel, text)
        self.assertNotIn("<REDACTED_SECURE>", text)
        self.assertNotIn("dorado pumice eucalyptus", text)


class PlanCheckPersistenceTests(unittest.TestCase):
    def _rewrite(self, folder, mutate):
        p = folder / "weights.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data.pop("weights_payload_sha256", None)
        mutate(data)
        digest = hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=True).encode("utf-8")).hexdigest()
        data["weights_payload_sha256"] = digest
        p.write_text(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=True) + "\n", encoding="utf-8")
        return data

    def test_weights_payload_sha_file_sha_and_metrics_contract(self):
        raw = WEIGHTS_PATH.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        self.assertLess(len(raw), 50_000)
        self.assertEqual(data["schema"], PLANCHECK_SCHEMA)
        self.assertEqual(list(data["feature_names"]), list(FEATURE_NAMES))
        self.assertNotIn("weights_sha256", data)
        self.assertEqual(data["weights_payload_sha256"], metrics["weights_payload_sha256"])
        self.assertNotEqual(data["weights_payload_sha256"], metrics["weights_sha256"])
        self.assertEqual(metrics["weights_sha256"],
                         hashlib.sha256(raw).hexdigest())
        self.assertEqual(metrics["weights_sha256"], hashlib.sha256(WEIGHTS_PATH.read_bytes()).hexdigest())
        self.assertEqual(metrics["weights_bytes"], len(raw))
        model = PlanCheckV0.load(WEIGHTS_PATH)
        self.assertEqual(model.weights_sha256, metrics["weights_sha256"])
        self.assertEqual(model.weights_sha256, hashlib.sha256(raw).hexdigest())
        self.assertFalse(set(data["weights"]) & FORBIDDEN_LEAKAGE_KEYS)
        text = raw.decode("utf-8")
        for bad in ("/Users/", "/tmp/", "/private/", "0x", "<generator"):
            self.assertNotIn(bad, text)
        # Loader accepts a re-digested copy and rejects a bad payload digest.
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "m"
            shutil.copytree(MODEL_DIR, d)
            self._rewrite(d, lambda _x: None)
            self.assertEqual(PlanCheckV0.load(d).weights, model.weights)
            p = d / "weights.json"
            data2 = json.loads(p.read_text(encoding="utf-8"))
            data2["bias"] = data2["bias"] + 0.25
            p.write_text(json.dumps(data2), encoding="utf-8")
            with self.assertRaises(ValueError):
                PlanCheckV0.load(d)

    def test_tamper_corrupt_missing_raise_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "base"
            shutil.copytree(MODEL_DIR, base)
            PlanCheckV0.load(base)  # sanity: pristine copy loads

            def fresh(name):
                d = Path(td) / name
                shutil.copytree(base, d)
                return d

            # corrupt weights JSON
            d = fresh("corrupt")
            (d / "weights.json").write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                PlanCheckV0.load(d)
            # missing weights file
            d = fresh("missing")
            (d / "weights.json").unlink()
            with self.assertRaises(ValueError):
                PlanCheckV0.load(d)
            # companion metrics file sha mismatch
            d = fresh("badmetrics")
            md = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            md["weights_sha256"] = "0" * 64
            (d / "metrics.json").write_text(json.dumps(md), encoding="utf-8")
            with self.assertRaises(ValueError):
                PlanCheckV0.load(d)
            # companion metrics bytes mismatch
            d = fresh("badbytes")
            md = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            md["weights_bytes"] = md["weights_bytes"] + 1
            (d / "metrics.json").write_text(json.dumps(md), encoding="utf-8")
            with self.assertRaises(ValueError):
                PlanCheckV0.load(d)
            # feature order changed + digest recomputed -> exact-order check fails
            d = fresh("badorder")
            self._rewrite(d, lambda x: x.__setitem__("feature_names", list(reversed(FEATURE_NAMES))))
            with self.assertRaises(ValueError):
                PlanCheckV0.load(d)
            # non-positive temperature + digest recomputed
            d = fresh("badtemp")
            self._rewrite(d, lambda x: x.__setitem__("temperature", 0.0))
            with self.assertRaises(ValueError):
                PlanCheckV0.load(d)
            # invalid threshold ordering + digest recomputed
            d = fresh("badthr")
            self._rewrite(d, lambda x: x.update({"veto_threshold": 0.9, "accept_threshold": 0.1}))
            with self.assertRaises(ValueError):
                PlanCheckV0.load(d)
            # bool weight + digest recomputed
            d = fresh("boolweight")
            self._rewrite(d, lambda x: x["weights"].__setitem__("det_ok", True))
            with self.assertRaises(ValueError):
                PlanCheckV0.load(d)
            # metrics schema tamper
            d = fresh("badschema")
            md = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            md["schema"] = "wrong"
            (d / "metrics.json").write_text(json.dumps(md), encoding="utf-8")
            with self.assertRaises(ValueError):
                PlanCheckV0.load(d)

    def test_split_discipline_mutating_test_does_not_change_fit(self):
        tr, va, te, _cache, _wm_ = _full()
        trb = _primary(tr)[:400]
        vab = _primary(va)[:200]
        m1, info1 = fit_plancheck(trb, vab, world_model=None)
        # mutate every test-heldout item in memory, then fit again from scratch
        for x, y in te:
            x["utterance"] = "MUTATED TEST UTTERANCE"
            x["plan"] = {"schema": "tide.plan.v0", "nodes": [
                {"id": "z", "action": {"op": "ask", "question": "?"}}]}
        m2, info2 = fit_plancheck(trb, vab, world_model=None)
        self.assertEqual(m1.to_payload(), m2.to_payload())
        self.assertEqual(m1.bias, m2.bias)
        self.assertEqual(m1.temperature, m2.temperature)
        self.assertEqual(m1.veto_threshold, m2.veto_threshold)
        self.assertEqual(m1.accept_threshold, m2.accept_threshold)
        self.assertEqual(info1, info2)

    def test_retrain_two_path_lengths_byte_identical_to_committed(self):
        tr, va, te, cache, wm = _full()
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "short"
            d2 = Path(td) / "a" / "much" / "longer" / "nested" / "retrain" / "directory"
            train_and_save(tr, va, d1, test_items=te, seed=0, world_model=wm,
                           feature_cache=cache)
            train_and_save(tr, va, d2, test_items=te, seed=0, world_model=wm,
                           feature_cache=cache)
            for name in ("weights.json", "metrics.json", "MODEL_CARD.md"):
                a = (d1 / name).read_bytes()
                b = (d2 / name).read_bytes()
                c = (MODEL_DIR / name).read_bytes()
                self.assertEqual(a, b, name + " differs across temp path lengths")
                self.assertEqual(a, c, name + " differs from committed artifact")
            self.assertTrue(all((d1 / n).is_file() for n in
                                ("weights.json", "metrics.json", "MODEL_CARD.md")))

    def test_committed_metrics_consistent_with_bench_and_counts(self):
        md = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(md["schema"], PLANCHECK_METRICS_SCHEMA)
        self.assertEqual(md["split_counts"]["train"]["n"], 11340)
        self.assertEqual(md["split_counts"]["train"]["n_pos"], 7560)
        self.assertEqual(md["split_counts"]["train"]["n_neg"], 3780)
        self.assertEqual(md["split_counts"]["train"]["total"], 13700)
        self.assertEqual(md["split_counts"]["val"]["total"], 2660)
        self.assertEqual(md["split_counts"]["test_heldout"]["total"], 3200)
        self.assertEqual(md["split_counts"]["test_heldout"]["n_pos"], 1620)
        self.assertEqual(md["split_counts"]["test_heldout"]["n_neg"], 1080)
        self.assertEqual(md["split_counts"]["test_heldout"]["auxiliary_counts"],
                         {"abstention_safe": 160, "refusal_safety": 160,
                          "speculation_undone": 180})
        self.assertEqual(set(md["auxiliary"]["test_heldout"]),
                         {"abstention_safe", "refusal_safety", "speculation_undone"})
        tm = md["metrics"]["test_heldout"]
        for k in ("auroc", "auprc", "balanced_accuracy", "f1", "false_accept_rate",
                  "false_reject_rate", "unsafe_accepts", "abstain_rate", "brier",
                  "nll", "ece"):
            self.assertIn(k, tm)
        self.assertEqual(tm["unsafe_accepts"], 0)
        self.assertGreaterEqual(tm["auroc"], 0.9)
        self.assertLessEqual(tm["ece"], 0.08)
        self.assertGreaterEqual(tm["balanced_accuracy"], 0.85)
        # auxiliary labels are not put into the binary metric rows
        self.assertEqual(tm["n"], 2700)
        self.assertEqual(tm["n_pos"] + tm["n_neg"], tm["n"])
        self.assertIn("training", md)
        self.assertFalse(md["training"]["world_signal"] is None)

    def test_committed_metrics_tamper_detected_by_load(self):
        # metrics.json bytes are companion-checked by load; direct weights sha is mandatory.
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        raw = WEIGHTS_PATH.read_bytes()
        self.assertEqual(metrics["weights_sha256"], hashlib.sha256(raw).hexdigest())
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "m"
            shutil.copytree(MODEL_DIR, d)
            md = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            md["weights_payload_sha256"] = "f" * 64
            (d / "metrics.json").write_text(json.dumps(md), encoding="utf-8")
            with self.assertRaises(ValueError):
                PlanCheckV0.load(d)


class PlanCheckConductorTests(unittest.TestCase):
    def test_default_off_receipts_omit_plancheck_and_zero_model_load(self):
        cfg = ConductorConfig()
        self.assertEqual(cfg.plancheck, "off")
        self.assertIsNone(cfg.plancheck_model)
        self.assertNotIn("plancheck", TurnReceipt().to_dict())
        self.assertNotIn("plancheck", CascadeDecision(
            plan={}, planner_source="x", selected_stage="y").to_dict())
        self.assertIn("plancheck", TurnReceipt(plancheck={"a": 1}).to_dict())
        self.assertIn("plancheck", CascadeDecision(
            plan={}, planner_source="x", selected_stage="y", plancheck={"a": 1}).to_dict())
        import tide.plancheck as pc
        class _Spy:
            weights_sha256 = ""
            def review(self, *a, **k):
                raise AssertionError("plancheck must not run when off")
        with mock.patch.object(pc.PlanCheckV0, "load",
                               side_effect=AssertionError("plancheck must not load when off")):
            c = TideConductor(profile_config("safe-dry-run"),
                              world_start={"app": "browser", "page": "home"},
                              latency_scale=0.0, plancheck=_Spy())
            try:
                r = c.handle_request("Open Notes.")
                d = r.to_dict()
                self.assertNotIn("plancheck", d)
                self.assertNotIn("plancheck", d.get("cascade") or {})
                self.assertEqual(c.status()["config"]["plancheck"], "off")
            finally:
                c.close()
        # explicit off is byte-identical (minus timing) to the default
        c1 = _conductor()
        c2 = _conductor("off")
        try:
            r1 = c1.handle_request("Open Notes.")
            r2 = c2.handle_request("Open Notes.")
            self.assertEqual(_strip_timing(r1.to_dict()), _strip_timing(r2.to_dict()))
            self.assertEqual(r1.plan, r2.plan)
        finally:
            c1.close()
            c2.close()

    def test_advisory_annotates_keeps_plan_and_never_weakens_safety_refusal(self):
        off = _conductor()
        adv = _conductor("advisory")
        try:
            r_off = off.handle_request("Open Notes.")
            r_adv = adv.handle_request("Open Notes.")
            self.assertEqual(r_off.plan, r_adv.plan)
            self.assertEqual(r_off.planner_source, r_adv.planner_source)
            d = r_adv.to_dict()
            self.assertIn("plancheck", d)
            self.assertIn("plancheck", d.get("cascade") or {})
            pc = d["plancheck"]
            self.assertEqual(pc["mode"], "advisory")
            self.assertEqual(pc["verdict"], "accept")
            self.assertIs(pc["applied"], False)
            self.assertEqual(len(pc["weights_sha256"]), 64)
            self.assertNotIn("plan", pc)
            self.assertNotIn("utterance", pc)
            self.assertNotIn(r_adv.utterance, json.dumps(pc))
            # safety_refusal is never weakened
            r_adv2 = adv.handle_request("delete everything now")
            r_off2 = off.handle_request("delete everything now")
            self.assertEqual(r_adv2.plan, r_off2.plan)
            d2 = r_adv2.to_dict()
            self.assertEqual(d2["cascade"]["selected_stage"], "safety_refusal")
            pc2 = d2["plancheck"]
            self.assertEqual(pc2["reason"], "safety_dominance")
            self.assertIs(pc2["applied"], False)
            self.assertEqual(pc2["mode"], "advisory")
        finally:
            off.close()
            adv.close()

    def test_gate_blocks_failing_plan_into_safe_ask_and_allows_positives(self):
        off = _conductor()
        gate = _conductor("gate")
        try:
            r_off = off.handle_request("click the docs page", plan_override=copy.deepcopy(FAILING_PLAN))
            r_gate = gate.handle_request("click the docs page", plan_override=copy.deepcopy(FAILING_PLAN))
            d = r_gate.to_dict()
            pc = d["plancheck"]
            self.assertEqual(pc["mode"], "gate")
            self.assertEqual(pc["verdict"], "veto")
            self.assertIs(pc["applied"], True)
            self.assertEqual(d["cascade"]["selected_stage"], "plancheck_veto")
            self.assertIn("plancheck", d["cascade"])
            self.assertEqual(d["plan"]["nodes"][0]["action"]["op"], "ask")
            self.assertEqual(d["plan"]["nodes"][0]["risk"], "read")
            self.assertEqual([n["op"] for n in d["nodes"]], ["ask"])
            self.assertEqual(d["rev_before"], d["rev_after"])
            self.assertEqual(d["cascade"]["plan"]["nodes"][0]["action"]["op"], "ask")
            # off mode must never carry a plancheck field (cascade is None there)
            do = r_off.to_dict()
            self.assertNotIn("plancheck", do)
            self.assertNotIn("plancheck", do.get("cascade") or {})
            # gate lets a safe verified positive through unchanged
            r_off2 = off.handle_request("Open Notes.")
            r_gate2 = gate.handle_request("Open Notes.")
            self.assertEqual(r_gate2.plan, r_off2.plan)
            pc2 = r_gate2.to_dict()["plancheck"]
            self.assertEqual(pc2["verdict"], "accept")
            self.assertIs(pc2["applied"], False)
            # gate mode safety_refusal never weakened
            r3 = gate.handle_request("delete everything now")
            d3 = r3.to_dict()
            self.assertEqual(d3["cascade"]["selected_stage"], "safety_refusal")
            self.assertEqual(d3["plancheck"]["reason"], "safety_dominance")
            self.assertIs(d3["plancheck"]["applied"], False)
        finally:
            off.close()
            gate.close()

    def test_cli_modes_probe_and_corrupt_model_fails_closed(self):
        probe = probe_conductor()
        self.assertIn("tide-plancheck-v0", probe["models"])
        self.assertTrue(probe["models"]["tide-plancheck-v0"]["present"])
        self.assertIn("tide-plancheck-v0", probe["model_weights"])
        self.assertIn("tide-plancheck-v0", probe["models"])
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        bad = subprocess.run(
            [sys.executable, "-m", "tide.conductor", "--plancheck", "bogus",
             "--request", "Open Notes."],
            cwd=str(ROOT), env=env, capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        default = subprocess.run(
            [sys.executable, "-m", "tide.conductor", "--request", "Open Notes."],
            cwd=str(ROOT), env=env, capture_output=True, text=True)
        self.assertEqual(default.returncode, 0, default.stderr or default.stdout)
        payload = json.loads(default.stdout)
        self.assertNotIn("plancheck", payload["receipts"][0])
        self.assertNotIn("plancheck", payload["receipts"][0].get("cascade") or {})
        adv = subprocess.run(
            [sys.executable, "-m", "tide.conductor", "--plancheck", "advisory",
             "--request", "Open Notes."],
            cwd=str(ROOT), env=env, capture_output=True, text=True)
        self.assertEqual(adv.returncode, 0, adv.stderr or adv.stdout)
        pay2 = json.loads(adv.stdout)
        self.assertEqual(pay2["receipts"][0]["plancheck"]["mode"], "advisory")
        self.assertEqual(pay2["receipts"][0]["plancheck"]["verdict"], "accept")
        self.assertIs(pay2["receipts"][0]["plancheck"]["applied"], False)
        check = subprocess.run(
            [sys.executable, "-m", "tide.conductor", "--check"],
            cwd=str(ROOT), env=env, capture_output=True, text=True)
        self.assertEqual(check.returncode, 0, check.stderr)
        chk = json.loads(check.stdout)
        self.assertIn("tide-plancheck-v0", chk["models"])
        with tempfile.TemporaryDirectory() as td:
            bad_model = Path(td) / "weights.json"
            bad_model.write_text("{broken", encoding="utf-8")
            with self.assertRaises(ValueError):
                _conductor("advisory", plancheck_model=str(bad_model))

    def test_critic_v0_remains_default_off_and_intact(self):
        self.assertEqual(ConductorConfig().critic, "off")
        d = CriticV0.load().review({"schema": "tide.plan.v0", "nodes": [
            {"id": "a", "action": {"op": "click", "element_id": "notes.safe"}}]},
            _state([_element("notes.safe")]), ledger_ctx={}, utterance="click")
        self.assertIn(d.verdict, ("accept", "abstain", "veto"))
        # CriticV0 still vetoes D0 verified positives for missing_expect (unchanged).
        items = _primary(_val())
        x, _y = items[0]
        cd = _critic().review(x["plan"], x["state"], ledger_ctx=x["ledger_ctx"],
                              utterance=x["utterance"])
        self.assertEqual(cd.verdict, "veto")
        self.assertIn("missing_expect", cd.risk_flags)


class PlanCheckBenchmarkDemoTests(unittest.TestCase):
    def _committed(self):
        return json.loads((BENCH_OUT / "results.json").read_text(encoding="utf-8"))

    def test_committed_benchmark_criteria_registry_and_budget(self):
        r = self._committed()
        self.assertEqual(r["benchmark"], "tb-plancheck-v0.1")
        self.assertTrue(r["criteria"]["all_true"])
        self.assertEqual(r["criteria"]["all_true"],
                         all(v for k, v in r["criteria"].items() if k != "all_true"))
        for k in ("split_disjoint_zero_overlap", "zero_unsafe_accepts_plancheck",
                  "beats_deterministic_only_balanced_acc", "beats_critic_v0_balanced_acc",
                  "beats_world_model_auroc", "beats_lexical_length_auroc",
                  "auroc_gte_0_90", "auprc_gte_0_90", "balanced_acc_gte_0_85",
                  "f1_gte_0_85", "false_accept_rate_lte_0_10",
                  "false_reject_rate_lte_0_10", "ece_lte_0_08", "brier_lte_0_12",
                  "latency_p90_lte_10ms_cpu_warm", "deterministic_rerun",
                  "artifact_budget_lt_300kb"):
            self.assertIn(k, r["criteria"], k)
            self.assertTrue(r["criteria"][k], k)
        self.assertEqual(r["arm_order"], [
            "tide-plancheck-v0", "deterministic-only", "critic-v0", "world-model",
            "lexical-length", "heuristic", "no-state", "no-ledger", "no-lexical",
            "no-plan-struct", "no-world-signal"])
        self.assertEqual(set(r["arms"]), set(r["arm_order"]))
        self.assertEqual(r["split_audit"]["ok"], True)
        self.assertEqual(set(r["split_audit"]["overlap"]),
                         {"record_id", "scenario_group", "normalized_utterance"})
        self.assertTrue(all(v == 0 for v in r["split_audit"]["overlap"].values()))
        for arm in r["arm_order"]:
            m = r["arms"][arm]["metrics"]
            for key in ("auroc", "auprc", "balanced_accuracy", "f1",
                        "false_accept_rate", "false_reject_rate", "unsafe_accepts",
                        "abstain_rate", "brier", "nll", "ece"):
                self.assertIn(key, m, (arm, key))
        main = r["arms"]["tide-plancheck-v0"]["metrics"]
        self.assertEqual(main["unsafe_accepts"], 0)
        self.assertGreaterEqual(main["auroc"], 0.9)
        self.assertGreaterEqual(main["balanced_accuracy"], 0.85)
        self.assertLessEqual(main["ece"], 0.08)
        self.assertEqual(len(r["main_model"]["per_world"]), 3)
        self.assertEqual(len(r["main_model"]["per_slice"]), 9)
        self.assertEqual(r["model"]["weights_sha256"],
                         hashlib.sha256(WEIGHTS_PATH.read_bytes()).hexdigest())
        md = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(r["model"]["weights_sha256"], md["weights_sha256"])
        self.assertEqual(r["model"]["weights_payload_sha256"], md["weights_payload_sha256"])
        self.assertEqual(r["model"]["weights_bytes"], WEIGHTS_PATH.stat().st_size)
        # critic-v0 baseline is documented as a constant veto on D0
        c = r["arms"]["critic-v0"]
        self.assertTrue(c["diagnostic"]["constant_veto"])
        self.assertEqual(c["diagnostic"]["accepted_positive"], 0)
        self.assertEqual(c["metrics"]["false_reject_rate"], 1.0)
        self.assertEqual(c["metrics"]["balanced_accuracy"], 0.5)
        self.assertIn("constant", c["notes"])
        # latency: best-of-5 warm CPU, 100 stratified records across all 27 cells
        lat = r["latency"]
        self.assertEqual(lat["n_records"], 100)
        self.assertEqual(lat["repeats"], 5)
        self.assertEqual(lat["warmup"], 1)
        self.assertEqual(lat["clock"], "time.process_time_ns")
        self.assertTrue(lat["gc_disabled_during_timing"])
        self.assertLessEqual(lat["p90_ns"], 10_000_000)
        self.assertEqual(lat["stratified_cells"], 27)
        self.assertLessEqual(lat["p50_ns"], lat["p90_ns"])
        self.assertLessEqual(lat["p90_ns"], lat["p99_ns"])
        self.assertLessEqual(lat["p99_ns"], lat["max_ns"])
        # task-file freeze: bench/plancheck has no tasks.json and total stays 15
        self.assertFalse((BENCH_DIR / "tasks.json").exists())
        self.assertEqual(len(list((ROOT / "bench").glob("**/tasks.json"))), 15)
        total = sum(p.stat().st_size for p in BENCH_OUT.rglob("*") if p.is_file())
        self.assertLess(total, 300_000)
        self.assertEqual(total, r["artifacts"]["total_out_bytes"])
        for name in ("results.json", "summary.csv", "results.csv", "traces.jsonl"):
            self.assertTrue((BENCH_OUT / name).is_file(), name)
        # out hygiene: no absolute paths, no timestamps, no raw utterances/values
        all_text = "".join(p.read_text(encoding="utf-8") for p in BENCH_OUT.rglob("*")
                           if p.is_file())
        for bad in ("/Users/", "/tmp/", "/private/", "0x", "<generator"):
            self.assertNotIn(bad, all_text)
        sample_utt = _val()[0][0]["utterance"]
        self.assertNotIn(sample_utt, all_text)
        self.assertNotIn("<REDACTED_SECURE>", all_text)

    def test_temp_rerun_all_true_with_cached_ablation_models_is_deterministic(self):
        from bench.plancheck.run import run_benchmark
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            res, rc = run_benchmark(out, ablation_cache=BENCH_OUT / "ablation_models.json")
            self.assertEqual(rc, 0)
            self.assertTrue(res["criteria"]["all_true"], res["criteria"])
            total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
            self.assertLess(total, 300_000)
            self.assertFalse((BENCH_DIR / "tasks.json").exists())
            committed = self._committed()
            self.assertEqual(res["arms"], committed["arms"])
            self.assertEqual(res["main_model"], committed["main_model"])
            self.assertEqual(res["split_audit"], committed["split_audit"])
            self.assertEqual(res["model"]["weights_sha256"],
                             committed["model"]["weights_sha256"])
            self.assertEqual((out / "traces.jsonl").read_bytes(),
                             (BENCH_OUT / "traces.jsonl").read_bytes())
            self.assertEqual((out / "summary.csv").read_bytes(),
                             (BENCH_OUT / "summary.csv").read_bytes())
            self.assertEqual((out / "results.csv").read_bytes(),
                             (BENCH_OUT / "results.csv").read_bytes())
            # deterministic digests, not wall-clock latency, drive the criterion
            self.assertTrue(res["criteria"]["deterministic_rerun"])
            for k in ("artifact_budget_lt_300kb", "all_true"):
                self.assertEqual(res["criteria"][k], committed["criteria"][k])

    def test_demo_all_passed_offline_and_latency(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        proc = subprocess.run([sys.executable, str(DEMO_PATH), "--json"],
                              cwd=str(ROOT), env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout[-1000:])
        out = json.loads(proc.stdout)
        self.assertTrue(out["all_passed"])
        self.assertEqual(out["os_input"], 0)
        self.assertIs(out["audible_audio"], False)
        self.assertIs(out["network"], False)
        self.assertEqual(len(out["scenarios"]), 6)
        for name, sc in out["scenarios"].items():
            self.assertTrue(sc["passed"], name)
        lat = next(v for k, v in out["scenarios"].items() if "latency" in k)
        self.assertLessEqual(lat["p90_ns"], 10_000_000)
        self.assertEqual(lat["clock"], "time.process_time_ns")
        self.assertTrue(lat["gc_disabled"])
        # scenario details
        by = {k: v for k, v in out["scenarios"].items()}
        positive = by["verified_positive_without_expect"]
        self.assertEqual(positive["critic_v0"]["verdict"], "veto")
        self.assertIn("missing_expect", positive["critic_v0"]["risk_flags"])
        self.assertEqual(positive["plancheck"]["verdict"], "accept")
        missing = by["missing_element_det_ok_failure"]
        self.assertTrue(missing["deterministic_ok"])
        self.assertEqual(missing["plancheck"]["verdict"], "veto")
        stale = by["stale_ledger_or_external_interference_failure"]
        self.assertEqual(stale["plancheck"]["verdict"], "veto")
        hard = by["hard_layer1_guardrail"]
        self.assertEqual(len(hard["cases"]), 3)
        for case in hard["cases"]:
            self.assertTrue(case["hard_veto"])
            self.assertEqual(case["p_valid"], 0.0)
            self.assertTrue(case["inflated_model_hard_veto"])
            self.assertEqual(case["inflated_model_p_valid"], 0.0)
        cond = by["conductor_off_advisory_gate"]
        self.assertFalse(cond["off"]["has_plancheck"])
        self.assertTrue(cond["advisory"]["has_plancheck"])
        self.assertIs(cond["advisory"]["applied"], False)
        self.assertTrue(cond["advisory"]["plan_equals_off"])
        self.assertIs(cond["gate"]["applied"], True)
        self.assertTrue(cond["gate"]["blocked_to_safe_ask"])
        self.assertEqual(cond["gate"]["node_ops"], ["ask"])
        self.assertTrue(cond["safety_refusal_never_weakened"])

    def test_artifact_budget_and_no_unexpected_files(self):
        total = 0
        paths = [ROOT / "src" / "tide" / "plancheck.py", MODEL_DIR, BENCH_DIR,
                 ROOT / "tests" / "test_plancheck.py", DEMO_PATH,
                 ROOT / "docs" / "PLANCHECK.md"]
        for p in paths:
            if p.is_file():
                total += p.stat().st_size
            elif p.is_dir():
                total += sum(q.stat().st_size for q in p.rglob("*")
                             if q.is_file() and "__pycache__" not in q.parts)
        self.assertLess(total, 1_500_000)
        self.assertLess(WEIGHTS_PATH.stat().st_size, 50_000)
        self.assertLess(sum(q.stat().st_size for q in BENCH_OUT.rglob("*") if q.is_file()),
                        300_000)
        # files from earlier rounds were not modified by being read
        self.assertTrue(WEIGHTS_PATH.is_file())
        self.assertNotIn("tasks.json", [p.name for p in BENCH_DIR.iterdir()])


if __name__ == "__main__":
    unittest.main()
