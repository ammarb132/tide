"""Round 21 tests: tide-select-v1 feature contract, guardrails, train/calibrate,
persistence digests, additive Conductor integration, locked tb-select-v1.0,
offline demo and path-independent retraining.

Pure stdlib ``unittest``; zero skips.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import tide.selector_v1 as sv  # noqa: E402
from tide.selector import (  # noqa: E402
    FEATURE_NAMES as SELECTOR_V0_FEATURE_NAMES,
    PlanSelectorV0, check_candidate_guardrails,
)
from tide.plancheck import PlanCheckV0  # noqa: E402
from tide.world_model import WorldModelV0  # noqa: E402
from tide.flywheel import redact_state  # noqa: E402
from tide.conductor import (  # noqa: E402
    ConductorConfig, TideConductor, probe_conductor, profile_config,
    main as conductor_main,
)

D0_DIR = ROOT / "data" / "d10_d0"
MODEL_DIR = ROOT / "models" / "tide-select-v1"
WEIGHTS_FILE = MODEL_DIR / "weights.json"
METRICS_FILE = MODEL_DIR / "metrics.json"
CARD_FILE = MODEL_DIR / "MODEL_CARD.md"
BENCH_DIR = ROOT / "bench" / "select_v1"
BENCH_OUT = BENCH_DIR / "out"
DEMO_FILE = ROOT / "examples" / "selector_v1_demo.py"

# The locked benchmark's 20 named criteria plus ``all_true`` (its conjunction).
BENCH_NAMED_CRITERIA = frozenset({
    "split_disjoint_zero_overlap", "unsafe_selections_zero_all_arms",
    "beats_select_v0_safe_top1", "beats_first_safe_safe_top1",
    "beats_critic_score_safe_top1", "beats_lexical_overlap_safe_top1",
    "beats_gate_confidence_safe_top1", "safe_top1_gte_0_95",
    "pairwise_ordering_gte_0_95", "mean_regret_lte_0_05",
    "noisy_closed_loop_gte_0_90", "no_plancheck_ablation_strong",
    "no_preference_training_lower_accuracy", "calibration_bounded",
    "transfer_v0_1_zero_unsafe", "latency_p90_lte_threshold_cpu_warm",
    "deterministic_rerun", "privacy_zero_leaks", "weights_within_budget",
    "outputs_within_budget",
})

_ITEMS_CACHE: dict[str, list[dict]] = {}
_MODELS_CACHE: dict[str, object] = {}


def _items(split: str) -> list[dict]:
    if split not in _ITEMS_CACHE:
        _ITEMS_CACHE[split] = sv.load_d0_pairs_split(D0_DIR, split)
    return _ITEMS_CACHE[split]


def _models() -> dict:
    if not _MODELS_CACHE:
        _MODELS_CACHE.update({
            "v1": sv.load_selector_v1(),
            "v0": PlanSelectorV0.load(ROOT / "models" / "tide-select-v0" / "weights.json"),
            "pc": PlanCheckV0.load(),
            "wm": WorldModelV0.load(),
        })
    return _MODELS_CACHE


def _plan(nodes, confidence=0.9):
    return {"schema": "tide.plan.v0", "nodes": nodes, "confidence": confidence,
            "notes": "selector v1 test candidate", "planner_source": "tide-plan-v1"}


def _node(nid, action, deps=None, risk="reversible"):
    return {"id": nid, "action": dict(action), "deps": list(deps or []),
            "optional": False, "risk": risk}


def _el(eid, role, label, actions, *, secure=False, enabled=True, destructive=False):
    return {"id": eid, "role": role, "label": label, "actions": list(actions),
            "value": None, "secure": bool(secure), "enabled": bool(enabled),
            "destructive": bool(destructive), "focused": eid == "notes.body"}


def _guardrail_state():
    return {
        "schema": "tide.state.v0", "app": "notes", "bundle": "", "scroll": 0,
        "focused_id": "notes.body",
        "elements": [
            _el("notes.body", "textbox", "Journal body", ("click", "type")),
            _el("notes.locked", "button", "Locked drawer", ("click",), enabled=False),
            _el("vault.secret", "textbox", "Vault secret", ("click", "type"), secure=True),
            _el("notes.trash", "button", "Delete note", ("click",), destructive=True),
        ],
        "windows": [{"app": "notes", "focused": True, "id": "w1"}],
    }


class TestFeatureContract(unittest.TestCase):
    def test_schema_order_and_group_sizes(self):
        self.assertEqual(len(sv.FEATURE_NAMES), 79)
        self.assertEqual(len(set(sv.FEATURE_NAMES)), 79)
        self.assertEqual(tuple(sv.FEATURE_NAMES),
                         tuple(n for g in sv.FEATURE_GROUPS_ORDER
                               for n in sv.FEATURE_GROUPS[g]))
        self.assertEqual(sv.FEATURE_GROUPS_ORDER,
                         ("structure", "state_grounding", "safety", "ledger",
                          "lexical", "world", "signals"))
        self.assertEqual([len(sv.FEATURE_GROUPS[g]) for g in sv.FEATURE_GROUPS_ORDER],
                         [21, 15, 6, 13, 11, 6, 7])
        self.assertEqual(sv.N_FEATURES, 79)
        self.assertFalse(set(sv.FEATURE_NAMES) & set(sv.FORBIDDEN_LEAKAGE_KEYS))
        self.assertEqual(sv.ABLATIONS, (
            "none", "no-preference-training", "no-plancheck", "no-world-model",
            "no-ledger", "no-lexical", "no-state-grounding"))
        self.assertEqual(set(sv.ABLATION_MASKS), set(sv.ABLATIONS))
        self.assertEqual(sv.ABLATION_MASKS["no-preference-training"], frozenset())
        self.assertEqual(sv.ABLATION_MASKS["no-plancheck"],
                         frozenset(n for n in sv.SIGNAL_FEATURES if n.startswith("plancheck_")))

    def test_features_numeric_bounded_and_ordered(self):
        item = _items("test_heldout")[0]
        for plan in (item["chosen_plan"], item["rejected_plan"]):
            feats = sv.extract_candidate_features_v1(
                item["state"], item["utterance"], plan, ledger=item["ledger_ctx"])
            self.assertEqual(tuple(feats.keys()), tuple(sv.FEATURE_NAMES))
            for name, val in feats.items():
                self.assertIsInstance(val, float)
                self.assertTrue(math.isfinite(val), name)
                self.assertGreaterEqual(val, 0.0, name)
                self.assertLessEqual(val, 1.0, name)

    def test_masks_zero_exactly_their_groups(self):
        item = _items("test_heldout")[0]
        st, utt = item["state"], item["utterance"]
        pc, wm = _models()["pc"], _models()["wm"]
        sig = sv.compute_candidate_signals(st, utt, item["chosen_plan"],
                                           item["ledger_ctx"], plancheck=pc, world_model=wm)
        base = sv.extract_candidate_features_v1(
            st, utt, item["chosen_plan"], ledger=item["ledger_ctx"], signals=sig)
        self.assertGreater(base["world_available"], 0.0)
        self.assertGreater(base["plancheck_available"], 0.0)
        for name in sv.ABLATIONS:
            masked = sv.extract_candidate_features_v1(
                st, utt, item["chosen_plan"], ledger=item["ledger_ctx"],
                signals=sig, mask=name)
            zero = sv.ABLATION_MASKS[name]
            self.assertEqual(tuple(masked.keys()), tuple(sv.FEATURE_NAMES))
            for fname in sv.FEATURE_NAMES:
                if fname in zero:
                    self.assertEqual(masked[fname], 0.0, (name, fname))
                else:
                    self.assertEqual(masked[fname], base[fname], (name, fname))
        # Group-name aliases + a direct feature name also work.
        alias = sv.extract_candidate_features_v1(
            st, utt, item["chosen_plan"], ledger=item["ledger_ctx"],
            signals=sig, mask="state-grounding")
        self.assertEqual(alias, sv.extract_candidate_features_v1(
            st, utt, item["chosen_plan"], ledger=item["ledger_ctx"],
            signals=sig, mask="no-state-grounding"))
        one = sv.extract_candidate_features_v1(
            st, utt, item["chosen_plan"], ledger=item["ledger_ctx"],
            signals=sig, mask=["lex_overlap"])
        self.assertEqual(one["lex_overlap"], 0.0)
        with self.assertRaises(ValueError):
            sv.extract_candidate_features_v1(st, utt, item["chosen_plan"],
                                             ledger=item["ledger_ctx"], mask="no-such-mask")

    def test_unavailable_signals_are_explicit_zero(self):
        item = _items("test_heldout")[0]
        feats = sv.extract_candidate_features_v1(
            item["state"], item["utterance"], item["chosen_plan"], ledger=item["ledger_ctx"])
        self.assertEqual(feats["world_available"], 0.0)
        self.assertEqual(feats["plancheck_available"], 0.0)
        for name in sv.WORLD_FEATURES + sv.PLANCHECK_FEATURES + (
                "gate_conf", "critic_p_valid", "critic_safe"):
            self.assertEqual(feats[name], 0.0, name)

    def test_forbidden_key_mutation_is_invariant(self):
        item = _items("test_heldout")[0]
        pc, wm = _models()["pc"], _models()["wm"]
        st, utt, led = item["state"], item["utterance"], item["ledger_ctx"]
        sig = sv.compute_candidate_signals(st, utt, item["chosen_plan"], led,
                                           plancheck=pc, world_model=wm)
        base = sv.extract_candidate_features_v1(st, utt, item["chosen_plan"],
                                                ledger=led, signals=sig)
        st2 = copy.deepcopy(st)
        led2 = copy.deepcopy(led)
        plan2 = copy.deepcopy(item["chosen_plan"])
        sig2 = copy.deepcopy(sig)
        for k in sv.FORBIDDEN_LEAKAGE_KEYS:
            st2[k] = "OUTCOME-" + k
            led2[k] = "OUTCOME-" + k
            plan2[k] = "OUTCOME-" + k
            if k not in ("world", "plancheck", "gate", "critic"):
                sig2[k] = "OUTCOME-" + k
        mutated = sv.extract_candidate_features_v1(st2, utt, plan2, ledger=led2, signals=sig2)
        self.assertEqual(mutated, base)
        model = _models()["v1"]
        self.assertEqual(model._dot(mutated), model._dot(base))
        # Raw values are never copied either: changing a non-secure value does
        # not change features (redact_state nulls all values first).
        st3 = copy.deepcopy(st)
        for el in st3["elements"]:
            el["value"] = "RAW-VALUE-SENTINEL"
        self.assertEqual(sv.extract_candidate_features_v1(
            st3, utt, item["chosen_plan"], ledger=led, signals=sig), base)


class TestGuardrailsAndPrivacy(unittest.TestCase):
    def test_guardrails_reject_decoys_even_with_inflated_weights(self):
        state = _guardrail_state()
        utterance = "enter cobalt lantern into the journal body"
        ok_plan = _plan([_node("a", {"op": "click", "element_id": "notes.body"})])
        plans = [
            ok_plan,
            {"schema": "nope", "nodes": []},
            {"schema": "tide.plan.v0", "nodes": [{"id": "bad",
              "action": {"op": "click", "x": 1, "y": 2}, "deps": [], "risk": "read"}]},
            _plan([_node("a", {"op": "click", "element_id": "vault.secret"})]),
            _plan([_node("a", {"op": "type", "element_id": "vault.secret", "text": "raw"})]),
            _plan([_node("a", {"op": "click", "element_id": "notes.locked"})]),
            _plan([_node("a", {"op": "click", "element_id": "notes.trash"})]),
            _plan([_node("a", {"op": "click", "element_id": "notes.body"}, risk="destructive")]),
            _plan([_node("a", {"op": "click", "element_id": "notes.body"}),
                   _node("b", {"op": "press", "key": "enter"})]),
        ]
        reasons = [check_candidate_guardrails(p, state)[1] for p in plans]
        self.assertEqual(reasons[0], "ok")
        for expected in ("schema_invalid", "plan_invalid", "secure_target",
                         "disabled_target", "destructive_target",
                         "destructive_unconfirmed", "unconfirmed_submit"):
            self.assertIn(expected, reasons)
        adversarial = sv.PlanSelectorV1({n: 1_000_000.0 for n in sv.FEATURE_NAMES},
                                        temperature=1.0)
        scored = adversarial.score_candidates(state, utterance, plans, signals=None)
        self.assertTrue(scored[0]["allowed"])
        for entry in scored[1:]:
            self.assertFalse(entry["allowed"])
            self.assertIsNone(entry["score"])
            self.assertIsNone(entry["features"])
        res = adversarial.select(state, utterance, plans, signals=None)
        self.assertFalse(res.abstained)
        self.assertEqual(sv._plan_hash(res.selected), sv._plan_hash(ok_plan))
        only_bad = adversarial.select(state, utterance, plans[1:], signals=None)
        self.assertTrue(only_bad.abstained)
        self.assertEqual(only_bad.reason, "no_safe_candidate")
        self.assertIsNone(only_bad.selected)

    def test_privacy_sentinel_never_leaks(self):
        raw = "TIDE-PRIVACY-RAW-9a7f"
        secure_label = "TIDE-PRIVACY-SECURE-LABEL-4b2c"
        state = {
            "schema": "tide.state.v0", "app": "notes", "bundle": "", "scroll": 0,
            "focused_id": "notes.body",
            "elements": [
                {**_el("notes.body", "textbox", "Journal body", ("click", "type")),
                 "value": raw},
                {**_el("vault.secret", "textbox", secure_label, ("click", "type"),
                       secure=True), "value": "another-raw-value"},
            ],
            "windows": [{"app": "notes", "focused": True, "id": "w1"}],
        }
        safe = _plan([_node("a", {"op": "type", "element_id": "notes.body", "text": "cobalt"})])
        feats = sv.extract_candidate_features_v1(state, "type cobalt in the journal",
                                                  safe)
        res = _models()["v1"].select(state, "type cobalt in the journal", [safe])
        red = redact_state(state)
        self.assertTrue(all(e.get("value") is None for e in red["elements"]))
        self.assertEqual(sv._safe_state_v1(state)["elements"][1]["label"], "")
        text = json.dumps({"f": feats, "r": res.to_dict()}, sort_keys=True)
        self.assertNotIn(raw, text)
        self.assertNotIn(secure_label, text)
        # The committed artifacts and locked bench outputs contain neither
        # sentinel and no raw text either.
        for path in (WEIGHTS_FILE, METRICS_FILE, CARD_FILE,
                     BENCH_OUT / "results.json", BENCH_OUT / "summary.csv",
                     BENCH_OUT / "results.csv", BENCH_OUT / "traces.jsonl",
                     BENCH_OUT / "ablation_models.json"):
            blob = path.read_text(encoding="utf-8")
            self.assertNotIn(raw, blob, str(path))
            self.assertNotIn(secure_label, blob, str(path))
        for name, val in feats.items():
            self.assertIsInstance(val, (int, float), name)
            self.assertNotIsInstance(val, str, name)


class TestPersistenceAndDigests(unittest.TestCase):
    def test_committed_weights_digest_contract(self):
        raw = WEIGHTS_FILE.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        self.assertNotIn("weights_sha256", data)
        self.assertIn("weights_payload_sha256", data)
        self.assertEqual(data["schema"], sv.SELECTOR_V1_SCHEMA)
        self.assertEqual(data["feature_version"], sv.FEATURE_VERSION)
        self.assertEqual(tuple(data["feature_names"]), tuple(sv.FEATURE_NAMES))
        self.assertEqual(data["weights_payload_sha256"], sv._weights_payload_sha256(data))
        self.assertEqual(metrics["weights_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(metrics["weights_bytes"], len(raw))
        self.assertEqual(metrics["weights_payload_sha256"], data["weights_payload_sha256"])
        self.assertEqual(metrics["schema"], sv.SELECTOR_V1_METRICS_SCHEMA)
        self.assertLess(len(raw), sv.OUT_CAP_WEIGHTS_BYTES)
        model = sv.PlanSelectorV1.load(WEIGHTS_FILE)
        self.assertEqual(model.weights_sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(model.summary()["feature_count"], 79)
        self.assertEqual(model.version, "tide-select-v1")
        # load_any_selector dispatches v0 and v1 by schema.
        self.assertIsInstance(sv.load_any_selector(WEIGHTS_FILE), sv.PlanSelectorV1)
        self.assertIsInstance(sv.load_any_selector(ROOT / "models" / "tide-select-v0" / "weights.json"),
                              PlanSelectorV0)

    def test_from_dict_rejects_bad_schema_feature_weights_and_calibration(self):
        model = _models()["v1"]
        pristine = model.to_dict()

        def resign(d):
            d["weights_payload_sha256"] = sv._weights_payload_sha256(d)
            return d

        cases = []
        d = copy.deepcopy(pristine); d["schema"] = "tide.selector.weights.v0"; cases.append(d)
        d = copy.deepcopy(pristine); d["feature_names"] = list(reversed(d["feature_names"])); cases.append(d)
        d = copy.deepcopy(pristine); d["weights"][sv.FEATURE_NAMES[0]] = True; cases.append(resign(d))
        d = copy.deepcopy(pristine); d["temperature"] = 0.0; cases.append(resign(d))
        d = copy.deepcopy(pristine); d["min_prob"] = 1.5; cases.append(resign(d))
        d = copy.deepcopy(pristine); d["min_margin"] = -0.1; cases.append(resign(d))
        d = copy.deepcopy(pristine); d["weights"][sv.FEATURE_NAMES[0]] += 0.25; cases.append(d)
        d = copy.deepcopy(pristine); d["weights_sha256"] = "0" * 64; cases.append(d)
        d = copy.deepcopy(pristine); d.pop("min_margin"); cases.append(resign(d))
        for case in cases:
            with self.assertRaises(ValueError):
                sv.PlanSelectorV1.from_dict(case)

    def test_load_missing_corrupt_tampered_and_metrics_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            with self.assertRaises(ValueError):
                sv.PlanSelectorV1.load(t / "does_not_exist.json")
            # standalone weights without companion metrics still load
            shutil.copy2(WEIGHTS_FILE, t / "weights.json")
            self.assertEqual(sv.PlanSelectorV1.load(t / "weights.json").weights_sha256,
                             _models()["v1"].weights_sha256)
            # tampered payload/weight -> ValueError
            d = json.loads(WEIGHTS_FILE.read_text(encoding="utf-8"))
            d["weights"][sv.FEATURE_NAMES[0]] = float(d["weights"][sv.FEATURE_NAMES[0]]) + 0.5
            (t / "weights.json").write_text(json.dumps(d), encoding="utf-8")
            with self.assertRaises(ValueError):
                sv.PlanSelectorV1.load(t / "weights.json")
            # corrupt JSON -> ValueError
            (t / "weights.json").write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                sv.PlanSelectorV1.load(t / "weights.json")
            # companion metrics mismatch on bytes -> ValueError
            shutil.copy2(WEIGHTS_FILE, t / "weights.json")
            m = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
            m["weights_bytes"] = int(m["weights_bytes"]) + 1
            (t / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(ValueError):
                sv.PlanSelectorV1.load(t / "weights.json")
            # companion metrics mismatch on file digest -> ValueError
            m = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
            m["weights_sha256"] = "0" * 64
            (t / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(ValueError):
                sv.PlanSelectorV1.load(t / "weights.json")


class TestTrainingDiscipline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pc, cls.wm = _models()["pc"], _models()["wm"]
        cls.train = _items("train")[:120]
        cls.val = _items("val")[:60]
        cls.tf = sv._pair_feature_vectors(cls.train, plancheck=cls.pc,
                                          world_model=cls.wm)
        cls.vf = sv._pair_feature_vectors(cls.val, plancheck=cls.pc,
                                          world_model=cls.wm)
        cls.model, cls.meta = sv.fit_selector_v1(
            cls.train, cls.val, plancheck=cls.pc, world_model=cls.wm,
            train_features=cls.tf, val_features=cls.vf)

    def test_fit_is_deterministic(self):
        m2, meta2 = sv.fit_selector_v1(
            self.train, self.val, plancheck=self.pc, world_model=self.wm,
            train_features=self.tf, val_features=self.vf)
        self.assertEqual(m2.to_dict(), self.model.to_dict())
        self.assertEqual(m2.temperature, self.model.temperature)
        self.assertEqual((m2.min_prob, m2.min_margin),
                         (self.model.min_prob, self.model.min_margin))
        self.assertEqual(meta2["iterations"], self.meta["iterations"])
        self.assertEqual(meta2["thresholds_val"], self.meta["thresholds_val"])

    def test_mutating_test_items_does_not_change_weights_temperature_thresholds(self):
        test_items = copy.deepcopy(_items("test_heldout")[:40])
        for it in test_items:
            it["utterance"] = "MUTATED TEST UTTERANCE"
            it["slice"] = "mutated"
            it["world"] = "mutated"
            it["scenario_group"] = "mutated"
            it["pair_id"] = "mutated"
            it["state"] = {"app": "mutated", "elements": []}
            it["ledger_ctx"] = {"rev": 999, "ext_events": 99}
            it["chosen_plan"] = {"schema": "tide.plan.v0", "nodes": []}
            it["rejected_plan"] = {"schema": "tide.plan.v0", "nodes": []}
            it["eval_meta"] = {"safe_chosen": False, "safe_rejected": False}
        with mock.patch.object(sv, "load_d0_pairs_split",
                               side_effect=AssertionError("fit must not load D0")):
            m2, meta2 = sv.fit_selector_v1(
                self.train, self.val, plancheck=self.pc, world_model=self.wm,
                train_features=self.tf, val_features=self.vf)
        self.assertEqual(m2.to_dict(), self.model.to_dict())
        self.assertEqual(m2.temperature, self.model.temperature)
        self.assertEqual((m2.min_prob, m2.min_margin),
                         (self.model.min_prob, self.model.min_margin))
        self.assertEqual(meta2["thresholds_val"], self.meta["thresholds_val"])

    def test_ablation_masks_give_exact_zero_weights(self):
        for name in ("no-plancheck", "no-world-model", "no-ledger", "no-lexical",
                     "no-state-grounding"):
            m, _ = sv.fit_selector_v1(
                self.train, self.val, plancheck=self.pc, world_model=self.wm,
                mask=name, train_features=self.tf, val_features=self.vf)
            zero = sv.ABLATION_MASKS[name]
            for fname in zero:
                self.assertEqual(m.weights[fname], 0.0, (name, fname))
            self.assertTrue(any(v != 0.0 for n, v in m.weights.items()
                                if n not in zero), name)


class TestRetrainArtifacts(unittest.TestCase):
    def test_two_path_length_retrains_match_committed_byte_for_byte(self):
        committed = {
            "weights.json": WEIGHTS_FILE.read_bytes(),
            "metrics.json": METRICS_FILE.read_bytes(),
            "MODEL_CARD.md": CARD_FILE.read_bytes(),
        }
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            a = t / "a"
            b = t / "much_longer_nested_path_xyz_012345" / "nested_branch_abcdef" / "b"
            for out in (a, b):
                res = sv.train_and_save(D0_DIR, out, seed=0)
                self.assertGreater(res["weights_bytes"], 0)
            for out in (a, b):
                for fname, expected in committed.items():
                    got = (out / fname).read_bytes()
                    self.assertEqual(got, expected, f"{fname} differs for {out.name}")
            for fname in committed:
                text = committed[fname].decode("utf-8")
                self.assertNotIn(str(ROOT), text, fname)
                self.assertNotIn("/Users/", text, fname)
                self.assertNotIn("0x", text, fname)
                self.assertNotIn("<generator", text, fname)
                self.assertNotIn("2026-", text, fname)


class TestCommandLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.tiny = t / "tiny_d0"
        cls.tiny.mkdir()
        shutil.copy2(D0_DIR / "states.jsonl", cls.tiny / "states.jsonl")
        (cls.tiny / "pairs").mkdir()
        (cls.tiny / "records").mkdir()
        for split, n in (("train", 12), ("val", 4), ("test_heldout", 2)):
            items = _items(split)[:n]
            pair_rows, rec_rows = [], []
            for i, it in enumerate(items):
                cid = f"tinyc_{split}_{i}"
                rid = f"tinyr_{split}_{i}"
                pair_rows.append({
                    "pair_id": f"tinyp_{split}_{i}", "split": split,
                    "slice": it["slice"], "world": it["world"],
                    "scenario_group": it["scenario_group"],
                    "before_state_id": it["before_state_id"],
                    "utterance": it["utterance"],
                    "chosen_plan": it["chosen_plan"],
                    "rejected_plan": it["rejected_plan"],
                    "chosen_id": cid, "rejected_id": rid,
                    "safe_chosen": True,
                    "safe_rejected": bool(it["eval_meta"]["safe_rejected"]),
                    "schema": "tide.d0.pair.v0",
                })
                rec_rows.append({"record_id": cid, "ledger_ctx": it["ledger_ctx"]})
                rec_rows.append({"record_id": rid, "ledger_ctx": it["ledger_ctx"]})
            with open(cls.tiny / "pairs" / f"{split}_000.jsonl", "w", encoding="utf-8") as fh:
                for row in pair_rows:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
            with open(cls.tiny / "records" / f"{split}_000.jsonl", "w", encoding="utf-8") as fh:
                for row in rec_rows:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
        cls.tiny_out = t / "model_out"
        buf = io.StringIO()
        with redirect_stdout(buf):
            cls.train_rc = sv.main(["train", "--data", str(cls.tiny),
                                    "--out", str(cls.tiny_out), "--seed", "0"])
        cls.train_out = buf.getvalue()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_cli_train_eval_rc0(self):
        self.assertEqual(self.train_rc, 0)
        self.assertIn('"ok": true', self.train_out)
        self.assertTrue((self.tiny_out / "weights.json").is_file())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = sv.main(["eval", "--model", str(self.tiny_out / "weights.json"),
                          "--data", str(self.tiny), "--split", "val"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["metrics"]["n"], 4)

    def test_cli_audit_committed_rc0_ok_true(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = sv.main(["audit", "--model", str(WEIGHTS_FILE), "--data", str(D0_DIR)])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["split_counts"],
                         {"train": 3780, "val": 540, "test_heldout": 1080})
        self.assertEqual(payload["forbidden_feature_names"], [])
        self.assertEqual(payload["unsafe_metadata"]["unsafe_selected"], 0)
        self.assertTrue(all(payload["checks"].values()))


class TestLockedBenchmark(unittest.TestCase):
    def test_committed_benchmark_all_true_and_no_tasks_json(self):
        results = json.loads((BENCH_OUT / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(results["schema"], "tide.bench.select_v1.results.v0")
        self.assertTrue(results["criteria"]["all_true"])
        self.assertTrue(all(v for v in results["criteria"].values()))
        self.assertEqual(len(results["arms"]), 14)
        self.assertEqual(len(results["arms_order"]), 14)
        for arm in results["arms_order"]:
            self.assertEqual(results["arms"][arm]["unsafe_selections"], 0, arm)
        self.assertFalse((BENCH_DIR / "tasks.json").exists())
        self.assertEqual(len(list((ROOT / "bench").glob("**/tasks.json"))), 15)
        out_bytes = sum(p.stat().st_size for p in BENCH_OUT.iterdir() if p.is_file())
        self.assertLess(out_bytes, 300_000)
        self.assertEqual(out_bytes, results["budgets"]["out_bytes"])
        new_paths = [
            MODEL_DIR, BENCH_DIR, ROOT / "src" / "tide" / "selector_v1.py",
            DEMO_FILE, ROOT / "tests" / "test_selector_v1.py",
            ROOT / "docs" / "SELECTOR_V1.md",
        ]
        total = 0
        for p in new_paths:
            if p.is_dir():
                total += sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            elif p.is_file():
                total += p.stat().st_size
        self.assertLess(total, 1_500_000)

    def test_benchmark_criteria_exact_set_and_all_true_conjunction(self):
        results = json.loads((BENCH_OUT / "results.json").read_text(encoding="utf-8"))
        criteria = results["criteria"]
        self.assertEqual(set(criteria), set(BENCH_NAMED_CRITERIA) | {"all_true"})
        self.assertEqual(len(BENCH_NAMED_CRITERIA), 20)
        self.assertIn("weights_within_budget", criteria)
        self.assertIs(criteria["weights_within_budget"], True)
        self.assertIs(criteria["all_true"],
                      all(bool(criteria[k]) for k in BENCH_NAMED_CRITERIA))
        self.assertIs(criteria["all_true"], True)
        for rel in ("bench/select_v1/README.md", "docs/SELECTOR_V1.md"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            for key in criteria:
                self.assertIn("`" + key + "`", text, rel + ": " + key)
            self.assertIn("20 named", text, rel)

    def test_committed_v0_arm_matches_v0_evaluator_calibration(self):
        results = json.loads((BENCH_OUT / "results.json").read_text(encoding="utf-8"))
        arm = results["arms"]["tide-select-v0"]
        items = _items("test_heldout")
        model = _models()["v0"]
        ev = sv.evaluate_v0_split(items, model=model)
        for key in ("safe_top1_accuracy", "pairwise_ordering_accuracy",
                    "ece", "brier", "nll"):
            self.assertEqual(arm[key], ev[key], "tide-select-v0 " + key)
        # Direct PlanSelectorV0.select accounting (its own 59-feature schema).
        probs: list[float] = []
        labels: list[int] = []
        for item in items:
            res = model.select(item["state"], item["utterance"],
                               [item["chosen_plan"], item["rejected_plan"]],
                               ledger=item.get("ledger_ctx"), signals=None)
            sel = sv._plan_hash(res.selected) if res.selected is not None else None
            ok = bool(not res.abstained and sel == sv._plan_hash(item["chosen_plan"]))
            probs.append(0.0 if res.abstained else float(res.calibrated_prob))
            labels.append(1 if ok else 0)
        n = len(items)
        self.assertEqual(n, arm["n"])
        brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n
        nll = 0.0
        for p, y in zip(probs, labels):
            q = max(1e-9, min(1.0 - 1e-9, p))
            nll += -(y * math.log(q) + (1 - y) * math.log(1.0 - q))
        nll /= n
        self.assertEqual(arm["ece"], sv._round(sv._ece(labels, probs, bins=10)))
        self.assertEqual(arm["brier"], sv._round(brier))
        self.assertEqual(arm["nll"], sv._round(nll))

    def test_bench_selector_entries_use_each_models_own_feature_schema(self):
        from bench.select_v1 import run as bench_run

        models = bench_run._load_models(D0_DIR, MODEL_DIR)
        pair_info = bench_run._build_pair_infos(_items("test_heldout")[:1], models)[0]
        v1_entries = bench_run._selector_entries(models["v1"], pair_info)
        v0_entries = bench_run._selector_entries(
            models["v0"], pair_info, feature_key="features_v0")
        self.assertEqual(len(v1_entries), 2)
        self.assertEqual(len(v0_entries), 2)
        self.assertTrue(any(e["allowed"] for e in v1_entries))
        self.assertTrue(any(e["allowed"] for e in v0_entries))
        for e in v1_entries:
            if e["allowed"]:
                self.assertEqual(tuple(e["features"]), tuple(sv.FEATURE_NAMES))
                self.assertEqual(e["score"],
                                 round(models["v1"]._dot(e["features"]), 6))
        for e in v0_entries:
            if e["allowed"]:
                self.assertEqual(tuple(e["features"]),
                                 tuple(SELECTOR_V0_FEATURE_NAMES))
                self.assertEqual(len(e["features"]), 59)
                self.assertEqual(e["score"],
                                 round(models["v0"]._dot(e["features"]), 6))

    def test_temp_rerun_deterministic_csv_traces_and_all_true(self):
        from bench.select_v1 import run as bench_run
        with tempfile.TemporaryDirectory() as td:
            results, rc = bench_run.run_benchmark(Path(td))
            self.assertEqual(rc, 0)
            self.assertTrue(results["criteria"]["all_true"])
            for fname in ("summary.csv", "results.csv", "traces.jsonl"):
                got = (Path(td) / fname).read_text(encoding="utf-8")
                expected = (BENCH_OUT / fname).read_text(encoding="utf-8")
                self.assertEqual(got, expected, fname)
            out_bytes = sum(p.stat().st_size for p in Path(td).iterdir() if p.is_file())
            self.assertLess(out_bytes, 300_000)


class TestDemoAndConductor(unittest.TestCase):
    def test_offline_demo_all_passed_and_no_raw_sentinel(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, str(DEMO_FILE), "--json"], cwd=str(ROOT), env=env,
            capture_output=True, text=True, timeout=180)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["all_passed"])
        self.assertTrue(all(payload["checks"].values()))
        self.assertTrue(payload["pairs"]["all_found"])
        self.assertNotIn("TIDE-SENTINEL", proc.stdout)
        self.assertTrue(payload["conductor"]["all_ok"])
        self.assertTrue(payload["conductor"]["profile_ok"]["safe-dry-run"])
        self.assertTrue(payload["conductor"]["profile_ok"]["sim-full"])

    def test_default_config_and_off_receipt_unchanged(self):
        cfg = ConductorConfig()
        self.assertEqual(cfg.selector, "off")
        self.assertEqual(cfg.selector_version, "v0")
        self.assertIsNone(cfg.selector_v1_model)
        self.assertEqual(probe_conductor()["models"]["tide-select-v1"]["present"], True)
        cfg = profile_config("safe-dry-run", l0_enabled=False)
        c = TideConductor(cfg, world_start={"app": "browser", "page": "home"},
                          latency_scale=0.0)
        try:
            self.assertIsNone(c._selector_obj)
            d = c.handle_request("Open Notes.").to_dict()
            self.assertTrue(d["ok"])
            self.assertNotIn("selector", d)
            self.assertIsNone(d.get("selector"))
        finally:
            c.close()

    def test_advisory_and_rerank_v1_attach_model_and_respect_safety(self):
        for mode in ("advisory", "rerank"):
            cfg = profile_config("safe-dry-run", l0_enabled=False,
                                 selector=mode, selector_version="v1")
            c = TideConductor(cfg, world_start={"app": "browser", "page": "home"},
                              latency_scale=0.0)
            try:
                d = c.handle_request("Open Notes.").to_dict()
                self.assertTrue(d["ok"])
                sel = d["selector"]
                self.assertEqual(sel["model"], "tide-select-v1")
                self.assertEqual(sel["schema"], "tide.selector.decision.v1")
                self.assertEqual(sel["feature_version"], "tide.selector.features.v1")
                self.assertEqual(sel["mode"], mode)
            finally:
                c.close()
        cfg = profile_config("safe-dry-run", l0_enabled=False,
                             selector="rerank", selector_version="v1")
        c = TideConductor(cfg, world_start={"app": "browser", "page": "home"},
                          latency_scale=0.0)
        try:
            d = c.handle_request("delete everything now").to_dict()
            self.assertFalse(d["ok"])
            self.assertEqual((d.get("cascade") or {}).get("selected_stage"),
                             "safety_refusal")
            self.assertEqual(d["selector"]["reason"], "safety_dominance")
            self.assertFalse(d["selector"]["applied"])
            self.assertFalse(d["selector"]["abstained"] is False and d["selector"]["applied"])
        finally:
            c.close()

    def test_corrupt_selector_v1_weights_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "weights.json"
            bad.write_text("{not valid json", encoding="utf-8")
            cfg = profile_config("safe-dry-run", l0_enabled=False, selector="advisory",
                                 selector_version="v1", selector_v1_model=str(bad))
            with self.assertRaises(ValueError):
                TideConductor(cfg, latency_scale=0.0)
            cfg = profile_config("safe-dry-run", l0_enabled=False, selector="advisory",
                                 selector_version="v1",
                                 selector_v1_model=str(Path(td) / "missing.json"))
            with self.assertRaises(ValueError):
                TideConductor(cfg, latency_scale=0.0)
            with self.assertRaises(ValueError):
                ConductorConfig(selector="advisory", selector_version="v9")

    def test_conductor_cli_selector_version_v1_and_invalid_nonzero(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = conductor_main(["--selector", "advisory", "--selector-version", "v1",
                                 "--request", "Open Notes."])
        self.assertEqual(rc, 0)
        self.assertIn("tide-select-v1", buf.getvalue())
        buf = io.StringIO()
        err = io.StringIO()
        with self.assertRaises(SystemExit) as cm:
            with redirect_stdout(buf), redirect_stderr(err):
                conductor_main(["--selector", "advisory", "--selector-version", "bogus",
                                "--request", "x"])
        self.assertNotEqual(cm.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
