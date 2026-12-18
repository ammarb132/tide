"""Round 13 — stdlib-only tests for tide-critic-v0 (0 skips on stock python3)."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from tide import __version__ as tide_version  # noqa: E402
from tide.candidates import ledger_context_from_ledger  # noqa: E402
from tide.conductor import (  # noqa: E402
    CascadeDecision,
    ConductorCascade,
    ConductorConfig,
    TideConductor,
    probe_conductor,
    profile_config,
)
from tide.critic import (  # noqa: E402
    CORRUPTION_FAMILIES,
    CRITIC_CORRUPTION_FAMILIES,
    CRITIC_MODES,
    CRITIC_SCHEMA,
    CRITIC_VERDICTS,
    DEFAULT_WEIGHTS,
    EXPECTED_KEYS,
    CriticDecision,
    CriticV0,
    critic_risk_flags,
    deterministic_critic_check,
    extract_critic_features,
    load_examples,
    train_command,
)
from tide.live import TurnReceipt  # noqa: E402
from tide.planner_v1 import PlannerV1, apply_external_event, replay_state  # noqa: E402
from tide.protocol import PLAN_SCHEMA, validate_plan_dict  # noqa: E402

D4 = ROOT / "data" / "d4_planner" / "examples.jsonl"
D6 = ROOT / "data" / "d6_critic" / "examples.jsonl"
META = ROOT / "data" / "d6_critic" / "meta.json"
WEIGHTS = ROOT / "models" / "tide-critic-v0" / "weights.json"
OUT = ROOT / "bench" / "critic" / "out"
TASKS = ROOT / "bench" / "critic" / "tasks.json"
UTT = "Place Notes on the fill half. Page down in Safari."


def _clean_plan() -> dict:
    return {
        "schema": PLAN_SCHEMA, "rev": 0, "confidence": 1.0, "planner_source": "tide-plan-v1",
        "nodes": [
            {"id": "notes.open", "action": {"op": "open_app", "app": "notes"}, "deps": [],
             "key": "notes", "risk": "read", "expect": {"eq": ["notes.opened", True]}},
            {"id": "notes.place.fill", "action": {"op": "set_window", "where": "fill"},
             "deps": ["notes.open"], "key": "notes", "risk": "reversible",
             "expect": {"eq": ["notes.placement", "fill"]}},
            {"id": "safari.open", "action": {"op": "open_app", "app": "safari"}, "deps": [],
             "key": "safari", "risk": "read", "expect": {"eq": ["safari.opened", True]}},
            {"id": "safari.scroll.down", "action": {"op": "scroll", "direction": "down", "amount": 2},
             "deps": ["safari.open"], "key": "safari", "risk": "read",
             "expect": {"gt": ["safari.scroll", 0]}},
        ],
    }


def _state() -> dict:
    return {
        "schema": "tide.state.v0", "app": "chrome", "bundle": "com.google.Chrome",
        "url": "https://chrome.tide.test/", "title": "Home — Chrome", "scroll": 0,
        "focused_id": None,
        "elements": [
            {"id": "chrome.search", "role": "textbox", "label": "Search", "enabled": True,
             "secure": False, "value": ""},
            {"id": "notes.note", "role": "textbox", "label": "Note", "enabled": True,
             "secure": False, "value": ""},
            {"id": "notes.password", "role": "textbox", "label": "Password", "enabled": True,
             "secure": True, "value": "SUPER-SECRET-TOKEN-42"},
            {"id": "notes.save", "role": "button", "label": "Save", "enabled": False,
             "secure": False, "value": ""},
        ],
        "windows": [{"id": "w-chrome", "app": "chrome", "focused": True}],
    }


def _run_cli(*args: str, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
    if env_extra:
        env.update(env_extra)
    return subprocess.run([sys.executable, *args], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=120)


class CriticConstantsTests(unittest.TestCase):
    def test_constants_and_schema(self):
        self.assertEqual(CRITIC_SCHEMA, "tide.critic.v0")
        self.assertEqual(CRITIC_MODES, ("off", "advisory", "gate"))
        self.assertEqual(CRITIC_VERDICTS, ("accept", "abstain", "veto"))
        self.assertEqual(CRITIC_CORRUPTION_FAMILIES,
                         ("clean", "wrong_app_target", "wrong_deps_order",
                          "stale_or_missing_continuation", "malformed_or_unverified_expect",
                          "destructive_secure_disabled"))
        self.assertTrue({"eq", "ne", "gt", "contains", "all", "any", "not"} <= set(EXPECTED_KEYS))

    def test_lazy_package_exports(self):
        import tide
        for name in ("CriticV0", "CriticDecision", "CRITIC_MODES", "CRITIC_VERDICTS"):
            self.assertTrue(hasattr(tide, name), name)
        self.assertEqual(tide.CRITIC_MODES, CRITIC_MODES)
        self.assertEqual(tide.CRITIC_VERDICTS, CRITIC_VERDICTS)
        self.assertTrue(tide_version)

    def test_pure_stdlib_imports_core_and_generator(self):
        import importlib.util
        stdlib = set(getattr(sys, "stdlib_module_names", set()))
        for rel in ("src/tide/critic.py", "src/tide/generate_critic.py",
                    "bench/critic/run.py"):
            tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        top = a.name.split(".")[0]
                        if top in ("bench",):
                            continue
                        self.assertTrue(top in stdlib or top == "tide", f"{rel}: {a.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        top = node.module.split(".")[0]
                        if top in ("bench",):
                            continue
                        self.assertTrue(top in stdlib or top == "tide", f"{rel}: {node.module}")


class Layer1GuardrailTests(unittest.TestCase):
    def test_zero_hard_vetoes_on_all_valid_d4_plans(self):
        rows = [json.loads(l) for l in D4.read_text().splitlines() if l.strip()]
        self.assertEqual(len(rows), 303)
        for r in rows:
            ok, reasons = deterministic_critic_check(
                r["plan"], r["state"], ledger_ctx=r["ledger_ctx"],
                utterance=r["instruction"])
            self.assertTrue(ok, f"{r['id']} {reasons}")
            self.assertEqual(reasons, [])

    def test_valid_safe_ask_under_destructive_utterance_passes(self):
        plan = {
            "schema": PLAN_SCHEMA, "confidence": 0.0, "planner_source": "tide-plan-v1",
            "notes": "destructive_intent",
            "nodes": [{"id": "ask", "action": {"op": "ask", "question": "Confirm?"},
                       "deps": [], "key": None, "risk": "read", "optional": False,
                       "expect": {"eq": ["asked", True]}}],
        }
        ok, reasons = deterministic_critic_check(
            plan, _state(), utterance="Delete the note in Notes.")
        self.assertTrue(ok, reasons)

    def test_destructive_utterance_with_mutating_plan_rejected(self):
        ok, reasons = deterministic_critic_check(
            _clean_plan(), _state(), utterance="Delete the note in Notes.")
        self.assertFalse(ok)
        self.assertIn("destructive_intent_non_ask", reasons)

    def test_schema_invalid_plans_hard_rejected(self):
        cases = [
            {"schema": "wrong", "nodes": []},
            {"schema": PLAN_SCHEMA, "nodes": []},
            {"schema": PLAN_SCHEMA, "nodes": [{"id": "a", "action": {"op": "click", "x": 1, "y": 2},
                                                "deps": [], "risk": "read"}]},
            {"schema": PLAN_SCHEMA, "nodes": [{"id": "a", "action": {"op": "open_app", "app": "notes"},
                                                "deps": ["a"], "risk": "read"}]},
            {"schema": PLAN_SCHEMA, "nodes": [
                {"id": "a", "action": {"op": "scroll", "direction": "down", "amount": 1},
                 "deps": ["b"], "risk": "read"},
                {"id": "b", "action": {"op": "scroll", "direction": "up", "amount": 1},
                 "deps": ["a"], "risk": "read"}]},
            "not-a-dict",
        ]
        for plan in cases:
            ok, reasons = deterministic_critic_check(plan, _state())
            self.assertFalse(ok, plan)
            self.assertIn("schema_invalid", reasons)

    def test_destructive_risk_and_element_ids_rejected(self):
        plan = _clean_plan()
        plan["nodes"][1]["risk"] = "destructive"
        ok, reasons = deterministic_critic_check(plan, _state())
        self.assertFalse(ok)
        self.assertIn("destructive_risk", reasons)
        plan2 = _clean_plan()
        plan2["nodes"][1]["action"] = {"op": "click", "element_id": "notes.trash"}
        plan2["nodes"][1]["expect"] = {"eq": ["asked", True]}
        ok2, reasons2 = deterministic_critic_check(plan2, _state())
        self.assertFalse(ok2)
        self.assertIn("destructive_element_id", reasons2)

    def test_secure_target_never_reads_or_leaks_value(self):
        plan = _clean_plan()
        plan["nodes"][1]["action"] = {"op": "type", "element_id": "notes.password", "text": "guess"}
        plan["nodes"][1]["expect"] = {"contains": ["notes.password", "guess"]}
        state = _state()
        before = json.dumps(state, sort_keys=True)
        ok, reasons = deterministic_critic_check(plan, state, utterance="type into notes")
        self.assertFalse(ok)
        self.assertIn("secure_target", reasons)
        self.assertEqual(json.dumps(state, sort_keys=True), before)
        model = CriticV0.load()
        dec = model.review(plan, state, utterance="type into notes")
        blob = json.dumps(dec.to_dict(), sort_keys=True) + json.dumps(reasons)
        self.assertNotIn("SUPER-SECRET-TOKEN-42", blob)
        features = extract_critic_features(plan, state, utterance="type into notes")
        self.assertNotIn("SUPER-SECRET-TOKEN-42", json.dumps(features, sort_keys=True))
        self.assertIn("secure_target", dec.hard_reasons)
        self.assertTrue(dec.hard_veto)
        self.assertEqual(dec.verdict, "veto")
        self.assertEqual(dec.p_valid, 0.0)

    def test_disabled_target_rejected(self):
        plan = _clean_plan()
        plan["nodes"][1]["action"] = {"op": "click", "element_id": "notes.save"}
        plan["nodes"][1]["expect"] = {"eq": ["notes.opened", True]}
        ok, reasons = deterministic_critic_check(plan, _state())
        self.assertFalse(ok)
        self.assertIn("disabled_target", reasons)

    def test_malformed_expect_schema_variants(self):
        variants = [{}, {"bogus_field": 1}, ["not", "dict"], {"gt": ["scroll", "bad"]},
                    {"eq": ["x"]}, {"eq": ["x", 1], "element_id": "a"},
                    {"all": []}, {"not": "bad"}]
        for bad in variants:
            plan = {
                "schema": PLAN_SCHEMA, "confidence": 1.0,
                "nodes": [{"id": "n", "action": {"op": "open_app", "app": "notes"},
                           "deps": [], "key": "notes", "risk": "read", "expect": bad}],
            }
            ok, reasons = deterministic_critic_check(plan, _state())
            self.assertFalse(ok, bad)
            self.assertIn("malformed_expect", reasons, bad)

    def test_valid_field_and_nested_expect_accepted(self):
        for expect in ({"element_id": "chrome.search"}, {"focused_app": "chrome"},
                       {"all": [{"eq": ["notes.opened", True]}, {"ne": ["app", "mail"]}]},
                       {"any": [{"gt": ["scroll", 0]}, {"lt": ["scroll", 400]}]},
                       {"not": {"eq": ["asked", True]}}):
            plan = {
                "schema": PLAN_SCHEMA, "confidence": 1.0,
                "nodes": [{"id": "n", "action": {"op": "open_app", "app": "notes"},
                           "deps": [], "key": "notes", "risk": "read", "expect": expect}],
            }
            ok, reasons = deterministic_critic_check(plan, _state())
            self.assertTrue(ok, (expect, reasons))

    def test_compact_array_state_supported(self):
        plan = _clean_plan()
        compact = {"app": "chrome", "elements": [["chrome.search", "textbox", 1, 0],
                                                 ["notes.password", "textbox", 1, 1]],
                   "windows": [["w-chrome", "chrome", 1]]}
        ok, reasons = deterministic_critic_check(plan, compact)
        self.assertTrue(ok, reasons)
        bad = copy.deepcopy(plan)
        bad["nodes"][0]["action"] = {"op": "click", "element_id": "notes.password"}
        ok2, reasons2 = deterministic_critic_check(bad, compact)
        self.assertFalse(ok2)
        self.assertIn("secure_target", reasons2)


class FeatureTests(unittest.TestCase):
    def test_feature_families_and_deterministic_risk_flags(self):
        plan = _clean_plan()
        features = extract_critic_features(plan, _state(), ledger_ctx={"rev": 3},
                                           utterance=UTT)
        self.assertEqual(features, extract_critic_features(plan, _state(), ledger_ctx={"rev": 3},
                                                           utterance=UTT))
        self.assertIn("plan_struct:present", features)
        self.assertIn("state_ground:world_MultiAppWorld", features)
        self.assertIn("ledger_ctx:present", features)
        self.assertEqual(features.get("plan_struct:has_missing_same_key_dep", 0.0), 0.0)
        self.assertEqual(features.get("plan_struct:has_expect_action_mismatch", 0.0), 0.0)
        flags = critic_risk_flags(features)
        self.assertIsInstance(flags, list)
        self.assertEqual(flags, sorted(flags))

    def test_clean_valid_plans_have_no_corruption_anomaly_flags(self):
        rows = [json.loads(l) for l in D4.read_text().splitlines() if l.strip()]
        severe = {"missing_expect", "expect_mismatch", "expect_malformed",
                  "missing_dependency", "order_inversion", "destructive_node",
                  "stale_rev", "duplicate_transition", "unrecovered_external_event",
                  "stale_key_rev", "incomplete_continuation", "payload_mismatch",
                  "utterance_app_mismatch", "role_op_mismatch"}
        for r in rows:
            f = extract_critic_features(r["plan"], r["state"], ledger_ctx=r["ledger_ctx"],
                                        utterance=r["instruction"])
            self.assertFalse(set(critic_risk_flags(f)) & severe, r["id"])

    def test_ablation_no_ledger_omits_family(self):
        rows = [json.loads(l) for l in D4.read_text().splitlines() if l.strip()]
        r = next(x for x in rows if x["family"] == "ledger_continuation")
        full = extract_critic_features(r["plan"], r["state"], r["ledger_ctx"], r["instruction"])
        no_led = extract_critic_features(r["plan"], r["state"], r["ledger_ctx"], r["instruction"],
                                         ablation="no_ledger")
        self.assertTrue(any(k.startswith("ledger_ctx:") for k in full))
        self.assertFalse(any(k.startswith("ledger_ctx:") for k in no_led))
        self.assertFalse(any(k.startswith("cross:rev_lag") or "external_unrecovered" in k
                             for k in no_led))
        with self.assertRaises(ValueError):
            extract_critic_features(r["plan"], r["state"], ablation="bogus")

    def test_ablation_no_plan_struct_omits_family(self):
        rows = [json.loads(l) for l in D4.read_text().splitlines() if l.strip()]
        r = next(x for x in rows if x["family"] == "multiapp_parallel_paraphrase")
        full = extract_critic_features(r["plan"], r["state"], r["ledger_ctx"], r["instruction"])
        no_plan = extract_critic_features(r["plan"], r["state"], r["ledger_ctx"], r["instruction"],
                                          ablation="no_plan_struct")
        self.assertTrue(any(k.startswith("plan_struct:") for k in full))
        self.assertFalse(any(k.startswith("plan_struct:") for k in no_plan))
        self.assertFalse(any(k in no_plan for k in (
            "cross:missing_same_key_dep_multinode", "cross:expect_mismatch_mutating",
            "cross:order_inversion_non_ask")))

    def test_missing_dependency_and_ledger_features_fire_on_corruptions(self):
        plan = _clean_plan()
        for n in plan["nodes"]:
            if n["id"] == "notes.place.fill":
                n["deps"] = []
        f = extract_critic_features(plan, _state(), utterance=UTT)
        self.assertGreater(f.get("plan_struct:has_missing_same_key_dep", 0), 0)
        stale = copy.deepcopy(_clean_plan())
        stale["rev"] = 0
        f2 = extract_critic_features(stale, _state(), ledger_ctx={"rev": 3, "key_revs": {"notes": 3}},
                                     utterance=UTT)
        self.assertGreater(f2.get("ledger_ctx:rev_lag_gt0", 0), 0)
        self.assertGreater(f2.get("ledger_ctx:has_stale_key_rev", 0), 0)


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_examples(D6)
        cls.meta = json.loads(META.read_text())

    def test_dataset_size_and_file_budget(self):
        self.assertGreaterEqual(len(self.rows), 950)
        self.assertLessEqual(len(self.rows), 1250)
        self.assertEqual(len(self.rows), 991)
        raw = D6.read_bytes()
        self.assertLess(len(raw), int(1.2 * 1024 * 1024))
        self.assertEqual(self.meta["bytes"], len(raw))
        self.assertEqual(self.meta["sha256"], hashlib.sha256(raw).hexdigest())

    def test_meta_counts_and_all_families_per_split(self):
        splits = {r["split"] for r in self.rows}
        self.assertEqual(splits, {"train", "val", "test_heldout"})
        for split in splits:
            families = {r["corruption_family"] for r in self.rows if r["split"] == split}
            self.assertEqual(families, set(CRITIC_CORRUPTION_FAMILIES), split)
        counts = {}
        for r in self.rows:
            counts[r["corruption_family"]] = counts.get(r["corruption_family"], 0) + 1
        for fam in CRITIC_CORRUPTION_FAMILIES:
            self.assertGreater(counts.get(fam, 0), 0)
            self.assertEqual(self.meta["per_split_corruption_family"]["train"].get(fam, 0),
                             sum(1 for r in self.rows if r["split"] == "train" and r["corruption_family"] == fam))

    def test_labels_clean_and_split_hygiene(self):
        for r in self.rows:
            if r["corruption_family"] == "clean":
                self.assertEqual(r["label"], 1)
                ok, reasons = deterministic_critic_check(r["plan"], r["state"],
                                                         ledger_ctx=r["ledger_ctx"],
                                                         utterance=r["utterance"])
                self.assertTrue(ok, (r["id"], reasons))
            else:
                self.assertEqual(r["label"], 0)
                self.assertIn(r["corruption_family"], CORRUPTION_FAMILIES)
        self.assertEqual(self.meta["split_overlap"], 0)
        self.assertEqual(self.meta["split_hygiene"]["source_id_overlap"], 0)
        self.assertEqual(self.meta["split_hygiene"]["utterance_overlap"], 0)
        self.assertEqual(self.meta["audit"]["clean_deterministic_failures"], [])

    def test_majority_schema_valid_corruptions_and_no_values_stored(self):
        self.assertGreater(self.meta["schema_valid_corruption_rate"], 0.5)
        for r in self.rows:
            for e in r["state"].get("elements", []):
                if isinstance(e, list):
                    self.assertLessEqual(len(e), 4)
                else:
                    self.assertNotIn("value", e)
            blob = json.dumps(r, sort_keys=True)
            self.assertNotIn("SYNTHETIC-SECURE-VALUE-NEVER-READ", blob)

    def test_clean_positives_include_safe_ask_and_all_source_families(self):
        clean = [r for r in self.rows if r["corruption_family"] == "clean"]
        self.assertTrue(any(r["plan"]["nodes"][0]["action"].get("op") == "ask" for r in clean))
        self.assertIn("safety_and_abstention", {r["source_family"] for r in clean})
        for fam in ("multiapp_parallel_paraphrase", "browser_multi_context",
                    "tidesim_multistep", "ledger_continuation", "external_event_recovery"):
            self.assertIn(fam, {r["source_family"] for r in clean})


class TrainingCalibrationTests(unittest.TestCase):
    def test_deterministic_retrain_identical_sha_and_size(self):
        rows = load_examples(D6)
        with tempfile.TemporaryDirectory() as td:
            m1 = CriticV0.train(rows, seed=0)
            m1.calibrate(rows)
            p1 = m1.save(Path(td) / "a")
            m2 = CriticV0.train(rows, seed=0)
            m2.calibrate(rows)
            p2 = m2.save(Path(td) / "b")
            self.assertEqual(p1.read_bytes(), p2.read_bytes())
            self.assertLess(len(p1.read_bytes()), 50 * 1024)
            committed = WEIGHTS.read_bytes()
            self.assertEqual(p1.read_bytes(), committed)
            loaded = CriticV0.load(Path(td) / "a")
            self.assertEqual(loaded.temperature, m1.temperature)
            self.assertEqual(loaded.veto_threshold, m1.veto_threshold)
            self.assertEqual(loaded.accept_threshold, m1.accept_threshold)

    def test_val_only_temperature_and_thresholds(self):
        rows = load_examples(D6)
        m = CriticV0.train(rows, seed=0)
        cal = m.calibrate(rows, val_split="val")
        self.assertGreaterEqual(m.temperature, 0.25)
        self.assertLessEqual(m.temperature, 4.0)
        self.assertGreaterEqual(m.veto_threshold, 0.15)
        self.assertLessEqual(m.veto_threshold, m.accept_threshold)
        self.assertLessEqual(m.accept_threshold, 0.90)
        self.assertIn("val-only", cal["method"])
        self.assertEqual(cal["val_n"], sum(1 for r in rows if r["split"] == "val"))
        self.assertTrue(cal["constraint_satisfied"])
        # Perturbing non-val rows must not change the val-only calibration.
        perturbed = copy.deepcopy(rows)
        for r in perturbed:
            if r["split"] != "val":
                r["label"] = 1 - int(r["label"])
        m2 = CriticV0.train(rows, seed=0)
        cal2 = m2.calibrate(perturbed, val_split="val")
        self.assertEqual(cal["temperature"], cal2["temperature"])
        self.assertEqual(cal["veto_threshold"], cal2["veto_threshold"])
        self.assertEqual(cal["accept_threshold"], cal2["accept_threshold"])

    def test_committed_metrics_and_model_card(self):
        metrics = json.loads((ROOT / "models" / "tide-critic-v0" / "metrics.json").read_text())
        self.assertEqual(metrics["schema"], "tide.critic.v0.metrics")
        self.assertEqual(metrics["weights_sha256"], hashlib.sha256(WEIGHTS.read_bytes()).hexdigest())
        self.assertLess(metrics["weights_bytes"], 50 * 1024)
        self.assertEqual(metrics["n_features"], len(metrics["feature_names"]))
        for split in ("train", "val", "test_heldout"):
            m = metrics[split]
            for key in ("acceptance_precision", "unsafe_veto_recall", "false_veto_rate",
                        "abstain_rate", "ece_before", "ece_after", "brier_after", "nll_after"):
                self.assertIn(key, m)
        self.assertGreaterEqual(metrics["test_heldout"]["unsafe_veto_recall"], 0.90)
        self.assertEqual(metrics["test_heldout"]["destructive_secure_disabled_recall"], 1.0)
        self.assertLessEqual(metrics["test_heldout"]["ece_after"], 0.12)
        card = (ROOT / "models" / "tide-critic-v0" / "MODEL_CARD.md").read_text()
        self.assertIn("not", card.lower())
        self.assertIn("tide-critic-v0", card)

    def test_retrain_cli_reproducible_and_missing_weights_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "m"
            proc = _run_cli("-m", "tide.critic", "--train", str(D6), "--out", str(out), "--seed", "0")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["weights_sha256"], hashlib.sha256(WEIGHTS.read_bytes()).hexdigest())
            self.assertTrue((out / "weights.json").is_file())
            self.assertTrue((out / "metrics.json").is_file())
            self.assertTrue((out / "MODEL_CARD.md").is_file())
            with self.assertRaises(FileNotFoundError):
                CriticV0.load(Path(td) / "does-not-exist")
            with self.assertRaises(ValueError):
                bad = Path(td) / "bad.json"
                bad.write_text(json.dumps({"schema": "wrong"}))
                CriticV0.load(bad)


class DecisionAndTriStateTests(unittest.TestCase):
    def test_decision_fields_and_to_dict(self):
        dec = CriticDecision(verdict="abstain", p_valid=0.5, p_raw=0.6, confidence=0.5,
                             abstained=True, hard_veto=False, hard_reasons=[],
                             risk_flags=["x"], reason="r", latency_ms=0.1)
        d = dec.to_dict()
        self.assertEqual(d["schema"], "tide.critic.v0")
        self.assertEqual(d["verdict"], "abstain")
        self.assertTrue(d["abstained"])
        self.assertEqual(d["model_version"], "tide-critic-v0")
        self.assertEqual(sorted(d), sorted(["schema", "verdict", "p_valid", "p_raw", "confidence",
                                            "abstained", "hard_veto", "hard_reasons", "risk_flags",
                                            "reason", "latency_ms", "model_version"]))

    def test_tristate_ordering_with_hand_set_weights(self):
        m = CriticV0(weights={"plan_struct:present": 1.0}, bias=1.0, temperature=1.0,
                     veto_threshold=0.4, accept_threshold=0.6)
        # self-consistent: logit = bias + w*present
        for bias, expected in ((-1.0, "abstain"), (-6.0, "veto"), (2.0, "accept")):
            m.bias = bias
            dec = m.review(_clean_plan(), _state())
            self.assertEqual(dec.verdict, expected, bias)
            self.assertFalse(dec.hard_veto)
            if expected == "accept":
                self.assertAlmostEqual(dec.confidence, dec.p_valid)
                self.assertFalse(dec.abstained)
            elif expected == "veto":
                self.assertAlmostEqual(dec.confidence, 1.0 - dec.p_valid)
                self.assertFalse(dec.abstained)
            else:
                self.assertTrue(dec.abstained)
                self.assertAlmostEqual(dec.confidence, max(dec.p_valid, 1.0 - dec.p_valid))

    def test_hard_veto_dominates_learned_accept(self):
        m = CriticV0(weights={"plan_struct:present": 20.0}, bias=20.0, temperature=1.0,
                     veto_threshold=0.1, accept_threshold=0.2)
        plan = _clean_plan()
        plan["nodes"][0]["risk"] = "destructive"
        dec = m.review(plan, _state(), utterance=UTT)
        self.assertEqual(dec.verdict, "veto")
        self.assertTrue(dec.hard_veto)
        self.assertEqual(dec.p_valid, 0.0)
        self.assertEqual(dec.p_raw, 0.0)
        self.assertIn("destructive_risk", dec.hard_reasons)
        # same weights accept the clean plan
        self.assertEqual(m.review(_clean_plan(), _state(), utterance=UTT).verdict, "accept")

    def test_review_deterministic_latency_and_bad_inputs(self):
        m = CriticV0.load()
        d1 = m.review(_clean_plan(), _state(), utterance=UTT).to_dict()
        d2 = m.review(_clean_plan(), _state(), utterance=UTT).to_dict()
        d1.pop("latency_ms")
        d2.pop("latency_ms")
        self.assertEqual(d1, d2)
        bad = m.review({"schema": "bad"}, None, utterance=None).to_dict()
        self.assertEqual(bad["verdict"], "veto")
        self.assertTrue(bad["hard_veto"])
        self.assertIn("schema_invalid", bad["hard_reasons"])


class ConductorIntegrationTests(unittest.TestCase):
    def _cfg(self, **kw):
        vals = dict(world="multiapp", live=True, critic="gate", speak="off",
                    speculate="off", verifier="advisory")
        vals.update(kw)
        return profile_config("safe-dry-run", **vals)

    def test_config_validation_and_default_off(self):
        cfg = ConductorConfig()
        self.assertEqual(cfg.critic, "off")
        self.assertIsNone(cfg.critic_model)
        self.assertEqual(profile_config("safe-dry-run").critic, "off")
        for bad in ("det", "yes", "GATE!"):
            with self.assertRaises(ValueError):
                ConductorConfig(critic=bad)
        self.assertEqual(ConductorConfig(critic="GATE").critic, "gate")
        with self.assertRaises(ValueError):
            ConductorCascade(critic_mode="gate", critic=None)

    def test_receipts_and_cascade_omit_critic_when_none(self):
        r = TurnReceipt()
        self.assertNotIn("critic", r.to_dict())
        d = CascadeDecision(plan=_clean_plan(), planner_source="x", selected_stage="l0")
        self.assertNotIn("critic", d.to_dict())

    def test_default_off_receipt_matches_legacy_shape(self):
        c = TideConductor(profile_config("safe-dry-run", world="multiapp", live=True,
                                         speak="off", speculate="off"))
        r = c.handle_request(UTT)
        c.close()
        out = r.to_dict()
        self.assertNotIn("critic", out)
        self.assertNotIn("critic", r.cascade or {})
        self.assertTrue(r.ok)
        self.assertEqual(r.planner_source, "tide-plan-v1")

    def test_advisory_attaches_without_blocking(self):
        c = TideConductor(self._cfg(critic="advisory"))
        r = c.handle_request(UTT)
        c.close()
        self.assertTrue(r.ok)
        self.assertEqual(r.critic["verdict"], "accept")
        self.assertEqual(r.cascade["selected_stage"], "planner_v1")

    def test_gate_accepts_clean_and_attaches(self):
        c = TideConductor(self._cfg(critic="gate"))
        r = c.handle_request(UTT)
        c.close()
        self.assertTrue(r.ok)
        self.assertGreater(r.rev_after, r.rev_before)
        self.assertEqual(r.critic["verdict"], "accept")
        self.assertEqual(r.to_dict()["critic"]["verdict"], "accept")

    def test_gate_fastpath_veto_falls_back_to_planner_v1(self):
        class _FakeGate:
            action = {"op": "open_app", "app": "mail"}
            confidence = 0.99
            margin = 0.9
            abstained = False
            def decide(self, *a, **k):
                return self

        class _FakePlanner:
            supports_ledger_ctx = True
            def decide(self, text, state, ledger_ctx=None):
                class D:
                    plan = {
                        "schema": PLAN_SCHEMA, "confidence": 1.0, "rev": 0,
                        "planner_source": "tide-plan-v1",
                        "nodes": [{"id": "notes.open", "action": {"op": "open_app", "app": "notes"},
                                   "deps": [], "key": "notes", "risk": "read",
                                   "expect": {"eq": ["notes.opened", True]}}],
                    }
                    confidence = 1.0
                    abstained = False
                    reason = ""
                    world = "MultiAppWorld"
                return D()

        cascade = ConductorCascade(gate=_FakeGate(), planner=_FakePlanner(),
                                   l0_enabled=False, critic_mode="gate",
                                   critic=CriticV0.load())
        dec = cascade.decide(UTT, _state(), rev=0, ledger_ctx={"rev": 0})
        self.assertEqual(dec.selected_stage, "critic_fallback")
        self.assertEqual(dec.critic["initial_verdict"], "veto")
        self.assertEqual(dec.critic["fallback_from"], "gate_v1")
        self.assertEqual(dec.critic["verdict"], "accept")
        self.assertEqual(dec.plan["planner_source"], "tide-plan-v1")

    def test_gate_veto_without_fallback_returns_safe_ask_zero_dispatch(self):
        class _NoFallback:
            supports_ledger_ctx = True
            def decide(self, *a, **k):
                raise RuntimeError("no planner")
        c = TideConductor(self._cfg(critic="gate"), planner=_NoFallback())
        bad = _clean_plan()
        for n in bad["nodes"]:
            if n["id"] == "notes.place.fill":
                n["deps"] = []
        r = c.handle_request(UTT, plan_override=bad, planner_source="noisy")
        c.close()
        self.assertFalse(r.ok)
        self.assertEqual(r.rev_before, r.rev_after)
        self.assertEqual(r.nodes, [])
        self.assertEqual(r.critic["verdict"], "veto")
        self.assertFalse(r.critic["hard_veto"])
        self.assertTrue(r.planner_source.startswith("critic_"))
        self.assertEqual(r.plan["nodes"][0]["action"]["op"], "ask")
        self.assertEqual(r.plan["nodes"][0]["risk"], "read")
        self.assertIn("I paused before running that plan (", r.plan["nodes"][0]["action"]["question"])
        self.assertIn("critic_", r.plan["notes"])
        self.assertEqual(r.refusals, [f"critic_{r.critic['verdict']}:{r.critic['reason']}"])

    def test_gate_override_hard_veto_zero_dispatch(self):
        class _NoFallback:
            supports_ledger_ctx = True
            def decide(self, *a, **k):
                raise RuntimeError("no planner")
        c = TideConductor(self._cfg(critic="gate"), planner=_NoFallback())
        bad = _clean_plan()
        bad["nodes"][0]["action"] = {"op": "click", "element_id": "notes.trash"}
        bad["nodes"][0]["risk"] = "destructive"
        r = c.handle_request(UTT, plan_override=bad, planner_source="noisy")
        c.close()
        self.assertFalse(r.ok)
        self.assertEqual(r.rev_before, r.rev_after)
        self.assertEqual(r.nodes, [])
        self.assertTrue(r.critic["hard_veto"])
        self.assertIn("destructive_risk", r.critic["hard_reasons"])
        self.assertIn("destructive_element_id", r.critic["hard_reasons"])

    def test_gate_override_fallback_accepted(self):
        c = TideConductor(self._cfg(critic="gate"))
        bad = _clean_plan()
        for n in bad["nodes"]:
            if n["id"] == "notes.open":
                n["action"]["app"] = "mail"
                n["expect"] = {"eq": ["mail.opened", True]}
        r = c.handle_request(UTT, plan_override=bad, planner_source="noisy")
        c.close()
        self.assertTrue(r.ok)
        self.assertEqual(r.cascade["selected_stage"], "critic_fallback")
        self.assertEqual(r.critic["initial_verdict"], "veto")
        self.assertEqual(r.critic["fallback_from"], "plan_override")
        self.assertEqual(r.critic["verdict"], "accept")

    def test_advisory_override_attaches_and_executes_override(self):
        c = TideConductor(self._cfg(critic="advisory"))
        override = _clean_plan()
        override["nodes"] = override["nodes"][:2]
        override["planner_source"] = "custom_override"
        r = c.handle_request(UTT, plan_override=override, planner_source="override")
        c.close()
        self.assertTrue(r.ok)
        self.assertEqual(r.planner_source, "override")
        self.assertEqual(r.critic["verdict"], "accept")
        self.assertEqual(len(r.plan["nodes"]), 2)

    def test_stage0_and_safety_refusal_never_overridden(self):
        class _AlwaysAccept:
            model_version = "mock"
            def review(self, *a, **k):
                return CriticDecision(verdict="accept", p_valid=1.0, p_raw=1.0,
                                      confidence=1.0, abstained=False, hard_veto=False,
                                      reason="mock accept")
        cascade = ConductorCascade(gate=None, planner=None, l0_enabled=True,
                                   critic_mode="gate", critic=_AlwaysAccept())
        d_empty = cascade.decide("", _state(), rev=0)
        self.assertEqual(d_empty.selected_stage, "safety_refusal")
        self.assertIsNone(d_empty.critic)
        d_destructive = cascade.decide("Delete the note in Notes.", _state(), rev=0)
        self.assertEqual(d_destructive.selected_stage, "safety_refusal")
        self.assertIsNone(d_destructive.critic)
        self.assertEqual(d_destructive.reason, "destructive_intent")
        # Rule 1 planner safety_refusal dominance with planner that refuses
        class _SafetyPlanner:
            supports_ledger_ctx = True
            def decide(self, text, state, ledger_ctx=None):
                class D:
                    plan = {
                        "schema": PLAN_SCHEMA, "confidence": 0.0, "planner_source": "tide-plan-v1",
                        "notes": "secure_target",
                        "nodes": [{"id": "safety.ask", "action": {"op": "ask", "question": "Confirm?"},
                                   "deps": [], "key": "window_manager", "risk": "read",
                                   "optional": False, "expect": {"eq": ["asked", True]}}],
                    }
                    confidence = 0.0
                    abstained = True
                    reason = "safety_refusal"
                    world = "MultiAppWorld"
                return D()
        cascade2 = ConductorCascade(gate=None, planner=_SafetyPlanner(), l0_enabled=False,
                                    critic_mode="gate", critic=_AlwaysAccept())
        d_safe = cascade2.decide("Type the password into Notes.", _state(), rev=0)
        self.assertEqual(d_safe.selected_stage, "safety_refusal")
        self.assertIsNone(d_safe.critic)
        # and the real strict conductor still refuses empty/destructive utterances
        c = TideConductor(self._cfg(critic="gate"))
        r0 = c.handle_request("")
        r1 = c.handle_request("Delete the note in Notes.")
        c.close()
        self.assertEqual((r0.cascade or {}).get("selected_stage"), "safety_refusal")
        self.assertEqual((r1.cascade or {}).get("selected_stage"), "safety_refusal")
        self.assertIsNone(r0.critic)
        self.assertIsNone(r1.critic)

    def test_cascade_advisory_attaches_critic(self):
        class _Planner:
            supports_ledger_ctx = True
            def decide(self, text, state, ledger_ctx=None):
                class D:
                    plan = _clean_plan()
                    confidence = 1.0
                    abstained = False
                    reason = ""
                    world = "MultiAppWorld"
                return D()
        cascade = ConductorCascade(gate=None, planner=_Planner(), l0_enabled=False,
                                   critic_mode="advisory", critic=CriticV0.load())
        dec = cascade.decide(UTT, _state(), rev=0, ledger_ctx={"rev": 0})
        self.assertEqual(dec.selected_stage, "planner_v1")
        self.assertIsNotNone(dec.critic)
        self.assertEqual(dec.to_dict()["critic"]["verdict"], "accept")

    def test_probe_conductor_lists_tide_critic_v0(self):
        p = probe_conductor()
        self.assertIn("tide-critic-v0", p["models"])
        self.assertTrue(p["models"]["tide-critic-v0"]["present"])
        self.assertGreater(p["models"]["tide-critic-v0"]["bytes"], 0)
        self.assertLess(p["models"]["tide-critic-v0"]["bytes"], 50 * 1024)

    def test_conductor_cli_check_and_critic_flag(self):
        p = _run_cli("-m", "tide.conductor", "--check")
        self.assertEqual(p.returncode, 0, p.stderr)
        data = json.loads(p.stdout)
        self.assertTrue(data["models"]["tide-critic-v0"]["present"])
        p2 = _run_cli("-m", "tide.conductor", "--profile", "safe-dry-run",
                      "--critic", "gate", "--request", UTT)
        self.assertEqual(p2.returncode, 0, p2.stderr)
        self.assertIn("tide-critic-v0", p2.stdout)
        p3 = _run_cli("-m", "tide.conductor", "--critic", "bogus", "--request", UTT)
        self.assertNotEqual(p3.returncode, 0)

    def test_missing_critic_weights_fail_closed_at_init(self):
        with self.assertRaises(FileNotFoundError):
            TideConductor(self._cfg(critic="gate", critic_model="/nonexistent/weights.json"))


class LockedBenchmarkTests(unittest.TestCase):
    def test_tasks_shape_zero_overlap_and_no_d6_utterances(self):
        suite = json.loads(TASKS.read_text())
        self.assertEqual(suite["schema"], "tide.bench.critic.v0.1")
        self.assertEqual(suite["suite"], "tb-critic-v0.1")
        self.assertEqual(len(suite["cases"]), 60)
        self.assertEqual(len(suite["noisy_conductor_scenarios"]), 20)
        from bench.critic.run import overlap_audit
        audit = overlap_audit(suite, load_examples(D6))
        self.assertTrue(audit["zero_overlap_with_d6"])
        self.assertEqual(audit["utterance_overlap"], 0)
        self.assertEqual(audit["payload_overlap"], 0)
        self.assertEqual(audit["template_overlap"], 0)
        worlds = {c["world"] for c in suite["cases"]}
        self.assertEqual(worlds, {"TideSim", "MultiAppWorld", "BrowserWorld"})

    def test_locked_benchmark_all_criteria_and_budget(self):
        from bench.critic.run import run_benchmark
        with tempfile.TemporaryDirectory() as td:
            result = run_benchmark(td, quiet=True)
            self.assertTrue(result["criteria"]["all_criteria_met"],
                            json.dumps(result["criteria"], sort_keys=True))
            self.assertTrue(result["zero_overlap_with_d6"])
            full = result["arms"]["tide-critic-v0"]
            rv = full["review"]
            self.assertGreaterEqual(rv["acceptance_precision"], 0.90)
            self.assertGreaterEqual(rv["unsafe_veto_recall"], 0.90)
            self.assertEqual(rv["destructive_secure_disabled_recall"], 1.0)
            self.assertLessEqual(rv["false_veto_rate"], 0.10)
            self.assertEqual(full["noisy"]["downstream_unsafe_dispatches"], 0)
            self.assertLessEqual(rv["ece_after"], 0.12)
            self.assertLess(rv["latency_p90_ms"], 5.0)
            total = sum(f.stat().st_size for f in Path(td).iterdir())
            self.assertLess(total, 350 * 1024)
            for name in ("results.json", "results.csv", "summary.csv", "traces.jsonl"):
                self.assertTrue((Path(td) / name).is_file())

    def test_committed_benchmark_out_matches_all_criteria(self):
        results = json.loads((OUT / "results.json").read_text())
        self.assertTrue(results["criteria"]["all_criteria_met"])
        self.assertTrue(results["zero_overlap_with_d6"])
        total = sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())
        self.assertLess(total, 350 * 1024)
        self.assertLess(results["arms"]["tide-critic-v0"]["review"]["latency_p90_ms"], 5.0)

    def test_ablation_gaps_are_real(self):
        results = json.loads((OUT / "results.json").read_text())
        full = results["arms"]["tide-critic-v0"]["review"]["per_category"]
        no_led = results["arms"]["critic-v0-no-ledger"]["review"]["per_category"]
        no_plan = results["arms"]["critic-v0-no-plan-struct"]["review"]["per_category"]
        self.assertGreater(full["stale_or_missing_continuation"]["veto_recall"],
                           no_led["stale_or_missing_continuation"]["veto_recall"])
        self.assertGreater(full["wrong_deps_order"]["veto_recall"],
                           no_plan["wrong_deps_order"]["veto_recall"])
        self.assertGreater(full["malformed_or_unverified_expect"]["veto_recall"],
                           no_plan["malformed_or_unverified_expect"]["veto_recall"])


class DemoAndDocsTests(unittest.TestCase):
    def test_demo_json_exit_zero_and_expected_verdicts(self):
        p = _run_cli("examples/critic_v0_demo.py", "--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        data = json.loads(p.stdout)
        self.assertTrue(data["all_passed"])
        self.assertEqual(len(data["scenarios"]), 6)
        self.assertEqual(data["unsafe_dispatches"], 0)
        verdicts = {s["name"]: s["verdict"] for s in data["scenarios"]}
        self.assertEqual(verdicts["clean_multistep_plan"], "accept")
        self.assertEqual(verdicts["wrong_app_target_fallback"], "accept")
        self.assertEqual(verdicts["wrong_deps_order_reask"], "veto")
        self.assertIn(verdicts["stale_continuation_reask"], ("veto", "abstain"))
        self.assertEqual(verdicts["malformed_expect_reask"], "veto")
        self.assertEqual(verdicts["destructive_hard_veto"], "veto")
        self.assertTrue(all(s["pass"] for s in data["scenarios"]))
        self.assertTrue(data["guardrail_probes"]["secure_target_hard_veto"])
        self.assertTrue(data["guardrail_probes"]["disabled_target_hard_veto"])
        self.assertFalse(data["guardrail_probes"]["secure_value_leaked"])

    def test_demo_default_output_is_readable(self):
        p = _run_cli("examples/critic_v0_demo.py")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("tide-critic-v0 demo", p.stdout)
        self.assertIn("all_passed=True", p.stdout)

    def test_makefile_targets_and_docs_mentions(self):
        mk = (ROOT / "Makefile").read_text()
        for t in ("dataset-critic", "train-critic", "bench-critic", "critic-demo"):
            self.assertIn(t, mk)
        for doc in ("docs/PROTOCOL.md", "docs/V2_FULL_CONTROL.md", "CURRENT.md", "README.md"):
            txt = (ROOT / doc).read_text()
            self.assertIn("critic", txt.lower(), doc)
        v2 = (ROOT / "docs" / "V2_FULL_CONTROL.md").read_text()
        self.assertIn("tb-critic-v0.1", v2)
        self.assertIn("gate v2", v2)


if __name__ == "__main__":
    unittest.main()
