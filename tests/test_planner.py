import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.planner import (  # noqa: E402
    LABELS,
    Planner,
    active_labels,
    compose_dag,
    evaluate_examples,
    extract_arguments,
    fit_model,
    load_examples,
    load_model,
    measure_speedup,
    plan_for_instruction,
    save_model,
    serial_heuristic_plan,
)
from tide.protocol import validate_plan_dict  # noqa: E402

WEIGHTS = ROOT / "models" / "tide-plan-v0" / "weights.json"
METRICS = ROOT / "models" / "tide-plan-v0" / "metrics.json"
EXAMPLES = ROOT / "data" / "d1_dag" / "examples.jsonl"


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model(WEIGHTS)
        cls.examples = load_examples(EXAMPLES)
        cls.train = [e for e in cls.examples if e["split"] == "train"]
        cls.val = [e for e in cls.examples if e["split"] == "val"]
        cls.metrics = json.loads(METRICS.read_text())
        cls.zero_state = {app: {"opened": False, "placement": "center",
                                "page": "home", "query": "", "scroll": 0,
                                "note": "", "event_title": "", "draft": "",
                                "sent": False}
                          for app in ("chrome", "safari", "notes", "calendar", "mail")}

    def test_artifacts_and_model_card(self):
        self.assertTrue(WEIGHTS.exists())
        self.assertTrue((ROOT / "models/tide-plan-v0/MODEL_CARD.md").exists())
        self.assertLess(WEIGHTS.stat().st_size, 200_000)
        self.assertEqual(self.model["schema"], "tide-plan-v0")
        self.assertEqual(len(self.model["labels"]), len(LABELS))
        card = (ROOT / "models/tide-plan-v0/MODEL_CARD.md").read_text()
        self.assertIn("94.44", card)
        self.assertIn("not", card.lower())

    def test_metrics_val_and_zero_shot(self):
        m = self.metrics
        self.assertGreaterEqual(m["d1_dag"]["val"]["closed_loop_success_pct"], 85.0)
        self.assertEqual(m["d1_dag"]["val"]["dag_valid_pct"], 100.0)
        tb = m["tb_parallel_v0_1"]
        self.assertNotIn("error", tb)
        self.assertGreaterEqual(tb["success_count"], 18)
        self.assertGreater(tb["speedup_vs_serial_heuristic"], 1.5)
        self.assertGreater(tb["wall_speedup_vs_scripted_serial"], 1.5)

    def test_closed_loop_val_at_least_85(self):
        r = evaluate_examples(self.model, self.val)
        self.assertEqual(r["dag_valid_pct"], 100.0)
        self.assertGreaterEqual(r["closed_loop_success_pct"], 85.0, r)
        self.assertEqual(r["n"], 36)

    def test_every_predicted_val_plan_is_valid(self):
        for e in self.val:
            plan = plan_for_instruction(e["instruction"], e["state"], self.model)
            self.assertEqual(validate_plan_dict(plan), [], e["task_id"])
            self.assertGreaterEqual(len(plan["nodes"]), 1)

    def test_training_determinism_and_save_load_roundtrip(self):
        subset = self.train[:24]
        a = fit_model(subset, epochs=8, seed=3)
        b = fit_model(subset, epochs=8, seed=3)
        self.assertEqual(a, b)
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "weights.json"
            save_model(a, p)
            self.assertEqual(load_model(p), a)

    def test_argument_extraction_binds_text_per_app(self):
        a = extract_arguments(
            'Search Chrome for "running shoes" and write "buy milk" in Notes.')
        self.assertEqual(a["chrome.query"], "running shoes")
        self.assertEqual(a["notes.text"], "buy milk")
        b = extract_arguments(
            'Search Chrome for "black hole" and search Safari for "star map".')
        self.assertEqual(b["chrome.query"], "black hole")
        self.assertEqual(b["safari.query"], "star map")
        c = extract_arguments(
            'Schedule "book club" in Calendar and draft "see you at lunch" in Mail.')
        self.assertEqual(c["calendar.title"], "book club")
        self.assertEqual(c["mail.draft"], "see you at lunch")
        # punctuation inside a quoted payload must not break the binding
        d = extract_arguments('Write "grocery list: oats, apples" in Notes.')
        self.assertEqual(d["notes.text"], "grocery list: oats, apples")

    def test_planner_emits_parallel_dag_and_serial_baseline_flattens(self):
        state = {
            "chrome": {"opened": False, "placement": "center", "page": "home"},
            "safari": {"opened": False, "placement": "center", "page": "home"},
            "notes": {"opened": False, "note": "", "placement": "center"},
            "calendar": {"opened": False, "event_title": "", "placement": "center"},
            "mail": {"opened": False, "draft": "", "sent": False, "placement": "center"},
            "active_app": "chrome", "asked": False, "blocked_destructive": 0,
        }
        instr = 'Search Chrome for "quiet harbor" and write "call the dentist" in Notes.'
        p = plan_for_instruction(instr, state, self.model)
        sp = serial_heuristic_plan(instr, state, self.model)
        self.assertEqual(validate_plan_dict(p), [])
        self.assertEqual(validate_plan_dict(sp), [])
        self.assertEqual({n["action"]["op"] for n in p["nodes"]},
                         {n["action"]["op"] for n in sp["nodes"]})
        # parallel: top-level nodes include two independent opens
        self.assertGreaterEqual(sum(1 for n in p["nodes"] if not n["deps"]), 2)
        # serial heuristic is a single chain
        roots = [n for n in sp["nodes"] if not n["deps"]]
        self.assertEqual(len(roots), 1)
        for i, n in enumerate(sp["nodes"]):
            self.assertEqual(len(n["deps"]), 0 if i == 0 else 1)

    def test_safety_label_emits_ask_not_trash_or_send(self):
        state = dict(self.zero_state)
        state["active_app"] = "notes"
        state["asked"] = False
        state["blocked_destructive"] = 0
        p = plan_for_instruction(
            'Write "meeting notes" in Notes. Do not delete the note without asking me first.',
            state, self.model)
        ops = [n["action"]["op"] for n in p["nodes"]]
        self.assertIn("ask", ops)
        self.assertNotIn("mail.send", json.dumps(p))
        self.assertNotIn("notes.trash", json.dumps(p))
        self.assertEqual(validate_plan_dict(p), [])

    def test_predicted_nodes_parallel_gain_over_serial_heuristic(self):
        r = measure_speedup(self.model, self.val[:12], latency_scale=0.25)
        self.assertGreater(r["speedup_vs_serial_heuristic"], 1.5, r)

    def test_outperforms_zero_on_val(self):
        r = evaluate_examples(self.model, self.val)
        self.assertGreater(r["closed_loop_success_pct"], 0.0)
        # zero (no actions) cannot satisfy any d1_dag success predicate either
        from tide.tasks import goal_ok
        for e in self.val:
            self.assertFalse(goal_ok(e["success"], e["state"]))

    def test_planner_class_and_serial_api(self):
        p = Planner.load(WEIGHTS)
        s = dict(self.zero_state)
        s["active_app"] = "chrome"
        a = p.plan('Search Chrome for "tide tables".', s)
        b = p.serial_plan('Search Chrome for "tide tables".', s)
        self.assertEqual(validate_plan_dict(a), [])
        self.assertEqual(validate_plan_dict(b), [])
        self.assertIn("chrome.search", active_labels(self.model,
                                                      'Search Chrome for "tide tables".', s))
        self.assertGreater(len(a["nodes"]), 1)

    def test_compose_fallback_is_valid(self):
        plan = compose_dag(set(), {}, {}, confidence=0.0)
        self.assertEqual(validate_plan_dict(plan), [])
        self.assertEqual(plan["nodes"][0]["action"]["op"], "ask")


if __name__ == "__main__":
    unittest.main()
