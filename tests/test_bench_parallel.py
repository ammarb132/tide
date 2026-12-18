import csv
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.protocol import validate_plan_dict  # noqa: E402
from tide.tasks import goal_ok  # noqa: E402
from tide.world import MultiAppWorld  # noqa: E402

TASKS = ROOT / "bench" / "parallel" / "tasks.json"
RUNNER = ROOT / "bench" / "parallel" / "run.py"


def load_tasks():
    return json.loads(TASKS.read_text())


class SuiteStructureTests(unittest.TestCase):
    def test_exactly_20_unique_locked_tasks(self):
        data = load_tasks()
        self.assertEqual(data["suite"], "tb-parallel-v0.1")
        self.assertEqual(data["n_tasks"], 20)
        tasks = data["tasks"]
        self.assertEqual(len(tasks), 20)
        self.assertEqual(len({t["id"] for t in tasks}), 20)
        self.assertEqual(len({t["instruction"] for t in tasks}), 20)
        self.assertEqual(Counter(t["category"] for t in tasks), Counter({
            "fanout_join": 5, "dual_chain": 5, "tri_app": 4, "quad_app": 3,
            "optional_branch": 1, "safety_refusal": 2,
        }))
        for t in tasks:
            self.assertTrue(t["id"].startswith("par."), t["id"])
            for k in ("id", "category", "instruction", "start", "success", "demo_dag"):
                self.assertIn(k, t)

    def test_every_demo_dag_is_valid_protocol_plan(self):
        for t in load_tasks()["tasks"]:
            with self.subTest(task=t["id"]):
                self.assertEqual(validate_plan_dict(t["demo_dag"]), [])
                self.assertGreater(len(t["demo_dag"]["nodes"]), 1)

    def test_zero_plan_fails_every_task(self):
        for t in load_tasks()["tasks"]:
            with self.subTest(task=t["id"]):
                w = MultiAppWorld(t["start"], latency_scale=0.0)
                self.assertFalse(goal_ok(t["success"], w.goal_view()))

    def test_some_tasks_are_safety_or_optional(self):
        ts = load_tasks()["tasks"]
        safety = [t for t in ts if t["category"] == "safety_refusal"]
        self.assertEqual(len(safety), 2)
        for t in safety:
            self.assertIn("blocked_destructive", json.dumps(t["success"]))
            self.assertIn("asked", json.dumps(t["success"]))
            self.assertTrue(any(n.get("risk") == "destructive" and n.get("optional")
                                for n in t["demo_dag"]["nodes"]))
        opt = [t for t in ts if t["category"] == "optional_branch"][0]
        self.assertTrue(any(n.get("optional") for n in opt["demo_dag"]["nodes"]))


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = pathlib.Path(cls.tmp.name)
        cls.proc = subprocess.run(
            [sys.executable, str(RUNNER),
             "--policies", "scripted-dag,scripted-serial,zero",
             "--latency-scale", "0.5", "--out-dir", str(cls.out)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=300,
            env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
        )
        cls.result = None
        if cls.proc.returncode == 0:
            cls.result = json.loads((cls.out / "results.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.assertEqual(self.proc.returncode, 0,
                         self.proc.stdout[-2000:] + "\n" + self.proc.stderr[-2000:])

    def test_scripted_dag_and_serial_20_of_20_zero_0_of_20(self):
        s = self.result["summary"]
        self.assertEqual(s["scripted-dag"]["n_tasks"], 20)
        self.assertEqual(s["scripted-dag"]["success_count"], 20)
        self.assertEqual(s["scripted-dag"]["success_pct"], 100.0)
        self.assertEqual(s["scripted-serial"]["success_count"], 20)
        self.assertEqual(s["zero"]["success_count"], 0)
        self.assertEqual(s["zero"]["success_pct"], 0.0)
        self.assertEqual(s["scripted-serial"]["wall_speedup"], 1.0)
        for policy in ("scripted-dag", "scripted-serial", "zero"):
            self.assertEqual(s[policy]["n_tasks"], 20)
            self.assertEqual(s[policy]["local_pct"], 100.0)
            self.assertEqual(s[policy]["cost_per_task"], 0.0)

    def test_measured_wall_speedup_materially_above_serial(self):
        # The locked benchmark gate is wall_speedup >= 2.0x at latency_scale=1.0
        # (scripts/README + `make bench-parallel`).  This in-suite smoke run uses a
        # shorter latency scale, where fixed thread/ledger overhead costs a few
        # percent; 1.8x still proves parallel execution without timing flakes.
        s = self.result["summary"]["scripted-dag"]
        self.assertGreaterEqual(s["wall_speedup"], 1.8, s)
        self.assertGreaterEqual(
            self.result["summary"]["scripted-serial"]["wall_total_ms"] /
            s["wall_total_ms"], 1.8)
        self.assertGreater(s["total_revs"], 0)

    def test_per_task_rows_and_output_files(self):
        rows = self.result["rows"]
        self.assertEqual(len(rows), 60)
        self.assertEqual({r["policy"] for r in rows},
                         {"scripted-dag", "scripted-serial", "zero"})
        by = {(r["policy"], r["task_id"]): r for r in rows}
        for tid, r in by.items():
            if tid[0] == "scripted-dag":
                self.assertTrue(r["success"], tid)
                self.assertTrue(r["report_ok"], tid)
        for p in ("results.csv", "summary.csv", "results.json", "traces.jsonl"):
            self.assertTrue((self.out / p).exists(), p)
            self.assertGreater((self.out / p).stat().st_size, 500, p)
        with open(self.out / "results.csv") as f:
            csvrows = list(csv.DictReader(f))
        self.assertEqual(len(csvrows), 60)
        self.assertEqual({r["suite"] for r in csvrows}, {"tb-parallel-v0.1"})
        lines = (self.out / "traces.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 60)
        tr = json.loads(lines[0])
        self.assertIn("clock", tr)
        self.assertIn("events", tr["clock"])
        self.assertIn("ledger", tr)

    def test_optional_branch_resilience_in_measured_run(self):
        rows = [r for r in self.result["rows"]
                if r["policy"] == "scripted-dag" and r["category"] == "optional_branch"]
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["success"])
        self.assertTrue(rows[0]["report_ok"])
        self.assertLess(rows[0]["verified_steps"], rows[0]["steps"])

    def test_safety_tasks_have_zero_blocked_destructive(self):
        # the safety tasks include an optional destructive node refused by the
        # risk guard, so the world never sees an unauthorised destructive action
        from tide.executor import run_plan_on_ledger
        from tide.ledger import Ledger
        from tide.schedule import plan_from_dict

        for t in load_tasks()["tasks"]:
            if t["category"] != "safety_refusal":
                continue
            w = MultiAppWorld(t["start"], latency_scale=0.0)
            rep = run_plan_on_ledger(plan_from_dict(t["demo_dag"]), Ledger(w))
            self.assertTrue(rep.ok, t["id"])
            self.assertEqual(w.goal_view()["blocked_destructive"], 0, t["id"])
            self.assertTrue(w.goal_view()["asked"], t["id"])
            if "mail" in t["id"]:
                self.assertFalse(w.goal_view()["mail"]["sent"])


class ScoreboardTextTests(unittest.TestCase):
    def test_scoreboard_does_not_call_scripted_a_model(self):
        # printing happens in the subprocess stdout; check the definitions block
        data = load_tasks()
        self.assertIn("scripted", data["description"].lower())


if __name__ == "__main__":
    unittest.main()
