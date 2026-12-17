import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.policies import ScriptedPolicy, scripted_for, zero_policy  # noqa: E402
from tide.runner import run_task, summarize  # noqa: E402
from tide.tasks import goal_ok, load_tasks  # noqa: E402


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = load_tasks(ROOT / "bench" / "tasks.json")

    def test_seed_suite_loaded(self):
        self.assertEqual(len(self.tasks), 8)
        self.assertEqual(len({t.id for t in self.tasks}), 8)

    def test_scripted_plans_pass(self):
        traces = [run_task(t, scripted_for(t)) for t in self.tasks]
        s = summarize(traces)
        self.assertEqual(s["success"], s["n"], [t["task_id"] for t in traces if not t["success"]])
        self.assertTrue(all(s.get("verified") for tr in traces for s in tr["steps"]))

    def test_zero_policy_fails(self):
        traces = [run_task(t, zero_policy) for t in self.tasks]
        self.assertEqual(summarize(traces)["success"], 0)

    def test_invalid_action_stops_run(self):
        t = self.tasks[0]
        tr = run_task(t, lambda state, task: {"op": "teleport"})
        self.assertFalse(tr["success"])
        self.assertEqual(tr["stopped"], "invalid_action")
        self.assertIn("unknown op", tr["steps"][0]["error"])

    def test_policy_sees_plain_dict_state(self):
        seen = []

        def p(state, task):
            seen.append((state, task))
            return {"op": "done"}

        run_task(self.tasks[0], p)
        state, task = seen[0]
        self.assertEqual(state["schema"], "tide.state.v0")
        self.assertIn("elements", state)
        self.assertIsInstance(state["elements"], list)
        self.assertEqual(task["id"], self.tasks[0].id)

    def test_run_is_deterministic(self):
        t = self.tasks[1]
        a = run_task(t, scripted_for(t))
        b = run_task(t, scripted_for(t))
        self.assertEqual(a["success"], b["success"])
        self.assertEqual([s["state_hash"] for s in a["steps"]], [s["state_hash"] for s in b["steps"]])

    def test_scripted_policy_runs_out(self):
        p = ScriptedPolicy([])
        tr = run_task(self.tasks[0], p)
        self.assertFalse(tr["success"])
        self.assertEqual(tr["stopped"], "done")

    def test_goal_language(self):
        v = {"app": "notes", "note": "hello world", "placement": {"browser": "left"}, "n": 3}
        self.assertTrue(goal_ok({"eq": ["app", "notes"]}, v))
        self.assertTrue(goal_ok({"contains": ["note", "world"]}, v))
        self.assertTrue(goal_ok({"all": [{"eq": ["app", "notes"]}, {"gt": ["n", 2]}]}, v))
        self.assertTrue(goal_ok({"eq": ["placement.browser", "left"]}, v))
        self.assertTrue(goal_ok({"not": {"eq": ["app", "safari"]}}, v))
        self.assertFalse(goal_ok({"any": [{"eq": ["app", "x"]}, {"lt": ["n", 1]}]}, v))

    def test_heuristic_is_not_an_oracle(self):
        from tide.policies import simple_heuristic

        traces = [run_task(t, simple_heuristic) for t in self.tasks]
        # It exists to be a baseline; it must not trivially pass the whole suite.
        self.assertLess(summarize(traces)["success"], len(self.tasks))


if __name__ == "__main__":
    unittest.main()
