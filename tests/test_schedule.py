import pathlib
import sys
import threading
import time
import unittest
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.schedule import Node, run_plan, validate_plan  # noqa: E402


@dataclass
class Out:
    ok: bool = True
    verified: bool = True
    effect: str = ""
    error: str | None = None


def ok(action):
    return Out(effect="did " + action.get("op", "?"))


class ValidateTests(unittest.TestCase):
    def test_valid(self):
        p = [Node("a", {"op": "done"}), Node("b", {"op": "done"}, deps=("a",))]
        self.assertEqual(validate_plan(p), [])

    def test_unknown_dep_and_cycle(self):
        self.assertTrue(validate_plan([Node("a", {"op": "done"}, deps=("zz",))]))
        self.assertTrue(validate_plan([Node("a", {"op": "done"}, deps=("b",)),
                                       Node("b", {"op": "done"}, deps=("a",))]))
        self.assertTrue(validate_plan([Node("a", {"op": "done"}), Node("a", {"op": "done"})]))


class ScheduleTests(unittest.TestCase):
    def test_independent_nodes_run_concurrently(self):
        n = 3
        barrier = threading.Barrier(n)

        def ex(action):
            # all three must be in flight at the same time to pass
            barrier.wait(timeout=5)
            return ok(action)

        plan = [Node(str(i), {"op": "click", "element_id": str(i)}) for i in range(n)]
        rep = run_plan(plan, ex, max_parallel=8)
        self.assertTrue(rep.ok, [r.to_dict() for r in rep.results.values()])
        self.assertGreater(rep.serial_ms, 0)

    def test_dependencies_are_ordered(self):
        order = []

        def ex(a):
            order.append(a["op"])
            return ok(a)

        plan = [Node("a", {"op": "one"}), Node("b", {"op": "two"}, deps=("a",)),
                Node("c", {"op": "three"}, deps=("b",))]
        rep = run_plan(plan, ex)
        self.assertTrue(rep.ok)
        self.assertEqual(order, ["one", "two", "three"])
        self.assertEqual(rep.results["c"].status, "ok")

    def test_failure_skips_dependents_only(self):
        def ex(a):
            if a["op"] == "boom":
                return Out(ok=False, verified=False, error="boom")
            return ok(a)

        plan = [Node("a", {"op": "boom"}), Node("b", {"op": "next"}, deps=("a",)),
                Node("c", {"op": "independent"})]
        rep = run_plan(plan, ex)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.results["a"].status, "error")
        self.assertEqual(rep.results["b"].status, "skipped")
        self.assertEqual(rep.results["c"].status, "ok")

    def test_optional_failure_does_not_fail_plan(self):
        def ex(a):
            return Out(ok=a["op"] != "bad", verified=a["op"] != "bad")

        plan = [Node("a", {"op": "bad"}, optional=True), Node("b", {"op": "good"})]
        rep = run_plan(plan, ex)
        self.assertTrue(rep.ok)
        self.assertEqual(rep.results["a"].status, "error")

    def test_same_key_never_runs_concurrently(self):
        lock = threading.Lock()
        active = {"app": 0}
        peak = {"app": 0}

        def ex(a):
            with lock:
                active["app"] += 1
                peak["app"] = max(peak["app"], active["app"])
            time.sleep(0.03)
            with lock:
                active["app"] -= 1
            return ok(a)

        plan = [Node(str(i), {"op": "click", "element_id": str(i)}, key="app") for i in range(3)]
        rep = run_plan(plan, ex, max_parallel=8)
        self.assertTrue(rep.ok)
        self.assertEqual(peak["app"], 1)

    def test_different_keys_can_overlap(self):
        barrier = threading.Barrier(2)

        def ex(a):
            barrier.wait(timeout=5)
            return ok(a)

        plan = [Node("a", {"op": "x"}, key="chrome"), Node("b", {"op": "y"}, key="notes")]
        rep = run_plan(plan, ex, max_parallel=2)
        self.assertTrue(rep.ok)

    def test_cancel_stops_new_nodes(self):
        flag = threading.Event()

        def ex(a):
            if a["op"] == "first":
                flag.set()
            return ok(a)

        plan = [Node("a", {"op": "first"}), Node("b", {"op": "second"}, deps=("a",)),
                Node("c", {"op": "third"}, deps=("b",))]
        rep = run_plan(plan, ex, is_cancelled=flag.is_set)
        self.assertTrue(rep.cancelled)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.results["a"].status, "ok")
        self.assertEqual(rep.results["b"].status, "cancelled")

    def test_invalid_plan_raises(self):
        with self.assertRaises(ValueError):
            run_plan([Node("a", {"op": "done"}, deps=("nope",))], ok)


class TimelineTests(unittest.TestCase):
    def test_marks_and_phase_summary(self):
        from tide.timeline import Clock

        c = Clock()
        c.mark("speech_end")
        with c.phase("inference"):
            time.sleep(0.005)
        c.mark("dispatch")
        c.mark("verified")
        s = c.summary()
        self.assertIn("inference", s["phases_ms"])
        self.assertGreater(s["phases_ms"]["inference"], 0)
        self.assertIsNotNone(c.elapsed("speech_end", "verified"))
        self.assertGreaterEqual(c.elapsed("speech_end", "verified"), 0)

    def test_jsonl_and_empty(self):
        import json
        import tempfile

        from tide.timeline import Clock

        c = Clock()
        c.mark("a", x=1)
        c.mark("b")
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "t.jsonl"
            c.to_jsonl(p, append=False)
            rows = [json.loads(x) for x in p.read_text().splitlines()]
            self.assertEqual(rows[-1]["name"], "b")
            self.assertEqual(rows[0]["x"], 1)
        self.assertEqual(Clock().summary()["marks"], 0)


if __name__ == "__main__":
    unittest.main()
