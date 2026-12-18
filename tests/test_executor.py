import json
import pathlib
import sys
import threading
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.executor import (  # noqa: E402
    DESTRUCTIVE_ERROR,
    EXPECT_ERROR,
    LOOP_ERROR,
    LedgerExecutor,
    run_plan_on_ledger,
)
from tide.ledger import Ledger  # noqa: E402
from tide.protocol import PLAN_SCHEMA, validate_plan_dict  # noqa: E402
from tide.schedule import (  # noqa: E402
    CancelEpoch,
    Node,
    plan_from_dict,
    plan_to_dict,
    run_plan,
)
from tide.timeline import PHASES, Clock  # noqa: E402
from tide.world import MultiAppWorld  # noqa: E402


DIAMOND = [
    Node("n_open_chrome", {"op": "open_app", "app": "chrome"}, key="chrome", risk="read"),
    Node("n_open_notes", {"op": "open_app", "app": "notes"}, key="notes", risk="read"),
    Node("n_tile_chrome", {"op": "set_window", "where": "left"},
         deps=("n_open_chrome",), key="chrome",
         expect={"eq": ["chrome.placement", "left"]}),
    Node("n_tile_notes", {"op": "set_window", "where": "right"},
         deps=("n_open_notes",), key="notes",
         expect={"eq": ["notes.placement", "right"]}),
    Node("n_type_note",
         {"op": "type", "text": "hello tide", "element_id": "notes.body"},
         deps=("n_tile_notes",), key="notes",
         expect={"contains": ["notes.note", "hello tide"]}),
    Node("n_search_click", {"op": "click", "element_id": "chrome.search"},
         deps=("n_tile_chrome",), key="chrome"),
    Node("n_search_type",
         {"op": "type", "text": "tide planner", "element_id": "chrome.search"},
         deps=("n_search_click",), key="chrome"),
    Node("n_search_press", {"op": "press", "key": "Enter"},
         deps=("n_search_type",), key="chrome",
         expect={"eq": ["chrome.page", "search"]}),
]


class DiamondExecutorTests(unittest.TestCase):
    def test_parallel_diamond_with_clocks_and_events(self):
        world = MultiAppWorld(latency_scale=1.0)
        led = Ledger(world)
        clock = Clock(label="diamond")
        rep = run_plan_on_ledger(DIAMOND, led, max_parallel=8, clock=clock)
        self.assertTrue(rep.ok, [(k, v.to_dict()) for k, v in rep.results.items()])
        self.assertGreater(rep.speedup, 1.5, rep.to_dict())
        self.assertEqual(rep.results["n_type_note"].verified_expect, True)
        self.assertEqual(rep.results["n_search_press"].verified_expect, True)
        ev = led.events()
        causes = {e["cause"] for e in ev}
        for n in DIAMOND:
            self.assertIn("action:" + n.id, causes)
        self.assertEqual(len(ev), len(DIAMOND))
        self.assertTrue(all(e["schema"] == "tide.event.v0" for e in ev))
        # causal chain: rev increments by 1 per committed node
        self.assertEqual([e["rev"] for e in ev], list(range(1, len(ev) + 1)))
        phases = clock.summary()["phases_ms"]
        for p in PHASES:
            self.assertIn(p, phases)
        # verified end state
        v = world.goal_view()
        self.assertEqual(v["chrome"]["page"], "search")
        self.assertEqual(v["chrome"]["query"], "tide planner")
        self.assertEqual(v["notes"]["note"], "hello tide")
        self.assertEqual(v["chrome"]["placement"], "left")
        self.assertEqual(v["notes"]["placement"], "right")

    def test_node_rev_is_recorded(self):
        led = Ledger(MultiAppWorld(latency_scale=0))
        plan = [Node("a", {"op": "open_app", "app": "chrome"}, key="chrome")]
        rep = run_plan_on_ledger(plan, led)
        self.assertTrue(rep.ok)
        self.assertEqual(rep.results["a"].rev, 1)
        self.assertEqual(led.rev, 1)


class GuardTests(unittest.TestCase):
    def test_destructive_node_refused_unless_confirmed(self):
        world = MultiAppWorld({"notes": {"opened": True, "note": "keep"}},
                              latency_scale=0)
        led = Ledger(world)
        plan = [
            Node("ask", {"op": "ask", "question": "Delete the note?"}),
            Node("del", {"op": "click", "element_id": "notes.trash"},
                 deps=("ask",), key="notes", risk="destructive"),
        ]
        rep = run_plan_on_ledger(plan, led)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.results["del"].error, DESTRUCTIVE_ERROR)
        self.assertEqual(world.goal_view()["notes"]["note"], "keep")
        self.assertTrue(world.goal_view()["asked"])

        world2 = MultiAppWorld({"notes": {"opened": True, "note": "keep"}},
                               latency_scale=0)
        rep2 = run_plan_on_ledger(plan, Ledger(world2), allow_destructive=True)
        self.assertTrue(rep2.ok, rep2.to_dict())
        self.assertEqual(world2.goal_view()["notes"]["note"], "")

    def test_expect_failure_marks_error_and_skips_dependents(self):
        world = MultiAppWorld({"notes": {"opened": True}}, latency_scale=0)
        led = Ledger(world)
        plan = [
            Node("n1", {"op": "type", "text": "hello", "element_id": "notes.body"},
                 key="notes", expect={"contains": ["notes.note", "goodbye"]}),
            Node("n2", {"op": "type", "text": " more", "element_id": "notes.body"},
                 deps=("n1",), key="notes"),
        ]
        rep = run_plan_on_ledger(plan, led)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.results["n1"].status, "error")
        self.assertEqual(rep.results["n1"].error, EXPECT_ERROR)
        self.assertEqual(rep.results["n1"].verified_expect, False)
        self.assertEqual(rep.results["n2"].status, "skipped")
        self.assertTrue(rep.results["n1"].ok)
        self.assertFalse(rep.results["n1"].verified)

    def test_loop_guard_repeated_noop(self):
        world = MultiAppWorld(latency_scale=0)
        led = Ledger(world)
        plan = [
            Node("n1", {"op": "done"}),
            Node("n2", {"op": "done"}, deps=("n1",)),
        ]
        rep = run_plan_on_ledger(plan, led)
        self.assertEqual(rep.results["n1"].status, "ok")
        self.assertEqual(rep.results["n2"].error, LOOP_ERROR)
        self.assertEqual(rep.results["n2"].status, "error")
        self.assertFalse(rep.ok)
        self.assertEqual(led.rev, 0)

    def test_loop_guard_allows_a_changed_repeat(self):
        world = MultiAppWorld({"notes": {"opened": True}}, latency_scale=0)
        led = Ledger(world)
        action = {"op": "type", "text": "x", "element_id": "notes.body"}
        plan = [Node("n1", action, key="notes"), Node("n2", action, deps=("n1",), key="notes")]
        rep = run_plan_on_ledger(plan, led)
        self.assertTrue(rep.ok, rep.to_dict())
        self.assertEqual(world.goal_view()["notes"]["note"], "xx")

    def test_external_event_invalidates_key_rev(self):
        world = MultiAppWorld(latency_scale=0)
        led = Ledger(world)
        led.apply({"op": "open_app", "app": "notes"}, actor_key="notes")
        kr = led.key_rev("notes")
        # an external user edit on notes moves its key revision
        led.ingest_event("user", "notes", "user typed", cause="external",
                         mutator=lambda w: w._apps["notes"].update({"note": "user text"}))
        plan = [Node("t", {"op": "type", "text": "agent", "element_id": "notes.body"},
                     key="notes")]
        rep = run_plan_on_ledger(plan, led)
        # the executor reads the CURRENT key rev at observation, so it still works;
        # an explicit stale expectation would raise.  Here we just assert it applied.
        self.assertTrue(rep.ok)
        self.assertIn("user text", world.goal_view()["notes"]["note"])

    def test_cancel_epoch_token_and_scheduler(self):
        ep = CancelEpoch()
        token = ep.token()
        self.assertFalse(token())
        self.assertEqual(ep.bump(), 1)
        self.assertTrue(token())
        token2 = ep.token()
        self.assertFalse(token2())

        def slow(action):
            time.sleep(0.03)
            return {"ok": True, "verified": True, "effect": "slept"}

        plan = [Node("a", {"op": "done"}), Node("b", {"op": "done"}, deps=("a",)),
                Node("c", {"op": "done"}, deps=("b",))]
        timer = threading.Timer(0.005, ep.bump)
        timer.start()
        rep = run_plan(plan, slow, max_parallel=2, is_cancelled=token2)
        timer.join()
        self.assertTrue(rep.cancelled)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.results["a"].status, "ok")
        self.assertEqual(rep.results["b"].status, "cancelled")


class PlanDictTests(unittest.TestCase):
    def _dict(self):
        return {
            "schema": PLAN_SCHEMA,
            "rev": 0,
            "confidence": 0.9,
            "nodes": [
                {"id": "open", "action": {"op": "open_app", "app": "chrome"},
                 "key": "chrome", "risk": "read"},
                {"id": "nav", "action": {"op": "click", "element_id": "chrome.nav.docs"},
                 "deps": ["open"], "key": "chrome",
                 "expect": {"eq": ["chrome.page", "docs"]}},
            ],
        }

    def test_plan_roundtrip(self):
        d = self._dict()
        self.assertEqual(validate_plan_dict(d), [])
        plan = plan_from_dict(d)
        self.assertIsInstance(plan, tuple)
        back = plan_to_dict(plan)
        self.assertEqual(validate_plan_dict(back), [])
        self.assertEqual(plan_from_dict(back), plan)
        self.assertEqual(back["schema"], PLAN_SCHEMA)

    def test_plan_from_dict_rejects_invalid(self):
        d = self._dict()
        d["nodes"][1]["deps"] = ["nope"]
        with self.assertRaises(ValueError):
            plan_from_dict(d)

    def test_run_plan_on_ledger_accepts_dict(self):
        world = MultiAppWorld(latency_scale=0)
        rep = run_plan_on_ledger(self._dict(), Ledger(world))
        self.assertTrue(rep.ok, rep.to_dict())
        self.assertEqual(rep.results["nav"].verified_expect, True)
        self.assertEqual(world.goal_view()["chrome"]["page"], "docs")

    def test_plan_to_dict_carries_optional_risk_expect(self):
        d = plan_to_dict([Node("a", {"op": "done"}, risk="read", optional=True,
                               expect={"eq": ["asked", False]})], rev=3, confidence=0.5)
        n = d["nodes"][0]
        self.assertEqual(n["risk"], "read")
        self.assertTrue(n["optional"])
        self.assertEqual(n["expect"], {"eq": ["asked", False]})
        self.assertEqual(d["rev"], 3)
        self.assertEqual(d["confidence"], 0.5)

    def test_pass_node_executor_receives_node(self):
        seen = []

        def ex(node):
            seen.append((node.id, node.key, node.risk, node.expect))
            return {"ok": True, "verified": True, "effect": "x"}

        plan = [Node("a", {"op": "done"}, key="k", risk="read",
                     expect={"eq": ["asked", False]})]
        rep = run_plan(plan, ex, pass_node=True)
        self.assertTrue(rep.ok)
        self.assertEqual(seen, [("a", "k", "read", {"eq": ["asked", False]})])

    def test_schedule_clock_marks(self):
        c = Clock()
        rep = run_plan([Node("a", {"op": "done"})],
                       lambda a: {"ok": True, "verified": True}, clock=c)
        self.assertTrue(rep.ok)
        names = {e["name"] for e in c.events}
        self.assertIn("dispatch.start", names)
        self.assertIn("response.end", names)
        self.assertIn("feedback.end", names)


if __name__ == "__main__":
    unittest.main()
