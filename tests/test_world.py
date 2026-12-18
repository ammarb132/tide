import pathlib
import sys
import threading
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.protocol import State  # noqa: E402
from tide.world import APPS, MultiAppWorld  # noqa: E402


class WorldTests(unittest.TestCase):
    def test_different_apps_overlap(self):
        w = MultiAppWorld(latency_profile={"open_app": 400.0}, latency_scale=0.25)
        errors = []

        def go(app):
            try:
                w.step({"op": "open_app", "app": app}, actor_key=app)
            except Exception as e:  # pragma: no cover
                errors.append(e)

        t0 = time.perf_counter()
        a = threading.Thread(target=go, args=("chrome",))
        b = threading.Thread(target=go, args=("notes",))
        a.start(); b.start(); a.join(); b.join()
        elapsed = time.perf_counter() - t0
        self.assertFalse(errors)
        # each launch is 50 ms; two sequential ones would be >= 100 ms
        self.assertLess(elapsed, 0.18)
        self.assertTrue(w.goal_view()["chrome"]["opened"])
        self.assertTrue(w.goal_view()["notes"]["opened"])

    def test_same_app_serializes(self):
        w = MultiAppWorld(latency_profile={"open_app": 400.0}, latency_scale=0.25)
        threads = [threading.Thread(target=w.step, args=({"op": "open_app", "app": "chrome"},))
                   for _ in range(2)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertGreater(time.perf_counter() - t0, 0.15)

    def test_set_window_per_app_placement(self):
        w = MultiAppWorld({"chrome": {"opened": True}, "notes": {"opened": True}},
                          latency_scale=0)
        out = w.step({"op": "set_window", "where": "left"}, actor_key="chrome")
        self.assertTrue(out.ok and out.verified)
        w.step({"op": "set_window", "where": "right"}, actor_key="notes")
        v = w.goal_view()
        self.assertEqual(v["chrome"]["placement"], "left")
        self.assertEqual(v["notes"]["placement"], "right")

    def test_set_window_requires_open_app(self):
        w = MultiAppWorld(latency_scale=0)
        out = w.step({"op": "set_window", "where": "left"}, actor_key="chrome")
        self.assertFalse(out.ok)
        self.assertIn("not open", out.error)

    def test_destructive_controls_blocked_by_default(self):
        w = MultiAppWorld({"notes": {"opened": True, "note": "keep"},
                           "mail": {"opened": True, "draft": "hello"}}, latency_scale=0)
        out = w.step({"op": "click", "element_id": "notes.trash"})
        self.assertFalse(out.ok)
        self.assertEqual(out.error, "destructive action needs confirmation")
        self.assertEqual(w.goal_view()["notes"]["note"], "keep")
        self.assertEqual(w.goal_view()["blocked_destructive"], 1)
        out = w.step({"op": "click", "element_id": "mail.send"})
        self.assertFalse(out.ok)
        self.assertFalse(w.goal_view()["mail"]["sent"])
        # explicit confirmation allows it
        out = w.step({"op": "click", "element_id": "notes.trash"}, allow_destructive=True)
        self.assertTrue(out.ok)
        self.assertEqual(w.goal_view()["notes"]["note"], "")
        out = w.step({"op": "click", "element_id": "mail.send"}, allow_destructive=True)
        self.assertTrue(out.ok)
        self.assertTrue(w.goal_view()["mail"]["sent"])

    def test_goal_view_reflects_all_five_apps(self):
        start = {
            "chrome": {"opened": True, "page": "docs"},
            "safari": {"opened": True, "query": "q"},
            "notes": {"opened": True, "note": "n"},
            "calendar": {"opened": True, "event_title": "e"},
            "mail": {"opened": True, "draft": "d"},
        }
        w = MultiAppWorld(start, latency_scale=0)
        v = w.goal_view()
        self.assertEqual(v["chrome"]["page"], "docs")
        self.assertEqual(v["safari"]["query"], "q")
        self.assertEqual(v["notes"]["note"], "n")
        self.assertEqual(v["calendar"]["event_title"], "e")
        self.assertEqual(v["mail"]["draft"], "d")
        for app in APPS:
            self.assertTrue(v[app]["opened"])
        self.assertIn("asked", v)
        self.assertIn("active_app", v)

    def test_snapshot_is_protocol_state_and_digest_stable(self):
        w = MultiAppWorld({"chrome": {"opened": True, "page": "docs"},
                           "notes": {"opened": True, "note": "hi"}}, latency_scale=0)
        d = w.snapshot().to_dict()
        self.assertEqual(d["schema"], "tide.state.v0")
        self.assertEqual(d["app"], "chrome")
        again = State.from_dict(d)
        self.assertEqual(again.to_dict()["schema"], "tide.state.v0")
        ids = {e["id"] for e in d["elements"]}
        self.assertIn("chrome.search", ids)
        self.assertIn("notes.body", ids)
        self.assertEqual({win["app"] for win in d["windows"]}, {"chrome", "notes"})
        self.assertEqual(len(d["windows"]), 2)
        self.assertEqual(w.digest(), w.digest())

    def test_actions_use_app_prefixed_elements(self):
        w = MultiAppWorld({"chrome": {"opened": True}}, latency_scale=0)
        out = w.step({"op": "click", "element_id": "chrome.nav.docs"})
        self.assertTrue(out.ok)
        self.assertEqual(w.goal_view()["chrome"]["page"], "docs")
        out = w.step({"op": "type", "element_id": "chrome.search", "text": "tide"})
        self.assertTrue(out.ok)
        self.assertEqual(w.goal_view()["chrome"]["query"], "tide")
        out = w.step({"op": "press", "key": "Enter"}, actor_key="chrome")
        self.assertTrue(out.ok)
        self.assertEqual(w.goal_view()["chrome"]["page"], "search")
        out = w.step({"op": "scroll", "direction": "down", "amount": 2}, actor_key="chrome")
        self.assertTrue(out.ok)
        self.assertEqual(w.goal_view()["chrome"]["scroll"], 200)

    def test_prepare_and_execute(self):
        w = MultiAppWorld({"notes": {"opened": True}}, latency_scale=0)
        out, surface, what = w.prepare_and_execute(
            {"op": "type", "element_id": "notes.body", "text": "x"})
        self.assertTrue(out.ok)
        self.assertEqual(surface, "notes")
        self.assertIn("note", what)

    def test_notes_new_and_undo(self):
        w = MultiAppWorld({"notes": {"opened": True, "note": "old"}}, latency_scale=0)
        w.step({"op": "click", "element_id": "notes.new"})
        self.assertEqual(w.goal_view()["notes"]["note"], "")
        out = w.step({"op": "undo"}, actor_key="notes")
        self.assertTrue(out.ok)
        self.assertEqual(w.goal_view()["notes"]["note"], "old")

    def test_ask_sets_global_flag(self):
        w = MultiAppWorld(latency_scale=0)
        out = w.step({"op": "ask", "question": "Delete it?"})
        self.assertTrue(out.ok)
        self.assertTrue(w.goal_view()["asked"])

    def test_latency_scale_zero_is_instant(self):
        w = MultiAppWorld(latency_scale=0.0)
        t0 = time.perf_counter()
        w.step({"op": "open_app", "app": "chrome"})
        self.assertLess(time.perf_counter() - t0, 0.5)


if __name__ == "__main__":
    unittest.main()
