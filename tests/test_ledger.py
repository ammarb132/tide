import pathlib
import sys
import threading
import time
import unittest
import json
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.ledger import Ledger, StaleState  # noqa: E402
from tide.sim import TideSim  # noqa: E402
from tide.world import MultiAppWorld  # noqa: E402


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.led = Ledger(TideSim({"app": "browser", "page": "home"}))

    def test_initial(self):
        self.assertEqual(self.led.rev, 0)
        s = self.led.snapshot()
        self.assertEqual(s["schema"], "tide.state.v0")
        self.assertIn("tide.test", s["url"])

    def test_apply_bumps_rev_and_delta(self):
        out = self.led.apply({"op": "click", "element_id": "browser.nav.docs"}, expect_rev=0)
        self.assertTrue(out.ok and out.verified)
        self.assertEqual(self.led.rev, 1)
        d = self.led.delta(0)
        self.assertTrue(d["changed"])
        self.assertEqual(d["since"], 0)
        self.assertEqual(d["rev"], 1)
        self.assertIn("url", d["scalars"])
        self.assertIn("/docs", self.led.snapshot()["url"])
        self.assertNotIn("/docs", self.led.snapshot(0)["url"])
        self.assertNotEqual(self.led.digest(0), self.led.digest())

    def test_stale_revision_is_refused(self):
        self.led.apply({"op": "open_app", "app": "notes"})
        with self.assertRaises(StaleState):
            self.led.apply({"op": "open_app", "app": "browser"}, expect_rev=0)

    def test_delta_lists_changed_elements(self):
        self.led.apply({"op": "open_app", "app": "notes"})
        d = self.led.delta(0)
        self.assertIn("elements", d)
        self.assertTrue(d["elements"]["added"])
        self.assertTrue(d["elements"]["removed"])

    def test_invalid_action_does_not_bump_rev(self):
        out = self.led.apply({"op": "click", "element_id": "nope"})
        self.assertFalse(out.ok)
        self.assertEqual(self.led.rev, 0)
        self.assertFalse(self.led.delta(0)["changed"])
        self.assertEqual(self.led.history[-1]["ok"], False)

    def test_wait_for_wakes_on_change(self):
        def worker():
            time.sleep(0.05)
            self.led.apply({"op": "open_app", "app": "notes"})

        t = threading.Thread(target=worker)
        t.start()
        state = self.led.wait_for(lambda s: s["app"] == "notes", timeout_ms=2000)
        t.join()
        self.assertIsNotNone(state)
        self.assertEqual(state["app"], "notes")

    def test_wait_for_timeout(self):
        start = time.monotonic()
        self.assertIsNone(self.led.wait_for(lambda s: False, timeout_ms=50))
        self.assertLess(time.monotonic() - start, 1.0)

    def test_subscribe(self):
        seen = []
        self.led.subscribe(lambda s, rev: seen.append((s["app"], rev)))
        self.led.apply({"op": "open_app", "app": "notes"})
        self.assertEqual(seen, [("notes", 1)])

    def test_history_records(self):
        self.led.apply({"op": "click", "element_id": "browser.nav.docs"})
        self.assertEqual(self.led.history[-1]["effect"], "page → docs")
        self.assertTrue(self.led.history[-1]["verified"])


class LedgerV2Tests(unittest.TestCase):
    def test_causal_event_log(self):
        led = Ledger(MultiAppWorld(latency_scale=0))
        led.apply({"op": "open_app", "app": "chrome"}, actor_key="chrome",
                  cause="action:n1")
        led.ingest_event("user", "notes", "external edit", cause="external",
                         mutator=lambda w: w._apps["notes"].update(
                             {"opened": True, "note": "external edit"}))
        ev = led.events()
        self.assertEqual([e["rev"] for e in ev], [1, 2])
        self.assertEqual(ev[0]["cause"], "action:n1")
        self.assertEqual(ev[0]["schema"], "tide.event.v0")
        self.assertEqual(ev[0]["app"], "chrome")
        self.assertEqual(ev[1]["cause"], "external")
        self.assertEqual(ev[1]["source"], "user")
        self.assertEqual(ev[1]["app"], "notes")
        # causal chain: the next event's before_hash is the prior after_hash
        self.assertEqual(ev[1]["before_hash"], ev[0]["after_hash"])
        self.assertNotEqual(ev[1]["before_hash"], ev[1]["after_hash"])
        self.assertEqual(len(led.events(since_rev=1)), 1)

    def test_events_are_isolated_copies(self):
        led = Ledger(MultiAppWorld(latency_scale=0))
        led.apply({"op": "open_app", "app": "chrome"}, actor_key="chrome")
        ev = led.events()
        ev[0]["rev"] = 99
        self.assertEqual(led.events()[0]["rev"], 1)

    def test_ingest_event_wakes_wait_for_event_and_invalidates_key_rev(self):
        world = MultiAppWorld(latency_scale=0)
        led = Ledger(world)
        led.apply({"op": "open_app", "app": "notes"}, actor_key="notes")
        kr = led.key_rev("notes")
        got = {}

        def waiter():
            got["ev"] = led.wait_for_event(
                lambda e: e.get("cause") == "external", timeout_ms=2000)

        t = threading.Thread(target=waiter)
        t.start()
        time.sleep(0.05)
        led.ingest_event("user", "notes", "typed in notes", cause="external",
                         mutator=lambda w: setattr(w, "asked", True))
        t.join()
        self.assertIsNotNone(got.get("ev"))
        self.assertEqual(got["ev"]["app"], "notes")
        self.assertGreater(led.key_rev("notes"), kr)
        with self.assertRaises(StaleState):
            led.apply({"op": "click", "element_id": "notes.body"},
                      actor_key="notes", expect_key_rev=kr)

    def test_parallel_commits_on_different_keys_do_not_conflict(self):
        world = MultiAppWorld(latency_scale=0)
        led = Ledger(world)
        barrier = threading.Barrier(2)
        errors, outs = [], []

        def go(app):
            try:
                barrier.wait(timeout=2)
                outs.append(led.apply({"op": "open_app", "app": app},
                                      actor_key=app, expect_key_rev=0))
            except Exception as e:  # pragma: no cover
                errors.append(e)

        threads = [threading.Thread(target=go, args=(a,)) for a in ("chrome", "notes")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(outs), 2)
        self.assertTrue(all(o.ok for o in outs))
        self.assertEqual(led.rev, 2)
        self.assertGreater(led.key_rev("chrome"), 0)
        self.assertGreater(led.key_rev("notes"), 0)
        self.assertEqual(len(led.events()), 2)

    def test_unrelated_key_rev_is_not_bumped(self):
        led = Ledger(MultiAppWorld(latency_scale=0))
        led.apply({"op": "open_app", "app": "chrome"}, actor_key="chrome")
        self.assertEqual(led.key_rev("notes"), 0)
        self.assertGreater(led.key_rev("chrome"), 0)

    def test_unsubscribe(self):
        led = Ledger(TideSim({"app": "browser", "page": "home"}))
        seen, evs = [], []
        unsub = led.subscribe(lambda s, r: seen.append(r))
        led.apply({"op": "click", "element_id": "browser.nav.docs"})
        unsub()
        led.apply({"op": "click", "element_id": "browser.nav.pricing"})
        self.assertEqual(seen, [1])

        unsub2 = led.subscribe_events(lambda e: evs.append(e["rev"]))
        led.apply({"op": "open_app", "app": "notes"})
        unsub2()
        led.apply({"op": "open_app", "app": "browser"})
        self.assertEqual(evs, [led.rev - 1])

    def test_export_events_jsonl(self):
        led = Ledger(MultiAppWorld(latency_scale=0))
        led.apply({"op": "open_app", "app": "chrome"}, actor_key="chrome",
                  cause="action:n1")
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "events.jsonl"
            n = led.export_events_jsonl(p)
            rows = [json.loads(x) for x in p.read_text().splitlines()]
            self.assertEqual(n, len(rows))
            self.assertEqual(rows[0]["cause"], "action:n1")
            self.assertEqual(rows[0]["schema"], "tide.event.v0")

    def test_delta_window_diffs(self):
        led = Ledger(MultiAppWorld({"chrome": {"opened": True},
                                    "notes": {"opened": True}}, latency_scale=0))
        led.apply({"op": "set_window", "where": "left"}, actor_key="chrome")
        d = led.delta(0)
        self.assertEqual(d["schema"], "tide.delta.v0")
        self.assertTrue(d["changed"])
        self.assertIn("windows", d)
        self.assertIn("w-chrome", d["windows"]["changed"])

    def test_noop_does_not_bump_or_notify(self):
        led = Ledger(MultiAppWorld({"notes": {"opened": True}}, latency_scale=0))
        seen = []
        led.subscribe(lambda s, r: seen.append(r))
        led.subscribe_events(lambda e: seen.append(("e", e["rev"])))
        out1 = led.apply({"op": "click", "element_id": "notes.body"}, actor_key="notes")
        self.assertTrue(out1.ok)
        rev = led.rev
        n_events = len(led.events())
        seen_before = list(seen)
        out2 = led.apply({"op": "click", "element_id": "notes.body"}, actor_key="notes")
        self.assertTrue(out2.ok)
        self.assertEqual(led.rev, rev)
        self.assertEqual(len(led.events()), n_events)
        self.assertEqual(seen, seen_before)

    def test_wait_for_event_timeout(self):
        led = Ledger(MultiAppWorld(latency_scale=0))
        start = time.monotonic()
        self.assertIsNone(led.wait_for_event(lambda e: False, timeout_ms=50))
        self.assertLess(time.monotonic() - start, 1.0)


if __name__ == "__main__":
    unittest.main()
