import copy
import pathlib
import sys
import threading
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.ledger import Ledger, StaleState  # noqa: E402
from tide.observer import MacObserver, SnapshotTracker, mac_observer_available  # noqa: E402
from tide.protocol import state_digest  # noqa: E402


def snap(app="notes", url=None, elements=None, title="Notes"):
    return {
        "schema": "tide.state.v0", "ts": 0.0, "app": app, "bundle": "",
        "window": None, "url": url, "title": title, "scroll": 0,
        "focused_id": None, "elements": elements or [], "windows": [], "history": [],
    }


S1 = snap(elements=[{"id": "e1", "role": "textbox", "label": "A", "enabled": True}])
S2 = snap(url="https://example.test/docs",
          elements=[{"id": "e1", "role": "textbox", "label": "A", "enabled": True},
                    {"id": "e2", "role": "link", "label": "Docs", "enabled": True}])
S3 = copy.deepcopy(S2)
S3["app"] = "mail"
S3["title"] = "Mail"


class TrackerTests(unittest.TestCase):
    def test_baseline_then_dedupe_then_change(self):
        seen = []
        t = SnapshotTracker(on_change=seen.append, clock=lambda: 12.5)
        e1 = t.feed(S1, source="ax")
        self.assertIsNotNone(e1)
        self.assertEqual(e1["what"], "baseline")
        self.assertEqual(e1["source"], "ax")
        self.assertEqual(e1["before_hash"], "")
        self.assertEqual(e1["after_hash"], state_digest(S1))
        self.assertEqual(e1["t_ms"], 12500)
        self.assertEqual(e1["delta"]["initial"], True)

        self.assertIsNone(t.feed(copy.deepcopy(S1), source="poll"))
        self.assertEqual((t.snapshots, t.events), (2, 1))

        e2 = t.feed(S2, source="ax")
        self.assertIsNotNone(e2)
        self.assertEqual(e2["before_hash"], e1["after_hash"])
        self.assertEqual(e2["after_hash"], state_digest(S2))
        parts = e2["what"].split("+")
        self.assertIn("url", parts)
        self.assertIn("elements", parts)
        self.assertEqual(len(seen), 2)
        self.assertEqual(t.state, S2)

        e3 = t.feed(S3, source="workspace")
        self.assertEqual(e3["what"], "app+title")
        self.assertEqual(len(t.history), 3)
        self.assertNotEqual(e3["after_hash"], e2["after_hash"])

    def test_feed_does_not_alias_input(self):
        t = SnapshotTracker()
        s = copy.deepcopy(S1)
        t.feed(s)
        s["app"] = "changed-by-caller"
        self.assertEqual(t.state["app"], "notes")

    def test_feed_rejects_non_dict(self):
        with self.assertRaises(TypeError):
            SnapshotTracker().feed(object())


class IngestSnapshotTests(unittest.TestCase):
    def test_ingest_snapshot_creates_revision_and_event(self):
        led = Ledger()
        ev = led.ingest_snapshot(S1, source="ax", what="baseline")
        self.assertEqual(led.rev, 1)
        self.assertEqual(ev.rev, 1)
        self.assertEqual(ev.source, "ax")
        self.assertEqual(ev.app, "notes")
        self.assertEqual(ev.what, "baseline")
        self.assertEqual(ev.cause, "external")
        self.assertEqual(ev.before_hash, state_digest(led.snapshot(0)))
        self.assertEqual(ev.after_hash, state_digest(S1))
        self.assertEqual(led.snapshot()["app"], "notes")
        self.assertEqual(led.key_rev("notes"), 1)
        self.assertTrue(led.delta(0)["changed"])
        self.assertEqual(led.events(0)[-1]["rev"], 1)
        led.ingest_snapshot(S2)
        self.assertIn("url", led.delta(1).get("scalars", {}))

    def test_unchanged_snapshot_is_not_a_revision(self):
        led = Ledger()
        led.ingest_snapshot(S1)
        self.assertIsNone(led.ingest_snapshot(copy.deepcopy(S1)))
        self.assertEqual(led.rev, 1)

    def test_change_bumps_rev_and_hash_chain(self):
        led = Ledger()
        a = led.ingest_snapshot(S1)
        b = led.ingest_snapshot(S2)
        self.assertEqual(led.rev, 2)
        self.assertEqual(b.before_hash, a.after_hash)
        self.assertEqual(b.after_hash, state_digest(S2))
        with self.assertRaises(StaleState):
            led._check_expected(0, None, None, "notes")  # planning against old rev

    def test_wait_for_observes_snapshot_revision(self):
        led = Ledger()
        led.ingest_snapshot(S1)

        def writer():
            time.sleep(0.05)
            led.ingest_snapshot(S2)

        th = threading.Thread(target=writer)
        th.start()
        got = led.wait_for(lambda s: s.get("url") == "https://example.test/docs",
                           timeout_ms=2000)
        th.join()
        self.assertIsNotNone(got)
        self.assertEqual(led.rev, 2)

    def test_subscribers_and_event_listeners(self):
        led = Ledger()
        states, events = [], []
        led.subscribe(lambda s, rev: states.append((s["app"], rev)))
        led.subscribe_events(events.append)
        led.ingest_snapshot(S1, source="ax", what="baseline")
        led.ingest_snapshot(S3, source="workspace", what="app+title")
        self.assertEqual(states, [("notes", 1), ("mail", 2)])
        self.assertEqual([e["what"] for e in events], ["baseline", "app+title"])
        self.assertEqual(events[-1]["cause"], "external")
        self.assertEqual(events[-1]["source"], "workspace")

    def test_bad_snapshot_type(self):
        with self.assertRaises(TypeError):
            Ledger().ingest_snapshot(["not", "a", "state"])


class ObserverPlumbingTests(unittest.TestCase):
    def test_observe_chain_tracker_to_ledger(self):
        box = [S1, S1, S2]
        led = Ledger()
        obs = MacObserver(ledger=led, snapshot_fn=lambda: box.pop(0))
        e1 = obs._observe("poll")
        self.assertEqual(e1["what"], "baseline")
        self.assertEqual(led.rev, 1)
        self.assertIsNone(obs._observe("poll"))
        self.assertEqual(led.rev, 1)
        e3 = obs._observe("ax")
        self.assertIsNotNone(e3)
        self.assertEqual(led.rev, 2)
        self.assertEqual(led.events(0)[-1]["source"], "ax")
        self.assertEqual(led.events(0)[-1]["app"], "notes")
        self.assertEqual(led.snapshot()["url"], "https://example.test/docs")
        self.assertIsNone(obs.last_error)
        self.assertEqual(obs.tracker.events, 2)

    def test_snapshot_failure_is_recorded_not_raised(self):
        def boom():
            raise RuntimeError("AX permission missing")

        led = Ledger()
        obs = MacObserver(ledger=led, snapshot_fn=boom)
        self.assertIsNone(obs._observe("poll"))
        self.assertIn("snapshot failed", obs.last_error)
        self.assertEqual(led.rev, 0)

    def test_availability_probe_is_bool(self):
        self.assertIn(mac_observer_available(), (True, False))


if __name__ == "__main__":
    unittest.main()
