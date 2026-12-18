import pathlib
import sys
import threading
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.ledger import Ledger, StaleState  # noqa: E402
from tide.sim import TideSim  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
