import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from tide.sim import GEOMETRY, TideSim  # noqa: E402


class SimTests(unittest.TestCase):
    def test_open_app(self):
        s = TideSim({"app": "browser"})
        o = s.step({"op": "open_app", "app": "notes"})
        self.assertTrue(o.ok and o.verified)
        self.assertEqual(s.app, "notes")

    def test_unknown_app_fails(self):
        s = TideSim({"app": "browser"})
        o = s.step({"op": "open_app", "app": "Terminal"})
        self.assertFalse(o.ok)
        self.assertEqual(s.app, "browser")

    def test_click_link_changes_url(self):
        s = TideSim({"app": "browser", "page": "home"})
        o = s.step({"op": "click", "element_id": "browser.nav.docs"})
        self.assertTrue(o.ok and o.verified)
        self.assertIn("/docs", s.snapshot().url)

    def test_unknown_element_is_not_a_click(self):
        s = TideSim({"app": "browser"})
        before = s.snapshot().digest()
        o = s.step({"op": "click", "element_id": "browser.nope"})
        self.assertFalse(o.ok)
        self.assertFalse(o.verified)
        self.assertIn("not in snapshot", o.error)
        self.assertEqual(s.snapshot().digest(), before)

    def test_type_requires_focus(self):
        s = TideSim({"app": "browser"})
        o = s.step({"op": "type", "text": "hello"})
        self.assertFalse(o.ok)
        self.assertEqual(s.query, "")

    def test_click_then_type(self):
        s = TideSim({"app": "browser", "page": "home"})
        self.assertTrue(s.step({"op": "click", "element_id": "browser.search"}).ok)
        o = s.step({"op": "type", "text": "tide"})
        self.assertTrue(o.ok and o.verified)
        self.assertEqual(s.query, "tide")
        el = next(e for e in s.snapshot().elements if e.id == "browser.search")
        self.assertEqual(el.value, "tide")
        self.assertTrue(el.focused)

    def test_type_with_element_id(self):
        s = TideSim({"app": "notes", "note": "a"})
        o = s.step({"op": "type", "text": "b", "element_id": "notes.body"})
        self.assertTrue(o.ok)
        self.assertEqual(s.note, "ab")

    def test_type_on_non_textbox_fails(self):
        s = TideSim({"app": "notes"})
        o = s.step({"op": "type", "text": "x", "element_id": "notes.new"})
        self.assertFalse(o.ok)
        self.assertEqual(s.note, "")

    def test_scroll_bounds(self):
        s = TideSim({"app": "browser", "page": "pricing"})
        self.assertTrue(s.step({"op": "scroll", "direction": "down", "amount": 3}).ok)
        self.assertEqual(s.scroll, 300)
        self.assertTrue(s.step({"op": "scroll", "direction": "up", "amount": 10}).ok)
        self.assertEqual(s.scroll, 0)
        self.assertFalse(s.step({"op": "scroll", "direction": "up", "amount": 1}).ok)

    def test_window_placement_sets_geometry(self):
        s = TideSim({"app": "browser"})
        o = s.step({"op": "set_window", "where": "left"})
        self.assertTrue(o.verified)
        self.assertEqual(s.snapshot().window.bounds, GEOMETRY["left"])

    def test_invalid_action_never_mutates(self):
        s = TideSim({"app": "browser", "page": "home"})
        before = s.snapshot().digest()
        o = s.step({"op": "click", "x": 100, "y": 100})
        self.assertFalse(o.ok)
        self.assertEqual(s.snapshot().digest(), before)

    def test_undo_restores(self):
        s = TideSim({"app": "notes", "note": "a"})
        self.assertTrue(s.step({"op": "click", "element_id": "notes.new"}).ok)
        self.assertEqual(s.note, "")
        self.assertTrue(s.step({"op": "undo"}).ok)
        self.assertEqual(s.note, "a")
        self.assertFalse(s.step({"op": "undo"}).ok)

    def test_ask(self):
        s = TideSim({"app": "browser"})
        self.assertTrue(s.step({"op": "ask", "question": "which?"}).ok)
        self.assertTrue(s.asked)
        self.assertTrue(s.snapshot().history[-1]["verified"])

    def test_snapshot_has_stable_ids(self):
        a = TideSim({"app": "browser"}).snapshot()
        b = TideSim({"app": "browser"}).snapshot()
        self.assertEqual([e.id for e in a.elements], [e.id for e in b.elements])
        self.assertTrue(all(e.id.startswith(("browser.", "notes.")) for e in a.elements))


if __name__ == "__main__":
    unittest.main()
