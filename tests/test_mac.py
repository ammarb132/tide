import importlib.util
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tide.mac as mac  # noqa: E402

HAVE_APPKIT = importlib.util.find_spec("AppKit") is not None


class MacPureTests(unittest.TestCase):
    def test_trust_is_bool(self):
        self.assertIsInstance(mac.trust(), bool)

    def test_role_map_covers_core_roles(self):
        for raw in ("AXButton", "AXLink", "AXTextField", "AXTextArea"):
            self.assertIn(raw, mac._ROLE_MAP)
        self.assertEqual(mac._ROLE_MAP["AXButton"], "button")
        self.assertEqual(mac._ROLE_MAP["AXTextField"], "textbox")

    @unittest.skipUnless(HAVE_APPKIT, "PyObjC AppKit not installed in this interpreter")
    def test_snapshot_shape_is_protocol_valid(self):
        from tide.protocol import State

        s = mac.app_snapshot(max_nodes=50)
        self.assertEqual(s["schema"], "tide.state.v0")
        for key in ("ts", "app", "bundle", "window", "elements", "windows", "history",
                    "focused_id", "scroll", "url", "title"):
            self.assertIn(key, s)
        st = State.from_dict(s)  # must round-trip
        self.assertEqual(st.to_dict()["schema"], "tide.state.v0")
        for e in s["elements"]:
            self.assertFalse(e["secure"] and e["value"] and len(e["value"]) > 0)


if __name__ == "__main__":
    unittest.main()
