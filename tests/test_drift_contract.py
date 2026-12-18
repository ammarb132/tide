"""Contract check against a real Drift checkout.

Skipped unless ``TIDE_DRIFT_SOURCE`` points at a Drift checkout that can import in
this interpreter (i.e. PyObjC available, as in the Ghosthand venv):

    TIDE_DRIFT_SOURCE=../drift PYTHONPATH=src:../drift \
        ~/'Library/Application Support/Ghosthand/.venv/bin/python' \
        -m unittest tests.test_drift_contract -v

It only imports and introspects; it constructs no controller and sends no input.
"""
import inspect
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.drift_engine import DriftCall, map_action, probe  # noqa: E402

SRC = os.environ.get("TIDE_DRIFT_SOURCE")
HAVE = False
if SRC:
    sys.path.insert(0, SRC)
    try:
        import desktop.actions  # noqa: F401
        from decision_engine import Decision  # noqa: F401
        from desktop.actions import EverydayActions  # noqa: F401
        from mac_controller import MacController  # noqa: F401

        HAVE = True
    except Exception:
        HAVE = False


@unittest.skipUnless(HAVE, "set TIDE_DRIFT_SOURCE to a Drift checkout with PyObjC")
class DriftContractTests(unittest.TestCase):
    def test_probe_reports_decision_fields(self):
        info = probe(SRC)
        self.assertTrue(info["ok"], info)
        self.assertEqual(
            info["decision_fields"],
            ["action_type", "target_entity", "media_command", "confidence",
             "requires_confirmation", "latency_ms", "used_fallback"],
        )

    def test_drift_has_methods_we_dispatch_to(self):
        for name in ("execute", "target", "scroll", "place", "type_text",
                     "press_enter", "press_escape", "press_tab", "press_space",
                     "backspace", "undo"):
            self.assertTrue(callable(getattr(EverydayActions, name, None)), name)

    def test_mapped_action_types_are_dispatched_by_drift(self):
        src = (inspect.getsource(EverydayActions.execute)
               + inspect.getsource(MacController.execute))
        types = set()
        for action in (
            {"op": "open_app", "app": "x"},
            {"op": "focus_window", "app": "x"},
            {"op": "set_window", "where": "left"},
            {"op": "type", "text": "x"},
            {"op": "press", "key": "enter"},
            {"op": "scroll", "direction": "down", "amount": 2},
            {"op": "undo"},
        ):
            m = map_action(action)
            self.assertTrue(m.ok, m.error)
            for call in m.calls:
                types.add(call.action_type)
        self.assertEqual(types, {"launch_app", "focus_app", "window_mgmt", "keystroke", "scroll"})
        for t in types:
            self.assertIn(t, src, t)

    def test_decision_constructs_from_call(self):
        d = Decision(
            action_type="launch_app", target_entity="notes", media_command="none",
            confidence=1.0, requires_confirmation=0.0, latency_ms=0.0, used_fallback=True,
        )
        self.assertEqual((d.action_type, d.target_entity), ("launch_app", "notes"))
        self.assertIsInstance(DriftCall("launch_app", "notes"), DriftCall)


if __name__ == "__main__":
    unittest.main()
