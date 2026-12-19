"""Read-only Drift contract for ``tide-pointer-v0``.

Skipped unless ``TIDE_DRIFT_SOURCE`` points at a Drift checkout that can import
in this interpreter (i.e. PyObjC available, as in the Ghosthand venv)::

    TIDE_DRIFT_SOURCE=../drift PYTHONPATH=src:../drift \
        ~/'Library/Application Support/Ghosthand/.venv/bin/python' \
        -m unittest tests.test_pointer_drift_contract -v

It only imports and introspects ``MouseController``; it never constructs a
controller and never sends OS input.
"""

from __future__ import annotations

import inspect
import os
import pathlib
import sys
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.pointer import (  # noqa: E402
    DriftPointerAdapter,
    probe_pointer,
)

REQUIRED_METHODS = ("smooth_move", "click", "double_click", "right_click", "drag_to", "scroll")
SRC = os.environ.get("TIDE_DRIFT_SOURCE")
HAVE = False
MouseController = None
if SRC:
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    try:
        try:
            from desktop.mouse_controller import MouseController as _MC  # type: ignore
        except Exception:
            from mouse_controller import MouseController as _MC  # type: ignore
        MouseController = _MC
        HAVE = True
    except Exception:
        HAVE = False


@unittest.skipUnless(HAVE, "set TIDE_DRIFT_SOURCE to a Drift checkout with PyObjC")
class DriftPointerContractTests(unittest.TestCase):
    def test_mouse_controller_has_methods_we_dispatch_to(self):
        self.assertIsNotNone(MouseController)
        for name in REQUIRED_METHODS:
            self.assertTrue(callable(getattr(MouseController, name, None)), name)
        # we introspect signatures but never call the controller
        sig = inspect.signature(MouseController.smooth_move)
        self.assertIn("target_x", sig.parameters)
        self.assertIn("target_y", sig.parameters)

    def test_probe_reports_methods_without_instantiating(self):
        p = probe_pointer(SRC)
        self.assertTrue(p["ok"], p)
        self.assertTrue(p["importable"])
        self.assertEqual(p["schema"], "tide.pointer.probe.v0")
        for name in REQUIRED_METHODS:
            self.assertIn(name, p["methods"])
        self.assertEqual(p["missing_methods"], [])
        self.assertFalse(p["instantiated"])
        self.assertFalse(p["input_sent"])

    def test_probe_never_instantiates_mouse_controller(self):
        with mock.patch.object(MouseController, "__init__",
                               side_effect=AssertionError("probe instantiated controller")):
            p = probe_pointer(SRC)
        self.assertTrue(p["ok"], p)

    def test_adapter_dry_run_maps_to_drift_methods_without_os_input(self):
        landmarks = {"save": {"x": 665.0, "y": 398.0, "w": 110.0, "h": 44.0,
                              "id": "t_save"}}
        adapter = DriftPointerAdapter(landmarks=landmarks, live=False, source=SRC)
        r = adapter.execute({"op": "click", "landmark": "save"})
        self.assertEqual(r.status, "dry_run")
        self.assertTrue(r.ok)
        self.assertFalse(r.live)
        self.assertFalse(r.dispatched_action)
        self.assertEqual([c["method"] for c in r.drift_calls], ["smooth_move", "click"])
        self.assertEqual(adapter.world.target_by_id("t_save").clicks, 0)

    def test_adapter_live_without_confirmation_never_imports(self):
        adapter = DriftPointerAdapter(live=True, confirm_live_pointer=False, source=SRC)
        with mock.patch("tide.pointer._import_mouse_controller",
                        side_effect=AssertionError("must not import")):
            r = adapter.execute({"op": "move", "cell": "H5"})
        self.assertEqual(r.status, "refused")
        self.assertEqual(r.reason, "live_confirmation_required")
        self.assertFalse(r.ok)


if __name__ == "__main__":
    unittest.main()
