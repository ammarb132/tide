import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.drift_engine import (  # noqa: E402
    CallResult,
    DriftCall,
    DriftEngine,
    map_action,
    probe,
)
from tide.schedule import Node, run_plan  # noqa: E402

STATE = {
    "app": "notes",
    "elements": [
        {"id": "e1", "role": "textbox", "label": "Search", "enabled": True},
        {"id": "e2", "role": "link", "label": "Docs", "enabled": True},
        {"id": "e3", "role": "textbox", "label": "Secret", "secure": True},
        {"id": "e4", "role": "button", "label": "Save", "enabled": False},
        {"id": "e5", "role": "statictext", "label": "Hello", "enabled": True},
        {"id": "e6", "role": "button", "label": "a|b", "enabled": True},
        {"id": "e7", "role": "button", "label": "", "enabled": True},
        {"id": "e8", "role": "menuitem", "label": "File", "enabled": True},
    ],
}


def calls(mapped):
    return [(c.action_type, c.target, c.media) for c in mapped.calls]


class MappingTests(unittest.TestCase):
    def test_open_app(self):
        m = map_action({"op": "open_app", "app": "chrome"})
        self.assertTrue(m.ok)
        self.assertEqual(calls(m), [("launch_app", "chrome", "none")])
        self.assertIn("launch_app:chrome", m.describe())

    def test_focus_window_app_only(self):
        self.assertEqual(calls(map_action({"op": "focus_window", "app": "notes"})),
                         [("focus_app", "notes", "none")])
        self.assertFalse(map_action({"op": "focus_window", "app": "notes", "title": "x"}).ok)

    def test_set_window_table(self):
        want = {
            "left": "left", "right": "right",
            "top-left": "top_left", "top-right": "top_right",
            "bottom-left": "bottom_left", "bottom-right": "bottom_right",
            "fill": "maximize", "center": "center",
        }
        for where, target in want.items():
            with self.subTest(where=where):
                m = map_action({"op": "set_window", "where": where})
                self.assertTrue(m.ok)
                self.assertEqual(calls(m), [("window_mgmt", target, "none")])

    def test_type_plain(self):
        m = map_action({"op": "type", "text": "Hello World"})
        self.assertEqual(calls(m), [("keystroke", "type:Hello World", "none")])

    def test_type_into_element_clicks_first(self):
        m = map_action({"op": "type", "text": "hi", "element_id": "e1"}, STATE)
        self.assertEqual(calls(m), [
            ("target", "click|field|Search", "none"),
            ("keystroke", "type:hi", "none"),
        ])

    def test_type_into_secure_or_missing_refused(self):
        self.assertFalse(map_action({"op": "type", "text": "x", "element_id": "e3"}, STATE).ok)
        self.assertFalse(map_action({"op": "type", "text": "x", "element_id": "nope"}, STATE).ok)

    def test_click_by_role(self):
        m = map_action({"op": "click", "element_id": "e2"}, STATE)
        self.assertEqual(calls(m), [("target", "click|link|Docs", "none")])
        m = map_action({"op": "click", "element_id": "e8"}, STATE)
        self.assertEqual(calls(m), [("target", "click|label|File", "none")])

    def test_click_refusals(self):
        for eid in ("e3", "e4", "e5", "e6", "e7", "nope"):
            with self.subTest(eid=eid):
                self.assertFalse(map_action({"op": "click", "element_id": eid}, STATE).ok)
        self.assertFalse(map_action({"op": "click", "element_id": "e2", "button": "right"},
                                    STATE).ok)
        self.assertFalse(map_action({"op": "click", "element_id": "e2", "count": 2},
                                    STATE).ok)
        self.assertFalse(map_action({"op": "click", "element_id": "e2"}).ok)

    def test_press_keys(self):
        for key, target in {"Enter": "enter", "return": "enter", "escape": "esc",
                            "tab": "tab", "space": "space", "Backspace": "backspace"}.items():
            with self.subTest(key=key):
                m = map_action({"op": "press", "key": key})
                self.assertEqual(calls(m), [("keystroke", target, "none")])
        self.assertFalse(map_action({"op": "press", "key": "ArrowDown"}).ok)

    def test_scroll(self):
        self.assertEqual(calls(map_action({"op": "scroll", "direction": "down", "amount": 3})),
                         [("scroll", "down|3", "none")])
        self.assertEqual(calls(map_action({"op": "scroll", "direction": "up", "amount": 1})),
                         [("scroll", "up|small", "none")])

    def test_undo(self):
        self.assertEqual(calls(map_action({"op": "undo"})),
                         [("keystroke", "undo", "none")])

    def test_unsupported_and_invalid(self):
        self.assertFalse(map_action({"op": "ask", "question": "which?"}).ok)
        self.assertFalse(map_action({"op": "wait", "ms": 5}).ok)
        self.assertFalse(map_action({"op": "done"}).ok)
        self.assertFalse(map_action({"op": "click", "x": 1, "y": 2}).ok)
        self.assertFalse(map_action({"op": "nope"}).ok)


class FakeTransport:
    def __init__(self, box, *, ok=True, error=None, change=True):
        self.calls = []
        self.box = box
        self.ok = ok
        self.error = error
        self.change = change

    def run(self, calls_):
        self.calls.extend(calls_)
        if not self.ok:
            return [CallResult(False, "", self.error or "engine failed")]
        if self.change:
            self.box["tick"] = int(self.box.get("tick", 0)) + 1
            for c in calls_:
                if c.action_type == "launch_app":
                    self.box["app"] = c.target
            self.box["elements"] = [{"id": "n1", "role": "link", "label": "New"}]
        return [CallResult(True, "launched") for _ in calls_]


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.box = {"app": "notes", "elements": list(STATE["elements"])}

    def live_engine(self, **kw):
        t = FakeTransport(self.box, **kw)
        return DriftEngine(live=True, transport=t, state_fn=lambda: dict(self.box)), t

    def test_dry_run_sends_nothing(self):
        t = FakeTransport(self.box)
        e = DriftEngine(live=False, transport=t, state_fn=lambda: dict(self.box))
        out = e.execute({"op": "open_app", "app": "chrome"})
        self.assertTrue(out.ok)
        self.assertFalse(out.verified)
        self.assertIn("dry-run: launch_app:chrome", out.effect)
        self.assertEqual(t.calls, [])
        self.assertEqual(self.box["app"], "notes")

    def test_live_open_app_verified_by_readback(self):
        e, t = self.live_engine()
        out = e.execute({"op": "open_app", "app": "chrome"})
        self.assertTrue(out.ok)
        self.assertTrue(out.verified)
        self.assertEqual(t.calls, [DriftCall("launch_app", "chrome")])
        self.assertTrue(out.state_hash)
        self.assertGreaterEqual(out.latency_ms, 0)

    def test_live_click_maps_from_state(self):
        e, t = self.live_engine()
        out = e.execute({"op": "click", "element_id": "e2"})
        self.assertTrue(out.ok and out.verified)
        self.assertEqual(t.calls, [DriftCall("target", "click|link|Docs")])

    def test_expect_pass_and_fail(self):
        e, _ = self.live_engine()
        ok = e.execute({"op": "open_app", "app": "chrome"},
                       expect={"eq": ["app", "chrome"]})
        self.assertTrue(ok.ok and ok.verified)
        # reset state and transport for the failing expectation
        self.box.update(app="notes", elements=list(STATE["elements"]))
        e2, _ = self.live_engine()
        bad = e2.execute({"op": "open_app", "app": "chrome"},
                         expect={"eq": ["app", "safari"]})
        self.assertFalse(bad.ok)
        self.assertFalse(bad.verified)
        self.assertEqual(bad.error, "expectation not met")

    def test_engine_failure(self):
        e, _ = self.live_engine(ok=False, error="permission denied")
        out = e.execute({"op": "open_app", "app": "chrome"})
        self.assertFalse(out.ok)
        self.assertFalse(out.verified)
        self.assertIn("permission denied", out.error)

    def test_no_observed_change_is_not_verified(self):
        e, _ = self.live_engine(change=False)
        out = e.execute({"op": "open_app", "app": "chrome"})
        self.assertFalse(out.ok)
        self.assertFalse(out.verified)
        self.assertIn("no state change", out.error)

    def test_unreadable_state_refuses_live_action(self):
        t = FakeTransport(self.box)

        def boom():
            raise RuntimeError("no AX permission")

        e = DriftEngine(live=True, transport=t, state_fn=boom)
        out = e.execute({"op": "open_app", "app": "chrome"})
        self.assertFalse(out.ok)
        self.assertIn("cannot read state before action", out.error)
        self.assertEqual(t.calls, [])

    def test_wait_done_local_ask_refused(self):
        e, t = self.live_engine()
        w = e.execute({"op": "wait", "ms": 5})
        self.assertTrue(w.ok and w.verified)
        self.assertIn("waited 5 ms", w.effect)
        d = e.execute({"op": "done", "summary": "finished"})
        self.assertTrue(d.ok and d.verified)
        self.assertEqual(d.effect, "finished")
        a = e.execute({"op": "ask", "question": "which one?"})
        self.assertFalse(a.ok)
        self.assertFalse(a.verified)
        self.assertEqual(t.calls, [])

    def test_runs_under_dag_scheduler(self):
        e, t = self.live_engine()
        plan = [Node("n1", {"op": "open_app", "app": "chrome"}, key="chrome"),
                Node("n2", {"op": "open_app", "app": "notes"}, key="notes")]
        rep = run_plan(plan, e.execute, max_parallel=2)
        self.assertTrue(rep.ok, {k: v.to_dict() for k, v in rep.results.items()})
        self.assertEqual(len(t.calls), 2)

    def test_probe_missing_checkout(self):
        info = probe("/definitely/not/a/drift/checkout")
        self.assertFalse(info["ok"])
        self.assertIn("error", info)


def _snap(app="notes"):
    return {"app": app, "elements": []}


class _OkTransport:
    def __init__(self):
        self.calls = []

    def run(self, calls_):
        self.calls.extend(calls_)
        return [CallResult(True, "ok") for _ in calls_]


class SettleAndSnapshotTests(unittest.TestCase):
    def test_defaults_preserve_immediate_behaviour(self):
        box = {"app": "notes", "elements": list(STATE["elements"])}
        e = DriftEngine(live=True, transport=FakeTransport(box), state_fn=lambda: dict(box))
        self.assertEqual(e.settle_ms, 0.0)
        self.assertEqual(e.poll_interval_ms, 25.0)
        self.assertIsNone(e.last_before_state)
        self.assertIsNone(e.last_after_state)
        self.assertIsNone(e.last_mapped)

    def test_settle_retry_succeeds_on_a_later_read_back(self):
        notes, chrome = _snap("notes"), _snap("chrome")
        reads = [notes, notes, notes, chrome]  # before, stale, stale, settled

        def state_fn():
            return reads.pop(0) if len(reads) > 1 else reads[0]

        t = _OkTransport()
        e = DriftEngine(live=True, transport=t, state_fn=state_fn,
                        settle_ms=200.0, poll_interval_ms=5.0)
        out = e.execute({"op": "open_app", "app": "chrome"})
        self.assertTrue(out.ok)
        self.assertTrue(out.verified)
        self.assertEqual(e.last_after_state["app"], "chrome")
        self.assertEqual(len(reads), 1)  # stopped on the first verified read
        self.assertEqual(len(t.calls), 1)

    def test_settle_timeout_is_clean_not_verified(self):
        e = DriftEngine(live=True, transport=_OkTransport(),
                        state_fn=lambda: _snap("notes"),
                        settle_ms=30.0, poll_interval_ms=5.0)
        import time as _time
        t0 = _time.perf_counter()
        out = e.execute({"op": "open_app", "app": "chrome"})
        elapsed = _time.perf_counter() - t0
        self.assertFalse(out.ok)
        self.assertFalse(out.verified)
        self.assertIn("no state change", out.error)
        self.assertGreaterEqual(elapsed, 0.02)
        self.assertEqual(e.last_after_state["app"], "notes")

    def test_per_call_settle_ms_overrides_constructor(self):
        e = DriftEngine(live=True, transport=_OkTransport(),
                        state_fn=lambda: _snap("notes"), settle_ms=0.0)
        out = e.execute({"op": "open_app", "app": "chrome"}, settle_ms=10.0)
        self.assertFalse(out.ok)
        self.assertFalse(out.verified)

    def test_on_snapshot_sees_before_and_after_and_last_fields_populate(self):
        box = {"app": "notes", "elements": list(STATE["elements"])}
        seen = []
        t = FakeTransport(box)
        e = DriftEngine(live=True, transport=t, state_fn=lambda: dict(box),
                        on_snapshot=lambda snap, phase: seen.append((phase, snap["app"])))
        out = e.execute({"op": "open_app", "app": "chrome"})
        self.assertTrue(out.ok and out.verified)
        self.assertEqual(seen, [("before", "notes"), ("after", "chrome")])
        self.assertEqual(e.last_before_state["app"], "notes")
        self.assertEqual(e.last_after_state["app"], "chrome")
        self.assertIsNotNone(e.last_mapped)
        self.assertEqual(e.last_mapped.describe(), "launch_app:chrome")

    def test_callback_exception_never_aborts_verification(self):
        box = {"app": "notes", "elements": list(STATE["elements"])}

        def boom(snap, phase):
            raise RuntimeError("listener failed")

        e = DriftEngine(live=True, transport=FakeTransport(box),
                        state_fn=lambda: dict(box), on_snapshot=boom)
        out = e.execute({"op": "open_app", "app": "chrome"})
        self.assertTrue(out.ok and out.verified)

    def test_last_state_fields_are_cleared_between_executes(self):
        box = {"app": "notes", "elements": list(STATE["elements"])}
        e = DriftEngine(live=True, transport=FakeTransport(box), state_fn=lambda: dict(box))
        e.execute({"op": "open_app", "app": "chrome"})
        self.assertIsNotNone(e.last_mapped)
        out = e.execute({"op": "wait", "ms": 1})  # local op: no mapping/snapshot
        self.assertTrue(out.ok)
        self.assertIsNone(e.last_mapped)
        self.assertIsNone(e.last_before_state)
        self.assertIsNone(e.last_after_state)


if __name__ == "__main__":
    unittest.main()
