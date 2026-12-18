import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from tide.protocol import (  # noqa: E402
    Action,
    Element,
    LedgerEvent,
    PLAN_SCHEMA,
    SCHEMA,
    State,
    Window,
    action_json_schema,
    digest,
    plan_json_schema,
    state_digest,
    validate_action,
    validate_plan_dict,
)


class ProtocolTests(unittest.TestCase):
    def test_state_roundtrip(self):
        st = State(
            app="browser",
            bundle="com.tide.Browser",
            window=Window("w1", "Home — Tide", (0, 0, 100, 50)),
            url="https://tide.test/",
            title="Home — Tide",
            focused_id="e1",
            elements=[Element("e1", "link", "Docs", (1, 2, 3, 4), actions=("click",))],
            history=[{"i": 0}],
        )
        d = json.loads(json.dumps(st.to_dict()))
        again = State.from_dict(d)
        self.assertEqual(again.app, "browser")
        self.assertEqual(again.window, st.window)
        self.assertEqual(again.elements[0], st.elements[0])
        self.assertEqual(again.schema, SCHEMA)
        self.assertEqual(again.digest(), st.digest())

    def test_digest_ignores_timestamp_and_history(self):
        st = State(app="notes", elements=[Element("e1", "button", "Go")])
        h = st.digest()
        st.ts += 5
        st.history.append({"i": 0, "op": "wait"})
        self.assertEqual(st.digest(), h)
        st.elements[0].label = "Go now"
        self.assertNotEqual(st.digest(), h)

    def test_digest_is_stable_and_short(self):
        self.assertEqual(digest({"b": 1, "a": 2}), digest({"a": 2, "b": 1}))
        self.assertEqual(len(digest({"a": 1})), 40)

    def test_valid_actions(self):
        good = [
            {"op": "click", "element_id": "e1"},
            {"op": "click", "element_id": "e1", "button": "right", "count": 2},
            {"op": "type", "text": "hello"},
            {"op": "type", "text": "hello", "element_id": "e2"},
            {"op": "press", "key": "Enter"},
            {"op": "open_app", "app": "Notes"},
            {"op": "focus_window", "app": "Codex", "title": "main"},
            {"op": "scroll", "direction": "down", "amount": 3},
            {"op": "set_window", "where": "left"},
            {"op": "wait", "ms": 250},
            {"op": "ask", "question": "Which one?"},
            {"op": "undo"},
            {"op": "done"},
            {"op": "done", "summary": "all set"},
        ]
        for a in good:
            with self.subTest(a=a):
                self.assertEqual(validate_action(a), [])

    def test_invalid_actions(self):
        bad = [
            None,
            [],
            {"op": "teleport"},
            {"op": "click"},
            {"op": "click", "element_id": "e1", "x": 10, "y": 20},
            {"op": "click", "element_id": "e1", "wat": 1},
            {"op": "type", "text": ""},
            {"op": "scroll", "direction": "sideways", "amount": 3},
            {"op": "scroll", "direction": "down", "amount": 0},
            {"op": "scroll", "direction": "down", "amount": 51},
            {"op": "set_window", "where": "diagonal"},
            {"op": "wait", "ms": -1},
            {"op": "ask", "question": "  "},
            {"op": "click", "element_id": ""},
        ]
        for a in bad:
            with self.subTest(a=a):
                self.assertTrue(validate_action(a))

    def test_action_object(self):
        a = Action.from_dict({"op": "type", "text": "hi"})
        self.assertEqual(a.to_dict(), {"op": "type", "text": "hi"})
        self.assertEqual(a.validate(), [])

    def test_schema_covers_every_op(self):
        s = action_json_schema()
        ops = {x["properties"]["op"]["const"] for x in s["oneOf"]}
        self.assertEqual(len(ops), 11)
        self.assertIn("click", ops)
        self.assertNotIn("x", json.dumps(s["oneOf"][0]["properties"]))

    def test_state_digest_accepts_dict(self):
        d = State(app="x").to_dict()
        self.assertEqual(state_digest(d), State(app="x").digest())


def _diamond():
    return {
        "schema": PLAN_SCHEMA,
        "rev": 0,
        "confidence": 0.8,
        "nodes": [
            {"id": "a", "action": {"op": "open_app", "app": "chrome"}, "key": "chrome"},
            {"id": "b", "action": {"op": "open_app", "app": "notes"}, "key": "notes"},
            {"id": "c", "action": {"op": "set_window", "where": "left"}, "deps": ["a", "b"],
             "key": "chrome"},
            {"id": "d", "action": {"op": "click", "element_id": "notes.body"},
             "deps": ["b"], "key": "notes", "risk": "read",
             "expect": {"eq": ["notes.opened", True]}},
        ],
    }


class PlanProtocolTests(unittest.TestCase):
    def test_ledger_event_roundtrip(self):
        e = LedgerEvent(
            rev=3, t_ms=120, source="action", app="chrome", what="page → docs",
            before_hash="a", after_hash="b", cause="action:n1", key="chrome",
        )
        d = e.to_dict()
        self.assertEqual(d["schema"], "tide.event.v0")
        self.assertEqual(LedgerEvent.from_dict(json.loads(json.dumps(d))), e)
        self.assertEqual(set(d), {
            "schema", "rev", "t_ms", "source", "app", "what", "before_hash",
            "after_hash", "cause", "key",
        })

    def test_valid_diamond_plan(self):
        self.assertEqual(validate_plan_dict(_diamond()), [])

    def test_plan_rejects_bad_shapes(self):
        bad = []
        d = _diamond()
        d["nodes"][0]["deps"] = ["b"]
        d["nodes"][1]["deps"] = ["a"]
        bad.append(d)  # cycle
        d = _diamond()
        d["nodes"][2]["deps"] = ["zzz"]
        bad.append(d)  # unknown dependency
        d = _diamond()
        d["nodes"][0]["action"] = {"op": "click", "x": 10, "y": 20}
        bad.append(d)  # raw coordinates
        d = _diamond()
        d["nodes"][0]["risk"] = "yolo"
        bad.append(d)
        d = _diamond()
        d["confidence"] = 1.5
        bad.append(d)
        d = _diamond()
        d["wat"] = 1
        bad.append(d)
        d = _diamond()
        d["nodes"].append({"id": "a", "action": {"op": "done"}})
        bad.append(d)
        d = _diamond()
        d["nodes"][1]["action"] = {"op": "done"}
        d["nodes"][1]["deps"] = ["b"]
        bad.append(d)  # self dependency
        for i, plan in enumerate(bad):
            with self.subTest(i=i):
                self.assertTrue(validate_plan_dict(plan))
        self.assertTrue(validate_plan_dict(None))
        self.assertTrue(validate_plan_dict({"schema": PLAN_SCHEMA, "nodes": []}))

    def test_plan_schema(self):
        s = plan_json_schema()
        self.assertEqual(s["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertEqual(s["properties"]["schema"]["const"], PLAN_SCHEMA)
        self.assertIn("action", s["$defs"])
        self.assertIn("oneOf", s["$defs"]["action"])
        self.assertEqual(s["properties"]["nodes"]["items"]["properties"]["action"]["$ref"],
                         "#/$defs/action")
        self.assertFalse(s["additionalProperties"])
        self.assertIn("risk", s["properties"]["nodes"]["items"]["properties"])


if __name__ == "__main__":
    unittest.main()
