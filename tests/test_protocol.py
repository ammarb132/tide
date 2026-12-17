import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from tide.protocol import (  # noqa: E402
    Action,
    Element,
    SCHEMA,
    State,
    Window,
    action_json_schema,
    digest,
    state_digest,
    validate_action,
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


if __name__ == "__main__":
    unittest.main()
