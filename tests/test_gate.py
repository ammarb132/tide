import importlib.util
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tide.gate as gate  # noqa: E402

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class GateFeatureTests(unittest.TestCase):
    def test_state_tokens_are_used(self):
        state = {"app": "browser", "url": "https://tide.test/docs", "focused_id": "search-q",
                 "history": [{"op": "click"}], "elements": [{"id": "e1", "label": "Docs"}]}
        toks = gate.feature_tokens("Open docs", state)
        self.assertIn("app__browser", toks)
        self.assertIn("focus__search-q", toks)
        self.assertIn("last__click", toks)
        self.assertIn("eid__e1", toks)
        self.assertIn("open", toks)

    def test_instruction_only_has_no_state_tokens(self):
        toks = gate.instruction_only_tokens("Open docs", {"app": "browser"})
        self.assertEqual(toks, ["open", "docs"])

    def test_action_label_roundtrip(self):
        a = {"op": "click", "element_id": "e1"}
        label = gate.action_label(a)
        self.assertEqual(gate.label_action(label), a)
        self.assertEqual(json.loads(label), a)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in this interpreter")
class GateTrainSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = [json.loads(l) for l in (ROOT / "data" / "d0" / "examples.jsonl").read_text().splitlines() if l.strip()]
        cls.tasks = [json.loads(l) for l in (ROOT / "data" / "d0" / "tasks.jsonl").read_text().splitlines() if l.strip()]

    def test_training_is_deterministic_and_learns(self):
        tr = [e for e in self.examples if e["split"] == "train"]
        va = [e for e in self.examples if e["split"] == "val"]
        a = gate.train(tr, epochs=200)
        b = gate.train(tr, epochs=200)
        self.assertEqual(a.predict(va[0]["instruction"], va[0]["state"]),
                         b.predict(va[0]["instruction"], va[0]["state"]))
        self.assertGreaterEqual(gate.accuracy(a, tr)["acc"], 0.9)

    def test_closed_loop_shapes(self):
        tr = [e for e in self.examples if e["split"] == "train"]
        g = gate.train(tr, epochs=200)
        out = gate.closed_loop([t for t in self.tasks if t.get("split") == "val"], g)
        self.assertEqual(out["n"], 14)
        self.assertIn("success_pct", out)


if __name__ == "__main__":
    unittest.main()
