import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.candidates import (  # noqa: E402
    canonical_label,
    candidate_actions,
    candidate_features,
    extract_text,
)
from tide.candidate_gate import examples_from_traces  # noqa: E402

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class CandidateTests(unittest.TestCase):
    def test_extract_text(self):
        self.assertEqual(extract_text("Search for tide."), "tide")
        self.assertEqual(extract_text("Search the web for docs."), "docs")
        self.assertEqual(extract_text("Look up bike."), "bike")
        self.assertEqual(extract_text("Type hello into the feedback box but do not send it."), "hello")
        self.assertEqual(extract_text("Put bike in the search box but do not submit it."), "bike")
        self.assertIsNone(extract_text("Open the docs page."))

    def test_web_gold_in_candidates(self):
        traces = json.loads((ROOT / "bench" / "web" / "out" / "traces.json").read_text())["traces"]
        ex = examples_from_traces(traces)
        self.assertEqual(len(ex), 45)
        hit = sum(1 for e in ex if any(
            canonical_label(c) == canonical_label(e["action"])
            for c in candidate_actions(e["instruction"], e["state"])))
        self.assertEqual(hit, 45)

    def test_candidates_are_deduped_and_no_coordinates(self):
        state = {"elements": [{"id": "a", "role": "link", "label": "Docs", "actions": ["click"]}],
                 "focused_id": None, "url": "#home"}
        cs = candidate_actions("Open docs.", state)
        keys = [json.dumps(c, sort_keys=True) for c in cs]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(all("x" not in c and "y" not in c for c in cs))

    def test_candidate_features_show_overlap(self):
        state = {"elements": [{"id": "nav-docs", "role": "link", "label": "Docs", "actions": ["click"]}]}
        f = candidate_features("Open the docs page.", state, {"op": "click", "element_id": "nav-docs"})
        self.assertIn("ov_docs", f)
        self.assertIn("op_click", f)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in this interpreter")
class WebGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tide.candidate_gate import CandidateGate

        cls.gate = CandidateGate.load(ROOT / "models" / "tide-gate-web-v0")
        cls.ex = examples_from_traces(json.loads((ROOT / "bench/web/out/traces.json").read_text())["traces"])

    def test_saved_model_predicts_first_example(self):
        e = self.ex[0]
        pred = self.gate.predict(e["instruction"], e["state"])
        self.assertEqual(canonical_label(pred), canonical_label(e["action"]))

    def test_save_load_roundtrip(self):
        from tide.candidate_gate import CandidateGate

        with tempfile.TemporaryDirectory() as d:
            self.gate.save(d)
            again = CandidateGate.load(d)
        e = self.ex[0]
        self.assertEqual(again.predict(e["instruction"], e["state"]),
                         self.gate.predict(e["instruction"], e["state"]))

    def test_predict_is_one_of_candidates(self):
        e = self.ex[3]
        pred = self.gate.predict(e["instruction"], e["state"])
        keys = {canonical_label(c) for c in candidate_actions(e["instruction"], e["state"])}
        self.assertIn(canonical_label(pred), keys)


if __name__ == "__main__":
    unittest.main()
