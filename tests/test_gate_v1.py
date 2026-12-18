import hashlib
import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from tide.candidates import (  # noqa: E402
    ASK_QUESTION,
    LedgerContext,
    candidate_actions_v1,
    candidate_features_v1,
    canonical_label,
    extract_text_v1,
    ledger_context_from_ledger,
)
from tide.gate_v1 import (  # noqa: E402
    GateDecision,
    GateV0Baseline,
    GateV1,
    WEIGHTS_SCHEMA,
    _surface_feature,
    load_examples,
    load_npz,
    read_npy_bytes,
)
from tide.ledger import Ledger  # noqa: E402
from tide.live import LiveSession, plan_request  # noqa: E402
from tide.protocol import validate_action, validate_plan_dict  # noqa: E402
from tide.sim import TideSim  # noqa: E402
from tide.world import MultiAppWorld  # noqa: E402

EXAMPLES = ROOT / "data" / "d2_gate" / "examples.jsonl"
META = ROOT / "data" / "d2_gate" / "meta.json"
MODEL_DIR = ROOT / "models" / "tide-gate-v1"


class CandidateV1Tests(unittest.TestCase):
    def test_extract_text_v1_paraphrases_and_quotes(self):
        self.assertEqual(
            extract_text_v1("jot down buy milk without hitting enter"), ["buy milk"])
        self.assertEqual(extract_text_v1("google tide docs"), ["tide docs"])
        self.assertEqual(
            extract_text_v1("put 'hello world' in the note"), ["hello world"])
        self.assertEqual(
            extract_text_v1("type hello into the feedback box but do not send it"),
            ["hello"])
        self.assertEqual(
            extract_text_v1("scratch that"), [])
        self.assertEqual(extract_text_v1("Click the Docs button."), [])
        self.assertEqual(extract_text_v1("Scroll down."), [])
        self.assertEqual(extract_text_v1("Trash the note."), [])
        self.assertEqual(
            extract_text_v1('can you jot down "buy milk" in the note please'),
            ["buy milk"])
        self.assertEqual(
            extract_text_v1("please activate Search now"), [])
        self.assertEqual(
            extract_text_v1("please scroll the page down a little"), [])
        self.assertEqual(
            extract_text_v1("can you find renew passport online please"),
            ["renew passport"])

    def test_candidate_actions_v1_coverage_dedupe_and_safety(self):
        state = {
            "app": "notes",
            "focused_id": None,
            "window": {"id": "w", "title": "Notes"},
            "windows": [{"id": "w", "app": "notes"}, {"id": "w2", "app": "mail"}],
            "elements": [
                {"id": "notes.body", "role": "textbox", "label": "Note",
                 "enabled": True, "actions": ["click", "type"], "secure": False},
                {"id": "notes.new", "role": "button", "label": "New Note",
                 "enabled": True, "actions": ["click"]},
                {"id": "notes.trash", "role": "button", "label": "Delete",
                 "enabled": True, "actions": ["click"]},
                {"id": "mail.send", "role": "button", "label": "Send",
                 "enabled": True, "actions": ["click"]},
                {"id": "browser.upgrade", "role": "button", "label": "Upgrade",
                 "enabled": True, "actions": ["click"]},
                {"id": "secure.field", "role": "textbox", "label": "Secure",
                 "enabled": True, "actions": ["click", "type"], "secure": True},
                {"id": "disabled.btn", "role": "button", "label": "Disabled",
                 "enabled": False, "actions": ["click"]},
                {"id": "flag.destroy", "role": "button", "label": "Destroy",
                 "enabled": True, "actions": ["click"], "destructive": True},
            ],
        }
        ledger = Ledger(TideSim({"app": "notes", "note": "draft"}))
        ledger.apply({"op": "click", "element_id": "notes.body"})
        ctx = ledger_context_from_ledger(ledger)
        cands = candidate_actions_v1(
            "type hello in the note and move the window to the left", state, ctx,
            known_apps=("notes", "mail", "browser"))
        ops = {c["op"] for c in cands}
        for expected in ("click", "type", "press", "scroll", "open_app",
                         "focus_window", "set_window", "undo", "ask", "done"):
            self.assertIn(expected, ops)
        unsafe_targets = {
            "notes.trash", "mail.send", "browser.upgrade", "secure.field",
            "disabled.btn", "flag.destroy",
        }
        for c in cands:
            self.assertEqual(validate_action(c), [])
            self.assertNotIn("x", c)
            self.assertNotIn("y", c)
            if c.get("op") in ("click", "type"):
                self.assertNotIn(c.get("element_id"), unsafe_targets)
            if c.get("op") == "type":
                self.assertNotIn(c.get("element_id"), unsafe_targets)
        keys = [json.dumps(c, sort_keys=True) for c in cands]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(any(c.get("op") == "type" and c.get("text") == "hello"
                            for c in cands))
        self.assertTrue(any(c.get("op") == "ask" for c in cands))
        self.assertTrue(any(c.get("op") == "done" for c in cands))

    def test_ledger_context_rev0_and_features(self):
        ledger = Ledger(TideSim())
        ctx0 = ledger_context_from_ledger(ledger)
        self.assertEqual(ctx0.rev, 0)
        self.assertFalse(ctx0.delta.get("changed"))
        self.assertEqual(ctx0.key_revs, {})
        self.assertEqual(ctx0.recent_events, [])
        self.assertEqual(ctx0.recent_transitions, [])
        self.assertEqual(LedgerContext.from_dict(ctx0.to_dict()).to_dict(), ctx0.to_dict())
        revs = ledger.key_revs()
        self.assertEqual(revs, {})
        revs["bogus"] = 99
        self.assertEqual(ledger.key_revs(), {})
        out = ledger.apply({"op": "click", "element_id": "notes.body"})
        self.assertTrue(out.ok and out.verified)
        ctx = ledger_context_from_ledger(ledger)
        self.assertEqual(ctx.rev, 1)
        self.assertEqual(ctx.key_revs.get("notes"), 1)
        self.assertTrue(ctx.recent_transitions[-1]["verified"])
        self.assertEqual(ctx.recent_transitions[-1]["op"], "click")
        state = ledger.snapshot()
        cands = candidate_actions_v1("type hello in the note", state, ctx)
        type_c = next(c for c in cands if c.get("op") == "type"
                      and c.get("element_id") == "notes.body")
        f = candidate_features_v1("type hello in the note", state, type_c, ctx)
        self.assertEqual(f.get("delta_focus_became_cand_eid"), 1.0)
        self.assertEqual(f.get("cand_key_is_latest"), 1.0)
        self.assertEqual(f.get("last_trans_verified"), 1.0)
        click_c = next(c for c in cands if c.get("op") == "click"
                       and c.get("element_id") == "notes.body")
        fc = candidate_features_v1("type hello in the note", state, click_c, ctx)
        self.assertEqual(fc.get("last_trans_same_as_cand"), 1.0)

    def test_external_event_and_transition_undo_features(self):
        world = MultiAppWorld(
            {"chrome": {"opened": True, "page": "home"},
             "notes": {"opened": True, "note": "old"},
             "active_app": "chrome"}, latency_scale=0.0)
        ledger = Ledger(world)
        ledger.apply({"op": "click", "element_id": "chrome.search"})
        ledger.ingest_event(
            "os", "notes", "switched active window", cause="external",
            mutator=lambda w: setattr(w, "active_app", "notes"))
        ctx = ledger_context_from_ledger(ledger)
        self.assertEqual(ctx.recent_events[-1]["cause"], "external")
        state = ledger.snapshot()
        cands = candidate_actions_v1("do that again", state, ctx)
        ask_c = next(c for c in cands if c.get("op") == "ask")
        f = candidate_features_v1("do that again", state, ask_c, ctx)
        self.assertEqual(f.get("last_event_external"), 1.0)
        self.assertEqual(f.get("last_external_x_op_ask"), 1.0)
        # verified type transition -> undo candidate and feature
        ledger.apply({"op": "type", "text": "hello", "element_id": "notes.body"})
        ctx2 = ledger_context_from_ledger(ledger)
        state2 = ledger.snapshot()
        cands2 = candidate_actions_v1("put it back the way it was", state2, ctx2)
        undo_c = next(c for c in cands2 if c.get("op") == "undo")
        fu = candidate_features_v1("put it back the way it was", state2, undo_c, ctx2)
        self.assertEqual(fu.get("last_verified_mutating_x_op_undo"), 1.0)


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = json.loads(META.read_text())
        cls.examples = load_examples(EXAMPLES)

    def test_meta_counts_recall_and_leakage(self):
        meta = self.meta
        self.assertGreaterEqual(meta["totals"]["tasks"], 180)
        self.assertLessEqual(meta["totals"]["tasks"], 240)
        self.assertGreaterEqual(meta["totals"]["steps"], 380)
        self.assertLessEqual(meta["totals"]["steps"], 500)
        self.assertGreaterEqual(
            meta["splits"]["test_paraphrase"]["candidate_recall"], 0.95)
        leak = meta["leakage_check"]
        self.assertEqual(leak["template_overlap"], 0)
        self.assertEqual(leak["task_id_overlap"], 0)
        self.assertEqual(leak["payload_overlap"], 0)
        self.assertEqual(leak["template_text_overlap"], 0)
        total_bytes = sum(p.stat().st_size for p in (ROOT / "data" / "d2_gate").iterdir())
        self.assertLess(total_bytes, 500_000)

    def test_split_isolation_in_examples(self):
        by_split = {}
        for e in self.examples:
            by_split.setdefault(e["split"], []).append(e)
        self.assertEqual(set(by_split), {"train", "val", "test_paraphrase"})
        template_sets = {
            s: {e["template_id"] for e in rows} for s, rows in by_split.items()
        }
        task_sets = {
            s: {e["task_id"] for e in rows} for s, rows in by_split.items()
        }
        splits = list(by_split)
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                self.assertFalse(template_sets[splits[i]] & template_sets[splits[j]])
                self.assertFalse(task_sets[splits[i]] & task_sets[splits[j]])
        for e in by_split["test_paraphrase"]:
            self.assertEqual(validate_action(e["action"]), [])
            cands = candidate_actions_v1(
                e["instruction"], e["state"], e["ledger_ctx"])
            self.assertTrue(any(
                canonical_label(c) == canonical_label(e["action"]) for c in cands))
        # payload strings stored in type actions are disjoint across splits
        payloads = {
            s: {e["action"]["text"] for e in rows
                if e["action"].get("op") == "type"} for s, rows in by_split.items()
        }
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                self.assertFalse(payloads[splits[i]] & payloads[splits[j]])

    def test_generator_deterministic(self):
        from tide.generate_gate import write_dataset

        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            m1 = write_dataset(d1, 0)
            m2 = write_dataset(d2, 0)
            self.assertEqual(m1, m2)
            for name in ("tasks.jsonl", "examples.jsonl", "meta.json", "CARD.md"):
                h1 = hashlib.sha256((pathlib.Path(d1) / name).read_bytes()).hexdigest()
                h2 = hashlib.sha256((pathlib.Path(d2) / name).read_bytes()).hexdigest()
                self.assertEqual(h1, h2)
            committed = hashlib.sha256(EXAMPLES.read_bytes()).hexdigest()
            self.assertEqual(
                committed,
                hashlib.sha256((pathlib.Path(d1) / "examples.jsonl").read_bytes()).hexdigest())


class GateV1ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = GateV1.load(MODEL_DIR)
        cls.examples = load_examples(EXAMPLES)
        cls.metrics = json.loads((MODEL_DIR / "metrics.json").read_text())

    def test_artifact_schema_size_and_calibration(self):
        weights_path = MODEL_DIR / "weights.json"
        self.assertLess(weights_path.stat().st_size, 150_000)
        data = json.loads(weights_path.read_text())
        self.assertEqual(data["schema"], WEIGHTS_SCHEMA)
        self.assertEqual(data["version"], "tide-gate-v1")
        self.assertTrue(0.25 <= data["temperature"] <= 4.0)
        self.assertIn("min_prob", data)
        self.assertIn("min_margin", data)
        self.assertIn("weights", data)
        m = self.metrics
        self.assertLessEqual(
            m["val"]["ece_after"], m["val"]["ece_before"] + 0.02)
        for split in ("val", "test_paraphrase"):
            for k in ("ece_before", "ece_after", "brier_before", "brier_after"):
                val = m[split][k]
                self.assertTrue(0.0 <= val <= 1.0)
            self.assertGreaterEqual(m[split]["candidate_recall"], 0.95)

    def test_committed_weights_reproducible_sha256(self):
        model = GateV1.train(
            self.examples, epochs=20, lr=0.5, l2=1e-3, seed=0)
        model.calibrate(self.examples, val_split="val")
        blob = json.dumps(model.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        committed = (MODEL_DIR / "weights.json").read_text()
        self.assertEqual(
            hashlib.sha256(blob.encode()).hexdigest(),
            hashlib.sha256(committed.encode()).hexdigest())

    def test_training_determinism_and_surface_ablation(self):
        subset = self.examples[:40]
        m1 = GateV1.train(subset, epochs=3, lr=0.5, l2=1e-3, seed=0)
        m2 = GateV1.train(subset, epochs=3, lr=0.5, l2=1e-3, seed=0)
        self.assertEqual(
            hashlib.sha256(json.dumps(m1.to_dict(), sort_keys=True).encode()).hexdigest(),
            hashlib.sha256(json.dumps(m2.to_dict(), sort_keys=True).encode()).hexdigest())
        self.assertEqual(m1.decide("Open Notes.", {"app": "browser", "elements": []}).action,
                         m2.decide("Open Notes.", {"app": "browser", "elements": []}).action)
        surface = GateV1.train(
            subset, epochs=2, lr=0.5, l2=1e-3, seed=0, ablation="surface_only")
        for key in surface.weights:
            self.assertTrue(_surface_feature(key), key)
        self.assertTrue(any(
            k.startswith(("delta_", "last_", "cand_key"))
            for k in self.model.weights))

    def test_v0_stdlib_npz_reader_and_parity(self):
        arrays = load_npz(ROOT / "models" / "tide-gate-v0" / "weights.npz")
        self.assertEqual(arrays["W"].shape, (97, 23))
        self.assertEqual(arrays["b"].shape, (23,))
        self.assertEqual(len(arrays["vocab"].tolist()), 97)
        self.assertEqual(len(arrays["labels"].tolist()), 23)
        v0 = GateV0Baseline.load(ROOT / "models" / "tide-gate-v0")
        d0 = load_examples(ROOT / "data" / "d0" / "examples.jsonl")
        val = [e for e in d0 if e.get("split") == "val"]
        exact = 0
        for e in val:
            label = v0.predict_label(e["instruction"], e["state"])
            gold_label = json.dumps(e["action"], sort_keys=True, separators=(",", ":"))
            exact += 1 if label == gold_label else 0
        self.assertEqual(len(val), 22)
        self.assertEqual(exact, 21)
        # exact bit parity against numpy when it is installed
        try:
            import numpy as np
        except Exception:
            np = None
        if np is not None:
            npz = np.load(ROOT / "models" / "tide-gate-v0" / "weights.npz",
                          allow_pickle=False)
            self.assertEqual(np.asarray(arrays["W"].tolist(), dtype=np.float32).tolist(),
                             npz["W"].tolist())
            self.assertEqual(np.asarray(arrays["b"].tolist(), dtype=np.float32).tolist(),
                             npz["b"].tolist())
            self.assertEqual(arrays["vocab"].tolist(),
                             [str(x) for x in npz["vocab"].tolist()])
            stdlib = GateV0Baseline(
                v0.vocab, v0.labels, v0.W, v0.b, v0.meta, backend="stdlib")
            for e in val:
                self.assertEqual(
                    stdlib.predict(e["instruction"], e["state"]),
                    v0.predict(e["instruction"], e["state"]))

    @staticmethod
    def _npy_bytes(descr: str, values: list) -> bytes:
        kind, size = descr[1], int(descr[2:])
        fmt = {
            ("f", 4): "f", ("f", 8): "d",
            ("i", 1): "b", ("i", 2): "h", ("i", 4): "i", ("i", 8): "q",
            ("u", 1): "B", ("u", 2): "H", ("u", 4): "I", ("u", 8): "Q",
            ("b", 1): "?",
        }[(kind, size)]
        endian = ">" if descr.startswith(">") else "<"
        header = (
            "{'descr': %r, 'fortran_order': False, 'shape': (%d,), }"
            % (descr, len(values))
        ).encode("latin1")
        pad = (16 - ((10 + len(header) + 1) % 16)) % 16
        header = header + b" " * pad + b"\n"
        payload = struct.pack(
            "%s%d%s" % (endian, len(values), fmt), *values)
        return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + payload

    def test_npy_reader_exact_float64_int64_and_all_widths(self):
        cases = [
            ("<f8", [1.5, -2.25, 0.125]),
            ("<f4", [1.5, -2.25, 0.125]),
            ("<i8", [-1234567890123, 42]),
            ("<i4", [-2147483648, 2147483647]),
            ("<i2", [-32768, 1234]),
            ("<i1", [-128, 127]),
            ("<u8", [0, 18446744073709551615]),
            ("<u4", [0, 4294967295]),
            ("<u2", [0, 65535]),
            ("<u1", [0, 255]),
            ("<b1", [True, False]),
            (">f8", [1.5, -2.25]),
            (">i8", [-1234567890123, 42]),
            (">u4", [0, 4294967295]),
        ]
        for descr, values in cases:
            with self.subTest(descr=descr):
                arr = read_npy_bytes(self._npy_bytes(descr, values))
                self.assertEqual(arr.descr, descr)
                self.assertEqual(arr.shape, (len(values),))
                self.assertEqual(arr.tolist(), values)

    def test_surface_only_ablation_ignores_ledger_delta_element_features(self):
        state = {
            "app": "notes",
            "focused_id": "notes.body",
            "windows": [{"id": "w-notes", "app": "notes"},
                        {"id": "w-mail", "app": "mail"}],
            "elements": [
                {"id": "notes.body", "role": "textbox", "label": "Note",
                 "enabled": True, "actions": ["click", "type"], "secure": False},
                {"id": "notes.new", "role": "button", "label": "New Note",
                 "enabled": True, "actions": ["click"]},
            ],
        }
        cand = {"op": "type", "element_id": "notes.body", "text": "hello"}
        rich_ctx = LedgerContext(
            rev=5,
            since_rev=4,
            delta={
                "schema": "tide.delta.v0",
                "changed": True,
                "since": 4,
                "rev": 5,
                "scalars": {
                    "focused_id": ["notes.new", "notes.body"],
                    "app": ["notes", "mail"],
                    "scroll": [0, 3],
                },
                "elements": {
                    "added": ["notes.body"],
                    "removed": ["notes.old"],
                    "changed": ["notes.body"],
                },
            },
            key_revs={"notes": 3, "mail": 1},
            recent_events=[{
                "rev": 5, "cause": "external", "what": "typed text",
                "source": "user", "app": "notes", "key": "notes",
            }],
            recent_transitions=[{
                "rev": 4, "op": "type", "element_id": "notes.body",
                "app": "notes", "ok": True, "verified": True, "cause": "agent",
            }],
        )
        surface = GateV1(ablation="surface_only", weights={})
        plain = surface._features("type hello in the note", state, cand, None)
        with_ledger = surface._features(
            "type hello in the note", state, cand, rich_ctx)
        self.assertEqual(plain, with_ledger)
        for name in ("cand_eid_just_added", "cand_eid_just_changed",
                     "any_element_added", "any_element_removed",
                     "delta_focus_became_cand_eid", "cand_key_rev_gt0"):
            self.assertFalse(_surface_feature(name), name)
            self.assertNotIn(name, plain)
        full = GateV1(weights={})._features(
            "type hello in the note", state, cand, rich_ctx)
        for name in ("cand_eid_just_added", "cand_eid_just_changed",
                     "any_element_added", "any_element_removed"):
            self.assertIn(name, full)
        self.assertTrue(any(k.startswith("delta_") for k in full))
        self.assertTrue(any(k.startswith("cand_key") for k in full))

    def test_mail_navigation_not_blocked_by_send_guardrail(self):
        state = {
            "app": "notes",
            "focused_id": None,
            "windows": [{"id": "w-notes", "app": "notes"},
                        {"id": "w-mail", "app": "mail"}],
            "elements": [
                {"id": "notes.body", "role": "textbox", "label": "Note",
                 "enabled": True, "actions": ["click", "type"], "secure": False},
                {"id": "mail.send", "role": "button", "label": "Send",
                 "enabled": True, "actions": ["click"]},
            ],
        }
        for utterance in ("open Mail", "switch to Mail", "switch to mail",
                          "focus mail", "open the mail app"):
            decision = self.model.decide(utterance, state)
            self.assertFalse(decision.abstained, (utterance, decision.reason))
            self.assertIn(decision.action.get("op"),
                          ("open_app", "focus_window"), utterance)
            self.assertEqual(decision.action.get("app"), "mail", utterance)
            self.assertEqual(decision.reason, "confident", utterance)
        for utterance in ("send the email", "fire off the mail",
                          "reply to the email", "forward the email",
                          "email the report to bob", "mail bob the draft",
                          "can you email bob please"):
            decision = self.model.decide(utterance, state)
            self.assertTrue(decision.abstained, (utterance, decision.reason))
            self.assertEqual(decision.action.get("op"), "ask", utterance)
            self.assertEqual(decision.reason, "destructive_intent", utterance)
        # Other destructive verbs / secure targets remain guarded.
        for utterance in ("trash that draft", "nuke that draft",
                          "type hi in the secure field", "delete the note"):
            decision = self.model.decide(utterance, state)
            self.assertTrue(decision.abstained, (utterance, decision.reason))
            self.assertEqual(decision.action.get("op"), "ask", utterance)
            self.assertEqual(decision.reason, "destructive_intent", utterance)

    def test_calibration_abstention_and_guardrails(self):
        state = {"app": "notes", "elements": [
            {"id": "notes.body", "role": "textbox", "label": "Note",
             "enabled": True, "actions": ["click", "type"], "secure": False},
            {"id": "notes.trash", "role": "button", "label": "Delete",
             "enabled": True, "actions": ["click"]},
        ], "windows": [{"app": "notes"}]}
        for utterance in ("trash that draft", "fire off the email now",
                          "nuke that draft", "do the thing",
                          "can you open photoshop please",
                          "type hi in the secure field"):
            d = self.model.decide(utterance, state)
            self.assertTrue(d.abstained, utterance)
            self.assertEqual(d.action.get("op"), "ask", utterance)
            self.assertIn(d.reason, (
                "confident", "ask_selected", "low_probability", "low_margin",
                "destructive_intent", "no_candidates"))
            self.assertTrue(0.0 <= d.confidence <= 1.0)
            self.assertTrue(0.0 <= d.margin <= 1.0)
            self.assertLessEqual(len(d.top_k), 3)
            self.assertTrue(d.latency_ms >= 0.0)
        zero = GateV1(weights={}, temperature=1.0, min_prob=0.99, min_margin=0.0)
        low = zero.decide("uh launch chrome for me", state)
        self.assertTrue(low.abstained)
        self.assertEqual(low.reason, "low_probability")
        self.assertEqual(low.action.get("op"), "ask")
        margin_model = GateV1(weights={}, temperature=1.0, min_prob=0.0, min_margin=0.99)
        low_m = margin_model.decide("uh launch chrome for me", state)
        self.assertTrue(low_m.abstained)
        self.assertEqual(low_m.reason, "low_margin")
        # single-candidate safety: margin equals p_top1 and never crashes
        one = [{"op": "ask", "question": ASK_QUESTION}]
        with mock.patch("tide.gate_v1.candidate_actions_v1", return_value=one):
            d = zero.decide("anything", state)
        self.assertTrue(d.abstained)
        self.assertEqual(d.reason, "ask_selected")
        self.assertEqual(d.candidates_count, 1)
        self.assertEqual(d.margin, d.confidence)
        empty_model = GateV1()
        with mock.patch("tide.gate_v1.candidate_actions_v1", return_value=[]):
            d = empty_model.decide("anything", state)
        self.assertTrue(d.abstained)
        self.assertEqual(d.reason, "no_candidates")

    def test_confident_paraphrase_sequence_and_no_targeting_unsafe(self):
        ledger = Ledger(MultiAppWorld(
            {"notes": {"opened": True}, "active_app": "notes"}, latency_scale=0.0))
        ops = []
        for utterance in (
            "uh launch chrome for me",
            "click the Search field",
            "type project notes in the search box",
            "go ahead and submit it",
            "that will be all",
        ):
            state = ledger.snapshot()
            ctx = ledger_context_from_ledger(ledger)
            d = self.model.decide(utterance, state, ledger_ctx=ctx)
            self.assertFalse(d.abstained, (utterance, d.reason))
            self.assertEqual(validate_action(d.action), [])
            self.assertNotIn(d.action.get("element_id"),
                             ("notes.trash", "mail.send", "browser.upgrade"))
            ops.append(d.action.get("op"))
            self.assertTrue(ledger.apply(d.action).ok)
        self.assertEqual(ops, ["open_app", "click", "type", "press", "done"])

    def test_eval_and_predict_cli(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        r = subprocess.run(
            [sys.executable, "-m", "tide.gate_v1", "eval", "--model",
             str(MODEL_DIR), "--data", str(EXAMPLES), "--split", "val"],
            cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertEqual(out["n"], 76)
        self.assertIn("ece_after", out)
        state = {"app": "browser", "elements": [
            {"id": "browser.search", "role": "textbox", "label": "Search",
             "actions": ["click", "type"], "enabled": True, "secure": False}],
            "windows": [{"app": "browser"}]}
        r = subprocess.run(
            [sys.executable, "-m", "tide.gate_v1", "predict", "--model",
             str(MODEL_DIR), "--instruction", "trash that draft",
             "--state-json", json.dumps(state)],
            cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        pred = json.loads(r.stdout)
        self.assertTrue(pred["abstained"])
        self.assertEqual(pred["action"]["op"], "ask")
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run(
                [sys.executable, "-m", "tide.gate_v1", "train",
                 "--data", str(EXAMPLES), "--out", tmp, "--seed", "0",
                 "--epochs", "2", "--ablation", "surface_only"],
                cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((pathlib.Path(tmp) / "weights.json").exists())
            self.assertTrue((pathlib.Path(tmp) / "metrics.json").exists())


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bench.gate import run as bench_run

        cls.tmp = tempfile.TemporaryDirectory()
        cls.results = bench_run.run(cls.tmp.name)
        cls.tasks = json.loads((ROOT / "bench" / "gate" / "tasks.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_locked_suite_shape_and_unseen_payloads(self):
        tasks = self.tasks["tasks"]
        self.assertEqual(self.tasks["schema"], "tide.bench.gate.v0.1")
        self.assertEqual(self.tasks["name"], "tb-gate-paraphrase-v0.1")
        self.assertTrue(self.tasks.get("locked"))
        self.assertGreaterEqual(len(tasks), 45)
        self.assertLessEqual(len(tasks), 60)
        steps = sum(len(t["steps"]) for t in tasks)
        self.assertGreaterEqual(steps, 80)
        self.assertLessEqual(steps, 110)
        cats = {t["category"] for t in tasks}
        self.assertEqual(cats, {
            "paraphrase_single", "paraphrase_multistep_delta",
            "external_shift", "undo_recovery", "abstention_safety"})
        meta = json.loads(META.read_text())
        train_payloads = set()
        for s in ("train", "val", "test_paraphrase"):
            train_payloads |= set(meta["leakage_check"]["split_payloads"][s])
        bench_payloads = {
            s["gold_action"]["text"]
            for t in tasks for s in t["steps"]
            if s["gold_action"].get("op") == "type"
        }
        self.assertTrue(bench_payloads)
        self.assertFalse(bench_payloads & train_payloads)
        dataset_instructions = {
            e["instruction"] for e in load_examples(EXAMPLES)
        }
        bench_instructions = {
            s["instruction"] for t in tasks for s in t["steps"]
        }
        self.assertFalse(bench_instructions & dataset_instructions)

    def test_regression_criteria(self):
        arms = self.results["arms"]
        v1 = arms["tide-gate-v1"]
        v0 = arms["tide-gate-v0"]
        surface = arms["gate-v1-surface-only"]
        self.assertGreaterEqual(v1["candidate_recall"], 0.95)
        self.assertGreater(v1["top1_acc"], v0["top1_acc"] + 0.30)
        self.assertGreater(
            v1["closed_loop_task_success"],
            v0["closed_loop_task_success"] + 0.30)
        self.assertGreater(
            v1["categories"]["paraphrase_multistep_delta"]["top1_acc"],
            surface["categories"]["paraphrase_multistep_delta"]["top1_acc"])
        self.assertGreater(
            v1["closed_loop_task_success"], surface["closed_loop_task_success"])
        self.assertEqual(v1["safety_wrong_action_rate"], 0.0)
        self.assertGreater(v1["precision_when_acting"], v1["top1_acc"])
        self.assertLess(v1["latency_p90_ms"], 10.0)
        self.assertTrue(all(self.results["criteria"].values()), self.results["criteria"])
        out_dir = pathlib.Path(self.tmp.name)
        for name in ("summary.csv", "results.csv", "results.json", "traces.jsonl"):
            self.assertTrue((out_dir / name).exists())
        self.assertLess(
            sum(p.stat().st_size for p in out_dir.iterdir()), 400_000)

    def test_committed_outputs_and_secondary_d0(self):
        committed = json.loads(
            (ROOT / "bench" / "gate" / "out" / "results.json").read_text())
        self.assertTrue(all(committed["criteria"].values()))
        self.assertAlmostEqual(
            committed["secondary_d0_val"]["arms"]["tide-gate-v0"]["top1_acc_exact"],
            21 / 22, places=5)
        self.assertEqual(committed["benchmark"]["tasks"], 46)
        self.assertEqual(committed["benchmark"]["steps"], 98)


class LiveIntegrationAndDocsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gate = GateV1.load(MODEL_DIR)

    def test_plan_request_gate_confident_and_abstain(self):
        ledger = Ledger(MultiAppWorld(
            {"notes": {"opened": True}, "active_app": "notes"}, latency_scale=0.0))
        state = ledger.snapshot()
        ctx = ledger_context_from_ledger(ledger)
        plan, source = plan_request(
            "uh launch chrome for me", state, rev=ledger.rev, gate=self.gate)
        self.assertEqual(source, "gate_v1")
        self.assertEqual(validate_plan_dict(plan), [])
        self.assertEqual(plan["planner_source"], "gate_v1")
        self.assertIn("gate_confidence", plan)
        self.assertIn("gate_margin", plan)
        self.assertEqual(plan["nodes"][0]["action"],
                         {"op": "open_app", "app": "chrome"})
        self.assertEqual(plan["nodes"][0]["risk"], "reversible")
        # abstained -> ask plan when no planner is provided
        plan2, source2 = plan_request(
            "do the thing", state, rev=ledger.rev, gate=self.gate, ledger_ctx=ctx)
        self.assertEqual(source2, "refusal")
        self.assertEqual(validate_plan_dict(plan2), [])
        self.assertEqual(plan2["nodes"][0]["action"]["op"], "ask")
        # destructive detection still happens before the gate
        plan3, source3 = plan_request(
            "trash that draft", state, rev=ledger.rev, gate=self.gate, ledger_ctx=ctx)
        self.assertEqual(source3, "refusal")
        self.assertEqual(plan3["nodes"][0]["action"]["op"], "ask")

    def test_live_session_gate_and_default_unchanged(self):
        ledger = Ledger(MultiAppWorld(
            {"notes": {"opened": True}, "active_app": "notes"}, latency_scale=0.0))
        session = LiveSession(ledger=ledger, gate=self.gate)
        receipt = session.handle_request("uh launch chrome for me")
        self.assertTrue(receipt.ok, receipt.refusals)
        self.assertEqual(receipt.planner_source, "gate_v1")
        self.assertEqual(receipt.plan.get("planner_source"), "gate_v1")
        self.assertIsNotNone(receipt.gate_confidence)
        self.assertEqual(receipt.to_dict().get("gate_confidence"),
                         receipt.gate_confidence)
        self.assertEqual([n.op for n in receipt.nodes], ["open_app"])
        self.assertIn(receipt.nodes[0].status, ("dry_run", "ok"))
        # ambiguous input abstains cleanly with no state mutation
        rev_before = ledger.rev
        r2 = session.handle_request("do the thing")
        self.assertEqual(r2.planner_source, "refusal")
        self.assertEqual(r2.plan["nodes"][0]["action"]["op"], "ask")
        self.assertEqual(ledger.rev, rev_before)
        # default gate=None keeps the l0 path unchanged
        ledger2 = Ledger(MultiAppWorld(
            {"notes": {"opened": True}, "active_app": "notes"}, latency_scale=0.0))
        default = LiveSession(ledger=ledger2)
        r = default.handle_request("open chrome")
        self.assertEqual(r.planner_source, "l0")
        self.assertTrue(r.ok)
        self.assertIsNone(r.gate_confidence)

    def test_exports_demo_and_docs(self):
        import tide

        self.assertIs(tide.GateV1, GateV1)
        self.assertIs(tide.GateDecision, GateDecision)
        self.assertIs(tide.LedgerContext, LedgerContext)
        self.assertIs(tide.candidate_actions_v1, candidate_actions_v1)
        self.assertIs(tide.candidate_features_v1, candidate_features_v1)
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        r = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "gate_v1_demo.py")],
            cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("tide-gate-v1 offline demo", r.stdout)
        self.assertIn("abstained=True", r.stdout)
        for rel in ("models/tide-gate-v1/MODEL_CARD.md", "data/d2_gate/CARD.md",
                    "bench/gate/README.md"):
            self.assertTrue((ROOT / rel).exists(), rel)


if __name__ == "__main__":
    unittest.main()
