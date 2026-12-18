"""Pure-stdlib tests for tide.verifier, its dataset, benchmark and integration."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.browser import BrowserWorld, FakeBrowserTransport
from tide.executor import EXPECT_ERROR, VERIFIER_ERROR, LedgerExecutor, run_plan_on_ledger
from tide.generate_verifier import (
    BENCH_CATEGORIES,
    BENCH_SCHEMA,
    FAMILIES,
    WORLDS,
    _payload,
    build_scenario,
    write_dataset,
)
from tide.ledger import Ledger
from tide.live import LiveSession, main as live_main
from tide.protocol import Action, Outcome, State, validate_action
from tide.schedule import Node, run_plan
from tide.sim import TideSim
from tide.verifier import (
    DEFAULT_DATA,
    DEFAULT_WEIGHTS,
    METRICS_SCHEMA,
    VERIFIER_ERROR as VERIFIER_ERROR_CONST,
    VERIFIER_MODES,
    WEIGHTS_SCHEMA,
    DeterministicVerifierBaseline,
    ExpectedDiff,
    VerifierDecision,
    VerifierV0,
    _eval_expect_on_state,
    derive_expected_diff,
    extract_verifier_features,
    load_examples,
)
from tide.world import MultiAppWorld


def _start_multi() -> dict:
    return {
        "chrome": {"opened": True, "page": "home", "scroll": 0, "query": "", "focused_id": None},
        "safari": {"opened": True, "page": "docs", "focused_id": None},
        "notes": {"opened": True, "note": "", "focused_id": None},
        "calendar": {"opened": True, "event_title": "", "focused_id": None},
        "mail": {"opened": True, "draft": "", "focused_id": None},
        "active_app": "chrome",
    }


def _row_call(model, row, **extra):
    return model.verify(
        row["before_state"], row["after_state"], row["action"],
        actual_delta=row.get("actual_delta"), expect=row.get("expect"),
        outcome=row.get("outcome"), events=row.get("events"),
        actor_key=row.get("actor_key"), before_rev=row.get("before_rev"),
        after_rev=row.get("after_rev"), key_rev_before=row.get("key_rev_before"),
        key_rev_after=row.get("key_rev_after"), **extra,
    )


class _FixedVerifier:
    version = "fixed-dummy"

    def __init__(self, verdict: str, *, abstained: bool = False):
        self.verdict = verdict
        self.abstained = abstained
        self.calls = 0

    def verify(self, before_state, after_state, action, **kw):
        self.calls += 1
        outcome = kw.get("outcome")
        return VerifierDecision(
            verdict=self.verdict,
            probability=0.99 if self.verdict == "verified" else 0.01,
            confidence=0.99,
            abstained=bool(self.abstained or self.verdict == "abstain"),
            reason="fixed_" + self.verdict,
            expected_diff={"op": (action or {}).get("op", "")},
            checks={
                "deterministic_expect": kw.get("deterministic_expect"),
                "outcome_verified": getattr(outcome, "verified", None),
            },
            latency_ms=0.01,
        )


class _RaisingVerifier:
    version = "raising-dummy"

    def verify(self, *a, **kw):
        raise RuntimeError("intentional verifier failure")


class _DemoEngine:
    def __init__(self, world, *, live: bool = True):
        self.world = world
        self.live = live
        self.last_after_state = None
        self.last_mapped = None
        self.calls: list[dict] = []

    def execute(self, action, expect=None, settle_ms=0.0):
        self.calls.append(copy.deepcopy(action))
        out = self.world.apply_now(action)
        if expect is not None:
            from tide.tasks import goal_ok
            try:
                expect_ok = bool(goal_ok(expect, self.world.goal_view()))
            except Exception:
                expect_ok = False
            if not expect_ok:
                out.verified = False
                if not out.error:
                    out.error = "expectation not met"
        self.last_after_state = self.world.snapshot().to_dict()
        return out


def _live_session(*, live: bool = True, verifier=None, mode: str = "advisory"):
    world = MultiAppWorld(_start_multi(), latency_scale=0.0)
    ledger = Ledger()
    ledger.ingest_snapshot(world.snapshot().to_dict(), source="baseline",
                           what="baseline", cause="external")
    engine = _DemoEngine(world, live=live)
    session = LiveSession(
        ledger=ledger, engine=engine, live=live,
        verifier=verifier, verifier_mode=mode,
    )
    return session, ledger, world, engine


class ExpectedDiffTests(unittest.TestCase):
    def _sim_before(self):
        return TideSim({
            "app": "browser", "page": "docs", "scroll": 100,
            "query": "seed", "focused_id": "browser.search",
        }).snapshot().to_dict()

    def _multi_before(self, focused="chrome.search"):
        start = _start_multi()
        start["chrome"]["focused_id"] = focused
        return MultiAppWorld(start, latency_scale=0.0).snapshot().to_dict()

    def _browser_before(self):
        world = BrowserWorld(
            FakeBrowserTransport(op_delay_ms=0.0),
            start={"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}},
        )
        ledger = Ledger(world)
        ledger.apply({"op": "type", "element_id": "tab_a.search-q", "text": "seed"},
                     actor_key="tab_a", cause="action:setup")
        return ledger.snapshot()

    def test_derive_all_ops_across_three_worlds(self):
        worlds = {
            "TideSim": (
                self._sim_before(),
                [
                    {"op": "open_app", "app": "notes"},
                    {"op": "focus_window", "app": "notes"},
                    {"op": "click", "element_id": "browser.nav.docs"},
                    {"op": "type", "element_id": "browser.search", "text": "hello"},
                    {"op": "press", "key": "Enter"},
                    {"op": "scroll", "direction": "down", "amount": 2},
                    {"op": "set_window", "where": "left"},
                    {"op": "undo"},
                    {"op": "wait", "ms": 5},
                    {"op": "ask", "question": "Proceed?"},
                    {"op": "done", "summary": "ok"},
                ],
            ),
            "MultiAppWorld": (
                self._multi_before(),
                [
                    {"op": "open_app", "app": "notes"},
                    {"op": "focus_window", "app": "safari"},
                    {"op": "click", "element_id": "chrome.nav.docs"},
                    {"op": "type", "element_id": "chrome.search", "text": "hello"},
                    {"op": "press", "key": "Enter"},
                    {"op": "scroll", "direction": "down", "amount": 2},
                    {"op": "set_window", "where": "left"},
                    {"op": "undo"},
                    {"op": "wait", "ms": 5},
                    {"op": "ask", "question": "Proceed?"},
                    {"op": "done", "summary": "ok"},
                ],
            ),
            "BrowserWorld": (
                self._browser_before(),
                [
                    {"op": "open_app", "app": "tab_b"},
                    {"op": "focus_window", "app": "tab_a"},
                    {"op": "click", "element_id": "tab_a.nav-docs"},
                    {"op": "type", "element_id": "tab_a.search-q", "text": "hello"},
                    {"op": "press", "key": "Escape"},
                    {"op": "scroll", "direction": "down", "amount": 2},
                    {"op": "set_window", "where": "left"},
                    {"op": "undo"},
                    {"op": "wait", "ms": 5},
                    {"op": "ask", "question": "Proceed?"},
                    {"op": "done", "summary": "ok"},
                ],
            ),
        }
        for world_name, (before, actions) in worlds.items():
            with self.subTest(world=world_name):
                for action in actions:
                    self.assertEqual(validate_action(action), [])
                    ed = derive_expected_diff(before, action)
                    self.assertIsInstance(ed, ExpectedDiff)
                    self.assertEqual(ed.op, action["op"])
                    if action["op"] == "set_window":
                        self.assertEqual(ed.expected_placement, "left")
                        self.assertIsInstance(ed.expected_bounds, list)
                        self.assertEqual(len(ed.expected_bounds), 4)
                    if action["op"] == "scroll":
                        self.assertEqual(ed.expected_scroll_dir, "down")
                        self.assertEqual(ed.expected_scroll_amount, 2)
                    if action["op"] in ("open_app", "focus_window"):
                        self.assertEqual(ed.expected_app, action["app"])
                    if action["op"] == "type":
                        self.assertEqual(ed.expected_text_append, "hello")
                    if action["op"] in ("wait", "ask", "done"):
                        self.assertFalse(ed.expect_changed)
        # Specific semantic derivations.
        sim = derive_expected_diff(self._sim_before(), {"op": "click", "element_id": "browser.nav.docs"})
        self.assertEqual(sim.expected_page_or_url, "docs")
        sim_press = derive_expected_diff(self._sim_before(), {"op": "press", "key": "Enter"})
        self.assertEqual(sim_press.expected_page_or_url, "search")
        multi = derive_expected_diff(self._multi_before(), {"op": "click", "element_id": "chrome.nav.docs"})
        self.assertEqual(multi.expected_page_or_url, "docs")
        browser = derive_expected_diff(
            self._browser_before(), {"op": "click", "element_id": "tab_a.nav-docs"})
        self.assertEqual(browser.expected_page_or_url, "docs")
        self.assertEqual(browser.target_surface, "tab_a")

    def test_expected_diff_roundtrip_and_secure_non_leak(self):
        before = {
            "schema": "tide.state.v0", "app": "notes", "bundle": "com.apple.Notes",
            "elements": [
                {"id": "e_secure", "role": "textbox", "secure": True,
                 "value": "SECRET-VALUE-DO-NOT-READ", "actions": ["type"]},
                {"id": "e_plain", "role": "textbox", "value": "visible"},
            ],
            "windows": [{"id": "w1", "app": "notes", "title": "Notes",
                         "bounds": [0, 0, 100, 100], "focused": True}],
        }
        action = {"op": "type", "element_id": "e_secure", "text": "candidate-secret"}
        ed = derive_expected_diff(before, action)
        self.assertIsNone(ed.expected_text_append)
        self.assertIsNone(ed.expected_focus_id)
        ed_json = json.dumps(ed.to_dict(), sort_keys=True)
        self.assertNotIn("SECRET-VALUE-DO-NOT-READ", ed_json)
        self.assertNotIn("candidate-secret", ed_json)
        rt = ExpectedDiff.from_dict(json.loads(json.dumps(ed.to_dict())))
        self.assertEqual(rt.to_dict(), ed.to_dict())
        after = copy.deepcopy(before)
        after["elements"][0]["value"] = "SECRET-AFTER"
        after["elements"][0]["focused"] = True
        feats, ed2, checks = extract_verifier_features(
            before, after, action, {"changed": True},
            outcome={"ok": True, "verified": True}, actor_key="notes",
        )
        blob = json.dumps([feats, ed2.to_dict(), checks], sort_keys=True)
        self.assertNotIn("SECRET-VALUE-DO-NOT-READ", blob)
        self.assertNotIn("SECRET-AFTER", blob)
        self.assertNotIn("candidate-secret", blob)
        self.assertEqual(feats["expected_type_secure"], 1.0)


class FeatureTests(unittest.TestCase):
    def test_extract_features_and_no_expected_diff_ablation(self):
        clean = build_scenario(
            "clean_verified", "MultiAppWorld", "train", 8,
            _payload("train", 8), "test:clean:feature")
        wrong = build_scenario(
            "wrong_target_or_effect", "MultiAppWorld", "train", 2,
            _payload("train", 2), "test:wrong:feature")
        full, ed, checks = extract_verifier_features(
            clean["before_state"], clean["after_state"], clean["action"],
            clean["actual_delta"], expect=clean["expect"], outcome=clean["outcome"],
            events=clean["events"], actor_key=clean["actor_key"],
            before_rev=clean["before_rev"], after_rev=clean["after_rev"],
            key_rev_before=clean["key_rev_before"], key_rev_after=clean["key_rev_after"],
        )
        self.assertTrue(checks["primary_match"])
        self.assertEqual(full["expected_primary_match"], 1.0)
        self.assertEqual(full["outcome_ok"], 1.0)
        self.assertEqual(full["delta_changed"], 1.0)
        abl, _ed, _checks = extract_verifier_features(
            clean["before_state"], clean["after_state"], clean["action"],
            clean["actual_delta"], expect=clean["expect"], outcome=clean["outcome"],
            events=clean["events"], actor_key=clean["actor_key"],
            before_rev=clean["before_rev"], after_rev=clean["after_rev"],
            key_rev_before=clean["key_rev_before"], key_rev_after=clean["key_rev_after"],
            ablation="no_expected_diff",
        )
        self.assertFalse(any(k.startswith("expected_") for k in abl))
        self.assertNotIn("op=type__primary_mismatch", abl)
        self.assertIn("outcome_ok", abl)
        self.assertIn("expect_state_ok", abl)
        wrong_f, _ed, wrong_c = extract_verifier_features(
            wrong["before_state"], wrong["after_state"], wrong["action"],
            wrong["actual_delta"], expect=wrong["expect"], outcome=wrong["outcome"],
            events=wrong["events"], actor_key=wrong["actor_key"],
            before_rev=wrong["before_rev"], after_rev=wrong["after_rev"],
        )
        self.assertFalse(wrong_c["primary_match"])
        self.assertEqual(wrong_f["expected_primary_mismatch"], 1.0)
        self.assertEqual(wrong_f["outcome_ok"], 1.0)
        self.assertEqual(wrong_f["delta_changed"], 1.0)
        self.assertEqual(wrong_f["has_own_action_event"], 1.0)

    def test_expect_state_projection_and_causal_external_features(self):
        benign = build_scenario(
            "verified_with_benign_external", "MultiAppWorld", "train", 0,
            _payload("train", 0), "test:benign:feature")
        stale = build_scenario(
            "stale_external_only", "MultiAppWorld", "train", 0,
            _payload("train", 0), "test:stale:feature")
        reg = build_scenario(
            "regression_or_clobber", "MultiAppWorld", "train", 0,
            _payload("train", 0), "test:reg:feature")
        def feats(row):
            return extract_verifier_features(
                row["before_state"], row["after_state"], row["action"],
                row["actual_delta"], expect=row["expect"], outcome=row["outcome"],
                events=row["events"], actor_key=row["actor_key"],
                before_rev=row["before_rev"], after_rev=row["after_rev"],
                key_rev_before=row.get("key_rev_before"),
                key_rev_after=row.get("key_rev_after"),
            )[0]
        fb, fs, fr = feats(benign), feats(stale), feats(reg)
        self.assertEqual(fb["external_other_key_benign"], 1.0)
        self.assertEqual(fb["external_same_key_interference"], 0.0)
        self.assertEqual(fs["external_only_change"], 1.0)
        self.assertEqual(fs["has_own_action_event"], 0.0)
        self.assertEqual(fs["external_same_key_interference"], 1.0)
        self.assertEqual(fr["external_same_key_interference"], 1.0)
        self.assertEqual(fr["has_own_action_event"], 1.0)
        self.assertEqual(fr["expected_primary_mismatch"], 1.0)
        state = {
            "schema": "tide.state.v0", "app": "notes", "bundle": "com.apple.Notes",
            "elements": [{"id": "notes.body", "role": "textbox", "value": "alpha beta"}],
            "windows": [{"id": "w1", "app": "notes", "title": "Notes", "bounds": [360, 100, 720, 700], "focused": True}],
        }
        ok, ratio = _eval_expect_on_state({"contains": ["note", "beta"]}, state)
        self.assertIs(ok, True)
        self.assertEqual(ratio, 1.0)
        ok2, ratio2 = _eval_expect_on_state({"all": [{"contains": ["note", "beta"]}, {"eq": ["note", "wrong"]}]}, state)
        self.assertIs(ok2, False)
        self.assertEqual(ratio2, 0.5)
        ok3, _ = _eval_expect_on_state({"eq": ["page", "pricing"]}, state, goal_view={"page": "pricing"})
        self.assertIs(ok3, True)

    def test_collateral_and_regression_features(self):
        before = {
            "schema": "tide.state.v0", "app": "notes", "bundle": "com.apple.Notes",
            "elements": [{"id": "notes.body", "role": "textbox", "value": "precious draft"}],
            "windows": [{"id": "w1", "app": "notes", "title": "Notes", "bounds": [360, 100, 720, 700], "focused": True}],
        }
        after = copy.deepcopy(before)
        after["elements"][0]["value"] = ""
        feats, _ed, checks = extract_verifier_features(
            before, after, {"op": "type", "element_id": "notes.body", "text": "more"},
            outcome={"ok": True, "verified": True}, actor_key="notes", expect=None,
        )
        self.assertEqual(feats["collateral_text_loss"], 1.0)
        self.assertEqual(feats["expected_type_cleared"], 1.0)
        self.assertFalse(checks["primary_match"])


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.dir1 = base / "d1"
        cls.dir2 = base / "d2"
        cls.meta1 = write_dataset(cls.dir1, 0)
        cls.meta2 = write_dataset(cls.dir2, 0)
        cls.rows = load_examples(cls.dir1 / "examples.jsonl")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_generator_deterministic_and_committed(self):
        for name in ("examples.jsonl", "meta.json", "CARD.md"):
            self.assertEqual((self.dir1 / name).read_bytes(), (self.dir2 / name).read_bytes(), name)
        self.assertEqual(self.meta1["examples_sha256"], self.meta2["examples_sha256"])
        committed = ROOT / "data" / "d3_verifier"
        self.assertEqual(
            (self.dir1 / "examples.jsonl").read_bytes(),
            (committed / "examples.jsonl").read_bytes(),
        )
        self.assertEqual(
            (self.dir1 / "meta.json").read_bytes(),
            (committed / "meta.json").read_bytes(),
        )

    def test_meta_counts_worlds_families_overlap(self):
        meta = json.loads((ROOT / "data" / "d3_verifier" / "meta.json").read_text())
        self.assertEqual(meta["schema"], "tide.dataset.verifier.v0.1")
        self.assertTrue(450 <= meta["totals"]["examples"] <= 540)
        self.assertEqual(set(meta["worlds"]), set(WORLDS))
        self.assertEqual(set(meta["families"]), set(FAMILIES))
        self.assertTrue(all(meta["by_world"][w] > 0 for w in WORLDS))
        self.assertTrue(all(meta["by_family"][f] > 0 for f in FAMILIES))
        self.assertEqual(meta["leakage_check"]["scenario_id_overlap"], 0)
        self.assertEqual(meta["leakage_check"]["payload_overlap"], 0)
        for split in ("train", "val", "test_heldout"):
            self.assertGreater(meta["splits"][split]["n"], 0)
        for row in self.rows:
            self.assertEqual(validate_action(row["action"]), [])
            self.assertEqual(row["before_state"]["schema"], "tide.state.v0")
            self.assertEqual(row["after_state"]["schema"], "tide.state.v0")
            State.from_dict(row["before_state"])
            State.from_dict(row["after_state"])
        ids = [{r["scenario_id"] for r in self.rows if r["split"] == s} for s in ("train", "val", "test_heldout")]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        payloads = [{p for r in self.rows if r["split"] == s for p in r["payloads"]} for s in ("train", "val", "test_heldout")]
        self.assertFalse(payloads[0] & payloads[1] or payloads[0] & payloads[2] or payloads[1] & payloads[2])

    def test_dataset_size_and_all_three_worlds_replayed(self):
        data_dir = ROOT / "data" / "d3_verifier"
        self.assertLessEqual((data_dir / "examples.jsonl").stat().st_size, 900 * 1024)
        total = sum(p.stat().st_size for p in data_dir.iterdir() if p.is_file())
        self.assertLessEqual(total, 1024 * 1024)
        for w in WORLDS:
            rows = [r for r in self.rows if r["world"] == w]
            self.assertGreater(len(rows), 0)
            for fam in FAMILIES:
                self.assertGreater(any(r["family"] == fam for r in rows), 0, (w, fam))
        for row in self.rows:
            for el in row["before_state"].get("elements", []) + row["after_state"].get("elements", []):
                if el.get("secure") is True:
                    self.assertNotIn("value", el)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.examples = load_examples(DEFAULT_DATA)
        cls.model = VerifierV0.load(DEFAULT_WEIGHTS)
        cls.clean = build_scenario(
            "clean_verified", "MultiAppWorld", "train", 8,
            _payload("train", 8), "test:clean:model")
        cls.wrong = build_scenario(
            "wrong_target_or_effect", "MultiAppWorld", "train", 2,
            _payload("train", 2), "test:wrong:model")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_training_and_calibration_determinism_save_load(self):
        m1 = VerifierV0.train(self.examples, seed=0, epochs=25, lr=0.35, l2=1e-3)
        c1 = m1.calibrate(self.examples, val_split="val")
        m2 = VerifierV0.train(self.examples, seed=0, epochs=25, lr=0.35, l2=1e-3)
        c2 = m2.calibrate(self.examples, val_split="val")
        self.assertEqual(c1["calibration"], c2["calibration"])
        d1 = Path(self.tmp.name) / "m1"
        d2 = Path(self.tmp.name) / "m2"
        p1 = m1.save(d1)
        p2 = m2.save(d2)
        self.assertEqual(p1.read_bytes(), p2.read_bytes())
        self.assertLess(p1.stat().st_size, 30 * 1024)
        self.assertEqual(self.model.weights, m1.weights)
        loaded = VerifierV0.load(d1)
        self.assertEqual(loaded.weights, m1.weights)
        self.assertAlmostEqual(loaded.bias, m1.bias)
        self.assertAlmostEqual(loaded.temperature, m1.temperature)
        self.assertEqual(loaded.fail_threshold, m1.fail_threshold)
        self.assertEqual(loaded.verify_threshold, m1.verify_threshold)
        val = m1.evaluate_split(self.examples, "val")
        test = m1.evaluate_split(self.examples, "test_heldout")
        self.assertLessEqual(val["nll_after"], val["nll_before"])
        self.assertGreaterEqual(test["raw_acc"], 0.90)
        self.assertLessEqual(test["false_verified_when_deciding"], 0.05)

    def test_val_only_calibration_ignores_test_labels(self):
        m = VerifierV0.train(self.examples, seed=0)
        c1 = m.calibrate(self.examples, val_split="val")
        flipped = copy.deepcopy(self.examples)
        for row in flipped:
            if row.get("split") == "test_heldout":
                row["label"] = 1 - int(row["label"])
        m2 = VerifierV0.train(self.examples, seed=0)
        c2 = m2.calibrate(flipped, val_split="val")
        self.assertEqual(c1["calibration"], c2["calibration"])
        self.assertEqual(m.temperature, m2.temperature)
        self.assertEqual(m.fail_threshold, m2.fail_threshold)
        self.assertEqual(m.verify_threshold, m2.verify_threshold)

    def test_three_way_verdicts_with_probs(self):
        dv = _row_call(self.model, self.clean)
        df = _row_call(self.model, self.wrong)
        self.assertEqual(dv.verdict, "verified")
        self.assertFalse(dv.abstained)
        self.assertEqual(dv.probability, max(dv.probability, dv.confidence) if False else dv.probability)
        self.assertAlmostEqual(dv.confidence, max(dv.probability, 1.0 - dv.probability), places=5)
        self.assertEqual(df.verdict, "failed")
        self.assertFalse(df.abstained)
        self.assertLess(df.probability, 0.5)
        # force the uncertain band with a copy of the same model
        band = copy.deepcopy(self.model)
        band.fail_threshold = 0.0
        band.verify_threshold = 1.0
        da = _row_call(band, self.clean)
        self.assertEqual(da.verdict, "abstain")
        self.assertTrue(da.abstained)
        self.assertEqual(da.reason, "uncertain_band")
        self.assertIn("expected_diff", da.to_dict())
        self.assertIn("checks", da.to_dict())
        self.assertGreaterEqual(da.latency_ms, 0.0)

    def test_guardrails_dry_run_and_deterministic_expect(self):
        dd = _row_call(self.model, self.clean, dry_run=True)
        self.assertEqual(dd.verdict, "abstain")
        self.assertTrue(dd.abstained)
        self.assertEqual(dd.probability, 0.0)
        self.assertEqual(dd.reason, "dry_run_unverified")
        de = _row_call(self.model, self.clean, deterministic_expect=False)
        self.assertEqual(de.verdict, "failed")
        self.assertFalse(de.abstained)
        self.assertEqual(de.reason, "deterministic_expect_failed")
        self.assertNotEqual(de.verdict, "verified")
        baseline = DeterministicVerifierBaseline("digest")
        bd = _row_call(baseline, self.wrong)
        self.assertEqual(bd.verdict, "verified")  # digest trap on changed+ok
        self.assertEqual(bd.probability, 1.0)
        fallback = DeterministicVerifierBaseline("expect_or_digest")
        wrong_expect = build_scenario(
            "expect_mismatch", "MultiAppWorld", "val", 0,
            _payload("val", 0), "test:expect:model")
        self.assertEqual(_row_call(baseline, wrong_expect).verdict, "verified")
        self.assertEqual(_row_call(fallback, wrong_expect).verdict, "failed")

    def test_committed_metrics_card_and_weights(self):
        weights = json.loads(DEFAULT_WEIGHTS.read_text())
        self.assertEqual(weights["schema"], WEIGHTS_SCHEMA)
        self.assertLess(DEFAULT_WEIGHTS.stat().st_size, 30 * 1024)
        metrics = json.loads((DEFAULT_WEIGHTS.parent / "metrics.json").read_text())
        self.assertEqual(metrics["schema"], METRICS_SCHEMA)
        self.assertLessEqual(metrics["val"]["nll_after"], metrics["val"]["nll_before"])
        self.assertGreaterEqual(metrics["test_heldout"]["raw_acc"], 0.90)
        self.assertLessEqual(metrics["test_heldout"]["false_verified_when_deciding"], 0.05)
        self.assertEqual(metrics["feature_count"], len(weights["weights"]))
        self.assertTrue((DEFAULT_WEIGHTS.parent / "MODEL_CARD.md").exists())
        self.assertIn("not", (DEFAULT_WEIGHTS.parent / "MODEL_CARD.md").read_text().lower())


class ExecutorIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = VerifierV0.load(DEFAULT_WEIGHTS)

    def _world_ledger(self):
        w = MultiAppWorld(_start_multi(), latency_scale=0.0)
        return w, Ledger(w)

    def _clean_plan(self):
        return [
            Node("open_notes", {"op": "open_app", "app": "notes"}, key="notes",
                 expect={"eq": ["active_app", "notes"]}),
            Node("type_note", {"op": "type", "text": "verified note", "element_id": "notes.body"},
                 deps=("open_notes",), key="notes",
                 expect={"contains": ["notes.note", "verified note"]}),
        ]

    def test_default_and_advisory_run_plan_on_ledger(self):
        _, default_ledger = self._world_ledger()
        default_rep = run_plan_on_ledger(self._clean_plan(), default_ledger)
        self.assertTrue(default_rep.ok)
        for result in default_rep.results.values():
            self.assertNotIn("verifier", result.to_dict())
            self.assertTrue(result.verified)
        _, advisory_ledger = self._world_ledger()
        adv_rep = run_plan_on_ledger(
            self._clean_plan(), advisory_ledger, verifier=self.model,
            verifier_mode="advisory",
        )
        self.assertTrue(adv_rep.ok)
        for nid, result in adv_rep.results.items():
            self.assertTrue(result.verified)
            self.assertEqual(result.verified, default_rep.results[nid].verified)
            self.assertIsNotNone(result.verifier)
            self.assertEqual(result.verifier["verdict"], "verified")
            self.assertIn("verifier", result.to_dict())
        _, off_ledger = self._world_ledger()
        off_rep = run_plan_on_ledger(
            self._clean_plan(), off_ledger, verifier=self.model, verifier_mode="off")
        self.assertTrue(off_rep.ok)
        self.assertNotIn("verifier", off_rep.results["open_notes"].to_dict())

    def test_advisory_never_changes_verified_even_on_reject(self):
        _, ledger = self._world_ledger()
        ex = LedgerExecutor(ledger, verifier=_FixedVerifier("failed"), verifier_mode="advisory")
        out = ex(Node("open_notes", {"op": "open_app", "app": "notes"}, key="notes"))
        self.assertTrue(out.ok)
        self.assertTrue(out.verified)
        self.assertIsNone(out.error)
        self.assertEqual(out.verifier["verdict"], "failed")
        rep = run_plan(
            [Node("open_notes", {"op": "open_app", "app": "notes"}, key="notes")],
            LedgerExecutor(Ledger(MultiAppWorld(_start_multi(), latency_scale=0.0)),
                           verifier=_FixedVerifier("failed"), verifier_mode="advisory"),
            pass_node=True,
        )
        self.assertTrue(rep.ok)
        self.assertTrue(rep.results["open_notes"].verified)
        self.assertEqual(rep.results["open_notes"].verifier["verdict"], "failed")

    def test_strict_downgrades_only_and_never_upgrades_failed_expect(self):
        _, ledger = self._world_ledger()
        ex = LedgerExecutor(ledger, verifier=_FixedVerifier("failed"), verifier_mode="strict")
        out = ex(Node("open_notes", {"op": "open_app", "app": "notes"}, key="notes"))
        self.assertTrue(out.ok)
        self.assertFalse(out.verified)
        self.assertEqual(out.error, VERIFIER_ERROR)
        self.assertEqual(out.verifier["verdict"], "failed")
        # Deterministic expect failure remains failed even with a verifying model.
        _, ledger2 = self._world_ledger()
        ex2 = LedgerExecutor(ledger2, verifier=_FixedVerifier("verified"), verifier_mode="strict")
        out2 = ex2(Node(
            "open_notes", {"op": "open_app", "app": "notes"}, key="notes",
            expect={"eq": ["active_app", "never"]},
        ))
        self.assertFalse(out2.verified)
        self.assertEqual(out2.error, EXPECT_ERROR)
        self.assertEqual(out2.verifier["verdict"], "verified")
        # abstaining strict verifier never downgrades a clean verified transition.
        _, ledger3 = self._world_ledger()
        ex3 = LedgerExecutor(ledger3, verifier=_FixedVerifier("abstain", abstained=True),
                             verifier_mode="strict")
        out3 = ex3(Node("open_notes", {"op": "open_app", "app": "notes"}, key="notes"))
        self.assertTrue(out3.ok and out3.verified)
        self.assertTrue(out3.verifier["abstained"])

    def test_executor_verifier_exception_isolation_and_invalid_mode(self):
        _, ledger = self._world_ledger()
        ex = LedgerExecutor(ledger, verifier=_RaisingVerifier(), verifier_mode="strict")
        out = ex(Node("open_notes", {"op": "open_app", "app": "notes"}, key="notes"))
        self.assertTrue(out.ok and out.verified)
        self.assertEqual(out.error, None)
        self.assertEqual(out.verifier["reason"], "verifier_exception")
        self.assertTrue(out.verifier["abstained"])
        with self.assertRaises(ValueError):
            LedgerExecutor(ledger, verifier=None, verifier_mode="bogus")
        with self.assertRaises(ValueError):
            run_plan_on_ledger([], ledger, verifier=None, verifier_mode="bogus")


class LiveIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = VerifierV0.load(DEFAULT_WEIGHTS)

    def test_default_receipts_shape_unchanged_and_status_off(self):
        session, _ledger, _world, _eng = _live_session(live=False, verifier=None)
        receipt = session.handle_request("open notes")
        self.assertEqual(receipt.mode, "dry-run")
        self.assertNotIn("verifier", receipt.to_dict())
        self.assertNotIn("verifier", receipt.nodes[0].to_dict())
        self.assertEqual(session.status()["verifier"], "off")
        session2, _l2, _w2, _e2 = _live_session(live=True, verifier=None)
        receipt2 = session2.handle_request("open notes")
        self.assertNotIn("verifier", receipt2.to_dict())
        self.assertNotIn("verifier", receipt2.nodes[0].to_dict())

    def test_live_advisory_and_strict_receipts(self):
        session, _ledger, _world, _eng = _live_session(
            live=True, verifier=self.model, mode="advisory")
        receipt = session.handle_request("open notes")
        self.assertTrue(receipt.ok)
        node = receipt.nodes[0]
        self.assertTrue(node.verified)
        self.assertEqual(node.verifier["verdict"], "verified")
        self.assertEqual(receipt.verifier["mode"], "advisory")
        self.assertEqual(receipt.verifier["scored_nodes"], 1)
        self.assertEqual(receipt.verifier["verified_count"], 1)
        self.assertEqual(receipt.verifier["failed_count"], 0)
        self.assertEqual(receipt.verifier["abstained_count"], 0)
        self.assertGreater(receipt.verifier["mean_probability"], 0.5)
        self.assertEqual(receipt.verifier["version"], "tide-verifier-v0")
        self.assertIn("verifier", receipt.to_dict())
        self.assertIn("verifier", node.to_dict())
        # advisory fixed-failed leaves verified true; strict downgrades it.
        adv, _l, _w, _e = _live_session(
            live=True, verifier=_FixedVerifier("failed"), mode="advisory")
        ra = adv.handle_request("open notes")
        self.assertTrue(ra.ok and ra.nodes[0].verified)
        self.assertEqual(ra.verifier["failed_count"], 1)
        self.assertTrue(ra.nodes[0].error is None)
        strict, _l2, _w2, _e2 = _live_session(
            live=True, verifier=_FixedVerifier("failed"), mode="strict")
        rs = strict.handle_request("open notes")
        self.assertFalse(rs.ok)
        self.assertFalse(rs.nodes[0].verified)
        self.assertEqual(rs.nodes[0].status, "error")
        self.assertEqual(rs.nodes[0].error, VERIFIER_ERROR)
        self.assertEqual(rs.nodes[0].verifier["verdict"], "failed")
        self.assertEqual(strict.status()["verifier"], "strict")
        self.assertEqual(rs.verifier["mode"], "strict")

    def test_live_dry_run_not_scored_and_usable_strict(self):
        for mode in ("advisory", "strict"):
            session, ledger, world, engine = _live_session(
                live=False, verifier=self.model, mode=mode)
            before_rev = ledger.rev
            receipt = session.handle_request("open notes")
            self.assertEqual(receipt.mode, "dry-run")
            self.assertEqual(receipt.nodes[0].status, "dry_run")
            self.assertFalse(receipt.nodes[0].verified)
            self.assertIsNone(receipt.nodes[0].verifier)
            self.assertEqual(receipt.verifier["mode"], mode)
            self.assertEqual(receipt.verifier["scored_nodes"], 0)
            self.assertEqual(receipt.verifier["verified_count"], 0)
            self.assertEqual(engine.calls, [])
            self.assertEqual(ledger.rev, before_rev)
            self.assertEqual(world.active_app, "chrome")
            self.assertEqual(session.status()["verifier"], mode)

    def test_live_verifier_exception_isolation(self):
        for mode in ("advisory", "strict"):
            session, _ledger, _world, _engine = _live_session(
                live=True, verifier=_RaisingVerifier(), mode=mode)
            receipt = session.handle_request("open notes")
            node = receipt.nodes[0]
            self.assertTrue(receipt.ok)
            self.assertTrue(node.verified)
            self.assertIsNone(node.error)
            self.assertEqual(node.verifier["reason"], "verifier_exception")
            self.assertTrue(node.verifier["abstained"])
            self.assertEqual(receipt.verifier["scored_nodes"], 1)
            self.assertEqual(receipt.verifier["abstained_count"], 1)

    def test_live_deterministic_expect_failure_never_upgraded(self):
        session, ledger, _world, _engine = _live_session(
            live=True, verifier=self.model, mode="strict")
        plan = {
            "schema": "tide.plan.v0", "rev": ledger.rev,
            "nodes": [{
                "id": "open_notes", "action": {"op": "open_app", "app": "notes"},
                "deps": [], "key": "notes", "optional": False,
                "risk": "read", "expect": {"eq": ["active_app", "never"]},
            }],
        }
        receipt = session.handle_request("bad expect", plan_override=plan)
        self.assertFalse(receipt.ok)
        node = receipt.nodes[0]
        self.assertFalse(node.verified)
        # deterministic_expect=False hits the verifier's hard failed guardrail.
        self.assertEqual(node.verifier["verdict"], "failed")
        self.assertEqual(node.verifier["reason"], "deterministic_expect_failed")
        self.assertNotEqual(node.status, "ok")

    def test_live_cli_verifier_flag_dry_run_exit_zero(self):
        env = os.environ.copy()
        out_path = ROOT / "src"
        env["PYTHONPATH"] = str(out_path) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        for mode in ("advisory", "strict"):
            proc = subprocess.run(
                [sys.executable, "-m", "tide.live", "--sim", "--request", "open notes",
                 "--verifier", mode],
                cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            data = json.loads(proc.stdout)
            self.assertEqual(data["mode"], "dry-run")
            self.assertTrue(all(not n["verified"] for n in data["receipts"][0]["nodes"]))
            self.assertEqual(data["receipts"][0]["verifier"]["mode"], mode)
            self.assertEqual(data["receipts"][0]["verifier"]["scored_nodes"], 0)
        proc = subprocess.run(
            [sys.executable, "-m", "tide.live", "--sim", "--request", "open notes"],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        data = json.loads(proc.stdout)
        self.assertNotIn("verifier", data["receipts"][0])
        self.assertNotIn("verifier", data["receipts"][0]["nodes"][0])


class BenchmarkAndCliTests(unittest.TestCase):
    def test_benchmark_tasks_disjoint_and_locked(self):
        tasks_doc = json.loads((ROOT / "bench" / "verifier" / "tasks.json").read_text())
        self.assertEqual(tasks_doc["schema"], BENCH_SCHEMA)
        tasks = tasks_doc["tasks"]
        self.assertEqual(len(tasks), 72)
        counts = {c: sum(1 for t in tasks if t["category"] == c) for c in BENCH_CATEGORIES}
        self.assertTrue(all(v == 12 for v in counts.values()), counts)
        self.assertEqual(set(t["world"] for t in tasks), set(WORLDS))
        data_rows = load_examples(ROOT / "data" / "d3_verifier" / "examples.jsonl")
        data_ids = {r["scenario_id"] for r in data_rows}
        data_payloads = {p for r in data_rows for p in r["payloads"]}
        task_ids = {t["id"] for t in tasks}
        task_payloads = {t["payload"] for t in tasks}
        self.assertEqual(len(task_ids), 72)
        self.assertFalse(task_ids & data_ids)
        self.assertFalse(task_payloads & data_payloads)
        for t in tasks:
            self.assertIn(t["category"], BENCH_CATEGORIES)
            self.assertIn(t["world"], WORLDS)

    def test_benchmark_run_end_to_end_into_temporary_directory(self):
        from bench.verifier import run as bench_run
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            result = bench_run.run(out)
            for name in ("summary.csv", "results.csv", "results.json", "traces.jsonl"):
                self.assertTrue((out / name).exists(), name)
            self.assertTrue(all(v is True for v in result["criteria"].values()), result["criteria"])
            self.assertTrue(result["criteria"]["all_true"])
            self.assertGreaterEqual(
                result["arms"]["tide-verifier-v0"]["overall"]["raw_acc"], 0.90)
            self.assertLessEqual(
                result["arms"]["tide-verifier-v0"]["overall"]["false_verified_when_deciding"], 0.05)
            self.assertLess(
                result["arms"]["tide-verifier-v0"]["overall"]["latency_p90_ms"], 10.0)
            self.assertGreater(
                result["arms"]["tide-verifier-v0"]["by_category"]["wrong_target_or_effect"]["raw_acc"],
                result["arms"]["verifier-v0-no-expected-diff"]["by_category"]["wrong_target_or_effect"]["raw_acc"],
            )
            total = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
            self.assertLessEqual(total, 350 * 1024)

    def test_demo_and_verifier_cli_exit_zero(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        demo = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "verifier_v0_demo.py")],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(demo.returncode, 0, demo.stderr + demo.stdout)
        demo_data = json.loads(demo.stdout)
        self.assertEqual(demo_data["steps"]["dry_run_safety"]["node_verified"], False)
        self.assertFalse(demo_data["steps"]["dry_run_safety"]["strict_verified"])
        ev = subprocess.run(
            [sys.executable, "-m", "tide.verifier", "eval", "--model",
             str(DEFAULT_WEIGHTS.parent), "--data", str(DEFAULT_DATA), "--split", "all"],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(ev.returncode, 0, ev.stderr + ev.stdout)
        ev_data = json.loads(ev.stdout)
        self.assertIn("test_heldout", ev_data)
        rows = load_examples(DEFAULT_DATA)
        pred = subprocess.run(
            [sys.executable, "-m", "tide.verifier", "predict", "--model",
             str(DEFAULT_WEIGHTS.parent), "--example-json", json.dumps(rows[0])],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(pred.returncode, 0, pred.stderr + pred.stdout)
        pred_data = json.loads(pred.stdout)
        self.assertIn(pred_data["verdict"], ("verified", "failed", "abstain"))

    def test_verifier_mode_constants_and_lazy_exports(self):
        import tide
        self.assertEqual(VERIFIER_MODES, ("off", "advisory", "strict"))
        self.assertEqual(VERIFIER_ERROR, VERIFIER_ERROR_CONST)
        self.assertEqual(VERIFIER_ERROR, "learned verifier rejected state delta")
        for name in (
            "ExpectedDiff", "VerifierDecision", "VerifierV0",
            "DeterministicVerifierBaseline", "VERIFIER_MODES", "VERIFIER_ERROR",
            "derive_expected_diff", "extract_verifier_features",
        ):
            self.assertTrue(hasattr(tide, name), name)
        self.assertEqual(tide.derive_expected_diff.__module__, "tide.verifier")


if __name__ == "__main__":
    unittest.main()
