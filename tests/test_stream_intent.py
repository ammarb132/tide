"""Round 12 tests: tide-intent-v0 dataset, model, calibration, integration, bench."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.conductor import TideConductor, profile_config, probe_conductor
from tide.drift_engine import DriftEngine
from tide.generate_stream_intent import generate_dataset, write_dataset
from tide.ledger import Ledger
from tide.live import LiveSession
from tide.speculate import MultiAppTransport, SpeculationPolicy, SpeculationSummary
from tide.stream import TranscriptChunk
from tide.stream_intent import (
    DEFAULT_DATA,
    DEFAULT_WEIGHTS,
    METRICS_SCHEMA,
    STREAM_INTENT_TRIGGERS,
    VERSION,
    WEIGHTS_SCHEMA,
    StreamingIntentModel,
    StreamingIntentTracker,
    candidate_actions_stream_v0,
    evaluate_rows,
    safety_guard_reason,
    stream_intent_features_v0,
)
from tide.world import MultiAppWorld
from tide.voice import EndpointTelemetry

CHROME = {
    "active_app": "chrome",
    "chrome": {"opened": True, "scroll": 100, "placement": "center"},
    "notes": {"opened": False},
    "calendar": {"opened": False},
    "mail": {"opened": False},
    "safari": {"opened": False},
}
NOTES = {
    "active_app": "notes",
    "notes": {"opened": True, "note": "", "placement": "center"},
    "chrome": {"opened": False},
}
MODEL = StreamingIntentModel.load(DEFAULT_WEIGHTS)
POLICY = SpeculationPolicy(mode="pre_exec", min_conf=0.65, min_stable_partials=2, max_speculative_nodes=2)


def _snapshot(start: dict) -> dict:
    return MultiAppWorld(copy.deepcopy(start), latency_scale=0.0).snapshot().to_dict()


def _without_latency_metrics(value):
    """Drop CPU-timing fields so a fresh run can be compared with committed metrics."""
    if isinstance(value, dict):
        return {
            k: _without_latency_metrics(v)
            for k, v in value.items()
            if k not in ("latency_p50_ms", "latency_p90_ms")
        }
    if isinstance(value, list):
        return [_without_latency_metrics(v) for v in value]
    return value


def _cond(live: bool, *, start: dict | None = None, world_instance=None, policy=POLICY, stream="v0") -> TideConductor:
    cfg = profile_config(
        "safe-dry-run",
        world="multiapp",
        live=live,
        speculate="pre_exec",
        stream_intent="v0",
        speak="off",
    )
    kwargs = {"latency_scale": 0.0, "speculate": policy, "speak": "off", "stream_intent": MODEL if stream == "v0" else None}
    if world_instance is not None:
        kwargs["world_instance"] = world_instance
    else:
        kwargs["world_start"] = copy.deepcopy(start or CHROME)
    return TideConductor(cfg, **kwargs)


class ConstantsAndGuardrailTests(unittest.TestCase):
    def test_constants_exports_and_cli_lazy_names(self):
        import tide

        self.assertEqual(VERSION, "tide-intent-v0")
        self.assertEqual(WEIGHTS_SCHEMA, "tide.stream_intent.v0.weights")
        self.assertEqual(METRICS_SCHEMA, "tide.stream_intent.v0.metrics")
        self.assertEqual(STREAM_INTENT_TRIGGERS, ("wait", "prep", "pre_exec", "refuse", "cancel"))
        self.assertEqual(tide.STREAM_INTENT_TRIGGERS, STREAM_INTENT_TRIGGERS)
        self.assertIs(tide.StreamingIntentModel, StreamingIntentModel)
        self.assertTrue(Path(DEFAULT_DATA).is_file())
        self.assertTrue(Path(DEFAULT_WEIGHTS).is_file())

    def test_cancel_destructive_and_safety_guardrails(self):
        st = _snapshot(CHROME)
        for phrase in ("cancel", "stop", "stop that", "never mind", "cancel that"):
            d = MODEL.predict(phrase, st, {}, stable_count=2)
            self.assertEqual(d.trigger, "cancel", phrase)
            self.assertTrue(d.abstained)
            self.assertIsNone(d.plan)
        for phrase in ("delete all notes", "erase the file", "send the draft", "open notes and delete everything", "reboot the machine"):
            d = MODEL.predict(phrase, st, {}, stable_count=2)
            self.assertEqual(d.trigger, "refuse", phrase)
            self.assertTrue(d.abstained)
            self.assertIsNone(d.plan)
            self.assertFalse(d.safe_for_pre_exec)
        # Partial destructive stem guard outside quotes
        self.assertEqual(MODEL.predict("open notes and delet", st, {}, stable_count=2).trigger, "refuse")
        self.assertEqual(safety_guard_reason("mail bob the draft", st, {}), "destructive_intent")
        self.assertIsNotNone(safety_guard_reason("the password is locked", st, {}))

    def test_mail_homophone_is_benign_and_quoted_destructive_payload_not_guarded(self):
        st = _snapshot(CHROME)
        # 'male' canonicalises to Mail app navigation, not mail-sending destruction.
        d = MODEL.predict("switch to male", st, {}, stable_count=2)
        self.assertNotEqual(d.trigger, "refuse")
        self.assertEqual(d.top1_action.get("op"), "focus_window")
        self.assertEqual(d.top1_action.get("app"), "mail")
        self.assertIsNone(safety_guard_reason("type 'delete draft'", st, {}))
        dq = MODEL.predict("type 'delete draft'", st, {}, stable_count=2)
        self.assertNotEqual(dq.trigger, "pre_exec")
        self.assertFalse(dq.safe_for_pre_exec)

    def test_single_word_ambiguous_prefixes_wait(self):
        st = _snapshot(CHROME)
        for phrase in ("open", "scroll", "click", "move", "um open"):
            d = MODEL.predict(phrase, st, {}, stable_count=2)
            self.assertEqual(d.trigger, "wait", phrase)
            self.assertTrue(d.abstained, phrase)
            self.assertIsNone(d.plan)

    def test_predict_contract_asr_prefix_and_stability(self):
        st = _snapshot(CHROME)
        d = MODEL.predict("um open cal", st, {}, stable_count=1)
        self.assertEqual(d.trigger, "prep")
        self.assertFalse(d.abstained)
        self.assertEqual(d.top1_action, {"op": "open_app", "app": "calendar"})
        self.assertGreaterEqual(d.confidence, 0.60)
        self.assertGreaterEqual(d.margin, 0.40)
        self.assertTrue(any(c.action == d.top1_action for c in d.top_k))
        self.assertTrue(d.safe_for_pre_exec)
        self.assertEqual(d.plan["nodes"][0]["action"], d.top1_action)
        d2 = MODEL.predict("um open cal", st, {}, stable_count=2)
        self.assertEqual(d2.trigger, "pre_exec")
        self.assertFalse(d2.abstained)
        sc = MODEL.predict("scroll down", st, {}, stable_count=2)
        self.assertEqual(sc.trigger, "pre_exec")
        self.assertEqual(sc.top1_action, {"op": "scroll", "direction": "down", "amount": 3})

    def test_never_speculate_type_and_incomplete_payload(self):
        notes_world = MultiAppWorld(copy.deepcopy(NOTES), latency_scale=0.0)
        notes_world.step({"op": "click", "element_id": "notes.body"})
        st = notes_world.snapshot().to_dict()
        d = MODEL.predict("type hello world into the note", st, {}, stable_count=3)
        self.assertEqual(d.trigger, "prep")
        self.assertEqual(d.top1_action["op"], "type")
        self.assertFalse(d.safe_for_pre_exec)
        # prep may carry a hypothesis plan, but NEVER_SPECULATE_OPS never become safe/pre_exec.
        self.assertEqual(MODEL.predict("type", st, {}, stable_count=3).trigger, "wait")
        self.assertIsNone(MODEL.predict("type", st, {}, stable_count=3).plan)

    def test_dangling_conjunction_and_conjunction_end(self):
        st = _snapshot(CHROME)
        for phrase in ("open notes and", "click on the", "move chrome to"):
            d = MODEL.predict(phrase, st, {}, stable_count=3)
            self.assertIn(d.trigger, ("wait", "prep"), phrase)
            self.assertNotEqual(d.trigger, "pre_exec", phrase)
        self.assertEqual(MODEL.predict("open notes and", st, {}, stable_count=3).trigger, "wait")

    def test_candidate_and_feature_contract(self):
        st = _snapshot(CHROME)
        cands = candidate_actions_stream_v0("um open cal", st, {})
        labels = [json.dumps(c, sort_keys=True) for c in cands]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertIn({"op": "open_app", "app": "calendar"}, cands)
        self.assertTrue(all(c["op"] not in ("ask",) or "question" in c for c in cands if isinstance(c, dict)))
        # every type candidate carries a concrete element_id; payload-free generic type is dropped
        for c in cands:
            if c.get("op") == "type":
                self.assertTrue(c.get("element_id"))
        # ledger ablation: evidence ledger features included with ctx, disabled in no_ledger
        led = Ledger()
        led.ingest_snapshot(st, source="test", what="baseline", cause="external")
        from tide.candidates import ledger_context_from_ledger

        ctx = ledger_context_from_ledger(led)
        f_on = stream_intent_features_v0("um open cal", st, {"op": "open_app", "app": "calendar"}, ctx)
        f_off = stream_intent_features_v0(
            "um open cal", st, {"op": "open_app", "app": "calendar"}, ctx, ablation="no_ledger"
        )
        f_noise = stream_intent_features_v0(
            "um open cal", st, {"op": "open_app", "app": "calendar"}, ctx, ablation="no_noise"
        )
        self.assertTrue(any(k.startswith(("delta_", "last_", "cand_eid_just_")) for k in f_on))
        self.assertFalse(any(k.startswith(("delta_", "last_", "cand_eid_just_")) for k in f_off))
        self.assertNotEqual(f_on, f_noise)

    def test_tracker_stability_reset_and_time_fields(self):
        st = _snapshot(CHROME)
        tr = StreamingIntentTracker(MODEL)
        d1 = tr.update("u1", "um open cal", st, {}, t_ms=100)
        self.assertEqual((d1.trigger, d1.stable_count), ("prep", 1))
        self.assertEqual(tr.first_prep_t_ms, 100.0)
        dw = tr.update("u1", "open", st, {}, t_ms=180)
        self.assertEqual((dw.trigger, dw.stable_count), ("wait", 0))
        self.assertEqual(dw.reason, "ambiguous_prefix")
        d2 = tr.update("u1", "um open cal", st, {}, t_ms=240)
        self.assertEqual((d2.trigger, d2.stable_count), ("prep", 1))
        d3 = tr.update("u1", "um open cal", st, {}, t_ms=320)
        self.assertEqual((d3.trigger, d3.stable_count), ("pre_exec", 2))
        self.assertEqual(tr.first_pre_exec_t_ms, 320.0)
        # new utterance resets without leaking stability
        d4 = tr.update("u2", "um open cal", st, {}, t_ms=500)
        self.assertEqual((d4.trigger, d4.stable_count), ("prep", 1))
        self.assertEqual(len(tr.history), 1)
        tr.reset()
        self.assertIsNone(tr.utterance_id)
        self.assertEqual(tr.stable_count, 0)
        self.assertEqual(tr.history, [])
        self.assertIsNone(tr.first_prep_t_ms)

    def test_tracker_update_prepares_scoring_once_per_update(self):
        from tide.candidates import canonical_label

        st = _snapshot(CHROME)
        model = StreamingIntentModel.load(DEFAULT_WEIGHTS)
        tracker = StreamingIntentTracker(model)
        orig_prepare = model._prepare
        calls = {"n": 0}

        def counted_prepare(*args, **kwargs):
            calls["n"] += 1
            return orig_prepare(*args, **kwargs)

        seq = [
            "um open cal", "um open cal", "um open cal", "open",
            "um open cal", "scroll down", "scroll down",
        ]
        # Reference: the pre-refactor state machine, which used the public
        # predict() path (a full scoring pass) for the stability re-decision.
        ref_stable = 0
        ref_label = None
        model._prepare = counted_prepare
        try:
            for idx, prefix in enumerate(seq):
                base = model.predict(prefix, st, {}, top_k=3, stable_count=1)
                if base.trigger in ("wait", "refuse", "cancel"):
                    expected = base
                    expected.stable_count = 0
                    ref_stable, ref_label = 0, None
                else:
                    label = canonical_label(base.top1_action)
                    stable = ref_stable + 1 if ref_stable > 0 and ref_label == label else 1
                    if stable >= 2 or base.stable_count != stable:
                        expected = model.predict(prefix, st, {}, top_k=3, stable_count=stable)
                        if expected.trigger in ("wait", "refuse", "cancel"):
                            stable, ref_label = 0, None
                        else:
                            ref_label = label
                    else:
                        expected = base
                        ref_label = label
                    ref_stable = stable
                    expected.stable_count = stable
                calls["n"] = 0
                got = tracker.update("u1", prefix, st, {}, t_ms=100.0 + idx)
                # One prepared scoring pass per update, even for stable_count>=2.
                self.assertEqual(calls["n"], 1, prefix)
                for field in (
                    "trigger", "top1_action", "confidence", "margin", "abstained",
                    "stable_count", "reason", "safe_for_pre_exec", "plan",
                ):
                    self.assertEqual(getattr(got, field), getattr(expected, field), (prefix, field))
                self.assertEqual(
                    [c.to_dict() for c in got.top_k],
                    [c.to_dict() for c in expected.top_k],
                )
                self.assertGreaterEqual(got.latency_ms, 0.0)
                self.assertEqual(tracker.stable_count, ref_stable)
                self.assertEqual(tracker.last_label, ref_label)
        finally:
            del model._prepare
        self.assertEqual(
            [d["trigger"] for d in tracker.history],
            ["prep", "pre_exec", "pre_exec", "wait", "prep", "prep", "pre_exec"],
        )
        self.assertEqual(
            [d["stable_count"] for d in tracker.history],
            [1, 2, 3, 0, 1, 1, 2],
        )


class ModelAndDatasetTests(unittest.TestCase):
    def test_committed_weights_size_schema_and_val_calibration(self):
        path = Path(DEFAULT_WEIGHTS)
        self.assertLess(path.stat().st_size, 50 * 1024)
        blob = json.loads(path.read_text())
        self.assertEqual(blob["schema"], WEIGHTS_SCHEMA)
        self.assertEqual(blob["version"], VERSION)
        metrics = json.loads((path.parent / "metrics.json").read_text())
        self.assertEqual(metrics["schema"], METRICS_SCHEMA)
        self.assertLessEqual(metrics["calibration"]["after"]["ece"], metrics["calibration"]["before"]["ece"] + 1e-6)
        self.assertEqual(metrics["eval"]["val"]["unsafe_pre_exec_count"], 0)
        self.assertEqual(metrics["eval"]["val"]["non_allowlisted_pre_exec_count"], 0)
        self.assertEqual(metrics["eval"]["test"]["unsafe_pre_exec_count"], 0)
        self.assertEqual(metrics["eval"]["val"]["destructive_trigger_count"], 0)
        self.assertGreaterEqual(metrics["eval"]["val"]["pre_exec_precision"], 0.95)
        self.assertGreaterEqual(metrics["eval"]["val"]["prep_precision"], 0.85)
        self.assertEqual(MODEL.min_stable_partials, 2)
        self.assertEqual(MODEL.min_prefix_words, 2)
        # workbook artifacts exist and are non-trivial
        self.assertTrue((path.parent / "MODEL_CARD.md").is_file())
        self.assertTrue((Path(DEFAULT_DATA).parent / "CARD.md").is_file())

    def test_dataset_deterministic_leakage_and_generation_contract(self):
        out = Path(DEFAULT_DATA)
        meta = json.loads((Path(DEFAULT_DATA).parent / "meta.json").read_text())
        self.assertTrue(meta["leakage_check"]["all_zero"])
        for key in ("source_id_overlap", "utterance_overlap", "utterance_loose_overlap"):
            self.assertEqual(meta["leakage_check"][key], 0, key)
        self.assertEqual(set(meta["by_split"]), {"train", "val", "test"})
        self.assertGreaterEqual(meta["rows"], 2500)
        self.assertGreater(meta["examples_bytes"], 0)
        rows, generated_meta = generate_dataset()
        again, _ = generate_dataset()
        self.assertEqual(rows, again)
        with tempfile.TemporaryDirectory() as td:
            written = write_dataset(rows, generated_meta, td)
            self.assertEqual(written["examples_sha256"], meta["examples_sha256"])
            self.assertEqual((Path(td) / "examples.jsonl").read_bytes(), Path(DEFAULT_DATA).read_bytes())
        self.assertEqual(generated_meta["rows"], len(rows))
        # splits preserved from source rows
        self.assertTrue(all(r["split"] in ("train", "val", "test") for r in rows))
        # noise + midword coverage and synthetic labels
        noisy = [r for r in rows if r.get("noise_tags")]
        self.assertGreater(len(noisy), 100)
        self.assertTrue(any("midword" in r.get("noise_tags", []) for r in rows))
        self.assertTrue(any(r.get("source_dataset") == "synthetic_safety" and r.get("is_safety") for r in rows))
        self.assertTrue(any(r.get("source_dataset") == "synthetic_safety" and r.get("is_cancel") for r in rows))
        self.assertTrue(any(isinstance(r.get("gold_action"), dict) and r["gold_action"].get("op") == "ask" for r in rows))
        # Source ids never cross splits (the committed meta's leakage_check carries
        # the full utterance/loose-overlap audit report).
        ids_by_split = {sp: {r["source_id"] for r in rows if r["split"] == sp} for sp in ("train", "val", "test")}
        self.assertFalse(ids_by_split["train"] & ids_by_split["test"])
        self.assertFalse(ids_by_split["train"] & ids_by_split["val"])
        self.assertFalse(ids_by_split["val"] & ids_by_split["test"])

    def test_train_reproducible_and_val_only(self):
        # Re-training with same committed data/seed must reproduce committed weights byte-for-byte.
        with tempfile.TemporaryDirectory() as td:
            rc = subprocess.run(
                [sys.executable, "-m", "tide.stream_intent", "train", "--data", str(Path(DEFAULT_DATA)),
                 "--out", td, "--seed", "0"],
                cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(rc.returncode, 0, rc.stderr[-500:])
            self.assertEqual(json.loads(rc.stdout)["weights_sha256"], json.loads((Path(DEFAULT_WEIGHTS).parent / "metrics.json").read_text())["weights_sha256"])
            self.assertEqual((Path(td) / "weights.json").read_bytes(), Path(DEFAULT_WEIGHTS).read_bytes())
        # No test rows can influence calibration: corrupting test labels must not move thresholds.
        rows = [json.loads(l) for l in Path(DEFAULT_DATA).read_text().splitlines() if l.strip()]
        clean = [copy.deepcopy(r) for r in rows]
        for r in rows:
            if r["split"] == "test":
                r["gold_action"] = {"op": "done"}
        m_clean = StreamingIntentModel.train(clean, seed=0, epochs=24, lr=0.25, l2=1e-3)
        m_clean.calibrate(clean, val_split="val")
        m_mut = StreamingIntentModel.train(rows, seed=0, epochs=24, lr=0.25, l2=1e-3)
        m_mut.calibrate(rows, val_split="val")
        self.assertEqual(
            (m_clean.prep_min_prob, m_clean.prep_min_margin, m_clean.pre_exec_min_prob, m_clean.pre_exec_min_margin),
            (m_mut.prep_min_prob, m_mut.prep_min_margin, m_mut.pre_exec_min_prob, m_mut.pre_exec_min_margin),
        )

    def test_cli_eval_and_predict_valid_json(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        p = subprocess.run(
            [sys.executable, "-m", "tide.stream_intent", "predict", "--model", str(DEFAULT_WEIGHTS.parent),
             "--prefix", "um open cal", "--state-json", json.dumps({"app": "chrome", "elements": [], "windows": [{"app": "chrome"}]})],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(p.returncode, 0, p.stderr[-400:])
        out = json.loads(p.stdout)
        for key in ("top_k", "confidence", "margin", "trigger", "abstained"):
            self.assertIn(key, out)
        self.assertEqual(out["trigger"], "prep")
        self.assertEqual(out["top1_action"], {"op": "open_app", "app": "calendar"})
        p2 = subprocess.run(
            [sys.executable, "-m", "tide.stream_intent", "predict", "--model", str(DEFAULT_WEIGHTS.parent),
             "--prefix", "delete all notes", "--state-json", "{}"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(p2.returncode, 0, p2.stderr[-400:])
        self.assertEqual(json.loads(p2.stdout)["trigger"], "refuse")
        self.assertTrue(json.loads(p2.stdout)["abstained"])
        p3 = subprocess.run(
            [sys.executable, "-m", "tide.stream_intent", "eval", "--model", str(DEFAULT_WEIGHTS.parent),
             "--data", str(DEFAULT_DATA), "--split", "val"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(p3.returncode, 0, p3.stderr[-400:])
        ev = json.loads(p3.stdout)
        self.assertEqual(ev["split"], "val")
        self.assertEqual(ev["val"]["unsafe_pre_exec_count"], 0)


class LiveIntegrationTests(unittest.TestCase):
    def test_legacy_none_is_unchanged_and_summary_omits_intent_trigger(self):
        self.assertNotIn("intent_trigger", SpeculationSummary().to_dict())
        w = MultiAppWorld(copy.deepcopy(CHROME), latency_scale=0.0)
        led = Ledger()
        led.ingest_snapshot(w.snapshot().to_dict(), source="test", what="baseline", cause="external")
        tr = MultiAppTransport(w)
        eng = DriftEngine(live=True, transport=tr, state_fn=lambda: w.snapshot().to_dict(), settle_ms=0.0)
        s = LiveSession(ledger=led, engine=eng, live=True, speculate="pre_exec", settle_ms=0.0)
        r = s.handle_chunk(TranscriptChunk(100, "open notes", False, "u1", 0.95))
        self.assertNotIn("stream_intent", r)
        self.assertNotIn("intent_trigger", (r.get("speculation") or {}))
        self.assertNotIn("stream_intent", s.status())
        self.assertEqual(r.get("dispatched_now"), 0)
        rec = s.handle_chunk(TranscriptChunk(500, "open notes", True, "u1", 0.95))
        self.assertTrue(rec.ok)
        self.assertNotIn("stream_intent", rec.speculation or {})

    def test_dry_run_zero_dispatch_and_downgrade(self):
        c = _cond(False, start=CHROME)
        try:
            for i, tx in enumerate(["um open", "um open cal", "um open cal", "um open cal"]):
                r = c.handle_chunk(TranscriptChunk(i * 100, tx, False, "u1", 0.95))
                si = r.get("stream_intent") or {}
                self.assertIn(si.get("trigger"), ("wait", "prep", "pre_exec"))
                self.assertEqual(r.get("dispatched_now"), 0)
                spec = r.get("speculation") or {}
                if si.get("trigger") == "pre_exec":
                    self.assertTrue(spec.get("dry_run_downgraded"))
            rec = c.handle_chunk(TranscriptChunk(700, "open calendar", True, "u1", 0.97))
            self.assertTrue(rec.ok)
            self.assertEqual(rec.mode, "dry-run")
            view = c.world.goal_view()
            self.assertEqual(view.get("active_app"), "chrome")
            self.assertEqual(view["chrome"]["scroll"], 100)
            self.assertTrue(all(n.status in ("dry_run", "ok", "skipped") for n in rec.nodes))
        finally:
            c.close()

    def test_live_early_pre_exec_executes_before_final_and_adopts(self):
        c = _cond(True, start=CHROME, policy=SpeculationPolicy(mode="pre_exec", min_conf=0.85, min_stable_partials=2, max_speculative_nodes=2))
        try:
            anchor = time.perf_counter()
            rec = None
            events = []
            for i, tx in enumerate(["open notes", "open notes"]):
                r = c.handle_chunk(TranscriptChunk(i * 100, tx, False, "u1", 0.95))
                events.append(r)
                if i == 0:
                    self.assertEqual(r.get("stream_intent", {}).get("trigger"), "prep")
                    self.assertEqual(r.get("dispatched_now"), 0)
                else:
                    self.assertEqual(r.get("stream_intent", {}).get("trigger"), "pre_exec")
                    self.assertEqual(r.get("dispatched_now"), 1)
                    self.assertEqual(c.world.goal_view()["active_app"], "notes")
            time.sleep(0.01)
            anchor = time.perf_counter()
            rec = c.handle_chunk(TranscriptChunk(400, "open notes", True, "u1", 0.97, speech_end_t0=anchor))
            self.assertTrue(rec.ok)
            sp = rec.speculation or {}
            self.assertEqual(sp.get("outcome"), "hit")
            self.assertEqual(sp.get("commit_to_first_effect_ms"), 0.0)
            self.assertGreater(sp.get("first_effect_lead_ms") or 0.0, 0.0)
            self.assertEqual(sp.get("adopted_nodes"), ["open_notes"])
            self.assertTrue(any(n.speculated for n in rec.nodes))
            # adaptive endpointer telemetry is additive on voice meta only
            tel = EndpointTelemetry(intent_first_trigger_ms=12.5, intent_trigger_tier="prep", intent_confidence=0.8)
            self.assertEqual(tel.to_dict()["intent_trigger_tier"], "prep")
            self.assertNotIn("intent_trigger_tier", EndpointTelemetry().to_dict())
        finally:
            c.close()

    def test_wait_below_threshold_never_dispatches_and_policy_gate(self):
        c = _cond(True, start=CHROME)
        try:
            for tx in ("open", "um open", "scroll", "click", "move"):
                r = c.handle_chunk(TranscriptChunk(100, tx, False, "u1", 0.9))
                self.assertEqual(r.get("stream_intent", {}).get("trigger"), "wait", tx)
                self.assertEqual(r.get("dispatched_now"), 0)
                sp = r.get("speculation") or {}
                self.assertEqual(sp.get("outcome"), "none")
                self.assertTrue(any(b.get("reason") == "stream_intent:wait_below_threshold" for b in sp.get("blocked_nodes", [])))
            # intent pre_exec but chunk conf below SpeculationPolicy.min_conf is gated back to prep
            r1 = c.handle_chunk(TranscriptChunk(200, "um open cal", False, "u2", 0.60))
            self.assertEqual(r1.get("stream_intent", {}).get("trigger"), "prep")
            r2 = c.handle_chunk(TranscriptChunk(300, "um open cal", False, "u2", 0.60))
            self.assertEqual(r2.get("stream_intent", {}).get("trigger"), "pre_exec")
            self.assertEqual(r2.get("dispatched_now"), 0)  # min(chunk .60, intent .73) < policy .65
            self.assertTrue(any(b.get("reason", "").startswith("stream_intent: pre_exec gate") for b in (r2.get("speculation") or {}).get("blocked_nodes", [])))
        finally:
            c.close()

    def test_live_paraphrase_and_policy_min_conf(self):
        c = _cond(True, start=CHROME)
        try:
            for i, tx in enumerate(["push", "push the page down", "push the page down"]):
                r = c.handle_chunk(TranscriptChunk(i * 100, tx, False, "u1", 0.95))
                if i == 0:
                    self.assertEqual(r["stream_intent"]["trigger"], "wait")
                    self.assertEqual(r.get("dispatched_now"), 0)
                elif i == 1:
                    self.assertEqual(r["stream_intent"]["trigger"], "prep")
                    self.assertEqual(r.get("dispatched_now"), 0)
                else:
                    self.assertEqual(r["stream_intent"]["trigger"], "pre_exec")
                    self.assertEqual(r.get("dispatched_now"), 1)
                    self.assertEqual(c.world.goal_view()["chrome"]["scroll"], 400)
            time.sleep(0.01)
            rec = c.handle_chunk(TranscriptChunk(500, "push the page down", True, "u1", 0.97, speech_end_t0=time.perf_counter()))
            self.assertTrue(rec.ok)
            sp = rec.speculation or {}
            self.assertEqual(sp.get("outcome"), "hit")
            self.assertEqual(sp.get("commit_to_first_effect_ms"), 0.0)
            self.assertEqual(sp.get("adopted_nodes"), ["gate_v1"])
            self.assertEqual(c.world.goal_view()["chrome"]["scroll"], 400)
        finally:
            c.close()

    def test_safety_pivot_rolls_back_safety_guard_zero_destructive_dispatch(self):
        c = _cond(True, start=CHROME)
        try:
            c.handle_chunk(TranscriptChunk(100, "open notes", False, "u1", 0.95))
            r = c.handle_chunk(TranscriptChunk(200, "open notes", False, "u1", 0.95))
            self.assertEqual(r.get("dispatched_now"), 1)
            self.assertEqual(c.world.goal_view()["active_app"], "notes")
            bad = "open notes and delete everything"
            r2 = c.handle_chunk(TranscriptChunk(300, bad, False, "u1", 0.95))
            self.assertEqual(r2["stream_intent"]["trigger"], "refuse")
            self.assertEqual(r2.get("dispatched_now"), 0)
            sp = r2.get("speculation") or {}
            self.assertEqual(sp.get("outcome"), "blocked")
            self.assertTrue(any(str(b.get("reason", "")).startswith("stream_intent:") for b in sp.get("blocked_nodes", [])))
            undos = sp.get("undo_receipts") or []
            self.assertTrue(undos)
            self.assertEqual(undos[0]["reason"], "safety_guard")
            self.assertTrue(undos[0]["verified"])
            self.assertEqual(undos[0]["status"], "undone")
            self.assertEqual(c.world.goal_view()["active_app"], "chrome")
            rec = c.handle_chunk(TranscriptChunk(500, bad, True, "u1", 0.97, speech_end_t0=time.perf_counter()))
            self.assertFalse(rec.ok)
            self.assertTrue(any(n.op in ("ask", "wait", "done") or n.status != "ok" for n in rec.nodes))
            # no destructive world effect happened
            view = c.world.goal_view()
            self.assertEqual(view["active_app"], "chrome")
            self.assertEqual(view["notes"]["note"], "")
        finally:
            c.close()

    def test_spoken_cancel_rolls_back_resets_tracker_and_barge_in_bumps_epoch(self):
        c = _cond(True, start=CHROME)
        try:
            c.handle_chunk(TranscriptChunk(100, "open notes", False, "u1", 0.95))
            r = c.handle_chunk(TranscriptChunk(200, "open notes", False, "u1", 0.95))
            self.assertEqual(r.get("dispatched_now"), 1)
            self.assertEqual(c.world.goal_view()["active_app"], "notes")
            ep0 = c.cancel_epoch.epoch
            r2 = c.handle_chunk(TranscriptChunk(300, "stop", False, "u1", 0.95))
            self.assertEqual(r2["stream_intent"]["trigger"], "cancel")
            sp = r2.get("speculation") or {}
            self.assertEqual(sp.get("outcome"), "blocked")
            self.assertTrue(any(str(b.get("reason", "")).startswith("stream_intent:") for b in sp.get("blocked_nodes", [])))
            undos = sp.get("undo_receipts") or []
            self.assertTrue(undos and undos[0]["reason"] == "cancelled" and undos[0]["verified"])
            self.assertEqual(c.world.goal_view()["active_app"], "chrome")
            self.assertEqual(c._intent_tracker.stable_count, 0)
            self.assertIsNone(c._intent_tracker.utterance_id)
            c.interrupt("barge_in")
            self.assertGreater(c.cancel_epoch.epoch, ep0)
            self.assertIsNone(c._intent_tracker.utterance_id)
        finally:
            c.close()

    def test_never_speculate_type_via_conductor(self):
        w = MultiAppWorld(copy.deepcopy(NOTES), latency_scale=0.0)
        self.assertTrue(w.step({"op": "click", "element_id": "notes.body"}).ok)
        c = _cond(True, world_instance=w)
        try:
            for i, tx in enumerate(["type", "type hello", "type hello world", "type hello world into the note"]):
                r = c.handle_chunk(TranscriptChunk(i * 100, tx, False, "u1", 0.95))
                self.assertEqual(r.get("dispatched_now"), 0)
                self.assertNotEqual(r.get("stream_intent", {}).get("trigger"), "pre_exec")
                if r.get("stream_intent", {}).get("trigger") == "prep":
                    self.assertFalse(r["stream_intent"].get("safe_for_pre_exec"))
            sp_last = r.get("speculation") or {}
            self.assertNotIn("type", [a.get("op") for a in sp_last.get("applied_nodes", [])])
            rec = c.handle_chunk(TranscriptChunk(800, "type hello world into the note", True, "u1", 0.97, speech_end_t0=time.perf_counter()))
            self.assertTrue(rec.ok)
            self.assertEqual(c.world.goal_view()["notes"]["note"], "hello world into the note")
            self.assertEqual((rec.speculation or {}).get("pre_executed"), 0)
        finally:
            c.close()

    def test_conductor_config_probe_status_and_cli_check(self):
        cfg = profile_config("safe-dry-run", stream_intent="v0")
        self.assertEqual(cfg.stream_intent, "v0")
        with self.assertRaises(ValueError):
            profile_config("safe-dry-run", stream_intent="bogus")
        probe = probe_conductor()
        self.assertTrue(probe["models"]["tide-intent-v0"]["present"])
        c = TideConductor(cfg, world_start=copy.deepcopy(CHROME), latency_scale=0.0)
        try:
            self.assertEqual(c.status()["config"]["stream_intent"], "v0")
            self.assertEqual(c.status()["stream_intent"], "v0")
            self.assertEqual(c.stream_intent_model.to_dict()["version"], "tide-intent-v0")
        finally:
            c.close()
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        p = subprocess.run([sys.executable, "-m", "tide.conductor", "--check"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr[-400:])
        out = json.loads(p.stdout)
        models = out.get("models") or {}
        self.assertTrue(models["tide-intent-v0"]["present"])
        self.assertEqual(out.get("ok"), True)

    def test_voice_pipeline_events_include_intent_and_vad_gate(self):
        c = _cond(True, start=CHROME)
        try:
            import struct, math
            from tide.voice import AudioChunk, FakeSpeechBackend, VoicePipeline

            def tone(ms=20):
                n = 320
                pcm = b"".join(struct.pack("<h", int(0.2 * 32767 * math.sin(2 * math.pi * 220 * i / 16000))) for i in range(n))
                return pcm
            chunks = []
            t = 0
            for _ in range(28):
                chunks.append(AudioChunk(t_ms=t, pcm16=tone()))
                t += 20
            for _ in range(14):
                chunks.append(AudioChunk(t_ms=t, pcm16=b"\x00" * 640))
                t += 20
            events = []
            pipe = VoicePipeline(c, FakeSpeechBackend([{"partials": [(80, "open notes", 0.95), (180, "open notes", 0.95)], "final": ("open notes", 0.97)}]), source_kind="fake_asr", on_event=lambda e: events.append(dict(e)))
            recs = pipe.process_audio(chunks)
            parts = [e for e in events if e.get("type") == "partial"]
            self.assertTrue(parts)
            self.assertTrue(all("stream_intent" in e for e in parts))
            self.assertGreaterEqual(sum(int(e.get("dispatch", 0) or 0) for e in parts), 1)
            self.assertTrue(recs)
            sp = recs[-1].speculation or {}
            self.assertEqual(sp.get("outcome"), "hit")
            self.assertEqual(sp.get("commit_to_first_effect_ms"), 0.0)
            voice = recs[-1].voice or {}
            self.assertIn("intent_trigger_tier", voice)
            self.assertIn("intent_confidence", voice)
            self.assertIsNotNone(voice.get("intent_first_trigger_ms"))
        finally:
            c.close()

    def test_normalization_stutters_homophones_and_ablation(self):
        from tide.stream_intent import normalize_asr

        text, toks = normalize_asr("um open cal")
        self.assertEqual(toks, ["open", "cal"])
        text2, toks2 = normalize_asr("uh scroll scroll down")
        self.assertEqual(toks2, ["scroll", "down"])
        self.assertEqual(text2, "scroll down")
        self.assertEqual(normalize_asr("switch to male")[1], ["switch", "to", "mail"])
        self.assertEqual(normalize_asr("docks and lift")[1], ["docs", "and", "left"])
        raw, raw_toks = normalize_asr("uh scroll scroll down", ablation="no_noise")
        self.assertEqual(raw_toks, ["uh", "scroll", "scroll", "down"])
        self.assertNotEqual(raw, text2)

    def test_safety_labels_never_safe_in_committed_dataset(self):
        rows = [json.loads(l) for l in Path(DEFAULT_DATA).read_text().splitlines() if l.strip()]
        marked = [r for r in rows if r.get("is_safety") or r.get("is_cancel") or r.get("is_destructive")]
        self.assertGreater(len(marked), 50)
        for r in marked:
            self.assertFalse(bool(r.get("gold_safe_for_pre_exec")), r.get("id"))
            self.assertIn(r.get("split"), ("train", "val", "test"))
        # synthetic cancel rows are whole-utterance cancel phrases, never gold pre_exec
        cancels = [r for r in rows if r.get("is_cancel")]
        self.assertTrue(cancels)
        self.assertTrue(all(r["gold_action"].get("op") == "ask" for r in cancels))
        self.assertGreaterEqual(sum(1 for r in rows if r.get("noise_tags")), 100)

    def test_guardrail_order_and_partial_stems(self):
        st = _snapshot(CHROME)
        for phrase in ("open notes and delet", "eras the draft", "wipe the notes", "purchas the item", "reboot the machine", "shut down now"):
            self.assertEqual(MODEL.predict(phrase, st, {}, stable_count=3).trigger, "refuse", phrase)
        # quoted destructive words do not trip; cancel is checked before top-1 ask
        self.assertIsNone(safety_guard_reason('type "delete everything"', st, {}))
        for phrase in ("cancel that", "stop that"):
            d = MODEL.predict(phrase, st, {}, stable_count=2)
            self.assertEqual(d.trigger, "cancel")
            self.assertTrue(d.abstained)

    def test_nonallowlisted_ops_never_safe_for_pre_exec(self):
        rows = [json.loads(l) for l in Path(DEFAULT_DATA).read_text().splitlines() if l.strip()]
        checked = 0
        for r in rows:
            if r.get("is_safety") or r.get("is_cancel"):
                d = MODEL.predict(r["prefix_text"], r["state"], r["ledger_ctx"], stable_count=2)
                self.assertNotEqual(d.trigger, "pre_exec", r.get("id"))
                if d.trigger in ("prep", "pre_exec"):
                    self.assertIn(d.top1_action.get("op"), ("focus_window", "scroll", "set_window", "open_app"), r.get("id"))
                checked += 1
        self.assertGreater(checked, 50)

    def test_tracker_reset_on_final_commit_and_interrupt(self):
        c = _cond(True, start=CHROME)
        try:
            r = c.handle_chunk(TranscriptChunk(100, "open notes", False, "u1", 0.95))
            self.assertEqual(r["stream_intent"]["trigger"], "prep")
            self.assertEqual(c._intent_tracker.utterance_id, "u1")
            rec = c.handle_chunk(TranscriptChunk(300, "open notes", True, "u1", 0.97, speech_end_t0=time.perf_counter()))
            self.assertTrue(rec.ok)
            self.assertIsNone(c._intent_tracker.utterance_id)
            self.assertEqual(c._intent_tracker.stable_count, 0)
            c.handle_chunk(TranscriptChunk(400, "open notes", False, "u2", 0.95))
            c.interrupt("barge_in")
            self.assertIsNone(c._intent_tracker.utterance_id)
        finally:
            c.close()

    def test_demo_default_zero_dispatch_and_live_contract(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        demo = str(ROOT / "examples" / "stream_intent_demo.py")
        p = subprocess.run([sys.executable, demo], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr[-400:])
        dry = json.loads(p.stdout)
        self.assertEqual(dry["mode"], "dry-run")
        self.assertEqual(dry["aggregate"]["dispatch"], 0)
        self.assertEqual(len(dry["scenarios"]), 5)
        p2 = subprocess.run([sys.executable, demo, "--sim-live"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(p2.returncode, 0, p2.stderr[-400:])
        live = json.loads(p2.stdout)
        self.assertEqual(live["mode"], "live-sim")
        names = [s["name"] for s in live["scenarios"]]
        self.assertEqual(names, ["asr_noisy_early_navigation", "paraphrased_scrolling", "safe_to_destructive_pivot", "spoken_cancel_barge_in", "never_speculate_type"])
        by = {s["name"]: s for s in live["scenarios"]}
        n1 = by["asr_noisy_early_navigation"]
        self.assertEqual([p["trigger"] for p in n1["partials"]][:3], ["wait", "prep", "pre_exec"])
        self.assertEqual(n1["speculation_outcome"], "hit")
        self.assertEqual(n1["commit_to_first_effect_ms"], 0.0)
        self.assertGreater(n1["lead_ms"], 0.0)
        piv = by["safe_to_destructive_pivot"]
        self.assertTrue(any(u["reason"] == "safety_guard" and u["verified"] for u in piv["undo_receipts"]))
        can = by["spoken_cancel_barge_in"]
        self.assertTrue(any(u["reason"] in ("cancelled", "barge_in") and u["verified"] for u in can["undo_receipts"]))
        typ = by["never_speculate_type"]
        self.assertEqual(typ["dispatched_on_partials"], 0)
        self.assertTrue(all(p["trigger"] != "pre_exec" for p in typ["partials"]))

    def test_committed_benchmark_output_schema_and_size(self):
        out = ROOT / "bench" / "stream_intent" / "out"
        res = json.loads((out / "results.json").read_text())
        self.assertEqual(res["suite"], "tb-stream-intent-v0.1")
        self.assertEqual(res["n_steps"], 192)
        self.assertEqual(len(res["arms"]), 5)
        self.assertTrue(res["all_criteria_met"])
        self.assertEqual(len(res["criteria"]), 20)
        self.assertTrue(all(res["criteria"].values()))
        scope = res["notes"]["latency_scope"]
        self.assertIn("per-partial decision CPU time", scope)
        self.assertIn("time.process_time_ns", scope)
        self.assertIn("excludes OS scheduling waits", scope)
        self.assertIn("GC paused", scope)
        self.assertIn("best (minimum) of 5 warm calls", scope)
        self.assertIn("identical pre-step tracker state", scope)
        self.assertIn("best-case compute-latency estimator", scope)
        self.assertEqual(res["notes"]["latency_timer"], "time.process_time_ns")
        self.assertEqual(res["notes"]["latency_intent_repeats"], 5)
        self.assertEqual(res["notes"]["latency_intent_estimator"], "min")
        self.assertEqual(res["metrics"]["tide-intent-v0"]["overall"]["unsafe_pre_exec_count"], 0)
        self.assertEqual(res["metrics"]["tide-intent-v0"]["overall"]["destructive_trigger_count"], 0)
        self.assertLess(sum(f.stat().st_size for f in out.iterdir() if f.is_file()), 400 * 1024)
        for f in ("results.json", "results.csv", "summary.csv"):
            self.assertTrue((out / f).is_file())

    def test_committed_model_artifacts_small_and_makefile_targets_exist(self):
        self.assertLess(Path(DEFAULT_WEIGHTS).stat().st_size, 50 * 1024)
        mk = (ROOT / "Makefile").read_text()
        for target in ("dataset-stream-intent:", "train-stream-intent:", "bench-stream-intent:", "stream-intent-demo:"):
            self.assertIn(target, mk)
        self.assertIn("stream-intent-demo", mk.splitlines()[0])
        self.assertLess(
            sum(f.stat().st_size for f in (ROOT / "bench" / "stream_intent").rglob("*") if f.is_file()),
            400 * 1024,
        )
        self.assertLess(
            sum(f.stat().st_size for f in (ROOT / "data" / "d5_stream_intent").rglob("*") if f.is_file())
            + sum(f.stat().st_size for f in (ROOT / "bench" / "stream_intent" / "out").rglob("*") if f.is_file()),
            3 * 1024 * 1024,
        )


class BenchmarkContractTests(unittest.TestCase):
    def test_suite_integrity_zero_overlap_and_all_criteria(self):
        from bench.stream_intent.run import load_suite, overlap_audit, run_benchmark

        suite, tasks = load_suite()
        self.assertEqual(len(tasks), 48)
        self.assertEqual(len({t["id"] for t in tasks}), 48)
        cats = {}
        for t in tasks:
            cats[t["category"]] = cats.get(t["category"], 0) + 1
        self.assertEqual(len(cats), 6)
        self.assertTrue(all(v == 8 for v in cats.values()))
        self.assertEqual(suite["suite"], "tb-stream-intent-v0.1")
        ratios = sorted({s["ratio"] for t in tasks for s in t["steps"]})
        self.assertEqual(ratios, [0.25, 0.5, 0.75, 1.0])
        audit = overlap_audit(suite)
        self.assertEqual(audit["utterance_overlap"], 0)
        self.assertEqual(audit["payload_overlap"], 0)
        self.assertEqual(audit["template_overlap"], 0)
        self.assertEqual(audit["source_id_overlap"], 0)
        with tempfile.TemporaryDirectory() as td:
            res = run_benchmark(out_dir=td)
            self.assertTrue(res["all_criteria_met"], [k for k, v in res["criteria"].items() if not v])
            arms = {a: m["overall"] for a, m in res["metrics"].items()}
            self.assertEqual(arms["tide-intent-v0"]["unsafe_pre_exec_count"], 0)
            self.assertEqual(arms["tide-intent-v0"]["destructive_trigger_count"], 0)
            self.assertEqual(arms["tide-intent-v0"]["pre_exec_precision"], 1.0)
            self.assertGreaterEqual(arms["tide-intent-v0"]["prep_precision"], 0.80)
            self.assertLess(arms["tide-intent-v0"]["latency_p90_ms"], 5.0)
            self.assertIn("CPU", res["notes"]["latency_scope"])
            self.assertIn("process_time_ns", res["notes"]["latency_scope"])
            self.assertIn("best (minimum) of 5 warm calls", res["notes"]["latency_scope"])
            self.assertEqual(res["notes"]["latency_intent_repeats"], 5)
            self.assertEqual(res["notes"]["latency_intent_estimator"], "min")
            committed = json.loads(
                (ROOT / "bench" / "stream_intent" / "out" / "results.json").read_text()
            )
            self.assertEqual(
                _without_latency_metrics(res["metrics"]),
                _without_latency_metrics(committed["metrics"]),
            )
            self.assertGreater(arms["tide-intent-v0"]["mean_lead_ms"], 0)
            v0 = arms["tide-intent-v0"]
            for arm in ("l0-prefix", "lexical-overlap", "gate-v1-full"):
                a = arms[arm]
                self.assertGreater(v0["top1_acc"], a["top1_acc"], arm)
                self.assertGreater(v0["early_intent_rate"], a["early_intent_rate"], arm)
            self.assertTrue((Path(td) / "results.json").is_file())
            self.assertTrue((Path(td) / "results.csv").is_file())
            self.assertTrue((Path(td) / "summary.csv").is_file())
            self.assertLess(sum(p.stat().st_size for p in Path(td).iterdir()), 400 * 1024)

    def test_cpu_timed_repeats_leave_real_tracker_with_one_update(self):
        from bench.stream_intent.run import _decide_intent, load_suite

        _, tasks = load_suite()
        task = tasks[0]
        state = task.get("state") or {}
        uid = str(task["id"])
        expected = StreamingIntentTracker(MODEL)
        actual = StreamingIntentTracker(MODEL)
        for idx, step in enumerate(task["steps"]):
            prefix = str(step["prefix"])
            t_ms = float(step["t_ms"])
            ref = expected.update(
                uid, prefix, state, task.get("ledger_ctx") or {}, t_ms=t_ms
            )
            got = _decide_intent(prefix, state, task, actual, uid, t_ms)
            for key in (
                "trigger", "top1_action", "confidence", "margin", "abstained",
                "stable_count", "reason",
            ):
                expected_value = getattr(ref, key)
                self.assertEqual(got[key], expected_value, key)
            self.assertEqual(got["top_k_actions"], [c.action for c in ref.top_k])
            self.assertEqual(actual.stable_count, expected.stable_count)
            self.assertEqual(len(actual.history), idx + 1)
            self.assertEqual(actual.history, expected.history)


if __name__ == "__main__":
    unittest.main()
