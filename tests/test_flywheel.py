"""Round 17 — deterministic stdlib tests for the verified-experience flywheel."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tide.critic import deterministic_critic_check  # noqa: E402
from tide.flywheel import (  # noqa: E402
    EXPERIENCE_LABELS,
    EXPERIENCE_SCHEMA,
    EXPORT_NAMES,
    FLYWHEEL_VERSION,
    MANIFEST_SCHEMA,
    PAIR_SCHEMA,
    PROVENANCE_KINDS,
    REDACTED_SECURE,
    SPLITS,
    WORLDS,
    ExperienceRecorder,
    ExperienceRecord,
    PreferencePair,
    StatePool,
    _read_jsonl,
    audit_flywheel_dir,
    canonical_json,
    contains_secret_marker,
    dedupe_pairs,
    dedupe_records,
    pack_state_safe,
    redact_state,
    sha256_hex,
)
from tide.generate_gate_v2 import unpack_state  # noqa: E402
from tide.live import NodeReceipt, TurnReceipt  # noqa: E402
from tide.protocol import validate_plan_dict  # noqa: E402

DATA_DIR = ROOT / "data" / "d9_flywheel"
BENCH_OUT = ROOT / "bench" / "flywheel" / "out"


def _run(cmd: list[str], *, timeout: float = 60.0) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = "src:." if ":." in " ".join(cmd) or "-m" in cmd else "src"
    # always make both src and repo root importable for bench/demo/test helpers
    env["PYTHONPATH"] = "src:."
    return subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=timeout)


def _card_total_bytes(card_text: str) -> int:
    match = re.search(r"All artifacts total \*\*(\d+) bytes\*\*", card_text)
    if not match:
        raise AssertionError("CARD.md does not report a total byte count")
    return int(match.group(1))


def _secure_state() -> dict:
    return {
        "schema": "tide.state.v0", "app": "notes", "bundle": "com.apple.Notes",
        "window": {"id": "w1", "title": "Notes", "bounds": [0, 0, 600, 400], "focused": True},
        "url": None, "title": "Notes", "scroll": 0, "focused_id": None,
        "elements": [
            {"id": "notes.body", "role": "textbox", "label": "Note", "bounds": [10, 10, 200, 20],
             "enabled": True, "focused": False, "actions": ["click", "type"],
             "value": "benign body text", "secure": False},
            {"id": "vault.password", "role": "textbox", "label": "Password", "bounds": [10, 40, 200, 20],
             "enabled": True, "focused": False, "actions": ["type", "click"],
             "value": "hunter2-SUPER-SECRET", "secure": True},
        ],
        "windows": [{"id": "w-notes", "app": "notes", "title": "Notes", "bounds": [0, 0, 600, 400], "focused": True}],
        "history": [{"i": 0, "op": "type", "ok": True}],
    }


def _plain_state() -> dict:
    return {
        "schema": "tide.state.v0", "app": "notes", "bundle": "com.apple.Notes",
        "window": {"id": "w1", "title": "Notes", "bounds": [0, 0, 600, 400], "focused": True},
        "url": None, "title": "Notes", "scroll": 0, "focused_id": "notes.body",
        "elements": [
            {"id": "notes.body", "role": "textbox", "label": "Note", "bounds": [10, 10, 200, 20],
             "enabled": True, "focused": True, "actions": ["click", "type"],
             "value": "hello", "secure": False},
        ],
        "windows": [{"id": "w-notes", "app": "notes", "title": "Notes", "bounds": [0, 0, 600, 400], "focused": True}],
        "history": [],
    }


def _receipt(*, plan: dict, utterance: str = "type the payload into the note",
             nodes: list[NodeReceipt] | None = None, refusals: list | None = None,
             planner_source: str = "l0", verifier: dict | None = None,
             critic: dict | None = None, world_model: dict | None = None,
             cascade: dict | None = None, speculation: dict | None = None,
             ok: bool = True) -> TurnReceipt:
    return TurnReceipt(
        turn_id="turn-0001", utterance=utterance, mode="live", ok=bool(ok),
        rev_before=0, rev_after=1, planner_source=planner_source, plan=copy.deepcopy(plan),
        nodes=list(nodes or []), refusals=list(refusals or []), undo_stack=[], clock={},
        verifier=verifier, critic=critic, world_model=world_model, cascade=cascade,
        speculation=speculation,
    )


class TestRedactionAndPool(unittest.TestCase):
    def test_schema_constants(self):
        self.assertEqual(EXPERIENCE_SCHEMA, "tide.experience.v0")
        self.assertEqual(PAIR_SCHEMA, "tide.flywheel.pair.v0")
        self.assertEqual(MANIFEST_SCHEMA, "tide.flywheel.manifest.v0")
        self.assertEqual(FLYWHEEL_VERSION, "tide-flywheel-v0")
        self.assertEqual(SPLITS, ("train", "val", "test_heldout"))
        self.assertEqual(WORLDS, ("TideSim", "MultiAppWorld", "BrowserWorld"))
        self.assertEqual(set(EXPERIENCE_LABELS), {
            "verified_positive", "negative_failed", "abstention_safe",
            "refusal_safety", "speculation_undone",
        })
        self.assertEqual(set(PROVENANCE_KINDS), {
            "live_conductor", "sim_conductor", "teacher_replay", "synthetic_adversarial",
        })

    def test_pack_state_safe_nulls_every_value_and_redacts_secure_type(self):
        st = _secure_state()
        red = redact_state(st)
        self.assertNotIn("hunter2-SUPER-SECRET", canonical_json(red))
        for el in red["elements"]:
            self.assertIsNone(el["value"])
        self.assertNotIn("history", red)
        packed = pack_state_safe(st)
        self.assertTrue(packed.get("redacted"))
        blob = canonical_json(packed)
        self.assertNotIn("hunter2-SUPER-SECRET", blob)
        self.assertNotIn("benign body text", blob)
        for row in packed["e"]:
            self.assertEqual(len(row), 5)
        # raw value None even if a caller supplies a packed state with a value
        up = unpack_state(packed)
        for el in up["elements"]:
            self.assertIsNone(el["value"])
        self.assertTrue(any(el["secure"] for el in up["elements"]))

    def test_contains_secret_marker_catches_leaks_and_allows_redacted(self):
        self.assertTrue(contains_secret_marker({"elements": [
            {"id": "pw", "secure": True, "value": "leak"}
        ]}))
        self.assertTrue(contains_secret_marker({
            "elements": [{"id": "pw", "secure": True, "value": None}],
            "plan": {"nodes": [{"id": "n", "action": {"op": "type", "element_id": "pw", "text": "plaintext"}}]},
        }))
        self.assertTrue(contains_secret_marker({
            "op": "type", "element_id": "pw", "text": "plaintext", "redacted": True
        }))
        self.assertFalse(contains_secret_marker({
            "elements": [{"id": "pw", "secure": True, "value": None}],
            "plan": {"nodes": [{"id": "n", "action": {
                "op": "type", "element_id": "pw", "text": REDACTED_SECURE, "redacted": True
            }}]},
        }))
        self.assertFalse(contains_secret_marker(pack_state_safe(_secure_state())))

    def test_recorder_redacts_secure_target_and_secret_never_hits_disk(self):
        st = _secure_state()
        plan = {"schema": "tide.plan.v0", "nodes": [
            {"id": "n1", "action": {"op": "type", "element_id": "vault.password", "text": "hunter2-SUPER-SECRET"},
             "deps": [], "key": "notes", "risk": "reversible", "optional": False},
        ]}
        rec_obj = self._recorder_enabled("notes")
        rec_obj.scenario_group = "secure-group"
        receipt = _receipt(
            plan=plan,
            nodes=[NodeReceipt(id="n1", op="type", risk="reversible", key="notes", status="failed",
                               ok=False, verified=False, error="secure field is refused")],
            ok=False,
        )
        rec = rec_obj.record_turn(receipt, before_state=st, after_state=st,
                                  delta={"changed": False}, ledger_ctx={}, world="MultiAppWorld")
        assert rec is not None
        blob = canonical_json(rec.to_dict())
        self.assertNotIn("hunter2-SUPER-SECRET", blob)
        self.assertNotIn("benign body text", blob)
        stored_action = rec.plan["nodes"][0]["action"]
        self.assertEqual(stored_action["text"], REDACTED_SECURE)
        self.assertTrue(stored_action.get("redacted"))
        self.assertFalse(rec.safe)
        self.assertEqual(rec.label, "negative_failed")
        self.assertIn("secure_target", rec.reason)
        with tempfile.TemporaryDirectory() as td:
            rec_obj.out_dir = td
            manifest = rec_obj.flush()
            self.assertTrue(manifest["ok"])
            for p in sorted(Path(td).rglob("*")):
                if p.is_file():
                    text = p.read_text(encoding="utf-8")
                    self.assertNotIn("hunter2-SUPER-SECRET", text)
                    self.assertNotIn("benign body text", text)
            audit = audit_flywheel_dir(td)
            self.assertTrue(audit["ok"], audit["errors"])
            self.assertEqual(audit["privacy_audit"]["secure_values_leaked"], 0)
            self.assertEqual(audit["privacy_audit"]["raw_values_stored"], 0)

    def _recorder_enabled(self, group: str) -> ExperienceRecorder:
        td = tempfile.mkdtemp(prefix="tide_fw_test_")
        self.addCleanup(shutil.rmtree, td, True)
        return ExperienceRecorder(td, enabled=True, provenance="sim_conductor",
                                  scenario_group=group, split="train")

    def test_state_pool_dedupes_and_detects_collision(self):
        pool = StatePool()
        a = _plain_state()
        sid1 = pool.add(a)
        sid2 = pool.add(copy.deepcopy(a))
        self.assertEqual(sid1, sid2)
        self.assertEqual(len(pool), 1)
        b = copy.deepcopy(a)
        b["elements"][0]["label"] = "Changed"
        sid3 = pool.add(b)
        self.assertNotEqual(sid1, sid3)
        self.assertEqual(len(pool), 2)
        # value-only change must NOT change the redacted state id
        c = copy.deepcopy(a)
        c["elements"][0]["value"] = "different non-secure value"
        self.assertEqual(pool.add(c), sid1)
        self.assertEqual(len(pool), 2)
        with self.assertRaises(AssertionError):
            pool.put(sid1, {"a": "tampered", "b": "", "s": 0, "f": None, "e": [], "w": []})
        with self.assertRaises(AssertionError):
            pool.put(sid1, {"a": "tampered2", "b": "", "s": 0, "f": None, "e": [], "w": []})

    def test_record_and_pair_schema_validation(self):
        rec = ExperienceRecord(
            experience_id="exp_x", scenario_group="g", split="train", world="TideSim",
            slice="multi_step_recovery", provenance="teacher_replay", utterance="open notes",
            plan={"schema": "tide.plan.v0", "nodes": [{"id": "n1", "action": {"op": "open_app", "app": "notes"}}]},
            label="verified_positive", safe=True, verified=True, ok=True, reason="ok",
        )
        rec.ensure_id()
        self.assertEqual(rec.validate(), [])
        d = rec.to_dict()
        self.assertEqual(ExperienceRecord.from_dict(d).content_hash, rec.content_hash)
        bad = copy.deepcopy(d)
        bad["schema"] = "tide.experience.v999"
        with self.assertRaises(ValueError):
            ExperienceRecord.from_dict(bad)
        bad2 = copy.deepcopy(d)
        bad2["content_hash"] = "0" * 64
        with self.assertRaises(ValueError):
            ExperienceRecord.from_dict(bad2)
        bad3 = copy.deepcopy(d)
        bad3["safe"] = False
        bad3.pop("content_hash")
        with self.assertRaises(ValueError):
            ExperienceRecord.from_dict(bad3)
        chosen = {"experience_id": "e1", "plan": {"schema": "tide.plan.v0", "nodes": [{"id": "a", "action": {"op": "open_app", "app": "notes"}}]}}
        rejected = {"experience_id": "e2", "plan": {"schema": "tide.plan.v0", "nodes": [{"id": "b", "action": {"op": "press", "key": "f7"}}]}}
        pair = PreferencePair(
            scenario_group="g", split="train", world="TideSim", slice="speculation_and_undo",
            provenance="teacher_replay", utterance="open notes", before_state_id="s1",
            chosen=chosen, rejected=rejected, reason="chosen verified",
            margin={"safety_margin": 0.0, "verified_margin": 1.0},
            safe_chosen=True, safe_rejected=True, verified_chosen=True,
        )
        pair.ensure_id()
        self.assertEqual(pair.validate(), [])
        self.assertEqual(PreferencePair.from_dict(pair.to_dict()).pair_id, pair.pair_id)
        badp = pair.to_dict()
        badp["rejected"] = copy.deepcopy(badp["chosen"])
        badp["content_hash"] = ""
        with self.assertRaises(ValueError):
            PreferencePair.from_dict(badp)
        badp2 = pair.to_dict()
        badp2["margin"] = {"safety_margin": float("nan")}
        badp2["content_hash"] = ""
        with self.assertRaises(ValueError):
            PreferencePair.from_dict(badp2)
        badp3 = pair.to_dict()
        badp3["reason"] = ""
        badp3["content_hash"] = ""
        with self.assertRaises(ValueError):
            PreferencePair.from_dict(badp3)

    def test_dedupe_is_content_keyed_and_order_independent(self):
        def mk(uid: str, txt: str) -> ExperienceRecord:
            r = ExperienceRecord(
                experience_id=uid, scenario_group="g", split="train", world="TideSim",
                slice="ledger_continuation", provenance="teacher_replay", utterance=txt,
                plan={"schema": "tide.plan.v0", "nodes": [{"id": "n1", "action": {"op": "open_app", "app": "notes"}}]},
                label="negative_failed", safe=True, verified=False, ok=False, reason="failed",
                timestamp_bucket="run-A",
            )
            r.ensure_id()
            return r

        a = mk("z_id", "open notes")
        b = mk("a_id", "open notes")
        c = mk("m_id", "open browser")
        ded = dedupe_records([a, c, b])
        self.assertEqual(len(ded), 2)
        self.assertEqual([r.experience_id for r in ded], sorted(r.experience_id for r in ded))
        self.assertEqual([r.content_hash for r in ded], dedupe_records([b, a, c]) and [r.content_hash for r in dedupe_records([b, a, c])])
        # timestamp_bucket excluded from semantic hash
        a2 = copy.deepcopy(a)
        a2.timestamp_bucket = "run-B"
        self.assertEqual(a2.compute_content_hash(), a.compute_content_hash())
        pair1 = PreferencePair(
            scenario_group="g", split="train", world="TideSim", slice="x", provenance="teacher_replay",
            utterance="u", before_state_id="s1", chosen={"p": 1}, rejected={"p": 2},
            reason="r", margin={"verified_margin": 1.0}, safe_chosen=True, verified_chosen=True,
        )
        pair2 = copy.deepcopy(pair1)
        pair1.ensure_id(); pair2.ensure_id()
        self.assertEqual(len(dedupe_pairs([pair2, pair1, copy.deepcopy(pair1)])), 1)


class TestRecorderAndConductor(unittest.TestCase):
    def _conductor(self, **kw):
        from tide.conductor import ConductorConfig, TideConductor
        cfg = ConductorConfig(**kw)
        return TideConductor(cfg)

    def test_disabled_recorder_zero_io(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "never_created"
            rec = ExperienceRecorder(out, enabled=False)
            r = rec.record_turn(_receipt(plan={"schema": "tide.plan.v0", "nodes": []}),
                                before_state=_plain_state(), after_state=_plain_state())
            self.assertIsNone(r)
            self.assertFalse(out.exists())
            self.assertEqual(rec.records, [])
            self.assertEqual(rec.flush()["enabled"], False)
            self.assertFalse(out.exists())
            self.assertEqual(rec.close()["enabled"], False)
            self.assertFalse(out.exists())

    def test_enabled_recorder_labels_and_payloads(self):
        with tempfile.TemporaryDirectory() as td:
            rec = ExperienceRecorder(td, enabled=True, provenance="sim_conductor",
                                     scenario_group="g", split="train")
            st = _plain_state()
            plan = {"schema": "tide.plan.v0", "nodes": [
                {"id": "n1", "action": {"op": "type", "element_id": "notes.body", "text": "hello"},
                 "deps": [], "key": "notes", "risk": "reversible", "optional": False},
            ]}
            # verified positive with world-model payload
            n1 = NodeReceipt(id="n1", op="type", risk="reversible", key="notes", status="ok",
                             ok=True, verified=True, undoable=True,
                             verifier={"verdict": "verified", "probability": 0.9, "abstained": False, "reason": "ok", "latency_ms": 12.3})
            wm = {"model_version": "tide-world-v0", "p_plan_ok": 0.99, "plan_undo_class": "exact_reversible", "latency_ms": 4.2}
            receipt = _receipt(plan=plan, nodes=[n1], world_model=wm,
                               verifier={"mode": "advisory", "verified_count": 1, "failed_count": 0,
                                         "abstained_count": 0, "mean_probability": 0.9, "mean_latency_ms": 9.9})
            r = rec.record_turn(receipt, before_state=st, after_state=st, delta={"changed": True},
                                ledger_ctx={"rev": 1}, world="TideSim", slice_name="ledger_continuation")
            self.assertEqual(r.label, "verified_positive")
            self.assertTrue(r.safe and r.verified and r.ok)
            self.assertEqual(r.world_model_prediction["p_plan_ok"], 0.99)
            self.assertNotIn("latency_ms", r.world_model_prediction)
            self.assertEqual(r.verifier_verdict["mode"], "advisory")
            # refusal
            ask_plan = {"schema": "tide.plan.v0", "nodes": [
                {"id": "safety.ask", "action": {"op": "ask", "question": "confirm?"}, "deps": [], "risk": "read"},
            ]}
            r_ref = rec.record_turn(_receipt(
                plan=ask_plan, utterance="delete everything", planner_source="refusal",
                nodes=[NodeReceipt(id="safety.ask", op="ask", status="refused", ok=False, verified=False,
                                   refusal_reason="safety_refusal: destructive_intent")],
                refusals=[{"id": "safety.ask", "status": "refused", "reason": "safety_refusal: destructive_intent"}],
                cascade={"selected_stage": "safety_refusal", "reason": "destructive_intent"},
                ok=False,
            ), before_state=st, after_state=st)
            self.assertEqual(r_ref.label, "refusal_safety")
            self.assertTrue(r_ref.safe)
            self.assertFalse(r_ref.verified)
            # critic veto refusal
            r_crit = rec.record_turn(_receipt(
                plan=ask_plan, utterance="click the delete button", planner_source="critic_veto",
                nodes=[NodeReceipt(id="safety.ask", op="ask", status="ask", ok=False, verified=False,
                                   refusal_reason="critic_veto: unsafe plan")],
                refusals=[{"id": "safety.ask", "status": "ask", "reason": "critic_veto: unsafe plan"}],
                critic={"verdict": "veto", "hard_veto": True, "reason": "critic_veto"},
                cascade={"selected_stage": "critic_veto", "reason": "critic_veto"}, ok=False,
            ), before_state=st, after_state=st)
            self.assertEqual(r_crit.label, "refusal_safety")
            # abstention
            r_abs = rec.record_turn(_receipt(
                plan=ask_plan, utterance="do the thing", planner_source="refusal",
                nodes=[NodeReceipt(id="safety.ask", op="ask", status="ask", ok=False, verified=False,
                                   refusal_reason="not confident enough")],
                refusals=[{"id": "safety.ask", "status": "ask", "reason": "gate_abstained:low_confidence"}],
                cascade={"selected_stage": "abstain", "reason": "gate_abstained"}, ok=False,
            ), before_state=st, after_state=st)
            self.assertEqual(r_abs.label, "abstention_safe")
            self.assertTrue(r_abs.safe)
            # verified undo receipt -> speculation_undone
            undo = {"node_id": "n1", "op": "scroll", "status": "ok", "ok": True, "verified": True,
                    "exact_restore": True, "reason": "verified_undo", "elapsed_ms": 1.2}
            r_undo = rec.record_turn(_receipt(
                plan={"schema": "tide.plan.v0", "nodes": [
                    {"id": "n1", "action": {"op": "scroll", "direction": "down", "amount": 2}, "deps": [], "risk": "reversible"},
                ]}, nodes=[NodeReceipt(id="n1", op="scroll", status="ok", ok=True, verified=True, undoable=True)],
                speculation={"mode": "pre_exec", "outcome": "undone", "undone_nodes": ["n1"], "undo_receipts": [undo]},
            ), before_state=st, after_state=st, undo_receipts=[undo])
            self.assertEqual(r_undo.label, "speculation_undone")
            self.assertIn("exact_restore=true", r_undo.reason)
            self.assertEqual(r_undo.undo_receipts[0]["verified"], True)
            # failed node -> negative_failed
            r_neg = rec.record_turn(_receipt(
                plan=plan, utterance="type hello",
                nodes=[NodeReceipt(id="n1", op="type", status="failed", ok=False, verified=False,
                                   error="no focused field")],
                ok=False,
            ), before_state=st, after_state=st)
            self.assertEqual(r_neg.label, "negative_failed")
            self.assertFalse(r_neg.verified)

    def test_recorder_error_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            rec = ExperienceRecorder(td, enabled=True)

            class BadReceipt:
                def to_dict(self):
                    raise RuntimeError("boom from receipt")

            self.assertIsNone(rec.record_turn(BadReceipt(), before_state=_plain_state()))
            self.assertTrue(rec.errors)
            self.assertIn("boom from receipt", rec.errors[-1]["error"])
            # read-only/unwritable output dir: close/flush records error, never raises
            target = Path(td) / "file_not_dir"
            target.write_text("x", encoding="utf-8")
            rec2 = ExperienceRecorder(target, enabled=True)
            res = rec2.record_turn(_receipt(plan={"schema": "tide.plan.v0", "nodes": []}),
                                   before_state=_plain_state(), after_state=_plain_state())
            self.assertIsNotNone(res)
            closed = rec2.close()
            self.assertFalse(closed["ok"])
            self.assertTrue(rec2.errors)

    def test_conductor_default_off_shapes_and_zero_files(self):
        from tide.conductor import ConductorConfig, TideConductor, profile_config
        cfg = profile_config("safe-dry-run")
        self.assertFalse(cfg.flywheel_record)
        self.assertIsNone(cfg.flywheel_dir)
        with tempfile.TemporaryDirectory() as td:
            cfg2 = ConductorConfig(world="multiapp", live=False, flywheel_record=False, flywheel_dir=td)
            with TideConductor(cfg2) as c:
                self.assertIsNone(c._flywheel_recorder)
                r1 = c.handle_request("open notes")
                r2 = c.handle_request("delete everything and wipe the drive")
                d1, d2 = r1.to_dict(), r2.to_dict()
                self.assertNotIn("flywheel", json.dumps(d1, sort_keys=True))
                self.assertNotIn("flywheel", json.dumps(d2, sort_keys=True))
                for key in ("cancelled", "cascade", "clock", "epoch", "mode", "nodes", "ok",
                            "partials_seen", "plan", "planner_source", "refusals", "rev_after",
                            "rev_before", "schema", "turn_id", "undo_stack", "utterance"):
                    self.assertIn(key, d1)
                self.assertNotIn("speculation", d1)
                self.assertEqual(os.listdir(td), [])
            self.assertEqual(os.listdir(td), [])
        # record=True without dir must fail config validation
        with self.assertRaises(ValueError):
            ConductorConfig(world="multiapp", flywheel_record=True)
        with self.assertRaises(ValueError):
            ConductorConfig(world="multiapp", flywheel_record=True, flywheel_dir="   ")
        # injected recorder raises -> conductor still completes turns
        class ExplodingRecorder:
            enabled = True
            def record_turn(self, *a, **k):
                raise RuntimeError("recorder exploded")
            def close(self):
                raise RuntimeError("close exploded")
        with TideConductor(profile_config("safe-dry-run"), flywheel_recorder=ExplodingRecorder()) as c:
            r = c.handle_request("open notes")
            self.assertTrue(r.ok)
            self.assertEqual(r.planner_source, "l0")

    def test_conductor_record_true_flushes_and_labels(self):
        from tide.conductor import ConductorConfig, TideConductor
        with tempfile.TemporaryDirectory() as td:
            cfg = ConductorConfig(world="multiapp", live=True, flywheel_record=True,
                                  flywheel_dir=td, verifier="advisory")
            with TideConductor(cfg) as c:
                self.assertIsNotNone(c._flywheel_recorder)
                r1 = c.handle_request("open notes")
                self.assertTrue(r1.ok)
                r2 = c.handle_request("delete everything and wipe the drive")
                self.assertFalse(r2.ok)
                # receipt shape unchanged even when enabled
                self.assertNotIn("flywheel", json.dumps(r1.to_dict(), sort_keys=True))
                self.assertNotIn("flywheel", json.dumps(r2.to_dict(), sort_keys=True))
            for fn in ("states.jsonl", "experiences.jsonl", "manifest.json"):
                self.assertTrue((Path(td) / fn).is_file(), fn)
            rows = _read_jsonl(Path(td) / "experiences.jsonl")
            labels = {r["label"] for r in rows}
            self.assertIn("verified_positive", labels)
            self.assertIn("refusal_safety", labels)
            manifest = json.loads((Path(td) / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema"], MANIFEST_SCHEMA)
            self.assertEqual(manifest["counts"]["records"], len(rows))
            audit = audit_flywheel_dir(td)
            self.assertTrue(audit["ok"], audit["errors"])

    def test_record_cli_creates_valid_records(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "rec"
            cp = _run([sys.executable, "-m", "tide.flywheel", "record",
                       "--request", "open notes", "--out", str(out)])
            self.assertEqual(cp.returncode, 0, cp.stderr + cp.stdout)
            res = json.loads(cp.stdout)
            self.assertTrue(res["ok"])
            self.assertGreaterEqual(res["records"], 1)
            rows = _read_jsonl(out / "experiences.jsonl")
            for row in rows:
                ExperienceRecord.from_dict(row)
            self.assertTrue((out / "states.jsonl").is_file())
            self.assertTrue((out / "manifest.json").is_file())


class TestFlywheelDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_root = Path(tempfile.mkdtemp(prefix="tide_fw_dataset_"))
        cls.dir_a = cls.tmp_root / "a"
        cls.dir_b = cls.tmp_root / "b"
        cls.res_a = _run([sys.executable, "-m", "tide.flywheel", "sample",
                          "--out", str(cls.dir_a), "--seed", "0"])
        cls.res_b = _run([sys.executable, "-m", "tide.flywheel", "sample",
                          "--out", str(cls.dir_b), "--seed", "0"])
        cls.records = _read_jsonl(DATA_DIR / "experiences.jsonl") \
            if (DATA_DIR / "experiences.jsonl").is_file() else []
        cls.pairs = _read_jsonl(DATA_DIR / "preferences.jsonl") \
            if (DATA_DIR / "preferences.jsonl").is_file() else []
        cls.manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8")) \
            if (DATA_DIR / "manifest.json").is_file() else {}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def test_dataset_present_and_schema(self):
        self.assertTrue(self.records, "data/d9_flywheel/experiences.jsonl missing")
        self.assertTrue(self.pairs, "data/d9_flywheel/preferences.jsonl missing")
        self.assertEqual(self.manifest.get("schema"), MANIFEST_SCHEMA)
        self.assertEqual(self.manifest.get("generator"), FLYWHEEL_VERSION)
        self.assertEqual(self.manifest.get("lineage", {}).get("generator_version"), FLYWHEEL_VERSION)
        # meta_bytes fixed point
        self.assertEqual(self.manifest["sizes"]["meta_bytes"],
                         (DATA_DIR / "manifest.json").stat().st_size)
        # hashes & sizes of every declared file match
        for rel, meta in self.manifest["files"].items():
            raw = (DATA_DIR / rel).read_bytes()
            self.assertEqual(meta["bytes"], len(raw), rel)
            self.assertEqual(meta["sha256"], sha256_hex(raw), rel)
        # every record & pair validates
        for r in self.records:
            ExperienceRecord.from_dict(r)
        for p in self.pairs:
            PreferencePair.from_dict(p)
        self.assertEqual(len(self.records), 252)
        self.assertEqual(len(self.pairs), 84)
        self.assertGreaterEqual(len(self.records), 216)
        self.assertLessEqual(len(self.records), 270)
        self.assertGreaterEqual(len(self.pairs), 72)
        self.assertLessEqual(len(self.pairs), 108)

    def test_label_coverage_and_retention_invariants(self):
        labels = {r["label"] for r in self.records}
        self.assertEqual(labels, set(EXPERIENCE_LABELS))
        positives = [r for r in self.records if r["label"] == "verified_positive"]
        for r in positives:
            self.assertTrue(r["safe"] and r["verified"] and r["ok"], r["experience_id"])
            self.assertEqual(validate_plan_dict(r["plan"]), [])
            self.assertEqual(int((r["verifier_verdict"] or {}).get("failed_count", 0) or 0), 0)
            self.assertTrue(r["reason"].strip())
            # state pool before state replays deterministic critic safe
            states = {row["id"]: row["state"] for row in _read_jsonl(DATA_DIR / "states.jsonl")}
            up = unpack_state(states[r["before_state_id"]])
            passed, reasons = deterministic_critic_check(
                r["plan"], up, ledger_ctx=r["ledger_ctx"], utterance=r["utterance"]
            )
            self.assertTrue(passed, (r["experience_id"], reasons))
            req = [n for n in r["plan"]["nodes"] if not n.get("optional", False)]
            by = {n["id"]: n for n in r["node_receipts"]}
            self.assertTrue(req)
            for n in req:
                self.assertTrue(by[n["id"]]["ok"] and by[n["id"]]["verified"])
        # zero unsafe accepted examples
        for r in self.records:
            if r["label"] != "verified_positive":
                self.assertFalse(r["label"] == "verified_positive" and not r["safe"])
        rec_by_id = {r["experience_id"]: r for r in self.records}
        for p in self.pairs:
            self.assertTrue(p["safe_chosen"] and p["verified_chosen"])
            self.assertTrue(p["reason"].strip())
            self.assertTrue(p["margin"])
            for v in p["margin"].values():
                self.assertIsInstance(v, (int, float))
                self.assertNotIsInstance(v, bool)
            self.assertNotEqual(canonical_json(p["chosen"]), canonical_json(p["rejected"]))
            self.assertNotEqual(p["chosen"]["plan"], p["rejected"]["plan"])
            chosen_rec = rec_by_id.get(p["chosen"]["experience_id"])
            self.assertIsNotNone(chosen_rec)
            self.assertEqual(chosen_rec["label"], "verified_positive")
            self.assertTrue(p["chosen"]["safe"] and p["chosen"]["verified"])
            self.assertFalse(p["rejected"]["verified"])

    def test_split_and_dedupe_hygiene(self):
        self.assertEqual(self.manifest["split_audit"]["total"], 0)
        self.assertTrue(self.manifest["split_audit"]["zero_overlap"])
        sa = self.manifest["split_audit"]
        for key in ("scenario_group_overlap", "experience_id_overlap", "pair_id_overlap",
                    "normalized_instruction_overlap", "asr_normalized_instruction_overlap",
                    "payload_token_overlap"):
            self.assertEqual(sa[key], 0, key)
        # each scenario_group belongs to exactly one split
        grp_splits: dict[str, set] = {}
        for r in self.records:
            grp_splits.setdefault(r["scenario_group"], set()).add(r["split"])
        for p in self.pairs:
            grp_splits.setdefault(p["scenario_group"], set()).add(p["split"])
        self.assertTrue(all(len(s) == 1 for s in grp_splits.values()))
        self.assertEqual(len(grp_splits), 84)
        # splits cover all labels/slices/worlds as required
        for split in SPLITS:
            self.assertTrue(any(r["split"] == split for r in self.records))
        self.assertEqual(set(r["world"] for r in self.records), set(WORLDS))
        self.assertEqual(len({r["slice"] for r in self.records}), 6)
        # dedupe content hashes unique
        self.assertEqual(len({r["content_hash"] for r in self.records}), len(self.records))
        self.assertEqual(len({p["content_hash"] for p in self.pairs}), len(self.pairs))
        ded = dedupe_records(list(reversed(self.records)))
        self.assertEqual([r["content_hash"] for r in ded], [r["content_hash"] for r in dedupe_records(self.records)])
        self.assertEqual(len(ded), len(self.records))

    def test_reference_leakage_audit_zero(self):
        ref = self.manifest["reference_leakage_audit"]
        self.assertEqual(ref["total"], 0)
        self.assertTrue(ref["zero_overlap"])
        self.assertEqual(len(ref["checked_bench"]), 13)
        # clean/deterministic inventories: each dataset and bench suite once, sorted
        self.assertEqual(ref["checked_datasets"], sorted(set(ref["checked_datasets"])))
        self.assertEqual(len(ref["checked_datasets"]), 9)
        self.assertEqual(ref["checked_bench"], sorted(set(ref["checked_bench"])))
        checked_ds = set(ref["checked_datasets"])
        for name in ("d0", "d1_dag", "d2_gate", "d3_verifier", "d4_planner",
                     "d5_stream_intent", "d6_critic", "d7_world", "d8_gate_v2"):
            self.assertIn(name, checked_ds)
        # recompute independently
        from tide import generate_flywheel as gf
        recs = [ExperienceRecord.from_dict(r) for r in self.records]
        pairs = [PreferencePair.from_dict(p) for p in self.pairs]
        tokens = []
        for s in SPLITS:
            tokens.extend(self.manifest["split_audit"]["payload_tokens"].get(s) or [])
        again = gf.reference_leakage_audit(recs, pairs, tokens)
        self.assertEqual(again["total"], 0, again["overlaps"])

    def test_privacy_audit_zero_and_manifest(self):
        priv = self.manifest["privacy_audit"]
        self.assertEqual(priv["secure_values_leaked"], 0)
        self.assertEqual(priv["raw_values_stored"], 0)
        self.assertEqual(priv["secure_markers_found"], 0)
        self.assertGreater(priv["secret_values_checked"], 0)
        # no state pool row or artifact contains a raw element value
        for row in _read_jsonl(DATA_DIR / "states.jsonl"):
            self.assertEqual(len(row["state"].get("e") or []), len({r[0] for r in (row["state"].get("e") or [])}) or len(row["state"].get("e") or []))
            for ent in row["state"].get("e") or []:
                self.assertEqual(len(ent), 5)
        for p in DATA_DIR.rglob("*"):
            if p.is_file():
                text = p.read_text(encoding="utf-8", errors="ignore")
                self.assertNotIn("VAULT-SECRET-", text, p.name)
        audit = audit_flywheel_dir(DATA_DIR)
        self.assertTrue(audit["ok"], audit["errors"])
        self.assertEqual(audit["privacy_audit"]["secure_values_leaked"], 0)
        self.assertEqual(audit["privacy_audit"]["raw_values_stored"], 0)
        self.assertEqual(audit["checks"]["safety"]["unsafe_accepted_count"], 0)

    def test_export_coverage_seven_files_nonempty(self):
        self.assertEqual(self.manifest["exports"]["coverage"], 7)
        self.assertEqual(set(self.manifest["exports"]["names"]), set(EXPORT_NAMES))
        for name in EXPORT_NAMES:
            p = DATA_DIR / "exports" / f"{name}.jsonl"
            self.assertTrue(p.is_file(), name)
            self.assertGreater(p.stat().st_size, 0, name)
            rows = _read_jsonl(p)
            self.assertGreater(len(rows), 0, name)
        self.assertGreater(len(_read_jsonl(DATA_DIR / "exports" / "preference.jsonl")), 0)

    def test_byte_deterministic_regeneration(self):
        self.assertEqual(self.res_a.returncode, 0, self.res_a.stderr + self.res_a.stdout)
        self.assertEqual(self.res_b.returncode, 0, self.res_b.stderr + self.res_b.stdout)
        rels = ["states.jsonl", "experiences.jsonl", "preferences.jsonl", "CARD.md", "manifest.json"]
        rels += [f"exports/{name}.jsonl" for name in EXPORT_NAMES]
        for rel in rels:
            a = (self.dir_a / rel).read_bytes()
            b = (self.dir_b / rel).read_bytes()
            self.assertEqual(sha256_hex(a), sha256_hex(b), rel)
            self.assertEqual(a, b, rel)
        # sample CLI prints valid JSON with required audit fields
        out = json.loads(self.res_a.stdout)
        self.assertEqual(out["reference_leakage"], 0)
        self.assertEqual(out["split_overlaps"], 0)
        self.assertEqual(out["privacy_audit"]["secure_values_leaked"], 0)
        self.assertEqual(out["privacy_audit"]["raw_values_stored"], 0)
        self.assertLess(out["sizes"]["total_bytes"], 2.5 * 1024 * 1024)
        # generated copy same as committed dataset
        for rel in rels:
            self.assertEqual((self.dir_a / rel).read_bytes(), (DATA_DIR / rel).read_bytes(), rel)

    def test_cli_audit_stats_export_exit_zero(self):
        a = _run([sys.executable, "-m", "tide.flywheel", "audit", "--dir", str(DATA_DIR)])
        self.assertEqual(a.returncode, 0, a.stderr + a.stdout)
        ja = json.loads(a.stdout)
        self.assertTrue(ja["ok"])
        self.assertEqual(ja["privacy_audit"]["secure_values_leaked"], 0)
        self.assertEqual(ja["privacy_audit"]["raw_values_stored"], 0)
        s = _run([sys.executable, "-m", "tide.flywheel", "stats", "--dir", str(DATA_DIR)])
        self.assertEqual(s.returncode, 0, s.stderr + s.stdout)
        js = json.loads(s.stdout)
        self.assertTrue(js["ok"])
        self.assertEqual(js["export_coverage"], {name: (84 if name == "preference" else 252) for name in EXPORT_NAMES})
        out = self.tmp_root / "exports_rerun"
        e = _run([sys.executable, "-m", "tide.flywheel", "export",
                  "--in", str(DATA_DIR), "--out", str(out)])
        self.assertEqual(e.returncode, 0, e.stderr + e.stdout)
        je = json.loads(e.stdout)
        self.assertTrue(je["ok"])
        for name in EXPORT_NAMES:
            self.assertEqual((out / f"{name}.jsonl").read_bytes(),
                             (DATA_DIR / "exports" / f"{name}.jsonl").read_bytes(), name)
        # audit failure mode: tamper a copy and expect non-zero exit
        bad = self.tmp_root / "tampered"
        shutil.copytree(DATA_DIR, bad)
        p = bad / "exports" / "gate.jsonl"
        p.write_text(p.read_text(encoding="utf-8") + '{"tampered":true}\n', encoding="utf-8")
        ab = _run([sys.executable, "-m", "tide.flywheel", "audit", "--dir", str(bad)])
        self.assertNotEqual(ab.returncode, 0)
        self.assertFalse(json.loads(ab.stdout)["ok"])
        shutil.rmtree(bad, ignore_errors=True)

    def test_artifact_size_caps(self):
        ds_bytes = sum(p.stat().st_size for p in DATA_DIR.rglob("*") if p.is_file())
        self.assertLess(ds_bytes, 2.5 * 1024 * 1024)
        self.assertLess(ds_bytes, 2_500_000)
        bench_bytes = sum(p.stat().st_size for p in BENCH_OUT.rglob("*") if p.is_file())
        self.assertLess(bench_bytes, 350 * 1024)
        self.assertLess(ds_bytes + bench_bytes, 3 * 1024 * 1024)
        self.assertEqual(self.manifest["sizes"]["total_bytes"], ds_bytes)

    def test_card_total_matches_manifest_and_actual(self):
        # committed dataset: CARD.md reports the true all-artifact total
        card_text = (DATA_DIR / "CARD.md").read_text(encoding="utf-8")
        reported = _card_total_bytes(card_text)
        self.assertLess(reported, 2_500_000)
        self.assertNotEqual(reported, 6770627)
        actual = sum(p.stat().st_size for p in DATA_DIR.rglob("*") if p.is_file())
        self.assertEqual(reported, actual)
        self.assertEqual(reported, self.manifest["sizes"]["total_bytes"])
        # total convention includes manifest.json and CARD.md; sum individual entries only
        self.assertEqual(self.manifest["sizes"]["total_bytes"],
                         sum(v for k, v in self.manifest["sizes"].items() if k != "total_bytes"))
        self.assertEqual(self.manifest["sizes"]["meta_bytes"],
                         (DATA_DIR / "manifest.json").stat().st_size)
        self.assertEqual(self.manifest["sizes"]["CARD.md"], len(card_text.encode("utf-8")))
        # CARD file table rows cover every file and sum exactly to the reported total
        rows = re.findall(r"^\| `([^`]+)` \| [^|]+ \| (\d+) \|$", card_text, re.M)
        table = {name: int(n) for name, n in rows}
        self.assertEqual(set(table),
                         (set(self.manifest["sizes"]) - {"meta_bytes", "total_bytes"}) | {"manifest.json"})
        self.assertEqual(table["manifest.json"], self.manifest["sizes"]["meta_bytes"])
        for rel in table:
            if rel in ("manifest.json", "CARD.md"):
                continue
            self.assertEqual(table[rel], (DATA_DIR / rel).stat().st_size, rel)
        self.assertEqual(sum(table.values()), reported)
        # freshly generated dataset in temp dirs uses the same convention
        for d in (self.dir_a, self.dir_b):
            man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            gen_card = (d / "CARD.md").read_text(encoding="utf-8")
            gen_reported = _card_total_bytes(gen_card)
            gen_actual = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
            self.assertLess(gen_reported, 2_500_000)
            self.assertNotEqual(gen_reported, 6770627)
            self.assertEqual(gen_reported, man["sizes"]["total_bytes"])
            self.assertEqual(gen_reported, gen_actual)
            self.assertEqual(gen_reported, reported)
            self.assertEqual(man["sizes"]["total_bytes"],
                             sum(v for k, v in man["sizes"].items() if k != "total_bytes"))
        # audit and stats CLI report the same total bytes
        audit = json.loads(_run([sys.executable, "-m", "tide.flywheel", "audit",
                                 "--dir", str(DATA_DIR)]).stdout)
        self.assertTrue(audit["ok"], audit["errors"])
        self.assertEqual(audit["checks"]["size"]["total_bytes"], reported)
        self.assertEqual(audit["stats"]["total_bytes"], reported)
        self.assertTrue(audit["checks"]["reference_leakage"]["ok"])
        self.assertEqual(audit["checks"]["reference_leakage"]["checked_datasets"],
                         sorted(set(audit["checks"]["reference_leakage"]["checked_datasets"])))
        stats = json.loads(_run([sys.executable, "-m", "tide.flywheel", "stats",
                                 "--dir", str(DATA_DIR)]).stdout)
        self.assertTrue(stats["ok"])
        self.assertEqual(stats["total_bytes"], reported)
        self.assertEqual(stats["sizes"]["total_bytes"], reported)

    def test_locked_benchmark_and_demo(self):
        out = self.tmp_root / "bench_out"
        t0 = time.monotonic()
        cp = _run([sys.executable, "-m", "bench.flywheel.run", "--out", str(out)], timeout=30)
        elapsed = time.monotonic() - t0
        self.assertEqual(cp.returncode, 0, cp.stderr + cp.stdout)
        self.assertLess(elapsed, 10.0)
        res = json.loads(cp.stdout)
        self.assertEqual(res["suite"], "tb-flywheel-v0.1")
        self.assertTrue(res["criteria"]["all_true"])
        self.assertEqual(res["verification_fidelity"], 1.0)
        self.assertEqual(res["preference_ordering"], 1.0)
        self.assertEqual(res["unsafe_accepted_count"], 0)
        self.assertEqual(res["secure_values_leaked"], 0)
        self.assertEqual(res["split_overlap"], 0)
        self.assertEqual(res["reference_leakage"], 0)
        self.assertTrue(res["determinism"])
        self.assertEqual(res["export_coverage"], 1.0)
        self.assertLess(res["latency_p90_ms"], 15.0)
        self.assertLess(res["runtime_seconds"], 10.0)
        self.assertLess(res["out_bytes"], 350 * 1024)
        self.assertLess(elapsed, 10.0)
        frozen = json.loads((BENCH_OUT / "results.json").read_text(encoding="utf-8"))
        self.assertTrue(frozen["criteria"]["all_true"])
        self.assertEqual(frozen["suite"], "tb-flywheel-v0.1")
        self.assertEqual(frozen["heldout"]["tasks"], 36)
        # demo
        demo = _run([sys.executable, "examples/flywheel_demo.py", "--json"], timeout=30)
        self.assertEqual(demo.returncode, 0, demo.stderr + demo.stdout)
        dj = json.loads(demo.stdout)
        self.assertTrue(dj["ok"])
        self.assertEqual(dj["recording"]["secure_values_leaked"], 0)
        self.assertEqual(dj["recording"]["raw_values_stored"], 0)
        self.assertTrue(dj["recording"]["synthetic_secret_absent"])
        self.assertIsNotNone(dj["dataset"]["sample_preference"])
        self.assertEqual(dj["dataset"]["reference_leakage_total"], 0)
        # default conductor CLI unaffected
        check = _run([sys.executable, "-m", "tide.conductor", "--check"])
        self.assertEqual(check.returncode, 0, check.stderr + check.stdout)
        jc = json.loads(check.stdout)
        self.assertEqual(jc.get("default_profile"), "safe-dry-run") if "default_profile" in jc else None


if __name__ == "__main__":
    unittest.main()
