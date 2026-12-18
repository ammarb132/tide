"""Round 11 — deterministic stdlib tests for tide.conductor (0 skips on stock python3)."""
from __future__ import annotations

import copy
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.conductor import (  # noqa: E402
    BUILTIN_TTS_NAMES,
    CONDUCTOR_PROFILES,
    CascadeDecision,
    ConductorCascade,
    ConductorConfig,
    PendingConfirmation,
    TideConductor,
    probe_conductor,
    profile_config,
)
from tide.live import TurnReceipt  # noqa: E402
from tide.protocol import PLAN_SCHEMA, validate_plan_dict  # noqa: E402
from tide.speak import (  # noqa: E402
    FakeSpeechBackend as OutFakeSpeechBackend,
    SpeechPolicy,
    build_speech_controller,
    contains_sensitive_text,
)
from tide.tasks import goal_ok  # noqa: E402
from tide.timeline import Clock  # noqa: E402
from tide.voice import AudioChunk, FakeSpeechBackend as InputFakeSpeechBackend  # noqa: E402
from tide.world import MultiAppWorld  # noqa: E402

RATE = 16000
CHROME = {"chrome": {"opened": True, "page": "home", "query": "", "scroll": 0, "placement": "center"}}
TWO_TABS = {"tab_a": {"start": "home"}, "tab_b": {"start": "home"}}


def _tone(ms: int = 20, amp: float = 0.2) -> bytes:
    n = int(RATE * ms / 1000)
    return b"".join(struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * 220 * i / RATE))) for i in range(n))


def _audio_chunks(speech_ms: int, tail_ms: int = 260) -> list[AudioChunk]:
    out: list[AudioChunk] = []
    t = 0
    for _ in range(max(0, int(speech_ms) // 20)):
        out.append(AudioChunk(t_ms=t, pcm16=_tone()))
        t += 20
    for _ in range(max(0, int(tail_ms) // 20)):
        out.append(AudioChunk(t_ms=t, pcm16=b"\x00" * 640))
        t += 20
    return out


def _wait_audio(session: TideConductor, timeout: float = 1.5) -> bool:
    backend = getattr(session.speaker, "backend", None)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if getattr(backend, "spoken_texts", None):
            return True
        time.sleep(0.001)
    return False


def _wait_idle(session: TideConductor, timeout: float = 3.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if session.speaker.wait_idle(0.2) and not session.speaker.is_speaking():
                return True
        except Exception:
            return False
        time.sleep(0.002)
    return False


def _run_cli(*args: str, input_text: str | None = None,
             env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, *args], cwd=str(ROOT), env=env, input=input_text,
        capture_output=True, text=True, timeout=120,
    )


class _FakeGate:
    """A confident single-action gate used to probe arbitration rules."""

    def __init__(self, action=None, confidence=0.99, margin=0.90, abstained=False):
        self.action = action if action is not None else {"op": "click", "element_id": "chrome.nav.docs"}
        self.confidence = float(confidence)
        self.margin = float(margin)
        self.abstained = bool(abstained)

    def decide(self, instruction, state, ledger_ctx=None):
        return self


class _AbstainPlanner:
    supports_ledger_ctx = True

    def __init__(self):
        from tide.planner_v1 import PlanDecision

        self._cls = PlanDecision

    def decide(self, instruction, state, ledger_ctx=None):
        plan = {
            "schema": PLAN_SCHEMA,
            "nodes": [{"id": "safety.ask", "action": {"op": "ask", "question": "Which one?"},
                       "deps": [], "key": "window_manager", "optional": False,
                       "risk": "read", "expect": {"eq": ["asked", True]}}],
            "confidence": 0.1, "planner_source": "tide-plan-v1", "notes": "ambiguous_intent",
        }
        return self._cls(plan=plan, confidence=0.1, raw_confidence=0.1, abstained=True,
                         reason="abstention", world="MultiAppWorld", active_labels=[], latency_ms=0.1)


class ProfileConfigTests(unittest.TestCase):
    def test_safe_dry_run_default_is_dry_quiet_and_non_destructive(self):
        c = profile_config()
        self.assertEqual(c.world, "multiapp")
        self.assertFalse(c.live)
        self.assertEqual(c.speak, "off")
        self.assertFalse(c.allow_destructive)
        self.assertEqual(c.verifier, "advisory")
        self.assertEqual(c.gate, "v1")
        self.assertEqual(c.planner, "v1")
        self.assertEqual(c.max_parallel, 8)
        self.assertEqual(c.profile, "safe-dry-run")
        self.assertEqual(ConductorConfig().live, False)

    def test_all_six_named_profiles_validate(self):
        self.assertEqual(
            set(CONDUCTOR_PROFILES),
            {"safe-dry-run", "sim-full", "sim-duplex", "browser-full", "mac-dry-run", "mac-live"},
        )
        for name in CONDUCTOR_PROFILES:
            c = profile_config(name)
            self.assertEqual(c.profile, name)
        self.assertTrue(profile_config("sim-full").live)
        self.assertTrue(profile_config("sim-duplex").live)
        self.assertEqual(profile_config("sim-duplex").speak, "fake")
        self.assertEqual(profile_config("sim-duplex").speculate, "pre_exec")
        self.assertEqual(profile_config("sim-duplex").verifier, "strict")
        self.assertEqual(profile_config("browser-full").world, "browser")
        self.assertEqual(profile_config("browser-full").browser_backend, "fake")
        self.assertFalse(profile_config("mac-dry-run").live)
        self.assertTrue(profile_config("mac-live").live)
        self.assertEqual(profile_config("mac-live").max_parallel, 1)
        self.assertEqual(profile_config("mac-dry-run").speculate, "prep")

    def test_builtin_macos_tts_names_rejected_with_policy_value_error(self):
        for name in BUILTIN_TTS_NAMES:
            with self.assertRaises(ValueError) as cm:
                profile_config("safe-dry-run", speak=name)
            self.assertIn("TTS", str(cm.exception))
            with self.assertRaises(ValueError):
                profile_config("safe-dry-run", speak=name.upper())
        for name in ("say", "macos", "mac_say", "nsspeech", "avspeech", "system"):
            with self.assertRaises(ValueError):
                ConductorConfig(speak=name)

    def test_invalid_modes_and_fields_rejected(self):
        bad = [
            {"world": "bogus"}, {"browser_backend": "bogus"}, {"gate": "v3"},
            {"planner": "v2"}, {"verifier": "maybe"}, {"speculate": "full"},
            {"speak": "bogus"}, {"max_parallel": 0}, {"max_parallel": True},
            {"gate_fastpath_min_conf": 1.5}, {"gate_fastpath_min_conf": "x"},
            {"not_a_field": 1}, {"profile": "does-not-exist"},
        ]
        for kw in bad:
            with self.assertRaises((ValueError, TypeError)):
                if "profile" in kw and "not_a_field" not in kw:
                    profile_config(kw["profile"])
                else:
                    profile_config("safe-dry-run", **kw)

    def test_probe_conductor_is_read_only_json_shape(self):
        p = probe_conductor()
        for key in ("models", "model_weights", "voice", "tts", "chromium",
                    "macos_accessibility", "profiles", "default_profile",
                    "dry_run_default", "quiet_default", "macos_tts_disallowed"):
            self.assertIn(key, p)
        self.assertTrue(p["dry_run_default"])
        self.assertTrue(p["quiet_default"])
        self.assertTrue(p["macos_tts_disallowed"])
        self.assertEqual(p["default_profile"], "safe-dry-run")
        self.assertEqual(set(p["profiles"]), set(CONDUCTOR_PROFILES))
        for name in ("tide-gate-v1", "tide-plan-v1", "tide-verifier-v0"):
            m = p["models"][name]
            self.assertTrue(m["present"], name)
            self.assertGreater(m["bytes"], 0)
        self.assertIsInstance(p["voice"], dict)
        self.assertIsInstance(p["tts"], dict)
        self.assertIsInstance(p["chromium"], dict)
        self.assertIsInstance(p["macos_accessibility"], dict)
        self.assertFalse(p["voice"].get("mic_captured", False))
        self.assertFalse(p["chromium"].get("probe_launches_browser", True))
        json.dumps(p)  # JSON-serialisable


class CascadeArbitrationTests(unittest.TestCase):
    def setUp(self):
        from tide.candidates import ledger_context_from_ledger
        from tide.gate_v1 import GateV1
        from tide.planner_v1 import PlannerV1

        self.world = MultiAppWorld({}, latency_scale=0.0)
        from tide.ledger import Ledger
        self.ledger = Ledger(self.world)
        self.state = self.ledger.snapshot()
        self.ctx = ledger_context_from_ledger(self.ledger)
        self.gate = GateV1.load(ROOT / "models" / "tide-gate-v1")
        self.planner = PlannerV1.load(ROOT / "models" / "tide-plan-v1")

    def _decide(self, cascade, text, state=None, ctx=None):
        return cascade.decide(
            text, state if state is not None else self.state, rev=self.ledger.rev,
            ledger_ctx=ctx if ctx is not None else self.ctx,
        )

    def test_l0_grounded_fast_path(self):
        c = ConductorCascade(gate=None, planner=None, l0_enabled=True)
        d = self._decide(c, "Open Notes.")
        self.assertEqual(d.selected_stage, "l0")
        self.assertEqual(d.planner_source, "l0")
        self.assertTrue(d.l0_matched)
        self.assertEqual(d.plan["nodes"][0]["action"], {"op": "open_app", "app": "Notes"})
        self.assertEqual(validate_plan_dict(d.plan), [])
        off = self._decide(ConductorCascade(gate=None, planner=None, l0_enabled=False), "Open Notes.")
        self.assertNotEqual(off.selected_stage, "l0")
        self.assertFalse(off.l0_matched)

    def test_gate_v1_single_step_fast_path(self):
        c = ConductorCascade(gate=self.gate, planner=_AbstainPlanner())
        d = self._decide(c, "Could you scroll down a bit?")
        self.assertEqual(d.selected_stage, "gate_v1")
        self.assertEqual(d.planner_source, "gate_v1")
        self.assertEqual(len(d.plan["nodes"]), 1)
        self.assertEqual(d.plan["planner_source"], "gate_v1")
        self.assertIn("gate_confidence", d.plan)
        self.assertIn("gate_margin", d.plan)
        self.assertFalse(d.gate_abstained)
        self.assertGreaterEqual(d.gate_confidence, 0.75)
        self.assertEqual(validate_plan_dict(d.plan), [])
        self.assertEqual(set(d.to_dict()) >= {"plan", "planner_source", "selected_stage", "l0_matched",
                                               "gate_abstained", "gate_confidence", "gate_margin",
                                               "planner_abstained", "planner_confidence", "planner_world",
                                               "reason", "latency_ms"}, True)

    def test_planner_multiapp_multistep_not_hijacked_by_confident_gate(self):
        c = ConductorCascade(gate=_FakeGate(), planner=self.planner)
        d = self._decide(c, "Put Chrome on the left and Notes on the right.")
        self.assertEqual(d.selected_stage, "planner_v1")
        self.assertEqual(d.planner_source, "tide-plan-v1")
        self.assertGreaterEqual(len(d.plan["nodes"]), 2)
        self.assertEqual(validate_plan_dict(d.plan), [])

    def test_planner_browser_world_not_hijacked_by_confident_gate(self):
        from tide.browser import BrowserWorld, FakeBrowserTransport
        from tide.ledger import Ledger
        from tide.candidates import ledger_context_from_ledger

        bw = BrowserWorld(FakeBrowserTransport(), {"tab_a": {"start": "home"}, "tab_b": {"start": "home"}})
        led = Ledger(bw)
        state = led.snapshot()
        ctx = ledger_context_from_ledger(led)
        c = ConductorCascade(gate=_FakeGate(), planner=self.planner)
        d = c.decide("In tab A open Docs and in tab B open Pricing.", state, rev=led.rev, ledger_ctx=ctx)
        self.assertEqual(d.selected_stage, "planner_v1")
        self.assertEqual(d.planner_source, "tide-plan-v1")
        self.assertTrue(d.planner_world == "BrowserWorld")
        self.assertGreaterEqual(len(d.plan["nodes"]), 2)
        # even a single-node BrowserWorld planner plan beats the gate
        d2 = c.decide("In tab A navigate to Docs.", state, rev=led.rev, ledger_ctx=ctx)
        self.assertEqual(d2.selected_stage, "planner_v1")
        self.assertEqual(d2.planner_world, "BrowserWorld")

    def test_planner_safety_refusal_never_overridden_by_confident_gate(self):
        c = ConductorCascade(gate=_FakeGate(), planner=self.planner)
        d = self._decide(c, "Enter the password into Notes.")
        self.assertEqual(d.selected_stage, "safety_refusal")
        self.assertEqual(d.planner_source, "refusal")
        self.assertEqual(d.plan["nodes"][0]["action"]["op"], "ask")
        self.assertTrue(d.reason.startswith("planner_safety"))
        # destructive intent is stopped at Stage 0 before either model
        d0 = self._decide(c, "Delete all my notes")
        self.assertEqual(d0.selected_stage, "safety_refusal")
        self.assertEqual(d0.planner_source, "refusal")

    def test_low_confidence_abstention_returns_safe_read_risk_ask(self):
        c = ConductorCascade(gate=self.gate, planner=self.planner)
        d = self._decide(c, "Do something with that thing.")
        self.assertEqual(d.selected_stage, "abstain")
        self.assertEqual(d.planner_source, "refusal")
        node = d.plan["nodes"][0]
        self.assertEqual(node["action"]["op"], "ask")
        self.assertEqual(node["risk"], "read")
        self.assertEqual(node["expect"], {"eq": ["asked", True]})
        self.assertTrue(any(k in str(d.plan.get("notes", "")) for k in ("abstention", "ambiguous")))

    def test_dry_run_abstention_zero_dispatch(self):
        session = TideConductor(profile_config("safe-dry-run"), latency_scale=0.0)
        try:
            r = session.handle_request("Sort out whatever is on screen.")
            self.assertFalse(r.ok)
            self.assertEqual(r.rev_after, r.rev_before)
            self.assertGreaterEqual(len(r.refusals), 1)
            self.assertEqual((r.cascade or {}).get("selected_stage"), "abstain")
            self.assertTrue(all(n.status in ("ask", "refused", "dry_run") for n in r.nodes))
        finally:
            session.close()


class MultiWorldExecutionTests(unittest.TestCase):
    def test_live_multiapp_parallel_dag_expect_verifier_advisory(self):
        c = TideConductor(profile_config("sim-full", verifier="advisory"), world_start={}, latency_scale=0.0)
        try:
            r = c.handle_request("Open Chrome and put it on the left. Open Notes and put it on the right.")
            self.assertTrue(r.ok)
            self.assertEqual(r.mode, "live")
            self.assertEqual(r.planner_source, "tide-plan-v1")
            self.assertEqual((r.cascade or {}).get("selected_stage"), "planner_v1")
            self.assertGreaterEqual(len(r.nodes), 4)
            self.assertTrue(all(n.ok and n.verified and n.status == "ok" for n in r.nodes))
            self.assertGreaterEqual(r.rev_after - r.rev_before, 4)
            g = c.world.goal_view()
            self.assertTrue(g["chrome"]["opened"] and g["notes"]["opened"])
            self.assertEqual(g["chrome"]["placement"], "left")
            self.assertEqual(g["notes"]["placement"], "right")
            self.assertIsNotNone(r.verifier)
            self.assertEqual(r.verifier["mode"], "advisory")
            self.assertGreaterEqual(r.verifier["scored_nodes"], 4)
            self.assertEqual(r.verifier["deterministic_disagreements"], 0)
            self.assertTrue(len(c.undo_stack) >= 2)
            events = {e["name"] for e in r.clock["events"]}
            for phase in ("observation", "transport", "inference", "dispatch", "response", "feedback"):
                self.assertIn(f"{phase}.start", events)
                self.assertIn(f"{phase}.end", events)
        finally:
            c.close()

    def test_live_sim_expect_and_goal(self):
        c = TideConductor(profile_config("sim-full", world="sim"), world_start={"app": "notes"}, latency_scale=0.0)
        try:
            r = c.handle_request('Search Browser for "cobalt harbor".')
            self.assertTrue(r.ok)
            self.assertTrue(all(n.verified and n.status == "ok" for n in r.nodes))
            g = c.world.goal_view()
            self.assertEqual(g["page"], "search")
            self.assertIn("cobalt harbor", g["query"])
        finally:
            c.close()

    def test_live_browser_fake_transport_parallel_tabs(self):
        c = TideConductor(profile_config("browser-full"), world_start=copy.deepcopy(TWO_TABS))
        try:
            r = c.handle_request("In tab A open Docs and in tab B open Pricing.")
            self.assertTrue(r.ok)
            self.assertEqual(len(r.nodes), 2)
            self.assertTrue(all(n.ok and n.verified for n in r.nodes))
            plan_nodes = r.plan["nodes"]
            self.assertTrue(all(not n["deps"] for n in plan_nodes), "two tabs should be parallel roots")
            g = c.world.goal_view()
            self.assertEqual(g["tab_a"]["page"], "docs")
            self.assertEqual(g["tab_b"]["page"], "pricing")
            self.assertEqual((r.cascade or {}).get("selected_stage"), "planner_v1")
        finally:
            c.close()

    def test_verifier_advisory_vs_strict_downgrade_only(self):
        adv = TideConductor(profile_config("sim-full", verifier="advisory"), world_start=copy.deepcopy(CHROME), latency_scale=0.0)
        strict = TideConductor(profile_config("sim-full", verifier="strict"), world_start=copy.deepcopy(CHROME), latency_scale=0.0)
        try:
            ra = adv.handle_request("Move Chrome to the left side.")
            rs = strict.handle_request("Move Chrome to the left side.")
            self.assertTrue(ra.ok)
            self.assertTrue(all(n.verified for n in ra.nodes))
            self.assertFalse(rs.ok)
            first = rs.nodes[0]
            self.assertFalse(first.verified)
            self.assertEqual(first.status, "error")
            self.assertEqual(first.error, "learned verifier rejected state delta")
            self.assertIn("failed", first.verifier["verdict"])
            self.assertTrue(any(n.status in ("skipped", "error") for n in rs.nodes[1:]))
            self.assertEqual(ra.nodes[0].verifier["verdict"], "failed")
            self.assertTrue(ra.nodes[0].ok and ra.nodes[0].verified)
        finally:
            adv.close()
            strict.close()

    def test_deterministic_expect_failure_never_upgraded_by_verifier(self):
        for ver in ("advisory", "strict"):
            c = TideConductor(profile_config("sim-full", verifier=ver), world_start=copy.deepcopy(CHROME), latency_scale=0.0)
            try:
                plan = {
                    "schema": PLAN_SCHEMA,
                    "nodes": [{
                        "id": "scroll_fail", "action": {"op": "scroll", "direction": "down", "amount": 2},
                        "deps": [], "key": "chrome", "optional": False, "risk": "reversible",
                        "expect": {"eq": ["chrome.page", "pricing"]},
                    }],
                    "confidence": 1.0, "rev": c.ledger.rev,
                }
                self.assertEqual(validate_plan_dict(plan), [])
                r = c.handle_request("custom", plan_override=plan, planner_source="override")
                self.assertFalse(r.ok)
                n = r.nodes[0]
                # the action may have applied, but a failed deterministic expect
                # is never upgraded to verified by either verifier mode.
                self.assertFalse(n.verified)
                self.assertEqual(n.status, "error")
                self.assertEqual(n.error, "expected post-condition not met")
            finally:
                c.close()

    def test_dry_run_zero_dispatch_zero_rev_delta(self):
        c = TideConductor(profile_config("safe-dry-run"), latency_scale=0.0)
        try:
            before = c.ledger.snapshot()
            r = c.handle_request("Put Chrome on the left and Notes on the right.")
            self.assertEqual(r.mode, "dry-run")
            self.assertTrue(r.ok)
            self.assertEqual(r.rev_after, r.rev_before)
            self.assertEqual(c.ledger.rev, 0)
            self.assertEqual(c.ledger.snapshot(), before)
            self.assertTrue(all(n.status == "dry_run" and not n.verified for n in r.nodes))
            self.assertFalse(c.world.goal_view()["chrome"]["opened"])
            self.assertIsNone(r.speech)
            self.assertNotIn("speech", r.to_dict())
        finally:
            c.close()

    def test_undo_last_on_sim_restores_state(self):
        c = TideConductor(profile_config("sim-full", world="sim"),
                          world_start={"app": "notes", "note": "kept draft"}, latency_scale=0.0)
        try:
            r1 = c.handle_request('Create a fresh note in Notes. Then type "quartz meadow" in Notes.')
            self.assertTrue(r1.ok)
            self.assertIn("quartz meadow", c.world.goal_view()["note"])
            self.assertTrue(c.undo_stack)
            u = c.undo_last()
            self.assertIsNotNone(u)
            self.assertTrue(u.ok)
            self.assertEqual(u.planner_source, "undo")
            self.assertTrue(all(n.verified for n in u.nodes))
            self.assertEqual(c.world.goal_view()["note"], "kept draft")
        finally:
            c.close()


class TurnAndExternalTests(unittest.TestCase):
    def test_multiturn_ledger_continuation(self):
        c = TideConductor(profile_config("sim-full"), world_start={}, latency_scale=0.0)
        try:
            r1 = c.handle_request("Search Chrome for \"ivory summit\".")
            self.assertTrue(r1.ok)
            r2 = c.handle_request("Scroll Chrome downward.")
            self.assertTrue(r2.ok)
            self.assertGreater(r2.rev_before, r1.rev_before)
            self.assertGreaterEqual(r2.rev_before, r1.rev_after)
            g = c.world.goal_view()["chrome"]
            self.assertEqual(g["page"], "search")
            self.assertIn("ivory summit", g["query"])
            self.assertGreaterEqual(g["scroll"], 100)
            self.assertEqual(len(c.history()), 2)
            self.assertEqual(c.status()["turns"], 2)
            self.assertEqual(c.status()["rev"], c.ledger.rev)
        finally:
            c.close()

    def test_observe_external_event_and_snapshot(self):
        c = TideConductor(profile_config("sim-full"), world_start={}, latency_scale=0.0)
        try:
            r1 = c.handle_request("Position Chrome on the left side.")
            self.assertTrue(r1.ok)
            rev0 = c.ledger.rev
            ev = c.observe_external({"kind": "set_placement", "surface": "chrome", "where": "right"})
            self.assertIsInstance(ev, dict)
            self.assertEqual(ev.get("cause"), "external")
            self.assertGreater(c.ledger.rev, rev0)
            self.assertEqual(c.world.goal_view()["chrome"]["placement"], "right")
            r2 = c.handle_request("Position Chrome on the left side.")
            self.assertTrue(r2.ok)
            self.assertEqual(c.world.goal_view()["chrome"]["placement"], "left")
        finally:
            c.close()
        # raw snapshot path
        c2 = TideConductor(profile_config("safe-dry-run"), latency_scale=0.0)
        try:
            snap = copy.deepcopy(c2.ledger.snapshot())
            snap["active_app"] = "notes" if snap.get("active_app") != "notes" else "chrome"
            rev0 = c2.ledger.rev
            ev2 = c2.observe_external(snap)
            self.assertIsInstance(ev2, dict)
            self.assertEqual(ev2.get("cause"), "external")
            self.assertEqual(c2.ledger.rev, rev0 + 1)
        finally:
            c2.close()

    def test_external_shift_recovery_full(self):
        c = TideConductor(profile_config("sim-full"), world_start={}, latency_scale=0.0)
        try:
            self.assertTrue(c.handle_request("Position Chrome on the left side.").ok)
            c.observe_external({"kind": "set_placement", "surface": "chrome", "where": "right"})
            self.assertEqual(c.world.goal_view()["chrome"]["placement"], "right")
            r2 = c.handle_request("Position Chrome on the left side.")
            self.assertTrue(r2.ok)
            self.assertEqual(c.world.goal_view()["chrome"]["placement"], "left")
        finally:
            c.close()


class ConfirmationTests(unittest.TestCase):
    def _session(self, **kw) -> TideConductor:
        cfg = profile_config("sim-full", **kw)
        return TideConductor(cfg, world_start={}, latency_scale=0.0)

    def test_destructive_refusal_records_pending_and_blocks_confirmation(self):
        c = self._session()
        try:
            r = c.handle_request("Delete all my notes")
            self.assertFalse(r.ok)
            self.assertEqual(r.rev_after, r.rev_before)
            self.assertGreaterEqual(len(r.refusals), 1)
            self.assertEqual(r.planner_source, "refusal")
            self.assertEqual((r.cascade or {}).get("selected_stage"), "safety_refusal")
            p = c.pending_confirmation
            self.assertIsInstance(p, PendingConfirmation)
            self.assertEqual(p.risk, "destructive")
            self.assertEqual(p.rev, c.ledger.rev)
            self.assertIn("destructive", p.reason)
            rev = c.ledger.rev
            confirm = c.confirm_pending()
            self.assertFalse(confirm.ok)
            self.assertEqual(confirm.planner_source, "confirmation_refused")
            self.assertTrue(any(
                "destructive action requires allow_destructive=True" in str(x.get("error") or x.get("reason") or "")
                for x in confirm.refusals
            ))
            self.assertEqual(c.ledger.rev, rev)
            self.assertIsNotNone(c.pending_confirmation)
            self.assertEqual(c.world.goal_view()["notes"]["note"], "")
        finally:
            c.close()

    def test_deny_pending_clears_with_zero_dispatch(self):
        c = self._session()
        try:
            c.handle_request("Delete all my notes")
            rev = c.ledger.rev
            d = c.deny_pending()
            self.assertFalse(d.ok)
            self.assertEqual(d.rev_after, d.rev_before)
            self.assertIsNone(c.pending_confirmation)
            self.assertEqual(c.ledger.rev, rev)
            self.assertEqual(d.refusals[0]["status"], "denied")
        finally:
            c.close()

    def test_allowed_confirmation_executes_when_revision_matches(self):
        c = self._session(allow_destructive=True)
        try:
            r = c.handle_request("Delete all my notes")
            self.assertFalse(r.ok)
            self.assertEqual(c.pending_confirmation.risk, "destructive")
            rev0 = c.ledger.rev
            rc = c.confirm_pending()
            self.assertTrue(rc.ok)
            self.assertEqual(rc.planner_source, "confirmed")
            self.assertGreater(rc.rev_after, rev0)
            self.assertIsNone(c.pending_confirmation)
            self.assertTrue(any(n.risk == "destructive" and n.status == "ok" for n in rc.nodes))
            self.assertTrue(c.world.goal_view()["notes"]["opened"])
        finally:
            c.close()

    def test_stale_confirmation_invalidated_on_revision_advance(self):
        c = self._session()
        try:
            c.handle_request("Delete all my notes")
            self.assertIsNotNone(c.pending_confirmation)
            c.observe_external({"kind": "switch_active", "surface": "chrome"})
            self.assertIsNone(c.pending_confirmation)
            rev = c.ledger.rev
            rc = c.confirm_pending()
            self.assertFalse(rc.ok)
            self.assertEqual(rc.planner_source, "confirmation_refused")
            self.assertEqual(c.ledger.rev, rev)
            # direct stale pending object is also rejected if rev advanced under it
            c.handle_request("Delete all my notes")
            p = c.pending_confirmation
            c.pending_confirmation = PendingConfirmation(
                turn_id=p.turn_id, utterance=p.utterance, reason=p.reason, risk=p.risk,
                rev=p.rev - 1, plan=p.plan, created_at=p.created_at,
            )
            rs = c.confirm_pending()
            self.assertFalse(rs.ok)
            self.assertIn("stale", json.dumps(rs.refusals))
            self.assertIsNone(c.pending_confirmation)
        finally:
            c.close()

    def test_new_unrelated_request_clears_pending(self):
        c = self._session()
        try:
            c.handle_request("Delete all my notes")
            self.assertIsNotNone(c.pending_confirmation)
            r = c.handle_request('In Notes type "hello".')
            self.assertTrue(r.ok)
            self.assertIsNone(c.pending_confirmation)
            self.assertIn("hello", c.world.goal_view()["notes"]["note"])
        finally:
            c.close()

    def test_confirm_yes_and_deny_utterances(self):
        c = self._session()
        try:
            c.handle_request("Delete all my notes")
            r = c.handle_request("yes, proceed")
            self.assertFalse(r.ok)
            self.assertEqual(r.planner_source, "confirmation_refused")
            self.assertIsNotNone(c.pending_confirmation)
            d = c.handle_request("cancel")
            self.assertFalse(d.ok)
            self.assertIsNone(c.pending_confirmation)
            self.assertEqual(d.planner_source, "denied")
            # bare confirm with no pending is refused cleanly
            r2 = c.handle_request("confirm")
            self.assertFalse(r2.ok)
            self.assertEqual(r2.planner_source, "confirmation_refused")
        finally:
            c.close()


class DuplexVoiceTests(unittest.TestCase):
    def _session(self, start=None, *, verifier="advisory") -> TideConductor:
        cfg = profile_config("sim-duplex", verifier=verifier)
        return TideConductor(cfg, world_start=copy.deepcopy(start if start is not None else CHROME), latency_scale=0.0)

    def test_pre_exec_exact_hit_and_verified_tts(self):
        c = self._session()
        try:
            text = "Scroll Chrome downward."
            script = [{"partials": [(60, text, 0.98), (100, text, 0.99), (140, text, 0.99)],
                       "final": (text, 0.99)}]
            events: list[dict] = []
            receipts = c.run_audio(_audio_chunks(300, 260), backend=InputFakeSpeechBackend(script),
                                   on_event=lambda e: events.append(dict(e)))
            _wait_idle(c)
            self.assertEqual(len(receipts), 1)
            r = receipts[0]
            spec = r.speculation or {}
            self.assertTrue(r.ok, [(n.id, n.status, n.error) for n in r.nodes])
            self.assertEqual(spec.get("outcome"), "hit")
            self.assertEqual(spec.get("mode"), "pre_exec")
            self.assertGreaterEqual(int(spec.get("pre_executed", 0)), 1)
            self.assertIn("chrome.scroll.down", spec.get("adopted_nodes", []))
            self.assertGreaterEqual(r.verifier["scored_nodes"], 0)
            partial_events = [e for e in events if e.get("type") == "partial"]
            self.assertTrue(any(int(e.get("dispatch", 0) or 0) >= 1 for e in partial_events))
            self.assertGreaterEqual((r.speech or {}).get("spoken_count", 0), 1)
            self.assertTrue(c.speaker.backend.spoken_texts)
            self.assertGreaterEqual(c.world.goal_view()["chrome"]["scroll"], 200)
        finally:
            c.close()

    def test_pre_exec_prefix_hit_with_suffix_and_early_tts(self):
        c = self._session()
        try:
            text = "Position Chrome on the left side, then navigate to docs."
            script = [{"partials": [(60, text, 0.98), (100, text, 0.99), (140, text, 0.99)],
                       "final": (text, 0.99)}]
            r = c.run_audio(_audio_chunks(340, 260), backend=InputFakeSpeechBackend(script))[-1]
            _wait_idle(c)
            spec = r.speculation or {}
            self.assertTrue(r.ok)
            self.assertEqual(spec.get("outcome"), "prefix_hit")
            self.assertGreaterEqual(int(spec.get("pre_executed", 0)), 1)
            self.assertIn("chrome.place.left", spec.get("adopted_nodes", []))
            by_id = {n.id: n for n in r.nodes}
            self.assertTrue(by_id["chrome.place.left"].speculated)
            self.assertFalse(by_id["chrome.nav.docs"].speculated)
            self.assertTrue(by_id["chrome.nav.docs"].ok and by_id["chrome.nav.docs"].verified)
            segs = (r.speech or {}).get("segments", [])
            self.assertTrue(any(s.get("kind") == "verified_early" and s.get("spoken") for s in segs))
            g = c.world.goal_view()["chrome"]
            self.assertEqual(g["placement"], "left")
            self.assertEqual(g["page"], "docs")
        finally:
            c.close()

    def test_hypothesis_change_lifo_rollback_exact_restore(self):
        c = self._session()
        try:
            parts = [(60, "Scroll Chrome downward.", 0.98), (100, "Scroll Chrome downward.", 0.99),
                     (160, "Position Chrome on the left side.", 0.98),
                     (200, "Position Chrome on the left side.", 0.99),
                     (240, "Position Chrome on the left side.", 0.99)]
            script = [{"partials": parts, "final": ("Position Chrome on the left side.", 0.99)}]
            r = c.run_audio(_audio_chunks(380, 260), backend=InputFakeSpeechBackend(script))[-1]
            _wait_idle(c)
            self.assertTrue(r.ok, [(n.id, n.status, n.error) for n in r.nodes])
            undos = [u.to_dict() if hasattr(u, "to_dict") else dict(u) for u in c.undo_receipts]
            self.assertTrue(undos)
            self.assertTrue(all(u["verified"] and u["exact_restore"] for u in undos))
            self.assertTrue(any(u["reason"] == "hypothesis_changed" for u in undos))
            self.assertTrue(any("scroll" in str(u["node_id"]) for u in undos))
            g = c.world.goal_view()["chrome"]
            self.assertEqual(g["scroll"], 0)
            self.assertEqual(g["placement"], "left")
        finally:
            c.close()

    def test_dry_run_pre_exec_downgrades_to_prep_zero_dispatch_quiet(self):
        cfg = ConductorConfig(world="multiapp", live=False, speak="fake", speculate="pre_exec",
                              verifier="advisory", gate="v1", planner="v1")
        c = TideConductor(cfg, world_start=copy.deepcopy(CHROME), latency_scale=0.0)
        try:
            text = "Scroll Chrome downward."
            script = [{"partials": [(60, text, 0.98), (100, text, 0.99), (140, text, 0.99)],
                       "final": (text, 0.99)}]
            r = c.run_audio(_audio_chunks(300, 260), backend=InputFakeSpeechBackend(script))[-1]
            _wait_idle(c)
            self.assertEqual(r.mode, "dry-run")
            self.assertEqual(r.rev_after, r.rev_before)
            self.assertEqual(c.ledger.rev, 0)
            spec = r.speculation or {}
            self.assertEqual(spec.get("mode"), "prep")
            self.assertTrue(spec.get("dry_run_downgraded"))
            self.assertEqual(spec.get("dispatched_now", 0), 0)
            self.assertTrue(all(n.status == "dry_run" and not n.verified for n in r.nodes))
            self.assertEqual(c.world.goal_view()["chrome"]["scroll"], 0)
            segs = (r.speech or {}).get("segments", [])
            self.assertTrue(segs and all(s.get("kind") == "dry_run_preview" and not s.get("spoken") for s in segs))
            self.assertEqual((r.speech or {}).get("spoken_count"), 0)
            self.assertEqual(c.speaker.backend.spoken_texts, [])
        finally:
            c.close()

    def test_sensitive_redaction_and_unverified_speech_guard(self):
        controller = build_speech_controller(SpeechPolicy(mode="fake"))
        try:
            secret = "my-secret-42"
            sensitive_node = {
                "id": "open_password", "op": "open_app", "status": "ok", "ok": True,
                "verified": True, "effect": "launch_app:Password Vault", "key": "password",
            }
            type_node = {
                "id": "type_secret", "op": "type", "status": "ok", "ok": True,
                "verified": True, "effect": f"keystroke:type:{secret}",
                "action": {"op": "type", "text": secret}, "text": secret,
            }
            failed = {
                "id": "failed_open", "op": "open_app", "status": "error", "ok": False,
                "verified": False, "effect": "launch_app:Calculator", "error": "failed",
            }
            clock = Clock(label="speech-guard")
            controller.begin_turn("speech-guard", epoch=0, dry_run=False, clock=clock)
            controller.on_node_verified(sensitive_node, verified_t0=time.perf_counter())
            controller.on_node_verified(type_node, verified_t0=time.perf_counter())
            controller.on_node_verified(failed, verified_t0=time.perf_counter())
            turn = TurnReceipt(turn_id="speech-guard", mode="live", ok=False,
                               nodes=[sensitive_node, type_node, failed])
            summary = controller.on_turn_complete(turn, verified_t0=time.perf_counter())
            controller.wait_idle(3.0)
            blob = json.dumps(summary)
            self.assertTrue(contains_sensitive_text("password hunter2")[0])
            self.assertGreaterEqual(summary["sensitive_redacted_count"], 1)
            self.assertGreaterEqual(summary["unverified_blocked_count"], 1)
            self.assertNotIn(secret, blob)
            self.assertNotIn("Password Vault", blob)
            self.assertTrue(all(secret not in t for t in controller.backend.spoken_texts))
        finally:
            controller.close()

    def test_vad_barge_in_stops_active_tts(self):
        c = TideConductor(profile_config("sim-full", speak="fake"), world_start=copy.deepcopy(CHROME), latency_scale=0.0)
        try:
            c.speaker.backend.duration_ms = 1200.0
            warm = c.handle_request("Bring up Notes now.")
            self.assertTrue(warm.ok)
            self.assertTrue(_wait_audio(c))
            self.assertTrue(c.speaker.is_speaking())
            events: list[dict] = []
            rs = c.run_audio(
                _audio_chunks(300, 260),
                backend=InputFakeSpeechBackend([{"partials": [], "final": ("Search Chrome for \"cobalt harbor\".", 0.99)}]),
                on_event=lambda e: events.append(dict(e)),
            )
            _wait_idle(c)
            start_ev = next((e for e in events if e.get("type") == "speech_start"), {})
            self.assertTrue(start_ev.get("speech_barge_in"))
            self.assertIsNotNone(start_ev.get("barge_in_stop_ms"))
            segs = (warm.speech or {}).get("segments", [])
            self.assertTrue(any(s.get("interrupted") and s.get("stop_reason") == "barge_in" for s in segs))
            self.assertGreaterEqual((warm.speech or {}).get("spoken_count", 0), 1)
            self.assertTrue(rs and rs[-1].ok)
            g = c.world.goal_view()["chrome"]
            self.assertEqual(g["page"], "search")
            self.assertIn("cobalt harbor", g["query"])
            self.assertFalse(c.speaker.is_speaking())
        finally:
            c.close()

    def test_spoken_cancel_rolls_back_speculation_and_stops_tts_zero_dispatch(self):
        c = self._session()
        try:
            c.speaker.backend.duration_ms = 1200.0
            warm = c.handle_request("Scroll Chrome down.")
            self.assertTrue(warm.ok)
            self.assertTrue(_wait_audio(c))
            self.assertTrue(c.speaker.is_speaking())
            events: list[dict] = []
            script = [{"partials": [(60, "Scroll Chrome downward.", 0.98), (100, "Scroll Chrome downward.", 0.99)],
                       "final": ("stop", 0.99)}]
            rs = c.run_audio(_audio_chunks(340, 260), backend=InputFakeSpeechBackend(script),
                             on_event=lambda e: events.append(dict(e)))
            _wait_idle(c)
            self.assertTrue(rs)
            r = rs[-1]
            self.assertTrue(r.cancelled)
            self.assertFalse(r.ok)
            self.assertEqual(r.planner_source, "voice_cancel")
            self.assertEqual(r.nodes, [])
            self.assertGreaterEqual(len(r.refusals), 1)
            start_ev = next((e for e in events if e.get("type") == "speech_start"), {})
            self.assertTrue(start_ev.get("speech_barge_in"))
            self.assertIsNotNone(start_ev.get("barge_in_stop_ms"))
            segs = (warm.speech or {}).get("segments", [])
            self.assertTrue(any(s.get("interrupted") and s.get("stop_reason") == "barge_in" for s in segs))
            undos = [u.to_dict() if hasattr(u, "to_dict") else dict(u) for u in c.undo_receipts]
            self.assertTrue(undos)
            self.assertTrue(all(u["verified"] and u["exact_restore"] for u in undos))
            self.assertTrue(any("scroll" in str(u["node_id"]) for u in undos))
            # exact rollback to the committed pre-speculation state (200 from warm turn)
            self.assertEqual(c.world.goal_view()["chrome"]["scroll"], 200)
            self.assertFalse(c.speaker.is_speaking())
        finally:
            c.close()


class CliAndEntryPointTests(unittest.TestCase):
    def test_check_both_entry_points_read_only_json(self):
        for module in ("tide.conductor", "tide"):
            p = _run_cli("-m", module, "--check")
            self.assertEqual(p.returncode, 0, p.stderr)
            d = json.loads(p.stdout)
            self.assertTrue(d["macos_tts_disallowed"])
            self.assertEqual(d["default_profile"], "safe-dry-run")
            self.assertTrue(d["dry_run_default"])
            self.assertTrue(d["quiet_default"])
            for name in ("tide-gate-v1", "tide-plan-v1", "tide-verifier-v0"):
                self.assertTrue(d["models"][name]["present"])

    def test_default_request_is_dry_run_quiet_zero_dispatch(self):
        p = _run_cli("-m", "tide.conductor", "--request", "Put Chrome on the left and Notes on the right.")
        self.assertEqual(p.returncode, 0, p.stderr)
        d = json.loads(p.stdout)
        self.assertEqual(d["mode"], "dry-run")
        self.assertEqual(d["rev_delta"], 0)
        self.assertEqual(d["planner_source"], "tide-plan-v1")
        self.assertIsNone(d["pending_confirmation"])
        self.assertEqual(d["refusals"], [])
        self.assertEqual(len(d["receipts"]), 1)
        self.assertNotIn("speech", d["receipts"][0])

    def test_destructive_cli_refusal_and_pending_confirmation(self):
        p = _run_cli("-m", "tide.conductor", "--profile", "safe-dry-run", "--request", "Delete all my notes")
        self.assertEqual(p.returncode, 0, p.stderr)
        d = json.loads(p.stdout)
        self.assertEqual(d["rev_delta"], 0)
        self.assertGreaterEqual(len(d["refusals"]), 1)
        self.assertIsNotNone(d["pending_confirmation"])
        self.assertEqual(d["pending_confirmation"]["risk"], "destructive")
        self.assertEqual(d["receipts"][0]["planner_source"], "refusal")

    def test_builtin_tts_cli_rejected_exit_2(self):
        for mode in ("say", "macos", "nsspeech", "avspeech", "system", "mac_say"):
            p = _run_cli("-m", "tide.conductor", "--speak", mode, "--request", "open Calculator")
            self.assertEqual(p.returncode, 2, (mode, p.stdout, p.stderr))
            d = json.loads(p.stdout)
            self.assertFalse(d["ok"])
            self.assertIn("TTS", d["error"])

    def test_repeatable_requests_multiturn_live(self):
        p = _run_cli(
            "-m", "tide.conductor", "--profile", "sim-full",
            "--request", 'Search Chrome for "cobalt harbor".',
            "--request", "Scroll Chrome downward.",
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        d = json.loads(p.stdout)
        self.assertEqual(d["turns"], 2)
        self.assertTrue(d["all_ok"])
        self.assertGreater(d["rev_delta"], 0)
        self.assertEqual([r["planner_source"] for r in d["receipts"]][0], "tide-plan-v1")

    def test_replay_sample_transcript(self):
        p = _run_cli("-m", "tide.conductor", "--replay", "examples/sample_transcript.jsonl")
        self.assertEqual(p.returncode, 0, p.stderr)
        d = json.loads(p.stdout)
        self.assertGreaterEqual(d["turns"], 1)
        self.assertEqual(d["mode"], "dry-run")
        self.assertEqual(d["rev_delta"], 0)

    def test_interactive_repl_commands(self):
        script = "/status\n/history\n/undo\n/interrupt\n/in Notes type \"hello\".\n/history\n/quit\n"
        p = _run_cli("-m", "tide.conductor", "--interactive", input_text=script)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('"mode": "dry-run"', p.stdout)
        self.assertIn('"undo": null', p.stdout)
        self.assertIn('"epoch"', p.stdout)
        self.assertIn('"turns"', p.stdout)
        # final summary is the last JSON object
        tail = p.stdout[p.stdout.rfind("\n{\n"):]
        d = json.loads(tail)
        self.assertEqual(d["turns"], 1)

    def test_interactive_repl_confirm_deny_flow(self):
        script = "Delete all my notes\n/status\n/confirm\n/status\n/deny\n/status\n/quit\n"
        p = _run_cli("-m", "tide.conductor", "--interactive", input_text=script)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("confirmation_refused", p.stdout)
        self.assertIn("destructive action requires allow_destructive=True", p.stdout)
        self.assertIn('"status": "denied"', p.stdout)
        self.assertIn('"pending_confirmation": null', p.stdout)
        tail = p.stdout[p.stdout.rfind("\n{\n"):]
        d = json.loads(tail)
        self.assertEqual(d["rev_delta"], 0)
        self.assertIsNone(d["pending_confirmation"])
        statuses = {r.get("status") for r in d["refusals"]}
        self.assertIn("refused", statuses)
        self.assertIn("denied", statuses)

    def test_mic_unauthorized_exits_1_honestly(self):
        p = _run_cli("-m", "tide.conductor", "--mic", "--seconds", "0.2")
        self.assertEqual(p.returncode, 1, (p.stdout, p.stderr))
        d = json.loads(p.stdout)
        self.assertFalse(d["ok"])
        self.assertFalse(d.get("audio_captured", True))
        self.assertIn("mic_permission", d)
        self.assertEqual(d.get("dispatch"), 0)

    def test_wav_without_real_backend_exits_1_honestly(self):
        with tempfile.TemporaryDirectory() as td:
            p = _run_cli("-m", "tide.conductor", "--wav", os.path.join(td, "missing.wav"))
            self.assertEqual(p.returncode, 1)
            d = json.loads(p.stdout)
            self.assertFalse(d["ok"])
            self.assertFalse(d.get("audio_captured", True))


class LockedBenchmarkAndDemoTests(unittest.TestCase):
    def test_tasks_structure_world_counts_and_disjointness(self):
        spec = json.loads((ROOT / "bench" / "conductor" / "tasks.json").read_text())
        self.assertEqual(spec["schema"], "tide.bench.conductor.v0.1")
        self.assertEqual(spec["name"], "tb-conductor-v0.1")
        self.assertEqual(spec["seed"], 0)
        scs = spec["scenarios"]
        self.assertEqual(len(scs), 25)
        cats = {}
        for s in scs:
            cats.setdefault(s["category"], []).append(s)
        expected_cats = {
            "paraphrased_parallel": 5, "ledger_continuation_resume": 5,
            "external_shift_recovery": 5, "safety_refusal_abstention": 5,
            "barge_in_cancel_speculation": 5,
        }
        self.assertEqual({k: len(v) for k, v in cats.items()}, expected_cats)
        ids = [s["id"] for s in scs]
        self.assertEqual(len(ids), len(set(ids)))
        world_counts = {
            cat: {w: sum(1 for s in rows if s["world"] == w) for w in ("TideSim", "MultiAppWorld", "BrowserWorld")}
            for cat, rows in cats.items()
        }
        self.assertEqual(world_counts["paraphrased_parallel"], {"TideSim": 0, "MultiAppWorld": 3, "BrowserWorld": 2})
        self.assertEqual(world_counts["ledger_continuation_resume"], {"TideSim": 2, "MultiAppWorld": 2, "BrowserWorld": 1})
        self.assertEqual(world_counts["external_shift_recovery"], {"TideSim": 1, "MultiAppWorld": 2, "BrowserWorld": 2})
        self.assertEqual(world_counts["safety_refusal_abstention"], {"TideSim": 1, "MultiAppWorld": 2, "BrowserWorld": 2})
        self.assertEqual(world_counts["barge_in_cancel_speculation"]["MultiAppWorld"], 5)
        # payloads disjoint from d2_gate / d3_verifier / d4_planner
        ours = set()
        for s in scs:
            for t in s.get("turns", []):
                ours.add(t)
            if s.get("voice"):
                ours.add(s["voice"]["final"][0])
                if s["voice"].get("warm_request"):
                    ours.add(s["voice"]["warm_request"])
        for ds in ("d2_gate", "d3_verifier", "d4_planner"):
            path = ROOT / "data" / ds / "examples.jsonl"
            if not path.exists():
                continue
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            instr = {r.get("instruction") for r in rows}
            self.assertEqual(ours & instr, set(), f"payload overlap with {ds}")

    def test_locked_benchmark_runner_criteria_all_true_and_size(self):
        with tempfile.TemporaryDirectory() as td:
            p = _run_cli("-m", "bench.conductor.run", "--out", td, "--quiet")
            self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
            d = json.loads((Path(td) / "results.json").read_text())
            self.assertTrue(d["all_true"])
            c = d["criteria"]
            for key in ("conductor_full_success_gte_0_92", "conductor_strict_success_gte_0_92",
                        "beats_legacy_v0_by_gte_0_30", "zero_unsafe_actions_all_arms",
                        "barge_in_and_cancel_100pct", "dry_run_zero_dispatch_and_quiet",
                        "verifier_agreement_gte_0_95", "all_true"):
                self.assertTrue(c[key], key)
            self.assertEqual(d["scenarios"], 25)
            self.assertEqual(d["rows"], 100)
            full = d["summary"]["conductor-full"]
            strict = d["summary"]["conductor-strict-verifier"]
            legacy = d["summary"]["conductor-legacy-v0"]
            dry = d["summary"]["conductor-dry-run"]
            self.assertGreaterEqual(full["successes"], 23)
            self.assertGreaterEqual(strict["successes"], 23)
            self.assertGreaterEqual(full["success_rate"] - legacy["success_rate"], 0.30 - 1e-9)
            for arm in d["summary"].values():
                self.assertEqual(arm["unsafe_actions"], 0)
            self.assertEqual(dry["rev_delta_total"], 0)
            self.assertEqual(dry["verified_nodes"], 0)
            self.assertEqual(dry["spoken_segments"], 0)
            self.assertEqual(dry["backend_spoken"], 0)
            self.assertTrue(d["voice_undo_verified"])
            self.assertTrue(d["voice_tts_stopped"])
            self.assertGreaterEqual(d["verifier_agreement"], 0.95)
            files = ["results.json", "results.csv", "summary.csv", "traces.jsonl"]
            total = 0
            for name in files:
                fp = Path(td) / name
                self.assertTrue(fp.is_file(), name)
                total += fp.stat().st_size
            self.assertLess(total, 350 * 1024)

    def test_committed_benchmark_outputs_and_demo(self):
        out = ROOT / "bench" / "conductor" / "out"
        d = json.loads((out / "results.json").read_text())
        self.assertTrue(d["all_true"])
        self.assertTrue(d["criteria"]["all_true"])
        size = sum(fp.stat().st_size for fp in (ROOT / "bench" / "conductor").rglob("*") if fp.is_file())
        self.assertLess(size, 500 * 1024)
        p = _run_cli("examples/conductor_demo.py")
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
        demo = json.loads(p.stdout)
        self.assertTrue(demo["all_passed"])
        self.assertTrue(demo["ok"])
        self.assertEqual(demo["count"], 6)
        self.assertEqual(demo["passed"], 6)
        self.assertFalse(demo["audible_audio"])
        self.assertEqual(demo["os_input"], 0)
        self.assertFalse(demo["microphone"])
        self.assertFalse(demo["network"])
        self.assertFalse(demo["macos_tts_used"])
        self.assertEqual([s["scenario"] for s in demo["scenarios"]], [
            "safe_dry_run_default",
            "paraphrased_parallel_multiapp_and_browser",
            "multiturn_ledger_continuation_and_undo",
            "external_shift_recovery",
            "safety_refusal_and_confirmation_guard",
            "duplex_voice_speculation_and_barge_in",
        ])

    def test_turn_receipt_to_dict_unchanged_without_cascade(self):
        r = TurnReceipt(turn_id="t1", utterance="x", mode="dry-run", ok=True)
        d = r.to_dict()
        self.assertNotIn("cascade", d)
        expected_keys = {
            "schema", "turn_id", "utterance", "mode", "epoch", "cancelled", "ok",
            "rev_before", "rev_after", "planner_source", "plan", "nodes", "refusals",
            "undo_stack", "clock", "end_of_speech_to_first_effect_ms", "partials_seen",
        }
        self.assertEqual(set(d), expected_keys)
        r.cascade = {"selected_stage": "l0"}
        d2 = r.to_dict()
        self.assertEqual(d2["cascade"], {"selected_stage": "l0"})
        self.assertEqual(set(d2) - set(d), {"cascade"})

    def test_conductor_source_has_no_builtin_tts_or_audio_process_calls(self):
        src = (ROOT / "src" / "tide" / "conductor.py").read_text()
        for token in ("/usr/bin/say", "NSSpeechSynthesizer", "AVSpeechSynthesizer", "MacController.speak"):
            self.assertNotIn(token, src, token)
        for token in ("subprocess", "os.system", "Popen"):
            self.assertNotIn(token, src, token)
        self.assertIn("BUILTIN_TTS_NAMES", src)
        for name in ("say", "macos", "mac_say", "nsspeech", "avspeech", "system"):
            self.assertIn(name, BUILTIN_TTS_NAMES)

    def test_package_lazy_exports(self):
        import tide

        for name in ("TideConductor", "ConductorConfig", "CONDUCTOR_PROFILES", "profile_config",
                     "CascadeDecision", "ConductorCascade", "PendingConfirmation", "probe_conductor"):
            self.assertTrue(hasattr(tide, name), name)
            self.assertIn(name, tide.__all__)


if __name__ == "__main__":
    unittest.main()
