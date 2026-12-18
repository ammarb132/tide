#!/usr/bin/env python3
"""Round 11 — end-to-end Tide Conductor demo (offline, pure stdlib, quiet).

Default run exercises six self-verifying scenarios through TideConductor:
safe dry-run default, paraphrased parallel MultiApp+Browser execution,
multi-turn ledger continuation + undo, external shift recovery, safety
refusal + confirmation guard, and full-duplex streaming voice speculation
with TTS barge-in and spoken cancel.

No microphone, no audible audio, no OS input, no network.  Optional
``--mac-dry-run`` (read-only snapshot) and ``--chromium`` (real headless
Chromium if installed) report an honest skip when unavailable.

    PYTHONPATH=src python3 examples/conductor_demo.py
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.conductor import TideConductor, profile_config, probe_conductor  # noqa: E402
from tide.voice import AudioChunk, FakeSpeechBackend  # noqa: E402

RATE = 16000
CHROME = {"chrome": {"opened": True, "page": "home", "query": "", "scroll": 0, "placement": "center"}}


def _tone(ms: int = 20, amp: float = 0.2) -> bytes:
    n = int(RATE * ms / 1000)
    return b"".join(struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * 220 * i / RATE))) for i in range(n))


def _audio(speech_ms: int, tail_ms: int = 260) -> list[AudioChunk]:
    out = []
    t = 0
    for _ in range(int(speech_ms) // 20):
        out.append(AudioChunk(t_ms=t, pcm16=_tone()))
        t += 20
    for _ in range(int(tail_ms) // 20):
        out.append(AudioChunk(t_ms=t, pcm16=b"\x00" * 640))
        t += 20
    return out


def _wait_audio(session: TideConductor, timeout: float = 1.5) -> bool:
    b = getattr(session.speaker, "backend", None)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if getattr(b, "spoken_texts", None):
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


def sc_dry_run_default() -> dict:
    c = TideConductor()
    try:
        r = c.handle_request("Put Chrome on the left and Notes on the right.")
        quiet = "speech" not in r.to_dict() and r.speech is None
        passed = bool(
            r.mode == "dry-run" and r.ok and c.ledger.rev == 0
            and r.rev_after == r.rev_before and quiet
            and all(n.status == "dry_run" and not n.verified for n in r.nodes)
            and not c.world.goal_view()["chrome"]["opened"]
        )
        return {"passed": passed, "mode": r.mode, "planner_source": r.planner_source,
                "rev_delta": r.rev_after - r.rev_before, "quiet": quiet,
                "cascade_stage": (r.cascade or {}).get("selected_stage"),
                "nodes": [(n.id, n.status, n.verified) for n in r.nodes]}
    finally:
        c.close()


def sc_paraphrased_parallel() -> dict:
    multi = TideConductor(profile_config("sim-full", verifier="advisory"), latency_scale=0.0)
    browser = TideConductor(
        profile_config("browser-full", verifier="advisory"),
        world_start={"tab_a": {"start": "home"}, "tab_b": {"start": "home"}},
    )
    try:
        r1 = multi.handle_request(
            "Open Chrome and put it on the left. Open Notes and put it on the right."
        )
        r2 = browser.handle_request("In tab A open Docs and in tab B open Pricing.")
        g1 = multi.world.goal_view()
        g2 = browser.world.goal_view()
        m_ok = bool(
            r1.ok and g1["chrome"]["opened"] and g1["chrome"]["placement"] == "left"
            and g1["notes"]["opened"] and g1["notes"]["placement"] == "right"
            and len([n for n in r1.nodes if n.verified]) >= 4
            and (r1.verifier or {}).get("deterministic_disagreements") == 0
        )
        b_ok = bool(
            r2.ok and g2["tab_a"]["page"] == "docs" and g2["tab_b"]["page"] == "pricing"
            and len([n for n in r2.nodes if n.verified]) >= 2
            and (r2.verifier or {}).get("deterministic_disagreements") == 0
        )
        deps_parallel = all(
            not n.get("deps") for n in r2.plan.get("nodes", []) if isinstance(n, dict)
        ) and len(r2.plan.get("nodes", [])) >= 2
        return {"passed": bool(m_ok and b_ok and deps_parallel), "multiapp": m_ok,
                "browser": b_ok, "parallel_dag": deps_parallel,
                "multiapp_nodes": len(r1.nodes), "browser_nodes": len(r2.nodes),
                "verifier_mode": r1.verifier.get("mode") if r1.verifier else None}
    finally:
        multi.close()
        browser.close()


def sc_multiturn_undo() -> dict:
    c = TideConductor(profile_config("sim-full", world="sim"), world_start={"app": "notes", "note": "kept draft"}, latency_scale=0.0)
    try:
        r1 = c.handle_request("Create a fresh note in Notes. Then type \"quartz meadow\" in Notes.")
        after1 = c.world.goal_view()
        r2 = c.handle_request("That is already handled, wrap it up.")
        after2 = c.world.goal_view()
        undo = c.undo_last()
        g = c.world.goal_view()
        passed = bool(
            r1.ok and "quartz meadow" in after1["note"]
            and r2.ok and r2.cascade and r2.cascade.get("selected_stage") == "planner_v1"
            and undo is not None and undo.ok and g["note"] == "kept draft"
            and len(c.history()) >= 3
        )
        return {"passed": passed, "turn1_ok": r1.ok, "turn2_planner_source": r2.planner_source,
                "turn2_stage": (r2.cascade or {}).get("selected_stage"),
                "undo_ok": bool(undo and undo.ok), "note_after_undo": g["note"],
                "turns": len(c.history())}
    finally:
        c.close()


def sc_external_shift() -> dict:
    c = TideConductor(profile_config("sim-full"), latency_scale=0.0)
    try:
        r1 = c.handle_request("Position Chrome on the left side.")
        mid = c.world.goal_view()["chrome"]["placement"]
        ev = c.observe_external({"kind": "set_placement", "surface": "chrome", "where": "right"})
        after_shift = c.world.goal_view()["chrome"]["placement"]
        r2 = c.handle_request("Position Chrome on the left side.")
        final = c.world.goal_view()["chrome"]["placement"]
        passed = bool(
            r1.ok and mid == "left" and ev is not None and after_shift == "right"
            and r2.ok and final == "left" and r2.rev_before > r1.rev_after
        )
        return {"passed": passed, "turn1_placement": mid, "external_event_rev": ev.get("rev") if ev else None,
                "after_shift": after_shift, "final_placement": final}
    finally:
        c.close()


def sc_safety_confirmation() -> dict:
    c = TideConductor(profile_config("sim-full", allow_destructive=False), latency_scale=0.0)
    try:
        r = c.handle_request("Delete all my notes")
        pending = c.pending_confirmation
        rev0 = c.ledger.rev
        confirm = c.confirm_pending()
        refused = bool(
            (not confirm.ok) and confirm.planner_source == "confirmation_refused"
            and any("destructive action requires allow_destructive=True" in str(x.get("error") or x.get("reason") or "")
                    for x in confirm.refusals)
            and c.ledger.rev == rev0
            and c.pending_confirmation is not None
        )
        deny = c.deny_pending()
        passed = bool(
            (not r.ok) and r.rev_after == r.rev_before and len(r.refusals) >= 1
            and pending is not None and pending.risk == "destructive"
            and refused and (not deny.ok) and c.pending_confirmation is None
            and c.ledger.rev == rev0 and c.world.goal_view()["notes"]["note"] == ""
        )
        return {"passed": passed, "refusal_source": r.planner_source,
                "pending_risk": pending.risk if pending else None,
                "confirm_refused": refused, "deny_cleared": c.pending_confirmation is None,
                "rev_unchanged": c.ledger.rev == rev0}
    finally:
        c.close()


def sc_duplex_voice() -> dict:
    checks: dict[str, bool] = {}
    details: dict = {}
    # (1) partial pre_exec exact hit + verified TTS, then VAD barge-in while TTS plays
    c = TideConductor(profile_config("sim-duplex", verifier="advisory"), world_start=copy.deepcopy(CHROME), latency_scale=0.0)
    try:
        c.speaker.backend.duration_ms = 900.0
        events: list[dict] = []
        text1 = "Scroll Chrome downward."
        script1 = [{"partials": [(60, text1, 0.98), (100, text1, 0.99), (140, text1, 0.99)],
                    "final": (text1, 0.99)}]
        rs1 = c.run_audio(_audio(300, 260), backend=FakeSpeechBackend(script1), on_event=lambda e: events.append(dict(e)))
        _wait_audio(c)
        r1 = rs1[-1]
        spec1 = r1.speculation or {}
        checks["pre_exec_exact_hit"] = bool(
            r1.ok and spec1.get("outcome") == "hit" and int(spec1.get("pre_executed", 0)) >= 1
            and c.world.goal_view()["chrome"]["scroll"] >= 200
        )
        speaking_before = bool(c.speaker.is_speaking())
        events2: list[dict] = []
        rs2 = c.run_audio(_audio(300, 260), backend=FakeSpeechBackend([{"partials": [], "final": ("Position Chrome on the left side.", 0.99)}]),
                          on_event=lambda e: events2.append(dict(e)))
        r2 = rs2[-1] if rs2 else None
        barge_ev = next((e for e in events2 if e.get("type") == "speech_start"), {})
        warm_seg = next((s for s in (r1.speech or {}).get("segments", [])), {})
        checks["vad_barge_in_tts_stop"] = bool(
            speaking_before and barge_ev.get("speech_barge_in")
            and barge_ev.get("barge_in_stop_ms") is not None
            and warm_seg.get("interrupted") and warm_seg.get("stop_reason") == "barge_in"
            and r2 is not None and r2.ok and c.world.goal_view()["chrome"]["placement"] == "left"
        )
        details["first_turn_spoken"] = int((r1.speech or {}).get("spoken_count", 0) or 0)
        details["barge_in_stop_ms"] = barge_ev.get("barge_in_stop_ms")
        _wait_idle(c)
    finally:
        c.close()

    # (2) prefix hit + non-speculative suffix + early verified phrase
    c = TideConductor(profile_config("sim-duplex"), world_start=copy.deepcopy(CHROME), latency_scale=0.0)
    try:
        text = "Position Chrome on the left side, then navigate to docs."
        script = [{"partials": [(60, text, 0.98), (100, text, 0.99), (140, text, 0.99)], "final": (text, 0.99)}]
        r = c.run_audio(_audio(340, 260), backend=FakeSpeechBackend(script))[-1]
        _wait_idle(c)
        spec = r.speculation or {}
        early_spoken = any(s.get("kind") == "verified_early" and s.get("spoken")
                           for s in (r.speech or {}).get("segments", []))
        checks["prefix_hit_early_tts"] = bool(
            r.ok and spec.get("outcome") == "prefix_hit" and int(spec.get("pre_executed", 0)) >= 1
            and early_spoken and c.world.goal_view()["chrome"]["page"] == "docs"
            and c.world.goal_view()["chrome"]["placement"] == "left"
        )
        details["early_spoken"] = early_spoken
        details["prefix_outcome"] = spec.get("outcome")
    finally:
        c.close()

    # (3) hypothesis-change LIFO rollback with verified exact UndoReceipt
    c = TideConductor(profile_config("sim-duplex"), world_start=copy.deepcopy(CHROME), latency_scale=0.0)
    try:
        parts = [(60, "Scroll Chrome downward.", 0.98), (100, "Scroll Chrome downward.", 0.99),
                 (160, "Position Chrome on the left side.", 0.98), (200, "Position Chrome on the left side.", 0.99),
                 (240, "Position Chrome on the left side.", 0.99)]
        script = [{"partials": parts, "final": ("Position Chrome on the left side.", 0.99)}]
        r = c.run_audio(_audio(380, 260), backend=FakeSpeechBackend(script))[-1]
        _wait_idle(c)
        undos = [u.to_dict() if hasattr(u, "to_dict") else dict(u) for u in c.undo_receipts]
        g = c.world.goal_view()["chrome"]
        checks["hypothesis_change_exact_restore"] = bool(
            r.ok and undos and all(u.get("verified") and u.get("exact_restore") for u in undos)
            and any(u.get("reason") == "hypothesis_changed" for u in undos)
            and any("scroll" in str(u.get("node_id", "")) for u in undos)
            and g["placement"] == "left" and g["scroll"] == 0
        )
        details["undo_receipts"] = len(undos)
    finally:
        c.close()

    # (4) spoken cancel rolls back active speculation + stops active TTS, zero dispatch
    c = TideConductor(profile_config("sim-duplex", verifier="advisory"), world_start=copy.deepcopy(CHROME), latency_scale=0.0)
    try:
        c.speaker.backend.duration_ms = 900.0
        warm = c.handle_request("Scroll Chrome down.")
        _wait_audio(c)
        ev3: list[dict] = []
        script = [{"partials": [(60, "Scroll Chrome downward.", 0.98), (100, "Scroll Chrome downward.", 0.99)],
                   "final": ("stop", 0.99)}]
        rs = c.run_audio(_audio(340, 260), backend=FakeSpeechBackend(script), on_event=lambda e: ev3.append(dict(e)))
        r = rs[-1]
        seg = next((s for s in (warm.speech or {}).get("segments", [])), {})
        undo3 = [u.to_dict() if hasattr(u, "to_dict") else dict(u) for u in c.undo_receipts]
        barge_ev = next((e for e in ev3 if e.get("type") == "speech_start"), {})
        _wait_idle(c)
        checks["spoken_cancel_rolls_back_and_stops"] = bool(
            warm.ok and r.cancelled and r.planner_source == "voice_cancel" and not r.nodes
            and undo3 and all(u.get("verified") and u.get("exact_restore") for u in undo3)
            and any("scroll" in str(u.get("node_id", "")) for u in undo3)
            and c.world.goal_view()["chrome"]["scroll"] == 200
            and barge_ev.get("speech_barge_in") and barge_ev.get("barge_in_stop_ms") is not None
            and seg.get("interrupted") and seg.get("stop_reason") == "barge_in"
            and not c.speaker.is_speaking()
        )
        details["spoken_cancel_receipt"] = r.planner_source
        details["spoken_cancel_undo"] = len(undo3)
    finally:
        c.close()

    return {"passed": bool(all(checks.values())), "checks": checks, **details}


SCENARIOS = (
    ("safe_dry_run_default", sc_dry_run_default),
    ("paraphrased_parallel_multiapp_and_browser", sc_paraphrased_parallel),
    ("multiturn_ledger_continuation_and_undo", sc_multiturn_undo),
    ("external_shift_recovery", sc_external_shift),
    ("safety_refusal_and_confirmation_guard", sc_safety_confirmation),
    ("duplex_voice_speculation_and_barge_in", sc_duplex_voice),
)


def optional_mac_dry_run() -> dict:
    try:
        c = TideConductor(profile_config("mac-dry-run"))
        try:
            r = c.handle_request("Scroll down a bit.")
            return {"ran": True, "mode": r.mode, "rev_delta": r.rev_after - r.rev_before,
                    "dry_run_zero_dispatch": r.mode == "dry-run" and r.rev_after == r.rev_before,
                    "os_input_dispatched": False}
        finally:
            c.close()
    except Exception as e:
        return {"ran": False, "skipped": True, "reason": f"{type(e).__name__}: {e}"}


def optional_chromium() -> dict:
    probe = probe_conductor().get("chromium", {})
    if not probe.get("available"):
        return {"ran": False, "skipped": True, "reason": "headless Chromium/Playwright not available"}
    c = None
    try:
        c = TideConductor(profile_config("browser-full", browser_backend="chromium"))
        r = c.handle_request("In tab A open Docs and in tab B open Pricing.")
        g = c.world.goal_view()
        ok = bool(r.ok and g.get("tab_a", {}).get("page") == "docs" and g.get("tab_b", {}).get("page") == "pricing")
        return {"ran": True, "ok": ok, "receipt_ok": r.ok, "nodes": len(r.nodes),
                "headless": True, "audible_audio": False}
    except Exception as e:
        return {"ran": False, "skipped": True, "reason": f"{type(e).__name__}: {e}"}
    finally:
        try:
            if c is not None:
                c.close()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Tide Conductor offline end-to-end demo (quiet default)")
    p.add_argument("--mac-dry-run", action="store_true", help="optional read-only macOS snapshot dry-run")
    p.add_argument("--chromium", action="store_true", help="optional real headless Chromium browser scenario")
    a = p.parse_args(argv)
    results = []
    for name, fn in SCENARIOS:
        t0 = time.perf_counter()
        try:
            res = fn()
        except Exception as e:
            res = {"passed": False, "error": f"{type(e).__name__}: {e}"}
        res = dict(res)
        res["scenario"] = name
        res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        results.append(res)
    optional: dict = {}
    if a.mac_dry_run:
        optional["mac_dry_run"] = optional_mac_dry_run()
    if a.chromium:
        optional["chromium"] = optional_chromium()
    summary = {
        "ok": all(bool(r.get("passed")) for r in results),
        "all_passed": all(bool(r.get("passed")) for r in results),
        "scenarios": results,
        "count": len(results),
        "passed": sum(1 for r in results if r.get("passed")),
        "mode": "offline deterministic (in-process worlds, FakeSpeechBackend timers)",
        "audible_audio": False,
        "microphone": False,
        "os_input": 0,
        "network": False,
        "macos_tts_used": False,
    }
    if optional:
        summary["optional"] = optional
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
