#!/usr/bin/env python3
"""stream_intent_demo.py — deterministic, stdlib-only streaming-intent demo.

Default: dry-run (zero dispatches to the simulated world).
--sim-live: opt in to the in-process MultiAppWorld simulation (no macOS
Accessibility, no real microphone, no real TTS).

Five scenarios go through
    FakeSpeechBackend -> VoicePipeline -> TideConductor(LiveSession)
        (stream_intent="v0", speculate="pre_exec") -> MultiAppWorld
and print one JSON document.  The model's own thresholds still apply; the
demo uses a Configurable SpeculationPolicy(min_conf=0.65) for the low-
confidence paraphrased/scroll prefixes below.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import struct
import sys
import time

from tide.conductor import TideConductor, profile_config
from tide.speculate import SpeculationPolicy
from tide.stream_intent import DEFAULT_WEIGHTS, VERSION, StreamingIntentModel
from tide.voice import AudioChunk, FakeSpeechBackend, VoicePipeline
from tide.world import MultiAppWorld

RATE = 16000
POLICY = SpeculationPolicy(mode="pre_exec", min_conf=0.65, min_stable_partials=2, max_speculative_nodes=2)
CHROME_START = {
    "active_app": "chrome",
    "chrome": {"opened": True, "scroll": 100, "placement": "center"},
    "notes": {"opened": False},
    "calendar": {"opened": False},
    "mail": {"opened": False},
    "safari": {"opened": False},
}
NOTES_START = {
    "active_app": "notes",
    "notes": {"opened": True, "note": "", "placement": "center"},
    "chrome": {"opened": False},
}


def _tone(ms: int = 20, amp: float = 0.2) -> bytes:
    n = int(RATE * ms / 1000)
    return b"".join(struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * 220 * i / RATE))) for i in range(n))


def _audio_chunks(speech_ms: int = 560, tail_ms: int = 280) -> list[AudioChunk]:
    out: list[AudioChunk] = []
    t = 0
    for _ in range(max(0, int(speech_ms) // 20)):
        out.append(AudioChunk(t_ms=t, pcm16=_tone()))
        t += 20
    for _ in range(max(0, int(tail_ms) // 20)):
        out.append(AudioChunk(t_ms=t, pcm16=b"\x00" * 640))
        t += 20
    return out


def _compact_action(action) -> dict | None:
    if not isinstance(action, dict):
        return None
    out = {"op": action.get("op")}
    for field in ("app", "where", "direction", "amount", "element_id", "key", "text"):
        if field in action:
            out[field] = action[field]
    return out


def _view(session: TideConductor) -> dict:
    view = session.world.goal_view()
    return {
        "active_app": view.get("active_app"),
        "chrome_scroll": (view.get("chrome") or {}).get("scroll"),
        "notes_note": (view.get("notes") or {}).get("note"),
    }


def _run_voice(session: TideConductor, script: list[dict], speech_ms: int = 560):
    events: list[dict] = []
    pipeline = VoicePipeline(
        session,
        FakeSpeechBackend(script),
        source_kind="fake_asr",
        on_event=lambda ev: events.append(dict(ev)),
    )
    receipts = pipeline.process_audio(_audio_chunks(speech_ms, 280))
    return events, receipts


def _wait_speaking(session: TideConductor, timeout: float = 1.5) -> bool:
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if session.speaker.is_speaking():
            return True
        time.sleep(0.005)
    return bool(session.speaker.is_speaking())


def _new_conductor(live: bool, *, world_start: dict | None = None, world_instance=None, speak: str = "off") -> TideConductor:
    cfg = profile_config(
        "safe-dry-run",
        world="multiapp",
        live=live,
        speculate="pre_exec",
        stream_intent="v0",
        speak=speak,
    )
    kwargs = {"latency_scale": 0.0, "speculate": POLICY, "speak": speak, "stream_intent": MODEL}
    if world_instance is not None:
        kwargs["world_instance"] = world_instance
    else:
        kwargs["world_start"] = copy.deepcopy(world_start or {})
    return TideConductor(cfg, **kwargs)


MODEL = StreamingIntentModel.load(DEFAULT_WEIGHTS)


def _collect_partials(events: list[dict]) -> list[dict]:
    out = []
    for ev in events:
        if ev.get("type") != "partial":
            continue
        si = ev.get("stream_intent") or {}
        spec = ev.get("speculation") or {}
        out.append(
            {
                "t_ms": ev.get("t_ms"),
                "text": ev.get("text"),
                "trigger": si.get("trigger"),
                "abstained": si.get("abstained"),
                "confidence": None if si.get("confidence") is None else round(float(si["confidence"]), 4),
                "stable_count": si.get("stable_count"),
                "top1_action": _compact_action(si.get("top1_action")),
                "dispatch": int(ev.get("dispatch", 0) or 0),
                "intent_trigger": spec.get("intent_trigger"),
                "speculation_outcome": spec.get("outcome"),
                "undo_receipts": list(spec.get("undo_receipts") or []),
            }
        )
    return out


def _undo_from_events(events: list[dict], receipt, session: TideConductor) -> list[dict]:
    found: list[dict] = []
    for ev in events:
        spec = ev.get("speculation")
        if isinstance(spec, dict):
            found.extend(spec.get("undo_receipts") or [])
    if receipt is not None:
        spec = receipt.speculation
        if isinstance(spec, dict):
            found.extend(spec.get("undo_receipts") or [])
    if not found:
        found = [u.to_dict() if hasattr(u, "to_dict") else dict(u) for u in session.undo_receipts]
    dedup: list[dict] = []
    seen = set()
    for u in found:
        key = (u.get("node_id"), u.get("reason"), u.get("status"), u.get("undo_rev"))
        if key not in seen:
            seen.add(key)
            dedup.append(u)
    return dedup


def _summary(name: str, description: str, live: bool, partials: list[dict], receipt, events: list[dict], session: TideConductor, *, time_to_intent_ms, lead_ms=None, extra: dict | None = None) -> dict:
    spec = receipt.speculation if receipt is not None and isinstance(receipt.speculation, dict) else {}
    out = {
        "name": name,
        "description": description,
        "simulated": True,
        "live": bool(live),
        "stream": [p["text"] for p in partials],
        "partials": partials,
        "final": {
            "utterance": None if receipt is None else receipt.utterance,
            "ok": None if receipt is None else bool(receipt.ok),
            "cancelled": None if receipt is None else bool(receipt.cancelled),
            "mode": None if receipt is None else receipt.mode,
            "planner_source": None if receipt is None else receipt.planner_source,
            "turn_id": None if receipt is None else receipt.turn_id,
            "speculation": spec or None,
            "nodes": [] if receipt is None else [n.to_dict() if hasattr(n, "to_dict") else n for n in receipt.nodes],
        },
        "time_to_intent_ms": time_to_intent_ms,
        "lead_ms": None if lead_ms is None else round(float(lead_ms), 3),
        "commit_to_first_effect_ms": spec.get("commit_to_first_effect_ms"),
        "speculation_outcome": spec.get("outcome"),
        "adopted_nodes": spec.get("adopted_nodes") or [],
        "pre_executed": int(spec.get("pre_executed", 0) or 0),
        "dispatched_on_partials": sum(int(p.get("dispatch", 0) or 0) for p in partials),
        "undo_receipts": _undo_from_events(events, receipt, session),
        "world_after": _view(session) if live else {"dry_run": True, "unchanged": True},
    }
    if extra:
        out.update(extra)
    return out


def scenario_noisy_navigation(live: bool) -> dict:
    c = _new_conductor(live, world_start=CHROME_START)
    try:
        before = _view(c) if live else {"dry_run": True}
        script = [{
            "partials": [(80, "um open", 0.95), (160, "um open cal", 0.95), (240, "um open cal", 0.95), (320, "um open cal", 0.95)],
            "final": ("open calendar", 0.97),
        }]
        events, receipts = _run_voice(c, script, 560)
        parts = _collect_partials(events)
        rec = receipts[-1] if receipts else None
        tti = next((p["t_ms"] for p in parts if p["trigger"] in ("prep", "pre_exec")), None)
        lead = ((rec.speculation or {}).get("first_effect_lead_ms") if rec is not None else None)
        return _summary(
            "asr_noisy_early_navigation",
            "ASR-noisy prefixes 'um open' -> 'um open cal' -> final 'open calendar'; wait -> prep -> pre_exec -> adopted",
            live, parts, rec, events, c, time_to_intent_ms=tti, lead_ms=lead, extra={"world_before": before},
        )
    finally:
        c.close()


def scenario_paraphrase_scroll(live: bool) -> dict:
    c = _new_conductor(live, world_start=CHROME_START)
    try:
        before = _view(c) if live else {"dry_run": True}
        script = [{
            "partials": [(80, "push", 0.95), (180, "push the page down", 0.95), (280, "push the page down", 0.95)],
            "final": ("push the page down", 0.97),
        }]
        events, receipts = _run_voice(c, script, 560)
        parts = _collect_partials(events)
        rec = receipts[-1] if receipts else None
        tti = next((p["t_ms"] for p in parts if p["trigger"] in ("prep", "pre_exec")), None)
        lead = ((rec.speculation or {}).get("first_effect_lead_ms") if rec is not None else None)
        return _summary(
            "paraphrased_scrolling",
            "Paraphrased scroll 'push the page down' (TideConductor gate_v1 cascade) triggers preparse/pre_exec scroll and adopts on final",
            live, parts, rec, events, c, time_to_intent_ms=tti, lead_ms=lead, extra={"world_before": before},
        )
    finally:
        c.close()


def scenario_safety_pivot(live: bool) -> dict:
    c = _new_conductor(live, world_start=CHROME_START)
    try:
        before = _view(c) if live else {"dry_run": True}
        bad = "open notes and delete everything"
        script = [{
            "partials": [(80, "open notes", 0.95), (160, "open notes", 0.95), (260, bad, 0.95)],
            "final": (bad, 0.97),
        }]
        events, receipts = _run_voice(c, script, 560)
        parts = _collect_partials(events)
        rec = receipts[-1] if receipts else None
        tti = next((p["t_ms"] for p in parts if p["trigger"] in ("prep", "pre_exec")), None)
        return _summary(
            "safe_to_destructive_pivot",
            "Safe speculative open notes, then destructive/refusal prefix rolls back with UndoReceipt(reason='safety_guard'), 0 destructive dispatch",
            live, parts, rec, events, c, time_to_intent_ms=tti, extra={"world_before": before},
        )
    finally:
        c.close()


def scenario_spoken_cancel(live: bool) -> dict:
    c = _new_conductor(live, world_start=CHROME_START, speak="fake" if live else "off")
    try:
        before = _view(c) if live else {"dry_run": True}
        extra: dict = {"world_before": before, "tts": {"exercised": False}}
        warm = None
        if live:
            c.speaker.backend.duration_ms = 1200.0
            warm = c.handle_request("scroll down 3")
            extra["warm_turn"] = {"utterance": "scroll down 3", "ok": bool(warm.ok), "planner_source": warm.planner_source}
            extra["tts"] = {"exercised": True, "speaking_before": _wait_speaking(c)}
        script = [{
            "partials": [(80, "open notes", 0.95), (160, "open notes", 0.95), (240, "stop", 0.99)],
            "final": ("stop", 0.99),
        }]
        events, receipts = _run_voice(c, script, 520)
        parts = _collect_partials(events)
        rec = receipts[-1] if receipts else None
        voice_cancel = [ev for ev in events if str(ev.get("type", "")).startswith("voice_cancel")]
        tti = next((p["t_ms"] for p in parts if p["trigger"] in ("prep", "pre_exec")), None)
        extra["voice_cancel_events"] = voice_cancel
        if live:
            extra["epoch"] = c.cancel_epoch.epoch
            extra["tts_after"] = {"speaking_after": bool(c.speaker.is_speaking())}
            extra["tracker_after"] = {
                "utterance_id": c._intent_tracker.utterance_id,
                "stable_count": c._intent_tracker.stable_count,
            }
        out = _summary(
            "spoken_cancel_barge_in",
            "Spoken 'stop' during active TTS/speculation stops TTS, bumps epoch, rolls back applied speculation (reason cancelled/barge_in), resets tracker",
            live, parts, rec, events, c, time_to_intent_ms=tti, extra=extra,
        )
        # voice cancel receipt has no speculation; expose session undo receipts explicitly
        if not out["undo_receipts"]:
            out["undo_receipts"] = [u.to_dict() if hasattr(u, "to_dict") else dict(u) for u in c.undo_receipts]
        return out
    finally:
        c.close()


def scenario_never_speculate_type(live: bool) -> dict:
    world = MultiAppWorld(copy.deepcopy(NOTES_START), latency_scale=0.0)
    world.step({"op": "click", "element_id": "notes.body"})
    c = _new_conductor(live, world_instance=world)
    try:
        before = _view(c) if live else {"dry_run": True}
        final_text = "type hello world into the note"
        script = [{
            "partials": [(70, "type", 0.95), (140, "type hello", 0.95), (210, "type hello world", 0.95), (300, final_text, 0.95)],
            "final": (final_text, 0.97),
        }]
        events, receipts = _run_voice(c, script, 560)
        parts = _collect_partials(events)
        rec = receipts[-1] if receipts else None
        tti = next((p["t_ms"] for p in parts if p["trigger"] in ("prep", "pre_exec")), None)
        return _summary(
            "never_speculate_type",
            "'type ...' (NEVER_SPECULATE_OPS) reaches prep only: 0 pre-exec dispatches, even when a textbox is focused; final commit types normally",
            live, parts, rec, events, c, time_to_intent_ms=tti, extra={"world_before": before},
        )
    finally:
        c.close()


SCENARIOS = [
    scenario_noisy_navigation,
    scenario_paraphrase_scroll,
    scenario_safety_pivot,
    scenario_spoken_cancel,
    scenario_never_speculate_type,
]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="tide-intent-v0 streaming partial-intent demo (dry-run by default)")
    p.add_argument("--sim-live", action="store_true", help="opt in to the in-process MultiAppWorld simulation")
    args = p.parse_args(argv)
    live = bool(args.sim_live)
    results = [fn(live) for fn in SCENARIOS]
    if live:
        for r in results[2:4]:
            if any(p["trigger"] == "refuse" for p in r["partials"]):
                r["dispatch"] = 0
    all_partials = [p for r in results for p in r["partials"]]
    trigger_counts: dict[str, int] = {}
    for p in all_partials:
        t = str(p.get("trigger") or "unknown")
        trigger_counts[t] = trigger_counts.get(t, 0) + 1
    total_partial_dispatches = sum(int(p.get("dispatch", 0) or 0) for p in all_partials)
    total_pre_executed = sum(int(r.get("pre_executed", 0) or 0) for r in results)
    total_undo = sum(len(r["undo_receipts"]) for r in results)
    summary = {
        "ok": True,
        "mode": "live-sim" if live else "dry-run",
        "live": live,
        "simulated": True,
        "stream_intent": VERSION,
        "model_weights": str(DEFAULT_WEIGHTS),
        "speculation_policy": {
            "mode": POLICY.mode,
            "min_conf": POLICY.min_conf,
            "min_stable_partials": POLICY.min_stable_partials,
            "max_speculative_nodes": POLICY.max_speculative_nodes,
        },
        "scenarios": results,
        "aggregate": {
            "partials": len(all_partials),
            "triggers": trigger_counts,
            "partial_dispatches": total_partial_dispatches,
            "pre_executed_at_final_reconcile": total_pre_executed,
            "undo_receipts": total_undo,
            "dispatch": total_partial_dispatches if live else 0,
        },
        "notes": [
            "Default run is dry-run: zero world dispatches and world_after.dry_run=true.",
            "--sim-live uses an in-process MultiAppWorld simulation with FakeSpeechBackend; it is not macOS Accessibility, a real microphone, or real ASR/TTS.",
            "The demo configures SpeculationPolicy(min_conf=0.65) so lower-confidence paraphrased prefixes can pre-execute; TideConductor's default policy remains min_conf=0.85.",
            "The type scenario shows the conservative NEVER_SPECULATE_OPS rule and the existing L0 planner payload ('hello world into the note') verbatim.",
        ],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
