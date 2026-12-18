#!/usr/bin/env python3
"""Round 7 — full-duplex local neural voice output demo (offline, stdlib, quiet).

Default (no flags): 100% offline and non-audible.  Uses the real
``SpeechController`` / ``SpeechPolicy`` / ``FakeSpeechBackend`` (threaded
deterministic timer double) and the real ``LiveSession`` / ``VoicePipeline``
over the deterministic ``MultiAppWorld``-style mutable test world.  No OS audio
is touched and no speaker process is spawned.

Optional explicit mode (real local neural TTS; never macOS built-in TTS):
  --neural {auto,phonon,kokoro}   Phonon 31M (ptts) or Kokoro-82M
                                  (kokoro_mlx preferred, kokoro_onnx fallback)
  --wav-dir PATH                  headless PCM -> WAV via stdlib wave
                                  (default /tmp/tide_speak_fixtures)
  --live-audio                    play through sounddevice and measure the
                                  barge-in cutoff (explicitly audible)

If no neural runtime is installed it prints an honest JSON skip message and
exits 0; it never falls back to macOS built-in speech synthesis.

Run:  PYTHONPATH=src python3 examples/duplex_voice_demo.py
      make duplex-demo
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.drift_engine import CallResult, DriftEngine  # noqa: E402
from tide.ledger import Ledger  # noqa: E402
from tide.live import LiveSession, NodeReceipt, TurnReceipt, _sim_session  # noqa: E402
import tide.speak as speak_mod  # noqa: E402
from tide.speak import (  # noqa: E402
    SpeechPolicy,
    build_speech_controller,
    contains_sensitive_text,
    is_verified_node,
)
from tide.timeline import Clock  # noqa: E402
from tide.voice import (  # noqa: E402
    EndpointTelemetry,
    FakeSpeechBackend as InputFakeSpeechBackend,
    VoicePipeline,
    WavAudioSource,
)

RATE = 16000
SCENARIOS = (
    "quiet_default",
    "early_phrase",
    "refusal_confirmation",
    "sensitive_redaction",
    "unverified_guard",
    "barge_in_cutoff",
)


# ---------------------------------------------------------------------------
# Deterministic world + helpers (no OS input, no network, no audio)
# ---------------------------------------------------------------------------


def make_state(app: str = "notes", tick: int = 0, placement: str = "center") -> dict:
    return {
        "schema": "tide.state.v0",
        "ts": 0.0,
        "app": app,
        "bundle": "",
        "window": {"id": "w0", "title": app, "bounds": [0, 0, 100, 100], "focused": True},
        "url": None,
        "title": app,
        "scroll": 0,
        "focused_id": None,
        "elements": [],
        "windows": [{"id": "w0", "app": app, "title": app, "bounds": [0, 0, 100, 100], "focused": True}],
        "history": [],
        "text": "",
        "placement": placement,
        "tick": tick,
    }


class DemoWorld:
    """Tiny mutable state + Drift-like transport for deterministic live tests."""

    def __init__(self, delay_s: float = 0.0):
        self.box = {"app": "notes", "tick": 0, "text": "", "placement": "center"}
        self.calls: list = []
        self.delay_s = float(delay_s)
        self.runs = 0
        self.second_end_t0: float | None = None

    def snapshot(self) -> dict:
        b = self.box
        return make_state(app=b["app"], tick=b["tick"], placement=b["placement"])

    def run(self, calls):
        self.runs += 1
        if self.delay_s and self.runs >= 2:
            time.sleep(self.delay_s)
        self.calls.extend(calls)
        for c in calls:
            t = c.target
            if c.action_type in ("launch_app", "focus_app"):
                if t != self.box["app"]:
                    self.box["app"], self.box["tick"] = t, self.box["tick"] + 1
            elif c.action_type == "window_mgmt":
                if t != self.box["placement"]:
                    self.box["placement"], self.box["tick"] = t, self.box["tick"] + 1
            else:
                self.box["tick"] += 1
        result = [CallResult(True, "did " + c.action_type) for c in calls]
        if self.runs >= 2:
            self.second_end_t0 = time.perf_counter()
        return result

    def close(self) -> None:
        pass


def live_session(world: DemoWorld | None = None, *, speak="fake") -> tuple[LiveSession, DemoWorld]:
    world = world if world is not None else DemoWorld()
    ledger = Ledger()
    ledger.ingest_snapshot(world.snapshot(), source="demo", what="baseline", cause="external")
    engine = DriftEngine(live=True, transport=world, state_fn=world.snapshot)
    return LiveSession(ledger=ledger, engine=engine, live=True, speak=speak), world


def sim_session(speak: str) -> LiveSession:
    ns = argparse.Namespace(
        live=False, allow_destructive=False, source=None, observe=False, speculate="off", speak=speak
    )
    return _sim_session(ns)


def wait_until(pred, timeout: float = 3.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if pred():
            return True
        time.sleep(0.001)
    return bool(pred())


def wait_first_audio(session: LiveSession, timeout: float = 3.0) -> bool:
    backend = getattr(session.speaker, "backend", None)
    return wait_until(lambda: bool(getattr(backend, "spoken_texts", None)), timeout)


def tone_pcm(ms: float, amp: float = 0.1, freq: float = 220.0) -> bytes:
    n = int(RATE * ms / 1000.0)
    return b"".join(
        struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * freq * i / RATE))) for i in range(n)
    )


def silence_pcm(ms: float) -> bytes:
    return b"\x00" * (int(RATE * ms / 1000.0) * 2)


def write_wav(path: str, pcm: bytes) -> str:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)
    return path


def final_only_script(text: str):
    return [{"partials": [], "final": (text, 0.97)}]


# ---------------------------------------------------------------------------
# Six offline scenarios
# ---------------------------------------------------------------------------


def scenario_quiet_default() -> dict:
    quiet = sim_session("off")
    dry = sim_session("dry_run")
    fake = sim_session("fake")
    try:
        rq = quiet.handle_request("open Calculator")
        rd = dry.handle_request("open Calculator")
        rf = fake.handle_request("open Calculator")
        sq, sd, sf = rq.speech, rd.speech, rf.speech
        quiet_ok = rq.speech is None and "speech" not in rq.to_dict()
        dry_ok = (
            sd is not None
            and sd["spoken_count"] == 0
            and sd["unverified_blocked_count"] >= 1
            and all(not s["spoken"] and s["kind"] == "dry_run_preview" for s in sd["segments"])
        )
        fake_ok = (
            sf is not None
            and sf["spoken_count"] == 0
            and sf["unverified_blocked_count"] >= 1
            and all(not s["spoken"] and s["kind"] == "dry_run_preview" for s in sf["segments"])
            and fake.speaker.backend.spoken_texts == []
            and fake.speaker.backend.calls == []
        )
        passed = bool(quiet_ok and dry_ok and fake_ok)
        return {
            "passed": passed,
            "quiet_default": bool(quiet_ok),
            "dry_run_spoken_count": sd["spoken_count"] if sd else None,
            "dry_run_unverified_blocked_count": sd["unverified_blocked_count"] if sd else None,
            "dry_run_audio_calls": 0,
            "fake_in_dry_run_spoken_count": sf["spoken_count"] if sf else None,
            "fake_in_dry_run_blocked_count": sf["unverified_blocked_count"] if sf else None,
            "fake_in_dry_run_backend_calls": list(fake.speaker.backend.calls),
        }
    finally:
        quiet.close()
        dry.close()
        fake.close()


def scenario_early_phrase() -> dict:
    world = DemoWorld(delay_s=0.12)
    session, world = live_session(world, speak="fake")
    try:
        r = session.handle_request("open Calculator and move it left")
        session.speaker.wait_idle(3.0)
        sm = r.speech or {}
        segs = sm.get("segments", [])
        early = [s for s in segs if s["kind"] == "verified_early"]
        final = [s for s in segs if s["kind"] == "verified_final"]
        first_audio = early[0]["first_audio_t0"] if early else None
        second_end = world.second_end_t0
        lead_ms = (
            round((second_end - first_audio) * 1000.0, 3)
            if first_audio is not None and second_end is not None
            else None
        )
        passed = bool(
            r.ok
            and len(r.nodes) == 2
            and early
            and early[0]["node_id"] == "open_calculator"
            and first_audio is not None
            and second_end is not None
            and first_audio < second_end
            and early[0]["verified_to_first_audio_ms"] is not None
            and early[0]["verified_to_first_audio_ms"] >= 0.0
            and final
        )
        return {
            "passed": passed,
            "segments": [{"kind": s["kind"], "text": s["text"], "spoken": s["spoken"]} for s in segs],
            "verified_to_first_audio_ms": sm.get("verified_to_first_audio_ms"),
            "early_segment_verified_to_first_audio_ms": early[0]["verified_to_first_audio_ms"] if early else None,
            "first_audio_lead_before_turn_end_ms": lead_ms,
            "node_2_end_t0": second_end,
            "first_audio_t0": first_audio,
            "timing_source": early[0]["first_audio_timing_source"] if early else None,
            "timing_note": "FakeSpeechBackend timer (simulated, offline); no OS speaker",
        }
    finally:
        session.close()


def scenario_refusal_confirmation() -> dict:
    session, world = live_session(speak="fake")
    try:
        r = session.handle_request("delete all my notes")
        session.speaker.wait_idle(2.0)
        sr = r.speech or {}
        refusal = [s for s in sr.get("segments", []) if s["kind"] == "refusal"]
        r2 = session.handle_request("click Nonexistent")
        session.speaker.wait_idle(2.0)
        sc = r2.speech or {}
        confirmation = [s for s in sc.get("segments", []) if s["kind"] == "confirmation"]
        passed = bool(
            not r.ok
            and not r2.ok
            and world.calls == []
            and refusal
            and "Blocked: destructive action requires confirmation." == refusal[0]["text"]
            and confirmation
            and "Confirm before continuing?" == confirmation[0]["text"]
        )
        return {
            "passed": passed,
            "refusal_text": refusal[0]["text"] if refusal else None,
            "confirmation_text": confirmation[0]["text"] if confirmation else None,
            "world_calls": len(world.calls),
            "refusal_spoken_count": sr.get("spoken_count"),
            "confirmation_spoken_count": sc.get("spoken_count"),
        }
    finally:
        session.close()


def scenario_sensitive_redaction() -> dict:
    policy = SpeechPolicy(mode="fake")
    controller = build_speech_controller(policy)
    try:
        sensitive_node = {
            "id": "open_password",
            "op": "open_app",
            "status": "ok",
            "ok": True,
            "verified": True,
            "effect": "launch_app:Password Vault",
            "key": "password",
        }
        type_node = {
            "id": "type_secret",
            "op": "type",
            "status": "ok",
            "ok": True,
            "verified": True,
            "effect": "keystroke:type:my-secret-42",
            "action": {"op": "type", "text": "my-secret-42"},
            "text": "my-secret-42",
        }
        clock = Clock(label="sensitive")
        controller.begin_turn("sensitive", epoch=0, dry_run=False, clock=clock)
        controller.on_node_verified(sensitive_node, verified_t0=time.perf_counter())
        controller.on_node_verified(type_node, verified_t0=time.perf_counter())
        turn = TurnReceipt(turn_id="sensitive", mode="live", ok=True, nodes=[sensitive_node, type_node])
        summary = controller.on_turn_complete(turn, verified_t0=time.perf_counter())
        controller.wait_idle(3.0)
        texts = [s["text"] for s in summary["segments"]]
        sensitive_detect, reasons = contains_sensitive_text("password hunter2, card 4111 1111 1111 1111")
        passed = bool(
            sensitive_detect
            and summary["sensitive_redacted_count"] >= 1
            and "Typed text." in texts
            and all("my-secret-42" not in t for t in texts)
            and all("Password Vault" not in t for t in texts)
            and "my-secret-42" not in json.dumps(summary)
            and "hunter2" not in json.dumps(summary)
        )
        return {
            "passed": passed,
            "spoken_texts": texts,
            "sensitive_redacted_count": summary["sensitive_redacted_count"],
            "typed_payload_echoed": any("my-secret-42" in t for t in texts),
            "detected_reasons_for_sample": reasons,
            "redacted_segment_reasons": [
                r for s in summary["segments"] if s["redacted"] for r in s["redaction_reasons"]
            ],
        }
    finally:
        controller.close()


def scenario_unverified_guard() -> dict:
    controller = build_speech_controller(SpeechPolicy(mode="fake"))
    try:
        failed = {
            "id": "failed_open",
            "op": "open_app",
            "status": "error",
            "ok": False,
            "verified": False,
            "effect": "launch_app:Calculator",
            "error": "Drift action failed",
        }
        speculative = {
            "id": "speculative_open",
            "op": "open_app",
            "status": "ok",
            "ok": True,
            "verified": False,
            "speculated": True,
            "effect": "launch_app:Calculator",
        }
        clock = Clock(label="unverified")
        controller.begin_turn("unverified", epoch=0, dry_run=False, clock=clock)
        controller.on_node_verified(failed, verified_t0=time.perf_counter())
        controller.on_node_verified(speculative, verified_t0=time.perf_counter())
        turn = TurnReceipt(turn_id="unverified", mode="live", ok=False, nodes=[failed, speculative])
        summary = controller.on_turn_complete(turn, verified_t0=time.perf_counter())
        controller.wait_idle(3.0)
        texts = [s["text"] for s in summary["segments"]]
        passed = bool(
            not is_verified_node(failed)
            and not is_verified_node(speculative)
            and summary["unverified_blocked_count"] >= 2
            and summary["spoken_count"] == 1
            and texts == ["Could not verify that action."]
            and not any("Opened" in t or "Done" in t for t in texts)
        )
        return {
            "passed": passed,
            "unverified_blocked_count": summary["unverified_blocked_count"],
            "spoken_texts": texts,
            "error_phrase_only": texts == ["Could not verify that action."],
        }
    finally:
        controller.close()


def scenario_barge_in_cutoff() -> dict:
    # (a) real VoicePipeline speech_start barge-in AFTER the turn finished
    # executing while FakeSpeechBackend was still speaking.
    session, world = live_session(speak="fake")
    barge = {"passed": False}
    try:
        session.speaker.backend.duration_ms = 1000.0
        prior = session.handle_request("open Calculator")
        wait_first_audio(session)
        stop_event = threading.Event()
        seen = []
        with tempfile.TemporaryDirectory(prefix="tide_demo_wav_") as td:
            wav = write_wav(os.path.join(td, "barge.wav"), tone_pcm(160) + silence_pcm(240))
            pipeline = VoicePipeline(
                session, InputFakeSpeechBackend(final_only_script("open Notes")), source_kind="fake_asr"
            )

            def on_event(ev):
                if ev.get("type") == "speech_start":
                    seen.append(ev)
                    stop_event.set()

            pipeline.on_event = on_event
            pipeline.process_audio(WavAudioSource(wav), stop_event=stop_event)
        session.speaker.wait_idle(2.0)
        seg = prior.speech["segments"][0] if prior.speech else {}
        barge = {
            "passed": bool(
                seen
                and seen[0].get("speech_barge_in")
                and seen[0].get("barge_in_stop_ms") is not None
                and seg.get("interrupted")
                and seg.get("stop_reason") == "barge_in"
                and not session.speaker.is_speaking()
            ),
            "speech_barge_in": bool(seen[0].get("speech_barge_in")) if seen else None,
            "barge_in_stop_ms": seen[0].get("barge_in_stop_ms") if seen else None,
            "segment_stop_reason": seg.get("stop_reason"),
            "after_turn_in_flight": None,
        }
    finally:
        session.close()

    # (b) a VoicePipeline final spoken cancel phrase stops an active utterance
    # with stop_reason="cancel_phrase".
    session2, world2 = live_session(speak="fake")
    cancel = {"passed": False}
    try:
        session2.speaker.backend.duration_ms = 1000.0
        prior2 = session2.handle_request("open Calculator")
        wait_first_audio(session2)
        pipeline2 = VoicePipeline(
            session2, InputFakeSpeechBackend(final_only_script("stop")), source_kind="fake_asr"
        )
        telemetry = EndpointTelemetry(source_kind="fake_asr")
        now = time.perf_counter()
        ev = {
            "endpoint_t0": now,
            "speech_start_t0": now - 0.1,
            "last_audible_t0": now - 0.05,
            "reason": "demo",
            "speech_ms": 100.0,
            "mode": "fixed",
        }
        receipt = pipeline2._finish_utterance(ev, {"uid": "demo-cancel", "telemetry": telemetry})
        session2.speaker.wait_idle(2.0)
        seg2 = prior2.speech["segments"][0] if prior2.speech else {}
        cancel = {
            "passed": bool(
                receipt is not None
                and receipt.cancelled
                and receipt.voice
                and receipt.voice.get("cancelled_by_voice")
                and seg2.get("interrupted")
                and seg2.get("stop_reason") == "cancel_phrase"
                and not session2.speaker.is_speaking()
            ),
            "stop_reason": seg2.get("stop_reason"),
            "barge_in_stop_ms": seg2.get("barge_in_stop_ms"),
            "cancel_receipt_voice_barge": bool(receipt and receipt.voice and receipt.voice.get("speech_barge_in")),
            "cancel_dispatch": 0,
        }
    finally:
        session2.close()

    return {"passed": bool(barge["passed"] and cancel["passed"]), "barge_in": barge, "spoken_cancel": cancel}


# ---------------------------------------------------------------------------
# Optional real local neural TTS (explicit opt-in; Phonon 31M / Kokoro-82M)
# ---------------------------------------------------------------------------


def _neural_available(info: dict, backend: str | None) -> bool:
    if backend == "phonon":
        return bool(info.get("phonon_available"))
    if backend == "kokoro":
        return bool(info.get("kokoro_mlx_available") or info.get("kokoro_onnx_available"))
    return False


def _wav_info(path: str | None) -> dict:
    if not path or not os.path.exists(path):
        return {"error": "no wav file"}
    try:
        with wave.open(path, "rb") as w:
            return {
                "channels": w.getnchannels(),
                "sample_width": w.getsampwidth(),
                "sample_rate": w.getframerate(),
                "frames": w.getnframes(),
                "audio_bytes": os.path.getsize(path),
            }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def run_neural(mode: str = "auto", wav_dir: str | None = None, live_audio: bool = False) -> dict:
    """Real local neural TTS (Phonon 31M via ptts, or Kokoro-82M), explicit opt-in.

    Default path is headless: PCM is written to a WAV under ``wav_dir`` with
    the stdlib ``wave`` module and no speaker is opened.  ``live_audio=True``
    opens ``sounddevice`` (audible) and interrupts after first audio to measure
    the barge-in cutoff.  Returns an honest skipped payload when the runtime is
    not installed; there is no macOS built-in TTS fallback.
    """
    info = speak_mod.probe()
    requested = mode
    if mode == "auto":
        resolved = info.get("recommended_backend")
        if not resolved:
            found = sorted(
                name
                for name in ("phonon", "kokoro")
                if _neural_available(info, name)
            )
            resolved = found[0] if found else None
    else:
        resolved = mode
    install_hint = (
        "pip install ptts sounddevice"
        if (resolved or requested) == "phonon"
        else 'pip install "kokoro-mlx[audio]" or pip install kokoro-onnx sounddevice'
    )
    if not _neural_available(info, resolved):
        return {
            "ok": False,
            "installed": False,
            "skipped": True,
            "requested": requested,
            "resolved": resolved,
            "phonon_available": bool(info.get("phonon_available")),
            "kokoro_mlx_available": bool(info.get("kokoro_mlx_available")),
            "kokoro_onnx_available": bool(info.get("kokoro_onnx_available")),
            "sounddevice_available": bool(info.get("sounddevice_available")),
            "install": install_hint,
            "note": (
                "No local neural TTS runtime is installed. Nothing was synthesized; "
                "macOS built-in speech synthesis is disallowed and is not a fallback."
            ),
        }
    if live_audio and not info.get("sounddevice_available"):
        return {
            "ok": False,
            "installed": True,
            "skipped": True,
            "requested": requested,
            "resolved": resolved,
            "install": "pip install sounddevice",
            "note": "--live-audio needs sounddevice; nothing was played.",
        }
    out_dir = None if live_audio else (wav_dir or "/tmp/tide_speak_fixtures")
    policy = SpeechPolicy(mode=resolved, wav_output_dir=out_dir)
    controller = build_speech_controller(policy)
    try:
        node = NodeReceipt(
            id="neural_demo",
            op="open_app",
            status="ok",
            ok=True,
            verified=True,
            key="calculator",
            effect="launch_app:Calculator",
        )
        clock = Clock(label="neural-demo")
        controller.begin_turn("neural-demo", epoch=0, dry_run=False, clock=clock)
        controller.on_node_verified(node, verified_t0=time.perf_counter(), clock=clock)
        summary = controller.on_turn_complete(
            TurnReceipt(turn_id="neural-demo", mode="live", ok=True, nodes=[node]),
            verified_t0=time.perf_counter(),
            clock=clock,
        )
        cutoff: dict = {"barge_in_stop_ms": None, "interrupted": False, "attempted": False}
        if live_audio:
            # Let the phrase start, then barge in mid-utterance.
            deadline = time.perf_counter() + 120.0
            while time.perf_counter() < deadline:
                if controller.is_speaking():
                    time.sleep(0.2)
                    break
                if not controller.is_speaking() and any(
                    s.get("first_audio_t0") for s in summary.get("segments", [])
                ):
                    break
                time.sleep(0.005)
            cutoff["attempted"] = bool(controller.is_speaking())
            stop_ms = controller.stop_now("barge_in")
            cutoff["barge_in_stop_ms"] = round(float(stop_ms), 3)
            controller.wait_idle(30.0)
            seg = (summary.get("segments") or [{}])[0]
            cutoff["interrupted"] = bool(seg.get("interrupted"))
        else:
            controller.wait_idle(300.0)
        controller.wait_idle(30.0)
        seg = (summary.get("segments") or [{}])[0]
        wav = _wav_info(seg.get("audio_path"))
        wav_ok = bool(
            wav.get("frames", 0) > 0 and wav.get("sample_rate") == 24000 and wav.get("channels") == 1
        )
        backend = controller.backend
        ok = bool(seg.get("spoken") and seg.get("first_audio_timing_source") == "pcm_first_frame")
        if not live_audio:
            ok = ok and wav_ok
        return {
            "ok": ok,
            "installed": True,
            "skipped": False,
            "requested": requested,
            "resolved": resolved,
            "live_audio": bool(live_audio),
            "text": seg.get("text"),
            "spoken": bool(seg.get("spoken")),
            "first_audio_timing_source": seg.get("first_audio_timing_source"),
            "verified_to_first_audio_ms": seg.get("verified_to_first_audio_ms"),
            "audio_path": seg.get("audio_path"),
            "wav": wav if not live_audio else None,
            "wav_ok": wav_ok if not live_audio else None,
            "barge_in": cutoff if live_audio else {"attempted": False},
            "backend": type(backend).__name__,
            "backend_error": getattr(backend, "last_error", None),
            "engine": getattr(backend, "engine", None),
            "timing_note": (
                "first_audio_t0 is stamped on the exact first non-empty 16-bit PCM frame "
                "written (pcm_first_frame)"
            ),
        }
    finally:
        controller.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------



def run_offline() -> dict:
    functions = {
        "quiet_default": scenario_quiet_default,
        "early_phrase": scenario_early_phrase,
        "refusal_confirmation": scenario_refusal_confirmation,
        "sensitive_redaction": scenario_sensitive_redaction,
        "unverified_guard": scenario_unverified_guard,
        "barge_in_cutoff": scenario_barge_in_cutoff,
    }
    results: dict = {}
    passed = True
    for name in SCENARIOS:
        try:
            info = functions[name]()
        except Exception as exc:  # demo must report, never silently pass
            info = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        results[name] = info
        ok = bool(info.get("passed"))
        passed = passed and ok
        print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(info, sort_keys=True))
    payload = {
        "all_passed": bool(passed),
        "scenarios": {name: bool(results[name].get("passed")) for name in SCENARIOS},
        "results": results,
        "mode": "offline_fake_stdlib",
        "audible_audio": False,
        "note": (
            "FakeSpeechBackend timings are simulated timers on this host; no OS speaker or "
            "microphone is used. Optional --neural uses real local neural TTS only."
        ),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="duplex_voice_demo.py",
        description="Tide Round 7 full-duplex local neural voice output demo (offline + quiet by default).",
    )
    parser.add_argument(
        "--neural",
        choices=["auto", "phonon", "kokoro"],
        default=None,
        help="use real local neural TTS (Phonon 31M via ptts or Kokoro-82M) instead of the offline fake",
    )
    parser.add_argument(
        "--wav-dir",
        default=None,
        help="headless WAV output directory for --neural (default /tmp/tide_speak_fixtures)",
    )
    parser.add_argument(
        "--live-audio",
        action="store_true",
        help="with --neural: play through sounddevice and measure barge-in cutoff (audible, explicit opt-in)",
    )
    args = parser.parse_args(argv)
    if args.neural is None:
        if args.wav_dir is not None or args.live_audio:
            parser.error("--wav-dir / --live-audio require --neural {auto,phonon,kokoro}")
        payload = run_offline()
        return 0 if payload["all_passed"] else 1
    info = run_neural(args.neural, wav_dir=args.wav_dir, live_audio=args.live_audio)
    skipped = bool(info.get("skipped"))
    payload = {
        "all_passed": None if skipped else bool(info.get("ok")),
        "skipped": skipped,
        "neural": info,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if skipped:
        return 0
    return 0 if info.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
