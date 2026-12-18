"""Deterministic stdlib tests for the Round 4 voice front-end (tide.voice).

No network, no PyObjC, no microphone, no Drift import: FakeSpeechBackend and
in-memory PCM16 WAV fixtures stand in for real speech.  Every number (timings,
partials, clocks) is produced by the real Tide code under test.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import wave
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tide  # noqa: E402
import tide.voice as voice_mod  # noqa: E402
from tide.drift_engine import CallResult, DriftCall, DriftEngine  # noqa: E402
from tide.ledger import Ledger  # noqa: E402
from tide.live import LiveSession, TurnReceipt, _sim_session  # noqa: E402
from tide.protocol import RECEIPT_SCHEMA, PLAN_SCHEMA, state_digest  # noqa: E402
from tide.schedule import CancelEpoch  # noqa: E402
from tide.stream import StreamIntentBuffer, TranscriptChunk  # noqa: E402
from tide.timeline import PHASES  # noqa: E402
from tide.voice import (  # noqa: E402
    AudioChunk,
    DriftSpeechBackend,
    EndpointDetector,
    EndpointTelemetry,
    EnergyVAD,
    FakeSpeechBackend,
    MicAudioSource,
    VoicePipeline,
    WavAudioSource,
    is_actionable_plan,
    is_cancel_utterance,
    pcm16_rms,
)

RATE = 16000


# ---------------------------------------------------------------------------
# PCM / WAV / session helpers
# ---------------------------------------------------------------------------


def tone_pcm(ms: float, amp: float = 0.1, freq: float = 220.0, rate: int = RATE) -> bytes:
    n = int(rate * ms / 1000.0)
    return b"".join(
        struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * freq * i / rate))) for i in range(n)
    )


def silence_pcm(ms: float, rate: int = RATE) -> bytes:
    return b"\x00" * (int(rate * ms / 1000.0) * 2)


def write_wav(path, pcm: bytes, *, rate: int = RATE, channels: int = 1, width: int = 2):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(pcm)
    return str(path)


def chunks_from_pcm(pcm: bytes, *, base: float = 100.0, frame_ms: int = 20, rate: int = RATE):
    step = int(rate * frame_ms / 1000.0) * 2
    out = []
    for i in range(0, len(pcm), step):
        samples = i // 2
        out.append(
            AudioChunk(
                t_ms=int(samples * 1000.0 / rate),
                pcm16=pcm[i : i + step],
                monotonic_t=base + samples / float(rate),
            )
        )
    return out


def make_wav_fixture(td, name: str, pcm: bytes) -> str:
    return write_wav(os.path.join(td, name), pcm)


def sim_session():
    ns = argparse.Namespace(live=False, allow_destructive=False, source=None, observe=False)
    return _sim_session(ns)


def make_state(elements=None, *, app="notes", tick=0, text="", placement="center"):
    if elements is None:
        elements = [
            {"id": "e1", "role": "textbox", "label": "Note", "enabled": True, "secure": False},
            {"id": "e2", "role": "button", "label": "Save", "enabled": True},
        ]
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
        "elements": copy.deepcopy(elements),
        "windows": [{"id": "w0", "app": app, "title": app, "bounds": [0, 0, 100, 100], "focused": True}],
        "history": [],
        "text": text,
        "placement": placement,
        "tick": tick,
    }


class FakeWorld:
    """Mutable state + a Drift-like transport (same shape as tests/test_live.py)."""

    def __init__(self, delay_s: float = 0.0):
        self.box = {"app": "notes", "tick": 0, "text": "", "placement": "center"}
        self.calls = []
        self.delay_s = delay_s

    def snapshot(self):
        b = self.box
        return make_state(
            app=b["app"], tick=b["tick"], text=b["text"], placement=b["placement"]
        )

    def run(self, calls):
        self.calls.extend(calls)
        if self.delay_s:
            time.sleep(self.delay_s)
        for c in calls:
            t = c.target
            if c.action_type in ("launch_app", "focus_app"):
                if t != self.box["app"]:
                    self.box["app"], self.box["tick"] = t, self.box["tick"] + 1
            elif c.action_type == "window_mgmt":
                if t != self.box["placement"]:
                    self.box["placement"], self.box["tick"] = t, self.box["tick"] + 1
            elif c.action_type == "keystroke" and t.startswith("type:"):
                self.box["text"] += t[5:]
                self.box["tick"] += 1
            elif c.action_type == "keystroke" and t == "undo":
                self.box["text"] = self.box["text"][:-1]
                self.box["tick"] += 1
            else:
                self.box["tick"] += 1
        return [CallResult(True, "did " + c.action_type) for c in calls]

    def close(self):
        pass


def live_session(*, live=True, world=None):
    world = world if world is not None else FakeWorld()
    ledger = Ledger()
    ledger.ingest_snapshot(world.snapshot(), source="test", what="baseline", cause="external")
    engine = DriftEngine(live=live, transport=world, state_fn=world.snapshot)
    session = LiveSession(ledger=ledger, engine=engine, live=live)
    return session, ledger, world


def run_pipeline(session, pcm, script, *, source_kind="fake_asr", adaptive=False, **kw):
    """Run one synthetic WAV's worth of PCM through VoicePipeline."""
    td = tempfile.mkdtemp()
    path = write_wav(os.path.join(td, "utterance.wav"), pcm)
    endpointer = EndpointDetector(adaptive=adaptive, **kw)
    pipeline = VoicePipeline(
        session, FakeSpeechBackend(script), endpointer=endpointer, source_kind=source_kind
    )
    receipts = pipeline.process_audio(WavAudioSource(path))
    return pipeline, receipts


def final_only_script(text: str, conf: float = 0.97):
    return [{"partials": [], "final": (text, conf)}]


# ---------------------------------------------------------------------------
# 1. WAV & PCM primitives
# ---------------------------------------------------------------------------


class PcmAndWavTests(unittest.TestCase):
    def test_pcm16_rms_silence_vs_tone(self):
        self.assertEqual(pcm16_rms(b"\x00\x00" * 100), 0.0)
        self.assertEqual(pcm16_rms(b""), 0.0)
        half = struct.pack("<h", 16384) * 10
        self.assertAlmostEqual(pcm16_rms(half), 0.5, places=4)
        self.assertGreater(pcm16_rms(tone_pcm(20)), 0.01)
        self.assertLessEqual(pcm16_rms(struct.pack("<h", -32768) * 4), 1.0)

    def test_wav_source_roundtrip_16k_mono(self):
        pcm = tone_pcm(60) + silence_pcm(40)
        with tempfile.TemporaryDirectory() as td:
            path = write_wav(os.path.join(td, "a.wav"), pcm)
            src = WavAudioSource(path)
            self.assertEqual((src.sample_rate, src.channels), (16000, 1))
            self.assertEqual(src.total_frames, len(pcm) // 2)
            chunks = list(src)
            self.assertEqual(b"".join(c.pcm16 for c in chunks), pcm)
            self.assertTrue(all(c.sample_rate == 16000 and c.channels == 1 for c in chunks))
            self.assertEqual([c.t_ms for c in chunks[:3]], [0, 20, 40])
            self.assertEqual(chunks[-1].t_ms, 80)
            self.assertAlmostEqual(chunks[1].monotonic_t - chunks[0].monotonic_t, 0.02, places=6)
            self.assertTrue(all(c.monotonic_t is not None for c in chunks))

    def test_wav_rejects_wrong_sample_rate(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_wav(os.path.join(td, "b.wav"), tone_pcm(20), rate=8000)
            with self.assertRaises(ValueError) as cm:
                WavAudioSource(path)
            self.assertIn("16000", str(cm.exception))

    def test_wav_rejects_stereo(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_wav(os.path.join(td, "c.wav"), tone_pcm(20) * 2, channels=2)
            with self.assertRaises(ValueError) as cm:
                WavAudioSource(path)
            self.assertIn("mono", str(cm.exception))

    def test_wav_rejects_wrong_bit_depth(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "d.wav")
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(1)
                w.setframerate(RATE)
                w.writeframes(b"\x80" * 320)
            with self.assertRaises(ValueError) as cm:
                WavAudioSource(path)
            self.assertIn("16-bit", str(cm.exception))

    def test_wav_realtime_paces_with_mocked_sleep(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_wav(os.path.join(td, "e.wav"), tone_pcm(100))
            with mock.patch("tide.voice.time.sleep") as sleep:
                chunks = list(WavAudioSource(path, realtime=True, speed=2.0))
        self.assertEqual(len(chunks), 5)
        self.assertEqual(sleep.call_count, len(chunks) - 1)
        sleep.assert_any_call(0.02 / 2.0)


# ---------------------------------------------------------------------------
# 2. VAD & endpointing
# ---------------------------------------------------------------------------


class VadAndEndpointTests(unittest.TestCase):
    def test_energy_vad_classifies_tone_and_silence_with_hangover(self):
        vad = EnergyVAD(threshold=0.015, hangover_frames=2)
        self.assertTrue(vad.is_speech(AudioChunk(0, tone_pcm(20))))
        self.assertTrue(vad.is_speech(AudioChunk(20, silence_pcm(20))))
        self.assertTrue(vad.is_speech(AudioChunk(40, silence_pcm(20))))
        self.assertFalse(vad.is_speech(AudioChunk(60, silence_pcm(20))))
        vad.reset()
        self.assertFalse(vad.is_speech(AudioChunk(80, silence_pcm(20))))

    def test_endpoint_detector_records_exact_anchors(self):
        det = EndpointDetector(EnergyVAD(hangover_frames=0), fixed_tail_ms=200.0)
        pcm = silence_pcm(60) + tone_pcm(140) + silence_pcm(300)
        events = [ev for c in chunks_from_pcm(pcm, base=10.0) for ev in det.feed(c)]
        kinds = [e["type"] for e in events]
        self.assertEqual(kinds[0], "speech_start")
        self.assertEqual(events[0]["t0"], 10.06)
        endpoint = next(e for e in events if e["type"] == "endpoint")
        self.assertEqual(endpoint["speech_start_t0"], 10.06)
        self.assertEqual(endpoint["last_audible_t0"], 10.18)
        self.assertEqual(det.speech_start_t0, 10.06)
        self.assertEqual(det.last_audible_t0, 10.18)

    def test_fixed_tail_commits_at_200ms(self):
        det = EndpointDetector(EnergyVAD(hangover_frames=0), fixed_tail_ms=200.0)
        pcm = tone_pcm(200) + silence_pcm(400)
        events = [ev for c in chunks_from_pcm(pcm) for ev in det.feed(c)]
        endpoint = next(e for e in events if e["type"] == "endpoint")
        self.assertEqual(endpoint["mode"], "fixed")
        self.assertEqual(endpoint["reason"], "quiet")
        self.assertGreaterEqual(endpoint["quiet_tail_ms"], 200.0)
        self.assertLess(endpoint["quiet_tail_ms"], 220.0)

    def test_adaptive_tail_commits_earlier_with_stable_confident_actionable(self):
        det = EndpointDetector(EnergyVAD(hangover_frames=0), adaptive=True)
        chunks = chunks_from_pcm(tone_pcm(400) + silence_pcm(400))
        events = []
        for i, c in enumerate(chunks):
            if i == 5:
                det.update_hypothesis(2, 0.95, True)
            events.extend(det.feed(c))
        endpoint = next(e for e in events if e["type"] == "endpoint")
        self.assertEqual(endpoint["mode"], "adaptive")
        self.assertLessEqual(endpoint["quiet_tail_ms"], 120.0)
        self.assertEqual(endpoint["quiet_tail_ms"], 100.0)

    def test_adaptive_falls_back_when_unstable_low_conf_ask_or_off(self):
        cases = [
            dict(adaptive=True, stable=1, conf=0.95, actionable=True),
            dict(adaptive=True, stable=2, conf=0.5, actionable=True),
            dict(adaptive=True, stable=2, conf=0.95, actionable=False),
            dict(adaptive=False, stable=2, conf=0.95, actionable=True),
        ]
        for case in cases:
            with self.subTest(**case):
                det = EndpointDetector(
                    EnergyVAD(hangover_frames=0), adaptive=case["adaptive"]
                )
                chunks = chunks_from_pcm(tone_pcm(400) + silence_pcm(400))
                events = []
                for i, c in enumerate(chunks):
                    if i == 5:
                        det.update_hypothesis(case["stable"], case["conf"], case["actionable"])
                    events.extend(det.feed(c))
                endpoint = next(e for e in events if e["type"] == "endpoint")
                self.assertEqual(endpoint["mode"], "fixed")
                self.assertEqual(endpoint["quiet_tail_ms"], 200.0)

    def test_brief_mid_utterance_pause_does_not_clip(self):
        det = EndpointDetector(EnergyVAD(hangover_frames=0), fixed_tail_ms=200.0)
        pcm = tone_pcm(300) + silence_pcm(80) + tone_pcm(200) + silence_pcm(300)
        events = [ev for c in chunks_from_pcm(pcm) for ev in det.feed(c)]
        endpoints = [e for e in events if e["type"] == "endpoint"]
        self.assertEqual(len(endpoints), 1)
        self.assertGreaterEqual(endpoints[0]["speech_ms"], 480.0)
        self.assertGreaterEqual(endpoints[0]["quiet_tail_ms"], 200.0)

    def test_short_blip_is_dropped_without_endpoint(self):
        det = EndpointDetector(EnergyVAD(hangover_frames=0), min_speech_ms=120.0)
        pcm = tone_pcm(40) + silence_pcm(400)
        events = [ev for c in chunks_from_pcm(pcm) for ev in det.feed(c)]
        self.assertTrue(any(e["type"] == "dropped" for e in events))
        self.assertFalse(any(e["type"] == "endpoint" for e in events))
        self.assertEqual(det.state, EndpointDetector.IDLE)

    def test_max_utterance_cap_commits_mid_speech(self):
        det = EndpointDetector(
            EnergyVAD(hangover_frames=0), min_speech_ms=60.0, max_utterance_ms=200.0
        )
        events = [ev for c in chunks_from_pcm(tone_pcm(400)) for ev in det.feed(c)]
        endpoint = next(e for e in events if e["type"] == "endpoint")
        self.assertEqual(endpoint["reason"], "max_utterance")
        self.assertGreaterEqual(endpoint["speech_ms"], 200.0)

    def test_flush_commits_an_in_progress_utterance(self):
        det = EndpointDetector(EnergyVAD(hangover_frames=0))
        for c in chunks_from_pcm(tone_pcm(200)):
            det.feed(c)
        self.assertEqual(det.state, EndpointDetector.SPEAKING)
        events = det.flush()
        self.assertEqual([e["type"] for e in events], ["endpoint"])
        self.assertEqual(events[0]["reason"], "flush")
        self.assertEqual(det.flush(), [])

    def test_effective_tail_helper_requires_all_three_conditions(self):
        det = EndpointDetector(adaptive=True)
        self.assertEqual(det.effective_tail_ms(), 200.0)
        det.update_hypothesis(2, 0.9, True)
        self.assertEqual(det.effective_tail_ms(), 100.0)
        det.update_hypothesis(2, 0.9, False)
        self.assertEqual(det.effective_tail_ms(), 200.0)

    def test_actionable_plan_helper(self):
        good = {"schema": PLAN_SCHEMA, "nodes": [{"id": "a", "action": {"op": "open_app", "app": "x"}, "deps": []}]}
        ask = {"schema": PLAN_SCHEMA, "nodes": [{"id": "ask", "action": {"op": "ask", "question": "?"}, "deps": []}]}
        self.assertTrue(is_actionable_plan(good))
        self.assertFalse(is_actionable_plan(ask))
        self.assertFalse(is_actionable_plan(None))
        self.assertFalse(is_actionable_plan({"schema": PLAN_SCHEMA, "nodes": []}))


# ---------------------------------------------------------------------------
# 3. StreamIntentBuffer hooks (Round 4 additive API)
# ---------------------------------------------------------------------------


class StreamHookTests(unittest.TestCase):
    def test_transcript_chunk_speech_end_roundtrip_is_optional(self):
        c = TranscriptChunk(10, "open Calculator", True, "u1", 0.9)
        self.assertNotIn("speech_end_t0", c.to_dict())
        self.assertEqual(TranscriptChunk.from_dict(c.to_dict()), c)
        c2 = TranscriptChunk(10, "open Calculator", True, "u1", 0.9, speech_end_t0=12.5)
        self.assertEqual(c2.to_dict()["speech_end_t0"], 12.5)
        self.assertEqual(TranscriptChunk.from_dict(c2.to_dict()), c2)

    def test_final_uses_explicit_external_anchor(self):
        buf = StreamIntentBuffer(clock=lambda: 999.0)
        res = buf.feed(
            TranscriptChunk(10, "open Calculator", True, "u1"),
            {"app": "notes"},
            plan_fn=lambda t, s: ({"nodes": []}, "l0"),
            end_of_speech_t0=42.0,
        )
        self.assertEqual(res["end_of_speech_t0"], 42.0)

    def test_final_falls_back_to_chunk_anchor_then_clock(self):
        buf = StreamIntentBuffer(clock=lambda: 999.0)
        res = buf.feed(
            TranscriptChunk(10, "open Calculator", True, "u1", speech_end_t0=43.5),
            {},
            plan_fn=lambda t, s: None,
        )
        self.assertEqual(res["end_of_speech_t0"], 43.5)
        buf2 = StreamIntentBuffer(clock=lambda: 777.0)
        res2 = buf2.feed(TranscriptChunk(10, "x", True, "u2"), {}, plan_fn=lambda t, s: None)
        self.assertEqual(res2["end_of_speech_t0"], 777.0)

    def test_stable_partials_counts_consecutive_identical_hypotheses(self):
        buf = StreamIntentBuffer(clock=lambda: 1.0)
        state = {}
        plan = {"schema": PLAN_SCHEMA, "nodes": [{"id": "n", "action": {"op": "open_app", "app": "x"}, "deps": []}]}
        res1 = buf.feed(TranscriptChunk(0, "open", False, "u1"), state, plan_fn=lambda t, s: (plan, "l0"))
        res2 = buf.feed(TranscriptChunk(20, "open", False, "u1"), state, plan_fn=lambda t, s: (plan, "l0"))
        res3 = buf.feed(TranscriptChunk(40, "open", False, "u1"), state, plan_fn=lambda t, s: (plan, "l0"))
        self.assertEqual([res1["stable_partials"], res2["stable_partials"], res3["stable_partials"]], [1, 2, 3])
        # a different hypothesis resets the consecutive count
        res4 = buf.feed(
            TranscriptChunk(60, "open Calculator", False, "u1"), state,
            plan_fn=lambda t, s: ({"schema": PLAN_SCHEMA, "nodes": [{"id": "n2", "action": {"op": "open_app", "app": "Calculator"}, "deps": []}]}, "l0"),
        )
        self.assertEqual(res4["stable_partials"], 1)

    def test_partials_are_read_only_hypotheses_with_infer_ms(self):
        buf = StreamIntentBuffer()
        calls = []
        plan = {"schema": PLAN_SCHEMA, "nodes": [{"id": "n", "action": {"op": "open_app", "app": "Calculator"}, "deps": []}]}
        res = buf.feed(TranscriptChunk(0, "open Calc", False, "u1"), {}, plan_fn=lambda t, s: (calls.append(t) or plan, "l0"))
        self.assertEqual(res["kind"], "partial")
        self.assertEqual(res["hypothesis_plan"], plan)
        self.assertEqual(res["source"], "l0")
        self.assertGreaterEqual(res["infer_ms"], 0.0)
        self.assertEqual(calls, ["open Calc"])
        self.assertEqual(buf.partials_seen("u1"), 1)

    def test_on_speech_start_noop_without_in_flight(self):
        buf = StreamIntentBuffer()
        epoch = CancelEpoch()
        self.assertFalse(buf.on_speech_start(epoch))
        self.assertEqual(epoch.epoch, 0)

    def test_on_speech_start_bumps_and_clears_in_flight(self):
        buf = StreamIntentBuffer()
        epoch = CancelEpoch()
        buf.mark_in_flight("u1")
        buf.feed(TranscriptChunk(0, "open", False, "u1"), {}, plan_fn=lambda t, s: None)
        self.assertTrue(buf.on_speech_start(epoch))
        self.assertEqual(epoch.epoch, 1)
        self.assertIsNone(buf.in_flight)
        self.assertIsNone(buf.last_hypothesis)
        self.assertFalse(buf.on_speech_start(epoch))
        self.assertEqual(epoch.epoch, 1)

    def test_final_barge_in_still_bumps_epoch_for_other_utterance(self):
        buf = StreamIntentBuffer()
        epoch = CancelEpoch()
        buf.mark_in_flight("u1")
        res = buf.feed(TranscriptChunk(5, "undo", True, "u2"), {}, plan_fn=lambda t, s: None, cancel_epoch=epoch)
        self.assertTrue(res.get("barge_in"))
        self.assertEqual(epoch.epoch, 1)


# ---------------------------------------------------------------------------
# 4. Safety: destructive refusal, cancel phrases, barge-in
# ---------------------------------------------------------------------------


class CancelPhraseTests(unittest.TestCase):
    def test_cancel_phrases_exact_match_only(self):
        for text in ("stop", "Stop.", "CANCEL!", "never mind", "Nevermind.", "stop that", "abort"):
            self.assertTrue(is_cancel_utterance(text), text)
        for text in ('type "stop"', "open StopWatch", "stop the music", "please stop", "", "stopp"):
            self.assertFalse(is_cancel_utterance(text), text)


class SafetyTests(unittest.TestCase):
    def test_spoken_destructive_commands_refused_zero_drift_calls(self):
        for text in ("delete all my notes", "send the email"):
            with self.subTest(text=text):
                session, ledger, world = live_session()
                rev_before = ledger.rev
                pipeline, receipts = run_pipeline(
                    session, tone_pcm(300) + silence_pcm(400), final_only_script(text)
                )
                self.assertEqual(len(receipts), 1)
                r = receipts[0]
                self.assertFalse(r.ok)
                self.assertTrue(r.refusals)
                self.assertEqual(world.calls, [])
                self.assertEqual(ledger.rev, rev_before)
                self.assertEqual(sum(len(n.drift_calls) for n in r.nodes), 0)
                self.assertEqual(r.voice["source_kind"], "fake_asr")

    def test_spoken_cancel_phrase_bumps_epoch_with_zero_drift_calls(self):
        for phrase in ("stop", "cancel", "never mind"):
            with self.subTest(phrase=phrase):
                session, ledger, world = live_session()
                epoch_before = session.cancel_epoch.epoch
                rev_before = ledger.rev
                pipeline, receipts = run_pipeline(
                    session, tone_pcm(300) + silence_pcm(400), final_only_script(phrase)
                )
                self.assertEqual(len(receipts), 1)
                r = receipts[0]
                self.assertTrue(r.cancelled)
                self.assertFalse(r.ok)
                self.assertEqual(r.planner_source, "voice_cancel")
                self.assertTrue(r.voice["cancelled_by_voice"])
                self.assertEqual(r.voice["source_kind"], "fake_asr")
                self.assertEqual(r.nodes, [])
                self.assertEqual(world.calls, [])
                self.assertEqual(ledger.rev, rev_before)
                self.assertEqual(session.cancel_epoch.epoch, epoch_before + 1)

    def test_partial_cancel_high_conf_interrupts_an_in_flight_turn(self):
        session, ledger, world = live_session()
        epoch_before = session.cancel_epoch.epoch

        def on_event(ev):
            # After speech_start's own barge-in check, simulate a turn in flight.
            if ev.get("type") == "speech_start":
                session.buffer.mark_in_flight("prior-turn")

        script = [{"partials": [(100, "stop", 0.95)], "final": ("stop", 0.97)}]
        pipeline = VoicePipeline(
            session, FakeSpeechBackend(script), source_kind="fake_asr", on_event=on_event
        )
        pcm = tone_pcm(400) + silence_pcm(400)
        with tempfile.TemporaryDirectory() as td:
            path = write_wav(os.path.join(td, "cancel.wav"), pcm)
            pipeline.process_audio(WavAudioSource(path))
        self.assertTrue(any(e["type"] == "voice_cancel_partial" for e in pipeline.events))
        self.assertGreaterEqual(session.cancel_epoch.epoch, epoch_before + 1)
        self.assertEqual(world.calls, [])

    def test_mid_flight_speech_start_barge_in_cancels_remaining_nodes(self):
        session, ledger, world = live_session(world=FakeWorld(delay_s=0.25))
        box = {}

        # handle_request itself does not set in_flight; handle_chunk does.  Drive
        # a real two-node plan through handle_chunk in a background thread; the
        # fake transport sleeps, so the turn is in flight while new audio arrives.
        thread = threading.Thread(target=lambda: box.setdefault("r", session.handle_chunk(
            TranscriptChunk(0, "open Calculator and move it left", True, "u1"))))
        thread.start()
        deadline = time.time() + 3.0
        # wait until the first node has actually been dispatched and is in flight
        while time.time() < deadline and (
            session.buffer.in_flight is None or not world.calls
        ):
            time.sleep(0.005)
        self.assertIsNotNone(session.buffer.in_flight, "turn never went in flight")
        self.assertTrue(world.calls, "first node never dispatched")

        stop = threading.Event()

        def on_event(ev):
            if ev.get("type") == "speech_start" and ev.get("barge_in"):
                stop.set()

        pipeline = VoicePipeline(
            session, FakeSpeechBackend(final_only_script("open Notes")),
            source_kind="fake_asr", on_event=on_event,
        )
        with tempfile.TemporaryDirectory() as td:
            path = write_wav(os.path.join(td, "barge.wav"), tone_pcm(200) + silence_pcm(200))
            pipeline.process_audio(WavAudioSource(path), stop_event=stop)
        thread.join(timeout=5.0)
        self.assertFalse(thread.is_alive(), "in-flight turn did not finish")
        receipt = box.get("r")
        self.assertIsInstance(receipt, TurnReceipt)
        self.assertTrue(receipt.cancelled)
        statuses = [n.status for n in receipt.nodes]
        self.assertEqual(statuses[0], "ok")
        self.assertIn("cancelled", statuses[1:])
        self.assertGreaterEqual(session.cancel_epoch.epoch, 1)
        self.assertTrue(any(e["type"] == "speech_start" and e.get("barge_in") for e in pipeline.events))
        # w2/w3 never dispatched: only the first node's call happened.
        self.assertEqual(len(world.calls), 1)


# ---------------------------------------------------------------------------
# 5. End-to-end VoicePipeline + LiveSession
# ---------------------------------------------------------------------------


class VoicePipelineTests(unittest.TestCase):
    def test_dry_run_default_previews_would_be_calls_and_keeps_rev(self):
        session = sim_session()
        rev_before = session.ledger.rev
        script = [
            {
                "partials": [(200, "open", 0.6), (400, "open Calculator", 0.95), (600, "open Calculator", 0.95)],
                "final": ("open Calculator", 0.97),
            }
        ]
        pipeline, receipts = run_pipeline(session, tone_pcm(800) + silence_pcm(400), script)
        self.assertEqual(len(receipts), 1)
        r = receipts[0]
        self.assertEqual(r.mode, "dry-run")
        self.assertTrue(r.ok)
        self.assertEqual(r.planner_source, "l0")
        self.assertFalse(r.nodes[0].verified)
        self.assertEqual(r.nodes[0].status, "dry_run")
        self.assertEqual(r.nodes[0].drift_calls[0]["action_type"], "launch_app")
        self.assertEqual(r.nodes[0].drift_calls[0]["target"], "Calculator")
        self.assertEqual(session.ledger.rev, rev_before)
        self.assertEqual(r.partials_seen, 3)

    def test_voice_telemetry_fields_and_six_clocks(self):
        session = sim_session()
        script = [
            {"partials": [(200, "open", 0.6), (400, "open Calculator", 0.95), (600, "open Calculator", 0.95)],
             "final": ("open Calculator", 0.97)}
        ]
        pipeline, receipts = run_pipeline(
            session, tone_pcm(800) + silence_pcm(400), script, adaptive=True, source_kind="synth_speech"
        )
        r = receipts[0]
        voice = r.voice
        self.assertEqual(
            set(voice),
            {
                "source_kind", "endpoint_mode", "speech_start_t0", "last_audible_t0",
                "endpoint_t0", "asr_final_t0", "quiet_tail_ms", "asr_final_ms",
                "partials_emitted", "stable_partials", "barge_in", "cancelled_by_voice",
            },
        )
        self.assertEqual(voice["source_kind"], "synth_speech")
        self.assertEqual(voice["endpoint_mode"], "adaptive")
        self.assertEqual(voice["quiet_tail_ms"], 100.0)
        self.assertEqual(voice["partials_emitted"], 3)
        self.assertEqual(voice["stable_partials"], 2)
        self.assertFalse(voice["barge_in"])
        self.assertFalse(voice["cancelled_by_voice"])
        self.assertGreaterEqual(voice["asr_final_ms"], 0.0)
        self.assertGreater(voice["asr_final_t0"], voice["endpoint_t0"] - 0.001)
        self.assertEqual(r.partials_seen, 3)
        eot = r.end_of_speech_to_first_effect_ms
        self.assertIsNotNone(eot)
        self.assertGreaterEqual(eot, 0.0)
        # anchored to last_audible_t0: includes the quiet tail + ASR finalize
        self.assertGreaterEqual(eot + 0.5, voice["quiet_tail_ms"])
        self.assertLess(eot, voice["quiet_tail_ms"] + voice["asr_final_ms"] + 500.0)
        phases = r.clock["summary"]["phases_ms"]
        for phase in PHASES:
            self.assertIn(phase, phases, phase)

    def test_fixed_endpoint_uses_200ms_and_adaptive_uses_100ms(self):
        for adaptive, expected in ((False, 200.0), (True, 100.0)):
            with self.subTest(adaptive=adaptive):
                session = sim_session()
                script = [
                    {"partials": [(200, "open", 0.6), (400, "open Calculator", 0.95), (600, "open Calculator", 0.95)],
                     "final": ("open Calculator", 0.97)}
                ]
                pipeline, receipts = run_pipeline(
                    session, tone_pcm(800) + silence_pcm(400), script, adaptive=adaptive
                )
                self.assertEqual(receipts[0].voice["quiet_tail_ms"], expected)
                self.assertEqual(
                    receipts[0].voice["endpoint_mode"], "adaptive" if adaptive else "fixed"
                )

    def test_live_fake_transport_verifies_readback_rev_cause_and_undo(self):
        session, ledger, world = live_session()
        rev_before = ledger.rev
        script = [
            {"partials": [(100, "type", 0.7), (200, "type hello", 0.95), (300, "type hello", 0.95)],
             "final": ("type hello", 0.97)}
        ]
        pipeline, receipts = run_pipeline(session, tone_pcm(500) + silence_pcm(400), script)
        self.assertEqual(len(receipts), 1)
        r = receipts[0]
        self.assertTrue(r.ok, [n.to_dict() for n in r.nodes])
        self.assertEqual(r.mode, "live")
        self.assertTrue(r.nodes[0].verified)
        self.assertEqual(r.nodes[0].status, "ok")
        self.assertEqual(world.box["text"], "hello")
        self.assertEqual(ledger.rev, rev_before + 1)
        self.assertEqual(ledger.events(0)[-1]["cause"], "action:type")
        self.assertEqual(r.rev_after, ledger.rev)
        self.assertEqual(session.undo_stack, ["type"])
        self.assertIsNotNone(r.voice)
        self.assertEqual(r.voice["source_kind"], "fake_asr")
        # trace export: receipt rows carry the additive voice object
        with tempfile.TemporaryDirectory() as td:
            trace = pathlib.Path(td) / "traces.jsonl"
            n = session.export_traces(trace)
            rows = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertEqual(n, len(rows))
            receipt_rows = [row for row in rows if row["kind"] == "receipt"]
            self.assertEqual(receipt_rows[0]["schema"], RECEIPT_SCHEMA)
            self.assertEqual(receipt_rows[0]["voice"]["source_kind"], "fake_asr")
        u = session.undo_last()
        self.assertIsNotNone(u)
        self.assertTrue(u.ok, [n.to_dict() for n in u.nodes])
        self.assertEqual(world.box["text"], "hell")
        self.assertEqual(session.undo_stack, [])

    def test_receipt_without_voice_still_serializes_without_key(self):
        session, ledger, world = live_session()
        r = session.handle_request("undo")
        d = r.to_dict()
        self.assertNotIn("voice", d)
        self.assertEqual(d["schema"], RECEIPT_SCHEMA)

    def test_handle_chunk_forwards_voice_meta_and_speech_end_anchor(self):
        session, ledger, world = live_session()
        c = TranscriptChunk(0, "type hi", True, "u1", 0.9, speech_end_t0=time.perf_counter() - 0.05)
        r = session.handle_chunk(c, voice_meta={"source_kind": "fake_asr", "quiet_tail_ms": 200.0})
        self.assertIsInstance(r, TurnReceipt)
        self.assertEqual(r.voice, {"source_kind": "fake_asr", "quiet_tail_ms": 200.0})
        self.assertIsNotNone(r.end_of_speech_to_first_effect_ms)
        self.assertGreaterEqual(r.end_of_speech_to_first_effect_ms, 40.0)

    def test_empty_final_is_skipped_cleanly(self):
        session, ledger, world = live_session()
        rev_before = ledger.rev
        pipeline, receipts = run_pipeline(session, tone_pcm(300) + silence_pcm(400), final_only_script(""))
        self.assertEqual(receipts, [])
        self.assertEqual(session.receipts, [])
        self.assertEqual(session._turn_no, 0)
        self.assertEqual(ledger.rev, rev_before)
        self.assertEqual(world.calls, [])
        self.assertTrue(any(e["type"] == "empty_final" for e in pipeline.events))

    def test_two_utterances_in_one_wav_get_distinct_ids_and_partials(self):
        session = sim_session()
        script = [
            {"partials": [(100, "open Calculator", 0.95), (200, "open Calculator", 0.95)],
             "final": ("open Calculator", 0.97)},
            {"partials": [(100, "scroll down", 0.95), (200, "scroll down", 0.95)],
             "final": ("scroll down", 0.97)},
        ]
        pcm = tone_pcm(400) + silence_pcm(400) + tone_pcm(400) + silence_pcm(400)
        pipeline, receipts = run_pipeline(session, pcm, script)
        self.assertEqual(len(receipts), 2)
        self.assertEqual([r.utterance for r in receipts], ["open Calculator", "scroll down"])
        self.assertEqual([r.partials_seen for r in receipts], [2, 2])
        starts = [e for e in pipeline.events if e["type"] == "speech_start"]
        self.assertEqual([e["utterance_id"] for e in starts], ["voice-0001", "voice-0002"])
        self.assertEqual(session._turn_no, 2)

    def test_pipeline_events_are_json_serializable_and_ordered(self):
        session = sim_session()
        script = [
            {"partials": [(100, "open Calculator", 0.95), (200, "open Calculator", 0.95)],
             "final": ("open Calculator", 0.97)}
        ]
        pipeline, receipts = run_pipeline(session, tone_pcm(400) + silence_pcm(400), script)
        kinds = [e["type"] for e in pipeline.events]
        self.assertEqual(kinds[0], "speech_start")
        self.assertIn("partial", kinds)
        self.assertIn("endpoint", kinds)
        self.assertEqual(kinds[-1], "final")
        json.dumps(pipeline.events)
        self.assertTrue(all("source_kind" in e for e in pipeline.events))

    def test_default_pipeline_endpointer_is_fixed_200ms(self):
        session = sim_session()
        script = [{"partials": [(100, "open Calculator", 0.95), (200, "open Calculator", 0.95)],
                   "final": ("open Calculator", 0.97)}]
        pipeline = VoicePipeline(session, FakeSpeechBackend(script), source_kind="fake_asr")
        self.assertFalse(pipeline.endpointer.adaptive)
        self.assertEqual(pipeline.endpointer.fixed_tail_ms, 200.0)

    def test_telemetry_to_dict_rounds_to_three_decimals(self):
        t = EndpointTelemetry(source_kind="live_mic", endpoint_mode="fixed", speech_start_t0=1.23456,
                              last_audible_t0=2.0, endpoint_t0=2.2, asr_final_t0=2.34567,
                              quiet_tail_ms=199.9999, asr_final_ms=145.6789, partials_emitted=2,
                              stable_partials=2, barge_in=True, cancelled_by_voice=False)
        d = t.to_dict()
        self.assertEqual(d["speech_start_t0"], 1.235)
        self.assertEqual(d["quiet_tail_ms"], 200.0)
        self.assertEqual(d["asr_final_ms"], 145.679)
        self.assertIs(d["barge_in"], True)
        json.dumps(d)


# ---------------------------------------------------------------------------
# 6. Honest microphone failure
# ---------------------------------------------------------------------------


class MicHonestyTests(unittest.TestCase):
    def test_mic_denied_or_undetermined_raises_permission_error(self):
        for status in ("denied", "restricted", "not_determined", "unavailable"):
            with self.subTest(status=status):
                with mock.patch("tide.voice.mic_permission", return_value=status):
                    with self.assertRaises(PermissionError) as cm:
                        MicAudioSource()
                self.assertIn("no audio was captured", str(cm.exception))

    def test_mic_authorized_but_no_input_device_raises_runtime_error(self):
        fake = types.ModuleType("sounddevice")
        fake.query_devices = lambda: [{"name": "speaker only", "max_input_channels": 0}]
        with mock.patch.dict(sys.modules, {"sounddevice": fake}):
            with mock.patch("tide.voice.mic_permission", return_value="authorized"):
                with self.assertRaises(RuntimeError) as cm:
                    MicAudioSource()
        self.assertIn("no audio input device", str(cm.exception))

    def test_mic_callback_only_enqueues_pcm_and_never_runs_asr(self):
        created = {}

        class FakeStream:
            def __init__(self, **kw):
                self.kw = kw
                self.started = False
                self.aborted = False
                self.closed = False
                created["stream"] = self

            def start(self):
                self.started = True

            def abort(self):
                self.aborted = True

            def close(self):
                self.closed = True

        fake = types.ModuleType("sounddevice")
        fake.RawInputStream = FakeStream
        fake.query_devices = lambda: [{"name": "fake mic", "max_input_channels": 1}]
        with mock.patch.dict(sys.modules, {"sounddevice": fake}):
            with mock.patch("tide.voice.mic_permission", return_value="authorized"):
                src = MicAudioSource(max_seconds=0.05)
        it = iter(src)
        src._ensure_open()
        stream = created["stream"]
        self.assertTrue(stream.started)
        self.assertEqual(stream.kw["samplerate"], 16000)
        self.assertEqual(stream.kw["channels"], 1)
        self.assertEqual(stream.kw["blocksize"], 320)
        self.assertEqual(stream.kw["dtype"], "int16")
        stream.kw["callback"](b"\x10\x00" * 320, 320, None, None)
        chunk = next(it)
        self.assertEqual(len(chunk.pcm16), 640)
        self.assertEqual(chunk.pcm16, b"\x10\x00" * 320)
        src.close()
        self.assertTrue(stream.aborted and stream.closed)
        self.assertFalse(hasattr(src, "backend"))

    def test_cli_mic_permission_missing_exits_1_with_json_error(self):
        out = io.StringIO()
        with mock.patch("tide.voice.probe", return_value={"mic_permission": "not_determined", "input_devices": 2}):
            with contextlib.redirect_stdout(out):
                rc = voice_mod.main(["--mic", "--seconds", "1", "--mac"])
        self.assertEqual(rc, 1)
        payload = json.loads(out.getvalue())
        self.assertFalse(payload["ok"])
        self.assertIn("no audio was captured", payload["error"])
        self.assertEqual(payload["mic_permission"], "not_determined")

    def test_cli_mic_without_input_device_exits_1(self):
        out = io.StringIO()
        with mock.patch("tide.voice.probe", return_value={"mic_permission": "authorized", "input_devices": 0}):
            with contextlib.redirect_stdout(out):
                rc = voice_mod.main(["--mic", "--seconds", "1", "--mac"])
        self.assertEqual(rc, 1)
        self.assertIn("no audio input device", json.loads(out.getvalue())["error"])

    def test_cli_mic_rejects_fake_backend(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = voice_mod.main(["--mic", "--backend", "fake", "--mac"])
        self.assertEqual(rc, 2)
        self.assertIn("never faked", json.loads(out.getvalue())["error"])

    def test_mic_permission_returns_known_value(self):
        self.assertIn(
            voice_mod.mic_permission(),
            {"authorized", "denied", "restricted", "not_determined", "unavailable"},
        )


# ---------------------------------------------------------------------------
# 7. CLI & lazy exports
# ---------------------------------------------------------------------------


class CliAndExportTests(unittest.TestCase):
    def test_cli_check_prints_valid_json(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = voice_mod.main(["--check"])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        for key in ("drift_speech_ok", "mic_permission", "input_devices", "speech_contract", "audio_packages"):
            self.assertIn(key, payload)
        self.assertIsInstance(payload["drift_speech_ok"], bool)
        self.assertIsInstance(payload["input_devices"], int)
        self.assertIn(
            payload["mic_permission"],
            {"authorized", "denied", "restricted", "not_determined", "unavailable"},
        )
        self.assertFalse(payload["mic_captured"])

    def test_cli_live_without_mac_exits_2(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = voice_mod.main(["--wav", "x.wav", "--live"])
        self.assertEqual(rc, 2)
        self.assertIn("--mac", json.loads(out.getvalue())["error"])

    def test_cli_wav_sim_fake_exits_0_writes_trace_and_events(self):
        with tempfile.TemporaryDirectory() as td:
            wav = write_wav(os.path.join(td, "open_calculator.wav"), tone_pcm(800) + silence_pcm(400))
            trace = pathlib.Path(td) / "trace.jsonl"
            events = pathlib.Path(td) / "events.jsonl"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = voice_mod.main(
                    ["--wav", wav, "--sim", "--backend", "fake", "--trace", str(trace), "--events", str(events)]
                )
            self.assertEqual(rc, 0, out.getvalue()[-2000:])
            summary = json.loads(out.getvalue())
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["mode"], "dry-run")
            self.assertEqual(summary["source_kind"], "fake_asr")
            self.assertEqual(summary["turns"], 1)
            self.assertEqual(summary["receipts"][0]["planner_source"], "l0")
            self.assertIsNotNone(summary["receipts"][0]["voice"])
            self.assertTrue(trace.exists() and trace.stat().st_size > 0)
            rows = [json.loads(line) for line in trace.read_text().splitlines()]
            receipt_rows = [r for r in rows if r["kind"] == "receipt"]
            self.assertEqual(receipt_rows[0]["schema"], RECEIPT_SCHEMA)
            self.assertIn("voice", receipt_rows[0])
            ev_rows = [json.loads(line) for line in events.read_text().splitlines()]
            self.assertTrue(any(r["type"] == "partial" for r in ev_rows))
            self.assertTrue(all(r.get("dispatch", 0) == 0 for r in ev_rows if r["type"] == "partial"))

    def test_cli_fake_text_and_adaptive_flag_reach_telemetry(self):
        with tempfile.TemporaryDirectory() as td:
            wav = write_wav(os.path.join(td, "utterance.wav"), tone_pcm(800) + silence_pcm(400))
            trace = pathlib.Path(td) / "trace.jsonl"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = voice_mod.main(
                    ["--wav", wav, "--sim", "--backend", "fake", "--fake-text", "open Calculator",
                     "--adaptive-endpoint", "--trace", str(trace)]
                )
            self.assertEqual(rc, 0, out.getvalue()[-2000:])
            summary = json.loads(out.getvalue())
            r = summary["receipts"][0]
            self.assertEqual(r["utterance"], "open Calculator")
            self.assertEqual(r["voice"]["endpoint_mode"], "adaptive")
            self.assertEqual(r["voice"]["quiet_tail_ms"], 100.0)

    def test_cli_rejects_invalid_wav_with_json_error(self):
        with tempfile.TemporaryDirectory() as td:
            wav = write_wav(os.path.join(td, "bad.wav"), tone_pcm(20), rate=8000)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = voice_mod.main(["--wav", wav, "--sim", "--backend", "fake"])
            self.assertEqual(rc, 1)
            payload = json.loads(out.getvalue())
            self.assertFalse(payload["ok"])
            self.assertIn("16000", payload["error"])

    def test_probe_with_missing_source_is_honest(self):
        info = voice_mod.probe("/definitely/not/a/drift/checkout")
        self.assertFalse(info["drift_speech_ok"])
        self.assertFalse(info["ok"])
        self.assertIn("error", info)
        self.assertIn("mic_permission", info)

    def test_lazy_package_exports(self):
        for name in ("AudioChunk", "EndpointTelemetry", "EnergyVAD", "EndpointDetector",
                     "WavAudioSource", "MicAudioSource", "FakeSpeechBackend",
                     "DriftSpeechBackend", "VoicePipeline", "is_cancel_utterance"):
            self.assertIs(getattr(tide, name), getattr(voice_mod, name), name)
            self.assertIn(name, tide.__all__)

    def test_pure_stdlib_import_in_fresh_subprocess(self):
        code = (
            "import sys; import tide, tide.voice, tide.live, tide.stream; "
            "bad=[m for m in ('numpy','sounddevice','webrtcvad','mlx','mlx_whisper','objc','AVFoundation') if m in sys.modules]; "
            "print('BAD=' + ','.join(bad))"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("BAD=", proc.stdout)
        self.assertEqual(proc.stdout.strip().split("BAD=")[-1], "")

    def test_drift_backend_construction_is_lazy_and_closes(self):
        backend = DriftSpeechBackend("/definitely/not/a/drift/checkout")
        self.assertFalse(backend._loaded)
        backend.close()
        self.assertTrue(backend._closed)


if __name__ == "__main__":
    unittest.main()
