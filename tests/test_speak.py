"""Deterministic stdlib tests for Round 7 full-duplex local neural voice output (tide.speak).

No network, no audible audio, no model weights.  The FakeSpeechBackend is a
real threaded timing double; the neural Phonon / Kokoro backends are exercised
with injected fake ptts / kokoro modules and headless PCM -> WAV output under
tempfile.TemporaryDirectory().  All numbers are measured on this host.
"""
from __future__ import annotations

import argparse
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
import unittest
import wave
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tide  # noqa: E402
import tide.speak as speak_mod  # noqa: E402
from tide.drift_engine import CallResult, DriftEngine  # noqa: E402
from tide.ledger import Ledger  # noqa: E402
from tide.live import LiveSession, NodeReceipt, TurnReceipt, _sim_session  # noqa: E402
from tide.schedule import CancelEpoch  # noqa: E402
from tide.speak import (  # noqa: E402
    CLI_SPEAK_MODES,
    SAFE_SENSITIVE_PHRASE,
    SPEAK_MODES,
    FakeSpeechBackend,
    KokoroSpeechBackend,
    NullSpeechBackend,
    PhononSpeechBackend,
    SpeechController,
    SpeechPolicy,
    SpeechSegment,
    build_speech_controller,
    compose_node_phrase,
    compose_turn_phrases,
    contains_sensitive_text,
    is_verified_node,
    sanitize_spoken_text,
)
from tide.timeline import Clock  # noqa: E402
from tide.voice import (  # noqa: E402
    EndpointTelemetry,
    FakeSpeechBackend as InputFakeSpeechBackend,
    VoicePipeline,
    WavAudioSource,
)

RATE = 16000


# ---------------------------------------------------------------------------
# Small fixtures: PCM/WAV, a deterministic mutable world, synthetic receipts
# ---------------------------------------------------------------------------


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


def make_state(app: str = "notes", tick: int = 0, text: str = "", placement: str = "center") -> dict:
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
        "text": text,
        "placement": placement,
        "tick": tick,
    }


class World:
    """Mutable state + Drift-like transport; optional per-run delay for node 2."""

    def __init__(self, delay_s: float = 0.0, delay_after_first: bool = False):
        self.box = {"app": "notes", "tick": 0, "text": "", "placement": "center"}
        self.calls: list = []
        self.delay_s = float(delay_s)
        self.delay_after_first = bool(delay_after_first)
        self.runs = 0
        self.second_end_t0: float | None = None

    def snapshot(self) -> dict:
        b = self.box
        return make_state(app=b["app"], tick=b["tick"], text=b["text"], placement=b["placement"])

    def run(self, calls):
        self.runs += 1
        if self.delay_s and (not self.delay_after_first or self.runs >= 2):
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
            elif c.action_type == "keystroke" and t.startswith("type:"):
                self.box["text"] += t[5:]
                self.box["tick"] += 1
            else:
                self.box["tick"] += 1
        result = [CallResult(True, "did " + c.action_type) for c in calls]
        if self.runs >= 2:
            self.second_end_t0 = time.perf_counter()
        return result

    def close(self) -> None:
        pass


def live_session(world: World | None = None, *, speak="off", live: bool = True, **kw):
    world = world if world is not None else World()
    ledger = Ledger()
    ledger.ingest_snapshot(world.snapshot(), source="test", what="baseline", cause="external")
    engine = DriftEngine(live=live, transport=world, state_fn=world.snapshot)
    session = LiveSession(ledger=ledger, engine=engine, live=live, speak=speak, **kw)
    return session, ledger, world


def sim_session(speak="off"):
    ns = argparse.Namespace(
        live=False,
        allow_destructive=False,
        source=None,
        observe=False,
        speculate="off",
        speak=speak,
    )
    return _sim_session(ns)


def wait_until(pred, timeout: float = 2.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if pred():
            return True
        time.sleep(0.001)
    return bool(pred())


def final_only_script(text: str, conf: float = 0.97):
    return [{"partials": [], "final": (text, conf)}]


def verified_node(nid: str = "open_calculator", op: str = "open_app", **kw) -> NodeReceipt:
    data = {
        "id": nid,
        "op": op,
        "status": "ok",
        "ok": True,
        "verified": True,
        "effect": "",
        "key": None,
    }
    data.update(kw)
    accepted = set(NodeReceipt.__dataclass_fields__)
    return NodeReceipt(**{k: v for k, v in data.items() if k in accepted})


def verified_dict(nid: str = "open_calculator", op: str = "open_app", **kw) -> dict:
    data = {
        "id": nid,
        "op": op,
        "status": "ok",
        "ok": True,
        "verified": True,
        "effect": "",
        "key": None,
    }
    data.update(kw)
    return data


def wait_first_audio(session, timeout: float = 2.0) -> bool:
    """Wait until the fake output backend has actually produced first audio."""
    backend = getattr(session.speaker, "backend", None)
    return wait_until(lambda: bool(getattr(backend, "spoken_texts", None)), timeout)


# ---------------------------------------------------------------------------
# 1. Policy / sanitizer / phrase composer
# ---------------------------------------------------------------------------


class PolicyAndSanitizerTests(unittest.TestCase):
    def test_policy_quiet_defaults_and_mode_validation(self):
        self.assertEqual(SPEAK_MODES, ("off", "dry_run", "fake", "auto", "phonon", "kokoro"))
        self.assertEqual(CLI_SPEAK_MODES, SPEAK_MODES)
        p = SpeechPolicy()
        self.assertEqual(p.mode, "off")
        self.assertTrue(p.early_phrase)
        self.assertEqual(p.max_phrase_chars, 120)
        self.assertIsNone(p.voice)
        self.assertEqual(p.speed, 1.0)
        self.assertTrue(p.mute_when_mic_open)
        self.assertFalse(p.allow_type_payload_echo)
        self.assertIsNone(p.wav_output_dir)
        for mode in SPEAK_MODES:
            self.assertEqual(SpeechPolicy(mode=mode).mode, mode)
        with self.assertRaises(ValueError):
            SpeechPolicy(mode="loud")
        with self.assertRaises(ValueError):
            SpeechPolicy(mode="fake", max_phrase_chars=0)
        with self.assertRaises(ValueError):
            SpeechPolicy(mode="fake", speed=0.0)

    def test_sensitive_text_redaction_patterns(self):
        cases = [
            ("Your password is hunter2.", "hunter2"),
            ("passcode: 4821", "4821"),
            ("PIN is 4321", "4321"),
            ("Your verification code is 482913", "482913"),
            ("OTP 778899", "778899"),
            ("API key sk-abcdefghijklmnopqrstuvwx made", "sk-abcdefghijklmnopqrstuvwx"),
            ("token ghp_" + "a" * 36, "ghp_" + "a" * 36),
            ("aws AKIA0123456789ABCDEF here", "AKIA0123456789ABCDEF"),
            ("Authorization: Bearer abcdefghijklmnop.qrstuv", "abcdefghijklmnop.qrstuv"),
            (
                "jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
                "eyJhbGciOiJIUzI1NiJ9",
            ),
            ("card 4111 1111 1111 1111", "4111 1111 1111 1111"),
            ("SSN 123-45-6789", "123-45-6789"),
            ("recovery phrase: alpha beta gamma delta", "alpha beta gamma delta"),
            ("my seed phrase is alpha beta", "alpha beta"),
            ("private key: hello", "private key"),
        ]
        for text, secret in cases:
            with self.subTest(text=text):
                sensitive, reasons = contains_sensitive_text(text)
                self.assertTrue(sensitive)
                self.assertTrue(reasons)
                safe, redacted, s_reasons = sanitize_spoken_text(text)
                self.assertTrue(redacted)
                self.assertEqual(safe, SAFE_SENSITIVE_PHRASE)
                self.assertNotIn(secret.lower(), safe.lower())
                self.assertTrue(s_reasons)

    def test_secure_field_markers_and_non_sensitive_text(self):
        for text in (
            "AXSecureTextField enter",
            "the secure field is locked",
            "credential prompt",
            "token value",
            "secret value",
        ):
            sensitive, reasons = contains_sensitive_text(text)
            self.assertTrue(sensitive, text)
            self.assertIn("secure_field_marker", reasons)
            self.assertTrue(redacted_for(text))
        for text in ("Opened Calculator.", "Typed text.", "Could not verify that action.", "Moved the window."):
            self.assertEqual(contains_sensitive_text(text), (False, []), text)
            safe, redacted, reasons = sanitize_spoken_text(text)
            self.assertFalse(redacted)
            self.assertEqual(safe, text)
            self.assertEqual(reasons, [])
        safe, redacted, _ = sanitize_spoken_text("a" * 300, max_chars=20)
        self.assertLessEqual(len(safe), 20)
        self.assertFalse(redacted)
        self.assertTrue(safe.endswith("..."))

    def test_typed_payload_never_echoed(self):
        payload = "my-secret-42"
        for op in ("type", "type_text", "set_value"):
            node = verified_dict(
                "type_1", op, effect="keystroke:type:" + payload, action={"op": "type", "text": payload}, text=payload
            )
            phrase, kind, redacted, reasons = compose_node_phrase(node, policy=SpeechPolicy(mode="fake"))
            self.assertEqual(phrase, "Typed text.")
            self.assertNotIn(payload, phrase or "")
            self.assertEqual(kind, "verified")
            self.assertFalse(redacted)
        # Through the controller as well: the summary and all segments are clean.
        controller = build_speech_controller(SpeechPolicy(mode="fake"))
        controller.begin_turn("type-turn", epoch=0, clock=Clock())
        node = verified_dict("type_1", "type", action={"op": "type", "text": payload})
        controller.on_node_verified(node, verified_t0=time.perf_counter())
        turn = TurnReceipt(turn_id="type-turn", mode="live", ok=True, nodes=[node])
        summary = controller.on_turn_complete(turn, verified_t0=time.perf_counter())
        controller.wait_idle(2.0)
        texts = [s["text"] for s in summary["segments"]]
        self.assertIn("Typed text.", texts)
        self.assertNotIn(payload, json.dumps(summary))
        controller.close()

    def test_allow_type_payload_echo_still_sanitizes(self):
        payload = "sk-abcdefghijklmnopqrstuvwx"
        node = verified_dict("type_1", "type", action={"op": "type", "text": payload})
        phrase, _kind, redacted, reasons = compose_node_phrase(
            node, policy=SpeechPolicy(mode="fake", allow_type_payload_echo=True)
        )
        self.assertTrue(redacted)
        self.assertEqual(phrase, SAFE_SENSITIVE_PHRASE)
        self.assertNotIn(payload, phrase or "")
        # even a benign payload is only echoed with the explicit opt-in
        benign = verified_dict("type_2", "type", action={"op": "type", "text": "hello world"})
        self.assertEqual(
            compose_node_phrase(benign, policy=SpeechPolicy(mode="fake"))[0],
            "Typed text.",
        )
        echoed = compose_node_phrase(
            benign, policy=SpeechPolicy(mode="fake", allow_type_payload_echo=True)
        )[0]
        self.assertIn("hello world", echoed or "")

    def test_unverified_and_speculative_nodes_never_spoken_as_done(self):
        cases = [
            verified_dict("failed", "open_app", status="error", ok=False, verified=False, effect="launch_app:Calculator"),
            verified_dict("unverified", "open_app", status="ok", ok=True, verified=False, effect="launch_app:Calculator"),
            verified_dict("spec_unverified", "open_app", status="ok", ok=True, verified=False, speculated=True),
            verified_dict("dry", "open_app", status="dry_run", ok=True, verified=False),
            verified_dict("refused", "click", status="refused", ok=False, verified=False, refusal_reason="destructive action requires confirmation"),
            verified_dict("ask", "ask", status="ask", ok=False, verified=False, refusal_reason="which one?"),
        ]
        for node in cases:
            with self.subTest(node=node["id"]):
                self.assertFalse(is_verified_node(node))
                phrase, kind, redacted, reasons = compose_node_phrase(node, policy=SpeechPolicy(mode="fake"))
                self.assertIsNone(phrase)
                self.assertEqual(kind, "unverified_blocked")
        self.assertTrue(is_verified_node(verified_dict()))
        self.assertTrue(is_verified_node(verified_dict("-spec", speculated=True)))

        controller = build_speech_controller(SpeechPolicy(mode="fake"))
        controller.begin_turn("bad-turn", epoch=0, clock=Clock())
        bad = cases[0]
        controller.on_node_verified(bad, verified_t0=time.perf_counter())
        turn = TurnReceipt(turn_id="bad-turn", mode="live", ok=False, nodes=[bad])
        summary = controller.on_turn_complete(turn, verified_t0=time.perf_counter())
        controller.wait_idle(2.0)
        self.assertGreaterEqual(summary["unverified_blocked_count"], 1)
        self.assertEqual([s["kind"] for s in summary["segments"]], ["error"])
        self.assertEqual(summary["segments"][0]["text"], "Could not verify that action.")
        self.assertNotIn("Done", summary["segments"][0]["text"])
        self.assertFalse(any(s["spoken"] for s in summary["segments"] if "Opened" in s["text"]))
        controller.close()

    def test_verified_phrase_mapping_is_concise(self):
        policy = SpeechPolicy(mode="fake")
        cases = [
            (verified_dict("open_calculator", "open_app", key="calculator", effect="launch_app:Calculator"), "Opened Calculator."),
            (verified_dict("focus_notes", "focus_window", key="notes", effect="focus_app:Notes"), "Switched to Notes."),
            (verified_dict("click_save", "click", effect="target:click|button|Save"), "Clicked Save."),
            (verified_dict("press", "press"), "Pressed shortcut."),
            (verified_dict("scroll", "scroll"), "Scrolled."),
            (verified_dict("move", "set_window"), "Moved the window."),
            (verified_dict("done", "done"), "Done."),
        ]
        for node, expected in cases:
            with self.subTest(expected=expected):
                phrase, kind, redacted, reasons = compose_node_phrase(node, policy=policy)
                self.assertEqual(phrase, expected)
                self.assertEqual(kind, "verified")
                self.assertFalse(redacted)
                words = phrase.rstrip(".").split()
                self.assertGreaterEqual(len(words), 1)
                self.assertLessEqual(len(words), 6)
        # Unknown ops fall back to a short generic success.
        self.assertEqual(compose_node_phrase(verified_dict("x", "future_op"), policy=policy)[0], "Done.")
        # Any sensitive field in an app name is redacted as a whole phrase.
        risky = verified_dict("open_secret", "open_app", key="password", effect="launch_app:Password Vault")
        phrase, _kind, redacted, reasons = compose_node_phrase(risky, policy=policy)
        self.assertTrue(redacted)
        self.assertEqual(phrase, SAFE_SENSITIVE_PHRASE)

    def test_compose_turn_phrases_refusal_confirmation_error_and_dry_run(self):
        policy = SpeechPolicy(mode="fake")
        ask = NodeReceipt(id="ask", op="ask", status="ask", ok=False, verified=False,
                          error="destructive intent detected: delete/trash requires explicit confirmation.",
                          refusal_reason="destructive intent detected: delete/trash requires explicit confirmation.")
        turn = TurnReceipt(turn_id="t1", mode="live", ok=False, nodes=[ask],
                           refusals=[{"id": "ask", "status": "ask", "reason": ask.refusal_reason}])
        out = compose_turn_phrases(turn, policy=policy, already_spoken_node_ids=set())
        self.assertEqual([(x[1], x[0]) for x in out], [("refusal", "Blocked: destructive action requires confirmation.")])

        clarify = NodeReceipt(id="ask", op="ask", status="ask", ok=False, verified=False,
                              error="Which one should I click?", refusal_reason="Which one should I click?")
        turn2 = TurnReceipt(turn_id="t2", mode="live", ok=False, nodes=[clarify],
                            refusals=[{"id": "ask", "status": "ask", "reason": clarify.refusal_reason}])
        out2 = compose_turn_phrases(turn2, policy=policy, already_spoken_node_ids=set())
        self.assertEqual([(x[1], x[0]) for x in out2], [("confirmation", "Confirm before continuing?")])

        refused = NodeReceipt(id="n1", op="click", status="refused", ok=False, verified=False,
                              refusal_reason="loop guard: repeated no-op action")
        turn3 = TurnReceipt(turn_id="t3", mode="live", ok=False, nodes=[refused],
                            refusals=[{"id": "n1", "status": "refused", "reason": refused.refusal_reason}])
        out3 = compose_turn_phrases(turn3, policy=policy, already_spoken_node_ids=set())
        self.assertEqual([(x[1], x[0]) for x in out3], [("refusal", "Stopped: action not allowed.")])

        bad = NodeReceipt(id="n2", op="open_app", status="error", ok=False, verified=False, error="nope")
        turn4 = TurnReceipt(turn_id="t4", mode="live", ok=False, nodes=[bad])
        out4 = compose_turn_phrases(turn4, policy=policy, already_spoken_node_ids=set())
        self.assertEqual([(x[1], x[0]) for x in out4], [("error", "Could not verify that action.")])

        # Dry-run previews are silent and never claim success.
        turn5 = TurnReceipt(turn_id="t5", mode="dry-run", ok=True,
                            nodes=[NodeReceipt(id="n3", op="open_app", status="dry_run", ok=True, verified=False)])
        out5 = compose_turn_phrases(turn5, policy=policy, already_spoken_node_ids=set())
        self.assertTrue(out5)
        self.assertTrue(all(x[1] == "dry_run_preview" for x in out5))
        self.assertIn("Nothing was executed", out5[0][0])

        # A cancelled turn after an early phrase never narrates a final success.
        good = verified_dict("good", "open_app", key="calculator")
        turn6 = TurnReceipt(turn_id="t6", mode="live", ok=False, cancelled=True, nodes=[good])
        self.assertEqual(compose_turn_phrases(turn6, policy=policy, already_spoken_node_ids=set()), [])

    def test_turn_dedup_and_verified_final(self):
        policy = SpeechPolicy(mode="fake")
        n1 = verified_dict("open_calculator", "open_app", key="calculator", effect="launch_app:Calculator")
        n2 = verified_dict("window_left", "set_window", key="calculator")
        turn = TurnReceipt(turn_id="t", mode="live", ok=True, nodes=[n1, n2])
        early_again = compose_turn_phrases(turn, policy=policy, already_spoken_node_ids={"open_calculator"})
        self.assertEqual([(x[1], x[0]) for x in early_again], [("verified_final", "Moved the window.")])
        # All verified nodes already spoken early -> no duplicate final phrase.
        self.assertEqual(
            compose_turn_phrases(turn, policy=policy, already_spoken_node_ids={"open_calculator", "window_left"}),
            [],
        )
        # Real LiveSession single-node turn is covered in LiveSpeechTests.

    def test_segment_to_dict_is_json_serializable_with_full_fields(self):
        seg = SpeechSegment(
            segment_id="seg-x", kind="verified_early", node_id="n", text="Opened Calculator.",
            redacted=False, redaction_reasons=[], spoken=True, interrupted=False, stop_reason=None,
            verified_t0=1.0, first_audio_t0=1.002, end_t0=1.1, verified_to_first_audio_ms=2.0,
            barge_in_stop_ms=None, first_audio_timing_source="fake_first_chunk", audio_path=None,
        )
        d = seg.to_dict()
        expected = {
            "segment_id", "kind", "node_id", "text", "redacted", "redaction_reasons", "spoken",
            "interrupted", "stop_reason", "verified_t0", "first_audio_t0", "end_t0",
            "verified_to_first_audio_ms", "barge_in_stop_ms", "first_audio_timing_source", "audio_path",
        }
        self.assertEqual(set(d), expected)
        json.dumps(d)

    def test_probe_is_read_only_and_reports_modes(self):
        info = speak_mod.probe()
        for key in (
            "phonon_available",
            "kokoro_mlx_available",
            "kokoro_onnx_available",
            "sounddevice_available",
            "recommended_backend",
            "macos_tts_disallowed",
            "quiet_default",
            "modes",
        ):
            self.assertIn(key, info)
        self.assertTrue(info["quiet_default"])
        self.assertTrue(info["macos_tts_disallowed"])
        self.assertEqual(info["default_mode"], "off")
        self.assertEqual(info["modes"], list(SPEAK_MODES))
        for key in ("phonon_available", "kokoro_mlx_available", "kokoro_onnx_available", "sounddevice_available"):
            self.assertIsInstance(info[key], bool)
        json.dumps(info)

    def test_no_macos_tts_in_speak_module(self):
        """The voice policy forbids macOS built-in TTS: no source-level trace."""
        src = (ROOT / "src" / "tide" / "speak.py").read_text(encoding="utf-8")
        for forbidden in ("/usr/bin/say", "NSSpeechSynthesizer", "AVSpeechSynthesizer", "SaySpeechBackend"):
            self.assertNotIn(forbidden, src)
        self.assertTrue(speak_mod.probe()["macos_tts_disallowed"])


def redacted_for(text: str) -> bool:
    _safe, redacted, _reasons = sanitize_spoken_text(text)
    return redacted


# ---------------------------------------------------------------------------
# 2. Backends
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Injected fake neural runtimes (no network, no weights); mirrored after the
# real ptts / kokoro_mlx / kokoro_onnx APIs in the Round 7 plan.
# ---------------------------------------------------------------------------


def _sine_samples(n: int, rate: int = 24000, freq: float = 220.0) -> list[float]:
    return [0.2 * math.sin(2 * math.pi * freq * i / rate) for i in range(n)]


def _phonon_chunks() -> list[list[float]]:
    # Deliberately not aligned to the 80 ms (1920-sample) frame boundary.
    return [_sine_samples(1250), _sine_samples(1250), _sine_samples(3000), _sine_samples(2500)]


class _FakeAudioContext:
    def __init__(self, chunks, delay_s: float = 0.0):
        self._chunks = list(chunks)
        self._delay_s = float(delay_s)
        self.exited = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.exited = True
        return False

    def __iter__(self):
        for chunk in self._chunks:
            if self._delay_s:
                time.sleep(self._delay_s)
            yield chunk


class _FakePtts:
    """Stand-in for the ``ptts`` module: TTS(...).stream(text, voice=...)."""

    def __init__(self, chunks=None, delay_s: float = 0.0):
        self.chunks = chunks if chunks is not None else _phonon_chunks()
        self.delay_s = float(delay_s)
        self.instances: list = []
        outer = self

        class TTS:
            def __init__(self, model, **kwargs):
                self.model = model
                self.kwargs = dict(kwargs)
                self.sample_rate = 24000
                self.stream_calls: list = []
                outer.instances.append(self)

            def stream(self, text, **kwargs):
                self.stream_calls.append((text, dict(kwargs)))
                return _FakeAudioContext(outer.chunks, outer.delay_s)

        self.TTS = TTS


class _FakeKokoroMlx:
    """Stand-in for ``kokoro_mlx``: KokoroTTS.from_pretrained().generate(...)."""

    def __init__(self, samples=None, sample_rate: int = 24000):
        self.samples = samples if samples is not None else _sine_samples(4800)
        self.sample_rate = sample_rate
        self.calls: list = []
        self.load_args: list = []
        self.closed = False
        outer = self

        class _Result:
            def __init__(self, audio, sr):
                self.audio = audio
                self.sample_rate = sr

        class KokoroTTS:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                outer.load_args.append((args, kwargs))
                return cls()

            def generate(self, text, **kwargs):
                outer.calls.append((text, dict(kwargs)))
                return _Result(list(outer.samples), outer.sample_rate)

            def close(self):
                outer.closed = True

        self.KokoroTTS = KokoroTTS


class _FakeKokoroOnnx:
    """Stand-in for ``kokoro_onnx``: Kokoro(model, voices).create(...)."""

    def __init__(self, samples=None, sample_rate: int = 24000):
        self.samples = samples if samples is not None else _sine_samples(4800)
        self.sample_rate = sample_rate
        self.calls: list = []
        self.init_args: list = []
        outer = self

        class Kokoro:
            def __init__(self, model_path, voices_path):
                outer.init_args.append((model_path, voices_path))

            def create(self, text, **kwargs):
                outer.calls.append((text, dict(kwargs)))
                return list(outer.samples), outer.sample_rate

        self.Kokoro = Kokoro


def _fake_sounddevice(write_delay_s: float = 0.0):
    """Return (module, instances): RawOutputStream records raw PCM frames.

    Mirrors real python-sounddevice: ``RawOutputStream.write()`` accepts a
    plain buffer of PCM16 samples, while the NumPy ``OutputStream.write()``
    requires an array and rejects raw ``bytes``.  Anything written through the
    non-raw stream fails loudly instead of silently masking a wrong stream
    class.  Every instance carries ``kind == "raw"`` or ``"array"``.
    """
    instances: list = []

    class _StreamBase:
        kind = "base"

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.frames: list = []
            self.started = False
            self.aborted = False
            self.closed = False
            self.first_write = threading.Event()
            instances.append(self)

        def start(self):
            self.started = True

        def abort(self):
            self.aborted = True

        def stop(self):
            pass

        def close(self):
            self.closed = True

    class RawOutputStream(_StreamBase):
        kind = "raw"

        def write(self, data):
            if not isinstance(data, (bytes, bytearray, memoryview)):
                raise TypeError(
                    "RawOutputStream.write() takes a raw buffer of PCM16 samples, got %r" % type(data)
                )
            if len(data) % 2:
                raise ValueError("len(data) not divisible by samplesize")
            self.frames.append(bytes(data))
            self.first_write.set()
            if write_delay_s:
                time.sleep(write_delay_s)

    class OutputStream(_StreamBase):
        kind = "array"

        def write(self, data):
            raise AssertionError(
                "OutputStream.write() requires a NumPy array; raw PCM16 bytes need RawOutputStream"
            )

    class _Module:
        pass

    mod = _Module()
    mod.OutputStream = OutputStream
    mod.RawOutputStream = RawOutputStream
    return mod, instances


class BackendTests(unittest.TestCase):
    def test_null_backend_is_a_true_noop(self):
        seg = SpeechSegment(segment_id="s1", kind="verified_early", text="Opened Calculator.")
        backend = NullSpeechBackend()
        backend.speak_async(seg, threading.Event())
        self.assertEqual(backend.stop(), 0.0)
        self.assertFalse(backend.is_speaking())
        self.assertTrue(backend.wait_idle())
        backend.close()
        self.assertFalse(seg.spoken)
        self.assertIsNone(seg.first_audio_t0)

    def test_fake_backend_timings_cancel_and_wait_idle(self):
        backend = FakeSpeechBackend(first_audio_delay_ms=3.0, duration_ms=25.0, stop_delay_ms=2.0)
        seg = SpeechSegment(segment_id="s1", kind="verified_early", text="Opened Calculator.", verified_t0=time.perf_counter())
        backend.speak_async(seg, threading.Event())
        self.assertTrue(wait_until(lambda: bool(backend.spoken_texts)))
        self.assertTrue(backend.is_speaking())
        self.assertTrue(backend.wait_idle(2.0))
        self.assertFalse(backend.is_speaking())
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(backend.spoken_texts, ["Opened Calculator."])
        self.assertTrue(seg.spoken)
        self.assertIsNotNone(seg.first_audio_t0)
        self.assertIsNotNone(seg.end_t0)
        self.assertGreaterEqual(seg.first_audio_t0, seg.verified_t0)
        self.assertGreaterEqual(seg.end_t0, seg.first_audio_t0)

        slow = FakeSpeechBackend(first_audio_delay_ms=1.0, duration_ms=1000.0, stop_delay_ms=2.0)
        seg2 = SpeechSegment(segment_id="s2", kind="verified_early", text="Opened Calculator.")
        slow.speak_async(seg2, threading.Event())
        self.assertTrue(wait_until(lambda: bool(slow.spoken_texts)))
        ms = slow.stop()
        self.assertGreaterEqual(ms, 2.0)
        self.assertEqual(slow.stop_count, 1)
        self.assertFalse(slow.is_speaking())
        self.assertTrue(slow.wait_idle(1.0))
        self.assertIsNotNone(seg2.end_t0)

    # -- local neural backends (mocked runtimes, no network / weights) -------

    def test_neural_backends_install_hint_and_auto_selection(self):
        with mock.patch.object(speak_mod, "_module_available", return_value=False):
            with self.assertRaises(RuntimeError) as ctx:
                speak_mod.make_speech_backend(SpeechPolicy(mode="auto"))
            self.assertIn("pip install ptts sounddevice", str(ctx.exception))
            phonon = PhononSpeechBackend()
            with self.assertRaises(RuntimeError) as ctx2:
                phonon.warmup()
            self.assertIn("pip install ptts sounddevice", str(ctx2.exception))
            with self.assertRaises(RuntimeError) as ctx3:
                phonon.speak_async(SpeechSegment(segment_id="s", kind="verified_early", text="x"))
            self.assertIn("pip install ptts sounddevice", str(ctx3.exception))
            kokoro = KokoroSpeechBackend()
            with self.assertRaises(RuntimeError) as ctx4:
                kokoro.warmup()
            self.assertIn("kokoro-mlx", str(ctx4.exception))
            self.assertIn("kokoro-onnx", str(ctx4.exception))
            with self.assertRaises(RuntimeError) as ctx5:
                kokoro.speak_async(SpeechSegment(segment_id="s", kind="verified_early", text="x"))
            self.assertIn("kokoro", str(ctx5.exception))

        def only_ptts(name):
            return name in ("ptts", "kokoro_mlx")

        with mock.patch.object(speak_mod, "_module_available", side_effect=only_ptts):
            backend = speak_mod.make_speech_backend(SpeechPolicy(mode="auto"))
        self.assertIsInstance(backend, PhononSpeechBackend)
        backend.close()

        def only_kokoro_onnx(name):
            return name == "kokoro_onnx"

        with mock.patch.object(speak_mod, "_module_available", side_effect=only_kokoro_onnx):
            backend2 = speak_mod.make_speech_backend(SpeechPolicy(mode="auto"))
        self.assertIsInstance(backend2, KokoroSpeechBackend)
        backend2.close()

    def test_phonon_and_kokoro_mocked_streaming_and_barge_in(self):
        orig_write = speak_mod._PcmSink.write

        with tempfile.TemporaryDirectory() as td:
            # --- Phonon: injected ptts, headless WAV, chunked PCM streaming.
            ptts = _FakePtts()
            backend = PhononSpeechBackend(ptts_module=ptts, voice="Easton", wav_output_dir=td)
            seg = SpeechSegment(
                segment_id="s-phonon",
                kind="verified_early",
                text="Opened Calculator.",
                verified_t0=time.perf_counter(),
            )
            writes = []

            def recording_write(self, pcm):
                writes.append(len(pcm))
                return orig_write(self, pcm)

            with mock.patch.object(speak_mod._PcmSink, "write", recording_write):
                backend.speak_async(seg, threading.Event())
                self.assertTrue(backend.wait_idle(5.0))
            inst = ptts.instances[0]
            self.assertEqual(inst.model, "hf://gradium/phonon-31m-en")
            self.assertEqual(inst.kwargs.get("quant"), "q8")
            self.assertEqual(inst.stream_calls[0][0], "Opened Calculator.")
            self.assertEqual(inst.stream_calls[0][1].get("voice"), "Easton")
            self.assertTrue(seg.spoken)
            self.assertEqual(seg.first_audio_timing_source, "pcm_first_frame")
            self.assertGreaterEqual(seg.verified_to_first_audio_ms, 0.0)
            self.assertIsNotNone(seg.audio_path)
            self.assertTrue(seg.audio_path.endswith(".wav"))
            with wave.open(seg.audio_path, "rb") as w:
                self.assertEqual(w.getnchannels(), 1)
                self.assertEqual(w.getsampwidth(), 2)
                self.assertEqual(w.getframerate(), 24000)
                self.assertEqual(w.getnframes(), 8000)
                self.assertTrue(any(w.readframes(16)))
            self.assertGreaterEqual(len(writes), 2)
            self.assertTrue(all(0 < n <= 3840 for n in writes), writes)
            backend.close()

            # --- Phonon: mid-stream stop cancels between 80 ms frames.
            ptts_slow = _FakePtts(delay_s=0.03)
            slow = PhononSpeechBackend(ptts_module=ptts_slow, wav_output_dir=td)
            seg_slow = SpeechSegment(
                segment_id="s-phonon-stop", kind="verified_early", text="Opened Calculator."
            )
            slow.speak_async(seg_slow, threading.Event())
            self.assertTrue(wait_until(lambda: seg_slow.first_audio_t0 is not None, 3.0))
            self.assertTrue(slow.is_speaking())
            ms = slow.stop()
            self.assertGreaterEqual(ms, 0.0)
            self.assertEqual(slow.stop_count, 1)
            self.assertTrue(slow.wait_idle(2.0))
            self.assertFalse(slow.is_speaking())
            self.assertIsNotNone(seg_slow.end_t0)
            slow.close()

            # --- Kokoro-82M via kokoro_mlx: WAV written in <= 60 ms chunks.
            mlx = _FakeKokoroMlx()
            kb = KokoroSpeechBackend(kokoro_mlx_module=mlx, wav_output_dir=td)
            kseg = SpeechSegment(
                segment_id="s-kokoro",
                kind="verified_early",
                text="Opened Calculator.",
                verified_t0=time.perf_counter(),
            )
            kwrites = []

            def recording_write2(self, pcm):
                kwrites.append(len(pcm))
                return orig_write(self, pcm)

            with mock.patch.object(speak_mod._PcmSink, "write", recording_write2):
                kb.speak_async(kseg, threading.Event())
                self.assertTrue(kb.wait_idle(5.0))
            self.assertEqual(kb.engine, "kokoro_mlx")
            self.assertEqual(mlx.calls[0][0], "Opened Calculator.")
            self.assertEqual(mlx.calls[0][1].get("voice"), "af_heart")
            self.assertEqual(mlx.calls[0][1].get("sample_rate"), 24000)
            self.assertTrue(kseg.spoken)
            self.assertEqual(kseg.first_audio_timing_source, "pcm_first_frame")
            with wave.open(kseg.audio_path, "rb") as w:
                self.assertEqual(w.getframerate(), 24000)
                self.assertEqual(w.getnframes(), 4800)
            self.assertGreaterEqual(len(kwrites), 2)
            self.assertTrue(all(0 < n <= 2880 for n in kwrites), kwrites)
            kb.close()

            # --- Kokoro-82M via kokoro_onnx fallback (create -> tuple).
            onnx = _FakeKokoroOnnx(samples=_sine_samples(3000))
            ob = KokoroSpeechBackend(
                kokoro_onnx_module=onnx,
                onnx_model_path="model.onnx",
                onnx_voices_path="voices.bin",
                wav_output_dir=td,
            )
            oseg = SpeechSegment(segment_id="s-onnx", kind="verified_early", text="Typed text.")
            ob.speak_async(oseg, threading.Event())
            self.assertTrue(ob.wait_idle(5.0))
            self.assertEqual(ob.engine, "kokoro_onnx")
            self.assertEqual(onnx.init_args[0], ("model.onnx", "voices.bin"))
            self.assertEqual(onnx.calls[0][0], "Typed text.")
            self.assertTrue(oseg.spoken)
            self.assertEqual(oseg.first_audio_timing_source, "pcm_first_frame")
            with wave.open(oseg.audio_path, "rb") as w:
                self.assertEqual(w.getframerate(), 24000)
                self.assertEqual(w.getnframes(), 3000)
            ob.close()

            # --- Kokoro: mid-stream stop aborts the sounddevice stream + event.
            sd_mod, instances = _fake_sounddevice(write_delay_s=0.02)
            kb2 = KokoroSpeechBackend(
                kokoro_mlx_module=_FakeKokoroMlx(samples=_sine_samples(24000)),
                sounddevice_module=sd_mod,
            )
            seg2 = SpeechSegment(
                segment_id="s-kokoro-stop", kind="verified_early", text="Opened Calculator."
            )
            kb2.speak_async(seg2, threading.Event())
            self.assertTrue(wait_until(lambda: seg2.first_audio_t0 is not None, 3.0))
            self.assertTrue(kb2.is_speaking())
            ms2 = kb2.stop()
            self.assertGreaterEqual(ms2, 0.0)
            self.assertTrue(kb2.wait_idle(2.0))
            self.assertFalse(kb2.is_speaking())
            self.assertTrue(instances)
            self.assertEqual(instances[-1].kind, "raw")
            self.assertTrue(instances[-1].started)
            self.assertTrue(instances[-1].aborted)
            self.assertLess(len(instances[-1].frames), 17)
            self.assertEqual(instances[-1].kwargs.get("samplerate"), 24000)
            self.assertEqual(instances[-1].kwargs.get("dtype"), "int16")
            kb2.close()

    def test_live_playback_uses_raw_output_stream_with_raw_bytes(self):
        """Live PCM16 bytes go to sd.RawOutputStream, never NumPy OutputStream."""
        # --- Phonon live path (no wav_output_dir -> sounddevice sink).
        sd_mod, instances = _fake_sounddevice()
        phonon = PhononSpeechBackend(ptts_module=_FakePtts(), sounddevice_module=sd_mod)
        seg = SpeechSegment(
            segment_id="s-phonon-live",
            kind="verified_early",
            text="Opened Calculator.",
            verified_t0=time.perf_counter(),
        )
        phonon.speak_async(seg, threading.Event())
        self.assertTrue(phonon.wait_idle(5.0))
        self.assertTrue(seg.spoken)
        self.assertEqual(seg.first_audio_timing_source, "pcm_first_frame")
        self.assertTrue(instances)
        self.assertEqual([i.kind for i in instances], ["raw"])
        stream = instances[0]
        self.assertTrue(stream.started)
        self.assertEqual(stream.kwargs.get("samplerate"), 24000)
        self.assertEqual(stream.kwargs.get("channels"), 1)
        self.assertEqual(stream.kwargs.get("dtype"), "int16")
        # 8000 samples of PCM16 mono == 16000 raw bytes, delivered in 80 ms
        # (3840-byte) frames: 4 full frames + 640-byte tail == 5 raw writes.
        self.assertEqual(sum(len(f) for f in stream.frames), 16000)
        self.assertEqual(len(stream.frames), 5)
        self.assertTrue(all(isinstance(f, bytes) and len(f) % 2 == 0 for f in stream.frames))
        self.assertTrue(all(0 < len(f) <= 3840 for f in stream.frames), [len(f) for f in stream.frames])
        phonon.close()

        # --- Kokoro live path.
        sd_mod2, instances2 = _fake_sounddevice()
        kokoro = KokoroSpeechBackend(
            kokoro_mlx_module=_FakeKokoroMlx(samples=_sine_samples(4800)),
            sounddevice_module=sd_mod2,
        )
        kseg = SpeechSegment(segment_id="s-kokoro-live", kind="verified_early", text="Opened Calculator.")
        kokoro.speak_async(kseg, threading.Event())
        self.assertTrue(kokoro.wait_idle(5.0))
        self.assertTrue(kseg.spoken)
        self.assertEqual(kseg.first_audio_timing_source, "pcm_first_frame")
        self.assertTrue(instances2)
        self.assertEqual([i.kind for i in instances2], ["raw"])
        stream2 = instances2[0]
        self.assertEqual(stream2.kwargs.get("samplerate"), 24000)
        self.assertEqual(stream2.kwargs.get("channels"), 1)
        self.assertEqual(stream2.kwargs.get("dtype"), "int16")
        self.assertEqual(sum(len(f) for f in stream2.frames), 9600)  # 4800 samples * 2 bytes
        kokoro.close()


# ---------------------------------------------------------------------------
# 3. Controller & LiveSession integration
# ---------------------------------------------------------------------------


class LiveSpeechTests(unittest.TestCase):
    def test_quiet_default_emits_no_speech_and_omits_receipt_field(self):
        session = sim_session()
        try:
            r = session.handle_request("open Calculator")
            self.assertIsNone(r.speech)
            self.assertNotIn("speech", r.to_dict())
            self.assertEqual(session.status()["speak"], "off")
            self.assertFalse(session.status()["speaking"])
            self.assertIsInstance(session.speaker.backend, NullSpeechBackend)
        finally:
            session.close()

    def test_dry_run_default_never_speaks_live_claims(self):
        for mode in ("dry_run", "fake"):
            with self.subTest(mode=mode):
                session = sim_session(mode)
                try:
                    r = session.handle_request("open Calculator")
                    summary = r.speech
                    self.assertIsNotNone(summary)
                    self.assertEqual(summary["mode"], mode)
                    self.assertEqual(summary["spoken_count"], 0)
                    self.assertGreaterEqual(summary["unverified_blocked_count"], 1)
                    self.assertTrue(summary["segments"])
                    for seg in summary["segments"]:
                        self.assertFalse(seg["spoken"])
                        self.assertEqual(seg["kind"], "dry_run_preview")
                        self.assertNotIn("Opened Calculator", seg["text"])
                    if mode == "fake":
                        self.assertEqual(session.speaker.backend.spoken_texts, [])
                        self.assertEqual(session.speaker.backend.calls, [])
                finally:
                    session.close()
        # A dry_run *policy* in a live session is also silent, never a claim.
        session, ledger, world = live_session(speak="dry_run", live=True)
        try:
            r = session.handle_request("open Calculator")
            summary = r.speech
            self.assertEqual(summary["mode"], "dry_run")
            self.assertEqual(summary["spoken_count"], 0)
            self.assertGreaterEqual(summary["unverified_blocked_count"], 1)
            self.assertTrue(all(not s["spoken"] for s in summary["segments"]))
            self.assertEqual(len(world.calls), 1)  # the action itself did run live
        finally:
            session.close()

    def test_early_first_phrase_starts_before_turn_finishes(self):
        world = World(delay_s=0.15, delay_after_first=True)
        session, ledger, world = live_session(world, speak="fake", live=True)
        try:
            r = session.handle_request("open Calculator and move it left")
            self.assertTrue(r.ok, [n.status for n in r.nodes])
            self.assertEqual([n.id for n in r.nodes], ["open_calculator", "window_left"])
            self.assertIsNotNone(world.second_end_t0)
            summary = r.speech
            self.assertIsNotNone(summary)
            early = [s for s in summary["segments"] if s["kind"] == "verified_early"]
            self.assertEqual(len(early), 1)
            self.assertEqual(early[0]["node_id"], "open_calculator")
            self.assertEqual(early[0]["text"], "Opened Calculator.")
            self.assertIsNotNone(early[0]["first_audio_t0"])
            self.assertIsNotNone(early[0]["verified_t0"])
            self.assertGreaterEqual(early[0]["first_audio_t0"], early[0]["verified_t0"])
            self.assertLess(early[0]["first_audio_t0"], world.second_end_t0)
            self.assertGreaterEqual(early[0]["verified_to_first_audio_ms"], 0.0)
            self.assertGreaterEqual(summary["verified_to_first_audio_ms"], 0.0)
            self.assertLess(summary["verified_to_first_audio_ms"], 150.0)
            session.speaker.wait_idle(2.0)
            kinds = [s["kind"] for s in summary["segments"]]
            self.assertIn("verified_early", kinds)
            self.assertIn("verified_final", kinds)
            self.assertTrue(all(s["spoken"] for s in summary["segments"]))
            self.assertEqual(summary["spoken_count"], 2)
        finally:
            session.close()

    def test_single_node_turn_does_not_duplicate_early_phrase(self):
        session, ledger, world = live_session(speak="fake", live=True)
        try:
            r = session.handle_request("open Calculator")
            self.assertTrue(r.ok)
            session.speaker.wait_idle(2.0)
            summary = r.speech
            self.assertEqual(len(summary["segments"]), 1)
            self.assertEqual(summary["segments"][0]["kind"], "verified_early")
            self.assertEqual(summary["segments"][0]["text"], "Opened Calculator.")
            self.assertEqual(summary["spoken_count"], 1)
            self.assertNotIn("verified_final", [s["kind"] for s in summary["segments"]])
        finally:
            session.close()

    def test_early_phrase_disabled_speaks_only_a_final_phrase(self):
        policy = SpeechPolicy(mode="fake", early_phrase=False)
        controller = build_speech_controller(policy)
        try:
            node = verified_dict("open_calculator", "open_app", key="calculator", effect="launch_app:Calculator")
            controller.begin_turn("t", epoch=0, clock=Clock())
            self.assertIsNone(controller.on_node_verified(node, verified_t0=time.perf_counter()))
            summary = controller.on_turn_complete(
                TurnReceipt(turn_id="t", mode="live", ok=True, nodes=[node]), verified_t0=time.perf_counter()
            )
            controller.wait_idle(2.0)
            self.assertEqual([s["kind"] for s in summary["segments"]], ["verified_final"])
            self.assertEqual(summary["segments"][0]["text"], "Opened Calculator.")
            self.assertFalse(summary["early_phrase_enabled"])
            self.assertEqual(summary["spoken_count"], 1)
        finally:
            controller.close()

    def test_refusal_and_confirmation_phrases(self):
        session, ledger, world = live_session(speak="fake", live=True)
        try:
            r = session.handle_request("delete all my notes")
            session.speaker.wait_idle(2.0)
            self.assertFalse(r.ok)
            self.assertEqual(world.calls, [])
            self.assertEqual(r.speech["segments"][0]["kind"], "refusal")
            self.assertEqual(r.speech["segments"][0]["text"], "Blocked: destructive action requires confirmation.")
            self.assertNotIn("Opened", r.speech["segments"][0]["text"])

            r2 = session.handle_request("click Nonexistent")
            session.speaker.wait_idle(2.0)
            self.assertFalse(r2.ok)
            self.assertTrue(any(s["kind"] == "confirmation" for s in r2.speech["segments"]))
            self.assertIn("Confirm before continuing?", [s["text"] for s in r2.speech["segments"]])
            self.assertEqual(world.calls, [])
        finally:
            session.close()

    def test_barge_in_stops_active_speech_via_live_interrupt(self):
        session, ledger, world = live_session(speak="fake", live=True)
        try:
            session.speaker.backend.duration_ms = 1000.0
            r = session.handle_request("open Calculator")
            self.assertTrue(wait_first_audio(session, 2.0))
            self.assertTrue(session.speaker.is_speaking())
            epoch = session.interrupt("barge_in")
            self.assertEqual(epoch, 1)
            self.assertTrue(session.speaker.wait_idle(1.0))
            self.assertFalse(session.speaker.is_speaking())
            summary = r.speech
            seg = summary["segments"][0]
            self.assertTrue(seg["interrupted"])
            self.assertEqual(seg["stop_reason"], "barge_in")
            self.assertIsNotNone(seg["barge_in_stop_ms"])
            self.assertGreaterEqual(seg["barge_in_stop_ms"], 0.0)
            self.assertIsNotNone(summary["barge_in_stop_ms"])
            self.assertGreaterEqual(summary["interrupted_count"], 1)
            self.assertEqual(summary["spoken_count"], 1)
            self.assertTrue(any(e.get("name") == "speech.barge_in" for e in r.clock["events"]))
            self.assertFalse(session.status()["speaking"])
        finally:
            session.close()

    def test_stop_now_drops_queued_segments(self):
        controller = build_speech_controller(SpeechPolicy(mode="fake"))
        try:
            controller.backend.duration_ms = 500.0
            controller.begin_turn("t", epoch=0)
            node1 = verified_dict("open_calculator", "open_app", key="calculator", effect="launch_app:Calculator")
            node2 = verified_dict("window_left", "set_window", key="calculator")
            controller.on_node_verified(node1, verified_t0=time.perf_counter())
            summary = controller.on_turn_complete(
                TurnReceipt(turn_id="t", mode="live", ok=True, nodes=[node1, node2]),
                verified_t0=time.perf_counter(),
            )
            # Wait until the early phrase is genuinely active: the final phrase
            # is then still queued behind it (duration 500 ms).
            self.assertTrue(wait_until(lambda: bool(controller.backend.spoken_texts), 2.0))
            self.assertEqual(len(summary["segments"]), 2)
            ms = controller.stop_now("barge_in")
            self.assertGreater(ms, 0.0)
            self.assertTrue(controller.wait_idle(1.0))
            early, final = summary["segments"]
            self.assertTrue(early["interrupted"])
            self.assertTrue(final["interrupted"])
            self.assertEqual(final["stop_reason"], "barge_in")
            self.assertFalse(final["spoken"])
            self.assertEqual(controller.backend.spoken_texts, ["Opened Calculator."])
        finally:
            controller.close()

    def test_stop_now_before_speak_async_never_starts_cancelled_audio(self):
        """Deterministic race: stop_now() after pop, before backend.speak_async()."""
        entered = threading.Event()
        release = threading.Event()

        class _PausingController(SpeechController):
            def _run_job(self, job):
                # Pause right after _worker_main popped the job into
                # _active_job (cancel_event exists) and before _run_job's
                # pre-start cancellation check / backend.speak_async call.
                entered.set()
                release.wait(5.0)
                return super()._run_job(job)

        backend = FakeSpeechBackend()
        controller = _PausingController(SpeechPolicy(mode="fake"), backend=backend)
        try:
            controller.begin_turn("t", epoch=0)
            node = verified_dict("open_calculator", "open_app", key="calculator", effect="launch_app:Calculator")
            seg = controller.on_node_verified(node, verified_t0=time.perf_counter())
            self.assertIsNotNone(seg)
            self.assertTrue(entered.wait(5.0))
            active = controller._active_job
            self.assertIsNotNone(active)
            self.assertIsNotNone(active.cancel_event)
            self.assertFalse(active.cancel_event.is_set())
            self.assertFalse(seg.spoken)
            self.assertEqual(backend.calls, [])

            ms = controller.stop_now("barge_in")
            self.assertGreaterEqual(ms, 0.0)
            # stop_now() must signal the pre-start cancel event under the lock.
            self.assertTrue(active.cancel_event.is_set())
            self.assertTrue(seg.interrupted)
            self.assertEqual(seg.stop_reason, "barge_in")

            release.set()  # let _run_job resume: it must abort before speak_async
            self.assertTrue(controller.wait_idle(2.0))
            self.assertEqual(backend.calls, [])
            self.assertEqual(backend.spoken_texts, [])
            self.assertFalse(seg.spoken)
            self.assertTrue(seg.interrupted)
            self.assertEqual(seg.stop_reason, "barge_in")
            self.assertEqual(seg.barge_in_stop_ms, 0.0)
            self.assertIsNone(controller._active_job)
        finally:
            release.set()
            controller.close()

    def test_epoch_check_blocks_stale_segments(self):
        epoch = CancelEpoch()
        controller = build_speech_controller(SpeechPolicy(mode="fake"), cancel_epoch=epoch)
        try:
            node = verified_dict("open_calculator", "open_app", key="calculator")
            controller.begin_turn("t", epoch=epoch.epoch, clock=Clock())
            epoch.bump()
            self.assertIsNone(controller.on_node_verified(node, verified_t0=time.perf_counter()))
            summary = controller.on_turn_complete(
                TurnReceipt(turn_id="t", mode="live", ok=True, nodes=[node]), verified_t0=time.perf_counter()
            )
            controller.wait_idle(1.0)
            self.assertFalse(any(s["spoken"] for s in summary["segments"]))
            self.assertTrue(all(s["stop_reason"] == "stale_epoch" for s in summary["segments"]))
            self.assertEqual(controller.backend.spoken_texts, [])
        finally:
            controller.close()

    def test_open_mic_echo_guard_mutes_live_speaker(self):
        controller = build_speech_controller(SpeechPolicy(mode="fake", mute_when_mic_open=True))
        try:
            node = verified_dict("open_calculator", "open_app", key="calculator", effect="launch_app:Calculator")
            controller.set_mic_open(True)
            controller.begin_turn("t1", epoch=0, clock=Clock())
            controller.on_node_verified(node, verified_t0=time.perf_counter())
            summary = controller.on_turn_complete(
                TurnReceipt(turn_id="t1", mode="live", ok=True, nodes=[node]),
                verified_t0=time.perf_counter(),
            )
            controller.wait_idle(1.0)
            self.assertEqual(summary["muted_reason"], "mic_open")
            self.assertEqual(summary["spoken_count"], 0)
            self.assertEqual(controller.backend.spoken_texts, [])
            self.assertTrue(summary["segments"])
            self.assertTrue(all(not s["spoken"] for s in summary["segments"]))
            self.assertTrue(any(s["stop_reason"] == "mic_open" for s in summary["segments"]))

            controller.set_mic_open(False)
            controller.begin_turn("t2", epoch=0, clock=Clock())
            controller.on_node_verified(node, verified_t0=time.perf_counter())
            summary2 = controller.on_turn_complete(
                TurnReceipt(turn_id="t2", mode="live", ok=True, nodes=[node]),
                verified_t0=time.perf_counter(),
            )
            controller.wait_idle(2.0)
            self.assertIsNone(summary2["muted_reason"])
            self.assertEqual(summary2["spoken_count"], 1)
            self.assertEqual(controller.backend.spoken_texts, ["Opened Calculator."])

            # An open mic that starts *mid-speech* stops the live speaker too.
            controller.backend.duration_ms = 500.0
            controller.begin_turn("t3", epoch=0, clock=Clock())
            controller.on_node_verified(node, verified_t0=time.perf_counter())
            summary3 = controller.on_turn_complete(
                TurnReceipt(turn_id="t3", mode="live", ok=True, nodes=[node]),
                verified_t0=time.perf_counter(),
            )
            self.assertTrue(wait_until(lambda: len(controller.backend.spoken_texts) >= 2, 2.0))
            controller.set_mic_open(True)
            controller.wait_idle(1.0)
            self.assertEqual(summary3["muted_reason"], "mic_open")
            self.assertTrue(summary3["segments"][0]["interrupted"])
            self.assertEqual(summary3["segments"][0]["stop_reason"], "mic_open")
        finally:
            controller.close()

    def test_live_mic_pipeline_opens_and_resets_mic_guard(self):
        session, ledger, world = live_session(speak="fake", live=True)
        try:
            with tempfile.TemporaryDirectory() as td:
                wav = write_wav(os.path.join(td, "u.wav"), tone_pcm(200) + silence_pcm(250))
                pipeline = VoicePipeline(
                    session,
                    InputFakeSpeechBackend(final_only_script("open Calculator")),
                    source_kind="live_mic",
                )
                receipts = pipeline.process_audio(WavAudioSource(wav))
            self.assertEqual(len(receipts), 1)
            r = receipts[0]
            self.assertTrue(r.ok)
            self.assertEqual(r.speech["muted_reason"], "mic_open")
            self.assertEqual(r.speech["spoken_count"], 0)
            self.assertFalse(session.speaker._mic_open)
            self.assertEqual(session.speaker.backend.spoken_texts, [])
            self.assertTrue(any(s["stop_reason"] == "mic_open" for s in r.speech["segments"]))
        finally:
            session.close()

    def test_muted_mic_guard_can_be_explicitly_disabled(self):
        controller = build_speech_controller(SpeechPolicy(mode="fake", mute_when_mic_open=False))
        try:
            controller.set_mic_open(True)
            node = verified_dict("open_calculator", "open_app", key="calculator")
            controller.begin_turn("t", epoch=0, clock=Clock())
            controller.on_node_verified(node, verified_t0=time.perf_counter())
            summary = controller.on_turn_complete(
                TurnReceipt(turn_id="t", mode="live", ok=True, nodes=[node]), verified_t0=time.perf_counter()
            )
            controller.wait_idle(2.0)
            self.assertIsNone(summary["muted_reason"])
            self.assertEqual(summary["spoken_count"], 1)
        finally:
            controller.close()

    def test_live_status_and_speech_summary_shape(self):
        session, ledger, world = live_session(speak="fake", live=True)
        try:
            self.assertEqual(session.status()["speak"], "fake")
            self.assertFalse(session.status()["speaking"])
            r = session.handle_request("open Calculator")
            summary = r.speech
            for key in (
                "mode", "backend", "quiet_default", "early_phrase_enabled", "muted_reason",
                "segments", "verified_to_first_audio_ms", "barge_in_stop_ms", "spoken_count",
                "interrupted_count", "sensitive_redacted_count", "unverified_blocked_count",
            ):
                self.assertIn(key, summary)
            self.assertEqual(summary["mode"], "fake")
            self.assertEqual(summary["backend"], "FakeSpeechBackend")
            self.assertTrue(summary["quiet_default"])
            self.assertTrue(summary["early_phrase_enabled"])
            self.assertIsNone(summary["muted_reason"])
            self.assertIsNone(summary["barge_in_stop_ms"])
            self.assertEqual(summary["interrupted_count"], 0)
            self.assertEqual(summary["sensitive_redacted_count"], 0)
            self.assertEqual(summary["unverified_blocked_count"], 0)
            json.dumps(r.to_dict())
        finally:
            session.close()

    def test_voice_pipeline_speech_start_barge_in_after_turn_completed(self):
        session, ledger, world = live_session(speak="fake", live=True)
        try:
            session.speaker.backend.duration_ms = 1000.0
            prior = session.handle_request("open Calculator")
            self.assertTrue(prior.ok)
            self.assertTrue(wait_first_audio(session, 2.0))
            self.assertIsNone(session.buffer.in_flight)
            self.assertTrue(session.speaker.is_speaking())

            stop_event = threading.Event()
            events = []
            with tempfile.TemporaryDirectory() as td:
                wav = write_wav(os.path.join(td, "barge.wav"), tone_pcm(200) + silence_pcm(250))
                pipeline = VoicePipeline(
                    session,
                    InputFakeSpeechBackend(final_only_script("open Notes")),
                    source_kind="fake_asr",
                )
                def _on_event(ev):
                    events.append(ev)
                    if ev.get("type") == "speech_start":
                        stop_event.set()

                pipeline.on_event = _on_event
                receipts = pipeline.process_audio(WavAudioSource(wav), stop_event=stop_event)
            self.assertEqual(receipts, [])
            starts = [e for e in events if e.get("type") == "speech_start"]
            self.assertTrue(starts)
            self.assertTrue(starts[0]["speech_barge_in"])
            self.assertIsNotNone(starts[0]["barge_in_stop_ms"])
            self.assertGreaterEqual(starts[0]["barge_in_stop_ms"], 0.0)
            self.assertTrue(session.speaker.wait_idle(1.0))
            self.assertFalse(session.speaker.is_speaking())
            seg = prior.speech["segments"][0]
            self.assertTrue(seg["interrupted"])
            self.assertEqual(seg["stop_reason"], "barge_in")
            self.assertIsNotNone(seg["barge_in_stop_ms"])
            self.assertIsNotNone(prior.speech["barge_in_stop_ms"])
            self.assertTrue(any(e.get("name") == "speech.barge_in" for e in prior.clock["events"]))
        finally:
            session.close()

    def test_voice_pipeline_spoken_cancel_stops_speech(self):
        session, ledger, world = live_session(speak="fake", live=True)
        try:
            session.speaker.backend.duration_ms = 1000.0
            prior = session.handle_request("open Calculator")
            self.assertTrue(prior.ok)
            self.assertTrue(wait_first_audio(session, 2.0))
            self.assertTrue(session.speaker.is_speaking())

            backend = InputFakeSpeechBackend(final_only_script("stop"))
            pipeline = VoicePipeline(session, backend, source_kind="fake_asr")
            telemetry = EndpointTelemetry(source_kind="fake_asr")
            now = time.perf_counter()
            ev = {
                "endpoint_t0": now,
                "speech_start_t0": now - 0.1,
                "last_audible_t0": now - 0.05,
                "reason": "test",
                "speech_ms": 100.0,
                "mode": "fixed",
            }
            receipt = pipeline._finish_utterance(ev, {"uid": "u-cancel", "telemetry": telemetry})
            self.assertIsNotNone(receipt)
            self.assertTrue(receipt.cancelled)
            self.assertEqual(receipt.planner_source, "voice_cancel")
            self.assertTrue(receipt.voice["cancelled_by_voice"])
            self.assertTrue(receipt.voice["speech_barge_in"])
            self.assertIsNotNone(receipt.voice["barge_in_stop_ms"])
            self.assertTrue(session.speaker.wait_idle(1.0))
            self.assertFalse(session.speaker.is_speaking())
            seg = prior.speech["segments"][0]
            self.assertTrue(seg["interrupted"])
            self.assertEqual(seg["stop_reason"], "cancel_phrase")
            self.assertIsNotNone(seg["barge_in_stop_ms"])
        finally:
            session.close()

    def test_voice_pipeline_final_cancel_after_speech_start_still_cancels(self):
        """A full pipeline utterance that says 'stop' cancels the prior turn."""
        session, ledger, world = live_session(speak="fake", live=True)
        try:
            session.speaker.backend.duration_ms = 1000.0
            prior = session.handle_request("open Calculator")
            self.assertTrue(wait_first_audio(session, 2.0))
            with tempfile.TemporaryDirectory() as td:
                wav = write_wav(os.path.join(td, "stop.wav"), tone_pcm(200) + silence_pcm(300))
                pipeline = VoicePipeline(
                    session,
                    InputFakeSpeechBackend(final_only_script("stop")),
                    source_kind="fake_asr",
                )
                receipts = pipeline.process_audio(WavAudioSource(wav))
            self.assertEqual(len(receipts), 1)
            self.assertTrue(receipts[0].cancelled)
            self.assertTrue(receipts[0].voice["cancelled_by_voice"])
            self.assertFalse(session.speaker.is_speaking())
            self.assertTrue(prior.speech["segments"][0]["interrupted"])
        finally:
            session.close()


# ---------------------------------------------------------------------------
# 4. CLI / demo smoke
# ---------------------------------------------------------------------------


class CliAndDemoTests(unittest.TestCase):
    def _run(self, argv, *, timeout=90):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        env.pop("TIDE_DRIFT_SOURCE", None)
        return subprocess.run(
            [sys.executable, *argv],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def test_tide_speak_check_cli_is_valid_quiet_json(self):
        proc = self._run(["-m", "tide.speak", "--check"])
        self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
        info = json.loads(proc.stdout)
        self.assertTrue(info["quiet_default"])
        self.assertTrue(info["macos_tts_disallowed"])
        for key in (
            "phonon_available",
            "kokoro_mlx_available",
            "kokoro_onnx_available",
            "sounddevice_available",
            "recommended_backend",
        ):
            self.assertIn(key, info)
        self.assertEqual(info["default_mode"], "off")
        self.assertIn("fake", info["modes"])
        self.assertEqual(info["modes"], list(SPEAK_MODES))

    def test_tide_voice_check_includes_tts(self):
        proc = self._run(["-m", "tide.voice", "--check"])
        self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
        info = json.loads(proc.stdout)
        self.assertIn("tts", info)
        tts = info["tts"]
        self.assertTrue(tts["macos_tts_disallowed"])
        for key in (
            "phonon_available",
            "kokoro_mlx_available",
            "kokoro_onnx_available",
            "sounddevice_available",
            "recommended_backend",
        ):
            self.assertIn(key, tts)

    def test_speak_cli_fake_text_and_quiet_off(self):
        proc = self._run(["-m", "tide.speak", "--speak", "fake", "--text", "Hello there"])
        self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["spoken"])
        self.assertEqual(payload["segment"]["kind"], "cli")
        self.assertEqual(payload["segment"]["text"], "Hello there")
        self.assertEqual(payload["mode"], "fake")

        off = self._run(["-m", "tide.speak", "--speak", "off", "--text", "Hello there"])
        self.assertEqual(off.returncode, 0, off.stderr[-1000:])
        payload_off = json.loads(off.stdout)
        self.assertFalse(payload_off["spoken"])
        self.assertTrue(payload_off["quiet_default"])

    def test_speak_cli_auto_reports_missing_neural_runtime(self):
        info = speak_mod.probe()
        if info["phonon_available"] or info["kokoro_mlx_available"] or info["kokoro_onnx_available"]:
            self.skipTest("a neural runtime is installed; missing-runtime error path not applicable")
        proc = self._run(["-m", "tide.speak", "--speak", "auto", "--text", "Hello there"])
        self.assertEqual(proc.returncode, 1, proc.stderr[-1000:])
        payload = json.loads(proc.stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("pip install ptts sounddevice", payload["error"])
        self.assertIn("kokoro", payload["error"])

    def test_live_cli_sim_fake_stays_dry_run_and_dry_run_never_claims(self):
        proc = self._run(["-m", "tide.live", "--sim", "--request", "open Calculator", "--speak", "fake"])
        self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
        summary = json.loads(proc.stdout)
        receipt = summary["receipts"][0]
        self.assertEqual(receipt["mode"], "dry-run")
        sp = receipt["speech"]
        self.assertEqual(sp["spoken_count"], 0)
        self.assertGreaterEqual(sp["unverified_blocked_count"], 1)
        self.assertTrue(all(not s["spoken"] for s in sp["segments"]))
        self.assertTrue(all(s["kind"] == "dry_run_preview" for s in sp["segments"]))

        off = self._run(["-m", "tide.live", "--sim", "--request", "open Calculator"])
        self.assertEqual(off.returncode, 0, off.stderr[-1000:])
        self.assertNotIn("speech", json.loads(off.stdout)["receipts"][0])

    def test_duplex_demo_offline_smoke_all_six_scenarios(self):
        proc = self._run([str(ROOT / "examples" / "duplex_voice_demo.py")], timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stdout[-2000:] + proc.stderr[-2000:])
        self.assertIn("all_passed", proc.stdout)
        starts = [line for line in proc.stdout.splitlines() if line.startswith("PASS ")]
        self.assertEqual(len(starts), 6, proc.stdout[-2000:])
        for name in (
            "quiet_default", "early_phrase", "refusal_confirmation",
            "sensitive_redaction", "unverified_guard", "barge_in_cutoff",
        ):
            self.assertIn(name, proc.stdout)
        # The JSON metrics block is valid and reports all six.
        json_start = proc.stdout.rfind("\n{")
        payload = json.loads(proc.stdout[json_start:])
        self.assertTrue(payload["all_passed"])
        self.assertEqual(set(payload["scenarios"]), {
            "quiet_default", "early_phrase", "refusal_confirmation",
            "sensitive_redaction", "unverified_guard", "barge_in_cutoff",
        })

    def test_duplex_demo_neural_skips_cleanly_without_runtime(self):
        info = speak_mod.probe()
        if info["phonon_available"] or info["kokoro_mlx_available"] or info["kokoro_onnx_available"]:
            self.skipTest("a neural runtime is installed; skip-path assertion only applies when unavailable")
        proc = self._run(
            [str(ROOT / "examples" / "duplex_voice_demo.py"), "--neural", "auto"], timeout=120
        )
        self.assertEqual(proc.returncode, 0, proc.stdout[-2000:] + proc.stderr[-2000:])
        payload = json.loads(proc.stdout.strip())
        neural = payload["neural"]
        self.assertTrue(neural["skipped"])
        self.assertFalse(neural["installed"])
        self.assertFalse(neural["ok"])
        self.assertIn("No local neural TTS runtime is installed", neural["note"])
        self.assertIn("pip install", neural["install"])
        self.assertNotIn("say_file", proc.stdout)

    def test_cli_and_demo_smoke(self):
        """Plan-named smoke: speak --check, voice --check, and offline demo."""
        speak_proc = self._run(["-m", "tide.speak", "--check"])
        self.assertEqual(speak_proc.returncode, 0, speak_proc.stderr[-1000:])
        speak_info = json.loads(speak_proc.stdout)
        self.assertTrue(speak_info["quiet_default"])
        self.assertTrue(speak_info["macos_tts_disallowed"])
        voice_proc = self._run(["-m", "tide.voice", "--check"])
        self.assertEqual(voice_proc.returncode, 0, voice_proc.stderr[-1000:])
        self.assertIn("tts", json.loads(voice_proc.stdout))
        demo_proc = self._run([str(ROOT / "examples" / "duplex_voice_demo.py")], timeout=120)
        self.assertEqual(demo_proc.returncode, 0, demo_proc.stdout[-1000:] + demo_proc.stderr[-1000:])
        self.assertIn("all_passed", demo_proc.stdout)
        self.assertEqual(demo_proc.stdout.count("\nPASS ") + (1 if demo_proc.stdout.startswith("PASS ") else 0), 6)

if __name__ == "__main__":
    unittest.main()
