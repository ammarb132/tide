"""tide.voice — local speech front-end: VAD, endpointing, streaming partials, barge-in.

Round 4 of docs/V2_FULL_CONTROL.md.  This module is **pure stdlib at import
time**: numpy / sounddevice / mlx / Drift are only touched inside the lazy
``DriftSpeechBackend`` / ``MicAudioSource`` / ``probe`` code paths.

    AudioChunk -> EnergyVAD -> EndpointDetector -> SpeechBackend (partials)
        -> StreamIntentBuffer (read-only hypotheses, zero dispatch)
        -> final -> LiveSession.handle_chunk(voice_meta=...) -> TurnReceipt.voice

Safety invariants
-----------------
* Partials are hypotheses only.  They call ``plan_fn`` and never dispatch.
* A spoken cancel phrase (``stop`` / ``cancel`` / ``never mind`` ...) bumps the
  shared ``CancelEpoch`` and sends zero Drift calls.
* Speech onset while a turn is in flight calls
  ``StreamIntentBuffer.on_speech_start(cancel_epoch)`` -> barge-in bump.
* The endpoint anchor is the **last audible speech frame** (``last_audible_t0``),
  not the time the endpointer happened to commit (``endpoint_t0``).
* Dry-run is the default everywhere.  ``--live`` requires ``--mac`` plus
  Accessibility trust.
* The microphone path never fakes audio: denied/undetermined permission or a
  missing input device raises ``PermissionError`` / ``RuntimeError``.

Step 0 — read-only discovery of Drift's local speech engine (2026-12-17)
-----------------------------------------------------------------------
Drift checkout: ``$TIDE_DRIFT_SOURCE`` or the sibling ``../drift``.  Nothing in
Drift was modified; the facts below were read from its source and verified in
the Ghosthand venv (``~/Library/Application Support/Ghosthand/.venv``).

* ``desktop/voice.py`` (611 lines) — the speech engine:
  ``RATE = 16_000``, ``BLOCK = RATE // 50 = 320`` samples (20 ms), ``END_FRAMES
  = 10`` (200 ms of quiet commits a short command), ``PREVIEW_FRAMES = 4``,
  ``FAST_FRAMES = 9``, ``TASK_FRAMES = 26`` (520 ms clause pause), ``MAX_FRAMES
  = 750`` (15 s cap).
  - ``Segmenter.feed(frame: bytes, *, task_mode=False, waiting=False)`` —
    webrtcvad ``Vad(2)`` + an energy gate; returns ``np.ndarray`` samples or
    ``None``.  ``Microphone`` wraps ``sounddevice.RawInputStream(samplerate=
    16000, channels=1, blocksize=320, dtype='int16')``; its audio callback only
    copies PCM into a deque.
  - ``voice.transcribe(samples: np.ndarray float32 mono) -> str`` is the final
    transcriber.  It does ``align_start`` then ``_decode`` then
    ``read_command``.  ``voice.warmup(bits=8)`` loads and (optionally)
    quantises the model once.  ``voice.snapshot_path()`` resolves
    ``HF_HOME/hub/models--mlx-community--whisper-base.en-mlx/snapshots/<rev>/
    weights.npz``.
  - ``Microphone.preview()`` / ``in_progress()`` expose poll-based *preview*
    frames (the app turns them into partial text with
    ``voice.transcribe(frames, choices=True)``).  **There is no callback
    streaming ASR API**; Drift's partials are poll-based.  Tide therefore
    drives its own rolling-buffer partials through the same decode path
    (``voice._decode`` + ``voice.read_command``) at ``partial_interval_ms``.
  - ``desktop/acoustic.py``: ``decode(samples, path, prompt)`` -> dict with
    ``text``/``segments[0].avg_logprob|no_speech_prob|compression_ratio`` and
    ``features``; ``mel_input(samples, path)``; ``result(answer)``.
    ``desktop/speech_compute.py``: ``decode(model, data, prompt,
    sample_len=None)`` (the fast greedy path used by acoustic.decode).
  - ``desktop/wake.py``: ``Detector`` (sherpa_onnx keyword spotter, not used
    here); ``desktop/mic_input.py``: optional Apple echo-processing input.
* Audio format: **16 kHz mono int16 PCM**, 320-sample (640-byte) blocks;
  ``voice.transcribe`` takes ``np.float32`` in [-1, 1] (samples / 32768.0).
* Ghosthand venv has: numpy, sounddevice 0.5.6, webrtcvad-wheels 2.0.14.post1,
  mlx 0.32.5, mlx-whisper 0.4.3, sherpa_onnx 2.0.4, torch 2.15.0, pyobjc
  (AppKit/Quartz/Cocoa 13.1).  There is **no** PyObjC AVFoundation module;
  ``AVCaptureDevice.authorizationStatusForMediaType_("soun")`` is reachable
  through the Objective-C runtime after loading AVFoundation.framework, which
  is what ``mic_permission()`` does (read-only, never prompts).
* Model weights are present under
  ``~/Library/Application Support/Ghosthand/models/hub/...``.  Ghosthand's
  ``start.py`` sets ``HF_HOME`` to that ``models`` directory; when ``HF_HOME``
  is unset Tide defaults it to the same home-relative directory if it exists.
* Observed at discovery: ``mic_permission = not_determined``, two input devices
  (sounddevice), zero microphone capture performed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import queue
import re
import struct
import sys
import threading
import time
import wave
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Protocol

from .drift_engine import _default_drift_source
from .live import LiveSession, TurnReceipt
from .protocol import validate_plan_dict
from .stream import StreamIntentBuffer, TranscriptChunk
from .timeline import Clock
from .speak import SPEAK_MODES as _SPEAK_MODES
from .speak import probe as _speak_probe

__all__ = [
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_FRAME_MS",
    "CANCEL_PHRASES",
    "is_cancel_utterance",
    "AudioChunk",
    "EndpointTelemetry",
    "pcm16_rms",
    "EnergyVAD",
    "EndpointDetector",
    "WavAudioSource",
    "MicAudioSource",
    "SpeechBackend",
    "FakeSpeechBackend",
    "DriftSpeechBackend",
    "VoicePipeline",
    "is_actionable_plan",
    "mic_permission",
    "probe",
    "main",
]

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_FRAME_MS = 20
DEFAULT_FRAME_SAMPLES = DEFAULT_SAMPLE_RATE * DEFAULT_FRAME_MS // 1000  # 320
DEFAULT_FRAME_BYTES = DEFAULT_FRAME_SAMPLES * 2  # 640
#: Spoken cancel phrases — matched only as the WHOLE utterance.
CANCEL_PHRASES = frozenset(
    {"stop", "cancel", "abort", "never mind", "nevermind", "stop that", "cancel that"}
)
_EDGE_PUNCT = " \t\r\n.,!?;:\"'\u201c\u201d\u2018\u2019\u2026-"


def _normalize_utterance(text: str) -> str:
    """Case/punctuation-insensitive utterance normalisation (whole-string only)."""
    s = str(text or "").strip().lower()
    s = s.strip(_EDGE_PUNCT)
    s = re.sub(r"\s+", " ", s)
    return s.strip(_EDGE_PUNCT)


def is_cancel_utterance(text: str) -> bool:
    """True only for an exact cancel phrase (``"stop"``, ``"never mind."``).

    ``"type 'stop'"`` / ``"open StopWatch"`` are NOT cancel: the whole utterance
    must be the phrase, so dictation and app names are never misread as cancel.
    """
    return _normalize_utterance(text) in CANCEL_PHRASES


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AudioChunk:
    """One block of raw audio on the shared monotonic timeline."""

    t_ms: int
    pcm16: bytes
    sample_rate: int = DEFAULT_SAMPLE_RATE
    channels: int = 1
    monotonic_t: float | None = None

    @property
    def duration_ms(self) -> float:
        rate = self.sample_rate or DEFAULT_SAMPLE_RATE
        frames = len(self.pcm16) // (2 * max(1, int(self.channels)))
        return frames * 1000.0 / float(rate)


@dataclass
class EndpointTelemetry:
    """Additive ``TurnReceipt.voice`` payload (all times on time.perf_counter)."""

    source_kind: str = "fake_asr"  # fake_asr | wav_fixture | synth_speech | live_mic
    endpoint_mode: str = "fixed"  # fixed | adaptive
    speech_start_t0: float | None = None
    last_audible_t0: float | None = None
    endpoint_t0: float | None = None
    asr_final_t0: float | None = None
    quiet_tail_ms: float | None = None
    asr_final_ms: float | None = None
    partials_emitted: int = 0
    stable_partials: int = 0
    barge_in: bool = False
    cancelled_by_voice: bool = False
    # Additive (round 7): only serialized when voice actually interrupted TTS.
    speech_barge_in: bool = False
    barge_in_stop_ms: float | None = None
    # Additive (round 12): streaming-intent telemetry, omitted when all None.
    intent_first_trigger_ms: float | None = None
    intent_trigger_tier: str | None = None
    intent_confidence: float | None = None

    def to_dict(self) -> dict:
        out: dict = {}
        for name in (
            "source_kind",
            "endpoint_mode",
            "speech_start_t0",
            "last_audible_t0",
            "endpoint_t0",
            "asr_final_t0",
            "quiet_tail_ms",
            "asr_final_ms",
            "partials_emitted",
            "stable_partials",
            "barge_in",
            "cancelled_by_voice",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or value is None or isinstance(value, str):
                out[name] = value
            elif isinstance(value, int):
                out[name] = int(value)
            else:
                out[name] = round(float(value), 3)
        if self.speech_barge_in or self.barge_in_stop_ms is not None:
            out["speech_barge_in"] = bool(self.speech_barge_in)
            out["barge_in_stop_ms"] = (
                None if self.barge_in_stop_ms is None else round(float(self.barge_in_stop_ms), 3)
            )
        if (
            self.intent_first_trigger_ms is not None
            or self.intent_trigger_tier is not None
            or self.intent_confidence is not None
        ):
            out["intent_first_trigger_ms"] = (
                None if self.intent_first_trigger_ms is None else round(float(self.intent_first_trigger_ms), 3)
            )
            out["intent_trigger_tier"] = self.intent_trigger_tier
            out["intent_confidence"] = (
                None if self.intent_confidence is None else round(float(self.intent_confidence), 6)
            )
        return out


def pcm16_rms(pcm16: bytes) -> float:
    """Root-mean-square of little-endian int16 PCM, normalised to [0.0, 1.0]."""
    n = len(pcm16) // 2
    if n <= 0:
        return 0.0
    total = 0
    for (sample,) in struct.iter_unpack("<h", pcm16[: n * 2]):
        total += sample * sample
    return math.sqrt(total / float(n)) / 32768.0


# ---------------------------------------------------------------------------
# VAD + endpointing
# ---------------------------------------------------------------------------


class EnergyVAD:
    """Deterministic energy VAD with a short hangover (silence after speech)."""

    def __init__(self, threshold: float = 0.015, hangover_frames: int = 2):
        if threshold <= 0:
            raise ValueError("threshold must be > 0")
        self.threshold = float(threshold)
        self.hangover_frames = max(0, int(hangover_frames))
        self._hangover_left = 0
        self.last_rms = 0.0

    def reset(self) -> None:
        self._hangover_left = 0
        self.last_rms = 0.0

    def is_loud(self, chunk: AudioChunk) -> bool:
        """Raw energy test for this frame only (no hangover)."""
        self.last_rms = pcm16_rms(chunk.pcm16)
        return self.last_rms >= self.threshold

    def is_speech(self, chunk: AudioChunk) -> bool:
        """Speech classification, continuing for ``hangover_frames`` quiet frames."""
        if self.is_loud(chunk):
            self._hangover_left = self.hangover_frames
            return True
        if self._hangover_left > 0:
            self._hangover_left -= 1
            return True
        return False

    def classify(self, chunk: AudioChunk) -> bool:
        return self.is_speech(chunk)


def is_actionable_plan(plan) -> bool:
    """A valid, non-empty, non-``ask`` plan (used to allow the adaptive tail)."""
    if not isinstance(plan, dict):
        return False
    nodes = plan.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        return False
    try:
        if validate_plan_dict(plan):
            return False
    except Exception:
        return False
    for node in nodes:
        if not isinstance(node, dict):
            return False
        action = node.get("action")
        if not isinstance(action, dict):
            return False
        if action.get("op") == "ask":
            return False
    return True


class EndpointDetector:
    """IDLE -> SPEAKING -> COMMITTED endpoint state machine.

    ``feed(chunk)`` returns a list of event dicts:

    * ``{"type": "speech_start", "t0": ...}`` on IDLE -> SPEAKING
    * ``{"type": "endpoint", "endpoint_t0", "speech_start_t0",
       "last_audible_t0", "quiet_tail_ms", "mode", "reason", "speech_ms"}``
    * ``{"type": "dropped", "reason": "below_min_speech"}`` for a blip

    The quiet tail is ``adaptive_tail_ms`` only when adaptive=True **and**
    ``stable_partials >= min_stable_partials`` **and** ``last_conf >= min_conf``
    **and** the last hypothesis was an actionable non-ask plan; otherwise the
    full ``fixed_tail_ms`` is waited so a mid-sentence pause is never clipped.
    """

    IDLE = "idle"
    SPEAKING = "speaking"
    COMMITTED = "committed"

    def __init__(
        self,
        vad=None,
        *,
        fixed_tail_ms: float = 200.0,
        adaptive: bool = False,
        adaptive_tail_ms: float = 100.0,
        min_speech_ms: float = 120.0,
        max_utterance_ms: float = 15000.0,
        min_stable_partials: int = 2,
        min_conf: float = 0.85,
    ):
        self.vad = vad if vad is not None else EnergyVAD()
        self.fixed_tail_ms = float(fixed_tail_ms)
        self.adaptive = bool(adaptive)
        self.adaptive_tail_ms = float(adaptive_tail_ms)
        self.min_speech_ms = float(min_speech_ms)
        self.max_utterance_ms = float(max_utterance_ms)
        self.min_stable_partials = int(min_stable_partials)
        self.min_conf = float(min_conf)
        self.state = self.IDLE
        self.speech_start_t0: float | None = None
        self.last_audible_t0: float | None = None
        self.endpoint_t0: float | None = None
        self.speech_ms = 0.0
        self.stable_partials = 0
        self.last_conf = 0.0
        self.last_actionable = False
        self.last_quiet_tail_ms: float | None = None
        self.last_mode: str = "fixed"
        self.last_reason: str | None = None
        self._last_t: float | None = None

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _chunk_t(chunk: AudioChunk) -> float:
        if chunk.monotonic_t is not None:
            return float(chunk.monotonic_t)
        return float(chunk.t_ms) / 1000.0

    def reset(self) -> None:
        self.state = self.IDLE
        self.speech_start_t0 = None
        self.last_audible_t0 = None
        self.endpoint_t0 = None
        self.speech_ms = 0.0
        self.stable_partials = 0
        self.last_conf = 0.0
        self.last_actionable = False
        self.last_quiet_tail_ms = None
        self.last_mode = "fixed"
        self.last_reason = None
        self._last_t = None
        try:
            self.vad.reset()
        except Exception:
            pass

    def update_hypothesis(self, stable_partials: int, conf: float, is_actionable: bool) -> None:
        """Record the latest partial hypothesis (stability / confidence / shape)."""
        self.stable_partials = int(stable_partials or 0)
        self.last_conf = float(conf or 0.0)
        self.last_actionable = bool(is_actionable)

    def effective_tail_ms(self) -> float:
        if (
            self.adaptive
            and self.stable_partials >= self.min_stable_partials
            and self.last_conf >= self.min_conf
            and self.last_actionable
        ):
            return self.adaptive_tail_ms
        return self.fixed_tail_ms

    # -- state machine -------------------------------------------------------
    def _commit(self, t: float, reason: str) -> dict:
        quiet = round(max(0.0, (t - (self.last_audible_t0 or t)) * 1000.0), 3)
        mode = "adaptive" if self.effective_tail_ms() == self.adaptive_tail_ms and self.adaptive else "fixed"
        event = {
            "type": "endpoint",
            "endpoint_t0": t,
            "t0": t,
            "speech_start_t0": self.speech_start_t0,
            "last_audible_t0": self.last_audible_t0,
            "quiet_tail_ms": quiet,
            "speech_ms": round(self.speech_ms, 3),
            "mode": mode,
            "reason": reason,
        }
        self.endpoint_t0 = t
        self.last_quiet_tail_ms = quiet
        self.last_mode = mode
        self.last_reason = reason
        self.state = self.COMMITTED
        return event

    def feed(self, chunk: AudioChunk) -> list[dict]:
        events: list[dict] = []
        t = self._chunk_t(chunk)
        self._last_t = t
        frame_ms = chunk.duration_ms or float(DEFAULT_FRAME_MS)
        if self.state == self.COMMITTED:
            self.state = self.IDLE
        speech = bool(self.vad.is_speech(chunk))

        if self.state == self.IDLE:
            if not speech:
                return events
            self.state = self.SPEAKING
            self.speech_start_t0 = t
            self.last_audible_t0 = t
            self.endpoint_t0 = None
            self.speech_ms = 0.0
            self.stable_partials = 0
            self.last_conf = 0.0
            self.last_actionable = False
            self.last_quiet_tail_ms = None
            self.speech_ms += frame_ms
            events.append({"type": "speech_start", "t0": t, "t_ms": int(chunk.t_ms)})
            return events

        # SPEAKING
        if speech:
            self.last_audible_t0 = t
            self.speech_ms += frame_ms
        quiet_ms = round(max(0.0, (t - (self.last_audible_t0 or t)) * 1000.0), 6)
        total_ms = round(max(0.0, (t - (self.speech_start_t0 or t)) * 1000.0), 6)
        if total_ms >= self.max_utterance_ms:
            events.append(self._commit(t, "max_utterance"))
        elif (not speech) and quiet_ms >= self.effective_tail_ms():
            if self.speech_ms >= self.min_speech_ms:
                events.append(self._commit(t, "quiet"))
            else:
                events.append(
                    {
                        "type": "dropped",
                        "reason": "below_min_speech",
                        "speech_ms": round(self.speech_ms, 3),
                        "t0": t,
                    }
                )
                self.state = self.IDLE
                self.speech_ms = 0.0
        return events

    def flush(self) -> list[dict]:
        """EOF of a finite audio source: commit an in-progress utterance now."""
        events: list[dict] = []
        if self.state == self.SPEAKING:
            t = self._last_t if self._last_t is not None else (self.last_audible_t0 or 0.0)
            if self.speech_ms >= self.min_speech_ms:
                events.append(self._commit(t, "flush"))
            else:
                events.append(
                    {
                        "type": "dropped",
                        "reason": "below_min_speech",
                        "speech_ms": round(self.speech_ms, 3),
                        "t0": t,
                    }
                )
                self.state = self.IDLE
                self.speech_ms = 0.0
        elif self.state == self.COMMITTED:
            self.state = self.IDLE
        return events


# ---------------------------------------------------------------------------
# Audio sources
# ---------------------------------------------------------------------------


class WavAudioSource:
    """Strict 16 kHz mono PCM16 WAV reader yielding ``AudioChunk`` blocks.

    Rejects any other rate / channel count / sample width with a clear
    ``ValueError`` instead of feeding garbled bytes to VAD/ASR.
    """

    def __init__(self, path: str | Path, *, frame_ms: float = 20.0, realtime: bool = False, speed: float = 1.0):
        self.path = Path(path).expanduser()
        self.frame_ms = float(frame_ms)
        self.realtime = bool(realtime)
        self.speed = float(speed)
        if self.frame_ms <= 0:
            raise ValueError("frame_ms must be > 0")
        if self.speed <= 0:
            raise ValueError("speed must be > 0")
        with wave.open(str(self.path), "rb") as w:
            self._validate(w)
            self.total_frames = w.getnframes()
        self.sample_rate = DEFAULT_SAMPLE_RATE
        self.channels = 1
        self.duration_ms = self.total_frames * 1000.0 / DEFAULT_SAMPLE_RATE

    def _validate(self, w) -> None:
        if w.getcomptype() != "NONE":
            raise ValueError(f"WavAudioSource requires uncompressed PCM, got {w.getcomptype()!r}: {self.path}")
        if w.getsampwidth() != 2:
            raise ValueError(
                f"WavAudioSource requires 16-bit PCM (sample width 2), got {w.getsampwidth() * 8}-bit: {self.path}"
            )
        if w.getnchannels() != 1:
            raise ValueError(f"WavAudioSource requires mono audio, got {w.getnchannels()} channels: {self.path}")
        if w.getframerate() != DEFAULT_SAMPLE_RATE:
            raise ValueError(
                f"WavAudioSource requires {DEFAULT_SAMPLE_RATE} Hz audio, got {w.getframerate()} Hz: {self.path}"
            )

    def __iter__(self) -> Iterator[AudioChunk]:
        frames_per = max(1, int(round(DEFAULT_SAMPLE_RATE * self.frame_ms / 1000.0)))
        t_ms = 0
        sent = 0
        # Audio time anchored on the perf_counter clock: monotonic_t = base +
        # t_ms/1000.  For realtime=True this tracks wall time (paced by sleep);
        # for the default fast WAV replay it still gives the endpointer a
        # truthful 20 ms-per-frame timeline instead of collapsing to ~0 ms.
        base = time.perf_counter()
        with wave.open(str(self.path), "rb") as w:
            self._validate(w)
            while True:
                raw = w.readframes(frames_per)
                if not raw:
                    break
                if self.realtime and sent:
                    time.sleep((self.frame_ms / 1000.0) / self.speed)
                n = len(raw) // 2
                yield AudioChunk(
                    t_ms=t_ms,
                    pcm16=raw,
                    sample_rate=DEFAULT_SAMPLE_RATE,
                    channels=1,
                    monotonic_t=base + t_ms / 1000.0,
                )
                t_ms += int(round(n * 1000.0 / DEFAULT_SAMPLE_RATE))
                sent += 1


# -- microphone authorization / devices (read-only probes) -------------------


def mic_permission() -> str:
    """macOS microphone authorization, read-only, never prompts.

    Returns ``authorized | denied | restricted | not_determined | unavailable``.
    Uses the Objective-C runtime for ``AVCaptureDevice
    authorizationStatusForMediaType_("soun")`` because the Ghosthand venv has
    no PyObjC AVFoundation module.
    """
    try:
        import ctypes

        import objc  # type: ignore

        try:
            ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
        except OSError:
            pass
        cls = objc.lookUpClass("AVCaptureDevice")
        if cls is None or not cls.respondsToSelector_("authorizationStatusForMediaType:"):
            return "unavailable"
        status = int(cls.authorizationStatusForMediaType_("soun"))
        return {0: "not_determined", 1: "restricted", 2: "denied", 3: "authorized"}.get(status, "unavailable")
    except Exception:
        return "unavailable"


def _input_device_names() -> list[str]:
    """Input device names via sounddevice (read-only; empty when unavailable)."""
    try:
        import sounddevice as sd  # type: ignore

        devices = sd.query_devices()
        return [str(d.get("name", "")) for d in devices if int(d.get("max_input_channels", 0) or 0) > 0]
    except Exception:
        return []


class MicAudioSource:
    """Live microphone source: permission check first, queue-only callback.

    The sounddevice callback only enqueues raw PCM bytes into a bounded
    ``queue.Queue(maxsize=256)`` — it never runs ASR or the planner.  Audio is
    never fabricated: denied / undetermined permission or a missing input
    device raises instead of falling back to a fixture.
    """

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_ms: float = DEFAULT_FRAME_MS,
        device: int | str | None = None,
        max_seconds: float | None = None,
        source: str | Path | None = None,
        permission_fn: Callable[[], str] | None = None,
    ):
        self.sample_rate = int(sample_rate)
        self.frame_ms = float(frame_ms)
        self.device = device
        self.max_seconds = None if max_seconds is None else float(max_seconds)
        self.source = source
        self._permission_fn = permission_fn or mic_permission
        self._queue: "queue.Queue[bytes]" = queue.Queue(maxsize=256)
        self._stream = None
        self._closed = False
        self._dropped = 0
        self._stop = threading.Event()
        self._sd = None
        self._opened = False

        # 1) permission check FIRST — before importing or opening a device.
        status = str(self._permission_fn())
        if status != "authorized":
            raise PermissionError(
                f"microphone permission is {status!r}: no audio was captured. "
                "Grant Microphone access to this process (System Settings > Privacy & Security > Microphone) "
                "from an interactive session, or use --wav with a 16 kHz mono PCM16 WAV fixture. "
                "Tide never substitutes synthetic audio for a live microphone."
            )

        # 2) an actual input device must exist.
        try:
            import sounddevice as sd  # type: ignore
        except Exception as e:  # pragma: no cover - exercised only in the venv
            raise RuntimeError(
                "microphone is authorized but sounddevice is not importable in this interpreter; "
                "use the Ghosthand venv (which has sounddevice) or --wav"
            ) from e
        try:
            devices = sd.query_devices()
            inputs = [i for i, d in enumerate(devices) if int(d.get("max_input_channels", 0) or 0) > 0]
        except Exception as e:  # pragma: no cover
            raise RuntimeError(f"could not enumerate audio input devices: {type(e).__name__}: {e}") from e
        if not inputs:
            raise RuntimeError(
                "microphone permission is authorized but no audio input device exists; no audio was captured"
            )
        self._sd = sd
        self._inputs = inputs

    # -- lifecycle -----------------------------------------------------------
    def _ensure_open(self) -> None:
        if self._opened:
            return
        sd = self._sd
        if sd is None:  # pragma: no cover
            raise RuntimeError("microphone source is not initialized")
        blocksize = max(1, int(round(self.sample_rate * self.frame_ms / 1000.0)))
        source = self

        def _callback(indata, frames, time_info, status):  # audio thread: enqueue only
            try:
                source._queue.put_nowait(bytes(indata))
            except queue.Full:
                source._dropped += 1

        stream = sd.RawInputStream(
            samplerate=self.sample_rate,
            channels=1,
            blocksize=blocksize,
            dtype="int16",
            device=self.device,
            callback=_callback,
        )
        stream.start()
        self._stream = stream
        self._opened = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.abort()
            finally:
                stream.close()
        self._opened = False

    def __iter__(self) -> Iterator[AudioChunk]:
        self._ensure_open()
        frame_bytes = max(1, int(round(self.sample_rate * self.frame_ms / 1000.0))) * 2
        pending = bytearray()
        t_ms = 0
        start = time.perf_counter()
        base = start
        try:
            while not self._stop.is_set():
                if self.max_seconds is not None and (time.perf_counter() - start) >= self.max_seconds:
                    break
                try:
                    raw = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                pending.extend(raw)
                while len(pending) >= frame_bytes:
                    chunk_bytes = bytes(pending[:frame_bytes])
                    del pending[:frame_bytes]
                    yield AudioChunk(
                        t_ms=t_ms,
                        pcm16=chunk_bytes,
                        sample_rate=self.sample_rate,
                        channels=1,
                        monotonic_t=base + t_ms / 1000.0,
                    )
                    t_ms += int(round(self.frame_ms))
        finally:
            self.close()

    def __enter__(self) -> "MicAudioSource":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


# ---------------------------------------------------------------------------
# Speech backends
# ---------------------------------------------------------------------------


class SpeechBackend(Protocol):
    def reset(self) -> None: ...

    def feed(self, chunk: AudioChunk) -> list[TranscriptChunk]: ...

    def finalize(self, utterance_id: str, speech_end_t0: float | None = None) -> TranscriptChunk | None: ...

    def close(self) -> None: ...


def _partial_spec(item) -> tuple[float, str, float]:
    if isinstance(item, dict):
        return (
            float(item.get("after_speech_ms", item.get("after_ms", 0.0))),
            str(item.get("text", "")),
            float(item.get("conf", 1.0)),
        )
    if isinstance(item, (tuple, list)):
        after = float(item[0]) if len(item) > 0 else 0.0
        text = str(item[1]) if len(item) > 1 else ""
        conf = float(item[2]) if len(item) > 2 else 1.0
        return (after, text, conf)
    raise ValueError(f"unsupported partial spec: {item!r}")


def _final_spec(value) -> tuple[str, float]:
    if value is None:
        return ("", 0.0)
    if isinstance(value, str):
        return (value, 1.0)
    if isinstance(value, dict):
        return (str(value.get("text", "")), float(value.get("conf", 1.0)))
    if isinstance(value, (tuple, list)):
        return (str(value[0]) if value else "", float(value[1]) if len(value) > 1 else 1.0)
    return (str(value), 1.0)


class FakeSpeechBackend:
    """Deterministic stdlib backend driven by a script of utterances.

    Each script entry::

        {"partials": [(after_speech_ms, text, conf), ...],
         "final": (text, conf)}

    (dicts with ``after_speech_ms`` / ``text`` / ``conf`` are accepted too).
    Partials are emitted once ``after_speech_ms`` of speech audio has been fed.
    ``finalize`` returns the entry's final chunk and advances to the next entry;
    ``reset`` starts the current entry over (new utterance, same cursor).
    """

    def __init__(self, script: Iterable | None = None):
        self.script = list(script or [])
        self._cursor = 0
        self._speech_ms = 0.0
        self._partials: list[tuple[float, str, float]] = []
        self._next_partial = 0
        self._final: tuple[str, float] = ("", 0.0)
        self._load_current()

    def _load_current(self) -> None:
        if self._cursor >= len(self.script):
            self._partials = []
            self._final = ("", 0.0)
            self._next_partial = 0
            return
        entry = self.script[self._cursor]
        if isinstance(entry, str):
            entry = {"final": (entry, 1.0)}
        if not isinstance(entry, dict):
            raise ValueError(f"script entry must be a dict or str, got {type(entry).__name__}")
        self._partials = sorted((_partial_spec(p) for p in (entry.get("partials") or [])), key=lambda p: p[0])
        self._final = _final_spec(entry.get("final"))
        self._next_partial = 0

    def reset(self) -> None:
        self._speech_ms = 0.0
        self._load_current()

    def feed(self, chunk: AudioChunk) -> list[TranscriptChunk]:
        self._speech_ms += chunk.duration_ms
        out: list[TranscriptChunk] = []
        while self._next_partial < len(self._partials) and self._speech_ms >= self._partials[self._next_partial][0]:
            _after, text, conf = self._partials[self._next_partial]
            self._next_partial += 1
            out.append(
                TranscriptChunk(
                    t_ms=int(round(self._speech_ms)),
                    text=text,
                    final=False,
                    utterance_id="",
                    conf=float(conf),
                )
            )
        return out

    def finalize(self, utterance_id: str, speech_end_t0: float | None = None) -> TranscriptChunk | None:
        if self._cursor >= len(self.script):
            return None
        text, conf = self._final
        chunk = TranscriptChunk(
            t_ms=int(round(self._speech_ms)),
            text=text,
            final=True,
            utterance_id=utterance_id,
            conf=float(conf),
            speech_end_t0=speech_end_t0,
        )
        self._cursor += 1
        self._speech_ms = 0.0
        self._load_current()
        return chunk

    def close(self) -> None:
        return None


def _ensure_hf_home() -> None:
    """Default HF_HOME to Ghosthand's models dir (home-relative) if unset."""
    if os.environ.get("HF_HOME"):
        return
    candidate = Path.home() / "Library" / "Application Support" / "Ghosthand" / "models"
    if (candidate / "hub").is_dir():
        os.environ["HF_HOME"] = str(candidate)


def _drift_source(source: str | Path | None = None) -> Path:
    if source is not None:
        return Path(source).expanduser().resolve()
    env = os.environ.get("TIDE_DRIFT_SOURCE")
    if env:
        return Path(env).expanduser().resolve()
    return _default_drift_source().resolve()


class DriftSpeechBackend:
    """Lazy Drift local-ASR backend (16 kHz mono PCM16 in, text out).

    Importing this class needs no third-party package.  The first ``feed`` /
    ``finalize`` / ``warmup`` call imports ``desktop.voice`` from the Drift
    checkout (``source``, else ``$TIDE_DRIFT_SOURCE``, else sibling ``../drift``)
    plus numpy, and optionally runs ``desktop.voice.warmup()`` once.

    Partials: Drift has no callback streaming ASR, so Tide drives a rolling
    buffer through the same decode path ``voice.transcribe`` uses
    (``align_start`` -> ``voice._decode`` -> ``voice.read_command``) every
    ``partial_interval_ms`` of speech audio (first at ``first_partial_ms``,
    at most ``max_partials`` decode attempts per utterance).  ``conf`` is the
    Whisper geometric-mean token probability ``exp(avg_logprob)``.  ``finalize``
    decodes the whole utterance once and stamps ``speech_end_t0`` (the last
    audible frame).  Audio ingest on the mic callback never blocks: only the
    consumer thread calls into this backend.
    """

    def __init__(
        self,
        source: str | Path | None = None,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        partial_interval_ms: float = 150.0,
        first_partial_ms: float = 400.0,
        max_partials: int = 6,
        warmup: bool = True,
        **kwargs: Any,
    ):
        self.source = _drift_source(source) if source is not None else None
        self.sample_rate = int(sample_rate)
        self.partial_interval_ms = float(partial_interval_ms)
        self.first_partial_ms = float(first_partial_ms)
        self.max_partials = int(max_partials)
        self.warmup_on_load = bool(warmup)
        self.extra = dict(kwargs)
        self._loaded = False
        self._closed = False
        self._voice = None
        self._np = None
        self._warmed = False
        self._pcm = bytearray()
        self._audio_ms = 0.0
        self._next_partial_ms = self.first_partial_ms
        self._partial_attempts = 0
        self._last_text = ""
        self._lock = threading.Lock()

    # -- lazy load -----------------------------------------------------------
    def _load(self):
        if self._loaded:
            return self._voice
        src = _drift_source(self.source) if self.source is not None else _drift_source(None)
        if not (src / "desktop" / "voice.py").is_file():
            raise FileNotFoundError(f"Drift checkout not found at {src} (desktop/voice.py missing)")
        _ensure_hf_home()
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        import numpy as np  # type: ignore

        from desktop import voice as dv  # type: ignore

        self._np = np
        self._voice = dv
        self.source = src
        self._loaded = True
        if self.warmup_on_load and not self._warmed:
            self.warmup()
        return dv

    def warmup(self) -> float:
        """Load + pack Drift's Whisper model once.  Returns elapsed seconds."""
        t0 = time.perf_counter()
        dv = self._load() if not self._loaded else self._voice
        if not self._warmed:
            dv.warmup()
            self._warmed = True
        return round(time.perf_counter() - t0, 3)

    # -- decode helpers ------------------------------------------------------
    def _samples(self):
        np = self._np
        return np.frombuffer(bytes(self._pcm), dtype=np.int16).astype(np.float32) / 32768.0

    def _decode_text(self, samples) -> tuple[str, float]:
        """Drift's final transcription path, plus a confidence from avg_logprob."""
        dv, np = self._voice, self._np
        try:
            aligned = dv.align_start(samples)
            if len(aligned) < 7 * dv.BLOCK or float(np.max(np.abs(aligned))) < 0.01:
                return ("", 0.0)
            result = dv._decode(aligned)
            text = str(dv.read_command(result, aligned))
            if not text:
                return ("", 0.0)
            segments = result.get("segments") or [{}]
            avg_logprob = float(segments[0].get("avg_logprob", -5.0))
            conf = math.exp(min(0.0, max(-5.0, avg_logprob)))
            return (text, round(conf, 4))
        except Exception:
            # Pinned contract fallback: the public transcriber, no confidence.
            text = str(dv.transcribe(samples))
            return (text, 1.0 if text else 0.0)

    def _reset_buffer(self) -> None:
        self._pcm = bytearray()
        self._audio_ms = 0.0
        self._next_partial_ms = self.first_partial_ms
        self._partial_attempts = 0
        self._last_text = ""

    # -- SpeechBackend -------------------------------------------------------
    def reset(self) -> None:
        with self._lock:
            self._reset_buffer()

    def feed(self, chunk: AudioChunk) -> list[TranscriptChunk]:
        if chunk.channels != 1 or chunk.sample_rate != self.sample_rate:
            raise ValueError(
                f"DriftSpeechBackend requires mono {self.sample_rate} Hz PCM16, got "
                f"{chunk.channels}ch @ {chunk.sample_rate} Hz"
            )
        dv = self._load()
        out: list[TranscriptChunk] = []
        with self._lock:
            self._pcm.extend(chunk.pcm16)
            self._audio_ms += chunk.duration_ms
            while (
                self._partial_attempts < self.max_partials
                and self._audio_ms >= self._next_partial_ms
            ):
                self._partial_attempts += 1
                self._next_partial_ms += self.partial_interval_ms
                text, conf = self._decode_text(self._samples())
                if text:
                    self._last_text = text
                    out.append(
                        TranscriptChunk(
                            t_ms=int(round(self._audio_ms)),
                            text=text,
                            final=False,
                            utterance_id="",
                            conf=float(conf),
                        )
                    )
                    break
        return out

    def finalize(self, utterance_id: str, speech_end_t0: float | None = None) -> TranscriptChunk | None:
        self._load()
        with self._lock:
            audio_ms = self._audio_ms
            samples = self._samples()
            self._reset_buffer()
        if audio_ms <= 0:
            return None
        text, conf = self._decode_text(samples)
        return TranscriptChunk(
            t_ms=int(round(audio_ms)),
            text=text,
            final=True,
            utterance_id=utterance_id,
            conf=float(conf),
            speech_end_t0=speech_end_t0,
        )

    def close(self) -> None:
        self._closed = True
        self._pcm = bytearray()
        self._audio_ms = 0.0


# ---------------------------------------------------------------------------
# End-to-end orchestrator
# ---------------------------------------------------------------------------


class VoicePipeline:
    """Audio chunks -> endpointed utterances -> LiveSession with voice telemetry."""

    def __init__(
        self,
        session: LiveSession,
        backend,
        *,
        endpointer: EndpointDetector | None = None,
        source_kind: str = "fake_asr",
        on_event: Callable[[dict], None] | None = None,
    ):
        self.session = session
        self.backend = backend
        self.endpointer = endpointer if endpointer is not None else EndpointDetector()
        self.source_kind = source_kind
        self.on_event = on_event
        self.events: list[dict] = []
        self.receipts: list[TurnReceipt] = []
        self._utterance_seq = 0

    # -- event plumbing ------------------------------------------------------
    def _emit(self, event: dict) -> None:
        event = dict(event)
        event.setdefault("source_kind", self.source_kind)
        self.events.append(event)
        cb = self.on_event
        if cb is not None:
            try:
                cb(event)
            except Exception:
                pass

    # -- partials ------------------------------------------------------------
    def _handle_partial(self, chunk: TranscriptChunk, current: dict) -> None:
        uid = current["uid"]
        telemetry: EndpointTelemetry = current["telemetry"]
        if not chunk.utterance_id:
            chunk = replace(chunk, utterance_id=uid)
        telemetry.partials_emitted += 1

        speaker = getattr(self.session, "speaker", None)
        speaking_now = bool(speaker.is_speaking()) if speaker is not None else False
        if (
            is_cancel_utterance(chunk.text)
            and float(chunk.conf) >= 0.85
            and (self.session.buffer.in_flight is not None or speaking_now)
        ):
            cancel_stop_ms = None
            if speaking_now:
                cancel_stop_ms = self.session.stop_speaking("cancel_phrase")
                telemetry.speech_barge_in = True
                telemetry.barge_in_stop_ms = round(float(cancel_stop_ms), 3)
            self.session.interrupt()
            telemetry.cancelled_by_voice = True
            cancel_event = {
                "type": "voice_cancel_partial",
                "utterance_id": uid,
                "text": chunk.text,
                "conf": float(chunk.conf),
                "epoch": self.session.cancel_epoch.epoch,
                "dispatch": 0,
                "stop_reason": "cancel_phrase" if speaking_now else None,
                "barge_in_stop_ms": None if cancel_stop_ms is None else round(float(cancel_stop_ms), 3),
            }
            last = getattr(self.session, "_last_cancel_speculation", None)
            if last is not None:
                cancel_event["speculation"] = last
            self._emit(cancel_event)
            return

        res = self.session.handle_chunk(chunk)
        if not isinstance(res, dict) or res.get("kind") != "partial":
            return
        stable = int(res.get("stable_partials", 0) or 0)
        conf = float(chunk.conf)
        actionable = is_actionable_plan(res.get("hypothesis_plan"))
        # Round 12 additive conservative adaptive-endpointing gate: an
        # uncertain streaming-intent prefix never shortens the endpoint tail.
        si = res.get("stream_intent")
        endpointer_actionable = actionable
        endpointer_conf = conf
        if isinstance(si, dict):
            current.setdefault("first_partial_t0", time.perf_counter())
            try:
                si_conf = float(si.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                si_conf = 0.0
            telemetry.intent_trigger_tier = str(si.get("trigger", "wait") or "wait")
            telemetry.intent_confidence = si_conf
            if (
                telemetry.intent_first_trigger_ms is None
                and str(si.get("trigger")) in ("prep", "pre_exec")
            ):
                base_t0 = telemetry.speech_start_t0
                if base_t0 is None:
                    base_t0 = current.get("first_partial_t0", time.perf_counter())
                telemetry.intent_first_trigger_ms = round(
                    max(0.0, (time.perf_counter() - float(base_t0)) * 1000.0), 3
                )
            endpointer_actionable = bool(
                actionable
                and str(si.get("trigger")) in ("prep", "pre_exec")
                and not bool(si.get("abstained", True))
            )
            endpointer_conf = min(conf, si_conf)
        self.endpointer.update_hypothesis(stable, endpointer_conf, endpointer_actionable)
        telemetry.stable_partials = max(telemetry.stable_partials, stable)
        plan = res.get("hypothesis_plan")
        nodes = plan.get("nodes") if isinstance(plan, dict) else None
        spec = res.get("speculation")
        event = {
            "type": "partial",
            "utterance_id": uid,
            "text": chunk.text,
            "conf": round(conf, 4),
            "stable_partials": stable,
            "actionable": actionable,
            "source": res.get("source"),
            "infer_ms": res.get("infer_ms"),
            "hypothesis_nodes": len(nodes) if isinstance(nodes, list) else 0,
            "rev": self.session.ledger.rev,
            "dispatch": int(spec.get("dispatched_now", 0)) if isinstance(spec, dict) else 0,
        }
        if isinstance(spec, dict):
            event["speculation"] = spec
        if isinstance(si, dict):
            event["stream_intent"] = si
        self._emit(event)

    # -- commit --------------------------------------------------------------
    def _cancel_receipt(self, uid: str, final: TranscriptChunk, telemetry: EndpointTelemetry, ev: dict, partials_seen: int) -> TurnReceipt:
        session = self.session
        turn_no = int(getattr(session, "_turn_no", 0)) + 1
        try:
            session._turn_no = turn_no
        except Exception:
            pass
        turn_id = f"turn-{turn_no:04d}"
        clock = Clock(label=turn_id)
        clock.mark("voice.cancel", text=final.text)
        rev = session.ledger.rev
        receipt = TurnReceipt(
            turn_id=turn_id,
            utterance=final.text,
            mode="live" if session.live else "dry-run",
            epoch=ev.get("epoch_before", session.cancel_epoch.epoch),
            cancelled=True,
            ok=False,
            rev_before=rev,
            rev_after=rev,
            planner_source="voice_cancel",
            plan={},
            nodes=[],
            refusals=[{"id": "voice_cancel", "status": "cancelled", "reason": "spoken cancel phrase"}],
            undo_stack=list(session.undo_stack),
            clock=clock.to_record(),
            end_of_speech_to_first_effect_ms=None,
            partials_seen=int(partials_seen),
            voice=telemetry.to_dict(),
        )
        if getattr(session, "speculator", None) is not None:
            spec = getattr(session, "_last_cancel_speculation", None)
            if spec is None:
                spec = session.speculator._summary("cancelled").to_dict()
            receipt.speculation = spec
        try:
            session.receipts.append(receipt)
        except Exception:
            pass
        return receipt

    def _finish_utterance(self, ev: dict, current: dict | None) -> TurnReceipt | None:
        if current is None:
            return None
        uid = current["uid"]
        telemetry: EndpointTelemetry = current["telemetry"]
        # Rebase the audio timeline onto perf_counter at the commit instant.
        # For realtime capture this offset is ~0; for fast (non-realtime) WAV
        # replay the audio clock ran ahead of wall time, and without the shift
        # end_of_speech_to_first_effect_ms would be negative.  quiet_tail_ms is
        # a difference, so the shift leaves it unchanged.
        endpoint_raw = ev.get("endpoint_t0")
        shift = 0.0
        if endpoint_raw is not None:
            shift = time.perf_counter() - float(endpoint_raw)
        speech_start_t0 = ev.get("speech_start_t0")
        speech_end_t0 = ev.get("last_audible_t0")
        if speech_start_t0 is not None:
            speech_start_t0 = float(speech_start_t0) + shift
        if speech_end_t0 is not None:
            speech_end_t0 = float(speech_end_t0) + shift
        endpoint_t0 = None if endpoint_raw is None else float(endpoint_raw) + shift
        final = self.backend.finalize(uid, speech_end_t0=speech_end_t0)
        asr_final_t0 = time.perf_counter()

        telemetry.speech_start_t0 = (
            speech_start_t0 if speech_start_t0 is not None else telemetry.speech_start_t0
        )
        telemetry.last_audible_t0 = speech_end_t0
        telemetry.endpoint_t0 = endpoint_t0
        telemetry.endpoint_mode = str(ev.get("mode") or "fixed")
        telemetry.asr_final_t0 = asr_final_t0
        if telemetry.last_audible_t0 is not None and telemetry.endpoint_t0 is not None:
            telemetry.quiet_tail_ms = round(
                max(0.0, (telemetry.endpoint_t0 - telemetry.last_audible_t0) * 1000.0), 3
            )
        if telemetry.endpoint_t0 is not None:
            telemetry.asr_final_ms = round(max(0.0, (asr_final_t0 - telemetry.endpoint_t0) * 1000.0), 3)
        telemetry.stable_partials = max(telemetry.stable_partials, int(self.endpointer.stable_partials or 0))
        self._emit(
            {
                "type": "endpoint",
                "utterance_id": uid,
                "endpoint_t0": telemetry.endpoint_t0,
                "last_audible_t0": telemetry.last_audible_t0,
                "quiet_tail_ms": telemetry.quiet_tail_ms,
                "endpoint_mode": telemetry.endpoint_mode,
                "reason": ev.get("reason"),
                "speech_ms": ev.get("speech_ms"),
                "timeline_rebased_by_ms": round(shift * 1000.0, 3),
            }
        )

        if final is None or not str(final.text or "").strip():
            self._emit({"type": "empty_final", "utterance_id": uid})
            return None
        if not final.utterance_id:
            final = replace(final, utterance_id=uid)
        if final.speech_end_t0 is None:
            final = replace(final, speech_end_t0=speech_end_t0)

        if is_cancel_utterance(final.text):
            partials_seen = self.session.buffer.partials_seen(uid)
            epoch_before = self.session.cancel_epoch.epoch
            speaker = getattr(self.session, "speaker", None)
            cancel_stop_ms = None
            if speaker is not None and speaker.is_speaking():
                cancel_stop_ms = self.session.stop_speaking("cancel_phrase")
                telemetry.speech_barge_in = True
                telemetry.barge_in_stop_ms = round(float(cancel_stop_ms), 3)
            self.session.interrupt()
            telemetry.cancelled_by_voice = True
            self._emit(
                {
                    "type": "voice_cancel",
                    "utterance_id": uid,
                    "text": final.text,
                    "epoch_before": epoch_before,
                    "epoch_after": self.session.cancel_epoch.epoch,
                    "stop_reason": "cancel_phrase" if cancel_stop_ms is not None else None,
                    "barge_in_stop_ms": None if cancel_stop_ms is None else round(float(cancel_stop_ms), 3),
                }
            )
            receipt = self._cancel_receipt(
                uid, final, telemetry, {"epoch_before": epoch_before}, partials_seen
            )
            self._emit(
                {
                    "type": "final",
                    "utterance_id": uid,
                    "text": final.text,
                    "conf": float(final.conf),
                    "turn_id": receipt.turn_id,
                    "planner_source": receipt.planner_source,
                    "cancelled_by_voice": True,
                }
            )
            return receipt

        receipt = self.session.handle_chunk(final, voice_meta=telemetry.to_dict())
        if isinstance(receipt, TurnReceipt):
            self._emit(
                {
                    "type": "final",
                    "utterance_id": uid,
                    "text": final.text,
                    "conf": float(final.conf),
                    "turn_id": receipt.turn_id,
                    "planner_source": receipt.planner_source,
                    "rev_before": receipt.rev_before,
                    "rev_after": receipt.rev_after,
                }
            )
            return receipt
        return None

    # -- main loop -----------------------------------------------------------
    def process_audio(self, audio_iter, *, stop_event: threading.Event | None = None) -> list[TurnReceipt]:
        receipts: list[TurnReceipt] = []
        current: dict | None = None
        speaker = getattr(self.session, "speaker", None)
        live_mic = self.source_kind == "live_mic"
        if live_mic and speaker is not None:
            # Open-mic echo safety: the live speaker is muted while the real
            # microphone is streaming (reset in the finally below).
            try:
                speaker.set_mic_open(True)
            except Exception:
                pass
        try:
            for chunk in audio_iter:
                if stop_event is not None and stop_event.is_set():
                    break
                events = self.endpointer.feed(chunk)
                endpoint_ev: dict | None = None
                for ev in events:
                    kind = ev.get("type")
                    if kind == "speech_start":
                        barge = False
                        try:
                            barge = bool(self.session.buffer.on_speech_start(self.session.cancel_epoch))
                        except Exception:
                            barge = False
                        spec_active = bool(
                            getattr(self.session, "speculator", None) is not None
                            and self.session.speculator.has_active()
                        )
                        # Round 7 full duplex: TTS from the previous turn may
                        # still be playing *after* execution finished, when
                        # buffer.in_flight is already None.  Speech onset is
                        # always a barge-in for audio, so check and stop
                        # unconditionally (never gated on in_flight).
                        speech_barge = bool(speaker.is_speaking()) if speaker is not None else False
                        barge_stop_ms = None
                        if speaker is not None or hasattr(self.session, "stop_speaking"):
                            try:
                                stop_ms = self.session.stop_speaking("barge_in")
                            except Exception:
                                stop_ms = 0.0
                            if speech_barge:
                                barge_stop_ms = round(float(stop_ms or 0.0), 3)
                        if spec_active:
                            # New speech rolls back uncommitted speculation before
                            # this utterance can add more speculative work.
                            self.session.interrupt(reason="barge_in")
                        self._utterance_seq += 1
                        uid = f"voice-{self._utterance_seq:04d}"
                        telemetry = EndpointTelemetry(source_kind=self.source_kind, speech_start_t0=ev.get("t0"))
                        telemetry.barge_in = barge
                        telemetry.speech_barge_in = speech_barge
                        telemetry.barge_in_stop_ms = barge_stop_ms
                        current = {"uid": uid, "telemetry": telemetry}
                        try:
                            self.backend.reset()
                        except Exception:
                            pass
                        self._emit(
                            {
                                "type": "speech_start",
                                "utterance_id": uid,
                                "t0": ev.get("t0"),
                                "t_ms": ev.get("t_ms"),
                                "barge_in": barge,
                                "speech_barge_in": speech_barge,
                                "barge_in_stop_ms": barge_stop_ms,
                            }
                        )
                    elif kind == "dropped":
                        self._emit(
                            {
                                "type": "dropped",
                                "reason": ev.get("reason"),
                                "speech_ms": ev.get("speech_ms"),
                            }
                        )
                        current = None
                    elif kind == "endpoint":
                        endpoint_ev = ev

                if self.endpointer.state == self.endpointer.SPEAKING and current is not None:
                    try:
                        partials = self.backend.feed(chunk) or []
                    except Exception as e:
                        self._emit({"type": "backend_error", "error": f"{type(e).__name__}: {e}"})
                        partials = []
                    for partial in partials:
                        self._handle_partial(partial, current)

                if endpoint_ev is not None:
                    receipt = self._finish_utterance(endpoint_ev, current)
                    if receipt is not None:
                        receipts.append(receipt)
                    current = None

            if stop_event is None or not stop_event.is_set():
                for ev in self.endpointer.flush():
                    if ev.get("type") == "endpoint":
                        receipt = self._finish_utterance(ev, current)
                        if receipt is not None:
                            receipts.append(receipt)
                        current = None
                    elif ev.get("type") == "dropped":
                        self._emit(
                            {
                                "type": "dropped",
                                "reason": ev.get("reason"),
                                "speech_ms": ev.get("speech_ms"),
                            }
                        )
                        current = None
        finally:
            if live_mic and speaker is not None:
                try:
                    speaker.set_mic_open(False)
                except Exception:
                    pass

        self.receipts.extend(receipts)
        return receipts

    def close(self) -> None:
        try:
            self.backend.close()
        except Exception:
            pass

    def __enter__(self) -> "VoicePipeline":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


# ---------------------------------------------------------------------------
# Diagnostics: probe() and CLI
# ---------------------------------------------------------------------------

_SPEECH_CONTRACT = {
    "module": "desktop.voice",
    "rate_hz": 16000,
    "block_samples": 320,
    "block_ms": 20,
    "end_frames": 10,
    "end_silence_ms": 200,
    "preview_frames": 4,
    "fast_frames": 9,
    "task_frames": 26,
    "max_frames": 750,
    "pcm": "mono int16 PCM @ 16000 Hz, 320 samples (640 bytes) per 20 ms block",
    "numpy_input": "np.ndarray float32 mono, samples / 32768.0",
    "final_transcriber": "desktop.voice.transcribe(samples) -> str",
    "decode_path": "desktop.voice._decode -> desktop.acoustic.decode(samples, snapshot_path(), prompt) -> desktop.speech_compute.decode(model, mel, prompt, sample_len=None)",
    "partial_path": "poll-based: desktop.voice.Microphone.preview()/in_progress() frames; desktop.session runs voice.transcribe(frames, choices=True) previews; there is no callback streaming ASR API",
    "vad": "desktop.voice.Segmenter: webrtcvad.Vad(2) + energy gate; END_FRAMES=10 quiet blocks (200 ms) commits a short command",
    "wake": "desktop.wake.Detector (sherpa_onnx keyword spotter)",
    "microphone": "desktop.voice.Microphone: sounddevice RawInputStream(samplerate=16000, channels=1, blocksize=320, dtype='int16'); its callback copies PCM only",
    "warmup": "desktop.voice.warmup(bits=8) loads/quantises the model and decodes one second of silence",
    "model_snapshot": "HF_HOME/hub/models--mlx-community--whisper-base.en-mlx/snapshots/<rev>/weights.npz",
}

_AUDIO_PACKAGES = (
    "numpy",
    "sounddevice",
    "webrtcvad",
    "mlx",
    "mlx_whisper",
    "sherpa_onnx",
    "torch",
    "objc",
    "AVFoundation",
)


def _package_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def probe(source: str | Path | None = None) -> dict:
    """Read-only capability report.  Never opens a microphone or sends input."""
    src = _drift_source(source)
    info: dict = {
        "drift_source": str(src),
        "drift_source_exists": (src / "desktop" / "voice.py").is_file(),
        "drift_speech_ok": False,
        "ok": False,
        "speech_modules": [],
        "speech_classes": [],
        "speech_functions": [],
        "speech_contract": dict(_SPEECH_CONTRACT),
        "audio_packages": {name: _package_available(name) for name in _AUDIO_PACKAGES},
        "mic_permission": mic_permission(),
        "input_devices": 0,
        "input_devices_available": False,
        "mic_captured": False,
        "tts": _speak_probe(),
    }
    names = _input_device_names()
    info["input_devices"] = len(names)
    info["input_devices_available"] = bool(info["audio_packages"].get("sounddevice"))
    if names:
        info["input_device_names"] = names
    if not info["drift_source_exists"]:
        info["error"] = "drift checkout not found (desktop/voice.py missing)"
        return info
    try:
        _ensure_hf_home()
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        from desktop import voice as dv  # type: ignore

        info["speech_modules"] = [
            m
            for m in ("desktop.voice", "desktop.acoustic", "desktop.speech_compute", "desktop.wake", "desktop.mic_input")
        ]
        info["speech_classes"] = [
            n for n in ("Segmenter", "Microphone", "Detector", "ClearDictation") if hasattr(dv, n)
        ]
        info["speech_functions"] = [
            n
            for n in ("transcribe", "transcript", "read_command", "warmup", "snapshot_path", "align_start")
            if callable(getattr(dv, n, None))
        ]
        info["sample_rate"] = int(getattr(dv, "RATE", 0) or 0)
        info["block_samples"] = int(getattr(dv, "BLOCK", 0) or 0)
        info["end_frames"] = int(getattr(dv, "END_FRAMES", 0) or 0)
        info["max_frames"] = int(getattr(dv, "MAX_FRAMES", 0) or 0)
        try:
            info["model_snapshot"] = str(dv.snapshot_path())
            info["model_present"] = True
        except Exception as e:
            info["model_present"] = False
            info["model_error"] = f"{type(e).__name__}: {e}"
        info["drift_speech_ok"] = bool(
            info.get("model_present") and callable(getattr(dv, "transcribe", None))
        )
        info["ok"] = info["drift_speech_ok"]
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tide.voice",
        description="Tide voice front-end (dry-run by default; --live requires --mac + Accessibility trust).",
    )
    p.add_argument("--check", action="store_true", help="read-only capability probe (JSON; never opens the mic)")
    p.add_argument("--source", default=None, help="path to the Drift checkout (default $TIDE_DRIFT_SOURCE or ../drift)")
    p.add_argument("--wav", action="append", default=[], help="16 kHz mono PCM16 WAV fixture (repeatable)")
    p.add_argument("--mic", action="store_true", help="explicit opt-in live microphone (never faked)")
    p.add_argument("--sim", action="store_true", help="offline MultiAppWorld state adapter (default)")
    p.add_argument("--mac", action="store_true", help="real read-only tide.mac snapshot")
    p.add_argument("--live", action="store_true", help="explicit opt-in to real Drift dispatch (needs --mac + Accessibility)")
    p.add_argument("--backend", choices=["drift", "fake"], default=None, help="speech backend (default: drift)")
    p.add_argument("--realtime", action="store_true", help="pace WAV frames by wall clock")
    p.add_argument("--speed", type=float, default=1.0, help="replay speed multiplier for --realtime")
    p.add_argument("--adaptive-endpoint", action="store_true", help="allow the 100 ms adaptive tail")
    p.add_argument("--fixed-tail-ms", type=float, default=200.0)
    p.add_argument("--adaptive-tail-ms", type=float, default=100.0)
    p.add_argument("--trace", default=None, help="write clock + receipt JSONL here")
    p.add_argument("--events", default=None, help="write voice pipeline event JSONL here")
    p.add_argument("--seconds", type=float, default=10.0, help="--mic capture window (default 10 s)")
    p.add_argument("--max-turns", type=int, default=3, help="--mic: stop after this many turns")
    p.add_argument("--fake-text", action="append", default=[], help="fake backend: one final text per WAV")
    p.add_argument("--script", default=None, help="fake backend: JSON script file")
    p.add_argument(
        "--speculate",
        choices=["off", "prep", "pre_exec"],
        default="off",
        help="streaming-partial speculation mode (dry-run stays zero-dispatch; pre_exec downgrades to prep)",
    )
    p.add_argument(
        "--speak",
        choices=list(_SPEAK_MODES),
        default="off",
        help="local neural voice output mode (default off: no audio)",
    )
    p.add_argument(
        "--stream-intent",
        choices=["off", "v0"],
        default="off",
        help="additive streaming partial-intent model (default off)",
    )
    p.add_argument("--stream-intent-model", default=None, help="streaming intent model directory or weights.json")
    return p


def _auto_script(text: str) -> dict:
    """Deterministic fake script for one text (simulated ASR, source_kind=fake_asr)."""
    words = text.split()
    partials = []
    if words:
        partials.append((250, words[0], 0.6))
    partials.append((500, text, 0.95))
    partials.append((750, text, 0.95))
    return {"partials": partials, "final": (text, 0.97)}


def _fake_script_for_wavs(args) -> list[dict]:
    if args.script:
        data = json.loads(Path(args.script).expanduser().read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("utterances") or data.get("script") or []
        return list(data)
    texts = list(args.fake_text or [])
    script: list[dict] = []
    for i, path in enumerate(args.wav):
        if i < len(texts):
            text = texts[i]
        else:
            text = Path(path).stem.replace("_", " ").replace("-", " ")
        script.append(_auto_script(text))
    return script


def _session_for(args) -> LiveSession:
    from .live import _mac_session, _sim_session

    ns = argparse.Namespace(
        live=bool(args.live),
        allow_destructive=False,
        source=args.source,
        observe=False,
        speculate=getattr(args, "speculate", "off"),
        speak=getattr(args, "speak", "off"),
        stream_intent=getattr(args, "stream_intent", "off"),
        stream_intent_model=getattr(args, "stream_intent_model", None),
    )
    if args.mac:
        return _mac_session(ns)
    return _sim_session(ns)


def _receipt_summary(r: TurnReceipt) -> dict:
    phases = (r.clock or {}).get("summary", {}).get("phases_ms", {})
    nodes = []
    for n in r.nodes:
        nodes.append(
            {
                "id": n.id,
                "op": n.op,
                "status": n.status,
                "ok": bool(n.ok),
                "verified": bool(n.verified),
                "risk": n.risk,
                "drift_calls": [
                    f"{c.get('action_type')}:{c.get('target')}" for c in (n.drift_calls or []) if isinstance(c, dict)
                ],
                "refusal_reason": n.refusal_reason,
            }
        )
    out = {
        "turn_id": r.turn_id,
        "utterance": r.utterance,
        "mode": r.mode,
        "ok": bool(r.ok),
        "cancelled": bool(r.cancelled),
        "planner_source": r.planner_source,
        "partials_seen": int(r.partials_seen),
        "end_of_speech_to_first_effect_ms": r.end_of_speech_to_first_effect_ms,
        "rev_before": r.rev_before,
        "rev_after": r.rev_after,
        "six_clock_ms": phases,
        "voice": r.voice,
        "nodes": nodes,
        "refusals": list(r.refusals),
    }
    if r.speculation is not None:
        out["speculation"] = r.speculation
    if getattr(r, "speech", None) is not None:
        out["speech"] = r.speech
    return out


def _write_events(path: str | Path, events: list[dict]) -> int:
    p = Path(path)
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev, sort_keys=True, default=str) + "\n")
    return len(events)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.check:
        print(json.dumps(probe(args.source), indent=2, sort_keys=True, default=str))
        return 0
    if args.live and not args.mac:
        print(json.dumps({"ok": False, "error": "--live requires --mac: real Drift dispatch is never simulated."}))
        return 2
    if args.mic and args.wav:
        print(json.dumps({"ok": False, "error": "choose --wav or --mic, not both"}))
        return 2
    if args.mic and args.backend == "fake":
        print(
            json.dumps(
                {"ok": False, "error": "--mic cannot use the fake backend: a microphone transcript is never faked."}
            )
        )
        return 2
    if not (args.wav or args.mic):
        parser.print_help()
        return 0

    session: LiveSession | None = None
    try:
        if args.mac and args.live:
            try:
                from .mac import trust

                trusted = bool(trust())
            except Exception:
                trusted = False
            if not trusted:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": "Accessibility permission is not granted to this process; no live input was sent. "
                            "Grant Accessibility in System Settings, or run without --live for a read-only dry-run.",
                        }
                    )
                )
                return 1

        if args.mic:
            info = probe(args.source)
            permission = info.get("mic_permission")
            if permission != "authorized":
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": f"microphone permission is {permission!r}; no audio was captured",
                            "mic_permission": permission,
                            "input_devices": info.get("input_devices", 0),
                        }
                    )
                )
                return 1
            if int(info.get("input_devices") or 0) <= 0:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": "no audio input device exists; no audio was captured",
                            "mic_permission": permission,
                            "input_devices": 0,
                        }
                    )
                )
                return 1

        session = _session_for(args)

        source_kind = "live_mic" if args.mic else ("fake_asr" if args.backend == "fake" else "wav_fixture")
        backend_name = args.backend or "drift"
        if args.mic:
            backend_name = "drift"
            backend = DriftSpeechBackend(args.source)
        elif backend_name == "fake":
            backend = FakeSpeechBackend(_fake_script_for_wavs(args))
        else:
            backend = DriftSpeechBackend(args.source)

        endpointer = EndpointDetector(
            fixed_tail_ms=args.fixed_tail_ms,
            adaptive=bool(args.adaptive_endpoint),
            adaptive_tail_ms=args.adaptive_tail_ms,
        )
        pipeline = VoicePipeline(session, backend, endpointer=endpointer, source_kind=source_kind)

        receipts: list[TurnReceipt] = []
        stop_event = threading.Event()
        if args.mic:
            source = MicAudioSource(max_seconds=args.seconds, source=args.source)
            turns = [0]

            def _on_event(ev: dict) -> None:
                if ev.get("type") == "final":
                    turns[0] += 1
                    if args.max_turns and turns[0] >= args.max_turns:
                        stop_event.set()

            pipeline.on_event = _on_event
            try:
                receipts.extend(pipeline.process_audio(source, stop_event=stop_event))
            finally:
                source.close()
        else:
            for path in args.wav:
                audio = WavAudioSource(path, realtime=bool(args.realtime), speed=args.speed)
                receipts.extend(pipeline.process_audio(audio))

        trace_lines = session.export_traces(args.trace) if args.trace else None
        events_lines = _write_events(args.events, pipeline.events) if args.events else None
        pipeline.close()

        summary = {
            "ok": True,
            "mode": "live" if session.live else "dry-run",
            "backend": backend_name,
            "source_kind": source_kind,
            "turns": len(receipts),
            "rev_before": receipts[0].rev_before if receipts else session.ledger.rev,
            "rev_after": session.ledger.rev,
            "receipts": [_receipt_summary(r) for r in receipts],
        }
        if trace_lines is not None:
            summary["trace_lines"] = trace_lines
        if events_lines is not None:
            summary["events_lines"] = events_lines
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
        session.close()
        return 0
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
        try:
            if session is not None:
                session.close()
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
