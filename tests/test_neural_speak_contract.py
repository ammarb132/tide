"""Opt-in real local neural TTS contract tests (Phonon 31M / Kokoro-82M).

These tests run only when a real local neural runtime is installed:
``ptts`` (Gradium Phonon 31M) or ``kokoro_mlx`` / ``kokoro_onnx``
(Kokoro-82M).  On the stock interpreter neither is installed, so they skip
cleanly.  When available they synthesize one short phrase **headless** to a
WAV under ``tempfile.TemporaryDirectory()`` (stdlib ``wave``; no speakers),
and assert non-empty 24 kHz mono PCM16 plus a valid ``verified_to_first_audio_ms``.

They are never part of the default deterministic suite contract and never
download weights implicitly beyond what the installed runtime itself does.
No macOS built-in speech synthesis is used.
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import tempfile
import threading
import time
import unittest
import wave

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.speak import KokoroSpeechBackend, PhononSpeechBackend, SpeechSegment  # noqa: E402


def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


HAS_PHONON = _installed("ptts")
_HAS_KOKORO_RUNTIME = _installed("kokoro_mlx") or _installed("kokoro_onnx")
_ONNX_MODEL = os.environ.get("TIDE_KOKORO_ONNX_MODEL", "kokoro-v1.0.onnx")
_ONNX_VOICES = os.environ.get("TIDE_KOKORO_ONNX_VOICES", "voices-v1.0.bin")
# kokoro_onnx needs local model files; kokoro_mlx fetches its own weights.
HAS_KOKORO = _installed("kokoro_mlx") or (
    _installed("kokoro_onnx") and os.path.exists(_ONNX_MODEL) and os.path.exists(_ONNX_VOICES)
)
KOKORO_SKIP = "kokoro_mlx / kokoro_onnx (with local Kokoro-82M model files) not installed"

_PHRASE = "Tide neural speech check."


class NeuralSpeakContractTests(unittest.TestCase):
    def _assert_wav_contract(self, seg) -> None:
        self.assertTrue(seg.spoken)
        self.assertEqual(seg.first_audio_timing_source, "pcm_first_frame")
        self.assertIsNotNone(seg.verified_to_first_audio_ms)
        self.assertGreaterEqual(seg.verified_to_first_audio_ms, 0.0)
        self.assertIsNotNone(seg.audio_path)
        self.assertTrue(os.path.exists(seg.audio_path))
        self.assertGreater(os.path.getsize(seg.audio_path), 44)
        with wave.open(seg.audio_path, "rb") as w:
            self.assertEqual(w.getnchannels(), 1)
            self.assertEqual(w.getsampwidth(), 2)
            self.assertEqual(w.getframerate(), 24000)
            frames = w.getnframes()
            self.assertGreater(frames, 0)
            # Phonon can start with a short silence; assert the whole clip is non-zero.
            self.assertTrue(any(w.readframes(frames)))

    @unittest.skipUnless(HAS_PHONON, "ptts (Gradium Phonon 31M) not installed")
    def test_phonon_headless_wav_contract(self):
        with tempfile.TemporaryDirectory(prefix="tide_phonon_contract_") as td:
            backend = PhononSpeechBackend(wav_output_dir=td)
            seg = SpeechSegment(
                segment_id="contract-phonon",
                kind="cli",
                text=_PHRASE,
                verified_t0=time.perf_counter(),
            )
            try:
                backend.speak_async(seg, threading.Event())
                self.assertTrue(backend.wait_idle(600.0), "phonon synthesis timed out")
            finally:
                backend.close()
            self.assertIsNone(backend.last_error, getattr(backend, "last_error", None))
            self._assert_wav_contract(seg)

    @unittest.skipUnless(HAS_KOKORO, KOKORO_SKIP)
    def test_kokoro_headless_wav_contract(self):
        with tempfile.TemporaryDirectory(prefix="tide_kokoro_contract_") as td:
            backend = KokoroSpeechBackend(wav_output_dir=td)
            seg = SpeechSegment(
                segment_id="contract-kokoro",
                kind="cli",
                text=_PHRASE,
                verified_t0=time.perf_counter(),
            )
            try:
                backend.speak_async(seg, threading.Event())
                self.assertTrue(backend.wait_idle(600.0), "kokoro synthesis timed out")
            finally:
                backend.close()
            self.assertIsNone(backend.last_error, getattr(backend, "last_error", None))
            self._assert_wav_contract(seg)


if __name__ == "__main__":
    unittest.main()
