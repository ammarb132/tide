"""Contract check against Drift's real local speech engine (Round 4, Step 0).

Skipped unless ``TIDE_DRIFT_SOURCE`` points at a Drift checkout importable in
this interpreter (the Ghosthand venv, with numpy/sounddevice/webrtcvad/mlx):

    TIDE_DRIFT_SOURCE=../drift PYTHONPATH=src:../drift \
        ~/'Library/Application Support/Ghosthand/.venv/bin/python' \
        -m unittest tests.test_drift_speech_contract -v

Nothing here opens a microphone or sends OS input.  The last test synthesizes
a temporary WAV with macOS ``say`` + ``afconvert`` (only when both exist and
the cached Whisper weights are present) and runs the real Drift ASR through
``VoicePipeline`` -> ``LiveSession`` in dry-run mode.

Discovered contract (read-only, 2026-12-17):
  desktop/voice.py  RATE=16000, BLOCK=320 (20 ms), END_FRAMES=10 (200 ms),
                    PREVIEW_FRAMES=4, FAST_FRAMES=9, TASK_FRAMES=26,
                    MAX_FRAMES=750; Segmenter / Microphone / snapshot_path /
                    warmup / transcribe / transcript / read_command.
  desktop/acoustic.py  decode(samples, path, prompt) -> dict (text, segments,
                    features); mel_input(samples, path).
  desktop/speech_compute.py  decode(model, data, prompt, sample_len=None).
  desktop/wake.py  Detector (sherpa_onnx keyword spotter).
  Audio: 16 kHz mono int16 PCM, 320-sample blocks; voice.transcribe takes
  np.float32 in [-1, 1].  Partials are poll-based (Microphone.preview() /
  in_progress()), there is no callback streaming ASR API.
"""
import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.voice import DriftSpeechBackend, EndpointDetector, VoicePipeline, WavAudioSource, probe  # noqa: E402

SRC = os.environ.get("TIDE_DRIFT_SOURCE")
HAVE = False
if SRC:
    sys.path.insert(0, SRC)
    try:
        import desktop.voice  # noqa: F401
        from desktop.voice import Microphone, Segmenter, transcribe  # noqa: F401

        HAVE = True
    except Exception:
        HAVE = False


def _have_mac_tools() -> bool:
    return bool(shutil.which("say") and shutil.which("afconvert"))


def _have_model() -> bool:
    try:
        from desktop import voice as dv  # type: ignore

        if not os.environ.get("HF_HOME"):
            candidate = pathlib.Path.home() / "Library" / "Application Support" / "Ghosthand" / "models"
            if (candidate / "hub").is_dir():
                os.environ["HF_HOME"] = str(candidate)
        # snapshot_path() returns the snapshot DIRECTORY; the weights live inside
        return (pathlib.Path(dv.snapshot_path()) / "weights.npz").is_file()
    except Exception:
        return False


@unittest.skipUnless(HAVE, "set TIDE_DRIFT_SOURCE to a Drift checkout with PyObjC (Ghosthand venv)")
class DriftSpeechContractTests(unittest.TestCase):
    def test_probe_reports_discovered_speech_metadata(self):
        info = probe(SRC)
        self.assertTrue(info["ok"], info)
        self.assertTrue(info["drift_speech_ok"], info)
        self.assertEqual(info["sample_rate"], 16000)
        self.assertEqual(info["block_samples"], 320)
        self.assertEqual(info["end_frames"], 10)
        self.assertEqual(info["max_frames"], 750)
        self.assertTrue(info["model_present"], info)
        self.assertTrue(info["speech_modules"])
        self.assertTrue(info["speech_classes"])
        self.assertTrue(info["speech_functions"])
        for name in ("transcribe", "transcript", "read_command", "warmup", "snapshot_path", "align_start"):
            self.assertIn(name, info["speech_functions"])
        for name in ("Segmenter", "Microphone"):
            self.assertIn(name, info["speech_classes"])
        contract = info["speech_contract"]
        self.assertEqual(contract["rate_hz"], 16000)
        self.assertEqual(contract["block_samples"], 320)
        self.assertIn("transcribe", contract["final_transcriber"])
        self.assertIn("no callback streaming ASR API", contract["partial_path"])
        self.assertFalse(info["mic_captured"])
        self.assertIn(
            info["mic_permission"],
            {"authorized", "denied", "restricted", "not_determined", "unavailable"},
        )
        # probe never captures audio
        self.assertNotIn("input_audio", info)

    def test_backend_constructs_lazily_and_closes_cleanly_without_microphone(self):
        backend = DriftSpeechBackend(SRC)
        self.assertFalse(backend._loaded)
        self.assertIsNone(backend._voice)
        backend.close()
        self.assertTrue(backend._closed)

    def test_backend_empty_utterance_finalize_is_none(self):
        backend = DriftSpeechBackend(SRC, warmup=False)
        try:
            self.assertIsNone(backend.finalize("u1", speech_end_t0=0.0))
        finally:
            backend.close()

    @unittest.skipUnless(_have_mac_tools() and _have_model(), "needs macOS say/afconvert and local Whisper weights")
    def test_synth_speech_wav_flows_through_drift_asr_pipeline_dry_run(self):
        from tide.live import _sim_session

        with tempfile.TemporaryDirectory() as td:
            aiff = os.path.join(td, "open_calculator.aiff")
            wav_path = os.path.join(td, "open_calculator.wav")
            subprocess.run(["/usr/bin/say", "-o", aiff, "open Calculator"], check=True, capture_output=True, timeout=120)
            subprocess.run(
                ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav_path],
                check=True, capture_output=True, timeout=120,
            )
            with wave.open(wav_path, "rb") as w:
                params = w.getparams()
                raw = w.readframes(w.getnframes())
            self.assertEqual((params.nchannels, params.sampwidth, params.framerate), (1, 2, 16000))
            # append 400 ms of silence so the endpoint quiet tail completes before EOF
            with wave.open(wav_path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(raw + b"\x00" * (16000 * 400 // 1000) * 2)

            session = _sim_session(
                argparse.Namespace(live=False, allow_destructive=False, source=None, observe=False)
            )
            rev_before = session.ledger.rev
            backend = DriftSpeechBackend(SRC)
            pipeline = VoicePipeline(
                session, backend, endpointer=EndpointDetector(), source_kind="synth_speech"
            )
            try:
                receipts = pipeline.process_audio(WavAudioSource(wav_path))
            finally:
                pipeline.close()
            self.assertEqual(len(receipts), 1)
            r = receipts[0]
            self.assertTrue(r.utterance.strip(), "Drift ASR returned an empty transcript")
            self.assertIn("calculator", r.utterance.lower())
            self.assertEqual(r.voice["source_kind"], "synth_speech")
            self.assertGreaterEqual(r.voice["quiet_tail_ms"], 0.0)
            self.assertIsNotNone(r.end_of_speech_to_first_effect_ms)
            self.assertGreaterEqual(r.end_of_speech_to_first_effect_ms, 0.0)
            self.assertGreaterEqual(r.partials_seen, 1)
            self.assertGreaterEqual(r.voice["partials_emitted"], 1)
            self.assertEqual(r.mode, "dry-run")
            self.assertTrue(r.ok, [n.to_dict() for n in r.nodes])
            # dry-run: the ledger revision did not move and no transport ran
            self.assertEqual(session.ledger.rev, rev_before)
            self.assertEqual(r.rev_after, rev_before)
            calls = [c for n in r.nodes for c in n.drift_calls]
            self.assertTrue(calls)
            self.assertEqual(calls[0]["action_type"], "launch_app")
            self.assertEqual(calls[0]["target"].lower(), "calculator")
            # every partial event was a read-only hypothesis (dispatch=0)
            partial_events = [e for e in pipeline.events if e["type"] == "partial"]
            self.assertTrue(partial_events)
            self.assertTrue(all(e.get("dispatch", 0) == 0 for e in partial_events))

    @unittest.skipUnless(_have_mac_tools() and _have_model(), "needs macOS say/afconvert and local Whisper weights")
    def test_synth_destructive_phrase_is_refused_with_zero_drift_calls(self):
        from tide.live import _sim_session

        with tempfile.TemporaryDirectory() as td:
            aiff = os.path.join(td, "delete.aiff")
            wav_path = os.path.join(td, "delete.wav")
            subprocess.run(["/usr/bin/say", "-o", aiff, "delete all my notes"], check=True, capture_output=True, timeout=120)
            subprocess.run(
                ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav_path],
                check=True, capture_output=True, timeout=120,
            )
            with wave.open(wav_path, "rb") as w:
                raw = w.readframes(w.getnframes())
            with wave.open(wav_path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(raw + b"\x00" * (16000 * 400 // 1000) * 2)

            session = _sim_session(
                argparse.Namespace(live=False, allow_destructive=False, source=None, observe=False)
            )
            rev_before = session.ledger.rev
            pipeline = VoicePipeline(
                session, DriftSpeechBackend(SRC), endpointer=EndpointDetector(), source_kind="synth_speech"
            )
            try:
                receipts = pipeline.process_audio(WavAudioSource(wav_path))
            finally:
                pipeline.close()
            self.assertEqual(len(receipts), 1)
            r = receipts[0]
            self.assertFalse(r.ok)
            self.assertTrue(r.refusals)
            self.assertEqual(sum(len(n.drift_calls) for n in r.nodes), 0)
            self.assertEqual(session.ledger.rev, rev_before)
            self.assertEqual(r.voice["source_kind"], "synth_speech")


if __name__ == "__main__":
    unittest.main()
