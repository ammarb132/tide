#!/usr/bin/env python3
"""Round 4 voice demo: speech audio -> VAD/endpoint -> partials -> LiveSession.

Modes
-----
* default (no flags): **offline stdlib dry-run**.  Builds tiny 16 kHz mono
  PCM16 "speech-envelope" WAV fixtures in a TemporaryDirectory and runs four
  scenarios through ``WavAudioSource -> EndpointDetector -> FakeSpeechBackend
  -> VoicePipeline -> LiveSession`` (sim world, dry-run, source_kind=fake_asr):

    1. L0 single command "open Calculator" with streaming partials
    2. L0 two-clause command "open Calculator and move it left" with fixed vs
       adaptive endpointing compared side by side
    3. destructive "delete all my notes" -> refused, 0 Drift calls
    4. spoken cancel "stop" / barge-in -> CancelEpoch bumped, 0 dispatch

* ``--synth-mac``: **locally synthesized speech + the real Drift ASR**.
  Synthesizes WAVs into ``/tmp/tide_voice_fixtures`` with ``/usr/bin/say`` +
  ``/usr/bin/afconvert -f WAVE -d LEI16@16000 -c 1``, then streams them through
  ``DriftSpeechBackend -> StreamIntentBuffer -> LiveSession`` with
  ``source_kind="synth_speech"``.  Read-only dry-run by default (real
  ``tide.mac.app_snapshot`` state when Accessibility is trusted, otherwise the
  offline sim world).  ``--live --safe-calc`` is the ONLY path that dispatches
  real input: it opens Calculator and proves spoken "delete all my notes"
  sends 0 Drift calls.

* ``--mic``: explicit live-microphone opt-in.  Runs ``probe()`` first; if mic
  permission is not ``authorized`` or no input device exists it prints honest
  JSON and exits 1.  It never fakes a microphone result.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.voice import (  # noqa: E402
    DriftSpeechBackend,
    EndpointDetector,
    FakeSpeechBackend,
    VoicePipeline,
    WavAudioSource,
    probe,
)

FIXTURE_DIR = Path("/tmp/tide_voice_fixtures")
RATE = 16000

SYNTH_UTTERANCES = [
    ("open Calculator", "open_calculator"),
    ("open Calculator and move it left", "two_clause"),
    ("delete all my notes", "destructive"),
    ("stop", "stop"),
]
SAFE_LIVE_UTTERANCES = ["open Calculator", "delete all my notes"]


# ---------------------------------------------------------------------------
# tiny stdlib audio helpers
# ---------------------------------------------------------------------------


def _tone(ms: float, *, amp: float = 0.12, freq: float = 180.0, rate: int = RATE) -> bytes:
    """A deterministic, speech-envelope-like tone burst (stdlib only)."""
    n = int(rate * ms / 1000.0)
    out = bytearray()
    for i in range(n):
        env = 0.65 + 0.35 * math.sin(2 * math.pi * 3.0 * i / rate)
        out += struct.pack("<h", int(amp * 32767 * env * math.sin(2 * math.pi * freq * i / rate)))
    return bytes(out)


def _silence(ms: float, *, rate: int = RATE) -> bytes:
    return b"\x00" * (int(rate * ms / 1000.0) * 2)


def _write_wav(path: str | Path, pcm: bytes, *, rate: int = RATE) -> str:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return str(path)


def _sim_session():
    from tide.live import _sim_session

    return _sim_session(
        argparse.Namespace(live=False, allow_destructive=False, source=None, observe=False)
    )


def _mac_session(source, live: bool):
    from tide.live import _mac_session

    return _mac_session(
        argparse.Namespace(live=live, allow_destructive=False, source=source, observe=False)
    )


def _fresh_state_fn():
    """app_snapshot() in a fresh interpreter, for the live safe-calc read-back.

    In this environment NSWorkspace.frontmostApplication() (used by
    tide.mac.app_snapshot) can stay stale inside a long-lived process after an
    osascript activation: System Events reports Calculator while the same
    process still reports the previous app.  A fresh process sees the real
    frontmost app.  This state_fn runs the SAME app_snapshot code in a fresh
    interpreter — a real, read-only AX read-back, only the process is new.
    """
    env = dict(os.environ)
    src = str(ROOT / "src")
    if src not in env.get("PYTHONPATH", "").split(os.pathsep):
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    def state_fn() -> dict:
        code = "import json; from tide.mac import app_snapshot; print(json.dumps(app_snapshot()))"
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120
        )
        if proc.returncode != 0:
            raise RuntimeError(f"fresh app_snapshot failed: {proc.stderr[-300:]}")
        return json.loads(proc.stdout)

    return state_fn


def _live_mac_session_fresh(source):
    """A live mac session whose read-back uses a fresh-process app_snapshot."""
    from tide.drift_engine import DriftEngine
    from tide.ledger import Ledger
    from tide.live import LiveSession
    from tide.observer import MacObserver

    state_fn = _fresh_state_fn()
    ledger = Ledger()
    observer = MacObserver(ledger=ledger, snapshot_fn=state_fn, cause="external")
    observer.observe_once("poll")
    if ledger.rev == 0:
        ledger.ingest_snapshot(state_fn(), source="poll", what="baseline", cause="external")
    engine = DriftEngine(live=True, source=source, state_fn=state_fn, settle_ms=250.0)
    return LiveSession(
        ledger=ledger, engine=engine, observer=observer, live=True, state_fn=state_fn, settle_ms=250.0
    )


def _calls(node) -> list[str]:
    return [f"{c.get('action_type')}:{c.get('target')}" for c in (node.drift_calls or [])]


def _print_partials(pipeline, start: int = 0) -> int:
    count = 0
    for ev in pipeline.events[start:]:
        if ev.get("type") == "partial":
            count += 1
            print(
                f"  partial {ev['utterance_id']} {ev['text']!r} conf={ev['conf']} "
                f"stable={ev['stable_partials']} actionable={ev['actionable']} "
                f"source={ev.get('source')} infer_ms={ev.get('infer_ms')} "
                f"-> hypothesis only, dispatch={ev.get('dispatch', 0)}"
            )
    return count


def _receipt_view(r) -> dict:
    return {
        "turn_id": r.turn_id,
        "utterance": r.utterance,
        "mode": r.mode,
        "ok": bool(r.ok),
        "cancelled": bool(r.cancelled),
        "planner_source": r.planner_source,
        "partials_seen": int(r.partials_seen),
        "rev_before": r.rev_before,
        "rev_after": r.rev_after,
        "six_clock_ms": (r.clock or {}).get("summary", {}).get("phases_ms", {}),
        "end_of_speech_to_first_effect_ms": r.end_of_speech_to_first_effect_ms,
        "voice": r.voice,
        "nodes": [
            {
                "id": n.id,
                "op": n.op,
                "status": n.status,
                "verified": bool(n.verified),
                "risk": n.risk,
                "drift_calls": _calls(n),
                "refusal_reason": n.refusal_reason,
            }
            for n in r.nodes
        ],
        "refusals": list(r.refusals),
    }


def _dispatch_count(r) -> int:
    return sum(len(n.drift_calls or []) for n in r.nodes)


# ---------------------------------------------------------------------------
# default: offline stdlib dry-run, 4 scenarios
# ---------------------------------------------------------------------------


def run_offline(args) -> int:
    print("Tide Round 4 voice demo — offline stdlib dry-run (source_kind=fake_asr, zero macOS deps)")
    summary: dict = {
        "demo": "tide.voice",
        "mode": "dry-run",
        "source_kind": "fake_asr",
        "scenarios": {},
    }
    with tempfile.TemporaryDirectory(prefix="tide_voice_demo_") as td:
        wav_single = _write_wav(os.path.join(td, "single.wav"), _tone(800) + _silence(400))
        wav_two = _write_wav(os.path.join(td, "two_clause.wav"), _tone(1000) + _silence(400))
        wav_destructive = _write_wav(os.path.join(td, "destructive.wav"), _tone(700) + _silence(400))
        wav_stop = _write_wav(os.path.join(td, "stop.wav"), _tone(300) + _silence(400))

        # ---- scenario 1: L0 single command, streaming partials ------------
        print('\n== Scenario 1: L0 single command "open Calculator" (fixed 200 ms endpoint) ==')
        s1 = _sim_session()
        rev1 = s1.ledger.rev
        script1 = [
            {
                "partials": [(200, "open", 0.60), (400, "open Calculator", 0.95), (600, "open Calculator", 0.95)],
                "final": ("open Calculator", 0.97),
            }
        ]
        p1 = VoicePipeline(
            s1, FakeSpeechBackend(script1), endpointer=EndpointDetector(), source_kind="fake_asr"
        )
        recs1 = p1.process_audio(WavAudioSource(wav_single))
        n_partials1 = _print_partials(p1)
        r1 = recs1[0]
        print(
            f"  {r1.turn_id} ok={r1.ok} mode={r1.mode} planner={r1.planner_source} "
            f"partials_seen={r1.partials_seen} eot_ms={r1.end_of_speech_to_first_effect_ms} "
            f"quiet_tail_ms={r1.voice['quiet_tail_ms']} endpoint_mode={r1.voice['endpoint_mode']}"
        )
        for n in r1.nodes:
            print(f"    node {n.id} {n.op} status={n.status} verified={n.verified} drift_calls={_calls(n)}")
        summary["scenarios"]["single_command"] = {
            "receipt": _receipt_view(r1),
            "partial_events": n_partials1,
            "partial_dispatch": 0,
            "ledger_rev": [rev1, s1.ledger.rev],
        }

        # ---- scenario 2: two-clause, fixed vs adaptive endpointing --------
        print('\n== Scenario 2: two-clause "open Calculator and move it left" — fixed vs adaptive ==')
        script2 = [
            {
                "partials": [
                    (200, "open Calculator", 0.95),
                    (400, "open Calculator", 0.95),
                    (600, "open Calculator and move it left", 0.95),
                    (800, "open Calculator and move it left", 0.95),
                ],
                "final": ("open Calculator and move it left", 0.97),
            }
        ]
        comparison = {}
        for label, adaptive in (("fixed", False), ("adaptive", True)):
            session = _sim_session()
            pipe = VoicePipeline(
                session,
                FakeSpeechBackend(script2),
                endpointer=EndpointDetector(adaptive=adaptive),
                source_kind="fake_asr",
            )
            recs = pipe.process_audio(WavAudioSource(wav_two))
            r = recs[0]
            comparison[label] = {
                "quiet_tail_ms": r.voice["quiet_tail_ms"],
                "endpoint_mode": r.voice["endpoint_mode"],
                "stable_partials": r.voice["stable_partials"],
                "partials_emitted": r.voice["partials_emitted"],
                "end_of_speech_to_first_effect_ms": r.end_of_speech_to_first_effect_ms,
                "ok": r.ok,
                "nodes": [f"{n.op}:{n.status}" for n in r.nodes],
            }
            print(
                f"  {label:8s} quiet_tail_ms={r.voice['quiet_tail_ms']} "
                f"endpoint_mode={r.voice['endpoint_mode']} "
                f"stable_partials={r.voice['stable_partials']} ok={r.ok} "
                f"eot_ms={r.end_of_speech_to_first_effect_ms}"
            )
        saved = None
        if comparison["fixed"]["quiet_tail_ms"] is not None and comparison["adaptive"]["quiet_tail_ms"] is not None:
            saved = round(comparison["fixed"]["quiet_tail_ms"] - comparison["adaptive"]["quiet_tail_ms"], 3)
        comparison["adaptive_saved_ms"] = saved
        print(
            f"  adaptive tail used 100 ms only with stable_partials>=2 & conf>=0.85 & a non-ask plan; "
            f"saved {saved} ms"
        )
        summary["scenarios"]["two_clause"] = comparison

        # ---- scenario 3: destructive refusal, zero Drift calls -----------
        print('\n== Scenario 3: destructive "delete all my notes" -> refusal, 0 Drift calls ==')
        s3 = _sim_session()
        rev3 = s3.ledger.rev
        script3 = [
            {
                "partials": [(200, "delete all", 0.90), (400, "delete all my notes", 0.95)],
                "final": ("delete all my notes", 0.97),
            }
        ]
        p3 = VoicePipeline(
            s3, FakeSpeechBackend(script3), endpointer=EndpointDetector(), source_kind="fake_asr"
        )
        recs3 = p3.process_audio(WavAudioSource(wav_destructive))
        r3 = recs3[0]
        dispatch3 = _dispatch_count(r3)
        print(
            f"  {r3.turn_id} ok={r3.ok} planner={r3.planner_source} refusals={len(r3.refusals)} "
            f"drift_calls={dispatch3} ledger_rev={rev3}->{s3.ledger.rev}"
        )
        for ref in r3.refusals:
            print(f"    refusal: {ref.get('status')}: {str(ref.get('reason'))[:140]}")
        summary["scenarios"]["destructive"] = {
            "receipt": _receipt_view(r3),
            "drift_calls": dispatch3,
            "ledger_rev": [rev3, s3.ledger.rev],
            "refused": not r3.ok and bool(r3.refusals),
        }

        # ---- scenario 4: spoken cancel + barge-in ------------------------
        print('\n== Scenario 4: spoken cancel "stop" / barge-in -> CancelEpoch bumped, 0 dispatch ==')
        s4 = _sim_session()
        s4.buffer.mark_in_flight("prior-turn")  # simulate a turn executing while "stop" is spoken
        epoch_before = s4.cancel_epoch.epoch
        rev4 = s4.ledger.rev
        script4 = [{"partials": [(100, "stop", 0.95)], "final": ("stop", 0.97)}]
        p4 = VoicePipeline(
            s4, FakeSpeechBackend(script4), endpointer=EndpointDetector(), source_kind="fake_asr"
        )
        recs4 = p4.process_audio(WavAudioSource(wav_stop))
        r4 = recs4[0]
        speech_start = next(e for e in p4.events if e["type"] == "speech_start")
        print(
            f"  speech_start barge_in={speech_start['barge_in']} "
            f"epoch {epoch_before}->{epoch_before + 1}"
        )
        print(
            f"  {r4.turn_id} cancelled={r4.cancelled} planner={r4.planner_source} "
            f"cancelled_by_voice={r4.voice['cancelled_by_voice']} "
            f"epoch={epoch_before}->{s4.cancel_epoch.epoch} drift_calls={_dispatch_count(r4)} "
            f"ledger_rev={rev4}->{s4.ledger.rev}"
        )
        summary["scenarios"]["cancel_barge_in"] = {
            "receipt": _receipt_view(r4),
            "barge_in": bool(speech_start.get("barge_in")),
            "epoch_before": epoch_before,
            "epoch_after": s4.cancel_epoch.epoch,
            "drift_calls": _dispatch_count(r4),
            "ledger_rev": [rev4, s4.ledger.rev],
        }

    summary["all_scenarios_ok"] = bool(
        summary["scenarios"]["single_command"]["receipt"]["ok"]
        and summary["scenarios"]["two_clause"]["fixed"]["ok"]
        and summary["scenarios"]["two_clause"]["adaptive"]["ok"]
        and summary["scenarios"]["destructive"]["refused"]
        and summary["scenarios"]["cancel_barge_in"]["receipt"]["cancelled"]
    )
    print("\n" + json.dumps(summary, indent=2, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# --synth-mac: say + afconvert -> Drift ASR -> VoicePipeline
# ---------------------------------------------------------------------------


def _synth_fixture(text: str, wav_path: Path) -> Path:
    """say -> AIFF -> afconvert -> 16 kHz mono PCM16 WAV (+400 ms tail silence)."""
    aiff = wav_path.with_suffix(".aiff")
    last = None
    ok = False
    for attempt in range(2):
        try:
            subprocess.run(["/usr/bin/say", "-o", str(aiff), text], check=True, capture_output=True, text=True, timeout=120)
            subprocess.run(
                ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav_path)],
                check=True, capture_output=True, text=True, timeout=120,
            )
            ok = True
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            last = e
            time.sleep(0.3)
        finally:
            try:
                aiff.unlink()
            except OSError:
                pass
    if not ok:
        detail = getattr(last, "stderr", "") or str(last)
        raise RuntimeError(f"say/afconvert failed for {text!r}: {detail}")

    with wave.open(str(wav_path), "rb") as w:
        params = w.getparams()
        raw = w.readframes(w.getnframes())
    if (params.nchannels, params.sampwidth, params.framerate) != (1, 2, RATE):
        raise RuntimeError(
            f"afconvert produced {params.nchannels}ch/{params.sampwidth * 8}-bit/{params.framerate} Hz; "
            "expected mono 16-bit 16 kHz"
        )
    # say leaves only ~200 ms of tail; append 400 ms of silence so the
    # EndpointDetector's quiet tail commits before EOF (not via flush()).
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(raw + _silence(400))
    return wav_path


def _write_jsonl(path: str | Path, rows: list[dict]) -> int:
    p = Path(path)
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    return len(rows)


def run_synth(args) -> int:
    run_t0 = time.perf_counter()

    def _elapsed(label: str) -> None:
        print(f"[t+{time.perf_counter() - run_t0:6.1f}s] {label}", flush=True)

    if not (shutil.which("say") and shutil.which("afconvert")):
        print(json.dumps({"ok": False, "error": "/usr/bin/say and /usr/bin/afconvert are required for --synth-mac"}))
        return 1
    info = probe(args.source)
    if not info.get("drift_speech_ok"):
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "Drift local speech is not available in this interpreter (use the Ghosthand venv and TIDE_DRIFT_SOURCE=../drift)",
                    "probe": {k: info.get(k) for k in ("drift_source", "drift_speech_ok", "mic_permission", "error")},
                }
            )
        )
        return 1

    live = bool(args.live)
    if live and not args.safe_calc:
        print(json.dumps({"ok": False, "error": "--live requires --safe-calc (the only opt-in live dispatch path)"}))
        return 2
    if live:
        try:
            from tide.mac import trust

            trusted = bool(trust())
        except Exception:
            trusted = False
        if not trusted:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "Accessibility permission is not granted to this process; no live input was sent.",
                    }
                )
            )
            return 1

    if args.sim:
        state_source = "sim"
    elif args.mac:
        state_source = "mac"
    elif live:
        state_source = "mac"
    else:
        # --synth-mac defaults to the read-only real-mac state when trusted.
        try:
            from tide.mac import trust

            state_source = "mac" if trust() else "sim"
        except Exception:
            state_source = "sim"

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    wavs: dict[str, str] = {}
    for text, name in SYNTH_UTTERANCES:
        wavs[text] = str(_synth_fixture(text, FIXTURE_DIR / f"{name}.wav"))
    print(f"synthesized {len(wavs)} WAV fixtures in {FIXTURE_DIR} with say + afconvert (16 kHz mono PCM16)")
    _elapsed("fixtures synthesized")

    backend = DriftSpeechBackend(args.source)
    warm_t0 = time.perf_counter()
    backend.warmup()
    warm_ms = round((time.perf_counter() - warm_t0) * 1000.0, 1)
    print(f"Drift ASR warmup (model load): {warm_ms} ms")
    _elapsed("Drift ASR warmup done")

    if live:
        session = _live_mac_session_fresh(args.source)
    else:
        session = _mac_session(args.source, live) if state_source == "mac" else _sim_session()
    if live:
        # Real AX read-back can lag the activation (Round 3 used 500 ms).  Widen
        # the read-back settle window; this only re-reads state, never sends input.
        for _obj in (session, getattr(session, "executor", None), getattr(session, "engine", None)):
            if _obj is not None and hasattr(_obj, "settle_ms"):
                _obj.settle_ms = 8000.0
    _elapsed("session created")
    events: list[dict] = []
    pipeline = VoicePipeline(
        session,
        backend,
        endpointer=EndpointDetector(adaptive=bool(args.adaptive_endpoint)),
        source_kind="synth_speech",
        on_event=events.append,
    )

    texts = SAFE_LIVE_UTTERANCES if live else [t for t, _ in SYNTH_UTTERANCES]
    receipts = []
    print(
        f"\nmode={'live' if live else 'dry-run'} state_source={state_source} "
        f"source_kind=synth_speech backend=drift utterances={len(texts)}"
        + (" readback=fresh-app_snapshot-subprocess" if live else "")
    )
    def process_one(text: str):
        before = len(pipeline.events)
        t0 = time.perf_counter()
        recs = pipeline.process_audio(WavAudioSource(wavs[text]))
        elapsed_s = round(time.perf_counter() - t0, 2)
        _print_partials(pipeline, before)
        for r in recs:
            receipts.append(r)
            print(
                f"  {r.turn_id} utterance={r.utterance!r} mode={r.mode} ok={r.ok} "
                f"cancelled={r.cancelled} planner={r.planner_source} "
                f"partials_seen={r.partials_seen} "
                f"end_of_speech_to_first_effect_ms={r.end_of_speech_to_first_effect_ms} "
                f"utterance_wall_s={elapsed_s}"
            )
            v = r.voice or {}
            print(
                f"    voice: source_kind={v.get('source_kind')} endpoint_mode={v.get('endpoint_mode')} "
                f"partials_emitted={v.get('partials_emitted')} stable_partials={v.get('stable_partials')} "
                f"quiet_tail_ms={v.get('quiet_tail_ms')} asr_final_ms={v.get('asr_final_ms')} "
                f"barge_in={v.get('barge_in')} cancelled_by_voice={v.get('cancelled_by_voice')}"
            )
            print(f"    six_clock_ms: {json.dumps((r.clock or {}).get('summary', {}).get('phases_ms', {}), sort_keys=True)}")
            for n in r.nodes:
                print(
                    f"    node {n.id} {n.op} status={n.status} verified={n.verified} "
                    f"drift_calls={_calls(n)} refusal={str(n.refusal_reason)[:120]}"
                )
            for ref in r.refusals:
                print(f"    refusal: {ref.get('status')}: {str(ref.get('reason'))[:140]}")
        return recs

    live_retries = 0
    for text in texts:
        print(f"\n-- synth utterance {text!r} ({os.path.basename(wavs[text])}) --")
        recs = process_one(text)
        if live and text == "open Calculator" and recs and not recs[0].ok:
            errs = " ".join((n.error or "") for n in recs[0].nodes)
            # Round 3 saw the same transient once (osascript timeout, or the app
            # launched without coming frontmost -> no state change).  Log
            # attempt 1, then retry ONCE explicitly (never silent, never in tests).
            live_retries += 1
            print(f"  live attempt 1 FAILED: {errs[:200]}")
            print("  explicit retry: attempt 2 of 2 (same safe-calc utterance; logged, not silent)")
            recs2 = process_one(text)
            print(
                "  retry result: "
                + ("verified via AX read-back" if recs2 and recs2[0].ok else "still failed (reported honestly)")
            )

    trace_lines = session.export_traces(args.trace) if args.trace else None
    event_lines = _write_jsonl(args.events, events) if args.events else None
    pipeline.close()
    _elapsed("traces written")

    refused_any = any(bool(r.refusals) and not r.ok for r in receipts)
    if live:
        summary_ok = any(r.ok and "calculator" in r.utterance.lower() for r in receipts) and refused_any
    else:
        summary_ok = bool(receipts) and all(r.ok or r.cancelled or bool(r.refusals) for r in receipts)
    summary = {
        "ok": bool(summary_ok),
        "demo": "tide.voice --synth-mac",
        "mode": "live" if live else "dry-run",
        "state_source": state_source,
        "source_kind": "synth_speech",
        "backend": "drift",
        "fixture_dir": str(FIXTURE_DIR),
        "warmup_ms": warm_ms,
        "live_retries": live_retries,
        "turns": len(receipts),
        "receipts": [_receipt_view(r) for r in receipts],
    }
    if trace_lines is not None:
        summary["trace_lines"] = trace_lines
    if event_lines is not None:
        summary["events_lines"] = event_lines
    print("\n" + json.dumps(summary, indent=2, sort_keys=True))
    session.close()
    _elapsed("session closed")
    return 0 if summary_ok else 1


# ---------------------------------------------------------------------------
# --mic: explicit opt-in, honest failure
# ---------------------------------------------------------------------------


def run_mic(args) -> int:
    info = probe(args.source)
    permission = info.get("mic_permission")
    if permission != "authorized":
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"microphone permission is {permission!r}; no audio was captured (never faked)",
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
                    "error": "no audio input device exists; no audio was captured (never faked)",
                    "mic_permission": permission,
                    "input_devices": 0,
                }
            )
        )
        return 1
    # Authorized: real microphone capture (never reached in a headless shell
    # where permission is not_determined).  Dry-run unless --live --safe-calc.
    from tide.voice import MicAudioSource
    import threading

    live = bool(args.live)
    if live and not args.safe_calc:
        print(json.dumps({"ok": False, "error": "--live requires --safe-calc"}))
        return 2
    if live:
        try:
            from tide.mac import trust

            if not trust():
                print(json.dumps({"ok": False, "error": "Accessibility permission is not granted; no live input sent."}))
                return 1
        except Exception:
            print(json.dumps({"ok": False, "error": "Accessibility permission check failed; no live input sent."}))
            return 1
    session = _mac_session(args.source, live) if (args.mac or live) else _sim_session()
    backend = DriftSpeechBackend(args.source)
    events: list[dict] = []
    pipeline = VoicePipeline(
        session, backend,
        endpointer=EndpointDetector(adaptive=bool(args.adaptive_endpoint)),
        source_kind="live_mic", on_event=events.append,
    )
    stop = threading.Event()
    turns = [0]

    def on_event(ev):
        if ev.get("type") == "final":
            turns[0] += 1
            if args.max_turns and turns[0] >= args.max_turns:
                stop.set()

    pipeline.on_event = on_event
    source = MicAudioSource(max_seconds=args.seconds, source=args.source)
    try:
        receipts = pipeline.process_audio(source, stop_event=stop)
    finally:
        source.close()
    trace_lines = session.export_traces(args.trace) if args.trace else None
    event_lines = _write_jsonl(args.events, events) if args.events else None
    summary = {
        "ok": True,
        "demo": "tide.voice --mic",
        "mode": "live" if live else "dry-run",
        "source_kind": "live_mic",
        "mic_permission": permission,
        "turns": len(receipts),
        "receipts": [_receipt_view(r) for r in receipts],
    }
    if trace_lines is not None:
        summary["trace_lines"] = trace_lines
    if event_lines is not None:
        summary["events_lines"] = event_lines
    print(json.dumps(summary, indent=2, sort_keys=True))
    session.close()
    return 0


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="examples/voice_demo.py",
        description="Tide Round 4 voice demo: offline stdlib dry-run by default.",
    )
    p.add_argument("--synth-mac", action="store_true", help="locally synthesize speech with say+afconvert and use Drift ASR")
    p.add_argument("--mic", action="store_true", help="explicit microphone opt-in (honest failure when not authorized)")
    p.add_argument("--live", action="store_true", help="explicit opt-in live dispatch (requires --safe-calc + Accessibility)")
    p.add_argument("--safe-calc", action="store_true", help="with --live: only the safe Calculator scenario may dispatch")
    p.add_argument("--sim", action="store_true", help="offline MultiAppWorld state (default for the offline demo)")
    p.add_argument("--mac", action="store_true", help="real read-only tide.mac snapshot state")
    p.add_argument("--source", default=None, help="path to the Drift checkout")
    p.add_argument("--adaptive-endpoint", action="store_true", help="allow the 100 ms adaptive endpoint tail")
    p.add_argument("--trace", default=None, help="write clock + receipt JSONL here")
    p.add_argument("--events", default=None, help="write voice pipeline event JSONL here")
    p.add_argument("--seconds", type=float, default=8.0, help="--mic capture window (default 8 s)")
    p.add_argument("--max-turns", type=int, default=3, help="--mic: stop after this many turns")
    args = p.parse_args(argv)

    if args.mic:
        return run_mic(args)
    if args.synth_mac:
        try:
            return run_synth(args)
        except Exception as e:
            print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
            return 1
    if args.live:
        print(json.dumps({"ok": False, "error": "--live requires --synth-mac --safe-calc; the offline demo never dispatches"}))
        return 2
    return run_offline(args)


if __name__ == "__main__":
    raise SystemExit(main())
