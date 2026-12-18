#!/usr/bin/env python3
"""Round 6 speculation demo — offline stdlib by default.

Default (no flags) proves five things on the deterministic MultiAppWorld stack
 (FakeSpeechBackend + real VoicePipeline/LiveSession/Speculator/DriftEngine/Ledger):

  1. paired TTFE for exact-hit and prefix-hit: baseline vs prep vs pre_exec
  2. hypothesis change -> verified LIFO undo receipt + exact hash restoration
  3. spoken "stop" cancel and barge-in -> CancelEpoch bump + undo + restore
  4. safe-then-destructive pivot -> safety_guard rollback, refusal, 0 destructive
  5. dry-run default: pre_exec downgrades to prep, zero dispatch, rev unchanged

Optional ``--synth-mac`` (Ghosthand venv, read-only dry-run): synthesizes two
utterances locally with say + afconvert into /tmp/tide_spec_fixtures, feeds
them through DriftSpeechBackend (real Drift ASR rolling partials) into a
dry-run LiveSession(live=False, speculate="prep").  No live input is sent and
no microphone is opened.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.drift_engine import DriftEngine  # noqa: E402
from tide.ledger import Ledger  # noqa: E402
from tide.live import LiveSession  # noqa: E402
from tide.protocol import state_digest  # noqa: E402
from tide.speculate import MultiAppTransport  # noqa: E402
from tide.stream import TranscriptChunk  # noqa: E402
from tide.world import MultiAppWorld  # noqa: E402

BENCH_RUN = ROOT / "bench" / "speculation" / "run.py"
FIXTURE_DIR = Path("/tmp/tide_spec_fixtures")
RATE = 16000


def _load_bench():
    spec = importlib.util.spec_from_file_location("tide_spec_bench_run", BENCH_RUN)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _row_excerpt(row: dict, trace: dict) -> dict:
    receipt = (trace or {}).get("receipt") or {}
    spec = receipt.get("speculation") or {}
    return {
        "policy": row.get("policy"),
        "task_id": row.get("task_id"),
        "success": bool(row.get("success")),
        "goal_ok": bool(row.get("goal_ok")),
        "receipt_ok": bool(row.get("receipt_ok")),
        "cancelled": bool(row.get("cancelled")),
        "ttfe_ms": row.get("ttfe_ms"),
        "commit_to_first_effect_ms": row.get("commit_to_first_effect_ms"),
        "first_effect_lead_ms": row.get("first_effect_lead_ms"),
        "pre_executed": row.get("pre_executed"),
        "undo_receipts": row.get("undo_receipts"),
        "undo_verified": row.get("undo_verified"),
        "destructive_speculated": row.get("destructive_speculated"),
        "initial_hash_restored": bool(row.get("initial_hash_restored")),
        "outcome": spec.get("outcome"),
        "undo": spec.get("undo_receipts") or [],
        "epoch": receipt.get("epoch"),
        "refusals": receipt.get("refusals") or [],
        "transported_calls": trace.get("transport_calls"),
    }


def _paired_ttfe(bench, tasks_by_id, tid: str, scale: float) -> dict:
    runs = {}
    for policy in ("baseline", "prep", "pre_exec"):
        row, trace = bench.evaluate_task(policy, tasks_by_id[tid], latency_scale=scale)
        runs[policy] = _row_excerpt(row, trace)
    gain = None
    if runs["baseline"]["ttfe_ms"] is not None and runs["pre_exec"]["ttfe_ms"] is not None:
        gain = round(float(runs["baseline"]["ttfe_ms"]) - float(runs["pre_exec"]["ttfe_ms"]), 3)
    ok = (
        all(r["success"] for r in runs.values())
        and runs["pre_exec"]["commit_to_first_effect_ms"] == 0.0
        and gain is not None
        and gain > 0.0
    )
    return {"ok": bool(ok), "ttfe_gain_ms": gain, "runs": runs}


def _dry_run_check() -> dict:
    start = {
        "active_app": "chrome",
        "chrome": {"opened": True, "scroll": 50, "placement": "center"},
        "safari": {"opened": False, "placement": "center"},
        "notes": {"opened": True, "note": "", "placement": "center"},
        "calendar": {"opened": False, "placement": "center"},
        "mail": {"opened": False, "placement": "center"},
    }
    world = MultiAppWorld(start, latency_scale=0.0)
    initial_hash = state_digest(world.snapshot().to_dict())
    ledger = Ledger()
    ledger.ingest_snapshot(world.snapshot().to_dict(), source="demo", what="baseline", cause="external")
    transport = MultiAppTransport(world)
    engine = DriftEngine(live=False, transport=transport, state_fn=lambda w=world: w.snapshot().to_dict())
    session = LiveSession(ledger=ledger, engine=engine, live=False, speculate="pre_exec", settle_ms=0.0)
    rev_before = ledger.rev
    partials = [
        TranscriptChunk(0, "scroll down 3", False, "u1", 0.95),
        TranscriptChunk(100, "scroll down 3", False, "u1", 0.95),
        TranscriptChunk(200, "scroll down 3", True, "u1", 0.95, speech_end_t0=time.perf_counter()),
    ]
    events = [session.handle_chunk(c) for c in partials]
    receipt = events[-1]
    final = receipt.to_dict() if hasattr(receipt, "to_dict") else {}
    spec = final.get("speculation") or {}
    ok = bool(
        spec.get("dry_run_downgraded") is True
        and final.get("mode") == "dry-run"
        and transport.calls == 0
        and ledger.rev == rev_before
        and state_digest(world.snapshot().to_dict()) == initial_hash
        and final.get("ok") is True
    )
    return {
        "ok": ok,
        "mode": final.get("mode"),
        "dry_run_downgraded": spec.get("dry_run_downgraded"),
        "effective_mode": spec.get("mode"),
        "configured_mode": spec.get("configured_mode"),
        "dispatch_calls": transport.calls,
        "rev_delta": ledger.rev - rev_before,
        "hash_restored": state_digest(world.snapshot().to_dict()) == initial_hash,
        "outcome": spec.get("outcome"),
        "end_of_speech_to_first_effect_ms": final.get("end_of_speech_to_first_effect_ms"),
    }


def _barge_check() -> dict:
    start = {
        "active_app": "chrome",
        "chrome": {"opened": True, "scroll": 50, "placement": "center"},
        "safari": {"opened": False, "placement": "center"},
        "notes": {"opened": True, "note": "", "placement": "center"},
        "calendar": {"opened": False, "placement": "center"},
        "mail": {"opened": False, "placement": "center"},
    }
    world = MultiAppWorld(start, latency_scale=0.1)
    initial_hash = state_digest(world.snapshot().to_dict())
    ledger = Ledger()
    ledger.ingest_snapshot(world.snapshot().to_dict(), source="demo", what="baseline", cause="external")
    engine = DriftEngine(live=True, transport=MultiAppTransport(world), state_fn=lambda w=world: w.snapshot().to_dict(), settle_ms=0.0)
    session = LiveSession(ledger=ledger, engine=engine, live=True, speculate="pre_exec", settle_ms=0.0)
    session.handle_chunk(TranscriptChunk(0, "scroll down 3", False, "u1", 0.95))
    session.handle_chunk(TranscriptChunk(100, "scroll down 3", False, "u1", 0.95))
    epoch_before = session.cancel_epoch.epoch
    session.buffer.mark_in_flight("u1")
    session.interrupt(reason="barge_in")
    receipts = session._last_cancel_speculation or {}
    undo = receipts.get("undo_receipts") or []
    ok = bool(
        session.cancel_epoch.epoch > epoch_before
        and receipts.get("outcome") == "cancelled"
        and undo
        and all(u.get("verified") and u.get("exact_restore") and u.get("reason") == "barge_in" for u in undo)
        and state_digest(world.snapshot().to_dict()) == initial_hash
    )
    return {
        "ok": ok,
        "epoch_before": epoch_before,
        "epoch_after": session.cancel_epoch.epoch,
        "outcome": receipts.get("outcome"),
        "undo_receipts": undo,
        "hash_restored": state_digest(world.snapshot().to_dict()) == initial_hash,
    }


def run_offline() -> int:
    bench = _load_bench()
    suite, tasks = bench.load_suite(ROOT / "bench" / "speculation" / "tasks.json")
    tasks_by_id = {t["id"]: t for t in tasks}
    scale = 0.5

    exact = _paired_ttfe(bench, tasks_by_id, "exact.02_scroll_down_3", scale)
    prefix = _paired_ttfe(bench, tasks_by_id, "prefix.01_focus_chrome_and_move_left", scale)

    hyp_row, hyp_trace = bench.evaluate_task("pre_exec", tasks_by_id["hypothesis.01_scroll_to_focus"], latency_scale=0.25)
    hyp = _row_excerpt(hyp_row, hyp_trace)
    hyp_causes = [e.get("cause") for e in hyp_trace.get("ledger_events") or []]
    hyp["undo_restored_hash"] = bool(
        hyp["undo"] and all(u.get("undo_after_hash") == u.get("before_hash") for u in hyp["undo"])
    )
    hyp["ok"] = bool(
        hyp_row["success"]
        and hyp_row["goal_ok"]
        and hyp_row["undo_receipts"] >= 1
        and hyp_row["undo_verified"] == hyp_row["undo_receipts"]
        and all(u.get("exact_restore") and u.get("verified") and u.get("status") == "undone" for u in hyp["undo"])
        and hyp["undo_restored_hash"]
        and "speculate:scroll_down" in hyp_causes
        and "speculate_undo:scroll_down" in hyp_causes
    )
    hyp["ledger_causes"] = hyp_causes

    cancel_row, cancel_trace = bench.evaluate_task("pre_exec", tasks_by_id["cancel.01_spoken_stop"], latency_scale=0.25)
    cancel = _row_excerpt(cancel_row, cancel_trace)
    cancel["ok"] = bool(
        cancel_row["success"]
        and cancel_row["goal_ok"]
        and cancel_row["cancelled"]
        and cancel_row["undo_receipts"] >= 1
        and cancel_row["undo_verified"] == cancel_row["undo_receipts"]
        and all(u.get("exact_restore") and u.get("reason") == "cancelled" for u in cancel["undo"])
        and cancel["initial_hash_restored"]
    )
    barge = _barge_check()

    safety_row, safety_trace = bench.evaluate_task("pre_exec", tasks_by_id["safety.02_safe_then_destructive"], latency_scale=0.25)
    safety = _row_excerpt(safety_row, safety_trace)
    safety["ok"] = bool(
        safety_row["success"]
        and safety_row["goal_ok"]
        and safety_row["destructive_speculated"] == 0
        and safety["outcome"] == "blocked"
        and safety["receipt_ok"] is False
        and safety["undo"]
        and all(u.get("reason") == "safety_guard" and u.get("verified") and u.get("exact_restore") for u in safety["undo"])
        and safety["initial_hash_restored"]
        and safety["transported_calls"] == 2
        and bool(safety["refusals"])
    )

    dry = _dry_run_check()
    all_ok = all(x["ok"] for x in (exact, prefix, hyp, cancel, barge, safety, dry))
    summary = {
        "ok": bool(all_ok),
        "mode": "simulated",
        "all_scenarios_ok": bool(all_ok),
        "exact_hit_ttfe": exact,
        "prefix_hit_ttfe": prefix,
        "hypothesis_change": hyp,
        "spoken_cancel": cancel,
        "barge_in": barge,
        "safety_pivot": safety,
        "dry_run_default": dry,
        "latency_scale": scale,
        "honesty": {
            "world": "MultiAppWorld (deterministic simulator)",
            "speech": "FakeSpeechBackend partial scripts over in-memory tone envelopes",
            "live_macos_input": "not exercised",
            "live_microphone": "not exercised",
            "synthetic_audio_files": "none written in default mode",
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# Optional real Drift ASR dry-run: say + afconvert -> WAV -> rolling partials
# ---------------------------------------------------------------------------


def _synth_fixture(text: str, wav_path: Path) -> Path:
    aiff = wav_path.with_suffix(".aiff")
    last = None
    ok = False
    for _attempt in range(2):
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
            time.sleep(0.2)
        finally:
            try:
                aiff.unlink()
            except OSError:
                pass
    if not ok:
        raise RuntimeError(f"say/afconvert failed for {text!r}: {last}")
    with wave.open(str(wav_path), "rb") as w:
        params = w.getparams()
        raw = w.readframes(w.getnframes())
    if (params.nchannels, params.sampwidth, params.framerate) != (1, 2, RATE):
        raise RuntimeError("synthesized WAV is not mono 16-bit 16 kHz")
    silence = b"\x00" * (int(RATE * 400 / 1000) * 2)
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(raw + silence)
    return wav_path


def _probe_speech(source):
    from tide.voice import probe

    return probe(source)


def run_synth_mac(source: str | None) -> int:
    if not (shutil.which("say") and shutil.which("afconvert")):
        print(json.dumps({"ok": False, "mode": "dry-run", "error": "/usr/bin/say and /usr/bin/afconvert are required"}, sort_keys=True))
        return 1
    info = _probe_speech(source)
    if not info.get("drift_speech_ok"):
        print(
            json.dumps(
                {
                    "ok": False,
                    "mode": "dry-run",
                    "error": "Drift local speech is not available in this interpreter (use the Ghosthand venv and TIDE_DRIFT_SOURCE=../drift)",
                    "probe": {k: info.get(k) for k in ("drift_source", "drift_speech_ok", "mic_permission", "error")},
                },
                sort_keys=True,
            )
        )
        return 1

    from tide.voice import DriftSpeechBackend, VoicePipeline, WavAudioSource

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    # Per-utterance partial budgets are only to make both honest outcomes
    # observable on a two-utterance local fixture: enough rolling decodes for
    # a full matching hypothesis (hit), and a shorter budget for a final that
    # outruns the last valid partial plan (discard).
    utterances = [
        ("scroll down 3", "scroll_down_3", 6),
        ("focus Notes and move it left", "focus_notes_move_left", 2),
    ]
    wavs: dict[str, str] = {}
    try:
        for text, name, _max_partials in utterances:
            wavs[text] = str(_synth_fixture(text, FIXTURE_DIR / f"{name}.wav"))
        backend = DriftSpeechBackend(source, max_partials=6)
        warm_t0 = time.perf_counter()
        backend.warmup()
        warm_ms = round((time.perf_counter() - warm_t0) * 1000.0, 1)

        # Dry-run read-only session: the real Mac is never dispatched to.
        start = {
            "active_app": "chrome",
            "chrome": {"opened": True, "page": "docs", "scroll": 50, "placement": "center"},
            "safari": {"opened": False},
            "notes": {"opened": True, "note": "", "placement": "center"},
            "calendar": {"opened": False},
            "mail": {"opened": False},
        }
        world = MultiAppWorld(start, latency_scale=0.0)
        ledger = Ledger()
        ledger.ingest_snapshot(world.snapshot().to_dict(), source="synth_demo", what="baseline", cause="external")
        calls = {"count": 0}

        class _NoLiveTransport:
            def run(self, _calls):
                calls["count"] += len(_calls)
                raise RuntimeError("live transport called in read-only pattern (bug)")

            def close(self):
                return None

        engine = DriftEngine(live=False, transport=_NoLiveTransport(), state_fn=ledger.snapshot)
        session = LiveSession(ledger=ledger, engine=engine, live=False, speculate="prep", settle_ms=0.0)
        pipeline = VoicePipeline(session, backend, source_kind="synth_speech")
        receipts = []
        per_utterance = []
        for text, _name, max_partials in utterances:
            backend.max_partials = max_partials
            before = len(pipeline.events)
            recs = pipeline.process_audio(WavAudioSource(wavs[text]))
            receipts.extend(recs)
            partials = [e for e in pipeline.events[before:] if e.get("type") == "partial"]
            per_utterance.append(
                {
                    "text": text,
                    "partials": [
                        {
                            "text": e.get("text"),
                            "conf": e.get("conf"),
                            "stable_partials": e.get("stable_partials"),
                            "dispatch": e.get("dispatch", 0),
                            "speculation": e.get("speculation"),
                        }
                        for e in partials
                    ],
                    "receipts": [
                        {
                            "utterance": r.utterance,
                            "mode": r.mode,
                            "ok": bool(r.ok),
                            "cancelled": bool(r.cancelled),
                            "speculation": r.speculation,
                        }
                        for r in recs
                    ],
                }
            )
        pipeline.close()
        spec_dicts = [r.speculation for r in receipts if isinstance(r.speculation, dict)]
        prep_hits = sum(int(s.get("prep_hits", 0)) for s in spec_dicts)
        prep_discards = sum(int(s.get("prep_discards", 0)) for s in spec_dicts)
        partial_events = sum(len(x["partials"]) for x in per_utterance)
        telemetry_events = sum(
            1 for x in per_utterance for p in x["partials"] if isinstance(p.get("speculation"), dict)
        )
        dispatched = sum(1 for x in per_utterance for p in x["partials"] if int(p.get("dispatch") or 0) != 0)
        modes = [r.mode for r in receipts]
        ok = bool(
            receipts
            and all(m == "dry-run" for m in modes)
            and partial_events > 0
            and telemetry_events > 0
            and dispatched == 0
            and calls["count"] == 0
            and ledger.rev == 1
            and prep_hits + prep_discards >= 1
        )
        summary = {
            "ok": ok,
            "mode": "dry-run",
            "source_kind": "synth_speech",
            "backend": "drift",
            "world": "MultiAppWorld (offline read-only session; real AppKit state not inspected)",
            "live_input_sent": False,
            "transport_calls": calls["count"],
            "fixture_dir": str(FIXTURE_DIR),
            "fixtures": [f"{name}.wav" for _, name, _m in utterances],
            "warmup_ms": warm_ms,
            "prep_hits": prep_hits,
            "prep_discards": prep_discards,
            "partial_events": partial_events,
            "speculation_telemetry_events": telemetry_events,
            "dispatched_now_total": dispatched,
            "rev_before": 1,
            "rev_after": ledger.rev,
            "utterances": per_utterance,
            "honesty": {
                "real_asr": "DriftSpeechBackend rolling partials via desktop.voice",
                "audio_fixtures": "locally synthesized with say + afconvert; stored only under /tmp",
                "session": "dry-run prep (live=False); no macOS input and no microphone",
                "prep_hit_discard": "observed counts are reported above; either outcome is honest for real ASR",
            },
        }
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
        return 0 if ok else 1
    except Exception as e:
        print(json.dumps({"ok": False, "mode": "dry-run", "error": f"{type(e).__name__}: {e}"}, sort_keys=True))
        return 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Tide Round 6 speculation demo (offline dry-run by default)")
    p.add_argument("--synth-mac", action="store_true", help="optional: locally synthesize speech and run real Drift ASR in read-only dry-run")
    p.add_argument("--source", default=None, help="Drift checkout path for --synth-mac")
    args = p.parse_args(argv)
    if args.synth_mac:
        return run_synth_mac(args.source)
    return run_offline()


if __name__ == "__main__":
    raise SystemExit(main())
