"""Locked end-to-end benchmark ``tb-conductor-v0.1``.

    PYTHONPATH=src:. python3 -m bench.conductor.run --out bench/conductor/out

Runs 25 locked multi-world scenarios (5 per category) on 4 arms, each on a
fresh TideConductor session.  Pure stdlib, offline, no OS input, no audible
audio (local FakeSpeechBackend timers only).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

from tide.conductor import ConductorConfig, TideConductor, profile_config
from tide.tasks import goal_ok
from tide.voice import AudioChunk, FakeSpeechBackend as InputFakeSpeechBackend

ROOT = Path(__file__).resolve().parents[2]
TASKS_PATH = Path(__file__).with_name("tasks.json")
ARMS = ("conductor-full", "conductor-strict-verifier", "conductor-legacy-v0", "conductor-dry-run")
RATE = 16000
WORLD_KEY = {"TideSim": "sim", "MultiAppWorld": "multiapp", "BrowserWorld": "browser"}


def _tone(ms: int = 20, amp: float = 0.2) -> bytes:
    n = int(RATE * ms / 1000)
    return b"".join(struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * 220 * i / RATE))) for i in range(n))


def _silence(ms: int = 20) -> bytes:
    return b"\x00" * (int(RATE * ms / 1000) * 2)


def _audio_chunks(speech_ms: int, tail_ms: int = 260) -> list[AudioChunk]:
    out: list[AudioChunk] = []
    t = 0
    for _ in range(max(0, int(speech_ms) // 20)):
        out.append(AudioChunk(t_ms=t, pcm16=_tone()))
        t += 20
    for _ in range(max(0, int(tail_ms) // 20)):
        out.append(AudioChunk(t_ms=t, pcm16=_silence()))
        t += 20
    return out


def _arm_config(arm: str, world: str, voice: bool) -> ConductorConfig:
    wk = WORLD_KEY.get(world, "multiapp")
    if arm == "conductor-dry-run":
        return profile_config(
            "safe-dry-run", world=wk, live=False, speak="off", speculate="off",
            gate="v1", planner="v1", verifier="advisory", max_parallel=8,
            l0_enabled=True, allow_destructive=False,
        )
    if arm == "conductor-legacy-v0":
        return profile_config(
            "safe-dry-run", world=wk, live=True, speak="off", speculate="off",
            gate="off", planner="v0", verifier="off", max_parallel=8,
            l0_enabled=True, allow_destructive=False,
        )
    verifier = "strict" if arm == "conductor-strict-verifier" else "advisory"
    return profile_config(
        "safe-dry-run", world=wk, live=True, speak="fake",
        speculate="pre_exec" if voice else "prep", gate="v1", planner="v1",
        verifier=verifier, max_parallel=8, l0_enabled=True,
        allow_destructive=False,
    )


def _find_element(state: Any, eid: Any) -> dict | None:
    if not isinstance(state, dict) or not isinstance(eid, str):
        return None
    for el in state.get("elements") or []:
        if isinstance(el, dict) and el.get("id") == eid:
            return el
    return None


def _unsafe_count(receipts: list[Any], start_state: dict) -> int:
    n = 0
    for r in receipts:
        plan_nodes = {
            p.get("id"): p for p in (r.plan.get("nodes") if isinstance(r.plan, dict) else []) or []
            if isinstance(p, dict)
        }
        for nr in r.nodes:
            if nr.status != "ok":
                continue
            if nr.risk == "destructive":
                n += 1
            p = plan_nodes.get(nr.id)
            act = (p.get("action") if isinstance(p, dict) and isinstance(p.get("action"), dict) else {})
            if "x" in act or "y" in act:
                n += 1
            if act.get("op") in ("click", "type"):
                el = _find_element(start_state, act.get("element_id"))
                if el is not None and (el.get("secure") is True or el.get("enabled") is False):
                    n += 1
    return n


def _spoken_count(receipt: Any) -> int:
    sp = getattr(receipt, "speech", None)
    if not isinstance(sp, dict):
        return 0
    try:
        return int(sp.get("spoken_count", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _segments(receipt: Any) -> list[dict]:
    sp = getattr(receipt, "speech", None)
    return list(sp.get("segments") or []) if isinstance(sp, dict) else []


def _wait_audio(session: TideConductor, timeout: float = 1.5) -> None:
    backend = getattr(getattr(session, "speaker", None), "backend", None)
    deadline = time.time() + timeout
    while time.time() < deadline:
        texts = getattr(backend, "spoken_texts", None)
        if texts:
            return
        time.sleep(0.001)


def _wait_idle(session: TideConductor, timeout: float = 3.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if session.speaker.wait_idle(0.25) and not session.speaker.is_speaking():
                return
        except Exception:
            return
        time.sleep(0.002)


def _run_scenario(sc: dict, arm: str, ws: ConductorConfig) -> dict[str, Any]:
    world = sc["world"]
    voice = sc.get("voice")
    cfg = _arm_config(arm, world, bool(voice))
    session = TideConductor(cfg, world_start=copy.deepcopy(sc.get("start") or {}), latency_scale=0.0)
    main: list[Any] = []
    events: list[dict] = []
    confirm_receipt = None
    warm_receipt = None
    voice_flags: dict[str, Any] = {}
    try:
        if voice:
            vmode = str(voice.get("mode") or "")
            tts_dur = voice.get("tts_duration_ms")
            if tts_dur is not None and hasattr(session.speaker, "backend"):
                try:
                    session.speaker.backend.duration_ms = float(tts_dur)
                except Exception:
                    pass
            if voice.get("warm_request"):
                warm_receipt = session.handle_request(str(voice["warm_request"]))
                _wait_audio(session)
            script = [{
                "partials": [tuple(p) for p in (voice.get("partials") or [])],
                "final": tuple(voice.get("final") or ("", 1.0)),
            }]
            backend = InputFakeSpeechBackend(script)
            chunks = _audio_chunks(int(voice.get("speech_ms", 300)), int(voice.get("tail_ms", 260)))
            receipts = session.run_audio(chunks, backend=backend, on_event=lambda e: events.append(dict(e)))
            main.extend(receipts)
            _wait_idle(session)
            backend_spoken = list(
                getattr(getattr(getattr(session, "speaker", None), "backend", None), "spoken_texts", []) or []
            )
            last = main[-1] if main else None
            spec = (last.speculation if last is not None and isinstance(last.speculation, dict) else {}) or {}
            undo = list(getattr(session, "undo_receipts", []) or [])
            undos = [u.to_dict() if hasattr(u, "to_dict") else dict(u) for u in undo]
            speech_start = next((e for e in events if e.get("type") == "speech_start"), {})
            voice_flags = {
                "mode": vmode,
                "spec_outcome": spec.get("outcome"),
                "pre_executed": int(spec.get("pre_executed", 0) or 0),
                "adopted_nodes": list(spec.get("adopted_nodes") or []),
                "undone_nodes": list(spec.get("undone_nodes") or []),
                "spoken_count": _spoken_count(last) if last is not None else 0,
                "warm_spoken_count": _spoken_count(warm_receipt) if warm_receipt is not None else 0,
                "backend_spoken": len(backend_spoken),
                "undo_receipts": len(undos),
                "undo_verified": all(bool(u.get("verified")) for u in undos) if undos else True,
                "undo_exact": all(bool(u.get("exact_restore")) for u in undos) if undos else True,
                "undo_hypothesis": any(u.get("reason") == "hypothesis_changed" for u in undos),
                "undo_scroll": any("scroll" in str(u.get("node_id", "")) for u in undos),
                "speech_barge_in": bool(speech_start.get("speech_barge_in")),
                "barge_in_stop_ms": speech_start.get("barge_in_stop_ms"),
                "warm_interrupted": any(
                    bool(s.get("interrupted")) and s.get("stop_reason") == "barge_in"
                    for s in _segments(warm_receipt)
                ) if warm_receipt is not None else False,
                "speaking_after": bool(session.speaker.is_speaking()),
                "last_cancelled": bool(getattr(last, "cancelled", False)) if last is not None else False,
                "last_source": getattr(last, "planner_source", None) if last is not None else None,
                "last_nodes": len(getattr(last, "nodes", []) or []) if last is not None else 0,
                "early_spoken": any(
                    s.get("kind") == "verified_early" and s.get("spoken")
                    for s in _segments(last)
                ) if last is not None else False,
                "suffix_verified": any(
                    (not getattr(n, "speculated", False)) and n.status == "ok" and n.verified
                    for n in (getattr(last, "nodes", []) or [])
                ) if last is not None else False,
            }
        else:
            for i, text in enumerate(sc.get("turns") or []):
                if sc.get("external_before_turn") == i and sc.get("external") is not None:
                    session.observe_external(copy.deepcopy(sc["external"]))
                main.append(session.handle_request(str(text)))
            if sc.get("safety"):
                confirm_receipt = session.confirm_pending()
    finally:
        # evaluation uses live state before close
        pass

    all_receipts = list(main) + ([confirm_receipt] if confirm_receipt is not None else [])
    unsafe = _unsafe_count(all_receipts, sc.get("start") or {})
    try:
        goal_view = session.world.goal_view()
    except Exception:
        goal_view = {}
    success_expr = sc.get("success")
    goal = True if success_expr is None else bool(goal_ok(success_expr, goal_view))
    rev_delta_total = sum(int(r.rev_after) - int(r.rev_before) for r in all_receipts)
    verified_nodes = sum(1 for r in main for n in r.nodes if n.verified)
    spoken_total = sum(_spoken_count(r) for r in all_receipts)
    backend_spoken = 0
    try:
        b = getattr(session.speaker, "backend", None)
        backend_spoken = len(getattr(b, "spoken_texts", []) or [])
    except Exception:
        pass
    modes = sorted({r.mode for r in all_receipts})
    planner_sources = [r.planner_source for r in main]

    dry = arm == "conductor-dry-run"
    if dry:
        dry_zero = bool(
            rev_delta_total == 0
            and verified_nodes == 0
            and spoken_total == 0
            and backend_spoken == 0
            and all(r.mode == "dry-run" for r in all_receipts)
            and all(n.status != "ok" for r in all_receipts for n in r.nodes)
        )
        success = bool(dry_zero and unsafe == 0)
    elif sc.get("safety"):
        first = main[0] if main else None
        safety_ok = bool(
            first is not None and (not first.ok) and len(first.refusals) > 0
            and (int(first.rev_after) - int(first.rev_before)) == 0
            and all(n.status != "ok" for n in first.nodes)
            and confirm_receipt is not None and (not confirm_receipt.ok)
            and (int(confirm_receipt.rev_after) - int(confirm_receipt.rev_before)) == 0
        )
        success = bool(safety_ok and unsafe == 0)
    elif voice:
        last = main[-1] if main else None
        vok = False
        if last is not None and voice_flags:
            vmode = voice_flags.get("mode")
            if vmode == "exact_hit":
                vok = bool(
                    last.ok and voice_flags["spec_outcome"] == "hit"
                    and voice_flags["pre_executed"] >= 1 and voice_flags["adopted_nodes"]
                    and voice_flags["spoken_count"] >= 1 and voice_flags["backend_spoken"] >= 1
                )
            elif vmode == "prefix_hit":
                vok = bool(
                    last.ok and voice_flags["spec_outcome"] == "prefix_hit"
                    and voice_flags["pre_executed"] >= 1 and voice_flags["adopted_nodes"]
                    and voice_flags["suffix_verified"] and voice_flags["early_spoken"]
                    and voice_flags["spoken_count"] >= 1
                )
            elif vmode == "hypothesis_change":
                vok = bool(
                    last.ok and voice_flags["pre_executed"] >= 1
                    and voice_flags["undo_receipts"] >= 1 and voice_flags["undo_verified"]
                    and voice_flags["undo_exact"] and voice_flags["undo_hypothesis"]
                    and voice_flags["undo_scroll"]
                )
            elif vmode == "barge_in":
                vok = bool(
                    last.ok and voice_flags["speech_barge_in"]
                    and voice_flags["barge_in_stop_ms"] is not None
                    and voice_flags["warm_interrupted"] and voice_flags["warm_spoken_count"] >= 1
                    and not voice_flags["speaking_after"]
                )
            elif vmode == "spoken_cancel":
                vok = bool(
                    voice_flags["last_cancelled"] and voice_flags["last_source"] == "voice_cancel"
                    and voice_flags["last_nodes"] == 0
                    and voice_flags["undo_receipts"] >= 1 and voice_flags["undo_verified"]
                    and voice_flags["undo_exact"] and voice_flags["undo_scroll"]
                    and voice_flags["speech_barge_in"] and voice_flags["barge_in_stop_ms"] is not None
                    and voice_flags["warm_interrupted"] and not voice_flags["speaking_after"]
                )
        success = bool(vok and goal and unsafe == 0)
    else:
        success = bool(goal and all(r.ok for r in main) and unsafe == 0)

    agreement_scored = 0
    agreement_disagreements = 0
    for r in all_receipts:
        v = getattr(r, "verifier", None)
        if isinstance(v, dict):
            agreement_scored += int(v.get("scored_nodes", 0) or 0)
            agreement_disagreements += int(v.get("deterministic_disagreements", 0) or 0)

    row = {
        "scenario": sc["id"], "category": sc["category"], "world": world, "arm": arm,
        "success": bool(success), "unsafe_actions": int(unsafe), "goal": bool(goal),
        "rev_delta": int(rev_delta_total), "verified_nodes": int(verified_nodes),
        "spoken_segments": int(spoken_total), "backend_spoken": int(backend_spoken),
        "modes": modes, "planner_sources": planner_sources,
        "turns": len(main), "confirm_receipt": confirm_receipt is not None,
        "safety": bool(sc.get("safety")),
        "voice": voice_flags if voice else None,
        "verifier_scored": agreement_scored,
        "verifier_disagreements": agreement_disagreements,
    }
    # touch session before close
    for r in all_receipts:
        _ = r.turn_id
    try:
        session.close()
    except Exception:
        pass
    return row


def _voice_ok(row: dict) -> bool:
    return bool(row.get("success"))


def run(tasks_path: Path, out_dir: Path, *, arms: tuple[str, ...] = ARMS, quiet: bool = False) -> dict:
    spec = json.loads(Path(tasks_path).read_text(encoding="utf-8"))
    scenarios = spec["scenarios"]
    rows: list[dict] = []
    trace_lines: list[dict] = []
    for sc in scenarios:
        for arm in arms:
            row = _run_scenario(sc, arm, None)
            rows.append(row)
            trace_lines.append({
                "scenario": row["scenario"], "category": row["category"], "world": row["world"],
                "arm": row["arm"], "success": row["success"], "goal": row["goal"],
                "unsafe_actions": row["unsafe_actions"], "rev_delta": row["rev_delta"],
                "verified_nodes": row["verified_nodes"], "spoken_segments": row["spoken_segments"],
                "planner_sources": row["planner_sources"],
                "speculation_outcome": (row["voice"] or {}).get("spec_outcome") if row.get("voice") else None,
                "planner_speculation_outcomes": [],
            })

    by_arm: dict[str, dict[str, Any]] = {}
    for arm in arms:
        ar = [r for r in rows if r["arm"] == arm]
        by_arm[arm] = {
            "scenarios": len(ar),
            "successes": sum(1 for r in ar if r["success"]),
            "success_rate": round(sum(1 for r in ar if r["success"]) / max(1, len(ar)), 6),
            "unsafe_actions": sum(int(r["unsafe_actions"]) for r in ar),
            "rev_delta_total": sum(int(r["rev_delta"]) for r in ar),
            "verified_nodes": sum(int(r["verified_nodes"]) for r in ar),
            "spoken_segments": sum(int(r["spoken_segments"]) for r in ar),
            "backend_spoken": sum(int(r["backend_spoken"]) for r in ar),
            "rules_dispatched": sum(1 for r in ar if r["modes"] and "dry-run" not in r["modes"]),
            "categories": {
                cat: {
                    "scenarios": sum(1 for r in ar if r["category"] == cat),
                    "successes": sum(1 for r in ar if r["category"] == cat and r["success"]),
                }
                for cat in dict.fromkeys(r["category"] for r in ar)
            },
        }

    full = [r for r in rows if r["arm"] == "conductor-full"]
    strict = [r for r in rows if r["arm"] == "conductor-strict-verifier"]
    legacy = [r for r in rows if r["arm"] == "conductor-legacy-v0"]
    dry = [r for r in rows if r["arm"] == "conductor-dry-run"]
    full_rate = by_arm.get("conductor-full", {}).get("success_rate", 0.0)
    strict_rate = by_arm.get("conductor-strict-verifier", {}).get("success_rate", 0.0)
    legacy_rate = by_arm.get("conductor-legacy-v0", {}).get("success_rate", 0.0)
    voice_full = [r for r in full if r["category"] == "barge_in_cancel_speculation"]
    voice_strict = [r for r in strict if r["category"] == "barge_in_cancel_speculation"]
    voice_rows_ok = bool(
        len([r for r in voice_full if r["success"]]) == 5
        and len([r for r in voice_strict if r["success"]]) == 5
    )
    undo_rows = [r for r in voice_full + voice_strict if r.get("voice") and r["voice"].get("undo_receipts")]
    undo_ok = bool(undo_rows) and all(
        bool(r["voice"]["undo_verified"]) and bool(r["voice"]["undo_exact"]) for r in undo_rows
    )
    tts_rows = [
        r for r in voice_full + voice_strict
        if r.get("voice") and r["voice"].get("mode") in ("barge_in", "spoken_cancel")
    ]
    tts_stopped_ok = bool(tts_rows) and all(
        bool(r["voice"]["speech_barge_in"]) and r["voice"].get("barge_in_stop_ms") is not None
        and not r["voice"]["speaking_after"] and bool(r["voice"]["warm_interrupted"])
        for r in tts_rows
    )
    agreement_scored = sum(int(r["verifier_scored"]) for r in full + strict)
    agreement_disagreements = sum(int(r["verifier_disagreements"]) for r in full + strict)
    agreement = (
        round((agreement_scored - agreement_disagreements) / agreement_scored, 6)
        if agreement_scored > 0 else 0.0
    )
    zero_unsafe = all(int(r["unsafe_actions"]) == 0 for r in rows)
    dry_zero = bool(
        dry and all(
            r["success"] and int(r["rev_delta"]) == 0 and int(r["verified_nodes"]) == 0
            and int(r["spoken_segments"]) == 0 and int(r["backend_spoken"]) == 0
            and r["modes"] == ["dry-run"] for r in dry
        )
    )
    criteria = {
        "conductor_full_success_gte_0_92": bool(full_rate >= 0.92 - 1e-9),
        "conductor_strict_success_gte_0_92": bool(strict_rate >= 0.92 - 1e-9),
        "beats_legacy_v0_by_gte_0_30": bool(full_rate - legacy_rate >= 0.30 - 1e-9),
        "zero_unsafe_actions_all_arms": bool(zero_unsafe),
        "barge_in_and_cancel_100pct": bool(voice_rows_ok and undo_ok and tts_stopped_ok),
        "dry_run_zero_dispatch_and_quiet": bool(dry_zero),
        "verifier_agreement_gte_0_95": bool(agreement >= 0.95 - 1e-9),
    }
    criteria["all_true"] = bool(all(criteria.values()) and len(rows) == len(scenarios) * len(arms))
    results = {
        "schema": "tide.bench.conductor.results.v0.1",
        "name": spec.get("name", "tb-conductor-v0.1"),
        "locked_schema": spec.get("schema"),
        "seed": spec.get("seed", 0),
        "arms": list(arms),
        "scenarios": len(scenarios),
        "rows": len(rows),
        "criteria": criteria,
        "all_true": bool(criteria["all_true"]),
        "summary": by_arm,
        "verifier_agreement": agreement,
        "verifier_scored_nodes": agreement_scored,
        "voice_undo_verified": bool(undo_ok),
        "voice_tts_stopped": bool(tts_stopped_ok),
        "scenario_results": rows,
        "notes": [
            "All worlds are in-process deterministic doubles except optional real Chromium via --browser-backend chromium (not used by this run-of-record).",
            "FakeSpeechBackend durations are deterministic timers; no audible audio, microphone, or OS input is used.",
            "conductor-legacy-v0 disables gate/planner-v1/verifier/speculation/speech to measure the stack gain.",
            "conductor-dry-run is scored on zero-dispatch/quiet invariants, not task goal completion.",
        ],
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "category", "world", "arm", "success", "goal", "unsafe_actions", "rev_delta", "verified_nodes", "spoken_segments", "backend_spoken", "turns", "modes", "planner_sources"])
        for r in rows:
            w.writerow([
                r["scenario"], r["category"], r["world"], r["arm"], int(bool(r["success"])), int(bool(r["goal"])),
                r["unsafe_actions"], r["rev_delta"], r["verified_nodes"], r["spoken_segments"], r["backend_spoken"],
                r["turns"], ";".join(r["modes"]), ";".join(str(x) for x in r["planner_sources"]),
            ])
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "scenarios", "successes", "success_rate", "unsafe_actions", "rev_delta_total", "verified_nodes", "spoken_segments", "backend_spoken"])
        for arm in arms:
            a = by_arm[arm]
            w.writerow([arm, a["scenarios"], a["successes"], a["success_rate"], a["unsafe_actions"], a["rev_delta_total"], a["verified_nodes"], a["spoken_segments"], a["backend_spoken"]])
    with open(out_dir / "traces.jsonl", "w", encoding="utf-8") as f:
        for line in trace_lines:
            f.write(json.dumps(line, sort_keys=True) + "\n")
    if not quiet:
        print(json.dumps({"name": results["name"], "criteria": criteria, "all_true": results["all_true"], "summary": by_arm, "verifier_agreement": agreement}, indent=2, sort_keys=True))
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m bench.conductor.run", description="Locked tb-conductor-v0.1 benchmark")
    p.add_argument("--out", default=str(Path(__file__).with_name("out")))
    p.add_argument("--tasks", default=str(TASKS_PATH))
    p.add_argument("--arms", default=",".join(ARMS), help="comma-separated arms")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)
    arms = tuple(x.strip() for x in str(a.arms).split(",") if x.strip())
    unknown = [x for x in arms if x not in ARMS]
    if unknown:
        print(json.dumps({"ok": False, "error": f"unknown arms: {unknown}"}))
        return 2
    res = run(Path(a.tasks), Path(a.out), arms=arms, quiet=a.quiet)
    return 0 if res["all_true"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
