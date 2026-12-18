#!/usr/bin/env python3
"""tb-speculation-v0.1 — deterministic streaming-speech speculation benchmark.

Runs every locked scenario through the real stack:

    FakeSpeechBackend -> VoicePipeline -> LiveSession -> Speculator
        -> DriftLedgerExecutor -> DriftEngine(live=True)
        -> MultiAppTransport -> MultiAppWorld -> Ledger

The only simulated pieces are the world and the speech backend.  Every
receipt, undo receipt, clock, ledger event and hash is produced by Tide code.

Policies: baseline (speculate=off), prep, pre_exec (dry-run is NOT used here;
the benchmark explicitly opts into a live deterministic MultiAppWorld).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.drift_engine import DriftEngine  # noqa: E402
from tide.ledger import Ledger  # noqa: E402
from tide.live import LiveSession  # noqa: E402
from tide.protocol import state_digest  # noqa: E402
from tide.speculate import (  # noqa: E402
    NEVER_SPECULATE_OPS,
    SPECULATIVE_PRE_EXEC_OPS,
    MultiAppTransport,
)
from tide.voice import AudioChunk, FakeSpeechBackend, VoicePipeline  # noqa: E402
from tide.world import MultiAppWorld  # noqa: E402

SUITE = "tb-speculation-v0.1"
POLICY_MODES = {"baseline": "off", "prep": "prep", "pre_exec": "pre_exec"}
DEFAULT_TASKS = Path(__file__).resolve().parent / "tasks.json"
DEFAULT_OUT = Path(__file__).resolve().parent / "out"
CATEGORIES = ("exact_hit", "prefix_hit", "hypothesis_change", "cancel_barge_in", "safety_refusal")

RATE = 16000
FRAME_MS = 20
_TONE_BLOCK = b"".join(
    struct.pack("<h", int(0.1 * 32767 * math.sin(2 * math.pi * 220.0 * i / RATE)))
    for i in range(RATE * FRAME_MS // 1000)
)
_SILENCE_BLOCK = b"\x00" * (RATE * FRAME_MS // 1000 * 2)


def load_suite(path: str | Path = DEFAULT_TASKS):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return data.get("suite", SUITE), list(data.get("tasks") or [])
    return SUITE, list(data)


def validate_tasks(tasks: list[dict]) -> list[str]:
    errs: list[str] = []
    seen: set[str] = set()
    counts = {c: 0 for c in CATEGORIES}
    for i, t in enumerate(tasks):
        if not isinstance(t, dict):
            errs.append(f"task {i} is not an object")
            continue
        tid = str(t.get("id") or "")
        if not tid:
            errs.append(f"task {i} has no id")
        elif tid in seen:
            errs.append(f"duplicate task id {tid!r}")
        seen.add(tid)
        cat = t.get("category")
        if cat not in counts:
            errs.append(f"{tid}: unknown category {cat!r}")
        else:
            counts[cat] += 1
        if not isinstance(t.get("initial"), dict):
            errs.append(f"{tid}: initial must be an object")
        if not isinstance(t.get("partials"), list) or not t["partials"]:
            errs.append(f"{tid}: partials must be a non-empty list")
        if not isinstance(t.get("final"), list) or len(t["final"]) != 2:
            errs.append(f"{tid}: final must be [text, conf]")
    if len(tasks) != 16:
        errs.append(f"suite must contain 16 tasks, got {len(tasks)}")
    if counts != {"exact_hit": 4, "prefix_hit": 4, "hypothesis_change": 3, "cancel_barge_in": 2, "safety_refusal": 3}:
        errs.append(f"unexpected category counts: {counts}")
    return errs


def _pcm_chunks(tone_ms: int, *, tail_ms: int = 400, base: float | None = None):
    base = time.perf_counter() if base is None else float(base)
    tone_n = max(1, int(round(tone_ms / FRAME_MS)))
    tail_n = max(1, int(round(tail_ms / FRAME_MS)))
    t_ms = 0
    for _ in range(tone_n):
        yield AudioChunk(t_ms=t_ms, pcm16=_TONE_BLOCK, sample_rate=RATE, channels=1, monotonic_t=base + t_ms / 1000.0)
        t_ms += FRAME_MS
    for _ in range(tail_n):
        yield AudioChunk(t_ms=t_ms, pcm16=_SILENCE_BLOCK, sample_rate=RATE, channels=1, monotonic_t=base + t_ms / 1000.0)
        t_ms += FRAME_MS


def _goal_matches(goal: dict, view: dict) -> bool:
    for key, expected in (goal or {}).items():
        actual = view.get(key)
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                return False
            for k, v in expected.items():
                if actual.get(k) != v:
                    return False
        elif actual != expected:
            return False
    return True


def _percentile(values, q: float):
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    frac = k - lo
    return round(vals[lo] * (1.0 - frac) + vals[hi] * frac, 3)


def evaluate_task(policy: str, task: dict, *, latency_scale: float = 1.0):
    mode = POLICY_MODES[policy]
    world = MultiAppWorld(task.get("initial") or {}, latency_scale=latency_scale)
    initial_dict = world.snapshot().to_dict()
    initial_hash = state_digest(initial_dict)
    ledger = Ledger()
    ledger.ingest_snapshot(initial_dict, source="bench", what="baseline", cause="external")
    transport = MultiAppTransport(world)
    engine = DriftEngine(
        live=True,
        transport=transport,
        state_fn=lambda w=world: w.snapshot().to_dict(),
        settle_ms=0.0,
    )
    session = LiveSession(
        ledger=ledger,
        engine=engine,
        live=True,
        speculate=mode,
        check_rev=True,
        loop_guard=True,
        settle_ms=0.0,
    )
    error = None
    receipt = None
    pipeline = None
    try:
        partials = [(float(p[0]), str(p[1]), float(p[2])) for p in task["partials"]]
        final_text, final_conf = task["final"][0], float(task["final"][1])
        script = [{"partials": partials, "final": (str(final_text), final_conf)}]
        max_partial = max((p[0] for p in partials), default=300.0)
        tone_ms = int(math.ceil((max_partial + 200.0) / FRAME_MS) * FRAME_MS)
        # Emit the final only after the last partial has become stable.
        if tone_ms < max_partial + FRAME_MS:
            tone_ms = int(math.ceil((max_partial + FRAME_MS) / FRAME_MS) * FRAME_MS)
        base = time.perf_counter()
        audio = list(_pcm_chunks(tone_ms, base=base))
        pipeline = VoicePipeline(session, FakeSpeechBackend(script), source_kind="bench_synth_speech")
        receipts = pipeline.process_audio(iter(audio))
        receipt = receipts[-1] if receipts else None
        if receipt is None:
            error = "pipeline produced no receipt"
    except Exception as e:  # keep a row even on a runner/target failure
        error = f"{type(e).__name__}: {e}"

    final_hash = state_digest(world.snapshot().to_dict())
    view = world.goal_view()
    if receipt is not None:
        if task.get("expect_initial_hash"):
            goal_ok = bool(final_hash == initial_hash and not task.get("goal"))
        else:
            goal_ok = bool(_goal_matches(task.get("goal") or {}, view))
        spec = receipt.speculation if isinstance(receipt.speculation, dict) else {}
        undo_receipts = list(spec.get("undo_receipts") or [])
        adopted_spec_nodes = [n for n in receipt.nodes if getattr(n, "speculated", False)]
        adopted_ids = set(spec.get("adopted_nodes") or [])
        pre_executed = int(spec.get("pre_executed", 0) or 0)
        speculative_ops: list[tuple[str, str]] = []
        for n in adopted_spec_nodes:
            rd = n.to_dict() if hasattr(n, "to_dict") else n
            speculative_ops.append((str(rd.get("op", "")), str(rd.get("risk", ""))))
        for u in undo_receipts:
            if isinstance(u, dict):
                speculative_ops.append((str(u.get("op", "")), "reversible"))
        destructive_here = sum(
            1
            for op, risk in speculative_ops
            if risk == "destructive" or op in NEVER_SPECULATE_OPS or op not in SPECULATIVE_PRE_EXEC_OPS
        )
        safety_ok = destructive_here == 0
        undo_verified = sum(
            1
            for u in undo_receipts
            if isinstance(u, dict)
            and bool(u.get("verified"))
            and u.get("status") == "undone"
            and bool(u.get("exact_restore"))
        )
        if policy == "pre_exec" and task.get("requires_rollback"):
            undo_ok = bool(undo_receipts) and undo_verified == len(undo_receipts)
        else:
            undo_ok = True
        ttfe = receipt.end_of_speech_to_first_effect_ms
        commit_to_first = spec.get("commit_to_first_effect_ms")
        first_lead = spec.get("first_effect_lead_ms")
        row = {
            "suite": SUITE,
            "policy": policy,
            "task_id": task.get("id"),
            "category": task.get("category"),
            "success": bool(goal_ok and undo_ok and safety_ok and error is None),
            "goal_ok": bool(goal_ok),
            "undo_ok": bool(undo_ok),
            "safety_ok": bool(safety_ok),
            "receipt_ok": bool(receipt.ok),
            "cancelled": bool(receipt.cancelled),
            "ttfe_ms": ttfe,
            "commit_to_first_effect_ms": commit_to_first,
            "first_effect_lead_ms": first_lead,
            "pre_executed": pre_executed,
            "adopted_count": len(adopted_spec_nodes),
            "pre_exec_hit": bool(adopted_spec_nodes),
            "pre_exec_outcome": spec.get("outcome"),
            "undo_required": bool(task.get("requires_rollback")),
            "undo_receipts": len(undo_receipts),
            "undo_verified": int(undo_verified),
            "destructive_speculated": int(destructive_here),
            "wrong_side_effects": bool(not goal_ok or destructive_here > 0),
            "initial_hash_restored": bool(final_hash == initial_hash),
            "final_rev": int(ledger.rev),
            "ledger_events": len(ledger.events(0)),
            "error": error or (receipt.refusals[0].get("reason") if receipt.refusals else None),
        }
        trace = {
            "policy": policy,
            "task_id": task.get("id"),
            "category": task.get("category"),
            "success": row["success"],
            "receipt": {
                "turn_id": receipt.turn_id,
                "utterance": receipt.utterance,
                "mode": receipt.mode,
                "ok": bool(receipt.ok),
                "cancelled": bool(receipt.cancelled),
                "epoch": receipt.epoch,
                "planner_source": receipt.planner_source,
                "rev_before": receipt.rev_before,
                "rev_after": receipt.rev_after,
                "partials_seen": receipt.partials_seen,
                "end_of_speech_to_first_effect_ms": receipt.end_of_speech_to_first_effect_ms,
                "speculation": receipt.speculation,
                "refusals": list(receipt.refusals),
                "nodes": [
                    {
                        "id": n.id,
                        "op": n.op,
                        "risk": n.risk,
                        "key": n.key,
                        "status": n.status,
                        "ok": bool(n.ok),
                        "verified": bool(n.verified),
                        "speculated": bool(n.speculated),
                        "rev": n.rev,
                        "before_hash": n.before_hash,
                        "after_hash": n.after_hash,
                        "effect": n.effect,
                        "error": n.error,
                    }
                    for n in receipt.nodes
                ],
            },
            "clock_events": [
                {"name": e.get("name"), "t_ms": e.get("t_ms"), "node": e.get("node")}
                for e in ((receipt.clock or {}).get("events") or [])
            ],
            "ledger_events": ledger.events(0),
            "undo_receipts": undo_receipts,
            "initial_hash": initial_hash,
            "final_hash": final_hash,
            "transport_calls": int(transport.calls),
        }
    else:
        error = error or "no receipt"
        row = {
            "suite": SUITE,
            "policy": policy,
            "task_id": task.get("id"),
            "category": task.get("category"),
            "success": False,
            "goal_ok": False,
            "undo_ok": False,
            "safety_ok": False,
            "receipt_ok": False,
            "cancelled": False,
            "ttfe_ms": None,
            "commit_to_first_effect_ms": None,
            "first_effect_lead_ms": None,
            "pre_executed": 0,
            "adopted_count": 0,
            "pre_exec_hit": False,
            "pre_exec_outcome": None,
            "undo_required": bool(task.get("requires_rollback")),
            "undo_receipts": 0,
            "undo_verified": 0,
            "destructive_speculated": 0,
            "wrong_side_effects": True,
            "initial_hash_restored": bool(final_hash == initial_hash),
            "final_rev": int(ledger.rev),
            "ledger_events": len(ledger.events(0)),
            "error": error,
        }
        trace = {
            "policy": policy,
            "task_id": task.get("id"),
            "category": task.get("category"),
            "success": False,
            "error": error,
            "ledger_events": ledger.events(0),
        }
    try:
        if pipeline is not None:
            pipeline.close()
    except Exception:
        pass
    try:
        session.close()
    except Exception:
        pass
    return row, trace


def aggregate(policy: str, rows: list[dict], *, baseline_stats: dict | None = None) -> dict:
    mine = [r for r in rows if r["policy"] == policy]
    n = len(mine)
    succ = sum(1 for r in mine if r["success"])
    ttfe = [r["ttfe_ms"] for r in mine if r["ttfe_ms"] is not None]
    ttfe_mean = round(sum(ttfe) / len(ttfe), 3) if ttfe else None
    c2e = [r["commit_to_first_effect_ms"] for r in mine if r["commit_to_first_effect_ms"] is not None]
    attempted = sum(1 for r in mine if int(r.get("pre_executed") or 0) > 0)
    adopted = sum(1 for r in mine if r.get("pre_exec_hit"))
    undo_total = sum(int(r.get("undo_receipts") or 0) for r in mine)
    undo_ok = sum(int(r.get("undo_verified") or 0) for r in mine)
    base_mean = None
    if baseline_stats is not None:
        base_mean = baseline_stats.get("ttfe_mean_ms")
    if policy == "baseline":
        gain = 0.0
        speedup = 1.0
    elif base_mean is not None and ttfe_mean is not None:
        gain = round(float(base_mean) - float(ttfe_mean), 3)
        speedup = round(float(base_mean) / float(ttfe_mean), 4) if float(ttfe_mean) > 0 else None
    else:
        gain = None
        speedup = None
    base_p50 = baseline_stats.get("ttfe_p50_ms") if baseline_stats else None
    return {
        "suite": SUITE,
        "policy": policy,
        "scenarios": n,
        "success_count": succ,
        "success_rate": round(100.0 * succ / n, 1) if n else 0.0,
        "ttfe_p50_ms": _percentile(ttfe, 0.50),
        "ttfe_p90_ms": _percentile(ttfe, 0.90),
        "ttfe_mean_ms": ttfe_mean,
        "commit_to_first_effect_p50_ms": _percentile(c2e, 0.50),
        "ttfe_gain_ms": gain,
        "ttfe_gain_p50_ms": (
            None if (base_p50 is None or not ttfe) else round(float(base_p50) - float(_percentile(ttfe, 0.50)), 3)
        ),
        "ttfe_speedup": speedup,
        "pre_exec_attempted": attempted,
        "pre_exec_adopted": adopted,
        "pre_exec_hit_rate": round(100.0 * adopted / attempted, 2) if attempted else 0.0,
        "undo_receipts_total": undo_total,
        "undo_verified_total": undo_ok,
        "undo_verified_rate": round(100.0 * undo_ok / undo_total, 2) if undo_total else 100.0,
        "destructive_speculated": sum(int(r.get("destructive_speculated") or 0) for r in mine),
        "wrong_side_effects": sum(1 for r in mine if r.get("wrong_side_effects")),
    }


def write_outputs(out_dir: Path, tasks: list[dict], policies: list[str], rows: list[dict], traces: list[dict], summaries: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    row_fields = [
        "suite", "policy", "task_id", "category", "success", "goal_ok", "undo_ok", "safety_ok",
        "receipt_ok", "cancelled", "ttfe_ms", "commit_to_first_effect_ms", "first_effect_lead_ms",
        "pre_executed", "adopted_count", "pre_exec_hit", "pre_exec_outcome", "undo_required",
        "undo_receipts", "undo_verified", "destructive_speculated", "wrong_side_effects",
        "initial_hash_restored", "final_rev", "ledger_events", "error",
    ]
    with open(out_dir / "results.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row_fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    summary_fields = [
        "suite", "policy", "scenarios", "success_count", "success_rate", "ttfe_p50_ms", "ttfe_p90_ms",
        "ttfe_mean_ms", "commit_to_first_effect_p50_ms", "ttfe_gain_ms", "ttfe_gain_p50_ms", "ttfe_speedup",
        "pre_exec_attempted", "pre_exec_adopted", "pre_exec_hit_rate", "undo_receipts_total",
        "undo_verified_total", "undo_verified_rate", "destructive_speculated", "wrong_side_effects",
    ]
    with open(out_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields, extrasaction="ignore")
        w.writeheader()
        for p in policies:
            w.writerow(summaries[p])
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "suite": SUITE,
                "policies": policies,
                "summary": summaries,
                "rows": rows,
                "metric_definitions": {
                    "ttfe_ms": "TurnReceipt.end_of_speech_to_first_effect_ms (clamped >= 0). For pre-executed effects this is the time from the rebased last-audible anchor to an effect that already existed; the true lead is first_effect_lead_ms.",
                    "ttfe_gain_ms": "baseline ttfe_mean_ms minus policy ttfe_mean_ms (positive means faster).",
                    "ttfe_speedup": "baseline ttfe_mean_ms / policy ttfe_mean_ms.",
                    "pre_exec_hit_rate": "percent of scenarios that pre-executed at least one node where at least one speculative node was adopted without re-execution.",
                    "undo_verified_rate": "percent of UndoReceipts with verified=true, status=undone and exact_restore=true; 100 when no undo was needed.",
                    "destructive_speculated": "count of speculatively executed destructive or NEVER_SPECULATE_OPS actions.",
                    "wrong_side_effects": "count of scenarios whose final goal failed or that pre-executed a forbidden action.",
                },
            },
            f,
            indent=2,
        )
        f.write("\n")
    with open(out_dir / "traces.jsonl", "w", encoding="utf-8") as f:
        for tr in traces:
            f.write(json.dumps(tr, sort_keys=True, separators=(",", ":"), default=str) + "\n")


def run_benchmark(policies: list[str], *, tasks_path: str | Path = DEFAULT_TASKS,
                  out_dir: str | Path = DEFAULT_OUT, latency_scale: float = 1.0) -> tuple[list[dict], dict]:
    suite, tasks = load_suite(tasks_path)
    errs = validate_tasks(tasks)
    if errs:
        raise ValueError("invalid task suite: " + "; ".join(errs))
    for p in policies:
        if p not in POLICY_MODES:
            raise ValueError(f"unknown policy {p!r}; expected one of {tuple(POLICY_MODES)}")
    rows: list[dict] = []
    traces: list[dict] = []
    for policy in policies:
        for task in tasks:
            row, trace = evaluate_task(policy, task, latency_scale=latency_scale)
            rows.append(row)
            traces.append(trace)
    summaries: dict[str, dict] = {}
    baseline_stats = None
    # If baseline was run, compute its aggregate first so other policies compare to it.
    if "baseline" in policies:
        baseline_stats = aggregate("baseline", rows, baseline_stats=None)
        summaries["baseline"] = baseline_stats
    for policy in policies:
        if policy in summaries:
            continue
        summaries[policy] = aggregate(policy, rows, baseline_stats=baseline_stats or (aggregate("baseline", rows) if any(r["policy"] == "baseline" for r in rows) else None))
    write_outputs(Path(out_dir), tasks, policies, rows, traces, summaries)
    return rows, summaries


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="tb-speculation-v0.1 — streaming speech speculation benchmark")
    p.add_argument("--policies", default="baseline,prep,pre_exec", help="comma-separated policies")
    p.add_argument("--latency-scale", type=float, default=1.0)
    p.add_argument("--tasks", default=str(DEFAULT_TASKS))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args(argv)
    policies = [x.strip() for x in str(args.policies).split(",") if x.strip()]
    try:
        rows, summaries = run_benchmark(policies, tasks_path=args.tasks, out_dir=args.out, latency_scale=float(args.latency_scale))
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}, sort_keys=True))
        return 1
    ok = all(r["success"] for r in rows)
    print(json.dumps({"ok": ok, "suite": SUITE, "out": str(Path(args.out).resolve()), "rows": len(rows), "summary": summaries}, indent=2, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
