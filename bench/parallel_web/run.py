#!/usr/bin/env python3
"""tb-parallel-web-v0.1 — locked 20-task real-Chromium multi-context suite.

Policies (all on the same locked task list and declarative success predicates)
-----------------------------------------------------------------------------
* ``scripted-dag``    — task ``demo_dag`` run with ``max_parallel`` (reference
                        harness, NOT a model result)
* ``scripted-serial`` — the same reference DAG run with ``max_parallel=1``
                        (measured serial baseline)
* ``zero``            — empty plan (0/20 by construction)

Every task gets a fresh set of isolated Chromium BrowserContexts via
``transport.reset()`` and ``BrowserWorld(transport, task["surfaces"])`` while
one warm Chromium process is kept for the whole suite.  A ``DomObserver`` feeds
real MutationObserver/navigation/input/focus/scroll events into the evented
``Ledger``; ``run_plan_on_ledger`` executes the DAG with ``tide.executor``
(risk guard, loop guard, stale-revision guard, expected-diff verifier, six
clocks).  Wall times are ``time.perf_counter()`` around the DAG only — no
artificial sleeps are injected to inflate the speedup.

Usage:
    PYTHONPATH=src python3 bench/parallel_web/run.py \
        --suite bench/parallel_web/tasks.json \
        --out-dir bench/parallel_web/out \
        --policies scripted-dag,scripted-serial,zero \
        --backend chromium
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.browser import BrowserWorld, DomObserver, FakeBrowserTransport, NodePlaywrightTransport  # noqa: E402
from tide.executor import run_plan_on_ledger  # noqa: E402
from tide.ledger import Ledger  # noqa: E402
from tide.protocol import validate_plan_dict  # noqa: E402
from tide.schedule import plan_from_dict  # noqa: E402
from tide.tasks import goal_ok  # noqa: E402
from tide.timeline import Clock  # noqa: E402

SUITE = "tb-parallel-web-v0.1"
POLICIES = ("scripted-dag", "scripted-serial", "zero")
DEFAULT_SUITE = ROOT / "bench" / "parallel_web" / "tasks.json"
DEFAULT_OUT = ROOT / "bench" / "parallel_web" / "out"
FAKE_OP_DELAY_MS = 2.0

CSV_COLUMNS = [
    "suite", "policy", "backend", "task_id", "category", "success", "report_ok",
    "cancelled", "wall_ms", "serial_ms", "speedup", "ttfe_ms", "infer_ms",
    "plan_nodes", "plan_valid", "steps", "verified_steps", "required_steps",
    "wrong_actions", "final_rev", "ledger_events", "dom_events",
]


def load_suite(path: str | Path = DEFAULT_SUITE):
    """Return (suite_name, tasks). Accepts the frozen dict form or a bare list."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        tasks = data["tasks"]
        name = data.get("suite", SUITE)
    else:
        tasks = data
        name = SUITE
    return name, tasks


def make_transport(backend: str):
    backend = str(backend or "chromium").lower()
    if backend == "chromium":
        return NodePlaywrightTransport()
    if backend == "fake":
        return FakeBrowserTransport(op_delay_ms=FAKE_OP_DELAY_MS)
    raise ValueError(f"unknown backend {backend!r}; choose chromium or fake")


def _percentile(values, q: float):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    frac = k - lo
    return round(vals[lo] * (1 - frac) + vals[hi] * frac, 3)


def _ttfe_ms(clock: Clock):
    ts = [e["t_ms"] for e in clock.events
          if e.get("name") in ("response.end", "feedback.end")]
    return round(min(ts), 3) if ts else None


def plan_for_policy(policy: str, task: dict):
    """Return (nodes, plan_dict|None, inference_ms)."""
    t0 = time.perf_counter()
    if policy in ("scripted-dag", "scripted-serial"):
        d = task["demo_dag"]
        nodes = plan_from_dict(d)
        return list(nodes), d, (time.perf_counter() - t0) * 1000.0
    if policy == "zero":
        return [], None, (time.perf_counter() - t0) * 1000.0
    raise ValueError(f"unknown policy {policy!r}")


def evaluate_task(transport, policy: str, task: dict, *, backend: str = "chromium",
                  max_parallel: int = 8) -> tuple[dict, dict]:
    """Run one (policy, task) against fresh contexts on the warm browser/transport."""
    transport.reset()
    world = BrowserWorld(transport, task.get("surfaces") or {})
    ledger = Ledger(world)
    observer = DomObserver(world, ledger)
    clock = Clock(label=f"{policy}:{task['id']}")

    t_start = time.perf_counter()
    error = None
    plan_dict = None
    nodes = []
    infer_ms = 0.0
    try:
        nodes, plan_dict, infer_ms = plan_for_policy(policy, task)
    except Exception as e:  # planning failure is a task failure, not a crash
        infer_ms = (time.perf_counter() - t_start) * 1000.0
        error = f"{type(e).__name__}: {e}"

    report = None
    if error is None:
        try:
            report = run_plan_on_ledger(
                nodes, ledger,
                max_parallel=(1 if policy == "scripted-serial" else int(max_parallel)),
                clock=clock,
            )
        except Exception as e:  # execution failure
            error = f"{type(e).__name__}: {e}"
    wall_ms = (time.perf_counter() - t_start) * 1000.0

    success = False
    if report is not None and error is None:
        success = bool(goal_ok(task["success"], world.goal_view()))

    results = list(report.results.values()) if report is not None else []
    by_id = {n.id: n for n in nodes}
    total_steps = len(results)
    verified_steps = sum(1 for r in results if r.status == "ok")
    required_results = [r for r in results
                        if not getattr(by_id.get(r.id), "optional", False)]
    required_steps = len(required_results)
    wrong_actions = sum(1 for r in required_results if r.status == "error")
    plan_valid = None
    if plan_dict is not None:
        plan_valid = not validate_plan_dict(plan_dict)

    row = {
        "suite": SUITE,
        "policy": policy,
        "backend": backend,
        "task_id": task["id"],
        "category": task.get("category", ""),
        "success": bool(success),
        "report_ok": bool(report.ok) if report is not None else False,
        "cancelled": bool(report.cancelled) if report is not None else False,
        "wall_ms": round(wall_ms, 3),
        "serial_ms": round(report.serial_ms, 3) if report is not None else 0.0,
        "speedup": round(report.speedup, 3) if report is not None else 0.0,
        "ttfe_ms": _ttfe_ms(clock),
        "infer_ms": round(infer_ms, 3),
        "plan_nodes": len(nodes),
        "plan_valid": plan_valid,
        "steps": total_steps,
        "verified_steps": verified_steps,
        "required_steps": required_steps,
        "wrong_actions": wrong_actions,
        "final_rev": int(ledger.rev),
        "ledger_events": len(ledger.events()),
        "dom_events": int(observer.events_seen),
        "error": error,
    }

    events = ledger.events()
    trace = {
        "suite": SUITE,
        "policy": policy,
        "backend": backend,
        "task_id": task["id"],
        "category": task.get("category", ""),
        "success": bool(success),
        "wall_ms": row["wall_ms"],
        "clock": clock.to_record(),
        "ledger": {
            "rev": int(ledger.rev),
            "event_count": len(events),
            "sources": dict(Counter(e["source"] for e in events)),
            "causes": dict(Counter(e["cause"] for e in events)),
            "keys": {k: int(v) for k, v in sorted(
                ((key, ledger.key_rev(key)) for key in (task.get("surfaces") or {})),
                key=lambda kv: kv[0])},
            "events": events,
        },
        "dom": observer.stats(),
    }
    try:
        observer.detach()
    except Exception:
        pass
    return row, trace


def summarize(policy: str, rows: list[dict], *, backend: str = "chromium") -> dict:
    n = len(rows)
    success_count = sum(1 for r in rows if r["success"])
    wall = [r["wall_ms"] for r in rows]
    ttfe = [r["ttfe_ms"] for r in rows if r["ttfe_ms"] is not None]
    infer = [r["infer_ms"] for r in rows]
    total_steps = sum(r["steps"] for r in rows)
    verified_steps = sum(r["verified_steps"] for r in rows)
    required_steps = sum(r["required_steps"] for r in rows)
    wrong_actions = sum(r["wrong_actions"] for r in rows)
    wall_total = sum(wall)
    speedups = [r["speedup"] for r in rows]
    pv = [r["plan_valid"] for r in rows if r["plan_valid"] is not None]
    return {
        "suite": SUITE,
        "policy": policy,
        "backend": backend,
        "n_tasks": n,
        "success_count": success_count,
        "success_pct": round(100.0 * success_count / n, 2) if n else 0.0,
        "ttfe_p50_ms": _percentile(ttfe, 0.5),
        "ttfe_p90_ms": _percentile(ttfe, 0.9),
        "wall_p50_ms": _percentile(wall, 0.5),
        "wall_p90_ms": _percentile(wall, 0.9),
        "wall_total_ms": round(wall_total, 3),
        "report_serial_total_ms": round(sum(r["serial_ms"] for r in rows), 3),
        "mean_task_speedup": round(sum(speedups) / len(speedups), 3) if speedups else 0.0,
        "ops_per_sec": round(1000.0 * total_steps / wall_total, 3) if wall_total > 0 else 0.0,
        "verified_steps": verified_steps,
        "total_steps": total_steps,
        "required_steps": required_steps,
        "wrong_action_pct": round(100.0 * wrong_actions / required_steps, 3)
        if required_steps else 0.0,
        "dom_events": sum(r["dom_events"] for r in rows),
        "total_revs": sum(r["final_rev"] for r in rows),
        "ledger_events": sum(r["ledger_events"] for r in rows),
        "local_pct": 100.0,
        "cost_per_task": 0.0,
        "plan_valid_pct": round(100.0 * sum(1 for x in pv if x) / len(pv), 2) if pv else None,
        "infer_p50_ms": _percentile(infer, 0.5),
        "infer_p90_ms": _percentile(infer, 0.9),
        "plan_nodes_total": sum(r["plan_nodes"] for r in rows),
        "serial_baseline_total_ms": None,
        "wall_speedup": None,
    }


def finish_summaries(summaries: dict) -> None:
    """Fill baseline-dependent metrics once every policy has been run."""
    for policy, s in summaries.items():
        base = summaries.get("scripted-serial", {}).get("wall_total_ms")
        if base is None:
            base = s.get("report_serial_total_ms", 0.0)
        s["serial_baseline_total_ms"] = round(base, 3)
        if s.get("plan_nodes_total", 0) > 0 and s["wall_total_ms"] > 0:
            s["wall_speedup"] = round(base / s["wall_total_ms"], 3)
        else:
            s["wall_speedup"] = 0.0


def run_suite(tasks: list[dict], policies, *, backend: str = "chromium",
              max_parallel: int = 8, out_dir: str | Path | None = None,
              verbose: bool = True) -> dict:
    policies = list(policies)
    backend = str(backend or "chromium").lower()
    transport = make_transport(backend)
    rows: list[dict] = []
    traces: list[dict] = []
    per_policy: dict[str, list[dict]] = {p: [] for p in policies}
    try:
        for policy in policies:
            t_pol = time.perf_counter()
            for task in tasks:
                row, trace = evaluate_task(transport, policy, task, backend=backend,
                                           max_parallel=max_parallel)
                rows.append(row)
                traces.append(trace)
                per_policy[policy].append(row)
            if verbose:
                ok = sum(1 for r in per_policy[policy] if r["success"])
                print(f"[{policy}] {ok}/{len(tasks)} success · "
                      f"{time.perf_counter() - t_pol:.2f}s · backend={backend}")
    finally:
        try:
            transport.close()
        except Exception:
            pass

    summaries = {p: summarize(p, per_policy[p], backend=backend) for p in policies}
    finish_summaries(summaries)

    result = {
        "suite": SUITE,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": backend,
        "max_parallel": int(max_parallel),
        "policies": policies,
        "n_tasks": len(tasks),
        "summary": summaries,
        "rows": rows,
        "definitions": {
            "backend_chromium": "one warm headless Chromium process; fresh isolated BrowserContext per surface per task (transport.reset between tasks)",
            "backend_fake": f"pure-stdlib FakeBrowserTransport with {FAKE_OP_DELAY_MS} ms simulated per-op delay; NOT real Chromium",
            "wall_speedup": "measured scripted-serial wall_total_ms / policy wall_total_ms",
            "mean_task_speedup": "mean over tasks of (sum node elapsed ms / run wall ms)",
            "ttfe": "earliest response.end or feedback.end mark on the six-clock timeline",
            "wrong_action_pct": "required nodes that ended in error / required nodes attempted",
            "dom_events": "pushed DOM observer events seen (mutation/navigation/input/focus/scroll; coalesced duplicates counted)",
            "total_revs": "sum of final ledger revisions over tasks",
            "local_pct": "all tasks run locally (headless Chromium / stdlib), 100%",
            "cost_per_task": "0.0 — no network / API calls",
            "scripted_policies_are_not_model_results": True,
        },
    }

    if out_dir is not None:
        write_outputs(out_dir, result, rows, summaries, traces)
    if verbose:
        print_scoreboard(summaries, policies, backend=backend)
    return result


def write_outputs(out_dir, result, rows, summaries, traces) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in CSV_COLUMNS})
    keys = []
    for s in summaries.values():
        for k in s:
            if k not in keys:
                keys.append(k)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for policy in result.get("policies", list(summaries)):
            w.writerow(summaries[policy])
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    with open(out / "traces.jsonl", "w") as f:
        for tr in traces:
            f.write(json.dumps(tr, sort_keys=True) + "\n")


def print_scoreboard(summaries: dict, policies=None, *, backend: str = "chromium") -> None:
    policies = policies or list(summaries)
    print(f"\n## tb-parallel-web-v0.1 — measured scoreboard (backend: {backend})\n")
    print("| policy | success | ttfe p50/p90 ms | wall p50/p90 ms | wall total ms | wall speedup | "
          "ops/s | verified/total | wrong % | dom events | revs |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")

    def f(v, nd=1):
        return "n/a" if v is None else f"{v:.{nd}f}"

    for p in policies:
        s = summaries[p]
        print(f"| {p} | {s['success_count']}/{s['n_tasks']} ({s['success_pct']}%) | "
              f"{f(s['ttfe_p50_ms'])}/{f(s['ttfe_p90_ms'])} | "
              f"{f(s['wall_p50_ms'])}/{f(s['wall_p90_ms'])} | {s['wall_total_ms']:.1f} | "
              f"{f(s['wall_speedup'], 2)}× | {f(s['ops_per_sec'])} | "
              f"{s['verified_steps']}/{s['total_steps']} | {s['wrong_action_pct']:.2f} | "
              f"{s['dom_events']} | {s['total_revs']} |")
    if backend == "fake":
        print("\n*Backend is the pure-stdlib FakeBrowserTransport (simulated op delay), not Chromium.*")
    print("\n*scripted-dag / scripted-serial are scripted reference harnesses, not model results.*")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="tb-parallel-web-v0.1 runner")
    ap.add_argument("--suite", default=str(DEFAULT_SUITE))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--policies", default="scripted-dag,scripted-serial,zero")
    ap.add_argument("--backend", choices=["chromium", "fake"], default="chromium")
    ap.add_argument("--max-parallel", type=int, default=8)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)

    suite_name, tasks = load_suite(args.suite)
    if suite_name != SUITE:
        ap.error(f"unexpected suite {suite_name!r}; expected {SUITE!r}")
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    bad = [p for p in policies if p not in POLICIES]
    if bad:
        ap.error(f"unknown policies {bad}; choose from {POLICIES}")
    if args.max_parallel < 1:
        ap.error("--max-parallel must be >= 1")
    result = run_suite(tasks, policies, backend=args.backend,
                       max_parallel=args.max_parallel,
                       out_dir=None if args.no_write else args.out_dir)
    print(f"\nsuite: {suite_name} · {len(tasks)} tasks · backend {args.backend} "
          f"· max_parallel {args.max_parallel} · generated {result['generated_at']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
