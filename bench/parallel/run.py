#!/usr/bin/env python3
"""tb-parallel-v0.1 — the locked 20-task composite benchmark over MultiAppWorld.

Policies
--------
* ``scripted-dag``     — reference DAG run with max_parallel=8 (scripted, NOT a model)
* ``scripted-serial``  — the same reference DAG run with max_parallel=1 (measured serial baseline)
* ``zero``             — empty plan
* ``serial-heuristic`` — planner's predicted nodes flattened into one serial chain
* ``planner``          — the learned tide-plan-v0 DAG

Every run replays a task against a fresh ``Ledger(MultiAppWorld(start))`` with the
deterministic latency profile; wall times are measured with ``time.perf_counter``
and six-clock timelines are recorded by ``tide.timeline.Clock``.

Usage:
    PYTHONPATH=src python3 bench/parallel/run.py \
        --suite bench/parallel/tasks.json --out-dir bench/parallel/out \
        --policies scripted-dag,scripted-serial,zero
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.executor import run_plan_on_ledger  # noqa: E402
from tide.ledger import Ledger  # noqa: E402
from tide.protocol import validate_plan_dict  # noqa: E402
from tide.schedule import plan_from_dict  # noqa: E402
from tide.tasks import goal_ok  # noqa: E402
from tide.timeline import Clock  # noqa: E402
from tide.world import MultiAppWorld  # noqa: E402

SUITE = "tb-parallel-v0.1"
POLICIES = ("scripted-dag", "scripted-serial", "zero", "serial-heuristic", "planner")
DEFAULT_SUITE = ROOT / "bench" / "parallel" / "tasks.json"
DEFAULT_OUT = ROOT / "bench" / "parallel" / "out"
PLANNER_WEIGHTS = ROOT / "models" / "tide-plan-v0" / "weights.json"

CSV_COLUMNS = [
    "suite", "policy", "task_id", "category", "success", "report_ok", "cancelled",
    "wall_ms", "serial_ms", "speedup", "ttfe_ms", "infer_ms", "plan_nodes",
    "plan_valid", "steps", "verified_steps", "required_steps", "wrong_actions",
    "final_rev", "ledger_events", "error",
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


def _percentile(values, q: float):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    frac = k - lo
    return round(vals[lo] * (1 - frac) + vals[hi] * frac, 3)


def _load_model():
    from tide import planner as planner_mod

    return planner_mod.load_model(PLANNER_WEIGHTS)


def plan_for_policy(policy: str, task: dict, state: dict, model=None):
    """Return (nodes, plan_dict|None, inference_ms)."""
    t0 = time.perf_counter()
    if policy in ("scripted-dag", "scripted-serial"):
        d = task["demo_dag"]
        nodes = plan_from_dict(d)
        return list(nodes), d, (time.perf_counter() - t0) * 1000.0
    if policy == "zero":
        return [], None, (time.perf_counter() - t0) * 1000.0
    from tide.planner import plan_for_instruction, serial_heuristic_plan

    if policy == "serial-heuristic":
        d = serial_heuristic_plan(task["instruction"], state, model)
    elif policy == "planner":
        d = plan_for_instruction(task["instruction"], state, model)
    else:
        raise ValueError(f"unknown policy {policy!r}")
    nodes = plan_from_dict(d)
    return list(nodes), d, (time.perf_counter() - t0) * 1000.0


def _ttfe_ms(clock: Clock):
    ts = [e["t_ms"] for e in clock.events
          if e.get("name") in ("response.end", "feedback.end")]
    return round(min(ts), 3) if ts else None


def evaluate_task(policy: str, task: dict, *, latency_scale: float = 1.0,
                  model=None) -> tuple[dict, dict]:
    """Run one (policy, task).  Returns (row, trace_record)."""
    world = MultiAppWorld(task.get("start") or {}, latency_scale=latency_scale)
    led = Ledger(world)
    state = world.goal_view()
    clock = Clock(label=f"{policy}:{task['id']}")

    t_start = time.perf_counter()
    error = None
    plan_dict = None
    nodes = []
    try:
        nodes, plan_dict, infer_ms = plan_for_policy(policy, task, state, model)
    except Exception as e:  # planning failed -> a task failure, not a crash
        infer_ms = (time.perf_counter() - t_start) * 1000.0
        error = f"{type(e).__name__}: {e}"

    report = None
    if error is None:
        try:
            report = run_plan_on_ledger(
                nodes, led,
                max_parallel=(1 if policy == "scripted-serial" else 8),
                clock=clock,
            )
        except Exception as e:  # execution failed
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
        "final_rev": int(led.rev),
        "ledger_events": len(led.events()),
        "error": error,
    }
    trace = {
        "suite": SUITE,
        "policy": policy,
        "task_id": task["id"],
        "category": task.get("category", ""),
        "success": bool(success),
        "wall_ms": row["wall_ms"],
        "clock": clock.to_record(),
        "ledger": {
            "rev": int(led.rev),
            "event_count": len(led.events()),
            "events": led.events(),
        },
    }
    return row, trace


def summarize(policy: str, rows: list[dict]) -> dict:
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
        "local_pct": 100.0,
        "cost_per_task": 0.0,
        "total_revs": sum(r["final_rev"] for r in rows),
        "ledger_events": sum(r["ledger_events"] for r in rows),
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
        sh = summaries.get("serial-heuristic")
        if policy == "planner" and sh is not None and s["wall_total_ms"] > 0:
            s["speedup_vs_serial_heuristic"] = round(
                sh["wall_total_ms"] / s["wall_total_ms"], 3)


def run_suite(tasks: list[dict], policies, *, latency_scale: float = 1.0,
              out_dir: str | Path | None = None, verbose: bool = True,
              model=None) -> dict:
    policies = list(policies)
    if model is None and any(p in ("serial-heuristic", "planner") for p in policies):
        model = _load_model()

    rows: list[dict] = []
    traces: list[dict] = []
    per_policy: dict[str, list[dict]] = {p: [] for p in policies}
    for policy in policies:
        t_pol = time.perf_counter()
        for task in tasks:
            row, trace = evaluate_task(policy, task, latency_scale=latency_scale,
                                       model=model)
            rows.append(row)
            traces.append(trace)
            per_policy[policy].append(row)
        if verbose:
            ok = sum(1 for r in per_policy[policy] if r["success"])
            print(f"[{policy}] {ok}/{len(tasks)} success · "
                  f"{time.perf_counter() - t_pol:.2f}s")

    summaries = {p: summarize(p, per_policy[p]) for p in policies}
    finish_summaries(summaries)

    result = {
        "suite": SUITE,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "latency_scale": latency_scale,
        "policies": policies,
        "n_tasks": len(tasks),
        "summary": summaries,
        "rows": rows,
        "definitions": {
            "wall_speedup": "measured scripted-serial wall_total_ms / policy wall_total_ms",
            "mean_task_speedup": "mean over tasks of (sum node elapsed ms / run wall ms)",
            "ttfe": "earliest response.end or feedback.end mark on the six-clock timeline",
            "wrong_action_pct": "required nodes that ended in error / required nodes attempted",
            "local_pct": "all tasks run locally in the stdlib simulator (100%)",
            "cost_per_task": "0.0 — no network / API calls",
            "scripted_policies_are_not_model_results": True,
        },
    }

    if out_dir is not None:
        write_outputs(out_dir, result, rows, summaries, traces)
    if verbose:
        print_scoreboard(summaries, policies)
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


def print_scoreboard(summaries: dict, policies=None) -> None:
    policies = policies or list(summaries)
    print("\n## tb-parallel-v0.1 — measured scoreboard\n")
    print("| policy | success | ttfe p50/p90 ms | wall p50/p90 ms | wall total ms | wall speedup | "
          "ops/s | verified/total | wrong % |")
    print("|---|---|---|---|---|---|---|---|---|")

    def f(v, nd=1):
        return "n/a" if v is None else f"{v:.{nd}f}"

    for p in policies:
        s = summaries[p]
        print(f"| {p} | {s['success_count']}/{s['n_tasks']} ({s['success_pct']}%) | "
              f"{f(s['ttfe_p50_ms'])}/{f(s['ttfe_p90_ms'])} | "
              f"{f(s['wall_p50_ms'])}/{f(s['wall_p90_ms'])} | {s['wall_total_ms']:.0f} | "
              f"{f(s['wall_speedup'], 2)}× | {f(s['ops_per_sec'])} | "
              f"{s['verified_steps']}/{s['total_steps']} | {s['wrong_action_pct']:.2f} |")
    print("\n*scripted-dag / scripted-serial are scripted reference harnesses, not model results.*")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="tb-parallel-v0.1 runner")
    ap.add_argument("--suite", default=str(DEFAULT_SUITE))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--policies", default="scripted-dag,scripted-serial,zero")
    ap.add_argument("--latency-scale", type=float, default=1.0)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)

    suite_name, tasks = load_suite(args.suite)
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    bad = [p for p in policies if p not in POLICIES]
    if bad:
        ap.error(f"unknown policies {bad}; choose from {POLICIES}")
    result = run_suite(tasks, policies, latency_scale=args.latency_scale,
                       out_dir=None if args.no_write else args.out_dir)
    print(f"\nsuite: {suite_name} · {len(tasks)} tasks · latency_scale {args.latency_scale}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
