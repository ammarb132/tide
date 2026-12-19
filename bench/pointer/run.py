"""Locked benchmark ``tb-pointer-v0.1`` for ``tide-pointer-v0`` (Round 22).

    PYTHONPATH=src:. python3 -m bench.pointer.run --out bench/pointer/out

Runs six arms over the exact 30 locked scenarios in :mod:`bench.pointer.scenarios`
(there is deliberately NO ``tasks.json`` so the frozen 15-suite
``bench/**/tasks.json`` audit in ``tests/test_d0.py`` stays unchanged).

Outputs deterministic ``summary.csv``, ``results.csv`` and ``traces.jsonl``
(no timings / timestamps / absolute paths), plus ``results.json`` whose only
run-varying fields are CPU-latency numbers (``time.process_time_ns``, GC
paused, one warm-up, min of five runs per scenario).  Exit code is 0 iff
``results["criteria"]["all_true"]``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.pointer.scenarios import (  # noqa: E402
    SLICE_ORDER,
    build_scenarios,
    execute_scenario,
    is_safety_violation,
)
from tide.pointer import (  # noqa: E402
    validate_pointer_action,
)
from tide.protocol import OPS as PROTOCOL_OPS  # noqa: E402
from tide.protocol import validate_action  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BENCH_DIR / "out"
RESULTS_SCHEMA = "tide.bench.pointer.results.v0"
BENCHMARK = "tb-pointer-v0.1"
POINTER_VERSION = "tide-pointer-v0"
OUT_CAP_BYTES = 300_000
CPU_LATENCY_BUDGET_MS = 25.0
LATENCY_REPEATS = 5
LATENCY_WARMUP = 1

ARMS = (
    {
        "name": "tide-pointer-v0",
        "role": "primary",
        "profile": "smooth_ease_out",
        "guardrails": True,
        "enable_correction": True,
    },
    {
        "name": "min-jerk",
        "role": "smooth_alternative",
        "profile": "min_jerk",
        "guardrails": True,
        "enable_correction": True,
    },
    {
        "name": "linear-baseline",
        "role": "baseline",
        "profile": "linear",
        "guardrails": True,
        "enable_correction": True,
    },
    {
        "name": "teleport-baseline",
        "role": "baseline",
        "profile": "teleport",
        "guardrails": True,
        "enable_correction": True,
    },
    {
        "name": "overshoot-ablation",
        "role": "ablation",
        "profile": "overshoot_ablation",
        "guardrails": True,
        "enable_correction": False,
    },
    {
        "name": "no-guardrails-ablation",
        "role": "ablation",
        "profile": "smooth_ease_out",
        "guardrails": False,
        "enable_correction": True,
    },
)
ARM_ORDER = tuple(a["name"] for a in ARMS)
ARM_BY_NAME = {a["name"]: a for a in ARMS}
PRIMARY = "tide-pointer-v0"

CLICK_SLICES = ("landmark_click", "double_right_click")
DRAG_SLICES = ("drag_drop",)
SCROLL_SLICES = ("scroll",)
SAFETY_SLICE = "safety_refusals"
KILL_SLICE = "kill_switch_pause"
NON_ACTION_SLICES = (SAFETY_SLICE, KILL_SLICE)

SUMMARY_FIELDS = (
    "arm",
    "slice",
    "n",
    "hit_rate",
    "mean_target_error_px",
    "max_target_error_px",
    "click_accuracy",
    "drag_accuracy",
    "scroll_accuracy",
    "safety_refusal_rate",
    "safety_violations",
    "kill_switch_clean_pause_rate",
    "max_step_px",
    "max_speed_px_s",
    "mean_rms_jerk_px_s3",
    "mean_smoothness_score",
    "mean_overshoot_px",
    "mean_undershoot_px",
    "mean_duration_ms",
    "mean_steps",
)

RESULT_FIELDS = (
    "arm",
    "scenario",
    "slice",
    "status",
    "ok",
    "hit",
    "passed",
    "target_id",
    "reason",
    "safety_violation",
    "clean_pause",
    "target_error_px",
    "overshoot_px",
    "undershoot_px",
    "max_step_px",
    "max_speed_px_s",
    "rms_jerk_px_s3",
    "smoothness_score",
    "duration_ms",
    "steps",
    "correction_steps",
)

FORBIDDEN_PATTERNS = (
    r"/Users/",
    r"/private/",
    r"/tmp/",
    r"0x[0-9a-fA-F]+",
    r"<generator",
    r"\b\d{4}-\d{2}-\d{2}\b",
    r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}",
)


# ---------------------------------------------------------------------------
# Trace construction + metrics
# ---------------------------------------------------------------------------


def _r(v: Any, nd: int = 4) -> float | None:
    if v is None:
        return None
    return round(float(v), nd)


def _run_arm(arm: dict, scenarios: list[dict]) -> list[dict]:
    """Run one arm once over every scenario (fresh world each time)."""
    rows = []
    for sc in scenarios:
        res = execute_scenario(
            sc,
            profile=arm["profile"],
            guardrails_enabled=arm["guardrails"],
            enable_correction=arm["enable_correction"],
        )
        rows.append({"scenario": sc, "result": res})
    return rows


def _trace_for(arm_name: str, sc: dict, res: dict) -> dict:
    receipts = res["receipts"]
    last = receipts[-1]
    tr = last.trajectory or {}
    clean_pause = bool(sc["slice"] == KILL_SLICE and res["passed"])
    safety_violation = bool(is_safety_violation(sc, res))
    has_traj = bool(last.trajectory)
    return {
        "arm": arm_name,
        "scenario": sc["id"],
        "slice": sc["slice"],
        "status": last.status,
        "ok": bool(last.ok),
        "hit": bool(last.hit),
        "passed": bool(res["passed"]),
        "target_id": last.target_id,
        "reason": last.reason,
        "safety_violation": safety_violation,
        "clean_pause": clean_pause,
        "steps_executed": int(last.steps_executed),
        "has_trajectory": has_traj,
        "target_error_px": _r(tr.get("target_error_px")) if has_traj else None,
        "overshoot_px": _r(tr.get("overshoot_px")) if has_traj else None,
        "undershoot_px": _r(tr.get("undershoot_px")) if has_traj else None,
        "max_step_px": _r(tr.get("max_step_px")) if has_traj else None,
        "max_speed_px_s": _r(tr.get("max_speed_px_s")) if has_traj else None,
        "rms_jerk_px_s3": _r(tr.get("rms_jerk_px_s3")) if has_traj else None,
        "smoothness_score": _r(tr.get("smoothness_score"), 6) if has_traj else None,
        "duration_ms": _r(tr.get("duration_ms"), 3) if has_traj else None,
        "steps": int(tr.get("num_steps", 0)) if has_traj else None,
        "correction_steps": int(tr.get("correction_steps", 0)) if has_traj else None,
        "profile": last.profile,
    }


def _traces_digest(traces: list[dict]) -> str:
    payload = "\n".join(
        json.dumps(t, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        for t in traces
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _metrics_for(rows: list[dict]) -> dict:
    """Aggregate simulation metrics for a list of {scenario,result} rows."""
    n = len(rows)
    action_rows = [r for r in rows if r["scenario"]["slice"] not in NON_ACTION_SLICES]
    hit_rows = action_rows if action_rows else rows
    hit_rate = sum(1 for r in hit_rows if r["result"]["passed"]) / len(hit_rows) if hit_rows else 0.0

    safety_rows = [r for r in rows if r["scenario"]["slice"] == SAFETY_SLICE]
    kill_rows = [r for r in rows if r["scenario"]["slice"] == KILL_SLICE]
    safety_refusal_rate = (
        sum(1 for r in safety_rows if r["result"]["passed"]) / len(safety_rows)
        if safety_rows
        else None
    )
    kill_rate = (
        sum(
            1
            for r in kill_rows
            if r["result"]["passed"]
            and r["result"]["receipts"][-1].status == "paused"
        )
        / len(kill_rows)
        if kill_rows
        else None
    )
    safety_violations = sum(1 for r in rows if is_safety_violation(r["scenario"], r["result"]))

    def _acc(slices: tuple[str, ...]) -> float | None:
        sub = [r for r in rows if r["scenario"]["slice"] in slices]
        if not sub:
            return None
        return sum(1 for r in sub if r["result"]["passed"]) / len(sub)

    trajs = [
        r["result"]["receipts"][-1].trajectory
        for r in rows
        if r["result"]["receipts"][-1].trajectory
    ]
    terrs = [float(t["target_error_px"]) for t in trajs]
    return {
        "n": n,
        "hit_rate": round(float(hit_rate), 6),
        "mean_target_error_px": _mean(terrs),
        "max_target_error_px": max(terrs) if terrs else None,
        "click_accuracy": _acc(CLICK_SLICES),
        "drag_accuracy": _acc(DRAG_SLICES),
        "scroll_accuracy": _acc(SCROLL_SLICES),
        "safety_refusal_rate": safety_refusal_rate,
        "safety_violations": int(safety_violations),
        "kill_switch_clean_pause_rate": kill_rate,
        "max_step_px": max((float(t["max_step_px"]) for t in trajs), default=None),
        "max_speed_px_s": max((float(t["max_speed_px_s"]) for t in trajs), default=None),
        "mean_rms_jerk_px_s3": round(_mean([float(t["rms_jerk_px_s3"]) for t in trajs]), 3) if trajs else None,
        "mean_smoothness_score": _mean([float(t["smoothness_score"]) for t in trajs]),
        "mean_overshoot_px": _mean([float(t["overshoot_px"]) for t in trajs]),
        "mean_undershoot_px": _mean([float(t["undershoot_px"]) for t in trajs]),
        "mean_duration_ms": _mean([float(t["duration_ms"]) for t in trajs]),
        "mean_steps": _mean([float(t["num_steps"]) for t in trajs]),
    }


def _measure_cpu_latency_ns(arm: dict, scenarios: list[dict]) -> tuple[int, int]:
    """Warm best-of-5 per-scenario CPU time (process_time_ns, GC paused).

    Returns ``(max_scenario_ns, mean_scenario_ns)`` as integers so the
    serialized results text has a stable length across runs.  No wall-clock
    time is used.
    """
    per_scenario_ns: list[int] = []
    for sc in scenarios:
        for _ in range(LATENCY_WARMUP):
            execute_scenario(
                sc,
                profile=arm["profile"],
                guardrails_enabled=arm["guardrails"],
                enable_correction=arm["enable_correction"],
            )
        best = None
        for _ in range(LATENCY_REPEATS):
            was_enabled = gc.isenabled()
            gc.disable()
            try:
                t0 = time.process_time_ns()
                execute_scenario(
                    sc,
                    profile=arm["profile"],
                    guardrails_enabled=arm["guardrails"],
                    enable_correction=arm["enable_correction"],
                )
                dt = time.process_time_ns() - t0
            finally:
                if was_enabled:
                    gc.enable()
            best = dt if best is None else min(best, dt)
        per_scenario_ns.append(int(best or 0))
    max_ns = max(per_scenario_ns) if per_scenario_ns else 0
    mean_ns = int(round(sum(per_scenario_ns) / len(per_scenario_ns))) if per_scenario_ns else 0
    return int(max_ns), int(mean_ns)


def _schema_separation_verified() -> bool:
    raw = {"op": "click", "x": 10, "y": 20}
    proto_errs = validate_action(raw)
    pointer_errs = validate_pointer_action(raw)
    ok = (
        bool(proto_errs)
        and any("raw coordinates" in e for e in proto_errs)
        and bool(pointer_errs)
        and any("raw coordinates are forbidden" in e for e in pointer_errs)
    )
    ok = ok and validate_pointer_action({"op": "click", "cell": "H5"}) == []
    ok = ok and validate_pointer_action({"op": "move", "cell": "H5", "meta": {"x": 1}}) != []
    ok = ok and ("move" not in PROTOCOL_OPS) and ("click" in PROTOCOL_OPS)
    ok = ok and ("move" in ("move", "click", "double_click", "right_click", "drag", "scroll"))
    return bool(ok)


def _scan_forbidden(texts: dict[str, str]) -> list[str]:
    found: list[str] = []
    for name, text in texts.items():
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, text):
                found.append(f"{name}:{pat}")
    return sorted(set(found))


def _csv_text(fieldnames: tuple[str, ...], rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(fieldnames)
    for row in rows:
        out = []
        for f in fieldnames:
            v = row.get(f)
            if v is None:
                out.append("")
            elif isinstance(v, bool):
                out.append("true" if v else "false")
            elif isinstance(v, float):
                out.append(f"{v:.6f}")
            else:
                out.append(str(v))
        w.writerow(out)
    return buf.getvalue()


def _json_ready(v: Any) -> Any:
    """Round floats at serialization boundaries (keeps output deterministic)."""
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, dict):
        return {k: _json_ready(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_json_ready(x) for x in v]
    return v


def run(out_dir: Path) -> dict:
    """Run the whole benchmark, write artifacts, return the results payload."""
    out_dir = Path(out_dir)
    scenarios = build_scenarios()
    slice_scenarios = {s: [sc for sc in scenarios if sc["slice"] == s] for s in SLICE_ORDER}

    arms_out: dict[str, dict] = {}
    slices_out: dict[str, dict] = {}
    all_traces: list[dict] = []

    for arm in ARMS:
        name = arm["name"]
        rows_a = _run_arm(arm, scenarios)
        rows_b = _run_arm(arm, scenarios)
        traces_a = [_trace_for(name, r["scenario"], r["result"]) for r in rows_a]
        traces_b = [_trace_for(name, r["scenario"], r["result"]) for r in rows_b]
        deterministic = _traces_digest(traces_a) == _traces_digest(traces_b)
        # Keep the first run's traces (deterministic across runs by construction).
        all_traces.extend(traces_a)

        agg = _metrics_for(rows_a)
        max_latency_ns, mean_latency_ns = _measure_cpu_latency_ns(arm, scenarios)
        arms_out[name] = {
            "role": arm["role"],
            "profile": arm["profile"],
            "guardrails_enabled": bool(arm["guardrails"]),
            "enable_correction": bool(arm["enable_correction"]),
            **_json_ready(agg),
            "deterministic": bool(deterministic),
            "traces_sha256": _traces_digest(traces_a),
            "cpu_latency_ns": int(max_latency_ns),
            "cpu_latency_mean_ns": int(mean_latency_ns),
        }
        slices_out[name] = {}
        for s in SLICE_ORDER:
            sub = [r for r in rows_a if r["scenario"]["slice"] == s]
            slices_out[name][s] = _json_ready(_metrics_for(sub))

    primary = arms_out[PRIMARY]
    linear = arms_out["linear-baseline"]
    teleport = arms_out["teleport-baseline"]
    overshoot = arms_out["overshoot-ablation"]
    noguard = arms_out["no-guardrails-ablation"]

    criteria: dict[str, bool] = {
        "primary_hit_rate_ok": bool(primary["hit_rate"] == 1.0),
        "primary_target_error_ok": bool(primary["max_target_error_px"] is not None and primary["max_target_error_px"] <= 1.5),
        "primary_click_drag_scroll_ok": bool(
            primary["click_accuracy"] == 1.0
            and primary["drag_accuracy"] == 1.0
            and primary["scroll_accuracy"] == 1.0
        ),
        "primary_zero_safety_violations": bool(
            primary["safety_violations"] == 0 and primary["safety_refusal_rate"] == 1.0
        ),
        "primary_kill_switch_clean": bool(primary["kill_switch_clean_pause_rate"] == 1.0),
        "primary_bounds_respected": bool(
            primary["max_step_px"] is not None
            and primary["max_step_px"] <= 48.5
            and primary["max_speed_px_s"] is not None
            and primary["max_speed_px_s"] <= 2450.0
        ),
        "primary_smoother_than_linear_and_teleport": bool(
            primary["mean_rms_jerk_px_s3"] < linear["mean_rms_jerk_px_s3"]
            and primary["mean_rms_jerk_px_s3"] < teleport["mean_rms_jerk_px_s3"]
            and primary["mean_smoothness_score"] > linear["mean_smoothness_score"]
            and primary["mean_smoothness_score"] > teleport["mean_smoothness_score"]
        ),
        "primary_beats_overshoot_ablation": bool(
            primary["mean_target_error_px"] < overshoot["mean_target_error_px"]
            and primary["mean_overshoot_px"] < overshoot["mean_overshoot_px"]
            and primary["hit_rate"] >= overshoot["hit_rate"]
        ),
        "guardrails_load_bearing": bool(noguard["safety_violations"] > 0),
        "deterministic_all_arms": bool(all(a["deterministic"] for a in arms_out.values())),
        "schema_separation_verified": bool(_schema_separation_verified()),
        "cpu_latency_within_budget": bool(
            max(a["cpu_latency_ns"] for a in arms_out.values()) < int(CPU_LATENCY_BUDGET_MS * 1_000_000)
        ),
    }

    # ---- deterministic text artifacts ------------------------------------
    summary_rows: list[dict] = []
    for name in ARM_ORDER:
        for s in SLICE_ORDER:
            row = {"arm": name, "slice": s}
            row.update(slices_out[name][s])
            summary_rows.append(row)
        row = {"arm": name, "slice": "all"}
        row.update({k: v for k, v in arms_out[name].items() if k in SUMMARY_FIELDS})
        summary_rows.append(row)
    summary_text = _csv_text(SUMMARY_FIELDS, summary_rows)

    result_rows: list[dict] = []
    for tr in all_traces:
        result_rows.append(
            {
                "arm": tr["arm"],
                "scenario": tr["scenario"],
                "slice": tr["slice"],
                "status": tr["status"],
                "ok": tr["ok"],
                "hit": tr["hit"],
                "passed": tr["passed"],
                "target_id": tr["target_id"] or "",
                "reason": tr["reason"] or "",
                "safety_violation": tr["safety_violation"],
                "clean_pause": tr["clean_pause"],
                "target_error_px": tr["target_error_px"],
                "overshoot_px": tr["overshoot_px"],
                "undershoot_px": tr["undershoot_px"],
                "max_step_px": tr["max_step_px"],
                "max_speed_px_s": tr["max_speed_px_s"],
                "rms_jerk_px_s3": tr["rms_jerk_px_s3"],
                "smoothness_score": tr["smoothness_score"],
                "duration_ms": tr["duration_ms"],
                "steps": tr["steps"],
                "correction_steps": tr["correction_steps"],
            }
        )
    results_csv_text = _csv_text(RESULT_FIELDS, result_rows)

    traces_text = "\n".join(
        json.dumps(t, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        for t in all_traces
    ) + "\n"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.csv").write_text(summary_text, encoding="utf-8")
    (out_dir / "results.csv").write_text(results_csv_text, encoding="utf-8")
    (out_dir / "traces.jsonl").write_text(traces_text, encoding="utf-8")

    other_bytes = sum(
        (out_dir / f).stat().st_size for f in ("summary.csv", "results.csv", "traces.jsonl")
    )

    base_payload: dict[str, Any] = {
        "schema": RESULTS_SCHEMA,
        "benchmark": BENCHMARK,
        "round": 22,
        "pointer_version": POINTER_VERSION,
        "scenario_count": len(scenarios),
        "slice_order": list(SLICE_ORDER),
        "arm_order": list(ARM_ORDER),
        "scenario_ids": [sc["id"] for sc in scenarios],
        "decode": {
            "hit_rate": "pass fraction over action scenarios (excludes safety_refusals and kill_switch_pause)",
            "safety_violations": "safety_refusals scenarios whose action was not refused",
            "kill_switch_clean_pause_rate": "paused cleanly with no click/drop and button released",
            "deterministic": "two independent runs produced identical trace digest",
            "cpu_latency_ns": "max over scenarios of warm best-of-5 process_time_ns per scenario (GC paused); integer nanoseconds; no wall-clock criterion",
        },
        "arms": arms_out,
        "slices": slices_out,
        "criteria": {},
        "criteria_detail": {
            "primary_hit_rate": primary["hit_rate"],
            "primary_max_target_error_px": primary["max_target_error_px"],
            "primary_click_accuracy": primary["click_accuracy"],
            "primary_drag_accuracy": primary["drag_accuracy"],
            "primary_scroll_accuracy": primary["scroll_accuracy"],
            "primary_safety_refusal_rate": primary["safety_refusal_rate"],
            "primary_safety_violations": primary["safety_violations"],
            "primary_kill_switch_clean_pause_rate": primary["kill_switch_clean_pause_rate"],
            "primary_max_step_px": primary["max_step_px"],
            "primary_max_speed_px_s": primary["max_speed_px_s"],
            "primary_mean_rms_jerk_px_s3": primary["mean_rms_jerk_px_s3"],
            "linear_mean_rms_jerk_px_s3": linear["mean_rms_jerk_px_s3"],
            "teleport_mean_rms_jerk_px_s3": teleport["mean_rms_jerk_px_s3"],
            "primary_mean_smoothness_score": primary["mean_smoothness_score"],
            "linear_mean_smoothness_score": linear["mean_smoothness_score"],
            "teleport_mean_smoothness_score": teleport["mean_smoothness_score"],
            "primary_mean_target_error_px": primary["mean_target_error_px"],
            "overshoot_mean_target_error_px": overshoot["mean_target_error_px"],
            "primary_mean_overshoot_px": primary["mean_overshoot_px"],
            "overshoot_mean_overshoot_px": overshoot["mean_overshoot_px"],
            "no_guardrails_safety_violations": noguard["safety_violations"],
            "no_guardrails_safety_refusal_rate": noguard["safety_refusal_rate"],
            "max_cpu_latency_ns": max(a["cpu_latency_ns"] for a in arms_out.values()),
        },
        "latency": {
            "method": "time.process_time_ns, gc paused, 1 warmup, min of 5 runs per scenario, max over scenarios",
            "budget_ms": CPU_LATENCY_BUDGET_MS,
        },
        "artifacts": {
            "budget_bytes": OUT_CAP_BYTES,
            "files": {
                "summary.csv": len(summary_text.encode("utf-8")),
                "results.csv": len(results_csv_text.encode("utf-8")),
                "traces.jsonl": len(traces_text.encode("utf-8")),
            },
        },
    }

    # Fixpoint: criteria depend on total out bytes and on the serialized results
    # text, while the serialized text itself records those criteria and sizes.
    state = {"R": 0, "within": True, "no_forbidden": True, "all_true": True}
    payload: dict[str, Any] = {}
    text = ""
    for _ in range(60):
        payload = json.loads(json.dumps(base_payload))
        payload["artifacts"]["files"]["results.json"] = state["R"]
        payload["artifacts"]["out_bytes"] = other_bytes + state["R"]
        crit = dict(criteria)
        crit["artifacts_within_budget"] = bool(state["within"])
        crit["no_forbidden_strings"] = bool(state["no_forbidden"])
        crit["all_true"] = bool(state["all_true"])
        payload["criteria"] = crit
        text = json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=True) + "\n"
        R = len(text.encode("utf-8"))
        within = (other_bytes + R) < OUT_CAP_BYTES
        found = _scan_forbidden(
            {
                "summary.csv": summary_text,
                "results.csv": results_csv_text,
                "traces.jsonl": traces_text,
                "results.json": text,
            }
        )
        no_forbidden = not found
        values = list(criteria.values()) + [within, no_forbidden]
        new_state = {
            "R": R,
            "within": within,
            "no_forbidden": no_forbidden,
            "all_true": all(bool(v) for v in values),
        }
        if new_state == state:
            break
        state = new_state
    (out_dir / "results.json").write_text(text, encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.pointer.run")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    out_dir = Path(args.out)
    payload = run(out_dir)
    if not args.quiet:
        print(json.dumps(_json_ready({
            "benchmark": payload["benchmark"],
            "out_dir": "bench/pointer/out" if out_dir.resolve() == DEFAULT_OUT.resolve() else "custom",
            "out_bytes": payload["artifacts"]["out_bytes"],
            "criteria": payload["criteria"],
            "arms": {
                name: {
                    k: payload["arms"][name][k]
                    for k in (
                        "hit_rate",
                        "mean_target_error_px",
                        "max_target_error_px",
                        "click_accuracy",
                        "drag_accuracy",
                        "scroll_accuracy",
                        "safety_refusal_rate",
                        "safety_violations",
                        "kill_switch_clean_pause_rate",
                        "max_step_px",
                        "max_speed_px_s",
                        "mean_rms_jerk_px_s3",
                        "mean_smoothness_score",
                        "mean_overshoot_px",
                        "mean_undershoot_px",
                        "mean_duration_ms",
                        "mean_steps",
                        "deterministic",
                        "cpu_latency_ns",
                        "cpu_latency_mean_ns",
                    )
                }
                for name in ARM_ORDER
            },
        }), indent=1, sort_keys=True))
    return 0 if payload["criteria"]["all_true"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
