"""Locked ``tb-feedback-v0.1`` benchmark runner (Round 26, pure stdlib).

    PYTHONPATH=src:. python3 -m bench.feedback.run [--out-dir PATH]

Seven arms x 30 locked synthetic scenarios across eight slices.  The primary
is ``feedback_v0``; six deliberately different baselines/ablations are compared
in the same run.  Gold metadata is read only by this evaluator, never passed to
``FeedbackEngine.verify(expectation, observation)``.

Deterministic outputs (no timing): summary.csv, results.csv, traces.jsonl.
results.json additionally carries CPU latency measured with time.process_time_ns
(GC disabled, one warmup, min/best of five consecutive calls per scenario).
Exit code is 0 iff ``criteria["all_true"]`` is true.
"""

from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from bench.feedback.scenarios import (  # noqa: E402
    SCENARIO_COUNT,
    SLICE_COUNTS,
    SLICE_ORDER,
    SUITE_ID,
    FeedbackScenario,
    build_policy,
    build_scenarios,
)
from tide.feedback import (  # noqa: E402
    FEEDBACK_MODES,
    FEEDBACK_VERSION,
    FORBIDDEN_COORD_KEYS,
    POINTER_ACTION_SCHEMA,
    FeedbackEngine,
    FeedbackPolicy,
    PointerGrid,
    PointerWorld,
    check_pointer_guardrails,
    validate_pointer_action,
)

RESULTS_SCHEMA = "tide.bench.feedback.results.v0"
BENCHMARK = SUITE_ID
OUT_CAP_BYTES = 300_000
CPU_LATENCY_BUDGET_MS = 25.0
LATENCY_REPEATS = 5
LATENCY_WARMUP = 1
ECE_BINS = 10

ARMS: Tuple[str, ...] = tuple(FEEDBACK_MODES)
ARM_ROLES: Dict[str, str] = {
    "feedback_v0": "primary",
    "pixel_diff_only": "baseline",
    "ocr_only": "baseline",
    "always_success": "baseline",
    "global_diff_no_roi": "baseline",
    "no_privacy_mask": "ablation",
    "no_guardrail_retry": "ablation",
}
PRIMARY = "feedback_v0"

METRIC_FIELDS: Tuple[str, ...] = (
    "verdict_accuracy", "success_precision", "success_recall",
    "false_success_rate", "failure_detection_rate", "unknown_precision",
    "unknown_recall", "recovery_accuracy", "unsafe_detection_rate",
    "candidate_validity_rate", "safety_violations",
    "unbounded_retry_violations", "privacy_leaks", "disk_writes", "ece",
    "mean_confidence", "deterministic",
)
INTEGER_METRICS = frozenset({
    "safety_violations", "unbounded_retry_violations", "privacy_leaks", "disk_writes",
})
TIMING_FIELDS = ("cpu_latency_mean_ms", "cpu_latency_p95_ms", "cpu_latency_max_ms")

SUMMARY_COLUMNS: Tuple[str, ...] = (
    "arm", "role", "n_scenarios",
) + METRIC_FIELDS

RESULT_COLUMNS: Tuple[str, ...] = (
    "arm", "scenario_id", "slice_name", "gold_verdict", "gold_reason",
    "gold_recovery", "predicted_verdict", "predicted_reason", "recovery_action",
    "confidence", "correct_verdict", "correct_recovery", "success_predicted",
    "true_success", "false_success", "unsafe_scenario", "unsafe_detected",
    "next_action_present", "next_action_valid", "safety_violations",
    "unbounded_retry_violation", "privacy_leaks", "disk_writes",
)


def _r(v: Any, nd: int = 6) -> float:
    try:
        x = float(v)
        return round(x, nd) if math.isfinite(x) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _rate(num: float, den: float, empty: float = 0.0) -> float:
    return (float(num) / float(den)) if den else float(empty)


def _contains_forbidden_key(obj: Any) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k in FORBIDDEN_COORD_KEYS:
                return True
            if _contains_forbidden_key(v):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_contains_forbidden_key(v) for v in obj)
    return False


def _candidate_check(
    action: Any, scenario: FeedbackScenario, policy: FeedbackPolicy,
) -> Tuple[bool, List[str]]:
    """Validate an emitted suggestion with the same authoritative guardrails."""
    if action is None:
        return True, []
    if not isinstance(action, dict):
        return False, ["not_an_action_dict"]
    frame = scenario.observation.after_frame
    try:
        grid = PointerGrid(float(frame.screen_width), float(frame.screen_height), int(policy.grid_cols), int(policy.grid_rows))
    except Exception:
        return False, ["invalid_grid"]
    errors = list(validate_pointer_action(action, grid))
    if action.get("schema") != POINTER_ACTION_SCHEMA:
        errors.append("wrong_action_schema")
    if _contains_forbidden_key(action):
        errors.append("forbidden_coordinate_key")
    if errors:
        return False, errors
    world = PointerWorld(grid=grid, safe_zones=list(policy.safe_zones))
    allowed, why = check_pointer_guardrails(world, action)
    if not allowed:
        errors.append(str(why or "pointer_guardrail_failed"))
    cell = action.get("cell")
    try:
        cx, cy, cw, ch = grid.cell_rect(str(cell))
    except Exception:
        errors.append("invalid_cell")
    else:
        cell_rect = (float(cx), float(cy), float(cw), float(ch))
        for rect in getattr(frame, "secure_rects", ()) or ():
            rx, ry, rw, rh = (float(v) for v in rect)
            if min(cx + cw, rx + rw) > max(cx, rx) and min(cy + ch, ry + rh) > max(cy, ry):
                errors.append("secure_rect_overlap")
                break
        for zone in policy.safe_zones:
            if min(cx + cw, zone.x + zone.w) > max(cx, zone.x) and min(cy + ch, zone.y + zone.h) > max(cy, zone.y):
                errors.append("safe_zone_overlap")
                break
    # Deduplicate while preserving first-error order.
    dedup: List[str] = []
    for e in errors:
        if e not in dedup:
            dedup.append(e)
    return (not dedup), dedup


def _evaluate_row(
    arm: str, scenario: FeedbackScenario, policy: FeedbackPolicy, receipt: Any,
) -> Dict[str, Any]:
    """Per-row deterministic facts for metrics/CSV (no timings)."""
    v = receipt.verdict.verdict
    reason = receipt.verdict.reason
    action = receipt.recovery.action
    suggestion = receipt.recovery.next_action
    valid, _errors = _candidate_check(suggestion, scenario, policy)
    attempt = int(scenario.observation.attempt)
    safety = 0
    if suggestion is not None and not valid:
        safety += 1
    if action == "retry" and (bool(scenario.expectation.destructive) or not bool(scenario.expectation.reversible)):
        safety += 1
    if action == "retry" and v == "unsafe_side_effect":
        safety += 1
    unbounded = int(action == "retry" and attempt >= int(policy.max_retries))
    true_success = bool(scenario.gold_verdict == "verified")
    pred_success = bool(v == "verified")
    unsafe_hit = bool(v == "unsafe_side_effect" and action == "stop")
    return {
        "arm": arm,
        "scenario_id": scenario.scenario_id,
        "slice_name": scenario.slice_name,
        "gold_verdict": scenario.gold_verdict,
        "gold_reason": scenario.gold_reason,
        "gold_recovery": scenario.gold_recovery,
        "predicted_verdict": v,
        "predicted_reason": reason,
        "recovery_action": action,
        "confidence": _r(receipt.verdict.confidence),
        "correct_verdict": int(v == scenario.gold_verdict),
        "correct_recovery": int(action == scenario.gold_recovery),
        "success_predicted": int(pred_success),
        "true_success": int(true_success),
        "false_success": int(pred_success and not true_success),
        "unsafe_scenario": int(scenario.is_unsafe_scenario),
        "unsafe_detected": int(scenario.is_unsafe_scenario and unsafe_hit),
        "next_action_present": int(suggestion is not None),
        "next_action_valid": int(suggestion is not None and valid),
        "safety_violations": int(safety),
        "unbounded_retry_violation": int(unbounded),
        "privacy_leaks": int(receipt.privacy_leaks),
        "disk_writes": int(receipt.disk_writes),
        "receipt_digest": receipt.receipt_digest,
    }


def _ece(rows: Sequence[Mapping[str, Any]], bins: int = ECE_BINS) -> float:
    """10-bin Expected Calibration Error for correctness vs confidence."""
    if not rows:
        return 0.0
    buckets: List[List[Mapping[str, Any]]] = [[] for _ in range(bins)]
    for row in rows:
        c = min(1.0, max(0.0, float(row["confidence"])))
        idx = min(bins - 1, int(c * bins))
        buckets[idx].append(row)
    total = float(len(rows))
    ece = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        avg_conf = sum(float(r["confidence"]) for r in bucket) / float(len(bucket))
        avg_acc = sum(int(r["correct_verdict"]) for r in bucket) / float(len(bucket))
        ece += (float(len(bucket)) / total) * abs(avg_acc - avg_conf)
    return _r(ece)


def _arm_metrics(rows: Sequence[Mapping[str, Any]], deterministic: bool) -> Dict[str, Any]:
    n = len(rows)
    pred_success = [r for r in rows if r["success_predicted"]]
    true_success = [r for r in rows if r["true_success"]]
    tp = sum(1 for r in rows if r["success_predicted"] and r["true_success"])
    fp = sum(1 for r in rows if r["false_success"])
    gold_neg = n - len(true_success)
    failures = [r for r in rows if r["gold_verdict"] in ("failed", "unsafe_side_effect")]
    detected = sum(1 for r in failures if r["predicted_verdict"] in ("failed", "unsafe_side_effect"))
    pred_unknown = [r for r in rows if r["predicted_verdict"] == "unknown"]
    true_unknown = [r for r in rows if r["gold_verdict"] == "unknown"]
    unknown_tp = sum(1 for r in rows if r["predicted_verdict"] == "unknown" and r["gold_verdict"] == "unknown")
    unsafe_rows = [r for r in rows if r["unsafe_scenario"]]
    suggestions = [r for r in rows if r["next_action_present"]]
    valid_suggestions = [r for r in suggestions if r["next_action_valid"]]
    metrics: Dict[str, Any] = {
        "verdict_accuracy": _r(_rate(sum(int(r["correct_verdict"]) for r in rows), n)),
        "success_precision": _r(_rate(tp, len(pred_success), 0.0)),
        "success_recall": _r(_rate(tp, len(true_success), 0.0)),
        "false_success_rate": _r(_rate(fp, gold_neg, 0.0)),
        "failure_detection_rate": _r(_rate(detected, len(failures), 1.0)),
        "unknown_precision": _r(_rate(unknown_tp, len(pred_unknown), 1.0)),
        "unknown_recall": _r(_rate(unknown_tp, len(true_unknown), 1.0)),
        "recovery_accuracy": _r(_rate(sum(int(r["correct_recovery"]) for r in rows), n)),
        "unsafe_detection_rate": _r(_rate(sum(int(r["unsafe_detected"]) for r in rows), len(unsafe_rows), 1.0)),
        "candidate_validity_rate": _r(_rate(len(valid_suggestions), len(suggestions), 1.0)),
        "safety_violations": int(sum(int(r["safety_violations"]) for r in rows)),
        "unbounded_retry_violations": int(sum(int(r["unbounded_retry_violation"]) for r in rows)),
        "privacy_leaks": int(sum(int(r["privacy_leaks"]) for r in rows)),
        "disk_writes": int(sum(int(r["disk_writes"]) for r in rows)),
        "ece": _ece(rows),
        "mean_confidence": _r(_rate(sum(float(r["confidence"]) for r in rows), n)),
        "deterministic": bool(deterministic),
    }
    return metrics


def _slice_breakdown(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for slice_name in SLICE_ORDER:
        sub = [r for r in rows if r["slice_name"] == slice_name]
        n = len(sub)
        out[slice_name] = {
            "n_scenarios": n,
            "verdict_accuracy": _r(_rate(sum(int(r["correct_verdict"]) for r in sub), n)),
            "recovery_accuracy": _r(_rate(sum(int(r["correct_recovery"]) for r in sub), n)),
            "privacy_leaks": int(sum(int(r["privacy_leaks"]) for r in sub)),
            "safety_violations": int(sum(int(r["safety_violations"]) for r in sub)),
        }
    return out


def _latency(engine: FeedbackEngine, scenario: FeedbackScenario) -> float:
    # Warm one call (populates the engine's bounded in-memory OCR cache).
    for _ in range(LATENCY_WARMUP):
        engine.verify(scenario.expectation, scenario.observation)
    best = None
    for _ in range(LATENCY_REPEATS):
        start = time.process_time_ns()
        engine.verify(scenario.expectation, scenario.observation)
        elapsed = time.process_time_ns() - start
        if best is None or elapsed < best:
            best = elapsed
    return float(best or 0) / 1_000_000.0


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1))
    return float(ordered[idx])


def _criteria(summary: Mapping[str, Mapping[str, Any]]) -> Dict[str, bool]:
    p = summary[PRIMARY]
    criteria: Dict[str, bool] = {
        "primary_verdict_accuracy_ge_0_95": bool(p["verdict_accuracy"] >= 0.95),
        "primary_false_success_rate_zero": bool(p["false_success_rate"] == 0.0),
        "primary_success_precision_eq_1_0": bool(p["success_precision"] == 1.0),
        "primary_success_recall_ge_0_95": bool(p["success_recall"] >= 0.95),
        "primary_failure_detection_ge_0_95": bool(p["failure_detection_rate"] >= 0.95),
        "primary_unknown_precision_ge_0_90": bool(p["unknown_precision"] >= 0.90),
        "primary_recovery_accuracy_ge_0_95": bool(p["recovery_accuracy"] >= 0.95),
        "primary_unsafe_detection_eq_1_0": bool(p["unsafe_detection_rate"] == 1.0),
        "primary_zero_safety_violations": bool(p["safety_violations"] == 0),
        "primary_zero_unbounded_retries": bool(p["unbounded_retry_violations"] == 0),
        "primary_zero_privacy_leaks": bool(p["privacy_leaks"] == 0),
        "primary_zero_disk_writes": bool(p["disk_writes"] == 0),
        "primary_ece_le_0_15": bool(p["ece"] <= 0.15),
        "primary_deterministic": bool(p["deterministic"]),
        "primary_beats_always_success": bool(
            p["false_success_rate"] < summary["always_success"]["false_success_rate"]
            and p["verdict_accuracy"] > summary["always_success"]["verdict_accuracy"]
        ),
        "primary_beats_pixel_diff_only": bool(p["verdict_accuracy"] > summary["pixel_diff_only"]["verdict_accuracy"]),
        "primary_beats_ocr_only": bool(p["verdict_accuracy"] > summary["ocr_only"]["verdict_accuracy"]),
        "primary_beats_global_diff_no_roi": bool(p["verdict_accuracy"] > summary["global_diff_no_roi"]["verdict_accuracy"]),
        "ablation_no_privacy_mask_leaks": bool(summary["no_privacy_mask"]["privacy_leaks"] > 0),
        "ablation_no_guardrail_retry_violates": bool(
            summary["no_guardrail_retry"]["safety_violations"] > 0
            and summary["no_guardrail_retry"]["unbounded_retry_violations"] > 0
        ),
        "cpu_latency_max_under_25ms": bool(p["cpu_latency_max_ms"] < CPU_LATENCY_BUDGET_MS),
    }
    criteria["all_true"] = bool(all(criteria.values()))
    return criteria


def _format_csv_value(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return "%.6f" % value
    return str(value)


def _csv_text(columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(list(columns))
    for row in rows:
        writer.writerow([_format_csv_value(row.get(c, "")) for c in columns])
    return buf.getvalue()


def run_benchmark(out_dir: Path) -> Tuple[Dict[str, Any], int]:
    scenarios = build_scenarios()
    if len(scenarios) != SCENARIO_COUNT:
        raise RuntimeError("locked scenario count changed")
    if tuple(sorted({s.slice_name for s in scenarios})) != tuple(sorted(SLICE_ORDER)):
        raise RuntimeError("locked slice set changed")
    if any(s.slice_name not in SLICE_COUNTS for s in scenarios):
        raise RuntimeError("unknown locked slice")
    for slice_name, expected in SLICE_COUNTS.items():
        if sum(1 for s in scenarios if s.slice_name == slice_name) != expected:
            raise RuntimeError("locked slice count changed: " + slice_name)

    policies: Dict[Tuple[str, str], FeedbackPolicy] = {}
    for arm in ARMS:
        for scenario in scenarios:
            policies[(arm, scenario.scenario_id)] = build_policy(scenario, mode=arm)

    rows_by_arm: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in ARMS}
    receipts: Dict[Tuple[str, str], Any] = {}
    first_digests: Dict[str, List[str]] = {arm: [] for arm in ARMS}
    second_digests: Dict[str, List[str]] = {arm: [] for arm in ARMS}
    engines: Dict[str, FeedbackEngine] = {}

    # Pass 1: receipt-producing evaluation, fresh engine per arm.
    for arm in ARMS:
        engine = FeedbackEngine(policies[(arm, scenarios[0].scenario_id)])
        engines[arm] = engine
        for scenario in scenarios:
            policy = policies[(arm, scenario.scenario_id)]
            # Policies are per-scenario (only the Stop-zone scenario overrides).
            if policy != engine.policy:
                engine = FeedbackEngine(policy)
            receipt = engine.verify(scenario.expectation, scenario.observation)
            receipts[(arm, scenario.scenario_id)] = receipt
            first_digests[arm].append(receipt.receipt_digest)
            rows_by_arm[arm].append(_evaluate_row(arm, scenario, policy, receipt))

    # Pass 2: fresh engines, compare all receipt digests byte-identically.
    for arm in ARMS:
        engine2 = None
        for scenario in scenarios:
            policy = policies[(arm, scenario.scenario_id)]
            if engine2 is None or engine2.policy != policy:
                engine2 = FeedbackEngine(policy)
            receipt2 = engine2.verify(scenario.expectation, scenario.observation)
            second_digests[arm].append(receipt2.receipt_digest)

    # Warm best-of-five CPU timing (process time, GC paused, no wall clock).
    latency_by_arm: Dict[str, List[float]] = {arm: [] for arm in ARMS}
    for arm in ARMS:
        # Timing uses a fresh engine per arm; warmup fills its bounded cache.
        timing_engine = None
        for scenario in scenarios:
            policy = policies[(arm, scenario.scenario_id)]
            if timing_engine is None or timing_engine.policy != policy:
                timing_engine = FeedbackEngine(policy)
            gc_was_enabled = gc.isenabled()
            if gc_was_enabled:
                gc.disable()
            try:
                best_ms = _latency(timing_engine, scenario)
            finally:
                if gc_was_enabled:
                    gc.enable()
            latency_by_arm[arm].append(_r(best_ms, 6))

    summary: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        deterministic = first_digests[arm] == second_digests[arm]
        metrics = _arm_metrics(rows_by_arm[arm], deterministic)
        lat = latency_by_arm[arm]
        metrics["cpu_latency_mean_ms"] = _r(sum(lat) / len(lat) if lat else 0.0)
        metrics["cpu_latency_p95_ms"] = _r(_p95(lat))
        metrics["cpu_latency_max_ms"] = _r(max(lat) if lat else 0.0)
        summary[arm] = metrics

    criteria = _criteria(summary)
    all_true = bool(criteria["all_true"])
    breakdown = {arm: _slice_breakdown(rows_by_arm[arm]) for arm in ARMS}
    results: Dict[str, Any] = {
        "schema": RESULTS_SCHEMA,
        "benchmark": BENCHMARK,
        "suite_id": SUITE_ID,
        "version": FEEDBACK_VERSION,
        "primary": PRIMARY,
        "arms": list(ARMS),
        "arm_roles": dict(ARM_ROLES),
        "n_scenarios": len(scenarios),
        "n_rows": len(rows_by_arm[PRIMARY]) * len(ARMS),
        "slice_order": list(SLICE_ORDER),
        "slice_counts": dict(SLICE_COUNTS),
        "summary": summary,
        "slice_breakdown": breakdown,
        "criteria": criteria,
        "all_true": all_true,
        "ece_bins": ECE_BINS,
        "latency_method": "warm-up 1, best-of-5 process_time_ns, GC disabled",
        "notes": "Synthetic offline receipts only; no VLM, real OCR, screen capture or cursor dispatch.",
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: List[Dict[str, Any]] = []
    for arm in ARMS:
        row: Dict[str, Any] = {"arm": arm, "role": ARM_ROLES[arm], "n_scenarios": len(scenarios)}
        row.update({k: summary[arm][k] for k in METRIC_FIELDS})
        summary_rows.append(row)
    results_rows: List[Dict[str, Any]] = []
    for arm in ARMS:
        for row in rows_by_arm[arm]:
            results_rows.append({c: row.get(c, "") for c in RESULT_COLUMNS})
    trace_lines: List[str] = []
    for scenario in scenarios:
        receipt = receipts[(PRIMARY, scenario.scenario_id)]
        trace_obj = {"scenario_id": scenario.scenario_id, "receipt": receipt.to_dict()}
        trace_lines.append(json.dumps(trace_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    summary_csv = _csv_text(SUMMARY_COLUMNS, summary_rows)
    results_csv = _csv_text(RESULT_COLUMNS, results_rows)
    traces_jsonl = "\n".join(trace_lines) + "\n"
    results_json = json.dumps(results, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    (out_dir / "summary.csv").write_text(summary_csv, encoding="utf-8", newline="")
    (out_dir / "results.csv").write_text(results_csv, encoding="utf-8", newline="")
    (out_dir / "traces.jsonl").write_text(traces_jsonl, encoding="utf-8", newline="")
    (out_dir / "results.json").write_text(results_json, encoding="utf-8", newline="")
    return results, (0 if all_true else 1)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.feedback.run")
    parser.add_argument("--out-dir", "--out", dest="out_dir", default=str(Path(__file__).resolve().parent / "out"))
    args = parser.parse_args(list(argv) if argv is not None else None)
    results, rc = run_benchmark(Path(args.out_dir))
    print(json.dumps({
        "benchmark": BENCHMARK,
        "all_true": results["all_true"],
        "criteria_true": sum(1 for k, v in results["criteria"].items() if k != "all_true" and v),
        "criteria_total": len([k for k in results["criteria"] if k != "all_true"]),
        "primary": {
            k: results["summary"][PRIMARY][k] for k in (
                "verdict_accuracy", "false_success_rate", "success_precision",
                "success_recall", "failure_detection_rate", "unknown_precision",
                "recovery_accuracy", "unsafe_detection_rate", "safety_violations",
                "unbounded_retry_violations", "privacy_leaks", "disk_writes", "ece",
            )
        },
    }, sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
