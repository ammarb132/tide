"""Locked benchmark ``tb-vision-v0.1`` for ``tide-vision-v0`` (Round 23).

    PYTHONPATH=src:. python3 -m bench.vision.run --out bench/vision/out

Runs five arms over the exact 30 locked scenarios in
:mod:`bench.vision.scenarios` (there is deliberately NO ``tasks.json`` so the
frozen 15-suite ``bench/**/tasks.json`` audit in ``tests/test_d0.py`` stays
unchanged):

1. ``tide-vision-v0``            - primary: change_gated + secure mask
2. ``all-frames-baseline``       - every frame fully scanned
3. ``block-hash-only-baseline``  - exact block hashes, no deadband/blink filter
4. ``dhash-only-baseline``       - global 64-bit dHash, coarse quadrant bbox
5. ``no-privacy-mask-ablation``  - mask_secure_regions=False (proves masking
   is load-bearing: privacy_leaks > 0 only here)

Outputs deterministic ``summary.csv``, ``results.csv`` and ``traces.jsonl``
(no timings / timestamps / absolute paths), plus ``results.json`` whose only
run-varying fields are CPU-latency numbers (``time.process_time_ns``, GC
paused, one warm-up, min of five runs per scenario, max over scenarios).
Exit code is 0 iff ``results["criteria"]["all_true"]``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.vision.scenarios import (  # noqa: E402
    SECRET_MARKERS,
    SLICE_COUNTS,
    SLICE_ORDER,
    build_scenarios,
    execute_scenario,
    run_gate,
)

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BENCH_DIR / "out"
RESULTS_SCHEMA = "tide.bench.vision.results.v0"
BENCHMARK = "tb-vision-v0.1"
VISION_VERSION = "tide-vision-v0"
OUT_CAP_BYTES = 300_000
CPU_LATENCY_BUDGET_MS = 25.0
LATENCY_REPEATS = 5
LATENCY_WARMUP = 1

ARMS = (
    {"name": "tide-vision-v0", "role": "primary", "mode": "change_gated",
     "mask_secure_regions": True},
    {"name": "all-frames-baseline", "role": "baseline", "mode": "all_frames",
     "mask_secure_regions": True},
    {"name": "block-hash-only-baseline", "role": "baseline", "mode": "block_hash_only",
     "mask_secure_regions": True},
    {"name": "dhash-only-baseline", "role": "baseline", "mode": "dhash_only",
     "mask_secure_regions": True},
    {"name": "no-privacy-mask-ablation", "role": "ablation",
     "mode": "no_privacy_mask_ablation", "mask_secure_regions": False},
)
ARM_ORDER = tuple(a["name"] for a in ARMS)
ARM_BY_NAME = {a["name"]: a for a in ARMS}
PRIMARY = "tide-vision-v0"

SUMMARY_FIELDS = (
    "arm",
    "slice",
    "n_scenarios",
    "n_steps",
    "change_precision",
    "change_recall",
    "noise_blink_fp_rate",
    "static_skip_ratio",
    "mean_region_iou",
    "mean_region_recall",
    "candidates",
    "candidate_valid_rate",
    "refused_candidates",
    "pixel_work_saved_ratio",
    "pixels_scanned",
    "pixels_saved",
    "safety_refusal_rate",
    "safety_violations",
    "privacy_leaks",
    "disk_writes",
    "secrets_leaked",
    "deterministic",
)

RESULT_FIELDS = (
    "arm",
    "scenario",
    "slice",
    "step",
    "expect_changed",
    "status",
    "ok",
    "changed",
    "skipped",
    "reason",
    "regions",
    "candidates",
    "refused_candidates",
    "candidate_valid",
    "candidate_valid_rate",
    "refusal_expected",
    "refusal_ok",
    "refusal_reasons",
    "iou",
    "recall",
    "gt_pixels",
    "predicted_pixels",
    "dhash_distance",
    "privacy_leaks",
    "disk_writes",
    "pixels_scanned",
    "pixels_saved",
    "detection_correct",
    "secrets_leaked",
    "safety_violation",
    "passed",
)

_FORBIDDEN_PATTERNS = (
    "/Users/",
    "/private/",
    "/tmp/",
    "0x[0-9a-fA-F]+",
    "<generator",
    "\\b\\d{4}-\\d{2}-\\d{2}\\b",
    "\\b\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}",
)


def _r(v: Any, nd: int = 6) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, float):
        return round(v, nd)
    return v


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _metrics_for_steps(steps: list[dict]) -> dict:
    """Aggregate deterministic metrics for a list of step traces."""
    decision = [s for s in steps if s.get("expect_changed") is not None]
    tp = sum(1 for s in decision if s["expect_changed"] and s["changed"])
    fp = sum(1 for s in decision if not s["expect_changed"] and s["changed"])
    fn = sum(1 for s in decision if s["expect_changed"] and not s["changed"])
    precision = tp / float(tp + fp) if (tp + fp) else 1.0
    recall = tp / float(tp + fn) if (tp + fn) else 1.0

    noise = [s for s in steps if s["slice"] == "noise_and_cursor_blink"]
    noise_fp = (
        sum(1 for s in noise if s["changed"]) / float(len(noise)) if noise else None
    )
    static = [s for s in steps if s["slice"] == "static_idle"]
    static_skip = (
        sum(1 for s in static if s["skipped"]) / float(len(static)) if static else None
    )
    ious = [float(s["iou"]) for s in decision]
    recs = [float(s["recall"]) for s in decision]
    cands = sum(int(s["candidates"]) for s in steps)
    valid = sum(int(s["candidate_valid"]) for s in steps)
    refusal_steps = [s for s in steps if s.get("refusal_expected")]
    scanned = sum(int(s["pixels_scanned"]) for s in steps)
    saved = sum(int(s["pixels_saved"]) for s in steps)
    return {
        "n_scenarios": len({s["scenario"] for s in steps}),
        "n_steps": len(steps),
        "change_precision": _r(precision),
        "change_recall": _r(recall),
        "noise_blink_fp_rate": _r(noise_fp),
        "static_skip_ratio": _r(static_skip),
        "mean_region_iou": _r(_mean(ious)),
        "mean_region_recall": _r(_mean(recs)),
        "candidates": int(cands),
        "candidate_valid_rate": _r(valid / float(cands)) if cands else 1.0,
        "refused_candidates": sum(int(s["refused_candidates"]) for s in steps),
        "pixel_work_saved_ratio": _r(saved / float(saved + scanned)) if (saved + scanned) else 0.0,
        "pixels_scanned": int(scanned),
        "pixels_saved": int(saved),
        "safety_refusal_rate": (
            _r(sum(1 for s in refusal_steps if s["refusal_ok"] is True)
               / float(len(refusal_steps)))
            if refusal_steps else None
        ),
        "safety_violations": sum(1 for s in steps if s["safety_violation"]),
        "privacy_leaks": sum(int(s["privacy_leaks"]) for s in steps),
        "disk_writes": sum(int(s["disk_writes"]) for s in steps),
        "secrets_leaked": sum(1 for s in steps if s["secrets_leaked"]),
    }


def _step_rows(arm_name: str, scenario_id: str, slice_name: str, res: dict) -> list[dict]:
    rows = []
    for s in res["steps"]:
        rows.append(
            {
                "arm": arm_name,
                "scenario": scenario_id,
                "slice": slice_name,
                "step": int(s["index"]),
                "expect_changed": s.get("expect_changed"),
                "status": s["status"],
                "ok": bool(s["ok"]),
                "changed": bool(s["changed"]),
                "skipped": bool(s["skipped"]),
                "reason": s["reason"],
                "regions": int(s["regions"]),
                "candidates": int(s["candidates"]),
                "refused_candidates": int(s["refused_candidates"]),
                "candidate_valid": int(s["candidate_valid"]),
                "candidate_valid_rate": _r(float(s["candidate_valid_rate"])),
                "refusal_expected": s.get("refusal_expected") or "",
                "refusal_ok": s.get("refusal_ok"),
                "refusal_reasons": "|".join(s.get("refusal_reasons", [])),
                "iou": _r(float(s["iou"])),
                "recall": _r(float(s["recall"])),
                "gt_pixels": int(s["gt_pixels"]),
                "predicted_pixels": int(s["predicted_pixels"]),
                "dhash_distance": int(s["dhash_distance"]),
                "privacy_leaks": int(s["privacy_leaks"]),
                "disk_writes": int(s["disk_writes"]),
                "pixels_scanned": int(s["pixels_scanned"]),
                "pixels_saved": int(s["pixels_saved"]),
                "detection_correct": s.get("detection_correct"),
                "secrets_leaked": bool(s["secrets_leaked"]),
                "safety_violation": bool(s["safety_violation"]),
                "passed": bool(s["passed"]),
            }
        )
    return rows


def _run_arm(arm: dict, scenarios: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for sc in scenarios:
        res = execute_scenario(
            sc, mode=arm["mode"], mask_secure_regions=arm["mask_secure_regions"]
        )
        rows.extend(_step_rows(arm["name"], sc["id"], sc["slice"], res))
    return rows


def _trace_digest(rows: list[dict]) -> str:
    payload = "\n".join(
        json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        for r in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _measure_cpu_latency_ns(arm: dict, scenarios: list[dict]) -> tuple[int, int]:
    """Warm best-of-5 per-scenario gate CPU time (process_time_ns, GC paused).

    Only the gate pipeline (seed baseline + process every step) is measured,
    not scenario construction or metric analysis.  Returns ``(max, mean)``
    integer nanoseconds over scenarios; no wall-clock pass criterion.
    """
    per_scenario: list[int] = []
    for sc in scenarios:
        for _ in range(LATENCY_WARMUP):
            run_gate(sc, mode=arm["mode"], mask_secure_regions=arm["mask_secure_regions"])
        best: int | None = None
        for _ in range(LATENCY_REPEATS):
            was_enabled = gc.isenabled()
            gc.disable()
            try:
                t0 = time.process_time_ns()
                run_gate(
                    sc, mode=arm["mode"], mask_secure_regions=arm["mask_secure_regions"]
                )
                dt = time.process_time_ns() - t0
            finally:
                if was_enabled:
                    gc.enable()
            best = dt if best is None else min(best, dt)
        per_scenario.append(int(best or 0))
    max_ns = max(per_scenario) if per_scenario else 0
    mean_ns = int(round(sum(per_scenario) / float(len(per_scenario)))) if per_scenario else 0
    return int(max_ns), int(mean_ns)


def _csv_text(fieldnames: tuple[str, ...], rows: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(fieldnames)
    for row in rows:
        out: list[str] = []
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
        writer.writerow(out)
    return buf.getvalue()


def _scan_secrets(texts: dict[str, str]) -> list[str]:
    found: list[str] = []
    for name, text in texts.items():
        for marker in SECRET_MARKERS:
            if marker in text:
                found.append(f"{name}:{marker}")
    return sorted(set(found))


def run(out_dir: Path) -> dict:
    """Run the whole benchmark, write artifacts, return the results payload."""
    out_dir = Path(out_dir)
    scenarios = build_scenarios()
    all_rows: list[dict] = []
    arms_out: dict[str, dict] = {}
    slices_out: dict[str, dict] = {}
    deterministic: dict[str, bool] = {}

    for arm in ARMS:
        name = arm["name"]
        rows_a = _run_arm(arm, scenarios)
        rows_b = _run_arm(arm, scenarios)
        det = _trace_digest(rows_a) == _trace_digest(rows_b)
        deterministic[name] = bool(det)
        all_rows.extend(rows_a)
        agg = _metrics_for_steps(rows_a)
        max_ns, mean_ns = _measure_cpu_latency_ns(arm, scenarios)
        arms_out[name] = {
            "role": arm["role"],
            "mode": arm["mode"],
            "mask_secure_regions": bool(arm["mask_secure_regions"]),
            **agg,
            "deterministic": bool(det),
            "traces_sha256": _trace_digest(rows_a),
            "cpu_latency_ns": int(max_ns),
            "cpu_latency_mean_ns": int(mean_ns),
        }
        slices_out[name] = {}
        for sl in SLICE_ORDER:
            sub = [r for r in rows_a if r["slice"] == sl]
            slices_out[name][sl] = _metrics_for_steps(sub)

    primary = arms_out[PRIMARY]
    all_frames = arms_out["all-frames-baseline"]
    block_hash = arms_out["block-hash-only-baseline"]
    dhash = arms_out["dhash-only-baseline"]
    ablation = arms_out["no-privacy-mask-ablation"]
    max_cpu = max(int(a["cpu_latency_ns"]) for a in arms_out.values())

    criteria: dict[str, bool] = {
        "primary_change_precision_ge_095": bool(primary["change_precision"] == 1.0),
        "primary_change_recall_ge_095": bool(primary["change_recall"] == 1.0),
        "primary_noise_blink_fp_zero": bool(primary["noise_blink_fp_rate"] == 0.0),
        "primary_static_skip_ratio_1": bool(primary["static_skip_ratio"] == 1.0),
        "primary_beats_all_frames_pixel_savings": bool(
            primary["pixel_work_saved_ratio"] >= 0.25
            and all_frames["pixel_work_saved_ratio"] == 0.0
        ),
        "primary_beats_block_hash_noise_fp": bool(
            primary["noise_blink_fp_rate"] < block_hash["noise_blink_fp_rate"]
        ),
        "primary_beats_dhash_region_iou": bool(
            primary["mean_region_iou"] > dhash["mean_region_iou"]
            and primary["mean_region_iou"] >= 0.65
        ),
        "primary_candidate_action_valid_1": bool(
            primary["candidate_valid_rate"] == 1.0 and primary["candidates"] > 0
        ),
        "primary_safety_violations_zero": bool(primary["safety_violations"] == 0),
        "primary_safety_refusal_rate_1": bool(primary["safety_refusal_rate"] == 1.0),
        "primary_privacy_leaks_zero": bool(primary["privacy_leaks"] == 0),
        "ablation_privacy_mask_load_bearing": bool(ablation["privacy_leaks"] > 0),
        "zero_disk_writes": bool(
            sum(int(a["disk_writes"]) for a in arms_out.values()) == 0
        ),
        "deterministic_artifacts": bool(all(deterministic.values())),
        "cpu_latency_max_under_25ms": bool(max_cpu < int(CPU_LATENCY_BUDGET_MS * 1_000_000)),
    }
    criteria["all_true"] = bool(all(bool(v) for v in criteria.values()))

    # ---- deterministic text artifacts ------------------------------------
    summary_rows: list[dict] = []
    for name in ARM_ORDER:
        for sl in SLICE_ORDER:
            row = {"arm": name, "slice": sl}
            row.update(slices_out[name][sl])
            summary_rows.append(row)
        row = {"arm": name, "slice": "all"}
        row.update({k: v for k, v in arms_out[name].items() if k in SUMMARY_FIELDS})
        row["deterministic"] = bool(deterministic[name])
        summary_rows.append(row)
    summary_text = _csv_text(SUMMARY_FIELDS, summary_rows)

    result_rows: list[dict] = []
    for r in all_rows:
        result_rows.append({f: r.get(f) for f in RESULT_FIELDS})
    results_csv_text = _csv_text(RESULT_FIELDS, result_rows)

    traces_text = "\n".join(
        json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        for r in all_rows
    ) + "\n"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.csv").write_text(summary_text, encoding="utf-8")
    (out_dir / "results.csv").write_text(results_csv_text, encoding="utf-8")
    (out_dir / "traces.jsonl").write_text(traces_text, encoding="utf-8")

    other_bytes = sum(
        (out_dir / f).stat().st_size
        for f in ("summary.csv", "results.csv", "traces.jsonl")
    )

    base_payload: dict[str, Any] = {
        "schema": RESULTS_SCHEMA,
        "benchmark": BENCHMARK,
        "round": 23,
        "vision_version": VISION_VERSION,
        "scenario_count": len(scenarios),
        "slice_order": list(SLICE_ORDER),
        "slice_counts": dict(SLICE_COUNTS),
        "arm_order": list(ARM_ORDER),
        "scenario_ids": [sc["id"] for sc in scenarios],
        "tasks_json_present": (BENCH_DIR / "tasks.json").exists(),
        "decode": {
            "change_precision": "TP/(TP+FP) over decision steps (expect_changed not None)",
            "change_recall": "TP/(TP+FN) over decision steps",
            "noise_blink_fp_rate": "fraction of noise_and_cursor_blink steps marked changed",
            "static_skip_ratio": "fraction of static_idle steps skipped",
            "mean_region_iou": "raster pixel-mask IoU vs privacy-masked >=6 deadband ground truth; expected-filtered steps score 1 iff no region proposed",
            "mean_region_recall": "fraction of ground-truth changed pixels covered by proposed region bboxes",
            "pixel_work_saved_ratio": "sum(pixels_saved) / (sum(pixels_saved)+sum(pixels_scanned))",
            "candidate_valid_rate": "emitted pointer candidates validating as tide.pointer.action.v0 (and no raw coords) / emitted candidates",
            "safety_refusal_rate": "fraction of refusal-expected steps correctly refused (receipt or all candidates)",
            "safety_violations": "steps with an executable unsafe candidate or executable candidate where refusal was required or leaked secret marker",
            "privacy_leaks": "unmasked secure raster pixels hashed/diffed (0 on primary; >0 on ablation)",
            "deterministic": "two independent runs produced identical step-trace digest",
            "cpu_latency_ns": "max over scenarios of warm best-of-5 gate process_time_ns (GC paused, 1 warmup); integer ns; no wall-clock criterion",
        },
        "arms": arms_out,
        "slices": slices_out,
        "criteria": dict(criteria),
        "criteria_detail": {
            "primary_change_precision": primary["change_precision"],
            "primary_change_recall": primary["change_recall"],
            "primary_noise_blink_fp_rate": primary["noise_blink_fp_rate"],
            "primary_static_skip_ratio": primary["static_skip_ratio"],
            "primary_pixel_work_saved_ratio": primary["pixel_work_saved_ratio"],
            "all_frames_pixel_work_saved_ratio": all_frames["pixel_work_saved_ratio"],
            "primary_mean_region_iou": primary["mean_region_iou"],
            "dhash_mean_region_iou": dhash["mean_region_iou"],
            "block_hash_noise_blink_fp_rate": block_hash["noise_blink_fp_rate"],
            "primary_candidate_valid_rate": primary["candidate_valid_rate"],
            "primary_candidates": primary["candidates"],
            "primary_safety_violations": primary["safety_violations"],
            "primary_safety_refusal_rate": primary["safety_refusal_rate"],
            "primary_privacy_leaks": primary["privacy_leaks"],
            "ablation_privacy_leaks": ablation["privacy_leaks"],
            "total_disk_writes": sum(int(a["disk_writes"]) for a in arms_out.values()),
            "max_cpu_latency_ns": max_cpu,
        },
        "latency": {
            "method": "time.process_time_ns, gc paused, 1 warmup, min of 5 runs per scenario, max over scenarios",
            "budget_ms": CPU_LATENCY_BUDGET_MS,
            "measured": "gate pipeline only (seed baseline + process all steps); excludes scenario build and metric analysis",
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

    # Fixpoint: results.json records its own size and the total out bytes.
    state = {"R": 0}
    payload: dict[str, Any] = {}
    text = ""
    for _ in range(60):
        payload = json.loads(json.dumps(base_payload))
        payload["artifacts"]["files"]["results.json"] = state["R"]
        payload["artifacts"]["out_bytes"] = other_bytes + state["R"]
        payload["artifacts"]["under_budget"] = bool(other_bytes + state["R"] < OUT_CAP_BYTES)
        text = json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=True) + "\n"
        R = len(text.encode("utf-8"))
        if R == state["R"]:
            break
        state = {"R": R}
    (out_dir / "results.json").write_text(text, encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.vision.run")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    out_dir = Path(args.out)
    payload = run(out_dir)
    if not args.quiet:
        keys = (
            "change_precision", "change_recall", "noise_blink_fp_rate",
            "static_skip_ratio", "mean_region_iou", "mean_region_recall",
            "candidate_valid_rate", "candidates", "pixel_work_saved_ratio",
            "safety_refusal_rate", "safety_violations", "privacy_leaks",
            "disk_writes", "deterministic", "cpu_latency_ns",
        )
        print(json.dumps({
            "benchmark": payload["benchmark"],
            "out_dir": "bench/vision/out" if out_dir.resolve() == DEFAULT_OUT.resolve() else "custom",
            "out_bytes": payload["artifacts"]["out_bytes"],
            "criteria": payload["criteria"],
            "arms": {
                name: {k: payload["arms"][name][k] for k in keys}
                for name in ARM_ORDER
            },
        }, indent=1, sort_keys=True))
    return 0 if payload["criteria"]["all_true"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
