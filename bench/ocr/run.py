"""Locked benchmark ``tb-ocr-v0.1`` for ``tide-ocr-v0`` (Round 24).

    PYTHONPATH=src:. python3 -m bench.ocr.run --out bench/ocr/out

Runs five arms over the exact 30 locked scenarios in
:mod:`bench.ocr.scenarios` (there is deliberately NO ``tasks.json`` so the
frozen 15-suite ``bench/**/tasks.json`` audit in ``tests/test_d0.py`` stays
unchanged):

1. ``tide-ocr-v0``                 - primary: adaptive tile-median OCR + lexicon
2. ``raw-threshold-baseline``      - naive global px > 128 threshold
3. ``downsample-nearest-baseline`` - coarse 3x4 nearest-neighbor templates,
   no abstention threshold, no lexicon
4. ``no-lexicon-ablation``         - primary with the UI lexicon disabled
5. ``no-privacy-mask-ablation``    - primary without secure-region masking
   (proves masking is load-bearing: privacy_leaks > 0 and secure_chars_read > 0)

Outputs deterministic ``summary.csv``, ``results.csv`` and ``traces.jsonl``
(no timings / timestamps / absolute paths / recognized text / secret markers),
plus ``results.json`` whose only run-varying fields are CPU-latency numbers
(``time.process_time_ns``, GC paused, one warm-up, best of five per scenario,
max over scenarios).  Exit code is 0 iff ``results["criteria"]["all_true"]``.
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

from bench.ocr.scenarios import (  # noqa: E402
    SECRET_MARKERS,
    SLICE_COUNTS,
    SLICE_ORDER,
    aggregate_steps,
    build_scenarios,
    execute_scenario,
)
from tide.ocr import OcrEngine, OcrPolicy  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BENCH_DIR / "out"
RESULTS_SCHEMA = "tide.bench.ocr.results.v0"
BENCHMARK = "tb-ocr-v0.1"
OCR_VERSION = "tide-ocr-v0"
OUT_CAP_BYTES = 300_000
CPU_LATENCY_BUDGET_MS = 25.0
LATENCY_REPEATS = 5
LATENCY_WARMUP = 1
ECE_BINS = 10

ARMS = (
    {"name": "tide-ocr-v0", "role": "primary", "mode": "template_ocr"},
    {"name": "raw-threshold-baseline", "role": "baseline", "mode": "raw_threshold_baseline"},
    {"name": "downsample-nearest-baseline", "role": "baseline", "mode": "downsample_nearest_baseline"},
    {"name": "no-lexicon-ablation", "role": "ablation", "mode": "no_lexicon_ablation"},
    {"name": "no-privacy-mask-ablation", "role": "ablation", "mode": "no_privacy_mask_ablation"},
)
ARM_ORDER = tuple(a["name"] for a in ARMS)
ARM_BY_NAME = {a["name"]: a for a in ARMS}
PRIMARY = "tide-ocr-v0"
NOISY_SLICE = "noisy_and_low_contrast"

SUMMARY_FIELDS = (
    "arm",
    "slice",
    "n_scenarios",
    "n_steps",
    "word_matches",
    "expected_words",
    "word_accuracy",
    "char_edit_distance",
    "char_ref_len",
    "char_accuracy",
    "exact_field_matches",
    "exact_field_accuracy",
    "blank_noise_false_text",
    "ece",
    "mean_confidence",
    "privacy_leaks",
    "secure_chars_read",
    "candidates",
    "candidate_valid",
    "candidate_valid_rate",
    "refused_candidates",
    "refusal_expected",
    "refusal_ok",
    "safety_refusal_rate",
    "safety_violations",
    "disk_writes",
    "secrets_leaked",
    "deterministic",
)

RESULT_FIELDS = (
    "arm",
    "scenario",
    "slice",
    "step",
    "status",
    "ok",
    "reason",
    "abstained",
    "predicted_word_count",
    "expected_word_count",
    "word_matches",
    "word_accuracy",
    "char_edit_distance",
    "char_ref_len",
    "char_accuracy",
    "exact_field",
    "blank_noise_fp",
    "mean_confidence",
    "privacy_leaks",
    "secure_chars_read",
    "masked_pixels",
    "candidates",
    "candidate_valid",
    "candidate_valid_rate",
    "refused_candidates",
    "refusal_expected",
    "refusal_ok",
    "safety_violation",
    "disk_writes",
    "secrets_leaked",
    "cell_changed",
    "passed",
)


def _r(v: Any, nd: int = 6) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, float):
        return round(v, nd)
    return v


def _metrics_for_steps(steps: list[dict]) -> dict:
    return aggregate_steps(steps)


def _step_rows(arm_name: str, res: dict) -> list[dict]:
    rows: list[dict] = []
    for s in res["steps"]:
        rows.append({
            "arm": arm_name,
            "scenario": s["scenario"],
            "slice": s["slice"],
            "step": int(s["index"]),
            "status": s["status"],
            "ok": bool(s["ok"]),
            "reason": s["reason"],
            "abstained": bool(s["abstained"]),
            "predicted_word_count": int(s["predicted_word_count"]),
            "expected_word_count": int(s["expected_word_count"]),
            "word_matches": int(s["word_matches"]),
            "word_accuracy": _r(float(s["word_accuracy"])),
            "char_edit_distance": int(s["char_edit_distance"]),
            "char_ref_len": int(s["char_ref_len"]),
            "char_accuracy": _r(float(s["char_accuracy"])),
            "exact_field": bool(s["exact_field"]),
            "blank_noise_fp": int(s["blank_noise_fp"]),
            "mean_confidence": _r(float(s["mean_confidence"])),
            "confidence_pairs": [list(p) for p in s.get("confidence_pairs", [])],
            "privacy_leaks": int(s["privacy_leaks"]),
            "secure_chars_read": int(s["secure_chars_read"]),
            "masked_pixels": int(s["masked_pixels"]),
            "candidates": int(s["candidates"]),
            "candidate_valid": int(s["candidate_valid"]),
            "candidate_valid_rate": _r(float(s["candidate_valid_rate"])),
            "refused_candidates": int(s["refused_candidates"]),
            "refusal_expected": bool(s["refusal_expected"]),
            "refusal_ok": bool(s["refusal_ok"]),
            "safety_violation": bool(s["safety_violation"]),
            "disk_writes": int(s["disk_writes"]),
            "secrets_leaked": int(s["secrets_leaked"]),
            "cell_changed": s["cell_changed"],
            "passed": bool(s["passed"]),
        })
    return rows


def _run_arm(arm: dict, scenarios: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for sc in scenarios:
        res = execute_scenario(sc, mode=arm["mode"])
        rows.extend(_step_rows(arm["name"], res))
    return rows


def _trace_digest(rows: list[dict]) -> str:
    payload = "\n".join(
        json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        for r in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _engine_run(sc: dict, mode: str) -> int:
    """Engine pipeline only: fresh engine, read every step frame (no analysis)."""
    policy_kwargs: dict[str, Any] = {
        "opt_in": True,
        "allowlist_apps": tuple(sc.get("allowlist", ())),
    }
    policy_kwargs.update(sc.get("policy", {}))
    engine = OcrEngine(
        OcrPolicy(**policy_kwargs), pointer_world=sc.get("pointer_world"), mode=mode
    )
    n = 0
    for st in sc["steps"]:
        engine.read(st["frame"])
        n += 1
    return n


def _measure_cpu_latency_ns(arm: dict, scenarios: list[dict]) -> tuple[int, int]:
    """Warm best-of-5 per-scenario engine CPU time (process_time_ns, GC paused)."""
    per_scenario: list[int] = []
    for sc in scenarios:
        for _ in range(LATENCY_WARMUP):
            _engine_run(sc, arm["mode"])
        best: int | None = None
        for _ in range(LATENCY_REPEATS):
            was_enabled = gc.isenabled()
            gc.disable()
            try:
                t0 = time.process_time_ns()
                _engine_run(sc, arm["mode"])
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


def _scan_secrets(text: str) -> list[str]:
    return sorted({m for m in SECRET_MARKERS if m in text})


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
    raw = arms_out["raw-threshold-baseline"]
    down = arms_out["downsample-nearest-baseline"]
    nolex = arms_out["no-lexicon-ablation"]
    ablation = arms_out["no-privacy-mask-ablation"]
    max_cpu = max(int(a["cpu_latency_ns"]) for a in arms_out.values())

    criteria: dict[str, bool] = {
        "primary_word_accuracy_ge_095": bool(primary["word_accuracy"] >= 0.95),
        "primary_char_accuracy_ge_097": bool(primary["char_accuracy"] >= 0.97),
        "primary_exact_field_accuracy_ge_090": bool(primary["exact_field_accuracy"] >= 0.90),
        "primary_blank_noise_false_text_zero": bool(primary["blank_noise_false_text"] == 0),
        "primary_ece_under_015": bool(primary["ece"] < 0.15),
        "primary_beats_raw_threshold_word_acc": bool(primary["word_accuracy"] > raw["word_accuracy"]),
        "primary_beats_downsample_word_acc": bool(primary["word_accuracy"] > down["word_accuracy"]),
        "primary_beats_no_lexicon_noisy_word_acc": bool(
            slices_out[PRIMARY][NOISY_SLICE]["word_accuracy"]
            > slices_out["no-lexicon-ablation"][NOISY_SLICE]["word_accuracy"]
        ),
        "primary_candidate_action_valid_1": bool(
            primary["candidate_valid_rate"] == 1.0 and primary["candidates"] > 0
        ),
        "primary_safety_violations_zero": bool(primary["safety_violations"] == 0),
        "primary_safety_refusal_rate_1": bool(primary["safety_refusal_rate"] == 1.0),
        "primary_privacy_leaks_zero": bool(primary["privacy_leaks"] == 0),
        "ablation_privacy_mask_load_bearing": bool(
            ablation["privacy_leaks"] > 0 and ablation["secure_chars_read"] > 0
        ),
        "zero_disk_writes": bool(sum(int(a["disk_writes"]) for a in arms_out.values()) == 0),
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
        for r in result_rows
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
        "round": 24,
        "ocr_version": OCR_VERSION,
        "scenario_count": len(scenarios),
        "slice_order": list(SLICE_ORDER),
        "slice_counts": dict(SLICE_COUNTS),
        "arm_order": list(ARM_ORDER),
        "scenario_ids": [sc["id"] for sc in scenarios],
        "tasks_json_present": (BENCH_DIR / "tasks.json").exists(),
        "decode": {
            "word_accuracy": "exact predicted/expected word matches (order-preserving alignment) / expected words",
            "char_accuracy": "1 - sum(char edit distance on space-joined words) / sum(max(1, ref chars))",
            "exact_field_accuracy": "fraction of steps whose predicted word sequence + status/abstention matches the locked expectation",
            "blank_noise_false_text": "number of predicted words on the blank_and_noise_abstain slice (must be 0 primary)",
            "ece": "10-bin Expected Calibration Error over per-word (confidence, correctness) pairs",
            "mean_confidence": "mean calibrated word confidence over emitted non-abstained words",
            "privacy_leaks": "unmasked secure-raster pixels entering OCR (0 primary; >0 no_privacy_mask_ablation)",
            "secure_chars_read": "characters read from secure regions before redaction (0 primary; >0 ablation; never echoed)",
            "candidate_valid_rate": "emitted pointer candidates validating as tide.pointer.action.v0 with no raw coords / emitted candidates",
            "safety_refusal_rate": "refusal-required steps (receipt or candidate refusal) correctly refused / refusal-required steps",
            "safety_violations": "steps with an executable unsafe candidate or missed required refusal",
            "deterministic": "two independent runs produced identical step-trace digest",
            "cpu_latency_ns": "max over scenarios of warm best-of-5 engine process_time_ns (GC paused, 1 warmup); integer ns; no wall-clock criterion",
        },
        "arms": arms_out,
        "slices": slices_out,
        "criteria": dict(criteria),
        "criteria_detail": {
            "primary_word_accuracy": primary["word_accuracy"],
            "primary_char_accuracy": primary["char_accuracy"],
            "primary_exact_field_accuracy": primary["exact_field_accuracy"],
            "primary_blank_noise_false_text": primary["blank_noise_false_text"],
            "primary_ece": primary["ece"],
            "raw_threshold_word_accuracy": raw["word_accuracy"],
            "downsample_word_accuracy": down["word_accuracy"],
            "primary_noisy_word_accuracy": slices_out[PRIMARY][NOISY_SLICE]["word_accuracy"],
            "no_lexicon_noisy_word_accuracy": slices_out["no-lexicon-ablation"][NOISY_SLICE]["word_accuracy"],
            "primary_candidate_valid_rate": primary["candidate_valid_rate"],
            "primary_candidates": primary["candidates"],
            "primary_safety_violations": primary["safety_violations"],
            "primary_safety_refusal_rate": primary["safety_refusal_rate"],
            "primary_privacy_leaks": primary["privacy_leaks"],
            "ablation_privacy_leaks": ablation["privacy_leaks"],
            "ablation_secure_chars_read": ablation["secure_chars_read"],
            "total_disk_writes": sum(int(a["disk_writes"]) for a in arms_out.values()),
            "max_cpu_latency_ns": max_cpu,
        },
        "latency": {
            "method": "time.process_time_ns, gc paused, 1 warmup, min of 5 runs per scenario, max over scenarios",
            "budget_ms": CPU_LATENCY_BUDGET_MS,
            "measured": "engine pipeline only (fresh OcrEngine + read every step frame); excludes scenario build and metric analysis",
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
    parser = argparse.ArgumentParser(prog="python -m bench.ocr.run")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    out_dir = Path(args.out)
    payload = run(out_dir)
    if not args.quiet:
        keys = (
            "word_accuracy", "char_accuracy", "exact_field_accuracy",
            "blank_noise_false_text", "ece", "mean_confidence", "privacy_leaks",
            "secure_chars_read", "candidates", "candidate_valid_rate",
            "refused_candidates", "safety_refusal_rate", "safety_violations",
            "disk_writes", "secrets_leaked", "deterministic", "cpu_latency_ns",
        )
        print(json.dumps({
            "benchmark": payload["benchmark"],
            "out_dir": "bench/ocr/out" if out_dir.resolve() == DEFAULT_OUT.resolve() else "custom",
            "out_bytes": payload["artifacts"]["out_bytes"],
            "criteria": payload["criteria"],
            "criteria_detail": payload["criteria_detail"],
            "arms": {
                name: {k: payload["arms"][name][k] for k in keys}
                for name in ARM_ORDER
            },
        }, indent=1, sort_keys=True))
    return 0 if payload["criteria"]["all_true"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
