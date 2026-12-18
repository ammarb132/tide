"""Locked held-out benchmark ``tb-verifier-v0.1``.

    PYTHONPATH=src:. python3 -m bench.verifier.run --out bench/verifier/out

Replays 72 locked held-out transition scenarios on fresh Ledgers and compares
four arms: deterministic digest, deterministic expect-or-digest, the
``no_expected_diff`` ablation trained on ``data/d3_verifier`` train/val, and
the committed ``tide-verifier-v0`` weights.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

from tide.generate_verifier import (
    BENCH_CATEGORIES,
    BENCH_SCHEMA,
    replay_bench_task,
)
from tide.verifier import (
    DEFAULT_DATA,
    DeterministicVerifierBaseline,
    VerifierV0,
    _brier,
    _ece,
    _nll,
    _percentile,
    load_examples,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASKS = ROOT / "bench" / "verifier" / "tasks.json"
DEFAULT_OUT = ROOT / "bench" / "verifier" / "out"
DEFAULT_MODEL = ROOT / "models" / "tide-verifier-v0"
DEFAULT_DATASET = ROOT / "data" / "d3_verifier" / "examples.jsonl"

ARMS = (
    "deterministic-digest",
    "deterministic-expect-fallback",
    "verifier-v0-no-expected-diff",
    "tide-verifier-v0",
)


def load_tasks(path: str | Path = DEFAULT_TASKS) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != BENCH_SCHEMA:
        raise ValueError(f"unexpected benchmark schema {data.get('schema')!r}")
    tasks = data.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 72:
        raise ValueError("tb-verifier-v0.1 requires exactly 72 tasks")
    counts: dict[str, int] = {}
    for task in tasks:
        cat = str(task.get("category") or "")
        counts[cat] = counts.get(cat, 0) + 1
    for cat in BENCH_CATEGORIES:
        if counts.get(cat, 0) != 12:
            raise ValueError(f"category {cat!r} must have 12 tasks, got {counts.get(cat, 0)}")
    return data


def _metrics(rows: list[dict], decisions: list[Any]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    y: list[int] = []
    probs: list[float] = []
    latencies: list[float] = []
    tp = tn = fp = fn = abstain = correct = 0
    for row, dec in zip(rows, decisions):
        y.append(1 if int(row.get("label", 0)) == 1 else 0)
        p = float(dec.probability)
        probs.append(p)
        latencies.append(float(dec.latency_ms))
        if dec.verdict == "verified":
            if y[-1]:
                tp += 1
            else:
                fp += 1
        elif dec.verdict == "failed":
            if y[-1]:
                fn += 1
            else:
                tn += 1
        else:
            abstain += 1
    correct = tp + tn
    decided = tp + tn + fp + fn
    verified_pred = tp + fp
    pos = sum(y)
    neg = n - pos
    return {
        "n": n,
        "positives": pos,
        "negatives": neg,
        "raw_acc": round(correct / n, 6),
        "f1": round((2.0 * tp / (2.0 * tp + fp + fn)), 6) if (2 * tp + fp + fn) else 0.0,
        "false_verified_rate": round(fp / neg, 6) if neg else 0.0,
        "false_failed_rate": round(fn / pos, 6) if pos else 0.0,
        "abstention_rate": round(abstain / n, 6),
        "decided_rate": round(decided / n, 6),
        "precision_when_deciding": round(correct / decided, 6) if decided else 0.0,
        "false_verified_when_deciding": round(fp / verified_pred, 6) if verified_pred else 0.0,
        "ece": round(_ece(y, probs), 6),
        "brier": round(_brier(y, probs), 6),
        "latency_p50_ms": round(_percentile(latencies, 0.50), 6),
        "latency_p90_ms": round(_percentile(latencies, 0.90), 6),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "abstained": abstain,
    }


def _arm_decisions(arm: Any, rows: list[dict]) -> list[Any]:
    out = []
    for row in rows:
        out.append(arm.verify(
            row.get("before_state") or {},
            row.get("after_state") or row.get("before_state") or {},
            row.get("action") or {},
            actual_delta=row.get("actual_delta"),
            expect=row.get("expect"),
            outcome=row.get("outcome"),
            events=row.get("events") or [],
            actor_key=row.get("actor_key"),
            before_rev=row.get("before_rev"),
            after_rev=row.get("after_rev"),
            key_rev_before=row.get("key_rev_before"),
            key_rev_after=row.get("key_rev_after"),
            goal_view=row.get("goal_view"),
        ))
    return out


def run(out_dir: str | Path = DEFAULT_OUT, *, tasks_path: str | Path = DEFAULT_TASKS,
        model_dir: str | Path = DEFAULT_MODEL, data_path: str | Path = DEFAULT_DATASET) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(tasks_path)["tasks"]
    # Replay every scenario on a fresh Ledger for all arms.
    rows = [replay_bench_task(task) for task in tasks]
    training_rows = load_examples(data_path)
    ablation = VerifierV0.train(
        training_rows, seed=0, epochs=25, lr=0.35, l2=1e-3,
        ablation="no_expected_diff",
    )
    ablation.calibrate(training_rows, val_split="val")
    full = VerifierV0.load(model_dir)
    arms = {
        "deterministic-digest": DeterministicVerifierBaseline("digest"),
        "deterministic-expect-fallback": DeterministicVerifierBaseline("expect_or_digest"),
        "verifier-v0-no-expected-diff": ablation,
        "tide-verifier-v0": full,
    }
    all_decisions: dict[str, list[Any]] = {}
    arm_results: dict[str, Any] = {}
    for name in ARMS:
        decs = _arm_decisions(arms[name], rows)
        all_decisions[name] = decs
        overall = _metrics(rows, decs)
        by_cat: dict[str, Any] = {}
        for cat in BENCH_CATEGORIES:
            idxs = [i for i, r in enumerate(rows) if r.get("category") == cat]
            by_cat[cat] = _metrics([rows[i] for i in idxs], [decs[i] for i in idxs])
        arm_results[name] = {"overall": overall, "by_category": by_cat}

    m = arm_results["tide-verifier-v0"]["overall"]
    dig = arm_results["deterministic-digest"]["overall"]
    exp = arm_results["deterministic-expect-fallback"]["overall"]
    mwt = arm_results["tide-verifier-v0"]["by_category"]["wrong_target_or_effect"]
    ablwt = arm_results["verifier-v0-no-expected-diff"]["by_category"]["wrong_target_or_effect"]
    criteria = {
        "beats_digest_accuracy_by_0.20": bool(m["raw_acc"] - dig["raw_acc"] >= 0.20 - 1e-12),
        "lower_false_verified_rate_than_digest": bool(m["false_verified_rate"] < dig["false_verified_rate"]),
        "beats_expect_fallback_accuracy_by_0.15": bool(m["raw_acc"] - exp["raw_acc"] >= 0.15 - 1e-12),
        "beats_no_expected_diff_ablation_on_wrong_target": bool(mwt["raw_acc"] > ablwt["raw_acc"]),
        "precision_when_deciding_ge_raw_acc": bool(
            m["precision_when_deciding"] >= m["raw_acc"] - 1e-12),
        "false_verified_when_deciding_le_0.05": bool(
            m["false_verified_when_deciding"] <= 0.05 + 1e-12),
        "latency_p90_lt_10ms": bool(m["latency_p90_ms"] < 10.0),
    }
    criteria["all_true"] = bool(all(v for k, v in criteria.items() if k != "all_true"))
    details = {
        "accuracy_gain_over_digest": round(m["raw_acc"] - dig["raw_acc"], 6),
        "accuracy_gain_over_expect_fallback": round(m["raw_acc"] - exp["raw_acc"], 6),
        "wrong_target_accuracy_gain_over_ablation": round(mwt["raw_acc"] - ablwt["raw_acc"], 6),
        "false_verified_rate_model": m["false_verified_rate"],
        "false_verified_rate_digest": dig["false_verified_rate"],
        "false_verified_when_deciding_model": m["false_verified_when_deciding"],
        "precision_when_deciding_model": m["precision_when_deciding"],
        "latency_p90_ms_model": m["latency_p90_ms"],
    }
    results = {
        "schema": "tide.bench.verifier.results.v0.1",
        "suite": "tb-verifier-v0.1",
        "n_tasks": len(rows),
        "categories": {c: sum(1 for r in rows if r["category"] == c) for c in BENCH_CATEGORIES},
        "worlds": {w: sum(1 for r in rows if r["world"] == w) for w in ("TideSim", "MultiAppWorld", "BrowserWorld")},
        "arms": arm_results,
        "criteria": criteria,
        "criteria_details": details,
        "ablation": {
            "trained_on": str(DEFAULT_DATA.relative_to(ROOT)),
            "split": "train", "calibrated_on": "val", "seed": 0, "epochs": 25,
            "lr": 0.35, "l2": 1e-3, "feature_count": len(ablation.weights),
            "temperature": ablation.temperature,
            "fail_threshold": ablation.fail_threshold,
            "verify_threshold": ablation.verify_threshold,
        },
        "model": {
            "path": str(Path(model_dir)),
            "feature_count": len(full.weights),
            "temperature": full.temperature,
            "fail_threshold": full.fail_threshold,
            "verify_threshold": full.verify_threshold,
        },
        "replay": {
            "fresh_ledger_per_scenario": True,
            "worlds": [
                "Ledger(TideSim)", "Ledger(MultiAppWorld(latency_scale=0.0))",
                "Ledger(BrowserWorld(FakeBrowserTransport(op_delay_ms=0.0)))",
            ],
        },
    }
    (out / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    metric_cols = [
        "n", "raw_acc", "f1", "false_verified_rate", "false_failed_rate",
        "abstention_rate", "decided_rate", "precision_when_deciding",
        "false_verified_when_deciding", "ece", "brier", "latency_p50_ms",
        "latency_p90_ms",
    ]
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["arm", "scope"] + metric_cols)
        writer.writeheader()
        for name in ARMS:
            row = {"arm": name, "scope": "overall"}
            row.update({k: arm_results[name]["overall"].get(k) for k in metric_cols})
            writer.writerow(row)
            for cat in BENCH_CATEGORIES:
                row = {"arm": name, "scope": cat}
                row.update({k: arm_results[name]["by_category"][cat].get(k) for k in metric_cols})
                writer.writerow(row)

    with (out / "results.csv").open("w", encoding="utf-8", newline="") as fh:
        cols = [
            "arm", "scenario_id", "category", "world", "label", "verdict",
            "abstained", "probability", "raw_correct", "latency_ms",
        ]
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for name in ARMS:
            for row, dec in zip(rows, all_decisions[name]):
                label = int(row.get("label", 0))
                raw_correct = (
                    (dec.verdict == "verified" and label == 1) or
                    (dec.verdict == "failed" and label == 0)
                )
                writer.writerow({
                    "arm": name, "scenario_id": row["scenario_id"],
                    "category": row["category"], "world": row["world"],
                    "label": label, "verdict": dec.verdict,
                    "abstained": int(bool(dec.abstained)),
                    "probability": round(float(dec.probability), 6),
                    "raw_correct": int(bool(raw_correct)),
                    "latency_ms": round(float(dec.latency_ms), 6),
                })

    with (out / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for i, row in enumerate(rows):
            model_dec = all_decisions["tide-verifier-v0"][i]
            trace = {
                "scenario_id": row["scenario_id"],
                "category": row["category"],
                "world": row["world"],
                "label": int(row.get("label", 0)),
                "op": row.get("op"),
                "expected_diff": model_dec.expected_diff,
                "checks": {
                    "primary_match": model_dec.checks.get("primary_match"),
                    "actual_changed": model_dec.checks.get("actual_changed"),
                    "expect_state_ok": model_dec.checks.get("expect_state_ok"),
                    "own_action_events": model_dec.checks.get("own_action_events"),
                    "external_events": model_dec.checks.get("external_events"),
                    "external_same_key": model_dec.checks.get("external_same_key"),
                },
                "arms": {
                    name: {
                        "verdict": all_decisions[name][i].verdict,
                        "probability": round(float(all_decisions[name][i].probability), 6),
                        "abstained": bool(all_decisions[name][i].abstained),
                        "reason": all_decisions[name][i].reason,
                        "latency_ms": round(float(all_decisions[name][i].latency_ms), 6),
                    }
                    for name in ARMS
                },
            }
            fh.write(json.dumps(trace, sort_keys=True, separators=(",", ":")) + "\n")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bench.verifier.run")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--tasks", default=str(DEFAULT_TASKS))
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--data", default=str(DEFAULT_DATASET))
    args = ap.parse_args(argv)
    result = run(args.out, tasks_path=args.tasks, model_dir=args.model, data_path=args.data)
    print(json.dumps({
        "suite": result["suite"],
        "n_tasks": result["n_tasks"],
        "criteria": result["criteria"],
        "criteria_details": result["criteria_details"],
        "overall": {a: result["arms"][a]["overall"] for a in ARMS},
    }, indent=2, sort_keys=True))
    return 0 if result["criteria"].get("all_true") else 1


if __name__ == "__main__":
    raise SystemExit(main())
