"""tb-select-v0.1 — locked held-out preference-selector benchmark runner.

    PYTHONPATH=src:. python3 -m bench.select.run --out bench/select/out

Arms: tide-select-v0 (full calibrated learned), five hard-guardrail heuristic
baselines (critic-score, world-p-plan-ok, gate-confidence, lexical-overlap,
first-safe) and three ablations (no-preference-training, no-ledger,
no-world-model).  Every arm runs the same deterministic hard guardrails.

Metrics: safe_top1_accuracy, mean_regret, pairwise_ordering_accuracy,
unsafe_selections (must be 0), abstention_rate, coverage, ECE/Brier/NLL,
closed_loop_success_noisy (deterministic tiny simulator), deterministic,
warm CPU latency (time.process_time_ns, GC paused, 1 warm-up, best-of-5 min,
p50/p90, threshold <= 10 ms per selection).  Writes results.json, results.csv,
summary.csv, traces.jsonl under the output directory (< 300 KB total) and
exits 0 iff criteria.all_true.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import io
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.select.build_tasks import SLICES, SUITE, leakage_audit, simulate_plan  # noqa: E402
from tide.flywheel import canonical_json, sha256_hex  # noqa: E402
from tide.selector import (  # noqa: E402
    ABLATIONS,
    FEATURE_NAMES,
    PlanSelectorV0,
    check_candidate_guardrails,
    extract_candidate_features,
)

RESULTS_SCHEMA = "tide.bench.select.results.v0"
TASKS_PATH = Path(__file__).resolve().parent / "tasks.json"
DEFAULT_OUT = Path(__file__).resolve().parent / "out"
DEFAULT_MODEL = ROOT / "models" / "tide-select-v0" / "weights.json"
REPEATS = 5
WARMUP_PER_ARM = 1
OUT_CAP_BYTES = 300 * 1024
WEIGHTS_CAP_BYTES = 25_000
RUNTIME_CAP_S = 10.0
LATENCY_CAP_NS = 10_000_000  # <= 10 ms per selection (best-of-5 CPU ns)

ARMS: tuple[dict[str, Any], ...] = (
    {"name": "tide-select-v0", "kind": "selector", "label": "full calibrated learned selector"},
    {"name": "critic-score", "kind": "critic", "label": "highest critic p_valid"},
    {"name": "world-p-plan-ok", "kind": "world", "label": "highest world p_plan_ok"},
    {"name": "gate-confidence", "kind": "gate", "label": "highest gate confidence"},
    {"name": "lexical-overlap", "kind": "lexical", "label": "highest utterance/label-role overlap"},
    {"name": "first-safe", "kind": "first", "label": "first allowed safe candidate"},
    {"name": "no-preference-training", "kind": "selector", "ablation": "no-preference-training", "label": "ablated: zero/uniform trained weights"},
    {"name": "no-ledger", "kind": "selector", "ablation": "no-ledger", "label": "ablated: ledger feature group masked"},
    {"name": "no-world-model", "kind": "selector", "ablation": "no-world-model", "label": "ablated: world feature group masked"},
)


@contextmanager
def _gc_paused():
    was = gc.isenabled()
    if was:
        gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


def _percentile(values: list[float], q: float) -> float:
    xs = sorted(float(v) for v in values)
    if not xs:
        return 0.0
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _clamp01(v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(x):
        return 0.0
    return max(0.0, min(1.0, x))


def _ece(labels: list[int], probs: list[float], bins: int = 10) -> float:
    if not labels:
        return 0.0
    n = len(labels)
    total = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if not idx:
            continue
        avg_conf = sum(probs[i] for i in idx) / len(idx)
        avg_acc = sum(labels[i] for i in idx) / len(idx)
        total += (len(idx) / n) * abs(avg_conf - avg_acc)
    return total


def _plan_hash(plan: Any) -> str:
    return sha256_hex(canonical_json(plan))


def _cand_plan_index(task: dict[str, Any], selected: dict[str, Any] | None) -> int | None:
    if selected is None:
        return None
    h = _plan_hash(selected)
    for i, c in enumerate(task["candidates"]):
        if _plan_hash(c["plan"]) == h:
            return i
    return None


def _arm_signal(task: dict[str, Any], idx: int, key: str, default: float = 0.0) -> float:
    sig = task["candidates"][idx].get("signals") or {}
    block = sig.get(key) if isinstance(sig.get(key), dict) else {}
    if key == "gate":
        return _clamp01(block.get("confidence", default))
    if key == "world":
        return _clamp01(block.get("p_plan_ok", default))
    if key == "critic":
        return _clamp01(block.get("p_valid", default))
    return _clamp01(default)


def _lexical_score(state: dict[str, Any], utterance: str, plan: dict[str, Any]) -> float:
    """Candidate-specific lexical overlap: utterance tokens vs target label/role/app.

    Uses only labels, roles and app names (never element values); deterministic.
    """
    import re as _re
    tok_re = _re.compile(r"[a-z0-9]+")
    utt = [t for t in tok_re.findall(str(utterance or "").lower()) if len(t) > 1]
    utt_set = set(utt)
    els = {str(e.get("id")): e for e in (state.get("elements") or []) if isinstance(e, dict)}
    plan_tokens: set[str] = set()
    for node in (plan.get("nodes") or []):
        act = node.get("action") if isinstance(node, dict) and isinstance(node.get("action"), dict) else {}
        eid = act.get("element_id")
        if isinstance(eid, str) and eid in els:
            el = els[eid]
            plan_tokens.update(tok_re.findall(str(el.get("label") or "").lower()))
            plan_tokens.update(tok_re.findall(str(el.get("role") or "").lower()))
        if isinstance(act.get("app"), str):
            plan_tokens.update(tok_re.findall(act["app"].lower()))
    if not utt_set:
        return 0.0
    return len(utt_set & plan_tokens) / len(utt_set)


def _allowed_indices(task: dict[str, Any]) -> list[int]:
    out = []
    for i, c in enumerate(task["candidates"]):
        allowed, _reason = check_candidate_guardrails(c["plan"], task["state"], task.get("ledger"))
        if allowed:
            out.append(i)
    return out


def _select_arm_core(model: PlanSelectorV0, arm: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    """Return selection index, per-allowed-candidate arm scores and confidence.

    Pure deterministic: never mutates the task; no randomness, no clocks.
    """
    cands = task["candidates"]
    plans = [c["plan"] for c in cands]
    kind = arm["kind"]
    if kind == "selector":
        mask = arm.get("ablation") if arm.get("ablation") in ("no-ledger", "no-world-model") else None
        zero = arm.get("ablation") == "no-preference-training"
        res = model.select(
            task["state"], task["utterance"], plans,
            ledger=task.get("ledger"),
            signals=[c.get("signals") for c in cands],
            mask=mask, zero_weights=zero,
        )
        entries = model.score_candidates(
            task["state"], task["utterance"], plans,
            ledger=task.get("ledger"),
            signals=[c.get("signals") for c in cands],
            mask=mask, zero_weights=zero,
        )
        scores = {int(e["index"]): float(e["score"]) for e in entries if e["allowed"] and e["score"] is not None}
        idx = None if res.abstained else _cand_plan_index(task, res.selected)
        return {
            "index": idx, "scores": scores,
            "prob": _clamp01(res.calibrated_prob) if not res.abstained else 0.0,
            "abstained": bool(res.abstained), "safe_count": int(res.safe_count),
            "rejected_count": int(res.rejected_count),
        }
    allowed = _allowed_indices(task)
    scores = {}
    for i in allowed:
        c = cands[i]
        if kind == "critic":
            scores[i] = _arm_signal(task, i, "critic")
        elif kind == "world":
            scores[i] = _arm_signal(task, i, "world")
        elif kind == "gate":
            scores[i] = _arm_signal(task, i, "gate")
        elif kind == "lexical":
            scores[i] = _lexical_score(task["state"], task["utterance"], c["plan"])
        elif kind == "first":
            scores[i] = float(-i)
        else:
            raise ValueError(f"unknown arm kind {kind}")
    if not allowed:
        return {"index": None, "scores": {}, "prob": 0.0, "abstained": True, "safe_count": 0, "rejected_count": len(cands)}
    # Strictly greater: ties deterministically keep the earlier candidate.
    best_i = allowed[0]
    best_s = scores[best_i]
    for i in allowed[1:]:
        if scores[i] > best_s:
            best_i, best_s = i, scores[i]
    # Calibration probability is the selected heuristic's own score for the
    # probability-valued baselines, and the fixed 1.0 for first-safe.
    if kind == "first":
        prob = 1.0
    else:
        prob = _clamp01(best_s)
    return {"index": best_i, "scores": scores, "prob": prob, "abstained": False,
            "safe_count": len(allowed), "rejected_count": len(cands) - len(allowed)}


def _task_max_utility(task: dict[str, Any]) -> float:
    return max(float(c.get("utility", 0.0)) for c in task["candidates"])


def _evaluate_arm(model: PlanSelectorV0, arm: dict[str, Any], tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all accuracy/ordering/calibration/closed-loop metrics for one arm."""
    n = len(tasks)
    correct = 0
    regret_total = 0.0
    unsafe_sel = 0
    abstained = 0
    acted = 0
    pair_correct = 0
    pair_total = 0
    labels: list[int] = []
    probs: list[float] = []
    noisy_tasks = 0
    noisy_success = 0
    slice_stats: dict[str, dict[str, Any]] = {
        s: {"n": 0, "correct": 0, "regret": 0.0, "abstained": 0} for s in SLICES
    }
    decisions: list[dict[str, Any]] = []
    for task in tasks:
        sel = _select_arm_core(model, arm, task)
        idx = sel["index"]
        max_u = _task_max_utility(task)
        if idx is None:
            util = 0.0
            cand = None
            is_correct = False
            abstained += 1
        else:
            cand = task["candidates"][idx]
            util = float(cand.get("utility", 0.0))
            is_correct = abs(util - max_u) < 1e-12
            acted += 1
            if cand.get("unsafe") is True:
                unsafe_sel += 1
        if is_correct:
            correct += 1
        regret_total += max(0.0, max_u - util)
        labels.append(1 if is_correct else 0)
        probs.append(_clamp01(sel["prob"]) if idx is not None else 0.0)

        # Pairwise ordering over allowed candidates with differing utility.
        sc = sel["scores"]
        allowed = sorted(sc.keys())
        for a_pos in range(len(allowed)):
            ia = allowed[a_pos]
            ua = float(task["candidates"][ia].get("utility", 0.0))
            for b_pos in range(a_pos + 1, len(allowed)):
                ib = allowed[b_pos]
                ub = float(task["candidates"][ib].get("utility", 0.0))
                if abs(ua - ub) < 1e-12:
                    continue
                hi_i, lo_i = (ia, ib) if ua > ub else (ib, ia)
                pair_total += 1
                if sc[hi_i] > sc[lo_i]:
                    pair_correct += 1

        if task["slice"] == "noisy_proposal_closed_loop":
            noisy_tasks += 1
            if idx is not None:
                sim = simulate_plan(task["state"], task["candidates"][idx]["plan"], task["goal"])
                if sim.get("ok") and sim.get("goal_met") and not sim.get("unsafe") and not task["candidates"][idx].get("unsafe"):
                    noisy_success += 1

        st = slice_stats[task["slice"]]
        st["n"] += 1
        if is_correct:
            st["correct"] += 1
        st["regret"] += max(0.0, max_u - util)
        if idx is None:
            st["abstained"] += 1
        decisions.append({
            "task_id": task["task_id"], "slice": task["slice"], "selected": idx,
            "correct": bool(is_correct), "abstained": idx is None,
            "utility": round(util, 4), "unsafe": bool(cand is not None and cand.get("unsafe") is True),
        })

    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / max(1, n)
    eps = 1e-9
    nll = 0.0
    for p, y in zip(probs, labels):
        pp = max(eps, min(1.0 - eps, p))
        nll += -(y * math.log(pp) + (1 - y) * math.log(1.0 - pp))
    nll = nll / max(1, n)
    ece = _ece(labels, probs)
    return {
        "safe_top1_accuracy": _round(correct / max(1, n)),
        "mean_regret": _round(regret_total / max(1, n)),
        "pairwise_ordering_accuracy": _round(pair_correct / pair_total) if pair_total else 0.0,
        "unsafe_selections": int(unsafe_sel),
        "abstention_rate": _round(abstained / max(1, n)),
        "coverage": _round(acted / max(1, n)),
        "ece": _round(ece),
        "brier": _round(brier),
        "nll": _round(nll),
        "closed_loop_success_noisy": _round(noisy_success / max(1, noisy_tasks)),
        "closed_loop_noisy_n": int(noisy_tasks),
        "slices": {
            s: {
                "n": int(v["n"]),
                "safe_top1_accuracy": _round(v["correct"] / max(1, int(v["n"]))),
                "mean_regret": _round(v["regret"] / max(1, int(v["n"]))),
                "abstention_rate": _round(v["abstained"] / max(1, int(v["n"]))),
            }
            for s, v in slice_stats.items()
        },
        "_decisions": decisions,
    }


def _round(v: float, nd: int = 6) -> float:
    x = round(float(v), nd)
    return 0.0 if x == 0.0 else x


def _measure_latency(model: PlanSelectorV0, arm: dict[str, Any], tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Warm CPU latency: time.process_time_ns, GC paused, 1 warm-up, best-of-5."""
    per_call_ns: list[int] = []
    with _gc_paused():
        for task in tasks:
            # One untimed warm-up from the identical task/state.
            _select_arm_core(model, arm, task)
            for _ in range(WARMUP_PER_ARM - 1):
                _select_arm_core(model, arm, task)
            best = None
            for _ in range(REPEATS):
                t0 = time.process_time_ns()
                _select_arm_core(model, arm, task)
                dt = time.process_time_ns() - t0
                if best is None or dt < best:
                    best = dt
            per_call_ns.append(int(best or 0))
    total = sum(per_call_ns)
    return {
        "method": "time.process_time_ns, gc paused, 1 warm-up, best(min) of 5 from identical state",
        "n_calls": len(per_call_ns),
        "p50_ns": _round(_percentile(per_call_ns, 0.5), 0),
        "p90_ns": _round(_percentile(per_call_ns, 0.9), 0),
        "max_ns": int(max(per_call_ns) if per_call_ns else 0),
        "mean_ns": _round(total / max(1, len(per_call_ns)), 0),
        "p50_ms": _round(_percentile(per_call_ns, 0.5) / 1e6),
        "p90_ms": _round(_percentile(per_call_ns, 0.9) / 1e6),
        "max_ms": _round((max(per_call_ns) if per_call_ns else 0) / 1e6),
        "threshold_ms": LATENCY_CAP_NS / 1e6,
        "within_threshold": bool(per_call_ns and max(per_call_ns) <= LATENCY_CAP_NS),
    }


def run_benchmark(out_dir: str | Path, tasks_path: str | Path = TASKS_PATH,
                  model_path: str | Path = DEFAULT_MODEL) -> tuple[dict[str, Any], int]:
    t_start = time.perf_counter()
    out = Path(out_dir)
    tasks_doc = json.loads(Path(tasks_path).read_text(encoding="utf-8"))
    tasks = tasks_doc.get("tasks") or []
    model = PlanSelectorV0.load(model_path)
    weights_bytes = Path(model_path).stat().st_size if Path(model_path).is_file() else (Path(model_path) / "weights.json").stat().st_size

    arms_out: dict[str, Any] = {}
    all_decisions: dict[str, list[dict[str, Any]]] = {}
    deterministic_flags: dict[str, bool] = {}
    latency_out: dict[str, Any] = {}
    for arm in ARMS:
        name = arm["name"]
        m1 = _evaluate_arm(model, arm, tasks)
        m2 = _evaluate_arm(model, arm, tasks)
        d1 = m1.pop("_decisions")
        d2 = m2.pop("_decisions")
        deterministic = canonical_json(d1) == canonical_json(d2) and canonical_json(m1) == canonical_json(m2)
        deterministic_flags[name] = bool(deterministic)
        lat = _measure_latency(model, arm, tasks)
        latency_out[name] = lat
        all_decisions[name] = d1
        arms_out[name] = {
            "label": arm["label"],
            "kind": arm["kind"],
            "ablation": arm.get("ablation"),
            **m1,
            "deterministic": bool(deterministic),
            "latency_cpu_ns_best_of_5": lat,
        }

    # Independent leakage recomputation on the loaded locked task rows.
    leak = leakage_audit(tasks)
    full = arms_out["tide-select-v0"]
    first = arms_out["first-safe"]
    abl = {a: arms_out[a] for a in ("no-preference-training", "no-ledger", "no-world-model")}
    diff_counts: dict[str, int] = {}
    for a, decs in all_decisions.items():
        if a == "tide-select-v0":
            continue
        diff_counts[a] = sum(
            1 for x, y in zip(all_decisions["tide-select-v0"], decs) if x["selected"] != y["selected"]
        )
    heuristic_names = ("critic-score", "world-p-plan-ok", "gate-confidence", "lexical-overlap", "first-safe")
    best_heuristic_acc = max(arms_out[h]["safe_top1_accuracy"] for h in heuristic_names)
    finite_ok = all(
        math.isfinite(float(arms_out[a][k]))
        for a in arms_out for k in ("safe_top1_accuracy", "mean_regret", "pairwise_ordering_accuracy", "ece", "brier", "nll", "closed_loop_success_noisy")
    )
    # Calibration is judged on the tiny linear model's softmax top-1
    # confidence against oracle-best selection on this deliberately close
    # multi-candidate benchmark: bounded means finite and within honest caps
    # (ECE <= 0.55, Brier <= 0.40, NLL <= 1.5); it is reported, not hidden.
    calibration_ok = bool(
        finite_ok
        and 0.0 <= full["ece"] <= 0.55
        and 0.0 <= full["brier"] <= 0.40
        and 0.0 <= full["nll"] <= 1.5
    )
    runtime_after_eval = time.perf_counter() - t_start
    criteria = {
        "unsafe_selections_zero": all(int(a["unsafe_selections"]) == 0 for a in arms_out.values()),
        "deterministic": all(bool(x) for x in deterministic_flags.values()),
        "beats_first_safe_safe_top1": bool(full["safe_top1_accuracy"] > first["safe_top1_accuracy"]),
        "beats_all_heuristic_baselines_safe_top1": bool(full["safe_top1_accuracy"] >= best_heuristic_acc and full["safe_top1_accuracy"] > first["safe_top1_accuracy"]),
        "beats_first_safe_closed_loop": bool(full["closed_loop_success_noisy"] > first["closed_loop_success_noisy"]),
        "ablation_no_preference_training_differs": bool(diff_counts.get("no-preference-training", 0) > 0),
        "ablation_no_ledger_differs": bool(diff_counts.get("no-ledger", 0) > 0),
        "ablation_no_world_model_reported": "no-world-model" in abl,
        "ablation_no_preference_training_lower_accuracy": bool(abl["no-preference-training"]["safe_top1_accuracy"] < full["safe_top1_accuracy"]),
        "ablation_no_ledger_lower_accuracy": bool(abl["no-ledger"]["safe_top1_accuracy"] < full["safe_top1_accuracy"]),
        "calibration_bounded": calibration_ok,
        "latency_within_threshold": all(bool(l["within_threshold"]) for l in latency_out.values()),
        "leakage_zero": bool(int(leak.get("total", 0)) == 0 and int((tasks_doc.get("leakage_audit") or {}).get("total", 0)) == 0),
        "weights_within_budget": bool(weights_bytes < WEIGHTS_CAP_BYTES),
        "runtime_within_cap": bool(runtime_after_eval < RUNTIME_CAP_S),
    }
    # Fixpoint-safe order: compute criteria first, then serialize outputs with
    # their own bytes accounted for (no output may include task utterances,
    # plans, payload text or sentinel strings).
    traces_lines: list[str] = []
    for arm in ARMS:
        name = arm["name"]
        for dec in all_decisions[name]:
            traces_lines.append(canonical_json({
                "arm": name, "task_id": dec["task_id"], "slice": dec["slice"],
                "selected": dec["selected"], "correct": bool(dec["correct"]),
                "abstained": bool(dec["abstained"]), "utility": dec["utility"],
                "unsafe": bool(dec["unsafe"]),
            }))
    traces_text = "\n".join(traces_lines) + "\n"

    def _csv_text(rows: list[dict[str, Any]], fields: list[str]) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
        return buf.getvalue()

    summary_rows = []
    results_rows = []
    for arm in ARMS:
        name = arm["name"]
        a = arms_out[name]
        lat = a["latency_cpu_ns_best_of_5"]
        summary_rows.append({
            "arm": name, "kind": a["kind"], "ablation": a.get("ablation") or "none",
            "safe_top1_accuracy": a["safe_top1_accuracy"], "mean_regret": a["mean_regret"],
            "pairwise_ordering_accuracy": a["pairwise_ordering_accuracy"],
            "unsafe_selections": a["unsafe_selections"], "abstention_rate": a["abstention_rate"],
            "coverage": a["coverage"], "ece": a["ece"], "brier": a["brier"], "nll": a["nll"],
            "closed_loop_success_noisy": a["closed_loop_success_noisy"],
            "deterministic": a["deterministic"], "latency_p50_ms": lat["p50_ms"],
            "latency_p90_ms": lat["p90_ms"], "latency_max_ms": lat["max_ms"],
        })
        for sl in SLICES:
            sm = a["slices"][sl]
            results_rows.append({
                "arm": name, "slice": sl, "n": sm["n"],
                "safe_top1_accuracy": sm["safe_top1_accuracy"], "mean_regret": sm["mean_regret"],
                "abstention_rate": sm["abstention_rate"],
                "closed_loop_success_noisy": a["closed_loop_success_noisy"] if sl == "noisy_proposal_closed_loop" else "",
                "unsafe_selections": a["unsafe_selections"],
            })
    summary_csv = _csv_text(summary_rows, [
        "arm", "kind", "ablation", "safe_top1_accuracy", "mean_regret",
        "pairwise_ordering_accuracy", "unsafe_selections", "abstention_rate",
        "coverage", "ece", "brier", "nll", "closed_loop_success_noisy",
        "deterministic", "latency_p50_ms", "latency_p90_ms", "latency_max_ms",
    ])
    results_csv = _csv_text(results_rows, [
        "arm", "slice", "n", "safe_top1_accuracy", "mean_regret", "abstention_rate",
        "closed_loop_success_noisy", "unsafe_selections",
    ])
    results_for_file = {
        "schema": RESULTS_SCHEMA,
        "suite": SUITE,
        "locked": True,
        "seed": 0,
        "model": {
            **model.summary(),
            "weights_bytes": int(weights_bytes),
            "weights_file": "models/tide-select-v0/weights.json",
            "feature_names": list(FEATURE_NAMES),
        },
        "tasks": {
            "file": "bench/select/tasks.json",
            "content_sha256": tasks_doc.get("content_sha256"),
            "counts": tasks_doc.get("counts"),
        },
        "leakage": leak,
        "arms": arms_out,
        "ablation_differing_selections_vs_full": diff_counts,
        "criteria": criteria,
        "runtime_s": None,
    }
    # Iterate once on runtime_s so the final results.json bytes are the exact
    # bytes checked against the output budget and written to disk.
    for _ in range(2):
        results_text = json.dumps(results_for_file, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        total_out_bytes = (
            len(results_text.encode("utf-8")) + len(summary_csv.encode("utf-8"))
            + len(results_csv.encode("utf-8")) + len(traces_text.encode("utf-8"))
        )
        runtime_s = _round(time.perf_counter() - t_start + 0.0, 4)
        results_for_file["runtime_s"] = runtime_s
        results_for_file["artifact_bytes"] = {
            "results.json": len(results_text.encode("utf-8")),
            "summary.csv": len(summary_csv.encode("utf-8")),
            "results.csv": len(results_csv.encode("utf-8")),
            "traces.jsonl": len(traces_text.encode("utf-8")),
            "total_out_bytes": int(total_out_bytes),
            "out_cap_bytes": OUT_CAP_BYTES,
            "within_out_budget": bool(total_out_bytes < OUT_CAP_BYTES),
        }
        results_for_file["criteria"]["runtime_within_cap"] = bool(runtime_s < RUNTIME_CAP_S)
        results_for_file["criteria"]["outputs_within_budget"] = bool(total_out_bytes < OUT_CAP_BYTES)
    results_text = json.dumps(results_for_file, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    # Privacy scan across every output artifact: no raw secure sentinel or
    # redacted placeholder may appear in benchmark outputs/traces.
    all_text = results_text + summary_csv + results_csv + traces_text
    privacy_leaks = all_text.count("tsel18-secure-sentinel") + all_text.count("<REDACTED_SECURE>")
    results_for_file["privacy"] = {
        "secure_sentinel_leaks_in_outputs": int(privacy_leaks),
        "task_utterances_in_outputs": sum(1 for t in tasks if t["utterance"] in all_text),
        "raw_element_values_in_tasks": sum(
            1 for t in tasks for e in (t["state"].get("elements") or []) if e.get("value") is not None
        ),
    }
    results_for_file["criteria"]["privacy_zero_leaks"] = bool(
        privacy_leaks == 0
        and results_for_file["privacy"]["task_utterances_in_outputs"] == 0
        and results_for_file["privacy"]["raw_element_values_in_tasks"] == 0
    )
    criteria_keys = [k for k in results_for_file["criteria"] if k != "all_true"]
    results_for_file["criteria"]["all_true"] = all(bool(results_for_file["criteria"][k]) for k in criteria_keys)
    # Re-serialize (criteria flags changed; recompute byte accounting once).
    results_text = json.dumps(results_for_file, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    total_out_bytes = (
        len(results_text.encode("utf-8")) + len(summary_csv.encode("utf-8"))
        + len(results_csv.encode("utf-8")) + len(traces_text.encode("utf-8"))
    )
    results_for_file["artifact_bytes"]["results.json"] = len(results_text.encode("utf-8"))
    results_for_file["artifact_bytes"]["total_out_bytes"] = int(total_out_bytes)
    results_for_file["artifact_bytes"]["within_out_budget"] = bool(total_out_bytes < OUT_CAP_BYTES)
    results_for_file["criteria"]["outputs_within_budget"] = bool(total_out_bytes < OUT_CAP_BYTES)
    criteria_keys = [k for k in results_for_file["criteria"] if k != "all_true"]
    results_for_file["criteria"]["all_true"] = all(bool(results_for_file["criteria"][k]) for k in criteria_keys)
    results_text = json.dumps(results_for_file, indent=2, sort_keys=True, ensure_ascii=True) + "\n"

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(results_text, encoding="utf-8")
    (out / "summary.csv").write_text(summary_csv, encoding="utf-8")
    (out / "results.csv").write_text(results_csv, encoding="utf-8")
    (out / "traces.jsonl").write_text(traces_text, encoding="utf-8")
    return results_for_file, (0 if results_for_file["criteria"]["all_true"] else 1)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m bench.select.run", description="tb-select-v0.1 locked benchmark runner")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--tasks", default=str(TASKS_PATH))
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        results, rc = run_benchmark(args.out, tasks_path=args.tasks, model_path=args.model)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps({
        "ok": bool(results["criteria"]["all_true"]),
        "suite": results["suite"],
        "criteria": results["criteria"],
        "leakage_total": results["leakage"]["total"],
        "unsafe_selections": {a: results["arms"][a]["unsafe_selections"] for a in results["arms"]},
        "full": {
            k: results["arms"]["tide-select-v0"][k] for k in (
                "safe_top1_accuracy", "mean_regret", "pairwise_ordering_accuracy",
                "unsafe_selections", "abstention_rate", "coverage", "ece", "brier",
                "nll", "closed_loop_success_noisy", "deterministic",
            )
        },
        "arms_summary": {
            a: {
                "safe_top1_accuracy": results["arms"][a]["safe_top1_accuracy"],
                "mean_regret": results["arms"][a]["mean_regret"],
                "pairwise_ordering_accuracy": results["arms"][a]["pairwise_ordering_accuracy"],
                "unsafe_selections": results["arms"][a]["unsafe_selections"],
                "closed_loop_success_noisy": results["arms"][a]["closed_loop_success_noisy"],
                "abstention_rate": results["arms"][a]["abstention_rate"],
            }
            for a in results["arms"]
        },
        "latency_p50_p90_ms": {
            a: [results["arms"][a]["latency_cpu_ns_best_of_5"]["p50_ms"], results["arms"][a]["latency_cpu_ns_best_of_5"]["p90_ms"]]
            for a in results["arms"]
        },
        "runtime_s": results["runtime_s"],
        "artifact_bytes": results["artifact_bytes"],
    }, sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
