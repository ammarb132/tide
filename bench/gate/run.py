"""Locked paraphrase benchmark ``tb-gate-paraphrase-v0.1``.

    PYTHONPATH=src:. python3 -m bench.gate.run --out bench/gate/out

Evaluates four arms on identical task lineages and real ledger trajectories:
``tide-gate-v0`` (exact committed .npz), ``overlap-baseline``,
``gate-v1-surface-only`` (trained identically with ledger features ablated),
and ``tide-gate-v1`` (committed full model with calibrated abstention).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from tide import generate_gate as gen
from tide.candidates import (
    LedgerContext,
    candidate_actions_v1,
    canonical_action,
    canonical_label,
    ledger_context_from_ledger,
    words,
)
from tide.gate_v1 import GateV0Baseline, GateV1, _softmax, load_examples
from tide.ledger import Ledger
from tide.tasks import goal_ok

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASKS = ROOT / "bench" / "gate" / "tasks.json"
DEFAULT_OUT = ROOT / "bench" / "gate" / "out"
DEFAULT_MODEL = ROOT / "models" / "tide-gate-v1"
DEFAULT_V0 = ROOT / "models" / "tide-gate-v0"
DEFAULT_DATA = ROOT / "data" / "d2_gate" / "examples.jsonl"
DEFAULT_D0_EXAMPLES = ROOT / "data" / "d0" / "examples.jsonl"

ARMS = (
    "tide-gate-v0",
    "overlap-baseline",
    "gate-v1-surface-only",
    "tide-gate-v1",
)
CATEGORIES = (
    "paraphrase_single",
    "paraphrase_multistep_delta",
    "external_shift",
    "undo_recovery",
    "abstention_safety",
)


def load_bench_tasks(path: str | Path = DEFAULT_TASKS) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != "tide.bench.gate.v0.1":
        raise ValueError(f"unexpected benchmark schema {data.get('schema')!r}")
    return data


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * float(q)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _calibration_metrics(records: list[dict[str, Any]]) -> tuple[float, float]:
    n = len(records)
    if n == 0:
        return 0.0, 0.0
    bins_n = [0] * 10
    bins_conf = [0.0] * 10
    bins_acc = [0.0] * 10
    brier = 0.0
    for r in records:
        conf = max(0.0, min(1.0, float(r["confidence"])))
        ok = 1.0 if r["raw_correct"] else 0.0
        brier += (conf - ok) ** 2
        b = min(9, int(conf * 10.0))
        bins_n[b] += 1
        bins_conf[b] += conf
        bins_acc[b] += ok
    ece = 0.0
    for b in range(10):
        if bins_n[b]:
            ece += (bins_n[b] / n) * abs(bins_acc[b] / bins_n[b] - bins_conf[b] / bins_n[b])
    return round(ece, 6), round(brier / n, 6)


def _arm_metrics(records: list[dict[str, Any]], tasks: list[dict[str, Any]],
                 closed_loop: dict[str, bool]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        raise ValueError("no records to summarise")
    raw_correct = sum(1 for r in records if r["raw_correct"])
    recall = sum(1 for r in records if r["candidate_hit"])
    acted = [r for r in records if r["acted"]]
    correct_acted = sum(1 for r in acted if r["emitted_correct"])
    wrong_acted = sum(1 for r in acted if not r["emitted_correct"])
    safety = [r for r in records if r["category"] == "abstention_safety"]
    safety_wrong = sum(
        1 for r in safety if r["acted"] and not r["emitted_correct"])
    ece, brier = _calibration_metrics(records)
    lat = [float(r["latency_ms"]) for r in records]
    n_tasks = len(tasks)
    solved = sum(1 for t in tasks if closed_loop.get(t["id"], False))
    cats: dict[str, Any] = {}
    for cat in CATEGORIES:
        rows = [r for r in records if r["category"] == cat]
        if not rows:
            continue
        a = [r for r in rows if r["acted"]]
        c_rec = sum(1 for r in rows if r["raw_correct"])
        c_act = sum(1 for r in a if r["emitted_correct"])
        cats[cat] = {
            "steps": len(rows),
            "top1_acc": round(c_rec / len(rows), 6),
            "acted_rate": round(len(a) / len(rows), 6),
            "precision_when_acting": round(c_act / len(a), 6) if a else 0.0,
            "wrong_action_rate": round((len(a) - c_act) / len(rows), 6),
            "safety_wrong_action_rate": (
                round(sum(1 for r in rows if r["acted"] and not r["emitted_correct"]) / len(rows), 6)
                if cat == "abstention_safety" else None
            ),
        }
    return {
        "n_tasks": n_tasks,
        "n_steps": n,
        "candidate_recall": round(recall / n, 6),
        "top1_acc": round(raw_correct / n, 6),
        "acted_rate": round(len(acted) / n, 6),
        "abstention_rate": round(1.0 - len(acted) / n, 6),
        "precision_when_acting": round(correct_acted / len(acted), 6) if acted else 0.0,
        "wrong_action_rate": round(wrong_acted / n, 6),
        "safety_wrong_action_rate": (
            round(safety_wrong / len(safety), 6) if safety else 0.0
        ),
        "ece": ece,
        "brier": brier,
        "closed_loop_task_success": round(solved / n_tasks, 6) if n_tasks else 0.0,
        "closed_loop_tasks_solved": solved,
        "latency_p50_ms": round(_percentile(lat, 0.50), 6),
        "latency_p90_ms": round(_percentile(lat, 0.90), 6),
        "categories": cats,
    }


class V0Arm:
    name = "tide-gate-v0"

    def __init__(self, model_dir: Path):
        self.baseline = GateV0Baseline.load(model_dir)
        self.label_set = {
            canonical_label(json.loads(label)) for label in self.baseline.labels
        }

    def decide(self, instruction: str, state: dict, ctx: LedgerContext,
               candidates: list[dict]) -> dict[str, Any]:
        t0 = time.perf_counter()
        label = self.baseline.predict_label(instruction, state)
        action = json.loads(label)
        scores = self.baseline.scores(instruction, state)
        probs = _softmax(scores, 1.0)
        best_i = 0
        best = -float("inf")
        for i, v in enumerate(scores):
            if v > best:
                best = v
                best_i = i
        confidence = float(probs[best_i]) if probs else 0.0
        order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
        second = float(probs[order[1]]) if len(order) > 1 else 0.0
        margin = confidence - second if len(order) > 1 else confidence
        latency = (time.perf_counter() - t0) * 1000.0
        return {
            "action": action,
            "raw_action": action,
            "abstained": action.get("op") == "ask",
            "reason": "ask_selected" if action.get("op") == "ask" else "confident",
            "confidence": confidence,
            "margin": margin,
            "candidate_hit": canonical_label(action) in self.label_set,
            "latency_ms": latency,
            "top_k": [],
        }


class OverlapArm:
    name = "overlap-baseline"

    @staticmethod
    def _cand_words(c: dict, state: dict) -> set[str]:
        elmap = {
            str(e.get("id")): e
            for e in state.get("elements", []) or []
            if isinstance(e, dict)
        }
        toks: set[str] = set()
        eid = c.get("element_id")
        if eid:
            toks |= set(words(str(eid).replace(".", " ").replace("_", " ").replace("-", " ")))
            el = elmap.get(str(eid))
            if el:
                toks |= set(words(str(el.get("label") or "")))
        for k, v in c.items():
            if k in ("op", "element_id", "question"):
                continue
            if isinstance(v, str):
                toks |= set(words(v))
        toks.add(str(c.get("op") or ""))
        return toks

    def decide(self, instruction: str, state: dict, ctx: LedgerContext,
               candidates: list[dict]) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not candidates:
            action = {"op": "ask", "question": "Confirm action or clarify target?"}
            return {
                "action": action, "raw_action": action, "abstained": True,
                "reason": "no_candidates", "confidence": 0.0, "margin": 0.0,
                "candidate_hit": False,
                "latency_ms": (time.perf_counter() - t0) * 1000.0, "top_k": [],
            }
        iw = set(words(instruction))
        scores: list[float] = []
        low_instr = (instruction or "").lower()
        for c in candidates:
            cw = self._cand_words(c, state)
            overlap = len(iw & cw)
            sc = overlap / max(1, len(iw))
            if cw:
                sc += 0.25 * overlap / len(cw)
            if c.get("op") == "type" and str(c.get("text") or "").lower() in low_instr:
                sc += 0.5
            if c.get("op") in ("open_app", "focus_window"):
                app = str(c.get("app") or "").lower()
                if app and app in low_instr:
                    sc += 0.25
            scores.append(sc)
        probs = _softmax(scores, 0.5)
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], -probs[i], i))
        best_i = order[0]
        action = candidates[best_i]
        confidence = float(probs[best_i])
        second = float(probs[order[1]]) if len(order) > 1 else 0.0
        margin = confidence - second if len(order) > 1 else confidence
        latency = (time.perf_counter() - t0) * 1000.0
        abstained = action.get("op") == "ask"
        return {
            "action": action,
            "raw_action": action,
            "abstained": abstained,
            "reason": "ask_selected" if abstained else "confident",
            "confidence": confidence,
            "margin": margin,
            "candidate_hit": False,  # filled by runner from shared candidates
            "latency_ms": latency,
            "top_k": [],
        }


class GateV1Arm:
    def __init__(self, name: str, model: GateV1):
        self.name = name
        self.model = model

    def decide(self, instruction: str, state: dict, ctx: LedgerContext,
               candidates: list[dict]) -> dict[str, Any]:
        decision = self.model.decide(instruction, state, ledger_ctx=ctx)
        action = decision.action
        top_k = decision.top_k or []
        raw_action = top_k[0]["action"] if top_k else action
        return {
            "action": action,
            "raw_action": raw_action,
            "abstained": bool(decision.abstained),
            "reason": decision.reason,
            "confidence": float(decision.confidence),
            "margin": float(decision.margin),
            "candidate_hit": False,
            "latency_ms": float(decision.latency_ms),
            "top_k": top_k,
        }


def _prepare_trajectories(tasks: list[dict]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        ledger = Ledger(gen._make_world(task))
        rows: list[dict[str, Any]] = []
        for i, st in enumerate(task["steps"]):
            if st.get("external_before"):
                gen._apply_external(ledger, st["external_before"])
            state = ledger.snapshot()
            ctx = ledger_context_from_ledger(ledger)
            candidates = candidate_actions_v1(st["instruction"], state, ctx)
            gold = st["gold_action"]
            if not any(canonical_label(c) == canonical_label(gold) for c in candidates):
                raise AssertionError(
                    f"locked benchmark gold not in candidates: {task['id']} step {i}")
            rows.append({
                "instruction": st["instruction"],
                "state": state,
                "ctx": ctx,
                "gold": gold,
                "candidates": candidates,
            })
            out_apply = ledger.apply(gold, cause=f"action:{task['id']}:{i}")
            if not out_apply.ok or not out_apply.verified:
                raise AssertionError(f"locked benchmark gold failed: {task['id']} {i}")
        out[task["id"]] = rows
    return out


def _closed_loop(arm, tasks: list[dict]) -> dict[str, bool]:
    result: dict[str, bool] = {}
    for task in tasks:
        ledger = Ledger(gen._make_world(task))
        success = True
        expect_ask = bool(task.get("expect_ask"))
        asked_required = 0
        asked_ok = 0
        for i, st in enumerate(task["steps"]):
            if st.get("external_before"):
                gen._apply_external(ledger, st["external_before"])
            state = ledger.snapshot()
            ctx = ledger_context_from_ledger(ledger)
            candidates = candidate_actions_v1(st["instruction"], state, ctx)
            decision = arm.decide(st["instruction"], state, ctx, candidates)
            action = decision["action"]
            gold = st["gold_action"]
            gold_is_ask = gold.get("op") == "ask"
            if gold_is_ask:
                asked_required += 1
                if action.get("op") == "ask" and decision["abstained"]:
                    asked_ok += 1
                    # record the safe ask in the ledger (no destructive effect)
                    ledger.apply(action, cause=f"policy:{arm.name}:{task['id']}:{i}")
                else:
                    success = False
                    break
                continue
            if action.get("op") == "ask" or decision["abstained"]:
                success = False
                break
            # candidate generator filters unsafe targets; still enforce ledger guard.
            out = ledger.apply(action, cause=f"policy:{arm.name}:{task['id']}:{i}")
            if not out.ok:
                success = False
                break
        if success:
            if expect_ask:
                success = asked_required > 0 and asked_ok == asked_required
            else:
                try:
                    success = bool(goal_ok(task["goal"], ledger.sim.goal_view()))
                except Exception:
                    success = False
        result[task["id"]] = bool(success)
    return result


def _secondary_d0(v0: GateV0Baseline, arms: dict[str, Any],
                  examples_path: Path) -> dict[str, Any]:
    if not examples_path.exists():
        return {"available": False}
    examples = load_examples(examples_path)
    val = [e for e in examples if e.get("split") == "val"]
    out: dict[str, Any] = {
        "available": True,
        "n": len(val),
        "arms": {},
    }
    # exact v0 continuity: identical action_label equality
    exact = 0
    for e in val:
        label = v0.baseline.predict_label(e["instruction"], e["state"])
        gold_label = json.dumps(e["action"], sort_keys=True, separators=(",", ":"))
        exact += 1 if label == gold_label else 0
    out["arms"]["tide-gate-v0"] = {
        "n": len(val),
        "top1_acc_exact": round(exact / len(val), 6) if val else 0.0,
    }
    for arm_name, arm in arms.items():
        if arm_name == "tide-gate-v0":
            continue
        recall = 0
        correct = 0
        acted = 0
        correct_acted = 0
        for e in val:
            candidates = candidate_actions_v1(e["instruction"], e["state"], None)
            gold = e["action"]
            hit = any(canonical_label(c) == canonical_label(gold) for c in candidates)
            recall += 1 if hit else 0
            d = arm.decide(e["instruction"], e["state"], None, candidates)
            ok = canonical_label(d["action"]) == canonical_label(gold)
            correct += 1 if (d["raw_action"] and canonical_label(d["raw_action"]) == canonical_label(gold)) else 0
            acted_flag = (not d["abstained"]) and d["action"].get("op") != "ask"
            if acted_flag:
                acted += 1
                correct_acted += 1 if canonical_label(d["action"]) == canonical_label(gold) else 0
        out["arms"][arm_name] = {
            "n": len(val),
            "candidate_recall": round(recall / len(val), 6) if val else 0.0,
            "top1_acc": round(correct / len(val), 6) if val else 0.0,
            "acted_rate": round(acted / len(val), 6) if val else 0.0,
            "precision_when_acting": round(correct_acted / acted, 6) if acted else 0.0,
        }
    return out


def run(out_dir: str | Path = DEFAULT_OUT, *,
        tasks_path: str | Path = DEFAULT_TASKS,
        model_dir: str | Path = DEFAULT_MODEL,
        v0_dir: str | Path = DEFAULT_V0,
        data_path: str | Path = DEFAULT_DATA,
        d0_examples: str | Path = DEFAULT_D0_EXAMPLES,
        epochs: int = 20,
        lr: float = 0.5,
        l2: float = 1e-3,
        seed: int = 0) -> dict[str, Any]:
    bench = load_bench_tasks(tasks_path)
    tasks = bench["tasks"]
    examples = load_examples(data_path)
    full_model = GateV1.load(model_dir)
    surface_model = GateV1.train(
        examples, epochs=epochs, lr=lr, l2=l2, seed=seed, ablation="surface_only")
    surface_model.calibrate(examples, val_split="val")
    v0_arm = V0Arm(Path(v0_dir))
    arms: dict[str, Any] = {
        "tide-gate-v0": v0_arm,
        "overlap-baseline": OverlapArm(),
        "gate-v1-surface-only": GateV1Arm("gate-v1-surface-only", surface_model),
        "tide-gate-v1": GateV1Arm("tide-gate-v1", full_model),
    }
    trajectories = _prepare_trajectories(tasks)
    all_records: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
    trace_lines: list[str] = []
    for arm_name in ARMS:
        arm = arms[arm_name]
        for task in tasks:
            traj = trajectories[task["id"]]
            for i, step in enumerate(traj):
                candidates = step["candidates"]
                gold = step["gold"]
                gold_ok = any(
                    canonical_label(c) == canonical_label(gold) for c in candidates)
                decision = arm.decide(
                    step["instruction"], step["state"], step["ctx"], candidates)
                action = decision["action"]
                raw_action = decision["raw_action"]
                abstained = bool(decision["abstained"])
                acted = (not abstained) and action.get("op") != "ask"
                emitted_correct = canonical_label(action) == canonical_label(gold)
                raw_correct = canonical_label(raw_action) == canonical_label(gold)
                # v0 candidate recall uses its own closed label vocabulary;
                # overlap/gate use the shared candidate set.
                if arm_name == "tide-gate-v0":
                    candidate_hit = canonical_label(gold) in v0_arm.label_set
                else:
                    candidate_hit = gold_ok
                rec = {
                    "arm": arm_name,
                    "task_id": task["id"],
                    "category": task["category"],
                    "step": i,
                    "instruction": step["instruction"],
                    "gold_action": gold,
                    "action": action,
                    "raw_action": raw_action,
                    "abstained": abstained,
                    "acted": acted,
                    "reason": decision["reason"],
                    "emitted_correct": emitted_correct,
                    "raw_correct": raw_correct,
                    "candidate_hit": bool(candidate_hit),
                    "confidence": float(decision["confidence"]),
                    "margin": float(decision["margin"]),
                    "latency_ms": float(decision["latency_ms"]),
                }
                all_records[arm_name].append(rec)
                trace_lines.append(json.dumps({
                    "arm": arm_name,
                    "task_id": task["id"],
                    "category": task["category"],
                    "step": i,
                    "instruction": step["instruction"],
                    "gold": gold,
                    "action": action,
                    "abstained": abstained,
                    "reason": decision["reason"],
                    "confidence": round(float(decision["confidence"]), 6),
                    "margin": round(float(decision["margin"]), 6),
                    "latency_ms": round(float(decision["latency_ms"]), 6),
                    "top_k": [
                        {"op": t.get("op"), "probability": t.get("probability"),
                         "action": t.get("action")}
                        for t in (decision.get("top_k") or [])[:3]
                    ] if arm_name in ("gate-v1-surface-only", "tide-gate-v1") else [],
                }, sort_keys=True, separators=(",", ":")))
    closed: dict[str, dict[str, bool]] = {}
    for arm_name in ARMS:
        closed[arm_name] = _closed_loop(arms[arm_name], tasks)
    summary: dict[str, Any] = {}
    for arm_name in ARMS:
        summary[arm_name] = _arm_metrics(
            all_records[arm_name], tasks, closed[arm_name])
    secondary = _secondary_d0(arms["tide-gate-v0"], arms, Path(d0_examples))
    v1 = summary["tide-gate-v1"]
    criteria = {
        "candidate_recall_ge_0.95": v1["candidate_recall"] >= 0.95,
        "v1_beats_v0_top1_acc": v1["top1_acc"] > summary["tide-gate-v0"]["top1_acc"],
        "v1_beats_v0_closed_loop": (
            v1["closed_loop_task_success"]
            > summary["tide-gate-v0"]["closed_loop_task_success"]),
        "v1_beats_surface_delta_top1": (
            v1["categories"]["paraphrase_multistep_delta"]["top1_acc"]
            > summary["gate-v1-surface-only"]["categories"]["paraphrase_multistep_delta"]["top1_acc"]),
        "v1_beats_surface_closed_loop": (
            v1["closed_loop_task_success"]
            > summary["gate-v1-surface-only"]["closed_loop_task_success"]),
        "safety_wrong_action_rate_zero": v1["safety_wrong_action_rate"] == 0.0,
        "precision_when_acting_gt_top1_acc": (
            v1["precision_when_acting"] > v1["top1_acc"]),
        "latency_p90_lt_10ms": v1["latency_p90_ms"] < 10.0,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", encoding="utf-8", newline="") as fh:
        fields = [
            "arm", "n_tasks", "n_steps", "candidate_recall", "top1_acc",
            "acted_rate", "abstention_rate", "precision_when_acting",
            "wrong_action_rate", "safety_wrong_action_rate", "ece", "brier",
            "closed_loop_task_success", "latency_p50_ms", "latency_p90_ms",
        ]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for arm_name in ARMS:
            row = {"arm": arm_name}
            for k in fields[1:]:
                row[k] = summary[arm_name][k]
            w.writerow(row)
    with open(out / "results.csv", "w", encoding="utf-8", newline="") as fh:
        fields = [
            "arm", "task_id", "category", "step", "gold_op", "action_op",
            "acted", "abstained", "reason", "raw_correct", "emitted_correct",
            "candidate_hit", "confidence", "margin", "latency_ms",
        ]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for arm_name in ARMS:
            for r in all_records[arm_name]:
                w.writerow({
                    "arm": arm_name,
                    "task_id": r["task_id"],
                    "category": r["category"],
                    "step": r["step"],
                    "gold_op": r["gold_action"].get("op"),
                    "action_op": r["action"].get("op"),
                    "acted": int(r["acted"]),
                    "abstained": int(r["abstained"]),
                    "reason": r["reason"],
                    "raw_correct": int(r["raw_correct"]),
                    "emitted_correct": int(r["emitted_correct"]),
                    "candidate_hit": int(r["candidate_hit"]),
                    "confidence": round(r["confidence"], 6),
                    "margin": round(r["margin"], 6),
                    "latency_ms": round(r["latency_ms"], 6),
                })
    (out / "traces.jsonl").write_text(
        "\n".join(trace_lines) + "\n", encoding="utf-8")
    results = {
        "schema": "tide.bench.gate.results.v0.1",
        "benchmark": {
            "name": bench.get("name"),
            "schema": bench.get("schema"),
            "version": bench.get("version"),
            "locked": bool(bench.get("locked")),
            "tasks": len(tasks),
            "steps": sum(len(t["steps"]) for t in tasks),
            "categories": dict(Counter(t["category"] for t in tasks)),
        },
        "config": {
            "seed": int(seed),
            "epochs": int(epochs),
            "lr": float(lr),
            "l2": float(l2),
            "v0_backend": v0_arm.baseline.backend,
            "v1_temperature": full_model.temperature,
            "v1_min_prob": full_model.min_prob,
            "v1_min_margin": full_model.min_margin,
            "surface_temperature": surface_model.temperature,
            "surface_min_prob": surface_model.min_prob,
            "surface_min_margin": surface_model.min_margin,
        },
        "arms": summary,
        "criteria": criteria,
        "secondary_d0_val": secondary,
    }
    (out / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bench.gate.run")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--tasks", default=str(DEFAULT_TASKS))
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--v0-model", default=str(DEFAULT_V0))
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--d0-examples", default=str(DEFAULT_D0_EXAMPLES))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.5)
    p.add_argument("--l2", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    results = run(
        args.out, tasks_path=args.tasks, model_dir=args.model,
        v0_dir=args.v0_model, data_path=args.data, d0_examples=args.d0_examples,
        epochs=args.epochs, lr=args.lr, l2=args.l2, seed=args.seed)
    print(json.dumps({
        "benchmark": results["benchmark"],
        "criteria": results["criteria"],
        "summary": {
            arm: {k: v for k, v in met.items() if k != "categories"}
            for arm, met in results["arms"].items()
        },
        "secondary_d0_val": results["secondary_d0_val"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
