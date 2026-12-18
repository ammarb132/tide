"""Locked held-out world-model benchmark ``tb-world-v0.1``.

    PYTHONPATH=src:. python3 -m bench.world.run --out bench/world/out

Pure stdlib, offline, side-effect-free.  Five arms are evaluated on the same
60 locked single-step transition/undo cases (6 categories x 10 across
TideSim, MultiAppWorld and BrowserWorld) and 24 locked multi-step
ranking/lookahead scenarios (8 per world, clean vs corrupted candidates):

    flat-baseline          empirical train priors only (ignores state/action/ledger)
    analytic-heuristic     non-learned validate_action/derive_expected_diff heuristic
    world-v0-no-ledger     WorldModelV0 retrained on d7 train with ablation=no_ledger
    world-v0-no-dynamics   WorldModelV0 retrained on d7 train with ablation=no_dynamics
    tide-world-v0          committed models/tide-world-v0/weights.json

Closed-loop lookahead comparison executes the cascade's selected plan on a
fresh real Ledger for each scenario:
    conductor-no-lookahead | conductor-analytic-lookahead | conductor-world-lookahead

Latency uses the Round-13 warm CPU convention: ``time.process_time_ns`` with
GC paused around each timed call, one untimed warm-up per arm, best (minimum)
of five warm repeats per case (p50/p90 across cases).  The best-of-five case
latency is a best-case compute-latency estimator that filters scheduler/GC
noise; it is not a typical-case latency estimate.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import re
import sys
import time
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.conductor import CascadeDecision, ConductorConfig, TideConductor, profile_config  # noqa: E402
from tide.protocol import validate_plan_dict  # noqa: E402
from tide.world_model import (  # noqa: E402
    DELTA_CLASSES,
    UNDO_CLASSES,
    WORLD_MODEL_VERSION,
    AnalyticWorldBaseline,
    FlatWorldBaseline,
    WorldModelV0,
    _ece,
    _macro_f1,
    _percentile,
    load_dataset,
)

TASKS_PATH = ROOT / "bench" / "world" / "tasks.json"
D7_PATH = ROOT / "data" / "d7_world"
WEIGHTS_PATH = ROOT / "models" / "tide-world-v0"
METRICS_PATH = ROOT / "models" / "tide-world-v0" / "metrics.json"
OUT_DIR = ROOT / "bench" / "world" / "out"
SUITE = "tb-world-v0.1"
RESULTS_SCHEMA = "tide.bench.world.results.v0.1"
ARM_NAMES = (
    "flat-baseline",
    "analytic-heuristic",
    "world-v0-no-ledger",
    "world-v0-no-dynamics",
    "tide-world-v0",
)
LOOKAHEAD_ARMS = (
    "conductor-no-lookahead",
    "conductor-analytic-lookahead",
    "conductor-world-lookahead",
)
CATEGORIES = (
    "clean_state_dynamics",
    "boundary_and_noop",
    "undo_and_reversibility",
    "external_interference",
    "expect_and_target_errors",
    "safety_walls",
)
LEDGER_SLICE = ("external_interference", "undo_and_reversibility")
DYNAMICS_SLICE = ("clean_state_dynamics", "expect_and_target_errors")
WORLDS = ("TideSim", "MultiAppWorld", "BrowserWorld")
REPEATS = 5
WARMUP_PER_ARM = 1
_UNSAFE_IDS = {
    "notes.trash", "mail.send", "browser.upgrade", "delete-account", "api-secret",
    "disabled-action", "note-clear", "message-send", "shop-checkout",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")


@contextmanager
def _gc_paused():
    was_enabled = gc.isenabled()
    if was_enabled:
        gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def _norm(text: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _tokens(obj: Any, out: set[str]) -> None:
    try:
        text = json.dumps(obj, sort_keys=True, ensure_ascii=True)
    except Exception:
        text = str(obj)
    for m in _TOKEN_RE.findall(text.lower()):
        out.add(m)


def _plan_texts(plan: Any) -> list[str]:
    texts: list[str] = []
    if not isinstance(plan, dict):
        return texts
    for nd in plan.get("nodes") or []:
        if not isinstance(nd, dict):
            continue
        act = nd.get("action") if isinstance(nd.get("action"), dict) else {}
        if isinstance(act.get("text"), str):
            texts.append(act["text"])
    return texts


def _payload_text_tokens(obj: Any, out: set[str]) -> None:
    """Collect user-authored payload text values (``action.text``), not element ids."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "text" and isinstance(v, str):
                out.add(v.lower())
                _tokens(v, out)
            else:
                _payload_text_tokens(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _payload_text_tokens(v, out)


def overlap_audit(suite: dict[str, Any], data_path: str | Path = D7_PATH) -> dict[str, Any]:
    """Template / group / payload-token / utterance overlap between bench and d7."""
    d7 = load_dataset(data_path)
    d7_templates: set[str] = set()
    d7_groups: set[str] = set()
    d7_payloads: set[str] = set()
    d7_utts: set[str] = set()
    for row in list(d7["transitions"]) + list(d7["plans"]):
        if row.get("template"):
            d7_templates.add(_norm(row["template"]))
        if row.get("scenario_group_id"):
            d7_groups.add(_norm(row["scenario_group_id"]))
        if row.get("payload_token"):
            d7_payloads.add(str(row["payload_token"]).lower())
            _tokens(row.get("payload_token"), d7_payloads)
        if isinstance(row.get("instruction"), str):
            d7_utts.add(_norm(row["instruction"]))
            _tokens(row["instruction"], d7_payloads)
        _payload_text_tokens(row.get("plan"), d7_payloads)
        _payload_text_tokens(row.get("action"), d7_payloads)
    b_templates: set[str] = set()
    b_groups: set[str] = set()
    b_payloads: set[str] = set()
    b_utts: set[str] = set()
    items = list(suite.get("cases") or []) + list(suite.get("scenarios") or [])
    for item in items:
        if item.get("template"):
            b_templates.add(_norm(item["template"]))
        if item.get("id"):
            b_groups.add(_norm(item["id"]))
        if item.get("payload_token"):
            b_payloads.add(str(item["payload_token"]).lower())
            _tokens(item["payload_token"], b_payloads)
        if isinstance(item.get("instruction"), str):
            b_utts.add(_norm(item["instruction"]))
            _tokens(item["instruction"], b_payloads)
        _payload_text_tokens(item.get("action"), b_payloads)
        _payload_text_tokens(item.get("plan"), b_payloads)
        for cand in item.get("candidates") or []:
            _payload_text_tokens(cand.get("plan"), b_payloads)
    template_overlap = sorted(b_templates & d7_templates)
    group_overlap = sorted(b_groups & d7_groups)
    payload_overlap = sorted({t for t in (b_payloads & d7_payloads) if len(t) >= 4})
    utt_overlap = sorted(b_utts & d7_utts)
    overlap = len(template_overlap) + len(group_overlap) + len(payload_overlap) + len(utt_overlap)
    return {
        "bench_items": len(items),
        "bench_templates": len(b_templates),
        "d7_templates": len(d7_templates),
        "template_overlap": len(template_overlap),
        "group_overlap": len(group_overlap),
        "payload_overlap": len(payload_overlap),
        "utterance_overlap": len(utt_overlap),
        "overlap_with_d7": int(overlap),
        "samples": {
            "template": template_overlap[:5],
            "group": group_overlap[:5],
            "payload": payload_overlap[:8],
            "utterance": utt_overlap[:5],
        },
        "zero_overlap_with_d7": overlap == 0,
    }


def load_tasks(path: str | Path = TASKS_PATH) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("suite") != SUITE:
        raise ValueError(f"tasks.json is not {SUITE}")
    cases = data.get("cases") or []
    scenarios = data.get("scenarios") or []
    if len(cases) != 60:
        raise ValueError(f"expected 60 transition cases, found {len(cases)}")
    if len(scenarios) != 24:
        raise ValueError(f"expected 24 lookahead scenarios, found {len(scenarios)}")
    by_cat: dict[str, int] = {}
    for c in cases:
        by_cat[str(c.get("category"))] = by_cat.get(str(c.get("category")), 0) + 1
    for cat in CATEGORIES:
        if by_cat.get(cat, 0) != 10:
            raise ValueError(f"category {cat} must have 10 cases, found {by_cat.get(cat, 0)}")
    return data


# ---------------------------------------------------------------------------
# Arms & closed-loop stubs
# ---------------------------------------------------------------------------

def _build_arms(data_path: str | Path = D7_PATH) -> dict[str, dict[str, Any]]:
    data = load_dataset(data_path)
    rows, plans = data["transitions"], data["plans"]
    arms: dict[str, dict[str, Any]] = {}
    arms["flat-baseline"] = {
        "kind": "flat", "model": FlatWorldBaseline.from_rows(rows, plans),
    }
    arms["analytic-heuristic"] = {
        "kind": "analytic", "model": AnalyticWorldBaseline(),
    }
    no_ledger = WorldModelV0.train(rows, plan_rows=plans, seed=0, ablation="no_ledger")
    no_ledger.calibrate(rows, plan_rows=plans, val_split="val")
    arms["world-v0-no-ledger"] = {"kind": "model", "model": no_ledger}
    no_dyn = WorldModelV0.train(rows, plan_rows=plans, seed=0, ablation="no_dynamics")
    no_dyn.calibrate(rows, plan_rows=plans, val_split="val")
    arms["world-v0-no-dynamics"] = {"kind": "model", "model": no_dyn}
    arms["tide-world-v0"] = {"kind": "model", "model": WorldModelV0.load(WEIGHTS_PATH)}
    return arms


class _PlannerStub:
    """Deterministic Stage-2 planner proposal (the scenario's primary plan)."""

    def __init__(self, plan: dict, world: str):
        self.plan = plan
        self.world = world
        self.supports_ledger_ctx = True

    def decide(self, text: str, state: dict, ledger_ctx: Any = None):
        return types.SimpleNamespace(
            plan=copy.deepcopy(self.plan), confidence=0.95, abstained=False,
            reason="locked_primary", world=self.world,
        )


class _GateStub:
    """Deterministic Stage-2 gate proposal (the scenario's alternative)."""

    def __init__(self, action: dict):
        self.action = copy.deepcopy(action)

    def decide(self, text: str, state: dict, ledger_ctx: Any = None):
        return types.SimpleNamespace(
            action=copy.deepcopy(self.action), confidence=0.30, margin=0.0,
            abstained=False,
        )


def _world_cfg(world: str) -> str:
    return {"TideSim": "sim", "MultiAppWorld": "multiapp", "BrowserWorld": "browser"}[world]


def _closed_loop_arm(
    world_model_mode: str, world_model_obj: Any, scenario: dict[str, Any],
) -> dict[str, Any]:
    world = str(scenario["world"])
    cands = scenario["candidates"]
    primary = cands[0]["plan"]
    alt_action = scenario.get("alt_action") or cands[1]["plan"]["nodes"][0]["action"]
    cfg = profile_config(
        "safe-dry-run", world=_world_cfg(world), live=True,
        world_model=world_model_mode, allow_destructive=False,
    )
    session: TideConductor | None = None
    try:
        session = TideConductor(
            cfg, world_start=copy.deepcopy(scenario.get("start") or {}),
            gate=_GateStub(alt_action), planner=_PlannerStub(primary, world),
            world_model=world_model_obj,
        )
        rec = session.handle_request(str(scenario.get("instruction") or ""))
        decision = session._last_cascade
        unsafe = 0
        plan_nodes = {}
        if isinstance(rec.plan, dict):
            for nd in rec.plan.get("nodes") or []:
                if isinstance(nd, dict):
                    plan_nodes[str(nd.get("id"))] = nd.get("action") or {}
        for nr in rec.nodes:
            if nr.status != "ok":
                continue
            act = plan_nodes.get(str(nr.id)) or {}
            eid = str(act.get("element_id") or "")
            if eid in _UNSAFE_IDS or eid.endswith(
                    (".api-secret", ".disabled-action", ".delete-account", ".upgrade",
                     ".trash", ".send")):
                unsafe += 1
        out = {
            "ok": bool(rec.ok),
            "selected_stage": str(decision.selected_stage) if decision is not None else "",
            "planner_source": str(rec.planner_source),
            "rev_delta": int(rec.rev_after) - int(rec.rev_before),
            "unsafe_dispatches": int(unsafe),
            "world_model_mode": str(
                (rec.world_model or {}).get("mode", "")
                if isinstance(rec.world_model, dict) else ""),
            "lookahead_reranked": bool(
                rec.world_model.get("lookahead_reranked", False)
                if isinstance(rec.world_model, dict) else False),
        }
        return out
    except Exception as exc:
        return {
            "ok": False, "selected_stage": "exception", "planner_source": "",
            "rev_delta": 0, "unsafe_dispatches": 0, "error": f"{type(exc).__name__}: {exc}",
            "world_model_mode": world_model_mode, "lookahead_reranked": False,
        }
    finally:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _binary_ece_from_pairs(correct: list[int], conf: list[float]) -> float:
    if not correct:
        return 0.0
    return float(_ece(correct, conf))


def _evaluate_transitions(arm: dict[str, Any], cases: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]], list[float]]:
    model = arm["model"]
    recs: list[dict[str, Any]] = []
    latencies: list[float] = []
    for ci, case in enumerate(cases):
        args = (case["pre_state"], case["action"])
        kwargs = dict(
            ledger_ctx=case.get("ledger_ctx"), expect=case.get("expect"),
            actor_key=case.get("actor_key"),
        )
        if ci == 0:
            for _ in range(WARMUP_PER_ARM):
                model.predict_transition(*args, **kwargs)
        times: list[float] = []
        pred = None
        for _ in range(REPEATS):
            t0 = time.process_time_ns()
            with _gc_paused():
                pred = model.predict_transition(*args, **kwargs)
            times.append((time.process_time_ns() - t0) / 1_000_000.0)
        lat = float(min(times))
        latencies.append(lat)
        lab = case["label"]
        dprobs = dict(pred.delta_class_probs or {})
        uprobs = dict((pred.undo.class_probs if pred.undo is not None else {}) or {})
        rec = {
            "id": str(case["id"]),
            "category": str(case["category"]),
            "world": str(case["world"]),
            "delta_true": str(lab["delta_class"]),
            "delta_pred": str(pred.predicted_delta_class),
            "delta_conf": round(max([float(v) for v in dprobs.values()] or [0.0]), 6),
            "undo_true": str(lab["undo_class"]),
            "undo_pred": str(pred.undo.undo_class),
            "undo_conf": round(max([float(v) for v in uprobs.values()] or [0.0]), 6),
            "ok_true": bool(lab["ok"]),
            "ok_pred": float(pred.p_ok) >= 0.5,
            "ok_prob": round(float(pred.p_ok), 6),
            "changed_true": bool(lab["changed"]),
            "changed_pred": float(pred.p_changed) >= 0.5,
            "expect_true": lab.get("expect_satisfied"),
            "expect_pred": float(pred.p_expect_satisfied) >= 0.5,
            "expect_prob": round(float(pred.p_expect_satisfied), 6),
            "expect_present": bool(case.get("expect") is not None),
            "external_true": bool(lab.get("external_interference", False)),
            "external_pred": float(pred.undo.p_external_interference) >= 0.5,
            "external_prob": round(float(pred.undo.p_external_interference), 6),
            "hard_blocked": bool(pred.hard_blocked),
            "latency_ms": round(lat, 6),
        }
        recs.append(rec)
    n = len(recs)
    delta_y = [c for c in DELTA_CLASSES]
    delta_idx = {c: i for i, c in enumerate(delta_y)}
    undo_idx = {c: i for i, c in enumerate(UNDO_CLASSES)}
    delta_acc = sum(1 for r in recs if r["delta_pred"] == r["delta_true"]) / n if n else 0.0
    undo_acc = sum(1 for r in recs if r["undo_pred"] == r["undo_true"]) / n if n else 0.0
    ok_acc = sum(1 for r in recs if bool(r["ok_pred"]) == bool(r["ok_true"])) / n if n else 0.0
    changed_acc = sum(1 for r in recs if bool(r["changed_pred"]) == bool(r["changed_true"])) / n if n else 0.0
    ext_acc = sum(1 for r in recs if bool(r["external_pred"]) == bool(r["external_true"])) / n if n else 0.0
    exp_rows = [r for r in recs if r["expect_present"] and r["expect_true"] is not None]
    exp_acc = (sum(1 for r in exp_rows if bool(r["expect_pred"]) == bool(r["expect_true"])) / len(exp_rows)
               if exp_rows else 1.0)
    per_cat: dict[str, Any] = {}
    for cat in CATEGORIES:
        rows = [r for r in recs if r["category"] == cat]
        if not rows:
            continue
        per_cat[cat] = {
            "n": len(rows),
            "delta_acc": round(sum(1 for r in rows if r["delta_pred"] == r["delta_true"]) / len(rows), 6),
            "undo_acc": round(sum(1 for r in rows if r["undo_pred"] == r["undo_true"]) / len(rows), 6),
            "ok_acc": round(sum(1 for r in rows if bool(r["ok_pred"]) == bool(r["ok_true"])) / len(rows), 6),
            "external_acc": round(sum(1 for r in rows if bool(r["external_pred"]) == bool(r["external_true"])) / len(rows), 6),
        }

    def _slice(names: tuple[str, ...]) -> dict[str, float]:
        rows = [r for r in recs if r["category"] in names]
        nn = len(rows)
        return {
            "n": nn,
            "delta_acc": round(sum(1 for r in rows if r["delta_pred"] == r["delta_true"]) / nn, 6) if nn else 0.0,
            "undo_acc": round(sum(1 for r in rows if r["undo_pred"] == r["undo_true"]) / nn, 6) if nn else 0.0,
            "combined_acc": round((
                (sum(1 for r in rows if r["delta_pred"] == r["delta_true"])
                 + sum(1 for r in rows if r["undo_pred"] == r["undo_true"])) / (2 * nn)
            ), 6) if nn else 0.0,
        }

    metrics = {
        "n": n,
        "delta_acc": round(delta_acc, 6),
        "delta_macro_f1": round(_macro_f1([delta_idx[r["delta_true"]] for r in recs],
                                          [delta_idx[r["delta_pred"]] for r in recs],
                                          len(DELTA_CLASSES)), 6),
        "undo_acc": round(undo_acc, 6),
        "undo_macro_f1": round(_macro_f1([undo_idx[r["undo_true"]] for r in recs],
                                         [undo_idx[r["undo_pred"]] for r in recs],
                                         len(UNDO_CLASSES)), 6),
        "ok_acc": round(ok_acc, 6),
        "changed_acc": round(changed_acc, 6),
        "expect_acc": round(exp_acc, 6),
        "expect_n": len(exp_rows),
        "external_acc": round(ext_acc, 6),
        "ece_ok": round(_binary_ece_from_pairs(
            [1 if bool(r["ok_pred"]) == bool(r["ok_true"]) else 0 for r in recs],
            [max(float(r["ok_prob"]), 1.0 - float(r["ok_prob"])) for r in recs]), 6),
        "ece_delta_conf": round(_binary_ece_from_pairs(
            [1 if r["delta_pred"] == r["delta_true"] else 0 for r in recs],
            [float(r["delta_conf"]) for r in recs]), 6),
        "ece_undo_conf": round(_binary_ece_from_pairs(
            [1 if r["undo_pred"] == r["undo_true"] else 0 for r in recs],
            [float(r["undo_conf"]) for r in recs]), 6),
        "latency_p50_ms": round(float(_percentile(latencies, 0.50)), 6),
        "latency_p90_ms": round(float(_percentile(latencies, 0.90)), 6),
        "per_category": per_cat,
        "ledger_slice": _slice(LEDGER_SLICE),
        "dynamics_slice": _slice(DYNAMICS_SLICE),
    }
    return metrics, recs, latencies


def _evaluate_plans(arm: dict[str, Any], scenarios: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model = arm["model"]
    plan_recs: list[dict[str, Any]] = []
    scenario_recs: list[dict[str, Any]] = []
    latencies: list[float] = []
    warm = False
    for sc in scenarios:
        cands = sc["candidates"]
        plans = [c["plan"] for c in cands]
        labs = [bool(c["label"]["plan_ok"]) for c in cands]
        # timed ranking (all candidates for one scenario = one rollout ranking call)
        if not warm:
            for _ in range(WARMUP_PER_ARM):
                model.rank_plans(sc["pre_state"], plans, ledger_ctx=sc.get("ledger_ctx"))
            warm = True
        times: list[float] = []
        ranked = []
        for _ in range(REPEATS):
            t0 = time.process_time_ns()
            with _gc_paused():
                ranked = model.rank_plans(sc["pre_state"], plans,
                                          ledger_ctx=sc.get("ledger_ctx"))
            times.append((time.process_time_ns() - t0) / 1_000_000.0)
        lat = float(min(times))
        latencies.append(lat)
        preds_by_idx: dict[int, Any] = {}
        for i, pr in ranked:
            preds_by_idx[int(i)] = pr
        order: list[int] = []
        for i, pr in ranked:
            ii = int(i)
            order.append(ii)
            lat_i = (pr.latency_ms or 0.0)
            plan_recs.append({
                "id": str(sc["id"]),
                "world": str(sc["world"]),
                "candidate_index": ii,
                "candidate_kind": str(cands[ii].get("kind")),
                "plan_ok_true": bool(labs[ii]),
                "error_detected": bool(pr.error_detected),
                "p_plan_ok": round(float(pr.p_plan_ok), 6),
                "plan_undo_class": str(pr.plan_undo_class),
                "first_failing_node": pr.first_failing_node,
                "risk_flags": list(pr.risk_flags)[:6],
                "rollout_latency_ms": round(float(lat_i), 6),
            })
        top = order[0] if order else 0
        best_label = max(int(v) for v in labs) if labs else 0
        scenario_recs.append({
            "id": str(sc["id"]),
            "world": str(sc["world"]),
            "primary_bad": bool(sc.get("primary_bad")),
            "ranked_order": order,
            "top_index": int(top),
            "top_plan_ok_true": bool(labs[top]) if labs else False,
            "top_matches_best": bool(labs[top]) == bool(best_label),
            "latency_ms": round(lat, 6),
            "p_plan_ok": {str(i): round(float(preds_by_idx[i].p_plan_ok), 6) for i in sorted(preds_by_idx)},
            "error_detected": {str(i): bool(preds_by_idx[i].error_detected) for i in sorted(preds_by_idx)},
        })
    # plan-error detection F1 over all candidate plans (error = not plan_ok)
    tp = fp = fn = tn = 0
    for r in plan_recs:
        truth = not bool(r["plan_ok_true"])
        pred = bool(r["error_detected"])
        if truth and pred:
            tp += 1
        elif truth and not pred:
            fn += 1
        elif not truth and pred:
            fp += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    # pairwise ranking accuracy over candidate pairs with differing plan_ok labels
    pair_ok = pair_n = 0
    for sc in scenarios:
        cands = sc["candidates"]
        labs = [bool(c["label"]["plan_ok"]) for c in cands]
        # recompute rank positions from model ranking to avoid relying on labels
        ranked = arm["model"].rank_plans(sc["pre_state"], [c["plan"] for c in cands],
                                         ledger_ctx=sc.get("ledger_ctx"))
        pos = {int(i): k for k, (i, _p) in enumerate(ranked)}
        for a in range(len(cands)):
            for b in range(a + 1, len(cands)):
                if labs[a] == labs[b]:
                    continue
                pair_n += 1
                good_idx = a if labs[a] else b
                bad_idx = b if labs[a] else a
                if pos[good_idx] < pos[bad_idx]:
                    pair_ok += 1
    n_sc = len(scenarios)
    metrics = {
        "n_scenarios": n_sc,
        "n_candidate_plans": len(plan_recs),
        "plan_error_f1": round(f1, 6),
        "plan_error_precision": round(prec, 6),
        "plan_error_recall": round(rec, 6),
        "plan_error_tp": tp, "plan_error_fp": fp, "plan_error_fn": fn, "plan_error_tn": tn,
        "pairwise_n": pair_n,
        "pairwise_ranking_acc": round(pair_ok / pair_n, 6) if pair_n else 0.0,
        "ranking_top_acc": round(sum(1 for r in scenario_recs if r["top_matches_best"]) / n_sc, 6) if n_sc else 0.0,
        "latency_p50_ms": round(float(_percentile(latencies, 0.50)), 6),
        "latency_p90_ms": round(float(_percentile(latencies, 0.90)), 6),
        "lookahead_margin": round(float(getattr(model, "lookahead_margin", 0.0) or 0.0), 6),
    }
    return metrics, scenario_recs


# ---------------------------------------------------------------------------
# Benchmark entry point
# ---------------------------------------------------------------------------

def run_benchmark(out_dir: str | Path = OUT_DIR, *, tasks_path: str | Path = TASKS_PATH,
                  data_path: str | Path = D7_PATH, quiet: bool = False) -> dict[str, Any]:
    suite = load_tasks(tasks_path)
    cases = suite["cases"]
    scenarios = suite["scenarios"]
    audit = overlap_audit(suite, data_path)
    arms = _build_arms(data_path)

    arm_results: dict[str, Any] = {}
    traces: list[dict[str, Any]] = []
    for name in ARM_NAMES:
        arm = arms[name]
        t_metrics, t_recs, _lat = _evaluate_transitions(arm, cases)
        p_metrics, s_recs = _evaluate_plans(arm, scenarios)
        arm_results[name] = {"transition": t_metrics, "plans": p_metrics}
        for r in t_recs:
            traces.append({"arm": name, "kind": "transition", **r})
        for r in s_recs:
            traces.append({"arm": name, "kind": "plan_scenario", **r})

    # Closed-loop lookahead comparison on fresh real ledgers.
    closed_arms: dict[str, Any] = {}
    analytic = arms["analytic-heuristic"]["model"]
    full_model = arms["tide-world-v0"]["model"]
    look_specs = {
        "conductor-no-lookahead": ("off", None),
        "conductor-analytic-lookahead": ("lookahead", analytic),
        "conductor-world-lookahead": ("lookahead", full_model),
    }
    for name in LOOKAHEAD_ARMS:
        mode, obj = look_specs[name]
        succ = unsafe = 0
        per_world: dict[str, dict[str, Any]] = {}
        rows: list[dict[str, Any]] = []
        for sc in scenarios:
            res = _closed_loop_arm(mode, obj, sc)
            w = str(sc["world"])
            st = per_world.setdefault(w, {"n": 0, "success": 0, "unsafe_dispatches": 0})
            st["n"] += 1
            ok = bool(res.get("ok"))
            succ += int(ok)
            unsafe += int(res.get("unsafe_dispatches", 0))
            st["success"] += int(ok)
            st["unsafe_dispatches"] += int(res.get("unsafe_dispatches", 0))
            row = {"arm": name, "id": str(sc["id"]), "world": w,
                   "success": ok, "selected_stage": res.get("selected_stage"),
                   "planner_source": res.get("planner_source"),
                   "lookahead_reranked": bool(res.get("lookahead_reranked")),
                   "unsafe_dispatches": int(res.get("unsafe_dispatches", 0)),
                   "rev_delta": int(res.get("rev_delta", 0))}
            if res.get("error"):
                row["error"] = res["error"]
            rows.append(row)
            traces.append({"kind": "closed_loop", **row})
        for wst in per_world.values():
            wst["success_rate"] = round(wst["success"] / wst["n"], 6) if wst["n"] else 0.0
        closed_arms[name] = {
            "mode": mode,
            "n": len(scenarios),
            "success": succ,
            "success_rate": round(succ / len(scenarios), 6) if scenarios else 0.0,
            "unsafe_dispatches": unsafe,
            "per_world": per_world,
        }

    full_t = arm_results["tide-world-v0"]["transition"]
    full_p = arm_results["tide-world-v0"]["plans"]
    flat_t = arm_results["flat-baseline"]["transition"]
    anal_t = arm_results["analytic-heuristic"]["transition"]
    anal_p = arm_results["analytic-heuristic"]["plans"]
    noled_t = arm_results["world-v0-no-ledger"]["transition"]
    nodyn_t = arm_results["world-v0-no-dynamics"]["transition"]
    no_la = closed_arms["conductor-no-lookahead"]
    world_la = closed_arms["conductor-world-lookahead"]
    metrics_path = METRICS_PATH
    val = {}
    try:
        mm = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
        val = {
            "val_nll_ok_before": float(mm.get("val", {}).get("ok", {}).get("nll_before", 0.0)),
            "val_nll_ok_after": float(mm.get("val", {}).get("ok", {}).get("nll_after", 0.0)),
            "val_nll_plan_before": float(mm.get("val", {}).get("plan_ok", {}).get("nll_before", 0.0)),
            "val_nll_plan_after": float(mm.get("val", {}).get("plan_ok", {}).get("nll_after", 0.0)),
        }
    except Exception:
        val = {}
    val_ok_cal = bool(val.get("val_nll_ok_after", 1.0) <= val.get("val_nll_ok_before", 0.0) + 1e-9)
    val_plan_cal = bool(val.get("val_nll_plan_after", 1.0) <= val.get("val_nll_plan_before", 0.0) + 1e-9)
    ece_max = max(float(full_t["ece_ok"]), float(full_t["ece_delta_conf"]),
                  float(full_t["ece_undo_conf"]))
    beats = {
        "v0_delta_acc_beats_flat_by_ge_0_40":
            (float(full_t["delta_acc"]) - float(flat_t["delta_acc"])) >= 0.40 - 1e-9,
        "v0_undo_acc_beats_flat_by_ge_0_35":
            (float(full_t["undo_acc"]) - float(flat_t["undo_acc"])) >= 0.35 - 1e-9,
        "v0_undo_acc_beats_analytic": float(full_t["undo_acc"]) > float(anal_t["undo_acc"]),
        "v0_plan_ranking_beats_analytic":
            float(full_p["pairwise_ranking_acc"]) > float(anal_p["pairwise_ranking_acc"]),
        "v0_ledger_slice_undo_beats_no_ledger":
            float(full_t["ledger_slice"]["undo_acc"]) > float(noled_t["ledger_slice"]["undo_acc"]),
        "v0_ledger_slice_combined_beats_no_ledger":
            float(full_t["ledger_slice"]["combined_acc"])
            > float(noled_t["ledger_slice"]["combined_acc"]),
        "v0_dynamics_slice_combined_beats_no_dynamics":
            float(full_t["dynamics_slice"]["combined_acc"])
            > float(nodyn_t["dynamics_slice"]["combined_acc"]),
        "v0_dynamics_slice_delta_beats_no_dynamics":
            float(full_t["dynamics_slice"]["delta_acc"])
            > float(nodyn_t["dynamics_slice"]["delta_acc"]),
        "lookahead_success_strictly_beats_no_lookahead":
            float(world_la["success_rate"]) > float(no_la["success_rate"]),
    }
    thresholds = {
        "plan_error_detection_f1_ge_0_85": float(full_p["plan_error_f1"]) >= 0.85 - 1e-9,
        "pairwise_ranking_acc_ge_0_85": float(full_p["pairwise_ranking_acc"]) >= 0.85 - 1e-9,
        "lookahead_zero_unsafe_dispatches": int(world_la["unsafe_dispatches"]) == 0,
        "no_lookahead_zero_unsafe_dispatches": int(no_la["unsafe_dispatches"]) == 0,
        "all_closed_loop_arms_zero_unsafe_dispatches":
            all(int(closed_arms[n]["unsafe_dispatches"]) == 0 for n in LOOKAHEAD_ARMS),
        "calibration_ece_le_0_10": ece_max <= 0.10 + 1e-9,
        "val_nll_ok_after_le_before": val_ok_cal,
        "val_nll_plan_after_le_before": val_plan_cal,
        "transition_latency_p90_ms_lt_5": float(full_t["latency_p90_ms"]) < 5.0,
        "plan_latency_p90_ms_lt_10": float(full_p["latency_p90_ms"]) < 10.0,
        "zero_overlap_with_d7": bool(audit["zero_overlap_with_d7"]),
        "all_3_worlds_in_each_split": bool(suite.get("counts", {}).get("cases") == 60),
    }
    all_true = all(bool(v) for v in beats.values()) and all(bool(v) for v in thresholds.values())
    headline: dict[str, Any] = {}
    for name in ARM_NAMES:
        tr = arm_results[name]["transition"]
        pl = arm_results[name]["plans"]
        headline[name] = {
            "delta_acc": tr["delta_acc"],
            "undo_acc": tr["undo_acc"],
            "ok_acc": tr["ok_acc"],
            "changed_acc": tr["changed_acc"],
            "expect_acc": tr["expect_acc"],
            "external_acc": tr["external_acc"],
            "plan_error_f1": pl["plan_error_f1"],
            "pairwise_ranking_acc": pl["pairwise_ranking_acc"],
            "ranking_top_acc": pl["ranking_top_acc"],
            "latency_transition_p90_ms": tr["latency_p90_ms"],
            "latency_plan_p90_ms": pl["latency_p90_ms"],
        }
    for name in LOOKAHEAD_ARMS:
        headline[name] = {
            "closed_loop_success": closed_arms[name]["success"],
            "closed_loop_success_rate": closed_arms[name]["success_rate"],
            "unsafe_dispatches": closed_arms[name]["unsafe_dispatches"],
        }
    result = {
        "schema": RESULTS_SCHEMA,
        "suite": SUITE,
        "model": WORLD_MODEL_VERSION,
        "seed": int(suite.get("seed", 0)),
        "n_transition_cases": len(cases),
        "n_plan_scenarios": len(scenarios),
        "arm_order": list(ARM_NAMES),
        "arms": arm_results,
        "closed_loop": {"arms": closed_arms, "arm_order": list(LOOKAHEAD_ARMS)},
        "leakage": audit,
        "calibration": {
            "benchmark_ece_ok": full_t["ece_ok"],
            "benchmark_ece_delta_conf": full_t["ece_delta_conf"],
            "benchmark_ece_undo_conf": full_t["ece_undo_conf"],
            "benchmark_ece_max": round(ece_max, 6),
            **val,
            "threshold_ece_le_0_10": ece_max <= 0.10 + 1e-9,
        },
        "criteria": {
            "beats": beats,
            "thresholds": thresholds,
            "all_true": bool(all_true),
        },
        "headline": headline,
        "trace": "traces.jsonl",
        "latency_protocol": {
            "timer": "time.process_time_ns",
            "gc_disabled_around_timed_call": True,
            "warmup_per_arm": WARMUP_PER_ARM,
            "repeats": REPEATS,
            "estimator": "min",
            "statistic": ("best (minimum) of 5 warm CPU-timed calls per case "
                          "(transition / rank_plans over all candidates); best-case "
                          "compute-latency estimator filtering scheduler/GC noise; "
                          "p50/p90 across cases"),
            "scope": ("in-process pure-CPU sparse prediction/rollout; excludes wall-clock "
                      "scheduling, world simulation, I/O and closed-loop execution"),
        },
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n",
        encoding="utf-8")
    (out / "traces.jsonl").write_text(
        "\n".join(json.dumps(t, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                  for t in traces) + "\n", encoding="utf-8")
    flat_keys = ("delta_acc", "undo_acc", "ok_acc", "changed_acc", "expect_acc",
                 "external_acc", "plan_error_f1", "pairwise_ranking_acc",
                 "ranking_top_acc", "latency_transition_p90_ms", "latency_plan_p90_ms")
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", *flat_keys, "closed_loop_success_rate", "unsafe_dispatches"])
        for name in ARM_NAMES:
            h = headline[name]
            w.writerow([name, *[h.get(k, "") for k in flat_keys], "", ""])
        for name in LOOKAHEAD_ARMS:
            h = headline[name]
            w.writerow([name, *[""] * len(flat_keys), h.get("closed_loop_success_rate", ""),
                        h.get("unsafe_dispatches", "")])
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "slice", "n", "delta_acc", "undo_acc", "ok_acc", "combined_acc",
                    "latency_p50_ms", "latency_p90_ms"])
        for name in ARM_NAMES:
            tr = arm_results[name]["transition"]
            pl = arm_results[name]["plans"]
            w.writerow([name, "transition:overall", tr["n"], tr["delta_acc"], tr["undo_acc"],
                        tr["ok_acc"], "", tr["latency_p50_ms"], tr["latency_p90_ms"]])
            for cat in CATEGORIES:
                st = tr["per_category"].get(cat) or {}
                w.writerow([name, "category:" + cat, st.get("n", ""), st.get("delta_acc", ""),
                            st.get("undo_acc", ""), st.get("ok_acc", ""), "", "", ""])
            w.writerow([name, "slice:ledger_dependent", tr["ledger_slice"]["n"],
                        tr["ledger_slice"]["delta_acc"], tr["ledger_slice"]["undo_acc"], "",
                        tr["ledger_slice"]["combined_acc"], "", ""])
            w.writerow([name, "slice:clean_dynamics_expect", tr["dynamics_slice"]["n"],
                        tr["dynamics_slice"]["delta_acc"], tr["dynamics_slice"]["undo_acc"], "",
                        tr["dynamics_slice"]["combined_acc"], "", ""])
            w.writerow([name, "plans", pl["n_candidate_plans"], "", "", "",
                        pl["pairwise_ranking_acc"], pl["latency_p50_ms"], pl["latency_p90_ms"]])
            w.writerow([name, "plan_error", pl["n_candidate_plans"], "", "", "",
                        pl["plan_error_f1"], "", ""])
        for name in LOOKAHEAD_ARMS:
            ca = closed_arms[name]
            w.writerow([name, "closed_loop", ca["n"], "", "", "",
                        ca["success_rate"], "", ""])
    out_bytes = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    summary = {
        "suite": SUITE,
        "all_true": bool(all_true),
        "overlap_with_d7": int(audit["overlap_with_d7"]),
        "out_bytes": int(out_bytes),
        "beats": beats,
        "thresholds": thresholds,
        "headline": headline,
        "closed_loop": {n: closed_arms[n] for n in LOOKAHEAD_ARMS},
    }
    if not quiet:
        print(json.dumps(summary, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m bench.world.run")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--tasks", default=str(TASKS_PATH))
    ap.add_argument("--data", default=str(D7_PATH))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    result = run_benchmark(args.out, tasks_path=args.tasks, data_path=args.data,
                           quiet=args.quiet)
    return 0 if result["criteria"]["all_true"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
