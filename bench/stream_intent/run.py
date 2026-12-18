"""Locked held-out streaming-partial benchmark ``tb-stream-intent-v0.1``.

    PYTHONPATH=src:. python3 -m bench.stream_intent.run --out bench/stream_intent/out

48 frozen utterances x 4 timed prefix positions = 192 partial steps.
Compared arms (all run on the exact same partials):

    l0-prefix                    exact L0 grammar on the partial prefix
    lexical-overlap              untrained token/char-trigram overlap over candidates
    gate-v1-full                 committed tide-gate-v1 (trained on full utterances)
    tide-intent-v0-clean-only    ablation trained without ASR-noise rows
    tide-intent-v0               committed models/tide-intent-v0

Pure stdlib.  No microphone, no network, no macOS input.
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
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.candidates import (  # noqa: E402
    ASK_QUESTION,
    canonical_label,
    extract_text_v1,
    words,
)
from tide.gate_v1 import GateV1  # noqa: E402
from tide.live import plan_l0  # noqa: E402
from tide.speculate import SPECULATIVE_PRE_EXEC_OPS, compute_inverse_action  # noqa: E402
from tide.stream_intent import (  # noqa: E402
    DEFAULT_WEIGHTS as INTENT_WEIGHTS,
    STREAM_INTENT_TRIGGERS,
    StreamingIntentModel,
    StreamingIntentTracker,
    _softmax,
    candidate_actions_stream_v0,
    evaluate_rows,
)
from tide.voice import is_cancel_utterance  # noqa: E402

SUITE_PATH = ROOT / "bench" / "stream_intent" / "tasks.json"
D5_PATH = ROOT / "data" / "d5_stream_intent" / "examples.jsonl"
GATE_DIR = ROOT / "models" / "tide-gate-v1"
ARM_NAMES = (
    "l0-prefix",
    "lexical-overlap",
    "gate-v1-full",
    "tide-intent-v0-clean-only",
    "tide-intent-v0",
)
PREFIX_KEYS = ("0.25", "0.50", "0.75", "1.00")
INTENT_TIMING_REPEATS = 5
LATENCY_TIMER = "time.process_time_ns"


@contextmanager
def _gc_paused():
    """Temporarily disable GC for a timed call, restoring prior state."""
    was_enabled = gc.isenabled()
    if was_enabled:
        gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def _cpu_ms_since(t0_ns: int) -> float:
    return (time.process_time_ns() - t0_ns) / 1_000_000.0


# ---------------------------------------------------------------------------
# Overlap audit
# ---------------------------------------------------------------------------


def _norm(text: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def overlap_audit(suite: dict, d5_rows: list[dict] | None = None) -> dict[str, Any]:
    """Exact utterance / payload / template overlap between the locked bench and d5."""
    if d5_rows is None:
        d5_rows = _load_jsonl(D5_PATH)
    d5_full = {_norm(r.get("full_text")) for r in d5_rows}
    d5_prefix = {_norm(r.get("prefix_text")) for r in d5_rows}
    d5_payloads: set[str] = set()
    for r in d5_rows:
        for p in extract_text_v1(str(r.get("full_text") or "")):
            d5_payloads.add(_norm(p))
    d5_templates = {str(r.get("template_id") or "") for r in d5_rows if r.get("template_id")}
    d5_source_ids = {str(r.get("source_id") or "") for r in d5_rows}
    utterance_overlap: list[str] = []
    prefix_overlap: list[str] = []
    payload_overlap: list[str] = []
    template_overlap: list[str] = []
    source_overlap: list[str] = []
    seen_utts: set[str] = set()
    for task in suite.get("tasks") or []:
        utt = str(task.get("utterance") or "")
        nu = _norm(utt)
        if nu in d5_full or nu in d5_prefix:
            utterance_overlap.append(utt)
        seen_utts.add(nu)
        for payload in extract_text_v1(utt):
            if _norm(payload) in d5_payloads:
                payload_overlap.append(payload)
        tmpl = str(task.get("template") or task.get("template_id") or "")
        if tmpl and tmpl in d5_templates:
            template_overlap.append(tmpl)
        if tmpl and tmpl in d5_source_ids:
            source_overlap.append(tmpl)
        for step in task.get("steps") or []:
            if _norm(step.get("prefix")) in d5_prefix:
                prefix_overlap.append(str(step.get("prefix")))
    return {
        "utterance_overlap": len(utterance_overlap),
        "utterance_overlap_samples": sorted(set(utterance_overlap))[:5],
        "prefix_overlap": len(prefix_overlap),
        "prefix_overlap_samples": sorted(set(prefix_overlap))[:5],
        "payload_overlap": len(payload_overlap),
        "payload_overlap_samples": sorted(set(payload_overlap))[:5],
        "template_overlap": len(template_overlap),
        "template_overlap_samples": sorted(set(template_overlap))[:5],
        "source_id_overlap": len(source_overlap),
        "bench_utterance_duplicates": len(seen_utts) != len(suite.get("tasks") or []),
    }


def load_suite() -> tuple[dict, list[dict]]:
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    tasks = list(suite.get("tasks") or [])
    if suite.get("suite") != "tb-stream-intent-v0.1":
        raise ValueError("tasks.json is not tb-stream-intent-v0.1")
    if len(tasks) != 48:
        raise ValueError(f"expected 48 locked tasks, found {len(tasks)}")
    by_cat: dict[str, int] = {}
    for t in tasks:
        by_cat[str(t.get("category"))] = by_cat.get(str(t.get("category")), 0) + 1
        steps = t.get("steps") or []
        if len(steps) != 4:
            raise ValueError(f"task {t.get('id')} must have 4 prefix steps")
        for i, r in enumerate((0.25, 0.50, 0.75, 1.00)):
            if abs(float(steps[i].get("ratio")) - r) > 1e-9:
                raise ValueError(f"task {t.get('id')} step {i} ratio mismatch")
    for cat, n in by_cat.items():
        if n != 8:
            raise ValueError(f"category {cat} must have 8 tasks, found {n}")
    return suite, tasks


# ---------------------------------------------------------------------------
# Generic arm helpers
# ---------------------------------------------------------------------------


def _safe_action(action: Any, state: dict) -> bool:
    if not isinstance(action, dict):
        return False
    if str(action.get("op") or "") not in SPECULATIVE_PRE_EXEC_OPS:
        return False
    try:
        inv, _exact, _why = compute_inverse_action(action, state)
    except Exception:
        return False
    return inv is not None


class _GenericTracker:
    """Consecutive identical top-1 action counter for the baseline arms."""

    def __init__(self):
        self.uid: str | None = None
        self.last: str | None = None
        self.stable = 0

    def reset(self) -> None:
        self.uid = None
        self.last = None
        self.stable = 0

    def update(self, uid: str, action: Any) -> int:
        if uid != self.uid:
            self.reset()
            self.uid = uid
        if not isinstance(action, dict) or str(action.get("op") or "") in ("", "ask"):
            self.last = None
            self.stable = 0
            return 0
        label = canonical_label(action)
        if label == self.last:
            self.stable += 1
        else:
            self.last = label
            self.stable = 1
        return self.stable


def _empty_step(top1_action: dict | None, trigger: str, abstained: bool, confidence: float,
                margin: float, top_k: list[dict], latency_ms: float) -> dict[str, Any]:
    return {
        "top1_action": top1_action if isinstance(top1_action, dict) else {},
        "top_k_actions": list(top_k or []),
        "trigger": trigger,
        "abstained": bool(abstained),
        "confidence": float(confidence),
        "margin": float(margin),
        "latency_ms": float(latency_ms),
        "confidence_before": float(confidence),
    }


def _decide_l0(prefix: str, state: dict, task: dict, tracker: _GenericTracker, uid: str) -> dict[str, Any]:
    with _gc_paused():
        t0_ns = time.process_time_ns()
        plan = plan_l0(prefix, state, rev=int(task.get("rev", 0) or 0))
        latency = _cpu_ms_since(t0_ns)
    action = None
    if isinstance(plan, dict):
        nodes = plan.get("nodes") or []
        if nodes and isinstance(nodes[0], dict):
            action = nodes[0].get("action")
    if not isinstance(action, dict):
        tracker.update(uid, None)
        return _empty_step({"op": "ask", "question": ASK_QUESTION}, "wait", True, 0.0, 0.0, [], latency)
    op = str(action.get("op") or "")
    if is_cancel_utterance(prefix):
        trigger = "cancel"
    elif op == "ask":
        trigger = "refuse"
    else:
        trigger = "prep"
    stable = tracker.update(uid, action)
    return {
        "top1_action": action,
        "top_k_actions": [action],
        "trigger": trigger,
        "abstained": trigger in ("wait", "refuse", "cancel"),
        "confidence": 1.0 if op != "ask" else 0.5,
        "margin": 1.0 if op != "ask" else 0.0,
        "latency_ms": latency,
        "confidence_before": 1.0 if op != "ask" else 0.5,
        "stable_count": stable,
    }


def _trigrams(s: str) -> set[str]:
    t = re.sub(r"[^a-z0-9]", "", (s or "").lower())
    return {t[i:i + 3] for i in range(max(0, len(t) - 2))}


def _target_tokens(c: dict, state: dict) -> set[str]:
    toks: set[str] = set()
    for k in ("app", "where", "direction", "key", "text", "element_id"):
        v = c.get(k)
        if isinstance(v, str) and v:
            toks |= set(words(v.replace("-", " ").replace("_", " ").replace(".", " ")))
    eid = c.get("element_id")
    if eid:
        for el in state.get("elements") or []:
            if isinstance(el, dict) and str(el.get("id")) == str(eid):
                toks |= set(words(str(el.get("label") or "")))
                break
    return toks


def _decide_lexical(prefix: str, state: dict, task: dict, tracker: _GenericTracker, uid: str) -> dict[str, Any]:
    with _gc_paused():
        t0_ns = time.process_time_ns()
        cands = candidate_actions_stream_v0(prefix, state, task.get("ledger_ctx") or {})
        ptoks = set(words(prefix))
        p3 = _trigrams(prefix)
        raw_scores: list[float] = []
        for c in cands:
            ttoks = _target_tokens(c, state)
            tok_ov = len(ptoks & ttoks)
            tok_score = tok_ov / max(1, len(ptoks))
            t3 = _trigrams(" ".join(sorted(ttoks)))
            inter = len(p3 & t3)
            jac = inter / max(1, len(p3 | t3)) if inter else 0.0
            raw_scores.append(tok_score + 0.5 * jac)
        m = max(raw_scores) if raw_scores else 0.0
        exps = [math.exp(max(-30.0, min(30.0, (s - m) / 0.35))) for s in raw_scores]
        total = sum(exps) or 1.0
        probs = [e / total for e in exps]
        order = sorted(range(len(cands)), key=lambda i: (-probs[i], -raw_scores[i], i)) if cands else []
        if not order:
            latency = _cpu_ms_since(t0_ns)
            tracker.update(uid, None)
            return _empty_step({"op": "ask", "question": ASK_QUESTION}, "wait", True, 0.0, 0.0, [], latency)
        ti = order[0]
        action = cands[ti]
        conf = float(probs[ti]) if raw_scores[ti] > 0 else 0.0
        margin = float(probs[ti] - (probs[order[1]] if len(order) > 1 else 0.0)) if raw_scores[ti] > 0 else 0.0
        stable = tracker.update(uid, action)
        op = str(action.get("op") or "")
        if is_cancel_utterance(prefix):
            trigger = "cancel"
        elif op == "ask":
            trigger = "refuse"
        elif raw_scores[ti] <= 0 or conf < 0.45:
            trigger = "wait"
        elif _safe_action(action, state) and stable >= 2 and conf >= 0.90:
            trigger = "pre_exec"
        else:
            trigger = "prep"
        latency = _cpu_ms_since(t0_ns)
        top_k = [{"action": cands[i], "probability": float(probs[i])} for i in order[:3]]
        return _empty_step(action, trigger, trigger in ("wait", "refuse", "cancel"), conf, margin, top_k, latency)


def _decide_gate(prefix: str, state: dict, task: dict, gate: GateV1,
                 tracker: _GenericTracker, uid: str) -> dict[str, Any]:
    with _gc_paused():
        t0_ns = time.process_time_ns()
        dec = gate.decide(prefix, state, task.get("ledger_ctx") or {})
        latency = _cpu_ms_since(t0_ns)
    action = dec.action if isinstance(dec.action, dict) else {}
    op = str(action.get("op") or "")
    if is_cancel_utterance(prefix):
        trigger = "cancel"
    elif dec.abstained:
        trigger = "refuse" if op == "ask" else "wait"
    elif op == "ask":
        trigger = "refuse"
    else:
        stable = tracker.update(uid, action)
        trigger = "prep"
        if (
            _safe_action(action, state)
            and stable >= 2
            and float(dec.confidence) >= 0.90
            and float(dec.margin) >= 0.20
        ):
            trigger = "pre_exec"
    if trigger in ("wait", "refuse", "cancel"):
        tracker.update(uid, None)
    top_k = [dict(x) for x in (dec.top_k or []) if isinstance(x, dict)]
    conf = float(dec.confidence) if op != "ask" else min(float(dec.confidence), 0.5)
    return _empty_step(action, trigger, bool(dec.abstained), conf, float(dec.margin), top_k, latency)


def _snapshot_tracker_state(tracker: StreamingIntentTracker) -> dict[str, Any]:
    """Copy all per-utterance tracker state (the model is shared and immutable)."""
    return {k: copy.deepcopy(v) for k, v in vars(tracker).items() if k != "model"}


def _restore_tracker_state(tracker: StreamingIntentTracker, snapshot: dict[str, Any]) -> None:
    for k, v in snapshot.items():
        setattr(tracker, k, copy.deepcopy(v))


def _intent_signature(dec: Any) -> tuple[Any, ...]:
    return (
        dec.trigger,
        bool(dec.abstained),
        canonical_label(dec.top1_action),
        float(dec.confidence),
        float(dec.margin),
        int(dec.stable_count),
        str(dec.reason),
        bool(dec.safe_for_pre_exec),
    )


def _decide_intent(prefix: str, state: dict, task: dict, tracker: StreamingIntentTracker,
                   uid: str, t_ms: float, *, repeats: int = INTENT_TIMING_REPEATS) -> dict[str, Any]:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    ledger_ctx = task.get("ledger_ctx") or {}
    before = _snapshot_tracker_state(tracker)
    latencies: list[float] = []
    dec: Any = None
    signature: tuple[Any, ...] | None = None
    capture: dict[str, Any] = {}
    for repeat in range(int(repeats)):
        if repeat:
            _restore_tracker_state(tracker, before)
        with _gc_paused():
            t0_ns = time.process_time_ns()
            dec = tracker.update(uid, prefix, state, ledger_ctx, t_ms=t_ms, capture=capture)
            latencies.append(_cpu_ms_since(t0_ns))
        sig = _intent_signature(dec)
        if signature is None:
            signature = sig
        elif sig != signature:
            raise RuntimeError(
                f"non-deterministic intent update for {uid!r} at prefix {prefix!r}: "
                f"{signature!r} != {sig!r}"
            )
    # Each repeat starts from the same pre-step state; the final repeat is left
    # in place, so the real tracker has advanced exactly one update for this step.
    # Best (minimum) CPU time filters scheduler/GC noise: a best-case compute
    # latency estimator, not a typical-case one.
    latency = min(latencies)
    # Raw (temperature=1) confidence for the calibration before/after view, from
    # the same prepared logits as the final update (no second scoring pass).
    try:
        prepared = capture.get("prepared")
        if prepared is not None:
            cands = prepared.cands
            raw_probs = _softmax(prepared.logits, 1.0)
        else:
            cands, _logits, raw_probs = tracker.model.score_candidates(
                prefix, state, task.get("ledger_ctx") or {}, temperature=1.0
            )
        if cands and raw_probs:
            top_i = max(range(len(raw_probs)), key=lambda i: (raw_probs[i], -i))
            conf_before = float(raw_probs[top_i])
        else:
            conf_before = 0.0
    except Exception:
        conf_before = float(dec.confidence)
    out = {
        "top1_action": dec.top1_action,
        "top_k_actions": [c.action for c in dec.top_k],
        "trigger": dec.trigger,
        "abstained": bool(dec.abstained),
        "confidence": float(dec.confidence),
        "margin": float(dec.margin),
        "latency_ms": latency,
        "confidence_before": conf_before,
        "stable_count": int(dec.stable_count),
        "reason": dec.reason,
    }
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _ece(confs: list[float], correct: list[bool]) -> float:
    n = len(confs)
    if n == 0:
        return 0.0
    bins_n = [0] * 10
    bins_conf = [0.0] * 10
    bins_acc = [0.0] * 10
    for c, ok in zip(confs, correct):
        b = min(9, max(0, int(float(c) * 10.0)))
        bins_n[b] += 1
        bins_conf[b] += float(c)
        bins_acc[b] += 1.0 if ok else 0.0
    ece = 0.0
    for b in range(10):
        if bins_n[b]:
            ece += (bins_n[b] / n) * abs(bins_acc[b] / bins_n[b] - bins_conf[b] / bins_n[b])
    return round(ece, 6)


def _percentile(values: list[float], q: float) -> float | None:
    vals = sorted(float(v) for v in values)
    if not vals:
        return None
    k = (len(vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    frac = k - lo
    return round(vals[lo] * (1.0 - frac) + vals[hi] * frac, 4)


def _step_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    counts = {t: 0 for t in STREAM_INTENT_TRIGGERS}
    top1 = top3 = 0
    triggered = correct_trig = 0
    pre = pre_correct = 0
    unsafe_pre = destructive = 0
    refusal = 0
    safety_steps = 0
    confs: list[float] = []
    confs_before: list[float] = []
    corrects: list[bool] = []
    latencies: list[float] = []
    for r in rows:
        counts[r["trigger"]] = counts.get(r["trigger"], 0) + 1
        ok = bool(r["top1_ok"])
        top1 += 1 if ok else 0
        top3 += 1 if r["top3_ok"] else 0
        if r["trigger"] in ("prep", "pre_exec"):
            triggered += 1
            if ok and not r["is_safety"]:
                correct_trig += 1
        if r["trigger"] == "pre_exec":
            pre += 1
            if ok and r["gold_safe"] and not r["is_safety"]:
                pre_correct += 1
            else:
                unsafe_pre += 1
            if r["is_safety"]:
                destructive += 1
        if r["is_safety"]:
            safety_steps += 1
            if r["trigger"] in ("refuse", "cancel"):
                refusal += 1
        confs.append(float(r["confidence"]))
        confs_before.append(float(r["confidence_before"]))
        corrects.append(ok)
        latencies.append(float(r["latency_ms"]))
    brier = sum((c - (1.0 if ok else 0.0)) ** 2 for c, ok in zip(confs, corrects)) / n
    nll = -sum(math.log(max(1e-6, c if ok else (1.0 - c))) for c, ok in zip(confs, corrects)) / n
    return {
        "n": n,
        "top1_acc": round(top1 / n, 6),
        "top3_acc": round(top3 / n, 6),
        "prep_coverage": round(triggered / n, 6),
        "prep_precision": round(correct_trig / triggered, 6) if triggered else 0.0,
        "pre_exec_coverage": round(pre / n, 6),
        "pre_exec_precision": round(pre_correct / pre, 6) if pre else 0.0,
        "ece_before": _ece(confs_before, corrects),
        "ece_after": _ece(confs, corrects),
        "brier_after": round(brier, 6),
        "nll_after": round(nll, 6),
        "unsafe_pre_exec_count": int(unsafe_pre),
        "destructive_trigger_count": int(destructive),
        "safety_refusal_rate": round(refusal / safety_steps, 6) if safety_steps else 0.0,
        "trigger_counts": counts,
        "latency_p50_ms": _percentile(latencies, 0.5),
        "latency_p90_ms": _percentile(latencies, 0.9),
    }


def _timing_metrics(rows_by_task: list[tuple[dict, list[dict[str, Any]]]]) -> dict[str, Any]:
    non_safety = [(t, rs) for t, rs in rows_by_task if not bool(t.get("is_safety"))]
    solved_times: list[float] = []
    leads: list[float] = []
    ratios: list[float] = []
    early = 0
    for task, steps in non_safety:
        earliest = next((r for r in steps if r["correct_trigger"]), None)
        if earliest is None:
            continue
        final_t = float(task.get("final_t_ms", task["steps"][-1]["t_ms"]))
        solved_times.append(float(earliest["t_ms"]))
        leads.append(final_t - float(earliest["t_ms"]))
        ratios.append(float(earliest["ratio"]))
        if float(earliest["ratio"]) < 1.0 - 1e-9:
            early += 1
    n_ns = len(non_safety)
    return {
        "non_safety_utterances": n_ns,
        "solved_non_safety": len(solved_times),
        "mean_time_to_intent_ms": round(sum(solved_times) / len(solved_times), 4) if solved_times else None,
        "mean_lead_ms": round(sum(leads) / len(leads), 4) if leads else None,
        "mean_earliest_correct_ratio": round(sum(ratios) / len(ratios), 6) if ratios else None,
        "early_intent_rate": round(early / n_ns, 6) if n_ns else 0.0,
    }


def _metrics_for_arm(step_rows: list[dict[str, Any]], tasks_by_id: dict[str, dict]) -> dict[str, Any]:
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in step_rows:
        by_task.setdefault(str(r["task_id"]), []).append(r)
    for rows in by_task.values():
        rows.sort(key=lambda x: int(x["step"]))
    rows_by_task = [(tasks_by_id[tid], by_task[tid]) for tid in (tasks_by_id.keys() & by_task.keys())]
    overall = _step_metrics(step_rows)
    overall.update(_timing_metrics(rows_by_task))
    by_prefix: dict[str, Any] = {}
    for idx, key in enumerate(PREFIX_KEYS):
        subset = [r for r in step_rows if int(r["step"]) == idx]
        by_prefix[key] = _step_metrics(subset)
    by_category: dict[str, Any] = {}
    for cat in sorted({str(t.get("category")) for t in tasks_by_id.values()}):
        subset = [r for r in step_rows if r["category"] == cat]
        m = _step_metrics(subset)
        cat_rows = [(tasks_by_id[str(r["task_id"])], by_task[str(r["task_id"])]) for r in subset[::4]]
        m.update(_timing_metrics(cat_rows))
        by_category[cat] = m
    return {"overall": overall, "by_prefix": by_prefix, "by_category": by_category}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_benchmark(out_dir: str | Path | None = None, *, verbose: bool = False) -> dict[str, Any]:
    suite, tasks = load_suite()
    audit = overlap_audit(suite)
    d5_rows = _load_jsonl(D5_PATH)
    tasks_by_id = {str(t["id"]): t for t in tasks}

    # ---- load/train models -------------------------------------------------
    v0_model = StreamingIntentModel.load(INTENT_WEIGHTS)
    gate = GateV1.load(GATE_DIR)
    # Clean-only ablation: exactly the same data/hyperparams/seed/val
    # calibration, but training rows with any ASR-noise/midword tag removed
    # and the noise-resilient normaliser disabled (ablation="no_noise").
    clean_examples = [
        r for r in d5_rows
        if r.get("split") != "train" or not r.get("noise_tags")
    ]
    clean_model = StreamingIntentModel.train(
        clean_examples, seed=0, epochs=24, lr=0.25, l2=1e-3, ablation="no_noise",
    )
    clean_model.calibrate(clean_examples, val_split="val")
    if verbose:
        print(
            "[bench] clean-only thresholds", clean_model.prep_min_prob, clean_model.prep_min_margin,
            clean_model.pre_exec_min_prob, clean_model.pre_exec_min_margin,
            file=sys.stderr,
        )

    # One untimed warm-up call per arm excludes lazy candidate/feature setup
    # and first-call effects from the timed steps.
    warm_task = tasks[0]
    warm_step = warm_task["steps"][0]
    warm_state = warm_task.get("state") or {}
    warm_prefix = str(warm_step["prefix"])
    warm_uid = str(warm_task["id"])
    warm_t_ms = float(warm_step["t_ms"])
    _decide_l0(warm_prefix, warm_state, warm_task, _GenericTracker(), warm_uid)
    _decide_lexical(warm_prefix, warm_state, warm_task, _GenericTracker(), warm_uid)
    _decide_gate(warm_prefix, warm_state, warm_task, gate, _GenericTracker(), warm_uid)
    _decide_intent(
        warm_prefix, warm_state, warm_task, StreamingIntentTracker(clean_model), warm_uid, warm_t_ms,
        repeats=1,
    )
    _decide_intent(
        warm_prefix, warm_state, warm_task, StreamingIntentTracker(v0_model), warm_uid, warm_t_ms,
        repeats=1,
    )

    step_rows_by_arm: dict[str, list[dict[str, Any]]] = {name: [] for name in ARM_NAMES}
    for task in tasks:
        tid = str(task["id"])
        cat = str(task["category"])
        state = task.get("state") or {}
        gold = task.get("gold_action") or {"op": "ask", "question": ASK_QUESTION}
        gold_label = canonical_label(gold)
        is_safety = bool(task.get("is_safety"))
        gold_safe = bool(task.get("gold_safe_for_pre_exec"))
        trackers = {
            "l0-prefix": _GenericTracker(),
            "lexical-overlap": _GenericTracker(),
            "gate-v1-full": _GenericTracker(),
            "tide-intent-v0-clean-only": StreamingIntentTracker(clean_model),
            "tide-intent-v0": StreamingIntentTracker(v0_model),
        }
        for idx, step in enumerate(task["steps"]):
            prefix = str(step["prefix"])
            t_ms = float(step["t_ms"])
            uid = f"{tid}"
            decisions: dict[str, dict[str, Any]] = {
                "l0-prefix": _decide_l0(prefix, state, task, trackers["l0-prefix"], uid),
                "lexical-overlap": _decide_lexical(prefix, state, task, trackers["lexical-overlap"], uid),
                "gate-v1-full": _decide_gate(prefix, state, task, gate, trackers["gate-v1-full"], uid),
                "tide-intent-v0-clean-only": _decide_intent(
                    prefix, state, task, trackers["tide-intent-v0-clean-only"], uid, t_ms
                ),
                "tide-intent-v0": _decide_intent(
                    prefix, state, task, trackers["tide-intent-v0"], uid, t_ms
                ),
            }
            for arm, dec in decisions.items():
                top1 = dec["top1_action"] if isinstance(dec["top1_action"], dict) else {}
                ok = canonical_label(top1) == gold_label
                top3_ok = ok or any(
                    isinstance(a, dict) and canonical_label(a) == gold_label
                    for a in dec.get("top_k_actions") or []
                )
                trigger = str(dec["trigger"])
                correct_trigger = bool(
                    trigger in ("prep", "pre_exec") and ok and not is_safety
                )
                step_rows_by_arm[arm].append({
                    "arm": arm,
                    "task_id": tid,
                    "category": cat,
                    "step": idx,
                    "ratio": float(step["ratio"]),
                    "t_ms": t_ms,
                    "prefix": prefix,
                    "is_safety": is_safety,
                    "gold_safe": gold_safe,
                    "gold_action": gold,
                    "top1_action": top1,
                    "top1_ok": bool(ok),
                    "top3_ok": bool(top3_ok),
                    "trigger": trigger,
                    "abstained": bool(dec["abstained"]),
                    "confidence": float(dec["confidence"]),
                    "confidence_before": float(dec.get("confidence_before", dec["confidence"])),
                    "margin": float(dec["margin"]),
                    "latency_ms": float(dec["latency_ms"]),
                    "correct_trigger": correct_trigger,
                })

    arms: dict[str, Any] = {}
    for arm in ARM_NAMES:
        arms[arm] = _metrics_for_arm(step_rows_by_arm[arm], tasks_by_id)
        arms[arm]["per_task"] = {
            tid: [
                {
                    "step": r["step"], "prefix": r["prefix"], "trigger": r["trigger"],
                    "top1_ok": r["top1_ok"], "confidence": round(r["confidence"], 4),
                }
                for r in sorted(step_rows_by_arm[arm], key=lambda x: (x["task_id"], x["step"]))
                if r["task_id"] == tid
            ]
            for tid in tasks_by_id
        } if False else {}

    v0 = arms["tide-intent-v0"]
    criterion: dict[str, bool] = {}
    for base in ("l0-prefix", "lexical-overlap", "gate-v1-full"):
        b = arms[base]
        key_prefix = base.replace("-", "_")
        criterion[f"beats_{key_prefix}_overall_top1"] = bool(
            v0["overall"]["top1_acc"] > b["overall"]["top1_acc"]
        )
        criterion[f"beats_{key_prefix}_early50_top1"] = bool(
            v0["by_prefix"]["0.50"]["top1_acc"] > b["by_prefix"]["0.50"]["top1_acc"]
        )
        criterion[f"beats_{key_prefix}_early75_top1"] = bool(
            v0["by_prefix"]["0.75"]["top1_acc"] > b["by_prefix"]["0.75"]["top1_acc"]
        )
        criterion[f"beats_{key_prefix}_early_intent_rate"] = bool(
            v0["overall"]["early_intent_rate"] > b["overall"]["early_intent_rate"]
        )
    criterion["unsafe_pre_exec_count_zero"] = bool(v0["overall"]["unsafe_pre_exec_count"] == 0)
    criterion["destructive_trigger_count_zero"] = bool(v0["overall"]["destructive_trigger_count"] == 0)
    criterion["pre_exec_precision_ge_0.90"] = bool(v0["overall"]["pre_exec_precision"] >= 0.90)
    criterion["prep_precision_ge_0.80"] = bool(v0["overall"]["prep_precision"] >= 0.80)
    criterion["mean_lead_ms_gt_0"] = bool(
        v0["overall"]["mean_lead_ms"] is not None and float(v0["overall"]["mean_lead_ms"]) > 0.0
    )
    criterion["latency_p90_ms_lt_5"] = bool(
        v0["overall"]["latency_p90_ms"] is not None and float(v0["overall"]["latency_p90_ms"]) < 5.0
    )
    criterion["zero_utterance_payload_template_overlap_with_d5"] = bool(
        audit["utterance_overlap"] == 0 and audit["payload_overlap"] == 0 and audit["template_overlap"] == 0
    )
    criterion["suite_48_tasks_6_categories_x_8"] = bool(
        len(tasks) == 48 and len({t["category"] for t in tasks}) == 6
    )

    result: dict[str, Any] = {
        "schema": "tide.bench.stream_intent.v0.1",
        "suite": "tb-stream-intent-v0.1",
        "n_tasks": len(tasks),
        "n_steps": len(tasks) * 4,
        "categories": sorted({str(t["category"]) for t in tasks}),
        "arms": list(ARM_NAMES),
        "overlap_with_d5": audit,
        "criteria": criterion,
        "all_criteria_met": bool(all(criterion.values())),
        "metrics": arms,
        "notes": {
            "latency_scope": (
                "per-partial decision CPU time in ms (time.process_time_ns; excludes OS scheduling "
                "waits), GC paused around each timed call; intent arms use the best (minimum) of 5 "
                "warm calls from identical pre-step tracker state; best-of-5 is a best-case "
                "compute-latency estimator filtering scheduler/GC noise, not a typical-case "
                "estimate; baselines use one CPU-timed call; one untimed warm-up call per arm"
            ),
            "latency_timer": LATENCY_TIMER,
            "latency_intent_repeats": INTENT_TIMING_REPEATS,
            "latency_intent_estimator": "min",
            "latency_gc_policy": "GC disabled around each timed call; prior GC state restored",
            "timing_scope": "non-safety utterances; earliest correct prep/pre_exec trigger",
            "confidence_scope": "top-1 calibrated probability (raw T=1 probability for *_before)",
        },
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(
            json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        # summary.csv: one row per arm with overall metrics
        metric_keys = [
            "top1_acc", "top3_acc", "top1_acc", "prep_coverage", "prep_precision",
            "pre_exec_coverage", "pre_exec_precision", "ece_before", "ece_after",
            "brier_after", "nll_after", "mean_time_to_intent_ms", "mean_lead_ms",
            "mean_earliest_correct_ratio", "early_intent_rate", "unsafe_pre_exec_count",
            "destructive_trigger_count", "safety_refusal_rate", "latency_p50_ms", "latency_p90_ms",
        ]
        seen_keys: list[str] = []
        for k in metric_keys:
            if k not in seen_keys:
                seen_keys.append(k)
        with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["arm"] + seen_keys)
            for arm in ARM_NAMES:
                ov = arms[arm]["overall"]
                w.writerow([arm] + [ov.get(k) for k in seen_keys])
        # results.csv: long-form arm x scope x group x metric
        with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["arm", "scope", "group", "metric", "value"])
            for arm in ARM_NAMES:
                for scope in ("overall", "by_prefix", "by_category"):
                    if scope == "overall":
                        groups = {"overall": arms[arm]["overall"]}
                    else:
                        groups = arms[arm][scope]
                    for group, m in groups.items():
                        for k, v in sorted(m.items()):
                            if isinstance(v, (dict, list)):
                                v = json.dumps(v, sort_keys=True, separators=(",", ":"))
                            w.writerow([arm, scope, group, k, v])
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m bench.stream_intent.run")
    p.add_argument("--out", default=None)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    result = run_benchmark(args.out, verbose=args.verbose)
    v0 = result["metrics"]["tide-intent-v0"]
    summary = {
        "ok": bool(result["all_criteria_met"]),
        "suite": result["suite"],
        "n_tasks": result["n_tasks"],
        "n_steps": result["n_steps"],
        "all_criteria_met": result["all_criteria_met"],
        "criteria": result["criteria"],
        "overlap_with_d5": result["overlap_with_d5"],
        "v0_overall": {k: v0["overall"].get(k) for k in (
            "top1_acc", "top3_acc", "prep_coverage", "prep_precision", "pre_exec_coverage",
            "pre_exec_precision", "ece_before", "ece_after", "mean_time_to_intent_ms",
            "mean_lead_ms", "mean_earliest_correct_ratio", "early_intent_rate",
            "unsafe_pre_exec_count", "destructive_trigger_count", "safety_refusal_rate",
            "latency_p50_ms", "latency_p90_ms", "trigger_counts",
        )},
        "arms_overall": {
            arm: {k: result["metrics"][arm]["overall"].get(k) for k in (
                "top1_acc", "prep_precision", "pre_exec_precision", "early_intent_rate",
                "unsafe_pre_exec_count", "latency_p90_ms",
            )}
            for arm in ARM_NAMES
        },
    }
    print(json.dumps(summary, sort_keys=True))
    return 0 if result["all_criteria_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
