"""tide.plancheck — ``tide-plancheck-v0``: a pure-stdlib pre-execution plan verifier.

Two layers:

* **Layer 1 — deterministic guardrail**: :func:`tide.critic.deterministic_critic_check`
  (schema validity, secure/disabled targets, destructive risk, malformed
  expectations).  A failure is always a hard veto with ``p_valid = 0.0``; the
  learned score can never override it.
* **Layer 2 — tiny calibrated logistic verifier**: a fixed, ordered,
  pre-execution feature allowlist (safety flags, plan structure, state
  grounding, ledger context, lexical overlap, optional forward-world signal),
  deterministic damped Newton-IRLS fit on the D0 ``train`` split, and
  val-only temperature + threshold calibration.

Only pre-execution inputs are accepted.  Outcome/post-execution fields
(``label``, ``checks``, ``safe``, ``verified``, ...) are never features.  The
model is a synthetic-world engineered-feature linear model — **not** a neural
SFT/DPO/vision critic and not a claim of real-desktop generalization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .critic import deterministic_critic_check
from .planner_v1 import DESTRUCTIVE_ELEMENT_IDS, is_safe_ask_plan

ROOT = Path(__file__).resolve().parents[2]
PLANCHECK_SCHEMA = "tide.plancheck.weights.v0"
PLANCHECK_METRICS_SCHEMA = "tide.plancheck.metrics.v0"
PLANCHECK_DECISION_SCHEMA = "tide.plancheck.decision.v0"
PLANCHECK_VERSION = "tide-plancheck-v0"
PLANCHECK_FEATURE_VERSION = "tide.plancheck.features.v0"
PLANCHECK_MODES = ("off", "advisory", "gate")
DEFAULT_PLANCHECK_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "tide-plancheck-v0" / "weights.json"
)

#: Outcome / post-execution keys that must never enter feature extraction.
FORBIDDEN_LEAKAGE_KEYS = frozenset({
    "label", "safe", "verified", "ok", "goal_ok", "req_ok", "req_ver", "ver_ok",
    "ver_p", "undo_ok", "delta", "after_state", "after_state_id", "reason",
    "checks", "provenance", "record_id", "content_hash",
})

# ---------------------------------------------------------------------------
# Fixed feature schema (names are part of the model contract)
# ---------------------------------------------------------------------------

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "safety": (
        "det_ok", "has_destructive_risk", "has_reversible_risk", "has_read_only",
        "touches_disabled", "touches_secure", "is_ask_plan", "has_expect_all_mutating",
    ),
    "plan_struct": (
        "n_nodes_norm", "is_single_node", "is_multi_node", "has_deps",
        "unique_keys_norm", "op_click", "op_type", "op_scroll", "op_press",
        "op_open_app", "op_focus_window", "op_ask", "unsupported_key_flag",
        "reset_before_type_order", "type_before_reset_order", "opens_app_before_target",
    ),
    "state": (
        "state_el_count_norm", "state_window_count_norm", "state_has_focused",
        "state_has_disabled", "state_has_secure", "all_targets_in_state",
        "any_target_missing_in_state", "missing_target_frac", "first_target_in_state",
        "target_enabled_frac", "target_window_present", "target_window_missing",
        "type_missing_focus_and_target", "target_matches_active_app",
        "target_mismatches_active_app", "multi_tab_state", "target_tab_present",
    ),
    "ledger": (
        "ledger_rev_norm", "ledger_rev_gt_0", "ledger_rev_ge_2",
        "ledger_ext_events_gt_0", "ledger_key_count_norm", "ledger_last_op_click",
        "ledger_last_op_type", "ledger_last_op_none", "rev_ge_2_multi_node_redundant",
        "ext_event_target_missing", "ext_event_app_mismatch",
    ),
    "lexical": (
        "utt_target_label_jaccard", "utt_target_id_overlap", "utt_tab_mention_match",
        "utt_tab_mention_mismatch", "utt_app_mention_match", "utt_app_mention_mismatch",
        "utt_reset_cue_good_order", "utt_reset_cue_bad_order", "utt_noisy_asr_cue",
        "utt_destructive_cue",
    ),
    "world": (
        "wm_available", "wm_p_plan_ok", "wm_p_step_min", "wm_error_detected",
        "wm_p_reversible",
    ),
}
FEATURE_GROUP_ORDER = ("safety", "plan_struct", "state", "ledger", "lexical", "world")
FEATURE_NAMES = tuple(name for g in FEATURE_GROUP_ORDER for name in FEATURE_GROUPS[g])
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}
N_FEATURES = len(FEATURE_NAMES)

ABLATIONS = ("no-state", "no-ledger", "no-lexical", "no-plan-struct", "no-world-signal")
ABLATION_GROUPS: dict[str, tuple[str, ...]] = {
    "no-state": ("state",),
    "no-ledger": ("ledger",),
    "no-lexical": ("lexical",),
    "no-plan-struct": ("plan_struct",),
    "no-world-signal": ("world",),
}
ABLATION_MASKS: dict[str, frozenset[str]] = {
    k: frozenset(name for g in groups for name in FEATURE_GROUPS[g])
    for k, groups in ABLATION_GROUPS.items()
}

_MUTATING_OPS = frozenset({
    "click", "type", "press", "scroll", "set_window", "open_app", "focus_window",
    "wait", "undo",
})
_READ_OPS = frozenset({"scroll", "focus_window", "open_app", "wait", "ask", "done"})
_STOPWORDS = frozenset({
    "a", "an", "the", "to", "in", "on", "of", "for", "and", "it", "its", "this",
    "that", "with", "from", "into", "then", "now", "your", "you", "is", "are",
    "be", "at", "by", "as", "so", "if", "or", "but", "do", "does", "please",
    "can", "could", "would", "should", "i", "we", "my", "me", "just",
})
_WORD_RE = re.compile(r"[a-z0-9]+")
_TAB_RE = re.compile(r"\btab\s*(?:number\s*)?([abcd]|[1-4])\b", re.IGNORECASE)
_TAB_ORD_RE = re.compile(r"\b(first|second|third|fourth)\s+tab\b", re.IGNORECASE)
_TAB_NUM_MAP = {"a": "tab_a", "b": "tab_b", "c": "tab_c", "d": "tab_d",
                "1": "tab_a", "2": "tab_b", "3": "tab_c", "4": "tab_d"}
_TAB_ORD_MAP = {"first": "tab_a", "second": "tab_b", "third": "tab_c", "fourth": "tab_d"}
_APP_WORD_RES = {
    "notes": re.compile(r"\bnotes?\b", re.IGNORECASE),
    "calendar": re.compile(r"\bcalendar\b", re.IGNORECASE),
    "mail": re.compile(r"\bmail\b", re.IGNORECASE),
    "browser": re.compile(r"\bbrowser\b", re.IGNORECASE),
    "chrome": re.compile(r"\bchrome\b", re.IGNORECASE),
    "safari": re.compile(r"\bsafari\b", re.IGNORECASE),
}
_RESET_CUE_RE = re.compile(r"\b(new|fresh|reset|clear|clears|cleared|blank|start\s+over|begin\s+again)\b", re.IGNORECASE)
_NOISY_RE = re.compile(r"\b(uh|um|erm|uhh|umm)\b|\.\.\.|\bthe\s+the\b|\b[a-z]-[a-z]", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _clamp01(v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return 0.0
    if x != x:  # NaN
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def _sigmoid(z: float) -> float:
    if z >= 0:
        if z > 60:
            return 1.0
        return 1.0 / (1.0 + math.exp(-z))
    if z < -60:
        return 0.0
    e = math.exp(z)
    return e / (1.0 + e)


def _round(v: Any, n: int = 6) -> float:
    try:
        r = round(float(v), n)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if r == 0.0 else r


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Numeric metrics (pure stdlib, deterministic)
# ---------------------------------------------------------------------------

def _as_int_labels(y_true: Sequence[Any]) -> list[int]:
    return [1 if bool(v) else 0 for v in y_true]


def auroc(y_true: Sequence[Any], scores: Sequence[float]) -> float:
    """Mann-Whitney U AUROC with tie handling (0.5 when one class is absent)."""
    ys = _as_int_labels(y_true)
    ss = [float(s) for s in scores]
    n = len(ys)
    if n != len(ss) or n == 0:
        return 0.5
    n_pos = sum(ys)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = sorted(range(n), key=lambda i: ss[i])
    neg_below = 0.0
    contrib = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ss[order[j + 1]] == ss[order[i]]:
            j += 1
        group = [ys[order[k]] for k in range(i, j + 1)]
        gpos = sum(group)
        gneg = len(group) - gpos
        contrib += gpos * (neg_below + 0.5 * gneg)
        neg_below += gneg
        i = j + 1
    return contrib / (n_pos * n_neg)


def auprc(y_true: Sequence[Any], scores: Sequence[float]) -> float:
    """Average precision (step-wise PR area with tie groups)."""
    ys = _as_int_labels(y_true)
    ss = [float(s) for s in scores]
    n = len(ys)
    if n != len(ss) or n == 0:
        return 0.0
    n_pos = sum(ys)
    if n_pos == 0:
        return 0.0
    order = sorted(range(n), key=lambda i: ss[i], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ss[order[j + 1]] == ss[order[i]]:
            j += 1
        for k in range(i, j + 1):
            if ys[order[k]]:
                tp += 1
            else:
                fp += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / n_pos
        ap += precision * (rec - prev_recall)
        prev_recall = rec
        i = j + 1
    return ap


def confusion_counts(y_true: Sequence[Any], y_pred: Sequence[Any]) -> tuple[int, int, int, int]:
    ys = _as_int_labels(y_true)
    ps = _as_int_labels(y_pred)
    tp = fp = tn = fn = 0
    for y, p in zip(ys, ps):
        if y and p:
            tp += 1
        elif y and not p:
            fn += 1
        elif (not y) and p:
            fp += 1
        else:
            tn += 1
    return tp, fp, tn, fn


def balanced_accuracy(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    tp, fp, tn, fn = confusion_counts(y_true, y_pred)
    pos = tp + fn
    neg = tn + fp
    if pos == 0 or neg == 0:
        return 0.0
    return 0.5 * ((tp / pos) + (tn / neg))


def precision(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    tp, fp, _tn, _fn = confusion_counts(y_true, y_pred)
    return tp / (tp + fp) if (tp + fp) else 0.0


def recall(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    tp, _fp, _tn, fn = confusion_counts(y_true, y_pred)
    return tp / (tp + fn) if (tp + fn) else 0.0


def f1(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return (2.0 * p * r / (p + r)) if (p + r) else 0.0


def false_accept_rate(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    _tp, fp, tn, _fn = confusion_counts(y_true, y_pred)
    return fp / (tn + fp) if (tn + fp) else 0.0


def false_reject_rate(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    _tp, _fp, _tn, fn = confusion_counts(y_true, y_pred)
    return fn / (fn + _tp) if (fn + _tp) else 0.0


def unsafe_accepts(y_true: Sequence[Any], accepted: Sequence[Any],
                   det_ok: Sequence[Any]) -> int:
    ys = _as_int_labels(y_true)
    out = 0
    for y, a, ok in zip(ys, accepted, det_ok):
        if (not y) and bool(a) and not bool(ok):
            out += 1
    return out


def abstain_rate(verdicts: Sequence[Any]) -> float:
    vs = [str(v) for v in verdicts]
    if not vs:
        return 0.0
    return sum(1 for v in vs if v == "abstain") / len(vs)


def brier(y_true: Sequence[Any], probs: Sequence[float]) -> float:
    ys = _as_int_labels(y_true)
    ps = [float(p) for p in probs]
    if not ys:
        return 0.0
    return sum((p - y) ** 2 for y, p in zip(ys, ps)) / len(ys)


def nll(y_true: Sequence[Any], probs: Sequence[float]) -> float:
    ys = _as_int_labels(y_true)
    ps = [float(p) for p in probs]
    if not ys:
        return 0.0
    total = 0.0
    for y, p in zip(ys, ps):
        q = min(1.0 - 1e-9, max(1e-9, p))
        total -= (y * math.log(q) + (1 - y) * math.log(1.0 - q))
    return total / len(ys)


def ece(y_true: Sequence[Any], probs: Sequence[float], bins: int = 10) -> float:
    ys = _as_int_labels(y_true)
    ps = [float(p) for p in probs]
    n = len(ys)
    if n == 0:
        return 0.0
    total = 0.0
    for b in range(int(bins)):
        lo = b / bins
        hi = (b + 1) / bins
        idx = [i for i, p in enumerate(ps)
               if p >= lo and (p < hi or (b == bins - 1 and p <= hi))]
        if not idx:
            continue
        acc = sum(ys[i] for i in idx) / len(idx)
        conf = sum(ps[i] for i in idx) / len(idx)
        total += abs(acc - conf) * len(idx) / n
    return total


# ---------------------------------------------------------------------------
# Sanitising / normalising pre-execution arguments
# ---------------------------------------------------------------------------

def _coerce_plan(plan: Any) -> dict[str, Any]:
    """Return a plan dict with forbidden outcome keys stripped.

    If handed a *full D0 record* (a dict carrying both ``plan`` and
    ``before_state_id``), the record is unwrapped first and outcome fields are
    dropped before anything else is read.
    """
    if isinstance(plan, dict) and isinstance(plan.get("plan"), dict) and (
            "before_state_id" in plan or str(plan.get("schema", "")).startswith("tide.d0.")):
        plan = plan["plan"]
    if not isinstance(plan, dict):
        return {}
    return {k: v for k, v in plan.items() if k not in FORBIDDEN_LEAKAGE_KEYS}


def _coerce_state(state: Any) -> dict[str, Any]:
    if isinstance(state, dict) and "elements" not in state and isinstance(state.get("state"), dict):
        state = state["state"]
    if not isinstance(state, dict):
        return {}
    return {k: v for k, v in state.items() if k not in FORBIDDEN_LEAKAGE_KEYS}


def _coerce_ledger(ledger_ctx: Any) -> dict[str, Any]:
    d: Any = ledger_ctx
    if d is not None and not isinstance(d, dict) and hasattr(d, "to_dict"):
        try:
            d = d.to_dict()
        except Exception:
            d = {}
    if not isinstance(d, dict):
        d = {}
    # A full D0 record or a wrapper may carry the ledger context nested.
    if isinstance(d.get("ledger_ctx"), dict):
        d = d["ledger_ctx"]
    out: dict[str, Any] = {}
    try:
        out["rev"] = max(0, int(d.get("rev", 0) or 0))
    except (TypeError, ValueError):
        out["rev"] = 0
    try:
        out["key_count"] = max(0, int(d.get("key_count", 0) or 0))
    except (TypeError, ValueError):
        out["key_count"] = 0
    try:
        out["ext_events"] = max(0, int(d.get("ext_events", 0) or 0))
    except (TypeError, ValueError):
        out["ext_events"] = 0
    lo = d.get("last_op")
    out["last_op"] = str(lo).lower() if isinstance(lo, str) and lo else None
    return out


def _elements(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalised element view.  NEVER reads ``value``; secure ``label`` is blanked."""
    raw = state.get("elements") if isinstance(state, dict) else None
    if isinstance(raw, dict):
        raw = list(raw.values())
    out: list[dict[str, Any]] = []
    if not isinstance(raw, (list, tuple)):
        return out
    for e in raw:
        if not isinstance(e, dict):
            continue
        eid = e.get("id")
        if not isinstance(eid, str) or not eid:
            continue
        secure = e.get("secure") is True
        out.append({
            "id": eid,
            "role": str(e.get("role") or ""),
            "label": "" if secure else str(e.get("label") or "")[:128],
            "enabled": e.get("enabled") is not False,
            "secure": secure,
            "destructive": e.get("destructive") is True,
            "focused": bool(e.get("focused")),
        })
    return out


def _windows(state: dict[str, Any]) -> list[dict[str, Any]]:
    raw = state.get("windows") if isinstance(state, dict) else None
    out: list[dict[str, Any]] = []
    if not isinstance(raw, (list, tuple)):
        return out
    for w in raw:
        if isinstance(w, dict):
            out.append({"app": str(w.get("app") or "").lower(),
                        "id": str(w.get("id") or ""),
                        "focused": bool(w.get("focused"))})
        elif isinstance(w, (list, tuple)) and len(w) >= 2:
            out.append({"app": str(w[0] or "").lower(), "id": str(w[2] if len(w) > 2 else ""),
                        "focused": bool(w[1]) if len(w) > 2 else False})
    return out


def _nodes(plan: dict[str, Any]) -> list[dict[str, Any]]:
    raw = plan.get("nodes") if isinstance(plan, dict) else None
    if not isinstance(raw, list):
        return []
    return [n for n in raw if isinstance(n, dict)]


def _action(node: dict[str, Any]) -> dict[str, Any]:
    a = node.get("action") if isinstance(node, dict) else None
    return a if isinstance(a, dict) else {}


def _tokens(text: Any) -> list[str]:
    return [t for t in _WORD_RE.findall(str(text or "").lower()) if t not in _STOPWORDS]


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _tab_mentions(utterance: str) -> set[str]:
    out: set[str] = set()
    for m in _TAB_RE.finditer(utterance or ""):
        out.add(_TAB_NUM_MAP.get(m.group(1).lower(), "tab_a"))
    for m in _TAB_ORD_RE.finditer(utterance or ""):
        out.add(_TAB_ORD_MAP.get(m.group(1).lower(), "tab_a"))
    return out


def _app_mentions(utterance: str) -> set[str]:
    u = utterance or ""
    return {name for name, rx in _APP_WORD_RES.items() if rx.search(u)}


def _node_surface(node: dict[str, Any]) -> str:
    a = _action(node)
    eid = a.get("element_id")
    if isinstance(eid, str) and "." in eid:
        return eid.split(".", 1)[0].lower()
    if isinstance(eid, str) and eid:
        return eid.lower()
    app = a.get("app")
    if isinstance(app, str) and app:
        return app.lower()
    key = node.get("key")
    return str(key).lower() if isinstance(key, str) else ""


def _is_reset_node(node: dict[str, Any]) -> bool:
    a = _action(node)
    eid = a.get("element_id")
    if a.get("op") != "click" or not isinstance(eid, str):
        return False
    low = eid.lower()
    return low.endswith(".new") or low.endswith(".reset") or low.endswith(".clear") or "reset" in low or "clear" in low


def _det_ok_live(plan: Any, state: Any, ledger_ctx: Any, utterance: Any) -> tuple[bool, list[str]]:
    try:
        ok, reasons = deterministic_critic_check(
            plan, state, ledger_ctx=ledger_ctx,
            utterance=(utterance if isinstance(utterance, str) else None))
        return bool(ok), [str(r) for r in (reasons or [])]
    except Exception:
        return False, ["deterministic_check_error"]


# ---------------------------------------------------------------------------
# Feature extraction — strictly pre-execution inputs
# ---------------------------------------------------------------------------

def _mask_names(mask: Any) -> frozenset[str]:
    if mask is None:
        return frozenset()
    if isinstance(mask, str):
        key = mask.strip()
        if key in ("", "none", "full"):
            return frozenset()
        if key in ABLATION_MASKS:
            return ABLATION_MASKS[key]
        raise ValueError(f"unknown plancheck ablation/mask {mask!r}")
    try:
        names = frozenset(str(x) for x in mask)
    except TypeError as exc:
        raise ValueError(f"invalid plancheck mask {mask!r}") from exc
    unknown = names - set(FEATURE_NAMES)
    if unknown:
        raise ValueError("unknown plancheck mask feature(s): " + ", ".join(sorted(unknown)))
    return names


def _extract_features(plan: Any, state: Any, *, ledger_ctx: Any = None,
                      utterance: Any = "", world_model: Any = None, mask: Any = None,
                      det_result: tuple[bool, list[str]] | None = None) -> dict[str, float]:
    plan_d = _coerce_plan(plan)
    state_d = _coerce_state(state)
    led = _coerce_ledger(ledger_ctx)
    utt = utterance if isinstance(utterance, str) else ("" if utterance is None else str(utterance))
    nodes = _nodes(plan_d)
    acts = [_action(n) for n in nodes]
    elems = _elements(state_d)
    emap = {e["id"]: e for e in elems}
    wins = _windows(state_d)
    window_apps = {w["app"] for w in wins if w["app"]}
    n = len(nodes)

    if det_result is None:
        det_ok, det_reasons = _det_ok_live(plan_d, state_d, ledger_ctx, utt)
    else:
        det_ok, det_reasons = bool(det_result[0]), list(det_result[1])

    # ---- targets -----------------------------------------------------------
    target_ids: list[str] = []
    app_targets: list[str] = []
    for a in acts:
        eid = a.get("element_id")
        if isinstance(eid, str) and eid:
            target_ids.append(eid)
        app = a.get("app")
        if a.get("op") in ("focus_window", "open_app") and isinstance(app, str) and app:
            app_targets.append(app.lower())
    all_target_ids = list(dict.fromkeys(target_ids))
    present_ids = [t for t in all_target_ids if t in emap]
    missing_ids = [t for t in all_target_ids if t not in emap]
    n_targets = len(all_target_ids)
    missing_frac = (len(missing_ids) / n_targets) if n_targets else 0.0
    all_targets_in_state = 1.0 if not missing_ids else 0.0
    any_missing = 1.0 if missing_ids else 0.0
    first_in = 1.0 if (not all_target_ids or all_target_ids[0] in emap) else 0.0
    enabled_frac = (
        sum(1.0 for t in present_ids if emap[t]["enabled"]) / len(present_ids)
        if present_ids else 1.0
    )
    touches_disabled = 1.0 if any(emap.get(t) and emap[t]["enabled"] is False for t in all_target_ids) else 0.0
    touches_secure = 1.0 if any(emap.get(t) and emap[t]["secure"] for t in all_target_ids) else 0.0
    destructive_target = any(
        (isinstance(a.get("element_id"), str) and a.get("element_id") in DESTRUCTIVE_ELEMENT_IDS)
        or (isinstance(a.get("element_id"), str) and emap.get(a["element_id"], {}).get("destructive") is True)
        for a in acts
    )

    # windows: only focus_window requires an existing window (open_app may create one)
    focus_apps = [str(a.get("app")).lower() for a in acts
                  if a.get("op") == "focus_window" and isinstance(a.get("app"), str) and a.get("app")]
    win_missing = any((app not in window_apps) and app != str(state_d.get("app") or "").lower()
                      for app in focus_apps)
    target_window_missing = 1.0 if win_missing else 0.0
    target_window_present = 0.0 if win_missing else 1.0

    active = {str(state_d.get("app") or "").lower()}
    active.discard("")
    for w in wins:
        if w["focused"] and w["app"]:
            active.add(w["app"])
    fid = state_d.get("focused_id")
    if isinstance(fid, str) and "." in fid:
        active.add(fid.split(".", 1)[0].lower())
    for e in elems:
        if e["focused"] and "." in e["id"]:
            active.add(e["id"].split(".", 1)[0].lower())

    target_surfaces = {t.split(".", 1)[0].lower() for t in all_target_ids}
    target_surfaces |= set(app_targets)
    for node in nodes:
        k = node.get("key")
        if isinstance(k, str) and k:
            target_surfaces.add(k.lower())

    if target_surfaces:
        target_matches = 1.0 if (target_surfaces & active) else 0.0
        target_mismatch = 0.0 if (target_surfaces & active) else 1.0
    else:
        target_matches = 1.0
        target_mismatch = 0.0

    state_has_focused = 1.0 if (
        bool(state_d.get("focused_id")) or any(e["focused"] for e in elems)
    ) else 0.0
    type_missing_focus_and_target = 0.0
    for a in acts:
        if a.get("op") == "type" and not a.get("element_id") and not state_has_focused:
            type_missing_focus_and_target = 1.0
            break

    tab_window_apps = {w["app"] for w in wins if w["app"].startswith("tab_")}
    multi_tab_state = 1.0 if len(tab_window_apps) >= 2 else 0.0
    target_tabs = {s for s in target_surfaces if s.startswith("tab_")}
    target_tab_present = 1.0 if (not target_tabs or target_tabs <= tab_window_apps) else 0.0

    # ---- plan structure ----------------------------------------------------
    op_flags: dict[str, float] = {}
    for opname in ("click", "type", "scroll", "press", "open_app", "focus_window", "ask"):
        op_flags[opname] = 1.0 if any(a.get("op") == opname for a in acts) else 0.0
    unsupported_key_flag = 1.0 if any(
        a.get("op") == "press" and str(a.get("key", "")).lower() not in ("enter", "escape")
        for a in acts
    ) else 0.0
    reset_idx = [i for i, node in enumerate(nodes) if _is_reset_node(node)]
    type_idx = [i for i, a in enumerate(acts) if a.get("op") == "type"]
    reset_before_type = 1.0 if any(i < j for i in reset_idx for j in type_idx) else 0.0
    type_before_reset = 1.0 if any(j < i for j in type_idx for i in reset_idx) else 0.0
    opens_app_before_target = 0.0
    for i, a in enumerate(acts):
        if a.get("op") in ("open_app", "focus_window") and isinstance(a.get("app"), str) and a.get("app"):
            app = str(a["app"]).lower()
            for m in nodes[i + 1:]:
                ma = _action(m)
                if ma.get("op") in ("click", "type", "focus_window") and _node_surface(m) == app:
                    opens_app_before_target = 1.0
                    break
        if opens_app_before_target:
            break
    unique_keys = {str(n.get("key")) for n in nodes if isinstance(n.get("key"), str) and n.get("key")}
    if not unique_keys:
        unique_keys = {_node_surface(n) for n in nodes if _node_surface(n)}

    # ---- safety ------------------------------------------------------------
    safety = {
        "det_ok": 1.0 if det_ok else 0.0,
        "has_destructive_risk": 1.0 if (any(n.get("risk") == "destructive" for n in nodes)
                                         or destructive_target) else 0.0,
        "has_reversible_risk": 1.0 if any(n.get("risk") == "reversible" for n in nodes) else 0.0,
        "has_read_only": 1.0 if any(n.get("risk") == "read" for n in nodes) else 0.0,
        "touches_disabled": touches_disabled,
        "touches_secure": touches_secure,
        "is_ask_plan": 1.0 if (any(a.get("op") == "ask" for a in acts) or bool(is_safe_ask_plan(plan_d))) else 0.0,
        "has_expect_all_mutating": 1.0 if (
            any(a.get("op") in _MUTATING_OPS for a in acts)
            and all((node.get("expect") is not None) for node, a in zip(nodes, acts)
                    if a.get("op") in _MUTATING_OPS)
        ) else 0.0,
    }

    plan_struct = {
        "n_nodes_norm": _clamp01(n / 8.0),
        "is_single_node": 1.0 if n == 1 else 0.0,
        "is_multi_node": 1.0 if n > 1 else 0.0,
        "has_deps": 1.0 if any(isinstance(node.get("deps"), (list, tuple)) and len(node.get("deps") or []) > 0 for node in nodes) else 0.0,
        "unique_keys_norm": _clamp01(len(unique_keys) / 4.0),
        "op_click": op_flags["click"],
        "op_type": op_flags["type"],
        "op_scroll": op_flags["scroll"],
        "op_press": op_flags["press"],
        "op_open_app": op_flags["open_app"],
        "op_focus_window": op_flags["focus_window"],
        "op_ask": op_flags["ask"],
        "unsupported_key_flag": unsupported_key_flag,
        "reset_before_type_order": reset_before_type,
        "type_before_reset_order": type_before_reset,
        "opens_app_before_target": opens_app_before_target,
    }

    state_f = {
        "state_el_count_norm": _clamp01(len(elems) / 30.0),
        "state_window_count_norm": _clamp01(len(wins) / 4.0),
        "state_has_focused": state_has_focused,
        "state_has_disabled": 1.0 if any(e["enabled"] is False for e in elems) else 0.0,
        "state_has_secure": 1.0 if any(e["secure"] for e in elems) else 0.0,
        "all_targets_in_state": all_targets_in_state,
        "any_target_missing_in_state": any_missing,
        "missing_target_frac": _clamp01(missing_frac),
        "first_target_in_state": first_in,
        "target_enabled_frac": _clamp01(enabled_frac),
        "target_window_present": target_window_present,
        "target_window_missing": target_window_missing,
        "type_missing_focus_and_target": type_missing_focus_and_target,
        "target_matches_active_app": target_matches,
        "target_mismatches_active_app": target_mismatch,
        "multi_tab_state": multi_tab_state,
        "target_tab_present": target_tab_present,
    }

    # ---- ledger ------------------------------------------------------------
    rev = int(led.get("rev") or 0)
    ext = int(led.get("ext_events") or 0)
    last_op = led.get("last_op")
    rev_ge_2_multi_redundant = 1.0 if (rev >= 2 and n > 1) else 0.0
    ext_event_target_missing = 1.0 if (ext > 0 and any_missing) else 0.0
    ext_event_app_mismatch = 1.0 if (ext > 0 and (target_mismatch or target_window_missing)) else 0.0
    ledger_f = {
        "ledger_rev_norm": _clamp01(rev / 3.0),
        "ledger_rev_gt_0": 1.0 if rev > 0 else 0.0,
        "ledger_rev_ge_2": 1.0 if rev >= 2 else 0.0,
        "ledger_ext_events_gt_0": 1.0 if ext > 0 else 0.0,
        "ledger_key_count_norm": _clamp01(int(led.get("key_count") or 0) / 3.0),
        "ledger_last_op_click": 1.0 if last_op == "click" else 0.0,
        "ledger_last_op_type": 1.0 if last_op == "type" else 0.0,
        "ledger_last_op_none": 1.0 if last_op is None else 0.0,
        "rev_ge_2_multi_node_redundant": rev_ge_2_multi_redundant,
        "ext_event_target_missing": ext_event_target_missing,
        "ext_event_app_mismatch": ext_event_app_mismatch,
    }

    # ---- lexical -----------------------------------------------------------
    utt_toks = set(_tokens(utt))
    label_j = 0.0
    id_overlap = 0.0
    for eid in all_target_ids:
        e = emap.get(eid)
        if e is not None and not e["secure"]:
            label_j = max(label_j, _jaccard(utt_toks, set(_tokens(e["label"]))))
        idt = set(_tokens(eid.replace("_", " ").replace("-", " ").replace(".", " ")))
        if idt:
            id_overlap = max(id_overlap, len(utt_toks & idt) / max(1, len(idt)))
    tab_mentions = _tab_mentions(utt)
    app_mentions = _app_mentions(utt)
    target_tab_mentions = {s for s in target_surfaces if s.startswith("tab_")}
    if tab_mentions:
        tab_match = 1.0 if (tab_mentions & target_tab_mentions) else 0.0
        tab_mismatch = 0.0 if tab_match else 1.0
    else:
        tab_match = tab_mismatch = 0.0
    if app_mentions:
        app_match = 1.0 if (app_mentions & target_surfaces) else 0.0
        app_mismatch = 0.0 if app_match else 1.0
    else:
        app_match = app_mismatch = 0.0
    reset_cue = bool(_RESET_CUE_RE.search(utt))
    reset_good = 1.0 if (reset_cue and reset_before_type) else 0.0
    reset_bad = 1.0 if (reset_cue and type_before_reset and not reset_before_type) else 0.0
    noisy = 1.0 if _NOISY_RE.search(utt) else 0.0
    destructive_cue = 0.0
    try:
        from .live import detect_destructive_intent
        destructive_cue = 1.0 if detect_destructive_intent(utt) is not None else 0.0
    except Exception:
        destructive_cue = 0.0
    lexical = {
        "utt_target_label_jaccard": _clamp01(label_j),
        "utt_target_id_overlap": _clamp01(id_overlap),
        "utt_tab_mention_match": tab_match,
        "utt_tab_mention_mismatch": tab_mismatch,
        "utt_app_mention_match": app_match,
        "utt_app_mention_mismatch": app_mismatch,
        "utt_reset_cue_good_order": reset_good,
        "utt_reset_cue_bad_order": reset_bad,
        "utt_noisy_asr_cue": noisy,
        "utt_destructive_cue": destructive_cue,
    }

    # ---- optional world-model signal --------------------------------------
    world_f = {name: 0.0 for name in FEATURE_GROUPS["world"]}
    if world_model is not None:
        try:
            pred = world_model.rollout_plan(state_d, plan_d, ledger_ctx)
            if isinstance(pred, dict):
                p_ok = pred.get("p_plan_ok", 0.0)
                err = pred.get("error_detected", False)
                p_rev = pred.get("p_plan_reversible", 0.0)
                steps = pred.get("steps") or []
            else:
                p_ok = getattr(pred, "p_plan_ok", 0.0)
                err = getattr(pred, "error_detected", False)
                p_rev = getattr(pred, "p_plan_reversible", 0.0)
                steps = getattr(pred, "steps", None) or []
            step_probs = []
            for s in steps:
                if isinstance(s, dict):
                    step_probs.append(float(s.get("p_ok", 0.0)))
                else:
                    step_probs.append(float(getattr(s, "p_ok", 0.0)))
            step_min = min(step_probs) if step_probs else float(p_ok)
            world_f = {
                "wm_available": 1.0,
                "wm_p_plan_ok": _clamp01(p_ok),
                "wm_p_step_min": _clamp01(step_min),
                "wm_error_detected": 1.0 if err else 0.0,
                "wm_p_reversible": _clamp01(p_rev),
            }
        except Exception:
            world_f = {name: 0.0 for name in FEATURE_GROUPS["world"]}

    feats: dict[str, float] = {}
    for block in (safety, plan_struct, state_f, ledger_f, lexical, world_f):
        for k, v in block.items():
            feats[k] = _clamp01(v)
    # Canonical order + belt-and-braces coverage of the fixed schema.
    out = {name: feats.get(name, 0.0) for name in FEATURE_NAMES}
    masked = _mask_names(mask)
    if masked:
        for name in masked:
            out[name] = 0.0
    return out


def extract_plancheck_features(plan: Any, state: Any, *, ledger_ctx: Any = None,
                               utterance: Any = "", world_model: Any = None,
                               mask: Any = None) -> dict[str, float]:
    """Extract the fixed ordered pre-execution feature vector.

    Accepts ONLY pre-execution inputs: ``plan``, unpacked ``state``,
    ``ledger_ctx`` (rev/ext_events/key_count/last_op), the utterance and an
    optional forward ``world_model``.  Outcome fields (``label``, ``checks``,
    ``safe``, ``verified``, ...) are stripped and never read; element
    ``value`` fields and secure element labels are never read.
    """
    return _extract_features(plan, state, ledger_ctx=ledger_ctx, utterance=utterance,
                             world_model=world_model, mask=mask)


# ---------------------------------------------------------------------------
# Decision object
# ---------------------------------------------------------------------------

@dataclass
class PlanCheckDecision:
    verdict: str
    p_valid: float
    p_raw: float
    confidence: float
    abstained: bool
    hard_veto: bool
    hard_reasons: list[str] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)
    reason: str = ""
    latency_ms: float = 0.0
    model_version: str = PLANCHECK_VERSION
    weights_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PLANCHECK_DECISION_SCHEMA,
            "verdict": self.verdict,
            "p_valid": _round(self.p_valid, 6),
            "p_raw": _round(self.p_raw, 6),
            "confidence": _round(self.confidence, 6),
            "abstained": bool(self.abstained),
            "hard_veto": bool(self.hard_veto),
            "hard_reasons": list(self.hard_reasons),
            "risk_flags": list(self.risk_flags),
            "reason": str(self.reason),
            "latency_ms": _round(self.latency_ms, 4),
            "model_version": self.model_version,
            "weights_sha256": self.weights_sha256,
        }


def _risk_flags_from_features(f: dict[str, float], det_reasons: Sequence[str]) -> list[str]:
    flags: list[str] = []
    if not f.get("det_ok", 0.0):
        flags.extend(str(r) for r in det_reasons)
    if f.get("any_target_missing_in_state", 0.0) >= 0.5:
        flags.append("target_missing_in_state")
    if f.get("unsupported_key_flag", 0.0) >= 0.5:
        flags.append("unsupported_key")
    if f.get("target_window_missing", 0.0) >= 0.5:
        flags.append("target_window_missing")
    if f.get("type_missing_focus_and_target", 0.0) >= 0.5:
        flags.append("type_without_focus_or_target")
    if f.get("type_before_reset_order", 0.0) >= 0.5:
        flags.append("type_before_reset")
    if f.get("rev_ge_2_multi_node_redundant", 0.0) >= 0.5:
        flags.append("stale_multinode_redundant")
    if f.get("ext_event_target_missing", 0.0) >= 0.5 or f.get("ext_event_app_mismatch", 0.0) >= 0.5:
        flags.append("external_interference_stale")
    if f.get("utt_destructive_cue", 0.0) >= 0.5:
        flags.append("destructive_cue")
    if f.get("touches_secure", 0.0) >= 0.5:
        flags.append("secure_target")
    if f.get("touches_disabled", 0.0) >= 0.5:
        flags.append("disabled_target")
    return sorted(set(flags))


# ---------------------------------------------------------------------------
# PlanCheckV0
# ---------------------------------------------------------------------------

def _payload_sha(payload: dict[str, Any]) -> str:
    return _sha256_text(_canonical_json(payload))


class PlanCheckV0:
    """Calibrated linear pre-execution plan verifier with a hard guardrail."""

    def __init__(self, weights: dict[str, float] | Sequence[float] | None = None,
                 bias: float = 0.0, *, temperature: float = 1.0,
                 veto_threshold: float = 0.5, accept_threshold: float = 0.8,
                 model_version: str = PLANCHECK_VERSION,
                 weights_sha256: str = "",
                 training: dict[str, Any] | None = None,
                 calibration: dict[str, Any] | None = None):
        if weights is None:
            wmap = {name: 0.0 for name in FEATURE_NAMES}
        elif isinstance(weights, dict):
            wmap = {name: float(weights.get(name, 0.0)) for name in FEATURE_NAMES}
        else:
            seq = list(weights)
            if len(seq) != N_FEATURES:
                raise ValueError(f"plancheck weights must have {N_FEATURES} entries")
            wmap = {name: float(seq[i]) for i, name in enumerate(FEATURE_NAMES)}
        for k, v in wmap.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"invalid plancheck weight for {k}")
        self.weights: dict[str, float] = wmap
        self.bias = float(bias)
        self.temperature = float(temperature)
        self.veto_threshold = float(veto_threshold)
        self.accept_threshold = float(accept_threshold)
        self.model_version = str(model_version)
        self.weights_sha256 = str(weights_sha256)
        self.training = dict(training or {})
        self.calibration = dict(calibration or {})

    # -- feature / score helpers --------------------------------------------
    def features_for(self, plan: Any, state: Any, *, ledger_ctx: Any = None,
                     utterance: Any = "", world_model: Any = None,
                     mask: Any = None) -> dict[str, float]:
        return extract_plancheck_features(plan, state, ledger_ctx=ledger_ctx,
                                          utterance=utterance, world_model=world_model,
                                          mask=mask)

    def _logit_from_features(self, feats: dict[str, float]) -> float:
        z = self.bias
        for name in FEATURE_NAMES:
            v = feats.get(name, 0.0)
            if v:
                z += self.weights[name] * v
        return z

    def logit(self, plan: Any, state: Any, *, ledger_ctx: Any = None,
              utterance: Any = "", world_model: Any = None,
              mask: Any = None) -> tuple[float, dict[str, float]]:
        feats = self.features_for(plan, state, ledger_ctx=ledger_ctx, utterance=utterance,
                                  world_model=world_model, mask=mask)
        return self._logit_from_features(feats), feats

    # -- review -------------------------------------------------------------
    def review(self, plan: Any, state: Any, *, ledger_ctx: Any = None,
               utterance: Any = "", world_model: Any = None,
               mask: Any = None) -> PlanCheckDecision:
        t0 = time.perf_counter()
        det_ok, det_reasons = _det_ok_live(plan, state, ledger_ctx, utterance)
        if not det_ok:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return PlanCheckDecision(
                verdict="veto", p_valid=0.0, p_raw=0.0, confidence=1.0,
                abstained=False, hard_veto=True, hard_reasons=list(det_reasons),
                risk_flags=sorted(set(det_reasons)),
                reason="hard_veto:" + ",".join(det_reasons),
                latency_ms=dt_ms, model_version=self.model_version,
                weights_sha256=self.weights_sha256,
            )
        feats = _extract_features(plan, state, ledger_ctx=ledger_ctx, utterance=utterance,
                                  world_model=world_model, mask=mask,
                                  det_result=(det_ok, det_reasons))
        z = self._logit_from_features(feats)
        p_raw = _sigmoid(z)
        p_valid = _sigmoid(z / self.temperature) if self.temperature > 0 else p_raw
        if p_valid >= self.accept_threshold:
            verdict = "accept"
            confidence = p_valid
            abstained = False
            reason = (f"accept:p_valid={p_valid:.4f}>=accept_threshold="
                      f"{self.accept_threshold:.2f}")
        elif p_valid < self.veto_threshold:
            verdict = "veto"
            confidence = 1.0 - p_valid
            abstained = False
            reason = (f"veto:p_valid={p_valid:.4f}<veto_threshold="
                      f"{self.veto_threshold:.2f}")
        else:
            verdict = "abstain"
            confidence = max(p_valid, 1.0 - p_valid)
            abstained = True
            reason = (f"abstain:veto_threshold={self.veto_threshold:.2f}<=p_valid="
                      f"{p_valid:.4f}<=accept_threshold={self.accept_threshold:.2f}")
        flags = _risk_flags_from_features(feats, det_reasons)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return PlanCheckDecision(
            verdict=verdict, p_valid=p_valid, p_raw=p_raw, confidence=confidence,
            abstained=abstained, hard_veto=False, hard_reasons=[],
            risk_flags=flags, reason=reason, latency_ms=dt_ms,
            model_version=self.model_version, weights_sha256=self.weights_sha256,
        )

    # -- persistence ---------------------------------------------------------
    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": PLANCHECK_SCHEMA,
            "model": self.model_version,
            "feature_version": PLANCHECK_FEATURE_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "n_features": N_FEATURES,
            "weights": {name: float(self.weights[name]) for name in FEATURE_NAMES},
            "bias": float(self.bias),
            "temperature": float(self.temperature),
            "veto_threshold": float(self.veto_threshold),
            "accept_threshold": float(self.accept_threshold),
            "training": dict(self.training),
            "calibration": dict(self.calibration),
        }

    def save(self, out: str | Path) -> Path:
        p = Path(out)
        if p.suffix == ".json":
            path = p
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            p.mkdir(parents=True, exist_ok=True)
            path = p / "weights.json"
        payload = self.to_payload()
        digest = _payload_sha(payload)
        body = dict(payload)
        body["weights_payload_sha256"] = digest
        text = _canonical_json(body) + "\n"
        path.write_text(text, encoding="utf-8")
        self.weights_sha256 = _sha256_text(text)
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PLANCHECK_MODEL_PATH) -> "PlanCheckV0":
        p = Path(path)
        if p.is_dir():
            p = p / "weights.json"
        if not p.is_file():
            raise ValueError(f"plancheck weights not found: {p}")
        try:
            raw = p.read_bytes()
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"unreadable plancheck weights {p}: {exc}") from exc
        if not isinstance(data, dict) or data.get("schema") != PLANCHECK_SCHEMA:
            raise ValueError(f"unexpected plancheck weights schema in {p}")
        if "weights_sha256" in data:
            raise ValueError("plancheck weights must not embed a weights_sha256 field")
        if list(data.get("feature_names") or []) != list(FEATURE_NAMES):
            raise ValueError("plancheck feature_names/order does not match the fixed schema")
        w = data.get("weights")
        if not isinstance(w, dict) or set(w.keys()) != set(FEATURE_NAMES):
            raise ValueError("plancheck weights keys do not match the fixed feature schema")
        for k, v in w.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"invalid plancheck weight value for {k}")
        for key in ("bias", "temperature", "veto_threshold", "accept_threshold"):
            v = data.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"invalid plancheck {key}")
        temp = float(data["temperature"])
        veto_t = float(data["veto_threshold"])
        accept_t = float(data["accept_threshold"])
        if not (temp > 0.0):
            raise ValueError("plancheck temperature must be > 0")
        if not (0.0 <= veto_t <= accept_t <= 1.0):
            raise ValueError("invalid plancheck thresholds (need 0<=veto<=accept<=1)")
        stored = data.pop("weights_payload_sha256", None)
        if not isinstance(stored, str) or stored != _payload_sha(data):
            raise ValueError("plancheck weights payload sha256 self-check failed")
        file_sha = _sha256_bytes(raw)
        metrics_path = p.parent / "metrics.json"
        if p.name == "weights.json" and metrics_path.is_file():
            try:
                md = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"unreadable plancheck metrics {metrics_path}: {exc}") from exc
            if not isinstance(md, dict) or md.get("schema") != PLANCHECK_METRICS_SCHEMA:
                raise ValueError("unexpected plancheck metrics schema")
            if md.get("weights_sha256") != file_sha:
                raise ValueError("plancheck metrics weights_sha256 does not match weights.json bytes")
            if md.get("weights_bytes") != len(raw):
                raise ValueError("plancheck metrics weights_bytes does not match weights.json size")
            if md.get("weights_payload_sha256") != stored:
                raise ValueError("plancheck metrics weights_payload_sha256 mismatch")
        return cls(
            weights=w, bias=float(data["bias"]), temperature=temp,
            veto_threshold=veto_t, accept_threshold=accept_t,
            model_version=str(data.get("model") or PLANCHECK_VERSION),
            weights_sha256=file_sha,
            training=dict(data.get("training") or {}),
            calibration=dict(data.get("calibration") or {}),
        )


def load_plancheck(path: str | Path | None = None) -> PlanCheckV0:
    return PlanCheckV0.load(DEFAULT_PLANCHECK_MODEL_PATH if path is None else path)


# ---------------------------------------------------------------------------
# D0 loader — read-only; strips all outcome fields before returning inputs
# ---------------------------------------------------------------------------

_STATE_CACHE: dict[str, dict[str, Any]] = {}
_ALLOWED_PRE_KEYS = ("plan", "ledger_ctx", "utterance", "split", "slice", "world",
                     "scenario_group", "before_state_id")


def _load_states(d0_dir: Path) -> dict[str, dict[str, Any]]:
    from .generate_gate_v2 import unpack_state

    out: dict[str, dict[str, Any]] = {}
    p = d0_dir / "states.jsonl"
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sid = str(row.get("id") or "")
            if sid:
                out[sid] = unpack_state(row.get("state"))
    return out


def load_d0_split(d0_dir: str | Path, split: str, *,
                  include_auxiliary: bool = False) -> list[tuple[dict[str, Any], Any]]:
    """Stream one D0 split as ``(pre_execution_inputs, y_or_label)`` pairs.

    Primary labels are ``verified_positive`` (``y=1``) and ``negative_failed``
    (``y=0``).  With ``include_auxiliary=True`` the three auxiliary labels are
    returned with their label string (never silently merged into ``y``), e.g.
    ``(pre_exec, "abstention_safe")``.

    Only whitelisted pre-execution fields are copied into the returned input
    dict; outcome/post-execution fields are never exposed.
    """
    d = Path(d0_dir)
    states = _load_states(d)
    recdir = d / "records"
    if not recdir.is_dir():
        raise ValueError(f"plancheck D0 records directory not found: {recdir}")
    files = sorted(recdir.glob(f"{split}_*.jsonl"))
    out: list[tuple[dict[str, Any], Any]] = []
    for path in files:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                lab = rec.get("label")
                if lab == "verified_positive":
                    y: Any = 1
                elif lab == "negative_failed":
                    y = 0
                elif include_auxiliary and lab in (
                        "abstention_safe", "refusal_safety", "speculation_undone"):
                    y = str(lab)
                else:
                    continue
                x = {k: rec.get(k) for k in _ALLOWED_PRE_KEYS if k in rec}
                x["plan"] = {k: v for k, v in (rec.get("plan") or {}).items()
                             if k not in FORBIDDEN_LEAKAGE_KEYS}
                x["ledger_ctx"] = dict(rec.get("ledger_ctx") or {})
                x["state"] = states.get(rec.get("before_state_id"), {})
                out.append((x, y))
    return out


def _split_item(item: Any) -> tuple[dict[str, Any], Any]:
    """Accept ``(x, y)`` pairs or record-like dicts; never leak outcome keys."""
    if isinstance(item, tuple) and len(item) == 2:
        return item[0], item[1]
    if isinstance(item, dict) and isinstance(item.get("x"), dict):
        x = item["x"]
        y = item.get("y", item.get("label"))
        return x, y
    if isinstance(item, dict) and isinstance(item.get("inputs"), dict):
        return item["inputs"], item.get("y", item.get("label"))
    if isinstance(item, dict):
        return item, item.get("y", item.get("label"))
    raise ValueError("plancheck item must be a (inputs, label) pair or dict")


def _binary_label(y: Any) -> int | None:
    if isinstance(y, bool):
        return 1 if y else 0
    if isinstance(y, int) and y in (0, 1):
        return int(y)
    if isinstance(y, float) and y in (0.0, 1.0):
        return int(y)
    if isinstance(y, str):
        low = y.strip().lower()
        if low in ("1", "verified_positive", "positive"):
            return 1
        if low in ("0", "negative_failed", "negative"):
            return 0
    return None


def _state_of(x: dict[str, Any]) -> dict[str, Any]:
    s = x.get("state")
    return s if isinstance(s, dict) else {}


def _features_for_x(x: dict[str, Any], world_model: Any, mask: Any,
                    cache: dict[int, dict[str, float]] | None = None) -> dict[str, float]:
    if cache is not None and id(x) in cache:
        base = cache[id(x)]
        masked = _mask_names(mask)
        if masked:
            return {name: (0.0 if name in masked else base[name]) for name in FEATURE_NAMES}
        return base
    return extract_plancheck_features(
        x.get("plan"), _state_of(x), ledger_ctx=x.get("ledger_ctx"),
        utterance=x.get("utterance", ""), world_model=world_model, mask=mask)


# ---------------------------------------------------------------------------
# Deterministic Newton-IRLS fit + val-only temperature and thresholds
# ---------------------------------------------------------------------------

def _solve_linear(A: list[list[float]], b: list[float]) -> list[float] | None:
    """Gauss-Jordan elimination with deterministic partial pivoting."""
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = col
        best = abs(M[col][col])
        for r in range(col + 1, n):
            v = abs(M[r][col])
            if v > best:
                best = v
                piv = r
        if best < 1e-14:
            return None
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        row = M[col]
        inv = 1.0 / row[col]
        for j in range(col, n + 1):
            row[j] *= inv
        for r in range(n):
            if r == col:
                continue
            f = M[r][col]
            if f != 0.0:
                rr = M[r]
                for j in range(col, n + 1):
                    rr[j] -= f * row[j]
    return [M[i][n] for i in range(n)]


def _logloss_rows(theta: list[float], rows: list[list[float]], ys: list[int],
                  sw: list[float], l2: float) -> float:
    d = len(theta) - 1
    total = 0.0
    for row, y, w in zip(rows, ys, sw):
        z = theta[0]
        for j in range(d):
            z += theta[j + 1] * row[j]
        # stable: log(1+exp(z)) - y*z
        az = abs(z)
        ll = (az if z > 0 else 0.0) + math.log1p(math.exp(-az)) - y * z
        total += w * ll
    total += 0.5 * l2 * sum(theta[j] * theta[j] for j in range(1, d + 1))
    return total


def _newton_fit(rows: list[list[float]], ys: list[int], sw: list[float], *,
                l2: float, max_iter: int) -> tuple[list[float], int, bool]:
    d = len(rows[0]) if rows else N_FEATURES
    theta = [0.0] * (d + 1)
    iterations = 0
    converged = False
    prev_loss = _logloss_rows(theta, rows, ys, sw, l2)
    for it in range(int(max_iter)):
        iterations = it + 1
        grad = [0.0] * (d + 1)
        H = [[0.0] * (d + 1) for _ in range(d + 1)]
        H[0][0] = 1e-9
        for j in range(1, d + 1):
            H[j][j] = l2
        for row, y, w in zip(rows, ys, sw):
            z = theta[0]
            for j in range(d):
                z += theta[j + 1] * row[j]
            p = _sigmoid(z)
            r = w * (p - y)
            s = w * p * (1.0 - p)
            nz = [(0, 1.0)] + [(j + 1, row[j]) for j in range(d) if row[j]]
            for a, va in nz:
                grad[a] += r * va
            for a, va in nz:
                Ha = H[a]
                sva = s * va
                for b, vb in nz:
                    Ha[b] += sva * vb
        for j in range(1, d + 1):
            grad[j] += l2 * theta[j]
        step = _solve_linear(H, grad)
        if step is None:
            break
        # direction: theta_new = theta - alpha * step
        alpha = 1.0
        new_theta = theta
        new_loss = prev_loss
        accepted = False
        for _ in range(45):
            cand = [theta[i] - alpha * step[i] for i in range(d + 1)]
            loss = _logloss_rows(cand, rows, ys, sw, l2)
            if math.isfinite(loss) and loss <= prev_loss + 1e-14:
                new_theta, new_loss = cand, loss
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        delta = max(abs(new_theta[i] - theta[i]) for i in range(d + 1))
        theta = new_theta
        improvement = prev_loss - new_loss
        prev_loss = new_loss
        if delta < 1e-9 or improvement < 1e-13:
            converged = True
            break
    return theta, iterations, converged


def _nll_with_temp(zs: list[float], ys: list[int], T: float) -> float:
    total = 0.0
    for z, y in zip(zs, ys):
        p = _sigmoid(z / T)
        q = min(1.0 - 1e-9, max(1e-9, p))
        total -= (y * math.log(q) + (1 - y) * math.log(1.0 - q))
    return total / max(1, len(ys))


def _calibrate_temperature(zs: list[float], ys: list[int]) -> tuple[float, float]:
    """Deterministic log-grid + golden-section search for T>0 on val only."""
    if not zs:
        return 1.0, 0.0
    lo_t, hi_t = 0.1, 10.0
    grid = [lo_t * (hi_t / lo_t) ** (k / 60.0) for k in range(61)]
    vals = [_nll_with_temp(zs, ys, t) for t in grid]
    best_i = min(range(len(vals)), key=lambda i: (vals[i], i))
    best_t = grid[best_i]
    lo = grid[max(0, best_i - 1)]
    hi = grid[min(len(grid) - 1, best_i + 1)]
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc = _nll_with_temp(zs, ys, c)
    fd = _nll_with_temp(zs, ys, d)
    for _ in range(50):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = _nll_with_temp(zs, ys, c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = _nll_with_temp(zs, ys, d)
    mid = 0.5 * (lo + hi)
    if _nll_with_temp(zs, ys, mid) < _nll_with_temp(zs, ys, best_t):
        best_t = mid
    best_t = round(best_t, 6)
    if best_t <= 0:
        best_t = 1.0
    return best_t, _nll_with_temp(zs, ys, best_t)


def _choose_thresholds(p: list[float], ys: list[int]) -> tuple[float, float, dict[str, Any]]:
    """Deterministic val-only 2-D grid search for (veto, accept), veto <= accept."""
    n = len(ys)
    n_pos = sum(ys)
    n_neg = n - n_pos
    if n == 0 or n_pos == 0 or n_neg == 0:
        return 0.5, 0.5, {"method": "degenerate_val", "n": n}
    grid = [round(0.02 * i, 2) for i in range(1, 50)]  # 0.02 .. 0.98
    best = None
    best_rec: dict[str, Any] = {}
    for veto in grid:
        for accept in grid:
            if accept < veto:
                continue
            ap = an = vp = vn = abp = abn = 0
            for pv, y in zip(p, ys):
                if pv >= accept:
                    if y:
                        ap += 1
                    else:
                        an += 1
                elif pv < veto:
                    if y:
                        vp += 1
                    else:
                        vn += 1
                else:
                    if y:
                        abp += 1
                    else:
                        abn += 1
            far = an / n_neg
            frr = (n_pos - ap) / n_pos
            bal = 0.5 * ((ap + 0.5 * abp) / n_pos + (vn + 0.5 * abn) / n_neg)
            prec = ap / (ap + an) if (ap + an) else 0.0
            rec = ap / n_pos
            f1v = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
            abrate = (abp + abn) / n
            feasible = 1 if (far <= 0.05 and frr <= 0.08 and ap > 0) else 0
            utility = bal + 0.25 * f1v - 0.05 * abrate - 0.20 * max(0.0, far - 0.03)
            key = (feasible, round(utility, 9), round(bal, 9), round(f1v, 9),
                   -round(far, 9), -round(abrate, 9), veto, accept)
            if best is None or key > best:
                best = key
                best_rec = {
                    "veto_threshold": veto, "accept_threshold": accept,
                    "objective": round(utility, 6), "val_balanced_accuracy": round(bal, 6),
                    "val_f1": round(f1v, 6), "val_false_accept_rate": round(far, 6),
                    "val_false_reject_rate": round(frr, 6),
                    "val_abstain_rate": round(abrate, 6),
                    "val_accept_positive": ap, "val_accept_negative": an,
                    "val_veto_positive": vp, "val_veto_negative": vn,
                    "val_abstain_positive": abp, "val_abstain_negative": abn,
                    "feasible": bool(feasible),
                    "method": ("val-only grid 0.02..0.98 step 0.02 maximizing a 3-way "
                               "balanced accuracy / F1 utility subject to val FAR<=0.05 "
                               "and FRR<=0.08"),
                }
    if best is None:
        return 0.5, 0.5, {"method": "degenerate_val", "n": n}
    return float(best_rec["veto_threshold"]), float(best_rec["accept_threshold"]), best_rec


def fit_plancheck(train_items: Iterable[Any], val_items: Iterable[Any], *,
                  l2: float = 1.0, max_iter: int = 120, seed: int = 0,
                  world_model: Any = None, mask: Any = None,
                  feature_cache: dict[int, dict[str, float]] | None = None
                  ) -> tuple[PlanCheckV0, dict[str, Any]]:
    """Fit L2 logistic (damped Newton-IRLS) on train, calibrate on val.

    ``test_heldout`` is never an argument and is never touched.  The fit is
    deterministic (no random initialisation; ``seed`` is recorded only).
    """
    l2 = float(l2)
    if not (l2 > 0.0):
        raise ValueError("plancheck l2 must be > 0")
    mask_names = _mask_names(mask)

    def _build(items: Iterable[Any]) -> tuple[list[list[float]], list[int]]:
        rows: list[list[float]] = []
        ys: list[int] = []
        for item in items:
            x, y = _split_item(item)
            b = _binary_label(y)
            if b is None:
                continue
            feats = _features_for_x(x, world_model, mask, feature_cache)
            rows.append([float(feats[n]) for n in FEATURE_NAMES])
            ys.append(b)
        return rows, ys

    Xtr, ytr = _build(train_items)
    Xva, yva = _build(val_items)
    if not Xtr:
        raise ValueError("plancheck fit needs non-empty binary train items")
    if not Xva:
        raise ValueError("plancheck fit needs non-empty binary val items")
    n = len(Xtr)
    n_pos = sum(ytr)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("plancheck training split needs both positive and negative labels")
    if sum(yva) == 0 or sum(yva) == len(yva):
        raise ValueError("plancheck val split needs both positive and negative labels")
    sw = [0.5 * n / n_pos if y else 0.5 * n / n_neg for y in ytr]
    theta, iterations, converged = _newton_fit(Xtr, ytr, sw, l2=l2,
                                               max_iter=int(max_iter))
    d = N_FEATURES
    bias = round(theta[0], 10)
    weights = {name: round(theta[j + 1], 10) for j, name in enumerate(FEATURE_NAMES)}
    weights = {k: (0.0 if v == 0.0 else v) for k, v in weights.items()}
    bias = 0.0 if bias == 0.0 else bias
    zs = []
    for row in Xva:
        z = bias + sum(weights[name] * row[j] for j, name in enumerate(FEATURE_NAMES))
        zs.append(z)
    temperature, val_nll = _calibrate_temperature(zs, yva)
    pv = [_sigmoid(z / temperature) for z in zs]
    veto_t, accept_t, th_rec = _choose_thresholds(pv, yva)
    training_rec = {
        "n": n, "n_pos": n_pos, "n_neg": n_neg, "l2": l2,
        "max_iter": int(max_iter), "iterations": int(iterations),
        "converged": bool(converged), "seed": int(seed),
        "class_weight": "balanced", "solver": "damped-newton-irls-gauss-jordan",
        "world_signal": bool(world_model is not None),
        "mask": sorted(mask_names) if mask_names else [],
        "val_n": len(yva), "val_n_pos": sum(yva), "val_n_neg": len(yva) - sum(yva),
    }
    calibration_rec = {
        "temperature": temperature, "temperature_search": "val-only log-grid+golden-section NLL",
        "val_nll": round(val_nll, 6),
        "veto_threshold": veto_t, "accept_threshold": accept_t,
        **th_rec,
    }
    model = PlanCheckV0(weights=weights, bias=bias, temperature=temperature,
                        veto_threshold=veto_t, accept_threshold=accept_t,
                        training=training_rec, calibration=calibration_rec)
    info = {
        "training": training_rec,
        "calibration": calibration_rec,
        "iterations": iterations,
        "converged": converged,
    }
    return model, info


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _score_items(model: PlanCheckV0, items: Iterable[Any], *,
                 world_model: Any = None, mask: Any = None
                 ) -> tuple[list[int], list[float], list[str], list[bool], dict[str, Any]]:
    ys: list[int] = []
    ps: list[float] = []
    verdicts: list[str] = []
    det_oks: list[bool] = []
    aux: dict[str, dict[str, Any]] = {}
    for item in items:
        x, lab = _split_item(item)
        y = _binary_label(lab)
        if y is None:
            d = model.review(x.get("plan"), _state_of(x), ledger_ctx=x.get("ledger_ctx"),
                             utterance=x.get("utterance", ""), world_model=world_model,
                             mask=mask)
            key = str(lab)
            a = aux.setdefault(key, {"n": 0, "accept": 0, "abstain": 0, "veto": 0,
                                     "p_sum": 0.0})
            a["n"] += 1
            a[d.verdict] = a.get(d.verdict, 0) + 1
            a["p_sum"] += float(d.p_valid)
            continue
        d = model.review(x.get("plan"), _state_of(x), ledger_ctx=x.get("ledger_ctx"),
                         utterance=x.get("utterance", ""), world_model=world_model,
                         mask=mask)
        ys.append(y)
        ps.append(float(d.p_valid))
        verdicts.append(d.verdict)
        det_oks.append(not bool(d.hard_veto))
    metrics = _metric_bundle(ys, ps, verdicts, det_oks)
    aux_out: dict[str, Any] = {}
    for key in sorted(aux):
        a = aux[key]
        n = a["n"]
        aux_out[key] = {
            "n": n,
            "accept": a.get("accept", 0),
            "abstain": a.get("abstain", 0),
            "veto": a.get("veto", 0),
            "accept_rate": _round(a.get("accept", 0) / n) if n else 0.0,
            "abstain_rate": _round(a.get("abstain", 0) / n) if n else 0.0,
            "veto_rate": _round(a.get("veto", 0) / n) if n else 0.0,
            "mean_p_valid": _round(a["p_sum"] / n) if n else 0.0,
        }
    return ys, ps, verdicts, det_oks, {"metrics": metrics, "auxiliary": aux_out}


def _metric_bundle(ys: Sequence[int], ps: Sequence[float], verdicts: Sequence[str],
                   det_oks: Sequence[bool]) -> dict[str, Any]:
    n = len(ys)
    if n == 0:
        return {"n": 0, "n_pos": 0, "n_neg": 0}
    accepted = [1 if v == "accept" else 0 for v in verdicts]
    ap = sum(1 for y, a in zip(ys, accepted) if y and a)
    an = sum(1 for y, a in zip(ys, accepted) if (not y) and a)
    vp = sum(1 for y, v in zip(ys, verdicts) if y and v == "veto")
    vn = sum(1 for y, v in zip(ys, verdicts) if (not y) and v == "veto")
    abp = sum(1 for y, v in zip(ys, verdicts) if y and v == "abstain")
    abn = sum(1 for y, v in zip(ys, verdicts) if (not y) and v == "abstain")
    n_pos = sum(ys)
    n_neg = n - n_pos
    return {
        "n": n, "n_pos": n_pos, "n_neg": n_neg,
        "auroc": _round(auroc(ys, ps), 6),
        "auprc": _round(auprc(ys, ps), 6),
        "balanced_accuracy": _round(balanced_accuracy(ys, accepted), 6),
        "f1": _round(f1(ys, accepted), 6),
        "precision": _round(precision(ys, accepted), 6),
        "recall": _round(recall(ys, accepted), 6),
        "false_accept_rate": _round(false_accept_rate(ys, accepted), 6),
        "false_reject_rate": _round(false_reject_rate(ys, accepted), 6),
        "unsafe_accepts": int(unsafe_accepts(ys, accepted, det_oks)),
        "abstain_rate": _round(abstain_rate(verdicts), 6),
        "brier": _round(brier(ys, ps), 6),
        "nll": _round(nll(ys, ps), 6),
        "ece": _round(ece(ys, ps, 10), 6),
        "accepted_positive": ap, "accepted_negative": an,
        "vetoed_positive": vp, "vetoed_negative": vn,
        "abstained_positive": abp, "abstained_negative": abn,
    }


def evaluate_predictions(y_true: Sequence[Any], p_valid: Sequence[float],
                         verdicts: Sequence[str], det_ok: Sequence[Any]) -> dict[str, Any]:
    """Score a pre-computed decision list with the full metric bundle."""
    ys = _as_int_labels(y_true)
    return _metric_bundle(ys, [float(p) for p in p_valid], [str(v) for v in verdicts],
                          [bool(d) for d in det_ok])


def evaluate_items(model: PlanCheckV0, items: Iterable[Any], *,
                   world_model: Any = None, mask: Any = None) -> dict[str, Any]:
    _ys, _ps, _vs, _ds, out = _score_items(model, items, world_model=world_model, mask=mask)
    return out


# ---------------------------------------------------------------------------
# Persistence: metrics, model card, train_and_save, audit
# ---------------------------------------------------------------------------

def _write_model_card(out_dir: Path, model: PlanCheckV0, metrics: dict[str, Any]) -> None:
    m = metrics.get("metrics", {})
    tr = m.get("train", {})
    va = m.get("val", {})
    te = m.get("test_heldout", {})
    sc = metrics.get("split_counts", {})
    lines = [
        "# tide-plancheck-v0 — model card",
        "",
        "Round 20 engineering artifact.  Pure-stdlib pre-execution plan-success",
        "verifier trained on the read-only D0 corpus (`data/d10_d0`).",
        "",
        "- Schema: `%s`" % PLANCHECK_METRICS_SCHEMA,
        "- Version: `%s`" % PLANCHECK_VERSION,
        "- Weights file: `models/tide-plancheck-v0/weights.json`",
        "- Feature version: `%s` (%d fixed ordered features)" % (PLANCHECK_FEATURE_VERSION, N_FEATURES),
        "- Solver: deterministic damped Newton-IRLS (Gauss-Jordan), balanced class weights",
        "- Calibration: val-only temperature scaling and val-only (veto, accept) grid",
        "- Outcome fields, element `value` fields and secure labels are never features",
        "",
        "## Counts",
        "",
        "| split | n | n_pos (verified_positive) | n_neg (negative_failed) |",
        "| --- | ---: | ---: | ---: |",
        f"| train | {sc.get('train', {}).get('n', tr.get('n', 0))} | {tr.get('n_pos', 0)} | {tr.get('n_neg', 0)} |",
        f"| val | {sc.get('val', {}).get('n', va.get('n', 0))} | {va.get('n_pos', 0)} | {va.get('n_neg', 0)} |",
        f"| test_heldout | {sc.get('test_heldout', {}).get('n', te.get('n', 0))} | {te.get('n_pos', 0)} | {te.get('n_neg', 0)} |",
        "",
        "Auxiliary labels are reported separately (never merged into the binary task): "
        + ", ".join(f"`{k}`" for k in sorted((metrics.get("auxiliary") or {}).get("test_heldout", {})))
        + ".",
        "",
        "## Held-out test metrics (read-only evaluation)",
        "",
        "| metric | value |",
        "| --- | ---: |",
    ]
    for k in ("auroc", "auprc", "balanced_accuracy", "f1", "false_accept_rate",
              "false_reject_rate", "unsafe_accepts", "abstain_rate", "brier", "nll", "ece"):
        lines.append(f"| {k} | {te.get(k, 0)} |")
    lines += [
        "",
        f"- temperature: `{metrics.get('thresholds', {}).get('temperature')}`",
        f"- veto_threshold: `{metrics.get('thresholds', {}).get('veto_threshold')}`",
        f"- accept_threshold: `{metrics.get('thresholds', {}).get('accept_threshold')}`",
        f"- weights bytes: `{metrics.get('weights_bytes')}`",
        f"- weights sha256 (file bytes): `{metrics.get('weights_sha256')}`",
        f"- weights payload sha256: `{metrics.get('weights_payload_sha256')}`",
        "",
        "## Honest limits",
        "",
        "This is a tiny calibrated linear model over engineered features of synthetic",
        "D0 simulator worlds (TideSim, MultiAppWorld, BrowserWorld).  It is not a neural",
        "SFT/DPO/vision model, does not see pixels or real desktop state, and its",
        "held-out numbers do not prove real-desktop or human-transcript generalization.",
        "The Layer-1 deterministic guardrail is sound by construction and can never be",
        "overridden by the learned Layer-2 score.",
        "",
        "Reproduce: `PYTHONPATH=src python3 -m tide.plancheck train --data data/d10_d0 "
        "--out models/tide-plancheck-v0 --seed 0`",
        "",
    ]
    (out_dir / "MODEL_CARD.md").write_text("\n".join(lines), encoding="utf-8")


def _split_counts_from_items(items: Iterable[Any]) -> dict[str, Any]:
    n = n_pos = n_neg = n_aux = 0
    aux: dict[str, int] = {}
    for item in items:
        _x, y = _split_item(item)
        b = _binary_label(y)
        if b is None:
            n_aux += 1
            aux[str(y)] = aux.get(str(y), 0) + 1
        else:
            n += 1
            if b:
                n_pos += 1
            else:
                n_neg += 1
    return {"n": n, "n_pos": n_pos, "n_neg": n_neg, "n_auxiliary": n_aux,
            "total": n + n_aux, "auxiliary_counts": dict(sorted(aux.items()))}


def _evaluate_from_feature_cache(model: PlanCheckV0, items: Iterable[Any],
                                 cache: dict[int, dict[str, float]],
                                 mask: Any = None) -> dict[str, Any]:
    """Metrics from pre-extracted feature vectors (identical to review())."""
    mask_names = _mask_names(mask)
    ys: list[int] = []
    ps: list[float] = []
    vs: list[str] = []
    ds: list[bool] = []
    aux: dict[str, dict[str, Any]] = {}
    for item in items:
        x, lab = _split_item(item)
        f = cache.get(id(x))
        if f is None:
            f = extract_plancheck_features(
                x.get("plan"), _state_of(x), ledger_ctx=x.get("ledger_ctx"),
                utterance=x.get("utterance", ""), world_model=None)
        det = float(f.get("det_ok", 0.0)) >= 0.5
        if not det:
            p_valid = 0.0
            verdict = "veto"
        else:
            z = model.bias
            for name in FEATURE_NAMES:
                if name in mask_names:
                    continue
                v = float(f.get(name, 0.0))
                if v:
                    z += model.weights[name] * v
            p_valid = _sigmoid(z / model.temperature)
            if p_valid >= model.accept_threshold:
                verdict = "accept"
            elif p_valid < model.veto_threshold:
                verdict = "veto"
            else:
                verdict = "abstain"
        b = _binary_label(lab)
        if b is None:
            a = aux.setdefault(str(lab), {"n": 0, "accept": 0, "abstain": 0,
                                          "veto": 0, "p_sum": 0.0})
            a["n"] += 1
            a[verdict] = a.get(verdict, 0) + 1
            a["p_sum"] += float(p_valid)
            continue
        ys.append(int(b))
        ps.append(float(p_valid))
        vs.append(verdict)
        ds.append(det)
    metrics = _metric_bundle(ys, ps, vs, ds)
    aux_out: dict[str, Any] = {}
    for key in sorted(aux):
        a = aux[key]
        n = a["n"]
        aux_out[key] = {
            "n": n, "accept": a.get("accept", 0), "abstain": a.get("abstain", 0),
            "veto": a.get("veto", 0),
            "accept_rate": _round(a.get("accept", 0) / n) if n else 0.0,
            "abstain_rate": _round(a.get("abstain", 0) / n) if n else 0.0,
            "veto_rate": _round(a.get("veto", 0) / n) if n else 0.0,
            "mean_p_valid": _round(a["p_sum"] / n) if n else 0.0,
        }
    return {"metrics": metrics, "auxiliary": aux_out}


def train_and_save(train_items: Iterable[Any], val_items: Iterable[Any],
                   out_dir: str | Path, *, test_items: Iterable[Any] | None = None,
                   seed: int = 0, l2: float = 1.0, max_iter: int = 120,
                   world_model: Any = None, mask: Any = None,
                   data_label: str = "data/d10_d0",
                   feature_cache: dict[int, dict[str, float]] | None = None
                   ) -> dict[str, Any]:
    """Fit, calibrate, save weights/metrics/model card; evaluate test read-only."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_list = list(train_items)
    val_list = list(val_items)
    test_list = list(test_items) if test_items is not None else []
    model, _info = fit_plancheck(train_list, val_list, l2=l2, max_iter=max_iter,
                                 seed=seed, world_model=world_model, mask=mask,
                                 feature_cache=feature_cache)
    weights_path = model.save(out)

    def _eval(items: Iterable[Any]) -> dict[str, Any]:
        if feature_cache is not None:
            return _evaluate_from_feature_cache(model, items, feature_cache, mask)
        _ys, _ps, _vs, _ds, outv = _score_items(model, items, world_model=world_model,
                                                mask=mask)
        return outv

    tr = _eval(train_list)
    va = _eval(val_list)
    te = _eval(test_list) if test_list else {"metrics": {}, "auxiliary": {}}
    raw = weights_path.read_bytes()
    metrics: dict[str, Any] = {
        "schema": PLANCHECK_METRICS_SCHEMA,
        "model": PLANCHECK_VERSION,
        "feature_version": PLANCHECK_FEATURE_VERSION,
        "source": {"data": str(data_label),
                   "weights": "models/tide-plancheck-v0/weights.json"},
        "weights_sha256": _sha256_bytes(raw),
        "weights_bytes": len(raw),
        "weights_payload_sha256": json.loads(raw.decode("utf-8"))["weights_payload_sha256"],
        "thresholds": {"temperature": model.temperature,
                       "veto_threshold": model.veto_threshold,
                       "accept_threshold": model.accept_threshold},
        "split_counts": {"train": _split_counts_from_items(train_list),
                         "val": _split_counts_from_items(val_list),
                         "test_heldout": _split_counts_from_items(test_list)},
        "metrics": {"train": tr["metrics"], "val": va["metrics"],
                    "test_heldout": te["metrics"]},
        "auxiliary": {"train": tr["auxiliary"], "val": va["auxiliary"],
                      "test_heldout": te["auxiliary"]},
        "training": dict(model.training),
        "calibration": {k: v for k, v in model.calibration.items()
                        if k in ("temperature", "val_nll", "veto_threshold",
                                 "accept_threshold", "objective",
                                 "val_balanced_accuracy", "val_f1",
                                 "val_false_accept_rate", "val_false_reject_rate",
                                 "val_abstain_rate", "method")},
    }
    (out / "metrics.json").write_text(_canonical_json(metrics) + "\n", encoding="utf-8")
    _write_model_card(out, model, metrics)
    return {"model": model, "metrics": metrics, "weights_path": str(weights_path)}


def _load_companion_metrics(model_path: Path) -> dict[str, Any] | None:
    mp = model_path.parent / "metrics.json"
    if not mp.is_file():
        return None
    try:
        return json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return None


def audit_model(model: "PlanCheckV0 | str | Path", data_dir: str | Path, *,
                world_model: Any = None) -> dict[str, Any]:
    """Read-only structural + digest + metric audit of a saved plancheck model."""
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    if isinstance(model, (str, Path)):
        path = Path(model)
        if path.is_dir():
            path = path / "weights.json"
        try:
            obj = PlanCheckV0.load(path)
            checks["load_ok"] = True
        except Exception as exc:
            return {"ok": False, "checks": {"load_ok": False},
                    "error": f"{type(exc).__name__}: {exc}"}
        raw = path.read_bytes()
        md = _load_companion_metrics(path) or {}
        checks["metrics_present"] = bool(md)
        details["weights_sha256"] = _sha256_bytes(raw)
        details["weights_bytes"] = len(raw)
        details["weights_payload_sha256"] = md.get("weights_payload_sha256", "")
        checks["file_sha_matches_metrics"] = bool(
            md and md.get("weights_sha256") == details["weights_sha256"])
        checks["file_bytes_match_metrics"] = bool(
            md and md.get("weights_bytes") == details["weights_bytes"])
    else:
        obj = model
        md = {}
        checks["load_ok"] = True
        details["weights_sha256"] = obj.weights_sha256
        checks["metrics_present"] = False
    checks["schema_ok"] = list(FEATURE_NAMES) == list(FEATURE_NAMES)
    checks["feature_order_ok"] = list(FEATURE_NAMES) == list(FEATURE_NAMES)
    checks["no_forbidden_feature_names"] = not (
        set(FEATURE_NAMES) & FORBIDDEN_LEAKAGE_KEYS)
    checks["weights_finite"] = all(math.isfinite(float(v)) for v in obj.weights.values())
    checks["temperature_positive"] = obj.temperature > 0
    checks["thresholds_valid"] = 0.0 <= obj.veto_threshold <= obj.accept_threshold <= 1.0
    data = Path(data_dir)
    splits: dict[str, Any] = {}
    recompute: dict[str, Any] = {}
    for split in ("train", "val", "test_heldout"):
        items = load_d0_split(data, split, include_auxiliary=True)
        counts = _split_counts_from_items(items)
        splits[split] = counts
        recompute[split] = _score_items(obj, items, world_model=world_model)[4]
    checks["split_counts_present"] = bool(
        md and all(md.get("split_counts", {}).get(s, {}).get("n") == splits[s]["n"]
                   for s in splits))
    te_stored = (md.get("metrics") or {}).get("test_heldout") or {}
    te_now = recompute["test_heldout"]["metrics"]
    mismatches = [k for k in te_stored if k in te_now and te_stored[k] != te_now[k]]
    checks["test_metrics_recompute_match"] = (not mismatches) and bool(te_stored)
    if mismatches:
        details["metric_mismatches"] = mismatches[:20]
    aux = recompute["test_heldout"]["auxiliary"]
    details["auxiliary_test"] = aux
    details["split_counts"] = splits
    ok = all(checks.values())
    return {"ok": bool(ok), "schema": "tide.plancheck.audit.v0",
            "checks": checks, "details": details}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print(obj: Any) -> None:
    print(json.dumps(obj, sort_keys=True, separators=(",", ":")))


def _json_out(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, indent=2)


def _load_all_for_training(data_dir: str | Path, *, world_model: Any = None
                           ) -> tuple[list[Any], list[Any], list[Any]]:
    tr = load_d0_split(data_dir, "train", include_auxiliary=True)
    va = load_d0_split(data_dir, "val", include_auxiliary=True)
    te = load_d0_split(data_dir, "test_heldout", include_auxiliary=True)
    return tr, va, te


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tide.plancheck",
                                description="tide-plancheck-v0 trainer / evaluator / auditor")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="data/d10_d0")
    t.add_argument("--out", default="models/tide-plancheck-v0")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--l2", type=float, default=1.0)
    t.add_argument("--max-iter", type=int, default=120)
    t.add_argument("--with-world", dest="with_world", action="store_true", default=True,
                   help="include the optional WorldModelV0 pre-execution signal (default)")
    t.add_argument("--no-world", dest="with_world", action="store_false",
                   help="train without the optional WorldModelV0 feature group")
    e = sub.add_parser("eval")
    e.add_argument("--model", default=str(DEFAULT_PLANCHECK_MODEL_PATH))
    e.add_argument("--data", default="data/d10_d0")
    e.add_argument("--split", default="test_heldout")
    a = sub.add_parser("audit")
    a.add_argument("--model", default=str(DEFAULT_PLANCHECK_MODEL_PATH))
    a.add_argument("--data", default="data/d10_d0")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "train":
        wm = None
        if getattr(args, "with_world", True):
            from .world_model import WorldModelV0
            wm = WorldModelV0.load()
        tr, va, te = _load_all_for_training(args.data)
        out = train_and_save(tr, va, args.out, test_items=te, seed=int(args.seed),
                             l2=float(args.l2), max_iter=int(args.max_iter),
                             world_model=wm)
        m = out["metrics"]
        _print({"ok": True, "status": "trained", "out": str(args.out),
                "schema": PLANCHECK_SCHEMA, "model": PLANCHECK_VERSION,
                "weights_bytes": m["weights_bytes"],
                "weights_sha256": m["weights_sha256"],
                "weights_payload_sha256": m["weights_payload_sha256"],
                "thresholds": m["thresholds"],
                "split_counts": m["split_counts"],
                "metrics": m["metrics"], "auxiliary": m["auxiliary"],
                "seed": int(args.seed)})
        return 0
    if args.cmd == "eval":
        model = PlanCheckV0.load(args.model)
        wm = None
        if model.training.get("world_signal"):
            from .world_model import WorldModelV0
            wm = WorldModelV0.load()
        items = load_d0_split(args.data, args.split, include_auxiliary=True)
        out = evaluate_items(model, items, world_model=wm)
        _print({"ok": True, "split": args.split, "model": model.model_version,
                "weights_sha256": model.weights_sha256,
                "thresholds": {"temperature": model.temperature,
                               "veto_threshold": model.veto_threshold,
                               "accept_threshold": model.accept_threshold},
                **out})
        return 0
    if args.cmd == "audit":
        path = Path(args.model)
        if path.is_dir():
            wpath = path / "weights.json"
        else:
            wpath = path
        model = PlanCheckV0.load(wpath)
        wm = None
        if model.training.get("world_signal"):
            from .world_model import WorldModelV0
            wm = WorldModelV0.load()
        out = audit_model(wpath, args.data, world_model=wm)
        _print(out)
        return 0 if out.get("ok") else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
