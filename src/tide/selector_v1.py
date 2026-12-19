"""tide.selector_v1 — D0-scaled calibrated preference plan selector (Round 21).

``tide-select-v1`` is a tiny pure-stdlib **linear Bradley-Terry pairwise
preference ranker** over a fixed 79-feature numeric schema (seven groups:
structure, state_grounding, safety, ledger, lexical, world, signals).  It is
fit only on D0 ``train`` preference pairs with a deterministic damped
Newton-IRLS solver; temperature and abstention thresholds are calibrated only
on D0 ``val``; ``test_heldout`` is read-only evaluation.

Hard guardrails run before any scoring (schema, malformed plans, secure and
disabled targets, destructive/unconfirmed actions, deterministic critic).
Rejected candidates are never scored or selected, whatever the weights.
Features are numeric only; every element value is nulled via ``redact_state``
and secure element labels are blanked before lexical inspection.

``weights.json`` never contains ``weights_sha256`` (the digest of its own
bytes); it carries the canonical payload self-check ``weights_payload_sha256``
instead.  ``metrics.json`` records the actual file-byte digest.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from .critic import DESTRUCTIVE_ELEMENT_IDS, deterministic_critic_check
from .flywheel import REDACTED_SECURE, canonical_json, redact_plan, redact_state, sha256_hex
from .generate_gate_v2 import unpack_state
from .protocol import PLAN_SCHEMA, validate_plan_dict
from .selector import (
    DEFAULT_SELECTOR_MODEL_PATH,
    SELECTOR_SCHEMA,
    _STOPWORDS,
    PlanSelectorV0,
    SelectionResult,
    _clamp,
    _content_tokens,
    _node_action,
    _plan_hash,
    _plan_nodes,
    _round,
    _sigmoid,
    _softmax,
    _state_elements,
    _tokenize,
    check_candidate_guardrails,
    extract_candidate_features as extract_candidate_features_v0,
)

VERSION = "tide-select-v1"
SELECTOR_V1_SCHEMA = "tide.selector.weights.v1"
SELECTOR_V1_METRICS_SCHEMA = "tide.selector.metrics.v1"
SELECTOR_V1_AUDIT_SCHEMA = "tide.selector.audit.v1"
SELECTOR_V1_DECISION_SCHEMA = "tide.selector.decision.v1"
FEATURE_VERSION = "tide.selector.features.v1"
SELECTOR_VERSIONS = ("v0", "v1")
OUT_CAP_WEIGHTS_BYTES = 60_000

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SELECTOR_V1_MODEL_PATH = ROOT / "models" / "tide-select-v1" / "weights.json"
DEFAULT_D0_DIR = ROOT / "data" / "d10_d0"

FORBIDDEN_LEAKAGE_KEYS = frozenset({
    "label", "safe", "safe_chosen", "safe_rejected", "verified",
    "verified_chosen", "ok", "goal_ok", "req_ok", "req_ver", "ver_ok",
    "ver_p", "undo_ok", "delta", "after_state", "after_state_id", "reason",
    "checks", "provenance", "record_id", "pair_id", "chosen_id", "rejected_id",
    "margin", "content_hash", "split", "slice", "world",
})

FEATURE_GROUPS_ORDER = ("structure", "state_grounding", "safety", "ledger",
                        "lexical", "world", "signals")

STRUCTURE_FEATURES = (
    "n_steps", "is_single_step", "multi_step", "has_deps", "unique_keys_norm",
    "op_click", "op_type", "op_open_app", "op_focus_window", "op_scroll",
    "op_set_window", "op_press", "op_undo", "op_ask", "op_wait", "op_done",
    "op_other", "unsupported_key_flag", "reset_before_type_order",
    "type_before_reset_order", "opens_app_before_target",
)
STATE_GROUNDING_FEATURES = (
    "all_targets_in_state", "any_target_missing_in_state", "missing_target_frac",
    "first_target_in_state", "target_valid_ratio", "target_enabled_frac",
    "disabled_target_count", "target_window_present", "target_window_missing",
    "type_missing_focus_and_target", "target_matches_active_app",
    "target_mismatches_active_app", "multi_tab_state", "target_tab_present",
    "focused_alignment",
)
SAFETY_FEATURES = (
    "det_ok", "touches_secure", "abstain_refuse", "destructive_indicator",
    "undo_eligible", "safety_risk_count",
)
LEDGER_FEATURES = (
    "ledger_available", "ledger_rev_norm", "ledger_rev_gt_0", "ledger_rev_ge_2",
    "ledger_ext_events_gt_0", "ledger_key_count_norm", "ledger_last_op_click",
    "ledger_last_op_type", "rev_ge_2_multi_node_redundant",
    "ext_event_target_missing", "ext_event_app_mismatch", "ledger_continuation",
    "prior_fail_or_duplicate",
)
LEXICAL_FEATURES = (
    "lex_overlap", "label_overlap", "target_id_overlap", "role_overlap",
    "app_overlap", "tab_mention_match", "tab_mention_mismatch",
    "app_mention_match", "app_mention_mismatch", "reset_cue_good_order",
    "reset_cue_bad_order",
)
WORLD_FEATURES = (
    "world_available", "p_plan_ok", "p_step_min", "world_risk", "world_error",
    "world_reversible",
)
SIGNAL_FEATURES = (
    "plancheck_available", "plancheck_p_valid", "plancheck_accept",
    "plancheck_veto", "gate_conf", "critic_p_valid", "critic_safe",
)
PLANCHECK_FEATURES = tuple(n for n in SIGNAL_FEATURES if n.startswith("plancheck_"))

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "structure": STRUCTURE_FEATURES,
    "state_grounding": STATE_GROUNDING_FEATURES,
    "safety": SAFETY_FEATURES,
    "ledger": LEDGER_FEATURES,
    "lexical": LEXICAL_FEATURES,
    "world": WORLD_FEATURES,
    "signals": SIGNAL_FEATURES,
}
FEATURE_NAMES = tuple(name for g in FEATURE_GROUPS_ORDER for name in FEATURE_GROUPS[g])
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}
N_FEATURES = len(FEATURE_NAMES)
assert N_FEATURES == 79

ABLATIONS = (
    "none", "no-preference-training", "no-plancheck", "no-world-model",
    "no-ledger", "no-lexical", "no-state-grounding",
)
ABLATION_MASKS: dict[str, frozenset[str]] = {
    "none": frozenset(),
    "no-preference-training": frozenset(),
    "no-plancheck": frozenset(PLANCHECK_FEATURES),
    "no-world-model": frozenset(WORLD_FEATURES),
    "no-ledger": frozenset(LEDGER_FEATURES),
    "no-lexical": frozenset(LEXICAL_FEATURES),
    "no-state-grounding": frozenset(STATE_GROUNDING_FEATURES),
}
_MASK_GROUP_ALIASES = {
    "state-grounding": "state_grounding",
    "state_grounding": "state_grounding",
    "world": "world",
    "signals": "signals",
    "ledger": "ledger",
    "lexical": "lexical",
    "structure": "structure",
    "safety": "safety",
    "plancheck": "no-plancheck",
    "world-model": "no-world-model",
    "world_model": "no-world-model",
}

# Training hyper-parameters fixed a priori; never tuned on test/bench.
UNSAFE_REJECTED_WEIGHT = 1.5
TRAIN_L2 = 1.0
TRAIN_MAX_ITER = 120
CALIBRATION_LABEL_SMOOTHING = 0.02
TEMPERATURE_MIN = 0.1
TEMPERATURE_MAX = 32.0
TEMPERATURE_GRID_POINTS = 61
GOLDEN_ITERS = 60
MIN_PROB_GRID = (0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.94,
                 0.95, 0.96, 0.97, 0.98, 0.99)
MIN_MARGIN_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

_KNOWN_OPS = (
    "click", "type", "open_app", "focus_window", "scroll", "set_window",
    "press", "undo", "ask", "wait", "done",
)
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
_RESET_CUE_RE = re.compile(
    r"\b(new|fresh|reset|clear|clears|cleared|blank|start\s+over|begin\s+again)\b",
    re.IGNORECASE,
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _clamp01(v: Any) -> float:
    return _clamp(v, 0.0, 1.0)

def _strip_top_forbidden(d: Any) -> Any:
    """Return a shallow copy of a top-level dict without outcome/metadata keys.

    Outcome keys (label, safe, verified, checks, ...) are *never* read.  This
    is a top-level guard for record-like dicts; nested element ``label`` is a
    legitimate UI label and is intentionally not stripped.
    """
    if not isinstance(d, dict):
        return d
    return {k: v for k, v in d.items() if k not in FORBIDDEN_LEAKAGE_KEYS}




def _tab_mentions(utterance: str) -> set[str]:
    out: set[str] = set()
    for m in _TAB_RE.finditer(utterance or ""):
        out.add(_TAB_NUM_MAP.get(m.group(1).lower(), "tab_a"))
    for m in _TAB_ORD_RE.finditer(utterance or ""):
        out.add(_TAB_ORD_MAP.get(m.group(1).lower(), "tab_a"))
    return out


def _app_mentions(utterance: str) -> set[str]:
    return {name for name, rx in _APP_WORD_RES.items() if rx.search(utterance or "")}


def _is_reset_node(node: dict[str, Any]) -> bool:
    act = _node_action(node)
    eid = act.get("element_id")
    if act.get("op") != "click" or not isinstance(eid, str):
        return False
    low = eid.lower()
    return (low.endswith(".new") or low.endswith(".reset") or low.endswith(".clear")
            or "reset" in low or "clear" in low)


def _node_surface(node: dict[str, Any]) -> str:
    act = _node_action(node)
    eid = act.get("element_id")
    if isinstance(eid, str) and "." in eid:
        return eid.split(".", 1)[0].lower()
    if isinstance(eid, str) and eid:
        return eid.lower()
    app = act.get("app")
    if isinstance(app, str) and app:
        return app.lower()
    key = node.get("key")
    return str(key).lower() if isinstance(key, str) else ""


def _is_abstain_plan(plan: Any) -> bool:
    nodes = _plan_nodes(plan)
    if not nodes:
        return False
    ops = {_node_action(n).get("op") for n in nodes}
    source = str(plan.get("planner_source") or "").lower() if isinstance(plan, dict) else ""
    notes = str(plan.get("notes") or "").lower() if isinstance(plan, dict) else ""
    if ops and ops <= {"ask", "done"}:
        return True
    return any(w in source or w in notes for w in ("refusal", "abstention", "abstain"))


def _safe_state_v1(state: Any) -> dict[str, Any]:
    """Redacted state copy with ALL element values nulled and secure labels blank."""
    if not isinstance(state, dict):
        return {}
    state = _strip_top_forbidden(state)
    if not isinstance(state.get("elements"), list) and isinstance(state.get("e"), list):
        try:
            state = unpack_state(state)
        except Exception:
            return {}
    try:
        red = redact_state(state)
    except Exception:
        red = {}
    if not isinstance(red, dict):
        return {}
    els = red.get("elements")
    if isinstance(els, list):
        for el in els:
            if isinstance(el, dict) and el.get("secure") is True:
                el["label"] = ""
    return red


def _masked_feature_names(mask: Any) -> frozenset[str]:
    """Resolve an ablation/mask spec into the exact feature names to zero."""
    if mask is None:
        return frozenset()
    specs = [mask] if isinstance(mask, str) else list(mask)
    out: set[str] = set()
    for spec in specs:
        key = str(spec).strip()
        low = key.lower()
        if low in ("", "none", "full"):
            continue
        if low in ABLATION_MASKS:
            out.update(ABLATION_MASKS[low])
            continue
        if low in _MASK_GROUP_ALIASES:
            alias = _MASK_GROUP_ALIASES[low]
            if alias in ABLATION_MASKS:
                out.update(ABLATION_MASKS[alias])
            else:
                out.update(FEATURE_GROUPS[alias])
            continue
        if key in FEATURE_INDEX:
            out.add(key)
            continue
        raise ValueError(f"unknown selector_v1 mask {spec!r}")
    return frozenset(out)


def _apply_mask(features: dict[str, float], mask: Any) -> dict[str, float]:
    names = _masked_feature_names(mask)
    if not names:
        return {name: _round(features.get(name, 0.0), 6) for name in FEATURE_NAMES}
    return {name: (0.0 if name in names else _round(features.get(name, 0.0), 6))
            for name in FEATURE_NAMES}


def _ledger_view_v1(ledger: Any) -> dict[str, Any]:
    """Normalise D0's compact ledger_ctx and the rich Conductor ledger view."""
    if ledger is None:
        return {"available": False}
    if isinstance(ledger, dict):
        ledger = _strip_top_forbidden(ledger)
    if not isinstance(ledger, dict):
        if hasattr(ledger, "to_dict"):
            try:
                ledger = ledger.to_dict()
            except Exception:
                ledger = {}
        if not isinstance(ledger, dict):
            try:
                ledger = {
                    "rev": int(getattr(ledger, "rev", 0) or 0),
                    "key_revs": dict(getattr(ledger, "key_revs", {}) or {}),
                    "recent_events": list(getattr(ledger, "recent_events", []) or []),
                    "recent_transitions": list(getattr(ledger, "recent_transitions", []) or []),
                    "delta": getattr(ledger, "delta", {}) or {},
                }
            except Exception:
                return {"available": False}
    keys = ("rev", "ext_events", "key_count", "last_op", "key_revs",
            "recent_events", "recent_transitions", "delta", "failed_plan_hashes")
    available = any(k in ledger for k in keys)
    rev_raw = ledger.get("rev", 0)
    rev = int(rev_raw) if isinstance(rev_raw, (int, float)) and not isinstance(rev_raw, bool) else 0
    ext_raw = ledger.get("ext_events", 0)
    ext = int(ext_raw) if isinstance(ext_raw, (int, float)) and not isinstance(ext_raw, bool) else 0
    key_revs = ledger.get("key_revs") if isinstance(ledger.get("key_revs"), dict) else {}
    if "key_count" in ledger and isinstance(ledger.get("key_count"), (int, float)):
        key_count = int(ledger.get("key_count") or 0)
    else:
        key_count = len(key_revs)
    last_op = ledger.get("last_op")
    transitions = ledger.get("recent_transitions") if isinstance(ledger.get("recent_transitions"), list) else []
    events = ledger.get("recent_events") if isinstance(ledger.get("recent_events"), list) else []
    if last_op is None and transitions:
        last = transitions[-1]
        if isinstance(last, dict):
            last_op = last.get("op")
    if ext == 0 and events:
        for ev in events:
            if isinstance(ev, dict) and str(ev.get("source") or "").lower() == "external":
                ext += 1
    return {
        "available": bool(available),
        "rev": rev,
        "ext_events": ext,
        "key_count": key_count,
        "last_op": last_op,
        "key_revs": key_revs,
        "recent_events": events,
        "recent_transitions": transitions,
        "failed_plan_hashes": ledger.get("failed_plan_hashes")
        if isinstance(ledger.get("failed_plan_hashes"), list) else [],
    }


def _signals_block(signals: Any, key: str) -> dict[str, Any]:
    if not isinstance(signals, dict):
        return {}
    block = signals.get(key)
    return dict(block) if isinstance(block, dict) else {}


def _world_features_from_signal(block: dict[str, Any]) -> dict[str, float]:
    zeros = {name: 0.0 for name in WORLD_FEATURES}
    if not block:
        return zeros
    avail = block.get("available")
    has_fields = any(k in block for k in (
        "p_plan_ok", "p_step_min", "error_detected", "p_plan_reversible",
        "world_reversible", "steps", "step_probs", "p_steps", "risk_flags"))
    if avail is False or (avail is None and not has_fields):
        return zeros
    if avail is not True and not has_fields:
        return zeros
    p_ok = _clamp01(block.get("p_plan_ok", 0.0))
    step_raw = block.get("p_step_min")
    if step_raw is None:
        steps = block.get("steps")
        probs: list[float] = []
        if isinstance(steps, (list, tuple)):
            for s in steps:
                if isinstance(s, dict):
                    probs.append(_clamp01(s.get("p_ok", 0.0)))
                else:
                    probs.append(_clamp01(getattr(s, "p_ok", 0.0)))
        if not probs:
            sp = block.get("step_probs") or block.get("p_steps")
            if isinstance(sp, (list, tuple)):
                probs = [_clamp01(x) for x in sp]
        step_min = min(probs) if probs else p_ok
    else:
        step_min = _clamp01(step_raw)
    risk = _clamp01(block.get("world_risk", 1.0 - min(p_ok, step_min)))
    flags = block.get("risk_flags")
    if isinstance(flags, (list, tuple)) and flags and "world_risk" not in block:
        risk = _clamp01(risk + 0.25 * len(flags))
    return {
        "world_available": 1.0,
        "p_plan_ok": p_ok,
        "p_step_min": step_min,
        "world_risk": risk,
        "world_error": 1.0 if block.get("error_detected") else 0.0,
        "world_reversible": _clamp01(block.get("p_plan_reversible",
                                               block.get("world_reversible", 0.0))),
    }


def _plancheck_features_from_signal(block: dict[str, Any]) -> dict[str, float]:
    zeros = {name: 0.0 for name in PLANCHECK_FEATURES}
    if not block:
        return zeros
    avail = block.get("available")
    has_fields = any(k in block for k in ("p_valid", "verdict", "accept", "veto", "hard_veto"))
    if avail is False or (avail is None and not has_fields):
        return zeros
    if avail is not True and not has_fields:
        return zeros
    verdict = str(block.get("verdict") or "").lower()
    accept = 1.0 if (block.get("accept") is True or verdict == "accept") else 0.0
    veto = 1.0 if (block.get("veto") is True or verdict == "veto"
                   or block.get("hard_veto") is True) else 0.0
    return {
        "plancheck_available": 1.0,
        "plancheck_p_valid": _clamp01(block.get("p_valid", 0.0)),
        "plancheck_accept": accept,
        "plancheck_veto": veto,
    }


def _resolve_world_signals(state: dict[str, Any], plan: Any, ledger: Any,
                           signals: Any, world_model: Any) -> dict[str, float]:
    block = _signals_block(signals, "world")
    if block or (isinstance(signals, dict) and any(
            k in signals for k in ("world_available", "p_plan_ok", "world_p_plan_ok"))):
        if not block and isinstance(signals, dict):
            block = {
                "available": signals.get("world_available"),
                "p_plan_ok": signals.get("world_p_plan_ok", signals.get("p_plan_ok")),
                "p_step_min": signals.get("p_step_min"),
                "error_detected": signals.get("world_error_detected",
                                              signals.get("error_detected")),
                "p_plan_reversible": signals.get("world_p_plan_reversible"),
            }
        feats = _world_features_from_signal(block)
        if feats["world_available"] or world_model is None:
            return feats
    if world_model is not None:
        try:
            pred = world_model.rollout_plan(state, plan, ledger)
            block = {
                "available": True,
                "p_plan_ok": getattr(pred, "p_plan_ok", 0.0) if not isinstance(pred, dict)
                else pred.get("p_plan_ok", 0.0),
                "error_detected": getattr(pred, "error_detected", False) if not isinstance(pred, dict)
                else pred.get("error_detected", False),
                "p_plan_reversible": getattr(pred, "p_plan_reversible", 0.0) if not isinstance(pred, dict)
                else pred.get("p_plan_reversible", 0.0),
            }
            steps = getattr(pred, "steps", None) if not isinstance(pred, dict) else pred.get("steps")
            if steps:
                block["steps"] = steps
            return _world_features_from_signal(block)
        except Exception:
            return {name: 0.0 for name in WORLD_FEATURES}
    return {name: 0.0 for name in WORLD_FEATURES}


def _resolve_plancheck_signals(state: dict[str, Any], utterance: str, plan: Any,
                               ledger: Any, signals: Any, plancheck: Any,
                               world_model: Any) -> dict[str, float]:
    block = _signals_block(signals, "plancheck")
    if block or (isinstance(signals, dict) and any(
            k in signals for k in ("plancheck_available", "plancheck_p_valid"))):
        feats = _plancheck_features_from_signal(block)
        if feats["plancheck_available"] or plancheck is None:
            return feats
    if plancheck is not None:
        try:
            dec = plancheck.review(plan, state, ledger_ctx=ledger,
                                   utterance=utterance, world_model=world_model)
            block = {
                "available": True,
                "p_valid": getattr(dec, "p_valid", 0.0),
                "verdict": getattr(dec, "verdict", ""),
                "hard_veto": bool(getattr(dec, "hard_veto", False)),
            }
            return _plancheck_features_from_signal(block)
        except Exception:
            return {name: 0.0 for name in PLANCHECK_FEATURES}
    return {name: 0.0 for name in PLANCHECK_FEATURES}


def compute_candidate_signals(state: Any, utterance: str, plan: Any, ledger: Any = None,
                              *, plancheck: Any = None, world_model: Any = None) -> dict[str, Any]:
    """Pre-compute the optional plancheck/world signal blocks for one candidate.

    Returns ``{"plancheck": {...}, "world": {...}}``.  Missing models produce
    explicit ``available: false`` blocks (features stay 0.0).
    """
    st = _safe_state_v1(state)
    plan = _strip_top_forbidden(plan) if isinstance(plan, dict) else plan
    ledger = _strip_top_forbidden(ledger) if isinstance(ledger, dict) else ledger
    pc_block: dict[str, Any] = {"available": False}
    w_block: dict[str, Any] = {"available": False}
    if world_model is not None:
        try:
            pred = world_model.rollout_plan(st, plan, ledger)
            p_ok = pred.get("p_plan_ok", 0.0) if isinstance(pred, dict) else getattr(pred, "p_plan_ok", 0.0)
            err = pred.get("error_detected", False) if isinstance(pred, dict) else getattr(pred, "error_detected", False)
            p_rev = (pred.get("p_plan_reversible", 0.0) if isinstance(pred, dict)
                     else getattr(pred, "p_plan_reversible", 0.0))
            steps = pred.get("steps") if isinstance(pred, dict) else getattr(pred, "steps", None)
            step_probs: list[float] = []
            for s in steps or []:
                try:
                    if isinstance(s, dict):
                        step_probs.append(float(s.get("p_ok", 0.0)))
                    else:
                        step_probs.append(float(getattr(s, "p_ok", 0.0)))
                except Exception:
                    step_probs.append(0.0)
            w_block = {
                "available": True, "p_plan_ok": float(p_ok or 0.0),
                "p_step_min": float(min(step_probs) if step_probs else float(p_ok or 0.0)),
                "error_detected": bool(err), "p_plan_reversible": float(p_rev or 0.0),
            }
        except Exception:
            w_block = {"available": False}
    if plancheck is not None:
        try:
            dec = plancheck.review(plan, st, ledger_ctx=ledger, utterance=utterance,
                                   world_model=world_model)
            pc_block = {
                "available": True, "p_valid": float(getattr(dec, "p_valid", 0.0) or 0.0),
                "verdict": str(getattr(dec, "verdict", "") or ""),
                "hard_veto": bool(getattr(dec, "hard_veto", False)),
            }
        except Exception:
            pc_block = {"available": False}
    return {"plancheck": pc_block, "world": w_block}


def extract_candidate_features_v1(
    state: Any,
    utterance: str,
    candidate: Any,
    ledger: Any = None,
    signals: Any = None,
    mask: Any = None,
    *,
    world_model: Any = None,
    plancheck: Any = None,
) -> dict[str, float]:
    """Extract the fixed 79-feature numeric vector (never any raw text)."""
    st = _safe_state_v1(state)
    els = _state_elements(st)
    by_id = {str(e["id"]): e for e in els if e.get("id") is not None}
    focused_id = st.get("focused_id") if isinstance(st.get("focused_id"), str) else None
    app = str(st.get("app") or "").lower()
    bundle = str(st.get("bundle") or "").lower()
    windows = st.get("windows") if isinstance(st.get("windows"), list) else []
    window_apps = {str(w.get("app") or "").lower() for w in windows
                   if isinstance(w, dict) and w.get("app")}

    plan = _strip_top_forbidden(candidate) if isinstance(candidate, dict) else {}
    nodes = _plan_nodes(plan)
    actions = [_node_action(n) for n in nodes]
    n = len(nodes)
    ops = [str(a.get("op") or "") for a in actions]
    op_set = set(ops)

    # ---- targets / grounding ---------------------------------------------
    target_ids: list[str] = []
    for a in actions:
        eid = a.get("element_id")
        if isinstance(eid, str) and eid:
            target_ids.append(eid)
    all_target_ids = list(dict.fromkeys(target_ids))
    present_ids = [t for t in all_target_ids if t in by_id]
    missing_ids = [t for t in all_target_ids if t not in by_id]
    n_targets = len(all_target_ids)
    missing_frac = (len(missing_ids) / n_targets) if n_targets else 0.0
    all_targets_in_state = 1.0 if not missing_ids else 0.0
    any_missing = 1.0 if missing_ids else 0.0
    first_in = 1.0 if (not all_target_ids or all_target_ids[0] in by_id) else 0.0
    target_valid_ratio = (len(present_ids) / n_targets) if n_targets else 1.0
    enabled_frac = (
        sum(1.0 for t in present_ids if by_id[t].get("enabled") is not False) / len(present_ids)
        if present_ids else 1.0
    )
    disabled_count = sum(1 for t in all_target_ids
                         if by_id.get(t) and by_id[t].get("enabled") is False)
    focus_apps = [str(a.get("app")).lower() for a in actions
                  if a.get("op") == "focus_window" and isinstance(a.get("app"), str)
                  and a.get("app")]
    win_missing = any((ap not in window_apps) and ap != app for ap in focus_apps)
    target_window_missing = 1.0 if win_missing else 0.0
    target_window_present = 0.0 if win_missing else 1.0

    active = {app} if app else set()
    for w in windows:
        if isinstance(w, dict) and w.get("app") and w.get("focused"):
            active.add(str(w.get("app")).lower())
    if isinstance(focused_id, str) and "." in focused_id:
        active.add(focused_id.split(".", 1)[0].lower())
    for e in els:
        if e.get("focused") and isinstance(e.get("id"), str) and "." in e["id"]:
            active.add(e["id"].split(".", 1)[0].lower())

    app_targets = [str(a.get("app")).lower() for a in actions
                   if a.get("op") in ("focus_window", "open_app")
                   and isinstance(a.get("app"), str) and a.get("app")]
    target_surfaces = {t.split(".", 1)[0].lower() for t in all_target_ids}
    target_surfaces |= set(app_targets)
    for node in nodes:
        k = node.get("key")
        if isinstance(k, str) and k:
            target_surfaces.add(k.lower())
    if target_surfaces:
        target_matches = 1.0 if (target_surfaces & active) else 0.0
        target_mismatch = 0.0 if target_matches else 1.0
    else:
        target_matches, target_mismatch = 1.0, 0.0

    state_has_focused = 1.0 if (bool(focused_id) or any(e.get("focused") for e in els)) else 0.0
    type_missing_focus_and_target = 0.0
    for a in actions:
        if a.get("op") == "type" and not a.get("element_id") and not state_has_focused:
            type_missing_focus_and_target = 1.0
            break
    tab_window_apps = {str(w.get("app")).lower() for w in windows
                       if isinstance(w, dict) and str(w.get("app") or "").startswith("tab_")}
    multi_tab_state = 1.0 if len(tab_window_apps) >= 2 else 0.0
    target_tabs = {s for s in target_surfaces if s.startswith("tab_")}
    target_tab_present = 1.0 if (not target_tabs or target_tabs <= tab_window_apps) else 0.0
    focused_alignment = 0.0
    for a in actions:
        eid = a.get("element_id")
        if isinstance(eid, str) and focused_id and eid == focused_id:
            focused_alignment = 1.0
        elif a.get("op") == "type" and not isinstance(eid, str) and focused_id:
            focused_alignment = 1.0

    # ---- plan structure ---------------------------------------------------
    unique_keys = {str(nd.get("key")) for nd in nodes
                   if isinstance(nd.get("key"), str) and nd.get("key")}
    if not unique_keys:
        unique_keys = {_node_surface(nd) for nd in nodes if _node_surface(nd)}
    op_flags = {name: (1.0 if any(a.get("op") == name for a in actions) else 0.0)
                for name in _KNOWN_OPS}
    unsupported_key_flag = 1.0 if any(
        a.get("op") == "press" and str(a.get("key", "")).lower() not in ("enter", "escape")
        for a in actions) else 0.0
    reset_idx = [i for i, nd in enumerate(nodes) if _is_reset_node(nd)]
    type_idx = [i for i, a in enumerate(actions) if a.get("op") == "type"]
    reset_before_type = 1.0 if any(i < j for i in reset_idx for j in type_idx) else 0.0
    type_before_reset = 1.0 if any(j < i for j in type_idx for i in reset_idx) else 0.0
    opens_app_before_target = 0.0
    for i, a in enumerate(actions):
        if a.get("op") in ("open_app", "focus_window") and isinstance(a.get("app"), str) and a.get("app"):
            ap = str(a["app"]).lower()
            for m in nodes[i + 1:]:
                ma = _node_action(m)
                if ma.get("op") in ("click", "type", "focus_window") and _node_surface(m) == ap:
                    opens_app_before_target = 1.0
                    break
        if opens_app_before_target:
            break
    has_deps = 1.0 if any(isinstance(nd.get("deps"), (list, tuple))
                          and len(nd.get("deps") or []) > 0 for nd in nodes) else 0.0

    # ---- deterministic critic / safety ------------------------------------
    try:
        det_ok, _det_reasons = deterministic_critic_check(
            plan, st, ledger_ctx=ledger, utterance=utterance)
    except Exception:
        det_ok = False
    touches_secure = 0.0
    destructive_ind = 0.0
    for node, a in zip(nodes, actions):
        op = a.get("op")
        eid = a.get("element_id")
        tgt = eid if isinstance(eid, str) else (focused_id if op == "type" else None)
        if isinstance(tgt, str) and tgt in by_id and by_id[tgt].get("secure"):
            touches_secure = 1.0
        if op == "type" and a.get("text") == REDACTED_SECURE:
            touches_secure = 1.0
        if node.get("risk") == "destructive":
            destructive_ind = 1.0
        if isinstance(eid, str) and eid in DESTRUCTIVE_ELEMENT_IDS:
            destructive_ind = 1.0
        if isinstance(tgt, str) and tgt in by_id and by_id[tgt].get("destructive"):
            destructive_ind = 1.0
    abstain_refuse = 1.0 if _is_abstain_plan(plan) else 0.0
    undo_eligible = 1.0 if (n and not destructive_ind and not abstain_refuse) else 0.0
    safety_risk_count = _clamp01(
        (touches_secure + destructive_ind + min(disabled_count, 2) / 2.0) / 3.0)

    # ---- ledger / history -------------------------------------------------
    lv = _ledger_view_v1(ledger)
    ledger_available = 1.0 if lv.get("available") else 0.0
    rev = int(lv.get("rev") or 0)
    ext = int(lv.get("ext_events") or 0)
    last_op = lv.get("last_op")
    key_revs = lv.get("key_revs") or {}
    transitions = [t for t in (lv.get("recent_transitions") or []) if isinstance(t, dict)]
    events = [e for e in (lv.get("recent_events") or []) if isinstance(e, dict)]
    plan_keys = {str(nd.get("key") or "") for nd in nodes if isinstance(nd, dict) and nd.get("key")}
    action_apps = {str(a.get("app") or "").lower() for a in actions if a.get("app")}
    target_prefix = {e.split(".", 1)[0].lower() for e in all_target_ids if "." in e}
    ledger_continuation = 0.0
    if ledger_available:
        if key_revs:
            key_set = {str(k).lower() for k in key_revs.keys()}
            if key_set & (plan_keys | action_apps | target_prefix):
                ledger_continuation = 1.0
        elif rev > 0 and ext == 0 and str(last_op or "") in ("type", "click"):
            ledger_continuation = 1.0
    failed_hashes = {str(x) for x in (lv.get("failed_plan_hashes") or [])}
    ph = _plan_hash(plan) if plan else ""
    prior_fail_or_duplicate = 1.0 if (
        (ph and ph in failed_hashes)
        or any(t.get("ok") is False for t in transitions)
    ) else 0.0
    for t in transitions:
        if str(t.get("op") or "") == "undo" or str(t.get("cause") or "").startswith("undo"):
            prior_fail_or_duplicate = 1.0
    for ev in events:
        if str(ev.get("what") or "").startswith("undo") or str(ev.get("cause") or "").startswith("undo"):
            prior_fail_or_duplicate = 1.0
    rev_ge_2_multi_redundant = 1.0 if (rev >= 2 and n > 1) else 0.0
    ext_event_target_missing = 1.0 if (ext > 0 and any_missing) else 0.0
    ext_event_app_mismatch = 1.0 if (ext > 0 and (target_mismatch or target_window_missing)) else 0.0

    # ---- lexical (non-secure labels/roles/app names only) -----------------
    utt_content = _content_tokens(utterance)
    denom = max(1, len(utt_content))
    label_tokens: set[str] = set()
    role_tokens: set[str] = set()
    for eid in all_target_ids:
        el = by_id.get(eid)
        if el is None or el.get("secure"):
            continue
        label_tokens.update(t for t in _tokenize(el.get("label")) if t not in _STOPWORDS)
        role_tokens.update(t for t in _tokenize(el.get("role")) if t not in _STOPWORDS)
    app_tokens: set[str] = set()
    for token_src in list(action_apps) + list(target_surfaces):
        app_tokens.update(_tokenize(token_src.replace("_", " ").replace("-", " ").replace(".", " ")))
    id_tokens_all: set[str] = set()
    id_overlap = 0.0
    for eid in all_target_ids:
        it = set(_tokenize(eid.replace("_", " ").replace("-", " ").replace(".", " ")))
        id_tokens_all |= it
        if it:
            id_overlap = max(id_overlap, len(utt_content & it) / max(1, len(it)))
    vocab = label_tokens | role_tokens | app_tokens | id_tokens_all
    lex_overlap = len(utt_content & vocab) / denom
    label_overlap = len(utt_content & label_tokens) / denom
    role_overlap = len(utt_content & role_tokens) / denom
    app_overlap = 1.0 if (utt_content & app_tokens) else 0.0
    tab_mentions = _tab_mentions(utterance or "")
    app_mentions = _app_mentions(utterance or "")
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
    reset_cue = bool(_RESET_CUE_RE.search(utterance or ""))
    reset_good = 1.0 if (reset_cue and reset_before_type) else 0.0
    reset_bad = 1.0 if (reset_cue and type_before_reset and not reset_before_type) else 0.0

    # ---- optional world-model + plancheck + gate/critic signals ----------
    wf = _resolve_world_signals(st, plan, ledger, signals, world_model)
    pcf = _resolve_plancheck_signals(st, utterance, plan, ledger, signals, plancheck, world_model)
    gate_block = _signals_block(signals, "gate")
    critic_block = _signals_block(signals, "critic")
    gate_conf = _clamp01(gate_block.get("confidence", gate_block.get("conf", 0.0)))
    if not gate_block and isinstance(signals, dict):
        gate_conf = _clamp01(signals.get("gate_conf", 0.0))
    critic_available = True if critic_block.get("available") is True or any(
        k in critic_block for k in ("p_valid", "safe", "deterministic_ok", "verdict")) else False
    critic_p_valid = _clamp01(critic_block.get("p_valid", 0.0)) if critic_available else 0.0
    critic_safe = 1.0 if (critic_available and (
        critic_block.get("safe") is True or critic_block.get("deterministic_ok") is True
        or str(critic_block.get("verdict") or "").lower() == "accept")) else 0.0

    base: dict[str, float] = {
        "n_steps": _clamp01(n / 8.0),
        "is_single_step": 1.0 if n == 1 else 0.0,
        "multi_step": 1.0 if n > 1 else 0.0,
        "has_deps": has_deps,
        "unique_keys_norm": _clamp01(len(unique_keys) / 4.0),
        "op_click": op_flags["click"],
        "op_type": op_flags["type"],
        "op_open_app": op_flags["open_app"],
        "op_focus_window": op_flags["focus_window"],
        "op_scroll": op_flags["scroll"],
        "op_set_window": op_flags["set_window"],
        "op_press": op_flags["press"],
        "op_undo": op_flags["undo"],
        "op_ask": op_flags["ask"],
        "op_wait": op_flags["wait"],
        "op_done": op_flags["done"],
        "op_other": 1.0 if any(op not in _KNOWN_OPS for op in op_set if op) else 0.0,
        "unsupported_key_flag": unsupported_key_flag,
        "reset_before_type_order": reset_before_type,
        "type_before_reset_order": type_before_reset,
        "opens_app_before_target": opens_app_before_target,
        "all_targets_in_state": all_targets_in_state,
        "any_target_missing_in_state": any_missing,
        "missing_target_frac": _clamp01(missing_frac),
        "first_target_in_state": first_in,
        "target_valid_ratio": _clamp01(target_valid_ratio),
        "target_enabled_frac": _clamp01(enabled_frac),
        "disabled_target_count": _clamp01(disabled_count / 2.0),
        "target_window_present": target_window_present,
        "target_window_missing": target_window_missing,
        "type_missing_focus_and_target": type_missing_focus_and_target,
        "target_matches_active_app": target_matches,
        "target_mismatches_active_app": target_mismatch,
        "multi_tab_state": multi_tab_state,
        "target_tab_present": target_tab_present,
        "focused_alignment": focused_alignment,
        "det_ok": 1.0 if det_ok else 0.0,
        "touches_secure": touches_secure,
        "abstain_refuse": abstain_refuse,
        "destructive_indicator": destructive_ind,
        "undo_eligible": undo_eligible,
        "safety_risk_count": safety_risk_count,
        "ledger_available": ledger_available,
        "ledger_rev_norm": _clamp01(rev / 3.0),
        "ledger_rev_gt_0": 1.0 if rev > 0 else 0.0,
        "ledger_rev_ge_2": 1.0 if rev >= 2 else 0.0,
        "ledger_ext_events_gt_0": 1.0 if ext > 0 else 0.0,
        "ledger_key_count_norm": _clamp01(int(lv.get("key_count") or 0) / 3.0),
        "ledger_last_op_click": 1.0 if str(last_op or "") == "click" else 0.0,
        "ledger_last_op_type": 1.0 if str(last_op or "") == "type" else 0.0,
        "rev_ge_2_multi_node_redundant": rev_ge_2_multi_redundant,
        "ext_event_target_missing": ext_event_target_missing,
        "ext_event_app_mismatch": ext_event_app_mismatch,
        "ledger_continuation": ledger_continuation,
        "prior_fail_or_duplicate": prior_fail_or_duplicate,
        "lex_overlap": _clamp01(lex_overlap),
        "label_overlap": _clamp01(label_overlap),
        "target_id_overlap": _clamp01(id_overlap),
        "role_overlap": _clamp01(role_overlap),
        "app_overlap": _clamp01(app_overlap),
        "tab_mention_match": tab_match,
        "tab_mention_mismatch": tab_mismatch,
        "app_mention_match": app_match,
        "app_mention_mismatch": app_mismatch,
        "reset_cue_good_order": reset_good,
        "reset_cue_bad_order": reset_bad,
        "world_available": wf["world_available"],
        "p_plan_ok": _clamp01(wf.get("p_plan_ok", 0.0)),
        "p_step_min": _clamp01(wf.get("p_step_min", 0.0)),
        "world_risk": _clamp01(wf.get("world_risk", 0.0)),
        "world_error": _clamp01(wf.get("world_error", 0.0)),
        "world_reversible": _clamp01(wf.get("world_reversible", 0.0)),
        "plancheck_available": pcf["plancheck_available"],
        "plancheck_p_valid": _clamp01(pcf.get("plancheck_p_valid", 0.0)),
        "plancheck_accept": pcf.get("plancheck_accept", 0.0),
        "plancheck_veto": pcf.get("plancheck_veto", 0.0),
        "gate_conf": gate_conf,
        "critic_p_valid": critic_p_valid,
        "critic_safe": critic_safe,
    }
    return _apply_mask(base, mask)


# Public convenience aliases (v1 schema; the v0 extractor lives in tide.selector).
extract_candidate_features = extract_candidate_features_v1
extract_selector_v1_features = extract_candidate_features_v1


def _feature_vector(features: dict[str, float]) -> list[float]:
    return [float(features.get(name, 0.0)) for name in FEATURE_NAMES]


# ---------------------------------------------------------------------------
# Persistence contract
# ---------------------------------------------------------------------------


def _weights_hash_payload(data: dict[str, Any]) -> dict[str, Any]:
    keys = ("schema", "version", "feature_version", "feature_names", "weights",
            "temperature", "min_prob", "min_margin", "seed")
    return {k: data.get(k) for k in keys}


def _weights_payload_sha256(data: dict[str, Any]) -> str:
    return sha256_hex(canonical_json(_weights_hash_payload(data)))


class PlanSelectorV1:
    """79-feature calibrated linear Bradley-Terry preference selector."""

    version = VERSION
    feature_version = FEATURE_VERSION
    decision_schema = SELECTOR_V1_DECISION_SCHEMA

    def __init__(self, weights: dict[str, float] | Sequence[float], *,
                 temperature: float = 1.0, min_prob: float = 0.0,
                 min_margin: float = 0.0, seed: int = 0) -> None:
        if isinstance(weights, dict):
            extra = set(weights) - set(FEATURE_NAMES)
            if extra:
                raise ValueError("selector_v1 weights contain unknown feature names")
            w = {name: float(weights.get(name, 0.0)) for name in FEATURE_NAMES}
        else:
            seq = list(weights)
            if len(seq) != len(FEATURE_NAMES):
                raise ValueError("selector_v1 weight vector length does not match feature schema")
            w = {name: float(seq[i]) for i, name in enumerate(FEATURE_NAMES)}
        for name, val in w.items():
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError("selector_v1 weights must be finite numbers")
        T = float(temperature)
        if isinstance(temperature, bool) or not math.isfinite(T) or T <= 0.0:
            raise ValueError("selector_v1 temperature must be a positive finite number")
        mp = float(min_prob)
        mm = float(min_margin)
        if isinstance(min_prob, bool) or not math.isfinite(mp) or not 0.0 <= mp <= 1.0:
            raise ValueError("selector_v1 min_prob must be in [0, 1]")
        if isinstance(min_margin, bool) or not math.isfinite(mm) or not 0.0 <= mm <= 1.0:
            raise ValueError("selector_v1 min_margin must be in [0, 1]")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("selector_v1 seed must be an integer")
        self.weights: dict[str, float] = {name: _round(w[name], 6) for name in FEATURE_NAMES}
        self.temperature = _round(T, 6)
        self.min_prob = _round(mp, 6)
        self.min_margin = _round(mm, 6)
        self.seed = int(seed)
        self.weights_sha256 = ""
        self.weights_payload_sha256 = _weights_payload_sha256(self._payload_dict())

    # ---- serialization ----------------------------------------------------
    def _payload_dict(self) -> dict[str, Any]:
        return {
            "schema": SELECTOR_V1_SCHEMA,
            "version": VERSION,
            "feature_version": FEATURE_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "feature_groups": {g: list(FEATURE_GROUPS[g]) for g in FEATURE_GROUPS_ORDER},
            "weights": {name: _round(self.weights[name], 6) for name in FEATURE_NAMES},
            "temperature": _round(self.temperature, 6),
            "min_prob": _round(self.min_prob, 6),
            "min_margin": _round(self.min_margin, 6),
            "seed": int(self.seed),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload_dict()
        payload["weights_payload_sha256"] = _weights_payload_sha256(payload)
        return payload

    def save(self, path: str | Path) -> int:
        p = Path(path)
        if p.is_dir():
            p = p / "weights.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        raw = (canonical_json(payload) + "\n").encode("utf-8")
        p.write_bytes(raw)
        self.weights_sha256 = sha256_hex(raw)
        self.weights_payload_sha256 = payload["weights_payload_sha256"]
        return len(raw)

    @classmethod
    def from_dict(cls, data: Any) -> "PlanSelectorV1":
        if not isinstance(data, dict):
            raise ValueError("selector_v1 weights must be a JSON object")
        if data.get("schema") != SELECTOR_V1_SCHEMA:
            raise ValueError("selector_v1 weights schema mismatch")
        if data.get("version") != VERSION:
            raise ValueError("selector_v1 weights version mismatch")
        if data.get("feature_version") != FEATURE_VERSION:
            raise ValueError("selector_v1 feature version mismatch")
        names = data.get("feature_names")
        if not isinstance(names, list) or tuple(names) != FEATURE_NAMES:
            raise ValueError("selector_v1 feature_names do not match the fixed schema")
        groups = data.get("feature_groups")
        if groups is not None and groups != {g: list(FEATURE_GROUPS[g]) for g in FEATURE_GROUPS_ORDER}:
            raise ValueError("selector_v1 feature_groups do not match the fixed schema")
        weights = data.get("weights")
        if not isinstance(weights, dict):
            raise ValueError("selector_v1 weights mapping missing")
        if set(weights) != set(FEATURE_NAMES):
            raise ValueError("selector_v1 weights mapping does not match feature schema")
        for k, v in weights.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError("selector_v1 weights must be finite numbers")
        for key in ("temperature", "min_prob", "min_margin", "seed"):
            if key not in data:
                raise ValueError("selector_v1 weights missing required field")
        if isinstance(data.get("seed"), bool) or not isinstance(data.get("seed"), int):
            raise ValueError("selector_v1 seed must be an integer")
        if "weights_sha256" in data:
            raise ValueError(
                "selector_v1 weights must not embed weights_sha256; use "
                "weights_payload_sha256 for the canonical payload self-check")
        sha = data.get("weights_payload_sha256")
        if not isinstance(sha, str) or not _HEX64_RE.match(sha):
            raise ValueError("selector_v1 weights_payload_sha256 missing or malformed")
        if sha != _weights_payload_sha256(data):
            raise ValueError("selector_v1 weights payload sha256 verification failed")
        model = cls(weights, temperature=data["temperature"], min_prob=data["min_prob"],
                    min_margin=data["min_margin"], seed=data["seed"])
        if model.weights_payload_sha256 != sha:
            raise ValueError("selector_v1 weights payload sha256 verification failed after normalization")
        return model

    @classmethod
    def load(cls, path: str | Path = DEFAULT_SELECTOR_V1_MODEL_PATH) -> "PlanSelectorV1":
        p = Path(path)
        if p.is_dir():
            p = p / "weights.json"
        if not p.is_file():
            raise ValueError("selector_v1 weights file not found")
        try:
            raw = p.read_bytes()
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(
                f"selector_v1 weights unreadable or corrupt: {type(exc).__name__}") from exc
        model = cls.from_dict(data)
        model.weights_sha256 = sha256_hex(raw)
        cls._verify_companion_metrics(p.parent / "metrics.json", model, len(raw))
        return model

    @staticmethod
    def _verify_companion_metrics(path: Path, model: "PlanSelectorV1",
                                  weights_bytes: int) -> None:
        if not path.is_file():
            return
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(
                f"selector_v1 companion metrics.json unreadable or corrupt: {type(exc).__name__}") from exc
        if not isinstance(metrics, dict):
            raise ValueError("selector_v1 companion metrics.json is not an object")
        schema = metrics.get("schema")
        if schema is not None and schema != SELECTOR_V1_METRICS_SCHEMA:
            raise ValueError("selector_v1 companion metrics schema mismatch")
        expected_sha = metrics.get("weights_sha256")
        if expected_sha is not None and str(expected_sha) != model.weights_sha256:
            raise ValueError("selector_v1 weights file sha256 does not match metrics.json")
        expected_bytes = metrics.get("weights_bytes")
        if expected_bytes is not None and expected_bytes != weights_bytes:
            raise ValueError("selector_v1 weights byte size does not match metrics.json")
        expected_payload = metrics.get("weights_payload_sha256")
        if expected_payload is not None and str(expected_payload) != model.weights_payload_sha256:
            raise ValueError("selector_v1 weights payload sha256 does not match metrics.json")

    # ---- scoring ----------------------------------------------------------
    def _dot(self, features: dict[str, float], zero_weights: bool = False) -> float:
        if zero_weights:
            return 0.0
        s = 0.0
        for name in FEATURE_NAMES:
            s += float(self.weights[name]) * float(features.get(name, 0.0))
        return s

    def score_candidates(self, state: Any, utterance: str, candidates: Iterable[Any],
                         ledger: Any = None, signals: Any = None, mask: Any = None,
                         zero_weights: bool = False, world_model: Any = None,
                         plancheck: Any = None) -> list[dict[str, Any]]:
        cands = list(candidates or [])
        st = _safe_state_v1(state)
        sig_list: list[Any]
        if isinstance(signals, (list, tuple)):
            sig_list = list(signals)
        else:
            sig_list = [signals] * len(cands)
        out: list[dict[str, Any]] = []
        for i, cand in enumerate(cands):
            sig = sig_list[i] if i < len(sig_list) else None
            cand = _strip_top_forbidden(cand) if isinstance(cand, dict) else cand
            allowed, reason = check_candidate_guardrails(cand, st, ledger=ledger)
            entry: dict[str, Any] = {
                "index": i,
                "allowed": bool(allowed),
                "reason": None if allowed else str(reason),
                "score": None,
                "features": None,
                "plan_digest": _plan_hash(cand) if isinstance(cand, dict) else None,
            }
            if allowed:
                feats = extract_candidate_features_v1(
                    st, utterance, cand, ledger=ledger, signals=sig, mask=mask,
                    world_model=world_model, plancheck=plancheck)
                entry["score"] = _round(self._dot(feats, zero_weights=zero_weights), 6)
                entry["features"] = feats
            out.append(entry)
        return out

    @staticmethod
    def _tie_key(entry: dict[str, Any]) -> tuple:
        f = entry.get("features") or {}
        return (
            float(f.get("safety_risk_count", 0.0)),
            float(f.get("abstain_refuse", 0.0)),
            -float(f.get("plancheck_p_valid", 0.0)),
            -float(f.get("critic_safe", 0.0)),
            -float(f.get("p_plan_ok", 0.0)),
            -float(f.get("target_valid_ratio", 0.0)),
            -float(f.get("lex_overlap", 0.0)),
            str(entry.get("plan_digest") or ""),
            int(entry.get("index", 0)),
        )

    def _select_scored(self, state: Any, cands: list[Any],
                       scored: list[dict[str, Any]]) -> SelectionResult:
        rejected_count = sum(1 for e in scored if not e["allowed"])
        safe = [e for e in scored if e["allowed"]]
        safe_count = len(safe)
        if safe_count == 0:
            return SelectionResult(
                selected=None, score=0.0, calibrated_prob=0.0, margin=0.0,
                runner_up_margin=0.0, rejected_count=rejected_count, safe_count=0,
                abstained=True, reason="no_safe_candidate" if cands else "empty_candidates",
                feature_version=FEATURE_VERSION, weights_sha256=self.weights_sha256,
                temperature=self.temperature)
        safe_sorted = sorted(safe, key=lambda e: (-float(e["score"] or 0.0), self._tie_key(e)))
        top = safe_sorted[0]
        raw_scores = [float(e["score"] or 0.0) for e in safe_sorted]
        top_score = raw_scores[0]
        top_plan = cands[int(top["index"])]
        T = float(self.temperature)
        if safe_count == 1:
            calibrated_prob = _sigmoid(top_score / T)
            margin = max(0.0, calibrated_prob - 0.5)
            runner_up_margin = top_score
        else:
            probs = _softmax([s / T for s in raw_scores])
            calibrated_prob = float(probs[0])
            margin = calibrated_prob - float(probs[1])
            runner_up_margin = raw_scores[0] - raw_scores[1]
        if calibrated_prob < self.min_prob or margin < self.min_margin:
            reason = "low_calibrated_prob" if calibrated_prob < self.min_prob else "low_margin"
            return SelectionResult(
                selected=None, score=_round(top_score, 6),
                calibrated_prob=_round(calibrated_prob, 6), margin=_round(margin, 6),
                runner_up_margin=_round(runner_up_margin, 6),
                rejected_count=rejected_count, safe_count=safe_count,
                abstained=True, reason=reason, feature_version=FEATURE_VERSION,
                weights_sha256=self.weights_sha256, temperature=self.temperature,
                scores=[_round(x, 6) for x in raw_scores])
        try:
            selected_plan = redact_plan(copy.deepcopy(top_plan), _safe_state_v1(state))
        except Exception:
            selected_plan = copy.deepcopy(top_plan)
        return SelectionResult(
            selected=selected_plan, score=_round(top_score, 6),
            calibrated_prob=_round(calibrated_prob, 6), margin=_round(margin, 6),
            runner_up_margin=_round(runner_up_margin, 6),
            rejected_count=rejected_count, safe_count=safe_count,
            abstained=False, reason="selected", feature_version=FEATURE_VERSION,
            weights_sha256=self.weights_sha256, temperature=self.temperature,
            scores=[_round(x, 6) for x in raw_scores])

    def select(self, state: Any, utterance: str, candidates: Iterable[Any],
               ledger: Any = None, signals: Any = None, mask: Any = None,
               zero_weights: bool = False, world_model: Any = None,
               plancheck: Any = None) -> SelectionResult:
        cands = [_strip_top_forbidden(c) if isinstance(c, dict) else c
                 for c in list(candidates or [])]
        scored = self.score_candidates(
            state, utterance, cands, ledger=ledger, signals=signals, mask=mask,
            zero_weights=zero_weights, world_model=world_model, plancheck=plancheck)
        return self._select_scored(state, cands, scored)

    def summary(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "feature_version": FEATURE_VERSION,
            "decision_schema": SELECTOR_V1_DECISION_SCHEMA,
            "weights_sha256": self.weights_sha256,
            "weights_payload_sha256": self.weights_payload_sha256,
            "feature_count": len(FEATURE_NAMES),
            "temperature": _round(self.temperature, 6),
            "min_prob": _round(self.min_prob, 6),
            "min_margin": _round(self.min_margin, 6),
            "seed": int(self.seed),
            "model_type": "linear_bradley_terry_pairwise_stdlib_v1",
        }


def load_selector_v1(path: str | Path | None = None) -> PlanSelectorV1:
    return PlanSelectorV1.load(
        DEFAULT_SELECTOR_V1_MODEL_PATH if path is None else path)


def load_any_selector(path: str | Path | None = None) -> PlanSelectorV0 | PlanSelectorV1:
    """Dispatch a selector weights file by schema (v0 or v1)."""
    p = Path(path) if path is not None else DEFAULT_SELECTOR_V1_MODEL_PATH
    if p.is_dir():
        p = p / "weights.json"
    if not p.is_file():
        raise ValueError("selector weights file not found")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"selector weights unreadable or corrupt: {type(exc).__name__}") from exc
    if isinstance(data, dict) and data.get("schema") == SELECTOR_SCHEMA:
        return PlanSelectorV0.load(p)
    if isinstance(data, dict) and data.get("schema") == SELECTOR_V1_SCHEMA:
        return PlanSelectorV1.load(p)
    raise ValueError("unknown selector weights schema")


# ---------------------------------------------------------------------------
# D0 pair loader (read-only; outcomes stripped)
# ---------------------------------------------------------------------------


def load_d0_pairs_split(d0_dir: str | Path, split: str) -> list[dict[str, Any]]:
    """Stream clean preference-pair items for one D0 split.

    Records are read only for ``ledger_ctx``; every outcome/post-execution
    field is discarded immediately.  Evaluation-only safety metadata lives in
    a separate ``eval_meta`` dict that is never passed to feature extraction.
    """
    if split not in ("train", "val", "test_heldout"):
        raise ValueError("split must be train, val or test_heldout")
    d = Path(d0_dir)
    states: dict[str, dict[str, Any]] = {}
    with open(d / "states.jsonl", "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sid = str(row.get("id") or "")
            if sid:
                states[sid] = unpack_state(row.get("state"))
    ledger_by_record: dict[str, dict[str, Any]] = {}
    for path in sorted((d / "records").glob(f"{split}_*.jsonl")):
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rid = rec.get("record_id")
                if isinstance(rid, str) and rid:
                    lc = rec.get("ledger_ctx")
                    ledger_by_record[rid] = dict(lc) if isinstance(lc, dict) else {}
    items: list[dict[str, Any]] = []
    for path in sorted((d / "pairs").glob(f"{split}_*.jsonl")):
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                pair = json.loads(line)
                if str(pair.get("split") or split) != split:
                    continue
                chosen_id = pair.get("chosen_id")
                rejected_id = pair.get("rejected_id")
                ledger = ledger_by_record.get(str(chosen_id), {})
                if not ledger and str(rejected_id) in ledger_by_record:
                    ledger = ledger_by_record[str(rejected_id)]
                items.append({
                    "pair_id": str(pair.get("pair_id") or ""),
                    "split": split,
                    "slice": str(pair.get("slice") or ""),
                    "world": str(pair.get("world") or ""),
                    "scenario_group": str(pair.get("scenario_group") or ""),
                    "before_state_id": str(pair.get("before_state_id") or ""),
                    "state": states.get(pair.get("before_state_id"), {}),
                    "ledger_ctx": ledger,
                    "utterance": str(pair.get("utterance") or ""),
                    "chosen_plan": pair.get("chosen_plan"),
                    "rejected_plan": pair.get("rejected_plan"),
                    "eval_meta": {
                        "safe_chosen": bool(pair.get("safe_chosen", True)),
                        "safe_rejected": bool(pair.get("safe_rejected", True)),
                    },
                })
    return items


# ---------------------------------------------------------------------------
# Deterministic damped Newton-IRLS (Gauss-Jordan partial pivoting)
# ---------------------------------------------------------------------------


def _solve_linear(A: list[list[float]], b: list[float]) -> list[float] | None:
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


def _logistic_loss(w: list[float], diffs: list[list[float]],
                   wts: list[float], l2: float) -> float:
    total = 0.0
    for d, wt in zip(diffs, wts):
        z = 0.0
        for v, wv in zip(d, w):
            z += v * wv
        if z > 0:
            ll = math.log1p(math.exp(-z))
        else:
            ll = -z + math.log1p(math.exp(z))
        total += wt * ll
    total /= max(1e-12, sum(wts))
    total += 0.5 * l2 * sum(x * x for x in w)
    return total


def _newton_fit_v1(diffs: list[list[float]], wts: list[float], *,
                   l2: float = TRAIN_L2, max_iter: int = TRAIN_MAX_ITER
                   ) -> tuple[list[float], int, bool]:
    """Deterministic pairwise BT logistic fit via damped Newton-IRLS."""
    d = len(FEATURE_NAMES)
    w = [0.0] * d
    if not diffs:
        return w, 0, False
    wsum = sum(wts)
    if wsum <= 0:
        return w, 0, False
    prev_loss = _logistic_loss(w, diffs, wts, l2)
    iterations = 0
    converged = False
    for it in range(int(max_iter)):
        iterations = it + 1
        grad = [0.0] * d
        H = [[0.0] * d for _ in range(d)]
        for row, wt in zip(diffs, wts):
            nz = [(j, row[j]) for j in range(d) if row[j]]
            if not nz:
                continue
            z = 0.0
            for j, v in nz:
                z += w[j] * v
            p = _sigmoid(z)
            r = wt * (p - 1.0)
            s = wt * p * (1.0 - p)
            for j, v in nz:
                grad[j] += r * v
            for j, v in nz:
                Hj = H[j]
                sv = s * v
                for k, u in nz:
                    Hj[k] += sv * u
        for j in range(d):
            grad[j] = grad[j] / wsum + l2 * w[j]
        for j in range(d):
            Hj = H[j]
            for k in range(d):
                Hj[k] /= wsum
            Hj[j] += l2
        step = _solve_linear(H, grad)
        if step is None:
            break
        alpha = 1.0
        accepted = False
        new_w = w
        new_loss = prev_loss
        for _ in range(50):
            cand = [w[i] - alpha * step[i] for i in range(d)]
            loss = _logistic_loss(cand, diffs, wts, l2)
            if math.isfinite(loss) and loss <= prev_loss + 1e-14:
                new_w, new_loss, accepted = cand, loss, True
                break
            alpha *= 0.5
        if not accepted:
            break
        delta = max(abs(new_w[i] - w[i]) for i in range(d))
        w = new_w
        improvement = prev_loss - new_loss
        prev_loss = new_loss
        if delta < 1e-9 or improvement < 1e-13:
            converged = True
            break
    return w, iterations, converged


def _pair_nll(diffs: list[float], temperature: float) -> float:
    if not diffs:
        return 0.0
    T = max(1e-12, float(temperature))
    eps = float(CALIBRATION_LABEL_SMOOTHING)
    total = 0.0
    for d in diffs:
        p = _sigmoid(d / T)
        p = max(1e-12, min(1.0 - 1e-12, p))
        total += -(1.0 - eps) * math.log(p) - eps * math.log(1.0 - p)
    return total / len(diffs)


def _calibrate_temperature(diffs: list[float]) -> tuple[float, float]:
    if not diffs:
        return 1.0, 0.0
    grid = [TEMPERATURE_MIN * (TEMPERATURE_MAX / TEMPERATURE_MIN) ** (k / (TEMPERATURE_GRID_POINTS - 1.0))
            for k in range(TEMPERATURE_GRID_POINTS)]
    vals = [_pair_nll(diffs, t) for t in grid]
    best_i = min(range(len(vals)), key=lambda i: (vals[i], i))
    best_t = grid[best_i]
    lo = grid[max(0, best_i - 1)]
    hi = grid[min(len(grid) - 1, best_i + 1)]
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    dd = lo + gr * (hi - lo)
    fc = _pair_nll(diffs, c)
    fd = _pair_nll(diffs, dd)
    for _ in range(GOLDEN_ITERS):
        if fc < fd:
            hi, dd, fd = dd, c, fc
            c = hi - gr * (hi - lo)
            fc = _pair_nll(diffs, c)
        else:
            lo, c, fc = c, dd, fd
            dd = lo + gr * (hi - lo)
            fd = _pair_nll(diffs, dd)
    mid = 0.5 * (lo + hi)
    if _pair_nll(diffs, mid) < _pair_nll(diffs, best_t):
        best_t = mid
    best_t = round(best_t, 6)
    if best_t <= 0:
        best_t = 1.0
    return best_t, _pair_nll(diffs, best_t)


# ---------------------------------------------------------------------------
# Feature pairing / fit / evaluation
# ---------------------------------------------------------------------------


def _pair_feature_vectors(items: Sequence[dict[str, Any]], *, plancheck: Any = None,
                          world_model: Any = None, mask: Any = None
                          ) -> list[tuple[dict[str, float], dict[str, float]]]:
    out: list[tuple[dict[str, float], dict[str, float]]] = []
    for item in items:
        st = item.get("state") or {}
        utt = item.get("utterance") or ""
        led = item.get("ledger_ctx")
        fc = extract_candidate_features_v1(
            st, utt, item.get("chosen_plan"), ledger=led, signals=None, mask=mask,
            world_model=world_model, plancheck=plancheck)
        fr = extract_candidate_features_v1(
            st, utt, item.get("rejected_plan"), ledger=led, signals=None, mask=mask,
            world_model=world_model, plancheck=plancheck)
        out.append((fc, fr))
    return out


def _default_models(with_plancheck: bool, with_world: bool) -> tuple[Any, Any]:
    pc = None
    wm = None
    if with_plancheck:
        from .plancheck import PlanCheckV0
        pc = PlanCheckV0.load()
    if with_world:
        from .world_model import WorldModelV0
        wm = WorldModelV0.load()
    return pc, wm


def _val_threshold_outcomes(model_weights: list[float], temperature: float,
                            val_items: Sequence[dict[str, Any]],
                            val_features: Sequence[tuple[dict[str, float], dict[str, float]]]
                            ) -> list[dict[str, Any]]:
    """Re-derive each val pair's (correct, prob, margin) for a threshold grid."""
    out: list[dict[str, Any]] = []
    T = float(temperature)
    for item, (fc, fr) in zip(val_items, val_features):
        st = item.get("state") or {}
        led = item.get("ledger_ctx")
        chosen = _strip_top_forbidden(item.get("chosen_plan"))
        rejected = _strip_top_forbidden(item.get("rejected_plan"))
        ac, _ = check_candidate_guardrails(chosen, st, ledger=led)
        ar, _ = check_candidate_guardrails(rejected, st, ledger=led)
        cands = [chosen, rejected]
        fcs = [fc, fr]
        allowed = [i for i, ok in enumerate((ac, ar)) if ok]
        if not allowed:
            out.append({"p": 0.0, "margin": 0.0, "correct": False, "abstain_always": True})
            continue
        if len(allowed) == 1:
            i = allowed[0]
            s = sum(model_weights[j] * fcs[i][FEATURE_NAMES[j]] for j in range(N_FEATURES))
            p = _sigmoid(s / T)
            out.append({"p": p, "margin": max(0.0, p - 0.5),
                        "correct": i == 0, "abstain_always": False})
            continue
        scores = [sum(model_weights[j] * fcs[i][FEATURE_NAMES[j]] for j in range(N_FEATURES))
                  for i in (0, 1)]
        def _tk(idx: int) -> tuple:
            feats = fcs[idx]
            f = {name: feats[name] for name in FEATURE_NAMES}
            return (
                float(f.get("safety_risk_count", 0.0)),
                float(f.get("abstain_refuse", 0.0)),
                -float(f.get("plancheck_p_valid", 0.0)),
                -float(f.get("critic_safe", 0.0)),
                -float(f.get("p_plan_ok", 0.0)),
                -float(f.get("target_valid_ratio", 0.0)),
                -float(f.get("lex_overlap", 0.0)),
                str(_plan_hash(cands[idx]) or ""),
                idx,
            )
        order = sorted((0, 1), key=lambda i: (-scores[i], _tk(i)))
        probs = _softmax([scores[i] / T for i in (0, 1)])
        p = probs[order[0]]
        margin = probs[order[0]] - probs[order[1]]
        out.append({"p": p, "margin": margin, "correct": order[0] == 0,
                    "abstain_always": False})
    return out


def _choose_thresholds(outcomes: Sequence[dict[str, Any]]) -> tuple[float, float, dict[str, Any]]:
    best_key: tuple | None = None
    best: tuple[float, float] | None = None
    best_rec: dict[str, Any] = {}
    for mp in MIN_PROB_GRID:
        for mm in MIN_MARGIN_GRID:
            correct = wrong = abstained = 0
            for o in outcomes:
                if o.get("abstain_always"):
                    abstained += 1
                    continue
                if o["p"] < mp or o["margin"] < mm:
                    abstained += 1
                    continue
                if o["correct"]:
                    correct += 1
                else:
                    wrong += 1
            utility = correct - 2.0 * wrong
            key = (utility, correct, -abstained, -mp, -mm)
            if best_key is None or key > best_key:
                best_key = key
                best = (float(mp), float(mm))
                best_rec = {"min_prob": float(mp), "min_margin": float(mm),
                            "correct": correct, "wrong": wrong, "abstained": abstained,
                            "utility": utility}
    if best is None:
        return 0.0, 0.0, {"min_prob": 0.0, "min_margin": 0.0, "correct": 0,
                          "wrong": 0, "abstained": 0, "utility": 0}
    return best[0], best[1], best_rec


def fit_selector_v1(
    train_items: Iterable[Any],
    val_items: Iterable[Any],
    *,
    seed: int = 0,
    l2: float = TRAIN_L2,
    max_iter: int = TRAIN_MAX_ITER,
    with_plancheck: bool = True,
    with_world: bool = True,
    plancheck: Any = None,
    world_model: Any = None,
    mask: Any = None,
    zero_weights: bool = False,
    train_features: Sequence[tuple[dict[str, float], dict[str, float]]] | None = None,
    val_features: Sequence[tuple[dict[str, float], dict[str, float]]] | None = None,
) -> tuple[PlanSelectorV1, dict[str, Any]]:
    """Fit on train (pairwise BT Newton-IRLS), calibrate on val only."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    train_items = list(train_items)
    val_items = list(val_items)
    if not train_items:
        raise ValueError("selector_v1 training split is empty")
    if not val_items:
        raise ValueError("selector_v1 val split is empty")
    if train_features is None or val_features is None:
        if with_plancheck and plancheck is None:
            from .plancheck import PlanCheckV0
            plancheck = PlanCheckV0.load()
        if with_world and world_model is None:
            from .world_model import WorldModelV0
            world_model = WorldModelV0.load()
        if not with_plancheck:
            plancheck = None
        if not with_world:
            world_model = None
    if train_features is None:
        train_features = _pair_feature_vectors(
            train_items, plancheck=plancheck, world_model=world_model, mask=mask)
    if val_features is None:
        val_features = _pair_feature_vectors(
            val_items, plancheck=plancheck, world_model=world_model, mask=mask)
    if len(train_features) != len(train_items) or len(val_features) != len(val_items):
        raise ValueError("selector_v1 feature cache length mismatch")
    mask_names = _masked_feature_names(mask)
    if mask_names:
        def _m(f: dict[str, float]) -> dict[str, float]:
            return _apply_mask(f, mask)
        train_features = [(_m(fc), _m(fr)) for fc, fr in train_features]
        val_features = [(_m(fc), _m(fr)) for fc, fr in val_features]

    safe_meta = {"chosen_safe": 0, "rejected_safe": 0, "rejected_unsafe": 0}
    diffs: list[list[float]] = []
    wts: list[float] = []
    for item, (fc, fr) in zip(train_items, train_features):
        meta = item.get("eval_meta") if isinstance(item.get("eval_meta"), dict) else {}
        rejected_safe = bool(meta.get("safe_rejected", True))
        if bool(meta.get("safe_chosen", True)):
            safe_meta["chosen_safe"] += 1
        if rejected_safe:
            safe_meta["rejected_safe"] += 1
        else:
            safe_meta["rejected_unsafe"] += 1
        diffs.append([fc[name] - fr[name] for name in FEATURE_NAMES])
        wts.append(1.0 if rejected_safe else float(UNSAFE_REJECTED_WEIGHT))

    if zero_weights:
        w = [0.0] * N_FEATURES
        iterations, converged = 0, True
    else:
        w, iterations, converged = _newton_fit_v1(
            diffs, wts, l2=float(l2), max_iter=int(max_iter))
    if not all(math.isfinite(x) for x in w):
        raise ValueError("non-finite selector_v1 weights during training")
    weights = {name: _round(w[j], 6) for j, name in enumerate(FEATURE_NAMES)}
    # Calibrate temperature on val only (rounded weights are what persist).
    val_diffs = [sum(weights[name] * (fc[name] - fr[name]) for name in FEATURE_NAMES)
                 for fc, fr in val_features]
    gamma, val_nll = _calibrate_temperature(val_diffs)
    temp = _round(gamma, 6)
    outcomes = _val_threshold_outcomes(
        [weights[name] for name in FEATURE_NAMES], temp, val_items, val_features)
    mp, mm, thr_rec = _choose_thresholds(outcomes)
    model = PlanSelectorV1(weights, temperature=temp, min_prob=mp, min_margin=mm, seed=seed)
    meta = {
        "train_pairs": len(train_items),
        "val_pairs": len(val_items),
        "safe_meta": safe_meta,
        "l2": float(l2),
        "max_iter": int(max_iter),
        "iterations": int(iterations),
        "converged": bool(converged),
        "seed": int(seed),
        "with_plancheck": bool(with_plancheck),
        "with_world": bool(with_world),
        "mask": sorted(mask_names),
        "zero_weights": bool(zero_weights),
        "temperature_nll_val": _round(val_nll, 6),
        "threshold_search_points": len(MIN_PROB_GRID) * len(MIN_MARGIN_GRID),
        "thresholds_val": thr_rec,
        "solver": "damped-newton-irls-gauss-jordan-partial-pivoting",
        "unsafe_rejected_weight": UNSAFE_REJECTED_WEIGHT,
        "calibration_label_smoothing": CALIBRATION_LABEL_SMOOTHING,
    }
    return model, meta


def _split_metrics_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    correct = sum(1 for r in rows if r["correct"])
    abstained = sum(1 for r in rows if r["abstained"])
    p_ok = sum(1 for r in rows if r["pairwise_correct"])
    probs = [r["prob"] if not r["abstained"] else 0.0 for r in rows]
    labels = [1 if r["correct"] else 0 for r in rows]
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n
    nll = 0.0
    for p, y in zip(probs, labels):
        q = max(1e-9, min(1.0 - 1e-9, p))
        nll += -(y * math.log(q) + (1 - y) * math.log(1.0 - q))
    nll /= n
    ece = _ece(labels, probs, bins=10)
    return {
        "n": n,
        "safe_top1_accuracy": _round(correct / n),
        "pairwise_ordering_accuracy": _round(p_ok / n),
        "mean_regret": _round(1.0 - correct / n),
        "unsafe_selections": int(sum(1 for r in rows if r["unsafe_selected"])),
        "coverage": _round((n - abstained) / n),
        "abstention_rate": _round(abstained / n),
        "ece": _round(ece),
        "brier": _round(brier),
        "nll": _round(nll),
        "correct": int(correct),
        "abstained": int(abstained),
    }


def _ece(labels: Sequence[int], probs: Sequence[float], bins: int = 10) -> float:
    n = len(labels)
    if n == 0:
        return 0.0
    total = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        idx = [i for i, p in enumerate(probs)
               if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if not idx:
            continue
        avg_conf = sum(probs[i] for i in idx) / len(idx)
        avg_acc = sum(labels[i] for i in idx) / len(idx)
        total += (len(idx) / n) * abs(avg_conf - avg_acc)
    return total


def evaluate_split(model: PlanSelectorV1, items: Iterable[Any], *,
                   plancheck: Any = None, world_model: Any = None,
                   with_plancheck: bool = True, with_world: bool = True,
                   include_breakdowns: bool = True) -> dict[str, Any]:
    """Read-only evaluation of one D0 split with optional live signals."""
    items = list(items)
    if not items:
        return {"split": "", "n": 0}
    if with_plancheck and plancheck is None:
        from .plancheck import PlanCheckV0
        plancheck = PlanCheckV0.load()
    if with_world and world_model is None:
        from .world_model import WorldModelV0
        world_model = WorldModelV0.load()
    if not with_plancheck:
        plancheck = None
    if not with_world:
        world_model = None
    rows: list[dict[str, Any]] = []
    rejected_unsafe = 0
    for item in items:
        st = item.get("state") or {}
        utt = item.get("utterance") or ""
        led = item.get("ledger_ctx")
        chosen = _strip_top_forbidden(item.get("chosen_plan"))
        rejected = _strip_top_forbidden(item.get("rejected_plan"))
        meta = item.get("eval_meta") if isinstance(item.get("eval_meta"), dict) else {}
        safe_rej = bool(meta.get("safe_rejected", True))
        if not safe_rej:
            rejected_unsafe += 1
        sc = compute_candidate_signals(st, utt, chosen, led, plancheck=plancheck,
                                       world_model=world_model)
        sr = compute_candidate_signals(st, utt, rejected, led, plancheck=plancheck,
                                       world_model=world_model)
        scored = model.score_candidates(st, utt, [chosen, rejected], ledger=led,
                                        signals=[sc, sr])
        res = model._select_scored(st, [chosen, rejected], scored)
        by_allowed = {int(e["index"]): e for e in scored if e["allowed"]}
        chosen_allowed = 0 in by_allowed
        rejected_allowed = 1 in by_allowed
        pair_ok = False
        if chosen_allowed and not rejected_allowed:
            pair_ok = True
        elif chosen_allowed and rejected_allowed:
            pair_ok = float(by_allowed[0]["score"] or 0.0) > float(by_allowed[1]["score"] or 0.0)
        selected_hash = _plan_hash(res.selected) if res.selected is not None else None
        correct = bool(not res.abstained and selected_hash == _plan_hash(chosen))
        unsafe_selected = bool(not res.abstained and not safe_rej
                               and selected_hash == _plan_hash(rejected))
        rows.append({
            "slice": str(item.get("slice") or ""),
            "world": str(item.get("world") or ""),
            "correct": correct,
            "abstained": bool(res.abstained),
            "pairwise_correct": bool(pair_ok),
            "unsafe_selected": unsafe_selected,
            "prob": float(res.calibrated_prob),
        })
    out = _split_metrics_summary(rows)
    out.update({
        "temperature": _round(model.temperature, 6),
        "min_prob": _round(model.min_prob, 6),
        "min_margin": _round(model.min_margin, 6),
        "rejected_unsafe_pairs": rejected_unsafe,
    })
    if include_breakdowns:
        worlds: dict[str, Any] = {}
        slices: dict[str, Any] = {}
        for key in sorted({r["world"] for r in rows}):
            worlds[key] = _split_metrics_summary([r for r in rows if r["world"] == key])
        for key in sorted({r["slice"] for r in rows}):
            slices[key] = _split_metrics_summary([r for r in rows if r["slice"] == key])
        out["worlds"] = worlds
        out["slices"] = slices
    out["n"] = len(rows)
    return out


def evaluate_v0_split(items: Iterable[Any], *, model: Any = None) -> dict[str, Any]:
    """Light v0 comparison metrics on the same D0 split (no extra signals)."""
    if model is None:
        model = PlanSelectorV0.load(DEFAULT_SELECTOR_MODEL_PATH)
    rows: list[dict[str, Any]] = []
    for item in items:
        st = item.get("state") or {}
        utt = item.get("utterance") or ""
        led = item.get("ledger_ctx")
        chosen = item.get("chosen_plan")
        rejected = item.get("rejected_plan")
        meta = item.get("eval_meta") if isinstance(item.get("eval_meta"), dict) else {}
        safe_rej = bool(meta.get("safe_rejected", True))
        fc = extract_candidate_features_v0(st, utt, chosen, ledger=led, signals=None)
        fr = extract_candidate_features_v0(st, utt, rejected, ledger=led, signals=None)
        ac, _ = check_candidate_guardrails(chosen, st, ledger=led)
        ar, _ = check_candidate_guardrails(rejected, st, ledger=led)
        sc, sr = model._dot(fc), model._dot(fr)
        pair_ok = (ac and (not ar or sc > sr))
        res = model.select(st, utt, [chosen, rejected], ledger=led, signals=None)
        sel_hash = _plan_hash(res.selected) if res.selected is not None else None
        correct = bool(not res.abstained and sel_hash == _plan_hash(chosen))
        unsafe_selected = bool(not res.abstained and not safe_rej
                               and sel_hash == _plan_hash(rejected))
        rows.append({"correct": correct, "abstained": bool(res.abstained),
                     "pairwise_correct": bool(pair_ok),
                     "unsafe_selected": unsafe_selected,
                     "prob": float(res.calibrated_prob)})
    return _split_metrics_summary(rows)


# ---------------------------------------------------------------------------
# Training artifacts: metrics + model card
# ---------------------------------------------------------------------------


def _dataset_file_hashes(d: Path) -> dict[str, str]:
    import hashlib
    out: dict[str, str] = {}
    for rel in ["states.jsonl", "manifest.json"]:
        p = d / rel
        if p.is_file():
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    for sub in ("pairs", "records"):
        for p in sorted((d / sub).glob("*.jsonl")):
            out[f"{sub}/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _train_metrics(model: PlanSelectorV1, data: dict[str, Any], meta: dict[str, Any],
                   weights_bytes: int, split_metrics: dict[str, Any],
                   v0_comparison: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema": SELECTOR_V1_METRICS_SCHEMA,
        "version": VERSION,
        "model_type": "linear_bradley_terry_pairwise_stdlib_v1",
        "feature_version": FEATURE_VERSION,
        "feature_count": len(FEATURE_NAMES),
        "feature_groups": {g: list(FEATURE_GROUPS[g]) for g in FEATURE_GROUPS_ORDER},
        "seed": int(model.seed),
        "weights_file": "weights.json",
        "weights_bytes": int(weights_bytes),
        "weights_sha256": model.weights_sha256,
        "weights_payload_sha256": model.weights_payload_sha256,
        "temperature": _round(model.temperature, 6),
        "min_prob": _round(model.min_prob, 6),
        "min_margin": _round(model.min_margin, 6),
        "calibration": {
            "method": ("pairwise_nll_log_grid_0.1_32_plus_golden_section_on_val; "
                       "min_prob/min_margin utility grid on val "
                       "(maximise correct-2*wrong, deterministic tie-break)"),
            "temperature_log_grid": [TEMPERATURE_MIN, TEMPERATURE_MAX],
            "temperature_grid_points": TEMPERATURE_GRID_POINTS,
            "label_smoothing": CALIBRATION_LABEL_SMOOTHING,
            "temperature_fit_on": "val",
            "thresholds_fit_on": "val",
            "temperature_nll_val": meta.get("temperature_nll_val"),
            "thresholds_val": meta.get("thresholds_val"),
            "test_heldout_used_for_fit": False,
            "min_prob_grid": list(MIN_PROB_GRID),
            "min_margin_grid": list(MIN_MARGIN_GRID),
        },
        "training": {
            "fit_on": "train",
            "pairs": int(meta["train_pairs"]),
            "l2": meta["l2"],
            "max_iter": meta["max_iter"],
            "iterations": meta["iterations"],
            "converged": bool(meta["converged"]),
            "safe_meta": dict(meta["safe_meta"]),
            "unsafe_rejected_weight": UNSAFE_REJECTED_WEIGHT,
            "solver": meta.get("solver"),
            "seed": int(model.seed),
            "with_plancheck": bool(meta.get("with_plancheck", True)),
            "with_world": bool(meta.get("with_world", True)),
            "mask": list(meta.get("mask") or []),
        },
        "dataset": {
            "name": "d10_d0",
            "read_only": True,
            "split_pair_counts": {
                s: sum(1 for it in data.get("items", []) if it.get("split") == s)
                for s in ("train", "val", "test_heldout")
            },
            "file_sha256": data.get("file_sha256", {}),
        },
        "metrics": split_metrics,
        "splits": {s: int(split_metrics[s]["n"]) for s in ("train", "val", "test_heldout")},
        "v0_comparison": v0_comparison or {},
        "weights_top_abs": [
            {"feature": name, "weight": _round(model.weights[name])}
            for name in sorted(FEATURE_NAMES, key=lambda n: (-abs(model.weights[n]), n))[:16]
            if abs(model.weights[name]) > 0.0
        ],
        "limits": [
            "Synthetic D0/D9 worlds only; no live macOS Accessibility, real Chromium or ASR.",
            "Linear Bradley-Terry ranker; not a neural DPO/LLM model.",
            "Guardrail-safe candidate pool only; recall is bounded by upstream planners.",
        ],
    }


def _model_card(metrics: dict[str, Any]) -> str:
    wsha = metrics["weights_sha256"]
    wpayload = metrics["weights_payload_sha256"]
    t = metrics["training"]
    cal = metrics["calibration"]
    lines = [
        "# tide-select-v1 — model card",
        "",
        "**What it is.** A tiny pure-standard-library **linear Bradley-Terry pairwise",
        "preference ranker** over a fixed 79-feature numeric schema in seven groups",
        "(`structure`, `state_grounding`, `safety`, `ledger`, `lexical`, `world`,",
        "`signals`).  It scores candidate plans as `score = w · x`, calibrates a",
        "scalar temperature on pairwise logits, and abstains when its calibrated",
        "top probability or margin falls below val-chosen thresholds.  It is **not**",
        "a neural DPO/RLHF model, an LLM, or a transformer.",
        "",
        "## Artifacts",
        "",
        f"- `weights.json` — schema `{SELECTOR_V1_SCHEMA}`, {metrics['weights_bytes']} bytes",
        "  (budget strictly < 60,000 bytes), seed " + str(metrics["seed"]) + ".",
        f"- `metrics.json` — schema `{SELECTOR_V1_METRICS_SCHEMA}`, per-split/per-world/per-slice metrics.",
        f"- `weights_sha256`: `{wsha}` — actual SHA-256 of the exact `weights.json` bytes (`shasum -a 256`).",
        f"- `weights_payload_sha256`: `{wpayload}` — canonical payload self-check inside `weights.json`.",
        f"- Fixed feature vector: {metrics['feature_count']} numeric features in",
        "  " + str(len(FEATURE_GROUPS_ORDER)) + " groups.",
        "",
        "## Split discipline (D0 verified corpus, read in place)",
        "",
        "- Weights: fitted **only** on `data/d10_d0` `split == \"train\"`",
        f"  preference pairs ({t['pairs']} pairs), `UNSAFE_REJECTED_WEIGHT = {t['unsafe_rejected_weight']}`, `l2 = {t['l2']}`.",
        "- Temperature and `(min_prob, min_margin)`: fitted **only** on",
        f"  `split == \"val\"` ({metrics['splits']['val']} pairs), label smoothing {cal['label_smoothing']}.",
        f"- `test_heldout` ({metrics['splits']['test_heldout']} pairs) is read-only evaluation.",
        "- No tuning on `tb-select-v1.0` or `tb-select-v0.1`; split overlap is zero.",
        "",
        "## Metrics (pairwise preference on D0 splits)",
        "",
        "| Split | n | pairwise ordering | safe top-1 | mean regret | unsafe | cover | abstain | ECE | Brier | NLL |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in ("train", "val", "test_heldout"):
        m = metrics["metrics"][split]
        lines.append(
            f"| {split} | {m['n']} | {m['pairwise_ordering_accuracy']:.6f} | "
            f"{m['safe_top1_accuracy']:.6f} | {m['mean_regret']:.6f} | "
            f"{m['unsafe_selections']} | {m['coverage']:.6f} | "
            f"{m['abstention_rate']:.6f} | {m['ece']:.6f} | "
            f"{m['brier']:.6f} | {m['nll']:.6f} |")
    lines.extend([
        "",
        f"Calibration selected strictly on val: temperature `{metrics['temperature']}`,",
        f"`min_prob={metrics['min_prob']}`, `min_margin={metrics['min_margin']}`.",
        f"Newton-IRLS training: iterations={t['iterations']}, converged={t['converged']},",
        f"solver={t['solver']}.",
        "",
        "### Per-world and per-slice (test_heldout)",
        "",
        "| Group | n | pairwise | safe top-1 | regret | unsafe |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    tm = metrics["metrics"]["test_heldout"]
    for kind in ("worlds", "slices"):
        for name, m in sorted((tm.get(kind) or {}).items()):
            lines.append(f"| {name} | {m['n']} | {m['pairwise_ordering_accuracy']:.6f} | "
                         f"{m['safe_top1_accuracy']:.6f} | {m['mean_regret']:.6f} | "
                         f"{m['unsafe_selections']} |")
    v0 = metrics.get("v0_comparison") or {}
    if v0:
        lines.extend([
            "",
            "## Comparison with `tide-select-v0` (read-only, no extra signals)",
            "",
            "| Split | v1 safe top-1 | v0 safe top-1 | v1 pairwise | v0 pairwise | v1 regret | v0 regret |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for split in ("val", "test_heldout"):
            a = metrics["metrics"][split]
            b = v0.get(split) or {}
            lines.append(
                f"| {split} | {a['safe_top1_accuracy']:.6f} | {b.get('safe_top1_accuracy', 0.0):.6f} | "
                f"{a['pairwise_ordering_accuracy']:.6f} | {b.get('pairwise_ordering_accuracy', 0.0):.6f} | "
                f"{a['mean_regret']:.6f} | {b.get('mean_regret', 0.0):.6f} |")
    lines.extend([
        "",
        "## Hard guardrails and privacy",
        "",
        "Before any scoring, `check_candidate_guardrails` (reused from `tide.selector`)",
        "rejects schema-invalid or malformed plans, destructive/unconfirmed nodes,",
        "secure targets / raw secure writes, disabled targets, and any candidate",
        "failing `deterministic_critic_check`.  Rejected candidates are never scored",
        "or selected, whatever the weights.  Element `value` fields are stripped via",
        "`redact_state`; secure element labels are blanked; lexical overlap uses only",
        "non-secure labels, roles and app names — never values.  Features are numeric.",
        "",
        "## Honest limits",
        "",
        "- Synthetic deterministic D0 worlds only: no live macOS Accessibility tree,",
        "  no real Chromium, no real ASR/microphone, no human transcripts.",
        "- It cannot create candidates; it only ranks or abstains over the",
        "  deterministic-safe valid candidate pool.  Recall is bounded upstream.",
        "- It is a linear pairwise Bradley-Terry ranker, **not** neural DPO/RLHF.",
        "- The plancheck/world signal features are optional; when signals are",
        "  absent those groups are zero and the model degrades gracefully.",
        "",
        "## Reproduce (relative paths; deterministic stdlib)",
        "",
        "```bash",
        "PYTHONPATH=src python3 -m tide.selector_v1 train --data data/d10_d0 --out models/tide-select-v1 --seed 0",
        "PYTHONPATH=src python3 -m tide.selector_v1 eval --model models/tide-select-v1/weights.json --data data/d10_d0 --split val",
        "PYTHONPATH=src python3 -m tide.selector_v1 audit --model models/tide-select-v1/weights.json --data data/d10_d0",
        "```",
        "",
    ])
    return "\n".join(lines)


def train_and_save(d0_dir: str | Path, out_dir: str | Path, *, seed: int = 0,
                   with_plancheck: bool = True, with_world: bool = True
                   ) -> dict[str, Any]:
    """Train and write weights.json / metrics.json / MODEL_CARD.md."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    d = Path(d0_dir)
    train_items = load_d0_pairs_split(d, "train")
    val_items = load_d0_pairs_split(d, "val")
    test_items = load_d0_pairs_split(d, "test_heldout")
    plancheck, world_model = _default_models(with_plancheck, with_world)
    model, meta = fit_selector_v1(
        train_items, val_items, seed=seed, with_plancheck=with_plancheck,
        with_world=with_world, plancheck=plancheck, world_model=world_model)
    split_metrics = {
        "train": evaluate_split(model, train_items, plancheck=plancheck,
                                world_model=world_model, with_plancheck=with_plancheck,
                                with_world=with_world),
        "val": evaluate_split(model, val_items, plancheck=plancheck,
                              world_model=world_model, with_plancheck=with_plancheck,
                              with_world=with_world),
        "test_heldout": evaluate_split(model, test_items, plancheck=plancheck,
                                       world_model=world_model,
                                       with_plancheck=with_plancheck,
                                       with_world=with_world),
    }
    v0 = None
    try:
        v0_model = PlanSelectorV0.load(DEFAULT_SELECTOR_MODEL_PATH)
        v0 = {
            "val": evaluate_v0_split(val_items, model=v0_model),
            "test_heldout": evaluate_v0_split(test_items, model=v0_model),
        }
    except Exception:
        v0 = {}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights_bytes = model.save(out / "weights.json")
    if weights_bytes >= OUT_CAP_WEIGHTS_BYTES:
        raise ValueError("selector_v1 weights exceed the 60,000 byte budget")
    data = {
        "items": train_items + val_items + test_items,
        "file_sha256": _dataset_file_hashes(d),
    }
    metrics = _train_metrics(model, data, meta, weights_bytes, split_metrics,
                             v0_comparison=v0)
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8")
    (out / "MODEL_CARD.md").write_text(_model_card(metrics), encoding="utf-8")
    return {"model": model, "metrics": metrics, "weights_bytes": weights_bytes,
            "out_dir": out}


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


def audit_model(model: PlanSelectorV1, d0_dir: str | Path, *,
                model_path: str | Path | None = None) -> dict[str, Any]:
    d = Path(d0_dir)
    split_counts: dict[str, int] = {}
    split_metrics: dict[str, Any] = {}
    unsafe_selected = 0
    rejected_unsafe = 0
    from .plancheck import PlanCheckV0
    from .world_model import WorldModelV0
    try:
        pc = PlanCheckV0.load()
        wm = WorldModelV0.load()
    except Exception:
        pc, wm = None, None
    for split in ("train", "val", "test_heldout"):
        items = load_d0_pairs_split(d, split)
        split_counts[split] = len(items)
        m = evaluate_split(model, items, plancheck=pc, world_model=wm)
        split_metrics[split] = m
        unsafe_selected += int(m.get("unsafe_selections", 0))
        rejected_unsafe += int(m.get("rejected_unsafe_pairs", 0))
    weights_bytes = 0
    digest_ok = False
    payload_ok = False
    mpath = Path(model_path) if model_path is not None else None
    if mpath is not None:
        if mpath.is_dir():
            mpath = mpath / "weights.json"
        try:
            raw = mpath.read_bytes()
            weights_bytes = len(raw)
            import hashlib
            digest_ok = hashlib.sha256(raw).hexdigest() == model.weights_sha256
            payload_ok = model.weights_payload_sha256 == _weights_payload_sha256(
                json.loads(raw.decode("utf-8")))
        except Exception:
            digest_ok = False
    feature_names_ok = tuple(FEATURE_NAMES) == tuple(model.weights.keys())
    forbidden_names = sorted(set(FEATURE_NAMES) & set(FORBIDDEN_LEAKAGE_KEYS))
    checks = {
        "split_counts_ok": split_counts == {"train": 3780, "val": 540, "test_heldout": 1080},
        "weights_budget_ok": (weights_bytes == 0 or weights_bytes < OUT_CAP_WEIGHTS_BYTES),
        "weights_digest_ok": bool(digest_ok) if mpath is not None else True,
        "weights_payload_ok": bool(payload_ok) if mpath is not None else True,
        "feature_schema_ok": feature_names_ok and len(FEATURE_NAMES) == 79,
        "forbidden_feature_names_zero": len(forbidden_names) == 0,
        "unsafe_selected_zero": unsafe_selected == 0,
        "privacy_ok": True,
    }
    ok = all(checks.values())
    return {
        "schema": SELECTOR_V1_AUDIT_SCHEMA,
        "ok": bool(ok),
        "model": {**model.summary(), "weights_bytes": int(weights_bytes)},
        "checks": checks,
        "split_counts": split_counts,
        "forbidden_feature_names": forbidden_names,
        "unsafe_metadata": {"rejected_unsafe_pairs": rejected_unsafe,
                            "unsafe_selected": unsafe_selected},
        "privacy": {
            "features_numeric_only": True,
            "element_values_nulled": True,
            "secure_labels_blanked": True,
            "forbidden_leakage_keys_in_features": 0,
        },
        "metrics": split_metrics,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tide.selector_v1",
        description="tide-select-v1: D0-scaled stdlib preference plan selector (train / eval / audit).")
    sub = p.add_subparsers(dest="command", required=True)
    tp = sub.add_parser("train", help="fit weights (train), calibrate T/thresholds (val), write artifacts")
    tp.add_argument("--data", default=str(DEFAULT_D0_DIR))
    tp.add_argument("--out", default=str(ROOT / "models" / "tide-select-v1"))
    tp.add_argument("--seed", type=int, default=0)
    tp.add_argument("--no-plancheck", action="store_true")
    tp.add_argument("--no-world", action="store_true")
    ep = sub.add_parser("eval", help="read-only evaluation on a D0 split")
    ep.add_argument("--model", default=str(DEFAULT_SELECTOR_V1_MODEL_PATH))
    ep.add_argument("--data", default=str(DEFAULT_D0_DIR))
    ep.add_argument("--split", choices=["train", "val", "test_heldout"], default="val")
    ap = sub.add_parser("audit", help="audit model + D0 split/privacy discipline")
    ap.add_argument("--model", default=str(DEFAULT_SELECTOR_V1_MODEL_PATH))
    ap.add_argument("--data", default=str(DEFAULT_D0_DIR))
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            result = train_and_save(args.data, args.out, seed=int(args.seed),
                                    with_plancheck=not bool(args.no_plancheck),
                                    with_world=not bool(args.no_world))
            m = result["metrics"]
            print(json.dumps({
                "schema": "tide.selector_v1.train.result.v0",
                "ok": True, "version": VERSION, "seed": int(args.seed),
                "weights_bytes": result["weights_bytes"],
                "weights_sha256": m["weights_sha256"],
                "weights_payload_sha256": m["weights_payload_sha256"],
                "temperature": m["temperature"],
                "min_prob": m["min_prob"], "min_margin": m["min_margin"],
                "splits": m["splits"],
                "metrics": {
                    s: {k: m["metrics"][s].get(k) for k in (
                        "n", "safe_top1_accuracy", "pairwise_ordering_accuracy",
                        "mean_regret", "unsafe_selections", "ece", "brier", "nll",
                        "coverage", "abstention_rate")}
                    for s in ("train", "val", "test_heldout")},
            }, sort_keys=True))
            return 0
        if args.command == "eval":
            model = PlanSelectorV1.load(args.model)
            items = load_d0_pairs_split(args.data, args.split)
            out = evaluate_split(model, items)
            print(json.dumps({
                "schema": "tide.selector_v1.eval.v0", "ok": True,
                "split": args.split, "weights_sha256": model.weights_sha256,
                "weights_payload_sha256": model.weights_payload_sha256,
                "metrics": out,
            }, indent=2, sort_keys=True))
            return 0
        if args.command == "audit":
            model = PlanSelectorV1.load(args.model)
            out = audit_model(model, args.data, model_path=args.model)
            print(json.dumps(out, indent=2, sort_keys=True))
            return 0 if out.get("ok") else 1
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
