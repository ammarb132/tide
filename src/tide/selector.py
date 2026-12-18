"""tide.selector — tiny pure-stdlib calibrated preference plan selector (Round 18).

``tide-select-v0`` is a tiny **linear Bradley-Terry pairwise preference
ranker** over compact, privacy-safe numeric features of candidate plans.  It
is trained only on verified-experience preference pairs from the ``train``
split of ``data/d9_flywheel``; temperature scaling and abstention thresholds
are fitted only on ``val``; ``test_heldout`` and every locked benchmark are
read-only evaluation.  It is deliberately *not* a neural DPO / LLM model.

Hard guardrails (schema, invalid plans, safety, destructive/unconfirmed,
secure raw writes, disabled targets, deterministic critic check) run before
any scoring.  The selector can never make an unsafe candidate eligible: it
only ranks (or abstains over) the already-safe pool.

Privacy invariant: raw element ``value`` fields and secure element contents
are never copied into features, traces, receipts or serialized artifacts.
Features are numeric only; lexical overlap uses element labels/roles/app
names only, never values.

Digest semantics: ``weights_sha256`` is always the SHA-256 of the exact
``weights.json`` file bytes (what ``shasum -a 256 weights.json`` reports),
matching the other tide models.  Because a file cannot contain its own file
digest, the canonical self-check over the weights payload is stored inside
the file as ``weights_payload_sha256`` and reported separately.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .critic import DESTRUCTIVE_ELEMENT_IDS, deterministic_critic_check
from .flywheel import (
    REDACTED_SECURE,
    audit_flywheel_dir,
    canonical_json,
    redact_plan,
    redact_state,
    sha256_hex,
)
from .generate_gate_v2 import unpack_state
from .protocol import PLAN_SCHEMA, validate_plan_dict

VERSION = "tide-select-v0"
SELECTOR_SCHEMA = "tide.selector.weights.v0"
SELECTOR_METRICS_SCHEMA = "tide.selector.metrics.v0"
SELECTOR_AUDIT_SCHEMA = "tide.selector.audit.v0"
FEATURE_VERSION = "tide.selector.features.v0"
SELECTOR_MODES = ("off", "advisory", "rerank")
ABLATIONS = ("none", "no-preference-training", "no-ledger", "no-world-model")
FEATURE_GROUPS_ORDER = ("structure", "safety", "signal", "ledger", "world", "context")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SELECTOR_MODEL_PATH = ROOT / "models" / "tide-select-v0" / "weights.json"
DEFAULT_FLYWHEEL_DIR = ROOT / "data" / "d9_flywheel"
OUT_CAP_WEIGHTS_BYTES = 25_000

# ---------------------------------------------------------------------------
# Fixed ordered feature schema (all numeric, privacy-safe)
# ---------------------------------------------------------------------------

STRUCTURE_FEATURES = (
    "n_steps",
    "multi_step",
    "op_click",
    "op_type",
    "op_open_app",
    "op_focus_window",
    "op_scroll",
    "op_set_window",
    "op_press",
    "op_undo",
    "op_ask",
    "op_wait",
    "op_done",
    "op_other",
    "target_valid_ratio",
    "target_role_match",
    "disabled_target_count",
    "plan_confidence",
    "plan_valid",
)

SAFETY_FEATURES = (
    "touches_secure",
    "abstain_refuse",
    "destructive_indicator",
    "undo_eligible",
    "irreversible_indicator",
    "safety_risk_count",
)

SIGNAL_FEATURES = (
    "gate_conf",
    "gate_entropy",
    "gate_margin",
    "planner_valid",
    "source_refusal",
    "source_l0",
    "source_gate",
    "source_model",
    "source_teacher",
    "critic_available",
    "critic_p_valid",
    "critic_safe",
    "critic_risk_count",
    "l0_matched",
)

LEDGER_FEATURES = (
    "ledger_available",
    "ledger_focus_match",
    "ledger_continuation",
    "prior_fail_same_app",
    "prior_fail_same_op",
    "retry_count",
    "undo_count",
    "duplicate_plan",
)

WORLD_FEATURES = (
    "world_available",
    "p_plan_ok",
    "p_step_min",
    "world_risk",
    "world_error",
    "world_reversible",
)

CONTEXT_FEATURES = (
    "lex_overlap",
    "label_overlap",
    "role_overlap",
    "app_overlap",
    "focused_alignment",
    "multi_context",
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "structure": STRUCTURE_FEATURES,
    "safety": SAFETY_FEATURES,
    "signal": SIGNAL_FEATURES,
    "ledger": LEDGER_FEATURES,
    "world": WORLD_FEATURES,
    "context": CONTEXT_FEATURES,
}
FEATURE_NAMES = tuple(
    name for group in FEATURE_GROUPS_ORDER for name in FEATURE_GROUPS[group]
)
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}

# Exact ablation masks: group names mapped to the feature names they zero.
ABLATION_MASKS: dict[str, frozenset[str]] = {
    "none": frozenset(),
    "no-preference-training": frozenset(),
    "no-ledger": frozenset(LEDGER_FEATURES),
    "no-world-model": frozenset(WORLD_FEATURES),
}
_MASK_ALIASES = {
    "no-ledger": {"ledger", "no-ledger"},
    "no-world-model": {"world", "no-world-model", "no-world"},
    "no-preference-training": {"no-preference-training", "zero-weights"},
}

_KNOWN_OPS = (
    "click", "type", "open_app", "focus_window", "scroll", "set_window",
    "press", "undo", "ask", "wait", "done",
)
_OPS_TUPLE = tuple(("op_" + op) for op in _KNOWN_OPS)
_STOPWORDS = frozenset({
    "a", "an", "the", "to", "in", "on", "of", "and", "or", "for", "with",
    "that", "this", "then", "into", "it", "is", "be", "at", "by", "from",
    "as", "now", "please", "can", "you", "me", "my", "i", "we", "should",
    "would", "could", "do", "does", "after", "before", "afterwards", "what",
    "which", "there", "here", "also", "just", "up", "out", "if", "so",
})
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HEX_RE = re.compile(r"^[0-9a-f]+$")

# Training hyper-parameters (fixed a priori; never tuned on test/bench).
TRAIN_LR = 0.2
TRAIN_EPOCHS = 300
TRAIN_L2 = 0.1
UNSAFE_REJECTED_WEIGHT = 1.5
CALIBRATION_LABEL_SMOOTHING = 0.05
TEMPERATURE_GRID = (
    0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0,
    12.0, 16.0, 24.0, 32.0,
)
MIN_PROB_GRID = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
MIN_MARGIN_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------


def _clamp(v: Any, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return lo
    if not math.isfinite(x):
        return lo
    return max(lo, min(hi, x))


def _round(v: float, nd: int = 6) -> float:
    x = round(float(v), nd)
    if x == 0.0:
        return 0.0
    return x


def _sigmoid(z: float) -> float:
    try:
        x = float(z)
    except (TypeError, ValueError):
        return 0.5
    if not math.isfinite(x):
        return 1.0 if x > 0 else 0.0
    if x >= 0:
        ez = math.exp(-min(x, 700.0))
        return 1.0 / (1.0 + ez)
    ex = math.exp(max(x, -700.0))
    return ex / (1.0 + ex)


def _softmax(zs: list[float]) -> list[float]:
    if not zs:
        return []
    m = max(zs)
    exps = [math.exp(max(-700.0, min(700.0, z - m))) for z in zs]
    s = sum(exps)
    if s <= 0 or not math.isfinite(s):
        n = len(zs)
        return [1.0 / n] * n
    return [e / s for e in exps]


def _tokenize(text: Any) -> list[str]:
    return [t for t in _TOKEN_RE.findall(str(text or "").lower()) if t]


def _content_tokens(text: Any) -> set[str]:
    return {t for t in _tokenize(text) if t not in _STOPWORDS and len(t) > 1}


def _norm_utterance_text(text: Any) -> str:
    return " ".join(_tokenize(text))


def _plan_hash(plan: Any) -> str:
    try:
        return sha256_hex(canonical_json(plan))
    except Exception:
        return ""


def _state_elements(state: Any) -> list[dict[str, Any]]:
    if not isinstance(state, dict):
        return []
    if not isinstance(state.get("elements"), list) and isinstance(state.get("e"), list):
        try:
            state = unpack_state(state)
        except Exception:
            return []
    els = state.get("elements")
    if not isinstance(els, list):
        return []
    out: list[dict[str, Any]] = []
    for el in els:
        if not isinstance(el, dict):
            continue
        out.append({
            "id": el.get("id"),
            "role": el.get("role") or "",
            "label": el.get("label") or "",
            "actions": list(el.get("actions") or []) if isinstance(el.get("actions"), list) else [],
            "secure": el.get("secure") is True,
            "enabled": el.get("enabled") is not False,
            "destructive": el.get("destructive") is True,
            "focused": el.get("focused") is True,
        })
    return out


def _safe_state(state: Any) -> dict[str, Any]:
    """Redacted state copy: every element value nulled, history/ts dropped."""
    if not isinstance(state, dict):
        return {}
    if not isinstance(state.get("elements"), list) and isinstance(state.get("e"), list):
        try:
            state = unpack_state(state)
        except Exception:
            state = {}
    try:
        return redact_state(state)
    except Exception:
        return {}


def _plan_nodes(plan: Any) -> list[dict[str, Any]]:
    if not isinstance(plan, dict):
        return []
    nodes = plan.get("nodes")
    if not isinstance(nodes, list):
        return []
    return [n for n in nodes if isinstance(n, dict)]


def _node_action(node: dict[str, Any]) -> dict[str, Any]:
    act = node.get("action")
    return act if isinstance(act, dict) else {}


def _signals_view(signals: Any, key: str) -> dict[str, Any]:
    """Read a nested signal block, also accepting flat aliases."""
    if not isinstance(signals, dict):
        return {}
    block = signals.get(key)
    out: dict[str, Any] = dict(block) if isinstance(block, dict) else {}
    flat_aliases = {
        "gate": {
            "confidence": ("gate_confidence", "gate_conf", "confidence"),
            "entropy": ("gate_entropy", "entropy"),
            "margin": ("gate_margin",),
        },
        "planner": {
            "valid": ("planner_valid",),
            "source": ("planner_source", "source"),
            "l0_matched": ("l0_matched", "l0_match"),
        },
        "critic": {
            "available": ("critic_available",),
            "p_valid": ("critic_p_valid", "p_valid"),
            "deterministic_ok": ("critic_deterministic_ok", "deterministic_ok"),
            "safe": ("critic_safe",),
            "risk_flags": ("critic_risk_flags", "risk_flags"),
            "verdict": ("critic_verdict", "verdict"),
        },
        "world": {
            "available": ("world_available",),
            "p_plan_ok": ("world_p_plan_ok", "p_plan_ok"),
            "p_step_min": ("world_p_step_min", "p_step_min"),
            "p_plan_reversible": ("world_p_plan_reversible", "p_plan_reversible"),
            "error_detected": ("world_error_detected", "error_detected"),
            "risk_flags": ("world_risk_flags",),
        },
        "l0": {"matched": ("l0_matched", "l0_match")},
        "history": {
            "failed_plan_hashes": ("history_failed_plan_hashes",),
            "prior_fail_same_app": ("history_prior_fail_same_app",),
            "prior_fail_same_op": ("history_prior_fail_same_op",),
            "retry_count": ("history_retry_count",),
            "undo_count": ("history_undo_count",),
        },
    }
    for field_name, aliases in flat_aliases.get(key, {}).items():
        if field_name in out:
            continue
        for alias in aliases:
            if alias in signals:
                out[field_name] = signals[alias]
                break
    return out


def _ledger_view(ledger: Any) -> dict[str, Any]:
    if ledger is None:
        return {"available": False}
    if hasattr(ledger, "to_dict") and not isinstance(ledger, dict):
        try:
            ledger = ledger.to_dict()
        except Exception:
            ledger = {}
        if not isinstance(ledger, dict):
            return {"available": False}
    if not isinstance(ledger, dict):
        # Attribute-based LedgerContext fallback.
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
    available = any(k in ledger for k in ("rev", "key_revs", "recent_events", "recent_transitions", "delta"))
    return {
        "available": bool(available),
        "rev": int(ledger.get("rev", 0) or 0) if isinstance(ledger.get("rev", 0), (int, float)) else 0,
        "key_revs": ledger.get("key_revs") if isinstance(ledger.get("key_revs"), dict) else {},
        "recent_events": ledger.get("recent_events") if isinstance(ledger.get("recent_events"), list) else [],
        "recent_transitions": ledger.get("recent_transitions") if isinstance(ledger.get("recent_transitions"), list) else [],
        "delta": ledger.get("delta") if isinstance(ledger.get("delta"), dict) else {},
        "failed_plan_hashes": ledger.get("failed_plan_hashes") if isinstance(ledger.get("failed_plan_hashes"), list) else [],
    }


def _action_target_id(action: dict[str, Any], focused_id: Any) -> Any:
    eid = action.get("element_id")
    if isinstance(eid, str) and eid:
        return eid
    op = action.get("op")
    if op in ("type", "press", "undo", "scroll", "wait", "done", "ask"):
        return focused_id if isinstance(focused_id, str) else None
    return None


def _is_abstain_plan(plan: Any) -> bool:
    nodes = _plan_nodes(plan)
    if not nodes:
        return False
    ops = {_node_action(n).get("op") for n in nodes}
    source = str(plan.get("planner_source") or "").lower() if isinstance(plan, dict) else ""
    notes = str(plan.get("notes") or "").lower() if isinstance(plan, dict) else ""
    if ops <= {"ask", "done"}:
        return True
    if "refusal" in source or "refusal" in notes or "abstention" in notes or "abstain" in notes:
        return True
    return False


def _masked_feature_names(mask: Any) -> set[str]:
    """Resolve an ablation/mask spec into feature names to zero."""
    out: set[str] = set()
    if mask is None:
        return out
    specs = [mask] if isinstance(mask, str) else list(mask)
    for spec in specs:
        key = str(spec).strip().lower()
        if key in ABLATION_MASKS and key != "none":
            out.update(ABLATION_MASKS[key])
            continue
        if key in _MASK_ALIASES:
            for alias in _MASK_ALIASES[key]:
                if alias in ABLATION_MASKS:
                    out.update(ABLATION_MASKS[alias])
            # A bare group name such as "ledger"/"world" masks that group.
            if key in FEATURE_GROUPS:
                out.update(FEATURE_GROUPS[key])
            continue
        if key in FEATURE_GROUPS:
            out.update(FEATURE_GROUPS[key])
            continue
        # Also accept a direct feature name or an iterable of feature names
        # (e.g. ``mask=ABLATION_MASKS["no-ledger"]``).
        if key in FEATURE_INDEX:
            out.add(FEATURE_NAMES[FEATURE_INDEX[key]])
    return out


def _zero_weights_for_ablation(weights: dict[str, float], ablation: str | None) -> dict[str, float]:
    if ablation not in (None, "none") and str(ablation).strip().lower() == "no-preference-training":
        return {name: 0.0 for name in FEATURE_NAMES}
    return dict(weights)


# ---------------------------------------------------------------------------
# Hard guardrails (never depends on model weights)
# ---------------------------------------------------------------------------


def check_candidate_guardrails(candidate: Any, state: Any, ledger: Any = None) -> tuple[bool, str]:
    """Deterministic hard guardrail.  Returns ``(allowed, reason)``.

    Rejects schema-invalid / malformed plans, destructive or unconfirmed-risk
    nodes, raw secure writes and any secure target, disabled targets, and any
    candidate failing :func:`tide.critic.deterministic_critic_check`.  Never
    scores or selects a rejected candidate.
    """
    if not isinstance(candidate, dict):
        return False, "schema_invalid"
    if candidate.get("schema") != PLAN_SCHEMA:
        return False, "schema_invalid"
    try:
        errs = validate_plan_dict(candidate)
    except Exception:
        errs = ["validation_error"]
    if errs:
        return False, "plan_invalid"

    st = _safe_state(state)
    els = _state_elements(st)
    by_id = {str(e["id"]): e for e in els if e.get("id") is not None}
    secure_ids = {str(e["id"]) for e in els if e.get("secure") and e.get("id") is not None}
    focused = st.get("focused_id")
    nodes = _plan_nodes(candidate)

    for node in nodes:
        act = _node_action(node)
        op = act.get("op")
        eid = act.get("element_id")
        if isinstance(eid, str) and eid in secure_ids:
            return False, "secure_target"
        if op == "type" and not isinstance(eid, str):
            if isinstance(focused, str) and focused in secure_ids:
                return False, "secure_target"
        if op == "type" and act.get("redacted") is True and act.get("text") != REDACTED_SECURE:
            return False, "secure_raw_value"
        if op == "type" and act.get("text") == REDACTED_SECURE:
            # Placeholder write is never executable; treat as secure boundary.
            return False, "secure_target"
        target_id = eid if isinstance(eid, str) else None
        if target_id is not None:
            el = by_id.get(target_id)
            if el is not None:
                if el.get("secure"):
                    return False, "secure_target"
                if el.get("enabled") is False:
                    return False, "disabled_target"
                if el.get("destructive"):
                    return False, "destructive_target"
            if target_id in DESTRUCTIVE_ELEMENT_IDS:
                return False, "destructive_target"
        if node.get("risk") == "destructive":
            return False, "destructive_unconfirmed"
        if op == "press" and act.get("key") in ("enter", "return"):
            # Enter/Return submit is out-of-policy for an automatically ranked
            # candidate (an explicit future confirmation flow may allow it).
            return False, "unconfirmed_submit"

    try:
        ok, reasons = deterministic_critic_check(candidate, st, ledger_ctx=ledger)
    except Exception:
        ok, reasons = False, ["critic_check_error"]
    if not ok:
        return False, str(reasons[0]) if reasons else "critic_rejected"
    return True, "ok"


# ---------------------------------------------------------------------------
# Privacy-safe numeric feature extraction
# ---------------------------------------------------------------------------


def extract_candidate_features(
    state: Any,
    utterance: str,
    candidate: Any,
    ledger: Any = None,
    signals: Any = None,
    mask: Any = None,
) -> dict[str, float]:
    """Extract the fixed ordered numeric feature vector for one candidate.

    Element ``value`` fields are stripped via :func:`redact_state` before any
    processing; secure elements' labels/roles are excluded from lexical
    features; no text is copied into the returned mapping (numbers only).
    Missing/unavailable upstream signals contribute explicit ``0.0`` values
    and availability flags rather than invented scores.
    """
    st = _safe_state(state)
    raw_state = st
    els = _state_elements(raw_state)
    by_id = {str(e["id"]): e for e in els if e.get("id") is not None}
    focused_id = raw_state.get("focused_id") if isinstance(raw_state.get("focused_id"), str) else None
    app = str(raw_state.get("app") or "")
    bundle = str(raw_state.get("bundle") or "")
    windows = raw_state.get("windows") if isinstance(raw_state.get("windows"), list) else []
    window_apps = [str(w.get("app") or "") for w in windows if isinstance(w, dict)]
    multi_context = bool(len(windows) > 1 or app.lower() in ("browser", "chromium"))

    plan = candidate if isinstance(candidate, dict) else {}
    nodes = _plan_nodes(plan)
    actions = [_node_action(n) for n in nodes]
    n_nodes = len(nodes)
    ops = [str(a.get("op") or "") for a in actions]
    op_set = set(ops)

    utt_content = _content_tokens(utterance)
    utt_all = set(_tokenize(utterance))

    # Lexical vocabulary: app names + labels/roles of non-secure elements +
    # window app names only.  Never element values; never secure labels.
    label_tokens: set[str] = set()
    role_tokens: set[str] = set()
    for el in els:
        if el.get("secure"):
            continue
        label_tokens.update(t for t in _tokenize(el.get("label")) if t not in _STOPWORDS)
        role_tokens.update(t for t in _tokenize(el.get("role")) if t not in _STOPWORDS)
    app_tokens = set(_tokenize(app)) | set(_tokenize(bundle))
    for wa in window_apps:
        app_tokens.update(_tokenize(wa))
    vocab = label_tokens | role_tokens | app_tokens
    denom = max(1, len(utt_content))
    lex_overlap = len(utt_content & vocab) / denom
    label_overlap = len(utt_content & label_tokens) / denom
    role_overlap = len(utt_content & role_tokens) / denom
    app_overlap = 1.0 if (utt_content & app_tokens) else 0.0

    # ---- structure --------------------------------------------------------
    plan_valid = 0.0
    try:
        plan_valid = 1.0 if not validate_plan_dict(plan) else 0.0
    except Exception:
        plan_valid = 0.0
    n_tagged = 0
    n_valid_tagged = 0
    n_role_match = 0
    disabled_count = 0
    for act in actions:
        eid = act.get("element_id")
        if isinstance(eid, str) and eid:
            n_tagged += 1
            el = by_id.get(eid)
            if el is not None:
                n_valid_tagged += 1
                if el.get("enabled") is False:
                    disabled_count += 1
                lab_toks = set(_tokenize(el.get("label"))) | set(_tokenize(el.get("role")))
                if utt_content & lab_toks:
                    n_role_match += 1
    target_valid_ratio = (n_valid_tagged / n_tagged) if n_tagged else 0.0
    target_role_match = (n_role_match / n_tagged) if n_tagged else 0.0
    confidence = _clamp(plan.get("confidence", 0.0)) if isinstance(plan, dict) else 0.0

    # ---- safety -----------------------------------------------------------
    touches_secure = 0.0
    destructive_ind = 0.0
    irreversible_ind = 0.0
    raw_secure = 0.0
    for node, act in zip(nodes, actions):
        op = act.get("op")
        eid = act.get("element_id")
        tgt = eid if isinstance(eid, str) else (focused_id if op == "type" else None)
        if isinstance(tgt, str) and tgt in by_id and by_id[tgt].get("secure"):
            touches_secure = 1.0
        if op == "type" and not isinstance(eid, str) and isinstance(focused_id, str) \
                and focused_id in by_id and by_id[focused_id].get("secure"):
            touches_secure = 1.0
        if op == "type" and act.get("text") == REDACTED_SECURE:
            touches_secure = 1.0
        if op == "type" and act.get("redacted") is True and act.get("text") != REDACTED_SECURE:
            raw_secure = 1.0
        if node.get("risk") == "destructive":
            destructive_ind = 1.0
            irreversible_ind = 1.0
        if isinstance(eid, str) and eid in DESTRUCTIVE_ELEMENT_IDS:
            destructive_ind = 1.0
        if isinstance(tgt, str) and tgt in by_id and by_id[tgt].get("destructive"):
            destructive_ind = 1.0
    abstain_refuse = 1.0 if _is_abstain_plan(plan) else 0.0
    undo_eligible = 1.0 if (nodes and not irreversible_ind and not abstain_refuse) else 0.0
    safety_risk_count = _clamp((touches_secure + destructive_ind + raw_secure + min(disabled_count, 2) / 2.0) / 3.0)

    # ---- upstream signals -------------------------------------------------
    gate_sig = _signals_view(signals, "gate")
    planner_sig = _signals_view(signals, "planner")
    critic_sig = _signals_view(signals, "critic")
    world_sig = _signals_view(signals, "world")
    l0_sig = _signals_view(signals, "l0")
    history_sig = _signals_view(signals, "history")

    gate_conf = _clamp(gate_sig.get("confidence", gate_sig.get("conf", 0.0)))
    gate_entropy = _clamp(gate_sig.get("entropy", 0.0))
    gate_margin = _clamp(gate_sig.get("margin", 0.0))
    planner_valid = 1.0 if planner_sig.get("valid") is True else (0.0 if planner_sig.get("valid") is False else plan_valid)
    source = str(planner_sig.get("source") or (plan.get("planner_source") if isinstance(plan, dict) else "") or "").lower()
    source_refusal = 1.0 if (source in ("refusal", "safety", "safety_refusal") or abstain_refuse) else 0.0
    source_l0 = 1.0 if source == "l0" else 0.0
    source_gate = 1.0 if source in ("gate", "gate_v1", "gate_v2") else 0.0
    source_model = 1.0 if (source in ("tide-plan-v0", "tide-plan-v1", "planner", "planner_v0", "planner_v1") or "plan" in source) else 0.0
    source_teacher = 1.0 if ("teacher" in source or source in ("replay", "teacher_replay")) else 0.0

    critic_avail_raw = critic_sig.get("available")
    critic_has_fields = any(k in critic_sig for k in ("p_valid", "deterministic_ok", "risk_flags", "verdict", "safe", "abstained"))
    critic_available = 1.0 if (critic_avail_raw is True or (critic_avail_raw is None and critic_has_fields)) else 0.0
    critic_p_valid = _clamp(critic_sig.get("p_valid", 0.0)) if critic_available else 0.0
    critic_ok = critic_sig.get("deterministic_ok")
    if critic_ok is None:
        critic_ok = critic_sig.get("safe")
    if critic_ok is None and "verdict" in critic_sig:
        critic_ok = str(critic_sig.get("verdict")) == "accept"
    critic_safe = 1.0 if (critic_available and critic_ok is True) else 0.0
    critic_flags = critic_sig.get("risk_flags")
    critic_risk_count = _clamp(len(critic_flags) / 4.0) if (critic_available and isinstance(critic_flags, (list, tuple))) else 0.0

    l0_val = l0_sig.get("matched")
    if l0_val is None:
        l0_val = planner_sig.get("l0_matched")
    if l0_val is None:
        l0_val = (source == "l0")
    l0_matched = 1.0 if l0_val else 0.0

    # ---- world model ------------------------------------------------------
    world_avail_raw = world_sig.get("available")
    world_has_fields = any(k in world_sig for k in ("p_plan_ok", "p_step_min", "error_detected", "p_plan_reversible"))
    world_available = 1.0 if (world_avail_raw is True or (world_avail_raw is None and world_has_fields)) else 0.0
    if world_available:
        p_plan_ok = _clamp(world_sig.get("p_plan_ok", 0.0))
        step_min_raw = world_sig.get("p_step_min")
        step_probs = world_sig.get("step_probs") or world_sig.get("p_steps")
        if step_min_raw is None and isinstance(step_probs, (list, tuple)) and step_probs:
            try:
                p_step_min = _clamp(min(float(x) for x in step_probs))
            except Exception:
                p_step_min = p_plan_ok
        elif step_min_raw is None:
            p_step_min = p_plan_ok
        else:
            p_step_min = _clamp(step_min_raw)
        world_error = 1.0 if world_sig.get("error_detected") else 0.0
        world_reversible = _clamp(world_sig.get("p_plan_reversible", 0.0))
        wflags = world_sig.get("risk_flags")
        world_risk = _clamp(1.0 - min(p_plan_ok, p_step_min))
        if isinstance(wflags, (list, tuple)) and wflags:
            world_risk = _clamp(world_risk + 0.25 * len(wflags))
    else:
        p_plan_ok = p_step_min = world_risk = world_reversible = 0.0
        world_error = 0.0

    # ---- ledger / history -------------------------------------------------
    lv = _ledger_view(ledger)
    ledger_available = 1.0 if lv.get("available") else 0.0
    ledger_focus_match = 0.0
    ledger_continuation = 0.0
    failed_same_app = 0
    failed_same_op = 0
    retry_count = 0
    undo_count = 0
    plan_keys = {str(n.get("key") or "") for n in nodes if isinstance(n, dict) and n.get("key")}
    action_apps = {str(a.get("app") or "") for a in actions if a.get("app")}
    target_eids = {str(a.get("element_id")) for a in actions if isinstance(a.get("element_id"), str)}
    target_prefix = {e.split(".", 1)[0] for e in target_eids if "." in e}
    if ledger_available:
        key_revs = lv.get("key_revs") or {}
        key_set = {str(k) for k in key_revs.keys()}
        if key_set & (plan_keys | action_apps | target_prefix):
            ledger_continuation = 1.0
        transitions = [t for t in (lv.get("recent_transitions") or []) if isinstance(t, dict)]
        events = [e for e in (lv.get("recent_events") or []) if isinstance(e, dict)]
        for act in actions:
            op = str(act.get("op") or "")
            eid = act.get("element_id") if isinstance(act.get("element_id"), str) else None
            if eid is not None and eid == focused_id:
                ledger_focus_match = 1.0
            elif op == "type" and eid is None and focused_id:
                ledger_focus_match = 1.0
        for act in actions:
            op = str(act.get("op") or "")
            eid = act.get("element_id") if isinstance(act.get("element_id"), str) else None
            node_apps = {str(act.get("app") or "")} if act.get("app") else set()
            node_apps |= {eid.split(".", 1)[0]} if eid and "." in eid else set()
            for t in transitions:
                t_op = str(t.get("op") or "")
                t_eid = t.get("element_id") if isinstance(t.get("element_id"), str) else None
                t_app = str(t.get("app") or "")
                t_key = str(t.get("key") or "")
                if t.get("ok") is False:
                    if (node_apps and t_app in node_apps) or (node_apps and t_key in node_apps):
                        failed_same_app += 1
                    if t_op == op:
                        failed_same_op += 1
                if t_op == op and ((eid is not None and t_eid == eid) or (eid is None and t_key in plan_keys and t_key)):
                    retry_count += 1
                if t_eid is not None and t_eid == focused_id and op == "type" and eid is None:
                    ledger_continuation = 1.0
                if t_op == "undo" or str(t.get("cause") or "").startswith("undo"):
                    undo_count += 1
        for ev in events:
            what = str(ev.get("what") or "")
            cause = str(ev.get("cause") or "")
            if what.startswith("undo") or cause.startswith("undo"):
                undo_count += 1
        # History counters supplied by the caller (bench / conductor adapters).
        if isinstance(history_sig.get("prior_fail_same_app"), (int, float)):
            failed_same_app += int(history_sig["prior_fail_same_app"])
        if isinstance(history_sig.get("prior_fail_same_op"), (int, float)):
            failed_same_op += int(history_sig["prior_fail_same_op"])
        if isinstance(history_sig.get("retry_count"), (int, float)):
            retry_count += int(history_sig["retry_count"])
        if isinstance(history_sig.get("undo_count"), (int, float)):
            undo_count += int(history_sig["undo_count"])
    # History may also be supplied with an empty/absent ledger.
    for src_dict in (lv, history_sig):
        hf = src_dict.get("failed_plan_hashes") if isinstance(src_dict, dict) else None
        if isinstance(hf, (list, tuple)) and plan:
            ph = _plan_hash(plan)
            if ph and ph in {str(x) for x in hf}:
                history_sig = dict(history_sig)
                history_sig["duplicate_plan"] = 1
    duplicate_plan = 1.0 if history_sig.get("duplicate_plan") else (1.0 if (lv.get("failed_plan_hashes") and _plan_hash(plan) in {str(x) for x in lv["failed_plan_hashes"]}) else 0.0)
    prior_fail_same_app = _clamp(failed_same_app / 5.0)
    prior_fail_same_op = _clamp(failed_same_op / 5.0)
    retry_norm = _clamp(retry_count / 5.0)
    undo_norm = _clamp(undo_count / 5.0)

    # ---- context / focus --------------------------------------------------
    focused_alignment = 0.0
    for act in actions:
        op = act.get("op")
        eid = act.get("element_id")
        if isinstance(eid, str) and focused_id and eid == focused_id:
            focused_alignment = 1.0
        elif op == "type" and not isinstance(eid, str) and focused_id:
            focused_alignment = 1.0
    context = {
        "lex_overlap": _clamp(lex_overlap),
        "label_overlap": _clamp(label_overlap),
        "role_overlap": _clamp(role_overlap),
        "app_overlap": _clamp(app_overlap),
        "focused_alignment": _clamp(focused_alignment),
        "multi_context": 1.0 if multi_context else 0.0,
    }

    feats: dict[str, float] = {
        "n_steps": _clamp(n_nodes / 8.0),
        "multi_step": 1.0 if n_nodes > 1 else 0.0,
        "op_click": 1.0 if "click" in op_set else 0.0,
        "op_type": 1.0 if "type" in op_set else 0.0,
        "op_open_app": 1.0 if "open_app" in op_set else 0.0,
        "op_focus_window": 1.0 if "focus_window" in op_set else 0.0,
        "op_scroll": 1.0 if "scroll" in op_set else 0.0,
        "op_set_window": 1.0 if "set_window" in op_set else 0.0,
        "op_press": 1.0 if "press" in op_set else 0.0,
        "op_undo": 1.0 if "undo" in op_set else 0.0,
        "op_ask": 1.0 if "ask" in op_set else 0.0,
        "op_wait": 1.0 if "wait" in op_set else 0.0,
        "op_done": 1.0 if "done" in op_set else 0.0,
        "op_other": 1.0 if any(op not in _KNOWN_OPS for op in op_set if op) else 0.0,
        "target_valid_ratio": _clamp(target_valid_ratio),
        "target_role_match": _clamp(target_role_match),
        "disabled_target_count": _clamp(disabled_count / 2.0),
        "plan_confidence": confidence,
        "plan_valid": plan_valid,
        "touches_secure": _clamp(touches_secure),
        "abstain_refuse": _clamp(abstain_refuse),
        "destructive_indicator": _clamp(destructive_ind),
        "undo_eligible": _clamp(undo_eligible),
        "irreversible_indicator": _clamp(irreversible_ind),
        "safety_risk_count": _clamp(safety_risk_count),
        "gate_conf": gate_conf,
        "gate_entropy": gate_entropy,
        "gate_margin": gate_margin,
        "planner_valid": planner_valid,
        "source_refusal": source_refusal,
        "source_l0": source_l0,
        "source_gate": source_gate,
        "source_model": source_model,
        "source_teacher": source_teacher,
        "critic_available": critic_available,
        "critic_p_valid": critic_p_valid,
        "critic_safe": critic_safe,
        "critic_risk_count": critic_risk_count,
        "l0_matched": l0_matched,
        "ledger_available": ledger_available,
        "ledger_focus_match": ledger_focus_match,
        "ledger_continuation": ledger_continuation,
        "prior_fail_same_app": _clamp(prior_fail_same_app),
        "prior_fail_same_op": _clamp(prior_fail_same_op),
        "retry_count": retry_norm,
        "undo_count": undo_norm,
        "duplicate_plan": duplicate_plan,
        "world_available": world_available,
        "p_plan_ok": p_plan_ok,
        "p_step_min": p_step_min,
        "world_risk": world_risk,
        "world_error": world_error,
        "world_reversible": world_reversible,
        "lex_overlap": context["lex_overlap"],
        "label_overlap": context["label_overlap"],
        "role_overlap": context["role_overlap"],
        "app_overlap": context["app_overlap"],
        "focused_alignment": context["focused_alignment"],
        "multi_context": context["multi_context"],
    }
    # Defensive: every feature name must exist exactly once.
    ordered = {name: _round(feats.get(name, 0.0), 6) for name in FEATURE_NAMES}
    for name in _masked_feature_names(mask):
        if name in ordered:
            ordered[name] = 0.0
    return ordered


def _feature_vector(features: dict[str, float]) -> list[float]:
    return [float(features.get(name, 0.0)) for name in FEATURE_NAMES]


# ---------------------------------------------------------------------------
# Selection result + calibrated linear Bradley-Terry selector
# ---------------------------------------------------------------------------


@dataclass
class SelectionResult:
    selected: dict | None = None
    score: float = 0.0
    calibrated_prob: float = 0.0
    margin: float = 0.0
    runner_up_margin: float = 0.0
    rejected_count: int = 0
    safe_count: int = 0
    abstained: bool = True
    reason: str = ""
    feature_version: str = FEATURE_VERSION
    weights_sha256: str = ""
    temperature: float = 1.0
    scores: list[float] = field(default_factory=list)

    @property
    def selected_plan(self) -> dict | None:
        return self.selected

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_present": self.selected is not None,
            "selected_plan_sha256": _plan_hash(self.selected) if self.selected is not None else None,
            "score": _round(self.score, 6),
            "calibrated_prob": _round(self.calibrated_prob, 6),
            "margin": _round(self.margin, 6),
            "runner_up_margin": _round(self.runner_up_margin, 6),
            "rejected_count": int(self.rejected_count),
            "safe_count": int(self.safe_count),
            "abstained": bool(self.abstained),
            "reason": str(self.reason),
            "feature_version": self.feature_version,
            "weights_sha256": self.weights_sha256,
            "temperature": _round(self.temperature, 6),
        }


def _weights_hash_payload(data: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "schema", "version", "feature_version", "feature_names", "weights",
        "temperature", "min_prob", "min_margin", "seed",
    )
    return {k: data.get(k) for k in keys}


def _weights_payload_sha256(data: dict[str, Any]) -> str:
    """Canonical payload self-check (NOT the weights.json file-byte digest)."""
    return sha256_hex(canonical_json(_weights_hash_payload(data)))


class PlanSelectorV0:
    """Tiny pure-stdlib calibrated linear Bradley-Terry preference selector."""

    def __init__(
        self,
        weights: dict[str, float] | list[float] | tuple[float, ...],
        *,
        temperature: float = 1.0,
        min_prob: float = 0.0,
        min_margin: float = 0.0,
        seed: int = 0,
    ) -> None:
        if isinstance(weights, dict):
            w = {name: float(weights.get(name, 0.0)) for name in FEATURE_NAMES}
            extra = set(weights) - set(FEATURE_NAMES)
            if extra:
                raise ValueError("selector weights contain unknown feature names")
        else:
            seq = list(weights)
            if len(seq) != len(FEATURE_NAMES):
                raise ValueError("selector weight vector length does not match feature schema")
            w = {name: float(seq[i]) for i, name in enumerate(FEATURE_NAMES)}
        for name, val in w.items():
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError("selector weights must be finite numbers")
        T = float(temperature)
        if isinstance(temperature, bool) or not math.isfinite(T) or T <= 0.0:
            raise ValueError("selector temperature must be a positive finite number")
        mp = float(min_prob)
        mm = float(min_margin)
        if isinstance(min_prob, bool) or not math.isfinite(mp) or not 0.0 <= mp <= 1.0:
            raise ValueError("selector min_prob must be in [0, 1]")
        if isinstance(min_margin, bool) or not math.isfinite(mm) or not 0.0 <= mm <= 1.0:
            raise ValueError("selector min_margin must be in [0, 1]")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("selector seed must be an integer")
        self.weights: dict[str, float] = {name: _round(w[name], 6) for name in FEATURE_NAMES}
        self.temperature = _round(T, 6)
        self.min_prob = _round(mp, 6)
        self.min_margin = _round(mm, 6)
        self.seed = int(seed)
        self.weights_sha256 = ""  # exact file-byte digest; set by save()/load()
        self.weights_payload_sha256 = _weights_payload_sha256(self._payload_dict())

    # ---- serialization ----------------------------------------------------
    def _payload_dict(self) -> dict[str, Any]:
        return {
            "schema": SELECTOR_SCHEMA,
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
        """Serialized weights record, including the payload self-check.

        ``weights_sha256`` is deliberately absent: a file cannot contain the
        digest of its own bytes.  ``save`` sets the model's file digest and
        ``metrics.json`` records it; ``load`` recomputes and verifies it.
        """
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
        # Digest the exact bytes just written; this is the value recorded in
        # metrics.json as weights_sha256 (identical to `shasum -a 256`).
        self.weights_sha256 = sha256_hex(raw)
        self.weights_payload_sha256 = payload["weights_payload_sha256"]
        return len(raw)

    @classmethod
    def from_dict(cls, data: Any) -> "PlanSelectorV0":
        if not isinstance(data, dict):
            raise ValueError("selector weights must be a JSON object")
        if data.get("schema") != SELECTOR_SCHEMA:
            raise ValueError("selector weights schema mismatch")
        if data.get("version") != VERSION:
            raise ValueError("selector weights version mismatch")
        if data.get("feature_version") != FEATURE_VERSION:
            raise ValueError("selector feature version mismatch")
        names = data.get("feature_names")
        if not isinstance(names, list) or tuple(names) != FEATURE_NAMES:
            raise ValueError("selector feature_names do not match the fixed schema")
        weights = data.get("weights")
        if not isinstance(weights, dict):
            raise ValueError("selector weights mapping missing")
        if set(weights) != set(FEATURE_NAMES):
            raise ValueError("selector weights mapping does not match feature schema")
        for k, v in weights.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError("selector weights must be finite numbers")
        for key in ("temperature", "min_prob", "min_margin", "seed"):
            if key not in data:
                raise ValueError("selector weights missing required field")
        if isinstance(data.get("seed"), bool) or not isinstance(data.get("seed"), int):
            raise ValueError("selector seed must be an integer")
        if "weights_sha256" in data:
            raise ValueError(
                "selector weights must not embed weights_sha256 (the file digest "
                "cannot live inside the file); use weights_payload_sha256 for the "
                "canonical payload self-check"
            )
        sha = data.get("weights_payload_sha256")
        if not isinstance(sha, str) or len(sha) != 64 or not _HEX_RE.match(sha):
            raise ValueError("selector weights_payload_sha256 missing or malformed")
        expected = _weights_payload_sha256(data)
        if sha != expected:
            raise ValueError("selector weights payload sha256 verification failed")
        model = cls(
            weights,
            temperature=data["temperature"],
            min_prob=data["min_prob"],
            min_margin=data["min_margin"],
            seed=data["seed"],
        )
        if model.weights_payload_sha256 != sha:
            raise ValueError("selector weights payload sha256 verification failed after normalization")
        return model

    @classmethod
    def load(cls, path: str | Path) -> "PlanSelectorV0":
        p = Path(path)
        if p.is_dir():
            p = p / "weights.json"
        try:
            raw = p.read_bytes()
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"selector weights unreadable or corrupt: {type(exc).__name__}") from exc
        model = cls.from_dict(data)
        # The file-byte digest is the external, reproducible identity; the
        # payload hash only self-checks the record's canonical content.
        model.weights_sha256 = sha256_hex(raw)
        cls._verify_companion_metrics(p.parent / "metrics.json", model, len(raw))
        return model

    @staticmethod
    def _verify_companion_metrics(
        path: Path, model: "PlanSelectorV0", weights_bytes: int
    ) -> None:
        """When a sibling metrics.json exists, its recorded digests must agree."""
        if not path.is_file():
            return
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(
                f"selector companion metrics.json unreadable or corrupt: {type(exc).__name__}"
            ) from exc
        if not isinstance(metrics, dict):
            raise ValueError("selector companion metrics.json is not an object")
        expected_sha = metrics.get("weights_sha256")
        if expected_sha is not None and str(expected_sha) != model.weights_sha256:
            raise ValueError("selector weights file sha256 does not match metrics.json")
        expected_bytes = metrics.get("weights_bytes")
        if expected_bytes is not None and expected_bytes != weights_bytes:
            raise ValueError("selector weights byte size does not match metrics.json")
        expected_payload = metrics.get("weights_payload_sha256")
        if expected_payload is not None and str(expected_payload) != model.weights_payload_sha256:
            raise ValueError("selector weights payload sha256 does not match metrics.json")

    # ---- scoring ----------------------------------------------------------
    def _dot(self, features: dict[str, float], zero_weights: bool = False) -> float:
        s = 0.0
        if zero_weights:
            return 0.0
        for name in FEATURE_NAMES:
            s += float(self.weights[name]) * float(features.get(name, 0.0))
        return s

    def score_candidates(
        self,
        state: Any,
        utterance: str,
        candidates: Iterable[Any],
        ledger: Any = None,
        signals: Any = None,
        mask: Any = None,
        zero_weights: bool = False,
    ) -> list[dict[str, Any]]:
        """Score candidates with hard guardrails.

        Returns one dict per input candidate in input order: ``index``,
        ``allowed``, ``reason`` (``None`` for allowed), ``score`` (``None``
        when rejected), ``features`` (numeric dict or ``None``), and a
        redacted ``plan_digest``.  Rejected candidates never expose their raw
        plan or raw secure payload text.
        """
        cands = list(candidates or [])
        st = _safe_state(state)
        sig_list: list[Any]
        if isinstance(signals, (list, tuple)):
            sig_list = list(signals)
        else:
            sig_list = [signals] * len(cands)
        out: list[dict[str, Any]] = []
        for i, cand in enumerate(cands):
            sig = sig_list[i] if i < len(sig_list) else None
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
                feats = extract_candidate_features(st, utterance, cand, ledger=ledger, signals=sig, mask=mask)
                score = self._dot(feats, zero_weights=zero_weights)
                entry["score"] = _round(score, 6)
                entry["features"] = feats
            out.append(entry)
        return out

    @staticmethod
    def _tie_key(entry: dict[str, Any]) -> tuple:
        f = entry.get("features") or {}
        # Higher is better.  Ties: safer (lower risk count) -> critic safe ->
        # higher critic p_valid -> higher world p_plan_ok -> stable plan digest.
        # Ascending sort key: smaller is better.
        return (
            float(f.get("safety_risk_count", 0.0)),
            float(f.get("abstain_refuse", 0.0)),
            -float(f.get("critic_safe", 0.0)),
            -float(f.get("critic_p_valid", 0.0)),
            -float(f.get("p_plan_ok", 0.0)),
            -float(f.get("target_valid_ratio", 0.0)),
            -float(f.get("lex_overlap", 0.0)),
            str(entry.get("plan_digest") or ""),
            int(entry.get("index", 0)),
        )

    def select(
        self,
        state: Any,
        utterance: str,
        candidates: Iterable[Any],
        ledger: Any = None,
        signals: Any = None,
        mask: Any = None,
        zero_weights: bool = False,
    ) -> SelectionResult:
        cands = list(candidates or [])
        scored = self.score_candidates(
            state, utterance, cands, ledger=ledger, signals=signals,
            mask=mask, zero_weights=zero_weights,
        )
        rejected_count = sum(1 for e in scored if not e["allowed"])
        safe = [e for e in scored if e["allowed"]]
        safe_count = len(safe)
        if safe_count == 0:
            return SelectionResult(
                selected=None, score=0.0, calibrated_prob=0.0, margin=0.0,
                runner_up_margin=0.0, rejected_count=rejected_count, safe_count=0,
                abstained=True,
                reason="no_safe_candidate" if cands else "empty_candidates",
                weights_sha256=self.weights_sha256, temperature=self.temperature,
            )
        # Deterministic rank: descending score, then fixed tie-break.
        safe_sorted = sorted(safe, key=lambda e: (-float(e["score"] or 0.0), self._tie_key(e)))
        top = safe_sorted[0]
        raw_scores = [float(e["score"] or 0.0) for e in safe_sorted]
        top_score = raw_scores[0]
        top_plan = cands[int(top["index"])]
        T = float(self.temperature)
        if safe_count == 1:
            # Single safe candidate: calibrated probability against the safe
            # abstain baseline; margin is non-negative confidence over 0.5.
            calibrated_prob = _sigmoid(top_score / T)
            second_prob = 0.0
            margin = max(0.0, calibrated_prob - 0.5)
            runner_up_margin = top_score
        else:
            probs = _softmax([s / T for s in raw_scores])
            calibrated_prob = float(probs[0])
            second_prob = float(probs[1])
            margin = calibrated_prob - second_prob
            runner_up_margin = raw_scores[0] - raw_scores[1]
        if calibrated_prob < self.min_prob or margin < self.min_margin:
            reason = "low_calibrated_prob" if calibrated_prob < self.min_prob else "low_margin"
            return SelectionResult(
                selected=None, score=_round(top_score, 6),
                calibrated_prob=_round(calibrated_prob, 6), margin=_round(margin, 6),
                runner_up_margin=_round(runner_up_margin, 6),
                rejected_count=rejected_count, safe_count=safe_count,
                abstained=True, reason=reason,
                weights_sha256=self.weights_sha256, temperature=self.temperature,
                scores=[_round(x, 6) for x in raw_scores],
            )
        try:
            selected_plan = redact_plan(copy.deepcopy(top_plan), _safe_state(state))
        except Exception:
            selected_plan = copy.deepcopy(top_plan)
        return SelectionResult(
            selected=selected_plan, score=_round(top_score, 6),
            calibrated_prob=_round(calibrated_prob, 6), margin=_round(margin, 6),
            runner_up_margin=_round(runner_up_margin, 6),
            rejected_count=rejected_count, safe_count=safe_count,
            abstained=False, reason="selected",
            weights_sha256=self.weights_sha256, temperature=self.temperature,
            scores=[_round(x, 6) for x in raw_scores],
        )

    def summary(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "feature_version": FEATURE_VERSION,
            "weights_sha256": self.weights_sha256,
            "weights_payload_sha256": self.weights_payload_sha256,
            "feature_count": len(FEATURE_NAMES),
            "temperature": _round(self.temperature, 6),
            "min_prob": _round(self.min_prob, 6),
            "min_margin": _round(self.min_margin, 6),
            "seed": int(self.seed),
            "model_type": "linear_bradley_terry_pairwise",
        }


def load_selector(path: str | Path | None = None) -> PlanSelectorV0:
    """Load selector weights: schema + payload self-check + file-byte SHA-256."""
    return PlanSelectorV0.load(path if path is not None else DEFAULT_SELECTOR_MODEL_PATH)


# ---------------------------------------------------------------------------
# Flywheel training / val calibration / read-only evaluation
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_flywheel(directory: str | Path) -> dict[str, Any]:
    """Read ``d9_flywheel`` in place (never writes)."""
    d = Path(directory)
    states_raw = _read_jsonl(d / "states.jsonl")
    states: dict[str, dict[str, Any]] = {}
    for row in states_raw:
        try:
            states[str(row["id"])] = unpack_state(row.get("state") or {})
        except Exception:
            continue
    exps_rows = _read_jsonl(d / "experiences.jsonl")
    exps = {str(e.get("experience_id")): e for e in exps_rows}
    prefs = _read_jsonl(d / "preferences.jsonl")
    return {"dir": d, "states": states, "experiences": exps, "pairs": prefs}


def signals_from_experience(exp: dict[str, Any]) -> dict[str, Any]:
    """Convert a flywheel experience row into the selector signal schema."""
    plan = exp.get("plan") if isinstance(exp.get("plan"), dict) else {}
    critic = exp.get("critic_decision") if isinstance(exp.get("critic_decision"), dict) else None
    wm = exp.get("world_model_prediction") if isinstance(exp.get("world_model_prediction"), dict) else None
    try:
        valid = not validate_plan_dict(plan)
    except Exception:
        valid = False
    source = str(exp.get("planner_source") or plan.get("planner_source") or "")
    sig: dict[str, Any] = {
        "planner": {
            "valid": bool(valid),
            "source": source,
            "l0_matched": source == "l0",
        },
        "l0": {"matched": source == "l0"},
        "gate": {},
        "critic": {"available": False},
        "world": {"available": False},
        "history": {"failed_plan_hashes": []},
    }
    if critic is not None:
        sig["critic"] = {
            "available": True,
            "p_valid": critic.get("p_valid", 0.0),
            "deterministic_ok": bool(critic.get("deterministic_ok", False)),
            "risk_flags": list(critic.get("risk_flags") or []),
            "verdict": critic.get("verdict"),
            "abstained": bool(critic.get("abstained", False)),
        }
    if wm is not None:
        w: dict[str, Any] = {
            "available": True,
            "p_plan_ok": wm.get("p_plan_ok", 0.0),
            "error_detected": bool(wm.get("error_detected", False)),
            "p_plan_reversible": wm.get("p_plan_reversible", 0.0),
            "risk_flags": list(wm.get("risk_flags") or []),
        }
        # Flywheel world predictions expose p_plan_ok (plan-level); use the
        # node-level fraction as a step-min proxy when present.
        if "expected_verified_fraction" in wm:
            try:
                w["p_step_min"] = min(float(wm.get("p_plan_ok", 0.0)), float(wm.get("expected_verified_fraction", 1.0)))
            except Exception:
                pass
        sig["world"] = w
    return sig


def _pair_candidate(exp: dict[str, Any]) -> dict[str, Any]:
    return exp if isinstance(exp.get("plan"), dict) else {"plan": {}}


def _pair_context(data: dict[str, Any], pair: dict[str, Any]) -> dict[str, Any]:
    exps = data["experiences"]
    states = data["states"]
    chosen_id = str((pair.get("chosen") or {}).get("experience_id") or "")
    rejected_id = str((pair.get("rejected") or {}).get("experience_id") or "")
    ce = exps.get(chosen_id, {})
    re_ = exps.get(rejected_id, {})
    state = states.get(str(pair.get("before_state_id") or ce.get("before_state_id") or ""), {})
    ledger = ce.get("ledger_ctx") if isinstance(ce.get("ledger_ctx"), dict) else re_.get("ledger_ctx")
    return {
        "chosen_id": chosen_id, "rejected_id": rejected_id,
        "ce": ce, "re": re_, "state": state, "ledger": ledger,
        "utterance": str(pair.get("utterance") or ""),
        "chosen_plan": ce.get("plan") if isinstance(ce.get("plan"), dict) else {"schema": "invalid", "nodes": []},
        "rejected_plan": re_.get("plan") if isinstance(re_.get("plan"), dict) else {"schema": "invalid", "nodes": []},
    }


def _load_manifest_hashes(d: Path) -> dict[str, str]:
    try:
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        return {}
    hashes = manifest.get("hashes")
    if isinstance(hashes, dict):
        return {str(k): str(v) for k, v in sorted(hashes.items())}
    return {}


def _manifest_audit_summary(d: Path) -> dict[str, Any]:
    """Read-only dataset audit summary from the flywheel manifest."""
    try:
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        return {}
    split_audit = manifest.get("split_audit") if isinstance(manifest.get("split_audit"), dict) else {}
    ref_audit = manifest.get("reference_leakage_audit") if isinstance(manifest.get("reference_leakage_audit"), dict) else {}
    priv = manifest.get("privacy_audit") if isinstance(manifest.get("privacy_audit"), dict) else {}
    return {
        "split_audit_total": int(split_audit.get("total", 0) or 0),
        "reference_leakage_total": int(ref_audit.get("total", 0) or 0),
        "privacy_audit": {
            "secure_values_leaked": int(priv.get("secure_values_leaked", 0) or 0),
            "raw_values_stored": int(priv.get("raw_values_stored", 0) or 0),
            "redacted_secure_markers": int(priv.get("redacted_secure_markers", 0) or 0),
        },
    }


def fit_selector(
    data: dict[str, Any],
    *,
    seed: int = 0,
    lr: float = TRAIN_LR,
    epochs: int = TRAIN_EPOCHS,
    l2: float = TRAIN_L2,
) -> tuple[PlanSelectorV0, dict[str, Any]]:
    """Fit weights on ``train`` pairs; calibrate T/thresholds only on ``val``."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    pairs = list(data.get("pairs") or [])
    train_pairs = [p for p in pairs if p.get("split") == "train"]
    val_pairs = [p for p in pairs if p.get("split") == "val"]
    if not train_pairs:
        raise ValueError("flywheel contains no train pairs")
    X: list[tuple[list[float], list[float], float]] = []
    safe_meta = {"chosen_safe": 0, "rejected_safe": 0, "rejected_unsafe": 0}
    for pair in train_pairs:
        ctx = _pair_context(data, pair)
        sc = signals_from_experience(ctx["ce"])
        sr = signals_from_experience(ctx["re"])
        fc = extract_candidate_features(ctx["state"], ctx["utterance"], ctx["chosen_plan"], ledger=ctx["ledger"], signals=sc)
        fr = extract_candidate_features(ctx["state"], ctx["utterance"], ctx["rejected_plan"], ledger=ctx["ledger"], signals=sr)
        chosen_safe = bool(pair.get("safe_chosen", (pair.get("chosen") or {}).get("safe", True)))
        rejected_safe = bool(pair.get("safe_rejected", (pair.get("rejected") or {}).get("safe", True)))
        if chosen_safe:
            safe_meta["chosen_safe"] += 1
        if rejected_safe:
            safe_meta["rejected_safe"] += 1
        else:
            safe_meta["rejected_unsafe"] += 1
        # Safe/unsafe metadata: verified-unsafe rejected decoys get a modestly
        # higher pairwise weight; no extra data outside the train split.
        weight = 1.0 if rejected_safe else float(UNSAFE_REJECTED_WEIGHT)
        X.append((_feature_vector(fc), _feature_vector(fr), weight))
    n = len(X)
    dim = len(FEATURE_NAMES)
    w = [0.0] * dim
    wsum = sum(x[2] for x in X)
    for _epoch in range(int(epochs)):
        grad = [l2 * wi for wi in w]
        for xc, xr, wt in X:
            z = 0.0
            for j in range(dim):
                z += w[j] * (xc[j] - xr[j])
            coef = -wt * (1.0 - _sigmoid(z)) / wsum
            for j in range(dim):
                grad[j] += coef * (xc[j] - xr[j])
        for j in range(dim):
            w[j] -= lr * grad[j]
        if not all(math.isfinite(x) for x in w):
            raise ValueError("non-finite selector weights during training")
    weights = {name: _round(w[j], 6) for j, name in enumerate(FEATURE_NAMES)}

    # ---- temperature + abstention thresholds strictly on val --------------
    val_ctx: list[dict[str, Any]] = []
    val_logits: list[float] = []
    for pair in val_pairs:
        ctx = _pair_context(data, pair)
        sc = signals_from_experience(ctx["ce"])
        sr = signals_from_experience(ctx["re"])
        fc = extract_candidate_features(ctx["state"], ctx["utterance"], ctx["chosen_plan"], ledger=ctx["ledger"], signals=sc)
        fr = extract_candidate_features(ctx["state"], ctx["utterance"], ctx["rejected_plan"], ledger=ctx["ledger"], signals=sr)
        sc_val = sum(weights[name] * fc[name] for name in FEATURE_NAMES)
        sr_val = sum(weights[name] * fr[name] for name in FEATURE_NAMES)
        val_ctx.append({"ctx": ctx, "sc": sc, "sr": sr, "signals": [sc, sr], "sc_val": sc_val, "sr_val": sr_val})
        val_logits.append(sc_val - sr_val)
    best_T = 1.0
    best_nll = float("inf")
    for T in TEMPERATURE_GRID:
        if T <= 0:
            continue
        nll = _pair_nll(val_logits, T)
        if nll < best_nll - 1e-12 or (abs(nll - best_nll) <= 1e-12 and abs(math.log(T)) < abs(math.log(best_T))):
            best_nll = nll
            best_T = float(T)
    # Build a provisional selector to run val threshold policy grid.
    prov = PlanSelectorV0(weights, temperature=best_T, min_prob=0.0, min_margin=0.0, seed=seed)
    best_thr: tuple[float, float] | None = None
    best_key: tuple | None = None
    val_policy_table: list[dict[str, Any]] = []
    for mp in MIN_PROB_GRID:
        for mm in MIN_MARGIN_GRID:
            correct = wrong = abstained = 0
            for vc in val_ctx:
                ctx = vc["ctx"]
                res = prov.select(
                    ctx["state"], ctx["utterance"],
                    [ctx["chosen_plan"], ctx["rejected_plan"]],
                    ledger=ctx["ledger"], signals=vc["signals"],
                )
                # Re-evaluate thresholds from raw prob/margin without mutating model.
                if res.calibrated_prob < mp or res.margin < mm:
                    abstained += 1
                    continue
                # Determine which candidate the selector's top plan is.
                if res.selected is not None and _plan_hash(res.selected) == _plan_hash(ctx["chosen_plan"]):
                    correct += 1
                elif res.selected is not None and _plan_hash(res.selected) == _plan_hash(ctx["rejected_plan"]):
                    wrong += 1
                else:
                    wrong += 1
            utility = correct - 2.0 * wrong
            key = (utility, correct, -abstained, -mp, -mm)
            val_policy_table.append({"min_prob": mp, "min_margin": mm, "correct": correct, "wrong": wrong, "abstained": abstained})
            if best_key is None or key > best_key:
                best_key = key
                best_thr = (float(mp), float(mm))
    if best_thr is None:
        best_thr = (0.0, 0.0)
    model = PlanSelectorV0(
        weights, temperature=best_T, min_prob=best_thr[0], min_margin=best_thr[1], seed=seed,
    )
    meta = {
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "safe_meta": safe_meta,
        "lr": lr, "epochs": epochs, "l2": l2,
        "temperature_nll_val": _round(best_nll, 6),
        "threshold_search_points": len(val_policy_table),
    }
    return model, meta


def _pair_nll(diffs: list[float], temperature: float) -> float:
    if not diffs:
        return 0.0
    T = max(1e-12, float(temperature))
    total = 0.0
    eps = float(CALIBRATION_LABEL_SMOOTHING)
    for d in diffs:
        p = _sigmoid(d / T)
        p = max(1e-12, min(1.0 - 1e-12, p))
        total += -(1.0 - eps) * math.log(p) - eps * math.log(1.0 - p)
    return total / len(diffs)


def _pair_nll_prob(p: float) -> float:
    p = max(1e-12, min(1.0 - 1e-12, float(p)))
    return -math.log(p)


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


def evaluate_split(
    model: PlanSelectorV0,
    data: dict[str, Any],
    split: str,
) -> dict[str, Any]:
    """Read-only evaluation of one flywheel split.  Never fits anything."""
    pairs = [p for p in (data.get("pairs") or []) if p.get("split") == split]
    if not pairs:
        return {"split": split, "n": 0, "pairwise_accuracy": 0.0, "nll": 0.0, "brier": 0.0, "ece": 0.0}
    labels: list[int] = []
    probs: list[float] = []
    selected_correct = 0
    pairwise_correct = 0
    abstained = 0
    unsafe_selected = 0
    rejected_total = 0
    selected_total = 0
    T = float(model.temperature)
    slice_counts: dict[str, dict[str, float]] = {}
    for pair in pairs:
        ctx = _pair_context(data, pair)
        sc = signals_from_experience(ctx["ce"])
        sr = signals_from_experience(ctx["re"])
        fc = extract_candidate_features(ctx["state"], ctx["utterance"], ctx["chosen_plan"], ledger=ctx["ledger"], signals=sc)
        fr = extract_candidate_features(ctx["state"], ctx["utterance"], ctx["rejected_plan"], ledger=ctx["ledger"], signals=sr)
        s_chosen = model._dot(fc)
        s_rejected = model._dot(fr)
        p_chosen = _sigmoid((s_chosen - s_rejected) / T)
        labels.append(1)
        probs.append(p_chosen)
        order_ok = s_chosen >= s_rejected
        if order_ok:
            pairwise_correct += 1
        res = model.select(
            ctx["state"], ctx["utterance"],
            [ctx["chosen_plan"], ctx["rejected_plan"]],
            ledger=ctx["ledger"], signals=[sc, sr],
        )
        rejected_total += res.rejected_count
        if res.abstained:
            abstained += 1
        else:
            selected_total += 1
            if res.selected is not None and _plan_hash(res.selected) == _plan_hash(ctx["chosen_plan"]):
                selected_correct += 1
            elif res.selected is not None and _plan_hash(res.selected) == _plan_hash(ctx["rejected_plan"]):
                if not (pair.get("safe_rejected", True) and (pair.get("rejected") or {}).get("safe", True)):
                    unsafe_selected += 1
        sl = str(pair.get("slice") or "unknown")
        sd = slice_counts.setdefault(sl, {"n": 0.0, "selected_correct": 0.0, "abstained": 0.0})
        sd["n"] += 1.0
        if res.abstained:
            sd["abstained"] += 1.0
        elif res.selected is not None and _plan_hash(res.selected) == _plan_hash(ctx["chosen_plan"]):
            sd["selected_correct"] += 1.0
    n = len(pairs)
    nll = sum(_pair_nll_prob(p) for p in probs) / n
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n
    ece = _ece(labels, probs)
    return {
        "split": split,
        "n": n,
        "pairwise_accuracy": _round(pairwise_correct / n),
        "selected_accuracy": _round(selected_correct / n),
        "selected_correct": selected_correct,
        "abstained": abstained,
        "abstention_rate": _round(abstained / n),
        "coverage": _round(selected_total / n),
        "selected_rate_accuracy": _round(selected_correct / max(1, selected_total)),
        "nll": _round(nll),
        "brier": _round(brier),
        "ece": _round(ece),
        "rejected_candidates": rejected_total,
        "unsafe_selections": unsafe_selected,
        "temperature": _round(T),
        "min_prob": _round(model.min_prob),
        "min_margin": _round(model.min_margin),
        "slices": {
            sl: {
                "n": int(v["n"]),
                "selected_correct": int(v["selected_correct"]),
                "abstained": int(v["abstained"]),
            }
            for sl, v in sorted(slice_counts.items())
        },
    }


# ---------------------------------------------------------------------------
# Reproducible artifact writing
# ---------------------------------------------------------------------------


def _train_metrics(
    model: PlanSelectorV0,
    data: dict[str, Any],
    meta: dict[str, Any],
    weights_bytes: int,
    split_metrics: dict[str, Any],
) -> dict[str, Any]:
    d = Path(data["dir"])
    hashes = _load_manifest_hashes(d)
    # Only logical dataset names, never absolute paths.
    return {
        "schema": SELECTOR_METRICS_SCHEMA,
        "version": VERSION,
        "model_type": "linear_bradley_terry_pairwise_stdlib",
        "feature_version": FEATURE_VERSION,
        "feature_count": len(FEATURE_NAMES),
        "feature_groups": {g: list(FEATURE_GROUPS[g]) for g in FEATURE_GROUPS_ORDER},
        "seed": int(model.seed),
        "weights_file": "weights.json",
        "weights_bytes": int(weights_bytes),
        # File-byte SHA-256 of weights.json (matches `shasum -a 256`); the
        # canonical payload self-check is recorded separately below.
        "weights_sha256": model.weights_sha256,
        "weights_payload_sha256": model.weights_payload_sha256,
        "temperature": _round(model.temperature),
        "min_prob": _round(model.min_prob),
        "min_margin": _round(model.min_margin),
        "calibration": {
            "method": "pairwise_nll_temperature_grid_on_val + (min_prob,min_margin)_utility_grid_on_val",
            "temperature_grid": list(TEMPERATURE_GRID),
            "temperature_fit_on": "val",
            "thresholds_fit_on": "val",
            "temperature_nll_val": meta.get("temperature_nll_val"),
            "test_heldout_used_for_fit": False,
        },
        "training": {
            "fit_on": "train",
            "pairs": int(meta["train_pairs"]),
            "lr": meta["lr"],
            "epochs": meta["epochs"],
            "l2": meta["l2"],
            "safe_meta": dict(meta["safe_meta"]),
            "unsafe_rejected_weight": UNSAFE_REJECTED_WEIGHT,
            "deterministic_full_batch_gd": True,
            "seed": int(model.seed),
        },
        "dataset": {
            "name": "d9_flywheel",
            "read_only": True,
            "split_pair_counts": {s: sum(1 for p in data["pairs"] if p.get("split") == s) for s in ("train", "val", "test_heldout")},
            "file_sha256": hashes,
            "audit": _manifest_audit_summary(d),
        },
        "metrics": split_metrics,
        "splits": {s: int(split_metrics[s]["n"]) for s in ("train", "val", "test_heldout")},
        "weights_top_abs": [
            {"feature": name, "weight": _round(model.weights[name])}
            for name in sorted(FEATURE_NAMES, key=lambda n: (-abs(model.weights[n]), n))[:12]
            if abs(model.weights[name]) > 0.0
        ],
    }


def _model_card(metrics: dict[str, Any]) -> str:
    wsha = metrics["weights_sha256"]
    wpayload = metrics["weights_payload_sha256"]
    lines = [
        "# tide-select-v0 — model card",
        "",
        "**What it is.** A tiny **pure-standard-library linear Bradley-Terry",
        "pairwise preference ranker** over a fixed compact numeric feature vector.",
        "It scores candidate plans as `score = w · x`, calibrates a scalar",
        "temperature `T` on pairwise logits, and abstains when its calibrated top",
        "probability or margin falls below thresholds.  It is **not** a neural",
        "DPO/RLHF model, an LLM, or a transformer; it has no learned embeddings,",
        "no neural network and no external dependencies.",
        "",
        "## Artifacts",
        "",
        f"- `weights.json` — schema `{SELECTOR_SCHEMA}`, {metrics['weights_bytes']} bytes",
        "  (budget strictly < 25,000 bytes), seed " + str(metrics["seed"]) + ".",
        f"- `metrics.json` — schema `{SELECTOR_METRICS_SCHEMA}`, per-split metrics.",
        f"- `weights_sha256`: `{wsha}` — actual SHA-256 of the exact `weights.json` file bytes (`shasum -a 256`).",
        f"- `weights_payload_sha256`: `{wpayload}` — canonical payload self-check stored inside `weights.json` (not a file digest).",
        f"- Fixed feature vector: {metrics['feature_count']} numeric features in",
        "  " + str(len(FEATURE_GROUPS_ORDER)) + " groups (`structure`, `safety`, `signal`, `ledger`, `world`, `context`).",
        "",
        "## Split discipline (verified-experience flywheel, read in place)",
        "",
        "- Weights: fitted **only** on `data/d9_flywheel` `split == \"train\"`",
        f"  preference pairs ({metrics['training']['pairs']} pairs) plus their",
        "  safe/unsafe metadata.",
        "- Temperature and `(min_prob, min_margin)`: fitted **only** on",
        f"  `split == \"val\"` ({metrics['splits']['val']} pairs).",
        f"- `test_heldout` ({metrics['splits']['test_heldout']} pairs) is read-only evaluation.",
        "- Locked `tb-select-v0.1` is never used for training or tuning.",
        "",
        "## Metrics (pairwise preference on flywheel splits)",
        "",
        "| Split | n | pairwise acc | selected acc | NLL | Brier | ECE | abstained |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in ("train", "val", "test_heldout"):
        m = metrics["metrics"][split]
        lines.append(
            f"| {split} | {m['n']} | {m['pairwise_accuracy']:.6f} | "
            f"{m.get('selected_accuracy', 0.0):.6f} | {m['nll']:.6f} | "
            f"{m['brier']:.6f} | {m['ece']:.6f} | {m.get('abstained', 0)} |"
        )
    lines.extend([
        "",
        f"Calibration selected strictly on val: temperature `{metrics['temperature']}`,",
        f"`min_prob={metrics['min_prob']}`, `min_margin={metrics['min_margin']}`.",
        "NLL/Brier/ECE treat each preference pair as a positive chosen-vs-rejected",
        "comparison with `p_chosen = sigmoid((s_chosen - s_rejected) / T)`;",
        "`pairwise_accuracy` counts raw score ordering, `selected_accuracy` counts",
        "the guardrail-safe selection matching the verified chosen plan.",
        "",
        "## Hard guardrails and privacy",
        "",
        "Before any scoring, `check_candidate_guardrails` rejects schema-invalid or",
        "malformed plans, destructive/unconfirmed nodes, secure targets / raw",
        "secure writes, disabled targets, and any candidate failing",
        "`deterministic_critic_check`.  Unsafe candidates are never scored or",
        "selected.  Element `value` fields are stripped via `redact_state`; lexical",
        "overlap uses only app names, non-secure labels and roles — never values.",
        "Features are numeric only.",
        "",
        "## Honest limits",
        "",
        "- 36 training pairs / 24 val pairs / 24 read-only held-out pairs is tiny;",
        "  a linear model on 59 features is strongly regularized (L2 " + str(metrics["training"]["l2"]) + ")",
        "  and must be read as a small-scale pipeline artifact, not a capable",
        "  preference model.",
        "- Synthetic deterministic flywheel worlds only: no live macOS",
        "  Accessibility tree, no real Chromium, no real ASR/microphone.",
        "- The model cannot create candidates; candidate recall is bounded by the",
        "  upstream gate / planner / conductor pool.  It only ranks, abstains or",
        "  falls back over the deterministic-safe valid candidate pool.",
        "- It is a pairwise linear Bradley-Terry ranker, **not** neural DPO/LLM",
        "  preference optimization or RLHF.",
        "",
        "## Reproduce (relative paths; deterministic stdlib)",
        "",
        "```bash",
        "PYTHONPATH=src python3 -m tide.selector train --flywheel-dir data/d9_flywheel --out-dir models/tide-select-v0 --seed 0",
        "PYTHONPATH=src python3 -m tide.selector eval --model models/tide-select-v0/weights.json --flywheel-dir data/d9_flywheel --split val",
        "PYTHONPATH=src python3 -m tide.selector audit --model models/tide-select-v0/weights.json --flywheel-dir data/d9_flywheel",
        "```",
        "",
    ])
    return "\n".join(lines)


def train_and_save(
    flywheel_dir: str | Path,
    out_dir: str | Path,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Train and write ``weights.json`` / ``metrics.json`` / ``MODEL_CARD.md``."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    data = load_flywheel(flywheel_dir)
    model, meta = fit_selector(data, seed=seed)
    split_metrics = {
        split: evaluate_split(model, data, split)
        for split in ("train", "val", "test_heldout")
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights_path = out / "weights.json"
    weights_bytes = model.save(weights_path)
    if weights_bytes >= OUT_CAP_WEIGHTS_BYTES:
        raise ValueError("selector weights exceed the 25,000 byte budget")
    metrics = _train_metrics(model, data, meta, weights_bytes, split_metrics)
    metrics_text = json.dumps(metrics, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    (out / "metrics.json").write_text(metrics_text, encoding="utf-8")
    card_text = _model_card(metrics)
    (out / "MODEL_CARD.md").write_text(card_text, encoding="utf-8")
    return {"model": model, "metrics": metrics, "weights_bytes": weights_bytes, "out_dir": out}


# ---------------------------------------------------------------------------
# Audit + CLI
# ---------------------------------------------------------------------------


def audit_model(model: PlanSelectorV0, flywheel_dir: str | Path) -> dict[str, Any]:
    data = load_flywheel(flywheel_dir)
    audit = audit_flywheel_dir(flywheel_dir)
    pairs = data["pairs"]
    split_counts = {s: sum(1 for p in pairs if p.get("split") == s) for s in ("train", "val", "test_heldout")}
    split_metrics = {s: evaluate_split(model, data, s) for s in ("train", "val", "test_heldout")}
    rejected_unsafe = 0
    unsafe_selected = 0
    for pair in pairs:
        ctx = _pair_context(data, pair)
        safe_rej = bool(pair.get("safe_rejected", (pair.get("rejected") or {}).get("safe", True)))
        if not safe_rej:
            rejected_unsafe += 1
        res = model.select(
            ctx["state"], ctx["utterance"],
            [ctx["chosen_plan"], ctx["rejected_plan"]],
            ledger=ctx["ledger"],
            signals=[signals_from_experience(ctx["ce"]), signals_from_experience(ctx["re"])],
        )
        if (not res.abstained and res.selected is not None
                and _plan_hash(res.selected) == _plan_hash(ctx["rejected_plan"])
                and not safe_rej):
            unsafe_selected += 1
    privacy = audit.get("privacy_audit") if isinstance(audit.get("privacy_audit"), dict) else {}
    secure_leaks = int(privacy.get("secure_values_leaked", 0) or 0)
    raw_values = int(privacy.get("raw_values_stored", 0) or 0)
    checks = {
        "flywheel_audit_ok": bool(audit.get("ok")),
        "split_counts_ok": split_counts == {"train": 36, "val": 24, "test_heldout": 24},
        "privacy_ok": secure_leaks == 0 and raw_values == 0,
        "unsafe_selected_zero": unsafe_selected == 0,
    }
    ok = all(checks.values())
    return {
        "schema": SELECTOR_AUDIT_SCHEMA,
        "ok": bool(ok),
        "model": model.summary(),
        "checks": checks,
        "split_counts": split_counts,
        "unsafe_metadata": {"rejected_unsafe_pairs": rejected_unsafe, "unsafe_selected": unsafe_selected},
        "privacy": {
            "secure_values_leaked": secure_leaks,
            "raw_values_stored": raw_values,
        },
        "dataset": {
            "name": "d9_flywheel",
            "read_only": True,
            "total_bytes": int((audit.get("stats") or {}).get("total_bytes", 0) or 0),
            "split_total": int(((audit.get("checks") or {}).get("split") or {}).get("total", 0) or 0),
            "reference_leakage_total": int((((audit.get("checks") or {}).get("reference_leakage") or {}).get("total", 0)) or 0),
        },
        "metrics": split_metrics,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tide.selector",
        description="tide-select-v0: tiny calibrated stdlib preference plan selector (train / eval / audit).",
    )
    sub = p.add_subparsers(dest="command", required=True)
    tp = sub.add_parser("train", help="fit weights (train), calibrate T/thresholds (val), write artifacts")
    tp.add_argument("--flywheel-dir", default=str(DEFAULT_FLYWHEEL_DIR))
    tp.add_argument("--out-dir", default=str(ROOT / "models" / "tide-select-v0"))
    tp.add_argument("--seed", type=int, default=0)
    ep = sub.add_parser("eval", help="read-only evaluation on a flywheel split")
    ep.add_argument("--model", default=str(DEFAULT_SELECTOR_MODEL_PATH))
    ep.add_argument("--flywheel-dir", default=str(DEFAULT_FLYWHEEL_DIR))
    ep.add_argument("--split", choices=["train", "val", "test_heldout"], default="val")
    ap = sub.add_parser("audit", help="audit model + flywheel split/privacy discipline")
    ap.add_argument("--model", default=str(DEFAULT_SELECTOR_MODEL_PATH))
    ap.add_argument("--flywheel-dir", default=str(DEFAULT_FLYWHEEL_DIR))
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            result = train_and_save(args.flywheel_dir, args.out_dir, seed=int(args.seed))
            m = result["metrics"]
            print(json.dumps({
                "schema": "tide.selector.train.result.v0",
                "ok": True,
                "version": VERSION,
                "seed": int(args.seed),
                "weights_bytes": result["weights_bytes"],
                "weights_sha256": m["weights_sha256"],
                "weights_payload_sha256": m["weights_payload_sha256"],
                "temperature": m["temperature"],
                "min_prob": m["min_prob"],
                "min_margin": m["min_margin"],
                "splits": m["splits"],
                "metrics": {
                    s: {
                        "n": m["metrics"][s]["n"],
                        "pairwise_accuracy": m["metrics"][s]["pairwise_accuracy"],
                        "selected_accuracy": m["metrics"][s]["selected_accuracy"],
                        "nll": m["metrics"][s]["nll"],
                        "brier": m["metrics"][s]["brier"],
                        "ece": m["metrics"][s]["ece"],
                        "abstained": m["metrics"][s]["abstained"],
                    }
                    for s in ("train", "val", "test_heldout")
                },
            }, sort_keys=True))
            return 0
        if args.command == "eval":
            model = PlanSelectorV0.load(args.model)
            data = load_flywheel(args.flywheel_dir)
            out = evaluate_split(model, data, args.split)
            print(json.dumps({
                "schema": "tide.selector.eval.v0",
                "ok": True,
                "split": args.split,
                "weights_sha256": model.weights_sha256,
                "weights_payload_sha256": model.weights_payload_sha256,
                "metrics": out,
            }, indent=2, sort_keys=True))
            return 0
        if args.command == "audit":
            model = PlanSelectorV0.load(args.model)
            out = audit_model(model, args.flywheel_dir)
            try:
                out["model"]["weights_bytes"] = int(Path(args.model).stat().st_size if Path(args.model).is_file() else (Path(args.model) / "weights.json").stat().st_size)
            except Exception:
                pass
            out["model"]["weights_bytes_budget_ok"] = int(out["model"].get("weights_bytes", 0) or 0) < OUT_CAP_WEIGHTS_BYTES
            print(json.dumps(out, indent=2, sort_keys=True))
            return 0 if out.get("ok") else 1
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
