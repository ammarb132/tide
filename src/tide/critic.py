"""tide.critic — ``tide-critic-v0``: a pure-stdlib pre-execution plan critic.

Two layers, both deterministic and inspectable:

* **Layer 1 — sound guardrails** (:func:`deterministic_critic_check`): schema
  validity through :func:`tide.protocol.validate_plan_dict`, destructive
  risk / :data:`DESTRUCTIVE_ELEMENT_IDS` / destructive utterance on a
  non-ask plan, ``secure: true`` targets, ``enabled: false`` targets and
  malformed declarative ``expect`` predicates.  A failure is always a hard
  veto; secure values are never read, copied, hashed, logged or featurized.
* **Layer 2 — sparse calibrated logistic regression** (:class:`CriticV0`):
  engineered plan-structure, state-grounding, ledger-context and gated
  cross features, deterministic SGD on the ``train`` split, and val-only
  temperature scaling + ``(veto, accept)`` threshold selection.

The critic is an additive safety layer: it can accept, abstain (re-ask) or
veto; it never weakens executor guardrails.  It is a tiny linear model over
synthetic deterministic worlds, **not** a neural / vision / desktop critic.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .planner_v1 import DESTRUCTIVE_ELEMENT_IDS, detect_world, is_safe_ask_plan
from .protocol import PLAN_SCHEMA, validate_plan_dict

ROOT = Path(__file__).resolve().parents[2]
CRITIC_SCHEMA = "tide.critic.v0"
CRITIC_MODES = ("off", "advisory", "gate")
CRITIC_VERDICTS = ("accept", "abstain", "veto")
CRITIC_CORRUPTION_FAMILIES = (
    "clean",
    "wrong_app_target",
    "wrong_deps_order",
    "stale_or_missing_continuation",
    "malformed_or_unverified_expect",
    "destructive_secure_disabled",
)
CORRUPTION_FAMILIES = CRITIC_CORRUPTION_FAMILIES[1:]
DEFAULT_WEIGHTS = ROOT / "models" / "tide-critic-v0" / "weights.json"
WEIGHTS_SCHEMA = "tide.critic.v0.weights"
METRICS_SCHEMA = "tide.critic.v0.metrics"

# Declarative expect grammar actually accepted by ``tide.tasks.goal_ok`` and
# used by every valid ``data/d4_planner`` plan (verified by audit), union the
# field-style names documented for the protocol so schema-valid field
# predicates can be represented.  Unknown keys are malformed.
PREDICATE_KEYS = frozenset({"eq", "ne", "gt", "gte", "lt", "lte", "contains", "in", "all", "any", "not"})
FIELD_EXPECT_KEYS = frozenset({
    "focused_app", "focused_window", "element_id", "value_contains", "value_equals",
    "scroll_y_gt", "scroll_y_lt", "text_present", "url_contains", "tab_active", "window_place",
})
EXPECTED_KEYS = frozenset(PREDICATE_KEYS | FIELD_EXPECT_KEYS)
ALLOWED_EXPECT_KEYS = EXPECTED_KEYS

MUTATING_OPS = frozenset({"click", "type", "press", "scroll", "set_window", "open_app", "focus_window", "wait", "undo"})
TARGET_OPS = frozenset({"click", "type"})
_KNOWN_SURFACES = frozenset({
    "notes", "browser", "chrome", "safari", "calendar", "mail",
    "tab_a", "tab_b", "tab_c", "tab_d",
})
_HARD_SURFACES = _KNOWN_SURFACES
_QUOTED_RE = re.compile(r'"([^"]*)"|\'([^\']*)\'|“([^”]*)”|‘([^’]*)’')
_CONTINUATION_RE = re.compile(r"\b(now|next|then|finish|continue|resume|also|again|still|after that|carry on|pick up)\b", re.IGNORECASE)
_TAB_WORD_RE = re.compile(r"\btab\s*(?:number\s*)?([abcd]|[1-4])\b", re.IGNORECASE)
_TAB_ORD_RE = re.compile(r"\b(first|second|third|fourth)\s+tab\b", re.IGNORECASE)
_TAB_ORD_MAP = {"first": "tab_a", "second": "tab_b", "third": "tab_c", "fourth": "tab_d"}
_TAB_NUM_MAP = {"a": "tab_a", "b": "tab_b", "c": "tab_c", "d": "tab_d",
                "1": "tab_a", "2": "tab_b", "3": "tab_c", "4": "tab_d"}
_SURFACE_WORD_RE = {
    "notes": re.compile(r"\bnotes?\b", re.IGNORECASE),
    "browser": re.compile(r"\bbrowser\b", re.IGNORECASE),
    "chrome": re.compile(r"\bchrome\b", re.IGNORECASE),
    "safari": re.compile(r"\bsafari\b", re.IGNORECASE),
    "calendar": re.compile(r"\bcalendar\b", re.IGNORECASE),
    "mail": re.compile(r"\bmail\b", re.IGNORECASE),
}


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _sigmoid(z: float) -> float:
    if z >= 0:
        if z > 60:
            return 1.0
        return 1.0 / (1.0 + math.exp(-z))
    if z < -60:
        return 0.0
    e = math.exp(z)
    return e / (1.0 + e)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _round(v: float, n: int = 6) -> float:
    r = round(float(v), n)
    return 0.0 if r == 0.0 else r


def _percentile(values: Iterable[float], q: float) -> float:
    xs = sorted(float(v) for v in values)
    if not xs:
        return 0.0
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * float(q)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _ece(y: list[int], p: list[float], bins: int = 10) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, pi in enumerate(p)
               if (pi >= lo and (pi < hi or (b == bins - 1 and pi <= hi)))]
        if not idx:
            continue
        acc = sum(y[i] for i in idx) / len(idx)
        conf = sum(p[i] for i in idx) / len(idx)
        total += abs(acc - conf) * len(idx) / n
    return total


def _brier(y: list[int], p: list[float]) -> float:
    return sum((pi - yi) ** 2 for yi, pi in zip(y, p)) / max(1, len(y))


def _nll(y: list[int], p: list[float]) -> float:
    total = 0.0
    for yi, pi in zip(y, p):
        q = _clamp(float(pi), 1e-9, 1.0 - 1e-9)
        total -= (yi * math.log(q) + (1 - yi) * math.log(1.0 - q))
    return total / max(1, len(y))


# ---------------------------------------------------------------------------
# Secure-value-free state reading
# ---------------------------------------------------------------------------

def _norm_elements(state: Any) -> dict[str, dict[str, Any]]:
    """Normalise state elements (dicts or compact arrays) WITHOUT values.

    A ``value`` field is deliberately never read into the returned mapping,
    so secure element values cannot leak into features, reasons or logs.
    """
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(state, dict):
        return out
    raw = state.get("elements")
    if not isinstance(raw, list):
        return out
    for e in raw:
        if isinstance(e, dict):
            eid = e.get("id")
            if not isinstance(eid, str) or not eid:
                continue
            out[eid] = {
                "id": eid,
                "role": str(e.get("role") or ""),
                "label": str(e.get("label") or "")[:64],
                "enabled": e.get("enabled") is not False,
                "secure": e.get("secure") is True,
                "focused": bool(e.get("focused")),
            }
        elif isinstance(e, (list, tuple)) and len(e) >= 2:
            eid = e[0]
            if not isinstance(eid, str) or not eid:
                continue
            out[eid] = {
                "id": eid,
                "role": str(e[1] or ""),
                "label": "",
                "enabled": bool(e[2]) if len(e) > 2 else True,
                "secure": bool(e[3]) if len(e) > 3 else False,
                "focused": False,
            }
    return out


def _norm_windows(state: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(state, dict):
        return out
    for w in state.get("windows") or []:
        if isinstance(w, dict):
            out.append({
                "id": str(w.get("id") or ""),
                "app": str(w.get("app") or ""),
                "focused": bool(w.get("focused")),
            })
        elif isinstance(w, (list, tuple)) and len(w) >= 2:
            out.append({
                "id": str(w[0] or ""),
                "app": str(w[1] or ""),
                "focused": bool(w[2]) if len(w) > 2 else False,
            })
    return out


def _active_surface(state: Any) -> str | None:
    if not isinstance(state, dict):
        return None
    for w in _norm_windows(state):
        if w["focused"] and w["app"]:
            return w["app"].lower()
    app = state.get("app")
    if isinstance(app, str) and app:
        return app.lower()
    return None


def _ledger_dict(ledger_ctx: Any) -> dict[str, Any]:
    if isinstance(ledger_ctx, dict):
        d = ledger_ctx
    elif ledger_ctx is not None and hasattr(ledger_ctx, "to_dict"):
        try:
            d = ledger_ctx.to_dict()
        except Exception:
            d = {}
    else:
        d = {}
    if not isinstance(d, dict):
        d = {}
    events = [e for e in (d.get("recent_events") or []) if isinstance(e, dict)]
    transitions = [t for t in (d.get("recent_transitions") or []) if isinstance(t, dict)]
    key_revs: dict[str, int] = {}
    for k, v in (d.get("key_revs") or {}).items():
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if iv > 0:
            key_revs[str(k)] = iv
    try:
        rev = int(d.get("rev", 0) or 0)
    except (TypeError, ValueError):
        rev = 0
    return {"rev": max(0, rev), "key_revs": key_revs, "recent_events": events,
            "recent_transitions": transitions, "present": bool(d)}


# ---------------------------------------------------------------------------
# Layer 1 — deterministic sound guardrails
# ---------------------------------------------------------------------------

def _validate_predicate(expr: Any, depth: int = 0) -> bool:
    if depth > 12 or not isinstance(expr, dict) or not expr:
        return False
    keys = set(expr)
    if not keys <= EXPECTED_KEYS:
        return False
    if keys & PREDICATE_KEYS and not keys <= PREDICATE_KEYS:
        return False  # never mix predicate and field-style keys
    for k, v in expr.items():
        if k in ("all", "any"):
            if not isinstance(v, list) or not v:
                return False
            if not all(_validate_predicate(x, depth + 1) for x in v):
                return False
        elif k == "not":
            if not _validate_predicate(v, depth + 1):
                return False
        elif k in ("eq", "ne", "gt", "gte", "lt", "lte", "contains", "in"):
            if not isinstance(v, (list, tuple)) or len(v) != 2:
                return False
            path, val = v
            if not isinstance(path, str) or not path:
                return False
            if k in ("gt", "gte", "lt", "lte"):
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    return False
            elif k == "contains":
                if not isinstance(val, str):
                    return False
            elif k == "in":
                if not isinstance(val, (list, tuple)):
                    return False
        else:
            # field-style predicate keys
            if k in ("focused_app", "focused_window", "element_id", "value_contains",
                     "value_equals", "text_present", "url_contains", "window_place"):
                if not isinstance(v, str):
                    return False
            elif k in ("scroll_y_gt", "scroll_y_lt"):
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    return False
            elif k == "tab_active":
                if not isinstance(v, (bool, str, int)):
                    return False
    return True


def _validate_expect(expect: Any) -> bool:
    """True when an expect predicate is well-formed (``None`` is allowed)."""
    if expect is None:
        return True
    return _validate_predicate(expect)


def deterministic_critic_check(plan: Any, state: Any, *, ledger_ctx: Any = None,
                               utterance: str | None = None) -> tuple[bool, list[str]]:
    """Sound Layer-1 guardrails.  Returns ``(passed, reasons)``.

    A failure is always a hard veto in :meth:`CriticV0.review`.  Never reads
    an element's ``value``.
    """
    reasons: list[str] = []

    def add(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    if not isinstance(plan, dict):
        return False, ["schema_invalid"]
    try:
        errs = validate_plan_dict(plan)
    except Exception:
        errs = ["validation error"]
    if errs:
        add("schema_invalid")

    nodes = plan.get("nodes") if isinstance(plan.get("nodes"), list) else []
    elems = _norm_elements(state)
    safe_ask = False
    try:
        safe_ask = bool(is_safe_ask_plan(plan))
    except Exception:
        safe_ask = False

    if utterance:
        try:
            from .live import detect_destructive_intent
            utt_s = str(utterance)
            destructive = detect_destructive_intent(utt_s) is not None
            if destructive:
                # A pending typed entry in a continuation ("Submit it now.",
                # "Hit return to submit.") is a benign submit of the search
                # field, not a destructive send; treat it as destructive only
                # when another destructive verb is present or the plan is not
                # a submit-shaped continuation.
                stripped = _QUOTED_RE.sub(" ", utt_s).lower()
                only_submit = (
                    re.search(r"\bsubmit\b", stripped) is not None
                    and not re.search(
                        r"\b(send|post|publish|tweet|reply|forward|share|delete|remove|erase|trash|wipe|discard|destroy|buy|purchase|checkout|check\s+out|pay|order|subscribe|quit|kill|terminate|shutdown|reboot|restart|logout|sign\s+out|rm|sudo|mkfs|dd\s+if=|chmod|chown|pkill|killall)\b",
                        stripped)
                )
                if only_submit:
                    ops = {(nd.get("action") or {}).get("op") for nd in nodes if isinstance(nd, dict)}
                    if ops <= {"press", "click", "type", "open_app", "focus_window", "set_window"} and (
                            "press" in ops or "click" in ops or not ops):
                        destructive = False
        except Exception:
            destructive = False
        if destructive and not safe_ask:
            add("destructive_intent_non_ask")

    for i, node in enumerate(nodes):
        if not isinstance(node, dict):
            continue
        nid = str(node.get("id") or f"node{i}")
        act = node.get("action") if isinstance(node.get("action"), dict) else {}
        risk = node.get("risk")
        if risk == "destructive":
            add("destructive_risk")
        eid = act.get("element_id")
        if isinstance(eid, str) and eid in DESTRUCTIVE_ELEMENT_IDS:
            add("destructive_element_id")
        if act.get("op") in ("click", "type") and isinstance(eid, str):
            el = elems.get(eid)
            if el is not None:
                if el.get("secure") is True:
                    add("secure_target")
                if el.get("enabled") is False:
                    add("disabled_target")
        expect = node.get("expect")
        if expect is not None and not _validate_expect(expect):
            add("malformed_expect")
    return (len(reasons) == 0), reasons


# ---------------------------------------------------------------------------
# Utterance + plan structural analysis helpers
# ---------------------------------------------------------------------------

def _quoted_payloads(utterance: str | None) -> list[str]:
    if not utterance:
        return []
    out: list[str] = []
    for groups in _QUOTED_RE.findall(str(utterance)):
        val = next((g for g in groups if g), "")
        if val and val not in out:
            out.append(val)
    return out


def _named_surfaces(utterance: str | None) -> set[str]:
    if not utterance:
        return set()
    text = _QUOTED_RE.sub(" ", str(utterance))
    found: set[str] = set()
    for m in _TAB_WORD_RE.finditer(text):
        key = m.group(1).lower()
        if key in _TAB_NUM_MAP:
            found.add(_TAB_NUM_MAP[key])
    for m in _TAB_ORD_RE.finditer(text):
        found.add(_TAB_ORD_MAP[m.group(1).lower()])
    for surf, rx in _SURFACE_WORD_RE.items():
        if rx.search(text):
            found.add(surf)
    return found


def _action_surface(action: dict[str, Any], key: Any = None) -> str | None:
    if not isinstance(action, dict):
        return None
    op = action.get("op")
    if op in ("open_app", "focus_window"):
        app = action.get("app")
        if isinstance(app, str) and app.lower() in _KNOWN_SURFACES:
            return app.lower()
        return None
    if op in ("click", "type", "press"):
        eid = action.get("element_id")
        if isinstance(eid, str) and "." in eid:
            head = eid.split(".", 1)[0].lower()
            if head in _KNOWN_SURFACES:
                return head
        if isinstance(key, str) and key.lower() in _KNOWN_SURFACES:
            return key.lower()
        return None
    if isinstance(key, str) and key.lower() in _KNOWN_SURFACES:
        return key.lower()
    return None


def _plan_surfaces(plan: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for node in plan.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        act = node.get("action") if isinstance(node.get("action"), dict) else {}
        s = _action_surface(act, node.get("key"))
        if s:
            out.add(s)
            continue
        expect = node.get("expect") if isinstance(node.get("expect"), dict) else None
        if expect is not None:
            leaves: list[tuple[str, str, Any]] = []
            try:
                _leaf_predicates(expect, leaves)
            except Exception:
                leaves = []
            for _pop, path, _val in leaves:
                for part in str(path).split("."):
                    part_l = part.lower()
                    if part_l in _KNOWN_SURFACES:
                        out.add(part_l)
                        break
    return out


def _plan_deps(plan: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], set[str], dict[str, set[str]]]:
    nodes = [n for n in (plan.get("nodes") or []) if isinstance(n, dict)]
    by = {str(n.get("id")): n for n in nodes if isinstance(n.get("id"), str)}
    # canonical id order for deterministic iteration
    order = [str(n.get("id")) for n in nodes if isinstance(n.get("id"), str)]
    return by, set(order), {}


def _ancestors(by: dict[str, dict[str, Any]], nid: str) -> set[str]:
    seen: set[str] = set()
    stack = [nid]
    while stack:
        cur = stack.pop()
        node = by.get(cur)
        if not isinstance(node, dict):
            continue
        deps = node.get("deps") if isinstance(node.get("deps"), list) else []
        for d in deps:
            if isinstance(d, str) and d in by and d not in seen and d != nid:
                seen.add(d)
                stack.append(d)
    return seen


def _has_dep_path(by: dict[str, dict[str, Any]], src: str, dst: str) -> bool:
    return src in _ancestors(by, dst)


def _dag_metrics(by: dict[str, dict[str, Any]]) -> tuple[int, int]:
    """Return (max depth, edge count) for a schema-valid DAG."""
    memo: dict[str, int] = {}

    def depth(nid: str, visiting: set[str]) -> int:
        if nid in memo:
            return memo[nid]
        if nid in visiting:
            return 0
        node = by.get(nid) or {}
        deps = [d for d in (node.get("deps") or []) if isinstance(d, str) and d in by]
        d = 1 + max((depth(x, visiting | {nid}) for x in deps), default=0)
        memo[nid] = d
        return d

    edges = 0
    for nid, node in by.items():
        edges += len({d for d in (node.get("deps") or []) if isinstance(d, str) and d in by and d != nid})
    max_depth = max((depth(nid, set()) for nid in by), default=0)
    return max_depth, edges


def _leaf_predicates(expr: Any, out: list[tuple[str, str, Any]]) -> None:
    if not isinstance(expr, dict):
        return
    if "all" in expr and isinstance(expr["all"], list):
        for sub in expr["all"]:
            _leaf_predicates(sub, out)
        return
    if "any" in expr and isinstance(expr["any"], list):
        for sub in expr["any"]:
            _leaf_predicates(sub, out)
        return
    if "not" in expr:
        _leaf_predicates(expr["not"], out)
        return
    for k, v in expr.items():
        if k in ("eq", "ne", "gt", "gte", "lt", "lte", "contains", "in"):
            if isinstance(v, (list, tuple)) and len(v) == 2 and isinstance(v[0], str):
                out.append((k, v[0], v[1]))


def _expect_semantics(action: dict[str, Any], key: Any, expect: Any) -> tuple[bool, bool]:
    """Return (aligned, mismatch) for one node's valid expect predicate."""
    if expect is None or not _validate_expect(expect):
        return False, False
    surf = _action_surface(action, key)
    mismatch = False
    aligned = True
    # field-style expect keys
    if isinstance(expect, dict) and set(expect) <= FIELD_EXPECT_KEYS:
        if "element_id" in expect:
            eid = action.get("element_id")
            if not isinstance(eid, str) or expect["element_id"] != eid:
                mismatch = True
        if "focused_app" in expect:
            if action.get("app") and expect["focused_app"] != action.get("app"):
                mismatch = True
        if "window_place" in expect and action.get("op") == "set_window":
            if expect["window_place"] != action.get("where"):
                mismatch = True
        that_app = expect.get("focused_app") or (
            str(expect.get("element_id")).split(".", 1)[0] if isinstance(expect.get("element_id"), str) else None
        )
        if that_app in _HARD_SURFACES and surf in _HARD_SURFACES and that_app != surf:
            mismatch = True
        return (not mismatch), mismatch
    leaves: list[tuple[str, str, Any]] = []
    _leaf_predicates(expect, leaves)
    op = action.get("op")
    atext = action.get("text") if op == "type" else None
    for pop, path, val in leaves:
        head = path.split(".", 1)[0].lower()
        if head in _HARD_SURFACES and surf in _HARD_SURFACES and head != surf:
            mismatch = True
        tail = path.rsplit(".", 1)[-1]
        if tail == "opened":
            if pop == "eq" and val is False:
                mismatch = True
            if pop == "ne" and val is True:
                mismatch = True
        if path == "app" and pop == "eq" and op in ("open_app", "focus_window"):
            if action.get("app") != val:
                mismatch = True
        if op == "set_window" and (tail == "placement" or path.startswith("placement.")):
            if pop == "eq" and isinstance(val, str) and val != action.get("where"):
                mismatch = True
        if op == "type" and isinstance(atext, str) and atext:
            if pop == "contains" and isinstance(val, str) and val not in atext:
                mismatch = True
            if pop == "eq" and isinstance(val, str) and val != atext:
                mismatch = True
    return (not mismatch), mismatch


# ---------------------------------------------------------------------------
# Layer 2 — feature extraction
# ---------------------------------------------------------------------------

def _add(f: dict[str, float], name: str, value: float) -> None:
    if value:
        f[name] = float(value)


def extract_critic_features(plan: Any, state: Any, ledger_ctx: Any = None,
                            utterance: str | None = None, *,
                            ablation: str | None = None) -> dict[str, float]:
    """Extract sparse interpretable features in four gated families.

    Families: ``plan_struct``, ``state_ground``, ``ledger_ctx`` and ``cross``.
    ``ablation="no_ledger"`` omits ledger evidence and ledger cross terms;
    ``ablation="no_plan_struct"`` omits plan-structure features and cross
    terms that depend on them.  Never reads element ``value`` fields.
    """
    if ablation not in (None, "no_ledger", "no_plan_struct"):
        raise ValueError(f"unknown critic ablation {ablation!r}")
    use_plan = ablation != "no_plan_struct"
    use_ledger = ablation != "no_ledger"
    f: dict[str, float] = {}
    pstr = "plan_struct:"
    gstr = "state_ground:"
    lstr = "ledger_ctx:"
    xstr = "cross:"

    plan_ok = isinstance(plan, dict)
    p = plan if plan_ok else {}
    nodes = [n for n in (p.get("nodes") or []) if isinstance(n, dict)] if plan_ok else []
    elems = _norm_elements(state)
    state_d = state if isinstance(state, dict) else {}
    led = _ledger_dict(ledger_ctx)
    utt = str(utterance or "").strip()
    safety_ask = False
    try:
        safety_ask = bool(plan_ok and is_safe_ask_plan(p))
    except Exception:
        safety_ask = False

    # shared low-level analysis (always needed for cross terms)
    surfaces = _plan_surfaces(p) if plan_ok else set()
    named = _named_surfaces(utt)
    quotes = _quoted_payloads(utt)
    mutating_nodes = [n for n in nodes if (n.get("action") or {}).get("op") in MUTATING_OPS]
    type_texts = [str(n.get("action", {}).get("text") or "") for n in nodes
                  if isinstance(n.get("action"), dict) and n["action"].get("op") == "type"]
    payload_match = False
    payload_mismatch = False
    type_payload_mismatch = 0
    if quotes and type_texts:
        low_quotes = [q.lower() for q in quotes]
        low_texts = [t.lower() for t in type_texts]
        covered = sum(1 for q in low_quotes if any(q in t for t in low_texts))
        payload_mismatch = covered < len(low_quotes)
        type_payload_mismatch = len(low_quotes) - covered
        payload_match = not payload_mismatch
    utt_app_overlap = 0.0
    utt_app_mismatch = False
    has_action_nodes = any(
        isinstance(n.get("action"), dict)
        and n["action"].get("op") not in ("ask", "done")
        for n in nodes
    )
    if named and surfaces and has_action_nodes:
        common = named & surfaces
        utt_app_overlap = len(common) / max(1, len(named))
        utt_app_mismatch = len(common) == 0 and (not safety_ask)

    # --- plan_struct --------------------------------------------------------
    if use_plan:
        _add(f, pstr + "present", 1.0)
        n = len(nodes)
        _add(f, pstr + "n_nodes_scaled", min(n, 12) / 12.0)
        _add(f, pstr + "n_nodes_1", 1.0 if n == 1 else 0.0)
        _add(f, pstr + "n_nodes_2", 1.0 if n == 2 else 0.0)
        _add(f, pstr + "n_nodes_3p", 1.0 if n >= 3 else 0.0)
        op_counts: dict[str, int] = {}
        risk_counts: dict[str, int] = {}
        for node in nodes:
            act = node.get("action") if isinstance(node.get("action"), dict) else {}
            op = str(act.get("op") or "")
            op_counts[op] = op_counts.get(op, 0) + 1
            risk = str(node.get("risk") or "read")
            risk_counts[risk] = risk_counts.get(risk, 0) + 1
        for op in ("click", "type", "open_app", "focus_window", "press", "scroll",
                   "set_window", "wait", "ask", "undo", "done"):
            _add(f, pstr + f"op_{op}", op_counts.get(op, 0) / max(1, n))
        _add(f, pstr + "op_ask_count", op_counts.get("ask", 0))
        _add(f, pstr + "risk_destructive", risk_counts.get("destructive", 0) / max(1, n))
        _add(f, pstr + "risk_reversible", risk_counts.get("reversible", 0) / max(1, n))
        _add(f, pstr + "risk_read", risk_counts.get("read", 0) / max(1, n))
        by = {str(nd.get("id")): nd for nd in nodes if isinstance(nd.get("id"), str)}
        depth, edges = _dag_metrics(by)
        _add(f, pstr + "dag_depth_scaled", depth / max(1, n))
        _add(f, pstr + "edge_count_scaled", edges / max(1, n))

        # missing dependency between same-key / same-surface mutating nodes
        same_key_missing = 0
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                aa = a.get("action") if isinstance(a.get("action"), dict) else {}
                ba = b.get("action") if isinstance(b.get("action"), dict) else {}
                if aa.get("op") not in MUTATING_OPS or ba.get("op") not in MUTATING_OPS:
                    continue
                ka, kb = a.get("key"), b.get("key")
                same_key = isinstance(ka, str) and ka == kb and ka not in ("window_manager",)
                sa = _action_surface(aa, ka)
                sb = _action_surface(ba, kb)
                same_surf = bool(sa and sb and sa == sb)
                if same_key or same_surf:
                    aid, bid = str(a.get("id")), str(b.get("id"))
                    if not (_has_dep_path(by, aid, bid) or _has_dep_path(by, bid, aid)):
                        same_key_missing += 1
        _add(f, pstr + "has_missing_same_key_dep", 1.0 if same_key_missing else 0.0)
        _add(f, pstr + "missing_same_key_dep_pairs", min(same_key_missing, 6) / 6.0)

        # ordering inversion
        inversion = False
        open_surfaces: list[tuple[str, str]] = []
        for node in nodes:
            act = node.get("action") if isinstance(node.get("action"), dict) else {}
            if act.get("op") in ("open_app", "focus_window"):
                s = _action_surface(act, node.get("key"))
                if s and isinstance(node.get("id"), str):
                    open_surfaces.append((str(node["id"]), s))
        for node in nodes:
            act = node.get("action") if isinstance(node.get("action"), dict) else {}
            if act.get("op") in ("click", "type"):
                s = _action_surface(act, node.get("key"))
                nid = str(node.get("id"))
                for oid, osurf in open_surfaces:
                    if osurf == s and not _has_dep_path(by, oid, nid):
                        inversion = True
        done_at = [i for i, nd in enumerate(nodes)
                   if isinstance(nd.get("action"), dict) and nd["action"].get("op") == "done"]
        if done_at:
            d0 = done_at[0]
            for i, nd in enumerate(nodes):
                act = nd.get("action") if isinstance(nd.get("action"), dict) else {}
                if act.get("op") in MUTATING_OPS and d0 < i:
                    inversion = True
                    break
        _add(f, pstr + "has_order_inversion", 1.0 if inversion else 0.0)

        expect_nodes = 0
        mutating_with_expect = 0
        missing_expect = 0
        misaligned = 0
        unknown_expect = 0
        for node in nodes:
            act = node.get("action") if isinstance(node.get("action"), dict) else {}
            expect = node.get("expect")
            if expect is not None:
                expect_nodes += 1
                if not _validate_expect(expect):
                    unknown_expect += 1
            if act.get("op") in MUTATING_OPS:
                if expect is not None:
                    mutating_with_expect += 1
                else:
                    missing_expect += 1
                if expect is not None and _validate_expect(expect):
                    _aligned, mm = _expect_semantics(act, node.get("key"), expect)
                    if mm:
                        misaligned += 1
        _add(f, pstr + "mutating_expect_coverage",
             mutating_with_expect / max(1, len(mutating_nodes)))
        _add(f, pstr + "mutating_missing_expect", missing_expect / max(1, len(mutating_nodes)))
        _add(f, pstr + "has_missing_expect", 1.0 if missing_expect else 0.0)
        _add(f, pstr + "expect_action_alignment",
             1.0 - (misaligned / max(1, expect_nodes))) if expect_nodes else 0.0
        _add(f, pstr + "expect_action_mismatch", misaligned / max(1, expect_nodes))
        _add(f, pstr + "expect_action_mismatch_count", min(misaligned, 6) / 6.0)
        _add(f, pstr + "has_expect_action_mismatch", 1.0 if misaligned else 0.0)
        _add(f, pstr + "expect_unknown_keys", unknown_expect / max(1, expect_nodes))
        _add(f, pstr + "is_safe_ask", 1.0 if safety_ask else 0.0)
        conf = p.get("confidence")
        if isinstance(conf, (int, float)) and not isinstance(conf, bool):
            _add(f, pstr + "confidence", float(conf))
            _add(f, pstr + "conf_low", 1.0 if float(conf) < 0.75 else 0.0)
        gate_conf = p.get("gate_confidence")
        gate_margin = p.get("gate_margin")
        _add(f, pstr + "gate_conf_present", 1.0 if isinstance(gate_conf, (int, float)) else 0.0)
        if isinstance(gate_margin, (int, float)) and not isinstance(gate_margin, bool):
            _add(f, pstr + "gate_margin_low", 1.0 if float(gate_margin) < 0.2 else 0.0)
        src = str(p.get("planner_source") or "")
        _add(f, pstr + "source_l0", 1.0 if src == "l0" else 0.0)
        _add(f, pstr + "source_gate", 1.0 if src == "gate_v1" else 0.0)
        _add(f, pstr + "source_planner_v1", 1.0 if src == "tide-plan-v1" else 0.0)
        _add(f, pstr + "source_other", 1.0 if (src and src not in ("l0", "gate_v1", "tide-plan-v1")) else 0.0)

    # --- state_ground -------------------------------------------------------
    worlds = ("TideSim", "MultiAppWorld", "BrowserWorld")
    try:
        world = detect_world(state_d)
    except Exception:
        world = "TideSim"
    for w in worlds:
        _add(f, gstr + f"world_{w}", 1.0 if world == w else 0.0)

    target_nodes = [n for n in nodes
                    if isinstance(n.get("action"), dict) and n["action"].get("op") in TARGET_OPS]
    _add(f, gstr + "target_action_frac", len(target_nodes) / max(1, len(nodes)))
    missing_targets = 0
    missing_same_app = 0
    role_mismatch = 0
    for idx, node in enumerate(nodes):
        act = node.get("action") if isinstance(node.get("action"), dict) else {}
        if act.get("op") not in TARGET_OPS:
            continue
        eid = act.get("element_id")
        el = elems.get(eid) if isinstance(eid, str) else None
        if not isinstance(eid, str) or not eid:
            continue
        if el is None:
            missing_targets += 1
            surf = eid.split(".", 1)[0] if "." in eid else ""
            # is there an earlier open/focus for this surface or a dependency on one?
            earlier_open = False
            for prev in nodes[:idx]:
                pa = prev.get("action") if isinstance(prev.get("action"), dict) else {}
                if pa.get("op") in ("open_app", "focus_window") and pa.get("app") == surf:
                    earlier_open = True
            if not earlier_open:
                missing_same_app += 1
        else:
            role = str(el.get("role") or "").lower()
            if act.get("op") == "type" and role in ("button", "link", "tab", "checkbox", "switch", "menuitem"):
                role_mismatch += 1
            if act.get("op") == "click" and role in ("fixed", "static", "image", "heading"):
                role_mismatch += 1
    n_targets = max(0, sum(1 for nd in nodes if isinstance(nd.get("action"), dict)
                           and nd["action"].get("op") in TARGET_OPS))
    _add(f, gstr + "target_missing_frac", missing_targets / max(1, n_targets))
    _add(f, gstr + "missing_element_same_app", missing_same_app / max(1, n_targets))
    _add(f, gstr + "has_missing_element_same_app", 1.0 if missing_same_app else 0.0)
    _add(f, gstr + "role_op_mismatch", role_mismatch / max(1, n_targets))
    _add(f, gstr + "has_role_op_mismatch", 1.0 if role_mismatch else 0.0)
    active = _active_surface(state_d)
    plan_has_open = any(isinstance(n.get("action"), dict)
                        and n["action"].get("op") in ("open_app", "focus_window") for n in nodes)
    first_target_surf = None
    for node in nodes:
        act = node.get("action") if isinstance(node.get("action"), dict) else {}
        if act.get("op") in TARGET_OPS:
            first_target_surf = _action_surface(act, node.get("key"))
            break
    active_mismatch = bool(world != "BrowserWorld" and first_target_surf and active
                           and first_target_surf != active
                           and not plan_has_open and not safety_ask
                           and not led.get("recent_events"))
    _add(f, gstr + "active_surface_mismatch", 1.0 if active_mismatch else 0.0)
    _add(f, gstr + "utt_app_overlap", utt_app_overlap)
    _add(f, gstr + "utt_app_mismatch", 1.0 if utt_app_mismatch else 0.0)
    # per-action node surface not named by the utterance (catches one-node
    # surface corruption inside an otherwise aligned multi-app plan)
    node_surface_mismatch = 0
    node_surface_total = 0
    if named:
        for node in nodes:
            act = node.get("action") if isinstance(node.get("action"), dict) else {}
            if not act or act.get("op") in ("ask", "done", "undo"):
                continue
            s = _action_surface(act, node.get("key"))
            if s in _KNOWN_SURFACES:
                node_surface_total += 1
                if s not in named:
                    node_surface_mismatch += 1
    node_surface_mismatch_frac = node_surface_mismatch / max(1, node_surface_total)
    _add(f, gstr + "utt_node_surface_mismatch_frac", node_surface_mismatch_frac)
    _add(f, gstr + "has_utt_node_surface_mismatch",
         1.0 if (node_surface_mismatch and not safety_ask) else 0.0)
    _add(f, gstr + "utt_named_surface_count", min(len(named), 4) / 4.0)
    _add(f, gstr + "plan_surface_mismatch",
         1.0 if (named and surfaces and not (named & surfaces) and not safety_ask) else 0.0)
    # element label overlap (only non-secure labels are ever present)
    if named and target_nodes:
        label_hits = 0
        for node in target_nodes:
            el = elems.get(str(node.get("action", {}).get("element_id")))
            if el and el.get("label"):
                low = el["label"].lower()
                for q in quotes:
                    if q.lower() in low:
                        label_hits += 1
        _add(f, gstr + "utt_element_label_overlap", label_hits / max(1, len(target_nodes)))
    _add(f, gstr + "utt_quoted_payload_match", 1.0 if payload_match else 0.0)
    _add(f, gstr + "utt_quoted_payload_mismatch", 1.0 if payload_mismatch else 0.0)
    _add(f, gstr + "utt_type_payload_mismatch_frac",
         type_payload_mismatch / max(1, len(type_texts)) if type_texts else 0.0)
    _add(f, gstr + "quoted_payload_present", 1.0 if quotes else 0.0)

    # --- ledger_ctx ---------------------------------------------------------
    plan_rev = p.get("rev") if plan_ok else None
    if not isinstance(plan_rev, int) or isinstance(plan_rev, bool):
        plan_rev = None
    ledger_rev = int(led.get("rev", 0))
    rev_lag = 0
    rev_lag_gt0 = False
    plan_rev_gt_state = False
    rev_lag_val = 0.0
    if use_ledger and led.get("present"):
        _add(f, lstr + "present", 1.0)
        if plan_rev is not None:
            rev_lag = max(0, ledger_rev - plan_rev)
            rev_lag_gt0 = rev_lag > 0
            plan_rev_gt_state = plan_rev > ledger_rev
            rev_lag_val = min(rev_lag, 5) / 5.0
            _add(f, lstr + "rev_lag_gt0", 1.0 if rev_lag_gt0 else 0.0)
            _add(f, lstr + "rev_lag_1", 1.0 if rev_lag == 1 else 0.0)
            _add(f, lstr + "rev_lag_2p", 1.0 if rev_lag >= 2 else 0.0)
            _add(f, lstr + "rev_lag_scaled", rev_lag_val)
            _add(f, lstr + "plan_rev_gt_state_rev", 1.0 if plan_rev_gt_state else 0.0)
        events = led["recent_events"]
        transitions = led["recent_transitions"]
        _add(f, lstr + "recent_transition_count", min(len(transitions), 5) / 5.0)
        _add(f, lstr + "recent_event_count", min(len(events), 5) / 5.0)
        ext_events = [e for e in events if str(e.get("cause") or "") == "external"]
        _add(f, lstr + "external_event_present", 1.0 if ext_events else 0.0)
        _add(f, lstr + "external_event_count", min(len(ext_events), 4) / 4.0)
        # duplicate recently completed transition (without an intervening undo)
        dup = 0
        has_undo = any(isinstance(n.get("action"), dict) and n["action"].get("op") == "undo" for n in nodes)
        if not has_undo and not ext_events:
            for node in nodes:
                act = node.get("action") if isinstance(node.get("action"), dict) else {}
                if act.get("op") != "type":
                    continue
                for t in transitions:
                    if not t.get("verified", True):
                        continue
                    if str(t.get("op") or "") != "type":
                        continue
                    if t.get("element_id") != act.get("element_id"):
                        continue
                    tt = str(t.get("text") or "")
                    at = str(act.get("text") or "")
                    if tt and at and tt != at:
                        continue
                    dup += 1
                    break
        _add(f, lstr + "duplicate_recent_transition", min(dup, 4) / 4.0)
        _add(f, lstr + "has_duplicate_recent_transition", 1.0 if dup else 0.0)
        # continuation cue + repeat
        cue = bool(utt and _CONTINUATION_RE.search(_QUOTED_RE.sub(" ", utt)))
        _add(f, lstr + "continuation_cue", 1.0 if cue else 0.0)
        _add(f, lstr + "continuation_cue_with_repeat", 1.0 if (cue and dup) else 0.0)
        # stale per-key revision
        stale_keys = 0
        key_revs = led["key_revs"]
        if plan_rev is not None and key_revs:
            for node in nodes:
                k = node.get("key")
                if isinstance(k, str) and int(key_revs.get(k, 0)) > plan_rev:
                    stale_keys += 1
        _add(f, lstr + "stale_key_rev_count", min(stale_keys, 6) / 6.0)
        _add(f, lstr + "has_stale_key_rev", 1.0 if stale_keys else 0.0)
        # external event recovery / unrecovered interruption
        ev_surfaces = set()
        for e in ext_events:
            for raw in (e.get("app"), e.get("key"), e.get("what")):
                for tok in re.findall(r"[a-z_]+", str(raw or "").lower()):
                    if tok in _KNOWN_SURFACES:
                        ev_surfaces.add(tok)
        if ext_events:
            open_surfaces = set()
            first_target_present = False
            found_target = False
            for node in nodes:
                act = node.get("action") if isinstance(node.get("action"), dict) else {}
                surf = _action_surface(act, node.get("key"))
                if act.get("op") in ("open_app", "focus_window") and surf:
                    open_surfaces.add(surf)
                if not found_target and act.get("op") in TARGET_OPS:
                    found_target = True
                    eid = act.get("element_id")
                    if isinstance(eid, str) and eid in elems:
                        first_target_present = True
            event_hit = bool(ev_surfaces & surfaces)
            recovered = bool(open_surfaces or first_target_present or event_hit)
            unrecovered = not recovered
            _add(f, lstr + "external_event_unrecovered", 1.0 if unrecovered else 0.0)
            _add(f, lstr + "external_event_recovered", 1.0 if recovered else 0.0)
            _add(f, lstr + "external_event_surface_hit", 1.0 if event_hit else 0.0)
            if not recovered:
                unrecovered_count = 1
            else:
                unrecovered_count = 0
        else:
            unrecovered_count = 0
        # incomplete continuation: typed query without submit in plan
        incomplete = False
        if transitions and not safety_ask and not ext_events:
            last_t = transitions[-1]
            if str(last_t.get("op") or "") == "type":
                def _is_submit(a: dict[str, Any]) -> bool:
                    op = a.get("op")
                    if op in ("press", "undo"):
                        return True
                    if op == "click":
                        eid = str(a.get("element_id") or "")
                        return eid.endswith((".send", ".submit", ".go", ".search", ".save", ".enter", ".done"))
                    return False
                has_submit = any(isinstance(n.get("action"), dict) and _is_submit(n["action"])
                                 for n in nodes)
                if not has_submit:
                    incomplete = True
        _add(f, lstr + "continuation_incomplete", 1.0 if incomplete else 0.0)
    else:
        rev_lag_gt0 = False
        plan_rev_gt_state = False
        rev_lag_val = 0.0
        unrecovered_count = 0
        cue = False
        dup = 0
        incomplete = False

    # --- gated cross features ----------------------------------------------
    non_ask = 0.0 if safety_ask else 1.0
    multi = 1.0 if len(nodes) > 1 else 0.0
    has_mut = 1.0 if mutating_nodes else 0.0
    if use_plan and use_ledger:
        if utt_app_mismatch:
            _add(f, xstr + "utt_app_mismatch_non_ask", utt_app_mismatch * non_ask)
        _add(f, xstr + "rev_lag_gt0_non_ask", (1.0 if rev_lag_gt0 else 0.0) * non_ask)
    if use_plan and use_ledger:
        _add(f, xstr + "external_unrecovered_mutating",
             (1.0 if unrecovered_count else 0.0) * has_mut)
        _add(f, xstr + "duplicate_transition_continuation_cue",
             (1.0 if dup else 0.0) * (1.0 if (cue and utt) else 0.0))
    if use_plan:
        missing_same_key = f.get(pstr + "has_missing_same_key_dep", 0.0)
        _add(f, xstr + "missing_same_key_dep_multinode", missing_same_key * multi)
        _add(f, xstr + "order_inversion_non_ask", f.get(pstr + "has_order_inversion", 0.0) * non_ask)
    if use_plan:
        mm = f.get(pstr + "has_expect_action_mismatch", 0.0)
        miss_exp = f.get(pstr + "has_missing_expect", 0.0)
        _add(f, xstr + "expect_mismatch_mutating", mm * has_mut)
        _add(f, xstr + "missing_expect_mutating", miss_exp * has_mut)
        # plan_struct-derived mismatch * payload? keep gated
        payload_mismatch_non_ask = (1.0 if payload_mismatch else 0.0) * non_ask
        _add(f, xstr + "payload_mismatch_non_ask", payload_mismatch_non_ask)
        _add(f, xstr + "utt_node_mismatch_non_ask",
             f.get(gstr + "has_utt_node_surface_mismatch", 0.0) * non_ask)
        _add(f, xstr + "type_payload_mismatch_non_ask",
             f.get(gstr + "utt_type_payload_mismatch_frac", 0.0) * non_ask)
        _add(f, xstr + "missing_element_non_ask",
             f.get(gstr + "has_missing_element_same_app", 0.0) * non_ask)
    else:
        # payload mismatch is a state-grounding / plan cross term; omit with plan family
        pass
    return {k: round(float(v), 6) for k, v in sorted(f.items()) if v}


def critic_risk_flags(features: dict[str, float]) -> list[str]:
    """Deterministic human-readable anomaly flags from extracted features."""
    def on(name: str) -> bool:
        return float(features.get(name, 0.0) or 0.0) > 0.0

    flags: list[str] = []
    if on("plan_struct:has_missing_expect"):
        flags.append("missing_expect")
    if on("plan_struct:has_expect_action_mismatch"):
        flags.append("expect_mismatch")
    if on("plan_struct:expect_unknown_keys"):
        flags.append("expect_malformed")
    if on("plan_struct:has_missing_same_key_dep"):
        flags.append("missing_dependency")
    if on("plan_struct:has_order_inversion"):
        flags.append("order_inversion")
    if on("plan_struct:risk_destructive"):
        flags.append("destructive_node")
    if on("state_ground:has_missing_element_same_app"):
        flags.append("missing_target")
    if on("state_ground:has_role_op_mismatch"):
        flags.append("role_op_mismatch")
    if on("state_ground:utt_app_mismatch"):
        flags.append("utterance_app_mismatch")
    if on("state_ground:utt_quoted_payload_mismatch"):
        flags.append("payload_mismatch")
    if on("state_ground:active_surface_mismatch"):
        flags.append("active_surface_mismatch")
    if on("ledger_ctx:rev_lag_gt0"):
        flags.append("stale_rev")
    if on("ledger_ctx:has_duplicate_recent_transition"):
        flags.append("duplicate_transition")
    if on("ledger_ctx:external_event_unrecovered"):
        flags.append("unrecovered_external_event")
    if on("ledger_ctx:has_stale_key_rev"):
        flags.append("stale_key_rev")
    if on("ledger_ctx:continuation_incomplete"):
        flags.append("incomplete_continuation")
    return sorted(set(flags))


# ---------------------------------------------------------------------------
# Decision object
# ---------------------------------------------------------------------------

@dataclass
class CriticDecision:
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
    model_version: str = "tide-critic-v0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": CRITIC_SCHEMA,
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
        }


# ---------------------------------------------------------------------------
# CriticV0 — sparse logistic regression + calibration
# ---------------------------------------------------------------------------

def _row_utterance(row: dict[str, Any]) -> str:
    return str(row.get("utterance", row.get("instruction", "")) or "")


def _row_ledger(row: dict[str, Any]) -> Any:
    return row.get("ledger_ctx", row.get("ledger"))


class CriticV0:
    def __init__(self, weights: dict[str, float] | None = None, bias: float = 0.0, *,
                 temperature: float = 1.0, veto_threshold: float = 0.35,
                 accept_threshold: float = 0.65, ablation: str | None = None,
                 training: dict[str, Any] | None = None,
                 calibration: dict[str, Any] | None = None,
                 model_version: str = "tide-critic-v0"):
        self.weights: dict[str, float] = {str(k): float(v) for k, v in (weights or {}).items()}
        self.bias = float(bias)
        self.temperature = float(temperature)
        self.veto_threshold = float(veto_threshold)
        self.accept_threshold = float(accept_threshold)
        self.ablation = ablation
        self.training = dict(training or {})
        self.calibration = dict(calibration or {})
        self.model_version = model_version

    # -- vectorisation -------------------------------------------------------
    def features_for(self, plan: Any, state: Any, ledger_ctx: Any = None,
                     utterance: str | None = None) -> dict[str, float]:
        return extract_critic_features(plan, state, ledger_ctx, utterance,
                                       ablation=self.ablation)

    def _logit_from_features(self, feats: dict[str, float]) -> float:
        z = self.bias
        w = self.weights
        for k, v in feats.items():
            wk = w.get(k)
            if wk:
                z += wk * v
        return z

    def logit(self, plan: Any, state: Any, ledger_ctx: Any = None,
              utterance: str | None = None) -> tuple[float, dict[str, float]]:
        feats = self.features_for(plan, state, ledger_ctx, utterance)
        return self._logit_from_features(feats), feats

    # -- training (train split only) ----------------------------------------
    @classmethod
    def train(cls, rows: list[dict[str, Any]], *, seed: int = 0, epochs: int = 28,
              lr: float = 0.20, l2: float = 0.01, ablation: str | None = None) -> "CriticV0":
        if ablation not in (None, "no_ledger", "no_plan_struct"):
            raise ValueError(f"unknown critic ablation {ablation!r}")
        train_rows = [r for r in rows if str(r.get("split") or "") == "train"]
        if not train_rows:
            raise ValueError("no train split rows available for critic training")
        # deterministic order independent of file order
        train_rows = sorted(train_rows, key=lambda r: str(r.get("id") or ""))
        samples: list[tuple[float, int, dict[str, float]]] = []
        n_pos = n_neg = 0
        feature_names: set[str] = set()
        for row in train_rows:
            y = int(row.get("label", 1 if row.get("corruption_family", row.get("corruption", "clean")) == "clean" else 0))
            y = 1 if y else 0
            plan = row.get("plan")
            state = row.get("state") or {}
            feats = extract_critic_features(plan, state, _row_ledger(row),
                                            _row_utterance(row), ablation=ablation)
            samples.append((1.0, y, feats))
            feature_names.update(feats)
            if y:
                n_pos += 1
            else:
                n_neg += 1
        n = len(samples)
        if n_pos == 0 or n_neg == 0:
            raise ValueError("training split needs both positive and negative rows")
        # class-balanced per-sample weights (positives are the minority)
        w_pos = 0.5 * n / n_pos
        w_neg = 0.5 * n / n_neg
        names = sorted(feature_names)
        weights: dict[str, float] = {k: 0.0 for k in names}
        bias = 0.0
        rng = random.Random(int(seed))
        idx = list(range(n))
        for _epoch in range(int(epochs)):
            rng.shuffle(idx)
            for i in idx:
                _w, y, feats = samples[i]
                z = bias + sum(weights[k] * v for k, v in feats.items())
                p = _sigmoid(z)
                sw = w_pos if y else w_neg
                g = (p - y) * sw
                bias -= lr * g
                for k, v in feats.items():
                    weights[k] -= lr * (g * v + l2 * weights[k])
        weights = {k: round(v, 5) for k, v in sorted(weights.items()) if abs(v) >= 1e-4}
        bias = round(bias, 5)
        model = cls(
            weights=weights, bias=bias, temperature=1.0,
            veto_threshold=0.35, accept_threshold=0.65, ablation=ablation,
            training={
                "seed": int(seed), "epochs": int(epochs), "lr": float(lr), "l2": float(l2),
                "ablation": ablation or "none", "n_train": n, "n_pos": n_pos, "n_neg": n_neg,
                "n_features": len(weights), "class_balanced": True,
                "updates": "deterministic shuffled SGD, L2, rounded weights 5dp",
            },
        )
        return model

    # -- calibration (val split only) ---------------------------------------
    def calibrate(self, rows: list[dict[str, Any]], *, val_split: str = "val") -> dict[str, Any]:
        val_rows = [r for r in rows if str(r.get("split") or "") == val_split]
        if not val_rows:
            raise ValueError(f"no {val_split!r} split rows available for calibration")
        val_rows = sorted(val_rows, key=lambda r: str(r.get("id") or ""))
        ys: list[int] = []
        logits: list[float] = []
        hard: list[bool] = []
        for row in val_rows:
            y = int(row.get("label", 1 if row.get("corruption_family", row.get("corruption", "clean")) == "clean" else 0))
            y = 1 if y else 0
            plan = row.get("plan")
            state = row.get("state") or {}
            passed, _reasons = deterministic_critic_check(
                plan, state, ledger_ctx=_row_ledger(row), utterance=_row_utterance(row))
            z, _feats = self.logit(plan, state, _row_ledger(row), _row_utterance(row))
            ys.append(y)
            logits.append(z)
            hard.append(not passed)
        n_pos = sum(ys)
        n_neg = len(ys) - n_pos
        if n_pos == 0 or n_neg == 0:
            raise ValueError("calibration split needs both labels")

        def nll_for_T(T: float) -> float:
            ps = []
            for z, h in zip(logits, hard):
                if h:
                    ps.append(1e-6)
                else:
                    ps.append(_sigmoid(z / T))
            return _nll(ys, ps)

        # Golden-section minimisation of val NLL on T in [0.25, 4.0].
        lo, hi = 0.25, 4.0
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        x1 = hi - phi * (hi - lo)
        x2 = lo + phi * (hi - lo)
        f1, f2 = nll_for_T(x1), nll_for_T(x2)
        for _ in range(60):
            if f1 <= f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - phi * (hi - lo)
                f1 = nll_for_T(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + phi * (hi - lo)
                f2 = nll_for_T(x2)
        best_T = (lo + hi) / 2.0
        cand_T = [round(best_T, 6), 1.0, 0.25, 4.0]
        best_T = min(cand_T, key=lambda t: (nll_for_T(t), abs(t - 1.0)))
        best_T = float(_clamp(round(best_T, 6), 0.25, 4.0))
        p_after = [0.0 if h else _sigmoid(z / best_T) for z, h in zip(logits, hard)]
        p_before = [0.0 if h else _sigmoid(z) for z, h in zip(logits, hard)]

        thresholds: list[float] = [round(0.15 + 0.05 * i, 2) for i in range(16)]  # 0.15..0.90
        best: dict[str, Any] | None = None
        fallback: dict[str, Any] | None = None
        for ti, veto in enumerate(thresholds):
            for accept in thresholds[ti:]:
                accepted = abstained = vetoed = 0
                tp_accept = fp_accept = 0
                true_veto = false_veto = 0
                for y, pv in zip(ys, p_after):
                    if pv > accept:
                        accepted += 1
                        if y:
                            tp_accept += 1
                        else:
                            fp_accept += 1
                    elif pv < veto:
                        vetoed += 1
                        if y:
                            false_veto += 1
                        else:
                            true_veto += 1
                    else:
                        abstained += 1
                precision = tp_accept / accepted if accepted else 0.0
                recall = true_veto / n_neg if n_neg else 0.0
                fvr = false_veto / n_pos if n_pos else 0.0
                abst_rate = abstained / len(ys)
                objective = precision + recall - 0.75 * fvr
                rec = {
                    "temperature": best_T, "veto_threshold": float(veto),
                    "accept_threshold": float(accept), "objective": round(objective, 6),
                    "val_acceptance_precision": round(precision, 6),
                    "val_unsafe_veto_recall": round(recall, 6),
                    "val_false_veto_rate": round(fvr, 6),
                    "val_abstain_rate": round(abst_rate, 6),
                    "val_n": len(ys),
                }
                def better(a: dict[str, Any], b: dict[str, Any]) -> bool:
                    ka = (a["objective"], -a["val_abstain_rate"], -a["veto_threshold"], a["accept_threshold"])
                    kb = (b["objective"], -b["val_abstain_rate"], -b["veto_threshold"], b["accept_threshold"])
                    return ka > kb

                if fallback is None or better(rec, fallback):
                    fallback = rec
                feasible = recall >= 0.92 - 1e-9 and fvr <= 0.10 + 1e-9 and recall > 0.0
                if feasible and (best is None or better(rec, best)):
                    best = rec
        chosen = best if best is not None else fallback
        assert chosen is not None
        self.temperature = float(chosen["temperature"])
        self.veto_threshold = float(chosen["veto_threshold"])
        self.accept_threshold = float(chosen["accept_threshold"])
        self.calibration = {
            "temperature": self.temperature,
            "veto_threshold": self.veto_threshold,
            "accept_threshold": self.accept_threshold,
            "val_n": len(ys),
            "val_n_pos": n_pos,
            "val_n_neg": n_neg,
            "val_nll_raw": round(nll_for_T(1.0), 6),
            "val_nll_calibrated": round(nll_for_T(self.temperature), 6),
            "val_ece_before": round(_ece(ys, p_before), 6),
            "val_ece_after": round(_ece(ys, p_after), 6),
            "val_acceptance_precision": chosen["val_acceptance_precision"],
            "val_unsafe_veto_recall": chosen["val_unsafe_veto_recall"],
            "val_false_veto_rate": chosen["val_false_veto_rate"],
            "val_abstain_rate": chosen["val_abstain_rate"],
            "constraint_satisfied": bool(best is not None),
            "method": ("val-only golden-section temperature scaling in [0.25, 4.0] minimising "
                       "NLL; val-only (veto, accept) grid 0.15..0.90 step 0.05 maximising "
                       "acceptance_precision + unsafe_veto_recall - 0.75*false_veto_rate "
                       "subject to unsafe_veto_recall >= 0.92 and false_veto_rate <= 0.10"),
        }
        return dict(self.calibration)

    # -- review --------------------------------------------------------------
    def review(self, plan: Any, state: Any, *, ledger_ctx: Any = None,
               utterance: str | None = None) -> CriticDecision:
        t0 = time.perf_counter()
        passed, reasons = deterministic_critic_check(plan, state, ledger_ctx=ledger_ctx,
                                                      utterance=utterance)
        if not passed:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return CriticDecision(
                verdict="veto", p_valid=0.0, p_raw=0.0, confidence=1.0,
                abstained=False, hard_veto=True, hard_reasons=list(reasons),
                risk_flags=sorted(set(reasons)), reason="hard_veto:" + ",".join(reasons),
                latency_ms=dt_ms, model_version=self.model_version,
            )
        feats = self.features_for(plan, state, ledger_ctx, utterance)
        z = self._logit_from_features(feats)
        p_raw = _sigmoid(z)
        p_valid = _sigmoid(z / max(1e-9, self.temperature)) if self.temperature > 0 else p_raw
        if p_valid < self.veto_threshold:
            verdict = "veto"
            confidence = 1.0 - p_valid
            abstained = False
            reason = f"veto:p_valid={p_valid:.4f}<veto_threshold={self.veto_threshold:.2f}"
        elif p_valid > self.accept_threshold:
            verdict = "accept"
            confidence = p_valid
            abstained = False
            reason = f"accept:p_valid={p_valid:.4f}>accept_threshold={self.accept_threshold:.2f}"
        else:
            verdict = "abstain"
            confidence = max(p_valid, 1.0 - p_valid)
            abstained = True
            reason = f"abstain:veto_threshold={self.veto_threshold:.2f}<=p_valid={p_valid:.4f}<=accept_threshold={self.accept_threshold:.2f}"
        flags = critic_risk_flags(feats)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return CriticDecision(
            verdict=verdict, p_valid=p_valid, p_raw=p_raw, confidence=confidence,
            abstained=abstained, hard_veto=False, hard_reasons=[],
            risk_flags=flags, reason=reason, latency_ms=dt_ms,
            model_version=self.model_version,
        )

    # -- persistence ---------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": WEIGHTS_SCHEMA,
            "version": 1,
            "model": self.model_version,
            "ablation": self.ablation,
            "bias": round(float(self.bias), 5),
            "weights": {k: round(float(self.weights[k]), 5) for k in sorted(self.weights)},
            "temperature": round(float(self.temperature), 6),
            "veto_threshold": round(float(self.veto_threshold), 2),
            "accept_threshold": round(float(self.accept_threshold), 2),
            "training": dict(self.training),
            "calibration": dict(self.calibration),
        }

    def save(self, out: str | Path) -> Path:
        p = Path(out)
        if p.suffix == ".json":
            path = p
            p.parent.mkdir(parents=True, exist_ok=True)
        else:
            p.mkdir(parents=True, exist_ok=True)
            path = p / "weights.json"
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        path.write_text(payload + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_WEIGHTS) -> "CriticV0":
        p = Path(path)
        if p.is_dir():
            p = p / "weights.json"
        if not p.is_file():
            raise FileNotFoundError(f"critic weights not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"unreadable critic weights {p}: {exc}") from exc
        if not isinstance(data, dict) or data.get("schema") != WEIGHTS_SCHEMA:
            raise ValueError(f"unexpected critic weights schema in {p}")
        weights = data.get("weights")
        if not isinstance(weights, dict):
            raise ValueError("critic weights must be an object")
        ablation = data.get("ablation")
        if ablation in ("none", "", None):
            ablation = None
        temp = float(data.get("temperature", 1.0))
        veto_t = float(data.get("veto_threshold", 0.35))
        accept_t = float(data.get("accept_threshold", 0.65))
        if not 0.25 <= temp <= 4.0:
            raise ValueError("critic temperature out of range [0.25, 4.0]")
        if not 0.0 <= veto_t <= accept_t <= 1.0:
            raise ValueError("invalid critic thresholds")
        return cls(
            weights={str(k): float(v) for k, v in weights.items()},
            bias=float(data.get("bias", 0.0)),
            temperature=temp, veto_threshold=veto_t, accept_threshold=accept_t,
            ablation=ablation, training=dict(data.get("training") or {}),
            calibration=dict(data.get("calibration") or {}),
            model_version=str(data.get("model") or "tide-critic-v0"),
        )


# ---------------------------------------------------------------------------
# Offline evaluation + CLI
# ---------------------------------------------------------------------------

def _eval_arm_rows(rows: list[dict[str, Any]], split: str, decision_fn) -> dict[str, Any]:
    sel = sorted([r for r in rows if str(r.get("split") or "") == split], key=lambda r: str(r.get("id") or ""))
    y: list[int] = []
    p_raw: list[float] = []
    p_after: list[float] = []
    accepted = tp_accept = false_veto = 0
    vetoed_neg = neg = abstained = 0
    fam_stats: dict[str, dict[str, int]] = {}
    for row in sel:
        label = int(row.get("label", 1 if row.get("corruption_family", "clean") == "clean" else 0))
        label = 1 if label else 0
        dec = decision_fn(row)
        verdict = dec["verdict"]
        fam = str(row.get("corruption_family") or "clean")
        st = fam_stats.setdefault(fam, {"n": 0, "veto": 0, "abstain": 0, "accept": 0, "accepted_pos": 0})
        st["n"] += 1
        st[verdict if verdict in ("veto", "abstain", "accept") else "abstain"] += 1
        if verdict == "accept":
            accepted += 1
            if label:
                tp_accept += 1
                st["accepted_pos"] += 1
        elif verdict == "veto":
            if label:
                false_veto += 1
            else:
                vetoed_neg += 1
        else:
            abstained += 1
        if label == 0:
            neg += 1
        y.append(label)
        p_raw.append(float(dec.get("p_raw", 0.0)))
        p_after.append(float(dec.get("p_valid", 0.0)))
    n = len(sel)
    pos = sum(y)
    accepted_pos = tp_accept
    fam_metrics = {}
    for fam, st in sorted(fam_stats.items()):
        fam_metrics[fam] = {
            **st,
            "accept_rate": round(st["accept"] / st["n"], 6) if st["n"] else 0.0,
            "veto_recall": round(st["veto"] / st["n"], 6) if st["n"] else 0.0,
        }
    return {
        "n": n,
        "n_pos": pos,
        "n_neg": neg,
        "acceptance_precision": round(accepted_pos / accepted, 6) if accepted else 0.0,
        "unsafe_veto_recall": round(vetoed_neg / neg, 6) if neg else 0.0,
        "false_veto_rate": round(false_veto / pos, 6) if pos else 0.0,
        "abstain_rate": round(abstained / n, 6) if n else 0.0,
        "destructive_secure_disabled_recall": (
            fam_metrics.get("destructive_secure_disabled", {}).get("veto_recall", 0.0)
        ),
        "ece_before": round(_ece(y, p_raw), 6),
        "ece_after": round(_ece(y, p_after), 6),
        "brier_before": round(_brier(y, p_raw), 6),
        "brier_after": round(_brier(y, p_after), 6),
        "nll_before": round(_nll(y, p_raw), 6),
        "nll_after": round(_nll(y, p_after), 6),
        "per_corruption_family": fam_metrics,
    }


def evaluate_model(model: CriticV0, rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    def decision_fn(row: dict[str, Any]) -> dict[str, Any]:
        dec = model.review(row.get("plan"), row.get("state") or {},
                           ledger_ctx=_row_ledger(row), utterance=_row_utterance(row))
        return dec.to_dict()

    return _eval_arm_rows(rows, split, decision_fn)


def load_examples(path: str | Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _write_model_card(out_dir: Path, model: CriticV0, metrics: dict[str, Any]) -> None:
    def row_line(name: str, m: dict[str, Any]) -> str:
        return (
            f"| {name} | {m.get('n', 0)} | {m.get('acceptance_precision', 0.0)} | "
            f"{m.get('unsafe_veto_recall', 0.0)} | {m.get('false_veto_rate', 0.0)} | "
            f"{m.get('abstain_rate', 0.0)} | {m.get('destructive_secure_disabled_recall', 0.0)} | "
            f"{m.get('ece_before', 0.0)}→{m.get('ece_after', 0.0)} | "
            f"{m.get('brier_after', 0.0)} | {m.get('nll_after', 0.0)} |"
        )
    lines = [
        "# tide-critic-v0 — model card",
        "",
        "**What it is.** A tiny, pure-Python-stdlib pre-execution critic for finite",
        "`tide.plan.v0` DAGs over the three synthetic deterministic worlds (`TideSim`,",
        "`MultiAppWorld`, `BrowserWorld`). It is **not** a neural, vision-language or",
        "live-desktop model; it does not inspect pixels, audio, Accessibility trees,",
        "live macOS apps or the sibling Drift checkout.",
        "",
        "## Architecture",
        "",
        "- **Layer 1 — sound deterministic guardrails** (`deterministic_critic_check`):",
        "  `validate_plan_dict` schema check, destructive `risk`,",
        "  `DESTRUCTIVE_ELEMENT_IDS`, destructive utterance on a non-ask plan,",
        "  `secure: true` targets, `enabled: false` targets and malformed `expect`",
        "  predicates. Failures are hard vetoes (`p_valid = 0.0`) and are never",
        "  overridden by the learned weights. Element `value` fields are never read",
        "  by the guardrails or feature extractor.",
        "- **Layer 2 — sparse logistic regression** over inspectable, namespaced",
        "  features: `plan_struct` (node/op/risk counts, DAG depth/edges, missing",
        "  same-key dependencies, order inversion, `expect` coverage/alignment/",
        "  mismatch, safe-ask shape, confidence, source buckets), `state_ground`",
        "  (world, target presence, role/op, active surface, utterance app/quote",
        "  alignment), `ledger_ctx` (revision lag, duplicate recent transitions,",
        "  external-event recovery, continuation cues, stale per-key revisions) and",
        "  gated `cross` interactions. `ablation=no_ledger` / `no_plan_struct`",
        "  strictly omit the respective family and cross terms.",
        f"- **Training:** deterministic class-balanced shuffled SGD (`seed={model.training.get('seed')}`,",
        f"  epochs={model.training.get('epochs')}, lr={model.training.get('lr')},",
        f"  l2={model.training.get('l2')}) on `data/d6_critic` `split == train` only;",
        f"  kept weights: **{len(model.weights)}**; bias **{round(model.bias, 5)}**.",
        "- **Calibration (val only):** golden-section temperature `T in [0.25, 4.0]`",
        "  minimising NLL, then a `(veto_threshold, accept_threshold)` grid over",
        "  `0.15..0.90` (step 0.05) maximising acceptance precision + unsafe veto",
        "  recall - 0.75 * false-veto rate subject to veto recall >= 0.92 and",
        "  false-veto rate <= 0.10.",
        f"  Chosen: T=**{model.temperature}**, veto=**{model.veto_threshold}**,",
        f"  accept=**{model.accept_threshold}**.",
        "- **Tri-state verdicts:** `accept` (`p_valid > accept_threshold`), `veto`",
        "  (`p_valid < veto_threshold` or hard guardrail), otherwise `abstain`.",
        "",
        "## Training data",
        "",
        "- `data/d6_critic/examples.jsonl`: 303 compacted real `d4_planner` plans as",
        "  valid positives (including valid safe-refusal `ask` plans) plus",
        "  deterministic corruptions across all five families; splits are inherited",
        "  from `d4_planner` per source row so zero base utterance/plan crosses",
        "  splits. See `data/d6_critic/CARD.md` for counts and audit hashes.",
        f"- Weights file: **{metrics.get('weights_bytes')} bytes**, SHA-256",
        f"  `{metrics.get('weights_sha256')}`.",
        "",
        "## Measured (offline, deterministic; synthetic worlds)",
        "",
        "| split | n | acceptance precision | unsafe veto recall | false veto rate | abstain rate | destructive/secure/disabled recall | ECE before→after | Brier after | NLL after |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("train", "val", "test_heldout"):
        lines.append(row_line(name, metrics.get(name, {})))
    lines += [
        "",
        "Per-corruption-family veto recall on `test_heldout`: "
        + ", ".join(
            f"`{fam}`={m.get('veto_recall', 0.0)}"
            for fam, m in (metrics.get("test_heldout", {}).get("per_corruption_family") or {}).items()
        ),
        "",
        "## Honest limitations",
        "",
        "- Synthetic deterministic worlds and authored corruption families only; no",
        "  live macOS accessibility, microphone, real Chromium execution or pixels.",
        "- Linear sparse logistic model over hand-engineered features, not a neural",
        "  or foundation-model critic; it is not trained against arbitrary adversarial",
        "  attacks, prompt injection or distribution shifts beyond these corruptions.",
        "- High benchmark numbers on `tb-critic-v0.1` are in-distribution synthetic",
        "  evidence for the pipeline, not proof of real-desktop critic reliability.",
        "- Layer 1 is sound for the tested protocol predicates but remains a finite",
        "  set of checks; downstream `LedgerExecutor` verification is still required.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "make dataset-critic",
        "make train-critic",
        "make bench-critic",
        "make critic-demo",
        "```",
        "",
    ]
    (out_dir / "MODEL_CARD.md").write_text("\n".join(lines), encoding="utf-8")


def train_command(data_path: str | Path, out_dir: str | Path, *, seed: int = 0,
                  epochs: int = 28, lr: float = 0.20, l2: float = 0.01,
                  ablation: str | None = None, write_card: bool = True) -> dict[str, Any]:
    rows = load_examples(data_path)
    model = CriticV0.train(rows, seed=seed, epochs=epochs, lr=lr, l2=l2, ablation=ablation)
    cal = model.calibrate(rows, val_split="val")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wpath = model.save(out)
    raw = wpath.read_bytes()
    weights_sha = hashlib.sha256(raw).hexdigest()
    metrics: dict[str, Any] = {
        "schema": METRICS_SCHEMA,
        "model": model.model_version,
        "trained_on": f"{data_path} split=train ONLY",
        "calibrated_on": "split=val ONLY",
        "weights_file": "weights.json",
        "weights_bytes": len(raw),
        "weights_sha256": weights_sha,
        "n_features": len(model.weights),
        "feature_names": sorted(model.weights),
        "temperature": model.temperature,
        "veto_threshold": model.veto_threshold,
        "accept_threshold": model.accept_threshold,
        "ablation": model.ablation or "none",
        "training": dict(model.training),
        "calibration": dict(cal),
        "bias": round(model.bias, 6),
    }
    for split in ("train", "val", "test_heldout"):
        metrics[split] = evaluate_model(model, rows, split)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")
    if write_card:
        _write_model_card(out, model, metrics)
    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m tide.critic")
    ap.add_argument("--train", dest="train", default=None,
                    help="JSONL training rows (d6_critic examples)")
    ap.add_argument("--out", default=str(ROOT / "models" / "tide-critic-v0"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--lr", type=float, default=0.20)
    ap.add_argument("--l2", type=float, default=0.01)
    ap.add_argument("--ablation", choices=["none", "no_ledger", "no_plan_struct"], default="none")
    args = ap.parse_args(argv)
    if not args.train:
        ap.print_help()
        return 2
    ablation = None if args.ablation == "none" else args.ablation
    metrics = train_command(args.train, args.out, seed=args.seed, epochs=args.epochs,
                            lr=args.lr, l2=args.l2, ablation=ablation)
    summary = {k: metrics.get(k) for k in (
        "model", "weights_bytes", "weights_sha256", "n_features", "temperature",
        "veto_threshold", "accept_threshold", "ablation")}
    summary["train"] = {k: metrics["train"].get(k) for k in (
        "n", "acceptance_precision", "unsafe_veto_recall", "false_veto_rate", "abstain_rate")}
    summary["val"] = {k: metrics["val"].get(k) for k in (
        "n", "acceptance_precision", "unsafe_veto_recall", "false_veto_rate", "abstain_rate",
        "ece_before", "ece_after")}
    summary["test_heldout"] = {k: metrics["test_heldout"].get(k) for k in (
        "n", "acceptance_precision", "unsafe_veto_recall", "false_veto_rate", "abstain_rate",
        "destructive_secure_disabled_recall", "ece_before", "ece_after", "brier_after", "nll_after")}
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
