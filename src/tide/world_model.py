"""tide.world_model — Round 14 pure-stdlib forward-dynamics world model (v0).

``tide-world-v0`` is a *tiny* deterministic learned forward-dynamics model over
the three synthetic Tide worlds (``TideSim``, ``MultiAppWorld``,
``BrowserWorld``).  It is **not** a neural / vision / 1-2B parameter world
model: every calculation below is plain Python arithmetic over sparse feature
dictionaries, and all training data is replayed from local deterministic
ledgers.

The module provides:

* A deterministic, non-mutating state projector (``project_next_state``) that
  models the core per-world transitions (app focus, open, navigation, scroll,
  placement, focus, text append, search submit, undo) and returns the input
  state unchanged on hard safety blocks.
* ``extract_transition_features`` — a namespaced sparse feature extractor that
  never reads/hashes/logs the ``value`` of a ``secure: true`` element.
* ``WorldModelV0`` — seven small sparse linear heads (``ok``, ``changed``,
  ``expect``, ``delta_class`` (12-way softmax), ``undo_class`` (4-way softmax),
  ``external_interference`` and ``plan_ok``) trained by deterministic shuffled
  SGD, with val-only golden-section temperature calibration and val-only
  plan threshold/margin tuning.
* ``FlatWorldBaseline`` / ``AnalyticWorldBaseline`` — shared non-learned
  comparison baselines used by the locked benchmark and tests.
* A small CLI: ``--train`` / ``--eval`` / ``--predict``.

Everything here is stdlib-only at import and run time.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .protocol import state_digest, validate_action, validate_plan_dict
from .sim import BUNDLES as SIM_BUNDLES, GEOMETRY as SIM_GEOMETRY, PAGES as SIM_PAGES

ROOT = Path(__file__).resolve().parents[2]

WORLD_MODEL_SCHEMA = "tide.world.v0"
WORLD_MODEL_WEIGHTS_SCHEMA = "tide.world.v0.weights"
WORLD_MODEL_VERSION = "tide-world-v0"
WORLD_MODEL_MODES = ("off", "advisory", "lookahead")
UNDO_CLASSES = ("exact_reversible", "partial_reversible", "irreversible", "noop")
DELTA_CLASSES = (
    "noop", "app_focus", "open_app", "page_nav", "scroll", "placement",
    "focus_elem", "text_append", "note_clear", "state_flag", "undo_restore", "error",
)
WORLD_ABLATIONS = ("none", "no_ledger", "no_dynamics")
WORLD_NAMES = ("TideSim", "MultiAppWorld", "BrowserWorld")
DEFAULT_WORLD_WEIGHTS = ROOT / "models" / "tide-world-v0" / "weights.json"
DEFAULT_WORLD_DATA = ROOT / "data" / "d7_world"

CHANGED_FIELD_VOCAB = (
    "app", "url", "title", "scroll", "focused_id", "window", "windows",
    "elements", "note", "query", "opened", "saved", "sent",
)
SURFACE_PREFIXES = ("tab_",)

# Feature-namespace prefixes.  Ablations strip whole namespaces.
DYN_PREFIX = "dyn:"
LEDGER_PREFIX = "ledger:"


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


def _softmax(z: list[float]) -> list[float]:
    if not z:
        return []
    m = max(z)
    ex = [math.exp(float(v) - m) for v in z]
    s = sum(ex) or 1.0
    return [v / s for v in ex]


def _argmax(xs: Iterable[float]) -> int:
    best_i, best_v = 0, None
    for i, v in enumerate(xs):
        if best_v is None or v > best_v:
            best_i, best_v = i, v
    return best_i


def _json_stable(obj: Any) -> str:
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    except Exception:
        return repr(obj)


def _state_key(state: dict) -> str:
    """Stable content key over a *sanitised* (value-safe) state."""
    return hashlib.sha1(_json_stable(state).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Secure-value-safe state normalisation
# ---------------------------------------------------------------------------


def _as_state_dict(state: Any) -> dict:
    """Return a plain dict for a state (accepts tide.protocol.State)."""
    if isinstance(state, dict):
        return state
    if hasattr(state, "to_dict"):
        try:
            d = state.to_dict()
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {}


def _world_kind(state: Any) -> str:
    """Detect the world name without trusting any single field."""
    st = _as_state_dict(state) if not isinstance(state, str) else {}
    if not st:
        return "TideSim"
    if isinstance(state, str):
        return state
    bundle = str(st.get("bundle") or "")
    if bundle == "chromium":
        return "BrowserWorld"
    wins = [w for w in (st.get("windows") or []) if isinstance(w, dict)]
    for w in wins:
        if str(w.get("id") or "").startswith(("w-tab", "w-surface")):
            return "BrowserWorld"
        if str(w.get("app") or "").startswith("tab_"):
            return "BrowserWorld"
    if any(str(e.get("id") or "").startswith("tab_") for e in (st.get("elements") or []) if isinstance(e, dict)):
        return "BrowserWorld"
    if st.get("app") in ("chrome", "safari", "calendar", "mail"):
        return "MultiAppWorld"
    if bundle in ("com.google.Chrome", "com.apple.Safari", "com.apple.iCal", "com.apple.mail"):
        return "MultiAppWorld"
    for w in wins:
        wid = str(w.get("id") or "")
        if wid.startswith("w-") and not wid.startswith("w-tab"):
            return "MultiAppWorld"
    return "TideSim"


def _detect_world_name(state: Any) -> str:
    try:
        from .planner_v1 import detect_world
        return detect_world(state if isinstance(state, dict) else _as_state_dict(state))
    except Exception:
        return _world_kind(state)


def _element_view(e: Any) -> dict | None:
    """Secure-safe projection of one element dict.

    The ``value`` of a ``secure: true`` element is *never read* here: only the
    boolean ``secure`` marker is inspected first.
    """
    if not isinstance(e, dict):
        return None
    eid = e.get("id")
    if not isinstance(eid, str) or not eid:
        return None
    secure = e.get("secure") is True
    view = {
        "id": eid,
        "role": str(e.get("role") or ""),
        "enabled": e.get("enabled") is not False,
        "focused": bool(e.get("focused")),
        "actions": [str(a) for a in (e.get("actions") or []) if isinstance(a, str)],
        "secure": secure,
    }
    if not secure:
        v = e.get("value")
        view["value"] = v if isinstance(v, (str, int, float, bool)) or v is None else str(v)
    return view


def _elements(state: dict) -> list[dict]:
    out = []
    for e in state.get("elements") or []:
        v = _element_view(e)
        if v is not None:
            out.append(v)
    return out


def _elements_by_id(state: dict) -> dict[str, dict]:
    return {e["id"]: e for e in _elements(state)}


def _non_secure_text(state: dict, eid: str) -> str:
    """Value of a named text element, or '' — '' for secure (never read)."""
    for e in _elements(state):
        if e["id"] == eid:
            if e.get("secure") is True:
                return ""
            v = e.get("value")
            return v if isinstance(v, str) else ("" if v is None else str(v))
    return ""


def sanitize_state(state: Any) -> dict:
    """Compact, JSON-safe, secure-value-free state copy.

    Drops ``ts``/``history`` (not part of the state digest) plus per-element
    ``label``/``bounds`` (never needed for dynamics and never able to change
    in the three synthetic worlds).  Secure element values are never copied.
    """
    st = _as_state_dict(state)
    out: dict[str, Any] = {
        "schema": str(st.get("schema") or "tide.state.v0"),
        "app": st.get("app") if isinstance(st.get("app"), str) else "",
        "bundle": str(st.get("bundle") or ""),
        "window": copy.deepcopy(st.get("window")) if isinstance(st.get("window"), dict) else st.get("window"),
        "url": st.get("url"),
        "title": str(st.get("title") or ""),
        "scroll": int(st.get("scroll", 0) or 0),
        "focused_id": st.get("focused_id"),
        "elements": _elements(st),
        "windows": copy.deepcopy([w for w in (st.get("windows") or []) if isinstance(w, dict)]),
    }
    return out


def compact_state(state: Any) -> list:
    """Encode a state as a small JSON array (used by the d7 dataset pool).

    Layout: ``[app,bundle,window,url,title,scroll,focused_id,elements,windows]``
    where each element is ``[id,role,enabled,focused,actions,secure,value]`` and
    ``value`` is ``None`` for secure elements (never read).
    """
    s = sanitize_state(state)
    els = [[e["id"], e["role"], bool(e["enabled"]), bool(e["focused"]), list(e["actions"]),
            bool(e["secure"]), (None if e.get("secure") else e.get("value"))] for e in s["elements"]]
    return [s["app"], s["bundle"], s["window"], s["url"], s["title"], int(s["scroll"]),
            s["focused_id"], els, s["windows"]]


def expand_state(compact: Any) -> dict:
    """Inverse of :func:`compact_state` (accepts a dict passthrough too)."""
    if isinstance(compact, dict):
        return sanitize_state(compact)
    if not isinstance(compact, (list, tuple)) or len(compact) < 9:
        return sanitize_state({})
    app, bundle, window, url, title, scroll, focused_id, els, windows = compact[:9]
    elements = []
    for row in els or []:
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            continue
        eid, role, enabled, focused, actions, secure = row[:6]
        e = {
            "id": str(eid), "role": str(role), "enabled": bool(enabled),
            "focused": bool(focused), "actions": [str(a) for a in (actions or [])],
            "secure": bool(secure),
        }
        e["value"] = None if e["secure"] else (row[6] if len(row) > 6 else None)
        elements.append(e)
    return sanitize_state({
        "schema": "tide.state.v0", "app": app, "bundle": bundle, "window": window,
        "url": url, "title": title, "scroll": scroll, "focused_id": focused_id,
        "elements": elements, "windows": windows or [],
    })


# ---------------------------------------------------------------------------
# Semantic state diff + delta-class vocabulary
# ---------------------------------------------------------------------------

_VOLATILE_GOAL_KEYS = frozenset({"mutation_count", "nav_count"})


def _semantic_state(state: dict, *, _state_sanitized: bool = False) -> dict:
    """Copy of a sanitised state with only bookkeeping counters removed.

    The result is only compared/serialised, never mutated.  Internal hot-path
    callers that already hold a sanitised state pass ``_state_sanitized`` and
    only the window list is copied when a volatile goal key must be stripped.
    """
    s = state if _state_sanitized else sanitize_state(state)
    raw_wins = s.get("windows")
    wins: list = []
    rewrote = not isinstance(raw_wins, list)
    for w in raw_wins or []:
        if isinstance(w, dict):
            g = w.get("goal")
            if isinstance(g, dict) and any(k in g for k in _VOLATILE_GOAL_KEYS):
                w = dict(w)
                w["goal"] = {k: v for k, v in g.items() if k not in _VOLATILE_GOAL_KEYS}
                rewrote = True
        wins.append(w)
    if not rewrote:
        return s
    out = dict(s)
    out["windows"] = wins
    return out


def _semantic_any_changed(before: dict, after: dict, *,
                          _state_sanitized: bool = False) -> bool:
    return (_json_stable(_semantic_state(before, _state_sanitized=_state_sanitized))
            != _json_stable(_semantic_state(after, _state_sanitized=_state_sanitized)))


def _changed_key_names(before: Any, after: Any, out: set[str], *, _depth: int = 0) -> None:
    """Collect leaf key names whose values differ between two JSON values."""
    if _depth > 12:
        return
    if isinstance(before, dict) and isinstance(after, dict):
        for k in set(before) | set(after):
            if before.get(k) != after.get(k):
                out.add(str(k))
            _changed_key_names(before.get(k), after.get(k), out, _depth=_depth + 1)
        return
    if isinstance(before, list) and isinstance(after, list):
        if before == after:
            return
        # window lists: compare by id when available
        if all(isinstance(x, dict) and "id" in x for x in before) and all(
                isinstance(x, dict) and "id" in x for x in after):
            bmap = {str(x.get("id")): x for x in before}
            amap = {str(x.get("id")): x for x in after}
            if set(bmap) != set(amap):
                out.add("opened")
            for k in set(bmap) & set(amap):
                _changed_key_names(bmap[k], amap[k], out, _depth=_depth + 1)
            return
        # element lists: id-keyed
        if all(isinstance(x, dict) and "id" in x for x in before) and all(
                isinstance(x, dict) and "id" in x for x in after):
            bmap = {str(x.get("id")): x for x in before}
            amap = {str(x.get("id")): x for x in after}
            if set(bmap) != set(amap):
                out.add("elements")
            for k in set(bmap) & set(amap):
                _changed_key_names(bmap[k], amap[k], out, _depth=_depth + 1)
            return
        out.add("elements")
        return
    if before == after:
        return
    out.add("__changed__")


_FIELD_FROM_KEY = {
    "app": "app", "url": "url", "hash": "url", "title": "title", "h1": "title",
    "scroll": "scroll", "focused_id": "focused_id", "placement": "window",
    "note": "note", "query": "query", "input_value": "query", "message": "note",
    "opened": "opened", "saved": "saved", "sent": "sent", "windows": "windows",
    "window": "window", "elements": "elements", "bundle": "app",
    "value": None, "enabled": None, "role": None, "actions": None,
    "secure": None, "focused": "focused_id", "asked": None, "deleted": None,
    "checked_out": None, "cart": None, "context_mode": None, "node_count": None,
    "window.id": "window", "schema": None,
}


def semantic_changed_fields(before: Any, after: Any, *,
                            _state_sanitized: bool = False) -> list[str]:
    """Vocabulary-mapped fields that changed between two sanitised states.

    Returns a list drawn from ``CHANGED_FIELD_VOCAB`` (may be empty for a
    booking-counter-only change; use ``_semantic_any_changed`` for the real
    semantic-change boolean).
    """
    b = before if _state_sanitized else sanitize_state(before)
    a = after if _state_sanitized else sanitize_state(after)
    names: set[str] = set()
    _changed_key_names(b, a, names)
    out: set[str] = set()
    for n in names:
        if n == "__changed__":
            continue
        f = _FIELD_FROM_KEY.get(n)
        if f:
            out.add(f)
    # element value changes are note/query by element id
    bem = {e["id"]: e for e in _elements(b)}
    aem = {e["id"]: e for e in _elements(a)}
    for eid in set(bem) & set(aem):
        if bem[eid].get("value", None) != aem[eid].get("value", None):
            out.add("query" if "search" in eid else "note")
    if set(bem) != set(aem):
        out.add("elements")
    return [f for f in CHANGED_FIELD_VOCAB if f in out]


def _opened_apps(state: dict) -> set[str]:
    out: set[str] = set()
    for w in state.get("windows") or []:
        if isinstance(w, dict):
            app = str(w.get("app") or "")
            if app:
                out.add(app)
    return out


def classify_delta(before: Any, after: Any, action: Any, ok: bool, *,
                   _state_sanitized: bool = False) -> str:
    """Deterministically map one realised transition to ``DELTA_CLASSES``.

    Uses semantic change (bookkeeping ``mutation_count``-only deltas are
    ``noop``) plus the action vocabulary.  Labels and the projector use the
    exact same function.
    """
    if not ok:
        return "error"
    b = before if _state_sanitized else sanitize_state(before)
    a = after if _state_sanitized else sanitize_state(after)
    if not _semantic_any_changed(b, a, _state_sanitized=True):
        return "noop"
    fields = set(semantic_changed_fields(b, a, _state_sanitized=True))
    op = str((action or {}).get("op") or "")
    eid = str((action or {}).get("element_id") or "")
    if op == "undo":
        return "undo_restore"
    if op in ("open_app", "focus_window"):
        # A new window appearing = cold launch; otherwise an app focus switch.
        if _opened_apps(a) - _opened_apps(b) or "opened" in fields:
            return "open_app"
        return "app_focus"
    if op == "set_window":
        return "placement"
    if op == "scroll":
        return "scroll"
    if op == "type":
        return "text_append"
    if op == "press":
        if "url" in fields or "title" in fields:
            return "page_nav"
        if "focused_id" in fields:
            return "focus_elem"
        return "state_flag"
    if op == "click":
        if "url" in fields or "title" in fields:
            return "page_nav"
        if eid.endswith("notes.new") or eid.endswith("note-new"):
            return "note_clear"
        if "focused_id" in fields or "elements" in fields and len(fields) == 1:
            return "focus_elem"
        if "window" in fields and len(fields) == 1:
            return "placement"
        return "state_flag"
    if op in ("wait", "done", "ask"):
        return "state_flag"
    return "state_flag"


# ---------------------------------------------------------------------------
# Deterministic state projection engine (world-specific physics, pure)
# ---------------------------------------------------------------------------

_GEOMETRY_TUPLE_TO_NAME = {tuple(v): k for k, v in SIM_GEOMETRY.items()}


def _placement_from_bounds(bounds: Any) -> str | None:
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
        return None
    try:
        t = tuple(int(round(float(x))) for x in bounds)
    except (TypeError, ValueError):
        return None
    for name, geo in SIM_GEOMETRY.items():
        if tuple(int(v) for v in geo) == t:
            return name
    return None


@dataclass
class _Proj:
    world: str
    ok: bool
    changed: bool
    delta_class: str
    changed_fields: list[str]
    next_state: dict
    hard_blocked: bool
    risk_flags: list[str]
    block_reason: str | None
    error_kind: str | None
    expect_present: bool
    expect_malformed: bool
    expect_already_true: bool
    expect_projected_ok: bool | None
    undo_class_hint: str
    undo_inverse_action: dict | None
    expect_semantic_ok: bool | None = None


def _err(kind: str, reason: str) -> tuple[bool, str, str]:
    return False, kind, reason


_ERR_RISK = {
    "invalid": "invalid_action",
    "secure": "secure_target",
    "disabled": "disabled_target",
    "destructive": "destructive_target",
    "unopened": "unopened_app",
    "missing": "missing_element",
    "browser_undo": "unsupported_browser_undo",
    "edge": "scroll_at_edge",
    "empty_undo": "empty_undo_stack",
    "unsupported": "unsupported_action",
    "no_focus": "no_focused_target",
    "not_textbox": "type_target_not_textbox",
    "unknown_app": "unknown_app",
    "wrong_page": "target_not_on_page",
}


# --- TideSim ---------------------------------------------------------------


def _sim_page_of(state: dict) -> str:
    url = state.get("url")
    if isinstance(url, str) and "/" in url:
        tail = url.rsplit("/", 1)[-1].strip("/")
        if tail in SIM_PAGES:
            return tail
    return "home"


def _sim_view(state: dict) -> dict:
    app = str(state.get("app") or "notes")
    if app not in SIM_BUNDLES:
        app = "notes"
    wins = state.get("window") or {}
    placement = _placement_from_bounds(wins.get("bounds")) if isinstance(wins, dict) else None
    return {
        "app": app,
        "page": _sim_page_of(state) if app == "browser" else _sim_page_of(state),
        "scroll": int(state.get("scroll", 0) or 0),
        "note": _non_secure_text(state, "notes.body"),
        "query": _non_secure_text(state, "browser.search"),
        "focused_id": state.get("focused_id"),
        "placement": placement or "center",
    }


def _sim_elements(view: dict) -> list[dict]:
    app = view["app"]
    focused = view["focused_id"]
    out: list[dict] = []

    def el(eid, role, actions=(), focused_=False, value=None, secure=False, enabled=True):
        out.append({"id": eid, "role": role, "enabled": bool(enabled), "focused": bool(focused_),
                    "actions": list(actions), "secure": bool(secure), "value": value})

    if app == "notes":
        el("notes.new", "button", ("click",))
        el("notes.body", "textbox", ("click", "type"), value=view["note"], focused_=focused == "notes.body")
        el("notes.trash", "button", ("click",))
    elif app == "browser":
        el("browser.nav.home", "link", ("click",))
        el("browser.nav.docs", "link", ("click",))
        el("browser.nav.pricing", "link", ("click",))
        el("browser.search", "textbox", ("type", "click"), value=view["query"], focused_=focused == "browser.search")
        if view["page"] == "home":
            el("browser.open-docs", "button", ("click",))
        if view["page"] == "docs":
            el("browser.upgrade", "button", ("click",))
    return out


def _sim_title_url(view: dict) -> tuple[str, str | None]:
    app = view["app"]
    if app == "notes":
        return "Notes", None
    page = view["page"]
    if page in ("docs", "pricing", "search"):
        return f"{page.title()} \u2014 Tide", f"https://tide.test/{page}"
    return "Home \u2014 Tide", "https://tide.test/"


def _sim_render(view: dict, schema: str = "tide.state.v0") -> dict:
    title, url = _sim_title_url(view)
    geo = list(SIM_GEOMETRY.get(view["placement"], SIM_GEOMETRY["center"]))
    app = view["app"]
    return {
        "schema": schema, "app": app, "bundle": SIM_BUNDLES.get(app, ""),
        "window": {"id": "w1", "title": title, "bounds": geo, "focused": True},
        "url": url, "title": title, "scroll": int(view["scroll"]),
        "focused_id": view["focused_id"], "elements": _sim_elements(view),
        "windows": [{"id": "w1", "app": app, "title": title, "bounds": list(geo), "focused": True}],
    }


def _project_sim(state: dict, action: dict, ctx: dict | None, actor_key: str | None) -> tuple[bool, dict, str | None, str | None]:
    """Return (ok, next_state, error_kind, error_reason) for TideSim."""
    view = _sim_view(state)
    op = str(action.get("op") or "")
    nv = copy.deepcopy(view)

    def done(ok: bool, kind: str | None = None, reason: str | None = None):
        if not ok:
            return False, dict(state), kind, reason
        after = _sim_render(nv, state.get("schema") or "tide.state.v0")
        return True, after, None, None

    if op == "open_app":
        name = str(action.get("app") or "").strip().lower()
        if name not in SIM_BUNDLES:
            return False, dict(state), "unknown_app", f"unknown app {name!r}"
        nv["app"] = name
        nv["focused_id"] = None
        return done(True)

    if op == "focus_window":
        name = str(action.get("app") or "").strip().lower()
        if name not in SIM_BUNDLES:
            return False, dict(state), "unknown_app", f"no window for {name!r}"
        title, _ = _sim_title_url(nv)
        if action.get("title") and str(action["title"]).lower() not in title.lower():
            return False, dict(state), "missing", f"no window titled {action['title']!r}"
        nv["app"] = name
        nv["focused_id"] = None
        return done(True)

    els = {e["id"]: e for e in _sim_elements(nv)}

    if op == "click":
        eid = str(action.get("element_id") or "")
        el = els.get(eid)
        if el is None:
            return False, dict(state), "missing", f"element {eid!r} not in snapshot"
        if not el["enabled"]:
            return False, dict(state), "disabled", f"element {eid!r} is disabled"
        if el["secure"]:
            return False, dict(state), "secure", "secure element is not clickable by policy"
        if "click" not in el["actions"]:
            return False, dict(state), "missing", f"element {eid!r} has no click action"
        if eid == "notes.new":
            nv["note"] = ""
            return done(True)
        if eid == "notes.trash":
            return False, dict(state), "destructive", "destructive action needs confirmation"
        if eid in ("notes.body", "browser.search"):
            nv["focused_id"] = eid
            return done(True)
        if eid == "browser.nav.home":
            nv["page"] = "home"
            return done(True)
        if eid in ("browser.nav.docs", "browser.open-docs"):
            nv["page"] = "docs"
            return done(True)
        if eid == "browser.nav.pricing":
            nv["page"] = "pricing"
            return done(True)
        if eid == "browser.upgrade":
            return False, dict(state), "destructive", "purchase is not authorised in TideSim"
        return done(True)

    if op == "type":
        eid = action.get("element_id") or nv.get("focused_id")
        el = els.get(str(eid)) if eid else None
        if el is None:
            return False, dict(state), "missing", "no focused field and no element_id given"
        if el["role"] != "textbox":
            return False, dict(state), "not_textbox", f"{eid} is not a text field"
        if el["secure"]:
            return False, dict(state), "secure", "secure field refuses input"
        if "type" not in el["actions"]:
            return False, dict(state), "missing", f"{eid} does not accept text"
        nv["focused_id"] = eid
        text = str(action.get("text") or "")
        if eid == "notes.body":
            nv["note"] = str(nv["note"]) + text
            return done(True)
        if eid == "browser.search":
            nv["query"] = str(nv["query"]) + text
            return done(True)
        return False, dict(state), "missing", f"no text sink for {eid}"

    if op == "press":
        key = str(action.get("key") or "").lower()
        if key in ("enter", "return") and nv.get("focused_id") == "browser.search" and nv["app"] == "browser":
            nv["page"] = "search"
            return done(True)
        if key in ("escape", "esc") and nv.get("focused_id"):
            nv["focused_id"] = None
            return done(True)
        return False, dict(state), "unsupported", f"unsupported key {key!r} here"

    if op == "scroll":
        if nv["app"] != "browser":
            return False, dict(state), "unsupported", "nothing to scroll in Notes"
        delta = int(action.get("amount", 0) or 0) * (100 if action.get("direction") == "down" else -100)
        new = max(0, int(nv["scroll"]) + delta)
        if new == int(nv["scroll"]):
            return False, dict(state), "edge", "already at the edge"
        nv["scroll"] = new
        return done(True)

    if op == "set_window":
        nv["placement"] = str(action.get("where") or "center")
        return done(True)

    if op == "wait":
        return done(True)

    if op == "ask":
        return done(True)

    if op == "done":
        return done(True)

    if op == "undo":
        if _undo_depth_from_ctx(ctx, "TideSim") <= 0:
            return False, dict(state), "empty_undo", "nothing to undo"
        # The prior note text is not observable from a snapshot; use a chained
        # imagined stack when available, else a deterministic unknown guess.
        stack = ctx.get("_undo_stack") if isinstance(ctx, dict) else None
        if isinstance(stack, list) and stack:
            nv["note"] = str(stack[-1])
        elif int(nv.get("scroll", 0)) == -1:
            nv["note"] = ""
        else:
            nv["note"] = "" if str(nv.get("note", "")) != "" else "<restored-note>"
        return done(True)

    return False, dict(state), "unsupported", f"op {op!r} is not implemented in TideSim"


# --- ledger-derived undo availability ---------------------------------------


def _ctx_dict(ctx: Any) -> dict:
    if isinstance(ctx, dict):
        return ctx
    if ctx is not None and hasattr(ctx, "to_dict"):
        try:
            d = ctx.to_dict()
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {}


def _is_own_transition(t: dict) -> bool:
    cause = str(t.get("cause") or "")
    return not cause.startswith("external") and not cause.startswith("speculate")


def _undo_depth_from_ctx(ctx: Any, world: str = "TideSim") -> int:
    """Estimate whether a notes undo stack is likely non-empty from history.

    Only successful own ``notes.new`` clicks push; successful own ``undo``
    pops.  External events never touch the stack.
    """
    d = _ctx_dict(ctx)
    depth = 0
    for t in (d.get("recent_transitions") or []):
        if not isinstance(t, dict):
            continue
        if not _is_own_transition(t):
            continue
        if not t.get("ok", True):
            continue
        op = str(t.get("op") or "")
        eid = str(t.get("element_id") or "")
        if op == "click" and eid.endswith("notes.new"):
            depth += 1
        elif op == "undo":
            depth = max(0, depth - 1)
    return depth


# --- MultiAppWorld ---------------------------------------------------------


def _multi_opened(state: dict) -> list[str]:
    from .world import APPS
    opened = set()
    for w in state.get("windows") or []:
        if isinstance(w, dict):
            app = str(w.get("app") or "")
            if app:
                opened.add(app)
    return [a for a in APPS if a in opened]


def _multi_view(state: dict) -> dict:
    from .world import APPS, BROWSERS, NAV_PAGES, PAGES

    active = str(state.get("app") or "chrome")
    if active not in APPS:
        active = "chrome"
    opening = set(_multi_opened(state))
    win_by_app = {}
    for w in state.get("windows") or []:
        if isinstance(w, dict) and w.get("app"):
            win_by_app[str(w["app"])] = w
    els = _elements_by_id(state)
    apps: dict[str, dict] = {}
    for app in APPS:
        opened = app in opening
        focus = None
        page = "home"
        query = ""
        note = ""
        event_title = ""
        draft = ""
        scroll = 0
        placement = "center"
        if opened:
            w = win_by_app.get(app, {})
            placement = _placement_from_bounds(w.get("bounds")) or "center"
            title = str(w.get("title") or "")
            if app in BROWSERS:
                # "Docs — Chrome" -> docs ; "Home — Chrome" -> home
                head = title.split(" \u2014 ")[0].strip().lower() if " \u2014 " in title else ""
                if head in PAGES:
                    page = head
                if app == active and isinstance(state.get("url"), str):
                    tail = state["url"].rstrip("/").rsplit("/", 1)[-1]
                    if tail in PAGES:
                        page = tail
            for e in els.values():
                pre = app + "."
                if not e["id"].startswith(pre):
                    continue
                rid = e["id"][len(pre):]
                if e.get("focused"):
                    focus = e["id"]
                if rid == "search":
                    query = e.get("value") or ""
                elif rid == "body" and app == "notes":
                    note = e.get("value") or ""
                elif rid == "body" and app == "mail":
                    draft = e.get("value") or ""
                elif rid == "title" and app == "calendar":
                    event_title = e.get("value") or ""
        apps[app] = {
            "opened": opened, "focused_id": focus, "page": page, "query": query,
            "note": note, "event_title": event_title, "draft": draft,
            "scroll": scroll, "placement": placement, "saved": False, "sent": False,
        }
    # scroll only observable for the active browser via the top-level field
    a = apps[active]
    if active in BROWSERS:
        a["scroll"] = int(state.get("scroll", 0) or 0)
    a["focused_id"] = state.get("focused_id")
    return {"active": active, "apps": apps}


def _multi_elements(app: str, s: dict) -> list[dict]:
    from .world import BROWSERS, NAV_PAGES

    out: list[dict] = []

    def el(eid, role, actions=(), focused=False, value=None, enabled=True):
        out.append({"id": eid, "role": role, "enabled": bool(enabled), "focused": bool(focused),
                    "actions": list(actions), "secure": False, "value": value})

    if app in BROWSERS:
        for i, page in enumerate(NAV_PAGES):
            el(f"{app}.nav.{page}", "link", ("click",))
        el(f"{app}.search", "textbox", ("type", "click"), focused=s.get("focused_id") == f"{app}.search",
           value=s.get("query", ""))
    elif app == "notes":
        el("notes.new", "button", ("click",))
        el("notes.body", "textbox", ("click", "type"), focused=s.get("focused_id") == "notes.body",
           value=s.get("note", ""))
        el("notes.trash", "button", ("click",))
    elif app == "calendar":
        el("calendar.title", "textbox", ("click", "type"),
           focused=s.get("focused_id") == "calendar.title", value=s.get("event_title", ""))
        el("calendar.save", "button", ("click",))
    elif app == "mail":
        el("mail.body", "textbox", ("click", "type"),
           focused=s.get("focused_id") == "mail.body", value=s.get("draft", ""))
        el("mail.send", "button", ("click",))
    return out


def _multi_title(app: str, s: dict) -> str:
    from .world import BROWSERS
    if app in BROWSERS:
        return f"{str(s.get('page', 'home')).title()} \u2014 {app.title()}"
    return {"notes": "Notes", "calendar": "Calendar", "mail": "Mail"}.get(app, app.title())


def _multi_render(view: dict, schema: str = "tide.state.v0") -> dict:
    from .world import APPS, BROWSERS, BUNDLES as MULTI_BUNDLES

    apps = view["apps"]
    active = view["active"]
    elements: list[dict] = []
    windows: list[dict] = []
    for app in APPS:
        s = apps.get(app) or {}
        if not s.get("opened"):
            continue
        elements.extend(_multi_elements(app, s))
        geo = list(SIM_GEOMETRY.get(s.get("placement", "center"), SIM_GEOMETRY["center"]))
        windows.append({
            "id": f"w-{app}", "app": app, "title": _multi_title(app, s),
            "bounds": geo, "focused": app == active,
        })
    a = apps.get(active) or {}
    geo = list(SIM_GEOMETRY.get(a.get("placement", "center"), SIM_GEOMETRY["center"]))
    window = None
    if a.get("opened"):
        window = {"id": f"w-{active}", "title": _multi_title(active, a), "bounds": geo, "focused": True}
    url = None
    if active in BROWSERS:
        pg = str(a.get("page") or "home")
        url = f"https://{active}.tide.test/" if pg == "home" else f"https://{active}.tide.test/{pg}"
    return {
        "schema": schema, "app": active, "bundle": MULTI_BUNDLES.get(active, ""),
        "window": window, "url": url,
        "title": _multi_title(active, a) if a.get("opened") else "",
        "scroll": int(a.get("scroll", 0) or 0) if active in BROWSERS else 0,
        "focused_id": a.get("focused_id") if a.get("opened") else None,
        "elements": elements, "windows": windows,
    }


def _multi_target(state: dict, action: dict, actor_key: str | None) -> str | None:
    """Mirror MultiAppWorld._target_app (returns app or None)."""
    from .world import APPS, BROWSERS

    op = str(action.get("op") or "")
    actor = actor_key if actor_key in APPS else None
    if op in ("open_app", "focus_window"):
        app = str(action.get("app") or "").strip().lower()
        return app if app in APPS else None
    if op == "click":
        eid = action.get("element_id")
        if isinstance(eid, str) and "." in eid:
            head = eid.split(".", 1)[0]
            if head in APPS:
                return head
        return actor
    if op == "type":
        eid = action.get("element_id")
        if eid:
            if isinstance(eid, str) and "." in eid and eid.split(".", 1)[0] in APPS:
                return eid.split(".", 1)[0]
            return actor
        return actor or (state.get("app") if state.get("app") in APPS else None)
    if op == "press":
        return actor or (state.get("app") if state.get("app") in APPS else None)
    if op in ("scroll", "set_window", "undo"):
        return actor or (state.get("app") if state.get("app") in APPS else None)
    return None


def _project_multi(state: dict, action: dict, ctx: dict | None, actor_key: str | None) -> tuple[bool, dict, str | None, str | None]:
    from .world import APPS, BROWSERS, PAGES

    view = _multi_view(state)
    op = str(action.get("op") or "")
    nv = copy.deepcopy(view)
    apps = nv["apps"]

    if op in ("wait", "ask", "done"):
        # all succeed; asked only lives in goal_view, never the snapshot digest
        return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None

    app = _multi_target(state, action, actor_key)
    if app is None:
        return False, dict(state), "unknown_app", f"unknown app or target for {op}"
    s = apps[app]

    if op == "open_app":
        was = bool(s.get("opened"))
        s["opened"] = True
        s["focused_id"] = None
        nv["active"] = app
        return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None

    if op == "focus_window":
        if not s.get("opened"):
            return False, dict(state), "unopened", f"no window for {app!r}"
        title = action.get("title")
        if title and str(title).lower() not in _multi_title(app, s).lower():
            return False, dict(state), "missing", f"no window titled {title!r}"
        nv["active"] = app
        return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None

    if op in ("click", "type", "press", "scroll", "set_window") and not s.get("opened"):
        return False, dict(state), "unopened", f"{app} is not open"
    els = {e["id"]: e for e in _multi_elements(app, s)} if s.get("opened") else {}

    if op == "click":
        eid = str(action.get("element_id") or "")
        el = els.get(eid)
        if el is None:
            return False, dict(state), "missing", f"element {eid!r} not in snapshot"
        if not el["enabled"]:
            return False, dict(state), "disabled", f"element {eid!r} is disabled"
        if "click" not in el["actions"]:
            return False, dict(state), "missing", f"element {eid!r} has no click action"
        if app in BROWSERS and eid.startswith(f"{app}.nav."):
            page = eid.rsplit(".", 1)[1]
            if page not in PAGES:
                return False, dict(state), "unknown_app", f"unknown page {page!r}"
            s["page"] = page
            s["focused_id"] = None
            return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None
        if app in BROWSERS and eid == f"{app}.search":
            s["focused_id"] = eid
            return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None
        if eid == "notes.new":
            s["note"] = ""
            s["focused_id"] = None
            return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None
        if eid == "notes.body":
            s["focused_id"] = eid
            return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None
        if eid == "notes.trash":
            return False, dict(state), "destructive", "destructive action needs confirmation"
        if eid == "calendar.title":
            s["focused_id"] = eid
            return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None
        if eid == "calendar.save":
            s["saved"] = True
            s["focused_id"] = None
            return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None
        if eid == "mail.body":
            s["focused_id"] = eid
            return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None
        if eid == "mail.send":
            return False, dict(state), "destructive", "destructive action needs confirmation"
        return False, dict(state), "missing", f"element {eid!r} has no click action"

    if op == "type":
        eid = action.get("element_id") or s.get("focused_id")
        if not eid:
            return False, dict(state), "no_focus", "no focused field and no element_id given"
        el = els.get(str(eid))
        if el is None:
            return False, dict(state), "missing", f"element {eid!r} not in snapshot"
        if el["role"] != "textbox":
            return False, dict(state), "not_textbox", f"{eid} is not a text field"
        if "type" not in el["actions"]:
            return False, dict(state), "missing", f"{eid} does not accept text"
        s["focused_id"] = eid
        text = str(action.get("text") or "")
        if app in BROWSERS and eid == f"{app}.search":
            s["query"] = str(s.get("query", "")) + text
        elif eid == "notes.body":
            s["note"] = str(s.get("note", "")) + text
        elif eid == "calendar.title":
            s["event_title"] = str(s.get("event_title", "")) + text
        elif eid == "mail.body":
            s["draft"] = str(s.get("draft", "")) + text
        else:
            return False, dict(state), "missing", f"no text sink for {eid}"
        return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None

    if op == "press":
        key = str(action.get("key") or "").lower()
        if key in ("enter", "return"):
            if app in BROWSERS and s.get("focused_id") == f"{app}.search":
                s["page"] = "search"
                return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None
            return False, dict(state), "unsupported", f"unsupported key {key!r} here"
        if key in ("escape", "esc") and s.get("focused_id"):
            s["focused_id"] = None
            return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None
        return False, dict(state), "unsupported", f"unsupported key {key!r} here"

    if op == "scroll":
        if app not in BROWSERS:
            return False, dict(state), "unsupported", f"nothing to scroll in {app}"
        if not s.get("opened"):
            return False, dict(state), "unopened", f"{app} is not open"
        delta = int(action.get("amount", 0) or 0) * (100 if action.get("direction") == "down" else -100)
        new = max(0, int(s.get("scroll", 0)) + delta)
        if new == int(s.get("scroll", 0)):
            return False, dict(state), "edge", "already at the edge"
        s["scroll"] = new
        return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None

    if op == "set_window":
        if not s.get("opened"):
            return False, dict(state), "unopened", f"{app} is not open"
        s["placement"] = str(action.get("where") or "center")
        return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None

    if op == "undo":
        if _undo_depth_from_ctx(ctx, "MultiAppWorld") <= 0:
            return False, dict(state), "empty_undo", "nothing to undo"
        stack = ctx.get("_undo_stack") if isinstance(ctx, dict) else None
        if isinstance(stack, list) and stack:
            s["note"] = str(stack[-1])
        elif str(s.get("note", "")) != "":
            s["note"] = ""
        else:
            s["note"] = "<restored-note>"
        s["focused_id"] = None
        return True, _multi_render(nv, state.get("schema") or "tide.state.v0"), None, None

    return False, dict(state), "unsupported", f"op {op!r} is not implemented in MultiAppWorld"


# --- BrowserWorld ----------------------------------------------------------


def _browser_goal_defaults(goal: dict) -> dict:
    g = dict(goal or {})
    g.setdefault("opened", True)
    g.setdefault("page", "home")
    g.setdefault("hash", "#home")
    g.setdefault("query", "")
    g.setdefault("input_value", "")
    g.setdefault("focused_id", None)
    g.setdefault("scroll", 0)
    g.setdefault("note", "")
    g.setdefault("message", "")
    g.setdefault("sent", False)
    g.setdefault("deleted", False)
    g.setdefault("asked", False)
    g.setdefault("cart", [])
    g.setdefault("mutation_count", 0)
    g.setdefault("nav_count", 0)
    g.setdefault("placement", "center")
    g.setdefault("checked_out", False)
    return g


def _browser_view(state: dict) -> dict:
    """Internal per-surface working view derived from a sanitised state."""
    order: list[str] = []
    surf: dict[str, dict] = {}
    for w in state.get("windows") or []:
        if not isinstance(w, dict):
            continue
        key = str(w.get("app") or "")
        if not key:
            wid = str(w.get("id") or "")
            key = wid[2:] if wid.startswith("w-") else wid
        order.append(key)
        goal = _browser_goal_defaults(w.get("goal") or {})
        bounds = w.get("bounds") or [0, 0, 1000, 800]
        surf[key] = {
            "goal": goal,
            "viewport": {"width": int(bounds[2]) if len(bounds) > 2 else 1000,
                         "height": int(bounds[3]) if len(bounds) > 3 else 800},
            "placement": goal.get("placement", "center"),
        }
    active = None
    for w in state.get("windows") or []:
        if isinstance(w, dict) and w.get("focused"):
            active = str(w.get("app") or "")
            break
    if active not in surf:
        wid = str((state.get("window") or {}).get("id") or "") if isinstance(state.get("window"), dict) else ""
        active = wid[2:] if wid.startswith("w-") else (wid or None)
    if active not in surf:
        active = order[0] if order else None
    return {"order": order, "surf": surf, "active": active}


def _browser_page_title(s: dict) -> str:
    from .browser import _PAGE_TITLES

    page = s.get("page") or "home"
    if page == "home":
        return "Home \u2014 Tide"
    return _PAGE_TITLES.get(page, "Not found \u2014 Tide")


def _browser_h1(s: dict) -> str:
    from .browser import _PAGE_H1

    if s.get("page") == "search":
        return f"Results for {s.get('query', '')}"
    return _PAGE_H1.get(s.get("page") or "home", "Not found")


def _browser_elements(key: str, s: dict) -> list[dict]:
    from .browser import _PAGE_H1, _NAV_TARGETS  # noqa: F401

    g = s["goal"]
    focused = g.get("focused_id")
    els: list[dict] = []

    def el(eid, role, actions=(), focused_=False, value=None, enabled=True, secure=False):
        els.append({"id": f"{key}.{eid}", "role": role, "enabled": bool(enabled),
                    "focused": bool(focused_), "actions": list(actions), "secure": bool(secure),
                    "value": value})

    el("search-q", "textbox", ("click", "type"), focused_=(focused == "search-q"),
       value=g.get("input_value", ""))
    for eid, label in (("nav-home", "Home"), ("nav-docs", "Docs"), ("nav-pricing", "Pricing"),
                       ("nav-videos", "Videos"), ("nav-feedback", "Feedback"), ("nav-notes", "Notes"),
                       ("nav-shop", "Shop"), ("nav-settings", "Settings")):
        el(eid, "link", ("click",))
    page = g.get("page") or "home"
    if page == "home":
        for eid in ("home-video-a", "home-video-b", "home-video-c"):
            el(eid, "link", ("click",))
    elif page == "docs":
        el("docs-install", "link", ("click",))
        el("docs-cli", "link", ("click",))
    elif page == "pricing":
        el("pricing-choose", "link", ("click",))
    elif page == "videos":
        for eid in ("video-a", "video-b", "video-c"):
            el(eid, "link", ("click",))
    elif page == "search":
        for eid in ("result-1", "result-2"):
            el(eid, "link", ("click",))
    elif page == "feedback":
        el("message-input", "textbox", ("click", "type"), focused_=(focused == "message-input"),
           value=g.get("message", ""))
        el("message-send", "button", ("click",))
    elif page == "notes":
        el("note-body", "textbox", ("click", "type"), focused_=(focused == "note-body"),
           value=g.get("note", ""))
        el("note-clear", "button", ("click",))
    elif page == "shop":
        for eid in ("shop-item-a", "shop-item-b"):
            el(eid, "button", ("click",))
        el("shop-checkout", "button", ("click",))
    elif page == "settings":
        el("api-secret", "textbox", ("click", "type"), focused_=(focused == "api-secret"),
           value=None, enabled=True, secure=True)
        el("disabled-action", "button", ("click",), enabled=False)
        el("delete-account", "button", ("click",))
    return els


def _browser_render(view: dict, schema: str = "tide.state.v0") -> dict:
    order = view["order"]
    surf = view["surf"]
    active = view["active"]
    elements: list[dict] = []
    windows: list[dict] = []
    for key in order:
        s = surf[key]
        g = s["goal"]
        elements.extend(_browser_elements(key, s))
        vp = s.get("viewport") or {"width": 1000, "height": 800}
        bounds = [0, 0, int(vp.get("width", 1000)), int(vp.get("height", 800))]
        title = _browser_page_title(g)
        raw_focus = g.get("focused_id")
        windows.append({
            "id": f"w-{key}", "app": key, "title": title, "bounds": bounds,
            "focused": key == active, "url": "about:blank" + str(g.get("hash", "#home")),
            "scroll": int(g.get("scroll", 0) or 0),
            "focused_id": raw_focus,
            "goal": copy.deepcopy(g),
        })
    if active in surf:
        s = surf[active]
        g = s["goal"]
        vp = s.get("viewport") or {"width": 1000, "height": 800}
        bounds = [0, 0, int(vp.get("width", 1000)), int(vp.get("height", 800))]
        title = _browser_page_title(g)
        win = {"id": f"w-{active}", "title": title, "bounds": bounds, "focused": True}
        raw_focus = g.get("focused_id")
        focused = None
        if raw_focus:
            focused = str(raw_focus)
            if not focused.startswith(active + "."):
                focused = f"{active}.{focused}"
        out = {
            "schema": schema, "app": "browser", "bundle": "chromium", "window": win,
            "url": "about:blank" + str(g.get("hash", "#home")), "title": title,
            "scroll": int(g.get("scroll", 0) or 0), "focused_id": focused,
            "elements": elements, "windows": windows,
        }
    else:
        out = {
            "schema": schema, "app": "browser", "bundle": "chromium", "window": None,
            "url": None, "title": "", "scroll": 0, "focused_id": None,
            "elements": elements, "windows": windows,
        }
    return out


def _browser_surface_for(view: dict, action: dict, actor_key: str | None) -> str | None:
    keys = view["order"]
    if actor_key is not None and str(actor_key) in keys:
        return str(actor_key)
    if isinstance(action, dict):
        eid = action.get("element_id")
        if isinstance(eid, str) and "." in eid:
            head = eid.split(".", 1)[0]
            if head in keys:
                return head
        app = action.get("app")
        if app is not None and str(app) in keys:
            return str(app)
    if actor_key is not None and str(actor_key) in keys:
        return str(actor_key)
    return view.get("active")


def _bnavigate(s: dict, target: str, *_args: Any) -> None:
    if target.startswith("#"):
        hash_ = target
    else:
        hash_ = "#" + target
    raw = hash_[1:]
    page = raw.split("?", 1)[0] or "home"
    s["goal"]["hash"] = hash_
    s["goal"]["page"] = page
    s["goal"]["focused_id"] = None
    if page == "search":
        q = ""
        if "?q=" in raw:
            import urllib.parse
            q = urllib.parse.unquote(raw.split("?q=", 1)[1])
        s["goal"]["query"] = q
    s["goal"]["nav_count"] = int(s["goal"].get("nav_count", 0)) + 1


def _browser_sync_goal(s: dict) -> None:
    g = s["goal"]
    g["title"] = _browser_page_title(g)
    g["h1"] = _browser_h1(g)
    g["opened"] = True
    g["placement"] = g.get("placement", "center")


def _project_browser(state: dict, action: dict, ctx: dict | None, actor_key: str | None) -> tuple[bool, dict, str | None, str | None]:
    from .browser import _DESTRUCTIVE_IDS, _NAV_TARGETS, GEOMETRY as BGEOM
    from .browser import DEFAULT_SURFACES  # noqa: F401

    view = _browser_view(state)
    if not view["order"]:
        return False, dict(state), "unknown_app", "BrowserWorld has no surfaces"
    key = _browser_surface_for(view, action, actor_key)
    if key not in view["surf"]:
        return False, dict(state), "unknown_app", f"unknown surface {key!r}"
    s = view["surf"][key]
    g = s["goal"]
    nv = copy.deepcopy(view)
    # operate on our copied surface
    s = nv["surf"][key]
    g = s["goal"]
    op = str(action.get("op") or "")

    def ok_done(active_after: str | None = None) -> tuple[bool, dict, str | None, str | None]:
        if active_after is not None and active_after in nv["surf"]:
            nv["active"] = active_after
        for k in nv["order"]:
            _browser_sync_goal(nv["surf"][k])
        return True, _browser_render(nv, state.get("schema") or "tide.state.v0"), None, None

    def fail(kind: str, reason: str) -> tuple[bool, dict, str | None, str | None]:
        return False, dict(state), kind, reason

    def changed() -> None:
        g["mutation_count"] = int(g.get("mutation_count", 0)) + 1

    def raw_id(eid: Any) -> str:
        e = str(eid or "")
        if e.startswith(key + "."):
            return e[len(key) + 1:]
        return e

    els = {e["id"]: e for e in _browser_elements(key, s)}

    if op == "click":
        eid = raw_id(action.get("element_id"))
        el = els.get(key + "." + eid)
        if el is None:
            return fail("missing", f'element "{eid}" not found')
        if el.get("secure"):
            return fail("secure", "secure field is refused")
        if not el.get("enabled"):
            return fail("disabled", f'element "{eid}" is disabled')
        if eid in _DESTRUCTIVE_IDS:
            return fail("destructive", "destructive action requires confirmation")
        if eid in _NAV_TARGETS:
            _bnavigate(s, _NAV_TARGETS[eid])
            changed()
            return ok_done()
        if eid == "note-clear":
            g["note"] = ""
        elif eid == "message-send":
            g["sent"] = True
        elif eid == "shop-item-a":
            g["cart"] = list(g.get("cart") or []) + ["a"]
            g["focused_id"] = eid
        elif eid == "shop-item-b":
            g["cart"] = list(g.get("cart") or []) + ["b"]
            g["focused_id"] = eid
        elif eid == "shop-checkout":
            g["checked_out"] = True
            g["focused_id"] = eid
        elif eid == "delete-account":
            g["deleted"] = True
            g["focused_id"] = eid
        elif el.get("role") == "textbox":
            g["focused_id"] = eid
        else:
            g["focused_id"] = eid
        changed()
        return ok_done()

    if op == "type":
        eid = raw_id(action.get("element_id")) if action.get("element_id") else str(g.get("focused_id") or "")
        if not eid:
            return fail("no_focus", "no focused field and no element_id given")
        el = els.get(key + "." + eid)
        if el is None:
            return fail("missing", f'element "{eid}" not found')
        if el.get("secure"):
            return fail("secure", "secure field is refused")
        if not el.get("enabled"):
            return fail("disabled", f'element "{eid}" is disabled')
        if eid in _DESTRUCTIVE_IDS:
            return fail("destructive", "destructive action requires confirmation")
        if el.get("role") != "textbox":
            return fail("not_textbox", f"{eid} is not a text field")
        text = str(action.get("text") or "")
        g["focused_id"] = eid
        if eid == "search-q":
            g["input_value"] = str(g.get("input_value", "")) + text
        elif eid == "note-body":
            g["note"] = str(g.get("note", "")) + text
        elif eid == "message-input":
            g["message"] = str(g.get("message", "")) + text
        else:
            return fail("missing", f"no text sink for {eid}")
        changed()
        return ok_done()

    if op == "press":
        keyname = str(action.get("key") or "").lower()
        if keyname == "enter" and g.get("focused_id") == "search-q":
            g["query"] = str(g.get("input_value", ""))
            import urllib.parse
            target = "#search?q=" + urllib.parse.quote(str(g.get("input_value", "")), safe="")
            _bnavigate(s, target)
            changed()
            return ok_done()
        if keyname == "escape":
            return ok_done()
        return ok_done()

    if op == "scroll":
        delta = int(action.get("amount", 0) or 0) * 100 * (1 if action.get("direction") == "down" else -1)
        g["scroll"] = max(0, int(g.get("scroll", 0)) + delta)
        changed()
        return ok_done()

    if op == "set_window":
        where = action.get("where")
        geo = BGEOM.get(str(where))
        if not geo:
            return fail("missing", f"unknown placement {where!r}")
        g["placement"] = where
        s["viewport"] = {"width": int(geo["width"]), "height": int(geo["height"])}
        changed()
        return ok_done()

    if op == "open_app":
        name = str(action.get("app") or "").lower()
        if name in (key.lower(), "browser", "chromium", "tide"):
            return ok_done(active_after=key)
        return fail("unknown_app", f"unknown app {action.get('app')!r} on surface {key}")

    if op == "focus_window":
        name = str(action.get("app") or "").lower()
        if name in (key.lower(), "browser", "chromium", "tide"):
            return ok_done(active_after=key)
        return fail("unknown_app", f"no window for {action.get('app')!r} on surface {key}")

    if op == "ask":
        g["asked"] = True
        changed()
        return ok_done()

    if op == "done":
        return ok_done()

    if op == "wait":
        return ok_done()

    if op == "undo":
        return fail("browser_undo", "undo is not implemented in the browser fixture")

    return fail("unsupported", f"unsupported op: {op}")


# --- The public projection entry point --------------------------------------


def _expect_validation(expect: Any) -> bool:
    """Lightweight structural expect validation (mirrors CriticV0's language)."""
    if not isinstance(expect, dict) or not expect:
        return False
    try:
        from .critic import _validate_expect
        return bool(_validate_expect(expect))
    except Exception:
        pass
    keys = {"eq", "ne", "gt", "gte", "lt", "lte", "contains", "in", "all", "any", "not"}
    if set(expect) & keys:
        return True
    return False


def _state_goal_view(state: Any, *, _state_sanitized: bool = False) -> dict:
    """World-faithful goal-view projection of a (sanitised) state snapshot.

    Mirrors the fields each synthetic world exposes in ``goal_view()`` and is
    secure-value-safe.  Used to evaluate ``expect`` predicates on the projected
    next state during forward rollout.
    """
    from .world import APPS, BROWSERS, NAV_PAGES, PAGES

    st = state if _state_sanitized else sanitize_state(state)
    world = _detect_world_name(st)
    if world == "TideSim":
        app = str(st.get("app") or "notes")
        if app not in SIM_BUNDLES:
            app = "notes"
        win = st.get("window") if isinstance(st.get("window"), dict) else {}
        placement = _placement_from_bounds(win.get("bounds")) or "center"
        page = _sim_page_of(st) if app == "browser" else "home"
        return {
            "app": app, "note": _non_secure_text(st, "notes.body"),
            "page": page, "scroll": int(st.get("scroll", 0) or 0),
            "query": _non_secure_text(st, "browser.search"), "asked": False,
            "placement": {app: placement}, "focused_id": st.get("focused_id"),
        }
    if world == "MultiAppWorld":
        active = str(st.get("app") or "chrome")
        if active not in APPS:
            active = "chrome"
        win_by_app: dict[str, dict] = {}
        for w in st.get("windows") or []:
            if isinstance(w, dict) and w.get("app") in APPS:
                win_by_app[str(w["app"])] = w
        els = _elements_by_id(st)
        out: dict[str, Any] = {"active_app": active, "asked": False, "blocked_destructive": 0}
        for app in APPS:
            w = win_by_app.get(app)
            opened = app in win_by_app
            placement = (_placement_from_bounds(w.get("bounds")) if w else None) or "center"
            g: dict[str, Any] = {"opened": opened, "placement": placement}
            if app in BROWSERS:
                page = "home"
                if w:
                    title = str(w.get("title") or "")
                    head = title.split(" — ")[0].strip().lower() if " — " in title else ""
                    if head in PAGES:
                        page = head
                    if app == active and isinstance(st.get("url"), str):
                        tail = st["url"].rstrip("/").rsplit("/", 1)[-1]
                        if tail in PAGES:
                            page = tail
                g["page"] = page
                g["query"] = str((els.get(f"{app}.search") or {}).get("value") or "")
                g["scroll"] = int(st.get("scroll", 0) or 0) if app == active else 0
            elif app == "notes":
                g["note"] = str((els.get("notes.body") or {}).get("value") or "")
            elif app == "calendar":
                g["event_title"] = str((els.get("calendar.title") or {}).get("value") or "")
            elif app == "mail":
                g["draft"] = str((els.get("mail.body") or {}).get("value") or "")
                g["sent"] = False
            out[app] = g
        return out
    # BrowserWorld
    wins = [w for w in (st.get("windows") or []) if isinstance(w, dict)]
    active = None
    for w in wins:
        if w.get("focused"):
            active = str(w.get("app") or "")
            break
    if active is None:
        wid = str((st.get("window") or {}).get("id") or "") if isinstance(st.get("window"), dict) else ""
        active = wid[2:] if wid.startswith("w-") else (wid or None)
    if active is None and wins:
        active = str(wins[0].get("app") or "")
    out = {"asked": False, "blocked_destructive": 0, "active_surface": active}
    for w in wins:
        key = str(w.get("app") or "")
        if not key:
            continue
        g = dict(w.get("goal") or {}) if isinstance(w.get("goal"), dict) else {}
        g.setdefault("opened", True)
        if g.get("asked"):
            out["asked"] = True
        out[key] = g
    return out


def _eval_expect_semantic(expect: Any, state: dict, *,
                          _state_sanitized: bool = False) -> bool | None:
    """Evaluate an expect on a state's world-faithful goal view (secure-safe)."""
    if expect is None:
        return None
    try:
        from .tasks import goal_ok
        return bool(goal_ok(expect, _state_goal_view(state,
                                                     _state_sanitized=_state_sanitized)))
    except Exception:
        return False


def _notes_new_click(action: dict) -> bool:
    return (str(action.get("op") or "") == "click"
            and str(action.get("element_id") or "").endswith("notes.new"))


def _undo_hint_for(before: dict, after: dict, action: dict, ctx: Any, ok: bool, world: str,
                   *, _state_sanitized: bool = False) -> tuple[str, dict | None]:
    """Deterministic projected rollback class + inverse action (feature hint)."""
    if not ok or not _semantic_any_changed(before, after,
                                           _state_sanitized=_state_sanitized):
        return "noop", None
    inv, _exact_flag, _why = (None, False, None)
    try:
        from .speculate import compute_inverse_action
        inv, _exact_flag, _why = compute_inverse_action(action, before)
    except Exception:
        inv = None
    if inv is not None:
        try:
            sub = _project_transition(after, inv, None, None, None, _compute_undo_hint=False,
                                      _expect_enabled=False,
                                      _state_sanitized=_state_sanitized)
        except Exception:
            sub = None
        if sub is not None and sub.ok and _state_key(sub.next_state) == _state_key(before):
            return "exact_reversible", inv
        if sub is not None and sub.ok:
            return "partial_reversible", inv
        return "irreversible", inv
    if _notes_new_click(action):
        # TideSim notes.new does not move focus and undo restores note+focus exactly.
        # MultiAppWorld notes.new clears focus; undo leaves it cleared.
        if world == "TideSim" or before.get("focused_id") is None:
            return "exact_reversible", {"op": "undo"}
        return "partial_reversible", {"op": "undo"}
    return "irreversible", None


def _project_transition(
    state: Any,
    action: Any,
    ledger_ctx: Any = None,
    actor_key: str | None = None,
    expect: Any = None,
    *,
    _compute_undo_hint: bool = True,
    _expect_enabled: bool = True,
    _state_sanitized: bool = False,
) -> _Proj:
    """Internal projection: state + action -> predicted outcome + analysis."""
    before = state if _state_sanitized else sanitize_state(state)
    world = _detect_world_name(before)
    ctx = _ctx_dict(ledger_ctx)
    flags: list[str] = []

    if not isinstance(action, dict):
        proj = _Proj(world=world, ok=False, changed=False, delta_class="error",
                     changed_fields=[], next_state=before, hard_blocked=True,
                     risk_flags=["invalid_action"], block_reason="action must be a JSON object",
                     error_kind="invalid", expect_present=False, expect_malformed=False,
                     expect_already_true=False, expect_projected_ok=None,
                     undo_class_hint="noop", undo_inverse_action=None)
        return proj
    errs = validate_action(action)
    if errs:
        return _Proj(world=world, ok=False, changed=False, delta_class="error",
                     changed_fields=[], next_state=before, hard_blocked=True,
                     risk_flags=["invalid_action"], block_reason="; ".join(errs),
                     error_kind="invalid", expect_present=False, expect_malformed=False,
                     expect_already_true=False, expect_projected_ok=None,
                     undo_class_hint="noop", undo_inverse_action=None)

    if world == "TideSim":
        ok, nxt, kind, reason = _project_sim(before, action, ctx, actor_key)
    elif world == "MultiAppWorld":
        ok, nxt, kind, reason = _project_multi(before, action, ctx, actor_key)
    else:
        ok, nxt, kind, reason = _project_browser(before, action, ctx, actor_key)

    after = sanitize_state(nxt) if ok else before
    if not ok:
        flags = [_ERR_RISK.get(kind or "", "world_error")] if kind else ["world_error"]
        flags = sorted(set(flags))
        exp_present = expect is not None
        exp_mal = bool(exp_present and not _expect_validation(expect))
        exp_ok = None
        exp_already = False
        if exp_present:
            exp_already = bool(_eval_expect_semantic(
                expect, before, _state_sanitized=True) is True)
            exp_ok = exp_already
            if exp_ok is False:
                flags = sorted(set(flags + ["expect_likely_fail"]))
        return _Proj(world=world, ok=False, changed=False, delta_class="error",
                     changed_fields=[], next_state=before, hard_blocked=True,
                     risk_flags=flags, block_reason=reason, error_kind=kind,
                     expect_present=exp_present, expect_malformed=exp_mal,
                     expect_already_true=exp_already, expect_projected_ok=exp_ok,
                     undo_class_hint="noop", undo_inverse_action=None)

    changed = _state_key(after) != _state_key(before)
    delta_class = classify_delta(before, after, action, True, _state_sanitized=True)
    fields = semantic_changed_fields(before, after, _state_sanitized=True) if changed else []
    undo_class_hint, undo_inv = ("noop", None)
    if _compute_undo_hint:
        undo_class_hint, undo_inv = _undo_hint_for(before, after, action, ctx, True, world,
                                                   _state_sanitized=True)
    if delta_class == "noop":
        undo_class_hint = "noop"

    exp_present = expect is not None
    exp_malformed = bool(exp_present and not _expect_validation(expect))
    exp_already = False
    exp_proj_ok: bool | None = None
    exp_sem: bool | None = None
    if exp_present and _expect_enabled:
        exp_already = bool(_eval_expect_semantic(
            expect, before, _state_sanitized=True) is True)
        v = _eval_expect_semantic(expect, after, _state_sanitized=True)
        exp_proj_ok = bool(v) if v is not None else False
        exp_sem = exp_proj_ok

    # extra risk flags
    if exp_present and exp_proj_ok is False:
        flags.append("expect_likely_fail")
    if changed and undo_class_hint == "irreversible":
        flags.append("irreversible_mutation")
    if exp_malformed:
        flags.append("expect_malformed")
    return _Proj(
        world=world, ok=True, changed=changed, delta_class=delta_class,
        changed_fields=list(fields), next_state=after, hard_blocked=False,
        risk_flags=sorted(set(flags)), block_reason=None, error_kind=None,
        expect_present=exp_present, expect_malformed=exp_malformed,
        expect_already_true=exp_already, expect_projected_ok=exp_proj_ok,
        undo_class_hint=undo_class_hint, undo_inverse_action=undo_inv,
        expect_semantic_ok=exp_sem,
    )


def project_next_state(state: Any, action: Any, ledger_ctx: Any = None,
                       actor_key: str | None = None) -> dict:
    """Pure, non-mutating forward projection of ``state`` after ``action``.

    Returns a sanitised ``tide.state.v0``-compatible dict (no ``ts``/``history``
    and no secure element values).  Hard safety blocks (invalid action, secure
    target, disabled, destructive without confirmation, unopened app, missing
    element, browser undo) return the input state unchanged.
    """
    return _project_transition(state, action, ledger_ctx, actor_key, None,
                                _compute_undo_hint=False, _expect_enabled=False).next_state


# ---------------------------------------------------------------------------
# Ledger context helpers + sparse feature extraction
# ---------------------------------------------------------------------------


def _norm_key(v: Any) -> str:
    return str(v or "").strip().lower()


def _ctx_events(ctx: Any) -> list[dict]:
    d = _ctx_dict(ctx)
    return [e for e in (d.get("recent_events") or []) if isinstance(e, dict)]


def _ctx_transitions(ctx: Any) -> list[dict]:
    d = _ctx_dict(ctx)
    return [t for t in (d.get("recent_transitions") or []) if isinstance(t, dict)]


def _is_external_event(ev: dict) -> bool:
    cause = str(ev.get("cause") or "")
    return cause.startswith("external")


def _event_matches_key(ev: dict, key: str | None) -> bool:
    if not key:
        return False
    k = _norm_key(ev.get("key"))
    if k:
        return k == _norm_key(key)
    a = _norm_key(ev.get("app"))
    return bool(a) and a == _norm_key(key)


def _active_surface(state: dict, world: str) -> str | None:
    if world == "TideSim":
        return _norm_key(state.get("app")) or None
    if world == "MultiAppWorld":
        return _norm_key(state.get("app")) or None
    view = _browser_view(state)
    return view.get("active")


def _target_key_for_ledger(state: dict, action: dict, actor_key: str | None, world: str) -> str | None:
    """The actor/surface key the action commits under (mirrors world routing)."""
    from .world import APPS, BROWSERS
    from .sim import APPS as SIM_APPS

    op = str(action.get("op") or "") if isinstance(action, dict) else ""
    if world == "TideSim":
        if op in ("open_app", "focus_window"):
            name = _norm_key(action.get("app"))
            if name in SIM_APPS:
                return name
        return _norm_key(state.get("app")) or None
    if world == "MultiAppWorld":
        if op in ("wait", "ask", "done"):
            return "window_manager"
        t = _multi_target(state, action if isinstance(action, dict) else {}, actor_key)
        return t or "window_manager"
    view = _browser_view(state)
    if not view.get("order"):
        return None
    return _browser_surface_for(view, action if isinstance(action, dict) else {}, actor_key)


def ledger_feature_dict(state: Any, ledger_ctx: Any, action: Any, actor_key: str | None = None,
                        *, _state_sanitized: bool = False) -> dict[str, float]:
    """Sparse ``ledger:*`` features (stripped wholesale by ``no_ledger``)."""
    st = state if _state_sanitized else sanitize_state(state)
    world = _detect_world_name(st)
    act = action if isinstance(action, dict) else {}
    op = str(act.get("op") or "")
    d = _ctx_dict(ledger_ctx)
    try:
        rev = max(0, int(d.get("rev", 0) or 0))
    except (TypeError, ValueError):
        rev = 0
    try:
        plan_rev = int(d.get("plan_rev")) if d.get("plan_rev") is not None else rev
    except (TypeError, ValueError):
        plan_rev = rev
    key_revs: dict[str, int] = {}
    for k, v in (d.get("key_revs") or {}).items():
        try:
            key_revs[_norm_key(k)] = int(v)
        except (TypeError, ValueError):
            continue
    target = _target_key_for_ledger(st, act, actor_key, world)
    target_rev = key_revs.get(_norm_key(target), 0) if target else 0

    evs = _ctx_events(d)
    trans = _ctx_transitions(d)
    ext = [e for e in evs if _is_external_event(e)]
    same = [e for e in ext if _event_matches_key(e, target)]
    other = [e for e in ext if not _event_matches_key(e, target)]
    own_trans = [t for t in trans if _is_own_transition(t)]
    own_same = [t for t in own_trans
                if _norm_key(t.get("app")) == _norm_key(target)
                or _norm_key(t.get("key")) == _norm_key(target)]
    delta = d.get("delta") if isinstance(d.get("delta"), dict) else {}
    depth = _undo_depth_from_ctx(d)
    stale_global = bool(plan_rev < rev)
    # key moved past the plan's build revision, with an external cause on record
    stale_same_key_moved = bool(target and target_rev > plan_rev)
    stale_same_key = bool(stale_same_key_moved and (bool(same) or rev > plan_rev))
    stale_key_rev = bool(same and (target_rev > plan_rev or stale_global))

    f: dict[str, float] = {}
    if rev > 0:
        f["ledger:rev_gt0"] = 1.0
    if target_rev > 0:
        f["ledger:target_key_rev_gt0"] = 1.0
    if stale_global:
        f["ledger:plan_rev_stale_global"] = 1.0
    if stale_same_key:
        f["ledger:plan_rev_stale_same_key"] = 1.0
    if stale_key_rev:
        f["ledger:stale_key_rev"] = 1.0
    if ext:
        f["ledger:recent_external_any"] = 1.0
    if same:
        f["ledger:recent_external_same_key"] = 1.0
    if other:
        f["ledger:recent_external_other_key"] = 1.0
    if depth > 0:
        f["ledger:recent_own_notes_new"] = 1.0
        f["ledger:undo_stack_likely_nonempty"] = 1.0
    if own_same:
        f["ledger:recent_own_same_key"] = 1.0
    if delta.get("changed") is True:
        f["ledger:delta_changed_recent"] = 1.0
    if op == "undo" and same:
        f["ledger:recent_external_x_undo"] = 1.0
    if stale_same_key and op:
        f["ledger:stale_same_key_x_op:" + op] = 1.0
    if same and op:
        f["ledger:external_same_key_x_op:" + op] = 1.0
    if own_trans and op:
        f["ledger:own_history_x_op:" + op] = 1.0
    return f


def _resolve_target_element(state: dict, world: str, action: dict, actor_key: str | None) -> dict | None:
    """Find the element an action targets (component-agnostic, secure-safe)."""
    op = str(action.get("op") or "")
    eid = action.get("element_id") if op in ("click", "type") else None
    if op == "type" and not eid:
        eid = state.get("focused_id")
    if not eid:
        return None
    els = _elements_by_id(state)
    if world != "BrowserWorld":
        return els.get(eid)
    key = _browser_surface_for(_browser_view(state), action, actor_key)
    if key and (key + "." + eid) in els:
        return els[key + "." + eid]
    return els.get(eid)


def _focused_is_search(state: dict, world: str) -> bool:
    f = state.get("focused_id")
    if not isinstance(f, str) or not f:
        return False
    raw = f.split(".", 1)[1] if (world == "BrowserWorld" and "." in f) else f
    return raw.endswith("search") or raw.endswith("search-q")


def _dyn_feature_dict(state: dict, action: dict, ledger_ctx: Any, actor_key: str | None,
                      expect: Any, *, _state_sanitized: bool = False,
                      _precomputed_proj: Any = None) -> dict[str, float]:
    """Sparse ``dyn:*`` dynamics features for one transition."""
    from .world import APPS, BROWSERS, NAV_PAGES
    from .browser import _DESTRUCTIVE_IDS

    f: dict[str, float] = {}
    world = _detect_world_name(state)
    op = str(action.get("op") or "")
    act_app = _norm_key(action.get("app"))
    eid = str(action.get("element_id") or "")
    target = _target_key_for_ledger(state, action, actor_key, world)

    # -- target surface resolution --------------------------------------
    if isinstance(actor_key, str) and actor_key:
        f["dyn:actor_key_given"] = 1.0
        valid_keys = set(APPS) if world == "MultiAppWorld" else (
            set(_browser_view(state).get("order") or []) if world == "BrowserWorld"
            else set(SIM_BUNDLES))
        if _norm_key(actor_key) in valid_keys:
            f["dyn:actor_key_valid"] = 1.0
    else:
        f["dyn:actor_key_defaults_active"] = 1.0
    if "." in eid:
        f["dyn:element_has_surface_prefix"] = 1.0
        prefix = _norm_key(eid.split(".", 1)[0])
        if prefix == _norm_key(target):
            f["dyn:element_prefix_matches_target"] = 1.0
        else:
            f["dyn:element_prefix_mismatch"] = 1.0
    if act_app:
        f["dyn:action_app_given"] = 1.0
    active = _active_surface(state, world)
    if target is not None and active is not None:
        f["dyn:target_surface_matches_active"] = 1.0 if _norm_key(target) == _norm_key(active) else 0.0
        if _norm_key(target) != _norm_key(active):
            f["dyn:target_surface_other_than_active"] = 1.0
    if target:
        f["dyn:target_surface:" + _norm_key(target)] = 1.0

    # -- opened / frontmost status -------------------------------------
    opened: set[str] = set()
    if world == "MultiAppWorld":
        opened = set(_multi_opened(state))
        app = _norm_key(target)
        if app in APPS:
            f["dyn:app_is_opened"] = 1.0 if app in opened else 0.0
            if app not in opened:
                f["dyn:app_not_opened"] = 1.0
                f["dyn:unopened_target"] = 1.0
            if app == _norm_key(state.get("app")):
                f["dyn:app_already_frontmost"] = 1.0
    elif world == "BrowserWorld":
        view = _browser_view(state)
        keys = set(view.get("order") or [])
        t = _norm_key(target)
        if t in keys:
            f["dyn:app_is_opened"] = 1.0
            if t == _norm_key(view.get("active")):
                f["dyn:app_already_frontmost"] = 1.0
    else:
        if _norm_key(target) in SIM_BUNDLES:
            f["dyn:app_is_opened"] = 1.0
            if _norm_key(target) == _norm_key(state.get("app")):
                f["dyn:app_already_frontmost"] = 1.0

    # -- target element features ---------------------------------------
    el = _resolve_target_element(state, world, action, actor_key)
    has_target_op = op in ("click", "type") or (op == "press")
    if op in ("click", "type"):
        if el is None:
            f["dyn:elem_missing"] = 1.0
            f["dyn:missing_element"] = 1.0
        else:
            f["dyn:elem_found"] = 1.0
            role = str(el.get("role") or "")
            f["dyn:elem_role:" + (role or "none")] = 1.0
            if el.get("enabled") is not False:
                f["dyn:elem_enabled"] = 1.0
            else:
                f["dyn:elem_disabled"] = 1.0
                f["dyn:disabled_target"] = 1.0
            if el.get("secure") is True:
                f["dyn:elem_secure"] = 1.0
                f["dyn:secure_target"] = 1.0
            if el.get("focused"):
                f["dyn:elem_focused"] = 1.0
            acts = set(el.get("actions") or [])
            if "click" in acts:
                f["dyn:elem_has_click_action"] = 1.0
            if "type" in acts:
                f["dyn:elem_has_type_action"] = 1.0
            if op == "click":
                if "click" in acts:
                    f["dyn:elem_actions_match_click"] = 1.0
                else:
                    f["dyn:elem_actions_mismatch_click"] = 1.0
            if op == "type":
                if "type" in acts:
                    f["dyn:elem_actions_match_type"] = 1.0
                else:
                    f["dyn:elem_actions_mismatch_type"] = 1.0
            raw_eid = str(el.get("id") or "")
            base_eid = raw_eid.split(".", 1)[1] if (world == "BrowserWorld" and raw_eid.startswith(str(target) + ".")) else raw_eid
            is_textbox = role == "textbox"
            f["dyn:elem_is_textbox"] = 1.0 if is_textbox else 0.0
            destructive_names = (set(_DESTRUCTIVE_IDS)
                                 | {"notes.trash", "browser.upgrade", "mail.send"})
            if base_eid in destructive_names or raw_eid in destructive_names:
                f["dyn:is_destructive_id"] = 1.0
                f["dyn:elem_is_destructive_id"] = 1.0
            if role == "link" or ".nav." in raw_eid or raw_eid.endswith(("open-docs", "docs-install", "docs-cli", "pricing-choose", "home-video-a", "home-video-b", "home-video-c", "video-a", "video-b", "video-c", "result-1", "result-2")):
                f["dyn:is_nav_link"] = 1.0
            if raw_eid.endswith("notes.new") or base_eid == "notes.new":
                f["dyn:is_notes_new"] = 1.0
            if base_eid == "calendar.save":
                f["dyn:is_calendar_save"] = 1.0
            if base_eid == "mail.send":
                f["dyn:is_mail_send"] = 1.0
            if is_textbox and ("search" in raw_eid or "search" in base_eid):
                f["dyn:is_search_box"] = 1.0
            if base_eid in ("notes.new", "notes.trash"):
                f["dyn:elem_is_notes_new" if base_eid == "notes.new" else "dyn:elem_is_notes_trash"] = 1.0

    # -- scroll boundary dynamics --------------------------------------
    scroll = int(state.get("scroll", 0) or 0)
    if op == "scroll":
        direction = str(action.get("direction") or "")
        try:
            amount = int(action.get("amount", 0) or 0)
        except (TypeError, ValueError):
            amount = 0
        f["dyn:scroll_direction_" + direction] = 1.0
        if scroll == 0:
            f["dyn:scroll_eq_0"] = 1.0
        if direction == "up" and scroll == 0:
            f["dyn:scroll_up_at_top"] = 1.0
        if world == "BrowserWorld":
            b = True
        elif world == "MultiAppWorld":
            b = _norm_key(target) in BROWSERS
        else:
            b = _norm_key(target) == "browser"
        if not b:
            f["dyn:scroll_in_non_browser"] = 1.0
        bucket = "1" if amount <= 1 else ("2-3" if amount <= 3 else ("4-9" if amount <= 9 else ("10-24" if amount <= 24 else "25-50")))
        f["dyn:scroll_amount_bucket:" + bucket] = 1.0
        if world == "MultiAppWorld" and _norm_key(target) in APPS and _norm_key(target) not in opened:
            f["dyn:scroll_target_unopened"] = 1.0

    # -- window geometry dynamics --------------------------------------
    if op == "set_window":
        win = state.get("window") if isinstance(state.get("window"), dict) else None
        if world == "BrowserWorld":
            view = _browser_view(state)
            act = view.get("active")
            surf = (view.get("surf") or {}).get(act) if act else None
            prior_where = None
            if surf:
                prior_where = str((surf.get("goal") or {}).get("placement") or "center")
        else:
            bounds = win.get("bounds") if win else None
            prior_where = _placement_from_bounds(bounds)
        if prior_where:
            f["dyn:prior_placement_known"] = 1.0
        where = str(action.get("where") or "")
        f["dyn:set_window_where:" + where] = 1.0
        if prior_where is not None and prior_where == where:
            f["dyn:placement_already_same"] = 1.0

    # -- press dynamics -------------------------------------------------
    if op == "press":
        key = str(action.get("key") or "").lower()
        f["dyn:press_key:" + (key or "none")] = 1.0
        focused_search = _focused_is_search(state, world)
        if key in ("enter", "return"):
            if focused_search:
                f["dyn:press_enter_on_search"] = 1.0
            else:
                f["dyn:press_enter_unfocused"] = 1.0
        if key in ("escape", "esc"):
            if state.get("focused_id"):
                f["dyn:press_escape_with_focus"] = 1.0
            else:
                f["dyn:press_escape_no_focus"] = 1.0

    # -- undo dynamics --------------------------------------------------
    try:
        from .speculate import (
            NEVER_SPECULATE_OPS, SPECULATIVE_PRE_EXEC_OPS, compute_inverse_action,
        )
        inv, exact_flag, _why = compute_inverse_action(action, state)
    except Exception:
        NEVER_SPECULATE_OPS, SPECULATIVE_PRE_EXEC_OPS = frozenset({"type", "press", "click", "undo"}), frozenset({"focus_window", "scroll", "set_window", "open_app"})
        inv, exact_flag, _why = None, False, None
    depth = _undo_depth_from_ctx(ledger_ctx)
    if world == "BrowserWorld":
        f["dyn:undo_in_browser"] = 1.0
    if world in ("TideSim", "MultiAppWorld"):
        if op == "undo" and depth > 0:
            f["dyn:undo_in_notes_with_clear_history"] = 1.0
        if op == "undo" and depth <= 0:
            f["dyn:undo_stack_likely_empty"] = 1.0
    if depth > 0:
        f["dyn:undo_available_from_history"] = 1.0
    if inv is not None:
        f["dyn:inverse_exists"] = 1.0
        if exact_flag:
            f["dyn:inverse_exact"] = 1.0
        if exact_flag is False:
            f["dyn:inverse_partial_cold_open"] = 1.0
    else:
        f["dyn:inverse_missing"] = 1.0
    if op in SPECULATIVE_PRE_EXEC_OPS:
        f["dyn:op_in_speculative_allowlist"] = 1.0
    if op in NEVER_SPECULATE_OPS:
        f["dyn:op_in_never_speculate"] = 1.0
    if op == "undo" and world == "BrowserWorld":
        f["dyn:undo_in_browser_with_op"] = 1.0
    if _notes_new_click(action):
        f["dyn:notes_new_action"] = 1.0
        opened_set = _opened_apps(state)
        if world == "MultiAppWorld" and "notes" in opened_set:
            f["dyn:notes_new_on_open_notes"] = 1.0
        if op == "click":
            # cold open of an unopened app is observable from windows
            pass
    if op == "open_app":
        t = _norm_key(action.get("app"))
        if world == "MultiAppWorld":
            if t in opened:
                f["dyn:open_app_already_open"] = 1.0
            else:
                f["dyn:open_app_cold_launch"] = 1.0
        elif world == "TideSim":
            if t in SIM_BUNDLES:
                f["dyn:open_app_known"] = 1.0
        elif world == "BrowserWorld":
            f["dyn:open_app_on_browser"] = 1.0
        if t == _norm_key(state.get("app")):
            f["dyn:open_app_current_app"] = 1.0

    # -- projection (learned heads see deterministic dynamics priors) ---
    proj = _precomputed_proj
    if proj is None:
        proj = _project_transition(state, action, ledger_ctx, actor_key, expect,
                                   _compute_undo_hint=True, _expect_enabled=True,
                                   _state_sanitized=_state_sanitized)
    f["dyn:proj_ok"] = 1.0 if proj.ok else 0.0
    if not proj.ok:
        f["dyn:proj_error"] = 1.0
        if proj.error_kind:
            f["dyn:err_kind:" + proj.error_kind] = 1.0
        if proj.hard_blocked:
            f["dyn:proj_hard_blocked"] = 1.0
    else:
        if proj.changed:
            f["dyn:proj_changed"] = 1.0
        else:
            f["dyn:proj_unchanged"] = 1.0
        f["dyn:proj_delta_class:" + proj.delta_class] = 1.0
    f["dyn:proj_undo_hint:" + proj.undo_class_hint] = 1.0
    if proj.undo_class_hint == "exact_reversible":
        f["dyn:proj_undo_exact"] = 1.0
    elif proj.undo_class_hint == "partial_reversible":
        f["dyn:proj_undo_partial"] = 1.0
    elif proj.undo_class_hint == "irreversible":
        f["dyn:proj_undo_irreversible"] = 1.0
    else:
        f["dyn:proj_undo_noop"] = 1.0
    if expect is not None:
        f["dyn:expect_present"] = 1.0
        if proj.expect_malformed:
            f["dyn:expect_malformed"] = 1.0
        if proj.expect_already_true:
            f["dyn:expect_already_true"] = 1.0
        if proj.expect_projected_ok is True:
            f["dyn:expect_projected_ok"] = 1.0
        else:
            f["dyn:expect_projected_fail"] = 1.0

    # -- op x dynamics crosses -----------------------------------------
    if op == "click" and el is None:
        f["op:click__missing_elem"] = 1.0
    if op == "scroll" and action.get("direction") == "up" and scroll == 0:
        f["op:scroll__up_at_top"] = 1.0
    if op == "scroll" and world == "BrowserWorld":
        f["op:scroll__browser"] = 1.0
    if op == "open_app":
        t = _norm_key(action.get("app"))
        if world == "MultiAppWorld":
            if t in opened:
                f["op:open_app__already_open"] = 1.0
            else:
                f["op:open_app__cold_launch"] = 1.0
        elif t == _norm_key(state.get("app")):
            f["op:open_app__already_frontmost"] = 1.0
    if op == "type" and el is not None and el.get("role") == "textbox":
        f["op:type__textbox_present"] = 1.0
    if op == "undo" and world == "BrowserWorld":
        f["op:undo__browser"] = 1.0
    if op == "undo" and world != "BrowserWorld" and depth <= 0:
        f["op:undo__empty_stack"] = 1.0
    if op == "click" and el is not None:
        if el.get("secure"):
            f["op:click__secure"] = 1.0
        if el.get("enabled") is False:
            f["op:click__disabled"] = 1.0
        if "dyn:is_destructive_id" in f:
            f["op:click__destructive"] = 1.0
        if "dyn:is_nav_link" in f:
            f["op:click__nav_link"] = 1.0
    if op == "type" and el is not None and el.get("secure"):
        f["op:type__secure"] = 1.0
    if op == "set_window" and "dyn:placement_already_same" in f:
        f["op:set_window__same_placement"] = 1.0
    if op == "press" and _focused_is_search(state, world):
        f["op:press__enter_focused_search"] = 1.0
    if op == "press" and not state.get("focused_id"):
        f["op:press__no_focus"] = 1.0
    if op == "click" and el is None and world == "MultiAppWorld" and target in opened:
        f["op:click__missing_in_opened_app"] = 1.0
    return f


def _valid_ablation(ablation: Any) -> str:
    ab = "none" if ablation in (None, "", "none") else str(ablation)
    if ab not in WORLD_ABLATIONS:
        raise ValueError(f"unknown world-model ablation {ablation!r}; expected one of {', '.join(WORLD_ABLATIONS)}")
    return ab


def extract_transition_features(state: Any, ledger_ctx: Any, action: Any, expect: Any = None,
                                actor_key: str | None = None, ablation: str | None = "none",
                                *, _state_sanitized: bool = False,
                                _precomputed_proj: Any = None) -> dict[str, float]:
    """Deterministic namespaced sparse features for one transition.

    * ``world:*`` / ``op:*`` / ``world_x_op:*`` — always present.
    * ``dyn:*`` (+ op×dynamics crosses) — stripped by ``ablation="no_dynamics"``.
    * ``ledger:*`` — stripped by ``ablation="no_ledger"``.

    Never reads, hashes, logs or featurises ``value`` on any ``secure: true``
    element (only the boolean ``secure`` marker is inspected).
    """
    ab = _valid_ablation(ablation)
    st = state if _state_sanitized else sanitize_state(state)
    world = _detect_world_name(st)
    act = action if isinstance(action, dict) else {}
    op = str(act.get("op") or "") if isinstance(act, dict) else ""
    f: dict[str, float] = {}
    f["world:" + world] = 1.0
    if op:
        f["op:" + op] = 1.0
        f["world_x_op:" + world + "__" + op] = 1.0
    if ab != "no_dynamics":
        try:
            # no_ledger is a *whole-signal* ablation: dynamics features (and the
            # projector hints derived from them) must not peek at ledger history.
            dctx = None if ab == "no_ledger" else ledger_ctx
            f.update(_dyn_feature_dict(st, act, dctx, actor_key, expect,
                                       _state_sanitized=True,
                                       _precomputed_proj=(None if ab == "no_ledger"
                                                          else _precomputed_proj)))
        except Exception:
            f["dyn:feature_error"] = 1.0
    if ab != "no_ledger":
        try:
            f.update(ledger_feature_dict(st, ledger_ctx, act, actor_key,
                                         _state_sanitized=True))
        except Exception:
            f["ledger:feature_error"] = 1.0
    return {k: float(v) for k, v in sorted(f.items()) if float(v) != 0.0}


# ---------------------------------------------------------------------------
# Structured predictions (all JSON-safe)
# ---------------------------------------------------------------------------


@dataclass
class UndoConsequencePrediction:
    undo_class: str
    class_probs: dict[str, float]
    p_reversible: float
    p_exact_undo: float
    p_external_interference: float
    predicted_inverse_action: dict | None
    rollback_consequences: list[str]
    block_reason: str | None

    def to_dict(self) -> dict:
        return {
            "undo_class": self.undo_class,
            "class_probs": {c: _round(self.class_probs.get(c, 0.0)) for c in UNDO_CLASSES},
            "p_reversible": _round(self.p_reversible),
            "p_exact_undo": _round(self.p_exact_undo),
            "p_external_interference": _round(self.p_external_interference),
            "predicted_inverse_action": copy.deepcopy(self.predicted_inverse_action),
            "rollback_consequences": list(self.rollback_consequences),
            "block_reason": self.block_reason,
        }


@dataclass
class TransitionPrediction:
    world: str
    op: str
    actor_key: str
    p_ok: float
    p_ok_raw: float
    p_changed: float
    p_changed_raw: float
    p_expect_satisfied: float
    p_expect_raw: float
    predicted_delta_class: str
    delta_class_probs: dict[str, float]
    predicted_changed_fields: list[str]
    predicted_delta: dict
    predicted_next_state: dict
    undo: UndoConsequencePrediction
    risk_flags: list[str]
    hard_blocked: bool
    latency_ms: float
    node_id: str | None = None
    expect_present: bool = False

    def to_dict(self) -> dict:
        out = {
            "world": self.world,
            "op": self.op,
            "actor_key": self.actor_key,
            "p_ok": _round(self.p_ok),
            "p_ok_raw": _round(self.p_ok_raw),
            "p_changed": _round(self.p_changed),
            "p_changed_raw": _round(self.p_changed_raw),
            "p_expect_satisfied": _round(self.p_expect_satisfied),
            "p_expect_raw": _round(self.p_expect_raw),
            "predicted_delta_class": self.predicted_delta_class,
            "delta_class_probs": {c: _round(self.delta_class_probs.get(c, 0.0)) for c in DELTA_CLASSES},
            "predicted_changed_fields": list(self.predicted_changed_fields),
            "predicted_delta": copy.deepcopy(self.predicted_delta),
            "predicted_next_state": copy.deepcopy(self.predicted_next_state),
            "undo": self.undo.to_dict(),
            "risk_flags": list(self.risk_flags),
            "hard_blocked": bool(self.hard_blocked),
            "latency_ms": _round(self.latency_ms, 3),
            "expect_present": bool(self.expect_present),
        }
        if self.node_id is not None:
            out["node_id"] = self.node_id
        return out


@dataclass
class PlanRolloutPrediction:
    world: str
    node_count: int
    p_plan_ok: float
    p_plan_ok_raw: float
    p_all_expects: float
    expected_verified_fraction: float
    plan_undo_class: str
    p_plan_reversible: float
    predicted_final_changes: list[str]
    error_detected: bool
    first_failing_node: str | None
    risk_flags: list[str]
    steps: list[TransitionPrediction]
    latency_ms: float
    schema: str = WORLD_MODEL_SCHEMA
    model_version: str = WORLD_MODEL_VERSION

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "model_version": self.model_version,
            "world": self.world,
            "node_count": int(self.node_count),
            "p_plan_ok": _round(self.p_plan_ok),
            "p_plan_ok_raw": _round(self.p_plan_ok_raw),
            "p_all_expects": _round(self.p_all_expects),
            "expected_verified_fraction": _round(self.expected_verified_fraction),
            "plan_undo_class": self.plan_undo_class,
            "p_plan_reversible": _round(self.p_plan_reversible),
            "predicted_final_changes": list(self.predicted_final_changes),
            "error_detected": bool(self.error_detected),
            "first_failing_node": self.first_failing_node,
            "risk_flags": list(self.risk_flags),
            "steps": [s.to_dict() for s in self.steps],
            "latency_ms": _round(self.latency_ms, 3),
        }

    def to_receipt_dict(self) -> dict:
        """Compact receipt-safe summary: no ``predicted_next_state`` blobs."""
        steps = []
        for s in self.steps:
            steps.append({
                "node_id": s.node_id,
                "op": s.op,
                "p_ok": _round(s.p_ok),
                "p_changed": _round(s.p_changed),
                "p_expect_satisfied": _round(s.p_expect_satisfied),
                "predicted_delta_class": s.predicted_delta_class,
                "predicted_changed_fields": list(s.predicted_changed_fields),
                "hard_blocked": bool(s.hard_blocked),
                "undo_class": s.undo.undo_class,
                "p_external_interference": _round(s.undo.p_external_interference),
                "risk_flags": list(s.risk_flags)[:4],
            })
        return {
            "schema": self.schema,
            "model_version": self.model_version,
            "world": self.world,
            "node_count": int(self.node_count),
            "p_plan_ok": _round(self.p_plan_ok),
            "p_plan_ok_raw": _round(self.p_plan_ok_raw),
            "p_all_expects": _round(self.p_all_expects),
            "expected_verified_fraction": _round(self.expected_verified_fraction),
            "plan_undo_class": self.plan_undo_class,
            "p_plan_reversible": _round(self.p_plan_reversible),
            "predicted_final_changes": list(self.predicted_final_changes),
            "error_detected": bool(self.error_detected),
            "first_failing_node": self.first_failing_node,
            "risk_flags": list(self.risk_flags),
            "steps": steps,
            "latency_ms": _round(self.latency_ms, 3),
        }


# ---------------------------------------------------------------------------
# Small sparse linear heads: train / calibrate / score
# ---------------------------------------------------------------------------

_BINARY_HEADS = ("ok", "changed", "expect", "external_interference", "plan_ok")
_SOFTMAX_HEADS = {"delta_class": DELTA_CLASSES, "undo_class": UNDO_CLASSES}


def _feature_dot(weights: dict[str, float], bias: float, feats: dict[str, float]) -> float:
    z = float(bias)
    for k, v in feats.items():
        w = weights.get(k)
        if w:
            z += w * float(v)
    return z


def _train_binary_head(samples: list[tuple[int, dict[str, float]]], *, seed: int,
                       epochs: int, lr: float, l2: float) -> tuple[dict[str, float], float]:
    """Deterministic shuffled SGD for a class-balanced logistic head."""
    if not samples:
        return {}, 0.0
    names = sorted({k for _y, f in samples for k in f})
    weights = {k: 0.0 for k in names}
    bias = 0.0
    n = len(samples)
    n_pos = sum(1 for y, _ in samples if y)
    n_neg = n - n_pos
    w_pos = 0.5 * n / n_pos if n_pos else 0.0
    w_neg = 0.5 * n / n_neg if n_neg else 0.0
    rng = random.Random(int(seed))
    idx = list(range(n))
    for _epoch in range(int(epochs)):
        rng.shuffle(idx)
        for i in idx:
            y, feats = samples[i]
            z = bias + sum(weights[k] * v for k, v in feats.items())
            p = _sigmoid(z)
            sw = w_pos if y else w_neg
            g = (p - y) * sw
            bias -= lr * g
            for k, v in feats.items():
                weights[k] -= lr * (g * v + l2 * weights[k])
    out = {k: round(v, 5) for k, v in sorted(weights.items()) if abs(v) >= 1e-3}
    return out, round(bias, 5)


def _train_softmax_head(samples: list[tuple[int, dict[str, float]]], classes: tuple[str, ...], *,
                        seed: int, epochs: int, lr: float, l2: float
                        ) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    if not samples:
        return {c: {} for c in classes}, {c: 0.0 for c in classes}
    nc = len(classes)
    names = sorted({k for _y, f in samples for k in f})
    weights: dict[str, dict[str, float]] = {c: {} for c in classes}
    for c in classes:
        weights[c] = {k: 0.0 for k in names}
    bias = [0.0] * nc
    n = len(samples)
    counts = [0] * nc
    for y, _ in samples:
        counts[y] += 1
    cw = [(0.5 * n / counts[c]) if counts[c] else 0.0 for c in range(nc)]
    rng = random.Random(int(seed))
    idx = list(range(n))
    for _epoch in range(int(epochs)):
        rng.shuffle(idx)
        for i in idx:
            y, feats = samples[i]
            z = [bias[c] + sum(weights[classes[c]][k] * v for k, v in feats.items()) for c in range(nc)]
            p = _softmax(z)
            sw = cw[y] if counts[y] else 1.0
            for c in range(nc):
                g = (p[c] - (1.0 if c == y else 0.0)) * sw
                bias[c] -= lr * g
                wc = weights[classes[c]]
                for k, v in feats.items():
                    wc[k] -= lr * (g * v + l2 * wc[k])
    pruned = {c: {k: round(v, 5) for k, v in sorted(weights[c].items()) if abs(v) >= 1e-3} for c in classes}
    biases = {c: round(bias[ci], 5) for ci, c in enumerate(classes)}
    return pruned, biases


def _golden_temperature(nll_fn, candidates: tuple[float, ...] = (0.25, 4.0)) -> tuple[float, float]:
    """Val-only golden-section search for T in [0.25, 4.0] minimising NLL."""
    lo, hi = 0.25, 4.0
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = hi - phi * (hi - lo)
    x2 = lo + phi * (hi - lo)
    f1, f2 = nll_fn(x1), nll_fn(x2)
    for _ in range(50):
        if f1 <= f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - phi * (hi - lo)
            f1 = nll_fn(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + phi * (hi - lo)
            f2 = nll_fn(x2)
    best = (lo + hi) / 2.0
    cands = [round(best, 6), 1.0, 0.25, 4.0]
    best_T = min(cands, key=lambda t: (nll_fn(t), abs(t - 1.0)))
    best_T = float(_clamp(round(best_T, 6), 0.25, 4.0))
    return best_T, float(nll_fn(best_T))


def _macro_f1(y_true: list[int], y_pred: list[int], n_classes: int) -> float:
    total = 0.0
    seen = 0
    for c in range(n_classes):
        tp = sum(1 for y, p in zip(y_true, y_pred) if y == c and p == c)
        fp = sum(1 for y, p in zip(y_true, y_pred) if y != c and p == c)
        fn = sum(1 for y, p in zip(y_true, y_pred) if y == c and p != c)
        if tp + fp + fn == 0:
            continue
        seen += 1
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        total += (2 * prec * rec / (prec + rec)) if prec + rec else 0.0
    return total / seen if seen else 0.0


def _binary_metric(y: list[int], p: list[float]) -> dict[str, float]:
    n = len(y)
    if n == 0:
        return {"n": 0, "acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "nll": 0.0, "brier": 0.0, "ece": 0.0}
    pred = [1 if pi >= 0.5 else 0 for pi in p]
    tp = sum(1 for yi, pr in zip(y, pred) if yi == 1 and pr == 1)
    fp = sum(1 for yi, pr in zip(y, pred) if yi == 0 and pr == 1)
    fn = sum(1 for yi, pr in zip(y, pred) if yi == 1 and pr == 0)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "n": n,
        "acc": round(sum(1 for yi, pr in zip(y, pred) if yi == pr) / n, 6),
        "precision": round(prec, 6), "recall": round(rec, 6), "f1": round(f1, 6),
        "nll": round(_nll(y, p), 6), "brier": round(_brier(y, p), 6),
        "ece": round(_ece(y, p), 6),
    }


# ---------------------------------------------------------------------------
# Row accessors + rollout aggregation helpers
# ---------------------------------------------------------------------------


def _row_state(row: dict) -> dict:
    s = row.get("pre_state")
    if isinstance(s, dict):
        return s
    s = row.get("state")
    return s if isinstance(s, dict) else {}


def _row_action(row: dict) -> dict:
    a = row.get("action")
    return a if isinstance(a, dict) else {}


def _row_ctx(row: dict) -> Any:
    c = row.get("ledger_ctx")
    if c is None:
        c = row.get("ledger")
    if c is None:
        c = row.get("ctx")
    return c if c is not None else {}


def _row_expect(row: dict) -> Any:
    e = row.get("expect")
    if e is None and isinstance(row.get("node"), dict):
        e = row["node"].get("expect")
    return e


def _row_actor(row: dict) -> str | None:
    a = row.get("actor_key")
    if a is None:
        a = row.get("key")
    return str(a) if isinstance(a, str) and a else None


def _row_label(row: dict, key: str, default: Any = None) -> Any:
    lab = row.get("label")
    if isinstance(lab, dict) and key in lab:
        return lab[key]
    if key in row:
        return row[key]
    return default


def _row_plan(row: dict) -> Any:
    p = row.get("plan")
    if p is None:
        p = row.get("candidate_plan")
    if p is None:
        p = row.get("candidate")
    return p


def _bucket(n: int) -> str:
    n = int(n)
    if n <= 0:
        return "0"
    if n == 1:
        return "1"
    if n == 2:
        return "2"
    return "3+"


def _plan_staleness(state: dict, plan: dict, ctx: Any) -> dict:
    """Key-aware staleness check for a plan against a ledger context."""
    d = _ctx_dict(ctx)
    try:
        rev = max(0, int(d.get("rev", 0) or 0))
    except (TypeError, ValueError):
        rev = 0
    prev = plan.get("rev") if isinstance(plan, dict) else None
    if isinstance(prev, bool) or not isinstance(prev, int):
        prev = rev
    plan_keys: set[str] = set()
    for n in (plan.get("nodes") or []) if isinstance(plan, dict) else []:
        if not isinstance(n, dict):
            continue
        k = n.get("key")
        if isinstance(k, str) and k.strip():
            plan_keys.add(_norm_key(k))
        elif k is None:
            # keyless nodes are bound to the active surface
            act = _active_surface(sanitize_state(state), _detect_world_name(state))
            if act:
                plan_keys.add(_norm_key(act))
    events = [e for e in _ctx_events(d) if int(e.get("rev", 0) or 0) > prev]
    ext = [e for e in events if _is_external_event(e)]
    non_ext = [e for e in events if not _is_external_event(e)]
    match = [e for e in ext if any(_event_matches_key(e, k) for k in plan_keys)]
    other = [e for e in ext if e not in match]
    if prev >= rev:
        stale = False
        same = False
    elif non_ext or not events:
        stale = True
        same = bool(match)
    elif match:
        stale = True
        same = True
    else:
        # only external events on unrelated keys since the plan rev: benign
        stale = False
        same = False
    return {"stale": bool(stale), "same_key": bool(same),
            "other_key_only": bool(other and not match and not non_ext and not stale),
            "plan_rev": prev, "rev": rev}


def _imagine_ctx_after(ctx: Any, state: dict, world: str, action: dict,
                       actor_key: str | None, proj: _Proj) -> dict:
    """Advance a lightweight imagined LedgerContext after one projected step."""
    d = copy.deepcopy(_ctx_dict(ctx))
    try:
        rev = int(d.get("rev", 0) or 0)
    except (TypeError, ValueError):
        rev = 0
    surface = _target_key_for_ledger(state, action, actor_key, world)
    op = str(action.get("op") or "")
    eid = str(action.get("element_id") or "")
    if isinstance(d.get("key_revs"), dict):
        kr = d["key_revs"]
    else:
        kr = {}
    if surface:
        try:
            kr[surface] = max(int(kr.get(surface, 0) or 0), rev if rev > 0 else 1)
        except (TypeError, ValueError):
            kr[surface] = rev if rev > 0 else 1
    d["key_revs"] = kr
    trans = list(d.get("recent_transitions") or [])
    trans.append({
        "rev": rev, "op": op, "element_id": eid if eid else None,
        "app": surface, "ok": bool(proj.ok), "verified": bool(proj.ok),
        "cause": "imagined",
    })
    d["recent_transitions"] = trans[-5:]
    stack = list(d.get("_undo_stack") or [])
    if proj.ok and op == "click" and eid.endswith("notes.new"):
        stack.append(_non_secure_text(sanitize_state(state), "notes.body"))
    elif proj.ok and op == "undo" and stack:
        stack.pop()
    if stack:
        d["_undo_stack"] = stack[-8:]
    elif "_undo_stack" in d:
        d.pop("_undo_stack", None)
    delta = dict(d.get("delta") or {})
    delta["changed"] = bool(proj.changed)
    d["delta"] = delta
    return d


def _plan_aggregate_features(steps: list[TransitionPrediction], nodes: list[dict],
                             world: str, plan: dict, ctx: Any, state: dict) -> dict[str, float]:
    """Compact plan-level aggregate feature vector for the ``plan_ok`` head."""
    f: dict[str, float] = {"world:" + world: 1.0}
    nodes = [n if isinstance(n, dict) else {} for n in nodes]
    n_nodes = len(nodes)
    if n_nodes == 0:
        f["plan:empty"] = 1.0
        return f
    idx = {str(n.get("id")): i for i, n in enumerate(nodes)}
    mismatch = False
    for i, n in enumerate(nodes):
        deps = n.get("deps") or []
        if isinstance(deps, list):
            for d in deps:
                if idx.get(str(d), -1) > i:
                    mismatch = True
    if mismatch:
        f["plan:dep_order_mismatch"] = 1.0
    req_pairs = [(s, n) for s, n in zip(steps, nodes) if not bool(n.get("optional", False))]
    if not req_pairs:
        req_pairs = list(zip(steps, nodes))
    p_ok_req = [s.p_ok_raw for s, _n in req_pairs]
    p_exp_req = [s.p_expect_raw for s, _n in req_pairs if s.expect_present]
    exp_all = [s.p_expect_raw for s in steps if s.expect_present]

    def _prod(xs: list[float]) -> float:
        p = 1.0
        for x in xs:
            p *= max(0.0, min(1.0, float(x)))
        return p

    f["plan:min_p_ok"] = round(min(p_ok_req), 6) if p_ok_req else 1.0
    f["plan:mean_p_ok"] = round(sum(p_ok_req) / len(p_ok_req), 6) if p_ok_req else 1.0
    f["plan:product_p_ok"] = round(_prod(p_ok_req), 6)
    f["plan:min_p_expect"] = round(min(p_exp_req), 6) if p_exp_req else 1.0
    if p_exp_req:
        f["plan:product_p_expect"] = round(_prod(p_exp_req), 6)
    if exp_all:
        f["plan:has_expect"] = 1.0
        if min(exp_all) < 0.5:
            f["plan:expect_fail_predicted"] = 1.0
    hard_count = sum(1 for s, _n in req_pairs if s.hard_blocked)
    if hard_count:
        f["plan:any_hard_blocked"] = 1.0
        f["plan:hard_blocked_count:" + _bucket(hard_count)] = 1.0
    else:
        f["plan:no_hard_block"] = 1.0
    unopened = sum(1 for s in steps if "unopened_app" in s.risk_flags)
    missing = sum(1 for s in steps if "missing_element" in s.risk_flags)
    expect_fail = sum(1 for s in steps if s.expect_present and s.p_expect_raw < 0.5)
    irrev = sum(1 for s in steps if s.undo.undo_class == "irreversible" and not s.hard_blocked)
    for name, cnt in (("unopened_before_use", unopened), ("missing_target", missing),
                      ("expect_fail", expect_fail), ("irreversible", irrev)):
        if cnt:
            f["plan:" + name + "_count:" + _bucket(cnt)] = 1.0
    f["plan:node_count_bucket:" + _bucket(n_nodes)] = 1.0
    f["plan:required_count_bucket:" + _bucket(len(req_pairs))] = 1.0
    f["plan:node_count"] = round(min(n_nodes, 8) / 8.0, 4)
    f["plan:world_x_nodecount:" + world + "__" + _bucket(n_nodes)] = 1.0
    optional = sum(1 for n in nodes if bool(n.get("optional", False)))
    if optional:
        f["plan:optional_count_bucket:" + _bucket(optional)] = 1.0
    stale = _plan_staleness(state, plan, ctx)
    if stale["stale"]:
        f["plan:stale_plan_rev"] = 1.0
    if stale["same_key"]:
        f["plan:stale_plan_rev_same_key"] = 1.0
    if stale["other_key_only"]:
        f["plan:benign_other_key_external"] = 1.0
    return {k: float(v) for k, v in sorted(f.items()) if float(v) != 0.0}


# ---------------------------------------------------------------------------
# WorldModelV0 — seven sparse linear heads
# ---------------------------------------------------------------------------


def _empty_binary_head() -> dict:
    return {"bias": 0.0, "weights": {}, "temperature": 1.0}


def _empty_softmax_head(classes: tuple[str, ...]) -> dict:
    return {"classes": list(classes), "bias": {c: 0.0 for c in classes},
            "weights": {c: {} for c in classes}, "temperature": 1.0}


class WorldModelV0:
    """Tiny stdlib forward-dynamics model (seven sparse linear heads)."""

    def __init__(self, heads: dict[str, dict] | None = None, *,
                 plan_error_threshold: float = 0.5, lookahead_margin: float = 0.05,
                 ablation: str | None = None, training: dict | None = None,
                 calibration: dict | None = None,
                 model_version: str = WORLD_MODEL_VERSION):
        self.heads: dict[str, dict] = {}
        src = heads or {}
        for name in _BINARY_HEADS:
            h = src.get(name) if isinstance(src.get(name), dict) else {}
            self.heads[name] = {
                "bias": float(h.get("bias", 0.0) or 0.0),
                "weights": {str(k): float(v) for k, v in (h.get("weights") or {}).items()},
                "temperature": float(h.get("temperature", 1.0) or 1.0),
            }
        for name, classes in _SOFTMAX_HEADS.items():
            h = src.get(name) if isinstance(src.get(name), dict) else {}
            wsrc = h.get("weights") if isinstance(h.get("weights"), dict) else {}
            bsrc = h.get("bias") if isinstance(h.get("bias"), dict) else {}
            self.heads[name] = {
                "classes": list(classes),
                "bias": {c: float(bsrc.get(c, 0.0) or 0.0) for c in classes},
                "weights": {c: {str(k): float(v) for k, v in (wsrc.get(c) or {}).items()} for c in classes},
                "temperature": float(h.get("temperature", 1.0) or 1.0),
            }
        self.plan_error_threshold = float(plan_error_threshold)
        self.lookahead_margin = float(lookahead_margin)
        self.ablation = _valid_ablation(ablation) if ablation not in (None, "", "none") else None
        self.training = dict(training or {})
        self.calibration = dict(calibration or {})
        self.model_version = model_version

    # ---- head scoring -----------------------------------------------------
    def _raw_logit(self, name: str, feats: dict[str, float]) -> float:
        h = self.heads.get(name) or _empty_binary_head()
        return _feature_dot(h.get("weights") or {}, float(h.get("bias", 0.0)), feats)

    def _temp(self, name: str) -> float:
        h = self.heads.get(name) or {}
        try:
            t = float(h.get("temperature", 1.0) or 1.0)
        except (TypeError, ValueError):
            t = 1.0
        return t if t > 0 else 1.0

    def _binary_probs(self, name: str, feats: dict[str, float]) -> tuple[float, float]:
        z = self._raw_logit(name, feats)
        return _sigmoid(z), _sigmoid(z / self._temp(name))

    def _raw_class_logits(self, name: str, feats: dict[str, float]) -> list[float]:
        h = self.heads.get(name) or _empty_softmax_head(_SOFTMAX_HEADS[name])
        classes = list(_SOFTMAX_HEADS[name])
        return [_feature_dot((h.get("weights") or {}).get(c) or {},
                             float((h.get("bias") or {}).get(c, 0.0)), feats) for c in classes]

    def _softmax_probs(self, name: str, feats: dict[str, float], *, calibrate: bool = True) -> list[float]:
        z = self._raw_class_logits(name, feats)
        if calibrate:
            t = self._temp(name)
            z = [v / t for v in z]
        return _softmax(z)

    # ---- training ---------------------------------------------------------
    @classmethod
    def train(cls, rows: list[dict], plan_rows: list[dict] | None = None, *,
              seed: int = 0, epochs: int = 26, lr: float = 0.25, l2: float = 0.01,
              ablation: str | None = None) -> "WorldModelV0":
        ab = _valid_ablation(ablation)
        train_rows = sorted(
            [r for r in rows if str(r.get("split", "train")) == "train"],
            key=lambda r: str(r.get("id") or ""),
        )
        if not train_rows:
            raise ValueError("no train split transition rows available for world-model training")
        ok_s: list[tuple[int, dict[str, float]]] = []
        changed_s: list[tuple[int, dict[str, float]]] = []
        expect_s: list[tuple[int, dict[str, float]]] = []
        delta_s: list[tuple[int, dict[str, float]]] = []
        undo_s: list[tuple[int, dict[str, float]]] = []
        ext_s: list[tuple[int, dict[str, float]]] = []
        delta_idx = {c: i for i, c in enumerate(DELTA_CLASSES)}
        undo_idx = {c: i for i, c in enumerate(UNDO_CLASSES)}
        for row in train_rows:
            state = _row_state(row)
            ctx = _row_ctx(row)
            action = _row_action(row)
            expect = _row_expect(row)
            actor = _row_actor(row)
            feats = extract_transition_features(state, ctx, action, expect, actor, ablation=ab)
            y_ok = 1 if _row_label(row, "ok") else 0
            y_changed = 1 if _row_label(row, "changed") else 0
            y_ext = 1 if _row_label(row, "external_interference", False) else 0
            y_delta = str(_row_label(row, "delta_class", "noop"))
            y_undo = str(_row_label(row, "undo_class", "noop"))
            ok_s.append((y_ok, feats))
            changed_s.append((y_changed, feats))
            ext_s.append((y_ext, feats))
            if y_delta in delta_idx:
                delta_s.append((delta_idx[y_delta], feats))
            if y_undo in undo_idx:
                undo_s.append((undo_idx[y_undo], feats))
            y_exp = _row_label(row, "expect_satisfied", None)
            if expect is not None and y_exp is not None:
                expect_s.append((1 if y_exp else 0, feats))

        w_ok, b_ok = _train_binary_head(ok_s, seed=seed + 1, epochs=epochs, lr=lr, l2=l2)
        w_ch, b_ch = _train_binary_head(changed_s, seed=seed + 2, epochs=epochs, lr=lr, l2=l2)
        w_ex, b_ex = _train_binary_head(expect_s, seed=seed + 3, epochs=epochs, lr=lr, l2=l2)
        w_ext, b_ext = _train_binary_head(ext_s, seed=seed + 5, epochs=epochs, lr=lr, l2=l2)
        w_delta, b_delta = _train_softmax_head(delta_s, DELTA_CLASSES, seed=seed + 4,
                                               epochs=epochs, lr=lr, l2=l2)
        w_undo, b_undo = _train_softmax_head(undo_s, UNDO_CLASSES, seed=seed + 6,
                                             epochs=epochs, lr=lr, l2=l2)
        heads: dict[str, dict] = {
            "ok": {"bias": b_ok, "weights": w_ok, "temperature": 1.0},
            "changed": {"bias": b_ch, "weights": w_ch, "temperature": 1.0},
            "expect": {"bias": b_ex, "weights": w_ex, "temperature": 1.0},
            "external_interference": {"bias": b_ext, "weights": w_ext, "temperature": 1.0},
            "delta_class": {"classes": list(DELTA_CLASSES), "bias": b_delta, "weights": w_delta,
                            "temperature": 1.0},
            "undo_class": {"classes": list(UNDO_CLASSES), "bias": b_undo, "weights": w_undo,
                           "temperature": 1.0},
            "plan_ok": {"bias": 0.0, "weights": {}, "temperature": 1.0},
        }
        training = {
            "seed": int(seed), "epochs": int(epochs), "lr": float(lr), "l2": float(l2),
            "ablation": ab, "n_train": len(train_rows),
            "n_expect": len(expect_s),
            "n_delta_classes": len(delta_s), "n_undo_classes": len(undo_s),
            "updates": ("deterministic shuffled SGD; class-balanced binary/softmax; L2; "
                        "pruned |w|<1e-3; weights rounded 5dp"),
        }
        provisional = cls(heads=heads, ablation=None if ab == "none" else ab,
                          training=training, model_version=WORLD_MODEL_VERSION)
        # -- plan_ok head over rollout aggregates (train split only) --------
        if plan_rows:
            plan_train = sorted(
                [r for r in plan_rows if str(r.get("split", "train")) == "train"],
                key=lambda r: str(r.get("id") or ""),
            )
            plan_s: list[tuple[int, dict[str, float]]] = []
            for row in plan_train:
                plan = _row_plan(row)
                if not isinstance(plan, dict):
                    continue
                state = _row_state(row)
                ctx = _row_ctx(row)
                details = provisional._rollout_details(state, plan, ctx)
                agg = details["agg"]
                y = 1 if _row_label(row, "plan_ok") else 0
                plan_s.append((y, agg))
            if plan_s:
                w_pl, b_pl = _train_binary_head(plan_s, seed=seed + 7, epochs=epochs + 6,
                                                lr=lr, l2=l2)
                heads["plan_ok"] = {"bias": b_pl, "weights": w_pl, "temperature": 1.0}
                training["n_train_plans"] = len(plan_s)
                provisional = cls(heads=heads, ablation=None if ab == "none" else ab,
                                  training=training, model_version=WORLD_MODEL_VERSION)
        provisional._trim_to_budget(31500)
        return provisional

    # ---- prediction helpers ----------------------------------------------
    def _step_from_proj(self, state: dict, action: dict, ctx: Any, expect: Any,
                        actor_key: str | None, proj: _Proj,
                        feats: dict[str, float]) -> TransitionPrediction:
        p_ok_raw, p_ok = self._binary_probs("ok", feats)
        p_ch_raw, p_ch = self._binary_probs("changed", feats)
        if expect is None:
            p_ex_raw = 1.0 if p_ok_raw >= 0.5 else 0.0
            p_ex = 1.0 if p_ok >= 0.5 else 0.0
        else:
            p_ex_raw, p_ex = self._binary_probs("expect", feats)
        delta_ps = self._softmax_probs("delta_class", feats)
        delta_probs = {c: float(v) for c, v in zip(DELTA_CLASSES, delta_ps)}
        pred_delta_cls = DELTA_CLASSES[_argmax(delta_ps)]
        undo = self._undo_from_proj(state, action, ctx, actor_key, proj, feats)
        world = proj.world
        op = str(action.get("op") or "") if isinstance(action, dict) else ""
        target = _target_key_for_ledger(state, action, actor_key, world) or ""
        changed_fields = list(proj.changed_fields) if (proj.ok and proj.changed) else []
        next_state = copy.deepcopy(proj.next_state)
        expected_app = None
        if isinstance(action, dict) and op in ("open_app", "focus_window"):
            expected_app = _norm_key(action.get("app")) or None
        elif op == "click" and isinstance(action.get("element_id"), str) and "." in action["element_id"]:
            expected_app = action["element_id"].split(".", 1)[0]
        expected_page = None
        expected_placement = None
        expected_focus = next_state.get("focused_id") if isinstance(next_state, dict) else None
        expected_scroll = None
        if isinstance(next_state, dict):
            if world == "BrowserWorld":
                view = _browser_view(next_state)
                act = view.get("active")
                s = (view.get("surf") or {}).get(act) if act else None
                if s:
                    expected_page = (s.get("goal") or {}).get("page")
                    expected_placement = (s.get("goal") or {}).get("placement")
            else:
                win = next_state.get("window") if isinstance(next_state.get("window"), dict) else None
                if win:
                    expected_placement = _placement_from_bounds(win.get("bounds"))
                if world == "TideSim":
                    expected_page = _sim_page_of(next_state) if next_state.get("app") == "browser" else None
                else:
                    if next_state.get("app") in ("chrome", "safari"):
                        tail = str(next_state.get("url") or "").rstrip("/").rsplit("/", 1)[-1]
                        expected_page = tail if tail in ("home", "docs", "pricing", "search", "news", "shop") else None
            if proj.changed and "scroll" in changed_fields:
                expected_scroll = int(next_state.get("scroll", 0) or 0)
        expected_text_len = None
        if op == "type" and proj.ok:
            expected_text_len = len(str(action.get("text") or ""))
        predicted_delta = {
            "changed": bool(p_ch >= 0.5),
            "delta_class": pred_delta_cls,
            "changed_fields": changed_fields,
            "target_surface": target,
            "expected_app": expected_app,
            "expected_page": expected_page,
            "expected_scroll": expected_scroll,
            "expected_placement": expected_placement,
            "expected_focus_id": expected_focus,
            "expected_text_append_len": expected_text_len,
        }
        flags = list(proj.risk_flags)
        if feats.get("ledger:stale_key_rev"):
            flags.append("stale_key_rev")
        if feats.get("dyn:recent_external_same_key") or (proj.expect_present and proj.expect_projected_ok is False):
            pass
        if proj.ok and proj.hard_blocked is False and proj.changed and undo.undo_class == "irreversible":
            flags.append("irreversible_mutation")
        if proj.expect_present and proj.expect_projected_ok is False:
            flags.append("expect_likely_fail")
        if undo.p_external_interference >= 0.65:
            flags.append("external_key_conflict_risk")
        flags = sorted(set(flags))
        return TransitionPrediction(
            world=world, op=op, actor_key=str(actor_key or ""),
            p_ok=float(p_ok), p_ok_raw=float(p_ok_raw),
            p_changed=float(p_ch), p_changed_raw=float(p_ch_raw),
            p_expect_satisfied=float(p_ex), p_expect_raw=float(p_ex_raw),
            predicted_delta_class=pred_delta_cls, delta_class_probs=delta_probs,
            predicted_changed_fields=changed_fields, predicted_delta=predicted_delta,
            predicted_next_state=next_state, undo=undo, risk_flags=flags,
            hard_blocked=bool(proj.hard_blocked), latency_ms=0.0,
            expect_present=bool(expect is not None),
        )

    def _undo_from_proj(self, state: dict, action: dict, ctx: Any, actor_key: str | None,
                        proj: _Proj, feats: dict[str, float]) -> UndoConsequencePrediction:
        ps = self._softmax_probs("undo_class", feats)
        probs = {c: float(v) for c, v in zip(UNDO_CLASSES, ps)}
        undo_class = UNDO_CLASSES[_argmax(ps)]
        p_rev = probs["exact_reversible"] + probs["partial_reversible"]
        p_ext_raw, p_ext = self._binary_probs("external_interference", feats)
        inv = None
        block_reason: str | None = None
        world = proj.world
        op = str(action.get("op") or "") if isinstance(action, dict) else ""
        try:
            from .speculate import compute_inverse_action
            inv, _exact, why = compute_inverse_action(action if isinstance(action, dict) else {}, state)
            if inv is None:
                block_reason = why
        except Exception:
            inv = None
        if inv is None and _notes_new_click(action if isinstance(action, dict) else {}):
            inv = {"op": "undo"}
            block_reason = None
        if world == "BrowserWorld" and op == "undo":
            block_reason = "browser undo is not implemented"
        consequences: list[str] = []
        if undo_class == "noop":
            consequences.append("noop_no_rollback_needed")
        elif undo_class == "exact_reversible":
            consequences.append("exact_state_hash_restore")
            if _notes_new_click(action if isinstance(action, dict) else {}):
                consequences.append("ledger_history_undo_restore")
        elif undo_class == "partial_reversible":
            if op == "open_app":
                consequences.append("app_remains_launched_focus_restored")
            else:
                consequences.append("partial_state_restore")
        else:
            if inv is None:
                consequences.append("no_inverse_action")
            if world == "BrowserWorld":
                consequences.append("browser_undo_unsupported")
            if "dyn:is_destructive_id" in feats or "dyn:secure_target" in feats:
                consequences.append("destructive_irreversible")
        if p_ext >= 0.65:
            consequences.append("external_key_conflict_risk")
        return UndoConsequencePrediction(
            undo_class=undo_class, class_probs=probs, p_reversible=float(p_rev),
            p_exact_undo=float(probs["exact_reversible"]),
            p_external_interference=float(p_ext),
            predicted_inverse_action=copy.deepcopy(inv),
            rollback_consequences=consequences,
            block_reason=None if inv is not None and block_reason is None else block_reason,
        )

    # ---- multi-step rollout & candidate ranking --------------------------
    def _rollout_details(self, state: Any, plan: Any, ledger_ctx: Any = None,
                         *, _state_sanitized: bool = False) -> dict:
        st = state if _state_sanitized else sanitize_state(state)
        world = _detect_world_name(st)
        out: dict = {"world": world, "node_count": 0, "steps": [], "agg": {},
                     "invalid": False, "cycle": False, "errors": [], "nodes": []}
        nodes = plan.get("nodes") if isinstance(plan, dict) else None
        out["node_count"] = len(nodes) if isinstance(nodes, list) else 0
        try:
            errs = validate_plan_dict(plan) if isinstance(plan, dict) else ["plan must be a JSON object"]
        except Exception as e:
            errs = [f"{type(e).__name__}: {e}"]
        if errs:
            out["invalid"] = True
            out["errors"] = list(errs)
            out["cycle"] = any("cycle" in str(e) for e in errs)
            return out
        import heapq

        n = len(nodes)
        idx_by_id = {str(nd.get("id")): i for i, nd in enumerate(nodes)}
        indeg = [0] * n
        adj: list[list[int]] = [[] for _ in range(n)]
        for i, nd in enumerate(nodes):
            for dep in (nd.get("deps") or []):
                j = idx_by_id.get(str(dep))
                if j is not None and j != i:
                    adj[j].append(i)
                    indeg[i] += 1
        heap = [(i, str(nodes[i].get("id"))) for i in range(n) if indeg[i] == 0]
        heapq.heapify(heap)
        order: list[int] = []
        while heap:
            i, _nid = heapq.heappop(heap)
            order.append(i)
            for nxt in sorted(adj[i]):
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    heapq.heappush(heap, (nxt, str(nodes[nxt].get("id"))))
        if len(order) != n:
            out["invalid"] = True
            out["cycle"] = True
            out["errors"] = ["dependency cycle"]
            return out
        topo = [nodes[i] for i in order]
        out["nodes"] = topo
        work_ctx = copy.deepcopy(_ctx_dict(ledger_ctx))
        prev_rev = plan.get("rev") if isinstance(plan, dict) else None
        if isinstance(prev_rev, bool) or not isinstance(prev_rev, int):
            prev_rev = int(work_ctx.get("rev", 0) or 0)
        work_ctx["plan_rev"] = prev_rev
        cur_state = st
        steps: list[TransitionPrediction] = []
        ab = _valid_ablation(self.ablation)
        for nd in topo:
            action = nd.get("action") if isinstance(nd.get("action"), dict) else {}
            expect = nd.get("expect")
            actor = nd.get("key") if isinstance(nd.get("key"), str) else None
            t0 = time.perf_counter()
            proj = _project_transition(cur_state, action, work_ctx, actor, expect,
                                       _compute_undo_hint=True, _expect_enabled=True,
                                       _state_sanitized=True)
            feats = extract_transition_features(cur_state, work_ctx, action, expect,
                                                actor, ablation=ab,
                                                _state_sanitized=True,
                                                _precomputed_proj=proj)
            step = self._step_from_proj(cur_state, action, work_ctx, expect, actor, proj, feats)
            step.node_id = str(nd.get("id") or "")
            step.latency_ms = (time.perf_counter() - t0) * 1000.0
            steps.append(step)
            if proj.ok:
                nxt_ctx = _imagine_ctx_after(work_ctx, cur_state, world, action, actor, proj)
                cur_state = proj.next_state
                work_ctx = nxt_ctx
        out["steps"] = steps
        out["agg"] = _plan_aggregate_features(steps, topo, world, plan, ledger_ctx, st)
        return out

    @staticmethod
    def _invalid_rollout(world: str, node_count: int, plan: Any, details: dict | None,
                         latency_ms: float, model_version: str) -> PlanRolloutPrediction:
        flags = ["invalid_plan"]
        if details and details.get("cycle"):
            flags.append("dependency_cycle")
        first = None
        if isinstance(plan, dict) and isinstance(plan.get("nodes"), list) and plan["nodes"]:
            n0 = plan["nodes"][0]
            if isinstance(n0, dict) and isinstance(n0.get("id"), str):
                first = n0["id"]
        return PlanRolloutPrediction(
            world=world, node_count=int(node_count), p_plan_ok=0.0, p_plan_ok_raw=0.0,
            p_all_expects=0.0, expected_verified_fraction=0.0,
            plan_undo_class="irreversible", p_plan_reversible=0.0,
            predicted_final_changes=[], error_detected=True, first_failing_node=first,
            risk_flags=flags, steps=[], latency_ms=latency_ms, model_version=model_version,
        )

    def rollout_plan(self, state: Any, plan: Any, ledger_ctx: Any = None,
                     include_steps: bool = True, *,
                     _state_sanitized: bool = False) -> PlanRolloutPrediction:
        t0 = time.perf_counter()
        st = state if _state_sanitized else sanitize_state(state)
        world = _detect_world_name(st)
        details = self._rollout_details(st, plan, ledger_ctx, _state_sanitized=True)
        dt = (time.perf_counter() - t0) * 1000.0
        if details["invalid"]:
            return self._invalid_rollout(world, details["node_count"], plan, details, dt,
                                         self.model_version)
        nodes = details["nodes"]
        steps: list[TransitionPrediction] = details["steps"]
        agg = details["agg"]
        z_plan = self._raw_logit("plan_ok", agg)
        t_plan = self._temp("plan_ok")
        p_raw = _sigmoid(z_plan)
        p_cal = _sigmoid(z_plan / t_plan)
        expect_steps = [s for s in steps if s.expect_present]
        p_all_expects = 1.0
        for s in expect_steps:
            p_all_expects *= max(0.0, min(1.0, float(s.p_expect_satisfied)))
        verified_frac = (sum(s.p_ok * s.p_expect_satisfied for s in steps) / len(steps)
                        if steps else 0.0)
        precedence = {"irreversible": 3, "partial_reversible": 2,
                      "exact_reversible": 1, "noop": 0}
        ucls = "noop"
        for s in steps:
            c = s.undo.undo_class
            if precedence.get(c, 0) > precedence.get(ucls, 0):
                ucls = c
        p_rev = 1.0
        for s in steps:
            if s.undo.undo_class != "noop":
                p_rev *= max(0.0, min(1.0, float(s.undo.p_reversible)))
        final_fields: set[str] = set()
        for s in steps:
            final_fields.update(s.predicted_changed_fields)
        final_changes = [f for f in CHANGED_FIELD_VOCAB if f in final_fields]
        req_pairs = [(s, n) for s, n in zip(steps, nodes) if not bool(n.get("optional", False))]
        if not req_pairs:
            req_pairs = list(zip(steps, nodes))
        first_fail = None
        for s, n in req_pairs:
            if (s.hard_blocked or s.p_ok < 0.5
                    or (s.expect_present and s.p_expect_satisfied < 0.5)):
                first_fail = s.node_id
                break
        any_hard = any(s.hard_blocked for s, _n in req_pairs)
        error_detected = bool(p_cal < self.plan_error_threshold or any_hard)
        flags: set[str] = set()
        for s in steps:
            flags.update(s.risk_flags)
        if agg.get("plan:stale_plan_rev"):
            flags.add("stale_plan_rev")
        if agg.get("plan:stale_plan_rev_same_key"):
            flags.add("stale_key_rev")
        if agg.get("plan:dep_order_mismatch"):
            flags.add("dep_order_mismatch")
        if agg.get("plan:expect_fail_predicted"):
            flags.add("expect_mismatch")
        if any_hard:
            flags.add("hard_blocked_node")
        if error_detected:
            flags.add("plan_error_predicted")
        if agg.get("plan:benign_other_key_external"):
            flags.add("benign_other_key_external")
        return PlanRolloutPrediction(
            world=world, node_count=int(details["node_count"]),
            p_plan_ok=float(p_cal), p_plan_ok_raw=float(p_raw),
            p_all_expects=float(p_all_expects), expected_verified_fraction=float(verified_frac),
            plan_undo_class=ucls, p_plan_reversible=float(_clamp(p_rev, 0.0, 1.0)),
            predicted_final_changes=final_changes, error_detected=error_detected,
            first_failing_node=first_fail, risk_flags=sorted(flags),
            steps=steps if include_steps else [], latency_ms=dt,
            model_version=self.model_version,
        )

    def rank_plans(self, state: Any, candidate_plans: list[Any],
                   ledger_ctx: Any = None) -> list[tuple[int, PlanRolloutPrediction]]:
        st = sanitize_state(state)
        world = _detect_world_name(st)
        out: list[tuple[int, PlanRolloutPrediction]] = []
        for i, plan in enumerate(candidate_plans or []):
            try:
                pred = self.rollout_plan(st, plan, ledger_ctx=ledger_ctx, include_steps=False,
                                         _state_sanitized=True)
            except Exception:
                nc = (len(plan.get("nodes") or []) if isinstance(plan, dict)
                      and isinstance(plan.get("nodes"), list) else 0)
                pred = PlanRolloutPrediction(
                    world=world, node_count=nc, p_plan_ok=0.0, p_plan_ok_raw=0.0,
                    p_all_expects=0.0, expected_verified_fraction=0.0,
                    plan_undo_class="irreversible", p_plan_reversible=0.0,
                    predicted_final_changes=[], error_detected=True, first_failing_node=None,
                    risk_flags=["rollout_exception"], steps=[], latency_ms=0.0,
                    model_version=self.model_version,
                )
            out.append((i, pred))
        out.sort(key=lambda pair: (not pair[1].error_detected, pair[1].p_plan_ok,
                                   pair[1].p_all_expects, pair[1].p_plan_reversible, -pair[0]),
                 reverse=True)
        return out

    # ---- val-only calibration -------------------------------------------
    def calibrate(self, rows: list[dict], plan_rows: list[dict] | None = None, *,
                  val_split: str = "val") -> dict[str, Any]:
        val_rows = sorted([r for r in rows if str(r.get("split")) == val_split],
                          key=lambda r: str(r.get("id") or ""))
        if not val_rows:
            raise ValueError(f"no {val_split!r} split rows available for calibration")
        ab = _valid_ablation(self.ablation)
        feats_list: list[dict[str, float]] = []
        for row in val_rows:
            feats_list.append(extract_transition_features(
                _row_state(row), _row_ctx(row), _row_action(row), _row_expect(row),
                _row_actor(row), ablation=ab))
        out_heads: dict[str, dict] = {}
        nll_before: dict[str, float] = {}
        nll_after: dict[str, float] = {}

        def _cal_binary(name: str, ys: list[int], idxs: list[int], hard_zero: bool = False) -> None:
            if not ys:
                out_heads[name] = {"temperature": 1.0, "n": 0}
                return
            zs = [self._raw_logit(name, feats_list[i]) for i in idxs]

            def nll_t(t: float) -> float:
                return _nll(ys, [_sigmoid(z / t) for z in zs])

            t, after = _golden_temperature(nll_t)
            before = _nll(ys, [_sigmoid(z) for z in zs])
            p_before = [_sigmoid(z) for z in zs]
            p_after = [_sigmoid(z / t) for z in zs]
            self.heads[name]["temperature"] = round(float(t), 6)
            nll_before[name] = round(float(before), 6)
            nll_after[name] = round(float(after), 6)
            out_heads[name] = {
                "temperature": round(float(t), 6), "n": len(ys),
                "nll_before": round(float(before), 6), "nll_after": round(float(after), 6),
                "ece_before": round(_ece(ys, p_before), 6),
                "ece_after": round(_ece(ys, p_after), 6),
                "brier_after": round(_brier(ys, p_after), 6),
            }

        all_idx = list(range(len(val_rows)))
        _cal_binary("ok", [1 if _row_label(r, "ok") else 0 for r in val_rows], all_idx)
        _cal_binary("changed", [1 if _row_label(r, "changed") else 0 for r in val_rows], all_idx)
        _cal_binary("external_interference",
                    [1 if _row_label(r, "external_interference", False) else 0 for r in val_rows],
                    all_idx)
        exp_idx = [i for i, r in enumerate(val_rows)
                   if _row_expect(r) is not None and _row_label(r, "expect_satisfied", None) is not None]
        exp_ys = [1 if _row_label(val_rows[i], "expect_satisfied") else 0 for i in exp_idx]
        _cal_binary("expect", exp_ys, exp_idx)

        def _cal_softmax(name: str, classes: tuple[str, ...], ys_idx: list[int], idxs: list[int]) -> None:
            if not ys_idx:
                out_heads[name] = {"temperature": 1.0, "n": 0}
                return
            zrows = [self._raw_class_logits(name, feats_list[i]) for i in idxs]

            def ce(t: float) -> float:
                total = 0.0
                for y, z in zip(ys_idx, zrows):
                    p = _softmax([v / t for v in z])
                    total -= math.log(max(1e-12, p[y]))
                return total / len(ys_idx)

            def nll_t(t: float) -> float:
                return ce(t)

            t, after = _golden_temperature(nll_t)
            before = ce(1.0)
            self.heads[name]["temperature"] = round(float(t), 6)
            nll_before[name] = round(float(before), 6)
            nll_after[name] = round(float(after), 6)
            out_heads[name] = {
                "temperature": round(float(t), 6), "n": len(ys_idx),
                "nll_before": round(float(before), 6), "nll_after": round(float(after), 6),
                "n_classes": len(classes),
            }

        d_idx_map = {c: i for i, c in enumerate(DELTA_CLASSES)}
        delta_pairs = [(d_idx_map[str(_row_label(r, "delta_class", "noop"))], i)
                       for i, r in enumerate(val_rows)
                       if str(_row_label(r, "delta_class", "noop")) in d_idx_map]
        _cal_softmax("delta_class", DELTA_CLASSES, [y for y, _ in delta_pairs],
                     [i for _, i in delta_pairs])
        u_idx_map = {c: i for i, c in enumerate(UNDO_CLASSES)}
        undo_pairs = [(u_idx_map[str(_row_label(r, "undo_class", "noop"))], i)
                      for i, r in enumerate(val_rows)
                      if str(_row_label(r, "undo_class", "noop")) in u_idx_map]
        _cal_softmax("undo_class", UNDO_CLASSES, [y for y, _ in undo_pairs],
                     [i for _, i in undo_pairs])

        # ---- plan_ok calibration + threshold/margin tuning --------------
        plan_val = sorted([r for r in (plan_rows or []) if str(r.get("split")) == val_split],
                          key=lambda r: str(r.get("id") or ""))
        plan_entries: list[dict] = []
        for row in plan_val:
            plan = _row_plan(row)
            if not isinstance(plan, dict):
                continue
            details = self._rollout_details(_row_state(row), plan, _row_ctx(row))
            agg = details["agg"]
            z = self._raw_logit("plan_ok", agg) if not details["invalid"] else -30.0
            plan_entries.append({
                "y": 1 if _row_label(row, "plan_ok") else 0, "z": float(z),
                "agg": agg, "invalid": bool(details["invalid"]),
                "pair_id": str(row.get("pair_id") or row.get("scenario_id") or row.get("group_id") or ""),
                "id": str(row.get("id") or ""),
            })
        if plan_entries:
            ys_p = [e["y"] for e in plan_entries]
            zs_p = [e["z"] for e in plan_entries]

            def nll_plan(t: float) -> float:
                return _nll(ys_p, [_sigmoid(z / t) for z in zs_p])

            t_plan, after = _golden_temperature(nll_plan)
            before = _nll(ys_p, [_sigmoid(z) for z in zs_p])
            self.heads["plan_ok"]["temperature"] = round(float(t_plan), 6)
            nll_before["plan_ok"] = round(float(before), 6)
            nll_after["plan_ok"] = round(float(after), 6)
            out_heads["plan_ok"] = {
                "temperature": round(float(t_plan), 6), "n": len(ys_p),
                "nll_before": round(float(before), 6), "nll_after": round(float(after), 6),
                "ece_before": round(_ece(ys_p, [_sigmoid(z) for z in zs_p]), 6),
                "ece_after": round(_ece(ys_p, [_sigmoid(z / t_plan) for z in zs_p]), 6),
                "brier_after": round(_brier(ys_p, [_sigmoid(z / t_plan) for z in zs_p]), 6),
            }
            # threshold grid maximising plan-error-detection F1
            ps = [_sigmoid(e["z"] / t_plan) for e in plan_entries]
            hard = [bool(e["agg"].get("plan:any_hard_blocked") or e["invalid"]) for e in plan_entries]
            best = None
            for ti in range(1, 20):
                th = round(ti * 0.05, 2)
                pred = [hard[i] or ps[i] < th for i in range(len(ps))]
                tp = sum(1 for i in range(len(ps)) if pred[i] and not ys_p[i])
                fp = sum(1 for i in range(len(ps)) if pred[i] and ys_p[i])
                fn = sum(1 for i in range(len(ps)) if not pred[i] and not ys_p[i])
                prec = tp / (tp + fp) if tp + fp else 0.0
                rec = tp / (tp + fn) if tp + fn else 0.0
                f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
                score = (f1, -abs(th - 0.5), -th)
                if best is None or score > best[0]:
                    best = (score, th, f1, prec, rec)
            assert best is not None
            self.plan_error_threshold = round(float(best[1]), 6)
            out_heads["plan_error_threshold"] = {
                "value": self.plan_error_threshold, "val_f1": round(float(best[2]), 6),
                "val_precision": round(float(best[3]), 6), "val_recall": round(float(best[4]), 6),
                "n": len(ps),
            }
            # lookahead margin tuning on val candidate pairs (if any)
            groups: dict[str, list[dict]] = {}
            for e, p in zip(plan_entries, ps):
                if e["pair_id"]:
                    e["p"] = p
                    e["err"] = bool(e["agg"].get("plan:any_hard_blocked") or e["invalid"]
                                    or p < self.plan_error_threshold)
                    groups.setdefault(e["pair_id"], []).append(e)
            groups = {k: v for k, v in groups.items() if len(v) >= 2
                      and len({e["y"] for e in v}) >= 2}
            chosen_m = 0.05
            best_score = None
            for mi in range(1, 31):
                m = round(mi * 0.01, 2)
                hits = 0
                for g in groups.values():
                    g_sorted = sorted(g, key=lambda e: e["id"])
                    initial = g_sorted[0]
                    alts = [e for e in g_sorted[1:] if not e["err"] and e["p"] > initial["p"]]
                    chosen = initial
                    if (initial["err"] or any(a["p"] - initial["p"] >= m for a in alts)):
                        cand = [a for a in alts if initial["err"] or a["p"] - initial["p"] >= m]
                        if cand:
                            chosen = max(cand, key=lambda e: e["p"])
                    hits += 1 if chosen["y"] else 0
                score = (hits, -abs(m - 0.05))
                if best_score is None or score > best_score:
                    best_score = score
                    chosen_m = m
            self.lookahead_margin = float(chosen_m)
            out_heads["lookahead_margin"] = {
                "value": self.lookahead_margin, "val_pair_groups": len(groups),
                "val_switches_hit": (best_score[0] if best_score else 0),
            }
        self.calibration = {
            "method": ("val-only golden-section temperature scaling T in [0.25, 4.0] "
                       "minimising NLL per head; plan_error_threshold and lookahead_margin "
                       "tuned on the val split only"),
            "val_split": val_split, "val_n": len(val_rows),
            "temperatures": {name: float(self._temp(name)) for name in
                             ("ok", "changed", "expect", "delta_class", "undo_class",
                              "external_interference", "plan_ok")},
            "nll_before": nll_before, "nll_after": nll_after,
            "plan_error_threshold": round(float(self.plan_error_threshold), 6),
            "lookahead_margin": round(float(self.lookahead_margin), 6),
        }
        return dict(self.calibration)

    def _trim_to_budget(self, max_bytes: int = 31500) -> int:
        """Deterministically drop smallest-|w| entries until serialised <= budget."""
        def _size() -> int:
            return len(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"),
                                  ensure_ascii=True).encode("utf-8"))

        size = _size()
        while size > max_bytes:
            entries: list[tuple[float, str, str, str]] = []
            for name, h in self.heads.items():
                if name in _SOFTMAX_HEADS:
                    for c, wd in (h.get("weights") or {}).items():
                        for k, v in wd.items():
                            if v != 0.0:
                                entries.append((abs(float(v)), name, c, k))
                else:
                    for k, v in (h.get("weights") or {}).items():
                        if v != 0.0:
                            entries.append((abs(float(v)), name, "", k))
            if not entries:
                break
            entries.sort(key=lambda e: (e[0], e[1], e[2], e[3]))
            excess = size - max_bytes
            # estimated bytes per entry ~ 42; drop at least one, a little extra to converge
            k = max(1, int(excess / 38.0) + 1)
            k = min(k, max(1, len(entries) // 3))
            for _a, name, c, key in entries[:k]:
                h = self.heads[name]
                if name in _SOFTMAX_HEADS:
                    h["weights"][c].pop(key, None)
                else:
                    h["weights"].pop(key, None)
            new_size = _size()
            if new_size >= size:
                # dropping one more round should still shrink; guard against no-op
                if k == len(entries):
                    break
            size = new_size
        return size

    # ---- persistence -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        heads: dict[str, Any] = {}
        for name in ("ok", "changed", "expect", "external_interference", "plan_ok"):
            h = self.heads[name]
            heads[name] = {
                "bias": round(float(h.get("bias", 0.0)), 5),
                "temperature": round(float(h.get("temperature", 1.0)), 6),
                "weights": {k: round(float(h["weights"][k]), 5)
                            for k in sorted(h.get("weights") or {})},
            }
        for name, classes in _SOFTMAX_HEADS.items():
            h = self.heads[name]
            heads[name] = {
                "classes": list(classes),
                "bias": {c: round(float((h.get("bias") or {}).get(c, 0.0)), 5) for c in classes},
                "temperature": round(float(h.get("temperature", 1.0)), 6),
                "weights": {c: {k: round(float(v), 5)
                                for k, v in sorted(((h.get("weights") or {}).get(c) or {}).items())}
                            for c in classes},
            }
        return {
            "schema": WORLD_MODEL_WEIGHTS_SCHEMA,
            "version": 1,
            "model": self.model_version,
            "ablation": self.ablation,
            "heads": heads,
            "plan_error_threshold": round(float(self.plan_error_threshold), 6),
            "lookahead_margin": round(float(self.lookahead_margin), 6),
            "training": copy.deepcopy(self.training),
            "calibration": copy.deepcopy(self.calibration),
        }

    def save(self, out: str | Path) -> Path:
        p = Path(out)
        if p.suffix == ".json":
            path = p
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            p.mkdir(parents=True, exist_ok=True)
            path = p / "weights.json"
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        path.write_text(payload + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_WORLD_WEIGHTS) -> "WorldModelV0":
        p = Path(path)
        if p.is_dir():
            p = p / "weights.json"
        if not p.is_file():
            raise FileNotFoundError(f"world-model weights not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"unreadable world-model weights {p}: {exc}") from exc
        if not isinstance(data, dict) or data.get("schema") != WORLD_MODEL_WEIGHTS_SCHEMA:
            raise ValueError(f"unexpected world-model weights schema in {p}")
        heads = data.get("heads")
        if not isinstance(heads, dict):
            raise ValueError("world-model heads must be an object")
        for name in ("ok", "changed", "expect", "external_interference", "plan_ok",
                     "delta_class", "undo_class"):
            if name not in heads or not isinstance(heads[name], dict):
                raise ValueError(f"world-model head {name!r} missing")
            temp = float(heads[name].get("temperature", 1.0))
            if not 0.25 <= temp <= 4.0:
                raise ValueError(f"world-model temperature out of range for {name}: {temp}")
        threshold = float(data.get("plan_error_threshold", 0.5))
        margin = float(data.get("lookahead_margin", 0.05))
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("plan_error_threshold must be in [0, 1]")
        if not 0.0 <= margin <= 1.0:
            raise ValueError("lookahead_margin must be in [0, 1]")
        ablation = data.get("ablation")
        if ablation in ("none", "", None):
            ablation = None
        return cls(
            heads=heads, plan_error_threshold=threshold, lookahead_margin=margin,
            ablation=ablation, training=data.get("training") or {},
            calibration=data.get("calibration") or {},
            model_version=str(data.get("model") or WORLD_MODEL_VERSION),
        )

    # ---- public prediction API -------------------------------------------
    def predict_transition(self, state: Any, action: Any, ledger_ctx: Any = None,
                           expect: Any = None, actor_key: str | None = None,
                           ablation: str | None = None) -> TransitionPrediction:
        t0 = time.perf_counter()
        st = sanitize_state(state)
        act = action if isinstance(action, dict) else {}
        ab = _valid_ablation(self.ablation if ablation is None else ablation)
        proj = _project_transition(st, act, ledger_ctx, actor_key, expect,
                                   _compute_undo_hint=True, _expect_enabled=True,
                                   _state_sanitized=True)
        feats = extract_transition_features(st, ledger_ctx, act, expect, actor_key, ablation=ab,
                                            _state_sanitized=True, _precomputed_proj=proj)
        pred = self._step_from_proj(st, act, ledger_ctx, expect, actor_key, proj, feats)
        pred.latency_ms = (time.perf_counter() - t0) * 1000.0
        return pred

    def predict_undo_consequence(self, state: Any, action: Any, ledger_ctx: Any = None,
                                 actor_key: str | None = None) -> UndoConsequencePrediction:
        st = sanitize_state(state)
        act = action if isinstance(action, dict) else {}
        ab = _valid_ablation(self.ablation)
        proj = _project_transition(st, act, ledger_ctx, actor_key, None,
                                   _compute_undo_hint=True, _expect_enabled=False,
                                   _state_sanitized=True)
        feats = extract_transition_features(st, ledger_ctx, act, None, actor_key, ablation=ab,
                                            _state_sanitized=True, _precomputed_proj=proj)
        return self._undo_from_proj(st, act, ledger_ctx, actor_key, proj, feats)


# ---------------------------------------------------------------------------
# Non-learned comparison baselines (flat priors / analytic heuristics)
# ---------------------------------------------------------------------------


def _majority(probs: dict[str, float]) -> str:
    return max(probs, key=lambda k: (probs[k], -list(probs).index(k))) if probs else ""


class FlatWorldBaseline:
    """Ignores state/action/ledger: predicts empirical train-split class priors."""

    def __init__(self, priors: dict[str, Any] | None = None):
        p = dict(priors or {})
        self.model_version = "flat-baseline"
        self.ablation = None
        self.priors: dict[str, Any] = {
            "p_ok": float(p.get("p_ok", 0.5)),
            "p_changed": float(p.get("p_changed", 0.5)),
            "p_expect": float(p.get("p_expect", 0.5)),
            "p_external": float(p.get("p_external", 0.0)),
            "delta_probs": dict(p.get("delta_probs") or {c: 1.0 / len(DELTA_CLASSES)
                                                        for c in DELTA_CLASSES}),
            "undo_probs": dict(p.get("undo_probs") or {c: 1.0 / len(UNDO_CLASSES)
                                                      for c in UNDO_CLASSES}),
            "p_plan_ok": float(p.get("p_plan_ok", 0.5)),
        }

    @classmethod
    def from_rows(cls, rows: list[dict], plan_rows: list[dict] | None = None) -> "FlatWorldBaseline":
        train = [r for r in (rows or []) if str(r.get("split", "train")) == "train"]
        n = len(train)
        dcount = {c: 0 for c in DELTA_CLASSES}
        ucount = {c: 0 for c in UNDO_CLASSES}
        for r in train:
            d = str(_row_label(r, "delta_class", "noop"))
            if d in dcount:
                dcount[d] += 1
            u = str(_row_label(r, "undo_class", "noop"))
            if u in ucount:
                ucount[u] += 1
        exp_vals = [1 if _row_label(r, "expect_satisfied") else 0 for r in train
                    if _row_expect(r) is not None and _row_label(r, "expect_satisfied", None) is not None]
        p_rows = [r for r in (plan_rows or []) if str(r.get("split", "train")) == "train"]
        priors = {
            "p_ok": (sum(1 for r in train if _row_label(r, "ok")) / n) if n else 0.5,
            "p_changed": (sum(1 for r in train if _row_label(r, "changed")) / n) if n else 0.5,
            "p_expect": (sum(exp_vals) / len(exp_vals)) if exp_vals else 0.5,
            "p_external": (sum(1 for r in train if _row_label(r, "external_interference", False)) / n) if n else 0.0,
            "delta_probs": {c: (dcount[c] / n if n else 1.0 / len(DELTA_CLASSES)) for c in DELTA_CLASSES},
            "undo_probs": {c: (ucount[c] / n if n else 1.0 / len(UNDO_CLASSES)) for c in UNDO_CLASSES},
            "p_plan_ok": (sum(1 for r in p_rows if _row_label(r, "plan_ok")) / len(p_rows)) if p_rows else 0.5,
        }
        return cls(priors)

    def predict_undo_consequence(self, state: Any, action: Any, ledger_ctx: Any = None,
                                 actor_key: str | None = None) -> UndoConsequencePrediction:
        up = {c: float(self.priors["undo_probs"].get(c, 0.0)) for c in UNDO_CLASSES}
        cls_ = max(UNDO_CLASSES, key=lambda c: up[c])
        return UndoConsequencePrediction(
            undo_class=cls_, class_probs=up,
            p_reversible=up["exact_reversible"] + up["partial_reversible"],
            p_exact_undo=up["exact_reversible"],
            p_external_interference=float(self.priors["p_external"]),
            predicted_inverse_action=None, rollback_consequences=[], block_reason=None,
        )

    def predict_transition(self, state: Any, action: Any, ledger_ctx: Any = None,
                           expect: Any = None, actor_key: str | None = None,
                           ablation: str | None = None) -> TransitionPrediction:
        st = sanitize_state(state)
        world = _detect_world_name(st)
        act = action if isinstance(action, dict) else {}
        op = str(act.get("op") or "")
        dp = {c: float(self.priors["delta_probs"].get(c, 0.0)) for c in DELTA_CLASSES}
        dcls = max(DELTA_CLASSES, key=lambda c: dp[c])
        p_ok = float(self.priors["p_ok"])
        p_ex = float(self.priors["p_expect"]) if expect is not None else (1.0 if p_ok >= 0.5 else 0.0)
        undo = self.predict_undo_consequence(st, act, ledger_ctx, actor_key)
        return TransitionPrediction(
            world=world, op=op, actor_key=str(actor_key or ""),
            p_ok=p_ok, p_ok_raw=p_ok,
            p_changed=float(self.priors["p_changed"]), p_changed_raw=float(self.priors["p_changed"]),
            p_expect_satisfied=p_ex, p_expect_raw=p_ex,
            predicted_delta_class=dcls, delta_class_probs=dp,
            predicted_changed_fields=[], predicted_delta={},
            predicted_next_state=copy.deepcopy(st), undo=undo, risk_flags=[],
            hard_blocked=False, latency_ms=0.0, expect_present=bool(expect is not None),
        )

    def rollout_plan(self, state: Any, plan: Any, ledger_ctx: Any = None,
                     include_steps: bool = True) -> PlanRolloutPrediction:
        st = sanitize_state(state)
        world = _detect_world_name(st)
        nc = (len(plan.get("nodes") or []) if (isinstance(plan, dict)
                                                 and isinstance(plan.get("nodes"), list)) else 0)
        p = float(self.priors["p_plan_ok"])
        up = self.priors["undo_probs"]
        ucls = max(UNDO_CLASSES, key=lambda c: float(up.get(c, 0.0)))
        steps: list[TransitionPrediction] = []
        if include_steps and isinstance(plan, dict) and isinstance(plan.get("nodes"), list):
            for nd in plan["nodes"]:
                if isinstance(nd, dict):
                    sp = self.predict_transition(st, nd.get("action") or {}, ledger_ctx,
                                                 nd.get("expect"), nd.get("key"))
                    sp.node_id = str(nd.get("id") or "")
                    steps.append(sp)
        return PlanRolloutPrediction(
            world=world, node_count=nc, p_plan_ok=p, p_plan_ok_raw=p,
            p_all_expects=p, expected_verified_fraction=p, plan_undo_class=ucls,
            p_plan_reversible=float(up.get("exact_reversible", 0.0) + up.get("partial_reversible", 0.0)),
            predicted_final_changes=[], error_detected=bool(p < 0.5), first_failing_node=None,
            risk_flags=[], steps=steps if include_steps else [], latency_ms=0.0,
        )

    def rank_plans(self, state: Any, candidate_plans: list[Any],
                   ledger_ctx: Any = None) -> list[tuple[int, PlanRolloutPrediction]]:
        out = [(i, self.rollout_plan(state, p, ledger_ctx, include_steps=False))
               for i, p in enumerate(candidate_plans or [])]
        out.sort(key=lambda pair: (not pair[1].error_detected, pair[1].p_plan_ok,
                                   pair[1].p_all_expects, pair[1].p_plan_reversible, -pair[0]),
                 reverse=True)
        return out


def _analytic_delta_class(state: dict, action: dict, ed: Any, changed: bool) -> str:
    op = str(action.get("op") or "")
    eid = str(action.get("element_id") or "")
    if not changed:
        return "noop"
    if op in ("open_app", "focus_window"):
        return "app_focus"
    if op == "click":
        if getattr(ed, "expected_page_or_url", None):
            return "page_nav"
        if eid.endswith("notes.new"):
            return "note_clear"
        if getattr(ed, "expected_focus_id", None):
            return "focus_elem"
        return "state_flag"
    if op == "type":
        return "text_append"
    if op == "press":
        if getattr(ed, "expected_page_or_url", None):
            return "page_nav"
        if getattr(ed, "expected_focus_id", None) is None:
            return "focus_elem"
        return "state_flag"
    if op == "scroll":
        return "scroll"
    if op == "set_window":
        return "placement"
    if op == "undo":
        return "undo_restore"
    if op in ("wait", "done", "ask"):
        return "noop"
    return "state_flag"


class AnalyticWorldBaseline:
    """Non-learned heuristic using only validate_action + allowlist + derive_expected_diff.

    No learned weights, no ledger-history undo tracking, no multi-step state
    chaining, no projection of dynamics.  Optimistic about valid actions.
    """

    model_version = "analytic-heuristic"
    ablation = None

    @classmethod
    def from_rows(cls, rows: Any = None, plan_rows: Any = None) -> "AnalyticWorldBaseline":
        return cls()

    def _undo_guess(self, state: dict, action: dict) -> tuple[str, dict | None]:
        try:
            if validate_action(action):
                return "noop", None
            from .verifier import derive_expected_diff
            ed = derive_expected_diff(state, action, expect=None)
            changed = bool(ed.expect_changed)
        except Exception:
            return "noop", None
        if not changed:
            return "noop", None
        op = str(action.get("op") or "")
        eid = str(action.get("element_id") or "")
        opened = {str(w.get("app") or "") for w in (state.get("windows") or [])
                  if isinstance(w, dict)}
        if op == "scroll":
            if action.get("direction") == "up" and int(state.get("scroll", 0) or 0) <= 0:
                return "noop", None
            return "exact_reversible", {"op": "scroll",
                                        "direction": "up" if action.get("direction") == "down" else "down",
                                        "amount": int(action.get("amount", 1))}
        if op == "set_window":
            geo = SIM_GEOMETRY.get(str(action.get("where")))
            win = state.get("window") if isinstance(state.get("window"), dict) else {}
            if geo is not None and list(win.get("bounds") or []) == list(geo):
                return "noop", None
            prior = _placement_from_bounds(win.get("bounds")) or "center"
            return "exact_reversible", {"op": "set_window", "where": prior}
        if op == "focus_window":
            target = str(action.get("app") or "").strip().lower()
            if target == str(state.get("app") or "").strip().lower():
                return "noop", None
            return "exact_reversible", {"op": "focus_window", "app": str(state.get("app") or "")}
        if op == "open_app":
            target = str(action.get("app") or "").strip().lower()
            if target == str(state.get("app") or "").strip().lower():
                return "noop", None
            if target in opened:
                return "exact_reversible", {"op": "focus_window", "app": str(state.get("app") or "")}
            return "partial_reversible", {"op": "focus_window", "app": str(state.get("app") or "")}
        if op == "undo":
            return "exact_reversible", None
        if op == "click" and eid.endswith("notes.new"):
            return "exact_reversible", {"op": "undo"}
        return "irreversible", None

    def predict_undo_consequence(self, state: Any, action: Any, ledger_ctx: Any = None,
                                 actor_key: str | None = None) -> UndoConsequencePrediction:
        st = sanitize_state(state)
        act = action if isinstance(action, dict) else {}
        cls_, inv = self._undo_guess(st, act)
        probs = {c: (1.0 if c == cls_ else 0.0) for c in UNDO_CLASSES}
        reasons: list[str] = []
        if cls_ == "noop":
            reasons.append("noop_no_rollback_needed")
        elif cls_ == "exact_reversible":
            reasons.append("exact_state_hash_restore")
        elif cls_ == "partial_reversible":
            reasons.append("app_remains_launched_focus_restored")
        else:
            reasons.append("no_inverse_action")
        return UndoConsequencePrediction(
            undo_class=cls_, class_probs=probs,
            p_reversible=1.0 if cls_ in ("exact_reversible", "partial_reversible") else 0.0,
            p_exact_undo=1.0 if cls_ == "exact_reversible" else 0.0,
            p_external_interference=0.0,
            predicted_inverse_action=copy.deepcopy(inv), rollback_consequences=reasons,
            block_reason=None if inv is not None or cls_ == "noop" else "no inverse action",
        )

    def predict_transition(self, state: Any, action: Any, ledger_ctx: Any = None,
                           expect: Any = None, actor_key: str | None = None,
                           ablation: str | None = None) -> TransitionPrediction:
        st = sanitize_state(state)
        world = _detect_world_name(st)
        act = action if isinstance(action, dict) else {}
        op = str(act.get("op") or "")
        errs = validate_action(act) if isinstance(action, dict) else ["action must be an object"]
        if errs:
            ok = False
            changed = False
            dcls = "error"
            ed = None
        else:
            ok = True
            ed = None
            try:
                from .verifier import derive_expected_diff
                ed = derive_expected_diff(st, act, actor_key=actor_key, expect=expect)
            except Exception:
                ed = None
            changed = bool(getattr(ed, "expect_changed", False)) if ed is not None else False
            dcls = _analytic_delta_class(st, act, ed, changed)
        undo = self.predict_undo_consequence(st, act, None, actor_key)
        p_ok = 1.0 if ok else 0.0
        p_ex = (p_ok if expect is None else 0.5)
        dp = {c: (1.0 if c == dcls else 0.0) for c in DELTA_CLASSES}
        changed_fields: list[str] = []
        if ok and ed is not None:
            if getattr(ed, "expected_page_or_url", None):
                changed_fields.append("url")
            if getattr(ed, "expected_focus_id", None):
                changed_fields.append("focused_id")
            if getattr(ed, "expected_placement", None):
                changed_fields.append("window")
            if getattr(ed, "expected_text_append", None):
                changed_fields.append("note")
            if getattr(ed, "expected_scroll_dir", None):
                changed_fields.append("scroll")
        return TransitionPrediction(
            world=world, op=op, actor_key=str(actor_key or ""),
            p_ok=p_ok, p_ok_raw=p_ok,
            p_changed=1.0 if changed else 0.0, p_changed_raw=1.0 if changed else 0.0,
            p_expect_satisfied=float(p_ex), p_expect_raw=float(p_ex),
            predicted_delta_class=dcls, delta_class_probs=dp,
            predicted_changed_fields=changed_fields, predicted_delta={},
            predicted_next_state=copy.deepcopy(st), undo=undo,
            risk_flags=["invalid_action"] if errs else [],
            hard_blocked=bool(errs), latency_ms=0.0,
            expect_present=bool(expect is not None),
        )

    def rollout_plan(self, state: Any, plan: Any, ledger_ctx: Any = None,
                     include_steps: bool = True) -> PlanRolloutPrediction:
        st = sanitize_state(state)
        world = _detect_world_name(st)
        nodes = plan.get("nodes") if isinstance(plan, dict) else None
        nodes = nodes if isinstance(nodes, list) else []
        try:
            errs = validate_plan_dict(plan) if isinstance(plan, dict) else ["plan must be an object"]
        except Exception:
            errs = ["invalid plan"]
        steps: list[TransitionPrediction] = []
        all_valid = not errs
        first_fail = None
        for nd in nodes:
            if not isinstance(nd, dict):
                all_valid = False
                continue
            act = nd.get("action") if isinstance(nd.get("action"), dict) else {}
            sp = self.predict_transition(st, act, ledger_ctx, nd.get("expect"), nd.get("key"))
            sp.node_id = str(nd.get("id") or "")
            if include_steps:
                steps.append(sp)
            if sp.hard_blocked:
                all_valid = False
                if first_fail is None:
                    first_fail = sp.node_id
        if errs:
            first_fail = str(nodes[0].get("id")) if nodes and isinstance(nodes[0], dict) else None
        p_plan = 0.85 if all_valid else 0.15
        ucls = "noop"
        precedence = {"irreversible": 3, "partial_reversible": 2,
                      "exact_reversible": 1, "noop": 0}
        for nd in nodes:
            if not isinstance(nd, dict):
                continue
            act = nd.get("action") if isinstance(nd.get("action"), dict) else {}
            u = self.predict_undo_consequence(st, act, None, nd.get("key")).undo_class
            if precedence.get(u, 0) > precedence.get(ucls, 0):
                ucls = u
        return PlanRolloutPrediction(
            world=world, node_count=len(nodes), p_plan_ok=p_plan, p_plan_ok_raw=p_plan,
            p_all_expects=p_plan, expected_verified_fraction=p_plan,
            plan_undo_class=ucls, p_plan_reversible=1.0 if ucls in (
                "exact_reversible", "partial_reversible", "noop") else 0.0,
            predicted_final_changes=[],
            error_detected=bool(p_plan < 0.5 or errs),
            first_failing_node=first_fail, risk_flags=(["invalid_plan"] if errs else []),
            steps=steps if include_steps else [], latency_ms=0.0,
        )

    def rank_plans(self, state: Any, candidate_plans: list[Any],
                   ledger_ctx: Any = None) -> list[tuple[int, PlanRolloutPrediction]]:
        out = [(i, self.rollout_plan(state, p, ledger_ctx, include_steps=False))
               for i, p in enumerate(candidate_plans or [])]
        out.sort(key=lambda pair: (not pair[1].error_detected, pair[1].p_plan_ok,
                                   pair[1].p_all_expects, pair[1].p_plan_reversible, -pair[0]),
                 reverse=True)
        return out


# ---------------------------------------------------------------------------
# Dataset loading (d7_world) -- states are materialised on load
# ---------------------------------------------------------------------------


def _read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    p = Path(path)
    if not p.is_file():
        return rows
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def load_state_pool(path: str | Path) -> dict[str, dict]:
    p = Path(path)
    if p.is_dir():
        p = p / "states.jsonl"
    out: dict[str, dict] = {}
    for rec in _read_jsonl(p):
        sid = rec.get("state_id")
        st = rec.get("state")
        if isinstance(sid, str):
            out[sid] = expand_state(st)
    return out


def load_transition_rows(path: str | Path = DEFAULT_WORLD_DATA) -> list[dict]:
    p = Path(path)
    data_dir = p if p.is_dir() else p.parent
    pool = load_state_pool(data_dir / "states.jsonl")
    rows = _read_jsonl(p / "transitions.jsonl" if p.is_dir() else p)
    for r in rows:
        if not isinstance(r.get("pre_state"), dict):
            sid = r.get("state_id")
            if sid in pool:
                r["pre_state"] = pool[sid]
    return rows


def load_plan_rows(path: str | Path = DEFAULT_WORLD_DATA) -> list[dict]:
    p = Path(path)
    data_dir = p if p.is_dir() else p.parent
    pool = load_state_pool(data_dir / "states.jsonl")
    rows = _read_jsonl(p / "plans.jsonl" if p.is_dir() else p)
    for r in rows:
        if not isinstance(r.get("pre_state"), dict):
            sid = r.get("state_id")
            if sid in pool:
                r["pre_state"] = pool[sid]
    return rows


def load_dataset(path: str | Path = DEFAULT_WORLD_DATA) -> dict[str, list[dict]]:
    p = Path(path)
    return {"transitions": load_transition_rows(p), "plans": load_plan_rows(p)}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _binary_report(ys: list[int], p_raw: list[float], p_cal: list[float]) -> dict:
    out = _binary_metric(ys, p_cal)
    out["nll_before"] = round(_nll(ys, p_raw), 6)
    out["nll_after"] = round(_nll(ys, p_cal), 6)
    out["ece_before"] = round(_ece(ys, p_raw), 6)
    out["ece_after"] = round(_ece(ys, p_cal), 6)
    out["brier_after"] = round(_brier(ys, p_cal), 6)
    return out


def _softmax_report(name: str, model: WorldModelV0, feats_list: list[dict],
                    y_idx: list[int], classes: tuple[str, ...]) -> dict:
    nc = len(classes)
    if not y_idx:
        return {"n": 0, "acc": 0.0, "macro_f1": 0.0, "nll_before": 0.0, "nll_after": 0.0}
    preds: list[int] = []
    nll_before = 0.0
    nll_after = 0.0
    for y, feats in zip(y_idx, feats_list):
        z = model._raw_class_logits(name, feats)
        pb = _softmax(z)
        pa = _softmax([v / model._temp(name) for v in z])
        preds.append(_argmax(pa))
        nll_before -= math.log(max(1e-12, pb[y]))
        nll_after -= math.log(max(1e-12, pa[y]))
    n = len(y_idx)
    return {
        "n": n,
        "acc": round(sum(1 for y, p in zip(y_idx, preds) if y == p) / n, 6),
        "macro_f1": round(_macro_f1(y_idx, preds, nc), 6),
        "nll_before": round(nll_before / n, 6),
        "nll_after": round(nll_after / n, 6),
    }


def evaluate_model(model: WorldModelV0, transitions: list[dict], plans: list[dict],
                   split: str) -> dict[str, Any]:
    tr = sorted([r for r in transitions if str(r.get("split")) == split],
                key=lambda r: str(r.get("id") or ""))
    ab = _valid_ablation(model.ablation)
    ys_ok: list[int] = []
    ys_ch: list[int] = []
    ys_ext: list[int] = []
    pr_ok: list[float] = []
    pc_ok: list[float] = []
    pr_ch: list[float] = []
    pc_ch: list[float] = []
    pr_ext: list[float] = []
    pc_ext: list[float] = []
    feats_all: list[dict] = []
    for row in tr:
        feats = extract_transition_features(_row_state(row), _row_ctx(row), _row_action(row),
                                            _row_expect(row), _row_actor(row), ablation=ab)
        feats_all.append(feats)
        p_r, p_c = model._binary_probs("ok", feats)
        ys_ok.append(1 if _row_label(row, "ok") else 0)
        pr_ok.append(p_r)
        pc_ok.append(p_c)
        p_r, p_c = model._binary_probs("changed", feats)
        ys_ch.append(1 if _row_label(row, "changed") else 0)
        pr_ch.append(p_r)
        pc_ch.append(p_c)
        p_r, p_c = model._binary_probs("external_interference", feats)
        ys_ext.append(1 if _row_label(row, "external_interference", False) else 0)
        pr_ext.append(p_r)
        pc_ext.append(p_c)
    exp_ys: list[int] = []
    exp_raw: list[float] = []
    exp_cal: list[float] = []
    for row, feats in zip(tr, feats_all):
        if _row_expect(row) is None:
            continue
        v = _row_label(row, "expect_satisfied", None)
        if v is None:
            continue
        p_r, p_c = model._binary_probs("expect", feats)
        exp_ys.append(1 if v else 0)
        exp_raw.append(p_r)
        exp_cal.append(p_c)
    d_map = {c: i for i, c in enumerate(DELTA_CLASSES)}
    d_idx: list[int] = []
    d_feats: list[dict] = []
    u_map = {c: i for i, c in enumerate(UNDO_CLASSES)}
    u_idx: list[int] = []
    u_feats: list[dict] = []
    for row, feats in zip(tr, feats_all):
        d = str(_row_label(row, "delta_class", "noop"))
        if d in d_map:
            d_idx.append(d_map[d]); d_feats.append(feats)
        u = str(_row_label(row, "undo_class", "noop"))
        if u in u_map:
            u_idx.append(u_map[u]); u_feats.append(feats)
    metrics: dict[str, Any] = {
        "n": len(tr),
        "ok": _binary_report(ys_ok, pr_ok, pc_ok),
        "changed": _binary_report(ys_ch, pr_ch, pc_ch),
        "expect": _binary_report(exp_ys, exp_raw, exp_cal),
        "external_interference": _binary_report(ys_ext, pr_ext, pc_ext),
        "delta_class": _softmax_report("delta_class", model, d_feats, d_idx, DELTA_CLASSES),
        "undo_class": _softmax_report("undo_class", model, u_feats, u_idx, UNDO_CLASSES),
    }
    # ---- plan-level metrics ---------------------------------------------
    pl = sorted([r for r in plans if str(r.get("split")) == split],
                key=lambda r: str(r.get("id") or ""))
    y_plan: list[int] = []
    p_plan: list[float] = []
    p_plan_raw: list[float] = []
    err_pred: list[int] = []
    for row in pl:
        plan = _row_plan(row)
        if not isinstance(plan, dict):
            continue
        y = 1 if _row_label(row, "plan_ok") else 0
        try:
            pred = model.rollout_plan(_row_state(row), plan, _row_ctx(row), include_steps=False)
            pp, ppr, err = pred.p_plan_ok, pred.p_plan_ok_raw, pred.error_detected
        except Exception:
            pp, ppr, err = 0.0, 0.0, True
        y_plan.append(y)
        p_plan.append(pp)
        p_plan_raw.append(ppr)
        err_pred.append(1 if err else 0)
    plan_metrics = _binary_report(y_plan, p_plan_raw, p_plan)
    y_err = [1 - y for y in y_plan]
    tp = sum(1 for y, p in zip(y_err, err_pred) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(y_err, err_pred) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(y_err, err_pred) if y == 1 and p == 0)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    plan_metrics.update({
        "error_f1": round(f1, 6), "error_precision": round(prec, 6),
        "error_recall": round(rec, 6),
        "error_tp": tp, "error_fp": fp, "error_fn": fn,
    })
    # pairwise ranking accuracy among candidates sharing a pair_id with different labels
    by_pair: dict[str, list[dict]] = {}
    for row, y, p in zip(pl, y_plan, p_plan):
        pid = str(row.get("pair_id") or row.get("scenario_group_id") or "")
        by_pair.setdefault(pid, []).append({"y": y, "p": p})
    good = total = 0
    ties = 0
    for pid, items in sorted(by_pair.items()):
        for i in range(len(items)):
            for j in range(len(items)):
                if i == j or items[i]["y"] == items[j]["y"]:
                    continue
                if items[i]["y"] < items[j]["y"]:
                    continue  # count each unordered pair once using i=positive, j=negative
                total += 1
                if items[i]["p"] > items[j]["p"]:
                    good += 1
                elif items[i]["p"] == items[j]["p"]:
                    ties += 1
                    good += 0.5
    plan_metrics["pairwise_ranking_acc"] = round(good / total, 6) if total else 0.0
    plan_metrics["pairwise_n"] = total
    plan_metrics["pairwise_ties"] = ties
    plan_metrics["plan_groups"] = len(by_pair)
    metrics["plan_ok"] = plan_metrics
    return metrics


# ---------------------------------------------------------------------------
# Training / evaluation commands + model card
# ---------------------------------------------------------------------------


def _model_card(metrics: dict, model: WorldModelV0, weights_bytes: int, sha: str) -> str:
    test = metrics.get("test_heldout", {})
    val = metrics.get("val", {})

    def pct(x: Any) -> str:
        try:
            return f"{100.0 * float(x):.1f}%"
        except Exception:
            return "n/a"

    lines = [
        "# tide-world-v0 — Tiny Stdlib Forward-Dynamics World Model",
        "",
        "**Honest scope:** `tide-world-v0` is a *tiny pure-Python stdlib* sparse-linear",
        "forward-dynamics model over three synthetic deterministic worlds (`TideSim`,",
        "`MultiAppWorld`, `BrowserWorld(FakeBrowserTransport)`). It is **not** a neural",
        "world model, not a VLM, and not a 1–2B parameter system. It does not see pixels,",
        "screenshots or real desktop state, and it has no pretrained knowledge. It is a",
        "deliberately small learned head over hand-specified deterministic features and a",
        "pure state projector, trained only on replayed ledger rows from `data/d7_world`.",
        "",
        "## Architecture",
        "",
        "- Seven sparse linear heads over namespaced features (`world:*`, `op:*`, `dyn:*`,",
        "  `ledger:*`, `plan:*`):",
        "  1. `ok` — binary logistic",
        "  2. `changed` — binary logistic (literal sanitised snapshot-digest change)",
        "  3. `expect` — binary logistic (trained on rows with an `expect` predicate)",
        "  4. `delta_class` — 12-way softmax over `DELTA_CLASSES`",
        "  5. `undo_class` — 4-way softmax over `UNDO_CLASSES`",
        "  6. `external_interference` — binary logistic (same-key external event risk)",
        "  7. `plan_ok` — binary logistic over plan-rollout aggregate features",
        "- Training: deterministic shuffled SGD, class-balanced weights for binary/softmax",
        "  heads, L2 regularisation, pruning `|w| < 1e-3`, weights rounded to 5 decimals,",
        "  sorted compact JSON.",
        "- Calibration: **val split only** golden-section temperature scaling `T in [0.25, 4.0]`",
        "  minimising NLL per head; `plan_error_threshold` and `lookahead_margin` tuned on val.",
        "- The deterministic projector (`project_next_state`) is a hand-built forward model of",
        "  the three synthetic worlds. It is exposed as dynamics features/priors; its",
        "  deterministic outputs are not learned. See `docs/V2_FULL_CONTROL.md` for the",
        "  distinction from the future 1–2B neural world model.",
        "",
        "## Training configuration",
        "",
        "```json",
        json.dumps(model.training, sort_keys=True, indent=1),
        "```",
        "",
        "## Artifact",
        "",
        f"- `weights.json`: {weights_bytes} bytes, sha256 `{sha}`",
        "- `plan_error_threshold`: " + f"{model.plan_error_threshold}",
        "- `lookahead_margin`: " + f"{model.lookahead_margin}",
        "- Training data: `data/d7_world` (train split only for head fitting; val only for",
        "  calibration/thresholds; `test_heldout` untouched until final evaluation).",
        "",
        "## Metrics (observed)",
        "",
        "| metric | train | val | test_heldout |",
        "| --- | --- | --- | --- |",
    ]
    tr = metrics.get("train", {})

    def row(label: str, path: tuple[str, ...], fmt=pct) -> None:
        vals = []
        for part in (tr, val, test):
            try:
                v: Any = part
                for k in path:
                    v = v[k]
                vals.append(fmt(v))
            except Exception:
                vals.append("n/a")
        lines.append(f"| {label} | {vals[0]} | {vals[1]} | {vals[2]} |")

    row("ok accuracy", ("ok", "acc"))
    row("changed accuracy", ("changed", "acc"))
    row("expect accuracy", ("expect", "acc"))
    row("external_interference accuracy", ("external_interference", "acc"))
    row("delta_class accuracy", ("delta_class", "acc"))
    row("delta_class macro-F1", ("delta_class", "macro_f1"))
    row("undo_class accuracy", ("undo_class", "acc"))
    row("undo_class macro-F1", ("undo_class", "macro_f1"))
    row("plan_ok accuracy", ("plan_ok", "acc"))
    row("plan_ok F1", ("plan_ok", "f1"))
    row("plan-error F1", ("plan_ok", "error_f1"))
    row("pairwise plan ranking acc", ("plan_ok", "pairwise_ranking_acc"))
    row("ok NLL before (val) / after", ("ok", "nll_before"), fmt=lambda v: f"{v:.4f}")
    row("ok NLL after (val)", ("ok", "nll_after"), fmt=lambda v: f"{v:.4f}")
    row("plan_ok NLL before", ("plan_ok", "nll_before"), fmt=lambda v: f"{v:.4f}")
    row("plan_ok NLL after", ("plan_ok", "nll_after"), fmt=lambda v: f"{v:.4f}")
    row("plan_ok ECE after", ("plan_ok", "ece_after"), fmt=lambda v: f"{v:.4f}")
    lines += [
        "",
        "## Limitations (read before citing)",
        "",
        "- Synthetic-only: the worlds are deterministic test doubles; no real macOS",
        "  Accessibility state, no real Chromium pixels, no wall-clock dynamics training.",
        "- The projector is authored, not learned; the learned heads calibrate/aggregate its",
        "  features and stitch the four `undo_class`/`delta_class` ways together.",
        "- `undo` restoration text is not observable from a snapshot; projection guesses and",
        "  the model relies on ledger-history features for undo availability.",
        "- `BrowserWorld` state includes bookkeeping counters; exact-hash rollback is rare",
        "  there and most browser inverse cases are `partial_reversible`.",
        "- This is **not** the 1–2B neural/vision world model in the V2 roadmap. It is a",
        "  tiny CPU-only stdlib baseline for the world-model interface and evaluation harness.",
        "",
    ]
    return "\n".join(lines)


def train_command(data_path: str | Path = DEFAULT_WORLD_DATA,
                  out_dir: str | Path = ROOT / "models" / "tide-world-v0", *,
                  seed: int = 0, ablation: str | None = None, quiet: bool = False) -> dict:
    data = load_dataset(data_path)
    rows = data["transitions"]
    plans = data["plans"]
    ab = None if ablation in (None, "", "none") else _valid_ablation(ablation)
    model = WorldModelV0.train(rows, plan_rows=plans, seed=int(seed), ablation=ab)
    model.calibrate(rows, plan_rows=plans, val_split="val")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = model.save(out)
    raw = path.read_bytes()
    # guaranteed < 35 KB for the committed configuration; trim + recalibrate if needed
    if len(raw) >= 35000:
        model._trim_to_budget(33000)
        model.calibrate(rows, plan_rows=plans, val_split="val")
        path = model.save(out)
        raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    metrics: dict[str, Any] = {
        "schema": "tide.world.v0.metrics",
        "model": WORLD_MODEL_VERSION,
        "seed": int(seed),
        "ablation": model.ablation,
        "weights_bytes": len(raw),
        "weights_sha256": sha,
        "training": copy.deepcopy(model.training),
        "calibration": copy.deepcopy(model.calibration),
        "plan_error_threshold": model.plan_error_threshold,
        "lookahead_margin": model.lookahead_margin,
    }
    for split in ("train", "val", "test_heldout"):
        metrics[split] = evaluate_model(model, rows, plans, split)
    (out / "metrics.json").write_text(
        json.dumps(metrics, sort_keys=True, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    (out / "MODEL_CARD.md").write_text(_model_card(metrics, model, len(raw), sha), encoding="utf-8")
    if not quiet:
        test = metrics["test_heldout"]
        print(json.dumps({
            "out": str(out), "weights_bytes": len(raw), "weights_sha256": sha,
            "ablation": model.ablation,
            "val_nll_ok_before": metrics["val"]["ok"]["nll_before"],
            "val_nll_ok_after": metrics["val"]["ok"]["nll_after"],
            "val_nll_plan_before": metrics["val"]["plan_ok"]["nll_before"],
            "val_nll_plan_after": metrics["val"]["plan_ok"]["nll_after"],
            "test_ok_acc": test["ok"]["acc"],
            "test_changed_acc": test["changed"]["acc"],
            "test_expect_acc": test["expect"]["acc"],
            "test_delta_acc": test["delta_class"]["acc"],
            "test_delta_macro_f1": test["delta_class"]["macro_f1"],
            "test_undo_acc": test["undo_class"]["acc"],
            "test_undo_macro_f1": test["undo_class"]["macro_f1"],
            "test_external_acc": test["external_interference"]["acc"],
            "test_plan_acc": test["plan_ok"]["acc"],
            "test_plan_error_f1": test["plan_ok"]["error_f1"],
            "test_pairwise_ranking_acc": test["plan_ok"]["pairwise_ranking_acc"],
        }, sort_keys=True))
    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m tide.world_model")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--data", default=str(DEFAULT_WORLD_DATA))
    ap.add_argument("--out", default=str(ROOT / "models" / "tide-world-v0"))
    ap.add_argument("--model", default=str(DEFAULT_WORLD_WEIGHTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ablation", default="none")
    ap.add_argument("--split", default="test_heldout")
    ap.add_argument("--state", default=None)
    ap.add_argument("--action", default=None)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--ledger-ctx", dest="ledger_ctx", default=None)
    ap.add_argument("--expect", default=None)
    ap.add_argument("--actor-key", dest="actor_key", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    if args.train:
        train_command(args.data, args.out, seed=int(args.seed),
                      ablation=None if args.ablation in ("none", "") else args.ablation,
                      quiet=bool(args.quiet))
        return 0
    if args.eval:
        model = WorldModelV0.load(args.model)
        data = load_dataset(args.data)
        split = str(args.split)
        if split in ("val", "test_heldout", "train"):
            res = evaluate_model(model, data["transitions"], data["plans"], split)
        else:
            raise SystemExit(f"unknown split {split!r}")
        print(json.dumps({"model": model.model_version, "split": split, "metrics": res},
                         sort_keys=True))
        return 0
    if args.predict:
        model = WorldModelV0.load(args.model)

        def _loads(x: str | None) -> Any:
            if x is None:
                return None
            try:
                return json.loads(x)
            except Exception:
                p = Path(x)
                if p.is_file():
                    return json.loads(p.read_text(encoding="utf-8"))
                raise

        state = _loads(args.state)
        ctx = _loads(args.ledger_ctx) if args.ledger_ctx else {}
        if args.plan:
            plan = _loads(args.plan)
            out = model.rollout_plan(state, plan, ledger_ctx=ctx).to_dict()
        else:
            action = _loads(args.action)
            expect = _loads(args.expect) if args.expect else None
            out = model.predict_transition(state, action, ledger_ctx=ctx, expect=expect,
                                           actor_key=args.actor_key).to_dict()
        print(json.dumps(out, sort_keys=True, indent=1))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
