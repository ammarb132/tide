"""tide.verifier — expected-diff synthesis + calibrated stdlib verifier v0.

Pure standard library.  ``derive_expected_diff`` turns a pre-state and an
action into the state delta the protocol says should happen.  The declarative
``expect`` predicate is evaluated without a running simulator by projecting a
``tide.state.v0`` snapshot (or by using the live ``goal_view`` when supplied).
``extract_verifier_features`` compares that expected delta with the observed
delta, causal ledger events, regression signals and declarative expect.

``VerifierV0`` is a tiny sparse linear logistic verifier trained by
deterministic shuffled SGD, temperature-scaled and threshold-calibrated on the
validation split only.  It is a lightweight model, not a neural VLM, and all
default training data comes from deterministic synthetic worlds.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .ledger import _diff
from .protocol import Outcome, validate_action
from .sim import GEOMETRY
from .tasks import goal_ok

VERSION = "tide-verifier-v0"
WEIGHTS_SCHEMA = "tide.verifier.v0.weights"
METRICS_SCHEMA = "tide.verifier.v0.metrics"
VERIFIER_MODES = ("off", "advisory", "strict")
VERIFIER_ERROR = "learned verifier rejected state delta"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "models" / "tide-verifier-v0" / "weights.json"
DEFAULT_DATA = ROOT / "data" / "d3_verifier" / "examples.jsonl"

_CHANGE_OPS = frozenset({
    "open_app", "focus_window", "click", "type", "press", "scroll",
    "set_window", "undo",
})
_NOOP_OPS = frozenset({"wait", "done"})
_APPS_MULTI = ("chrome", "safari", "notes", "calendar", "mail")
_BROWSER_PAGE_TITLES = {
    "Home": "home", "Docs": "docs", "Install": "install", "CLI reference": "cli",
    "Pricing": "pricing", "Videos": "videos", "Watch": "watch-a",
    "Search": "search", "Feedback": "feedback", "Notes": "notes",
    "Calendar": "calendar", "Shop": "shop", "Settings": "settings",
    "Sign up": "signup",
}


# ---------------------------------------------------------------------------
# Expected diff
# ---------------------------------------------------------------------------


@dataclass
class ExpectedDiff:
    op: str
    target_surface: str | None = None
    expect_changed: bool = False
    expected_app: str | None = None
    expected_page_or_url: str | None = None
    expected_element_id: str | None = None
    expected_focus_id: str | None = None
    expected_text_append: str | None = None
    expected_scroll_dir: str | None = None
    expected_scroll_amount: int | None = None
    expected_placement: str | None = None
    expected_bounds: list[int] | None = None
    expect_predicate: dict | None = None

    def to_dict(self) -> dict:
        return {
            "op": self.op,
            "target_surface": self.target_surface,
            "expect_changed": bool(self.expect_changed),
            "expected_app": self.expected_app,
            "expected_page_or_url": self.expected_page_or_url,
            "expected_element_id": self.expected_element_id,
            "expected_focus_id": self.expected_focus_id,
            "expected_text_append": self.expected_text_append,
            "expected_scroll_dir": self.expected_scroll_dir,
            "expected_scroll_amount": self.expected_scroll_amount,
            "expected_placement": self.expected_placement,
            "expected_bounds": list(self.expected_bounds) if self.expected_bounds is not None else None,
            "expect_predicate": copy.deepcopy(self.expect_predicate),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ExpectedDiff":
        return cls(
            op=str(d.get("op", "")),
            target_surface=d.get("target_surface"),
            expect_changed=bool(d.get("expect_changed", False)),
            expected_app=d.get("expected_app"),
            expected_page_or_url=d.get("expected_page_or_url"),
            expected_element_id=d.get("expected_element_id"),
            expected_focus_id=d.get("expected_focus_id"),
            expected_text_append=d.get("expected_text_append"),
            expected_scroll_dir=d.get("expected_scroll_dir"),
            expected_scroll_amount=d.get("expected_scroll_amount"),
            expected_placement=d.get("expected_placement"),
            expected_bounds=list(d["expected_bounds"]) if d.get("expected_bounds") is not None else None,
            expect_predicate=copy.deepcopy(d.get("expect_predicate")),
        )


def _world_kind(state: dict) -> str:
    state = state if isinstance(state, dict) else {}
    bundle = str(state.get("bundle") or "")
    window_ids = [str(w.get("id") or "") for w in state.get("windows") or [] if isinstance(w, dict)]
    if bundle == "chromium" or any(i.startswith("w-tab") for i in window_ids):
        return "browser"
    if any(i.startswith("w-") for i in window_ids):
        return "multi"
    if str(state.get("app") or "") in ("chrome", "safari", "calendar", "mail"):
        return "multi"
    return "sim"


def _safe_element(state: dict, eid: str | None) -> dict | None:
    """Return a sanitized element copy; secure ``value`` is never read."""
    if not eid:
        return None
    for el in (state or {}).get("elements", []) or []:
        if not isinstance(el, dict) or el.get("id") != eid:
            continue
        secure = el.get("secure") is True
        return {
            "id": str(el.get("id")),
            "role": str(el.get("role", "")),
            "label": str(el.get("label", "")),
            "bounds": list(el.get("bounds", []) or []),
            "enabled": el.get("enabled") is not False,
            "focused": bool(el.get("focused", False)),
            "actions": list(el.get("actions", []) or []),
            "secure": secure,
            "value": None if secure else el.get("value"),
        }
    return None


def _surface_prefix(eid: str | None, state: dict) -> str | None:
    if not isinstance(eid, str) or "." not in eid:
        return None
    head = eid.split(".", 1)[0]
    known: set[str] = set()
    for w in (state or {}).get("windows", []) or []:
        if not isinstance(w, dict):
            continue
        wid = str(w.get("id") or "")
        if wid.startswith("w-"):
            known.add(wid[2:])
        if w.get("app"):
            known.add(str(w["app"]))
    if head in known or head in _APPS_MULTI or head.startswith("tab_"):
        return head
    return None


def _surface_of(state: dict, action: dict, actor_key: str | None) -> str | None:
    kind = _world_kind(state)
    if actor_key:
        return str(actor_key)
    eid = action.get("element_id")
    prefix = _surface_prefix(eid if isinstance(eid, str) else None, state)
    if prefix:
        return prefix
    app = action.get("app")
    if isinstance(app, str) and app.strip():
        return app.strip().lower()
    focused = (state or {}).get("focused_id")
    prefix = _surface_prefix(focused if isinstance(focused, str) else None, state)
    if prefix:
        return prefix
    if kind == "sim":
        return str((state or {}).get("app") or "") or None
    if kind == "browser":
        for w in (state or {}).get("windows", []) or []:
            if isinstance(w, dict) and w.get("focused"):
                return str(w.get("app") or str(w.get("id") or "")[2:])
        ws = [w for w in (state or {}).get("windows", []) or [] if isinstance(w, dict)]
        return str(ws[0].get("app") or str(ws[0].get("id") or "")[2:]) if ws else None
    return str((state or {}).get("app") or "") or None


def _browser_page_for(eid: str) -> str | None:
    suffix = eid.split(".", 1)[-1]
    table = {
        "nav-home": "home", "nav-docs": "docs", "nav-pricing": "pricing",
        "nav-videos": "videos", "nav-feedback": "feedback", "nav-notes": "notes",
        "nav-shop": "shop", "nav-settings": "settings",
        "home-video-a": "watch-a", "home-video-b": "watch-b", "home-video-c": "watch-c",
        "docs-install": "install", "docs-cli": "cli", "pricing-choose": "signup",
        "result-1": "watch-a", "result-2": "watch-b",
        "video-a": "watch-a", "video-b": "watch-b", "video-c": "watch-c",
    }
    return table.get(suffix)


def _click_page_target(eid: str, action: dict, state: dict) -> str | None:
    suffix = eid.split(".", 1)[-1] if "." in eid else eid
    # TideSim/MultiApp ids are dot-separated (``browser.nav.docs``), while
    # BrowserWorld ids are surface-prefixed with hyphenated controls
    # (``tab_a.nav-docs``).  Normalise the former to the control suffix.
    suffix = suffix.replace(".", "-")
    if suffix.startswith("nav-") and suffix not in ("nav-search",):
        page = suffix[4:]
        if page in ("home", "docs", "pricing", "videos", "feedback", "notes", "shop", "settings", "news"):
            return page
    if suffix in ("open-docs", "docs-install", "docs-cli", "pricing-choose", "home-video-a",
                  "home-video-b", "home-video-c", "result-1", "result-2", "video-a",
                  "video-b", "video-c", "nav-home", "nav-docs", "nav-pricing",
                  "nav-videos", "nav-feedback", "nav-notes", "nav-shop", "nav-settings"):
        return _browser_page_for(suffix) or {"open-docs": "docs", "docs-install": "install",
                                              "docs-cli": "cli", "pricing-choose": "signup"}.get(suffix)
    if suffix == "browser.nav.home":
        return "home"
    if suffix in ("browser.nav.docs", "browser.open-docs"):
        return "docs"
    if suffix == "browser.nav.pricing":
        return "pricing"
    return None


def derive_expected_diff(
    before_state: dict,
    action: dict,
    *,
    actor_key: str | None = None,
    expect: dict | None = None,
) -> ExpectedDiff:
    """Derive the state delta an action is expected to produce."""
    before = before_state if isinstance(before_state, dict) else {}
    act = action if isinstance(action, dict) else {}
    op = str(act.get("op", ""))
    kind = _world_kind(before)
    surface = _surface_of(before, act, actor_key)
    ed = ExpectedDiff(
        op=op,
        target_surface=surface,
        expect_changed=op in _CHANGE_OPS,
        expect_predicate=copy.deepcopy(expect) if isinstance(expect, dict) else None,
    )

    if op in ("open_app", "focus_window"):
        app = str(act.get("app") or "").strip().lower()
        if kind == "browser" and app in ("browser", "chromium", "tide"):
            ed.expected_app = actor_key or surface or app
        else:
            ed.expected_app = app or None
        ed.expected_focus_id = None

    elif op == "click":
        eid = str(act.get("element_id") or "")
        ed.expected_element_id = eid or None
        el = _safe_element(before, eid)
        if el is None:
            return ed
        if el.get("secure") is True:
            ed.expected_focus_id = None
            ed.expect_changed = True
            return ed
        page = _click_page_target(eid, act, before)
        if page is not None:
            ed.expected_page_or_url = page
        elif el.get("role") == "textbox" or "type" in (el.get("actions") or []):
            ed.expected_focus_id = eid
        elif eid.endswith("notes.new") or eid.endswith("note-clear"):
            ed.expected_element_id = eid
            ed.expected_focus_id = None
        elif eid.endswith("calendar.save") or eid.endswith("calendar.title"):
            ed.expected_element_id = eid
        else:
            ed.expected_element_id = eid
        if eid.endswith("browser.search"):
            ed.expected_focus_id = eid

    elif op == "type":
        eid = act.get("element_id") or before.get("focused_id")
        eid = str(eid) if eid is not None else None
        ed.expected_element_id = eid
        el = _safe_element(before, eid)
        if el is not None and el.get("secure") is True:
            # Never copy payload/value material for a secure target.
            ed.expected_text_append = None
            ed.expected_focus_id = None
            return ed
        ed.expected_text_append = str(act.get("text") or "") or None
        ed.expected_focus_id = eid

    elif op == "press":
        key = str(act.get("key") or "").strip().lower()
        focused = before.get("focused_id")
        focused = str(focused) if isinstance(focused, str) else None
        if key in ("enter", "return"):
            prefix = _surface_prefix(focused, before)
            raw = focused.split(".", 1)[-1] if prefix and focused else focused
            if focused and raw and "search" in raw and "nav" not in raw:
                ed.expected_page_or_url = "search"
                ed.expected_element_id = focused
                ed.expected_focus_id = None
            else:
                ed.expect_changed = True
        elif key in ("escape", "esc"):
            ed.expected_focus_id = None
            # Clearing focus is only expected to be observable when focus existed.
            ed.expect_changed = True if before.get("focused_id") is not None else True
        else:
            ed.expect_changed = True

    elif op == "scroll":
        ed.expected_scroll_dir = str(act.get("direction") or "") or None
        try:
            ed.expected_scroll_amount = int(act.get("amount"))
        except (TypeError, ValueError):
            ed.expected_scroll_amount = None
        ed.expect_changed = True

    elif op == "set_window":
        where = str(act.get("where") or "")
        ed.expected_placement = where or None
        geo = GEOMETRY.get(where)
        if geo is not None:
            if kind == "browser":
                ed.expected_bounds = [0, 0, int(geo[2]), int(geo[3])]
            else:
                ed.expected_bounds = [int(x) for x in geo]
        ed.expect_changed = True

    elif op == "undo":
        # The restored value is not in the snapshot; align on the text field changing.
        for el in before.get("elements", []) or []:
            if not isinstance(el, dict) or el.get("secure") is True:
                continue
            eid = str(el.get("id") or "")
            if el.get("role") == "textbox" and (
                eid.endswith("notes.body") or eid.endswith("note-body") or
                eid.endswith("mail.body") or eid.endswith("message-input")
            ):
                ed.expected_element_id = eid
                break
        ed.expect_changed = True

    elif op == "ask":
        ed.expect_changed = False
    elif op in ("wait", "done"):
        ed.expect_changed = False

    return ed


# ---------------------------------------------------------------------------
# State-only goal projection and expect evaluation
# ---------------------------------------------------------------------------


def _placement_from_bounds(bounds: Any) -> str:
    try:
        b = [int(x) for x in list(bounds)[:4]]
    except Exception:
        return "center"
    for name, geo in GEOMETRY.items():
        if list(geo) == b:
            return name
    # BrowserWorld uses [0, 0, w, h] for all placements sharing dimensions.
    dims = {name: [0, 0, int(g[2]), int(g[3])] for name, g in GEOMETRY.items()}
    for name, g in dims.items():
        if g == b:
            return name
    return "center"


def _page_from_url_title(url: Any, title: Any, default: str = "home") -> str:
    if isinstance(url, str) and url:
        raw = url
        if "#" in raw:
            raw = raw.split("#", 1)[1]
            page = raw.split("?", 1)[0]
            if page:
                return page
        elif "tide.test/" in raw:
            tail = raw.split("tide.test/", 1)[1].strip("/")
            if tail:
                return tail.split("/", 1)[0].split("?", 1)[0]
        elif raw.startswith("about:blank"):
            tail = raw[len("about:blank"):].lstrip("#/?")
            if tail:
                return tail.split("?", 1)[0]
    if isinstance(title, str) and title:
        head = title.split(" — ", 1)[0].strip()
        if head.lower() == "results for":
            return "search"
        for key, val in _BROWSER_PAGE_TITLES.items():
            if head.lower() == key.lower():
                return val
        if head and len(head) < 30 and " " not in head:
            return head.lower()
    return default


def _non_secure_values(state: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for el in (state or {}).get("elements", []) or []:
        if not isinstance(el, dict) or el.get("secure") is True:
            continue
        eid = el.get("id")
        if isinstance(eid, str) and el.get("value") is not None:
            out[eid] = el.get("value")
    return out


def _project_state(state: dict) -> dict:
    """Deterministic goal-like projection of a raw ``tide.state.v0`` snapshot."""
    state = state if isinstance(state, dict) else {}
    kind = _world_kind(state)
    vals = _non_secure_values(state)
    out: dict[str, Any] = {}
    for k, v in state.items():
        if k in ("schema", "ts", "elements", "windows", "history", "window"):
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v

    if kind == "sim":
        app = str(state.get("app") or "")
        out["app"] = app
        out["scroll"] = int(state.get("scroll", 0) or 0)
        out["focused_id"] = state.get("focused_id")
        out["note"] = vals.get("notes.body", "") if app == "notes" else ""
        if app == "browser":
            out["query"] = vals.get("browser.search", "")
            out["page"] = _page_from_url_title(state.get("url"), state.get("title"), "home")
        else:
            out["page"] = "home"
            out["query"] = ""
        where = "center"
        win = state.get("window")
        if isinstance(win, dict):
            where = _placement_from_bounds(win.get("bounds"))
        else:
            for w in state.get("windows", []) or []:
                if isinstance(w, dict) and (w.get("app") == app or w.get("focused")):
                    where = _placement_from_bounds(w.get("bounds"))
                    break
        out["placement"] = {app: where}
        out["asked"] = bool(state.get("asked", False))
        return out

    if kind == "multi":
        for app in _APPS_MULTI:
            out[app] = {"opened": False}
        active = None
        for w in state.get("windows", []) or []:
            if not isinstance(w, dict):
                continue
            app = str(w.get("app") or "")
            if not app:
                wid = str(w.get("id") or "")
                app = wid[2:] if wid.startswith("w-") else wid
            if not app:
                continue
            if app == state.get("app") and w.get("focused"):
                active = app
            g = out.setdefault(app, {"opened": False})
            g["opened"] = True
            if w.get("focused"):
                active = active or app
            if isinstance(w.get("goal"), dict):
                for k, v in w["goal"].items():
                    if isinstance(v, (str, int, float, bool)) or v is None:
                        g[k] = v
                    elif isinstance(v, list):
                        g[k] = copy.deepcopy(v)
            title = str(w.get("title") or "")
            url = w.get("url")
            bounds = w.get("bounds")
            if bounds is not None and "placement" not in g:
                g["placement"] = _placement_from_bounds(bounds)
            if app in ("chrome", "safari"):
                if "page" not in g:
                    g["page"] = _page_from_url_title(url, title, "home")
                if "query" not in g and f"{app}.search" in vals:
                    g["query"] = vals.get(f"{app}.search", "")
                if "scroll" not in g and w.get("scroll") is not None:
                    g["scroll"] = int(w.get("scroll") or 0)
                if "focused_id" not in g and w.get("focused_id") is not None:
                    g["focused_id"] = w.get("focused_id")
            elif app == "notes":
                if "note" not in g:
                    g["note"] = vals.get("notes.body", "")
            elif app == "calendar":
                if "event_title" not in g:
                    g["event_title"] = vals.get("calendar.title", "")
            elif app == "mail":
                if "draft" not in g:
                    g["draft"] = vals.get("mail.body", "")
                    g.setdefault("sent", False)
        out["active_app"] = active or str(state.get("app") or "")
        out["asked"] = bool(state.get("asked", False))
        return out

    # BrowserWorld
    out["asked"] = bool(state.get("asked", False))
    active_surface = None
    for w in state.get("windows", []) or []:
        if not isinstance(w, dict):
            continue
        sid = str(w.get("app") or "")
        if not sid:
            wid = str(w.get("id") or "")
            sid = wid[2:] if wid.startswith("w-") else wid
        g = out.get(sid) if isinstance(out.get(sid), dict) else {}
        g["opened"] = True
        if isinstance(w.get("goal"), dict):
            for k, v in w["goal"].items():
                if isinstance(v, (str, int, float, bool)) or v is None:
                    g[k] = v
                elif isinstance(v, list):
                    g[k] = copy.deepcopy(v)
        url = w.get("url") if w.get("url") is not None else (state.get("url") if w.get("focused") else None)
        title = w.get("title") if w.get("title") is not None else (state.get("title") if w.get("focused") else None)
        if "page" not in g:
            g["page"] = _page_from_url_title(url, title, "home")
        if "title" not in g and title is not None:
            g["title"] = title
        if "url" not in g and url is not None:
            g["url"] = url
        if "scroll" not in g:
            g["scroll"] = int((w.get("scroll") if w.get("scroll") is not None else
                               (state.get("scroll") if w.get("focused") else 0)) or 0)
        if "focused_id" not in g:
            f = w.get("focused_id")
            if f is None and w.get("focused"):
                f = state.get("focused_id")
            if isinstance(f, str) and f.startswith(sid + "."):
                f = f[len(sid) + 1:]
            g["focused_id"] = f
        pre = sid + "."
        for eid, val in vals.items():
            if not eid.startswith(pre):
                continue
            rid = eid[len(pre):]
            if rid == "search-q":
                g.setdefault("input_value", val)
            elif rid == "note-body":
                g.setdefault("note", val)
            elif rid == "message-input":
                g.setdefault("message", val)
        if "query" not in g:
            g["query"] = g.get("input_value", "") if g.get("page") == "search" else ""
        if w.get("focused"):
            active_surface = sid
        out[sid] = g
    out["active_surface"] = active_surface or next(iter([k for k in out if k not in ("asked", "active_surface") and isinstance(out.get(k), dict)]), None)
    return out


def _path_get(view: Any, path: str) -> Any:
    cur = view
    for part in str(path).split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
    return cur


def _clause_ratio(expr: Any, view: dict) -> float:
    if not isinstance(expr, dict):
        return 0.0
    if "all" in expr:
        kids = expr.get("all") or []
        return sum(_clause_ratio(k, view) for k in kids) / len(kids) if kids else 0.0
    if "any" in expr:
        kids = expr.get("any") or []
        return sum(_clause_ratio(k, view) for k in kids) / len(kids) if kids else 0.0
    if "not" in expr:
        return 1.0 - _clause_ratio(expr.get("not"), view)
    try:
        return 1.0 if goal_ok(expr, view) else 0.0
    except Exception:
        return 0.0


def _eval_expect_on_state(
    expect: dict,
    after_state: dict,
    *,
    goal_view: dict | None = None,
) -> tuple[bool | None, float]:
    if not isinstance(expect, dict):
        return None, 0.0
    view = goal_view if isinstance(goal_view, dict) else _project_state(after_state)
    try:
        ok = bool(goal_ok(expect, view))
    except Exception:
        ok = False
    return ok, round(float(_clause_ratio(expect, view)), 6)


# ---------------------------------------------------------------------------
# State readers used by feature extraction
# ---------------------------------------------------------------------------


def _active_surface(state: dict) -> str | None:
    state = state if isinstance(state, dict) else {}
    kind = _world_kind(state)
    if kind == "sim":
        return str(state.get("app") or "") or None
    if kind == "browser":
        for w in state.get("windows", []) or []:
            if isinstance(w, dict) and w.get("focused"):
                return str(w.get("app") or str(w.get("id") or "")[2:])
        ws = [w for w in state.get("windows", []) or [] if isinstance(w, dict)]
        return str(ws[0].get("app") or str(ws[0].get("id") or "")[2:]) if ws else None
    for w in state.get("windows", []) or []:
        if isinstance(w, dict) and w.get("focused"):
            return str(w.get("app") or "")
    return str(state.get("app") or "") or None


def _window_for(state: dict, surface: str | None) -> dict | None:
    if not surface:
        return None
    for w in (state or {}).get("windows", []) or []:
        if not isinstance(w, dict):
            continue
        wid = str(w.get("id") or "")
        if w.get("app") == surface or wid == "w-" + surface or wid == surface or wid == "w1":
            return w
    return None


def _surface_value(state: dict, surface: str | None, field: str) -> Any:
    if not surface:
        return None
    kind = _world_kind(state)
    if kind == "sim":
        if field == "page":
            return _page_from_url_title(state.get("url"), state.get("title"), "home")
        if field == "scroll":
            return state.get("scroll")
        if field == "focused_id":
            return state.get("focused_id")
        return state.get(field)
    w = _window_for(state, surface)
    if isinstance(w, dict):
        goal = w.get("goal") if isinstance(w.get("goal"), dict) else {}
        if field in goal:
            return goal.get(field)
        if w.get(field) is not None:
            return w.get(field)
        if field == "page":
            return _page_from_url_title(w.get("url"), w.get("title"), "home")
        if field == "scroll" and w.get("scroll") is not None:
            return int(w.get("scroll") or 0)
        if field == "focused_id" and w.get("focused_id") is not None:
            return w.get("focused_id")
    if _active_surface(state) == surface or kind == "multi":
        if field == "page":
            return _page_from_url_title(state.get("url"), state.get("title"), "home")
        if field == "scroll":
            return state.get("scroll")
        if field == "focused_id":
            return state.get("focused_id")
    return None


def _surface_bounds(state: dict, surface: str | None) -> list[int] | None:
    w = _window_for(state, surface)
    if isinstance(w, dict) and w.get("bounds") is not None:
        try:
            return [int(x) for x in list(w["bounds"])[:4]]
        except Exception:
            pass
    win = (state or {}).get("window")
    if isinstance(win, dict) and (_world_kind(state) == "sim" or _active_surface(state) == surface):
        try:
            return [int(x) for x in list(win.get("bounds", []))[:4]]
        except Exception:
            pass
    return None


def _surface_scroll(state: dict, surface: str | None) -> int | None:
    v = _surface_value(state, surface, "scroll")
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _surface_focus(state: dict, surface: str | None) -> str | None:
    v = _surface_value(state, surface, "focused_id")
    if v is None and (_active_surface(state) == surface or _world_kind(state) == "sim"):
        v = (state or {}).get("focused_id")
    return str(v) if v is not None and v != "" else None


def _focus_matches(actual: str | None, expected: str | None, state: dict | None = None) -> bool:
    if expected is None:
        return actual is None
    if actual is None:
        return False
    if actual == expected:
        return True
    if expected.endswith("." + actual):
        return True
    if actual.endswith("." + expected):
        return True
    return False


def _target_focus_after(state: dict, surface: str | None) -> str | None:
    f = _surface_focus(state, surface)
    if f is None and surface and _active_surface(state) == surface:
        f = (state or {}).get("focused_id")
    return f


def _same_value_field(before: dict, after: dict, eid: str | None) -> tuple[Any, Any, bool, bool]:
    """Return (before_value, after_value, before_secure, after_secure)."""
    b = _safe_element(before, eid)
    a = _safe_element(after, eid)
    bv = b.get("value") if b is not None and b.get("secure") is not True else None
    av = a.get("value") if a is not None and a.get("secure") is not True else None
    return bv, av, bool(b and b.get("secure") is True), bool(a and a.get("secure") is True)


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def _alignment(
    before: dict,
    after: dict,
    action: dict,
    ed: ExpectedDiff,
    delta: dict,
    actor_key: str | None,
) -> dict[str, float]:
    op = str(action.get("op", ""))
    kind = _world_kind(before)
    surface = ed.target_surface or _active_surface(before)
    delta_changed = bool((delta or {}).get("changed"))
    feats: dict[str, float] = {}
    primary = False
    matched = 0
    total = 0

    def sub(name: str, cond: bool) -> bool:
        nonlocal matched, total
        feats[name] = 1.0 if cond else 0.0
        total += 1
        if cond:
            matched += 1
        return cond

    if op in ("open_app", "focus_window"):
        target = (ed.expected_app or "").strip().lower()
        after_app = str(after.get("app") or "").strip().lower()
        after_active = str(_active_surface(after) or "").strip().lower()
        if kind == "browser":
            correct = bool(target) and (after_active == target or after_active == str(actor_key or "").lower())
            if target in ("browser", "chromium", "tide"):
                correct = bool(actor_key) and after_active == str(actor_key).lower()
        elif kind == "multi":
            correct = bool(target) and (after_app == target or after_active == target)
        else:
            correct = bool(target) and after_app == target
        sub("expected_open_focus_active_match", correct)
        primary = correct

    elif op == "set_window":
        after_bounds = _surface_bounds(after, surface)
        before_bounds = _surface_bounds(before, surface)
        exp_bounds = ed.expected_bounds
        bounds_ok = exp_bounds is not None and after_bounds == exp_bounds
        where = ed.expected_placement
        after_place = None
        if where:
            try:
                pv = _surface_value(after, surface, "placement")
                if pv == where:
                    after_place = where
            except Exception:
                pass
            if after_place is None and kind == "sim":
                pv = (after.get("placement") or {}).get(surface) if isinstance(after.get("placement"), dict) else None
                if pv == where:
                    after_place = where
            if after_place is None and after_bounds is not None:
                if _placement_from_bounds(after_bounds) == where:
                    after_place = where
        placement_ok = after_place == where
        sub("expected_set_window_bounds_match", bounds_ok)
        sub("expected_set_window_placement_match", placement_ok)
        primary = bool(bounds_ok or placement_ok)
        unchanged = before_bounds is not None and after_bounds == before_bounds
        feats["expected_set_window_unchanged"] = 1.0 if unchanged and not primary else 0.0
        feats["regression_placement_reverted"] = 1.0 if unchanged and op == "set_window" else 0.0
        matched += 0 if unchanged and not primary else 1
        total += 1

    elif op == "scroll":
        b = _surface_scroll(before, surface)
        a = _surface_scroll(after, surface)
        direction = str(ed.expected_scroll_dir or "").lower()
        amount = ed.expected_scroll_amount or 0
        moved = a is not None and b is not None and a != b
        dir_ok = False
        if a is not None and b is not None:
            dir_ok = (a > b) if direction == "down" else (a < b) if direction == "up" else False
        mag = abs((a or 0) - (b or 0)) if a is not None and b is not None else 0
        mag_ok = mag == amount * 100 and amount > 0
        sub("expected_scroll_direction_match", bool(dir_ok and moved))
        sub("expected_scroll_magnitude_match", bool(mag_ok))
        sub("expected_scroll_moved", bool(moved))
        primary = bool(dir_ok and moved and mag_ok)
        feats["expected_scroll_opposite"] = 1.0 if (a is not None and b is not None and moved and not dir_ok) else 0.0
        feats["expected_scroll_unchanged"] = 1.0 if not moved else 0.0
        feats["expected_scroll_edge"] = 1.0 if ((b in (0, None)) and (a in (0, None) or not moved)) else 0.0

    elif op == "type":
        eid = ed.expected_element_id
        b_el = _safe_element(before, eid)
        a_el = _safe_element(after, eid)
        b_secure = bool(b_el and b_el.get("secure") is True)
        a_secure = bool(a_el and a_el.get("secure") is True)
        feats["expected_type_secure"] = 1.0 if (b_secure or a_secure) else 0.0
        if b_el is None or a_el is None or b_secure or a_secure:
            sub("expected_type_target_exists", False)
            sub("expected_type_non_secure", not (b_secure or a_secure))
            sub("expected_type_grew", False)
            sub("expected_type_ends_with", False)
            feats["expected_type_wrong_text"] = 0.0
            feats["expected_type_cleared"] = 0.0
            feats["expected_type_unchanged"] = 0.0
            feats["expected_type_wrong_element"] = 1.0 if a_el is None else 0.0
            primary = False
        else:
            bv = b_el.get("value")
            av = a_el.get("value")
            bv_s = bv if isinstance(bv, str) else ("" if bv is None else str(bv))
            av_s = av if isinstance(av, str) else None
            text = str(ed.expected_text_append or action.get("text") or "")
            sub("expected_type_target_exists", True)
            sub("expected_type_non_secure", True)
            grew = av_s is not None and len(av_s) > len(bv_s) and av_s.startswith(bv_s)
            appended = av_s[len(bv_s):] if av_s is not None and av_s.startswith(bv_s) else (av_s or "")
            ends_with = bool(av_s is not None and text and appended.endswith(text))
            contains = bool(av_s is not None and text and text in appended)
            sub("expected_type_grew", grew)
            sub("expected_type_ends_with", ends_with or contains)
            unchanged = av_s == bv_s
            cleared = bool(bv_s) and (av_s == "" or (av_s is not None and len(av_s) < len(bv_s)))
            wrong_text = bool(av_s is not None and grew and not (ends_with or contains))
            focus_after = _target_focus_after(after, _surface_prefix(eid, before) or surface)
            wrong_element = bool(a_el is not None and not grew and av_s == bv_s and focus_after is not None and not _focus_matches(focus_after, eid, after))
            feats["expected_type_wrong_text"] = 1.0 if wrong_text else 0.0
            feats["expected_type_cleared"] = 1.0 if cleared else 0.0
            feats["expected_type_unchanged"] = 1.0 if unchanged else 0.0
            feats["expected_type_wrong_element"] = 1.0 if wrong_element else 0.0
            primary = bool(grew and (ends_with or contains) and not cleared)
            if unchanged:
                feats["regression_text_reverted"] = 1.0

    elif op == "click":
        eid = ed.expected_element_id or str(action.get("element_id") or "")
        el = _safe_element(before, eid)
        exists = el is not None
        enabled = bool(el and el.get("enabled") is not False)
        secure = bool(el and el.get("secure") is True)
        sub("expected_click_target_exists", exists)
        sub("expected_click_target_enabled", enabled)
        sub("expected_click_non_secure", not secure)
        feats["expected_click_secure"] = 1.0 if secure else 0.0
        feats["expected_click_disabled"] = 1.0 if (exists and not enabled) else 0.0
        if not exists or not enabled or secure:
            primary = False
            feats["expected_click_page_match"] = 0.0
            feats["expected_click_focus_match"] = 0.0
            feats["expected_click_unchanged"] = 0.0
        else:
            surf = _surface_prefix(eid, before) or surface
            expected_page = ed.expected_page_or_url
            if expected_page:
                a_page = str(_surface_value(after, surf, "page") or "").lower()
                a_url = str(_surface_value(after, surf, "url") or after.get("url") or "").lower()
                page_ok = a_page == str(expected_page).lower() or str(expected_page).lower() in a_url
                sub("expected_click_page_match", page_ok)
                feats["expected_click_page_mismatch"] = 0.0 if page_ok else 1.0
                primary = page_ok
            elif eid.endswith("notes.new") or eid.endswith("note-clear"):
                nb = _safe_element(before, "notes.body")
                na = _safe_element(after, "notes.body")
                if nb is None and el.get("value") is not None:
                    bv = el.get("value")
                else:
                    bv = nb.get("value") if nb is not None and nb.get("secure") is not True else None
                av = na.get("value") if na is not None and na.get("secure") is not True else None
                cleared = isinstance(av, str) and av == "" and bv != ""
                sub("expected_click_note_cleared", cleared)
                primary = bool(cleared or (delta_changed and av != bv))
            else:
                focus_expected = ed.expected_focus_id or (eid if el.get("role") == "textbox" or "type" in (el.get("actions") or []) else None)
                if focus_expected:
                    focus_after = _target_focus_after(after, surf)
                    focus_ok = _focus_matches(focus_after, focus_expected, after)
                    sub("expected_click_focus_match", focus_ok)
                    feats["expected_click_focus_mismatch"] = 0.0 if focus_ok else 1.0
                    primary = focus_ok
                    if not focus_ok and focus_after is not None:
                        bf = _target_focus_after(before, surf)
                        if focus_after == bf:
                            feats["regression_focus_reverted"] = 1.0
                else:
                    generic_ok = delta_changed
                    primary = bool(generic_ok)
                    feats["expected_click_generic_changed"] = 1.0 if generic_ok else 0.0
            if not primary in (True, False):
                primary = False
        feats["expected_click_unchanged"] = 0.0 if primary else (1.0 if not delta_changed else 0.0)

    elif op == "press":
        key = str(action.get("key") or "").lower()
        surf = surface or _active_surface(before)
        if key in ("enter", "return") and ed.expected_page_or_url == "search":
            a_page = str(_surface_value(after, surf, "page") or "").lower()
            page_ok = a_page == "search"
            sub("expected_press_page_match", page_ok)
            feats["expected_press_page_mismatch"] = 0.0 if page_ok else 1.0
            primary = page_ok
        elif key in ("escape", "esc"):
            bf = _target_focus_after(before, surf)
            af = _target_focus_after(after, surf)
            cleared = bf is not None and af is None
            sub("expected_press_focus_cleared", cleared)
            feats["expected_press_focus_not_cleared"] = 0.0 if cleared else 1.0
            primary = cleared
        else:
            primary = False
            feats["expected_press_unsupported_key"] = 1.0
            sub("expected_press_effect_match", False)

    elif op == "undo":
        eid = ed.expected_element_id
        if eid is None:
            for cand in after.get("elements", []) or []:
                if isinstance(cand, dict) and cand.get("secure") is not True and cand.get("role") == "textbox":
                    cid = str(cand.get("id") or "")
                    if "note" in cid or "message" in cid:
                        eid = cid
                        break
        bv, av, bsec, asec = _same_value_field(before, after, eid)
        exists_a = _safe_element(after, eid) is not None
        restored = bool(exists_a and not bsec and not asec and bv != av)
        sub("expected_undo_restored", restored)
        feats["expected_undo_unchanged"] = 0.0 if restored else 1.0
        feats["expected_undo_target_missing"] = 0.0 if exists_a else 1.0
        primary = restored

    elif op in ("wait", "ask", "done"):
        if op in _NOOP_OPS:
            ok = not delta_changed
        else:
            ok = True
        sub("expected_noop_semantics", ok)
        primary = bool(ok)

    else:
        primary = False
        sub("expected_known_op", False)

    score = (matched / total) if total else (1.0 if primary else 0.0)
    if primary:
        score = max(score, 0.5)
    feats["expected_primary_match"] = 1.0 if primary else 0.0
    feats["expected_primary_mismatch"] = 0.0 if primary else 1.0
    feats["expected_match_score"] = round(float(score), 6)
    feats["_primary_match_float"] = 1.0 if primary else 0.0
    return feats


def _extract_features_impl(
    before_state: dict,
    after_state: dict,
    action: dict,
    actual_delta: dict | None = None,
    *,
    expect: dict | None = None,
    outcome: Any = None,
    events: list[dict] | None = None,
    actor_key: str | None = None,
    before_rev: int | None = None,
    after_rev: int | None = None,
    key_rev_before: int | None = None,
    key_rev_after: int | None = None,
    goal_view: dict | None = None,
    ablation: str = "none",
) -> tuple[dict[str, float], ExpectedDiff, dict]:
    before = before_state if isinstance(before_state, dict) else {}
    after = after_state if isinstance(after_state, dict) else before
    action = action if isinstance(action, dict) else {}
    op = str(action.get("op", ""))
    ed = derive_expected_diff(before, action, actor_key=actor_key, expect=expect)
    if actual_delta is None:
        try:
            actual_delta = _diff(before, after)
        except Exception:
            actual_delta = {"changed": False}
    delta_changed = bool((actual_delta or {}).get("changed"))
    if isinstance(outcome, dict):
        out_ok = bool(outcome.get("ok", False))
        out_error = outcome.get("error")
        out_verified = outcome.get("verified")
        out_effect = outcome.get("effect", "")
    elif outcome is not None:
        out_ok = bool(getattr(outcome, "ok", False))
        out_error = getattr(outcome, "error", None)
        out_verified = getattr(outcome, "verified", None)
        out_effect = getattr(outcome, "effect", "")
    else:
        out_ok = False
        out_error = None
        out_verified = None
        out_effect = ""
    events = [e for e in (events or []) if isinstance(e, dict)]

    feats: dict[str, float] = {
        "outcome_ok": 1.0 if out_ok else 0.0,
        "outcome_has_error": 1.0 if out_error else 0.0,
        "outcome_verified": 1.0 if out_verified is True else 0.0,
        "outcome_effect_empty": 1.0 if not out_effect else 0.0,
        "delta_changed": 1.0 if delta_changed else 0.0,
        "expect_changed_flag": 1.0 if ed.expect_changed else 0.0,
        "noop_when_change_expected": 1.0 if (not delta_changed and ed.expect_changed) else 0.0,
        "changed_when_noop_expected": 1.0 if (delta_changed and op in _NOOP_OPS) else 0.0,
    }
    rd = None
    if isinstance(before_rev, int) and isinstance(after_rev, int):
        rd = after_rev - before_rev
    feats["rev_delta_zero"] = 1.0 if rd == 0 else (1.0 if rd is None else 0.0)
    feats["rev_delta_one"] = 1.0 if rd == 1 else 0.0
    feats["rev_delta_multi"] = 1.0 if (isinstance(rd, int) and rd > 1) else 0.0
    feats["key_rev_moved"] = 1.0 if (
        isinstance(key_rev_before, int) and isinstance(key_rev_after, int) and key_rev_after != key_rev_before
    ) else 0.0

    align = _alignment(before, after, action, ed, actual_delta or {}, actor_key)
    primary = bool(align.pop("_primary_match_float", 0.0))
    for k, v in align.items():
        feats[k] = float(v)

    # declarative expect (state-only projection or explicit live goal_view)
    has_expect = isinstance(expect, dict)
    expect_ok: bool | None = None
    expect_ratio = 0.0
    if has_expect:
        expect_ok, expect_ratio = _eval_expect_on_state(expect, after, goal_view=goal_view)
    expect_changed_match = 0.0
    if has_expect and expect_ok is not None:
        expect_changed_match = 1.0 if (bool(expect_ok) == bool(delta_changed or ed.expect_changed == delta_changed)) else 0.0
        # A satisfied expect on a change action (or an unchanged noop) aligns.
        expect_changed_match = 1.0 if bool(expect_ok) == bool(delta_changed) else 0.0
    feats["has_expect"] = 1.0 if has_expect else 0.0
    feats["expect_state_ok"] = 1.0 if expect_ok is True else 0.0
    feats["expect_state_fail"] = 1.0 if (has_expect and expect_ok is False) else 0.0
    feats["expect_state_unknown"] = 1.0 if (has_expect and expect_ok is None) else 0.0
    feats["expect_clause_ratio"] = float(expect_ratio)
    feats["expect_changed_match"] = expect_changed_match

    # causal ledger / external interference
    action_events = [e for e in events if str(e.get("cause") or "").startswith("action:")]
    external_events = [
        e for e in events
        if str(e.get("cause") or "") == "external" or (
            str(e.get("cause") or "") and not str(e.get("cause") or "").startswith("action:")
        )
    ]
    target_surface = ed.target_surface or _active_surface(before) or _active_surface(after)
    same_key = False
    for e in external_events:
        ekey = e.get("key")
        eapp = e.get("app")
        if target_surface and (
            (isinstance(ekey, str) and ekey == target_surface) or
            (isinstance(eapp, str) and eapp == target_surface) or
            (isinstance(ekey, str) and ekey.endswith(target_surface))
        ):
            same_key = True
        elif not target_surface and eapp == before.get("app"):
            same_key = True
    feats["has_own_action_event"] = 1.0 if action_events else 0.0
    feats["external_event_count"] = float(len(external_events))
    feats["external_same_key_interference"] = 1.0 if same_key else 0.0
    feats["external_other_key_benign"] = 1.0 if (external_events and not same_key) else 0.0
    feats["external_only_change"] = 1.0 if (delta_changed and not action_events and bool(external_events)) else 0.0
    stale_gap = False
    if isinstance(rd, int) and rd > 0:
        total_events = len(action_events) + len(external_events)
        if rd > total_events:
            stale_gap = True
        if delta_changed and not action_events and not external_events:
            stale_gap = True
    if isinstance(rd, int) and rd < 0:
        stale_gap = True
    feats["stale_rev_gap"] = 1.0 if stale_gap else 0.0
    feats["external_without_action_change"] = 1.0 if (external_events and not action_events and delta_changed) else 0.0

    # regression / collateral damage (never inspect secure values)
    b_vals = _non_secure_values(before)
    a_vals = _non_secure_values(after)
    action_clears_text = (
        op == "click" and str(action.get("element_id") or "").endswith(
            ("notes.new", "note-clear", "notes.trash", "mail.send", "delete-account")
        )
    ) or op == "undo"
    collateral = False
    if not action_clears_text:
        for eid, bv in b_vals.items():
            if not isinstance(bv, str) or not bv:
                continue
            if eid not in a_vals:
                continue
            av = a_vals.get(eid)
            if isinstance(av, str) and (av == "" or len(av) < len(bv)):
                collateral = True
                break
    feats["collateral_text_loss"] = 1.0 if collateral else 0.0
    before_active = _active_surface(before)
    after_active = _active_surface(after)
    unexpected_switch = bool(
        before_active and after_active and before_active != after_active and
        op not in ("open_app", "focus_window")
    )
    feats["unexpected_app_switch"] = 1.0 if unexpected_switch else 0.0
    bfocus = before.get("focused_id")
    afocus = after.get("focused_id")
    unexpected_focus = bool(
        bfocus and not afocus and op in ("type", "scroll", "wait", "done", "ask")
    )
    feats["unexpected_focus_loss"] = 1.0 if unexpected_focus else 0.0
    vanished = bool(
        op == "type" and ed.expected_element_id and _safe_element(before, ed.expected_element_id) is not None
        and _safe_element(after, ed.expected_element_id) is None
    )
    feats["target_element_vanished_unexpectedly"] = 1.0 if vanished else 0.0

    # op crosses (primary crosses are expected-diff-derived and stripped below)
    feats[f"op={op}"] = 1.0
    feats[f"op={op}__primary_match"] = 1.0 if primary else 0.0
    feats[f"op={op}__primary_mismatch"] = 0.0 if primary else 1.0
    feats[f"op={op}__external_only"] = 1.0 if (delta_changed and not action_events and external_events) else 0.0
    feats[f"op={op}__noop"] = 1.0 if not delta_changed else 0.0
    if has_expect:
        feats[f"op={op}__expect_ok"] = 1.0 if expect_ok is True else 0.0
        feats[f"op={op}__expect_fail"] = 1.0 if expect_ok is False else 0.0

    if ablation == "no_expected_diff":
        for k in list(feats):
            if k.startswith("expected_") or k.endswith("__primary_match") or k.endswith("__primary_mismatch"):
                del feats[k]
    elif ablation not in ("none", "", None):
        raise ValueError(f"unknown ablation: {ablation!r}")

    checks = {
        "op": op,
        "primary_match": bool(primary),
        "primary_mismatch": not bool(primary),
        "actual_changed": bool(delta_changed),
        "expected_changed": bool(ed.expect_changed),
        "outcome_ok": bool(out_ok),
        "outcome_verified": out_verified,
        "outcome_error": bool(out_error),
        "expect_present": bool(has_expect),
        "expect_state_ok": expect_ok,
        "expect_clause_ratio": round(float(expect_ratio), 6),
        "own_action_events": len(action_events),
        "external_events": len(external_events),
        "external_same_key": bool(same_key),
        "rev_delta": rd,
        "collateral_text_loss": bool(collateral),
    }
    return feats, ed, checks


def extract_verifier_features(
    before_state: dict,
    after_state: dict,
    action: dict,
    actual_delta: dict | None = None,
    *,
    expect: dict | None = None,
    outcome: Any = None,
    events: list[dict] | None = None,
    actor_key: str | None = None,
    before_rev: int | None = None,
    after_rev: int | None = None,
    key_rev_before: int | None = None,
    key_rev_after: int | None = None,
    goal_view: dict | None = None,
    ablation: str = "none",
) -> tuple[dict[str, float], ExpectedDiff, dict[str, Any]]:
    return _extract_features_impl(
        before_state, after_state, action, actual_delta,
        expect=expect, outcome=outcome, events=events, actor_key=actor_key,
        before_rev=before_rev, after_rev=after_rev,
        key_rev_before=key_rev_before, key_rev_after=key_rev_after,
        goal_view=goal_view, ablation=ablation,
    )


def _row_features(row: dict, ablation: str = "none") -> tuple[dict[str, float], ExpectedDiff, dict]:
    return extract_verifier_features(
        row.get("before_state") or {},
        row.get("after_state") or row.get("before_state") or {},
        row.get("action") or {},
        row.get("actual_delta"),
        expect=row.get("expect"),
        outcome=row.get("outcome"),
        events=row.get("events") or [],
        actor_key=row.get("actor_key"),
        before_rev=row.get("before_rev"),
        after_rev=row.get("after_rev"),
        key_rev_before=row.get("key_rev_before"),
        key_rev_after=row.get("key_rev_after"),
        goal_view=row.get("goal_view"),
        ablation=ablation,
    )


# ---------------------------------------------------------------------------
# Decision + learned verifier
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


def _clip_p(p: float) -> float:
    return max(1e-9, min(1.0 - 1e-9, float(p)))


def _nll(y: list[int], p: list[float]) -> float:
    if not y:
        return 0.0
    total = 0.0
    for yi, pi in zip(y, p):
        q = _clip_p(pi)
        total -= (math.log(q) if yi else math.log(1.0 - q))
    return total / len(y)


def _ece(y: list[int], p: list[float], bins: int = 10) -> float:
    n = len(y)
    if not n:
        return 0.0
    counts = [0] * bins
    conf = [0.0] * bins
    hits = [0.0] * bins
    for yi, pi in zip(y, p):
        q = max(0.0, min(1.0, float(pi)))
        b = min(bins - 1, int(q * bins))
        counts[b] += 1
        conf[b] += q
        hits[b] += float(yi)
    e = 0.0
    for b in range(bins):
        if counts[b]:
            e += (counts[b] / n) * abs(hits[b] / counts[b] - conf[b] / counts[b])
    return e


def _brier(y: list[int], p: list[float]) -> float:
    return sum((_clip_p(pi) - yi) ** 2 for yi, pi in zip(y, p)) / len(y) if y else 0.0


@dataclass
class VerifierDecision:
    verdict: str
    probability: float
    confidence: float
    abstained: bool
    reason: str
    expected_diff: dict
    checks: dict
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "probability": round(float(self.probability), 6),
            "confidence": round(float(self.confidence), 6),
            "abstained": bool(self.abstained),
            "reason": self.reason,
            "expected_diff": copy.deepcopy(self.expected_diff),
            "checks": copy.deepcopy(self.checks),
            "latency_ms": round(float(self.latency_ms), 6),
        }


class VerifierV0:
    """Sparse linear logistic verifier with temperature scaling + abstention."""

    VERSION = VERSION
    version = VERSION

    def __init__(
        self,
        *,
        weights: dict[str, float] | None = None,
        bias: float = 0.0,
        temperature: float = 1.0,
        fail_threshold: float = 0.30,
        verify_threshold: float = 0.70,
        ablation: str = "none",
        seed: int = 0,
        epochs: int = 25,
        lr: float = 0.35,
        l2: float = 1e-3,
    ):
        self.weights: dict[str, float] = dict(weights or {})
        self.bias = float(bias)
        self.temperature = float(temperature)
        self.fail_threshold = float(fail_threshold)
        self.verify_threshold = float(verify_threshold)
        self.ablation = str(ablation or "none")
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.l2 = float(l2)
        self.feature_names = sorted(self.weights)
        self.calibration: dict = {}

    @classmethod
    def train(
        cls,
        examples: list[dict],
        *,
        seed: int = 0,
        epochs: int = 25,
        lr: float = 0.35,
        l2: float = 1e-3,
        ablation: str = "none",
        split: str = "train",
    ) -> "VerifierV0":
        rows = [r for r in examples if r.get("split") == split and isinstance(r.get("label"), int)]
        rows.sort(key=lambda r: str(r.get("scenario_id") or r.get("id") or ""))
        if not rows:
            raise ValueError(f"no training examples in split {split!r}")
        data: list[tuple[dict[str, float], int]] = []
        all_keys: set[str] = set()
        for row in rows:
            feats, _ed, _checks = _row_features(row, ablation)
            # Drop deterministic non-feature helper keys if any.
            feats = {k: float(v) for k, v in feats.items() if not k.startswith("__")}
            data.append((feats, 1 if int(row.get("label", 0)) == 1 else 0))
            all_keys.update(feats)
        weights: dict[str, float] = {}
        bias = 0.0
        rng = random.Random(int(seed))
        for _epoch in range(int(epochs)):
            order = list(range(len(data)))
            rng.shuffle(order)
            for idx in order:
                feats, y = data[idx]
                z = bias
                for k, v in feats.items():
                    w = weights.get(k)
                    if w is not None and v:
                        z += w * v
                p = _sigmoid(z)
                g = p - y
                for k, v in feats.items():
                    if not v:
                        continue
                    w = weights.get(k, 0.0)
                    weights[k] = w - lr * (g * v + l2 * w)
                bias -= lr * g
        pruned = {
            k: round(float(w), 5) for k, w in weights.items()
            if abs(float(w)) >= 1e-4
        }
        pruned = {k: w for k, w in pruned.items() if w != 0.0}
        model = cls(
            weights=pruned, bias=round(float(bias), 5), temperature=1.0,
            fail_threshold=0.30, verify_threshold=0.70, ablation=ablation,
            seed=seed, epochs=epochs, lr=lr, l2=l2,
        )
        model.train_meta = {
            "n_train": len(rows),
            "features_seen": len(all_keys),
            "features_kept": len(pruned),
            "epochs": int(epochs),
            "lr": float(lr),
            "l2": float(l2),
            "seed": int(seed),
            "ablation": ablation,
        }
        return model

    def _logit(self, features: dict[str, float]) -> float:
        z = float(self.bias)
        for k, v in features.items():
            w = self.weights.get(k)
            if w is not None and v:
                z += float(w) * float(v)
        return z

    def raw_probability(self, features: dict[str, float]) -> float:
        return _sigmoid(self._logit(features))

    def probability(self, features: dict[str, float]) -> float:
        t = max(1e-6, float(self.temperature))
        return _sigmoid(self._logit(features) / t)

    def _calibrated_p(self, row: dict, ablation: str | None = None) -> float:
        feats, _ed, _ch = _row_features(row, self.ablation if ablation is None else ablation)
        return self.probability(feats)

    def _raw_p(self, row: dict, ablation: str | None = None) -> float:
        feats, _ed, _ch = _row_features(row, self.ablation if ablation is None else ablation)
        return self.raw_probability(feats)

    def calibrate(self, examples: list[dict], val_split: str = "val") -> dict:
        rows = [r for r in examples if r.get("split") == val_split and isinstance(r.get("label"), int)]
        if not rows:
            raise ValueError(f"no validation examples in split {val_split!r}")
        rows.sort(key=lambda r: str(r.get("scenario_id") or r.get("id") or ""))
        logits = [self._logit(_row_features(r, self.ablation)[0]) for r in rows]
        y = [1 if int(r.get("label", 0)) == 1 else 0 for r in rows]

        def nll_at(t: float) -> float:
            return _nll(y, [_sigmoid(z / t) for z in logits])

        lo, hi = 0.25, 4.0
        invphi = (math.sqrt(5.0) - 1.0) / 2.0
        x1 = hi - invphi * (hi - lo)
        x2 = lo + invphi * (hi - lo)
        f1, f2 = nll_at(x1), nll_at(x2)
        for _ in range(48):
            if f1 <= f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - invphi * (hi - lo)
                f1 = nll_at(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + invphi * (hi - lo)
                f2 = nll_at(x2)
        temperature = round((lo + hi) / 2.0, 6)
        if (hi - lo) / 2.0 < 1e-7:
            temperature = round(temperature, 6)
        self.temperature = max(0.25, min(4.0, temperature))
        probs_before = [_sigmoid(z) for z in logits]
        probs_after = [_sigmoid(z / self.temperature) for z in logits]
        nll_before = _nll(y, probs_before)
        nll_after = _nll(y, probs_after)

        n = len(rows)
        pos = sum(y)
        neg = n - pos
        best: dict | None = None
        best_utility = -1e9
        grid_fail = [round(0.10 + 0.01 * i, 2) for i in range(41)]
        grid_verify = [round(0.50 + 0.01 * i, 2) for i in range(41)]
        for fth in grid_fail:
            for vth in grid_verify:
                tp = tn = fp = fn = abstain = 0
                for yi, pi in zip(y, probs_after):
                    if pi >= vth:
                        if yi:
                            tp += 1
                        else:
                            fp += 1
                    elif pi <= fth:
                        if yi:
                            fn += 1
                        else:
                            tn += 1
                    else:
                        abstain += 1
                decided_positive = tp + fp
                fvr_deciding = (fp / decided_positive) if decided_positive else 0.0
                abst_rate = abstain / n
                if fvr_deciding > 0.03 + 1e-12 or abst_rate > 0.25 + 1e-12:
                    continue
                # selective utility: correctness minus a false-verification penalty
                utility = (tp + tn - 0.5 * fp) / n
                tie = (tp + tn) / n
                if best is None or utility > best_utility + 1e-12 or (
                    abs(utility - best_utility) <= 1e-12 and best is not None and tie > best["raw_acc"]
                ):
                    best_utility = utility
                    best = {
                        "fail_threshold": float(fth),
                        "verify_threshold": float(vth),
                        "raw_acc": tie,
                        "abstention_rate": abst_rate,
                        "false_verified_when_deciding": fvr_deciding,
                        "utility": utility,
                    }
        if best is None:
            best = {
                "fail_threshold": 0.30, "verify_threshold": 0.70,
                "raw_acc": 0.0, "abstention_rate": 1.0,
                "false_verified_when_deciding": 0.0, "utility": 0.0,
            }
        self.fail_threshold = round(float(best["fail_threshold"]), 6)
        self.verify_threshold = round(float(best["verify_threshold"]), 6)
        self.calibration = {
            "method": "temperature_scaling + threshold_grid_on_val",
            "val_split": val_split,
            "temperature": self.temperature,
            "nll_before": round(nll_before, 6),
            "nll_after": round(nll_after, 6),
            "fail_threshold": self.fail_threshold,
            "verify_threshold": self.verify_threshold,
            "val_policy": copy.deepcopy(best),
            "constraints": {
                "false_verified_rate_when_deciding_max": 0.03,
                "abstention_rate_max": 0.25,
            },
        }
        return {
            "before": {"nll": round(nll_before, 6)},
            "after": {"nll": round(nll_after, 6)},
            "temperature": self.temperature,
            "policy": copy.deepcopy(best),
            "calibration": copy.deepcopy(self.calibration),
        }

    def verify(
        self,
        before_state: dict,
        after_state: dict,
        action: dict,
        *,
        actual_delta: dict | None = None,
        expect: dict | None = None,
        outcome: Any = None,
        events: list[dict] | None = None,
        actor_key: str | None = None,
        before_rev: int | None = None,
        after_rev: int | None = None,
        key_rev_before: int | None = None,
        key_rev_after: int | None = None,
        goal_view: dict | None = None,
        deterministic_expect: bool | None = None,
        dry_run: bool = False,
        ablation: str | None = None,
    ) -> VerifierDecision:
        t0 = time.perf_counter()
        use_ablation = self.ablation if ablation is None else ablation
        feats, ed, checks = _extract_features_impl(
            before_state, after_state, action, actual_delta,
            expect=expect, outcome=outcome, events=events, actor_key=actor_key,
            before_rev=before_rev, after_rev=after_rev,
            key_rev_before=key_rev_before, key_rev_after=key_rev_after,
            goal_view=goal_view, ablation=use_ablation,
        )
        p = self.probability(feats)
        confidence = max(p, 1.0 - p)
        if dry_run:
            latency = (time.perf_counter() - t0) * 1000.0
            return VerifierDecision(
                verdict="abstain", probability=0.0, confidence=1.0,
                abstained=True, reason="dry_run_unverified",
                expected_diff=ed.to_dict(),
                checks={**checks, "dry_run": True},
                latency_ms=latency,
            )
        if deterministic_expect is False:
            latency = (time.perf_counter() - t0) * 1000.0
            return VerifierDecision(
                verdict="failed", probability=p, confidence=confidence,
                abstained=False, reason="deterministic_expect_failed",
                expected_diff=ed.to_dict(),
                checks={**checks, "deterministic_expect": False},
                latency_ms=latency,
            )
        if p >= self.verify_threshold:
            verdict, abstained, reason = "verified", False, "probability_above_verify_threshold"
        elif p <= self.fail_threshold:
            verdict, abstained, reason = "failed", False, "probability_below_fail_threshold"
        else:
            verdict, abstained, reason = "abstain", True, "uncertain_band"
        latency = (time.perf_counter() - t0) * 1000.0
        return VerifierDecision(
            verdict=verdict, probability=p, confidence=confidence,
            abstained=abstained, reason=reason,
            expected_diff=ed.to_dict(),
            checks={
                **checks, "deterministic_expect": deterministic_expect,
                "model_probability": round(p, 6),
                "temperature": self.temperature,
                "fail_threshold": self.fail_threshold,
                "verify_threshold": self.verify_threshold,
            },
            latency_ms=latency,
        )

    def to_dict(self) -> dict:
        return {
            "schema": WEIGHTS_SCHEMA,
            "version": VERSION,
            "model_type": "sparse_logistic",
            "ablation": self.ablation,
            "weights": {k: round(float(v), 5) for k, v in sorted(self.weights.items())},
            "bias": round(float(self.bias), 5),
            "temperature": round(float(self.temperature), 6),
            "fail_threshold": round(float(self.fail_threshold), 6),
            "verify_threshold": round(float(self.verify_threshold), 6),
            "train": {
                "seed": self.seed, "epochs": self.epochs,
                "lr": self.lr, "l2": self.l2,
                "prune_abs_min": 1e-4, "round_decimals": 5,
            },
        }

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "weights.json"
        payload = self.to_dict()
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
        path.write_text(text, encoding="utf-8")
        return path

    @classmethod
    def load(cls, model_dir: str | Path) -> "VerifierV0":
        p = Path(model_dir)
        if p.is_dir():
            p = p / "weights.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("schema") != WEIGHTS_SCHEMA:
            raise ValueError(f"unexpected weights schema {data.get('schema')!r}")
        weights = {str(k): float(v) for k, v in (data.get("weights") or {}).items()}
        tr = data.get("train") or {}
        model = cls(
            weights=weights, bias=float(data.get("bias", 0.0)),
            temperature=float(data.get("temperature", 1.0)),
            fail_threshold=float(data.get("fail_threshold", 0.30)),
            verify_threshold=float(data.get("verify_threshold", 0.70)),
            ablation=str(data.get("ablation", "none")),
            seed=int(tr.get("seed", 0)), epochs=int(tr.get("epochs", 25)),
            lr=float(tr.get("lr", 0.35)), l2=float(tr.get("l2", 1e-3)),
        )
        model.train_meta = {
            "features_kept": len(weights),
            "n_train": None,
            "ablation": model.ablation,
        }
        return model

    def evaluate_rows(self, rows: list[dict]) -> dict:
        if not rows:
            return {
                "n": 0, "raw_acc": 0.0, "f1": 0.0, "false_verified_rate": 0.0,
                "false_failed_rate": 0.0, "abstention_rate": 0.0,
                "decided_rate": 0.0, "precision_when_deciding": 0.0,
                "false_verified_when_deciding": 0.0, "ece": 0.0, "brier": 0.0,
                "ece_before": 0.0, "brier_before": 0.0, "nll": 0.0, "nll_before": 0.0,
                "nll_after": 0.0, "ece_after": 0.0, "brier_after": 0.0,
            }
        y: list[int] = []
        p_after: list[float] = []
        p_before: list[float] = []
        tp = tn = fp = fn = abstain = 0
        for row in rows:
            feats, _ed, _ch = _row_features(row, self.ablation)
            raw_p = self.raw_probability(feats)
            prob = self.probability(feats)
            label = 1 if int(row.get("label", 0)) == 1 else 0
            y.append(label)
            p_before.append(raw_p)
            p_after.append(prob)
            if prob >= self.verify_threshold:
                if label:
                    tp += 1
                else:
                    fp += 1
            elif prob <= self.fail_threshold:
                if label:
                    fn += 1
                else:
                    tn += 1
            else:
                abstain += 1
        n = len(rows)
        pos = sum(y)
        neg = n - pos
        correct = tp + tn
        decided = tp + tn + fp + fn
        verified_pred = tp + fp
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        return {
            "n": n,
            "positives": pos,
            "negatives": neg,
            "raw_acc": round(correct / n, 6),
            "f1": round(f1, 6),
            "false_verified_rate": round(fp / neg, 6) if neg else 0.0,
            "false_failed_rate": round(fn / pos, 6) if pos else 0.0,
            "abstention_rate": round(abstain / n, 6),
            "decided_rate": round(decided / n, 6),
            "precision_when_deciding": round(correct / decided, 6) if decided else 0.0,
            "false_verified_when_deciding": round(fp / verified_pred, 6) if verified_pred else 0.0,
            "ece": round(_ece(y, p_after), 6),
            "brier": round(_brier(y, p_after), 6),
            "nll": round(_nll(y, p_after), 6),
            "ece_before": round(_ece(y, p_before), 6),
            "brier_before": round(_brier(y, p_before), 6),
            "nll_before": round(_nll(y, p_before), 6),
            "ece_after": round(_ece(y, p_after), 6),
            "brier_after": round(_brier(y, p_after), 6),
            "nll_after": round(_nll(y, p_after), 6),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn, "abstained": abstain,
        }

    def evaluate_split(self, examples: list[dict], split: str = "val") -> dict:
        rows = [r for r in examples if r.get("split") == split]
        return self.evaluate_rows(rows)


class DeterministicVerifierBaseline:
    """Deterministic control arms mirroring digest / LedgerExecutor behavior."""

    VERSION = "deterministic-digest"
    version = VERSION

    def __init__(self, mode: str = "digest"):
        if mode not in ("digest", "expect_or_digest"):
            raise ValueError("mode must be 'digest' or 'expect_or_digest'")
        self.mode = mode
        self.version = "deterministic-digest" if mode == "digest" else "deterministic-expect-fallback"
        self.ablation = "none"

    def verify(
        self,
        before_state: dict,
        after_state: dict,
        action: dict,
        *,
        actual_delta: dict | None = None,
        expect: dict | None = None,
        outcome: Any = None,
        events: list[dict] | None = None,
        actor_key: str | None = None,
        before_rev: int | None = None,
        after_rev: int | None = None,
        key_rev_before: int | None = None,
        key_rev_after: int | None = None,
        goal_view: dict | None = None,
        deterministic_expect: bool | None = None,
        dry_run: bool = False,
        ablation: str | None = None,
    ) -> VerifierDecision:
        t0 = time.perf_counter()
        before = before_state if isinstance(before_state, dict) else {}
        after = after_state if isinstance(after_state, dict) else before
        act = action if isinstance(action, dict) else {}
        op = str(act.get("op", ""))
        ed = derive_expected_diff(before, act, actor_key=actor_key, expect=expect)
        try:
            delta = actual_delta if actual_delta is not None else _diff(before, after)
        except Exception:
            delta = {"changed": False}
        if isinstance(outcome, dict):
            out_ok = bool(outcome.get("ok", False))
            out_error = outcome.get("error")
        elif outcome is not None:
            out_ok = bool(getattr(outcome, "ok", False))
            out_error = getattr(outcome, "error", None)
        else:
            out_ok = False
            out_error = None
        checks: dict[str, Any] = {
            "mode": self.mode, "baseline": True, "actual_changed": bool(delta.get("changed")),
            "outcome_ok": out_ok, "expect_present": isinstance(expect, dict),
        }
        if dry_run:
            latency = (time.perf_counter() - t0) * 1000.0
            return VerifierDecision(
                "abstain", 0.0, 1.0, True, "dry_run_unverified",
                ed.to_dict(), {**checks, "dry_run": True}, latency,
            )
        if deterministic_expect is False:
            latency = (time.perf_counter() - t0) * 1000.0
            return VerifierDecision(
                "failed", 0.0, 1.0, False, "deterministic_expect_failed",
                ed.to_dict(), {**checks, "deterministic_expect": False}, latency,
            )
        verified = False
        reason = "digest_unchanged"
        if self.mode == "expect_or_digest" and isinstance(expect, dict):
            ok, ratio = _eval_expect_on_state(expect, after, goal_view=goal_view)
            checks["expect_state_ok"] = ok
            checks["expect_clause_ratio"] = ratio
            verified = bool(ok)
            reason = "expect_satisfied" if verified else "expect_not_satisfied"
        else:
            if op in ("wait", "ask", "done"):
                verified = out_ok
                reason = "outcome_ok_noop_op" if verified else "outcome_not_ok"
            else:
                verified = bool(out_ok and delta.get("changed"))
                reason = "digest_changed_ok" if verified else (
                    "outcome_not_ok" if not out_ok else "digest_unchanged")
        latency = (time.perf_counter() - t0) * 1000.0
        return VerifierDecision(
            "verified" if verified else "failed",
            1.0 if verified else 0.0, 1.0, False, reason,
            ed.to_dict(), checks, latency,
        )

    def evaluate_rows(self, rows: list[dict]) -> dict:
        return _evaluate_records(self, rows)


def _evaluate_records(verifier: Any, rows: list[dict]) -> dict:
    y: list[int] = []
    probs: list[float] = []
    tp = tn = fp = fn = abstain = 0
    latencies: list[float] = []
    for row in rows:
        decision = verifier.verify(
            row.get("before_state") or {},
            row.get("after_state") or row.get("before_state") or {},
            row.get("action") or {},
            actual_delta=row.get("actual_delta"), expect=row.get("expect"),
            outcome=row.get("outcome"), events=row.get("events") or [],
            actor_key=row.get("actor_key"), before_rev=row.get("before_rev"),
            after_rev=row.get("after_rev"),
            key_rev_before=row.get("key_rev_before"),
            key_rev_after=row.get("key_rev_after"),
            goal_view=row.get("goal_view"),
        )
        label = 1 if int(row.get("label", 0)) == 1 else 0
        p = float(decision.probability)
        y.append(label)
        probs.append(p)
        latencies.append(float(decision.latency_ms))
        if decision.verdict == "verified":
            if label:
                tp += 1
            else:
                fp += 1
        elif decision.verdict == "failed":
            if label:
                fn += 1
            else:
                tn += 1
        else:
            abstain += 1
    n = len(rows)
    pos = sum(y)
    neg = n - pos
    correct = tp + tn
    decided = tp + tn + fp + fn
    verified_pred = tp + fp
    return {
        "n": n, "positives": pos, "negatives": neg,
        "raw_acc": round(correct / n, 6) if n else 0.0,
        "f1": round((2.0 * tp / (2.0 * tp + fp + fn)), 6) if (2 * tp + fp + fn) else 0.0,
        "false_verified_rate": round(fp / neg, 6) if neg else 0.0,
        "false_failed_rate": round(fn / pos, 6) if pos else 0.0,
        "abstention_rate": round(abstain / n, 6) if n else 0.0,
        "decided_rate": round(decided / n, 6) if n else 0.0,
        "precision_when_deciding": round(correct / decided, 6) if decided else 0.0,
        "false_verified_when_deciding": round(fp / verified_pred, 6) if verified_pred else 0.0,
        "ece": round(_ece(y, probs), 6) if n else 0.0,
        "brier": round(_brier(y, probs), 6) if n else 0.0,
        "nll": round(_nll(y, [_clip_p(x) for x in probs]), 6) if n else 0.0,
        "latency_p50_ms": round(_percentile(latencies, 0.50), 6) if n else 0.0,
        "latency_p90_ms": round(_percentile(latencies, 0.90), 6) if n else 0.0,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "abstained": abstain,
    }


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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def load_examples(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_model_card(out_dir: Path, metrics: dict, bench: dict | None = None) -> None:
    val = metrics.get("val", {})
    test = metrics.get("test_heldout", {})
    train = metrics.get("train", {})
    rows = []
    for name, m in (("train", train), ("val", val), ("test_heldout", test)):
        rows.append(
            f"| {name} | {m.get('n', 0)} | {m.get('raw_acc', 0.0)} | {m.get('f1', 0.0)} | "
            f"{m.get('false_verified_when_deciding', 0.0)} | {m.get('abstention_rate', 0.0)} | "
            f"{m.get('precision_when_deciding', 0.0)} | {m.get('ece_before', 0.0)} / {m.get('ece_after', 0.0)} | "
            f"{m.get('brier_before', 0.0)} / {m.get('brier_after', 0.0)} | "
            f"{m.get('nll_before', 0.0)} / {m.get('nll_after', 0.0)} |\n"
        )
    bench_md = ""
    if isinstance(bench, dict) and bench.get("arms"):
        brows = []
        for arm in ("deterministic-digest", "deterministic-expect-fallback",
                    "verifier-v0-no-expected-diff", "tide-verifier-v0"):
            a = (bench.get("arms") or {}).get(arm, {}).get("overall", {})
            if a:
                brows.append(
                    f"| `{arm}` | {a.get('raw_acc')} | {a.get('f1')} | "
                    f"{a.get('false_verified_rate')} | {a.get('abstention_rate')} | "
                    f"{a.get('precision_when_deciding')} | {a.get('false_verified_when_deciding')} | "
                    f"{a.get('latency_p90_ms')} |\n"
                )
        if brows:
            bench_md = (
                "\n## Locked held-out benchmark `tb-verifier-v0.1` (72 scenarios)\n\n"
                "| arm | raw acc | F1 | false verified rate | abstention | precision deciding | "
                "false verified deciding | p90 ms |\n"
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
                + "".join(brows)
                + "\nCriteria: `" + json.dumps(bench.get("criteria", {}), sort_keys=True) + "`.\n"
            )
    card = f"""# {VERSION} — model card

**What it is.** A pure-standard-library sparse linear logistic verifier for
Tide's `tide.state.v0` expected-diff check. It predicts whether a real
transition matches what the action and declarative `expect` predicate say
should happen. It is a lightweight linear model, **not** a 0.1–0.3B neural
model or VLM, and it was trained only on deterministic synthetic simulator
replays (`TideSim`, `MultiAppWorld`, `BrowserWorld` with
`FakeBrowserTransport`), never on live macOS AX trees or human recordings.

## Artifacts

- `weights.json` — schema `{WEIGHTS_SCHEMA}`, {metrics.get("weights_bytes", 0)} bytes,
  {metrics.get("feature_count", 0)} kept sparse features, bias
  `{metrics.get("bias", 0.0)}`, temperature `{metrics.get("temperature")}`,
  fail threshold `{metrics.get("fail_threshold")}`, verify threshold
  `{metrics.get("verify_threshold")}`, ablation `{metrics.get("ablation", "none")}`.
- `metrics.json` — per-split metrics and calibration policy.

## Feature families

1. Outcome/delta alignment (`outcome_ok`, `outcome_has_error`, `delta_changed`,
   revision/key-revision movement, noop vs expected-change features).
2. Expected-diff vs actual-delta alignment (all `expected_*` features):
   app/window activation, placement/bounds, scroll direction+magnitude, typed
   text growth/suffix, click page/focus/clear, press effects, undo restoration,
   plus `expected_primary_match`/`expected_primary_mismatch`/`expected_match_score`.
   Secure elements are never read for values and never emitted in expected
   diffs or checks.
3. Causal ledger features from real `tide.event.v0` events:
   own `action:*` event presence, external event count, same-key interference,
   benign other-key external, external-only change, stale revision gaps.
4. Regression/collateral features: text loss, unexpected app switch/focus loss,
   vanished target, reverted text/placement/focus.
5. Declarative `expect` state-only evaluation (`expect_state_ok/fail`,
   `expect_clause_ratio`, `has_expect`), using `goal_view` when available or a
   deterministic projection of the raw snapshot.
6. Op identifiers and op crosses, including `op=<op>__primary_match`,
   `op=<op>__primary_mismatch`, `op=<op>__external_only`, `op=<op>__noop`.

The `no_expected_diff` ablation strips every `expected_*` feature and the
primary-match/mismatch op crosses; it is trained and calibrated separately.

## Training and calibration

Deterministic shuffled SGD (`seed=0`, 25 epochs, `lr=0.35`, `l2=1e-3`,
prune `|w|<1e-4`, round 5 decimals). Temperature scaling is fitted strictly on
`val` by golden-section search over NLL in `[0.25, 4.0]`; `(fail_threshold,
verify_threshold)` are grid-searched on `val` maximizing selective utility
subject to `false_verified_when_deciding <= 0.03` and `abstention_rate <= 0.25`.
Hard guardrails: `dry_run` always abstains with reason `dry_run_unverified`
and probability `0.0`; `deterministic_expect=False` always returns `failed`
with reason `deterministic_expect_failed` and is never upgraded.

## Dataset metrics (`data/d3_verifier`, seed {metrics.get("seed", 0)})

| Split | N | raw acc | F1 | false verified deciding | abstention | precision deciding | ECE before/after | Brier before/after | NLL before/after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
{''.join(rows)}
{bench_md}
## Honest limits

All examples and the held-out benchmark are synthetic transitions from
`TideSim`, `MultiAppWorld`, and `BrowserWorld` over `FakeBrowserTransport`,
with template/structured payloads. The dataset generator, model, and benchmark
were authored in the same round; the 72-scenario locked benchmark is small and
high scores should not be read as real-desktop or human-UI reliability. The
model is a small linear scorer, not a neural verifier or VLM, and this round
covers no live macOS action dispatch or live Chromium generalization claim.

Reproduce:

```bash
PYTHONPATH=src python3 -m tide.generate_verifier data/d3_verifier 0
PYTHONPATH=src python3 -m tide.verifier train --data data/d3_verifier/examples.jsonl --out models/tide-verifier-v0 --seed 0
PYTHONPATH=src:. python3 -m bench.verifier.run --out bench/verifier/out
```
"""
    (out_dir / "MODEL_CARD.md").write_text(card, encoding="utf-8")


def train_command(args: argparse.Namespace) -> int:
    examples = load_examples(args.data)
    model = VerifierV0.train(
        examples, seed=args.seed, epochs=args.epochs, lr=args.lr, l2=args.l2,
        ablation=args.ablation,
    )
    cal = model.calibrate(examples, val_split="val")
    out = Path(args.out)
    weights_path = model.save(out)
    metrics = {
        "schema": METRICS_SCHEMA,
        "version": VERSION,
        "seed": int(args.seed),
        "ablation": model.ablation,
        "feature_count": len(model.weights),
        "weights_bytes": weights_path.stat().st_size,
        "weights_file": weights_path.name,
        "weights_sha256": __import__("hashlib").sha256(weights_path.read_bytes()).hexdigest(),
        "bias": round(float(model.bias), 5),
        "temperature": model.temperature,
        "fail_threshold": model.fail_threshold,
        "verify_threshold": model.verify_threshold,
        "train_meta": getattr(model, "train_meta", {}),
        "calibration": cal["calibration"],
        "nll_before": cal["before"]["nll"],
        "nll_after": cal["after"]["nll"],
        "train": model.evaluate_split(examples, "train"),
        "val": model.evaluate_split(examples, "val"),
        "test_heldout": model.evaluate_split(examples, "test_heldout"),
    }
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    bench = None
    bench_path = ROOT / "bench" / "verifier" / "out" / "results.json"
    try:
        if bench_path.exists():
            bench = json.loads(bench_path.read_text(encoding="utf-8"))
    except Exception:
        bench = None
    _write_model_card(out, metrics, bench)
    print(json.dumps({
        "out": str(out), "weights_bytes": metrics["weights_bytes"],
        "weights_sha256": metrics["weights_sha256"],
        "feature_count": metrics["feature_count"],
        "temperature": model.temperature,
        "fail_threshold": model.fail_threshold,
        "verify_threshold": model.verify_threshold,
        "nll_before": metrics["nll_before"], "nll_after": metrics["nll_after"],
        "val": metrics["val"], "test_heldout": metrics["test_heldout"],
    }, indent=2, sort_keys=True))
    return 0


def eval_command(args: argparse.Namespace) -> int:
    model = VerifierV0.load(args.model)
    examples = load_examples(args.data)
    if args.split == "all":
        result = {s: model.evaluate_split(examples, s) for s in ("train", "val", "test_heldout")}
        result["all"] = model.evaluate_rows(examples)
    else:
        result = model.evaluate_split(examples, args.split)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def predict_command(args: argparse.Namespace) -> int:
    model = VerifierV0.load(args.model)
    if args.example_json:
        row = json.loads(args.example_json)
    else:
        if args.before_json is None or args.after_json is None or args.action_json is None:
            raise SystemExit("predict needs --example-json or --before-json --after-json --action-json")
        row = {
            "before_state": json.loads(args.before_json),
            "after_state": json.loads(args.after_json),
            "action": json.loads(args.action_json),
        }
        if args.outcome_json:
            row["outcome"] = json.loads(args.outcome_json)
        if args.expect_json:
            row["expect"] = json.loads(args.expect_json)
        if args.events_json:
            row["events"] = json.loads(args.events_json)
    decision = model.verify(
        row.get("before_state") or {}, row.get("after_state") or row.get("before_state") or {},
        row.get("action") or {}, actual_delta=row.get("actual_delta"),
        expect=row.get("expect"), outcome=row.get("outcome"),
        events=row.get("events") or [], actor_key=row.get("actor_key"),
        before_rev=row.get("before_rev"), after_rev=row.get("after_rev"),
        key_rev_before=row.get("key_rev_before"), key_rev_after=row.get("key_rev_after"),
        goal_view=row.get("goal_view"), dry_run=bool(args.dry_run),
    )
    print(json.dumps(decision.to_dict(), indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tide.verifier")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default=str(DEFAULT_DATA))
    t.add_argument("--out", default=str(DEFAULT_WEIGHTS.parent))
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=25)
    t.add_argument("--lr", type=float, default=0.35)
    t.add_argument("--l2", type=float, default=1e-3)
    t.add_argument("--ablation", choices=["none", "no_expected_diff"], default="none")
    e = sub.add_parser("eval")
    e.add_argument("--model", default=str(DEFAULT_WEIGHTS.parent))
    e.add_argument("--data", default=str(DEFAULT_DATA))
    e.add_argument("--split", default="val")
    pr = sub.add_parser("predict")
    pr.add_argument("--model", default=str(DEFAULT_WEIGHTS.parent))
    pr.add_argument("--example-json", default=None)
    pr.add_argument("--before-json", default=None)
    pr.add_argument("--after-json", default=None)
    pr.add_argument("--action-json", default=None)
    pr.add_argument("--outcome-json", default=None)
    pr.add_argument("--expect-json", default=None)
    pr.add_argument("--events-json", default=None)
    pr.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.command == "train":
        return train_command(args)
    if args.command == "eval":
        return eval_command(args)
    if args.command == "predict":
        return predict_command(args)
    return 2


__all__ = [
    "VERSION", "WEIGHTS_SCHEMA", "METRICS_SCHEMA", "VERIFIER_MODES",
    "VERIFIER_ERROR", "DEFAULT_WEIGHTS", "DEFAULT_DATA",
    "ExpectedDiff", "derive_expected_diff", "extract_verifier_features",
    "VerifierDecision", "VerifierV0", "DeterministicVerifierBaseline",
    "load_examples", "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
