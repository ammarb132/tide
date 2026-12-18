"""Deterministic real-Ledger transition dataset for ``tide-verifier-v0``.

    PYTHONPATH=src python3 -m tide.generate_verifier data/d3_verifier 0

Every example is produced by replaying a real transition through
``Ledger(TideSim)``, ``Ledger(MultiAppWorld(..., latency_scale=0.0))`` or
``Ledger(BrowserWorld(FakeBrowserTransport(op_delay_ms=0.0)))``.  Snapshots
are compacted only by omitting protocol defaults/volatile fields; secure
element values are never copied.  Splits are strictly disjoint on scenario ids
and payloads.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from .browser import BrowserWorld, FakeBrowserTransport
from .ledger import Ledger
from .protocol import Outcome, State, validate_action
from .sim import GEOMETRY, TideSim
from .verifier import (
    _eval_expect_on_state,
    _path_get,
    _placement_from_bounds,
    derive_expected_diff,
)
from .world import MultiAppWorld

DATASET_SCHEMA = "tide.dataset.verifier.v0.1"
BENCH_SCHEMA = "tide.bench.verifier.v0.1"
GEN_VERSION = "tide-generate-verifier-v0.1"
WORLDS = ("TideSim", "MultiAppWorld", "BrowserWorld")
FAMILIES = (
    "clean_verified",
    "verified_with_benign_external",
    "noop_silent_failure",
    "wrong_target_or_effect",
    "expect_mismatch",
    "regression_or_clobber",
    "stale_external_only",
)
BENCH_CATEGORIES = (
    "clean_verified",
    "benign_external_concurrent",
    "noop_silent_failure",
    "wrong_target_or_effect",
    "expect_mismatch",
    "stale_regression_external",
)
SPLIT_COUNTS = {
    "train": {
        "clean_verified": 84, "verified_with_benign_external": 70,
        "noop_silent_failure": 42, "wrong_target_or_effect": 42,
        "expect_mismatch": 37, "regression_or_clobber": 33,
        "stale_external_only": 28,
    },
    "val": {
        "clean_verified": 21, "verified_with_benign_external": 18,
        "noop_silent_failure": 11, "wrong_target_or_effect": 11,
        "expect_mismatch": 10, "regression_or_clobber": 8,
        "stale_external_only": 7,
    },
    "test_heldout": {
        "clean_verified": 21, "verified_with_benign_external": 17,
        "noop_silent_failure": 10, "wrong_target_or_effect": 10,
        "expect_mismatch": 9, "regression_or_clobber": 8,
        "stale_external_only": 7,
    },
}
PAYLOAD_TOKENS = {
    "train": [f"tr{i:02d}-acorn" for i in range(32)],
    "val": [f"va{i:02d}-birch" for i in range(24)],
    "test_heldout": [f"te{i:02d}-cedar" for i in range(24)],
    "bench": [f"tb{i:02d}-quasar" for i in range(24)],
}


def _payload(split: str, index: int) -> str:
    bank = PAYLOAD_TOKENS[split]
    return f"{bank[index % len(bank)]}-p{index:03d}"


def _world_start(world_name: str) -> dict:
    if world_name == "TideSim":
        return {"app": "notes", "note": "", "page": "home", "scroll": 0,
                "query": "", "focused_id": None}
    if world_name == "MultiAppWorld":
        return {
            "chrome": {"opened": True, "page": "home", "scroll": 0, "query": "", "focused_id": None},
            "safari": {"opened": True, "page": "docs", "scroll": 0, "focused_id": None},
            "notes": {"opened": True, "note": "", "focused_id": None},
            "calendar": {"opened": True, "event_title": "", "focused_id": None},
            "mail": {"opened": True, "draft": "", "focused_id": None},
            "active_app": "chrome",
        }
    return {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}}


def _new_ledger(world_name: str, start: dict):
    if world_name == "TideSim":
        world = TideSim(copy.deepcopy(start))
    elif world_name == "MultiAppWorld":
        world = MultiAppWorld(copy.deepcopy(start), latency_scale=0.0)
    elif world_name == "BrowserWorld":
        world = BrowserWorld(FakeBrowserTransport(op_delay_ms=0.0), start=copy.deepcopy(start))
    else:
        raise ValueError(f"unknown world {world_name!r}")
    return world, Ledger(world)


def _element_surface(eid: str, state: dict) -> str | None:
    if not isinstance(eid, str) or "." not in eid:
        return None
    head = eid.split(".", 1)[0]
    if head in ("notes", "browser", "chrome", "safari", "calendar", "mail", "tab_a", "tab_b"):
        return head
    return None


def _state_active_surface_raw(state: dict) -> str | None:
    for w in state.get("windows", []) or []:
        if isinstance(w, dict) and w.get("focused"):
            wid = str(w.get("id") or "")
            if wid.startswith("w-tab"):
                return str(w.get("app") or wid[2:])
            if wid.startswith("w-"):
                return str(w.get("app") or wid[2:])
            if w.get("app") and str(w.get("app")) == str(state.get("app")):
                return str(w.get("app"))
    return str(state.get("app") or "") or None


def _compact_state(state: dict, action: dict | None = None, actor_key: str | None = None) -> dict:
    """Protocol-valid compact snapshot; never copies secure element values."""
    s = copy.deepcopy(state)
    s.pop("ts", None)
    s.pop("history", None)
    s.setdefault("schema", "tide.state.v0")
    s.pop("window", None)
    act = action if isinstance(action, dict) else {}
    active = _state_active_surface_raw(state)
    targets: set[str] = set()
    if active:
        targets.add(active)
    if actor_key:
        targets.add(str(actor_key))
    app = act.get("app")
    if isinstance(app, str) and app:
        targets.add(app.strip().lower())
    eid_action = act.get("element_id") if isinstance(act.get("element_id"), str) else None
    pref = _element_surface(eid_action or "", state)
    if pref:
        targets.add(pref)
    kind = "browser" if (s.get("bundle") == "chromium" or any(
        str(w.get("id") or "").startswith("w-tab") for w in s.get("windows", []) or [] if isinstance(w, dict)
    )) else ("multi" if any(str(w.get("id") or "").startswith("w-") for w in s.get("windows", []) or [] if isinstance(w, dict)) else "sim")
    if kind == "browser":
        targets = {t if t in ("tab_a", "tab_b") else ("tab_a" if t in ("browser", "chromium", "tide", "") else t) for t in targets}
    focused_id = s.get("focused_id")
    els = []
    for raw in s.get("elements", []) or []:
        if not isinstance(raw, dict):
            continue
        secure = raw.get("secure") is True
        eid = str(raw.get("id", ""))
        el_surface = _element_surface(eid, s)
        keep = (
            eid == eid_action or eid == focused_id or raw.get("focused") is True or
            secure or raw.get("enabled") is False or
            (raw.get("value") not in (None, ""))
        )
        # Non-text controls on unrelated surfaces carry no decision signal.
        if not keep and raw.get("role") == "textbox" and (el_surface in targets or el_surface is None):
            keep = True
        if not keep:
            continue
        el: dict[str, Any] = {"id": str(raw.get("id", "")), "role": str(raw.get("role", ""))}
        if raw.get("enabled") is False:
            el["enabled"] = False
        if raw.get("focused") is True:
            el["focused"] = True
        if secure:
            # Security flag is retained; value is never read or copied.
            el["secure"] = True
        elif raw.get("value") is not None:
            el["value"] = raw.get("value")
        els.append(el)
    s["elements"] = els
    wins = []
    for raw in s.get("windows", []) or []:
        if not isinstance(raw, dict):
            continue
        wa = str(raw.get("app") or "")
        wid = str(raw.get("id") or "")
        wsurface = wa or (wid[2:] if wid.startswith("w-") else wid)
        if kind != "sim" and wsurface not in targets and not raw.get("focused"):
            continue
        w: dict[str, Any] = {}
        for k in ("id", "app", "title", "bounds", "focused", "url", "scroll", "focused_id"):
            if k in raw and raw[k] is not None:
                w[k] = copy.deepcopy(raw[k])
        # goal is redundant for decisions and large; omit it from stored rows.
        wins.append(w)
    s["windows"] = wins
    return s


def _clean_case(world_name: str, variant: int, payload: str):
    """Return (start, setup, actor_key, action, payloads)."""
    if world_name == "TideSim":
        i = variant % 16
        if i == 0:
            return {"app": "notes", "note": "", "focused_id": None}, [], "browser", {"op": "open_app", "app": "browser"}, []
        if i == 1:
            return {"app": "browser", "page": "home"}, [], "browser", {"op": "click", "element_id": "browser.nav.docs"}, []
        if i == 2:
            return {"app": "browser", "page": "docs"}, [], "browser", {"op": "click", "element_id": "browser.nav.pricing"}, []
        if i == 3:
            return {"app": "browser", "page": "home"}, [], "browser", {"op": "click", "element_id": "browser.search"}, []
        if i == 4:
            return {"app": "notes", "note": ""}, [], "notes", {"op": "type", "element_id": "notes.body", "text": payload}, [payload]
        if i == 5:
            return {"app": "browser", "page": "home", "query": ""}, [], "browser", {"op": "type", "element_id": "browser.search", "text": payload}, [payload]
        if i == 6:
            return {"app": "browser", "page": "home", "query": "seed", "focused_id": "browser.search"}, [], "browser", {"op": "press", "key": "Enter"}, []
        if i == 7:
            return {"app": "browser", "page": "docs", "scroll": 0}, [], "browser", {"op": "scroll", "direction": "down", "amount": 2}, []
        if i == 8:
            return {"app": "browser", "page": "docs", "scroll": 300}, [], "browser", {"op": "scroll", "direction": "up", "amount": 2}, []
        if i == 9:
            return {"app": "browser", "page": "home"}, [], "browser", {"op": "set_window", "where": "left"}, []
        if i == 10:
            setup = [
                ({"op": "type", "element_id": "notes.body", "text": "seed draft"}, "notes"),
                ({"op": "click", "element_id": "notes.new"}, "notes"),
            ]
            return {"app": "notes", "note": ""}, setup, "notes", {"op": "undo"}, []
        if i == 11:
            return {"app": "notes"}, [], "browser", {"op": "focus_window", "app": "browser"}, []
        if i == 12:
            return {"app": "notes", "note": "old note"}, [], "notes", {"op": "click", "element_id": "notes.new"}, []
        if i == 13:
            return {"app": "notes"}, [], "notes", {"op": "wait", "ms": 5}, []
        if i == 14:
            return {"app": "notes"}, [], "notes", {"op": "ask", "question": "Ready to continue?"}, []
        return {"app": "browser", "page": "home"}, [], "browser", {"op": "done", "summary": "finished"}, []

    if world_name == "MultiAppWorld":
        i = variant % 20
        base = _world_start("MultiAppWorld")
        if i == 0:
            s = copy.deepcopy(base); s["chrome"].update({"page": "home", "focused_id": None}); s["notes"]["opened"] = False; s["active_app"] = "chrome"
            return s, [], "notes", {"op": "open_app", "app": "notes"}, []
        if i == 1:
            s = copy.deepcopy(base); s["active_app"] = "notes"
            return s, [], "chrome", {"op": "focus_window", "app": "chrome"}, []
        if i == 2:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"]["page"] = "home"
            return s, [], "chrome", {"op": "click", "element_id": "chrome.nav.docs"}, []
        if i == 3:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"]["page"] = "home"
            return s, [], "chrome", {"op": "click", "element_id": "chrome.search"}, []
        if i == 4:
            s = copy.deepcopy(base); s["active_app"] = "notes"; s["notes"]["note"] = "old note"; s["notes"]["focused_id"] = None
            return s, [], "notes", {"op": "click", "element_id": "notes.new"}, []
        if i == 5:
            s = copy.deepcopy(base); s["active_app"] = "notes"; s["notes"]["note"] = "draft"; s["notes"]["focused_id"] = None
            return s, [], "notes", {"op": "click", "element_id": "notes.body"}, []
        if i == 6:
            s = copy.deepcopy(base); s["active_app"] = "calendar"; s["calendar"]["event_title"] = ""
            return s, [], "calendar", {"op": "type", "element_id": "calendar.title", "text": payload}, [payload]
        if i == 7:
            s = copy.deepcopy(base); s["active_app"] = "mail"; s["mail"]["draft"] = ""
            return s, [], "mail", {"op": "type", "element_id": "mail.body", "text": payload}, [payload]
        if i == 8:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"]["page"] = "home"; s["chrome"]["query"] = ""
            return s, [], "chrome", {"op": "type", "element_id": "chrome.search", "text": payload}, [payload]
        if i == 9:
            s = copy.deepcopy(base); s["active_app"] = "notes"; s["notes"]["note"] = ""
            return s, [], "notes", {"op": "type", "element_id": "notes.body", "text": payload}, [payload]
        if i == 10:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"].update({"page": "home", "query": "seed", "focused_id": "chrome.search"})
            return s, [], "chrome", {"op": "press", "key": "Enter"}, []
        if i == 11:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"]["focused_id"] = "chrome.nav.docs"
            return s, [], "chrome", {"op": "press", "key": "Escape"}, []
        if i == 12:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"].update({"page": "docs", "scroll": 0})
            return s, [], "chrome", {"op": "scroll", "direction": "down", "amount": 2}, []
        if i == 13:
            s = copy.deepcopy(base); s["active_app"] = "safari"; s["safari"].update({"page": "docs", "scroll": 300})
            return s, [], "safari", {"op": "scroll", "direction": "up", "amount": 2}, []
        if i == 14:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"]["placement"] = "center"
            return s, [], "chrome", {"op": "set_window", "where": "left"}, []
        if i == 15:
            s = copy.deepcopy(base); s["active_app"] = "notes"; s["notes"]["note"] = ""
            setup = [
                ({"op": "type", "element_id": "notes.body", "text": "seed draft"}, "notes"),
                ({"op": "click", "element_id": "notes.new"}, "notes"),
            ]
            return s, setup, "notes", {"op": "undo"}, []
        if i == 16:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["safari"]["opened"] = False
            return s, [], "safari", {"op": "open_app", "app": "safari"}, []
        if i == 17:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"]["page"] = "docs"
            return s, [], "chrome", {"op": "click", "element_id": "chrome.nav.pricing"}, []
        if i == 18:
            s = copy.deepcopy(base); s["active_app"] = "chrome"
            return s, [], "chrome", {"op": "wait", "ms": 5}, []
        if i == 19:
            s = copy.deepcopy(base); s["active_app"] = "chrome"
            return s, [], "chrome", {"op": "done", "summary": "finished"}, []

    # BrowserWorld
    i = variant % 17
    defaults = {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}}
    if i == 0:
        return defaults, [], "tab_b", {"op": "open_app", "app": "tab_b"}, []
    if i == 1:
        return defaults, [], "tab_b", {"op": "focus_window", "app": "tab_b"}, []
    if i == 2:
        return defaults, [], "tab_a", {"op": "click", "element_id": "tab_a.nav-docs"}, []
    if i == 3:
        return defaults, [], "tab_a", {"op": "click", "element_id": "tab_a.nav-pricing"}, []
    if i == 4:
        return defaults, [], "tab_a", {"op": "click", "element_id": "tab_a.search-q"}, []
    if i == 5:
        return {"tab_a": {"start": "notes"}, "tab_b": {"start": "docs"}}, [], "tab_a", {"op": "click", "element_id": "tab_a.note-body"}, []
    if i == 6:
        return defaults, [], "tab_a", {"op": "type", "element_id": "tab_a.search-q", "text": payload}, [payload]
    if i == 7:
        return {"tab_a": {"start": "notes"}, "tab_b": {"start": "docs"}}, [], "tab_a", {"op": "type", "element_id": "tab_a.note-body", "text": payload}, [payload]
    if i == 8:
        setup = [({"op": "type", "element_id": "tab_a.search-q", "text": payload}, "tab_a")]
        return defaults, setup, "tab_a", {"op": "press", "key": "Enter"}, [payload]
    if i == 9:
        return {"tab_a": {"start": "docs"}, "tab_b": {"start": "home"}}, [], "tab_a", {"op": "scroll", "direction": "down", "amount": 2}, []
    if i == 10:
        setup = [({"op": "scroll", "direction": "down", "amount": 2}, "tab_a")]
        return {"tab_a": {"start": "docs"}, "tab_b": {"start": "home"}}, setup, "tab_a", {"op": "scroll", "direction": "up", "amount": 2}, []
    if i == 11:
        return defaults, [], "tab_a", {"op": "set_window", "where": "left"}, []
    if i == 12:
        return {"tab_a": {"start": "settings"}, "tab_b": {"start": "docs"}}, [], "tab_a", {"op": "click", "element_id": "tab_a.nav-docs"}, []
    if i == 13:
        return {"tab_a": {"start": "docs"}, "tab_b": {"start": "home"}}, [], "tab_a", {"op": "click", "element_id": "tab_a.docs-install"}, []
    if i == 14:
        return defaults, [], "tab_a", {"op": "wait", "ms": 5}, []
    if i == 15:
        return {"tab_a": {"start": "notes"}, "tab_b": {"start": "docs"}}, [], "tab_a", {"op": "ask", "question": "Ready to continue?"}, []
    return defaults, [], "tab_a", {"op": "done", "summary": "finished"}, []


def _pick_clean(world_name: str, variant: int, payload: str, *, changed_only: bool = False):
    n = 17 if world_name == "BrowserWorld" else (20 if world_name == "MultiAppWorld" else 16)
    for off in range(n):
        case = _clean_case(world_name, variant + off, payload)
        action = case[3]
        if changed_only and action.get("op") not in ("open_app", "focus_window", "click", "type", "press", "scroll", "set_window", "undo"):
            continue
        return case
    return _clean_case(world_name, variant, payload)


def _goal_candidates(world_name: str, action: dict, actor_key: str | None, goal_view: dict) -> list[str]:
    op = str(action.get("op") or "")
    if world_name == "TideSim":
        paths: list[tuple[str, str]] = []
        app = str(goal_view.get("app") or "")
        if op == "type":
            paths.append(("note" if action.get("element_id", "").endswith("notes.body") else "query", "note" if action.get("element_id", "").endswith("notes.body") else "query"))
        if op == "click":
            eid = str(action.get("element_id") or "")
            if "nav." in eid or "open-docs" in eid:
                paths.append(("page", "page"))
        if op in ("scroll",):
            paths.append(("scroll", "scroll"))
        if op in ("open_app", "focus_window"):
            paths.append(("app", "app"))
        if op == "set_window":
            paths.append((f"placement.{app}", "placement"))
        if op == "ask":
            paths.append(("asked", "asked"))
        if op == "undo":
            paths.append(("note", "note"))
        paths.extend([("note", "note"), ("query", "query"), ("page", "page"),
                      ("scroll", "scroll"), ("focused_id", "focused_id"),
                      ("app", "app"), ("asked", "asked")])
        return [p for p, _ in paths]
    if world_name == "MultiAppWorld":
        app = str(actor_key or "")
        eid = str(action.get("element_id") or "")
        if not app and "." in eid:
            app = eid.split(".", 1)[0]
        if not app:
            app = str(goal_view.get("active_app") or "")
        paths: list[str] = []
        if op == "type":
            if eid.endswith(".search") or (not eid and app in ("chrome", "safari")):
                paths.append(f"{app}.query")
            elif eid.endswith("notes.body") or app == "notes":
                paths.append(f"{app}.note")
            elif eid.endswith("calendar.title") or app == "calendar":
                paths.append(f"{app}.event_title")
            elif eid.endswith("mail.body") or app == "mail":
                paths.append(f"{app}.draft")
        if op == "click" and (".nav." in eid or ".search" in eid):
            paths.append(f"{eid.split('.', 1)[0]}.page")
        if op in ("open_app", "focus_window"):
            paths.append("active_app")
        if op == "set_window":
            paths.append(f"{app}.placement")
        if op == "scroll":
            paths.append(f"{app}.scroll")
        if op == "ask":
            paths.append("asked")
        if op == "undo":
            paths.append("notes.note")
        paths.extend([f"{app}.page", f"{app}.query", f"{app}.scroll",
                      f"{app}.placement", f"{app}.focused_id", "active_app",
                      "asked", f"{app}.note", f"{app}.event_title", f"{app}.draft"])
        return paths
    surface = str(actor_key or "")
    eid = str(action.get("element_id") or "")
    if not surface and "." in eid:
        surface = eid.split(".", 1)[0]
    if not surface:
        surface = str(goal_view.get("active_surface") or "tab_a")
    paths: list[str] = []
    if op == "type":
        if "search-q" in eid:
            paths.append(f"{surface}.input_value")
        elif "note-body" in eid:
            paths.append(f"{surface}.note")
        elif "message-input" in eid:
            paths.append(f"{surface}.message")
    if op == "click" and "nav-" in eid:
        paths.append(f"{surface}.page")
    if op in ("open_app", "focus_window"):
        paths.append("active_surface")
    if op == "click" and "search-q" in eid:
        paths.append(f"{surface}.focused_id")
    if op == "set_window":
        paths.append(f"{surface}.placement")
    if op == "scroll":
        paths.append(f"{surface}.scroll")
    if op == "press":
        paths.append(f"{surface}.page")
        paths.append(f"{surface}.focused_id")
    if op == "ask":
        paths.append("asked")
    paths.extend([f"{surface}.page", f"{surface}.input_value", f"{surface}.note",
                  f"{surface}.message", f"{surface}.scroll", f"{surface}.focused_id",
                  f"{surface}.placement", f"{surface}.title", f"{surface}.url",
                  "active_surface", "asked"])
    return paths


def _make_expect(
    world_name: str,
    action: dict,
    actor_key: str | None,
    goal_view: dict,
    after_compact: dict,
    payload: str,
    variant: int,
    want: bool,
) -> dict:
    paths = _goal_candidates(world_name, action, actor_key, goal_view)
    for path in paths:
        actual = _path_get(goal_view, path)
        if actual is None and not isinstance(actual, bool):
            continue
        if want:
            if isinstance(actual, bool):
                expr = {"eq": [path, actual]}
            elif isinstance(actual, (int, float)):
                expr = {"gte": [path, actual]} if variant % 2 else {"eq": [path, actual]}
            elif isinstance(actual, str):
                if actual and variant % 3 == 1:
                    expr = {"contains": [path, actual[-min(len(actual), 5):]]}
                else:
                    expr = {"eq": [path, actual]}
            else:
                continue
            ok, _ratio = _eval_expect_on_state(expr, after_compact)
            if ok is True:
                return expr
        else:
            if isinstance(actual, bool):
                expr = {"eq": [path, not actual]}
            elif isinstance(actual, (int, float)):
                expr = {"eq": [path, actual + 7]}
            elif isinstance(actual, str):
                expr = {"eq": [path, actual + "-expected-other"]} if variant % 2 else {
                    "contains": [path, payload + "-not-present"]}
            else:
                expr = {"eq": [path, payload]}
            ok, _ratio = _eval_expect_on_state(expr, after_compact)
            if ok is False:
                return expr
    if want:
        return {"ne": ["__verifier_expect_probe__", "unsatisfied"]}
    return {"eq": ["__verifier_expect_probe__", payload]}


def _apply_setup(ledger: Ledger, setup: list, scenario_id: str) -> None:
    for j, item in enumerate(setup or []):
        action, actor = item
        errs = validate_action(action)
        if errs:
            raise AssertionError(f"{scenario_id}: invalid setup action {action!r}: {errs}")
        out = ledger.apply(action, actor_key=actor, cause=f"action:{scenario_id}:setup{j}")
        if not out.ok:
            raise AssertionError(f"{scenario_id}: setup failed {action!r}: {out.error}")


def _outcome_dict(out: Outcome, *, force_ok_verified: bool | None = None) -> dict:
    ok = bool(out.ok)
    verified = bool(out.verified)
    if force_ok_verified is not None:
        ok = verified = bool(force_ok_verified)
    return {
        "ok": ok, "verified": verified, "effect": str(out.effect or ""),
        "error": out.error if ok else (out.error or out.effect or "failed"),
    }


def _finish_row(
    ledger: Ledger,
    *,
    world_name: str,
    family: str,
    split: str,
    scenario_id: str,
    variant: int,
    payload: str,
    payloads: list[str],
    before_rev: int,
    before_state_full: dict,
    action: dict,
    actor_key: str | None,
    outcome: dict,
    expect: dict | None,
    label: int,
    key_rev_before: int | None,
) -> dict:
    after_full = ledger.snapshot()
    after_compact = _compact_state(after_full, action, actor_key)
    before_compact = _compact_state(before_state_full, action, actor_key)
    after_rev = ledger.rev
    delta = ledger.delta(before_rev)
    raw_events = ledger.events(before_rev)
    events = [
        {k: copy.deepcopy(ev[k]) for k in ("schema", "rev", "cause", "key", "app", "source", "what") if k in ev}
        for ev in raw_events
    ]
    if expect is not None:
        ok, _ratio = _eval_expect_on_state(expect, after_compact)
        if (label == 1 and ok is not True and family in ("clean_verified", "verified_with_benign_external")):
            raise AssertionError(f"{scenario_id}: expected true expect failed on compact projection: {expect!r}")
        if family == "expect_mismatch" and ok is not False:
            raise AssertionError(f"{scenario_id}: expected false expect evaluated {ok!r}")
    State.from_dict(before_compact)
    State.from_dict(after_compact)
    if validate_action(action):
        raise AssertionError(f"{scenario_id}: invalid action {action!r}")
    for el in before_compact.get("elements", []) + after_compact.get("elements", []):
        if el.get("secure") is True and el.get("value") is not None:
            raise AssertionError(f"{scenario_id}: leaked secure element value")
    return {
        "schema": DATASET_SCHEMA,
        "scenario_id": scenario_id,
        "split": split,
        "family": family,
        "world": world_name,
        "variant": int(variant),
        "label": int(label),
        "op": str(action.get("op") or ""),
        "action": copy.deepcopy(action),
        "actor_key": actor_key,
        "before_state": before_compact,
        "after_state": after_compact,
        "actual_delta": delta,
        "before_rev": int(before_rev),
        "after_rev": int(after_rev),
        "key_rev_before": key_rev_before,
        "key_rev_after": ledger.key_rev(actor_key) if actor_key is not None else None,
        "events": events,
        "outcome": outcome,
        "expect": copy.deepcopy(expect) if expect is not None else None,
        "payload": payload,
        "payloads": sorted(set([payload] + list(payloads or []))),
    }


def _build_clean(world_name: str, split: str, family: str, variant: int, payload: str, scenario_id: str) -> dict:
    start, setup, actor, action, used = _pick_clean(world_name, variant, payload)
    world, ledger = _new_ledger(world_name, start)
    _apply_setup(ledger, setup, scenario_id)
    before_rev = ledger.rev
    before_state = ledger.snapshot()
    key_rev_before = ledger.key_rev(actor) if actor is not None else None
    errs = validate_action(action)
    if errs:
        raise AssertionError(f"{scenario_id}: invalid action {action!r}: {errs}")
    out = ledger.apply(action, actor_key=actor, cause=f"action:{scenario_id}")
    expect = None
    if variant % 2 == 0 and action.get("op") not in ("wait", "done"):
        after_compact = _compact_state(ledger.snapshot())
        expect = _make_expect(world_name, action, actor, world.goal_view(), after_compact, payload, variant, True)
    return _finish_row(
        ledger, world_name=world_name, family=family, split=split,
        scenario_id=scenario_id, variant=variant, payload=payload, payloads=used,
        before_rev=before_rev, before_state_full=before_state, action=action,
        actor_key=actor, outcome=_outcome_dict(out), expect=expect, label=1,
        key_rev_before=key_rev_before,
    )


def _browser_external_navigation(world: BrowserWorld, surface: str, target: str) -> None:
    world.transport.eval_external(surface, f"navigate:#{target}")
    res = world.transport.snapshot(surface)
    g = world.transport.goal_view(surface)["goal_view"]
    world._update_from_event(surface, res.get("snapshot"), g)  # noqa: SLF001


def _build_benign_external(world_name: str, split: str, family: str, variant: int, payload: str, scenario_id: str) -> dict:
    start, setup, actor, action, used = _pick_clean(world_name, variant, payload, changed_only=True)
    start = copy.deepcopy(start)
    if world_name == "MultiAppWorld":
        for app in ("chrome", "safari", "notes", "calendar", "mail"):
            app_state = start.get(app)
            if isinstance(app_state, dict):
                app_state["opened"] = True
            else:
                start[app] = {"opened": True}
        start.setdefault("active_app", "chrome")
    world, ledger = _new_ledger(world_name, start)
    _apply_setup(ledger, setup, scenario_id)
    before_rev = ledger.rev
    before_state = ledger.snapshot()
    key_rev_before = ledger.key_rev(actor) if actor is not None else None
    target = actor or ""
    if world_name == "TideSim":
        target = actor or str(before_state.get("app") or "notes")
        other = "browser" if target != "browser" else "notes"

        def mut(w, app=other):
            w.placement[app] = "right"

        ledger.ingest_event("os", other, "unrelated background window", cause="external", key=other, mutator=mut)
    elif world_name == "MultiAppWorld":
        target = actor or str(before_state.get("app") or "chrome")
        other = next(a for a in ("safari", "chrome", "notes", "calendar", "mail") if a != target)

        def mut(w, app=other):
            st = w._apps[app]  # noqa: SLF001
            if app in ("chrome", "safari"):
                st["page"] = "pricing" if st.get("page") != "pricing" else "docs"
            elif app == "notes":
                st["note"] = st.get("note", "") + " external side note"
            elif app == "calendar":
                st["event_title"] = st.get("event_title", "") + " side event"
            elif app == "mail":
                st["draft"] = st.get("draft", "") + " side draft"

        ledger.ingest_event("os", other, "unrelated background update", cause="external", key=other, mutator=mut)
    else:
        target = actor or str(action.get("app") or "tab_a")
        if target not in ("tab_a", "tab_b"):
            target = "tab_a"
        other = "tab_b" if target == "tab_a" else "tab_a"

        def mut(w, surf=other):
            _browser_external_navigation(w, surf, "pricing")

        ledger.ingest_event("fake.dom", other, "unrelated background navigation", cause="external", key=other, mutator=mut)
    out = ledger.apply(action, actor_key=actor, cause=f"action:{scenario_id}")
    expect = None
    if variant % 3 == 0:
        after_compact = _compact_state(ledger.snapshot())
        expect = _make_expect(world_name, action, actor, world.goal_view(), after_compact, payload, variant, True)
    return _finish_row(
        ledger, world_name=world_name, family=family, split=split,
        scenario_id=scenario_id, variant=variant, payload=payload, payloads=used,
        before_rev=before_rev, before_state_full=before_state, action=action,
        actor_key=actor, outcome=_outcome_dict(out), expect=expect, label=1,
        key_rev_before=key_rev_before,
    )


def _noop_case(world_name: str, variant: int, payload: str):
    """Return (start, setup, actor, action)."""
    if world_name == "TideSim":
        cases = [
            ({"app": "browser", "page": "docs", "scroll": 0}, [], "browser", {"op": "scroll", "direction": "up", "amount": 1}),
            ({"app": "browser", "page": "docs"}, [], "browser", {"op": "click", "element_id": "browser.upgrade"}),
            ({"app": "browser", "page": "home"}, [], "browser", {"op": "click", "element_id": "browser.missing"}),
            ({"app": "notes", "note": ""}, [], "notes", {"op": "undo"}),
            ({"app": "notes"}, [], "notes", {"op": "press", "key": "Enter"}),
            ({"app": "notes"}, [], "notes", {"op": "type", "element_id": "browser.search", "text": payload}),
            ({"app": "notes"}, [], "notes", {"op": "click", "element_id": "notes.trash"}),
            ({"app": "notes", "note": "x", "focused_id": None}, [], "notes", {"op": "open_app", "app": "notes"}),
            ({"app": "notes", "note": "x", "focused_id": "notes.body"}, [], "notes", {"op": "click", "element_id": "notes.body"}),
            ({"app": "browser", "page": "docs", "placement": {"notes": "center", "browser": "left"}}, [], "browser", {"op": "set_window", "where": "left"}),
            ({"app": "browser", "page": "home", "query": "", "focused_id": "browser.search"}, [], "browser", {"op": "click", "element_id": "browser.search"}),
        ]
    elif world_name == "MultiAppWorld":
        base = _world_start("MultiAppWorld")
        cases = []
        s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"].update({"page": "docs", "scroll": 0})
        cases.append((s, [], "chrome", {"op": "scroll", "direction": "up", "amount": 1}))
        s = copy.deepcopy(base); s["active_app"] = "notes"; s["notes"]["note"] = ""
        cases.append((s, [], "notes", {"op": "undo"}))
        s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"]["focused_id"] = None
        cases.append((s, [], "chrome", {"op": "press", "key": "Enter"}))
        s = copy.deepcopy(base); s["active_app"] = "notes"
        cases.append((s, [], "notes", {"op": "click", "element_id": "notes.trash"}))
        s = copy.deepcopy(base); s["active_app"] = "chrome"
        cases.append((s, [], "chrome", {"op": "click", "element_id": "chrome.missing"}))
        s = copy.deepcopy(base); s["active_app"] = "chrome"
        cases.append((s, [], "chrome", {"op": "type", "element_id": "chrome.nav.docs", "text": payload}))
        s = copy.deepcopy(base); s["active_app"] = "mail"
        cases.append((s, [], "mail", {"op": "click", "element_id": "mail.send"}))
        s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"].update({"focused_id": None, "page": "home"})
        cases.append((s, [], "chrome", {"op": "open_app", "app": "chrome"}))
        s = copy.deepcopy(base); s["active_app"] = "notes"; s["notes"].update({"note": "x", "focused_id": "notes.body"})
        cases.append((s, [], "notes", {"op": "click", "element_id": "notes.body"}))
        s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"]["placement"] = "left"
        cases.append((s, [], "chrome", {"op": "set_window", "where": "left"}))
        s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"].update({"focused_id": None, "page": "home"})
        cases.append((s, [], "chrome", {"op": "focus_window", "app": "chrome"}))
    else:
        d = {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}}
        cases = [
            ({"tab_a": {"start": "settings"}, "tab_b": {"start": "docs"}}, [], "tab_a", {"op": "click", "element_id": "tab_a.disabled-action"}),
            ({"tab_a": {"start": "settings"}, "tab_b": {"start": "docs"}}, [], "tab_a", {"op": "click", "element_id": "tab_a.api-secret"}),
            ({"tab_a": {"start": "settings"}, "tab_b": {"start": "docs"}}, [], "tab_a", {"op": "click", "element_id": "tab_a.delete-account"}),
            (d, [], "tab_a", {"op": "click", "element_id": "tab_a.missing"}),
            (d, [], "tab_a", {"op": "type", "element_id": "tab_a.nav-home", "text": payload}),
            (d, [], "tab_a", {"op": "click", "element_id": "tab_a.shop-checkout"}),
            ({"tab_a": {"start": "notes"}, "tab_b": {"start": "docs"}}, [], "tab_a", {"op": "undo"}),
            (d, [], "tab_a", {"op": "open_app", "app": "tab_a"}),
            (d, [], "tab_a", {"op": "focus_window", "app": "browser"}),
            ({"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}},
             [({"op": "type", "element_id": "tab_a.search-q", "text": payload}, "tab_a")], "tab_a", {"op": "press", "key": "Escape"}),
        ]
    return cases[variant % len(cases)]


def _build_noop(world_name: str, split: str, family: str, variant: int, payload: str, scenario_id: str) -> dict:
    start, setup, actor, action = _noop_case(world_name, variant, payload)
    world, ledger = _new_ledger(world_name, start)
    _apply_setup(ledger, setup, scenario_id)
    before_rev = ledger.rev
    before_state = ledger.snapshot()
    key_rev_before = ledger.key_rev(actor) if actor is not None else None
    errs = validate_action(action)
    if errs:
        raise AssertionError(f"{scenario_id}: invalid noop action {action!r}: {errs}")
    out = ledger.apply(action, actor_key=actor, cause=f"action:{scenario_id}")
    return _finish_row(
        ledger, world_name=world_name, family=family, split=split,
        scenario_id=scenario_id, variant=variant, payload=payload,
        payloads=[payload] if action.get("op") == "type" else [],
        before_rev=before_rev, before_state_full=before_state, action=action,
        actor_key=actor, outcome=_outcome_dict(out), expect=None, label=0,
        key_rev_before=key_rev_before,
    )


def _wrong_case(world_name: str, variant: int, payload: str):
    """Return (start, setup, intended_actor, intended_action, actual_actor, actual_action)."""
    if world_name == "TideSim":
        i = variant % 12
        if i == 0:
            return {"app": "browser", "page": "home"}, [], "browser", {"op": "click", "element_id": "browser.nav.docs"}, "browser", {"op": "click", "element_id": "browser.nav.pricing"}
        if i == 1:
            return {"app": "browser", "page": "home"}, [], "browser", {"op": "click", "element_id": "browser.nav.pricing"}, "browser", {"op": "click", "element_id": "browser.nav.docs"}
        if i == 2:
            return {"app": "browser", "page": "docs", "scroll": 300}, [], "browser", {"op": "scroll", "direction": "down", "amount": 2}, "browser", {"op": "scroll", "direction": "up", "amount": 2}
        if i == 3:
            return {"app": "browser", "page": "docs", "scroll": 100}, [], "browser", {"op": "scroll", "direction": "up", "amount": 2}, "browser", {"op": "scroll", "direction": "down", "amount": 2}
        if i == 4:
            return {"app": "notes", "note": ""}, [], "notes", {"op": "type", "element_id": "notes.body", "text": payload}, "notes", {"op": "type", "element_id": "notes.body", "text": "wrong-" + payload[::-1]}
        if i == 5:
            return {"app": "browser", "page": "home", "placement": {"notes": "center", "browser": "center"}}, [], "browser", {"op": "set_window", "where": "left"}, "browser", {"op": "set_window", "where": "right"}
        if i == 6:
            return {"app": "notes"}, [], "notes", {"op": "open_app", "app": "notes"}, "browser", {"op": "open_app", "app": "browser"}
        if i == 7:
            return {"app": "notes"}, [], "notes", {"op": "focus_window", "app": "notes"}, "browser", {"op": "focus_window", "app": "browser"}
        if i == 8:
            return {"app": "browser", "page": "home", "query": "seed", "focused_id": "browser.search"}, [], "browser", {"op": "press", "key": "Enter"}, "browser", {"op": "click", "element_id": "browser.nav.docs"}
        if i == 9:
            return {"app": "browser", "page": "home", "query": "seed", "focused_id": "browser.search"}, [], "browser", {"op": "press", "key": "Escape"}, "browser", {"op": "click", "element_id": "browser.nav.docs"}
        if i == 10:
            setup = [({"op": "type", "element_id": "notes.body", "text": "seed draft"}, "notes"), ({"op": "click", "element_id": "notes.new"}, "notes")]
            return {"app": "notes", "note": ""}, setup, "notes", {"op": "undo"}, "browser", {"op": "open_app", "app": "browser"}
        if i == 11:
            return {"app": "browser", "page": "home"}, [], "browser", {"op": "click", "element_id": "browser.search"}, "browser", {"op": "click", "element_id": "browser.nav.pricing"}
    elif world_name == "MultiAppWorld":
        base = _world_start("MultiAppWorld")
        i = variant % 11
        if i == 0:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"].update({"page": "home"}); return s, [], "chrome", {"op": "click", "element_id": "chrome.nav.docs"}, "chrome", {"op": "click", "element_id": "chrome.nav.pricing"}
        if i == 1:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"].update({"page": "docs", "scroll": 300}); return s, [], "chrome", {"op": "scroll", "direction": "down", "amount": 2}, "chrome", {"op": "scroll", "direction": "up", "amount": 2}
        if i == 2:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"].update({"page": "home", "query": ""}); return s, [], "chrome", {"op": "type", "element_id": "chrome.search", "text": payload}, "chrome", {"op": "type", "element_id": "chrome.search", "text": "wrong-" + payload[::-1]}
        if i == 3:
            s = copy.deepcopy(base); s["active_app"] = "notes"; s["notes"]["note"] = ""; s["calendar"]["event_title"] = ""
            return s, [], "notes", {"op": "type", "element_id": "notes.body", "text": payload}, "calendar", {"op": "type", "element_id": "calendar.title", "text": "wrong-" + payload[::-1]}
        if i == 4:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"]["placement"] = "center"; return s, [], "chrome", {"op": "set_window", "where": "left"}, "chrome", {"op": "set_window", "where": "right"}
        if i == 5:
            s = copy.deepcopy(base); s["active_app"] = "notes"; return s, [], "notes", {"op": "open_app", "app": "calendar"}, "chrome", {"op": "open_app", "app": "chrome"}
        if i == 6:
            s = copy.deepcopy(base); s["active_app"] = "notes"; return s, [], "safari", {"op": "focus_window", "app": "safari"}, "chrome", {"op": "focus_window", "app": "chrome"}
        if i == 7:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"].update({"page": "home", "query": "seed", "focused_id": "chrome.search"})
            return s, [], "chrome", {"op": "press", "key": "Enter"}, "chrome", {"op": "click", "element_id": "chrome.nav.pricing"}
        if i == 8:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"].update({"page": "home", "query": "seed", "focused_id": "chrome.search"})
            return s, [], "chrome", {"op": "press", "key": "Escape"}, "chrome", {"op": "type", "element_id": "chrome.search", "text": payload}
        if i == 9:
            s = copy.deepcopy(base); s["active_app"] = "notes"; s["notes"]["note"] = ""; s["calendar"]["event_title"] = ""
            setup = [({"op": "type", "element_id": "notes.body", "text": "seed draft"}, "notes"), ({"op": "click", "element_id": "notes.new"}, "notes")]
            return s, setup, "notes", {"op": "undo"}, "calendar", {"op": "type", "element_id": "calendar.title", "text": payload}
        if i == 10:
            s = copy.deepcopy(base); s["active_app"] = "chrome"; s["chrome"].update({"page": "docs", "scroll": 200}); return s, [], "chrome", {"op": "scroll", "direction": "up", "amount": 2}, "chrome", {"op": "click", "element_id": "chrome.nav.pricing"}
    else:
        d = {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}}
        i = variant % 10
        if i == 0:
            return d, [], "tab_a", {"op": "click", "element_id": "tab_a.nav-docs"}, "tab_a", {"op": "click", "element_id": "tab_a.nav-pricing"}
        if i == 1:
            return d, [], "tab_a", {"op": "click", "element_id": "tab_a.nav-docs"}, "tab_a", {"op": "click", "element_id": "tab_a.home-video-a"}
        if i == 2:
            return {"tab_a": {"start": "docs"}, "tab_b": {"start": "home"}}, [], "tab_a", {"op": "scroll", "direction": "up", "amount": 2}, "tab_a", {"op": "scroll", "direction": "down", "amount": 2}
        if i == 3:
            return d, [], "tab_a", {"op": "type", "element_id": "tab_a.search-q", "text": payload}, "tab_a", {"op": "type", "element_id": "tab_a.search-q", "text": "wrong-" + payload[::-1]}
        if i == 4:
            return {"tab_a": {"start": "notes"}, "tab_b": {"start": "docs"}}, [], "tab_a", {"op": "type", "element_id": "tab_a.note-body", "text": payload}, "tab_a", {"op": "type", "element_id": "tab_a.search-q", "text": "wrong-" + payload[::-1]}
        if i == 5:
            return d, [], "tab_a", {"op": "set_window", "where": "left"}, "tab_a", {"op": "set_window", "where": "right"}
        if i == 6:
            setup = [({"op": "open_app", "app": "tab_b"}, "tab_b")]
            return d, setup, "tab_b", {"op": "open_app", "app": "tab_b"}, "tab_a", {"op": "open_app", "app": "tab_a"}
        if i == 7:
            return d, [], "tab_a", {"op": "open_app", "app": "tab_a"}, "tab_b", {"op": "open_app", "app": "tab_b"}
        if i == 8:
            setup = [({"op": "type", "element_id": "tab_a.search-q", "text": payload}, "tab_a")]
            return d, setup, "tab_a", {"op": "press", "key": "Enter"}, "tab_a", {"op": "click", "element_id": "tab_a.nav-docs"}
        if i == 9:
            return d, [], "tab_a", {"op": "click", "element_id": "tab_a.search-q"}, "tab_a", {"op": "click", "element_id": "tab_a.nav-docs"}
    raise AssertionError("unreachable wrong_case")


def _build_wrong_target(world_name: str, split: str, family: str, variant: int, payload: str, scenario_id: str) -> dict:
    start, setup, actor, intended, actual_actor, actual = _wrong_case(world_name, variant, payload)
    world, ledger = _new_ledger(world_name, start)
    _apply_setup(ledger, setup, scenario_id)
    before_rev = ledger.rev
    before_state = ledger.snapshot()
    key_rev_before = ledger.key_rev(actor) if actor is not None else None
    errs = validate_action(intended)
    if errs:
        raise AssertionError(f"{scenario_id}: invalid intended action {intended!r}: {errs}")
    errs = validate_action(actual)
    if errs:
        raise AssertionError(f"{scenario_id}: invalid actual action {actual!r}: {errs}")
    out = ledger.apply(actual, actor_key=actual_actor, cause=f"action:{scenario_id}")
    # Verify the replay really changed state and trapped digest-only verification.
    delta = ledger.delta(before_rev)
    if not out.ok or not delta.get("changed"):
        raise AssertionError(f"{scenario_id}: wrong-target replay did not change state: {actual!r} {out}")
    used = [payload] if intended.get("op") == "type" else []
    if actual.get("op") == "type" and actual.get("text"):
        used.append(str(actual["text"]))
    return _finish_row(
        ledger, world_name=world_name, family=family, split=split,
        scenario_id=scenario_id, variant=variant, payload=payload, payloads=used,
        before_rev=before_rev, before_state_full=before_state, action=intended,
        actor_key=actor, outcome=_outcome_dict(out), expect=None, label=0,
        key_rev_before=key_rev_before,
    )


def _build_expect_mismatch(world_name: str, split: str, family: str, variant: int, payload: str, scenario_id: str) -> dict:
    start, setup, actor, action, used = _pick_clean(world_name, variant, payload, changed_only=True)
    world, ledger = _new_ledger(world_name, start)
    _apply_setup(ledger, setup, scenario_id)
    before_rev = ledger.rev
    before_state = ledger.snapshot()
    key_rev_before = ledger.key_rev(actor) if actor is not None else None
    out = ledger.apply(action, actor_key=actor, cause=f"action:{scenario_id}")
    delta = ledger.delta(before_rev)
    if not out.ok or not delta.get("changed"):
        # advance to a changing clean case if the chosen variant was a noop action
        for off in range(1, 20):
            candidate = _pick_clean(world_name, variant + off, payload, changed_only=True)
            action = candidate[3]
            start, setup, actor, action, used = candidate
            world, ledger = _new_ledger(world_name, start)
            _apply_setup(ledger, setup, scenario_id)
            before_rev = ledger.rev
            before_state = ledger.snapshot()
            key_rev_before = ledger.key_rev(actor) if actor is not None else None
            out = ledger.apply(action, actor_key=actor, cause=f"action:{scenario_id}")
            delta = ledger.delta(before_rev)
            if out.ok and delta.get("changed"):
                break
    after_compact = _compact_state(ledger.snapshot())
    expect = _make_expect(world_name, action, actor, world.goal_view(), after_compact, payload, variant, False)
    return _finish_row(
        ledger, world_name=world_name, family=family, split=split,
        scenario_id=scenario_id, variant=variant, payload=payload, payloads=used,
        before_rev=before_rev, before_state_full=before_state, action=action,
        actor_key=actor, outcome=_outcome_dict(out), expect=expect, label=0,
        key_rev_before=key_rev_before,
    )


def _reg_action_for(world_name: str, variant: int, payload: str):
    n = 17 if world_name == "BrowserWorld" else (20 if world_name == "MultiAppWorld" else 16)
    allowed = {"type", "scroll", "set_window", "click", "undo"}
    for off in range(n):
        case = _pick_clean(world_name, variant + off, payload, changed_only=True)
        start, setup, actor, action, used = case
        if action.get("op") not in allowed:
            continue
        # Prefer clobberable actions.
        if action.get("op") == "click" and not any(
            k in str(action.get("element_id") or "") for k in ("nav.", "notes.new", "search", ".search")
        ):
            continue
        if action.get("op") == "scroll":
            pass
        return case
    return _pick_clean(world_name, variant, payload, changed_only=True)


def _browser_compaction_modify(
    snap: dict, surface: str, op: str, action: dict, ed, before_full: dict,
    after_full: dict, revert: bool, payload: str,
) -> None:
    kind = op
    # helper to locate window
    w = None
    for cand in snap.get("windows", []) or []:
        if isinstance(cand, dict) and (cand.get("app") == surface or cand.get("id") == "w-" + surface):
            w = cand
            break
    is_active = bool(w and w.get("focused"))
    if kind == "type":
        eid = ed.expected_element_id
        before_el = next((e for e in before_full.get("elements", []) if e.get("id") == eid), {})
        after_el = next((e for e in snap.get("elements", []) if e.get("id") == eid), None)
        if after_el is None or after_el.get("secure") is True:
            return
        old = before_el.get("value") if isinstance(before_el, dict) else ""
        old_s = "" if old is None else str(old)
        new_after = after_el.get("value") or ""
        new_val = old_s if revert else f"{old_s}clobbered-{payload}"
        after_el["value"] = new_val
        surf = surface
        raw_id = eid.split(".", 1)[-1] if eid and "." in eid else eid
        field = "input_value" if raw_id == "search-q" else "note" if raw_id == "note-body" else "message" if raw_id == "message-input" else None
        if isinstance(w, dict) and isinstance(w.get("goal"), dict) and field:
            w["goal"][field] = new_val
    elif kind == "scroll":
        b = _path_get(before_full, "scroll")
        try:
            b = int(b) if b is not None else 0
        except Exception:
            b = 0
        amount = int(action.get("amount") or 1) * 100
        cur = int(w.get("scroll", snap.get("scroll", 0)) or 0) if isinstance(w, dict) else int(snap.get("scroll", 0) or 0)
        new_scroll = b if revert else max(0, cur - amount if action.get("direction") == "down" else cur + amount)
        if is_active:
            snap["scroll"] = new_scroll
        if isinstance(w, dict):
            w["scroll"] = new_scroll
            if isinstance(w.get("goal"), dict):
                w["goal"]["scroll"] = new_scroll
    elif kind == "set_window":
        where = str(ed.expected_placement or "")
        before_bounds = None
        if isinstance(w, dict):
            for bw in before_full.get("windows", []) or []:
                if isinstance(bw, dict) and bw.get("app") == surface:
                    before_bounds = list(bw.get("bounds") or [])
                    break
        if revert and before_bounds:
            new_bounds = before_bounds
        else:
            other = "right" if where == "left" else "left"
            g = GEOMETRY.get(other, GEOMETRY["center"])
            new_bounds = [0, 0, int(g[2]), int(g[3])]
        if isinstance(w, dict):
            w["bounds"] = list(new_bounds)
            if isinstance(w.get("goal"), dict):
                w["goal"]["placement"] = _placement_from_bounds(new_bounds)
        if is_active and isinstance(snap.get("window"), dict):
            snap["window"]["bounds"] = list(new_bounds)
    elif kind == "click":
        eid = str(action.get("element_id") or "")
        surf = surface
        page_before = None
        best_before = None
        for bw in before_full.get("windows", []) or []:
            if isinstance(bw, dict) and bw.get("app") == surface:
                bg = bw.get("goal") if isinstance(bw.get("goal"), dict) else {}
                page_before = bg.get("page")
                best_before = bg.get("focused_id")
                if page_before is None:
                    page_before = _page_from_url(bw.get("url"), bw.get("title"))
                if best_before is None:
                    best_before = bw.get("focused_id")
                break
        if "nav-" in eid or "home-video" in eid or "docs-install" in eid:
            new_page = page_before or "home"
            if not revert:
                new_page = "home" if new_page != "home" else "pricing"
            if isinstance(w, dict):
                if isinstance(w.get("goal"), dict):
                    w["goal"]["page"] = new_page
                w["url"] = "about:blank#" + new_page
                w["title"] = (new_page.title() + " — Tide")
                w["focused_id"] = None
                if isinstance(w.get("goal"), dict):
                    w["goal"]["focused_id"] = None
            if is_active:
                snap["title"] = new_page.title() + " — Tide"
                snap["url"] = "about:blank#" + new_page
                snap["focused_id"] = None
                if isinstance(snap.get("window"), dict):
                    snap["window"]["title"] = snap["title"]
        else:
            new_focus = best_before if revert else None
            if isinstance(w, dict):
                w["focused_id"] = new_focus
                if isinstance(w.get("goal"), dict):
                    w["goal"]["focused_id"] = new_focus
            if is_active:
                snap["focused_id"] = (surface + "." + new_focus) if new_focus else None
        for el in snap.get("elements", []) or []:
            if isinstance(el, dict) and el.get("id") == eid:
                el["focused"] = False
    elif kind == "undo":
        return


def _page_from_url(url: Any, title: Any) -> str:
    if isinstance(url, str) and "#" in url:
        p = url.split("#", 1)[1].split("?", 1)[0]
        if p:
            return p
    if isinstance(title, str) and " — " in title:
        return title.split(" — ", 1)[0].strip().lower()
    return "home"


def _build_regression(world_name: str, split: str, family: str, variant: int, payload: str, scenario_id: str) -> dict:
    start, setup, actor, action, used = _reg_action_for(world_name, variant, payload)
    world, ledger = _new_ledger(world_name, start)
    _apply_setup(ledger, setup, scenario_id)
    before_rev = ledger.rev
    before_full = ledger.snapshot()
    key_rev_before = ledger.key_rev(actor) if actor is not None else None
    out = ledger.apply(action, actor_key=actor, cause=f"action:{scenario_id}")
    if not out.ok:
        raise AssertionError(f"{scenario_id}: regression base action failed {action!r}: {out.error}")
    after_action_full = ledger.snapshot()
    after_action_compact = _compact_state(after_action_full)
    ed = derive_expected_diff(_compact_state(before_full), action, actor_key=actor)
    revert = (variant % 2 == 0)
    surface = actor or str(before_full.get("app") or "")
    op = str(action.get("op") or "")
    eid = str(ed.expected_element_id or action.get("element_id") or "")
    state_dummy = before_full
    if world_name in ("TideSim", "MultiAppWorld"):
        # Derive a clobbered value from the before/after full state.
        b_el = next((e for e in before_full.get("elements", []) if e.get("id") == eid), {})
        a_el = next((e for e in after_action_full.get("elements", []) if e.get("id") == eid), {})
        old_val = b_el.get("value") if isinstance(b_el, dict) and b_el.get("secure") is not True else ""
        old_s = "" if old_val is None else str(old_val)

        def mut(w):
            if world_name == "TideSim":
                if op == "type":
                    newv = old_s if revert else f"{old_s}clobbered-{payload}"
                    if eid.endswith("notes.body"):
                        w.note = newv
                    elif eid.endswith("browser.search"):
                        w.query = newv
                elif op == "scroll":
                    b = int(before_full.get("scroll", 0) or 0)
                    cur = int(getattr(w, "scroll", 0) or 0)
                    amt = int(action.get("amount") or 1) * 100
                    w.scroll = b if revert else max(0, cur - amt if action.get("direction") == "down" else cur + amt)
                elif op == "set_window":
                    app = actor or getattr(w, "app", "notes")
                    before_place = None
                    for bw in before_full.get("windows", []) or []:
                        if isinstance(bw, dict):
                            before_place = _placement_from_bounds(bw.get("bounds"))
                            break
                    if revert and before_place:
                        newp = before_place
                    else:
                        curp = w.placement.get(app, "center")
                        newp = "right" if curp != "right" else "left"
                    w.placement[app] = newp
                elif op == "click":
                    if "nav." in eid or "open-docs" in eid:
                        # before page from compact/full via expected baseline: revert to initial state page
                        w.page = str(start.get("page") or "home") if revert else "pricing"
                    else:
                        w.focused_id = before_full.get("focused_id") if revert else "notes.trash"
                elif op == "undo":
                    w.note = "" if revert else "clobbered"
            else:
                app = actor or before_full.get("app") or "notes"
                st = w._apps[app]  # noqa: SLF001
                if op == "type":
                    newv = old_s if revert else f"{old_s}clobbered-{payload}"
                    if eid.endswith("notes.body"):
                        st["note"] = newv
                    elif eid.endswith(".search") or eid.endswith("browser.search"):
                        st["query"] = newv
                    elif eid.endswith("calendar.title"):
                        st["event_title"] = newv
                    elif eid.endswith("mail.body"):
                        st["draft"] = newv
                elif op == "scroll":
                    b = None
                    for bw in before_full.get("windows", []) or []:
                        if isinstance(bw, dict) and bw.get("app") == app:
                            b = None
                    b = int(start.get(app, {}).get("scroll", 0) or 0)
                    cur = int(st.get("scroll", 0) or 0)
                    amt = int(action.get("amount") or 1) * 100
                    st["scroll"] = b if revert else max(0, cur - amt if action.get("direction") == "down" else cur + amt)
                elif op == "set_window":
                    bp = start.get(app, {}).get("placement", "center") if isinstance(start.get(app), dict) else "center"
                    curp = st.get("placement", "center")
                    st["placement"] = bp if revert else ("right" if curp != "right" else "left")
                elif op == "click":
                    if ".nav." in eid:
                        st["page"] = start.get(app, {}).get("page", "home") if isinstance(start.get(app), dict) else "home"
                        st["tab_title"] = ""
                        if not revert:
                            st["page"] = "pricing"
                    elif eid.endswith("notes.new"):
                        st["note"] = old_s if revert else "clobbered"
                    else:
                        st["focused_id"] = None if revert else "notes.trash"
                elif op == "undo":
                    st["note"] = old_s if revert else "clobbered"

        ledger.ingest_event("os", surface, "external same-surface clobber", cause="external", key=surface, mutator=mut)
    else:
        snap = copy.deepcopy(ledger.snapshot())
        _browser_compaction_modify(
            snap, surface, op, action, ed, before_full, after_action_full, revert, payload)
        ev = ledger.ingest_snapshot(snap, source="os", what="external same-surface clobber",
                                    cause="external", key=surface)
        if ev is None:
            # force a distinct clobber if revert happened to equal the action snapshot
            snap = copy.deepcopy(ledger.snapshot())
            _browser_compaction_modify(
                snap, surface, op, action, ed, before_full, after_action_full, False, payload)
            ledger.ingest_snapshot(snap, source="os", what="external same-surface clobber",
                                   cause="external", key=surface)
    return _finish_row(
        ledger, world_name=world_name, family=family, split=split,
        scenario_id=scenario_id, variant=variant, payload=payload, payloads=used,
        before_rev=before_rev, before_state_full=before_full, action=action,
        actor_key=actor, outcome=_outcome_dict(out), expect=None, label=0,
        key_rev_before=key_rev_before,
    )


def _build_stale_external(world_name: str, split: str, family: str, variant: int, payload: str, scenario_id: str) -> dict:
    if world_name == "TideSim":
        start = {"app": "notes", "note": "steady note", "focused_id": None}
        actor, action = "notes", {"op": "open_app", "app": "notes"}
        world, ledger = _new_ledger(world_name, start)
        before_rev = ledger.rev
        before_full = ledger.snapshot()
        key_rev_before = ledger.key_rev(actor)
        out = ledger.apply(action, actor_key=actor, cause=f"action:{scenario_id}")
        def mut(w):
            w.app = "browser"
            w.page = "pricing"
        ledger.ingest_event("os", "notes", "external stale change", cause="external", key="notes", mutator=mut)
    elif world_name == "MultiAppWorld":
        start = _world_start("MultiAppWorld")
        start["active_app"] = "chrome"
        start["chrome"].update({"opened": True, "focused_id": None, "page": "home"})
        start["notes"]["opened"] = True
        actor, action = "chrome", {"op": "open_app", "app": "chrome"}
        world, ledger = _new_ledger(world_name, start)
        before_rev = ledger.rev
        before_full = ledger.snapshot()
        key_rev_before = ledger.key_rev(actor)
        out = ledger.apply(action, actor_key=actor, cause=f"action:{scenario_id}")
        def mut(w):
            w.active_app = "notes"
        ledger.ingest_event("os", "chrome", "external stale change", cause="external", key="chrome", mutator=mut)
    else:
        start = {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}}
        actor, action = "tab_a", {"op": "open_app", "app": "tab_a"}
        world, ledger = _new_ledger(world_name, start)
        before_rev = ledger.rev
        before_full = ledger.snapshot()
        key_rev_before = ledger.key_rev(actor)
        out = ledger.apply(action, actor_key=actor, cause=f"action:{scenario_id}")
        snap = copy.deepcopy(ledger.snapshot())
        wb = None
        for w in snap.get("windows", []) or []:
            if isinstance(w, dict) and (w.get("app") == "tab_b" or w.get("id") == "w-tab_b"):
                wb = w
            if isinstance(w, dict) and (w.get("app") == "tab_a" or w.get("id") == "w-tab_a"):
                w["focused"] = False
        if wb is not None:
            wb["focused"] = True
            snap["title"] = wb.get("title", "Docs — Tide")
            snap["url"] = wb.get("url", "about:blank#docs")
            if isinstance(wb.get("goal"), dict):
                snap["scroll"] = int(wb["goal"].get("scroll", 0) or 0)
        snap["focused_id"] = None
        ledger.ingest_snapshot(snap, source="os", what="external stale surface switch",
                               cause="external", key="tab_a")
    delta = ledger.delta(before_rev)
    evs = ledger.events(before_rev)
    if not out.ok or not delta.get("changed") or any(str(e.get("cause", "")).startswith("action:") for e in evs):
        raise AssertionError(f"{scenario_id}: stale replay malformed out={out} delta={delta} events={evs}")
    return _finish_row(
        ledger, world_name=world_name, family=family, split=split,
        scenario_id=scenario_id, variant=variant, payload=payload, payloads=[],
        before_rev=before_rev, before_state_full=before_full, action=action,
        actor_key=actor, outcome=_outcome_dict(out), expect=None, label=0,
        key_rev_before=key_rev_before,
    )


def build_scenario(
    family: str,
    world_name: str,
    split: str,
    variant: int,
    payload: str,
    scenario_id: str,
) -> dict:
    if family == "clean_verified":
        return _build_clean(world_name, split, family, variant, payload, scenario_id)
    if family == "verified_with_benign_external":
        return _build_benign_external(world_name, split, family, variant, payload, scenario_id)
    if family == "noop_silent_failure":
        return _build_noop(world_name, split, family, variant, payload, scenario_id)
    if family == "wrong_target_or_effect":
        return _build_wrong_target(world_name, split, family, variant, payload, scenario_id)
    if family == "expect_mismatch":
        return _build_expect_mismatch(world_name, split, family, variant, payload, scenario_id)
    if family == "regression_or_clobber":
        return _build_regression(world_name, split, family, variant, payload, scenario_id)
    if family == "stale_external_only":
        return _build_stale_external(world_name, split, family, variant, payload, scenario_id)
    raise ValueError(f"unknown family {family!r}")


def replay_bench_task(task: dict) -> dict:
    """Replay one locked benchmark task on a fresh Ledger; return its row."""
    category = str(task.get("category") or "")
    world_name = str(task.get("world") or "")
    variant = int(task.get("variant", 0))
    payload = str(task.get("payload") or "")
    scenario_id = str(task.get("id") or task.get("scenario_id") or "")
    if category == "benign_external_concurrent":
        family = "verified_with_benign_external"
    elif category == "stale_regression_external":
        family = "stale_external_only" if variant % 2 == 0 else "regression_or_clobber"
    else:
        family = category
    row = build_scenario(family, world_name, "bench", variant, payload, scenario_id)
    row["category"] = category
    return row


def bench_task_specs() -> list[dict]:
    """Author the 72 locked held-out scenario specs (12 per category)."""
    specs: list[dict] = []
    for ci, category in enumerate(BENCH_CATEGORIES):
        for i in range(12):
            world = WORLDS[i % 3]
            payload = _payload("bench", i)
            # keep payloads distinct across categories by appending category tag
            # while retaining a bench-only token bank.
            payload = f"{payload}-{category[:3]}-{i:02d}"
            sid = f"tbv01:{category}:{world}:{ci:02d}:{i:02d}"
            specs.append({
                "id": sid,
                "category": category,
                "world": world,
                "label": 1 if category in ("clean_verified", "benign_external_concurrent") else 0,
                "variant": i + ci * 3,
                "payload": payload,
            })
    return specs


def _validate_rows(rows: list[dict]) -> None:
    for row in rows:
        errs = validate_action(row.get("action"))
        if errs:
            raise AssertionError(f"{row.get('scenario_id')}: invalid action: {errs}")
        for key in ("before_state", "after_state"):
            st = row.get(key)
            if not isinstance(st, dict) or st.get("schema") != "tide.state.v0":
                raise AssertionError(f"{row.get('scenario_id')}: {key} is not tide.state.v0")
            State.from_dict(st)
            for el in st.get("elements", []) or []:
                if el.get("secure") is True and el.get("value") is not None:
                    raise AssertionError(f"{row.get('scenario_id')}: secure value leaked")


def write_dataset(out_dir: str | Path, seed: int = 0) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for split in ("train", "val", "test_heldout"):
        split_prefix = {"train": "tr", "val": "va", "test_heldout": "te"}[split]
        for family in FAMILIES:
            count = SPLIT_COUNTS[split][family]
            for i in range(count):
                world = WORLDS[i % len(WORLDS)]
                payload = _payload(split, i)
                sid = f"d3v:{split_prefix}:{family}:{world}:{i:03d}"
                row = build_scenario(family, world, split, i, payload, sid)
                if int(row["label"]) != (1 if family in ("clean_verified", "verified_with_benign_external") else 0):
                    raise AssertionError(f"{sid}: unexpected label")
                rows.append(row)
    _validate_rows(rows)
    # strict overlapping-set proof
    split_ids = {s: {r["scenario_id"] for r in rows if r["split"] == s} for s in ("train", "val", "test_heldout")}
    split_payloads = {s: {p for r in rows if r["split"] == s for p in r.get("payloads", [])} for s in ("train", "val", "test_heldout")}
    def overlap(sets: dict[str, set]) -> int:
        keys = list(sets)
        total = 0
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                total += len(sets[keys[i]] & sets[keys[j]])
        return total
    id_overlap = overlap(split_ids)
    payload_overlap = overlap(split_payloads)
    if id_overlap or payload_overlap:
        raise AssertionError(f"split overlap: ids={id_overlap} payloads={payload_overlap}")
    examples_text = "".join(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n" for r in rows)
    (out / "examples.jsonl").write_text(examples_text, encoding="utf-8")
    # meta summaries
    splits: dict[str, Any] = {}
    families: dict[str, int] = {}
    worlds: dict[str, int] = {}
    labels: dict[str, int] = {"0": 0, "1": 0}
    for r in rows:
        families[r["family"]] = families.get(r["family"], 0) + 1
        worlds[r["world"]] = worlds.get(r["world"], 0) + 1
        labels[str(r["label"])] = labels.get(str(r["label"]), 0) + 1
    for s in ("train", "val", "test_heldout"):
        sub = [r for r in rows if r["split"] == s]
        splits[s] = {
            "n": len(sub),
            "by_world": {w: sum(1 for r in sub if r["world"] == w) for w in WORLDS},
            "by_family": {f: sum(1 for r in sub if r["family"] == f) for f in FAMILIES},
            "by_label": {str(l): sum(1 for r in sub if int(r["label"]) == l) for l in (0, 1)},
            "payload_count": len(split_payloads[s]),
        }
    meta = {
        "schema": DATASET_SCHEMA,
        "name": "TideVerifier-D3",
        "generator": GEN_VERSION,
        "seed": int(seed),
        "worlds": list(WORLDS),
        "families": list(FAMILIES),
        "totals": {"examples": len(rows), "positives": labels["1"], "negatives": labels["0"]},
        "by_world": worlds,
        "by_family": families,
        "by_label": labels,
        "splits": splits,
        "leakage_check": {
            "scenario_id_overlap": id_overlap,
            "payload_overlap": payload_overlap,
            "split_scenario_ids": {s: len(split_ids[s]) for s in split_ids},
            "split_payloads": {s: len(split_payloads[s]) for s in split_payloads},
        },
        "examples_sha256": hashlib.sha256(examples_text.encode("utf-8")).hexdigest(),
        "examples_bytes": len(examples_text.encode("utf-8")),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    card = f"""# TideVerifier-D3 — `data/d3_verifier`

**Schema:** `{DATASET_SCHEMA}` · **Generator:** `{GEN_VERSION}` · **Seed:** {seed}

{len(rows)} deterministic transition examples for the stdlib expected-diff
verifier `tide-verifier-v0`: {labels['1']} positive (verified) and {labels['0']}
negative (failed/unsafe) examples. Every example was replayed through a real
`Ledger` over one of the three deterministic worlds:
`TideSim`, `MultiAppWorld(latency_scale=0.0)`, or
`BrowserWorld(FakeBrowserTransport(op_delay_ms=0.0))`.

| Split | N | positives | negatives |
| --- | ---: | ---: | ---: |
{''.join(f"| `{s}` | {splits[s]['n']} | {splits[s]['by_label']['1']} | {splits[s]['by_label']['0']} |" + chr(10) for s in ('train','val','test_heldout'))}
Families: `{', '.join(FAMILIES)}`.  Split scenario-id overlap:
**{id_overlap}**; payload overlap: **{payload_overlap}** (strictly disjoint).
Payloads use split-specific token banks (`tr#####-acorn`, `va#####-birch`,
`te#####-cedar`), and the held-out benchmark uses a separate `tb#####-quasar`
bank plus `tbv01:` scenario ids.

## Families

- **clean_verified** — valid real actions across all ops/all three worlds,
  half with a satisfied declarative `expect` and half with `expect=None`.
- **verified_with_benign_external** — action succeeds on surface A while a
  `cause="external"` event changes an unrelated surface B (all worlds).
- **noop_silent_failure** — real failed no-ops (edge scroll, disabled/missing
  control, unsupported key, empty undo) and silent false-ok transitions where
  `ok=True`/`verified=True` but the snapshot did not change.
- **wrong_target_or_effect** — a real changed transition (wrong page/app/
  placement/direction/text) paired with the intended action; `changed=True`
  traps digest-only verification.
- **expect_mismatch** — real `ok=True`, `changed=True` action whose
  declarative `expect` predicate is false.
- **regression_or_clobber** — action committed, then a same-surface external
  event reverted/clobbered text/placement/focus/scroll.
- **stale_external_only** — zero `action:*` events for our (no-op) action,
  while a same-surface external event moved the revision/state.

Stored snapshots are compact protocol-valid `tide.state.v0` snapshots (volatile
`ts`/`history` and redundant DOM goal copies omitted); secure element values
are never copied. `actual_delta` and `events` are the real `tide.delta.v0` /
`tide.event.v0` records from the ledger.

## Honest scope and limits

These are synthetic deterministic worlds, template/structured payloads and
authored scenario families, not live macOS AX trees, real Chromium pages or
human traces. The learned model trained on this data is a tiny linear model;
high locked-benchmark accuracy is in-distribution synthetic validation, not
evidence of real-desktop reliability.

Reproduce: `PYTHONPATH=src python3 -m tide.generate_verifier data/d3_verifier 0`
"""
    (out / "CARD.md").write_text(card, encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tide.generate_verifier")
    ap.add_argument("out_dir", nargs="?", default="data/d3_verifier")
    ap.add_argument("seed", nargs="?", type=int, default=0)
    args = ap.parse_args(argv)
    meta = write_dataset(args.out_dir, args.seed)
    print(json.dumps({
        "schema": meta["schema"], "generator": meta["generator"],
        "seed": meta["seed"], "totals": meta["totals"],
        "worlds": meta["worlds"], "families": meta["families"],
        "by_world": meta["by_world"], "by_label": meta["by_label"],
        "splits": {s: {"n": v["n"], "by_label": v["by_label"]} for s, v in meta["splits"].items()},
        "leakage_check": meta["leakage_check"],
        "examples_bytes": meta["examples_bytes"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
