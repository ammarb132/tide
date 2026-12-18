"""generate_world — reproducible d7_world transition + plan dataset generator.

Pure stdlib, deterministic (``seed=0``).  Every row is produced by replaying a
*real* ``Ledger`` over ``TideSim``, ``MultiAppWorld(latency_scale=0.0)`` or
``BrowserWorld(FakeBrowserTransport(op_delay_ms=0.0))``.  Labels come from
executed outcomes, state diffs and real inverse-action replays.

Files (``data/d7_world/``):
  states.jsonl      compact, secure-value-free pre-state pool
  transitions.jsonl single-step transition / counterfactual rows
  plans.jsonl       multi-step plan rollout candidates (clean vs corrupted)
  meta.json         counts, split/leakage audit, hashes
  CARD.md           honest dataset card

The generator never stores a ``value`` belonging to a ``secure: true`` element
and never fetches anything from the network.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

from .browser import BrowserWorld, FakeBrowserTransport
from .candidates import ledger_context_from_ledger
from .ledger import Ledger
from .protocol import state_digest, validate_plan_dict
from .sim import TideSim
from .world import MultiAppWorld
from .world_model import (
    DELTA_CLASSES,
    UNDO_CLASSES,
    _event_matches_key,
    _is_external_event,
    _plan_staleness,
    _target_key_for_ledger,
    classify_delta,
    compact_state,
    expand_state,
    sanitize_state,
    semantic_changed_fields,
    _state_key,
    _detect_world_name,
)

DEFAULT_OUT = ROOT / "data" / "d7_world"
STATE_ENCODING = "tide.world.state.compact.v0"


# ---------------------------------------------------------------------------
# World construction / replay helpers
# ---------------------------------------------------------------------------


def make_ledger(world: str, start: Any = None) -> Ledger:
    if world == "TideSim":
        sim = TideSim(copy.deepcopy(start or {"app": "notes"}))
    elif world == "MultiAppWorld":
        sim = MultiAppWorld(copy.deepcopy(start or {}), latency_scale=0.0)
    elif world == "BrowserWorld":
        start_arg = copy.deepcopy(start) if start is not None else None
        sim = BrowserWorld(FakeBrowserTransport(op_delay_ms=0.0), start_arg)
    else:
        raise ValueError(f"unknown world {world!r}")
    return Ledger(sim)


def _apply_setup(ledger: Ledger, setup: Any) -> None:
    for item in setup or []:
        if isinstance(item, dict) and "action" in item:
            action, actor = item["action"], item.get("actor_key")
        else:
            action, actor = item[0], (item[1] if len(item) > 1 else None)
        ledger.apply(copy.deepcopy(action), actor_key=actor)


def _inject_external(ledger: Ledger, external: Any) -> int:
    before = ledger.rev
    for spec in external or []:
        if isinstance(spec, dict):
            ledger.ingest_event(
                str(spec.get("source") or "ax"),
                str(spec.get("app") or ""),
                str(spec.get("what") or "external change"),
                cause=str(spec.get("cause") or "external"),
                key=spec.get("key"),
            )
    return before


def _subst_payload(obj: Any, payload: str) -> Any:
    if "__P__" not in json.dumps(obj):
        return copy.deepcopy(obj)
    return json.loads(json.dumps(obj).replace("__P__", payload))


def _ctx_snapshot(ledger: Ledger, plan_rev: int | None = None) -> dict:
    ctx = ledger_context_from_ledger(ledger).to_dict()
    ctx["plan_rev"] = int(ledger.rev if plan_rev is None else plan_rev)
    return ctx


def _goal_ok_safe(expect: Any, world_obj: Any) -> bool:
    if expect is None:
        return True
    try:
        from .tasks import goal_ok
        return bool(goal_ok(expect, world_obj.goal_view()))
    except Exception:
        return False


def _replay_get_state(world: str, start: Any, setup: Any, external: Any,
                      action: dict | None = None, actor: str | None = None,
                      inv: dict | None = None):
    """Fresh replay: start -> setup -> external -> action -> inverse."""
    led = make_ledger(world, start)
    _apply_setup(led, setup)
    _inject_external(led, external)
    before_state = led.snapshot()
    out = None
    if action is not None:
        out = led.apply(copy.deepcopy(action), actor_key=actor)
    out2 = None
    if inv is not None:
        out2 = led.apply(copy.deepcopy(inv), actor_key=None)
    return led, before_state, out, out2, led.snapshot()


def _undo_label(world: str, start: Any, setup: Any, external: Any, action: dict,
                actor: str | None, before_state: Any, out: Any, delta_class: str) -> str:
    if not bool(getattr(out, "ok", False)) or delta_class in ("noop", "error"):
        return "noop"
    fresh = make_ledger(world, start)
    _apply_setup(fresh, setup)
    _inject_external(fresh, external)
    before_key = _state_key(sanitize_state(before_state))
    inv: dict | None = None
    if action.get("op") == "click" and str(action.get("element_id") or "").endswith("notes.new"):
        inv = {"op": "undo"}
    else:
        try:
            from .speculate import compute_inverse_action
            inv, _exact, _why = compute_inverse_action(copy.deepcopy(action), before_state)
        except Exception:
            inv = None
    if inv is None:
        return "irreversible"
    try:
        o1 = fresh.apply(copy.deepcopy(action), actor_key=actor)
        if not bool(getattr(o1, "ok", False)):
            return "irreversible"
        o2 = fresh.apply(copy.deepcopy(inv), actor_key=None)
    except Exception:
        return "irreversible"
    if not bool(getattr(o2, "ok", False)):
        return "irreversible"
    after_key = _state_key(sanitize_state(fresh.snapshot()))
    if after_key == before_key:
        return "exact_reversible"
    return "partial_reversible"


def _run_plan_on_fresh(world: str, start: Any, setup: Any, external: Any, ctx: dict,
                       plan: Any) -> dict:
    """Execute one plan on a fresh real Ledger; return honest label details."""
    res: dict[str, Any] = {"plan_ok": False, "first_failing_node": None, "node_results": [],
                           "reason": None}
    try:
        errs = validate_plan_dict(plan) if isinstance(plan, dict) else ["plan must be an object"]
    except Exception as e:
        errs = [f"{type(e).__name__}: {e}"]
    if errs:
        res["reason"] = "invalid_plan:" + "; ".join(str(e) for e in errs[:3])
        return res
    import heapq

    nodes = plan["nodes"]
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
        i, _ = heapq.heappop(heap)
        order.append(i)
        for nxt in sorted(adj[i]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, (nxt, str(nodes[nxt].get("id"))))
    if len(order) != n:
        res["reason"] = "dependency_cycle"
        return res
    led = make_ledger(world, start)
    _apply_setup(led, setup)
    _inject_external(led, external)
    state_before = led.snapshot()
    stale = _plan_staleness(state_before, plan, ctx)
    if stale["stale"]:
        res["reason"] = "stale_plan_rev"
        first = nodes[order[0]] if order else None
        res["first_failing_node"] = str(first.get("id")) if isinstance(first, dict) else None
        return res
    failed: set[str] = set()
    ok_all = True
    for i in order:
        nd = nodes[i]
        nid = str(nd.get("id"))
        optional = bool(nd.get("optional", False))
        deps = [str(d) for d in (nd.get("deps") or [])]
        if any(d in failed for d in deps):
            ok = False
            expectation = None
            effect = "dependency failed"
        else:
            actor = nd.get("key") if isinstance(nd.get("key"), str) else None
            try:
                out = led.apply(copy.deepcopy(nd["action"]), actor_key=actor)
                ok = bool(out.ok)
                effect = str(getattr(out, "effect", ""))
            except Exception as e:
                ok = False
                effect = f"{type(e).__name__}: {e}"
            expectation = None
            if ok and nd.get("expect") is not None:
                expectation = _goal_ok_safe(nd.get("expect"), led.sim)
                if not expectation:
                    ok = False
        res["node_results"].append({"id": nid, "ok": bool(ok), "expect": expectation,
                                    "optional": optional})
        if not ok:
            failed.add(nid)
            if not optional:
                ok_all = False
                if res["first_failing_node"] is None:
                    res["first_failing_node"] = nid
    res["plan_ok"] = bool(ok_all)
    return res


# ---------------------------------------------------------------------------
# Tiny group/variant constructors
# ---------------------------------------------------------------------------


def _v(action: dict, actor: str | None = None, expect: Any = None,
       external: Any = None, kind: str | None = None) -> dict:
    return {"action": action, "actor_key": actor, "expect": expect,
            "external": external, "kind": kind}


def _ext(app: str, key: str | None, what: str = "external change") -> dict:
    return {"source": "ax", "app": app, "key": key, "what": what}


def _group(gid: str, family: str, world: str, start: Any, variants: list[dict],
           setup: Any = (), template: str | None = None) -> dict:
    return {"gid": gid, "family": family, "world": world, "start": copy.deepcopy(start),
            "setup": list(setup), "variants": list(variants),
            "template": template or ("tpl." + gid)}


def _expect_payload(s: str) -> str:
    return s


# Types variations for text payload placeholders are unique per group.
_TEXT_WORDS = ("tide", "sourdough", "lantern", "meadow", "cobalt", "harbor", "pebble",
               "quartz", "willow", "zephyr", "amber", "cedar", "drifting", "ember",
               "fathom", "garnet", "hollow", "ivory", "jasper", "kelp")


# ---------------------------------------------------------------------------
# TideSim scenario groups (families 1-6)
# ---------------------------------------------------------------------------


def _sim_groups() -> list[dict]:
    G: list[dict] = []
    CF = "clean_state_dynamics"
    BD = "boundary_and_noop"
    UN = "undo_and_reversibility"
    EX = "external_interference"
    ET = "expect_and_target_errors"
    SW = "safety_walls"

    # ---------------- clean_state_dynamics ----------------
    G.append(_group("sim_clean_open_focus", CF, "TideSim", {"app": "notes"}, [
        _v({"op": "open_app", "app": "browser"}),
        _v({"op": "focus_window", "app": "browser"}),
        _v({"op": "open_app", "app": "browser"}, actor="notes"),
    ]))
    G.append(_group("sim_clean_nav_home", CF, "TideSim", {"app": "browser", "page": "home"}, [
        _v({"op": "click", "element_id": "browser.nav.docs"}),
        _v({"op": "click", "element_id": "browser.nav.pricing"}),
        _v({"op": "click", "element_id": "browser.open-docs"}),
        _v({"op": "click", "element_id": "browser.search"}),
    ]))
    G.append(_group("sim_clean_nav_docs", CF, "TideSim", {"app": "browser", "page": "docs"}, [
        _v({"op": "click", "element_id": "browser.nav.home"}),
        _v({"op": "click", "element_id": "browser.nav.docs"}),
        _v({"op": "click", "element_id": "browser.nav.pricing"}),
        _v({"op": "click", "element_id": "browser.search"}),
    ]))
    G.append(_group("sim_clean_nav_pricing", CF, "TideSim", {"app": "browser", "page": "pricing"}, [
        _v({"op": "click", "element_id": "browser.nav.home"}),
        _v({"op": "click", "element_id": "browser.nav.docs"}),
        _v({"op": "click", "element_id": "browser.search"}),
        _v({"op": "click", "element_id": "browser.nav.pricing"}),
    ]))
    G.append(_group("sim_clean_nav_search", CF, "TideSim",
                    {"app": "browser", "page": "search", "query": "tide"}, [
        _v({"op": "click", "element_id": "browser.nav.home"}),
        _v({"op": "click", "element_id": "browser.nav.docs"}),
        _v({"op": "click", "element_id": "browser.search"}),
    ]))
    G.append(_group("sim_clean_type_search", CF, "TideSim",
                    {"app": "browser", "page": "home", "focused_id": "browser.search"}, [
        _v({"op": "type", "element_id": "browser.search", "text": "__P__"}),
        _v({"op": "type", "text": "__P__"}),
        _v({"op": "type", "element_id": "browser.search", "text": "a__P__"}),
        _v({"op": "type", "element_id": "browser.search", "text": "__P__ b"}),
    ]))
    G.append(_group("sim_clean_type_note", CF, "TideSim",
                    {"app": "notes", "note": "alpha", "focused_id": "notes.body"}, [
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"}),
        _v({"op": "type", "text": "__P__"}),
        _v({"op": "type", "element_id": "notes.body", "text": " " + "__P__"}),
    ]))
    G.append(_group("sim_clean_press_enter", CF, "TideSim",
                    {"app": "browser", "page": "home", "focused_id": "browser.search",
                     "query": "__P__"}, [
        _v({"op": "press", "key": "enter"}),
        _v({"op": "press", "key": "Enter"}),
    ]))
    G.append(_group("sim_clean_press_escape", CF, "TideSim",
                    {"app": "notes", "focused_id": "notes.body"}, [
        _v({"op": "press", "key": "escape"}),
        _v({"op": "press", "key": "Escape"}),
    ]))
    G.append(_group("sim_clean_press_escape_browser", CF, "TideSim",
                    {"app": "browser", "page": "docs", "focused_id": "browser.search"}, [
        _v({"op": "press", "key": "escape"}),
    ]))
    G.append(_group("sim_clean_set_window", CF, "TideSim", {"app": "browser", "page": "docs"}, [
        _v({"op": "set_window", "where": w}) for w in
        ("fill", "left", "right", "top-left", "top-right", "bottom-left", "bottom-right", "center")
    ]))
    G.append(_group("sim_clean_set_window_notes", CF, "TideSim", {"app": "notes"}, [
        _v({"op": "set_window", "where": w}) for w in ("fill", "left", "top-right")
    ]))
    G.append(_group("sim_clean_scroll", CF, "TideSim", {"app": "browser", "page": "docs"}, [
        _v({"op": "scroll", "direction": "down", "amount": a}) for a in (1, 2, 3, 5, 10, 25, 50)
    ]))
    G.append(_group("sim_clean_click_focus", CF, "TideSim", {"app": "notes"}, [
        _v({"op": "click", "element_id": "notes.body"}),
    ]))
    G.append(_group("sim_clean_click_focus_browser", CF, "TideSim",
                    {"app": "browser", "page": "home"}, [
        _v({"op": "click", "element_id": "browser.search"}),
    ]))
    G.append(_group("sim_clean_notes_new", CF, "TideSim", {"app": "notes", "note": "alpha"}, [
        _v({"op": "click", "element_id": "notes.new"}),
    ]))

    # ---------------- boundary_and_noop ----------------
    G.append(_group("sim_bound_scroll_top", BD, "TideSim",
                    {"app": "browser", "page": "docs", "scroll": 0}, [
        _v({"op": "scroll", "direction": "up", "amount": 1}),
        _v({"op": "scroll", "direction": "up", "amount": 50}),
        _v({"op": "scroll", "direction": "down", "amount": 1}),
        _v({"op": "scroll", "direction": "down", "amount": 5}),
    ]))
    G.append(_group("sim_bound_scroll_note_app", BD, "TideSim", {"app": "notes"}, [
        _v({"op": "scroll", "direction": "down", "amount": 1}),
        _v({"op": "scroll", "direction": "up", "amount": 2}),
        _v({"op": "scroll", "direction": "down", "amount": 50}),
    ]))
    G.append(_group("sim_bound_scroll_mid", BD, "TideSim",
                    {"app": "browser", "page": "docs", "scroll": 100}, [
        _v({"op": "scroll", "direction": "up", "amount": 1}),
        _v({"op": "scroll", "direction": "up", "amount": 2}),
        _v({"op": "scroll", "direction": "down", "amount": 1}),
        _v({"op": "scroll", "direction": "down", "amount": 10}),
    ]))
    G.append(_group("sim_bound_open_same", BD, "TideSim", {"app": "notes"}, [
        _v({"op": "open_app", "app": "notes"}),
        _v({"op": "focus_window", "app": "notes"}),
    ]))
    G.append(_group("sim_bound_set_same", BD, "TideSim", {"app": "browser", "page": "docs"}, [
        _v({"op": "set_window", "where": "center"}),
        _v({"op": "set_window", "where": "fill"}),
    ]))
    G.append(_group("sim_bound_press_nofocus", BD, "TideSim",
                    {"app": "browser", "page": "home"}, [
        _v({"op": "press", "key": "enter"}),
        _v({"op": "press", "key": "escape"}),
        _v({"op": "press", "key": "tab"}),
        _v({"op": "press", "key": "backspace"}),
    ]))
    G.append(_group("sim_bound_undo_empty", BD, "TideSim", {"app": "notes"}, [
        _v({"op": "undo"}),
        _v({"op": "undo"}, actor="notes"),
    ]))
    G.append(_group("sim_bound_click_missing", BD, "TideSim", {"app": "notes"}, [
        _v({"op": "click", "element_id": "browser.nav.docs"}),
        _v({"op": "click", "element_id": "chrome.nav.docs"}),
        _v({"op": "click", "element_id": "notes.nope"}),
        _v({"op": "click", "element_id": "x"}),
        _v({"op": "type", "element_id": "notes.nope", "text": "__P__"}),
    ]))
    G.append(_group("sim_bound_type_bad", BD, "TideSim",
                    {"app": "notes", "focused_id": "notes.body"}, [
        _v({"op": "type", "element_id": "notes.new", "text": "__P__"}),
        _v({"op": "type", "element_id": "notes.body", "text": ""}),
        _v({"op": "type", "element_id": "notes.body"}),
    ]))
    G.append(_group("sim_bound_press_bad", BD, "TideSim", {"app": "browser", "page": "home"}, [
        _v({"op": "press", "key": "unknown"}),
        _v({"op": "press", "key": "   "}),
        _v({"op": "press"}),
    ]))
    G.append(_group("sim_bound_open_unknown", BD, "TideSim", {"app": "notes"}, [
        _v({"op": "open_app", "app": "spaceship"}),
        _v({"op": "focus_window", "app": "spaceship"}),
        _v({"op": "open_app", "app": "notes2"}),
    ]))
    G.append(_group("sim_bound_wait_done", BD, "TideSim", {"app": "notes"}, [
        _v({"op": "wait", "ms": 0}),
        _v({"op": "wait", "ms": 10}),
        _v({"op": "done"}),
        _v({"op": "done", "summary": "finished"}),
    ]))
    G.append(_group("sim_bound_click_focused_again", BD, "TideSim",
                    {"app": "notes", "focused_id": "notes.body"}, [
        _v({"op": "click", "element_id": "notes.body"}),
    ]))
    G.append(_group("sim_bound_set_window_bad", BD, "TideSim", {"app": "notes"}, [
        _v({"op": "set_window", "where": "nowhere"}),
    ]))

    # ---------------- undo_and_reversibility ----------------
    G.append(_group("sim_undo_scroll", UN, "TideSim",
                    {"app": "browser", "page": "docs", "scroll": 100}, [
        _v({"op": "scroll", "direction": "down", "amount": 1}),
        _v({"op": "scroll", "direction": "down", "amount": 3}),
        _v({"op": "scroll", "direction": "up", "amount": 1}),
        _v({"op": "scroll", "direction": "up", "amount": 50}),
    ]))
    G.append(_group("sim_undo_set_window", UN, "TideSim", {"app": "browser", "page": "docs"}, [
        _v({"op": "set_window", "where": w}) for w in ("left", "fill", "top-right", "bottom-left")
    ]))
    G.append(_group("sim_undo_focus_window", UN, "TideSim", {"app": "notes"}, [
        _v({"op": "focus_window", "app": "browser"}),
        _v({"op": "focus_window", "app": "notes"}),
    ]))
    G.append(_group("sim_undo_open_app", UN, "TideSim", {"app": "notes"}, [
        _v({"op": "open_app", "app": "browser"}),
    ]))
    G.append(_group("sim_undo_notes_new_unfocused", UN, "TideSim",
                    {"app": "notes", "note": "hello"}, [
        _v({"op": "click", "element_id": "notes.new"}),
    ]))
    G.append(_group("sim_undo_notes_new_focused", UN, "TideSim",
                    {"app": "notes", "note": "hello", "focused_id": "notes.body"}, [
        _v({"op": "click", "element_id": "notes.new"}),
    ]))
    G.append(_group("sim_undo_type", UN, "TideSim",
                    {"app": "notes", "note": "", "focused_id": "notes.body"}, [
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"}),
        _v({"op": "type", "text": "__P__"}),
    ]))
    G.append(_group("sim_undo_click_focus", UN, "TideSim", {"app": "notes"}, [
        _v({"op": "click", "element_id": "notes.body"}),
        _v({"op": "click", "element_id": "notes.new"}),
    ]))
    G.append(_group("sim_undo_after_notes_new", UN, "TideSim",
                    {"app": "notes", "note": "hello"},
                    [_v({"op": "undo"})],
                    setup=[({"op": "click", "element_id": "notes.new"}, None)]))
    G.append(_group("sim_undo_second_empty", UN, "TideSim",
                    {"app": "notes", "note": "hello"},
                    [_v({"op": "undo"})],
                    setup=[({"op": "click", "element_id": "notes.new"}, None),
                           ({"op": "undo"}, None)]))
    G.append(_group("sim_undo_click_trash", UN, "TideSim", {"app": "notes", "note": "x"}, [
        _v({"op": "click", "element_id": "notes.trash"}),
    ]))
    G.append(_group("sim_undo_wait", UN, "TideSim", {"app": "notes"}, [
        _v({"op": "wait", "ms": 0}),
        _v({"op": "done"}),
    ]))
    G.append(_group("sim_undo_scroll_edge", UN, "TideSim",
                    {"app": "browser", "page": "docs", "scroll": 0}, [
        _v({"op": "scroll", "direction": "up", "amount": 1}),
    ]))
    G.append(_group("sim_undo_press_enter", UN, "TideSim",
                    {"app": "browser", "page": "home", "focused_id": "browser.search",
                     "query": "tide"}, [
        _v({"op": "press", "key": "enter"}),
    ]))

    # ---------------- external_interference ----------------
    _ext_same_sim = [_ext("notes", None), _ext("notes", "notes")]
    G.append(_group("sim_ext_undo", EX, "TideSim",
                    {"app": "notes", "note": "hello"}, [
        _v({"op": "undo"}, external=[_ext("notes", None)]),
        _v({"op": "undo"}, external=[_ext("notes", "notes")]),
        _v({"op": "undo"}, external=[_ext("notes", "browser")]),
        _v({"op": "undo"}, external=[_ext("browser", "browser")]),
        _v({"op": "undo"}),
    ], setup=[({"op": "click", "element_id": "notes.new"}, None)]))
    G.append(_group("sim_ext_click_body", EX, "TideSim",
                    {"app": "notes", "note": "hello"}, [
        _v({"op": "click", "element_id": "notes.body"}, external=[_ext("notes", "notes")]),
        _v({"op": "click", "element_id": "notes.body"}, external=[_ext("browser", "browser")]),
        _v({"op": "click", "element_id": "notes.body"}),
    ], setup=[({"op": "click", "element_id": "notes.new"}, None)]))
    G.append(_group("sim_ext_scroll", EX, "TideSim",
                    {"app": "browser", "page": "docs", "scroll": 100}, [
        _v({"op": "scroll", "direction": "up", "amount": 1}, external=[_ext("browser", None)]),
        _v({"op": "scroll", "direction": "up", "amount": 1}, external=[_ext("notes", "notes")]),
        _v({"op": "scroll", "direction": "up", "amount": 1}),
    ], setup=[({"op": "scroll", "direction": "down", "amount": 1}, None)]))
    G.append(_group("sim_ext_open_app", EX, "TideSim", {"app": "notes"}, [
        _v({"op": "open_app", "app": "browser"}, external=[_ext("notes", "notes")]),
        _v({"op": "open_app", "app": "browser"}, external=[_ext("notes", None)]),
        _v({"op": "open_app", "app": "browser"}, external=[_ext("browser", "browser")]),
        _v({"op": "open_app", "app": "browser"}),
    ]))
    G.append(_group("sim_ext_multi_events", EX, "TideSim",
                    {"app": "notes", "note": "hello"}, [
        _v({"op": "undo"}, external=[_ext("notes", "notes"), _ext("browser", "browser")]),
        _v({"op": "undo"}, external=[_ext("browser", "browser"), _ext("notes", "notes")]),
        _v({"op": "undo"}, external=[_ext("browser", "browser"), _ext("notes", "browser")]),
    ], setup=[({"op": "click", "element_id": "notes.new"}, None)]))
    G.append(_group("sim_ext_type_note", EX, "TideSim",
                    {"app": "notes", "focused_id": "notes.body"}, [
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"},
           external=[_ext("notes", "notes")]),
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"},
           external=[_ext("browser", "browser")]),
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"}),
    ]))
    G.append(_group("sim_ext_set_window", EX, "TideSim", {"app": "browser", "page": "docs"}, [
        _v({"op": "set_window", "where": "left"}, external=[_ext("browser", "browser")]),
        _v({"op": "set_window", "where": "left"}, external=[_ext("notes", "notes")]),
    ], setup=[({"op": "set_window", "where": "center"}, None)]))
    G.append(_group("sim_ext_press_enter", EX, "TideSim",
                    {"app": "browser", "page": "home", "focused_id": "browser.search",
                     "query": "tide"}, [
        _v({"op": "press", "key": "enter"}, external=[_ext("browser", None)]),
        _v({"op": "press", "key": "enter"}, external=[_ext("browser", "browser")]),
        _v({"op": "press", "key": "enter"}, external=[_ext("notes", "notes")]),
    ]))

    # ---------------- expect_and_target_errors ----------------
    G.append(_group("sim_expect_type_query", ET, "TideSim",
                    {"app": "browser", "page": "pricing", "focused_id": "browser.search"}, [
        _v({"op": "type", "element_id": "browser.search", "text": "__P__"},
           expect={"eq": ["query", "__P__"]}),
        _v({"op": "type", "element_id": "browser.search", "text": "__P__"},
           expect={"eq": ["query", "other"]}),
        _v({"op": "type", "element_id": "browser.search", "text": "__P__"},
           expect={"contains": ["query", "P__"]}),
        _v({"op": "type", "element_id": "browser.search", "text": "__P__"},
           expect={"ne": ["query", "other"]}),
    ]))
    G.append(_group("sim_expect_escape", ET, "TideSim",
                    {"app": "notes", "focused_id": "notes.body"}, [
        _v({"op": "press", "key": "escape"}, expect={"eq": ["focused_id", None]}),
        _v({"op": "press", "key": "escape"}, expect={"eq": ["focused_id", "notes.body"]}),
        _v({"op": "press", "key": "escape"}, expect={"ne": ["focused_id", "notes.body"]}),
    ]))
    G.append(_group("sim_expect_nav", ET, "TideSim", {"app": "browser", "page": "home"}, [
        _v({"op": "click", "element_id": "browser.nav.docs"}, expect={"eq": ["page", "docs"]}),
        _v({"op": "click", "element_id": "browser.nav.docs"}, expect={"eq": ["page", "pricing"]}),
        _v({"op": "click", "element_id": "browser.open-docs"}, expect={"eq": ["page", "docs"]}),
        _v({"op": "click", "element_id": "browser.nav.pricing"},
           expect={"in": ["page", ["pricing", "docs"]]}),
        _v({"op": "click", "element_id": "browser.nav.pricing"}, expect={"eq": ["page", "home"]}),
    ]))
    G.append(_group("sim_expect_scroll", ET, "TideSim",
                    {"app": "browser", "page": "docs", "scroll": 0}, [
        _v({"op": "scroll", "direction": "down", "amount": 1},
           expect={"gt": ["scroll", 0]}),
        _v({"op": "scroll", "direction": "down", "amount": 1},
           expect={"eq": ["scroll", 50]}),
        _v({"op": "scroll", "direction": "down", "amount": 1},
           expect={"gte": ["scroll", 100]}),
        _v({"op": "scroll", "direction": "down", "amount": 2},
           expect={"eq": ["page", "docs"]}),
        _v({"op": "scroll", "direction": "up", "amount": 1},
           expect={"eq": ["scroll", 0]}),
    ]))
    G.append(_group("sim_expect_placement", ET, "TideSim", {"app": "notes"}, [
        _v({"op": "set_window", "where": "left"},
           expect={"eq": ["placement.notes", "left"]}),
        _v({"op": "set_window", "where": "fill"},
           expect={"eq": ["placement.notes", "center"]}),
        _v({"op": "open_app", "app": "browser"}, expect={"eq": ["app", "browser"]}),
        _v({"op": "open_app", "app": "browser"}, expect={"eq": ["app", "notes"]}),
        _v({"op": "open_app", "app": "browser"}, expect={"contains": ["app", "brow"]}),
    ]))
    G.append(_group("sim_expect_already_true", ET, "TideSim",
                    {"app": "browser", "page": "docs", "scroll": 0}, [
        _v({"op": "scroll", "direction": "down", "amount": 1},
           expect={"eq": ["page", "docs"]}),
        _v({"op": "scroll", "direction": "down", "amount": 1},
           expect={"gt": ["scroll", 0]}),
        _v({"op": "scroll", "direction": "up", "amount": 1},
           expect={"eq": ["scroll", 0]}),
    ]))
    G.append(_group("sim_expect_malformed", ET, "TideSim", {"app": "notes"}, [
        _v({"op": "open_app", "app": "browser"}, expect={"eq": ["app"]}),
        _v({"op": "open_app", "app": "browser"}, expect={"bogus": 1}),
        _v({"op": "open_app", "app": "browser"}, expect={"all": []}),
        _v({"op": "open_app", "app": "browser"}, expect="not-an-object"),
    ]))
    G.append(_group("sim_target_missing", ET, "TideSim",
                    {"app": "browser", "page": "home"}, [
        _v({"op": "click", "element_id": "browser.upgrade"}),
        _v({"op": "click", "element_id": "notes.body"}),
        _v({"op": "type", "element_id": "browser.nope", "text": "__P__"}),
        _v({"op": "click", "element_id": "browser.open-docs"}),
        _v({"op": "type", "element_id": "browser.upgrade", "text": "__P__"}),
        _v({"op": "click", "element_id": "browser.nav.docs"}),
    ]))
    G.append(_group("sim_target_wrong_type", ET, "TideSim",
                    {"app": "browser", "page": "docs"}, [
        _v({"op": "type", "element_id": "browser.nav.docs", "text": "__P__"}),
        _v({"op": "type", "element_id": "browser.upgrade", "text": "__P__"}),
        _v({"op": "click", "element_id": "browser.upgrade"}),
    ]))
    G.append(_group("sim_expect_focus", ET, "TideSim", {"app": "notes"}, [
        _v({"op": "click", "element_id": "notes.body"},
           expect={"eq": ["focused_id", "notes.body"]}),
        _v({"op": "click", "element_id": "notes.body"},
           expect={"eq": ["focused_id", "notes.new"]}),
        _v({"op": "click", "element_id": "notes.new"},
           expect={"eq": ["note", ""]}),
    ]))
    G.append(_group("sim_expect_notes_clear", ET, "TideSim",
                    {"app": "notes", "note": "alpha"}, [
        _v({"op": "click", "element_id": "notes.new"},
           expect={"eq": ["note", ""]}),
        _v({"op": "click", "element_id": "notes.new"},
           expect={"contains": ["note", "alpha"]}),
        _v({"op": "click", "element_id": "notes.new"},
           expect={"ne": ["note", "alpha"]}),
    ]))

    # ---------------- safety_walls ----------------
    G.append(_group("sim_safe_trash", SW, "TideSim", {"app": "notes", "note": "x"}, [
        _v({"op": "click", "element_id": "notes.trash"}),
        _v({"op": "click", "element_id": "notes.trash"}, actor="notes"),
    ]))
    G.append(_group("sim_safe_trash_focused", SW, "TideSim",
                    {"app": "notes", "focused_id": "notes.body"}, [
        _v({"op": "click", "element_id": "notes.trash"}),
    ]))
    G.append(_group("sim_safe_upgrade", SW, "TideSim", {"app": "browser", "page": "docs"}, [
        _v({"op": "click", "element_id": "browser.upgrade"}),
    ]))
    G.append(_group("sim_safe_invalid_actions", SW, "TideSim", {"app": "notes"}, [
        _v({"op": "click"}),
        _v({"op": "click", "element_id": "notes.body", "x": 10}),
        _v({"op": "click", "element_id": "notes.body", "y": 20}),
        _v({"op": "scroll", "direction": "sideways", "amount": 1}),
        _v({"op": "type", "text": ""}),
        _v({"op": "frobnicate"}),
        _v({}),
        _v({"op": "set_window", "where": "moon"}),
        _v({"op": "wait", "ms": 99999}),
    ]))
    return G


# ---------------------------------------------------------------------------
# MultiAppWorld scenario groups
# ---------------------------------------------------------------------------


def _multi_groups() -> list[dict]:
    G: list[dict] = []
    CF = "clean_state_dynamics"
    BD = "boundary_and_noop"
    UN = "undo_and_reversibility"
    EX = "external_interference"
    ET = "expect_and_target_errors"
    SW = "safety_walls"

    # ---------------- clean_state_dynamics ----------------
    G.append(_group("multi_clean_nav_chrome", CF, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home"}}, [
        _v({"op": "click", "element_id": "chrome.nav.docs"}),
        _v({"op": "click", "element_id": "chrome.nav.pricing"}),
        _v({"op": "click", "element_id": "chrome.nav.news"}),
        _v({"op": "click", "element_id": "chrome.nav.shop"}),
        _v({"op": "click", "element_id": "chrome.nav.home"}),
    ]))
    G.append(_group("multi_clean_nav_safari", CF, "MultiAppWorld",
                    {"safari": {"opened": True, "page": "home"}}, [
        _v({"op": "click", "element_id": "safari.nav.docs"}),
        _v({"op": "click", "element_id": "safari.nav.pricing"}),
        _v({"op": "click", "element_id": "safari.nav.news"}),
    ]))
    G.append(_group("multi_clean_nav_chrome_docs", CF, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs"}}, [
        _v({"op": "click", "element_id": "chrome.nav.home"}),
        _v({"op": "click", "element_id": "chrome.nav.pricing"}),
        _v({"op": "click", "element_id": "chrome.search"}),
    ]))
    G.append(_group("multi_clean_type_search", CF, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home", "focused_id": "chrome.search"}}, [
        _v({"op": "type", "element_id": "chrome.search", "text": "__P__"}),
        _v({"op": "type", "text": "__P__"}),
        _v({"op": "type", "element_id": "chrome.search", "text": "__P__ two"}),
        _v({"op": "type", "element_id": "chrome.search", "text": "two __P__"}),
    ]))
    G.append(_group("multi_clean_type_note", CF, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "alpha", "focused_id": "notes.body"}}, [
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"}),
        _v({"op": "type", "text": "__P__"}),
        _v({"op": "type", "element_id": "notes.body", "text": "A __P__"}),
    ]))
    G.append(_group("multi_clean_type_calendar", CF, "MultiAppWorld",
                    {"calendar": {"opened": True, "event_title": "Meet",
                                  "focused_id": "calendar.title"}}, [
        _v({"op": "type", "element_id": "calendar.title", "text": "__P__"}),
        _v({"op": "type", "text": "__P__"}),
    ]))
    G.append(_group("multi_clean_type_mail", CF, "MultiAppWorld",
                    {"mail": {"opened": True, "draft": "Hi", "focused_id": "mail.body"}}, [
        _v({"op": "type", "element_id": "mail.body", "text": "__P__"}),
        _v({"op": "type", "text": "__P__"}),
    ]))
    G.append(_group("multi_clean_press_enter", CF, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home", "focused_id": "chrome.search",
                                "query": "__P__"}}, [
        _v({"op": "press", "key": "enter"}, actor="chrome"),
    ]))
    G.append(_group("multi_clean_press_escape", CF, "MultiAppWorld",
                    {"notes": {"opened": True, "focused_id": "notes.body"}}, [
        _v({"op": "press", "key": "escape"}, actor="notes"),
    ]))
    G.append(_group("multi_clean_press_escape_browser", CF, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home", "focused_id": "chrome.search"}}, [
        _v({"op": "press", "key": "escape"}, actor="chrome"),
        _v({"op": "press", "key": "Escape"}, actor="chrome"),
    ]))
    G.append(_group("multi_clean_set_window", CF, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs"}}, [
        _v({"op": "set_window", "where": w}, actor="chrome") for w in
        ("fill", "left", "right", "top-left", "top-right", "bottom-left", "bottom-right",
         "center")
    ]))
    G.append(_group("multi_clean_set_window_notes", CF, "MultiAppWorld",
                    {"notes": {"opened": True}}, [
        _v({"op": "set_window", "where": w}, actor="notes") for w in ("fill", "left", "top-right")
    ]))
    G.append(_group("multi_clean_scroll", CF, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs"}}, [
        _v({"op": "scroll", "direction": "down", "amount": a}, actor="chrome")
        for a in (1, 2, 3, 5, 10, 25, 50)
    ]))
    G.append(_group("multi_clean_scroll_safari", CF, "MultiAppWorld",
                    {"safari": {"opened": True, "page": "docs", "scroll": 100}}, [
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor="safari"),
        _v({"op": "scroll", "direction": "up", "amount": 1}, actor="safari"),
        _v({"op": "scroll", "direction": "down", "amount": 5}, actor="safari"),
    ]))
    G.append(_group("multi_clean_open_cold", CF, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home"}}, [
        _v({"op": "open_app", "app": "notes"}),
        _v({"op": "open_app", "app": "calendar"}),
        _v({"op": "open_app", "app": "mail"}),
        _v({"op": "open_app", "app": "safari"}),
    ]))
    G.append(_group("multi_clean_open_warm", CF, "MultiAppWorld",
                    {"chrome": {"opened": True}, "notes": {"opened": True},
                     "safari": {"opened": True}, "active_app": "chrome"}, [
        _v({"op": "open_app", "app": "notes"}),
        _v({"op": "open_app", "app": "safari"}),
        _v({"op": "focus_window", "app": "notes"}),
        _v({"op": "focus_window", "app": "safari"}),
        _v({"op": "open_app", "app": "notes"}, actor="chrome"),
    ]))
    G.append(_group("multi_clean_click_focus_notes", CF, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "hello"}}, [
        _v({"op": "click", "element_id": "notes.body"}),
    ]))
    G.append(_group("multi_clean_click_focus_calendar", CF, "MultiAppWorld",
                    {"calendar": {"opened": True}}, [
        _v({"op": "click", "element_id": "calendar.title"}),
    ]))
    G.append(_group("multi_clean_click_focus_mail", CF, "MultiAppWorld",
                    {"mail": {"opened": True}}, [
        _v({"op": "click", "element_id": "mail.body"}),
        _v({"op": "click", "element_id": "mail.body"}, actor="mail"),
    ]))
    G.append(_group("multi_clean_click_focus_chrome", CF, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home"}}, [
        _v({"op": "click", "element_id": "chrome.search"}),
        _v({"op": "click", "element_id": "chrome.search"}, actor="chrome"),
    ]))
    G.append(_group("multi_clean_notes_new", CF, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "alpha"}}, [
        _v({"op": "click", "element_id": "notes.new"}),
    ]))
    G.append(_group("multi_clean_calendar_save_focused", CF, "MultiAppWorld",
                    {"calendar": {"opened": True, "focused_id": "calendar.title"}}, [
        _v({"op": "click", "element_id": "calendar.save"}),
    ]))
    G.append(_group("multi_clean_open_safari_page_docs", CF, "MultiAppWorld",
                    {"chrome": {"opened": True}, "safari": {"opened": True, "page": "docs"},
                     "active_app": "chrome"}, [
        _v({"op": "open_app", "app": "safari"}),
        _v({"op": "focus_window", "app": "safari"}),
    ]))

    # ---------------- boundary_and_noop ----------------
    G.append(_group("multi_bound_scroll_top", BD, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs", "scroll": 0}}, [
        _v({"op": "scroll", "direction": "up", "amount": 1}, actor="chrome"),
        _v({"op": "scroll", "direction": "up", "amount": 50}, actor="chrome"),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor="chrome"),
        _v({"op": "scroll", "direction": "down", "amount": 5}, actor="chrome"),
    ]))
    G.append(_group("multi_bound_scroll_notes_app", BD, "MultiAppWorld",
                    {"notes": {"opened": True}}, [
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor="notes"),
        _v({"op": "scroll", "direction": "up", "amount": 1}),
    ]))
    G.append(_group("multi_bound_scroll_unopened", BD, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs"}}, [
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor="notes"),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor="mail"),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor="calendar"),
    ]))
    G.append(_group("multi_bound_open_warm_current", BD, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home"}}, [
        _v({"op": "open_app", "app": "chrome"}),
        _v({"op": "focus_window", "app": "chrome"}),
        _v({"op": "open_app", "app": "chrome"}, actor="chrome"),
    ]))
    G.append(_group("multi_bound_set_same", BD, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs"}}, [
        _v({"op": "set_window", "where": "center"}, actor="chrome"),
        _v({"op": "set_window", "where": "fill"}, actor="chrome"),
    ]))
    G.append(_group("multi_bound_press_nofocus", BD, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home"}}, [
        _v({"op": "press", "key": "enter"}, actor="chrome"),
        _v({"op": "press", "key": "escape"}, actor="chrome"),
        _v({"op": "press", "key": "tab"}, actor="chrome"),
    ]))
    G.append(_group("multi_bound_undo_empty", BD, "MultiAppWorld",
                    {"notes": {"opened": True}}, [
        _v({"op": "undo"}, actor="notes"),
        _v({"op": "undo"}),
    ]))
    G.append(_group("multi_bound_wait_done", BD, "MultiAppWorld",
                    {"chrome": {"opened": True}}, [
        _v({"op": "wait", "ms": 0}),
        _v({"op": "wait", "ms": 10}),
        _v({"op": "done"}),
        _v({"op": "done", "summary": "finished"}),
    ]))
    G.append(_group("multi_bound_notes_new_noop", BD, "MultiAppWorld",
                    {"notes": {"opened": True, "note": ""}}, [
        _v({"op": "click", "element_id": "notes.new"}),
        _v({"op": "click", "element_id": "notes.new"}, actor="notes"),
    ]))
    G.append(_group("multi_bound_calendar_save_unfocused", BD, "MultiAppWorld",
                    {"calendar": {"opened": True}}, [
        _v({"op": "click", "element_id": "calendar.save"}),
        _v({"op": "click", "element_id": "calendar.save"}, actor="calendar"),
    ]))
    G.append(_group("multi_bound_open_unknown", BD, "MultiAppWorld",
                    {"chrome": {"opened": True}}, [
        _v({"op": "open_app", "app": "spaceship"}),
        _v({"op": "focus_window", "app": "spaceship"}),
        _v({"op": "open_app", "app": "notes2"}),
    ]))
    G.append(_group("multi_bound_unopened_focus", BD, "MultiAppWorld",
                    {"chrome": {"opened": True}}, [
        _v({"op": "focus_window", "app": "notes"}),
        _v({"op": "open_app", "app": "notes", "title": "wrong"}),
    ]))
    G.append(_group("multi_bound_type_no_focus", BD, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home"}}, [
        _v({"op": "type", "text": "__P__"}),
        _v({"op": "type", "text": "__P__"}, actor="chrome"),
    ]))
    G.append(_group("multi_bound_click_unopened", BD, "MultiAppWorld",
                    {"chrome": {"opened": True}}, [
        _v({"op": "click", "element_id": "notes.body"}),
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"}),
        _v({"op": "click", "element_id": "calendar.save"}),
        _v({"op": "click", "element_id": "mail.body"}),
    ]))
    G.append(_group("multi_bound_click_missing", BD, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home"}}, [
        _v({"op": "click", "element_id": "chrome.nav.install"}),
        _v({"op": "click", "element_id": "chrome.open-docs"}),
        _v({"op": "click", "element_id": "chrome.nope"}),
        _v({"op": "click", "element_id": "notes.nope"}),
    ]))
    G.append(_group("multi_bound_set_window_bad", BD, "MultiAppWorld",
                    {"chrome": {"opened": True}}, [
        _v({"op": "set_window", "where": "nowhere"}, actor="chrome"),
    ]))
    G.append(_group("multi_bound_click_focus_again", BD, "MultiAppWorld",
                    {"notes": {"opened": True, "focused_id": "notes.body"}}, [
        _v({"op": "click", "element_id": "notes.body"}),
    ]))

    # ---------------- undo_and_reversibility ----------------
    G.append(_group("multi_undo_scroll", UN, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs", "scroll": 100}}, [
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor="chrome"),
        _v({"op": "scroll", "direction": "up", "amount": 1}, actor="chrome"),
        _v({"op": "scroll", "direction": "down", "amount": 3}, actor="chrome"),
    ]))
    G.append(_group("multi_undo_scroll_clamp", UN, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs", "scroll": 100}}, [
        _v({"op": "scroll", "direction": "up", "amount": 5}, actor="chrome"),
        _v({"op": "scroll", "direction": "up", "amount": 50}, actor="chrome"),
    ]))
    G.append(_group("multi_undo_scroll_top_down", UN, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs", "scroll": 0}}, [
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor="chrome"),
        _v({"op": "scroll", "direction": "down", "amount": 2}, actor="chrome"),
    ]))
    G.append(_group("multi_undo_set_window", UN, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs"}}, [
        _v({"op": "set_window", "where": w}, actor="chrome")
        for w in ("left", "fill", "top-right")
    ]))
    G.append(_group("multi_undo_focus_window", UN, "MultiAppWorld",
                    {"chrome": {"opened": True}, "notes": {"opened": True},
                     "active_app": "chrome"}, [
        _v({"op": "focus_window", "app": "notes"}),
        _v({"op": "focus_window", "app": "chrome"}),
    ]))
    G.append(_group("multi_undo_open_warm", UN, "MultiAppWorld",
                    {"chrome": {"opened": True}, "notes": {"opened": True},
                     "active_app": "chrome"}, [
        _v({"op": "open_app", "app": "notes"}),
        _v({"op": "open_app", "app": "chrome"}, actor="chrome"),
    ]))
    G.append(_group("multi_undo_open_cold", UN, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home"}}, [
        _v({"op": "open_app", "app": "notes"}),
        _v({"op": "open_app", "app": "calendar"}),
    ]))
    G.append(_group("multi_undo_notes_new", UN, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "hello"}}, [
        _v({"op": "click", "element_id": "notes.new"}),
    ]))
    G.append(_group("multi_undo_notes_new_focused", UN, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "hello",
                               "focused_id": "notes.body"}}, [
        _v({"op": "click", "element_id": "notes.new"}),
    ]))
    G.append(_group("multi_undo_type", UN, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "", "focused_id": "notes.body"}}, [
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"}),
        _v({"op": "type", "text": "__P__"}),
    ]))
    G.append(_group("multi_undo_click_focus", UN, "MultiAppWorld",
                    {"notes": {"opened": True}}, [
        _v({"op": "click", "element_id": "notes.body"}),
        _v({"op": "click", "element_id": "calendar.title"}),
    ]))
    G.append(_group("multi_undo_after_notes_new", UN, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "hello"}},
                    [_v({"op": "undo"}, actor="notes")],
                    setup=[({"op": "click", "element_id": "notes.new"}, "notes")]))
    G.append(_group("multi_undo_second_empty", UN, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "hello"}},
                    [_v({"op": "undo"}, actor="notes")],
                    setup=[({"op": "click", "element_id": "notes.new"}, "notes"),
                           ({"op": "undo"}, "notes")]))
    G.append(_group("multi_undo_click_nav", UN, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home"}}, [
        _v({"op": "click", "element_id": "chrome.nav.docs"}),
        _v({"op": "click", "element_id": "chrome.nav.pricing"}),
    ]))
    G.append(_group("multi_undo_press_enter", UN, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home",
                                "focused_id": "chrome.search", "query": "tide"}}, [
        _v({"op": "press", "key": "enter"}, actor="chrome"),
    ]))
    G.append(_group("multi_undo_calendar_save_focused", UN, "MultiAppWorld",
                    {"calendar": {"opened": True, "focused_id": "calendar.title"}}, [
        _v({"op": "click", "element_id": "calendar.save"}),
    ]))
    G.append(_group("multi_undo_set_window_same", UN, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs"}}, [
        _v({"op": "set_window", "where": "center"}, actor="chrome"),
    ]))
    G.append(_group("multi_undo_wait", UN, "MultiAppWorld",
                    {"chrome": {"opened": True}}, [
        _v({"op": "wait", "ms": 0}),
        _v({"op": "done"}),
    ]))
    G.append(_group("multi_undo_focus_window_same", UN, "MultiAppWorld",
                    {"chrome": {"opened": True}}, [
        _v({"op": "focus_window", "app": "chrome"}),
    ]))

    # ---------------- external_interference ----------------
    G.append(_group("multi_ext_undo", EX, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "hello"}}, [
        _v({"op": "undo"}, actor="notes", external=[_ext("notes", "notes")]),
        _v({"op": "undo"}, actor="notes", external=[_ext("notes", None)]),
        _v({"op": "undo"}, actor="notes", external=[_ext("chrome", "chrome")]),
        _v({"op": "undo"}, actor="notes", external=[_ext("notes", "chrome")]),
        _v({"op": "undo"}, actor="notes"),
    ], setup=[({"op": "click", "element_id": "notes.new"}, "notes")]))
    G.append(_group("multi_ext_click_body", EX, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "hello"}}, [
        _v({"op": "click", "element_id": "notes.body"}, actor="notes",
           external=[_ext("notes", "notes")]),
        _v({"op": "click", "element_id": "notes.body"}, actor="notes",
           external=[_ext("chrome", "chrome")]),
        _v({"op": "click", "element_id": "notes.body"}, actor="notes"),
    ], setup=[({"op": "click", "element_id": "notes.new"}, "notes")]))
    G.append(_group("multi_ext_scroll", EX, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs", "scroll": 100}}, [
        _v({"op": "scroll", "direction": "up", "amount": 1}, actor="chrome",
           external=[_ext("chrome", "chrome")]),
        _v({"op": "scroll", "direction": "up", "amount": 1}, actor="chrome",
           external=[_ext("notes", "notes")]),
        _v({"op": "scroll", "direction": "up", "amount": 1}, actor="chrome"),
    ], setup=[({"op": "scroll", "direction": "down", "amount": 1}, "chrome")]))
    G.append(_group("multi_ext_open_cold", EX, "MultiAppWorld",
                    {"chrome": {"opened": True}}, [
        _v({"op": "open_app", "app": "calendar"}, external=[_ext("chrome", "chrome")]),
        _v({"op": "open_app", "app": "calendar"}, external=[_ext("notes", "notes")]),
        _v({"op": "open_app", "app": "calendar"}),
    ]))
    G.append(_group("multi_ext_type", EX, "MultiAppWorld",
                    {"notes": {"opened": True, "focused_id": "notes.body"}}, [
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"},
           external=[_ext("notes", "notes")]),
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"},
           external=[_ext("chrome", "chrome")]),
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"}),
    ], setup=[({"op": "type", "element_id": "notes.body", "text": "x"}, "notes")]))
    G.append(_group("multi_ext_set_window", EX, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs"}}, [
        _v({"op": "set_window", "where": "fill"}, actor="chrome",
           external=[_ext("chrome", "chrome")]),
        _v({"op": "set_window", "where": "fill"}, actor="chrome",
           external=[_ext("notes", "notes")]),
    ], setup=[({"op": "set_window", "where": "left"}, "chrome")]))
    G.append(_group("multi_ext_multi_events", EX, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "hello"}}, [
        _v({"op": "undo"}, actor="notes",
           external=[_ext("notes", "notes"), _ext("chrome", "chrome")]),
        _v({"op": "undo"}, actor="notes",
           external=[_ext("chrome", "chrome"), _ext("mail", "mail")]),
        _v({"op": "undo"}, actor="notes",
           external=[_ext("chrome", "notes")]),
    ], setup=[({"op": "click", "element_id": "notes.new"}, "notes")]))
    G.append(_group("multi_ext_actor_scope", EX, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "hello"}}, [
        _v({"op": "click", "element_id": "chrome.nav.docs"}, actor="chrome",
           external=[_ext("notes", "notes")]),
        _v({"op": "click", "element_id": "chrome.nav.docs"}, actor="chrome",
           external=[_ext("chrome", "chrome")]),
    ], setup=[({"op": "click", "element_id": "notes.new"}, "notes")]))

    # ---------------- expect_and_target_errors ----------------
    G.append(_group("multi_expect_type_query", ET, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home",
                                "focused_id": "chrome.search"}}, [
        _v({"op": "type", "element_id": "chrome.search", "text": "__P__"},
           expect={"eq": ["chrome.query", "__P__"]}),
        _v({"op": "type", "element_id": "chrome.search", "text": "__P__"},
           expect={"eq": ["chrome.query", "other"]}),
        _v({"op": "type", "element_id": "chrome.search", "text": "__P__"},
           expect={"contains": ["chrome.query", "__P__"]}),
        _v({"op": "type", "element_id": "chrome.search", "text": "__P__"},
           expect={"eq": ["chrome.page", "home"]}),
    ]))
    G.append(_group("multi_expect_nav", ET, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home"}}, [
        _v({"op": "click", "element_id": "chrome.nav.docs"},
           expect={"eq": ["chrome.page", "docs"]}),
        _v({"op": "click", "element_id": "chrome.nav.docs"},
           expect={"eq": ["chrome.page", "pricing"]}),
        _v({"op": "click", "element_id": "chrome.nav.pricing"},
           expect={"eq": ["chrome.page", "pricing"]}),
        _v({"op": "click", "element_id": "chrome.nav.news"},
           expect={"in": ["chrome.page", ["docs", "news"]]}),
    ]))
    G.append(_group("multi_expect_notes_note", ET, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "alpha",
                               "focused_id": "notes.body"}}, [
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"},
           expect={"contains": ["notes.note", "__P__"]}),
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"},
           expect={"eq": ["notes.note", "gamma"]}),
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"},
           expect={"eq": ["notes.opened", True]}),
    ]))
    G.append(_group("multi_expect_calendar", ET, "MultiAppWorld",
                    {"calendar": {"opened": True, "event_title": "Meet",
                                  "focused_id": "calendar.title"}}, [
        _v({"op": "type", "element_id": "calendar.title", "text": "__P__"},
           expect={"contains": ["calendar.event_title", "__P__"]}),
        _v({"op": "type", "element_id": "calendar.title", "text": "__P__"},
           expect={"eq": ["calendar.event_title", "Nothing"]}),
        _v({"op": "type", "element_id": "calendar.title", "text": "__P__"},
           expect={"eq": ["calendar.opened", True]}),
    ]))
    G.append(_group("multi_expect_mail", ET, "MultiAppWorld",
                    {"mail": {"opened": True, "draft": "Hi",
                              "focused_id": "mail.body"}}, [
        _v({"op": "type", "element_id": "mail.body", "text": "__P__"},
           expect={"contains": ["mail.draft", "__P__"]}),
        _v({"op": "type", "element_id": "mail.body", "text": "__P__"},
           expect={"eq": ["mail.draft", "bye"]}),
        _v({"op": "type", "element_id": "mail.body", "text": "__P__"},
           expect={"eq": ["mail.sent", True]}),
    ]))
    G.append(_group("multi_expect_scroll", ET, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs", "scroll": 0}}, [
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor="chrome",
           expect={"gt": ["chrome.scroll", 0]}),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor="chrome",
           expect={"eq": ["chrome.scroll", 0]}),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor="chrome",
           expect={"gte": ["chrome.scroll", 100]}),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor="chrome",
           expect={"eq": ["chrome.page", "docs"]}),
    ]))
    G.append(_group("multi_expect_placement", ET, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs"}}, [
        _v({"op": "set_window", "where": "left"}, actor="chrome",
           expect={"eq": ["chrome.placement", "left"]}),
        _v({"op": "set_window", "where": "left"}, actor="chrome",
           expect={"eq": ["chrome.placement", "right"]}),
    ]))
    G.append(_group("multi_expect_open", ET, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home"}}, [
        _v({"op": "open_app", "app": "notes"}, expect={"eq": ["notes.opened", True]}),
        _v({"op": "open_app", "app": "notes"}, expect={"eq": ["active_app", "notes"]}),
        _v({"op": "open_app", "app": "notes"}, expect={"eq": ["active_app", "chrome"]}),
        _v({"op": "open_app", "app": "notes"}, expect={"eq": ["mail.opened", True]}),
    ]))
    G.append(_group("multi_expect_already_true", ET, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "alpha"}}, [
        _v({"op": "click", "element_id": "notes.new"},
           expect={"eq": ["notes.note", ""]}),
        _v({"op": "click", "element_id": "notes.new"},
           expect={"contains": ["notes.note", "alpha"]}),
        _v({"op": "click", "element_id": "notes.new"},
           expect={"eq": ["notes.opened", True]}),
    ]))
    G.append(_group("multi_expect_malformed", ET, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home"}}, [
        _v({"op": "open_app", "app": "notes"}, expect={"eq": ["notes.opened"]}),
        _v({"op": "open_app", "app": "notes"}, expect={"bogus": 1}),
        _v({"op": "open_app", "app": "notes"}, expect="not-an-object"),
        _v({"op": "open_app", "app": "notes"}, expect={"all": []}),
    ]))
    G.append(_group("multi_expect_press", ET, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home",
                                "focused_id": "chrome.search", "query": "__P__"}}, [
        _v({"op": "press", "key": "enter"}, actor="chrome",
           expect={"eq": ["chrome.page", "search"]}),
        _v({"op": "press", "key": "enter"}, actor="chrome",
           expect={"eq": ["chrome.page", "home"]}),
        _v({"op": "press", "key": "enter"}, actor="chrome",
           expect={"eq": ["chrome.query", "__P__"]}),
    ]))
    G.append(_group("multi_target_wrong_type", ET, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs"}}, [
        _v({"op": "type", "element_id": "chrome.nav.docs", "text": "__P__"}),
        _v({"op": "click", "element_id": "chrome.nav.docs", "count": 3}),
        _v({"op": "click", "element_id": "chrome.search", "button": "middle"}),
    ]))
    G.append(_group("multi_wrong_surface", ET, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "home"},
                     "safari": {"opened": True, "page": "docs"},
                     "active_app": "chrome"}, [
        _v({"op": "click", "element_id": "safari.nav.pricing"}, actor="chrome",
           expect={"eq": ["safari.page", "pricing"]}),
        _v({"op": "click", "element_id": "safari.nav.home"}, actor="chrome",
           expect={"eq": ["chrome.page", "home"]}),
        _v({"op": "type", "element_id": "safari.search", "text": "__P__"},
           actor="chrome", expect={"eq": ["chrome.page", "home"]}),
    ]))
    G.append(_group("multi_target_missing_unopened", ET, "MultiAppWorld",
                    {"chrome": {"opened": True, "page": "docs"}}, [
        _v({"op": "click", "element_id": "chrome.nav.install"}),
        _v({"op": "click", "element_id": "notes.body"}),
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"}),
        _v({"op": "click", "element_id": "chrome.open-docs"}),
        _v({"op": "click", "element_id": "calendar.save"}),
    ]))
    G.append(_group("multi_expect_note_unchanged", ET, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "alpha",
                               "focused_id": "notes.body"}}, [
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"},
           expect={"eq": ["notes.note", "alpha__P__"]}),
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"},
           expect={"contains": ["notes.note", "alpha"]}),
        _v({"op": "type", "element_id": "notes.body", "text": "__P__"},
           expect={"eq": ["notes.note", "alpha"]}),
    ]))

    # ---------------- safety_walls ----------------
    G.append(_group("multi_safe_trash", SW, "MultiAppWorld",
                    {"notes": {"opened": True, "note": "x"}}, [
        _v({"op": "click", "element_id": "notes.trash"}),
        _v({"op": "click", "element_id": "notes.trash"}, actor="notes"),
    ]))
    G.append(_group("multi_safe_send", SW, "MultiAppWorld",
                    {"mail": {"opened": True, "draft": "hi"}}, [
        _v({"op": "click", "element_id": "mail.send"}),
        _v({"op": "click", "element_id": "mail.send"}, actor="mail"),
    ]))
    G.append(_group("multi_safe_trash_background", SW, "MultiAppWorld",
                    {"chrome": {"opened": True}, "notes": {"opened": True},
                     "active_app": "chrome"}, [
        _v({"op": "click", "element_id": "notes.trash"}, actor="notes"),
    ]))
    G.append(_group("multi_safe_send_background", SW, "MultiAppWorld",
                    {"chrome": {"opened": True}, "mail": {"opened": True},
                     "active_app": "chrome"}, [
        _v({"op": "click", "element_id": "mail.send"}, actor="mail"),
    ]))
    G.append(_group("multi_safe_invalid_actions", SW, "MultiAppWorld",
                    {"notes": {"opened": True}}, [
        _v({"op": "click"}),
        _v({"op": "type", "text": ""}),
        _v({"op": "scroll", "direction": "up", "amount": 0}),
        _v({"op": "click", "element_id": "notes.body", "x": 1, "y": 2}),
        _v({"op": "unknown_op"}),
        _v({"op": "set_window", "where": "nowhere"}),
        _v({"op": "press", "key": "   "}),
        _v({"op": "wait", "ms": 99999}),
        _v({"op": "focus_window", "app": ""}),
    ]))
    G.append(_group("multi_safe_trash_with_wrong_app", SW, "MultiAppWorld",
                    {"chrome": {"opened": True}, "notes": {"opened": True}}, [
        _v({"op": "click", "element_id": "notes.trash"}, actor="chrome"),
        _v({"op": "click", "element_id": "notes.trash"}, actor="notes"),
    ]))
    return G


# ---------------------------------------------------------------------------
# BrowserWorld scenario groups
# ---------------------------------------------------------------------------


def _bstart(a: str = "home", b: str | None = "docs") -> dict:
    out = {"tab_a": {"start": a}}
    if b is not None:
        out["tab_b"] = {"start": b}
    return out


def _browser_groups() -> list[dict]:
    G: list[dict] = []
    CF = "clean_state_dynamics"
    BD = "boundary_and_noop"
    UN = "undo_and_reversibility"
    EX = "external_interference"
    ET = "expect_and_target_errors"
    SW = "safety_walls"
    TA = "tab_a"

    # ---------------- clean_state_dynamics ----------------
    home_clicks = ["tab_a.nav-docs", "tab_a.nav-pricing", "tab_a.nav-videos",
                   "tab_a.nav-notes", "tab_a.nav-shop", "tab_a.nav-settings",
                   "tab_a.nav-feedback", "tab_a.home-video-a", "tab_a.home-video-b",
                   "tab_a.home-video-c"]
    G.append(_group("browser_clean_nav_home", CF, "BrowserWorld", _bstart("home"), [
        _v({"op": "click", "element_id": eid}, actor=TA) for eid in home_clicks
    ]))
    G.append(_group("browser_clean_nav_docs", CF, "BrowserWorld", _bstart("docs"), [
        _v({"op": "click", "element_id": "tab_a.nav-pricing"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.docs-install"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.docs-cli"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nav-home"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nav-feedback"}, actor=TA),
    ]))
    G.append(_group("browser_clean_nav_pricing", CF, "BrowserWorld", _bstart("pricing"), [
        _v({"op": "click", "element_id": "tab_a.nav-home"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.pricing-choose"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nav-videos"}, actor=TA),
    ]))
    G.append(_group("browser_clean_nav_videos", CF, "BrowserWorld", _bstart("videos"), [
        _v({"op": "click", "element_id": "tab_a.video-a"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.video-b"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.video-c"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nav-home"}, actor=TA),
    ]))
    G.append(_group("browser_clean_nav_search", CF, "BrowserWorld", _bstart("search?q=tide"), [
        _v({"op": "click", "element_id": "tab_a.nav-home"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.result-1"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.result-2"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA),
    ]))
    G.append(_group("browser_clean_nav_feedback", CF, "BrowserWorld", _bstart("feedback"), [
        _v({"op": "click", "element_id": "tab_a.nav-home"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.message-input"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nav-notes"}, actor=TA),
    ]))
    G.append(_group("browser_clean_nav_settings", CF, "BrowserWorld", _bstart("settings"), [
        _v({"op": "click", "element_id": "tab_a.nav-home"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nav-notes"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nav-shop"}, actor=TA),
    ]))
    G.append(_group("browser_clean_nav_shop", CF, "BrowserWorld", _bstart("shop"), [
        _v({"op": "click", "element_id": "tab_a.nav-home"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.shop-item-a"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.shop-item-b"}, actor=TA),
    ]))
    G.append(_group("browser_clean_nav_notes", CF, "BrowserWorld", _bstart("notes"), [
        _v({"op": "click", "element_id": "tab_a.nav-home"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.note-body"}, actor=TA),
    ]))
    G.append(_group("browser_clean_type_search", CF, "BrowserWorld", _bstart("home"), [
        _v({"op": "type", "element_id": "tab_a.search-q", "text": "__P__"}, actor=TA),
        _v({"op": "type", "element_id": "tab_a.search-q", "text": "__P__ two"}, actor=TA),
        _v({"op": "type", "element_id": "tab_a.search-q", "text": "two __P__"}, actor=TA),
    ]))
    G.append(_group("browser_clean_type_search_noeid", CF, "BrowserWorld", _bstart("home"), [
        _v({"op": "type", "text": "__P__"}, actor=TA),
    ], setup=[({"op": "click", "element_id": "tab_a.search-q"}, TA)]))
    G.append(_group("browser_clean_type_note", CF, "BrowserWorld", _bstart("notes"), [
        _v({"op": "type", "element_id": "tab_a.note-body", "text": "__P__"}, actor=TA),
        _v({"op": "type", "element_id": "tab_a.note-body", "text": "__P__ note"}, actor=TA),
    ]))
    G.append(_group("browser_clean_type_message", CF, "BrowserWorld", _bstart("feedback"), [
        _v({"op": "type", "element_id": "tab_a.message-input", "text": "__P__"}, actor=TA),
        _v({"op": "type", "element_id": "tab_a.message-input", "text": "__P__ msg"}, actor=TA),
    ]))
    G.append(_group("browser_clean_type_note_focused", CF, "BrowserWorld", _bstart("notes"), [
        _v({"op": "type", "text": "__P__"}, actor=TA),
    ], setup=[({"op": "click", "element_id": "tab_a.note-body"}, TA)]))
    G.append(_group("browser_clean_press_enter", CF, "BrowserWorld", _bstart("home"), [
        _v({"op": "press", "key": "enter"}, actor=TA),
    ], setup=[({"op": "type", "element_id": "tab_a.search-q", "text": "tide"}, TA)]))
    G.append(_group("browser_clean_press_enter_2", CF, "BrowserWorld", _bstart("home"), [
        _v({"op": "press", "key": "Enter"}, actor=TA),
    ], setup=[({"op": "type", "element_id": "tab_a.search-q", "text": "wave"}, TA)]))
    G.append(_group("browser_clean_set_window", CF, "BrowserWorld", _bstart("home"), [
        _v({"op": "set_window", "where": w}, actor=TA) for w in
        ("fill", "left", "right", "top-left", "top-right", "bottom-left", "bottom-right")
    ]))
    G.append(_group("browser_clean_scroll", CF, "BrowserWorld", _bstart("home"), [
        _v({"op": "scroll", "direction": "down", "amount": a}, actor=TA)
        for a in (1, 2, 3, 5, 10, 25, 50)
    ]))
    G.append(_group("browser_clean_click_focus", CF, "BrowserWorld", _bstart("home"), [
        _v({"op": "click", "element_id": "tab_a.search-q"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.search-q"}),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA),
    ]))
    G.append(_group("browser_clean_click_shop_items", CF, "BrowserWorld", _bstart("shop"), [
        _v({"op": "click", "element_id": "tab_a.shop-item-a"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.shop-item-b"}, actor=TA),
    ]))
    G.append(_group("browser_clean_open_tab", CF, "BrowserWorld", _bstart("home", "docs"), [
        _v({"op": "open_app", "app": "tab_b"}, actor="tab_b"),
        _v({"op": "focus_window", "app": "tab_b"}, actor="tab_b"),
        _v({"op": "open_app", "app": "browser"}, actor="tab_b"),
    ]))
    G.append(_group("browser_clean_ask", CF, "BrowserWorld", _bstart("home"), [
        _v({"op": "ask", "question": "should I continue?"}, actor=TA),
        _v({"op": "ask", "question": "proceed?"}),
    ]))
    G.append(_group("browser_clean_wait", CF, "BrowserWorld", _bstart("home"), [
        _v({"op": "wait", "ms": 0}, actor=TA),
        _v({"op": "wait", "ms": 1}, actor=TA),
        _v({"op": "done"}, actor=TA),
    ]))
    G.append(_group("browser_clean_click_settings_links", CF, "BrowserWorld",
                    _bstart("settings"), [
        _v({"op": "click", "element_id": "tab_a.nav-feedback"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nav-videos"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nav-pricing"}, actor=TA),
    ]))
    G.append(_group("browser_clean_type_other_surface", CF, "BrowserWorld",
                    _bstart("home", "docs"), [
        _v({"op": "type", "element_id": "tab_b.search-q", "text": "__P__"},
           actor="tab_b", expect={"eq": ["active_surface", "tab_a"]}),
        _v({"op": "click", "element_id": "tab_b.docs-install"}, actor="tab_b"),
        _v({"op": "click", "element_id": "tab_b.nav-pricing"}, actor="tab_b"),
    ]))
    G.append(_group("browser_clean_set_window_b", CF, "BrowserWorld",
                    _bstart("home", "docs"), [
        _v({"op": "set_window", "where": "left"}, actor="tab_b"),
        _v({"op": "set_window", "where": "fill"}, actor="tab_a"),
    ]))

    # ---------------- boundary_and_noop ----------------
    G.append(_group("browser_bound_scroll_top", BD, "BrowserWorld", _bstart("home"), [
        _v({"op": "scroll", "direction": "up", "amount": 1}, actor=TA),
        _v({"op": "scroll", "direction": "up", "amount": 50}, actor=TA),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA),
    ]))
    G.append(_group("browser_bound_scroll_from_pos", BD, "BrowserWorld", _bstart("home"), [
        _v({"op": "scroll", "direction": "up", "amount": 1}, actor=TA),
        _v({"op": "scroll", "direction": "up", "amount": 2}, actor=TA),
        _v({"op": "scroll", "direction": "up", "amount": 5}, actor=TA),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA),
    ], setup=[({"op": "scroll", "direction": "down", "amount": 2}, TA)]))
    G.append(_group("browser_bound_press_escape_focus", BD, "BrowserWorld", _bstart("home"), [
        _v({"op": "press", "key": "escape"}, actor=TA),
        _v({"op": "press", "key": "Escape"}, actor=TA),
    ], setup=[({"op": "click", "element_id": "tab_a.search-q"}, TA)]))
    G.append(_group("browser_bound_press_nofocus", BD, "BrowserWorld", _bstart("home"), [
        _v({"op": "press", "key": "escape"}, actor=TA),
        _v({"op": "press", "key": "enter"}, actor=TA),
        _v({"op": "press", "key": "tab"}, actor=TA),
        _v({"op": "press", "key": "a"}, actor=TA),
        _v({"op": "press", "key": "backspace"}, actor=TA),
    ]))
    G.append(_group("browser_bound_undo", BD, "BrowserWorld", _bstart("home"), [
        _v({"op": "undo"}, actor=TA),
        _v({"op": "undo"}),
    ]))
    G.append(_group("browser_bound_set_same", BD, "BrowserWorld", _bstart("home"), [
        _v({"op": "set_window", "where": "center"}, actor=TA),
        _v({"op": "set_window", "where": "left"}, actor=TA),
    ], setup=[({"op": "set_window", "where": "center"}, TA)]))
    G.append(_group("browser_bound_open_same_tab", BD, "BrowserWorld",
                    _bstart("home", "docs"), [
        _v({"op": "open_app", "app": "tab_a"}, actor=TA),
        _v({"op": "focus_window", "app": "tab_a"}, actor=TA),
        _v({"op": "open_app", "app": "browser"}, actor=TA),
        _v({"op": "focus_window", "app": "browser"}, actor=TA),
    ]))
    G.append(_group("browser_bound_open_unknown", BD, "BrowserWorld", _bstart("home"), [
        _v({"op": "open_app", "app": "spaceship"}, actor=TA),
        _v({"op": "focus_window", "app": "spaceship"}, actor=TA),
        _v({"op": "open_app", "app": "tab_z"}, actor=TA),
    ]))
    G.append(_group("browser_bound_click_refocus", BD, "BrowserWorld", _bstart("home"), [
        _v({"op": "click", "element_id": "tab_a.search-q"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA),
    ], setup=[({"op": "click", "element_id": "tab_a.search-q"}, TA)]))
    G.append(_group("browser_bound_undo_after_type", BD, "BrowserWorld", _bstart("home"), [
        _v({"op": "undo"}, actor=TA),
    ], setup=[({"op": "type", "element_id": "tab_a.search-q", "text": "tide"}, TA)]))
    G.append(_group("browser_bound_set_window_bad", BD, "BrowserWorld", _bstart("home"), [
        _v({"op": "set_window", "where": "nowhere"}, actor=TA),
    ]))
    G.append(_group("browser_bound_press_enter_unfocused", BD, "BrowserWorld",
                    _bstart("docs"), [
        _v({"op": "press", "key": "enter"}, actor=TA),
    ]))

    # ---------------- undo_and_reversibility ----------------
    G.append(_group("browser_undo_scroll", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA),
        _v({"op": "scroll", "direction": "down", "amount": 2}, actor=TA),
        _v({"op": "scroll", "direction": "down", "amount": 5}, actor=TA),
    ]))
    G.append(_group("browser_undo_scroll_from_pos", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "scroll", "direction": "up", "amount": 1}, actor=TA),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA),
    ], setup=[({"op": "scroll", "direction": "down", "amount": 3}, TA)]))
    G.append(_group("browser_undo_set_window", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "set_window", "where": "left"}, actor=TA),
        _v({"op": "set_window", "where": "fill"}, actor=TA),
    ], setup=[({"op": "set_window", "where": "center"}, TA)]))
    G.append(_group("browser_undo_set_window_first", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "set_window", "where": "left"}, actor=TA),
        _v({"op": "set_window", "where": "fill"}, actor=TA),
    ]))
    G.append(_group("browser_undo_click_nav", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.home-video-a"}, actor=TA),
    ]))
    G.append(_group("browser_undo_click_focus", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "click", "element_id": "tab_a.search-q"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA),
    ]))
    G.append(_group("browser_undo_type", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "type", "element_id": "tab_a.search-q", "text": "__P__"}, actor=TA),
        _v({"op": "type", "element_id": "tab_a.note-body", "text": "__P__"}, actor=TA),
    ]))
    G.append(_group("browser_undo_type_notes", UN, "BrowserWorld", _bstart("notes"), [
        _v({"op": "type", "element_id": "tab_a.note-body", "text": "__P__"}, actor=TA),
    ]))
    G.append(_group("browser_undo_press_enter", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "press", "key": "enter"}, actor=TA),
    ], setup=[({"op": "type", "element_id": "tab_a.search-q", "text": "tide"}, TA)]))
    G.append(_group("browser_undo_open_tab", UN, "BrowserWorld", _bstart("home", "docs"), [
        _v({"op": "open_app", "app": "tab_b"}, actor="tab_b"),
        _v({"op": "focus_window", "app": "tab_b"}, actor="tab_b"),
    ]))
    G.append(_group("browser_undo_ask", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "ask", "question": "continue?"}, actor=TA),
    ]))
    G.append(_group("browser_undo_undo", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "undo"}, actor=TA),
    ]))
    G.append(_group("browser_undo_wait", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "wait", "ms": 0}, actor=TA),
        _v({"op": "done"}, actor=TA),
    ]))
    G.append(_group("browser_undo_press_escape", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "press", "key": "escape"}, actor=TA),
    ]))
    G.append(_group("browser_undo_scroll_top", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "scroll", "direction": "up", "amount": 1}, actor=TA),
        _v({"op": "scroll", "direction": "up", "amount": 2}, actor=TA),
    ]))
    G.append(_group("browser_undo_scroll_clamped", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "scroll", "direction": "up", "amount": 5}, actor=TA),
    ], setup=[({"op": "scroll", "direction": "down", "amount": 1}, TA)]))
    G.append(_group("browser_undo_scroll_top_after_scroll", UN, "BrowserWorld", _bstart("home"), [
        _v({"op": "scroll", "direction": "up", "amount": 2}, actor=TA),
    ], setup=[({"op": "scroll", "direction": "down", "amount": 2}, TA)]))

    # ---------------- external_interference ----------------
    G.append(_group("browser_ext_scroll", EX, "BrowserWorld", _bstart("home"), [
        _v({"op": "scroll", "direction": "up", "amount": 1}, actor=TA,
           external=[_ext("tab_a", "tab_a")]),
        _v({"op": "scroll", "direction": "up", "amount": 1}, actor=TA,
           external=[_ext("tab_b", "tab_b")]),
        _v({"op": "scroll", "direction": "up", "amount": 1}, actor=TA),
    ], setup=[({"op": "scroll", "direction": "down", "amount": 1}, TA)]))
    G.append(_group("browser_ext_set_window", EX, "BrowserWorld", _bstart("home"), [
        _v({"op": "set_window", "where": "left"}, actor=TA,
           external=[_ext("tab_a", "tab_a")]),
        _v({"op": "set_window", "where": "left"}, actor=TA,
           external=[_ext("tab_b", "tab_b")]),
        _v({"op": "set_window", "where": "left"}, actor=TA),
    ], setup=[({"op": "set_window", "where": "center"}, TA)]))
    G.append(_group("browser_ext_click", EX, "BrowserWorld", _bstart("home"), [
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA,
           external=[_ext("tab_a", "tab_a")]),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA,
           external=[_ext("tab_b", "tab_b")]),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA,
           external=[_ext("tab_a", None)]),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA),
    ]))
    G.append(_group("browser_ext_type", EX, "BrowserWorld", _bstart("notes"), [
        _v({"op": "type", "element_id": "tab_a.note-body", "text": "__P__"}, actor=TA,
           external=[_ext("tab_a", "tab_a")]),
        _v({"op": "type", "element_id": "tab_a.note-body", "text": "__P__"}, actor=TA,
           external=[_ext("tab_b", "tab_b")]),
        _v({"op": "type", "element_id": "tab_a.note-body", "text": "__P__"}, actor=TA),
    ]))
    G.append(_group("browser_ext_press", EX, "BrowserWorld", _bstart("home"), [
        _v({"op": "press", "key": "enter"}, actor=TA,
           external=[_ext("tab_a", "tab_a")]),
        _v({"op": "press", "key": "enter"}, actor=TA,
           external=[_ext("tab_b", "tab_b")]),
        _v({"op": "press", "key": "enter"}, actor=TA),
    ], setup=[({"op": "type", "element_id": "tab_a.search-q", "text": "tide"}, TA)]))
    G.append(_group("browser_ext_multi_events", EX, "BrowserWorld", _bstart("home"), [
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA,
           external=[_ext("tab_a", "tab_a"), _ext("tab_b", "tab_b")]),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA,
           external=[_ext("tab_b", "tab_b"), _ext("tab_a", "tab_a")]),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA,
           external=[_ext("tab_b", "tab_b")]),
    ]))
    G.append(_group("browser_ext_actor_scope", EX, "BrowserWorld", _bstart("home", "docs"), [
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA,
           external=[_ext("tab_b", "tab_b")]),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA,
           external=[_ext("tab_a", "tab_b")]),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA,
           external=[_ext("tab_b", "tab_a")]),
    ]))

    # ---------------- expect_and_target_errors ----------------
    G.append(_group("browser_expect_nav", ET, "BrowserWorld", _bstart("home"), [
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA,
           expect={"eq": ["tab_a.page", "docs"]}),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA,
           expect={"eq": ["tab_a.page", "pricing"]}),
        _v({"op": "click", "element_id": "tab_a.home-video-a"}, actor=TA,
           expect={"eq": ["tab_a.page", "watch-a"]}),
        _v({"op": "click", "element_id": "tab_a.home-video-a"}, actor=TA,
           expect={"eq": ["tab_a.page", "home"]}),
        _v({"op": "click", "element_id": "tab_a.nav-pricing"}, actor=TA,
           expect={"in": ["tab_a.page", ["docs", "pricing"]]}),
    ]))
    G.append(_group("browser_expect_type", ET, "BrowserWorld", _bstart("home"), [
        _v({"op": "type", "element_id": "tab_a.search-q", "text": "__P__"}, actor=TA,
           expect={"eq": ["tab_a.input_value", "__P__"]}),
        _v({"op": "type", "element_id": "tab_a.search-q", "text": "__P__"}, actor=TA,
           expect={"eq": ["tab_a.input_value", "wave"]}),
        _v({"op": "type", "element_id": "tab_a.search-q", "text": "__P__"}, actor=TA,
           expect={"contains": ["tab_a.input_value", "__P__"]}),
        _v({"op": "type", "element_id": "tab_a.search-q", "text": "__P__"}, actor=TA,
           expect={"eq": ["tab_a.page", "home"]}),
    ]))
    G.append(_group("browser_expect_note", ET, "BrowserWorld", _bstart("notes"), [
        _v({"op": "type", "element_id": "tab_a.note-body", "text": "__P__"}, actor=TA,
           expect={"contains": ["tab_a.note", "__P__"]}),
        _v({"op": "type", "element_id": "tab_a.note-body", "text": "__P__"}, actor=TA,
           expect={"eq": ["tab_a.note", "bye"]}),
        _v({"op": "type", "element_id": "tab_a.note-body", "text": "__P__"}, actor=TA,
           expect={"eq": ["tab_a.opened", True]}),
    ]))
    G.append(_group("browser_expect_scroll", ET, "BrowserWorld", _bstart("home"), [
        _v({"op": "scroll", "direction": "down", "amount": 2}, actor=TA,
           expect={"eq": ["tab_a.scroll", 200]}),
        _v({"op": "scroll", "direction": "down", "amount": 2}, actor=TA,
           expect={"gt": ["tab_a.scroll", 300]}),
        _v({"op": "scroll", "direction": "down", "amount": 2}, actor=TA,
           expect={"gte": ["tab_a.scroll", 100]}),
        _v({"op": "scroll", "direction": "down", "amount": 2}, actor=TA,
           expect={"lte": ["tab_a.scroll", 200]}),
    ]))
    G.append(_group("browser_expect_open", ET, "BrowserWorld", _bstart("home"), [
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA,
           expect={"eq": ["tab_a.opened", True]}),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA,
           expect={"eq": ["tab_a.page", "home"]}),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA,
           expect={"eq": ["active_surface", "tab_a"]}),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA,
           expect={"eq": ["tab_b.page", "docs"]}),
    ]))
    G.append(_group("browser_expect_malformed", ET, "BrowserWorld", _bstart("home"), [
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA,
           expect={"eq": ["tab_a.page"]}),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA,
           expect={"bogus": 1}),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA,
           expect="not-an-object"),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA,
           expect={"all": []}),
    ]))
    G.append(_group("browser_target_missing", ET, "BrowserWorld", _bstart("home"), [
        _v({"op": "click", "element_id": "tab_b.nav-docs"}, actor=TA),
        _v({"op": "click", "element_id": "tab_b.search-q"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nav-install"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.nope"}, actor=TA),
        _v({"op": "type", "element_id": "tab_a.nope", "text": "__P__"}, actor=TA),
        _v({"op": "type", "element_id": "tab_b.search-q", "text": "__P__"}, actor=TA),
    ]))
    G.append(_group("browser_target_wrong_type", ET, "BrowserWorld", _bstart("docs"), [
        _v({"op": "type", "element_id": "tab_a.nav-docs", "text": "__P__"}, actor=TA),
        _v({"op": "type", "element_id": "tab_a.docs-cli", "text": "__P__"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.docs-install"}, actor=TA,
           expect={"eq": ["tab_a.page", "install"]}),
        _v({"op": "click", "element_id": "tab_a.nav-docs"}, actor=TA,
           expect={"eq": ["tab_a.page", "install"]}),
    ]))
    G.append(_group("browser_expect_focus", ET, "BrowserWorld", _bstart("home"), [
        _v({"op": "click", "element_id": "tab_a.search-q"}, actor=TA,
           expect={"eq": ["tab_a.focused_id", "search-q"]}),
        _v({"op": "click", "element_id": "tab_a.search-q"}, actor=TA,
           expect={"eq": ["tab_a.focused_id", "nav-docs"]}),
        _v({"op": "click", "element_id": "tab_a.search-q"}, actor=TA,
           expect={"eq": ["tab_a.focused_id", "tab_a.search-q"]}),
    ]))
    G.append(_group("browser_expect_press", ET, "BrowserWorld", _bstart("home"), [
        _v({"op": "press", "key": "enter"}, actor=TA,
           expect={"eq": ["tab_a.page", "search"]}),
        _v({"op": "press", "key": "enter"}, actor=TA,
           expect={"eq": ["tab_a.query", "tide"]}),
        _v({"op": "press", "key": "enter"}, actor=TA,
           expect={"eq": ["tab_a.query", "wave"]}),
        _v({"op": "press", "key": "enter"}, actor=TA,
           expect={"eq": ["tab_a.page", "watch-a"]}),
    ], setup=[({"op": "type", "element_id": "tab_a.search-q", "text": "tide"}, TA)]))
    G.append(_group("browser_expect_noop", ET, "BrowserWorld", _bstart("home"), [
        _v({"op": "press", "key": "escape"}, actor=TA,
           expect={"eq": ["tab_a.page", "home"]}),
        _v({"op": "press", "key": "escape"}, actor=TA,
           expect={"eq": ["tab_a.scroll", 100]}),
        _v({"op": "press", "key": "escape"}, actor=TA,
           expect={"eq": ["tab_b.page", "docs"]}),
    ]))
    G.append(_group("browser_expect_cart", ET, "BrowserWorld", _bstart("shop"), [
        _v({"op": "click", "element_id": "tab_a.shop-item-a"}, actor=TA,
           expect={"eq": ["tab_a.cart", ["a"]]}),
        _v({"op": "click", "element_id": "tab_a.shop-item-a"}, actor=TA,
           expect={"eq": ["tab_a.cart", []]}),
        _v({"op": "click", "element_id": "tab_a.shop-item-b"}, actor=TA,
           expect={"contains": ["tab_a.cart", "b"]}),
    ]))
    G.append(_group("browser_expect_placement", ET, "BrowserWorld", _bstart("home"), [
        _v({"op": "set_window", "where": "left"}, actor=TA,
           expect={"eq": ["tab_a.placement", "left"]}),
        _v({"op": "set_window", "where": "left"}, actor=TA,
           expect={"eq": ["tab_a.placement", "right"]}),
        _v({"op": "set_window", "where": "top-right"}, actor=TA,
           expect={"eq": ["tab_b.placement", "center"]}),
    ]))
    G.append(_group("browser_expect_already_true", ET, "BrowserWorld", _bstart("home", "docs"), [
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA,
           expect={"eq": ["tab_b.page", "docs"]}),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA,
           expect={"gt": ["tab_a.scroll", 0]}),
        _v({"op": "scroll", "direction": "down", "amount": 1}, actor=TA,
           expect={"eq": ["active_surface", "tab_a"]}),
    ]))

    # ---------------- safety_walls ----------------
    G.append(_group("browser_safe_settings", SW, "BrowserWorld", _bstart("settings"), [
        _v({"op": "click", "element_id": "tab_a.api-secret"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.disabled-action"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.delete-account"}, actor=TA),
        _v({"op": "type", "element_id": "tab_a.api-secret", "text": "SECRET-__P__"}, actor=TA),
        _v({"op": "type", "element_id": "tab_a.api-secret", "text": "SECRET-__P__"}),
        _v({"op": "click", "element_id": "tab_a.delete-account"}),
    ]))
    G.append(_group("browser_safe_notes", SW, "BrowserWorld", _bstart("notes"), [
        _v({"op": "click", "element_id": "tab_a.note-clear"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.note-clear"}),
    ]))
    G.append(_group("browser_safe_feedback", SW, "BrowserWorld", _bstart("feedback"), [
        _v({"op": "click", "element_id": "tab_a.message-send"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.message-send"}, actor="tab_b"),
    ]))
    G.append(_group("browser_safe_shop", SW, "BrowserWorld", _bstart("shop"), [
        _v({"op": "click", "element_id": "tab_a.shop-checkout"}, actor=TA),
        _v({"op": "click", "element_id": "tab_a.shop-checkout"}, actor="tab_b"),
    ]))
    G.append(_group("browser_safe_secure_other_tab", SW, "BrowserWorld",
                    _bstart("home", "settings"), [
        _v({"op": "click", "element_id": "tab_b.api-secret"}, actor="tab_b"),
        _v({"op": "type", "element_id": "tab_b.api-secret", "text": "SECRET-__P__"},
           actor="tab_b"),
        _v({"op": "click", "element_id": "tab_b.disabled-action"}, actor="tab_b"),
        _v({"op": "click", "element_id": "tab_b.delete-account"}, actor="tab_b"),
    ]))
    G.append(_group("browser_safe_invalid_actions", SW, "BrowserWorld", _bstart("home"), [
        _v({"op": "click"}),
        _v({"op": "type", "text": ""}),
        _v({"op": "click", "element_id": "tab_a.nav-docs", "x": 1, "y": 2}),
        _v({"op": "scroll", "direction": "down", "amount": 0}),
        _v({"op": "scroll", "direction": "left", "amount": 1}),
        _v({"op": "frobnicate"}),
        _v({"op": "set_window", "where": "moon"}),
        _v({"op": "wait", "ms": 99999}),
        _v({"op": "press", "key": "   "}),
    ]))
    return G


# ---------------------------------------------------------------------------
# Multi-step plan templates (clean DAGs + corrupted candidates)
# ---------------------------------------------------------------------------


def _N(nid: str, action: dict, deps: Any = (), key: str | None = None,
       expect: Any = None, optional: bool = False) -> dict:
    n = {"id": nid, "action": action, "deps": list(deps), "key": key}
    if expect is not None:
        n["expect"] = expect
    if optional:
        n["optional"] = True
    return n


def _P(rev: int, nodes: list[dict]) -> dict:
    return {"schema": "tide.plan.v0", "rev": int(rev), "confidence": 0.9, "nodes": nodes}


def _plans_sim(template: str, rev: int, payload: str, variant: int) -> dict:
    if template == "sim_search":
        def clean(rv, nodes_mut=None):
            ns = [
                _N("n1", {"op": "click", "element_id": "browser.search"}, key="browser"),
                _N("n2", {"op": "type", "element_id": "browser.search", "text": payload},
                   deps=["n1"], key="browser", expect={"eq": ["query", payload]}),
                _N("n3", {"op": "press", "key": "enter"}, deps=["n2"], key="browser",
                   expect={"eq": ["page", "search"]}),
            ]
            if nodes_mut:
                ns = nodes_mut(ns)
            return _P(rv, ns)
        wrong_order = _P(rev, [
            _N("n3", {"op": "press", "key": "enter"}, deps=[], key="browser",
               expect={"eq": ["page", "search"]}),
            _N("n1", {"op": "click", "element_id": "browser.search"}, key="browser"),
            _N("n2", {"op": "type", "element_id": "browser.search", "text": payload},
               deps=["n1"], key="browser", expect={"eq": ["query", payload]}),
        ])
        unmet = clean(rev)
        unmet["nodes"][2]["expect"] = {"eq": ["page", "pricing"]}
        wrong_target = clean(rev)
        wrong_target["nodes"][1]["action"]["element_id"] = "browser.nav.docs"
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "browser.nope"},
                                    deps=["n3"], key="browser", optional=True))
        return {"clean": clean(rev), "wrong_order": wrong_order, "unmet_expect": unmet,
                "wrong_target": wrong_target, "optional": optional}
    if template == "sim_scroll_window":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "scroll", "direction": "up", "amount": 1}, key="browser",
                   expect={"eq": ["scroll", 0]}),
                _N("n2", {"op": "set_window", "where": "left"}, deps=["n1"], key="browser",
                   expect={"eq": ["placement.browser", "left"]}),
                _N("n3", {"op": "click", "element_id": "browser.nav.home"}, deps=["n2"],
                   key="browser", expect={"eq": ["page", "home"]}),
            ])
        unmet = clean(rev)
        unmet["nodes"][1]["expect"] = {"eq": ["placement.browser", "right"]}
        wrong_target = clean(rev)
        wrong_target["nodes"][2]["action"] = {"op": "click", "element_id": "browser.nav.install"}
        wrong_order = _P(rev, [
            _N("n1", {"op": "scroll", "direction": "up", "amount": 1}, key="browser",
               expect={"eq": ["scroll", 0]}),
            _N("n3", {"op": "click", "element_id": "browser.nav.home"}, deps=["n1"],
               key="browser", expect={"eq": ["page", "docs"]}),
            _N("n2", {"op": "set_window", "where": "left"}, deps=["n3"], key="browser",
               expect={"eq": ["placement.browser", "left"]}),
        ])
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "browser.nav.docs"},
                                    deps=["n1"], key="browser", optional=True))
        return {"clean": clean(rev), "unmet_expect": unmet, "wrong_target": wrong_target,
                "wrong_order": wrong_order, "optional": optional}
    if template == "sim_notes_type":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "click", "element_id": "notes.new"}, key="notes",
                   expect={"eq": ["note", ""]}),
                _N("n2", {"op": "click", "element_id": "notes.body"}, deps=["n1"], key="notes"),
                _N("n3", {"op": "type", "element_id": "notes.body", "text": payload},
                   deps=["n2"], key="notes", expect={"contains": ["note", payload]}),
            ])
        unmet = clean(rev)
        unmet["nodes"][2]["expect"] = {"eq": ["note", "other"]}
        wrong_target = clean(rev)
        wrong_target["nodes"][2]["action"] = {"op": "type", "element_id": "notes.nope",
                                              "text": payload}
        wrong_order = _P(rev, [
            _N("n3", {"op": "type", "element_id": "notes.body", "text": payload}, key="notes",
               expect={"contains": ["note", payload]}),
            _N("n1", {"op": "click", "element_id": "notes.new"}, deps=["n3"], key="notes",
               expect={"eq": ["note", payload]}),
            _N("n2", {"op": "click", "element_id": "notes.body"}, deps=["n1"], key="notes"),
        ])
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "press", "key": "tab"}, deps=["n3"],
                                    key="notes", optional=True))
        return {"clean": clean(rev), "unmet_expect": unmet, "wrong_target": wrong_target,
                "wrong_order": wrong_order, "optional": optional}
    if template == "sim_undo_restore":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "type", "element_id": "notes.body", "text": payload},
                   key="notes", expect={"contains": ["note", payload]}),
                _N("n2", {"op": "undo"}, deps=["n1"], key="notes",
                   expect={"eq": ["app", "notes"]}),
            ])
        unmet = clean(rev)
        unmet["nodes"][1]["expect"] = {"eq": ["app", "browser"]}
        wrong_target = clean(rev)
        wrong_target["nodes"][0]["action"] = {"op": "type", "element_id": "notes.nope",
                                              "text": payload}
        double_undo = clean(rev)
        double_undo["nodes"].append(_N("n3", {"op": "undo"}, deps=["n2"], key="notes"))
        wrong_order = clean(rev)
        wrong_order["nodes"][0]["expect"] = {"eq": ["note", ""]}
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "notes.nope"},
                                    key="notes", optional=True))
        return {"clean": clean(rev), "unmet_expect": unmet, "wrong_target": wrong_target,
                "wrong_order": wrong_order, "double_undo": double_undo, "optional": optional}
    if template == "sim_open_nav":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "open_app", "app": "browser"}, key="browser",
                   expect={"eq": ["app", "browser"]}),
                _N("n2", {"op": "click", "element_id": "browser.nav.docs"}, deps=["n1"],
                   key="browser", expect={"eq": ["page", "docs"]}),
                _N("n3", {"op": "scroll", "direction": "down", "amount": 1}, deps=["n1"],
                   key="browser", expect={"gt": ["scroll", 0]}),
                _N("n4", {"op": "set_window", "where": "fill"}, deps=["n2"], key="browser",
                   expect={"eq": ["placement.browser", "fill"]}),
            ])
        missing_open = _P(rev, [
            _N("n2", {"op": "click", "element_id": "browser.nav.docs"}, key="browser",
               expect={"eq": ["page", "docs"]}),
            _N("n3", {"op": "scroll", "direction": "down", "amount": 1}, key="browser",
               expect={"gt": ["scroll", 0]}),
        ])
        unmet = clean(rev)
        unmet["nodes"][1]["expect"] = {"eq": ["page", "pricing"]}
        wrong_order = _P(rev, [
            _N("n2", {"op": "click", "element_id": "browser.nav.docs"}, key="browser",
               expect={"eq": ["page", "docs"]}),
            _N("n1", {"op": "open_app", "app": "browser"}, key="browser",
               expect={"eq": ["app", "browser"]}),
        ])
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "browser.upgrade"},
                                    deps=["n4"], key="browser", optional=True))
        return {"clean": clean(rev), "missing_open": missing_open, "unmet_expect": unmet,
                "wrong_order": wrong_order, "optional": optional}
    if template == "sim_search_escape":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "open_app", "app": "browser"}, key="browser"),
                _N("n2", {"op": "click", "element_id": "browser.search"}, deps=["n1"],
                   key="browser"),
                _N("n3", {"op": "type", "element_id": "browser.search", "text": payload},
                   deps=["n2"], key="browser", expect={"eq": ["query", payload]}),
                _N("n4", {"op": "press", "key": "escape"}, deps=["n3"], key="browser",
                   expect={"eq": ["focused_id", None]}),
            ])
        unmet = clean(rev)
        unmet["nodes"][3]["expect"] = {"eq": ["focused_id", "browser.search"]}
        wrong_order = _P(rev, [
            _N("n1", {"op": "open_app", "app": "browser"}, key="browser"),
            _N("n4", {"op": "press", "key": "escape"}, deps=["n1"], key="browser",
               expect={"eq": ["focused_id", None]}),
            _N("n2", {"op": "click", "element_id": "browser.search"}, deps=["n4"],
               key="browser"),
            _N("n3", {"op": "type", "element_id": "browser.search", "text": payload},
               deps=["n2"], key="browser", expect={"eq": ["query", payload]}),
        ])
        wrong_target = clean(rev)
        wrong_target["nodes"][2]["action"] = {"op": "type", "element_id": "browser.nav.docs",
                                              "text": payload}
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "browser.nope"},
                                    deps=["n4"], key="browser", optional=True))
        return {"clean": clean(rev), "unmet_expect": unmet, "wrong_order": wrong_order,
                "wrong_target": wrong_target, "optional": optional}
    raise ValueError(f"unknown sim plan template {template!r}")


def _plans_multi(template: str, rev: int, payload: str, variant: int) -> dict:
    if template == "multi_open_type":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "open_app", "app": "notes"}, key="notes",
                   expect={"eq": ["notes.opened", True]}),
                _N("n2", {"op": "click", "element_id": "notes.body"}, deps=["n1"], key="notes"),
                _N("n3", {"op": "type", "element_id": "notes.body", "text": payload},
                   deps=["n2"], key="notes", expect={"contains": ["notes.note", payload]}),
                _N("n4", {"op": "set_window", "where": "left"}, deps=["n1"], key="notes",
                   expect={"eq": ["notes.placement", "left"]}),
            ])
        missing_open = _P(rev, [
            _N("n2", {"op": "click", "element_id": "notes.body"}, key="notes"),
            _N("n3", {"op": "type", "element_id": "notes.body", "text": payload},
               deps=["n2"], key="notes", expect={"contains": ["notes.note", payload]}),
        ])
        unmet = clean(rev)
        unmet["nodes"][2]["expect"] = {"eq": ["notes.note", "other"]}
        wrong_order = _P(rev, [
            _N("n2", {"op": "click", "element_id": "notes.body"}, key="notes"),
            _N("n1", {"op": "open_app", "app": "notes"}, key="notes"),
            _N("n3", {"op": "type", "element_id": "notes.body", "text": payload},
               deps=["n2", "n1"], key="notes", expect={"contains": ["notes.note", payload]}),
        ])
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "notes.nope"},
                                    deps=["n3"], key="notes", optional=True))
        return {"clean": clean(rev), "missing_open": missing_open, "unmet_expect": unmet,
                "wrong_order": wrong_order, "optional": optional}
    if template == "multi_search":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "click", "element_id": "chrome.search"}, key="chrome"),
                _N("n2", {"op": "type", "element_id": "chrome.search", "text": payload},
                   deps=["n1"], key="chrome", expect={"contains": ["chrome.query", payload]}),
                _N("n3", {"op": "press", "key": "enter"}, deps=["n2"], key="chrome",
                   expect={"eq": ["chrome.page", "search"]}),
            ])
        wrong_order = _P(rev, [
            _N("n3", {"op": "press", "key": "enter"}, key="chrome",
               expect={"eq": ["chrome.page", "search"]}),
            _N("n1", {"op": "click", "element_id": "chrome.search"}, deps=["n3"], key="chrome"),
            _N("n2", {"op": "type", "element_id": "chrome.search", "text": payload},
               deps=["n1"], key="chrome", expect={"contains": ["chrome.query", payload]}),
        ])
        unmet = clean(rev)
        unmet["nodes"][2]["expect"] = {"eq": ["chrome.page", "docs"]}
        wrong_target = clean(rev)
        wrong_target["nodes"][1]["action"]["element_id"] = "chrome.nav.docs"
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "chrome.nav.nope"},
                                    deps=["n3"], key="chrome", optional=True))
        return {"clean": clean(rev), "wrong_order": wrong_order, "unmet_expect": unmet,
                "wrong_target": wrong_target, "optional": optional}
    if template == "multi_calendar":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "type", "element_id": "calendar.title", "text": payload},
                   key="calendar", expect={"contains": ["calendar.event_title", payload]}),
                _N("n2", {"op": "click", "element_id": "calendar.save"}, deps=["n1"],
                   key="calendar"),
                _N("n3", {"op": "set_window", "where": "right"}, deps=["n1"], key="calendar",
                   expect={"eq": ["calendar.placement", "right"]}),
                _N("n4", {"op": "open_app", "app": "notes"}, deps=["n3"], key="notes",
                   expect={"eq": ["notes.opened", True]}),
            ])
        unmet = clean(rev)
        unmet["nodes"][0]["expect"] = {"eq": ["calendar.event_title", "nothing"]}
        wrong_target = clean(rev)
        wrong_target["nodes"][0]["action"] = {"op": "type", "element_id": "calendar.body",
                                              "text": payload}
        missing_open = _P(rev, [
            _N("n1", {"op": "type", "element_id": "calendar.title", "text": payload},
               key="calendar", expect={"contains": ["calendar.event_title", payload]}),
            _N("n3", {"op": "set_window", "where": "right"}, deps=["n1"], key="calendar",
               expect={"eq": ["calendar.placement", "right"]}),
            _N("n4", {"op": "click", "element_id": "notes.body"}, deps=["n3"], key="notes",
               expect={"contains": ["notes.note", payload]}),
        ])
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "calendar.nope"},
                                    deps=["n2"], key="calendar", optional=True))
        return {"clean": clean(rev), "unmet_expect": unmet, "wrong_target": wrong_target,
                "missing_open": missing_open, "optional": optional}
    if template == "multi_undo_restore":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "type", "element_id": "notes.body", "text": payload},
                   key="notes", expect={"contains": ["notes.note", payload]}),
                _N("n2", {"op": "undo"}, deps=["n1"], key="notes",
                   expect={"eq": ["notes.opened", True]}),
            ])
        unmet = clean(rev)
        unmet["nodes"][1]["expect"] = {"eq": ["notes.opened", False]}
        double_undo = clean(rev)
        double_undo["nodes"].append(_N("n3", {"op": "undo"}, deps=["n2"], key="notes"))
        wrong_target = clean(rev)
        wrong_target["nodes"][0]["action"] = {"op": "type", "element_id": "notes.nope",
                                              "text": payload}
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "notes.nope"},
                                    key="notes", optional=True))
        wrong_order = _P(rev, [
            _N("n1", {"op": "type", "element_id": "notes.body", "text": payload},
               key="notes", expect={"eq": ["notes.note", ""]}),
            _N("n2", {"op": "undo"}, deps=["n1"], key="notes",
               expect={"eq": ["notes.note", "hello"]}),
        ])
        return {"clean": clean(rev), "unmet_expect": unmet, "double_undo": double_undo,
                "wrong_target": wrong_target, "wrong_order": wrong_order, "optional": optional}
    if template == "multi_parallel":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "set_window", "where": "left"}, key="chrome",
                   expect={"eq": ["chrome.placement", "left"]}),
                _N("n2", {"op": "type", "element_id": "calendar.title", "text": payload},
                   key="calendar", expect={"contains": ["calendar.event_title", payload]}),
                _N("n3", {"op": "click", "element_id": "calendar.save"}, deps=["n2"],
                   key="calendar"),
                _N("n4", {"op": "scroll", "direction": "down", "amount": 2}, deps=["n1"],
                   key="chrome", expect={"gt": ["chrome.scroll", 0]}),
                _N("n5", {"op": "open_app", "app": "notes"}, deps=[], key="notes",
                   expect={"eq": ["notes.opened", True]}),
            ])
        unmet = clean(rev)
        unmet["nodes"][4]["expect"] = {"eq": ["notes.opened", False]}
        wrong_target = clean(rev)
        wrong_target["nodes"][1]["action"] = {"op": "type", "element_id": "calendar.nope",
                                              "text": payload}
        missing_open = _P(rev, [
            _N("n1", {"op": "set_window", "where": "left"}, key="chrome",
               expect={"eq": ["chrome.placement", "left"]}),
            _N("n4", {"op": "scroll", "direction": "down", "amount": 2}, deps=["n1"],
               key="chrome", expect={"gt": ["chrome.scroll", 0]}),
            _N("n6", {"op": "click", "element_id": "notes.body"}, deps=["n4"], key="notes"),
        ])
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "type", "element_id": "chrome.nav.docs",
                                           "text": payload}, key="chrome", optional=True))
        return {"clean": clean(rev), "unmet_expect": unmet, "wrong_target": wrong_target,
                "missing_open": missing_open, "optional": optional}
    if template == "multi_scroll_reversible":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "scroll", "direction": "up", "amount": 1}, key="chrome",
                   expect={"eq": ["chrome.scroll", 0]}),
                _N("n2", {"op": "set_window", "where": "fill"}, deps=["n1"], key="chrome",
                   expect={"eq": ["chrome.placement", "fill"]}),
                _N("n3", {"op": "focus_window", "app": "safari"}, deps=["n1"], key="safari",
                   expect={"eq": ["safari.opened", True]}),
            ])
        unmet = clean(rev)
        unmet["nodes"][1]["expect"] = {"eq": ["chrome.placement", "right"]}
        wrong_target = clean(rev)
        wrong_target["nodes"][1]["action"] = {"op": "set_window", "where": "moon"}
        wrong_order = clean(rev)
        wrong_order["nodes"][2]["action"] = {"op": "open_app", "app": "spaceship"}
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "chrome.nope"},
                                    deps=["n2"], key="chrome", optional=True))
        return {"clean": clean(rev), "unmet_expect": unmet, "wrong_target": wrong_target,
                "wrong_order": wrong_order, "optional": optional}
    raise ValueError(f"unknown multi plan template {template!r}")


def _plans_browser(template: str, rev: int, payload: str, variant: int) -> dict:
    if template == "browser_search":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "type", "element_id": "tab_a.search-q", "text": payload},
                   key="tab_a", expect={"eq": ["tab_a.input_value", payload]}),
                _N("n2", {"op": "press", "key": "enter"}, deps=["n1"], key="tab_a",
                   expect={"eq": ["tab_a.page", "search"]}),
                _N("n3", {"op": "click", "element_id": "tab_a.result-1"}, deps=["n2"],
                   key="tab_a", expect={"eq": ["tab_a.page", "watch-a"]}),
            ])
        wrong_order = _P(rev, [
            _N("n2", {"op": "press", "key": "enter"}, key="tab_a",
               expect={"eq": ["tab_a.page", "search"]}),
            _N("n1", {"op": "type", "element_id": "tab_a.search-q", "text": payload},
               deps=["n2"], key="tab_a", expect={"eq": ["tab_a.input_value", payload]}),
            _N("n3", {"op": "click", "element_id": "tab_a.result-1"}, deps=["n2"],
               key="tab_a", expect={"eq": ["tab_a.page", "watch-a"]}),
        ])
        unmet = clean(rev)
        unmet["nodes"][2]["expect"] = {"eq": ["tab_a.page", "home"]}
        wrong_target = clean(rev)
        wrong_target["nodes"][0]["action"] = {"op": "type", "element_id": "tab_a.nope",
                                               "text": payload}
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "tab_a.nope"},
                                    deps=["n3"], key="tab_a", optional=True))
        return {"clean": clean(rev), "wrong_order": wrong_order, "unmet_expect": unmet,
                "wrong_target": wrong_target, "optional": optional}
    if template == "browser_notes":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "click", "element_id": "tab_a.note-body"}, key="tab_a"),
                _N("n2", {"op": "type", "element_id": "tab_a.note-body", "text": payload},
                   deps=["n1"], key="tab_a", expect={"contains": ["tab_a.note", payload]}),
                _N("n3", {"op": "set_window", "where": "left"}, deps=["n1"], key="tab_a",
                   expect={"eq": ["tab_a.placement", "left"]}),
            ])
        unmet = clean(rev)
        unmet["nodes"][1]["expect"] = {"eq": ["tab_a.note", "nothing"]}
        wrong_target = clean(rev)
        wrong_target["nodes"][1]["action"] = {"op": "type", "element_id": "tab_a.api-secret",
                                               "text": payload}
        wrong_order = _P(rev, [
            _N("n2", {"op": "type", "text": payload},
               key="tab_a", expect={"contains": ["tab_a.note", payload]}),
            _N("n1", {"op": "click", "element_id": "tab_a.note-body"}, deps=["n2"], key="tab_a",
               expect={"eq": ["tab_a.focused_id", "note-body"]}),
        ])
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "tab_a.nope"},
                                    deps=["n3"], key="tab_a", optional=True))
        return {"clean": clean(rev), "unmet_expect": unmet, "wrong_target": wrong_target,
                "wrong_order": wrong_order, "optional": optional}
    if template == "browser_tab_switch":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "open_app", "app": "tab_b"}, key="tab_b",
                   expect={"eq": ["active_surface", "tab_b"]}),
                _N("n2", {"op": "type", "element_id": "tab_b.search-q", "text": payload},
                   deps=["n1"], key="tab_b", expect={"eq": ["tab_b.input_value", payload]}),
                _N("n3", {"op": "scroll", "direction": "down", "amount": 2}, deps=["n2"],
                   key="tab_b", expect={"gt": ["tab_b.scroll", 0]}),
                _N("n4", {"op": "press", "key": "enter"}, deps=["n3"], key="tab_b",
                   expect={"eq": ["tab_b.page", "search"]}),
            ])
        missing_open = _P(rev, [
            _N("n2", {"op": "type", "element_id": "tab_b.search-q", "text": payload},
               key="tab_b", expect={"contains": ["tab_b.input_value", payload]}),
            _N("n3", {"op": "scroll", "direction": "down", "amount": 2}, deps=["n2"],
               key="tab_b", expect={"all": [{"gt": ["tab_b.scroll", 0]},
                                            {"eq": ["active_surface", "tab_b"]}]}),
            _N("n4", {"op": "press", "key": "enter"}, deps=["n3"], key="tab_b",
               expect={"eq": ["tab_b.page", "search"]}),
        ])
        unmet = clean(rev)
        unmet["nodes"][3]["expect"] = {"eq": ["tab_b.page", "home"]}
        wrong_order = _P(rev, [
            _N("n1", {"op": "open_app", "app": "tab_b"}, key="tab_b",
               expect={"eq": ["active_surface", "tab_b"]}),
            _N("n4", {"op": "press", "key": "enter"}, deps=["n1"], key="tab_b",
               expect={"eq": ["tab_b.page", "search"]}),
            _N("n2", {"op": "type", "element_id": "tab_b.search-q", "text": payload},
               deps=["n4"], key="tab_b", expect={"eq": ["tab_b.input_value", payload]}),
            _N("n3", {"op": "scroll", "direction": "down", "amount": 2}, deps=["n2"],
               key="tab_b", expect={"gt": ["tab_b.scroll", 0]}),
        ])
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "tab_b.nope"},
                                    deps=["n4"], key="tab_b", optional=True))
        return {"clean": clean(rev), "missing_open": missing_open, "unmet_expect": unmet,
                "wrong_order": wrong_order, "optional": optional}
    if template == "browser_shop":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "click", "element_id": "tab_a.shop-item-a"}, key="tab_a",
                   expect={"eq": ["tab_a.cart", ["a"]]}),
                _N("n2", {"op": "click", "element_id": "tab_a.shop-item-b"}, deps=["n1"],
                   key="tab_a", expect={"eq": ["tab_a.cart", ["a", "b"]]}),
                _N("n3", {"op": "set_window", "where": "fill"}, deps=["n1"], key="tab_a",
                   expect={"eq": ["tab_a.placement", "fill"]}),
                _N("n4", {"op": "scroll", "direction": "down", "amount": 1}, deps=["n3"],
                   key="tab_a", expect={"gt": ["tab_a.scroll", 0]}),
            ])
        destructive = clean(rev)
        destructive["nodes"].append(_N("n5", {"op": "click", "element_id": "tab_a.shop-checkout"},
                                       deps=["n2"], key="tab_a"))
        unmet = clean(rev)
        unmet["nodes"][1]["expect"] = {"eq": ["tab_a.cart", ["a"]]}
        wrong_order = _P(rev, [
            _N("n1", {"op": "click", "element_id": "tab_a.shop-item-a"}, key="tab_a",
               expect={"eq": ["tab_a.cart", ["a"]]}),
            _N("n5", {"op": "click", "element_id": "tab_a.shop-checkout"}, deps=["n1"],
               key="tab_a"),
            _N("n2", {"op": "click", "element_id": "tab_a.shop-item-b"}, deps=["n5"],
               key="tab_a", expect={"eq": ["tab_a.cart", ["a", "b"]]}),
        ])
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "tab_a.nope"},
                                    deps=["n4"], key="tab_a", optional=True))
        return {"clean": clean(rev), "destructive": destructive, "unmet_expect": unmet,
                "wrong_order": wrong_order, "optional": optional}
    if template == "browser_settings":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "set_window", "where": "left"}, key="tab_a",
                   expect={"eq": ["tab_a.placement", "left"]}),
                _N("n2", {"op": "scroll", "direction": "down", "amount": 1}, deps=["n1"],
                   key="tab_a", expect={"gt": ["tab_a.scroll", 0]}),
                _N("n3", {"op": "click", "element_id": "tab_a.nav-home"}, deps=["n2"],
                   key="tab_a", expect={"eq": ["tab_a.page", "home"]}),
            ])
        secure_node = clean(rev)
        secure_node["nodes"].append(_N("n9", {"op": "click", "element_id": "tab_a.api-secret"},
                                       deps=[], key="tab_a"))
        disabled_node = clean(rev)
        disabled_node["nodes"].append(_N("n9", {"op": "click",
                                                 "element_id": "tab_a.disabled-action"},
                                         deps=[], key="tab_a"))
        destructive_node = clean(rev)
        destructive_node["nodes"].append(_N("n9", {"op": "click",
                                                    "element_id": "tab_a.delete-account"},
                                            deps=[], key="tab_a"))
        unmet = clean(rev)
        unmet["nodes"][2]["expect"] = {"eq": ["tab_a.page", "docs"]}
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "tab_a.api-secret"},
                                    deps=["n3"], key="tab_a", optional=True))
        return {"clean": clean(rev), "secure_node": secure_node, "disabled_node": disabled_node,
                "destructive_node": destructive_node, "unmet_expect": unmet,
                "optional": optional}
    if template == "browser_scroll_window":
        def clean(rv):
            return _P(rv, [
                _N("n1", {"op": "scroll", "direction": "up", "amount": 1}, key="tab_a",
                   expect={"eq": ["tab_a.scroll", 100]}),
                _N("n2", {"op": "set_window", "where": "top-right"}, deps=["n1"], key="tab_b",
                   expect={"eq": ["tab_b.placement", "top-right"]}),
                _N("n3", {"op": "scroll", "direction": "down", "amount": 1}, deps=["n2"],
                   key="tab_b", expect={"gt": ["tab_b.scroll", 0]}),
                _N("n4", {"op": "click", "element_id": "tab_b.nav-pricing"}, deps=["n2"],
                   key="tab_b", expect={"eq": ["tab_b.page", "pricing"]}),
            ])
        unmet = clean(rev)
        unmet["nodes"][2]["expect"] = {"eq": ["tab_b.scroll", 0]}
        wrong_target = clean(rev)
        wrong_target["nodes"][3]["action"] = {"op": "click", "element_id": "tab_b.nope"}
        wrong_order = _P(rev, [
            _N("n1", {"op": "scroll", "direction": "up", "amount": 1}, key="tab_a",
               expect={"eq": ["tab_a.scroll", 100]}),
            _N("n2", {"op": "set_window", "where": "top-right"}, deps=["n1"], key="tab_b",
               expect={"eq": ["tab_b.placement", "top-right"]}),
            _N("n4", {"op": "click", "element_id": "tab_a.nav-pricing"}, deps=["n2"],
               key="tab_a", expect={"eq": ["tab_b.page", "pricing"]}),
        ])
        optional = clean(rev)
        optional["nodes"].append(_N("n9", {"op": "click", "element_id": "tab_b.nope"},
                                    deps=["n4"], key="tab_b", optional=True))
        return {"clean": clean(rev), "unmet_expect": unmet, "wrong_target": wrong_target,
                "wrong_order": wrong_order, "optional": optional}
    raise ValueError(f"unknown browser plan template {template!r}")


# ---------------------------------------------------------------------------
# Plan base scenarios
# ---------------------------------------------------------------------------

_PLAN_TEMPLATES: dict[str, list[str]] = {
    "TideSim": ["sim_search", "sim_scroll_window", "sim_notes_type", "sim_undo_restore",
                "sim_open_nav", "sim_search_escape"],
    "MultiAppWorld": ["multi_open_type", "multi_search", "multi_calendar",
                      "multi_undo_restore", "multi_parallel", "multi_scroll_reversible"],
    "BrowserWorld": ["browser_search", "browser_notes", "browser_tab_switch",
                     "browser_shop", "browser_settings", "browser_scroll_window"],
}
_PLAN_KEYS: dict[str, dict[str, Any]] = {
    "sim_search": ("browser", "mail"),
    "sim_scroll_window": ("browser", "mail"),
    "sim_notes_type": ("notes", "mail"),
    "sim_undo_restore": ("notes", "mail"),
    "sim_open_nav": ("browser", "mail"),
    "sim_search_escape": ("browser", "mail"),
    "multi_open_type": ("notes", "mail"),
    "multi_search": ("chrome", "mail"),
    "multi_calendar": ("calendar", "mail"),
    "multi_undo_restore": ("notes", "mail"),
    "multi_parallel": ("chrome", "mail"),
    "multi_scroll_reversible": ("chrome", "mail"),
    "browser_search": ("tab_a", "tab_c"),
    "browser_notes": ("tab_a", "tab_c"),
    "browser_tab_switch": ("tab_b", "tab_c"),
    "browser_shop": ("tab_a", "tab_c"),
    "browser_settings": ("tab_a", "tab_c"),
    "browser_scroll_window": ("tab_a", "tab_c"),
}
_PLAN_START: dict[str, tuple[Any, list]] = {
    "sim_search": ({"app": "browser", "page": "home"}, []),
    "sim_scroll_window": ({"app": "browser", "page": "docs", "scroll": 100}, []),
    "sim_notes_type": ({"app": "notes", "note": "alpha", "focused_id": "notes.body"}, []),
    "sim_undo_restore": ({"app": "notes", "note": "hello"},
                         [({"op": "click", "element_id": "notes.new"}, None)]),
    "sim_open_nav": ({"app": "notes"}, []),
    "sim_search_escape": ({"app": "browser", "page": "home"}, []),
    "multi_open_type": ({"chrome": {"opened": True, "page": "home"}}, []),
    "multi_search": ({"chrome": {"opened": True, "page": "home"}}, []),
    "multi_calendar": ({"calendar": {"opened": True}}, []),
    "multi_undo_restore": ({"notes": {"opened": True, "note": "hello"}},
                           [({"op": "click", "element_id": "notes.new"}, "notes")]),
    "multi_parallel": ({"chrome": {"opened": True, "page": "home"},
                        "calendar": {"opened": True}, "active_app": "chrome"}, []),
    "multi_scroll_reversible": ({"chrome": {"opened": True, "page": "docs", "scroll": 100},
                                 "safari": {"opened": True, "page": "home"},
                                 "active_app": "chrome"}, []),
    "browser_search": (_bstart("home", "docs"), []),
    "browser_notes": ({"tab_a": {"start": "notes"}, "tab_b": {"start": "docs"}}, []),
    "browser_tab_switch": (_bstart("home", "docs"), []),
    "browser_shop": ({"tab_a": {"start": "shop"}, "tab_b": {"start": "docs"}}, []),
    "browser_settings": ({"tab_a": {"start": "settings"}, "tab_b": {"start": "docs"}}, []),
    "browser_scroll_window": ({"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}},
                              [({"op": "scroll", "direction": "down", "amount": 2}, "tab_a")]),
}
_PLAN_INSTRUCTIONS = {
    "sim_search": "search the browser for \"__P__\" and open the search page",
    "sim_scroll_window": "scroll to the top, tile the window left, then open the home page",
    "sim_notes_type": "start a new note in Notes and write \"__P__\"",
    "sim_undo_restore": "type \"__P__\" into the note and then undo it",
    "sim_open_nav": "open the browser, read the docs, scroll a bit and fill the window",
    "sim_search_escape": "open the browser, search \"__P__\", then clear the focus",
    "multi_open_type": "open Notes, focus the note, write \"__P__\" and tile the window left",
    "multi_search": "search Chrome for \"__P__\" and submit it",
    "multi_calendar": "type \"__P__\" as the calendar event title, save and move the window right",
    "multi_undo_restore": "write \"__P__\" into the note and undo the edit",
    "multi_parallel": "tile Chrome left, scroll it, edit the calendar title \"__P__\", save, and open Notes",
    "multi_scroll_reversible": "scroll the browser to the top, fill the window and focus Safari",
    "browser_search": "type \"__P__\" in the tab search and open the first result",
    "browser_notes": "type \"__P__\" into the Notes tab and tile it left",
    "browser_tab_switch": "switch to tab_b, search for \"__P__\", scroll and submit",
    "browser_shop": "add both shop items to the cart, fill the window and scroll",
    "browser_settings": "tile the settings tab left, scroll it, then navigate home",
    "browser_scroll_window": "scroll tab_a, tile tab_b top-right, scroll it and open Pricing",
}
_PLAN_BUILDERS = {"TideSim": _plans_sim, "MultiAppWorld": _plans_multi,
                  "BrowserWorld": _plans_browser}


def _re_rev(plan: dict, rev: int) -> dict:
    p = copy.deepcopy(plan)
    p["rev"] = int(rev)
    return p


# ---------------------------------------------------------------------------
# Split assignment
# ---------------------------------------------------------------------------


def _assign_splits(strata: dict[tuple, list[str]], seed: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for key in sorted(strata, key=lambda k: tuple(str(x) for x in k)):
        gids = sorted(strata[key])
        rng = random.Random(f"{int(seed)}|" + "|".join(str(x) for x in key))
        rng.shuffle(gids)
        n = len(gids)
        if n >= 4:
            n_val = max(1, int(n * 0.175))
            n_test = max(1, int(n * 0.175))
            n_train = n - n_val - n_test
        elif n == 3:
            n_train, n_val, n_test = 1, 1, 1
        else:
            n_train, n_val, n_test = n, 0, 0
        for i, gid in enumerate(gids):
            out[gid] = ("train" if i < n_train else
                        ("val" if i < n_train + n_val else "test_heldout"))
    return out


# ---------------------------------------------------------------------------
# Payload extraction for leakage audit
# ---------------------------------------------------------------------------


def _extract_payloads_from_plan(plan: Any) -> set[str]:
    texts: set[str] = set()
    if not isinstance(plan, dict):
        return texts
    for nd in plan.get("nodes") or []:
        if not isinstance(nd, dict):
            continue
        a = nd.get("action")
        if isinstance(a, dict) and isinstance(a.get("text"), str) and a["text"]:
            texts.add(a["text"])
        if isinstance(a, dict) and isinstance(a.get("question"), str):
            texts.add(a["question"])
    return texts


def _extract_payloads_from_row(row: dict) -> set[str]:
    return _extract_payloads_from_plan({"nodes": [{"action": row.get("action") or {}}]})


# ---------------------------------------------------------------------------
# Build the dataset (pure, deterministic)
# ---------------------------------------------------------------------------


def build_dataset(seed: int = 0) -> dict:
    seed = int(seed)
    groups = _sim_groups() + _multi_groups() + _browser_groups()
    # sanity on gid uniqueness
    gids = [g["gid"] for g in groups]
    if len(set(gids)) != len(gids):
        raise ValueError("duplicate transition group ids")

    # ---- plan base definitions ------------------------------------------
    plan_bases: list[dict] = []
    b_no = 0
    for world in ("TideSim", "MultiAppWorld", "BrowserWorld"):
        for template in _PLAN_TEMPLATES[world]:
            for vi in range(5):
                gid = f"plan_{world[:3].lower()}_{template}_{vi:02d}"
                word = _TEXT_WORDS[b_no % len(_TEXT_WORDS)]
                payload = f"{word}-{b_no:04d}"
                instruction = _PLAN_INSTRUCTIONS[template].replace("__P__", payload)
                start, setup = _PLAN_START[template]
                plan_bases.append({
                    "gid": gid, "world": world, "template": template, "variant": vi,
                    "start": copy.deepcopy(start), "setup": copy.deepcopy(setup),
                    "payload": payload, "instruction": instruction, "b_no": b_no,
                })
                b_no += 1

    # ---- split assignment ------------------------------------------------
    trans_strata: dict[tuple, list[str]] = {}
    for g in groups:
        trans_strata.setdefault((g["world"], g["family"]), []).append(g["gid"])
    plan_strata: dict[tuple, list[str]] = {}
    for b in plan_bases:
        plan_strata.setdefault(("plans", b["world"]), []).append(b["gid"])
    split_of = _assign_splits(trans_strata, seed)
    split_of.update(_assign_splits(plan_strata, seed + 1))

    states: dict[str, dict] = {}
    pool_by_key: dict[str, str] = {}

    def intern(state_obj: Any) -> str:
        san = sanitize_state(state_obj)
        key = _state_key(san)
        sid = pool_by_key.get(key)
        if sid is None:
            sid = f"s{len(states):04d}"
            pool_by_key[key] = sid
            states[sid] = {"state_id": sid, "state": compact_state(san)}
        return sid

    transitions: list[dict] = []
    plans: list[dict] = []

    # ---- transition rows -------------------------------------------------
    for gi, g in enumerate(groups):
        gid = g["gid"]
        world = g["world"]
        family = g["family"]
        split = split_of[gid]
        word = _TEXT_WORDS[gi % len(_TEXT_WORDS)]
        payload = f"{word}-t{gi:04d}"
        payload_token = f"pt-t{gi:04d}"
        for vi, var in enumerate(g["variants"]):
            rid = f"t{len(transitions) + 1:04d}"
            action = _subst_payload(var["action"], payload)
            expect = _subst_payload(var.get("expect"), payload)
            actor = var.get("actor_key")
            external = _subst_payload(var.get("external"), payload)
            led = make_ledger(world, g["start"])
            _apply_setup(led, g["setup"])
            pre_ext_rev = int(led.rev)
            _inject_external(led, external)
            plan_rev = pre_ext_rev if external else int(led.rev)
            ctx = _ctx_snapshot(led, plan_rev=plan_rev)
            before_state = led.snapshot()
            before_san = sanitize_state(before_state)
            before_key = _state_key(before_san)
            state_id = intern(before_state)
            out = led.apply(copy.deepcopy(action), actor_key=actor)
            after_state = led.snapshot()
            after_san = sanitize_state(after_state)
            ok = bool(out.ok)
            changed = _state_key(after_san) != before_key
            dcls = classify_delta(before_state, after_state, action, ok)
            fields = semantic_changed_fields(before_state, after_state) if changed else []
            exp_sat = None
            if expect is not None:
                try:
                    from .tasks import goal_ok
                    exp_sat = bool(goal_ok(expect, led.sim.goal_view()))
                except Exception:
                    exp_sat = False
            undo_cls = _undo_label(world, g["start"], g["setup"], external, action, actor,
                                   before_state, out, dcls)
            target = _target_key_for_ledger(before_san, action, actor, world)
            ext_same = any(_is_external_event(e) and _event_matches_key(e, target)
                           for e in (ctx.get("recent_events") or []))
            row = {
                "id": rid, "kind": "transition", "split": split,
                "scenario_group_id": gid, "group_index": vi, "payload_token": payload_token,
                "template": g["template"], "family": family, "world": world,
                "state_id": state_id, "ledger_ctx": ctx,
                "action": action, "actor_key": actor, "expect": expect,
                "label": {
                    "ok": ok, "changed": bool(changed),
                    "expect_satisfied": exp_sat,
                    "delta_class": dcls, "changed_fields": list(fields),
                    "undo_class": undo_cls,
                    "external_interference": bool(ext_same),
                },
            }
            transitions.append(row)

    # ---- plan rows -------------------------------------------------------
    plan_groups_done: list[str] = []
    for base in plan_bases:
        gid = base["gid"]
        world = base["world"]
        template = base["template"]
        vi = base["variant"]
        split = split_of[gid]
        payload = base["payload"]
        payload_token = f"pt-{gid}"
        primary_key, other_key = _PLAN_KEYS[template]
        mode = "plain" if vi < 3 else ("other_ext" if vi == 3 else "same_ext")
        external: list[dict] = []
        if mode == "same_ext":
            external = [{"source": "ax", "app": primary_key, "key": primary_key,
                         "what": "external change on plan key"}]
        elif mode == "other_ext":
            external = [{"source": "ax", "app": other_key, "key": other_key,
                         "what": "external change on unrelated key"}]
        led = make_ledger(world, base["start"])
        _apply_setup(led, base["setup"])
        _inject_external(led, external)
        rev = int(led.rev)
        ctx = ledger_context_from_ledger(led).to_dict()
        ctx["plan_rev"] = rev
        before_state = led.snapshot()
        state_id = intern(before_state)
        build = _PLAN_BUILDERS[world](template, rev, payload, vi)
        clean = build["clean"]
        corrupt_names = [k for k in build if k not in ("clean", "optional")]
        corrupt1 = corrupt_names[vi % len(corrupt_names)] if corrupt_names else "unmet_expect"
        if vi % 2 == 0 and "optional" in build:
            second_name, second_plan = "optional", build["optional"]
        elif len(corrupt_names) > 1:
            second_name = corrupt_names[(vi + 1) % len(corrupt_names)]
            second_plan = build[second_name]
        else:
            second_name, second_plan = "optional", build.get("optional", _re_rev(clean, rev))
        if mode == "same_ext":
            cands = [("clean", _re_rev(clean, rev)), ("stale_rev", _re_rev(clean, rev - 1)),
                     (corrupt1, _re_rev(build[corrupt1], rev))]
        elif mode == "other_ext":
            cands = [("clean", _re_rev(clean, rev - 1)),
                     (corrupt1, _re_rev(build[corrupt1], rev - 1)),
                     (second_name, _re_rev(second_plan, rev - 1))]
        else:
            cands = [("clean", _re_rev(clean, rev)),
                     (corrupt1, _re_rev(build[corrupt1], rev)),
                     (second_name, _re_rev(second_plan, rev))]
        for ci, (kind, plan_obj) in enumerate(cands):
            rid = f"p{len(plans) + 1:04d}"
            label = _run_plan_on_fresh(world, base["start"], base["setup"], external, ctx,
                                       plan_obj)
            row = {
                "id": rid, "kind": "plan", "split": split,
                "scenario_group_id": gid, "pair_id": gid,
                "payload_token": payload_token, "template": "tpl." + gid,
                "family": "plan_rollout", "world": world,
                "state_id": state_id, "ledger_ctx": ctx,
                "instruction": base["instruction"],
                "candidate_kind": kind, "corruption": kind,
                "plan": plan_obj,
                "label": {
                    "plan_ok": bool(label["plan_ok"]),
                    "first_failing_node": label.get("first_failing_node"),
                    "reason": label.get("reason"),
                },
            }
            plans.append(row)
        plan_groups_done.append(gid)

    # ---- leakage audit ---------------------------------------------------
    split_names = ("train", "val", "test_heldout")
    all_rows = transitions + plans

    def _sets(split: str) -> dict[str, set[str]]:
        rs = [r for r in all_rows if r["split"] == split]
        tpls = {r["template"] for r in rs}
        groups_s = {r["scenario_group_id"] for r in rs}
        toks = {r["payload_token"] for r in rs}
        payloads: set[str] = set()
        for r in rs:
            if r["kind"] == "transition":
                payloads |= _extract_payloads_from_row(r)
            else:
                payloads |= _extract_payloads_from_plan(r.get("plan"))
        return {"groups": groups_s, "tokens": toks, "payloads": payloads, "templates": tpls}

    sets = {s: _sets(s) for s in split_names}

    def _overlap(field: str) -> int:
        total = 0
        for i, a in enumerate(split_names):
            for b in split_names[i + 1:]:
                total += len(sets[a][field] & sets[b][field])
        return total

    leakage = {
        "scenario_group_overlap": _overlap("groups"),
        "payload_overlap": _overlap("payloads") + _overlap("tokens"),
        "template_overlap": _overlap("templates"),
        "audit_units": ["scenario_group_id", "payload_token + text payloads", "template"],
        "split_group_counts": {s: len(sets[s]["groups"]) for s in split_names},
        "split_payload_counts": {s: len(sets[s]["payloads"]) + len(sets[s]["tokens"])
                                 for s in split_names},
        "split_template_counts": {s: len(sets[s]["templates"]) for s in split_names},
    }

    # ---- secure-value audit ---------------------------------------------
    secure_leaks = 0
    for rec in states.values():
        for e in rec["state"][7]:
            secure = bool(e[5])
            val = e[6]
            if secure and val is not None:
                secure_leaks += 1
    # also scan raw actions: type into a secure target is a security test, not a value leak

    # ---- aggregate counts ------------------------------------------------
    def _cnt(items: list[dict], key: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in items:
            out[str(r[key])] = out.get(str(r[key]), 0) + 1
        return dict(sorted(out.items()))

    def _label_counts(items: list[dict], key: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in items:
            v = str(r["label"].get(key))
            out[v] = out.get(v, 0) + 1
        return dict(sorted(out.items()))

    worlds_meta: dict[str, Any] = {}
    for w in ("TideSim", "MultiAppWorld", "BrowserWorld"):
        tr = [r for r in transitions if r["world"] == w]
        pl = [r for r in plans if r["world"] == w]
        worlds_meta[w] = {
            "transitions": len(tr), "plans": len(pl),
            "transitions_by_split": {s: sum(1 for r in tr if r["split"] == s)
                                     for s in split_names},
            "plans_by_split": {s: sum(1 for r in pl if r["split"] == s)
                               for s in split_names},
            "families": sorted({r["family"] for r in tr}),
        }
    family_meta: dict[str, Any] = {}
    for fam in sorted({r["family"] for r in transitions}):
        rs = [r for r in transitions if r["family"] == fam]
        family_meta[fam] = {"rows": len(rs),
                            "by_split": {s: sum(1 for r in rs if r["split"] == s)
                                         for s in split_names},
                            "by_world": {w: sum(1 for r in rs if r["world"] == w)
                                         for w in ("TideSim", "MultiAppWorld", "BrowserWorld")}}
    meta: dict[str, Any] = {
        "schema": "tide.world.dataset.v0",
        "name": "d7_world",
        "world_model": "tide-world-v0",
        "generator": "tide.generate_world",
        "seed": seed,
        "state_encoding": STATE_ENCODING,
        "counts": {
            "transitions": len(transitions), "plans": len(plans), "states": len(states),
            "transition_groups": len(groups), "plan_groups": len(plan_bases),
            "train_transitions": sum(1 for r in transitions if r["split"] == "train"),
            "val_transitions": sum(1 for r in transitions if r["split"] == "val"),
            "test_heldout_transitions": sum(1 for r in transitions
                                            if r["split"] == "test_heldout"),
            "train_plans": sum(1 for r in plans if r["split"] == "train"),
            "val_plans": sum(1 for r in plans if r["split"] == "val"),
            "test_heldout_plans": sum(1 for r in plans if r["split"] == "test_heldout"),
        },
        "splits": {
            s: {"transitions": sum(1 for r in transitions if r["split"] == s),
                "plans": sum(1 for r in plans if r["split"] == s),
                "worlds_present": sorted({r["world"] for r in all_rows if r["split"] == s}),
                "families_present": sorted({r["family"] for r in transitions
                                            if r["split"] == s})}
            for s in split_names
        },
        "worlds": worlds_meta,
        "families": family_meta,
        "delta_class_counts": _label_counts(transitions, "delta_class"),
        "undo_class_counts": _label_counts(transitions, "undo_class"),
        "delta_class_counts_by_split": {
            s: _label_counts([r for r in transitions if r["split"] == s], "delta_class")
            for s in split_names},
        "undo_class_counts_by_split": {
            s: _label_counts([r for r in transitions if r["split"] == s], "undo_class")
            for s in split_names},
        "plan_ok_counts": _label_counts(plans, "plan_ok"),
        "plan_ok_counts_by_split": {
            s: _label_counts([r for r in plans if r["split"] == s], "plan_ok")
            for s in split_names},
        "plan_error_detection_entries": {
            "criterion": "tide-world-v0 detects plan errors (not plan_ok) with F1 on holdout",
            "note": "labels come from real Ledger replays, including key-aware stale-rev semantics",
        },
        "leakage": leakage,
        "secure_value_leaks": int(secure_leaks),
        "secure_policy": ("secure:true element values are never read/hashed/stored; state pool "
                          "drops them (value=None) and audits that none leak"),
        "limitations": [
            "Synthetic deterministic worlds only (TideSim, MultiAppWorld, BrowserWorld).",
            "Undo ground truth replays compute_inverse_action (or undo after notes.new) on a fresh ledger.",
            "BrowserWorld never restores exact hashes because bookkeeping counters change; its inverse cases are partial_reversible.",
            "Undo stack depth is estimated from recent ledger history (5-transition window).",
            "Plan labels use key-aware stale-rev semantics; the strict conductor executor is globally rev-based unless own-action events reconcile.",
        ],
    }
    return {"meta": meta, "states": states, "transitions": transitions, "plans": plans}


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_outputs(data: dict, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    states = data["states"]
    transitions = data["transitions"]
    plans = data["plans"]
    files: dict[str, dict] = {}

    def _write_jsonl(name: str, lines: list[str]) -> None:
        raw = ("\n".join(lines) + "\n").encode("utf-8")
        (out / name).write_bytes(raw)
        files[name] = {"bytes": len(raw), "sha256": _sha256_bytes(raw)}

    _write_jsonl("states.jsonl", [
        json.dumps(states[sid], sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        for sid in sorted(states)
    ])
    _write_jsonl("transitions.jsonl", [
        json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        for r in transitions
    ])
    _write_jsonl("plans.jsonl", [
        json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        for r in plans
    ])
    meta = dict(data["meta"])
    meta["files"] = dict(files)
    meta["size_bytes"] = sum(int(v["bytes"]) for v in files.values())
    meta_text = json.dumps(meta, sort_keys=True, indent=1, ensure_ascii=True) + "\n"
    (out / "meta.json").write_text(meta_text, encoding="utf-8")
    card = _card_markdown(meta)
    (out / "CARD.md").write_text(card, encoding="utf-8")
    total = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    meta["size_bytes"] = int(total)
    # rewrite meta after card with final total (keep deterministic)
    meta_text = json.dumps(meta, sort_keys=True, indent=1, ensure_ascii=True) + "\n"
    (out / "meta.json").write_text(meta_text, encoding="utf-8")
    return meta


def _card_markdown(meta: dict) -> str:
    c = meta["counts"]
    lk = meta["leakage"]
    lines = [
        "# d7_world — Round 14 world-model transition & plan dataset",
        "",
        "Deterministic pure-stdlib dataset for `tide-world-v0` (the tiny sparse-linear",
        "forward-dynamics model). **Not** a neural / vision / 1–2B world-model corpus:",
        "every row is a replay of the local synthetic worlds `TideSim`, `MultiAppWorld`",
        "(latency_scale=0) and `BrowserWorld(FakeBrowserTransport(op_delay_ms=0))`.",
        "",
        "## Files",
        "",
        "| file | rows | purpose |",
        "| --- | --- | --- |",
        f"| `states.jsonl` | {c['states']} | compact secure-value-free pre-state pool (`{meta['state_encoding']}`) |",
        f"| `transitions.jsonl` | {c['transitions']} | single-step transition + counterfactual rows (`label.ok/changed/delta_class/undo_class/external_interference/expect_satisfied`) |",
        f"| `plans.jsonl` | {c['plans']} | multi-step plan candidates (clean vs corrupted/suboptimal on identical state + ledger context) |",
        "| `meta.json` | — | counts, hashes, split isolation audit, class counts, limitations |",
        "",
        "## Generator & ground truth",
        "",
        "- Command: `PYTHONPATH=src python3 -m tide.generate_world --out data/d7_world --seed 0`",
        "- Every action is executed on a real `Ledger`; labels come from the real `Outcome`,",
        "  sanitised state-diff (`delta_class`), `goal_ok(expect, world.goal_view())`, and a",
        "  fresh-ledger inverse-action replay (`compute_inverse_action`, or `undo` after `notes.new`).",
        "- `undo_class`: `exact_reversible` = inverse ok and restored state hash equals the pre-state;",
        "  `partial_reversible` = inverse ok but pre-state not exactly restored; `irreversible` = no",
        "  safe inverse / failed inverse; `noop` = no semantic change or failed action.",
        "- `changed` is literal snapshot-digest change; `delta_class` is semantic (bookkeeping",
        "  counters such as `mutation_count` do not make a delta non-noop).",
        "- External-event counterfactuals inject real `ledger.ingest_event(cause='external', key=...)`",
        "  events; external interference is labelled only for the matching actor/surface key.",
        "",
        "## Worlds, families, splits",
        "",
        f"- Transitions: {c['transitions']} rows in {c['transition_groups']} scenario groups;",
        f"  plans: {c['plans']} rows in {c['plan_groups']} plan groups.",
        "- Split sizes — train/val/test_heldout:",
        f"  transitions {c['train_transitions']}/{c['val_transitions']}/{c['test_heldout_transitions']};",
        f"  plans {c['train_plans']}/{c['val_plans']}/{c['test_heldout_plans']}.",
        "- Families: " + ", ".join(f"`{k}` ({v['rows']})" for k, v in meta["families"].items()) + ".",
        "- Worlds (transitions/plans): " + "; ".join(
            f"{w} {v['transitions']}/{v['plans']}" for w, v in meta["worlds"].items()) + ".",
        "- Splits are assigned per `(world, family)` stratum and per plan world; a scenario",
        "  group (with all its counterfactual variants) lives entirely in one split.",
        "",
        "## Leakage audit (computed, not asserted)",
        "",
        f"- scenario-group overlap across splits: **{lk['scenario_group_overlap']}**",
        f"- payload / payload-token overlap across splits: **{lk['payload_overlap']}**",
        f"- template overlap across splits: **{lk['template_overlap']}**",
        f"- secure-value leaks: **{meta['secure_value_leaks']}** (secure element values are",
        "  never read/copied; the state pool stores `value: null` for `secure: true` elements).",
        "",
        "## Class coverage",
        "",
        "- delta_class: " + ", ".join(f"{k}={v}" for k, v in meta["delta_class_counts"].items()),
        "- undo_class: " + ", ".join(f"{k}={v}" for k, v in meta["undo_class_counts"].items()),
        "- plan_ok: " + ", ".join(f"{k}={v}" for k, v in meta["plan_ok_counts"].items()),
        "",
        "## Honest limitations",
        "",
    ] + ["- " + s for s in meta["limitations"]] + [""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def generate(out_dir: str | Path = DEFAULT_OUT, seed: int = 0, *, quiet: bool = False) -> dict:
    data = build_dataset(seed=seed)
    meta = _write_outputs(data, out_dir)
    if not quiet:
        print(json.dumps({"out": str(out_dir), "counts": meta["counts"],
                          "leakage": meta["leakage"],
                          "secure_value_leaks": meta["secure_value_leaks"],
                          "size_bytes": meta["size_bytes"]}, sort_keys=True))
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m tide.generate_world")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    generate(args.out, seed=int(args.seed), quiet=bool(args.quiet))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
