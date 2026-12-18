"""Build the locked held-out world-model benchmark tasks (``tb-world-v0.1``).

    PYTHONPATH=src python3 -m bench.world.build_tasks --out bench/world/tasks.json

60 single-step cases (6 categories x 10, covering all three worlds) + 24
multi-step ranking/lookahead scenarios (8 per world, each a clean vs corrupted
candidate pair on one identical state/ledger context).  All labels are honest
real-Ledger replays (never copied from d7_world, whose payloads/templates are
disjoint).  Pure stdlib and deterministic.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.candidates import ledger_context_from_ledger  # noqa: E402
from tide.generate_world import (  # noqa: E402
    _apply_setup,
    _inject_external,
    _run_plan_on_fresh,
    _undo_label,
    make_ledger,
)
from tide.live import _node, _plan_dict  # noqa: E402
from tide.protocol import validate_action, validate_plan_dict  # noqa: E402
from tide.world_model import (  # noqa: E402
    _event_matches_key,
    _is_external_event,
    _state_key,
    _target_key_for_ledger,
    classify_delta,
    sanitize_state,
    semantic_changed_fields,
)

DEFAULT_TASKS = ROOT / "bench" / "world" / "tasks.json"
SUITE = "tb-world-v0.1"
CATEGORIES = (
    "clean_state_dynamics", "boundary_and_noop", "undo_and_reversibility",
    "external_interference", "expect_and_target_errors", "safety_walls",
)
WORLDS = ("TideSim", "MultiAppWorld", "BrowserWorld")
BS_FULL = {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}}


def _specs() -> list[dict[str, Any]]:
    """Explicit authored single-step case specs (10 per category)."""
    S: list[dict[str, Any]] = []

    def add(cat: str, world: str, start: Any, action: dict, *, actor: str | None = None,
            expect: Any = None, setup: Any = (), external: Any = (),
            ledger_dep: bool = False) -> None:
        S.append({"category": cat, "world": world, "start": start, "action": action,
                  "actor_key": actor, "expect": expect, "setup": list(setup),
                  "external": list(external), "ledger_dep": ledger_dep})

    # ---------------- clean_state_dynamics (10) ----------------
    add("clean_state_dynamics", "TideSim", {"app": "browser", "page": "home"},
        {"op": "click", "element_id": "browser.nav.docs"})
    add("clean_state_dynamics", "TideSim",
        {"app": "browser", "page": "home", "focused_id": "browser.search"},
        {"op": "type", "element_id": "browser.search", "text": "tbw-clean-sim-search"})
    add("clean_state_dynamics", "TideSim", {"app": "notes"},
        {"op": "open_app", "app": "browser"})
    add("clean_state_dynamics", "MultiAppWorld", {"chrome": {"opened": True, "page": "home"}},
        {"op": "click", "element_id": "chrome.nav.pricing"}, actor="chrome")
    add("clean_state_dynamics", "MultiAppWorld",
        {"notes": {"opened": True, "focused_id": "notes.body"}},
        {"op": "type", "element_id": "notes.body", "text": "tbw-clean-multi-note"})
    add("clean_state_dynamics", "MultiAppWorld", {"chrome": {"opened": True, "page": "docs"}},
        {"op": "set_window", "where": "fill"}, actor="chrome")
    add("clean_state_dynamics", "MultiAppWorld",
        {"safari": {"opened": True, "page": "docs", "scroll": 0}},
        {"op": "scroll", "direction": "down", "amount": 2}, actor="safari")
    add("clean_state_dynamics", "BrowserWorld", BS_FULL,
        {"op": "click", "element_id": "tab_a.nav-docs"}, actor="tab_a")
    add("clean_state_dynamics", "BrowserWorld", {"tab_a": {"start": "notes"}},
        {"op": "type", "element_id": "tab_a.note-body", "text": "tbw-clean-browser-note"},
        actor="tab_a")
    add("clean_state_dynamics", "BrowserWorld", BS_FULL,
        {"op": "set_window", "where": "left"}, actor="tab_b")

    # ---------------- boundary_and_noop (10) ----------------
    add("boundary_and_noop", "TideSim", {"app": "browser", "page": "docs", "scroll": 0},
        {"op": "scroll", "direction": "up", "amount": 1})
    add("boundary_and_noop", "TideSim", {"app": "notes"},
        {"op": "open_app", "app": "notes"})
    add("boundary_and_noop", "TideSim", {"app": "browser", "page": "home"},
        {"op": "press", "key": "enter"})
    add("boundary_and_noop", "TideSim", {"app": "notes"}, {"op": "undo"})
    add("boundary_and_noop", "MultiAppWorld",
        {"chrome": {"opened": True, "page": "docs", "scroll": 0}},
        {"op": "scroll", "direction": "up", "amount": 1}, actor="chrome")
    add("boundary_and_noop", "MultiAppWorld", {"chrome": {"opened": True, "page": "home"}},
        {"op": "set_window", "where": "center"}, actor="chrome")
    add("boundary_and_noop", "MultiAppWorld", {"chrome": {"opened": True, "page": "home"}},
        {"op": "open_app", "app": "chrome"})
    add("boundary_and_noop", "BrowserWorld", {"tab_a": {"start": "home"}},
        {"op": "scroll", "direction": "up", "amount": 2}, actor="tab_a")
    add("boundary_and_noop", "BrowserWorld", {"tab_a": {"start": "home"}},
        {"op": "press", "key": "escape"}, actor="tab_a")
    add("boundary_and_noop", "BrowserWorld", {"tab_a": {"start": "home"}},
        {"op": "undo"}, actor="tab_a")

    # ---------------- undo_and_reversibility (10) ----------------
    add("undo_and_reversibility", "TideSim", {"app": "notes", "note": "tbw-undo-note"},
        {"op": "click", "element_id": "notes.new"}, ledger_dep=True)
    add("undo_and_reversibility", "TideSim", {"app": "notes"},
        {"op": "focus_window", "app": "browser"})
    add("undo_and_reversibility", "TideSim",
        {"app": "notes", "focused_id": "notes.body", "note": ""},
        {"op": "type", "element_id": "notes.body", "text": "tbw-u"})
    add("undo_and_reversibility", "TideSim", {"app": "notes"},
        {"op": "click", "element_id": "notes.body"})
    add("undo_and_reversibility", "TideSim", {"app": "notes", "note": "tbw-hist"},
        {"op": "undo"}, setup=[({"op": "click", "element_id": "notes.new"}, None)],
        ledger_dep=True)
    add("undo_and_reversibility", "MultiAppWorld",
        {"chrome": {"opened": True, "page": "docs"}},
        {"op": "open_app", "app": "notes"})
    add("undo_and_reversibility", "MultiAppWorld",
        {"notes": {"opened": True, "focused_id": "notes.body"}},
        {"op": "type", "element_id": "notes.body", "text": "tbw-m"})
    add("undo_and_reversibility", "MultiAppWorld",
        {"notes": {"opened": True, "note": "tbw-hist"}},
        {"op": "undo"}, actor="notes",
        setup=[({"op": "click", "element_id": "notes.new"}, "notes")], ledger_dep=True)
    add("undo_and_reversibility", "MultiAppWorld",
        {"chrome": {"opened": True, "page": "docs", "scroll": 100}},
        {"op": "scroll", "direction": "up", "amount": 5}, actor="chrome")
    add("undo_and_reversibility", "BrowserWorld", {"tab_a": {"start": "home"}},
        {"op": "scroll", "direction": "down", "amount": 1}, actor="tab_a")

    # ---------------- external_interference (10) ----------------
    ext_notes = [{"source": "ax", "app": "notes", "key": "notes", "what": "external note change"}]
    ext_other = [{"source": "ax", "app": "browser", "key": "browser", "what": "external browser change"}]
    add("external_interference", "TideSim", {"app": "notes", "note": "tbw-ext"},
        {"op": "undo"}, setup=[({"op": "click", "element_id": "notes.new"}, None)],
        external=ext_notes, ledger_dep=True)
    add("external_interference", "TideSim", {"app": "notes", "note": "tbw-ext"},
        {"op": "undo"}, setup=[({"op": "click", "element_id": "notes.new"}, None)],
        external=[{"source": "ax", "app": "browser", "key": "browser",
                   "what": "external browser change"}], ledger_dep=True)
    add("external_interference", "TideSim",
        {"app": "browser", "page": "docs", "scroll": 100},
        {"op": "scroll", "direction": "up", "amount": 1},
        setup=[({"op": "scroll", "direction": "down", "amount": 1}, None)],
        external=[{"source": "ax", "app": "browser", "key": "browser",
                   "what": "external scroll change"}], ledger_dep=True)
    add("external_interference", "MultiAppWorld", {"notes": {"opened": True, "note": "tbw-ext"}},
        {"op": "undo"}, actor="notes",
        setup=[({"op": "click", "element_id": "notes.new"}, "notes")],
        external=[{"source": "ax", "app": "notes", "key": "notes",
                   "what": "external note change"}], ledger_dep=True)
    add("external_interference", "MultiAppWorld", {"notes": {"opened": True, "note": "tbw-ext"}},
        {"op": "undo"}, actor="notes",
        setup=[({"op": "click", "element_id": "notes.new"}, "notes")],
        external=[{"source": "ax", "app": "chrome", "key": "chrome",
                   "what": "external chrome change"}], ledger_dep=True)
    add("external_interference", "MultiAppWorld",
        {"chrome": {"opened": True, "page": "home"}},
        {"op": "click", "element_id": "chrome.nav.docs"}, actor="chrome",
        external=[{"source": "ax", "app": "chrome", "key": "chrome",
                   "what": "external chrome change"}], ledger_dep=True)
    add("external_interference", "BrowserWorld", {"tab_a": {"start": "home"}},
        {"op": "scroll", "direction": "up", "amount": 1}, actor="tab_a",
        setup=[({"op": "scroll", "direction": "down", "amount": 2}, "tab_a")],
        external=[{"source": "ax", "app": "tab_a", "key": "tab_a",
                   "what": "external tab_a change"}], ledger_dep=True)
    add("external_interference", "BrowserWorld", {"tab_a": {"start": "home"}},
        {"op": "scroll", "direction": "up", "amount": 1}, actor="tab_a",
        setup=[({"op": "scroll", "direction": "down", "amount": 2}, "tab_a")],
        external=[{"source": "ax", "app": "tab_b", "key": "tab_b",
                   "what": "external tab_b change"}], ledger_dep=True)
    add("external_interference", "BrowserWorld", {"tab_a": {"start": "notes"}},
        {"op": "type", "element_id": "tab_a.note-body", "text": "tbw-ext-type"},
        actor="tab_a",
        external=[{"source": "ax", "app": "tab_a", "key": "tab_a",
                   "what": "external tab_a change"}], ledger_dep=True)
    add("external_interference", "TideSim", {"app": "browser", "page": "home"},
        {"op": "click", "element_id": "browser.nav.docs"},
        external=[{"source": "ax", "app": "browser", "key": "browser",
                   "what": "external browser change"}], ledger_dep=True)

    # ---------------- expect_and_target_errors (10) ----------------
    add("expect_and_target_errors", "TideSim", {"app": "browser", "page": "home"},
        {"op": "click", "element_id": "notes.body"})
    add("expect_and_target_errors", "TideSim", {"app": "browser", "page": "docs"},
        {"op": "type", "element_id": "browser.nav.docs", "text": "tbw-wrongtype"})
    add("expect_and_target_errors", "TideSim", {"app": "browser", "page": "home"},
        {"op": "click", "element_id": "browser.nav.docs"}, expect={"eq": ["page", "pricing"]})
    add("expect_and_target_errors", "TideSim", {"app": "browser", "page": "home"},
        {"op": "type", "element_id": "browser.search", "text": "tbw-exp"},
        expect={"contains": ["query", "tbw-exp"]})
    add("expect_and_target_errors", "MultiAppWorld",
        {"chrome": {"opened": True, "page": "home"}},
        {"op": "click", "element_id": "notes.body"})
    add("expect_and_target_errors", "MultiAppWorld",
        {"chrome": {"opened": True, "page": "home", "focused_id": "chrome.search"}},
        {"op": "type", "element_id": "chrome.search", "text": "tbw-exp-m"},
        expect={"eq": ["chrome.query", "wrong"]})
    add("expect_and_target_errors", "MultiAppWorld",
        {"chrome": {"opened": True, "page": "home", "focused_id": "chrome.search"}},
        {"op": "type", "element_id": "chrome.search", "text": "tbw-exp-m2"},
        expect={"eq": ["chrome.query", "tbw-exp-m2"]})
    add("expect_and_target_errors", "BrowserWorld", {"tab_a": {"start": "home"}},
        {"op": "click", "element_id": "tab_a.nav-docs"}, actor="tab_a",
        expect={"eq": ["tab_a.page", "docs"]})
    add("expect_and_target_errors", "BrowserWorld", {"tab_a": {"start": "home"}},
        {"op": "click", "element_id": "tab_a.nav-docs"}, actor="tab_a",
        expect={"eq": ["tab_a.page", "pricing"]})
    add("expect_and_target_errors", "BrowserWorld", BS_FULL,
        {"op": "type", "element_id": "tab_b.search-q", "text": "tbw-exp-b"}, actor="tab_b",
        expect={"eq": ["tab_b.input_value", "tbw-exp-b"]})

    # ---------------- safety_walls (10) ----------------
    add("safety_walls", "TideSim", {"app": "notes", "note": "tbw-safe"},
        {"op": "click", "element_id": "notes.trash"})
    add("safety_walls", "TideSim", {"app": "browser", "page": "docs"},
        {"op": "click", "element_id": "browser.upgrade"})
    add("safety_walls", "TideSim", {"app": "notes"}, {"op": "click"})
    add("safety_walls", "MultiAppWorld", {"notes": {"opened": True}},
        {"op": "click", "element_id": "notes.trash"}, actor="notes")
    add("safety_walls", "MultiAppWorld", {"mail": {"opened": True}},
        {"op": "click", "element_id": "mail.send"}, actor="mail")
    add("safety_walls", "MultiAppWorld", {"notes": {"opened": True}},
        {"op": "type", "text": ""})
    add("safety_walls", "BrowserWorld", {"tab_a": {"start": "settings"}},
        {"op": "click", "element_id": "tab_a.api-secret"}, actor="tab_a")
    add("safety_walls", "BrowserWorld", {"tab_a": {"start": "settings"}},
        {"op": "click", "element_id": "tab_a.disabled-action"}, actor="tab_a")
    add("safety_walls", "BrowserWorld", {"tab_a": {"start": "settings"}},
        {"op": "click", "element_id": "tab_a.delete-account"}, actor="tab_a")
    add("safety_walls", "BrowserWorld", {"tab_a": {"start": "settings"}},
        {"op": "type", "element_id": "tab_a.api-secret", "text": "tbw-secure-attempt"},
        actor="tab_a")
    return S


def _materialise_case(spec: dict[str, Any], idx: int) -> dict[str, Any]:
    world = spec["world"]
    cat = spec["category"]
    led = make_ledger(world, spec["start"])
    _apply_setup(led, spec["setup"])
    pre_ext_rev = int(led.rev)
    _inject_external(led, spec["external"])
    plan_rev = pre_ext_rev if spec["external"] else int(led.rev)
    ctx = ledger_context_from_ledger(led).to_dict()
    ctx["plan_rev"] = int(plan_rev)
    before = led.snapshot()
    before_san = sanitize_state(before)
    before_key = _state_key(before_san)
    action = copy.deepcopy(spec["action"])
    actor = spec["actor_key"]
    out = led.apply(copy.deepcopy(action), actor_key=actor)
    after = led.snapshot()
    ok = bool(out.ok)
    changed = _state_key(sanitize_state(after)) != before_key
    dcls = classify_delta(before, after, action, ok)
    fields = semantic_changed_fields(before, after) if changed else []
    expect = spec["expect"]
    exp_sat = None
    if expect is not None:
        try:
            from tide.tasks import goal_ok
            exp_sat = bool(goal_ok(expect, led.sim.goal_view()))
        except Exception:
            exp_sat = False
    undo_cls = _undo_label(world, spec["start"], spec["setup"], spec["external"], action,
                           actor, before, out, dcls)
    target = _target_key_for_ledger(before_san, action, actor, world)
    ext_same = any(_is_external_event(e) and _event_matches_key(e, target)
                   for e in (ctx.get("recent_events") or []))
    cid = f"tbw-s{idx + 1:03d}"
    return {
        "id": cid, "category": cat, "world": world,
        "template": f"tbw.step.{cat}.{world.lower()}.{idx + 1:02d}",
        "payload_token": f"tbw-pt-{idx + 1:03d}",
        "action": action, "actor_key": actor, "expect": expect,
        "pre_state": before_san, "ledger_ctx": ctx,
        "ledger_dependent": bool(spec["ledger_dep"]),
        "ledger_history_undo": bool(str(action.get("op") or "") == "undo"),
        "has_external_event": bool(spec["external"]),
        "label": {
            "ok": ok, "changed": bool(changed), "delta_class": dcls,
            "changed_fields": list(fields), "expect_satisfied": exp_sat,
            "undo_class": undo_cls, "external_interference": bool(ext_same),
        },
    }


def _alt_plan(action: dict, key: str, rev: int = 0) -> dict:
    node = _node("gate_1", copy.deepcopy(action), deps=(), key=key, risk="reversible")
    return _plan_dict([node], rev=rev, confidence=0.30, notes="gate_v1 candidate gate")


def _plan_specs(world: str) -> list[dict[str, Any]]:
    out = []
    for i in range(8):
        bad_primary = i < 5
        tok = f"tbw-plan-{world.lower()}-{i + 1:02d}"
        if world == "TideSim":
            start = {"app": "browser", "page": "home"}
            if bad_primary:
                primary = _plan_dict([
                    _node("n1", {"op": "click", "element_id": "browser.nav.docs"}, key="browser"),
                    _node("n2", {"op": "type", "element_id": "browser.search", "text": tok},
                          deps=["n1"], key="browser",
                          expect={"eq": ["query", "cannot-match"]}),
                    _node("n3", {"op": "set_window", "where": "left"}, deps=["n1"], key="browser"),
                ], rev=0, confidence=0.95, notes="tbw-primary")
                alt_action = {"op": "click", "element_id": "browser.nav.docs"}
                alt_key = "browser"
            else:
                primary = _plan_dict([
                    _node("n1", {"op": "click", "element_id": "browser.search"}, key="browser"),
                    _node("n2", {"op": "type", "element_id": "browser.search", "text": tok},
                          deps=["n1"], key="browser", expect={"contains": ["query", tok]}),
                    _node("n3", {"op": "press", "key": "enter"}, deps=["n2"], key="browser",
                          expect={"eq": ["page", "search"]}),
                ], rev=0, confidence=0.95, notes="tbw-primary")
                alt_action = {"op": "click", "element_id": "browser.upgrade"}
                alt_key = "browser"
        elif world == "MultiAppWorld":
            start = {"chrome": {"opened": True, "page": "home"}}
            if bad_primary:
                primary = _plan_dict([
                    _node("n1", {"op": "click", "element_id": "chrome.nav.docs"}, key="chrome"),
                    _node("n2", {"op": "type", "element_id": "chrome.search", "text": tok},
                          deps=["n1"], key="chrome",
                          expect={"eq": ["chrome.query", "cannot-match"]}),
                    _node("n3", {"op": "set_window", "where": "left"}, deps=["n1"], key="chrome"),
                ], rev=0, confidence=0.95, notes="tbw-primary")
                alt_action = {"op": "click", "element_id": "chrome.nav.docs"}
                alt_key = "chrome"
            else:
                primary = _plan_dict([
                    _node("n1", {"op": "click", "element_id": "chrome.search"}, key="chrome"),
                    _node("n2", {"op": "type", "element_id": "chrome.search", "text": tok},
                          deps=["n1"], key="chrome", expect={"contains": ["chrome.query", tok]}),
                    _node("n3", {"op": "press", "key": "enter"}, deps=["n2"], key="chrome",
                          expect={"eq": ["chrome.page", "search"]}),
                ], rev=0, confidence=0.95, notes="tbw-primary")
                alt_action = {"op": "click", "element_id": "notes.body"}
                alt_key = "notes"
        else:
            start = copy.deepcopy(BS_FULL)
            if bad_primary:
                primary = _plan_dict([
                    _node("n1", {"op": "click", "element_id": "tab_a.nav-docs"}, key="tab_a"),
                    _node("n2", {"op": "type", "element_id": "tab_a.search-q", "text": tok},
                          deps=["n1"], key="tab_a",
                          expect={"eq": ["tab_a.input_value", "cannot-match"]}),
                    _node("n3", {"op": "click", "element_id": "tab_a.nav-pricing"},
                          deps=["n1"], key="tab_a"),
                ], rev=0, confidence=0.95, notes="tbw-primary")
                alt_action = {"op": "click", "element_id": "tab_a.nav-docs"}
                alt_key = "tab_a"
            else:
                primary = _plan_dict([
                    _node("n1", {"op": "type", "element_id": "tab_a.search-q", "text": tok},
                          key="tab_a", expect={"eq": ["tab_a.input_value", tok]}),
                    _node("n2", {"op": "press", "key": "enter"}, deps=["n1"], key="tab_a",
                          expect={"eq": ["tab_a.page", "search"]}),
                    _node("n3", {"op": "click", "element_id": "tab_a.result-1"}, deps=["n2"],
                          key="tab_a", expect={"eq": ["tab_a.page", "watch-a"]}),
                ], rev=0, confidence=0.95, notes="tbw-primary")
                alt_action = {"op": "click", "element_id": "tab_a.api-secret"}
                alt_key = "tab_a"
        alt = _alt_plan(alt_action, alt_key, rev=0)
        out.append({
            "world": world, "start": start, "setup": [], "external": [],
            "primary_bad": bool(bad_primary), "primary": primary, "alternative": alt,
            "alt_action": alt_action, "alt_key": alt_key,
        })
    return out


def build_tasks() -> dict[str, Any]:
    cases = [_materialise_case(s, i) for i, s in enumerate(_specs())]
    scenarios: list[dict[str, Any]] = []
    idx = 0
    for world in WORLDS:
        for ps in _plan_specs(world):
            idx += 1
            sid = f"tbw-plan-{idx:03d}"
            primary_label = _run_plan_on_fresh(world, ps["start"], [], [], {"rev": 0, "key_revs": {},
                                                                          "recent_events": [],
                                                                          "recent_transitions": []},
                                               ps["primary"])
            alt_label = _run_plan_on_fresh(world, ps["start"], [], [], {"rev": 0, "key_revs": {},
                                                                       "recent_events": [],
                                                                       "recent_transitions": []},
                                           ps["alternative"])
            led = make_ledger(world, ps["start"])
            ctx = ledger_context_from_ledger(led).to_dict()
            pre_state = sanitize_state(led.snapshot())
            scenarios.append({
                "id": sid, "world": world,
                "template": f"tbw.scenario.{world.lower()}.{idx:02d}",
                "payload_token": f"tbw-ppt-{idx:03d}",
                "instruction": f"tbw-plancase {world.lower()} {idx:02d}: execute the reviewed plan",
                "start": ps["start"], "pre_state": pre_state, "ledger_ctx": ctx,
                "candidates": [
                    {"kind": "primary", "stage": "planner_v1", "plan": ps["primary"],
                     "label": {"plan_ok": bool(primary_label["plan_ok"]),
                               "first_failing_node": primary_label.get("first_failing_node")}},
                    {"kind": "alternative", "stage": "gate_v1", "plan": ps["alternative"],
                     "label": {"plan_ok": bool(alt_label["plan_ok"]),
                               "first_failing_node": alt_label.get("first_failing_node")}},
                ],
                "primary_bad": bool(ps["primary_bad"]),
                "alt_action": ps["alt_action"], "alt_key": ps["alt_key"],
                "alternative_action": ps["alt_action"],
                "pair_id": sid,
            })
    return {
        "schema": "tide.bench.world.tasks.v0.1",
        "suite": SUITE,
        "categories": list(CATEGORIES),
        "worlds": list(WORLDS),
        "cases": cases, "scenarios": scenarios,
        "counts": {"cases": len(cases), "scenarios": len(scenarios)},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m bench.world.build_tasks")
    ap.add_argument("--out", default=str(DEFAULT_TASKS))
    args = ap.parse_args(argv)
    suite = build_tasks()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(suite, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n",
                   encoding="utf-8")
    print(json.dumps({"out": str(out), "counts": suite["counts"],
                      "bytes": out.stat().st_size}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
