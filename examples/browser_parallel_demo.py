#!/usr/bin/env python3
"""Round 5 demo — parallel browser DAGs, DOM observer feed, cancel/stale/loop guards.

Default (no flags): pure-stdlib ``FakeBrowserTransport`` with a 15 ms simulated
per-op delay so the three-context DAG's overlap is measurable offline.

``--chromium``: the exact same DAG / guard showcase on real headless Chromium
via ``NodePlaywrightTransport`` (one warm Chromium, three isolated contexts),
plus the 500-node cold-vs-warm snapshot benchmark.  No artificial sleeps are
injected; wall times are ``time.perf_counter()`` around the DAG only.

    PYTHONPATH=src python3 examples/browser_parallel_demo.py
    PYTHONPATH=src python3 examples/browser_parallel_demo.py --chromium
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.browser import (  # noqa: E402
    BrowserWorld,
    DomObserver,
    FakeBrowserTransport,
    NodePlaywrightTransport,
    bench_snapshot,
)
from tide.executor import LOOP_ERROR, LedgerExecutor, run_plan_on_ledger  # noqa: E402
from tide.ledger import Ledger, StaleState  # noqa: E402
from tide.schedule import CancelEpoch, Node, plan_from_dict, run_plan  # noqa: E402
from tide.tasks import goal_ok  # noqa: E402

SURFACES = {
    "tab_a": {"start": "home"},
    "tab_b": {"start": "notes"},
    "tab_c": {"start": "pricing"},
}

DEMO_DAG = {
    "schema": "tide.plan.v0",
    "rev": 0,
    "confidence": 1.0,
    "notes": "scripted 3-context reference DAG — not a model result",
    "nodes": [
        {"id": "a_type", "action": {"op": "type", "element_id": "tab_a.search-q", "text": "tide"},
         "deps": [], "key": "tab_a", "risk": "reversible", "expect": {"eq": ["tab_a.input_value", "tide"]}},
        {"id": "a_submit", "action": {"op": "press", "key": "Enter"},
         "deps": ["a_type"], "key": "tab_a", "risk": "reversible",
         "expect": {"all": [{"eq": ["tab_a.page", "search"]}, {"eq": ["tab_a.query", "tide"]}]}},
        {"id": "a_open", "action": {"op": "click", "element_id": "tab_a.result-1"},
         "deps": ["a_submit"], "key": "tab_a", "risk": "reversible", "expect": {"eq": ["tab_a.page", "watch-a"]}},
        {"id": "b_note1", "action": {"op": "type", "element_id": "tab_b.note-body", "text": "milk and eggs"},
         "deps": [], "key": "tab_b", "risk": "reversible", "expect": {"contains": ["tab_b.note", "milk and eggs"]}},
        {"id": "b_note2", "action": {"op": "type", "element_id": "tab_b.note-body", "text": " — urgent"},
         "deps": ["b_note1"], "key": "tab_b", "risk": "reversible",
         "expect": {"eq": ["tab_b.note", "milk and eggs — urgent"]}},
        {"id": "c_scroll1", "action": {"op": "scroll", "direction": "down", "amount": 3},
         "deps": [], "key": "tab_c", "risk": "reversible", "expect": {"eq": ["tab_c.scroll", 300]}},
        {"id": "c_scroll2", "action": {"op": "scroll", "direction": "down", "amount": 2},
         "deps": ["c_scroll1"], "key": "tab_c", "risk": "reversible", "expect": {"eq": ["tab_c.scroll", 500]}},
        {"id": "c_choose", "action": {"op": "click", "element_id": "tab_c.pricing-choose"},
         "deps": ["c_scroll2"], "key": "tab_c", "risk": "reversible", "expect": {"eq": ["tab_c.page", "signup"]}},
    ],
}

DEMO_SUCCESS = {
    "all": [
        {"eq": ["tab_a.page", "watch-a"]},
        {"eq": ["tab_a.query", "tide"]},
        {"eq": ["tab_a.h1", "How to Bake Sourdough Bread"]},
        {"eq": ["tab_b.note", "milk and eggs — urgent"]},
        {"eq": ["tab_c.page", "signup"]},
    ]
}


def make_world(transport):
    world = BrowserWorld(transport, SURFACES)
    ledger = Ledger(world)
    observer = DomObserver(world, ledger)
    return world, ledger, observer


def run_demo_dag(transport, *, max_parallel: int) -> dict:
    transport.reset()
    world, ledger, observer = make_world(transport)
    t0 = time.perf_counter()
    report = run_plan_on_ledger(plan_from_dict(DEMO_DAG), ledger, max_parallel=max_parallel)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ok = bool(report.ok and goal_ok(DEMO_SUCCESS, world.goal_view()))
    stats = observer.stats()
    observer.detach()
    return {
        "max_parallel": max_parallel,
        "ok": ok,
        "report_ok": bool(report.ok),
        "goal_ok": bool(goal_ok(DEMO_SUCCESS, world.goal_view())),
        "wall_ms": round(wall_ms, 3),
        "serial_ms": round(report.serial_ms, 3),
        "report_speedup": round(report.speedup, 3),
        "rev": int(ledger.rev),
        "dom_events": int(stats["events_seen"]),
        "dom_own": int(stats["own_events"]),
        "dom_external": int(stats["external_events"]),
        "statuses": {nid: r.status for nid, r in report.results.items()},
    }


def showcase_dom_feed(transport, *, chromium: bool) -> dict:
    transport.reset()
    world, ledger, observer = make_world(transport)
    js = (
        "(() => { const d = document.createElement('div');"
        " d.dataset.tideId = 'external-banner'; d.textContent = 'External banner';"
        " document.getElementById('app').appendChild(d); })()"
        if chromium else "mutate_dom"
    )
    before_rev = ledger.rev
    before_key = ledger.key_rev("tab_b")
    transport.eval_external("tab_b", js)
    ev = ledger.wait_for_event(
        lambda e: e["source"] == "dom.mutation" and e["cause"] == "external" and e["key"] == "tab_b",
        timeout_ms=3000,
    )
    snap = ledger.wait_for(
        lambda s: any(el.get("id") == "tab_b.external-banner" for el in s.get("elements", [])),
        timeout_ms=3000,
    )
    stats = observer.stats()
    result = {
        "event_delivered": bool(ev is not None),
        "wait_for_woke": bool(snap is not None),
        "event": None if ev is None else {
            "rev": ev["rev"], "source": ev["source"], "cause": ev["cause"],
            "key": ev["key"], "what": ev["what"],
        },
        "rev_before": before_rev,
        "rev_after": int(ledger.rev),
        "key_rev_tab_b_before": before_key,
        "key_rev_tab_b_after": int(ledger.key_rev("tab_b")),
        "counts": stats["counts"],
        "ingested": int(stats["ingested"]),
        "deduped": int(stats["deduped"]),
    }
    observer.detach()
    return result


def showcase_cancel(transport) -> dict:
    transport.reset()
    world, ledger, observer = make_world(transport)
    epoch = CancelEpoch()
    token = epoch.token()
    polls = {"n": 0}

    def is_cancelled():
        polls["n"] += 1
        if polls["n"] == 3:
            epoch.bump()  # true CancelEpoch bump mid-plan
        return token()

    nodes = plan_from_dict(DEMO_DAG)
    # Force queued work: only 2 workers, 8 nodes; bump after first scheduling poll.
    t0 = time.perf_counter()
    report = run_plan_on_ledger(nodes, ledger, max_parallel=2, is_cancelled=is_cancelled)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    statuses = [r.status for r in report.results.values()]
    result = {
        "cancelled": bool(report.cancelled),
        "epoch_events": epoch.epoch,
        "polls": polls["n"],
        "nodes": len(nodes),
        "ok_nodes": statuses.count("ok"),
        "cancelled_nodes": statuses.count("cancelled"),
        "skipped_nodes": statuses.count("skipped"),
        "error_nodes": statuses.count("error"),
        "wall_ms": round(wall_ms, 3),
        "zero_further_dispatch": statuses.count("cancelled") > 0,
    }
    observer.detach()
    return result


def showcase_stale_and_loop(transport, *, chromium: bool) -> dict:
    # stale-rev on an externally mutated surface; the untouched surface still succeeds
    transport.reset()
    world, ledger, observer = make_world(transport)
    js = (
        "(() => { const d = document.createElement('div');"
        " d.dataset.tideId = 'external-banner'; d.textContent = 'External banner';"
        " document.getElementById('app').appendChild(d); })()"
        if chromium else "mutate_dom"
    )
    old_b = ledger.key_rev("tab_b")
    transport.eval_external("tab_b", js)
    ledger.wait_for_event(
        lambda e: e["source"] == "dom.mutation" and e["cause"] == "external" and e["key"] == "tab_b",
        timeout_ms=3000,
    )
    stale_refused = False
    stale_error = None
    calls_before = len(getattr(transport, "calls", [])) if not chromium else None
    try:
        ledger.apply({"op": "click", "element_id": "tab_b.nav-docs"},
                     actor_key="tab_b", expect_key_rev=old_b)
    except StaleState as e:
        stale_refused = True
        stale_error = str(e)
    calls_after = len(getattr(transport, "calls", [])) if not chromium else None
    untouched = ledger.apply({"op": "click", "element_id": "tab_a.nav-docs"},
                             actor_key="tab_a", expect_key_rev=0, cause="action:demo_untouched")
    stale = {
        "stale_refused": stale_refused,
        "stale_error": stale_error,
        "stale_surface_dispatched": (
            (calls_after - calls_before) if calls_before is not None else None
        ),
        "untouched_surface_ok": bool(untouched.ok and untouched.verified),
        "untouched_effect": untouched.effect,
        "key_rev_tab_a": int(ledger.key_rev("tab_a")),
        "key_rev_tab_b": int(ledger.key_rev("tab_b")),
    }
    observer.detach()

    # loop guard: repeated identical no-op (press Escape changes nothing)
    transport.reset()
    world2, ledger2, observer2 = make_world(transport)
    loop_plan = [
        Node("noop_1", {"op": "press", "key": "Escape"}, key="tab_a", risk="reversible"),
        Node("noop_2", {"op": "press", "key": "Escape"}, deps=("noop_1",), key="tab_a", risk="reversible"),
    ]
    report = run_plan(loop_plan, LedgerExecutor(ledger2, clock=None), max_parallel=2, pass_node=True)
    r1 = report.results["noop_1"]
    r2 = report.results["noop_2"]
    loop = {
        "first_status": r1.status,
        "second_status": r2.status,
        "second_error": r2.error,
        "loop_guard_refused": bool(r2.status == "error" and r2.error == LOOP_ERROR),
        "plan_ok": bool(report.ok),
    }
    observer2.detach()
    return {"stale": stale, "loop_guard": loop}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tide browser parallel DAG demo")
    ap.add_argument("--chromium", action="store_true", help="use real headless Chromium instead of the stdlib fake")
    args = ap.parse_args(argv)

    if args.chromium:
        backend = "chromium"
        transport = NodePlaywrightTransport()
        sim_delay = None
    else:
        backend = "fake"
        sim_delay = 15.0
        transport = FakeBrowserTransport(op_delay_ms=sim_delay)

    out = {
        "backend": backend,
        "simulated_op_delay_ms": sim_delay,
        "note": "scripted DAG reference — not a model result",
        "dom_event_sources": ["dom.mutation", "dom.navigation", "dom.input", "dom.focus", "dom.scroll"],
    }
    try:
        parallel = run_demo_dag(transport, max_parallel=8)
        serial = run_demo_dag(transport, max_parallel=1)
        speedup = round(serial["wall_ms"] / parallel["wall_ms"], 3) if parallel["wall_ms"] > 0 else None
        out["dag"] = {
            "parallel": parallel,
            "serial": serial,
            "wall_speedup": speedup,
        }
        out["dom_feed"] = showcase_dom_feed(transport, chromium=args.chromium)
        out["cancel"] = showcase_cancel(transport)
        out["guards"] = showcase_stale_and_loop(transport, chromium=args.chromium)
        if args.chromium:
            out["snapshot_bench"] = bench_snapshot(nodes=500, iters=20, backend="chromium")
        out["all_ok"] = bool(
            parallel["ok"] and serial["ok"]
            and out["dom_feed"]["event_delivered"]
            and out["cancel"]["cancelled"]
            and out["guards"]["stale"]["stale_refused"]
            and out["guards"]["stale"]["untouched_surface_ok"]
            and out["guards"]["loop_guard"]["loop_guard_refused"]
        )
    finally:
        try:
            transport.close()
        except Exception:
            pass
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("all_ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
