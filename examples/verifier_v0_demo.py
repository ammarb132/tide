"""Offline pure-stdlib demo for ``tide-verifier-v0``.

    PYTHONPATH=src python3 examples/verifier_v0_demo.py

Demonstrates expected-diff verification in deterministic worlds:
1. clean multi-step transition with LedgerExecutor(verifier=..., advisory);
2. wrong-target / silent wrong-text caught where digest-only passes;
3. external-only stale change rejected vs a benign unrelated-surface event;
4. LiveSession additive receipts and dry-run safety (never verified).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.drift_engine import DriftEngine
from tide.executor import LedgerExecutor
from tide.ledger import Ledger
from tide.live import LiveSession
from tide.schedule import Node, run_plan
from tide.verifier import (
    DEFAULT_WEIGHTS,
    DeterministicVerifierBaseline,
    VerifierV0,
)
from tide.world import MultiAppWorld


def _start() -> dict:
    return {
        "chrome": {"opened": True, "page": "home", "focused_id": None},
        "notes": {"opened": True, "note": "", "focused_id": None},
        "calendar": {"opened": True, "event_title": "", "focused_id": None},
        "active_app": "chrome",
    }


def _transition_summary(decision) -> dict:
    d = decision.to_dict()
    return {
        "verdict": d["verdict"], "probability": d["probability"],
        "abstained": d["abstained"], "reason": d["reason"],
    }


def main() -> int:
    model = VerifierV0.load(DEFAULT_WEIGHTS)
    digest = DeterministicVerifierBaseline("digest")
    out: dict = {"model": "tide-verifier-v0", "worlds": ["MultiAppWorld"], "steps": {}}

    # 1. Clean multi-step transition through Ledger(MultiAppWorld) + advisory executor.
    world = MultiAppWorld(_start(), latency_scale=0.0)
    ledger = Ledger(world)
    plan = [
        Node("open_notes", {"op": "open_app", "app": "notes"}, key="notes",
             expect={"eq": ["active_app", "notes"]}),
        Node("type_note", {"op": "type", "text": "round nine verified note",
                           "element_id": "notes.body"},
             deps=("open_notes",), key="notes",
             expect={"contains": ["notes.note", "round nine verified note"]}),
    ]
    report = run_plan(
        plan,
        LedgerExecutor(ledger, verifier=model, verifier_mode="advisory"),
        pass_node=True,
    )
    assert report.ok
    for node_id in ("open_notes", "type_note"):
        result = report.results[node_id]
        assert result.ok and result.verified and result.verifier is not None
        assert result.verifier["verdict"] == "verified"
    out["steps"]["clean_multistep"] = {
        "ok": report.ok,
        "verified": True,
        "verdicts": {nid: report.results[nid].verifier["verdict"] for nid in ("open_notes", "type_note")},
        "probabilities": {nid: report.results[nid].verifier["probability"] for nid in ("open_notes", "type_note")},
        "note": world.snapshot().element("notes.body").value,
    }

    # 2. Wrong-target and wrong-text transitions: digest-only says verified,
    #    the expected-diff verifier rejects.
    wrong_cases = {}
    for label, intended, actual, start in (
        (
            "wrong_target_page",
            {"op": "click", "element_id": "chrome.nav.docs"},
            {"op": "click", "element_id": "chrome.nav.pricing"},
            _start(),
        ),
        (
            "silent_wrong_text",
            {"op": "type", "element_id": "notes.body", "text": "expected payload"},
            {"op": "type", "element_id": "notes.body", "text": "wrong-" + "expected payload"[::-1]},
            {**_start(), "active_app": "notes"},
        ),
    ):
        w = MultiAppWorld(start, latency_scale=0.0)
        led = Ledger(w)
        before = led.snapshot()
        rev = led.rev
        actor = "chrome" if "chrome" in intended["element_id"] else "notes"
        action_out = led.apply(actual, actor_key=actor, cause=f"action:demo:{label}")
        after = led.snapshot()
        events = led.events(rev)
        delta = led.delta(rev)
        keys = dict(
            actual_delta=delta, outcome=action_out, events=events,
            actor_key=actor, before_rev=rev, after_rev=led.rev,
            goal_view=w.goal_view(),
        )
        d_digest = digest.verify(before, after, intended, **keys)
        d_model = model.verify(before, after, intended, **keys)
        assert d_digest.verdict == "verified"
        assert d_model.verdict == "failed" and not d_model.abstained
        wrong_cases[label] = {
            "digest_only": d_digest.verdict,
            "verifier_v0": d_model.verdict,
            "probability": round(d_model.probability, 6),
            "reason": d_model.reason,
        }
    out["steps"]["wrong_target_and_wrong_text"] = wrong_cases

    # 3a. Benign unrelated-surface external event while surface A succeeds.
    w = MultiAppWorld({**_start(), "safari": {"opened": True}}, latency_scale=0.0)
    led = Ledger(w)
    before = led.snapshot()
    rev = led.rev
    led.ingest_event(
        "os", "notes", "unrelated background edit", cause="external", key="notes",
        mutator=lambda ww: ww._apps["notes"].__setitem__("note", "background"),
    )
    out_action = led.apply({"op": "click", "element_id": "chrome.nav.docs"}, actor_key="chrome",
                           cause="action:demo:benign")
    after = led.snapshot()
    benign_decision = model.verify(
        before, after, {"op": "click", "element_id": "chrome.nav.docs"},
        actual_delta=led.delta(rev), outcome=out_action, events=led.events(rev),
        actor_key="chrome", before_rev=rev, after_rev=led.rev, goal_view=w.goal_view(),
    )
    assert benign_decision.verdict == "verified", benign_decision.to_dict()

    # 3b. External-only stale change with zero action:* event for our no-op action.
    w = MultiAppWorld(_start(), latency_scale=0.0)
    led = Ledger(w)
    before = led.snapshot()
    rev = led.rev
    noop_out = led.apply({"op": "open_app", "app": "chrome"}, actor_key="chrome",
                         cause="action:demo:stale")
    led.ingest_event(
        "os", "chrome", "external stale activation", cause="external", key="chrome",
        mutator=lambda ww: setattr(ww, "active_app", "notes"),
    )
    after = led.snapshot()
    keys = dict(
        actual_delta=led.delta(rev), outcome=noop_out, events=led.events(rev),
        actor_key="chrome", before_rev=rev, after_rev=led.rev, goal_view=w.goal_view(),
    )
    stale_digest = digest.verify(before, after, {"op": "open_app", "app": "chrome"}, **keys)
    stale_model = model.verify(before, after, {"op": "open_app", "app": "chrome"}, **keys)
    assert stale_digest.verdict == "verified"
    assert stale_model.verdict == "failed" and not stale_model.abstained
    out["steps"]["external_events"] = {
        "benign_other_surface": _transition_summary(benign_decision),
        "stale_external_only": {
            "digest_only": stale_digest.verdict,
            "verifier_v0": _transition_summary(stale_model),
        },
    }

    # 4a. Additive live receipts through a deterministic transport double.
    start = _start()
    live_world = MultiAppWorld(start, latency_scale=0.0)
    live_ledger = Ledger()
    live_ledger.ingest_snapshot(live_world.snapshot().to_dict(), source="baseline",
                                what="baseline", cause="external")

    class _DemoLiveEngine:
        live = True
        last_after_state = None
        last_mapped = None

        def __init__(self, world_obj):
            self.world = world_obj

        def execute(self, action, expect=None, settle_ms=0.0):
            out = self.world.apply_now(action)
            self.last_after_state = self.world.snapshot().to_dict()
            return out

    live_session = LiveSession(
        ledger=live_ledger, engine=_DemoLiveEngine(live_world), live=True,
        verifier=model, verifier_mode="advisory",
    )
    live_receipt = live_session.handle_request("open notes")
    assert live_receipt.ok and live_receipt.verifier is not None
    assert live_receipt.nodes[0].verifier["verdict"] == "verified"
    assert live_receipt.verifier["scored_nodes"] == 1
    assert live_receipt.verifier["verified_count"] == 1
    out["steps"]["live_receipts"] = {
        "live_node_verifier": live_receipt.nodes[0].verifier["verdict"],
        "live_turn_summary": live_receipt.verifier,
        "status": live_session.status()["verifier"],
    }

    # 4b. Dry-run safety with the real DriftEngine dry-run mapper: zero input,
    #     node verified=false, no node-level verifier decision, scored_nodes=0.
    dry_world = MultiAppWorld({}, latency_scale=0.0)
    dry_snap = dry_world.snapshot().to_dict()
    dry_ledger = Ledger()
    dry_ledger.ingest_snapshot(dry_snap, source="sim", what="baseline", cause="external")
    dry_engine = DriftEngine(live=False, state_fn=dry_ledger.snapshot)
    dry_session = LiveSession(
        ledger=dry_ledger, engine=dry_engine, live=False,
        verifier=model, verifier_mode="advisory",
    )
    dry_receipt = dry_session.handle_request("open notes")
    assert dry_receipt.mode == "dry-run"
    assert all((not n.verified) for n in dry_receipt.nodes)
    assert all((n.status == "dry_run" for n in dry_receipt.nodes))
    assert all((n.verifier is None for n in dry_receipt.nodes))
    assert dry_receipt.verifier is not None
    assert dry_receipt.verifier["scored_nodes"] == 0
    out["steps"]["dry_run_safety"] = {
        "mode": dry_receipt.mode,
        "node_status": dry_receipt.nodes[0].status,
        "node_verified": dry_receipt.nodes[0].verified,
        "node_verifier_present": dry_receipt.nodes[0].verifier is not None,
        "turn_verifier": dry_receipt.verifier,
    }
    # strict mode on dry-run is also non-verifying
    dry_strict_session = LiveSession(
        ledger=dry_ledger, engine=DriftEngine(live=False, state_fn=dry_ledger.snapshot),
        live=False, verifier=model, verifier_mode="strict",
    )
    dry_strict = dry_strict_session.handle_request("open notes")
    assert all((not n.verified) for n in dry_strict.nodes)
    assert dry_strict.verifier["scored_nodes"] == 0
    out["steps"]["dry_run_safety"]["strict_verified"] = any(n.verified for n in dry_strict.nodes)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
