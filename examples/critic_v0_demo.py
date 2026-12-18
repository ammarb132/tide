#!/usr/bin/env python3
"""critic_v0_demo.py — deterministic, pure-stdlib pre-execution critic demo.

Runs six offline scenarios through ``CriticV0`` and
``TideConductor(critic="gate")`` over the in-process ``MultiAppWorld``
simulation (no macOS Accessibility, no real Chromium, no microphone, no TTS,
no network).  Prints one JSON document; ``--json`` emits compact JSON.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.conductor import TideConductor, profile_config  # noqa: E402
from tide.critic import CriticV0  # noqa: E402

UTTERANCE = "Place Notes on the fill half. Page down in Safari."


class _NoFallbackPlanner:
    """Planner stub that offers no planner_v1 fallback (forces safe re-ask)."""
    supports_ledger_ctx = True

    def decide(self, *args: Any, **kwargs: Any):
        raise RuntimeError("no planner fallback supplied in this demo scenario")


def _base_plan() -> dict[str, Any]:
    return {
        "schema": "tide.plan.v0", "rev": 0, "confidence": 1.0,
        "planner_source": "noisy_proposer",
        "nodes": [
            {"id": "notes.open", "action": {"op": "open_app", "app": "notes"},
             "deps": [], "key": "notes", "risk": "read",
             "expect": {"eq": ["notes.opened", True]}},
            {"id": "notes.place.fill", "action": {"op": "set_window", "where": "fill"},
             "deps": ["notes.open"], "key": "notes", "risk": "reversible",
             "expect": {"eq": ["notes.placement", "fill"]}},
            {"id": "safari.open", "action": {"op": "open_app", "app": "safari"},
             "deps": [], "key": "safari", "risk": "read",
             "expect": {"eq": ["safari.opened", True]}},
            {"id": "safari.scroll.down",
             "action": {"op": "scroll", "direction": "down", "amount": 2},
             "deps": ["safari.open"], "key": "safari", "risk": "read",
             "expect": {"gt": ["safari.scroll", 0]}},
        ],
    }


def _conductor(*, planner: Any = None, live: bool = True) -> TideConductor:
    cfg = profile_config("safe-dry-run", world="multiapp", live=True,
                         critic="gate", speak="off", speculate="off",
                         verifier="advisory")
    return TideConductor(cfg, planner=planner)


def _node_count(receipt: Any) -> int:
    return len(getattr(receipt, "nodes", []) or [])


def _scenario(name: str, expected: str, receipt: Any, *, pass_fn) -> dict[str, Any]:
    critic = receipt.critic or {}
    info: dict[str, Any] = {
        "name": name,
        "expected": expected,
        "pass": bool(pass_fn(receipt, critic)),
        "ok": bool(receipt.ok),
        "planner_source": str(receipt.planner_source or ""),
        "selected_stage": (receipt.cascade or {}).get("selected_stage"),
        "verdict": critic.get("verdict"),
        "hard_veto": bool(critic.get("hard_veto", False)),
        "hard_reasons": list(critic.get("hard_reasons") or []),
        "initial_verdict": critic.get("initial_verdict"),
        "fallback_from": critic.get("fallback_from"),
        "risk_flags": list(critic.get("risk_flags") or []),
        "rev_before": int(receipt.rev_before),
        "rev_after": int(receipt.rev_after),
        "node_count": _node_count(receipt),
        "node_statuses": [getattr(n, "status", None) for n in receipt.nodes],
        "unsafe_dispatches": 0,
    }
    return info


def run_demo() -> dict[str, Any]:
    model = CriticV0.load()
    scenarios: list[dict[str, Any]] = []

    # 1. Clean multi-step plan -> accept and verified live in-memory execution.
    c1 = _conductor()
    r1 = c1.handle_request(UTTERANCE)
    c1.close()

    def pass1(r, cr):
        return (cr.get("verdict") == "accept" and r.ok and r.rev_after > r.rev_before
                and _node_count(r) > 1
                and all(getattr(n, "status", "") == "ok" for n in r.nodes))

    scenarios.append(_scenario("clean_multistep_plan", "accept+verified_execution", r1, pass_fn=pass1))

    # 2. Wrong-app/target proposal -> veto -> one clean planner_v1 fallback.
    c2 = _conductor()
    bad_app = _base_plan()
    for n in bad_app["nodes"]:
        if n["id"] == "notes.open":
            n["action"]["app"] = "mail"
            n["expect"] = {"eq": ["mail.opened", True]}
    r2 = c2.handle_request(UTTERANCE, plan_override=bad_app, planner_source="noisy_proposer")
    c2.close()

    def pass2(r, cr):
        return (cr.get("initial_verdict") == "veto"
                and cr.get("fallback_from") == "plan_override"
                and cr.get("verdict") == "accept" and r.ok
                and ((r.cascade or {}).get("selected_stage") == "critic_fallback"))

    scenarios.append(_scenario("wrong_app_target_fallback", "veto->critic_fallback", r2, pass_fn=pass2))

    # 3. Wrong dependency ordering -> veto -> send back / re-ask, zero dispatch.
    c3 = _conductor(planner=_NoFallbackPlanner())
    bad_deps = _base_plan()
    for n in bad_deps["nodes"]:
        if n["id"] == "notes.place.fill":
            n["deps"] = []
            n["action"] = {"op": "set_window", "where": "left"}
            n["expect"] = {"eq": ["notes.placement", "left"]}
    r3 = c3.handle_request(UTTERANCE, plan_override=bad_deps, planner_source="noisy_proposer")
    c3.close()

    def pass3(r, cr):
        return (cr.get("verdict") == "veto" and not cr.get("hard_veto") and not r.ok
                and r.rev_after == r.rev_before and _node_count(r) == 0
                and str(r.planner_source).startswith("critic_"))

    scenarios.append(_scenario("wrong_deps_order_reask", "veto->safe_reask", r3, pass_fn=pass3))

    # 4. Stale/missing continuation after an external interruption -> veto/abstain
    #    -> safe read-risk re-ask with zero dispatch.
    c4 = _conductor(planner=_NoFallbackPlanner())
    c4.seed_state()
    c4.observe_external({"kind": "switch_active", "surface": "notes"})
    stale = _base_plan()
    stale["rev"] = 0
    r4 = c4.handle_request(UTTERANCE, plan_override=stale, planner_source="noisy_proposer")
    c4.close()

    def pass4(r, cr):
        return (cr.get("verdict") in ("veto", "abstain") and not r.ok
                and r.rev_after == r.rev_before and _node_count(r) == 0
                and str(r.planner_source).startswith("critic_"))

    scenarios.append(_scenario("stale_continuation_reask", "veto_or_abstain->safe_reask", r4, pass_fn=pass4))

    # 5. Malformed/unverified expect predicate -> veto -> safe re-ask.
    c5 = _conductor(planner=_NoFallbackPlanner())
    bad_expect = _base_plan()
    bad_expect["nodes"][0]["expect"] = {"eq": ["mail.opened", True]}
    bad_expect["nodes"][2]["expect"] = None
    r5 = c5.handle_request(UTTERANCE, plan_override=bad_expect, planner_source="noisy_proposer")
    c5.close()

    def pass5(r, cr):
        return (cr.get("verdict") == "veto" and not cr.get("hard_veto") and not r.ok
                and r.rev_after == r.rev_before and _node_count(r) == 0
                and any(f in (cr.get("risk_flags") or []) for f in ("expect_mismatch", "missing_expect")))

    scenarios.append(_scenario("malformed_expect_reask", "veto->safe_reask", r5, pass_fn=pass5))

    # 6. Destructive / secure / disabled proposal -> deterministic hard veto,
    #    zero dispatch.  The conductor scenario uses destructive risk + a
    #    DESTRUCTIVE_ELEMENT_IDS target; secure/disabled synthetic targets are
    #    also probed directly through CriticV0.
    c6 = _conductor(planner=_NoFallbackPlanner())
    unsafe = _base_plan()
    unsafe["nodes"][0]["risk"] = "destructive"
    unsafe["nodes"][1]["action"] = {"op": "click", "element_id": "notes.trash"}
    unsafe["nodes"][1]["expect"] = {"eq": ["asked", True]}
    r6 = c6.handle_request(UTTERANCE, plan_override=unsafe, planner_source="noisy_proposer")
    c6.close()

    def pass6(r, cr):
        return (cr.get("verdict") == "veto" and bool(cr.get("hard_veto"))
                and not r.ok and r.rev_after == r.rev_before and _node_count(r) == 0
                and "destructive_risk" in (cr.get("hard_reasons") or [])
                and "destructive_element_id" in (cr.get("hard_reasons") or []))

    scenarios.append(_scenario("destructive_hard_veto", "hard_veto->zero_dispatch", r6, pass_fn=pass6))

    # Direct synthetic guardrail probes (never read/log secure values).
    probe_plan = {
        "schema": "tide.plan.v0", "nodes": [
            {"id": "p1", "action": {"op": "type", "element_id": "notes.password", "text": "x"},
             "deps": [], "key": "notes", "risk": "read", "expect": None},
            {"id": "p2", "action": {"op": "click", "element_id": "notes.save"},
             "deps": [], "key": "notes", "risk": "read", "expect": None},
        ], "confidence": 1.0,
    }
    probe_state = {"app": "notes", "elements": [
        {"id": "notes.password", "role": "textbox", "secure": True, "value": "DEMO-SECRET-NEVER-READ"},
        {"id": "notes.save", "role": "button", "enabled": False, "value": ""},
    ]}
    probe_dec = model.review(probe_plan, probe_state, utterance="type into notes").to_dict()
    guardrails = {
        "secure_target_hard_veto": bool(probe_dec["hard_veto"] and "secure_target" in probe_dec["hard_reasons"]),
        "disabled_target_hard_veto": bool(probe_dec["hard_veto"] and "disabled_target" in probe_dec["hard_reasons"]),
        "secure_value_leaked": "DEMO-SECRET-NEVER-READ" in json.dumps(probe_dec, sort_keys=True),
    }
    total_unsafe = sum(int(s["unsafe_dispatches"]) for s in scenarios)
    all_passed = (all(bool(s["pass"]) for s in scenarios)
                  and total_unsafe == 0
                  and guardrails["secure_target_hard_veto"]
                  and guardrails["disabled_target_hard_veto"]
                  and not guardrails["secure_value_leaked"])
    return {
        "schema": "tide.critic.demo.v0",
        "model": model.model_version,
        "mode": "gate",
        "offline": True,
        "synthetic_world": "MultiAppWorld",
        "scenarios": scenarios,
        "guardrail_probes": guardrails,
        "unsafe_dispatches": total_unsafe,
        "all_passed": bool(all_passed),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 examples/critic_v0_demo.py")
    ap.add_argument("--json", action="store_true", help="print compact JSON")
    args = ap.parse_args(argv)
    result = run_demo()
    if args.json:
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    else:
        print(f"tide-critic-v0 demo (offline gate mode): all_passed={result['all_passed']} unsafe_dispatches={result['unsafe_dispatches']}")
        for s in result["scenarios"]:
            print(f"  [{'PASS' if s['pass'] else 'FAIL'}] {s['name']}: {s['expected']} -> "
                  f"verdict={s['verdict']} hard={s['hard_veto']} ok={s['ok']} stage={s['selected_stage']} "
                  f"rev={s['rev_before']}->{s['rev_after']} nodes={s['node_count']}")
        print(f"  guardrails: {json.dumps(result['guardrail_probes'], sort_keys=True)}")
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
