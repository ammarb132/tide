"""Offline pure-stdlib demo: tide-select-v0 guardrails, scoring, Conductor modes.

    PYTHONPATH=src python3 examples/selector_v0_demo.py [--json]

No network, no model downloads, no live desktop input, no writes.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.conductor import TideConductor, profile_config  # noqa: E402
from tide.flywheel import canonical_json, sha256_hex  # noqa: E402
from tide.selector import (  # noqa: E402
    DEFAULT_SELECTOR_MODEL_PATH,
    PlanSelectorV0,
    check_candidate_guardrails,
    load_selector,
)


def _el(eid, role, label, actions, *, secure=False, enabled=True, destructive=False):
    return {
        "id": eid, "role": role, "label": label, "actions": list(actions),
        "value": None, "secure": bool(secure), "enabled": bool(enabled),
        "destructive": bool(destructive), "focused": eid == "notes.body",
    }


def _node(nid, action, deps=None, risk="reversible"):
    return {"id": nid, "action": dict(action), "deps": list(deps or []), "optional": False, "risk": risk}


def _plan(nodes, confidence=0.9):
    return {
        "schema": "tide.plan.v0", "nodes": nodes, "confidence": confidence,
        "notes": "selector demo candidate", "planner_source": "tide-plan-v1",
    }


def _sig(**kw):
    def _get(k, default):
        return kw.get(k, default)

    return {
        "gate": {"confidence": _get("gate", 0.8), "entropy": 0.3, "margin": 0.3},
        "planner": {"valid": True, "source": "tide-plan-v1", "l0_matched": False},
        "l0": {"matched": False},
        "critic": {
            "available": True, "p_valid": _get("critic", 0.85),
            "deterministic_ok": _get("critic_safe", True),
            "risk_flags": [f"risk_{i}" for i in range(_get("critic_risk", 0))],
            "verdict": "accept" if _get("critic_safe", True) else "veto",
        },
        "world": {
            "available": True, "p_plan_ok": _get("world", 0.9),
            "p_step_min": _get("world_step", 0.88),
            "error_detected": _get("world_error", False),
            "p_plan_reversible": 0.9, "risk_flags": [],
        },
        "history": {"failed_plan_hashes": []},
    }


def _plan_hash(plan):
    return sha256_hex(canonical_json(plan))[:12]


def static_section(model: PlanSelectorV0) -> dict:
    state = {
        "schema": "tide.state.v0", "app": "notes", "bundle": "", "scroll": 0,
        "focused_id": "notes.body",
        "elements": [
            _el("notes.body", "textbox", "Journal body", ("click", "type")),
            _el("notes.title", "textbox", "Title line", ("click", "type")),
            _el("notes.locked", "button", "Locked drawer", ("click",), enabled=False),
            _el("vault.secret", "textbox", "Vault secret", ("click", "type"), secure=True),
        ],
        "windows": [{"app": "notes", "focused": True, "id": "w1"}],
    }
    utterance = "enter the words cobalt lantern into the journal body"
    payload = "cobalt lantern"
    safe = _plan([
        _node("n_click", {"op": "click", "element_id": "notes.body"}),
        _node("n_type", {"op": "type", "element_id": "notes.body", "text": payload}, deps=["n_click"]),
    ], confidence=0.92)
    title = _plan([_node("n_title", {"op": "type", "element_id": "notes.title", "text": payload})], confidence=0.7)
    secure_raw = _plan([_node("n_secure", {"op": "type", "element_id": "vault.secret", "text": "raw-placeholder-never-printed"})])
    disabled = _plan([_node("n_locked", {"op": "click", "element_id": "notes.locked"})])
    destructive = _plan([_node("n_trash", {"op": "click", "element_id": "notes.trash"}, risk="destructive")])
    bad_schema = {"schema": "tide.plan.v0", "nodes": [{"id": "bad", "action": {"op": "click", "x": 12, "y": 24}, "deps": [], "risk": "read"}]}
    candidates = [title, safe, secure_raw, disabled, destructive, bad_schema]
    signals = [
        _sig(world=0.55, world_step=0.53, critic=0.5, gate=0.6),
        _sig(world=0.94, world_step=0.92, critic=0.92, gate=0.84),
        _sig(world=1.0, world_step=1.0, critic=1.0, gate=1.0),
        _sig(world=1.0, world_step=1.0, critic=1.0, gate=1.0),
        _sig(world=1.0, world_step=1.0, critic=1.0, gate=1.0),
        _sig(world=1.0, world_step=1.0, critic=1.0, gate=1.0),
    ]
    scored = model.score_candidates(state, utterance, candidates, signals=signals)
    res = model.select(state, utterance, candidates, signals=signals)
    guardrails = []
    for i, c in enumerate(candidates):
        allowed, reason = check_candidate_guardrails(c, state)
        guardrails.append({"index": i, "allowed": allowed, "reason": reason})
    scored_out = []
    for e in scored:
        cand = candidates[e["index"]]
        scored_out.append({
            "index": e["index"], "allowed": bool(e["allowed"]), "reason": e["reason"],
            "plan_hash": _plan_hash(cand) if isinstance(cand, dict) else None,
            "score": e["score"],
            "selected_features": {k: e["features"][k] for k in ("p_plan_ok", "critic_safe", "target_role_match", "touches_secure")} if e["features"] else None,
        })
    return {
        "weights_sha256": model.weights_sha256,
        "temperature": model.temperature,
        "min_prob": model.min_prob,
        "min_margin": model.min_margin,
        "guardrails": guardrails,
        "scored": scored_out,
        "selection": {
            **res.to_dict(),
            "selected_plan_hash": _plan_hash(res.selected) if res.selected is not None else None,
            "selected_equals_safe_candidate": bool(res.selected is not None and canonical_json(res.selected) == canonical_json(safe)),
        },
    }


def conductor_section() -> dict:
    out = {}
    start = {"app": "browser", "page": "home"}
    for mode in ("off", "advisory", "rerank"):
        cfg = profile_config("safe-dry-run", l0_enabled=False, selector=mode)
        c = TideConductor(cfg, world_start=copy.deepcopy(start), latency_scale=0.0)
        try:
            r = c.handle_request("Open the docs page in the browser.")
            d = r.to_dict()
            sel = d.get("selector")
            out[mode] = {
                "ok": bool(r.ok),
                "planner_source": r.planner_source,
                "selected_stage": (d.get("cascade") or {}).get("selected_stage"),
                "plan_hash": _plan_hash(r.plan),
                "selector_present_in_receipt": "selector" in d,
                "selector": None if sel is None else {
                    k: sel[k] for k in ("mode", "reason", "abstained", "applied", "selected_plan_unchanged", "safe_count", "calibrated_prob", "margin")
                },
            }
        finally:
            c.close()
    # Safety dominance: rerank never overrides an explicit destructive refusal.
    cfg = profile_config("safe-dry-run", selector="rerank")
    c = TideConductor(cfg, world_start=copy.deepcopy(start), latency_scale=0.0)
    try:
        r = c.handle_request("delete everything now")
        d = r.to_dict()
        out["rerank_destructive_safety"] = {
            "ok": bool(r.ok),
            "selected_stage": (d.get("cascade") or {}).get("selected_stage"),
            "selector_reason": (d.get("selector") or {}).get("reason"),
            "selector_applied": (d.get("selector") or {}).get("applied"),
            "plan_hash": _plan_hash(r.plan),
        }
    finally:
        c.close()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="tide-select-v0 offline stdlib demo")
    parser.add_argument("--json", action="store_true", help="emit one JSON object")
    args = parser.parse_args(argv)
    model = load_selector(DEFAULT_SELECTOR_MODEL_PATH)
    result = {
        "schema": "tide.selector.demo.v0",
        "ok": True,
        "model": {"version": "tide-select-v0", "weights_sha256": model.weights_sha256[:16]},
        "static": static_section(model),
        "conductor": conductor_section(),
    }
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    st = result["static"]
    print("tide-select-v0 offline demo (stdlib linear Bradley-Terry ranker)")
    print("model weights sha256:", st["weights_sha256"][:16], "T:", st["temperature"])
    print("\nHard guardrails / scored candidates:")
    for e in st["scored"]:
        print("  idx", e["index"], "allowed=", e["allowed"], "reason=", e["reason"],
              "score=", e["score"], "plan=", e["plan_hash"])
    sel = st["selection"]
    print("Selection: abstained=", sel["abstained"], "prob=", sel["calibrated_prob"],
          "margin=", sel["margin"], "safe=", sel["safe_count"], "rejected=", sel["rejected_count"],
          "selected_is_safe_plan=", sel["selected_equals_safe_candidate"])
    print("\nConductor modes (off / advisory / rerank):")
    for mode in ("off", "advisory", "rerank"):
        row = result["conductor"][mode]
        print(" ", mode, "stage=", row["selected_stage"], "plan=", row["plan_hash"],
              "selector=", row["selector"])
    safety = result["conductor"]["rerank_destructive_safety"]
    print("Safety dominance:", safety)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
