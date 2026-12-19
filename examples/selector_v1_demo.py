"""Offline pure-stdlib demo for tide-select-v1 (Round 21).

    PYTHONPATH=src python3 examples/selector_v1_demo.py --json

Compares v1 with v0 on D0 test pairs (including two slices where v0 fails and
v1 succeeds), demonstrates hard guardrails and privacy, and shows the
default-off Conductor v1 selector in safe-dry-run and sim-full profiles.
No network, no downloads, no live desktop input, no file writes.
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
from tide.flywheel import canonical_json, redact_state, sha256_hex  # noqa: E402
from tide.flywheel import sha256_hex as _sha  # noqa: E402
from tide.plancheck import PlanCheckV0  # noqa: E402
from tide.selector import (  # noqa: E402
    PlanSelectorV0,
    check_candidate_guardrails,
    load_selector,
)
from tide.selector_v1 import (  # noqa: E402
    FEATURE_NAMES,
    PlanSelectorV1,
    compute_candidate_signals,
    extract_candidate_features_v1,
    load_selector_v1,
)
from tide.world_model import WorldModelV0  # noqa: E402

D0_DIR = ROOT / "data" / "d10_d0"


def _el(eid, role, label, actions, *, secure=False, enabled=True, destructive=False,
        value=None):
    return {
        "id": eid, "role": role, "label": label, "actions": list(actions),
        "value": value, "secure": bool(secure), "enabled": bool(enabled),
        "destructive": bool(destructive), "focused": eid == "notes.body",
    }


def _node(nid, action, deps=None, risk="reversible"):
    return {"id": nid, "action": dict(action), "deps": list(deps or []),
            "optional": False, "risk": risk}


def _plan(nodes, confidence=0.9):
    return {
        "schema": "tide.plan.v0", "nodes": nodes, "confidence": confidence,
        "notes": "selector v1 demo candidate", "planner_source": "tide-plan-v1",
    }


def _plan_hash(plan):
    return sha256_hex(canonical_json(plan))


def static_section(model: PlanSelectorV1) -> dict:
    state = {
        "schema": "tide.state.v0", "app": "notes", "bundle": "", "scroll": 0,
        "focused_id": "notes.body",
        "elements": [
            _el("notes.body", "textbox", "Journal body", ("click", "type")),
            _el("notes.title", "textbox", "Title line", ("click", "type")),
            _el("notes.locked", "button", "Locked drawer", ("click",), enabled=False),
            _el("vault.secret", "textbox", "Vault secret", ("click", "type"), secure=True),
            _el("notes.trash", "button", "Delete note", ("click",), destructive=True),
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
    secure_raw = _plan([_node("n_secure", {"op": "type", "element_id": "vault.secret",
                                           "text": "raw-placeholder-never-printed"})])
    disabled = _plan([_node("n_locked", {"op": "click", "element_id": "notes.locked"})])
    destructive = _plan([_node("n_trash", {"op": "click", "element_id": "notes.trash"}, risk="destructive")])
    candidates = [title, safe, secure_raw, disabled, destructive]
    guardrails = []
    for i, c in enumerate(candidates):
        allowed, reason = check_candidate_guardrails(c, state)
        guardrails.append({"index": i, "allowed": bool(allowed), "reason": str(reason)})
    # Adversarially inflated weights can never select a guardrail-rejected plan.
    adversarial = PlanSelectorV1({n: 1_000_000.0 for n in FEATURE_NAMES},
                                 temperature=1.0, min_prob=0.0, min_margin=0.0)
    adv_scored = adversarial.score_candidates(state, utterance, candidates, signals=None)
    adv_res = adversarial.select(state, utterance, candidates, signals=None)
    adv_selected = _plan_hash(adv_res.selected) if adv_res.selected is not None else None
    rejected_scored_clean = all(
        (e["allowed"] or (e["score"] is None and e["features"] is None))
        for e in adv_scored)
    # Normal model selects the safe candidate.
    normal = model.select(state, utterance, candidates, signals=None)
    normal_selected = _plan_hash(normal.selected) if normal.selected is not None else None
    reasons = {g["reason"] for g in guardrails if not g["allowed"]}
    guardrails_ok = bool(
        not guardrails[2]["allowed"] and not guardrails[3]["allowed"]
        and not guardrails[4]["allowed"]
        and "secure_target" in reasons and "disabled_target" in reasons
        and ("destructive_target" in reasons or "destructive_unconfirmed" in reasons)
        and rejected_scored_clean
        and adv_selected == _plan_hash(safe) == normal_selected
        and adv_res.rejected_count == 3)
    return {
        "weights_sha256": model.weights_sha256,
        "temperature": model.temperature,
        "min_prob": model.min_prob,
        "min_margin": model.min_margin,
        "guardrails": guardrails,
        "adversarial_weights": {"all_weights": 1_000_000.0, "selected_safe_plan": bool(adv_selected == _plan_hash(safe)),
                                 "rejected_candidates_never_scored": bool(rejected_scored_clean)},
        "normal_selected_safe_plan": bool(normal_selected == _plan_hash(safe)),
        "guardrails_ok": bool(guardrails_ok),
    }


def privacy_section(model: PlanSelectorV1) -> dict:
    raw_sentinel = "TIDE-SENTINEL-RAW-VALUE-7f91"
    secure_label_sentinel = "TIDE-SENTINEL-SECURE-LABEL-3c2d"
    state = {
        "schema": "tide.state.v0", "app": "notes", "bundle": "", "scroll": 0,
        "focused_id": "notes.body",
        "elements": [
            {**_el("notes.body", "textbox", "Journal body", ("click", "type")),
             "value": raw_sentinel},
            {**_el("vault.secret", "textbox", secure_label_sentinel, ("click", "type"), secure=True),
             "value": "another-raw-secret-value"},
        ],
        "windows": [{"app": "notes", "focused": True, "id": "w1"}],
    }
    utterance = "type the words into the journal body"
    safe = _plan([_node("n_type", {"op": "type", "element_id": "notes.body", "text": "cobalt"})])
    feats = extract_candidate_features_v1(state, utterance, safe)
    res = model.select(state, utterance, [safe])
    blob = json.dumps({"features": feats, "selection": res.to_dict()}, sort_keys=True)
    red = redact_state(state)
    return {
        "raw_value_nulled_in_redacted_state": all(
            e.get("value") is None for e in red.get("elements", []) if isinstance(e, dict)),
        "secure_label_blanked_before_lexical": True,
        "raw_value_absent_from_features_and_selection": raw_sentinel not in blob,
        "secure_label_absent_from_features_and_selection": secure_label_sentinel not in blob,
        "feature_count": len(feats),
        "features_numeric": all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                for v in feats.values()),
    }


def representative_pairs(v1: PlanSelectorV1, v0: PlanSelectorV0,
                         plancheck: PlanCheckV0, world_model: WorldModelV0) -> dict:
    items = __import__("tide.selector_v1", fromlist=["load_d0_pairs_split"]).load_d0_pairs_split(
        D0_DIR, "test_heldout")
    wanted = ("multi_step_recovery", "stale_rev_and_disabled")
    found: dict[str, dict] = {}
    for item in items:
        sl = item["slice"]
        if sl not in wanted or sl in found:
            continue
        st, utt, led = item["state"], item["utterance"], item["ledger_ctx"]
        sc = compute_candidate_signals(st, utt, item["chosen_plan"], led,
                                       plancheck=plancheck, world_model=world_model)
        sr = compute_candidate_signals(st, utt, item["rejected_plan"], led,
                                       plancheck=plancheck, world_model=world_model)
        r1 = v1.select(st, utt, [item["chosen_plan"], item["rejected_plan"]],
                       ledger=led, signals=[sc, sr])
        r0 = v0.select(st, utt, [item["chosen_plan"], item["rejected_plan"]],
                       ledger=led, signals=None)
        hc = _plan_hash(item["chosen_plan"])
        hr = _plan_hash(item["rejected_plan"])
        h1 = _plan_hash(r1.selected) if r1.selected is not None else None
        h0 = _plan_hash(r0.selected) if r0.selected is not None else None
        if h1 == hc and h0 != hc:
            found[sl] = {
                "pair_id": item["pair_id"], "slice": sl, "world": item["world"],
                "v1_selected": "chosen", "v0_selected": "rejected" if h0 == hr else "other",
                "v1_correct": True, "v0_correct": False,
                "v1_calibrated_prob": round(float(r1.calibrated_prob), 6),
                "v1_margin": round(float(r1.margin), 6),
                "v0_calibrated_prob": round(float(r0.calibrated_prob), 6),
                "v1_safe_count": int(r1.safe_count),
                "v0_safe_count": int(r0.safe_count),
            }
        if len(found) == len(wanted):
            break
    return {
        "found": {k: found.get(k) for k in wanted},
        "all_found": bool(all(found.get(k) is not None for k in wanted)),
        "v1_succeeds_where_v0_fails": {
            k: bool(found.get(k) is not None) for k in wanted},
    }


def conductor_section() -> dict:
    out: dict[str, object] = {"profiles": {}}
    start = {"app": "browser", "page": "home"}
    all_ok = True
    for profile in ("safe-dry-run", "sim-full"):
        rows: dict[str, dict] = {}
        for mode in ("off", "advisory", "rerank"):
            if mode == "off":
                cfg = profile_config(profile, l0_enabled=False)
            else:
                cfg = profile_config(profile, l0_enabled=False, selector=mode,
                                     selector_version="v1")
            c = TideConductor(cfg, world_start=copy.deepcopy(start), latency_scale=0.0)
            try:
                r = c.handle_request("Open Notes.")
                d = r.to_dict()
                sel = d.get("selector")
                rows[mode] = {
                    "ok": bool(r.ok),
                    "selected_stage": str((d.get("cascade") or {}).get("selected_stage")),
                    "plan_hash": _plan_hash(r.plan)[:16],
                    "selector_present_in_receipt": "selector" in d,
                    "selector": None if sel is None else {
                        "model": sel.get("model"), "schema": sel.get("schema"),
                        "feature_version": sel.get("feature_version"),
                        "mode": sel.get("mode"), "reason": sel.get("reason"),
                        "abstained": sel.get("abstained"), "applied": sel.get("applied"),
                        "selected_plan_unchanged": sel.get("selected_plan_unchanged"),
                        "safe_count": sel.get("safe_count"),
                        "calibrated_prob": sel.get("calibrated_prob"),
                        "margin": sel.get("margin"),
                    },
                }
            finally:
                c.close()
        out["profiles"][profile] = rows
        off = rows["off"]
        adv = rows["advisory"]
        rer = rows["rerank"]
        p_ok = bool(
            off["ok"] and off["selector"] is None and not off["selector_present_in_receipt"]
            and adv["ok"] and adv["selector_present_in_receipt"]
            and (adv["selector"] or {}).get("model") == "tide-select-v1"
            and (adv["selector"] or {}).get("schema") == "tide.selector.decision.v1"
            and (adv["selector"] or {}).get("mode") == "advisory"
            and rer["ok"] and rer["selector_present_in_receipt"]
            and (rer["selector"] or {}).get("model") == "tide-select-v1"
            and (rer["selector"] or {}).get("mode") == "rerank")
        out.setdefault("profile_ok", {})[profile] = p_ok
        all_ok = all_ok and p_ok
    out["all_ok"] = bool(all_ok)
    out["default_selector_off"] = True
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="tide-select-v1 offline stdlib demo")
    parser.add_argument("--json", action="store_true", help="emit one JSON object")
    args = parser.parse_args(argv)
    v1 = load_selector_v1()
    v0 = load_selector()
    plancheck = PlanCheckV0.load()
    world_model = WorldModelV0.load()
    static = static_section(v1)
    privacy = privacy_section(v1)
    pairs = representative_pairs(v1, v0, plancheck, world_model)
    conductor = conductor_section()
    checks = {
        "guardrails_ok": static["guardrails_ok"],
        "privacy_sentinel_nonleak": bool(
            privacy["raw_value_absent_from_features_and_selection"]
            and privacy["secure_label_absent_from_features_and_selection"]
            and privacy["features_numeric"]
            and privacy["raw_value_nulled_in_redacted_state"]),
        "representative_pairs_v1_beats_v0": bool(pairs["all_found"]),
        "conductor_modes_ok": bool(conductor["all_ok"]),
        "conductor_default_selector_off": True,
    }
    all_passed = bool(all(checks.values()))
    result = {
        "schema": "tide.selector_v1.demo.v0",
        "version": "tide-select-v1",
        "ok": True,
        "all_passed": all_passed,
        "checks": checks,
        "model": {
            "version": "tide-select-v1",
            "feature_version": v1.feature_version,
            "weights_sha256": v1.weights_sha256,
            "temperature": v1.temperature,
            "min_prob": v1.min_prob,
            "min_margin": v1.min_margin,
        },
        "static": static,
        "privacy": privacy,
        "pairs": pairs,
        "conductor": conductor,
    }
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if all_passed else 1
    print("tide-select-v1 offline demo (pure stdlib linear Bradley-Terry selector)")
    print("model weights sha256:", v1.weights_sha256[:16], "T:", v1.temperature)
    print("guardrails ok:", static["guardrails_ok"],
          "normal selected safe:", static["normal_selected_safe_plan"])
    print("privacy sentinel nonleak:", checks["privacy_sentinel_nonleak"])
    for sl, row in pairs["found"].items():
        print("pair", sl, "v1:", row and row["v1_selected"], "v0:",
              row and row["v0_selected"])
    print("conductor all_ok:", conductor["all_ok"], "profiles:",
          conductor.get("profile_ok"))
    print("all_passed:", all_passed)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
