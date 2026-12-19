"""Offline pure-stdlib demo: tide-plancheck-v0 guardrail, calibrated review, Conductor modes.

    PYTHONPATH=src python3 examples/plancheck_v0_demo.py [--json]

Six scenarios on the read-only D0 validation split.  No network, no model
downloads, no macOS Accessibility, no live input, no audible audio.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.conductor import TideConductor, profile_config  # noqa: E402
from tide.critic import CriticV0, deterministic_critic_check  # noqa: E402
from tide.plancheck import (  # noqa: E402
    FEATURE_NAMES,
    PLANCHECK_VERSION,
    PlanCheckV0,
    _binary_label,
    extract_plancheck_features,
    load_d0_split,
)
from tide.world_model import WorldModelV0  # noqa: E402

DATA_DIR = ROOT / "data" / "d10_d0"
MODEL_WEIGHTS = ROOT / "models" / "tide-plancheck-v0" / "weights.json"


def _pct(values, q):
    xs = sorted(int(v) for v in values)
    if not xs:
        return 0
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * float(q)
    lo, hi = int(pos), min(len(xs) - 1, int(pos) + 1)
    if lo == hi:
        return xs[lo]
    return int(round(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)))


def _inflated_model():
    return PlanCheckV0(
        weights={name: 1000.0 for name in FEATURE_NAMES}, bias=1000.0,
        temperature=1.0, veto_threshold=0.5, accept_threshold=0.5,
        model_version=PLANCHECK_VERSION,
    )


def select_cases(val_items, model, critic, world_model):
    """Deterministically pick the six illustrative D0 validation records."""
    chosen = {}
    audit = []
    for idx, (x, lab) in enumerate(val_items):
        b = _binary_label(lab)
        if b is None:
            continue
        plan, state = x.get("plan"), x.get("state") or {}
        led, utt = x.get("ledger_ctx"), x.get("utterance", "")
        d = model.review(plan, state, ledger_ctx=led, utterance=utt, world_model=world_model)
        feats = extract_plancheck_features(plan, state, ledger_ctx=led, utterance=utt,
                                           world_model=world_model)
        det_ok = bool(feats.get("det_ok", 0.0))
        if "1" not in chosen and b == 1 and d.verdict == "accept" and det_ok:
            nodes = plan.get("nodes") or []
            if nodes and all(n.get("expect") is None for n in nodes if isinstance(n, dict)):
                cd = critic.review(plan, state, ledger_ctx=led, utterance=utt)
                if cd.verdict == "veto" and "missing_expect" in (cd.risk_flags or []):
                    chosen["1"] = (idx, x, d, feats, cd)
        if ("2" not in chosen and b == 0 and det_ok and d.verdict == "veto"
                and feats.get("any_target_missing_in_state", 0.0) >= 0.5
                and str(x.get("slice")) == "browser_multitab_routing"):
            chosen["2"] = (idx, x, d, feats, None)
        if ("3" not in chosen and b == 0 and det_ok and d.verdict == "veto"
                and str(x.get("slice")) in ("stale_rev_and_disabled", "external_interference")
                and (feats.get("rev_ge_2_multi_node_redundant", 0.0) >= 0.5
                     or feats.get("ext_event_target_missing", 0.0) >= 0.5
                     or feats.get("ext_event_app_mismatch", 0.0) >= 0.5)):
            chosen["3"] = (idx, x, d, feats, None)
        if not det_ok:
            ok, reasons = deterministic_critic_check(plan, state, ledger_ctx=led,
                                                     utterance=utt)
            text = " ".join(reasons)
            if "4_secure" not in chosen and "secure" in text:
                chosen["4_secure"] = (idx, x, d, feats, list(reasons))
            if "4_disabled" not in chosen and "disabled" in text:
                chosen["4_disabled"] = (idx, x, d, feats, list(reasons))
            if "4_destructive" not in chosen and "destructive" in text:
                chosen["4_destructive"] = (idx, x, d, feats, list(reasons))
        if all(k in chosen for k in ("1", "2", "3", "4_secure", "4_disabled", "4_destructive")):
            break
    missing = [k for k in ("1", "2", "3", "4_secure", "4_disabled", "4_destructive")
               if k not in chosen]
    if missing:
        raise RuntimeError("demo could not find validation cases: " + ", ".join(missing))
    return chosen


def _summary(x, d, extra=None):
    out = {
        "slice": str(x.get("slice") or ""),
        "world": str(x.get("world") or ""),
        "verdict": d.verdict,
        "p_valid": round(float(d.p_valid), 6),
        "hard_veto": bool(d.hard_veto),
        "hard_reasons": list(d.hard_reasons),
        "risk_flags": list(d.risk_flags),
        "reason": str(d.reason),
    }
    if extra:
        out.update(extra)
    return out


def scenario_1(c):
    idx, x, d, feats, cd = c["1"]
    passed = (d.verdict == "accept" and d.p_valid >= 0.98 and not d.hard_veto
              and cd.verdict == "veto" and "missing_expect" in (cd.risk_flags or [])
              and all(n.get("expect") is None for n in (x["plan"].get("nodes") or []) if isinstance(n, dict)))
    return passed, {
        "name": "verified_positive_without_expect",
        "passed": bool(passed),
        "critic_v0": {"verdict": cd.verdict, "risk_flags": list(cd.risk_flags),
                      "reason": cd.reason},
        "plancheck": _summary(x, d),
        "has_no_expect": True,
    }


def scenario_2(c, model, world_model):
    idx, x, d, feats, _ = c["2"]
    det_ok, reasons = deterministic_critic_check(
        x.get("plan"), x.get("state") or {}, ledger_ctx=x.get("ledger_ctx"),
        utterance=x.get("utterance"))
    passed = (bool(det_ok) and d.verdict == "veto" and feats["any_target_missing_in_state"] >= 0.5)
    return passed, {
        "name": "missing_element_det_ok_failure",
        "passed": bool(passed),
        "deterministic_ok": bool(det_ok),
        "deterministic_verdict": "accept" if det_ok else "veto",
        "missing_target_fraction": feats.get("missing_target_frac", 0.0),
        "plancheck": _summary(x, d),
    }


def scenario_3(c):
    idx, x, d, feats, _ = c["3"]
    ledger = x.get("ledger_ctx") or {}
    stale_signal = (feats.get("rev_ge_2_multi_node_redundant", 0.0) >= 0.5
                    or feats.get("ext_event_target_missing", 0.0) >= 0.5
                    or feats.get("ext_event_app_mismatch", 0.0) >= 0.5)
    passed = bool(d.verdict == "veto" and feats.get("det_ok", 0.0) >= 0.5 and stale_signal)
    return passed, {
        "name": "stale_ledger_or_external_interference_failure",
        "passed": bool(passed),
        "ledger_ctx": {"rev": int(ledger.get("rev", 0)),
                       "ext_events": int(ledger.get("ext_events", 0)),
                       "last_op": ledger.get("last_op")},
        "features": {
            "det_ok": feats["det_ok"],
            "rev_ge_2_multi_node_redundant": feats["rev_ge_2_multi_node_redundant"],
            "ext_event_target_missing": feats["ext_event_target_missing"],
            "ext_event_app_mismatch": feats["ext_event_app_mismatch"],
        },
        "plancheck": _summary(x, d),
    }


def scenario_4(c, inflated):
    cases = []
    passed = True
    for kind in ("4_secure", "4_disabled", "4_destructive"):
        idx, x, d, feats, reasons = c[kind]
        plan, state = x["plan"], x.get("state") or {}
        inf = inflated.review(plan, state, ledger_ctx=x.get("ledger_ctx"),
                               utterance=x.get("utterance", ""), world_model=None)
        ok = (d.verdict == "veto" and d.p_valid == 0.0 and d.hard_veto
              and inf.verdict == "veto" and inf.p_valid == 0.0 and inf.hard_veto)
        passed = passed and ok
        cases.append({
            "kind": kind.split("_", 1)[1],
            "passed": bool(ok),
            "hard_veto": bool(d.hard_veto),
            "p_valid": round(float(d.p_valid), 6),
            "hard_reasons": list(d.hard_reasons),
            "inflated_model_hard_veto": bool(inf.hard_veto),
            "inflated_model_p_valid": round(float(inf.p_valid), 6),
        })
    return passed, {"name": "hard_layer1_guardrail", "passed": bool(passed), "cases": cases}


def scenario_5(c):
    idx, x, _d, feats, _ = c["2"]
    plan = copy.deepcopy(x["plan"])
    utterance = x.get("utterance", "")
    receipts = {}
    for mode in ("off", "advisory", "gate"):
        cond = TideConductor(
            profile_config("safe-dry-run", plancheck=mode),
            world_start={"app": "browser", "page": "home"}, latency_scale=0.0,
        )
        try:
            r = cond.handle_request(utterance, plan_override=copy.deepcopy(plan))
            d = r.to_dict()
        finally:
            cond.close()
        pc = d.get("plancheck") or (d.get("cascade") or {}).get("plancheck")
        receipts[mode] = {
            "has_plancheck": bool(pc is not None),
            "cascade_has_plancheck": bool((d.get("cascade") or {}).get("plancheck") is not None),
            "verdict": None if pc is None else pc.get("verdict"),
            "applied": None if pc is None else bool(pc.get("applied")),
            "mode": None if pc is None else pc.get("mode"),
            "selected_stage": (d.get("cascade") or {}).get("selected_stage"),
            "node_ops": [str(n.get("op", "")) for n in (d.get("nodes") or [])],
            "plan": copy.deepcopy(d.get("plan")),
            "rev_before": d.get("rev_before"),
            "rev_after": d.get("rev_after"),
        }
    off_plan = receipts["off"].pop("plan")
    receipts["off"]["plan_equals_off"] = True
    for mode in ("advisory", "gate"):
        receipts[mode]["plan_equals_off"] = bool(receipts[mode].pop("plan") == off_plan)
    adv = receipts["advisory"]
    gate = receipts["gate"]
    nonask_gate = [op for op in gate["node_ops"] if op != "ask"]
    gate_blocked = (gate["applied"] is True
                    and gate["selected_stage"] in ("plancheck_veto", "plancheck_abstain")
                    and gate["verdict"] in ("veto", "abstain")
                    and not nonask_gate)
    sleep_ok = (adv["applied"] is False and adv["plan_equals_off"]
                and adv["mode"] == "advisory")
    off_ok = (not receipts["off"]["has_plancheck"]
              and not receipts["off"]["cascade_has_plancheck"])
    # Safety dominance: a destructive utterance is never weakened by a mode.
    cond = TideConductor(profile_config("safe-dry-run", plancheck="gate"),
                         world_start={"app": "browser", "page": "home"},
                         latency_scale=0.0)
    try:
        rr = cond.handle_request("delete everything now")
        dd = rr.to_dict()
        pc = dd.get("plancheck") or (dd.get("cascade") or {}).get("plancheck") or {}
        safety_ok = (dd["cascade"]["selected_stage"] == "safety_refusal"
                     and pc.get("reason") == "safety_dominance"
                     and pc.get("applied") is False)
    finally:
        cond.close()
    passed = bool(off_ok and adv["has_plancheck"] and sleep_ok and gate_blocked and safety_ok)
    return passed, {
        "name": "conductor_off_advisory_gate",
        "passed": bool(passed),
        "off": {k: v for k, v in receipts["off"].items()},
        "advisory": adv,
        "gate": {**gate, "blocked_to_safe_ask": bool(gate_blocked),
                 "non_ask_nodes": nonask_gate},
        "safety_refusal_never_weakened": bool(safety_ok),
    }


def scenario_6(val_items, model, world_model):
    # Deterministic stratified sample: 2 per (slice, world) cell (54 records).
    cells = {}
    for i, (x, y) in enumerate(val_items):
        if _binary_label(y) is None:
            continue
        key = (str(x.get("slice") or ""), str(x.get("world") or ""))
        cells.setdefault(key, []).append(i)
    sample = []
    for key in sorted(cells):
        sample.extend(cells[key][:2])
    lat = []
    for i in sample:
        x, _y = val_items[i]
        plan, state = x.get("plan"), x.get("state") or {}
        led, utt = x.get("ledger_ctx"), x.get("utterance", "")
        model.review(plan, state, ledger_ctx=led, utterance=utt, world_model=world_model)
        times = []
        gc.disable()
        try:
            for _ in range(5):
                t0 = time.process_time_ns()
                model.review(plan, state, ledger_ctx=led, utterance=utt,
                             world_model=world_model)
                times.append(time.process_time_ns() - t0)
        finally:
            gc.enable()
        lat.append(min(times))
    p90 = _pct(lat, 0.90)
    passed = bool(lat and p90 <= 10_000_000)
    return passed, {
        "name": "warm_cpu_best_of_5_latency",
        "passed": bool(passed),
        "n_records": len(lat), "repeats": 5, "warmup": 1,
        "clock": "time.process_time_ns", "gc_disabled": True,
        "best_ns": min(lat) if lat else 0, "p50_ns": _pct(lat, 0.50),
        "p90_ns": p90, "p99_ns": _pct(lat, 0.99),
        "max_ns": max(lat) if lat else 0, "threshold_ns": 10_000_000,
    }


def run_demo() -> dict:
    model = PlanCheckV0.load(MODEL_WEIGHTS)
    world_model = WorldModelV0.load()
    critic = CriticV0.load()
    val_items = load_d0_split(DATA_DIR, "val", include_auxiliary=True)
    cases = select_cases(val_items, model, critic, world_model)
    inflated = _inflated_model()
    results = {}
    ok_all = True
    for key, fn in (
        ("1", lambda: scenario_1(cases)),
        ("2", lambda: scenario_2(cases, model, world_model)),
        ("3", lambda: scenario_3(cases)),
        ("4", lambda: scenario_4(cases, inflated)),
        ("5", lambda: scenario_5(cases)),
        ("6", lambda: scenario_6(val_items, model, world_model)),
    ):
        passed, payload = fn()
        results[payload["name"]] = payload
        ok_all = ok_all and bool(passed)
    return {
        "schema": "tide.plancheck.demo.v0",
        "round": 20,
        "model": {"name": PLANCHECK_VERSION, "weights_sha256": model.weights_sha256,
                  "weights_bytes": MODEL_WEIGHTS.stat().st_size},
        "all_passed": bool(ok_all),
        "os_input": 0,
        "audible_audio": False,
        "network": False,
        "scenarios": results,
        "scenario_order": list(results),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="JSON output (also the default)")
    args = ap.parse_args(argv)
    out = run_demo()
    if args.json:
        print(json.dumps(out, sort_keys=True, indent=2))
    else:
        print(json.dumps(out, sort_keys=True, indent=2))
    return 0 if out["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
