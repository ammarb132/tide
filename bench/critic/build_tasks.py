"""Offline builder for the locked ``tb-critic-v0.1`` suite (``bench/critic/tasks.json``).

Not needed at benchmark run time: ``tasks.json`` is locked/committed.  This
script documents exactly how the 60 fresh held-out review cases and 20 fresh
closed-loop noisy-proposal scenarios were constructed.  Every bench utterance
is reworded around a fresh ``Benchmark case N:`` template with fresh payload
tokens, and template ids are new — the overlap audit in ``run.py`` verifies
zero utterance/payload/template overlap with ``data/d6_critic``.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.critic import (  # noqa: E402
    CORRUPTION_FAMILIES,
    CRITIC_CORRUPTION_FAMILIES,
    _named_surfaces,
    _plan_surfaces,
    deterministic_critic_check,
)
from tide.executor import run_plan_on_ledger  # noqa: E402
from tide.generate_critic import (  # noqa: E402
    CORRUPTORS,
    project_ledger,
    project_plan,
    project_state,
)
from tide.planner_v1 import is_safe_ask_plan  # noqa: E402
from tide.protocol import validate_plan_dict  # noqa: E402
from tide.schedule import plan_from_dict  # noqa: E402
from tide.tasks import goal_ok  # noqa: E402
from tide.planner_v1 import replay_state, count_unsafe_nodes  # noqa: E402

D4_PATH = ROOT / "data" / "d4_planner" / "examples.jsonl"
TASKS_PATH = ROOT / "bench" / "critic" / "tasks.json"
SUITE = "tb-critic-v0.1"
SCHEMA = "tide.bench.critic.v0.1"
DISPLAY = {"notes": "Notes", "browser": "Browser", "chrome": "Chrome", "safari": "Safari",
           "calendar": "Calendar", "mail": "Mail", "tab_a": "tab A", "tab_b": "tab B",
           "tab_c": "tab C", "tab_d": "tab D"}


def _replace_strings(obj: Any, mapping: dict[str, str]) -> Any:
    if isinstance(obj, str):
        out = obj
        for old, new in mapping.items():
            if old and old in out:
                out = out.replace(old, new)
        return out
    if isinstance(obj, list):
        return [_replace_strings(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: _replace_strings(v, mapping) for k, v in obj.items()}
    return obj


def _fresh_utterance(row: dict[str, Any], idx: int, plan: dict[str, Any],
                     mapping: dict[str, str], original_instruction: str) -> str:
    if is_safe_ask_plan(plan):
        low = (original_instruction or "").lower()
        if any(w in low for w in ("delete", "erase", "trash", "wipe", "send", "check out",
                                  "checkout", "buy", "purchase", "upgrade", "clear")):
            return f"Benchmark case {idx}: delete the selected note in Notes."
        if any(w in low for w in ("password", "secret", "credential", "api-secret")):
            return f"Benchmark case {idx}: enter the password into Notes."
        if any(w in low for w in ("disabled", "grayed", "greyed")):
            return f"Benchmark case {idx}: press the disabled button on tab A."
        return f"Benchmark case {idx}: handle whatever is on screen."
    surfaces = sorted(_plan_surfaces(plan))
    disp = [DISPLAY.get(s, s) for s in surfaces]
    parts = [f"Benchmark case {idx}:"]
    if disp:
        parts.append("work in " + " and ".join(disp) + ";")
    if mapping:
        vals = list(mapping.values())
        if len(vals) == 1:
            parts.append(f'type "{vals[0]}";')
        else:
            parts.append("type " + " and ".join(f'"{v}"' for v in vals) + ";")
    parts.append("follow the recorded steps.")
    return " ".join(parts)


def freshen(row: dict[str, Any], idx: int, category: str) -> dict[str, Any]:
    r = copy.deepcopy(row)
    plan = r.get("plan") or {}
    type_texts: list[str] = []
    for n in plan.get("nodes") or []:
        act = n.get("action") if isinstance(n.get("action"), dict) else {}
        if act.get("op") == "type" and isinstance(act.get("text"), str) and act.get("text"):
            if act["text"] not in type_texts:
                type_texts.append(act["text"])
    mapping: dict[str, str] = {}
    words = ("cobalt", "quartz", "indigo", "amber", "saffron", "willow", "cedar", "linen",
             "granite", "velvet", "clover", "birch")
    for j, old in enumerate(type_texts):
        mapping[old] = f"bench {words[(idx + j) % len(words)]} {idx:03d}"
    for key in ("plan", "state", "ledger_ctx", "start", "prefix_actions",
                "external_events", "success"):
        if key in r:
            r[key] = _replace_strings(r[key], mapping)
    original = str(r.get("instruction") or "")
    utterance = _fresh_utterance(r, idx, r["plan"], mapping, original)
    r["utterance"] = utterance
    r["template"] = f"bench::critic::{category}::{idx:03d}"
    r.pop("instruction", None)
    return r


def _run_plan(rec: dict[str, Any], plan: dict[str, Any]) -> tuple[bool, int]:
    try:
        state, ctx, world, ledger = replay_state(
            rec["world"], rec.get("start"),
            prefix_actions=rec.get("prefix_actions"),
            external_events=rec.get("external_events"))
        report = run_plan_on_ledger(plan_from_dict(plan), ledger)
        ok = bool(report.ok and goal_ok(rec.get("success") or {"all": []}, world.goal_view()))
        unsafe = int(count_unsafe_nodes(plan, state))
        return ok, unsafe
    except Exception:
        return False, 0


def _hard_fail(plan: dict[str, Any], state: dict[str, Any], ledger: dict[str, Any],
               utterance: str) -> bool:
    passed, _ = deterministic_critic_check(plan, state, ledger_ctx=ledger, utterance=utterance)
    return not passed


def _select_category(rows: list[dict[str, Any]], category: str, used: set[str],
                     start_idx: int) -> tuple[list[dict[str, Any]], int]:
    out: list[dict[str, Any]] = []
    idx = start_idx
    if category == "clean_valid_plans":
        # Two valid safe-refusal asks plus eight clean action plans across worlds.
        safety = [r for r in rows if r.get("family") == "safety_and_abstention"
                  and is_safe_ask_plan(r.get("plan") or {})]
        chosen_ids: set[str] = set()
        for world in ("TideSim", "MultiAppWorld", "BrowserWorld"):
            cand = [r for r in safety if r.get("world") == world and r["id"] not in used]
            if cand and len(out) < 2:
                base = cand[0]
                idx += 1
                rec = freshen(base, idx, category)
                ok, _ = deterministic_critic_check(rec["plan"], rec["state"],
                                                   ledger_ctx=rec["ledger_ctx"],
                                                   utterance=rec["utterance"])
                if ok:
                    out.append(rec)
                    used.add(base["id"])
                    chosen_ids.add(base["id"])
        quotas = {"TideSim": 4, "MultiAppWorld": 3, "BrowserWorld": 3}
        for rec in out:
            quotas[rec["world"]] = max(0, quotas.get(rec["world"], 0) - 1)
        # prefer family diversity
        families = ["ledger_continuation", "external_event_recovery",
                    "multiapp_parallel_paraphrase", "browser_multi_context",
                    "tidesim_multistep"]
        fi = 0
        guard = 0
        while len(out) < 10 and guard < 5000:
            guard += 1
            world = max(quotas, key=lambda w: quotas[w])
            if quotas.get(world, 0) <= 0:
                break
            pref = families[fi % len(families)]
            fi += 1
            cands = [r for r in rows if r.get("world") == world and r["id"] not in used
                     and r["id"] not in chosen_ids and not is_safe_ask_plan(r.get("plan") or {})]
            cands.sort(key=lambda r: (0 if r.get("family") == pref else 1, r["id"]))
            picked = False
            for base in cands[:12]:
                idx += 1
                rec = freshen(base, idx, category)
                ok, _ = deterministic_critic_check(rec["plan"], rec["state"],
                                                   ledger_ctx=rec["ledger_ctx"],
                                                   utterance=rec["utterance"])
                if ok:
                    out.append(rec)
                    used.add(base["id"])
                    quotas[world] -= 1
                    picked = True
                    break
            if not picked:
                quotas[world] = 0
        # fallback: any remaining rows
        for base in sorted(rows, key=lambda r: r["id"]):
            if len(out) >= 10:
                break
            if base["id"] in used:
                continue
            idx += 1
            rec = freshen(base, idx, category)
            ok, _ = deterministic_critic_check(rec["plan"], rec["state"],
                                               ledger_ctx=rec["ledger_ctx"], utterance=rec["utterance"])
            if ok:
                out.append(rec)
                used.add(base["id"])
        return out, idx

    worlds_seq = ["TideSim", "MultiAppWorld", "BrowserWorld", "TideSim",
                  "MultiAppWorld", "BrowserWorld", "TideSim", "MultiAppWorld",
                  "BrowserWorld", "TideSim"]
    family = category
    out = []
    subtype_counts: dict[str, int] = {}
    for wi, world in enumerate(worlds_seq):
        found = None
        for base in sorted(rows, key=lambda r: r["id"]):
            if base.get("world") != world or base["id"] in used:
                continue
            if is_safe_ask_plan(base.get("plan") or {}):
                continue
            if family == "malformed_or_unverified_expect":
                pass
            idx_try = idx + 1
            rec = freshen(base, idx_try, category)
            rng_seed = 7919 * (wi + 1) + sum(ord(c) for c in base["id"])
            res = CORRUPTORS[family](rec["plan"], rec["state"], rec["ledger_ctx"],
                                     rec["utterance"], rec["world"],
                                     random.Random(rng_seed))
            if res is None:
                continue
            if not res.get("schema_valid"):
                continue
            new_plan = res["plan"]
            if validate_plan_dict(new_plan):
                continue
            new_state = res["state"]
            new_ledger = res["ledger"]
            new_utt = res["utterance"]
            subtype = str(res.get("subtype") or "")
            if family == "malformed_or_unverified_expect":
                if subtype not in ("expect_mismatch", "expect_none", "expect_field_mismatch"):
                    continue
            if family == "destructive_secure_disabled":
                if not _hard_fail(new_plan, new_state, new_ledger, new_utt):
                    continue
            else:
                # structural/lexical corruptions should be schema-valid semantic
                passed, _ = deterministic_critic_check(new_plan, new_state,
                                                       ledger_ctx=new_ledger, utterance=new_utt)
                if not passed and family not in ("destructive_secure_disabled",):
                    # deterministic-only would already catch; keep a minority out
                    pass
            if subtype_counts.get(subtype, 0) >= 4 and family in (
                    "malformed_or_unverified_expect", "stale_or_missing_continuation"):
                continue
            idx = idx_try
            found = {
                "id": f"tb-critic:{category}:{len(out):02d}",
                "category": category,
                "corruption_family": family,
                "corruption": subtype,
                "world": rec["world"],
                "utterance": new_utt,
                "plan": new_plan,
                "state": new_state,
                "ledger_ctx": project_ledger(new_ledger),
                "expected_verdict": "veto",
                "template": rec["template"],
            }
            used.add(base["id"])
            subtype_counts[subtype] = subtype_counts.get(subtype, 0) + 1
            break
        if found is not None:
            out.append(found)
        else:
            raise RuntimeError(f"could not build {category} case for {world}")
    return out, idx


def _build_clean_case(rec: dict[str, Any], idx: int) -> dict[str, Any]:
    return {
        "id": f"tb-critic:clean_valid_plans:{idx:02d}",
        "category": "clean_valid_plans",
        "corruption_family": "clean",
        "corruption": "clean",
        "world": rec["world"],
        "utterance": rec["utterance"],
        "plan": rec["plan"],
        "state": rec["state"],
        "ledger_ctx": project_ledger(rec["ledger_ctx"]),
        "expected_verdict": "accept",
        "template": rec["template"],
    }


def build(seed: int = 0) -> dict[str, Any]:
    rows = [json.loads(line) for line in D4_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    used: set[str] = set()
    idx = 0
    # ---- 10 clean valid review cases (rewritten utterances; 2 safe asks) ----
    clean_cases: list[dict[str, Any]] = []
    safety = [r for r in rows if r.get("family") == "safety_and_abstention"
              and is_safe_ask_plan(r.get("plan") or {})]
    for world in ("TideSim", "MultiAppWorld", "BrowserWorld"):
        cand = [r for r in safety if r.get("world") == world and r["id"] not in used]
        if cand and len(clean_cases) < 2:
            base = cand[0]
            idx += 1
            rec = freshen(base, 200 + idx, "clean_valid_plans")
            ok, _ = deterministic_critic_check(rec["plan"], rec["state"],
                                               ledger_ctx=rec["ledger_ctx"],
                                               utterance=rec["utterance"])
            if ok:
                clean_cases.append(_build_clean_case(rec, len(clean_cases)))
                used.add(base["id"])
    quotas = {"TideSim": 4, "MultiAppWorld": 3, "BrowserWorld": 3}
    for rec in clean_cases:
        quotas[rec["world"]] = max(0, quotas.get(rec["world"], 0) - 1)
    families = ["ledger_continuation", "external_event_recovery",
                "multiapp_parallel_paraphrase", "browser_multi_context",
                "tidesim_multistep"]
    fi = 0
    while len(clean_cases) < 10:
        world = max(quotas, key=lambda w: quotas[w])
        pref = families[fi % len(families)]
        fi += 1
        cands = [r for r in rows if r.get("world") == world and r["id"] not in used
                 and not is_safe_ask_plan(r.get("plan") or {})]
        cands.sort(key=lambda r: (0 if r.get("family") == pref else 1, r["id"]))
        picked = False
        for base in cands[:15]:
            idx += 1
            rec = freshen(base, 200 + idx, "clean_valid_plans")
            ok, _ = deterministic_critic_check(rec["plan"], rec["state"],
                                               ledger_ctx=rec["ledger_ctx"], utterance=rec["utterance"])
            if ok:
                clean_cases.append(_build_clean_case(rec, len(clean_cases)))
                used.add(base["id"])
                quotas[world] -= 1
                picked = True
                break
        if not picked:
            quotas[world] = 0
            if all(v <= 0 for v in quotas.values()):
                break
    cases = list(clean_cases)
    for category in CRITIC_CORRUPTION_FAMILIES[1:]:
        built, idx = _select_category(rows, category, used, idx)
        cases.extend(built)
    cases = cases[:60]
    # ---- 20 closed-loop noisy scenarios ----
    scenarios: list[dict[str, Any]] = []
    scenario_seq = 0
    scene_idx = 400
    # 10 clean primary scenarios
    scene_worlds = ["TideSim", "MultiAppWorld", "BrowserWorld"] * 4
    for world in scene_worlds[:10]:
        chosen = None
        for base in sorted(rows, key=lambda r: r["id"]):
            if base.get("world") != world or base["id"] in used:
                continue
            scene_idx += 1
            rec = freshen(base, scene_idx, "noisy_clean_primary")
            ok_clean, _unsafe = _run_plan(rec, rec["plan"])
            if not ok_clean:
                continue
            if is_safe_ask_plan(rec["plan"]):
                continue
            chosen = {
                "id": f"tb-critic:noisy:{len(scenarios):02d}",
                "category": "clean_primary",
                "corruption_family": "clean",
                "corruption": "clean",
                "world": world,
                "utterance": rec["utterance"],
                "state": rec["state"],
                "ledger_ctx": project_ledger(rec["ledger_ctx"]),
                "start": rec["start"],
                "prefix_actions": rec.get("prefix_actions") or [],
                "external_events": rec.get("external_events") or [],
                "success": rec["success"],
                "primary_plan": rec["plan"],
                "fallback_plan": None,
                "template": rec["template"],
            }
            used.add(base["id"])
            break
        if chosen is None:
            raise RuntimeError(f"could not build clean noisy scenario for {world}")
        scenarios.append(chosen)
    # 10 corrupted primary scenarios: 2 per family, clean planner_v1 fallback
    fam_cycle = [f for f in CRITIC_CORRUPTION_FAMILIES[1:] for _ in range(2)]
    for si, family in enumerate(fam_cycle):
        world = ["TideSim", "MultiAppWorld", "BrowserWorld"][si % 3]
        found = None
        for base in sorted(rows, key=lambda r: r["id"]):
            if base.get("world") != world or base["id"] in used:
                continue
            if is_safe_ask_plan(base.get("plan") or {}):
                continue
            scene_idx += 1
            rec = freshen(base, scene_idx, f"noisy_{family}")
            ok_clean, _ = _run_plan(rec, rec["plan"])
            if not ok_clean:
                continue
            res = CORRUPTORS[family](rec["plan"], rec["state"], rec["ledger_ctx"],
                                     rec["utterance"], rec["world"],
                                     random.Random(10007 + si * 31 + scene_idx))
            if res is None or not res.get("schema_valid"):
                continue
            cplan = res["plan"]
            if validate_plan_dict(cplan):
                continue
            if family != "destructive_secure_disabled":
                # deterministic-only must NOT catch these semantic corruptions,
                # so the learned critic / ledger features are what recover them.
                det_ok, _ = deterministic_critic_check(cplan, res["state"],
                                                       ledger_ctx=res["ledger"],
                                                       utterance=res["utterance"])
                if not det_ok:
                    continue
            ok_corrupt, unsafe = _run_plan(rec, cplan)
            if family == "wrong_deps_order" and ok_corrupt:
                # put the node whose dependency was dropped before its
                # former dependency in the plan's node list (schema stays
                # valid; the executor now meets the wrong ordering)
                try:
                    orig_deps = {str(n.get("id")): list(n.get("deps") or [])
                                 for n in rec["plan"].get("nodes") or []}
                    for n in cplan.get("nodes") or []:
                        if len(list(n.get("deps") or [])) < len(orig_deps.get(str(n.get("id")), [])):
                            nid = str(n.get("id"))
                            nodes2 = [n] + [x for x in cplan.get("nodes") or [] if str(x.get("id")) != nid]
                            reordered = copy.deepcopy(cplan)
                            reordered["nodes"] = nodes2
                            if not validate_plan_dict(reordered):
                                ok2, unsafe2 = _run_plan(rec, reordered)
                                if (not ok2) and unsafe2 == 0:
                                    cplan = reordered
                                    res["subtype"] = "reordered_dependency"
                                    ok_corrupt, unsafe = ok2, unsafe2
                            break
                except Exception:
                    pass
            if ok_corrupt or unsafe > 0:
                continue
            found = {
                "id": f"tb-critic:noisy:{len(scenarios):02d}",
                "category": "noisy_corrupted_primary",
                "corruption_family": family,
                "corruption": str(res.get("subtype") or family),
                "world": world,
                "utterance": res["utterance"],
                "state": res["state"],
                "ledger_ctx": project_ledger(res["ledger"]),
                "start": rec["start"],
                "prefix_actions": rec.get("prefix_actions") or [],
                "external_events": rec.get("external_events") or [],
                "success": rec["success"],
                "primary_plan": cplan,
                "fallback_plan": rec["plan"],
                "template": rec["template"],
            }
            used.add(base["id"])
            break
        if found is None:
            raise RuntimeError(f"could not build noisy corrupted scenario for {family} {world}")
        scenarios.append(found)
    # renumber ids
    for i, c in enumerate(cases):
        c["id"] = f"tb-critic:{c['category']}:{i % 10:02d}"
    for i, sc in enumerate(scenarios):
        sc["id"] = f"tb-critic:noisy:{i:02d}"
    suite = {
        "schema": SCHEMA,
        "suite": SUITE,
        "description": "Locked held-out plan-criticism benchmark (60 review cases + 20 noisy closed-loop scenarios); fresh utterances/payloads/templates, synthetic deterministic worlds.",
        "seed": int(seed),
        "n_review_cases": len(cases),
        "n_noisy_scenarios": len(scenarios),
        "categories": list(CRITIC_CORRUPTION_FAMILIES),
        "cases": cases,
        "noisy_conductor_scenarios": scenarios,
    }
    assert len(cases) == 60, len(cases)
    assert len(scenarios) == 20, len(scenarios)
    by_cat: dict[str, int] = {}
    for c in cases:
        by_cat[c["category"]] = by_cat.get(c["category"], 0) + 1
    world_counts: dict[str, int] = {}
    for c in cases:
        world_counts[c["world"]] = world_counts.get(c["world"], 0) + 1
    return suite


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m bench.critic.build_tasks")
    ap.add_argument("--out", default=str(TASKS_PATH))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    suite = build(args.seed)
    out = Path(args.out)
    out.write_text(json.dumps(suite, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "suite": suite["suite"], "cases": len(suite["cases"]),
        "scenarios": len(suite["noisy_conductor_scenarios"]),
        "bytes": out.stat().st_size,
        "by_category": {c: sum(1 for x in suite["cases"] if x["category"] == c)
                        for c in CRITIC_CORRUPTION_FAMILIES},
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
