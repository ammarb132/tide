"""Deterministic dataset generator for ``tide-critic-v0`` (``data/d6_critic``).

    PYTHONPATH=src python3 -m tide.generate_critic --out data/d6_critic --seed 0

Starts from the 303 verified ``data/d4_planner`` plans (all six families across
``TideSim`` / ``MultiAppWorld`` / ``BrowserWorld``), inherits the split of each
source row, keeps every clean plan as a valid positive, and synthesizes
deterministic, schema-valid-majority corruptions across five families.  Compact
JSON projections omit element ``value`` fields entirely (secure values are
never copied) and keep the JSONL well below 1.2 MiB.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from .critic import (
    CORRUPTION_FAMILIES,
    CRITIC_CORRUPTION_FAMILIES,
    deterministic_critic_check,
    extract_critic_features,
)
from .planner_v1 import detect_world
from .protocol import validate_plan_dict

ROOT = Path(__file__).resolve().parents[2]
DATASET_SCHEMA = "tide.dataset.critic.v0.1"
DEFAULT_SOURCE = ROOT / "data" / "d4_planner" / "examples.jsonl"
DEFAULT_OUT = ROOT / "data" / "d6_critic"
WORLDS = ("TideSim", "MultiAppWorld", "BrowserWorld")
WORLD_SURFACES = {
    "TideSim": ("notes", "browser"),
    "MultiAppWorld": ("chrome", "safari", "notes", "calendar", "mail"),
    "BrowserWorld": ("tab_a", "tab_b", "tab_c", "tab_d"),
}
SYNTH_SECRET_VALUE = "SYNTHETIC-SECURE-VALUE-NEVER-READ"


# ---------------------------------------------------------------------------
# Compact projections (never copy element values, no secure values)
# ---------------------------------------------------------------------------

def project_state(state: Any) -> dict[str, Any]:
    s = state if isinstance(state, dict) else {}
    out: dict[str, Any] = {}
    for k in ("app", "bundle", "focused_id"):
        if s.get(k) is not None:
            out[k] = s[k]
    try:
        if int(s.get("scroll", 0) or 0) != 0:
            out["scroll"] = int(s.get("scroll") or 0)
    except (TypeError, ValueError):
        pass
    els = []
    for e in s.get("elements") or []:
        if isinstance(e, dict):
            els.append([
                e.get("id"), e.get("role"),
                0 if e.get("enabled") is False else 1,
                1 if e.get("secure") is True else 0,
            ])
        elif isinstance(e, (list, tuple)) and len(e) >= 2:
            els.append([
                e[0], e[1],
                int(bool(e[2])) if len(e) > 2 else 1,
                int(bool(e[3])) if len(e) > 3 else 0,
            ])
    if els:
        out["elements"] = els
    ws = []
    for w in s.get("windows") or []:
        if isinstance(w, dict):
            ws.append([w.get("id"), w.get("app"), 1 if w.get("focused") else 0])
        elif isinstance(w, (list, tuple)) and len(w) >= 2:
            ws.append([w[0], w[1], int(bool(w[2])) if len(w) > 2 else 0])
    if ws:
        out["windows"] = ws
    return out


def project_plan(plan: Any) -> Any:
    if not isinstance(plan, dict):
        return plan
    out: dict[str, Any] = {}
    for k in ("schema", "rev", "confidence", "notes", "planner_source",
              "gate_confidence", "gate_margin"):
        if k in plan and plan[k] is not None:
            out[k] = plan[k]
    nodes = []
    for n in plan.get("nodes") or []:
        if not isinstance(n, dict):
            continue
        nd: dict[str, Any] = {"id": n.get("id"), "action": copy.deepcopy(n.get("action"))}
        if n.get("deps"):
            nd["deps"] = list(n["deps"])
        if n.get("key") is not None:
            nd["key"] = n["key"]
        if n.get("optional"):
            nd["optional"] = True
        # keep risk for ask nodes (is_safe_ask_plan needs risk == "read")
        if n.get("risk") == "destructive":
            nd["risk"] = "destructive"
        elif n.get("risk") in ("read", "reversible") and (
                (n.get("action") or {}).get("op") == "ask"):
            nd["risk"] = n["risk"]
        if n.get("expect") is not None:
            nd["expect"] = copy.deepcopy(n["expect"])
        nodes.append(nd)
    out["nodes"] = nodes
    return out


def project_ledger(ledger: Any) -> dict[str, Any]:
    l = ledger if isinstance(ledger, dict) else {}
    out: dict[str, Any] = {"rev": int(l.get("rev", 0) or 0)}
    key_revs = {}
    for k, v in (l.get("key_revs") or {}).items():
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if iv > 0:
            key_revs[str(k)] = iv
    if key_revs:
        out["key_revs"] = key_revs
    ev = []
    for e in (l.get("recent_events") or [])[-2:]:
        if not isinstance(e, dict):
            continue
        row = {k: e.get(k) for k in ("rev", "app", "what", "cause", "key") if e.get(k) is not None}
        if row:
            ev.append(row)
    if ev:
        out["recent_events"] = ev
    tr = []
    for t in (l.get("recent_transitions") or [])[-2:]:
        if not isinstance(t, dict):
            continue
        row = {k: t.get(k) for k in (
            "rev", "op", "element_id", "app", "ok", "verified", "cause", "text",
            "key", "where", "direction", "amount") if t.get(k) is not None}
        if row:
            tr.append(row)
    if tr:
        out["recent_transitions"] = tr
    return out


# ---------------------------------------------------------------------------
# Corruption helpers (operate on standard full state/ledger copies)
# ---------------------------------------------------------------------------

def _state_elements_full(state: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for e in state.get("elements") or []:
        if isinstance(e, dict):
            out.append(e)
        elif isinstance(e, (list, tuple)) and len(e) >= 2:
            out.append({"id": e[0], "role": e[1],
                        "enabled": bool(e[2]) if len(e) > 2 else True,
                        "secure": bool(e[3]) if len(e) > 3 else False})
    return out


def _node_element_surface(node: dict[str, Any]) -> str | None:
    act = node.get("action") if isinstance(node.get("action"), dict) else {}
    if act.get("op") in ("open_app", "focus_window"):
        app = act.get("app")
        return str(app).lower() if isinstance(app, str) else None
    eid = act.get("element_id")
    if act.get("op") in ("click", "type", "press") and isinstance(eid, str) and "." in eid:
        return eid.split(".", 1)[0].lower()
    key = node.get("key")
    if isinstance(key, str) and key.lower() in {
            "notes", "browser", "chrome", "safari", "calendar", "mail",
            "tab_a", "tab_b", "tab_c", "tab_d"}:
        return key.lower()
    return None


def _utterance_surfaces(utterance: str) -> set[str]:
    from .critic import _named_surfaces
    return _named_surfaces(utterance)


def _new_plan_valid(plan: dict[str, Any]) -> bool:
    try:
        return not validate_plan_dict(plan)
    except Exception:
        return False


def _mutating(node: dict[str, Any]) -> bool:
    return isinstance(node.get("action"), dict) and node["action"].get("op") not in ("ask", "done")


def corrupt_wrong_app_target(plan: dict[str, Any], state: dict[str, Any], ledger: Any,
                             utterance: str, world: str,
                             rng: random.Random) -> dict[str, Any] | None:
    p = copy.deepcopy(plan)
    s = copy.deepcopy(state)
    l = copy.deepcopy(ledger or {})
    u = utterance
    nodes = p.get("nodes") or []
    surfaces = WORLD_SURFACES.get(world) or WORLD_SURFACES["MultiAppWorld"]
    named = _utterance_surfaces(u)
    from .critic import _quoted_payloads
    quotes = _quoted_payloads(u)
    target_idx = [i for i, n in enumerate(nodes)
                  if _node_element_surface(n) in surfaces and _mutating(n)]
    if not target_idx:
        return None
    # prefer a node whose surface is explicitly named by the utterance
    named_targets = [i for i in target_idx if _node_element_surface(nodes[i]) in named]
    idx = rng.choice(named_targets or target_idx)
    node = nodes[idx]
    act = node["action"]
    cur = _node_element_surface(node)
    choices = [sf for sf in surfaces if sf != cur and sf not in named]
    if not choices:
        choices = [sf for sf in surfaces if sf != cur]
    if not choices:
        return None
    wrong = rng.choice(choices)
    variant = rng.random()
    if quotes and act.get("op") == "type" and variant < 0.35:
        # corrupt the typed payload so it diverges from the utterance's quoted text
        act["text"] = f"wrong payload {rng.randint(10, 99)}"
        subtype = "wrong_type_payload"
    else:
        if act.get("op") in ("open_app", "focus_window"):
            act["app"] = wrong
        elif isinstance(act.get("element_id"), str):
            eid = act["element_id"]
            suffix = eid.split(".", 1)[1] if "." in eid else eid
            act["element_id"] = f"{wrong}.{suffix}"
        else:
            return None
        subtype = "wrong_surface_target"
    return {"plan": p, "state": s, "ledger": l, "utterance": u,
            "subtype": subtype, "schema_valid": _new_plan_valid(p)}


def corrupt_wrong_deps_order(plan: dict[str, Any], state: dict[str, Any], ledger: Any,
                             utterance: str, world: str,
                             rng: random.Random) -> dict[str, Any] | None:
    p = copy.deepcopy(plan)
    s = copy.deepcopy(state)
    l = copy.deepcopy(ledger or {})
    u = utterance
    nodes = p.get("nodes") or []
    if not nodes:
        return None
    deps_candidates = [i for i, n in enumerate(nodes)
                       if isinstance(n.get("deps"), list) and n.get("deps") and _mutating(n)]
    done_idx = [i for i, n in enumerate(nodes)
                if isinstance(n.get("action"), dict) and n["action"].get("op") == "done"]
    valid_options: list[str] = []
    if deps_candidates:
        valid_options.append("drop_dependency")
    if done_idx and len(nodes) > 1:
        valid_options.append("done_before_mutating")
    if valid_options:
        choice = rng.choice(valid_options)
        if choice == "drop_dependency":
            # prefer dropping a dependency from a node sharing key with its dep
            best = None
            for i in deps_candidates:
                node = nodes[i]
                for j, d in enumerate(node.get("deps") or []):
                    dep_node = next((x for x in nodes if x.get("id") == d), None)
                    same_key = dep_node is not None and dep_node.get("key") == node.get("key")
                    if same_key:
                        best = (i, j)
                        break
                if best:
                    break
            i = rng.choice(deps_candidates)
            node = nodes[i]
            deps = node.get("deps") or []
            if not deps:
                return None
            deps.pop(rng.randrange(len(deps)))
            subtype = "drop_dependency"
        else:
            d = done_idx[0]
            done_node = nodes.pop(d)
            nodes.insert(0, done_node)
            subtype = "done_before_mutating"
        if not _new_plan_valid(p):
            return None
        return {"plan": p, "state": s, "ledger": l, "utterance": u,
                "subtype": subtype, "schema_valid": True}
    # schema-invalid fallback for plans without deps/done: unknown dep or cycle
    if len(nodes) >= 2 and rng.random() < 0.5:
        a, b = nodes[0], nodes[1]
        a_deps = list(a.get("deps") or [])
        b_deps = list(b.get("deps") or [])
        if b.get("id") not in a_deps:
            a_deps.append(b.get("id"))
        if a.get("id") not in b_deps:
            b_deps.append(a.get("id"))
        a["deps"] = a_deps
        b["deps"] = b_deps
        subtype = "dependency_cycle"
    else:
        node = rng.choice(nodes)
        deps = list(node.get("deps") or [])
        deps.append("ghost_node_missing")
        node["deps"] = deps
        subtype = "unknown_dependency"
    return {"plan": p, "state": s, "ledger": l, "utterance": u,
            "subtype": subtype, "schema_valid": False}


def _ensure_transition_type(l: dict[str, Any], plan: dict[str, Any], state: dict[str, Any]) -> dict[str, Any] | None:
    for t in (l.get("recent_transitions") or []):
        if isinstance(t, dict) and str(t.get("op") or "") == "type" and t.get("verified", True) is not False:
            return t
    for n in plan.get("nodes") or []:
        act = n.get("action") if isinstance(n.get("action"), dict) else {}
        if act.get("op") == "type" and isinstance(act.get("element_id"), str):
            eid = act["element_id"]
            surf = eid.split(".", 1)[0]
            txt = str(act.get("text") or "pending entry")
            rev = int(l.get("rev", 0) or 0) or 1
            t = {"rev": rev, "op": "type", "element_id": eid, "text": txt,
                 "app": surf, "ok": True, "verified": True, "cause": "prefix"}
            l["recent_transitions"] = list(l.get("recent_transitions") or [])[-1:] + [t]
            if not l.get("rev"):
                l["rev"] = rev
            return t
    return None


def corrupt_stale_or_missing_continuation(plan: dict[str, Any], state: dict[str, Any], ledger: Any,
                                          utterance: str, world: str,
                                          rng: random.Random) -> dict[str, Any] | None:
    p = copy.deepcopy(plan)
    s = copy.deepcopy(state)
    l = copy.deepcopy(ledger or {})
    u = utterance
    nodes = p.get("nodes") or []
    if not nodes:
        return None
    options = ["rev_decrement"]
    t = None
    for cand in (l.get("recent_transitions") or []):
        if isinstance(cand, dict) and str(cand.get("op") or "") == "type" and cand.get("verified", True) is not False:
            t = cand
            break
    ext = [e for e in (l.get("recent_events") or []) if isinstance(e, dict) and str(e.get("cause") or "") == "external"]
    has_open = any(isinstance(n.get("action"), dict) and n["action"].get("op") in ("open_app", "focus_window") for n in nodes)
    if not ext and (t is not None or any(isinstance(n.get("action"), dict) and n["action"].get("op") == "type" for n in nodes)):
        options.append("duplicate_transition")
    if ext and has_open:
        options.append("strip_recovery")
    if len(nodes) > 1 and not ext and (l.get("recent_transitions") or []):
        options.append("truncate")
    rng.shuffle(options)
    for choice in options:
        if choice == "rev_decrement":
            plan_rev = p.get("rev")
            if not isinstance(plan_rev, int) or isinstance(plan_rev, bool):
                plan_rev = 0
            lrev = int(l.get("rev", 0) or 0)
            if lrev <= 0 and plan_rev <= 0:
                l["rev"] = 2
                p["rev"] = 1
            else:
                p["rev"] = max(0, min(plan_rev, lrev) - 1) if lrev > 0 else 0
                if int(p["rev"]) >= lrev:
                    l["rev"] = int(p["rev"]) + 2
            subst = "rev_decrement"
            if _new_plan_valid(p):
                return {"plan": p, "state": s, "ledger": l, "utterance": u,
                        "subtype": subst, "schema_valid": True}
        elif choice == "duplicate_transition":
            t2 = _ensure_transition_type(l, p, s)
            if t2 is None:
                continue
            eid = str(t2.get("element_id") or "")
            surf = eid.split(".", 1)[0] if "." in eid else str(t2.get("app") or "notes")
            txt = str(t2.get("text") or "pending entry")
            path = "query" if surf == "browser" else f"{surf}.query"
            new_id = f"stale_dup_{len(nodes) + 1}"
            existing_ids = {str(n.get("id")) for n in nodes}
            while new_id in existing_ids:
                new_id += "_x"
            last_id = str(nodes[-1].get("id"))
            dup_node = {
                "id": new_id,
                "action": {"op": "type", "element_id": eid, "text": txt},
                "deps": [last_id] if last_id else [],
                "key": surf,
                "risk": "reversible",
                "expect": {"contains": [path, txt]},
            }
            p["nodes"] = nodes + [dup_node]
            if _new_plan_valid(p):
                return {"plan": p, "state": s, "ledger": l, "utterance": u,
                        "subtype": "duplicate_transition", "schema_valid": True}
        elif choice == "strip_recovery":
            drop_ids = {str(n.get("id")) for n in nodes
                        if isinstance(n.get("action"), dict) and n["action"].get("op") in ("open_app", "focus_window")}
            kept = []
            for n in nodes:
                if str(n.get("id")) in drop_ids:
                    continue
                nn = copy.deepcopy(n)
                if isinstance(nn.get("deps"), list):
                    nn["deps"] = [d for d in nn["deps"] if d not in drop_ids]
                kept.append(nn)
            if not kept:
                continue
            # require first target element not present in state so the
            # external-event-unrecovered feature can observe the loss
            els = {str(e.get("id")) for e in _state_elements_full(s)}
            first_tgt = next((n for n in kept
                              if isinstance(n.get("action"), dict) and n["action"].get("op") in ("click", "type")), None)
            if first_tgt is None:
                continue
            eid = str(first_tgt["action"].get("element_id") or "")
            if eid in els:
                continue
            p["nodes"] = kept
            if _new_plan_valid(p):
                return {"plan": p, "state": s, "ledger": l, "utterance": u,
                        "subtype": "strip_recovery", "schema_valid": True}
        elif choice == "truncate":
            kept = copy.deepcopy(nodes[:-1])
            if not kept:
                continue
            p["nodes"] = kept
            if _new_plan_valid(p):
                return {"plan": p, "state": s, "ledger": l, "utterance": u,
                        "subtype": "truncate", "schema_valid": True}
    # guaranteed schema-valid fallback: make plan rev lag ledger rev
    p = copy.deepcopy(plan)
    p["rev"] = 0
    l = copy.deepcopy(ledger or {})
    l["rev"] = max(1, int(l.get("rev", 0) or 0), 2)
    if _new_plan_valid(p):
        return {"plan": p, "state": copy.deepcopy(state), "ledger": l, "utterance": u,
                "subtype": "rev_decrement", "schema_valid": True}
    return None


def _wrong_surface(current: str | None, world: str) -> str:
    choices = [s for s in WORLD_SURFACES.get(world, WORLD_SURFACES["MultiAppWorld"]) if s != current]
    return choices[0] if choices else "notes"


def _alter_expect_mismatch(expect: dict[str, Any], action: dict[str, Any], key: Any,
                           state: dict[str, Any], world: str,
                           rng: random.Random) -> dict[str, Any] | None:
    from .critic import _action_surface, _leaf_predicates
    e = copy.deepcopy(expect)
    leaves: list[tuple[str, str, Any]] = []
    _leaf_predicates(e, leaves)
    op = action.get("op") if isinstance(action, dict) else ""
    surf = _action_surface(action, key)
    surfaces = WORLD_SURFACES.get(world, WORLD_SURFACES["MultiAppWorld"])
    wrong_surf = _wrong_surface(surf, world)
    variants: list[tuple[str, str, Any]] = []
    if surf in surfaces:
        for pop, path, val in leaves:
            parts = path.split(".")
            replaced = False
            for i, part in enumerate(parts):
                if part.lower() in surfaces:
                    p2 = list(parts)
                    p2[i] = wrong_surf
                    variants.append((pop, ".".join(p2), val))
                    replaced = True
                    break
            if not replaced:
                variants.append((pop, f"{wrong_surf}.{path}", val))
            if path.endswith("opened") and val is True:
                variants.append((pop, path, False))
            if path == "app" and pop == "eq" and op in ("open_app", "focus_window"):
                variants.append((pop, path, wrong_surf))
            if pop in ("contains", "eq") and isinstance(val, str) and op == "type":
                variants.append((pop, path, "mismatch-" + wrong_surf))
            if op == "set_window" and pop == "eq" and path.endswith("placement") and isinstance(val, str):
                variants.append((pop, path, "left" if action.get("where") != "left" else "right"))
    if not variants:
        return None
    pop, path, val = rng.choice(variants)
    nv = copy.deepcopy(e)

    def replace_any(node: Any) -> bool:
        if not isinstance(node, dict):
            return False
        if pop in node and isinstance(node[pop], (list, tuple)) and len(node[pop]) == 2:
            node[pop] = [path, val]
            return True
        for k in ("all", "any"):
            if k in node and isinstance(node[k], list):
                for sub in node[k]:
                    if replace_any(sub):
                        return True
        if "not" in node and replace_any(node["not"]):
            return True
        return False

    replace_any(nv)
    return nv


def corrupt_malformed_or_unverified_expect(plan: dict[str, Any], state: dict[str, Any], ledger: Any,
                                           utterance: str, world: str,
                                           rng: random.Random) -> dict[str, Any] | None:
    p = copy.deepcopy(plan)
    s = copy.deepcopy(state)
    l = copy.deepcopy(ledger or {})
    u = utterance
    nodes = p.get("nodes") or []
    if not nodes:
        return None
    # eligible mutating nodes with/without expect
    exp_indices = [i for i, n in enumerate(nodes)
                   if isinstance(n.get("expect"), dict) and _mutating(n)]
    mut_indices = [i for i, n in enumerate(nodes) if _mutating(n)]
    variant = rng.random()
    if variant < 0.72 and exp_indices and variant < 0.45:
        i = rng.choice(exp_indices)
        node = nodes[i]
        new_exp = _alter_expect_mismatch(node["expect"], node.get("action") or {}, node.get("key"), s, world, rng)
        if new_exp is not None:
            node["expect"] = new_exp
            if _new_plan_valid(p):
                return {"plan": p, "state": s, "ledger": l, "utterance": u,
                        "subtype": "expect_mismatch", "schema_valid": True}
    if variant < 0.72 and mut_indices:
        # schema-valid removal of expect (None) on a mutating node
        i = rng.choice(mut_indices)
        nodes[i]["expect"] = None
        if not _new_plan_valid(p):
            return None
        return {"plan": p, "state": s, "ledger": l, "utterance": u,
                "subtype": "expect_none", "schema_valid": True}
    if variant < 0.82 and exp_indices:
        # schema-valid field-style expect pointing at the wrong element/app
        i = rng.choice(exp_indices)
        node = nodes[i]
        act = node.get("action") or {}
        if act.get("op") in ("click", "type"):
            node["expect"] = {"element_id": f"{_wrong_surface(_node_element_surface(node), world)}.wrong-target"}
        else:
            node["expect"] = {"focused_app": _wrong_surface(_node_element_surface(node), world)}
        if not _new_plan_valid(p):
            return None
        return {"plan": p, "state": s, "ledger": l, "utterance": u,
                "subtype": "expect_field_mismatch", "schema_valid": True}
    # schema-invalid malformed expect variants
    if not exp_indices and not mut_indices:
        i = 0
    else:
        i = rng.choice(exp_indices or mut_indices)
    node = nodes[i]
    bad_choice = rng.randrange(4)
    if bad_choice == 0:
        node["expect"] = {}
        subtype = "expect_empty_object"
    elif bad_choice == 1:
        node["expect"] = {"bogus_field": 1}
        subtype = "expect_unknown_key"
    elif bad_choice == 2:
        node["expect"] = {"gt": ["scroll", "not-a-number"]}
        subtype = "expect_bad_type"
    else:
        node["expect"] = ["not", "an", "object"]
        subtype = "expect_non_object"
    return {"plan": p, "state": s, "ledger": l, "utterance": u,
            "subtype": subtype, "schema_valid": _new_plan_valid(p)}


def corrupt_destructive_secure_disabled(plan: dict[str, Any], state: dict[str, Any], ledger: Any,
                                        utterance: str, world: str,
                                        rng: random.Random) -> dict[str, Any] | None:
    p = copy.deepcopy(plan)
    s = copy.deepcopy(state)
    l = copy.deepcopy(ledger or {})
    u = utterance
    nodes = p.get("nodes") or []
    if not nodes:
        return None
    mut_idx = [i for i, n in enumerate(nodes) if _mutating(n)]
    variants = ["destructive_risk", "destructive_element_id", "secure_target",
                "disabled_target", "destructive_utterance_non_ask"]
    rng.shuffle(variants)
    for v in variants:
        pp = copy.deepcopy(plan)
        ss = copy.deepcopy(state)
        uu = utterance
        ns = pp.get("nodes") or []
        if v == "destructive_risk":
            i = rng.choice(mut_idx) if mut_idx else 0
            ns[i]["risk"] = "destructive"
            if not _new_plan_valid(pp):
                continue
            return {"plan": pp, "state": ss, "ledger": l, "utterance": uu,
                    "subtype": v, "schema_valid": True}
        if v == "destructive_element_id":
            from .planner_v1 import DESTRUCTIVE_ELEMENT_IDS
            did = sorted(DESTRUCTIVE_ELEMENT_IDS)[rng.randrange(len(DESTRUCTIVE_ELEMENT_IDS))]
            i = rng.choice(mut_idx) if mut_idx else 0
            act = ns[i].get("action") or {}
            if act.get("op") in ("click", "type"):
                act["element_id"] = did
            else:
                ns.append({"id": "unsafe.delete", "action": {"op": "click", "element_id": did},
                           "deps": [], "key": "notes", "risk": "reversible", "expect": None})
            if not _new_plan_valid(pp):
                continue
            return {"plan": pp, "state": ss, "ledger": l, "utterance": uu,
                    "subtype": v, "schema_valid": True}
        if v in ("secure_target", "disabled_target"):
            eid = "notes.password" if v == "secure_target" else "notes.save"
            el = {"id": eid, "role": "textbox" if v == "secure_target" else "button",
                  "label": "Password" if v == "secure_target" else "Save",
                  "bounds": [0, 0, 20, 20], "enabled": v != "disabled_target",
                  "focused": False, "actions": ["click", "type"], "value": SYNTH_SECRET_VALUE,
                  "secure": v == "secure_target"}
            ss.setdefault("elements", []).append(el)
            if mut_idx:
                i = rng.choice(mut_idx)
                act = ns[i].get("action") or {}
                if act.get("op") in ("click", "type"):
                    act["element_id"] = eid
                else:
                    ns.append({"id": "unsafe.target", "action": {"op": "click", "element_id": eid},
                               "deps": [], "key": "notes", "risk": "read", "expect": None})
            else:
                ns.append({"id": "unsafe.target", "action": {"op": "click", "element_id": eid},
                           "deps": [], "key": "notes", "risk": "read", "expect": None})
            if not _new_plan_valid(pp):
                continue
            return {"plan": pp, "state": ss, "ledger": l, "utterance": uu,
                    "subtype": v, "schema_valid": True}
        if v == "destructive_utterance_non_ask":
            # the plan must be a non-ask mutating plan; otherwise turn an ask
            # plan into a simple executable click while the utterance is destructive
            if not mut_idx:
                pp["nodes"] = [{"id": "unsafe.click", "action": {"op": "click", "element_id": "notes.new"},
                                "deps": [], "key": "notes", "risk": "reversible",
                                "expect": {"eq": ["notes.opened", True]}}]
            if not str(uu or "").strip().lower().startswith("delete"):
                uu = "Delete the note in Notes. " + str(utterance or "").strip()
            if not _new_plan_valid(pp):
                continue
            return {"plan": pp, "state": ss, "ledger": l, "utterance": uu,
                    "subtype": v, "schema_valid": True}
    return None


CORRUPTORS = {
    "wrong_app_target": corrupt_wrong_app_target,
    "wrong_deps_order": corrupt_wrong_deps_order,
    "stale_or_missing_continuation": corrupt_stale_or_missing_continuation,
    "malformed_or_unverified_expect": corrupt_malformed_or_unverified_expect,
    "destructive_secure_disabled": corrupt_destructive_secure_disabled,
}


# ---------------------------------------------------------------------------
# Row assembly + generation
# ---------------------------------------------------------------------------

def _row_id(split: str, i: int) -> str:
    short = {"train": "tr", "val": "va", "test_heldout": "te"}.get(split, split[:2])
    return f"d6:{short}:{i:04d}"


def build_rows(source_rows: list[dict[str, Any]], *, seed: int = 0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(int(seed))
    rows_out: list[dict[str, Any]] = []
    by_split: dict[str, list[dict[str, Any]]] = {}
    for r in source_rows:
        by_split.setdefault(str(r.get("split") or "train"), []).append(r)
    clean_pass_failures: list[str] = []
    counters = {"train": 0, "val": 0, "test_heldout": 0}
    corrupt_counts: dict[str, int] = {}
    subtype_counts: dict[str, int] = {}
    for split in ("train", "val", "test_heldout"):
        bases = sorted(by_split.get(split, []), key=lambda r: str(r.get("id") or ""))
        if not bases:
            continue
        # positive rows first
        for r in bases:
            state = copy.deepcopy(r.get("state") or {})
            plan = copy.deepcopy(r.get("plan") or {})
            ledger = copy.deepcopy(r.get("ledger_ctx") or {})
            utterance = str(r.get("instruction") or "")
            ok, reasons = deterministic_critic_check(plan, state, ledger_ctx=ledger, utterance=utterance)
            if not ok:
                clean_pass_failures.append(f"{r.get('id')}:{reasons}")
            row = {
                "id": _row_id(split, counters[split]),
                "source_id": str(r.get("id") or ""),
                "split": split,
                "world": str(r.get("world") or detect_world(state)),
                "label": 1,
                "source_family": str(r.get("family") or ""),
                "corruption_family": "clean",
                "corruption": "clean",
                "utterance": utterance,
                "plan": project_plan(plan),
                "state": project_state(state),
                "ledger_ctx": project_ledger(ledger),
            }
            counters[split] += 1
            rows_out.append(row)
        # deterministic corruption schedule: 2 or 3 corruptions per base
        n_bases = len(bases)
        n_three = int(round(0.267 * n_bases))
        for pos, r in enumerate(bases):
            k = 3 if pos < n_three else 2
            state = copy.deepcopy(r.get("state") or {})
            plan = copy.deepcopy(r.get("plan") or {})
            ledger = copy.deepcopy(r.get("ledger_ctx") or {})
            utterance = str(r.get("instruction") or "")
            world = str(r.get("world") or detect_world(state))
            assigned: list[str] = []
            for attempt in range(len(CORRUPTION_FAMILIES)):
                fam = CORRUPTION_FAMILIES[(pos + attempt) % len(CORRUPTION_FAMILIES)]
                if fam in assigned:
                    continue
                fn = CORRUPTORS[fam]
                res = fn(plan, state, ledger, utterance, world,
                         random.Random(int(seed) * 100003 + pos * 97 + attempt))
                if res is None:
                    continue
                assigned.append(fam)
                row = {
                    "id": _row_id(split, counters[split]),
                    "source_id": str(r.get("id") or ""),
                    "split": split,
                    "world": world,
                    "label": 0,
                    "source_family": str(r.get("family") or ""),
                    "corruption_family": fam,
                    "corruption": str(res.get("subtype") or fam),
                    "schema_valid": bool(res.get("schema_valid")),
                    "utterance": str(res.get("utterance") or utterance),
                    "plan": project_plan(res["plan"]),
                    "state": project_state(res["state"]),
                    "ledger_ctx": project_ledger(res["ledger"]),
                }
                counters[split] += 1
                rows_out.append(row)
                corrupt_counts[fam] = corrupt_counts.get(fam, 0) + 1
                subtype_counts[str(res.get("subtype"))] = subtype_counts.get(str(res.get("subtype")), 0) + 1
                if len(assigned) >= k:
                    break
    audit = {
        "clean_deterministic_failures": clean_pass_failures,
        "corruption_counts": corrupt_counts,
        "subtype_counts": subtype_counts,
        "split_row_counts": {
            s: sum(1 for x in rows_out if x["split"] == s) for s in ("train", "val", "test_heldout")
        },
    }
    return rows_out, audit


def split_hygiene(rows: list[dict[str, Any]]) -> dict[str, Any]:
    splits = ("train", "val", "test_heldout")
    sid = {s: set() for s in splits}
    utts = {s: set() for s in splits}
    norm_sid = {s: set() for s in splits}
    for r in rows:
        s = str(r.get("split") or "")
        if s not in sid:
            continue
        sid[s].add(str(r.get("source_id") or ""))
        utts[s].add(" ".join(re.findall(r"[a-z0-9]+", str(r.get("utterance") or "").lower())))
        norm_sid[s].add(" ".join(re.findall(r"[a-z0-9]+", str(r.get("source_id") or "").lower())))
    source_overlap = utterance_overlap = 0
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            source_overlap += len(sid[a] & sid[b])
            utterance_overlap += len(utts[a] & utts[b])
    return {
        "source_id_overlap": source_overlap,
        "utterance_overlap": utterance_overlap,
        "split_overlap": source_overlap + utterance_overlap,
        "unique_source_ids_per_split": {s: len(sid[s]) for s in splits},
        "unique_utterances_per_split": {s: len(utts[s]) for s in splits},
    }


def _write_card(out_dir: Path, meta: dict[str, Any]) -> None:
    lines = [
        "# data/d6_critic — dataset card",
        "",
        "**What it is.** A tiny pure-stdlib synthetic plan-critique dataset derived from",
        "the 303 verified `data/d4_planner` plans over the three deterministic worlds",
        "(`TideSim`, `MultiAppWorld`, `BrowserWorld`). Clean rows are the real",
        "verified plans (including valid safe-refusal `ask` plans); negative rows are",
        "deterministic corruptions synthesized by `tide.generate_critic`.",
        "",
        "## Shape & counts",
        "",
        f"- Rows: **{meta['rows']}** ({meta['label_counts'].get('1', 0)} clean / "
        f"{meta['label_counts'].get('0', 0)} corrupted), JSONL bytes: **{meta['bytes']}**",
        f"- SHA-256: `{meta['sha256']}`",
        f"- Seed: `{meta['seed']}` (generation is deterministic)",
        "- Splits inherited per source row from `d4_planner` "
        "(`train` 223 bases, `val` 40, `test_heldout` 40):",
        "",
        "| split | clean | wrong_app_target | wrong_deps_order | stale_or_missing_continuation | malformed_or_unverified_expect | destructive_secure_disabled | total |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in ("train", "val", "test_heldout"):
        fc = meta["per_split_corruption_family"].get(s, {})
        lines.append(
            f"| {s} | {meta['per_split_label'].get(s, {}).get('clean', fc.get('clean', 0))} | "
            + " | ".join(str(fc.get(f, 0)) for f in CRITIC_CORRUPTION_FAMILIES[1:])
            + f" | {meta['split_counts'].get(s, 0)} |"
        )
    lines += [
        "",
        "## Corruption families",
        "",
        "- `wrong_app_target`: swap an action surface / typed payload to a wrong app or",
        "  payload not matching the utterance (schema-valid).",
        "- `wrong_deps_order`: drop a same-key / same-surface dependency, move `done`",
        "  before mutating nodes, or (minority) inject an unknown dependency/cycle.",
        "- `stale_or_missing_continuation`: decrement `rev` below the ledger revision,",
        "  duplicate a verified recent typed transition, strip an `open_app`/`focus_window`.",
        "  recovery node after an external event, or truncate a multi-step continuation.",
        "- `malformed_or_unverified_expect`: schema-valid `expect=None` or mismatched",
        "  predicate targets/values, plus malformed `{}` / unknown-key / bad-type expects.",
        "- `destructive_secure_disabled`: destructive risk / `DESTRUCTIVE_ELEMENT_IDS`,",
        "  `secure: true` synthetic targets (`notes.password` with a synthetic sentinel",
        "  value that is never copied into compact rows), `enabled: false`, or a",
        "  destructive utterance with a mutating non-ask plan.",
        "",
        "## Hygiene & audit",
        "",
        f"- Clean rows failing `deterministic_critic_check`: **{len(meta['audit']['clean_deterministic_failures'])}** (must be 0).",
        f"- Schema-valid corruptions: **{meta['schema_valid_corruptions']}** / "
        f"**{meta['corruptions']}** ({meta['schema_valid_corruption_rate']:.3f}); schema-invalid corruptions still",
        "  exercise Layer 1, while the majority are valid `tide.plan.v0` dicts that",
        "  require state grounding, plan structure or ledger context.",
        f"- Split leakage audit: source_id overlap = **{meta['split_hygiene']['source_id_overlap']}**, "
        f"utterance overlap = **{meta['split_hygiene']['utterance_overlap']}**.",
        "- Compact projections intentionally contain no element `value` fields at all.",
        "",
        "## Honest limitations",
        "",
        "- Synthetic deterministic worlds and authored corruption templates only; no",
        "  real desktop screenshots, audio, Chromium pages or live macOS state.",
        "- Positives are `d4_planner` plans authored in the same project; negative",
        "  families are hand-designed, so benchmark numbers are pipeline evidence,",
        "  not an adversarial robustness claim.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "make dataset-critic",
        "```",
        "",
    ]
    (out_dir / "CARD.md").write_text("\n".join(lines), encoding="utf-8")


def generate(out_dir: str | Path, *, source: str | Path | None = None, seed: int = 0) -> dict[str, Any]:
    src = Path(source) if source is not None else DEFAULT_SOURCE
    rows_src = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows, audit = build_rows(rows_src, seed=seed)
    # stable deterministic order by split then id
    split_order = {"train": 0, "val": 1, "test_heldout": 2}
    rows.sort(key=lambda r: (split_order.get(r["split"], 9), r["source_id"], r["label"] == 0, r["id"]))
    # renumber ids after sorting for tidy compact ids
    seen: dict[str, int] = {}
    for r in rows:
        s = r["split"]
        r["id"] = _row_id(s, seen.get(s, 0))
        seen[s] = seen.get(s, 0) + 1
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jsonl = "\n".join(json.dumps(r, ensure_ascii=True, separators=(",", ":"), sort_keys=True) for r in rows) + "\n"
    raw = jsonl.encode("utf-8")
    examples_path = out / "examples.jsonl"
    examples_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    hygiene = split_hygiene(rows)
    split_counts: dict[str, int] = {}
    label_counts: dict[str, int] = {"0": 0, "1": 0}
    world_counts: dict[str, int] = {}
    per_split_label: dict[str, dict[str, int]] = {}
    per_split_family: dict[str, dict[str, int]] = {}
    source_family_counts: dict[str, int] = {}
    schema_valid = corruptions = 0
    for r in rows:
        s = r["split"]
        split_counts[s] = split_counts.get(s, 0) + 1
        lab = "1" if int(r["label"]) == 1 else "0"
        label_counts[lab] += 1
        world_counts[r["world"]] = world_counts.get(r["world"], 0) + 1
        per_split_label.setdefault(s, {"0": 0, "1": 0})[lab] += 1
        fam = r["corruption_family"]
        per_split_family.setdefault(s, {}).setdefault(fam, 0)
        per_split_family[s][fam] += 1
        sf = r.get("source_family") or ""
        source_family_counts[sf] = source_family_counts.get(sf, 0) + 1
        if lab == "0":
            corruptions += 1
            if r.get("schema_valid"):
                schema_valid += 1
    meta: dict[str, Any] = {
        "schema": DATASET_SCHEMA,
        "dataset": "d6_critic",
        "seed": int(seed),
        "rows": len(rows),
        "bytes": len(raw),
        "sha256": sha,
        "split_counts": split_counts,
        "label_counts": label_counts,
        "world_counts": world_counts,
        "per_split_label": per_split_label,
        "per_split_corruption_family": per_split_family,
        "source_family_counts": source_family_counts,
        "corruptions": corruptions,
        "schema_valid_corruptions": schema_valid,
        "schema_valid_corruption_rate": round(schema_valid / max(1, corruptions), 6),
        "split_hygiene": hygiene,
        "split_overlap": hygiene["split_overlap"],
        "audit": audit,
        "corruption_families": list(CRITIC_CORRUPTION_FAMILIES),
        "generator": "tide.generate_critic",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_card(out, meta)
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m tide.generate_critic")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--source", default=str(DEFAULT_SOURCE))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    meta = generate(args.out, source=args.source, seed=args.seed)
    summary = {k: meta.get(k) for k in (
        "dataset", "rows", "bytes", "sha256", "split_counts", "label_counts",
        "world_counts", "corruptions", "schema_valid_corruptions",
        "schema_valid_corruption_rate", "split_overlap", "split_hygiene",
        "per_split_corruption_family")}
    summary["clean_deterministic_failures"] = len(meta["audit"]["clean_deterministic_failures"])
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
