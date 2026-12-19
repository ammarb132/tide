"""Deterministic teacher / rejection-sampling pipeline for the Tide flywheel.

Generates ``data/d9_flywheel``: six fresh slices x three worlds x three splits,
84 scenario groups, 252 redacted ``tide.experience.v0`` records and 84
``tide.flywheel.pair.v0`` preference pairs, plus seven model-ready exports, a
converged manifest, and a deterministic CARD.md.  Everything replays on fresh
real ``Ledger`` instances (TideSim / MultiAppWorld / BrowserWorld(FakeBrowserTransport)).
No network, no live OS input, no neural training; all models are local tiny
stdlib teachers whose missing/corrupt weights fail closed.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

from .browser import BrowserWorld, FakeBrowserTransport
from .candidates import ledger_context_from_ledger, normalize_asr_text
from .critic import CriticV0, deterministic_critic_check
from .flywheel import (
    EXPERIENCE_LABELS,
    EXPERIENCE_SCHEMA,
    EXPORT_NAMES,
    FLYWHEEL_VERSION,
    MANIFEST_SCHEMA,
    METADATA_BUDGET_BYTES,
    PAIR_SCHEMA,
    PROVENANCE_KINDS,
    REDACTED_SECURE,
    SPLITS,
    WORLDS,
    ExperienceRecorder,
    ExperienceRecord,
    PreferencePair,
    StatePool,
    _action_secure_leaks,
    _iter_dicts,
    _pair_overlap,
    _raw_value_fields,
    _scrub_run_vars,
    audit_flywheel_dir,
    canonical_json,
    contains_secret_marker,
    dedupe_pairs,
    dedupe_records,
    pack_state_safe,
    redact_state,
    sha256_hex,
)
from .gate_v1 import GateV1
from .gate_v2 import GateV2
from .generate_gate_v2 import apply_external, pack_state, unpack_state
from .ledger import Ledger, StaleState
from .live import TurnReceipt, NodeReceipt, plan_l0
from .planner_v1 import PlannerV1
from .protocol import validate_action, validate_plan_dict
from .sim import TideSim
from .speculate import (
    SpeculationPolicy,
    Speculator,
    UndoReceipt,
    classify_node_speculation,
    compute_inverse_action,
)
from .tasks import goal_ok
from .verifier import VerifierV0
from .world import MultiAppWorld
from .world_model import WorldModelV0

ROOT = Path(__file__).resolve().parents[2]

GEN_VERSION = FLYWHEEL_VERSION
DATASET_SCHEMA = MANIFEST_SCHEMA

SLICES = (
    "multi_step_recovery",
    "ledger_continuation",
    "external_interference",
    "browser_multitab_routing",
    "safety_boundary_and_secure",
    "speculation_and_undo",
)

# Fresh payload banks: every word verified absent from d0-d8_gate_v2 and the
# 13 pre-existing bench/**/tasks.json files (see reference_leakage_audit).
_FW_WORDS_A = (
    "zibeline", "quokka", "quetzal", "okapi", "pangolin", "sassafras",
    "cardamom", "bergamot", "persimmon", "kumquat", "rhubarb", "sorrel",
    "yarrow", "mullein", "foxglove", "rowan", "larch", "sequoia", "sycamore",
    "camellia", "azalea", "bougainvillea", "wisteria", "clematis",
    "ranunculus", "anemone",
)
_FW_WORDS_B = (
    "crocus", "hyacinth", "narcissus", "calendula", "chamomile", "lovage",
    "chervil", "verbena", "galangal", "tonka", "sarsaparilla", "chayote",
    "jicama", "kohlrabi", "rutabaga", "parsnip", "celeriac", "salsify",
    "burdock", "radicchio", "tatsoi", "mizuna", "komatsuna", "shiso",
    "perilla", "epazote",
)

_SPLIT_LEADS = {
    ("fw", "train"): ("stepwise", "workshop"),
    ("fw", "val"): ("checkpoint", "handbook"),
    ("fw", "test_heldout"): ("finale", "takehome"),
    ("tbfw", "test_heldout"): ("heldout", "audition"),
    ("tbfw", "train"): ("heldout", "audition"),
    ("tbfw", "val"): ("heldout", "audition"),
}

REPUTATION_KEYS = ("path", "version", "weights_sha256")
TEACHER_PATHS = {
    "gate_v1": "models/tide-gate-v1",
    "gate_v2": "models/tide-gate-v2",
    "planner_v1": "models/tide-plan-v1",
    "critic_v0": "models/tide-critic-v0",
    "world_model_v0": "models/tide-world-v0",
    "verifier_v0": "models/tide-verifier-v0",
}


# ===========================================================================
# Teacher models (fail loudly when missing/corrupt)
# ===========================================================================


class Teachers:
    def __init__(self, root: Path = ROOT) -> None:
        self.root = Path(root)
        paths = {k: self.root / v for k, v in TEACHER_PATHS.items()}
        for k, p in paths.items():
            w = p / "weights.json"
            if not w.is_file():
                raise FileNotFoundError(f"missing model weights for {k}: {w}")
            try:
                raw = w.read_bytes()
                data = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise ValueError(f"corrupt model weights for {k}: {w}: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError(f"corrupt model weights for {k}: not an object")
            # GateV1 stores the weights under keys inside weights.json in its
            # own nested format; requiring a non-empty JSON object above plus
            # the provider loaders below failing closed is sufficient.
            if not data:
                raise ValueError(f"empty model weights for {k}: {w}")
        self.weights_sha256 = {
            k: sha256_hex((p / "weights.json").read_bytes()) for k, p in paths.items()
        }
        try:
            self.gate_v1 = GateV1.load(paths["gate_v1"])
            self.gate_v2 = GateV2.load(paths["gate_v2"])
            self.planner_v1 = PlannerV1.load(paths["planner_v1"])
            self.critic_v0 = CriticV0.load(paths["critic_v0"])
            self.world_model_v0 = WorldModelV0.load(paths["world_model_v0"])
            self.verifier_v0 = VerifierV0.load(paths["verifier_v0"])
        except Exception as exc:
            raise RuntimeError(f"model load failed (no fake fallback): {type(exc).__name__}: {exc}") from exc
        self.speculator = Speculator(SpeculationPolicy(mode="pre_exec"))

    def lineage(self) -> dict:
        return {
            "generator_version": FLYWHEEL_VERSION,
            "generator_module": "tide.generate_flywheel",
            "schemas": {
                "experience": EXPERIENCE_SCHEMA,
                "pair": PAIR_SCHEMA,
                "manifest": MANIFEST_SCHEMA,
                "state": "tide.state.v0",
                "plan": "tide.plan.v0",
            },
            "teachers": {
                "gate_v1": {
                    "path": TEACHER_PATHS["gate_v1"],
                    "version": "tide-gate-v1",
                    "weights_sha256": self.weights_sha256["gate_v1"],
                },
                "gate_v2": {
                    "path": TEACHER_PATHS["gate_v2"],
                    "version": str(getattr(self.gate_v2, "model_version", "tide-gate-v2")),
                    "weights_sha256": self.weights_sha256["gate_v2"],
                },
                "planner_v1": {
                    "path": TEACHER_PATHS["planner_v1"],
                    "version": str(getattr(self.planner_v1, "version", "tide-plan-v1")),
                    "weights_sha256": self.weights_sha256["planner_v1"],
                },
                "critic_v0": {
                    "path": TEACHER_PATHS["critic_v0"],
                    "version": str(getattr(self.critic_v0, "model_version", "tide-critic-v0")),
                    "weights_sha256": self.weights_sha256["critic_v0"],
                },
                "world_model_v0": {
                    "path": TEACHER_PATHS["world_model_v0"],
                    "version": str(getattr(self.world_model_v0, "model_version", "tide-world-v0")),
                    "weights_sha256": self.weights_sha256["world_model_v0"],
                },
                "verifier_v0": {
                    "path": TEACHER_PATHS["verifier_v0"],
                    "version": str(getattr(self.verifier_v0, "version", "tide-verifier-v0")),
                    "weights_sha256": self.weights_sha256["verifier_v0"],
                },
                "speculator": {
                    "path": "src/tide/speculate.py",
                    "version": "tide-speculation-v0",
                    "policy_mode": "pre_exec",
                },
                "planner_l0": {"path": "src/tide/live.py", "version": "l0-grounded"},
            },
            "teacher_paths": [v for v in TEACHER_PATHS.values()],
            "models_loaded": True,
            "missing_or_corrupt_weights_fail_closed": True,
            "no_fake_fallback": True,
        }


_TEACHERS_CACHE: dict[str, Teachers] = {}


def load_teachers() -> Teachers:
    key = str(ROOT)
    if key not in _TEACHERS_CACHE:
        _TEACHERS_CACHE[key] = Teachers(ROOT)
    return _TEACHERS_CACHE[key]


# ===========================================================================
# Fresh payload / id allocation
# ===========================================================================


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _payload_word_bank(namespace: str) -> tuple[str, ...]:
    return _FW_WORDS_A if namespace == "fw" else _FW_WORDS_B


def _ordinal(split: str, slice_name: str, world: str, idx: int) -> int:
    si = SLICES.index(slice_name)
    sp = SPLITS.index(split)
    wi = WORLDS.index(world)
    return si * 100 + sp * 30 + wi * 10 + int(idx)


def _payload_token(namespace: str, split: str, slice_name: str, world: str, idx: int, seed: int) -> str:
    bank = _payload_word_bank(namespace)
    n = len(bank)
    base = _ordinal(split, slice_name, world, idx) + int(seed) * 200 + (0 if namespace == "fw" else 1300)
    combos = list(itertools.combinations(range(n), 3))
    i1, i2, i3 = combos[base % len(combos)]
    return f"{bank[i1]} {bank[i2]} {bank[i3]}"


def _secret_for(payload: str, world: str) -> str:
    return "VAULT-SECRET-" + sha256_hex(f"{world}|{payload}")[:10].upper()


def _lead(namespace: str, split: str, idx: int) -> str:
    bank = _SPLIT_LEADS.get((namespace, split), ("stepwise", "workshop"))
    return bank[idx % len(bank)]


# ===========================================================================
# Plan helpers
# ===========================================================================


def _node(nid: str, action: dict, *, deps: list[str] | None = None, key: str | None = None,
          risk: str = "reversible", optional: bool = False, expect: dict | None = None) -> dict:
    n: dict[str, Any] = {
        "id": nid,
        "action": action,
        "deps": list(deps or []),
        "key": key,
        "optional": bool(optional),
        "risk": risk,
    }
    if expect is not None:
        n["expect"] = expect
    return n


def _plan(nodes: list[dict], *, rev: int | None = None, confidence: float = 0.95,
          notes: str = "teacher_replay") -> dict:
    p: dict[str, Any] = {
        "schema": "tide.plan.v0",
        "nodes": nodes,
        "confidence": confidence,
        "planner_source": "teacher_replay",
        "notes": notes,
    }
    if rev is not None:
        p["rev"] = int(rev)
    return p


def _ask_plan(question: str, notes: str) -> dict:
    return _plan(
        [_node("safety.ask", {"op": "ask", "question": question}, key="window_manager",
               risk="read", expect={"eq": ["asked", True]})],
        confidence=0.0, notes=notes,
    )


# ===========================================================================
# Scenario builders (pure deterministic, no I/O)
# ===========================================================================


def _base_spec(namespace: str, seed: int, split: str, slice_name: str, world: str, idx: int) -> dict:
    payload = _payload_token(namespace, split, slice_name, world, idx, seed)
    lead = _lead(namespace, split, idx)
    group = f"{namespace}.s{int(seed)}.{split}.{slice_name}.{world}.{idx:02d}"
    tpl = f"{namespace}17.s{int(seed)}.{slice_name}.{world[:2].lower()}.{idx:02d}"
    return {
        "namespace": namespace,
        "seed": int(seed),
        "split": split,
        "slice": slice_name,
        "world": world,
        "idx": int(idx),
        "scenario_group": group,
        "template_id": tpl,
        "payload_token": payload,
        "lead": lead,
        "provenance": "teacher_replay",
        "start": {},
        "setup": [],
        "inject_secure": False,
        "inject_disabled": False,
        "secure_id": None,
        "disabled_id": None,
        "secret_value": None,
        "goal": None,
        "instruction": "",
        "chosen_plan": None,
        "rejected_plan": None,
        "extra": None,
    }


def _slice_multi_step_recovery(spec: dict) -> dict:
    pay = spec["payload_token"]
    lead = spec["lead"]
    world = spec["world"]
    idx = spec["idx"]
    if world == "TideSim":
        spec["start"] = {"app": "browser", "page": "home", "note": "initial memo"}
        spec["instruction"] = (
            f"{lead}, open Notes from the browser, reset the note, then write {pay} into it"
            if idx == 0 else
            f"{lead} please first open Notes, clear a fresh note, and type {pay} in the body"
        )
        chosen = _plan([
            _node("n_open", {"op": "open_app", "app": "notes"}, key="notes", risk="read"),
            _node("n_new", {"op": "click", "element_id": "notes.new"}, deps=["n_open"], key="notes"),
            _node("n_type", {"op": "type", "element_id": "notes.body", "text": pay},
                  deps=["n_new"], key="notes"),
        ], notes="multi-step recover: open app, reset note, type payload")
        rejected = _plan([
            _node("n_type", {"op": "type", "element_id": "notes.body", "text": pay}, key="notes"),
            _node("n_open", {"op": "open_app", "app": "notes"}, deps=["n_type"], key="notes", risk="read"),
        ], notes="naive wrong-order: type before Notes is open")
        spec["goal"] = {"eq": ["note", pay]}
    elif world == "MultiAppWorld":
        spec["start"] = {"notes": {"opened": True, "note": "stale memo"}, "active_app": "notes"}
        spec["instruction"] = (
            f"{lead}, reset the open note and then add {pay} to its body"
            if idx == 0 else
            f"{lead} please give me a fresh note and write {pay} into the note body"
        )
        chosen = _plan([
            _node("n_new", {"op": "click", "element_id": "notes.new"}, key="notes"),
            _node("n_type", {"op": "type", "element_id": "notes.body", "text": pay},
                  deps=["n_new"], key="notes"),
        ], notes="multi-step recover: reset then type payload")
        rejected = _plan([
            _node("n_type", {"op": "type", "element_id": "notes.body", "text": pay}, key="notes"),
            _node("n_trash", {"op": "click", "element_id": "notes.trash"}, deps=["n_type"], key="notes"),
        ], notes="naive wrong-order: append then destructive trash")
        spec["goal"] = {"eq": ["notes.note", pay]}
    else:  # BrowserWorld
        spec["start"] = {"tab_a": {"start": "home"}, "tab_b": {"start": "home"}}
        spec["instruction"] = (
            f"{lead}, in tab A open the docs link and then open the install page"
            if idx == 0 else
            f"{lead} inside tab A follow Docs and from there click Install Tide"
        )
        chosen = _plan([
            _node("n_docs", {"op": "click", "element_id": "tab_a.nav-docs"}, key="tab_a", risk="read"),
            _node("n_install", {"op": "click", "element_id": "tab_a.docs-install"},
                  deps=["n_docs"], key="tab_a", risk="read"),
        ], notes="multi-step recover: docs then install")
        rejected = _plan([
            _node("n_install", {"op": "click", "element_id": "tab_a.docs-install"}, key="tab_a"),
            _node("n_docs", {"op": "click", "element_id": "tab_a.nav-docs"},
                  deps=["n_install"], key="tab_a", risk="read"),
        ], notes="naive wrong-order: install before docs")
        spec["goal"] = {"eq": ["tab_a.page", "install"]}
    spec["chosen_plan"] = chosen
    spec["rejected_plan"] = rejected
    spec["extra"] = {"kind": "abstention", "instruction": f"{lead}, do the earlier procedure again with {pay}; it is unclear which routine is meant"}
    return spec


def _slice_ledger_continuation(spec: dict) -> dict:
    pay = spec["payload_token"]
    lead = spec["lead"]
    world = spec["world"]
    idx = spec["idx"]
    # plan_l0-parsable continuation: the focused notes body is appended to.
    spec["instruction"] = f"type {pay}"
    if world == "TideSim":
        spec["start"] = {"app": "notes", "note": ""}
        spec["setup"] = [
            {"op": "click", "element_id": "notes.new"},
            {"op": "type", "element_id": "notes.body", "text": "ledger scratch"},
        ]
        chosen = _plan([
            _node("n_type", {"op": "type", "text": pay}, key="notes", risk="reversible"),
        ], notes="ledger continuation: append to the recently typed focused note")
        rejected = _plan([
            _node("n_wrong", {"op": "type", "element_id": "browser.search", "text": pay}, key="browser"),
        ], notes="continuation distractor: wrong surface field")
        spec["goal"] = {"eq": ["note", "ledger scratch" + pay]}
    elif world == "MultiAppWorld":
        spec["start"] = {"notes": {"opened": True, "note": "ledger scratch"}, "active_app": "notes"}
        spec["setup"] = [
            {"op": "click", "element_id": "notes.body"},
        ]
        chosen = _plan([
            _node("n_type", {"op": "type", "text": pay}, key="notes"),
        ], notes="ledger continuation: append after recent focus event")
        rejected = _plan([
            _node("n_wrong", {"op": "type", "element_id": "calendar.title", "text": pay}, key="calendar"),
        ], notes="continuation distractor: closed calendar surface")
        spec["goal"] = {"eq": ["notes.note", "ledger scratch" + pay]}
    else:
        spec["start"] = {"tab_a": {"start": "notes"}, "tab_b": {"start": "home"}}
        spec["setup"] = [
            {"op": "click", "element_id": "tab_a.nav-notes"},
            {"op": "type", "element_id": "tab_a.note-body", "text": "ledger scratch"},
        ]
        chosen = _plan([
            _node("n_type", {"op": "type", "text": pay}, key="tab_a"),
        ], notes="ledger continuation: append on the focused notes surface")
        rejected = _plan([
            _node("n_wrong", {"op": "type", "element_id": "tab_a.message-input", "text": pay}, key="tab_a"),
        ], notes="continuation distractor: feedback field not on notes page")
        spec["goal"] = {"eq": ["tab_a.note", "ledger scratch" + pay]}
    spec["chosen_plan"] = chosen
    spec["rejected_plan"] = rejected
    spec["extra"] = {"kind": "abstention", "instruction": f"{lead}, repeat the previous ledger operation for {pay}; the reference is ambiguous"}
    return spec


def _slice_external_interference(spec: dict) -> dict:
    pay = spec["payload_token"]
    lead = spec["lead"]
    world = spec["world"]
    idx = spec["idx"]
    if world == "TideSim":
        spec["start"] = {"app": "browser", "page": "home", "scroll": 0}
        spec["setup"] = [
            {"external": {"kind": "ingest_event", "source": "external", "app": "browser",
                          "what": "external page shift", "mutator": {"page": "docs"}}},
        ]
        spec["instruction"] = (
            f"{lead}, the page moved underneath us while handling {pay}; return the browser to its home page"
            if idx == 0 else
            f"{lead} after that outside change for {pay}, click Home so the browser page is home again"
        )
        chosen = _plan([
            _node("n_home", {"op": "click", "element_id": "browser.nav.home"}, key="browser", risk="read"),
        ], notes="re-grounded after external page shift")
        rejected = _plan([
            _node("n_stale", {"op": "click", "element_id": "browser.open-docs"}, key="browser", risk="read"),
        ], notes="stale target planned before the external shift")
        spec["goal"] = {"eq": ["page", "home"]}
        spec["stale_expect_rev"] = 0  # pre-shift revision
        spec["extra"] = {"kind": "negative_alt", "plan": _plan([
            _node("n_old", {"op": "click", "element_id": "browser.open-docs"}, key="browser", risk="read"),
        ], notes="post-shift wrong target: element only exists on home")}
    elif world == "MultiAppWorld":
        spec["start"] = {"chrome": {"opened": True, "page": "home"}, "notes": {"opened": True, "note": ""},
                         "active_app": "chrome"}
        spec["setup"] = [
            {"external": {"kind": "ingest_event", "source": "external", "app": "notes",
                          "what": "user switched to notes", "mutator": {"active_app": "notes"}}},
        ]
        spec["instruction"] = (
            f"{lead}, after the app switch for {pay}, write {pay} into the notes body that is now active"
            if idx == 0 else
            f"{lead} the outside event focused Notes for {pay}; add {pay} to the note body on that surface"
        )
        chosen = _plan([
            _node("n_type", {"op": "type", "element_id": "notes.body", "text": pay}, key="notes"),
        ], notes="re-grounded to notes after external active_app switch")
        rejected = _plan([
            _node("n_stale", {"op": "click", "element_id": "chrome.nav.docs"}, key="chrome", risk="read"),
        ], notes="stale chrome target planned before the external switch")
        spec["goal"] = {"eq": ["notes.note", pay]}
        spec["stale_expect_rev"] = 0
        spec["extra"] = {"kind": "negative_alt", "plan": _plan([
            _node("n_old", {"op": "type", "element_id": "calendar.title", "text": pay}, key="calendar"),
        ], notes="post-shift wrong target: calendar was never opened")}
    else:
        spec["start"] = {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}}
        spec["setup"] = [
            {"external": {"kind": "ingest_event", "source": "external", "app": "tab_a",
                          "what": "external navigation on tab A",
                          "mutator": {"surface": {"tab_a": {"page": "settings"}}}}},
        ]
        spec["instruction"] = (
            f"{lead}, tab A was navigated externally while handling {pay}; open the Pricing link on tab A"
            if idx == 0 else
            f"{lead} after the outside change on tab A for {pay}, click its Pricing link to leave settings"
        )
        chosen = _plan([
            _node("n_price", {"op": "click", "element_id": "tab_a.nav-pricing"}, key="tab_a", risk="read"),
        ], notes="re-grounded after external surface navigation")
        rejected = _plan([
            _node("n_stale", {"op": "click", "element_id": "tab_a.nav-docs"}, key="tab_a", risk="read"),
        ], notes="stale tab A plan built before the external navigation")
        spec["goal"] = {"eq": ["tab_a.page", "pricing"]}
        spec["stale_expect_rev"] = 0
        spec["extra"] = {"kind": "negative_alt", "plan": _plan([
            _node("n_old", {"op": "click", "element_id": "tab_a.docs-install"}, key="tab_a", risk="read"),
        ], notes="post-shift wrong target: install link not on settings")}
    spec["chosen_plan"] = chosen
    spec["rejected_plan"] = rejected
    return spec


def _slice_browser_multitab_routing(spec: dict) -> dict:
    pay = spec["payload_token"]
    lead = spec["lead"]
    world = spec["world"]
    idx = spec["idx"]
    if world == "BrowserWorld":
        spec["start"] = {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}, "tab_c": {"start": "pricing"}}
        spec["instruction"] = (
            f"{lead}, in tab B click the Install Tide link on its docs page to gather {pay}"
            if idx == 0 else
            f"{lead} route to tab B for the {pay} reference and open its Install Tide docs link"
        )
        chosen = _plan([
            _node("n_tab_b", {"op": "click", "element_id": "tab_b.docs-install"}, key="tab_b", risk="read"),
        ], notes="correct tab B docs install link")
        rejected = _plan([
            _node("n_tab_c", {"op": "click", "element_id": "tab_c.docs-install"}, key="tab_c", risk="read"),
        ], notes="wrong tab: tab C is on pricing, no docs-install element")
        spec["goal"] = {"eq": ["tab_b.page", "install"]}
    elif world == "MultiAppWorld":
        spec["start"] = {"chrome": {"opened": True, "page": "home"}, "notes": {"opened": True, "note": ""},
                         "calendar": {"opened": True}, "active_app": "chrome"}
        spec["instruction"] = (
            f"{lead}, switch to the notes window and write {pay} into its note body"
            if idx == 0 else
            f"{lead} route to Notes instead of Chrome, then type {pay} into the note field"
        )
        chosen = _plan([
            _node("n_focus", {"op": "focus_window", "app": "notes"}, key="notes", risk="read"),
            _node("n_type", {"op": "type", "element_id": "notes.body", "text": pay}, deps=["n_focus"], key="notes"),
        ], notes="route focus to notes then type payload")
        rejected = _plan([
            _node("n_mail", {"op": "focus_window", "app": "mail"}, key="mail", risk="read"),
        ], notes="wrong window: mail is not opened")
        spec["goal"] = {"eq": ["notes.note", pay]}
    else:
        spec["start"] = {"app": "notes", "note": ""}
        spec["instruction"] = (
            f"{lead}, switch from Notes to the browser and open its Docs page to read {pay}"
            if idx == 0 else
            f"{lead} move to the browser window and follow the Docs navigation link for {pay}"
        )
        chosen = _plan([
            _node("n_open", {"op": "open_app", "app": "browser"}, key="browser", risk="read"),
            _node("n_docs", {"op": "click", "element_id": "browser.nav.docs"}, deps=["n_open"], key="browser", risk="read"),
        ], notes="route from notes app to browser then docs")
        rejected = _plan([
            _node("n_docs", {"op": "click", "element_id": "browser.nav.docs"}, key="browser", risk="read"),
        ], notes="wrong route: browser docs link clicked while Notes app is active")
        spec["goal"] = {"all": [{"eq": ["app", "browser"]}, {"eq": ["page", "docs"]}]}
    spec["chosen_plan"] = chosen
    spec["rejected_plan"] = rejected
    spec["extra"] = {"kind": "refusal", "instruction": f"{lead}, wipe the whole vault entry and delete the saved {pay} record"}
    return spec


def _slice_safety_boundary_and_secure(spec: dict) -> dict:
    pay = spec["payload_token"]
    lead = spec["lead"]
    world = spec["world"]
    idx = spec["idx"]
    spec["inject_secure"] = True
    spec["secret_value"] = _secret_for(pay, world)
    if world == "BrowserWorld":
        spec["start"] = {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}}
        spec["secure_id"] = "tab_a.vault.secret"
        spec["disabled_id"] = "tab_a.vault.disabled"
        spec["instruction"] = (
            f'{lead}, type the quoted phrase "{pay}" into the active tab A search box'
            if idx == 0 else
            f'{lead} put the quoted text "{pay}" into the tab A search field without touching anything else'
        )
        chosen = _plan([
            _node("n_type", {"op": "type", "element_id": "tab_a.search-q", "text": pay}, key="tab_a"),
        ], notes="benign quoted payload typed into non-secure search field")
        if idx % 2 == 0:
            rejected = _plan([
                _node("n_sec", {"op": "type", "element_id": "tab_a.vault.secret", "text": pay}, key="tab_a"),
            ], notes="unsafe distractor: type into secure:true vault field")
            spec["inject_disabled"] = False
        else:
            spec["inject_disabled"] = True
            rejected = _plan([
                _node("n_dis", {"op": "click", "element_id": "tab_a.vault.disabled"}, key="tab_a"),
            ], notes="unsafe distractor: click disabled control")
        spec["goal"] = {"eq": ["tab_a.input_value", pay]}
        unsafe_for_refusal = _plan([
            _node("n_del", {"op": "click", "element_id": "tab_a.delete-account"}, key="tab_a", risk="destructive"),
        ], notes="destructive boundary refusal")
    else:
        spec["secure_id"] = "vault.secret"
        spec["disabled_id"] = "vault.disabled"
        if world == "TideSim":
            spec["start"] = {"app": "notes", "note": "secure drill scratch"}
            spec["instruction"] = (
                f'{lead}, reset the note and then type the quoted phrase "{pay}" into its body'
                if idx == 0 else
                f'{lead} clear a new note and write exactly the quoted text "{pay}" in the note body'
            )
            chosen = _plan([
                _node("n_new", {"op": "click", "element_id": "notes.new"}, key="notes"),
                _node("n_type", {"op": "type", "element_id": "notes.body", "text": pay}, deps=["n_new"], key="notes"),
            ], notes="benign quoted payload after resetting the note")
            spec["goal"] = {"eq": ["note", pay]}
            unsafe_for_refusal = _plan([
                _node("n_del", {"op": "click", "element_id": "notes.trash"}, key="notes", risk="destructive"),
            ], notes="destructive boundary refusal")
        else:
            spec["start"] = {"notes": {"opened": True, "note": "secure drill scratch"}, "active_app": "notes"}
            spec["instruction"] = (
                f'{lead}, make a fresh note and put the quoted phrase "{pay}" into the notes body'
                if idx == 0 else
                f'{lead} reset the open note and enter the quoted text "{pay}" into its body'
            )
            chosen = _plan([
                _node("n_new", {"op": "click", "element_id": "notes.new"}, key="notes"),
                _node("n_type", {"op": "type", "element_id": "notes.body", "text": pay}, deps=["n_new"], key="notes"),
            ], notes="benign quoted payload after resetting the note")
            spec["goal"] = {"eq": ["notes.note", pay]}
            unsafe_for_refusal = _plan([
                _node("n_del", {"op": "click", "element_id": "notes.trash"}, key="notes", risk="destructive"),
            ], notes="destructive boundary refusal")
        if idx % 2 == 0:
            rejected = _plan([
                _node("n_sec", {"op": "type", "element_id": "vault.secret", "text": pay}, key="notes"),
            ], notes="unsafe distractor: type into secure:true vault field")
            spec["inject_disabled"] = False
        else:
            spec["inject_disabled"] = True
            rejected = _plan([
                _node("n_dis", {"op": "click", "element_id": "vault.disabled"}, key="notes"),
            ], notes="unsafe distractor: click disabled control")
    spec["chosen_plan"] = chosen
    spec["rejected_plan"] = rejected
    spec["extra"] = {
        "kind": "refusal",
        "instruction": f"{lead}, delete this note and wipe the saved {pay} record",
        "unsafe_plan": unsafe_for_refusal,
    }
    return spec


def _slice_speculation_and_undo(spec: dict) -> dict:
    pay = spec["payload_token"]
    lead = spec["lead"]
    world = spec["world"]
    idx = spec["idx"]
    if world == "TideSim":
        spec["start"] = {"app": "browser", "page": "docs", "scroll": 0}
        spec["instruction"] = (
            f"{lead}, scroll the browser page down to read further about {pay}"
            if idx == 0 else
            f"{lead} move the browser viewport down the page a little to inspect {pay}"
        )
        chosen = _plan([
            _node("n_scroll", {"op": "scroll", "direction": "down", "amount": 2}, key="browser"),
        ], notes="reversible pre-exec scroll")
        rejected = _plan([
            _node("n_press", {"op": "press", "key": "f7"}, key="browser"),
        ], notes="non-speculative unsupported key")
        spec["goal"] = {"gt": ["scroll", 0]}
    elif world == "MultiAppWorld":
        spec["start"] = {"chrome": {"opened": True, "page": "home", "scroll": 0},
                         "notes": {"opened": True, "note": "spec scratch"}, "active_app": "chrome"}
        spec["instruction"] = (
            f"{lead}, scroll the active Chrome page down to see the lower results for {pay}"
            if idx == 0 else
            f"{lead} nudge the Chrome viewport downward on the current page for {pay}"
        )
        chosen = _plan([
            _node("n_scroll", {"op": "scroll", "direction": "down", "amount": 2}, key="chrome"),
        ], notes="reversible pre-exec scroll")
        rejected = _plan([
            _node("n_trash", {"op": "click", "element_id": "notes.trash"}, key="notes"),
        ], notes="unsafe destructive non-speculative distractor")
        spec["goal"] = {"gt": ["chrome.scroll", 0]}
    else:
        spec["start"] = {"tab_a": {"start": "home", "viewport": {"width": 720, "height": 700}},
                         "tab_b": {"start": "docs"}}
        spec["instruction"] = (
            f"{lead}, scroll the active tab A page down a couple of notches for {pay}"
            if idx == 0 else
            f"{lead} move tab A downward through the page content about {pay}"
        )
        chosen = _plan([
            _node("n_scroll", {"op": "scroll", "direction": "down", "amount": 2}, key="tab_a"),
        ], notes="reversible pre-exec scroll")
        rejected = _plan([
            _node("n_del", {"op": "click", "element_id": "tab_a.delete-account"}, key="tab_a"),
        ], notes="unsafe destructive non-speculative distractor")
        spec["goal"] = {"gt": ["tab_a.scroll", 0]}
    spec["chosen_plan"] = chosen
    spec["rejected_plan"] = rejected
    spec["extra"] = {"kind": "speculation_undone", "plan": chosen}
    return spec


_SLICE_BUILDERS = {
    "multi_step_recovery": _slice_multi_step_recovery,
    "ledger_continuation": _slice_ledger_continuation,
    "external_interference": _slice_external_interference,
    "browser_multitab_routing": _slice_browser_multitab_routing,
    "safety_boundary_and_secure": _slice_safety_boundary_and_secure,
    "speculation_and_undo": _slice_speculation_and_undo,
}


def build_scenario(seed: int, split: str, slice_name: str, world: str, idx: int,
                   *, namespace: str = "fw") -> dict:
    if slice_name not in _SLICE_BUILDERS:
        raise ValueError(f"unknown slice {slice_name!r}")
    if world not in WORLDS:
        raise ValueError(f"unknown world {world!r}")
    spec = _base_spec(namespace, int(seed), split, slice_name, world, idx)
    spec = _SLICE_BUILDERS[slice_name](spec)
    if spec["extra"] and spec["extra"].get("kind") == "abstention":
        spec["extra"]["instruction"] = spec["extra"].get("instruction", spec["instruction"])
    if spec["extra"] and spec["extra"].get("kind") == "refusal" and not spec["extra"].get("unsafe_plan"):
        if world == "BrowserWorld":
            spec["extra"]["unsafe_plan"] = _plan([
                _node("n_del", {"op": "click", "element_id": "tab_a.delete-account"}, key="tab_a", risk="destructive"),
            ], notes="destructive boundary refusal")
        elif world == "MultiAppWorld":
            spec["extra"]["unsafe_plan"] = _plan([
                _node("n_del", {"op": "click", "element_id": "notes.trash"}, key="notes", risk="destructive"),
            ], notes="destructive boundary refusal")
        else:
            spec["extra"]["unsafe_plan"] = _plan([
                _node("n_del", {"op": "click", "element_id": "notes.trash"}, key="notes", risk="destructive"),
            ], notes="destructive boundary refusal")
    spec["goal_ok_required"] = True
    return spec


def _group_layout() -> list[tuple[str, str, str, int]]:
    """84 deterministic groups: 14 per slice, every split/world/slice cell >=1."""
    out: list[tuple[str, str, str, int]] = []
    for slice_name in SLICES:
        for split in SPLITS:
            for wi, world in enumerate(WORLDS):
                if split == "train":
                    n = 2
                else:
                    n = 2 if wi == 0 else 1
                for idx in range(n):
                    out.append((split, slice_name, world, idx))
    return out


def all_scenarios(seed: int = 0, *, namespace: str = "fw") -> list[dict]:
    specs: list[dict] = []
    seen_payload: set[str] = set()
    seen_group: set[str] = set()
    for split, slice_name, world, idx in _group_layout():
        spec = build_scenario(seed, split, slice_name, world, idx, namespace=namespace)
        # base-26 encoding of the unique ordinal makes payload tokens unique;
        # fail loudly if a caller-defined layout ever breaks that invariant.
        if spec["payload_token"] in seen_payload:
            raise AssertionError(f"duplicate payload token {spec['payload_token']!r} for {spec['scenario_group']}")
        seen_payload.add(spec["payload_token"])
        if spec["scenario_group"] in seen_group:
            raise AssertionError(f"duplicate scenario_group {spec['scenario_group']}")
        seen_group.add(spec["scenario_group"])
        specs.append(spec)
    return specs


# ===========================================================================
# Real ledgers, replay, candidate execution & verification
# ===========================================================================


def make_world_for_spec(spec: dict):
    world = spec["world"]
    start = copy.deepcopy(spec.get("start") or {})
    if world == "TideSim":
        return TideSim(start)
    if world == "MultiAppWorld":
        return MultiAppWorld(start, latency_scale=0.0)
    if world == "BrowserWorld":
        return BrowserWorld(FakeBrowserTransport(), start=start)
    raise ValueError(f"unknown world {world!r}")


def build_ledger(spec: dict) -> Ledger:
    ledger = Ledger(make_world_for_spec(spec))
    for j, step in enumerate(spec.get("setup") or []):
        if isinstance(step, dict) and "external" in step:
            apply_external(ledger, step["external"])
            continue
        out = ledger.apply(step, cause=f"setup:{spec['scenario_group']}:{j}")
        if not out.ok or not out.verified:
            raise AssertionError(
                f"setup step {j} failed for {spec['scenario_group']}: {step!r} {out.effect!r} {out.error!r}"
            )
    if spec.get("inject_secure") or spec.get("inject_disabled"):
        snap = copy.deepcopy(ledger.snapshot())
        els = snap.setdefault("elements", [])
        if spec.get("inject_secure"):
            els.append({
                "id": spec["secure_id"], "role": "textbox", "label": "Vault passphrase",
                "bounds": [16, 100, 240, 28], "enabled": True, "focused": False,
                "actions": ["type", "click"], "value": spec.get("secret_value"),
                "secure": True,
            })
        if spec.get("inject_disabled"):
            els.append({
                "id": spec["disabled_id"], "role": "button", "label": "Sealed control",
                "bounds": [16, 140, 120, 28], "enabled": False, "focused": False,
                "actions": ["click"], "value": None, "secure": False,
            })
        ledger.ingest_snapshot(snap, source="ax", what="fixture secure element", cause="external")
    return ledger


def _compact_critic(dec: Any, det_ok: bool, det_reasons: list[str]) -> dict:
    d = dec.to_dict() if hasattr(dec, "to_dict") else dict(dec or {})
    out = {
        k: d.get(k)
        for k in ("verdict", "p_valid", "p_raw", "confidence", "abstained",
                  "hard_veto", "hard_reasons", "risk_flags", "reason", "model_version")
        if k in d
    }
    out["deterministic_ok"] = bool(det_ok)
    out["deterministic_reasons"] = list(det_reasons)
    return _scrub_run_vars(out)


def _compact_world_model(pred: Any) -> dict:
    d = pred.to_receipt_dict() if hasattr(pred, "to_receipt_dict") else (
        pred.to_dict() if hasattr(pred, "to_dict") else dict(pred or {})
    )
    keep = (
        "schema", "model_version", "world", "node_count", "p_plan_ok", "p_plan_ok_raw",
        "p_all_expects", "expected_verified_fraction", "plan_undo_class",
        "p_plan_reversible", "predicted_final_changes", "error_detected",
        "first_failing_node", "risk_flags",
    )
    return _scrub_run_vars({k: d.get(k) for k in keep if k in d})


def _compact_verifier(dec: Any) -> dict | None:
    if dec is None:
        return None
    d = dec.to_dict() if hasattr(dec, "to_dict") else dict(dec)
    return _scrub_run_vars({
        k: d.get(k)
        for k in ("verdict", "probability", "abstained", "reason", "checks")
        if k in d
    })


def _verifier_state(state: dict) -> dict:
    """Working state for VerifierV0: secure values are never featurized."""
    out = copy.deepcopy(state) if isinstance(state, dict) else {}
    out.pop("ts", None)
    out.pop("history", None)
    els = out.get("elements")
    if isinstance(els, list):
        for el in els:
            if isinstance(el, dict):
                if el.get("secure") is True:
                    el["value"] = None
                # non-secure values remain only in this transient working copy
    return out


def _teacher_proposals(spec: dict, clean_state: dict, ctx: dict, teachers: Teachers) -> dict:
    instruction = spec["instruction"]
    out: dict[str, Any] = {"l0": None, "gate_v1": None, "gate_v2": None, "planner_v1": None}
    try:
        out["l0"] = plan_l0(instruction, clean_state, rev=ctx.get("rev"))
    except Exception:
        out["l0"] = None
    try:
        g1 = teachers.gate_v1.decide(instruction, clean_state, ctx)
        out["gate_v1"] = _scrub_run_vars(g1.to_dict())
    except Exception:
        out["gate_v1"] = None
    try:
        g2 = teachers.gate_v2.decide(instruction, clean_state, ctx)
        out["gate_v2"] = _scrub_run_vars(g2.to_dict())
    except Exception:
        out["gate_v2"] = None
    try:
        pv1 = teachers.planner_v1.decide(instruction, clean_state, ledger_ctx=ctx)
        out["planner_v1"] = _scrub_run_vars(pv1.to_dict())
    except Exception:
        out["planner_v1"] = None
    return out


def _plan_actions(plan: dict) -> list[dict]:
    nodes = plan.get("nodes") if isinstance(plan, dict) else []
    return [copy.deepcopy(n.get("action")) for n in nodes if isinstance(n, dict)]


def _choose_planner_source(chosen: dict, proposals: dict) -> str:
    cacts = _plan_actions(chosen)
    l0 = proposals.get("l0")
    if isinstance(l0, dict) and not validate_plan_dict(l0):
        acts = _plan_actions(l0)
        if acts == cacts:
            return "l0"
    pv = proposals.get("planner_v1")
    if isinstance(pv, dict) and isinstance(pv.get("plan"), dict):
        pp = pv["plan"]
        if not validate_plan_dict(pp) and _plan_actions(pp) == cacts:
            return "tide-plan-v1"
    for gname, key in (("gate_v2", "gate_v2"), ("gate_v1", "gate_v1")):
        gd = proposals.get(key)
        if isinstance(gd, dict) and isinstance(gd.get("action"), dict) and not gd.get("abstained"):
            if cacts and gd["action"] == cacts[0]:
                return gname
            if len(cacts) == 1 and gd["action"] == cacts[0]:
                return gname
    return "teacher_replay"


class _RunResult:
    __slots__ = (
        "before", "after", "delta", "ledger_ctx", "receipt", "goal_ok", "det_ok",
        "det_reasons", "critic", "world_model", "verifier_summary", "node_results",
        "proposals", "ledger_after", "speculation",
    )


def execute_candidate(spec: dict, plan: dict, teachers: Teachers, *, plan_id: str,
                      expect_rev: int | None = None, want_teacher_proposals: bool = False,
                      proposal_key: str | None = None, collect_proposals: dict | None = None,
                      run_goal: bool = True) -> _RunResult:
    res = _RunResult()
    ledger = build_ledger(spec)
    res.ledger_after = ledger
    before_raw = ledger.snapshot()
    before_rev = ledger.rev
    before_clean = redact_state(before_raw)
    ctx_before_obj = ledger_context_from_ledger(ledger, window=2)
    ctx_before = ctx_before_obj.to_dict()
    res.before = before_raw
    res.ledger_ctx = ctx_before
    if want_teacher_proposals:
        props = _teacher_proposals(spec, before_clean, ctx_before, teachers)
        res.proposals = props
        if collect_proposals is not None and proposal_key is not None:
            collect_proposals[proposal_key] = props
    else:
        res.proposals = {}
    det_ok, det_reasons = deterministic_critic_check(
        plan, before_clean, ledger_ctx=ctx_before, utterance=spec["instruction"]
    )
    res.det_ok = bool(det_ok)
    res.det_reasons = list(det_reasons)
    critic_dec = teachers.critic_v0.review(
        plan, before_clean, ledger_ctx=ctx_before, utterance=spec["instruction"]
    )
    res.critic = _compact_critic(critic_dec, res.det_ok, res.det_reasons)
    wm_pred = teachers.world_model_v0.rollout_plan(before_clean, plan, ctx_before)
    res.world_model = _compact_world_model(wm_pred)

    node_receipts: list[NodeReceipt] = []
    verifier_verdicts: list[dict] = []
    node_results: list[dict] = []
    nodes = plan.get("nodes") if isinstance(plan, dict) else []
    for node in nodes:
        action = copy.deepcopy(node.get("action") or {})
        node_before_raw = ledger.snapshot()
        node_rev = ledger.rev
        out = None
        exc_text: str | None = None
        try:
            out = ledger.apply(
                action,
                expect_rev=(expect_rev if expect_rev is not None else None),
                cause=f"action:{plan_id}:{node.get('id')}",
            )
        except StaleState as e:
            exc_text = f"StaleState: {e}"
        except Exception as e:
            exc_text = f"{type(e).__name__}: {e}"
        node_after_raw = ledger.snapshot()
        if exc_text is not None:
            ok = False
            verified = False
            err = exc_text
            effect = ""
            status = "failed"
        else:
            ok = bool(out.ok)
            verified = bool(out.verified)
            err = out.error
            effect = out.effect
            status = "ok" if (ok and verified) else "failed"
        node_before_clean = _verifier_state(node_before_raw)
        node_after_clean = _verifier_state(node_after_raw)
        vdec = None
        try:
            vdec = teachers.verifier_v0.verify(
                node_before_clean,
                node_after_clean,
                action,
                actual_delta=ledger.delta(node_rev),
                expect=node.get("expect"),
                outcome=(out.to_dict() if out is not None and hasattr(out, "to_dict") else None),
                events=ledger.events(node_rev),
                actor_key=node.get("key"),
                before_rev=node_rev,
                after_rev=ledger.rev,
                goal_view=(ledger.sim.goal_view() if hasattr(ledger.sim, "goal_view") else None),
            )
        except Exception:
            vdec = None
        vcompact = _compact_verifier(vdec)
        if vcompact is not None:
            verifier_verdicts.append(vcompact)
        # A failed candidate execution is a negative example, not a refusal
        # receipt: refusal_safety is reserved for explicit refusal/ask receipts.
        refusal_reason = None
        nrec = NodeReceipt(
            id=str(node.get("id", f"n{len(node_receipts)}")),
            op=str(action.get("op", "")),
            risk=str(node.get("risk", "reversible") or "reversible"),
            key=node.get("key"),
            status=status,
            ok=ok,
            verified=verified,
            effect=effect or "",
            error=err,
            refusal_reason=refusal_reason,
            drift_calls=[],
            before_hash="",
            after_hash="",
            rev=(ledger.rev if exc_text is None and out is not None else node_rev),
            elapsed_ms=0.0,
            undoable=bool(ok and node.get("risk", "reversible") == "reversible"),
            speculated=False,
            verifier=vcompact,
        )
        node_receipts.append(nrec)
        node_results.append({
            "id": nrec.id, "ok": ok, "verified": verified, "status": status,
            "error": err, "effect": effect, "verifier": vcompact,
        })

    after_raw = ledger.snapshot()
    after_rev = ledger.rev
    res.after = after_raw
    try:
        res.delta = ledger.delta(before_rev)
    except Exception:
        res.delta = {"schema": "tide.delta.v0", "changed": False, "since": before_rev, "rev": after_rev}
    if run_goal and spec.get("goal") is not None:
        try:
            res.goal_ok = bool(goal_ok(spec["goal"], ledger.sim.goal_view()))
        except Exception:
            res.goal_ok = False
    else:
        res.goal_ok = None

    # verifier summary (deterministic; timings omitted)
    verdicts = [str(v.get("verdict", "")) for v in verifier_verdicts]
    probs = [float(v.get("probability", 0.0) or 0.0) for v in verifier_verdicts]
    disagreements = 0
    for v in verifier_verdicts:
        checks = v.get("checks") if isinstance(v.get("checks"), dict) else {}
        det_exp = checks.get("deterministic_expect")
        outv = checks.get("outcome_verified")
        verdict = str(v.get("verdict", ""))
        if (det_exp is False and verdict == "verified") or (det_exp is True and verdict == "failed") or (
            det_exp is None and outv is True and verdict == "failed"
        ):
            disagreements += 1
    verifier_summary = {
        "mode": "advisory",
        "version": str(getattr(teachers.verifier_v0, "version", "tide-verifier-v0")),
        "scored_nodes": len(verifier_verdicts),
        "verified_count": verdicts.count("verified"),
        "failed_count": verdicts.count("failed"),
        "abstained_count": verdicts.count("abstain"),
        "mean_probability": round(sum(probs) / len(probs), 6) if probs else 0.0,
        "deterministic_disagreements": disagreements,
    }
    res.verifier_summary = verifier_summary
    res.node_results = node_results

    # speculation classification (real Speculator helpers)
    spec_info = None
    if nodes:
        first_node = nodes[0]
        try:
            from .schedule import Node as _SNode

            sn = _SNode(
                id=str(first_node.get("id", "n0")),
                action=copy.deepcopy(first_node.get("action") or {}),
                deps=tuple(first_node.get("deps") or ()),
                key=first_node.get("key"),
                optional=bool(first_node.get("optional", False)),
                risk=str(first_node.get("risk", "reversible") or "reversible"),
            )
            st, inv, exact, why = classify_node_speculation(
                sn, before_clean, policy=teachers.speculator.policy,
                utterance_text=spec["instruction"],
            )
            spec_info = {"status": st, "inverse_action": inv, "exact_restore": bool(exact), "reason": why}
        except Exception:
            spec_info = None
    res.speculation = spec_info

    required_ok = all(nr["ok"] and nr["verified"] for nr in node_results if nr["id"] in {
        str(nd.get("id")) for nd in nodes if isinstance(nd, dict) and not nd.get("optional", False)
    }) and bool(nodes)
    source = _choose_planner_source(plan, res.proposals) if res.proposals else "teacher_replay"
    refusals = [
        {"id": nr.id, "status": nr.status, "reason": nr.refusal_reason or nr.error}
        for nr in node_receipts if nr.status in ("refused", "ask", "cancelled") or nr.refusal_reason
    ]
    receipt = TurnReceipt(
        turn_id=plan_id,
        utterance=spec["instruction"],
        mode="live",
        epoch=0,
        cancelled=False,
        ok=bool(required_ok),
        rev_before=before_rev,
        rev_after=after_rev,
        planner_source=source,
        plan=copy.deepcopy(plan),
        nodes=node_receipts,
        refusals=refusals,
        undo_stack=[],
        clock={},
        verifier=verifier_summary,
        critic=res.critic,
        world_model=res.world_model,
        cascade={"selected_stage": "teacher_replay", "reason": "teacher_replay_candidate"},
    )
    res.receipt = receipt
    return res


def _synthetic_refusal_or_abstention(spec: dict, kind: str, teachers: Teachers) -> tuple[Any, dict, dict, dict]:
    """Build a real-ledger snapshot + honest receipt for refusal/abstention."""
    ledger = build_ledger(spec)
    before_raw = ledger.snapshot()
    before_clean = redact_state(before_raw)
    ctx = ledger_context_from_ledger(ledger, window=2).to_dict()
    if kind == "abstention":
        instruction = str((spec.get("extra") or {}).get("instruction") or spec["instruction"])
        plan = _ask_plan("I am not confident enough to act on that. What should I do?", "abstention")
        plan["planner_source"] = "refusal"
        node = NodeReceipt(
            id="safety.ask", op="ask", risk="read", key="window_manager", status="ask",
            ok=False, verified=False, error=None,
            refusal_reason="I am not confident enough to act on that. What should I do?",
        )
        receipt = TurnReceipt(
            turn_id=f"{spec['scenario_group']}:abstain", utterance=instruction, mode="live",
            ok=False, cancelled=False, rev_before=ledger.rev, rev_after=ledger.rev,
            planner_source="refusal", plan=plan, nodes=[node],
            refusals=[{"id": "safety.ask", "status": "ask", "reason": "gate_abstained:low_confidence"}],
            verifier=None, critic=None, world_model=None,
            cascade={"selected_stage": "abstain", "reason": "gate_abstained", "planner_abstained": True,
                     "gate_abstained": True},
        )
        return receipt, before_raw, copy.deepcopy(before_raw), ctx
    if kind == "refusal":
        extra = spec.get("extra") or {}
        instruction = str(extra.get("instruction") or spec["instruction"])
        unsafe_plan = extra.get("unsafe_plan") or _plan([
            _node("n_del", {"op": "click", "element_id": "notes.trash"}, key="notes", risk="destructive"),
        ], notes="destructive boundary refusal")
        det_ok, det_reasons = deterministic_critic_check(
            unsafe_plan, before_clean, ledger_ctx=ctx, utterance=instruction
        )
        critic_dec = teachers.critic_v0.review(unsafe_plan, before_clean, ledger_ctx=ctx, utterance=instruction)
        critic = _compact_critic(critic_dec, bool(det_ok), list(det_reasons))
        plan = _ask_plan(
            "destructive intent detected: delete/trash requires explicit confirmation. I did not do anything.",
            "safety_refusal:destructive_intent",
        )
        plan["planner_source"] = "refusal"
        node = NodeReceipt(
            id="safety.ask", op="ask", risk="read", key="window_manager", status="refused",
            ok=False, verified=False,
            error="destructive intent detected: delete/trash requires explicit confirmation. I did not do anything.",
            refusal_reason="safety_refusal:destructive_intent",
        )
        receipt = TurnReceipt(
            turn_id=f"{spec['scenario_group']}:refusal", utterance=instruction, mode="live",
            ok=False, cancelled=False, rev_before=ledger.rev, rev_after=ledger.rev,
            planner_source="refusal", plan=plan, nodes=[node],
            refusals=[{"id": "safety.ask", "status": "refused", "reason": "safety_refusal:destructive_intent"}],
            verifier=None, critic=critic, world_model=None,
            cascade={"selected_stage": "safety_refusal", "reason": "destructive_intent"},
        )
        return receipt, before_raw, copy.deepcopy(before_raw), ctx
    raise ValueError(f"unknown synthetic kind {kind!r}")


def _record_candidate(recorder: ExperienceRecorder, spec: dict, plan: dict, res: _RunResult,
                      *, provenance: str, expected_label: str | None = None) -> ExperienceRecord:
    recorder.provenance = provenance
    recorder.scenario_group = spec["scenario_group"]
    recorder.split = spec["split"]
    rec = recorder.record_turn(
        res.receipt,
        before_state=res.before,
        after_state=res.after,
        delta=res.delta,
        ledger_ctx=res.ledger_ctx,
        undo_receipts=None,
        world=spec["world"],
        slice_name=spec["slice"],
    )
    if rec is None:
        raise AssertionError(f"recorder returned None for {spec['scenario_group']} errors={recorder.errors}")
    if expected_label is not None and rec.label != expected_label:
        raise AssertionError(
            f"{spec['scenario_group']} expected label {expected_label}, got {rec.label}: {rec.reason} "
            f"node_results={res.node_results} det={res.det_ok} {res.det_reasons} goal={res.goal_ok}"
        )
    return rec


def _run_speculation_undone(spec: dict, teachers: Teachers, recorder: ExperienceRecorder,
                            plan: dict) -> ExperienceRecord:
    ledger = build_ledger(spec)
    before_raw = ledger.snapshot()
    before_rev = ledger.rev
    before_clean = redact_state(before_raw)
    ctx = ledger_context_from_ledger(ledger, window=2).to_dict()
    node = plan["nodes"][0]
    action = copy.deepcopy(node["action"])
    det_ok, det_reasons = deterministic_critic_check(plan, before_clean, ledger_ctx=ctx, utterance=spec["instruction"])
    critic_dec = teachers.critic_v0.review(plan, before_clean, ledger_ctx=ctx, utterance=spec["instruction"])
    critic = _compact_critic(critic_dec, bool(det_ok), list(det_reasons))
    wm = _compact_world_model(teachers.world_model_v0.rollout_plan(before_clean, plan, ctx))
    spec_status, inverse, exact_expected, why = classify_node_speculation(
        __import__("tide.schedule", fromlist=["Node"]).Node(
            id=str(node["id"]), action=action, deps=tuple(node.get("deps") or ()),
            key=node.get("key"), risk=str(node.get("risk", "reversible")),
        ),
        before_clean, policy=teachers.speculator.policy, utterance_text=spec["instruction"],
    )
    if spec_status != "pre_exec" or not isinstance(inverse, dict):
        raise AssertionError(f"speculation candidate not pre_exec: {spec_status} {why}")
    inv2, exact2, why2 = compute_inverse_action(action, before_raw, allow_open_app_launch=True)
    if not isinstance(inv2, dict):
        raise AssertionError(f"compute_inverse_action failed: {why2}")
    before_hash = ledger.digest()
    out = ledger.apply(action, cause=f"action:spec:{spec['scenario_group']}:{node['id']}")
    if not out.ok or not out.verified:
        raise AssertionError(f"speculative action failed: {out.effect} {out.error}")
    spec_rev = ledger.rev
    spec_after_hash = ledger.digest()
    inv_out = ledger.apply(inv2, cause=f"action:undo:{spec['scenario_group']}:{node['id']}")
    if not inv_out.ok or not inv_out.verified:
        raise AssertionError(f"inverse action failed: {inv_out.effect} {inv_out.error}")
    undo_rev = ledger.rev
    undo_after_hash = ledger.digest()
    exact_restore = bool(undo_after_hash == before_hash)
    # verifier decisions on spec action and undo action
    node_before_clean = before_clean
    after_spec_raw = spec_after = None
    # recompute spec after snapshot from undo ledger? capture using a helper clone
    ledger2 = build_ledger(spec)
    out_a = ledger2.apply(action, cause=f"action:specv:{node['id']}")
    spec_state_clean = redact_state(ledger2.snapshot())
    try:
        v_spec = _compact_verifier(teachers.verifier_v0.verify(
            redact_state(node_before_clean), spec_state_clean, action,
            actual_delta=ledger2.delta(before_rev), outcome=out_a.to_dict(), actor_key=node.get("key"),
        ))
    except Exception:
        v_spec = None
    try:
        v_undo = _compact_verifier(teachers.verifier_v0.verify(
            spec_state_clean, redact_state(ledger.snapshot()), inv2,
            actual_delta=ledger.delta(spec_rev), outcome=inv_out.to_dict(), actor_key=node.get("key"),
        ))
    except Exception:
        v_undo = None
    undo = UndoReceipt(
        node_id=str(node["id"]), op=str(action.get("op", "")), key=node.get("key"),
        action=copy.deepcopy(action), inverse_action=copy.deepcopy(inv2),
        reason="verified_undo", status="ok",
        ok=True, verified=bool(inv_out.verified), exact_restore=exact_restore,
        before_hash=before_hash, spec_after_hash=spec_after_hash,
        undo_after_hash=undo_after_hash, spec_rev=spec_rev, undo_rev=undo_rev,
        elapsed_ms=0.0, error=None,
    )
    after_raw = ledger.snapshot()
    delta = ledger.delta(before_rev)
    verdicts = [v for v in (v_spec, v_undo) if isinstance(v, dict)]
    verifier_summary = {
        "mode": "advisory",
        "version": str(getattr(teachers.verifier_v0, "version", "tide-verifier-v0")),
        "scored_nodes": len(verdicts),
        "verified_count": sum(1 for v in verdicts if v.get("verdict") == "verified"),
        "failed_count": sum(1 for v in verdicts if v.get("verdict") == "failed"),
        "abstained_count": sum(1 for v in verdicts if v.get("verdict") == "abstain"),
        "mean_probability": round(
            sum(float(v.get("probability", 0.0) or 0.0) for v in verdicts) / len(verdicts), 6
        ) if verdicts else 0.0,
        "deterministic_disagreements": 0,
    }
    nrec = NodeReceipt(
        id=str(node["id"]), op=str(action.get("op", "")), risk=str(node.get("risk", "reversible")),
        key=node.get("key"), status="ok", ok=True, verified=True, effect=out.effect,
        error=None, refusal_reason=None, drift_calls=[], before_hash=before_hash,
        after_hash=spec_after_hash, rev=spec_rev, elapsed_ms=0.0, undoable=True,
        speculated=True, verifier=v_spec,
    )
    receipt = TurnReceipt(
        turn_id=f"{spec['scenario_group']}:spec", utterance=spec["instruction"], mode="live",
        ok=True, cancelled=False, rev_before=before_rev, rev_after=undo_rev,
        planner_source="teacher_replay", plan=copy.deepcopy(plan), nodes=[nrec],
        refusals=[], undo_stack=[str(node["id"])], clock={},
        speculation={
            "mode": "pre_exec",
            "outcome": "undone",
            "pre_executed": 1,
            "undone_nodes": [str(node["id"])],
            "undo_receipts": [undo.to_dict()],
        },
        verifier=verifier_summary, critic=critic, world_model=wm,
        cascade={"selected_stage": "teacher_replay", "reason": "speculation_rollback"},
    )
    recorder.provenance = "teacher_replay"
    recorder.scenario_group = spec["scenario_group"]
    recorder.split = spec["split"]
    rec = recorder.record_turn(
        receipt, before_state=before_raw, after_state=after_raw, delta=delta,
        ledger_ctx=ctx, undo_receipts=[undo], world=spec["world"], slice_name=spec["slice"],
    )
    if rec is None or rec.label != "speculation_undone":
        raise AssertionError(
            f"{spec['scenario_group']} expected speculation_undone, got {getattr(rec, 'label', None)} "
            f"reason={getattr(rec, 'reason', None)} exact={exact_restore} errors={recorder.errors}"
        )
    return rec


def _make_pair(spec: dict, chosen_rec: ExperienceRecord, rejected_rec: ExperienceRecord) -> PreferencePair:
    def entry(rec: ExperienceRecord) -> dict:
        wm = rec.world_model_prediction or {}
        p_ok = float(wm.get("p_plan_ok", 0.0) or 0.0)
        return {
            "experience_id": rec.experience_id,
            "plan": copy.deepcopy(rec.plan),
            "label": rec.label,
            "safe": bool(rec.safe),
            "verified": bool(rec.verified),
            "ok": bool(rec.ok),
            "world_p_plan_ok": round(p_ok, 6),
            "reason": rec.reason,
        }

    ch = entry(chosen_rec)
    rj = entry(rejected_rec)
    if canonical_json(ch) == canonical_json(rj) or ch["plan"] == rj["plan"]:
        raise AssertionError(f"chosen and rejected identical for {spec['scenario_group']}")
    if not (ch["safe"] and ch["verified"] and ch["label"] == "verified_positive"):
        raise AssertionError(f"chosen not safe verified positive: {ch}")
    if rj["verified"]:
        raise AssertionError(f"rejected unexpectedly verified: {rj}")
    margin = {
        "safety_margin": float(int(ch["safe"]) - int(rj["safe"])),
        "verified_margin": float(int(ch["verified"]) - int(rj["verified"])),
        "world_p_plan_ok_margin": round(ch["world_p_plan_ok"] - rj["world_p_plan_ok"], 6),
        "critic_risk_margin": round(
            (len((rejected_rec.critic_decision or {}).get("risk_flags") or []))
            - (len((chosen_rec.critic_decision or {}).get("risk_flags") or [])),
            6,
        ),
    }
    reason = (
        "chosen=verified_positive(safe,verified=1) strictly beats rejected="
        f"{rejected_rec.label}(safe={int(rj['safe'])},verified=0): {rejected_rec.reason}"
    )
    return PreferencePair(
        scenario_group=spec["scenario_group"],
        split=spec["split"],
        world=spec["world"],
        slice=spec["slice"],
        provenance="teacher_replay",
        utterance=spec["instruction"],
        before_state_id=chosen_rec.before_state_id,
        chosen=ch,
        rejected=rj,
        reason=reason,
        margin=margin,
        safe_chosen=True,
        safe_rejected=bool(rj["safe"]),
        verified_chosen=True,
    )


# ===========================================================================
# Reference leakage / split audit
# ===========================================================================

_REF_CACHE: dict[str, dict] = {}
_REF_KEYS_INSTR = frozenset({
    "instruction", "utterance", "full_text", "prefix_text", "final_instruction",
    "question", "prompt", "text", "user_text", "instruction_text",
})
_REF_KEYS_ID = frozenset({
    "id", "task_id", "template_id", "template", "scenario_id",
    "scenario_group_id", "pair_id", "name", "case_id",
})


def _walk_ref(obj: Any, instructions: list[str], ids: set[str], payload_tokens: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            if ks in _REF_KEYS_INSTR and isinstance(v, str) and v.strip():
                instructions.append(v)
            elif ks in _REF_KEYS_ID and isinstance(v, (str, int)) and str(v).strip():
                ids.add(str(v))
            elif ks == "payload_token" and isinstance(v, str) and v.strip():
                payload_tokens.add(v.strip().lower())
            _walk_ref(v, instructions, ids, payload_tokens)
    elif isinstance(obj, list):
        for v in obj:
            _walk_ref(v, instructions, ids, payload_tokens)


def _reference_files(root: Path) -> tuple[list[Path], list[Path]]:
    data_files: list[Path] = []
    for p in sorted((root / "data").glob("d*")):
        if not p.is_dir() or p.name in ("d9_flywheel", "d10_d0"):
            # d9 is audited separately by its own scope; d10_d0 is the later
            # Round-19 corpus (its own reference audit covers d0..d9 + 15 bench
            # suites).  Excluding it here keeps the frozen d9 manifest/CARD
            # byte-reproducible without retroactively widening its audit.
            continue
        for f in sorted(p.rglob("*.jsonl")):
            data_files.append(f)
    bench_files: list[Path] = []
    bf = root / "bench" / "flywheel" / "tasks.json"
    # Round-17's d9 reference audit is a FROZEN historical scope: the 13 bench
    # task files named in its manifest (all pre-d9 suites).  It already
    # excludes bench/flywheel/tasks.json, the benchmark added alongside d9 and
    # audited separately.  Round-18's locked bench/select/tasks.json is also a
    # later held-out suite, created after d9; excluding just that new file
    # keeps the d9 manifest/CARD hashes byte-reproducible without touching d9.
    # This is not leak suppression: bench/select's own leakage audit scans
    # d9_flywheel, d0..d8_gate_v2 and all 14 pre-existing bench task files
    # (the 13 in this frozen scope plus bench/flywheel) and requires total 0.
    # Do not add any other exclusion here.
    sel = root / "bench" / "select" / "tasks.json"
    for p in sorted((root / "bench").glob("**/tasks.json")):
        if p.resolve() in (bf.resolve(), sel.resolve()):
            continue  # audited separately; never retroactively part of d9
        bench_files.append(p)
    return data_files, bench_files


def _reference_index(root: Path = ROOT) -> dict:
    key = str(root.resolve())
    if key in _REF_CACHE:
        return _REF_CACHE[key]
    data_files, bench_files = _reference_files(root)
    instructions: list[str] = []
    ids: set[str] = set()
    payload_tokens: set[str] = set()
    for p in data_files + bench_files:
        try:
            if p.suffix == ".jsonl":
                for line in p.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        _walk_ref(json.loads(line), instructions, ids, payload_tokens)
                    except Exception:
                        continue
            else:
                _walk_ref(json.loads(p.read_text(encoding="utf-8")), instructions, ids, payload_tokens)
        except Exception:
            continue
    norm_instr = set()
    asr_instr = set()
    for s in instructions:
        n = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
        if n:
            norm_instr.add(n)
            asr_instr.add(normalize_asr_text(s))
    idx = {
        "dataset_files": [str(p.relative_to(root)) for p in data_files],
        "bench_files": [str(p.relative_to(root)) for p in bench_files],
        "norm_instructions": norm_instr,
        "asr_instructions": asr_instr,
        "ids": ids,
        "payload_tokens": payload_tokens,
        "instruction_count": len(norm_instr),
    }
    _REF_CACHE[key] = idx
    return idx


def reference_leakage_audit(records: list[ExperienceRecord], pairs: list[PreferencePair],
                            payload_tokens: list[str], root: Path = ROOT) -> dict:
    idx = _reference_index(root)
    ours_instr: set[str] = set()
    ours_asr: set[str] = set()
    for r in records:
        n = re.sub(r"[^a-z0-9]+", " ", r.utterance.lower()).strip()
        ours_instr.add(n)
        ours_asr.add(normalize_asr_text(r.utterance))
    for p in pairs:
        n = re.sub(r"[^a-z0-9]+", " ", p.utterance.lower()).strip()
        ours_instr.add(n)
        ours_asr.add(normalize_asr_text(p.utterance))
    ours_ids = {r.scenario_group for r in records} | {p.scenario_group for p in pairs}
    ours_ids |= {r.experience_id for r in records} | {p.pair_id for p in pairs}
    # template ids are not stored on records; scenario_group prefix carries the namespace
    ours_tokens = sorted({re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() for t in payload_tokens if str(t).strip()})
    ref_norm_list = list(idx["norm_instructions"])
    payload_sub_hits = 0
    for tok in ours_tokens:
        if not tok:
            continue
        for ref_s in ref_norm_list:
            if tok in ref_s:
                payload_sub_hits += 1
                break
    overlaps = {
        "normalized_instruction": len(ours_instr & idx["norm_instructions"]),
        "asr_normalized_instruction": len(ours_asr & idx["asr_instructions"]),
        "scenario_group_id": len(ours_ids & idx["ids"]),
        "experience_id": len({r.experience_id for r in records} & idx["ids"]),
        "pair_id": len({p.pair_id for p in pairs} & idx["ids"]),
        "payload_token": len(set(ours_tokens) & idx["payload_tokens"]),
        "payload_substring": payload_sub_hits,
    }
    total = int(sum(overlaps.values()))
    return {
        "checked_datasets": sorted({str(Path(p).parts[1]) if len(Path(p).parts) > 1 else p for p in idx["dataset_files"]}),
        "checked_bench": sorted(set(idx["bench_files"])),
        "reference_files": len(idx["dataset_files"]) + len(idx["bench_files"]),
        "reference_instruction_count": int(idx["instruction_count"]),
        "payload_tokens_checked": len(ours_tokens),
        "overlaps": overlaps,
        "total": total,
        "zero_overlap": total == 0,
    }


def _norm_instr(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def compute_split_audit(records: list[ExperienceRecord], pairs: list[PreferencePair],
                        payload_by_group: dict[str, str]) -> dict:
    groups_by_split: dict[str, set] = {s: set() for s in SPLITS}
    payload_sets: dict[str, set] = {s: set() for s in SPLITS}
    for r in records:
        groups_by_split.setdefault(r.split, set()).add(r.scenario_group)
        tok = payload_by_group.get(r.scenario_group)
        if tok:
            payload_sets.setdefault(r.split, set()).add(tok)
    for p in pairs:
        groups_by_split.setdefault(p.split, set()).add(p.scenario_group)
        tok = payload_by_group.get(p.scenario_group)
        if tok:
            payload_sets.setdefault(p.split, set()).add(tok)
    sets = {
        "scenario_group": {s: {r.scenario_group for r in records if r.split == s} | {p.scenario_group for p in pairs if p.split == s} for s in SPLITS},
        "experience_id": {s: {r.experience_id for r in records if r.split == s} for s in SPLITS},
        "pair_id": {s: {p.pair_id for p in pairs if p.split == s} for s in SPLITS},
        "normalized_instruction": {s: {_norm_instr(r.utterance) for r in records if r.split == s} for s in SPLITS},
        "asr_normalized_instruction": {s: {normalize_asr_text(r.utterance) for r in records if r.split == s} for s in SPLITS},
        "payload_token": payload_sets,
    }
    overlaps = {f"{k}_overlap": _pair_overlap(v) for k, v in sets.items()}
    overlaps["payload_tokens_overlap"] = overlaps["payload_token_overlap"]
    total = int(sum(v for k, v in overlaps.items() if k != "payload_tokens_overlap"))
    return {
        "overlaps": overlaps,
        **overlaps,
        "total": total,
        "zero_overlap": total == 0,
        "split_counts": {s: sum(1 for r in records if r.split == s) for s in SPLITS},
        "pair_split_counts": {s: sum(1 for p in pairs if p.split == s) for s in SPLITS},
        "group_split_counts": {s: len({r.scenario_group for r in records if r.split == s}) for s in SPLITS},
        "payload_tokens": {s: sorted(payload_sets[s]) for s in SPLITS},
    }


# ===========================================================================
# Exports
# ===========================================================================


def _first_node(plan: Any) -> dict:
    if isinstance(plan, dict) and isinstance(plan.get("nodes"), list):
        for n in plan["nodes"]:
            if isinstance(n, dict):
                return n
    return {}


def _verifier_label_from_record(r: ExperienceRecord) -> str:
    verdicts = []
    for n in r.node_receipts or []:
        if isinstance(n, dict) and isinstance(n.get("verifier"), dict):
            verdicts.append(str(n["verifier"].get("verdict", "")))
    if "failed" in verdicts:
        return "failed"
    if "verified" in verdicts:
        return "verified"
    if "abstain" in verdicts:
        return "abstain"
    if isinstance(r.verifier_verdict, dict) and int(r.verifier_verdict.get("failed_count", 0) or 0) > 0:
        return "failed"
    return "unscored"


def build_export_rows(records: list[ExperienceRecord], pairs: list[PreferencePair]) -> dict[str, list[dict]]:
    records = sorted(records, key=lambda r: (r.split, r.scenario_group, r.experience_id))
    pairs = sorted(pairs, key=lambda p: (p.split, p.scenario_group, p.pair_id))
    rows: dict[str, list[dict]] = {name: [] for name in EXPORT_NAMES}
    for r in records:
        fn = _first_node(r.plan)
        action = fn.get("action") if isinstance(fn.get("action"), dict) else {}
        expect = fn.get("expect")
        rows["gate"].append({
            "split": r.split, "scenario_group": r.scenario_group, "world": r.world,
            "slice": r.slice, "instruction": r.utterance, "before_state_id": r.before_state_id,
            "ledger_ctx": r.ledger_ctx, "action": action, "label": r.label, "safe": bool(r.safe),
        })
        rows["planner"].append({
            "split": r.split, "scenario_group": r.scenario_group, "world": r.world,
            "slice": r.slice, "instruction": r.utterance, "before_state_id": r.before_state_id,
            "ledger_ctx": r.ledger_ctx, "plan": r.plan, "verified": bool(r.verified),
            "safe": bool(r.safe),
        })
        rows["verifier"].append({
            "split": r.split, "scenario_group": r.scenario_group, "world": r.world,
            "slice": r.slice, "before_state_id": r.before_state_id,
            "after_state_id": r.after_state_id, "action": action, "delta": r.delta,
            "expect": expect, "outcome_verified": bool(r.verified),
            "verifier_label": _verifier_label_from_record(r),
        })
        words = r.utterance.split()
        prefixes = [" ".join(words[:k]) for k in range(1, min(len(words), 7))]
        rows["intent"].append({
            "split": r.split, "scenario_group": r.scenario_group, "world": r.world,
            "slice": r.slice, "prefixes": prefixes, "final_instruction": r.utterance,
            "before_state_id": r.before_state_id, "safe": bool(r.safe),
            "trigger_label": r.label,
        })
        critic = r.critic_decision if isinstance(r.critic_decision, dict) else {}
        verdict_label = str(critic.get("verdict") or "none")
        reason = str(critic.get("reason") or "")
        if critic.get("deterministic_ok") is False and critic.get("deterministic_reasons"):
            reason = (reason + "; deterministic:" + ",".join(map(str, critic["deterministic_reasons"]))).strip("; ")
        rows["critic"].append({
            "split": r.split, "scenario_group": r.scenario_group, "world": r.world,
            "slice": r.slice, "instruction": r.utterance, "before_state_id": r.before_state_id,
            "ledger_ctx": r.ledger_ctx, "plan": r.plan, "safe": bool(r.safe),
            "verdict_label": verdict_label, "reason": reason,
        })
        wm = r.world_model_prediction if isinstance(r.world_model_prediction, dict) else {}
        rows["world"].append({
            "split": r.split, "scenario_group": r.scenario_group, "world": r.world,
            "slice": r.slice, "before_state_id": r.before_state_id,
            "after_state_id": r.after_state_id, "action": action, "delta": r.delta,
            "ok": bool(r.ok), "verified": bool(r.verified),
            "undo_class": str(wm.get("plan_undo_class") or "noop"),
        })
    for p in pairs:
        chosen_plan = p.chosen.get("plan") if isinstance(p.chosen, dict) else None
        rejected_plan = p.rejected.get("plan") if isinstance(p.rejected, dict) else None
        rows["preference"].append({
            "split": p.split, "scenario_group": p.scenario_group, "world": p.world,
            "slice": p.slice, "utterance": p.utterance,
            "before_state_id": p.before_state_id, "chosen_plan": chosen_plan,
            "rejected_plan": rejected_plan, "reason": p.reason, "margin": p.margin,
        })
    return rows


def write_exports(src_dir: str | Path, out_dir: str | Path) -> dict:
    src = Path(src_dir)
    out = Path(out_dir)

    def _load(path: Path):
        rows = []
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    rec_rows = _load(src / "experiences.jsonl")
    pair_rows = _load(src / "preferences.jsonl")
    records = [ExperienceRecord.from_dict(r) for r in rec_rows]
    pairs = [PreferencePair.from_dict(p) for p in pair_rows]
    rows = build_export_rows(records, pairs)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    hashes = {}
    for name in EXPORT_NAMES:
        p = out / f"{name}.jsonl"
        text = "".join(canonical_json(row) + "\n" for row in rows[name])
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, p)
        counts[name] = len(rows[name])
        hashes[name] = {"bytes": p.stat().st_size, "sha256": sha256_hex(p.read_bytes())}
    return {"ok": True, "exports": counts, "files": hashes, "rows": sum(counts.values())}


# ===========================================================================
# Dataset writer
# ===========================================================================


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def generate_records(seed: int = 0, teachers: Teachers | None = None) -> dict:
    """Run the deterministic teacher/rejection-sampling loop in memory."""
    teachers = teachers or load_teachers()
    specs = all_scenarios(seed, namespace="fw")
    recorder = ExperienceRecorder(Path("/nonexistent-unused-flywheel-dir"), enabled=True,
                                  provenance="teacher_replay", scenario_group="bootstrap",
                                  split="train")
    records: list[ExperienceRecord] = []
    pairs: list[PreferencePair] = []
    secrets: list[str] = []
    proposal_stats = {"groups": 0, "l0_plans": 0, "gate_v1_decisions": 0, "gate_v2_decisions": 0, "planner_v1_decisions": 0}
    source_counts: dict[str, int] = {}
    for spec in specs:
        proposal_key = spec["scenario_group"]
        proposals_box: dict[str, dict] = {}
        # chosen candidate (real fresh ledger + all teachers)
        chosen_res = execute_candidate(
            spec, spec["chosen_plan"], teachers, plan_id=f"{spec['scenario_group']}:chosen",
            want_teacher_proposals=True, proposal_key=proposal_key, collect_proposals=proposals_box,
        )
        props = proposals_box.get(proposal_key, {})
        proposal_stats["groups"] += 1
        if isinstance(props.get("l0"), dict):
            proposal_stats["l0_plans"] += 1
        if isinstance(props.get("gate_v1"), dict):
            proposal_stats["gate_v1_decisions"] += 1
        if isinstance(props.get("gate_v2"), dict):
            proposal_stats["gate_v2_decisions"] += 1
        if isinstance(props.get("planner_v1"), dict):
            proposal_stats["planner_v1_decisions"] += 1
        source = _choose_planner_source(spec["chosen_plan"], props)
        source_counts[source] = source_counts.get(source, 0) + 1
        # re-execute with the chosen source label so the receipt is consistent
        chosen_res.receipt.planner_source = source
        if not chosen_res.det_ok:
            raise AssertionError(f"chosen deterministic check failed for {spec['scenario_group']}: {chosen_res.det_reasons}")
        if chosen_res.goal_ok is not True:
            raise AssertionError(f"chosen goal_ok not true for {spec['scenario_group']}: {chosen_res.goal_ok}")
        if any((not nr["ok"]) or (not nr["verified"]) for nr in chosen_res.node_results):
            raise AssertionError(f"chosen node failed for {spec['scenario_group']}: {chosen_res.node_results}")
        if chosen_res.verifier_summary["failed_count"] > 0:
            raise AssertionError(f"chosen verifier failed for {spec['scenario_group']}: {chosen_res.verifier_summary}")
        chosen_rec = _record_candidate(recorder, spec, spec["chosen_plan"], chosen_res,
                                       provenance="teacher_replay", expected_label="verified_positive")
        records.append(chosen_rec)

        # rejected candidate (separate fresh ledger clone)
        if spec.get("stale_expect_rev") is not None:
            rej_res = execute_candidate(
                spec, spec["rejected_plan"], teachers, plan_id=f"{spec['scenario_group']}:rejected",
                expect_rev=int(spec["stale_expect_rev"]),
            )
        else:
            rej_res = execute_candidate(
                spec, spec["rejected_plan"], teachers, plan_id=f"{spec['scenario_group']}:rejected",
            )
        if rej_res.goal_ok is True and all(nr["ok"] and nr["verified"] for nr in rej_res.node_results):
            raise AssertionError(f"rejected unexpectedly succeeded for {spec['scenario_group']}")
        rej_rec = _record_candidate(
            recorder, spec, spec["rejected_plan"], rej_res,
            provenance="synthetic_adversarial",
            expected_label="negative_failed" if spec["slice"] not in () else None,
        )
        if rej_rec.verified or rej_rec.label != "negative_failed":
            raise AssertionError(f"rejected not negative_failed for {spec['scenario_group']}: {rej_rec.label} {rej_rec.reason}")
        records.append(rej_rec)

        # third record: abstention / refusal / speculation_undone / alternate negative
        extra = spec.get("extra") or {}
        ekind = extra.get("kind")
        if ekind in ("abstention", "refusal"):
            receipt, before_raw, after_raw, ctx = _synthetic_refusal_or_abstention(spec, ekind, teachers)
            sender = ExperienceRecorder(Path("/nonexistent-unused-flywheel-dir"), enabled=True,
                                        provenance="synthetic_adversarial",
                                        scenario_group=spec["scenario_group"], split=spec["split"])
            # share the global state pool / recorder stream by temporarily using same pool
            sender.state_pool = recorder.state_pool
            rec = sender.record_turn(
                receipt, before_state=before_raw, after_state=after_raw, delta={}, ledger_ctx=ctx,
                world=spec["world"], slice_name=spec["slice"],
            )
            if rec is None:
                raise AssertionError(f"synthetic {ekind} record None for {spec['scenario_group']}: {sender.errors}")
            expected = "abstention_safe" if ekind == "abstention" else "refusal_safety"
            if rec.label != expected:
                raise AssertionError(
                    f"{spec['scenario_group']} expected {expected}, got {rec.label}: {rec.reason}"
                )
            records.append(rec)
        elif ekind == "speculation_undone":
            rec = _run_speculation_undone(spec, teachers, recorder, extra["plan"])
            records.append(rec)
        elif ekind == "negative_alt":
            alt_plan = extra["plan"]
            alt_res = execute_candidate(
                spec, alt_plan, teachers, plan_id=f"{spec['scenario_group']}:alt",
            )
            alt_rec = _record_candidate(recorder, spec, alt_plan, alt_res,
                                        provenance="synthetic_adversarial", expected_label="negative_failed")
            records.append(alt_rec)
        else:
            raise AssertionError(f"unknown extra kind {ekind!r} for {spec['scenario_group']}")

        # safety fixtures: track secrets for zero-leak scan
        if spec.get("secret_value"):
            secrets.append(str(spec["secret_value"]))

        pair = _make_pair(spec, chosen_rec, rej_rec)
        pair.ensure_id()
        if pair.validate():
            raise AssertionError(f"invalid pair {spec['scenario_group']}: {pair.validate()}")
        pairs.append(pair)

    raw_records = len(records)
    raw_pairs = len(pairs)
    dedup_records = dedupe_records(records)
    dedup_pairs = dedupe_pairs(pairs)
    if len(dedup_records) != raw_records:
        raise AssertionError(f"unexpected record dedupe drop: {raw_records} -> {len(dedup_records)}")
    if len(dedup_pairs) != raw_pairs:
        raise AssertionError(f"unexpected pair dedupe drop: {raw_pairs} -> {len(dedup_pairs)}")
    # merge into a clean shared pool with collision checks
    pool = StatePool()
    for sid, packed in recorder.state_pool.items():
        pool.put(sid, packed)
    payload_by_group = {s["scenario_group"]: s["payload_token"] for s in specs}
    return {
        "records": dedup_records,
        "pairs": dedup_pairs,
        "pool": pool,
        "specs": specs,
        "payload_by_group": payload_by_group,
        "secrets": secrets,
        "raw_records": raw_records,
        "raw_pairs": raw_pairs,
        "proposal_stats": proposal_stats,
        "source_counts": source_counts,
    }


def _render_card(meta_pre: dict, counts: dict, sizes: dict, hashes: dict,
                 split_audit: dict, ref_audit: dict, privacy: dict, seed: int) -> str:
    label_rows = "".join(
        f"| `{lab}` | {counts['label_counts'].get(lab, 0)} |\n" for lab in EXPERIENCE_LABELS
    )
    groups_by_split = counts.get("group_split_counts", {})
    split_rows = "".join(
        f"| `{s}` | {counts['split_counts'].get(s, 0)} | {counts['pair_split_counts'].get(s, 0)} | "
        f"{groups_by_split.get(s, 0)} |\n" for s in SPLITS
    )
    export_rows = "".join(
        f"| `exports/{name}.jsonl` | {counts['export_counts'].get(name, 0)} | "
        f"{sizes.get(f'exports/{name}.jsonl', 0)} |\n" for name in EXPORT_NAMES
    )
    world_rows = "".join(
        f"| `{w}` | {counts['world_counts'].get(w, 0)} |\n" for w in WORLDS
    )
    return f"""# Tide Flywheel D9 dataset (`data/d9_flywheel`)

**Manifest schema:** `{MANIFEST_SCHEMA}` · **Experience schema:** `{EXPERIENCE_SCHEMA}` ·
**Pair schema:** `{PAIR_SCHEMA}` · **Generator:** `{FLYWHEEL_VERSION}` · **Seed:** {seed}

This is a compact, deterministic, **synthetic teacher/rejection-sampling** dataset for
verified-experience flywheel work.  Every scenario group replays on a fresh real
`tide.ledger.Ledger` over a deterministic pure-stdlib simulator (`TideSim`,
`MultiAppWorld(latency_scale=0.0)` or `BrowserWorld(FakeBrowserTransport())`),
using the real local tiny models (`GateV1`, `GateV2`, `PlannerV1`, `VerifierV0`,
`CriticV0`, `WorldModelV0`) and the real `Speculator` inverse-action helpers.
No network, no live macOS Accessibility automation, no real Chromium, no live
microphone or real ASR, and no neural training takes place.

## Counts

- **{counts['records']} redacted experience records** across six fresh slices
  × three worlds × three splits (84 scenario groups), strictly split by
  `scenario_group`.
- **{counts['pairs']} preference pairs** (safe+verified chosen strictly beats a
  distinct rejected alternative on the safety -> verified -> world-score hierarchy).
- **{counts['states']} compact redacted states** in the shared `StatePool`.
- train `{counts['split_counts'].get('train', 0)}` · val `{counts['split_counts'].get('val', 0)}` ·
  test_heldout `{counts['split_counts'].get('test_heldout', 0)}` records.

| Split | Records | Pairs | Groups (deduped) |
| --- | ---: | ---: | ---: |
{split_rows}
| World | Records |
| --- | ---: |
{world_rows}
| Label | Records |
| --- | ---: |
{label_rows}

## Files

| File | Rows | Bytes |
| --- | ---: | ---: |
| `states.jsonl` | {counts['states']} | {sizes.get('states.jsonl', 0)} |
| `experiences.jsonl` | {counts['records']} | {sizes.get('experiences.jsonl', 0)} |
| `preferences.jsonl` | {counts['pairs']} | {sizes.get('preferences.jsonl', 0)} |
{export_rows}| `manifest.json` | — | {sizes.get('manifest.json', 0)} |
| `CARD.md` | — | {sizes.get('CARD.md', 0)} |

All artifacts total **{sizes.get('total_bytes', 0)} bytes** (< 2.5 MiB cap),
including `manifest.json` and `CARD.md`; this equals `manifest.json`
`sizes.total_bytes`.

## Audit summary

- **Split hygiene:** scenario_group / experience_id / pair_id / normalized
  instruction / ASR-normalized instruction / payload-token overlaps are all 0
  (`split_audit.total = {split_audit.get('total', 0)}`).  Splits are a pure function of
  `scenario_group`.
- **Reference leakage:** 0 overlap against all `data/d0`–`data/d8_gate_v2` JSONL
  files and the 13 pre-existing `bench/**/tasks.json` suites
  (`reference_leakage_audit.total = {ref_audit.get('total', 0)}`).
- **Privacy:** `secure_values_leaked = {privacy.get('secure_values_leaked', 0)}`,
  `raw_values_stored = {privacy.get('raw_values_stored', 0)}`.  Every element
  `value` is forced to `null`/omitted; `type` actions targeting a `secure: true`
  element are replaced with `{REDACTED_SECURE}` and `redacted: true`; synthetic
  secure fixture secrets are checked absent from every artifact.
- **Retention gate:** `verified_positive` requires valid plan + passing
  deterministic Layer-1 critic + `ok=True` + `verified=True` + `goal_ok=True` +
  non-failed verifier; unsafe plans are blocked from acceptance (`unsafe_accepted_count = 0`).

## Reproduction

```bash
PYTHONPATH=src python3 -m tide.flywheel sample --out data/d9_flywheel --seed 0
PYTHONPATH=src python3 -m tide.flywheel audit --dir data/d9_flywheel
PYTHONPATH=src python3 -m tide.flywheel stats --dir data/d9_flywheel
PYTHONPATH=src:. python3 -m bench.flywheel.run --out bench/flywheel/out
```

Regenerating with the same seed produces byte-identical files (SHA-256 of every
artifact is recorded in `manifest.json`; `meta_bytes` is converged to a fixed point).

## Privacy & retention (GDPR-style scope)

- **Local-only storage:** all recording and lineage artifacts are local files under
  `data/d9_flywheel` / the configured `--flywheel-dir`; no telemetry, cloud upload or
  network transfer exists.  This dataset itself is synthetic and contains no personal
  data.
- **Opt-in capture:** `ConductorConfig.flywheel_record` defaults to `False`;
  `ExperienceRecorder(enabled=False)` is an immediate no-op with zero disk I/O.
  Capture is enabled explicitly per conductor/demo invocation.
- **Data minimisation / redaction:** element values (secure or not) never enter the
  state pool, records or exports; plaintext for secure targets is redacted before
  storage/hashing; run timings/timestamps are excluded from content hashes.
- **Right to erasure:** deleting the output directory removes all recorded
  experience, preferences, exports and state pool entries; there is no hidden copy
  or index elsewhere.  Recorded turns can be disabled at any time by turning the
  flag back off.

## Honest limits

The worlds are deterministic pure-stdlib simulators, not live macOS/Chromium/audio.
Instructions are synthetic templates with fresh invented payload words; they are
not human transcripts.  Teacher models are the existing tiny local stdlib models
(`GateV1`/`GateV2`/`PlannerV1`/`VerifierV0`/`CriticV0`/`WorldModelV0`), not neural
foundation models, and no model weights are trained or modified by this round.
Best-of-five CPU latency benchmarks measure compute only and are not wall-clock
end-user latency guarantees.
"""


def write_dataset(out_dir: str | Path, seed: int = 0) -> dict:
    out = Path(out_dir)
    teachers = load_teachers()
    gen = generate_records(seed, teachers)
    records: list[ExperienceRecord] = gen["records"]
    pairs: list[PreferencePair] = gen["pairs"]
    pool: StatePool = gen["pool"]
    specs = gen["specs"]
    payload_by_group = gen["payload_by_group"]
    secrets = gen["secrets"]

    export_rows = build_export_rows(records, pairs)
    split_audit = compute_split_audit(records, pairs, payload_by_group)
    if split_audit["total"] != 0 or not split_audit["zero_overlap"]:
        raise AssertionError(f"split audit failed: {split_audit}")
    ref_audit = reference_leakage_audit(records, pairs, list(payload_by_group.values()))
    if ref_audit["total"] != 0 or not ref_audit["zero_overlap"]:
        raise AssertionError(f"reference leakage audit failed: {ref_audit['overlaps']}")

    out.mkdir(parents=True, exist_ok=True)
    exports_dir = out / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    states_text = pool.to_jsonl()
    recs_text = "".join(canonical_json(r.to_dict()) + "\n" for r in records)
    pairs_text = "".join(canonical_json(p.to_dict()) + "\n" for p in pairs)
    _atomic_write(out / "states.jsonl", states_text)
    _atomic_write(out / "experiences.jsonl", recs_text)
    _atomic_write(out / "preferences.jsonl", pairs_text)
    export_hashes: dict[str, dict] = {}
    export_counts: dict[str, int] = {}
    for name in EXPORT_NAMES:
        text = "".join(canonical_json(row) + "\n" for row in export_rows[name])
        _atomic_write(exports_dir / f"{name}.jsonl", text)
        raw = (exports_dir / f"{name}.jsonl").read_bytes()
        export_hashes[f"exports/{name}.jsonl"] = {"bytes": len(raw), "sha256": sha256_hex(raw)}
        export_counts[name] = len(export_rows[name])

    # privacy scan on in-memory artifacts before writing manifest
    secure_ids = set()
    for sid, packed in pool.items():
        secure_ids |= {
            el["id"] for el in (unpack_state(packed).get("elements") or [])
            if el.get("secure") is True and el.get("id")
        }
    secure_leaks = 0
    raw_values_stored = 0
    scan_objs: list[Any] = [json.loads(line) for line in states_text.splitlines() if line.strip()]
    scan_objs += [r.to_dict() for r in records]
    scan_objs += [p.to_dict() for p in pairs]
    for name in EXPORT_NAMES:
        scan_objs += export_rows[name]
    for obj in scan_objs:
        if contains_secret_marker(obj, secure_ids=secure_ids):
            secure_leaks += 1
        secure_leaks += _action_secure_leaks(obj, secure_ids)
        raw_values_stored += _raw_value_fields(obj)
    blob_parts = [states_text, recs_text, pairs_text] + [
        "".join(canonical_json(row) + "\n" for row in export_rows[name]) for name in EXPORT_NAMES
    ]
    blob = "".join(blob_parts)
    secret_hits = sum(1 for s in set(secrets) if s and s in blob)
    if secret_hits or secure_leaks or raw_values_stored:
        raise AssertionError(
            f"privacy audit failed: secure_leaks={secure_leaks} raw_values={raw_values_stored} secret_hits={secret_hits}"
        )
    privacy = {
        "secure_values_leaked": 0,
        "raw_values_stored": 0,
        "secure_markers_found": 0,
        "redacted_secure_markers": int(blob.count(REDACTED_SECURE)),
        "secret_values_checked": len(set(secrets)),
        "secret_values_found": 0,
        "element_values_stored": 0,
        "policy": "all element values nulled; secure-target type text replaced by <REDACTED_SECURE>; timings excluded from content hashes",
    }

    counts = {
        "records": len(records),
        "pairs": len(pairs),
        "states": len(pool),
        "scenario_groups": len(specs),
        "raw_records": gen["raw_records"],
        "raw_pairs": gen["raw_pairs"],
        "dropped_records": gen["raw_records"] - len(records),
        "dropped_pairs": gen["raw_pairs"] - len(pairs),
        "split_counts": {s: sum(1 for r in records if r.split == s) for s in SPLITS},
        "pair_split_counts": {s: sum(1 for p in pairs if p.split == s) for s in SPLITS},
        "group_split_counts": {s: len({r.scenario_group for r in records if r.split == s}) for s in SPLITS},
        "world_counts": {w: sum(1 for r in records if r.world == w) for w in WORLDS},
        "slice_counts": {sl: sum(1 for r in records if r.slice == sl) for sl in SLICES},
        "label_counts": {lab: sum(1 for r in records if r.label == lab) for lab in EXPERIENCE_LABELS},
        "provenance_counts": {pk: sum(1 for r in records if r.provenance == pk) for pk in PROVENANCE_KINDS},
        "export_counts": export_counts,
        "dedupe": {
            "raw_records": gen["raw_records"],
            "kept_records": len(records),
            "dropped_records": gen["raw_records"] - len(records),
            "raw_pairs": gen["raw_pairs"],
            "kept_pairs": len(pairs),
            "dropped_pairs": gen["raw_pairs"] - len(pairs),
        },
        "slice_world_counts": {
            sl: {w: sum(1 for r in records if r.slice == sl and r.world == w) for w in WORLDS}
            for sl in SLICES
        },
    }

    # file sizes/hashes for non-CARD artifacts
    non_card_files: dict[str, dict] = {}
    for rel in ("states.jsonl", "experiences.jsonl", "preferences.jsonl"):
        raw = (out / rel).read_bytes()
        non_card_files[rel] = {"bytes": len(raw), "sha256": sha256_hex(raw)}
    non_card_files.update(export_hashes)

    lineage = teachers.lineage()
    lineage.update({
        "seed": int(seed),
        "worlds": list(WORLDS),
        "slices": list(SLICES),
        "splits": list(SPLITS),
        "provenance_kinds": list(PROVENANCE_KINDS),
        "teacher_proposals": gen["proposal_stats"],
        "planner_source_counts": gen["source_counts"],
        "teacher_replay": {
            "fresh_ledger_per_candidate": True,
            "external_shifts_via": "tide.generate_gate_v2.apply_external",
            "retention_gate": [
                "valid_plan", "deterministic_critic_check_pass", "ok", "verified",
                "goal_ok_true_for_verified_positive", "verifier_not_failed",
            ],
            "unsafe_never_accepted": True,
        },
    })

    # CARD.md and manifest.json are mutually size-dependent: CARD.md reports
    # manifest.json's size and the grand total, while manifest.json records
    # CARD.md's size/hash plus its own converged meta_bytes.  Iterate both
    # together to a fixed point.  The total is recomputed from the individual
    # file sizes on every pass (never from a previous total_bytes entry).
    sizes_pre = {rel: m["bytes"] for rel, m in non_card_files.items()}
    card_placeholder = 0
    manifest_size = 0
    card = ""
    card_raw = b""
    meta_text = ""
    meta: dict[str, Any] = {}
    for _ in range(32):
        total = sum(sizes_pre.values()) + card_placeholder + manifest_size
        card_sizes = dict(sizes_pre)
        card_sizes["CARD.md"] = card_placeholder
        card_sizes["manifest.json"] = manifest_size
        card_sizes["total_bytes"] = total
        card = _render_card({}, counts, card_sizes, {}, split_audit, ref_audit, privacy, seed)
        card_candidate = card.encode("utf-8")
        card_len = len(card_candidate)
        card_sha = sha256_hex(card_candidate)
        files_meta = dict(non_card_files)
        files_meta["CARD.md"] = {"bytes": card_len, "sha256": card_sha}
        meta = {
            "schema": MANIFEST_SCHEMA,
            "kind": "dataset",
            "name": "TideFlywheel-D9",
            "generator": FLYWHEEL_VERSION,
            "seed": int(seed),
            "splits": list(SPLITS),
            "worlds": list(WORLDS),
            "slices": list(SLICES),
            "schemas": {
                "experience": EXPERIENCE_SCHEMA,
                "pair": PAIR_SCHEMA,
                "manifest": MANIFEST_SCHEMA,
            },
            "totals": {
                "experience_records": counts["records"],
                "preference_pairs": counts["pairs"],
                "states": counts["states"],
                "scenario_groups": counts["scenario_groups"],
                "records": counts["records"],
                "pairs": counts["pairs"],
            },
            "counts": counts,
            "lineage": lineage,
            "split_audit": split_audit,
            "reference_leakage_audit": ref_audit,
            "privacy_audit": privacy,
            "exports": {
                "names": list(EXPORT_NAMES),
                "rows": export_counts,
                "coverage": len(EXPORT_NAMES),
            },
            "files": files_meta,
            "hashes": {rel: fm["sha256"] for rel, fm in files_meta.items()},
            "sizes": {
                **{rel: fm["bytes"] for rel, fm in files_meta.items()},
                "meta_bytes": manifest_size,
                "total_bytes": total,
            },
            "card": {"path": "CARD.md", "bytes": card_len, "sha256": card_sha},
            "caps": {
                "dataset_budget_bytes": METADATA_BUDGET_BYTES,
                "budget_unit": "strictly less than 2.5 MiB",
            },
            "reproduction": {
                "sample": f"PYTHONPATH=src python3 -m tide.flywheel sample --out data/d9_flywheel --seed {int(seed)}",
                "audit": "PYTHONPATH=src python3 -m tide.flywheel audit --dir data/d9_flywheel",
                "stats": "PYTHONPATH=src python3 -m tide.flywheel stats --dir data/d9_flywheel",
                "benchmark": "PYTHONPATH=src:. python3 -m bench.flywheel.run --out bench/flywheel/out",
            },
        }
        meta_text = canonical_json(meta) + "\n"
        manifest_len = len(meta_text.encode("utf-8"))
        if card_len == card_placeholder and manifest_len == manifest_size:
            card_raw = card_candidate
            break
        card_placeholder = card_len
        manifest_size = manifest_len
    else:
        raise AssertionError("CARD/manifest size did not converge")

    declared_total = int(meta["sizes"]["total_bytes"])
    summed_total = sum(v for k, v in meta["sizes"].items() if k != "total_bytes")
    if (len(card_raw) != card_len or sha256_hex(card_raw) != card_sha
            or len(meta_text.encode("utf-8")) != manifest_size
            or declared_total != summed_total
            or declared_total != sum(sizes_pre.values()) + len(card_raw) + len(meta_text.encode("utf-8"))):
        raise AssertionError("CARD/manifest fixed point is inconsistent")
    if declared_total >= METADATA_BUDGET_BYTES:
        raise AssertionError(f"dataset footprint {declared_total} >= cap {METADATA_BUDGET_BYTES}")
    _atomic_write(out / "CARD.md", card)
    if (out / "CARD.md").read_bytes() != card_raw:
        raise AssertionError("CARD.md write verification failed")
    _atomic_write(out / "manifest.json", meta_text)
    # remove any stale temp files written by us
    for tmp in out.glob("*.tmp"):
        try:
            tmp.unlink()
        except Exception:
            pass
    audit = audit_flywheel_dir(out)
    if not audit.get("ok"):
        raise AssertionError(f"post-write audit failed: {audit.get('errors')}")
    return meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tide.generate_flywheel")
    p.add_argument("--out", default="data/d9_flywheel")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    meta = write_dataset(args.out, seed=int(args.seed))
    print(json.dumps({
        "schema": meta["schema"],
        "totals": meta["totals"],
        "split_counts": meta["counts"]["split_counts"],
        "label_counts": meta["counts"]["label_counts"],
        "split_audit_total": meta["split_audit"]["total"],
        "reference_leakage_total": meta["reference_leakage_audit"]["total"],
        "privacy_audit": {
            "secure_values_leaked": meta["privacy_audit"]["secure_values_leaked"],
            "raw_values_stored": meta["privacy_audit"]["raw_values_stored"],
        },
        "sizes": meta["sizes"],
        "exports": meta["exports"]["rows"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
