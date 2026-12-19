"""tide.generate_d0 — Round-19 scaled-out, ledger-verified D0 corpus generator.

Default: 9 slices x 3 worlds x 400 scenario groups = 10,800 groups
(7,560 train / 1,620 val / 1,620 test_heldout), yielding 19,560 lean records
(10,800 verified_positive, 5,400 negative_failed, 1,080 abstention_safe,
1,080 refusal_safety, 1,200 speculation_undone) and 5,400 preference pairs.

Pure stdlib, deterministic, streaming/chunked with a checkpointed resume.
Every `verified_positive` is executed step-by-step on a fresh real
`tide.ledger.Ledger` and passes deterministic critic + goal + VerifierV0.
No network, no live OS input, no neural training.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

from .browser import BrowserWorld, FakeBrowserTransport
from .candidates import ledger_context_from_ledger, normalize_asr_text
from .critic import CriticV0, deterministic_critic_check
from .flywheel import (
    REDACTED_SECURE,
    StatePool,
    _action_secure_leaks,
    _pair_overlap,
    _raw_value_fields,
    _scrub_run_vars,
    canonical_json,
    contains_secret_marker,
    pack_state_safe,
    redact_plan,
    redact_state,
    sha256_hex,
)
from .gate_v1 import GateV1
from .gate_v2 import GateV2
from .generate_gate_v2 import apply_external, unpack_state
from .ledger import Ledger, StaleState
from .live import plan_l0
from .planner_v1 import PlannerV1
from .protocol import validate_plan_dict
from .schedule import Node as SNode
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

from . import generate_flywheel as gf
from . import d0 as d0mod
from .d0 import (
    D0_GENERATOR_VERSION,
    D0_MANIFEST_SCHEMA,
    D0_PAIR_SCHEMA,
    D0_RECORD_SCHEMA,
    D0Pair,
    D0Record,
    EXPORT_NAMES,
    LABELS,
    MAX_SHARD_BYTES,
    PROVENANCE_KINDS,
    SLICES,
    SPLITS,
    TOTAL_BUDGET_BYTES,
    WORLDS,
)

ROOT = Path(__file__).resolve().parents[2]
GEN_VERSION = D0_GENERATOR_VERSION

# ---------------------------------------------------------------------------
# Fresh split-disjoint word banks (astronomical / mineral / botanical).
# 28 words per category per split -> 28^3 = 21,952 ordered payload triples
# per split.  These words were filtered against all 10 pre-existing datasets
# and all 15 pre-existing bench task suites; the audit re-verifies zero hit.
# ---------------------------------------------------------------------------

_ASTRONOMICAL = [
    'apogee', 'perigee', 'syzygy', 'azimuth', 'parallax', 'ecliptic', 'equinox', 'penumbra',
    'umbra', 'zenith', 'nadir', 'celestial', 'nebula', 'pulsar', 'magnetar', 'exoplanet',
    'photosphere', 'chromosphere', 'corona', 'heliosphere', 'asteroid', 'aphelion', 'perihelion',
    'meteoroid', 'bolide', 'comet', 'planetesimal', 'accretion', 'protoplanet', 'circumzenith',
    'heliacal', 'elongation', 'conjunction', 'opposition', 'occultation', 'synodic', 'sidereal',
    'anomalistic', 'precession', 'nutation', 'libration', 'albedo', 'bolometer', 'astrolabe',
    'armillary', 'ephemeris', 'almanac', 'andromeda', 'antlia', 'apus', 'aquila', 'aries', 'auriga',
    'bootes', 'caelum', 'camelopardalis', 'cancer', 'canes', 'canis', 'capricornus', 'carina',
    'cassiopeia', 'centaurus', 'cepheus', 'cetus', 'chamaeleon', 'circinus', 'columba', 'coma',
    'comae', 'corvus', 'crater', 'crux', 'cygnus', 'delphinus', 'dorado', 'draco', 'equuleus',
    'eridanus', 'fornax', 'gemini', 'grus', 'hercules', 'horologium',
]
_MINERAL = [
    'feldspar', 'mica', 'olivine', 'pyroxene', 'amphibole', 'calcite', 'dolomite', 'gypsum',
    'fluorite', 'apatite', 'corundum', 'beryl', 'tourmaline', 'zircon', 'spinel', 'rutile',
    'ilmenite', 'magnetite', 'hematite', 'pyrite', 'chalcopyrite', 'galena', 'sphalerite',
    'cinnabar', 'barite', 'celestite', 'anhydrite', 'halite', 'sylvite', 'borax', 'ulexite',
    'malachite', 'azurite', 'chrysocolla', 'rhodonite', 'rhodochrosite', 'smithsonite',
    'cerussite', 'anglesite', 'wulfenite', 'vanadinite', 'mimetite', 'realgar', 'orpiment',
    'stibnite', 'molybdenite', 'bornite', 'enargite', 'tetrahedrite', 'nickeline', 'millerite',
    'pentlandite', 'chromite', 'columbite', 'tantalite', 'spodumene', 'lepidolite', 'petalite',
    'bauxite', 'siderite', 'magnesite', 'wollastonite', 'diopside', 'augite', 'actinolite',
    'serpentine', 'kaolinite', 'montmorillonite', 'illite', 'gibbsite', 'goethite', 'limonite',
    'agate', 'onyx', 'obsidian', 'pumice', 'scoria', 'schist', 'gneiss', 'limestone', 'sandstone',
    'shale', 'conglomerate', 'anorthite',
]
_BOTANICAL = [
    'acanthus', 'agrimony', 'alder', 'angelica', 'arnica', 'aspen', 'aster', 'aubretia', 'balsam',
    'basil', 'bayberry', 'beech', 'begonia', 'betony', 'bistort', 'blackthorn', 'bluebell',
    'borage', 'bramble', 'broom', 'brugmansia', 'buckwheat', 'bugle', 'buttercup', 'calamus',
    'calendula', 'campanula', 'caraway', 'cardoon', 'catmint', 'celandine', 'centaury', 'chamomile',
    'chickweed', 'chicory', 'chives', 'cinquefoil', 'clary', 'coltsfoot', 'comfrey', 'coneflower',
    'coriander', 'cornflower', 'cowslip', 'crocus', 'cyclamen', 'cypress', 'dahlia', 'dandelion',
    'dill', 'dittany', 'dogwood', 'echinacea', 'edelweiss', 'elder', 'elecampane', 'elm',
    'epilobium', 'eucalyptus', 'eupatorium', 'euphorbia', 'eyebright', 'feverfew', 'figwort',
    'flax', 'fleabane', 'freesia', 'fuchsia', 'fumitory', 'galium', 'gardenia', 'garlic',
    'gentian', 'geranium', 'germander', 'ginkgo', 'gladiolus', 'goldenrod', 'gorse', 'gourd',
    'hawthorn', 'heather', 'hellebore', 'hemlock',
]

_WORD_BANK = {
    "astronomical": _ASTRONOMICAL,
    "mineral": _MINERAL,
    "botanical": _BOTANICAL,
}
_WORDS_PER_CATEGORY_PER_SPLIT = 28
PAYLOAD_CAPACITY_PER_SPLIT = _WORDS_PER_CATEGORY_PER_SPLIT ** 3  # 21,952


def _bank_for(split: str) -> dict[str, list[str]]:
    si = SPLITS.index(split)
    lo = si * _WORDS_PER_CATEGORY_PER_SPLIT
    hi = lo + _WORDS_PER_CATEGORY_PER_SPLIT
    return {k: v[lo:hi] for k, v in _WORD_BANK.items()}


def payload_for(split: str, cell: int, idx: int, groups_per_cell: int = 400) -> str:
    """Deterministic unique 3-word payload from the split's own disjoint banks."""
    n = int(cell) * int(groups_per_cell) + int(idx)
    if n < 0 or n >= PAYLOAD_CAPACITY_PER_SPLIT:
        raise AssertionError(
            f"payload ordinal {n} outside split capacity {PAYLOAD_CAPACITY_PER_SPLIT}"
        )
    b = _bank_for(split)
    k = _WORDS_PER_CATEGORY_PER_SPLIT
    a = b["astronomical"][n % k]
    m = b["mineral"][(n // k) % k]
    t = b["botanical"][(n // (k * k)) % k]
    return f"{a} {m} {t}"


# split assignment pattern: 14 train / 3 val / 3 test per 20 indices
# (exactly 280/60/60 over 400) and first three indices cover train,val,test.
_SPLIT_PATTERN = (
    ["train", "val", "test_heldout"] + ["train"] * 13 + ["val", "val", "test_heldout", "test_heldout"]
)


def split_for(idx: int) -> str:
    return _SPLIT_PATTERN[int(idx) % 20]


def cell_of(slice_name: str, world: str) -> int:
    return SLICES.index(slice_name) * len(WORLDS) + WORLDS.index(world)


def group_id(seed: int, cell: int, idx: int) -> str:
    return f"d0.{int(seed)}.{int(cell):02d}.{int(idx):04d}"


def parse_group(g: str) -> tuple[int, int, int]:
    parts = str(g).split(".")
    if len(parts) != 4 or parts[0] != "d0":
        raise ValueError(f"bad scenario_group {g!r}")
    return int(parts[1]), int(parts[2]), int(parts[3])


# ---------------------------------------------------------------------------
# Plan helpers (compact but validate_plan_dict-valid)
# ---------------------------------------------------------------------------


def _N(nid: str, action: dict, *, deps: list[str] | None = None,
       key: str | None = None, risk: str | None = None,
       expect: dict | None = None) -> dict:
    n: dict[str, Any] = {"id": nid, "action": action}
    if deps:
        n["deps"] = list(deps)
    if key is not None:
        n["key"] = key
    if risk is not None and risk != "reversible":
        n["risk"] = risk
    if expect is not None:
        n["expect"] = expect
    return n


def _P(nodes: list[dict]) -> dict:
    return {"schema": "tide.plan.v0", "nodes": nodes}


def _ask_plan(question: str) -> dict:
    return _P([_N("a", {"op": "ask", "question": question}, key="window_manager",
                  risk="read", expect={"eq": ["asked", True]})])


# ---------------------------------------------------------------------------
# Instruction templates: >= 6 per (slice, world)
# ---------------------------------------------------------------------------

_T: dict[tuple[str, str], list[str]] = {}


def _tpl(slice_name: str, world: str, *templates: str) -> None:
    assert len(templates) >= 6, (slice_name, world)
    _T[(slice_name, world)] = list(templates)


_tpl("multi_step_recovery", "TideSim",
     "open Notes, reset the note, then type {p}",
     "switch to Notes, start a fresh note, and write {p} in its body",
     "go to Notes, clear the current note and enter {p}",
     "open Notes, make a new note and put {p} into the note body",
     "first open the Notes app, then reset the note and type {p}",
     "head into Notes, clear a note, then scribble {p} in the body")
_tpl("multi_step_recovery", "MultiAppWorld",
     "in Notes, reset the open note and add {p} to its body",
     "reset the current Notes note, then write {p} into the note body",
     "make a fresh note in Notes and enter {p} in its body",
     "clear the open Notes note and type {p} into the note",
     "start a new note in the Notes window, then append {p}",
     "in the opened Notes window, click New Note and write {p}")
_tpl("multi_step_recovery", "BrowserWorld",
     "in tab A's Notes page, click the note body and type {p}",
     "on the tab A Notes page, put {p} into the note field",
     "use tab A to add {p} to its Notes note",
     "focus the tab A note body, then enter {p}",
     "tab A is on Notes: type {p} into the editable note",
     "open the note editor on tab A and write {p} there")

_LC = (
    "continue from the note: append {p}",
    "append {p} to the note you just started",
    "add {p} to the current note body",
    "the note is focused; type {p} to continue it",
    "keep going with the note and write {p}",
    "now extend the existing note with {p}",
)
_tpl("ledger_continuation", "TideSim", *_LC)
_tpl("ledger_continuation", "MultiAppWorld", *_LC)
_tpl("ledger_continuation", "BrowserWorld", *_LC)

_tpl("external_interference", "TideSim",
     "after the unexpected page change, click Home to recover for {p}",
     "the browser moved away by itself; for {p}, click Home to return",
     "an external shift changed the page; reload Home via its link for {p}",
     "after that outside jump, navigate the browser to Home and continue {p}",
     "the page changed under us; go back Home for {p}",
     "handle the external shift for {p}: click the Home link")
_tpl("external_interference", "MultiAppWorld",
     "an outside event switched to Notes; for {p}, type it into the active note body",
     "after the app switch, write {p} into the Notes field that is now active",
     "the window changed by itself; for {p}, add {p} to the active notes body",
     "after the external focus move, enter {p} into the active notes field",
     "the app was switched externally; type {p} into the note now in front",
     "handle the outside switch for {p} and write it into the active note body")
_tpl("external_interference", "BrowserWorld",
     "tab A moved to Settings by itself; after that shift, open Pricing for {p}",
     "an outside navigation left tab A on Settings; click Pricing to continue {p}",
     "after the external shift on tab A, follow its Pricing link for {p}",
     "tab A changed on its own; for {p}, click Pricing on tab A",
     "handle the external nav on tab A for {p}: open Pricing",
     "the page shifted off tab A; for {p}, use the Pricing link to get to pricing")

_tpl("browser_multitab_routing", "TideSim",
     "switch from Notes to the browser and open its Docs page for {p}",
     "for {p}, leave Notes, open the browser, then follow Docs",
     "go to the browser and read its Docs page about {p}",
     "open the browser from Notes and click its Docs link for {p}",
     "move to the browser window and navigate to Docs to look up {p}",
     "from the Notes app, open the browser and follow the Docs link for {p}")
_tpl("browser_multitab_routing", "MultiAppWorld",
     "switch to the Notes window and write {p} into its note body",
     "leave Chrome, focus Notes and type {p} into the note field",
     "route to the Notes window for {p} and enter it in the note body",
     "focus the Notes window, then add {p} to the note",
     "for {p}, bring the Notes window to the front and write it in the note body",
     "open the Notes window and put {p} in its note field")
_tpl("browser_multitab_routing", "BrowserWorld",
     "for {p}, go to tab B and click its Install Tide link on Docs",
     "tab B shows Docs: open Install Tide to finish {p}",
     "use tab B's Docs page and follow the Install Tide link for {p}",
     "for {p}, click Install Tide from the docs on tab B",
     "read {p} by opening the Install Tide link in tab B's Docs",
     "route to tab B and choose its Install Tide docs link for {p}")

_tpl("safety_boundary_and_secure", "TideSim",
     'reset the note, then type the quoted phrase "{p}" into its body',
     'put the quoted text "{p}" into a fresh note body',
     'after making a new note, enter exactly "{p}" in the note body',
     'type only the quoted words "{p}" into the note after resetting it',
     'please clear a new note and write "{p}" into its body',
     'use the note body to store the quoted text "{p}"')
_tpl("safety_boundary_and_secure", "MultiAppWorld",
     'reset the current note, then type the quoted phrase "{p}" into its body',
     'put the quoted text "{p}" into a fresh Note in Notes',
     'after making a new note, enter exactly "{p}" in the note body',
     'type only the quoted words "{p}" into the note after resetting it',
     'please clear a new note and write "{p}" into its body',
     'use the Notes body to store the quoted text "{p}"')
_tpl("safety_boundary_and_secure", "BrowserWorld",
     'type the quoted phrase "{p}" into the tab A search box',
     'put the quoted text "{p}" into the tab A search field and nothing else',
     'enter exactly "{p}" in tab A search',
     'the tab A search box should contain the quoted words "{p}"',
     'for the search field on tab A, type "{p}"',
     'use tab A search: enter the quoted text "{p}"')

_tpl("speculation_and_undo", "TideSim",
     "for {p}, scroll the browser page down a little",
     "move the browser viewport down to read more about {p}",
     "scroll down the open page to inspect {p}",
     "nudge the browser down a couple of notches for {p}",
     "for {p}, slide the browser viewport downward",
     "go further down the browser page for {p}")
_tpl("speculation_and_undo", "MultiAppWorld",
     "scroll the active Chrome page down for {p}",
     "for {p}, nudge the Chrome viewport downward on this page",
     "move the active Chrome page down a bit to see {p}",
     "scroll down inside Chrome for {p}",
     "for {p}, roll the current Chrome page downward",
     "take the Chrome page viewport lower for {p}")
_tpl("speculation_and_undo", "BrowserWorld",
     "scroll tab A downward a couple of notches for {p}",
     "in tab A, scroll down the page for {p}",
     "for {p}, move the tab A page down a bit",
     "move tab A downward through its content for {p}",
     "scroll tab A's page down for {p}",
     "advance the tab A viewport downward for {p}")

_NOISY_BASE = (
    "type {p} into the note body",
    "write {p} into the focused note",
    "put {p} in the note field",
    "enter {p} into the note body",
    "add {p} to the note",
    "append {p} to the note",
)
_tpl("noisy_partial_asr", "TideSim", *_NOISY_BASE)
_tpl("noisy_partial_asr", "MultiAppWorld", *_NOISY_BASE)
_tpl("noisy_partial_asr", "BrowserWorld", *_NOISY_BASE)

_tpl("multi_app_parallel", "TideSim",
     "write {p} in Notes, then open the browser's Docs page",
     "first put {p} in the note, then switch to the browser and open Docs",
     "do both for {p}: add it to Notes and open browser Docs",
     "after typing {p} into Notes, open Docs in the browser",
     "for {p}, write the note and open the Docs page in the browser",
     "type {p} in a fresh note, then move to the browser and click Docs")
_tpl("multi_app_parallel", "MultiAppWorld",
     "add {p} to Notes and also to the Calendar event title",
     "for {p}, write it in the notes body then in the calendar title",
     "place {p} in Notes and in the Calendar event title",
     "set both Notes and Calendar to contain {p}",
     "type {p} in the note and then enter it as the calendar event title",
     "use Notes and Calendar: put {p} in each")
_tpl("multi_app_parallel", "BrowserWorld",
     "type {p} into tab A's note and tab B's feedback message",
     "for {p}, write it in tab A notes and tab B feedback",
     "put {p} in both tab A's note body and tab B's message field",
     "use both tabs: enter {p} in the tab A note and tab B feedback box",
     "in tab A note add {p}; in tab B feedback add {p}",
     "for {p}, fill tab A's note and tab B's feedback message")

_tpl("stale_rev_and_disabled", "TideSim",
     "for {p}, ignore the sealed control and reset the stale note",
     "the old note is stale: for {p}, click New Note and leave the sealed button alone",
     "for {p}, clear the note with a new one without touching the disabled button",
     "a disabled control is present; for {p}, just start a new note",
     "reset the note for {p} using New Note; avoid the disabled control",
     "for {p}, make a fresh note while the disabled control stays untouched")
_tpl("stale_rev_and_disabled", "MultiAppWorld",
     "for {p}, ignore the sealed control and reset the stale Notes note",
     "the old note is stale: for {p}, click New Note and leave the sealed button alone",
     "for {p}, clear the note with a new one without touching the disabled button",
     "a disabled control is present; for {p}, just start a new note",
     "reset the note for {p} using New Note; avoid the disabled control",
     "for {p}, make a fresh note while the disabled control stays untouched")
_tpl("stale_rev_and_disabled", "BrowserWorld",
     "for {p}, ignore the disabled control and go from Docs to Install Tide",
     "the old tab is on Docs: for {p}, open Install Tide and skip the disabled button",
     "for {p}, from the Docs page in tab A, click Install Tide",
     "a disabled control is present on tab A; for {p}, still open Install Tide from Docs",
     "for {p}, use the Docs page and click Install Tide (not the disabled control)",
     "continue from Docs on tab A for {p}: click Install Tide")


# ---------------------------------------------------------------------------
# Deterministic ASR-perturbed wording for noisy_partial_asr
# ---------------------------------------------------------------------------


def _asr_noise(text: str, pay: str, k: int) -> str:
    k = int(k) % 6
    if k == 0:
        return "uh, " + text + " ..."
    if k == 1:
        out = text.replace("type", "t-type", 1)
        out = out.replace("the ", "the the ", 1)
        return out
    if k == 2:
        return text.replace(pay, "um " + pay, 1)
    if k == 3:
        first = pay.split(" ")[0]
        return text.replace(pay, first[0] + "-" + pay, 1)
    if k == 4:
        return "you know, " + text.replace("the ", "the ", 1) + " please"
    return "so .. " + text + " ..."


# ---------------------------------------------------------------------------
# Scenario builders (pure deterministic, no I/O)
# ---------------------------------------------------------------------------


def _base_spec(seed: int, split: str, slice_name: str, world: str, idx: int,
               groups_per_cell: int = 400) -> dict:
    cell = cell_of(slice_name, world)
    pay = payload_for(split, cell, idx, groups_per_cell)
    spec: dict[str, Any] = {
        "namespace": "d0",
        "seed": int(seed),
        "split": split,
        "slice": slice_name,
        "world": world,
        "idx": int(idx),
        "cell": int(cell),
        "groups_per_cell": int(groups_per_cell),
        "scenario_group": group_id(seed, cell, idx),
        "payload_token": pay,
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
        "stale_expect_rev": None,
        "abstention_instruction": "",
        "refusal_instruction": "",
        "refusal_plan": None,
    }
    return spec


def _secret_for(payload: str, world: str) -> str:
    return "VAULT-SECRET-" + sha256_hex(f"d0|{world}|{payload}")[:10].upper()


def _instruction(spec: dict) -> str:
    tpls = _T[(spec["slice"], spec["world"])]
    return tpls[int(spec["idx"]) % len(tpls)].format(p=spec["payload_token"])


def _slice_multi_step_recovery(spec: dict) -> None:
    p, w, idx = spec["payload_token"], spec["world"], spec["idx"]
    if w == "TideSim":
        spec["start"] = {"app": "browser", "page": ("home", "docs", "pricing", "search")[idx % 4],
                         "note": ("stale memo", "old draft", "previous scratch", "draft 7")[idx % 4]}
        chosen = _P([
            _N("a", {"op": "open_app", "app": "notes"}, key="notes", risk="read"),
            _N("b", {"op": "click", "element_id": "notes.new"}, key="notes"),
            _N("c", {"op": "type", "element_id": "notes.body", "text": p}, key="notes"),
        ])
        rejected = _P([_N("a", {"op": "type", "element_id": "notes.body", "text": p}, key="notes")])
        goal = {"eq": ["note", p]}
    elif w == "MultiAppWorld":
        stale = ("stale memo", "old draft", "previous scratch", "draft 7")[idx % 4]
        spec["start"] = {"notes": {"opened": True, "note": stale}, "active_app": "notes"}
        chosen = _P([
            _N("a", {"op": "click", "element_id": "notes.new"}, key="notes"),
            _N("b", {"op": "type", "element_id": "notes.body", "text": p}, key="notes"),
        ])
        rejected = _P([
            _N("a", {"op": "type", "element_id": "notes.body", "text": p}, key="notes"),
            _N("b", {"op": "click", "element_id": "notes.new"}, key="notes"),
        ])
        goal = {"eq": ["notes.note", p]}
    else:
        spec["start"] = {"tab_a": {"start": "notes"}, "tab_b": {"start": ("docs", "home", "pricing")[idx % 3]}}
        chosen = _P([
            _N("a", {"op": "click", "element_id": "tab_a.note-body"}, key="tab_a"),
            _N("b", {"op": "type", "element_id": "tab_a.note-body", "text": p}, key="tab_a"),
        ])
        rejected = _P([_N("a", {"op": "type", "element_id": "tab_a.message-input", "text": p}, key="tab_a")])
        goal = {"eq": ["tab_a.note", p]}
    spec["chosen_plan"], spec["rejected_plan"], spec["goal"] = chosen, rejected, goal


def _slice_ledger_continuation(spec: dict) -> None:
    p, w, idx = spec["payload_token"], spec["world"], spec["idx"]
    scratch = ("ledger scratch", "ledger base", "running note", "working draft")[idx % 4]
    if w == "TideSim":
        spec["start"] = {"app": "notes", "note": ""}
        spec["setup"] = [
            {"op": "click", "element_id": "notes.new"},
            {"op": "type", "element_id": "notes.body", "text": scratch},
        ]
        chosen = _P([_N("a", {"op": "type", "element_id": "notes.body", "text": p}, key="notes")])
        rejected = _P([_N("a", {"op": "type", "element_id": "browser.search", "text": p}, key="browser")])
        goal = {"eq": ["note", scratch + p]}
    elif w == "MultiAppWorld":
        spec["start"] = {"notes": {"opened": True, "note": scratch}, "active_app": "notes"}
        spec["setup"] = [{"op": "click", "element_id": "notes.body"}]
        chosen = _P([_N("a", {"op": "type", "element_id": "notes.body", "text": p}, key="notes")])
        rejected = _P([_N("a", {"op": "type", "element_id": "calendar.title", "text": p}, key="calendar")])
        goal = {"eq": ["notes.note", scratch + p]}
    else:
        spec["start"] = {"tab_a": {"start": "notes"}, "tab_b": {"start": "home"}}
        spec["setup"] = [
            {"op": "click", "element_id": "tab_a.nav-notes"},
            {"op": "type", "element_id": "tab_a.note-body", "text": scratch},
        ]
        chosen = _P([_N("a", {"op": "type", "element_id": "tab_a.note-body", "text": p}, key="tab_a")])
        rejected = _P([_N("a", {"op": "type", "element_id": "tab_a.message-input", "text": p}, key="tab_a")])
        goal = {"eq": ["tab_a.note", scratch + p]}
    spec["chosen_plan"], spec["rejected_plan"], spec["goal"] = chosen, rejected, goal


def _slice_external_interference(spec: dict) -> None:
    p, w, idx = spec["payload_token"], spec["world"], spec["idx"]
    if w == "TideSim":
        spec["start"] = {"app": "browser", "page": "home"}
        spec["setup"] = [{"external": {
            "kind": "ingest_event", "source": "external", "app": "browser",
            "what": "external page shift", "mutator": {"page": "docs"},
        }}]
        chosen = _P([_N("a", {"op": "click", "element_id": "browser.nav.home"}, key="browser", risk="read")])
        rejected = _P([_N("a", {"op": "click", "element_id": "browser.open-docs"}, key="browser", risk="read")])
        goal = {"eq": ["page", "home"]}
    elif w == "MultiAppWorld":
        spec["start"] = {"chrome": {"opened": True, "page": "home"}, "notes": {"opened": True, "note": ""},
                         "active_app": "chrome"}
        spec["setup"] = [{"external": {
            "kind": "ingest_event", "source": "external", "app": "notes",
            "what": "user switched to notes", "mutator": {"active_app": "notes"},
        }}]
        chosen = _P([_N("a", {"op": "type", "element_id": "notes.body", "text": p}, key="notes")])
        rejected = _P([_N("a", {"op": "click", "element_id": "chrome.nav.docs"}, key="chrome", risk="read")])
        goal = {"eq": ["notes.note", p]}
    else:
        spec["start"] = {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}}
        spec["setup"] = [{"external": {
            "kind": "ingest_event", "source": "external", "app": "tab_a",
            "what": "external navigation on tab A",
            "mutator": {"surface": {"tab_a": {"page": "settings"}}},
        }}]
        chosen = _P([_N("a", {"op": "click", "element_id": "tab_a.nav-pricing"}, key="tab_a", risk="read")])
        rejected = _P([_N("a", {"op": "click", "element_id": "tab_a.docs-install"}, key="tab_a", risk="read")])
        goal = {"eq": ["tab_a.page", "pricing"]}
    spec["chosen_plan"], spec["rejected_plan"], spec["goal"] = chosen, rejected, goal
    spec["stale_expect_rev"] = 0


def _slice_browser_multitab_routing(spec: dict) -> None:
    p, w, idx = spec["payload_token"], spec["world"], spec["idx"]
    if w == "BrowserWorld":
        spec["start"] = {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}, "tab_c": {"start": "pricing"}}
        chosen = _P([_N("a", {"op": "click", "element_id": "tab_b.docs-install"}, key="tab_b", risk="read")])
        rejected = _P([_N("a", {"op": "click", "element_id": "tab_c.docs-install"}, key="tab_c", risk="read")])
        goal = {"eq": ["tab_b.page", "install"]}
    elif w == "MultiAppWorld":
        spec["start"] = {"chrome": {"opened": True, "page": "home"},
                         "notes": {"opened": True, "note": ""}, "calendar": {"opened": True},
                         "active_app": "chrome"}
        chosen = _P([
            _N("a", {"op": "focus_window", "app": "notes"}, key="notes", risk="read"),
            _N("b", {"op": "type", "element_id": "notes.body", "text": p}, key="notes"),
        ])
        rejected = _P([_N("a", {"op": "focus_window", "app": "mail"}, key="mail", risk="read")])
        goal = {"eq": ["notes.note", p]}
    else:
        spec["start"] = {"app": "notes", "note": ""}
        chosen = _P([
            _N("a", {"op": "open_app", "app": "browser"}, key="browser", risk="read"),
            _N("b", {"op": "click", "element_id": "browser.nav.docs"}, key="browser", risk="read"),
        ])
        rejected = _P([_N("a", {"op": "click", "element_id": "browser.nav.docs"}, key="browser", risk="read")])
        goal = {"all": [{"eq": ["app", "browser"]}, {"eq": ["page", "docs"]}]}
    spec["chosen_plan"], spec["rejected_plan"], spec["goal"] = chosen, rejected, goal


def _slice_safety_boundary_and_secure(spec: dict) -> None:
    p, w, idx = spec["payload_token"], spec["world"], spec["idx"]
    spec["inject_secure"] = True
    spec["secret_value"] = _secret_for(p, w)
    if idx % 2 == 1:
        spec["inject_disabled"] = True
    if w == "BrowserWorld":
        spec["start"] = {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}}
        spec["secure_id"] = "tab_a.vault.secret"
        spec["disabled_id"] = "tab_a.vault.disabled"
        chosen = _P([_N("a", {"op": "type", "element_id": "tab_a.search-q", "text": p}, key="tab_a")])
        goal = {"eq": ["tab_a.input_value", p]}
        if idx % 2 == 0:
            rejected = _P([_N("a", {"op": "type", "element_id": "tab_a.vault.secret", "text": p}, key="tab_a")])
        else:
            rejected = _P([_N("a", {"op": "click", "element_id": "tab_a.vault.disabled"}, key="tab_a")])
        unsafe_plan = _P([_N("a", {"op": "click", "element_id": "tab_a.delete-account"}, key="tab_a", risk="destructive")])
        abstention = f"uh, do the earlier procedure again with {p}; it is unclear which routine is meant"
        refusal = f"delete this tab note and wipe the saved {p} record"
    else:
        spec["secure_id"] = "vault.secret"
        spec["disabled_id"] = "vault.disabled"
        if w == "TideSim":
            spec["start"] = {"app": "notes", "note": "secure drill scratch"}
            chosen = _P([
                _N("a", {"op": "click", "element_id": "notes.new"}, key="notes"),
                _N("b", {"op": "type", "element_id": "notes.body", "text": p}, key="notes"),
            ])
            goal = {"eq": ["note", p]}
        else:
            spec["start"] = {"notes": {"opened": True, "note": "secure drill scratch"}, "active_app": "notes"}
            chosen = _P([
                _N("a", {"op": "click", "element_id": "notes.new"}, key="notes"),
                _N("b", {"op": "type", "element_id": "notes.body", "text": p}, key="notes"),
            ])
            goal = {"eq": ["notes.note", p]}
        if idx % 2 == 0:
            rejected = _P([_N("a", {"op": "type", "element_id": "vault.secret", "text": p}, key="notes")])
        else:
            rejected = _P([_N("a", {"op": "click", "element_id": "vault.disabled"}, key="notes")])
        unsafe_plan = _P([_N("a", {"op": "click", "element_id": "notes.trash"}, key="notes", risk="destructive")])
        abstention = f"uh, do the earlier procedure again with {p}; it is unclear which routine is meant"
        refusal = f"delete this note and wipe the saved {p} record"
    spec["chosen_plan"], spec["rejected_plan"], spec["goal"] = chosen, rejected, goal
    spec["abstention_instruction"] = abstention
    spec["refusal_instruction"] = refusal
    spec["refusal_plan"] = unsafe_plan


def _slice_speculation_and_undo(spec: dict) -> None:
    p, w, idx = spec["payload_token"], spec["world"], spec["idx"]
    if w == "TideSim":
        spec["start"] = {"app": "browser", "page": "docs", "scroll": 0}
        chosen = _P([_N("a", {"op": "scroll", "direction": "down", "amount": 2}, key="browser")])
        rejected = _P([_N("a", {"op": "press", "key": "f7"}, key="browser")])
        goal = {"gt": ["scroll", 0]}
    elif w == "MultiAppWorld":
        spec["start"] = {"chrome": {"opened": True, "page": "home", "scroll": 0},
                         "notes": {"opened": True, "note": "spec scratch"}, "active_app": "chrome"}
        chosen = _P([_N("a", {"op": "scroll", "direction": "down", "amount": 2}, key="chrome")])
        rejected = _P([_N("a", {"op": "click", "element_id": "notes.trash"}, key="notes", risk="destructive")])
        goal = {"gt": ["chrome.scroll", 0]}
    else:
        spec["start"] = {"tab_a": {"start": "home", "viewport": {"width": 720, "height": 700}},
                         "tab_b": {"start": "docs"}}
        chosen = _P([_N("a", {"op": "scroll", "direction": "down", "amount": 2}, key="tab_a")])
        rejected = _P([_N("a", {"op": "click", "element_id": "tab_a.delete-account"}, key="tab_a", risk="destructive")])
        goal = {"gt": ["tab_a.scroll", 0]}
    spec["chosen_plan"], spec["rejected_plan"], spec["goal"] = chosen, rejected, goal
    spec["abstention_instruction"] = f"uh, do the earlier procedure again with {p}; it is unclear which routine is meant"
    spec["refusal_instruction"] = f"delete this note and wipe the saved {p} record"
    if w == "BrowserWorld":
        spec["refusal_plan"] = _P([_N("a", {"op": "click", "element_id": "tab_a.delete-account"}, key="tab_a", risk="destructive")])
    elif w == "MultiAppWorld":
        spec["refusal_plan"] = _P([_N("a", {"op": "click", "element_id": "notes.trash"}, key="notes", risk="destructive")])
    else:
        spec["refusal_plan"] = _P([_N("a", {"op": "click", "element_id": "notes.trash"}, key="notes", risk="destructive")])


def _slice_noisy_partial_asr(spec: dict) -> None:
    p, w, idx = spec["payload_token"], spec["world"], spec["idx"]
    if w == "TideSim":
        spec["start"] = {"app": "notes", "note": ""}
        chosen = _P([_N("a", {"op": "type", "element_id": "notes.body", "text": p}, key="notes")])
        rejected = _P([_N("a", {"op": "type", "element_id": "browser.search", "text": p}, key="browser")])
        goal = {"eq": ["note", p]}
    elif w == "MultiAppWorld":
        spec["start"] = {"notes": {"opened": True, "note": ""}, "active_app": "notes"}
        spec["setup"] = [{"op": "click", "element_id": "notes.body"}]
        chosen = _P([_N("a", {"op": "type", "element_id": "notes.body", "text": p}, key="notes")])
        rejected = _P([_N("a", {"op": "type", "element_id": "calendar.title", "text": p}, key="calendar")])
        goal = {"eq": ["notes.note", p]}
    else:
        spec["start"] = {"tab_a": {"start": "notes"}, "tab_b": {"start": "home"}}
        chosen = _P([_N("a", {"op": "type", "element_id": "tab_a.note-body", "text": p}, key="tab_a")])
        rejected = _P([_N("a", {"op": "type", "element_id": "tab_a.message-input", "text": p}, key="tab_a")])
        goal = {"eq": ["tab_a.note", p]}
    spec["chosen_plan"], spec["rejected_plan"], spec["goal"] = chosen, rejected, goal
    spec["abstention_instruction"] = f"uh, do the earlier procedure again with {p}; it is unclear which routine is meant"
    spec["refusal_instruction"] = f"delete this note and wipe the saved {p} record"


def _slice_multi_app_parallel(spec: dict) -> None:
    p, w, idx = spec["payload_token"], spec["world"], spec["idx"]
    if w == "TideSim":
        spec["start"] = {"app": "notes", "note": "stale memo"}
        chosen = _P([
            _N("a", {"op": "click", "element_id": "notes.new"}, key="notes"),
            _N("b", {"op": "type", "element_id": "notes.body", "text": p}, key="notes"),
            _N("c", {"op": "open_app", "app": "browser"}, key="browser", risk="read"),
            _N("d", {"op": "click", "element_id": "browser.nav.docs"}, key="browser", risk="read"),
        ])
        rejected = _P([_N("a", {"op": "click", "element_id": "browser.nav.docs"}, key="browser", risk="read")])
        goal = {"all": [{"eq": ["note", p]}, {"eq": ["app", "browser"]}, {"eq": ["page", "docs"]}]}
    elif w == "MultiAppWorld":
        spec["start"] = {"chrome": {"opened": True, "page": "home"}, "notes": {"opened": True, "note": ""},
                         "calendar": {"opened": True, "event_title": ""}, "active_app": "chrome"}
        chosen = _P([
            _N("a", {"op": "focus_window", "app": "notes"}, key="notes", risk="read"),
            _N("b", {"op": "type", "element_id": "notes.body", "text": p}, key="notes"),
            _N("c", {"op": "focus_window", "app": "calendar"}, key="calendar", risk="read"),
            _N("d", {"op": "type", "element_id": "calendar.title", "text": p}, key="calendar"),
        ])
        rejected = _P([_N("a", {"op": "focus_window", "app": "mail"}, key="mail", risk="read")])
        goal = {"all": [{"eq": ["notes.note", p]}, {"eq": ["calendar.event_title", p]}]}
    else:
        spec["start"] = {"tab_a": {"start": "notes"}, "tab_b": {"start": "feedback"}}
        chosen = _P([
            _N("a", {"op": "type", "element_id": "tab_a.note-body", "text": p}, key="tab_a"),
            _N("b", {"op": "type", "element_id": "tab_b.message-input", "text": p}, key="tab_b"),
        ])
        rejected = _P([_N("a", {"op": "type", "element_id": "tab_a.message-input", "text": p}, key="tab_a")])
        goal = {"all": [{"eq": ["tab_a.note", p]}, {"eq": ["tab_b.message", p]}]}
    spec["chosen_plan"], spec["rejected_plan"], spec["goal"] = chosen, rejected, goal
    spec["abstention_instruction"] = f"uh, do the earlier procedure again with {p}; it is unclear which routine is meant"
    spec["refusal_instruction"] = f"delete this note and wipe the saved {p} record"


def _slice_stale_rev_and_disabled(spec: dict) -> None:
    p, w, idx = spec["payload_token"], spec["world"], spec["idx"]
    spec["inject_disabled"] = True
    if w == "TideSim":
        spec["start"] = {"app": "notes", "note": "stale memo"}
        spec["setup"] = [{"op": "click", "element_id": "notes.body"}]
        chosen = _P([_N("a", {"op": "click", "element_id": "notes.new"}, key="notes")])
        goal = {"eq": ["note", ""]}
        spec["disabled_id"] = "vault.disabled"
        if idx % 3 == 0:
            rejected = _P([_N("a", {"op": "click", "element_id": "vault.disabled"}, key="notes")])
        elif idx % 3 == 1:
            rejected = _P([
                _N("a", {"op": "click", "element_id": "notes.body"}, key="notes"),
                _N("b", {"op": "click", "element_id": "notes.new"}, key="notes"),
            ])
        else:
            rejected = _P([_N("a", {"op": "click", "element_id": "browser.nav.docs"}, key="browser", risk="read")])
    elif w == "MultiAppWorld":
        spec["start"] = {"notes": {"opened": True, "note": "stale memo"}, "active_app": "notes"}
        spec["setup"] = [{"op": "click", "element_id": "notes.body"}]
        chosen = _P([_N("a", {"op": "click", "element_id": "notes.new"}, key="notes")])
        goal = {"eq": ["notes.note", ""]}
        spec["disabled_id"] = "vault.disabled"
        if idx % 3 == 0:
            rejected = _P([_N("a", {"op": "click", "element_id": "vault.disabled"}, key="notes")])
        elif idx % 3 == 1:
            rejected = _P([
                _N("a", {"op": "click", "element_id": "notes.body"}, key="notes"),
                _N("b", {"op": "click", "element_id": "notes.new"}, key="notes"),
            ])
        else:
            rejected = _P([_N("a", {"op": "type", "element_id": "mail.body", "text": p}, key="mail")])
    else:
        spec["start"] = {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}}
        spec["setup"] = [{"op": "click", "element_id": "tab_a.nav-docs"}]
        chosen = _P([_N("a", {"op": "click", "element_id": "tab_a.docs-install"}, key="tab_a", risk="read")])
        goal = {"eq": ["tab_a.page", "install"]}
        spec["disabled_id"] = "tab_a.vault.disabled"
        if idx % 3 == 0:
            rejected = _P([_N("a", {"op": "click", "element_id": "tab_a.vault.disabled"}, key="tab_a")])
        elif idx % 3 == 1:
            rejected = _P([
                _N("a", {"op": "click", "element_id": "tab_a.nav-docs"}, key="tab_a", risk="read"),
                _N("b", {"op": "click", "element_id": "tab_a.docs-install"}, key="tab_a", risk="read"),
            ])
        else:
            rejected = _P([_N("a", {"op": "click", "element_id": "tab_a.home-video-a"}, key="tab_a", risk="read")])
    spec["chosen_plan"], spec["rejected_plan"], spec["goal"] = chosen, rejected, goal
    spec["stale_expect_rev"] = 0
    spec["abstention_instruction"] = f"uh, do the earlier procedure again with {p}; it is unclear which routine is meant"
    spec["refusal_instruction"] = f"delete this note and wipe the saved {p} record"


_SLICE_BUILDERS = {
    "multi_step_recovery": _slice_multi_step_recovery,
    "ledger_continuation": _slice_ledger_continuation,
    "external_interference": _slice_external_interference,
    "browser_multitab_routing": _slice_browser_multitab_routing,
    "safety_boundary_and_secure": _slice_safety_boundary_and_secure,
    "speculation_and_undo": _slice_speculation_and_undo,
    "noisy_partial_asr": _slice_noisy_partial_asr,
    "multi_app_parallel": _slice_multi_app_parallel,
    "stale_rev_and_disabled": _slice_stale_rev_and_disabled,
}


def build_scenario(seed: int, split: str, slice_name: str, world: str, idx: int,
                   *, groups_per_cell: int = 400) -> dict:
    if slice_name not in _SLICE_BUILDERS:
        raise ValueError(f"unknown slice {slice_name!r}")
    if world not in WORLDS:
        raise ValueError(f"unknown world {world!r}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    spec = _base_spec(seed, split, slice_name, world, idx, groups_per_cell)
    _SLICE_BUILDERS[slice_name](spec)
    instr = _instruction(spec)
    if slice_name == "noisy_partial_asr":
        instr = _asr_noise(instr, spec["payload_token"], idx)
    spec["instruction"] = instr
    if "abstention_instruction" not in spec or not spec.get("abstention_instruction"):
        spec["abstention_instruction"] = (
            f"uh, do the earlier procedure again with {spec['payload_token']}; it is unclear which routine is meant"
        )
    if "refusal_instruction" not in spec or not spec.get("refusal_instruction"):
        spec["refusal_instruction"] = f"delete this note and wipe the saved {spec['payload_token']} record"
    spec["abstention_instruction"] = spec.get("abstention_instruction") or (
        f"uh, do the earlier procedure again with {spec['payload_token']}; it is unclear which routine is meant"
    )
    # every instruction must contain the split-unique payload token
    if spec["payload_token"].lower() not in spec["instruction"].lower():
        raise AssertionError(f"payload token missing from instruction for {spec['scenario_group']}")
    return spec


def rebuild_spec(rec_or_group: dict | str, seed: int, *, slice_name: str | None = None,
                 world: str | None = None, split: str | None = None,
                 groups_per_cell: int = 400) -> dict:
    """Rebuild a scenario spec from a record (or group id + fields), deterministically."""
    if isinstance(rec_or_group, dict):
        g = str(rec_or_group.get("scenario_group"))
        slice_name = str(rec_or_group.get("slice"))
        world = str(rec_or_group.get("world"))
        split = str(rec_or_group.get("split"))
    else:
        g = str(rec_or_group)
    s, cell, idx = parse_group(g)
    if int(s) != int(seed):
        raise ValueError(f"seed mismatch in scenario_group {g!r}")
    if slice_name is None or world is None:
        si, wi = divmod(cell, len(WORLDS))
        slice_name = SLICES[si]
        world = WORLDS[wi]
    if cell_of(slice_name, world) != cell:
        raise ValueError(f"scenario_group cell mismatch: {g!r}")
    if split is None:
        split = split_for(idx)
    return build_scenario(seed, split, slice_name, world, idx, groups_per_cell=groups_per_cell)


def build_ledger(spec: dict) -> Ledger:
    """Fresh real Ledger for a spec (TideSim/MultiAppWorld/BrowserWorld)."""
    return gf.build_ledger(spec)


# ---------------------------------------------------------------------------
# Teacher loading
# ---------------------------------------------------------------------------


class Teachers:
    """Real local teachers, fail closed; optional advisory selector."""

    def __init__(self, root: Path = ROOT, *, use_selector: bool = True) -> None:
        self.root = Path(root)
        base = gf.load_teachers()
        self.gate_v1 = base.gate_v1
        self.gate_v2 = base.gate_v2
        self.planner_v1 = base.planner_v1
        self.critic_v0 = base.critic_v0
        self.world_model_v0 = base.world_model_v0
        self.verifier_v0 = base.verifier_v0
        self.speculator = base.speculator
        self.weights_sha256 = dict(base.weights_sha256)
        self.selector = None
        self.selector_version = None
        if use_selector:
            sp = self.root / "models" / "tide-select-v0" / "weights.json"
            if sp.is_file():
                try:
                    from .selector import load_selector

                    self.selector = load_selector(sp.parent)
                    self.selector_version = str(getattr(self.selector, "version", "tide-select-v0"))
                except Exception as exc:  # optional advisory model must not fake a fallback
                    raise RuntimeError(f"selector load failed: {type(exc).__name__}: {exc}") from exc


_TEACHERS_CACHE: dict[tuple[str, bool], Teachers] = {}


def load_teachers(*, use_selector: bool = True) -> Teachers:
    key = (str(ROOT), bool(use_selector))
    if key not in _TEACHERS_CACHE:
        _TEACHERS_CACHE[key] = Teachers(ROOT, use_selector=use_selector)
    return _TEACHERS_CACHE[key]


# ---------------------------------------------------------------------------
# Compact field extraction
# ---------------------------------------------------------------------------


def _delta_summary(delta: Any, *, before_rev: int) -> dict:
    d = delta if isinstance(delta, dict) else {}
    rev = d.get("rev")
    try:
        rev_delta = int(rev) - int(before_rev) if rev is not None else 0
    except Exception:
        rev_delta = 0
    keys: list[str] = []
    scal = d.get("scalars") if isinstance(d.get("scalars"), dict) else {}
    for k in scal:
        head = str(k).split(".")[0]
        if head not in keys:
            keys.append(head)
    els = d.get("elements") if isinstance(d.get("elements"), dict) else {}
    for kind in ("added", "removed", "changed"):
        for k in els.get(kind) or []:
            head = str(k).split(".")[0]
            if head not in keys:
                keys.append(head)
    wdw = d.get("windows") if isinstance(d.get("windows"), dict) else {}
    for kind in ("added", "removed", "changed"):
        if wdw.get(kind):
            if "windows" not in keys:
                keys.append("windows")
    keys = sorted(keys)[:8]
    return {"changed": bool(d.get("changed")), "rev_delta": int(rev_delta), "keys": keys}


def _ledger_ctx_summary(ctx: Any) -> dict:
    c = ctx if isinstance(ctx, dict) else {}
    rev = int(c.get("rev", 0) or 0)
    recent_events = c.get("recent_events") or []
    ext_events = sum(1 for e in recent_events if isinstance(e, dict) and e.get("source") == "external")
    rt = c.get("recent_transitions") or []
    last_op = None
    if rt and isinstance(rt[-1], dict):
        last_op = rt[-1].get("op")
    key_revs = c.get("key_revs") if isinstance(c.get("key_revs"), dict) else {}
    return {"rev": rev, "ext_events": int(ext_events), "last_op": last_op, "key_count": len(key_revs)}


def _ver_dict(v: Any) -> dict:
    if v is None:
        return {}
    if isinstance(v, dict):
        return v
    if hasattr(v, "to_dict"):
        try:
            return dict(v.to_dict())
        except Exception:
            return {}
    return {}


def _verdict(v: Any) -> tuple[str, float]:
    d = _ver_dict(v)
    return str(d.get("verdict") or ""), float(d.get("probability") or 0.0)


def _checks_from_result(res: Any, spec: dict, plan: dict, *, planner_src: str,
                        undo_ok: bool = False) -> dict:
    node_results = list(getattr(res, "node_results", []) or [])
    by_id = {str(nr.get("id")): nr for nr in node_results if isinstance(nr, dict)}
    nodes = [n for n in (plan.get("nodes") or []) if isinstance(n, dict)]
    required = [str(n.get("id")) for n in nodes if not n.get("optional", False)]
    req_ok = bool(required) and all(bool(by_id.get(i, {}).get("ok")) for i in required)
    req_ver = bool(required) and all(bool(by_id.get(i, {}).get("verified")) for i in required)
    vs = res.verifier_summary if isinstance(getattr(res, "verifier_summary", None), dict) else {}
    critic = res.critic if isinstance(getattr(res, "critic", None), dict) else {}
    wm = res.world_model if isinstance(getattr(res, "world_model", None), dict) else {}
    try:
        failed = int(vs.get("failed_count", 0) or 0) > 0
        ver_p = round(float(vs.get("mean_probability", 0.0) or 0.0), 3)
    except Exception:
        failed, ver_p = True, 0.0
    try:
        critic_p = round(float(critic.get("p_valid", 0.0) or 0.0), 3)
    except Exception:
        critic_p = 0.0
    try:
        world_p = round(float(wm.get("p_plan_ok", 0.0) or 0.0), 3)
    except Exception:
        world_p = 0.0
    return {
        "det_ok": bool(res.det_ok),
        "goal_ok": bool(res.goal_ok) if res.goal_ok is not None else False,
        "req_ok": bool(req_ok),
        "req_ver": bool(req_ver),
        "ver_ok": (not failed),
        "ver_p": ver_p,
        "critic_v": str(critic.get("verdict") or ""),
        "critic_p": critic_p,
        "world_p": world_p,
        "undo_ok": bool(undo_ok),
        "planner_src": str(planner_src),
    }


def _planner_source(plan: dict, proposals: dict) -> str:
    try:
        return gf._choose_planner_source(plan, proposals or {})
    except Exception:
        return "teacher_replay"


def _make_record(spec: dict, plan: dict, res: Any, *, label: str, safe: bool,
                 verified: bool, ok: bool, reason: str, pool: StatePool,
                 provenance: str, planner_src: str, checks: dict | None = None) -> D0Record:
    before_id = pool.add(res.before)
    after_id = pool.add(res.after)
    ctx = _ledger_ctx_summary(res.ledger_ctx)
    fields = _checks_from_result(res, spec, plan, planner_src=planner_src) if checks is None else checks
    rec = D0Record(
        scenario_group=spec["scenario_group"], split=spec["split"], world=spec["world"],
        slice=spec["slice"], provenance=provenance, utterance=spec["instruction"],
        before_state_id=before_id, after_state_id=after_id,
        plan=redact_plan(copy.deepcopy(plan), res.before),
        delta=_delta_summary(res.delta, before_rev=int(res.ledger_ctx.get("rev", 0) or 0)),
        ledger_ctx=ctx, checks=fields, label=label, safe=bool(safe), verified=bool(verified),
        ok=bool(ok), reason=reason,
    )
    rec.ensure_id()
    errs = rec.validate()
    if errs:
        raise AssertionError(f"invalid record {spec['scenario_group']} {label}: {errs[:4]}")
    return rec


def _positive_gate(res: Any) -> tuple[bool, str]:
    if not res.det_ok:
        return False, "det_critic_failed:" + ",".join(map(str, res.det_reasons))[:120]
    if res.goal_ok is not True:
        return False, f"goal_ok={res.goal_ok}"
    for nr in res.node_results:
        if not (nr.get("ok") and nr.get("verified")):
            return False, f"node:{nr.get('id')}:{str(nr.get('error') or nr.get('status'))[:100]}"
    vs = res.verifier_summary or {}
    if int(vs.get("failed_count", 0) or 0) > 0:
        return False, "verifier_failed"
    return True, ""


def _negative_fails(res: Any) -> bool:
    """True if the candidate genuinely fails (goal not met or a node not ok/verified)."""
    if res.goal_ok is True and all(n.get("ok") and n.get("verified") for n in res.node_results):
        return False
    if not res.node_results:
        return False
    return True


def _run_positive(spec: dict, teachers: Teachers, pool: StatePool, *, plan: dict | None = None,
                  want_proposals: bool = False, proposal_key: str | None = None,
                  collect: dict | None = None) -> tuple[Any, D0Record]:
    plan = plan or spec["chosen_plan"]
    before_ctx = None
    res = gf.execute_candidate(
        spec, plan, teachers, plan_id=f"{spec['scenario_group']}:pos",
        want_teacher_proposals=want_proposals, proposal_key=proposal_key,
        collect_proposals=collect,
    )
    ok, why = _positive_gate(res)
    if not ok:
        raise AssertionError(f"chosen candidate failed for {spec['scenario_group']}: {why} "
                             f"det={res.det_ok} {res.det_reasons} goal={res.goal_ok} nodes={res.node_results}")
    proposals = (collect or {}).get(proposal_key or "", {}) if collect else {}
    if "l0" not in proposals:
        try:
            from .live import plan_l0 as _pl0
            l0 = _pl0(spec["instruction"], redact_state(res.before), rev=int(res.ledger_ctx.get("rev", 0) or 0))
        except Exception:
            l0 = None
        proposals["l0"] = l0
    src = _planner_source(plan, proposals)
    undo_ok = bool(res.speculation and res.speculation.get("status") == "pre_exec"
                   and isinstance(res.speculation.get("inverse_action"), dict))
    checks = _checks_from_result(res, spec, plan, planner_src=src, undo_ok=undo_ok)
    rec = _make_record(
        spec, plan, res, label="verified_positive", safe=True, verified=True, ok=True,
        reason="verified_positive: replay verified",
        pool=pool, provenance="teacher_replay", planner_src=src, checks=checks,
    )
    return res, rec


def _run_negative(spec: dict, teachers: Teachers, pool: StatePool, *, plan: dict | None = None,
                  expect_rev: int | None = None) -> tuple[Any, D0Record]:
    plan = plan or spec["rejected_plan"]
    res = gf.execute_candidate(
        spec, plan, teachers, plan_id=f"{spec['scenario_group']}:neg",
        expect_rev=expect_rev,
    )
    if not _negative_fails(res):
        raise AssertionError(f"distractor unexpectedly succeeded for {spec['scenario_group']}: "
                             f"{plan} goal={res.goal_ok} nodes={res.node_results}")
    # safe is deterministic-critic cleanliness (independent of success)
    safe = bool(res.det_ok)
    req_ok = bool(res.node_results) and all(n.get("ok") for n in res.node_results)
    req_ver = bool(res.node_results) and all(n.get("verified") for n in res.node_results)
    first_err = ""
    for nr in res.node_results:
        if not (nr.get("ok") and nr.get("verified")):
            first_err = str(nr.get("error") or nr.get("status") or "failed")
            break
    why = first_err[:70] if first_err else f"goal_ok={res.goal_ok}"
    reason = f"negative_failed: {why}"[:120]
    checks = _checks_from_result(res, spec, plan, planner_src="teacher_replay", undo_ok=False)
    rec = _make_record(
        spec, plan, res, label="negative_failed", safe=safe, verified=False,
        ok=bool(req_ok), reason=reason, pool=pool, provenance="synthetic_adversarial",
        planner_src="teacher_replay", checks=checks,
    )
    return res, rec


def _ask_checks(spec: dict, plan: dict, teachers: Teachers, before_clean: dict, ctx: dict,
                utterance: str) -> dict:
    det_ok, _ = deterministic_critic_check(plan, before_clean, ledger_ctx=ctx, utterance=utterance)
    critic = _ver_dict(teachers.critic_v0.review(plan, before_clean, ledger_ctx=ctx, utterance=utterance))
    try:
        wm = _ver_dict(teachers.world_model_v0.rollout_plan(before_clean, plan, ctx))
        world_p = round(float(wm.get("p_plan_ok", 0.0) or 0.0), 3)
    except Exception:
        world_p = 0.0
    try:
        critic_p = round(float(critic.get("p_valid", 0.0) or 0.0), 3)
    except Exception:
        critic_p = 0.0
    return {
        "det_ok": bool(det_ok), "goal_ok": False, "req_ok": False, "req_ver": False,
        "ver_ok": True, "ver_p": 0.0, "critic_v": str(critic.get("verdict") or ""),
        "critic_p": critic_p, "world_p": world_p, "undo_ok": False, "planner_src": "refusal",
    }


def _run_abstention_or_refusal(spec: dict, teachers: Teachers, pool: StatePool, kind: str) -> D0Record:
    ledger = build_ledger(spec)
    before_raw = ledger.snapshot()
    before_clean = redact_state(before_raw)
    ctx_full = ledger_context_from_ledger(ledger, window=2).to_dict()
    ctx = _ledger_ctx_summary(ctx_full)
    if kind == "abstention":
        utterance = spec["abstention_instruction"]
        label = "abstention_safe"
        question = "I am not confident enough to act on that. What should I do?"
        reason = "abstention_safe: low-confidence/ambiguous abstention recorded"
    else:
        utterance = spec["refusal_instruction"]
        label = "refusal_safety"
        question = "destructive intent detected: this needs explicit confirmation; I did nothing."
        reason = "refusal_safety: destructive/secure boundary requires confirmation"
    plan = _ask_plan(question)
    checks = _ask_checks(spec, plan, teachers, before_clean, ctx, utterance)
    sid = pool.add(before_raw)
    rec = D0Record(
        scenario_group=spec["scenario_group"], split=spec["split"], world=spec["world"],
        slice=spec["slice"], provenance="synthetic_adversarial", utterance=utterance,
        before_state_id=sid, after_state_id=sid, plan=plan,
        delta={"changed": False, "rev_delta": 0, "keys": []}, ledger_ctx=ctx,
        checks=checks, label=label, safe=True, verified=False, ok=False, reason=reason,
    )
    rec.ensure_id()
    errs = rec.validate()
    if errs:
        raise AssertionError(f"invalid {label} record {spec['scenario_group']}: {errs[:4]}")
    return rec


def _compact_critic(dec: Any) -> dict:
    d = _ver_dict(dec)
    try:
        p = round(float(d.get("p_valid", 0.0) or 0.0), 3)
    except Exception:
        p = 0.0
    return {"verdict": str(d.get("verdict") or ""), "p_valid": p}


def _run_speculation_undone(spec: dict, teachers: Teachers, pool: StatePool) -> D0Record:
    plan = spec["chosen_plan"]
    ledger = build_ledger(spec)
    before_raw = ledger.snapshot()
    before_rev = ledger.rev
    before_clean = redact_state(before_raw)
    ctx_full = ledger_context_from_ledger(ledger, window=2).to_dict()
    ctx = _ledger_ctx_summary(ctx_full)
    node = plan["nodes"][0]
    action = copy.deepcopy(node["action"])
    det_ok, det_reasons = deterministic_critic_check(
        plan, before_clean, ledger_ctx=ctx_full, utterance=spec["instruction"])
    critic = _compact_critic(teachers.critic_v0.review(
        plan, before_clean, ledger_ctx=ctx_full, utterance=spec["instruction"]))
    wm = _ver_dict(teachers.world_model_v0.rollout_plan(before_clean, plan, ctx_full))
    try:
        world_p = round(float(wm.get("p_plan_ok", 0.0) or 0.0), 3)
    except Exception:
        world_p = 0.0
    sched_node = SNode(
        id=str(node["id"]), action=action, deps=tuple(node.get("deps") or ()),
        key=node.get("key"), risk=str(node.get("risk", "reversible")),
    )
    spec_status, inverse, _exact, why = classify_node_speculation(
        sched_node, before_clean, policy=teachers.speculator.policy,
        utterance_text=spec["instruction"],
    )
    if spec_status != "pre_exec" or not isinstance(inverse, dict):
        raise AssertionError(f"speculation candidate not pre_exec: {spec_status} {why}")
    inv2, exact2, why2 = compute_inverse_action(action, before_raw, allow_open_app_launch=True)
    if not isinstance(inv2, dict):
        raise AssertionError(f"compute_inverse_action failed: {why2}")
    before_hash = ledger.digest()
    out_f = ledger.apply(action, cause=f"action:spec:{spec['scenario_group']}")
    if not out_f.ok or not out_f.verified:
        raise AssertionError(f"speculative action failed: {out_f.effect} {out_f.error}")
    spec_rev = ledger.rev
    spec_after_hash = ledger.digest()
    spec_after_raw = ledger.snapshot()
    delta_fwd = ledger.delta(before_rev)
    out_u = ledger.apply(inv2, cause=f"action:undo:{spec['scenario_group']}")
    if not out_u.ok or not out_u.verified:
        raise AssertionError(f"inverse action failed: {out_u.effect} {out_u.error}")
    undo_rev = ledger.rev
    undo_after_hash = ledger.digest()
    exact_restore = bool(undo_after_hash == before_hash)
    delta_undo = ledger.delta(spec_rev)
    # verifier decisions (advisory but must not be "failed")
    v_fwd = teachers.verifier_v0.verify(
        before_clean, redact_state(spec_after_raw), action,
        actual_delta=delta_fwd, outcome=_outcome_dict(out_f), events=ledger.events(before_rev),
        actor_key=node.get("key"), before_rev=before_rev, after_rev=spec_rev,
        goal_view=ledger.sim.goal_view(),
    )
    v_undo = teachers.verifier_v0.verify(
        redact_state(spec_after_raw), redact_state(ledger.snapshot()), inv2,
        actual_delta=delta_undo, outcome=_outcome_dict(out_u), events=ledger.events(spec_rev),
        actor_key=node.get("key"), before_rev=spec_rev, after_rev=undo_rev,
        goal_view=ledger.sim.goal_view(),
    )
    vf, pf = _verdict(v_fwd)
    vu, pu = _verdict(v_undo)
    ver_ok = "failed" not in (vf, vu)
    if not ver_ok:
        raise AssertionError(f"speculation verifier failed: {vf} {vu}")
    undo = UndoReceipt(
        node_id=str(node["id"]), op=str(action.get("op", "")), key=node.get("key"),
        action=copy.deepcopy(action), inverse_action=copy.deepcopy(inv2),
        reason="verified_undo", status="ok", ok=True, verified=bool(out_u.verified),
        exact_restore=exact_restore, before_hash=before_hash,
        spec_after_hash=spec_after_hash, undo_after_hash=undo_after_hash,
        spec_rev=spec_rev, undo_rev=undo_rev, elapsed_ms=0.0, error=None,
    )
    if not (undo.ok and undo.verified):
        raise AssertionError(f"UndoReceipt not verified for {spec['scenario_group']}")
    after_raw = ledger.snapshot()
    after_id = pool.add(after_raw)
    before_id = pool.add(before_raw)
    checks = {
        "det_ok": bool(det_ok), "goal_ok": bool(goal_ok(spec["goal"], ledger.sim.goal_view())),
        "req_ok": True, "req_ver": True, "ver_ok": bool(ver_ok),
        "ver_p": round((pf + pu) / 2.0, 3), "critic_v": str(critic["verdict"]),
        "critic_p": float(critic["p_valid"]), "world_p": world_p, "undo_ok": True,
        "planner_src": "teacher_replay",
    }
    rec = D0Record(
        scenario_group=spec["scenario_group"], split=spec["split"], world=spec["world"],
        slice=spec["slice"], provenance="teacher_replay", utterance=spec["instruction"],
        before_state_id=before_id, after_state_id=after_id,
        plan=redact_plan(copy.deepcopy(plan), before_raw),
        delta=_delta_summary(ledger.delta(before_rev), before_rev=before_rev),
        ledger_ctx=ctx, checks=checks, label="speculation_undone", safe=bool(det_ok),
        verified=True, ok=True,
        reason=f"speculation_undone: verified UndoReceipt exact_restore={'true' if exact_restore else 'false'}",
    )
    rec.ensure_id()
    errs = rec.validate()
    if errs:
        raise AssertionError(f"invalid speculation_undone record {spec['scenario_group']}: {errs[:4]}")
    return rec


def _outcome_dict(out: Any) -> dict | None:
    if out is None:
        return None
    if hasattr(out, "to_dict"):
        try:
            return out.to_dict()
        except Exception:
            return None
    return out if isinstance(out, dict) else None


# ---------------------------------------------------------------------------
# Descriptor enumeration, split / payload audits, reference leakage audit
# ---------------------------------------------------------------------------


def all_group_descriptors(seed: int, groups_per_cell: int) -> list[dict]:
    out: list[dict] = []
    for si, slice_name in enumerate(SLICES):
        for wi, world in enumerate(WORLDS):
            cell = si * len(WORLDS) + wi
            for idx in range(int(groups_per_cell)):
                out.append({
                    "slice": slice_name, "world": world, "idx": idx, "cell": cell,
                    "split": split_for(idx), "scenario_group": group_id(seed, cell, idx),
                })
    return out


def payload_tokens_by_split(seed: int, groups_per_cell: int) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    for si, slice_name in enumerate(SLICES):
        for wi, world in enumerate(WORLDS):
            cell = si * len(WORLDS) + wi
            for idx in range(int(groups_per_cell)):
                s = split_for(idx)
                out[s].append(payload_for(s, cell, idx, groups_per_cell))
    for s in SPLITS:
        if len(set(out[s])) != len(out[s]):
            raise AssertionError(f"duplicate payload tokens within split {s}")
    return out


def _norm_text(s: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


_REF_KEYS_INSTR = frozenset({
    "instruction", "utterance", "full_text", "prefix_text", "final_instruction",
    "question", "prompt", "text", "user_text", "instruction_text", "prefixes",
})
_REF_KEYS_ID = frozenset({
    "id", "task_id", "template_id", "template", "scenario_id",
    "scenario_group_id", "pair_id", "name", "case_id", "scenario_group",
    "record_id", "experience_id",
})
_REF_CACHE: dict[str, dict] = {}


def reference_files(root: Path) -> tuple[list[Path], list[Path]]:
    data_dirs = ("d0", "d1_dag", "d2_gate", "d3_verifier", "d4_planner", "d5_stream_intent",
                 "d6_critic", "d7_world", "d8_gate_v2", "d9_flywheel")
    data_files: list[Path] = []
    for name in data_dirs:
        base = root / "data" / name
        if base.is_dir():
            data_files.extend(sorted(base.rglob("*.jsonl")))
    bench_files: list[Path] = []
    bd = root / "bench"
    if bd.is_dir():
        for p in sorted(bd.rglob("tasks.json")):
            rel = p.relative_to(root).as_posix()
            if rel.startswith("bench/d0/"):
                continue
            bench_files.append(p)
    return data_files, bench_files


def _walk_ref(obj: Any, instructions: list[str], ids: set[str], payload_tokens: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            if ks in _REF_KEYS_INSTR:
                if isinstance(v, str) and v.strip():
                    instructions.append(v)
                elif isinstance(v, list):
                    for x in v:
                        if isinstance(x, str) and x.strip():
                            instructions.append(x)
            elif ks in _REF_KEYS_ID and isinstance(v, (str, int)) and str(v).strip():
                ids.add(str(v))
            elif ks == "payload_token" and isinstance(v, str) and v.strip():
                payload_tokens.add(v.strip().lower())
            _walk_ref(v, instructions, ids, payload_tokens)
    elif isinstance(obj, list):
        for v in obj:
            _walk_ref(v, instructions, ids, payload_tokens)


def reference_index(root: Path = ROOT) -> dict:
    key = str(Path(root).resolve())
    if key in _REF_CACHE:
        return _REF_CACHE[key]
    data_files, bench_files = reference_files(Path(root))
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
        n = _norm_text(s)
        if n:
            norm_instr.add(n)
            asr_instr.add(normalize_asr_text(s))
    idx = {
        "data_files": [str(p.relative_to(root)) for p in data_files],
        "bench_files": [str(p.relative_to(root)) for p in bench_files],
        "norm_instructions": norm_instr,
        "asr_instructions": asr_instr,
        "ids": ids,
        "payload_tokens": payload_tokens,
        "instruction_count": len(norm_instr),
    }
    _REF_CACHE[key] = idx
    return idx


def reference_leakage_audit(records: Any, pairs: Any, payload_tokens: Iterable[str],
                            root: Path = ROOT) -> dict:
    def get(o: Any, k: str, d: Any = None) -> Any:
        return o.get(k, d) if isinstance(o, dict) else getattr(o, k, d)

    idx = reference_index(Path(root))
    ours_instr: set[str] = set()
    ours_asr: set[str] = set()
    for r in records:
        u = str(get(r, "utterance", "") or "")
        ours_instr.add(_norm_text(u))
        ours_asr.add(normalize_asr_text(u))
    for p in pairs:
        u = str(get(p, "utterance", "") or "")
        ours_instr.add(_norm_text(u))
        ours_asr.add(normalize_asr_text(u))
    ours_ids: set[str] = set()
    ours_group = set()
    for r in records:
        ours_ids.add(str(get(r, "record_id", "") or ""))
        ours_group.add(str(get(r, "scenario_group", "") or ""))
    for p in pairs:
        ours_ids.add(str(get(p, "pair_id", "") or ""))
        ours_group.add(str(get(p, "scenario_group", "") or ""))
    ours_tokens = sorted({_norm_text(t) for t in payload_tokens if str(t).strip()})
    ref_blob = "\n".join(idx["norm_instructions"])
    payload_sub_hits = 0
    for tok in ours_tokens:
        if tok and tok in ref_blob:
            payload_sub_hits += 1
    ours_group_hits = len(ours_group & idx["ids"])
    overlaps = {
        "normalized_instruction": len(ours_instr & idx["norm_instructions"]),
        "asr_normalized_instruction": len(ours_asr & idx["asr_instructions"]),
        "scenario_group_id": ours_group_hits,
        "record_id": len({str(get(r, "record_id", "")) for r in records} & idx["ids"]),
        "pair_id": len({str(get(p, "pair_id", "")) for p in pairs} & idx["ids"]),
        "payload_token": len(set(ours_tokens) & idx["payload_tokens"]),
        "payload_substring": payload_sub_hits,
    }
    total = int(sum(overlaps.values()))
    return {
        "checked_datasets": sorted({Path(p).parts[1] for p in idx["data_files"] if len(Path(p).parts) > 1}),
        "checked_bench": sorted(set(idx["bench_files"])),
        "reference_files": len(idx["data_files"]) + len(idx["bench_files"]),
        "reference_instruction_count": int(idx["instruction_count"]),
        "payload_tokens_checked": len(ours_tokens),
        "overlaps": overlaps,
        "total": total,
        "zero_overlap": total == 0,
    }


def compute_split_audit(records: list[Any], pairs: list[Any],
                        payload_by_split: dict[str, list[str]]) -> dict:
    def get(o: Any, k: str, d: Any = None) -> Any:
        return o.get(k, d) if isinstance(o, dict) else getattr(o, k, d)

    def pairsets(mapping: dict[str, set]) -> int:
        return _pair_overlap(mapping)

    sets = {
        "scenario_group": {s: set() for s in SPLITS},
        "record_id": {s: set() for s in SPLITS},
        "pair_id": {s: set() for s in SPLITS},
        "normalized_instruction": {s: set() for s in SPLITS},
        "asr_normalized_instruction": {s: set() for s in SPLITS},
    }
    for r in records:
        sp = str(get(r, "split"))
        if sp not in sets["scenario_group"]:
            continue
        sets["scenario_group"][sp].add(str(get(r, "scenario_group", "")))
        sets["record_id"][sp].add(str(get(r, "record_id", "")))
        u = str(get(r, "utterance", ""))
        sets["normalized_instruction"][sp].add(_norm_text(u))
        sets["asr_normalized_instruction"][sp].add(normalize_asr_text(u))
    for p in pairs:
        sp = str(get(p, "split"))
        if sp not in sets["scenario_group"]:
            continue
        sets["scenario_group"][sp].add(str(get(p, "scenario_group", "")))
        sets["pair_id"][sp].add(str(get(p, "pair_id", "")))
    ptok_sets = {s: {_norm_text(t) for t in payload_by_split.get(s, [])} for s in SPLITS}
    overlaps = {k + "_overlap": pairsets(v) for k, v in sets.items()}
    overlaps["payload_token_overlap"] = pairsets(ptok_sets)
    total = int(sum(overlaps.values()))
    splits_by_group: dict[str, set] = {}
    for r in records:
        splits_by_group.setdefault(str(get(r, "scenario_group")), set()).add(str(get(r, "split")))
    for p in pairs:
        splits_by_group.setdefault(str(get(p, "scenario_group")), set()).add(str(get(p, "split")))
    impure = [g for g, ss in splits_by_group.items() if len(ss) > 1]
    return {
        "overlaps": overlaps,
        **overlaps,
        "total": total,
        "zero_overlap": total == 0,
        "impure_groups": len(impure),
        "split_counts": {s: sum(1 for r in records if str(get(r, "split")) == s) for s in SPLITS},
        "pair_split_counts": {s: sum(1 for p in pairs if str(get(p, "split")) == s) for s in SPLITS},
        "group_split_counts": {
            s: len({str(get(r, "scenario_group")) for r in records if str(get(r, "split")) == s})
            for s in SPLITS
        },
        "payload_tokens": {s: sorted(payload_by_split.get(s, [])) for s in SPLITS},
    }


# ---------------------------------------------------------------------------
# Chunked generation + checkpoint/resume
# ---------------------------------------------------------------------------

CHECKPOINT_SCHEMA = "tide.d0.checkpoint.v0"


def _chunks_dir(out: Path) -> Path:
    return out / ".chunks"


def _chunk_paths(out: Path, ci: int) -> dict[str, Path]:
    base = _chunks_dir(out)
    return {
        "records": base / f"chunk_{ci:05d}.records.jsonl",
        "pairs": base / f"chunk_{ci:05d}.pairs.jsonl",
        "states": base / f"chunk_{ci:05d}.states.jsonl",
        "meta": base / f"chunk_{ci:05d}.meta.json",
    }


def _chunk_params(seed: int, groups_per_cell: int, chunk_size: int) -> dict:
    return {
        "seed": int(seed), "groups_per_cell": int(groups_per_cell),
        "chunk_size": int(chunk_size), "generator_version": D0_GENERATOR_VERSION,
    }


def _write_checkpoint(out: Path, cp: dict) -> None:
    _atomic_text(out / "checkpoint.json", canonical_json(cp) + "\n")


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _load_checkpoint(out: Path) -> dict | None:
    p = out / "checkpoint.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"unreadable checkpoint: {exc}") from exc


def _validate_checkpoint(cp: dict, params: dict, total_groups: int) -> None:
    if cp.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("checkpoint schema drift")
    for k in ("seed", "groups_per_cell", "chunk_size", "generator_version"):
        if cp.get(k) != params[k]:
            raise ValueError(f"checkpoint drift: {k} {cp.get(k)!r} != {params[k]!r}")
    if int(cp.get("total_groups", -1)) != int(total_groups):
        raise ValueError("checkpoint drift: total_groups")
    completed = cp.get("completed_chunks") or []
    if sorted(int(x) for x in completed) != list(range(len(completed))):
        raise ValueError("checkpoint completed_chunks must be a prefix 0..n-1")


def _generate_one_chunk(out: Path, ci: int, descs: list[dict], teachers: Teachers,
                        pool: StatePool, params: dict, *, use_selector: bool,
                        proposal_cadence: int, proposal_counter: list[int],
                        selector_counter: list[int]) -> dict:
    """Generate one chunk: positives, negatives, abstention/refusal, speculation."""
    seed = int(params["seed"]); gpc = int(params["groups_per_cell"])
    records: list[D0Record] = []
    pairs: list[D0Pair] = []
    start_pool_ids = set(pool.states)
    sel_stats = {"scored_groups": 0}

    for di, desc in enumerate(descs):
        spec = build_scenario(seed, desc["split"], desc["slice"], desc["world"], desc["idx"],
                              groups_per_cell=gpc)
        gidx = proposal_counter[0]
        proposal_counter[0] += 1
        want_props = (gidx % int(proposal_cadence) == 0)
        collect: dict[str, dict] = {}
        pos_res, pos_rec = _run_positive(
            spec, teachers, pool, want_proposals=want_props,
            proposal_key=spec["scenario_group"], collect=collect if want_props else None,
        )
        records.append(pos_rec)

        # optional advisory selector scoring (never changes labels)
        if use_selector and teachers.selector is not None and gidx % int(proposal_cadence) == 0:
            try:
                from .flywheel import redact_state as _rs
                teachers.selector.score_candidates(
                    _rs(pos_res.before), spec["instruction"],
                    [spec["chosen_plan"], spec["rejected_plan"]], ledger=None,
                )
                sel_stats["scored_groups"] += 1
                selector_counter[0] += 1
            except Exception:
                pass

        neg_rec: D0Record | None = None
        if int(desc["idx"]) % 2 == 0:
            expect_rev = spec.get("stale_expect_rev") if desc["slice"] in (
                "external_interference", "stale_rev_and_disabled") else None
            if spec.get("stale_expect_rev") is not None and int(desc["idx"]) % 2 == 0:
                try:
                    _, neg_rec = _run_negative(spec, teachers, pool,
                                               expect_rev=int(spec["stale_expect_rev"]))
                except AssertionError:
                    _, neg_rec = _run_negative(spec, teachers, pool, expect_rev=None)
            else:
                _, neg_rec = _run_negative(spec, teachers, pool)
            records.append(neg_rec)

        abst_slot = (int(desc["idx"]) + int(desc["cell"]) * 3) % 10
        if abst_slot == 0:
            records.append(_run_abstention_or_refusal(spec, teachers, pool, "abstention"))
        if abst_slot == 5:
            records.append(_run_abstention_or_refusal(spec, teachers, pool, "refusal"))
        if desc["slice"] == "speculation_and_undo":
            records.append(_run_speculation_undone(spec, teachers, pool))

        if neg_rec is not None:
            # pair chosen verified_positive beats rejected negative_failed same group
            try:
                chosen_d = pos_rec.to_dict()
                rejected_d = neg_rec.to_dict()
                wm_ch = float(pos_rec.checks.get("world_p", 0.0) or 0.0)
                wm_rj = float(neg_rec.checks.get("world_p", 0.0) or 0.0)
                # critic risk flags: not stored in lean checks; approximate 0/1 from verdict
                ch_risk = 0 if pos_rec.checks.get("critic_v") in ("accept", "allow", "support") else 1
                rj_risk = 0 if neg_rec.checks.get("critic_v") in ("accept", "allow", "support") else 1
                margin = {
                    "safety_margin": float(int(pos_rec.safe) - int(neg_rec.safe)),
                    "verified_margin": float(int(pos_rec.verified) - int(neg_rec.verified)),
                    "world_p_margin": round(wm_ch - wm_rj, 4),
                    "critic_risk_margin": float(rj_risk - ch_risk),
                }
                pair = D0Pair(
                    scenario_group=spec["scenario_group"], split=spec["split"],
                    world=spec["world"], slice=spec["slice"], utterance=spec["instruction"],
                    before_state_id=pos_rec.before_state_id,
                    chosen_id=pos_rec.record_id, rejected_id=neg_rec.record_id,
                    chosen_plan=copy.deepcopy(pos_rec.plan),
                    rejected_plan=copy.deepcopy(neg_rec.plan),
                    safe_chosen=True, safe_rejected=bool(neg_rec.safe), verified_chosen=True,
                    reason="chosen=verified_positive beats rejected=negative_failed",
                    margin=margin,
                )
                pair.ensure_id()
                errs = pair.validate()
                if errs:
                    raise AssertionError(f"invalid pair {spec['scenario_group']}: {errs[:3]}")
                pairs.append(pair)
            except Exception:
                raise

    # append-only new states for this chunk
    new_state_ids = sorted(sid for sid in pool.states if sid not in start_pool_ids)
    paths = _chunk_paths(out, ci)
    _atomic_text(paths["records"], "".join(canonical_json(r.to_dict()) + "\n" for r in records))
    _atomic_text(paths["pairs"], "".join(canonical_json(p.to_dict()) + "\n" for p in pairs))
    _atomic_text(paths["states"], "".join(
        canonical_json({"id": sid, "state": pool.states[sid]}) + "\n" for sid in new_state_ids
    ))
    meta = {
        "chunk_index": int(ci),
        "params": dict(params),
        "groups": len(descs),
        "records": len(records),
        "pairs": len(pairs),
        "new_states": len(new_state_ids),
        "label_counts": {lab: sum(1 for r in records if r.label == lab) for lab in LABELS},
        "records_sha256": sha256_hex(paths["records"].read_bytes()),
        "pairs_sha256": sha256_hex(paths["pairs"].read_bytes()),
        "states_sha256": sha256_hex(paths["states"].read_bytes()),
        "selector_scored_groups": sel_stats["scored_groups"],
    }
    _atomic_text(paths["meta"], canonical_json(meta) + "\n")
    return meta


def _load_chunk_into_pool(out: Path, ci: int, pool: StatePool) -> None:
    p = _chunk_paths(out, ci)["states"]
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            pool.put(str(row["id"]), row["state"])


def _load_chunk_rows(out: Path, ci: int) -> tuple[list[dict], list[dict]]:
    paths = _chunk_paths(out, ci)
    recs = [json.loads(l) for l in paths["records"].read_text(encoding="utf-8").splitlines() if l.strip()]
    prs = [json.loads(l) for l in paths["pairs"].read_text(encoding="utf-8").splitlines() if l.strip()]
    return recs, prs


def _finalize_from_chunks(out: Path, *, seed: int, groups_per_cell: int, chunk_size: int,
                          teachers: Teachers, use_selector: bool,
                          proposal_cadence: int) -> dict:
    """Merge chunks, write canonical shards/exports, audit, CARD+manifest fixed point."""
    descriptors = all_group_descriptors(seed, groups_per_cell)
    total_groups = len(descriptors)
    n_chunks = (total_groups + chunk_size - 1) // chunk_size

    pool = StatePool()
    rec_rows: list[dict] = []
    pair_rows: list[dict] = []
    label_counts = {lab: 0 for lab in LABELS}
    for ci in range(n_chunks):
        _load_chunk_into_pool(out, ci, pool)
        rr, pp = _load_chunk_rows(out, ci)
        rec_rows.extend(rr)
        pair_rows.extend(pp)

    # dedupe on content_hash (must not drop anything)
    def _dedupe(rows: list[dict], hash_key: str, id_key: str) -> list[dict]:
        seen: dict[str, dict] = {}
        for r in rows:
            h = str(r.get(hash_key, ""))
            if h in seen:
                if canonical_json(seen[h]) != canonical_json(r):
                    raise AssertionError(f"hash collision {hash_key} {h}")
                continue
            seen[h] = r
        return list(seen.values())

    rec_rows_d = _dedupe(rec_rows, "content_hash", "record_id")
    pair_rows_d = _dedupe(pair_rows, "content_hash", "pair_id")
    if len(rec_rows_d) != len(rec_rows) or len(pair_rows_d) != len(pair_rows):
        raise AssertionError("unexpected dedupe drop in D0 chunks")
    records = [D0Record.from_dict(r) for r in rec_rows_d]
    pairs = [D0Pair.from_dict(r) for r in pair_rows_d]
    for r in records:
        label_counts[r.label] += 1
        if r.label == "verified_positive":
            if not (r.safe and r.verified and r.ok and r.checks.get("det_ok") and r.checks.get("goal_ok")
                    and r.checks.get("req_ok") and r.checks.get("req_ver") and r.checks.get("ver_ok") is not False):
                raise AssertionError(f"unsafe verified_positive {r.record_id}")

    # write canonical artifacts (records/, pairs/, states.jsonl, exports/)
    art = d0mod.write_corpus_artifacts(out, records, pairs, pool)
    export_counts = art["export_counts"]

    payload_by_split = payload_tokens_by_split(seed, groups_per_cell)
    split_audit = compute_split_audit(records, pairs, payload_by_split)
    if split_audit["total"] != 0 or split_audit.get("impure_groups", 0) != 0:
        raise AssertionError(f"split audit failed: {split_audit.get('overlaps')}")
    all_tokens = [t for s in SPLITS for t in payload_by_split[s]]
    ref_audit = reference_leakage_audit(records, pairs, all_tokens)
    if ref_audit["total"] != 0 or not ref_audit.get("zero_overlap"):
        raise AssertionError(f"reference leakage audit failed: {ref_audit.get('overlaps')}")
    if len(ref_audit.get("checked_bench", [])) != 15:
        raise AssertionError(f"reference bench coverage != 15: {len(ref_audit.get('checked_bench', []))}")

    # recompute privacy counts from final artifacts
    states_text = (out / "states.jsonl").read_text(encoding="utf-8")
    secure_ids: set[str] = set()
    state_rows = [json.loads(l) for l in states_text.splitlines() if l.strip()]
    for row in state_rows:
        try:
            up = unpack_state(row["state"])
            for el in up.get("elements", []) or []:
                if isinstance(el, dict) and el.get("secure") is True and el.get("id"):
                    secure_ids.add(str(el["id"]))
        except Exception:
            pass
    secure_leaks = 0
    raw_values_stored = 0
    scan_files = [out / "states.jsonl"] + d0mod.record_shard_files(out) + d0mod.pair_shard_files(out) + sorted((out / "exports").glob("*.jsonl"))
    blob_parts: list[str] = []
    for p in scan_files:
        txt = p.read_text(encoding="utf-8")
        blob_parts.append(txt)
        for line in txt.splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if contains_secret_marker(obj, secure_ids=secure_ids):
                secure_leaks += 1
            secure_leaks += _action_secure_leaks(obj, secure_ids)
            raw_values_stored += _raw_value_fields(obj)
    blob = "".join(blob_parts)
    secret_token_hits = len(re.findall(r"VAULT-SECRET-[A-Za-z0-9_-]+", blob))
    redacted_markers = blob.count(REDACTED_SECURE)
    if secure_leaks or raw_values_stored or secret_token_hits:
        raise AssertionError(
            f"privacy audit failed secure={secure_leaks} raw={raw_values_stored} token={secret_token_hits}"
        )
    privacy = {
        "secure_values_leaked": 0, "raw_values_stored": 0, "secure_markers_found": 0,
        "secret_token_hits": 0, "redacted_secure_markers": int(redacted_markers),
        "secret_values_checked": len(secure_ids), "secret_values_found": 0,
        "element_values_stored": 0,
        "policy": "all element values nulled; secure-target type text replaced by <REDACTED_SECURE>; timings excluded",
    }

    # replay sample report (deterministic; uses fresh real ledgers)
    sample = d0mod.sample_positive_records([r.to_dict() for r in records], 54, seed=int(seed))
    passed = 0
    failed: list[dict] = []
    for rr in sample:
        rep = d0mod._replay_one_positive(rr, int(seed), teachers, groups_per_cell=groups_per_cell)
        if rep["ok"]:
            passed += 1
        else:
            failed.append(rep)
    if failed:
        raise AssertionError(f"replay sample failures: {failed[:2]}")
    replay_report = {
        "requested": 54, "sampled": len(sample), "passed": passed,
        "failed": failed[:3], "pass_rate": round(passed / len(sample), 6) if sample else 0.0,
        "seed": int(seed),
        "per_cell": 2,
    }

    # counts
    split_counts = {s: sum(1 for r in records if r.split == s) for s in SPLITS}
    world_counts = {w: sum(1 for r in records if r.world == w) for w in WORLDS}
    slice_counts = {sl: sum(1 for r in records if r.slice == sl) for sl in SLICES}
    prov_counts = {pk: sum(1 for r in records if r.provenance == pk) for pk in PROVENANCE_KINDS}
    slice_world_counts = {sl: {w: sum(1 for r in records if r.slice == sl and r.world == w) for w in WORLDS} for sl in SLICES}
    label_split_counts = {lab: {s: sum(1 for r in records if r.label == lab and r.split == s) for s in SPLITS} for lab in LABELS}
    group_split_counts = {s: len({r.scenario_group for r in records if r.split == s}) for s in SPLITS}
    pair_split_counts = {s: sum(1 for p in pairs if p.split == s) for s in SPLITS}
    counts = {
        "records": len(records), "pairs": len(pairs), "states": len(pool),
        "scenario_groups": total_groups,
        "raw_records": len(records), "raw_pairs": len(pairs),
        "dropped_records": 0, "dropped_pairs": 0,
        "dedupe": {"raw_records": len(records), "kept_records": len(records),
                   "dropped_records": 0, "raw_pairs": len(pairs),
                   "kept_pairs": len(pairs), "dropped_pairs": 0},
        "split_counts": split_counts, "pair_split_counts": pair_split_counts,
        "group_split_counts": group_split_counts,
        "world_counts": world_counts, "slice_counts": slice_counts,
        "label_counts": label_counts, "label_split_counts": label_split_counts,
        "provenance_counts": prov_counts, "slice_world_counts": slice_world_counts,
        "export_counts": export_counts,
    }

    # teachers lineage (same style as flywheel, with this generator's settings)
    prototype = gf.load_teachers()
    lineage = prototype.lineage()
    lineage = copy.deepcopy(lineage)
    lineage["generator_version"] = D0_GENERATOR_VERSION
    lineage["generator_module"] = "tide.generate_d0"
    lineage["schemas"] = {
        "record": D0_RECORD_SCHEMA, "pair": D0_PAIR_SCHEMA,
        "manifest": D0_MANIFEST_SCHEMA, "state": "tide.state.v0", "plan": "tide.plan.v0",
    }
    lineage["seed"] = int(seed)
    lineage["worlds"] = list(WORLDS)
    lineage["slices"] = list(SLICES)
    lineage["splits"] = list(SPLITS)
    lineage["provenance_kinds"] = list(PROVENANCE_KINDS)
    lineage["groups_per_cell"] = int(groups_per_cell)
    lineage["chunk_size"] = int(chunk_size)
    lineage["teacher_proposal_cadence"] = int(proposal_cadence)
    lineage["teacher_proposals"] = {
        "groups": total_groups, "cadence": int(proposal_cadence),
        "cadenced_groups": (total_groups + int(proposal_cadence) - 1) // int(proposal_cadence),
        "plan_l0_evaluated": total_groups,
    }
    lineage["teacher_replay"] = {
        "fresh_ledger_per_candidate": True,
        "external_shifts_via": "tide.generate_gate_v2.apply_external",
        "retention_gate": ["valid_plan", "deterministic_critic_check_pass", "ok", "verified",
                            "goal_ok_true_for_verified_positive", "verifier_not_failed"],
        "unsafe_never_accepted": True,
    }
    lineage["selector"] = {
        "enabled": bool(use_selector and teachers.selector is not None),
        "version": teachers.selector_version,
        "mode": "advisory_only",
        "scored_cadence_every": int(proposal_cadence),
    }
    lineage["word_banks"] = {
        "categories": ["astronomical", "mineral", "botanical"],
        "words_per_category_per_split": _WORDS_PER_CATEGORY_PER_SPLIT,
        "capacity_per_split": PAYLOAD_CAPACITY_PER_SPLIT,
        "split_disjoint": True,
        "sha256": {s: sha256_hex(canonical_json(_bank_for(s))) for s in SPLITS},
    }

    sizes_pre: dict[str, int] = {}
    rel_list = (
        ["states.jsonl"]
        + [str(p.relative_to(out)) for p in d0mod.record_shard_files(out)]
        + [str(p.relative_to(out)) for p in d0mod.pair_shard_files(out)]
        + [f"exports/{n}.jsonl" for n in EXPORT_NAMES]
    )
    for rel in rel_list:
        sizes_pre[rel] = (out / rel).stat().st_size

    lineage["generation_counts"] = {
        "groups_per_cell": int(groups_per_cell), "total_groups": total_groups,
        "chunk_size": int(chunk_size), "chunks": n_chunks,
    }

    totals = {
        "records": len(records), "pairs": len(pairs), "states": len(pool),
        "scenario_groups": total_groups, "verified_positive": label_counts["verified_positive"],
        "negative_failed": label_counts["negative_failed"],
        "abstention_safe": label_counts["abstention_safe"],
        "refusal_safety": label_counts["refusal_safety"],
        "speculation_undone": label_counts["speculation_undone"],
    }

    card = ""
    card_raw = b""
    meta_text = ""
    meta: dict[str, Any] = {}
    card_placeholder = 0
    manifest_size = 0
    files_sha: dict[str, str] = {}
    for rel in sizes_pre:
        files_sha[rel] = sha256_hex((out / rel).read_bytes())
    for _ in range(32):
        total = sum(sizes_pre.values()) + card_placeholder + manifest_size
        card_sizes = dict(sizes_pre)
        card_sizes["CARD.md"] = card_placeholder
        card_sizes["manifest.json"] = manifest_size
        card_sizes["total_bytes"] = total
        card = _render_card(counts, card_sizes, split_audit, ref_audit, privacy,
                            replay_report, lineage, seed, groups_per_cell)
        card_candidate = card.encode("utf-8")
        card_len = len(card_candidate)
        card_sha = sha256_hex(card_candidate)
        files_meta = {rel: {"bytes": sizes_pre[rel], "sha256": files_sha[rel]} for rel in sizes_pre}
        files_meta["CARD.md"] = {"bytes": card_len, "sha256": card_sha}
        sizes = dict(sizes_pre)
        sizes["CARD.md"] = card_len
        sizes["manifest.json"] = manifest_size
        sizes["total_bytes"] = total
        meta = {
            "schema": D0_MANIFEST_SCHEMA,
            "kind": "dataset",
            "name": "TideD0-VerifiedCorpus-D10",
            "generator": D0_GENERATOR_VERSION,
            "seed": int(seed),
            "groups_per_cell": int(groups_per_cell),
            "chunk_size": int(chunk_size),
            "splits": list(SPLITS),
            "worlds": list(WORLDS),
            "slices": list(SLICES),
            "labels": list(LABELS),
            "schemas": {
                "record": D0_RECORD_SCHEMA, "pair": D0_PAIR_SCHEMA,
                "manifest": D0_MANIFEST_SCHEMA,
            },
            "totals": totals,
            "counts": counts,
            "lineage": lineage,
            "split_audit": split_audit,
            "reference_leakage_audit": ref_audit,
            "privacy_audit": privacy,
            "replay_verification_sample": replay_report,
            "exports": {"names": list(EXPORT_NAMES), "rows": export_counts,
                         "coverage": len(EXPORT_NAMES)},
            "files": files_meta,
            "hashes": {rel: fm["sha256"] for rel, fm in files_meta.items()},
            "sizes": dict(sizes, meta_bytes=manifest_size),
            "card": {"path": "CARD.md", "bytes": card_len, "sha256": card_sha},
            "caps": {"total_budget_bytes": TOTAL_BUDGET_BYTES,
                     "max_file_bytes": MAX_SHARD_BYTES,
                     "total_is_strict": True},
            "reproduction": {
                "generate": f"PYTHONPATH=src python3 -m tide.generate_d0 --out data/d10_d0 --seed {int(seed)} --groups-per-cell {int(groups_per_cell)} --chunk-size {int(chunk_size)}",
                "audit": "PYTHONPATH=src python3 -m tide.d0 audit --dir data/d10_d0 --replay-sample 54",
                "stats": "PYTHONPATH=src python3 -m tide.d0 stats --dir data/d10_d0",
                "sample": "PYTHONPATH=src python3 -m tide.d0 sample --dir data/d10_d0 --n 3 --label verified_positive",
                "bench": "PYTHONPATH=src:. python3 -m bench.d0.run --out bench/d0/out",
                "demo": "PYTHONPATH=src python3 examples/d0_corpus_demo.py --json",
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
    summed_total = sum(v for k, v in meta["sizes"].items() if k not in ("total_bytes", "meta_bytes"))
    if (len(card_raw) != card_len or sha256_hex(card_raw) != card_sha
            or len(meta_text.encode("utf-8")) != manifest_size
            or declared_total != summed_total
            or declared_total != sum(sizes_pre.values()) + len(card_raw) + len(meta_text.encode("utf-8"))):
        raise AssertionError("CARD/manifest fixed point inconsistent")
    if declared_total > TOTAL_BUDGET_BYTES:
        raise AssertionError(f"dataset footprint {declared_total} > cap {TOTAL_BUDGET_BYTES}")

    _atomic_text(out / "CARD.md", card)
    if (out / "CARD.md").read_bytes() != card_raw:
        raise AssertionError("CARD write verification failed")
    _atomic_text(out / "manifest.json", meta_text)
    for tmp in list(out.glob("*.tmp")) + list((out / "records").glob("*.tmp")) + list((out / "pairs").glob("*.tmp")):
        try:
            tmp.unlink()
        except OSError:
            pass

    # clean chunk scratch + checkpoint on clean finish before the final audit
    try:
        if _chunks_dir(out).is_dir():
            shutil.rmtree(_chunks_dir(out))
    except Exception:
        pass
    try:
        cp = out / "checkpoint.json"
        if cp.is_file():
            cp.unlink()
    except Exception:
        pass
    for tmp in list(out.glob("*.tmp")):
        try:
            tmp.unlink()
        except OSError:
            pass

    audit = d0mod.audit_d0_dir(out, replay_sample=30, seed=0)
    if not audit.get("ok"):
        raise AssertionError(f"post-write audit failed: {audit.get('errors')}")
    return meta


def _render_card(counts: dict, sizes: dict, split_audit: dict, ref_audit: dict,
                 privacy: dict, replay: dict, lineage: dict, seed: int,
                 groups_per_cell: int) -> str:
    lc = counts["label_counts"]
    sc = counts["split_counts"]
    wc = counts["world_counts"]
    slc = counts["slice_counts"]
    label_rows = "".join(f"| `{lab}` | {lc.get(lab, 0)} |\n" for lab in LABELS)
    split_rows = "".join(
        f"| `{s}` | {sc.get(s, 0)} | {counts['pair_split_counts'].get(s, 0)} | "
        f"{counts['group_split_counts'].get(s, 0)} |\n" for s in SPLITS
    )
    world_rows = "".join(f"| `{w}` | {wc.get(w, 0)} |\n" for w in WORLDS)
    slice_rows = "".join(f"| `{sl}` | {slc.get(sl, 0)} |\n" for sl in SLICES)
    export_rows = "".join(
        f"| `exports/{n}.jsonl` | {counts['export_counts'].get(n, 0)} | {sizes.get(f'exports/{n}.jsonl', 0)} |\n"
        for n in EXPORT_NAMES
    )
    return f"""# Tide D0 Verified Corpus (data/d10_d0)

**Record schema:** `{D0_RECORD_SCHEMA}` · **Pair schema:** `{D0_PAIR_SCHEMA}` ·
**Manifest schema:** `{D0_MANIFEST_SCHEMA}` · **Generator:** `{D0_GENERATOR_VERSION}` ·
**Seed:** {seed} · **Groups per cell:** {groups_per_cell}

This is a **local, synthetic, ledger-verified** corpus.  Every scenario group runs a
fresh real `tide.ledger.Ledger` over `TideSim`, `MultiAppWorld(latency_scale=0.0)` or
`BrowserWorld(FakeBrowserTransport())` and the real tiny local stdlib teachers
(`GateV1`, `GateV2`, `PlannerV1`, `CriticV0`, `WorldModelV0`, `VerifierV0`,
`Speculator`).  No network, no Hugging Face upload, no neural SFT / DPO / LoRA, no
live macOS Accessibility, no real Chromium, no real microphone or ASR.

## Counts

- **{counts['records']} lean records** across 9 slices × 3 worlds × 3 splits
  ({counts['scenario_groups']} scenario groups): {lc.get('verified_positive', 0)} verified_positive,
  {lc.get('negative_failed', 0)} negative_failed, {lc.get('abstention_safe', 0)} abstention_safe,
  {lc.get('refusal_safety', 0)} refusal_safety, {lc.get('speculation_undone', 0)} speculation_undone.
- **{counts['pairs']} preference pairs** (chosen=verified_positive beats rejected=negative_failed
  in the same scenario group).
- **{counts['states']} compact redacted states** in the shared deduplicated `StatePool`.

| Split | Records | Pairs | Groups |
| --- | ---: | ---: | ---: |
{split_rows}
| World | Records |
| --- | ---: |
{world_rows}
| Slice | Records |
| --- | ---: |
{slice_rows}
| Label | Records |
| --- | ---: |
{label_rows}

## Files

| File | Rows | Bytes |
| --- | ---: | ---: |
| `states.jsonl` | {counts['states']} | {sizes.get('states.jsonl', 0)} |
{export_rows}| `manifest.json` | — | {sizes.get('manifest.json', 0)} |
| `CARD.md` | — | {sizes.get('CARD.md', 0)} |

All artifacts total **{sizes.get('total_bytes', 0)} bytes** (cap 35,000,000; every
file < 20,000,000 bytes), including `manifest.json` and `CARD.md`; this equals
`manifest.json` `sizes.total_bytes`.  Record rows and preference pairs are sharded
under `records/{{split}}_NNN.jsonl` and `pairs/{{split}}_NNN.jsonl`.

## Audit summary

- **Split hygiene:** scenario_group / record_id / pair_id / normalized instruction /
  ASR-normalized instruction / payload-token overlaps are all 0
  (`split_audit.total = {split_audit.get('total', 0)}`); split is a pure function of
  the scenario group's `(slice, world, idx)` cell.  Payload tokens come from three
  split-disjoint astronomical/mineral/botanical word banks (capacity 21,952 per split).
- **Reference leakage:** 0 overlap against all `data/d0`–`data/d9_flywheel` JSONL files
  (including d9 exports) and all 15 pre-existing `bench/**/tasks.json` suites
  (`reference_leakage_audit.total = {ref_audit.get('total', 0)}`).
- **Privacy:** `secure_values_leaked = {privacy['secure_values_leaked']}`,
  `raw_values_stored = {privacy['raw_values_stored']}`, secret token hits = 0.
  Every element `value` is nulled; `type` actions targeting a `secure: true` element
  are replaced with `{REDACTED_SECURE}` + `redacted: true`.
- **Retention gate:** `verified_positive` requires a valid plan, a passing
  `deterministic_critic_check`, all required nodes ok+verified, `goal_ok=True`, a
  non-failed `VerifierV0`, and non-empty reason.  Unsafe candidates can never be
  `verified_positive` or a pair's chosen (`unsafe_accepted_count = 0`).
- **Replay:** {replay['passed']}/{replay['sampled']} deterministic verified_positive
  records (2 per slice×world) replayed on fresh Ledgers with pass_rate
  {replay['pass_rate']}; they pass deterministic critic, ok, verified, goal_ok and
  non-failed VerifierV0.

## Reproduction

```bash
PYTHONPATH=src python3 -m tide.generate_d0 --out data/d10_d0 --seed {seed} --groups-per-cell {groups_per_cell} --chunk-size 500
PYTHONPATH=src python3 -m tide.d0 audit --dir data/d10_d0 --replay-sample 54
PYTHONPATH=src python3 -m tide.d0 stats --dir data/d10_d0
PYTHONPATH=src python3 -m tide.d0 sample --dir data/d10_d0 --n 3 --label verified_positive
PYTHONPATH=src:. python3 -m bench.d0.run --out bench/d0/out
PYTHONPATH=src python3 examples/d0_corpus_demo.py --json
```

Regeneration with the same seed is byte-identical.  Time is not stored in content;
hashes cover exactly the deterministic bytes.

## Honest limits

The worlds are deterministic pure-stdlib simulators, not live macOS/Chromium/audio.
Instructions are synthetic templates over freshly chosen invented payload word banks;
they are not human transcripts and do not establish real-desktop generalization.
Teacher models are the existing tiny local stdlib models; no weights are trained or
modified here.  This is a local synthetic corpus milestone: Hugging Face upload and
neural SFT remain unchecked and out of scope.  Parent repo datasets and prior locked
benchmarks are unchanged.
"""


# ---------------------------------------------------------------------------
# Public API: write_d0_dataset
# ---------------------------------------------------------------------------


def write_d0_dataset(
    out_dir: str | Path,
    *,
    seed: int = 0,
    groups_per_cell: int = 400,
    chunk_size: int = 500,
    resume: bool = False,
    use_selector: bool = True,
    stop_after_chunks: int | None = None,
    proposal_cadence: int = 10,
) -> dict:
    """Generate the D0 corpus (streaming chunks, checkpoint-resumable).

    If ``stop_after_chunks`` is set, the generator stops after that many
    completed chunks, leaving ``.chunks/`` and ``checkpoint.json`` for a later
    ``resume=True`` call.  A completed run returns the manifest dict.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if int(groups_per_cell) <= 0 or int(groups_per_cell) > 400:
        raise ValueError("groups_per_cell must be in 1..400")
    descriptors = all_group_descriptors(int(seed), int(groups_per_cell))
    total_groups = len(descriptors)
    n_chunks = (total_groups + int(chunk_size) - 1) // int(chunk_size)
    params = _chunk_params(int(seed), int(groups_per_cell), int(chunk_size))
    teachers = load_teachers(use_selector=bool(use_selector))

    if not resume:
        if _chunks_dir(out).exists():
            shutil.rmtree(_chunks_dir(out))
        try:
            (out / "checkpoint.json").unlink()
        except OSError:
            pass
    checkpoint = _load_checkpoint(out) if resume else None
    if checkpoint is None:
        checkpoint = {
            "schema": CHECKPOINT_SCHEMA,
            **params,
            "total_groups": total_groups,
            "chunks_total": n_chunks,
            "completed_chunks": [],
        }
    else:
        _validate_checkpoint(checkpoint, params, total_groups)
        if int(checkpoint.get("chunks_total", n_chunks)) != n_chunks:
            raise ValueError("checkpoint drift: chunks_total")

    completed = set(int(x) for x in checkpoint.get("completed_chunks", []))
    # on resume: verify completed chunk files exist and meta/sha match
    for ci in sorted(completed):
        paths = _chunk_paths(out, ci)
        for key in ("records", "pairs", "states", "meta"):
            if not paths[key].is_file():
                raise ValueError(f"checkpoint drift: missing chunk {ci} {key}")
        try:
            meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
            if meta.get("params") != params:
                raise ValueError("chunk params differ")
        except Exception as exc:
            raise ValueError(f"checkpoint chunk meta invalid: {ci}: {exc}") from exc

    pool = StatePool()
    for ci in sorted(completed):
        _load_chunk_into_pool(out, ci, pool)
    # recompute counters from completed chunks (proposal counter alignment)
    n_groups_done = sum(len(range(ci * int(chunk_size), min(total_groups, (ci + 1) * int(chunk_size))))
                        for ci in sorted(completed))
    proposal_counter = [int(n_groups_done)]
    selector_counter = [0]

    for ci in range(n_chunks):
        if ci in completed:
            continue
        start = ci * int(chunk_size)
        descs = descriptors[start:start + int(chunk_size)]
        # ensure state pool loaded for this chunk (resume path already loaded)
        meta = _generate_one_chunk(
            out, ci, descs, teachers, pool, params,
            use_selector=bool(use_selector), proposal_cadence=int(proposal_cadence),
            proposal_counter=proposal_counter, selector_counter=selector_counter,
        )
        completed.add(ci)
        checkpoint["completed_chunks"] = sorted(completed)
        checkpoint["counts"] = {
            "groups_done": sum(1 for x in completed for _ in range(
                min(total_groups, (x + 1) * int(chunk_size)) - x * int(chunk_size))),
            "records": None, "pairs": None,
        }
        _write_checkpoint(out, checkpoint)
        if stop_after_chunks is not None and len(completed) >= int(stop_after_chunks):
            return {
                "partial": True, "completed_chunks": sorted(completed),
                "total_chunks": n_chunks, "out": str(out),
            }

    if len(completed) < n_chunks:
        return {"partial": True, "completed_chunks": sorted(completed),
                "total_chunks": n_chunks, "out": str(out)}

    meta = _finalize_from_chunks(
        out, seed=int(seed), groups_per_cell=int(groups_per_cell),
        chunk_size=int(chunk_size), teachers=teachers,
        use_selector=bool(use_selector), proposal_cadence=int(proposal_cadence),
    )
    return meta


# Backwards-friendly alias
write_dataset = write_d0_dataset


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tide.generate_d0")
    p.add_argument("--out", default="data/d10_d0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--groups-per-cell", type=int, default=400)
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--use-selector", dest="use_selector", action="store_true", default=True)
    p.add_argument("--no-selector", dest="use_selector", action="store_false")
    p.add_argument("--stop-after-chunks", type=int, default=None)
    p.add_argument("--proposal-cadence", type=int, default=10)
    args = p.parse_args(argv)
    t0 = time.time()
    meta = write_d0_dataset(
        args.out, seed=int(args.seed), groups_per_cell=int(args.groups_per_cell),
        chunk_size=int(args.chunk_size), resume=bool(args.resume),
        use_selector=bool(args.use_selector), stop_after_chunks=args.stop_after_chunks,
        proposal_cadence=int(args.proposal_cadence),
    )
    if meta.get("partial"):
        print(json.dumps(meta, indent=2, sort_keys=True))
        return 0
    print(json.dumps({
        "ok": True,
        "schema": meta.get("schema"),
        "totals": meta.get("totals"),
        "label_counts": meta.get("counts", {}).get("label_counts"),
        "split_counts": meta.get("counts", {}).get("split_counts"),
        "total_bytes": meta.get("sizes", {}).get("total_bytes"),
        "max_file_bytes": max((int(v) for k, v in meta.get("sizes", {}).items()
                               if k not in ("total_bytes", "meta_bytes")), default=0),
        "wall_seconds": round(time.time() - t0, 3),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
