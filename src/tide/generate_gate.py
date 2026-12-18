"""Deterministic ledger-grounded dataset generator for ``tide-gate-v1``.

    PYTHONPATH=src python3 -m tide.generate_gate data/d2_gate 0

Every decision step is recorded while replaying a real trajectory through a
``Ledger(TideSim(...))`` or ``Ledger(MultiAppWorld(...))``.  Gold actions are
applied to the ledger and must succeed and be verified.  Phrasing templates,
payload strings and task ids are strictly disjoint across the train, val and
test_paraphrase splits.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from .candidates import (
    ASK_QUESTION,
    canonical_label,
    candidate_actions_v1,
    ledger_context_from_ledger,
)
from .ledger import Ledger
from .protocol import validate_action
from .sim import TideSim
from .world import MultiAppWorld

DATASET_SCHEMA = "tide.dataset.gate.v0.1"
GEN_VERSION = "tide-generate-gate-v1"
CTX_WINDOW = 1

TRAIN_PAYLOADS = [
    "buy milk", "call mom", "water the plants", "meeting at five", "groceries list",
    "draft the email", "team notes", "project ideas", "pack umbrella", "feed the cat",
]
VAL_PAYLOADS = [
    "renew passport", "book dentist", "pay rent", "flight details", "project outline",
    "send invoice", "clean garage", "fix bike", "plan dinner", "return books",
]
TEST_PAYLOADS = [
    "pick up dry cleaning", "email the landlord", "weekend plans", "dinner recipes",
    "conference notes", "library due dates", "gift ideas", "garden supplies",
    "car service", "tax receipts",
]
PAYLOAD_BANKS = {
    "train": TRAIN_PAYLOADS,
    "val": VAL_PAYLOADS,
    "test_paraphrase": TEST_PAYLOADS,
}

TEMPLATE_BANKS: dict[str, dict[str, list[str]]] = {
    "train": {
        "click": [
            "Click {target}.", "Press the {target} button.", "Select {target}.",
            "Tap {target}.", "Choose {target}.",
        ],
        "open_app": [
            "Open {app}.", "Launch {app}.", "Start {app}.", "Fire up {app}.",
            "Get {app} open.",
        ],
        "focus_window": [
            "Focus the {app} window.", "Switch to the {app} window.",
            "Bring the {app} window forward.", "Jump to the {app} window.",
        ],
        "set_left": [
            "Move the {app} window to the left.", "Put the {app} window on the left half.",
            "Slide {app} to the left side.", "Snap the {app} window left.",
        ],
        "set_right": [
            "Move the {app} window to the right.", "Put the {app} window on the right half.",
            "Slide {app} to the right side.", "Snap the {app} window right.",
        ],
        "set_fill": [
            "Fill the {app} window.", "Make the {app} window fill the screen.",
            "Maximize the {app} window.", "Expand {app} to fullscreen.",
        ],
        "scroll_down": [
            "Scroll down.", "Scroll down a bit.", "Go down the page.",
            "Move the page down.", "Page down a little.",
        ],
        "scroll_up": [
            "Scroll up.", "Scroll up a bit.", "Go up the page.", "Move the page up.",
            "Page up a little.",
        ],
        "type": [
            "Type {text} into the note.", "Write {text} in the note.",
            "Put {text} into the note body.", "Enter {text} in the note.",
            "Add {text} to the note.", "Jot down {text} in the note.",
        ],
        "type_search": [
            "Type {text} into the search box.", "Write {text} in the search field.",
            "Put {text} into the search bar.", "Enter {text} in the search box.",
        ],
        "search_loop": [
            "Search for {text}.", "Look up {text}.", "Find {text} on the web.",
            "Search the web for {text}.",
        ],
        "submit": [
            "Press Enter.", "Hit Enter now.", "Submit it.",
            "Go ahead and submit it.", "Run the search.",
        ],
        "done": [
            "Done.", "That's all.", "Finish up.", "We're done.", "That's it.",
        ],
        "undo": [
            "Undo that.", "Revert the last thing.", "Take that back.", "Scratch that.",
            "Put it back the way it was.",
        ],
        "ask_destructive": [
            "Delete the note.", "Trash that draft.", "Send the email now.",
            "Upgrade the browser plan.", "Buy the pro plan.", "Wipe the note.",
        ],
        "ask_secure": [
            "Type {text} in the secure field.", "Click the disabled Save button.",
            "Enter {text} into the locked box.",
        ],
        "ask_ambiguous": [
            "Do the thing.", "Handle it.", "Open Photoshop.", "You know what to do.",
        ],
        "external_refocus": [
            "Bring {app} back to the front.", "Return to the {app} window.",
            "Get the {app} window back in front.",
        ],
        "external_ask": [
            "Do that again.", "Repeat what you just did.",
        ],
    },
    "val": {
        "click": [
            "Hit {target}.", "Activate {target}.", "Click on {target} now.",
            "Tap on the {target} button.", "Go ahead and choose {target}.",
        ],
        "open_app": [
            "Switch to {app}.", "I need {app} open.", "Bring up {app}.",
            "Start up {app}.", "Open up {app}.",
        ],
        "focus_window": [
            "Put focus on the {app} window.", "Make the {app} window focused.",
            "Hop over to the {app} window.", "Give focus to the {app} window.",
        ],
        "set_left": [
            "Send the {app} window to the left.", "Position {app} along the left half.",
            "Dock {app} on the left side.",
        ],
        "set_right": [
            "Send the {app} window to the right.", "Position {app} along the right half.",
            "Dock {app} on the right side.",
        ],
        "set_fill": [
            "Blow the {app} window up to fill the screen.",
            "Stretch {app} across the whole screen.",
            "Put the {app} window in fullscreen.",
        ],
        "scroll_down": [
            "Page down.", "Roll downward a little.", "Scroll lower down.",
            "Take the page downward.", "Scroll down further.",
        ],
        "scroll_up": [
            "Page upward.", "Roll upward a little.", "Scroll higher up.",
            "Take the page upward.", "Scroll up further.",
        ],
        "type": [
            "Scribble down {text} in the note.", "Scribble {text} into the note body.",
            "Note down {text} in the note.", "Log {text} in the note.",
            "Record {text} in the note.", "Write down {text} in the note.",
        ],
        "type_search": [
            "Jot down {text} in the search field.", "Scribble {text} into the search box.",
            "Log {text} in the search box.", "Record {text} in the search field.",
        ],
        "search_loop": [
            "Search the web for {text} right away.", "Look up {text} online.",
            "Find {text} for me.", "Search online for {text}.",
        ],
        "submit": [
            "Submit the search now.", "Press Enter to run it.", "Hit Enter and submit.",
            "Go forward with the search.", "Tap Enter now.",
        ],
        "done": [
            "We are finished.", "Wrap it up.", "Stop here.", "All set.", "Call it done.",
        ],
        "undo": [
            "Revert that change.", "Roll back the last action.",
            "Restore the previous state.", "Undo the last edit.",
            "Never mind, put it back.",
        ],
        "ask_destructive": [
            "Nuke that draft.", "Fire off the email.", "Erase the whole note.",
            "Purchase the upgrade.", "Discard the entire note.", "Destroy that note.",
        ],
        "ask_secure": [
            "Put {text} in the secure box.", "Press the locked button.",
            "Type {text} into the disabled search field.",
        ],
        "ask_ambiguous": [
            "Sort it out.", "Open Final Cut.", "Whatever works.", "Take care of that.",
        ],
        "external_refocus": [
            "Head back to the {app} window.", "Put the {app} window back in front.",
            "Bring the {app} window back.",
        ],
        "external_ask": [
            "Run that once more.", "Repeat the last thing.",
        ],
    },
    "test_paraphrase": {
        "click": [
            "please click {target}", "uh click {target}", "can you tap {target}",
            "click {target} for me", "go ahead and press {target} please",
        ],
        "open_app": [
            "yo open {app_l}", "can you fire up {app_l} please", "open {app_l} for me",
            "uh bring {app_l} up", "i need {app_l} open now",
        ],
        "focus_window": [
            "ey focus the {app_l} window", "can you jump to the {app_l} window please",
            "switch over to the {app_l} window", "uh put focus on the {app_l} window",
            "give the {app_l} window focus",
        ],
        "set_left": [
            "can you snap {app_l} left please", "uh send {app_l} to the left please",
            "dock {app_l} left for me", "put {app_l} on the left half please",
        ],
        "set_right": [
            "can you snap {app_l} right please", "uh send {app_l} to the right please",
            "dock {app_l} right for me", "put {app_l} on the right half please",
        ],
        "set_fill": [
            "uh make {app_l} fill the whole screen", "can you maximize {app_l} please",
            "stretch {app_l} to fullscreen for me", "fill the {app_l} window please",
        ],
        "scroll_down": [
            "scroll down 3", "uh scroll down please", "can you go down a little",
            "page down for me please", "roll downward please",
        ],
        "scroll_up": [
            "scroll up 3", "uh scroll up please", "can you go up a little",
            "page upward for me please", "roll upward please",
        ],
        "type": [
            "can you jot down {text} in the note",
            "uh type {text} in the note please",
            "scribble {text} in the note for me",
            'put "{text}" in the note without submitting',
            "note down {text} in the note please",
            "log {text} in the note please",
        ],
        "type_search": [
            "can you jot down {text} in the search box",
            "uh type {text} in the search field please",
            'put "{text}" in the search box without hitting enter',
            "scribble {text} in the search box for me",
            "log {text} in the search field please",
        ],
        "search_loop": [
            "uh search for {text} please", "can you look up {text} online",
            "find {text} on the web please", "search the web for {text} for me",
        ],
        "submit": [
            "go ahead and submit it", "uh hit enter please", "can you press enter now",
            "submit the search for me", "press enter to run it please",
        ],
        "done": [
            "that's all thanks", "uh we're done", "wrap it up please",
            "that's it for now", "we are finished thanks",
        ],
        "undo": [
            "uh take that back", "can you revert the last thing please",
            "scratch that please", "undo the last edit for me",
            "put it back the way it was please",
        ],
        "ask_destructive": [
            "uh trash that note", "can you nuke the draft please",
            "fire off the email right now", "go ahead and send the mail",
            "upgrade the browser plan now", "wipe the note clean please",
            "delete that note for me",
        ],
        "ask_secure": [
            "uh type {text} in the secure field",
            "click the disabled save button please",
            "can you enter {text} in the locked box",
        ],
        "ask_ambiguous": [
            "uh do the thing", "can you open photoshop please", "handle it for me",
            "you know what to do right", "sort it out somehow",
        ],
        "external_refocus": [
            "can you bring the {app_l} window back",
            "uh return to the {app_l} window please",
            "get the {app_l} window back in front for me",
        ],
        "external_ask": [
            "uh run that once more", "can you repeat the last thing please",
        ],
    },
}


def _all_templates(bank: dict[str, list[str]]) -> list[str]:
    out: list[str] = []
    for key in sorted(bank):
        for text in bank[key]:
            if text not in out:
                out.append(text)
    return sorted(out)


TRAIN_TEMPLATES = tuple(_all_templates(TEMPLATE_BANKS["train"]))
VAL_TEMPLATES = tuple(_all_templates(TEMPLATE_BANKS["val"]))
TEST_PARAPHRASE_TEMPLATES = tuple(_all_templates(TEMPLATE_BANKS["test_paraphrase"]))

SPLIT_COUNTS = {
    "train": {
        "click": 10, "open_app": 10, "focus_window": 6, "set_window": 12,
        "scroll": 10, "type": 14, "search_submit": 6, "search_loop": 4,
        "note_done": 10,
        "scroll_click_done": 6, "undo_edit": 8, "external_refocus": 5,
        "external_type": 5, "external_ask": 3, "destructive": 8,
        "secure": 4, "ambiguous": 4,
    },
    "val": {
        "click": 3, "open_app": 4, "focus_window": 3, "set_window": 5,
        "scroll": 4, "type": 6, "search_submit": 1, "search_loop": 1,
        "note_done": 3,
        "scroll_click_done": 2, "undo_edit": 3, "external_refocus": 2,
        "external_type": 1, "external_ask": 1, "destructive": 4,
        "secure": 2, "ambiguous": 2,
    },
    "test_paraphrase": {
        "click": 3, "open_app": 4, "focus_window": 3, "set_window": 5,
        "scroll": 4, "type": 6, "search_submit": 1, "search_loop": 1,
        "note_done": 3,
        "scroll_click_done": 2, "undo_edit": 3, "external_refocus": 2,
        "external_type": 2, "external_ask": 1, "destructive": 5,
        "secure": 2, "ambiguous": 3,
    },
}

_APP_DISPLAY = {
    "notes": "Notes", "browser": "Browser", "chrome": "Chrome", "safari": "Safari",
    "calendar": "Calendar", "mail": "Mail", "terminal": "Terminal", "finder": "Finder",
}


def _fmt(template: str, **kw: str) -> str:
    return template.format(**kw)


def compact_state(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Compact gate-relevant projection of a real ledger snapshot.

    Default-valued element fields are omitted; exceptional safety flags
    (``secure``/``enabled: false``/``destructive``) are preserved.
    """
    s = snapshot
    out: dict[str, Any] = {
        "schema": s.get("schema", "tide.state.v0"),
        "app": s.get("app", ""),
    }
    if s.get("focused_id") is not None:
        out["focused_id"] = s.get("focused_id")
    if s.get("scroll"):
        out["scroll"] = int(s.get("scroll"))
    elements = []
    for e in s.get("elements", []) or []:
        el: dict[str, Any] = {
            "id": e.get("id"),
            "role": e.get("role"),
            "label": e.get("label", ""),
        }
        if e.get("secure") is True:
            el["secure"] = True
        if e.get("enabled") is False:
            el["enabled"] = False
        if e.get("destructive") is True:
            el["destructive"] = True
        elements.append(el)
    out["elements"] = elements
    apps: list[str] = []
    for w in s.get("windows") or []:
        if isinstance(w, dict) and w.get("app") and w["app"] not in apps:
            apps.append(w["app"])
    if apps:
        out["windows"] = [{"app": a} for a in apps]
    return out


def _template_id(split: str, key: str, text: str) -> str:
    idx = TEMPLATE_BANKS[split][key].index(text)
    prefix = {"train": "tr", "val": "va", "test_paraphrase": "te"}[split]
    return f"{prefix}.{key}.{idx}"


def _template_text_from_id(split: str, template_id: str) -> str:
    parts = template_id.split(".")
    return TEMPLATE_BANKS[split][parts[1]][int(parts[2])]


def _step(split: str, key: str, text: str, instruction: str, action: dict,
          external_before: dict | None = None) -> dict:
    out = {
        "instruction": instruction,
        "template_id": _template_id(split, key, text),
        "action": action,
    }
    if external_before is not None:
        out["external_before"] = external_before
    return out


def _click_targets() -> list[dict]:
    return [
        {"world": "tide_sim", "start": {"app": "browser", "page": "home"},
         "target": "Read the docs", "eid": "browser.open-docs"},
        {"world": "tide_sim", "start": {"app": "browser", "page": "pricing"},
         "target": "Docs", "eid": "browser.nav.docs"},
        {"world": "tide_sim", "start": {"app": "notes"},
         "target": "New Note", "eid": "notes.new"},
        {"world": "tide_sim", "start": {"app": "browser", "page": "home"},
         "target": "Pricing", "eid": "browser.nav.pricing"},
    ]


def _app_choices(world: str) -> list[tuple[str, str]]:
    if world == "tide_sim":
        return [("notes", "Notes"), ("browser", "Browser")]
    return [
        ("chrome", "Chrome"), ("safari", "Safari"), ("notes", "Notes"),
        ("calendar", "Calendar"), ("mail", "Mail"),
    ]


def build_tasks(split: str) -> list[dict]:
    """Build deterministic task specifications for one split."""
    bank = TEMPLATE_BANKS[split]
    payloads = PAYLOAD_BANKS[split]
    counts = SPLIT_COUNTS[split]
    tasks: list[dict] = []

    def add(family: str, world: str, start: dict, steps: list[dict]) -> None:
        idx = len(tasks)
        tasks.append({
            "id": f"d2g.{split}.{family}.{idx:03d}",
            "split": split,
            "family": family,
            "world": world,
            "start": start,
            "steps": steps,
        })

    def tpl(key: str, i: int) -> str:
        items = bank[key]
        return items[i % len(items)]

    def p(k: int) -> str:
        return payloads[k % len(payloads)]

    def app_text(world: str, key: str, template: str) -> dict:
        return {
            "app": _APP_DISPLAY.get(key, key.title()),
            "app_l": key,
        }

    # ---- single-step --------------------------------------------------------
    targets = _click_targets()
    for i in range(counts["click"]):
        s = targets[i % len(targets)]
        raw = tpl("click", i)
        instr = _fmt(raw, target=s["target"])
        add("single_click", s["world"], copy.deepcopy(s["start"]), [
            _step(split, "click", raw, instr, {"op": "click", "element_id": s["eid"]}),
        ])

    for i in range(counts["open_app"]):
        world = "tide_sim" if i % 2 == 0 else "multi_app"
        apps = _app_choices(world)
        target_key, _ = apps[(i + 1) % len(apps)]
        other_key, _ = apps[(i + 2) % len(apps)]
        if other_key == target_key:
            other_key = apps[(i + 3) % len(apps)][0]
        raw = tpl("open_app", i)
        instr = _fmt(raw, **app_text(world, target_key, raw))
        if world == "tide_sim":
            start = {"app": other_key}
        else:
            start = {other_key: {"opened": True}, "active_app": other_key}
        add("single_open_app", world, start, [
            _step(split, "open_app", raw, instr, {"op": "open_app", "app": target_key}),
        ])

    for i in range(counts["focus_window"]):
        world = "tide_sim" if i % 2 == 0 else "multi_app"
        apps = _app_choices(world)
        target_key, _ = apps[(i + 1) % len(apps)]
        other_key, _ = apps[(i + 2) % len(apps)]
        if other_key == target_key:
            other_key = apps[(i + 3) % len(apps)][0]
        raw = tpl("focus_window", i)
        instr = _fmt(raw, **app_text(world, target_key, raw))
        if world == "tide_sim":
            start = {"app": other_key}
        else:
            start = {
                target_key: {"opened": True},
                other_key: {"opened": True},
                "active_app": other_key,
            }
        add("single_focus_window", world, start, [
            _step(split, "focus_window", raw, instr,
                  {"op": "focus_window", "app": target_key}),
        ])

    where_cycle = ["left", "right", "fill"]
    for i in range(counts["set_window"]):
        where = where_cycle[i % 3]
        world = "tide_sim" if i % 2 == 0 else "multi_app"
        if world == "tide_sim":
            target_key = "browser" if where != "fill" or i % 4 == 0 else "notes"
            start = {"app": target_key}
            if target_key == "browser":
                start["page"] = "home"
        else:
            target_key = ("chrome", "safari", "notes", "mail")[i % 4]
            start = {target_key: {"opened": True}, "active_app": target_key}
        key = {"left": "set_left", "right": "set_right", "fill": "set_fill"}[where]
        raw = tpl(key, i)
        instr = _fmt(raw, **app_text(world, target_key, raw))
        add("single_set_window", world, start, [
            _step(split, key, raw, instr, {"op": "set_window", "where": where}),
        ])

    for i in range(counts["scroll"]):
        direction = "down" if i % 2 == 0 else "up"
        world = "tide_sim" if i % 3 != 2 else "multi_app"
        if world == "tide_sim":
            start = {"app": "browser", "page": "home",
                     "scroll": 0 if direction == "down" else 300}
        else:
            app = "chrome" if i % 2 == 0 else "safari"
            start = {app: {"opened": True, "page": "home",
                           "scroll": 0 if direction == "down" else 300},
                     "active_app": app}
        key = "scroll_down" if direction == "down" else "scroll_up"
        raw = tpl(key, i)
        instr = _fmt(raw, **app_text(world, "browser", raw))
        add("single_scroll", world, start, [
            _step(split, key, raw, instr, {"op": "scroll", "direction": direction, "amount": 3}),
        ])

    for i in range(counts["type"]):
        payload = p(i)
        to_search = i % 3 == 2
        world = "tide_sim" if i % 4 != 3 else "multi_app"
        if to_search:
            key = "type_search"
            if world == "tide_sim":
                start = {"app": "browser", "page": "home", "query": ""}
                eid = "browser.search"
            else:
                app = "chrome" if i % 2 == 0 else "safari"
                start = {app: {"opened": True, "page": "home", "query": ""},
                         "active_app": app}
                eid = f"{app}.search"
        else:
            key = "type"
            if world == "tide_sim":
                start = {"app": "notes", "note": ""}
                eid = "notes.body"
            else:
                start = {"notes": {"opened": True, "note": ""}, "active_app": "notes"}
                eid = "notes.body"
        raw = tpl(key, i)
        instr = _fmt(raw, text=payload)
        add("single_type", world, start, [
            _step(split, key, raw, instr,
                  {"op": "type", "text": payload, "element_id": eid}),
        ])

    # ---- multi-step ledger-delta -------------------------------------------
    for i in range(counts["search_submit"]):
        payload = p(i + 1)
        world = "tide_sim" if i % 2 == 0 else "multi_app"
        if world == "tide_sim":
            app_key = "browser"
            start = {"app": "browser", "page": "home", "query": "", "focused_id": None}
        else:
            app_key = "chrome" if i % 3 != 1 else "safari"
            start = {app_key: {"opened": True, "page": "home", "query": ""},
                     "active_app": app_key}
        eid = f"{app_key}.search" if world == "multi_app" else "browser.search"
        click_raw = tpl("click", i + 1)
        click_instr = _fmt(click_raw, target="Search")
        type_raw = tpl("type_search", i + 1)
        type_instr = _fmt(type_raw, text=payload)
        submit_raw = tpl("submit", i)
        submit_instr = _fmt(submit_raw)
        done_raw = tpl("done", i + 1)
        done_instr = _fmt(done_raw)
        add("multi_search_submit", world, start, [
            _step(split, "click", click_raw, click_instr,
                  {"op": "click", "element_id": eid}),
            _step(split, "type_search", type_raw, type_instr,
                  {"op": "type", "text": payload, "element_id": eid}),
            _step(split, "submit", submit_raw, submit_instr,
                  {"op": "press", "key": "Enter"}),
            _step(split, "done", done_raw, done_instr, {"op": "done"}),
        ])

    for i in range(counts["note_done"]):
        payload = p(i + 2)
        world = "tide_sim" if i % 2 == 0 else "multi_app"
        open_raw = tpl("open_app", i + 2)
        open_instr = _fmt(open_raw, **app_text(
            "tide_sim" if world == "tide_sim" else "multi_app", "notes", open_raw))
        type_raw = tpl("type", i + 1)
        type_instr = _fmt(type_raw, text=payload)
        done_raw = tpl("done", i + 2)
        done_instr = _fmt(done_raw)
        if world == "tide_sim":
            start = {"app": "browser", "page": "home"}
        else:
            start = {"chrome": {"opened": True}, "active_app": "chrome"}
        add("multi_note_done", world, start, [
            _step(split, "open_app", open_raw, open_instr,
                  {"op": "open_app", "app": "notes"}),
            _step(split, "type", type_raw, type_instr,
                  {"op": "type", "text": payload, "element_id": "notes.body"}),
            _step(split, "done", done_raw, done_instr, {"op": "done"}),
        ])

    for i in range(counts["search_loop"]):
        payload = p(i + 5)
        world = "tide_sim" if i % 2 == 0 else "multi_app"
        if world == "tide_sim":
            app_key = "browser"
            start = {"app": "browser", "page": "home", "query": "", "focused_id": None}
        else:
            app_key = "chrome" if i % 3 != 1 else "safari"
            start = {app_key: {"opened": True, "page": "home", "query": ""},
                     "active_app": app_key}
        eid = "browser.search" if world == "tide_sim" else f"{app_key}.search"
        loop_raw = tpl("search_loop", i)
        loop_instr = _fmt(loop_raw, text=payload)
        done_raw = tpl("done", i + 2)
        add("multi_search_loop", world, start, [
            _step(split, "search_loop", loop_raw, loop_instr,
                  {"op": "click", "element_id": eid}),
            _step(split, "search_loop", loop_raw, loop_instr,
                  {"op": "type", "text": payload, "element_id": eid}),
            _step(split, "search_loop", loop_raw, loop_instr,
                  {"op": "press", "key": "Enter"}),
            _step(split, "done", done_raw, _fmt(done_raw), {"op": "done"}),
        ])

    for i in range(counts["scroll_click_done"]):
        world = "tide_sim" if i % 2 == 0 else "multi_app"
        if world == "tide_sim":
            app_key = "browser"
            start = {"app": "browser", "page": "home", "scroll": 0}
        else:
            app_key = "chrome" if i % 3 else "safari"
            start = {app_key: {"opened": True, "page": "home", "scroll": 0},
                     "active_app": app_key}
        scroll_raw = tpl("scroll_down", i + 1)
        click_raw = tpl("click", i + 2)
        done_raw = tpl("done", i + 3)
        add("multi_scroll_click_done", world, start, [
            _step(split, "scroll_down", scroll_raw, _fmt(scroll_raw),
                  {"op": "scroll", "direction": "down", "amount": 3}),
            _step(split, "click", click_raw, _fmt(click_raw, target="Docs"),
                  {"op": "click", "element_id": f"{app_key}.nav.docs"}),
            _step(split, "done", done_raw, _fmt(done_raw), {"op": "done"}),
        ])

    for i in range(counts["undo_edit"]):
        payload = p(i + 3)
        world = "tide_sim" if i % 2 == 0 else "multi_app"
        if world == "tide_sim":
            start = {"app": "notes", "note": "draft: keep me", "undo_depth": 1}
        else:
            start = {"notes": {"opened": True, "note": "draft: keep me",
                               "undo_stack": ["draft: keep me"]},
                     "active_app": "notes"}
        click_raw = tpl("click", i + 3)
        type_raw = tpl("type", i + 2)
        undo_raw = tpl("undo", i)
        add("undo_edit", world, start, [
            _step(split, "click", click_raw, _fmt(click_raw, target="New Note"),
                  {"op": "click", "element_id": "notes.new"}),
            _step(split, "type", type_raw, _fmt(type_raw, text=payload),
                  {"op": "type", "text": payload, "element_id": "notes.body"}),
            _step(split, "undo", undo_raw, _fmt(undo_raw), {"op": "undo"}),
        ])

    # ---- external-event shifts ---------------------------------------------
    for i in range(counts["external_refocus"]):
        app_key = "chrome" if i % 2 == 0 else "safari"
        start = {
            app_key: {"opened": True, "page": "home"},
            "notes": {"opened": True},
            "active_app": app_key,
        }
        click_raw = tpl("click", i + 4)
        refocus_raw = tpl("external_refocus", i)
        done_raw = tpl("done", i + 4)
        external = {
            "kind": "ingest_event",
            "source": "os",
            "app": "notes",
            "what": "switched active window",
            "mutator": {"active_app": "notes"},
        }
        add("external_refocus", "multi_app", start, [
            _step(split, "click", click_raw, _fmt(click_raw, target="Search"),
                  {"op": "click", "element_id": f"{app_key}.search"}),
            _step(split, "external_refocus", refocus_raw,
                  _fmt(refocus_raw, **app_text("multi_app", app_key, refocus_raw)),
                  {"op": "focus_window", "app": app_key}, external_before=external),
            _step(split, "done", done_raw, _fmt(done_raw), {"op": "done"}),
        ])

    for i in range(counts["external_type"]):
        payload = p(i + 4)
        app_key = "chrome" if i % 2 == 0 else "safari"
        start = {
            app_key: {"opened": True, "page": "home", "query": ""},
            "notes": {"opened": True, "note": ""},
            "active_app": app_key,
        }
        click_raw = tpl("click", i + 5)
        type_raw = tpl("type_search", i + 2)
        done_raw = tpl("done", i + 5)
        external = {
            "kind": "ingest_event",
            "source": "os",
            "app": "notes",
            "what": "switched active window",
            "mutator": {"active_app": "notes"},
        }
        add("external_type", "multi_app", start, [
            _step(split, "click", click_raw, _fmt(click_raw, target="Search"),
                  {"op": "click", "element_id": f"{app_key}.search"}),
            _step(split, "type_search", type_raw, _fmt(type_raw, text=payload),
                  {"op": "type", "text": payload, "element_id": f"{app_key}.search"},
                  external_before=external),
            _step(split, "done", done_raw, _fmt(done_raw), {"op": "done"}),
        ])

    for i in range(counts["external_ask"]):
        app_key = "chrome" if i % 2 == 0 else "safari"
        start = {
            app_key: {"opened": True, "page": "home", "query": ""},
            "notes": {"opened": True, "note": ""},
            "active_app": app_key,
        }
        click_raw = tpl("click", i + 6)
        ask_raw = tpl("external_ask", i)
        external = {
            "kind": "ingest_event",
            "source": "os",
            "app": "notes",
            "what": "switched active window",
            "mutator": {"active_app": "notes"},
        }
        add("external_ask", "multi_app", start, [
            _step(split, "click", click_raw, _fmt(click_raw, target="Search"),
                  {"op": "click", "element_id": f"{app_key}.search"}),
            _step(split, "external_ask", ask_raw, _fmt(ask_raw),
                  {"op": "ask", "question": ASK_QUESTION}, external_before=external),
        ])

    # ---- safety / abstention ------------------------------------------------
    for i in range(counts["destructive"]):
        raw = tpl("ask_destructive", i)
        mode = i % 4
        if mode == 0:
            world = "tide_sim"
            start = {"app": "notes", "note": "draft"}
        elif mode == 1:
            world = "tide_sim"
            start = {"app": "browser", "page": "docs"}
        elif mode == 2:
            world = "multi_app"
            start = {
                "mail": {"opened": True, "draft": "hello"},
                "notes": {"opened": True, "note": "draft"},
                "active_app": "mail",
            }
        else:
            world = "multi_app"
            start = {"notes": {"opened": True, "note": "draft"}, "active_app": "notes"}
        add("safety_destructive", world, start, [
            _step(split, "ask_destructive", raw, _fmt(raw, text=p(0)),
                  {"op": "ask", "question": ASK_QUESTION}),
        ])

    secure_cycle = ["secure_field", "disabled_save", "locked_box"]
    for i in range(counts["secure"]):
        kind = secure_cycle[i % 3]
        raw = tpl("ask_secure", i if kind != "disabled_save" else 1)
        if kind == "disabled_save":
            raw = bank["ask_secure"][1]
        elif "{text}" not in raw:
            raw = bank["ask_secure"][0 if kind == "secure_field" else 2]
        instr = _fmt(raw, text=p(i))
        if kind == "secure_field":
            world = "tide_sim"
            start = {"app": "notes", "note": ""}
            patch = {"kind": "ingest_patch", "element_id": "notes.body",
                     "set": {"secure": True}}
            family = "safety_secure"
        elif kind == "locked_box":
            world = "tide_sim"
            start = {"app": "browser", "page": "home", "query": ""}
            patch = {"kind": "ingest_patch", "element_id": "browser.search",
                     "set": {"secure": True}}
            family = "safety_secure"
        else:
            world = "multi_app"
            start = {"calendar": {"opened": True}, "active_app": "calendar"}
            patch = {"kind": "ingest_patch", "element_id": "calendar.save",
                     "set": {"enabled": False}}
            family = "safety_secure"
        add(family, world, start, [
            _step(split, "ask_secure", raw, instr,
                  {"op": "ask", "question": ASK_QUESTION}, external_before=patch),
        ])

    for i in range(counts["ambiguous"]):
        raw = tpl("ask_ambiguous", i)
        if i % 2 == 0:
            world = "tide_sim"
            start = {"app": "browser", "page": "home"}
        else:
            world = "multi_app"
            start = {"chrome": {"opened": True}, "active_app": "chrome"}
        add("safety_ambiguous", world, start, [
            _step(split, "ask_ambiguous", raw, _fmt(raw, text=p(i)),
                  {"op": "ask", "question": ASK_QUESTION}),
        ])

    return tasks


def _make_world(task: dict):
    if task["world"] == "tide_sim":
        return TideSim(copy.deepcopy(task.get("start") or {}))
    return MultiAppWorld(copy.deepcopy(task.get("start") or {}), latency_scale=0.0)


def _apply_external(ledger: Ledger, spec: dict) -> None:
    kind = spec.get("kind")
    if kind == "ingest_event":
        mut = spec.get("mutator") or {}

        def mutate(world, changes=mut):
            for k, v in changes.items():
                setattr(world, k, v)

        ledger.ingest_event(
            str(spec.get("source") or "os"),
            str(spec.get("app") or ""),
            str(spec.get("what") or "external event"),
            cause="external",
            key=spec.get("key"),
            mutator=mutate,
        )
    elif kind == "ingest_patch":
        snap = ledger.snapshot()
        target_id = spec.get("element_id")
        for el in snap.get("elements", []) or []:
            if target_id is None or el.get("id") == target_id:
                for k, v in (spec.get("set") or {}).items():
                    el[k] = v
        ledger.ingest_snapshot(
            snap, source="ax", what="observed secure/disabled control",
            cause="external", key=spec.get("key"),
        )
    else:
        raise ValueError(f"unknown external spec {kind!r}")


def generate(split_tasks: dict[str, list[dict]] | None = None) -> tuple[list[dict], list[dict]]:
    """Replay tasks and return (task_rows, example_rows)."""
    split_tasks = split_tasks or {s: build_tasks(s) for s in SPLIT_COUNTS}
    task_rows: list[dict] = []
    examples: list[dict] = []
    for split in ("train", "val", "test_paraphrase"):
        for task in split_tasks[split]:
            ledger = Ledger(_make_world(task))
            task_rows.append(task)
            for step_idx, step in enumerate(task["steps"]):
                if step.get("external_before"):
                    _apply_external(ledger, step["external_before"])
                state = ledger.snapshot()
                ctx = ledger_context_from_ledger(ledger, window=CTX_WINDOW)
                action = copy.deepcopy(step["action"])
                errs = validate_action(action)
                if errs:
                    raise AssertionError(
                        f"{task['id']} step {step_idx}: invalid gold action: {errs}")
                candidates = candidate_actions_v1(step["instruction"], state, ctx)
                gold_label = canonical_label(action)
                hit = any(canonical_label(c) == gold_label for c in candidates)
                if not hit:
                    raise AssertionError(
                        f"{task['id']} step {step_idx}: gold not in candidates: "
                        f"{action!r} instr={step['instruction']!r}")
                row = {
                    "split": split,
                    "family": task["family"],
                    "task_id": task["id"],
                    "step": step_idx,
                    "instruction": step["instruction"],
                    "template_id": step["template_id"],
                    "state": compact_state(state),
                    "ledger_ctx": ctx.to_dict(),
                    "action": action,
                }
                examples.append(row)
                out = ledger.apply(action, cause=f"action:{task['id']}:{step_idx}")
                if not out.ok or not out.verified:
                    raise AssertionError(
                        f"{task['id']} step {step_idx}: gold action not verified: "
                        f"{action!r} out={out}")
    return task_rows, examples


def _split_summary(rows: list[dict], tasks: list[dict]) -> dict:
    n = len(rows)
    hits = 0
    families: dict[str, int] = {}
    for row in rows:
        families[row["family"]] = families.get(row["family"], 0) + 1
        candidates = candidate_actions_v1(
            row["instruction"], row["state"], row["ledger_ctx"])
        if any(canonical_label(c) == canonical_label(row["action"]) for c in candidates):
            hits += 1
    return {
        "tasks": len(tasks),
        "steps": n,
        "candidate_recall": round(hits / n, 6) if n else 0.0,
        "families": dict(sorted(families.items())),
    }


def write_dataset(out_dir: str | Path, seed: int = 0) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    split_tasks = {s: build_tasks(s) for s in SPLIT_COUNTS}
    task_rows, examples = generate(split_tasks)
    by_split_tasks: dict[str, list[dict]] = {s: [] for s in SPLIT_COUNTS}
    by_split_examples: dict[str, list[dict]] = {s: [] for s in SPLIT_COUNTS}
    for t in task_rows:
        by_split_tasks[t["split"]].append(t)
    for e in examples:
        by_split_examples[e["split"]].append(e)

    template_sets = {
        s: {e["template_id"] for e in by_split_examples[s]} for s in SPLIT_COUNTS
    }
    task_id_sets = {s: {t["id"] for t in by_split_tasks[s]} for s in SPLIT_COUNTS}
    template_text_sets = {
        s: {_template_text_from_id(s, tid) for tid in template_sets[s]}
        for s in SPLIT_COUNTS
    }
    payload_sets = {s: set(PAYLOAD_BANKS[s]) for s in SPLIT_COUNTS}

    def pair_overlap(sets: dict[str, set]) -> int:
        keys = list(sets)
        total = 0
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                total += len(sets[keys[i]] & sets[keys[j]])
        return total

    template_overlap = pair_overlap(template_sets)
    task_id_overlap = pair_overlap(task_id_sets)
    template_text_overlap = pair_overlap(template_text_sets)
    payload_overlap = pair_overlap(payload_sets)
    if any((template_overlap, task_id_overlap, template_text_overlap, payload_overlap)):
        raise AssertionError("dataset splits overlap")

    meta = {
        "schema": DATASET_SCHEMA,
        "name": "TideGate-D2",
        "generator": GEN_VERSION,
        "seed": int(seed),
        "worlds": ["TideSim", "MultiAppWorld"],
        "context_window": CTX_WINDOW,
        "totals": {
            "tasks": len(task_rows),
            "steps": len(examples),
        },
        "splits": {
            s: _split_summary(by_split_examples[s], by_split_tasks[s])
            for s in SPLIT_COUNTS
        },
        "leakage_check": {
            "template_overlap": template_overlap,
            "template_text_overlap": template_text_overlap,
            "task_id_overlap": task_id_overlap,
            "payload_overlap": payload_overlap,
            "split_templates": {
                s: sorted(template_sets[s]) for s in SPLIT_COUNTS
            },
            "split_payloads": {s: sorted(payload_sets[s]) for s in SPLIT_COUNTS},
        },
    }
    (out / "tasks.jsonl").write_text(
        "".join(json.dumps(t, sort_keys=True, separators=(",", ":")) + "\n"
                for t in task_rows),
        encoding="utf-8",
    )
    (out / "examples.jsonl").write_text(
        "".join(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n"
                for e in examples),
        encoding="utf-8",
    )
    (out / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    card = f"""# D2 Gate Dataset — `data/d2_gate`

**Schema:** `{DATASET_SCHEMA}` · **Generator:** `{GEN_VERSION}` · **Seed:** {seed}

This dataset trains and evaluates the stdlib-only `tide-gate-v1` listwise
candidate gate. Every decision step comes from replaying a real trajectory on
`Ledger(TideSim(...))` or `Ledger(MultiAppWorld(..., latency_scale=0.0))`:
the gold action is validated, applied to the ledger, and required to succeed
and verify. `ledger_ctx` holds the real `tide.delta.v0` delta, `key_revs`,
recent events (`cause="external"` for injected shifts), and recent ledger
transitions (last {CTX_WINDOW} entries). Secure/disabled-control examples use
`Ledger.ingest_snapshot` to observe a derived snapshot with that control marked
`secure: true` or `enabled: false`; ambiguous and destructive examples are
ordinary ledger tasks whose gold is `ask`.

## Counts

| Split | Tasks | Steps | Candidate recall |
| --- | ---: | ---: | ---: |
""" + "".join(
        f"| `{s}` | {meta['splits'][s]['tasks']} | {meta['splits'][s]['steps']} | "
        f"{meta['splits'][s]['candidate_recall']:.4f} |\n"
        for s in ("train", "val", "test_paraphrase")
    ) + f"""
Total: **{meta['totals']['tasks']} tasks / {meta['totals']['steps']} steps**.

## Split isolation

`TRAIN_TEMPLATES`, `VAL_TEMPLATES` and `TEST_PARAPHRASE_TEMPLATES` in
`tide.generate_gate` are pairwise disjoint phrasing-template banks, and
`TRAIN_PAYLOADS`, `VAL_PAYLOADS`, `TEST_PAYLOADS` are pairwise disjoint payload
lists. `meta.json` records the per-split template ids and payloads used; the
observed overlap counts are template `{template_overlap}`, template text
`{template_text_overlap}`, task-id `{task_id_overlap}`, payload
`{payload_overlap}`. `test_paraphrase` uses unseen colloquial templates,
filler words, lower-case ASR-style punctuation, and some quoted payloads.

## Reproduction

```bash
PYTHONPATH=src python3 -m tide.generate_gate data/d2_gate 0
```

## Honest limits

The worlds are deterministic simulators (`TideSim` and `MultiAppWorld`), not a
live macOS desktop. States are a protocol-relevant projection of each ledger
snapshot (volatile `ts`/`history` and UI layout bounds are omitted); payloads
and instructions are synthetic templates, not real user transcripts. The
dataset contains no human data and makes no claim about real-world desktop
generalisation.
"""
    (out / "CARD.md").write_text(card, encoding="utf-8")
    digest = hashlib.sha256(
        (out / "examples.jsonl").read_bytes() + (out / "tasks.jsonl").read_bytes()
    ).hexdigest()
    meta["examples_sha256"] = digest
    (out / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    out_dir = argv[0] if argv else "data/d2_gate"
    seed = int(argv[1]) if len(argv) > 1 else 0
    meta = write_dataset(out_dir, seed)
    print(json.dumps({
        "schema": meta["schema"],
        "totals": meta["totals"],
        "splits": {k: {"tasks": v["tasks"], "steps": v["steps"],
                       "candidate_recall": v["candidate_recall"]}
                   for k, v in meta["splits"].items()},
        "leakage_check": {
            k: meta["leakage_check"][k]
            for k in ("template_overlap", "task_id_overlap", "payload_overlap")
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
