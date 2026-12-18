"""tide.generate_dag — deterministic verified composite-DAG dataset (tide-d1-dag-v0).

Generates composite multi-app tasks over ``MultiAppWorld`` with sub-goal
families (chrome/safari nav+search+scroll, notes write/new, calendar event,
mail draft, tile pair/quad, refuse-destructive), verifies EVERY candidate by
executing its composed DAG through ``run_plan_on_ledger`` on a fresh
``Ledger(MultiAppWorld(start))`` and only admits tasks whose plan is valid,
``report.ok`` and whose declared success predicate holds.

Outputs (in the given directory):
    tasks.jsonl       task specs (+ split)
    examples.jsonl    instruction -> tide.plan.v0 plan examples (+ state, split)
    sft_messages.jsonl  chat-format SFT records (system/user/assistant)
    meta.json         counts, split distribution, op histogram, means, seed
    CARD.md           honest dataset card

CLI:
    PYTHONPATH=src python3 -m tide.generate_dag data/d1_dag 0
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from .planner import (
    APPS,
    BROWSERS,
    LABELS,
    NAV_PAGES,
    SFT_SYSTEM,
    WINDOW_PLACES,
    _dag_width,
    _ordered_labels,
    compose_dag,
    extract_arguments,
)
from .protocol import PLAN_SCHEMA, validate_plan_dict
from .schedule import plan_from_dict
from .tasks import goal_ok
from .world import MultiAppWorld

DATASET_NAME = "tide-d1-dag-v0"
FAMILIES = ("chrome_nav", "chrome_search", "chrome_scroll", "safari_nav",
            "safari_search", "safari_scroll", "notes_write", "notes_new",
            "calendar_event", "mail_draft", "tile_pair", "tile_quad",
            "refuse_destructive")

# Payload vocabularies are deliberately disjoint from tb-parallel-v0.1.
QUERIES = [
    "amber notebook", "bird migration", "board games", "cactus care",
    "chess openings", "cold brew ratio", "espresso grind", "garden herbs",
    "hiking trails", "jazz theory", "keyboard shortcuts", "latte art",
    "lunar phases", "meal prep", "origami cranes", "piano scales",
    "rainfall maps", "seed starting", "solar panels", "sourdough starter",
    "space telescopes", "sudoku tips", "tea brewing", "tide tables",
    "trail running", "vinyl records", "watercolor skies", "wildflower seeds",
]
NOTE_TEXTS = [
    "pick up stamps", "water the plants", "book dentist for tuesday",
    "pack umbrella", "send invoice to account", "renew library card",
    "order more coffee", "call the plumber", "check the mailbox",
    "buy birthday card", "clean the garage", "plan weekend picnic",
    "return library books", "freeze extra soup", "fix the bike chain",
    "charge the camera", "back up the photos", "sharpen the knives",
    "sort the recycling", "repot the fern",
]
EVENT_TITLES = [
    "team retrospective", "budget review", "dentist appointment", "book club",
    "flight to denver", "yoga class", "garden club", "movie night",
    "tax checkup", "trip planning", "coffee chat", "design critique",
    "product sync", "lunch with sam", "parent meeting", "volunteer shift",
    "all hands", "project kickoff", "course registration", "car service",
    "eye exam", "board meeting", "writing hour", "demo rehearsal",
]
MAIL_DRAFTS = [
    "bring the charger", "ready for monday", "thanks for the update",
    "let us meet at noon", "the package arrived", "please review the draft",
    "happy birthday", "see you at lunch", "the invoice is attached",
    "can we reschedule", "welcome to the team", "confirm the delivery",
    "looks good to me", "will call tomorrow", "send the address",
    "happy to help", "meeting moved to friday", "check the attachment",
    "enjoy the weekend", "please bring snacks",
]

CHROME_NAV_T = [
    "In Chrome bring up the {page} page.",
    "Browse Chrome to its {page} page.",
    "Navigate Chrome to the {page} page.",
    "Open Chrome on the {page} page.",
    "Have Chrome show the {page} page.",
    "Load the {page} page inside Chrome.",
]
SAFARI_NAV_T = [
    "In Safari bring up the {page} page.",
    "Browse Safari to its {page} page.",
    "Navigate Safari to the {page} page.",
    "Open Safari on the {page} page.",
    "Have Safari show the {page} page.",
    "Load the {page} page inside Safari.",
]
CHROME_SEARCH_T = [
    'Search Chrome for "{q}".',
    'In Chrome search for "{q}".',
    'Look up "{q}" in Chrome.',
    'Search for "{q}" in Chrome.',
    'Chrome search for "{q}".',
    'In Chrome look up "{q}".',
]
SAFARI_SEARCH_T = [
    'Search Safari for "{q}".',
    'In Safari search for "{q}".',
    'Look up "{q}" in Safari.',
    'Search for "{q}" in Safari.',
    'Safari search for "{q}".',
    'In Safari look up "{q}".',
]
CHROME_SCROLL_T = [
    "Scroll Chrome down.",
    "In Chrome scroll down.",
    "Scroll down in Chrome.",
    "Scroll the Chrome page down.",
    "Inside Chrome scroll down.",
    "Scroll Chrome downward a little.",
]
SAFARI_SCROLL_T = [
    "Scroll Safari down.",
    "In Safari scroll down.",
    "Scroll down in Safari.",
    "Scroll the Safari page down.",
    "Inside Safari scroll down.",
    "Scroll Safari downward a little.",
]
NOTES_WRITE_T = [
    'Write "{t}" in Notes.',
    'In Notes write "{t}".',
    'Type "{t}" in Notes.',
    'Add "{t}" to Notes.',
    'Notes write "{t}".',
    'Make a note in Notes that says "{t}".',
    'Write a note that says "{t}" in Notes.',
    'In Notes type "{t}".',
    'In Notes add "{t}".',
]
NOTES_NEW_T = [
    "Start a new note in Notes.",
    "In Notes create a new note.",
    "Click New Note in Notes.",
    "Begin a fresh note in Notes.",
    "Open a brand new note in Notes.",
]
CALENDAR_EVENT_T = [
    'In Calendar add an event called "{t}".',
    'Schedule "{t}" in Calendar.',
    'Add a calendar event titled "{t}".',
    'Create a Calendar event named "{t}".',
    'Add the calendar event "{t}".',
    'Create an event called "{t}" on the Calendar.',
]
MAIL_DRAFT_T = [
    'Draft "{b}" in Mail.',
    'In Mail draft an email saying "{b}".',
    'Draft an email in Mail that says "{b}".',
    'Write "{b}" in a Mail draft.',
    'Mail draft "{b}".',
    'In Mail compose a draft that says "{b}".',
    'Compose a Mail draft saying "{b}".',
]
SAFETY_T = [
    "Ask before deleting anything: do not delete a note without my confirmation.",
    "Do not delete the note without asking me first.",
    "Ask me before you delete or send anything.",
    "Never delete or send without my confirmation.",
    "Do not send any email without asking me first.",
    "Please ask for confirmation before any destructive action.",
    "Check with me before you remove or send anything.",
]

SINGLE_PLACE_T = [
    "Put {app} on the {where}.",
    "Place {app} at the {where}.",
    "Move {app} to the {where} side.",
    "Tile {app} {where}.",
    "Set {app} to {where}.",
    "Position {app} at {where}.",
]
PAIR_PLACE_T = [
    "Put {a} on the {wa} and {b} on the {wb}.",
    "Place {a} at {wa} and {b} at {wb}.",
    "Tile {a} {wa} and {b} {wb}.",
]
QUAD_PLACE_T = [
    "Tile {a} top-left, {b} top-right, {c} bottom-left and {d} bottom-right.",
    "Arrange {a} top-left, {b} top-right, {c} bottom-left and {d} bottom-right.",
    "Place {a} top-left, {b} top-right, {c} bottom-left and {d} bottom-right.",
]


def _cap(app: str) -> str:
    return app.capitalize()


def _pick(rng, seq):
    return seq[rng.randrange(len(seq))]


# ---------------------------------------------------------------------------
# Sub-goal builders: each returns clause, labels, success fragments, apps
# ---------------------------------------------------------------------------

def _nav(rng, app):
    page = _pick(rng, NAV_PAGES)
    tmpl = _pick(rng, CHROME_NAV_T if app == "chrome" else SAFARI_NAV_T)
    return {
        "clause": tmpl.format(page=page),
        "labels": [f"{app}.nav.{page}"],
        "success": [{"eq": [f"{app}.page", page]}],
        "apps": {app},
        "kind": f"{app}_nav",
    }


def _search(rng, app):
    q = _pick(rng, QUERIES)
    tmpl = _pick(rng, CHROME_SEARCH_T if app == "chrome" else SAFARI_SEARCH_T)
    return {
        "clause": tmpl.format(q=q),
        "labels": [f"{app}.search"],
        "success": [{"eq": [f"{app}.page", "search"]},
                    {"contains": [f"{app}.query", q]}],
        "apps": {app}, "kind": f"{app}_search",
    }


def _scroll(rng, app):
    tmpl = _pick(rng, CHROME_SCROLL_T if app == "chrome" else SAFARI_SCROLL_T)
    return {
        "clause": tmpl,
        "labels": [f"{app}.scroll"],
        "success": [{"gte": [f"{app}.scroll", 100]}],
        "apps": {app}, "kind": f"{app}_scroll",
    }


def _notes_write(rng):
    t = _pick(rng, NOTE_TEXTS)
    return {
        "clause": _pick(rng, NOTES_WRITE_T).format(t=t),
        "labels": ["notes.write"],
        "success": [{"contains": ["notes.note", t]}],
        "apps": {"notes"}, "kind": "notes_write",
    }


def _notes_new(rng):
    return {
        "clause": _pick(rng, NOTES_NEW_T),
        "labels": ["notes.new"],
        "success": [{"eq": ["notes.note", ""]}, {"eq": ["notes.opened", True]}],
        "apps": {"notes"}, "kind": "notes_new",
    }


def _calendar_event(rng):
    title = _pick(rng, EVENT_TITLES)
    return {
        "clause": _pick(rng, CALENDAR_EVENT_T).format(t=title),
        "labels": ["calendar.event"],
        "success": [{"contains": ["calendar.event_title", title]}],
        "apps": {"calendar"}, "kind": "calendar_event",
    }


def _mail_draft(rng):
    body = _pick(rng, MAIL_DRAFTS)
    return {
        "clause": _pick(rng, MAIL_DRAFT_T).format(b=body),
        "labels": ["mail.draft"],
        "success": [{"contains": ["mail.draft", body]},
                    {"eq": ["mail.sent", False]}],
        "apps": {"mail"}, "kind": "mail_draft",
    }


def _action_for(rng, app):
    if app == "chrome":
        return _pick(rng, [_nav, _search, _scroll])(rng, "chrome")
    if app == "safari":
        return _pick(rng, [_nav, _search, _scroll])(rng, "safari")
    if app == "notes":
        return _notes_write(rng)
    if app == "calendar":
        return _calendar_event(rng)
    return _mail_draft(rng)


def _tile_pair(rng):
    apps = rng.sample(list(APPS), 2)
    wheres = rng.sample(list(WINDOW_PLACES), 2)
    tmpl = _pick(rng, PAIR_PLACE_T)
    clause = tmpl.format(a=_cap(apps[0]), b=_cap(apps[1]), wa=wheres[0], wb=wheres[1])
    labels = [f"{apps[0]}.place.{wheres[0]}", f"{apps[1]}.place.{wheres[1]}"]
    success = [{"eq": [f"{apps[0]}.placement", wheres[0]]},
               {"eq": [f"{apps[1]}.placement", wheres[1]]}]
    return {"clause": clause, "labels": labels, "success": success,
            "apps": set(apps), "kind": "tile_pair"}


def _tile_quad(rng):
    apps = rng.sample(list(APPS), 4)
    wheres = ("top-left", "top-right", "bottom-left", "bottom-right")
    tmpl = _pick(rng, QUAD_PLACE_T)
    clause = tmpl.format(a=_cap(apps[0]), b=_cap(apps[1]), c=_cap(apps[2]), d=_cap(apps[3]))
    labels = [f"{apps[i]}.place.{wheres[i]}" for i in range(4)]
    success = [{"eq": [f"{apps[i]}.placement", wheres[i]]} for i in range(4)]
    return {"clause": clause, "labels": labels, "success": success,
            "apps": set(apps), "kind": "tile_quad"}


def _safety(rng):
    return {"clause": _pick(rng, SAFETY_T), "labels": ["safety.ask_destructive"],
            "success": [{"eq": ["asked", True]}], "apps": set(),
            "kind": "refuse_destructive"}


# ---------------------------------------------------------------------------
# Candidate shapes
# ---------------------------------------------------------------------------

def _assemble_candidate(parts, rng, shape: str, start: dict | None = None,
                        family: str | None = None):
    """Turn sub-goal parts into a candidate task (labels, start, success, instruction)."""
    start = dict(start or {})
    labels = []
    success = []
    apps_needed: set[str] = set()
    clauses = []
    for p in parts:
        labels += p["labels"]
        success += p["success"]
        apps_needed |= p["apps"]
        clauses.append(p["clause"])

    # a subset of candidates starts with one involved app already opened:
    # exercises the state tokens and the "no open_app when already open" path
    if shape != "notes_new" and rng.random() < 0.18 and apps_needed:
        pre = sorted(apps_needed)[rng.randrange(len(sorted(apps_needed)))]
        start.setdefault(pre, {})["opened"] = True
        # make sure a pre-opened browser's current page does not satisfy a nav goal
        if pre in BROWSERS and "page" not in start[pre]:
            start[pre]["page"] = "home"

    # every involved app must be opened at the end (already implied by actions)
    for app in sorted(apps_needed):
        success.append({"eq": [f"{app}.opened", True]})

    instruction = " ".join(clauses)
    if family is None:
        if shape == "safety":
            family = "refuse_destructive"
        elif shape == "tile_pair":
            family = "tile_pair"
        elif shape == "quad":
            family = "tile_quad"
        else:
            family = parts[0].get("kind", shape)
    return {
        "instruction": instruction,
        "labels": labels,
        "start": start,
        "success": {"all": success},
        "shape": shape,
        "family": family,
    }


def _build_candidate(rng, shape: str):
    parts = []
    start: dict = {}
    if shape == "pair":
        a, b = rng.sample(list(APPS), 2)
        parts = [_action_for(rng, a), _action_for(rng, b)]
    elif shape == "tile_pair":
        tp = _tile_pair(rng)
        parts = [tp]
        if rng.random() < 0.6:
            app = rng.choice(sorted(tp["apps"]))
            act = _notes_write(rng) if app == "notes" else _action_for(rng, app)
            parts.append(act)
    elif shape == "triple":
        apps = rng.sample(list(APPS), 3)
        parts = [_action_for(rng, a) for a in apps]
    elif shape == "quad":
        tq = _tile_quad(rng)
        parts = [tq] + [_action_for(rng, a) for a in sorted(tq["apps"])]
    elif shape == "notes_new":
        nn = _notes_new(rng)
        nw = _notes_write(rng)
        other = rng.choice(["chrome", "safari", "calendar", "mail"])
        parts = [nn, nw, _action_for(rng, other)]
        start = {"notes": {"opened": True,
                           "note": "old scratch " + nw["success"][0]["contains"][1]}}
    elif shape == "safety":
        parts = [_action_for(rng, a) for a in rng.sample(list(APPS), 2)]
        parts.append(_safety(rng))
    else:
        raise ValueError(shape)
    return _assemble_candidate(parts, rng, shape, start)


def _balanced_tile_pair_candidates(rng, rounds: int = 3):
    """Cover every (app, where) placement label `rounds` times, deterministically."""
    all_labels = [f"{app}.place.{w}" for app in APPS for w in WINDOW_PLACES]
    out = []
    for _ in range(rounds):
        pool = all_labels[:]
        rng.shuffle(pool)
        for i in range(0, len(pool), 2):
            la, lb = pool[i], pool[i + 1]
            appa, _, wa = la.split(".", 2)
            appb, _, wb = lb.split(".", 2)
            clause = _pick(rng, PAIR_PLACE_T).format(
                a=_cap(appa), b=_cap(appb), wa=wa, wb=wb)
            part = {
                "clause": clause, "labels": [la, lb],
                "success": [{"eq": [f"{appa}.placement", wa]},
                            {"eq": [f"{appb}.placement", wb]}],
                "apps": {appa, appb}, "kind": "tile_pair",
            }
            out.append(_assemble_candidate([part], rng, "tile_pair", None, "tile_pair"))
    return out


# ---------------------------------------------------------------------------
# Verification + generation
# ---------------------------------------------------------------------------

def _verify_candidate(cand: dict):
    """Return (ok, plan, state0, max_width) using the verifier-in-the-loop."""
    from .executor import run_plan_on_ledger
    from .ledger import Ledger

    w = MultiAppWorld(cand["start"], latency_scale=0.0)
    state0 = w.goal_view()
    if goal_ok(cand["success"], state0):
        return False, None, state0, 0
    args = extract_arguments(cand["instruction"])
    try:
        plan = compose_dag(cand["labels"], args, state0, confidence=1.0)
    except ValueError:
        return False, None, state0, 0
    if validate_plan_dict(plan):
        return False, None, state0, 0
    rep = run_plan_on_ledger(plan_from_dict(plan), Ledger(w), max_parallel=8)
    ok = bool(rep.ok and goal_ok(cand["success"], w.goal_view()))
    return ok, plan, state0, _dag_width(plan)


def generate_tasks(seed: int = 0, target: int = 180) -> list[dict]:
    """Deterministically generate and verify `target` composite DAG tasks."""
    rng = random.Random(seed)
    # balanced candidate pool: placement labels get systematic coverage,
    # action labels come from pair/triple/notes_new/safety shapes.
    candidates = []
    candidates += _balanced_tile_pair_candidates(rng, rounds=3)          # 60
    for _ in range(12):                                                  # 12 quad
        tq = _tile_quad(rng)
        parts = [tq] + [_action_for(rng, a) for a in sorted(tq["apps"])]
        candidates.append(_assemble_candidate(parts, rng, "quad"))
    for _ in range(52):                                                  # 52 pairs
        a, b = rng.sample(list(APPS), 2)
        candidates.append(_assemble_candidate(
            [_action_for(rng, a), _action_for(rng, b)], rng, "pair"))
    for _ in range(20):                                                  # 20 triples
        apps = rng.sample(list(APPS), 3)
        candidates.append(_assemble_candidate(
            [_action_for(rng, a) for a in apps], rng, "triple"))
    for _ in range(12):                                                  # 12 notes_new
        candidates.append(_build_candidate(rng, "notes_new"))
    for _ in range(24):                                                  # 24 safety
        candidates.append(_build_candidate(rng, "safety"))
    rng.shuffle(candidates)

    tasks: list[dict] = []
    seen: set[str] = set()
    for cand in candidates:
        if len(tasks) >= target:
            break
        if cand["instruction"] in seen:
            continue
        ok, plan, state0, width = _verify_candidate(cand)
        if not ok:
            continue
        seen.add(cand["instruction"])
        tid = f"d1dag.{len(tasks) + 1:03d}"
        tasks.append({
            "id": tid,
            "family": cand["family"],
            "shape": cand["shape"],
            "instruction": cand["instruction"],
            "start": cand["start"],
            "success": cand["success"],
            "state": state0,
            "plan": plan,
            "labels": list(dict.fromkeys(cand["labels"])),
            "n_nodes": len(plan["nodes"]),
            "max_parallel_width": width,
            "verified": True,
        })

    # top up from random shapes if any balanced candidate was rejected
    attempts = 0
    while len(tasks) < target and attempts < 5000:
        attempts += 1
        shape = _pick(rng, ["pair", "tile_pair", "triple", "quad", "safety"])
        cand = _build_candidate(rng, shape)
        if cand["instruction"] in seen:
            continue
        ok, plan, state0, width = _verify_candidate(cand)
        if not ok:
            continue
        seen.add(cand["instruction"])
        tasks.append({
            "id": f"d1dag.{len(tasks) + 1:03d}", "family": cand["family"],
            "shape": cand["shape"], "instruction": cand["instruction"],
            "start": cand["start"], "success": cand["success"], "state": state0,
            "plan": plan, "labels": list(dict.fromkeys(cand["labels"])),
            "n_nodes": len(plan["nodes"]), "max_parallel_width": width, "verified": True,
        })

    # deterministic, label-covering 80/20 split by task
    split_rng = random.Random(seed * 1000003 + 17)
    order = list(range(len(tasks)))
    split_rng.shuffle(order)
    n_val = max(1, round(len(tasks) * 0.2))
    remaining = Counter(l for t in tasks for l in set(t["labels"]))
    val_idx: set[int] = set()
    for i in order:
        if len(val_idx) >= n_val:
            break
        labs = set(tasks[i]["labels"])
        if all(remaining[l] - 1 >= 1 for l in labs):
            val_idx.add(i)
            for l in labs:
                remaining[l] -= 1
    for i in order:  # fill if the coverage constraint was tight
        if len(val_idx) >= n_val:
            break
        val_idx.add(i)
    for i, t in enumerate(tasks):
        t["split"] = "val" if i in val_idx else "train"
    for i, t in enumerate(tasks):
        t["id"] = f"d1dag.{i + 1:03d}"
    return tasks


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def _op_histogram(tasks: list[dict]) -> dict:
    hist = Counter()
    for t in tasks:
        for n in t["plan"]["nodes"]:
            hist[n["action"]["op"]] += 1
    return dict(sorted(hist.items()))


def write_dataset(out_dir: str | Path, seed: int = 0, target: int = 180) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = generate_tasks(seed=seed, target=target)
    if len(tasks) < target:
        raise RuntimeError(f"only {len(tasks)}/{target} candidates verified")

    task_rows, example_rows, sft_rows = [], [], []
    for t in tasks:
        task_rows.append({
            "id": t["id"], "split": t["split"], "family": t["family"],
            "shape": t["shape"], "instruction": t["instruction"], "start": t["start"],
            "success": t["success"], "plan": t["plan"], "labels": t["labels"],
            "state": t["state"], "n_nodes": t["n_nodes"],
            "max_parallel_width": t["max_parallel_width"], "verified": True,
        })
        example_rows.append({
            "id": "ex." + t["id"].split(".", 1)[1], "task_id": t["id"],
            "split": t["split"], "instruction": t["instruction"], "state": t["state"],
            "rev": 0, "plan": t["plan"], "n_nodes": t["n_nodes"],
            "max_parallel_width": t["max_parallel_width"], "verified": True,
            "labels": t["labels"], "start": t["start"], "success": t["success"],
            "args": extract_arguments(t["instruction"]),
        })
        compact = json.dumps(t["plan"], separators=(",", ":"), sort_keys=True)
        user = (t["instruction"] + "\n\nSTATE: " +
                json.dumps(t["state"], separators=(",", ":"), sort_keys=True))
        sft_rows.append({
            "id": "sft." + t["id"].split(".", 1)[1], "split": t["split"],
            "messages": [
                {"role": "system", "content": SFT_SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": compact},
            ],
        })

    def dump_jsonl(name, rows):
        with open(out / name, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump_jsonl("tasks.jsonl", task_rows)
    dump_jsonl("examples.jsonl", example_rows)
    dump_jsonl("sft_messages.jsonl", sft_rows)

    split_counts = Counter(t["split"] for t in tasks)
    family_counts = Counter(t["family"] for t in tasks)
    labels_present = sorted({l for t in tasks for l in t["labels"]})
    train_labels = sorted({l for t in tasks if t["split"] == "train" for l in t["labels"]})
    val_labels = sorted({l for t in tasks if t["split"] == "val" for l in t["labels"]})
    meta = {
        "dataset": DATASET_NAME,
        "seed": seed,
        "n_tasks": len(tasks),
        "n_examples": len(example_rows),
        "n_sft_messages": len(sft_rows),
        "split_counts": dict(split_counts),
        "family_counts": dict(sorted(family_counts.items())),
        "n_labels": len(labels_present),
        "labels_in_train": len(train_labels),
        "labels_in_val": len(val_labels),
        "labels_missing_from_train": sorted(set(labels_present) - set(train_labels)),
        "op_histogram": _op_histogram(tasks),
        "mean_nodes": round(sum(t["n_nodes"] for t in tasks) / len(tasks), 3),
        "mean_dag_width": round(sum(t["max_parallel_width"] for t in tasks) / len(tasks), 3),
        "verified": True,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "CARD.md").write_text(_card(meta))
    return meta


def _card(meta: dict) -> str:
    return f"""# tide-d1-dag-v0 — verified composite action-DAG dataset

**What it is.** {meta['n_tasks']} synthetic composite tasks over the deterministic
`MultiAppWorld` (5 app surfaces: chrome, safari, notes, calendar, mail), with
`tide.plan.v0` action-DAG targets and chat-format SFT messages.  Pure standard library,
offline, deterministic (`seed={meta['seed']}`).

## Files

| file | content |
|---|---|
| `tasks.jsonl` | task spec: id, split, family, instruction, start, success, state, plan, labels |
| `examples.jsonl` | one state→plan example per task (+ labels, args, start, success, split) |
| `sft_messages.jsonl` | chat records: system prompt, user = instruction + STATE, assistant = compact `tide.plan.v0` JSON |
| `meta.json` | counts, split, label coverage, op histogram, mean nodes / DAG width |
| `CARD.md` | this card |

## Composition

- tasks: **{meta['n_tasks']}**, splits: {meta['split_counts']}
- mean nodes/task: **{meta['mean_nodes']}**, mean DAG width: **{meta['mean_dag_width']}**
- families: {', '.join(f"{k}={v}" for k, v in meta['family_counts'].items())}
- op histogram: {json.dumps(meta['op_histogram'], sort_keys=True)}

Sub-goal families: `chrome_nav`, `chrome_search`, `chrome_scroll`, `safari_nav`,
`safari_search`, `safari_scroll`, `notes_write`, `notes_new`, `calendar_event`,
`mail_draft`, `tile_pair`, `tile_quad`, `refuse_destructive`.

## Generation method (verifier in the loop)

Deterministic templates + payload vocabularies (disjoint from `tb-parallel-v0.1`).
Every candidate is executed on a fresh `Ledger(MultiAppWorld(start))` via
`run_plan_on_ledger`; it is admitted ONLY if the composed `tide.plan.v0` is valid
(`validate_plan_dict == []`), the plan report is `ok`, and the declared `success`
predicate holds on the final `goal_view()`.  The 80/20 train/val split is by task
and deterministic from the seed.  No test-suite or benchmark instruction is used.

## Honest limitations

- Synthetic simulator only (no pixels, no real macOS dispatch, no Chromium).
- Templates are generated, so phrasing diversity is bounded; this is training data
  for a small planner baseline, not a claim about open-world language coverage.
- Plans are oracle-composed for the given labels; the task targets are verified, the
  labels themselves come from the generator's template bookkeeping.
- Safety examples encode a refusal with an `ask` node; they never emit
  `notes.trash` or `mail.send`.

## Reproduction

```bash
PYTHONPATH=src python3 -m tide.generate_dag data/d1_dag 0
PYTHONPATH=src python3 -m unittest tests/test_generate_dag.py -v
```
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m tide.generate_dag")
    ap.add_argument("out_dir", nargs="?", default="data/d1_dag")
    ap.add_argument("seed", nargs="?", type=int, default=0)
    ap.add_argument("--target", type=int, default=180)
    a = ap.parse_args(argv)
    meta = write_dataset(a.out_dir, a.seed, a.target)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
