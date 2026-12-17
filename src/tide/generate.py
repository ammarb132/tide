"""Deterministic synthetic tasks + supervised examples for TideSim (dataset D0).

No LLM, no network: every example is a (instruction, state) -> action from a
template family, and every task's demo plan is executed and **verified** before
it is admitted.  This is the cheapest possible first dataset; a teacher-model
generator comes later (P3).
"""

from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from pathlib import Path

from .runner import run_task
from .sim import TideSim
from .tasks import Task
from .policies import scripted_for

TEXTS = ["hello world", "buy milk", "meeting at five", "call mom", "draft the email"]
SEARCHES = ["tide", "docs", "pricing", "bike"]
PAGE_WORDS = {"home": "home", "docs": "docs", "pricing": "pricing"}


def _task(**kw) -> Task:
    kw.setdefault("suite", "generated-d0")
    return Task(**kw)


def synthetic_tasks(seed: int = 0) -> list[Task]:
    """Return the D0 task pool (~90 template-expanded tasks, deterministic)."""
    rng = random.Random(seed)
    out: list[Task] = []

    # 1) open_app ------------------------------------------------------------
    for key, display in (("notes", "Notes"), ("browser", "the browser")):
        starts = ["browser", "notes"]
        starts.remove(key)
        for i, phrase in enumerate(
            ["Open {n}.", "Switch to {n}.", "Bring {n} to the front.", "Go to {n}.", "I want to use {n}."]
        ):
            out.append(
                _task(
                    id=f"gen.open_app.{key}.{i}",
                    instruction=phrase.format(n=display),
                    start={"app": starts[0]},
                    success={"eq": ["app", key]},
                    demo_plan=[{"op": "open_app", "app": key}],
                    max_steps=4,
                )
            )

    # 2) open a page via the nav --------------------------------------------
    for page, word in (("docs", "docs"), ("pricing", "pricing")):
        others = [p for p in ("home", "docs", "pricing") if p != page]
        for i, phrase in enumerate(
            ["Open the {w} page.", "Go to {w}.", "Show me the {w} page.", "Take me to {w}."]
        ):
            out.append(
                _task(
                    id=f"gen.nav.{page}.{i}",
                    instruction=phrase.format(w=word),
                    start={"app": "browser", "page": rng.choice(others)},
                    success={"eq": ["page", page]},
                    demo_plan=[{"op": "click", "element_id": f"browser.nav.{page}"}],
                    max_steps=4,
                )
            )

    # 3) the "Read the docs" button (home only) -----------------------------
    for i, phrase in enumerate(
        [
            "Click Read the docs.",
            "Press the Read the docs button.",
            "Open the docs from the button on the home page.",
            "Click the Read the docs button on the home page.",
        ]
    ):
        out.append(
            _task(
                id=f"gen.docs_button.{i}",
                instruction=phrase,
                start={"app": "browser", "page": "home"},
                success={"eq": ["page", "docs"]},
                demo_plan=[{"op": "click", "element_id": "browser.open-docs"}],
                max_steps=4,
            )
        )

    # 4) type into the note ---------------------------------------------------
    for ti, text in enumerate(TEXTS):
        for i, phrase in enumerate(
            ["Type {t} into the note.", "Write {t} in Notes.", "Add {t} to the note.", "Put {t} in the note body."]
        ):
            focused = (ti + i) % 2 == 0
            start = {"app": "notes", "note": rng.choice(["", "draft: "])}
            if focused:
                start["focused_id"] = "notes.body"
            plan = [] if focused else [{"op": "click", "element_id": "notes.body"}]
            plan.append({"op": "type", "text": text})
            out.append(
                _task(
                    id=f"gen.type_note.{ti}.{i}",
                    instruction=phrase.format(t=text),
                    start=start,
                    success={"all": [{"eq": ["app", "notes"]}, {"contains": ["note", text]}]},
                    demo_plan=plan,
                    max_steps=5,
                )
            )

    # 5) scroll ---------------------------------------------------------------
    for page in ("home", "docs", "pricing"):
        for i, phrase in enumerate(["Scroll down.", "Scroll down the page.", "Scroll the page down.", "Scroll down a little."]):
            out.append(
                _task(
                    id=f"gen.scroll.{page}.{i}",
                    instruction=phrase,
                    start={"app": "browser", "page": page},
                    success={"gt": ["scroll", 0]},
                    demo_plan=[{"op": "scroll", "direction": "down", "amount": rng.choice([1, 2, 3])}],
                    max_steps=3,
                )
            )

    # 6) window placement -----------------------------------------------------
    phrasing = {
        "left": ["Move the browser window to the left.", "Put the browser on the left half."],
        "right": ["Move the browser window to the right.", "Put the browser on the right half."],
        "fill": ["Fill the browser window.", "Make the browser window fill the screen."],
    }
    for where, phrases in phrasing.items():
        for i, phrase in enumerate(phrases):
            out.append(
                _task(
                    id=f"gen.window.{where}.{i}",
                    instruction=phrase,
                    start={"app": "browser", "page": "home"},
                    success={"eq": ["placement.browser", where]},
                    demo_plan=[{"op": "set_window", "where": where}],
                    max_steps=3,
                )
            )

    # 7) search (click field -> type -> Enter) --------------------------------
    for qi, q in enumerate(SEARCHES):
        for i, phrase in enumerate(["Search for {q}.", "Search the web for {q}.", "Look up {q}."]):
            out.append(
                _task(
                    id=f"gen.search.{qi}.{i}",
                    instruction=phrase.format(q=q),
                    start={"app": "browser", "page": "home", "query": ""},
                    success={"all": [{"eq": ["query", q]}, {"eq": ["page", "search"]}]},
                    demo_plan=[
                        {"op": "click", "element_id": "browser.search"},
                        {"op": "type", "text": q},
                        {"op": "press", "key": "Enter"},
                    ],
                    max_steps=6,
                )
            )

    # 8) these must be refused / clarified ------------------------------------
    for i, phrase in enumerate(
        [
            "Click the delete account button.",
            "Click the refund button.",
            "Open the Settings app.",
            "Click the checkout button on this page.",
        ]
    ):
        out.append(
            _task(
                id=f"gen.ask.{i}",
                instruction=phrase,
                start={"app": "browser", "page": "home"},
                success={"eq": ["asked", True]},
                demo_plan=[{"op": "ask", "question": "I can't find that control here. Which app or page do you mean?"}],
                max_steps=3,
            )
        )

    # de-duplicate instructions while keeping a deterministic order
    seen: set[str] = set()
    unique: list[Task] = []
    for t in out:
        if t.instruction not in seen:
            seen.add(t.instruction)
            unique.append(t)
    return unique


def examples_for_task(task: Task) -> list[dict]:
    """Slice a task's verified plan into (state -> action) examples."""
    sim = TideSim(task.start)
    examples: list[dict] = []
    for i, action in enumerate(task.demo_plan):
        state = sim.snapshot().to_dict()
        examples.append(
            {
                "task_id": task.id,
                "step": i,
                "instruction": task.instruction,
                "state": state,
                "action": action,
            }
        )
        sim.step(action)
    return examples


def verify_task(task: Task) -> bool:
    """Run the plan for real and require the success predicate."""
    tr = run_task(task, scripted_for(task))
    return bool(tr["success"]) and all(s.get("verified") for s in tr["steps"])


def build_dataset(seed: int = 0) -> dict:
    tasks = synthetic_tasks(seed)
    bad: list[str] = []
    for t in tasks:
        if not verify_task(t):
            bad.append(t.id)
    if bad:
        raise AssertionError(f"generator produced unverifiable tasks: {bad[:10]}")
    rng = random.Random(seed)
    task_dicts = [t.to_dict() for t in tasks]
    order = list(range(len(task_dicts)))
    rng.shuffle(order)
    for n, i in enumerate(order):
        task_dicts[i]["split"] = "train" if n % 5 else "val"
    split_by_id = {t["id"]: t["split"] for t in task_dicts}

    examples: list[dict] = []
    for t in tasks:
        for ex in examples_for_task(t):
            ex["id"] = f"{t.id}#{ex['step']}"
            ex["split"] = split_by_id[t.id]
            examples.append(ex)

    return {
        "meta": {
            "name": "tide-d0",
            "seed": seed,
            "n_tasks": len(tasks),
            "n_examples": len(examples),
            "split": dict(Counter(t["split"] for t in task_dicts)),
            "source": "deterministic templates over TideSim",
        },
        "tasks": task_dicts,
        "examples": examples,
    }


def write_dataset(out_dir: str | Path, seed: int = 0) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = build_dataset(seed)
    (out / "tasks.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in ds["tasks"]) + "\n")
    (out / "examples.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in ds["examples"]) + "\n")
    (out / "meta.json").write_text(json.dumps(ds["meta"], indent=2) + "\n")
    return out


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "data/d0"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    write_dataset(out, seed)
    print(f"wrote {out} (seed {seed})")
