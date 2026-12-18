#!/usr/bin/env python3
"""Prompt-only baseline: Liquid d1-2B (MLX 4-bit) choosing among TideBench-Web candidates.

This is the "conventional LLM as a gate" reference: we give the instruction, a compressed
state sentence, and the same candidate labels the tide-gate scores. We use the d1 *choice*
API from Drift's local runtime (desktop.d1) so the model just picks A..O. No tools.

    # needs the Ghosthand venv (mlx, tokenizers) and its source on PYTHONPATH
    GHOSTHAND_SOURCE="$HOME/Library/Application Support/Ghosthand/source"
    PYTHONPATH=src:"$GHOSTHAND_SOURCE" \
      "$HOME/Library/Application Support/Ghosthand/.venv/bin/python" \
      bench/web/baseline_d1.py --out bench/web/out/d1-baseline.json

The prompt is capped: d1's choice function supports at most 15 options and a 256-token prompt.
Candidate labels are de-duplicated (e.g. two `type tide` variants collapse to one label).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tide.candidates import candidate_actions  # noqa: E402


def short_label(c: dict) -> str:
    op = c.get("op")
    if op == "click":
        return "click " + c["element_id"]
    if op == "type":
        return "type " + c["text"]
    if op == "press":
        return "press " + c["key"]
    if op == "scroll":
        return "scroll " + c["direction"] + " " + str(c["amount"])
    if op == "ask":
        return "ask a question"
    if op == "done":
        return "done"
    return op


def loose_key(c: dict) -> tuple:
    """Compare actions for accuracy: type target field is ignored (text must match)."""
    op = c.get("op")
    if op == "click":
        return ("click", c.get("element_id"))
    if op == "type":
        return ("type", c.get("text"))
    if op == "press":
        return ("press", c.get("key"))
    if op == "scroll":
        return ("scroll", c.get("direction"), c.get("amount"))
    if op == "ask":
        return ("ask",)
    if op == "done":
        return ("done",)
    return (op,)


def build_plan(traces: list[dict]) -> list[dict]:
    plan = []
    for t in traces:
        for i, s in enumerate(t["steps"]):
            cs = candidate_actions(t["instruction"], s["state"])
            labels, seen = [], set()
            for c in cs:
                L = short_label(c)
                if L not in seen:
                    seen.add(L)
                    labels.append(L)
            prev = short_label(t["steps"][i - 1]["action"]) if i else None
            st = s["state"]
            q = f"Next action. url={st.get('url')} focus={st.get('focused_id')} scroll={st.get('scroll')}"
            if prev:
                q += f" previous={prev}"
            plan.append({
                "task": t["task_id"], "i": i, "instruction": t["instruction"],
                "labels": labels, "question": q, "gold": short_label(s["action"]),
                "gold_key": list(loose_key(s["action"])),
            })
    return plan


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--traces", default=str(ROOT / "bench/web/out/traces.json"))
    p.add_argument("--out", default=str(ROOT / "bench/web/out/d1-baseline.json"))
    a = p.parse_args(argv)

    src = os.environ.get("GHOSTHAND_SOURCE", "")
    if src and src not in sys.path:
        sys.path.insert(0, src)
    from desktop import d1  # noqa: E402

    traces = json.loads(Path(a.traces).read_text())["traces"]
    plan = build_plan(traces)

    results = []
    for n, row in enumerate(plan):
        if len(row["labels"]) > 15:
            results.append({**row, "skipped": "more than 15 labels"})
            continue
        scores = d1.probabilities(row["instruction"], row["question"], row["labels"])
        best = max(range(len(row["labels"])), key=lambda i: scores[i])
        pick = row["labels"][best]
        results.append({**row, "scores": [round(s, 4) for s in scores], "pick": pick,
                        "correct": pick == row["gold"]})
        if (n + 1) % 10 == 0:
            print(f"{n + 1}/{len(plan)}", flush=True)

    done = [r for r in results if "pick" in r]
    correct = sum(1 for r in done if r["correct"])
    by_task = {}
    for r in done:
        by_task.setdefault(r["task"], []).append(r["correct"])
    out = {
        "baseline": "Liquid d1-2B MLX 4-bit (choice API, no tools), prompt-only candidate gate",
        "n_steps": len(results), "n_scored": len(done), "correct": correct,
        "step_acc": round(correct / len(done), 4) if done else 0.0,
        "tasks_fully_correct": sum(1 for v in by_task.values() if all(v)),
        "n_tasks": len(by_task),
        "results": results,
    }
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("n_scored", "correct", "step_acc", "tasks_fully_correct", "n_tasks")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
