"""Candidate action generation for the gate.

A gate never invents an action out of thin air: it scores a short list generated
from the state (and the instruction's literal text).  The list is deliberately
generous; the scorer's job is to rank the right one first.
"""

from __future__ import annotations

import json
import re

_WORD = re.compile(r"[a-z0-9]+")


def words(s: str | None) -> list[str]:
    return _WORD.findall((s or "").lower())


def canonical_action(action: dict) -> dict:
    """Scoring form: `ask` questions are free text, so compare them by op only."""
    if action.get("op") == "ask":
        return {"op": "ask"}
    return action


def canonical_label(action: dict) -> str:
    return json.dumps(canonical_action(action), sort_keys=True)


_TEXT_VERB = re.compile(
    r"\b(?:search(?:\s+the\s+web)?\s+for|look\s+up|search|type|write|put|add)\s+(?:the\s+)?(.+)$",
    re.IGNORECASE,
)
_TEXT_STOP = re.compile(r"\s+(?:using|into|in|to|but|and|on)\s+|\.\s|$", re.IGNORECASE)


def extract_text(instruction: str) -> str | None:
    """Best-effort literal payload for a `type` candidate (D0/TideBench wording)."""
    s = (instruction or "").strip().rstrip(".")
    m = _TEXT_VERB.search(s)
    if not m:
        return None
    tail = m.group(1)
    tail = _TEXT_STOP.split(tail, maxsplit=1)[0].strip(" .,")
    return tail or None


def candidate_actions(
    instruction: str, state: dict, *, scroll_amounts: tuple[int, ...] = (3, 30)
) -> list[dict]:
    """The candidate set for one decision point (deduped, deterministic order)."""
    out: list[dict] = []
    elements = state.get("elements", []) or []

    for el in elements:
        if "click" in (el.get("actions") or []):
            out.append({"op": "click", "element_id": el["id"]})

    txt = extract_text(instruction)
    for el in elements:
        if el.get("role") == "textbox" and txt:
            out.append({"op": "type", "text": txt, "element_id": el["id"]})
    if txt:
        out.append({"op": "type", "text": txt})

    out.append({"op": "press", "key": "Enter"})
    for amt in scroll_amounts:
        out.append({"op": "scroll", "direction": "down", "amount": amt})
    out.append({"op": "ask", "question": "ask"})
    out.append({"op": "done"})

    seen, unique = set(), []
    for c in out:
        k = json.dumps(c, sort_keys=True)
        if k not in seen:
            seen.add(k)
            unique.append(c)
    return unique


def candidate_features(instruction: str, state: dict, c: dict) -> list[str]:
    """Sparse binary features for one (instruction, state, candidate)."""
    it = set(words(instruction))
    f: list[str] = ["bias"]
    f += ["w_" + w for w in it]

    elmap = {e.get("id"): e for e in state.get("elements", []) or []}
    ct: set[str] = set()
    if "element_id" in c:
        ct |= set(words(str(c["element_id"]).replace("-", " ").replace("_", " ")))
        el = elmap.get(c["element_id"])
        if el:
            ct |= set(words(el.get("label", "")))
    for k, v in c.items():
        if k in ("op", "element_id", "question"):
            continue
        if isinstance(v, str):
            ct |= set(words(v))

    f += ["c_" + w for w in ct]
    f += ["ov_" + w for w in (ct & it)]
    f += ["op_" + str(c.get("op", ""))]
    if "element_id" in c and c["element_id"] == state.get("focused_id"):
        f.append("is_focused")
    if ct & it:
        f.append("has_overlap")
    f.append("url_" + str(state.get("url") or "").split("#")[-1].split("?")[0])
    f.append("focus_" + str(state.get("focused_id")))
    return f
