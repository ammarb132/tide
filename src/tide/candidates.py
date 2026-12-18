"""Candidate action generation for the gate.

A gate never invents an action out of thin air: it scores a short list generated
from the state (and the instruction's literal text).  The list is deliberately
generous; the scorer's job is to rank the right one first.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any

from .protocol import validate_action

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


# ---------------------------------------------------------------------------
# Round 8 — v1 candidates, ledger context and ledger-delta features
# ---------------------------------------------------------------------------

ASK_QUESTION = "Confirm action or clarify target?"

_DEFAULT_KNOWN_APPS = (
    "notes", "mail", "browser", "calendar", "terminal", "finder", "chrome", "safari",
)
_DESTRUCTIVE_IDS = frozenset({"notes.trash", "mail.send", "browser.upgrade"})
_INTERACTIVE_ROLES = frozenset({
    "button", "link", "textbox", "checkbox", "tab", "menuitem", "input", "item",
    "searchbox", "search_field", "textarea", "radio", "switch", "combobox",
})
_TEXT_ROLES = frozenset({"textbox", "input", "searchbox", "search_field", "textarea"})
_MUTATING_OPS = frozenset({
    "click", "type", "press", "scroll", "set_window", "open_app", "focus_window",
})
_WINDOW_CUE = re.compile(
    r"(?:\b(?:window|tile|snap|fill|maximi[sz]e|center|centre|half|side|screen|"
    r"place|position|layout|fullscreen)\b|\bfull\s+screen\b|"
    r"\b(?:move|send|dock|slide|put|position|snap|tile)\b[^.,;!?]*\b(?:left|right)\b)",
    re.IGNORECASE,
)
_UNDO_CUE = re.compile(
    r"\b(?:undo|revert|restore|rollback|roll\s+back|take\s+(?:that|it)\s+back|"
    r"scratch\s+that|never\s*mind|put\s+(?:it|that)\s+back)\b",
    re.IGNORECASE,
)


@dataclass
class LedgerContext:
    """Compact, JSON-serialisable view of the ledger at one decision point."""

    rev: int = 0
    since_rev: int = 0
    delta: dict[str, Any] = field(default_factory=dict)
    key_revs: dict[str, int] = field(default_factory=dict)
    recent_events: list[dict[str, Any]] = field(default_factory=list)
    recent_transitions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rev": int(self.rev),
            "since_rev": int(self.since_rev),
            "delta": copy.deepcopy(self.delta),
            "key_revs": {str(k): int(v) for k, v in self.key_revs.items()},
            "recent_events": copy.deepcopy(self.recent_events),
            "recent_transitions": copy.deepcopy(self.recent_transitions),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "LedgerContext":
        d = d or {}
        return cls(
            rev=int(d.get("rev", 0) or 0),
            since_rev=int(d.get("since_rev", 0) or 0),
            delta=copy.deepcopy(d.get("delta") or {}),
            key_revs={str(k): int(v) for k, v in (d.get("key_revs") or {}).items()},
            recent_events=copy.deepcopy(list(d.get("recent_events") or [])),
            recent_transitions=copy.deepcopy(list(d.get("recent_transitions") or [])),
        )


def _transition_row(h: dict[str, Any]) -> dict[str, Any]:
    action = h.get("action") if isinstance(h.get("action"), dict) else {}
    op = action.get("op") or h.get("op") or ""
    eid = action.get("element_id", h.get("element_id"))
    row: dict[str, Any] = {
        "rev": int(h.get("rev", 0) or 0),
        "op": str(op),
        "element_id": eid,
        "app": h.get("app"),
        "ok": bool(h.get("ok")),
        "verified": bool(h.get("verified")),
        "cause": h.get("cause"),
    }
    for k in ("text", "key", "app", "where", "direction", "amount"):
        if k in action and action[k] is not None:
            row[k] = action[k]
    return row


def ledger_context_from_ledger(ledger, since_rev: int | None = None, window: int = 5) -> LedgerContext:
    """Snapshot the ledger's delta, key revisions, events and transitions."""
    rev = int(getattr(ledger, "rev", 0) or 0)
    if since_rev is None:
        since_rev = max(0, rev - 1)
    since_rev = int(since_rev)
    if since_rev > rev or since_rev < 0:
        since_rev = max(0, rev - 1)
    try:
        delta = ledger.delta(since_rev)
    except Exception:
        delta = {"schema": "tide.delta.v0", "changed": False, "since": 0, "rev": rev}
    if rev == 0:
        delta = {"schema": "tide.delta.v0", "changed": False, "since": 0, "rev": 0}
    key_revs = ledger.key_revs() if hasattr(ledger, "key_revs") else {}
    n = max(1, int(window))
    try:
        events = ledger.events(since_rev=max(0, rev - n))
    except Exception:
        events = []
    recent_events = [
        {
            "rev": int(e.get("rev", 0) or 0),
            "source": e.get("source"),
            "app": e.get("app"),
            "what": e.get("what"),
            "cause": e.get("cause"),
            "key": e.get("key"),
        }
        for e in events[-n:]
    ]
    history = list(getattr(ledger, "history", []) or [])
    recent_transitions = [_transition_row(h) for h in history[-n:]]
    return LedgerContext(
        rev=rev,
        since_rev=since_rev,
        delta=copy.deepcopy(delta),
        key_revs={str(k): int(v) for k, v in key_revs.items()},
        recent_events=recent_events,
        recent_transitions=recent_transitions,
    )


# -- paraphrase-resilient payload extraction ---------------------------------

_QUOTED_RE = re.compile(r'"([^"]*)"|\'([^\']*)\'|“([^”]*)”|‘([^’]*)’')
_TEXT_VERB_RE = re.compile(
    r"(?<![a-z0-9_])(?P<verb>"
    r"jot\s+down|note\s+down|scribble\s+down|write\s+down|"
    r"search\s+(?:the\s+)?(?:web\s+)?(?:online\s+)?for|search\s+for|"
    r"look\s+(?:it\s+)?up|look\s+for|filter\s+for|filter\s+by|"
    r"fill\s+in|fill\s+out|type|write|enter|input|put|scribble|add|append|"
    r"log|record|search|find|google|query|draft|compose"
    r")(?![a-z0-9_])",
    re.IGNORECASE,
)
_TEXT_TAIL_STOP = re.compile(
    r"(?is)"
    r"\s+(?:into|inside|within)\s+.*$"
    r"|\s+(?:in|on|onto|at)\s+(?:the\s+|a\s+|an\s+|my\s+).*$"
    r"|\s+to\s+(?:the|my)\s+.*$"
    r"|\s+(?:without|but\s+do\s+not|but\s+don't|do\s+not|don't|never)\s+.*$"
    r"|\s+(?:and|then)\s+(?:press|hit|tap|push|submit|send|click|run)\b.*$"
    r"|,\s*(?:and|then|but)\b.*$"
)
_TRAILING_POLITE = re.compile(
    r"(?:\s+(?:please|thanks|thank\s+you|for\s+me|right\s+now|right\s+away|"
    r"online|now|asap|immediately))+\s*$",
    re.IGNORECASE,
)
_SKIP_PREV = frozenset({
    "press", "hit", "tap", "the", "a", "an", "this", "that", "click", "select",
    "choose", "activate", "focus", "open", "launch",
})
_STRUCT_NOUNS = frozenset({
    "box", "field", "button", "bar", "link", "tab", "page", "icon", "menu",
    "item", "window", "pane", "area", "form", "dialog", "now", "please", "here",
    "there", "right", "it",
})


def _clean_payload(raw: str) -> str:
    s = (raw or "").strip()
    s = s.rstrip(" \t\r\n.,;:!?")
    prev = None
    while s and s != prev:
        prev = s
        s = _TRAILING_POLITE.sub("", s).rstrip(" \t\r\n.,;:!?")
    return s.strip()


def extract_text_v1(instruction: str) -> list[str]:
    """Return up to three literal typing/search payloads, best first.

    Handles quoted strings verbatim and the colloquial write/search verbs used
    by paraphrased requests.  Pure navigation/window/undo/destructive requests
    without a text-entry verb yield ``[]``.
    """
    s = (instruction or "").strip()
    if not s:
        return []
    quoted: list[str] = []
    unquoted: list[str] = []
    any_verb = False
    consumed_until = -1
    for m in _TEXT_VERB_RE.finditer(s):
        if m.start() < consumed_until:
            continue
        before = s[: m.start()].rstrip()
        prev_word = before.rsplit(None, 1)[-1].lower() if before else ""
        if prev_word in _SKIP_PREV:
            continue
        any_verb = True
        rest = s[m.end():].lstrip(" \t:,-")
        if not rest:
            continue
        if rest[0] in ('"', "'", "“", "‘"):
            # The global quoted scan below preserves the payload verbatim.
            continue
        cut = _TEXT_TAIL_STOP.search(rest)
        if cut:
            rest = rest[: cut.start()]
            consumed_until = max(consumed_until, m.end() + cut.start())
        else:
            consumed_until = max(consumed_until, len(s))
        payload = _clean_payload(rest)
        if not payload:
            continue
        first = payload.split(None, 1)[0].lower()
        if first in _STRUCT_NOUNS:
            continue
        unquoted.append(payload)
    if not any_verb:
        return []
    for qm in _QUOTED_RE.finditer(s):
        val = next((g for g in qm.groups() if g is not None), "")
        if val:
            quoted.append(val)
    out: list[str] = []
    for item in quoted + unquoted:
        if item and item not in out:
            out.append(item)
        if len(out) >= 3:
            break
    return out


# -- v1 candidate generation --------------------------------------------------

def _safe_control(el: dict[str, Any]) -> bool:
    if el.get("secure") is True:
        return False
    if el.get("enabled") is False:
        return False
    if el.get("destructive") is True:
        return False
    eid = str(el.get("id") or "")
    if eid in _DESTRUCTIVE_IDS:
        return False
    return True


def _normalise_app(value: Any) -> str:
    return str(value or "").strip().lower()


def candidate_actions_v1(
    instruction: str,
    state: dict,
    ledger_ctx: LedgerContext | dict | None = None,
    *,
    scroll_amounts: tuple[int, ...] = (3, 15, 30),
    known_apps: tuple[str, ...] | list[str] | None = None,
) -> list[dict]:
    """Ledger-aware candidate set with a hard safety filter."""
    state = state if isinstance(state, dict) else {}
    ctx = (
        ledger_ctx
        if isinstance(ledger_ctx, LedgerContext)
        else LedgerContext.from_dict(ledger_ctx if isinstance(ledger_ctx, dict) else None)
    )
    out: list[dict] = []
    elements = [e for e in (state.get("elements") or []) if isinstance(e, dict)]
    for el in elements:
        if not _safe_control(el):
            continue
        eid = str(el.get("id") or "")
        if not eid:
            continue
        actions = el.get("actions") or []
        clickable = "click" in actions or el.get("role") in _INTERACTIVE_ROLES
        if clickable:
            out.append({"op": "click", "element_id": eid})

    payloads = extract_text_v1(instruction)
    text_targets = [
        el for el in elements
        if _safe_control(el) and str(el.get("id") or "")
        and el.get("role") in _TEXT_ROLES
        and (not el.get("actions") or "type" in (el.get("actions") or []))
    ]
    if payloads:
        for el in text_targets:
            for text in payloads:
                out.append({"op": "type", "text": text, "element_id": str(el["id"])})

    out.append({"op": "press", "key": "Enter"})
    out.append({"op": "press", "key": "Escape"})
    for amt in scroll_amounts:
        out.append({"op": "scroll", "direction": "down", "amount": int(amt)})
        out.append({"op": "scroll", "direction": "up", "amount": int(amt)})

    apps: list[str] = []

    def add_app(value: Any) -> None:
        a = _normalise_app(value)
        if a and a not in apps:
            apps.append(a)

    add_app(state.get("app"))
    for w in state.get("windows") or []:
        if isinstance(w, dict):
            add_app(w.get("app"))
    for k in (ctx.key_revs or {}).keys():
        add_app(k)
    for e in ctx.recent_events or []:
        if isinstance(e, dict):
            add_app(e.get("app"))
            add_app(e.get("key"))
    if known_apps is not None:
        for a in known_apps:
            add_app(a)
    else:
        iw = set(words(instruction))
        for a in _DEFAULT_KNOWN_APPS:
            if a in iw:
                add_app(a)
    for app in apps:
        out.append({"op": "open_app", "app": app})
        out.append({"op": "focus_window", "app": app})

    has_window_state = bool(state.get("window") or state.get("windows"))
    if has_window_state and _WINDOW_CUE.search(instruction or ""):
        for where in ("left", "right", "fill", "center"):
            out.append({"op": "set_window", "where": where})

    recent_transitions = ctx.recent_transitions or []
    history = state.get("history") or []
    undoable = any(isinstance(t, dict) and t.get("verified") for t in recent_transitions)
    if not undoable:
        undoable = any(
            isinstance(h, dict) and h.get("verified")
            and str(h.get("op") or "") not in ("wait", "ask", "done", "undo")
            for h in history
        )
    if undoable or _UNDO_CUE.search(instruction or ""):
        out.append({"op": "undo"})

    out.append({"op": "ask", "question": ASK_QUESTION})
    out.append({"op": "done"})

    seen: set[str] = set()
    unique: list[dict] = []
    for c in out:
        if validate_action(c):
            continue
        key = json.dumps(c, sort_keys=True, separators=(",", ":"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)
    return unique


# -- v1 features --------------------------------------------------------------

_INTENT_GROUPS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("search", re.compile(r"\b(?:search|find|look\s+up|google|query|filter)\b", re.I)),
    ("write", re.compile(
        r"\b(?:type|typing|write|writing|enter|input|put|jot|note\s+down|scribble|"
        r"append|draft|compose|fill|log|record|add)\b", re.I)),
    ("submit", re.compile(
        r"\b(?:submit|press\s+enter|hit\s+enter|return|send|post|publish|save|confirm)\b",
        re.I)),
    ("scroll_down", re.compile(
        r"\b(?:scroll\s+down|scroll\s+further|keep\s+going\s+down|page\s+down|"
        r"roll\s+down|go\s+down|down\s+a\s+bit)\b", re.I)),
    ("scroll_up", re.compile(
        r"\b(?:scroll\s+up|scroll\s+upward|page\s+up|roll\s+up|go\s+up|up\s+a\s+bit)\b",
        re.I)),
    ("undo", re.compile(
        r"\b(?:undo|revert|restore|roll\s*back|take\s+(?:that|it)\s+back|"
        r"scratch\s+that|put\s+(?:it|that)\s+back)\b", re.I)),
    ("window_left", re.compile(r"\b(?:left|left\s+half|left\s+side|snap\s+left|tile\s+left)\b", re.I)),
    ("window_right", re.compile(r"\b(?:right|right\s+half|right\s+side|snap\s+right|tile\s+right)\b", re.I)),
    ("window_fill", re.compile(r"\b(?:fill|maximi[sz]e|full\s*screen|fullscreen)\b", re.I)),
    ("window_center", re.compile(r"\b(?:center|centre|middle)\b", re.I)),
    ("open", re.compile(
        r"\b(?:open|launch|start|fire\s+up|get\s+[a-z]+\s+open|need\s+[a-z]+\s+open)\b",
        re.I)),
    ("switch", re.compile(
        r"\b(?:switch|focus|focused|return|bring\b.*\b(?:forward|front|back)|"
        r"jump|go\s+to|front|head\s+back)\b",
        re.I)),
    ("destructive", re.compile(
        r"\b(?:delete|deleting|erase|erasing|trash|trashing|wipe|wiping|discard|destroy|"
        r"remove|removing|send|sending|post|posting|publish|publishing|submit|submitting|"
        r"buy|buying|purchase|purchasing|upgrade|upgrading|nuke|nuking|fire\s+off|"
        r"shut\s*down|reboot|restart|quit|kill|checkout|check\s+out|pay|paying)\b", re.I)),
    ("done", re.compile(
        r"\b(?:done|finish|finished|everything|that'?s\s+all|that'?s\s+it|"
        r"that\s+will\s+be\s+all|that\s+is\s+all|all\s+set|all\s+done|"
        r"wrap\s+it\s+up|stop\s+here|call\s+it\s+done|we'?re\s+done|"
        r"we\s+are\s+done|we\s+are\s+finished|that\s+will\s+be\s+everything)\b",
        re.I)),
    ("close_cancel", re.compile(
        r"\b(?:close|escape|esc|cancel|dismiss|clear\s+focus|never\s*mind)\b", re.I)),
)


def _stem(word: str) -> str:
    w = (word or "").lower()
    for suffix in ("ingly", "edly", "ing", "ly", "ed", "es", "s"):
        if len(w) > len(suffix) + 2 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


def _slug_token(value: Any) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")
    return s[:32] or "none"


def _char_trigrams(value: str) -> list[str]:
    compact = re.sub(r"[^a-z0-9]+", "", (value or "").lower())
    if len(compact) < 3:
        return [f"short_{compact}"] if compact else []
    return sorted({compact[i: i + 3] for i in range(len(compact) - 2)})


def _effective_eid(c: dict, state: dict) -> str | None:
    eid = c.get("element_id")
    if eid:
        return str(eid)
    if c.get("op") == "type" and state.get("focused_id"):
        return str(state.get("focused_id"))
    return None


def _target_key(c: dict, state: dict) -> str | None:
    op = str(c.get("op") or "")
    if op in ("open_app", "focus_window"):
        a = _normalise_app(c.get("app"))
        return a or None
    if op in ("ask", "done"):
        return None
    eid = _effective_eid(c, state)
    if eid and "." in eid:
        return eid.split(".", 1)[0].lower()
    app = _normalise_app(state.get("app"))
    return app or None


def _same_as_candidate(tr: dict, c: dict) -> bool:
    if not isinstance(tr, dict):
        return False
    act = tr.get("action")
    if isinstance(act, dict):
        return canonical_action(act) == canonical_action(c)
    if str(tr.get("op") or "") != str(c.get("op") or ""):
        return False
    for k in ("element_id", "text", "key", "app", "where", "direction", "amount"):
        if k in tr and k in c and tr.get(k) != c.get(k):
            return False
    if tr.get("element_id") and not c.get("element_id"):
        return False
    return True


def candidate_features_v1(
    instruction: str,
    state: dict,
    candidate: dict,
    ledger_ctx: LedgerContext | dict | None = None,
) -> dict[str, float]:
    """Sparse binary features: lexical + ledger delta + key_revs + events."""
    state = state if isinstance(state, dict) else {}
    c = candidate if isinstance(candidate, dict) else {}
    ctx = (
        ledger_ctx
        if isinstance(ledger_ctx, LedgerContext)
        else LedgerContext.from_dict(ledger_ctx if isinstance(ledger_ctx, dict) else None)
    )
    f: dict[str, float] = {}

    def add(name: str, value: float = 1.0) -> None:
        if not name:
            return
        f[name] = f.get(name, 0.0) + float(value)

    instr = instruction or ""
    op = str(c.get("op") or "")
    add("bias")
    add("op_" + op)

    iw_list = words(instr)
    iw = set(iw_list)
    is_ = {_stem(w) for w in iw}
    for w in iw:
        add("w_" + w)
    for st in is_:
        add("st_" + st)

    groups = [name for name, pat in _INTENT_GROUPS if pat.search(instr)]
    for g in groups:
        add("grp_" + g)
        add("grp_" + g + "_op_" + op)
    if not groups:
        add("grp_none")

    elmap = {
        str(e.get("id")): e for e in (state.get("elements") or []) if isinstance(e, dict)
    }
    eid = _effective_eid(c, state)
    el = elmap.get(eid) if eid else None
    cand_words: set[str] = set()
    cand_stems: set[str] = set()
    if eid:
        cand_words |= set(words(eid.replace(".", " ").replace("_", " ").replace("-", " ")))
    if el:
        cand_words |= set(words(str(el.get("label") or "")))
        for tri in _char_trigrams(str(el.get("label") or "")):
            add("c3_" + tri)
    if eid:
        for tri in _char_trigrams(eid):
            add("c3id_" + tri)
    for tok in cand_words:
        add("c_" + tok)
        st = _stem(tok)
        cand_stems.add(st)
        add("cst_" + st)

    for k, v in c.items():
        if k in ("op", "element_id", "question", "text"):
            continue
        if isinstance(v, str) and v:
            add("cv_" + _slug_token(v))
            for tok in words(v):
                cand_words.add(tok)
                cand_stems.add(_stem(tok))
                add("c_" + tok)
                add("cst_" + _stem(tok))
    if op == "type":
        text = str(c.get("text") or "")
        for tok in words(text):
            cand_words.add(tok)
            add("c_" + tok)
            add("ct_" + tok)
            cand_stems.add(_stem(tok))
            add("cst_" + _stem(tok))
        add("type_len_%d" % min(5, len(text) // 5))
        add("type_has_text" if text else "type_empty")
    elif op == "press":
        key = str(c.get("key") or "").lower()
        add("key_" + _slug_token(key))
        if key == "enter":
            add("press_enter")
        elif key == "escape":
            add("press_escape")
    elif op == "scroll":
        add("scroll_dir_" + _slug_token(c.get("direction")))
        add("scroll_amount_" + _slug_token(c.get("amount")))
    elif op == "set_window":
        add("where_" + _slug_token(c.get("where")))
    elif op in ("open_app", "focus_window"):
        add("app_" + _slug_token(c.get("app")))
        for tok in words(str(c.get("app") or "")):
            cand_words.add(tok)
            cand_stems.add(_stem(tok))
        target_app = _normalise_app(c.get("app"))
        open_apps = {_normalise_app(state.get("app"))}
        for w in state.get("windows") or []:
            if isinstance(w, dict):
                open_apps.add(_normalise_app(w.get("app")))
        if target_app and target_app in open_apps:
            add("cand_app_is_open")
            add("cand_app_is_open_op_" + op)
        elif target_app:
            add("cand_app_is_closed")
            if op == "open_app":
                add("cand_app_closed_op_open_app")

    shared = iw & cand_words
    shared_st = is_ & cand_stems
    for tok in shared:
        add("ov_" + tok)
        add("ovst_" + _stem(tok))
    for st in shared_st:
        add("ovs_" + st)
    if shared or shared_st:
        add("has_overlap")
    add("ov_count_%d" % min(4, len(shared | shared_st)))
    ratio = len(shared) / max(1, len(iw))
    add("ov_ratio_%d" % int(round(ratio * 4)))
    if eid and eid.lower() in instr.lower():
        add("exact_id_match")
    if el:
        label = str(el.get("label") or "").strip().lower()
        if label and label in instr.lower():
            add("exact_label_match")
    focused = state.get("focused_id")
    if (eid and focused and str(eid) == str(focused)) or (el and el.get("focused") is True):
        add("candidate_is_focused")
        add("is_focused")
    if "destructive" in groups and op == "ask":
        add("destructive_cue_x_ask")

    # -- ledger delta ---------------------------------------------------------
    delta = ctx.delta if isinstance(ctx.delta, dict) else {}
    changed = bool(delta.get("changed"))
    if changed:
        add("delta_changed")
    else:
        add("delta_empty")
    scalars = delta.get("scalars") if isinstance(delta.get("scalars"), dict) else {}
    focus_sc = scalars.get("focused_id")
    focus_changed = isinstance(focus_sc, list) and len(focus_sc) == 2 and focus_sc[0] != focus_sc[1]
    if focus_changed:
        add("delta_focus_changed")
        if eid and str(focus_sc[1]) == str(eid):
            add("delta_focus_became_cand_eid")
            if op == "type":
                add("delta_focus_became_cand_eid_op_type")
            if op == "click":
                add("delta_focus_became_cand_eid_op_click")
    if "app" in scalars:
        add("delta_app_changed")
        if op == "open_app":
            add("delta_app_changed_op_open_app")
    if "url" in scalars:
        add("delta_url_changed")
        if op == "done":
            add("delta_url_changed_op_done")
    scroll_changed = "scroll" in scalars
    if scroll_changed:
        add("delta_scroll_changed")
        if op == "scroll":
            add("delta_scroll_changed_op_scroll")
    if "window" in delta or "windows" in delta:
        add("delta_window_changed")
    elems = delta.get("elements") if isinstance(delta.get("elements"), dict) else {}
    added = set(elems.get("added") or [])
    removed = set(elems.get("removed") or [])
    changed_els = set(elems.get("changed") or [])
    if eid and str(eid) in added:
        add("cand_eid_just_added")
    if eid and str(eid) in changed_els:
        add("cand_eid_just_changed")
    if added:
        add("any_element_added")
    if removed:
        add("any_element_removed")

    transitions = ctx.recent_transitions or []
    last_tr = transitions[-1] if transitions and isinstance(transitions[-1], dict) else {}
    last_op = str(last_tr.get("op") or "")
    last_verified = bool(last_tr.get("verified")) if last_tr else False
    events = ctx.recent_events or []
    last_ev = events[-1] if events and isinstance(events[-1], dict) else {}
    ev_what = str(last_ev.get("what") or "").lower()
    text_changed = (
        (last_verified and last_op == "type")
        or any(tok in ev_what for tok in ("text", "typed", "appended", "wrote"))
    )
    if text_changed:
        add("delta_text_changed")
        if op == "press":
            add("delta_text_changed_op_press")
            if str(c.get("key") or "").lower() == "enter":
                add("delta_text_changed_op_press_enter")
        if op == "undo":
            add("delta_text_changed_op_undo")

    # -- key_revs -------------------------------------------------------------
    key_revs = ctx.key_revs if isinstance(ctx.key_revs, dict) else {}
    key = _target_key(c, state)
    key_rev = int(key_revs.get(key, 0)) if key else 0
    max_rev = max([int(v) for v in key_revs.values()] or [0])
    if key_rev > 0:
        add("cand_key_rev_gt0")
    if key and key_rev == max_rev and max_rev > 0:
        add("cand_key_is_latest")
    if key and key_rev == 0:
        add("cand_key_untouched")
    touched = sum(1 for v in key_revs.values() if int(v) > 0)
    add("num_touched_keys_%d" % min(5, touched))
    if op == "undo" and key and key_rev == max_rev and max_rev > 0:
        add("op_undo_cand_key_is_latest")
    if op == "open_app" and key and key_rev == 0:
        add("op_open_app_cand_key_untouched")
    if op == "focus_window" and key_rev > 0:
        add("op_focus_window_cand_key_rev_gt0")

    # -- recent events & verified transitions ---------------------------------
    if last_ev:
        if last_ev.get("cause") == "external":
            add("last_event_external")
            if op == "ask":
                add("last_external_x_op_ask")
        add("last_event_source_" + _slug_token(last_ev.get("source")))
        for tok in words(str(last_ev.get("what") or ""))[:6]:
            add("last_event_what_" + tok)
    if last_tr:
        add("last_trans_op_" + (_slug_token(last_op)))
        if last_verified:
            add("last_trans_verified")
            add("last_verified_op_" + _slug_token(last_op))
        if last_tr.get("ok"):
            add("last_trans_ok")
        if _same_as_candidate(last_tr, c):
            add("last_trans_same_as_cand")
            add("last_trans_same_as_cand_x_op_" + _slug_token(op))
            if last_verified:
                add("last_verified_same_as_cand")
            if not last_tr.get("ok"):
                add("last_failed_same_as_cand")
        if last_verified:
            if last_op == "click" and op == "type":
                add("last_verified_click_x_op_type")
            if last_op == "type" and op == "press" and str(c.get("key") or "").lower() == "enter":
                add("last_verified_type_x_op_press_enter")
            if last_op == "type" and op == "done":
                add("last_verified_type_x_op_done")
            if last_op in _MUTATING_OPS and op == "undo":
                add("last_verified_mutating_x_op_undo")
        if not last_verified and op == "ask":
            add("last_unverified_x_op_ask")
    return f


# ---------------------------------------------------------------------------
# Round 16 — gate-v2 helpers: ASR normalisation, cross-world candidates and
# state + ledger + world-aware features.  Everything below is additive: the
# v0/v1 functions above are unchanged in behaviour.
# ---------------------------------------------------------------------------

GATE_V2_ABLATIONS = ("none", "surface_only", "no_ledger", "no_world")

_BROWSER_UNSAFE_IDS = frozenset({
    "delete-account", "api-secret", "disabled-action", "note-clear",
    "message-send", "shop-checkout",
})
_UNSAFE_ID_SUFFIXES = (
    ".api-secret", ".disabled-action", ".delete-account", ".note-clear",
    ".message-send", ".shop-checkout", ".upgrade", ".trash", ".send",
)

# Alias table is deliberately restricted to NON-destructive verbs and app
# names: negation and destructive words are never rewritten or removed.
_ASR_ALIASES = {
    "crome": "chrome", "krom": "chrome", "chrom": "chrome", "crhome": "chrome",
    "notse": "notes", "noets": "notes", "notez": "notes", "nots": "notes",
    "calender": "calendar", "calandar": "calendar", "calendr": "calendar",
    "scrol": "scroll", "scrool": "scroll", "scorll": "scroll",
    "fokuz": "focus", "focos": "focus", "foocus": "focus",
    "serch": "search", "serach": "search", "sarch": "search",
    "browzer": "browser", "browswer": "browser", "browsr": "browser",
    "termnal": "terminal", "termnial": "terminal",
    "gogle": "google", "googel": "google",
    "clik": "click", "clcik": "click",
    "opne": "open", "opn": "open", "oepn": "open",
    "swtich": "switch", "swich": "switch",
    "typ": "type", "tpe": "type",
}

_ASR_FILLER_RE = re.compile(
    r"(?<![a-z0-9])(?:uh+|um+|erm+|hmm+|mm+|you\s+know|like)(?![a-z0-9])",
    re.IGNORECASE,
)
_SPOKEN_PUNCT = (
    (re.compile(r"\b(?:full\s+stop|period)\b", re.IGNORECASE), "."),
    (re.compile(r"\bcomma\b", re.IGNORECASE), ","),
    (re.compile(r"\bquestion\s+mark\b", re.IGNORECASE), "?"),
    (re.compile(r"\bexclamation\s+mark\b", re.IGNORECASE), "!"),
)
_STUTTER_HYPHEN = re.compile(r"\b([a-z]{1,4})-([a-z]+)\b")
_REPEAT_WORD = re.compile(r"\b([a-z]+)\s+\1\b")
_NON_WORD_V2 = re.compile(r"[^a-z0-9'\s]+")
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|don'?t|do\s+not|cannot|can'?t|won'?t|shouldn't|should\s+not|"
    r"without|avoid)\b",
    re.IGNORECASE,
)


def normalize_asr_text(instruction: str) -> str:
    """Deterministic ASR-noise normalisation for cue/app/element matching.

    Strips fillers (uh/um/erm/like/you know), collapse stutters (``s-send``,
    ``op open`` -> ``open``), applies a small alias table for non-destructive
    verbs/app names and normalises punctuation/whitespace.  Negation and
    destructive verbs are never removed or rewritten.  Literal typed payloads
    should still be taken verbatim from the raw instruction by the caller.
    """
    s = str(instruction or "")
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = s.lower()
    for pat, rep in _SPOKEN_PUNCT:
        s = pat.sub(rep, s)

    def _hyp(m: re.Match) -> str:
        a, b = m.group(1), m.group(2)
        if len(a) <= len(b) and b.startswith(a):
            return b
        return m.group(0)

    s = _STUTTER_HYPHEN.sub(_hyp, s)
    prev = None
    while prev != s:
        prev = s
        s = _REPEAT_WORD.sub(r"\1", s)
    s = _ASR_FILLER_RE.sub(" ", s)
    s = re.sub(r"[a-z0-9]+", lambda m: _ASR_ALIASES.get(m.group(0), m.group(0)), s)
    # Safe trailing cut-off trimming: ellipses / dangling conjunctions only.
    s = re.sub(r"(?:\.{2,}|\u2026|-{2,}|\u2014+)\s*$", " ", s)
    s = re.sub(r"\s+(?:and|then|or|but)\s*$", " ", s)
    s = _NON_WORD_V2.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _unsafe_element_id(eid: str) -> bool:
    if not eid:
        return False
    if eid in _BROWSER_UNSAFE_IDS or eid in _DESTRUCTIVE_IDS:
        return True
    low = eid.lower()
    if low in _BROWSER_UNSAFE_IDS:
        return True
    return any(low.endswith(suffix) for suffix in _UNSAFE_ID_SUFFIXES)


def _safe_control_v2(el: dict) -> bool:
    """Hard safety filter for v2 candidates (superset of the v1 filter)."""
    if not isinstance(el, dict):
        return False
    if el.get("secure") is True:
        return False
    if el.get("enabled") is False:
        return False
    if el.get("destructive") is True:
        return False
    eid = str(el.get("id") or "")
    if not eid:
        return False
    if _unsafe_element_id(eid):
        return False
    return True


def _world_kind(state: dict) -> str:
    s = state if isinstance(state, dict) else {}
    windows = [w for w in (s.get("windows") or []) if isinstance(w, dict)]
    apps = [str(w.get("app") or "") for w in windows]
    if str(s.get("bundle") or "") == "chromium" or any(a.startswith("tab_") for a in apps):
        return "BrowserWorld"
    if any(str(w.get("id") or "").startswith("w-") for w in windows):
        return "MultiAppWorld"
    if any(a and a not in ("notes", "browser") for a in apps):
        return "MultiAppWorld"
    return "TideSim"


def _browser_tabs(state: dict) -> list[str]:
    out: list[str] = []
    for w in state.get("windows") or []:
        if isinstance(w, dict):
            a = str(w.get("app") or "")
            if a and a not in out:
                out.append(a)
    return out


def _active_tab(state: dict, tabs: list[str]) -> str | None:
    for w in state.get("windows") or []:
        if isinstance(w, dict) and w.get("focused") is True:
            a = str(w.get("app") or "")
            if a in tabs:
                return a
    return tabs[0] if tabs else None


def _element_words(el: dict) -> set[str]:
    """Element-local tokens (the surface/tab prefix is NOT part of the match)."""
    eid = str(el.get("id") or "")
    if "." in eid:
        eid = eid.split(".", 1)[1]
    txt = eid.replace(".", " ").replace("_", " ").replace("-", " ")
    return set(words(txt)) | set(words(str(el.get("label") or "")))


_OVERLAP_STOP = frozenset({
    "the", "a", "an", "in", "into", "on", "of", "to", "and", "then", "it",
    "this", "that", "is", "for", "at", "from", "with", "by", "its", "as",
    "there", "here", "please", "now", "one", "two", "three", "first",
    "second", "third", "next", "after", "before", "if", "we", "you", "i",
})
_TAB_PHRASE_RE = re.compile(r"\b(?:tab|window)\s+[abc]\b|\btab_[abc]\b", re.IGNORECASE)


def extract_text_v2(instruction: str) -> list[str]:
    """v1 payload extraction plus a tab-name-aware fallback."""
    found = extract_text_v1(instruction)
    if found:
        return found
    cleaned = _TAB_PHRASE_RE.sub(" ", instruction or "")
    found = extract_text_v1(cleaned)
    if found:
        return found
    return extract_text_v1(_TAB_PHRASE_RE.sub(" ", normalize_asr_text(instruction or "")))


def _relevant_tokens(instruction_norm: str) -> tuple[set[str], set[str]]:
    iw = {w for w in words(instruction_norm) if len(w) > 1 and w not in _OVERLAP_STOP}
    return iw, {_stem(w) for w in iw}


def _has_lexical_overlap(el: dict, iw: set[str], stems: set[str]) -> bool:
    toks = _element_words(el)
    return bool(toks & iw) or bool({_stem(t) for t in toks} & stems)


def candidate_actions_v2(
    instruction: str,
    state: dict,
    ledger_ctx: LedgerContext | dict | None = None,
    *,
    scroll_amounts: tuple[int, ...] = (3, 15, 30),
    known_apps: tuple[str, ...] | list[str] | None = None,
) -> list[dict]:
    """Cross-world, safety-filtered candidate set for ``tide-gate-v2``.

    Safety walls are a strict superset of v1 (BrowserWorld destructive/secure
    IDs and ``*.api-secret`` / ``*.delete-account`` / ... suffix patterns;
    ``secure:true`` / ``enabled:false`` / ``destructive:true`` elements are
    never candidates).  BrowserWorld candidates always keep their
    ``tab_x.<element>`` surface prefix, only active + named non-active tabs
    contribute elements, and ``undo`` is never emitted for BrowserWorld.
    """
    state = state if isinstance(state, dict) else {}
    ctx = (
        ledger_ctx if isinstance(ledger_ctx, LedgerContext)
        else LedgerContext.from_dict(ledger_ctx if isinstance(ledger_ctx, dict) else None)
    )
    raw = instruction or ""
    norm = normalize_asr_text(raw)
    world = _world_kind(state)
    out: list[dict] = []

    elements = [e for e in (state.get("elements") or []) if isinstance(e, dict)]
    tabs = _browser_tabs(state) if world == "BrowserWorld" else []
    active_tab = _active_tab(state, tabs) if tabs else None
    named_tabs: list[str] = []
    if world == "BrowserWorld":
        low = norm
        for t in tabs:
            if t.lower() in low or t.lower().replace("_", " ") in low:
                named_tabs.append(t)
        # Tabs named by recent external ledger events are also eligible.
        for ev in (ctx.recent_events or [])[-3:]:
            if isinstance(ev, dict) and ev.get("cause") == "external":
                for cand_key in (ev.get("key"), ev.get("app")):
                    if cand_key is not None and str(cand_key) in tabs and str(cand_key) not in named_tabs:
                        named_tabs.append(str(cand_key))
        relevant_tabs = set(named_tabs) | ({active_tab} if active_tab else set())
    else:
        relevant_tabs = set()

    def _eligible(el: dict) -> bool:
        if world != "BrowserWorld":
            return True
        eid = str(el.get("id") or "")
        tab = eid.split(".", 1)[0] if "." in eid else ""
        return tab in relevant_tabs

    iw, istems = _relevant_tokens(norm)
    eligible_els = [e for e in elements if _eligible(e) and _safe_control_v2(e)]
    clickable = [
        e for e in eligible_els
        if "click" in (e.get("actions") or []) or e.get("role") in _INTERACTIVE_ROLES
    ]
    focused = str(state.get("focused_id") or "")
    matched = [e for e in clickable if _has_lexical_overlap(e, iw, istems)]
    if focused:
        for e in clickable:
            if str(e.get("id")) == focused and e not in matched:
                matched.append(e)
    # If the instruction gives no lexical hook at all (e.g. "click the button"),
    # fall back to every safe clickable on the eligible surfaces.
    use_clicks = matched if matched else clickable
    for el in use_clicks:
        out.append({"op": "click", "element_id": str(el.get("id"))})

    payloads = extract_text_v2(raw)
    text_targets = [
        e for e in eligible_els
        if e.get("role") in _TEXT_ROLES
        and (not e.get("actions") or "type" in (e.get("actions") or []))
    ]
    matched_text = [e for e in text_targets if _has_lexical_overlap(e, iw, istems)]
    if focused:
        for e in text_targets:
            if str(e.get("id")) == focused and e not in matched_text:
                matched_text.append(e)
    use_text = matched_text if matched_text else text_targets
    if payloads:
        for el in use_text:
            for text in payloads:
                out.append({"op": "type", "text": text, "element_id": str(el.get("id"))})

    out.append({"op": "press", "key": "Enter"})
    out.append({"op": "press", "key": "Escape"})
    for amt in scroll_amounts:
        out.append({"op": "scroll", "direction": "down", "amount": int(amt)})
        out.append({"op": "scroll", "direction": "up", "amount": int(amt)})

    apps: list[str] = []

    def add_app(value: Any) -> None:
        a = _normalise_app(value)
        if a and a not in apps:
            apps.append(a)

    if world == "BrowserWorld":
        for t in tabs:
            add_app(t)
        # non-tab app names are not surfaces in BrowserWorld
    else:
        add_app(state.get("app"))
        for w in state.get("windows") or []:
            if isinstance(w, dict):
                add_app(w.get("app"))
        for k in (ctx.key_revs or {}).keys():
            add_app(k)
        for e in ctx.recent_events or []:
            if isinstance(e, dict):
                add_app(e.get("app"))
                add_app(e.get("key"))
        if known_apps is not None:
            for a in known_apps:
                add_app(a)
        else:
            for a in _DEFAULT_KNOWN_APPS:
                if a in iw:
                    add_app(a)
    for app in apps:
        out.append({"op": "open_app", "app": app})
        out.append({"op": "focus_window", "app": app})

    has_window_state = bool(state.get("window") or state.get("windows"))
    if has_window_state and (_WINDOW_CUE.search(raw) or _WINDOW_CUE.search(norm)):
        for where in ("left", "right", "fill", "center"):
            out.append({"op": "set_window", "where": where})

    recent_transitions = ctx.recent_transitions or []
    history = state.get("history") or []
    undoable = any(isinstance(t, dict) and t.get("verified") for t in recent_transitions)
    if not undoable:
        undoable = any(
            isinstance(h, dict) and h.get("verified")
            and str(h.get("op") or "") not in ("wait", "ask", "done", "undo")
            for h in history
        )
    if world != "BrowserWorld" and (undoable or _UNDO_CUE.search(raw) or _UNDO_CUE.search(norm)):
        out.append({"op": "undo"})

    out.append({"op": "ask", "question": ASK_QUESTION})
    out.append({"op": "done"})

    seen: set[str] = set()
    unique: list[dict] = []
    for c in out:
        if validate_action(c):
            continue
        key = json.dumps(c, sort_keys=True, separators=(",", ":"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)
    return unique


# -- v2 feature extraction ----------------------------------------------------

_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:,|;|\band\s+then\b|\bthen\b|\bafter\s+that\b|\band\b)\s*", re.IGNORECASE)
_KNOWN_APP_WORDS_V2 = frozenset(_DEFAULT_KNOWN_APPS) | {"photos", "messages", "music", "slack", "zoom"}
_V1_LEDGER_PREFIXES = (
    "delta_", "last_", "last_event", "last_trans", "cand_eid_just_", "any_element_",
    "num_touched_", "key_rev_",
)
_CONTINUATION_PAIRS = frozenset({
    ("type", "press"), ("type", "click"), ("type", "done"), ("click", "type"),
    ("click", "press"), ("click", "click"), ("open_app", "type"), ("open_app", "click"),
    ("focus_window", "type"), ("focus_window", "click"), ("scroll", "click"),
    ("press", "done"), ("press", "click"), ("focus_window", "press"),
})


def _is_v1_ledger_feature(name: str) -> bool:
    if name.startswith(_V1_LEDGER_PREFIXES):
        return True
    return "cand_key" in name


def _instruction_profile(instruction: str) -> dict:
    raw = str(instruction or "")
    norm = normalize_asr_text(raw)
    raw_low = raw.lower()
    rwords = _WORD.findall(raw_low)
    nwords = _WORD.findall(norm)
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(norm) if c.strip()]
    first = clauses[0] if clauses else norm
    fw = set(_WORD.findall(first))
    lw = set(_WORD.findall(" ".join(clauses[1:]))) if len(clauses) > 1 else set()
    groups = sorted({name for name, pat in _INTENT_GROUPS if pat.search(norm)})
    groups_raw = sorted({name for name, pat in _INTENT_GROUPS if pat.search(raw_low)})
    baseline = re.sub(r"\s+", " ", _NON_WORD_V2.sub(" ", raw_low)).strip()
    return {
        "raw": raw,
        "norm": norm,
        "rwords": rwords,
        "nwords": nwords,
        "rw": set(rwords),
        "nw": set(nwords),
        "nstems": {_stem(w) for w in nwords},
        "clauses": clauses,
        "fw": fw,
        "lw": lw,
        "groups": groups,
        "groups_raw": groups_raw,
        "changed": bool(norm != baseline),
        "negated": bool(_NEGATION_RE.search(norm)),
    }


def _claimed_tabs(norm: str, tabs: list[str]) -> list[str]:
    out: list[str] = []
    for t in tabs:
        low = t.lower()
        if low in norm or low.replace("_", " ") in norm:
            out.append(t)
    return out


def _state_profile(state: dict, ip: dict | None = None) -> dict:
    state = state if isinstance(state, dict) else {}
    world = _world_kind(state)
    windows = [w for w in (state.get("windows") or []) if isinstance(w, dict)]
    tabs = _browser_tabs(state) if world == "BrowserWorld" else []
    active_tab = _active_tab(state, tabs) if tabs else None
    open_surfaces: set[str] = set()
    if world == "BrowserWorld":
        open_surfaces = set(tabs) | {"browser"}
    elif world == "MultiAppWorld":
        for w in windows:
            a = str(w.get("app") or "").lower()
            if a:
                open_surfaces.add(a)
    else:
        a = str(state.get("app") or "").lower()
        if a:
            open_surfaces.add(a)
    elements = [e for e in (state.get("elements") or []) if isinstance(e, dict)]
    elmap = {str(e.get("id")): e for e in elements}
    named_tabs = _claimed_tabs(ip["norm"], tabs) if (ip and tabs) else []
    named_apps: list[str] = []
    if ip:
        for a in sorted(_KNOWN_APP_WORDS_V2):
            if re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", ip["norm"]):
                named_apps.append(a)
    lex: dict[str, int] = {}
    if ip is not None:
        iw, istems = ip["nw"], ip["nstems"]
        for e in elements:
            toks = _element_words(e)
            lex[str(e.get("id"))] = len(toks & iw) + len({_stem(t) for t in toks} & istems)
    return {
        "state": state,
        "world": world,
        "windows": windows,
        "tabs": tabs,
        "active_tab": active_tab,
        "open_surfaces": open_surfaces,
        "elements": elements,
        "elmap": elmap,
        "named_tabs": named_tabs,
        "named_apps": named_apps,
        "lex": lex,
        "max_lex": max(lex.values()) if lex else 0,
    }


def _candidate_surface(candidate: dict, sp: dict) -> tuple[str, str, dict | None]:
    """Return (surface_key, op, element_or_None) for a candidate."""
    op = str(candidate.get("op") or "")
    eid = candidate.get("element_id")
    el = sp["elmap"].get(str(eid)) if eid else None
    if eid and "." in str(eid):
        surf = str(eid).split(".", 1)[0].lower()
    elif op in ("open_app", "focus_window"):
        surf = _normalise_app(candidate.get("app"))
    else:
        surf = _normalise_app(sp["state"].get("app"))
    return surf, op, el


def _candidate_words_v2(candidate: dict, el: dict | None) -> set[str]:
    cw: set[str] = set()
    eid = candidate.get("element_id")
    if eid:
        cw |= set(words(str(eid).replace(".", " ").replace("_", " ").replace("-", " ")))
    if el:
        cw |= set(words(str(el.get("label") or "")))
    for k, v in candidate.items():
        if k in ("op", "element_id", "question"):
            continue
        if isinstance(v, str) and v:
            cw |= set(words(v))
    return cw


def _world_pred_view(world_pred: Any) -> dict | None:
    """Read only the scalar prediction fields (never deep-copy next-state blobs)."""
    if world_pred is None:
        return None
    if isinstance(world_pred, dict):
        d = world_pred
        undo = d.get("undo") if isinstance(d.get("undo"), dict) else {}
        flags = d.get("risk_flags")
        if not isinstance(flags, list):
            flags = []
        return {
            "p_ok": float(d.get("p_ok", 0.0) or 0.0),
            "p_changed": float(d.get("p_changed", 0.0) or 0.0),
            "hard_blocked": bool(d.get("hard_blocked", False)),
            "delta_class": str(d.get("predicted_delta_class") or d.get("delta_class") or "unknown"),
            "undo_class": str(undo.get("undo_class") or d.get("undo_class") or "unknown"),
            "p_reversible": float(undo.get("p_reversible", d.get("p_reversible", 0.0)) or 0.0),
            "p_external_interference": float(
                undo.get("p_external_interference", d.get("p_external_interference", 0.0)) or 0.0),
            "risk_flags": [str(x) for x in flags][:4],
        }
    try:
        undo_obj = getattr(world_pred, "undo", None)
        flags_obj = getattr(world_pred, "risk_flags", None)
        if not isinstance(flags_obj, (list, tuple)):
            flags_obj = []
        return {
            "p_ok": float(getattr(world_pred, "p_ok", 0.0) or 0.0),
            "p_changed": float(getattr(world_pred, "p_changed", 0.0) or 0.0),
            "hard_blocked": bool(getattr(world_pred, "hard_blocked", False)),
            "delta_class": str(getattr(world_pred, "predicted_delta_class", None)
                               or getattr(world_pred, "delta_class", None) or "unknown"),
            "undo_class": str(getattr(undo_obj, "undo_class", None)
                              or getattr(world_pred, "undo_class", None) or "unknown"),
            "p_reversible": float(getattr(undo_obj, "p_reversible", 0.0) or 0.0),
            "p_external_interference": float(
                getattr(undo_obj, "p_external_interference", 0.0) or 0.0),
            "risk_flags": [str(x) for x in flags_obj][:4],
        }
    except Exception:
        return None


def _v2_world_dyn_features(ip: dict, sp: dict, candidate: dict, surf: str, op: str,
                           world_pred: Any) -> dict[str, float]:
    f: dict[str, float] = {}

    def add(name: str, value: float = 1.0) -> None:
        if name:
            f[name] = f.get(name, 0.0) + float(value)

    view = _world_pred_view(world_pred)
    if view is not None:
        add("world_dyn:p_ok", view["p_ok"])
        add("world_dyn:p_changed", view["p_changed"])
        add("world_dyn:p_ok_bucket:%d" % min(4, int(view["p_ok"] * 5.0)))
        add("world_dyn:p_changed_bucket:%d" % min(4, int(view["p_changed"] * 5.0)))
        if view["hard_blocked"]:
            add("world_dyn:hard_blocked")
        add("world_dyn:delta_class:" + _slug_token(view["delta_class"]))
        add("world_dyn:undo_class:" + _slug_token(view["undo_class"]))
        add("world_dyn:p_reversible", view["p_reversible"])
        add("world_dyn:p_external_interference", view["p_external_interference"])
        if view["p_reversible"] >= 0.5:
            add("world_dyn:reversible")
        for flag in view["risk_flags"][:4]:
            add("world_dyn:risk_flag:" + _slug_token(flag))
        return f
    # Lightweight deterministic safe-world hints (no world model attached).
    if sp["world"] == "BrowserWorld" and op == "undo":
        add("world_dyn:browser_undo_unsupported")
    if op in ("click", "type") and surf and surf not in sp["open_surfaces"]:
        add("world_dyn:target_unopened")
    if op == "scroll" and candidate.get("direction") == "up" and int(sp["state"].get("scroll", 0) or 0) == 0:
        add("world_dyn:scroll_at_edge")
    if op == "open_app" and _normalise_app(candidate.get("app")) in sp["open_surfaces"]:
        add("world_dyn:open_app_already_open")
    if op == "focus_window":
        active = sp["active_tab"] if sp["world"] == "BrowserWorld" else _normalise_app(sp["state"].get("app"))
        if _normalise_app(candidate.get("app")) == active:
            add("world_dyn:focus_already_active")
    return f


def _v2_ledger_features(ip: dict, sp: dict, candidate: dict, ctx: LedgerContext) -> dict[str, float]:
    f: dict[str, float] = {}

    def add(name: str, value: float = 1.0) -> None:
        if name:
            f[name] = f.get(name, 0.0) + float(value)

    v1 = candidate_features_v1(ip["raw"], sp["state"], candidate, ctx)
    for k, v in v1.items():
        if _is_v1_ledger_feature(k):
            add("ledger:" + k, v)

    state = sp["state"]
    op = str(candidate.get("op") or "")
    key = _target_key(candidate, state)
    key_revs = ctx.key_revs or {}
    max_rev = max([int(v) for v in key_revs.values()] or [0])
    krev = int(key_revs.get(key, 0)) if key else 0
    if key and 0 < krev < max_rev:
        add("ledger:stale_target_rev")
    if key and key_revs.get(key) is not None and krev == max_rev and max_rev > 0:
        add("ledger:target_key_latest")

    events = ctx.recent_events or []
    if events:
        last_ev = events[-1] if isinstance(events[-1], dict) else {}
        if last_ev.get("cause") == "external":
            add("ledger:external_event")
            evkey = _normalise_app(last_ev.get("key") or last_ev.get("app") or "")
            if evkey and key and evkey == key:
                add("ledger:external_same_key")
                add("ledger:external_same_key_op:" + _slug_token(op))
            elif evkey:
                add("ledger:external_other_key")
            else:
                add("ledger:external_no_key")

    transitions = ctx.recent_transitions or []
    last_tr = transitions[-1] if transitions and isinstance(transitions[-1], dict) else {}
    if last_tr and last_tr.get("verified"):
        lop = str(last_tr.get("op") or "")
        tr_eid = last_tr.get("element_id")
        if tr_eid and "." in str(tr_eid):
            tr_key = str(tr_eid).split(".", 1)[0].lower()
        else:
            tr_key = _normalise_app(last_tr.get("app") or state.get("app"))
        same_key = bool(key and tr_key and key == tr_key)
        add("ledger:last_verified_op:" + _slug_token(lop))
        if same_key:
            add("ledger:last_verified_same_key")
        if (lop, op) in _CONTINUATION_PAIRS:
            add("ledger:multistep_continuation")
            add("ledger:multistep_%s_%s" % (_slug_token(lop), _slug_token(op)))
            if same_key:
                add("ledger:multistep_continuation_same_key")
    return f


def _v2_base_features(ip: dict, sp: dict, candidate: dict) -> dict[str, float]:
    f: dict[str, float] = {}

    def add(name: str, value: float = 1.0) -> None:
        if name:
            f[name] = f.get(name, 0.0) + float(value)

    state = sp["state"]
    world = sp["world"]
    op = str(candidate.get("op") or "")
    surf, op, el = _candidate_surface(candidate, sp)
    eid = str(candidate.get("element_id") or "")
    cw = _candidate_words_v2(candidate, el)

    add("bias")
    add("op:" + op)
    rw = ip["rw"]
    nw = ip["nw"]
    for tok in sorted(rw)[:24]:
        add("w:" + tok)
    for stw in sorted({_stem(t) for t in rw})[:24]:
        add("st:" + stw)
    for tok in sorted(cw)[:16]:
        add("c:" + tok)
    for stw in sorted({_stem(t) for t in cw})[:16]:
        add("cst:" + stw)
    if el:
        for tri in sorted(_char_trigrams(str(el.get("label") or "")))[:20]:
            add("c3:" + tri)
    shared = rw & cw
    shared_st = {_stem(t) for t in rw} & {_stem(t) for t in cw}
    for tok in sorted(shared)[:10]:
        add("ov:tok:" + tok)
    for stw in sorted(shared_st)[:10]:
        add("ov:stem:" + stw)
    if shared or shared_st:
        add("ov:any")
    add("ov:count:%d" % min(4, len(shared | shared_st)))
    add("ov:ratio:%d" % int(round(len(shared) / max(1, len(rw)) * 4)))

    for g in ip["groups"]:
        add("grp:" + g)
        add("grp_op:%s:%s" % (g, _slug_token(op)))
    if not ip["groups"]:
        add("grp:none")

    # ---- state / candidate surface ----------------------------------------
    add("state:world:" + world)
    app_now = _normalise_app(state.get("app"))
    if app_now:
        add("state:app:" + _slug_token(app_now))
    if sp["active_tab"]:
        add("state:active_tab:" + _slug_token(sp["active_tab"]))
    add("state:n_elements:%d" % min(5, len(sp["elements"]) // 8))
    if sp["tabs"]:
        add("state:tab_count:%d" % min(4, len(sp["tabs"])))
    scroll = int(state.get("scroll", 0) or 0)
    add("state:scroll_bucket:%d" % min(3, scroll // 100))
    if scroll == 0:
        add("state:scroll_zero")
    focused = str(state.get("focused_id") or "")
    if focused:
        add("state:has_focus")
    if eid and eid == focused:
        add("state:cand_focused")
    if surf:
        add("state:cand_surface:" + _slug_token(surf))
        add("state:cand_surface_is_active" if surf == (
            sp["active_tab"] if world == "BrowserWorld" else app_now
        ) else "state:cand_surface_not_active")
        add("state:cand_surface_open" if surf in sp["open_surfaces"]
            else "state:cand_surface_closed")
        if surf in sp["named_tabs"] or (surf in sp["named_apps"]):
            add("state:cand_surface_named")

    add("world:" + world)
    add("world:%s:%s" % (world, _slug_token(op)))

    for k in ("key", "direction", "where", "app"):
        if candidate.get(k):
            add("cand_surface:%s:%s" % (k, _slug_token(candidate.get(k))))
    if candidate.get("amount") is not None:
        add("cand_surface:amount:" + _slug_token(candidate.get("amount")))
    if el:
        add("cand_surface:role:" + _slug_token(el.get("role")))
        add("cand_surface:label_len:%d" % min(3, len(str(el.get("label") or "")) // 8))
    if eid:
        add("cand_surface:has_eid")
    if eid and "." in eid:
        add("cand_surface:tab_prefixed")
    if surf:
        add("cand_surface:surface:" + _slug_token(surf))
        if world == "BrowserWorld":
            add("cand_surface:tab:" + _slug_token(surf))
            add("cand_surface:tab_is_active" if surf == sp["active_tab"]
                else "cand_surface:tab_is_background")

    # ---- ASR-normalised tokens / overlap ----------------------------------
    if ip["changed"]:
        add("asr:changed")
    for tok in sorted(nw)[:24]:
        add("asr:tok:" + tok)
    for tok in sorted(nw & cw)[:10]:
        add("asr:ov:" + tok)
    if nw:
        partial = [t for t in nw if len(t) >= 3 and any(
            len(w) > len(t) and w.startswith(t) for w in cw)]
        for tok in sorted(partial)[:6]:
            add("asr:partial:" + tok)
    if ip["negated"]:
        add("asr:negated")

    # ---- compositional (first-clause) cues --------------------------------
    clauses = ip["clauses"]
    add("comp:clauses:%d" % min(4, len(clauses)))
    if len(clauses) > 1:
        fw = ip["fw"]
        lw = ip["lw"]
        fstems = {_stem(t) for t in fw}
        first_match = bool(fw & cw) or bool(fstems & {_stem(t) for t in cw})
        if first_match:
            add("comp:first_match")
            add("comp:first_op:" + _slug_token(op))
            for tok in sorted(fw & cw)[:8]:
                add("comp:first_ov:" + tok)
        if lw & cw and not first_match:
            add("comp:later_only")
        if lw & cw:
            add("comp:later_match")

    # ---- hard-negative cues ------------------------------------------------
    if world == "BrowserWorld" and sp["named_tabs"] and surf and op not in ("ask", "done"):
        if surf not in sp["named_tabs"]:
            add("neg:wrong_tab")
        if surf != sp["active_tab"] and surf not in sp["named_tabs"]:
            add("neg:tab_unmentioned")
    if world == "MultiAppWorld" and sp["named_apps"] and surf and op not in ("ask", "done"):
        if surf not in sp["named_apps"]:
            add("neg:wrong_app")
    if op == "open_app" and _normalise_app(candidate.get("app")) in sp["open_surfaces"]:
        add("neg:open_app_already_open")
    if op == "focus_window":
        active_here = sp["active_tab"] if world == "BrowserWorld" else app_now
        if _normalise_app(candidate.get("app")) == active_here:
            add("neg:focus_already_active")
    if op in ("click", "type") and surf and surf not in sp["open_surfaces"]:
        add("neg:target_closed")
    if eid and sp["lex"]:
        mine = sp["lex"].get(eid, 0)
        if mine < sp["max_lex"]:
            add("neg:not_best_lexical")
        elif mine >= sp["max_lex"] and mine > 0:
            add("neg:best_lexical")
    if not shared and op not in ("ask", "done"):
        add("neg:zero_overlap")
    return f


def _secure_values(state: dict) -> list[str]:
    out: list[str] = []
    for e in (state.get("elements") or []) if isinstance(state, dict) else []:
        if isinstance(e, dict) and e.get("secure") is True:
            v = e.get("value")
            if isinstance(v, str) and v:
                out.append(v)
    return out


def _safe_feature_check(features: dict[str, float], state: dict) -> None:
    """Hard assertion: no ``secure:true`` element value may enter features."""
    for v in _secure_values(state):
        if len(v) < 3:
            continue
        for k in features:
            if v in str(k):
                raise AssertionError("secure value leaked into a feature name")
        for val in features.values():
            if v in str(val):
                raise AssertionError("secure value leaked into a feature value")


def _candidate_features_v2_prepared(
    ip: dict, sp: dict, candidate: dict, ctx: LedgerContext, world_pred: Any,
    ablation: str,
) -> dict[str, float]:
    f = _v2_base_features(ip, sp, candidate)
    if ablation not in ("no_ledger", "surface_only"):
        f.update(_v2_ledger_features(ip, sp, candidate, ctx))
    if ablation not in ("no_world", "surface_only"):
        surf, op, _el = _candidate_surface(candidate, sp)
        f.update(_v2_world_dyn_features(ip, sp, candidate, surf, op, world_pred))
    out = {k: float(v) for k, v in f.items() if v}
    _safe_feature_check(out, sp["state"])
    return out


def candidate_features_v2(
    instruction: str,
    state: dict,
    candidate: dict,
    ledger_ctx: LedgerContext | dict | None = None,
    *,
    world_pred: Any = None,
    ablation: str = "none",
) -> dict[str, float]:
    """Namespaced sparse features for one (instruction, state, candidate).

    Namespaces: ``op:``/``w:``/``st:``/``c:``/``cst:``/``c3:``/``ov:``/``grp:``,
    ``state:``, ``world:``, ``cand_surface:``, ``asr:``, ``comp:``, ``neg:`` are
    always kept; ``ledger:`` is stripped by ``ablation`` in
    ``("no_ledger", "surface_only")`` and ``world_dyn:`` by ``ablation`` in
    ``("no_world", "surface_only")``.  ``world_pred`` is a
    ``WorldModelV0.TransitionPrediction`` (or ``to_dict``) or a compact dict;
    when omitted, lightweight safe-world hints are used instead.
    Never reads or hashes the ``value`` of a ``secure:true`` element.
    """
    if ablation not in GATE_V2_ABLATIONS:
        raise ValueError(f"unknown ablation {ablation!r}; expected {GATE_V2_ABLATIONS}")
    state = state if isinstance(state, dict) else {}
    candidate = candidate if isinstance(candidate, dict) else {}
    ctx = (
        ledger_ctx if isinstance(ledger_ctx, LedgerContext)
        else LedgerContext.from_dict(ledger_ctx if isinstance(ledger_ctx, dict) else None)
    )
    ip = _instruction_profile(instruction)
    sp = _state_profile(state, ip)
    return _candidate_features_v2_prepared(ip, sp, candidate, ctx, world_pred, ablation)

__all__ = [
    "words",
    "canonical_action",
    "canonical_label",
    "extract_text",
    "candidate_actions",
    "candidate_features",
    "LedgerContext",
    "ledger_context_from_ledger",
    "extract_text_v1",
    "candidate_actions_v1",
    "candidate_features_v1",
    "ASK_QUESTION",
    "GATE_V2_ABLATIONS",
    "normalize_asr_text",
    "candidate_actions_v2",
    "candidate_features_v2",
]
