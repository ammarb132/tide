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
]
