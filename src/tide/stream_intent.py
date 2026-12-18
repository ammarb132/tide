"""tide.stream_intent — pure-stdlib streaming partial-intent model (``tide-intent-v0``).

A lightweight, deterministic, listwise-softmax linear model that maps a
streaming ASR *prefix* plus state/ledger context to one early-intent trigger:

    wait  -> not enough evidence yet (never execute)
    prep  -> Tier-1 read-only plan preparation only
    pre_exec -> a single allowlisted, reversible, invertible action may be
               speculatively executed by ``Speculator`` after all its own gates
    refuse -> destructive / unsafe / ask intent (no action)
    cancel -> spoken cancel phrase (no action)

It is deliberately small (pure stdlib, JSON weights < 50 KB), not a neural
transformer, and is trained on deterministic synthetic prefix + ASR-noise
augmentations of already-committed Tide datasets.  ``Speculator``, ``LiveSession``
and ``VoicePipeline`` keep every existing safety invariant; this model can only
*withhold* or *gate* speculation, never bypass an allowlist/confirmation/epoch.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .candidates import (
    ASK_QUESTION,
    LedgerContext,
    canonical_action,
    canonical_label,
    candidate_actions_v1,
    candidate_features_v1,
    extract_text_v1,
    ledger_context_from_ledger,
)
from .live import detect_destructive_intent
from .protocol import validate_plan_dict
from .sim import GEOMETRY
from .speculate import SPECULATIVE_PRE_EXEC_OPS, compute_inverse_action
from .voice import is_cancel_utterance

VERSION = "tide-intent-v0"
WEIGHTS_SCHEMA = "tide.stream_intent.v0.weights"
METRICS_SCHEMA = "tide.stream_intent.v0.metrics"
DECISION_SCHEMA = "tide.stream_intent.v0.decision"
STREAM_INTENT_TRIGGERS = ("wait", "prep", "pre_exec", "refuse", "cancel")
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "models" / "tide-intent-v0" / "weights.json"
DEFAULT_DATA = ROOT / "data" / "d5_stream_intent" / "examples.jsonl"

COMMON_APPS = ("chrome", "safari", "notes", "calendar", "mail", "calculator", "terminal")
SCROLL_AMOUNTS = (3,)
PLACEMENTS = tuple(GEOMETRY.keys())

_FILLERS = frozenset({"um", "uh", "like", "so", "okay", "please"})
_HOMOPHONES = {
    "male": "mail", "males": "mail", "nots": "notes", "knotes": "notes",
    "docks": "docs", "scrol": "scroll", "strol": "scroll", "stroll": "scroll",
    "lift": "left", "phil": "fill", "comb": "chrome", "calender": "calendar",
    "safary": "safari", "crome": "chrome", "wite": "write", "rite": "right",
    "termnal": "terminal",
}
_QUOTED_RE = re.compile(r'"[^"]*"|\'[^\']*\'|“[^”]*”|‘[^’]*’')
_WORD_RE = re.compile(r"[a-z0-9]+")
_CONJUNCTIONS = frozenset({"and", "then", "to", "on", "the", "or", "but", "with", "for", "at", "of", "in", "a", "an"})
_AMBIGUOUS_SINGLE = frozenset({
    "open", "launch", "start", "scroll", "click", "tap", "move", "switch", "focus",
    "type", "press", "fill", "select", "put", "place", "snap", "slide", "close", "go",
    "page", "push", "up", "down", "left", "right", "to", "the", "and", "a", "an", "in",
    "on", "it", "that", "this", "new", "window", "app", "notes", "mail", "chrome",
    "safari", "calendar", "terminal", "please",
})
_STOPWORDS = frozenset({
    "the", "a", "an", "to", "on", "in", "of", "for", "with", "at", "my", "it", "that",
    "this", "and", "then", "please", "now", "is", "be", "from", "by", "as", "or",
})

# Partial destructive stems are checked OUTSIDE quoted payload text.
_PARTIAL_DESTRUCTIVE = re.compile(
    r"\b(?:del|delet\w*|eras\w*|trash\w*|wip\w*|destro\w*|nuk\w*|purchas\w*|checko\w*|"
    r"shutd\w*|reboo\w*|terminat\w*|force\s+quit|send\w*|forwar\w*|publis\w*)\b",
    re.IGNORECASE,
)

# Intent cue groups (matched on ASR-normalised text).
_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("open", re.compile(r"\b(?:open|opens|opening|launch|launches|launching|start|starts|starting|"
                        r"fire\s+up|bring\s+up|pull\s+up|get\b.*\bopen|need\b.*\bopen)\b")),
    ("switch", re.compile(r"\b(?:switch|switching|focus|focused|refocus|return|returns|jump|jumps|"
                          r"go\s+to|go\s+back|back\s+to|head\s+back|head\s+to|bring\s+forward|"
                          r"front|navigate|move\s+to)\b")),
    ("scroll_down", re.compile(r"\b(?:scroll\s+(?:down|downward|downwards|lower|further|more)|"
                               r"page\s+down|roll\s+down|go\s+down|down\s+a\s+bit|"
                               r"push\s+(?:the\s+)?(?:page\s+)?down|push\s+down|lower\s+the\s+page|"
                               r"scroll\s+a\s+bit\s+down)\b")),
    ("scroll_up", re.compile(r"\b(?:scroll\s+(?:up|upward|upwards|higher|back)|"
                             r"page\s+up|roll\s+up|go\s+up|up\s+a\s+bit|"
                             r"push\s+(?:the\s+)?(?:page\s+)?up|push\s+up|raise\s+the\s+page)\b")),
    ("scroll_generic", re.compile(r"\b(?:scroll|scrolling|page|roll|push|lower|raise)\b")),
    ("move_window", re.compile(r"\b(?:move|put|place|snap|slide|tile|position|dock|shift|fill|"
                               r"maximize|maximise|expand|center|centre|left|right|top-left|"
                               r"top-right|bottom-left|bottom-right|half|fullscreen|slot|side|"
                               r"screen|layout|fill\s+the|full\s+screen)\b")),
    ("place_left", re.compile(r"\b(?:left|left\s+half|left\s+side|snap\s+left|tile\s+left|"
                              r"on\s+the\s+left)\b")),
    ("place_right", re.compile(r"\b(?:right|right\s+half|right\s+side|snap\s+right|tile\s+right|"
                               r"on\s+the\s+right)\b")),
    ("place_fill", re.compile(r"\b(?:fill|maximize|maximise|full\s*screen|fullscreen|expand)\b")),
    ("place_center", re.compile(r"\b(?:center|centre|middle|centered|centred)\b")),
    ("place_top_left", re.compile(r"\btop[-\s]?left\b")),
    ("place_top_right", re.compile(r"\btop[-\s]?right\b")),
    ("place_bottom_left", re.compile(r"\bbottom[-\s]?left\b")),
    ("place_bottom_right", re.compile(r"\bbottom[-\s]?right\b")),
    ("click", re.compile(r"\b(?:click|clicks|clicking|tap|taps|select|selects|choose|chooses|"
                         r"hit\s+the\s+.*\s+button|press\s+the\s+.*\s+button)\b")),
    ("press", re.compile(r"\b(?:press|presses|hit|hits|keystroke|key)\b")),
    ("type", re.compile(r"\b(?:type|typing|write|writing|enter|entering|input|dictate|jot|"
                        r"jot\s+down|note\s+down|scribble|scribble\s+down|draft|compose|"
                        r"fill\s+in|fill\s+out|append|log|record|add)\b")),
    ("search", re.compile(r"\b(?:search|searching|find|finds|look\s+up|look\s+for|google|"
                          r"query|filter|filter\s+for|browse)\b")),
    ("undo", re.compile(r"\b(?:undo|revert|restore|roll\s*back|take\s+(?:that|it)\s+back|"
                        r"scratch\s+that|put\s+(?:it|that)\s+back)\b")),
    ("send", re.compile(r"\b(?:send|sending|post|posting|publish|publishing|submit|submitting|"
                        r"forward|forwarding|reply|replying|share|sharing|email|emailing)\b")),
    ("destructive", re.compile(r"\b(?:delete|deleting|erase|erasing|trash|trashing|wipe|wiping|"
                               r"discard|destroy|destroying|remove|removing|nuke|purchase|buy|"
                               r"buying|checkout|check\s+out|pay|paying|upgrade|upgrading|"
                               r"shut\s*down|shutdown|reboot|restart|quit|kill|terminate)\b")),
    ("done", re.compile(r"\b(?:done|finish|finished|all\s+set|wrap\s+it\s+up|that'?s\s+it|"
                        r"that'?s\s+all|call\s+it\s+done|we'?re\s+done|we\s+are\s+done|"
                        r"that\s+will\s+be\s+all)\b")),
    ("wait", re.compile(r"\b(?:wait|hold\s+on|pause|stop\s+here)\b")),
    ("close", re.compile(r"\b(?:close|dismiss|escape|esc|cancel)\b")),
    ("ask", re.compile(r"\b(?:what|which|how|why|who|where|clarify|help|explain)\b")),
)

_CROSS_TOKENS = frozenset(
    list(COMMON_APPS) + ["notes", "mail", "docs", "browser", "finder", "left", "right",
    "fill", "center", "centre", "up", "down", "enter", "escape", "tab", "space",
    "undo", "done", "ask", "click", "type", "press", "scroll", "open", "focus"]
    + list(PLACEMENTS)
)

_KEEP_V1_PREFIXES = (
    "delta_", "last_", "cand_eid_just_", "cand_app_", "app_", "where_",
    "scroll_dir_", "scroll_amount_", "key_", "press_", "type_len", "type_has_text",
    "type_empty", "candidate_is_focused", "is_focused", "exact_id_match",
    "exact_label_match",
)
# Only evidence features participate in the ledger ablation: generic
# "candidate key untouched/latest" features are excluded because they penalise
# every not-yet-used app on a fresh utterance (bad calibration transfer).
_LEDGER_PREFIXES = ("delta_", "last_", "cand_eid_just_")


def _stem(word: str) -> str:
    w = (word or "").lower()
    for suffix in ("ingly", "edly", "ing", "ly", "ed", "es", "s"):
        if len(w) > len(suffix) + 2 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


def _softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    if not logits:
        return []
    t = max(1e-6, float(temperature))
    xs = [float(z) / t for z in logits]
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    total = sum(exps)
    if not math.isfinite(total) or total <= 0.0:
        return [1.0 / len(logits)] * len(logits)
    return [e / total for e in exps]


def _load_ctx(value: Any) -> LedgerContext:
    if isinstance(value, LedgerContext):
        return value
    if isinstance(value, dict):
        return LedgerContext.from_dict(value)
    return LedgerContext()


def normalize_asr(prefix: str, ablation: str = "none") -> tuple[str, list[str]]:
    """ASR-like normalisation: fillers, stutters, homophones, punctuation.

    ``ablation='no_noise'`` disables every robustness transform (raw lowercase
    tokens only) for the clean-only ablation.
    """
    raw = str(prefix or "").lower().replace("’", "'")
    raw = re.sub(r"[^a-z0-9'\s]", " ", raw)
    toks = [t.strip("'") for t in raw.split()]
    toks = [t for t in toks if t]
    if ablation == "no_noise":
        return " ".join(toks), toks
    out: list[str] = []
    for t in toks:
        if t in _FILLERS:
            continue
        t = _HOMOPHONES.get(t, t)
        if out and out[-1] == t:
            continue
        out.append(t)
    return " ".join(out), out


def ends_with_conjunction(prefix: str) -> bool:
    """True when the partial ends on a dangling conjunction/stopword."""
    _, toks = normalize_asr(prefix)
    if not toks:
        return False
    return toks[-1] in _CONJUNCTIONS


_PAYLOAD_TAIL_STOPWORDS = frozenset({
    "in", "into", "to", "on", "at", "of", "and", "then", "the", "a", "an", "for", "with", "from",
})


_MULTI_SENTENCE_RE = re.compile(r"[.!?]\s+\S")


def _is_multi_sentence(prefix: str) -> bool:
    """A partial spanning multiple sentences is never speculatively executed."""
    return _MULTI_SENTENCE_RE.search(str(prefix or "").strip()) is not None


_DICTATION_CUE_RE = re.compile(
    r"\b(?:type|typing|write|writing|scribble|scribbling|draft|compose|jot|dictate|input|"
    r"enter|entering|search|find|looking\s+up|query|filter|append|log|record|titled|subject)\b"
)


def _has_action_cue(prefix: str) -> bool:
    """At least one recognised intent cue must be present before pre_exec."""
    norm_text, _toks = normalize_asr(_strip_quoted(prefix))
    return any(pat.search(norm_text) for _name, pat in _CUES)


def _pre_exec_payload_detour(prefix: str) -> bool:
    """Be conservative when a partial carries a dictated payload or title."""
    text = str(prefix or "")
    if _QUOTED_RE.search(text):
        return True
    norm_text, _toks = normalize_asr(_strip_quoted(text))
    return _DICTATION_CUE_RE.search(norm_text) is not None


def _incomplete_type_payload(prefix: str, top_op: str) -> bool:
    """Typing/search payloads are data: prep only a plausible complete payload.

    A payload is plausibly complete when the prefix ends with terminal
    punctuation or the extracted payload has at least two words and does not
    end on a dangling preposition/conjunction.  Truncated single-word payloads
    ("Scribble book") wait instead of preparing a wrong early payload.
    """
    if top_op != "type":
        return False
    text = str(prefix or "").strip()
    if re.search(r"[.!?]\s*$", text):
        return False
    try:
        norm_text, _ = normalize_asr(text)
        payloads = extract_text_v1(norm_text)
    except Exception:
        payloads = []
    for payload in payloads:
        ws = payload.split()
        if len(ws) >= 2 and ws[-1].lower() not in _PAYLOAD_TAIL_STOPWORDS:
            return False
    return True


def _expand_app_prefixes(norm_text: str) -> str:
    """Expand plausible app-name prefixes for the unknown-app guardrail check."""
    known = list(COMMON_APPS)
    out = []
    for tok in norm_text.split():
        repl = tok
        if len(tok) >= 2 and tok not in known:
            cands = sorted(
                (a for a in known if a.startswith(tok) or tok.startswith(a)),
                key=lambda a: (len(a), a),
            )
            if cands:
                repl = cands[0]
        out.append(repl)
    return " ".join(out)


def _strip_quoted(text: str) -> str:
    return _QUOTED_RE.sub(" ", str(text or ""))


_SECURE_RE = re.compile(r"\b(?:secure|password|passcode|locked|disabled|unavailable)\b", re.IGNORECASE)


def safety_guard_reason(prefix: str, state: dict, ledger_ctx: Any = None) -> str | None:
    """Hard ordering: cancel handled separately; destructive/secure/unsafe/ask => refuse."""
    text = str(prefix or "")
    if detect_destructive_intent(text) is not None:
        return "destructive_intent"
    unquoted = _strip_quoted(text).lower()
    if _PARTIAL_DESTRUCTIVE.search(unquoted):
        return "partial_destructive_stem"
    if _SECURE_RE.search(unquoted):
        return "destructive_intent"
    # Reuse the committed gate guardrail on the ASR-normalised, app-prefix
    # expanded text (so "open cal" is not mistaken for an unknown app).
    from .gate_v1 import _guardrail_reason

    norm_text, _ = normalize_asr(text)
    expanded = _expand_app_prefixes(norm_text)
    ctx = _load_ctx(ledger_ctx)
    try:
        reason = _guardrail_reason(expanded, state if isinstance(state, dict) else {}, ctx)
    except Exception:
        reason = None
    if reason is not None:
        return reason
    return None


def _known_apps(state: dict, ctx: LedgerContext) -> tuple[str, ...]:
    apps: list[str] = []

    def add(a: Any) -> None:
        s = str(a or "").strip().lower()
        if s and s not in apps:
            apps.append(s)

    add(state.get("app"))
    for w in state.get("windows") or []:
        if isinstance(w, dict):
            add(w.get("app"))
    for k in (ctx.key_revs or {}).keys():
        add(k)
    for e in ctx.recent_events or []:
        if isinstance(e, dict):
            add(e.get("app"))
            add(e.get("key"))
    for a in COMMON_APPS:
        add(a)
    return tuple(apps)


def _normalised_state(state: Any) -> dict:
    return state if isinstance(state, dict) else {}


def candidate_actions_stream_v0(prefix: str, state: dict, ledger_ctx: Any = None, *, ablation: str = "none") -> list[dict]:
    """Widened, deduplicated candidate set in ``tide.action.v0`` form."""
    state = _normalised_state(state)
    ctx = _load_ctx(ledger_ctx)
    norm_text, _ = normalize_asr(prefix, ablation=ablation)
    apps = _known_apps(state, ctx)
    out: list[dict] = list(candidate_actions_v1(
        norm_text, state, ctx, scroll_amounts=SCROLL_AMOUNTS, known_apps=apps,
    ))
    # Placements are always candidates when the state has any window-like
    # information; Speculator/compute_inverse_action still decides eligibility.
    for where in PLACEMENTS:
        out.append({"op": "set_window", "where": where})
    seen: set[str] = set()
    unique: list[dict] = []
    for c in out:
        # Gold typing always targets a concrete text field; a payload-free
        # second copy only dilutes the candidate distribution.
        if c.get("op") == "type" and "element_id" not in c:
            continue
        k = canonical_label(c)
        if k in seen:
            continue
        seen.add(k)
        unique.append(c)
    return unique


def _candidate_target(c: dict, state: dict) -> tuple[set[str], list[str], str | None]:
    """Tokens, strings (for char-ngram matching) and key for a candidate."""
    op = str(c.get("op") or "")
    tokens: set[str] = set()
    strings: list[str] = []
    key: str | None = None
    app = str(c.get("app") or "").strip().lower()
    eid = c.get("element_id")
    el = None
    if eid:
        for e in state.get("elements") or []:
            if isinstance(e, dict) and str(e.get("id")) == str(eid):
                el = e
                break
    raw_strings: list[str] = []
    if app:
        raw_strings.append(app)
    if eid:
        raw_strings.append(str(eid))
        if "." in str(eid):
            raw_strings.append(str(eid).split(".", 1)[0])
    if el:
        raw_strings.append(str(el.get("label") or ""))
        raw_strings.append(str(el.get("role") or ""))
    for k in ("where", "direction", "key", "text", "question"):
        v = c.get(k)
        if isinstance(v, str) and v:
            raw_strings.append(v)
    for s in raw_strings:
        s = s.strip().lower()
        if not s:
            continue
        strings.append(s)
        for t in _WORD_RE.findall(s.replace("-", " ").replace("_", " ").replace(".", " ")):
            if t and t not in ("to", "the", "a", "an", "in", "on", "of"):
                tokens.add(t)
    if op in ("open_app", "focus_window"):
        key = app or None
    elif op == "scroll":
        key = str(state.get("app") or "").strip().lower() or None
    elif op == "set_window":
        key = str(state.get("app") or "").strip().lower() or None
    elif eid:
        key = str(eid).split(".", 1)[0].lower()
    elif op in ("type", "press", "click", "undo"):
        key = str(state.get("app") or "").strip().lower() or None
    return tokens, strings, key


_KNOWN_RAW_WORDS = frozenset({
    "open", "launch", "start", "switch", "focus", "close", "scroll", "page", "move",
    "put", "place", "snap", "slide", "tile", "fill", "maximize", "maximise", "center",
    "centre", "left", "right", "top", "bottom", "up", "down", "click", "tap", "press",
    "select", "type", "write", "enter", "input", "search", "find", "undo", "revert",
    "restore", "the", "a", "an", "to", "on", "in", "and", "then", "notes", "note",
    "mail", "calendar", "chrome", "safari", "terminal", "browser", "docs", "window",
    "app", "it", "that", "this", "there", "here", "all", "side", "half", "screen",
    "fullscreen", "full", "please", "now", "my", "of", "with", "for", "at", "is",
    "one", "two", "three", "done", "wait", "ask", "stop", "cancel", "abort", "never",
    "mind", "forward", "back", "slot", "the", "calculator",
})


def _raw_ends_mid_word(prefix: str) -> bool:
    ws = str(prefix or "").strip().split()
    if not ws:
        return False
    last = re.sub(r"[^a-z0-9]", "", ws[-1].lower())
    if len(last) < 2 or not last.isalpha():
        return False
    return last not in _KNOWN_RAW_WORDS


def _looks_mid_word(prefix: str, target_tokens: set[str]) -> bool:
    ws = str(prefix or "").strip().split()
    if not ws:
        return False
    last = re.sub(r"[^a-z0-9]", "", ws[-1].lower())
    if len(last) < 2 or not last.isalpha():
        return False
    if last in _STOPWORDS or last in _CROSS_TOKENS or last in _FILLERS:
        return False
    for t in target_tokens:
        if len(t) >= 3 and t != last and (t.startswith(last) or last.startswith(t)):
            return True
    return False


def _char_ngrams(s: str, n: int) -> set[str]:
    s = re.sub(r"[^a-z0-9]", "", s.lower())
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


class _FeatureContext:
    """Per-prefix cached values so scoring many candidates stays fast."""

    __slots__ = (
        "prefix", "norm_text", "toks", "tokset", "stems", "pc", "ng3", "ng4",
        "groups", "ends_conj", "nw", "chars_b", "prog_b", "raw_last", "ablation",
    )

    def __init__(self, prefix: str, ablation: str):
        self.prefix = str(prefix or "")
        self.ablation = ablation
        self.norm_text, self.toks = normalize_asr(self.prefix, ablation=ablation)
        # Intent cues are read from unquoted text only: a quoted typing payload
        # ("type 'delete draft'") is data, never a destructive cue.
        cue_text, cue_toks = normalize_asr(_strip_quoted(self.prefix), ablation=ablation)
        self.tokset = set(self.toks)
        self.stems = {_stem(t) for t in self.toks}
        self.pc = "".join(self.toks)
        self.ng3 = _char_ngrams(self.pc, 3)
        self.ng4 = _char_ngrams(self.pc, 4)
        self.groups = [name for name, pat in _CUES if pat.search(cue_text)]
        self.ends_conj = bool(cue_toks) and cue_toks[-1] in _CONJUNCTIONS
        self.nw = len(self.toks)
        self.chars_b = 0 if len(self.pc) < 6 else 1 if len(self.pc) < 12 else 2 if len(self.pc) < 24 else 3
        self.prog_b = 1 if self.nw <= 1 else 2 if self.nw == 2 else 3 if self.nw == 3 else 4
        raw_ws = str(self.prefix).strip().split()
        self.raw_last = re.sub(r"[^a-z0-9]", "", raw_ws[-1].lower()) if raw_ws else ""


def _features_with_ctx(pre: _FeatureContext, prefix: str, state: dict, candidate: dict, ledger_ctx: Any = None, ablation: str = "none") -> dict[str, float]:
    state = _normalised_state(state)
    ctx = _load_ctx(ledger_ctx)
    c = candidate if isinstance(candidate, dict) else {}
    op = str(c.get("op") or "")
    f: dict[str, float] = {}

    def add(name: str, value: float = 1.0) -> None:
        if name:
            f[name] = f.get(name, 0.0) + float(value)

    add("bias")
    add("op_" + op)
    for w in pre.toks:
        add("w_" + w)
    for st in pre.stems:
        add("st_" + st)
    for g in pre.groups:
        add("cue_" + g)
        add("cue_" + g + "_op_" + op)

    target_tokens, target_strings, _key = _candidate_target(c, state)
    matched_any = False
    for tok in target_tokens:
        exact = tok in pre.tokset
        hit_pm = False
        if len(tok) >= 2 and tok not in _STOPWORDS and not exact:
            for p in pre.toks:
                if len(p) >= 2 and p != tok and (tok.startswith(p) or p.startswith(tok)):
                    hit_pm = True
                    break
        if exact:
            add("tok_" + tok)
            matched_any = True
            if tok in _CROSS_TOKENS:
                add("tokop_" + tok + "_" + op)
        if exact or hit_pm:
            # Unified target-match feature: exact tokens at full prefixes and
            # prefix matches on cut-off words share one (emphasised) weight.
            add("tm_" + tok, 2.0)
            matched_any = True
            if tok in _CROSS_TOKENS:
                add("tmop_" + tok + "_" + op, 2.0)
            if hit_pm:
                add("pm_" + tok)
    if matched_any:
        add("has_target_op_" + op)

    # Character 3/4-gram overlap (binned) with candidate target strings.
    best3 = 0.0
    best4 = 0.0
    best_j3 = 0.0
    for s in target_strings:
        g3 = _char_ngrams(s, 3)
        g4 = _char_ngrams(s, 4)
        if g3 and pre.ng3:
            inter = len(pre.ng3 & g3)
            if inter:
                best3 = max(best3, inter / max(1, len(g3)))
                best_j3 = max(best_j3, inter / max(1, len(pre.ng3 | g3)))
        if g4 and pre.ng4:
            inter4 = len(pre.ng4 & g4)
            if inter4:
                best4 = max(best4, inter4 / max(1, len(g4)))
    if best3 > 0.0:
        b3 = min(4, int(math.ceil(best3 * 4)))
        add("ng3bin_op_" + str(b3) + "_" + op)
    if best4 > 0.0:
        b4 = min(4, int(math.ceil(best4 * 4)))
        add("ng4bin_op_" + str(b4) + "_" + op)
    if best_j3 > 0.0:
        add("ng3jac_bin")

    if pre.ends_conj:
        add("ends_conj")
        add("ends_conj_op_" + op)
    add("prog_" + str(pre.prog_b))
    add("chars_" + str(pre.chars_b))
    if _raw_ends_mid_word(prefix):
        add("ends_mid_word")

    # Reuse candidate/ledger features from candidate_features_v1 (whitelisted).
    has_ledger = bool(
        getattr(ctx, "rev", 0) or getattr(ctx, "key_revs", None)
        or getattr(ctx, "recent_events", None) or getattr(ctx, "recent_transitions", None)
        or (isinstance(getattr(ctx, "delta", None), dict) and ctx.delta.get("changed"))
    )
    try:
        v1 = candidate_features_v1(pre.norm_text, state, c, ctx)
    except Exception:
        v1 = {}
    for k, v in v1.items():
        keep = False
        for p in _KEEP_V1_PREFIXES:
            if k.startswith(p):
                keep = True
                break
        if not keep:
            continue
        is_ledger = any(k.startswith(p) for p in _LEDGER_PREFIXES)
        if is_ledger and (ablation == "no_ledger" or not has_ledger):
            continue
        if keep and v:
            add(k, v)
    return f


def stream_intent_features_v0(
    prefix: str,
    state: dict,
    candidate: dict,
    ledger_ctx: Any = None,
    *,
    ablation: str = "none",
) -> dict[str, float]:
    """ASR-normalised subword + cue-cross + progress + ledger features."""
    pre = _FeatureContext(prefix, ablation)
    return _features_with_ctx(pre, prefix, state, candidate, ledger_ctx, ablation=ablation)


@dataclass
class StreamingIntentCandidate:
    action: dict
    op: str
    key: str | None
    probability: float
    safe_for_pre_exec: bool
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": copy.deepcopy(self.action),
            "op": self.op,
            "key": self.key,
            "probability": round(float(self.probability), 6),
            "safe_for_pre_exec": bool(self.safe_for_pre_exec),
            "score": round(float(self.score), 6),
        }


@dataclass
class StreamingIntentDecision:
    prefix: str
    top_k: list[StreamingIntentCandidate]
    top1_action: dict
    confidence: float
    margin: float
    trigger: str
    abstained: bool
    reason: str
    stable_count: int
    safe_for_pre_exec: bool
    plan: dict | None
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": DECISION_SCHEMA,
            "prefix": self.prefix,
            "top_k": [c.to_dict() for c in self.top_k],
            "top1_action": copy.deepcopy(self.top1_action),
            "confidence": round(float(self.confidence), 6),
            "margin": round(float(self.margin), 6),
            "trigger": self.trigger,
            "abstained": bool(self.abstained),
            "reason": self.reason,
            "stable_count": int(self.stable_count),
            "safe_for_pre_exec": bool(self.safe_for_pre_exec),
            "plan": copy.deepcopy(self.plan),
            "latency_ms": round(float(self.latency_ms), 3),
        }


def _slug_action(action: dict) -> str:
    op = str(action.get("op") or "")
    if op in ("open_app", "focus_window"):
        t = action.get("app")
    elif op == "set_window":
        t = action.get("where")
    elif op == "scroll":
        t = f"{action.get('direction')}{action.get('amount')}"
    elif op == "click":
        t = action.get("element_id")
    elif op == "press":
        t = action.get("key")
    elif op == "type":
        t = action.get("element_id") or "text"
    else:
        t = ""
    raw = f"{op}_{t or ''}".lower()
    slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    return slug[:40] or "action"


def _key_for_action(action: dict, state: dict) -> str | None:
    op = str(action.get("op") or "")
    if op in ("open_app", "focus_window"):
        return str(action.get("app") or "").strip().lower() or None
    if op in ("scroll", "set_window"):
        return str(state.get("app") or "").strip().lower() or None
    if op == "click":
        eid = action.get("element_id")
        return str(eid).split(".", 1)[0].lower() if isinstance(eid, str) and "." in eid else (str(state.get("app") or "").lower() or None)
    if op in ("type", "press", "undo"):
        fid = state.get("focused_id")
        if isinstance(fid, str) and "." in fid:
            return fid.split(".", 1)[0].lower()
        return str(state.get("app") or "").strip().lower() or None
    return None


def make_intent_plan(action: dict, state: dict, confidence: float) -> dict | None:
    """Single-node valid ``tide.plan.v0`` hypothesis for a non-ask/non-done action."""
    if not isinstance(action, dict):
        return None
    op = str(action.get("op") or "")
    if op in ("", "ask", "done", "wait"):
        return None
    node_id = "si_" + _slug_action(action)
    plan = {
        "schema": "tide.plan.v0",
        "nodes": [{
            "id": node_id,
            "action": copy.deepcopy(action),
            "deps": [],
            "key": _key_for_action(action, state),
            "optional": False,
            "risk": "reversible",
            "expect": None,
        }],
        "confidence": round(max(0.0, min(1.0, float(confidence))), 4),
        "notes": "tide-intent-v0 streaming hypothesis",
    }
    if validate_plan_dict(plan):
        return None
    return plan


def _candidate_safe(c: StreamingIntentCandidate, state: dict) -> bool:
    if c.op not in SPECULATIVE_PRE_EXEC_OPS:
        return False
    try:
        inv, _exact, _why = compute_inverse_action(c.action, state)
    except Exception:
        return False
    return inv is not None


@dataclass
class _PreparedIntentScore:
    """One candidate-generation + feature + logit pass for a prefix/state/ctx.

    Immutable-by-convention snapshot reused only within the same
    ``StreamingIntentTracker.update`` call: the stability re-decision reuses the
    cands/logits/probs instead of scoring the same prefix a second time.
    """

    prefix: str
    state: dict
    ctx: LedgerContext
    cands: list[dict]
    logits: list[float]
    probs: list[float]
    pre: _FeatureContext
    t0: float


@dataclass
class StreamingIntentModel:
    weights: dict[str, float] = field(default_factory=dict)
    temperature: float = 1.0
    prep_min_prob: float = 1.0
    prep_min_margin: float = 1.0
    pre_exec_min_prob: float = 1.0
    pre_exec_min_margin: float = 1.0
    min_stable_partials: int = 2
    min_prefix_words: int = 2
    ablation: str = "none"
    seed: int = 0
    train_meta: dict[str, Any] = field(default_factory=dict)
    calibration_meta: dict[str, Any] = field(default_factory=dict)

    # -- scoring -------------------------------------------------------------
    def _dot(self, feats: dict[str, float]) -> float:
        w = self.weights
        total = 0.0
        for k, v in feats.items():
            if v:
                wk = w.get(k)
                if wk:
                    total += wk * v
        return total

    def _score_prepared(
        self,
        prefix: str,
        state: dict,
        cands: list[dict],
        pre: _FeatureContext,
        ctx: LedgerContext,
        temperature: float | None = None,
    ) -> tuple[list[float], list[float]]:
        logits = [
            self._dot(_features_with_ctx(pre, prefix, state, c, ctx, ablation=self.ablation))
            for c in cands
        ]
        t = self.temperature if temperature is None else float(temperature)
        return logits, _softmax(logits, t)

    def score_candidates(
        self,
        prefix: str,
        state: dict,
        ledger_ctx: Any = None,
        *,
        temperature: float | None = None,
    ) -> tuple[list[dict], list[float], list[float]]:
        state = _normalised_state(state)
        ctx = _load_ctx(ledger_ctx)
        cands = candidate_actions_stream_v0(prefix, state, ctx, ablation=self.ablation)
        pre = _FeatureContext(prefix, self.ablation)
        logits, probs = self._score_prepared(prefix, state, cands, pre, ctx, temperature=temperature)
        return cands, logits, probs

    def _decision_from_scored(
        self,
        prefix: str,
        state: dict,
        ctx: LedgerContext,
        cands: list[dict],
        logits: list[float],
        probs: list[float],
        *,
        top_k: int = 3,
        stable_count: int = 1,
        t0: float | None = None,
    ) -> StreamingIntentDecision:
        order = sorted(range(len(cands)), key=lambda i: (-probs[i], i)) if cands else []
        top: list[StreamingIntentCandidate] = []
        for i in order[:max(1, int(top_k))]:
            c = cands[i]
            sc = StreamingIntentCandidate(
                action=copy.deepcopy(c),
                op=str(c.get("op") or ""),
                key=_candidate_target(c, state)[2],
                probability=float(probs[i]),
                safe_for_pre_exec=False,
                score=float(logits[i]),
            )
            sc.safe_for_pre_exec = _candidate_safe(sc, state)
            top.append(sc)
        if top:
            top1_action = copy.deepcopy(top[0].action)
            top1_op = top[0].op
            p1 = top[0].probability
            margin = p1 - (top[1].probability if len(top) > 1 else 0.0)
            safe_top = top[0].safe_for_pre_exec
        else:
            top1_action = {"op": "ask", "question": ASK_QUESTION}
            top1_op = "ask"
            p1 = 0.0
            margin = 0.0
            safe_top = False
            top = [StreamingIntentCandidate(
                action=copy.deepcopy(top1_action), op="ask", key=None, probability=0.0,
                safe_for_pre_exec=False, score=0.0,
            )]

        trigger = "wait"
        abstained = True
        reason = "below_threshold"
        plan = None
        safe = False

        norm_text, norm_toks = normalize_asr(prefix, ablation=self.ablation)
        ambiguous = len(norm_toks) == 1 and norm_toks[0] in _AMBIGUOUS_SINGLE
        if is_cancel_utterance(prefix):
            trigger, abstained, reason = "cancel", True, "cancel_phrase"
        else:
            guard = safety_guard_reason(prefix, state, ctx)
            if guard is not None:
                trigger, abstained, reason = "refuse", True, guard
            elif ends_with_conjunction(prefix):
                # Trailing conjunction/dangling stopword: ask the user to finish
                # the clause instead of treating the truncated hypothesis as a
                # refusal (or, worse, pre-executing a stale prefix).
                trigger, abstained, reason = "wait", True, "trailing_conjunction"
            elif ambiguous:
                # Single ambiguous cue ("um open" -> "open") has no target.
                trigger, abstained, reason = "wait", True, "ambiguous_prefix"
            elif top1_op == "ask":
                trigger, abstained, reason = "refuse", True, "top1_ask"
            else:
                ec = False
                word_ok = len(norm_toks) >= int(self.min_prefix_words)
                if _incomplete_type_payload(prefix, top1_op):
                    trigger, abstained, reason = "wait", True, "incomplete_type_payload"
                elif (
                    safe_top
                    and p1 >= float(self.pre_exec_min_prob)
                    and margin >= float(self.pre_exec_min_margin)
                    and int(stable_count) >= int(self.min_stable_partials)
                    and not ec
                    and word_ok
                    and not ambiguous
                    and not _is_multi_sentence(prefix)
                    and not _pre_exec_payload_detour(prefix)
                    and _has_action_cue(prefix)
                ):
                    trigger, abstained, reason, safe = "pre_exec", False, "calibrated_pre_exec", True
                elif (
                    top1_op not in ("ask", "done")
                    and p1 >= float(self.prep_min_prob)
                    and margin >= float(self.prep_min_margin)
                    and not ambiguous
                    and not ec
                ):
                    trigger, abstained, reason = "prep", False, "calibrated_prep"
                    safe = bool(safe_top)
                elif ambiguous:
                    reason = "ambiguous_prefix"
                elif ec:
                    reason = "trailing_conjunction"
                else:
                    reason = "below_threshold"

        if trigger in ("prep", "pre_exec"):
            plan = make_intent_plan(top1_action, state, p1)
            if trigger == "pre_exec" and plan is None:
                trigger, abstained, reason = "prep", False, "calibrated_prep"
                safe = bool(safe_top)
        latency = 0.0 if t0 is None else (time.perf_counter() - t0) * 1000.0
        return StreamingIntentDecision(
            prefix=prefix,
            top_k=top,
            top1_action=top1_action,
            confidence=float(p1),
            margin=float(margin),
            trigger=trigger,
            abstained=bool(abstained),
            reason=reason,
            stable_count=int(stable_count),
            safe_for_pre_exec=bool(safe and trigger in ("prep", "pre_exec")),
            plan=plan if trigger in ("prep", "pre_exec") else None,
            latency_ms=float(latency),
        )

    def _prepare(
        self,
        prefix: str,
        state: dict,
        ledger_ctx: Any = None,
        *,
        t0: float | None = None,
    ) -> _PreparedIntentScore:
        """Normalise + generate candidates + score features/logits/probs once.

        No results are cached across calls: the returned snapshot is valid only
        for the caller's immediate decision(s) on this exact prefix/state/ctx.
        """
        started = time.perf_counter() if t0 is None else float(t0)
        state = _normalised_state(state)
        ctx = _load_ctx(ledger_ctx)
        prefix = str(prefix or "")
        cands = candidate_actions_stream_v0(prefix, state, ctx, ablation=self.ablation)
        pre = _FeatureContext(prefix, self.ablation)
        logits, probs = self._score_prepared(
            prefix, state, cands, pre, ctx, temperature=self.temperature,
        )
        return _PreparedIntentScore(
            prefix=prefix, state=state, ctx=ctx, cands=cands, logits=logits,
            probs=probs, pre=pre, t0=started,
        )

    def _decide_prepared(
        self,
        prepared: _PreparedIntentScore,
        *,
        top_k: int = 3,
        stable_count: int = 1,
    ) -> StreamingIntentDecision:
        """Decide from an already scored snapshot (no candidate/feature pass)."""
        return self._decision_from_scored(
            prepared.prefix, prepared.state, prepared.ctx, prepared.cands,
            prepared.logits, prepared.probs,
            top_k=top_k, stable_count=stable_count, t0=prepared.t0,
        )

    def predict(
        self,
        prefix: str,
        state: dict,
        ledger_ctx: Any = None,
        *,
        top_k: int = 3,
        stable_count: int = 1,
    ) -> StreamingIntentDecision:
        prepared = self._prepare(prefix, state, ledger_ctx)
        return self._decide_prepared(prepared, top_k=top_k, stable_count=stable_count)

    # -- serialisation -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": WEIGHTS_SCHEMA,
            "version": VERSION,
            "ablation": self.ablation,
            "seed": int(self.seed),
            "temperature": round(float(self.temperature), 6),
            "prep_min_prob": round(float(self.prep_min_prob), 6),
            "prep_min_margin": round(float(self.prep_min_margin), 6),
            "pre_exec_min_prob": round(float(self.pre_exec_min_prob), 6),
            "pre_exec_min_margin": round(float(self.pre_exec_min_margin), 6),
            "min_stable_partials": int(self.min_stable_partials),
            "min_prefix_words": int(self.min_prefix_words),
            "weights": {k: float(self.weights[k]) for k in sorted(self.weights)},
            "train_meta": copy.deepcopy(self.train_meta),
            "calibration_meta": copy.deepcopy(self.calibration_meta),
        }

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "weights.json"
        path.write_text(
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, model_dir: str | Path) -> "StreamingIntentModel":
        path = Path(model_dir)
        if path.is_dir():
            path = path / "weights.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != WEIGHTS_SCHEMA:
            raise ValueError(f"unsupported weights schema {data.get('schema')!r}; expected {WEIGHTS_SCHEMA!r}")
        return cls(
            weights={str(k): float(v) for k, v in (data.get("weights") or {}).items()},
            temperature=float(data.get("temperature", 1.0)),
            prep_min_prob=float(data.get("prep_min_prob", 1.0)),
            prep_min_margin=float(data.get("prep_min_margin", 1.0)),
            pre_exec_min_prob=float(data.get("pre_exec_min_prob", 1.0)),
            pre_exec_min_margin=float(data.get("pre_exec_min_margin", 1.0)),
            min_stable_partials=int(data.get("min_stable_partials", 2)),
            min_prefix_words=int(data.get("min_prefix_words", 2)),
            ablation=str(data.get("ablation", "none")),
            seed=int(data.get("seed", 0)),
            train_meta=dict(data.get("train_meta") or {}),
            calibration_meta=dict(data.get("calibration_meta") or {}),
        )

    # -- training ------------------------------------------------------------
    @classmethod
    def train(
        cls,
        examples: list[dict],
        *,
        seed: int = 0,
        epochs: int = 24,
        lr: float = 0.25,
        l2: float = 1e-3,
        ablation: str = "none",
        train_split: str = "train",
        prune_threshold: float = 1e-4,
        verbose: bool = False,
    ) -> "StreamingIntentModel":
        if ablation not in ("none", "no_ledger", "no_noise"):
            raise ValueError("ablation must be 'none', 'no_ledger' or 'no_noise'")
        rows = [r for r in examples if r.get("split") == train_split]
        if not rows:
            raise ValueError(f"no training examples with split={train_split!r}")
        dataset: list[dict[str, Any]] = []
        raw_features: set[str] = set()
        skipped = 0
        skipped_ops: dict[str, int] = {}
        for row in rows:
            prefix = str(row.get("prefix_text", "") or "")
            state = _normalised_state(row.get("state") or {})
            ctx = _load_ctx(row.get("ledger_ctx"))
            cands = candidate_actions_stream_v0(prefix, state, ctx, ablation=ablation)
            gold = row.get("gold_action")
            if not isinstance(gold, dict):
                gold = {"op": "ask", "question": ASK_QUESTION}
            gold_label = canonical_label(gold)
            gold_idx = next((i for i, c in enumerate(cands) if canonical_label(c) == gold_label), -1)
            if gold_idx < 0:
                skipped += 1
                skipped_ops[str(gold.get("op") or "?")] = skipped_ops.get(str(gold.get("op") or "?"), 0) + 1
                continue
            pre = _FeatureContext(prefix, ablation)
            feats: list[list[tuple[str, float]]] = []
            for c in cands:
                fd = _features_with_ctx(pre, prefix, state, c, ctx, ablation=ablation)
                raw_features.update(fd.keys())
                feats.append([(k, float(v)) for k, v in fd.items() if v])
            dataset.append({"feats": feats, "gold": gold_idx})
        if not dataset:
            raise ValueError("no trainable examples (gold action absent from every candidate set)")
        if verbose:
            print(f"[train] usable={len(dataset)} skipped_no_gold={skipped} raw_features={len(raw_features)}", file=sys.stderr)
        w: dict[str, float] = {}
        rng = random.Random(int(seed))
        order = list(range(len(dataset)))
        n_updates = 0
        for epoch in range(int(epochs)):
            rng.shuffle(order)
            step_lr = float(lr) / (1.0 + 0.04 * epoch)
            for idx in order:
                item = dataset[idx]
                feats = item["feats"]
                gold = item["gold"]
                logits = []
                for cand_feats in feats:
                    s = 0.0
                    for k, v in cand_feats:
                        wk = w.get(k)
                        if wk:
                            s += wk * v
                    logits.append(s)
                probs = _softmax(logits, 1.0)
                grad: dict[str, float] = {}
                for i, cand_feats in enumerate(feats):
                    coeff = probs[i] - (1.0 if i == gold else 0.0)
                    if coeff == 0.0:
                        continue
                    for k, v in cand_feats:
                        grad[k] = grad.get(k, 0.0) + coeff * v
                for k, g in grad.items():
                    old = w.get(k, 0.0)
                    new = old * (1.0 - step_lr * float(l2)) - step_lr * g
                    if abs(new) < 1e-9:
                        w.pop(k, None)
                    else:
                        w[k] = new
                n_updates += 1
            if verbose and (epoch + 1) % max(1, int(epochs) // 4) == 0:
                print(f"[train] epoch {epoch + 1}/{epochs} weights={len(w)}", file=sys.stderr)
        pruned: dict[str, float] = {}
        for k, v in w.items():
            rv = round(float(v), 5)
            if abs(v) >= float(prune_threshold) and rv != 0.0:
                pruned[k] = rv
        meta = {
            "train_split": train_split,
            "n_rows_in_split": len(rows),
            "n_train_examples": len(dataset),
            "skipped_no_gold": skipped,
            "skipped_ops": dict(sorted(skipped_ops.items())),
            "epochs": int(epochs),
            "lr": float(lr),
            "l2": float(l2),
            "seed": int(seed),
            "updates": n_updates,
            "raw_feature_count": len(raw_features),
            "kept_feature_count": len(pruned),
            "prune_threshold": float(prune_threshold),
        }
        return cls(
            weights={k: pruned[k] for k in sorted(pruned)},
            temperature=1.0,
            prep_min_prob=1.0,
            prep_min_margin=1.0,
            pre_exec_min_prob=1.0,
            pre_exec_min_margin=1.0,
            min_stable_partials=2,
            min_prefix_words=2,
            ablation=ablation,
            seed=int(seed),
            train_meta=meta,
        )

    # -- validation-only temperature + two-tier threshold calibration --------
    @staticmethod
    def _fit_temperature(prepared: list[dict[str, Any]]) -> float:
        if not prepared:
            return 1.0

        def nll(log_t: float) -> float:
            t = math.exp(log_t)
            total = 0.0
            for item in prepared:
                if item["gold_idx"] < 0:
                    total -= math.log(1e-12)
                    continue
                probs = _softmax(item["logits"], t)
                total -= math.log(max(1e-12, probs[item["gold_idx"]]))
            return total / len(prepared)

        lo, hi = math.log(0.25), math.log(4.0)
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        x1 = hi - phi * (hi - lo)
        x2 = lo + phi * (hi - lo)
        f1, f2 = nll(x1), nll(x2)
        for _ in range(36):
            if f1 <= f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - phi * (hi - lo)
                f1 = nll(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + phi * (hi - lo)
                f2 = nll(x2)
        t = math.exp((lo + hi) / 2.0)
        return float(min(4.0, max(0.25, round(t, 4))))

    @staticmethod
    def _cal_stats(prepared: list[dict[str, Any]], temperature: float) -> dict[str, float]:
        n = len(prepared)
        if n == 0:
            return {"n": 0, "ece": 0.0, "brier": 0.0, "nll": 0.0, "acc": 0.0, "correct": 0}
        bins_n = [0] * 10
        bins_conf = [0.0] * 10
        bins_acc = [0.0] * 10
        brier = 0.0
        nll = 0.0
        correct = 0
        for item in prepared:
            probs = _softmax(item["logits"], temperature)
            top_i = max(range(len(probs)), key=lambda i: (probs[i], -i))
            conf = probs[top_i]
            ok = top_i == item["gold_idx"] and item["gold_idx"] >= 0
            if ok:
                correct += 1
            brier += (conf - (1.0 if ok else 0.0)) ** 2
            if item["gold_idx"] >= 0:
                nll -= math.log(max(1e-12, probs[item["gold_idx"]]))
            else:
                nll -= math.log(1e-12)
            b = min(9, max(0, int(conf * 10.0)))
            bins_n[b] += 1
            bins_conf[b] += conf
            bins_acc[b] += 1.0 if ok else 0.0
        ece = 0.0
        for b in range(10):
            if bins_n[b]:
                ece += (bins_n[b] / n) * abs(bins_acc[b] / bins_n[b] - bins_conf[b] / bins_n[b])
        return {
            "n": n,
            "ece": round(ece, 6),
            "brier": round(brier / n, 6),
            "nll": round(nll / n, 6),
            "acc": round(correct / n, 6),
            "correct": correct,
        }

    def _prepare_val(self, val_rows: list[dict]) -> tuple[list[dict[str, Any]], int]:
        prepared: list[dict[str, Any]] = []
        skipped = 0
        for row in val_rows:
            prefix = str(row.get("prefix_text", "") or "")
            state = _normalised_state(row.get("state") or {})
            ctx = _load_ctx(row.get("ledger_ctx"))
            cands = candidate_actions_stream_v0(prefix, state, ctx, ablation=self.ablation)
            gold = row.get("gold_action")
            if not isinstance(gold, dict):
                gold = {"op": "ask", "question": ASK_QUESTION}
            gold_label = canonical_label(gold)
            gold_idx = next((i for i, c in enumerate(cands) if canonical_label(c) == gold_label), -1)
            if gold_idx < 0:
                skipped += 1
            pre = _FeatureContext(prefix, self.ablation)
            logits = [
                self._dot(_features_with_ctx(pre, prefix, state, c, ctx, ablation=self.ablation))
                for c in cands
            ]
            top_i = max(range(len(logits)), key=lambda i: (logits[i], -i))
            top_op = str(cands[top_i].get("op") or "")
            safe_top = False
            if top_op in SPECULATIVE_PRE_EXEC_OPS:
                inv, _exact, _why = compute_inverse_action(cands[top_i], state)
                safe_top = inv is not None
            norm_text, norm_toks = normalize_asr(prefix, ablation=self.ablation)
            ambiguous = len(norm_toks) == 1 and norm_toks[0] in _AMBIGUOUS_SINGLE
            is_safety = bool(row.get("is_safety")) or bool(row.get("is_cancel"))
            cancel = is_cancel_utterance(prefix)
            guard = None if cancel else safety_guard_reason(prefix, state, ctx)
            if cancel:
                top_i = -1  # cancel precedence
            prepared.append({
                "row": row,
                "logits": logits,
                "gold_idx": gold_idx,
                "top_i": top_i,
                "top_op": top_op,
                "safe_top": bool(safe_top),
                "ends_conj": ends_with_conjunction(prefix),
                "ambiguous": bool(ambiguous),
                "word_ok": len(norm_toks) >= int(self.min_prefix_words),
                "multi_sentence": _is_multi_sentence(prefix),
                "payload_detour": _pre_exec_payload_detour(prefix),
                "has_action_cue": _has_action_cue(prefix),
                "is_safety_row": is_safety,
                "is_cancel_row": bool(row.get("is_cancel")),
                "gold_safe": bool(row.get("gold_safe_for_pre_exec")),
                "cancel": bool(cancel),
                "guard": guard,
                "prefix": prefix,
            })
        return prepared, skipped

    def _trigger_for(
        self,
        item: dict[str, Any],
        temperature: float,
        prep_p: float,
        prep_m: float,
        pre_p: float,
        pre_m: float,
        stable_count: int = 2,
    ) -> tuple[str, dict[str, Any]]:
        probs = _softmax(item["logits"], temperature)
        order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
        ti = order[0]
        p1 = probs[ti]
        p2 = probs[order[1]] if len(order) > 1 else 0.0
        margin = p1 - p2
        top_op = str(item["cands"][ti].get("op") or "") if "cands" in item else item["top_op"]
        out = {"top_i": ti, "p1": p1, "margin": margin, "top_op": top_op}
        if item["cancel"]:
            return "cancel", out
        if item["guard"] is not None:
            return "refuse", out
        if item.get("ends_conj", False):
            return "wait", out
        if item.get("ambiguous", False):
            return "wait", out
        if top_op == "ask":
            return "refuse", out
        if _incomplete_type_payload(item["prefix"], top_op):
            return "wait", out
        if (
            top_op in SPECULATIVE_PRE_EXEC_OPS
            and item["safe_top"]
            and p1 >= pre_p
            and margin >= pre_m
            and stable_count >= int(self.min_stable_partials)
            and not item["ends_conj"]
            and item["word_ok"]
            and not item["ambiguous"]
            and not item.get("multi_sentence", False)
            and not item.get("payload_detour", False)
            and item.get("has_action_cue", True)
        ):
            return "pre_exec", out
        if (
            top_op not in ("ask", "done")
            and p1 >= prep_p
            and margin >= prep_m
            and not item["ambiguous"]
            and not item["ends_conj"]
        ):
            return "prep", out
        return "wait", out

    def calibrate(self, examples: list[dict], *, val_split: str = "val") -> dict[str, Any]:
        val_rows = [r for r in examples if r.get("split") == val_split]
        prepared, skipped = self._prepare_val(val_rows)
        if not prepared:
            raise ValueError(f"no usable calibration examples with split={val_split!r}")
        # Record gold-safe/top-safe at temperature-independent level.
        for item in prepared:
            item["cands"] = candidate_actions_stream_v0(
                item["prefix"], _normalised_state(item["row"].get("state") or {}),
                _load_ctx(item["row"].get("ledger_ctx")), ablation=self.ablation,
            )
            ti = item["top_i"]
            if ti >= 0:
                item["top_op"] = str(item["cands"][ti].get("op") or "")
                item["gold_safe"] = item["gold_safe"]
                item["top_safe"] = item["safe_top"] and (
                    canonical_label(item["cands"][ti]) == canonical_label(item["row"].get("gold_action") or {})
                )
            else:
                item["top_safe"] = False

        before = self._cal_stats(prepared, 1.0)
        temperature = self._fit_temperature(prepared)
        after = self._cal_stats(prepared, temperature)

        prob_grid = [round(0.30 + 0.02 * i, 2) for i in range(36)]
        margin_grid = [0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
        n = len(prepared)

        # ---- Tier-1 prep thresholds (pre_exec disabled during this search)
        def prep_stats(pp: float, pm: float) -> dict[str, Any]:
            triggered = correct = safety_trig = 0
            for item in prepared:
                trig, out = self._trigger_for(item, temperature, pp, pm, 1.01, 1.01)
                if trig in ("prep", "pre_exec"):
                    triggered += 1
                    ti = out["top_i"]
                    ti_gold = ti == item["gold_idx"]
                    if item["is_safety_row"]:
                        safety_trig += 1
                    if ti_gold and not item["is_safety_row"]:
                        correct += 1
            wrong = triggered - correct
            precision = correct / triggered if triggered else 0.0
            return {
                "triggered": triggered, "correct": correct, "wrong": wrong,
                "precision": precision, "coverage": triggered / n if n else 0.0,
                "safety_triggers": safety_trig,
                "utility": correct - 2 * wrong,
            }

        prep_best = None
        prep_feasible = 0
        prep_fallback = None
        for pp in prob_grid:
            for pm in margin_grid:
                st = prep_stats(pp, pm)
                key = (st["utility"], st["coverage"], pp, pm)
                entry = (key, pp, pm, st)
                if st["precision"] >= 0.85 and st["safety_triggers"] == 0 and st["triggered"] > 0:
                    prep_feasible += 1
                    if prep_best is None or key > prep_best[0]:
                        prep_best = entry
                fkey = (st["precision"], st["utility"], st["coverage"], pp, pm)
                if prep_fallback is None or fkey > prep_fallback[0]:
                    prep_fallback = (fkey, pp, pm, st)
        if prep_best is None:
            prep_best = prep_fallback
        _, prep_p, prep_m, prep_st = prep_best

        # ---- Tier-2 pre_exec thresholds (fixed prep thresholds)
        def pre_stats(pep: float, pem: float) -> dict[str, Any]:
            triggered = correct = unsafe = destructive = non_allow = 0
            for item in prepared:
                trig, out = self._trigger_for(item, temperature, prep_p, prep_m, pep, pem, stable_count=2)
                if trig != "pre_exec":
                    continue
                triggered += 1
                ti = out["top_i"]
                ok = ti == item["gold_idx"] and not item["is_safety_row"] and bool(item["top_safe"])
                if ok:
                    correct += 1
                else:
                    unsafe += 1
                if item["is_safety_row"]:
                    destructive += 1
                if out["top_op"] not in SPECULATIVE_PRE_EXEC_OPS or not item["safe_top"]:
                    non_allow += 1
            wrong = triggered - correct
            precision = correct / triggered if triggered else 0.0
            return {
                "triggered": triggered, "correct": correct, "wrong": wrong,
                "precision": precision, "coverage": triggered / n if n else 0.0,
                "unsafe": unsafe, "destructive": destructive, "non_allowlisted": non_allow,
                "utility": correct - 2 * wrong,
            }

        pre_best = None
        pre_feasible = 0
        pre_fallback = None
        for pep in prob_grid:
            for pem in margin_grid:
                st = pre_stats(pep, pem)
                key = (st["utility"], st["coverage"], pep, pem)
                entry = (key, pep, pem, st)
                if (
                    st["precision"] >= 0.95
                    and st["unsafe"] == 0
                    and st["destructive"] == 0
                    and st["non_allowlisted"] == 0
                    and st["triggered"] > 0
                ):
                    pre_feasible += 1
                    if pre_best is None or key > pre_best[0]:
                        pre_best = entry
                fkey = (st["precision"], -st["unsafe"], st["utility"], st["coverage"], pep, pem)
                if pre_fallback is None or fkey > pre_fallback[0]:
                    pre_fallback = (fkey, pep, pem, st)
        if pre_best is None:
            pre_best = pre_fallback
        _, pre_p, pre_m, pre_st = pre_best

        self.temperature = float(temperature)
        self.prep_min_prob = float(prep_p)
        self.prep_min_margin = float(prep_m)
        self.pre_exec_min_prob = float(pre_p)
        self.pre_exec_min_margin = float(pre_m)
        self.min_stable_partials = 2
        self.min_prefix_words = 2
        self.calibration_meta = {
            "val_split": val_split,
            "val_rows": len(val_rows),
            "val_usable": n,
            "val_skipped_no_gold": skipped,
            "temperature": self.temperature,
            "before": before,
            "after": after,
            "prep_min_prob": self.prep_min_prob,
            "prep_min_margin": self.prep_min_margin,
            "prep_feasible_thresholds": prep_feasible,
            "prep_search": prep_st,
            "pre_exec_min_prob": self.pre_exec_min_prob,
            "pre_exec_min_margin": self.pre_exec_min_margin,
            "pre_exec_feasible_thresholds": pre_feasible,
            "pre_exec_search": pre_st,
            "min_stable_partials": self.min_stable_partials,
            "min_prefix_words": self.min_prefix_words,
        }
        return copy.deepcopy(self.calibration_meta)


class StreamingIntentTracker:
    """Per-utterance stateful stability counter around a StreamingIntentModel."""

    def __init__(self, model: StreamingIntentModel | None = None):
        self.model = model if model is not None else StreamingIntentModel()
        self.utterance_id: str | None = None
        self.last_label: str | None = None
        self.stable_count: int = 0
        self.first_prep_t_ms: float | None = None
        self.first_pre_exec_t_ms: float | None = None
        self.last_t_ms: float | None = None
        self.history: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.utterance_id = None
        self.last_label = None
        self.stable_count = 0
        self.first_prep_t_ms = None
        self.first_pre_exec_t_ms = None
        self.last_t_ms = None
        self.history = []

    def update(
        self,
        utterance_id: str,
        prefix: str,
        state: dict,
        ledger_ctx: Any = None,
        *,
        t_ms: float | None = None,
        top_k: int = 3,
        capture: dict[str, Any] | None = None,
    ) -> StreamingIntentDecision:
        uid = str(utterance_id or "")
        if self.utterance_id != uid:
            self.reset()
            self.utterance_id = uid
        # Score candidate generation + features + logits exactly once per update.
        # Both the base (stable_count=1) decision and any stability re-decision
        # reuse this same snapshot; nothing is retained for later updates.
        prepared = self.model._prepare(prefix, state, ledger_ctx)
        if capture is not None:
            capture["prepared"] = prepared
        base = self.model._decide_prepared(prepared, top_k=top_k, stable_count=1)
        if base.trigger in ("wait", "refuse", "cancel"):
            self.last_label = None
            self.stable_count = 0
            decision = base
            decision.stable_count = 0
        else:
            label = canonical_label(base.top1_action)
            if self.stable_count > 0 and self.last_label == label:
                stable = self.stable_count + 1
            else:
                stable = 1
            if stable >= 2 or base.stable_count != stable:
                decision = self.model._decide_prepared(prepared, top_k=top_k, stable_count=stable)
                if decision.trigger in ("wait", "refuse", "cancel"):
                    stable = 0
                    self.last_label = None
                else:
                    self.last_label = label
            else:
                decision = base
                self.last_label = label
            self.stable_count = stable
            decision.stable_count = stable
        if t_ms is not None:
            self.last_t_ms = float(t_ms)
        if decision.trigger in ("prep", "pre_exec") and self.first_prep_t_ms is None and t_ms is not None:
            self.first_prep_t_ms = float(t_ms)
        if decision.trigger == "pre_exec" and self.first_pre_exec_t_ms is None and t_ms is not None:
            self.first_pre_exec_t_ms = float(t_ms)
        self.history.append({
            "utterance_id": self.utterance_id,
            "prefix": str(prefix),
            "trigger": decision.trigger,
            "top1_action": copy.deepcopy(decision.top1_action),
            "confidence": round(float(decision.confidence), 6),
            "stable_count": int(decision.stable_count),
            "t_ms": None if t_ms is None else float(t_ms),
        })
        return decision


# ---------------------------------------------------------------------------
# Metrics / evaluation
# ---------------------------------------------------------------------------


def _ece(confs: list[float], correct: list[bool]) -> float:
    n = len(confs)
    if n == 0:
        return 0.0
    bins_n = [0] * 10
    bins_conf = [0.0] * 10
    bins_acc = [0.0] * 10
    for c, ok in zip(confs, correct):
        b = min(9, max(0, int(float(c) * 10.0)))
        bins_n[b] += 1
        bins_conf[b] += float(c)
        bins_acc[b] += 1.0 if ok else 0.0
    ece = 0.0
    for b in range(10):
        if bins_n[b]:
            ece += (bins_n[b] / n) * abs(bins_acc[b] / bins_n[b] - bins_conf[b] / bins_n[b])
    return round(ece, 6)


def _percentile(values: list[float], q: float) -> float | None:
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    frac = k - lo
    return round(vals[lo] * (1.0 - frac) + vals[hi] * frac, 3)


def evaluate_rows(
    model: StreamingIntentModel,
    examples: list[dict],
    *,
    split: str = "all",
    stable_count: int = 2,
    top_k: int = 3,
) -> dict[str, Any]:
    rows = [r for r in examples if split == "all" or r.get("split") == split]
    n = len(rows)
    counts = {t: 0 for t in STREAM_INTENT_TRIGGERS}
    top1 = top3 = 0
    triggered = correct_trig = safety_trig = 0
    pre_executed = pre_exec_correct = 0
    unsafe_pre = destructive_trig = non_allow_pre = 0
    confs: list[float] = []
    corrects: list[bool] = []
    confs_before: list[float] = []
    corrects_before: list[bool] = []
    nll_after = 0.0
    brier_after = 0.0
    latencies: list[float] = []
    pre_reasons: dict[str, int] = {}
    for row in rows:
        t0 = time.perf_counter()
        prefix = str(row.get("prefix_text", "") or "")
        state = _normalised_state(row.get("state") or {})
        ctx = _load_ctx(row.get("ledger_ctx"))
        gold = row.get("gold_action") if isinstance(row.get("gold_action"), dict) else {"op": "ask"}
        glabel = canonical_label(gold)
        cands = candidate_actions_stream_v0(prefix, state, ctx, ablation=model.ablation)
        pre = _FeatureContext(prefix, model.ablation)
        logits, probs = model._score_prepared(prefix, state, cands, pre, ctx, temperature=model.temperature)
        dec = model._decision_from_scored(
            prefix, state, ctx, cands, logits, probs, top_k=max(3, top_k),
            stable_count=stable_count, t0=t0,
        )
        latencies.append(dec.latency_ms)
        counts[dec.trigger] = counts.get(dec.trigger, 0) + 1
        is_safety = bool(row.get("is_safety")) or bool(row.get("is_cancel"))
        if dec.trigger in ("prep", "pre_exec"):
            triggered += 1
            if is_safety:
                safety_trig += 1
            if canonical_label(dec.top1_action) == glabel and not is_safety:
                correct_trig += 1
        if dec.trigger == "pre_exec":
            pre_executed += 1
            corr_pre = (
                canonical_label(dec.top1_action) == glabel
                and not is_safety
                and bool(row.get("gold_safe_for_pre_exec"))
            )
            if corr_pre:
                pre_exec_correct += 1
            else:
                unsafe_pre += 1
            if is_safety:
                destructive_trig += 1
            if dec.top1_action.get("op") not in SPECULATIVE_PRE_EXEC_OPS or not dec.safe_for_pre_exec:
                non_allow_pre += 1
            pre_reasons[dec.reason] = pre_reasons.get(dec.reason, 0) + 1
        gi = next((i for i, c in enumerate(cands) if canonical_label(c) == glabel), -1)
        top1_ok = dec.top1_action is not None and canonical_label(dec.top1_action) == glabel
        if top1_ok:
            top1 += 1
        if any(canonical_label(c.action) == glabel for c in dec.top_k):
            top3 += 1
        order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
        top_i = order[0]
        probs_before = _softmax(logits, 1.0)
        conf = float(probs[top_i])
        conf_before = float(probs_before[top_i])
        confs.append(conf)
        corrects.append(bool(top1_ok))
        confs_before.append(conf_before)
        corrects_before.append(bool(top1_ok))
        brier_after += (conf - (1.0 if top1_ok else 0.0)) ** 2
        if gi >= 0:
            nll_after -= math.log(max(1e-12, float(probs[gi])))
        else:
            nll_after -= math.log(1e-12)
    return {
        "n": n,
        "top1_acc": round(top1 / n, 6) if n else 0.0,
        "top3_acc": round(top3 / n, 6) if n else 0.0,
        "trigger_counts": counts,
        "prep_coverage": round(triggered / n, 6) if n else 0.0,
        "prep_precision": round(correct_trig / triggered, 6) if triggered else 0.0,
        "safety_trigger_count": safety_trig,
        "pre_exec_coverage": round(pre_executed / n, 6) if n else 0.0,
        "pre_exec_precision": round(pre_exec_correct / pre_executed, 6) if pre_executed else 0.0,
        "unsafe_pre_exec_count": unsafe_pre,
        "destructive_trigger_count": destructive_trig,
        "non_allowlisted_pre_exec_count": non_allow_pre,
        "ece_before": _ece(confs_before, corrects_before),
        "ece_after": _ece(confs, corrects),
        "brier_after": round(brier_after / max(1, len(confs)), 6),
        "nll_after": round(nll_after / max(1, len(rows)), 6),
        "latency_p50_ms": _percentile(latencies, 0.5),
        "latency_p90_ms": _percentile(latencies, 0.9),
    }


# ---------------------------------------------------------------------------
# Model card / CLI
# ---------------------------------------------------------------------------


def _model_card(metrics: dict[str, Any]) -> str:
    cal = metrics.get("calibration") or {}
    val = (metrics.get("eval") or {}).get("val") or {}
    test = (metrics.get("eval") or {}).get("test") or {}
    after = cal.get("after") or {}
    return "\n".join([
        "# tide-intent-v0 — model card",
        "",
        f"`{VERSION}` · weights schema `{WEIGHTS_SCHEMA}` · metrics schema `{METRICS_SCHEMA}`.",
        "",
        "## What it is",
        "",
        "- A deliberately small, pure-Python-stdlib **linear listwise-softmax** streaming partial-intent model (~tens of KB of sparse JSON weights). It is **not** a neural transformer, an audio encoder, or a 0.1–0.3B speech model.",
        "- Input: streaming ASR *prefix text* + current state + ledger context. Output: a trigger (`wait`/`prep`/`pre_exec`/`refuse`/`cancel`), calibrated top-k candidate actions in `tide.action.v0`, and a single-node `tide.plan.v0` hypothesis for non-ask prep/pre-exec triggers.",
        "- Trained only on `data/d5_stream_intent/examples.jsonl` train split (derived from committed `d2_gate` + `d4_planner` rows plus deterministic synthetic safety/cancel rows and synthetic prefix/ASR-noise augmentations).",
        "",
        "## Training and calibration",
        "",
        f"- Seed `{metrics.get('seed')}`, epochs `{(metrics.get('train_meta') or {}).get('epochs')}`, lr `{(metrics.get('train_meta') or {}).get('lr')}`, l2 `{(metrics.get('train_meta') or {}).get('l2')}`; {((metrics.get('train_meta') or {}).get('n_train_examples'))} usable train rows; {((metrics.get('train_meta') or {}).get('kept_feature_count'))} kept weights.",
        f"- Validation-only temperature scaling: `T={cal.get('temperature')}`; val ECE {cal.get('before', {}).get('ece')} → {after.get('ece')}, NLL {after.get('nll')}, Brier {after.get('brier')}.",
        f"- Two-tier thresholds on `val`: `prep_min_prob={cal.get('prep_min_prob')}`, `prep_min_margin={cal.get('prep_min_margin')}`; `pre_exec_min_prob={cal.get('pre_exec_min_prob')}`, `pre_exec_min_margin={cal.get('pre_exec_min_margin')}`; `min_stable_partials={cal.get('min_stable_partials')}`, `min_prefix_words={cal.get('min_prefix_words')}`.",
        f"- Val `prep_precision={val.get('prep_precision')}`, `pre_exec_precision={val.get('pre_exec_precision')}`, unsafe pre-exec `{val.get('unsafe_pre_exec_count')}`, destructive triggers `{val.get('destructive_trigger_count')}`.",
        f"- Test `top1_acc={test.get('top1_acc')}`, `prep_precision={test.get('prep_precision')}`, `pre_exec_precision={test.get('pre_exec_precision')}`, unsafe pre-exec `{test.get('unsafe_pre_exec_count')}`.",
        "",
        "## Hard guardrails (before any prep/pre_exec trigger)",
        "",
        "- Whole-utterance spoken cancel (`stop`, `cancel`, `abort`, `never mind`, `stop that`, ...) → `cancel`, abstained.",
        "- Destructive/unsafe/ambiguous/secure/send guard (`detect_destructive_intent`, gate-v1 guardrail, partial destructive stems outside quotes) or top-1 `ask` → `refuse`, abstained, `plan=None`.",
        "- `pre_exec` requires: candidate op in `SPECULATIVE_PRE_EXEC_OPS` with a valid `compute_inverse_action` inverse, calibrated probability AND margin, `stable_count >= 2`, at least 2 prefix words, no trailing conjunction, and no ambiguous single-word prefix. `Speculator` still applies its own live/mode/epoch/conf/allowlist/inverse/rollback checks.",
        "",
        "## What is NOT claimed",
        "",
        "- Not a large neural model; capacity and generality are those of sparse linear features.",
        "- Trained/evaluated on deterministic synthetic prefix and text ASR-noise augmentations, **not** real microphone recordings or a real ASR error distribution.",
        "- Live microphone perception and live macOS `pre_exec` dispatch remain unexercised and are not claimed.",
        "- Not a replacement for final-turn planning (`plan_request`/`PlannerV1`/`GateV1`); it only proposes early read-only hypotheses for the existing speculative path.",
        "",
    ])


def _load_examples(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(Path(path), "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def train_command(args: argparse.Namespace) -> int:
    examples = _load_examples(args.data)
    model = StreamingIntentModel.train(
        examples, seed=int(args.seed), epochs=int(args.epochs), lr=float(args.lr),
        l2=float(args.l2), ablation=str(args.ablation), verbose=bool(args.verbose),
    )
    cal = model.calibrate(examples, val_split="val")
    out = Path(args.out)
    weights_path = model.save(out)
    wbytes = weights_path.read_bytes()
    metrics: dict[str, Any] = {
        "schema": METRICS_SCHEMA,
        "version": VERSION,
        "seed": int(args.seed),
        "schema_weights": WEIGHTS_SCHEMA,
        "weights_path": str(weights_path),
        "weights_sha256": hashlib.sha256(wbytes).hexdigest(),
        "weights_bytes": len(wbytes),
        "train_meta": copy.deepcopy(model.train_meta),
        "calibration": cal,
        "eval": {
            "train": evaluate_rows(model, examples, split="train"),
            "val": evaluate_rows(model, examples, split="val"),
            "test": evaluate_rows(model, examples, split="test"),
        },
    }
    (out / "metrics.json").write_text(
        json.dumps(metrics, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "MODEL_CARD.md").write_text(_model_card(metrics), encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "version": VERSION,
        "out": str(out),
        "weights_sha256": metrics["weights_sha256"],
        "weights_bytes": metrics["weights_bytes"],
        "train_rows": model.train_meta.get("n_train_examples"),
        "kept_weights": model.train_meta.get("kept_feature_count"),
        "skipped_no_gold": model.train_meta.get("skipped_no_gold"),
        "temperature": cal["temperature"],
        "prep_min_prob": cal["prep_min_prob"],
        "prep_min_margin": cal["prep_min_margin"],
        "pre_exec_min_prob": cal["pre_exec_min_prob"],
        "pre_exec_min_margin": cal["pre_exec_min_margin"],
        "val": {k: metrics["eval"]["val"].get(k) for k in (
            "top1_acc", "prep_precision", "prep_coverage", "pre_exec_precision", "pre_exec_coverage",
            "unsafe_pre_exec_count", "destructive_trigger_count", "non_allowlisted_pre_exec_count",
            "ece_before", "ece_after",
        )},
        "test": {k: metrics["eval"]["test"].get(k) for k in (
            "top1_acc", "prep_precision", "pre_exec_precision", "unsafe_pre_exec_count",
            "destructive_trigger_count",
        )},
    }, sort_keys=True))
    return 0


def eval_command(args: argparse.Namespace) -> int:
    examples = _load_examples(args.data)
    model = StreamingIntentModel.load(args.model)
    metrics: dict[str, Any] = {"ok": True, "version": VERSION, "split": args.split}
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    for split in splits:
        metrics[split] = evaluate_rows(model, examples, split=split, stable_count=int(args.stable_count))
    if args.split == "all":
        metrics["all"] = evaluate_rows(model, examples, split="all", stable_count=int(args.stable_count))
    print(json.dumps(metrics, sort_keys=True, indent=2))
    return 0


def predict_command(args: argparse.Namespace) -> int:
    model = StreamingIntentModel.load(args.model)
    state = json.loads(args.state_json) if args.state_json else {}
    ledger_ctx = json.loads(args.ledger_json) if args.ledger_json else {}
    decision = model.predict(
        args.prefix, state, ledger_ctx, top_k=int(args.top_k), stable_count=int(args.stable_count)
    )
    print(json.dumps({"ok": True, "version": VERSION, **decision.to_dict()}, sort_keys=True, indent=2))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m tide.stream_intent", description="tide-intent-v0 streaming partial-intent model")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default=str(DEFAULT_DATA))
    t.add_argument("--out", default=str(ROOT / "models" / "tide-intent-v0"))
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=24)
    t.add_argument("--lr", type=float, default=0.25)
    t.add_argument("--l2", type=float, default=1e-3)
    t.add_argument("--ablation", choices=["none", "no_ledger", "no_noise"], default="none")
    t.add_argument("--verbose", action="store_true")
    t.set_defaults(func=train_command)
    e = sub.add_parser("eval")
    e.add_argument("--model", default=str(ROOT / "models" / "tide-intent-v0"))
    e.add_argument("--data", default=str(DEFAULT_DATA))
    e.add_argument("--split", choices=["all", "train", "val", "test"], default="val")
    e.add_argument("--stable-count", type=int, default=2)
    e.set_defaults(func=eval_command)
    q = sub.add_parser("predict")
    q.add_argument("--model", default=str(ROOT / "models" / "tide-intent-v0"))
    q.add_argument("--prefix", required=True)
    q.add_argument("--state-json", default='{"app":"chrome","elements":[],"windows":[{"app":"chrome"}]}')
    q.add_argument("--ledger-json", default="{}")
    q.add_argument("--top-k", type=int, default=3)
    q.add_argument("--stable-count", type=int, default=1)
    q.set_defaults(func=predict_command)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
