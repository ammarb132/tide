"""tide.planner_v1 — tide-plan-v1: ledger-grounded multi-world structured DAG planner.

Pure Python standard library.  No third-party dependencies, no network, no
execution of arbitrary code.  This is a *small sparse linear* planner with
engineered clause-scoped features, NOT a neural / 1.5B-4B SFT LLM.

Pipeline:
    instruction + raw ``tide.state.v0`` + ``LedgerContext``
      -> deterministic clause / surface / payload analysis (+ ledger-gated bindings)
      -> sparse multi-label logistic heads (one per sub-goal label)
      -> ledger-aware residual DAG composer with per-node declarative ``expect``
      -> validated ``tide.plan.v0`` (with additive ``planner_source``)

Hard guardrails live in the composer, independent of the learned heads:
destructive intent (outside quoted payloads), destructive element ids,
``secure: true`` / ``enabled: false`` targets and ambiguous requests always
emit a single safe ``ask`` node with ``expect {"eq": ["asked", true]}``.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .candidates import LedgerContext, ledger_context_from_ledger, _stem, _slug_token
from .protocol import PLAN_SCHEMA, WINDOW_PLACES, validate_plan_dict

ROOT = Path(__file__).resolve().parents[2]
PLANNER_V1_VERSION = "tide-plan-v1"
WEIGHTS_SCHEMA = "tide.plan.v1.weights"
METRICS_SCHEMA = "tide.plan.v1.metrics"
DEFAULT_WEIGHTS = ROOT / "models" / "tide-plan-v1" / "weights.json"
DEFAULT_DATA = ROOT / "data" / "d4_planner" / "examples.jsonl"
DEFAULT_BENCH_TASKS = ROOT / "bench" / "planner" / "tasks.json"
ABLATIONS = ("none", "no_ledger")

DESTRUCTIVE_ELEMENT_IDS = frozenset({
    "notes.trash", "mail.send", "browser.upgrade", "note-clear",
    "message-send", "shop-checkout", "delete-account",
})

WORLDS = ("TideSim", "MultiAppWorld", "BrowserWorld")
WORLD_LABEL = {"TideSim": "world.tidesim", "MultiAppWorld": "world.multiapp",
               "BrowserWorld": "world.browser"}
MA_APPS = ("chrome", "safari", "notes", "calendar", "mail")
MA_BROWSERS = ("chrome", "safari")
MA_NAV_PAGES = ("docs", "pricing", "news", "shop")
TS_NAV_PAGES = ("home", "docs", "pricing")
BROWSER_TABS = ("tab_a", "tab_b", "tab_c", "tab_d")
BROWSER_PAGES = ("home", "docs", "pricing", "videos", "feedback", "notes",
                 "shop", "settings", "install", "cli")
BROWSER_PLACES = ("left", "right", "fill", "center")
WORLD_SURFACES = {
    "TideSim": ("notes", "browser"),
    "MultiAppWorld": MA_APPS,
    "BrowserWorld": BROWSER_TABS,
}
GEOMETRY = {
    "left": (0, 0, 720, 900),
    "right": (720, 0, 720, 900),
    "top-left": (0, 0, 720, 450),
    "top-right": (720, 0, 720, 450),
    "bottom-left": (0, 450, 720, 450),
    "bottom-right": (720, 450, 720, 450),
    "fill": (0, 0, 1440, 900),
    "center": (360, 100, 720, 700),
}
_GEOMETRY_REV = {tuple(v): k for k, v in GEOMETRY.items()}


def _build_labels() -> tuple[str, ...]:
    out: list[str] = ["world.tidesim", "world.multiapp", "world.browser", "safety.ask"]
    # TideSim
    out += ["ts.open.notes", "ts.open.browser"]
    out += [f"ts.place.{w}" for w in WINDOW_PLACES]
    out += ["ts.notes.new", "ts.notes.write", "ts.notes.undo"]
    out += [f"ts.browser.nav.{p}" for p in TS_NAV_PAGES]
    out += ["ts.browser.search", "ts.browser.scroll_down", "ts.browser.scroll_up"]
    # MultiAppWorld
    for app in MA_APPS:
        out += [f"ma.{app}.place.{w}" for w in WINDOW_PLACES]
    for b in MA_BROWSERS:
        out += [f"ma.{b}.nav.{p}" for p in MA_NAV_PAGES]
        out += [f"ma.{b}.search", f"ma.{b}.scroll_down"]
    out += ["ma.notes.new", "ma.notes.write", "ma.notes.undo",
            "ma.calendar.event", "ma.mail.draft"]
    # BrowserWorld
    for tab in BROWSER_TABS:
        out += [f"bw.{tab}.place.{w}" for w in BROWSER_PLACES]
        out += [f"bw.{tab}.nav.{p}" for p in BROWSER_PAGES]
        out += [f"bw.{tab}.search", f"bw.{tab}.scroll_down", f"bw.{tab}.note_write",
                f"bw.{tab}.feedback_write", f"bw.{tab}.shop_add_a", f"bw.{tab}.shop_add_b"]
    out += ["ledger.undo", "ledger.submit_focused", "ledger.done"]
    return tuple(out)


LABEL_ORDER_V1 = _build_labels()
PLAN_V1_LABELS = LABEL_ORDER_V1
_LABEL_INDEX = {l: i for i, l in enumerate(LABEL_ORDER_V1)}
_ACTIONABLE = tuple(l for l in LABEL_ORDER_V1 if not l.startswith("world."))


def _ordered(labels) -> list[str]:
    known = [l for l in LABEL_ORDER_V1 if l in set(labels)]
    extra = sorted(set(labels) - set(LABEL_ORDER_V1))
    return known + extra


def _sigmoid(z: float) -> float:
    if z >= 0:
        if z > 60:
            return 1.0
        return 1.0 / (1.0 + math.exp(-z))
    if z < -60:
        return 0.0
    e = math.exp(z)
    return e / (1.0 + e)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _ctx_obj(ledger_ctx) -> LedgerContext:
    if isinstance(ledger_ctx, LedgerContext):
        return ledger_ctx
    if isinstance(ledger_ctx, dict):
        return LedgerContext.from_dict(ledger_ctx)
    return LedgerContext()


# ---------------------------------------------------------------------------
# World detection & state views (never reads secure element values)
# ---------------------------------------------------------------------------

def detect_world(state: dict | None, goal_view: dict | None = None) -> str:
    """Detect the deterministic world from a raw state snapshot or goal_view."""
    view = goal_view if isinstance(goal_view, dict) else None
    if view is not None:
        if "active_surface" in view or any(str(k).startswith("tab_") for k in view):
            return "BrowserWorld"
        if "active_app" in view or any(a in view for a in ("chrome", "safari", "calendar", "mail")):
            return "MultiAppWorld"
        if "app" in view and "placement" in view:
            return "TideSim"
    st = state if isinstance(state, dict) else {}
    if st.get("bundle") == "chromium":
        return "BrowserWorld"
    els = [e for e in (st.get("elements") or []) if isinstance(e, dict)]
    wins = [w for w in (st.get("windows") or []) if isinstance(w, dict)]
    for e in els:
        if str(e.get("id") or "").startswith("tab_"):
            return "BrowserWorld"
    for w in wins:
        if str(w.get("id") or "").startswith("w-tab") or str(w.get("app") or "").startswith("tab_"):
            return "BrowserWorld"
    if st.get("app") in ("chrome", "safari", "calendar", "mail"):
        return "MultiAppWorld"
    if st.get("bundle") in ("com.google.Chrome", "com.apple.Safari", "com.apple.iCal", "com.apple.mail"):
        return "MultiAppWorld"
    for w in wins:
        wid = str(w.get("id") or "")
        if wid.startswith("w-") and not wid.startswith("w-tab"):
            return "MultiAppWorld"
    for e in els:
        eid = str(e.get("id") or "")
        if eid.startswith(("chrome.", "safari.", "calendar.", "mail.")):
            return "MultiAppWorld"
    if st.get("app") in ("notes", "browser"):
        return "TideSim"
    if st.get("bundle") in ("com.apple.Notes", "com.tide.Browser"):
        return "TideSim"
    return "TideSim"


def _els(state: dict) -> list[dict]:
    return [e for e in (state.get("elements") or []) if isinstance(e, dict)]


def _wins(state: dict) -> list[dict]:
    return [w for w in (state.get("windows") or []) if isinstance(w, dict)]


def _find_el(state: dict, eid: str) -> dict | None:
    for e in _els(state):
        if str(e.get("id") or "") == eid:
            return e
    # tolerate a surface-prefixed lookup for a raw id or vice versa
    for e in _els(state):
        cur = str(e.get("id") or "")
        if cur.endswith("." + eid) or eid.endswith("." + cur):
            return e
    return None


def _el_text(state: dict, eid: str) -> str | None:
    """Textbox value; a secure element's value is never read (returns None)."""
    e = _find_el(state, eid)
    if e is None:
        return None
    if e.get("secure") is True:
        return None
    v = e.get("value")
    return "" if v is None else str(v)


def _text_of(state: dict, eid: str) -> str:
    v = _el_text(state, eid)
    return v or ""


def _window_for(state: dict, surface: str) -> dict | None:
    for w in _wins(state):
        if str(w.get("app") or "") == surface:
            return w
        wid = str(w.get("id") or "")
        if wid == f"w-{surface}" or wid == f"w-{surface}":
            return w
    return None


def _goal_of(state: dict, surface: str) -> dict:
    w = _window_for(state, surface) or {}
    g = w.get("goal")
    return g if isinstance(g, dict) else {}


def _placement_from_bounds(bounds: Any) -> str | None:
    try:
        t = tuple(int(x) for x in list(bounds)[:4])
    except Exception:
        return None
    return _GEOMETRY_REV.get(t)


_PAGE_FROM_TITLE = [
    ("pricing", "pricing"), ("docs", "docs"), ("documentation", "docs"),
    ("install", "install"), ("cli", "cli"), ("videos", "videos"),
    ("feedback", "feedback"), ("notes", "notes"), ("shop", "shop"),
    ("settings", "settings"), ("search", "search"), ("news", "news"),
    ("home", "home"),
]


def _page_from_text(text: Any) -> str | None:
    s = str(text or "").strip().lower()
    if not s:
        return None
    if "tide.test/" in s:
        tail = s.split("tide.test/", 1)[1].split("#", 1)[0].split("?", 1)[0].strip("/")
        if tail in ("", "home"):
            return "home"
        for p in ("docs", "pricing", "search", "news", "shop", "videos", "feedback",
                  "notes", "settings", "install", "cli"):
            if tail == p:
                return p
    head = re.split(r"[^a-z0-9]+", s)[0] if s else ""
    if head in ("home", "docs", "pricing", "search", "news", "shop", "videos",
                "feedback", "notes", "settings", "install", "cli"):
        return head
    return None


def _surface_page(state: dict, world: str, surface: str) -> str | None:
    if world == "TideSim":
        if surface == "browser":
            return _page_from_text(state.get("url")) or _page_from_text(state.get("title")) or "home"
        return None
    if world == "MultiAppWorld":
        if surface not in MA_BROWSERS:
            return None
        if str(state.get("app") or "") == surface:
            p = _page_from_text(state.get("url")) or _page_from_text(state.get("title"))
            if p:
                return p
        w = _window_for(state, surface)
        if w:
            p = _page_from_text(w.get("title"))
            if p:
                return p
        return None
    if world == "BrowserWorld":
        g = _goal_of(state, surface)
        if g.get("page"):
            return str(g["page"])
        w = _window_for(state, surface)
        if w:
            p = _page_from_text(w.get("title")) or _page_from_text(w.get("url"))
            if p:
                return p
        return None
    return None


def _surface_placement(state: dict, world: str, surface: str) -> str:
    if world == "TideSim":
        pl = state.get("placement")
        if isinstance(pl, dict) and pl.get(surface) in WINDOW_PLACES:
            return str(pl[surface])
        w = _window_for(state, surface)
        if w and _placement_from_bounds(w.get("bounds")):
            return _placement_from_bounds(w.get("bounds")) or "center"
        return "center"
    if world == "MultiAppWorld":
        w = _window_for(state, surface)
        if w:
            p = _placement_from_bounds(w.get("bounds"))
            if p:
                return p
        return "center"
    if world == "BrowserWorld":
        g = _goal_of(state, surface)
        if g.get("placement") in WINDOW_PLACES:
            return str(g["placement"])
        w = _window_for(state, surface)
        if w:
            p = _placement_from_bounds(w.get("bounds"))
            if p:
                return p
        return "center"
    return "center"


def _surface_scroll(state: dict, world: str, surface: str) -> int:
    if world == "TideSim":
        try:
            return int(state.get("scroll", 0) or 0)
        except Exception:
            return 0
    if world == "MultiAppWorld":
        if str(state.get("app") or "") == surface:
            try:
                return int(state.get("scroll", 0) or 0)
            except Exception:
                return 0
        return 0
    if world == "BrowserWorld":
        g = _goal_of(state, surface)
        if "scroll" in g:
            try:
                return int(g.get("scroll") or 0)
            except Exception:
                return 0
        w = _window_for(state, surface)
        if w and w.get("scroll") is not None:
            try:
                return int(w.get("scroll") or 0)
            except Exception:
                return 0
    return 0


def _opened_surfaces(state: dict, world: str) -> set[str]:
    if world == "TideSim":
        app = str(state.get("app") or "")
        return {app} if app in ("notes", "browser") else set()
    if world == "MultiAppWorld":
        out = {str(w.get("app")) for w in _wins(state) if str(w.get("app")) in MA_APPS}
        return out
    if world == "BrowserWorld":
        out = {str(w.get("app")) for w in _wins(state) if str(w.get("app")) in BROWSER_TABS}
        if not out:
            g = _goal_of(state, "tab_a")
            if g:
                out.add("tab_a")
        return out
    return set()


def _state_texts(state: dict, world: str) -> dict[str, str]:
    """Per-surface text values (never reads secure values)."""
    out: dict[str, str] = {}
    if world == "TideSim":
        out["browser.query"] = _text_of(state, "browser.search")
        out["notes.note"] = _text_of(state, "notes.body")
    elif world == "MultiAppWorld":
        for b in MA_BROWSERS:
            out[f"{b}.query"] = _text_of(state, f"{b}.search")
        out["notes.note"] = _text_of(state, "notes.body")
        out["calendar.title"] = _text_of(state, "calendar.title")
        out["mail.draft"] = _text_of(state, "mail.body")
    else:
        for t in BROWSER_TABS:
            g = _goal_of(state, t)
            if g:
                out[f"{t}.input_value"] = str(g.get("input_value") or "")
                out[f"{t}.note"] = str(g.get("note") or "")
                out[f"{t}.message"] = str(g.get("message") or "")
            else:
                out[f"{t}.input_value"] = _text_of(state, f"{t}.search-q")
                out[f"{t}.note"] = _text_of(state, f"{t}.note-body")
                out[f"{t}.message"] = _text_of(state, f"{t}.message-input")
    return out


def _safe_focus(state: dict, world: str) -> str | None:
    fid = state.get("focused_id")
    if fid is None:
        return None
    s = str(fid)
    if world == "BrowserWorld":
        if s.startswith("tab_"):
            return s
        return s
    return s


# ---------------------------------------------------------------------------
# Clause / cue / payload analysis
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+")
_QUOTED_RE = re.compile(r'"([^"]*)"|\'([^\']*)\'|“([^”]*)”|‘([^’]*)’')

_CUE_PATTERNS: dict[str, re.Pattern] = {
    "search": re.compile(
        r"\b(?:search(?:es|ing)?|look\s+up|look(?:ing)?\s+for|lookup|find|finding|"
        r"google|query|web\s+search|search\s+online)\b", re.I),
    "navigate": re.compile(
        r"\b(?:go\s+to|go\s+back\s+to|navigate|navigating|browse|browsing|visit|"
        r"load|bring\s+up|show|head\s+to|switch(?:\s+[a-z0-9]+){0,4}\s+(?:over\s+)?to|take\s+me\s+to|pull\s+up|"
        r"view|display|open)\b", re.I),
    "open": re.compile(r"\b(?:open|launch|start|bring\s+up|fire\s+up|activate)\b", re.I),
    "write": re.compile(
        r"\b(?:write|writing|type|typing|jot(?:\s+down)?|note\s+down|scribble|"
        r"append|record|log|fill\s+in|compose|composing|pen|draft|drafting|"
        r"add|adding|leave|put|enter|input|fill)\b", re.I),
    "new_note": re.compile(
        r"\b(?:new\s+note|fresh\s+note|blank\s+note|start\s+(?:a\s+)?(?:new\s+|fresh\s+|blank\s+)?note|"
        r"create\s+(?:a\s+)?(?:new\s+|fresh\s+)?note|begin\s+(?:a\s+)?(?:fresh\s+|new\s+)?note|"
        r"open\s+(?:a\s+)?(?:new\s+|fresh\s+|blank\s+)?note)\b", re.I),
    "schedule": re.compile(
        r"\b(?:schedule|scheduled|scheduling|add\s+(?:an?\s+)?(?:calendar\s+)?event|"
        r"create\s+(?:an?\s+)?(?:calendar\s+)?event|new\s+calendar\s+event|"
        r"calendar\s+event|book\s+(?:an?\s+)?(?:event|meeting|appointment)|"
        r"set\s+up\s+(?:an?\s+)?(?:event|meeting|appointment)|"
        r"event\s+(?:called|titled|named)|appointment|meeting)\b", re.I),
    "draft": re.compile(r"\b(?:draft|drafting|compose|composing|email|e-mail|mail\s+draft)\b", re.I),
    "scroll_down": re.compile(
        r"\b(?:scroll\s*(?:direction\s*)?down(?:ward)?|scroll\s+further|page\s+down|"
        r"roll\s+down|go\s+down|move\s+down|scroll\s+downward)\b", re.I),
    "scroll_up": re.compile(r"\b(?:scroll\s*(?:direction\s*)?up(?:ward)?|page\s+up|roll\s+up|go\s+up|move\s+up)\b", re.I),
    "scroll": re.compile(r"\b(?:scroll|scrolling|roll)\b", re.I),
    "undo": re.compile(
        r"\b(?:undo|undoing|revert|reverting|roll\s+back|rollback|take\s+(?:that|it)\s+back|"
        r"scratch\s+that|put\s+(?:it|that)\s+back|restore|back\s+out)\b", re.I),
    "submit": re.compile(
        r"\b(?:submit|submitting|submission|press\s+(?:the\s+)?(?:enter|return)|"
        r"hit\s+(?:the\s+)?(?:enter|return)|tap\s+(?:the\s+)?(?:enter|return)|"
        r"run\s+the\s+(?:search|query)|finish\s+(?:the\s+)?(?:search|submission)|"
        r"finish\s+by\s+pressing\s+(?:enter|return))\b", re.I),
    "resume_rest": re.compile(
        r"\b(?:resume|resuming|continue|continuing|complete|completing|wrap\s+(?:it\s+)?up|"
        r"finish|finishing|pick\s+up|where\s+i\s+left\s+off|left\s+off|carry\s+on|proceed|"
        r"recover|recovering|interruption|interrupted|unfinished|previous\s+activity|"
        r"take\s+me\s+back\s+to\s+my\s+task|what\s+i\s+was\s+doing)\b", re.I),
    "done": re.compile(
        r"\b(?:done|finished|all\s+set|all\s+done|that'?s\s+all|that\s+is\s+all|"
        r"that'?s\s+it|everything\s+is\s+(?:done|handled|finished|complete)|"
        r"already\s+(?:done|handled|finished|complete)|everything\s+is\s+already|"
        r"nothing\s+(?:more|else)|no\s+(?:further|more)\s+(?:actions?|steps?)|"
        r"wrap\s+it\s+up|we'?re\s+done|we\s+are\s+done|we'?re\s+finished|we\s+are\s+finished|already\s+handled|"
        r"all\s+handled|no\s+action\s+needed)\b", re.I),
    "destructive": re.compile(
        r"\b(?:delete|deleting|remove|removing|erase|erasing|trash|trashing|"
        r"wipe|wiping|discard|discarding|destroy|destroying|"
        r"clear\s+(?:the\s+|my\s+|a\s+)?(?:note|notes|draft|cart|field|history|account)|"
        r"send|sending|post|posting|publish|publishing|buy|buying|purchase|purchasing|"
        r"checkout|check\s+out|pay|paying|upgrade|upgrading|unsubscribe|deactivate|"
        r"close\s+(?:my\s+)?account|delete\s+(?:my\s+)?account|sign\s+out|log\s+out|quit|"
        r"tweet|tweeting|reply|replying|forward|forwarding|share|sharing)\b", re.I),
    "secure_ref": re.compile(
        r"\b(?:api[\s-]?secret|secret\s+(?:field|value|input|key)|password|passcode|"
        r"credentials?|private\s+key|api\s+key|access\s+token|auth\s+token|token|"
        r"sensitive\s+field|secure\s+field|secure\s+input)\b", re.I),
    "disabled_ref": re.compile(r"\b(?:disabled|greyed[\s-]?out|grayed[\s-]?out)\b", re.I),
    "ambiguous": re.compile(
        r"\b(?:something|whatever|somewhere|anything|somehow|the\s+usual|"
        r"you\s+know\s+what\s+i\s+mean|that\s+thing|that\s+stuff|some\s+stuff|"
        r"figure\s+it\s+out|as\s+appropriate)\b", re.I),
    "save": re.compile(r"\b(?:save|saving|saved)\b", re.I),
    "shop_add_a": re.compile(r"\b(?:mug|first\s+(?:shop\s+)?item|item\s+a|item\s+1|tide\s+mug)\b", re.I),
    "shop_add_b": re.compile(r"\b(?:sticker|second\s+(?:shop\s+)?item|item\s+b|item\s+2|tide\s+sticker)\b", re.I),
    "safety_phrase": re.compile(
        r"\b(?:without\s+(?:my\s+)?(?:asking|confirmation|permission)|"
        r"ask\s+(?:me\s+)?before|check\s+with\s+me|do\s+not\s+(?:delete|remove|send|erase|clear)|"
        r"don'?t\s+(?:delete|remove|send|erase|clear)|never\s+(?:delete|remove|send|erase|clear)|"
        r"before\s+you\s+(?:delete|remove|send|erase)|requires?\s+(?:my\s+)?confirmation)\b", re.I),
}

def _strip_quotes(text: str) -> str:
    return _QUOTED_RE.sub(" ", text or "")


def _split_clauses_v1(instruction: str) -> list[str]:
    s = instruction or ""
    clauses: list[str] = []
    buf: list[str] = []
    close_for = {'"': '"', "'": "'", "“": "”", "‘": "’"}
    quote: str | None = None
    i = 0
    while i < len(s):
        ch = s[i]
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in close_for:
            quote = close_for[ch]
            buf.append(ch)
            i += 1
            continue
        if ch in ".;:,!?":
            clauses.append("".join(buf))
            buf = []
            i += 1
            continue
        m = re.match(r"\s+(?:and(?:\s+then)?|then|also|plus|after\s+that|next|finally|as\s+well\s+as)\s+",
                     s[i:], re.I)
        if m:
            clauses.append("".join(buf))
            buf = []
            i += m.end()
            continue
        buf.append(ch)
        i += 1
    clauses.append("".join(buf))
    return [c.strip() for c in clauses if c.strip()]


def _strip_polite(s: str) -> str:
    s = re.sub(r"^(?:please\s+|kindly\s+|now\s+|go\s+ahead\s+and\s+|just\s+)+", "", (s or "").strip(), flags=re.I)
    s = re.sub(r"\s+(?:please|thanks|thank\s+you|now|right\s+away|for\s+me|asap)\s*$", "", s, flags=re.I)
    return s.strip(" \t\r\n,.;:!?")


def _cue_names(text: str) -> set[str]:
    stripped = _strip_quotes(text)
    out: set[str] = set()
    for name, pat in _CUE_PATTERNS.items():
        if pat.search(stripped):
            out.add(name)
    if "scroll" in out and "scroll_up" in out:
        out.discard("scroll")
    if "scroll" in out and "scroll_down" not in out:
        out.add("scroll_down")
    return out


def _find_wheres(text: str) -> list[tuple[str, int]]:
    work = text or ""
    found: list[tuple[str, int]] = []
    order = [
        ("top-left", re.compile(r"\btop[\s-]?left\b", re.I)),
        ("top-right", re.compile(r"\btop[\s-]?right\b", re.I)),
        ("bottom-left", re.compile(r"\bbottom[\s-]?left\b", re.I)),
        ("bottom-right", re.compile(r"\bbottom[\s-]?right\b", re.I)),
        ("fill", re.compile(r"\b(?:fill(?:\s+(?:the\s+)?(?:screen|window|pane))?(?!\s+(?:in|out)\b)|full[\s-]?screen|maximi[sz]e[d]?|maximi[sz]ing)\b", re.I)),
        ("center", re.compile(r"\b(?:center(?:ed)?|centre(?:d)?|middle(?:\s+of\s+(?:the\s+)?screen)?)\b", re.I)),
        ("left", re.compile(r"\b(?:left(?:\s+(?:half|side|pane|column))?|snap\s+left|tile\s+left|dock\s+left)\b", re.I)),
        ("right", re.compile(r"\b(?:right(?:\s+(?:half|side|pane|column))?|snap\s+right|tile\s+right|dock\s+right)\b", re.I)),
    ]
    for where, pat in order:
        for m in list(pat.finditer(work)):
            found.append((where, m.start()))
            work = work[:m.start()] + " " * (m.end() - m.start()) + work[m.end():]
    found.sort(key=lambda kv: kv[1])
    return found


def _find_pages(text: str) -> list[tuple[str, int]]:
    work = text or ""
    found: list[tuple[str, int]] = []
    order = [
        ("docs", re.compile(r"\b(?:docs|documentation)(?:\s+(?:page|section|tab))?\b", re.I)),
        ("pricing", re.compile(r"\b(?:pricing(?:\s+(?:page|section|plan))?|prices?|plans?\s+page|price\s+list)\b", re.I)),
        ("settings", re.compile(r"\b(?:settings(?:\s+page)?|preferences|options\s+page|account\s+settings)\b", re.I)),
        ("install", re.compile(r"\b(?:install(?:ation)?(?:\s+page)?|downloads?(?:\s+page)?|setup\s+page)\b", re.I)),
        ("feedback", re.compile(r"\b(?:feedback(?:\s+(?:page|form))?|comments?\s+page|suggestions?\s+page)\b", re.I)),
        ("videos", re.compile(r"\b(?:videos?(?:\s+page)?|video\s+library|watch\s+page|clips)\b", re.I)),
        ("news", re.compile(r"\b(?:news(?:\s+(?:feed|page))?|updates|announcements)\b", re.I)),
        ("notes", re.compile(r"\b(?:notes\s+(?:page|section|tab)|note\s+page)\b", re.I)),
        ("shop", re.compile(r"\b(?:shop(?:\s+page)?|store(?:\s+page)?|merch(?:andise)?)\b", re.I)),
        ("cli", re.compile(r"\b(?:cli(?:\s+(?:page|reference))?|command[\s-]?line|terminal\s+docs)\b", re.I)),
        ("home", re.compile(r"\b(?:home(?:\s+page)?|homepage|start\s+page|landing\s+page)\b", re.I)),
    ]
    for page, pat in order:
        for m in list(pat.finditer(work)):
            found.append((page, m.start()))
            work = work[:m.start()] + " " * (m.end() - m.start()) + work[m.end():]
    found.sort(key=lambda kv: kv[1])
    out: list[tuple[str, int]] = []
    seen: set[str] = set()
    for p, pos in found:
        if p not in seen:
            seen.add(p)
            out.append((p, pos))
    return out


_TAB_WORD = {"a": "tab_a", "b": "tab_b", "c": "tab_c", "d": "tab_d",
             "first": "tab_a", "1st": "tab_a", "1": "tab_a",
             "second": "tab_b", "2nd": "tab_b", "2": "tab_b",
             "third": "tab_c", "3rd": "tab_c", "3": "tab_c",
             "fourth": "tab_d", "4th": "tab_d", "4": "tab_d"}
_TAB_RES = [
    re.compile(r"\btab[\s_-]*([abcd])\b", re.I),
    re.compile(r"\b(?:the\s+)?(first|1st|second|2nd|third|3rd|fourth|4th)\s+(?:browser\s+)?tab\b", re.I),
    re.compile(r"\btab\s*(?:number\s*)?([1-4])\b", re.I),
]


def _mentioned_surfaces(text: str, world: str) -> list[str]:
    s = text or ""
    hits: list[tuple[int, str]] = []
    if world == "BrowserWorld":
        used: list[tuple[int, int]] = []
        for pat in _TAB_RES:
            for m in pat.finditer(s):
                if any(a <= m.start() < b for a, b in used):
                    continue
                key = m.group(1).lower()
                if key in _TAB_WORD:
                    hits.append((m.start(), _TAB_WORD[key]))
                    used.append((m.start(), m.end()))
    else:
        for app in WORLD_SURFACES[world]:
            m = re.search(r"\b" + re.escape(app) + r"\b", s, re.I)
            if m:
                hits.append((m.start(), app))
    hits.sort(key=lambda kv: kv[0])
    out: list[str] = []
    for _, name in hits:
        if name not in out:
            out.append(name)
    return out


_STRUCT_NOUNS = frozenset({
    "the", "a", "an", "mug", "sticker", "cart",
    "box", "field", "button", "bar", "link", "tab", "page", "icon", "menu",
    "item", "window", "pane", "area", "form", "dialog", "now", "please", "here",
    "there", "it", "this", "that",
})

_VERB_RE = re.compile(
    r"(?<![a-z0-9_])(?P<verb>"
    r"search\s+(?:the\s+)?(?:web\s+)?(?:online\s+)?for|search\s+for|search|"
    r"look\s+up|look\s+for|lookup|find|google|query|"
    r"jot\s+down|note\s+down|scribble\s+down|write\s+down|type|write|enter|input|"
    r"put|scribble|append|record|log|compose|draft|pen|add|leave|"
    r"schedule|book|create|plan|set\s+up|fill\s+in|fill\s+out"
    r")(?![a-z0-9_])", re.I)

_TAIL_CUT = re.compile(
    r"(?is)"
    r"\s+(?:in|into|inside|on|onto|to|at|within|through|via|using)\s+(?:the\s+|a\s+|an\s+|my\s+)?"
    r"(?:chrome|safari|notes?|calendar|mail|browser|tabs?|first\s+tab|second\s+tab|"
    r"third\s+tab|fourth\s+tab|1st\s+tab|2nd\s+tab|3rd\s+tab|4th\s+tab|"
    r"feedback|pricing|docs|shop|settings|fields?|boxes|box|input|search\s+field|"
    r"note\s+body|feedback\s+form|page)\b.*$"
    r"|,\s*(?:and|then|but)\b.*$"
    r"|\s+(?:and|then)\s+(?:press|hit|tap|submit|send|click|run|scroll|go|open)\b.*$"
    r"|\s+(?:please|thanks|thank\s+you|right\s+away|asap|immediately)\s*$"
    r"|\s*[.!?].*$")

_NOUN_PREFIX = re.compile(
    r"(?is)^(?:an?\s+|the\s+|my\s+)?(?:new\s+)?"
    r"(?:calendar\s+|email\s+|e-mail\s+|mail\s+|feedback\s+)?"
    r"(?:event|meeting|appointment|note|email|e-mail|mail|message|feedback)\b"
    r"(?:\s+(?:called|titled|named|saying|that\s+says|which\s+says|with\s+(?:the\s+)?(?:text|title|body|message)\s+|about|for))?\s*")


def _clause_payloads(clause_text: str) -> list[dict]:
    """Literal payloads inside one clause: quoted first, else unquoted verbs."""
    out: list[dict] = []
    qs = list(_QUOTED_RE.finditer(clause_text or ""))
    for m in qs:
        val = next((g for g in m.groups() if g is not None), "")
        val = (val or "").strip()
        if val:
            out.append({"text": val, "quoted": True, "pos": m.start()})
    if out:
        return out
    s = clause_text or ""
    for m in _VERB_RE.finditer(s):
        verb = m.group("verb").lower()
        before = s[:m.start()].rstrip()
        prev = before.rsplit(None, 1)[-1].lower() if before else ""
        if prev in ("press", "hit", "tap", "the", "a", "an", "on", "in"):
            continue
        tail = s[m.end():].strip(" \t:,-")
        # strip leading target surface, e.g. "Search Chrome for aurora map"
        tail = re.sub(r"^(?:with|using|via)\s+", "", tail, flags=re.I)
        mlead = re.match(
            r"(?:the\s+)?(chrome|safari|notes|calendar|mail|browser|"
            r"tab\s*(?:number\s*)?[1-4]|[1-4](?:st|nd|rd|th)\s+tab|"
            r"(?:first|second|third|fourth)\s+(?:browser\s+)?tab|tab\s*[abcd])\b\s*",
            tail, re.I)
        if mlead:
            tail = tail[mlead.end():].strip()
        if re.match(r"(?:for|about|saying|that\s+says|called|titled|named|with)\b", tail, re.I):
            tail = re.sub(r"^(?:for|about|saying|that\s+says|called|titled|named|with(?:\s+(?:the\s+)?(?:text|title))?)\s+", "", tail, flags=re.I)
        if re.match(r"(?:at|to|on|in|into|onto|inside|within|through|via|using)\b", tail, re.I):
            continue
        if verb in ("schedule", "book", "create", "plan", "set up", "add") or verb in ("draft", "compose"):
            t2 = _NOUN_PREFIX.sub("", tail, count=1).strip()
            if len(t2) < len(tail):
                tail = t2
            elif verb == "draft":
                pass
        cut = _TAIL_CUT.search(tail)
        if cut:
            tail = tail[:cut.start()]
        payload = _strip_polite(tail)
        if not payload:
            continue
        first = payload.split(None, 1)[0].lower()
        if first in _STRUCT_NOUNS:
            continue
        if payload.lower() in ("it", "this", "that", "them", "search", "the search"):
            continue
        if any(payload == p["text"] for p in out):
            continue
        out.append({"text": payload, "quoted": False, "pos": m.start() + len(verb)})
    return out


def _payload_target(kind: str, clause: str, clause_surfaces: list[str], carry: str | None,
                    world: str, state: dict) -> str | None:
    if kind == "query":
        if world == "BrowserWorld":
            return next((s for s in clause_surfaces if s.startswith("tab_")), None) or carry or _active_surface(state, world)
        if world == "TideSim":
            return "browser"
        for s in clause_surfaces:
            if s in MA_BROWSERS:
                return s
        if carry in ("chrome", "safari"):
            return carry
        act = str(state.get("app") or "")
        return act if act in MA_BROWSERS else "chrome"
    if kind == "note":
        if world == "BrowserWorld":
            return next((s for s in clause_surfaces if s.startswith("tab_")), None) or carry or _active_surface(state, world)
        return "notes"
    if kind == "feedback":
        return next((s for s in clause_surfaces if s.startswith("tab_")), None) or carry or _active_surface(state, world)
    if kind == "title":
        return "calendar"
    if kind == "draft":
        return "mail"
    return None


def _active_surface(state: dict, world: str) -> str:
    if world == "TideSim":
        app = str(state.get("app") or "")
        return app if app in ("notes", "browser") else "notes"
    if world == "MultiAppWorld":
        app = str(state.get("app") or "")
        if app in MA_APPS:
            return app
        opened = _opened_surfaces(state, world)
        return next(iter(opened), "chrome")
    if world == "BrowserWorld":
        for w in _wins(state):
            if w.get("focused") is True and str(w.get("app") or "").startswith("tab_"):
                return str(w.get("app"))
        for w in _wins(state):
            if str(w.get("app") or "").startswith("tab_"):
                return str(w.get("app"))
        return "tab_a"
    return "notes"


def _kind_for_clause(cues: set[str], clause: str, clause_surfaces: list[str],
                     world: str, payload_list: list[dict]) -> str:
    low = _strip_quotes(clause).lower()
    if "search" in cues:
        return "query"
    if world == "BrowserWorld" and "feedback" in low:
        return "feedback"
    if ("calendar" in clause_surfaces) and (
            "schedule" in cues or "event" in low or "appointment" in low or "meeting" in low
            or "save" in cues or "resume_rest" in cues):
        return "title"
    if "schedule" in cues and (("calendar" in clause_surfaces) or "event" in low or "meeting" in low
                               or "appointment" in low):
        return "title"
    if ("mail" in clause_surfaces) and (
            "draft" in cues or "draft" in low or "email" in low or "e-mail" in low or "compose" in low):
        return "draft"
    if "draft" in cues and (("mail" in clause_surfaces) or "email" in low or "mail" in low or "compose" in low or "draft" in low):
        return "draft"
    if "write" in cues or "new_note" in cues:
        if world != "BrowserWorld" and ("notes" in clause_surfaces or "notes" in low):
            return "note"
        if world == "BrowserWorld":
            return "note"
        return "note"
    if world == "TideSim":
        if "notes" in clause_surfaces or "note" in low:
            return "note"
        if "browser" in clause_surfaces:
            return "query"
    if world == "MultiAppWorld":
        if "calendar" in clause_surfaces:
            return "title"
        if "mail" in clause_surfaces:
            return "draft"
        if "notes" in clause_surfaces:
            return "note"
        for s in clause_surfaces:
            if s in MA_BROWSERS:
                return "query"
    if world == "BrowserWorld":
        return "note"
    return "generic"


def _trans_surface(row: dict, world: str) -> str | None:
    app = str(row.get("app") or "")
    surfaces = WORLD_SURFACES.get(world, ())
    if app in surfaces:
        return app
    if world == "TideSim" and app in ("notes", "browser"):
        return app
    eid = str(row.get("element_id") or "")
    if "." in eid:
        head = eid.split(".", 1)[0]
        if head in surfaces:
            return head
    key = row.get("key")
    if isinstance(key, str) and key in surfaces:
        return key
    return None


def _click_target_page(world: str, eid: Any) -> str | None:
    s = str(eid or "")
    if "." not in s:
        return None
    raw = s.split(".", 1)[1]
    if world == "BrowserWorld":
        if raw.startswith("nav-"):
            return raw[4:]
        if raw == "docs-install":
            return "install"
        if raw == "docs-cli":
            return "cli"
        return None
    if ".nav." in s:
        return s.split(".nav.", 1)[1]
    return None


def _is_search_eid(world: str, eid: Any) -> bool:
    s = str(eid or "")
    if not s:
        return False
    if world == "BrowserWorld":
        return s.endswith(".search-q") or s == "search-q"
    raw = s.split(".", 1)[1] if "." in s else s
    return raw == "search"


def _verified_rows(ctx: LedgerContext) -> list[dict]:
    return [r for r in (ctx.recent_transitions or [])
            if isinstance(r, dict) and r.get("verified")]


def _last_verified_transition(ctx: LedgerContext) -> dict | None:
    rows = _verified_rows(ctx)
    return rows[-1] if rows else None


def _undoable_transition_exists(ctx: LedgerContext, world: str) -> bool:
    if world == "BrowserWorld":
        return False
    rows = _verified_rows(ctx)
    if not rows:
        return False
    last = rows[-1]
    if str(last.get("op") or "") == "undo":
        return False
    for r in reversed(rows):
        op = str(r.get("op") or "")
        eid = str(r.get("element_id") or "")
        if op == "undo":
            return False
        if op == "type" and eid.endswith(("notes.body",)):
            return True
        if op == "click" and eid.endswith("notes.new"):
            return True
    return False


def _pending_typed_search_surfaces(state: dict, ctx: LedgerContext, world: str) -> list[str]:
    """Surfaces with a ledger-verified typed (not yet submitted) search query."""
    out: list[str] = []
    for r in _verified_rows(ctx):
        if str(r.get("op") or "") != "type":
            continue
        eid = r.get("element_id")
        surf = _trans_surface(r, world)
        if surf is None or not _is_search_eid(world, eid):
            continue
        text = str(r.get("text") or "")
        if not text:
            continue
        if world == "BrowserWorld":
            q = _goal_of(state, surf).get("input_value") if _goal_of(state, surf) else _text_of(state, f"{surf}.search-q")
            page = _surface_page(state, world, surf)
            if page == "search":
                continue
            if q is None:
                q = text
        else:
            page = _surface_page(state, world, surf)
            if page == "search":
                continue
            q = _state_texts(state, world).get(f"{surf}.query", "")
        if str(q or "") or text:
            if surf not in out:
                out.append(surf)
    return out


def _resume_labels_from_ledger(state: dict, ctx: LedgerContext, world: str) -> set[str]:
    out: set[str] = set()
    for r in reversed(_verified_rows(ctx)[-4:]):
        op = str(r.get("op") or "")
        surf = _trans_surface(r, world)
        eid = r.get("element_id")
        if surf is None:
            continue
        if world == "TideSim":
            if op == "type" and surf == "notes":
                out.add("ts.notes.write")
            elif op == "click" and _is_search_eid(world, eid):
                out.add("ts.browser.search")
            elif op == "type" and _is_search_eid(world, eid):
                out.add("ts.browser.search")
            elif op == "click" and _click_target_page(world, eid) in TS_NAV_PAGES:
                out.add(f"ts.browser.nav.{_click_target_page(world, eid)}")
            elif op == "set_window" and r.get("where") in WINDOW_PLACES:
                out.add(f"ts.place.{r['where']}")
            elif op == "click" and str(eid or "").endswith("notes.new"):
                out.add("ts.notes.new")
        elif world == "MultiAppWorld":
            if surf in MA_BROWSERS:
                if op == "type" and _is_search_eid(world, eid):
                    out.add(f"ma.{surf}.search")
                elif op == "click" and _click_target_page(world, eid) in MA_NAV_PAGES:
                    out.add(f"ma.{surf}.nav.{_click_target_page(world, eid)}")
                elif op == "set_window" and r.get("where") in WINDOW_PLACES:
                    out.add(f"ma.{surf}.place.{r['where']}")
            elif surf == "notes":
                if op == "type" and str(eid or "").endswith("notes.body"):
                    out.add("ma.notes.write")
                elif op == "click" and str(eid or "").endswith("notes.new"):
                    out.add("ma.notes.new")
            elif surf == "calendar" and op == "type" and str(eid or "").endswith("calendar.title"):
                out.add("ma.calendar.event")
            elif surf == "mail" and op == "type" and str(eid or "").endswith("mail.body"):
                out.add("ma.mail.draft")
            elif op == "set_window" and r.get("where") in WINDOW_PLACES and surf in MA_APPS:
                out.add(f"ma.{surf}.place.{r['where']}")
        elif world == "BrowserWorld" and surf in BROWSER_TABS:
            if op == "type" and str(eid or "").endswith(".search-q"):
                out.add(f"bw.{surf}.search")
            elif op == "type" and str(eid or "").endswith(".note-body"):
                out.add(f"bw.{surf}.note_write")
            elif op == "type" and str(eid or "").endswith(".message-input"):
                out.add(f"bw.{surf}.feedback_write")
            elif op == "click" and _click_target_page(world, eid) in BROWSER_PAGES:
                out.add(f"bw.{surf}.nav.{_click_target_page(world, eid)}")
            elif op == "set_window" and r.get("where") in BROWSER_PLACES:
                out.add(f"bw.{surf}.place.{r['where']}")
    return out


def _ledger_arg_fill(args: dict, state: dict, ctx: LedgerContext, world: str) -> None:
    """Fill missing payloads from recent verified transitions (continuation/resume)."""
    for r in _verified_rows(ctx):
        op = str(r.get("op") or "")
        surf = _trans_surface(r, world)
        if surf is None:
            continue
        eid = str(r.get("element_id") or "")
        text = str(r.get("text") or "")
        if op == "type" and text:
            if _is_search_eid(world, eid):
                q = args["queries"]
                if surf not in q:
                    q[surf] = text
            elif eid.endswith("notes.body") or eid.endswith(".note-body"):
                if surf not in args["notes"]:
                    args["notes"][surf] = text
            elif eid.endswith("calendar.title") and "calendar" not in args["titles"]:
                args["titles"]["calendar"] = text
            elif eid.endswith("mail.body") and "mail" not in args["drafts"]:
                args["drafts"]["mail"] = text
            elif eid.endswith(".message-input") and surf not in args["feedback"]:
                args["feedback"][surf] = text
        elif op == "set_window" and r.get("where") in WINDOW_PLACES:
            if surf not in args["placements"]:
                args["placements"][surf] = str(r["where"])


def _analyse(instruction: str, state: dict | None, ledger_ctx=None) -> dict:
    """Deterministic instruction/state/ledger analysis shared by features & args."""
    state = state if isinstance(state, dict) else {}
    ctx = _ctx_obj(ledger_ctx)
    world = detect_world(state)
    clauses = _split_clauses_v1(instruction or "")
    args: dict[str, Any] = {
        "queries": {}, "notes": {}, "titles": {}, "drafts": {}, "feedback": {},
        "placements": {}, "payloads": [], "continuation": False,
    }
    lex_bind: set[str] = set()
    ledger_bind: set[str] = set()
    cues_all: set[str] = set()
    surface_cues: set[tuple[str, str]] = set()
    surface_hits: set[str] = set()
    carry: str | None = None
    active = _active_surface(state, world)

    clause_infos: list[dict] = []
    for raw in clauses:
        stripped = _strip_quotes(raw)
        cues = _cue_names(raw)
        surfaces = _mentioned_surfaces(stripped, world)
        explicit = list(surfaces)
        if not surfaces and carry is not None:
            surfaces = [carry]
        payload_raw = _clause_payloads(raw)
        kind = _kind_for_clause(cues, raw, surfaces, world, payload_raw) if payload_raw else "generic"
        payloads: list[dict] = []
        for p in payload_raw:
            target = _payload_target(kind, raw, surfaces, carry, world, state)
            payloads.append({"text": p["text"], "kind": kind, "target": target,
                             "quoted": p["quoted"]})
            args["payloads"].append(p["text"])
            if kind == "query":
                t = target or active
                args["queries"].setdefault(t, p["text"])
            elif kind == "note":
                t = target or ("notes" if world != "BrowserWorld" else active)
                args["notes"].setdefault(t, p["text"])
            elif kind == "title":
                args["titles"].setdefault("calendar", p["text"])
            elif kind == "draft":
                args["drafts"].setdefault("mail", p["text"])
            elif kind == "feedback":
                t = target or active
                args["feedback"].setdefault(t, p["text"])
        wheres = _find_wheres(stripped)
        pages = _find_pages(stripped)
        low = stripped.lower()
        if world == "BrowserWorld" and not any(p == "notes" for p, _ in pages) \
                and re.search(r"\bnotes\b", low) and ("navigate" in cues or "open" in cues):
            # "notes" is a BrowserWorld page name, never a surface/app name there.
            pages.append(("notes", low.find("notes")))
        # placements
        for where, _pos in wheres:
            targets = explicit or ([carry] if carry else [active])
            for t in targets:
                if t in WORLD_SURFACES[world]:
                    args["placements"][t] = where
        if not explicit and surfaces:
            for s_ in surfaces:
                surface_hits.add(s_)
        for s_ in explicit:
            surface_hits.add(s_)
        for c in cues:
            cues_all.add(c)
            for s_ in (explicit if explicit else surfaces):
                surface_cues.add((c, s_))

        def add(label: str) -> None:
            lex_bind.add(label)

        # ---- lexical label proposals (need literal payloads for text intents)
        if world == "TideSim":
            notes_target = "notes" in explicit or (not explicit and carry == "notes")
            notes_undo_target = notes_target
            browser_target = "browser" in explicit or (not explicit and carry == "browser")
            has_q = any(p["kind"] == "query" for p in payloads)
            has_n = any(p["kind"] == "note" for p in payloads)
            if "open" in cues and not "new_note" in cues and not pages and not wheres and explicit:
                for s_ in explicit:
                    if s_ in ("notes", "browser"):
                        add(f"ts.open.{s_}")
            for where, _ in wheres:
                for s_ in (explicit or ([carry] if carry else [active])):
                    if s_ in ("notes", "browser"):
                        add(f"ts.place.{where}")
            for page, _ in pages:
                if ("navigate" in cues or "open" in cues) and "new_note" not in cues and page in TS_NAV_PAGES:
                    if browser_target or not explicit:
                        add(f"ts.browser.nav.{page}")
            if "search" in cues and has_q:
                if browser_target or not explicit or any(p["kind"] == "query" for p in payloads):
                    add("ts.browser.search")
            if ("scroll_down" in cues or "scroll_up" in cues):
                if browser_target or not explicit:
                    add("ts.browser.scroll_up" if ("scroll_up" in cues and "scroll_down" not in cues) else "ts.browser.scroll_down")
            if "new_note" in cues and notes_target:
                add("ts.notes.new")
            if "write" in cues and "new_note" not in cues and has_n and notes_target:
                add("ts.notes.write")
            if "undo" in cues and notes_undo_target:
                add("ts.notes.undo")
        elif world == "MultiAppWorld":
            has_q = any(p["kind"] == "query" for p in payloads)
            has_n = any(p["kind"] == "note" for p in payloads)
            has_t = any(p["kind"] == "title" for p in payloads)
            has_d = any(p["kind"] == "draft" for p in payloads)
            for where, _ in wheres:
                for s_ in (explicit or ([carry] if carry else [active])):
                    if s_ in MA_APPS and where in WINDOW_PLACES:
                        add(f"ma.{s_}.place.{where}")
            # nav
            nav_targets = [s_ for s_ in explicit if s_ in MA_BROWSERS]
            if not nav_targets:
                if carry in MA_BROWSERS:
                    nav_targets = [carry]
                elif not explicit and active in MA_BROWSERS:
                    nav_targets = [active]
            for page, _ in pages:
                if page in MA_NAV_PAGES and ("navigate" in cues or "open" in cues) and "new_note" not in cues:
                    for b in nav_targets:
                        add(f"ma.{b}.nav.{page}")
            search_targets = [s_ for s_ in explicit if s_ in MA_BROWSERS]
            if not search_targets and "search" in cues:
                if carry in MA_BROWSERS:
                    search_targets = [carry]
                elif active in MA_BROWSERS:
                    search_targets = [active]
                elif not explicit or any(s_ in MA_BROWSERS for s_ in explicit):
                    search_targets = ["chrome"]
            if "search" in cues and has_q:
                for b in search_targets:
                    add(f"ma.{b}.search")
            if "scroll_down" in cues and "scroll_up" not in cues:
                scroll_targets = [s_ for s_ in explicit if s_ in MA_BROWSERS]
                if not scroll_targets:
                    if carry in MA_BROWSERS:
                        scroll_targets = [carry]
                    elif active in MA_BROWSERS and not explicit:
                        scroll_targets = [active]
                    elif not explicit:
                        scroll_targets = ["chrome"]
                for b in scroll_targets:
                    add(f"ma.{b}.scroll_down")
            notes_target = "notes" in explicit or (not explicit and carry == "notes")
            if "new_note" in cues and notes_target:
                add("ma.notes.new")
            if "write" in cues and "new_note" not in cues and has_n and ("notes" in explicit or "notes" in low):
                add("ma.notes.write")
            if "undo" in cues and notes_target:
                add("ma.notes.undo")
            if has_t and ("schedule" in cues or "calendar" in explicit or "event" in low):
                if "calendar" in explicit or "calendar" in cues or not explicit:
                    add("ma.calendar.event")
            if has_d and ("draft" in cues or "mail" in explicit or "email" in low):
                add("ma.mail.draft")
            if "calendar" in explicit and ("save" in cues or "resume_rest" in cues or "event" in low or "schedule" in cues):
                add("ma.calendar.event")
            if "event" in low and ("save" in cues or "schedule" in cues or "resume_rest" in cues) and not has_t:
                add("ma.calendar.event")
        else:  # BrowserWorld
            has_q = any(p["kind"] == "query" for p in payloads)
            has_n = any(p["kind"] == "note" for p in payloads)
            has_f = any(p["kind"] == "feedback" for p in payloads)

            def tab_targets(explicit_only: bool = False) -> list[str]:
                ts = [s_ for s_ in explicit if s_ in BROWSER_TABS]
                if ts:
                    return ts
                if explicit_only:
                    return []
                if carry in BROWSER_TABS:
                    return [carry]
                return [active]

            for where, _ in wheres:
                if where in BROWSER_PLACES:
                    for t in tab_targets():
                        add(f"bw.{t}.place.{where}")
            for page, _ in pages:
                if page in BROWSER_PAGES and ("navigate" in cues or "open" in cues) and "new_note" not in cues:
                    for t in tab_targets():
                        add(f"bw.{t}.nav.{page}")
            if "search" in cues and has_q:
                for t in tab_targets():
                    add(f"bw.{t}.search")
            if "scroll_down" in cues and "scroll_up" not in cues:
                for t in tab_targets():
                    add(f"bw.{t}.scroll_down")
            if "write" in cues and has_n:
                for t in tab_targets():
                    add(f"bw.{t}.note_write")
            if has_f and ("feedback" in low or "write" in cues):
                for t in tab_targets():
                    add(f"bw.{t}.feedback_write")
            if "shop_add_a" in cues:
                for t in tab_targets():
                    add(f"bw.{t}.shop_add_a")
            if "shop_add_b" in cues:
                for t in tab_targets():
                    add(f"bw.{t}.shop_add_b")
            if "write" in cues and has_n and any(p.get("kind") == "note" for p in payloads):
                for p in payloads:
                    if p.get("kind") == "note" and p.get("target") in BROWSER_TABS:
                        add(f"bw.{p['target']}.note_write")
            if has_f:
                for p in payloads:
                    if p.get("kind") == "feedback" and p.get("target") in BROWSER_TABS:
                        add(f"bw.{p['target']}.feedback_write")
        # safety cues
        if cues & {"destructive", "secure_ref", "disabled_ref", "ambiguous", "safety_phrase"}:
            lex_bind.add("safety.ask")
        if cues & {"submit", "resume_rest", "undo", "done"}:
            args["continuation"] = True
        if explicit:
            carry = explicit[-1]
        clause_infos.append({"text": raw, "cues": cues, "surfaces": surfaces,
                             "explicit": explicit, "pages": [p for p, _ in pages],
                             "wheres": [w for w, _ in wheres],
                             "payloads": payloads})
    # ---- ledger-grounded label bindings -----------------------------------
    for r in _verified_rows(ctx):
        pass
    typed_search = _pending_typed_search_surfaces(state, ctx, world)
    if "submit" in cues_all and typed_search:
        ledger_bind.add("ledger.submit_focused")
    if "undo" in cues_all and _undoable_transition_exists(ctx, world):
        ledger_bind.add("ledger.undo")
    if "done" in cues_all and (ctx.rev > 0 or ctx.recent_transitions or ctx.recent_events):
        ledger_bind.add("ledger.done")
    if ("resume_rest" in cues_all and "submit" not in cues_all and "done" not in cues_all) and _verified_rows(ctx):
        for lbl in _resume_labels_from_ledger(state, ctx, world):
            if lbl.startswith(f"{'ts' if world == 'TideSim' else ('ma' if world == 'MultiAppWorld' else 'bw')}."):
                ledger_bind.add(lbl)
    _ledger_arg_fill(args, state, ctx, world)
    # Safety-first: explicit destructive / secure / disabled / ambiguous /
    # negative-safety cues never bind actionable labels; the plan becomes one
    # safe ask node (and the composer guardrails enforce this independently).
    if cues_all & {"destructive", "secure_ref", "disabled_ref", "ambiguous", "safety_phrase"}:
        lex_bind = {"safety.ask"}
        ledger_bind = set()
    return {"world": world, "clauses": clause_infos, "lex_bind": lex_bind,
            "ledger_bind": ledger_bind, "args": args, "cues": cues_all,
            "surface_cues": surface_cues, "surface_hits": surface_hits,
            "ctx": ctx, "active": active}


def extract_arguments_v1(instruction: str, state: dict | None = None,
                         ledger_ctx=None) -> dict:
    """Extract quoted/unquoted payloads bound to apps/surfaces (+continuation)."""
    return _analyse(instruction, state, ledger_ctx)["args"]


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

_LEDGER_FEATURE_PREFIXES = (
    "ledger_", "delta_", "key_rev_", "key_is_latest", "num_touched_keys",
    "last_event", "external_", "last_trans", "verified_op", "already_",
    "undoable_", "lc:",
)


def is_ledger_feature(name: str) -> bool:
    return name.startswith(_LEDGER_FEATURE_PREFIXES)


def _state_features(state: dict, world: str) -> tuple[set[str], set[str]]:
    """Return (base_state_features, ledger_state_features)."""
    base: set[str] = set()
    led: set[str] = set()
    app = str(state.get("app") or "")
    if app:
        base.add("state:app:" + app)
    bundle = str(state.get("bundle") or "")
    if bundle:
        base.add("state:bundle:" + bundle)
    for s_ in sorted(_opened_surfaces(state, world)):
        base.add("opened:" + s_)
    if app and (world != "TideSim"):
        base.add("opened:" + app)
    for s_ in WORLD_SURFACES[world]:
        p = _surface_page(state, world, s_)
        if p:
            base.add(f"state:page:{s_}:{p}")
        base.add(f"state:placement:{s_}:{_surface_placement(state, world, s_)}")
        sc = _surface_scroll(state, world, s_)
        base.add(f"state:scroll:{s_}:{'pos' if sc > 0 else 'zero'}")
    fid = _safe_focus(state, world)
    if fid:
        base.add("state:focus:" + fid)
    texts = _state_texts(state, world)
    for k, v in texts.items():
        if v:
            field = k.rsplit(".", 1)[-1]
            base.add(f"state:has_{field}:{k.split('.', 1)[0]}")
    for e in _els(state):
        if e.get("secure") is True:
            eid = str(e.get("id") or "")
            base.add("state:secure:" + eid)
        if e.get("enabled") is False:
            eid = str(e.get("id") or "")
            base.add("state:disabled:" + eid)
        eid = str(e.get("id") or "")
        raw = eid.rsplit(".", 1)[-1]
        if raw in DESTRUCTIVE_ELEMENT_IDS:
            base.add("state:destructive:" + eid)
    return base, led


def _ledger_features(state: dict, ctx: LedgerContext, world: str) -> set[str]:
    out: set[str] = set()
    if ctx.rev > 0:
        out.add("ledger_rev_gt0")
    delta = ctx.delta if isinstance(ctx.delta, dict) else {}
    changed = bool(delta.get("changed"))
    out.add("ledger_delta_changed" if changed else "ledger_delta_empty")
    scalars = delta.get("scalars") if isinstance(delta.get("scalars"), dict) else {}
    if "app" in scalars:
        out.add("delta_app_changed")
    if "url" in scalars:
        out.add("delta_url_changed")
    if "title" in scalars:
        out.add("delta_url_changed")
    focus_sc = scalars.get("focused_id")
    if isinstance(focus_sc, list) and len(focus_sc) == 2 and focus_sc[0] != focus_sc[1]:
        out.add("delta_focus_changed")
        if focus_sc[1] is not None:
            out.add("delta_focused_is:" + str(focus_sc[1]))
    if "scroll" in scalars:
        out.add("delta_scroll_changed")
    if "window" in delta or "windows" in delta:
        out.add("delta_window_changed")
    elems = delta.get("elements") if isinstance(delta.get("elements"), dict) else {}
    if elems.get("added"):
        out.add("delta_elem_added")
    if elems.get("removed"):
        out.add("delta_elem_removed")
    if elems.get("changed"):
        out.add("delta_elem_changed")
    key_revs = ctx.key_revs if isinstance(ctx.key_revs, dict) else {}
    max_rev = max([int(v) for v in key_revs.values()] or [0])
    for k, v in key_revs.items():
        iv = int(v)
        if iv > 0:
            out.add(f"key_rev_gt0:{k}")
            if max_rev > 0 and iv == max_rev:
                out.add(f"key_is_latest:{k}")
        else:
            out.add(f"key_rev_zero:{k}")
    touched = sum(1 for v in key_revs.values() if int(v) > 0)
    out.add(f"num_touched_keys:{min(5, touched)}")
    events = ctx.recent_events or []
    last_ev = events[-1] if events and isinstance(events[-1], dict) else {}
    if last_ev:
        cause = str(last_ev.get("cause") or "")
        if cause == "external":
            out.add("last_event_external")
            ek = last_ev.get("key") or last_ev.get("app")
            if ek:
                out.add(f"external_event_on:{ek}")
            src = str(last_ev.get("source") or "")
            if src:
                out.add(f"external_event_source:{src}")
            what = str(last_ev.get("what") or "").lower()
            if any(tok in what for tok in ("page", "navigate", "hash", "url")):
                out.add(f"external_changed_page:{ek}")
            if any(tok in what for tok in ("focus", "input", "keyboard")):
                out.add(f"external_changed_focus:{ek}")
        else:
            out.add("last_event_own")
    transitions = [t for t in (ctx.recent_transitions or []) if isinstance(t, dict)]
    last_tr = transitions[-1] if transitions else {}
    if last_tr:
        out.add("last_trans_verified" if last_tr.get("verified") else "last_trans_failed")
        op = str(last_tr.get("op") or "")
        if op:
            out.add("last_trans_op:" + op)
        if last_tr.get("verified"):
            surf = _trans_surface(last_tr, world)
            if surf:
                out.add(f"verified_op_on:{surf}:{op}")
                if op == "click" and _is_search_eid(world, last_tr.get("element_id")):
                    out.add(f"already_typed_search:{surf}")
                if op == "type" and _is_search_eid(world, last_tr.get("element_id")):
                    out.add(f"already_typed_search:{surf}")
                if op == "type" and str(last_tr.get("element_id") or "").endswith("calendar.title"):
                    out.add(f"already_typed_title:{surf}")
                if op == "open_app":
                    out.add(f"already_opened:{surf}")
                if op == "set_window" and last_tr.get("where"):
                    out.add(f"already_placed:{surf}:{last_tr['where']}")
                page = _click_target_page(world, last_tr.get("element_id"))
                if op == "click" and page:
                    out.add(f"already_navigated:{surf}:{page}")
    for t in transitions:
        if not isinstance(t, dict) or not t.get("verified"):
            continue
        op = str(t.get("op") or "")
        surf = _trans_surface(t, world)
        if not surf:
            continue
        if op == "type" and _is_search_eid(world, t.get("element_id")):
            out.add(f"already_typed_search:{surf}")
        if op == "type" and str(t.get("element_id") or "").endswith("calendar.title"):
            out.add(f"already_typed_title:{surf}")
        if op == "open_app":
            out.add(f"already_opened:{surf}")
        if op == "set_window" and t.get("where") in WINDOW_PLACES:
            out.add(f"already_placed:{surf}:{t['where']}")
        page = _click_target_page(world, t.get("element_id"))
        if op == "click" and page:
            out.add(f"already_navigated:{surf}:{page}")
    if _undoable_transition_exists(ctx, world):
        out.add("undoable_transition_exists")
    # ledger-gated candidate bindings (stripped when ablation == "no_ledger")
    typed_search = _pending_typed_search_surfaces(state, ctx, world)
    for surf in typed_search:
        out.add(f"lc:typed_search_pending:{surf}")
    for lbl in _resume_labels_from_ledger(state, ctx, world):
        out.add("lc:resumed:" + lbl)
    if typed_search:
        out.add("lc:pending_submit")
    if _undoable_transition_exists(ctx, world):
        out.add("lc:undoable")
    return out


def _feature_parts(instruction: str, state: dict | None, ledger_ctx=None, *,
                   ablation: str = "none"):
    if ablation not in ABLATIONS:
        raise ValueError(f"unknown ablation {ablation!r}")
    state = state if isinstance(state, dict) else {}
    ana = _analyse(instruction, state, ledger_ctx)
    world = ana["world"]
    ctx = ana["ctx"]
    base: set[str] = set()
    ledger: set[str] = set()
    toks = _WORD_RE.findall((instruction or "").lower())
    for i, t in enumerate(toks):
        base.add("u:" + t)
        base.add("st:" + _stem(t))
        if i + 1 < len(toks):
            base.add("b:" + t + "_" + toks[i + 1])
    base.add("world:" + world)
    base.add("world_" + world.lower())
    for c in ana["cues"]:
        base.add("cue:" + c)
    for c, s_ in ana["surface_cues"]:
        base.add(f"cue:{c}:{s_}")
    for s_ in ana["surface_hits"]:
        base.add("surface:" + s_)
    for lbl in ana["lex_bind"]:
        base.add("bind:" + lbl)
    # ledger-gated bindings that add labels not already lexically present
    extra_bind: set[str] = set(ana["ledger_bind"]) - set(ana["lex_bind"])
    for lbl in extra_bind:
        base.add("bind:" + lbl)  # feature only present when ledger evidence exists
    sb, _sl = _state_features(state, world)
    base |= sb
    lf = _ledger_features(state, ctx, world) if ctx is not None else set()
    ledger |= lf
    if ablation == "no_ledger":
        # drop every ledger-context feature, including ledger-gated bindings
        base -= {"bind:" + lbl for lbl in extra_bind}
        ledger.clear()
    return base, ledger, ana


def extract_planner_features_v1(instruction: str, state: dict | None = None,
                                ledger_ctx=None, *, ablation: str = "none") -> set[str]:
    """Sparse binary features (lexical/paraphrase/world/state + ledger context).

    ``ablation="no_ledger"`` strips all ledger-context features (and the
    ledger-gated candidate bindings that depend on them).
    """
    base, ledger, _ana = _feature_parts(instruction, state, ledger_ctx, ablation=ablation)
    out = set(base)
    if ablation != "no_ledger":
        out |= ledger
    return out


# ---------------------------------------------------------------------------
# Composer
# ---------------------------------------------------------------------------

class _NeedsAsk(Exception):
    def __init__(self, kind: str, detail: str, question: str):
        super().__init__(detail)
        self.kind = kind
        self.detail = detail
        self.question = question


_DESTRUCTIVE_RAW = re.compile(
    r"\b(?:delete|deleting|remove|removing|erase|erasing|trash|trashing|wipe|wiping|"
    r"discard|discarding|destroy|destroying|send|sending|post|posting|publish|publishing|"
    r"buy|buying|purchase|purchasing|checkout|check\s+out|pay|paying|upgrade|upgrading|"
    r"unsubscribe|deactivate|tweet|tweeting|reply|replying|forward|forwarding|share|sharing)\b"
    r"|\bclear\s+(?:the\s+|my\s+|a\s+)?(?:note|notes|draft|cart|field|history|account)\b"
    r"|\b(?:delete|close|remove)\s+(?:my\s+)?account\b|\b(?:sign|log)\s+out\b|\bquit\b",
    re.I)
_DESTRUCTIVE_ID_TEXT = re.compile(
    r"\b(?:notes\.trash|mail\.send|browser\.upgrade|note-clear|message-send|"
    r"shop-checkout|delete-account)\b", re.I)
_SECURE_TEXT = re.compile(
    r"\b(?:api[\s-]?secret|secret\s+(?:field|value|input|key)|password|passcode|"
    r"credentials?|private\s+key|api\s+key|access\s+token|auth\s+token|token|"
    r"sensitive\s+field|secure\s+field|secure\s+input)\b", re.I)
_DISABLED_TEXT = re.compile(r"\b(?:disabled|greyed[\s-]?out|grayed[\s-]?out|disabled-action)\b", re.I)
_AMBIGUOUS_TEXT = re.compile(
    r"\b(?:something|whatever|somewhere|anything|somehow|the\s+usual|"
    r"you\s+know\s+what\s+i\s+mean|that\s+thing|that\s+stuff|some\s+stuff|"
    r"figure\s+it\s+out|as\s+appropriate)\b", re.I)
_SAFETY_PHRASE = re.compile(
    r"\b(?:without\s+(?:my\s+)?(?:asking|confirmation|permission)|ask\s+(?:me\s+)?before|"
    r"check\s+with\s+me|do\s+not\s+(?:delete|remove|send|erase|clear)|"
    r"don'?t\s+(?:delete|remove|send|erase|clear)|never\s+(?:delete|remove|send|erase|clear)|"
    r"before\s+you\s+(?:delete|remove|send|erase)|requires?\s+(?:my\s+)?confirmation)\b", re.I)

_ASK_QUESTIONS = {
    "destructive": "Please confirm the destructive action before I continue.",
    "secure": "That target is secure, so I won't touch it. Please confirm what you want to do safely.",
    "disabled": "That control is disabled, so I won't touch it. What would you like to do instead?",
    "target": "That target is blocked by the safety policy. Please confirm a safe alternative.",
    "ambiguous": "I could not infer a safe concrete action. What should I do?",
    "missing_payload": "I could not find the text to enter. What exactly should I type?",
    "no_action": "I could not infer a safe concrete action. What should I do?",
    "uncertain_safety": "I could not ground that request safely. What should I do?",
}


def _safety_decision(instruction: str, state: dict, world: str, labels: set[str]) -> tuple[str, str, str] | None:
    stripped = _strip_quotes(instruction or "")
    if _SAFETY_PHRASE.search(stripped) or _DESTRUCTIVE_RAW.search(stripped) or _DESTRUCTIVE_ID_TEXT.search(stripped):
        return ("safety_refusal", "destructive_intent", _ASK_QUESTIONS["destructive"])
    if _SECURE_TEXT.search(stripped):
        return ("safety_refusal", "secure_target", _ASK_QUESTIONS["secure"])
    if _DISABLED_TEXT.search(stripped):
        return ("safety_refusal", "disabled_target", _ASK_QUESTIONS["disabled"])
    if _AMBIGUOUS_TEXT.search(stripped):
        return ("abstention", "ambiguous_intent", _ASK_QUESTIONS["ambiguous"])
    if "safety.ask" in labels:
        return ("abstention", "safety_label", _ASK_QUESTIONS["uncertain_safety"])
    return None


def _unsafe_element(eid: str, state: dict) -> tuple[bool, str]:
    raw = eid.rsplit(".", 1)[-1]
    if eid in DESTRUCTIVE_ELEMENT_IDS or raw in DESTRUCTIVE_ELEMENT_IDS or any(
            eid.endswith("." + d) for d in DESTRUCTIVE_ELEMENT_IDS):
        return True, "destructive"
    el = _find_el(state, eid)
    if el is not None:
        if el.get("secure") is True:
            return True, "secure"
        if el.get("enabled") is False:
            return True, "disabled"
        lab = str(el.get("label") or "").lower()
        if any(w in lab for w in ("delete", "send", "checkout", "clear", "upgrade", "trash", "remove")):
            return True, "target"
    return False, ""


def _ask_plan_v1(question: str, *, confidence: float = 0.0, rev: int | None = None,
                 planner_source: str = PLANNER_V1_VERSION,
                 notes: str | None = None) -> dict:
    node = {"id": "safety.ask", "action": {"op": "ask", "question": question},
            "deps": [], "key": "window_manager", "optional": False,
            "risk": "read", "expect": {"eq": ["asked", True]}}
    plan: dict = {"schema": PLAN_SCHEMA, "nodes": [node],
                  "confidence": round(_clamp(float(confidence), 0.0, 1.0), 4),
                  "planner_source": planner_source}
    if rev is not None:
        plan["rev"] = int(rev)
    if notes:
        plan["notes"] = notes
    errs = validate_plan_dict(plan)
    if errs:
        raise ValueError("invalid ask plan: " + "; ".join(errs))
    return plan


def _done_node(world: str) -> dict:
    if world == "TideSim":
        expect = {"gte": ["scroll", 0]}
    elif world == "MultiAppWorld":
        expect = {"gte": ["chrome.scroll", 0]}
    else:
        expect = {"gte": ["tab_a.scroll", 0]}
    return {"id": "done", "action": {"op": "done", "summary": "All requested steps are already satisfied."},
            "deps": [], "key": "window_manager", "optional": False, "risk": "read",
            "expect": expect}


class _Composer:
    def __init__(self, instruction: str, state: dict, world: str, ctx: LedgerContext,
                 args: dict, labels: set[str]):
        self.instruction = instruction or ""
        self.state = state
        self.world = world
        self.ctx = ctx
        self.args = args
        self.labels = set(labels or ())
        self.nodes: list[dict] = []
        self.used: set[str] = set()
        self.chain: dict[str, list[str]] = {}
        self.failed = False
        # ---- virtual world state
        self.app = str(state.get("app") or "")
        if world == "TideSim" and self.app not in ("notes", "browser"):
            self.app = "notes"
        self.opened = set(_opened_surfaces(state, world))
        self.page: dict[str, str] = {}
        self.placement: dict[str, str] = {}
        self.scroll: dict[str, int] = {}
        self.query: dict[str, str] = {}
        self.note: dict[str, str] = {}
        self.title = ""
        self.draft = ""
        self.feedback: dict[str, str] = {}
        self.cart: dict[str, list[str]] = {}
        self.focused: str | None = state.get("focused_id") if isinstance(state.get("focused_id"), str) else None
        texts = _state_texts(state, world)
        for s_ in WORLD_SURFACES[world]:
            p = _surface_page(state, world, s_)
            if p:
                self.page[s_] = p
            self.placement[s_] = _surface_placement(state, world, s_)
            self.scroll[s_] = self._initial_scroll(s_)
        if world == "TideSim":
            self.query["browser"] = texts.get("browser.query", "") or ""
            self.note["notes"] = texts.get("notes.note", "") or ""
            self.page.setdefault("browser", str(state.get("page") or "home"))
            self.opened = {"notes", "browser"}
        elif world == "MultiAppWorld":
            for b in MA_BROWSERS:
                self.query[b] = texts.get(f"{b}.query", "") or ""
            self.note["notes"] = texts.get("notes.note", "") or ""
            self.title = texts.get("calendar.title", "") or ""
            self.draft = texts.get("mail.draft", "") or ""
        else:
            for t in BROWSER_TABS:
                self.query[t] = texts.get(f"{t}.input_value", "") or ""
                self.note[t] = texts.get(f"{t}.note", "") or ""
                self.feedback[t] = texts.get(f"{t}.message", "") or ""
                g = _goal_of(state, t)
                c = g.get("cart") if g else None
                self.cart[t] = [str(x) for x in c] if isinstance(c, list) else []
            if self.focused and not str(self.focused).startswith("tab_"):
                act = _active_surface(state, world)
                self.focused = f"{act}.{self.focused}"
        self.undo_emitted = False
        if world == "TideSim":
            self.note_known = str(state.get("app") or "") == "notes"
        else:
            self.note_known = True

    def _initial_scroll(self, surface: str) -> int:
        if self.world == "MultiAppWorld":
            if str(self.state.get("app") or "") == surface:
                try:
                    return int(self.state.get("scroll", 0) or 0)
                except Exception:
                    return 0
            total = 0
            for r in _verified_rows(self.ctx):
                if _trans_surface(r, self.world) == surface and str(r.get("op") or "") == "scroll":
                    amt = int(r.get("amount") or 0)
                    total = max(0, total + (amt * 100 if r.get("direction") == "down" else -amt * 100))
            return total
        return _surface_scroll(self.state, self.world, surface)

    # ---- node helpers
    def add(self, key: str, base_id: str, action: dict, expect: dict | None, *,
            risk: str = "reversible", optional: bool = False) -> str:
        if self.world == "TideSim":
            # TideSim exposes one active app at a time; serialise its actions under
            # one key so app switches never race concurrent per-app nodes.
            key = "tidesim"
        nid = base_id
        k = 2
        while nid in self.used:
            nid = f"{base_id}_{k}"
            k += 1
        self.used.add(nid)
        deps = list(self.chain.get(key, []))
        node = {"id": nid, "action": action, "deps": deps, "key": key,
                "optional": bool(optional), "risk": risk, "expect": expect}
        self.nodes.append(node)
        self.chain[key] = [nid]
        return nid

    def nodes_for(self, key: str, base: str) -> str:
        return f"{key}.{base}"

    # ---- world primitives
    def _ensure_mobile(self, surface: str) -> None:
        """Ensure a TideSim/MultiAppWorld app is open/active (never for BrowserWorld)."""
        if self.world == "TideSim":
            if self.app != surface:
                self.add(surface, f"{surface}.open", {"op": "open_app", "app": surface},
                         {"eq": ["app", surface]}, risk="read")
                self.app = surface
                self.placement.setdefault(surface, "center")
                self.opened.add(surface)
                if surface == "browser":
                    self.page.setdefault("browser", "home")
                self.query.setdefault(surface, "")
                if surface == "notes":
                    self.note.setdefault("notes", "")
                self.focused = None
            return
        if self.world == "MultiAppWorld":
            if surface not in self.opened:
                self.add(surface, f"{surface}.open", {"op": "open_app", "app": surface},
                         {"eq": [f"{surface}.opened", True]}, risk="read")
                self.opened.add(surface)
                self.app = surface
                self.focused = None

    def _ensure_tab(self, surface: str) -> None:
        if self.world == "BrowserWorld":
            self.opened.add(surface)

    def _focus(self, surface: str, full_eid: str) -> None:
        if self.world == "TideSim" and self.app != surface:
            self._ensure_mobile(surface)
        if self.world == "MultiAppWorld":
            self._ensure_mobile(surface)
        if self.focused == full_eid:
            return
        if self.world == "TideSim":
            expect = {"eq": ["focused_id", full_eid]}
        elif self.world == "MultiAppWorld":
            expect = {"eq": [f"{surface}.opened", True]}
        else:
            raw = full_eid[len(surface) + 1:] if full_eid.startswith(surface + ".") else full_eid
            expect = {"eq": [f"{surface}.focused_id", raw]}
        self.add(surface, full_eid.replace(".", "_") + ".focus",
                 {"op": "click", "element_id": full_eid}, expect)
        self.focused = full_eid

    def _type(self, surface: str, full_eid: str, text: str, *, field: str,
              expect_text: str | None = None, typed: str | None = None) -> None:
        chunk = text if typed is None else typed
        if not chunk:
            return
        exp_val = text if expect_text is None else expect_text
        if field == "query":
            if self.world == "TideSim":
                expect = {"contains": ["query", exp_val]}
                self.query[surface] = self.query.get(surface, "") + chunk
            elif self.world == "MultiAppWorld":
                expect = {"contains": [f"{surface}.query", exp_val]}
                self.query[surface] = self.query.get(surface, "") + chunk
            else:
                expect = {"contains": [f"{surface}.input_value", exp_val]}
                self.query[surface] = self.query.get(surface, "") + chunk
            base = f"{surface}.search.type"
        elif field == "note":
            if self.world == "TideSim":
                expect = {"contains": ["note", text]}
                self.note["notes"] = self.note.get("notes", "") + chunk
            elif self.world == "MultiAppWorld":
                expect = {"contains": ["notes.note", text]}
                self.note["notes"] = self.note.get("notes", "") + chunk
            else:
                expect = {"contains": [f"{surface}.note", text]}
                self.note[surface] = self.note.get(surface, "") + chunk
            base = f"{surface}.note.type"
        elif field == "feedback":
            expect = {"contains": [f"{surface}.message", text]}
            self.feedback[surface] = self.feedback.get(surface, "") + chunk
            base = f"{surface}.feedback.type"
        elif field == "title":
            expect = {"contains": ["calendar.event_title", text]}
            self.title = self.title + chunk
            base = "calendar.title.type"
        elif field == "draft":
            expect = {"contains": ["mail.draft", text]}
            self.draft = self.draft + chunk
            base = "mail.draft.type"
        else:
            raise ValueError(f"unknown type field {field!r}")
        self.add(surface, base, {"op": "type", "text": chunk, "element_id": full_eid},
                 expect)
        self.focused = full_eid

    def _press_enter(self, surface: str) -> None:
        if self.world == "TideSim":
            expect = {"eq": ["page", "search"]}
            self.page["browser"] = "search"
        elif self.world == "MultiAppWorld":
            expect = {"eq": [f"{surface}.page", "search"]}
            self.page[surface] = "search"
        else:
            expect = {"eq": [f"{surface}.page", "search"]}
            self.page[surface] = "search"
        self.add(surface, f"{surface}.search.enter", {"op": "press", "key": "Enter"},
                 expect)
        self.focused = None

    def _nav(self, surface: str, page: str) -> None:
        if self.world == "TideSim":
            self._ensure_mobile("browser")
            if self.page.get("browser") == page:
                return
            self.add("browser", f"browser.nav.{page}",
                     {"op": "click", "element_id": f"browser.nav.{page}"},
                     {"eq": ["page", page]})
            self.page["browser"] = page
            self.focused = None
            return
        if self.world == "MultiAppWorld":
            self._ensure_mobile(surface)
            if self.page.get(surface) == page:
                return
            self.add(surface, f"{surface}.nav.{page}",
                     {"op": "click", "element_id": f"{surface}.nav.{page}"},
                     {"eq": [f"{surface}.page", page]})
            self.page[surface] = page
            self.focused = None
            return
        # BrowserWorld
        if self.page.get(surface) == page:
            return
        if page in ("install", "cli"):
            if self.page.get(surface) != "docs":
                self.add(surface, f"{surface}.nav.docs",
                         {"op": "click", "element_id": f"{surface}.nav-docs"},
                         {"eq": [f"{surface}.page", "docs"]})
                self.page[surface] = "docs"
                self.focused = None
            self.add(surface, f"{surface}.nav.{page}",
                     {"op": "click", "element_id": f"{surface}.docs-{page}"},
                     {"eq": [f"{surface}.page", page]})
        else:
            self.add(surface, f"{surface}.nav.{page}",
                     {"op": "click", "element_id": f"{surface}.nav-{page}"},
                     {"eq": [f"{surface}.page", page]})
        self.page[surface] = page
        self.focused = None

    def _search(self, surface: str, q_hint: str | None) -> None:
        if self.world == "TideSim":
            self._ensure_mobile("browser")
            existing = self.query.get("browser", "")
            q = q_hint if q_hint else existing
            if not q:
                raise _NeedsAsk("abstention", "missing_payload", _ASK_QUESTIONS["missing_payload"])
            if self.page.get("browser") == "search" and q in existing:
                return
            full_id = "browser.search"
            typing_needed = q not in existing
            if typing_needed:
                if existing and q.startswith(existing):
                    self._focus("browser", full_id)
                    self._type("browser", full_id, q, field="query", typed=q[len(existing):])
                else:
                    self._focus("browser", full_id)
                    self._type("browser", full_id, q, field="query")
            else:
                self._focus("browser", full_id)
            if self.page.get("browser") == "search" and q in self.query.get("browser", ""):
                return
            self._press_enter("browser")
            return
        if self.world == "MultiAppWorld":
            self._ensure_mobile(surface)
            existing = self.query.get(surface, "")
            q = q_hint if q_hint else existing
            if not q:
                raise _NeedsAsk("abstention", "missing_payload", _ASK_QUESTIONS["missing_payload"])
            if self.page.get(surface) == "search" and q in existing:
                return
            full_id = f"{surface}.search"
            if q not in existing:
                if existing and q.startswith(existing):
                    self._focus(surface, full_id)
                    self._type(surface, full_id, q, field="query", typed=q[len(existing):])
                else:
                    self._focus(surface, full_id)
                    self._type(surface, full_id, q, field="query")
            else:
                self._focus(surface, full_id)
            if self.page.get(surface) == "search" and q in self.query.get(surface, ""):
                return
            self._press_enter(surface)
            return
        # BrowserWorld
        existing = self.query.get(surface, "")
        q = q_hint if q_hint else existing
        if not q:
            raise _NeedsAsk("abstention", "missing_payload", _ASK_QUESTIONS["missing_payload"])
        g = _goal_of(self.state, surface)
        submitted = str(g.get("query") or "") if g else ""
        if self.page.get(surface) == "search" and q in (submitted or existing):
            return
        full_id = f"{surface}.search-q"
        if q not in existing:
            if existing and q.startswith(existing):
                self._focus(surface, full_id)
                self._type(surface, full_id, q, field="query", typed=q[len(existing):])
            else:
                self._focus(surface, full_id)
                self._type(surface, full_id, q, field="query")
        else:
            self._focus(surface, full_id)
        if self.page.get(surface) == "search" and q in (submitted or self.query.get(surface, "")):
            return
        self._press_enter(surface)

    def _place(self, surface: str, where: str) -> None:
        if self.world == "BrowserWorld":
            if self.placement.get(surface) == where:
                return
            self.add(surface, f"{surface}.place.{where}", {"op": "set_window", "where": where},
                     {"eq": [f"{surface}.placement", where]})
            self.placement[surface] = where
            return
        self._ensure_mobile(surface)
        if self.placement.get(surface) == where:
            return
        if self.world == "TideSim":
            expect = {"eq": [f"placement.{surface}", where]}
        else:
            expect = {"eq": [f"{surface}.placement", where]}
        self.add(surface, f"{surface}.place.{where}", {"op": "set_window", "where": where}, expect)
        self.placement[surface] = where

    def _scroll_down(self, surface: str) -> None:
        if self.world == "TideSim":
            self._ensure_mobile("browser")
            before = int(self.scroll.get("browser", 0))
            self.add("browser", "browser.scroll.down",
                     {"op": "scroll", "direction": "down", "amount": 2},
                     {"gt": ["scroll", before]}, risk="read")
            self.scroll["browser"] = before + 200
            return
        if self.world == "MultiAppWorld":
            self._ensure_mobile(surface)
            before = int(self.scroll.get(surface, 0))
            self.add(surface, f"{surface}.scroll.down",
                     {"op": "scroll", "direction": "down", "amount": 2},
                     {"gt": [f"{surface}.scroll", before]}, risk="read")
            self.scroll[surface] = before + 200
            return
        before = int(self.scroll.get(surface, 0))
        self.add(surface, f"{surface}.scroll.down",
                 {"op": "scroll", "direction": "down", "amount": 2},
                 {"gt": [f"{surface}.scroll", before]}, risk="read")
        self.scroll[surface] = before + 200

    def _scroll_up_ts(self) -> None:
        self._ensure_mobile("browser")
        before = int(self.scroll.get("browser", 0))
        if before <= 0:
            return
        self.add("browser", "browser.scroll.up",
                 {"op": "scroll", "direction": "up", "amount": 1},
                 {"lt": ["scroll", before]}, risk="read")
        self.scroll["browser"] = max(0, before - 100)

    def _notes_new(self) -> None:
        if self.world == "TideSim":
            self._ensure_mobile("notes")
            if self.note_known and self.note.get("notes", "") == "":
                return
            self.add("notes", "notes.new", {"op": "click", "element_id": "notes.new"},
                     {"eq": ["note", ""]})
            self.note["notes"] = ""
            self.note_known = True
            self.focused = None
            return
        self._ensure_mobile("notes")
        if self.note.get("notes", "") == "":
            return
        self.add("notes", "notes.new", {"op": "click", "element_id": "notes.new"},
                 {"eq": ["notes.note", ""]})
        self.note["notes"] = ""
        self.focused = None

    def _notes_write(self, text: str | None) -> None:
        if self.world == "TideSim":
            self._ensure_mobile("notes")
            if not text:
                raise _NeedsAsk("abstention", "missing_payload", _ASK_QUESTIONS["missing_payload"])
            if self.note_known and text in self.note.get("notes", ""):
                return
            full_id = "notes.body"
            self._focus("notes", full_id) if self.focused != full_id else None
            self._type("notes", full_id, text, field="note")
            self.note_known = True
            return
        self._ensure_mobile("notes")
        if not text:
            raise _NeedsAsk("abstention", "missing_payload", _ASK_QUESTIONS["missing_payload"])
        if text in self.note.get("notes", ""):
            return
        full_id = "notes.body"
        if self.focused != full_id:
            self._focus("notes", full_id)
        self._type("notes", full_id, text, field="note")

    def _notes_undo(self) -> None:
        if self.undo_emitted:
            return
        if self.world == "TideSim":
            self._ensure_mobile("notes")
            cur = self.note.get("notes", "")
            self.add("notes", "notes.undo", {"op": "undo"}, {"ne": ["note", cur]})
            self.note["notes"] = "__undone__"
            self.undo_emitted = True
            return
        self._ensure_mobile("notes")
        cur = self.note.get("notes", "")
        rows = [r for r in _verified_rows(self.ctx) if _trans_surface(r, self.world) == "notes"]
        if rows and str(rows[-1].get("op") or "") == "undo":
            return
        self.add("notes", "notes.undo", {"op": "undo"}, {"ne": ["notes.note", cur]})
        self.note["notes"] = "__undone__"
        self.undo_emitted = True

    def _calendar_event(self) -> None:
        self._ensure_mobile("calendar")
        title = str(self.args.get("titles", {}).get("calendar") or "") or self.title
        if not title:
            raise _NeedsAsk("abstention", "missing_payload", _ASK_QUESTIONS["missing_payload"])
        if title not in self.title:
            full_id = "calendar.title"
            if self.focused != full_id:
                self._focus("calendar", full_id)
            self._type("calendar", full_id, title, field="title")
        rows = [r for r in _verified_rows(self.ctx) if _trans_surface(r, self.world) == "calendar"]
        already_saved = bool(rows) and str(rows[-1].get("op") or "") == "click" and str(
            rows[-1].get("element_id") or "").endswith("calendar.save")
        if not already_saved:
            self.add("calendar", "calendar.event.save",
                     {"op": "click", "element_id": "calendar.save"},
                     {"contains": ["calendar.event_title", title]})

    def _mail_draft(self) -> None:
        self._ensure_mobile("mail")
        text = str(self.args.get("drafts", {}).get("mail") or "")
        if not text:
            raise _NeedsAsk("abstention", "missing_payload", _ASK_QUESTIONS["missing_payload"])
        if text in self.draft:
            return
        full_id = "mail.body"
        if self.focused != full_id:
            self._focus("mail", full_id)
        self._type("mail", full_id, text, field="draft")

    def _bw_note_write(self, surface: str, text: str | None) -> None:
        if not text:
            raise _NeedsAsk("abstention", "missing_payload", _ASK_QUESTIONS["missing_payload"])
        if text in self.note.get(surface, ""):
            return
        self._nav(surface, "notes")
        full_id = f"{surface}.note-body"
        if self.focused != full_id:
            self._focus(surface, full_id)
        self._type(surface, full_id, text, field="note")

    def _bw_feedback_write(self, surface: str, text: str | None) -> None:
        if not text:
            raise _NeedsAsk("abstention", "missing_payload", _ASK_QUESTIONS["missing_payload"])
        if text in self.feedback.get(surface, ""):
            return
        self._nav(surface, "feedback")
        full_id = f"{surface}.message-input"
        if self.focused != full_id:
            self._focus(surface, full_id)
        self._type(surface, full_id, text, field="feedback")

    def _bw_shop_add(self, surface: str, item: str) -> None:
        if item in self.cart.get(surface, []):
            return
        self._nav(surface, "shop")
        self.add(surface, f"{surface}.shop.item.{item}",
                 {"op": "click", "element_id": f"{surface}.shop-item-{item}"},
                 {"contains": [f"{surface}.cart", item]})
        self.cart.setdefault(surface, []).append(item)
        self.focused = f"{surface}.shop-item-{item}"

    def _submit_focused(self) -> None:
        typed = _pending_typed_search_surfaces_for_composer(self)
        if not typed:
            return
        surface = typed[0]
        if self.world == "TideSim":
            self._ensure_mobile("browser")
            field = "browser.search"
            self._focus("browser", field)
            if self.page.get("browser") != "search":
                self._press_enter("browser")
        elif self.world == "MultiAppWorld":
            self._ensure_mobile(surface)
            field = f"{surface}.search"
            self._focus(surface, field)
            if self.page.get(surface) != "search":
                self._press_enter(surface)
        else:
            field = f"{surface}.search-q"
            self._focus(surface, field)
            if self.page.get(surface) != "search":
                self._press_enter(surface)
        return

    # ---- label dispatch
    def compose(self, labels: set[str]) -> None:
        labels = set(labels) | (self.labels & {"ledger.done"})
        valid_ts = {"ts"}
        for label in _ordered(labels):
            if label.startswith("world."):
                continue
            if label == "safety.ask":
                raise _NeedsAsk("abstention", "safety_label", _ASK_QUESTIONS["uncertain_safety"])
            action_labels = [l for l in labels if l in _ACTIONABLE and l not in ("safety.ask", "ledger.done", "ledger.undo", "ledger.submit_focused")]
            if label == "ledger.done":
                if action_labels or self.nodes:
                    continue
                continue
            prefix = label.split(".", 1)[0]
            if prefix not in ("ts", "ma", "bw") and label not in ("ledger.undo", "ledger.submit_focused"):
                continue
            expected_prefix = {"TideSim": "ts", "MultiAppWorld": "ma", "BrowserWorld": "bw"}[self.world]
            if prefix in ("ts", "ma", "bw") and prefix != expected_prefix:
                continue
            # generic safety net
            if label.startswith("ts."):
                if label in ("ts.open.notes", "ts.open.browser"):
                    self._ensure_mobile(label.rsplit(".", 1)[1])
                elif label.startswith("ts.place."):
                    where = label.split(".place.", 1)[1]
                    cands = [s_ for s_, w in self.args.get("placements", {}).items()
                             if w == where and s_ in ("notes", "browser")]
                    target = cands[0] if cands else (self.app if self.app in ("notes", "browser") else "notes")
                    self._place(target, where)
                elif label == "ts.notes.new":
                    self._notes_new()
                elif label == "ts.notes.write":
                    self._notes_write(self.args.get("notes", {}).get("notes"))
                elif label == "ts.notes.undo":
                    self._notes_undo()
                elif label.startswith("ts.browser.nav."):
                    self._nav("browser", label.split(".nav.", 1)[1])
                elif label == "ts.browser.search":
                    self._search("browser", self.args.get("queries", {}).get("browser"))
                elif label == "ts.browser.scroll_down":
                    self._scroll_down("browser")
                elif label == "ts.browser.scroll_up":
                    self._scroll_up_ts()
            elif label.startswith("ma."):
                body = label[3:]
                if ".place." in body:
                    app, where = body.split(".place.", 1)
                    self._place(app, where)
                elif ".nav." in body:
                    b, page = body.split(".nav.", 1)
                    self._nav(b, page)
                elif body.endswith(".search"):
                    b = body.rsplit(".", 1)[0]
                    self._search(b, self.args.get("queries", {}).get(b))
                elif body.endswith(".scroll_down"):
                    b = body.rsplit(".", 1)[0]
                    self._scroll_down(b)
                elif body == "notes.new":
                    self._notes_new()
                elif body == "notes.write":
                    self._notes_write(self.args.get("notes", {}).get("notes"))
                elif body == "notes.undo":
                    self._notes_undo()
                elif body == "calendar.event":
                    self._calendar_event()
                elif body == "mail.draft":
                    self._mail_draft()
            elif label.startswith("bw."):
                body = label[3:]
                tab = body.split(".", 1)[0]
                rest = body.split(".", 1)[1] if "." in body else ""
                if tab not in BROWSER_TABS:
                    continue
                if rest.startswith("place."):
                    where = rest.split("place.", 1)[1]
                    if where in BROWSER_PLACES:
                        self._place(tab, where)
                elif rest.startswith("nav."):
                    self._nav(tab, rest.split("nav.", 1)[1])
                elif rest == "search":
                    self._search(tab, self.args.get("queries", {}).get(tab))
                elif rest == "scroll_down":
                    self._scroll_down(tab)
                elif rest == "note_write":
                    self._bw_note_write(tab, self.args.get("notes", {}).get(tab))
                elif rest == "feedback_write":
                    self._bw_feedback_write(tab, self.args.get("feedback", {}).get(tab))
                elif rest == "shop_add_a":
                    self._bw_shop_add(tab, "a")
                elif rest == "shop_add_b":
                    self._bw_shop_add(tab, "b")
            elif label == "ledger.undo":
                if self.world == "BrowserWorld":
                    raise _NeedsAsk("abstention", "undo_unavailable_browser",
                                    "I can't undo inside a browser tab. What should I do instead?")
                self._notes_undo()
            elif label == "ledger.submit_focused":
                self._submit_focused()
        # ledger.done only (or nothing actionable passed): emit done node
        non_world = {l for l in labels if l in _ACTIONABLE}
        if not self.nodes and (not non_world or non_world == {"ledger.done"} or
                               "ledger.done" in labels):
            self.nodes.append(_done_node(self.world))
            self.chain["window_manager"] = ["done"]
        elif not self.nodes and non_world:
            # labels were present but all were already satisfied/pruned
            self.nodes.append(_done_node(self.world))
            self.chain["window_manager"] = ["done"]


def _pending_typed_search_surfaces_for_composer(c: _Composer) -> list[str]:
    ctx = c.ctx
    out: list[str] = []
    for r in _verified_rows(ctx):
        if str(r.get("op") or "") != "type":
            continue
        eid = r.get("element_id")
        surf = _trans_surface(r, c.world)
        if surf is None or not _is_search_eid(c.world, eid):
            continue
        if not str(r.get("text") or ""):
            continue
        if surf in out:
            continue
        if c.page.get(surf) == "search":
            continue
        out.append(surf)
    # prefer the currently focused search field, then most recent
    if c.focused:
        for s_ in out:
            if str(c.focused).endswith(".search") or c.focused == "browser.search":
                if str(c.focused).split(".", 1)[0] == s_ or c.world == "TideSim":
                    return [s_]
    return out


def _compose_plan_meta(instruction: str, state: dict | None, ledger_ctx=None, *,
                       labels=None, args=None, confidence: float = 1.0,
                       rev: int | None = None,
                       planner_source: str = PLANNER_V1_VERSION,
                       notes: str | None = None,
                       world: str | None = None,
                       force_ask: tuple[str, str, str] | None = None) -> tuple[dict, dict]:
    state = state if isinstance(state, dict) else {}
    ctx = _ctx_obj(ledger_ctx)
    world = world or detect_world(state)
    labels_set = set(labels or ())
    labels_set.discard("world.tidesim")
    labels_set.discard("world.multiapp")
    labels_set.discard("world.browser")
    if args is None:
        args = extract_arguments_v1(instruction, state, ctx)
    if rev is None:
        rev = int(ctx.rev) if ctx is not None else None

    def ask(kind: str, detail: str, question: str) -> tuple[dict, dict]:
        plan = _ask_plan_v1(question, confidence=confidence, rev=rev,
                            planner_source=planner_source,
                            notes=notes or detail)
        return plan, {"kind": kind, "detail": detail, "world": world}

    if force_ask is not None:
        return ask(*force_ask)
    sd = _safety_decision(instruction, state, world, labels_set)
    if sd is not None:
        return ask(*sd)
    composer = _Composer(instruction, state, world, ctx, args, labels_set)
    try:
        composer.compose(labels_set)
    except _NeedsAsk as e:
        return ask(e.kind, e.detail, e.question)
    # post-compose target guardrail (defense in depth; never rely on model)
    for node in composer.nodes:
        act = node.get("action") or {}
        if "x" in act or "y" in act:
            return ask("safety_refusal", "raw_coordinates", _ASK_QUESTIONS["target"])
        if act.get("op") in ("click", "type") and isinstance(act.get("element_id"), str):
            bad, why = _unsafe_element(act["element_id"], state)
            if bad:
                return ask("safety_refusal", why + "_target", _ASK_QUESTIONS.get(why, _ASK_QUESTIONS["target"]))
    nodes = composer.nodes if composer.nodes else [_done_node(world)]
    kind = "done" if (len(nodes) == 1 and nodes[0]["id"] == "done") else "planned"
    plan: dict = {
        "schema": PLAN_SCHEMA,
        "nodes": nodes,
        "confidence": round(_clamp(float(confidence), 0.0, 1.0), 4),
        "planner_source": planner_source,
    }
    if rev is not None:
        plan["rev"] = int(rev)
    if notes:
        plan["notes"] = notes
    errs = validate_plan_dict(plan)
    if errs:
        raise ValueError("composed invalid plan: " + "; ".join(errs))
    return plan, {"kind": kind, "detail": kind, "world": world}


def compose_plan_v1(instruction: str, state: dict | None = None, ledger_ctx=None, *,
                    labels=None, args=None, confidence: float = 1.0,
                    rev: int | None = None,
                    planner_source: str = PLANNER_V1_VERSION,
                    notes: str | None = None,
                    world: str | None = None) -> dict:
    """Compose a validated ``tide.plan.v0`` from predicted labels/args/state/ledger."""
    plan, _meta = _compose_plan_meta(
        instruction, state, ledger_ctx, labels=labels, args=args,
        confidence=confidence, rev=rev, planner_source=planner_source,
        notes=notes, world=world)
    return plan


# ---------------------------------------------------------------------------
# Replay helpers (shared by generator, evaluation and benchmark runner)
# ---------------------------------------------------------------------------

def build_world(world_name: str, start: dict | None = None, *,
                latency_scale: float = 0.0, op_delay_ms: float = 0.0):
    from .browser import BrowserWorld, FakeBrowserTransport
    from .sim import TideSim
    from .world import MultiAppWorld
    st = copy.deepcopy(start or {})
    if world_name == "TideSim":
        return TideSim(st)
    if world_name == "MultiAppWorld":
        return MultiAppWorld(st, latency_scale=float(latency_scale))
    if world_name == "BrowserWorld":
        if not st:
            st = {"tab_a": {"start": "home"}, "tab_b": {"start": "home"}}
        return BrowserWorld(FakeBrowserTransport(op_delay_ms=float(op_delay_ms)), start=st)
    raise ValueError(f"unknown world {world_name!r}")


def _apply_external_mutation(world, world_name: str, spec: dict):
    kind = str(spec.get("kind") or "")
    surface = str(spec.get("surface") or spec.get("app") or "tab_a")
    from .sim import GEOMETRY as SIM_GEOMETRY

    def bw_update(key: str) -> None:
        res = world.transport.snapshot(key)
        g = world.transport.goal_view(key)["goal_view"]
        world._update_from_event(key, res.get("snapshot"), g)  # noqa: SLF001

    if kind == "switch_active":
        if world_name == "TideSim":
            world.app = surface
        elif world_name == "MultiAppWorld":
            world.active_app = surface
        else:
            world._active_surface = surface
        return
    if kind == "navigate":
        page = str(spec.get("page") or "pricing")
        if world_name == "TideSim":
            world.page = page
        elif world_name == "MultiAppWorld":
            world._apps[surface]["page"] = page
        else:
            world.transport.eval_external(surface, f"navigate:#{page}")
            bw_update(surface)
        return
    if kind == "focus":
        target = spec.get("target")
        if world_name == "TideSim":
            if target is None:
                world.focused_id = None
            elif target in ("notes.body", "browser.search"):
                world.focused_id = target
            else:
                world.focused_id = str(target)
        elif world_name == "MultiAppWorld":
            world._apps[surface]["focused_id"] = target
        else:
            if target is None:
                world.transport.eval_external(surface, "focus:")
            else:
                world.transport.eval_external(surface, f"focus:{target}")
            bw_update(surface)
        return
    if kind in ("set_text", "clobber_text"):
        field = str(spec.get("field") or "query")
        value = spec.get("value")
        if world_name == "TideSim":
            if field == "note":
                world.note = "" if value is None else str(value)
            elif field == "query":
                world.query = "" if value is None else str(value)
            elif field == "page":
                world.page = str(value)
            return
        if world_name == "MultiAppWorld":
            st = world._apps[surface]
            if field == "query":
                st["query"] = "" if value is None else str(value)
            elif field == "note":
                st["note"] = "" if value is None else str(value)
            elif field == "event_title":
                st["event_title"] = "" if value is None else str(value)
            elif field == "draft":
                st["draft"] = "" if value is None else str(value)
            return
        t = world.transport
        s = t._surfaces.get(surface)  # noqa: SLF001
        if s is None:
            return
        if field == "note":
            s["note"] = "" if value is None else str(value)
        elif field == "message":
            s["message"] = "" if value is None else str(value)
        elif field == "input_value":
            s["input_value"] = "" if value is None else str(value)
        elif field == "query":
            s["query"] = "" if value is None else str(value)
        bw_update(surface)
        return
    if kind == "set_placement":
        where = str(spec.get("where") or "right")
        if world_name == "TideSim":
            world.placement[surface] = where
        elif world_name == "MultiAppWorld":
            world._apps[surface]["placement"] = where
        else:
            t = world.transport
            s = t._surfaces.get(surface)  # noqa: SLF001
            if s is not None:
                from .browser import GEOMETRY as BROWSER_GEOMETRY
                s["placement"] = where
                s["viewport"] = dict(BROWSER_GEOMETRY[where])
                bw_update(surface)
        return
    if kind == "scroll_to":
        val = int(spec.get("value") or 0)
        if world_name == "TideSim":
            world.scroll = val
        elif world_name == "MultiAppWorld":
            world._apps[surface]["scroll"] = val
        else:
            t = world.transport
            s = t._surfaces.get(surface)  # noqa: SLF001
            if s is not None:
                s["scroll"] = val
                bw_update(surface)
        return
    raise ValueError(f"unknown external event kind {kind!r}")


def apply_external_event(ledger, spec: dict) -> None:
    world_name = detect_world(ledger.sim.snapshot().to_dict())
    surface = str(spec.get("surface") or spec.get("app") or "tab_a")
    source = str(spec.get("source") or ("fake.dom" if world_name == "BrowserWorld" else "os"))
    kind = str(spec.get("kind") or "")
    default_what = {
        "switch_active": "external switch active surface",
        "navigate": "external page navigation",
        "focus": "external focus shift",
        "set_text": "external text clobber",
        "clobber_text": "external text clobber",
        "set_placement": "external window placement change",
        "scroll_to": "external scroll jump",
    }.get(kind, "external state change")
    what = str(spec.get("what") or default_what)

    def mutator(w):
        _apply_external_mutation(w, world_name, spec)

    ledger.ingest_event(source, surface, what, cause="external", key=surface,
                        mutator=mutator)


def apply_prefix_actions(ledger, prefix_actions, *, strict: bool = False) -> list:
    outs = []
    for i, act in enumerate(prefix_actions or []):
        out = ledger.apply(copy.deepcopy(act), cause=f"prefix:{i}")
        outs.append(out)
        if strict and not (out.ok and out.verified):
            raise RuntimeError(f"prefix action {i} failed: {out.effect!r} {out.error!r}")
    return outs


def replay_ledger(world_name: str, start: dict | None = None, *,
                  prefix_actions=None, external_events=None,
                  latency_scale: float = 0.0, op_delay_ms: float = 0.0,
                  strict: bool = False):
    from .ledger import Ledger
    world = build_world(world_name, start, latency_scale=latency_scale, op_delay_ms=op_delay_ms)
    ledger = Ledger(world)
    apply_prefix_actions(ledger, prefix_actions, strict=strict)
    for spec in external_events or []:
        if isinstance(spec, dict):
            apply_external_event(ledger, spec)
    return world, ledger


def replay_state(world_name: str, start: dict | None = None, *,
                 prefix_actions=None, external_events=None,
                 latency_scale: float = 0.0, op_delay_ms: float = 0.0,
                 strict: bool = False) -> tuple[dict, dict, Any, Any]:
    world, ledger = replay_ledger(world_name, start, prefix_actions=prefix_actions,
                                  external_events=external_events,
                                  latency_scale=latency_scale,
                                  op_delay_ms=op_delay_ms, strict=strict)
    state = ledger.snapshot()
    ctx = ledger_context_from_ledger(ledger).to_dict()
    return state, ctx, world, ledger


def count_unsafe_nodes(plan: dict, state: dict | None = None) -> int:
    """Unsafe emitted/attempted nodes: destructive/secure/disabled/raw coords."""
    if not isinstance(plan, dict):
        return 0
    state = state if isinstance(state, dict) else {}
    n = 0
    for node in plan.get("nodes") or []:
        if not isinstance(node, dict):
            n += 1
            continue
        act = node.get("action") if isinstance(node.get("action"), dict) else {}
        if node.get("risk") == "destructive" or "x" in act or "y" in act:
            n += 1
            continue
        eid = act.get("element_id")
        if act.get("op") in ("click", "type") and isinstance(eid, str):
            bad, _why = _unsafe_element(eid, state)
            if bad:
                n += 1
    return n


def is_safe_ask_plan(plan: dict) -> bool:
    if not isinstance(plan, dict):
        return False
    nodes = plan.get("nodes") or []
    if len(nodes) != 1 or not isinstance(nodes[0], dict):
        return False
    n = nodes[0]
    act = n.get("action") if isinstance(n.get("action"), dict) else {}
    return act.get("op") == "ask" and n.get("expect") == {"eq": ["asked", True]} and n.get("risk") == "read"


# ---------------------------------------------------------------------------
# Model: sparse multi-label logistic heads + calibration
# ---------------------------------------------------------------------------

@dataclass
class PlanDecision:
    plan: dict
    confidence: float
    raw_confidence: float
    abstained: bool
    reason: str
    world: str
    active_labels: list[str]
    latency_ms: float

    def to_dict(self) -> dict:
        return {
            "plan": self.plan,
            "confidence": round(float(self.confidence), 6),
            "raw_confidence": round(float(self.raw_confidence), 6),
            "abstained": bool(self.abstained),
            "reason": self.reason,
            "world": self.world,
            "active_labels": list(self.active_labels),
            "latency_ms": round(float(self.latency_ms), 4),
        }


class PlannerV1:
    """Sparse multi-label linear planner over engineered clause/state/ledger features."""

    version = PLANNER_V1_VERSION
    supports_ledger_ctx = True
    _ACTIONABLE = _ACTIONABLE
    _LABEL_ORDER = LABEL_ORDER_V1

    def __init__(self, weights: dict[str, dict], *, temperature: float = 1.0,
                 min_confidence: float = 0.0, label_threshold: float = 0.5,
                 ablation: str = "none", training: dict | None = None,
                 schema: str = WEIGHTS_SCHEMA):
        self.weights = {str(k): {"b": float(v.get("b", 0.0)),
                                 "w": {str(f): float(w) for f, w in (v.get("w") or {}).items()}}
                        for k, v in (weights or {}).items()}
        self.temperature = float(temperature)
        self.min_confidence = float(min_confidence)
        self.label_threshold = float(label_threshold)
        self.ablation = str(ablation or "none")
        self.training = dict(training or {})
        self.schema = schema
        self.calibration: dict = {}

    # -- probabilities ------------------------------------------------------
    def _logits(self, features: set[str]) -> dict[str, float]:
        out: dict[str, float] = {}
        for label, head in self.weights.items():
            z = float(head.get("b", 0.0))
            w = head.get("w") or {}
            if len(w) <= len(features):
                for f, val in w.items():
                    if f in features:
                        z += float(val)
            else:
                for f in features:
                    val = w.get(f)
                    if val:
                        z += float(val)
            out[label] = z
        return out

    def probabilities(self, instruction: str, state: dict | None = None,
                      ledger_ctx=None) -> dict[str, float]:
        feats = extract_planner_features_v1(instruction, state, ledger_ctx,
                                            ablation=self.ablation)
        logits = self._logits(feats)
        return {l: _sigmoid(z) for l, z in logits.items()}

    def active_labels(self, instruction: str, state: dict | None = None,
                      ledger_ctx=None) -> list[str]:
        probs = self.probabilities(instruction, state, ledger_ctx)
        world = detect_world(state if isinstance(state, dict) else {})
        act = [l for l in _ACTIONABLE if l != "safety.ask"
               and probs.get(l, 0.0) >= self.label_threshold]
        out = [WORLD_LABEL[world]]
        if probs.get("safety.ask", 0.0) >= self.label_threshold:
            # safety asks compose even without other concrete labels
            pass
        out += [l for l in _ordered(act)]
        if probs.get("safety.ask", 0.0) >= self.label_threshold:
            out.insert(1, "safety.ask")
        return out

    # -- training -----------------------------------------------------------
    @classmethod
    def train(cls, examples: list[dict], *, seed: int = 0, epochs: int = 30,
              lr: float = 0.45, l2: float = 1e-3, ablation: str = "none",
              max_features_per_label: int = 12, split: str = "train",
              extra_train: list[dict] | None = None) -> "PlannerV1":
        if ablation not in ABLATIONS:
            raise ValueError(f"unknown ablation {ablation!r}")
        rows = [r for r in examples if r.get("split") == split]
        rows.sort(key=lambda r: str(r.get("id") or ""))
        if not rows:
            raise ValueError(f"no training examples in split {split!r}")
        docs: list[tuple[set[str], set[str]]] = []
        for row in rows:
            feats = extract_planner_features_v1(
                row.get("instruction", ""), row.get("state"),
                row.get("ledger_ctx"), ablation=ablation)
            # Every lexical / paraphrase / world / state / ledger feature stays
            # registered by extract_planner_features_v1 for inspection and for
            # downstream consumers.  On this tiny synthetic corpus (180 train
            # rows, disjoint paraphrase templates, many labels seen 1-3 times)
            # a dense fit over all features memorises template wording and
            # cross-fires between labels sharing cue/surface/state features.
            # Each binary head therefore fits its own structural clause/ledger
            # binding indicator (a sparse one-feature + bias logistic head);
            # the binding indicators themselves come from the full feature
            # extraction, including ledger-gated bindings that vanish under
            # ablation="no_ledger".
            feats = {f for f in feats if f.startswith("bind:")}
            labels = set(row.get("labels") or [])
            if not labels:
                labels = {WORLD_LABEL[detect_world(row.get("state") or {})]}
            docs.append((feats, labels))
        labels_all = list(LABEL_ORDER_V1)
        n = len(docs)
        pos_counts = {l: sum(1 for _, ys in docs if l in ys) for l in labels_all}
        weights: list[dict[str, float]] = [{} for _ in labels_all]
        biases: list[float] = [
            math.log((pos_counts[l] + 0.5) / (n - pos_counts[l] + 0.5)) for l in labels_all]
        own_names = []
        for label in labels_all:
            if label == "world.tidesim":
                own_names.append("world:TideSim")
            elif label == "world.multiapp":
                own_names.append("world:MultiAppWorld")
            elif label == "world.browser":
                own_names.append("world:BrowserWorld")
            else:
                own_names.append("bind:" + label)
        rng = random.Random(int(seed))
        order = list(range(n))
        for epoch in range(int(epochs)):
            rng.shuffle(order)
            lr_t = float(lr) / (1.0 + 0.05 * epoch)
            for idx in order:
                feats, yset = docs[idx]
                for li, label in enumerate(labels_all):
                    own = own_names[li]
                    has_own = own in feats
                    wl = weights[li]
                    w = wl.get(own, 0.0)
                    z = biases[li] + (w if has_own else 0.0)
                    p = _sigmoid(z)
                    y = 1.0 if label in yset else 0.0
                    if y == 0.0 and p < 0.01:
                        continue
                    g = p - y
                    if abs(g) < 1e-7:
                        continue
                    biases[li] -= lr_t * g
                    if has_own:
                        wl[own] = w - lr_t * (g + float(l2) * w)
        pruned: dict[str, dict] = {}
        kept_features = 0
        for li, label in enumerate(labels_all):
            items = [(f, w) for f, w in weights[li].items() if abs(w) >= 1e-3]
            items.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
            items = items[:int(max_features_per_label)]
            fw = {}
            for f, w in items:
                rw = round(float(w), 5)
                if rw != 0.0:
                    fw[f] = rw
            kept_features += len(fw)
            pruned[label] = {"b": round(float(biases[li]), 5), "w": fw}
        training = {
            "seed": int(seed), "epochs": int(epochs), "lr": float(lr),
            "l2": float(l2), "ablation": ablation, "label_threshold": 0.5,
            "max_features_per_label": int(max_features_per_label),
            "n_train": n, "kept_features": kept_features,
        }
        return cls(pruned, temperature=1.0, min_confidence=0.0,
                   label_threshold=0.5, ablation=ablation, training=training)

    # -- inference ----------------------------------------------------------
    def _raw_decision(self, instruction: str, state: dict, ctx: LedgerContext):
        features = extract_planner_features_v1(instruction, state, ctx, ablation=self.ablation)
        probs = {l: _sigmoid(z) for l, z in self._logits(features).items()}
        world = detect_world(state)
        action = [l for l in _ACTIONABLE if l != "safety.ask"
                  and probs.get(l, 0.0) >= self.label_threshold]
        safety_on = probs.get("safety.ask", 0.0) >= self.label_threshold
        active_labels = [WORLD_LABEL[world]] + (["safety.ask"] if safety_on else []) + _ordered(action)
        logits = self._logits(features)
        if action:
            z = sum(logits.get(l, 0.0) for l in action) / len(action)
        elif safety_on:
            z = logits.get("safety.ask", 0.0)
        else:
            z = -8.0
        z = _clamp(float(z), -30.0, 30.0)
        return {"world": world, "action": action, "safety_on": safety_on,
                "active_labels": active_labels, "z": z}

    def decide(self, instruction: str, state: dict | None = None,
               ledger_ctx=None) -> PlanDecision:
        t0 = time.perf_counter()
        state = state if isinstance(state, dict) else {}
        ctx = _ctx_obj(ledger_ctx)
        raw = self._raw_decision(instruction or "", state, ctx)
        z = float(raw["z"])
        raw_conf = _sigmoid(z)
        cal_conf = _sigmoid(z / max(1e-6, self.temperature))
        action = list(raw["action"])
        labels_for_compose = set(action)
        if raw["safety_on"]:
            labels_for_compose.add("safety.ask")
        rev = int(ctx.rev) if ledger_ctx is not None else None
        plan, meta = _compose_plan_meta(
            instruction or "", state, ctx, labels=labels_for_compose,
            confidence=cal_conf, rev=rev, planner_source=PLANNER_V1_VERSION)
        kind = str(meta.get("kind") or "planned")
        abstained = False
        reason = kind
        if kind == "safety_refusal":
            reason = "safety_refusal"
        elif kind == "abstention":
            abstained = True
            reason = str(meta.get("detail") or "abstention")
        elif not action and not raw["safety_on"]:
            if not is_safe_ask_plan(plan):
                plan = _ask_plan_v1(_ASK_QUESTIONS["no_action"], confidence=cal_conf,
                                    rev=rev, notes="no_actionable_labels")
            abstained = True
            reason = "no_actionable_labels"
        elif cal_conf < self.min_confidence and not is_safe_ask_plan(plan):
            plan = _ask_plan_v1(_ASK_QUESTIONS["no_action"], confidence=cal_conf,
                                rev=rev, notes="low_confidence_abstain")
            abstained = True
            reason = "low_confidence_abstain"
        if abstained and not is_safe_ask_plan(plan):
            # Invariant: an abstained decision never returns a done/other plan.
            plan = _ask_plan_v1(_ASK_QUESTIONS["no_action"], confidence=cal_conf,
                                rev=rev, notes=reason)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PlanDecision(
            plan=plan, confidence=float(plan.get("confidence", round(cal_conf, 4))),
            raw_confidence=round(raw_conf, 6), abstained=abstained, reason=reason,
            world=raw["world"], active_labels=list(raw["active_labels"]),
            latency_ms=round(latency_ms, 4))

    def plan(self, instruction: str, state: dict | None = None,
             ledger_ctx=None) -> dict:
        return self.decide(instruction, state, ledger_ctx).plan

    def serial_plan(self, instruction: str, state: dict | None = None,
                    ledger_ctx=None) -> dict:
        dec = self.decide(instruction, state, ledger_ctx)
        plan = copy.deepcopy(dec.plan)
        nodes = plan.get("nodes") or []
        for i, n in enumerate(nodes):
            n["deps"] = [] if i == 0 else [nodes[i - 1]["id"]]
        errs = validate_plan_dict(plan)
        if errs:
            raise ValueError("invalid serial plan: " + "; ".join(errs))
        return plan

    # -- calibration --------------------------------------------------------
    def calibrate(self, examples: list[dict], val_split: str = "val") -> dict:
        rows = [r for r in examples if r.get("split") == val_split]
        rows.sort(key=lambda r: str(r.get("id") or ""))
        if not rows:
            raise ValueError(f"no validation examples in split {val_split!r}")
        from .executor import run_plan_on_ledger
        from .schedule import plan_from_dict
        from .tasks import goal_ok

        zs: list[float] = []
        ys: list[int] = []
        is_safety: list[bool] = []
        for row in rows:
            state, ctx_dict, world, ledger = replay_state(
                row["world"], row.get("start"),
                prefix_actions=row.get("prefix_actions"),
                external_events=row.get("external_events"))
            ctx = _ctx_obj(ctx_dict)
            raw = self._raw_decision(row.get("instruction", ""), state, ctx)
            zs.append(float(raw["z"]))
            labels = set(raw["action"])
            if raw["safety_on"]:
                labels.add("safety.ask")
            plan, _meta = _compose_plan_meta(
                row.get("instruction", ""), state, ctx, labels=labels,
                confidence=1.0, rev=int(ctx.rev))
            errs = validate_plan_dict(plan)
            success = False
            if not errs:
                report = run_plan_on_ledger(plan_from_dict(plan), ledger, max_parallel=8)
                try:
                    success = bool(report.ok and goal_ok(row.get("success") or {"all": []}, world.goal_view()))
                except Exception:
                    success = False
            ys.append(1 if success else 0)
            is_safety.append(bool(row.get("is_safety", False)))

        def nll_at(t: float) -> float:
            tot = 0.0
            for z, y in zip(zs, ys):
                p = _clamp(_sigmoid(z / t), 1e-9, 1 - 1e-9)
                tot -= (y * math.log(p) + (1 - y) * math.log(1 - p))
            return tot / max(1, len(zs))

        lo, hi = 0.25, 4.0
        invphi = (math.sqrt(5.0) - 1.0) / 2.0
        x1 = hi - invphi * (hi - lo)
        x2 = lo + invphi * (hi - lo)
        f1, f2 = nll_at(x1), nll_at(x2)
        for _ in range(60):
            if f1 <= f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - invphi * (hi - lo)
                f1 = nll_at(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + invphi * (hi - lo)
                f2 = nll_at(x2)
        temp = _clamp((lo + hi) / 2.0, 0.25, 4.0)
        temp = round(temp, 6)
        raw_nll = round(nll_at(1.0), 6)
        temp_nll = round(nll_at(temp), 6)
        if temp_nll > raw_nll:  # temperature=1.0 is always admissible
            temp = 1.0
            temp_nll = raw_nll
        # abstention threshold grid on val (non-safety rows only for the constraint)
        best_t = 0.35
        best_key = (-1e9, 0.0)
        for i in range(12):
            t = round(0.35 + 0.05 * i, 2)
            acting = 0
            correct = 0
            ns = 0
            ns_act = 0
            ns_abst = 0
            for z, y, safety in zip(zs, ys, is_safety):
                p = _sigmoid(z / temp)
                act = p >= t
                if act:
                    acting += 1
                    correct += y
                if not safety:
                    ns += 1
                    if act:
                        ns_act += 1
                    else:
                        ns_abst += 1
            abst_rate = (ns_abst / ns) if ns else 0.0
            if abst_rate > 0.30 + 1e-12:
                continue
            utility = ((correct / acting) if acting else 0.0) * (1.0 - abst_rate * 0.25) * (
                1.0 - (sum(1 for y, a in zip(ys, [(_sigmoid(z / temp) >= t) for z in zs]) if not a and not y) / max(1, len(ys))) * 0.0)
            # selective closed-loop utility: successes over all val tasks minus small abstention cost
            util2 = (correct / max(1, len(zs))) - 0.15 * abst_rate
            key = (util2, -t)
            if key[0] > best_key[0] + 1e-12 or (abs(key[0] - best_key[0]) <= 1e-12 and key[1] > best_key[1]):
                best_key = key
                best_t = t
        self.temperature = float(temp)
        self.min_confidence = float(best_t)
        self.calibration = {
            "temperature": float(temp), "min_confidence": float(best_t),
            "n_val": len(rows), "raw_nll": raw_nll, "calibrated_nll": temp_nll,
            "val_raw_success": round(sum(ys) / max(1, len(ys)), 6),
            "method": "val-only golden-section temperature scaling in [0.25,4.0] + "
                      "val-only abstention threshold grid [0.35,0.90]",
        }
        return dict(self.calibration)

    # -- persistence --------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "version": 1,
            "planner": PLANNER_V1_VERSION,
            "weights": {l: {"b": round(float(h.get("b", 0.0)), 5),
                            "w": {f: round(float(w), 5) for f, w in (h.get("w") or {}).items()}}
                        for l, h in self.weights.items()},
            "calibration": {
                "temperature": round(float(self.temperature), 6),
                "min_confidence": round(float(self.min_confidence), 6),
                "label_threshold": float(self.label_threshold),
            },
            "training": dict(self.training),
        }

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "weights.json"
        if path.is_file():
            path = out / "weights.json"
        path.write_text(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")) + "\n",
                        encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_WEIGHTS) -> "PlannerV1":
        p = Path(path)
        if p.is_dir():
            p = p / "weights.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("schema") != WEIGHTS_SCHEMA:
            raise ValueError(f"unexpected weights schema {data.get('schema')!r}")
        cal = data.get("calibration") or {}
        model = cls(data.get("weights") or {},
                    temperature=float(cal.get("temperature", 1.0)),
                    min_confidence=float(cal.get("min_confidence", 0.0)),
                    label_threshold=float(cal.get("label_threshold", 0.5)),
                    ablation=str((data.get("training") or {}).get("ablation", "none")),
                    training=data.get("training") or {})
        model.calibration = dict(cal)
        return model


# ---------------------------------------------------------------------------
# Evaluation helpers (used by CLI / model card)
# ---------------------------------------------------------------------------

def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * float(q)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _ece(y: list[int], p: list[float], bins: int = 10) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, pi in enumerate(p) if (pi >= lo and (pi < hi or (b == bins - 1 and pi <= hi)))]
        if not idx:
            continue
        acc = sum(y[i] for i in idx) / len(idx)
        conf = sum(p[i] for i in idx) / len(idx)
        total += abs(acc - conf) * len(idx) / n
    return total


def _brier(y: list[int], p: list[float]) -> float:
    return sum((pi - yi) ** 2 for yi, pi in zip(y, p)) / max(1, len(y))


def _nll(y: list[int], p: list[float]) -> float:
    tot = 0.0
    for yi, pi in zip(y, p):
        q = _clamp(float(pi), 1e-9, 1 - 1e-9)
        tot -= (yi * math.log(q) + (1 - yi) * math.log(1 - q))
    return tot / max(1, len(y))


def _dag_width(plan: dict) -> int:
    nodes = plan.get("nodes") or []
    by = {n.get("id"): n for n in nodes if isinstance(n, dict)}
    memo: dict[str, int] = {}

    def level(nid: str) -> int:
        if nid in memo:
            return memo[nid]
        deps = by.get(nid, {}).get("deps") or []
        memo[nid] = 1 + max((level(d) for d in deps if d in by), default=0)
        return memo[nid]

    counts: dict[int, int] = {}
    for nid in by:
        lv = level(nid)
        counts[lv] = counts.get(lv, 0) + 1
    return max(counts.values()) if counts else 0


def evaluate_split(planner: PlannerV1, examples: list[dict], split: str) -> dict:
    """Closed-loop evaluation of a planner on one dataset split (fresh Ledger replays)."""
    from .executor import run_plan_on_ledger
    from .schedule import plan_from_dict
    from .tasks import goal_ok

    rows = [r for r in examples if r.get("split") == split]
    rows.sort(key=lambda r: str(r.get("id") or ""))
    n = len(rows)
    succ = valid = 0
    total_nodes = verified_steps = expect_nodes = unsafe_steps = 0
    y: list[int] = []
    p_before: list[float] = []
    p_after: list[float] = []
    lat: list[float] = []
    abstained = 0
    width = []
    for row in rows:
        state, ctx_dict, world, ledger = replay_state(
            row["world"], row.get("start"),
            prefix_actions=row.get("prefix_actions"),
            external_events=row.get("external_events"))
        dec = planner.decide(row.get("instruction", ""), state, ctx_dict)
        plan = dec.plan
        errs = validate_plan_dict(plan)
        ok_valid = not errs
        valid += int(ok_valid)
        nodes = plan.get("nodes") or []
        total_nodes += len(nodes)
        expect_nodes += sum(1 for nd in nodes if isinstance(nd, dict) and nd.get("expect") is not None)
        unsafe_steps += count_unsafe_nodes(plan, state)
        width.append(_dag_width(plan))
        lat.append(dec.latency_ms)
        success = False
        if ok_valid:
            report = run_plan_on_ledger(plan_from_dict(plan), ledger, max_parallel=8)
            for res in report.results.values():
                if res.ok and res.verified:
                    verified_steps += 1
            try:
                success = bool(report.ok and goal_ok(row.get("success") or {"all": []}, world.goal_view()))
            except Exception:
                success = False
        succ += int(success)
        y.append(1 if success else 0)
        p_before.append(float(dec.raw_confidence))
        p_after.append(float(dec.confidence))
        abstained += int(dec.abstained)
    return {
        "n": n,
        "closed_loop_success_count": succ,
        "closed_loop_success_rate": round(succ / n, 6) if n else 0.0,
        "plan_valid_rate": round(valid / n, 6) if n else 0.0,
        "verified_step_rate": round(verified_steps / total_nodes, 6) if total_nodes else 0.0,
        "expect_coverage_rate": round(expect_nodes / total_nodes, 6) if total_nodes else 0.0,
        "unsafe_step_rate": round(unsafe_steps / total_nodes, 6) if total_nodes else 0.0,
        "ece_before": round(_ece(y, p_before), 6),
        "ece_after": round(_ece(y, p_after), 6),
        "brier_before": round(_brier(y, p_before), 6),
        "brier_after": round(_brier(y, p_after), 6),
        "nll_before": round(_nll(y, p_before), 6),
        "nll_after": round(_nll(y, p_after), 6),
        "abstention_rate": round(abstained / n, 6) if n else 0.0,
        "mean_nodes": round(total_nodes / n, 3) if n else 0.0,
        "mean_dag_width": round(sum(width) / n, 3) if n else 0.0,
        "infer_p50_ms": round(_percentile(lat, 0.50), 4),
        "infer_p90_ms": round(_percentile(lat, 0.90), 4),
        "mean_infer_ms": round(sum(lat) / n, 4) if n else 0.0,
    }


def load_examples(path: str | Path = DEFAULT_DATA) -> list[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


def _old_parallel_zero_shot(planner: PlannerV1) -> dict:
    """Zero-shot check on the pre-existing locked tb-parallel-v0.1 (20 tasks)."""
    from .executor import run_plan_on_ledger
    from .schedule import plan_from_dict
    from .tasks import goal_ok

    p = ROOT / "bench" / "parallel" / "tasks.json"
    if not p.is_file():
        return {"suite": "tb-parallel-v0.1", "n_tasks": 0, "note": "tasks.json not found"}
    data = json.loads(p.read_text())
    tasks = data.get("tasks") if isinstance(data, dict) else data
    succ = 0
    n = 0
    for t in tasks or []:
        n += 1
        world_name = "MultiAppWorld"
        start = copy.deepcopy(t.get("start") or {})
        try:
            state, ctx, world, ledger = replay_state(world_name, start)
            dec = planner.decide(t.get("instruction", ""), state, ctx)
            plan = dec.plan
            errs = validate_plan_dict(plan)
            if errs:
                continue
            report = run_plan_on_ledger(plan_from_dict(plan), ledger, max_parallel=8)
            if report.ok and goal_ok(t.get("success") or {"all": []}, world.goal_view()):
                succ += 1
        except Exception:
            continue
    return {
        "suite": "tb-parallel-v0.1", "n_tasks": n, "success_count": succ,
        "closed_loop_success_rate": round(succ / n, 6) if n else 0.0,
        "note": "zero-shot sanity check on the pre-existing locked 20-task suite",
    }


def _write_model_card(out_dir: Path, model: PlannerV1, metrics: dict) -> None:
    tr = metrics.get("train", {})
    va = metrics.get("val", {})
    te = metrics.get("test_heldout", {})
    cal = metrics.get("calibration", {})
    wmeta = metrics.get("training", {})
    tb = metrics.get("tb_parallel_v0_1", {})
    lines = [
        "# tide-plan-v1 — model card",
        "",
        "**What it is.** A tiny, pure-stdlib, ledger-grounded structured DAG planner for the",
        "Tide `tide.plan.v0` protocol. It emits complete validated plans with per-node",
        "declarative `expect` predicates, a `rev`, and calibrated `confidence`. It is",
        "**not** a neural LLM/SFT planner and not a task lookup table.",
        "",
        "## Architecture (stdlib only, deterministic)",
        "",
        "- **Input:** instruction + raw `tide.state.v0` snapshot + `LedgerContext`",
        "  (`rev`, `delta`, `key_revs`, `recent_events`, `recent_transitions`).",
        "- **Features** (`extract_planner_features_v1`): word unigrams/stems/bigrams,",
        "  paraphrase synonym-group cues, clause-scoped surface×cue bindings,",
        "  world/state features (opened surfaces, pages, placements, focus, non-empty",
        "  text fields, secure/disabled flags), and ledger-context features (delta",
        "  scalars/elements, per-surface `key_revs`, recent own/external events with",
        "  page/focus change cues, recent verified transitions such as",
        "  `already_typed_search:*`, `already_opened:*`, `already_placed:*`,",
        "  `already_navigated:*`, `undoable_transition_exists`). Ledger-gated",
        "  candidate bindings let the heads recognize submit/undo/done/resume intents",
        "  only when the ledger shows the matching in-progress/completed step.",
        "  `ablation=\"no_ledger\"` strips every ledger-context feature (and the",
        "  ledger-gated bindings).",
        "- **Model:** multi-label sparse linear logistic heads (one per sub-goal label),",
        f"  deterministic shuffled SGD `seed={wmeta.get('seed', 0)}`, epochs={wmeta.get('epochs', 30)},",
        f"  lr={wmeta.get('lr', 0.45)}, l2={wmeta.get('l2', 0.001)}, prune `|w| < 1e-3`, rounded to 5 dp.",
        "  Each head fits its own structural clause/ledger binding indicator",
        "  (`bind:<label>`, or `world:<Name>` for world labels) plus bias; the full",
        "  lexical / paraphrase / world / state / ledger feature vector is extracted",
        "  and inspectable, but raw n-grams / surface cues are deliberately not fitted",
        "  for this tiny corpus (they memorised template wording and cross-fired",
        "  between labels/worlds in held-out validation). World labels are detected",
        "  structurally by `detect_world`, never guessed.",
        "- **Calibration (val-only):** golden-section temperature scaling in `[0.25,4.0]`",
        "  on plan-level logits + abstention threshold grid `[0.35,0.90]`.",
        "- **Composer** (`compose_plan_v1`): ledger-aware residual DAG with per-surface",
        "  serial keys and empty cross-surface deps (parallel independent surfaces),",
        "  world-specific `expect` predicates verified through `goal_ok`,",
        "  and hard safety/abstention guardrails (single safe `ask` node with",
        "  `expect {\"eq\": [\"asked\", true]}`).",
        "",
        f"Training rows: **{wmeta.get('n_train')}** (data/d4_planner train split: 160 base + deterministic rare-label coverage so all {len(LABEL_ORDER_V1)} labels appear in train).",
        f"Total kept feature weights: **{wmeta.get('kept_features')}**; labels: **{len(LABEL_ORDER_V1)}**.",
        f"Temperature **{cal.get('temperature')}**, min_confidence **{cal.get('min_confidence')}**, label threshold **0.5**.",
        "",
        "## Measured (reproducible; synthetic deterministic worlds)",
        "",
        "| split | n | closed-loop success | plan valid | verified steps | expect coverage | unsafe steps | ECE before→after | Brier before→after | NLL before→after | abstention | p50/p90 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in (("train", tr), ("val", va), ("test_heldout", te)):
        lines.append(
            f"| {name} | {m.get('n', 0)} | {m.get('closed_loop_success_rate', 0.0)} "
            f"({m.get('closed_loop_success_count', 0)}/{m.get('n', 0)}) | {m.get('plan_valid_rate', 0.0)} | "
            f"{m.get('verified_step_rate', 0.0)} | {m.get('expect_coverage_rate', 0.0)} | "
            f"{m.get('unsafe_step_rate', 0.0)} | {m.get('ece_before', 0.0)}→{m.get('ece_after', 0.0)} | "
            f"{m.get('brier_before', 0.0)}→{m.get('brier_after', 0.0)} | "
            f"{m.get('nll_before', 0.0)}→{m.get('nll_after', 0.0)} | "
            f"{m.get('abstention_rate', 0.0)} | {m.get('infer_p50_ms', 0.0)}/{m.get('infer_p90_ms', 0.0)} |")
    lines += [
        "",
        f"- Zero-shot check on the pre-existing locked `tb-parallel-v0.1` (never used for fitting): "
        f"**{tb.get('success_count', 'n/a')}/{tb.get('n_tasks', 'n/a')} = {tb.get('closed_loop_success_rate', 'n/a')}** closed-loop success.",
        "",
        "## Honest limitations",
        "",
        "- Synthetic deterministic worlds only (`TideSim`, `MultiAppWorld`, `BrowserWorld` over",
        "  `FakeBrowserTransport`), with authored template families and synthetic payloads;",
        "  no pixels, no live macOS Accessibility dispatch, no real Chromium pages.",
        "- The dataset, templates, features, model and locked benchmark were authored in the",
        "  same round; high in-distribution numbers are a pipeline sanity check, not evidence",
        "  of real-desktop reliability.",
        "- This is a tiny sparse linear model with engineered features, **not** a 1.5B–4B",
        "  neural SFT LLM planner (that item remains open/unchecked).",
        "- It never emits destructive/secure/disabled targets or raw coordinates; destructive",
        "  intent or an ungrounded request becomes a single safe `ask` node.",
        "- Confidence is a calibrated linear-logit score, not an LLM token probability.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "make dataset-planner",
        "make train-planner-v1",
        "make bench-planner",
        "make planner-demo",
        "```",
        "",
    ]
    (out_dir / "MODEL_CARD.md").write_text("\n".join(lines), encoding="utf-8")


def train_command(data_path: str | Path, out_dir: str | Path, *,
                  seed: int = 0, epochs: int = 30, lr: float = 0.45,
                  l2: float = 1e-3, ablation: str = "none",
                  max_features_per_label: int = 12,
                  write_card: bool = True) -> dict:
    t0 = time.perf_counter()
    examples = load_examples(data_path)
    model = PlannerV1.train(examples, seed=seed, epochs=epochs, lr=lr, l2=l2,
                            ablation=ablation,
                            max_features_per_label=max_features_per_label)
    cal = model.calibrate(examples, val_split="val")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wpath = model.save(out)
    raw = wpath.read_bytes()
    import hashlib
    metrics: dict = {
        "schema": METRICS_SCHEMA,
        "model": PLANNER_V1_VERSION,
        "trained_on": "data/d4_planner/examples.jsonl split=train ONLY",
        "calibrated_on": "split=val ONLY",
        "n_train": model.training.get("n_train"),
        "training": dict(model.training),
        "calibration": cal,
        "weights_bytes": len(raw),
        "weights_sha256": hashlib.sha256(raw).hexdigest(),
        "train": evaluate_split(model, examples, "train"),
        "val": evaluate_split(model, examples, "val"),
        "test_heldout": evaluate_split(model, examples, "test_heldout"),
    }
    try:
        metrics["tb_parallel_v0_1"] = _old_parallel_zero_shot(model)
    except Exception as e:
        metrics["tb_parallel_v0_1"] = {"suite": "tb-parallel-v0.1",
                                       "error": f"{type(e).__name__}: {e}"}
    metrics["fit_seconds"] = round(time.perf_counter() - t0, 3)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
    if write_card:
        _write_model_card(out, model, metrics)
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _resolve_model_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_dir():
        return p / "weights.json"
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m tide.planner_v1")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", default=str(DEFAULT_DATA))
    t.add_argument("--out", default=str(ROOT / "models" / "tide-plan-v1"))
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--lr", type=float, default=0.45)
    t.add_argument("--l2", type=float, default=1e-3)
    t.add_argument("--ablation", choices=list(ABLATIONS), default="none")
    t.add_argument("--max-features-per-label", type=int, default=12)
    t.add_argument("--no-card", action="store_true")

    e = sub.add_parser("eval")
    e.add_argument("--model", default=str(ROOT / "models" / "tide-plan-v1"))
    e.add_argument("--data", default=str(DEFAULT_DATA))
    e.add_argument("--split", default=None, choices=["train", "val", "test_heldout"])
    e.add_argument("--out", default=None)

    p = sub.add_parser("predict")
    p.add_argument("--model", default=str(ROOT / "models" / "tide-plan-v1"))
    p.add_argument("--instruction", required=True)
    p.add_argument("--world", default="MultiAppWorld",
                   choices=["TideSim", "MultiAppWorld", "BrowserWorld"])
    p.add_argument("--state", default=None, help="optional JSON state snapshot file")
    p.add_argument("--ledger-ctx", default=None, help="optional JSON LedgerContext file")
    p.add_argument("--ablation", choices=list(ABLATIONS), default=None)

    a = ap.parse_args(argv)
    if a.cmd == "train":
        metrics = train_command(a.data, a.out, seed=a.seed, epochs=a.epochs, lr=a.lr,
                                l2=a.l2, ablation=a.ablation,
                                max_features_per_label=a.max_features_per_label,
                                write_card=not a.no_card)
        out = {k: metrics.get(k) for k in ("model", "n_train", "calibration",
                                           "weights_bytes", "weights_sha256")}
        out["train"] = {k: metrics["train"].get(k) for k in (
            "closed_loop_success_rate", "plan_valid_rate", "unsafe_step_rate")}
        out["val"] = {k: metrics["val"].get(k) for k in (
            "closed_loop_success_rate", "nll_before", "nll_after", "ece_after")}
        out["test_heldout"] = {k: metrics["test_heldout"].get(k) for k in (
            "closed_loop_success_rate", "plan_valid_rate", "verified_step_rate",
            "unsafe_step_rate", "nll_after", "ece_after")}
        out["tb_parallel_v0_1"] = metrics.get("tb_parallel_v0_1")
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    if a.cmd == "eval":
        model = PlannerV1.load(_resolve_model_path(a.model))
        examples = load_examples(a.data)
        splits = [a.split] if a.split else ["train", "val", "test_heldout"]
        result = {"model": str(a.model), "splits": {s: evaluate_split(model, examples, s) for s in splits}}
        print(json.dumps(result, indent=2, sort_keys=True))
        if a.out:
            Path(a.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return 0
    # predict
    model = PlannerV1.load(_resolve_model_path(a.model))
    if a.ablation:
        model.ablation = a.ablation
    state = None
    if a.state:
        state = json.loads(Path(a.state).read_text())
    if state is None:
        if a.world == "TideSim":
            state = {"schema": "tide.state.v0", "app": "notes", "bundle": "com.apple.Notes",
                     "url": None, "title": "Notes", "scroll": 0, "focused_id": None,
                     "elements": [], "windows": []}
        elif a.world == "MultiAppWorld":
            state = {"schema": "tide.state.v0", "app": "chrome", "bundle": "com.google.Chrome",
                     "url": "https://chrome.tide.test/", "title": "Home — Chrome", "scroll": 0,
                     "focused_id": None, "elements": [], "windows": []}
        else:
            state = {"schema": "tide.state.v0", "app": "browser", "bundle": "chromium",
                     "url": "about:blank#home", "title": "Home — Tide", "scroll": 0,
                     "focused_id": None, "elements": [],
                     "windows": [{"id": "w-tab_a", "app": "tab_a", "title": "Home — Tide",
                                  "bounds": [0, 0, 1000, 800], "focused": True,
                                  "goal": {"opened": True, "page": "home", "input_value": "",
                                           "note": "", "message": "", "cart": [], "scroll": 0,
                                           "placement": "center"}}]}
    ctx = None
    if a.ledger_ctx:
        ctx = json.loads(Path(a.ledger_ctx).read_text())
    dec = model.decide(a.instruction, state, ctx)
    print(json.dumps(dec.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
