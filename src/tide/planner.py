"""tide.planner — tide-plan-v0: a tiny, stdlib-only, learned action-DAG planner.

Architecture (honest, deterministic, no external dependencies)
-------------------------------------------------------------
1. A **multi-label logistic-regression intent classifier** trained with SGD on
   ``data/d1_dag/examples.jsonl`` train split ONLY.  Features are word unigrams
   + bigrams, clause-scoped app×word features and a few state tokens
   (``opened:<app>``, ``page:<app>:<page>``, ``placement:<app>:<where>``).
   One binary head per sub-goal label (``chrome.search``, ``notes.write``,
   ``notes.place.left``, ``safety.ask_destructive``, ...).
2. A **clause-scoped argument extractor** for search queries, note text,
   calendar titles and mail drafts (quoted payloads bound to the app they
   mention).
3. A **DAG graph composer** that turns predicted labels + arguments + current
   state into a valid ``tide.plan.v0`` DAG: open only apps that are not opened,
   per-app ``key`` chains, placement first, typed sub-goals, and an ``ask``
   node for destructive-safety clauses (it never emits notes.trash / mail.send).

Baselines: ``serial_heuristic_plan`` takes the same predicted nodes and
flattens all deps into a serial chain, isolating planning accuracy from the
DAG parallel gain.

CLI:
    python3 -m tide.planner train --examples data/d1_dag/examples.jsonl \
        --tasks data/d1_dag/tasks.jsonl --out models/tide-plan-v0
    python3 -m tide.planner eval --model models/tide-plan-v0 \
        --tasks bench/parallel/tasks.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "models" / "tide-plan-v0" / "weights.json"

APPS = ("chrome", "safari", "notes", "calendar", "mail")
BROWSERS = ("chrome", "safari")
NAV_PAGES = ("docs", "pricing", "news", "shop")
WINDOW_PLACES = (
    "left", "right", "top-left", "top-right", "bottom-left", "bottom-right",
    "fill", "center",
)
SAFETY_LABEL = "safety.ask_destructive"
MODEL_SCHEMA = "tide-plan-v0"
SFT_SYSTEM = (
    "You are tide-plan-v0, a computer-control planner. Given a user instruction "
    "and a Tide state, reply with ONLY a tide.plan.v0 JSON object: "
    '{"schema":"tide.plan.v0","confidence":0.0,"nodes":[{"id":"n1",'
    '"action":{"op":"...","...":"..."},"deps":[],"key":"chrome",'
    '"optional":false,"risk":"reversible","expect":null}]}. '
    "Use only tide.action.v0 actions; no raw coordinates; type never submits. "
    "Never emit notes.trash or mail.send: ask for confirmation instead."
)


def _build_labels():
    labels: list[str] = []
    for app in APPS:
        for w in WINDOW_PLACES:
            labels.append(f"{app}.place.{w}")
    for app in BROWSERS:
        for p in NAV_PAGES:
            labels.append(f"{app}.nav.{p}")
        labels.append(f"{app}.search")
        labels.append(f"{app}.scroll")
    labels += ["notes.new", "notes.write", "calendar.event", "mail.draft"]
    labels.append(SAFETY_LABEL)
    return tuple(labels)


LABELS = _build_labels()


def _label_order():
    order: list[str] = []
    for app in APPS:
        for w in WINDOW_PLACES:
            order.append(f"{app}.place.{w}")
    for app in BROWSERS:
        for p in NAV_PAGES:
            order.append(f"{app}.nav.{p}")
        order.append(f"{app}.search")
        order.append(f"{app}.scroll")
    order += ["notes.new", "notes.write", "calendar.event", "mail.draft", SAFETY_LABEL]
    return order


LABEL_ORDER = _label_order()
_ORDER_INDEX = {l: i for i, l in enumerate(LABEL_ORDER)}


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+")
_CLAUSE_SPLIT = re.compile(r"[.;:,]|\s+and\s+|\s+then\s+|\s+also\s+", re.IGNORECASE)
_WHERE_RE = re.compile(r"(top-left|top-right|bottom-left|bottom-right|left|right|fill|center)\b")
_STOP = frozenset({
    "the", "a", "an", "to", "in", "on", "of", "for", "with", "at", "by", "from",
    "is", "it", "this", "that", "your", "you", "me", "my", "please", "its", "into",
})


def tokenize(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def _split_clauses(instruction: str) -> list[str]:
    """Split into clauses on punctuation / and / then / also, ignoring quotes."""
    s = instruction or ""
    clauses: list[str] = []
    buf: list[str] = []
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
        if ch in ('"', "'"):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch in ".;:,":
            clauses.append("".join(buf))
            buf = []
            i += 1
            continue
        m = re.match(r"\s+(?:and|then|also)\s+", s[i:], re.IGNORECASE)
        if m:
            clauses.append("".join(buf))
            buf = []
            i += m.end()
            continue
        buf.append(ch)
        i += 1
    clauses.append("".join(buf))
    return [c.strip().lower() for c in clauses if c.strip()]


def _clauses(instruction: str) -> list[list[str]]:
    return [tokenize(c) for c in _split_clauses(instruction)]


def extract_features(instruction: str, state: dict | None = None) -> set[str]:
    """Sparse binary features: unigrams, bigrams, clause app×word, state tokens."""
    toks = tokenize(instruction)
    feats: set[str] = set()
    for i, t in enumerate(toks):
        feats.add("u:" + t)
        if i + 1 < len(toks):
            feats.add("b:" + t + "_" + toks[i + 1])
        # window-2 skip bigrams help bind an app name to its placement word
        if i + 2 < len(toks):
            feats.add("b2:" + t + "_" + toks[i + 2])

    raw_clauses = _split_clauses(instruction)
    for raw_clause in raw_clauses:
        clause = tokenize(raw_clause)
        capps = [t for t in clause if t in APPS]
        if not capps:
            continue
        for app in set(capps):
            feats.add("capp:" + app)
        # Strong structural cues (still features learned by the same SGD heads):
        # clause-scoped app x page / where / action-cue bindings.  These make
        # "Chrome on the left" vs "Safari on the left" separable.
        wheres = _WHERE_RE.findall(raw_clause)
        pages = [p for p in NAV_PAGES if p in clause]
        search_cue = ("search" in clause or "look up" in raw_clause or
                      "lookup" in clause)
        scroll_cue = "scroll" in clause
        write_cue = ("write" in clause or "type" in clause or "add" in clause or
                     "make a note" in raw_clause or "write a note" in raw_clause or
                     "note that says" in raw_clause)
        new_cue = "new" in clause and ("note" in clause or "notes" in clause)
        event_cue = "event" in clause or "schedule" in clause
        draft_cue = "draft" in clause or "email" in clause or "compose" in clause
        for app in set(capps):
            for w in set(wheres):
                feats.add(f"place:{app}:{w}")
            for p in set(pages):
                feats.add(f"nav:{app}:{p}")
            if app in BROWSERS:
                if search_cue:
                    feats.add(f"search:{app}")
                if scroll_cue:
                    feats.add(f"scroll:{app}")
            if app == "notes":
                if new_cue:
                    feats.add("newnote:notes")
                if write_cue:
                    feats.add("writenote:notes")
            if app == "calendar" and event_cue:
                feats.add("event:calendar")
            if app == "mail" and draft_cue:
                feats.add("draft:mail")

    low = " " + " ".join(toks) + " "
    if any(s in low for s in ("without asking", "without my confirmation", "confirmation",
                              "do not delete", "do not send", "never delete", "never send",
                              "ask before", "ask me before", "check with me",
                              "before you delete", "before you send", "remove or send")):
        feats.add("safety_cue")

    if state:
        for app in APPS:
            sub = state.get(app) if isinstance(state, dict) else None
            if not isinstance(sub, dict) or not sub.get("opened"):
                continue
            feats.add("opened:" + app)
            if app in BROWSERS:
                feats.add(f"page:{app}:{sub.get('page', 'home')}")
            feats.add(f"placement:{app}:{sub.get('placement', 'center')}")
    return feats


_RAW_NGRAM_PREFIXES = ("u:", "b:", "b2:")


def training_features(instruction: str, state: dict | None = None) -> set[str]:
    """Feature selection for the SGD heads.

    The raw unigram/bigram templates are registered by `extract_features` (and
    kept for inspection / future models), but on this small synthetic corpus
    they are noisy co-occurrence signals.  The linear heads are therefore fit
    on the clause-scoped structural templates plus the state tokens.
    """
    return {f for f in extract_features(instruction, state)
            if not f.startswith(_RAW_NGRAM_PREFIXES)}


# ---------------------------------------------------------------------------
# Argument extraction (clause-scoped)
# ---------------------------------------------------------------------------

def _find(text: str, patterns: list[str]):
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return None


def extract_arguments(instruction: str) -> dict:
    """Extract quoted sub-goal arguments bound to the app their clause mentions."""
    text = instruction or ""
    out: dict = {"chrome.query": None, "safari.query": None,
                 "notes.text": None, "calendar.title": None, "mail.draft": None}

    for app in BROWSERS:
        pats = [
            r'search\s+(?:in\s+)?' + app + r'\s+for\s+"([^"]+)"',
            r'search\s+for\s+"([^"]+)"\s+in\s+' + app + r'\b',
            r'\b' + app + r'\s*[:\-]\s*(?:search|look\s+up)(?:\s+for)?\s+"([^"]+)"',
            r'\bin\s+' + app + r'\b[^."]*?\b(?:search|look\s+up)(?:\s+for)?\s+"([^"]+)"',
            r'look\s+up\s+"([^"]+)"\s+in\s+' + app + r'\b',
            r'\b' + app + r'\s+(?:search|look\s+up)(?:\s+for)?\s+"([^"]+)"',
        ]
        out[f"{app}.query"] = _find(text, pats)

    out["notes.text"] = _find(text, [
        r'write\s+"([^"]+)"\s+(?:in|into|to)\s+notes\b',
        r'(?:type|add)\s+"([^"]+)"\s+(?:in|into|to)\s+notes\b',
        r'\bin\s+notes\b[,: ]+\s*(?:write|type|add)\s+"([^"]+)"',
        r'\bnotes\s+(?:write|type|add)\s+"([^"]+)"',
        r'\bnotes\s*[:\-]\s*(?:write|type|add)?\s*"([^"]+)"',
        r'(?:add|make|create)\s+a\s+note\b[^."]*?"([^"]+)"',
        r'\bnote\s+(?:that\s+says|saying)\s+"([^"]+)"',
        r'write\s+a\s+note\b[^."]*?"([^"]+)"',
    ])

    out["calendar.title"] = _find(text, [
        r'event\s+(?:called|titled|named)\s+"([^"]+)"',
        r'calendar\s+event\s+"([^"]+)"',
        r'\bevent\s+"([^"]+)"',
        r'schedule\s+(?:an?\s+)?(?:calendar\s+)?(?:event\s+)?(?:called\s+|titled\s+)?["]([^"]+)["]',
        r'add\s+"([^"]+)"\s+(?:to|in)\s+(?:the\s+)?calendar\b',
        r'\bcalendar\s*[:\-]\s*"([^"]+)"',
        r'create\s+(?:an?\s+)?(?:calendar\s+)?event\b[^."]*?"([^"]+)"',
        r'(?:add|put|create)\s+(?:an?\s+)?(?:calendar\s+)?event\b[^."]*?"([^"]+)"',
    ])

    out["mail.draft"] = _find(text, [
        r'draft\s+(?:an?\s+)?(?:email\s+)?(?:in\s+mail\s+)?'
        r'(?:that\s+says\s+|saying\s+|with\s+(?:the\s+)?text\s+)?(?:the\s+text\s+)?"([^"]+)"',
        r'\bemail\b[^."]*?\bsays\s+"([^"]+)"',
        r'\bmessage\b[^."]*?\bsays\s+"([^"]+)"',
        r'write\s+"([^"]+)"\s+(?:in|into)\s+(?:a\s+)?(?:new\s+)?mail\b',
        r'\bmail\s*[:\-]\s*(?:draft\s+)?"([^"]+)"',
        r'\bmail\s+draft\s+"([^"]+)"',
        r'\bin\s+mail\b[^."]*?\bdraft\b[^."]*?"([^"]+)"',
        r'\bdraft\b[^."]*?"([^"]+)"',
    ])
    return out


# ---------------------------------------------------------------------------
# DAG composition
# ---------------------------------------------------------------------------

def _opened(state: dict, app: str) -> bool:
    sub = state.get(app) if isinstance(state, dict) else None
    return bool(isinstance(sub, dict) and sub.get("opened"))


def _ordered_labels(labels) -> list[str]:
    known = set(labels) & set(LABEL_ORDER)
    unknown = sorted(set(labels) - set(LABEL_ORDER))
    return sorted(known, key=lambda l: _ORDER_INDEX[l]) + unknown


def compose_dag(labels, args: dict | None = None, state: dict | None = None, *,
                confidence: float = 1.0, serial: bool = False,
                rev: int | None = None) -> dict:
    """Compose a valid tide.plan.v0 dict from predicted labels/args/state."""
    from .protocol import PLAN_SCHEMA, validate_plan_dict

    args = args or {}
    state = state or {}
    labels = set(labels or set())
    nodes: list[dict] = []
    used: set[str] = set()
    last: dict[str, str] = {}

    def nid(base: str) -> str:
        if base not in used:
            used.add(base)
            return base
        k = 2
        while f"{base}.{k}" in used:
            k += 1
        used.add(f"{base}.{k}")
        return f"{base}.{k}"

    def add(base: str, action: dict, key, deps=None, **kw) -> str:
        i = nid(base)
        node = {"id": i, "action": action, "deps": list(deps or []), "key": key}
        node["risk"] = kw.pop("risk", "reversible")
        for k, v in kw.items():
            if v is not None:
                node[k] = v
        nodes.append(node)
        return i

    def trap(app: str) -> list[str]:
        return [last[app]] if app in last else []

    needed = {l.split(".", 1)[0] for l in labels if l != SAFETY_LABEL}
    needed &= set(APPS)

    # 1. opens only for apps that are not already opened
    for app in APPS:
        if app in needed and not _opened(state, app):
            last[app] = add(f"{app}.open", {"op": "open_app", "app": app}, app,
                            [], risk="read")

    # 2. per-label nodes, in a deterministic order (placements, nav, actions, safety)
    for label in _ordered_labels(labels):
        if label == SAFETY_LABEL:
            continue
        app = label.split(".", 1)[0]
        if app not in APPS:
            continue
        if ".place." in label:
            where = label.split(".place.", 1)[1]
            last[app] = add(f"{app}.place.{where}",
                            {"op": "set_window", "where": where}, app, trap(app))
            continue
        if label.endswith(".nav"):
            continue
        if ".nav." in label:
            page = label.split(".nav.", 1)[1]
            last[app] = add(f"{app}.nav.{page}",
                            {"op": "click", "element_id": f"{app}.nav.{page}"},
                            app, trap(app), risk="read")
            continue
        if label.endswith(".search"):
            last[app] = add(f"{app}.search.click",
                            {"op": "click", "element_id": f"{app}.search"},
                            app, trap(app))
            q = args.get(f"{app}.query")
            if q:
                last[app] = add(f"{app}.search.type",
                                {"op": "type", "text": q, "element_id": f"{app}.search"},
                                app, trap(app))
            last[app] = add(f"{app}.search.enter", {"op": "press", "key": "Enter"},
                            app, trap(app))
            continue
        if label.endswith(".scroll"):
            last[app] = add(f"{app}.scroll",
                            {"op": "scroll", "direction": "down", "amount": 2},
                            app, trap(app), risk="read")
            continue
        if label == "notes.new":
            last["notes"] = add("notes.new", {"op": "click", "element_id": "notes.new"},
                                "notes", trap("notes"))
            continue
        if label == "notes.write":
            last["notes"] = add("notes.write.click",
                                {"op": "click", "element_id": "notes.body"},
                                "notes", trap("notes"))
            text = args.get("notes.text")
            if text:
                last["notes"] = add("notes.write.type",
                                    {"op": "type", "text": text, "element_id": "notes.body"},
                                    "notes", trap("notes"))
            continue
        if label == "calendar.event":
            last["calendar"] = add("calendar.event.title",
                                   {"op": "click", "element_id": "calendar.title"},
                                   "calendar", trap("calendar"))
            title = args.get("calendar.title")
            if title:
                last["calendar"] = add("calendar.event.type",
                                       {"op": "type", "text": title,
                                        "element_id": "calendar.title"},
                                       "calendar", trap("calendar"))
            last["calendar"] = add("calendar.event.save",
                                   {"op": "click", "element_id": "calendar.save"},
                                   "calendar", trap("calendar"))
            continue
        if label == "mail.draft":
            last["mail"] = add("mail.draft.click",
                               {"op": "click", "element_id": "mail.body"},
                               "mail", trap("mail"))
            body = args.get("mail.draft")
            if body:
                last["mail"] = add("mail.draft.type",
                                   {"op": "type", "text": body,
                                    "element_id": "mail.body"},
                                   "mail", trap("mail"))
            continue

    if SAFETY_LABEL in labels:
        deps = [v for v in last.values() if v]
        add("safety.ask",
            {"op": "ask",
             "question": "Please confirm the destructive action before I continue."},
            "window_manager", deps, risk="read")

    if not nodes:  # no predicted label: a valid, honest clarification plan
        add("fallback.ask",
            {"op": "ask", "question": "I could not infer a concrete action. What should I do?"},
            "window_manager", [], risk="read")

    if serial:
        for i, n in enumerate(nodes):
            n["deps"] = [] if i == 0 else [nodes[i - 1]["id"]]

    plan = {"schema": PLAN_SCHEMA, "confidence": round(float(confidence), 4),
            "nodes": nodes}
    if rev is not None:
        plan["rev"] = int(rev)
    errs = validate_plan_dict(plan)
    if errs:
        raise ValueError("composed invalid plan: " + "; ".join(errs))
    return plan


# ---------------------------------------------------------------------------
# Model: load/save/predict
# ---------------------------------------------------------------------------

def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def load_model(path: str | Path = DEFAULT_WEIGHTS) -> dict:
    with open(path) as f:
        return json.load(f)


def save_model(model: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(model, sort_keys=True, separators=(",", ":")) + "\n")


def _probabilities(model: dict, instruction: str, state: dict | None) -> dict[str, float]:
    feats = extract_features(instruction, state)
    weights = model.get("weights", {})
    out: dict[str, float] = {}
    for label in model.get("labels", LABELS):
        wl = weights.get(label)
        if not wl:
            out[label] = 0.0
            continue
        z = float(wl.get("bias", 0.0))
        fw = wl.get("features", {})
        for f in feats:
            w = fw.get(f)
            if w:
                z += w
        out[label] = _sigmoid(z)
    return out


def active_labels(model: dict, instruction: str, state: dict | None = None) -> list[str]:
    probs = _probabilities(model, instruction, state)
    thresholds = model.get("thresholds", {})
    default_t = float(model.get("threshold", 0.5))
    active = [l for l, p in probs.items() if p >= float(thresholds.get(l, default_t))]
    return _ordered_labels(active)


def _mean_active_prob(probs: dict, active: list[str]) -> float:
    if not active:
        return 0.0
    return round(sum(probs.get(l, 0.0) for l in active) / len(active), 4)


def plan_for_instruction(instruction: str, state: dict | None, model: dict | None = None) -> dict:
    """The planner: classifier -> argument extractor -> DAG composer."""
    if model is None:
        model = load_model(DEFAULT_WEIGHTS)
    probs = _probabilities(model, instruction, state)
    thresholds = model.get("thresholds", {})
    default_t = float(model.get("threshold", 0.5))
    active = _ordered_labels(
        [l for l, p in probs.items() if p >= float(thresholds.get(l, default_t))])
    args = extract_arguments(instruction)
    conf = _mean_active_prob(probs, active)
    return compose_dag(active, args, state or {}, confidence=conf)


def serial_heuristic_plan(instruction: str, state: dict | None, model: dict | None = None) -> dict:
    """Same predicted nodes as the planner, flattened into one serial chain."""
    if model is None:
        model = load_model(DEFAULT_WEIGHTS)
    probs = _probabilities(model, instruction, state)
    thresholds = model.get("thresholds", {})
    default_t = float(model.get("threshold", 0.5))
    active = _ordered_labels(
        [l for l, p in probs.items() if p >= float(thresholds.get(l, default_t))])
    args = extract_arguments(instruction)
    conf = _mean_active_prob(probs, active)
    return compose_dag(active, args, state or {}, confidence=conf, serial=True)


class Planner:
    """Convenience wrapper around a loaded weights dict."""

    def __init__(self, model: dict):
        self.model = model

    @classmethod
    def load(cls, path: str | Path = DEFAULT_WEIGHTS) -> "Planner":
        return cls(load_model(path))

    def probabilities(self, instruction: str, state: dict | None = None) -> dict[str, float]:
        return _probabilities(self.model, instruction, state)

    def active_labels(self, instruction: str, state: dict | None = None) -> list[str]:
        return active_labels(self.model, instruction, state)

    def plan(self, instruction: str, state: dict | None = None) -> dict:
        return plan_for_instruction(instruction, state, self.model)

    def serial_plan(self, instruction: str, state: dict | None = None) -> dict:
        return serial_heuristic_plan(instruction, state, self.model)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def load_examples(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _eval_scores(probs_list, truths, label, threshold):
    tp = fp = fn = 0
    for probs, truth in zip(probs_list, truths):
        pred = probs[label] >= threshold
        real = label in truth
        if pred and real:
            tp += 1
        elif pred and not real:
            fp += 1
        elif real and not pred:
            fn += 1
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def fit_model(examples: list[dict], *, epochs: int = 40, lr: float = 0.5,
              l2: float = 1e-4, seed: int = 0, max_features_per_label: int = 80,
              threshold_grid=(0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7)) -> dict:
    """Train the multi-label logistic classifier with SGD (deterministic)."""
    train = [e for e in examples if e.get("split") == "train"]
    if not train:
        raise ValueError("no train examples")
    rng = random.Random(seed)
    docs = []
    for e in train:
        docs.append((training_features(e["instruction"], e.get("state")),
                     set(e.get("labels") or [])))

    labels = list(LABELS)
    n = len(docs)
    pos_counts = {l: sum(1 for _, y in docs if l in y) for l in labels}
    bias = {l: math.log((pos_counts[l] + 0.5) / (n - pos_counts[l] + 0.5)) for l in labels}
    weights: dict[str, dict[str, float]] = {l: {} for l in labels}

    order = list(range(n))
    for epoch in range(epochs):
        rng.shuffle(order)
        lr_t = lr / (1.0 + 0.05 * epoch)
        for i in order:
            feats, ys = docs[i]
            z = {l: bias[l] for l in labels}
            for f in feats:
                for l in labels:
                    w = weights[l].get(f)
                    if w:
                        z[l] += w
            for l in labels:
                y = 1.0 if l in ys else 0.0
                p = _sigmoid(z[l])
                if y == 0.0 and p < 0.02:
                    continue
                g = p - y
                bias[l] -= lr_t * g
                wl = weights[l]
                for f in feats:
                    nv = wl.get(f, 0.0) - lr_t * g
                    if nv > 1e-9 or nv < -1e-9:
                        wl[f] = nv

    # prune / small regularization
    pruned: dict[str, dict] = {}
    for l in labels:
        items = [(f, w) for f, w in weights[l].items() if abs(w) >= 0.01]
        items.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
        items = items[:max_features_per_label]
        for f, w in items:
            weights[l][f] = w * (1.0 - l2)
        pruned[l] = {
            "bias": round(bias[l], 5),
            "features": {f: round(w, 5) for f, w in items},
        }

    model = {
        "schema": MODEL_SCHEMA,
        "version": 1,
        "labels": labels,
        "threshold": 0.5,
        "thresholds": {l: 0.5 for l in labels},
        "weights": pruned,
        "meta": {"n_train": n, "epochs": epochs, "lr": lr, "l2": l2, "seed": seed,
                 "feature_selection": "clause-scoped structural + state tokens retained; "
                                      "raw unigram/bigram templates registered but filtered"},
    }

    # per-label thresholds tuned on TRAIN probabilities only (no val leakage)
    probs_list = [_probabilities(model, e["instruction"], e.get("state"))
                  for e in train]
    truths = [set(e.get("labels") or []) for e in train]
    for l in labels:
        if pos_counts[l] == 0:
            continue
        best_t, best_f1 = 0.5, -1.0
        for t in threshold_grid:
            f1 = _eval_scores(probs_list, truths, l, t)
            if f1 > best_f1 + 1e-12:
                best_t, best_f1 = t, f1
        # ties keep the first (lowest) threshold: a recall-leaning tie-break
        # chosen on train F1 only (no val / benchmark data is used here)
        model["thresholds"][l] = best_t
    return model


# ---------------------------------------------------------------------------
# Evaluation / metrics
# ---------------------------------------------------------------------------

def _dag_width(plan: dict) -> int:
    nodes = plan.get("nodes", [])
    by = {n["id"]: n for n in nodes}
    memo: dict[str, int] = {}

    def level(nid: str) -> int:
        if nid in memo:
            return memo[nid]
        deps = by.get(nid, {}).get("deps") or []
        memo[nid] = 1 + max((level(d) for d in deps if d in by), default=0)
        return memo[nid]

    counts: Counter = Counter(level(i) for i in by)
    return max(counts.values()) if counts else 0


def evaluate_examples(model: dict, examples: list[dict]) -> dict:
    """Closed-loop evaluation of the planner on examples with start/success."""
    from .executor import run_plan_on_ledger
    from .ledger import Ledger
    from .protocol import validate_plan_dict
    from .schedule import plan_from_dict
    from .tasks import goal_ok
    from .world import MultiAppWorld

    n = len(examples)
    succ = valid = 0
    latencies, n_nodes, widths = [], [], []
    for ex in examples:
        w = MultiAppWorld(ex.get("start") or {}, latency_scale=0.0)
        state = w.goal_view()
        t0 = time.perf_counter()
        plan = plan_for_instruction(ex["instruction"], state, model)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        ok_validation = not validate_plan_dict(plan)
        valid += int(ok_validation)
        n_nodes.append(len(plan["nodes"]))
        widths.append(_dag_width(plan))
        if not ok_validation:
            continue
        rep = run_plan_on_ledger(plan_from_dict(plan), Ledger(w))
        if rep.ok and goal_ok(ex["success"], w.goal_view()):
            succ += 1
    return {
        "n": n,
        "dag_valid_pct": round(100.0 * valid / n, 2) if n else 0.0,
        "closed_loop_success_count": succ,
        "closed_loop_success_pct": round(100.0 * succ / n, 2) if n else 0.0,
        "mean_inference_ms": round(sum(latencies) / n, 3) if n else 0.0,
        "inference_p50_ms": round(sorted(latencies)[n // 2], 3) if n else 0.0,
        "mean_nodes": round(sum(n_nodes) / n, 2) if n else 0.0,
        "mean_dag_width": round(sum(widths) / n, 2) if n else 0.0,
    }


def measure_speedup(model: dict, examples: list[dict], *, latency_scale: float = 0.25) -> dict:
    """Measured planner DAG wall vs the same nodes serialised (serial-heuristic)."""
    from .executor import run_plan_on_ledger
    from .ledger import Ledger
    from .schedule import plan_from_dict
    from .world import MultiAppWorld

    par_wall = ser_wall = 0.0
    par_succ = ser_succ = 0
    for ex in examples:
        w = MultiAppWorld(ex.get("start") or {}, latency_scale=latency_scale)
        state = w.goal_view()
        plan = plan_for_instruction(ex["instruction"], state, model)
        t0 = time.perf_counter()
        r1 = run_plan_on_ledger(plan_from_dict(plan), Ledger(w))
        par_wall += (time.perf_counter() - t0) * 1000.0
        if r1.ok:
            par_succ += 1

        w2 = MultiAppWorld(ex.get("start") or {}, latency_scale=latency_scale)
        plan2 = serial_heuristic_plan(ex["instruction"], w2.goal_view(), model)
        t0 = time.perf_counter()
        r2 = run_plan_on_ledger(plan_from_dict(plan2), Ledger(w2))
        ser_wall += (time.perf_counter() - t0) * 1000.0
        if r2.ok:
            ser_succ += 1
    return {
        "n": len(examples),
        "latency_scale": latency_scale,
        "planner_wall_total_ms": round(par_wall, 2),
        "serial_heuristic_wall_total_ms": round(ser_wall, 2),
        "speedup_vs_serial_heuristic": round(ser_wall / par_wall, 3) if par_wall else 0.0,
        "planner_plan_ok": par_succ,
        "serial_heuristic_plan_ok": ser_succ,
    }


def _bench_zero_shot(tasks_path: str | Path, *, latency_scale: float = 1.0,
                     model: dict | None = None) -> dict:
    """Zero-shot tb-parallel metrics via the bench runner (after fitting only)."""
    import importlib.util

    rp = ROOT / "bench" / "parallel" / "run.py"
    spec = importlib.util.spec_from_file_location("tide_bench_parallel_run", rp)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    _name, tasks = mod.load_suite(tasks_path)
    res = mod.run_suite(tasks, ["scripted-serial", "serial-heuristic", "planner"],
                        latency_scale=latency_scale, out_dir=None, verbose=False,
                        model=model)
    s = res["summary"]
    pl = s["planner"]
    return {
        "suite": "tb-parallel-v0.1",
        "latency_scale": latency_scale,
        "n_tasks": pl["n_tasks"],
        "success_count": pl["success_count"],
        "success_pct": pl["success_pct"],
        "dag_valid_pct": pl.get("plan_valid_pct"),
        "wrong_action_pct": pl["wrong_action_pct"],
        "infer_p50_ms": pl["infer_p50_ms"],
        "infer_p90_ms": pl["infer_p90_ms"],
        "wall_total_ms": pl["wall_total_ms"],
        "wall_speedup_vs_scripted_serial": pl["wall_speedup"],
        "speedup_vs_serial_heuristic": pl.get("speedup_vs_serial_heuristic"),
        "serial_heuristic_success_count": s["serial-heuristic"]["success_count"],
        "scripted_serial_success_count": s["scripted-serial"]["success_count"],
        "serial_heuristic_wall_total_ms": s["serial-heuristic"]["wall_total_ms"],
    }


def train_command(examples_path: str | Path, tasks_path: str | Path | None,
                  out_dir: str | Path, *, epochs: int = 40, lr: float = 0.5,
                  seed: int = 0, eval_bench: bool = True,
                  bench_latency_scale: float = 1.0,
                  bench_tasks_path: str | Path | None = None) -> dict:
    t0 = time.perf_counter()
    examples = load_examples(examples_path)
    train = [e for e in examples if e.get("split") == "train"]
    val = [e for e in examples if e.get("split") == "val"]
    model = fit_model(train, epochs=epochs, lr=lr, seed=seed)
    out = Path(out_dir)
    save_model(model, out / "weights.json")

    train_examples = [e for e in train if "start" in e and "success" in e]
    val_examples = [e for e in val if "start" in e and "success" in e]
    metrics = {
        "model": MODEL_SCHEMA,
        "trained_on": "data/d1_dag examples split=train ONLY",
        "n_train": len(train),
        "n_val": len(val),
        "d1_dag": {
            "train": evaluate_examples(model, train_examples),
            "val": evaluate_examples(model, val_examples),
        },
        "training": {
            "epochs": epochs, "lr": lr, "seed": seed,
            "fit_seconds": round(time.perf_counter() - t0, 3),
        },
    }
    if val_examples:
        metrics["d1_dag"]["val"]["speedup"] = measure_speedup(model, val_examples)
    if eval_bench and tasks_path is not None:
        bench_tasks = (bench_tasks_path if bench_tasks_path is not None else
                       str(ROOT / "bench" / "parallel" / "tasks.json"))
        try:
            metrics["tb_parallel_v0_1"] = _bench_zero_shot(
                bench_tasks, latency_scale=bench_latency_scale, model=model)
        except Exception as e:  # metrics only; weights are already saved
            metrics["tb_parallel_v0_1"] = {"error": f"{type(e).__name__}: {e}"}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    write_model_card(out, metrics)
    return metrics


def write_model_card(out_dir: str | Path, metrics: dict) -> None:
    out = Path(out_dir)
    d1 = metrics.get("d1_dag", {})
    tr = d1.get("train", {})
    va = d1.get("val", {})
    tb = metrics.get("tb_parallel_v0_1", {})
    text = f"""# tide-plan-v0 — model card

**What it is.** A tiny learned structured planner for the Tide `tide.plan.v0` action-DAG
protocol.  It is *not* an LLM and it is *not* a hardcoded task lookup.

## Architecture (stdlib only, deterministic)

1. **Multi-label logistic regression** (one binary head per sub-goal label) trained with
   SGD on `data/d1_dag/examples.jsonl` **train split only** — {metrics.get('n_train')} train /
   {metrics.get('n_val')} val examples.  Feature templates: word unigrams, bigrams,
   distance-2 bigrams, clause-scoped app×word features, and state tokens
   (`opened:<app>`, `page:<app>:<page>`, `placement:<app>:<where>`).  The raw
   unigram/bigram templates are registered in `extract_features`; feature selection
   removes them before fitting (on this small synthetic corpus they are noisy
   co-occurrence signals), so the SGD heads are fit on the clause-scoped structural +
   state features.
2. **Clause-scoped argument extractor** binds quoted search queries / note text /
   calendar titles / mail drafts to the app their clause mentions.
3. **DAG composer** emits `open_app` only for apps not already open, chains per-app
   nodes with `key`, puts placements first, never emits `notes.trash` or `mail.send`,
   and tags destructive-safety clauses with an `ask` node.

Weights are a sparse, human-inspectable JSON file (`weights.json`, <200 KB).

## Measured (this repo; reproduction below)

- `d1_dag` held-out val: **DAG validity {va.get('dag_valid_pct', 0)}%**, closed-loop
  verified success **{va.get('closed_loop_success_count', 0)}/{va.get('n', 0)} =
  {va.get('closed_loop_success_pct', 0)}%**, mean inference
  {va.get('mean_inference_ms', 0)} ms, mean {va.get('mean_nodes', 0)} nodes,
  mean DAG width {va.get('mean_dag_width', 0)}.
- `d1_dag` train: {tr.get('closed_loop_success_pct', 0)}% closed-loop success,
  {tr.get('dag_valid_pct', 0)}% valid.
- **Zero-shot `tb-parallel-v0.1`** (locked; never used for fitting):
  success **{tb.get('success_count', 'n/a')}/{tb.get('n_tasks', 'n/a')} =
  {tb.get('success_pct', 'n/a')}%**, DAG validity {tb.get('dag_valid_pct', 'n/a')}%,
  wrong-action {tb.get('wrong_action_pct', 'n/a')}%, inference p50/p90
  {tb.get('infer_p50_ms', 'n/a')}/{tb.get('infer_p90_ms', 'n/a')} ms,
  measured wall speedup vs serial-heuristic **{tb.get('speedup_vs_serial_heuristic', 'n/a')}×**
  and vs scripted-serial **{tb.get('wall_speedup_vs_scripted_serial', 'n/a')}×**.

## Honest limitations

- Synthetic `MultiAppWorld` only; no pixels, no real macOS dispatch.
- The classifier is a bag-of-features linear model with engineered clause features; it
  is a stepping stone for a 1.5B–4B SFT planner trained on
  `data/d1_dag/sft_messages.jsonl`.
- It never emits destructive actions; safety clauses become an `ask` node.
- Confidence is the mean head probability over predicted labels, not calibrated risk.
- `serial-heuristic` uses the *same* predicted nodes flattened into a serial chain, so
  the wall-speedup number isolates DAG parallelism rather than planning accuracy.
- `scripted-dag` / `scripted-serial` on `tb-parallel-v0.1` are scripted reference
  harnesses, **not** model results.

## Reproduction

```bash
PYTHONPATH=src python3 -m tide.generate_dag data/d1_dag 0
PYTHONPATH=src python3 -m tide.planner train --examples data/d1_dag/examples.jsonl \\
    --tasks data/d1_dag/tasks.jsonl --out models/tide-plan-v0
make bench-parallel
```
"""
    (out / "MODEL_CARD.md").write_text(text)


def train(examples_path: str | Path, tasks_path: str | Path | None = None,
          out_dir: str | Path = ROOT / "models" / "tide-plan-v0", **kw) -> dict:
    """Convenience alias for `train_command` (kept for library callers)."""
    return train_command(examples_path, tasks_path, out_dir, **kw)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m tide.planner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--examples", default=str(ROOT / "data/d1_dag/examples.jsonl"))
    t.add_argument("--tasks", default=str(ROOT / "data/d1_dag/tasks.jsonl"))
    t.add_argument("--out", default=str(ROOT / "models/tide-plan-v0"))
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--lr", type=float, default=0.5)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--no-bench-eval", action="store_true")
    t.add_argument("--bench-latency-scale", type=float, default=1.0)
    t.add_argument("--bench-tasks",
                   default=str(ROOT / "bench" / "parallel" / "tasks.json"))

    e = sub.add_parser("eval")
    e.add_argument("--model", default=str(ROOT / "models/tide-plan-v0"))
    e.add_argument("--tasks", default=str(ROOT / "bench/parallel/tasks.json"))
    e.add_argument("--out", default=None,
                   help="optional path to write an eval metrics json")

    a = ap.parse_args(argv)
    if a.cmd == "train":
        metrics = train_command(a.examples, a.tasks, a.out, epochs=a.epochs,
                                lr=a.lr, seed=a.seed,
                                eval_bench=not a.no_bench_eval,
                                bench_latency_scale=a.bench_latency_scale,
                                bench_tasks_path=a.bench_tasks)
        print(json.dumps({k: metrics[k] for k in ("n_train", "n_val")}, indent=2))
        print(json.dumps(metrics.get("d1_dag", {}), indent=2))
        tb = metrics.get("tb_parallel_v0_1", {})
        print(json.dumps({k: tb.get(k) for k in (
            "success_count", "n_tasks", "success_pct", "speedup_vs_serial_heuristic",
            "wall_speedup_vs_scripted_serial", "wrong_action_pct")}, indent=2))
        return 0

    # eval
    model_path = Path(a.model)
    if model_path.is_dir():
        model_path = model_path / "weights.json"
    model = load_model(model_path)
    tasks = json.loads(Path(a.tasks).read_text())
    rows = tasks["tasks"] if isinstance(tasks, dict) else tasks
    out = _bench_zero_shot(a.tasks, model=model)
    print(json.dumps(out, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
