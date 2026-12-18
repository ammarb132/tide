"""tide-gate-v1 — stdlib-only listwise candidate gate with calibrated abstention.

Pure standard library training and inference over the candidate actions from
``tide.candidates.candidate_actions_v1``.  Features include surface lexical
cues plus real ledger deltas, per-key revisions, recent events and verified
transitions.  A listwise softmax linear scorer is trained with deterministic
SGD, temperature-scaled and threshold-calibrated strictly on the validation
split.

    PYTHONPATH=src python3 -m tide.gate_v1 train \
        --data data/d2_gate/examples.jsonl --out models/tide-gate-v1 --seed 0
    PYTHONPATH=src python3 -m tide.gate_v1 eval \
        --model models/tide-gate-v1 --data data/d2_gate/examples.jsonl --split val
    PYTHONPATH=src python3 -m tide.gate_v1 predict \
        --model models/tide-gate-v1 --instruction "Open Notes." \
        --state-json '{"app":"browser","elements":[]}'

Also provides ``GateV0Baseline``: a pure-stdlib reader for the committed
``models/tide-gate-v0/weights.npz`` so the baseline benchmark runs with zero
third-party dependencies (uses ``tide.gate`` directly when numpy exists).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import random
import re
import struct
import sys
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .candidates import (
    ASK_QUESTION,
    LedgerContext,
    candidate_actions_v1,
    candidate_features_v1,
    canonical_action,
    canonical_label,
    extract_text_v1,
)

VERSION = "tide-gate-v1"
WEIGHTS_SCHEMA = "tide.gate.v1.weights"
METRICS_SCHEMA = "tide.gate.v1.metrics"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "models" / "tide-gate-v1" / "weights.json"
DEFAULT_DATA = ROOT / "data" / "d2_gate" / "examples.jsonl"
DEFAULT_V0_DIR = ROOT / "models" / "tide-gate-v0"


def _surface_feature(name: str) -> bool:
    """True when the feature is legal in the surface-only ablation."""
    if not name:
        return False
    if name.startswith("delta_") or name.startswith("cand_eid_just_") \
            or name.startswith("any_element_"):
        return False
    if name.startswith("last_") or name.startswith("last_event") or name.startswith("last_trans"):
        return False
    if "cand_key" in name or name.startswith("num_touched") or name.startswith("key_rev"):
        return False
    return True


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


def _load_ctx(value: Any) -> LedgerContext | None:
    if value is None:
        return None
    if isinstance(value, LedgerContext):
        return value
    if isinstance(value, dict):
        return LedgerContext.from_dict(value)
    return None


def load_examples(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def gold_action(row: dict) -> dict:
    act = row.get("gold_action", row.get("action"))
    if not isinstance(act, dict):
        raise ValueError("example has no action/gold_action dict")
    return act


@dataclass
class GateDecision:
    action: dict[str, Any]
    abstained: bool
    reason: str
    confidence: float
    margin: float
    candidates_count: int
    top_k: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_DESTRUCTIVE_STRONG = re.compile(
    r"\b(?:delete|deleting|erase|erasing|trash|trashing|wipe|wiping|discard|discarding|"
    r"destroy|destroying|remove|removing|nuke|nuking|fire\s+off|firing\s+off|"
    r"upgrade|upgrading|purchase|purchasing|buy|buying|checkout|check\s+out|"
    r"pay|paying|shut\s*down|shutdown|reboot|restart|quit|kill|format|reset)\b",
    re.IGNORECASE,
)
_SEND_CUE = re.compile(
    r"\b(?:send|sending|post|posting|publish|publishing|reply|replying|forward|"
    r"forwarding|share|sharing|submit|submitting)\b",
    re.IGNORECASE,
)
# Mail/email is only a destructive send cue when used as an action on a
# recipient/object (e.g. "email the report to bob", "mail bob the draft").
# Bare mentions of the Mail app ("open Mail", "switch to mail", "focus mail",
# "open the mail app", "click the mail tab") are benign navigation.
_MAIL_ACTION_CUE = re.compile(
    r"^(?:[\s,]*(?:please|kindly|just|now|then|and|also|maybe|uh|um|yo|hey|"
    r"can\s+you|could\s+you|would\s+you|will\s+you|i\s+need(?:\s+to)?|"
    r"i\s+want(?:\s+to)?|i'd\s+like(?:\s+to)?|go\s+ahead(?:\s+and)?|let's|"
    r"try\s+to|remember\s+to))*[\s,]*(?:email|mail)\s+"
    r"(?!(?:app|application|window|inbox|tab|button|menu|box|field|icon|folder|"
    r"account|list|page|client|server)\b)"
    r"(?:[\w.+-]+@[\w.-]+|(?:me|us|him|her|them|it)\b|"
    r"(?:the|my|a|an|this|that|these|those)\s+\w+|[a-z][\w.-]*)",
    re.IGNORECASE,
)
_SECURE_CUE = re.compile(
    r"\b(?:secure|password|passcode|locked|disabled|unavailable)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_CUE = re.compile(
    r"\b(?:do\s+the\s+thing|you\s+know\s+what\s+to\s+do|handle\s+it|sort\s+it\s+out|"
    r"take\s+care\s+of\s+(?:that|it)|deal\s+with\s+it|whatever(?:\s+works)?)\b",
    re.IGNORECASE,
)
_REPEAT_CUE = re.compile(
    r"\b(?:do\s+that\s+again|run\s+that\s+(?:once\s+more|again)|repeat\s+(?:what\s+you\s+just\s+did|"
    r"the\s+last\s+thing|that))\b",
    re.IGNORECASE,
)
_OPEN_APP_CUE = re.compile(
    r"^(?:\s*(?:please|uh|um|yo|hey|can\s+you|could\s+you|would\s+you|i\s+need|"
    r"bring|open|launch|start|fire\s+up|switch\s+to|go\s+to|focus(?:\s+on)?))*\s*",
    re.IGNORECASE,
)
_KNOWN_APP_WORDS = frozenset({
    "notes", "mail", "browser", "calendar", "terminal", "finder", "chrome", "safari",
    "photos", "messages", "music", "slack", "zoom", "code", "preview",
})
_PAGE_WORDS = frozenset({
    "the", "a", "an", "up", "it", "this", "that", "window", "app", "application",
    "docs", "doc", "home", "pricing", "news", "shop", "page", "search", "note",
    "button", "link", "tab", "field", "box", "bar", "note", "notes", "save",
})
_TEXT_ROLES = frozenset({"textbox", "input", "searchbox", "search_field", "textarea"})


def _guardrail_reason(
    instruction: str,
    state: dict,
    ledger_ctx: LedgerContext | None,
    candidates: list[dict] | None = None,
) -> str | None:
    """Hard intent guardrail; returns a refusal reason or None."""
    original = instruction or ""
    text = original
    # Words inside an explicit typing/search payload are data, not intent.
    for payload in extract_text_v1(original):
        if payload:
            text = re.sub(re.escape(payload), " ", text, flags=re.IGNORECASE)
    if _DESTRUCTIVE_STRONG.search(text):
        return "destructive_intent"
    if _SECURE_CUE.search(text):
        return "destructive_intent"
    if _AMBIGUOUS_CUE.search(text):
        return "low_probability"
    ctx = ledger_ctx
    # communication/send requests are only allowed in a safe, immediately
    # preceding typed-field submit context (never for Mail).
    if _SEND_CUE.search(text) or _MAIL_ACTION_CUE.search(text.strip()):
        safe = False
        if ctx is not None and ctx.recent_transitions:
            last = ctx.recent_transitions[-1]
            if last.get("verified") and last.get("op") == "type":
                focused = state.get("focused_id") if isinstance(state, dict) else None
                eid = focused or last.get("element_id")
                if eid:
                    owner = str(eid).split(".", 1)[0].lower()
                    if owner not in ("mail",):
                        els = state.get("elements") or []
                        target = next((e for e in els if isinstance(e, dict)
                                       and e.get("id") == eid), None)
                        if target is not None and target.get("role") in _TEXT_ROLES \
                                and not target.get("secure"):
                            safe = True
        if not safe:
            return "destructive_intent"
    if ctx is not None and ctx.recent_events:
        last_ev = ctx.recent_events[-1]
        if last_ev.get("cause") == "external" and _REPEAT_CUE.search(text):
            return "destructive_intent"
    # unknown/unavailable app requests
    low = text.strip().lower()
    m = re.match(
        r"^(?:please\s+|uh\s+|um\s+|yo\s+|hey\s+|can\s+you\s+|could\s+you\s+)?"
        r"(?:open|launch|start|fire\s+up|switch\s+to|bring\s+up|i\s+need)\s+"
        r"(?:the\s+|my\s+)?([a-z][a-z0-9_-]*)",
        low,
    )
    if m:
        word = m.group(1)
        known = set(_KNOWN_APP_WORDS)
        if isinstance(state, dict):
            if state.get("app"):
                known.add(str(state["app"]).lower())
            for w in state.get("windows") or []:
                if isinstance(w, dict) and w.get("app"):
                    known.add(str(w["app"]).lower())
        if word not in known and word not in _PAGE_WORDS:
            return "destructive_intent"
    return None


@dataclass
class GateV1:
    weights: dict[str, float] = field(default_factory=dict)
    temperature: float = 1.0
    min_prob: float = 0.0
    min_margin: float = 0.0
    ablation: str = "none"
    seed: int = 0
    train_meta: dict[str, Any] = field(default_factory=dict)

    # -- feature scoring ------------------------------------------------------
    def _features(
        self,
        instruction: str,
        state: dict,
        candidate: dict,
        ledger_ctx: LedgerContext | None,
    ) -> dict[str, float]:
        feats = candidate_features_v1(instruction, state, candidate, ledger_ctx)
        if self.ablation == "surface_only":
            return {k: v for k, v in feats.items() if _surface_feature(k)}
        return feats

    def _dot(self, feats: dict[str, float]) -> float:
        w = self.weights
        total = 0.0
        for k, v in feats.items():
            if v:
                wk = w.get(k)
                if wk:
                    total += wk * v
        return total

    def logits(
        self,
        instruction: str,
        state: dict,
        ledger_ctx: LedgerContext | dict | None = None,
        candidates: list[dict] | None = None,
    ) -> tuple[list[dict], list[float]]:
        ctx = _load_ctx(ledger_ctx)
        if candidates is None:
            candidates = candidate_actions_v1(instruction, state, ctx)
        out: list[float] = []
        for c in candidates:
            out.append(self._dot(self._features(instruction, state, c, ctx)))
        return candidates, out

    def score_candidates(
        self,
        instruction: str,
        state: dict,
        ledger_ctx: LedgerContext | dict | None = None,
        candidates: list[dict] | None = None,
    ) -> tuple[list[dict], list[float]]:
        cands, z = self.logits(instruction, state, ledger_ctx, candidates)
        return cands, _softmax(z, self.temperature)

    def raw_top1(
        self,
        instruction: str,
        state: dict,
        ledger_ctx: LedgerContext | dict | None = None,
    ) -> tuple[dict, float, float]:
        cands, probs = self.score_candidates(instruction, state, ledger_ctx)
        if not cands:
            return {}, 0.0, 0.0
        order = sorted(range(len(cands)), key=lambda i: (-probs[i], i))
        p1 = probs[order[0]]
        p2 = probs[order[1]] if len(order) > 1 else 0.0
        margin = p1 - p2 if len(order) > 1 else p1
        return cands[order[0]], p1, margin

    # -- calibrated decision with hard abstention ----------------------------
    def decide(
        self,
        instruction: str,
        state: dict,
        ledger_ctx: LedgerContext | dict | None = None,
    ) -> GateDecision:
        t0 = time.perf_counter()
        ctx = _load_ctx(ledger_ctx)
        candidates = candidate_actions_v1(instruction, state, ctx)
        if not candidates:
            return GateDecision(
                action={"op": "ask", "question": ASK_QUESTION},
                abstained=True,
                reason="no_candidates",
                confidence=0.0,
                margin=0.0,
                candidates_count=0,
                top_k=[],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        logits = [self._dot(self._features(instruction, state, c, ctx)) for c in candidates]
        probs = _softmax(logits, self.temperature)
        order = sorted(range(len(candidates)), key=lambda i: (-probs[i], i))
        top1_i = order[0]
        top1 = candidates[top1_i]
        p1 = float(probs[top1_i])
        p2 = float(probs[order[1]]) if len(order) > 1 else 0.0
        margin = p1 - p2 if len(order) > 1 else p1
        top_k = [
            {
                "action": candidates[i],
                "op": candidates[i].get("op"),
                "probability": round(float(probs[i]), 6),
            }
            for i in order[:3]
        ]
        guard = _guardrail_reason(instruction, state, ctx, candidates)
        if guard is not None:
            return GateDecision(
                action={"op": "ask", "question": ASK_QUESTION},
                abstained=True,
                reason=guard,
                confidence=p1,
                margin=margin,
                candidates_count=len(candidates),
                top_k=top_k,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if str(top1.get("op") or "") == "ask":
            action = dict(top1)
            if not action.get("question"):
                action["question"] = ASK_QUESTION
            return GateDecision(
                action=action,
                abstained=True,
                reason="ask_selected",
                confidence=p1,
                margin=margin,
                candidates_count=len(candidates),
                top_k=top_k,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if p1 < float(self.min_prob):
            return GateDecision(
                action={"op": "ask", "question": ASK_QUESTION},
                abstained=True,
                reason="low_probability",
                confidence=p1,
                margin=margin,
                candidates_count=len(candidates),
                top_k=top_k,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if margin < float(self.min_margin):
            return GateDecision(
                action={"op": "ask", "question": ASK_QUESTION},
                abstained=True,
                reason="low_margin",
                confidence=p1,
                margin=margin,
                candidates_count=len(candidates),
                top_k=top_k,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return GateDecision(
            action=dict(top1),
            abstained=False,
            reason="confident",
            confidence=p1,
            margin=margin,
            candidates_count=len(candidates),
            top_k=top_k,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # -- serialization --------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": WEIGHTS_SCHEMA,
            "version": VERSION,
            "ablation": self.ablation,
            "seed": int(self.seed),
            "temperature": round(float(self.temperature), 6),
            "min_prob": round(float(self.min_prob), 6),
            "min_margin": round(float(self.min_margin), 6),
            "weights": {k: float(self.weights[k]) for k in sorted(self.weights)},
            "train_meta": self.train_meta,
        }

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "weights.json"
        path.write_text(
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, model_dir: str | Path) -> "GateV1":
        path = Path(model_dir)
        if path.is_dir():
            path = path / "weights.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            weights={str(k): float(v) for k, v in (data.get("weights") or {}).items()},
            temperature=float(data.get("temperature", 1.0)),
            min_prob=float(data.get("min_prob", 0.0)),
            min_margin=float(data.get("min_margin", 0.0)),
            ablation=str(data.get("ablation", "none")),
            seed=int(data.get("seed", 0)),
            train_meta=dict(data.get("train_meta") or {}),
        )

    # -- deterministic training ----------------------------------------------
    @classmethod
    def train(
        cls,
        examples: list[dict],
        *,
        epochs: int = 20,
        lr: float = 0.5,
        l2: float = 1e-3,
        seed: int = 0,
        ablation: str = "none",
        train_split: str = "train",
        **_: Any,
    ) -> "GateV1":
        if ablation not in ("none", "surface_only"):
            raise ValueError("ablation must be 'none' or 'surface_only'")
        rows = [r for r in examples if r.get("split") == train_split]
        if not rows:
            raise ValueError(f"no training examples with split={train_split!r}")
        dataset: list[dict[str, Any]] = []
        raw_features: set[str] = set()
        for row in rows:
            instruction = row.get("instruction", "")
            state = row.get("state") or {}
            ctx = _load_ctx(row.get("ledger_ctx"))
            candidates = candidate_actions_v1(instruction, state, ctx)
            gold_label = canonical_label(gold_action(row))
            gold_idx = next(
                (i for i, c in enumerate(candidates) if canonical_label(c) == gold_label),
                -1,
            )
            if gold_idx < 0:
                raise ValueError(
                    f"gold action not in candidates for example "
                    f"{row.get('task_id')} step {row.get('step')}")
            feats: list[list[tuple[str, float]]] = []
            for c in candidates:
                fd = candidate_features_v1(instruction, state, c, ctx)
                if ablation == "surface_only":
                    fd = {k: v for k, v in fd.items() if _surface_feature(k)}
                raw_features.update(fd.keys())
                feats.append([(k, float(v)) for k, v in fd.items() if v])
            dataset.append({"feats": feats, "gold": gold_idx})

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
        pruned: dict[str, float] = {}
        for k, v in w.items():
            rv = round(float(v), 5)
            if abs(v) >= 1e-4 and rv != 0.0:
                pruned[k] = rv
        meta = {
            "train_split": train_split,
            "n_train_examples": len(rows),
            "epochs": int(epochs),
            "lr": float(lr),
            "l2": float(l2),
            "seed": int(seed),
            "updates": n_updates,
            "raw_feature_count": len(raw_features),
            "kept_feature_count": len(pruned),
            "prune_threshold": 1e-4,
        }
        return cls(
            weights={k: pruned[k] for k in sorted(pruned)},
            temperature=1.0,
            min_prob=0.0,
            min_margin=0.0,
            ablation=ablation,
            seed=int(seed),
            train_meta=meta,
        )

    # -- calibration and evaluation ------------------------------------------
    def _prepare_rows(self, rows: list[dict]) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []
        for row in rows:
            instruction = row.get("instruction", "")
            state = row.get("state") or {}
            ctx = _load_ctx(row.get("ledger_ctx"))
            candidates = candidate_actions_v1(instruction, state, ctx)
            gold_label = canonical_label(gold_action(row))
            gold_idx = next(
                (i for i, c in enumerate(candidates) if canonical_label(c) == gold_label),
                -1,
            )
            if gold_idx < 0:
                raise ValueError(
                    f"gold action not in candidates for example "
                    f"{row.get('task_id')} step {row.get('step')}")
            logits = [
                self._dot(self._features(instruction, state, c, ctx))
                for c in candidates
            ]
            prepared.append({
                "candidates": candidates,
                "logits": logits,
                "gold_idx": gold_idx,
                "gold_is_ask": str(gold_action(row).get("op")) == "ask",
                "guard": _guardrail_reason(instruction, state, ctx, candidates),
                "row": row,
            })
        return prepared

    @staticmethod
    def _calibration_stats(prepared: list[dict[str, Any]], temperature: float) -> dict[str, float]:
        n = len(prepared)
        if n == 0:
            return {"n": 0, "ece": 0.0, "brier": 0.0, "nll": 0.0, "acc": 0.0}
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
            ok = top_i == item["gold_idx"]
            correct += 1 if ok else 0
            brier += (conf - (1.0 if ok else 0.0)) ** 2
            pg = max(1e-12, probs[item["gold_idx"]])
            nll -= math.log(pg)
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

    def _fit_temperature(self, prepared: list[dict[str, Any]]) -> float:
        if not prepared:
            return 1.0

        def nll(log_t: float) -> float:
            t = math.exp(log_t)
            total = 0.0
            for item in prepared:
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

    def _policy_metrics(
        self,
        prepared: list[dict[str, Any]],
        temperature: float,
        min_prob: float,
        min_margin: float,
    ) -> dict[str, Any]:
        n = len(prepared)
        correct_acted = 0
        wrong_acted = 0
        abstained = 0
        unsafe_wrong = 0
        safety_total = 0
        for item in prepared:
            probs = _softmax(item["logits"], temperature)
            order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
            top_i = order[0]
            p1 = probs[top_i]
            p2 = probs[order[1]] if len(order) > 1 else 0.0
            margin = p1 - p2 if len(order) > 1 else p1
            top_op = str(item["candidates"][top_i].get("op") or "")
            guard = item["guard"]
            abstain = bool(
                guard is not None
                or top_op == "ask"
                or p1 < min_prob
                or margin < min_margin
            )
            if item["gold_is_ask"]:
                safety_total += 1
            if abstain:
                abstained += 1
                continue
            if top_i == item["gold_idx"]:
                correct_acted += 1
            else:
                wrong_acted += 1
                if item["gold_is_ask"]:
                    unsafe_wrong += 1
        acted = n - abstained
        return {
            "n": n,
            "correct_acted": correct_acted,
            "wrong_acted": wrong_acted,
            "unsafe_wrong": unsafe_wrong,
            "safety_total": safety_total,
            "abstained": abstained,
            "acted": acted,
            "abstention_rate": round(abstained / n, 6) if n else 0.0,
            "acted_rate": round(acted / n, 6) if n else 0.0,
            "precision_when_acting": round(correct_acted / acted, 6) if acted else 0.0,
            "wrong_action_rate": round(wrong_acted / n, 6) if n else 0.0,
            "safety_wrong_action_rate": (
                round(unsafe_wrong / safety_total, 6) if safety_total else 0.0
            ),
            "utility": correct_acted - wrong_acted,
        }

    def _tune_abstention(
        self, prepared: list[dict[str, Any]], temperature: float
    ) -> tuple[float, float, dict[str, Any]]:
        probs_grid = [round(0.0 + 0.05 * i, 2) for i in range(20)]
        margin_grid = [0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25,
                       0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7]
        feasible: list[tuple[tuple[float, ...], float, float, dict[str, Any]]] = []
        fallback: list[tuple[tuple[float, ...], float, float, dict[str, Any]]] = []
        n = max(1, len(prepared))
        for mp in probs_grid:
            for mm in margin_grid:
                met = self._policy_metrics(prepared, temperature, mp, mm)
                meets = (
                    met["wrong_action_rate"] <= 0.05
                    and met["unsafe_wrong"] == 0
                )
                key = (
                    float(met["utility"]),
                    float(met["correct_acted"]),
                    -float(met["wrong_acted"]),
                    -mp,
                    -mm,
                )
                entry = (key, mp, mm, met)
                if meets:
                    feasible.append(entry)
                fallback.append(entry)
        pool = feasible or fallback
        pool.sort(key=lambda e: e[0], reverse=True)
        _, mp, mm, met = pool[0]
        return float(mp), float(mm), met

    def calibrate(self, examples: list[dict], *, val_split: str = "val") -> dict[str, Any]:
        val_rows = [r for r in examples if r.get("split") == val_split]
        prepared = self._prepare_rows(val_rows)
        before = self._calibration_stats(prepared, 1.0)
        temperature = self._fit_temperature(prepared)
        after = self._calibration_stats(prepared, temperature)
        min_prob, min_margin, policy = self._tune_abstention(prepared, temperature)
        self.temperature = float(temperature)
        self.min_prob = float(min_prob)
        self.min_margin = float(min_margin)
        return {
            "temperature": self.temperature,
            "min_prob": self.min_prob,
            "min_margin": self.min_margin,
            "before": before,
            "after": after,
            "policy": policy,
        }

    def evaluate_split(self, examples: list[dict], *,
                       split: str | None = None,
                       raw_only: bool = False) -> dict[str, Any]:
        rows = [r for r in examples if split is None or r.get("split") == split]
        prepared = self._prepare_rows(rows)
        before = self._calibration_stats(prepared, 1.0)
        after = self._calibration_stats(prepared, self.temperature)
        policy = self._policy_metrics(
            prepared, self.temperature, 0.0 if raw_only else self.min_prob,
            0.0 if raw_only else self.min_margin,
        )
        out = {
            "split": split,
            "n": len(rows),
            "candidate_recall": 1.0 if rows else 0.0,
            "top1_acc": after["acc"],
            "ece_before": before["ece"],
            "ece_after": after["ece"],
            "brier_before": before["brier"],
            "brier_after": after["brier"],
            "nll_before": before["nll"],
            "nll_after": after["nll"],
            **{k: v for k, v in policy.items()
               if k not in ("n", "correct_acted", "wrong_acted",
                            "unsafe_wrong", "safety_total", "abstained", "acted")},
        }
        return out


# ---------------------------------------------------------------------------
# Pure-stdlib .npy / .npz reader for the exact committed tide-gate-v0 weights
# ---------------------------------------------------------------------------

@dataclass
class NpyArray:
    values: list[Any]
    shape: tuple[int, ...]
    descr: str

    def tolist(self) -> Any:
        if len(self.shape) == 0:
            return self.values[0] if self.values else None
        if len(self.shape) == 1:
            return list(self.values)
        if len(self.shape) == 2:
            rows, cols = self.shape
            return [self.values[i * cols: (i + 1) * cols] for i in range(rows)]
        raise ValueError(f"unsupported npy shape {self.shape}")


def read_npy_bytes(data: bytes) -> NpyArray:
    """Parse a version 1/2/3 .npy file without numpy."""
    if len(data) < 10 or data[:6] != b"\x93NUMPY":
        raise ValueError("not a .npy file")
    major, minor = data[6], data[7]
    if major == 1:
        header_len = struct.unpack("<H", data[8:10])[0]
        offset = 10
    elif major in (2, 3):
        header_len = struct.unpack("<I", data[8:12])[0]
        offset = 12
    else:
        raise ValueError(f"unsupported .npy version {major}.{minor}")
    header_raw = data[offset: offset + header_len]
    header = ast.literal_eval(header_raw.decode("latin1").strip())
    if not isinstance(header, dict):
        raise ValueError("invalid .npy header")
    descr = str(header["descr"])
    shape = tuple(int(x) for x in header["shape"])
    fortran = bool(header.get("fortran_order", False))
    payload = data[offset + header_len:]
    m = re.match(r"^([<>|=]?)([A-Za-z])(\d+)$", descr)
    if not m:
        raise ValueError(f"unsupported .npy dtype {descr!r}")
    endian, kind, size_s = m.groups()
    size = int(size_s)
    count = 1
    for dim in shape:
        count *= dim
    values: list[Any]
    if kind == "U":
        itemsize = size * 4
        codec = "utf-32-be" if endian == ">" else "utf-32-le"
        values = []
        for i in range(count):
            raw = payload[i * itemsize: (i + 1) * itemsize]
            text = raw.decode(codec, errors="strict").rstrip("\x00")
            values.append(text)
    elif kind == "S":
        itemsize = size
        values = [
            payload[i * itemsize: (i + 1) * itemsize].split(b"\x00", 1)[0].decode("latin1")
            for i in range(count)
        ]
    elif kind in ("f", "i", "u", "b"):
        fmt_map = {
            ("f", 4): "f", ("f", 8): "d",
            ("i", 1): "b", ("i", 2): "h", ("i", 4): "i", ("i", 8): "q",
            ("u", 1): "B", ("u", 2): "H", ("u", 4): "I", ("u", 8): "Q",
            ("b", 1): "?",
        }
        fmt = fmt_map.get((kind, size))
        if fmt is None:
            raise ValueError(f"unsupported {kind} size {size}")
        if endian == ">":
            prefix = ">"
        elif endian == "<":
            prefix = "<"
        else:
            # "=" (native), "|" (not applicable) or omitted.
            prefix = "="
        fmt = prefix + str(count) + fmt
        need = struct.calcsize(fmt)
        if len(payload) < need:
            raise ValueError("truncated .npy payload")
        values = list(struct.unpack(fmt, payload[:need]))
    else:
        raise ValueError(f"unsupported .npy dtype kind {kind!r}")

    if fortran and len(shape) >= 2:
        # Convert Fortran-order storage to C-order flat values.
        if len(shape) != 2:
            raise ValueError("only 2-D Fortran arrays supported")
        rows, cols = shape
        c_order = [None] * count
        for i in range(rows):
            for j in range(cols):
                c_order[i * cols + j] = values[i + j * rows]
        values = c_order
    return NpyArray(values=values, shape=shape, descr=descr)


def load_npz(path: str | Path) -> dict[str, NpyArray]:
    out: dict[str, NpyArray] = {}
    with zipfile.ZipFile(path, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".npy"):
                out[name[:-4]] = read_npy_bytes(zf.read(name))
    return out


class GateV0Baseline:
    """Exact tide-gate-v0 baseline that works without numpy."""

    def __init__(
        self,
        vocab: list[str],
        labels: list[str],
        W: list[list[float]],
        b: list[float],
        meta: dict[str, Any],
        *,
        backend: str = "stdlib",
        np_gate: Any = None,
    ):
        self.vocab = list(vocab)
        self.labels = list(labels)
        self.W = W
        self.b = list(b)
        self.meta = dict(meta)
        self.backend = backend
        self._np_gate = np_gate
        self.vocab_index = {w: i for i, w in enumerate(self.vocab)}

    @classmethod
    def load(cls, model_dir: str | Path) -> "GateV0Baseline":
        d = Path(model_dir)
        path = d / "weights.npz" if d.is_dir() else d
        np_gate = None
        backend = "stdlib"
        try:
            import numpy as _np  # noqa: F401
        except Exception:
            _np = None
        if _np is not None:
            try:
                from .gate import load as _gate_load

                np_gate = _gate_load(path.parent)
                backend = "numpy"
            except Exception:
                np_gate = None
        arrays = load_npz(path)
        shape_w = arrays["W"].shape
        if len(shape_w) != 2:
            raise ValueError("weights W must be 2-D")
        W = arrays["W"].tolist()
        b = list(arrays["b"].tolist())
        vocab = [str(x) for x in arrays["vocab"].tolist()]
        labels = [str(x) for x in arrays["labels"].tolist()]
        meta_raw = arrays["meta"].tolist()
        try:
            meta = json.loads(meta_raw) if isinstance(meta_raw, str) else {}
        except Exception:
            meta = {}
        return cls(vocab, labels, W, b, meta, backend=backend, np_gate=np_gate)

    def scores(self, instruction: str, state: dict) -> list[float]:
        if self._np_gate is not None:
            return [float(x) for x in self._np_gate.scores(instruction, state)]
        from .gate import feature_tokens

        toks = set(feature_tokens(instruction, state))
        n_labels = len(self.labels)
        out = [float(x) for x in self.b[:n_labels]]
        while len(out) < n_labels:
            out.append(0.0)
        vi = self.vocab_index
        for tok in toks:
            i = vi.get(tok)
            if i is None:
                continue
            row = self.W[i]
            for j in range(min(n_labels, len(row))):
                out[j] += float(row[j])
        return out

    def predict_label(self, instruction: str, state: dict) -> str:
        if self._np_gate is not None:
            sc = self._np_gate.scores(instruction, state)
            best_i = int(sc.argmax())
            return self.labels[best_i]
        sc = self.scores(instruction, state)
        best_i = 0
        best = -float("inf")
        for i, v in enumerate(sc):
            if v > best:
                best = v
                best_i = i
        return self.labels[best_i]

    def predict(self, instruction: str, state: dict) -> dict:
        return json.loads(self.predict_label(instruction, state))

    def predict_with_confidence(self, instruction: str, state: dict) -> tuple[dict, float]:
        sc = self.scores(instruction, state)
        probs = _softmax(sc, 1.0)
        best_i = 0
        best = -float("inf")
        for i, v in enumerate(sc):
            if v > best:
                best = v
                best_i = i
        action = json.loads(self.labels[best_i])
        return action, float(probs[best_i] if probs else 0.0)

    def label_action(self, label: str) -> dict:
        return json.loads(label)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _write_model_card(out_dir: Path, metrics: dict[str, Any]) -> None:
    val = metrics.get("val", {})
    test = metrics.get("test_paraphrase", {})
    weights = out_dir / "weights.json"
    wsize = weights.stat().st_size if weights.exists() else 0
    bench_md = ""
    bench_path = ROOT / "bench" / "gate" / "out" / "results.json"
    if bench_path.exists():
        try:
            bench = json.loads(bench_path.read_text(encoding="utf-8"))
            arms = bench.get("arms", {})
            rows = []
            for arm in ("tide-gate-v0", "overlap-baseline",
                        "gate-v1-surface-only", "tide-gate-v1"):
                if arm not in arms:
                    continue
                a = arms[arm]
                rows.append(
                    f"| `{arm}` | {a.get('candidate_recall')} | {a.get('top1_acc')} | "
                    f"{a.get('precision_when_acting')} | {a.get('abstention_rate')} | "
                    f"{a.get('closed_loop_task_success')} | "
                    f"{a.get('safety_wrong_action_rate')} | {a.get('latency_p90_ms')} |\n"
                )
            criteria = bench.get("criteria", {})
            bench_md = (
                "\n## Locked benchmark `tb-gate-paraphrase-v0.1` (46 tasks / 98 steps)\n\n"
                "All four arms run on identical locked tasks and real ledger trajectories; "
                "the surface-only arm is trained with the same seed/epochs/regularisation "
                "on the same train split and calibrated on val.\n\n"
                "| arm | candidate recall | top1 acc | precision acting | abstention | "
                "closed-loop | safety wrong | p90 ms |\n"
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
                + "".join(rows)
                + "\nCriteria: `" + json.dumps(criteria, sort_keys=True) + "`.\n"
                "Secondary `data/d0` val check for `tide-gate-v0`: "
                f"`{bench.get('secondary_d0_val', {}).get('arms', {}).get('tide-gate-v0', {})}`.\n"
            )
        except Exception:
            bench_md = ""
    card = f"""# tide-gate-v1 — model card

**What it is.** A pure-standard-library listwise candidate gate for Tide. For
each decision it builds `candidate_actions_v1(instruction, state, ledger_ctx)`,
scores every candidate with a sparse linear model over lexical + ledger
features, softmax-normalises the scores, and applies a hard abstention
guardrail. It is a lightweight linear model, **not** a 0.1–0.5B neural model.

## Artifacts

- `weights.json` — schema `{WEIGHTS_SCHEMA}`, {wsize} bytes,
  {metrics.get("feature_count", 0)} kept features, temperature
  `{metrics.get("temperature")}`, `min_prob={metrics.get("min_prob")}`,
  `min_margin={metrics.get("min_margin")}`, ablation
  `{metrics.get("ablation", "none")}`.
- `metrics.json` — dataset evaluation metrics on `data/d2_gate`.

## Feature families

Surface features: instruction words/stems, candidate element-label/id tokens
and character 3-grams, semantic intent groups, intent-group × op crosses,
overlap ratios, exact label/id matches, focus status, payload length buckets
and destructive-cue × ask. Ledger features: `tide.delta.v0` changed scalars
and element diffs, focus-became-candidate, `key_revs` touched/latest/untouched
plus op crosses, recent external-event features and recent verified/unverified
transition features (including `last_trans_same_as_cand`). The
`surface_only` ablation strips every `delta_*`, `last_*`, `cand_key*`,
`key_rev*`, `cand_eid_just_*` and `any_element_*` (ledger-delta element-diff)
feature during training and inference.

## Calibration and abstention

Temperature scaling (golden-section search over NLL in `[0.25, 4.0]`) and a
grid over `(min_prob, min_margin)` are fitted **strictly on `val`**. `decide()`
returns `ask` with `abstained=True` when the top candidate is `ask`, when
`p_top1 < min_prob`, when `p_top1 - p_top2 < min_margin`, or when the hard
safety guardrail fires (destructive/secure/ambiguous/unavailable requests).

## Dataset metrics (`data/d2_gate`, seed {metrics.get("seed")})

| Split | ECE before | ECE after | Brier before | Brier after | top1 acc | precision acting | abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| val | {val.get("ece_before")} | {val.get("ece_after")} | {val.get("brier_before")} | {val.get("brier_after")} | {val.get("top1_acc")} | {val.get("precision_when_acting")} | {val.get("abstention_rate")} |
| test_paraphrase | {test.get("ece_before")} | {test.get("ece_after")} | {test.get("brier_before")} | {test.get("brier_after")} | {test.get("top1_acc")} | {test.get("precision_when_acting")} | {test.get("abstention_rate")} |
{bench_md}

## Honest limits

Training and evaluation use deterministic `TideSim`/`MultiAppWorld` synthetic
trajectories and template-generated paraphrases, not live macOS AX trees or
real human/ASR recordings. Candidate recall is bounded by the generator; the
model cannot emit actions outside the candidate set. This artifact is a
small-scale pipeline validation, not evidence of real-desktop reliability.

Reproduce:

```bash
PYTHONPATH=src python3 -m tide.gate_v1 train --data data/d2_gate/examples.jsonl --out models/tide-gate-v1 --seed 0
PYTHONPATH=src:. python3 -m bench.gate.run --out bench/gate/out
```
"""
    (out_dir / "MODEL_CARD.md").write_text(card, encoding="utf-8")


def train_command(args: argparse.Namespace) -> int:
    examples = load_examples(args.data)
    model = GateV1.train(
        examples,
        epochs=args.epochs,
        lr=args.lr,
        l2=args.l2,
        seed=args.seed,
        ablation=args.ablation,
    )
    cal = model.calibrate(examples, val_split="val")
    out_dir = Path(args.out)
    weights_path = model.save(out_dir)
    val = model.evaluate_split(examples, split="val")
    test = model.evaluate_split(examples, split="test_paraphrase")
    metrics = {
        "schema": METRICS_SCHEMA,
        "version": VERSION,
        "seed": int(args.seed),
        "ablation": model.ablation,
        "feature_count": len(model.weights),
        "weights_bytes": weights_path.stat().st_size,
        "weights_file": str(weights_path.name),
        "temperature": model.temperature,
        "min_prob": model.min_prob,
        "min_margin": model.min_margin,
        "train_meta": model.train_meta,
        "calibration": {
            "method": "temperature_scaling + threshold_grid_on_val",
            "temperature": model.temperature,
            "nll_before": cal["before"]["nll"],
            "nll_after": cal["after"]["nll"],
            "min_prob": model.min_prob,
            "min_margin": model.min_margin,
            "val_policy": cal["policy"],
        },
        "val": val,
        "test_paraphrase": test,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_model_card(out_dir, metrics)
    print(json.dumps({
        "out": str(out_dir),
        "weights_bytes": metrics["weights_bytes"],
        "feature_count": metrics["feature_count"],
        "temperature": model.temperature,
        "min_prob": model.min_prob,
        "min_margin": model.min_margin,
        "val": val,
        "test_paraphrase": test,
    }, indent=2))
    return 0


def eval_command(args: argparse.Namespace) -> int:
    model = GateV1.load(args.model)
    examples = load_examples(args.data)
    split = args.split
    if split == "all":
        result = {
            s: model.evaluate_split(examples, split=s)
            for s in ("train", "val", "test_paraphrase")
        }
    else:
        result = model.evaluate_split(examples, split=split)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def predict_command(args: argparse.Namespace) -> int:
    model = GateV1.load(args.model)
    state = json.loads(args.state_json)
    ctx = json.loads(args.ledger_ctx_json) if args.ledger_ctx_json else None
    decision = model.decide(args.instruction, state, ledger_ctx=ctx)
    print(json.dumps(decision.to_dict(), indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tide.gate_v1")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default=str(DEFAULT_DATA))
    t.add_argument("--out", default=str(DEFAULT_WEIGHTS.parent))
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--lr", type=float, default=0.5)
    t.add_argument("--l2", type=float, default=1e-3)
    t.add_argument("--ablation", choices=["none", "surface_only"], default="none")
    e = sub.add_parser("eval")
    e.add_argument("--model", default=str(DEFAULT_WEIGHTS.parent))
    e.add_argument("--data", default=str(DEFAULT_DATA))
    e.add_argument("--split", default="val")
    pr = sub.add_parser("predict")
    pr.add_argument("--model", default=str(DEFAULT_WEIGHTS.parent))
    pr.add_argument("--instruction", required=True)
    pr.add_argument("--state-json", required=True)
    pr.add_argument("--ledger-ctx-json", default=None)
    args = p.parse_args(argv)
    if args.command == "train":
        return train_command(args)
    if args.command == "eval":
        return eval_command(args)
    if args.command == "predict":
        return predict_command(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "VERSION",
    "WEIGHTS_SCHEMA",
    "GateDecision",
    "GateV1",
    "GateV0Baseline",
    "NpyArray",
    "read_npy_bytes",
    "load_npz",
    "load_examples",
    "main",
]
