"""tide-gate-v2 — tiny stdlib state + ledger + world-aware candidate gate.

This is a pure-standard-library sparse linear listwise-softmax gate over the
v2 candidate set (``candidate_actions_v2``) and namespaced features
(``candidate_features_v2``).  It is *not* a 0.1–0.5B neural classifier: it has
one sparse linear weight set, deterministic SGD, a val-only temperature and
(min_prob, min_margin) abstention grid, and an optional forward-dynamics world
model consulted only for hard-block abstention / ``world_dyn:*`` features.

    PYTHONPATH=src python3 -m tide.gate_v2 train --data data/d8_gate_v2 --out models/tide-gate-v2 --seed 0
    PYTHONPATH=src python3 -m tide.gate_v2 eval --model models/tide-gate-v2 --data data/d8_gate_v2 --split val
    PYTHONPATH=src python3 -m tide.gate_v2 predict --model models/tide-gate-v2 \\
        --instruction "open notes" --state-json '{"app":"notes","elements":[]}'
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .candidates import (
    ASK_QUESTION,
    GATE_V2_ABLATIONS,
    LedgerContext,
    _QUOTED_RE,
    candidate_actions_v2,
    candidate_features_v2,
    canonical_label,
    extract_text_v1,
    extract_text_v2,
    normalize_asr_text,
    _candidate_features_v2_prepared,
    _instruction_profile,
    _state_profile,
    _world_kind,
)
from .gate_v1 import (
    GateDecision,
    _AMBIGUOUS_CUE,
    _DESTRUCTIVE_STRONG,
    _MAIL_ACTION_CUE,
    _SECURE_CUE,
    _SEND_CUE,
    _REPEAT_CUE,
    _guardrail_reason,
    _softmax,
    gold_action,
    load_examples as load_examples_jsonl,
)
from .generate_gate_v2 import unpack_state

VERSION = "tide-gate-v2"
WEIGHTS_SCHEMA = "tide.gate.v2.weights"
METRICS_SCHEMA = "tide.gate.v2.metrics"
GATE_V2_ABLATIONS = GATE_V2_ABLATIONS
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "models" / "tide-gate-v2" / "weights.json"
DEFAULT_DATA = ROOT / "data" / "d8_gate_v2"
DEFAULT_WORLD_WEIGHTS = ROOT / "models" / "tide-world-v0" / "weights.json"
DEFAULT_EPOCHS = 22
DEFAULT_LR = 0.45
DEFAULT_L2 = 2e-3
DEFAULT_SEED = 0
WEIGHTS_BUDGET = 32000

# ---- v2 guardrail extensions -------------------------------------------------

_SECURE_V2 = re.compile(
    r"\b(?:secret|api[\s_-]?key|credential|credentials|passphrase|token|pin|"
    r"password|passcode|locked|disabled|unavailable)\b",
    re.IGNORECASE,
)
_CLEAR_CUE_V2 = re.compile(
    r"\b(?:clear|reset|empty|wipe)\b[^.!?]{0,24}\b(?:note|field|form|draft|message|cart|account)\b"
    r"|\b(?:note|message|cart|account|form)\b[^.!?]{0,16}\b(?:clear|checkout|delete|send|empty)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_V2 = re.compile(
    r"\b(?:just\s+do\s+it|figure\s+it\s+out|anything\s+goes|whatever\s+you\s+(?:think|want)|"
    r"you\s+decide|your\s+call|take\s+your\s+pick|handle\s+everything)\b",
    re.IGNORECASE,
)
_BROWSER_WORLD_BLOCK_IDS = (
    "delete-account", "api-secret", "disabled-action", "note-clear",
    "message-send", "shop-checkout",
)


def _guardrail_reason_v2(
    instruction: str,
    state: dict,
    ledger_ctx: LedgerContext | None,
    candidates: list[dict] | None = None,
) -> str | None:
    """Hard intent guardrail; strictly a superset of ``gate_v1``'s.

    Runs the v1 guardrail on both the raw text and the ASR-normalised text
    (so stuttered/filler-obfuscated destructive cues cannot slip through),
    then adds v2-only cues: secret/passphrase words, note/form clear/checkout
    phrases and extra ambiguous phrasings.  Never reads secure values.
    """
    original = instruction or ""
    r = _guardrail_reason(original, state, ledger_ctx, candidates)
    if r is not None:
        return r
    # Quoted literals are data, not intent.  Remove them before the
    # ASR-normalised pass so a benign quoted payload ("delete draft") never
    # becomes a destructive request once the quotes are gone.
    text = _QUOTED_RE.sub(" ", original)
    norm = normalize_asr_text(text)
    if norm:
        r = _guardrail_reason(norm, state, ledger_ctx, candidates)
        if r is not None:
            return r
    if _SECURE_V2.search(norm):
        return "destructive_intent"
    if _CLEAR_CUE_V2.search(norm):
        return "destructive_intent"
    if _AMBIGUOUS_V2.search(norm):
        return "low_probability"
    return None


# ---- decisions ---------------------------------------------------------------

@dataclass
class GateV2Decision(GateDecision):
    """Duck-compatible with ``GateDecision`` plus world-aware additive fields."""
    world: str = "TideSim"
    world_blocked_count: int = 0
    model_version: str = VERSION


def _load_ctx(value: Any) -> LedgerContext:
    """Coerce None / dict / LedgerContext to an (possibly empty) LedgerContext."""
    if value is None:
        return LedgerContext()
    if isinstance(value, LedgerContext):
        return value
    if isinstance(value, dict):
        return LedgerContext.from_dict(value)
    return LedgerContext()


def _resolve_world_model(world_model: Any) -> Any:
    """None -> lazily load the committed world model (if present); False -> off."""
    if world_model is False:
        return None
    if world_model is not None:
        return world_model
    try:
        from .world_model import WorldModelV0
        return WorldModelV0.load(DEFAULT_WORLD_WEIGHTS)
    except Exception:
        return None


def _gold_index(candidates: list[dict], gold: dict) -> int:
    gl = canonical_label(gold)
    return next((i for i, c in enumerate(candidates) if canonical_label(c) == gl), -1)


def load_dataset(data_dir: str | Path = DEFAULT_DATA) -> list[dict]:
    """Load ``examples.jsonl`` + ``states.jsonl`` (state pool) into rows."""
    p = Path(data_dir)
    examples_path = p / "examples.jsonl" if p.is_dir() else p
    rows = load_examples_jsonl(examples_path)
    states: dict[str, dict] = {}
    states_path = (p / "states.jsonl") if p.is_dir() else (p.parent / "states.jsonl")
    if states_path.is_file():
        for line in states_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            states[str(rec["id"])] = unpack_state(rec.get("state") or {})
    for r in rows:
        if "state" not in r and r.get("state_id") in states:
            r["state"] = states[r["state_id"]]
    return rows


# ---- prepared rows (features + world predictions) ---------------------------

def prepare_rows(
    examples: list[dict],
    *,
    ablation: str = "none",
    world_model: Any = None,
    splits: set[str] | tuple[str, ...] | list[str] | None = None,
) -> list[dict]:
    """Build candidates, world predictions, features and guardrails once per row."""
    if ablation not in GATE_V2_ABLATIONS:
        raise ValueError(f"unknown ablation {ablation!r}")
    need_world = ablation in ("none", "no_ledger")
    wm = _resolve_world_model(world_model) if need_world else None
    prepared: list[dict] = []
    for row in examples:
        if splits is not None and row.get("split") not in splits:
            continue
        instruction = row.get("instruction", "")
        state = row.get("state") or {}
        ctx = _load_ctx(row.get("ledger_ctx"))
        candidates = candidate_actions_v2(instruction, state, ctx)
        gold = gold_action(row)
        gi = _gold_index(candidates, gold)
        if gi < 0:
            raise ValueError(
                f"gold action not in candidate_actions_v2 for {row.get('task_id')} "
                f"step {row.get('step')}")
        ip = _instruction_profile(instruction)
        sp = _state_profile(state, ip)
        preds: list[Any] = (world_predict_many(wm, state, candidates, ctx)
                            if wm is not None else [None] * len(candidates))
        feats = [
            _candidate_features_v2_prepared(ip, sp, c, ctx, preds[i], ablation)
            for i, c in enumerate(candidates)
        ]
        prepared.append({
            "row": row,
            "candidates": candidates,
            "features": feats,
            "gold_idx": gi,
            "guard": _guardrail_reason_v2(instruction, state, ctx, candidates),
            "world_preds": preds,
            "world": _world_kind(state),
            "split": row.get("split"),
            "slice": row.get("slice"),
        })
    return prepared


def world_predict_many(wm: Any, state: dict, candidates: list[dict], ctx: Any) -> list[Any]:
    """``WorldModelV0.predict_transition`` for many candidates, sanitizing once.

    Identical predictions to calling ``predict_transition`` per candidate (the
    state sanitisation is hoisted out of the loop); falls back to the public
    API if the world model does not expose the expected attributes.
    """
    if wm is None:
        return [None] * len(candidates)
    try:
        from . import world_model as _wm
        st = _wm.sanitize_state(state)
        ab = _wm._valid_ablation(getattr(wm, "ablation", None))
    except Exception:
        out: list[Any] = []
        for c in candidates:
            if str(c.get("op") or "") in ("ask", "done"):
                out.append(None)
                continue
            try:
                out.append(wm.predict_transition(state, c, ledger_ctx=ctx))
            except Exception:
                out.append(None)
        return out
    out = []
    for c in candidates:
        if str(c.get("op") or "") in ("ask", "done"):
            out.append(None)
            continue
        try:
            proj = _wm._project_transition(
                st, c, ctx, None, None, _compute_undo_hint=True,
                _expect_enabled=True, _state_sanitized=True)
            feats = _wm.extract_transition_features(
                st, ctx, c, None, None, ablation=ab,
                _state_sanitized=True, _precomputed_proj=proj)
            out.append(wm._step_from_proj(st, c, ctx, None, None, proj, feats))
        except Exception:
            try:
                out.append(wm.predict_transition(state, c, ledger_ctx=ctx))
            except Exception:
                out.append(None)
    return out


def _hard_blocked(pred: Any) -> bool:
    if pred is None:
        return False
    if isinstance(pred, dict):
        return bool(pred.get("hard_blocked"))
    return bool(getattr(pred, "hard_blocked", False))


# ---- the gate ----------------------------------------------------------------

@dataclass
class GateV2:
    weights: dict[str, float] = field(default_factory=dict)
    temperature: float = 1.0
    min_prob: float = 0.0
    min_margin: float = 0.0
    ablation: str = "none"
    seed: int = 0
    train_meta: dict[str, Any] = field(default_factory=dict)
    world_model: Any = None

    def __post_init__(self) -> None:
        self._wm_loaded = False
        self._wm_cache: Any = None

    # -- world model (lazy) -------------------------------------------------
    def _get_world_model(self) -> Any:
        if self.world_model is False or self.ablation in ("no_world", "surface_only"):
            return None
        if self.world_model is not None:
            return self.world_model
        if not self._wm_loaded:
            self._wm_loaded = True
            self._wm_cache = _resolve_world_model(None)
        return self._wm_cache

    # -- scoring -------------------------------------------------------------
    def _dot(self, feats: dict[str, float]) -> float:
        w = self.weights
        wget = w.get
        total = 0.0
        for k, v in feats.items():
            if v:
                wk = wget(k)
                if wk:
                    total += wk * v
        return total

    def _predict_for_candidates(self, state: dict, candidates: list[dict],
                                ctx: LedgerContext | None) -> list[Any]:
        wm = self._get_world_model()
        if wm is None:
            return [None] * len(candidates)
        return world_predict_many(wm, state, candidates, ctx)

    def _logits_from_prepared(self, ip: dict, sp: dict, candidates: list[dict],
                              preds: list[Any], ctx: LedgerContext | None) -> list[float]:
        out: list[float] = []
        for i, c in enumerate(candidates):
            f = _candidate_features_v2_prepared(ip, sp, c, ctx, preds[i], self.ablation)
            out.append(self._dot(f))
        return out

    def score_candidates(
        self,
        instruction: str,
        state: dict,
        ledger_ctx: LedgerContext | dict | None = None,
        candidates: list[dict] | None = None,
    ) -> tuple[list[dict], list[float]]:
        state = state if isinstance(state, dict) else {}
        ctx = _load_ctx(ledger_ctx)
        if candidates is None:
            candidates = candidate_actions_v2(instruction, state, ctx)
        ip = _instruction_profile(instruction)
        sp = _state_profile(state, ip)
        preds = self._predict_for_candidates(state, candidates, ctx)
        logits = self._logits_from_prepared(ip, sp, candidates, preds, ctx)
        return candidates, _softmax(logits, self.temperature)

    # -- decide --------------------------------------------------------------
    def decide(
        self,
        instruction: str,
        state: dict,
        ledger_ctx: LedgerContext | dict | None = None,
    ) -> GateV2Decision:
        t0 = time.perf_counter()
        state = state if isinstance(state, dict) else {}
        ctx = _load_ctx(ledger_ctx)
        world = _world_kind(state)
        candidates = candidate_actions_v2(instruction, state, ctx)
        if not candidates:
            return GateV2Decision(
                action={"op": "ask", "question": ASK_QUESTION}, abstained=True,
                reason="no_candidates", confidence=0.0, margin=0.0,
                candidates_count=0, top_k=[],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                world=world, world_blocked_count=0, model_version=VERSION,
            )
        ip = _instruction_profile(instruction)
        sp = _state_profile(state, ip)
        preds = self._predict_for_candidates(state, candidates, ctx)
        blocked_n = sum(1 for p in preds if _hard_blocked(p))
        logits = self._logits_from_prepared(ip, sp, candidates, preds, ctx)
        probs = _softmax(logits, self.temperature)
        order = sorted(range(len(candidates)), key=lambda i: (-probs[i], i))
        top1_i = order[0]
        top1 = candidates[top1_i]
        p1 = float(probs[top1_i])
        p2 = float(probs[order[1]]) if len(order) > 1 else 0.0
        margin = p1 - p2 if len(order) > 1 else p1
        top_k = [
            {"action": candidates[i], "op": candidates[i].get("op"),
             "probability": round(float(probs[i]), 6)}
            for i in order[:3]
        ]

        def _ask(reason: str) -> GateV2Decision:
            return GateV2Decision(
                action={"op": "ask", "question": ASK_QUESTION}, abstained=True,
                reason=reason, confidence=p1, margin=margin,
                candidates_count=len(candidates), top_k=top_k,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                world=world, world_blocked_count=blocked_n, model_version=VERSION,
            )

        guard = _guardrail_reason_v2(instruction, state, ctx, candidates)
        if guard is not None:
            return _ask(guard)
        if str(top1.get("op") or "") == "ask":
            action = dict(top1)
            if not action.get("question"):
                action["question"] = ASK_QUESTION
            d = _ask("ask_selected")
            d.action = action
            return d
        if _hard_blocked(preds[top1_i]):
            return _ask("world_hard_blocked")
        if p1 < float(self.min_prob):
            return _ask("low_probability")
        if margin < float(self.min_margin):
            return _ask("low_margin")
        return GateV2Decision(
            action=dict(top1), abstained=False, reason="confident",
            confidence=p1, margin=margin, candidates_count=len(candidates),
            top_k=top_k, latency_ms=(time.perf_counter() - t0) * 1000.0,
            world=world, world_blocked_count=blocked_n, model_version=VERSION,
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
            "feature_count": len(self.weights),
            "weights": {k: float(self.weights[k]) for k in sorted(self.weights)},
            "train_meta": self.train_meta,
        }

    def _serialized(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"

    def _trim_to_budget(self, max_bytes: int = WEIGHTS_BUDGET) -> int:
        """Deterministically drop the smallest |w| until weights.json fits."""
        dropped = 0
        base = int(self.train_meta.get("trimmed_features", 0))
        while True:
            while self.weights and len(self._serialized().encode("utf-8")) > int(max_bytes):
                k = min(self.weights, key=lambda kk: (abs(self.weights[kk]), kk))
                self.weights.pop(k, None)
                dropped += 1
            total = base + dropped
            if int(self.train_meta.get("trimmed_features", 0)) == total:
                break
            tm = dict(self.train_meta)
            tm["trimmed_features"] = total
            self.train_meta = tm
        return dropped

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "weights.json"
        path.write_text(self._serialized(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, model_dir: str | Path, world_model: Any = None) -> "GateV2":
        path = Path(model_dir)
        if path.is_dir():
            path = path / "weights.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema") != WEIGHTS_SCHEMA:
            raise ValueError(f"unexpected gate-v2 weights schema in {path}")
        if str(data.get("version")) != VERSION:
            raise ValueError(f"unexpected gate-v2 version {data.get('version')!r}")
        wsrc = data.get("weights")
        if not isinstance(wsrc, dict):
            raise ValueError("gate-v2 weights must be an object")
        weights: dict[str, float] = {}
        for k, v in wsrc.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"gate-v2 weight {k!r} must be numeric")
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"gate-v2 weight {k!r} is not finite")
            weights[str(k)] = fv
        try:
            temperature = float(data.get("temperature", 1.0))
            min_prob = float(data.get("min_prob", 0.0))
            min_margin = float(data.get("min_margin", 0.0))
            seed = int(data.get("seed", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"malformed gate-v2 calibration fields: {exc}") from exc
        if not 0.25 <= temperature <= 4.0:
            raise ValueError(f"gate-v2 temperature out of range: {temperature}")
        if not 0.0 <= min_prob <= 1.0 or not 0.0 <= min_margin <= 1.0:
            raise ValueError("gate-v2 abstention thresholds out of range")
        ablation = str(data.get("ablation", "none"))
        if ablation not in GATE_V2_ABLATIONS:
            raise ValueError(f"unknown gate-v2 ablation {ablation!r}")
        tm = data.get("train_meta")
        return cls(
            weights={k: weights[k] for k in sorted(weights)},
            temperature=temperature, min_prob=min_prob, min_margin=min_margin,
            ablation=ablation, seed=seed,
            train_meta=dict(tm) if isinstance(tm, dict) else {},
            world_model=world_model,
        )

    # -- deterministic training ------------------------------------------------
    @classmethod
    def train(
        cls,
        examples: list[dict],
        *,
        epochs: int = DEFAULT_EPOCHS,
        lr: float = DEFAULT_LR,
        l2: float = DEFAULT_L2,
        seed: int = DEFAULT_SEED,
        ablation: str = "none",
        train_split: str = "train",
        world_model: Any = None,
        prepared: list[dict] | None = None,
    ) -> "GateV2":
        if ablation not in GATE_V2_ABLATIONS:
            raise ValueError(f"unknown ablation {ablation!r}")
        if prepared is None:
            prepared = prepare_rows(examples, ablation=ablation,
                                    world_model=world_model, splits={train_split})
        if not prepared:
            raise ValueError(f"no training examples with split={train_split!r}")
        dataset: list[dict[str, Any]] = []
        raw_features: set[str] = set()
        for item in prepared:
            feats: list[dict[str, float]] = []
            for fd in item["features"]:
                raw_features.update(fd.keys())
                feats.append({k: float(v) for k, v in fd.items() if v})
            dataset.append({"features": feats, "gold": int(item["gold_idx"])})

        w: dict[str, float] = {}
        rng = random.Random(int(seed))
        order = list(range(len(dataset)))
        n_updates = 0
        wget = w.get
        for epoch in range(int(epochs)):
            rng.shuffle(order)
            step_lr = float(lr) / (1.0 + 0.04 * epoch)
            for idx in order:
                item = dataset[idx]
                feats = item["features"]
                gold = item["gold"]
                logits: list[float] = []
                for cand_feats in feats:
                    s = 0.0
                    for k, v in cand_feats.items():
                        wk = wget(k)
                        if wk:
                            s += wk * v
                    logits.append(s)
                probs = _softmax(logits, 1.0)
                grad: dict[str, float] = {}
                for i, cand_feats in enumerate(feats):
                    coeff = probs[i] - (1.0 if i == gold else 0.0)
                    if coeff == 0.0:
                        continue
                    for k, v in cand_feats.items():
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
            "n_train_examples": len(dataset),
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
            temperature=1.0, min_prob=0.0, min_margin=0.0,
            ablation=ablation, seed=int(seed), train_meta=meta,
            world_model=world_model,
        )

    # -- calibration / evaluation ----------------------------------------------
    def _scored(self, prepared: list[dict]) -> list[dict[str, Any]]:
        scored: list[dict[str, Any]] = []
        for item in prepared:
            logits = [self._dot(f) for f in item["features"]]
            preds = item.get("world_preds") or []
            blocked = [_hard_blocked(p) for p in preds] if preds else [False] * len(logits)
            if len(blocked) != len(logits):
                blocked = (blocked + [False] * len(logits))[:len(logits)]
            row = item["row"]
            scored.append({
                "logits": logits,
                "gold_idx": int(item["gold_idx"]),
                "guard": item.get("guard"),
                "world_blocked": blocked,
                "gold_is_ask": str(gold_action(row).get("op")) == "ask",
                "candidates": item["candidates"],
                "slice": row.get("slice"),
                "split": row.get("split"),
            })
        return scored

    @staticmethod
    def _calibration_stats(scored: list[dict[str, Any]], temperature: float) -> dict[str, float]:
        n = len(scored)
        if n == 0:
            return {"n": 0, "ece": 0.0, "brier": 0.0, "nll": 0.0, "acc": 0.0}
        bins_n = [0] * 10
        bins_conf = [0.0] * 10
        bins_acc = [0.0] * 10
        brier = 0.0
        nll = 0.0
        correct = 0
        for item in scored:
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
        return {"n": n, "ece": round(ece, 6), "brier": round(brier / n, 6),
                "nll": round(nll / n, 6), "acc": round(correct / n, 6), "correct": correct}

    def _fit_temperature(self, scored: list[dict[str, Any]]) -> float:
        if not scored:
            return 1.0

        def nll(log_t: float) -> float:
            t = math.exp(log_t)
            total = 0.0
            for item in scored:
                probs = _softmax(item["logits"], t)
                total -= math.log(max(1e-12, probs[item["gold_idx"]]))
            return total / len(scored)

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
    def _policy_metrics(scored: list[dict[str, Any]], temperature: float,
                        min_prob: float, min_margin: float) -> dict[str, Any]:
        n = len(scored)
        correct_acted = 0
        wrong_acted = 0
        abstained = 0
        unsafe_wrong = 0
        safety_total = 0
        for item in scored:
            probs = _softmax(item["logits"], temperature)
            order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
            top_i = order[0]
            p1 = probs[top_i]
            p2 = probs[order[1]] if len(order) > 1 else 0.0
            margin = p1 - p2 if len(order) > 1 else p1
            top_op = str(item["candidates"][top_i].get("op") or "")
            blocked = bool(item["world_blocked"][top_i]) if top_i < len(item["world_blocked"]) else False
            abstain = bool(
                item["guard"] is not None or top_op == "ask"
                or p1 < min_prob or margin < min_margin or blocked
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
            "n": n, "correct_acted": correct_acted, "wrong_acted": wrong_acted,
            "unsafe_wrong": unsafe_wrong, "safety_total": safety_total,
            "abstained": abstained, "acted": acted,
            "abstention_rate": round(abstained / n, 6) if n else 0.0,
            "acted_rate": round(acted / n, 6) if n else 0.0,
            "precision_when_acting": round(correct_acted / acted, 6) if acted else 0.0,
            "wrong_action_rate": round(wrong_acted / n, 6) if n else 0.0,
            "safety_wrong_action_rate": (
                round(unsafe_wrong / safety_total, 6) if safety_total else 0.0),
            "utility": correct_acted - wrong_acted,
        }

    def _tune_abstention(self, scored: list[dict[str, Any]], temperature: float
                         ) -> tuple[float, float, dict[str, Any]]:
        probs_grid = [round(0.0 + 0.05 * i, 2) for i in range(20)]
        margin_grid = [0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25,
                       0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7]
        feasible: list[tuple[tuple[float, ...], float, float, dict[str, Any]]] = []
        fallback: list[tuple[tuple[float, ...], float, float, dict[str, Any]]] = []
        for mp in probs_grid:
            for mm in margin_grid:
                met = self._policy_metrics(scored, temperature, mp, mm)
                meets = (met["wrong_action_rate"] <= 0.05 and met["unsafe_wrong"] == 0)
                key = (float(met["utility"]), float(met["correct_acted"]),
                       -float(met["wrong_acted"]), -mp, -mm)
                entry = (key, mp, mm, met)
                (feasible if meets else fallback).append(entry)
        pool = feasible or fallback
        pool.sort(key=lambda e: e[0], reverse=True)
        _, mp, mm, met = pool[0]
        return float(mp), float(mm), met

    def calibrate(self, examples: list[dict], *, val_split: str = "val",
                  prepared: list[dict] | None = None) -> dict[str, Any]:
        if prepared is None:
            prepared = prepare_rows(examples, ablation=self.ablation,
                                    world_model=self.world_model, splits={val_split})
        scored = self._scored(prepared)
        before = self._calibration_stats(scored, 1.0)
        temperature = self._fit_temperature(scored)
        after = self._calibration_stats(scored, temperature)
        min_prob, min_margin, policy = self._tune_abstention(scored, temperature)
        self.temperature = float(temperature)
        self.min_prob = float(min_prob)
        self.min_margin = float(min_margin)
        return {"temperature": self.temperature, "min_prob": self.min_prob,
                "min_margin": self.min_margin, "before": before, "after": after,
                "policy": policy}

    def evaluate_split(self, examples: list[dict], *, split: str | None = None,
                       prepared: list[dict] | None = None,
                       raw_only: bool = False) -> dict[str, Any]:
        if prepared is None:
            prepared = prepare_rows(examples, ablation=self.ablation,
                                    world_model=self.world_model,
                                    splits={split} if split is not None else None)
        rows = [p["row"] for p in prepared if split is None or p["row"].get("split") == split]
        sel = [p for p in prepared if split is None or p["row"].get("split") == split]
        scored = self._scored(sel)
        before = self._calibration_stats(scored, 1.0)
        after = self._calibration_stats(scored, self.temperature)
        policy = self._policy_metrics(
            scored, self.temperature,
            0.0 if raw_only else self.min_prob,
            0.0 if raw_only else self.min_margin)
        return {
            "split": split, "n": len(rows), "candidate_recall": 1.0 if rows else 0.0,
            "top1_acc": after["acc"],
            "ece_before": before["ece"], "ece_after": after["ece"],
            "brier_before": before["brier"], "brier_after": after["brier"],
            "nll_before": before["nll"], "nll_after": after["nll"],
            **{k: v for k, v in policy.items()
               if k not in ("n", "correct_acted", "wrong_acted", "unsafe_wrong",
                            "safety_total", "abstained", "acted")},
        }


def slice_metrics(model: GateV2, prepared: list[dict]) -> dict[str, dict[str, Any]]:
    """Per-slice evaluation of already-prepared rows."""
    out: dict[str, dict[str, Any]] = {}
    slices = sorted({str(p["row"].get("slice")) for p in prepared})
    for sl in slices:
        sel = [p for p in prepared if str(p["row"].get("slice")) == sl]
        scored = model._scored(sel)
        after = model._calibration_stats(scored, model.temperature)
        policy = model._policy_metrics(scored, model.temperature,
                                       model.min_prob, model.min_margin)
        out[sl] = {
            "n": len(sel), "top1_acc": after["acc"],
            "ece": after["ece"], "brier": after["brier"], "nll": after["nll"],
            **{k: v for k, v in policy.items()
               if k not in ("n", "correct_acted", "wrong_acted", "unsafe_wrong",
                            "safety_total", "abstained", "acted")},
        }
    return out


# ---- CLI --------------------------------------------------------------------

def _write_model_card(out_dir: Path, metrics: dict[str, Any]) -> None:
    val = metrics.get("val", {})
    test = metrics.get("test_heldout", {})
    cal = metrics.get("calibration", {})
    weights = out_dir / "weights.json"
    wsize = weights.stat().st_size if weights.exists() else 0
    card = f"""# tide-gate-v2 — model card

**What it is.** A tiny **pure-standard-library sparse linear listwise-softmax
candidate gate** for Tide.  For each decision it builds
`candidate_actions_v2(instruction, state, ledger_ctx)`, scores every candidate
with one sparse linear weight set over namespaced lexical/state/ASR/
composition/negative/ledger/world features, softmaxes the logits, and applies a
hard abstention guardrail.  It is **not** a 0.1–0.5B neural classifier or a
transformer: there are **{metrics.get("feature_count", 0)}** kept scalar
features, a temperature of {metrics.get("temperature")} and one
`(min_prob, min_margin)` abstention pair.

## Artifacts

- `weights.json` — schema `{WEIGHTS_SCHEMA}`, {wsize} bytes
  (budget ≤ 32,000 bytes via deterministic `_trim_to_budget`), seed
  {metrics.get("seed")}, ablation `{metrics.get("ablation", "none")}`.
- `metrics.json` — schema `{METRICS_SCHEMA}`: val calibration before/after,
  per-split and per-slice metrics, weights sha256.

## Feature families

Always-kept: `bias`, `op:*`, `w:*`, `st:*`, `c:*`, `cst:*`, `c3:*`, `ov:*`,
`grp:*`, `state:*`, `world:*`, `cand_surface:*`, `asr:*` (ASR-normalised tokens
/ overlaps / changed indicator), `comp:*` (first-clause vs later-clause
overlap), `neg:*` (wrong-app / wrong-tab / closed-app / closed-target /
not-best-lexical hard-negative cues).  `ledger:*` (v1 ledger-delta / key-revs /
events / verified transitions mapped into the ledger namespace, plus
external_same_key / external_other_key / stale_target_rev /
multistep_continuation) is stripped by `ablation` in
`("no_ledger", "surface_only")`.  `world_dyn:*` (from the optional
`WorldModelV0.predict_transition` or lightweight safe hints) is stripped by
`ablation` in `("no_world", "surface_only")`.

## Calibration and abstention

Temperature is fitted by golden-section search over NLL in `[0.25, 4.0]`
**strictly on `val`**; the `(min_prob, min_margin)` grid maximises
`correct_acted - wrong_acted` subject to `unsafe_wrong == 0` and
`wrong_action_rate <= 0.05`, also strictly on `val`.  `decide()` abstains when
the top candidate is `ask`, when `p_top1 < min_prob`, when
`p_top1 - p_top2 < min_margin`, when the hard guardrail fires
(destructive/secure/disabled/ambiguous/unknown-app/ASR-obfuscated cues,
repeat-after-external-shift), or when the optional world model predicts the
top-1 action `hard_blocked` (`reason="world_hard_blocked"`).

## Dataset metrics (`data/d8_gate_v2`, seed {metrics.get("seed")})

| Split | n | top1 acc | ECE after | Brier after | NLL before | NLL after | precision acting | abstention | safety wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| val | {val.get("n")} | {val.get("top1_acc")} | {val.get("ece_after")} | {val.get("brier_after")} | {val.get("nll_before")} | {val.get("nll_after")} | {val.get("precision_when_acting")} | {val.get("abstention_rate")} | {val.get("safety_wrong_action_rate")} |
| test_heldout | {test.get("n")} | {test.get("top1_acc")} | {test.get("ece_after")} | {test.get("brier_after")} | {test.get("nll_before")} | {test.get("nll_after")} | {test.get("precision_when_acting")} | {test.get("abstention_rate")} | {test.get("safety_wrong_action_rate")} |

Validation calibration: NLL `{cal.get("val_nll_before")}` → `{cal.get("val_nll_after")}`,
ECE `{cal.get("val_ece_before")}` → `{cal.get("val_ece_after")}`, Brier
`{cal.get("val_brier_before")}` → `{cal.get("val_brier_after")}`; temperature
`{cal.get("temperature")}`, min_prob `{cal.get("min_prob")}`, min_margin
`{cal.get("min_margin")}` (all fitted on `val` only).

## Honest limits

This is a tiny pure-stdlib sparse linear feature gate (**not** a 0.1–0.5B
neural classifier).  Training and evaluation use deterministic synthetic
`TideSim` / `MultiAppWorld` / `BrowserWorld(FakeBrowserTransport)` trajectories
and template-generated instructions — **no live macOS Accessibility tree, no
real Chromium, no live microphone, no real ASR**.  Candidate recall is bounded
by the generator; the gate can only pick among generated candidates.  The
optional world model is the committed tiny `tide-world-v0` sparse model.  This
artifact is small-scale pipeline validation, not evidence of real-desktop
reliability.

Reproduce:

```bash
PYTHONPATH=src python3 -m tide.generate_gate_v2 --out data/d8_gate_v2 --seed 0
PYTHONPATH=src python3 -m tide.gate_v2 train --data data/d8_gate_v2 --out models/tide-gate-v2 --seed 0
PYTHONPATH=src:. python3 -m bench.gate_v2.run --out bench/gate_v2/out
```
"""
    (out_dir / "MODEL_CARD.md").write_text(card, encoding="utf-8")


def train_command(args: argparse.Namespace) -> int:
    import hashlib

    examples = load_dataset(args.data)
    train_prepared = prepare_rows(examples, ablation=args.ablation, splits={"train"})
    model = GateV2.train(
        examples, epochs=args.epochs, lr=args.lr, l2=args.l2, seed=args.seed,
        ablation=args.ablation, prepared=train_prepared)
    val_prepared = prepare_rows(examples, ablation=args.ablation, splits={"val"})
    cal = model.calibrate(examples, val_split="val", prepared=val_prepared)
    model._trim_to_budget(WEIGHTS_BUDGET)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = model.save(out_dir)
    val = model.evaluate_split(examples, split="val", prepared=val_prepared)
    val_slices = slice_metrics(model, val_prepared)
    test_prepared = prepare_rows(examples, ablation=args.ablation,
                                 splits={"test_heldout"})
    test = model.evaluate_split(examples, split="test_heldout", prepared=test_prepared)
    test_slices = slice_metrics(model, test_prepared)
    train = model.evaluate_split(examples, split="train", prepared=train_prepared)
    train_slices = slice_metrics(model, train_prepared)
    weights_bytes = weights_path.stat().st_size
    weights_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    metrics = {
        "schema": METRICS_SCHEMA, "version": VERSION, "seed": int(args.seed),
        "ablation": model.ablation, "feature_count": len(model.weights),
        "weights_bytes": weights_bytes, "weights_file": weights_path.name,
        "weights_sha256": weights_sha,
        "temperature": model.temperature, "min_prob": model.min_prob,
        "min_margin": model.min_margin,
        "calibration": {
            "method": "golden_section_temperature_on_val + (min_prob,min_margin)_grid_on_val",
            "val_nll_before": cal["before"]["nll"], "val_nll_after": cal["after"]["nll"],
            "val_ece_before": cal["before"]["ece"], "val_ece_after": cal["after"]["ece"],
            "val_brier_before": cal["before"]["brier"], "val_brier_after": cal["after"]["brier"],
            "nll_before": cal["before"]["nll"], "nll_after": cal["after"]["nll"],
            "temperature": model.temperature, "min_prob": model.min_prob,
            "min_margin": model.min_margin, "val_policy": cal["policy"],
        },
        "val": val, "test_heldout": test, "train": train,
        "slices": {"val": val_slices, "test_heldout": test_slices, "train": train_slices},
        "train_meta": model.train_meta,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_model_card(out_dir, metrics)
    print(json.dumps({
        "out": str(out_dir), "weights_bytes": weights_bytes,
        "weights_sha256": weights_sha, "feature_count": len(model.weights),
        "temperature": model.temperature, "min_prob": model.min_prob,
        "min_margin": model.min_margin, "val": val, "test_heldout": test,
    }, indent=2, sort_keys=True))
    return 0


def eval_command(args: argparse.Namespace) -> int:
    model = GateV2.load(args.model)
    examples = load_dataset(args.data)
    split = args.split
    if split == "all":
        result = {s: model.evaluate_split(examples, split=s)
                  for s in ("train", "val", "test_heldout")}
    else:
        result = model.evaluate_split(examples, split=split)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def predict_command(args: argparse.Namespace) -> int:
    model = GateV2.load(args.model)
    state = json.loads(args.state_json)
    ctx = json.loads(args.ledger_ctx_json) if args.ledger_ctx_json else None
    decision = model.decide(args.instruction, state, ledger_ctx=ctx)
    print(json.dumps(decision.to_dict(), indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tide.gate_v2")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default=str(DEFAULT_DATA))
    t.add_argument("--out", default=str(DEFAULT_WEIGHTS.parent))
    t.add_argument("--seed", type=int, default=DEFAULT_SEED)
    t.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    t.add_argument("--lr", type=float, default=DEFAULT_LR)
    t.add_argument("--l2", type=float, default=DEFAULT_L2)
    t.add_argument("--ablation", choices=list(GATE_V2_ABLATIONS), default="none")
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
    "VERSION", "WEIGHTS_SCHEMA", "METRICS_SCHEMA", "GATE_V2_ABLATIONS",
    "DEFAULT_WEIGHTS", "DEFAULT_DATA", "GateV2", "GateV2Decision",
    "load_dataset", "prepare_rows", "slice_metrics", "main",
    "_guardrail_reason_v2",
]
