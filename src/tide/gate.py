"""tide-gate v0 — the first *learned* Tide model.

A tiny state-aware softmax gate over the D0 action vocabulary.  It is a
bag-of-words logistic classifier: instruction words + state context tokens
(app, URL tail, focused id, last op, element ids, element labels) -> one of
the 24 action strings seen in D0.

This is a baseline / pipeline smoke-test, not a claim.  It demonstrates the
one thing that matters: the same instructions are different actions depending
on state, and a state-aware model can tell them apart.

    PYTHONPATH=src <python with numpy> -m tide.gate train \
        --examples data/d0/examples.jsonl --tasks data/d0/tasks.jsonl \
        --out models/tide-gate-v0
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:
    import numpy as np
except Exception as e:  # pragma: no cover
    np = None
    _NP_ERR = e

TOKEN_RE = re.compile(r"[a-z0-9']+")
VERSION = "tide-gate-v0"


def _slug(s: str) -> str:
    return re.sub(r"\W+", "_", s.lower())[:60]


def feature_tokens(instruction: str, state: dict) -> list[str]:
    """Deterministic bag-of-words features.  Uses only what a policy sees."""
    t = TOKEN_RE.findall((instruction or "").lower())
    t.append("app__" + str(state.get("app") or ""))
    url = state.get("url") or ""
    t.append("url__" + _slug(url.split("#")[-1].split("?")[0] or "none"))
    t.append("focus__" + str(state.get("focused_id")))
    hist = state.get("history") or []
    if hist:
        t.append("last__" + str(hist[-1].get("op") or ""))
    for el in state.get("elements", []):
        t.append("eid__" + str(el.get("id", "")).replace(" ", "_"))
        t.append("elabel__" + _slug(el.get("label") or ""))
    return t


def instruction_only_tokens(instruction: str, state: dict) -> list[str]:
    """Ablation: the same classifier without ANY state context."""
    return TOKEN_RE.findall((instruction or "").lower())


def action_label(action: dict) -> str:
    return json.dumps(action, sort_keys=True, separators=(",", ":"))


def label_action(label: str) -> dict:
    return json.loads(label)


@dataclass
class Gate:
    vocab: list[str]
    labels: list[str]
    W: object  # numpy array (V, L)
    b: object  # numpy array (L,)
    meta: dict = field(default_factory=dict)

    def scores(self, instruction: str, state: dict):
        if np is None:
            raise RuntimeError(f"numpy is required for tide-gate: {_NP_ERR}")
        v = dict(self.meta.get("vocab_index") or {w: i for i, w in enumerate(self.vocab)})
        x = np.zeros(len(self.vocab), dtype=np.float32)
        for tok in feature_tokens(instruction, state):
            i = v.get(tok)
            if i is not None:
                x[i] = 1.0
        return x @ self.W + self.b

    def predict(self, instruction: str, state: dict) -> str:
        return self.labels[int(self.scores(instruction, state).argmax())]

    def to_arrays(self):
        return {"W": np.asarray(self.W), "b": np.asarray(self.b),
                "vocab": np.array(self.vocab), "labels": np.array(self.labels),
                "meta": np.array(json.dumps(self.meta))}


def _example_xy(examples: list[dict], feature_fn=feature_tokens):
    """Vectorise examples; also return vocab/labels."""
    vocab = sorted({tok for e in examples for tok in feature_fn(e["instruction"], e["state"])})
    labels = sorted({action_label(e["action"]) for e in examples})
    vi = {w: i for i, w in enumerate(vocab)}
    li = {l: i for i, l in enumerate(labels)}
    X = np.zeros((len(examples), len(vocab)), dtype=np.float32)
    y = np.zeros(len(examples), dtype=np.int64)
    for i, e in enumerate(examples):
        for tok in feature_fn(e["instruction"], e["state"]):
            X[i, vi[tok]] = 1.0
        y[i] = li[action_label(e["action"])]
    return X, y, vocab, labels


def train(examples: list[dict], *, epochs: int = 3000, lr: float = 0.4,
          l2: float = 1e-3, seed: int = 0, feature_fn=feature_tokens) -> Gate:
    if np is None:
        raise RuntimeError(f"numpy is required for tide-gate: {_NP_ERR}")
    X, y, vocab, labels = _example_xy(examples, feature_fn)
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (len(vocab), len(labels))).astype(np.float32)
    b = np.zeros(len(labels), dtype=np.float32)
    n = len(examples)
    for _ in range(epochs):
        z = X @ W + b
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        p[np.arange(n), y] -= 1.0
        W -= lr * (X.T @ p / n + l2 * W)
        b -= lr * p.mean(axis=0)
    return Gate(vocab=vocab, labels=labels, W=W, b=b,
                meta={"version": VERSION, "n_train": n, "seed": seed})


def accuracy(gate: Gate, examples: list[dict]) -> dict:
    if not examples:
        return {"n": 0, "correct": 0, "acc": 0.0}
    ok = sum(1 for e in examples if gate.predict(e["instruction"], e["state"]) == action_label(e["action"]))
    return {"n": len(examples), "correct": ok, "acc": round(ok / len(examples), 4)}


def save(gate: Gate, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if np is None:
        raise RuntimeError(f"numpy is required: {_NP_ERR}")
    np.savez_compressed(out / "weights.npz", W=gate.W, b=gate.b,
                        vocab=np.array(gate.vocab), labels=np.array(gate.labels),
                        meta=np.array(json.dumps(gate.meta)))
    return out


def load(out_dir: str | Path) -> Gate:
    d = np.load(Path(out_dir) / "weights.npz", allow_pickle=False)
    return Gate(vocab=list(map(str, d["vocab"])), labels=list(map(str, d["labels"])),
                W=d["W"], b=d["b"], meta=json.loads(str(d["meta"])))


def closed_loop(tasks: list[dict], gate: Gate) -> list[dict]:
    """Run the gate as a policy for a whole task (state updates between steps)."""
    from .tasks import goal_ok
    from .sim import TideSim

    rows = []
    for t in tasks:
        sim = TideSim(t.get("start") or {})
        steps = 0
        for _ in range(int(t.get("max_steps", 6))):
            state = sim.snapshot().to_dict()
            label = gate.predict(t["instruction"], state)
            action = label_action(label)
            out = sim.step(action)
            steps += 1
            if action.get("op") in ("done", "ask") or not out.ok:
                break
            if goal_ok(t["success"], sim.goal_view()):
                break
        ok = goal_ok(t["success"], sim.goal_view())
        rows.append({"task_id": t["id"], "success": bool(ok), "steps": steps})
    n = len(rows)
    return {"n": n, "success": sum(r["success"] for r in rows),
            "success_pct": round(100 * sum(r["success"] for r in rows) / n, 1) if n else 0.0,
            "rows": rows}


def _split(examples, split):
    return [e for e in examples if e.get("split") == split]


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="tide.gate")
    p.add_argument("command", choices=["train", "eval"])
    p.add_argument("--examples", default="data/d0/examples.jsonl")
    p.add_argument("--tasks", default="data/d0/tasks.jsonl")
    p.add_argument("--out", default="models/tide-gate-v0")
    p.add_argument("--epochs", type=int, default=3000)
    a = p.parse_args(argv)

    examples = [json.loads(l) for l in Path(a.examples).read_text().splitlines() if l.strip()]
    tasks = [json.loads(l) for l in Path(a.tasks).read_text().splitlines() if l.strip()]

    if a.command == "train":
        gate = train(_split(examples, "train"), epochs=a.epochs)
        save(gate, a.out)
        tr_ex = _split(examples, "train")
        va_ex = _split(examples, "val")
        ablation = train(tr_ex, epochs=a.epochs, feature_fn=instruction_only_tokens)
        metrics = {
            "model": VERSION,
            "features": "instruction tokens + state context tokens",
            "train": accuracy(gate, tr_ex),
            "val": accuracy(gate, va_ex),
            "val_closed_loop": closed_loop([t for t in tasks if t.get("split") == "val"], gate),
            "ablation_instruction_only": {
                "train": accuracy(ablation, tr_ex),
                "val": accuracy(ablation, va_ex),
            },
        }
        (Path(a.out) / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics, indent=2)[:1600])
        return 0

    gate = load(a.out)
    print(json.dumps(accuracy(gate, examples), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
