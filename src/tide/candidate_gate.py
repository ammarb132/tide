"""tide-gate-web-v0 — the first *candidate scoring* gate, on real Chromium states.

For every decision point we build a candidate list from the state
(`tide.candidates.candidate_actions`) and train a binary logistic scorer over
features of (instruction, state, candidate).  The argmax candidate is the
prediction.  This is the "gate" of the master plan, in its smallest form.

Evaluated leave-one-task-out over the 30 TideBench-Web tasks (45 steps).

    PYTHONPATH=src <python with numpy> -m tide.candidate_gate \
        --traces bench/web/out/traces.json --out models/tide-gate-web-v0
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

try:
    import numpy as np
except Exception as e:  # pragma: no cover
    np = None
    _NP_ERR = e

from .candidates import (
    candidate_actions,
    candidate_features,
    canonical_label,
)

VERSION = "tide-gate-web-v0"


@dataclass
class CandidateGate:
    vocab: list[str]
    W: object  # (V,) float32
    b: float
    meta: dict = field(default_factory=dict)

    def score(self, instruction: str, state: dict, candidate: dict) -> float:
        x = self._vec(instruction, state, candidate)
        return float(x @ self.W + self.b)

    def _vec(self, instruction, state, candidate):
        if np is None:
            raise RuntimeError(f"numpy is required for candidate gate: {_NP_ERR}")
        vi = self.meta.get("vocab_index") or {w: i for i, w in enumerate(self.vocab)}
        x = np.zeros(len(self.vocab), dtype=np.float32)
        for tok in candidate_features(instruction, state, candidate):
            i = vi.get(tok)
            if i is not None:
                x[i] = 1.0
        return x

    def predict(self, instruction: str, state: dict) -> dict:
        cs = candidate_actions(instruction, state)
        if not cs:
            return {"op": "ask", "question": "ask"}
        best_i, best_s = 0, -1e9
        for i, c in enumerate(cs):
            s = self.score(instruction, state, c)
            if s > best_s:
                best_i, best_s = i, s
        return cs[best_i]

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / "weights.npz",
            W=self.W, b=np.array([self.b], dtype=np.float32),
            vocab=np.array(self.vocab), meta=np.array(json.dumps(self.meta)),
        )
        return out

    @classmethod
    def load(cls, out_dir: str | Path) -> "CandidateGate":
        d = np.load(Path(out_dir) / "weights.npz", allow_pickle=False)
        return cls(vocab=list(map(str, d["vocab"])), W=d["W"], b=float(d["b"][0]),
                   meta=json.loads(str(d["meta"])))


def examples_from_traces(traces: list[dict]) -> list[dict]:
    """Flatten Web traces into (instruction, state, action, task_id) examples."""
    out = []
    for t in traces:
        for i, s in enumerate(t.get("steps", [])):
            if "state" not in s:
                continue
            out.append({
                "task_id": t["task_id"],
                "step": i,
                "instruction": t["instruction"],
                "state": s["state"],
                "action": s["action"],
            })
    return out


def _instances(examples: list[dict], vocab: dict | None = None):
    """Return feature rows + labels; optionally reuse a fixed vocab."""
    rows, ys = [], []
    for e in examples:
        cs = candidate_actions(e["instruction"], e["state"])
        gold = canonical_label(e["action"])
        for c in cs:
            rows.append(candidate_features(e["instruction"], e["state"], c))
            ys.append(1.0 if canonical_label(c) == gold else 0.0)
    if vocab is None:
        vocab = {w: i for i, w in enumerate(sorted({w for r in rows for w in r}))}
    X = np.zeros((len(rows), len(vocab)), dtype=np.float32)
    for i, r in enumerate(rows):
        for w in r:
            j = vocab.get(w)
            if j is not None:
                X[i, j] = 1.0
    return X, np.array(ys, dtype=np.float32), vocab


def _fit(examples: list[dict], *, epochs: int = 1500, lr: float = 0.3, seed: int = 0):
    X, y, vocab = _instances(examples)
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, len(vocab)).astype(np.float32)
    b = np.zeros(1, dtype=np.float32)
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-(X @ W + b[0])))
        g = (p - y) / len(y)
        W -= lr * (X.T @ g)
        b[0] -= lr * float(g.sum())
    gate = CandidateGate(vocab=sorted(vocab, key=vocab.get), W=W, b=float(b[0]),
                         meta={"version": VERSION, "n_train": rows_n(examples), "seed": seed,
                               "vocab_index": vocab})
    return gate


def rows_n(examples):
    """Number of candidate instances for these examples."""
    return sum(len(candidate_actions(e["instruction"], e["state"])) for e in examples)


def _coverage(examples: list[dict]) -> dict:
    hit = 0
    for e in examples:
        gold = canonical_label(e["action"])
        if any(canonical_label(c) == gold for c in candidate_actions(e["instruction"], e["state"])):
            hit += 1
    return {"steps": len(examples), "gold_in_candidates": hit,
            "pct": round(100.0 * hit / len(examples), 1) if examples else 0.0}


def _score_gate(gate: CandidateGate, examples: list[dict]) -> dict:
    good = 0
    per_task: dict[str, list[bool]] = {}
    for e in examples:
        pred = gate.predict(e["instruction"], e["state"])
        ok = canonical_label(pred) == canonical_label(e["action"])
        good += int(ok)
        per_task.setdefault(e["task_id"], []).append(ok)
    return {
        "steps": len(examples),
        "correct": good,
        "step_acc": round(good / len(examples), 4) if examples else 0.0,
        "tasks_fully_correct": sum(1 for v in per_task.values() if all(v)),
        "tasks": len(per_task),
    }


def leave_one_task_out(examples: list[dict]) -> dict:
    """Train on 29 tasks, test the held-out task.  30 fits; deterministic."""
    ids = sorted({e["task_id"] for e in examples})
    all_ok = 0
    all_n = 0
    task_ok = 0
    per: dict[str, dict] = {}
    for hold in ids:
        tr = [e for e in examples if e["task_id"] != hold]
        te = [e for e in examples if e["task_id"] == hold]
        gate = _fit(tr)
        m = _score_gate(gate, te)
        per[hold] = m
        all_ok += m["correct"]
        all_n += m["steps"]
        task_ok += int(m["correct"] == m["steps"])
    return {
        "folds": len(ids),
        "steps": all_n,
        "correct": all_ok,
        "step_acc": round(all_ok / all_n, 4) if all_n else 0.0,
        "tasks_fully_correct": task_ok,
        "tasks": len(ids),
        "per_task": per,
    }


def naive_baselines(examples: list[dict]) -> dict:
    """Two no-learning baselines over the same candidate sets."""
    from .candidates import words

    max_ov = 0
    first = 0
    for e in examples:
        cs = candidate_actions(e["instruction"], e["state"])
        it = set(words(e["instruction"]))
        best_i, best_s = 0, -1
        for i, c in enumerate(cs):
            ct = set(words(json.dumps(c)))
            s = len(it & ct)
            if s > best_s:
                best_s, best_i = s, i
        max_ov += int(canonical_label(cs[best_i]) == canonical_label(e["action"]))
        first += int(canonical_label(cs[0]) == canonical_label(e["action"]))
    n = len(examples)
    return {
        "max_word_overlap": {"correct": max_ov, "step_acc": round(max_ov / n, 4) if n else 0.0},
        "first_candidate": {"correct": first, "step_acc": round(first / n, 4) if n else 0.0},
        "mean_candidates": round(sum(len(candidate_actions(e["instruction"], e["state"])) for e in examples) / n, 2) if n else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="tide.candidate_gate")
    p.add_argument("--traces", default="bench/web/out/traces.json")
    p.add_argument("--out", default="models/tide-gate-web-v0")
    p.add_argument("--epochs", type=int, default=1500)
    a = p.parse_args(argv)

    payload = json.loads(Path(a.traces).read_text())
    traces = payload.get("traces", payload if isinstance(payload, list) else [])
    examples = examples_from_traces(traces)
    cov = _coverage(examples)
    loo = leave_one_task_out(examples)
    base = naive_baselines(examples)

    final = _fit(examples, epochs=a.epochs)
    final.save(a.out)

    m = {
        "model": VERSION,
        "source": a.traces,
        "n_examples": len(examples),
        "n_tasks": len({e["task_id"] for e in examples}),
        "candidate_coverage": cov,
        "leave_one_task_out": loo,
        "baselines": base,
        "final_model_trained_on": "all examples (LOO is the honest estimate)",
    }
    (Path(a.out) / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps({k: m[k] for k in ("n_examples", "n_tasks", "candidate_coverage",
                                          "baselines")}, indent=2))
    print("LOO:", {k: loo[k] for k in ("steps", "correct", "step_acc", "tasks_fully_correct", "tasks")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
