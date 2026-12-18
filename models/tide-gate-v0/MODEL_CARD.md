# tide-gate-v0 — model card

**A first learned baseline: state-aware bag-of-words softmax gate.**
Not a language model and not a benchmark result — a pipeline smoke-test showing the one
thing the design bets on: **the same instruction is a different action in a different state**.

| | |
|---|---|
| Name | `tide-gate-v0` |
| Version | 0.0.1 |
| Artifact | `weights.npz` (10.7 KB) + `metrics.json` |
| Architecture | linear softmax over bag-of-words feature tokens (97-dim vocab → 23 labels) |
| Params | 97 × 23 weights + 23 biases = 2,254 numbers |
| Inputs | instruction tokens + state-context tokens: `app__*`, `url__*`, `focus__*`, `last__*`, `eid__*`, `elabel__*` |
| Output | one of the 23 action JSON strings that occur in the train split of `tide-d0` |
| Data | `tide-d0` train split: 80 examples / 54 tasks (seed 0) |
| Licence | Apache-2.0 (same as the repo) |
| Training | numpy full-batch gradient descent, 3000 epochs, lr 0.4, l2 1e-3, seed 0 |

## Metrics (tide-d0 validation split — 22 examples / 14 tasks)

| | accuracy |
|---|---|
| train (80 examples) | 80 / 80 (100%) |
| **val (22 examples)** | **21 / 22 (95.45%)** |
| ablation: instruction-only, same model/hyperparams | 10 / 22 (45.45%) |
| closed-loop val tasks (gate acts, state updates each step) | **14 / 14 tasks succeeded** (100%) |

The gap between 45% and 95% is the state context. That is the thesis on one line.
(The one val error is the one action label that never appears in train — a 23-way label space
can't predict an unseen action. The closed loop still passes that task because any scroll
amount satisfies its success predicate.)

## How to reproduce

```bash
cd ~/Developer/projects/tide
PYTHONPATH=src ~/'Library/Application Support/Ghosthand/.venv/bin/python' -m tide.gate train \
  --examples data/d0/examples.jsonl --tasks data/d0/tasks.jsonl --out models/tide-gate-v0
```

Requires numpy (in the Ghosthand venv; add `numpy` to your own). Deterministic: seed 0.
`metrics.json` has the full train/val/ablation/closed-loop numbers.

## Honest limits — read before citing

- **Not a benchmark score.** Tide-d0 is a 68-task template set over TideSim, not a real desktop.
  None of this is evidence about real voice, real apps, or TideBench-Web.
- **Not a language model. No tokenizer, no embeddings, no generalisation.** It is a linear
  classifier on bag-of-words; it only knows the 23 actions and 97 tokens it saw.
- **Template overlap between train and val.** Val is split by task, but instructions share
  templates. Fix (next): allow `type` text extraction, unseen label handling, and a locked
  suite with disjoint phrasings.
- **The closed-loop 14/14 is tiny** (14 tasks, 21 steps) and cannot survive a real benchmark.
- `tide-gate` in the plan means something bigger: a candidate scorer over live candidates.
  This is the smallest possible version of that idea.

## What it does establish

- The pipeline works end to end: dataset → features → train → save → load → closed-loop eval.
- State-aware features matter: 45% → 95% on the same data.
- The artifact is genuinely tiny (11 KB) and local.

## Next

- Candidate generation from the live state (not a fixed label space).
- ASR-noise + paraphrase augmentation for held-out phrasing.
- Compare against the D0 scripted/zero baselines and a prompt-only baseline on TideBench-Web.
