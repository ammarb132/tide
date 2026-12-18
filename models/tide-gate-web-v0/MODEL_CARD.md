# tide-gate-web-v0 — model card

**The first candidate-scoring gate, trained and evaluated on real Chromium state snapshots.**
This is the "gate" from the master plan in its smallest useful form: a candidate list is generated
from the state, and a logistic scorer ranks it.

| | |
|---|---|
| Name | `tide-gate-web-v0` |
| Version | 0.0.1 |
| Artifact | `weights.npz` (3.7 KB), `metrics.json` |
| Model | binary logistic scorer over sparse binary features; argmax candidate |
| Data | TideBench-Web v0.1 traces: 30 tasks, **45 decision steps** (states from real headless Chromium DOM) |
| Candidate generation | `tide.candidates.candidate_actions` — clicks on visible elements, type text extracted from the instruction, press Enter, scroll down (3/30), ask, done |
| Coverage | **45 / 45 steps** have the gold action in the candidate set (mean **14.49** candidates per step) |
| Licence | Apache-2.0 |

## Results — leave-one-task-out (train 29 tasks → test the held-out task; 30 fits)

| metric | value |
|---|---|
| step accuracy | **27 / 45 = 60.0%** |
| tasks fully correct | **16 / 30** |
| baseline: max word-overlap candidate | 13 / 45 = 28.9% |
| baseline: first candidate | 7 / 45 = 15.6% |
| prompt-only: Liquid d1-2B MLX 4-bit (choice API, same candidates) | 26 / 45 = 57.8% (14/30 tasks) |

The LOO number is the honest estimate: every test task was unseen during that fit.
The published `weights.npz` is then retrained on all 45 examples for use.

## Features

Per candidate: binary token features from instruction words (`w_*`), candidate/element-label words
(`c_*`), overlapping words (`ov_*`), one-hot `op_*`, `is_focused`, `has_overlap`, and the state URL /
focused id (constant per step). Sparse, interpretable, tiny.

## Reproduce

```bash
cd ~/Developer/projects/tide
PYTHONPATH=src ~/'Library/Application Support/Ghosthand/.venv/bin/python' -m tide.candidate_gate \
  --traces bench/web/out/traces.json --out models/tide-gate-web-v0
```

(needs numpy; deterministic, seed 0)

## Honest limits

- **45 steps, 30 template-ish tasks.** The LOO split is by task, but the wording comes from one
  generated template family; it is not a test of natural language.
- **Candidate recall is the ceiling.** We measured 45/45 *here* because the candidate generator was
  hand-built around these instructions (e.g. text extraction regex). On unseen requests it can
  miss the gold action — every gate number must be read with `coverage` beside it.
- The d1-2B prompt-only baseline (57.8%) is essentially tied with this gate's LOO (60.0%) — a strong reminder that 45 steps is tiny and the gate is v0. See `bench/web/out/d1-baseline.json`.
- **Not the same suite as D0's `tide-gate-v0`** — 60% here and 95.45% there are not comparable.
- The 30 scripted traces are demo plans; the model sees the recorded pre-action state only.

## What it establishes

1. A candidate-scoring gate works at all on **real Chromium states** (not just TideSim).
2. Better than the naive overlap heuristic (60% vs 29%) with a 3.7 KB model.
3. It sets the next target: raise candidate recall, then accuracy, then measure a prompt-only
   baseline against it on the same locked suite.

## Next

- Prompt-only baseline (API/local LLM) on the same 45 steps.
- Candidate recall under paraphrase / unseen instructions; less hand-tuned candidate generation.
- More tasks, testing split locked; then `tide-gate-web-v1` features + a learned candidate ranker.
