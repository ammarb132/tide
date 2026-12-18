# tide-plan-v0 — model card

**What it is.** A tiny learned structured planner for the Tide `tide.plan.v0` action-DAG
protocol.  It is *not* an LLM and it is *not* a hardcoded task lookup.

## Architecture (stdlib only, deterministic)

1. **Multi-label logistic regression** (one binary head per sub-goal label) trained with
   SGD on `data/d1_dag/examples.jsonl` **train split only** — 144 train /
   36 val examples.  Feature templates: word unigrams, bigrams,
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

- `d1_dag` held-out val: **DAG validity 100.0%**, closed-loop
  verified success **34/36 =
  94.44%**, mean inference
  2.355 ms, mean 6.89 nodes,
  mean DAG width 2.28.
- `d1_dag` train: 100.0% closed-loop success,
  100.0% valid.
- **Zero-shot `tb-parallel-v0.1`** (locked; never used for fitting):
  success **20/20 =
  100.0%**, DAG validity 100.0%,
  wrong-action 0.0%, inference p50/p90
  4.239/8.781 ms,
  measured wall speedup vs serial-heuristic **2.146×**
  and vs scripted-serial **2.007×**.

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
PYTHONPATH=src python3 -m tide.planner train --examples data/d1_dag/examples.jsonl \
    --tasks data/d1_dag/tasks.jsonl --out models/tide-plan-v0
make bench-parallel
```
