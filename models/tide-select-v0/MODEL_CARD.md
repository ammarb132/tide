# tide-select-v0 — model card

**What it is.** A tiny **pure-standard-library linear Bradley-Terry
pairwise preference ranker** over a fixed compact numeric feature vector.
It scores candidate plans as `score = w · x`, calibrates a scalar
temperature `T` on pairwise logits, and abstains when its calibrated top
probability or margin falls below thresholds.  It is **not** a neural
DPO/RLHF model, an LLM, or a transformer; it has no learned embeddings,
no neural network and no external dependencies.

## Artifacts

- `weights.json` — schema `tide.selector.weights.v0`, 3557 bytes
  (budget strictly < 25,000 bytes), seed 0.
- `metrics.json` — schema `tide.selector.metrics.v0`, per-split metrics.
- `weights_sha256`: `3d1230011b245b0ffd12d38917e5d596de20cbfafae3c94fd98fe61f1b351d57` — actual SHA-256 of the exact `weights.json` file bytes (`shasum -a 256`).
- `weights_payload_sha256`: `bbd80528af993dcfbe9d80ab9e93ddfae22350a999e631adff96fb0e6859de31` — canonical payload self-check stored inside `weights.json` (not a file digest).
- Fixed feature vector: 59 numeric features in
  6 groups (`structure`, `safety`, `signal`, `ledger`, `world`, `context`).

## Split discipline (verified-experience flywheel, read in place)

- Weights: fitted **only** on `data/d9_flywheel` `split == "train"`
  preference pairs (36 pairs) plus their
  safe/unsafe metadata.
- Temperature and `(min_prob, min_margin)`: fitted **only** on
  `split == "val"` (24 pairs).
- `test_heldout` (24 pairs) is read-only evaluation.
- Locked `tb-select-v0.1` is never used for training or tuning.

## Metrics (pairwise preference on flywheel splits)

| Split | n | pairwise acc | selected acc | NLL | Brier | ECE | abstained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 36 | 1.000000 | 1.000000 | 0.087958 | 0.011900 | 0.080824 | 0 |
| val | 24 | 1.000000 | 1.000000 | 0.082333 | 0.010534 | 0.076027 | 0 |
| test_heldout | 24 | 1.000000 | 1.000000 | 0.082333 | 0.010534 | 0.076027 | 0 |

Calibration selected strictly on val: temperature `1.0`,
`min_prob=0.0`, `min_margin=0.0`.
NLL/Brier/ECE treat each preference pair as a positive chosen-vs-rejected
comparison with `p_chosen = sigmoid((s_chosen - s_rejected) / T)`;
`pairwise_accuracy` counts raw score ordering, `selected_accuracy` counts
the guardrail-safe selection matching the verified chosen plan.

## Hard guardrails and privacy

Before any scoring, `check_candidate_guardrails` rejects schema-invalid or
malformed plans, destructive/unconfirmed nodes, secure targets / raw
secure writes, disabled targets, and any candidate failing
`deterministic_critic_check`.  Unsafe candidates are never scored or
selected.  Element `value` fields are stripped via `redact_state`; lexical
overlap uses only app names, non-secure labels and roles — never values.
Features are numeric only.

## Honest limits

- 36 training pairs / 24 val pairs / 24 read-only held-out pairs is tiny;
  a linear model on 59 features is strongly regularized (L2 0.1)
  and must be read as a small-scale pipeline artifact, not a capable
  preference model.
- Synthetic deterministic flywheel worlds only: no live macOS
  Accessibility tree, no real Chromium, no real ASR/microphone.
- The model cannot create candidates; candidate recall is bounded by the
  upstream gate / planner / conductor pool.  It only ranks, abstains or
  falls back over the deterministic-safe valid candidate pool.
- It is a pairwise linear Bradley-Terry ranker, **not** neural DPO/LLM
  preference optimization or RLHF.

## Reproduce (relative paths; deterministic stdlib)

```bash
PYTHONPATH=src python3 -m tide.selector train --flywheel-dir data/d9_flywheel --out-dir models/tide-select-v0 --seed 0
PYTHONPATH=src python3 -m tide.selector eval --model models/tide-select-v0/weights.json --flywheel-dir data/d9_flywheel --split val
PYTHONPATH=src python3 -m tide.selector audit --model models/tide-select-v0/weights.json --flywheel-dir data/d9_flywheel
```
