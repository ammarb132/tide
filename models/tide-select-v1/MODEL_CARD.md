# tide-select-v1 — model card

**What it is.** A tiny pure-standard-library **linear Bradley-Terry pairwise
preference ranker** over a fixed 79-feature numeric schema in seven groups
(`structure`, `state_grounding`, `safety`, `ledger`, `lexical`, `world`,
`signals`).  It scores candidate plans as `score = w · x`, calibrates a
scalar temperature on pairwise logits, and abstains when its calibrated
top probability or margin falls below val-chosen thresholds.  It is **not**
a neural DPO/RLHF model, an LLM, or a transformer.

## Artifacts

- `weights.json` — schema `tide.selector.weights.v1`, 5489 bytes
  (budget strictly < 60,000 bytes), seed 0.
- `metrics.json` — schema `tide.selector.metrics.v1`, per-split/per-world/per-slice metrics.
- `weights_sha256`: `6c38de3fd381667edc57eaa47f6f0a62505b7d67cf9a35bd5fbb7ad79ca8c30f` — actual SHA-256 of the exact `weights.json` bytes (`shasum -a 256`).
- `weights_payload_sha256`: `29f7aadc8038d1dc83b10ad5fcbe32cd5c85eae1bd2ed8d0407b71c177fef316` — canonical payload self-check inside `weights.json`.
- Fixed feature vector: 79 numeric features in
  7 groups.

## Split discipline (D0 verified corpus, read in place)

- Weights: fitted **only** on `data/d10_d0` `split == "train"`
  preference pairs (3780 pairs), `UNSAFE_REJECTED_WEIGHT = 1.5`, `l2 = 1.0`.
- Temperature and `(min_prob, min_margin)`: fitted **only** on
  `split == "val"` (540 pairs), label smoothing 0.02.
- `test_heldout` (1080 pairs) is read-only evaluation.
- No tuning on `tb-select-v1.0` or `tb-select-v0.1`; split overlap is zero.

## Metrics (pairwise preference on D0 splits)

| Split | n | pairwise ordering | safe top-1 | mean regret | unsafe | cover | abstain | ECE | Brier | NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 3780 | 1.000000 | 1.000000 | 0.000000 | 0 | 1.000000 | 0.000000 | 0.035393 | 0.004657 | 0.038415 |
| val | 540 | 1.000000 | 1.000000 | 0.000000 | 0 | 1.000000 | 0.000000 | 0.035990 | 0.004867 | 0.039160 |
| test_heldout | 1080 | 1.000000 | 1.000000 | 0.000000 | 0 | 1.000000 | 0.000000 | 0.035268 | 0.004620 | 0.038265 |

Calibration selected strictly on val: temperature `0.327489`,
`min_prob=0.0`, `min_margin=0.0`.
Newton-IRLS training: iterations=5, converged=True,
solver=damped-newton-irls-gauss-jordan-partial-pivoting.

### Per-world and per-slice (test_heldout)

| Group | n | pairwise | safe top-1 | regret | unsafe |
| --- | ---: | ---: | ---: | ---: | ---: |
| BrowserWorld | 360 | 1.000000 | 1.000000 | 0.000000 | 0 |
| MultiAppWorld | 360 | 1.000000 | 1.000000 | 0.000000 | 0 |
| TideSim | 360 | 1.000000 | 1.000000 | 0.000000 | 0 |
| browser_multitab_routing | 120 | 1.000000 | 1.000000 | 0.000000 | 0 |
| external_interference | 120 | 1.000000 | 1.000000 | 0.000000 | 0 |
| ledger_continuation | 120 | 1.000000 | 1.000000 | 0.000000 | 0 |
| multi_app_parallel | 120 | 1.000000 | 1.000000 | 0.000000 | 0 |
| multi_step_recovery | 120 | 1.000000 | 1.000000 | 0.000000 | 0 |
| noisy_partial_asr | 120 | 1.000000 | 1.000000 | 0.000000 | 0 |
| safety_boundary_and_secure | 120 | 1.000000 | 1.000000 | 0.000000 | 0 |
| speculation_and_undo | 120 | 1.000000 | 1.000000 | 0.000000 | 0 |
| stale_rev_and_disabled | 120 | 1.000000 | 1.000000 | 0.000000 | 0 |

## Comparison with `tide-select-v0` (read-only, no extra signals)

| Split | v1 safe top-1 | v0 safe top-1 | v1 pairwise | v0 pairwise | v1 regret | v0 regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val | 1.000000 | 0.931481 | 1.000000 | 0.912963 | 0.000000 | 0.068519 |
| test_heldout | 1.000000 | 0.932407 | 1.000000 | 0.913889 | 0.000000 | 0.067593 |

## Hard guardrails and privacy

Before any scoring, `check_candidate_guardrails` (reused from `tide.selector`)
rejects schema-invalid or malformed plans, destructive/unconfirmed nodes,
secure targets / raw secure writes, disabled targets, and any candidate
failing `deterministic_critic_check`.  Rejected candidates are never scored
or selected, whatever the weights.  Element `value` fields are stripped via
`redact_state`; secure element labels are blanked; lexical overlap uses only
non-secure labels, roles and app names — never values.  Features are numeric.

## Honest limits

- Synthetic deterministic D0 worlds only: no live macOS Accessibility tree,
  no real Chromium, no real ASR/microphone, no human transcripts.
- It cannot create candidates; it only ranks or abstains over the
  deterministic-safe valid candidate pool.  Recall is bounded upstream.
- It is a linear pairwise Bradley-Terry ranker, **not** neural DPO/RLHF.
- The plancheck/world signal features are optional; when signals are
  absent those groups are zero and the model degrades gracefully.

## Reproduce (relative paths; deterministic stdlib)

```bash
PYTHONPATH=src python3 -m tide.selector_v1 train --data data/d10_d0 --out models/tide-select-v1 --seed 0
PYTHONPATH=src python3 -m tide.selector_v1 eval --model models/tide-select-v1/weights.json --data data/d10_d0 --split val
PYTHONPATH=src python3 -m tide.selector_v1 audit --model models/tide-select-v1/weights.json --data data/d10_d0
```
