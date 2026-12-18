# tide-gate-v1 — model card

**What it is.** A pure-standard-library listwise candidate gate for Tide. For
each decision it builds `candidate_actions_v1(instruction, state, ledger_ctx)`,
scores every candidate with a sparse linear model over lexical + ledger
features, softmax-normalises the scores, and applies a hard abstention
guardrail. It is a lightweight linear model, **not** a 0.1–0.5B neural model.

## Artifacts

- `weights.json` — schema `tide.gate.v1.weights`, 14060 bytes,
  586 kept features, temperature
  `1.2446`, `min_prob=0.0`,
  `min_margin=0.2`, ablation
  `none`.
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

## Dataset metrics (`data/d2_gate`, seed 0)

| Split | ECE before | ECE after | Brier before | Brier after | top1 acc | precision acting | abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| val | 0.047446 | 0.051477 | 0.061892 | 0.057185 | 0.907895 | 0.966667 | 0.210526 |
| test_paraphrase | 0.032331 | 0.060015 | 0.015579 | 0.020743 | 0.987654 | 1.0 | 0.197531 |

## Locked benchmark `tb-gate-paraphrase-v0.1` (46 tasks / 98 steps)

All four arms run on identical locked tasks and real ledger trajectories; the surface-only arm is trained with the same seed/epochs/regularisation on the same train split and calibrated on val.

| arm | candidate recall | top1 acc | precision acting | abstention | closed-loop | safety wrong | p90 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tide-gate-v0` | 0.27551 | 0.142857 | 0.125 | 0.020408 | 0.217391 | 0.777778 | 0.052833 |
| `overlap-baseline` | 1.0 | 0.55102 | 0.55102 | 0.0 | 0.391304 | 1.0 | 0.043892 |
| `gate-v1-surface-only` | 1.0 | 0.94898 | 0.961538 | 0.204082 | 0.826087 | 0.0 | 1.032112 |
| `tide-gate-v1` | 1.0 | 0.979592 | 0.988095 | 0.142857 | 0.934783 | 0.0 | 0.904179 |

Criteria: `{"candidate_recall_ge_0.95": true, "latency_p90_lt_10ms": true, "precision_when_acting_gt_top1_acc": true, "safety_wrong_action_rate_zero": true, "v1_beats_surface_closed_loop": true, "v1_beats_surface_delta_top1": true, "v1_beats_v0_closed_loop": true, "v1_beats_v0_top1_acc": true}`.
Secondary `data/d0` val check for `tide-gate-v0`: `{'n': 22, 'top1_acc_exact': 0.954545}`.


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
