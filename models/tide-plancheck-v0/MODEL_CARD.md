# tide-plancheck-v0 — model card

Round 20 engineering artifact.  Pure-stdlib pre-execution plan-success
verifier trained on the read-only D0 corpus (`data/d10_d0`).

- Schema: `tide.plancheck.metrics.v0`
- Version: `tide-plancheck-v0`
- Weights file: `models/tide-plancheck-v0/weights.json`
- Feature version: `tide.plancheck.features.v0` (67 fixed ordered features)
- Solver: deterministic damped Newton-IRLS (Gauss-Jordan), balanced class weights
- Calibration: val-only temperature scaling and val-only (veto, accept) grid
- Outcome fields, element `value` fields and secure labels are never features

## Counts

| split | n | n_pos (verified_positive) | n_neg (negative_failed) |
| --- | ---: | ---: | ---: |
| train | 11340 | 7560 | 3780 |
| val | 2160 | 1620 | 540 |
| test_heldout | 2700 | 1620 | 1080 |

Auxiliary labels are reported separately (never merged into the binary task): `abstention_safe`, `refusal_safety`, `speculation_undone`.

## Held-out test metrics (read-only evaluation)

| metric | value |
| --- | ---: |
| auroc | 1.0 |
| auprc | 1.0 |
| balanced_accuracy | 1.0 |
| f1 | 1.0 |
| false_accept_rate | 0.0 |
| false_reject_rate | 0.0 |
| unsafe_accepts | 0 |
| abstain_rate | 0.0 |
| brier | 0.0 |
| nll | 0.0 |
| ece | 0.0 |

- temperature: `0.1`
- veto_threshold: `0.98`
- accept_threshold: `0.98`
- weights bytes: `4806`
- weights sha256 (file bytes): `b488db0b21b0212c28c225d6fb4b5592b3ec9e5413b1e48c60201418138a513e`
- weights payload sha256: `e1d4ecbacd7692dc81e36087d1931776451a59a597fd208d1ca1574e8ec08cfb`

## Honest limits

This is a tiny calibrated linear model over engineered features of synthetic
D0 simulator worlds (TideSim, MultiAppWorld, BrowserWorld).  It is not a neural
SFT/DPO/vision model, does not see pixels or real desktop state, and its
held-out numbers do not prove real-desktop or human-transcript generalization.
The Layer-1 deterministic guardrail is sound by construction and can never be
overridden by the learned Layer-2 score.

Reproduce: `PYTHONPATH=src python3 -m tide.plancheck train --data data/d10_d0 --out models/tide-plancheck-v0 --seed 0`
