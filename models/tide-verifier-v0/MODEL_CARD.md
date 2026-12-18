# tide-verifier-v0 — model card

**What it is.** A pure-standard-library sparse linear logistic verifier for
Tide's `tide.state.v0` expected-diff check. It predicts whether a real
transition matches what the action and declarative `expect` predicate say
should happen. It is a lightweight linear model, **not** a 0.1–0.3B neural
model or VLM, and it was trained only on deterministic synthetic simulator
replays (`TideSim`, `MultiAppWorld`, `BrowserWorld` with
`FakeBrowserTransport`), never on live macOS AX trees or human recordings.

## Artifacts

- `weights.json` — schema `tide.verifier.v0.weights`, 4200 bytes,
  119 kept sparse features, bias
  `-0.85993`, temperature `0.901683`,
  fail threshold `0.1`, verify threshold
  `0.5`, ablation `none`.
- `metrics.json` — per-split metrics and calibration policy.

## Feature families

1. Outcome/delta alignment (`outcome_ok`, `outcome_has_error`, `delta_changed`,
   revision/key-revision movement, noop vs expected-change features).
2. Expected-diff vs actual-delta alignment (all `expected_*` features):
   app/window activation, placement/bounds, scroll direction+magnitude, typed
   text growth/suffix, click page/focus/clear, press effects, undo restoration,
   plus `expected_primary_match`/`expected_primary_mismatch`/`expected_match_score`.
   Secure elements are never read for values and never emitted in expected
   diffs or checks.
3. Causal ledger features from real `tide.event.v0` events:
   own `action:*` event presence, external event count, same-key interference,
   benign other-key external, external-only change, stale revision gaps.
4. Regression/collateral features: text loss, unexpected app switch/focus loss,
   vanished target, reverted text/placement/focus.
5. Declarative `expect` state-only evaluation (`expect_state_ok/fail`,
   `expect_clause_ratio`, `has_expect`), using `goal_view` when available or a
   deterministic projection of the raw snapshot.
6. Op identifiers and op crosses, including `op=<op>__primary_match`,
   `op=<op>__primary_mismatch`, `op=<op>__external_only`, `op=<op>__noop`.

The `no_expected_diff` ablation strips every `expected_*` feature and the
primary-match/mismatch op crosses; it is trained and calibrated separately.

## Training and calibration

Deterministic shuffled SGD (`seed=0`, 25 epochs, `lr=0.35`, `l2=1e-3`,
prune `|w|<1e-4`, round 5 decimals). Temperature scaling is fitted strictly on
`val` by golden-section search over NLL in `[0.25, 4.0]`; `(fail_threshold,
verify_threshold)` are grid-searched on `val` maximizing selective utility
subject to `false_verified_when_deciding <= 0.03` and `abstention_rate <= 0.25`.
Hard guardrails: `dry_run` always abstains with reason `dry_run_unverified`
and probability `0.0`; `deterministic_expect=False` always returns `failed`
with reason `deterministic_expect_failed` and is never upgraded.

## Dataset metrics (`data/d3_verifier`, seed 0)

| Split | N | raw acc | F1 | false verified deciding | abstention | precision deciding | ECE before/after | Brier before/after | NLL before/after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| train | 336 | 0.991071 | 0.990354 | 0.019108 | 0.0 | 0.991071 | 0.013428 / 0.010364 | 0.00734 / 0.007541 | 0.027182 / 0.026559 |
| val | 86 | 0.988372 | 0.987342 | 0.025 | 0.0 | 0.988372 | 0.01481 / 0.012093 | 0.009699 / 0.00992 | 0.035415 / 0.034874 |
| test_heldout | 82 | 0.987805 | 0.987013 | 0.025641 | 0.0 | 0.987805 | 0.014937 / 0.012294 | 0.010158 / 0.010397 | 0.03654 / 0.036177 |


## Locked held-out benchmark `tb-verifier-v0.1` (72 scenarios)

| arm | raw acc | F1 | false verified rate | abstention | precision deciding | false verified deciding | p90 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `deterministic-digest` | 0.5 | 0.571429 | 0.75 | 0.0 | 0.5 | 0.6 | 0.006591 |
| `deterministic-expect-fallback` | 0.666667 | 0.666667 | 0.5 | 0.0 | 0.666667 | 0.5 | 0.011621 |
| `verifier-v0-no-expected-diff` | 0.916667 | 0.88 | 0.083333 | 0.0 | 0.916667 | 0.153846 | 0.031529 |
| `tide-verifier-v0` | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.02858 |

Criteria: `{"all_true": true, "beats_digest_accuracy_by_0.20": true, "beats_expect_fallback_accuracy_by_0.15": true, "beats_no_expected_diff_ablation_on_wrong_target": true, "false_verified_when_deciding_le_0.05": true, "latency_p90_lt_10ms": true, "lower_false_verified_rate_than_digest": true, "precision_when_deciding_ge_raw_acc": true}`.

## Honest limits

All examples and the held-out benchmark are synthetic transitions from
`TideSim`, `MultiAppWorld`, and `BrowserWorld` over `FakeBrowserTransport`,
with template/structured payloads. The dataset generator, model, and benchmark
were authored in the same round; the 72-scenario locked benchmark is small and
high scores should not be read as real-desktop or human-UI reliability. The
model is a small linear scorer, not a neural verifier or VLM, and this round
covers no live macOS action dispatch or live Chromium generalization claim.

Reproduce:

```bash
PYTHONPATH=src python3 -m tide.generate_verifier data/d3_verifier 0
PYTHONPATH=src python3 -m tide.verifier train --data data/d3_verifier/examples.jsonl --out models/tide-verifier-v0 --seed 0
PYTHONPATH=src:. python3 -m bench.verifier.run --out bench/verifier/out
```
