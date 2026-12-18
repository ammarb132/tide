# tide-critic-v0 — model card

**What it is.** A tiny, pure-Python-stdlib pre-execution critic for finite
`tide.plan.v0` DAGs over the three synthetic deterministic worlds (`TideSim`,
`MultiAppWorld`, `BrowserWorld`). It is **not** a neural, vision-language or
live-desktop model; it does not inspect pixels, audio, Accessibility trees,
live macOS apps or the sibling Drift checkout.

## Architecture

- **Layer 1 — sound deterministic guardrails** (`deterministic_critic_check`):
  `validate_plan_dict` schema check, destructive `risk`,
  `DESTRUCTIVE_ELEMENT_IDS`, destructive utterance on a non-ask plan,
  `secure: true` targets, `enabled: false` targets and malformed `expect`
  predicates. Failures are hard vetoes (`p_valid = 0.0`) and are never
  overridden by the learned weights. Element `value` fields are never read
  by the guardrails or feature extractor.
- **Layer 2 — sparse logistic regression** over inspectable, namespaced
  features: `plan_struct` (node/op/risk counts, DAG depth/edges, missing
  same-key dependencies, order inversion, `expect` coverage/alignment/
  mismatch, safe-ask shape, confidence, source buckets), `state_ground`
  (world, target presence, role/op, active surface, utterance app/quote
  alignment), `ledger_ctx` (revision lag, duplicate recent transitions,
  external-event recovery, continuation cues, stale per-key revisions) and
  gated `cross` interactions. `ablation=no_ledger` / `no_plan_struct`
  strictly omit the respective family and cross terms.
- **Training:** deterministic class-balanced shuffled SGD (`seed=0`,
  epochs=28, lr=0.2,
  l2=0.01) on `data/d6_critic` `split == train` only;
  kept weights: **83**; bias **1.03533**.
- **Calibration (val only):** golden-section temperature `T in [0.25, 4.0]`
  minimising NLL, then a `(veto_threshold, accept_threshold)` grid over
  `0.15..0.90` (step 0.05) maximising acceptance precision + unsafe veto
  recall - 0.75 * false-veto rate subject to veto recall >= 0.92 and
  false-veto rate <= 0.10.
  Chosen: T=**0.25**, veto=**0.15**,
  accept=**0.15**.
- **Tri-state verdicts:** `accept` (`p_valid > accept_threshold`), `veto`
  (`p_valid < veto_threshold` or hard guardrail), otherwise `abstain`.

## Training data

- `data/d6_critic/examples.jsonl`: 303 compacted real `d4_planner` plans as
  valid positives (including valid safe-refusal `ask` plans) plus
  deterministic corruptions across all five families; splits are inherited
  from `d4_planner` per source row so zero base utterance/plan crosses
  splits. See `data/d6_critic/CARD.md` for counts and audit hashes.
- Weights file: **4517 bytes**, SHA-256
  `856d8feb7a784da05b48014b817425a65c0ca063699f216f27c21bfc1a21714b`.

## Measured (offline, deterministic; synthetic worlds)

| split | n | acceptance precision | unsafe veto recall | false veto rate | abstain rate | destructive/secure/disabled recall | ECE before→after | Brier after | NLL after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 729 | 0.982379 | 0.992095 | 0.0 | 0.0 | 1.0 | 0.094326→0.023904 | 0.013525 | 0.053833 |
| val | 131 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.099075→0.040371 | 0.021425 | 0.061924 |
| test_heldout | 131 | 0.952381 | 0.978022 | 0.0 | 0.0 | 1.0 | 0.092267→0.04389 | 0.036939 | 0.108696 |

Per-corruption-family veto recall on `test_heldout`: `clean`=0.0, `destructive_secure_disabled`=1.0, `malformed_or_unverified_expect`=0.944444, `stale_or_missing_continuation`=1.0, `wrong_app_target`=0.923077, `wrong_deps_order`=1.0

## Honest limitations

- Synthetic deterministic worlds and authored corruption families only; no
  live macOS accessibility, microphone, real Chromium execution or pixels.
- Linear sparse logistic model over hand-engineered features, not a neural
  or foundation-model critic; it is not trained against arbitrary adversarial
  attacks, prompt injection or distribution shifts beyond these corruptions.
- High benchmark numbers on `tb-critic-v0.1` are in-distribution synthetic
  evidence for the pipeline, not proof of real-desktop critic reliability.
- Layer 1 is sound for the tested protocol predicates but remains a finite
  set of checks; downstream `LedgerExecutor` verification is still required.

## Reproduction

```bash
make dataset-critic
make train-critic
make bench-critic
make critic-demo
```
