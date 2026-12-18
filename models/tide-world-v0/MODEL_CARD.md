# tide-world-v0 — Tiny Stdlib Forward-Dynamics World Model

**Honest scope:** `tide-world-v0` is a *tiny pure-Python stdlib* sparse-linear
forward-dynamics model over three synthetic deterministic worlds (`TideSim`,
`MultiAppWorld`, `BrowserWorld(FakeBrowserTransport)`). It is **not** a neural
world model, not a VLM, and not a 1–2B parameter system. It does not see pixels,
screenshots or real desktop state, and it has no pretrained knowledge. It is a
deliberately small learned head over hand-specified deterministic features and a
pure state projector, trained only on replayed ledger rows from `data/d7_world`.

## Architecture

- Seven sparse linear heads over namespaced features (`world:*`, `op:*`, `dyn:*`,
  `ledger:*`, `plan:*`):
  1. `ok` — binary logistic
  2. `changed` — binary logistic (literal sanitised snapshot-digest change)
  3. `expect` — binary logistic (trained on rows with an `expect` predicate)
  4. `delta_class` — 12-way softmax over `DELTA_CLASSES`
  5. `undo_class` — 4-way softmax over `UNDO_CLASSES`
  6. `external_interference` — binary logistic (same-key external event risk)
  7. `plan_ok` — binary logistic over plan-rollout aggregate features
- Training: deterministic shuffled SGD, class-balanced weights for binary/softmax
  heads, L2 regularisation, pruning `|w| < 1e-3`, weights rounded to 5 decimals,
  sorted compact JSON.
- Calibration: **val split only** golden-section temperature scaling `T in [0.25, 4.0]`
  minimising NLL per head; `plan_error_threshold` and `lookahead_margin` tuned on val.
- The deterministic projector (`project_next_state`) is a hand-built forward model of
  the three synthetic worlds. It is exposed as dynamics features/priors; its
  deterministic outputs are not learned. See `docs/V2_FULL_CONTROL.md` for the
  distinction from the future 1–2B neural world model.

## Training configuration

```json
{
 "ablation": "none",
 "epochs": 26,
 "l2": 0.01,
 "lr": 0.25,
 "n_delta_classes": 497,
 "n_expect": 94,
 "n_train": 497,
 "n_train_plans": 180,
 "n_undo_classes": 497,
 "seed": 0,
 "updates": "deterministic shuffled SGD; class-balanced binary/softmax; L2; pruned |w|<1e-3; weights rounded 5dp"
}
```

## Artifact

- `weights.json`: 32190 bytes, sha256 `6bf87559fb83ca63d1d30473174c0b395f4bd2b4bc9e3754eefc0c92c5855449`
- `plan_error_threshold`: 0.5
- `lookahead_margin`: 0.05
- Training data: `data/d7_world` (train split only for head fitting; val only for
  calibration/thresholds; `test_heldout` untouched until final evaluation).

## Metrics (observed)

| metric | train | val | test_heldout |
| --- | --- | --- | --- |
| ok accuracy | 100.0% | 100.0% | 100.0% |
| changed accuracy | 99.4% | 100.0% | 100.0% |
| expect accuracy | 100.0% | 100.0% | 100.0% |
| external_interference accuracy | 100.0% | 100.0% | 100.0% |
| delta_class accuracy | 100.0% | 98.9% | 97.6% |
| delta_class macro-F1 | 100.0% | 90.3% | 98.0% |
| undo_class accuracy | 100.0% | 100.0% | 100.0% |
| undo_class macro-F1 | 100.0% | 100.0% | 100.0% |
| plan_ok accuracy | 100.0% | 100.0% | 100.0% |
| plan_ok F1 | 100.0% | 100.0% | 100.0% |
| plan-error F1 | 100.0% | 100.0% | 100.0% |
| pairwise plan ranking acc | 100.0% | 100.0% | 100.0% |
| ok NLL before (val) / after | 0.0183 | 0.0249 | 0.0207 |
| ok NLL after (val) | 0.0000 | 0.0000 | 0.0000 |
| plan_ok NLL before | 0.0469 | 0.0467 | 0.0488 |
| plan_ok NLL after | 0.0001 | 0.0001 | 0.0001 |
| plan_ok ECE after | 0.0001 | 0.0001 | 0.0001 |

### Locked benchmark latency (`tb-world-v0.1`, run of record)

Warm CPU (`time.process_time_ns`, GC paused around each timed call, one untimed
warm-up per arm, best (minimum) of 5 warm repeats per case; p50/p90 across the
60 transition cases and 24 plan-ranking calls): transition
**0.203/0.4417 ms** and plan rollout ranking **1.194/2.3166 ms** p50/p90
(thresholds < 5 ms / < 10 ms). Best-of-5 is a best-case compute-latency
estimator filtering scheduler/GC noise, not a typical-case estimate; it
excludes wall-clock scheduling, world simulation, I/O and closed-loop
execution.

## Limitations (read before citing)

- Synthetic-only: the worlds are deterministic test doubles; no real macOS
  Accessibility state, no real Chromium pixels, no wall-clock dynamics training.
- The projector is authored, not learned; the learned heads calibrate/aggregate its
  features and stitch the four `undo_class`/`delta_class` ways together.
- `undo` restoration text is not observable from a snapshot; projection guesses and
  the model relies on ledger-history features for undo availability.
- `BrowserWorld` state includes bookkeeping counters; exact-hash rollback is rare
  there and most browser inverse cases are `partial_reversible`.
- This is **not** the 1–2B neural/vision world model in the V2 roadmap. It is a
  tiny CPU-only stdlib baseline for the world-model interface and evaluation harness.
