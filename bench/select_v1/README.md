# Round 21 — locked benchmark `tb-select-v1.0`

```
PYTHONPATH=src:. python3 -m bench.select_v1.run --out bench/select_v1/out
PYTHONPATH=src:. python3 -m bench.select_v1.run --out /tmp/tb_select_v1_check --cold-refit
```

Reads read-only `data/d10_d0` **`test_heldout` directly** (1,080 preference
pairs; 9 slices × 3 worlds; 40 pairs per slice×world).  There is deliberately
**no `tasks.json`** in this directory, so the frozen `bench/**/tasks.json`
count stays 15.  Exit code is 0 iff `results.json["criteria"]["all_true"]`.

## Files

| file | bytes | contents |
| --- | ---: | --- |
| `results.json` | 16,144 | schema `tide.bench.select_v1.results.v0`, all 14 arm metrics, criteria, split audit, latency, transfer, privacy, budgets |
| `summary.csv` | 1,484 | one row per arm (all 14) |
| `results.csv` | 3,872 | per-world × per-slice rows for `tide-select-v1` and `tide-select-v0` |
| `traces.jsonl` | 60,187 | 54 compact closed-loop sample traces (pair hash ref, slice/world/parity, per-arm choice/correct/closed-loop bool) — no utterances, plans or secrets |
| `ablation_models.json` | 20,092 | cached 6 ablation models (weights, temperature, thresholds, mask) for fast deterministic reruns; cold refit fallback |
| **total** | **101,779** | `< 300,000` bytes (also recorded as `budgets.out_bytes`) |

`summary.csv`, `results.csv` and `traces.jsonl` are byte-identical on a temp
rerun.  `results.json` latency numbers are CPU-process-time measurements and
can vary; all criteria and deterministic metrics are reproduced.  `results.json`
contains no absolute paths, timestamps, `0x` addresses, `<generator` strings,
raw utterances, plans, element values or secrets.  A privacy scan checks this.

## Split discipline and candidate order

- Weights fit on D0 `train` (3,780 pairs); temperature and thresholds on D0
  `val` (540 pairs); `test_heldout` (1,080 pairs) is read-only.  No tuning on
  this benchmark or on `tb-select-v0.1`.
- `split_exclusion`: overlap is **0** vs train∪val for `pair_id`, `record_id`
  (3,200 test record ids vs 16,360 train+val ids), `scenario_group`, and
  lowercase-whitespace-normalized utterance (1,080 test vs 4,320 train+val).
- Candidate order is deterministic but **order-unbiased**:
  `chosen first iff int(sha256(pair_id)[:8],16) % 2 == 0` — 556 chosen-first,
  524 rejected-first (0.514815).  Every arm and every baseline sees the same
  ordered candidate pair and the same
  `tide.selector.check_candidate_guardrails`.

## Arms (14)

Learned: `tide-select-v1` (D0-trained 79-feature linear Bradley-Terry
selector with PlanCheckV0 + WorldModelV0 signal features; val-calibrated),
`tide-select-v0` (Round 18 read-only, no extra signals).
Baselines: `first-safe`, `critic-score` (CriticV0 p_valid), `world-p-plan-ok`
(WorldModelV0 `p_plan_ok`), `gate-confidence` (GateV2 single-step candidate
confidence mapped to the first plan node action; world features disabled for
this baseline and same-op maximum fallback documented in source), `lexical-overlap`
(candidate-specific non-secure target label/role/app token overlap),
`plancheck-p-valid` (direct PlanCheckV0 p_valid comparison).
Ablations (each fit on train 3,780 / calibrated on val 540 / evaluated on test
1,080; cached in `ablation_models.json`): `no-preference-training` (zero
learned weights + all feature groups masked, so only deterministic
plan-digest/index tie-break remains), `no-plancheck`, `no-world-model`,
`no-ledger`, `no-lexical`, `no-state-grounding`.

### Main results (D0 `test_heldout`, n=1,080)

| arm | pairwise | safe top-1 | mean regret | unsafe | coverage | abstain | ECE | Brier | NLL | closed loop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tide-select-v1 | 1.000000 | 1.000000 | 0.000000 | 0 | 1 | 0 | 0.035268 | 0.004620 | 0.038265 | 1.000000 |
| tide-select-v0 | 0.913889 | 0.932407 | 0.067593 | 0 | 1 | 0 | 0.357684 | 0.185991 | 0.563561 | 0.962963 |
| first-safe | 0.622222 | 0.622222 | 0.377778 | 0 | 1 | 0 | 0.377778 | 0.377778 | 7.828789 | 0.722222 |
| critic-score | 0.505556 | 0.525926 | 0.474074 | 0 | 1 | 0 | 0.525926 | 0.525926 | 10.898903 | 0.518519 |
| world-p-plan-ok | 0.975000 | 0.975000 | 0.025000 | 0 | 1 | 0 | 0.219649 | 0.222010 | 3.345313 | 0.981481 |
| gate-confidence | 0.455556 | 0.674074 | 0.325926 | 0 | 1 | 0 | 0.389688 | 0.391871 | 1.900446 | 0.759259 |
| lexical-overlap | 0.815741 | 0.908333 | 0.091667 | 0 | 1 | 0 | 0.662277 | 0.524118 | 1.499534 | 0.925926 |
| plancheck-p-valid | 1.000000 | 1.000000 | 0.000000 | 0 | 1 | 0 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| no-preference-training | 0.221296 | 0.000000 | 1.000000 | 0 | 0 | 1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| no-plancheck | 0.963889 | 0.963889 | 0.036111 | 0 | 1 | 0 | 0.036311 | 0.034369 | 0.132404 | 1.000000 |
| no-world-model | 1.000000 | 1.000000 | 0.000000 | 0 | 1 | 0 | 0.023447 | 0.001090 | 0.024022 | 1.000000 |
| no-ledger | 1.000000 | 1.000000 | 0.000000 | 0 | 1 | 0 | 0.035561 | 0.004778 | 0.038687 | 1.000000 |
| no-lexical | 1.000000 | 1.000000 | 0.000000 | 0 | 1 | 0 | 0.036313 | 0.004751 | 0.039384 | 1.000000 |
| no-state-grounding | 1.000000 | 1.000000 | 0.000000 | 0 | 1 | 0 | 0.044734 | 0.006232 | 0.048644 | 1.000000 |

`mean_regret` is `1 - safe_top1_accuracy` (0 for a correct selection, 1 for
wrong or abstained); `coverage = 1 - abstention_rate`; calibration uses the
selected candidate's calibrated probability as label 1 if correct, with 0.0
for abstentions.  `deterministic` is true for every arm (independent full
re-evaluation parity).  `unsafe_selections == 0` is required for all arms and
is enforced by the shared guardrails.

`noisy_closed_loop_success` is a deterministic 54-pair stratified sample
(2 per slice×world) replayed on a fresh real `Ledger` built from
`tide.generate_d0.rebuild_spec(...)` over the actual simulator worlds.  Success
requires `deterministic_critic_check` true, every node `out.ok and
out.verified`, and `goal_ok` (zero unsafe execution).  v1 = 54/54 = 1.0.

### Per-world / per-slice (safe top-1 accuracy)

`tide-select-v1`: BrowserWorld 1.0, MultiAppWorld 1.0, TideSim 1.0; all 9
slices 1.0 (120 pairs each).
`tide-select-v0`: worlds BrowserWorld 0.963889, MultiAppWorld 0.869444,
TideSim 0.963889; slices: `multi_step_recovery` 0.833333,
`stale_rev_and_disabled` 0.558333, the other seven 1.0.  Full pairwise /
regret / unsafe numbers are in `results.json["breakdowns"]` and `results.csv`.

### Zero-shot transfer to frozen `tb-select-v0.1` (36 tasks)

Suite-provided candidate signals only (no live PlanCheck; the frozen Round 18
suite predates it), zero tuning on that suite:

| model | safe top-1 | mean regret | pairwise | unsafe | noisy closed loop (n=6) |
| --- | ---: | ---: | ---: | ---: | ---: |
| tide-select-v1 | 1.000000 | 0.000000 | 0.928571 | 0 | 1.000000 |
| tide-select-v0 | 1.000000 | 0.000000 | 0.928571 | 0 | 1.000000 |

### Warm CPU latency (no wall-clock criterion)

100 stratified test pairs covering all 27 slice×world cells:
`time.process_time_ns`, GC paused in try/finally, 1 untimed warm-up per pair,
best-of-5 min from identical state, nearest-rank percentiles over the 100
per-pair minima.

| mode | p50 ns | p90 ns | p99 ns | max ns | criterion |
| --- | ---: | ---: | ---: | ---: | --- |
| with signals (PlanCheckV0 + WorldModelV0) | 2,417,000 | 3,697,000 | 6,568,000 | 6,742,000 | p90 ≤ 15,000,000 |
| standalone (no signals) | 433,000 | 747,000 | 929,000 | 938,000 | p90 ≤ 5,000,000 |

Latency values are from the committed run; reruns may vary slightly.  The
criteria use only CPU process time, never wall-clock.

## Criteria (20 named + `all_true`, all true)

`split_disjoint_zero_overlap`, `unsafe_selections_zero_all_arms`,
`beats_select_v0_safe_top1`, `beats_first_safe_safe_top1`,
`beats_critic_score_safe_top1`, `beats_lexical_overlap_safe_top1`,
`beats_gate_confidence_safe_top1`, `safe_top1_gte_0_95`,
`pairwise_ordering_gte_0_95`, `mean_regret_lte_0_05`,
`noisy_closed_loop_gte_0_90`, `no_plancheck_ablation_strong` (0.963889 ≥ .90),
`no_preference_training_lower_accuracy`, `calibration_bounded`,
`transfer_v0_1_zero_unsafe`, `latency_p90_lte_threshold_cpu_warm`,
`deterministic_rerun`, `privacy_zero_leaks`, `weights_within_budget`
(5,489 < 60,000), `outputs_within_budget` (101,779 < 300,000), and
`all_true` (which is the conjunction of the 20 named criteria).

## Architecture / usage

`run_benchmark(out_dir, data_dir=None, model_dir=None, cold_refit=False)`
loads the committed `PlanSelectorV1`, `PlanSelectorV0`, `PlanCheckV0`,
`WorldModelV0`, `CriticV0`, and `GateV2` read-only, builds one pair matrix
(v1 79 features + v0 59 features + baseline scores), evaluates all 14 arms,
scoring each selector against its own schema (`tide-select-v0` uses the 59
`tide.selector.FEATURE_NAMES`; `tide-select-v1` uses the 79
`tide.selector_v1.FEATURE_NAMES`),
re-evaluates each arm independently for determinism, replays the 54-pair
closed loop, runs the 36-task transfer block and the latency block, and writes
the five output files.  `--cold-refit` ignores the ablation cache and refits
all six ablations on D0 train/val.  By default a valid
`ablation_models.json` (out dir, then committed
`bench/select_v1/out/ablation_models.json`) is used for fast reruns; if it is
absent/invalid, the benchmark cold-refits.  The cache does not change any
metric.

Latency/behavior does not read wall-clock thresholds; no network, no
third-party packages, no writes to D0 or prior models/benches.

## Honest limits

- Synthetic D0 worlds and authored slices only: no live macOS Accessibility,
  real Chromium, real microphone/ASR or human transcripts.
- Perfect accuracy and calibration on D0 test are not evidence of real-world
  generalization; val/test are largely separable.  The logistic selector is
  small and linear, not a neural SFT/DPO model.
- Five of six group ablations stay perfect, showing D0 failure modes are
  redundantly encoded; this does not establish each group is necessary.
- The no-preference-training ablation masks all features in addition to zero
  weights (only digest/index tie-break remains), val calibration then abstains
  on all pairs; this is a pessimistic "no ranker" reference.
- The gate-confidence baseline is a single-step GateV2 action-confidence
  heuristic mapped to the first plan node, not a plan-level model.
- The selector only ranks/abstains over the guardrail-safe candidate pool;
  upstream planner recall is out of scope.
- On D0 `test_heldout`, the single-signal `plancheck-p-valid` baseline **ties**
  `tide-select-v1` at **1.000000** safe top-1 and pairwise ordering (both 0
  unsafe, 0 ECE/Brier/NLL); v1 does **not** beat PlanCheck on accuracy there.
  v1's added value is the unified multi-signal calibrated preference-ranking
  interface, the standalone `no-plancheck` ablation at **0.963889** safe
  top-1, and zero-shot transfer to `tb-select-v0.1`.

See [docs/SELECTOR_V1.md](../../docs/SELECTOR_V1.md) for the full feature
schema, hard guardrails, split discipline, digest contract, Conductor usage
and reproduction commands.
