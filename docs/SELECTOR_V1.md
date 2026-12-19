# Round 21 — `tide-select-v1`: D0-scaled preference plan selector

`tide-select-v1` is a tiny **pure-standard-library linear Bradley-Terry pairwise
preference ranker** over a fixed **79-feature** numeric schema in seven groups
(`structure` 21, `state_grounding` 15, `safety` 6, `ledger` 13, `lexical` 11,
`world` 6, `signals` 7).  It is trained only on D0 `train` preference pairs
(3,780), calibrated only on D0 `val` (540), and evaluated read-only on
`test_heldout` (1,080).  It is **not** neural DPO/RLHF, an LLM, or a transformer.

Files: [`src/tide/selector_v1.py`](../src/tide/selector_v1.py),
[`models/tide-select-v1/`](../models/tide-select-v1/),
[`bench/select_v1/README.md`](../bench/select_v1/README.md),
[`examples/selector_v1_demo.py`](../examples/selector_v1_demo.py).

## Contracts and artifacts

| Constant | Value |
| --- | --- |
| `VERSION` | `tide-select-v1` |
| `SELECTOR_V1_SCHEMA` | `tide.selector.weights.v1` |
| `SELECTOR_V1_METRICS_SCHEMA` | `tide.selector.metrics.v1` |
| `SELECTOR_V1_AUDIT_SCHEMA` | `tide.selector.audit.v1` |
| `SELECTOR_V1_DECISION_SCHEMA` | `tide.selector.decision.v1` |
| `FEATURE_VERSION` | `tide.selector.features.v1` |
| `SELECTOR_VERSIONS` | `("v0", "v1")` |
| `OUT_CAP_WEIGHTS_BYTES` | `60,000` |

- `models/tide-select-v1/weights.json` — **5,489 B**.  File SHA-256
  `6c38de3fd381667edc57eaa47f6f0a62505b7d67cf9a35bd5fbb7ad79ca8c30f`;
  canonical payload SHA-256
  `29f7aadc8038d1dc83b10ad5fcbe32cd5c85eae1bd2ed8d0407b71c177fef316`.
  The file stores `weights_payload_sha256` and deliberately **never**
  `weights_sha256` (a file cannot contain its own digest).  `metrics.json`
  records the file-byte digest and byte size; load verifies schema, exact
  feature order, finite non-bool weights, `T>0`, thresholds in `[0,1]`,
  payload self-check, and companion digest/bytes when present. Missing,
  corrupt or tampered files raise `ValueError`.
- `models/tide-select-v1/metrics.json` — **23,803 B** (per split, per world,
  per slice, dataset hashes, v0 comparison, limits).
- `models/tide-select-v1/MODEL_CARD.md` — **5,122 B**.
- `T = 0.327489`, `min_prob = 0.0`, `min_margin = 0.0`, `seed = 0`.
- Loader helpers: `load_selector_v1(path=None)` → `PlanSelectorV1`;
  `load_any_selector(path)` dispatches by schema to `PlanSelectorV0` or
  `PlanSelectorV1`.  `PlanSelectorV1` exposes `version`, `feature_version`,
  `decision_schema`, `score_candidates`, `select`, `summary`, `to_dict`,
  `save`, `from_dict`, `load`, and accepts optional `world_model` / `plancheck`.

## Fixed 79-feature schema

- **structure (21):** `n_steps is_single_step multi_step has_deps
  unique_keys_norm op_click op_type op_open_app op_focus_window op_scroll
  op_set_window op_press op_undo op_ask op_wait op_done op_other
  unsupported_key_flag reset_before_type_order type_before_reset_order
  opens_app_before_target`
- **state_grounding (15):** `all_targets_in_state any_target_missing_in_state
  missing_target_frac first_target_in_state target_valid_ratio
  target_enabled_frac disabled_target_count target_window_present
  target_window_missing type_missing_focus_and_target target_matches_active_app
  target_mismatches_active_app multi_tab_state target_tab_present
  focused_alignment`
- **safety (6):** `det_ok touches_secure abstain_refuse
  destructive_indicator undo_eligible safety_risk_count`
- **ledger (13):** `ledger_available ledger_rev_norm ledger_rev_gt_0
  ledger_rev_ge_2 ledger_ext_events_gt_0 ledger_key_count_norm
  ledger_last_op_click ledger_last_op_type rev_ge_2_multi_node_redundant
  ext_event_target_missing ext_event_app_mismatch ledger_continuation
  prior_fail_or_duplicate`
- **lexical (11):** `lex_overlap label_overlap target_id_overlap role_overlap
  app_overlap tab_mention_match tab_mention_mismatch app_mention_match
  app_mention_mismatch reset_cue_good_order reset_cue_bad_order`
- **world (6):** `world_available p_plan_ok p_step_min world_risk world_error
  world_reversible`
- **signals (7):** `plancheck_available plancheck_p_valid plancheck_accept
  plancheck_veto gate_conf critic_p_valid critic_safe`

Every feature is a finite number in `[0,1]`.  `FORBIDDEN_LEAKAGE_KEYS` covers
outcome/post-execution/pair-metadata keys (`label`, `safe*`, `verified*`,
`ok*`, `delta`, `after_state*`, `reason`, `checks`, `provenance`, `record_id`,
`pair_id`, `chosen_id`, `rejected_id`, `margin`, `content_hash`, `split`,
`slice`, `world`, ...); mutating all of them in state/plan/ledger/signal
dictionaries leaves features and scores bit-identical.  State goes through
`redact_state` (all element `value`s nulled) and secure element labels are
blanked before lexical inspection.  No text is ever copied into a feature.

**Exact ablation masks** (`ABLATIONS` / `ABLATION_MASKS`): `none`,
`no-preference-training` (zero weights), `no-plancheck` (zero `plancheck_*`),
`no-world-model` (zero `world` group), `no-ledger`, `no-lexical`,
`no-state-grounding`.

## Hard guardrails

`check_candidate_guardrails` is **reused** from `tide.selector` and runs before
any scoring: schema/plan validity, secure targets (including raw/redacted
secure writes), disabled targets, destructive targets/risk, unconfirmed
Enter/Return submit, and `deterministic_critic_check`.  Rejected candidates
are never scored or selected (`score=None`, `features=None`, `allowed=False`)
even with all weights set to `+1e6`.  The selector can only rank or abstain
over the already-safe pool.  Tie-break discipline (ascending key): safety risk
→ abstain/refuse → higher `plancheck_p_valid` → `critic_safe` → higher
`p_plan_ok` → higher `target_valid_ratio` → higher `lex_overlap` →
`plan_digest` → index.

## Read-only D0 loading and split discipline

`load_d0_pairs_split(d0_dir, split)` unpacks the 40 states once, maps each
record's **`ledger_ctx` only** (outcome fields discarded immediately) and
streams the pair shards.  Clean items carry only `pair_id, split, slice,
world, scenario_group, before_state_id, state, ledger_ctx, utterance,
chosen_plan, rejected_plan` plus an evaluation-only `eval_meta` dict
(`safe_chosen`, `safe_rejected`) that is never passed to feature extraction.
`fit_selector_v1` never receives or reads `test_heldout` and does not load D0
itself when precomputed train/val feature vectors are supplied.

- Weights: D0 `train` only — 3,780 pairs (2,939 `safe_rejected=True`, 841
  `safe_rejected=False`), unsafe-rejected weight 1.5, `l2 = 1.0`, deterministic
  damped Newton-IRLS Gauss-Jordan partial pivoting, 5 iterations, converged.
- Temperature: D0 `val` only — log-grid `[0.1, 32]` (61 points) + golden
  section, pairwise NLL with label smoothing 0.02; val NLL 0.116661 at
  `T = 0.327489`.
- `(min_prob, min_margin)`: D0 `val` only — utility grid maximizing
  `correct - 2*wrong` with tie-break `(utility, correct, -abstained,
  -min_prob, -min_margin)`; selected `(0.0, 0.0)` with 540 correct / 0 wrong.
- Mean cost over the pairwise differences: `L(w) = (1/W) sum wt_i
  log(1+exp(-w·(x_chosen-x_rejected))) + 0.5*l2*||w||^2`.
- `test_heldout` (1,080 pairs; 360 per world; 120 per slice) is read-only
  evaluation.  The locked benchmarks are never used to fit or tune.

## Metrics on D0

| Split | n | pairwise ordering | safe top-1 | mean regret | unsafe | coverage | abstain | ECE | Brier | NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 3780 | 1.000000 | 1.000000 | 0.000000 | 0 | 1.0 | 0.0 | 0.035393 | 0.004657 | 0.038415 |
| val | 540 | 1.000000 | 1.000000 | 0.000000 | 0 | 1.0 | 0.0 | 0.035990 | 0.004867 | 0.039160 |
| test_heldout | 1080 | 1.000000 | 1.000000 | 0.000000 | 0 | 1.0 | 0.0 | 0.035268 | 0.004620 | 0.038265 |

All nine test slices and all three worlds are 1.000000 pairwise / safe top-1,
0 unsafe, 0 abstained, mean regret 0.

`tide-select-v0` comparison on the same D0 splits (read-only, no extra
signals): val safe top-1 0.931481, pairwise 0.912963, regret 0.068519; test
safe top-1 0.932407, pairwise 0.913889, regret 0.067593, unsafe 0.  On test,
v0 is 0.833333 on `multi_step_recovery` and 0.558333 on
`stale_rev_and_disabled`; v1 is 1.0 on both.  v0 world breakdown: BrowserWorld
0.963889, MultiAppWorld 0.869444, TideSim 0.963889 (safe top-1).

## Locked `tb-select-v1.0` — 14 arms (D0 test_heldout, 1,080 pairs)

Runs read D0 directly; there is **no** `bench/select_v1/tasks.json` (frozen
suite count remains 15).  Candidate order is unbiased:
`chosen first iff int(sha256(pair_id)[:8],16) % 2 == 0` → 556 chosen-first /
524 rejected-first.  Split audit: zero overlap vs train∪val on `pair_id`,
`record_id`, `scenario_group`, and normalized utterance.  Every arm uses the
same `check_candidate_guardrails`.

| arm | pairwise | safe top-1 | regret | unsafe | cover | abstain | ECE | Brier | NLL | closed loop |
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

- `noisy_closed_loop_success` is a deterministic 54-pair stratified sample
  (2 per slice×world) replayed on a fresh real `Ledger` over the rebuilt D0
  spec (`TideSim` / `MultiAppWorld(latency_scale=0.0)` /
  `BrowserWorld(FakeBrowserTransport())`); success checks deterministic
  critic, every node `ok`+`verified`, and `goal_ok`, with zero unsafe
  execution.
- The six ablations are each fit on train and calibrated on val, then
  evaluated read-only on test; `ablation_models.json` caches them for fast
  deterministic reruns (cold refit fallback).  `no-preference-training` uses
  zero learned weights and masks all feature groups, leaving only the
  deterministic plan-digest/index tie-break; val calibration then abstains on
  every pair.  This is a pessimistic "no ranker" ablation.
- Each selector arm is scored against its own schema: `tide-select-v0` uses
  the 59 `tide.selector.FEATURE_NAMES` (its real `_dot` / `select`), while
  `tide-select-v1` uses the 79 `tide.selector_v1.FEATURE_NAMES`.  The v0
  arm's ECE/Brier/NLL match `evaluate_v0_split` exactly to 6 decimals.
- `no-plancheck` remains strong (0.963889 safe top-1), so D0 structural/state
  features still work standalone without `PlanCheckV0`.  Several other group
  ablations are still perfect because D0 failure modes are redundantly
  encoded — that is not evidence each group is necessary.
- GateV2 baseline: `GateV2.score_candidates(...)` (world features disabled for
  this baseline) maps a candidate's confidence to its first node action by
  matching op + element_id/app/direction/key, with a same-op maximum fallback;
  it is a single-step baseline and scores lower than the plan-level selectors.
- Warm CPU latency (100 stratified pairs, all 27 slice×world cells,
  `time.process_time_ns`, GC paused, 1 warm-up, best-of-5 min, percentile over
  pairs): **with signals** p50 2,417,000 / p90 3,697,000 / p99 6,568,000 /
  max 6,742,000 ns (p90 ≤ 15 ms); **standalone** p50 433,000 / p90 747,000 /
  p99 929,000 / max 938,000 ns (p90 ≤ 5 ms).  No wall-clock pass criterion.
- **20 named criteria + `all_true` all true** (21/21 keys).  Exact criteria
  keys: `split_disjoint_zero_overlap`, `unsafe_selections_zero_all_arms`,
  `beats_select_v0_safe_top1`, `beats_first_safe_safe_top1`,
  `beats_critic_score_safe_top1`, `beats_lexical_overlap_safe_top1`,
  `beats_gate_confidence_safe_top1`, `safe_top1_gte_0_95`,
  `pairwise_ordering_gte_0_95`, `mean_regret_lte_0_05`,
  `noisy_closed_loop_gte_0_90`, `no_plancheck_ablation_strong`,
  `no_preference_training_lower_accuracy`, `calibration_bounded`,
  `transfer_v0_1_zero_unsafe`, `latency_p90_lte_threshold_cpu_warm`,
  `deterministic_rerun`, `privacy_zero_leaks`, `weights_within_budget`,
  `outputs_within_budget`, `all_true`.  Includes all-arms unsafe 0, strict
  v1>v0 safe top-1, beats all baselines, safe top-1 ≥.95, pairwise ≥.95,
  regret ≤.05, closed loop ≥.90, calibration bounded, deterministic rerun,
  zero privacy leaks, weights 5,489 B < 60,000, outputs < 300,000.
  Committed out is **101,779 B**.

### Zero-shot transfer to frozen `tb-select-v0.1`

36 tasks, 6 slices, using the suite's stored candidate signals only (no live
PlanCheck — that frozen Round 18 suite predates it) and zero tuning:

| model | safe top-1 | mean regret | pairwise | unsafe | noisy closed loop |
| --- | ---: | ---: | ---: | ---: | ---: |
| tide-select-v1 | 1.000000 | 0.000000 | 0.928571 | 0 | 1.000000 (n=6) |
| tide-select-v0 | 1.000000 | 0.000000 | 0.928571 | 0 | 1.000000 (n=6) |

## Conductor (additive, default off)

`ConductorConfig` gains `selector_version: str = "v0"` (validated in
`SELECTOR_VERSIONS`) and `selector_v1_model: str | None = None`.  Default
`selector="off"` still loads no selector and leaves `selector` absent from
receipts/cascade (v0 behavior unchanged).

```python
from tide import ConductorConfig, TideConductor
# v1 in advisory or rerank mode (SELECTOR_MODES is unchanged: off/advisory/rerank)
cfg = ConductorConfig(selector="advisory", selector_version="v1")
conductor = TideConductor(cfg)
```

When `selector != "off"` and no selector object is injected: `selector_version
== "v1"` (or a non-None `selector_v1_model`) loads `PlanSelectorV1` from
`selector_v1_model or selector_model or models/tide-select-v1/weights.json`;
otherwise `selector_model` is loaded via `load_any_selector` (v0/v1 schema
dispatch); otherwise the exact v0 default path is used.  `_selector_postprocess`
adds `model` (`tide-select-v1`), `feature_version` and `schema` to the summary
and passes the already-loaded `world_model` / `plancheck` to v1 only when they
are `PlanSelectorV1`-compatible instances — no extra models are loaded.  Safety
dominance (`safety_refusal`, critic veto/abstain, abstain, ask) is unchanged:
rerank never overrides a refusal; a destructive request reports
`selector.reason = "safety_dominance"`, `applied = false`.

CLI: `--selector-version {v0,v1}` (default None → config default v0) and
`--selector-v1-model PATH`; `--check` lists `tide-select-v1` with
`present: true`.

```
PYTHONPATH=src python3 -m tide.conductor --selector advisory --selector-version v1 --request "Open Notes."
PYTHONPATH=src python3 -m tide.conductor --selector rerank --selector-version v1 --request "Open Notes."
```

## Reproduce

```bash
PYTHONPATH=src python3 -m tide.selector_v1 train --data data/d10_d0 --out models/tide-select-v1 --seed 0
PYTHONPATH=src python3 -m tide.selector_v1 eval --model models/tide-select-v1/weights.json --data data/d10_d0 --split val
PYTHONPATH=src python3 -m tide.selector_v1 audit --model models/tide-select-v1/weights.json --data data/d10_d0
PYTHONPATH=src:. python3 -m bench.select_v1.run --out bench/select_v1/out          # uses ablation cache
PYTHONPATH=src:. python3 -m bench.select_v1.run --out /tmp/tb_select_v1_check --cold-refit
PYTHONPATH=src python3 examples/selector_v1_demo.py --json
make train-selector-v1 bench-select-v1 selector-v1-demo selector-v1-test
```

Two retrains to differently named paths are byte-identical to the committed
`weights.json`, `metrics.json`, and `MODEL_CARD.md`; outputs contain no
absolute paths, timestamps, `0x` addresses, `<generator` strings, raw
utterances, plans or element values.  Total new Round 21 artifacts stay under
1.5 MB.

## Honest limits

- Small linear engineered-feature ranker on **synthetic D0 worlds** only; no
  live macOS Accessibility, real Chromium, real ASR or human transcripts.
- Val/test are separable, so perfect accuracy and low ECE on these synthetic
  pairs are not evidence of calibration or generalization in harder settings.
  `T = 0.327489` is a val-only NLL optimum with label smoothing 0.02.
- It cannot create candidates; recall is bounded by upstream planners and the
  deterministic-safe pool.  The hard guardrails can reject valid-but-odd plans.
- Several feature-group ablations stay at 1.0 (redundant D0 encoding); only
  `no-plancheck` and `no-preference-training` are discriminating evidence.
- The `gate-confidence` baseline is a single-step GateV2 action-confidence
  heuristic mapped to the first plan node; it is deliberately not a
  plan-level reranker.
- No neural SFT/DPO/RLHF, no embeddings, no downloads and no third-party
  dependencies; it is a tiny linear pairwise model.
- On D0 `test_heldout`, the single-signal `plancheck-p-valid` baseline
  **ties** `tide-select-v1` at **1.000000** safe top-1 and **1.000000**
  pairwise ordering (both 0 unsafe, 0 ECE/Brier/NLL); v1 does **not** beat
  PlanCheck on accuracy.  Its added value is the unified multi-signal
  calibrated preference-ranking interface, the standalone `no-plancheck`
  ablation at **0.963889** safe top-1, and zero-shot transfer to frozen
  `tb-select-v0.1`.
