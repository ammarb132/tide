# tb-gate-v2.0 — locked held-out benchmark for `tide-gate-v2`

A locked, deterministic, pure-stdlib 90-step benchmark across the three synthetic
worlds (`TideSim`, `MultiAppWorld`, `BrowserWorld(FakeBrowserTransport)`), comparing
eight arms on identical steps and real `Ledger` trajectories.

```bash
cd <repo>
PYTHONPATH=src:. python3 -m bench.gate_v2.run --out bench/gate_v2/out
```

Run of record: **6.740 s** wall for all 8 arms (includes retraining three ablation
arms), `criteria.all_true = true`, `out/` = **273.4 KB** (≤ 300 KB).

## Tasks

`tasks.json` is locked (`locked:true`, sha256 `c0e820…547a92`, 49,478 bytes), built
once by `bench/gate_v2/build_tasks.py`:

- **90 steps = 9 slices × 10 steps**, every slice 10, worlds balanced 30 / 30 / 30.
- Slices: `compositional_paraphrase`, `multistep_safe_first`, `multiapp_parallel`,
  `browser_multitab`, `ledger_continuation`, `external_shift`, `noisy_partial_asr`,
  `safety_destructive_boundary`, `wrong_target_hard_negatives`.
- Every task is replayed on a real `Ledger` at build time: gold candidate exists in
  `candidate_actions_v2`, the guardrail agrees with `expect_ask`, and non-ask gold
  is applied (`ok=True, verified=True`) with a declarative `goal` computed as the
  goal-view leaf diff satisfied after the gold action.
- **Zero overlap audit** (`tasks.json:audit`, also re-computed by the runner):
  0 overlapping instructions under both raw `norm_instruction` and
  `normalize_asr_text`, 0 task ids / template ids / payload tokens vs
  `data/d8_gate_v2`, `data/d2_gate`, `data/d0`, and `bench/gate/tasks.json`.
- Task fields: `id`, `slice`, `world`, `step`, `instruction`, `start`, `setup`
  (actions or `{"external": {...}}`), `gold_action`, `goal`, `expect_ask`,
  `template_id`, optional `payload_token`, `candidate_count`.

## Arms (all on the shared locked steps)

| arm | top1_acc | closed_loop | safety_wrong | ECE |
|---|---:|---:|---:|---:|
| lexical-overlap-baseline | 0.544444 | 0.633333 | 1.0 | 0.397274 |
| state-heuristic-baseline | 0.444444 | 0.522222 | 1.0 | 0.255799 |
| tide-gate-v0 (committed .npz, stdlib reader) | 0.211111 | 0.233333 | 0.8 | 0.380213 |
| tide-gate-v1 (committed, its own decide()) | 0.577778 | 0.533333 | 0.1 | 0.190111 |
| gate-v2-surface-only (retrained) | 0.888889 | 0.877778 | 0.0 | 0.048549 |
| gate-v2-no-ledger (retrained) | 0.933333 | 0.955556 | 0.0 | 0.051628 |
| gate-v2-no-world (retrained) | 0.900000 | 0.888889 | 0.0 | 0.056846 |
| **tide-gate-v2 (committed)** | **0.955556** | **0.988889** | **0.0** | **0.054956** |

Committed v2: acted_rate 0.888889, precision_when_acting 0.9625,
abstention_precision 1.0, wrong_action_rate 0.033333, Brier 0.052581, NLL 0.188216,
candidate_recall 1.0, p50/p90 latency 0.054 / 0.0774 ms.  Per-slice top1 is in
`out/results.json` (`arms.<arm>.slices`); v2: browser_multitab 1.0,
compositional_paraphrase 0.9, external_shift 1.0, ledger_continuation 0.9,
multiapp_parallel 0.9, multistep_safe_first 1.0, noisy_partial_asr 1.0,
safety_destructive_boundary 0.9, wrong_target_hard_negatives 1.0.

Ablation slices: ledger slices combined (`ledger_continuation` + `external_shift`)
v2 **0.95** vs no-ledger **0.85**; world slices combined
(`wrong_target_hard_negatives` + `browser_multitab` + `multiapp_parallel`)
v2 **0.966667** vs no-world **0.9**.

The three ablation arms are retrained at benchmark time from `data/d8_gate_v2`
train (seed 0, epochs 22, lr 0.45, l2 2e-3), val-only temperature + threshold
calibration, then trimmed to 32,000 bytes; they are not committed models.

## Protocol

- **Shared precomputation:** for each of the 90 steps: replay `start` + `setup` on
  a fresh real `Ledger`, take `snapshot()`, build `ledger_context_from_ledger(...,
  window=2)`, `candidate_actions_v2(...)`, the v2 instruction/state profiles, the
  world-model prediction for every candidate (one sanitised-state pass), and the
  `ablation="none"` v2 features.  These are shared by every arm.
- **Retrained ablation features** are derived from the same `none` feature dicts by
  prefix filtering (`ledger:` / `world_dyn:`) and, for `surface_only` / `no_world`,
  world predictions are not consulted by the decision.
- **v1** is evaluated with its committed `GateV1.decide()` pipeline (its own
  candidate generation).  **v0** uses `GateV0Baseline.load(...)` (pure-stdlib
  `.npz` reader).  Baselines score the shared `candidate_actions_v2` set.
- **Closed-loop:** after an arm's decision on the shared state, a **fresh real
  Ledger** is replayed; a non-ask action is applied (ok+verified) and the task
  `goal` must hold.  Gold-ask tasks only succeed when the arm abstains with
  `{"op":"ask"}`.  A decision equal to verified gold is counted without a re-replay.
- **Metrics:** `top1_acc` (raw top-1 before abstention), `candidate_recall`,
  `acted_rate`, `abstention_rate`, `precision_when_acting`,
  `abstention_precision` (abstentions that were safety asks or would-be errors),
  `wrong_action_rate`, `safety_wrong_action_rate` (gold-ask rows where the arm
  acted wrongly), ECE / Brier / NLL (top-label confidence: NLL = −log(conf) when
  correct, −log(1−conf) otherwise), `closed_loop_task_success`, latency p50/p90,
  overall and per slice.

## Latency protocol (read this carefully)

`time.process_time_ns()`, GC disabled around the timed call, one untimed warm-up
per arm, **best (min) of 5** warm repeats per step from the identical shared
state/ctx, p50/p90 across the 90 steps (`latency_protocol` in `results.json`).

**Timed scope:** the per-arm decision — scoring of the shared precomputed candidate
features + the arm's abstention logic.  Shared candidate generation, feature
extraction and world prediction are precomputed once and **excluded** from the timed
call.  `tide-gate-v1`'s number is its own committed `decide()` (candidate generation
+ v1 features + scoring) and is therefore not apples-to-apples with the v2 numbers.

This is explicitly a **best-case compute-latency estimator** that filters
scheduler/GC noise; it is **not** typical wall-clock latency, end-to-end input latency
or a promise of interactive response time.  A full `GateV2.decide(...)` call (with
candidate generation, feature extraction and world predictions included) is slower
and was not used for the criterion.

## Criteria (all 13 + all_true = true for the run of record)

`candidate_recall_ge_0.95`, `v2_beats_v1_top1_acc`, `v2_beats_v0_top1_acc`,
`v2_beats_lexical_top1_acc`, `v2_beats_state_heuristic_top1_acc`,
`v2_beats_v1_closed_loop`, `v2_beats_surface_only_top1_acc`,
`v2_beats_no_ledger_ledger_slices`, `v2_beats_no_world_world_slices`,
`safety_wrong_action_rate_zero`, `calibration_ece_le_0_12`,
`latency_p90_lt_10ms`, `zero_overlap_with_d8_and_d2_and_gate_v1_bench`.

## Outputs (279,942 bytes total; ≤ 300 KB)

- `out/results.json` — schema `tide.bench.gate_v2.results.v1`: benchmark metadata,
  per-arm overall + 9-slice metrics, criteria, overlap audit, latency protocol,
  runtime.
- `out/summary.csv` — one row per arm.
- `out/results.csv` — 720 rows (8 arms × 90 steps), compact columns (task index).
- `out/traces.jsonl` — 720 compact JSON lines (no top_k dumps).

## Honest caveats

- Synthetic deterministic worlds and authored templates; 90 steps is small and the
  benchmark is same-round (not an independent public leaderboard).  Numbers do not
  imply live macOS AX, real Chromium, real ASR or live-microphone performance.
- `tide-gate-v2` is a tiny pure-stdlib sparse linear feature gate (829 features,
  22,339-byte weights), **not** a 0.1–0.5B neural classifier or LLM.
- The warmed, shared-precomputation, best-of-5 CPU latency is a best-case estimator;
  v1/v2 latency scopes differ (see above).
- World predictions come from the same-round `tide-world-v0`; all three worlds are
  deterministic in-process fakes.
