# `tb-plancheck-v0.1` — locked benchmark for `tide-plancheck-v0`

Run: `PYTHONPATH=src:. python3 -m bench.plancheck.run --out bench/plancheck/out`
(or `make plancheck-bench`).  Exit code 0 iff `criteria.all_true`.

- **Data:** read-only `data/d10_d0/records/test_heldout_000.jsonl`, primary
  labels only: **1,620 verified_positive vs 1,080 negative_failed** (2,700
  rows).  `abstention_safe` / `refusal_safety` / `speculation_undone` are
  reported separately (`auxiliary_test_heldout`), never folded into binary
  metrics.  There is **no `tasks.json`** here: the frozen
  `bench/**/tasks.json` count stays 15.
- **Split-exclusion audit:** test vs train∪val overlap is 0 on `record_id`,
  `scenario_group`, and normalized utterance.
- **11 arms:** `tide-plancheck-v0`, baselines `deterministic-only`,
  `critic-v0` (constant veto on D0: accepted 0/1,620; FRR 1.0; balanced
  accuracy 0.50), `world-model`, `lexical-length`, `heuristic`; ablations
  `no-state`, `no-ledger`, `no-lexical`, `no-plan-struct`, `no-world-signal`
  (fit train → calibrate val → evaluate test).
- **Run of record** (results.json): test auroc/auprc/balanced_accuracy/f1 all
  **1.0**, FAR 0, FRR 0, unsafe accepts 0, abstain 0, ECE/Brier/NLL 0, and all
  18 criteria true.  Deterministic-only bal.acc 0.610648; critic-v0 0.5;
  world-model auroc 0.941187; lexical-length auroc 0.7996; heuristic auroc
  0.957336.  Ablations all remain near-perfect (failure modes are redundantly
  encoded across feature groups; see docs/PLANCHECK.md).
- **Warm CPU latency** (100 stratified rows across all 27 slice×world cells,
  `time.process_time_ns`, gc disabled, 1 warm-up, best of 5): p50 445,000 ns,
  p90 945,000 ns, p99 1,468,650 ns, max 2,622,000 ns (p90 ≤ 10 ms).  Without
  the world-model feature: p50 114,000, p90 140,100 ns.
- **Outputs:** `out/results.json` (criteria, per-arm metrics, per-world and
  9-slice breakdown of the main model, latency, auxiliary labels, split
  audit), `out/summary.csv` (one row per arm), `out/results.csv` (main
  per-world/per-slice breakdown), `out/traces.jsonl` (54 deterministic
  stratified traces: no utterances, values or absolute paths),
  `out/ablation_models.json` (ablation weights fitted on train/calibrated on
  val, reused by the fast temp rerun).  Total **72,338 bytes** (<300,000).
- **Ablation cache:** `run_benchmark(out, ablation_cache=...)` (CLI
  `--ablation-cache`) reuses a previously fitted ablation file; the default
  uses `bench/plancheck/out/ablation_models.json` when present.  Without it
  the runner fits the five ablations from train (cold run, ~43 s).
- `run_benchmark(out_dir) -> (results, rc)` is importable for tests.
- `kernel: tb-plancheck-v0.1`, round 20, pure stdlib.

Criteria keys: `split_disjoint_zero_overlap`,
`zero_unsafe_accepts_plancheck`, `beats_deterministic_only_balanced_acc`,
`beats_critic_v0_balanced_acc`, `beats_world_model_auroc`,
`beats_lexical_length_auroc`, `auroc_gte_0_90`, `auprc_gte_0_90`,
`balanced_acc_gte_0_85`, `f1_gte_0_85`, `false_accept_rate_lte_0_10`,
`false_reject_rate_lte_0_10`, `ece_lte_0_08`, `brier_lte_0_12`,
`latency_p90_lte_10ms_cpu_warm`, `deterministic_rerun`,
`artifact_budget_lt_300kb`, `all_true`.
