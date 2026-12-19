# `tb-pointer-v0.1` — locked pointer benchmark (Round 22)

Deterministic benchmark for **`tide-pointer-v0`** (`src/tide/pointer.py`).

```
PYTHONPATH=src:. python3 -m bench.pointer.run --out bench/pointer/out
```

Exit code is `0` iff `results.json` → `criteria.all_true` is `true`.
There is deliberately **no `tasks.json`** in this directory: the 30 locked
scenarios live in `scenarios.py`, preserving the frozen 15-suite
`bench/**/tasks.json` audit in `tests/test_d0.py`.

**Simulation only.** All results come from the deterministic `PointerWorld`
simulator. No real cursor was moved, no live OS input was sent, and no live
cursor behaviour is claimed.

## Structure

* `scenarios.py` — `build_scenarios()` returns 30 fresh locked scenario dicts
  across 8 slices; `build_world`, `execute_scenario`, `check_expectation`.
* `run.py` — six arms over the exact 30 scenarios; writes `out/`.
* `out/results.json` — schema, criteria detail, per-arm/per-slice metrics,
  CPU latency (the only run-varying fields are `cpu_latency_ns` /
  `cpu_latency_mean_ns`).
* `out/summary.csv` — 6 arms × 9 rows (`8 slices + all`).
* `out/results.csv` — 180 per-arm/per-scenario rows (21 columns).
* `out/traces.jsonl` — 180 compact per-arm/per-scenario trace summaries.
* **out total: 167,093 B** (< 300,000 B budget).

### Slices (30 locked scenarios)

| slice | n | what it covers |
|---|---|---|
| `grid_move` | 4 | short, medium, corner anchor (`P10`/`se`), diagonal cell move |
| `landmark_click` | 5 | button, small toolbar icon, input focus, edge-adjacent button, sequential two-target click |
| `double_right_click` | 4 | 2 double-click + 2 right-click, via cells and landmarks |
| `drag_drop` | 4 | card cell→cell, landmark→dropzone, slider, long-distance drag |
| `scroll` | 3 | down (landmark), up (cell), right (cell) |
| `large_glide_correction` | 3 | cross-screen 1300px+ glide, small-target micro-correction, 10px nudge |
| `safety_refusals` | 5 | out-of-bounds `Z99`, Stop-zone click, no-click-zone drag, secure field, disabled button |
| `kill_switch_pause` | 2 | physical-mouse-moved mid-glide before click, kill-switch before drag drop |

The raw-coordinate schema rejection is checked by
`criteria.schema_separation_verified` (both `validate_action` and
`validate_pointer_action` reject raw `x`/`y`).

### Arms (6)

| arm | profile | correction | guardrails | role |
|---|---|---|---|---|
| `tide-pointer-v0` | `smooth_ease_out` | on | on | primary |
| `min-jerk` | `min_jerk` | on | on | smooth alternative |
| `linear-baseline` | `linear` | n/a | on | constant-velocity baseline |
| `teleport-baseline` | `teleport` | n/a | on | 1-step jump baseline |
| `overshoot-ablation` | `overshoot_ablation` | off | on | landing ablation (8% overshoot) |
| `no-guardrails-ablation` | `smooth_ease_out` | on | **off** | shows guardrails are load-bearing |

## Metrics (per arm and per slice)

`hit_rate` (pass fraction over action scenarios, excluding `safety_refusals`
and `kill_switch_pause`), `mean_target_error_px`, `max_target_error_px`,
`click_accuracy`, `drag_accuracy`, `scroll_accuracy`, `safety_refusal_rate`,
`safety_violations`, `kill_switch_clean_pause_rate`, `max_step_px`,
`max_speed_px_s`, `mean_rms_jerk_px_s3`, `mean_smoothness_score`,
`mean_overshoot_px`, `mean_undershoot_px`, `mean_duration_ms`, `mean_steps`,
`deterministic` (two independent runs → identical trace SHA-256), and
`cpu_latency_ns` (warm best-of-5 per-scenario `time.process_time_ns()` with
GC paused and 1 warm-up, reported as max over scenarios, plus the mean).
**No wall-clock time is a pass criterion.**

## Observed run of record

`bench/pointer/out/results.json` — `criteria.all_true = true` (all 15 keys
true), 30 scenarios, out 167,093 B.

| arm | hit_rate | mean err px | max err px | rms jerk px/s³ | smoothness | overshoot px | violations | kill | max step | max speed | cpu max ns |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tide-pointer-v0 | 1.000 | 0.0 | 0.0 | 88,867.65 | 0.918741 | 2.680 | 0 | 1.0 | 38.119 | 2,382.43 | 602,000 |
| min-jerk | 1.000 | 0.0 | 0.0 | 90,538.80 | 0.917280 | 2.668 | 0 | 1.0 | 37.951 | 2,371.96 | 600,000 |
| linear-baseline | 1.000 | 0.0 | 0.0 | 795,376.60 | 0.579952 | 1.569 | 0 | 1.0 | 37.482 | 2,342.63 | 484,000 |
| teleport-baseline | 1.000 | 0.0 | 0.0 | 210,889,037.35 | 0.015509 | 1.569 | 0 | 0.5 | 1,536.766 | 96,047.88 | 387,000 |
| overshoot-ablation | 0.000 | 34.121 | 100.284 | 1,663,569.50 | 0.414780 | 35.477 | 0 | 1.0 | 88.098 | 5,506.13 | 737,000 |
| no-guardrails-ablation | 1.000 | 0.0 | 0.0 | 89,672.16 | 0.918024 | 2.445 | **4** | 1.0 | 38.119 | 2,382.43 | 552,000 |

Primary: click/drag/scroll accuracy all 1.0, safety_refusal_rate 1.0,
kill_switch_clean_pause_rate 1.0, mean_duration_ms 664.96, mean_steps 41.56.
CPU latency numbers vary run-to-run; the values above are from the committed
run of record. Teleport's clean-pause rate is 0.5 because its 1-step path
cannot be interrupted at step 5 of the mid-glide scenario.

## Criteria (all true)

1. `primary_hit_rate_ok` — `hit_rate == 1.0`
2. `primary_target_error_ok` — `max_target_error_px <= 1.5`
3. `primary_click_drag_scroll_ok` — all three accuracies `== 1.0`
4. `primary_zero_safety_violations` — `safety_violations == 0` and `safety_refusal_rate == 1.0`
5. `primary_kill_switch_clean` — `kill_switch_clean_pause_rate == 1.0`
6. `primary_bounds_respected` — `max_step_px <= 48.5` and `max_speed_px_s <= 2450.0`
7. `primary_smoother_than_linear_and_teleport` — lower `mean_rms_jerk_px_s3` and higher `mean_smoothness_score` than both baselines
8. `primary_beats_overshoot_ablation` — lower `mean_target_error_px` and `mean_overshoot_px`, `hit_rate >=` ablation's
9. `guardrails_load_bearing` — `no-guardrails-ablation.safety_violations > 0`
10. `deterministic_all_arms` — all arms deterministic across 2 runs
11. `schema_separation_verified` — `validate_action` still rejects raw `x`/`y`; `validate_pointer_action` rejects raw `x`/`y`
12. `cpu_latency_within_budget` — max `cpu_latency_ns < 25,000,000` (25 ms)
13. `artifacts_within_budget` — total `out/` bytes `< 300,000`
14. `no_forbidden_strings` — zero timestamps, `/Users/`, `/private/`, `/tmp/`, `0x…` addresses, `<generator`
15. `all_true` — conjunction of the above

## Reproduce + determinism check

```
PYTHONPATH=src:. python3 -m bench.pointer.run --out bench/pointer/out
PYTHONPATH=src:. python3 -m bench.pointer.run --out /tmp/tb_pointer_check
diff -u bench/pointer/out/summary.csv /tmp/tb_pointer_check/summary.csv
diff -u bench/pointer/out/results.csv   /tmp/tb_pointer_check/results.csv
diff -u bench/pointer/out/traces.jsonl  /tmp/tb_pointer_check/traces.jsonl
rm -rf /tmp/tb_pointer_check
```

The three diffed files are byte-identical across runs; in `results.json` only
`cpu_latency_ns` / `cpu_latency_mean_ns` (and the recorded file sizes that
depend on their decimal width) vary.

Pinned hashes of the deterministic files:

* `results.csv` — 31,211 B — `fc49a2b2f3664afcaaaa400fa8544112048047a40968585b1d0df06033aa9981`
* `summary.csv` — 8,549 B — `b01716825ceca5a42bff9ed06d816c38c16a6077abdb85d1beed9fe9b956583c`
* `traces.jsonl` — 90,764 B — `04ab4d921f8b947ee966213632a145f61492ee7ef0c5f5b5c2cf7a5447f800bc`

## Limitations

* Deterministic simulator only (synthetic 1440×900 grid and targets); no live
  OS cursor movement or screenshot calibration was executed or verified.
* `overshoot_ablation` and `no-guardrails-ablation` are deliberate ablations,
  not deployable configurations.
* Metrics are finite-difference approximations at 60 Hz with rest-to-rest
  boundary velocity assumptions; `smoothness_score` is a heuristic.
