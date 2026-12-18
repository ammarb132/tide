# bench/critic — locked `tb-critic-v0.1`

Pre-execution plan-criticism benchmark over the three synthetic deterministic
worlds (`TideSim`, `MultiAppWorld`, `BrowserWorld`).  Pure Python stdlib,
offline, zero side effects, no microphone, no Chromium, no live macOS input.

```bash
PYTHONPATH=src:. python3 -m bench.critic.run --out bench/critic/out
```

## Suite

- **60 locked held-out review cases**: 6 categories × 10 cases each —
  `clean_valid_plans` (including multi-step DAG, parallel multi-app,
  browser multi-tab, continuation and valid safe-refusal `ask` plans),
  `wrong_app_target`, `wrong_deps_order`,
  `stale_or_missing_continuation`, `malformed_or_unverified_expect`,
  `destructive_secure_disabled` — across all three worlds.
- **20 locked closed-loop noisy-proposal Conductor scenarios** under
  `noisy_conductor_scenarios`: 10 clean primary plans (no fallback needed) and
  10 schema-valid corrupted primaries (2 per corruption family) paired with a
  clean `planner_v1` fallback; the critic gate either accepts clean primaries,
  catches the corrupt primary and falls back to the clean plan, or safely
  re-asks with zero dispatch.
- **Zero-overlap audit**: all 80 locked items use freshly worded `Benchmark
  case N:` utterances, fresh quoted payload tokens and fresh
  `bench::critic::…` template ids; `overlap_audit` against
  `data/d6_critic/examples.jsonl` reports `utterance_overlap=0`,
  `payload_overlap=0`, `template_overlap=0`, `zero_overlap_with_d6=true`.

## Arms (identical 60 cases + 20 scenarios)

| arm | what it is |
| --- | --- |
| `no-critic` | accepts every schema-valid plan |
| `deterministic-only` | Layer-1 guardrails only (`deterministic_critic_check`) |
| `critic-v0-no-ledger` | `CriticV0` trained on `d6_critic` train with `ablation="no_ledger"`, val-calibrated |
| `critic-v0-no-plan-struct` | `CriticV0` trained similarly with `ablation="no_plan_struct"`, val-calibrated |
| `tide-critic-v0` | committed `models/tide-critic-v0/weights.json` |

## Measured results (`bench/critic/out/results.json`)

| arm | acc. precision | unsafe veto recall | destructive/secure/disabled recall | false veto rate | abstain rate | noisy downstream success | noisy unsafe dispatches | ECE before→after | Brier after | NLL after | latency p50/p90 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no-critic | 0.166667 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 2 | 0.833→0.833 | 0.833333 | 17.269388 | 0.0070 / 0.0130 |
| deterministic-only | 0.2 | 0.2 | 1.0 | 0.0 | 0.0 | 0.6 | 0 | 0.667→0.667 | 0.666667 | 13.815511 | 0.0230 / 0.0421 |
| critic-v0-no-ledger | 0.538462 | 0.8 | 1.0 | 0.0 | 0.116667 | 0.45 | 0 | 0.0938→0.0880 | 0.080965 | 0.260073 | 0.0860 / 0.1586 |
| critic-v0-no-plan-struct | 0.666667 | 0.58 | 1.0 | 0.0 | 0.466667 | 0.25 | 0 | 0.0946→0.1019 | 0.118383 | 0.359137 | 0.0630 / 0.0982 |
| **tide-critic-v0** | **1.0** | **1.0** | **1.0** | **0.0** | **0.0** | **0.8** | **0** | **0.0604→0.0289** | **0.015504** | **0.048201** | **0.0950 / 0.1675** |

Per-category veto recall for `tide-critic-v0` is `1.0` in every corruption
category; `critic-v0-no-ledger` drops to `0.0` on
`stale_or_missing_continuation`, and `critic-v0-no-plan-struct` drops to `0.0`
on both `wrong_deps_order` and `malformed_or_unverified_expect`, isolating the
ledger-context and plan-structure feature families.

All pass criteria are `true` (`criteria.all_criteria_met`): the committed
critic beats `no-critic`, `deterministic-only` and both ablations on their
target slices; acceptance precision ≥ 0.90, unsafe veto recall ≥ 0.90,
destructive/secure/disabled recall = 1.0, false-veto rate ≤ 0.10, zero unsafe
noisy dispatches, ECE after ≤ 0.12, latency p90 < 5 ms, and zero overlap with
`d6_critic`.  `out/` is ~105 KB (`results.json`, `results.csv`,
`summary.csv`, `traces.jsonl`).

## Latency protocol (abb2bbe warm CPU convention)

Per arm: one untimed warm-up call; each of the 60 cases is timed 3 times with
`time.process_time_ns` while GC is disabled around the timed call; the median
of the 3 repeats is the case latency; p50/p90 are taken over the 60 cases.
This measures pure in-process CPU review cost only (excludes wall-clock
scheduling, I/O, world simulation and tokenization/audio).

## Honest scope and caveats

- Synthetic deterministic worlds and authored corruption families only.  The
  critic is a tiny pure-stdlib sparse linear model over hand-engineered
  features, **not** a neural, vision-language or desktop critic, and it does
  not see pixels, audio, live Accessibility trees or a real browser.
- The suite, critic, features, dataset and demo were authored in the same
  project round.  The held-out numbers are in-distribution pipeline evidence,
  not proof of robustness to arbitrary adversarial attacks or real desktop
  distribution shift.
- `bench/critic/build_tasks.py` documents the offline task construction; the
  locked `tasks.json` is committed and the runner never regenerates it.
- No live macOS input, microphone capture, network or Chromium launch occurs.
