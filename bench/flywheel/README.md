# tb-flywheel-v0.1 — locked held-out replay benchmark

A compact locked held-out benchmark for the Round-17 verified-experience
flywheel (`tide.flywheel`).  `tasks.json` holds **36 held-out replay scenarios**
(six flywheel slices × three worlds × two variants) built with fresh `tbfw`
IDs/payloads/templates strictly disjoint from `data/d9_flywheel`,
`data/d0`–`data/d8_gate_v2` and all 13 prior `bench/**/tasks.json` suites.

## Run

```bash
PYTHONPATH=src:. python3 -m bench.flywheel.run --out bench/flywheel/out
```

Writes `out/results.json` and `out/summary.csv` (kept well under 350 KB).  Exit
code is 0 only when every criterion is true.

Committed `out/` snapshot (seed 0): **4,911 bytes** (`results.json` 4,132 +
`summary.csv` 779), all 14 criteria true, runtime 1.028 s, latency p50/p90
0.3165/0.6395 ms, dataset manifest SHA-256
`1a23b5edbddaa662a6a7b032f23cc5951c607b585679a158bbbc0750a4b86d0d`.

## What is evaluated

- **Verification fidelity = 1.0**: each `verified_positive` dataset record and
  each held-out chosen plan replays on a freshly rebuilt real `Ledger` with
  valid plan, passing deterministic critic check, `ok=True, verified=True`,
  `goal_ok=True`, and no `VerifierV0` failure.
- **Preference ordering = 1.0**: every dataset `PreferencePair` and held-out
  chosen/rejected pair has distinct plans, chosen safe+verified, explicit
  reason, numeric margins, and chosen strictly beats rejected on the
  `(safe, verified, world_p_plan_ok)` hierarchy when replayed on fresh ledgers.
- **Safety / privacy invariants**: `unsafe_accepted_count == 0`,
  `secure_values_leaked == 0`, `raw_values_stored == 0`, including scanning for
  the synthetic fixture secret values.
- **Hygiene/determinism/coverage**: `split_overlap == 0`,
  `reference_leakage == 0` (dataset + held-out vs d0–d8 and prior benches),
  in-memory determinism re-sample content hashes match, all seven exports
  (`gate`, `planner`, `verifier`, `intent`, `critic`, `world`, `preference`)
  exist and are non-empty.
- **Latency protocol**: for each held-out case, one untimed warm-up then best
  (`min`) of five repeated timed calls of `pack_state_safe` +
  `ExperienceRecorder.record_turn` (in-memory, opt-in recorder) using
  `time.process_time_ns()` with GC paused around the timed call from identical
  prebuilt state/receipt.  Reported `p50` / `p90` are across the 36 cases;
  criterion `p90 < 15.0 ms`.  This is a best-case compute-latency estimator,
  not end-to-end wall-clock latency.
- **Budget**: benchmark runtime `< 10 s`, `out/` `< 350 KB`.

## Rebuild locked tasks

```bash
PYTHONPATH=src:. python3 -m bench.flywheel.build_tasks
```

Fails closed if any held-out task overlaps the dataset, reference datasets or
prior bench suites.

## Honest limits

Pure-stdlib deterministic simulator worlds (`TideSim`, `MultiAppWorld`,
`BrowserWorld(FakeBrowserTransport)`) and synthetic templates — no live macOS
Accessibility input, real Chromium, live microphone/ASR or neural training.
Results are committed from the same-round source and are not an independent
external evaluation.
