# Locked held-out benchmark `tb-verifier-v0.1`

`bench/verifier/tasks.json` is a locked suite of **72 held-out transition
scenarios** (12 per category across six categories), spanning **all three
deterministic worlds** (24 scenarios each: `TideSim`, `MultiAppWorld`, and
`BrowserWorld` over `FakeBrowserTransport`). Its `scenario_id`s use the
`tbv01:` namespace and its payloads use the separate `tb########-quasar`
bank, strictly disjoint from `data/d3_verifier` ids/payloads.

Every scenario is replayed on a **fresh real `Ledger`** for each of the four
arms, so all arms see exactly the same before/after snapshots, real
`tide.delta.v0`, real `tide.event.v0` records, and outcome:

| Category | Count | Label | Content |
| --- | ---: | ---: | --- |
| `clean_verified` | 12 | 1 | valid action transitions, mix of `expect` and `expect=None` |
| `benign_external_concurrent` | 12 | 1 | action succeeds on surface A while unrelated surface B gets an external event |
| `noop_silent_failure` | 12 | 0 | real failed no-ops and silent false-ok unchanged transitions |
| `wrong_target_or_effect` | 12 | 0 | real `changed=True` transitions with the wrong page/app/placement/direction/text for the intended action |
| `expect_mismatch` | 12 | 0 | real `ok=True`, `changed=True` action with a false declarative `expect` |
| `stale_regression_external` | 12 | 0 | external-only stale changes (zero `action:*` events) and same-surface external clobber/reverts |

## Arms

1. `deterministic-digest` — digest-only fallback (`ok` and `delta.changed`, or
   `ok` for `wait`/`ask`/`done`).
2. `deterministic-expect-fallback` — evaluate declarative `expect` if present,
   otherwise digest fallback (mirrors `LedgerExecutor`'s deterministic path).
3. `verifier-v0-no-expected-diff` — `VerifierV0` **retrained at benchmark time**
   on `data/d3_verifier` `train` with `ablation="no_expected_diff"` (all
   `expected_*` features and primary-match/mismatch op crosses stripped),
   calibrated only on `val`; no benchmark labels are used for training or
   threshold selection.
4. `tide-verifier-v0` — the committed
   `models/tide-verifier-v0/weights.json` (deterministic SHA-256
   `ffda37611eaa1717dcf7fa27e4fba5520f72215460f791d2749e6652837a1bd5`).

## Observed run of record (`bench/verifier/out/`)

Generated with `PYTHONPATH=src:. python3 -m bench.verifier.run --out
bench/verifier/out` (output files total **150,084 bytes**, ≤ 350 KB):

| arm | raw acc | F1 | false verified rate | abstention | precision deciding | false verified deciding | ECE | Brier | p90 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `deterministic-digest` | 0.500000 | 0.571429 | 0.750000 | 0.000000 | 0.500000 | 0.600000 | 0.500000 | 0.500000 | 0.006591 |
| `deterministic-expect-fallback` | 0.666667 | 0.666667 | 0.500000 | 0.000000 | 0.666667 | 0.500000 | 0.333333 | 0.333333 | 0.011621 |
| `verifier-v0-no-expected-diff` | 0.916667 | 0.880000 | 0.083333 | 0.000000 | 0.916667 | 0.153846 | 0.057829 | 0.060115 | 0.031529 |
| `tide-verifier-v0` | **1.000000** | **1.000000** | **0.000000** | 0.000000 | **1.000000** | **0.000000** | **0.009066** | **0.000444** | **0.028580** |

Per-category raw accuracy (`tide-verifier-v0` vs baseline/ablation):

| category | digest | expect fallback | no-expected-diff ablation | tide-verifier-v0 |
| --- | ---: | ---: | ---: | ---: |
| `clean_verified` | 1.000000 | 1.000000 | 0.833333 | 1.000000 |
| `benign_external_concurrent` | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `noop_silent_failure` | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `wrong_target_or_effect` | 0.000000 | 0.000000 | 0.666667 | **1.000000** |
| `expect_mismatch` | 0.000000 | 1.000000 | 1.000000 | 1.000000 |
| `stale_regression_external` | 0.000000 | 0.000000 | 1.000000 | 1.000000 |

Criteria in `results.json` (all `true`):

- model accuracy gain over digest: **+0.500000** (required ≥ 0.20);
- model false-verified rate **0.0** < digest **0.75**;
- model accuracy gain over deterministic-expect fallback: **+0.333333**
  (required ≥ 0.15);
- model beats `no_expected_diff` ablation on `wrong_target_or_effect`:
  **1.000000 vs 0.666667** (+0.333333);
- precision when deciding **1.0** ≥ raw accuracy **1.0**;
- false-verified when deciding **0.0** ≤ 0.05;
- latency p90 **0.028580 ms** < 10 ms.

`summary.csv` contains every per-arm overall/category metric row;
`results.csv` has all 288 per-scenario arm decisions; `traces.jsonl` has the
compact per-scenario expected diff, checks, and four arm decisions. The
committed `bench/verifier/out/` is the run of record.

## Reproduce

```bash
PYTHONPATH=src python3 -m tide.generate_verifier data/d3_verifier 0
PYTHONPATH=src python3 -m tide.verifier train --data data/d3_verifier/examples.jsonl --out models/tide-verifier-v0 --seed 0
PYTHONPATH=src:. python3 -m bench.verifier.run --out bench/verifier/out
```

## Honest limits

The 72 scenarios, payloads, generator and model were authored in the same
round. Every world is deterministic synthetic (`TideSim`, `MultiAppWorld`,
`BrowserWorld` with `FakeBrowserTransport`); there are no live macOS AX trees,
real Chromium pages, human traces or out-of-distribution desktop tasks here.
The benchmark is small and in-family; perfect scores are a pipeline sanity
check on these locked synthetic transitions, not a claim of real-desktop
reliability. The verifier is a 119-feature sparse linear scorer, not a neural
VLM. Latency figures are in-process stdlib milliseconds on this host and are
not a neural-inference benchmark.
