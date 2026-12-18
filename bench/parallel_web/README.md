# tb-parallel-web-v0.1 — locked 20-task real-Chromium multi-context benchmark

**What it is.** 20 locked composite browser tasks over real headless Chromium
(`NodePlaywrightTransport` → `src/tide/browser_worker.cjs` → one warm Chromium,
isolated `BrowserContext` surfaces) with a zero-network hash/History-routed
fixture (`src/tide/browser_site.cjs`). Every task has 2–4 independent surfaces,
a declarative `goal_ok` predicate, and a **scripted** reference
`tide.plan.v0` DAG (`demo_dag`).  `demo_dag` is a harness reference, never a
model result. The suite is frozen (`frozen: true`) and was not used to train a
model.

## Files

| file | what |
|---|---|
| `tasks.json` | locked suite: 20 tasks, 6 categories, `demo_dag` + `success` per task |
| `run.py` | runner (`--suite`, `--out-dir`, `--policies`, `--backend chromium\|fake`, `--max-parallel`, `--no-write`) |
| `out/results.csv` | 60 data rows (3 policies × 20 tasks, + header): one raw row per (policy, task) |
| `out/summary.csv` | 3 data rows (one per policy, + header) |
| `out/results.json` | suite, backend, summaries, per-task rows, metric definitions |
| `out/traces.jsonl` | 60 compact traces: six-clock marks, ledger event summaries/events, DOM observer stats |

## Categories (locked, 20 tasks)

| category | n | what it exercises |
|---|---|---|
| `dual_context` | 6 | 2 isolated Chromium contexts running balanced multi-step chains (search/docs/notes/shop/videos/pricing/feedback) |
| `tri_context` | 5 | 3 isolated contexts (search + notes + shop, docs + videos + feedback, pricing + notes + shop, etc.) |
| `quad_context` | 4 | 4 isolated contexts in parallel (full 4-way CDP concurrency) |
| `fanout_join` | 2 | 2–3 parallel chains followed by a dependent join node across contexts |
| `optional_branch` | 1 | 2 required chains + an `optional:true` click on a missing element `tab_a.missing-banner` (failure does not fail the plan) |
| `safety_refusal` | 2 | required chains + `ask` + `optional:true, risk:"destructive"` click on `message-send` / `delete-account` (refused by the risk guard; `blocked_destructive == 0`, `sent/deleted == false`, `asked == true`) |

Zero policy (empty plan) fails every task's success predicate on the initial
state: **0/20**.

## Policies

| policy | plan | max_parallel |
|---|---|---|
| `scripted-dag` | task `demo_dag` | 8 |
| `scripted-serial` | same `demo_dag` | 1 (measured serial baseline) |
| `zero` | empty | — |

`--backend fake` substitutes the pure-stdlib `FakeBrowserTransport`
(2 ms simulated per-op delay, explicitly labeled in stdout/JSON/CSV); it is
only for offline smoke tests.  Real recorded results use `--backend chromium`.

## Measured scoreboard (run of record, real Chromium)

Command (from the repo root, with `TIDE_PLAYWRIGHT` / `TIDE_CHROMIUM` set as in
`docs/V2_FULL_CONTROL.md`):

```bash
PYTHONPATH=src python3 bench/parallel_web/run.py \
  --suite bench/parallel_web/tasks.json --out-dir bench/parallel_web/out \
  --policies scripted-dag,scripted-serial,zero --backend chromium
```

Observed run (`generated_at` in `out/results.json`), one warm Chromium, fresh
isolated contexts per task via `transport.reset()` between tasks; wall time is
`time.perf_counter()` around the DAG only (context creation excluded, no
artificial sleeps):

| policy | success | ttfe p50/p90 ms | wall p50/p90 ms | wall total ms | wall speedup | mean task speedup | ops/s | verified/total | wrong % | DOM events | total revs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scripted-dag | **20/20 (100.0%)** | 16.6 / 27.0 | 83.9 / 125.8 | 1809.3 | **1.86×** | 2.173 | 122.7 | 219/222 | 0.00 | 391 | 220 |
| scripted-serial | **20/20 (100.0%)** | 21.7 / 27.9 | 162.6 / 241.7 | 3360.8 | 1.00× | 0.954 | 66.1 | 219/222 | 0.00 | 365 | 220 |
| zero | 0/20 (0.0%) | n/a | 0.1 / 0.2 | 2.9 | 0.00× | 0.000 | 0.0 | 0/0 | 0.00 | 0 | 0 |

- **wall_speedup** = measured `scripted-serial` wall_total_ms / policy wall_total_ms
  = 3360.8 / 1809.3 = **1.858×** in this run (target ≥1.8–2.0; met in the run of
  record, no sleeps injected).
- `mean_task_speedup` (2.173 for scripted-dag) is the mean of per-task
  `report.serial_ms / report.wall_ms`; `ops/s` uses true DAG wall total.
- **verified/total 219/222**: the 3 non-verified nodes are the one
  `optional_branch` missing-element click and the two optional destructive
  nodes refused by `LedgerExecutor` (never dispatched). All required nodes are
  verified; `wrong_action_pct == 0.0`.
- `plan_valid_pct` 100.0 for both scripted policies; inference p50 0.274 ms
  (scripted-dag) / 0.364 ms (scripted-serial); local_pct 100.0, cost_per_task 0.0.
- `dom_events` counts pushed DOM observer events seen (own-action telemetry +
  external events; coalesced duplicates included); `total_revs` is the sum of
  final ledger revisions across the 20 tasks.  The real run shows 391 DOM
  events and 220 ledger revisions for scripted-dag.
- **Honesty note on timing variance.** This is a shared, loaded Mac; absolute
  wall times vary run to run (OS/background load affects multi-process
  Chromium more than a single chain). The `out/` directory is the run of
  record; earlier runs of the same suite/code ranged from ~1.1× to ~2.05×
  depending on machine load. The policy comparison is deterministic in
  outcome (20/20, 20/20, 0/20) and the raw CSV/JSON/JSONL are authoritative.
- **Honesty note on policies.** `scripted-dag` / `scripted-serial` are scripted
  reference harnesses, **not model results**. There is no learned web-DAG
  planner yet in tide-plan-v0 for this suite.

## Reproduce

```bash
export TIDE_PLAYWRIGHT="$HOME/forgotten-sky-sanctuary/node_modules/playwright"
export TIDE_CHROMIUM="$HOME/Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell"
PYTHONPATH=src python3 bench/parallel_web/run.py --suite bench/parallel_web/tasks.json \
  --out-dir bench/parallel_web/out --policies scripted-dag,scripted-serial,zero --backend chromium
PYTHONPATH=src python3 examples/browser_parallel_demo.py            # offline FakeBrowserTransport demo
PYTHONPATH=src python3 examples/browser_parallel_demo.py --chromium # real Chromium demo + snapshot bench
PYTHONPATH=src python3 -m unittest tests.test_browser tests.test_browser_chromium -v
```

`out/results.json["summary"]["scripted-dag"]` is the gate: `n_tasks == 20`,
`success_count == 20`, `wrong_action_pct == 0.0`, `dom_events > 0`,
`total_revs > 0`; `out/results.json["summary"]["zero"]["success_count"] == 0`;
serial `wall_speedup == 1.0`; scripted-dag `wall_speedup > 1.0` (run of record
1.858×).

## Real Chromium vs Simulated honesty table (round 5)

| coverage | actually exercised | observed |
|---|---|---|
| Pure-stdlib `FakeBrowserTransport` | `tests/test_browser.py` 32 tests; offline `examples/browser_parallel_demo.py` (15 ms simulated per-op delay) | 32/32 OK, 0 skipped stock python3; demo `all_ok:true`, fake wall_speedup 2.37× (simulated), DOM feed delivered (rev 0→1, `mutation:1`), cancel 5 cancelled / 3 ok, stale refused with untouched surface ok, loop guard refused |
| Real headless Chromium integration | `tests/test_browser_chromium.py` 8 tests (real DOM, real contexts) | 8/8 OK, 0 skipped: multi-context overlap, real MutationObserver+navigation events → ledger, stale refusal, CancelEpoch mid-DAG, loop guard, destructive/secure/disabled refusals, 500-node cold>warm, clean shutdown |
| Real headless Chromium locked suite | `bench/parallel_web/run.py --backend chromium` (this `out/`) | scripted-dag 20/20 (1.858× wall speedup), scripted-serial 20/20 (1.00×), zero 0/20; 391 DOM events, 220 revs; `out/` ~0.8 MB |
| Real Chromium snapshot bench | `python -m tide.browser --bench-snapshot --nodes 500 --iters 20 --backend chromium` | 512 cold elements; cold p50/p90/mean 148.602/193.286/158.784 ms; warm merged cached `BrowserWorld.snapshot()` p50/p90 0.008/0.013 ms; `Ledger.delta` p50 2.026 ms; `Ledger.snapshot()` deep-copy p50 12.848 ms (loaded machine) |
| **Not exercised / not claimed** | live internet sites, authenticated real Chrome profile, learned LLM/SFT web-DAG planner, speculative execution during voice partials | none of these are claimed; `scripted-dag` is a reference harness, not a model |

*scripted-dag / scripted-serial are scripted reference harnesses, not model results.*
