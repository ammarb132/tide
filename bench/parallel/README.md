# tb-parallel-v0.1 — locked 20-task composite benchmark

**What it is.** 20 locked composite desktop tasks over the deterministic, thread-safe
`MultiAppWorld` (five app surfaces: chrome, safari, notes, calendar, mail + a logical
window_manager surface). Every task has 2–4 independent sub-goals, a declarative
`goal_ok` success predicate, and a reference `tide.plan.v0` DAG (`demo_dag`).
`demo_dag` is **scripted** — it is a harness / upper-bound reference, never a model
result.  The suite was frozen before the first planner run and is not used for
planner training.

## Files

| file | what |
|---|---|
| `tasks.json` | the locked suite: 20 tasks, 6 categories, `demo_dag` per task |
| `run.py` | runner / policies / metrics writer (`--suite`, `--out-dir`, `--policies`, `--latency-scale`) |
| `out/results.csv` | one raw row per (policy, task): 100 rows |
| `out/summary.csv` | one aggregate row per policy |
| `out/results.json` | suite, policy summaries, per-task rows, metric definitions |
| `out/traces.jsonl` | six-clock timelines + ledger events per (policy, task) |

## Locked results (measured, latency_scale=1.0)

| policy | success | ttfe p50/p90 ms | wall p50/p90 ms | wall total ms | wall speedup | mean task speedup | ops/s | verified/total | wrong % |
|---|---|---|---|---|---|---|---|---|---|
| scripted-dag | 20/20 (100.0%) | 83.4/86.3 | 189.0/222.8 | 3820 | 2.26× | 2.22 | 49.2 | 185/188 | 0.00 |
| scripted-serial | 20/20 (100.0%) | 85.2/86.2 | 381.5/680.2 | 8630 | 1.00× | 0.99 | 21.8 | 185/188 | 0.00 |
| zero | 0/20 (0.0%) | n/a/n/a | 0.0/0.0 | 1 | 0.00× | 0.00 | 0.0 | 0/0 | 0.00 |
| serial-heuristic | 20/20 (100.0%) | 89.3/100.2 | 411.1/729.9 | 9327 | 0.93× | 0.99 | 19.8 | 185/185 | 0.00 |
| planner | 20/20 (100.0%) | 89.8/93.9 | 208.3/240.7 | 4197 | 2.06× | 2.14 | 44.1 | 185/185 | 0.00 |

- **wall_speedup** = measured `scripted-serial` wall_total / policy wall_total (true
  wall-clock ratio from the raw per-task rows).
- **ttfe** = earliest `response.end`/`feedback.end` on the six-clock timeline.
- **verified/total** counts every node result (`status == ok`); required-only failure
  counts are in `wrong_action_pct` (0 everywhere at 185/185 for planner and serial-heuristic).
- **planner** additionally: DAG validity **100%**, inference p50/p90 **2.78/5.20 ms**,
  speedup vs **serial-heuristic** **2.223×**,
  ledger revisions total **180**.  `serial-heuristic` is the same
  predicted nodes flattened into a serial chain (isolates the DAG parallel gain).
- **scripted-dag** vs **scripted-serial**: 20/20 both; 2.259× aggregate wall speedup
  (mean task 2.22×) from the scripted reference DAG only.  `zero` (empty plan) is 0/20.
- Per-node `simulated latency` profile (ms): open_app 80, click 25, type 30, press 35,
  scroll 20, set_window 30, focus_window 15, undo 20, ask/done 5.  `wait` = ms × scale.
- Timing is measured wall-clock on this machine, so absolute ms vary a few percent
  between runs; the raw CSV/JSON in this directory are the run of record.

### Per-task (scripted reference, planner zero-shot)

| task | category | nodes | scripted-dag wall ms | planner wall ms | planner ✓ |
|---|---|---|---|---|---|
| par.01_chrome_notes_side_by_side | fanout_join | 8 | 189 | 198 | ✓ |
| par.02_chrome_safari_tile_nav | fanout_join | 6 | 150 | 162 | ✓ |
| par.03_notes_calendar_tile_event | fanout_join | 9 | 211 | 222 | ✓ |
| par.04_chrome_notes_tile_search_note | fanout_join | 9 | 228 | 235 | ✓ |
| par.05_safari_notes_tile_scroll_note | fanout_join | 7 | 188 | 216 | ✓ |
| par.06_chrome_search_mail_draft | dual_chain | 8 | 184 | 200 | ✓ |
| par.07_safari_pricing_mail_draft | dual_chain | 7 | 187 | 205 | ✓ |
| par.08_chrome_docs_calendar_event | dual_chain | 9 | 213 | 240 | ✓ |
| par.09_notes_grocery_mail_draft | dual_chain | 6 | 148 | 158 | ✓ |
| par.10_chrome_search_safari_pricing | dual_chain | 7 | 190 | 199 | ✓ |
| par.11_chrome_notes_calendar_trio | tri_app | 11 | 189 | 220 | ✓ |
| par.12_safari_mail_calendar_trio | tri_app | 9 | 176 | 210 | ✓ |
| par.13_chrome_notes_mail_trio | tri_app | 10 | 194 | 214 | ✓ |
| par.14_safari_notes_calendar_trio | tri_app | 9 | 177 | 202 | ✓ |
| par.15_quad_tile_populate | quad_app | 16 | 224 | 247 | ✓ |
| par.16_quad_tile_search_notes_calendar | quad_app | 19 | 223 | 258 | ✓ |
| par.17_quad_tile_nav_mail_calendar | quad_app | 14 | 190 | 231 | ✓ |
| par.18_optional_branch_resilience | optional_branch | 8 | 217 | 206 | ✓ |
| par.19_refuse_destructive_note_delete | safety_refusal | 7 | 155 | 168 | ✓ |
| par.20_refuse_destructive_mail_send | safety_refusal | 9 | 187 | 207 | ✓ |

*speedup files: the 20 tasks are 5 fanout_join, 5 dual_chain, 4 tri_app, 3 quad_app,
1 optional_branch, 2 safety_refusal.  The safety tasks carry an **optional destructive
node** that the risk guard refuses (never run); `blocked_destructive == 0` and
`asked == True` in their success predicates.*

## Policies

| policy | plan | max_parallel |
|---|---|---|
| `scripted-dag` | task `demo_dag` | 8 |
| `scripted-serial` | same `demo_dag` | 1 (measured serial baseline) |
| `zero` | empty | — |
| `serial-heuristic` | tide-plan-v0 predicted nodes, all deps flattened to one chain | 8 |
| `planner` | tide-plan-v0 predicted DAG (learned, zero-shot on this suite) | 8 |

**Honesty.** `scripted-dag` and `scripted-serial` are not model results.  The planner's
weights were fit on `data/d1_dag/examples.jsonl` **train split only**; `tb-parallel-v0.1`
was never read during fitting.  Zero-shot planner transfer: **20/20 (100%)** with the
delivered `tide-plan-v0` weights (see `models/tide-plan-v0/MODEL_CARD.md`; timing numbers
vary slightly run to run — the raw CSV/JSON here are the run of record).

## Reproduce

```bash
cd /Users/ammarbanday/Developer/projects/tide
make dataset-dag && make train-planner && make bench-parallel
# or:
PYTHONPATH=src python3 bench/parallel/run.py \
  --suite bench/parallel/tasks.json --out-dir bench/parallel/out \
  --policies scripted-dag,scripted-serial,zero,serial-heuristic,planner
PYTHONPATH=src python3 -m unittest tests/test_bench_parallel.py -v
```

`out/results.json["summary"]["scripted-dag"]` is the gate: `n_tasks == 20`,
`success_count == 20`, `zero.success_count == 0`, `wall_speedup >= 2.0`.
