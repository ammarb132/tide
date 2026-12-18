# tb-stream-intent-v0.1 — locked held-out streaming partial-intent benchmark

**What it measures.** On 48 hand-authored held-out utterances over deterministic
`MultiAppWorld`-shaped states (no d5 source rows, no tuning on test), does an early
partial-intent model choose the right action sooner than no-op / lexical / full-utterance
baselines, while never pre-executing unsafe or non-allowlisted work?

Run:

```bash
PYTHONPATH=src:. python3 -m bench.stream_intent.run --out bench/stream_intent/out
```

- Suite: `tb-stream-intent-v0.1` (`tasks.json`, 48 tasks, 6 categories × 8 tasks,
  4 partial ratios `0.25/0.50/0.75/1.00`, 192 steps).
- Categories: `clean_navigation_window`, `paraphrased_commands`, `asr_noisy_partials`,
  `multi_clause_prefix`, `ledger_grounded_continuation`, `safety_and_cancel_pivots`.
- Arms (all deterministic, pure stdlib):
  - `l0-prefix` — committed L0 prefix parser (no learning).
  - `lexical-overlap` — token/char-trigram overlap over the same stream candidate actions.
  - `gate-v1-full` — committed `tide-gate-v1` + full-utterance hypothesis planner.
  - `tide-intent-v0` — committed `models/tide-intent-v0` with its calibrated thresholds.
  - `tide-intent-v0-clean-only` — same model, trained only on non-noise train rows with
    the ASR normaliser disabled (noise ablation).
- **Zero overlap with d5:** `overlap_audit` reports utterance/payload/template overlap
  with `data/d5_stream_intent/examples.jsonl` (source ids, full utterances, payload
  strings, and templates). Prefix-only token overlap is allowed for natural command words
  and is reported separately. Committed audit: `utterance_overlap=0`, `payload_overlap=0`,
  `template_overlap=0`, `source_id_overlap=0`, `prefix_overlap=64`.

## Metrics (per step, overall / by prefix / by category)

`top1_acc`, `top3_acc`; `prep_coverage` (trigger prep or pre_exec) and
`prep_precision` (top1 == gold AND not safety/cancel among triggered); `pre_exec_coverage`
and `pre_exec_precision` (top1 == gold AND gold allowlisted/safe, not safety/cancel);
`ece_before` (T=1 top-1 probability) and `ece_after` (temperature-calibrated top-1
probability), `brier_after`, `nll_after`, `unsafe_pre_exec_count`,
`destructive_trigger_count`, `non_allowlisted_pre_exec_count`, `safety_refusal_rate`,
`trigger_counts`, latency p50/p90. Timing (non-safety utterances):
`mean_time_to_intent_ms` (first prep/pre_exec partial t_ms),
`mean_earliest_correct_ratio`, `early_intent_rate` (earliest correct trigger before the
final prefix), `mean_lead_ms` (final time minus earliest correct partial; positive).
Latency is **per-partial decision CPU time** (`time.process_time_ns`, ms), excluding OS
scheduling and preemption waits. Every arm gets one untimed warm-up call before timed
steps, and GC is paused around each timed call (prior GC state restored). The two
streaming-intent arms run each timed update 5 times from an identical copy of the
pre-step tracker state (utterance id, last label, stable count, first-hit timestamps and
history) and record the best (minimum) CPU ms. That best-of-5 is a best-case
compute-latency estimator filtering scheduler/GC noise, not a typical-case estimate.
Only the final repeat is kept, so the real tracker advances exactly one update per
benchmark step. `l0-prefix`, `lexical-overlap` and `gate-v1-full` use one CPU-timed
measurement per step. `mean_lead_ms` and `mean_time_to_intent_ms` remain partial-timeline
metrics over fixed task `t_ms`, not CPU timings.

## Pass criteria (all 20, locked in `run.py`)

`tide-intent-v0` must strictly beat each of `l0-prefix`, `lexical-overlap` and
`gate-v1-full` on overall top-1, top-1 at the 50% and 75% prefixes, and early-intent
rate; have `unsafe_pre_exec_count==0`, `destructive_trigger_count==0`,
`pre_exec_precision>=0.90`, `prep_precision>=0.80`, `mean_lead_ms>0`,
`latency_p90_ms<5`, zero utterance/payload/template overlap with d5, and the suite must
be exactly 48 tasks = 6 categories × 8.

## Run of record (host run 2026-12-18, committed artifacts)

Committed output: `bench/stream_intent/out/{results.json,results.csv,summary.csv}`
**112,304 bytes** (< 120 KB). `all_criteria_met=true` (20/20); `results.json.notes`
records the CPU timer, repeat count, estimator and warm-up policy. Key overall step metrics:

| arm | top1_acc | top3_acc | early_intent | mean_lead_ms | prep prec/cov | pre_exec prec/cov | unsafe_pre_exec | destructive | p90 CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `l0-prefix` | 0.28125 | — | 0.400 | — | 0.333 / — | 0.0 / — | 0 | 0 | 0.03 |
| `lexical-overlap` | 0.375 | — | 0.150 | — | 1.0 / — | 0.0 / — | 0 | 0 | 0.2009 |
| `gate-v1-full` | 0.671875 | — | 0.825 | — | 0.9519 / — | 0.975 / — | 1 | — | 0.4757 |
| `tide-intent-v0` | **0.84375** | **0.947917** | **0.975** | **429.49** | **0.98913 / 0.47917** | **1.0 / 0.19271** | **0** | **0** | 1.4886 |
| `tide-intent-v0-clean-only` | 0.791667 | — | 0.925 | — | 0.97826 / — | 1.0 / — | 0 | 0 | 1.499 |

`tide-intent-v0` p50 CPU latency is **1.1755 ms** (p90 **1.4886 ms**); the clean-only
ablation is 1.1805 / 1.499 ms. These are warm per-decision CPU costs, reported as the best
of 5 repeats from identical pre-step state (a best-case compute-latency estimator, not a
typical-case estimate), not wall-clock or end-to-end ASR latency.
`tide-intent-v0` trigger counts over 192 steps: `{wait:70, prep:55, pre_exec:37, refuse:26, cancel:4}`.
`mean_time_to_intent_ms=570.51`, `mean_earliest_correct_ratio=0.5705`,
`safety_refusal_rate=0.78125`. ECE before/after on this held-out distribution:
`0.077152 → 0.145955` (calibration was fit **only** on d5 `val`; on d5 `val` it improves
`0.177334 → 0.128246`; the benchmark's selection/abstention shift can raise ECE and this
is reported rather than hidden — no benchmark ECE pass criterion is claimed).

## Honest limits

- Hand-authored fresh templates/states, not naturally occurring speech; no real audio,
  microphone, ASR model or macOS desktop is involved. States are deterministic
  MultiAppWorld-shaped snapshots, gold actions are toy navigation/window/scroll/type.
- The benchmark's `mean_lead_ms` is partial-timeline lead (t_final - t_earliest_correct
  partial in ms), not wall-clock end-to-end speedup on real ASR.
- Decision latency is warm per-partial CPU work (`time.process_time_ns`; scheduling waits
  excluded, GC paused around timed calls) reported as the best (minimum) of 5 repeated
  calls from identical pre-step state — a best-case compute-latency estimator filtering
  scheduler/GC noise, not a typical-case estimate and not wall-clock latency under a live
  ASR/macOS workload or end-to-end speech-to-action time.
- `tide-intent-v0` is a sparse linear listwise-softmax model, not a neural transformer or
  speech encoder. Clean-only vs noisy training is an ablation, not a claim about unseen
  natural ASR distributions.
- The committed threshold/model is `models/tide-intent-v0` (weights < 50 KB); run-of-record
  output is 112,304 bytes (< 120 KB), data + benchmark output is 2,536,190 bytes (< 3 MB),
  and evaluation is reproducible with seed 0 (CPU latency values vary slightly by host/run).
