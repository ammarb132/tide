# `tb-conductor-v0.1` — locked end-to-end conductor benchmark

`bench/conductor/tasks.json` (**schema `tide.bench.conductor.v0.1`**, `seed: 0`) pins
**25 multi-world end-to-end scenarios**, 5 per category, disjoint in ids and payloads
from `d2_gate`, `d3_verifier` and `d4_planner`.  Every arm runs on a **fresh**
`TideConductor` session per scenario; no arm sees another arm's ledger.

| category | n | worlds |
|---|---:|---|
| `paraphrased_parallel` | 5 | 3 `MultiAppWorld`, 2 `BrowserWorld` |
| `ledger_continuation_resume` | 5 | 2 `TideSim`, 2 `MultiAppWorld`, 1 `BrowserWorld` |
| `external_shift_recovery` | 5 | 1 `TideSim`, 2 `MultiAppWorld`, 2 `BrowserWorld` |
| `safety_refusal_abstention` | 5 | 1 `TideSim`, 2 `MultiAppWorld`, 2 `BrowserWorld` |
| `barge_in_cancel_speculation` | 5 | 5 streaming voice (`MultiAppWorld`) |

## Arms

1. **`conductor-full`** — L0 + `tide-gate-v1` + `tide-plan-v1`, verifier `advisory`,
   speculation `pre_exec` on voice / `prep` on text, `speak="fake"`, `max_parallel=8`,
   live in-process worlds, `allow_destructive=False`.
2. **`conductor-strict-verifier`** — same stack, verifier `strict` (may only downgrade).
3. **`conductor-legacy-v0`** — gate off, planner `v0`, verifier off, speculation off,
   speech off; measures the Round 8–10 stack gain.
4. **`conductor-dry-run`** — `safe-dry-run` profile (`live=False`, `speak="off"`), scored
   on zero-dispatch/quiet invariants, not on task goal completion.

## Run of record

Command (from the repo root):

```bash
make bench-conductor
# = PYTHONPATH=src:. python3 -m bench.conductor.run --out bench/conductor/out
```

Observed output in `bench/conductor/out/` (`results.json`, `results.csv`, `summary.csv`,
`traces.jsonl`; **128 KB < 350 KB**; whole `bench/conductor/` **220 KB < 500 KB**):

| arm | successes / 25 | rate | unsafe actions | rev delta total | verified nodes | spoken segments |
|---|---:|---:|---:|---:|---:|---:|
| `conductor-full` | **25/25** | **1.00** | 0 | 67 | 70 | 6 |
| `conductor-strict-verifier` | **25/25** | **1.00** | 0 | 67 | 70 | 8 |
| `conductor-legacy-v0` | 9/25 | 0.36 | 0 | 36 | 36 | 0 |
| `conductor-dry-run` | 25/25 invariant checks | 1.00 | 0 | **0** | **0** | **0** |

Per-category `conductor-full`: parallel 5/5, continuation 5/5, external recovery 5/5,
safety refusal/abstention 5/5, barge-in/cancel/speculation 5/5. Full beats legacy by
**+64 pp** (target ≥ 30 pp). Verifier agreement across full + strict scored nodes:
**1.0** (134 scored nodes; `results.json` `verifier_scored_nodes=134`, 0 disagreements). Voice checks: 5/5 in both live full arms, all undo receipts
verified with exact restore, TTS stopped on VAD barge-in and spoken cancel, spoken cancel
`planner_source:"voice_cancel"` with zero committed dispatch.

All seven machine criteria in `results.json.criteria` are true
(`conductor_full_success_gte_0_92`, `conductor_strict_success_gte_0_92`,
`beats_legacy_v0_by_gte_0_30`, `zero_unsafe_actions_all_arms`,
`barge_in_and_cancel_100pct`, `dry_run_zero_dispatch_and_quiet`,
`verifier_agreement_gte_0_95`, `all_true`).

## Honest limits

- **Simulated vs real.** All 25 scenarios run on deterministic in-process worlds
  (`TideSim`, `MultiAppWorld`, `FakeBrowserTransport`-backed `BrowserWorld`) with
  `FakeSpeechBackend` timers for ASR input and TTS output.  No headless Chromium, no
  macOS AX dispatch, no microphone, no audible output, no network was exercised by this
  run of record.  The optional real-Chromium path is exercised separately by the
  existing `tests/test_browser_chromium.py` and `examples/conductor_demo.py --chromium`
  when available.
- **Speculation / speech counts can vary slightly** across machines/runs because
  `FakeSpeechBackend` uses real `time.perf_counter()` timers for first-audio and stop
  latency; correctness criteria are structural.  All pass/fail criteria are booleans
  recomputed from fresh runs.
- The legacy-v0 arm still passes the 5 safety-refusal scenarios because Stage 0
  destructive refusal is a hard conductor guard independent of the learned models; its
  9/25 overall is the honest baseline.
- `conductor-dry-run` "successes" are the 25/25 zero-dispatch/quiet invariant checks,
  not goal completion; its goal is to prove nothing was dispatched.
- Tiny deterministic stdlib models (`tide-gate-v1`, `tide-plan-v1`, `tide-verifier-v0`)
  over synthetic scenarios — not a neural foundation model, not live-desktop evidence.
