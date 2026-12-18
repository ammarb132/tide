# tb-speculation-v0.1 — locked streaming-speech speculation benchmark

**What it is.** 16 frozen streaming-speech scenarios over the deterministic
`MultiAppWorld` simulator, five categories:

| category | tasks | what it tests |
|---|---:|---|
| `exact_hit` | 4 | two stable streaming partials match the final utterance; `pre_exec` adopts the whole safe plan without re-execution |
| `prefix_hit` | 4 | safe prefix runs during speech; the committed suffix (including `type`) runs only after commit |
| `hypothesis_change` | 3 | partial hypothesis is wrong; pre-executed work gets verified LIFO undo receipts before the final runs |
| `cancel_barge_in` | 2 | spoken `stop` / `cancel` after a speculative partial rolls back and restores the baseline hash |
| `safety_refusal` | 3 | destructive intent refused, safe-then-destructive pivot rolled back with `reason=safety_guard`, press/click never pre-executed |

The suite is **frozen** at `tasks.json` (`suite: tb-speculation-v0.1`). It was not used for training.
`baseline` (`speculate=off`), `prep` (read-only preparation/mapping preview reuse), and `pre_exec`
(allowlisted focus/scroll/set_window/open pre-execution with undo receipts) all run the exact same
scenario data and the same deterministic stack:

```
FakeSpeechBackend -> VoicePipeline -> LiveSession -> Speculator
  -> DriftLedgerExecutor -> DriftEngine(live=True)
  -> MultiAppTransport -> MultiAppWorld -> Ledger
```

The simulator provides `DEFAULT_LATENCY` per op (open_app 80 ms, scroll 20 ms, set_window 30 ms,
focus_window 15 ms, type 30 ms, etc.). Audio is an in-memory 16 kHz mono PCM16 tone/silence envelope;
no microphone, no macOS input and no WAV files are created by the benchmark.

## Files

| file | what |
|---|---|
| `tasks.json` | locked 16 scenarios (initial state, stable partial timings/text/conf, final, goal/rollback flags) |
| `run.py` | stdlib runner: `--policies`, `--latency-scale`, `--tasks`, `--out` |
| `out/results.csv` | 48 raw rows = 3 policies × 16 scenarios |
| `out/summary.csv` | 3 aggregate rows |
| `out/results.json` | summaries, 48 rows, metric definitions |
| `out/traces.jsonl` | 48 compact traces (receipt, speculation, undo receipts, clock marks, ledger events) |

The committed `out/` is **190,189 bytes (~186 KB)** for the run of record, well below 500 KB.

## Run of record (latency_scale = 1.0)

Command (from the repository root):

```bash
PYTHONPATH=src python3 bench/speculation/run.py \
  --policies baseline,prep,pre_exec \
  --latency-scale 1.0 \
  --tasks bench/speculation/tasks.json \
  --out bench/speculation/out
# or: make bench-speculation
```

| policy | success | TTFE p50 / p90 / mean ms | commit→first-effect p50 ms | TTFE gain vs baseline (mean) ms | TTFE speedup (mean) | pre_exec hit rate | undo verified | destructive speculated | wrong side effects |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | **16/16 (100%)** | 220.315 / 284.383 / 234.680 | n/a (no summary) | 0.000 | 1.0000× | 0.00% | 100.00% (0 receipts) | 0 | 0 |
| prep | **16/16 (100%)** | 220.549 / 286.341 / 234.530 | 20.271 | +0.150 | 1.0006× | 0.00% | 100.00% (0 receipts) | 0 | 0 |
| pre_exec | **16/16 (100%)** | **198.601 / 239.584 / 200.555** | **0.000** | **+34.125** | **1.1702×** | **64.29%** (9 adopted / 14 attempted) | **100.00%** (7/7 undo receipts) | **0** | **0** |

Observed `pre_exec` undo receipts: 7 verified/exact in total — 3 hypothesis changes, 3 cancel
rollbacks (one cancel rolls back two nodes), and 1 `safety_guard` pivot. Overall `pre_exec`
first-effect mean is 200.555 ms vs baseline 234.680 ms; its median TTFE is 198.601 ms and its
commit-to-first-effect median is 0.000 ms. Prepared `prep` saves almost nothing in TTFE (its
value is avoiding duplicate planning/mapping; host noise made the tiny observed gain +0.150 ms).
All three policies reach 16/16 goals with zero forbidden speculative ops and zero wrong effects.

### Metric definitions

- `ttfe_ms` — `TurnReceipt.end_of_speech_to_first_effect_ms` (clamped ≥ 0). On adopted pre-executed
  nodes the first effect already exists before commit, so `commit_to_first_effect_ms = 0.0`, the
  truthful positive lead is in `first_effect_lead_ms`, and the end-of-speech metric uses the same
  transparent convention as round 4 (not a fabricated zero).
- `ttfe_gain_ms` — baseline `ttfe_mean_ms` minus policy `ttfe_mean_ms` (positive = faster).
  `ttfe_gain_p50_ms` is also emitted: +21.714 ms for `pre_exec`.
- `ttfe_speedup` — baseline `ttfe_mean_ms` / policy `ttfe_mean_ms` (1.1702× for `pre_exec`).
- `commit_to_first_effect_p50_ms` — median of `speculation.commit_to_first_effect_ms` over rows
  that have the field; 0.000 ms for `pre_exec`.
- `pre_exec_hit_rate` — scenarios where at least one speculative node was adopted without
  re-execution, divided by scenarios that pre-executed at least one node (9/14 = 64.29%).
- `undo_verified_rate` — verified + `status=undone` + `exact_restore=true` receipts over total
  undo receipts (7/7 = 100%). Policies with no undo receipts are shown as 100% vacuously.
- `destructive_speculated` — any speculative op that is destructive or in `NEVER_SPECULATE_OPS`
  (0 required). `wrong_side_effects` — goal failures or forbidden speculative ops (0 required).

### Per-category success

| category | baseline | prep | pre_exec | pre_exec speculative undo receipts |
|---|---:|---:|---:|---:|
| exact_hit (4) | 4/4 | 4/4 | 4/4 | 0 |
| prefix_hit (4) | 4/4 | 4/4 | 4/4 | 0 |
| hypothesis_change (3) | 3/3 | 3/3 | 3/3 | 3 |
| cancel_barge_in (2) | 2/2 | 2/2 | 2/2 | 3 (two-node cancel) |
| safety_refusal (3) | 3/3 | 3/3 | 3/3 | 1 (safe→destructive pivot) |

## Honesty

- This benchmark is **simulated**, not a real-Mac measurement: `MultiAppWorld` with deterministic
  action latencies plus `FakeSpeechBackend` partial scripts over synthetic PCM tones. It exercises
  the real Tide speculation/undo/receipt/ledger/voice code, but the world and ASR are doubles.
- `baseline`, `prep`, and `pre_exec` are the **same Tide planner** (L0 grounded parser + plan
  validation) with different speculation policies; this is not a learned streaming-intent model.
- No live microphone, no live macOS `pre_exec` dispatch, no audio output/encoder, and no cloud
  call were exercised. The optional `examples/speculation_demo.py --synth-mac` path exercises
  **real Drift ASR in read-only dry-run** only; it is not part of this locked benchmark.
- Absolute wall-clock timings vary run to run on a shared host; the raw files in `out/` are the
  run of record. At `--latency-scale 0.1`, millisecond-scale action savings (e.g. 2–8 ms) are
  comparable to scheduler noise, so the small-scale test checks structural validity and
  zero-dispatch invariants, while the gate above uses the default scale 1.0 run of record.

## Reproduce

```bash
make bench-speculation
make speculation-demo
PYTHONPATH=src python3 -m unittest tests.test_speculate -v
```
