# tide-intent-v0 — model card

`tide-intent-v0` · weights schema `tide.stream_intent.v0.weights` · metrics schema `tide.stream_intent.v0.metrics`.

## What it is

- A deliberately small, pure-Python-stdlib **linear listwise-softmax** streaming partial-intent model (~tens of KB of sparse JSON weights). It is **not** a neural transformer, an audio encoder, or a 0.1–0.3B speech model.
- Input: streaming ASR *prefix text* + current state + ledger context. Output: a trigger (`wait`/`prep`/`pre_exec`/`refuse`/`cancel`), calibrated top-k candidate actions in `tide.action.v0`, and a single-node `tide.plan.v0` hypothesis for non-ask prep/pre-exec triggers.
- Trained only on `data/d5_stream_intent/examples.jsonl` train split (derived from committed `d2_gate` + `d4_planner` rows plus deterministic synthetic safety/cancel rows and synthetic prefix/ASR-noise augmentations).

## Training and calibration

- Seed `0`, epochs `24`, lr `0.25`, l2 `0.001`; 1467 usable train rows; 702 kept weights.
- Validation-only temperature scaling: `T=1.3496`; val ECE 0.177334 → 0.128246, NLL 3.492236, Brier 0.216129.
- Two-tier thresholds on `val`: `prep_min_prob=0.68`, `prep_min_margin=0.55`; `pre_exec_min_prob=0.7`, `pre_exec_min_margin=0.6`; `min_stable_partials=2`, `min_prefix_words=2`.
- Val `prep_precision=0.906542`, `pre_exec_precision=1.0`, unsafe pre-exec `0`, destructive triggers `0`.
- Test `top1_acc=0.581213`, `prep_precision=0.918919`, `pre_exec_precision=1.0`, unsafe pre-exec `0`.

## Hard guardrails (before any prep/pre_exec trigger)

- Whole-utterance spoken cancel (`stop`, `cancel`, `abort`, `never mind`, `stop that`, ...) → `cancel`, abstained.
- Destructive/unsafe/ambiguous/secure/send guard (`detect_destructive_intent`, gate-v1 guardrail, partial destructive stems outside quotes) or top-1 `ask` → `refuse`, abstained, `plan=None`.
- `pre_exec` requires: candidate op in `SPECULATIVE_PRE_EXEC_OPS` with a valid `compute_inverse_action` inverse, calibrated probability AND margin, `stable_count >= 2`, at least 2 prefix words, no trailing conjunction, and no ambiguous single-word prefix. `Speculator` still applies its own live/mode/epoch/conf/allowlist/inverse/rollback checks.

## Locked benchmark latency (`tb-stream-intent-v0.1`)

Run of record: `tide-intent-v0` warm per-partial decision CPU latency p50 **1.1755 ms** /
p90 **1.4886 ms** (clean-only ablation 1.1805 / 1.499 ms); the `latency_p90_ms_lt_5`
criterion passes. Measurement is `time.process_time_ns()` CPU ms, excluding OS scheduling
and preemption waits: one untimed warm-up call per arm; intent arms take the best
(minimum) of 5 timed updates from an identical copy of the pre-step tracker state with GC
paused around each call, and leave the real tracker with exactly one update per benchmark
step; baselines use one CPU-timed measurement per step. The best-of-5 is a best-case
compute-latency estimator filtering scheduler/GC noise, not a typical-case estimate. This
is per-decision CPU cost, not wall-clock or end-to-end speech-to-action latency. Full run
and limits: `bench/stream_intent/README.md`.

## What is NOT claimed

- Not a large neural model; capacity and generality are those of sparse linear features.
- Trained/evaluated on deterministic synthetic prefix and text ASR-noise augmentations, **not** real microphone recordings or a real ASR error distribution.
- Live microphone perception and live macOS `pre_exec` dispatch remain unexercised and are not claimed.
- Not a replacement for final-turn planning (`plan_request`/`PlannerV1`/`GateV1`); it only proposes early read-only hypotheses for the existing speculative path.
- Benchmark latency is warm per-decision CPU work under the stated protocol (best of 5 repeated calls from identical pre-step state, a best-case estimator), not a typical-case, wall-clock or end-to-end speech-to-action latency.
