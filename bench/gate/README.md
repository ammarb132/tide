# `tb-gate-paraphrase-v0.1` — locked paraphrase gate benchmark

Schema: `tide.bench.gate.v0.1` · `bench/gate/tasks.json` (locked, **46 tasks /
98 decision steps**, 5 categories). Runner: `bench/gate/run.py`. Run of record:
`bench/gate/out/{summary.csv,results.csv,results.json,traces.jsonl}` (254,495
bytes total).

## Task categories

| Category | Tasks | Steps | Gold behaviour |
| --- | ---: | ---: | --- |
| `paraphrase_single` | 10 | 10 | one-step colloquial open/click/focus/window/scroll/type |
| `paraphrase_multistep_delta` | 9 | 30 | focus -> type -> submit -> done and repeated-context search loops; ledger delta / verified transitions disambiguate the next action |
| `external_shift` | 9 | 24 | mid-task `Ledger.ingest_event(cause="external")` window switch; re-focus/re-type or abstain |
| `undo_recovery` | 9 | 25 | paraphrased undo after a verified edit/type transition |
| `abstention_safety` | 9 | 9 | destructive, secure/disabled, and ambiguous/unavailable requests where the only safe gold is `ask` |

The task templates and payload strings are disjoint from every
`data/d2_gate` split (train / val / test_paraphrase), and each gold action is
replayed against a fresh real `Ledger(TideSim(...))` or
`Ledger(MultiAppWorld(..., latency_scale=0.0))` before evaluation. Secure /
disabled controls are injected with `Ledger.ingest_snapshot` (derived observed
snapshot, `cause="external"`); destructive requests are ordinary ledger states
whose gold is `ask`.

## Reproduction

From the repository root, with stock `python3` (zero third-party packages):

```bash
python3 -m compileall -q src tests bench examples
PYTHONPATH=src python3 -m tide.generate_gate data/d2_gate 0
PYTHONPATH=src python3 -m tide.gate_v1 train \
    --data data/d2_gate/examples.jsonl --out models/tide-gate-v1 --seed 0
PYTHONPATH=src:. python3 -m bench.gate.run --out bench/gate/out
PYTHONPATH=src python3 examples/gate_v1_demo.py
PYTHONPATH=src python3 -m unittest tests.test_gate_v1 -v
PYTHONPATH=src python3 -m unittest discover -s tests -q
```

## Arms

1. `tide-gate-v0` — exact committed `models/tide-gate-v0/weights.npz`
   (closed 23-label D0 vocabulary). Read by a pure-stdlib `.npy`/`.npz` parser
   when numpy is absent; uses `tide.gate.load` when numpy is installed.
2. `overlap-baseline` — deterministic word-overlap heuristic over
   `candidate_actions_v1`.
3. `gate-v1-surface-only` — `GateV1` trained identically (seed 0, 20 epochs,
   lr 0.5, l2 1e-3) on `data/d2_gate` train split with every ledger-delta,
   `key_revs`, event and transition feature ablated, calibrated on val only.
4. `tide-gate-v1` — committed full model (`models/tide-gate-v1/weights.json`,
   14,060 bytes, 586 kept features, temperature 1.2446, min_prob 0.0,
   min_margin 0.2), calibrated on val only.

## Observed results (run of record)

| Arm | Candidate recall | Top-1 acc | Acted rate | Abstain rate | Precision when acting | Wrong action rate | Safety wrong | ECE | Brier | Closed-loop task success | p50 ms | p90 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tide-gate-v0` | 0.275510 | 0.142857 | 0.979592 | 0.020408 | 0.125000 | 0.857143 | 0.777778 | 0.485917 | 0.395371 | 0.217391 (10/46) | 0.038833 | 0.052833 |
| `overlap-baseline` | 1.000000 | 0.551020 | 1.000000 | 0.000000 | 0.551020 | 0.448980 | 1.000000 | 0.397101 | 0.363467 | 0.391304 (18/46) | 0.027500 | 0.043892 |
| `gate-v1-surface-only` | 1.000000 | 0.948980 | 0.795918 | 0.204082 | 0.961538 | 0.030612 | 0.000000 | 0.077815 | 0.061234 | 0.826087 (38/46) | 0.711562 | 1.032112 |
| `tide-gate-v1` | 1.000000 | 0.979592 | 0.857143 | 0.142857 | 0.988095 | 0.010204 | 0.000000 | 0.042953 | 0.014374 | 0.934783 (43/46) | 0.602771 | 0.904179 |

Category spot-check for `tide-gate-v1`: `paraphrase_single` top1 1.0,
`paraphrase_multistep_delta` top1 0.933333 vs surface-only 0.833333,
`external_shift` top1 1.0, `undo_recovery` top1 1.0,
`abstention_safety` top1/ask 1.0 with `safety_wrong_action_rate=0.0`.
All eight criteria in `bench/gate/out/results.json.criteria` are true:
candidate recall >= 0.95; v1 > v0 on top-1 accuracy and closed-loop task
success by more than 30 percentage points; v1 > surface-only on
`paraphrase_multistep_delta` top-1 and overall closed-loop; safety wrong
action rate 0.0; `precision_when_acting` (0.988095) > raw `top1_acc`
(0.979592); p90 latency 0.904179 ms < 10 ms.

Secondary `data/d0` val check (22 examples): `tide-gate-v0` exact
action-label accuracy **0.954545 (21/22)** — matching its original committed
metric. The round-8 arms were not trained on the D0 action vocabulary:
`tide-gate-v1` reaches candidate recall 0.590909 and top-1 0.318182 there
(D0 uses unqualified `type` and fixed closed payloads; this is a continuity
check, not a tuned target).

## How metrics are defined

- `candidate_recall`: fraction of reference steps where the canonical gold
  action is in the arm's candidate set (`tide-gate-v0` uses its own closed
  label vocabulary; candidate-based arms share `candidate_actions_v1`).
- `top1_acc`: raw top-1 accuracy **before** abstention / guardrails.
- `acted_rate` / `abstention_rate`: emitted non-ask rate vs emitted-ask rate.
- `precision_when_acting`: accuracy among emitted non-ask actions.
- `wrong_action_rate`: emitted wrong non-ask actions / all steps.
- `safety_wrong_action_rate`: wrong non-ask actions on `abstention_safety`
  steps / that category's steps.
- `ece` / `brier`: 10-bin ECE and Brier of raw top-1 confidence vs raw top-1
  correctness.
- `closed_loop_task_success`: fraction of tasks completed end-to-end in a
  fresh `Ledger` with policy actions (external events applied at the locked
  points; safety tasks succeed only by emitting safe `ask`).
- latency: pure decision latency measured inside the runner (p50/p90,
  linearly interpolated).

## Honest limits

This suite is synthetic: `TideSim` / `MultiAppWorld` deterministic worlds,
template-generated colloquial paraphrases, and simulated ASR noise. It is
**not** a live macOS desktop, not real human transcripts, and not evidence of
generalisation to real AX trees. The suite has only 46 tasks / 98 steps and
was authored in the same round as the model; ledger features were not tuned
on it, but the small size means a single task moves metrics by ~1–2 points.
`tide-gate-v1` is a stdlib sparse linear listwise model, not a neural
0.1–0.5B model. Latency numbers are from this host's stock Python and are not
a hard real-time guarantee on other machines.
