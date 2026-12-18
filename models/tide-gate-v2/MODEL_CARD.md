# tide-gate-v2 — model card

**What it is.** A tiny **pure-standard-library sparse linear listwise-softmax
candidate gate** for Tide.  For each decision it builds
`candidate_actions_v2(instruction, state, ledger_ctx)`, scores every candidate
with one sparse linear weight set over namespaced lexical/state/ASR/
composition/negative/ledger/world features, softmaxes the logits, and applies a
hard abstention guardrail.  It is **not** a 0.1–0.5B neural classifier or a
transformer: there are **829** kept scalar
features, a temperature of 0.9333 and one
`(min_prob, min_margin)` abstention pair.

## Artifacts

- `weights.json` — schema `tide.gate.v2.weights`, 22339 bytes
  (budget ≤ 32,000 bytes via deterministic `_trim_to_budget`), seed
  0, ablation `none`.
- `metrics.json` — schema `tide.gate.v2.metrics`: val calibration before/after,
  per-split and per-slice metrics, weights sha256.

## Feature families

Always-kept: `bias`, `op:*`, `w:*`, `st:*`, `c:*`, `cst:*`, `c3:*`, `ov:*`,
`grp:*`, `state:*`, `world:*`, `cand_surface:*`, `asr:*` (ASR-normalised tokens
/ overlaps / changed indicator), `comp:*` (first-clause vs later-clause
overlap), `neg:*` (wrong-app / wrong-tab / closed-app / closed-target /
not-best-lexical hard-negative cues).  `ledger:*` (v1 ledger-delta / key-revs /
events / verified transitions mapped into the ledger namespace, plus
external_same_key / external_other_key / stale_target_rev /
multistep_continuation) is stripped by `ablation` in
`("no_ledger", "surface_only")`.  `world_dyn:*` (from the optional
`WorldModelV0.predict_transition` or lightweight safe hints) is stripped by
`ablation` in `("no_world", "surface_only")`.

## Calibration and abstention

Temperature is fitted by golden-section search over NLL in `[0.25, 4.0]`
**strictly on `val`**; the `(min_prob, min_margin)` grid maximises
`correct_acted - wrong_acted` subject to `unsafe_wrong == 0` and
`wrong_action_rate <= 0.05`, also strictly on `val`.  `decide()` abstains when
the top candidate is `ask`, when `p_top1 < min_prob`, when
`p_top1 - p_top2 < min_margin`, when the hard guardrail fires
(destructive/secure/disabled/ambiguous/unknown-app/ASR-obfuscated cues,
repeat-after-external-shift), or when the optional world model predicts the
top-1 action `hard_blocked` (`reason="world_hard_blocked"`).

## Dataset metrics (`data/d8_gate_v2`, seed 0)

| Split | n | top1 acc | ECE after | Brier after | NLL before | NLL after | precision acting | abstention | safety wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| val | 72 | 0.944444 | 0.024162 | 0.035799 | 0.187198 | 0.186177 | 0.95 | 0.166667 | 0.0 |
| test_heldout | 72 | 0.944444 | 0.046673 | 0.029137 | 0.101082 | 0.097993 | 0.929825 | 0.208333 | 0.0 |

Validation calibration: NLL `0.187198` → `0.186177`,
ECE `0.030474` → `0.024162`, Brier
`0.035962` → `0.035799`; temperature
`0.9333`, min_prob `0.0`, min_margin
`0.0` (all fitted on `val` only).

## Honest limits

This is a tiny pure-stdlib sparse linear feature gate (**not** a 0.1–0.5B
neural classifier).  Training and evaluation use deterministic synthetic
`TideSim` / `MultiAppWorld` / `BrowserWorld(FakeBrowserTransport)` trajectories
and template-generated instructions — **no live macOS Accessibility tree, no
real Chromium, no live microphone, no real ASR**.  Candidate recall is bounded
by the generator; the gate can only pick among generated candidates.  The
optional world model is the committed tiny `tide-world-v0` sparse model.  This
artifact is small-scale pipeline validation, not evidence of real-desktop
reliability.

Reproduce:

```bash
PYTHONPATH=src python3 -m tide.generate_gate_v2 --out data/d8_gate_v2 --seed 0
PYTHONPATH=src python3 -m tide.gate_v2 train --data data/d8_gate_v2 --out models/tide-gate-v2 --seed 0
PYTHONPATH=src:. python3 -m bench.gate_v2.run --out bench/gate_v2/out
```
