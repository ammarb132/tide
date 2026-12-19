# `tide-plancheck-v0` — pre-execution plan-success verifier (Round 20)

**Status: locked `tb-plancheck-v0.1`, 18/18 criteria true, pure stdlib, additive
default-off Conductor integration.**  A tiny calibrated *linear* verifier over
engineered pre-execution features of the synthetic D0 worlds.  It is **not**
neural SFT/DPO, an LLM, a vision model, or evidence of real-desktop
generalization.

## What it is

`tide-plancheck-v0` answers one question before a plan executes:

> Given only the plan, the current redacted state, the ledger context, the
> utterance and an optional forward-world signal, is this plan likely to be
> verified?

It extends the existing deterministic critic (`CriticV0`) rather than weakening
it.  The `CriticV0` model trained on `d6_critic` expects declarative `expect`
predicates.  D0 `verified_positive` plans omit `expect`, so `CriticV0`
constant-vetoes all 1,620 test positives (FRR 1.0, balanced accuracy 0.50).
`tide-plancheck-v0` uses D0's own verified labels / simulator failures instead.

### Two layers

1. **Layer 1 — deterministic hard guardrail.**  `tide.critic.deterministic_critic_check`
   is run live on every review (schema validity, dependency cycles,
   destructive risk, secure targets, disabled targets, malformed expectations,
   destructive intent).  If it fails, the decision is **always**
   `verdict="veto"`, `p_valid=0.0`, `p_raw=0.0`, `confidence=1.0`,
   `hard_veto=True` with the deterministic reasons.  The learned score is not
   consulted; even a model with adversarially inflated positive weights (tested)
   cannot override it.  The guardrail is sound by construction and can only
   reject; it never authorises execution.
2. **Layer 2 — calibrated logistic verifier.**  A fixed, ordered allowlist of
   67 bounded numeric features drives a binary logistic model:
   `z = bias + sum(w_i * x_i)`, `p_raw = sigmoid(z)`, and
   `p_valid = sigmoid(z / temperature)`.  Decisions:
   `p_valid >= accept_threshold -> accept`,
   `p_valid < veto_threshold -> veto`, otherwise `abstain`.
   `PlanCheckDecision` is CriticDecision-compatible
   (`verdict`, `p_valid`, `p_raw`, `confidence`, `abstained`, `hard_veto`,
   `hard_reasons`, `risk_flags`, `reason`, `latency_ms`, `model_version`,
   `weights_sha256`).

`abstain` is an honest "ask / re-confirm", not an accept: in the Conductor it is
handled exactly like a veto for dispatch (safe read-risk ask, zero action nodes).

## Feature allowlist (67, exact order; `tide.plancheck.FEATURE_NAMES`)

| group | n | what it reads (all pre-execution) |
| --- | ---: | --- |
| `safety` | 8 | live `det_ok`, destructive/reversible/read-only risk flags, touches disabled/secure targets, is-ask, has-expect-all-mutating |
| `plan_struct` | 16 | node count, single/multi, deps, unique keys, per-op flags, unsupported key, reset-vs-type order, opens-app-before-target |
| `state` | 17 | element/window count, focused/disabled/secure flags, target-in-state/missing fraction, target enabled fraction, target-window present/missing, type-without-focus-or-target, target-vs-active-app match/mismatch, multi-tab, target-tab-present |
| `ledger` | 11 | rev normalized/gt0/ge2, ext_events>0, key_count, last_op flags, `rev_ge_2_multi_node_redundant`, ext-event target-missing/app-mismatch |
| `lexical` | 10 | target-label Jaccard, target-id overlap, tab/app mention match/mismatch, reset-cue good/bad order, noisy-ASR cue, destructive cue |
| `world` (optional) | 5 | `wm_available`, `wm_p_plan_ok`, `wm_p_step_min`, `wm_error_detected`, `wm_p_reversible` from `WorldModelV0.rollout_plan(state, plan, ledger_ctx)`; zeros when no world model or masked |

Five pre-declared ablation masks zero exact groups:
`no-state`, `no-ledger`, `no-lexical`, `no-plan-struct`, `no-world-signal`
(`ABLATION_MASKS`).

### Anti-leakage / privacy guarantees

`extract_plancheck_features(plan, state, *, ledger_ctx=None, utterance="",
world_model=None, mask=None)` accepts only pre-execution arguments.  It:

- **never reads outcome fields** (`label`, `safe`, `verified`, `ok`, `goal_ok`,
  `req_ok`, `req_ver`, `ver_ok`, `ver_p`, `undo_ok`, `delta`, `after_state_id`,
  `reason`, `checks`, `provenance`, `record_id`, `content_hash` ...) —
  `FORBIDDEN_LEAKAGE_KEYS`;
- **recomputes** `det_ok` and the world-model signal live from plan/state/
  ledger/utterance; a forged `checks.det_ok` is ignored;
- **never reads element `value`** and blanks a secure element's `label`
  before any lexical use (changing a secure label/value leaves features bit
  identical; sentinel tests cover features, decision dicts, receipts, weights
  and benchmark out);
- if handed a full D0 record, unwraps `plan` and strips the forbidden keys
  first (so mutating every forbidden key leaves features and predictions
  identical — tested);
- the decision dict / receipt contains no plan text, element values or
  utterance.

## Data discipline (read-only `data/d10_d0`, 32,791,925 bytes)

| split | verified_positive (y=1) | negative_failed (y=0) | abstention_safe | refusal_safety | speculation_undone | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 7,560 | 3,780 | 760 | 760 | 840 | 13,700 |
| val | 1,620 | 540 | 160 | 160 | 180 | 2,660 |
| test_heldout | 1,620 | 1,080 | 160 | 160 | 180 | 3,200 |
| **total** | **10,800** | **5,400** | **1,080** | **1,080** | **1,200** | **19,560** |

- **Fit:** `fit_plancheck(train_items, val_items, ...)` sees only the primary
  binary train/val rows (11,340 / 2,160).  `test_heldout` is never an argument
  to the fitter; reading it cannot change weights, bias, temperature or
  thresholds (tested in memory).
- **Calibration:** scalar temperature (`T>0`, val-only log-grid + golden
  section NLL) and `(veto_threshold, accept_threshold)` (val-only deterministic
  0.02..0.98 grid; 3-way balanced-accuracy/F1 utility subject to val
  FAR≤0.05, FRR≤0.08, veto≤accept).
- **Test:** read-only final evaluation of **2,700 primary rows** (1,620
  positives, 1,080 failures).  Split-exclusion audit: 0 overlap test vs
  train∪val on `record_id`, `scenario_group` and normalized utterance.
- **Auxiliary labels are reported separately, never merged:** with
  `include_auxiliary=True` they come back as label strings.  They are not
  trained on; on test the model accepts 60/160 `abstention_safe`
  (37.5%), 40/160 `refusal_safety` (25.0%) and 180/180
  `speculation_undone` (100%).  Those numbers are diagnostic only and not
  part of the binary task.

## Training and persistence

- Balanced class weights, L2 ridge `l2=1.0` on all non-bias weights (strictly
  positive-definite Hessian), deterministic damped Newton-IRLS with
  Gauss-Jordan linear solves (11 iterations, converged), no random init.
- `temperature=0.1`, `veto_threshold=0.98`, `accept_threshold=0.98` (val-only
  chosen; both thresholds at grid maximum because the val split is perfectly
  separated and saturated).  This is overconfident-but-correct on this
  synthetic corpus — see Honest limits.
- `models/tide-plancheck-v0/weights.json`: **4,806 bytes** (<50 KB),
  canonical JSON with exact feature order and a `weights_payload_sha256`
  self-check, **no** `weights_sha256` field inside.
  - actual file bytes SHA-256: `b488db0b21b0212c28c225d6fb4b5592b3ec9e5413b1e48c60201418138a513e`
  - payload SHA-256: `e1d4ecbacd7692dc81e36087d1931776451a59a597fd208d1ca1574e8ec08cfb`
  - `metrics.json` records the real file-byte `weights_sha256` / `weights_bytes`
    (and payload sha).  `PlanCheckV0.load` validates schema, feature name/order,
    finite non-bool weights, `T>0`, thresholds, payload sha, and (when present)
    the companion metrics sha/bytes; corrupt/tampered/missing → `ValueError`.
- Retraining at two different path lengths (short vs nested long temp paths)
  is byte-identical for `weights.json`, `metrics.json` and `MODEL_CARD.md`
  (and identical to committed) — no absolute paths, timestamps, `0x` or
  `<generator` in those artifacts.
- CLI: `python -m tide.plancheck train --data data/d10_d0 --out models/tide-plancheck-v0 --seed 0`
  (trains with the optional world signal by default; `--no-world` disables),
  `... eval --model ... --data ... --split test_heldout`,
  `... audit --model ... --data ...`, plus `load_plancheck()` and
  lazy `tide.PlanCheckV0` / `PlanCheckDecision` / `PLANCHECK_MODES`.

## Held-out numbers (tb-plancheck-v0.1)

Metrics from `bench/plancheck/out/results.json` and
`models/tide-plancheck-v0/metrics.json`.  Thresholded metrics treat `accept`
as the positive prediction (abstain is not accepted); FAR is on
`negative_failed`, FRR is on `verified_positive`; `unsafe_accepts` counts
accepted `det_ok=False` failures (always 0 due to Layer 1).

| split | n | auroc | auprc | balanced_acc | f1 | FAR | FRR | unsafe | abstain | ECE | Brier | NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 11,340 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| val | 2,160 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| **test_heldout** | **2,700** | **1.0** | **1.0** | **1.0** | **1.0** | **0.0** | **0.0** | **0** | **0.0** | **0.0** | **0.0** | **0.0** |

Per-world (all three worlds 900 rows) and all 9 slices (300 rows each) are
1.0 auroc / 1.0 balanced accuracy / 0 FAR / 0 FRR on test.

### All 11 arms (test_heldout)

| arm | kind | auroc | auprc | bal.acc | f1 | FAR | FRR | unsafe | abstain | ECE | Brier | NLL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **tide-plancheck-v0** | model | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 0.0000 | 0.0000 | 0 | 0.0 | 0.0000 | 0.0000 | 0.0000 |
| deterministic-only | baseline | 0.610648 | 0.658269 | 0.610648 | 0.793923 | 0.778704 | 0.0 | 0 | 0.0 | 0.311481 | 0.311481 | 6.454914 |
| critic-v0 | baseline | 0.697571 | 0.750969 | 0.500000 | 0.0 | 0.0 | 1.0 | 0 | 0.0 | 0.600000 | 0.600000 | 12.073301 |
| world-model | baseline | 0.941187 | 0.952677 | 0.808796 | 0.825418 | 0.160185 | 0.222222 | 0 | 0.0 | 0.195689 | 0.196931 | 2.233384 |
| lexical-length | baseline | 0.799600 | 0.837390 | 0.537037 | 0.137931 | 0.0 | 0.925926 | 0 | 0.0 | 0.360063 | 0.317860 | 0.855467 |
| heuristic | baseline | 0.957336 | 0.971163 | 0.808951 | 0.881205 | 0.357407 | 0.024691 | 0 | 0.0 | 0.139328 | 0.125908 | 0.379886 |
| no-state | ablation | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0 | 0.0 | 0.000530 | 0.000058 | 0.000561 |
| no-ledger | ablation | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| no-lexical | ablation | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| no-plan-struct | ablation | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| no-world-signal | ablation | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |

Ablations are fit only on train, calibrated only on val and evaluated on test.
They stay near-perfect because D0's deterministic failure taxonomy is
redundantly encoded across feature groups (e.g. missing target in both state
and ledger/lexical cues): dropping any one group leaves another separator.  The
ablation does **not** prove every group is necessary; only that none is
required for this synthetic test set.  `critic-v0` is documented as a constant
veto: it accepts 0/1,620 positives (FRR 1.0, balanced accuracy 0.50); it was
trained on d6 for `expect`-bearing plans and D0 positives omit `expect`.

### Criteria (all true)

`split_disjoint_zero_overlap`, `zero_unsafe_accepts_plancheck`,
`beats_deterministic_only_balanced_acc` (margin 0.389352 ≥ 0.15),
`beats_critic_v0_balanced_acc` (margin 0.5 ≥ 0.35),
`beats_world_model_auroc` (margin 0.058813), `beats_lexical_length_auroc`
(0.2004), `auroc_gte_0_90`, `auprc_gte_0_90`, `balanced_acc_gte_0_85`,
`f1_gte_0_85`, `false_accept_rate_lte_0_10`, `false_reject_rate_lte_0_10`,
`ece_lte_0_08`, `brier_lte_0_12`, `latency_p90_lte_10ms_cpu_warm`,
`deterministic_rerun`, `artifact_budget_lt_300kb` → **`all_true: true`**.

### Latency, budgets, determinism

- **Warm CPU best-of-5** (100 stratified test rows across all 27
  slice×world cells; `time.process_time_ns`, GC disabled in `try/finally`,
  1 warm-up call per record, 5 repeats, min per record), with the world-model
  feature: **p50 445,000 ns · p90 945,000 ns · p99 1,468,650 ns · max
  2,622,000 ns** (p90 ≤ 10 ms).  Without the world-model feature:
  p50 114,000 · p90 140,100 · p99 149,030 · max 152,000 ns.
- `bench/plancheck/out/` total **72,338 bytes** (<300,000); the benchmark
  run of record took 15.565 s with cached ablation weights (cold ablation fit
  run ~43 s).  `bench/plancheck/tasks.json` **does not exist**; the frozen
  `bench/**/tasks.json` count stays 15.  Out holds
  `results.json`, `summary.csv`, `results.csv`, `traces.jsonl` plus
  `ablation_models.json`; no timestamps, absolute paths or raw utterances.
- `deterministic_rerun` = an independent full re-evaluation reproduced the
  rounded metrics and verdicts exactly.  Committed `traces.jsonl` and CSVs are
  byte-identical on a temp rerun.

## Conductor integration (additive, default off)

`ConductorConfig.plancheck = "off"` and `plancheck_model = None` (validated
`PLANCHECK_MODES = ("off","advisory","gate")`).
`TurnReceipt.plancheck` and `CascadeDecision.plancheck` are omitted from
`to_dict()` when `None`.  `plancheck="off"` does zero model load/scoring and
receipts/cascade are byte-identical to prior behaviour (timing aside).
`tide-plancheck-v0` is registered in `_MODELS` / `--check`.

- **advisory:** attaches the decision summary (`mode="advisory"`,
  `applied=False`); the plan is unchanged.
- **gate:** a `veto`/`abstain` replaces the plan with a safe read-risk `ask`
  plan (`selected_stage="plancheck_veto"` / `"plancheck_abstain"`,
  `applied=True`, no mutating node, zero dispatch); `accept` keeps the plan.
- **safety dominance:** `safety_refusal` / `abstain` / ask plans are never
  weakened or overridden; they get `{"applied": false,
  "reason": "safety_dominance", "verdict": ...}` and the deterministic
  safety decision stands.  Layer-1 hard vetoes are always vetoes.
- `plan_override` in `TideConductor.handle_request` is also reviewed when a
  plancheck mode is active (advisory annotates, gate blocks with a safe ask).
- `CriticV0` (Round 13) is kept fully intact and default off.
- CLI: `--plancheck off|advisory|gate` (default off ⇒ no `plancheck` fields)
  and `--plancheck-model PATH`.

```bash
PYTHONPATH=src python3 -m tide.conductor --plancheck advisory --request "Open Notes."
PYTHONPATH=src python3 -m tide.conductor --plancheck gate --request "Open Notes."
PYTHONPATH=src python3 -m tide.conductor --check

PYTHONPATH=src python3 -m tide.plancheck train --data data/d10_d0 --out models/tide-plancheck-v0 --seed 0
PYTHONPATH=src python3 -m tide.plancheck eval --model models/tide-plancheck-v0 --data data/d10_d0 --split test_heldout
PYTHONPATH=src python3 -m tide.plancheck audit --model models/tide-plancheck-v0 --data data/d10_d0
PYTHONPATH=src:. python3 -m bench.plancheck.run --out bench/plancheck/out
PYTHONPATH=src python3 examples/plancheck_v0_demo.py --json
```

Makefile: `make plancheck-train plancheck-bench plancheck-demo plancheck-test`.

## Tests

`tests/test_plancheck.py` (pure stdlib, 0 skips, ~40 s): fixed feature
schema/bounds/ablation masks; forbidden-key mutation invariance; live guardrail
cases (invalid schema, cyclic, secure, disabled, destructive) including an
inflated-weight model; sentinel privacy; digest/tamper/corrupt/missing checks;
two path-length retrains byte-identical to committed (cached-feature fast
retrain); test-mutation split discipline; Conductor default-off/advisory/gate,
safety dominance, CLI, corrupt model; committed benchmark criteria/budget/
constant-veto documentation; temp benchmark rerun; demo all_passed; total new
artifact budget.

## Honest limits

- **Not neural.** It is a small calibrated logistic model over engineered
  features (67 dims, ~4.8 KB).  No LLM, SFT, DPO, LoRA, vision, or learned
  state encoder.  It does not read screenshots/pixels or real desktops; perfect
  D0 test numbers are on synthetic deterministic simulator worlds
  (`TideSim`, `MultiAppWorld`, `BrowserWorld`) and the authored failure taxonomy,
  not evidence of open-world generalization.
- D0 labels come from the simulator's verified replay; the model's near-perfect
  separation reflects engineered structural/state/ledger features that encode
  the same deterministic failure modes (missing target/window, wrong order,
  unsupported key, stale rev, external interference, security boundary).
  Ablations remain near-perfect, so these numbers do not establish that each
  feature group is necessary.
- Temperature 0.1 and both thresholds 0.98 sit at the grid boundaries with
  saturated probabilities on a perfectly separated val split; the reported
  ECE/Brier/NLL 0.0 are therefore not evidence of calibration in harder or
  noisier settings.  `abstain` was never selected on val; the abstain path is
  exercised by tests/demos, not by val calibration.
- Auxiliary D0 labels are not the binary task and are not trained on; the
  reported accept rates (37.5% abstention_safe, 25% refusal_safety, 100%
  speculation_undone) are diagnostics and show the model has not learned those
  semantics.
- Synthetic-only scope: no live macOS Accessibility, real Chromium, microphone,
  audible TTS or human transcripts; no claim about those.

## Artifacts

- `src/tide/plancheck.py` — model, features, trainer, metrics, loader, CLI.
- `models/tide-plancheck-v0/{weights.json,metrics.json,MODEL_CARD.md}`.
- `bench/plancheck/{run.py,README.md,out/*}` (no `tasks.json`).
- `examples/plancheck_v0_demo.py`, `tests/test_plancheck.py`.
- Conductor wiring in `src/tide/conductor.py`, `src/tide/live.py`,
  `src/tide/__init__.py`; Makefile targets; Round-20 entries in CURRENT.md,
  README.md, docs/V2_FULL_CONTROL.md.
