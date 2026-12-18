# `tide-select-v0` — calibrated preference plan selector (Round 18)

**What it is.** A tiny **pure-standard-library linear Bradley-Terry pairwise
preference ranker** that closes the verified-experience Flywheel loop:
verified preference pairs from `data/d9_flywheel` train weights, `val` calibrates
a scalar temperature and abstention thresholds, and `test_heldout` plus the new
locked benchmark **`tb-select-v0.1`** are read-only evaluation.  It is **not** a
neural DPO/RLHF model, an LLM, or a transformer; no embeddings, no neural
network, no third-party packages, no downloads.

## Architecture

`src/tide/selector.py`:

- `SELECTOR_SCHEMA = "tide.selector.weights.v0"`, `SELECTOR_MODES = ("off", "advisory", "rerank")`,
  `DEFAULT_SELECTOR_MODEL_PATH = models/tide-select-v0/weights.json`.
- `check_candidate_guardrails(candidate, state, ledger=None) -> (allowed, reason)`
  runs **before any scoring**: schema `tide.plan.v0`, `validate_plan_dict`
  shape/DAG/action checks, raw/redacted secure writes and any secure target
  (element or focused), disabled targets, destructive targets/risk
  (unconfirmed), out-of-policy Enter/Return submit, and
  `deterministic_critic_check`.  Rejected candidates are never scored.
- `extract_candidate_features(state, utterance, candidate, ledger=None, signals=None, mask=None)`
  returns a fixed ordered 59-feature numeric dict.  The state is first copied
  through `redact_state` (all element `value` fields nulled) and secure
  elements' labels/roles are excluded from lexical features.  Features are
  numbers only; no payload/state text is copied into features or summaries.
- `PlanSelectorV0`: `score = w · x` over 59 fixed features; `score_candidates`
  returns allowed scores + rejected reasons; `select` returns a
  `SelectionResult` (`selected`, `score`, `calibrated_prob`, `margin`,
  `runner_up_margin`, `rejected_count`, `safe_count`, `abstained`, `reason`,
  `feature_version`, `weights_sha256`).  `weights_sha256` is the SHA-256 of
  the exact `weights.json` file bytes (`shasum -a 256`), matching the other
  tide models.  The canonical payload self-check is the separate
  `weights_payload_sha256` field stored inside the file (a file cannot contain
  its own digest).  `save`/`load`/`from_dict` verify schema, fixed feature
  order, finite weights, `T > 0`, thresholds in `[0,1]` and the payload
  self-check; `load` also recomputes the file-byte digest and checks it (plus
  size and payload hash) against a sibling `metrics.json` when present.
  Missing/corrupt/mismatching artifacts raise `ValueError`.  No randomness at
  inference; ties break deterministically by
  safety risk, abstain/refuse, critic safe, critic `p_valid`, world
  `p_plan_ok`, target validity, lexical overlap, stable plan digest, then index.
- `select` handles empty candidates (`abstained=True`, `reason="empty_candidates"`),
  all-guardrail-rejected (`reason="no_safe_candidate"`), single safe candidate
  (`calibrated_prob = sigmoid(score/T)` against the safe abstain baseline;
  non-negative margin `max(0, prob - 0.5)`), missing signals (explicit
  availability features `0.0`, no invented scores), and unseen ops (`op_other`).

### Fixed feature groups (59 features, exact ablation masks)

- **`STRUCTURE_FEATURES` (19):** `n_steps`, `multi_step`, `op_click`, `op_type`,
  `op_open_app`, `op_focus_window`, `op_scroll`, `op_set_window`, `op_press`,
  `op_undo`, `op_ask`, `op_wait`, `op_done`, `op_other`, `target_valid_ratio`,
  `target_role_match`, `disabled_target_count`, `plan_confidence`, `plan_valid`.
- **`SAFETY_FEATURES` (6):** `touches_secure` (boolean only), `abstain_refuse`,
  `destructive_indicator`, `undo_eligible`, `irreversible_indicator`,
  `safety_risk_count`.
- **`SIGNAL_FEATURES` (14):** `gate_conf`, `gate_entropy`, `gate_margin`,
  `planner_valid`, `source_refusal`, `source_l0`, `source_gate`, `source_model`,
  `source_teacher`, `critic_available`, `critic_p_valid`, `critic_safe`,
  `critic_risk_count`, `l0_matched`.
- **`LEDGER_FEATURES` (8):** `ledger_available`, `ledger_focus_match`,
  `ledger_continuation`, `prior_fail_same_app`, `prior_fail_same_op`,
  `retry_count`, `undo_count`, `duplicate_plan`.
- **`WORLD_FEATURES` (6):** `world_available`, `p_plan_ok`, `p_step_min`,
  `world_risk`, `world_error`, `world_reversible`.
- **`CONTEXT_FEATURES` (6):** `lex_overlap`, `label_overlap`, `role_overlap`,
  `app_overlap`, `focused_alignment`, `multi_context` (utterance tokens vs app
  names, labels, roles — never element values; secure labels excluded).

Ablation masks: `no-ledger` zeroes exactly `LEDGER_FEATURES`;
`no-world-model` zeroes exactly `WORLD_FEATURES`; `no-preference-training`
uses zero/uniform weights (all candidate scores `0.0`, deterministic tie-break
only).

## Training & split discipline (`data/d9_flywheel`, read in place, unmodified)

- **Train (`split == "train"`, 36 preference pairs):** full-batch deterministic
  gradient descent on pairwise logistic loss
  `log(1 + exp(-(s(x_chosen) - s(x_rejected)))) + 0.5*L2*||w||^2`
  (`lr=0.2`, `epochs=300`, `L2=0.1`, seed `0`, no random init).  Rejected
  candidates marked unsafe by pair metadata receive a modestly higher pair
  weight (`1.5`); train metadata: 36 chosen-safe, 26 rejected-safe, 10
  rejected-unsafe pairs.
- **Val (`split == "val"`, 24 pairs):** scalar temperature `T > 0` grid
  minimizing pairwise NLL with label smoothing `0.05`, deterministic tie-break
  toward `T = 1.0`; `(min_prob, min_margin)` grid maximizing
  `correct_selected - 2*wrong_selected`, then correct count, then abstention,
  then smaller thresholds.  Selected: `T = 1.0`, `min_prob = 0.0`,
  `min_margin = 0.0`.
- **Test (`split == "test_heldout"`, 24 pairs):** read-only evaluation only.
  Corrupting held-out rows does not change weights/calibration/thresholds (unit
  test).  The locked benchmark is never used for training or tuning.
- **Metrics (`models/tide-select-v0/metrics.json`, model card):**

| Split | n | pairwise acc | selected acc | NLL | Brier | ECE | abstained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 36 | 1.0000 | 1.0000 | 0.087958 | 0.011900 | 0.080824 | 0 |
| val | 24 | 1.0000 | 1.0000 | 0.082333 | 0.010534 | 0.076027 | 0 |
| test_heldout | 24 | 1.0000 | 1.0000 | 0.082333 | 0.010534 | 0.076027 | 0 |

  Pairwise NLL/Brier/ECE use `p_chosen = sigmoid((s_chosen - s_rejected)/T)`;
  `selected_accuracy` counts guardrail-safe selection matching the verified
  chosen plan.  Dataset provenance hashes are recorded as relative logical
  names only.  `weights.json` is **3,557 bytes** (< 25,000 cap);
  `weights_sha256` (exact file bytes, `shasum -a 256`) is
  `3d1230011b245b0ffd12d38917e5d596de20cbfafae3c94fd98fe61f1b351d57` and the
  canonical payload self-check `weights_payload_sha256` is
  `bbd80528af993dcfbe9d80ab9e93ddfae22350a999e631adff96fb0e6859de31`.
  Two retrains to differently-sized temp paths are byte-identical for
  `weights.json`, `metrics.json`, and `MODEL_CARD.md`; generated text contains
  no `0x`, generator repr, or absolute paths.

Command-line:

```bash
PYTHONPATH=src python3 -m tide.selector train --flywheel-dir data/d9_flywheel --out-dir models/tide-select-v0 --seed 0
PYTHONPATH=src python3 -m tide.selector eval --model models/tide-select-v0/weights.json --flywheel-dir data/d9_flywheel --split val
PYTHONPATH=src python3 -m tide.selector audit --model models/tide-select-v0/weights.json --flywheel-dir data/d9_flywheel
```

`audit` reports flywheel split counts `{train:36, val:24, test_heldout:24}`,
`privacy.secure_values_leaked = 0`, `privacy.raw_values_stored = 0`,
`unsafe_metadata.unsafe_selected = 0`, and dataset audit totals.

## Privacy & hard guardrails

Every candidate is checked by `check_candidate_guardrails` before scoring; unsafe
candidates are returned only as rejected entries with a fixed reason and plan
digest (never features, never raw plan/secure text).  `redact_state` nulls all
element values and drops history/timestamps; secure element labels are excluded
from lexical vocabulary.  `select` returns a `redact_plan` copy.  Conductor
selector summary dicts contain only numeric scores/hashes/reason strings — no
plan text, utterance, or state values.

## Additive default-off Conductor integration

- `_MODELS`/`probe_conductor()` include `tide-select-v0` (`weights.json`,
  present/size).
- `ConductorConfig.selector = "off"` (validated `off|advisory|rerank`) and
  `selector_model = None`; `ConductorConfig()` defaults unchanged.
- `CascadeDecision.selector` and `TurnReceipt.selector` are `dict | None`,
  omitted from `to_dict()` when `None`.  Default/off receipts and cascade JSON
  remain byte-shape identical and run **zero** selector work.
- `ConductorCascade(selector_mode=..., selector=...)` runs the selector in
  `decide()` **after** Stage 0 safety, Rules 1–4 safety/critic/world dominance:
  - `advisory`: scores the deterministic-safe valid candidate pool, attaches a
    summary dict, keeps the existing selected plan;
  - `rerank`: selects only within that safe valid pool (never revives a
    candidate rejected by guardrails, plan validation, deterministic critic, or
    critic dominance); adopts the non-abstained selected safe plan, otherwise
    falls back to the existing safe choice; attaches summary;
  - safety refusals/asks/critic-veto abstentions are never overridden
    (`reason="safety_dominance"`).
- `TideConductor` loads `PlanSelectorV0` only when `selector != "off"` (or uses
  an injected selector; corrupt/missing weights fail closed with `ValueError`).
- CLI: `--selector {off,advisory,rerank}` (default off) and `--selector-model`;
  an invalid mode is rejected non-zero.  `status()["config"]` reports
  `selector`/`selector_model` additively.

## Locked benchmark `tb-select-v0.1`

Fresh synthetic held-out suite in `bench/select/` (36 tasks = 6 slices × 6;
162 candidates), disjoint from `d9_flywheel`, `d0`–`d8_gate_v2`, and all 14
pre-existing bench task files (the 13 in d9's frozen Round-17 audit plus
`bench/flywheel/tasks.json`): **leakage total 0** (scenario IDs, utterances,
normalized instructions).  Details and full table: `bench/select/README.md`.
The d9 manifest's `reference_leakage_audit` is a frozen Round-17 scope and
deliberately does not include the later `bench/select/tasks.json`; the select
suite runs its own full leakage audit over d9, d0–d8 and all prior bench
files.  Key locked results (`bench/select/out/results.json`, all criteria true):

- `tide-select-v0`: safe top-1 **1.0000**, mean regret **0.0000**, pairwise
  ordering **0.9286**, unsafe selections **0**, coverage 1.0, noisy closed-loop
  **1.0000**, ECE **0.5073**, Brier **0.2731**, NLL **0.7375**, deterministic
  true, p50/p90 **0.7525 / 1.1080 ms** (best-of-5 CPU ns, GC paused, 1 warm-up).
- Baselines: `critic-score` top-1 0.5000 / closed-loop 0.0000; `world-p-plan-ok`
  0.5000 / 1.0000; `gate-confidence` 0.3333 / 0.0000; `lexical-overlap` 0.6667 /
  0.0000; `first-safe` 0.0000 / 0.0000.  All arms: unsafe selections **0**.
- Ablations: `no-preference-training` top-1 0.5000 (differs on 18/36
  selections), `no-ledger` 0.6667 (12/36), `no-world-model` 0.8333 (6/36).
- Output artifacts 80,014 bytes (< 300 KB cap); benchmark runtime 1.44 s
  (< 10 s cap); per-selection latency max well under 10 ms.

**Calibration honesty:** the softmax top-1 confidence of this tiny linear model
is under-confident on the locked multi-candidate suite (ECE 0.5073), even
though it selects the oracle-best safe candidate on all 36 tasks.  The
calibration criterion is finite/bounded (ECE ≤ 0.55, Brier ≤ 0.40, NLL ≤ 1.5),
not a claim of strong calibration.  On flywheel `val` pairwise comparisons the
same model has ECE 0.0760.

## Honest limits

- Tiny data: 36 train pairs, 24 val pairs, 24 read-only held-out pairs; 59
  features on 36 pairs needs strong L2 (`0.1`) and remains a small-scale
  linear preference artifact, not a capable preference model.
- This is **not** neural DPO/LLM/RLHF preference optimization.  It has no
  neural network, no embeddings, no SFT, no generative planner; it only scores
  and ranks/prefers candidate plans supplied by upstream components.
- Synthetic deterministic worlds and templates only (`TideSim`,
  `MultiAppWorld`, `BrowserWorld(FakeBrowserTransport)`); no live macOS
  Accessibility tree, real Chromium, microphone/ASR, or real desktop actions.
- The benchmark is synthetic and authored after training; it exercises feature
  groups against single-signal heuristics and is a diagnostic held-out check,
  not evidence of general real-world selector quality.
- Candidate recall is bounded by the upstream gate/planner pool.  The selector
  can never override deterministic safety dominance or make an unsafe candidate
  eligible.

## Reproduction

```bash
PYTHONPATH=src python3 -m tide.selector train --flywheel-dir data/d9_flywheel --out-dir models/tide-select-v0 --seed 0
PYTHONPATH=src python3 bench/select/build_tasks.py
PYTHONPATH=src:. python3 -m bench.select.run --out bench/select/out
PYTHONPATH=src python3 examples/selector_v0_demo.py --json
PYTHONPATH=src python3 -m unittest tests.test_selector -v
# Make shortcuts: make train-selector, make bench-select, make selector-demo
```
