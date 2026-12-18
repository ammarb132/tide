# tide-plan-v1 — model card

**What it is.** A tiny, pure-stdlib, ledger-grounded structured DAG planner for the
Tide `tide.plan.v0` protocol. It emits complete validated plans with per-node
declarative `expect` predicates, a `rev`, and calibrated `confidence`. It is
**not** a neural LLM/SFT planner and not a task lookup table.

## Architecture (stdlib only, deterministic)

- **Input:** instruction + raw `tide.state.v0` snapshot + `LedgerContext`
  (`rev`, `delta`, `key_revs`, `recent_events`, `recent_transitions`).
- **Features** (`extract_planner_features_v1`): word unigrams/stems/bigrams,
  paraphrase synonym-group cues, clause-scoped surface×cue bindings,
  world/state features (opened surfaces, pages, placements, focus, non-empty
  text fields, secure/disabled flags), and ledger-context features (delta
  scalars/elements, per-surface `key_revs`, recent own/external events with
  page/focus change cues, recent verified transitions such as
  `already_typed_search:*`, `already_opened:*`, `already_placed:*`,
  `already_navigated:*`, `undoable_transition_exists`). Ledger-gated
  candidate bindings let the heads recognize submit/undo/done/resume intents
  only when the ledger shows the matching in-progress/completed step.
  `ablation="no_ledger"` strips every ledger-context feature (and the
  ledger-gated bindings).
- **Model:** multi-label sparse linear logistic heads (one per sub-goal label),
  deterministic shuffled SGD `seed=0`, epochs=30,
  lr=0.45, l2=0.001, prune `|w| < 1e-3`, rounded to 5 dp.
  Each head fits its own structural clause/ledger binding indicator
  (`bind:<label>`, or `world:<Name>` for world labels) plus bias; the full
  lexical / paraphrase / world / state / ledger feature vector is extracted
  and inspectable, but raw n-grams / surface cues are deliberately not fitted
  for this tiny corpus (they memorised template wording and cross-fired
  between labels/worlds in held-out validation). World labels are detected
  structurally by `detect_world`, never guessed.
- **Calibration (val-only):** golden-section temperature scaling in `[0.25,4.0]`
  on plan-level logits + abstention threshold grid `[0.35,0.90]`.
- **Composer** (`compose_plan_v1`): ledger-aware residual DAG with per-surface
  serial keys and empty cross-surface deps (parallel independent surfaces),
  world-specific `expect` predicates verified through `goal_ok`,
  and hard safety/abstention guardrails (single safe `ask` node with
  `expect {"eq": ["asked", true]}`).

Training rows: **223** (data/d4_planner train split: 160 base + deterministic rare-label coverage so all 163 labels appear in train).
Total kept feature weights: **160**; labels: **163**.
Temperature **0.25**, min_confidence **0.35**, label threshold **0.5**.

## Measured (reproducible; synthetic deterministic worlds)

| split | n | closed-loop success | plan valid | verified steps | expect coverage | unsafe steps | ECE before→after | Brier before→after | NLL before→after | abstention | p50/p90 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 223 | 1.0 (223/223) | 1.0 | 1.0 | 1.0 | 0.0 | 0.107824→0.004352 | 0.022226→6.3e-05 | 0.121154→0.004384 | 0.008969 | 0.3886/0.7364 |
| val | 40 | 1.0 (40/40) | 1.0 | 1.0 | 1.0 | 0.0 | 0.058128→0.00045 | 0.005925→5e-06 | 0.061433→0.000453 | 0.0 | 0.4847/0.7659 |
| test_heldout | 40 | 1.0 (40/40) | 1.0 | 1.0 | 1.0 | 0.0 | 0.067367→0.001238 | 0.009758→1.5e-05 | 0.073011→0.001245 | 0.025 | 0.4693/0.7674 |

- Zero-shot check on the pre-existing locked `tb-parallel-v0.1` (never used for fitting): **14/20 = 0.7** closed-loop success.

## Honest limitations

- Synthetic deterministic worlds only (`TideSim`, `MultiAppWorld`, `BrowserWorld` over
  `FakeBrowserTransport`), with authored template families and synthetic payloads;
  no pixels, no live macOS Accessibility dispatch, no real Chromium pages.
- The dataset, templates, features, model and locked benchmark were authored in the
  same round; high in-distribution numbers are a pipeline sanity check, not evidence
  of real-desktop reliability.
- This is a tiny sparse linear model with engineered features, **not** a 1.5B–4B
  neural SFT LLM planner (that item remains open/unchecked).
- It never emits destructive/secure/disabled targets or raw coordinates; destructive
  intent or an ungrounded request becomes a single safe `ask` node.
- Confidence is a calibrated linear-logit score, not an LLM token probability.

## Reproduction

```bash
make dataset-planner
make train-planner-v1
make bench-planner
make planner-demo
```
