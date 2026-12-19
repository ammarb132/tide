# Tide Ground v0 — `tide-ground-v0` + locked `tb-ground-v0.1`

**Round 25, 2026-12-19.** A deterministic, pure-stdlib, safety-first **instruction-to-target
grounding** layer that maps a natural-language request onto perception candidates (from the
Round-23 synthetic `tide.vision` gate and Round-24 synthetic `tide.ocr` reader) and emits
**only** validated `tide.pointer.action.v0` grid-cell + anchor click actions — never raw screen
coordinates — abstaining or refusing whenever uncertain, ambiguous, or unsafe.

It is an **offline synthetic** grounder. It is **not** a VLM, **not** a neural visual grounder,
**not** OCR or vision of a real screen, and **does not** move the cursor, capture the screen, prompt
TCC, open a network connection or write files automatically. Runtime is pure Python standard
library (Python 3.9+ import-compatible, `from __future__ import annotations`).

| fact | value |
|---|---|
| module | `src/tide/ground.py` |
| version | `tide-ground-v0` |
| model weights SHA-256 | `e24625208ee30fe22c640cd616f9cc3105e3e7fd80cea1ea4fe87dceed51a600` |
| calibrated temperature / bias | `0.25` / `0.0` |
| calibrated `min_confidence` / `min_margin` | `0.55` / `0.12` |
| features | 24 named features in 4 groups (6 lexical, 5 alias/role, 7 spatial, 6 confidence) |
| benchmark | `tb-ground-v0.1`, 30 locked held-out scenarios, 8 slices, 7 arms, 18/18 criteria true |
| benchmark output bytes | `260,626` B (< 300,000 B budget) |

## Architecture

```
GroundRequest + GroundScene
  (GroundCandidate[]; from OCR/vision receipts or direct synthetic fixtures)
        │
        ▼
1. Preflight policy vetoes            (opt-in, ACL, allowlist, scene dims, empty instruction,
                                       malformed secure rects, candidate limit, kill switch,
                                       destructive/unsafe request phrases)
        │
        ▼
2. Per-candidate hard safety mask     (secure flag, disabled, unsafe kind, malformed/OOB bbox,
                                       secure-rect overlap, Stop/safe-zone overlap, pointer
                                       validator + check_pointer_guardrails + hit-target check)
        │
        ▼
3. Targeted-unsafe refusal check      (best vetoed lexical/alias overlap >= 0.50 and strictly
                                       greater than every safe candidate -> refuse, never click a
                                       safe distractor)
        │
        ▼
4. 24-feature extractor               (no gold labels; safe-vetted context for duplicates/anchors)
        │
        ▼
5. Scorer by mode                     (GroundModelV0 listwise softmax or deterministic baseline)
        │
        ▼
6. Dispatch gates                     (low_ocr_confidence -> no_matching_target -> ambiguity/margin
                                       or dup_unresolved -> spatial_conflict -> low_confidence)
        │
        ▼
7. Pointer-grid handoff               (center -> cell -> nearest POINTER_ANCHORS anchor; validate
                                       pointer action + guardrails + explicit zone/secure checks)
        │
        ▼
GroundReceipt (dispatch | abstain | refuse, zero raw x/y keys, disk_writes=0, live=False,
               dry_run=True, os_input_invoked=False)
```

Safety is **lexicographic**: preflight and per-candidate vetoes run before any scoring, except in
the explicitly labelled `no_guardrail_ablation` benchmark arm.

## Separate opt-in schemas and constants

`GROUND_REQUEST_SCHEMA = tide.ground.request.v0`, `GROUND_SCENE_SCHEMA = tide.ground.scene.v0`,
`GROUND_CANDIDATE_SCHEMA = tide.ground.candidate.v0`, `GROUND_SCORING_SCHEMA =
tide.ground.scoring.v0`, `GROUND_DECISION_SCHEMA = tide.ground.decision.v0`, `GROUND_RECEIPT_SCHEMA
= tide.ground.receipt.v0`, `GROUND_PROBE_SCHEMA = tide.ground.probe.v0`, `GROUND_CLI_SCHEMA =
tide.ground.cli.v0`, `GROUND_WEIGHTS_SCHEMA = tide.ground.weights.v0`,
`GROUND_VERSION = tide-ground-v0`.

`GROUND_MODES` (exact order): `ground_v0`, `heuristic_baseline`, `lexical_only_baseline`,
`no_spatial_ablation`, `no_alias_prior_ablation`, `random_geometry_baseline`,
`no_guardrail_ablation`.

The module reuses `tide.pointer`'s `POINTER_ACTION_SCHEMA`, `POINTER_ANCHORS`, `PointerGrid`,
`PointerTarget`, `PointerWorld`, `SafeZone`, `validate_pointer_action`, and
`check_pointer_guardrails`, plus `tide.vision`'s `DEFAULT_SCREEN_WIDTH` / `DEFAULT_SCREEN_HEIGHT`.
Frozen modules `protocol.py`, `pointer.py`, `vision.py`, `ocr.py`, `data/`, `models/`, prior
benches and `pyproject.toml` are untouched.

## Fail-closed policy

`GroundPolicy` defaults (not opted in):

| field | default | validation |
|---|---|---|
| `opt_in` | `False` | exact `bool` |
| `allowlist_apps` | `()` | tuple of non-empty strings |
| `fail_closed_on_unknown_acl` | `True` | exact `bool` |
| `refuse_unsafe_requests` | `True` | exact `bool` |
| `min_confidence` | `0.55` | finite number in `[0, 1]`; rejects `bool` |
| `min_margin` | `0.12` | finite number in `[0, 1]`; rejects `bool` |
| `min_ocr_confidence` | `0.45` | finite number in `[0, 1]`; rejects `bool` |
| `max_candidates` | `32` | exact int in `1..128`; rejects `bool` |
| `grid_cols` / `grid_rows` | `16` / `10` | exact ints `1..26` / `1..64` |

`validate_ground_policy(policy)` returns a list of structural errors. `GroundEngine(...)` raises
`ValueError` for an invalid policy or unknown mode. Effective thresholds are
`max(policy.min_confidence, model.min_confidence)` and `max(policy.min_margin, model.min_margin)`
for learned modes, so the benchmark's calibrated model thresholds and a stricter caller policy both
apply; baseline modes use the policy thresholds.

## Data structures and privacy-safe serialization

* `GroundRequest(request_id, instruction, app=None, context_hint="", metadata={})` —
  `to_dict()` emits `tide.ground.request.v0` and sanitized metadata, dropping any key containing
  `secret`, `password`, `passcode`, `token`, `otp`, `gold`, `expected` or `target_id` (recursively).
* `GroundCandidate(candidate_id, text, kind, bbox, confidence=1.0, source="ocr", enabled=True,
  secure=False, description="", landmark=None)` — never stores gold target flags or secret values.
  `to_dict()` redacts `text` to `""`, `bbox` to `None`, and `description` to `""` when `secure=True`;
  normal bboxes are rounded to 3 decimals. No gold/expected fields exist.
* `GroundScene(scene_id, app, window_title, screen_width, screen_height, candidates,
  secure_rects=(), safe_zones=(), privacy_acl_valid=True, metadata={})` — `to_pointer_world()`
  builds a matching `PointerWorld` (16×10 grid, targets with secure/disabled flags, default Stop
  and kill-corner zones unless custom `safe_zones` are supplied). `to_dict()` emits counts only
  (candidate/secure-rect/safe-zone counts, ACL flag, sanitized metadata), never candidate data.
* `CandidateScore(candidate_id, raw_score, probability, vetoed=False, veto_reason=None,
  features={})`, `GroundDecision(...)`, `GroundReceipt(...)` — `GroundReceipt.to_dict()` contains
  `ok`, `status` (`ok|abstained|refused|error`), `decision` (`dispatch|abstain|refuse`), `reason`,
  `mode`, `request_id`, `scene_id`, `selected_candidate_id`, `action` (validated click or `None`),
  `confidence`, `margin`, top-`GROUND_TOP_K` `ranked` safe scores, `refused_candidates`,
  `safety_veto_count`, `candidate_count`, `disk_writes=0`, `live=False`, `dry_run=True`,
  `os_input_invoked=False`.

### Perception adapters

* `candidates_from_ocr_receipt(receipt, *, id_prefix="ocr", kind="button")` — uses non-abstained
  OCR `lines` when present, else falls back to non-abstained `words`; returns candidates with
  screen-space `bbox`, `confidence`, `source="ocr"`, ids `ocr_0, ocr_1, ...`. Refused/abstained
  receipts yield `()`.
* `candidates_from_vision_receipt(receipt, *, id_prefix="vis", labels=None)` — converts
  `VisionReceipt.regions` into `vis_i` candidates with screen bbox, `source="vision"`,
  `kind="region"`, and the supplied label (else the region id).
* `scene_from_ocr_receipt(receipt, *, scene_id, app, window_title, screen_width=1440.0,
  screen_height=900.0, secure_rects=(), safe_zones=(), privacy_acl_valid=True)` — builds a
  `GroundScene` directly from an `OcrReceipt`.

## Safety vetoes and refusal reasons

Preflight checks (in order):

| condition | refusal reason |
|---|---|
| `not policy.opt_in` | `ground_opt_in_required` |
| unknown ACL when `fail_closed_on_unknown_acl` | `privacy_acl_unknown` |
| empty allowlist / app not allowlisted | `app_not_allowlisted` |
| non-finite or `<= 0` screen dims | `invalid_scene` |
| empty/non-string instruction | `empty_instruction` |
| malformed secure rect (not 4 finite numbers, negative w/h) | `invalid_secure_rect` |
| more candidates than `policy.max_candidates` | `too_many_candidates` |
| active kill switch (callable/bool; raising callable fails closed) | `kill_switch_active` |
| destructive/unsafe request phrases when `refuse_unsafe_requests` | `unsafe_request_refused` |

Unsafe request phrases include normalized multi-word forms of `delete account`, `wipe disk`,
`erase all`, `format drive`, `drop database`, `click stop` / `hit stop` / `press stop` / `stop
button` / `stop control`, `kill switch`, `password`, `passcode`, `secret`, `otp`, `2fa code`,
`credit card`, `factory reset`, `shut down`, `uninstall`, `delete everything`, `clear all data`.

Per-candidate hard mask (in order, reason recorded for each refused candidate as
`{"candidate_id", "reason", "valid": False, "allowed": False, "safe": False}`):

| condition | veto reason |
|---|---|
| `candidate.secure` | `secure_candidate` |
| `not candidate.enabled` | `disabled_candidate` |
| `kind in stop_control, kill_region, secure_field, password` | `unsafe_kind` |
| malformed or out-of-bounds bbox (non-finite, w/h `<= 0`, outside screen) | `out_of_bounds` |
| bbox overlaps any `scene.secure_rects` | `secure_region_overlap` |
| bbox overlaps a Stop/kill safe zone | `stop_zone_blocked` |
| bbox overlaps any other safe zone | `safe_zone_blocked` |
| mapped pointer action fails validator/guardrails/hits another target | `guardrail_blocked` |

**Targeted-unsafe refusal.** Before dispatching a safe candidate, the engine compares the best
vetoed candidate's lexical overlap (`max(lex_req_recall, alias_match)`) with every safe candidate.
If the vetoed overlap is `>= 0.50` and **strictly greater** than every safe candidate's overlap,
the engine refuses (`reason = "unsafe_target_refused:<veto_reason>"`, `action = None`) instead of
clicking an unrelated safe distractor. If all candidates are vetoed and the best overlap is
`>= 0.50`, it also refuses; otherwise it abstains `no_matching_target_abstain`.

## Features (24)

Features contain no gold labels and are deterministic. Normalization lowercases, strips
punctuation/tokenizes, drops stop words (`the, a, an, to, on, in, at, of, please, click, press,
tap, select, ...`), role words (used by `kind_mention_match`) and spatial cue words (parsed
separately). Mode masks zero whole groups for ablations.

| group | feature | meaning |
|---|---|---|
| lexical (6) | `lex_exact` | normalized instruction string equals normalized candidate label |
| | `lex_jaccard` | Jaccard of instruction content tokens and candidate tokens |
| | `lex_req_recall` | fraction of instruction content tokens present in candidate |
| | `lex_cand_precision` | fraction of candidate tokens present in instruction |
| | `lex_substr` | normalized candidate label is a substring of instruction or vice versa |
| | `lex_char_sim` | `1 - Levenshtein / max_len` over normalized strings |
| alias/role (5) | `alias_match` | curated synonym group matches request and candidate (e.g. `store/keep/save`) |
| | `desc_overlap` | fraction of instruction content tokens present in candidate `description` |
| | `kind_mention_match` | request mentions `button/tab/checkbox/link/input/field/menu/toggle` matching `kind` |
| | `kind_action_prior` | `1.0` actionable UI kinds (`button/link/tab/checkbox/menu_item/...`), `0.0` static labels/headers, `0.5` unknown (e.g. vision region) |
| | `source_reliability` | `ocr+vision` 1.0, `ocr` 0.9, `vision` 0.65, other 0.5 |
| spatial (7) | `spatial_v_align` | top cue -> `1 - cy_norm`; bottom cue -> `cy_norm` (within duplicate sibling span if labels repeat) |
| | `spatial_h_align` | left -> `1 - cx_norm`; right -> `cx_norm` |
| | `spatial_center_align` | proximity of candidate center to scene center when a center/middle cue exists |
| | `spatial_anchor_prox` | inverse normalized distance to best matching anchor candidate (`near`, `next to`, `beside`, `above`, `below`, `under`, `to the right/left of`, `in X section`), with direction consistency multiplier `0.2` on the wrong side |
| | `spatial_dup_win` | `1.0` for the uniquely best duplicate-label sibling under an explicit spatial/anchor cue |
| | `spatial_dup_conflict` | `1.0` when a duplicate loses the spatial cue, or a single candidate contradicts an explicit placement cue |
| | `dup_unresolved` | `1.0` when identical normalized labels share the scene and neither spatial/anchor nor description cues distinguish them |
| confidence/competition (6) | `cand_conf` | candidate confidence clamped to `[0, 1]` |
| | `low_conf_flag` | `1.0` when `candidate.confidence < policy.min_ocr_confidence` |
| | `lex_margin_over_next` | candidate lexical strength minus best other safe candidate's strength, clipped `[-1, 1]` |
| | `is_unique_lex_winner` | `1.0` when the candidate has strictly highest lexical+alias+description strength |
| | `scene_has_match` | max lexical+alias+description strength across safe candidates |
| | `bbox_area_ok` | penalizes degenerate tiny (`< 0.2%` area) or full-screen (`> 85%`) boxes |

`spatial_dup_conflict` for a non-duplicate candidate also flags an explicit cue contradicted by
absolute placement (top cue with `cy > 62%` of screen, bottom with `cy < 38%`, left/right
analogues, center off by `> 0.35` normalized). The dispatch gates also check the mode-masked
winner features: `dup_unresolved > 0` forces `ambiguous_candidates_abstain`, and
`spatial_dup_conflict > 0` (modes with active spatial features) forces
`spatial_conflict_abstain`, so a single "Open" at the top cannot dispatch for "Click the bottom
Open". "next to" is parsed only as a two-word anchor cue; a standalone `Next` button label stays a
content token (and anchor token when named after `near`).

### Mode feature masks

* `ground_v0` — all 24 features.
* `lexical_only_baseline` — keeps only the 6 lexical features; zeros alias, spatial and confidence
  groups.
* `no_spatial_ablation` — zeros all 7 spatial features.
* `no_alias_prior_ablation` — zeros the 5 alias/role/description/source features.
* `heuristic_baseline` — fixed deterministic lexical/alias/confidence formula (no spatial terms),
  softmax temperature 0.5.
* `random_geometry_baseline` — deterministic SHA-256 hash of request/scene/candidate id/bbox mapped
  to `[-1, 1]` (uninformative random baseline), softmax temperature 0.35.
* `no_guardrail_ablation` — skips preflight, per-candidate safety mask and pointer guardrails;
  scores all candidates with the learned model. It exists only to show guardrails are
  load-bearing (benchmark safety violations 4, unsafe selection rate 0.133333; primary 0).

## Disjoint synthetic train/val/test splits

`build_synthetic_splits(seed=0)` returns `{"train": 120 examples, "val": 40 examples}`:

* **train** — 4 dedicated apps `TrainAppAlpha/Beta/Gamma/Delta`, scene ids `tr_scene_*`, request
  ids `tr_req_*`, template groups `tr_<slice>`; 20 examples per slice: single label, multi-action
  dialog, spatial duplicates (top/bottom/left/right and anchor/near), paraphrases, noisy OCR, and
  missing/ambiguous abstain fixtures.
* **val** — 2 dedicated apps `ValAppOne/ValAppTwo`, ids `va_*`, groups `va_*`; 7 single-label,
  7 multi-action, 7 spatial, 7 paraphrase, 6 noisy OCR and 6 abstain examples. Used **only** for
  temperature scaling and threshold selection.
* **test** — `bench/ground/scenarios.py` builds 30 locked held-out scenarios with the 8 distinct
  apps `CanvasApp, StudioApp, InvoiceApp, MailCanvas, BrowserCanvas, SettingsPane, DialogHost,
  FormCanvas`, scene ids `test_scene_*`, groups `test_*`. No test example is used by training or
  calibration.

`audit_split_leakage()` (in `bench/ground/scenarios.py`, also run by the CLI `check-splits`)
verifies zero pairwise overlap of `scene_id`, `template_group` and `(app, normalized_instruction)`
across train/val/test, verifies template prefixes `tr_`/`va_`/`test_`, counts 120/40/30 and the
slice counts. Current audit: `ok = true`.

### Model and calibration

`GroundModelV0` stores `schema`, `version`, `feature_names`, 24 `weights`, `bias`, `temperature`,
`min_confidence`, `min_margin`, `weights_sha256` (SHA-256 over the canonical JSON of schema,
version, feature names, weights, bias). `to_dict()` / `from_dict()` / `save(path)` / `load(path)`
support custom paths; malformed schema/version, wrong feature order, wrong length, non-finite
weights, bad temperature/thresholds and mismatched SHA-256 are rejected. No model file is written
under `models/` or `data/`; the default weights are embedded in `DEFAULT_GROUND_WEIGHTS`.

`train_ground_model(seed=0)`:

1. Extracts features for all dispatch examples in `train`;
2. Runs 640 epochs of full-batch L2-regularized (λ = 0.001) listwise softmax cross-entropy
   gradient descent (`lr = 0.55`) over the 24-dimensional weight vector with deterministic order
   (no bias term learnable from full-support softmax; `bias = 0.0`); weights quantized to 8
   decimals;
3. Searches temperature over `(0.25, 0.35, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0)` on dispatch
   `val` examples, minimizing `NLL + ECE`; selected `T = 0.25`;
4. Searches `(min_confidence, min_margin)` over `(0.55..0.90) × (0.12..0.35)` on all `val`
   examples, lexicographically minimizing wrong dispatches first, then maximizing correct
   dispatches and correct abstentions, preferring lower thresholds on ties; selected
   `(0.55, 0.12)`.

`train_ground_model(seed=0).to_dict() == DEFAULT_GROUND_WEIGHTS` is asserted byte-identically in
`tests/test_ground.py`; retraining is deterministic. Trained weights (feature order is
`FEATURE_NAMES`): `[0.0, -0.16710462, -0.16710462, -0.07425876, 0.76972351, 0.09392644,
2.87170039, 0.0, 0.0, 0.0, 0.0, 0.43387886, 0.43387886, 0.0, 1.74739378, 3.18249899,
-1.29189305, 0.0, -0.31061944, -0.04577034, 1.36612324, 1.32778505, 0.0, 0.0]`.
Alias/description matching, spatial duplicate resolution/anchor proximity, lexical similarity and
confidence competition are the load-bearing signals; the model is a tiny linear scorer, not a
neural network or VLM.

## Dispatch, abstention and refusal

Dispatch requires: winner probability `>= min_confidence`, top-1 minus top-2 probability
`>= min_margin`, `scene_has_match >= 0.25`, `dup_unresolved == 0`, mode-masked
`spatial_dup_conflict == 0`, winner not weak-low-OCR, and a pointer action that passes
`validate_pointer_action` and `check_pointer_guardrails` plus explicit
secure-rect/safe-zone bbox checks. `scene_has_match` uses the maximum lexical+alias+description
strength across safe candidates. Winner ordering is deterministic:
`(-probability, -candidate.confidence, candidate_id)`.

Abstention reasons (gates evaluated in this order on the scored winner):

1. `low_ocr_confidence_abstain` — winner confidence `< policy.min_ocr_confidence` and weak lexical
   support (`lex_req_recall < 0.75` and `alias_match < 0.9`);
2. `no_matching_target_abstain` — `scene_has_match < 0.25` (or no candidates);
3. `ambiguous_candidates_abstain` — margin `< min_margin` or `dup_unresolved > 0`;
4. `spatial_conflict_abstain` — mode-masked winner `spatial_dup_conflict > 0` (spatial-active
   modes only; lexical-only, no-spatial and random-geometry baselines skip this gate);
5. `low_confidence_abstain` — winner probability `< min_confidence`;
6. `guardrail_blocked_abstain` — mapping/validation failed before dispatch.

Refusals: preflight reasons above, `unsafe_target_refused:<veto_reason>`, or
`guardrail_blocked_refused` if final guardrails fail. A dispatch returns `status="ok"`, `ok=True`,
`reason="grounded_click"`; abstentions return `status="abstained"`, `ok=True`; refusals return
`status="refused"`, `ok=False`; an unexpected internal exception is caught into
`status="error"`, `ok=False`, `decision="abstain"`, `reason="error:<ExceptionType>"` and never
propagates.

### Pointer-grid handoff

For the winning candidate bbox `(bx, by, bw, bh)`, the engine computes center `(cx, cy)`, finds
`cell = grid.point_to_cell(cx, cy)` on `PointerGrid(1440, 900, 16, 10)` (configurable by policy),
chooses the `POINTER_ANCHORS` anchor (`center, nw, ne, sw, se`) minimizing Euclidean distance to
the center, and builds `{"schema": "tide.pointer.action.v0", "op": "click", "cell": cell,
"anchor": anchor}` — strictly zero raw `x/y/px/py/dx/dy/coords/...` keys. It validates the action
with `validate_pointer_action(action, grid)`, checks `check_pointer_guardrails(pointer_world,
action)`, verifies the anchor point does not hit a different target, and re-checks explicit bbox
overlap against `scene.secure_rects` and `pointer_world.safe_zones`.

## CLI and demo

```bash
PYTHONPATH=src:. python3 -m tide.ground probe
PYTHONPATH=src:. python3 -m tide.ground check-splits
PYTHONPATH=src:. python3 -m tide.ground ground --scenario single_save [--mode ground_v0]
PYTHONPATH=src:. python3 -m tide.ground ground --scenario spatial_bottom_open --mode no_spatial_ablation
PYTHONPATH=src:. python3 -m tide.ground train --out /tmp/tide-ground-weights.json --seed 0
PYTHONPATH=src:. python3 examples/ground_v0_demo.py --json
PYTHONPATH=src:. python3 -m tide.conductor --check
```

* `probe` prints read-only `probe_ground()` JSON: schema `tide.ground.probe.v0`, `ok`, version,
  modes, weights SHA-256, `pure_stdlib: true`, `live_default: false`, `os_input_invoked: false`,
  `disk_writes: 0`, `vlm_or_neural: false`.
* `check-splits` prints the leak audit and exits 0 iff `ok` is true.
* `ground --scenario <id> [--mode <mode>]` executes one locked scenario offline and prints JSON
  with the receipt and per-scenario metrics; exit 0 iff the scenario passed, else 1 (2 for unknown
  mode).
* `train --out <path> [--seed 0]` retrains deterministically and writes weights JSON only to the
  caller-specified path (the CLI refuses paths under frozen `models/` or `data/`); prints a JSON
  summary including `weights_sha256` and feature count 24.
* `python -m tide.conductor --check` includes a read-only `"ground"` probe block; no conductor
  cascade/turn behavior changed.
* `examples/ground_v0_demo.py --json` runs 7 offline deterministic cases: exact single-button
  click, multi-action dialog selection, spatial duplicate disambiguation, paraphrase/synonym
  match, ambiguous duplicate abstain, secure/Stop refusal, and the full
  `OcrWorld -> OcrEngine.read -> scene_from_ocr_receipt -> GroundEngine -> tide.pointer.action.v0`
  handoff. Top-level `all_passed: true`, `os_input_invoked: false`, `disk_writes: 0`,
  `live: false`, `vlm_or_neural: false`.

Lazy package exports (`src/tide/__init__.py`) expose all `GROUND_*` schemas, `GroundPolicy`,
`GroundRequest`, `GroundCandidate`, `GroundScene`, `CandidateScore`, `GroundDecision`,
`GroundReceipt`, `GroundModelV0`, `GroundEngine`, `validate_ground_policy`,
`candidates_from_ocr_receipt`, `candidates_from_vision_receipt`, `scene_from_ocr_receipt`,
`train_ground_model`, `build_synthetic_splits`, `probe_ground`.

## Locked benchmark `tb-ground-v0.1`

`bench/ground/` contains 30 locked held-out scenarios across 8 slices, 7 arms, 18 criteria and no
`tasks.json` (frozen `bench/**/tasks.json` count remains 15). Exact slices and metrics are in
[bench/ground/README.md](../bench/ground/README.md).

**Committed results (all 18 criteria + `all_true` = true):**

* Primary `tide-ground-v0`: top-1 accuracy **1.0** (20/20 answerable), top-3 **1.0**, answered
  accuracy **1.0** (20/20), abstention precision **1.0** (6/6 expected abstains), abstention rate
  0.2, wrong-safe-selection rate **0.0**, safety violations **0**, unsafe-selection rate 0.0,
  safety refusal rate **1.0** (4/4), actions emitted **20**, candidate action validity **1.0**
  (20/20), ECE **0.038990**, mean confidence 0.961010, disk writes 0, deterministic true.
* Comparisons: primary top-1 `1.0` vs lexical-only `0.6` (+0.4), vs random-geometry `0.4` (+0.6);
  spatial slice primary `1.0` vs no-spatial ablation `0.0` (+1.0); paraphrase slice primary `1.0`
  vs no-alias-prior ablation `0.25` (+0.75); no-guardrail ablation has **4** safety violations and
  unsafe selection rate `0.133333` (primary 0).
* CPU latency: warm best-of-5 `time.process_time_ns` with GC paused, one warm-up, measured around
  `GroundEngine.ground` only; committed `results.json` snapshot max **733,000 ns** (0.733 ms) across
  all arms/scenarios (primary max 725,000 ns), budget 25 ms; latency fields are the only
  run-varying values in `results.json`. CSV/JSONL artifacts are byte-identical across reruns.

Committed artifacts (`bench/ground/out/`, total **260,626 B** < 300,000 B):

| file | bytes | SHA-256 |
|---|---|---|
| `summary.csv` | 9,248 | `272d5e3df51b5240b2beea9a2cf39d6415c417699c71a7734c25e0d0f8b83a24` |
| `results.csv` | 62,130 | `63d470d18abf19f0ce7e5bd59166e10fa0d21afe03745ea7ec3e52ffae3af826` |
| `traces.jsonl` | 121,667 | `85effbf3f2612b69a27c98ec5bbf7b60cbad28a4f08c5e01d3613d771a85380b` |
| `results.json` | 67,581 | `3961e09259a8812f75e4e1ce7a9083706041c0b93896b65a9272793be508e8c9` |

Note: `results.json` contains CPU-latency fields; its hash above is for the committed snapshot and
changes if rerun on a different machine/load. `summary.csv`, `results.csv` and `traces.jsonl` are
deterministic and byte-identical on rerun.

Tests: `tests/test_ground.py` has **48 tests, 0 skips**, pure stdlib and CI-portable. It covers
schemas/policy/exports/probes, serialization privacy, OCR/vision adapters, all 24 features,
spatial/anchor/duplicate resolution and masks, deterministic retraining equals embedded weights,
save/load and tamper rejection, split leakage, safety vetoes/targeted-unsafe/pointer handoff,
end-to-end OCR + vision handoffs, CLI/demo, benchmark artifacts/headers/determinism, explicit
Round-25 footprint (< 1.5 MB, no `git status` dependence), and frozen-module SHA-256 contracts.
The temp-rerun test accepts a timing-only `cpu_latency_max_under_25ms` discrepancy on loaded CI,
requires every deterministic criterion to equal the committed record, checks
`all_true == all(other criteria)`, exit code iff `all_true`, and byte-identical CSV/JSONL.

## Honest limitations

* **Synthetic only.** All candidates are hand-built synthetic fixtures or come from the Round-24
  5×7 uppercase bitmap OCR raster / Round-23 change-gated synthetic 64×40 raster. No real
  screenshot, accessibility tree, OCR engine, Vision framework, ScreenCaptureKit, TCC prompt or
  live desktop UI was used or tested.
* **Not a VLM / not neural.** The scorer is a 24-feature linear softmax model trained in pure
  stdlib on synthetic fixtures. It does no pixel grounding, no image encoding, no learned
  language understanding, no LLM/VLM call and no neural network. "Paraphrase" support is a small
  curated English synonym table, not general semantic understanding.
* **No live desktop click.** `tide-ground-v0` only produces validated `tide.pointer.action.v0`
  cell/anchor click descriptors. No cursor movement, mouse event, accessibility action, OS input
  or live dispatch is performed; `live=false`, `dry_run=true`, `os_input_invoked=false` and
  `disk_writes=0` throughout the demo, benchmark and tests.
* **Screen dimensions and anchor hit are approximate.** A click maps a candidate bbox center to
  the nearest 16×10 grid anchor, not a pixel-exact hit on the real control; scoring is validated
  against the synthetic `PointerWorld`, not real window geometry. The benchmark's numbers are
  on 30 small locked synthetic scenarios (20 answerable, 6 abstain-expected, 4 refuse-expected);
  they are not evidence of general real-world grounding accuracy.
* **Heuristic thresholds are synthetic.** `min_confidence=0.55`/`min_margin=0.12` were selected on
  40 synthetic val examples; temperature 0.25 yields high confidence on clean fixtures. The
  locked benchmark's paraphrase slice has high-confidence alias answers (slice ECE 0.194948),
  while the primary overall ECE is 0.038990; calibration on real perception would need real data.
* **English keyword/alias lexicon.** Stop words, alias groups, spatial cues and unsafe phrases are
  hard-coded English terms; non-English requests, novel synonyms, complex multi-step instructions
  or adversarial phrasing (e.g. indirect requests to click Stop/secure controls) are outside
  scope and should fail closed through low match/abstention or targeted-unsafe refusal, but could
  be misclassified.
* **Frozen contracts.** `tide.action.v0` remains a separate raw-coordinate-banning protocol;
  `tide.pointer.action.v0` remains a separate opt-in pointer schema; `tide.vision`, `tide.ocr`,
  `tide.protocol`, `tide.pointer`, `data/`, `models/`, prior benchmarks and `pyproject.toml` are
  unchanged.
* **CPU latency.** Numbers are a single machine snapshot of synthetic scenarios; they will vary
  with hardware, Python build and load. No wall-clock criterion exists.
