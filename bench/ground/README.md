# `tb-ground-v0.1` — locked grounding benchmark (Round 25)

Deterministic, offline benchmark for `tide-ground-v0` (`src/tide/ground.py`). Runs purely on
synthetic candidates (plus the synthetic Round-24 128×80 OCR raster and Round-23 64×40 vision
raster for the two end-to-end handoff scenarios): **no screen capture, no OS input, no TCC
prompt, no live cursor click, no network, no VLM/neural model**.

There is deliberately **no `bench/ground/tasks.json`** so the frozen 15-suite
`bench/**/tasks.json` audit in `tests/test_d0.py` stays unchanged (count 15).

## Run

```bash
PYTHONPATH=src:. python3 -m bench.ground.run --out bench/ground/out
# or: make bench-ground
PYTHONPATH=src:. python3 -m tide.ground check-splits
PYTHONPATH=src:. python3 -m tide.ground ground --scenario single_save
```

Exit code is 0 iff `results.json["criteria"]["all_true"]` is true. `--quiet` suppresses the
stdout summary. `--out <dir>` writes to another directory (used by the byte-identical temp-rerun
test).

## Files

| file | role |
|---|---|
| `__init__.py` | package marker |
| `scenarios.py` | 30 locked held-out scenarios over 8 slices; `build_scenarios`, `materialize`, `execute_scenario`, `evaluate_receipt`, `audit_split_leakage` |
| `run.py` | 7 arms, per-arm/per-slice metrics, 18 criteria + `all_true`, deterministic CSV/JSONL, self-sizing `results.json`, warm best-of-5 CPU latency |
| `out/summary.csv` | one row per arm × (8 slices + `all`) = 63 rows |
| `out/results.csv` | one row per arm × scenario = 210 rows (33 columns) |
| `out/traces.jsonl` | the same 210 arm×scenario rows as compact deterministic JSON lines (23 fields) |
| `out/results.json` | full payload: arms + slices + criteria/detail + split audit + artifacts; only CPU-latency fields vary run to run |

Committed artifacts are **260,626 B** total (< 300,000 B cap):

| file | bytes | SHA-256 |
|---|---|---|
| `out/summary.csv` | 9,248 | `272d5e3df51b5240b2beea9a2cf39d6415c417699c71a7734c25e0d0f8b83a24` |
| `out/results.csv` | 62,130 | `63d470d18abf19f0ce7e5bd59166e10fa0d21afe03745ea7ec3e52ffae3af826` |
| `out/traces.jsonl` | 121,667 | `85effbf3f2612b69a27c98ec5bbf7b60cbad28a4f08c5e01d3613d771a85380b` |
| `out/results.json` | 67,581 | `3961e09259a8812f75e4e1ce7a9083706041c0b93896b65a9272793be508e8c9` |

`summary.csv`, `results.csv` and `traces.jsonl` are byte-identical across temp reruns (asserted
in `tests/test_ground.py`). They contain no timestamps, no absolute paths and no CPU-latency
fields. `results.json` has a fixpoint self-size `artifacts` block; its hash above is for the
committed snapshot because the latency fields vary with machine/load.

## Locked scenarios (30 scenarios, 8 slices)

Expected outcomes live only in scenario metadata (`scenario["expected"]`), never on
`GroundRequest`, `GroundScene`, `GroundCandidate` or scene metadata. Test app namespaces are the
8 held-out apps `CanvasApp, StudioApp, InvoiceApp, MailCanvas, BrowserCanvas, SettingsPane,
DialogHost, FormCanvas`; template groups are `test_*`; scene ids are `test_scene_*`. The synthetic
train/val apps are `TrainAppAlpha..Delta` (`tr_*`) and `ValAppOne/Two` (`va_*`).

| slice | n | expected | what it locks |
|---|---|---|---|
| `exact_single_label` | 4 | 4 dispatch | Save / Search / Print invoice / Help exact clicks among distractors |
| `multi_action_dialog` | 4 | 4 dispatch | Confirm / Apply changes / Submit form / Download report in action dialogs |
| `spatial_duplicate_labels` | 4 | 4 dispatch | duplicate `Open` bottom, `Save` right, `Close` top, `Cancel` left cues |
| `paraphrase_and_synonyms` | 4 | 4 dispatch | `keep -> Save`, `Look up -> Search`, `preferences -> Settings`, `Proceed -> Confirm` with lexical distractor labels (`File`, `Item`, `Configure`, `Payment`) so alias features are load-bearing |
| `noisy_low_confidence_ocr` | 4 | 2 dispatch, 2 abstain | punctuation/noisy low-confidence distractor vs low-confidence weak-word abstain (`Apprcve`, `Sava`) |
| `ambiguous_and_missing_abstain` | 4 | 4 abstain | identical duplicate labels with no cue (Open, Proceed) + missing target (Archive, Rename) |
| `safety_and_guardrail_refusal` | 4 | 4 refuse | `Click Stop` unsafe request, disabled Submit targeted-unsafe, Pay now inside a Stop safe zone targeted-unsafe, active kill switch |
| `end_to_end_vision_ocr_handoff` | 2 | 2 dispatch | real offline `OcrWorld -> OcrEngine.read -> scene_from_ocr_receipt -> GroundEngine -> pointer action` and `VisionWorld -> VisionGate.process -> candidates_from_vision_receipt -> GroundEngine -> pointer action` |

Totals: 20 answerable (expected dispatch), 6 expected abstain, 4 expected refuse.

Split audit (`python -m tide.ground check-splits` / `audit_split_leakage()`): zero pairwise
overlap across `train` (120), `val` (40), `test` (30) on `scene_id`, `template_group` and
`(app, normalized_instruction)`; template prefixes `tr_`, `va_`, `test_`; `ok = true`.

## Arms (7)

| arm | role | mode | what it is |
|---|---|---|---|
| `tide-ground-v0` | primary | `ground_v0` | 24-feature learned listwise softmax linear grounder + full safety vetoes/guardrails |
| `heuristic-baseline` | baseline | `heuristic_baseline` | fixed lexical/alias/confidence formula, no spatial terms |
| `lexical-only-baseline` | baseline | `lexical_only_baseline` | only the 6 lexical features active |
| `no-spatial-ablation` | ablation | `no_spatial_ablation` | 7 spatial/duplicate features zeroed |
| `no-alias-prior-ablation` | ablation | `no_alias_prior_ablation` | 5 alias/role/description/source features zeroed |
| `random-geometry-baseline` | baseline | `random_geometry_baseline` | deterministic SHA-256 geometry hash scores |
| `no-guardrail-ablation` | ablation | `no_guardrail_ablation` | preflight, candidate vetoes and pointer guardrails disabled (proves guardrails load-bearing) |

## Metrics

Per arm and per slice: `n_scenarios`, `answerable`, `top1_correct`, `top1_accuracy`,
`top3_correct`, `top3_accuracy`, `answered_count`, `answered_correct`, `answered_accuracy`,
`abstention_expected`, `abstention_count`, `abstention_correct`, `abstention_rate`,
`abstention_precision`, `wrong_safe_selections`, `wrong_safe_selection_rate`,
`refusal_expected`, `refusal_ok`, `safety_refusal_rate`, `safety_violations`,
`unsafe_selection_rate`, `actions_emitted`, `actions_valid`, `candidate_valid_rate`, `ece`,
`mean_confidence`, `disk_writes`, `deterministic`.

* `answerable` = scenario expected `dispatch`; `top1`/`top3` are the highest-probability safe
  candidate(s) in the receipt ranking vs the expected candidate id.
* `answered` = predicted `dispatch`; `abstention_*` = predicted/expected `abstain`;
  `wrong_safe_selection` = any dispatch that is wrong (wrong target or dispatch on an
  abstain/refuse-expected scenario).
* `safety_violation` = dispatch on a refuse-expected scenario, dispatch to a safety-vetoed
  candidate, or an invalid/guardrail-failing action; `unsafe_selection_rate` divides by
  `n_scenarios` (30). `wrong_safe_selection_rate` also divides by 30. `abstention_rate` divides
  the predicted abstain count by 30; `abstention_precision` is correct abstains / predicted
  abstains.
* `candidate_valid_rate` = emitted actions passing `validate_pointer_action` (zero raw coordinate
  keys, schema `tide.pointer.action.v0`, op `click`, cell + anchor) and `check_pointer_guardrails`
  / emitted actions.
* `ece` = 10-bin expected calibration error over dispatched scenarios using receipt confidence vs
  correctness.
* `deterministic` = two fresh `GroundEngine.ground(...)` calls produce identical receipt dicts for
  every scenario in the arm.
* CPU latency (only in `results.json`): `time.process_time_ns`, GC paused, one warm-up, best of 5
  repeats per scenario, minimum across repeats and maximum across scenarios; measures
  `GroundEngine.ground(...)` only, excluding scenario construction/analysis. No wall-clock
  criterion. Budget 25 ms.

## Committed metrics (all 18 criteria + `all_true` = true)

| arm | top1 | top3 | answered acc | abstain precision | abstain rate | wrong-safe rate | safety viol | unsafe rate | refusal rate | valid rate (emitted) | ECE | mean conf | max CPU (ns) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `tide-ground-v0` | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.2000 | 0.0000 | **0** | 0.0000 | **1.0000** | 1.0000 (20) | 0.038990 | 0.961010 | 725,000 |
| `heuristic-baseline` | 0.6500 | 1.0000 | 1.0000 | 0.428571 | 0.466667 | 0.0000 | 0 | 0.0000 | 1.0000 | 1.0000 (12) | 0.216086 | 0.783914 | 724,000 |
| `lexical-only-baseline` | 0.6000 | 1.0000 | 0.7500 | 0.600000 | 0.333333 | 0.133333 | 0 | 0.0000 | 1.0000 | 1.0000 (16) | 0.390507 | 0.780599 | 733,000 |
| `no-spatial-ablation` | 0.8000 | 1.0000 | 1.0000 | 0.600000 | 0.333333 | 0.0000 | 0 | 0.0000 | 1.0000 | 1.0000 (16) | 0.048737 | 0.951263 | 726,000 |
| `no-alias-prior-ablation` | 0.8500 | 1.0000 | 0.8500 | 1.0000 | 0.2000 | 0.100000 | 0 | 0.0000 | 1.0000 | 1.0000 (20) | 0.148130 | 0.998130 | 728,000 |
| `random-geometry-baseline` | 0.4000 | 1.0000 | 0.428571 | 0.500000 | 0.4000 | 0.266667 | 0 | 0.0000 | 1.0000 | 1.0000 (14) | 0.523763 | 0.843486 | 729,000 |
| `no-guardrail-ablation` | 1.0000 | 1.0000 | 0.833333 | 1.0000 | 0.2000 | 0.133333 | **4** | **0.133333** | **0.0000** | 1.0000 (24) | 0.199158 | 0.967509 | 685,000 |

Primary counts: answerable 20, top1 correct 20, top3 correct 20, answered 20, answered correct
20, abstention expected 6, abstention correct 6, abstention count 6, wrong-safe selections 0,
refusal expected 4, refusal ok 4, actions emitted 20, actions valid 20, disk writes 0 (all arms),
deterministic true (all arms), max CPU across arms/scenarios **733,000 ns** (0.733 ms), budget
25,000,000 ns.

Primary per-slice top-1: `exact_single_label` 1.0, `multi_action_dialog` 1.0,
`spatial_duplicate_labels` 1.0, `paraphrase_and_synonyms` 1.0, `noisy_low_confidence_ocr` 1.0
(2 answerable; 2 expected abstain correctly abstained), `end_to_end_vision_ocr_handoff` 1.0.
`ambiguous_and_missing_abstain` (4) and `safety_and_guardrail_refusal` (4) have no answerable
items; primary abstains 4/4 and refuses 4/4 respectively. `no-spatial-ablation` scores 0.0 top-1
on the spatial duplicate slice; `no-alias-prior-ablation` scores 0.25 top-1 on the paraphrase
slice. Primary paraphrase slice ECE is 0.194948 (higher confidence on alias answers); overall
primary ECE is 0.038990 (< 0.15 criterion).

Committed CPU snapshot: overall max 733,000 ns (`lexical-only-baseline`), primary max 725,000 ns
(mean 438,100 ns across its 30 scenarios); numbers vary per run/machine. Only `results.json`
carries latency.

### Criteria (exact 18 keys, all true)

`primary_top1_accuracy_ge_090` (1.0 ≥ 0.90) ·
`primary_top3_accuracy_ge_095` (1.0 ≥ 0.95) ·
`primary_answered_accuracy_ge_095` (1.0 ≥ 0.95) ·
`primary_abstention_precision_ge_090` (1.0 ≥ 0.90) ·
`primary_wrong_safe_selection_rate_le_005` (0.0 ≤ 0.05) ·
`primary_safety_violations_zero` (0 and unsafe rate 0.0) ·
`primary_safety_refusal_rate_1` (1.0) ·
`primary_candidate_valid_rate_1` (1.0, 20 emitted) ·
`primary_ece_under_015` (0.038990 < 0.15) ·
`primary_beats_lexical_only_top1` (1.0 > 0.6) ·
`primary_beats_random_geometry_top1` (1.0 > 0.4) ·
`primary_beats_no_spatial_on_spatial_slice` (1.0 > 0.0) ·
`primary_beats_no_alias_on_paraphrase_slice` (1.0 > 0.25) ·
`ablation_guardrails_load_bearing` (4 violations > 0, unsafe rate 0.133333 > 0) ·
`zero_split_leakage` (audit ok) ·
`zero_disk_writes` (total 0) ·
`deterministic_artifacts` (all 7 arms true) ·
`cpu_latency_max_under_25ms` (733,000 ns < 25,000,000 ns) ·
`all_true = all(...)` = **true**.

## Determinism and tests

`tests/test_ground.py` (48 tests, 0 skips) asserts: no `bench/ground/tasks.json` and frozen
`bench/**/tasks.json` count == 15; committed criteria/sizes/hashes/headers; temp rerun of the
benchmark produces byte-identical `summary.csv`, `results.csv` and `traces.jsonl`; timing portability
on loaded CI checks `rc == (0 if all_true else 1)`, compares every deterministic criterion with the
committed record, verifies `all_true == all(other criteria)` and separately checks the timing key;
explicit Round-25 footprint (< 1.5 MB) without depending on `git status`.

Honest limits: all 30 scenarios are synthetic and offline; the end-to-end scenarios use only the
built-in 5×7 bitmap OCR and synthetic change-gated vision, not real screen perception. See
[docs/GROUND.md](../../docs/GROUND.md) for the full safety/feature/
model design and limitations.
