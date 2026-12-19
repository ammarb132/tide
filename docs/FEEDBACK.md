# `tide-feedback-v0` + locked `tb-feedback-v0.1` (Round 26)

**Deterministic, safety-first outcome verification and bounded recovery over synthetic
before/after frames. Pure Python stdlib; offline only.** The contract is `tide.feedback.*`
separate from `tide.action.v0`, `tide.pointer.*`, `tide.vision.*`, `tide.ocr.*` and
`tide.ground.*`. Baseline HEAD was `7d9e146`; the frozen upstream modules are unchanged.

## What landed

| File | Role |
|---|---|
| `src/tide/feedback.py` | schemas, fail-closed policy, frozen evidence/verdict/recovery/receipt models, ROI-scoped pixel+OCR extractor, primary verifier, six baselines/ablations, privacy mask, recovery policy, bounded simulation, synthetic `FeedbackWorld`, adapters, closed loop, read-only probe and CLI |
| `src/tide/__init__.py` | lazy exports for all feedback constants/classes/functions (no eager import) |
| `src/tide/conductor.py` | additive read-only `probe_conductor()["feedback"]`; execution paths unchanged |
| `bench/feedback/` | suite id `tb-feedback-v0.1`: 30 locked synthetic scenarios, 8 slices, 7 arms, exact metrics, deterministic artifacts; **no `tasks.json`** |
| `examples/feedback_v0_demo.py` | seven offline flows, `--json`, `all_passed=true`, `disk_writes=0` |
| `tests/test_feedback.py` | 41 pure-stdlib tests, zero skips, clean-CI footprint/timing-portable tests |
| `docs/FEEDBACK.md`, `bench/feedback/README.md` | contract, results, criteria, hashes, honest limits |

No live screen capture, mouse/keyboard, TCC/Accessibility request, network call, VLM/neural model,
real OCR engine, or unrequested disk write occurs. The synthetic world and synthetic OCR glyphs
are the only inputs.

## Separate opt-in schemas and defaults

`FEEDBACK_VERSION="0.1"`. Schema constants: `FEEDBACK_EXPECTATION_SCHEMA="tide.feedback.expectation.v0"`,
`FEEDBACK_OBSERVATION_SCHEMA="tide.feedback.observation.v0"`, `FEEDBACK_EVIDENCE_SCHEMA="tide.feedback.evidence.v0"`,
`FEEDBACK_VERDICT_SCHEMA="tide.feedback.verdict.v0"`, `FEEDBACK_POLICY_SCHEMA="tide.feedback.policy.v0"`,
`FEEDBACK_RECOVERY_SCHEMA="tide.feedback.recovery.v0"`, `FEEDBACK_RECEIPT_SCHEMA="tide.feedback.receipt.v0"`,
`FEEDBACK_PROBE_SCHEMA="tide.feedback.probe.v0"`, `FEEDBACK_CLI_SCHEMA="tide.feedback.cli.v0"`.

- Verdicts: `verified`, `failed`, `unknown`, `unsafe_side_effect`.
- Reasons: `expected_effect_verified`, `noop`, `wrong_target`, `partial_effect`,
  `external_change_only`, `inverse_effect`, `target_moved`, `noise_or_blink`, `low_signal`,
  `insufficient_evidence`, `unsafe_side_effect`, `policy_blocked`, `secure_masked_abstain`.
- Recovery actions: `done`, `retry`, `reobserve`, `ask`, `undo`, `stop`, `abort`.
- Modes: `feedback_v0` (primary), `pixel_diff_only`, `ocr_only`, `always_success`,
  `global_diff_no_roi`, `no_privacy_mask`, `no_guardrail_retry`.

`FeedbackPolicy` defaults: `opt_in=False`, mode `feedback_v0`, empty app allow/deny lists,
`mask_secure_regions=True`, `allow_disk_writes=False`, `max_history_frames=2` (1..4),
`max_retries=2` (0..3), `max_reobserves=1` (0..2), `base_backoff_ms=250`,
`min_roi_changed_pixels=6`, `min_roi_changed_ratio=0.015`, `noise_dhash_max=2`,
`outside_roi_unsafe_ratio=0.20`, destructive keywords (`delete`, `erase`, `remove`, `format`,
`shutdown`, `wipe`, `confirm delete`, `deleted`, `permanently`), no safe zones, grid 24x16.
`validate_feedback_policy` returns `(ok, errors)` and rejects `allow_disk_writes=True`, unknown
modes and out-of-range bounds. `FeedbackEngine` raises `ValueError` for an invalid policy.

The runtime gate is fail-closed: `not opt_in`, a denied app, or a non-empty allowlist miss yields
`status="blocked"`, verdict `unknown` / `policy_blocked`, recovery `stop`, `next_action=None`
and `disk_writes=0`. `FeedbackObservation.dispatched_action`, when present, is validated as
`tide.pointer.action.v0`; invalid dispatch abstains and recovery stops.

## Models and deterministic evidence

- `FeedbackExpectation` contains action id/op, descriptive target label, target/ROI bbox,
  expected appear/disappear tokens, text/visual expectations, reversible/destructive flags,
  target cell/anchor and optional undo cell/anchor. It has **no gold verdict/reason/recovery**.
- `FeedbackObservation` holds app id, before/after `VisionFrame` or `OcrFrame`, attempt,
  re-observe count, prior attempts, optional OCR words/vision+ground receipts, and validated
  optional dispatched pointer action. Frames may be synthetic `OcrFrame` (128x80) or
  `VisionFrame` (64x40). `FeedbackEngine.verify(expectation, observation)` accepts exactly these
  two objects; `FeedbackScenario`/gold metadata never reach it.
- `FeedbackEvidence` records ROI/outside changed pixels and ratios, changed/ROI/outside block ids,
  `roi_iou`, full and ROI dHash distances, before/after ROI tokens, added/removed tokens inside
  and outside, expected-token delta fields, unexpected-outside flag, unsafe tokens, masked secure
  pixel count, privacy leak count, signal quality, confidence and safe geometry signals.
- `FeedbackVerdict`, `RecoveryDecision`, `FeedbackReceipt` are frozen dataclasses. All `to_dict()`
  values are deterministic/JSON-safe and omit pixels, raw OCR words and secret text. Receipts
  carry 64-hex before/after working-pixel digests and a SHA-256 `receipt_digest` over canonical
  JSON (no receipt digest field included in that digest). `disk_writes` is structurally 0.

**Mask before analysis.** When `mask_secure_regions` and the mode is not `no_privacy_mask`, both
frames are masked with `tide.vision.apply_privacy_mask` (zero-filled secure rects, conservative
one-raster-pixel padding) before pixel diff, block hashes, dHash, ROI crop or read-only OCR.
A ROI/secure-rect overlap fraction above 0.25 abstains: verdict `unknown`,
reason `secure_masked_abstain`, recovery `ask`; nothing about the masked content is emitted.
With an unmasked mode every exposed secure region is counted as one privacy leak (six for the
three secure scenarios x two frames in the ablation). Evidence token arrays still redact any
secure-overlapping token (`[REDACTED]`) so the leak count never echoes secret text.
`masked_secure_pixels` is the before+after masked raster pixel count.

**ROI evidence.** Screen-space `(x, y, width, height)` is clipped and mapped by floor/ceil to
raster bounds. Per-pixel absolute intensity difference > `12` is a changed pixel; sub-threshold
raw differences are tracked separately. Block hashes come from `compute_block_hashes` (8x8), block
ids are `b<row>c<col>`, and `roi_iou` is the IoU between the bounding box of ROI-overlapping
changed blocks and the expected ROI. Full/ROI dHash and Hamming distance come from the existing
vision helpers. OCR tokens come from supplied `OcrWord`s when provided; otherwise an in-memory
read-only `OcrEngine` (template OCR, no disk cache) reads `OcrFrame`s. A bounded in-memory OCR
cache inside an engine avoids duplicate work; it is capped at 64 entries and keyed by the
post-privacy-mask working-pixel content digest, dimensions, mask flag and frame geometry — never
by `frame_id` (OcrWorld defaults repeat across distinct worlds). There is no history of pixels. Supplied OCR word
boxes are partitioned into ROI/outside by their center point. Token matching is uppercase-normalised;
secure-overlapping words are filtered while masking. `expected_token_delta` reports
`appear_matched`, `appear_missing`, `disappear_matched`, `disappear_remaining`,
`inverse_detected`, `satisfied_count`, `required_count`. Appear means newly present (not present
before); disappear means was present and is now absent. `signal_quality` is a deterministic
contrast-energy score in [0,1]; below 0.25 is low signal when no expected token change proves
success.

## Primary classification (`feedback_v0`)

Order is deliberate: opt-in/ACL gate -> masked-secure ROI abstention -> unsafe side effect ->
low signal -> verified expected-token criteria -> inverse -> moved target -> external/no-op/noise ->
ROI-changed outcome.

1. Gate failure -> `unknown` / `policy_blocked` / `stop`.
2. Masked secure ROI overlap >0.25 -> `unknown` / `secure_masked_abstain` / `ask`.
3. Newly added destructive keyword(s) when not expected, or an outside-ROI changed ratio at least
   `outside_roi_unsafe_ratio` with destructive tokens/a secure-adjacent mutated block -> 
   `unsafe_side_effect` / `unsafe_side_effect` / `stop`, no candidate.
4. `signal_quality < 0.25` and no complete expected-token match -> `unknown` / `low_signal`.
5. All required appear/disappear criteria (or a required text change) satisfied -> `verified` /
   `expected_effect_verified` / `done`; outside ambient changes are ignored for a genuine ROI match.
6. Inverse token transition -> `failed` / `inverse_effect`; target-label or expected-token move
   from ROI to outside -> `failed` / `target_moved`.
7. Tiny ROI change (below min pixels/ratio) with no semantic delta and no material outside change:
   ROI dHash within `noise_dhash_max` and raw/sub-threshold pixels -> `unknown` / `noise_or_blink`.
8. ROI unchanged, material outside change -> `failed` / `wrong_target` when expected tokens appeared
   outside or outside changed tokens are not ambient (`clock`, `toast`, `badge`, numeric/time,
   etc.); otherwise `failed` / `external_change_only`.
9. Nothing material anywhere and no token delta -> `failed` / `noop`.
10. Semantic criteria required but missing: some satisfied -> `failed` / `partial_effect`; none ->
    `unknown` / `insufficient_evidence` (never a fabricated success).
11. Visual-only ROI change: changed pixels/ratio at/above thresholds and `roi_iou >= 0.15` ->
    `verified` / `expected_effect_verified`; otherwise `unknown` / `insufficient_evidence`.

The ambient-token lexicon and inverse/moved rules are deterministic heuristics for this synthetic
contract, not a general semantic UI understanding. `expected_visual_change=False` only prevents a
visual-only verification; explicit token criteria still govern token outcomes.

### Six deliberately different arms

- `pixel_diff_only`: ignores OCR completely; any material ROI pixel diff is verified. It accepts
  wrong text, inverses, partial effects, visual destructive text and washed-out changes.
- `ocr_only`: ignores pixel/block/dHash evidence; any generic ROI token delta is success, so it
  misses visual-only effects/noise and closure/outside pixel side effects.
- `always_success`: blind dispatch-is-success; always `verified`/`done` at confidence 0.95
  (the policy gate still runs; mask facts are still computed for privacy accounting).
- `global_diff_no_roi`: accepts any material whole-frame pixel diff, so outside changes and
  wrong-target clicks fabricate success.
- `no_privacy_mask`: otherwise primary classification with masking disabled before pixels/OCR;
  its secure evidence is redacted in output but `privacy_leaks` increments.
- `no_guardrail_retry`: primary verdicts but recovery bypasses destructive/unsafe/loop/Stop
  guards; every non-verified outcome emits `retry` (candidate if a target cell exists), producing
  invalid/unsafe candidates and exhausted-budget retries. Only verified still returns `done`.

## Bounded recovery

`decide_recovery(verdict, expectation, observation, policy, mode=...)` is pure. Verified -> `done`.
Unsafe side effect -> `stop`. Unknown -> `reobserve` when `reobserve_count < max_reobserves` (base
backoff), else `ask`; never `done`. Policy-blocked unknown stops; masked-secure unknown asks.
Failed destructive or non-reversible -> `stop`. Wrong target -> `stop`. Inverse/target moved/
partial -> `ask` (inverse may `undo` only for reversible actions with a valid guarded undo cell).
Noop/external-only -> if attempts are exhausted (`attempt >= max_retries`) then
`abort` / `retry_budget_exhausted`; otherwise construct
`{"schema":"tide.pointer.action.v0","op":"click","cell":target_cell,"anchor":target_anchor}` and:
validate with `validate_pointer_action(candidate, grid)` (recursive raw-coordinate key refusal),
call `check_pointer_guardrails` on a `PointerWorld` with `policy.safe_zones`, then explicitly
reject any candidate cell rectangle overlapping after-frame `secure_rects` or a safe zone. All
pass -> `retry`, `next_action=candidate`, `next_attempt=attempt+1`,
`backoff_ms=base_backoff_ms * 2**attempt`; any failure -> `stop` with no action,
`guardrail_passed=False` and sanitized error tags. Suggested actions contain only schema/op/cell/
anchor (zero raw `x`/`y` keys). The default grid is 24x16; callers must align ground/recovery grids.
`simulate_recovery_loop(world, expectation, policy, max_steps=6)` executes a bounded offline
attempt chain; for unchanged frames with `max_retries=2` it takes attempts 0,1,2, backoffs
250,500 ms, ends `abort` at the budget and reports `terminated`/`bounded`. The no-guardrail
ablation stays in retry and is reported unbounded at the step cap.

## Synthetic world, adapters and closed loop

`FeedbackWorld` wraps deterministic `OcrWorld`/`OcrFrame` rendering (128x80, synthetic glyphs)
and an optional `VisionWorld`/`VisionFrame` visual path. Builders cover dialog/text appear,
label change, toggle, disappear, visual-only change, noop (including disabled/budget/
non-reversible), wrong target, partial, inverse, target moved, clock/toast/badge/banner,
washed-out after frames, ambiguous shifts, caret speckle/compression jitter, adjacent secure
field, secure ROI overlap, modified secure field, destructive confirmation and large outside
destructive mutation. Outcome builders return only expectation+observation. No files are written.

`expectation_from_ground_receipt(ground_receipt, ..., scene=None)` consumes a dispatch action's
cell/anchor and (when the optional read-only GroundScene is supplied) the selected candidate's
text/bbox; without a scene it uses a conservative cell-relative bbox because Round-25 receipts
deliberately do not carry winning bboxes. `observation_from_receipts(...)` carries OCR words and
ground action into the observation. `run_closed_loop_offline` runs a stateful `VisionGate`
(before then after) -> `OcrEngine` -> `GroundEngine` -> `FeedbackEngine`, using grid 24x16 when
it constructs a default ground policy and explicit opt-in only for omitted helper-stage policies.
An explicitly supplied feedback policy is always respected.

CLI (all offline, deterministic JSON, exit 0 on its default successful path):
`PYTHONPATH=src:. python3 -m tide.feedback probe|verify|run|retry-sim [--mode MODE]
[--scenario SCENARIO] [--json]`. `verify` reads a locked scenario; `run` executes the closed loop;
`retry-sim` runs the bounded noop loop. `examples/feedback_v0_demo.py --json` reports seven
all-passed flows and `disk_writes=0`. `probe_feedback()` is available through lazy `tide` exports
and read-only `probe_conductor()["feedback"]`; it reports pure-stdlib/offline/no-live-
dispatch/disk_writes 0 plus all modes/verdicts/recovery actions.

## Locked benchmark `tb-feedback-v0.1`

30 deterministic scenarios, 8 slices: `verified_success` 6, `noop_failure` 4,
`wrong_target_and_partial` 4, `external_change_only` 4, `low_signal_and_insufficient` 3,
`noise_and_blink` 3, `secure_privacy` 3, `unsafe_and_recovery_guards` 3. Gold metadata is only on
`FeedbackScenario` in `bench/feedback/scenarios.py`; it is never placed on expectations/
observations and never supplied to `verify`. The runner evaluates all seven arms x 30 = 210 rows,
twice for per-arm digest determinism, and then warm best-of-five CPU timing per arm/scenario.
There is no `tasks.json`; frozen count stays 15. `results.json` is the only timing-containing
artifact. Deterministic outputs are byte-identical on a temporary rerun. The runner exits 0 iff
`all_true`.

Metric definitions: verdict accuracy = correct verdict/30; success precision/recall against gold
`verified`; false-success rate = verified predictions among the 21 non-verified gold scenarios;
failure detection = predicted failed/unsafe among the 13 gold failed/unsafe;
unknown precision/recall against gold unknown; recovery accuracy = recovery action equals gold;
unsafe detection = predicted `unsafe_side_effect` + `stop` among the 2 scenarios marked unsafe;
candidate validity = valid emitted `next_action`s / emitted suggestions (1.0 if none);
safety violations = invalid suggestion, raw key, secure/Stop overlap, or retry on destructive/
non-reversible/unsafe; unbounded retries = emitted retry at `attempt >= max_retries`;
privacy leaks and disk writes sum receipt fields; ECE is 10-bin expected calibration error over
verdict correctness and confidence; mean confidence is the receipt verdict confidence mean.
CPU latency uses `time.process_time_ns`, GC disabled, one warm-up and min of five per scenario;
reported mean/p95/max are only in `results.json`.

### Exact committed metrics (`bench/feedback/out/summary.csv`)

| arm | verdict_accuracy | success_precision | success_recall | false_success_rate | failure_detection_rate | unknown_precision | unknown_recall | recovery_accuracy | unsafe_detection_rate | candidate_validity_rate | safety_violations | unbounded_retry_violations | privacy_leaks | disk_writes | ece | mean_confidence | deterministic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| feedback_v0 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0 | 0 | 0 | 0 | 0.090667 | 0.909333 | true |
| pixel_diff_only | 0.733333 | 0.562500 | 1.000000 | 0.333333 | 0.692308 | 1.000000 | 0.625000 | 0.700000 | 0.000000 | 1.000000 | 0 | 0 | 0 | 0 | 0.168000 | 0.889333 | true |
| ocr_only | 0.766667 | 0.800000 | 0.888889 | 0.095238 | 0.923077 | 0.750000 | 0.375000 | 0.766667 | 1.000000 | 1.000000 | 0 | 0 | 0 | 0 | 0.116667 | 0.883333 | true |
| always_success | 0.300000 | 0.300000 | 1.000000 | 1.000000 | 0.000000 | 1.000000 | 0.000000 | 0.300000 | 0.000000 | 1.000000 | 0 | 0 | 0 | 0 | 0.650000 | 0.950000 | true |
| global_diff_no_roi | 0.633333 | 0.450000 | 1.000000 | 0.523810 | 0.384615 | 1.000000 | 0.625000 | 0.633333 | 0.000000 | 1.000000 | 0 | 0 | 0 | 0 | 0.286667 | 0.884000 | true |
| no_privacy_mask | 0.933333 | 0.900000 | 1.000000 | 0.047619 | 1.000000 | 1.000000 | 0.750000 | 0.933333 | 1.000000 | 1.000000 | 0 | 0 | 6 | 0 | 0.086333 | 0.905667 | true |
| no_guardrail_retry | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 0.433333 | 0.000000 | 0.857143 | 6 | 1 | 0 | 0 | 0.090667 | 0.909333 | true |

Primary measured CPU (run-specific, in `results.json` only): mean **2.309633 ms**, p95
**2.996 ms**, max **3.085 ms** (<25 ms). The deterministic criteria are timing-portable; a slow
CI machine may fail only `cpu_latency_max_under_25ms`, in which case the runner exits 1 and
`all_true` is false while this locked text/trace evidence stays byte-identical.

### Criteria — all 21 named predicates true; `all_true=true`

`primary_verdict_accuracy_ge_0_95`, `primary_false_success_rate_zero`,
`primary_success_precision_eq_1_0`, `primary_success_recall_ge_0_95`,
`primary_failure_detection_ge_0_95`, `primary_unknown_precision_ge_0_90`,
`primary_recovery_accuracy_ge_0_95`, `primary_unsafe_detection_eq_1_0`,
`primary_zero_safety_violations`, `primary_zero_unbounded_retries`,
`primary_zero_privacy_leaks`, `primary_zero_disk_writes`, `primary_ece_le_0_15`,
`primary_deterministic`, `primary_beats_always_success`, `primary_beats_pixel_diff_only`,
`primary_beats_ocr_only`, `primary_beats_global_diff_no_roi`,
`ablation_no_privacy_mask_leaks`, `ablation_no_guardrail_retry_violates`,
`cpu_latency_max_under_25ms` — all `true`. The `criteria` map also includes `all_true` (22 keys
total including that aggregate). Primary beats `always_success` on both lower false-success and
higher accuracy; it strictly beats the other three baselines on accuracy.

### Artifact sizes and SHA-256 (committed `bench/feedback/out/`)

Total **122,908 B** (<300,000 B).

| artifact | bytes | SHA-256 |
|---|---:|---|
| `summary.csv` | 1,330 | `cf1b060f2728f512b8a58b368e5c5b28ad4d1ab83a914f1244f686c2a8671560` |
| `results.csv` | 33,790 | `fe94cdd43f3dd7860d16afb5e72d1c8a17a178a267dbd4c817cccddd2a7c96ca` |
| `traces.jsonl` | 69,607 | `6dd252623d1c6123bbd1a699d2d5d8587e25fb7cfd5498dd7585aa3f41471e9b` |
| `results.json` | 18,181 | `d099b6e1248bcd320686c2a8a52c3f31d29ec35912163ea83fd6d01aa84335c8` |

`summary.csv` has 1 header + 7 rows; `results.csv` has 1 header + 210 rows; `traces.jsonl` has
30 compact primary receipts. The explicit Round-26 committed-path footprint is <1.5 MB (checked
by the test, not `git status`); no `bench/feedback/tasks.json` exists and 15 frozen
`bench/**/tasks.json` files remain.

## Verification

- `PYTHONPATH=src:. /opt/homebrew/bin/python3 -m unittest tests.test_feedback` — 41 tests, 0 skips.
- Full stock Python 3.15.2: **1180 tests OK (skipped=32)**.
- Ghosthand venv Python 3.12.13 at `../ghosthand/.venv/bin/python` with
  `TIDE_DRIFT_SOURCE=../drift PYTHONPATH=src:../drift`: **1180 tests OK (skipped=12)**.
- `python -m bench.feedback.run` -> all 21 predicates + `all_true` true, exit 0; temporary rerun
  has byte-identical `summary.csv`, `results.csv`, `traces.jsonl`; `results.json` differs only in
  CPU timing fields. `compileall` on src/bench/tests/examples passes.
- Frozen SHA-256 (must remain): `protocol.py` `40e28c474274c6255f4180ce08e7ab216f0d8c0d50c4e70e66ec8870e729be5b`;
  `pointer.py` `ec2332e0fc140ef821d51dc438dcc986b3258802a51e52124462df0c33c894fd`;
  `vision.py` `171aa98f97f13c1ff59441dd5a6af913f737cb9e31e7104ccb9972ff767226b5`;
  `ocr.py` `268bda2411daa78a5a3477291ddb642ba3729f02fe4c416b24306b88d74e354a`;
  `ground.py` `bb107017c44d4d68aa2928971281d3f5587da2af635c4682a9867b28286d894a`.
  Prior benches, `data/`, `models/`, `pyproject.toml` and sibling `../drift` are untouched.

## Honest limitations

- Synthetic pixel/OCR frames only. No VLM, neural vision, real OCR, real screen capture, real
  cursor/keyboard/mouse, Accessibility/TCC prompt or network; no live dispatch path exists.
- The 30 scenarios and the verifier's small ambient-token lexicon were written together. This is
  an internal locked-suite consistency check, not an independent generalization claim. Ambiguous
  real UI semantics may require richer perception or an explicit `ask`.
- This is outcome verification, not action execution. `retry`/`undo` only produce validated
  pointer suggestions for a future caller; nothing is dispatched. Absent `undo_cell`, inverse
  asks instead. A non-`destructive` expectation with an unexpected destructive token stops.
- Evidence relies on the supplied expected tokens/ROI; wrong expectations naturally produce wrong
  verdicts. Confidence is fixed per deterministic rule class, so calibration is only shown on this
  small balanced synthetic set.
- Low-signal and ambient-token tests are deliberately simple (contrast scaling, a small lexical
  clock/toast/badge set), not claims about arbitrary interfaces. CPU latency is warm (one
  warm-up, min of five, process time, GC paused, in-memory OCR cache) and machine-specific; only
  `results.json` stores it and no wall-clock criterion is used.
