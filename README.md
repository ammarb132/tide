# Tide

**An open, state-first computer-control protocol, benchmark and model family.**

> **Status: Phase 0–1 + V2 full-control milestone.** Working protocol, simulator, TideBench-Web v0.1 (30 tasks), tide-d0 dataset, tide-gate v0 + tide-gate-web v0, d1-2B baseline, read-only macOS state, and the V2 stack: evented multi-surface world ledger → DAG executor → tb-parallel-v0.1 → tide-d1-dag-v0 → tide-plan-v0, wired end-to-end through `tide.live` / `tide.stream` / `tide.voice` (dry-run default), plus round-6 streaming-partial speculation with verified undo receipts (`tb-speculation-v0.1`), round-7 full-duplex local voice output (`tide.speak`, quiet by default), round-8 stdlib ledger-delta candidate gate (`tide-gate-v1`, `tb-gate-paraphrase-v0.1`), and round-9 expected-diff + calibrated stdlib verifier (`tide-verifier-v0`, `tb-verifier-v0.1`), and round-10 ledger-grounded structured DAG planner (`tide-plan-v1`, `tb-planner-v1.0`, pure stdlib over synthetic deterministic worlds — not a neural LLM/SFT planner), and **round-11 Tide Conductor** (`tide.conductor`: one safe-by-default profile/cascade/confirmation/multi-world/voice orchestrator + unified CLI, `tb-conductor-v0.1` 25/25 full & strict vs 9/25 legacy, all_true), plus rounds 12–17 streaming intent, verifier/gate-v2/world-model/flywheel artifacts, and **round-18 `tide-select-v0`** (tiny calibrated stdlib linear Bradley-Terry preference selector, default off in the Conductor, locked `tb-select-v0.1` all criteria true; see [docs/SELECTOR.md](docs/SELECTOR.md)).

Tide is the answer to one question: *can a small, local model reliably do what you ask on your Mac,
prove it happened, and feel instant — without a screenshot, a cloud call, or a chat reply?*

It is not another harness around someone else's model. It is a bet on three things:

1. **State beats pixels** for routine desktop control: an accessibility/DOM state graph is exact, cheap, hash-able and verifiable.
2. **A cascade beats a monolith**: a tiny gate picks among candidates in <100 ms; a small trained planner handles the rest; a frontier model is a last resort.
3. **The verifier is the data engine**: before-hash → action → after-hash → *verified*. Verified outcomes are free labels; corrections are preference pairs.

Read: **[V2 full-control plan](docs/V2_FULL_CONTROL.md)** · [the master plan](docs/MASTER_PLAN.md) · [the protocol](docs/PROTOCOL.md)

---

## The protocol in 20 seconds

```python
from tide import TideSim, validate_action

sim = TideSim({"app": "browser", "page": "home"})
state = sim.snapshot().to_dict()     # what a policy sees
print([e["id"] for e in state["elements"]])

out = sim.step({"op": "click", "element_id": "browser.nav.docs"})
print(out.ok, out.verified, out.effect)   # True True  page → docs

validate_action({"op": "click", "x": 10, "y": 20})  # ['raw coordinates are not allowed…']
```

Everything is JSON. There is no raw-coordinate action and no auto-submit. `type` never presses Enter.
`element_id` is revalidated against the live snapshot before dispatch. `verified:false` is a first-class
result — an action that can't be read back is not a success.

## Round 26 — `tide-feedback-v0` outcome verification + bounded recovery + locked `tb-feedback-v0.1` (2026-12-19)

**Additive, pure stdlib/offline; frozen `protocol.py`, `pointer.py`, `vision.py`, `ocr.py`, `ground.py`, `data/`, `models/`, prior benches and `pyproject.toml` untouched.**
- `src/tide/feedback.py`: separate opt-in `tide.feedback.*` expectation/observation/evidence/verdict/policy/recovery/receipt/probe/CLI schemas, fail-closed `FeedbackPolicy` (`opt_in=False`, no disk writes, bounded retries/reobserves/history), privacy mask **before** diff/block hash/dHash/OCR, ROI scope, threshold-12 pixel evidence, expected appear/disappear/inverse/moved/partial/noop/external/noise/low-signal/unsafe classification, and a pointer cell+anchor-only recovery policy with deterministic backoff and secure/Stop-zone checks. Includes a deterministic synthetic `FeedbackWorld`, receipt adapters, offline `VisionGate` → `OcrEngine` → `GroundEngine` → `FeedbackEngine` loop, lazy `tide` exports, read-only `probe_conductor()["feedback"]`, and `python -m tide.feedback probe|verify|run|retry-sim --json`.
- Locked `tb-feedback-v0.1` (`bench/feedback/`, **no `tasks.json`**, frozen 15-suite count): **30 scenarios / 8 slices / 7 arms (210 rows)**; **21 named criteria + `all_true` all true**. Primary `feedback_v0`: verdict/recovery/unsafe/candidate validity 1.000000, success precision/recall 1.0, false-success 0, safety/unbounded-retry/privacy-leak/disk-write violations all 0, ECE 0.090667, mean confidence 0.909333, warm CPU max 3.085 ms (timing only in `results.json`). Baselines: always-success accuracy 0.300000 / false-success 1.0; global-diff 0.633333 / 0.523810; pixel-only 0.733333 / 0.333333; OCR-only 0.766667 / 0.095238; `no_privacy_mask` leaks 6; `no_guardrail_retry` safety violations 6 / unbounded retries 1.
- `bench/feedback/out` is **122,908 B** (<300 KB): `summary.csv` 1,330 B `cf1b060f2728f512b8a58b368e5c5b28ad4d1ab83a914f1244f686c2a8671560`; `results.csv` 33,790 B `fe94cdd43f3dd7860d16afb5e72d1c8a17a178a267dbd4c817cccddd2a7c96ca`; `traces.jsonl` 69,607 B `6dd252623d1c6123bbd1a699d2d5d8587e25fb7cfd5498dd7585aa3f41471e9b`; `results.json` 18,181 B `d099b6e1248bcd320686c2a8a52c3f31d29ec35912163ea83fd6d01aa84335c8`. Temp rerun is byte-identical for CSV/JSONL and differs only in CPU timings in `results.json`.
- `tests/test_feedback.py`: 41 new pure-stdlib tests, **0 skips**; full stock 3.15.2 **1180 tests OK (skipped=32)**; Ghosthand venv 3.12.13 **1180 tests OK (skipped=12)**. `examples/feedback_v0_demo.py --json`: all 7 flows passed, `disk_writes=0`. Frozen hashes and the explicit committed-path footprint (<1.5 MB) are asserted. See [docs/FEEDBACK.md](docs/FEEDBACK.md) and [bench/feedback/README.md](bench/feedback/README.md).
- **Honest boundary:** all frames/OCR evidence is synthetic and offline; there is no VLM, real OCR, screen capture, cursor/keyboard dispatch, TCC request or network. The 30 scenarios and deterministic rule set are co-authored, so this is an internal locked-suite result, not a generalization claim. No live retry/undo is executed.

## Round 25 — `tide-ground-v0` safety-first instruction grounding + locked `tb-ground-v0.1` (2026-12-19)

**Additive, pure stdlib; `src/tide/protocol.py`, `src/tide/pointer.py`, `src/tide/vision.py`, `src/tide/ocr.py`, `data/`, `models/`, prior benches and `pyproject.toml` untouched.**
- `src/tide/ground.py`: separate opt-in `tide.ground.*` schemas (request, scene, candidate, scoring,
  decision, receipt, probe, cli, weights), `GROUND_VERSION="tide-ground-v0"`, 7 modes, fail-closed
  `GroundPolicy` (`opt_in=False`, empty allowlist, `fail_closed_on_unknown_acl=True`,
  `refuse_unsafe_requests=True`, min_confidence 0.55, min_margin 0.12, min_ocr_confidence 0.45,
  max_candidates 32 in 1..128, 16x10 grid) + `validate_ground_policy`; privacy-safe
  `GroundRequest`/`GroundCandidate`/`GroundScene` (`to_dict` redacts secure text/bbox/description,
  strips secret/gold/expected/target_id metadata, scene emits counts only), `CandidateScore`,
  `GroundDecision`, `GroundReceipt` (`disk_writes=0`, `live=False`, `dry_run=True`,
  `os_input_invoked=False`). OCR/vision adapters `candidates_from_ocr_receipt` (non-abstained
  lines, else words), `candidates_from_vision_receipt` (regions + optional labels),
  `scene_from_ocr_receipt`.
- Lexicographic safety veto before scoring (except `no_guardrail_ablation`): opt-in, unknown ACL,
  allowlist, invalid scene dims, empty instruction, malformed secure rects, candidate limit,
  active kill switch, destructive/unsafe request phrases; per-candidate secure/disabled/
  unsafe-kind/out-of-bounds/secure-rect overlap/Stop or safe-zone overlap/pointer guardrail
  vetoes recorded as refused candidates; targeted-unsafe refusal (best vetoed lexical/alias
  overlap ≥ 0.50 strictly above every safe candidate) refuses instead of clicking a safe
  distractor. Dispatch emits only a validated `tide.pointer.action.v0` click with `cell`+`anchor`
  (zero raw x/y keys), re-checked via `validate_pointer_action`, `check_pointer_guardrails` and
  explicit secure/safe-zone bbox overlap.
- 24 named features in `FEATURE_NAMES` (6 lexical, 5 alias/role/source, 7 spatial/duplicate, 6
  confidence/competition) with curated English alias map, kind priors, spatial
  top/bottom/left/right/center + anchor (`near`, `next to`, `beside`, `above`, `below`, `under`,
  `to the right/left of`, `in X section`) resolution, duplicate-label win/conflict/unresolved
  logic and mode feature masks for lexical-only / no-spatial / no-alias arms.
- Deterministic pure-stdlib synthetic splits: 120 train across TrainAppAlpha..Delta (`tr_*`), 40
  val across ValAppOne/Two (`va_*`), 30 locked held-out test scenarios across 8 test apps
  (`test_*`); `audit_split_leakage()` verifies zero overlap on scene_id, template_group and
  `(app, normalized_instruction)` (`ok=true`, `check-splits` exit 0). `GroundModelV0` sparse-linear
  24-weight listwise softmax model + val-only temperature/threshold calibration; trained
  `DEFAULT_GROUND_WEIGHTS` embedded (weights SHA-256
  `e24625208ee30fe22c640cd616f9cc3105e3e7fd80cea1ea4fe87dceed51a600`, temperature 0.25, bias 0.0,
  min_confidence 0.55, min_margin 0.12); `train_ground_model(seed=0).to_dict() ==
  DEFAULT_GROUND_WEIGHTS` byte-identically; save/load only at caller-specified paths, CLI refuses
  `models/`/`data/`. `GroundEngine.ground` fail-closed preflight → veto → score →
  dispatch/abstain/refuse/error; abstain reasons `low_ocr_confidence_abstain`,
  `no_matching_target_abstain`, `ambiguous_candidates_abstain`, `spatial_conflict_abstain`,
  `low_confidence_abstain`;
  read-only `probe_ground`; offline CLI `python -m tide.ground probe | check-splits | ground
  --scenario … [--mode …] | train --out … [--seed 0]`.
- Lazy `tide` exports for all `GROUND_*`/ground classes+helpers + add-only read-only
  `probe_conductor()["ground"]` key; no conductor cascade/turn behavior changed.
- Locked **`tb-ground-v0.1`** (`bench/ground/`, **no `tasks.json`**, frozen 15-suite audit intact):
  **30 scenarios × 8 slices** (exact_single_label 4, multi_action_dialog 4,
  spatial_duplicate_labels 4, paraphrase_and_synonyms 4, noisy_low_confidence_ocr 4,
  ambiguous_and_missing_abstain 4, safety_and_guardrail_refusal 4,
  end_to_end_vision_ocr_handoff 2 — last two instantiate offline OcrWorld/OcrEngine.read and
  VisionWorld/VisionGate) × **7 arms** (primary, heuristic, lexical-only, no-spatial, no-alias,
  random-geometry, no-guardrail); **all 18 criteria + `all_true` true**, out **260,626 B** < 300 KB,
  deterministic CSV/JSONL byte-identical across temp rerun. Primary top-1 **1.0** (20/20
  answerable), top-3 1.0, answered accuracy 1.0, abstention precision 1.0 (6/6), abstention rate
  0.2, wrong-safe rate 0.0, safety violations 0, safety refusal rate 1.0 (4/4), actions emitted
  20 with candidate action validity 1.0, ECE 0.038990, mean confidence 0.961010, disk writes 0,
  deterministic true; primary beats lexical-only top-1 0.6 (+0.4), random-geometry 0.4 (+0.6),
  no-spatial on spatial slice 0.0 vs 1.0, no-alias on paraphrase slice 0.25 vs 1.0; no-guardrail
  ablation 4 safety violations / unsafe selection rate 0.133333. Max CPU latency committed snapshot
  733,000 ns (primary 725,000 ns) via warm best-of-5 `time.process_time_ns` with GC paused
  (25 ms budget; only results.json latency varies). Artifacts: `summary.csv` 9,248 B
  `272d5e3df51b5240b2beea9a2cf39d6415c417699c71a7734c25e0d0f8b83a24`; `results.csv` 62,130 B
  `63d470d18abf19f0ce7e5bd59166e10fa0d21afe03745ea7ec3e52ffae3af826`; `traces.jsonl` 121,667 B
  `85effbf3f2612b69a27c98ec5bbf7b60cbad28a4f08c5e01d3613d771a85380b`; `results.json` 67,581 B
  `3961e09259a8812f75e4e1ce7a9083706041c0b93896b65a9272793be508e8c9`.
- `tests/test_ground.py` **48 tests, 0 skips** (~8.5 s standalone; targeted
  ground+ocr+vision+pointer+d0 **280 tests OK, 39.895 s**; full stock `unittest discover` **1139
  tests OK, skipped=32, 279.343 s**; Ghosthand venv Python 3.12.13 full suite with `TIDE_DRIFT_SOURCE=../drift` **1139 tests OK, skipped=12, 317.682 s**);
  `examples/ground_v0_demo.py --json` **7/7 all_passed** (`os_input_invoked=false`,
  `disk_writes=0`, `live=false`, `vlm_or_neural=false`); Makefile `bench-ground | ground-demo |
  ground-test`. Docs: [docs/GROUND.md](docs/GROUND.md) ·
  [bench/ground/README.md](bench/ground/README.md).
- **Honest limits:** synthetic candidates + 5×7 OCR raster / 64×40 vision raster only; not a VLM,
  not neural pixel grounding, not real OCR/vision; English curated alias/keyword tables; linear
  24-feature model; no live desktop cursor click, screen capture, TCC prompt, OS input or
  network; CPU latency is a single-machine snapshot. Detailed limits in
  [docs/GROUND.md](docs/GROUND.md).

## Round 24 — `tide-ocr-v0` opt-in privacy-safe synthetic OCR + locked `tb-ocr-v0.1` (2026-12-19)

**Additive, pure stdlib, synthetic 128×80 raster + built-in 5×7 font only; `src/tide/protocol.py`, `src/tide/pointer.py`, `src/tide/vision.py`, `data/`, `models/`, prior benches and `pyproject.toml` untouched.**
- `src/tide/ocr.py`: separate opt-in `tide.ocr.*` schemas (frame, capture, box, word, reading,
  receipt, probe, cli) and `OCR_MODES = template_ocr | raw_threshold_baseline |
  downsample_nearest_baseline | no_lexicon_ablation | no_privacy_mask_ablation`; fail-closed
  `OcrPolicy` (opt_in False, empty allowlist, mask_secure_regions True, store_raw_frames False
  rejected when True, max_history_frames 8 in 1..64, fail_closed_on_unknown_acl True, use_lexicon
  True, min_glyph_confidence 0.60, min_word_confidence 0.65, min_contrast 18, max_candidates 8);
  deterministic 5×7 bitmap `FONT_5X7` (49 distinct glyphs A–Z, 0–9, `. , : - / ! ? $ % # + ( )`;
  trimmed-template uniqueness + `render_glyph`); `OcrWorld`/`OcrElement`/`OcrFrame` 128×80
  rasterizer over 1440×900 (LCG noise, contrast scale/bias, 3×3 low-pass blur, artifacts, ROI,
  multi-line text, underline/caret, add/remove/move/update/shift_scroll/set_background/
  to_pointer_world with default Stop + kill-corner zones); `OcrFrame.to_dict()` drops raw pixels /
  text / secret-looking metadata keys and `canonical_digest()` applies `vision.apply_privacy_mask`
  BEFORE hashing; `OcrEngine.read` fail-closed gates (opt-in, ACL, allowlist, frame, secure rects),
  padded secure-rect masking (floor/ceil + 1 px → `SECRET_SENTINEL_FILL=0`) before digest/OCR/history,
  overlapping-tile median adaptive binarization + polarity-agnostic flat-halo filter + blur fallback
  + projection line/word/glyph segmentation (wide merged-blob split, pitch fallback) + 49-template
  matching (top-3 per glyph, soft/IoU score, confidence formula) + calibrated glyph/word abstention
  + 80-word pure-alpha UI lexicon tie-break (never digits/codes/abstained) + redacted secure words
  counted as `secure_chars_read` (never echoed) + bounded history; pointer-grid handoff maps
  non-abstained word/line bbox centers to 16×10 `PointerGrid` cell + nearest anchor → valid
  `tide.pointer.action.v0` click (no raw x/y keys) only after validator, guardrails and explicit
  SafeZone/secure-rect bbox overlap checks (`stop_zone_blocked`, `safe_zone_blocked`,
  `disabled_target_blocked`, `kill_switch`, `secure_region_overlap`, `secure_target_blocked`,
  `candidate_limit`); refused candidates never executable; `disk_writes=0`,
  `privacy_leaks=0` primary; `no_privacy_mask_ablation` leaks > 0.  `MacOcrAdapter` lazy double
  opt-in (`live=True` + `confirm_live_ocr=True`, injected `transport.capture()`/`recognize(frame)`
  only; missing transport → `ocr_backend_unavailable`; no confirm → `live_confirmation_required`;
  exceptions → `ocr_backend_failed`; never imports Vision/Quartz/ScreenCaptureKit or spawns
  anything); read-only `probe_ocr` (specs only, OSError/ImportError-safe); offline CLI
  `python -m tide.ocr probe | dry-run --app … [--opt-in] | read --scenario … [--mode …] | run --scenario … [--mode …]`.
- Lazy `tide` exports for OCR schemas/classes/helpers + add-only read-only `probe_conductor()["ocr"]`
  key wrapped in `try/except Exception`; no other conductor default/probe changed.
- Locked **`tb-ocr-v0.1`** (`bench/ocr/`, **no `tasks.json`**, frozen 15-suite audit intact):
  **30 scenarios × 8 slices** (single_word_labels 4, multi_line_dialog 4, noisy_and_low_contrast 4,
  punctuation_digits_otp 4, scroll_and_window_move 4 two-step, secure_field_no_read 4,
  blank_and_noise_abstain 3, safe_pointer_and_acl_refusal 3) × 34 steps × **5 arms**: **all 16
  criteria + `all_true` true**, out **190,031 B** < 300 KB, deterministic CSV/JSONL.  Primary
  `tide-ocr-v0`: word accuracy **1.0** (50/50), char accuracy **1.0** (0/307 edits), exact-field
  accuracy **1.0** (34/34), blank/noise false text **0**, ECE **0.090592**, mean confidence
  0.909408, privacy leaks **0**, secure chars read **0**, candidates **82** (all valid, rate 1.0),
  refused candidates 2, safety violations **0**, safety refusal rate **1.0** (3/3), disk writes 0,
  secrets leaked 0, deterministic true, max CPU **19,078,000 ns** (warm best-of-5
  `time.process_time_ns`, GC paused, engine pipeline only; mean 10,183,067 ns).  Other arms:
  raw-threshold word acc **0.56**, char 0.57329, exact 0.647059, ECE 0.050774, candidates 47;
  downsample-nearest word acc **0.1**, char 0.716612, exact 0.264706, ECE 0.684733, safety
  violations 1; no-lexicon word acc **0.98** (reads `SAVF` for degraded-E `SAVE`; noisy slice
  0.8 vs primary 1.0), ECE 0.070592; no-privacy-mask-ablation privacy leaks **6400**, secure chars
  read **46**, refused candidates 6, all other primary metrics 1.0/0.  Arm max CPU 19,214,000 ns.
  Hashes/sizes: `summary.csv` 6,953 B
  `cdc0901837c157673912cf51c515091c403cfb3860a5f17d823e53f10ba9b059`; `results.csv` 32,491 B
  `9edaeb19ca91cb30fbeb62005ce107b8347b2f96b8d7ac01460af2da780c2ac5`; `traces.jsonl` 113,047 B
  `77f85944d30964dd3358ee6c8b8789394600c07924e9a77794752eb8e18551a5`; `results.json` 37,540 B
  `8c6708ec44100a54ccfdba23a679877eb0462d9360caa9e438d03d510d53a7d4`.
- `tests/test_ocr.py` **78 tests, 0 skips** (~12.5 s); `examples/ocr_v0_demo.py --json` **7/7
  `all_passed`** (`os_ocr_invoked=false`, `live_ocr_invoked=false`, `real_cursor_moved=false`,
  `disk_writes=0`); Makefile `bench-ocr | ocr-demo | ocr-test`.  Docs:
  [docs/OCR.md](docs/OCR.md) · [bench/ocr/README.md](bench/ocr/README.md).
- **Honest limits:** synthetic 128×80 raster + fixed uppercase 5×7 bitmap font only — no VLM/
  neural/proportional/lowercase OCR, no real Vision.framework/ScreenCaptureKit/Quartz/TCC/screen
  capture, no live OCR backend (fake injected transport only in tests), no live cursor motion;
  adaptive mask is tuned to this synthetic distribution (blur fallback verified on labels whose
  fill is near background; strong fill/bg edges under blur can fragment halos); tiny lexicon
  tie-break can only fire under its stated confidence/top-3 conditions; no training/calibration
  fit.  Detailed limits in [docs/OCR.md](docs/OCR.md).

## Round 23 — `tide-vision-v0` opt-in change-gated vision + locked `tb-vision-v0.1` (2026-12-19)

**Additive, pure stdlib, synthetic 64×40 raster simulator only; `src/tide/protocol.py` and `src/tide/pointer.py` untouched.**
- `src/tide/vision.py`: separate opt-in `tide.vision.*` schemas (frame, capture, region, gate,
  receipt, probe, cli) and `VISION_MODES = change_gated | all_frames | block_hash_only | dhash_only |
  no_privacy_mask_ablation`; `VisionWorld`/`VisionElement`/`VisionFrame` deterministic 64×40
  rasterizer (1440×900 screen, 8×8 blocks → 40 hashes, LCG temporal noise, blink rect, secure
  pseudo-random pattern, add/remove/move/update/shift_scroll/set_background/to_pointer_world);
  `apply_privacy_mask` zeroes secure rects (floor/ceil + 1 raster px padding → `SECRET_SENTINEL_FILL=0`)
  before hashing/diffing; `compute_block_hashes`, `compute_dhash` (9×8 box, 64-bit),
  `hamming_distance`; `VisionGate(policy, pointer_world, mode).process(frame, kill_switch)` fail-closed
  on `opt_in`/allowlist/unknown ACL/malformed secure rect, exact-digest fast path, deadband 6,
  min 4 changed px, ≤3-px narrow cursor-blink filter, dHash threshold 2, bounded ring history
  (≤64, default 8), 8-connected components → sorted regions with confidence/evidence → pointer-grid
  click `{schema: tide.pointer.action.v0, op: click, cell, anchor}` (no raw x/y), validated by
  `validate_pointer_action` + `check_pointer_guardrails` + explicit secure-rect/SafeZone bbox
  overlap; refused proposals stay in `refused_candidates`; `privacy_leaks` = unmasked secure pixels
  hashed/diffed (0 primary), `disk_writes` always 0, receipts never carry pixels/secrets;
  `MacVisionAdapter` lazy double opt-in (`live=True` + `confirm_live_capture=True`, injected
  `transport.capture()` only; missing transport → `capture_backend_unavailable`; never spawns
  `screencapture`/imports ScreenCaptureKit); read-only `probe_vision`; offline CLI
  `python -m tide.vision probe | gate --scenario … [--mode …] | dry-run --app … [--opt-in] | run --scenario …`.
- Lazy `tide` exports + read-only `probe_conductor()["vision"]` key; no conductor behaviour change.
- Locked **`tb-vision-v0.1`** (`bench/vision/`, **no `tasks.json`**, frozen 15-suite audit intact):
  30 scenarios × 8 slices × 45 steps × 5 arms, out **220,851 B** < 300 KB, deterministic CSV/JSONL.
  **All 15 criteria + `all_true` true.** Primary `tide-vision-v0`: change precision/recall 1.0,
  noise/blink FP 0.0, static skip 1.0, mean region IoU 0.974278, recall 1.0, pixel-work saved
  0.325581 (all-frames 0.0), candidate validity 1.0 (15 candidates), safety violations 0,
  safety refusal rate 1.0, privacy leaks 0, disk writes 0, deterministic true, max CPU 5,344,000 ns
  (warm best-of-5, GC paused, no wall-clock criterion). Block-hash baseline noise FP 1.0; dHash
  baseline IoU 0.441113; `no-privacy-mask-ablation` privacy leaks **1644**.
  Hashes: `summary.csv` 6,141 B `b9c3687344c3deda39e4bf0c149aabc5b1515f1517a289730c5d169adfaf274c`;
  `results.csv` 44,308 B `0908a5dfe3602bc449b25720e04c63db62d575b1e2a3e28d25554d681e2a8569`;
  `traces.jsonl` 139,111 B `d200ea5d9b36fac47cea463baa6aef819fbe748b29aea2905512fd23a1503662`.
- `tests/test_vision.py` 65 tests, 0 skips; `examples/vision_v0_demo.py --json` 7/7 `all_passed`
  (`live_capture_invoked=false`, `disk_writes=0`); Makefile `bench-vision|vision-demo|vision-test`.
  Docs: [docs/VISION.md](docs/VISION.md) · [bench/vision/README.md](bench/vision/README.md).
  **Honest limits:** synthetic 64×40 raster simulator only — no VLM, no OCR, no live
  ScreenCaptureKit/TCC screen recording validated; adapter exercised with dry-run + fake transport;
  no real cursor movement.

## Round 22 — `tide-pointer-v0` opt-in grid pointer + locked `tb-pointer-v0.1` (2026-12-19)

**Additive, pure stdlib, offline simulator only; `src/tide/protocol.py` untouched.**
- `src/tide/pointer.py`: separate opt-in schema `tide.pointer.action.v0` —
  ops `move, click, double_click, right_click, drag, scroll`, addressing a
  `cell` (`A1`..`P10` on a 1440×900 16×10 `PointerGrid`) or a named `landmark`;
  `FORBIDDEN_COORD_KEYS` (`x, y, px, py, dx, dy, …`) rejected recursively.
  `tide.action.v0` still refuses raw coordinates verbatim (both tested).
  `PointerWorld` (targets, default Stop + kill-corner safe zones, cursor,
  history, digest) and one authoritative `check_pointer_guardrails` shared by
  sim + adapter: out-of-bounds, unknown landmark, Stop/kill/no-click/reserved
  zones, secure target, disabled target, kill switch, physical mouse moved.
  `TrajectoryConfig` defaults max_step 48 px, max_speed 2400 px/s, duration
  clamp(120+18√dist, 120, 650) ms extended only to respect caps, dt 16 ms,
  landing tolerance 1.5 px, arc ≤ 14 px. Profiles: `smooth_ease_out` (primary;
  cubic ease-out shape with cubic soft start + sine arc + landing
  micro-correction), `min_jerk`, `linear`, `teleport`, `overshoot_ablation`.
  `PointerController` pauses on `kill_switch` / `interrupt_at_step`
  (status `paused`, `button_down` released, zero click/drop after pause).
  `DriftPointerAdapter` lazy double opt-in: `live=False` dry-run returns mapped
  `smooth_move/click/double_click/right_click/drag_to/scroll` descriptors with
  zero transport/OS input; `live=True` without `confirm_live_pointer=True`
  refuses (`live_confirmation_required`) without importing Drift; missing
  Drift/PyObjC fails closed (`drift_unavailable`). `probe_pointer` is read-only.
- CLI: `python -m tide.pointer probe | plan --op click --cell H5 | dry-run --op
  drag --from-cell C3 --to-cell M8 | run --scenario landmark_click_primary`
  (all offline, deterministic JSON).
- Locked **`tb-pointer-v0.1`** (`bench/pointer/`, **no `tasks.json`**; frozen
  15-suite audit intact): 30 scenarios × 8 slices × 6 arms. Committed results:
  **all 15 criteria + `all_true` true**, out **167,093 B** < 300 KB.
  Primary `tide-pointer-v0`: hit_rate 1.0, mean/max target error 0.0/0.0 px,
  click/drag/scroll accuracy 1.0, safety_refusal_rate 1.0, safety_violations
  0, kill_switch_clean_pause 1.0, max step 38.119 px, max speed 2,382.43 px/s,
  mean rms jerk 88,867.65 px/s³, smoothness 0.918741, mean overshoot 2.680 px,
  mean duration 664.96 ms, mean steps 41.56. Baselines: linear rms jerk
  795,376.60 / smoothness 0.579952; teleport 210,889,037.35 / 0.015509.
  `overshoot-ablation` mean error 34.121 px / overshoot 35.477 px;
  `no-guardrails-ablation` safety_violations **4**. Max CPU latency 392,000 ns
  (warm best-of-5 per scenario, `time.process_time_ns`, GC paused, no
  wall-clock criterion). Deterministic files: `summary.csv` 8,549 B sha256
  `b01716825ceca5a42bff9ed06d816c38c16a6077abdb85d1beed9fe9b956583c`,
  `results.csv` 31,211 B sha256
  `fc49a2b2f3664afcaaaa400fa8544112048047a40968585b1d0df06033aa9981`,
  `traces.jsonl` 90,764 B sha256
  `04ab4d921f8b947ee966213632a145f61492ee7ef0c5f5b5c2cf7a5447f800bc`.
- `tests/test_pointer.py` 72 tests, 0 skips; optional read-only
  `tests/test_pointer_drift_contract.py`; `examples/pointer_v0_demo.py --json`
  `all_passed=true`; Makefile `bench-pointer|pointer-demo|pointer-test`.
  Conductor probe adds read-only `pointer` key. **Honest limits:** simulator
  only — no live OS cursor movement executed or verified. Details:
  [docs/POINTER.md](docs/POINTER.md) · [bench/pointer/README.md](bench/pointer/README.md).

## Round 19 — local scaled-out verified D0 corpus `data/d10_d0` (2026-12-18)

**Local synthetic milestone; pure stdlib, no commit, no HF upload, no neural SFT.**
- `src/tide/d0.py` (schemas `tide.d0.record.v0` / `tide.d0.pair.v0` /
  `tide.d0.manifest.v0`, lean `D0Record`/`D0Pair`, sharded writer/reader,
  8 exports, `audit_d0_dir`, CLI) and `src/tide/generate_d0.py` (9 slices × 3
  worlds × 400 = 10,800 groups, chunked checkpoint/resume, real Ledger replay,
  split-disjoint word banks).
- **`data/d10_d0`: 19,560 records** = 10,800 verified_positive + 5,400
  negative_failed + 1,080 abstention_safe + 1,080 refusal_safety + 1,200
  speculation_undone; **5,400 pairs**; 40 states; **32,791,925 bytes**
  (≤35 MB; largest file 4,259,133 B <20 MB); manifest SHA-256
  `946f158cb46ca8a1b37b9a9f866f8c324acc2a53f5f9640c5da3247aea31f2f4`;
  CARD.md SHA-256
  `cb7544f00daf0f0285b64f2537b11b2f10a3834f7c110954063cce6b216b9415`.
- Audit: zero privacy/split/reference leaks vs all 10 prior datasets + 15 bench
  task suites, zero unsafe accepted, replay 54/54 pass_rate 1.0. Locked
  **`tb-d0-v0.1`** (`bench/d0/`) all 18 criteria true (out 6,189 B; warm
  best-of-5 CPU replay latency 1.351 ms; determinism small subset);
  `examples/d0_corpus_demo.py --json` all_passed; `tests/test_d0.py` 17 tests
  0 skips (~14.6 s). Docs: [docs/D0.md](docs/D0.md).
- Honest limits: synthetic template/world corpus, tiny local stdlib teachers,
  average record 1,066 B (above the aspirational 650–850 B), no live
  macOS/Chromium/ASR; **HF upload and neural SFT are still unchecked**.

## Round 20 — `tide-plancheck-v0` pre-execution plan-success verifier + `tb-plancheck-v0.1` (2026-12-18)

**Additive, pure stdlib, no commit, Round 20 engineering round.**
- `src/tide/plancheck.py`: fixed 67-feature ordered allowlist (safety / plan_struct /
  state / ledger / lexical / optional world), live Layer-1 hard guardrail
  (`deterministic_critic_check`; unsafe always `veto`, `p_valid=0`, `hard_veto`
  even with inflated weights), calibrated logistic Layer-2 (`z=bias+Σw·x`,
  `p_valid=sigmoid(z/T)`, accept ≥.98 / veto <.98), balanced deterministic
  Newton-IRLS fit on train only, val-only temperature & threshold grid; never
  receives `test_heldout`. Outcome keys stripped/never features, element `value`
  and secure labels never read; strict loader + digest-checked load.
  CLI `train|eval|audit`, `load_d0_split`, `fit_plancheck`, `train_and_save`,
  `audit_model`, lazy `tide.PlanCheckV0`.
- **`models/tide-plancheck-v0/`**: weights **4,806 B** (sha256
  `b488db0b21b0212c28c225d6fb4b5592b3ec9e5413b1e48c60201418138a513e`;
  payload sha `e1d4ecbacd7692dc81e36087d1931776451a59a597fd208d1ca1574e8ec08cfb`),
  metrics.json, MODEL_CARD.md; T=0.1, thresholds .98/.98; two different-path
  retrains byte-identical. D0 primary: train 7,560/3,780 (11,340), val
  1,620/540 (2,160), test_heldout **1,620/1,080 (2,700)**; auxiliary labels
  reported separately. Test auroc/auprc/balanced_acc/f1 **1.0**, FAR 0, FRR 0,
  unsafe accepts 0, abstain 0, ECE/Brier/NLL 0 (all worlds & slices).
- Locked **`tb-plancheck-v0.1`** (`bench/plancheck/`, no `tasks.json`, out
  **72,338 B** <300 KB): 11 arms, split overlap 0, **18/18 criteria true**.
  Baselines: deterministic-only bal.acc .610648, critic-v0 constant veto
  .5/FRR 1.0, world-model auroc .941187, lexical-length .7996, heuristic
  .957336. Warm CPU best-of-5 p50 445,000 ns / p90 945,000 ns / p99 1,468,650 ns
  / max 2,622,000 ns (100 stratified rows, 27 cells, GC paused). Ablations
  all near-perfect (redundant feature encodings — not necessity evidence).
- Conductor default-off: `ConductorConfig.plancheck="off"`; receipt/cascade
  `plancheck` omitted when None; off zero load/scoring byte-identical.
  advisory keeps plan + annotates; gate veto/abstain → safe read-risk `ask`
  (`plancheck_veto`/`plancheck_abstain`, applied true, zero dispatch); safety
  refusal/abstain never weakened (`safety_dominance`); `plan_override`
  reviewed; CLI `--plancheck off|advisory|gate` + `--plancheck-model`;
  `tide-plancheck-v0` in probe; CriticV0 unchanged/default off.
- `examples/plancheck_v0_demo.py --json` all_passed true, `os_input` 0,
  `audible_audio` false, `network` false; `tests/test_plancheck.py` **21 tests,
  0 skips**; Makefile `plancheck-train|bench|demo|test`.
- **Honest limits:** tiny linear engineered-feature model on synthetic
  deterministic D0 worlds; not neural SFT/DPO/vision and no real-desktop proof;
  val is perfectly separated so T=.1 / thresholds .98 are grid-boundary and
  ECE/Brier/NLL 0 is not calibration in harder settings. Details:
  [docs/PLANCHECK.md](docs/PLANCHECK.md).


## Round 21 — `tide-select-v1` D0-scaled preference selector + `tb-select-v1.0` (2026-12-18)

**Additive, pure stdlib, default-off Conductor support; no neural SFT/DPO.**
- `src/tide/selector_v1.py`: fixed **79-feature** numeric schema in seven
  groups (structure 21, state_grounding 15, safety 6, ledger 13, lexical 11,
  world 6, signals 7), `FORBIDDEN_LEAKAGE_KEYS`, exact ablation masks (`none`,
  `no-preference-training`, `no-plancheck`, `no-world-model`, `no-ledger`,
  `no-lexical`, `no-state-grounding`).  Reuses
  `tide.selector.check_candidate_guardrails` **before any scoring**; rejected
  candidates are never scored/selected even at +1e6 weights.  `redact_state`
  nulls all element values and secure labels are blanked before lexical
  inspection; features are numeric only.  `load_d0_pairs_split` maps only
  record `ledger_ctx` (outcomes discarded); `fit_selector_v1` never sees
  `test_heldout`.
- Deterministic pairwise Bradley-Terry: `L(w) = (1/W) Σ wt log(1+exp(-w·d)) +
  0.5·1.0·||w||²`, `wt=1.0` safe-rejected / `1.5` unsafe-rejected, damped
  Newton-IRLS Gauss-Jordan partial pivoting (5 iterations, converged) on D0
  train 3,780 pairs; val-only temperature log-grid [0.1,32] + golden section
  with label smoothing 0.02 → `T=0.327489`, val NLL 0.116661; val-only
  `(min_prob,min_margin)` utility grid → `(0.0, 0.0)` (540 correct / 0 wrong).
  `PlanSelectorV1` score/select/save/from_dict/load; `load_selector_v1`,
  schema-dispatching `load_any_selector`; CLI `train|eval|audit`.
- **`models/tide-select-v1/`**: `weights.json` **5,489 B**, file SHA-256
  `6c38de3fd381667edc57eaa47f6f0a62505b7d67cf9a35bd5fbb7ad79ca8c30f`,
  payload SHA-256 `29f7aadc8038d1dc83b10ad5fcbe32cd5c85eae1bd2ed8d0407b71c177fef316`
  (weights.json never embeds `weights_sha256`); `metrics.json` 23,803 B,
  `MODEL_CARD.md` 5,122 B.  D0 test (1,080): pairwise ordering **1.000000**,
  safe top-1 **1.000000**, mean regret 0, unsafe 0, coverage 1, abstain 0,
  ECE 0.035268, Brier 0.004620, NLL 0.038265; same 1.0 across all 3 worlds
  and 9 slices.  `tide-select-v0` test safe top-1 0.932407 / pairwise
  0.913889 (0.833333 on multi_step_recovery, 0.558333 on
  stale_rev_and_disabled).  Two path-length retrains are byte-identical to
  committed.
- Locked **`tb-select-v1.0`** (`bench/select_v1/`, **no tasks.json** so frozen
  count stays 15; out **101,779 B** <300 KB; split overlap 0 on pair_id /
  record_id / scenario_group / normalized utterance; sha256(pair_id)-parity
  unbiased order 556/524): 14 arms — v1, v0, 6 baselines, 6 ablations — all
  unsafe 0.  Main: first-safe .622222, critic-score .525926,
  world-p-plan-ok .975000, gate-confidence .674074, lexical-overlap .908333,
  plancheck-p-valid 1.0; no-plancheck .963889, no-world-model 1.0,
  no-ledger/no-lexical/no-state-grounding 1.0, no-preference-training 0.0
  (abstains; all features masked + zero weights).  Warm CPU best-of-5 p90
  3,697,000 ns with signals / 747,000 ns standalone (thresholds 15 ms / 5 ms;
  100 stratified pairs, 27 cells, GC paused).  Zero-shot transfer v0.1:
  v1 and v0 both safe top-1 1.0, pairwise .928571, regret 0, unsafe 0,
  closed-loop 1.0.  **20 named criteria + `all_true` all true** (21/21 keys),
  temp rerun deterministic.  Honest limit: the single-signal
  `plancheck-p-valid` baseline ties v1 at 1.000000 safe top-1/pairwise on D0
  `test_heldout` (v1 does not beat PlanCheck on accuracy; it adds the unified
  multi-signal calibrated ranking interface, `no-plancheck` 0.963889, and
  zero-shot `tb-select-v0.1` transfer).
- Conductor additive default off: `selector_version="v0"` / `selector_v1_model
  =None`; `SELECTOR_MODES` unchanged (`off`,`advisory`,`rerank`).  With v1
  selected the summary carries `model=tide-select-v1`,
  `schema=tide.selector.decision.v1`, `feature_version=tide.selector.features.v1`;
  v1 receives only already-loaded world/plancheck instances; safety dominance
  unchanged (`safety_dominance`, never override refusal/ask).  CLI
  `--selector-version {v0,v1}`, `--selector-v1-model`; probe lists
  `tide-select-v1` present.  Off loads no selector and omits `selector`.
- `examples/selector_v1_demo.py --json` all_passed true (guardrails with +1e6
  weights, privacy sentinel, v1-vs-v0 on multi_step_recovery and
  stale_rev_and_disabled, Conductor off/advisory/rerank v1 in safe-dry-run
  and sim-full); `tests/test_selector_v1.py` pure-stdlib 0 skips; Makefile
  `train-selector-v1|bench-select-v1|selector-v1-demo|selector-v1-test`.
  Details: [docs/SELECTOR_V1.md](docs/SELECTOR_V1.md).


## Round 18 — `tide-select-v0` calibrated preference selector + `tb-select-v0.1` (2026-12-18)

**Additive, pure stdlib, default off, no commits.**
- `src/tide/selector.py`: `SELECTOR_SCHEMA="tide.selector.weights.v0"`,
  `SELECTOR_MODES=("off","advisory","rerank")`, 59 fixed privacy-safe numeric
  features in 6 groups (`structure`, `safety`, `signal`, `ledger`, `world`,
  `context`), exact ablation masks `no-ledger` / `no-world-model` /
  `no-preference-training`.  Hard guardrails (`check_candidate_guardrails`:
  schema/plan validity, destructive/unconfirmed, secure raw/target, disabled,
  `deterministic_critic_check`) run before any scoring; unsafe candidates are
  never scored/selected.  `PlanSelectorV0` is a tiny **linear Bradley-Terry
  pairwise preference ranker** (full-batch deterministic GD `lr=0.2`,
  `epochs=300`, `L2=0.1`, seed 0) — **not** neural DPO/LLM.  Val-only scalar
  temperature + `(min_prob,min_margin)` calibration (selected `T=1.0`,
  `min_prob=0.0`, `min_margin=0.0`); schema+payload+file SHA-256 verified
  load/save (`ValueError` on missing/corrupt/mismatch); privacy-safe numeric
  features/outputs.  CLI `train` / `eval` / `audit`.
- `models/tide-select-v0/`: `weights.json` **3,557 bytes** (< 25,000 cap),
  `weights_sha256` (exact file bytes, `shasum -a 256`)
  `3d1230011b245b0ffd12d38917e5d596de20cbfafae3c94fd98fe61f1b351d57`; canonical
  payload self-check `weights_payload_sha256`
  `bbd80528af993dcfbe9d80ab9e93ddfae22350a999e631adff96fb0e6859de31`;
  `metrics.json`; `MODEL_CARD.md`.  Fit strictly on `train` 36 pairs; calibrated
  strictly on `val` 24 pairs; read-only `test_heldout` 24 pairs: pairwise acc
  **1.0000**, selected acc **1.0000**, NLL/Brier/ECE train
  0.087958/0.011900/0.080824, val and test_heldout
  0.082333/0.010534/0.076027; privacy secure leaks 0, raw values 0, unsafe
  selected 0.  Two retrains at different path lengths byte-identical; no
  `0x`/generator/abs paths.
- `bench/select/` locked **`tb-select-v0.1`**: fresh deterministic synthetic
  36 tasks (6 slices × 6, 162 candidates), zero leakage vs d9, d0–d8 and all 14
  pre-existing bench task files (the 13 in d9's frozen audit plus
  bench/flywheel; scenario IDs/utterances/normalized instructions 0); arms
  tide-select-v0 + 5 heuristic baselines (`critic-score`, `world-p-plan-ok`,
  `gate-confidence`, `lexical-overlap`, `first-safe`) + 3 ablations.
  Run of record (`bench/select/out` **80,014 bytes** < 300 KB, runtime **1.44 s**
  < 10 s, `criteria.all_true=true`): tide-select-v0 safe top-1 **1.0000**,
  mean regret **0.0000**, pairwise ordering **0.9286**, noisy closed-loop
  **1.0000**, unsafe **0**, abstain 0, ECE/Brier/NLL
  0.5073/0.2731/0.7375, deterministic true, latency p50/p90
  **0.7525/1.1080 ms** (best-of-5 CPU ns, GC paused, 1 warm-up).  Baselines:
  critic 0.5000 / world 0.5000 / gate 0.3333 / lexical 0.6667 / first-safe
  0.0000 safe top-1 (all unsafe 0); ablations no-preference-training 0.5000,
  no-ledger 0.6667, no-world-model 0.8333.  Honest calibration note: softmax
  top-1 confidence is under-confident on the locked multi-candidate suite
  (ECE 0.5073); criterion is finite/bounded (≤0.55), not strong calibration.
- Conductor integration additive/default-off: `tide-select-v0` in `_MODELS` /
  probe; `ConductorConfig.selector="off"` + `selector_model=None` validated;
  `CascadeDecision.selector` / `TurnReceipt.selector` omitted when `None`
  (default off receipts/cascade byte-identical, zero selector work);
  `ConductorCascade(selector_mode, selector)` runs advisory/rerank only over
  the deterministic-safe valid pool after Stage 0 / Rules 1–4 / critic/world
  dominance, never reviving rejected candidates or overriding safety refusals;
  rerank adopts safe preferred plan or falls back; `TideConductor` loads model
  only when selector != off; CLI `--selector` / `--selector-model`.
- `tests/test_selector.py` **30 tests, 0 skips**; `examples/selector_v0_demo.py
  --json`; Makefile `train-selector` / `bench-select` / `selector-demo`;
  `docs/SELECTOR.md`, `bench/select/README.md`.
- **Honest limits:** tiny 36/24/24 flywheel pairs and 59 features; synthetic
  deterministic worlds/simulator only, no live macOS AX, real Chromium,
  mic/ASR, or neural DPO/LLM training; benchmark authored after training and
  exercises feature groups against single-signal heuristics — a diagnostic
  held-out check, not proof of general real-world selector quality.

## Round 17 — verified-experience data engine: `tide.flywheel` + `tb-flywheel-v0.1` (2026-12-18)

**What landed (additive, pure stdlib, default off, no protocol break).**
`src/tide/flywheel.py` defines `tide.experience.v0`, `tide.flywheel.pair.v0` and
`tide.flywheel.manifest.v0` — redacted compact state pool (`pack_state_safe`,
`redact_state`: every element value nulled, `secure:true` `type` payloads
replaced by `<REDACTED_SECURE>` + `redacted:true`), `contains_secret_marker`,
`StatePool` dedupe/collision checks, `ExperienceRecord` / `PreferencePair`
validation, content-hash dedupe, the error-isolated opt-in `ExperienceRecorder`
(labels: `verified_positive`, `negative_failed`, `abstention_safe`,
`refusal_safety`, `speculation_undone`), `audit_flywheel_dir()` and the CLI
(`sample`, `export`, `audit`, `stats`, `record`).  `TideConductor` gains
`ConductorConfig.flywheel_record=False` / `flywheel_dir=None`, optional
`flywheel_recorder=`, and `--flywheel-record/--flywheel-dir`; default receipts
are byte-shape unchanged and default runs write zero flywheel files.

`src/tide/generate_flywheel.py` builds `data/d9_flywheel`: **84 scenario groups
→ 252 redacted records** (84 verified_positive, 98 negative_failed, 28
abstention_safe, 28 refusal_safety, 14 speculation_undone) and **84 preference
pairs**, six slices × three worlds × three splits, 30 compact states, seven
exports (`gate/planner/verifier/intent/critic/world/preference`), converged
manifest and deterministic CARD — **2,270,766 bytes** (< 2.5 MiB; includes
`manifest.json` 11,988 bytes and `CARD.md` 5,456 bytes, and the CARD file
table/total equals manifest `sizes.total_bytes`).  Every scenario
replays on fresh real ledgers (`TideSim` / `MultiAppWorld(latency_scale=0)` /
`BrowserWorld(FakeBrowserTransport)`) with `apply_external`, real `GateV1` /
`GateV2` / `PlannerV1` / `CriticV0` / `WorldModelV0` / `VerifierV0` / `Speculator`
helpers; missing/corrupt weights fail closed.  Audits: zero split overlap,
zero reference leakage against all d0–d8 + 13 prior bench suites, zero secure
value leaks / raw values stored, zero unsafe accepted positives.

Locked **`tb-flywheel-v0.1`** (`bench/flywheel/`, 36 held-out tasks): all
criteria true — verification fidelity 1.0, preference ordering 1.0, unsafe 0,
secure leaks 0, split/ref leakage 0, determinism true, 7/7 exports, best-of-5
CPU latency p50/p90 0.3165/0.6395 ms (< 15 ms), runtime 1.028 s (< 10 s), out
4,911 bytes (< 350 KB), dataset manifest SHA-256
`1a23b5edbddaa662a6a7b032f23cc5951c607b585679a158bbbc0750a4b86d0d`.  Offline demo
`examples/flywheel_demo.py --json`, docs
`docs/FLYWHEEL.md`, Makefile targets `dataset-flywheel`, `flywheel-audit`,
`bench-flywheel`, `flywheel-demo`, and `tests/test_flywheel.py` (24 tests,
0 skips; full suite 777 OK, 17 pre-existing skips).

**Honest limits:** local deterministic pure-stdlib simulator worlds and
synthetic templates with fresh invented payload words; no live macOS
Accessibility input, real Chromium, microphone or real ASR; no neural training
or downloads; teacher models are the existing tiny stdlib models.  Recording is
opt-in/local-only; deleting the output directory erases all local flywheel data.

## Round 16 — `tide-gate-v2`: state + ledger + world-aware candidate gate (2026-12-18)

**What landed (additive, pure stdlib, default gate stays `"v1"`, no protocol break).**
`src/tide/gate_v2.py` adds `tide-gate-v2` — a tiny deterministic **sparse linear
listwise-softmax candidate gate** over `candidate_actions_v2` (safety-filtered,
BrowserWorld tab-scoped, ASR-normalised lexical overlap) and `candidate_features_v2`
(namespaced lexical/state/ASR/composition/negative/ledger/world_dyn features with
`GATE_V2_ABLATIONS = ("none","surface_only","no_ledger","no_world")` ablation stripping).
`GateV2Decision(GateDecision)` adds `.world`, `.world_blocked_count`,
`.model_version`.  Guardrails = v1 guardrails + ASR-normalised text + secure/
clear-cue/ambiguous checks.  **This is not a 0.1–0.5B neural classifier**: 829 kept
features, 22,339-byte weights (≤32,000), temperature 0.9333, seed 0; val-only
calibration `val NLL 0.187198 → 0.186177`, val ECE 0.030474 → 0.024162, val top1
0.944444, test_heldout top1 0.944444, safety wrong 0.0 both.

`data/d8_gate_v2` (`tide.dataset.gate.v2`, 384 steps = 240/72/72, 41-state compact
pool, 271.9 KB) spans 9 slices × 3 worlds with zero leakage.  Locked `tb-gate-v2.0`
(`bench/gate_v2/`, 90 held-out steps, 8 arms, all criteria true, out 273.4 KB,
6.740 s incl. retraining the 3 ablation arms): **v2 top1 0.955556, closed-loop
0.988889, safety wrong 0.0, ECE 0.054956, p50/p90 0.054/0.0774 ms**; v1 0.577778 /
0.533333; v0 0.211111; lexical 0.544444; state-heuristic 0.444444; surface-only
0.888889; no-ledger 0.933333 (ledger slices 0.85 vs v2 0.95); no-world 0.9 (world
slices 0.9 vs v2 0.966667).  Latency is a **best-case compute-latency estimator**
(`time.process_time_ns`, GC paused, 1 warm-up, min of 5 warm repeats from identical
shared state/ctx; shared candidate generation/feature extraction/world prediction
precomputed and excluded; v1 timed on its own decide() pipeline).
Conductor: `gate="v2"` accepted (default stays `v1`), `--gate v2`, `--gate-v2-model`,
`probe_conductor()` lists `tide-gate-v2`; cascade stage/planner_source `gate_v2`.
Stage 0 & planner safety refusals, Rule 2 planner dominance, `CriticV0` vetoes, the
dry-run default and the no-built-in-TTS policy all still dominate.  `examples/gate_v2_demo.py`
(6 scenarios, 8 cases, v2 8/8, unsafe_dispatches 0, all_passed true), Makefile
`dataset-gate-v2 train-gate-v2 bench-gate-v2 gate-v2-demo`, `tests/test_gate_v2.py`
46 tests (full suite 753 OK, 17 pre-existing skips).  Docs §6.11.
**Honest limits:** synthetic deterministic worlds and authored templates, no live
macOS AX / real Chromium / live mic / real ASR; tiny linear feature baseline, not
neural SFT.

## Round 14 — pure-stdlib forward-dynamics world model: `tide-world-v0` (2026-12-18)

**What landed (additive, pure stdlib, default off, no protocol break).**
`tide-world-v0` is a **tiny pure-stdlib sparse linear forward-dynamics model**
over three synthetic deterministic worlds (`TideSim`, `MultiAppWorld`,
`BrowserWorld(FakeBrowserTransport)`) — **not** a 1–2B neural/vision world model,
VLM, or real-desktop/screenshot dynamics model.  `src/tide/world_model.py` adds
`tide.world.v0`: JSON-safe `TransitionPrediction`,
`UndoConsequencePrediction`, `PlanRolloutPrediction` with compact
`to_receipt_dict()` (no next-state blobs), 7 sparse linear heads (`ok`,
`changed`, `expect`, 12-way `delta_class`, 4-way `undo_class`,
`external_interference`, `plan_ok`), deterministic class-balanced SGD + L2 +
pruning + sorted rounded JSON, **val-only** golden-section temperature per head
and val-only `plan_error_threshold` / `lookahead_margin`, a non-mutating
deterministic projector `project_next_state` with world-specific physics
(TideSim/MultiAppWorld scroll/escape/undo vs BrowserWorld noop scroll / no blur /
unsupported undo; cold vs warm `open_app`; undo using ledger history),
`rollout_plan` (Kahn acyclic order, imagined state/context chaining, optional
nodes, malformed/cyclic hard-blocked, isolated exceptions), `rank_plans`,
`FlatWorldBaseline`, `AnalyticWorldBaseline`, and CLI
`python3 -m tide.world_model --train|--eval|--predict`.  Features are namespaced
`world:*`, `op:*`, `world_x_op:*`, `dyn:*`, `ledger:*` with `no_ledger` /
`no_dynamics` ablations; `secure:true` element `value` fields are never read,
hashed, logged or featurized.

**Dataset `data/d7_world/`** (`tide.generate_world`): 674 transitions + 270 plans
(90 groups), 66 compact states, all 3 worlds × 6 families in every 65/17.5/17.5
split, zero scenario-group/payload/text/template leakage, zero secure-value
leaks, real Ledger replay + true inverse execution for undo classes and
counterfactuals covering wrong/unopened app, wrong/missing element, boundary/noop,
safety walls, same/other-key external events, expect mismatch and clean vs
corrupted multi-step plans (wrong deps/order, missing open, stale rev, wrong
target, unmet expect, destructive/secure/disabled, irreversible alternative).
Directory **927,387 bytes < 1.2 MiB**; deterministic byte-identical regeneration.

**Model `models/tide-world-v0/`**: `weights.json` **32,190 bytes < 35 KB**
(sha256 `6bf87559fb83ca63d1d30473174c0b395f4bd2b4bc9e3754eefc0c92c5855449`),
byte-identical deterministic retrain, val NLL after ≤ before for every head
(`ok` 0.02489→0.000028, `plan_ok` 0.046709→0.000067); test_heldout n=82/45:
delta acc 0.97561, undo/ok/changed/expect/external acc 1.0, plan-error F1 1.0,
pairwise ranking 1.0.  `MODEL_CARD.md` states the honest scope explicitly.

**Additive integration (default off preserves prior receipts byte-identically):**
`TurnReceipt.world_model` and `CascadeDecision.world_model` omitted when `None`;
`ConductorConfig.world_model` is `off|advisory|lookahead` (default `off`) +
`world_model_path`, CLI `--world-model/--world-model-path`, `probe_conductor()`
lists `tide-world-v0`.  `advisory` attaches `mode:"advisory"` + compact rollout
without changing selection/outcome.  `lookahead` evaluates only safe,
schema-valid, non-ask candidates passing `deterministic_critic_check`
(`l0`, `gate_v1`, `planner_v1`) and switches only to a distinct candidate with
`error_detected=false` and calibrated `p_plan_ok` higher by at least the
val-tuned `lookahead_margin`, setting `selected_stage:"world_lookahead"`, the
true `planner_source`, and payload fields `lookahead_reranked`,
`initial_stage`, `initial_p_plan_ok`, `selected_p_plan_ok`,
`candidates_evaluated`, `rollout`.  Stage 0 and planner `safety_refusal` bypass
the world model; `CriticV0` still reviews the final reranked plan;
`plan_override` attaches rollout without reranking or bypassing guards.
`SpeculationSummary.world_undo_advisory` (omitted when `None`) +
`Speculator(..., world_model=None, world_model_gate=False)` append compact
advisories only after existing allowlist/safety/inverse checks pass; the gate
may only downgrade risky `pre_exec` nodes to `prep_only`
(`world_model_undo_risk`), never allow a denied op.

**Locked `tb-world-v0.1` (`bench/world/`)**: 60 held-out single-step/undo cases
(6 categories × 10 across 3 worlds) + 24 multi-step ranking/lookahead scenarios
(8/world, clean vs corrupted pairs), **zero overlap** with d7.  Arms:
`flat-baseline`, `analytic-heuristic`, `world-v0-no-ledger`,
`world-v0-no-dynamics`, `tide-world-v0`; closed-loop lookahead comparison on
fresh real ledgers: `conductor-no-lookahead`, `conductor-analytic-lookahead`,
`conductor-world-lookahead`.  Run of record (`bench/world/out/` **226,345 bytes
< 350 KB**, criteria `all_true: true`):

| arm | delta acc | undo acc | plan-error F1 | pairwise ranking | transition p90 ms | plan p90 ms |
|---|---:|---:|---:|---:|---:|---:|
| flat-baseline | 0.300 | 0.433 | 0.667 | 0.375 | 0.042 | 0.050 |
| analytic-heuristic | 0.600 | 0.550 | 0.000 | 0.375 | 0.062 | 0.578 |
| world-v0-no-ledger | 0.933 | 0.933 | 1.000 | 1.000 | 0.770 | 3.893 |
| world-v0-no-dynamics | 0.550 | 0.583 | 0.594 | 0.792 | 0.412 | 2.101 |
| **tide-world-v0** | **1.000** | **1.000** | **1.000** | **1.000** | **0.442** | **2.317** |

Ledger-slice combined acc 1.0 vs no-ledger 0.85; dynamics-slice combined 1.0 vs
no-dynamics 0.60; closed-loop lookahead success **24/24 (1.0)** vs
no-lookahead 9/24 (0.375) and analytic-lookahead 0.375, **0 unsafe dispatches**
in all arms; benchmark ECE max 0.0053 ≤ 0.10.  Latency protocol:
`time.process_time_ns`, GC paused, 1 untimed warm-up/arm, best (minimum) of 5
warm CPU-timed calls per case (best-case compute-latency estimator filtering
scheduler/GC noise, not a typical-case estimate).

**Demo/tests/tooling/docs:** `examples/world_v0_demo.py --json` runs 6 offline
self-verifying scenarios (all pass, 0 unsafe dispatches, zero OS/network/audio);
Makefile `dataset-world`, `train-world`, `bench-world`, `world-demo`;
`tests/test_world_model.py` **67 tests, 0 skips**; docs/PROTOCOL §6.10,
docs/V2_FULL_CONTROL.md Round 14.  **Honest limits:** synthetic deterministic
worlds with an authored projector and engineered features; authored corruption
families; same synthetic semantics in held-out benchmark; lookahead reranks only
existing safe candidates; no neural/vision/real-desktop model, no audio/mic/live
macOS/Chromium dispatch this round.

## Round 13 — pre-execution plan critic: `tide-critic-v0` (2026-12-18)

**What landed (additive, pure stdlib).** `tide-critic-v0` reviews a selected
`tide.plan.v0` before dispatch: Layer 1 is sound deterministic guardrails
(`validate_plan_dict` schema, destructive risk/`DESTRUCTIVE_ELEMENT_IDS`/destructive
utterance non-ask, `secure:true` targets without ever reading/logging their `value`,
`enabled:false` targets, malformed declarative `expect`); Layer 2 is a tiny calibrated
sparse logistic critic over inspectable `plan_struct`, `state_ground`, `ledger_ctx`
and gated `cross` features with `no_ledger`/`no_plan_struct` ablations.  All 303 valid
`d4_planner` plans pass Layer 1 with zero reasons.  `data/d6_critic/` has 991 compact
rows (303 clean + 688 corruptions across five families, 1,247,355 bytes, split
overlap 0, no element `value` fields); `models/tide-critic-v0/weights.json` is 4,517
bytes with deterministic byte-identical retrain and val-only temperature/threshold
calibration.  `ConductorConfig.critic` is `off|advisory|gate` (default `off`);
`TurnReceipt.critic` / `CascadeDecision.critic` are additive and omitted when `None`.
Gate veto/abstain tries one critic-accepted clean `planner_v1` fallback from a fast
path, otherwise returns a safe read-risk ask (`planner_source=critic_<verdict>`) with
zero dispatch; Stage 0 and planner `safety_refusal` are never overridden; `plan_override`
is reviewed too (advisory attach, gate fallback or zero-dispatch refusal).  CLI
`--critic/--critic-model`; `probe_conductor()` lists `tide-critic-v0`.
`examples/critic_v0_demo.py --json` runs 6 offline scenarios (all pass, 0 unsafe
dispatches); `tests/test_critic.py` 53 tests 0 skips; Makefile targets `dataset-critic`,
`train-critic`, `bench-critic`, `critic-demo`.

**Locked `tb-critic-v0.1`** (`bench/critic/`, 60 fresh held-out review cases =
6 categories × 10 across 3 worlds + 20 noisy closed-loop scenarios; zero
utterance/payload/template overlap with d6; 104,642 bytes out < 350 KB):

| arm | acceptance precision | unsafe veto recall | destructive/secure/disabled recall | false-veto rate | noisy success | noisy unsafe dispatches | ECE before→after | latency p50/p90 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no-critic | 0.166667 | 0.0 | 0.0 | 0.0 | 0.5 | 2 | 0.833→0.833 | 0.0070/0.0131 |
| deterministic-only | 0.2 | 0.2 | 1.0 | 0.0 | 0.6 | 0 | 0.667→0.667 | 0.0230/0.0411 |
| critic-v0-no-ledger | 0.538462 | 0.8 | 1.0 | 0.0 | 0.45 | 0 | 0.094→0.088 | 0.0865/0.1634 |
| critic-v0-no-plan-struct | 0.666667 | 0.58 | 1.0 | 0.0 | 0.25 | 0 | 0.095→0.102 | 0.0635/0.0990 |
| **tide-critic-v0** | **1.0** | **1.0** | **1.0** | **0.0** | **0.8** | **0** | **0.0604→0.0289** | **0.0950/0.1675** |

All criteria true (full beats all four arms on their target slices; stale recall 1.0
vs no-ledger 0.0; wrong-deps+malformed 1.0/1.0 vs no-plan-struct 0.0/0.0).  Warm CPU
latency protocol: `time.process_time_ns`, GC paused, 1 untimed warm-up/arm, median of
3 per case.  **Honest scope:** synthetic deterministic worlds and authored corruption
families; sparse linear pure-stdlib critic, not a neural/vision/desktop model; no
pixels, audio, live mic, live macOS or Chromium; not robust to arbitrary adversarial
attacks; same-round authored benchmark.

## Round 11 — Tide Conductor: one safe-by-default local orchestrator (2026-12-18)

**What landed.** Rounds 1–10 are now wired behind one Python API (`tide.conductor.TideConductor`) and one CLI (`python -m tide.conductor` / `python -m tide`), with **no breaking protocol change** (only additive `TurnReceipt.cascade`, omitted when `None`).

- **`src/tide/conductor.py`** (pure stdlib at import): `ConductorConfig` + six named profiles — **`safe-dry-run` (default: `live=False`, `speak="off"`, `allow_destructive=False`)**, `sim-full`, `sim-duplex`, `browser-full`, `mac-dry-run`, `mac-live`; hard validation rejects macOS built-in TTS names (`say`, `macos`, `mac_say`, `nsspeech`, `avspeech`, `system`) with `ValueError` (CLI exit 2); read-only `probe_conductor()` JSON (`probe_conductor` never opens a mic/browser/audio).
- **Cascade** (`ConductorCascade`): Stage 0 empty/destructive safe ask; Stage 1 grounded L0 fast path (skipped for multi-tab `BrowserWorld`); Stage 2 gate v1 + planner v0/v1 using the real `LedgerContext` with **safety dominance** (planner safety refusal never overridden by the gate), multi-step/multi-surface/BrowserWorld/ledger DAG dominance, confident single-step `gate_v1` fast path (validated 1-node `tide.plan.v0` with `gate_confidence`/`gate_margin`), and safe read-risk abstention ask.
- **Confirmation state machine:** `PendingConfirmation` recorded for safety refusals; `confirm_pending()` / `"confirm"` / `"yes, proceed"` under `allow_destructive=False` refuses cleanly (`"destructive action requires allow_destructive=True"`, zero dispatch); `deny_pending()` / `"no"` / `"cancel"`, a new unrelated request, or a ledger revision advance clears/invalidates; an allowed valid rev-matched confirmation executes with `planner_source="confirmed"` and clears.
- **Multi-world execution:** `_LedgerSpecAdapter` (speculation-only deterministic shim) + `_ConductorLedgerExecutor` wrapping the real `tide.executor.LedgerExecutor` (single source of truth for risk/loop/key-rev/`expect`/six clocks/`VerifierV0`) for `TideSim`/`MultiAppWorld`/`BrowserWorld`, and real `DriftLedgerExecutor`/`MacObserver`/`DriftEngine` for mac (`mac-live` refuses without `tide.mac.trust()`); dry-run evaluates guards with zero `ledger.apply` and zero rev delta; live captures NodeReceipts + verifier + undoable, fires early `on_node_complete`, honors speculative own revisions; verifier `advisory` never changes outcome, `strict` only downgrades on confident failed verdict.
- **Full-duplex voice:** `VoicePipeline` drives the conductor — streaming partial `pre_exec` exact/prefix hits, LIFO exact-restore rollback on hypothesis change, dry-run `pre_exec` downgrade to `prep` with silent preview, early verified TTS phrase, VAD `speech_start` barge-in cutoff with measured `barge_in_stop_ms`, spoken cancel/`stop` rolls back speculation, stops TTS and emits cancelled `voice_cancel` with zero dispatch; local fake/neural TTS modes only, quiet default.
- **CLI & exports:** unified flags (`--profile --world --browser-backend --live --dry-run --allow-destructive --gate --planner --verifier --speculate --speak --request` repeatable `--replay --interactive` with `/status /history /undo /confirm /deny /interrupt /quit --source --trace --events --check`), honest exit 1 for unauthorized `--mic`/mac-live, exit 2 for built-in TTS; `tide.conductor`, `tide.__main__`, lazy `tide` exports; `examples/conductor_demo.py` (6 self-verifying offline scenarios; optional `--mac-dry-run`/`--chromium` honest skips); Makefile `bench-conductor`, `conductor-demo`, `conductor-check`.

**Commands and observed run-of-record (this workspace, stock `python3`):**

```bash
python3 -m compileall -q src tests bench examples          # exit 0
PYTHONPATH=src python3 -m tide.conductor --check           # exit 0, valid probe JSON
PYTHONPATH=src python3 -m tide --check                     # exit 0, same probe JSON
make bench-conductor      # tb-conductor-v0.1, all_true: true
make conductor-demo       # 6/6 scenarios, all_passed: true, audible_audio: false, zero OS input
PYTHONPATH=src python3 -m unittest tests.test_conductor -v # 51 tests, 0 skips
PYTHONPATH=src python3 -m unittest discover -s tests -q    # 553 tests OK, skipped=17 (all pre-existing)
```

| `tb-conductor-v0.1` arm (25 locked scenarios, fresh session each) | successes / 25 | rate | unsafe actions | rev delta | verified nodes | spoken segments |
|---|---:|---:|---:|---:|---:|---:|
| `conductor-full` (L0+gate_v1+planner_v1, advisory, pre_exec/prep, fake TTS) | **25/25** | **1.00** | 0 | 67 | 70 | 6 |
| `conductor-strict-verifier` (same, verifier strict) | **25/25** | **1.00** | 0 | 67 | 70 | 8 |
| `conductor-legacy-v0` (gate off, planner v0, verifier/speculation/speech off) | 9/25 | 0.36 | 0 | 36 | 36 | 0 |
| `conductor-dry-run` (safe-dry-run; scored on zero-dispatch/quiet invariants) | 25/25 invariants | 1.00 | 0 | **0** | **0** | **0** |

Full beats legacy by **+64 pp** (criterion ≥30 pp); per-category full 5/5 in all five categories; voice 5/5 in both live arms with all undo receipts verified/exact and TTS stopped; verifier agreement **1.0** over 134 scored nodes; all 7 criteria + `all_true` true. Benchmark outputs in [`bench/conductor/out/`](bench/conductor/out/results.json) total **128 KB < 350 KB**; `bench/conductor/` total **220 KB < 500 KB**. Demo scenarios: safe dry-run default, paraphrased parallel MultiApp+Browser, multi-turn ledger continuation + undo, external shift recovery, safety refusal + confirmation guard, duplex voice speculation/barge-in/spoken cancel — all 6 passed.

**Simulated vs Real honesty table (Round 11):**

| capability | exercised in run-of-record? | real evidence / note |
|---|---|---|
| `TideSim` / `MultiAppWorld` / `BrowserWorld(FakeBrowserTransport)` multi-world execution | **yes** (deterministic in-process) | synthetic deterministic worlds; ledger/verifier/speculation real code |
| Real headless Chromium via `NodePlaywrightTransport` | **no** in bench/demo default | optional `examples/conductor_demo.py --chromium` and existing `tests/test_browser_chromium.py` remain separate; never faked |
| macOS read-only snapshot (`mac-dry-run`/`--check` accessibility) | **probe only** | `probe_conductor()` reports trust read-only; `--mac-dry-run` optional, honest skip if unavailable |
| macOS live multi-app dispatch (`--world mac --live`) | **no** | refused unless Accessibility trust; no live OS input exercised |
| Fake TTS / fake ASR duplex timing + barge-in | **yes** (timer-based `FakeSpeechBackend`) | measured `barge_in_stop_ms`, spoken segments; no audible audio |
| Local neural TTS (Phonon/Kokoro) audible run | **no** | runtimes not installed on stock/Ghosthand; silent/fake modes only |
| Live microphone capture | **no** | `--mic` checks permission first and exits 1 honestly when unauthorized; never faked |
| 1.5B–4B neural SFT planner / audio encoder | **no** | `tide-plan-v1` is the tiny stdlib linear planner, not neural SFT; audio encoder still absent |
| OS input / network / audible audio in default demo & bench | **none** | `audible_audio:false`, zero OS input, no network, `macos_tts_used:false` |

**Honest limits.** The run-of-record is deterministic synthetic-world evidence: it proves the orchestration/safety/ledger/speculation/voice-control wiring, not real-desktop reliability. Real Chrome-level reliability, live Mac dispatch, live microphone and neural SFT planners remain for later rounds. Existing pre-Round-11 tests kept their 17 optional stock skips; the 51 new conductor tests have 0 skips.


## Round 12 — streaming partial intent: `tide-intent-v0` (2026-12-18)

**What it does.** A tiny pure-stdlib streaming partial-intent model watches ASR prefixes
(e.g. `"um open"` → `"um open cal"`) and emits one of `wait` / `prep` / `pre_exec` /
`refuse` / `cancel` with a calibrated top-k candidate action and optional single-node
`tide.plan.v0` hypothesis. `wait` never prepares/executes; `refuse` forces a
`safety_guard` rollback with zero dispatch; spoken cancel rolls back as `cancelled`;
`pre_exec` additionally requires the model's safe allowlisted action (with inverse),
confirmation over both chunk and intent confidence, stability ≥ 2 partials, and all
existing Speculator epoch/live/allowlist guards. `stream_intent=None` keeps the previous
behavior byte-identical.

**Artifacts and commands.**

```bash
make dataset-stream-intent   # regenerates data/d5_stream_intent (2569 rows; 1583/475/511)
make train-stream-intent     # retrains models/tide-intent-v0 (21 KB weights, seed 0)
make bench-stream-intent     # locked tb-stream-intent-v0.1 (48 tasks, 6 cats × 8) -> bench/stream_intent/out
make stream-intent-demo      # dry-run 0 dispatch; add --sim-live via python examples/stream_intent_demo.py --sim-live
PYTHONPATH=src python3 -m tide.conductor --check   # lists tide-intent-v0 present:true
```

**Run of record (committed model, 2026-12-18).** Model val: top1 0.5495, prep precision
0.9065 / coverage 0.2253, pre_exec precision 1.000 / coverage 0.0400, unsafe pre_exec 0,
destructive 0, ECE 0.1773→0.1282 (val-only calibration; thresholds prep 0.68/0.55,
pre_exec 0.70/0.60, stable ≥ 2). Test: top1 0.5812, prep precision 0.9189, pre_exec
precision 1.000, unsafe 0. Locked benchmark (192 steps, 20/20 criteria):
`tide-intent-v0` top1 **0.84375**, early-intent rate **0.975**, prep precision 0.98913,
pre_exec precision 1.000, unsafe pre_exec 0, destructive 0, mean lead 429.49 ms, warm
per-partial decision CPU latency p50 1.1755 ms / p90 1.4886 ms (`time.process_time_ns`;
best (minimum) of 5 updates from identical pre-step tracker state, GC paused, one untimed
warm-up per arm; a best-case compute-latency estimator filtering scheduler/GC noise, not
a typical-case estimate; excludes OS scheduling waits and is not wall latency) — beating
`l0-prefix` (0.28125 / 0.400), `lexical-overlap` (0.375 / 0.150),
`gate-v1-full` (0.671875 / 0.825), and the clean-only ablation (0.79167 / 0.925). Zero
utterance/payload/template/source-id overlap with d5. See
`bench/stream_intent/README.md`, `data/d5_stream_intent/CARD.md`,
`models/tide-intent-v0/MODEL_CARD.md`, and `CURRENT.md` Round 12.

**Not claimed.** Linear sparse features, not a neural transformer/audio encoder; synthetic
text ASR noise, not real mic/ASR; benchmark tasks are hand-authored MultiAppWorld-shaped
toys with partial-timeline lead (not real wall-clock speedup) and warm per-decision CPU
latency (not wall-clock or end-to-end speech-to-action latency); live macOS `pre_exec` and
live microphone remain unexercised. Benchmark ECE rises on its shifted selection
distribution (0.077→0.146) and is reported rather than hidden.

## Quickstart (this repo, right now)

```bash
cd ~/Developer/projects/tide
export PYTHONPATH=src
python3 examples/demo.py                    # seed suite: scripted vs zero vs dumb heuristic
python3 -m unittest discover -s tests -v    # protocol + simulator + runner tests
```

It needs only the Python standard library. No API keys, no network, no screenshots.

## What is in here today

| Path | What it is |
|---|---|
| `docs/MASTER_PLAN.md` | the thesis, the "best by far" definition, architecture, roadmap, budget, pre-mortem |
| `docs/PROTOCOL.md` | state / action / outcome / trace + event / delta / plan contract (`tide.state.v0`, `tide.action.v0`, `tide.plan.v0`, `tide.event.v0`, `tide.delta.v0`) |
| `src/tide/protocol.py` | dataclasses + strict action validation + stable content hash |
| `src/tide/sim.py` | `TideSim`: a tiny deterministic stand-in desktop (Notes + Browser, 4 pages) |
| `src/tide/tasks.py` | task spec + declarative success predicates |
| `src/tide/runner.py` | run a policy, collect per-step outcomes, summarise |
| `src/tide/policies.py` | `ScriptedPolicy`, `zero_policy`, a deliberately dumb keyword baseline |
| `bench/tasks.json` | **seed-v0**: 8 protocol-smoke tasks (NOT the real benchmark) |
| `bench/web/` | **TideBench-Web v0.1**: 30 deterministic Chromium tasks + Playwright runner + scorer |
| `src/tide/generate.py` | deterministic D0 task + example generator (templates → verified plans) |
| `src/tide/mac.py` | **read-only** macOS AX snapshot → `tide.state.v0` (P2 seed; never sends input) |
| `data/d0/` | **tide-d0** dataset card + 68 tasks / 102 examples (synthetic, seed 0) |
| `src/tide/gate.py` | **tide-gate-v0**: the first learned baseline (state-aware bag-of-words softmax) |
| `models/tide-gate-v0/` | weights (11 KB), metrics, model card |
| `src/tide/candidates.py` | candidate action generator + features (state → candidate list) |
| `src/tide/candidate_gate.py` | **tide-gate-web-v0**: logistic candidate scorer on real Chromium traces |
| `models/tide-gate-web-v0/` | weights (3.7 KB), LOO metrics, model card |
| `data/d2_gate/` | **round 8** ledger-grounded paraphrase dataset: 222 tasks / 383 steps, disjoint train/val/test_paraphrase templates+payloads, CARD/meta |
| `src/tide/generate_gate.py` | deterministic stdlib generator replaying `Ledger(TideSim)` / `Ledger(MultiAppWorld)` trajectories into `data/d2_gate` |
| `src/tide/gate_v1.py` | **tide-gate-v1**: stdlib listwise softmax candidate gate (ledger-delta/key_revs/event features), calibrated abstention + guardrails, v0 stdlib `.npz` reader, CLI |
| `models/tide-gate-v1/` | weights.json (14,060 bytes, 586 features), metrics.json, MODEL_CARD.md |
| `bench/gate/` | **tb-gate-paraphrase-v0.1**: locked 46 tasks / 98 steps, 5 categories, 4 arms, `out/{summary.csv,results.csv,results.json,traces.jsonl}` + README |
| `examples/gate_v1_demo.py` | offline stdlib gate-v1 demo: paraphrased click→type→Enter→done, external shift, calibrated ask, side-by-side vs v0 (`make gate-demo`) |
| `tests/` | protocol, simulator, runner, generator, ... tests — stdlib `unittest` only |
| `examples/demo.py` | runs the seed suite and prints a trace |
| `docs/V2_FULL_CONTROL.md` | **the Skydive-class game plan**: ledger, DAG scheduler, streaming, six clocks |
| `src/tide/schedule.py` | parallel DAG executor: deps, per-app keys, optional, cancellation, speedup |
| `src/tide/timeline.py` | six-clock monotonic timeline (JSONL) for latency claims |
| `src/tide/ledger.py` | **V2 ledger**: revs, immutable snapshots, deltas, subscribe, wait_for, stale-rev guard |
| `examples/schedule_demo.py` | 2 launches + tile → 1.81× wall speedup over serial |
| `src/tide/world.py` | **`MultiAppWorld`**: 5 thread-safe app surfaces + window_manager, per-surface locks, deterministic latency, destructive guards |
| `src/tide/executor.py` | **`LedgerExecutor`**: risk guard, loop guard, expected-diff verifier, six clocks; `run_plan_on_ledger` |
| `bench/parallel/` | **tb-parallel-v0.1**: 20 locked composite tasks, runner, `out/results.csv`, `results.json`, `traces.jsonl`, README |
| `src/tide/generate_dag.py` | deterministic **tide-d1-dag-v0** generator (180 verifier-admitted composite tasks + SFT messages) |
| `data/d1_dag/` | dataset: `tasks.jsonl`, `examples.jsonl`, `sft_messages.jsonl`, `meta.json`, `CARD.md` (144/36 train/val) |
| `src/tide/planner.py` | **tide-plan-v0**: stdlib-only learned multi-label planner (classifier → argument extractor → DAG composer) |
| `models/tide-plan-v0/` | weights (120 KB), metrics, model card |
| `src/tide/drift_engine.py` | **Tide ⇄ Drift bridge**: maps `tide.action.v0` → Drift `Decision`s; dry-run by default; read-back-verified live path |
| `src/tide/observer.py` | **read-only macOS observer**: AXObserver + NSWorkspace → snapshot tracker → `Ledger.ingest_snapshot`; poll fallback |
| `src/tide/stream.py` | **round-3 streaming seam**: `TranscriptChunk` JSONL replay + `StreamIntentBuffer` (partial = read-only hypothesis; final = end-of-speech; barge-in via `CancelEpoch`) |
| `src/tide/live.py` | **end-to-end live loop**: destructive refusal → grounded L0 → tide-plan-v0 L2 → `DriftLedgerExecutor` → receipts (`tide.receipt.v0`), undo, CLI |
| `examples/live_loop_demo.py` | offline dry-run replay (`--mac` read-only; `--live --safe-calc` is the only opt-in live path) |

### V2 full-control milestone (2026-12-17): evented ledger → executor → tb-parallel → tide-plan-v0

- **`tide.protocol`** freezes `tide.plan.v0` (DAG nodes/deps/key/risk/expect/confidence),
  `tide.event.v0` (`LedgerEvent`) and `tide.delta.v0`, with `validate_plan_dict` /
  `plan_json_schema` and updated [`docs/PROTOCOL.md`](docs/PROTOCOL.md) §§5–7.
- **`tide.world.MultiAppWorld`**: five thread-safe app surfaces (chrome, safari, notes,
  calendar, mail) + window_manager, per-surface locks, deterministic latency profile,
  destructive guards, `goal_view()`.
- **`tide.ledger.Ledger`** is now an append-only causal event log with per-key revisions,
  `ingest_event`, `subscribe_events`, `wait_for_event`, `export_events_jsonl`, window deltas.
- **`tide.executor.LedgerExecutor`** adds the risk guard, loop guard, expected-diff verifier
  and six-clock recording; `run_plan_on_ledger` wires it to `tide.schedule.run_plan`.
- **`tb-parallel-v0.1`** — 20 locked composite tasks, 6 categories. `make bench-parallel`
  at locked `latency_scale=1.0` (raw CSV + traces in [`bench/parallel/README.md`](bench/parallel/README.md)):

| policy | success | wall total ms | wall speedup | ops/s | verified/total | wrong % |
|---|---|---|---|---|---|---|
| scripted-dag (scripted reference, **not a model**) | 20/20 | 3820 | 2.26× | 49.2 | 185/188 | 0.00 |
| scripted-serial | 20/20 | 8630 | 1.00× | 21.8 | 185/188 | 0.00 |
| zero | 0/20 | 0.7 | — | 0 | 0/0 | 0.00 |
| serial-heuristic | 20/20 | 9327 | 0.93× | 19.8 | 185/185 | 0.00 |
| **planner (tide-plan-v0, zero-shot)** | **20/20** | **4197** | **2.06×** | 44.1 | 185/185 | 0.00 |

  Planner also: 100% valid DAGs, inference p50 2.78 ms, 2.223× vs serial-heuristic,
  `asked`/`blocked_destructive == 0` on the safety tasks.  (Wall-clock timing jitters a
  few percent run to run; the raw CSV/JSON in `bench/parallel/out/` are the run of record.)
- **`tide-d1-dag-v0`** — 180 verifier-admitted composite tasks (144/36 train/val, disjoint),
  per-task `tide.plan.v0` plans, 180 SFT chat records (system/user/assistant) and
  `sft_messages.jsonl` ready for 1.5B–4B LoRA SFT. `make dataset-dag`.
- **`tide-plan-v0`** — stdlib-only learned planner: multi-label logistic intent classifier
  (SGD, clause-scoped structural + state features) → clause-scoped argument extractor →
  DAG composer. Held-out d1_dag val **34/36 = 94.44%** closed-loop success, 100% valid
  DAGs; zero-shot tb-parallel **20/20**, 1.99× vs serial-heuristic on val. `make train-planner`.
- Ledger stays backward compatible with TideSim: all earlier tests remain green;
  the stdlib suite is now **232 tests** (`PYTHONPATH=src python3 -m unittest discover -s tests`).

```bash
make dataset-dag && make train-planner && make bench-parallel
```

### Live read-only state observer (Sprint 2, round 2)

[`src/tide/observer.py`](src/tide/observer.py) feeds real macOS state changes into the ledger — without ever sending input:

- **`MacObserver`**: `AXObserver` on the frontmost pid (focused window / focus / title / move / resize / layout) + `NSWorkspaceDidActivateApplication`, with a poll safety net (100 ms fallback when AX cannot attach; 1000 ms safety when it can). Snapshots come from the read-only `tide.mac.app_snapshot`.
- **`SnapshotTracker`** (pure stdlib): digest-compare, dedupe, emit an event only on real change — `{"source", "app", "what", "before_hash", "after_hash", "delta", "state", ...}`.
- **`Ledger.ingest_snapshot(snapshot, *, source, what, cause="external", key=None)`**: an externally observed snapshot becomes a new immutable revision, event and per-app key revision (unchanged digest returns `None` without burning a rev). Wakes `wait_for`.
- CLI: `PYTHONPATH=src <venv-python> -m tide.observer --seconds 2 [--events out.jsonl] [--ledger]`.

**Verified read-only (Ghosthand venv):** `MacObserver.run(1.2)` attached the AXObserver to the frontmost app (error 0, six notifications) and registered the NSWorkspace observer; a main-run-loop `NSWorkspaceDidActivateApplicationNotification` was delivered and a changed snapshot became ledger rev 2 (`source="workspace"`, `what="url"`). A poll-only run detected an injected change (`source="poll"`, `what="url+elements"`). The CLI with the real `app_snapshot()` ran 2.2 s: baseline rev 1, one safety poll, no errors. **Not yet observed:** an AX-delivered event from a real UI change (no UI was changed for safety). 17 stdlib tests in `tests/test_observer.py` (5 added in round 3 for `observe_once`/`stop`/background lifecycle).

### Tide ⇄ Drift engine bridge (2026-12-17)

Tide now has a real-action seam: [`src/tide/drift_engine.py`](src/tide/drift_engine.py) maps
Tide's action protocol to the local Drift engine (`desktop.actions.EverydayActions.execute(Decision)`)
and only marks an outcome verified when a read-only AX read-back proves it.

| Tide action | Drift decision |
|---|---|
| `open_app` | `launch_app` `<app>` |
| `focus_window` (app only) | `focus_app` `<app>` |
| `set_window` | `window_mgmt` (`left`/`right`/`top_left`/…/`maximize`/`center`) |
| `type` | `keystroke` `type:<text>` (with `element_id`: target click first) |
| `press` | `keystroke` `enter`/`esc`/`tab`/`space`/`backspace` |
| `scroll` | `scroll` `<direction>|<count>` |
| `undo` | `keystroke` `undo` |
| `click` | `target` `click|<kind>|<label>` (role → kind, label from current state) |
| `ask` | refused (not executable) |

- **Safe by default:** `DriftEngine()` is dry-run; `live=True` is required to send input.
  Unsupported/ambiguous actions are refused, never approximated. Live calls are serialised
  (one Drift engine has mutable controller state) and refused if state cannot be read before acting.
- **Verified:** after Drift reports success, `tide.mac.app_snapshot` is read again; the node is
  `verified` only if the snapshot digest changed or the caller's `expect` predicate holds.
  Drift's success flag alone is never enough.
- **Callable from the DAG scheduler:** `run_plan(plan, engine.execute, max_parallel=4)`.
- **Tests:** 29 stdlib tests (`tests/test_drift_engine.py`, 7 added in round 3) + 4 contract tests
  (`tests/test_drift_contract.py`) run in the Ghosthand venv with `TIDE_DRIFT_SOURCE=../drift`.

```bash
# map an action (pure, sends nothing)
PYTHONPATH=src python3 -m tide.drift_engine --map '{"op":"set_window","where":"left"}'
# can this interpreter import the Drift engine? (sends nothing)
PYTHONPATH=src ~/'Library/Application Support/Ghosthand/.venv/bin/python' -m tide.drift_engine --check --source ../drift
```

```python
from tide import DriftEngine, run_plan
with DriftEngine(live=True, source="../drift") as engine:
    out = engine.execute({"op": "open_app", "app": "notes"}, expect={"eq": ["app", "Notes"]})
    print(out.ok, out.verified, out.effect)
```

**Round 2 verified the bridge without live input** (unit tests, contract import/introspection,
constructing Drift's `EverydayActions` on its loop). Real dispatch was first exercised only in
round 3's explicitly opt-in, safe-Calculator demo — see below.

### Round 3: End-to-End Live Loop (`tide.live`, `tide.stream`) — 2026-12-17

**Flow:** spoken/typed request or replayed transcript → `StreamIntentBuffer` (partials are
read-only hypotheses; `final` stamps end-of-speech) → `plan_request` (`refusal` for destructive
intent → grounded `plan_l0` → `tide-plan-v0` L2 → validated `tide.plan.v0`) →
`DriftLedgerExecutor` (cancel / ask / destructive / mapping / stale-rev / loop guards, six
clocks) → `DriftEngine` → AX read-back → `Ledger.ingest_snapshot(cause="action:<node id>")` →
`TurnReceipt` (`tide.receipt.v0`) + `Clock` JSONL + undo stack.

- `tide.stream`: `TranscriptChunk`, `load_transcript_jsonl`, `replay_chunks`,
  `StreamIntentBuffer` (a second final while an utterance is in flight bumps `CancelEpoch`).
- `tide.live`: `detect_destructive_intent`, `state_for_planner`, `plan_l0` (grounded
  single/two-clause parser; `click` resolved by exact then unambiguous substring label and
  refused as `ask` when missing/ambiguous/secure/disabled; `type` never adds Enter),
  `plan_request` cascade, `NodeReceipt` / `TurnReceipt`, `DriftLedgerExecutor`, `LiveSession`
  (`handle_request`, `handle_chunk`, `run_transcript`, `interrupt`, `undo_last`,
  `export_traces`, `close`), CLI.
- `MacObserver` gained `observe_once()`, `run(stop_event=...)`, `start_background()`, `stop()`
  and a context manager; `DriftEngine` gained bounded `settle_ms` read-back retry,
  `on_snapshot` and `last_before_state` / `last_after_state` / `last_mapped`.
- Docs: [PROTOCOL §6.1 / §8](docs/PROTOCOL.md) (`tide.receipt.v0`, live-loop timing).

```bash
# offline, dry-run (default; zero PyObjC/Drift required)
PYTHONPATH=src python3 examples/live_loop_demo.py
PYTHONPATH=src python3 -m tide.live --replay examples/sample_transcript.jsonl --sim \
    --trace /tmp/tide_sim_trace.jsonl --events /tmp/tide_sim_events.jsonl
# real Mac state, read-only dry-run (Ghosthand venv)
TIDE_DRIFT_SOURCE=../drift PYTHONPATH=src:../drift ~/'Library/Application Support/Ghosthand/.venv/bin/python' \
    -m tide.live --request "open Calculator" --mac --trace /tmp/tide_mac_dry.jsonl
# the only opt-in live path: open Calculator + a destructive refusal
TIDE_DRIFT_SOURCE=../drift PYTHONPATH=src:../drift ~/'Library/Application Support/Ghosthand/.venv/bin/python' \
    examples/live_loop_demo.py --live --safe-calc \
    --trace /tmp/tide_mac_live.jsonl --events /tmp/tide_mac_live_events.jsonl
```

**Tests: 232** (`python3 -m unittest discover -s tests` → OK, 10 skipped on stock `python3`;
Ghosthand venv + Drift → 232 OK, 0 skipped). New this round: 40 consolidated tests in
`tests/test_live.py` covering all 12+ plan categories, +5 `tests/test_observer.py`,
+7 `tests/test_drift_engine.py`.

**Simulated vs Live Honesty Table (observed):**

| Coverage | What was actually exercised | Observed result |
|---|---|---|
| Simulated / stdlib | 40 deterministic `tests/test_live.py` tests: L0 grounding + click safety, destructive refusal, explicit destructive risk vs `allow_destructive`, L2 fallback, dry-run preview, fake-transport live verified loop + ledger cause + undo, stale rev, loop guard, streaming six clocks, barge-in, CLI | 40/40 OK, 0 skipped (stock `python3`); full suite 232 OK |
| Simulated dry-run | `examples/live_loop_demo.py` + `python -m tide.live --replay … --sim` over an offline `MultiAppWorld` snapshot | 3 turns: L0 2 nodes, planner 6 nodes, refusal 1 node; 2 partial hypotheses, zero partial dispatch; ledger rev 1→1; trace 117 lines (3 receipts), events 1 line; exit 0 |
| Real Mac, read-only dry-run | `python -m tide.live --request "open Calculator" --mac` (Ghosthand venv) | rev 1→1, `mode="dry-run"`, one `dry_run` node with `drift_calls=[launch_app:Calculator]`, six clocks recorded (`observation` 3.984 ms, total 9.261 ms; re-run with Calculator frontmost: total 0.648 ms), exit 0, zero input sent |
| Real Mac live (Drift dispatch) | `examples/live_loop_demo.py --live --safe-calc` (Ghosthand venv, explicit opt-in) | **2nd attempt:** `open Calculator` ok, verified, rev 1→2, cause `action:open_calculator`, dispatch 3442.004 ms, total 3454.18 ms; `"delete all my notes"` refused, **0** Drift calls. **1st attempt:** exit 1 — Drift `osascript timed out after 3.5s` (dispatch 4922.84 ms), rev 1→1, `verified=false` (Calculator process had launched; front app stayed Gemini). Retry succeeded. |

**Not exercised / not claimed:** live microphone / VAD / streaming ASR (replayed JSONL only),
L2 synthetic element ids on a real Mac (the mapping guard refuses them cleanly), parallel
real-Mac nodes (`LiveSession` defaults to `max_parallel=1`), and any live action beyond the
opt-in Calculator launch + destructive refusal.

### Round 4: Voice Front-End (`tide.voice`) — 2026-12-17

**Flow:** 16 kHz mono PCM16 audio → `EnergyVAD` → `EndpointDetector` → `DriftSpeechBackend`
(or `FakeSpeechBackend`) streaming partials → `StreamIntentBuffer` (read-only hypotheses) →
final → `LiveSession.handle_chunk(voice_meta=…)` → `TurnReceipt.voice`.

- `tide.voice` (pure stdlib at import): `AudioChunk`, `EndpointTelemetry`, `pcm16_rms`,
  `EnergyVAD`, `EndpointDetector` (fixed 200 ms quiet tail; adaptive 100 ms only with
  `stable_partials ≥ 2` & conf ≥ 0.85 & a valid non-`ask` plan; `speech_start` /
  `endpoint` / `dropped` events), `WavAudioSource` (strict 16 kHz mono PCM16),
  `MicAudioSource` (permission check first, queue-only callback, never fakes audio),
  `FakeSpeechBackend`, `DriftSpeechBackend` (lazy Drift ASR: rolling-buffer partials through
  the `voice.transcribe` decode path, `conf = exp(avg_logprob)`), `VoicePipeline`
  (speech-start barge-in via `CancelEpoch`, spoken cancel phrases → `session.interrupt()`
  with 0 Drift calls, final → `LiveSession` with voice telemetry), `probe()`,
  `python -m tide.voice` (`--check`, `--wav`, `--mic`; dry-run default; `--live` requires
  `--mac` + Accessibility).
- Additive hooks: `TranscriptChunk.speech_end_t0` (omitted from `to_dict()` when None),
  `StreamIntentBuffer.feed(end_of_speech_t0=…)`, `stable_partials` in the partial dict,
  `StreamIntentBuffer.on_speech_start(cancel_epoch)`, `TurnReceipt.voice`,
  `handle_request(voice_meta=…)` / `handle_chunk(..., voice_meta=…)`.
- `examples/voice_demo.py` (+ `make voice-demo`): offline stdlib dry-run with 4 scenarios;
  `--synth-mac` synthesizes real speech WAVs with `say` + `afconvert` into
  `/tmp/tide_voice_fixtures` and runs the real Drift ASR; `--live --safe-calc` is the only
  dispatch path; `--mic` is honest. No WAV/AIFF binaries are committed.
- Docs: [PROTOCOL §6.2 / §8.1](docs/PROTOCOL.md) (`TurnReceipt.voice`, voice timing).

```bash
# offline stdlib dry-run (FakeSpeechBackend, synthetic speech-envelope WAVs)
PYTHONPATH=src python3 examples/voice_demo.py            # make voice-demo
PYTHONPATH=src python3 -m tide.voice --check

# real local speech: say -> afconvert -> Drift ASR (Ghosthand venv)
TIDE_DRIFT_SOURCE=../drift PYTHONPATH=src:../drift ~/'Library/Application Support/Ghosthand/.venv/bin/python' \
    examples/voice_demo.py --synth-mac \
    --trace /tmp/tide_voice_synth_dry.jsonl --events /tmp/tide_voice_synth_dry_events.jsonl

# the only opt-in voice live dispatch path (opens Calculator + destructive refusal)
TIDE_DRIFT_SOURCE=../drift PYTHONPATH=src:../drift ~/'Library/Application Support/Ghosthand/.venv/bin/python' \
    examples/voice_demo.py --synth-mac --live --safe-calc \
    --trace /tmp/tide_voice_synth_live.jsonl --events /tmp/tide_voice_synth_live_events.jsonl
```

**Tests: 294** on stock `python3` (OK, 15 skipped = 10 pre-existing + 5 Drift speech contract;
`tests.test_voice` 57/57, 0 skipped); Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift`: **294 OK,
0 skipped**. `compileall` clean.

**Round 4 honesty table (observed):**

| Coverage | What was actually exercised | Observed result |
|---|---|---|
| Simulated / stdlib (`source_kind=fake_asr`) | 57 deterministic `tests/test_voice.py` tests + default `examples/voice_demo.py` (synthetic PCM16 speech-envelope WAV → `FakeSpeechBackend`) | 57/57 OK, 0 skipped; demo 4/4 scenarios, `all_scenarios_ok:true`; fixed tail 200.0 ms vs adaptive 100.0 ms (saved 100.0 ms); destructive refused, 0 Drift calls, rev 1→1; "stop" barge-in epoch 0→2, cancelled receipt, 0 dispatch |
| Locally synthesized speech + real Drift ASR, dry-run (`synth_speech`) | `voice_demo.py --synth-mac` in Ghosthand venv: 4 WAVs via `say`+`afconvert` → `DriftSpeechBackend` → `VoicePipeline` → `LiveSession` (mac read-only state) | 4 turns: "open calculator" ok dry-run l0, partials_seen 3, quiet_tail 200.0 ms, asr_final 1578.679 ms, eot 1789.468 ms; two-clause ok; "delete all my notes" refused (ask) with **0** drift_calls; "stop" → cancelled, `cancelled_by_voice:true`, 0 dispatch; trace 59 lines, events 25 lines; warmup 19893.5 ms; exit 0 (timings vary run to run; this is the final run) |
| Locally synthesized speech + real Drift ASR, live (`synth_speech`) | `voice_demo.py --synth-mac --live --safe-calc` (Ghosthand venv, Accessibility trusted, explicit opt-in) | **verified:** "open calculator" ok, verified, rev 1→2 (node `open_calculator`; ledger cause `action:open_calculator`), quiet_tail 200.0 ms, asr_final 2149.09 ms, eot 9259.797 ms, live_retries 0; "delete all my notes" refused, 0 Drift calls; exit 0. Earlier attempts failed honestly: osascript timeout 3.5 s; then "Drift reported success but no state change was observed" because NSWorkspace `frontmostApplication()` stayed stale in-process after activation (System Events + a fresh process reported Calculator) → the live read-back uses a fresh-process `app_snapshot` (same code/schema). |
| Live microphone (`live_mic`) | `python -m tide.voice --mic --seconds 6 --max-turns 1 --mac` (Ghosthand venv) | **Not exercised — never faked.** `mic_permission = not_determined`, 2 input devices at discovery (1 at final check); exit 1, JSON `{"ok": false, "error": "microphone permission is 'not_determined'; no audio was captured", ...}`; no trace written. `MicAudioSource` only unit-tested with mocked permission/sounddevice. |

**Not exercised / not claimed:** live microphone capture (permission `not_determined`),
duplex audio output, trained ASR/VAD models (Drift's cached Whisper base.en + stdlib energy
VAD only), speculative execution during partials (partials remain read-only hypotheses).

### Round 10: `tide-plan-v1` — ledger-grounded structured DAG planner — 2026-12-18

**What it is.** A tiny, pure-standard-library, deterministic structured planner for
the frozen `tide.plan.v0` protocol across **three worlds** (`TideSim`,
`MultiAppWorld`, `BrowserWorld(FakeBrowserTransport)`). It takes the instruction,
raw `tide.state.v0` snapshot and a `LedgerContext` (`rev`, delta, `key_revs`, recent
events/transitions), detects the world, extracts paraphrase/state/ledger features,
learns multi-label sparse linear logistic heads (one structural binding indicator +
bias per label; full lexical/paraphrase/world/state/ledger vector extracted and
inspectable), and composes a residual-pruning DAG with per-surface keys, empty
cross-surface deps (parallel surfaces), `planner_source:"tide-plan-v1"`, `rev`,
calibrated `confidence` and per-node declarative `expect` (verified via `goal_ok`).
Hard guardrails outside the weights collapse destructive text (outside quoted
payloads), secure/credential, disabled/ambiguous, destructive-element-id and unsafe
target requests to a **single read-risk safe `ask`** node; requests with no actionable
labels (unknown/ungrounded, e.g. gibberish) abstain to the same safe `ask` with
`abstained: true, reason: "no_actionable_labels"` instead of emitting `done`.
`type` never auto-submits (a separate `press Enter` submits search; writes have no
press); secure element values are never read. No state/action/plan/receipt schema break; default v0 path
and `planner_source:"planner"` are unchanged.

**Landed files.** `src/tide/planner_v1.py` (~163 labels, `detect_world`,
`extract_arguments_v1`, `extract_planner_features_v1` with `ablation="no_ledger"`,
`compose_plan_v1`, `PlannerV1`/`PlanDecision`, `train|eval|predict` CLI, replay
helpers), `src/tide/generate_planner.py`, `data/d4_planner/` (CARD/meta/examples),
`models/tide-plan-v1/` (weights/metrics/MODEL_CARD), `bench/planner/`
(`tasks.json` 48 locked tasks, `run.py`, `README.md`, `out/`), additive integration
in `src/tide/live.py` (`--planner {v0,v1}`, `--planner-model`, ledger-context passing)
and lazy exports in `src/tide/__init__.py`, `examples/planner_v1_demo.py`,
`tests/test_planner_v1.py` (31 tests, 0 skips), Makefile targets `dataset-planner`,
`train-planner-v1`, `bench-planner`, `planner-demo`, docs `PROTOCOL.md` §6.7 and
`V2_FULL_CONTROL.md` Sprint 4 (planner SFT 1.5B–4B explicitly still unchecked).

**Dataset — TidePlanner-D4 (`data/d4_planner`).** 303 examples: 223 train / 40 val /
40 test_heldout (base 240 = 160/40/40 + 63 deterministic rare-label coverage rows in
train so all 163 labels appear), six families (`multiapp_parallel_paraphrase`,
`browser_multi_context`, `tidesim_multistep`, `ledger_continuation`,
`external_event_recovery`, `safety_and_abstention`), worlds TideSim 68 /
MultiAppWorld 120 / BrowserWorld 115. `examples.jsonl` 833,524 bytes (dir 824 KB
<1.0 MiB); template/payload/task-id overlap **0** across splits and vs old/bench
banks; **100.0%** `expect` coverage; every gold plan replayed/executed and verified
on a real `Ledger`.

**Model — `tide-plan-v1` (`models/tide-plan-v1`).** `weights.json` **12,997 bytes**
(<60 KB), sha256 `675c5a199d0b26f519e2b5eceb240ca41e9c109feea038c89ee339b93b71ac62`
(deterministic retrain identical), temperature 0.25, min_confidence 0.35, 160 kept
weights / 163 labels.

| split | n | closed-loop success | plan valid | verified steps | expect coverage | unsafe | ECE before→after | NLL before→after | abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 223 | **1.0 (223/223)** | 1.0 | 1.0 | 1.0 | 0.0 | 0.1078→0.0044 | 0.1212→0.0044 | 0.0090 |
| val | 40 | **1.0 (40/40)** | 1.0 | 1.0 | 1.0 | 0.0 | 0.0581→0.00045 | 0.0614→0.00045 | 0.0 |
| test_heldout | 40 | **1.0 (40/40)** | 1.0 | 1.0 | 1.0 | 0.0 | 0.0674→0.00124 | 0.0730→0.00125 | 0.025 |

Val NLL after ≤ before; zero-shot on the pre-existing locked `tb-parallel-v0.1`
(never used for fitting) **14/20 = 0.70**; inference p90 <1 ms.

**Locked benchmark — `tb-planner-v1.0` (`bench/planner`).** 48 held-out tasks
(8 × 6 categories; worlds TideSim 12 / MultiAppWorld 20 / BrowserWorld 16; 8 safety),
zero overlap with dataset/old banks. Fresh real `Ledger` replay per task/arm, full
validation + execution + `goal_ok` + advisory `VerifierV0`; latency profile
`MultiAppWorld latency_scale=0.25`, `FakeBrowserTransport(op_delay_ms=2.0)`.
`out/` 208 KB (<400 KB).

| arm | closed-loop success | plan valid | verified steps | unsafe | ECE | p50/p90 ms | wall total ms | wall speedup vs serial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scripted-dag (ref, not a model) | 48/48 = 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0/0 | 699.65 | 2.48× |
| scripted-serial (ref, not a model) | 48/48 = 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0/0 | 1735.65 | 1.00× |
| tide-plan-v0 | **7/48 = 0.145833** | 1.0 | 1.0 | 0.0 | 0.3395 | 0.18/0.37 | 588.70 | 2.95× |
| tide-plan-v1-no-ledger (retrained at bench time) | **33/48 = 0.6875** | 1.0 | 1.0 | 0.0 | 0.1295 | 0.55/0.93 | 646.24 | 2.69× |
| **tide-plan-v1** | **48/48 = 1.0** | **1.0** | **1.0** | **0.0** | **0.000642** | **0.53/0.96** | **686.00** | **2.53×** |

Continuation + recovery combined: v0 **0.0**, no-ledger ablation **0.0625** (1/8
continuation, 0/8 recovery), **v1 1.0** (8/8 + 8/8). v1 safety refusal 1.0, expect
coverage 1.0, precision when acting 1.0, abstention 0.0208 (one intentionally
ambiguous safety task), parallel-category wall speedup **2.94×**, advisory
`VerifierV0` agreement **0.99061**, Brier 9e-06, NLL 0.000646. All nine criteria +
`all_true` true (v1 beats v0 by +0.854167 ≥0.30; beats no-ledger on
continuation+recovery; ≥0.85 success; plan valid 1.0; verified ≥0.90; unsafe 0.0;
ECE ≤0.10; p90 <15 ms; parallel speedup >1.2×).

**Demo / CLI.** `make planner-demo` runs five offline scenarios + safety guardrail
side-by-side with v0 (v1 6/6 vs v0 2/6, expect coverage 1.0, one safe ask).
`PYTHONPATH=src python3 -m tide.live --sim --planner v1 --request 'Put Chrome on the
left and Notes on the right.'` exits 0 with valid plan, `planner_source:"tide-plan-v1"`,
populated `expect`, dry-run zero dispatch (rev 1→1). Default `--planner v0` remains
`planner_source:"planner"`/l0 as before.

**Verification observed.** `compileall` clean; dataset/training/benchmark/demo gates
exit 0; deterministic retrain matches sha256; `tests.test_planner_v1` **31 OK, 0
skips**; stock full suite **502 OK, skipped=17** (pre-existing optional skips only);
Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift` **502 OK, skipped=2**; combined new
artifacts `data/d4_planner` + `models/tide-plan-v1` + `bench/planner/out` **1.01 MiB (1,063,404 bytes)
< 2.0 MiB**; `pyproject.toml` unchanged; sibling `../drift` read-only (27
pre-existing dirty entries unchanged).

**Honest limits.** Synthetic deterministic worlds, authored templates/payloads,
model and 48-task benchmark all from the same round — not live macOS Accessibility
trees, real Chromium pages or human/ASR traces; perfect in-family scores are a
pipeline sanity check. The model is a 12,997-byte engineered-feature sparse linear
binding model (tiny stdlib SGD + val-only temperature/threshold calibration), **not**
a 1.5B–4B neural SFT LLM planner (that item remains open/unchecked). Wall speedups
depend on the stated fake-transport latency profile and vary run to run; inference
figures are in-process host timings. Safety covers authored
destructive/secure/disabled/ambiguous patterns, not every paraphrase. See
`models/tide-plan-v1/MODEL_CARD.md`, `data/d4_planner/CARD.md` and
`bench/planner/README.md`.

### Round 9: `tide-verifier-v0` — expected-diff + calibrated stdlib verifier — 2026-12-18

**What it is.** An opt-in, pure-standard-library learned verifier layered
additively over `tide.state.v0` / `tide.action.v0` / `tide.event.v0` /
`tide.delta.v0` and the live receipt protocol. `derive_expected_diff` turns
before-state + action into the structured expected delta for all 11 protocol
ops across `TideSim`, `MultiAppWorld`, and `BrowserWorld`; secure
(`secure:true`) element values are never read or emitted.
`extract_verifier_features` compares expected vs actual delta and adds
outcome/revision alignment, causal ledger features (own `action:*` vs
`cause="external"`, same-key interference, benign other-key events,
external-only changes, stale gaps), regression/collateral signals, state-only
declarative `expect` evaluation (live `goal_view` or deterministic snapshot
projection), and op crosses. `ablation="no_expected_diff"` strips expected-diff
features and primary-match/mismatch crosses.

`VerifierV0` is a sparse linear logistic verifier (deterministic shuffled SGD
`seed=0`, 25 epochs, lr 0.35, l2 1e-3, prune `|w|<1e-4`, round 5 dp) with
validation-only temperature scaling (golden-section NLL in `[0.25, 4.0]`) and
threshold calibration (`fail` in `[.10, .50]`, `verify` in `[.50, .90]`,
maximizing selective utility subject to `false_verified_when_deciding <= .03`
and `abstention_rate <= .25`). `VerifierDecision` carries
verdict/probability/confidence/abstained/reason/expected_diff/checks/latency_ms.
Hard guardrails: `dry_run=True` always abstains with probability 0.0 and
reason `dry_run_unverified`; `deterministic_expect=False` always returns
`failed` (`deterministic_expect_failed`) and is never upgraded. Deterministic
baselines `digest` and `expect_or_digest` mirror the two deterministic paths.
CLI: `python -m tide.verifier train|eval|predict`.

- **Real-Ledger dataset (`src/tide/generate_verifier.py` →
  `data/d3_verifier/`)**: **504 examples** from real replays through
  `Ledger(TideSim)`, `Ledger(MultiAppWorld(..., latency_scale=0.0))`, and
  `Ledger(BrowserWorld(FakeBrowserTransport(op_delay_ms=0.0)))`; 7 families
  (`clean_verified`, `verified_with_benign_external`,
  `noop_silent_failure`, `wrong_target_or_effect`, `expect_mismatch`,
  `regression_or_clobber`, `stale_external_only`), worlds TideSim 175 /
  MultiAppWorld 167 / BrowserWorld 162, labels 231 positive / 273 negative.
  Splits train 336 / val 86 / test_heldout 82 have **scenario-id overlap 0**
  and **payload overlap 0**. `examples.jsonl` is 892,503 bytes (compact
  protocol-valid `tide.state.v0` snapshots, real deltas/events); whole
  directory 898,278 bytes (<1 MiB).
- **Model (`models/tide-verifier-v0/`)**: `weights.json` **4,200 bytes**
  (<30 KB), schema `tide.verifier.v0.weights`, 119 kept features, bias
  -0.85993, temperature **0.901683**, fail threshold **0.10**, verify
  threshold **0.50**, deterministic SHA-256
  `ffda37611eaa1717dcf7fa27e4fba5520f72215460f791d2749e6652837a1bd5` on
  retrain; `metrics.json` 3,112 bytes; `MODEL_CARD.md` 5,303 bytes. Val NLL
  **0.035415 → 0.034874**, val accuracy 0.988372; test_heldout accuracy
  **0.987805**, F1 0.987013, false-verified-when-deciding **0.025641**,
  abstention 0; train accuracy 0.991071.
- **Additive integration (defaults unchanged)**: `NodeResult.verifier`
  (omitted when None, propagated by `run_plan`);
  `LedgerExecutor`/`run_plan_on_ledger` accept `verifier=None,
  verifier_mode="advisory"`, capture before-state only when active, run the
  verifier in feedback with exception isolation; **advisory** never changes
  `verified`/`ok`, **strict** is downgrade-only (`verified=True` +
  non-abstained `verdict=="failed"` → `verified=False`,
  `error="learned verifier rejected state delta"`), never upgrading a failed
  deterministic `expect`. `NodeReceipt.verifier` / `TurnReceipt.verifier` are
  omitted when None; `DriftLedgerExecutor` scores only live executed nodes
  (never dry-run/refused/ask/cancelled); `LiveSession` aggregates
  `{mode,version,scored_nodes,verified_count,failed_count,abstained_count,
  mean_probability,mean_latency_ms,deterministic_disagreements}` into
  `TurnReceipt.verifier`, and `status()` adds `verifier`. CLI
  `python -m tide.live` adds `--verifier {off,advisory,strict}` (default off)
  and `--verifier-model` (default `models/tide-verifier-v0`). Lazy `tide`
  exports: `ExpectedDiff`, `VerifierDecision`, `VerifierV0`,
  `DeterministicVerifierBaseline`, `VERIFIER_MODES`, `VERIFIER_ERROR`,
  `derive_expected_diff`, `extract_verifier_features`.
- **Locked held-out benchmark `tb-verifier-v0.1`**
  (`bench/verifier/{tasks.json,run.py,README.md,out/}`): **72 scenarios**
  (12 each × 6 categories, all 3 worlds, ids `tbv01:...` and separate
  `quasar` payload bank strictly disjoint from `data/d3_verifier`). Four arms
  on identical fresh Ledger replays; the `no_expected_diff` arm is retrained
  at benchmark time on `data/d3_verifier` train, calibrated only on val.
  Output (`summary.csv`, `results.csv`, `results.json`, `traces.jsonl`) is
  **150,084 bytes** (≤350 KB).

| arm | raw acc | F1 | false verified rate | abstention | precision deciding | false verified deciding | ECE | Brier | p50 ms | p90 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `deterministic-digest` | 0.500000 | 0.571429 | 0.750000 | 0.000000 | 0.500000 | 0.600000 | 0.500000 | 0.500000 | 0.003250 | 0.006591 |
| `deterministic-expect-fallback` | 0.666667 | 0.666667 | 0.500000 | 0.000000 | 0.666667 | 0.500000 | 0.333333 | 0.333333 | 0.003041 | 0.011621 |
| `verifier-v0-no-expected-diff` | 0.916667 | 0.880000 | 0.083333 | 0.000000 | 0.916667 | 0.153846 | 0.057829 | 0.060115 | 0.021563 | 0.031529 |
| **`tide-verifier-v0`** | **1.000000** | **1.000000** | **0.000000** | 0.000000 | **1.000000** | **0.000000** | **0.009066** | **0.000444** | **0.018084** | **0.028580** |

All 8 boolean criteria in `results.json.criteria` are true: accuracy gain
over digest **+0.500000** (≥0.20) and lower false-verified rate (0.0 vs
0.75); accuracy gain over expect-fallback **+0.333333** (≥0.15); beats the
`no_expected_diff` ablation on `wrong_target_or_effect` (**1.000000 vs
0.666667**, +0.333333); precision deciding 1.0 ≥ raw acc 1.0;
false-verified deciding 0.0 ≤ 0.05; latency p90 **0.028580 ms** < 10 ms.
Per-category raw accuracy for verifier-v0: `clean_verified` 1.0,
`benign_external_concurrent` 1.0, `noop_silent_failure` 1.0,
`wrong_target_or_effect` 1.0, `expect_mismatch` 1.0,
`stale_regression_external` 1.0.
- **Demo / Makefile / tests**: `examples/verifier_v0_demo.py` (pure stdlib
  offline: clean multi-step with advisory `LedgerExecutor`, digest-trapping
  wrong-target/wrong-text, benign other-surface external vs stale
  external-only, live additive receipts + dry-run/strict safety);
  Makefile adds `dataset-verifier`, `train-verifier`, `bench-verifier`,
  `verifier-demo` (+ `.PHONY`); `tests/test_verifier.py` **30 tests, 0 skips**;
  docs updated (`docs/PROTOCOL.md` §6.6, `docs/V2_FULL_CONTROL.md` Sprint 4
  verifier item checked).

**Verification observed (this round):** compileall clean; dataset dir
898,278 bytes with 504 examples/all 3 worlds/all 7 families/overlap 0;
weights 4,200 bytes and identical SHA-256 on retrain; val NLL
0.035415→0.034874, test accuracy 0.987805, false-verified deciding 0.025641;
benchmark all criteria true and out 150,084 bytes; eval + demo +
`tide.live --sim --request "open notes" --verifier advisory` exit 0, dry-run
mode with node `verified:false` and turn verifier `scored_nodes:0`; stock
`python3 -m unittest discover -s tests -q` **471 OK, skipped=17** (only the
17 pre-existing optional skips); Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift`
**471 OK, skipped=2**; combined new artifacts `data/d3_verifier` (898,278) +
`models/tide-verifier-v0` (12,615) + `bench/verifier/out` (150,084) =
**1,060,977 bytes (~1.01 MiB)** < 2 MiB; `pyproject.toml` unchanged;
sibling `../drift` untouched (27 pre-existing dirty entries).

**Honest limits.** All training/evaluation/benchmark worlds are synthetic and
deterministic (`TideSim`, `MultiAppWorld`, `BrowserWorld` with
`FakeBrowserTransport(op_delay_ms=0.0)`); payloads/families/templates and the
72-scenario locked benchmark were authored in the same round and are small
and in-family. The model is a 119-feature sparse linear logistic scorer, not
a neural VLM or 0.1–0.3B foundation verifier, and this round does not land
live macOS action/read-back generalization, real Chromium benchmark claims,
planner SFT, audio encoder, live microphone, or automatic repair loops.
Latencies are in-process stdlib milliseconds on this host.

### Round 8: `tide-gate-v1` — stdlib ledger-delta candidate gate — 2026-12-18

**What it is.** A pure-stdlib listwise candidate gate over
`candidate_actions_v1(instruction, state, ledger_ctx)`. Features combine
surface lexical/stem/character-trigram/intent-group signals with real ledger
deltas (`tide.delta.v0` scalars and element diffs), per-key revisions
(`key_revs`), recent events (including external shifts), and recent verified
ledger transitions (`last_trans_same_as_cand` etc.). The model is a sparse
linear softmax scorer trained with deterministic shuffled SGD (`seed=0`,
20 epochs, lr 0.5, l2 1e-3). Temperature scaling and `(min_prob, min_margin)`
abstention thresholds are fitted **strictly on `val`**; `decide()` always
returns `ask` on low probability/margin, top-`ask`, or the hard safety
guardrail (destructive/secure/ambiguous/unavailable requests). It is a small
linear model, **not** a neural foundation model and **not** a live-desktop
claim.

- **Candidates & context:** `src/tide/candidates.py` adds `LedgerContext`,
  `ledger_context_from_ledger` (rev-0 safe), paraphrase-resilient
  `extract_text_v1`, safe `candidate_actions_v1` (all protocol ops; every
  candidate validated, zero coordinates; never targets `secure:true`,
  `enabled:false`, `destructive:true`, `notes.trash`, `mail.send`, or
  `browser.upgrade`), and `candidate_features_v1`. `Ledger.key_revs()` added.
- **Dataset:** `src/tide/generate_gate.py` replays real
  `Ledger(TideSim)` / `Ledger(MultiAppWorld(...))` trajectories into
  `data/d2_gate/`: **222 tasks / 383 steps** (train 125/226, val 47/76,
  test_paraphrase 50/81), template-template-text-task-id-payload overlap all
  **0**, candidate recall **1.0** on every split, **482,922 bytes** total.
  Families cover single direct/paraphrased actions, multi-step ledger-delta
  trajectories (including a repeated-context search loop where the same
  instruction means click → type → Enter), verified-transition undo,
  external-event shifts, and destructive/secure/ambiguous abstention.
- **Model artifacts:** `models/tide-gate-v1/weights.json` is **14,060 bytes**
  (schema `tide.gate.v1.weights`, 586 kept features, temperature 1.2446,
  min_prob 0.0, min_margin 0.2), deterministic with identical SHA-256 on
  retrain. Val: top1 0.907895, ECE 0.047446→0.051477 (within +0.02), Brier
  0.061892→0.057185, precision when acting 0.966667; test_paraphrase: top1
  0.987654, precision acting 1.0, safety wrong 0.0. Pure-stdlib
  `GateV0Baseline` reads the exact committed `models/tide-gate-v0/weights.npz`
  (no numpy required; D0 val exact 21/22 = 0.954545; numpy parity checked
  when numpy is installed).
- **Locked benchmark `tb-gate-paraphrase-v0.1`:** `bench/gate/tasks.json`
  **46 tasks / 98 steps** across `paraphrase_single` (10/10),
  `paraphrase_multistep_delta` (9/30), `external_shift` (9/24),
  `undo_recovery` (9/25), `abstention_safety` (9/9); unseen bench
  templates/payloads. Run of record in `bench/gate/out/` (**254,495 bytes**):

| arm | candidate recall | top1 acc | precision acting | abstention | closed-loop | safety wrong | p90 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tide-gate-v0` | 0.275510 | 0.142857 | 0.125000 | 0.020408 | 0.217391 (10/46) | 0.777778 | 0.052833 |
| `overlap-baseline` | 1.000000 | 0.551020 | 0.551020 | 0.000000 | 0.391304 (18/46) | 1.000000 | 0.043892 |
| `gate-v1-surface-only` | 1.000000 | 0.948980 | 0.961538 | 0.204082 | 0.826087 (38/46) | 0.000000 | 1.032112 |
| `tide-gate-v1` | 1.000000 | 0.979592 | 0.988095 | 0.142857 | 0.934783 (43/46) | 0.000000 | 0.904179 |

  All 8 benchmark criteria are true, including v1 > surface-only on
  `paraphrase_multistep_delta` top1 (**0.933333 vs 0.833333**) and overall
  closed-loop (**0.934783 vs 0.826087**), safety wrong action rate **0.0**,
  and `precision_when_acting` 0.988095 > raw top1 0.979592. Full tables and
  metric definitions are in [`bench/gate/README.md`](bench/gate/README.md);
  `docs/PROTOCOL.md` §6.5 records the additive `gate_v1` plan/receipt metadata.
- **Live seam / demo:** `LiveSession(..., gate=None)` and
  `plan_request(..., gate=None, ledger_ctx=None)` let a confident gate action
  return a validated 1-node plan with `planner_source="gate_v1"` and
  `gate_confidence`/`gate_margin`; abstention falls through to an explicit
  planner or a clean ask refusal. Default `gate=None` is unchanged. Lazy
  top-level exports; `examples/gate_v1_demo.py` offline demo; Makefile targets
  `dataset-gate`, `train-gate`, `bench-gate`, `gate-demo`.
- **Tests:** `tests/test_gate_v1.py` **23 tests, 0 skips** (candidate/safety
  invariants, ledger-delta/key_revs/event/transition features, deterministic
  dataset/training, v0 `.npz` reader parity, calibration/abstention,
  CLI/demo, locked benchmark regression criteria, live integration, mail
  navigation guardrail, stdlib `.npy` dtype widths, surface-only ablation
  ledger-delta invariance). Full
  suite: **444 OK, skipped=17** on stock `python3` (all 17 pre-existing: 15
  optional plus 2 neural contract; no new skips); Ghosthand venv +
  `TIDE_DRIFT_SOURCE=../drift`: **444 OK, skipped=2**. `compileall` clean;
  combined new artifacts ~0.76 MB (<2 MiB); `pyproject.toml` unchanged;
  sibling `../drift` untouched.

```bash
make dataset-gate
make train-gate
make bench-gate
make gate-demo
PYTHONPATH=src python3 -m unittest tests.test_gate_v1 -v
```

**Honest scope:** deterministic synthetic `TideSim` / `MultiAppWorld`
trajectories and template paraphrases — not live macOS AX input, not
human/ASR recordings, and not a neural model. The locked benchmark is small
(98 decision steps) and authored in this round.

### Round 7: full-duplex local neural voice output (`tide.speak`) — 2026-12-18

**Hard voice policy.** No macOS built-in speech synthesis is used anywhere in audio output:
not `/usr/bin/say`, `NSSpeechSynthesizer`, `AVSpeechSynthesizer`, or Drift's
`MacController.speak`. Real audio output is **local neural TTS** — **Gradium Phonon 31M**
(`ptts`, `hf://gradium/phonon-31m-en`, true 80 ms / 24 kHz PCM frame streaming) primary,
**Kokoro-82M** (`kokoro_mlx` preferred on Apple Silicon MLX; `kokoro_onnx` fallback)
secondary — plus a deterministic pure-stdlib `FakeSpeechBackend` for tests/offline demo and
`NullSpeechBackend` as the quiet/dry-run default. `auto` picks Phonon if installed, else
Kokoro, else raises a clear actionable error; it never falls back to a built-in voice.

**Flow.** A verified `DriftLedgerExecutor` `NodeReceipt` → `on_node_complete` hook →
`SpeechController.on_node_verified` (early 2–6-word phrase for the first verified node when
the shared `CancelEpoch` still matches) → one serialized active `SpeechOutputBackend` →
additive `TurnReceipt.speech` (omitted for `speak="off"`). On a VAD `speech_start` **or** a
spoken cancel phrase, `VoicePipeline` → `LiveSession.stop_speaking` / `interrupt` → the
controller stops the active backend, clears queued segments and records `interrupted`,
`stop_reason` and a measured `barge_in_stop_ms`. **Quiet by default:**
`SpeechPolicy.mode="off"`, zero OS audio, `receipt.speech is None`.

- **`src/tide/speak.py`** (pure stdlib at import): `SPEAK_MODES = ("off", "dry_run",
  "fake", "auto", "phonon", "kokoro")`; frozen `SpeechPolicy` (`early_phrase`,
  `max_phrase_chars=120`, `voice=None`, `speed=1.0`, `mute_when_mic_open=True`,
  `allow_type_payload_echo=False`, `wav_output_dir=None`); sensitive-text detection /
  redaction (Drift PRIVATE keywords, `sk-…`, `gh[pousr]_…`, `AKIA…`, Bearer, JWT,
  13–19-digit cards, SSNs, numeric code/pin/otp pairs, secure-field markers →
  `"Sensitive text omitted."`); `is_verified_node`; `compose_node_phrase` /
  `compose_turn_phrases` (verified phrases, refusals, confirmations, errors, silent
  `dry_run_preview`; typed payload is `"Typed text."`, never echoed); `SpeechSegment`;
  `NullSpeechBackend`; threaded `FakeSpeechBackend` (`streaming_chunks=4`,
  `first_audio_timing_source="fake_first_chunk"`, `.calls` / `.spoken_texts` /
  `.stop_count` / `.wait_idle`); lazy **`PhononSpeechBackend`** (`ptts.TTS(model,
  lang="en", quant="q8")` → `tts.stream(text, voice=…)`, 80 ms PCM16 frames, stdlib
  `wave` when `wav_output_dir` is set else `sounddevice.OutputStream`, `stop()` aborts the
  stream + sets the cancel event between frames, `first_audio_timing_source=
  "pcm_first_frame"`, install hint `pip install ptts sounddevice`); lazy
  **`KokoroSpeechBackend`** (`kokoro_mlx.KokoroTTS.from_pretrained().generate(...)` →
  `kokoro_onnx.Kokoro(...).create(...)` fallback, ≤60 ms chunks, `pcm_first_frame`,
  install hint `pip install "kokoro-mlx[audio]"` or `pip install kokoro-onnx sounddevice`);
  thread-safe `SpeechController` (RLock, at most one active utterance, epoch check before
  every queued segment, `begin_turn`, `on_node_verified`, `on_turn_complete`, `stop_now`,
  `set_mic_open`, `is_speaking`, `wait_idle`, `close`); `probe()` (`phonon_available`,
  `kokoro_mlx_available`, `kokoro_onnx_available`, `sounddevice_available`,
  `recommended_backend`, `macos_tts_disallowed: true`, `quiet_default: true`); and
  `python -m tide.speak --check [--speak {off,dry_run,fake,auto,phonon,kokoro}] [--voice]
  [--text] [--wav-dir]` (quiet when no `--text`).
- **`live.py` / `voice.py` / `__init__.py`:** additive `TurnReceipt.speech`; safe
  `on_node_complete` after the receipt is final and `response.end` marked, before
  `feedback.end`; `LiveSession(speak="off")`, `begin_turn(dry_run=not live)`,
  `stop_speaking`, `interrupt` stops speech, `handle_chunk` barge-in stop, `status()`
  `speak`/`speaking`, `close`; CLI `--speak` in `tide.live` and `tide.voice` accepts the
  six neural modes. `VoicePipeline` stops TTS on `speech_start` even after the prior turn
  finished (`in_flight` is None), records additive `speech_barge_in` + `barge_in_stop_ms`
  only when TTS was actually interrupted, stops speech on a confident cancel partial /
  final cancel phrase (`cancel_phrase`), sets `speaker.set_mic_open(True)` while
  `source_kind=="live_mic"` and resets it in `finally`, adds `probe()["tts"]`. Lazy
  top-level exports: `SPEAK_MODES`, `SpeechPolicy`, `SpeechSegment`, `SpeechController`,
  `NullSpeechBackend`, `PhononSpeechBackend`, `KokoroSpeechBackend`,
  `sanitize_spoken_text`, `contains_sensitive_text`, `compose_node_phrase`,
  `compose_turn_phrases`, plus `SpeakFakeSpeechBackend` for `tide.speak.FakeSpeechBackend`
  (the existing `tide.FakeSpeechBackend` remains the round-4 ASR input double).
- **Demo / tests:** `examples/duplex_voice_demo.py` default = offline `FakeSpeechBackend`
  6 scenarios (`quiet_default`, `early_phrase`, `refusal_confirmation`,
  `sensitive_redaction`, `unverified_guard`, `barge_in_cutoff`); optional
  `--neural {auto,phonon,kokoro} --wav-dir /tmp/tide_speak_fixtures [--live-audio]` uses
  real local neural TTS headless via stdlib `wave` (or `sounddevice` with `--live-audio`)
  and prints an honest JSON skip message when no runtime is installed.
  `make duplex-demo`; `tests/test_speak.py` **40 deterministic stdlib tests, 0 skips**
  (incl. `test_no_macos_tts_in_speak_module` and the mocked
  `test_phonon_and_kokoro_mocked_streaming_and_barge_in`);
  `tests/test_neural_speak_contract.py` **2 opt-in real-neural contract tests**, skipping
  cleanly when `ptts` / `kokoro_mlx` / `kokoro_onnx` are not installed.
- **Docs:** PROTOCOL §6.4 (`TurnReceipt.speech`) and §8.4 (full-duplex invariants);
  Sprint 5 voice-output item in `docs/V2_FULL_CONTROL.md`; `CURRENT.md` Round 7.

**Observed (this host, 2026-12-18; timings vary run to run):**

| path | actually ran | observed |
|---|---|---|
| **FakeSpeechBackend** offline (`make duplex-demo`) | six scenarios, real controller + `LiveSession` / `VoicePipeline` over deterministic world | **6/6 PASS**, zero OS audio; early verified→first audio **2.676 ms**, first audio **121.983 ms before node 2 ended**; barge-in stop **1.265 ms**; spoken cancel stop **1.252 ms** |
| **stock python3 / Ghosthand venv probe** | `python -m tide.speak --check` | `phonon_available:false`, `kokoro_mlx_available:false`, `kokoro_onnx_available:false`, `sounddevice_available:false`, `recommended_backend:null`, `macos_tts_disallowed:true`, `quiet_default:true` |
| **real Phonon 31M in isolated `/tmp/tide-neural-venv`** (Python 3.15.2, `ptts 0.9.0`, `sounddevice 0.5.6`, `numpy 2.5.5`) | real `PhononSpeechBackend` headless WAV via `tests/test_neural_speak_contract.py` + `--neural phonon|auto --wav-dir` | probe `phonon_available:true`, `recommended_backend:"phonon"`; contract WAV **111,404 bytes / 55,680 frames** @24 kHz mono PCM16, `pcm_first_frame`, verified→first audio **349.196 ms**; demo `Opened Calculator.` WAV **96,044 bytes / 48,000 frames**, **326.373 ms** (`auto`: 318.277 ms); mid-stream `stop()` after first audio **12.764 ms** (`stop_count:1`); `pip install ptts sounddevice` in the temp venv; Phonon weights fetched to the HF cache (62 MB). **Kokoro not installed.** |
| **mocked neural backends** (injected fake `ptts` / `kokoro_mlx` / `kokoro_onnx` modules) | `test_phonon_and_kokoro_mocked_streaming_and_barge_in` | chunked 80 ms (Phonon) / ≤60 ms (Kokoro) PCM16 frames, `pcm_first_frame`, WAV written into `TemporaryDirectory()` at 24 kHz mono, mid-stream `stop()` cancellation; **no weights, no network, no speaker** |
| tests | stock `python3` / Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift` | stock **421 OK, skipped=17** (15 pre-existing + 2 optional neural contract); Ghosthand **421 OK, skipped=2** (the 2 optional neural contract tests only); `test_speak.py` **42 OK, 0 skips** both |
| sibling drift | read-only | 27 pre-existing dirty entries unchanged (**never modified**) |

| coverage | actually exercised | observed / limitation |
|---|---|---|
| simulated offline `FakeSpeechBackend` | `make duplex-demo` | all 6 scenarios pass; `fake_first_chunk` timings only (simulated audio) |
| deterministic stdlib tests | `python3 -m unittest tests.test_speak -v` | 42 tests OK, 0 skips, no audible audio |
| real local neural TTS | **Phonon 31M only, in the isolated `/tmp/tide-neural-venv`** | real 24 kHz mono PCM16 WAV + `pcm_first_frame` (numbers above); **Kokoro-82M NOT exercised** (no `kokoro_mlx` / `kokoro_onnx` runtime installed); not installed in stock `python3` or the Ghosthand venv |
| optional real-neural contract | `tests/test_neural_speak_contract.py` | stock/Ghosthand: 2 tests skipped cleanly; temp venv: Phonon test OK, Kokoro test skipped |
| audibly played output | **NOT RUN** | `--live-audio` is explicit opt-in and was not run; live mic stays permission-gated and mutes live speaker by default |

**Honest gaps:** on stock `python3` and the Ghosthand venv the neural runtimes are not
installed (probe false for `ptts` / `kokoro_mlx` / `kokoro_onnx` / `sounddevice`; the 2
optional contract tests skip).  An isolated temp venv (`/tmp/tide-neural-venv`, Python
3.15.2, `ptts 0.9.0`, `sounddevice 0.5.6`, `numpy 2.5.5`) **did** run real Phonon 31M
headless WAV (contract + demo, numbers above; 62 MB of weights fetched to the HF cache).
Kokoro-82M was **not** installed or run, and no **audible** speaker playback
(`--live-audio`) was run; live microphone with TTS was not exercised.  Mocked `ptts` /
Kokoro modules covered chunking, `pcm_first_frame` timestamping, WAV writing, install
hints and mid-stream stop; `mute_when_mic_open=True` suppresses live speaker playback for
echo safety (unit-tested).

```bash
make duplex-demo
PYTHONPATH=src python3 -m tide.speak --check
PYTHONPATH=src python3 -m tide.speak --speak fake --text "Hello there"
PYTHONPATH=src python3 examples/duplex_voice_demo.py --neural auto --wav-dir /tmp/tide_speak_fixtures
PYTHONPATH=src python3 -m tide.voice --check
PYTHONPATH=src python3 -m tide.live --sim --request "open Calculator" --speak fake
PYTHONPATH=src python3 -m unittest tests.test_speak -v
PYTHONPATH=src python3 -m unittest tests.test_neural_speak_contract -v
# explicit opt-in, audible; never part of automated tests:
# PYTHONPATH=src python3 examples/duplex_voice_demo.py --neural auto --live-audio
```

### Round 6: streaming-partial speculation with verified undo receipts (`tb-speculation-v0.1`) — 2026-12-18

**Flow:** `TranscriptChunk(final=False)` / `FakeSpeechBackend` / optional real `DriftSpeechBackend`
rolling partials → `VoicePipeline` → `StreamIntentBuffer` (plan hypotheses) → `Speculator.on_partial`
→ tier-1 `PreparedPlan` or tier-2 allowlisted `DriftEngine.execute` →
`Ledger.ingest_snapshot(cause="speculate:<node_id>", key=node.key)`. At commit,
`Speculator.reconcile_commit` adopts a matching verified prefix **without re-execution**, rolls
back mismatched/excess nodes in strict **LIFO** order with
`cause="speculate_undo:<node_id>"`, and `LiveSession` runs only the remaining suffix.

- **`src/tide/speculate.py`** (pure stdlib at import): `off | prep | pre_exec`;
  speculation allowlist `{focus_window, scroll, set_window, open_app}` and denylist
  `{type, press, click, undo, ask, wait, done}`; confidence ≥0.85 + ≥2 stable-partial gating;
  `compute_inverse_action` / `classify_node_speculation`; `Speculator`, `UndoReceipt`,
  `PreparedPlan`, `SpeculatedNode`, `SpeculationSummary`; deterministic `MultiAppTransport`
  over `MultiAppWorld`. Dry-run `pre_exec` **downgrades to `prep`** (`dry_run_downgraded:true`,
  zero dispatch, zero rev delta). External same-key change is never clobbered
  (`skipped_external_change`); unrelated-key external change still allows safe undo. Cold
  `open_app` rollback refocuses the prior app and never quits (`exact_restore:false`).
- **`src/tide/live.py` / `voice.py`:** additive `NodeReceipt.speculated` (omitted false) and
  `TurnReceipt.speculation` (omitted `None`); executor pre-mapping cache + own-rev seeding;
  `LiveSession(speculate="off")` default, `undo_receipts`, `interrupt(reason)` rollback,
  `status().speculate`; CLI `--speculate`. Voice partial events carry `speculation` and
  truthful `dispatch`; speech-start barge-in and spoken `stop`/`cancel` roll back and attach
  rollback receipts to the cancelled receipt. Lazy exports added in `tide/__init__.py`.
- **Locked `bench/speculation/`:** `tasks.json` (`tb-speculation-v0.1`: 16 scenarios across
  exact_hit 4, prefix_hit 4, hypothesis_change 3, cancel_barge_in 2, safety_refusal 3);
  `run.py` (`--policies baseline,prep,pre_exec --latency-scale --tasks --out`); outputs
  `results.csv` (48 rows), `summary.csv` (3), `results.json`, `traces.jsonl` (48 lines;
  **190,189 bytes total**).
- **Demo / tests:** `examples/speculation_demo.py` (offline stdlib: paired TTFE, hypothesis
  undo, spoken stop + barge-in, safety pivot, dry-run default; optional `--synth-mac` real
  Drift ASR dry-run); `make speculation-demo`, `make bench-speculation`;
  `tests/test_speculate.py` **41 deterministic stdlib tests, 0 skips on stock `python3`**.
- **Docs:** `docs/PROTOCOL.md` §6.3 (`speculation`/`UndoReceipt`) and §8.3 (modes/allowlist/
  causes/undo/TTFE); `docs/V2_FULL_CONTROL.md` Sprint 5 speculation checked with caveats;
  `CURRENT.md` Round 6. **Sibling `../drift` was read-only and not modified** (its existing
  dirty tree was left untouched).

#### Observed run of record — `bench/speculation/out/` (`tb-speculation-v0.1`, 16 scenarios × 3 policies)

| policy | success | TTFE p50 / p90 / mean ms | commit→first-effect p50 ms | TTFE gain vs baseline (mean) | TTFE speedup | pre_exec hit rate | undo verified | destructive speculated | wrong side effects |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline (`off`) | **16/16 (100%)** | 220.315 / 284.383 / 234.680 | n/a | 0.000 | 1.0000× | 0.00% | 100.00% (0 receipts) | 0 | 0 |
| prep | **16/16 (100%)** | 220.549 / 286.341 / 234.530 | 20.271 | +0.150 | 1.0006× | 0.00% | 100.00% (0 receipts) | 0 | 0 |
| pre_exec | **16/16 (100%)** | **198.601 / 239.584 / 200.555** | **0.000** | **+34.125** | **1.1702×** | **64.29% (9/14)** | **100.00% (7/7)** | **0** | **0** |

All 16 scenarios pass under every policy (4/4 exact, 4/4 prefix, 3/3 hypothesis, 2/2 cancel,
3/3 safety). `pre_exec` recorded 7 undo receipts (3 hypothesis-change, 3 cancel rollbacks across
2 cancel scenarios because one cancels a two-node prefix, 1 `safety_guard` pivot), all verified
with exact restore; `commit_to_first_effect_p50_ms=0.000`; `ttfe_gain_ms=+34.125`;
`ttfe_speedup=1.1702×`; raw CSV/JSON/JSONL in `bench/speculation/out/` are the run of record
(wall timing varies run to run on a shared host). At `--latency-scale 0.1`, gains are only a few
ms and the test checks structural validity/zero-dispatch rather than the TTFE gain gate.

**Simulated vs real Mac honesty table (round 6):**

| coverage | actually exercised | observed |
|---|---|---|
| **simulated** locked benchmark (`MultiAppWorld` + `FakeSpeechBackend`, in-memory PCM tones) | `make bench-speculation` = 48 runs | baseline/prep/pre_exec **16/16 each**; pre_exec TTFE mean 200.555 vs 234.680 ms (**+34.125 ms, 1.1702×**), p50 198.601 vs 220.315, commit→first p50 0.000, hit rate 64.29% (9/14), undo verified 100% (7/7), destructive 0, wrong 0; `out/` 190,189 bytes |
| **simulated** deterministic tests | `tests/test_speculate.py` on stock `python3` | **41 tests, 0 failures/errors, 0 skips** (allowlist/inverse/dry-run/gates/prep hit-discard/prefix/excess/LIFO/external/safety/voice/CLI/benchmark/demo) |
| **simulated** offline demo | `make speculation-demo` | exit 0, `all_scenarios_ok:true`; paired TTFE pre_exec gain >0 for exact & prefix (e.g. +16.310 / +31.606 ms in the observed run), hypothesis undo exact hash restore, spoken stop + barge-in rollback, safety pivot 0 destructive, dry-run downgraded + 0 dispatch + rev delta 0 |
| **optional real Drift ASR, read-only dry-run** (Ghosthand venv, `TIDE_DRIFT_SOURCE=../drift`) | `examples/speculation_demo.py --synth-mac`: `say`+`afconvert` WAVs only under `/tmp/tide_spec_fixtures` → real `DriftSpeechBackend` rolling partials → dry-run `LiveSession(live=False, speculate="prep")` | exit 0, `mode:"dry-run"`, `live_input_sent:false`, transport calls **0**, rev 1→1; 7 rolling partial events / 7 speculation telemetry events; **prep_hits=1** ("scroll down 3"), **prep_discards=1** ("focus Notes and move it left"); `dispatched_now_total=0`; warmup 14.285 s (varies) |
| **NOT exercised / NOT claimed** | live microphone, live macOS `pre_exec` dispatch, learned streaming-intent model | mic permission remains not determined (never faked; `--mic` exits 1 honestly); no real speculative input was sent to macOS (round-4 `--live --safe-calc` only opened Calculator, not speculation); planner is existing L0 + validation, no learned streaming intent; no audio encoder or streaming audio output |

```bash
make bench-speculation
make speculation-demo
PYTHONPATH=src python3 -m unittest tests.test_speculate -v
PYTHONPATH=src python3 -m tide.live --replay examples/sample_transcript.jsonl --sim --speculate prep
TIDE_DRIFT_SOURCE=../drift PYTHONPATH=src:../drift "$HOME/Library/Application Support/Ghosthand/.venv/bin/python" examples/speculation_demo.py --synth-mac
```

### Round 5: real-Chromium parallel DAG harness, DOM observer feed & `tb-parallel-web-v0.1` — 2026-12-18

**What landed.** `src/tide/browser.py` (pure stdlib at import) + `src/tide/browser_worker.cjs`
(one warm headless Chromium; isolated `BrowserContext`/`Page` surfaces with per-surface promise
queues and concurrent NDJSON JSON-RPC) + `src/tide/browser_site.cjs` (zero-network hash/History
fixture with stable `data-tide-id` controls, secure password, disabled/destructive buttons, notes/
message/search/shop/settings/pricing/videos pages, optional 500-node fixture). `Ledger.apply()`
runs `execute_unlocked` (real CDP I/O) outside `_cond`, commits under `_cond`; `TideSim`/
`MultiAppWorld` paths unchanged. `DomObserver` feeds coalesced (~12 ms, no handler sleeps)
MutationObserver/navigation/input/focus/scroll pushes into `SnapshotTracker` → merged
`tide.state.v0` snapshot → `Ledger.ingest_snapshot(source="dom.<kind>", cause="external",
key=<surface>)`; own-action events are telemetry only and never bump an external key revision.
`BrowserWorld.goal_view()`/`surface_for()`/`execute_unlocked()`/`cold_snapshot()` complete the
duck-typed world; worker + Python enforce secure/disabled/destructive/raw-coordinate refusals
and no auto-Enter (`type` inserts literal text; submit is a separate `press`).

**Locked suite.** `bench/parallel_web/tasks.json` = `tb-parallel-web-v0.1`, 20 tasks:
dual_context 6, tri_context 5, quad_context 4, fanout_join 2, optional_branch 1,
safety_refusal 2; every task has a valid `tide.plan.v0` scripted reference `demo_dag`, and the
zero policy fails all 20. Runner mirrors `bench/parallel/run.py` + `--backend chromium|fake`,
fresh contexts per task via `reset()`, outputs `out/results.csv` (60 data rows),
`out/summary.csv` (3 rows), `out/results.json`, `out/traces.jsonl` (60 compact traces),
~0.8 MB total.

**Run of record — real headless Chromium (`PYTHONPATH=src python3 bench/parallel_web/run.py
--suite bench/parallel_web/tasks.json --out-dir bench/parallel_web/out --policies
scripted-dag,scripted-serial,zero --backend chromium`):**

| policy | success | ttfe p50/p90 ms | wall p50/p90 ms | wall total ms | wall speedup | ops/s | verified/total | wrong % | DOM events | revs |
|---|---|---|---|---|---|---|---|---|---|---|
| scripted-dag | **20/20 (100.0%)** | 16.6 / 27.0 | 83.9 / 125.8 | 1809.3 | **1.86×** | 122.7 | 219/222 | 0.00 | 391 | 220 |
| scripted-serial | **20/20 (100.0%)** | 21.7 / 27.9 | 162.6 / 241.7 | 3360.8 | 1.00× | 66.1 | 219/222 | 0.00 | 365 | 220 |
| zero | 0/20 (0.0%) | n/a | 0.1 / 0.2 | 2.9 | 0.00× | 0.0 | 0/0 | 0.00 | 0 | 0 |

- `wall_speedup` = measured `scripted-serial wall_total / policy wall_total` = 3360.8 / 1809.3 =
  **1.858×** (target ≥1.8–2.0 met in this run; mean task speedup 2.173, plan_valid 100%,
  inference p50 0.274 ms).  The 3 non-verified nodes are the optional missing-banner click and
  the two optional destructive nodes refused by `LedgerExecutor` (never dispatched);
  `wrong_action_pct = 0.0`.
- **500-node snapshot benchmark** (`python -m tide.browser --bench-snapshot --nodes 500 --iters
  20 --backend chromium`): 512 extracted elements; cold live-DOM extraction p50/p90/mean
  **148.602 / 193.286 / 158.784 ms** (`cold_eval_p50` 121.645 ms); warm cached merged
  `BrowserWorld.snapshot()` p50/p90/mean **0.008 / 0.013 / 0.009 ms** (target <2 ms met);
  `Ledger.delta(0)` p50 2.026 ms; `Ledger.snapshot()` deep-copy p50 12.848 ms on the loaded
  shared machine.
- **Honesty.** `scripted-dag` / `scripted-serial` are scripted harness references, **not model
  results**; no learned web-DAG planner has been evaluated on this suite.  Wall times on this
  shared Mac vary run to run under OS load (same suite/code ~1.1–2.05×; `out/` is the run of
  record at **1.858×**).  No sleeps are injected to inflate real-Chromium speedup; Fake transport
  delays (2–15 ms) are simulated and labeled.

**Real Chromium vs simulated honesty table (round 5)**

| coverage | actually exercised | observed |
|---|---|---|
| pure-stdlib `FakeBrowserTransport` | `tests/test_browser.py` (32 tests) + offline `examples/browser_parallel_demo.py` | 32/32 OK, 0 skips stock python3; demo `all_ok:true`, simulated wall speedup 2.37×, DOM feed rev 0→1 (`mutation:1`), cancel 5 cancelled/3 ok, stale refused with untouched surface ok, loop refused |
| real headless Chromium integration | `tests/test_browser_chromium.py` (8 tests) | 8/8 OK, 0 skips; real multi-context overlap, real DOM mutation/navigation → ledger, external stale refusal, cancel mid-DAG, loop guard, safety refusals, 500-node cold>warm, clean shutdown |
| real Chromium locked suite | `bench/parallel_web/out/` (60 raw rows / 3 summary rows / 60 trace lines) | **scripted-dag 20/20**, **1.858×** wall speedup, 391 DOM events, 220 revs; scripted-serial 20/20 (1.00×); zero 0/20 |
| real Chromium snapshot bench | CLI `--bench-snapshot --backend chromium` | cold p50 148.602 ms vs warm merged p50 0.008 ms; ledger delta p50 2.026 ms; 512 elements |
| **not exercised / not claimed** | live internet sites, authenticated Chrome profile, learned web-DAG planner on this suite, speculative execution during voice partials | none claimed; `scripted-dag` is a reference harness, not a model |

**Tests & docs.** New `tests/test_browser.py` (32, pure stdlib, 0 skips stock python3) and
`tests/test_browser_chromium.py` (8, real Chromium, 0 skips on this Mac) cover state validity,
DOM sources/dedupe/`wait_for`, parallel speedup, same-key serialization, dependency/optional/
failed-node behavior, expected-diff verifier, `CancelEpoch`, external-mutation `StaleState` with
zero dispatch while the untouched surface succeeds, `LOOP_ERROR` zero dispatch, safety refusals,
and clean child shutdown.  Full suite **334 tests** (stock python3: 15 pre-existing optional
skips; Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift`: 334 OK, 0 skipped — verified in M4).
Docs: `docs/PROTOCOL.md` §5.1/§8.2, `docs/V2_FULL_CONTROL.md` Sprint 2/3 checkboxes,
`bench/parallel_web/README.md`; `make browser-demo` / `make bench-parallel-web`.

```bash
PYTHONPATH=src python3 -m tide.browser --check
PYTHONPATH=src python3 -m tide.browser --bench-snapshot --nodes 500 --iters 20 --backend chromium
PYTHONPATH=src python3 -m unittest tests.test_browser tests.test_browser_chromium -v
PYTHONPATH=src python3 examples/browser_parallel_demo.py            # fake (simulated 15 ms)
PYTHONPATH=src python3 examples/browser_parallel_demo.py --chromium # real Chromium + snapshot bench
make bench-parallel-web
```

### TideBench-Web v0.1 — the harness sanity check

30 hash-routed Chromium tasks on one fixture site, `setContent`, zero network. The runner reads the state
snapshot from the live DOM and executes the task's `demo_plan`.

```bash
export TIDE_PLAYWRIGHT="$HOME/forgotten-sky-sanctuary/node_modules/playwright"
export TIDE_CHROMIUM="$HOME/Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell"
node bench/web/run.cjs                       # writes bench/web/out/traces.json
python3 bench/web/summarize.py               # scores with the task predicates
```

Current result: **30/30 tasks, 45/45 verified steps for the scripted demo_plan**; zero policy 0/30 — that only
proves the harness, protocol and verifier work end to end. **It is not a model result.**
The real baseline (prompt-only model / zero / heuristic) and the locked 30-task suite are next.

### First learned model: tide-gate-v0

A 97×23 linear softmax over instruction words + **state context tokens** (app, URL tail, focus,
last op, element ids/labels). Trained on D0's 80 train examples with numpy.

| metric | value |
|---|---|
| val examples (22) | **21/22 = 95.45%** |
| same model, **instruction only** (no state) | 10/22 = 45.45% |
| closed-loop val tasks (gate acts, state updates) | **14/14** |

This is a pipeline smoke-test on a tiny synthetic set — not a real benchmark claim.
The point: state context is what turns 45% into 95%. See `models/tide-gate-v0/MODEL_CARD.md`.

### First candidate gate on Chromium state: tide-gate-web-v0

Generates ~14 candidates per step from the live state (clicks, type text, Enter, scroll, ask, done),
then scores them with a 3.7 KB logistic model. Evaluated leave-one-task-out over the 30
TideBench-Web tasks (45 steps): **27/45 steps = 60.0%**, **16/30 tasks fully correct**;
max-word-overlap baseline 28.9%, first-candidate 15.6%. Candidate coverage 45/45.
Again: tiny template suite, not a real-world claim. See `models/tide-gate-web-v0/MODEL_CARD.md`.

**Prompt-only baseline (same 45 steps, same candidate labels):** Liquid d1-2B MLX 4-bit via the
Drift local choice API, no tools -> **26/45 = 57.8%**, 14/30 tasks fully correct
(`bench/web/out/d1-baseline.json`, `bench/web/baseline_d1.py`). The learned gate's LOO 60.0%
is only ~1 step ahead of this 2B zero-shot baseline. Next: stronger prompt, smaller candidates,
gate v1 features. See the d1 rows in the model card.

### Read-only macOS state (P2 seed)

`tide.mac` turns the frontmost app's accessibility tree into a `tide.state.v0` dict.
It only reads attributes. It never presses, types or posts an event.

```bash
PYTHONPATH=src ~/'Library/Application Support/Ghosthand/.venv/bin/python' -m tide.mac --check
PYTHONPATH=src ~/'Library/Application Support/Ghosthand/.venv/bin/python' -m tide.mac --out state.json
```

On this machine: Calculator gave 28 elements and the DSH Electron window 4 (Chromium AX is
disabled unless accessibility is on — exactly the coverage hole the plan expects). PyObjC
is in the Ghosthand venv; a stock python just reports "not trusted".

### Roadmap in one line each

- **P1 — the ruler:** TideBench-Web, 30 deterministic Chromium/Playwright tasks, one-command runner, published table.
- **P2 — real state:** `tide.mac.state()` — read-only accessibility snapshot → `tide.state.v0`; verified dispatch.
- **P3 — the data engine:** simulator + teacher + verifier → 10k+ verified examples (D0), published dataset.
- **P4 — the models:** `tide-gate` (candidate scorer) + `tide-plan` (1.5–4B planner, SFT, constrained JSON).
- **P5 — the flywheel:** DPO → GRPO with the verifier as reward; locked benchmark; public release.

## What makes it different

- **State-first, not pixel-first.** Drift proved a Mac voice controller can be 210 ms median on synthetic voices; RAMVISION proved the world-state ledger. Tide combines both and opens them.
- **Small trained models, not a prompt chain.** A gate, a planner and a verifier; each replaceable; all open weights.
- **A public ruler.** Nobody in this space quotes numbers measured the same way. TideBench fixes that: locked tasks, seeds, raw CSV, failures in the denominator, `p50/p90` end-of-speech → verified effect.
- **A verifier-based data flywheel.** This is the part that compounds.

## What comes from where (credit)

Drift (this project's local Mac baseline), Freefall (per-phase clocks, streaming), iCode Dive (journal/replay),
DeskDive (single-binary, MCP), LocalDive (one-token decisions), OpenSky (realtime duplex), RAMVISION (state ledger),
and your OpenJev decision-gate measurement (2500 → 200 ms).

## Licence

Apache-2.0 (see `LICENSE`). Datasets and weights will get their own cards when published.
