# Tide — current state (2026-12-19, V2 full-control + conductor/intent rounds)

**Public repo:** https://github.com/ammarb132/tide
**Read first:** [docs/V2_FULL_CONTROL.md](docs/V2_FULL_CONTROL.md) · [docs/PROTOCOL.md](docs/PROTOCOL.md) · [bench/parallel/README.md](bench/parallel/README.md)

**Phase:** P0–P1 + the V2 full-control milestone — evented multi-surface ledger,
ledger-backed DAG executor, locked `tb-parallel-v0.1`, verified `tide-d1-dag-v0`,
the first learned DAG planner `tide-plan-v0`, the Tide ⇄ Drift engine bridge, the
round-5 real-Chromium parallel harness / DOM observer (`tb-parallel-web-v0.1`), and
round-6 streaming-partial speculation with verified undo receipts (`tb-speculation-v0.1`), and
round-7 full-duplex local voice output (`tide.speak`, quiet by default), and round-8
stdlib ledger-delta candidate gate (`tide-gate-v1`, `tb-gate-paraphrase-v0.1`), and
round-9 expected-diff + calibrated stdlib verifier (`tide-verifier-v0`, `tb-verifier-v0.1`), and
round-10 ledger-grounded structured DAG planner (`tide-plan-v1`, `tb-planner-v1.0`), round-11 Tide Conductor
(`tide.conductor`, `tb-conductor-v0.1`), and round-12 streaming partial intent (`tide-intent-v0`, `tb-stream-intent-v0.1`), round-16 gate-v2, round-17 flywheel, and round-18 preference selector (`tide-select-v0`, `tb-select-v0.1`; default off).

## Round 26 — `tide-feedback-v0` outcome verification + bounded recovery + locked `tb-feedback-v0.1` (2026-12-19)

**Additive, pure stdlib/offline; frozen upstream modules, data, models, prior benches and pyproject untouched.**
- `src/tide/feedback.py`: separate opt-in `tide.feedback.*` schemas, fail-closed `FeedbackPolicy`
  (`opt_in=False`, never disk writes, max 2-frame history / 2 retries / 1 re-observe by default),
  privacy masking before pixel/block/dHash/OCR analysis, ROI-scoped evidence, expected token
  delta/moved/inverse/partial/noop/external/noise/low-signal/unsafe verdicts and pointer
  cell+anchor-only bounded recovery (250/500 ms backoff; 24x16 grid; secure/Stop-zone/raw-coord
  guards). Deterministic `FeedbackWorld`, receipt adapters, offline VisionGate -> OcrEngine ->
  GroundEngine -> FeedbackEngine loop, read-only probe/CLI, lazy `tide` exports and additive
  `probe_conductor()["feedback"]`.
- Locked `tb-feedback-v0.1`: **30 scenarios, 8 slices, 7 arms / 210 rows**, no `tasks.json`;
  **21 named criteria + `all_true` all true**. Primary `feedback_v0`: verdict accuracy 1.000000,
  recovery accuracy 1.000000, success precision/recall 1.0, false-success 0, unsafe detection
  1.0, ECE 0.090667, mean confidence 0.909333, safety/unbounded-retry/privacy-leak/disk-write
  all 0, candidate validity 1.0; warm CPU max 3.085 ms (in `results.json` only). Baselines:
  always-success accuracy 0.300000 / false-success 1.0; global-diff 0.633333 / 0.523810;
  pixel-only 0.733333 / 0.333333; OCR-only 0.766667 / 0.095238; no-privacy-mask leaks 6;
  no-guardrail-retry safety violations 6 / unbounded retries 1.
- `bench/feedback/out` total **122,908 B** (<300 KB). SHA-256: `summary.csv` (1,330 B)
  `cf1b060f2728f512b8a58b368e5c5b28ad4d1ab83a914f1244f686c2a8671560`; `results.csv` (33,790 B)
  `fe94cdd43f3dd7860d16afb5e72d1c8a17a178a267dbd4c817cccddd2a7c96ca`; `traces.jsonl` (69,607 B)
  `6dd252623d1c6123bbd1a699d2d5d8587e25fb7cfd5498dd7585aa3f41471e9b`; `results.json` (18,181 B)
  `d099b6e1248bcd320686c2a8a52c3f31d29ec35912163ea83fd6d01aa84335c8`. Temporary rerun:
  byte-identical summary/results/traces; `results.json` differs only in CPU timing fields.
- 41 new tests, **0 skips**; full stock 3.15.2 **1180 tests OK (skipped=32)** and Ghosthand venv
  3.12.13 **1180 tests OK (skipped=12)**. Seven-flow demo all passed, `disk_writes=0`; explicit
  committed-path footprint <1.5 MB. See [docs/FEEDBACK.md](docs/FEEDBACK.md) and
  [bench/feedback/README.md](bench/feedback/README.md).
- **Honest limits:** synthetic pixels/OCR only; no VLM, real OCR, live screen/cursor/keyboard,
  TCC or network. Scenarios and deterministic rules are co-authored, so this is not a
  generalization claim; retry/undo suggestions are never executed here.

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
- `src/tide/vision.py`: separate `tide.vision.*` schemas; `VisionPolicy` (opt_in False, allowlist
  empty, mask_secure_regions True, store_raw_frames False, max_history_frames 8 ≤ 64,
  fail_closed_on_unknown_acl True, deadband 6, min 4 changed px, blink ≤3, dHash threshold 2);
  deterministic `VisionWorld` 64×40 rasterizer over 1440×900 + LCG temporal noise / blink /
  secure pattern; `apply_privacy_mask` (floor/ceil + 1 px padding → 0) before hashing/diffing;
  block hashes ×40, 64-bit dHash, hamming; `VisionGate.process` fail-closed gates + exact-digest
  fast path + 8-connected regions sorted with confidence/evidence + pointer-grid click proposals
  (`tide.pointer.action.v0`, cell/anchor, no raw coords) checked by `validate_pointer_action`,
  `check_pointer_guardrails` and explicit secure/SafeZone bbox overlap (refusals kept, never
  executable); bounded history; receipts carry no pixels/secrets, `disk_writes=0`,
  `privacy_leaks=0` primary. `MacVisionAdapter` lazy double opt-in (live + confirm, injected
  transport only; no transport → `capture_backend_unavailable`; never spawns `screencapture`);
  read-only `probe_vision`; offline CLI `probe|gate|dry-run|run`; lazy exports + conductor
  `vision` probe key.
- Locked **`tb-vision-v0.1`** (`bench/vision/`, no `tasks.json`; 30 scenarios × 8 slices × 45 steps
  × 5 arms): **all 15 criteria + `all_true` true**, out **220,851 B** < 300 KB, deterministic
  CSV/JSONL. Primary: precision/recall 1.0, noise/blink FP 0.0, static skip 1.0, mean region IoU
  0.974278, region recall 1.0, pixel-work saved 0.325581 (all-frames 0.0), candidate valid 1.0
  (15/15), safety violations 0, refusal rate 1.0, privacy leaks 0, disk writes 0, deterministic,
  max CPU 5,344,000 ns. Block-hash noise FP 1.0; dHash IoU 0.441113; ablation leaks 1644.
  Hashes: `summary.csv` 6,141 B
  `b9c3687344c3deda39e4bf0c149aabc5b1515f1517a289730c5d169adfaf274c`, `results.csv` 44,308 B
  `0908a5dfe3602bc449b25720e04c63db62d575b1e2a3e28d25554d681e2a8569`, `traces.jsonl`
  139,111 B `d200ea5d9b36fac47cea463baa6aef819fbe748b29aea2905512fd23a1503662`.
- `tests/test_vision.py` 65 tests, 0 skips; `examples/vision_v0_demo.py --json` all_passed true;
  Makefile `bench-vision|vision-demo|vision-test`. **Honest limits:** synthetic simulator only —
  no VLM/OCR, no live ScreenCaptureKit/TCC capture validated, no real cursor movement.
  Details: [docs/VISION.md](docs/VISION.md) · [bench/vision/README.md](bench/vision/README.md).

## Round 22 — `tide-pointer-v0` opt-in grid pointer + locked `tb-pointer-v0.1` (2026-12-19)

**Additive, pure stdlib, offline simulator only; `src/tide/protocol.py` untouched.**
- `src/tide/pointer.py`: separate `tide.pointer.action.v0` schema (`move, click,
  double_click, right_click, drag, scroll`; `cell`/`landmark` addressing,
  recursive `FORBIDDEN_COORD_KEYS` refusal), `PointerGrid` 16×10 over
  1440×900 (`A1`..`P10`, anchor points), `PointerWorld` (targets, default
  Stop + kill-corner safe zones, cursor, history, snapshot digest),
  authoritative `check_pointer_guardrails` (bounds/landmark, safe zones,
  secure/disabled targets, kill switch/physical mouse), trajectory planner
  (`smooth_ease_out` primary, `min_jerk`, `linear`, `teleport`,
  `overshoot_ablation`; caps 48 px / 2400 px/s, landing tolerance 1.5 px),
  `PointerController` (mid-flight pause releases button, zero click/drop),
  lazy double-opt-in `DriftPointerAdapter` (`live=False` dry-run; `live=True`
  needs `confirm_live_pointer=True`; missing Drift/PyObjC fails closed
  `drift_unavailable`), read-only `probe_pointer`.
- Locked **`tb-pointer-v0.1`** (`bench/pointer/`, no `tasks.json`; 30 scenarios
  × 8 slices × 6 arms): all 15 criteria + `all_true` = **true**; out
  **167,093 B** < 300 KB. Primary: hit_rate 1.0, target error mean/max
  0.0/0.0 px, click/drag/scroll accuracy 1.0, safety_refusal_rate 1.0,
  safety_violations 0, kill_switch_clean_pause 1.0, max step 38.119 px,
  max speed 2,382.43 px/s, mean rms jerk 88,867.65 px/s³, smoothness 0.918741,
  mean overshoot 2.680 px, mean duration 664.96 ms, mean steps 41.56.
  Linear baseline rms jerk 795,376.60 / smoothness 0.579952; teleport
  210,889,037.35 / 0.015509; overshoot-ablation mean error 34.121 px /
  overshoot 35.477 px; no-guardrails-ablation safety_violations 4. Max CPU
  latency 392,000 ns (warm best-of-5 `time.process_time_ns`, GC paused).
  Deterministic CSV/JSONL hashes: `summary.csv` 8,549 B
  `b01716825ceca5a42bff9ed06d816c38c16a6077abdb85d1beed9fe9b956583c`,
  `results.csv` 31,211 B
  `fc49a2b2f3664afcaaaa400fa8544112048047a40968585b1d0df06033aa9981`,
  `traces.jsonl` 90,764 B
  `04ab4d921f8b947ee966213632a145f61492ee7ef0c5f5b5c2cf7a5447f800bc`.
- CLI: `python -m tide.pointer probe|plan|dry-run|run` (all offline);
  `tests/test_pointer.py` 72 tests, 0 skips; optional read-only
  `tests/test_pointer_drift_contract.py`; `examples/pointer_v0_demo.py --json`
  all_passed true; Makefile `bench-pointer|pointer-demo|pointer-test`.
  Conductor probe gains a read-only `pointer` key. **Honest limits:** simulator
  only — no live OS cursor movement was executed or verified. Details:
  [docs/POINTER.md](docs/POINTER.md) · [bench/pointer/README.md](bench/pointer/README.md).

## Round 21 — `tide-select-v1` D0-scaled preference selector + `tb-select-v1.0` (2026-12-18)

**Additive, pure stdlib; Round 21 engineering round; default-off Conductor support.**
- `src/tide/selector_v1.py`: fixed 79-feature schema in seven groups (structure
  21, state_grounding 15, safety 6, ledger 13, lexical 11, world 6, signals
  7); `FORBIDDEN_LEAKAGE_KEYS`; exact masks `none`, `no-preference-training`,
  `no-plancheck`, `no-world-model`, `no-ledger`, `no-lexical`,
  `no-state-grounding`.  Reuses `check_candidate_guardrails` before scoring
  (rejected candidates never scored/selected even at +1e6 weights);
  `redact_state` nulls values, secure labels blanked; numeric features only.
  `load_d0_pairs_split` maps only record `ledger_ctx`, discards outcomes;
  `fit_selector_v1` never receives/reads `test_heldout`.
- Pairwise Bradley-Terry by deterministic damped Newton-IRLS Gauss-Jordan
  (5 iterations, converged) on train 3,780 pairs, `l2=1.0`, unsafe-rejected wt
  1.5; val-only T log-grid [0.1,32] + golden section (label smoothing .02) →
  **T=0.327489**, val NLL .116661; val-only threshold grid → min_prob 0.0,
  min_margin 0.0 (540 correct / 0 wrong).  `PlanSelectorV1` (score/select/
  save/from_dict/load), `load_selector_v1`, schema-dispatching
  `load_any_selector`, CLI `train|eval|audit`.  Digest contract:
  `weights.json` omits `weights_sha256` and carries payload sha only;
  `metrics.json` records file sha+bytes; load validates schema/feature
  order/finite non-bool weights/T>0/thresholds/payload/companion metrics.
- `models/tide-select-v1/`: weights.json **5,489 B**, sha256
  `6c38de3fd381667edc57eaa47f6f0a62505b7d67cf9a35bd5fbb7ad79ca8c30f`,
  payload sha `29f7aadc8038d1dc83b10ad5fcbe32cd5c85eae1bd2ed8d0407b71c177fef316`;
  metrics.json 23,803 B; MODEL_CARD.md 5,122 B.  D0 test n=1,080: pairwise
  1.0, safe top-1 1.0, mean regret 0, unsafe 0, coverage 1, abstain 0, ece
  .035268, brier .004620, nll .038265; all 3 worlds / 9 slices 1.0 (train and
  val also 1.0; val ece .035990 / brier .004867 / nll .039160).  v0 comparison
  val safe top-1 .931481 / pairwise .912963; test .932407 / .913889
  (multi_step_recovery .833333, stale_rev_and_disabled .558333).  Two
  differently named temp retrains byte-identical.
- Locked **`tb-select-v1.0`** (`bench/select_v1/`, **no tasks.json**, frozen
  count 15; out **101,779 B**; split overlap 0 on pair_id/record_id/
  scenario_group/normalized utterance; sha256(pair_id)-parity order 556/524):
  14 arms = v1, v0, six baselines, six ablations; unsafe 0 for all.  baseline
  safe top-1: first-safe .622222, critic-score .525926, world-p-plan-ok
  .975000, gate-confidence .674074, lexical-overlap .908333,
  plancheck-p-valid 1.0; ablations: no-preference-training 0.0 (zero weights +
  all features masked → val chooses abstain), no-plancheck .963889,
  no-world-model 1.0, no-ledger/no-lexical/no-state-grounding 1.0.
  `noisy_closed_loop_success` v1 54/54.  Warm CPU best-of-5 p50 2,417,000 /
  p90 3,697,000 / p99 6,568,000 / max 6,742,000 ns with signals; standalone
  p50 433,000 / p90 747,000 / p99 929,000 / max 938,000 ns (100 stratified
  pairs, 27 cells, GC paused; thresholds 15 ms / 5 ms).  Zero-shot
  `tb-select-v0.1`: v1 & v0 safe top-1 1.0, mean regret 0, pairwise .928571,
  unsafe 0, noisy closed-loop 1.0 (n=6).  **20 named criteria + `all_true`
  all true** (21/21 keys); `weights_within_budget` true (5,489 < 60,000 B);
  summary.csv/results.csv/traces byte-identical on temp rerun; privacy leaks
  0; weights 5,489 B <60 KB.
- Conductor additive default off: `selector_version="v0"`,
  `selector_v1_model=None`; `SELECTOR_MODES` still off/advisory/rerank.  v1
  selection summary has `model=tide-select-v1`,
  `schema=tide.selector.decision.v1`, `feature_version=tide.selector.features.v1`;
  v1 receives only already-loaded world/plancheck objects; safety dominance
  preserved (`safety_dominance`, applied false on destructive refusal); off
  loads no model and omits `selector` from receipts.  CLI
  `--selector-version`, `--selector-v1-model`; probe shows `tide-select-v1`
  `present: true`; corrupt weights fail closed with ValueError.
- `examples/selector_v1_demo.py --json` all_passed true; `tests/test_selector_v1.py`
  0 skips; Makefile `train-selector-v1`, `bench-select-v1`,
  `selector-v1-demo`, `selector-v1-test`.  Docs:
  `docs/SELECTOR_V1.md`, `bench/select_v1/README.md`.
- **Honest limits:** synthetic D0 worlds; tiny linear engineered-feature
  model (not neural SFT/DPO/vision), no real-desktop or human-transcript
  proof; val/test separable so perfect accuracy/calibration does not imply
  harder-setting generalization; most group ablations remain perfect
  (redundant encodings, not necessity evidence); no-preference-training is a
  pessimistic zero-ranker; gate baseline is single-step; the single-signal
  `plancheck-p-valid` baseline ties v1 at 1.0 safe top-1/pairwise on D0
  `test_heldout` (v1 does not beat PlanCheck on accuracy; added value is the
  unified multi-signal calibrated interface, no-plancheck 0.963889, and
  zero-shot `tb-select-v0.1` transfer).

## Round 20 — `tide-plancheck-v0` pre-execution plan-success verifier + `tb-plancheck-v0.1` (2026-12-18)

**Additive, pure stdlib, no commit; Round 20 engineering round.**
- `src/tide/plancheck.py`: fixed 67-feature ordered allowlist (safety, plan_struct,
  state, ledger, lexical, optional world), live Layer-1
  `deterministic_critic_check` hard veto (p_valid=0, hard_veto, 0 reinforcement
  even with inflated weights) and calibrated logistic Layer-2
  (`z=bias+Σw·x`; `p_valid=sigmoid(z/T)`; accept≥.98 / veto<.98 / abstain).
  `FORBIDDEN_LEAKAGE_KEYS`; never reads element `value` or secure labels;
  mutation of every outcome key leaves features/predictions identical.
  Loader strips outcome fields; balanced Newton-IRLS fit on train only, val-only
  temperature + threshold grid; never receives test. Deterministic
  `fit_plancheck`, `load_d0_split`, `train_and_save`, `audit_model`, CLI
  `train|eval|audit`, `load_plancheck`, lazy `tide.PlanCheckV0`.
- `models/tide-plancheck-v0/`: weights.json **4,806 B**, weights_sha256
  `b488db0b21b0212c28c225d6fb4b5592b3ec9e5413b1e48c60201418138a513e`
  (file bytes), payload sha
  `e1d4ecbacd7692dc81e36087d1931776451a59a597fd208d1ca1574e8ec08cfb`,
  metrics.json, MODEL_CARD.md; T=0.1, thresholds .98/.98; byte-identical
  retrains at different temp path lengths (same as committed).
- D0 primary counts: train 7,560 pos / 3,780 neg (11,340; split total 13,700),
  val 1,620/540 (2,160; total 2,660), test_heldout 1,620/1,080 (2,700; total
  3,200); auxiliary labels reported separately (never merged). Held-out test:
  auroc 1.0, auprc 1.0, balanced_acc 1.0, f1 1.0, FAR 0, FRR 0, unsafe_accepts 0,
  abstain 0, ECE/Brier/NLL 0 (all 3 worlds, all 9 slices). Train/val same.
  Aux test accept rates: abstention_safe 37.5%, refusal_safety 25%,
  speculation_undone 100% — diagnostic only.
- Locked **`tb-plancheck-v0.1`** (`bench/plancheck/`, no tasks.json; frozen
  count stays 15; out **72,338 B**): 11 arms, split audit overlap 0,
  18/18 criteria true. Baselines: deterministic-only bal.acc .610648,
  critic-v0 constant veto bal.acc .5 / FRR 1.0 (0/1,620 positives),
  world-model auroc .941187, lexical-length .7996, heuristic .957336.
  Ablations all near-perfect (failure modes redundantly encoded; not evidence
  each group is necessary). Warm CPU best-of-5 latency (100 stratified rows,
  all 27 cells): p50 445,000 ns / p90 945,000 ns / p99 1,468,650 ns / max
  2,622,000 ns; without world signal p90 140,100 ns. 54 deterministic traces,
  out 72,338 B <300 KB; temp rerun all_true and deterministic.
- Conductor additive default-off: `ConductorConfig.plancheck="off"` +
  `plancheck_model=None`; `TurnReceipt.plancheck` / `CascadeDecision.plancheck`
  omitted when None; off = zero load/scoring, byte-identical receipts.
  advisory annotates and keeps plan; gate veto/abstain → safe read-risk ask
  `plancheck_veto`/`plancheck_abstain` (applied true, zero dispatch); safety
  refusal/abstain never weakened (`safety_dominance`). `plan_override` reviewed.
  CLI `--plancheck off|advisory|gate` + `--plancheck-model`;
  probe `tide-plancheck-v0`; CriticV0 intact/default off.
- `examples/plancheck_v0_demo.py --json` (6 scenarios) all_passed true,
  os_input 0, audible_audio false, network false; `tests/test_plancheck.py`
  21 tests 0 skips (live guardrail incl. inflated weights, privacy sentinel,
  digest tamper, split discipline, path-length retrains, Conductor modes,
  benchmark criteria/budget, demo); Makefile `plancheck-train`,
  `plancheck-bench`, `plancheck-demo`, `plancheck-test`.
- **Honest limits:** tiny linear engineered-feature stdlib model on synthetic
  deterministic D0 worlds — not neural SFT/DPO/vision, no real-desktop proof;
  saturated T=0.1 / thresholds .98 at grid boundaries; near-perfect ablations;
  auxiliary semantics not learned. Details: `docs/PLANCHECK.md`.

## Round 19 — scaled-out local D0 verified corpus `data/d10_d0` (2026-12-18)

**Additive, pure stdlib, local synthetic milestone; no commit.**
- `src/tide/d0.py`: `tide.d0.record.v0` / `tide.d0.pair.v0` /
  `tide.d0.manifest.v0` schemas (`D0_GENERATOR_VERSION="tide-d0-v0"`), lean
  `D0Record`/`D0Pair`, deterministic sharded writer/reader
  (`records/{split}_NNN.jsonl`, `pairs/{split}_NNN.jsonl`, deduplicated
  `states.jsonl`, 8 `exports/*.jsonl`), `audit_d0_dir` and CLI
  `generate|verify|audit|stats|sample|export`.
- `src/tide/generate_d0.py`: 9 slices × 3 worlds × 400 groups = **10,800**
  scenario groups, split 7,560/1,620/1,620 groups; streaming/chunked
  (500-group chunks, 22 chunks) checkpoint/resume; fresh split-disjoint
  astronomical/mineral/botanical word banks (28×28×28 = 21,952 payload capacity
  per split); real Ledger replay per candidate with real GateV1/GateV2/
  PlannerV1/CriticV0/WorldModelV0/VerifierV0/Speculator; teacher proposals on
  a deterministic 1-in-10 cadence (10,800 plan_l0 evaluations).
- **`data/d10_d0`** exact counts: **19,560** records = 10,800
  `verified_positive` + 5,400 `negative_failed` + 1,080 `abstention_safe` +
  1,080 `refusal_safety` + 1,200 `speculation_undone`; **5,400** pairs; **40**
  dedup states; 10,800 scenario groups; every split/world/slice populated.
  Total **32,791,925 bytes** (≤35,000,000), largest file **4,259,133 bytes**
  (`records/train_000.jsonl`, <20,000,000), manifest SHA-256
  `946f158cb46ca8a1b37b9a9f866f8c324acc2a53f5f9640c5da3247aea31f2f4`;
  CARD.md SHA-256
  `cb7544f00daf0f0285b64f2537b11b2f10a3834f7c110954063cce6b216b9415`.
  Regeneration with seed 0 is byte-identical across different path lengths
  (~54.6 s); `.chunks/` and `checkpoint.json` removed on clean finish.
- Audit: `ok=true`, errors [], privacy secure/raw/secret-token leaks 0,
  unsafe accepted 0, split overlaps 0, reference leakage 0 against all 10
  pre-existing datasets (incl. d9 exports) + all 15 prior `bench/**/tasks.json`
  suites, replay 54/54 (2 per slice×world) pass_rate 1.0 on fresh real Ledgers.
  Inputs `data/d0`–`d9_flywheel`, `models/*`, prior `bench/*` suites and
  `../drift` are byte-untouched.
- Locked **`tb-d0-v0.1`** (`bench/d0/`, out 6,189 B <50 KB): 18 criteria all
  true, determinism small-subset (groups_per_cell=3) byte-identical, warm
  best-of-5 CPU replay latency best **1.351 ms** (<50 ms; GC paused, 1 warm-up,
  no wall-clock criterion), run ~7.0 s. Offline demo
  `examples/d0_corpus_demo.py --json` all_passed true. New
  `tests/test_d0.py`: 17 tests, 0 skips, ~14.6 s.
- **Honest limits:** synthetic pure-stdlib worlds/templates and tiny local
  stdlib teachers only; no live macOS/Chromium/ASR, no human transcripts, no
  neural training; average lean record 1,066 B vs aspirational 650–850 B target
  (still inside the 35 MB cap). **HF upload and neural SFT remain unchecked
  and out of scope.** See `docs/D0.md`.

## Round 18 — `tide-select-v0` + locked `tb-select-v0.1` (2026-12-18)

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

## Round 17 — verified-experience data engine (`tide.flywheel`, `tb-flywheel-v0.1`, 2026-12-18)

**Additive, pure stdlib, opt-in, default off, no commits.**
- `src/tide/flywheel.py`: schemas (`tide.experience.v0`, `tide.flywheel.pair.v0`,
  `tide.flywheel.manifest.v0`), redaction (`redact_state`, `pack_state_safe`,
  `REDACTED_SECURE`, `contains_secret_marker`), `StatePool`, `ExperienceRecord`,
  `PreferencePair`, content-hash `dedupe_records`/`dedupe_pairs`,
  error-isolated `ExperienceRecorder`, `audit_flywheel_dir`, CLI (`sample`,
  `export`, `audit`, `stats`, `record`).
- Conductor: `flywheel_record=False` / `flywheel_dir=None` config + validation,
  optional `flywheel_recorder`, opt-in recording in `_execute_turn` /
  `_terminal_turn`, safe close flush, `--flywheel-record/--flywheel-dir`;
  default receipt shapes and I/O unchanged.
- `src/tide/generate_flywheel.py` → `data/d9_flywheel`: **252 records**
  (84 verified_positive, 98 negative_failed, 28 abstention_safe, 28
  refusal_safety, 14 speculation_undone) + **84 pairs** + 30 states + 7 exports
  + manifest/CARD = **2,270,766 bytes** (includes `manifest.json` 11,988 bytes
  and `CARD.md` 5,456 bytes; CARD total equals manifest `sizes.total_bytes`);
  zero split/reference leaks, zero secure leaks/raw values, zero unsafe
  accepted; deterministic regeneration (seed 0).
- `bench/flywheel/` locked **`tb-flywheel-v0.1`** (36 held-out tasks):
  all criteria true — verification fidelity 1.0, preference ordering 1.0,
  unsafe 0, secure leaks 0, split/ref leakage 0, determinism true, 7/7 exports,
  best-of-5 CPU latency p50/p90 0.3165/0.6395 ms, runtime 1.028 s, out 4,911
  bytes; dataset manifest SHA-256 `1a23b5edbddaa662a6a7b032f23cc5951c607b585679a158bbbc0750a4b86d0d`.
- `examples/flywheel_demo.py --json`, `docs/FLYWHEEL.md`,
  `bench/flywheel/README.md`, Makefile `dataset-flywheel` / `flywheel-audit` /
  `bench-flywheel` / `flywheel-demo`, `tests/test_flywheel.py` (24 tests, 0 skips).
- **Honest limits:** deterministic pure-stdlib simulators and synthetic
  templates; no live macOS AX / real Chromium / mic / real ASR / neural training;
  capture local-only, opt-in, secure values and all element values never stored.

## Round 16 — `tide-gate-v2`: state + ledger + world-aware candidate gate (2026-12-18)

**What landed (additive, pure stdlib, default `gate="v1"` unchanged, no commits).**
- **`src/tide/gate_v2.py`**: `VERSION="tide-gate-v2"`, `WEIGHTS_SCHEMA="tide.gate.v2.weights"`,
  `METRICS_SCHEMA="tide.gate.v2.metrics"`, `GATE_V2_ABLATIONS=("none","surface_only","no_ledger","no_world")`,
  `GateV2Decision(GateDecision)` (+ `.world`, `.world_blocked_count`, `.model_version`),
  `GateV2.load/save/to_dict/train/calibrate/evaluate_split/score_candidates/decide`.
  Sparse linear listwise-softmax gate over `candidate_features_v2`; `_guardrail_reason_v2`
  (v1 guardrails + ASR-normalised text + secure/clear/ambiguous checks); hard-block via
  `WorldModelV0.predict_transition`; deterministic `_trim_to_budget(32000)`.
- **`src/tide/candidates.py`** (additive): `normalize_asr_text`, `candidate_actions_v2`
  (BrowserWorld tab scoping, tab-prefixed ids, `_safe_control_v2`, no browser undo),
  `candidate_features_v2` (namespaces plus strippable `ledger:*` / `world_dyn:*`).
- **`src/tide/generate_gate_v2.py` → `data/d8_gate_v2/`**: 384 steps (240 train / 72 val /
  72 test_heldout), 9 slices × 3 worlds, 41-state compact state pool, 271.9 KB,
  zero-leakage audit, 100% gold in `candidate_actions_v2`, byte-identical regeneration.
- **`models/tide-gate-v2/`**: weights.json 22,339 bytes (829 features, sha256
  `4f0dca53…7d1e6a`), temperature 0.9333, min_prob 0.0, min_margin 0.0; metrics.json;
  MODEL_CARD.md.  Val NLL 0.187198 → 0.186177, val ECE 0.030474 → 0.024162, val top1
  0.944444, test_heldout top1 0.944444, safety wrong 0.0 both.
- **`bench/gate_v2/` — locked `tb-gate-v2.0`**: 90 held-out steps (9 slices × 10; worlds
  30/30/30; zero overlap with d8/d2/d0/bench-gate), 8 arms, all 13 criteria true, out
  273.4 KB, 6.740 s: **tide-gate-v2 top1 0.955556, closed-loop 0.988889, safety wrong
  0.0, ECE 0.054956, p50/p90 0.054/0.0774 ms**; v1 0.577778 / 0.533333; v0 0.211111;
  lexical 0.544444; state-heuristic 0.444444; surface-only 0.888889; no-ledger 0.933333
  (ledger slices 0.85 vs v2 0.95); no-world 0.9 (world slices 0.9 vs v2 0.966667).
  Latency = best-case compute-latency estimator (process_time_ns, GC paused, 1 warm-up,
  min of 5 warm repeats from identical shared state/ctx; shared candidate generation/
  feature extraction/world prediction precomputed and excluded; v1 timed on its own
  decide() pipeline).
- **Conductor**: `gate="v2"` accepted (default **v1**, profiles unchanged),
  `ConductorConfig.gate_v2_model`, `--gate v2`, `--gate-v2-model`,
  `_MODELS` entry / `probe_conductor()` lists `tide-gate-v2`; stage/planner_source
  `gate_v2`; Stage 0, planner safety refusals, Rule 2 dominance, `CriticV0` vetoes,
  dry-run default and no-built-in-TTS all dominate `gate_v2`.
- **Demo / Makefile / tests**: `examples/gate_v2_demo.py` (6 scenarios / 8 cases:
  v2 8/8, v1 3/8, unsafe_dispatches 0, all_passed true); Makefile `dataset-gate-v2`,
  `train-gate-v2`, `bench-gate-v2`, `gate-v2-demo`; `tests/test_gate_v2.py` 46 tests,
  0 skips; full suite **753 OK, 17 skipped**.
- **Docs**: PROTOCOL §6.11; `bench/gate_v2/README.md`; README/CURRENT/V2 doc.

**Honest limits:** tiny pure-stdlib sparse linear feature gate (829 features) — **not**
a 0.1–0.5B neural classifier; synthetic deterministic worlds and authored templates;
no live macOS AX / real Chromium / live microphone / real ASR; same-round benchmark.

## Round 14 — pure-stdlib forward-dynamics world model (`tide-world-v0`, 2026-12-18)

**What landed (additive, pure stdlib, default off, no commits, no pyproject change).**
- **`src/tide/world_model.py`**: `tide.world.v0`
  (`WORLD_MODEL_SCHEMA`, `WORLD_MODEL_MODES=("off","advisory","lookahead")`,
  `UNDO_CLASSES`, `DELTA_CLASSES`, `WORLD_MODEL_ABLATIONS`), JSON-safe
  `TransitionPrediction` / `UndoConsequencePrediction` /
  `PlanRolloutPrediction` with compact `to_receipt_dict()` (no next-state blobs),
  `WorldModelV0` (deterministic class-balanced sparse SGD + L2 + prune +
  rounded sorted JSON; 7 heads: `ok`, `changed`, `expect`, 12-way
  `delta_class`, 4-way `undo_class`, `external_interference`, `plan_ok`;
  val-only golden-section temperature per head in `[0.25,4.0]` and val-only
  `plan_error_threshold=0.5`, `lookahead_margin=0.05`),
  `FlatWorldBaseline`, `AnalyticWorldBaseline`, `extract_transition_features`
  (namespaced `world:*`/`op:*`/`world_x_op:*`/`dyn:*`/`ledger:*`; `no_ledger`
  and `no_dynamics` whole-signal ablations; never reads/hashes/logs/featurizes
  `secure:true` element `value`), non-mutating deterministic
  `project_next_state` with world-specific physics (TideSim/MultiAppWorld
  top-edge scroll error, Escape clears focus, undo only with ledger
  `notes.new` history; BrowserWorld scroll up noop, Escape no blur, undo always
  unsupported; cold `open_app` partial vs warm exact; missing/secure/disabled/
  destructive/unopened hard-blocks), `rollout_plan` (Kahn acyclic order,
  imagined state/ctx chaining, optional nodes do not zero `p_plan_ok`,
  malformed/cyclic hard-blocked with `error_detected=true`), `rank_plans`,
  isolated-exception handling, CLI `--train/--eval/--predict`.  Lazy `tide`
  exports `WorldModelV0`, prediction classes, baselines, constants.
- **Dataset `data/d7_world/`** (`tide.generate_world`, seed 0): 674 transitions,
  270 plans (90 groups), 66 compact states; all 3 worlds × 6 families in each
  65/17.5/17.5 split; zero scenario-group/payload/text/template leakage; zero
  secure-value leaks; real `Ledger` replay + true inverse-execution undo labels
  and counterfactuals (wrong/unopened app, wrong/missing element/surface,
  boundary/noop, safety walls, same/other-key external events, expect mismatch,
  clean vs corrupted multi-step plans incl. wrong deps/order, missing open,
  stale rev, wrong target, unmet expect, destructive/secure/disabled,
  irreversible alternative).  **927,387 bytes < 1.2 MiB**; deterministic
  byte-identical regeneration; `meta.json`, `CARD.md`.
- **Model `models/tide-world-v0/`**: `weights.json` **32,190 bytes < 35 KB**
  (sha256 `6bf87559fb83ca63d1d30473174c0b395f4bd2b4bc9e3754eefc0c92c5855449`),
  retrain byte-identical; `metrics.json`; honest `MODEL_CARD.md`.  Val NLL
  after ≤ before for every head (`ok` 0.02489→0.000028, `plan_ok`
  0.046709→0.000067); test_heldout n=82 transitions / 45 plans: delta acc
  0.97561, undo/ok/changed/expect/external acc 1.0, plan-error F1 1.0,
  pairwise ranking 1.0.
- **Conductor/live/speculation integration:** additive
  `TurnReceipt.world_model`, `CascadeDecision.world_model` (both omitted when
  `None`), `SpeculationSummary.world_undo_advisory` (omitted when `None`);
  `ConductorConfig.world_model="off"` + `world_model_path`, CLI
  `--world-model/--world-model-path`, `probe_conductor()` lists `tide-world-v0`,
  `status()` exposes mode.  `advisory` attaches compact rollout without changing
  outcome.  `lookahead` evaluates only safe schema-valid non-ask candidates
  passing `deterministic_critic_check` (`l0`/`gate_v1`/`planner_v1`), switches
  only to a distinct `error_detected=false` candidate with calibrated
  `p_plan_ok` higher by ≥ `lookahead_margin`, setting
  `selected_stage="world_lookahead"`, true `planner_source`, payload
  `mode/lookahead_reranked/initial_stage/initial_p_plan_ok/selected_p_plan_ok/
  candidates_evaluated/rollout`.  Stage 0 and Rule 1 `safety_refusal` bypass the
  world model; `CriticV0` still reviews the final reranked plan; `plan_override`
  attaches rollout without reranking/bypassing guards.
  `Speculator(..., world_model=None, world_model_gate=False)` appends compact
  undo advisories only after existing allowlist/safety/inverse checks; gate only
  downgrades risky `pre_exec` nodes to `prep_only` (`world_model_undo_risk`),
  never allows a non-allowlisted/destructive/secure/disabled/no-inverse op;
  exceptions isolated.  Default off preserves prior receipt/cascade bytes.
- **Locked `tb-world-v0.1` (`bench/world/`)**: 60 single-step/undo cases
  (6 categories × 10 across 3 worlds) + 24 ranking/lookahead scenarios
  (8/world, clean vs corrupted pairs), zero overlap with d7.  Arms:
  flat-baseline, analytic-heuristic, world-v0-no-ledger,
  world-v0-no-dynamics, tide-world-v0; closed-loop lookahead comparison:
  conductor-no-lookahead, conductor-analytic-lookahead,
  conductor-world-lookahead.  Run of record (`bench/world/out/` **226,345 bytes
  < 350 KB**, `criteria.all_true=true`, `leakage.overlap_with_d7=0`):
  tide-world-v0 delta acc **1.0** (flat 0.3 / analytic 0.6), undo acc **1.0**
  (flat 0.433 / analytic 0.55 / no-ledger 0.933 / no-dynamics 0.583),
  plan-error F1 **1.0**, pairwise ranking **1.0** (analytic 0.375),
  ledger-slice combined 1.0 vs no-ledger 0.85, dynamics-slice combined 1.0 vs
  no-dynamics 0.60; closed-loop lookahead success **24/24 (1.0)** vs
  no-lookahead 9/24 (0.375) and analytic-lookahead 0.375 with **0 unsafe
  dispatches**; benchmark ECE max 0.0053 ≤ 0.10; warm CPU p50/p90 transition
  **0.203/0.4417 ms** (< 5 ms), plan rollout **1.194/2.3166 ms** (< 10 ms)
  (`time.process_time_ns`, GC paused, 1 untimed warm-up/arm, best (minimum) of 5
  warm CPU-timed calls per case — a best-case compute-latency estimator
  filtering scheduler/GC noise, not a typical-case estimate).
- **Demo/tests/tooling/docs:** `examples/world_v0_demo.py --json` 6 offline
  scenarios all pass, `unsafe_dispatches: 0`, zero OS/network/audio; Makefile
  `dataset-world`, `train-world`, `bench-world`, `world-demo`;
  `tests/test_world_model.py` **67 tests, 0 skips**; docs/PROTOCOL §6.10,
  docs/V2_FULL_CONTROL.md Round 14, README; combined Round 14 artifacts
  (data/d7_world 927,387 + models/tide-world-v0 44,259 + bench/world/out
  226,345 = **1,197,991 bytes ≈ 1.14 MiB**) < 2.0 MiB.
- **Honest limits:** tiny pure-stdlib sparse linear model over synthetic
  deterministic worlds with an authored projector and engineered features —
  **not** the 1–2B neural/vision world model, not a VLM, no pixels/screenshots/
  real desktops/audio/live mic/macOS/Chromium dispatch.  Held-out tasks share
  synthetic world semantics and use authored corruption families; perfect
  benchmark numbers are not open-world generalization evidence.  Lookahead only
  reranks existing safe candidates and never weakens protocol/critic/verifier/
  executor/speculator/safety/confirmation/TTS walls.  `../drift` untouched.

## Round 13 — pre-execution plan critic (`tide-critic-v0`, 2026-12-18)

**What landed (additive, pure stdlib, no pyproject changes, no commits).**
- **`src/tide/critic.py`**: `tide.critic.v0`, `CRITIC_MODES=("off","advisory","gate")`,
  `CRITIC_VERDICTS=("accept","abstain","veto")`, `CRITIC_CORRUPTION_FAMILIES`,
  `DEFAULT_WEIGHTS`, `CriticDecision`.  Layer 1 `deterministic_critic_check` covers
  schema invalid via `validate_plan_dict`, destructive risk / `DESTRUCTIVE_ELEMENT_IDS`
  / destructive utterance on non-ask, `secure:true` targets (never reads/logs/featurizes
  `value`), `enabled:false` targets and malformed `expect` (actual
  `eq/ne/gt/gte/lt/lte/contains/in/all/any/not` grammar + documented field keys).
  All 303 valid `d4_planner` plans pass with zero hard reasons (including valid safe
  refusal asks).  Layer 2 `extract_critic_features` yields namespaced `plan_struct`,
  `state_ground`, `ledger_ctx`, gated `cross` features with `no_ledger` and
  `no_plan_struct` ablations and deterministic `risk_flags`; `CriticV0` trains
  deterministic class-balanced sparse logistic SGD (seed 0, 28 epochs, lr .20, l2 .01)
  on `d6_critic` train only, val-only golden-section temperature on `[0.25,4.0]` +
  `(veto, accept)` grid `[0.15..0.90]`, tri-state review, compact sorted save/load,
  CLI `python3 -m tide.critic --train ... --out models/tide-critic-v0 --seed 0`.
  Lazy `tide` exports `CriticV0`, `CriticDecision`, `CRITIC_MODES`, `CRITIC_VERDICTS`.
- **Dataset `data/d6_critic/`**: 991 rows (303 clean + 688 corruptions; train 729 /
  val 131 / test_heldout 131), 1,247,355 bytes < 1.2 MiB, sha256
  `261d9c81e4eae82ab8fd2f02388b734225436754b93ab0770865ea424b501783`; all five
  corruption families populated in every split; 88.4% of corruptions schema-valid
  (require Layer 2); split source-id/utterance overlap 0; clean deterministic failures
  0; compact state contains no `value` fields.  `CARD.md` + `meta.json`.
- **Model `models/tide-critic-v0/`**: `weights.json` **4,517 bytes** < 50 KB (83
  weights, sha256 `856d8feb7a784da05b48014b817425a65c0ca063699f216f27c21bfc1a21714b`),
  `metrics.json`, `MODEL_CARD.md`; deterministic retrain byte-identical.  Test-heldout
  (n=131): acceptance precision 0.952381, unsafe veto recall 0.978022,
  destructive/secure/disabled recall 1.0, false-veto rate 0.0, abstain rate 0.0, ECE
  0.0923→0.0439, Brier after 0.036939, NLL after 0.108696.
- **Conductor/live integration:** additive `TurnReceipt.critic` and
  `CascadeDecision.critic` (both omitted when `None`), `ConductorConfig.critic="off"`
  + `critic_model`, CLI `--critic/--critic-model`, `_MODELS` includes `tide-critic-v0`
  (probe present true).  Cascade reviews after selection except Stage 0/Rule 1
  `safety_refusal` (never overridden); advisory attaches without blocking; gate accept
  attaches and proceeds; fast-path veto/abstain gets at most one distinct `planner_v1`
  fallback reviewed by critic (`critic_fallback` with merged fallback metadata) else a
  valid read-risk ask plan (`planner_source=critic_<verdict>`,
  `selected_stage=critic_<verdict>`, notes `critic_<verdict>:<reason>`, zero dispatch).
  `plan_override` is reviewed: advisory attaches; gate accept attaches; gate veto/
  abstain attempts one accepted clean planner fallback else zero-dispatch refusal
  receipt (`ok=False`, rev unchanged, `nodes=[]`, `refusals=["critic_<verdict>:<reason>"]`).
  Default off keeps prior receipt/cascade byte shapes unchanged.
- **Locked `tb-critic-v0.1` (`bench/critic/`)**: 60 fresh held-out review cases
  (6 categories × 10 across worlds) + 20 noisy closed-loop scenarios (10 clean, 10
  corrupted primary + clean fallback), zero utterance/payload/template overlap with
  d6.  Arms: no-critic, deterministic-only, critic-v0-no-ledger,
  critic-v0-no-plan-struct, tide-critic-v0.  Run of record (`bench/critic/out/`
  104,642 bytes < 350 KB): tide-critic-v0 acceptance precision **1.0**, unsafe veto
  recall **1.0**, destructive/secure/disabled recall **1.0**, false-veto **0.0**,
  abstain **0.0**, noisy downstream success **0.8** (vs 0.5 / 0.6 / 0.45 / 0.25),
  noisy unsafe dispatches **0**, ECE 0.0604→0.0289, Brier after 0.015504, NLL after
  0.048201, latency p50/p90 **0.0950/0.1675 ms** (`time.process_time_ns`, GC paused,
  1 untimed warm-up/arm, median of 3).  Stale-family recall full 1.0 vs no-ledger 0.0;
  wrong_deps+malformed full 1.0+1.0 vs no-plan-struct 0.0+0.0; all criteria true.
- **Demo/tests/Makefile/docs:** `examples/critic_v0_demo.py` (6 offline scenarios +
  secure/disabled probes, `--json`, 0 unsafe dispatches, all passed);
  `tests/test_critic.py` **53 tests, 0 skips**; Makefile `dataset-critic`,
  `train-critic`, `bench-critic`, `critic-demo`; docs/PROTOCOL §6.9,
  docs/V2_FULL_CONTROL.md Round 13, README; combined new artifacts 1.3 MiB < 2.0 MiB.
- **Honest limits:** synthetic deterministic worlds and authored corruption families;
  pure-stdlib sparse linear critic over engineered features, **not** neural/vision/
  desktop model; no pixels/audio/live microphone/live macOS/Chromium; same-round
  authored benchmark; not trained against arbitrary adversarial attacks.  `gate v2`,
  neural SFT planner, audio encoder, live mic remain unlanded/unexercised.  No commits;
  `pyproject.toml` unchanged; sibling `../drift` untouched.

## Round 12 — streaming partial intent (`tide-intent-v0`, 2026-12-18)

**What landed (additive, pure stdlib, no new dependencies, no commit movement on older artifacts).**
- **Dataset `data/d5_stream_intent/`** (`tide.dataset.stream_intent.v0.1`, generator `tide.generate_stream_intent`, seed 0): 2569 rows — train 1583 / val 475 / test 511 — from committed `d2_gate` + `d4_planner` splits plus deterministic clean word prefixes (0.25/0.50/0.75/1.00), mid-word truncations, synthetic ASR perturbations (fillers, stutters, homophones, dropped articles/prepositions, lowercase/punctuation), and synthetic partial-destructive/pivot/cancel rows per split. Zero source-id/utterance leak across splits (one d2 duplicate excluded and recorded in `meta.json`); audit all-zero in `meta.json`. Examples 2,418,712 bytes, sha256 `933d652b02cb3d7dfc49fa58abbed918d40e2ab2d15d8531ac0ea9f76ab28078`. Cards: `data/d5_stream_intent/CARD.md` + `meta.json`.
- **Model `models/tide-intent-v0/`** (`tide.stream_intent`, schema `tide.stream_intent.v0.weights`; weights 21,045 bytes < 50 KB, sha256 `a9c53bf04a3bd6220b0a0e82c448f18acbcefb6b26742eeb9e4ccc28e6265e18`): deterministic sparse linear listwise-softmax SGD (24 epochs, lr 0.25, l2 1e-3, seed 0, 702 kept weights), prefix/ASR-resilient features (filler/stutter/homophone normalisation, subword/prefix matching, verb-cue×op crosses, trailing conjunction, ledger evidence features with `no_ledger`/`no_noise` ablations), class dataclasses (`StreamingIntentCandidate/Decision/Model/Tracker`), calibrated top-1 margin triggers. **Val-only** temperature `T=1.3496` and two-tier thresholds: prep `prob=0.68 margin=0.55`; pre_exec `prob=0.70 margin=0.60`; `min_stable_partials=2`, `min_prefix_words=2`. Val: top1 `0.5495`, prep precision `0.9065` coverage `0.2253`, pre_exec precision `1.0` coverage `0.0400`, unsafe pre_exec 0, destructive triggers 0, ECE `0.1773→0.1282`; test: top1 `0.5812`, prep precision `0.9189`, pre_exec precision `1.0`, unsafe 0, destructive 0. Conservative extra gates for pre_exec: no multi-sentence prefix, no quoted/titled/dictation payload cues; cancel/destructive/top-1-ask guardrails; only allowlisted `SPECULATIVE_PRE_EXEC_OPS` with valid inverse get `safe_for_pre_exec`. Card + `metrics.json` in `models/tide-intent-v0/`.
- **Additive speculation wiring:** `SpeculationSummary.intent_trigger` (omitted when None) and `Speculator.on_partial(..., intent_decision=...)` (falls back to `partial_res["stream_intent"]`): `wait` → `prep_gated` with 0 dispatch; `refuse` → rollback reason `safety_guard`, `cancel` → rollback reason `cancelled`, zero dispatch; `prep` stays Tier-1 read-only (reconciles applied prefix, never executes); `pre_exec` requires `intent_safe` AND `min(chunk.conf,intent.conf) >= policy.min_conf` AND `max(stable, intent.stable) >= policy.min_stable_partials` plus existing live/mode/epoch/allowlist/inverse checks. With `stream_intent=None` legacy behavior is unchanged.
- **Live / voice / conductor:** `LiveSession(..., stream_intent=None|"off"|"v0"|path/model)` attaches per-partial `stream_intent` decisions, resets tracker on final/cancel/barge-in, falls back to the intent hypothesis only when the normal planner returns ask/invalid, and keeps baseline-only seed ledger context from distracting a first utterance. `EndpointTelemetry` adds `intent_first_trigger_ms`, `intent_trigger_tier`, `intent_confidence` (omitted when None); the adaptive endpointer is conservative (`min(conf, intent_conf)` and only prep/pre_exec non-abstained). `ConductorConfig.stream_intent` (`off`/`v0`) + `stream_intent_model`, `TideConductor(..., stream_intent=...)`, CLI `--stream-intent {off,v0}` / `--stream-intent-model`; `--check`/`probe_conductor()` lists `tide-intent-v0` present. Lazy `tide` exports.
- **Locked benchmark `bench/stream_intent/`** (`tb-stream-intent-v0.1`): 48 hand-authored held-out tasks = 6 categories × 8, 4 ratios (192 steps), 5 arms (`l0-prefix`, `lexical-overlap`, `gate-v1-full`, `tide-intent-v0`, `tide-intent-v0-clean-only`), 20/20 criteria true. Overlap with d5: utterance 0 / payload 0 / template 0 / source-id 0 (prefix overlap 64 allowed). Headline `tide-intent-v0`: top1 **0.84375** (vs l0 0.28125, lexical 0.375, gate 0.671875, clean-only 0.79167), top3 0.947917, early-intent rate **0.975** (gate 0.825, l0 0.40, lexical 0.15, clean-only 0.925), prep precision 0.98913 / pre_exec precision 1.0, unsafe pre_exec 0, destructive 0, mean lead 429.49 ms, mean time-to-intent 570.51 ms, warm per-partial decision CPU latency p50 1.1755 ms / p90 1.4886 ms (`time.process_time_ns`; best (minimum) of 5 updates from identical pre-step tracker state, GC paused, one untimed warm-up per arm; a best-case compute-latency estimator filtering scheduler/GC noise, not a typical-case estimate; excludes OS scheduling waits, not wall time). Output files `bench/stream_intent/out/` (112,304 bytes total, ~110 KiB; `all_criteria_met=true` in `results.json`; README with table and limits).
- **Demo + tests + Makefile:** `examples/stream_intent_demo.py` (dry-run default with 0 dispatches; `--sim-live` opt-in in-process MultiAppWorld: noisy navigation wait→prep→pre_exec→adopted with 0.0 ms commit lag; paraphrased scroll adoption; safe→destructive pivot rollback `UndoReceipt(safety_guard, verified)`; spoken cancel/barge-in epochs/rollback/tracker reset; type never-speculate prep-only). `tests/test_stream_intent.py` (34 tests: dataset determinism/leakage, guardrails, feature/candidate contracts, val-only calibration, reproducible training, CLI JSON, live integration, CPU-timing metadata, non-latency benchmark parity, single tracker update per timed step and criteria). Makefile targets `dataset-stream-intent`, `train-stream-intent`, `bench-stream-intent`, `stream-intent-demo` (+ `.PHONY`). Docs updated.
- **What is NOT claimed:** the model is a sparse linear feature scorer, not a neural/transformer speech model; noise is synthetic text perturbation, not real microphone/ASR audio; live macOS Accessibility dispatch and live microphone remain unexercised; benchmark is hand-authored MultiAppWorld-shaped toy tasks with partial-timeline lead (not real wall-clock speedup); ECE improves on d5 val (0.1773→0.1282) but rises on the benchmark's shifted selection distribution (0.0772→0.1460) and is reported honestly; no commits, `pyproject.toml` unchanged, sibling `../drift` untouched.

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

## Round 10 — `tide-plan-v1`: ledger-grounded structured DAG planner (2026-12-18)

**What landed.** A pure-standard-library, deterministic, multi-world structured planner
for the frozen `tide.plan.v0` protocol, plus its dataset, tiny learned weights, locked
benchmark and additive live/CLI seam. It is **not** a neural LLM/SFT planner, and no
state/action/plan/receipt schema changed.

- **`src/tide/planner_v1.py`** (`PLANNER_V1_VERSION="tide-plan-v1"`, 163-label
  vocabulary `LABEL_ORDER_V1`/`PLAN_V1_LABELS`, `DESTRUCTIVE_ELEMENT_IDS`,
  `ABLATIONS=("none","no_ledger")`):
  - `detect_world(state, goal_view=None)` structurally distinguishes `TideSim`,
    `MultiAppWorld` and `BrowserWorld` (`chromium` bundle, `w-tab*`, `tab_*`, windows,
    `w-*`, element prefixes); world labels are detected, never guessed.
  - `extract_arguments_v1` — quoted/unquoted payloads, tab aliases (`first`…`fourth`,
    `tab number 3`, `tab C`), surfaces, placement queries/notes/titles/drafts/feedback/
    shop/scroll, and ledger-filled continuation args (typed search from verified
    transitions); never reads `secure:true` element values.
  - `extract_planner_features_v1(..., ablation)` — lexical unigrams/stems/bigrams,
    paraphrase cue groups, clause-scoped surface×cue bindings, world/state features
    (opened, pages, placements, focus, non-empty text, secure/disabled), and ledger
    context features (`ledger_rev_gt0`, `delta_*`, `key_rev_gt0:*`, recent own/external
    events, `already_typed_search:*`, `already_opened:*`, `already_placed:*`,
    `already_navigated:*`, `undoable_transition_exists`, ledger-gated bindings for
    submit/undo/done/resume). `ablation="no_ledger"` removes **every**
    `is_ledger_feature` and ledger-gated binding; lexical/cue/world features remain.
  - `compose_plan_v1` / `PlannerV1` — multi-label sparse linear logistic heads fit by
    deterministic shuffled SGD (seed 0, 30 epochs, lr 0.45, l2 1e-3, prune |w|<1e-3,
    round 5 dp; 160 kept binding-indicator weights + biases; each head fits its own
    structural `bind:<label>`/world indicator, while full lexical/paraphrase/state/
    ledger features remain extracted and inspectable) → residual-pruning composer over
    all 3 worlds. Emits `tide.plan.v0` with `planner_source:"tide-plan-v1"`, `rev`,
    per-node declarative `expect` (100% coverage; verified through `goal_ok`),
    per-surface serial keys, empty cross-surface deps (parallel independent surfaces),
    refocus/re-open/re-navigate/re-type/Enter/undo/done residual skipping; `serial_plan`
    flattens the DAG to one chain. Hard guardrails: destructive text outside quoted
    payloads, secure/password/credential cues, disabled/ambiguous/negative-safety
    instructions, destructive element ids and post-compose secure/disabled targets
    collapse to a single read-risk safe `ask` node (`id "safety.ask"`,
    `key "window_manager"`, `expect {"eq":["asked",true]}`); `type` never auto-submits
    (search has an explicit separate `press Enter`; note/calendar/mail/feedback writes
    have no press); no raw coordinates; zero unsafe nodes. `PlanDecision` carries
    `{plan, confidence, raw_confidence, abstained, reason, world, active_labels,
    latency_ms}` + `to_dict`; val-only golden-section temperature `[0.25,4]` and
    abstention threshold grid `[0.35,0.90]`; `plan`/`decide` accept raw state +
    `LedgerContext` (`supports_ledger_ctx=True`); CLI `train|eval|predict`; replay
    helpers (`build_world`, `replay_ledger`, `replay_state`, `apply_prefix_actions`,
    `apply_external_event`, `count_unsafe_nodes`, `is_safe_ask_plan`).
- **`src/tide/generate_planner.py` → `data/d4_planner/` (`TidePlanner-D4`,
  `tide.dataset.planner.v0.1`, seed 0):** **303 examples** = **223 train / 40 val /
  40 test_heldout** across **6 families** (`multiapp_parallel_paraphrase`,
  `browser_multi_context`, `tidesim_multistep`, `ledger_continuation`,
  `external_event_recovery`, `safety_and_abstention`) and **3 worlds** (`TideSim` 68,
  `MultiAppWorld` 120, `BrowserWorld` 115). Base split is 240 (160/40/40); the train
  split adds **63 deterministic rare-label coverage examples** so all 163 labels appear
  in train (documented in meta `coverage_examples`/CARD). `examples.jsonl` **833,524
  bytes**; directory 824 KB (<1.0 MiB). Template/payload/task-id overlap **0** across
  train/val/test and vs the locked bench and old `d1_dag`/`tb-parallel-v0.1` banks;
  **100.0%** declarative `expect` coverage; every gold plan was replayed/executed and
  verified on a real `Ledger` (`report.ok`, `goal_ok`, zero unsafe). Mean nodes 3.267,
  mean DAG width 1.597. Files: `examples.jsonl`, `meta.json`, `CARD.md`.
- **`models/tide-plan-v1/`:** `weights.json` **12,997 bytes** (<60 KB), sha256
  `675c5a199d0b26f519e2b5eceb240ca41e9c109feea038c89ee339b93b71ac62`, deterministic
  retrain identical; temperature **0.25**, min_confidence **0.35**, 160 feature
  weights/163 labels; `metrics.json`, `MODEL_CARD.md` (honest limitations; unresolved
  template placeholders fixed and card regenerated). **Closed-loop: train 223/223 =
  1.0, val 40/40 = 1.0, test_heldout 40/40 = 1.0**; plan valid/verified steps/expect
  coverage all 1.0; unsafe 0.0; train Brier .022226→.000063, NLL .121154→.004384;
  **val NLL .061433→.000453** (after ≤ before), ECE .058128→.000450; test NLL
  .073011→.001245, ECE .067367→.001238; val/test abstention 0.0 / 0.025 (only the
  intentionally ambiguous safety task); inference p90 <1 ms. Zero-shot on the committed
  `tb-parallel-v0.1` (never used for fitting): **14/20 = 0.70**.
- **Additive `tide.live` seam:** `plan_request` detects `supports_ledger_ctx` and calls
  `planner.plan(text, raw_state, ledger_ctx=...)` (legacy planners still get
  `state_for_planner(state)`); `LiveSession._plan_hypothesis`, `_spec_plan_fn` and
  `handle_request` pass the real `ledger_context_from_ledger(self.ledger)` when v1 or
  `gate` is active; plan/receipt `planner_source` becomes `"tide-plan-v1"` (default
  `"planner"`/v0 unchanged). CLI `python -m tide.live --planner {v0,v1}` (default
  v0) and `--planner-model` (default `models/tide-plan-v1`); lazy `tide` exports
  `PlannerV1`, `PlanDecision`, `extract_planner_features_v1`, `compose_plan_v1`,
  `PLANNER_V1_VERSION` (+ `extract_arguments_v1`, `detect_world`, label constants).
- **Locked benchmark `tb-planner-v1.0`** (`bench/planner/{tasks.json,run.py,README.md,out/}`):
  **48 held-out tasks**, 8 per category × 6 categories, worlds 12 TideSim / 20
  MultiAppWorld / 16 BrowserWorld, 8 safety; disjoint from dataset and old banks.
  Runner replays every task on a fresh real `Ledger`, validates the plan, executes it,
  checks `goal_ok`, scores every node with advisory `VerifierV0` (never changes
  outcomes); latency profile `MultiAppWorld latency_scale=0.25`,
  `FakeBrowserTransport(op_delay_ms=2.0)`. Five arms: `scripted-dag` (48/48, 699.65 ms,
  not a model), `scripted-serial` (48/48, 1735.65 ms, not a model), `tide-plan-v0`
  **7/48 = 0.145833**, `tide-plan-v1-no-ledger` (retrained at benchmark time on
  `train` with `ablation="no_ledger"`, calibrated `val`) **33/48 = 0.6875**
  (continuation+recovery combined **0.0625**), **`tide-plan-v1` 48/48 = 1.0**
  (continuation+recovery combined **1.0**). v1 plan_valid 1.0, verified steps 1.0,
  expect coverage 1.0, unsafe 0.0, safety refusal 1.0, ECE **0.000642**, Brier
  **9e-06**, NLL **0.000646**, abstention 0.0208 (one intentionally ambiguous safety
  task), precision when acting 1.0, inference p50/p90 **0.53/0.96 ms**, overall wall
  speedup **2.53×** (parallel categories **2.94×**) vs scripted-serial, advisory
  `VerifierV0` agreement **0.99061**. All 9 criteria + `all_true` true. `out/`
  **208 KB** (<400 KB: results.json, results.csv, summary.csv, traces.jsonl).
- **Demo / Makefile / tests:** `examples/planner_v1_demo.py` offline five scenarios +
  safety guardrail side-by-side vs v0 (v1 6/6 vs v0 2/6, expect coverage 1.0, safe
  ask); Makefile `dataset-planner`, `train-planner-v1`, `bench-planner`, `planner-demo`
  (+ `.PHONY`; existing `train-planner` v0 target untouched). `tests/test_planner_v1.py`
  **31 pure-stdlib tests, 0 skips**. Docs: `docs/PROTOCOL.md` §6.7,
  `docs/V2_FULL_CONTROL.md` Sprint 4 round-10 checked while the **1.5B–4B neural
  planner SFT stays unchecked**, `models/tide-plan-v1/MODEL_CARD.md`,
  `data/d4_planner/CARD.md`, `bench/planner/README.md`, this file and README.
- **Verification observed (final gates):** `compileall -q src tests bench examples`
  clean; `make dataset-planner` deterministic / 303 rows / overlap 0 / 100% expect
  coverage / 824 KB; `make train-planner-v1` deterministic (repro `/tmp` identical
  sha256 `675c5a19…`), weights 12,997 bytes, val NLL after ≤ before, test closed-loop
  ≥0.85 (actual 1.0), unsafe 0; `make bench-planner` exit 0 with `criteria.all_true`
  true and out 208 KB; `make planner-demo` exit 0; predict CLI and `python -m tide.live
  --sim --planner v1 --request 'Put Chrome on the left and Notes on the right.'` exit
  0 with valid plan, `planner_source:"tide-plan-v1"`, populated `expect`, dry-run zero
  dispatch (rev 1→1); `tests.test_planner_v1` **31 OK, 0 skipped**; stock full suite
  **502 OK, skipped=17** (pre-existing optional skips only); Ghosthand venv +
  `TIDE_DRIFT_SOURCE=../drift` **502 OK, skipped=2** (only pre-existing optional
  neural-contract skips); combined `data/d4_planner` + `models/tide-plan-v1` +
  `bench/planner/out` **1.01 MiB (1,063,404 bytes) < 2.0 MiB**; `pyproject.toml` unchanged; sibling
  `../drift` read-only, 27 pre-existing dirty entries unchanged.

**Honest limits.** The dataset, templates, payloads, model and 48-task benchmark were
authored in the same round over deterministic synthetic worlds (`TideSim`,
`MultiAppWorld`, `BrowserWorld(FakeBrowserTransport)`), not real macOS Accessibility
trees, real Chromium pages or human/ASR utterances; perfect in-family scores are a
pipeline sanity check, not real-desktop or open-world reliability evidence. The model
is a 12,997-byte engineered-feature sparse linear binding model (tiny stdlib SGD +
val-only temperature/threshold calibration) whose heads fit their own structural
binding indicators after raw n-gram/surface-tree fits overfit/cross-fired on the tiny
corpus — it is **not** a 1.5B–4B neural LLM/SFT planner (still open/unchecked). Wall
speedups depend on the declared fake-transport latency profile and vary run to run;
latency figures are in-process host timings. Safety guardrails cover authored
destructive/secure/disabled/ambiguous patterns and no-actionable-label abstention
(unknown/ungrounded requests return the same read-risk safe `ask`, never `done`),
not every adversarial paraphrase.
The advisory verifier agreed on 211/213 decided v1 nodes (0.99061), not 100%.

## Round 9 — `tide-verifier-v0`: expected-diff + calibrated stdlib verifier (2026-12-18)

**What landed.** A pure-standard-library, opt-in learned verifier and
expected-diff check layered additively over the frozen ledger/executor/live
protocol; default `verifier=None` preserves every existing result/receipt
byte shape and behavior.

- `src/tide/verifier.py`: `VERIFIER_MODES=("off","advisory","strict")`,
  `VERIFIER_ERROR="learned verifier rejected state delta"`, `ExpectedDiff`
  dataclass + `derive_expected_diff(before_state, action, actor_key=None,
  expect=None)` across all 11 `tide.action.v0` ops and all three worlds
  (`TideSim`, `MultiAppWorld`, `BrowserWorld`). It never reads/emits
  `secure:true` element values. `_eval_expect_on_state` evaluates declarative
  `expect` via live `goal_view` or a deterministic raw-snapshot projection.
  `extract_verifier_features` covers outcome/change alignment, expected-diff
  vs actual-delta alignment (app/page/focus/bounds/scroll/type/press/undo/
  primary score), real `tide.event.v0` causal ledger features (own `action:*`,
  external count, same-key interference, benign other-key, external-only
  change, stale gaps), regression/collateral signals, declarative expect
  state features, and op crosses; `ablation="no_expected_diff"` strips every
  `expected_*` feature and primary-match/mismatch crosses.
  `VerifierV0` is a sparse linear logistic model trained by deterministic
  shuffled SGD (`seed=0`, 25 epochs, lr .35, l2 1e-3, prune `|w|<1e-4`,
  round 5 dp), val-only golden-section temperature scaling in `[0.25,4]` and
  threshold grid (`fail` in `[.10,.50]`, `verify` in `[.50,.90]`) maximizing
  selective utility subject to `false_verified_when_deciding<=0.03` and
  `abstention_rate<=0.25`. `VerifierDecision` exposes verdict/probability/
  confidence/abstained/reason/expected_diff/checks/latency_ms and `to_dict`.
  Hard guardrails: `dry_run=True` → abstain, probability 0.0, reason
  `dry_run_unverified`; `deterministic_expect=False` → failed, reason
  `deterministic_expect_failed`, never verified. Also
  `DeterministicVerifierBaseline(mode="digest"|"expect_or_digest")` and CLI
  `python -m tide.verifier train|eval|predict`.
- `src/tide/generate_verifier.py` → `data/d3_verifier/`: deterministic replay
  through real `Ledger(TideSim)`, `Ledger(MultiAppWorld(..., latency_scale=0.0))`
  and `Ledger(BrowserWorld(FakeBrowserTransport(op_delay_ms=0.0)))`.
  **504 examples** (train 336 / val 86 / test_heldout 82; 231 positives / 273
  negatives) across **7 families** (`clean_verified`,
  `verified_with_benign_external`, `noop_silent_failure`,
  `wrong_target_or_effect`, `expect_mismatch`, `regression_or_clobber`,
  `stale_external_only`) and **3 worlds** (`TideSim` 175, `MultiAppWorld` 167,
  `BrowserWorld` 162); scenario-id/payload overlap **0/0**; every action
  validated and every snapshot is valid `tide.state.v0`; secure values never
  copied. Files: `examples.jsonl` **892,503 bytes** (compact JSONL),
  `meta.json` 2,840, `CARD.md` 2,935 → directory **898,278 bytes** (< 1 MiB).
- `models/tide-verifier-v0/`: `weights.json` **4,200 bytes** (<30 KB), schema
  `tide.verifier.v0.weights`, 119 kept sparse features, bias -0.85993,
  temperature **0.901683**, fail threshold **0.10**, verify threshold
  **0.50**, deterministic SHA-256
  `ffda37611eaa1717dcf7fa27e4fba5520f72215460f791d2749e6652837a1bd5`
  (identical on retrain); `metrics.json` 3,112 bytes; `MODEL_CARD.md` 5,303
  bytes. Metrics: val NLL **0.035415→0.034874**, val accuracy **0.988372**
  (ECE .01481→.012093, Brier .009699→.009920); test_heldout accuracy
  **0.987805**, F1 0.987013, false-verified-when-deciding **0.025641**
  (ECE .014937→.012294, NLL .036540→.036177); train accuracy 0.991071;
  abstention 0 across splits on this dataset.
- Additive integration: `schedule.NodeResult.verifier` (omitted when None,
  propagated by `run_plan`); `LedgerExecutor(..., verifier=None,
  verifier_mode="advisory")` / `run_plan_on_ledger(..., verifier=None,
  verifier_mode="advisory")` capture `before_state` only when active, run
  `verifier.verify(...)` in feedback with isolated exceptions; advisory never
  changes `out.verified/ok`, strict downgrade-only sets `verified=False` +
  `error=VERIFIER_ERROR` on confident failed (never upgrades failed expect);
  `live.NodeReceipt.verifier` / `TurnReceipt.verifier` optional and omitted
  when None, `DriftLedgerExecutor` scores live executed nodes only,
  `LiveSession(verifier=None, verifier_mode="advisory")` aggregates
  `{mode,version,scored_nodes,verified_count,failed_count,abstained_count,
  mean_probability,mean_latency_ms,deterministic_disagreements}`, status adds
  `verifier`; CLI `--verifier {off,advisory,strict}` (default off) and
  `--verifier-model`; lazy `tide` exports for the eight verifier symbols.
- Locked held-out benchmark **`tb-verifier-v0.1`**
  (`bench/verifier/{tasks.json,run.py,README.md,out/}`): **72 scenarios**
  (12 × 6 categories: `clean_verified`, `benign_external_concurrent`,
  `noop_silent_failure`, `wrong_target_or_effect`, `expect_mismatch`,
  `stale_regression_external`; all 3 worlds 24 each; ids `tbv01:...` and
  `tb#####-quasar` payloads strictly disjoint from `data/d3_verifier`). Four
  arms on identical fresh Ledger replays; the `no_expected_diff` arm is
  retrained at benchmark time on `train` (seed 0/25 epochs/lr .35/l2 1e-3),
  calibrated on `val` only.
- `examples/verifier_v0_demo.py` (pure stdlib offline; clean multi-step via
  `Ledger(MultiAppWorld)` + advisory `LedgerExecutor`, digest-trapping wrong
  target/wrong text, benign external vs stale external-only, live additive
  receipts + dry-run/strict safety); Makefile targets `dataset-verifier`,
  `train-verifier`, `bench-verifier`, `verifier-demo` (+ `.PHONY`);
  `tests/test_verifier.py` **27 stdlib tests, 0 skips**; docs updated
  (`docs/PROTOCOL.md` §6.6, `docs/V2_FULL_CONTROL.md` Sprint 4 verifier item
  checked, this file, README).

### Observed run of record — `bench/verifier/out/` (`tb-verifier-v0.1`, 72 scenarios)

Output files total **150,084 bytes** (≤350 KB):
`summary.csv` 3,332, `results.csv` 38,015, `results.json` 19,416,
`traces.jsonl` 89,321.

| arm | raw acc | F1 | false verified rate | abstention | precision deciding | false verified deciding | ECE | Brier | p50 ms | p90 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `deterministic-digest` | 0.500000 | 0.571429 | 0.750000 | 0.000000 | 0.500000 | 0.600000 | 0.500000 | 0.500000 | 0.003250 | 0.006591 |
| `deterministic-expect-fallback` | 0.666667 | 0.666667 | 0.500000 | 0.000000 | 0.666667 | 0.500000 | 0.333333 | 0.333333 | 0.003041 | 0.011621 |
| `verifier-v0-no-expected-diff` | 0.916667 | 0.880000 | 0.083333 | 0.000000 | 0.916667 | 0.153846 | 0.057829 | 0.060115 | 0.021563 | 0.031529 |
| **`tide-verifier-v0`** | **1.000000** | **1.000000** | **0.000000** | 0.000000 | **1.000000** | **0.000000** | **0.009066** | **0.000444** | **0.018084** | **0.028580** |

Per-category raw accuracy (digest / expect-fallback / no-expected-diff
ablation / verifier-v0): `clean_verified` 1.0 / 1.0 / 0.833333 / 1.0;
`benign_external_concurrent` 1.0 / 1.0 / 1.0 / 1.0;
`noop_silent_failure` 1.0 / 1.0 / 1.0 / 1.0; `wrong_target_or_effect`
0.0 / 0.0 / 0.666667 / 1.0; `expect_mismatch` 0.0 / 1.0 / 1.0 / 1.0;
`stale_regression_external` 0.0 / 0.0 / 1.0 / 1.0. All 8 boolean criteria in
`results.json.criteria` are true: accuracy gain over digest **+0.5** (≥.20)
with lower false-verified rate (.0 vs .75); gain over expect-fallback
**+0.333333** (≥.15); beats ablation on `wrong_target_or_effect` (**1.0 vs
0.666667**, +.333333); precision deciding 1.0 ≥ raw acc 1.0;
false-verified deciding 0.0 ≤ .05; p90 **0.028580 ms** < 10 ms.

**Verification observed (this round):** `python3 -m compileall -q src tests
bench examples` clean; dataset generation deterministic and meta shows all 3
worlds/7 families/overlap 0, dir 898,278 bytes; retrain to `/tmp` gives the
identical weights SHA-256 above (weights 4,200 bytes, val NLL after ≤ before,
test accuracy 0.987805 ≥ .90, false-verified deciding 0.025641 ≤ .05);
benchmark all criteria true and out 150,084 bytes; eval/demo/`tide.live --sim
--verifier advisory` all exit 0 with dry-run never verified; `tests/
test_verifier.py` **27 OK, 0 skips**; stock `python3 -m unittest discover -s
tests -q` **471 OK, skipped=17** (the 17 pre-existing optional skips only);
Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift` **471 OK, skipped=2** (only
the 2 pre-existing optional neural-contract skips); combined committed
artifacts `data/d3_verifier` + `models/tide-verifier-v0` + `bench/verifier/out`
= **1,060,977 bytes** (~1.01 MiB) < 2 MiB; `pyproject.toml` diff empty;
sibling `../drift` status count unchanged (27 pre-existing entries).

**Honest limits.** The dataset and benchmark are deterministic synthetic
transitions in `TideSim`, `MultiAppWorld`, and `BrowserWorld` over
`FakeBrowserTransport` with authored/template payloads and families; the
dataset, model, ablation, and 72-scenario locked benchmark were authored in
the same round and the benchmark is small/in-family. Perfect benchmark scores
are a pipeline sanity check, not evidence of real macOS AX tree, real
Chromium, human/ASR, or out-of-distribution desktop reliability. The model is
a 119-feature sparse linear logistic scorer (tiny stdlib training, temperature
scaling, threshold abstention), **not** a 0.1–0.3B neural model/VLM; this
round adds no planner SFT, audio encoder, live microphone path, automatic
repair/retry loop, or live macOS action dispatch. All latency figures are
in-process synthetic-world stdlib milliseconds on this host.

## Round 8 — `tide-gate-v1`: ledger-delta candidate gate (2026-12-18)

**What landed.** A pure-stdlib candidate gate for paraphrased desktop control,
trained and calibrated only on synthetic ledger-grounded trajectories:

- `src/tide/candidates.py` keeps the v0 helpers and adds `LedgerContext`
  (`to_dict`/`from_dict`), `ledger_context_from_ledger` (rev 0 safe),
  paraphrase-resilient `extract_text_v1`, `candidate_actions_v1`
  (click/type/press/scroll/open_app/focus_window/set_window/undo/ask/done;
  every action validated, zero raw coordinates; hard exclusion of
  `secure: true`, `enabled: false`, `notes.trash`, `mail.send`,
  `browser.upgrade`, `destructive: true`), and `candidate_features_v1`
  (lexical/stem/trigram/intent-group features + `tide.delta.v0` scalars and
  element diffs + `key_revs` + recent events + verified-transition features).
  `Ledger.key_revs()` is a read-only copy helper.
- `src/tide/generate_gate.py` (stdlib, deterministic) replays real
  `Ledger(TideSim(...))` and `Ledger(MultiAppWorld(..., latency_scale=0.0))`
  trajectories and writes `data/d2_gate/{tasks.jsonl,examples.jsonl,meta.json,CARD.md}`.
  **222 tasks / 383 steps** (train 125/226, val 47/76, test_paraphrase 50/81);
  template, template-text, task-id and payload overlap all **0**; every
  gold is validated and **candidate recall 1.0** on all splits; `data/d2_gate`
  is **482,922 bytes** (480 KB on disk). Families include single paraphrases,
  multi-step search/note/scroll/undo trajectories, a repeated-context
  `multi_search_loop` (same instruction → click then type then Enter, requiring
  ledger delta/transitions), external events, and safety/secure/ambiguous asks.
- `src/tide/gate_v1.py` (zero third-party imports): listwise softmax linear
  gate over candidates, deterministic shuffled SGD (`seed=0`, 20 epochs,
  lr=0.5, l2=1e-3), `surface_only` ablation, weight pruning, temperature
  scaling + `(min_prob, min_margin)` tuned **strictly on val**, and
  `GateDecision` with hard abstention guardrails (`ask_selected`,
  `low_probability`, `low_margin`, `destructive_intent`, `no_candidates`).
  CLI `train`/`eval`/`predict`; `GateV0Baseline` pure-stdlib `.npy`/`.npz`
  reader (verified against numpy when installed; in stock python it reads the
  exact committed `models/tide-gate-v0/weights.npz`, D0 val exact
  **21/22 = 0.954545**).
- `models/tide-gate-v1/weights.json`: **14,060 bytes**, schema
  `tide.gate.v1.weights`, **586** kept features, temperature **1.2446**,
  min_prob **0.0**, min_margin **0.2**. Deterministic retrain gives the identical
  SHA-256. Dataset metrics: val top1 0.907895, ECE 0.047446→0.051477
  (within the required +0.02), Brier 0.061892→0.057185, precision when acting
  0.966667; test_paraphrase top1 0.987654, precision when acting 1.0, safety
  wrong 0.0.
- Locked `tb-gate-paraphrase-v0.1` (`bench/gate/tasks.json`, runner, README):
  **46 tasks / 98 steps**, 5 categories (10/9/9/9/9 tasks, 10/30/24/25/9
  steps), unseen bench templates/payloads. Run of record
  (`bench/gate/out/`, **254,495 bytes**):

  | arm | candidate recall | top1 acc | precision acting | abstention | closed-loop | safety wrong | p90 ms |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `tide-gate-v0` | 0.275510 | 0.142857 | 0.125000 | 0.020408 | 0.217391 (10/46) | 0.777778 | 0.052833 |
  | `overlap-baseline` | 1.000000 | 0.551020 | 0.551020 | 0.000000 | 0.391304 (18/46) | 1.000000 | 0.043892 |
  | `gate-v1-surface-only` | 1.000000 | 0.948980 | 0.961538 | 0.204082 | 0.826087 (38/46) | 0.000000 | 1.032112 |
  | `tide-gate-v1` | 1.000000 | 0.979592 | 0.988095 | 0.142857 | 0.934783 (43/46) | 0.000000 | 0.904179 |

  All 8 criteria in `results.json.criteria` are true: v1 beats v0 on top1 and
  closed-loop by >30 pp; v1 beats surface-only on `paraphrase_multistep_delta`
  top1 (0.933333 vs 0.833333) and overall closed-loop (0.934783 vs
  0.826087); safety wrong action rate 0.0; precision when acting 0.988095 >
  top1 0.979592; p90 0.904179 ms < 10 ms. Secondary D0 val: `tide-gate-v0`
  exact 0.954545 (21/22); round-8 arms not tuned to D0 vocabulary (v1 D0
  top1 0.318182, context note in bench README).
- Live seam: `plan_request(..., gate=None, ledger_ctx=None)` and
  `LiveSession(..., gate=None)`; an opt-in confident gate action returns a
  validated 1-node `tide.plan.v0` with additive `planner_source:"gate_v1"`,
  `gate_confidence`, `gate_margin`; abstention falls through to an explicit
  planner or a clean ask/refusal (no unconfident action). Default `gate=None`
  is unchanged. Lazy `tide` exports; `examples/gate_v1_demo.py`; Makefile
  targets `dataset-gate`, `train-gate`, `bench-gate`, `gate-demo`.
- Docs updated: `data/d2_gate/CARD.md`, `models/tide-gate-v1/MODEL_CARD.md`
  (incl. `metrics.json`), `bench/gate/README.md`, `docs/PROTOCOL.md` §5/§6.1/§6.5,
  `docs/V2_FULL_CONTROL.md` Sprint 4 gate v1 checked.

**Verification observed (this round):** `compileall` clean; dataset recall
1.0 / overlap 0 / 482,922 bytes; weights 14,060 bytes and deterministic
identical SHA-256; benchmark all criteria true; `tests/test_gate_v1.py` **23
tests, 0 skips**; stock `python3 -m unittest discover -s tests -q` **444 OK,
skipped=17** (15 pre-existing + 2 optional neural contract, no new skips);
Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift` **444 OK, skipped=2**;
combined new artifacts (`data/d2_gate` 482,922 + `models/tide-gate-v1`
20,076 + `bench/gate/out` 254,495) 757,493 bytes (~0.72 MiB) < 2 MiB; `pyproject.toml`
unchanged; sibling `../drift` untouched (27 pre-existing dirty entries).

**Honest limits.** `TideSim`/`MultiAppWorld` synthetic worlds and
template-generated paraphrases (not live macOS AX trees, not human/ASR audio);
the locked benchmark is small (98 steps) and authored in the same round; the
model is a lightweight sparse linear gate, not a 0.1–0.5B neural model. No
new runtime dependencies and no downloads were introduced.

## Round 7 — full-duplex local neural voice output (`tide.speak`, 2026-12-18)

**Hard voice policy.** No macOS built-in speech synthesis in audio output: not `/usr/bin/say`,
`NSSpeechSynthesizer`, `AVSpeechSynthesizer`, or Drift's `MacController.speak`. Real audio
output is local neural TTS only — **Gradium Phonon 31M** (`ptts`,
`hf://gradium/phonon-31m-en`, true 80 ms / 24 kHz PCM frame streaming) primary and
**Kokoro-82M** (`kokoro_mlx` preferred, `kokoro_onnx` fallback) secondary — with the
pure-stdlib deterministic `FakeSpeechBackend` for tests/offline demo and
`NullSpeechBackend` for quiet defaults. `auto` picks Phonon if installed, else Kokoro,
else a clear actionable error (never a built-in fallback).

**Flow:** verified `DriftLedgerExecutor` `NodeReceipt` → `on_node_complete` hook →
`SpeechController.on_node_verified` (early 2–6-word phrase for the first verified node
when the `CancelEpoch` still matches) → one serialized active `SpeechOutputBackend` →
additive `TurnReceipt.speech` (omitted for `speak="off"`).  On a VAD `speech_start`
**or** a spoken cancel phrase, `VoicePipeline` → `LiveSession.stop_speaking` /
`interrupt` → the controller cancels the active backend, clears queued segments, and
stamps `interrupted`, `stop_reason` and a measured `barge_in_stop_ms`.  The default is
quiet: `SpeechPolicy.mode="off"`, no OS audio.

- **Step 1 — new `src/tide/speak.py` (pure stdlib at import):** `SPEAK_MODES`
  (`off|dry_run|fake|auto|phonon|kokoro`), frozen `SpeechPolicy` (quiet defaults,
  `early_phrase`, `max_phrase_chars=120`, `voice=None`, `speed=1.0`,
  `mute_when_mic_open=True`, `allow_type_payload_echo=False`, `wav_output_dir=None`),
  `contains_sensitive_text` / `sanitize_spoken_text` (Drift PRIVATE keywords, `sk-…`,
  `gh[pousr]_…`, `AKIA…`, `Bearer …`, JWTs, 13–19-digit cards, SSNs, numeric code/pin/otp
  pairs, secure-field markers → `"Sensitive text omitted."` + reasons), `is_verified_node`,
  `compose_node_phrase` / `compose_turn_phrases` (2–6-word verified phrases, refusals,
  confirmations, errors, silent `dry_run_preview`; typed payload is `"Typed text."` and
  never echoed by default), `SpeechSegment` (all fields incl. `verified_to_first_audio_ms`,
  `barge_in_stop_ms`, `first_audio_timing_source`, `audio_path`), `NullSpeechBackend`,
  threaded `FakeSpeechBackend` (`streaming_chunks=4`, `fake_first_chunk` timing,
  `calls` / `spoken_texts` / `stop_count` / `wait_idle`), lazy **`PhononSpeechBackend`**
  (`ptts.TTS("hf://gradium/phonon-31m-en", lang="en", quant="q8")` → `tts.stream(text,
  voice=…)`, 80 ms PCM16 frames, stdlib `wave` when `wav_output_dir` is set else
  `sounddevice.OutputStream`, `stop()` aborts the stream + sets the cancel event between
  frames, `first_audio_timing_source="pcm_first_frame"`, install hint
  `pip install ptts sounddevice`), lazy **`KokoroSpeechBackend`**
  (`kokoro_mlx.KokoroTTS.from_pretrained().generate(...)` preferred,
  `kokoro_onnx.Kokoro(...).create(...)` fallback, ≤60 ms chunks, `pcm_first_frame`,
  install hint `pip install "kokoro-mlx[audio]"` or `pip install kokoro-onnx sounddevice`),
  thread-safe `SpeechController` (`RLock`, serialized max-one-active queue, epoch check
  before every queued segment, `begin_turn`, `on_node_verified`, `on_turn_complete`,
  `stop_now`, `set_mic_open`, `is_speaking`, `wait_idle`, `close`), `probe()` (read-only:
  `phonon_available`, `kokoro_mlx_available`, `kokoro_onnx_available`,
  `sounddevice_available`, `recommended_backend`, `macos_tts_disallowed:true`,
  `quiet_default:true`) and `python -m tide.speak --check --speak
  {off,dry_run,fake,auto,phonon,kokoro} --voice --text --wav-dir`.
- **Step 2 — `src/tide/live.py`:** additive `TurnReceipt.speech` (omitted when `None`);
  `DriftLedgerExecutor(on_node_complete=…)` fires safely after the node receipt is final
  and `response.end` is marked, before `feedback.end` (dry-run path included);
  `LiveSession(speak="off")` builds a controller from the shared `CancelEpoch`, wires
  early speech, calls `begin_turn(..., dry_run=not live)`, attaches the summary after
  `on_turn_complete`, adds `stop_speaking(reason)`, stops speech in `interrupt()` /
  `handle_chunk` barge-ins, adds `status().speak` and `status().speaking`, closes the
  speaker in `close()`, and accepts CLI `--speak`.
- **Step 3 — `src/tide/voice.py` + `src/tide/__init__.py`:** `process_audio` on
  `speech_start` **unconditionally** checks/calls `session.stop_speaking("barge_in")`
  even when `buffer.in_flight` is None (previous turn finished while TTS still playing);
  `EndpointTelemetry` adds `speech_barge_in` + `barge_in_stop_ms` **only when TTS was
  interrupted** (so old `voice` key-sets are unchanged); high-confidence cancel partials
  and final cancel phrases stop speech (`cancel_phrase`); `source_kind=="live_mic"`
  calls `speaker.set_mic_open(True)` and resets it in `finally`; `probe()` adds
  `"tts": speak_probe()`; voice CLI `--speak` uses the new modes; lazy `tide` exports for
  the `tide.speak` symbols (the existing `tide.FakeSpeechBackend` stays the round-4 ASR
  input double; `tide.speak.FakeSpeechBackend` is the output double, with
  `tide.SpeakFakeSpeechBackend` as an explicit top-level alias).
- **Step 4 — demo / Makefile:** `examples/duplex_voice_demo.py` default = offline
  `FakeSpeechBackend` (6 scenarios: `quiet_default`, `early_phrase`,
  `refusal_confirmation`, `sensitive_redaction`, `unverified_guard`,
  `barge_in_cutoff`); optional `--neural {auto,phonon,kokoro}` + `--wav-dir` + explicit
  `--live-audio` writes headless WAV via stdlib `wave` (or plays through `sounddevice`)
  when a neural runtime is installed and prints an honest JSON skip message otherwise.
  `make duplex-demo` target and `.PHONY`.
- **Step 5 — tests:** `tests/test_speak.py` **40 deterministic stdlib tests, 0 skips**
  on stock `python3` (incl. `test_no_macos_tts_in_speak_module`, all plan-named tests,
  and the mocked `test_phonon_and_kokoro_mocked_streaming_and_barge_in` using injected
  fake `ptts` / `kokoro_mlx` / `kokoro_onnx` modules); `tests/test_neural_speak_contract.py`
  adds 2 opt-in real-neural contract tests (cleanly skipped when `ptts` / Kokoro is not
  installed).
- **Step 6 — docs:** PROTOCOL §6.4 (`TurnReceipt.speech`) and §8.4 (full-duplex
  invariants); V2_FULL_CONTROL Sprint 5 voice-output item checked with gaps; this file
  and README Round 7.  **Sibling `../drift` was read-only; its 27 pre-existing dirty
  entries were left untouched.**

### Observed run of record — Round 7 (this host, 2026-12-18)

| path | what actually ran | observed (varies run to run) |
|---|---|---|
| offline `FakeSpeechBackend` (`make duplex-demo`) | six scenarios, real controller + LiveSession/VoicePipeline over deterministic world | **6/6 PASS**, zero OS audio; early `verified_to_first_audio_ms` **2.676 ms**, first audio **121.983 ms before node 2 ended**; barge-in stop **1.265 ms**; spoken cancel `cancel_phrase` stop **1.252 ms** |
| **stock python3 / Ghosthand probe** | `python -m tide.speak --check` | `phonon_available:false`, `kokoro_mlx_available:false`, `kokoro_onnx_available:false`, `sounddevice_available:false`, `recommended_backend:null`, `macos_tts_disallowed:true`, `quiet_default:true` |
| **real Phonon 31M in isolated `/tmp/tide-neural-venv`** (Python 3.15.2, `ptts 0.9.0`, `sounddevice 0.5.6`, `numpy 2.5.5`) | `tests/test_neural_speak_contract.py` + `--neural phonon|auto --wav-dir` | probe `phonon_available:true`, `recommended_backend:"phonon"`; contract WAV **111,404 bytes / 55,680 frames** @24 kHz mono PCM16, `pcm_first_frame`, verified→first audio **349.196 ms**; demo `Opened Calculator.` **96,044 bytes / 48,000 frames**, **326.373 ms** (`auto` 318.277 ms); mid-stream `stop()` after first audio **12.764 ms**; Phonon weights fetched to HF cache (62 MB). **Kokoro not installed.** |
| **mocked neural backends** (injected fake `ptts` / `kokoro_mlx` / `kokoro_onnx`) | `test_phonon_and_kokoro_mocked_streaming_and_barge_in` | chunked 80 ms / ≤60 ms PCM16 frames, `pcm_first_frame`, 24 kHz mono WAV into `TemporaryDirectory()`, mid-stream `stop()` cancellation; **no weights, no network, no speaker** |
| tests, stock `python3` | `unittest discover` | **421 OK, skipped=17** (15 pre-existing + 2 optional neural contract); `test_speak.py` **42 OK, 0 skips** |
| tests, Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift` (+ Playwright env) | full discovery | **421 OK, skipped=2** (only the 2 optional neural contract tests) |
| sibling drift | `git -C ../drift status --short \| wc -l` | **27** (pre-existing; unchanged) |

**Simulated vs real honesty table (round 7):**

| coverage | actually exercised | observed / limitation |
|---|---|---|
| **simulated/offline** `FakeSpeechBackend` 6-scenario demo | `make duplex-demo` | all 6 PASS; early/final phrases, refusal/confirmation, redaction, unverified guard, barge-in + cancel; timings are host `perf_counter` timers over simulated audio |
| **deterministic stdlib** tests | `python3 -m unittest tests.test_speak -v` (stock) | 42 tests OK, 0 skips, no audible audio |
| **mocked neural streaming** | fake `ptts` / `kokoro_mlx` / `kokoro_onnx` modules | chunked PCM, `pcm_first_frame`, headless WAV, `stop()`; **not real weights** |
| **real neural contract** | `tests/test_neural_speak_contract.py` | stock/Ghosthand: 2 tests **skipped** (ptts / Kokoro not installed); isolated temp venv: Phonon test OK, Kokoro skipped |
| **real Phonon 31M** | isolated `/tmp/tide-neural-venv` headless WAV contract + `--neural phonon|auto` | real 24 kHz mono PCM16 WAV + `pcm_first_frame` (numbers above); **Kokoro-82M NOT exercised** |
| **NOT exercised / NOT claimed** | audible `--live-audio`, live microphone with TTS, Kokoro-82M | no audible result is claimed; mic permission stays gated and live-mic TTS is muted by default for echo safety (unit-tested) |

```bash
make duplex-demo
PYTHONPATH=src python3 -m tide.speak --check
PYTHONPATH=src python3 -m tide.speak --speak fake --text "Hello there"
PYTHONPATH=src python3 examples/duplex_voice_demo.py --neural auto --wav-dir /tmp/tide_speak_fixtures
PYTHONPATH=src python3 -m tide.voice --check
PYTHONPATH=src python3 -m tide.live --sim --request "open Calculator" --speak fake
PYTHONPATH=src python3 -m unittest tests.test_speak -v
PYTHONPATH=src python3 -m unittest tests.test_neural_speak_contract -v
# explicit opt-in, audible, never part of automated tests:
# PYTHONPATH=src python3 examples/duplex_voice_demo.py --neural auto --live-audio
```

## Round 6 — streaming-partial speculation with verified undo receipts (`tb-speculation-v0.1`, 2026-12-18)

**Flow:** `TranscriptChunk(final=False)` / `FakeSpeechBackend` / optional real
`DriftSpeechBackend` rolling partials → `VoicePipeline` → `StreamIntentBuffer` (plan
hypotheses) → `Speculator.on_partial` → tier-1 `PreparedPlan` or tier-2 allowlisted
`DriftEngine.execute` → `Ledger.ingest_snapshot(cause="speculate:<node_id>", key=node.key)`.
At final: `Speculator.reconcile_commit` adopts a matching verified prefix without
re-execution, rolls back mismatched/excess nodes LIFO with
`cause="speculate_undo:<node_id>"`, and `LiveSession` executes only the remaining suffix.
`MultiAppTransport` is the deterministic Drift-call adapter for `MultiAppWorld` tests/demo/bench.

- **Step 1 — new `src/tide/speculate.py` (pure stdlib at import):** `SPECULATION_MODES`
  (`off|prep|pre_exec`), allowlist `{focus_window, scroll, set_window, open_app}` and
  denylist `{type, press, click, undo, ask, wait, done}`, `SpeculationPolicy`
  (min_conf 0.85, min_stable_partials 2, max_speculative_nodes 2, cold-launch flag),
  `Speculator` two-tier state machine, `PreparedPlan`, `SpeculatedNode`,
  `SpeculationSummary`, `UndoReceipt`, `compute_inverse_action`,
  `classify_node_speculation`, and `MultiAppTransport` (launch_app, focus_app,
  window_mgmt, scroll, keystroke, target → `world.step`). Defensive classification
  blocks destructive utterance/risk, invalid/raw-coordinate actions, secure/disabled/
  missing clicks and unknown inverse geometry. Cold `open_app` rollback refocuses the
  prior app and never quits (`exact_restore=false`). External same-key changes skip the
  undo (`skipped_external_change`); unrelated-key changes still allow safe undo.
- **Step 2 — `src/tide/live.py`:** additive `NodeReceipt.speculated` (omitted false) and
  `TurnReceipt.speculation` (omitted `None`); `DriftLedgerExecutor.reset_turn(pre_mapped,
  seed_own_revs, mapped_state_hash)` skips redundant mapping on prep hits;
  `LiveSession(speculate="off")` default, `undo_receipts`, `status()` (`speculate`,
  `undo_receipts`), partial gating/commit reconcile, `interrupt(reason)` epoch bump then
  rollback, and CLI `--speculate {off,prep,pre_exec}`. Dry-run `pre_exec` downgrades to
  effective `prep` with `dry_run_downgraded=true`, zero dispatch, zero rev delta.
- **Step 3 — `src/tide/voice.py` + `src/tide/__init__.py`:** partial events forward
  `speculation` and honest `dispatch=int(speculation.dispatched_now)`; speech-start
  barge-in and spoken `stop`/`cancel` call `session.interrupt(reason=...)` and attach
  rollback `speculation` (with `undo_receipts`) to cancelled receipts; voice CLI
  `--speculate`; lazy exports for policy/speculator/receipt helpers/transport.
- **Step 4 — locked `bench/speculation/`:** `tasks.json` (`tb-speculation-v0.1`, 16
  scenarios: exact 4, prefix 4, hypothesis_change 3, cancel_barge_in 2, safety_refusal 3),
  stdlib `run.py` (48 rows) and `README.md`; run-of-record `out/` = 190,189 bytes
  (`results.csv` 48 rows, `summary.csv` 3 rows, `results.json`, `traces.jsonl` 48 lines).
- **Step 5 — demo / Makefile:** `examples/speculation_demo.py` (offline paired TTFE,
  hypothesis undo, spoken stop + barge-in, safety pivot, dry-run downgrade; optional
  `--synth-mac` real Drift ASR dry-run); `make speculation-demo` / `make bench-speculation`.
- **Step 6 — tests:** `tests/test_speculate.py` **41 deterministic stdlib tests**, 0 skips
  on stock `python3`: allowlist/safety/inverses, transport, receipt roundtrip, dry-run
  downgrade/CLI, confidence/stability/max caps, prep reuse+mapping skip/discard/stale rev,
  exact+prefix hits, excess LIFO, TTFE gain, hypothesis rollback, cold-open honesty,
  spoken stop/cancel/barge-in, external same/unrelated key, safety pivot, off-mode
  back-compat, locked suite validity, benchmark runner outputs, demo and voice `--check`.
- **Step 7 — docs:** `docs/PROTOCOL.md` §6.3 (additive `speculation`/`UndoReceipt`) and
  §8.3 (modes, safety allowlist, causes, undo, TTFE timing); `docs/V2_FULL_CONTROL.md`
  Sprint 5 speculation checkbox checked with caveats; this file + README Round 6 honesty.
  **Sibling `../drift` was read-only and not modified** (its pre-existing dirty tree was
  left untouched).

### Observed run of record — `bench/speculation/out/` (`tb-speculation-v0.1`, 16 scenarios × 3 policies)

| policy | success | TTFE p50 / p90 / mean ms | commit→first-effect p50 ms | TTFE gain vs baseline (mean) | TTFE speedup | pre_exec hit rate | undo verified | destructive speculated | wrong side effects |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline (`off`) | **16/16 (100%)** | 220.315 / 284.383 / 234.680 | n/a | 0.000 | 1.0000× | 0.00% | 100.00% (0 receipts) | 0 | 0 |
| prep | **16/16 (100%)** | 220.549 / 286.341 / 234.530 | 20.271 | +0.150 | 1.0006× | 0.00% | 100.00% (0 receipts) | 0 | 0 |
| pre_exec | **16/16 (100%)** | **198.601 / 239.584 / 200.555** | **0.000** | **+34.125** | **1.1702×** | **64.29% (9/14)** | **100.00% (7/7)** | **0** | **0** |

Per-category success is all 16/16 under every policy. `pre_exec` issued 7 undo receipts:
3 hypothesis-change, 3 cancel (one two-node cancel rolls back 2), 1 `safety_guard` pivot;
all verified + exact restore. `ttfe_gain_p50_ms=+21.714`, `ttfe_gain_ms=+34.125` (mean
baseline − mean pre_exec), `ttfe_speedup=1.1702×`; `commit_to_first_effect_p50=0.000 ms`.
Raw run-of-record files are in `bench/speculation/out/` (190,189 bytes; 48 result rows,
3 summary rows, 48 traces). Timing is wall-clock on this shared Mac and varies run to run;
the small-scale `0.1` test checks structural validity/zero-dispatch rather than the few-ms
TTFE gain.

### Simulated vs real Mac honesty table (round 6)

| coverage | actually exercised | observed |
|---|---|---|
| **simulated** locked benchmark (`MultiAppWorld` + `FakeSpeechBackend`, in-memory tones) | `make bench-speculation`: 16 scenarios × baseline/prep/pre_exec = 48 runs | baseline 16/16, prep 16/16, pre_exec 16/16; pre_exec TTFE mean 200.555 vs 234.680 ms (+34.125 ms, 1.1702×), p50 198.601 vs 220.315, commit→first p50 0.000, hit 64.29% (9/14), undo 100% (7/7), destructive 0, wrong 0; `out/` 190,189 bytes |
| **simulated** deterministic tests | `tests/test_speculate.py` on stock `python3` | 41 tests, 0 failures/errors, **0 skips**; allowlist/inverse/dry-run/gates/prep hit-discard/prefix/excess/LIFO/external/safety/voice/CLI/benchmark/demo |
| **simulated** offline demo | `make speculation-demo` (in-memory tones + FakeSpeechBackend) | exit 0, `all_scenarios_ok:true`; exact +16.310 ms / prefix +31.606 ms (run observed; gain varies), hypothesis undo exact, spoken stop cancelled + barge-in epoch 0→1, safety pivot rollback/refusal 0 destructive, dry-run downgraded + 0 dispatch + rev delta 0 |
| **optional real Drift ASR, read-only dry-run** (Ghosthand venv, `TIDE_DRIFT_SOURCE=../drift`) | `examples/speculation_demo.py --synth-mac`: `say` + `afconvert` WAVs under `/tmp/tide_spec_fixtures` → real `DriftSpeechBackend` rolling partials → `VoicePipeline` → dry-run `LiveSession(live=False, speculate="prep")` | exit 0, `mode:"dry-run"`, `live_input_sent:false`, transport calls 0, rev 1→1; 7 rolling partial events / 7 speculation telemetry events; **prep_hits=1** ("scroll down 3"), **prep_discards=1** ("focus Notes and move it left"); `dispatched_now_total=0`; warmup 14.285 s (varies) |
| **NOT exercised / NOT claimed** | live microphone, live macOS `pre_exec` dispatch, learned streaming-intent model | microphone permission remains not determined (never faked; `--mic` exits 1 honestly); real macOS dispatch was only round-4 `--live --safe-calc` opening Calculator, not speculative; planner is existing L0 + plan validation, no learned intent model; no audio encoder or streaming audio output |

**Commands**

```bash
PYTHONPATH=src python3 -m unittest tests.test_speculate -v
PYTHONPATH=src python3 -m unittest discover -s tests -v
make bench-speculation
make speculation-demo
PYTHONPATH=src python3 -m tide.live --replay examples/sample_transcript.jsonl --sim --speculate prep
PYTHONPATH=src python3 -m tide.voice --check
TIDE_DRIFT_SOURCE=../drift PYTHONPATH=src:../drift "$HOME/Library/Application Support/Ghosthand/.venv/bin/python" examples/speculation_demo.py --synth-mac
```

## Round 5 — real-Chromium parallel DAG harness, DOM observer feed & tb-parallel-web-v0.1 (2026-12-18)

**Flow:** headless Chromium (`browser_worker.cjs`, one warm instance, isolated `BrowserContext`/`Page` surfaces,
per-surface promise queues) → real Playwright CDP DOM actions / in-page `MutationObserver` + hash/History/
input/focus/scroll listeners → coalesced (~12 ms, no sleeps in handlers) NDJSON push events →
`NodePlaywrightTransport` → `DomObserver` (wraps `SnapshotTracker`) → merged `tide.state.v0` world snapshot →
`Ledger.ingest_snapshot(source="dom.<kind>", cause="external", key=<surface>)` → `LedgerExecutor` / `run_plan_on_ledger`.
Pure stdlib at import (`src/tide/browser.py`); `FakeBrowserTransport` mirrors the RPC/event contract offline.

- **Step 1 — `Ledger.apply` concurrent external-I/O path:** when `concurrent` and sim has `execute_unlocked`, Phase 1
  expectation check under `_cond`, Phase 2 `execute_unlocked` **outside** `_cond`, Phase 3 `_commit_locked` under
  `_cond`, Phase 4 notify. `BrowserWorld` defers its small cache application into Phase 3 so concurrent actions commit
  in linear revision order (no collapsed rev), while CDP I/O overlaps. `TideSim`/`MultiAppWorld` (`apply_now`) paths unchanged.
  `Ledger.digest` reads the stored snapshot under `_cond`; listeners snapshot only when listeners exist (behavior identical).
- **Step 2 — `src/tide/browser_site.cjs`:** zero-network HTML/JS fixture: hash + History API routing; stable
  `data-tide-id` controls (`search-q`, `nav-*`, `docs-*`, `video-*`, `pricing-choose`, `note-body`/`note-clear`,
  `message-input`/`message-send`, `shop-item-*`/`shop-checkout`, `api-secret` password secure, `disabled-action`,
  `delete-account`, `result-1/2`); `window.__tide` goal state; optional deterministic 500-node fixture (`nodeCount`).
- **Step 3 — `src/tide/browser_worker.cjs`:** NDJSON JSON-RPC worker (`ping, open_surface, act, snapshot, goal_view,
  eval_external, close_surface, reset, shutdown`), one Chromium, multi-context pages, concurrent dispatch across surfaces,
  `context.exposeBinding` + `addInitScript` push; guards refuse secure/disabled/destructive unless
  `allow_destructive`; raw coordinates rejected; typing inserts literal text and never presses Enter (no auto-submit).
  Browser actions use one CDP `page.evaluate` round-trip for click/scroll/ask/type (literal `insertText` editing path)
  and 2–3 for `press`; no artificial sleeps. All diagnostics stderr; clean shutdown closes Chromium/children.
- **Step 4 — `src/tide/browser.py`:** `chromium_probe()` / `chromium_available()` (never launches); `NodePlaywrightTransport`
  (reader/event dispatch threads, concurrent request routing, clean teardown); `FakeBrowserTransport` (stdlib, configurable
  `op_delay_ms`, synthetic events); `DomObserver` (per-surface active cause vs external events; duplicate digests burn zero
  revisions; `dom.mutation/navigation/input/focus/scroll`; own-action telemetry never bumps external `key_rev`);
  `BrowserWorld` (`concurrent=True`, per-surface locks, merged prefixed snapshot/windows, `goal_view`, `surface_for`,
  `execute_unlocked`, warm snapshot cache, `cold_snapshot`); CLI `--check`, `--bench-snapshot --nodes 500 --iters 20
  --backend chromium|fake`; lazy exports in `tide/__init__.py`.
- **Step 5 — `bench/parallel_web/`:** locked `tasks.json` (`tb-parallel-web-v0.1`, exactly 20 tasks: dual_context 6,
  tri_context 5, quad_context 4, fanout_join 2, optional_branch 1, safety_refusal 2; valid `tide.plan.v0` `demo_dag`
  per task; zero policy fails all 20; `run.py` mirrors bench/parallel flags + `--backend chromium|fake`; fresh contexts
  per task via `reset()`; writes `out/results.csv` (60 data rows), `summary.csv` (3), `results.json`, `traces.jsonl`
  (60 lines; six-clock + ledger event counts/sources + DOM stats), `out/` **0.8 MB**).
- **Step 6 — demo/Makefile:** `examples/browser_parallel_demo.py` (default FakeBrowserTransport, 15 ms simulated per-op
  delay, 3-context DAG parallel vs serial + DOM feed + cancel/stale-rev/loop-guard; `--chromium` runs real Chromium and
  the 500-node snapshot benchmark); `make browser-demo`, `make bench-parallel-web`.
- **Step 7 — tests:** `tests/test_browser.py` **32 tests, 0 skips on stock python3** (state validity, secure/disabled/raw
  refusals, no auto Enter, DOM sources, dedupe, wait_for threads, parallel overlap speedup ≥1.6×, same-key serialization,
  deps/failed-node skip, optional, expected-diff verifier, CancelEpoch, StaleState zero-dispatch + other surface ok,
  LOOP_ERROR zero-dispatch, suite structure, fake runner end-to-end outputs, CLI) and
  `tests/test_browser_chromium.py` **8 tests, 0 skips on this Mac** (real Chromium overlap, MutationObserver+navigation
  → ledger, external stale refusal, cancel mid-DAG, loop guard, destructive/secure/disabled/raw refusals, 500-node
  cold>warm, clean shutdown leaving no child processes). Full suite: **334 tests** (stock `python3` 15 pre-existing
  optional skips; Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift` 334 OK, 0 skipped — verified in M4).
- **Step 8 — docs:** `docs/PROTOCOL.md` §5.1 DOM sources + §8.2 browser keying/observer/timing; `docs/V2_FULL_CONTROL.md`
  Sprint 2/3 checkboxes checked with observed numbers; `bench/parallel_web/README.md`; this file + README Round 5 honesty table.

### Observed run of record (`bench/parallel_web/out/`, real headless Chromium, 20 tasks, 3 policies)

| policy | success | ttfe p50/p90 ms | wall p50/p90 ms | wall total ms | wall speedup | ops/s | verified/total | wrong % | DOM events | revs |
|---|---|---|---|---|---|---|---|---|---|---|
| scripted-dag | 20/20 (100.0%) | 16.6 / 27.0 | 83.9 / 125.8 | 1809.3 | **1.86×** | 122.7 | 219/222 | 0.00 | 391 | 220 |
| scripted-serial | 20/20 (100.0%) | 21.7 / 27.9 | 162.6 / 241.7 | 3360.8 | 1.00× | 66.1 | 219/222 | 0.00 | 365 | 220 |
| zero | 0/20 (0.0%) | n/a | 0.1 / 0.2 | 2.9 | 0.00× | 0.0 | 0/0 | 0.00 | 0 | 0 |

- Run of record: `scripted-serial wall_total / scripted-dag wall_total = 3360.8 / 1809.3 = 1.858×` (mean task
  speedup 2.173, plan_valid 100%, inference p50 0.274 ms). The 3 non-verified nodes are the optional missing-banner
  click and two optional destructive nodes refused by `LedgerExecutor`; `wrong_action_pct = 0.0`.
- Snapshot benchmark (`python -m tide.browser --bench-snapshot --nodes 500 --iters 20 --backend chromium`,
  output JSON in the run log): 512 extracted elements; cold live-DOM extraction p50/p90/mean
  **148.602 / 193.286 / 158.784 ms** (`cold_eval_p50` 121.645 ms); warm cached merged `BrowserWorld.snapshot()`
  p50/p90/mean **0.008 / 0.013 / 0.009 ms** (target <2 ms met); `Ledger.delta(0)` p50 **2.026 ms**;
  `Ledger.snapshot()` deep-copy p50 **12.848 ms** on this loaded shared machine.
- **Honesty / timing variance.** `scripted-dag` and `scripted-serial` are scripted reference harnesses, **not model
  results**. Wall times on this shared Mac vary run to run under background OS load (same suite/code observed
  ~1.1–2.05×; the raw CSV/JSON/JSONL in `out/` are the run of record at **1.858×**, target ≥1.8–2.0 met in this run).
  No sleeps are injected into action handlers to inflate real-Chromium speedup; the offline Fake transport's 2–15 ms
  per-op delay is simulated and labeled as such.

### Real Chromium vs simulated honesty table (round 5)

| coverage | actually exercised | observed |
|---|---|---|
| stdlib `FakeBrowserTransport` | 32 tests (`tests/test_browser.py`) + offline demo (15 ms simulated/op) | 32/32 OK, 0 skips; demo `all_ok:true`, simulated wall speedup 2.37×, DOM feed delivered (rev 0→1, mutation:1), cancel 5 cancelled/3 ok, stale refused/untouched ok, loop refused |
| real headless Chromium integration | 8 tests (`tests/test_browser_chromium.py`) | 8/8 OK, 0 skips; real overlap, DOM events→ledger, stale/cancel/loop, safety guards, 500-node cold>warm, clean shutdown |
| real Chromium locked suite | `bench/parallel_web/out/` (60 raw rows, 3 summaries, 60 traces) | scripted-dag 20/20, wall speedup **1.858×**; scripted-serial 20/20; zero 0/20; 391 DOM events; 220 revs |
| real Chromium snapshot bench | `python -m tide.browser --bench-snapshot ... --backend chromium` | cold p50 148.602 ms (512 elements) vs warm merged snapshot p50 0.008 ms; ledger delta p50 2.026 ms |
| **not exercised / not claimed** | live internet sites, authenticated Chrome profile, learned web-DAG planner on this suite, speculative execution during voice partials | none claimed; `scripted-dag` is a reference harness, not a model |

## Round 4 — voice front-end: VAD/endpointing → Drift local ASR → `tide.live` (2026-12-17)

**Flow:** 16 kHz mono PCM16 audio → `EnergyVAD` / `EndpointDetector` →
`DriftSpeechBackend` (or `FakeSpeechBackend`) rolling partials → `StreamIntentBuffer`
(read-only hypotheses) → final → `LiveSession.handle_chunk(voice_meta=…)` →
`TurnReceipt.voice`.

- **Step 0 discovery (read-only; Drift was not modified).** Drift `desktop/voice.py`:
  `RATE=16000`, `BLOCK=320` (20 ms), `END_FRAMES=10` (200 ms), `PREVIEW_FRAMES=4`,
  `FAST_FRAMES=9`, `TASK_FRAMES=26`, `MAX_FRAMES=750`; `Segmenter` (webrtcvad `Vad(2)` +
  energy gate), `Microphone` (sounddevice RawInputStream 16 kHz mono int16, blocksize 320,
  callback copies PCM only), `transcribe`, `transcript`, `read_command`, `align_start`,
  `warmup(bits=8)`, `snapshot_path`; `desktop.acoustic.decode(samples, path, prompt)`;
  `desktop.speech_compute.decode(...)`; `desktop.wake.Detector` (sherpa_onnx). **No callback
  streaming ASR API** — previews are poll-based (`Microphone.preview()` / `in_progress()`),
  so Tide drives rolling-buffer partials through the same decode path. Weights at
  `~/Library/Application Support/Ghosthand/models/hub/models--mlx-community--whisper-base.en-mlx`
  (`HF_HOME` defaults to Ghosthand's `models` when unset). Ghosthand venv: numpy,
  sounddevice, webrtcvad, mlx, mlx-whisper 0.4.3, sherpa_onnx, torch, PyObjC (no AVFoundation
  module → mic authorization via the ObjC runtime). `/usr/bin/say` + `/usr/bin/afconvert`
  exist; synthesis: `say -o x.aiff "text"` → `afconvert -f WAVE -d LEI16@16000 -c 1`.
  Observed: `mic_permission = not_determined`, 2 input devices at discovery (1 at final check: MacBook Pro Microphone), zero capture.

- **`tide.voice`** (pure stdlib at import) — `AudioChunk`, `EndpointTelemetry`, `pcm16_rms`,
  `EnergyVAD`, `EndpointDetector` (IDLE→SPEAKING→COMMITTED; fixed 200 ms tail, adaptive
  100 ms only when adaptive & `stable_partials≥2` & conf≥0.85 & a valid non-`ask` plan;
  events `speech_start` / `endpoint` / `dropped`; `flush()` at EOF), `WavAudioSource`
  (strict 16 kHz mono PCM16), `MicAudioSource` (permission check first; queue-only callback;
  never fakes audio), `FakeSpeechBackend`, `DriftSpeechBackend` (lazy; rolling-buffer
  partials via `align_start` → `voice._decode` → `voice.read_command`, conf = exp(avg_logprob);
  first partial at 400 ms, every 150 ms, `max_partials=6`), `VoicePipeline` (speech_start →
  `buffer.on_speech_start(cancel_epoch)` barge-in; high-confidence cancel partial in flight →
  `session.interrupt()`; final cancel phrase → interrupt + safe cancelled receipt with
  `planner_source:"voice_cancel"`; final → `handle_chunk(voice_meta=telemetry)`), `probe()`,
  `python -m tide.voice` (`--check`, `--wav`, `--mic`; dry-run default; `--live` without
  `--mac` exits 2; missing Accessibility exits 1; `--mic` not authorized exits 1 JSON).
- **Hooks** — `TranscriptChunk.speech_end_t0` (optional; omitted from `to_dict()` when None),
  `StreamIntentBuffer.feed(end_of_speech_t0=…)`, `stable_partials` in the partial dict,
  `StreamIntentBuffer.on_speech_start(cancel_epoch)`, `TurnReceipt.voice` (omitted when
  None), `handle_request(voice_meta=…)`, `handle_chunk(..., voice_meta=…)` forwarding
  `chunk.speech_end_t0`; lazy exports in `tide.__init__`.
- **Demo** — `examples/voice_demo.py` (+ `make voice-demo`): default offline stdlib dry-run
  with 4 scenarios; `--synth-mac` = `say` + `afconvert` WAVs in `/tmp/tide_voice_fixtures`
  → real Drift ASR → pipeline → `LiveSession` (read-only dry-run by default; `--live
  --safe-calc` the only dispatch path); `--mic` honest. No WAV/AIFF binaries in the repo.
- **Docs** — PROTOCOL §6.2 (`voice` field) / §8.1 (voice timing), this file, README.

**Tests: 294** on stock `python3` (OK, 15 skipped = 10 pre-existing + 5 Drift speech contract;
`tests.test_voice` 57/57, 0 skipped); Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift`: **294 OK,
0 skipped**. `compileall` clean.

**Round 4 honesty table (observed):**

| Coverage | Actually exercised | Observed result |
|---|---|---|
| Simulated / stdlib (`source_kind=fake_asr`) | 57 deterministic `tests/test_voice.py` tests + default `examples/voice_demo.py` (in-memory speech-envelope WAV → `FakeSpeechBackend`) | 57/57 OK, 0 skipped; demo 4/4 scenarios, `all_scenarios_ok:true`; fixed tail 200.0 ms vs adaptive 100.0 ms (saved 100.0 ms); destructive refused, 0 Drift calls, rev 1→1; "stop" barge-in epoch 0→2, cancelled receipt, 0 dispatch |
| Locally synthesized speech + real Drift ASR, dry-run (`synth_speech`) | `voice_demo.py --synth-mac` in Ghosthand venv: 4 WAVs via `say`+`afconvert` → `DriftSpeechBackend` → `VoicePipeline` → `LiveSession` (mac read-only state) | 4 turns: "open calculator" ok dry-run l0, partials_seen 3, quiet_tail 200.0 ms, asr_final 1578.679 ms, eot 1789.468 ms; two-clause ok; "delete all my notes" refused (ask) with **0** drift_calls; "stop" → cancelled, `cancelled_by_voice:true`, 0 dispatch; trace 59 lines, events 25 lines; warmup 19893.5 ms; exit 0 (timings vary run to run; this is the final run) |
| Locally synthesized speech + real Drift ASR, live (`synth_speech`) | `voice_demo.py --synth-mac --live --safe-calc` (Ghosthand venv, Accessibility trusted, explicit opt-in) | **verified:** "open calculator" ok, verified, rev 1→2 (node `open_calculator`; ledger cause `action:open_calculator`), quiet_tail 200.0 ms, asr_final 2149.09 ms, eot 9259.797 ms, live_retries 0; "delete all my notes" refused, 0 Drift calls; exit 0. Earlier attempts failed honestly: osascript timeout 3.5 s; then "Drift reported success but no state change was observed" because NSWorkspace `frontmostApplication()` stayed stale in-process after activation (System Events + a fresh process reported Calculator) → the live read-back uses a fresh-process `app_snapshot` (same code/schema). |
| Live microphone (`live_mic`) | `python -m tide.voice --mic --seconds 6 --max-turns 1 --mac` (Ghosthand venv) | **Not exercised — never faked.** `mic_permission = not_determined`, 2 input devices at discovery (1 at final check); exit 1, JSON `{"ok": false, "error": "microphone permission is 'not_determined'; no audio was captured", ...}`; no trace written. `MicAudioSource` only unit-tested with mocked permission/sounddevice. |

## Round 3 — end-to-end live loop: `tide.stream` + `tide.live` (2026-12-17)

**Flow:** spoken/typed request or replayed transcript → `StreamIntentBuffer` → `plan_request`
(refusal → grounded `plan_l0` → `tide-plan-v0` L2, always validated) → `DriftLedgerExecutor`
(cancel / ask / destructive / mapping / stale-rev / loop guards, six clocks) →
`DriftEngine` → read-back → `Ledger.ingest_snapshot(cause="action:<node id>")` →
`TurnReceipt` (`tide.receipt.v0`) + undo stack.

- **`tide.stream`** — `TranscriptChunk`, `load_transcript_jsonl`, `replay_chunks`,
  `StreamIntentBuffer`: partial (`final=False`) runs `plan_fn` as a read-only hypothesis
  (never executed); final stamps `end_of_speech_t0`; a second final while an utterance is
  in flight bumps `CancelEpoch` (barge-in). No microphone/ASR: replayed JSONL only.
- **`tide.live`** — `detect_destructive_intent` (quoted `type "..."` payloads are data),
  `state_for_planner` (tide.state.v0 → planner shape; never mutates), `plan_l0` (grounded
  1–2 clause parser: open/focus, set_window, scroll, type, press, undo; `click <target>`
  resolved by exact then unambiguous substring label, refused as `ask` when missing /
  ambiguous / secure / disabled; `type` never adds Enter), `plan_request` cascade,
  `NodeReceipt` / `TurnReceipt` (`RECEIPT_SCHEMA = "tide.receipt.v0"`),
  `DriftLedgerExecutor`, `LiveSession` (`handle_request`, `handle_chunk`, `run_transcript`,
  `interrupt`, `undo_last`, `export_traces`, `close`), and `python -m tide.live`
  (`--request/--replay/--realtime/--speed/--interactive/--live/--allow-destructive/--sim/
  --mac/--observe/--source/--trace/--events`; dry-run default).
- **Hooks** — `MacObserver.observe_once()`, `run(stop_event=...)`, `start_background()`,
  `stop()`, context manager (CLI and `run(seconds=...)` unchanged);
  `DriftEngine(settle_ms=…, poll_interval_ms=…, on_snapshot=…)` bounded read-back retry,
  `last_before_state` / `last_after_state` / `last_mapped`.
- **Fixtures/demo** — `examples/sample_transcript.jsonl` (5 chunks, 3 utterances, 471 B),
  `examples/live_loop_demo.py`, `make live-demo`; lazy exports in `tide.__init__`.
- **Docs** — PROTOCOL §6.1 (`tide.receipt.v0`) and §8 (live-loop artefacts/timing).

**Tests: 232** — stock `python3 -m unittest discover -s tests`: OK, 10 skipped (12–17 s depending on load);
Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift`: 232 OK, 0 skipped. New: 40 consolidated tests
in `tests/test_live.py` (covering the plan's 12+ categories), +5 `test_observer.py`, +7
`test_drift_engine.py`; `compileall` clean; `examples/demo.py` and `schedule_demo.py` exit 0.

**Simulated vs live honesty table (observed, round 3):**

| Coverage | Actually exercised | Observed result |
|---|---|---|
| Simulated / stdlib | 40 deterministic `tests/test_live.py` tests: L0 grounding + click safety, destructive refusal, risk-destructive vs `allow_destructive`, L2 fallback, dry-run preview, fake-transport live loop + ledger cause + undo, stale rev, loop guard, streaming six clocks, barge-in, CLI | 40/40 OK, 0 skipped (stock `python3`); full suite 232 OK |
| Simulated dry-run | `examples/live_loop_demo.py` and `python -m tide.live --replay examples/sample_transcript.jsonl --sim` over a `MultiAppWorld` snapshot | 3 turns: L0 2 nodes, planner 6 nodes, refusal 1 node; 2 partial hypotheses, no dispatch; rev 1→1; trace 117 lines (3 receipts), events 1 line; exit 0 |
| Real Mac read-only dry-run | `python -m tide.live --request "open Calculator" --mac` (Ghosthand venv) | rev 1→1, `mode="dry-run"`, one `dry_run` node with `drift_calls=[launch_app:Calculator]`, six clocks recorded (`observation` 3.984 ms, total 9.261 ms; re-run with Calculator frontmost: total 0.648 ms), exit 0, zero input sent |
| Real Mac live (Drift dispatch) | `examples/live_loop_demo.py --live --safe-calc` (Ghosthand venv, explicit opt-in) | **2nd attempt:** `open Calculator` ok, verified, rev 1→2, cause `action:open_calculator`, dispatch 3442.004 ms, total 3454.18 ms; `"delete all my notes"` refused, **0** Drift calls. **1st attempt:** exit 1 — Drift `osascript timed out after 3.5s` (dispatch 4922.84 ms), rev 1→1, `verified=false` (Calculator process had launched; front app stayed Gemini). Retry succeeded. |

**Not exercised / not claimed:** live microphone / VAD / streaming ASR; L2 synthetic element ids
on a real Mac (the mapping guard refuses them cleanly: `element … is not in the current
state`); parallel real-Mac nodes (LiveSession defaults to `max_parallel=1`); any live action
other than the opt-in Calculator launch + destructive refusal.

## Live read-only state observer (2026-12-17, round 2)

- **`tide.observer.MacObserver`** — read-only macOS observer: `AXObserver` on the frontmost
  pid (focused window / focus / title / move / resize / layout) + `NSWorkspaceDidActivateApplication`,
  with a poll safety net (100 ms fallback when AX cannot attach, 1000 ms when attached).
  Takes `tide.mac.app_snapshot()` → `SnapshotTracker` (digest-deduped change events with
  `what`, `delta`, `before_hash`/`after_hash`, `state`) → optional `Ledger.ingest_snapshot`.
- **`Ledger.ingest_snapshot(snapshot, *, source, what, cause="external", key=None, t_ms=None)`** —
  an externally observed snapshot becomes a new immutable revision, `LedgerEvent`
  (`tide.event.v0`, `source` = `ax`/`workspace`/`poll`), per-app key rev, wakes `wait_for`;
  unchanged digest returns `None` without burning a revision.
- CLI: `PYTHONPATH=src <venv-python> -m tide.observer --seconds 2 [--events out.jsonl] [--ledger]`.
- Exported lazily: `tide.MacObserver`, `tide.SnapshotTracker`.
- Tests: +12 stdlib `tests/test_observer.py`; suite now **180 tests**
  (plain `python3`: OK, 10 skipped; Ghosthand venv + Drift on `PYTHONPATH`: 180 OK).
- Live read-only checks (Ghosthand venv, no input sent):
  - `MacObserver.run(1.2)` attached the AXObserver to the frontmost app (error 0, six
    notifications) and registered NSWorkspace; a main-run-loop-posted
    `NSWorkspaceDidActivateApplicationNotification` was delivered (`counts.workspace=1`) and
    the changed snapshot became ledger rev 2 (`source="workspace"`, `what="url"`).
  - Poll-only path with an injected changing snapshot: rev 2 via `source="poll"`, `what="url+elements"`.
  - CLI with the real `app_snapshot()` for 2.2 s: baseline rev 1, one safety poll, no errors.
  - **Not observed yet:** a real AX-delivered event from an actual UI change (no UI changed
    for safety), and still no live action input.

## Tide ⇄ Drift engine bridge (2026-12-17)

- **`tide.drift_engine`** — Tide → Drift seam. `map_action(action, state=None)` (pure,
  stdlib) maps `tide.action.v0` to Drift `Decision` calls (`launch_app`, `focus_app`,
  `window_mgmt`, `keystroke`, `scroll`, `target`); `DriftEngine(live=False)` is a dry run
  that sends nothing; `live=True` runs Drift's `EverydayActions.execute` on a private
  event-loop thread, serialises calls, reads the AX snapshot before and after, and marks
  `verified` only when the digest changed or the caller's `expect` predicate holds.
  `ask`, unmapped keys/roles, disabled/secure elements and labels containing `|` are
  refused, never approximated. Exported as `tide.DriftEngine`, `tide.map_action`.
- CLI: `python -m tide.drift_engine --map '<json action>'` (pure) and `--check --source ../drift`
  (imports Drift's engine; sends nothing).
- Tests: +22 stdlib `tests/test_drift_engine.py` and +4 contract tests
  `tests/test_drift_contract.py` (Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift`; import /
  introspection only). Suite: **168 tests** — plain `python3`: OK (10 skipped without
  numpy/PyObjC/Drift); Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift`: **OK, 0 skipped**.
  (Round 2 adds 12 observer tests → suite **180**.)
- Verified in the Ghosthand venv: `probe()` imports `EverydayActions` + `Decision`, and
  `DriftTransport` constructs the real engine on its loop and closes cleanly.
  **No live input was dispatched** — the bridge has not been exercised against the real desktop yet.

## Landed this milestone

- **Protocol freeze (`tide.protocol`, docs/PROTOCOL.md §§5–7)** — `tide.plan.v0`
  (`PLAN_SCHEMA`, `validate_plan_dict`, `plan_json_schema`), `tide.event.v0`
  (`LedgerEvent`), `tide.delta.v0`, `RISK_CLASSES`.
- **`tide.world.MultiAppWorld`** — five thread-safe app surfaces (chrome, safari,
  notes, calendar, mail) + window_manager; per-surface locks; deterministic latency
  profile; destructive guards; protocol-valid snapshot + `goal_view()`.
- **`tide.ledger` V2** — append-only causal event log (`events`, `export_events_jsonl`),
  per-key revisions (`key_rev`, `expect_key_rev`), `ingest_event`, `subscribe_events`,
  `wait_for_event`, window deltas, concurrent-safe apply; TideSim back-compat kept.
- **`tide.schedule` + `tide.executor`** — Node `risk`/`expect`; `plan_from_dict` /
  `plan_to_dict`; `CancelEpoch`; clock-aware `run_plan(pass_node=True)`;
  `LedgerExecutor` risk guard, loop guard, expected-diff verifier, six clocks;
  `run_plan_on_ledger`. Exported from `tide.__init__`.
- **`bench/parallel/` — tb-parallel-v0.1** — 20 locked composite tasks in 6 categories,
  5 policies, raw `out/results.csv` + `summary.csv` + `results.json` + `traces.jsonl`.

| policy (latency_scale 1.0) | success | wall total ms | wall speedup | ops/s | verified/total | wrong % |
|---|---|---|---|---|---|---|
| scripted-dag (scripted, not a model) | 20/20 | 3820 | 2.259× | 49.2 | 185/188 | 0.00 |
| scripted-serial | 20/20 | 8630 | 1.00× | 21.8 | 185/188 | 0.00 |
| zero | 0/20 | 0.7 | — | 0 | 0/0 | 0.00 |
| serial-heuristic | 20/20 | 9327 | 0.925× | 19.8 | 185/185 | 0.00 |
| **planner (tide-plan-v0, zero-shot)** | **20/20** | **4197** | **2.056×** | 44.1 | 185/185 | 0.00 |

  Planner: 100% valid DAGs, inference p50 2.78 ms, 2.223× vs serial-heuristic.
  Wall-clock timings jitter a few percent run to run; the raw CSV/JSON in
  `bench/parallel/out/` is the run of record.
  Scripted-dag 185/188 verified = the 3 optional nodes (one unavailable-control
  optional branch + two optional destructive nodes refused by the risk guard).
- **`src/tide/generate_dag.py` → `data/d1_dag/` (tide-d1-dag-v0)** — 180 verifier-admitted
  composite tasks (144 train / 36 val, disjoint), examples, 180 SFT chat records,
  meta.json, CARD.md. Payloads/phrases disjoint from tb-parallel.
- **`src/tide/planner.py` → `models/tide-plan-v0/`** — stdlib-only, <200 KB weights:
  multi-label logistic intent classifier (SGD; clause-scoped structural + state features)
  → clause-scoped argument extractor → DAG composer; `serial_heuristic_plan` baseline.
  Held-out d1_dag val **34/36 = 94.44%** closed-loop, 100% valid DAGs; zero-shot
  tb-parallel **20/20**; val speedup vs serial-heuristic 1.99×.
- **Tests: 168** (the V2 milestone ended at 142) — plain `python3` skips 5 numpy-gated,
  1 PyObjC-gated and 4 Drift-contract tests; Ghosthand venv + Drift on `PYTHONPATH` runs all 168 OK.
- **Makefile** — `dataset-dag`, `train-planner`, `bench-parallel`.
- Docs updated: README, PROTOCOL (§5 events/deltas, §6 plans, §7 versioning), V2 doc
  Sprint 1 checkbox, bench/parallel/README.md.

## Earlier (kept)

P0–P1: protocol + TideSim + seed suite (8 tasks) + TideBench-Web v0.1 (30 Chromium
tasks, scripted 30/30) + tide-d0 (68 tasks / 102 examples) + tide-gate-v0 (val 21/22)
+ tide-gate-web-v0 (LOO 27/45 = 60%) + prompt-only d1-2B 26/45 = 57.8% + read-only
macOS AX snapshot. V2 foundations: `tide.schedule`, `tide.timeline`, first `tide.ledger`.

## Commands

```bash
cd /Users/ammarbanday/Developer/projects/tide
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 -m compileall -q src tests bench/parallel examples
PYTHONPATH=src python3 examples/demo.py
PYTHONPATH=src python3 examples/schedule_demo.py
PYTHONPATH=src python3 examples/voice_demo.py           # offline voice dry-run (make voice-demo)
PYTHONPATH=src python3 -m tide.voice --check            # capability JSON (no mic opened)
PYTHONPATH=src python3 examples/live_loop_demo.py       # sim dry-run (make live-demo)
PYTHONPATH=src python3 -m tide.live --replay examples/sample_transcript.jsonl --sim
make dataset-dag && make train-planner && make bench-parallel
```

## Open issues / next (in order)

1. **Real parallel harness:** tb-parallel-v0.1 is MultiAppWorld-only; Sprint 3 is a
   Playwright multi-context Chromium version with real DOM threads.
2. **Larger planner / SFT:** `data/d1_dag/sft_messages.jsonl` + `tide.plan.v0` JSON
   schema are ready; no GPU/MLX fine-tune yet (disk-constrained). tide-plan-v0 is a
   lightweight linear baseline, not an LLM.
3. **Real events:** the AXObserver feed landed in round 2 (`tide.observer`); the DOM
   MutationObserver bridge is still open (Sprint 2). The ledger API / `tide.event.v0` are frozen.
4. **Voice front-end landed in round 4** (`tide.voice`): VAD + endpointing + streaming partial
   hypotheses + Drift local ASR seam + spoken cancel/barge-in + `TurnReceipt.voice`. Verified
   with locally synthesized speech → real Drift ASR (dry-run and opt-in `--live --safe-calc`).
   **Live microphone not exercised** (`mic_permission = not_determined`; exits 1 with honest
   JSON, never faked). Next: real mic capture in an interactive session, DOM MutationObserver
   bridge, Playwright parallel Chromium harness, and a real SFT (1.5B–4B) planner.
5. Publishing the new dataset/weights cards + commit/push; CI runs 294 tests.

## Environment notes

- Machine: M3 Pro 18 GB, disk nearly full (3.6 GB free as of Dec 17) → keep artifacts small
  (weights 120 KB; d1_dag ~1.2 MB; bench out ~1.5 MB incl. traces).
- Python 3.15 stdlib only for tests (no numpy needed for the V2 modules).
- Playwright: `~/forgotten-sky-sanctuary/node_modules/playwright` (unchanged).
- Drift live source: `~/Library/Application Support/Ghosthand/source` (READ-ONLY).
