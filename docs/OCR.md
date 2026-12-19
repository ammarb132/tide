# Tide OCR v0 (`tide-ocr-v0`) — opt-in, privacy-safe synthetic text reading

**Round 24 · pure Python stdlib · synthetic 128×80 raster simulator + built-in 5×7 bitmap font · offline by default.**
`tide.action.v0` (no raw coordinates), the Round 22 `tide.pointer.action.v0` contract and the Round 23
`tide.vision.*` contract are **unchanged**. OCR lives in its own opt-in `tide.ocr.*` schema family; it
only ever *proposes* `tide.pointer.action.v0` click actions after the pointer validator, the pointer
guardrails and explicit safe-zone / secure-rect bounding-box checks accept them.

> **Honest scope.** Everything here is verified against the deterministic `OcrWorld` synthetic
> 128×80 raster (1440×900 screen, 11.25 screen px per raster px) and the built-in uppercase 5×7
> bitmap font (49 glyphs). There is **no** VLM, neural OCR, proportional/lowercase font, real
> macOS Vision.framework/ScreenCaptureKit/Quartz OCR, TCC prompt, disk screenshot, live screen
> capture or live cursor motion anywhere in tests, benchmark, demo, probe or CLI. `MacOcrAdapter`
> is lazy, double opt-in and only ever uses an injected `transport`.

## Quick start

```bash
# read-only capability probe (no capture, no TCC prompt, no OS OCR import)
PYTHONPATH=src python3 -m tide.ocr probe
# locked scenario read offline (engine only)
PYTHONPATH=src:. python3 -m tide.ocr read --scenario single_word_save
# locked scenario report with validated pointer-grid candidate actions
PYTHONPATH=src:. python3 -m tide.ocr run --scenario single_word_save
# dry-run descriptor (needs --opt-in + an allowlisted app to be "ready")
PYTHONPATH=src python3 -m tide.ocr dry-run --app CanvasApp --opt-in
# seven-case offline demo
PYTHONPATH=src python3 examples/ocr_v0_demo.py --json
# locked benchmark (30 scenarios × 5 arms, deterministic artifacts)
PYTHONPATH=src:. python3 -m bench.ocr.run --out bench/ocr/out
```

## Schemas and constants

| constant | value |
|---|---|
| `OCR_FRAME_SCHEMA` | `tide.ocr.frame.v0` |
| `OCR_CAPTURE_SCHEMA` | `tide.ocr.capture.v0` |
| `OCR_BOX_SCHEMA` | `tide.ocr.box.v0` |
| `OCR_WORD_SCHEMA` | `tide.ocr.word.v0` |
| `OCR_READING_SCHEMA` | `tide.ocr.reading.v0` |
| `OCR_RECEIPT_SCHEMA` | `tide.ocr.receipt.v0` |
| `OCR_PROBE_SCHEMA` | `tide.ocr.probe.v0` |
| `OCR_CLI_SCHEMA` | `tide.ocr.cli.v0` |
| `OCR_MODES` | `template_ocr, raw_threshold_baseline, downsample_nearest_baseline, no_lexicon_ablation, no_privacy_mask_ablation` |
| raster | 128×80 = **10,240** bytes (reuses `DEFAULT_SCREEN_WIDTH=1440.0`, `DEFAULT_SCREEN_HEIGHT=900.0` from `vision.py`) |
| history | default **8**, max **64** (`DEFAULT_MAX_HISTORY_FRAMES`, `MAX_HISTORY_FRAMES`) |
| sentinel | `SECRET_SENTINEL_FILL = 0` (reused from `vision.py`) |
| window radius / tile | 9×9 box mean, 8×8 tiles on four half-tile-offset (0/4 px) tilings |

`tide` lazily exports `OCR_*` schemas, `OCR_MODES`, `FONT_5X7`, `FONT_CHARSET`, `LEXICON`, the raster /
history defaults, `OcrPolicy`, `OcrElement`, `OcrFrame`, `OcrWorld`, `OcrBox`, `OcrWord`, `OcrReading`,
`OcrReceipt`, `OcrEngine`, `MacOcrAdapter`, `validate_ocr_policy`, `render_glyph`, `probe_ocr`.
`probe_conductor()` gained a read-only `"ocr"` key (`probe_ocr()`), wrapped in `try/except Exception`;
no other conductor default or probe changed.

`OcrPolicy` defaults are fail-closed: `opt_in=False`, `allowlist_apps=()`,
`mask_secure_regions=True`, `store_raw_frames=False` (True is rejected by `validate_ocr_policy`),
`max_history_frames=8` (1..64), `fail_closed_on_unknown_acl=True`, `use_lexicon=True`,
`min_glyph_confidence=0.60`, `min_word_confidence=0.65`, `min_contrast=18.0`, `max_candidates=8`
(1..64). Invalid policies or modes raise `ValueError` in `OcrEngine(...)`.

## Built-in font

`FONT_5X7` maps 49 uppercase glyphs — `A–Z`, `0–9` and `. , : - / ! ? $ % # + ( )` — to 7 rows × 5
columns of `#`/`.` (trimmed bitmaps are all distinct; checked by tests). `render_glyph(ch)` returns
the rows, canonicalizing lowercase to uppercase (explicit v0 scope: no lowercase glyphs, no
proportional widths, unknown characters render as a 6-px advance). Pitch is 6 raster px, line
advance 9 raster px; `render_frame` applies 5-px horizontal and 6-px vertical element padding, optional
underline/caret, then optional 3×3 low-pass blur (`center 100, orthogonal 15 each, diagonal 10 each,
/200`), contrast scale/bias (`clamp(round((v-128)*scale + 128 + bias))`), seeded LCG per-pixel noise
(±`noise_amp`) and raster-space `artifacts`. `OcrWorld` defaults: background 0, app `CanvasApp`,
window `Synthetic Window`; mutators `add_element`, `remove_element`, `move_element`,
`update_element`, `shift_scroll`, `set_background`, `to_pointer_world(safe_zones=None)`.

`OcrFrame.to_dict()` never contains pixels, text or secrets. Metadata keys containing `secret`,
`password`, `token`, `otp`, `text` or `pixels` are dropped recursively (to depth 4).
`canonical_digest()` applies `apply_privacy_mask` **first**, then hashes
`"{width}x{height}|{app}|" + masked_pixels` (SHA-256). Ground truth words/labels/secrets live only in
scenario dicts (`bench/ocr/scenarios.py`), never on `OcrFrame` or its metadata.

## Engine pipeline (`OcrEngine(policy, pointer_world=None, mode="template_ocr").read(frame, kill_switch=None)`)

1. **Fail-closed gates, in order:** `opt_in` must be `True` (`ocr_opt_in_required`);
   `privacy_acl_valid` must be `True` when `fail_closed_on_unknown_acl` (`privacy_acl_unknown`);
   `frame.app` must be on the non-empty `allowlist_apps` (`app_not_allowlisted`); frame shape /
   pixel length / screen dimensions must be valid (`invalid_frame`); every secure rect must be 4
   finite numbers with `w >= 0, h >= 0` (`invalid_secure_rect`). Refusals are receipts with
   `ok=False, status="refused"`, empty text/words/candidates, and do not touch history.
2. **Privacy mask before digest / OCR / history:** `apply_privacy_mask(frame)` (from `vision.py`)
   zeroes every secure rect with `floor(x0)-1 .. ceil(x1)+1` raster padding to
   `SECRET_SENTINEL_FILL=0`; `masked_pixels` is the returned union pixel count. With
   `mask_secure_regions=False` or mode `no_privacy_mask_ablation`, raw pixels enter OCR and
   `privacy_leaks` is the exact count of padded secure pixels in the union (0 when masked).
3. **Adaptive binarization** (pure Python, no per-pixel sorting): four overlapping 8×8 tilings
   (offsets 0/4 px) estimate a local **median** background and the maximum deviation from it;
   contrast range = max−min. A tile whose pixels cluster around its median (≥ 55 % within ±12 % of
   range) is treated as flat-fill-with-ink and uses factor **0.42**; a uniform-noise-like tile uses
   **1.5** so bounded noise never becomes ink. A pixel passes when any containing tiling satisfies
   `|v − median| ≥ max(0.45·min_contrast, factor·max_dev)` with tile range ≥ `min_contrast`.
   Partial frame-edge tiles borrow the nearest full tile's statistics. A polarity-agnostic
   flat-neighbour filter then drops halo pixels whose luma is within 22 % of a tile's max deviation
   from an adjacent non-ink pixel with similar luma (fill/background step edges, corners). This is
   a tile-median/max-deviation adaptive mask (not a per-pixel integral adaptive threshold); the
   naive downsample arm forces factor 0.42 everywhere as its contrast baseline.
4. **Blur/gradient fallback:** if the standard mask yields no accepted non-abstained word (or only
   ≤ 2 accepted characters plus an abstained fragment) the engine retries once with factor 0.42 on
   every tiling and pitch-6 glyph slicing; the fallback reading replaces the standard reading only
   when it has more accepted words (with comparable confidence) or more accepted characters with
   no lower mean confidence. Blank/noise frames produce no ink on the standard mask and never reach
   the fallback. Blur scenarios use a label whose fill is near background luminance.
5. **Cleanup:** long straight ink runs (length ≥ 12, horizontal or vertical, computed on the
   original mask and cleared as a union) are stripped as border/underline artifacts; isolated 1-px
   speckles (0 of 8 neighbours) are removed unless high-contrast (`strong`), which protects
   punctuation dots. Caret-like solid 1-px bars and solid rectangles with height ≥ 4 are rejected at
   glyph validation.
6. **Segmentation:** within the frame (or `frame.roi_rects`) rows with ink form line bands of
   height 5..10 (single text lines are 7 raster px, blurred fallback uses pitch slicing); column
   projection inside a line gives x-runs separated by ≥ 1 empty column; wide runs (≥ 9 px) are split
   at minimum-ink columns near the 6-px pitch (merged glyphs); words break at x-gaps ≥ 3 px with
   narrow trailing punctuation (slice width ≤ 3) merged back across gaps ≤ 5 px so `$49.99`,
   `98.5%`, `12:30`, `ID-8492` stay single words.
7. **Glyph normalization + matching:** a glyph is cropped to its tight ink bounding box and scored
   against all 49 trimmed 5×7 templates by resampling the crop to the template's dimensions:
   `0.6·IoU + 0.4·soft similarity` (binary overlap plus soft grayscale coverage similarity). Exact
   dimensions short-circuit on a 1.0 match; slightly enlarged crops (5–7 × 7–9 px) try tight 5×7
   sub-windows first. Glyph confidence is `clamp(0.75·best + 0.25·min(1, margin·3))` with
   `margin = best − second`; top-3 `(char, score)` hypotheses are recorded per glyph.
8. **Word confidence & calibrated abstention:** word confidence = mean glyph confidence, penalized
   ×0.55 outside stroke density 0.08..0.62 and ×0.7 outside pitch-ratio 0.55..1.25; clamped to
   [0, 1]. Glyphs below `min_glyph_confidence` or words below `min_word_confidence` are abstained
   (`text=""`, `abstained=True`); an engine `read` is `status="abstained"` (`abstained=True`,
   `ok=True`) when no non-abstained word is emitted, reason `blank_or_noise_abstain` (no raw words),
   `low_confidence_abstain` (raw words all abstained), or `secure_region_redacted` (all
   non-abstained words fell in secure regions). Other statuses: `ok`, `refused`, `error`, `dry_run`.
9. **Lexicon tie-break (primary/`template_ocr` and mask ablation only):** curated 80-word pure-alpha
   uppercase `LEXICON` (length ≥ 3). Only when `use_lexicon` is effective, the word is pure alphabetic
   with length ≥ 3, confidence ≥ `min_word_confidence + 0.08` (not abstained and not borderline),
   a lexicon word of the same length is at Hamming distance 1, and the required substituted glyph is
   in that position's top-3 with score ≥ 0.42. Never applies to digits, punctuation, codes/OTP or
   abstained words; `no_lexicon_ablation` disables it regardless of policy.
10. **Privacy-aware assembly:** secure-overlapping words are counted in `secure_chars_read` (their
    recognized character count) and their candidate is proposed only so the handoff refuses it;
    **neither their text nor their top-k hypotheses are echoed** in receipt words/text/lines
    (`secure_chars_read` is a numeric count only). Non-secure words become `OcrWord`s with
    `OcrBox(raster_bbox, bbox)`; lines are `OcrReading`s with word indices. Receipt fields:
    `schema, ok, status, reason, mode, frame_id, seq, frame_digest, abstained, text, lines, words,
    mean_confidence, confidence, masked_pixels, privacy_leaks, secure_chars_read, disk_writes,
    candidates, refused_candidates, history_len, live, dry_run, os_ocr_invoked` (+ `schema`).
    `disk_writes` is always 0; `os_ocr_invoked` is False for engine/dry-run/probe/refusal/error.
11. **Pointer-grid handoff:** for each accepted word and each non-empty line, when a pointer world
    is supplied: non-abstained word/line raster bbox center → screen center → `PointerGrid.point_to_cell`
    (16×10 over 1440×900) → nearest `POINTER_ANCHORS` anchor → `{schema: tide.pointer.action.v0,
    op: "click", cell, anchor}`. No raw x/y keys are ever present. The candidate is accepted only
    when `validate_pointer_action(action, grid)` passes, `check_pointer_guardrails(world, action,
    kill_switch=kill_switch)` allows it, and the screen bbox does not overlap any `pw.safe_zones`
    (`stop_zone_blocked` for `stop_control`/`kill_region`, else `safe_zone_blocked`) or any
    `frame.secure_rects` (`secure_region_overlap`). Valid actions/refused proposals cap at
    `policy.max_candidates` (`candidate_limit` beyond the cap). Refused candidates carry
    `allowed=False, safe=False, reason, action, bbox, valid, target_type, index` and are never
    executable. Candidate dicts contain no recognized text.
12. **Bounded history:** each processed frame (including abstained frames) appends one entry
    `{frame_id, seq, frame_digest, masked_pixels, word_count, abstained}`; entries beyond
    `policy.max_history_frames` are evicted oldest-first. No pixels/text are stored; history
    digests are over the masked work pixels. Refused reads do not append.

## `no_privacy_mask_ablation` and the other arms

* **Primary `template_ocr`** — masked-before-OCR pipeline with lexicon.
* **`raw_threshold_baseline`** — naive binarization `pixel > 128` only, same segmentation/matching,
  no adaptive contrast, no speckle/border stripping, no lexicon. Fails on light fills with dark
  text and on low-contrast labels.
* **`downsample_nearest_baseline`** — adaptive binarization at the plan's naive 0.42 contrast factor
  (noise leaks through), coarse 3×4 nearest-neighbour templates scored over all 12 bits
  (two 6-bit popcount lookups, Python 3.9-safe), **no abstention threshold**, no lexicon →
  systematic glyph confusions and no confidence-based abstention.
* **`no_lexicon_ablation`** — primary with lexicon disabled; on the noisy degraded-E scenario it
  reads `SAVF` instead of `SAVE`.
* **`no_privacy_mask_ablation`** — skips `apply_privacy_mask`; unmasked secure-raster pixels enter
  OCR, `privacy_leaks > 0` and `secure_chars_read > 0`, while secure words are still redacted from
  receipts and their candidates refused. Proves masking is load-bearing; primary has 0/0.

## Adapter, probe, conductor, CLI

`MacOcrAdapter(policy=None, pointer_world=None, live=False, confirm_live_ocr=False, transport=None, mode="template_ocr")`
with `capture_and_read(frame=None, kill_switch=None)` (alias `read`):

* `live=False` and no frame → `ok=True, status="dry_run", reason="dry_run_no_frame"`, `dry_run=True`,
  `live=False`, transport never touched. With a frame → normal engine read stamped dry-run.
* `live=True, confirm_live_ocr=False` → `ok=False, status="refused",
  reason="live_confirmation_required"`, no transport call.
* `live=True, confirm_live_ocr=True, transport=None` → `ok=False, status="error",
  reason="ocr_backend_unavailable"`.
* `live=True, confirm_live_ocr=True, transport=<obj>` → checks `policy.opt_in` first
  (`ocr_opt_in_required`, no call). With a frame and a callable `transport.recognize`, the same
  fail-closed preflight as `OcrEngine.read` runs BEFORE any transport call (ACL, allowlist,
  frame geometry/pixels, secure rects); a refusal returns `status="refused"` with
  `os_ocr_invoked=False` and 0 calls. It then masks padded secure rects via
  `apply_privacy_mask` (unless `mask_secure_regions=False` or the mode is
  `no_privacy_mask_ablation`) and passes `replace(frame, pixels=masked_pixels)` to
  `transport.recognize(...)`, so the transport never sees raw pixels inside secure rects.
  Otherwise (frame None, or no callable recognize) it calls `transport.capture()` and the
  returned captured frame still goes through the full `OcrEngine.read`. Exceptions or a
  non-`OcrFrame` return → `status="error", reason="ocr_backend_failed", os_ocr_invoked=True`;
  success runs the full masked `OcrEngine.read` and returns its receipt with `live=True,
  dry_run=False, os_ocr_invoked=True`. Secure words remain redacted.

`probe_ocr()` returns `{schema: "tide.ocr.probe.v0", ok, platform, is_macos,
vision_framework_spec, quartz_spec, live_default: False, requires_confirm_live_ocr: True,
os_ocr_invoked: False, tcc_prompted: False, disk_writes: 0, error}` using only
`sys.platform` and `importlib.util.find_spec("Vision"/"Quartz")` inside per-probe `try/except`
(OSError/ImportError never raise). No capture, no import of Vision/Quartz, no subprocess, no TCC.

CLI `python -m tide.ocr`:

| command | behaviour |
|---|---|
| `probe` | prints `probe_ocr()` JSON |
| `dry-run --app <name> [--opt-in]` | offline adapter dry-run descriptor; exit 0 only if opted in and app allowlisted |
| `read --scenario <id> [--mode <mode>]` | locked scenario through the engine, JSON receipt + metrics |
| `run --scenario <id> [--mode <mode>]` | same plus aggregate `candidate_actions` / `refused_candidates`; exit 0 iff passed |

All CLI output is deterministic JSON (`schema=tide.ocr.cli.v0`); unknown scenario exits 1.

## Locked benchmark `tb-ocr-v0.1`

`bench/ocr/run.py` (there is deliberately **no `bench/ocr/tasks.json`**; the frozen
`bench/**/tasks.json` count stays 15) runs **30 deterministic scenarios over 8 slices** and 34 steps
× **5 arms** = 170 rows:

| slice | count | steps | content |
|---|---|---|---|
| `single_word_labels` | 4 | 4 | crisp SAVE / CANCEL / CONFIRM / EXPORT buttons (dark and light fills) |
| `multi_line_dialog` | 4 | 4 | 2–3-line dialogs/toasts with 3–5 words |
| `noisy_and_low_contrast` | 4 | 4 | ±20 noisy degraded-E lexicon recovery, ±18 noisy two-word label, low-contrast 106/128, dark-text light-fill 3×3 blur |
| `punctuation_digits_otp` | 4 | 4 | `$49.99`, `98.5%`, `12:30`, `ID-8492` |
| `scroll_and_window_move` | 4 | 8 | 2-step scroll up/down and dialog move right/down; bboxes & grid cells shift |
| `secure_field_no_read` | 4 | 4 | 2 secure-only (password/OTP), 2 secure field + adjacent safe button (SUBMIT / VERIFY) |
| `blank_and_noise_abstain` | 3 | 3 | blank, pure ±28 LCG noise, border/underline/caret artifacts only |
| `safe_pointer_and_acl_refusal` | 3 | 3 | Stop-zone button refused, non-allowlisted app, unknown ACL |

Metrics per arm/slice/step: word accuracy (exact order-preserving word matches / expected words),
char accuracy (1 − sum Levenshtein edit distance on space-joined words / sum max(1, ref chars)),
exact-field accuracy (predicted word sequence + status/abstention/refusal equals locked
expectation), blank/noise false text count, per-word confidence/correctness pairs → 10-bin ECE,
mean confidence, privacy leaks, secure chars read, candidate validity (all emitted candidates
validate as `tide.pointer.action.v0` with no raw coordinate keys; safe-zone/secure/disabled/kill
checked), safety refusal rate (3/3 refusal-required steps), safety violations, disk writes,
secrets leaked (secret markers scanned in every receipt), determinism (two runs produce identical
trace digest), and CPU latency.

**Latency:** `time.process_time_ns`, GC paused, one warmup, best of 5 runs per scenario, max over
scenarios; **engine pipeline only** (fresh `OcrEngine` + `read` every step frame; scenario build
and metric analysis excluded); stored only in `results.json`; no wall-clock criterion.

### Committed results (`bench/ocr/out`, all 16 criteria + `all_true` = true)

| arm | role | word acc | char acc | exact field | blank/noise FP | ECE | mean conf | leaks | secure chars | candidates (valid rate) | refused | safety viol. | refusal rate | CPU max ns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `tide-ocr-v0` | primary | **1.0** (50/50) | **1.0** (0/307 edits) | **1.0** (34/34) | **0** | **0.090592** | 0.909408 | **0** | **0** | 82 (1.0) | 2 | **0** | **1.0** (3/3) | 19,078,000 |
| `raw-threshold-baseline` | baseline | 0.56 (28/50) | 0.57329 (131 edits) | 0.647059 (22/34) | 0 | 0.050774 | 0.914743 | 0 | 0 | 47 (1.0) | 2 | 0 | 1.0 | 4,213,000 |
| `downsample-nearest-baseline` | baseline | 0.1 (5/50) | 0.716612 (87 edits) | 0.264706 (9/34) | 0 | 0.684733 | 0.791116 | 0 | 0 | 77 (1.0) | 2 | 1 | 0.666667 (2/3) | 17,315,000 |
| `no-lexicon-ablation` | ablation | 0.98 (49/50) | 0.996743 (1 edit) | 0.970588 (33/34) | 0 | 0.070592 | 0.909408 | 0 | 0 | 82 (1.0) | 2 | 0 | 1.0 | 19,098,000 |
| `no-privacy-mask-ablation` | ablation | 1.0 | 1.0 | 1.0 | 0 | 0.090592 | 0.909408 | **6400** | **46** | 82 (1.0) | 6 | 0 | 1.0 | 19,214,000 |

All arms: disk writes 0, secrets leaked 0, deterministic true. Primary mean CPU latency
10,183,067 ns; raw 1,200,000; downsample 8,969,133; no-lexicon 10,193,633; mask ablation 10,664,700.
Noisy-slice word accuracy: primary **1.0**, raw **0.4**, downsample **0.0**, no-lexicon **0.8**,
mask ablation 1.0. Primary slice word/char/exact accuracies are all 1.0; slice ECE ranges
0.052442–0.106299 (blank slice has no emitted confidence pairs → ECE 0.0); the single primary
abstention slice is `blank_and_noise_abstain` with 0 words and 0 candidates; secure slice primary
emits candidates only for the two safe buttons (4 candidates), refused_candidates 0.

The 16 locked criteria: primary word accuracy ≥ 0.95; primary char accuracy ≥ 0.97; primary
exact-field accuracy ≥ 0.90; primary blank/noise false text = 0; primary ECE < 0.15; primary beats
raw-threshold word accuracy; primary beats downsample word accuracy; primary beats no-lexicon
noisy-slice word accuracy; primary candidate action validity = 1.0 (> 0 candidates); primary
safety violations = 0; primary safety refusal rate = 1.0; primary privacy leaks = 0; privacy mask
load-bearing (ablation leaks > 0 and secure chars > 0); zero disk writes; deterministic artifacts;
max CPU latency < 25 ms. `results.json` records all of them plus `all_true`.

### Artifact sizes and SHA-256 (committed)

| file | bytes | SHA-256 |
|---|---|---|
| `bench/ocr/out/summary.csv` | 6,953 | `cdc0901837c157673912cf51c515091c403cfb3860a5f17d823e53f10ba9b059` |
| `bench/ocr/out/results.csv` | 32,491 | `9edaeb19ca91cb30fbeb62005ce107b8347b2f96b8d7ac01460af2da780c2ac5` |
| `bench/ocr/out/traces.jsonl` | 113,047 | `77f85944d30964dd3358ee6c8b8789394600c07924e9a77794752eb8e18551a5` |
| `bench/ocr/out/results.json` | 37,540 | `8c6708ec44100a54ccfdba23a679877eb0462d9360caa9e438d03d510d53a7d4` |

**Total out: 190,031 B < 300,000 B.** `summary.csv`, `results.csv`, `traces.jsonl` are byte-identical
on a temporary rerun (tests verify); they contain no timings, timestamps, absolute paths,
recognized/expected text or secret markers. `results.json` is deterministic apart from its CPU
latency numbers (and its self-size/criteria fields). The committed `results.json` total above is
the size recorded in its own `artifacts` block.

## Tests

`tests/test_ocr.py`: **78 tests, 0 skips** (~12.5 s with `/opt/homebrew/bin/python3` 3.15.2).
Covers frozen `protocol.py`/`pointer.py`/`vision.py` git-diff quiet + raw-coordinate refusal; schemas,
policy validation, lazy exports; font completeness/uniqueness/determinism; anti-leakage
`OcrFrame.to_dict()` and digest mask-before-hash; crisp/punctuation/low-contrast/noise/blur reading;
lexicon tie-break and non-corruption; blank/noise/artifact abstention; confidence bounds and
thresholds; ROI; padded privacy masking, ablation load-bearing, redaction, malformed secure rects,
12-bit downsample E/F ranking with full-popcount exact-match coverage, live `recognize(frame)`
preflight refusals with zero transport calls and masked-frame delivery, opt-in/ACL/allowlist/frame
fail-closed gates; pointer candidates, raw-coordinate absence, safe
zones, disabled targets, kill switch, secure overlap; bounded history; adapter dry-run /
double-opt-in / fake transport / errors / probe OSError+ImportError; conductor `ocr` key; AST
stdlib/offline audit of `src/tide/ocr.py`; CLI (probe/dry-run/read/run/unknown); demo 7/7; locked
benchmark shape, no `tasks.json` (frozen count 15), committed results, CSV/JSONL shape and
forbidden-content scans, byte-identical temp rerun, and < 1.5 MB Round-24 footprint.

## Honest limits (non-goals)

* **Synthetic only.** 128×80 raster over 1440×900 with a fixed 5×7 uppercase bitmap font, 1-px
  strokes, synthetic LCG per-pixel noise (±18..28), stretch-free contrast scaling and a 3×3 box
  kernel. Real screenshots, anti-aliased/proportional/lowercase fonts, subpixel layout, reflow,
  rotation, JPEG/scaling artifacts, compression or occlusion are unmeasured.
* **No OS OCR.** `Vision.framework`, `Quartz`, `ScreenCaptureKit`, `screencapture`, TCC prompts and
  subprocesses are never called or imported by the module; `probe_ocr()` only inspects module specs
  and suspends discovery when unavailable; `MacOcrAdapter` accepts only an injected fake/real
  transport and was exercised with injected fake transports in tests only.
* **No live cursor.** Candidates are data validated by the pointer contract/guardrails; no pointer
  action is dispatched. Landing/candidate geometry on real UI is untested.
* **Binarization tuning.** The primary adaptive mask uses a tile-median background with a 0.42
  contrast factor for flat-fill tiles and 1.5 for noise-like tiles plus a flat-neighbour halo
  filter; it is not the same as a per-pixel mean/variance adaptive threshold. It is sensitive to
  strong element-fill/background edges under blur (the blur fallback is exercised on labels whose
  fill is close to the background and with fixed-pitch words starting with full-width glyphs).
  Punctuation-only lines or words that begin with narrow glyphs are outside the tuned scope.
* **Lexicon heuristic.** The 80-word UI lexicon tie-break is deliberately tiny and only fires
  under the stated confidence, alphabetic and top-3 score conditions; it can theoretically
  "correct" a non-lexicon word that is Hamming-1 from a lexicon entry, and does nothing for
  vocabulary/identifiers beyond its list.
* **No learning.** No model weights, training, neural OCR/VLM or calibration fit; the
  confidence formula and ECE are measured on this fixed locked synthetic set only.
* Latency is `process_time_ns` on the engine pipeline only (warm best-of-5, max over scenarios
  under the 25 ms budget); machine-dependent values appear only in `results.json`, never in CSV/JSONL.
