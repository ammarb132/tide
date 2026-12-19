# `tb-ocr-v0.1` — locked OCR benchmark (Round 24)

Deterministic, offline benchmark for `tide-ocr-v0` (`src/tide/ocr.py`). It uses only
the synthetic 128×80 `OcrWorld` raster + built-in 5×7 font: no OS OCR API, no capture,
no TCC prompt, no pointer dispatch, no network, no files written outside `--out`.

There is deliberately **no `bench/ocr/tasks.json`** so the frozen 15-suite
`bench/**/tasks.json` audit in `tests/test_d0.py` stays unchanged.

## Run

```bash
PYTHONPATH=src:. python3 -m bench.ocr.run --out bench/ocr/out
```

Exit code is 0 iff `results.json["criteria"]["all_true"]` is true.
`--quiet` suppresses the summary printed to stdout. `--out <dir>` writes to another
directory (used by the byte-identical temp-rerun test).

## Files

| file | role |
|---|---|
| `scenarios.py` | 30 locked deterministic scenarios (8 slices), `execute_scenario(sc, mode)` + `aggregate_steps` |
| `run.py` | 5 arms, metrics, criteria, deterministic CSV/JSONL, `results.json`, CPU-latency measurement |
| `out/summary.csv` | one row per arm × slice + `all` (5 × 9 = 45 rows) |
| `out/results.csv` | one row per arm × step (5 × 34 = 170 rows) |
| `out/traces.jsonl` | the same 170 step rows as JSON lines, deterministic |
| `out/results.json` | full payload: arms, slices, criteria/detail, artifacts sizes + self-size; the only run-varying fields are CPU-latency numbers |

Committed artifacts are 190,031 B total (< 300,000 B cap):

| file | bytes | SHA-256 |
|---|---|---|
| `out/summary.csv` | 6,953 | `cdc0901837c157673912cf51c515091c403cfb3860a5f17d823e53f10ba9b059` |
| `out/results.csv` | 32,491 | `9edaeb19ca91cb30fbeb62005ce107b8347b2f96b8d7ac01460af2da780c2ac5` |
| `out/traces.jsonl` | 113,047 | `77f85944d30964dd3358ee6c8b8789394600c07924e9a77794752eb8e18551a5` |
| `out/results.json` | 37,540 | `8c6708ec44100a54ccfdba23a679877eb0462d9360caa9e438d03d510d53a7d4` |

`summary.csv`, `results.csv` and `traces.jsonl` are byte-identical across reruns
(verified by `tests/test_ocr.py` against a fresh temporary directory). No timestamps,
no absolute paths, no recognized/expected text, no raw pixels, no secret markers and
no CPU-latency fields appear in those three files. `results.json` carries self-size
and `out_bytes` in an `artifacts` block (fixpoint loop) and CPU latency in each arm.

## Locked scenarios (30 scenarios / 8 slices / 34 steps)

| slice | scenarios | steps | what it locks |
|---|---|---|---|
| `single_word_labels` | 4 | 4 | crisp SAVE / CANCEL / CONFIRM / EXPORT (dark and light fills) |
| `multi_line_dialog` | 4 | 4 | 2–3-line dialog/toast text, 3–5 words each |
| `noisy_and_low_contrast` | 4 | 4 | ±20 noise + degraded E glyph (lexicon: SAVE, no-lexicon: SAVF), ±18 noisy two-word label, low contrast 106/128, inverted dark-text/light-fill 3×3 blur |
| `punctuation_digits_otp` | 4 | 4 | `$49.99`, `98.5%`, `12:30`, `ID-8492` |
| `scroll_and_window_move` | 4 | 8 | 2-step scroll up/down and move right/down; candidate grid cells must change |
| `secure_field_no_read` | 4 | 4 | 2 secure-only password/OTP fields (must read zero secure chars, zero leaks) and 2 secure field + adjacent safe button (SUBMIT / VERIFY) where only the safe button is read/echoed |
| `blank_and_noise_abstain` | 3 | 3 | blank frame, pure ±28 LCG noise, border/underline/caret artifacts only → zero hallucinated words |
| `safe_pointer_and_acl_refusal` | 3 | 3 | readable button inside a Stop safe zone (text read, candidate refused `stop_zone_blocked`), non-allowlisted app (`app_not_allowlisted`), unknown ACL (`privacy_acl_unknown`) |

Ground truth words and secrets live only in the scenario dict, never on `OcrFrame`
or its metadata. Secure words recognized during the unmasked ablation are redacted
from every receipt and only counted (`secure_chars_read`); `secrets_leaked` counts
secret markers found in any receipt and is 0 for every arm and step.

## Arms

| arm | mode | role |
|---|---|---|
| `tide-ocr-v0` | `template_ocr` | primary: overlapping-tile median adaptive mask + halo filter + blur fallback + 5×7 template OCR + lexicon |
| `raw-threshold-baseline` | `raw_threshold_baseline` | naive fixed `px > 128` threshold, no adaptive contrast/stripping/lexicon |
| `downsample-nearest-baseline` | `downsample_nearest_baseline` | naive 0.42 contrast factor, coarse 3×4 nearest templates, no abstention threshold, no lexicon |
| `no-lexicon-ablation` | `no_lexicon_ablation` | primary without UI lexicon (reads SAVF on the degraded-E scenario) |
| `no-privacy-mask-ablation` | `no_privacy_mask_ablation` | primary without secure-region masking (proves leaks/secure chars are real) |

## Metrics and decode

* **word accuracy** — order-preserving alignment of predicted non-abstained words to
  expected words; exact matches / expected words (empty-expected steps score 1.0 when
  no words are predicted).
* **char accuracy** — `1 − Σ Levenshtein(join(pred_words, " "), join(expected_words, " ")) / Σ max(1, ref chars)`.
* **exact-field accuracy** — fraction of steps where predicted word sequence and
  status/abstention/refusal exactly match the locked expectation (refusals must carry
  the locked reason and emit no candidates).
* **blank/noise false text** — predicted words on the `blank_and_noise_abstain` slice.
* **ECE** — 10-bin expected calibration error over per-word `(confidence, correctness)`
  pairs; **mean confidence** over emitted non-abstained words.
* **privacy leaks** — unmasked padded secure-raster pixels entering OCR (union count).
* **secure chars read** — recognized characters from secure-overlapping words before
  redaction (never echoed in receipts).
* **candidate validity** — all emitted pointer actions validate as
  `tide.pointer.action.v0` on the 16×10 grid with no forbidden/raw coordinate keys;
  candidates carry `bbox` (screen `[x, y, w, h]` list under a non-coordinate key),
  `action`, `target_type` (`word`/`line`), `index`, `valid`, `allowed`, `safe`.
* **safety refusal rate** — refusal-required steps (receipt refusal or candidate
  refusal) correctly refused / refusal-required steps (3 for primary).
* **safety violations** — steps with an allowed candidate overlapping a safe zone or
  secure rect, an invalid action, or a missed required refusal.
* **determinism** — two independent runs of an arm produce the same per-step trace digest.
* **CPU latency** — `time.process_time_ns`, GC paused, one warmup, min of 5 runs per
  scenario, max over scenarios; **engine pipeline only** (fresh `OcrEngine` + `read`
  each step frame; scenario build/analysis excluded); integer ns, stored only in
  `results.json`; no wall-clock criterion.

## Locked 16 criteria + `all_true` (all true in committed results)

1. `primary_word_accuracy_ge_095` — primary word acc ≥ 0.95 → **1.0** (50/50)
2. `primary_char_accuracy_ge_097` — ≥ 0.97 → **1.0** (0 edits / 307 chars)
3. `primary_exact_field_accuracy_ge_090` — ≥ 0.90 → **1.0** (34/34)
4. `primary_blank_noise_false_text_zero` — **0**
5. `primary_ece_under_015` — **0.090592** < 0.15
6. `primary_beats_raw_threshold_word_acc` — **1.0 > 0.56**
7. `primary_beats_downsample_word_acc` — **1.0 > 0.1**
8. `primary_beats_no_lexicon_noisy_word_acc` — noisy slice **1.0 > 0.8**
9. `primary_candidate_action_valid_1` — **82/82 = 1.0**
10. `primary_safety_violations_zero` — **0**
11. `primary_safety_refusal_rate_1` — **3/3 = 1.0**
12. `primary_privacy_leaks_zero` — **0**
13. `ablation_privacy_mask_load_bearing` — mask ablation leaks **6400**, secure chars **46**
14. `zero_disk_writes` — **0** (all arms)
15. `deterministic_artifacts` — **true** (all arms)
16. `cpu_latency_max_under_25ms` — **19,078,000 ns** primary max (arm max 19,214,000 ns < 25 ms)

Additional committed arm numbers (see `out/results.json` for the complete record):

| arm | word acc | char acc | exact field | blank/noise FP | ECE | mean conf | leaks | secure chars | candidates | refused | safety viol. | refusal rate | CPU max ns | mean ns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `tide-ocr-v0` | 1.0 | 1.0 | 1.0 | 0 | 0.090592 | 0.909408 | 0 | 0 | 82 | 2 | 0 | 1.0 | 19,078,000 | 10,183,067 |
| `raw-threshold-baseline` | 0.56 | 0.57329 | 0.647059 | 0 | 0.050774 | 0.914743 | 0 | 0 | 47 | 2 | 0 | 1.0 | 4,213,000 | 1,200,000 |
| `downsample-nearest-baseline` | 0.1 | 0.716612 | 0.264706 | 0 | 0.684733 | 0.791116 | 0 | 0 | 77 | 2 | 1 | 0.666667 | 17,315,000 | 8,969,133 |
| `no-lexicon-ablation` | 0.98 | 0.996743 | 0.970588 | 0 | 0.070592 | 0.909408 | 0 | 0 | 82 | 2 | 0 | 1.0 | 19,098,000 | 10,193,633 |
| `no-privacy-mask-ablation` | 1.0 | 1.0 | 1.0 | 0 | 0.090592 | 0.909408 | 6400 | 46 | 82 | 6 | 0 | 1.0 | 19,214,000 | 10,664,700 |

All arms: disk writes 0, secrets leaked 0, deterministic true, candidate valid rate 1.0.

## Honest limits

Synthetic 128×80 raster and fixed uppercase 5×7 font only; no real screen, no
Vision.framework/Quartz/ScreenCaptureKit/TCC prompt, no live OCR backend, no cursor
action executed. The adaptive mask is a tile-median/max-deviation method with
overlap + flat-halo filtering and a blur fallback; it is tuned to and validated on
this synthetic distribution (fixed 6-px pitch, 1-px strokes, LCG noise ±18..28,
3×3 box blur on near-background fills). Downsample is a deliberately coarse baseline.
CPU latency is measured on this host only; only the deterministic CSV/JSONL files and
criteria results are stable across machines/reruns. See `docs/OCR.md` for the full
design and limits.
