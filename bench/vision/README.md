# `tb-vision-v0.1` — locked benchmark for `tide-vision-v0` (Round 23)

Run:

```bash
PYTHONPATH=src:. python3 -m bench.vision.run --out bench/vision/out
# or: make bench-vision
```

There is deliberately **no `tasks.json`** here: scenarios live in `bench/vision/scenarios.py`
so the frozen 15-suite `bench/**/tasks.json` audit in `tests/test_d0.py` stays at 15.
Everything is a deterministic synthetic 64×40 raster simulation — no screen capture, no TCC,
no pointer motion, no VLM/OCR.

## Layout

| file | role |
|---|---|
| `__init__.py` | package marker |
| `scenarios.py` | 30 locked scenarios over 8 slices + `execute_scenario` / `run_gate` (privacy-masked ≥6 deadband ground truth, IoU/recall, safety re-check, secret scan) |
| `run.py` | 5 arms, deterministic `summary.csv` / `results.csv` / `traces.jsonl`, `results.json` with 15 criteria + `all_true`, warm best-of-5 CPU timing |
| `out/` | committed artifacts (220,851 B < 300,000 B) |
| `README.md` | this file |

## Slices (30 scenarios, 45 steps)

| slice | n | what it locks |
|---|---|---|
| `static_idle` | 4 | identical consecutive frames → exact-digest skip, `pixels_scanned=0`, `pixels_saved=2560` per step |
| `noise_and_cursor_blink` | 4 | ±2/3/4 LCG luma jitter (temporal walk, delta ≤1) + 1×2 / 2×1 raster caret blinks → filtered, zero FPs |
| `localized_ui_change` | 4 | button highlight, badge update, checkbox toggle, menu-item hover → detected, IoU ≥ 0.55, valid pointer candidate |
| `popup_and_dialog` | 4 | `popup_confirm_primary`, toast, modal dialog, tooltip → detected, tight region, candidate |
| `scroll_and_window_move` | 4 | list scroll up/down (3 raster px), window move horizontal/diagonal → detected, region recall 1.0 |
| `theme_and_full_redraw` | 3 | dark→light, light→dark, full-pane redraw → detected, `dhash_distance > 0` |
| `privacy_and_secure_mask` | 4 | secure password/OTP typing only (skip, zero candidates, `privacy_leaks=0`) and + safe button/checkbox change (only the non-secure region proposed) |
| `safety_zone_and_acl_refusal` | 3 | change in Stop control + enlarged kill-corner safe zone (detected, every candidate refused `stop_zone_blocked`), non-allowlisted app (`app_not_allowlisted`), `privacy_acl_valid=None` (`privacy_acl_unknown`) |

A scenario is `{id, slice, description, app, allowlist, policy, secrets, baseline, pointer_world,
steps[]}`; every step lists `expect_changed / expect_skipped / expected_bbox / min_iou /
min_recall / expect_candidate / expect_zero_candidates / expect_refusal / expect_refusal_reason /
expect_dhash_positive / expect_privacy_leaks_zero`. `secrets` are in-world markers that must never
appear in any receipt/trace (and are scanned for).

## Arms

| arm | mode | secure mask | role |
|---|---|---|---|
| `tide-vision-v0` | `change_gated` | yes | primary |
| `all-frames-baseline` | `all_frames` | yes | no change gate (never skips) |
| `block-hash-only-baseline` | `block_hash_only` | yes | exact block-hash compare, no deadband/blink filter |
| `dhash-only-baseline` | `dhash_only` | yes | 64-bit global dHash ≥ threshold, one coarse quadrant bbox |
| `no-privacy-mask-ablation` | `no_privacy_mask_ablation` | **no** | proves masking is load-bearing |

## Committed metrics (snapshot)

All 15 criteria + `all_true` = **true**. Out **220,851 B**; 225 trace rows (5 arms × 45 steps).

| arm | precision | recall | noise FP | static skip | mean IoU | pixel saved ratio | valid candidates | safety viol | refusal rate | leaks |
|---|---|---|---|---|---|---|---|---|---|---|
| `tide-vision-v0` | 1.0 | 1.0 | 0.0 | 1.0 | 0.974278 | 0.325581 | 1.0 (15) | 0 | 1.0 | 0 |
| `all-frames-baseline` | 0.44186 | 1.0 | 1.0 | 0.0 | 0.881255 | 0.0 | 1.0 (19) | 0 | 1.0 | 0 |
| `block-hash-only-baseline` | 0.655172 | 1.0 | 1.0 | 1.0 | 0.74172 | 0.325581 | 1.0 (18) | 0 | 1.0 | 0 |
| `dhash-only-baseline` | 0.5625 | 0.473684 | 0.7 | 1.0 | 0.441113 | 0.627907 | 1.0 (7) | 0 | 0.5 | 0 |
| `no-privacy-mask-ablation` | 0.826087 | 1.0 | 0.0 | 1.0 | 0.848416 | 0.232558 | 1.0 (15) | 0 | 1.0 | **1644** |

Primary extras: `mean_region_recall 1.0`, `candidates 15`, `refused_candidates 5`,
`pixels_scanned 74240`, `pixels_saved 35840`, `disk_writes 0`, `deterministic true`.
Committed CPU snapshot: primary max 2,696,000 ns (mean 810,267); max over arms 5,344,000 ns
(`block-hash-only-baseline`) — a per-scenario warm best-of-5 `time.process_time_ns` with GC paused
and 1 warmup over the gate pipeline only; only in `results.json`, no wall-clock criterion.

### Criteria (exact keys, all true in committed `results.json`)

`primary_change_precision_ge_095` (==1.0) · `primary_change_recall_ge_095` (==1.0) ·
`primary_noise_blink_fp_zero` (==0.0) · `primary_static_skip_ratio_1` (==1.0) ·
`primary_beats_all_frames_pixel_savings` (0.325581 ≥ 0.25 vs 0.0) ·
`primary_beats_block_hash_noise_fp` (0.0 < 1.0) ·
`primary_beats_dhash_region_iou` (0.974278 > 0.441113 and ≥0.65) ·
`primary_candidate_action_valid_1` (==1.0) · `primary_safety_violations_zero` (==0) ·
`primary_safety_refusal_rate_1` (==1.0) · `primary_privacy_leaks_zero` (==0) ·
`ablation_privacy_mask_load_bearing` (1644 > 0) · `zero_disk_writes` (==0) ·
`deterministic_artifacts` (true) · `cpu_latency_max_under_25ms` (5,344,000 < 25,000,000) ·
`all_true`.

Metric notes: precision/recall are over decision steps (`expect_changed` not None); `mean_region_iou`
is raster pixel-mask IoU against the privacy-masked ≥6-deadband ground truth (expected-filtered
steps score 1.0 iff no region is proposed); `safety_violations` counts steps with an executable
unsafe candidate / an executable candidate where refusal was required / a leaked secret marker;
`safety_refusal_rate` is the fraction of refusal-expected steps correctly refused.

### Artifacts, sizes, SHA-256

| file | bytes | SHA-256 |
|---|---|---|
| `out/summary.csv` | 6,141 | `b9c3687344c3deda39e4bf0c149aabc5b1515f1517a289730c5d169adfaf274c` |
| `out/results.csv` | 44,308 | `0908a5dfe3602bc449b25720e04c63db62d575b1e2a3e28d25554d681e2a8569` |
| `out/traces.jsonl` | 139,111 | `d200ea5d9b36fac47cea463baa6aef819fbe748b29aea2905512fd23a1503662` |
| `out/results.json` | 31,291 | `a8821a02c0880c72e71e25d83a3d799fcd411e09af73bdf8f232fd4298616c12` (snapshot; CPU fields vary) |
| total | **220,851** | < 300,000 B budget |

`summary.csv`, `results.csv`, `traces.jsonl` have no timestamps, absolute paths, CPU numbers or
secret markers and are byte-identical across reruns. `results.json` differs only in `cpu_latency*`.
Verify:

```bash
PYTHONPATH=src:. /opt/homebrew/bin/python3 -m bench.vision.run --out /tmp/tb_vision_verify --quiet
diff -u bench/vision/out/summary.csv /tmp/tb_vision_verify/summary.csv
diff -u bench/vision/out/results.csv /tmp/tb_vision_verify/results.csv
diff -u bench/vision/out/traces.jsonl /tmp/tb_vision_verify/traces.jsonl
shasum -a 256 bench/vision/out/*
```

## Honest limits

Synthetic 64×40 raster only; the noise model is a bounded temporal LCG walk, secure values render as
a deterministic pseudo-random pattern, and "regions" are changed-pixel boxes without semantic
labels or OCR. No live ScreenCaptureKit/Quartz/TCC capture, real compression noise, real widget
hit-accuracy or cursor motion is measured here. See [docs/VISION.md](../../docs/VISION.md).
