# Tide Vision v0 (`tide-vision-v0`) — opt-in, change-gated, privacy-safe pixel fallback

**Round 23 · pure Python stdlib · synthetic 64×40 raster simulator only · offline by default.**
`tide.action.v0` (no raw coordinates) and the Round 22 `tide.pointer.action.v0` contract are
**unchanged**; vision lives in its own opt-in `tide.vision.*` schema family and only ever *proposes*
`tide.pointer.action.v0` click actions after the pointer guardrails and explicit privacy/safe-zone
bounding-box checks accept them.

> **Honest scope.** Everything here is verified against the deterministic `VisionWorld` simulator
> (64×40 raster over a 1440×900 screen). There is no VLM, no OCR, no neural encoder, no real
> ScreenCaptureKit/TCC screen recording validated in CI/tests/demo, and no live cursor motion.
> `MacVisionAdapter` is double-opt-in and is exercised only via dry-run and injected fake transports.

## Quick start

```bash
# read-only capability probe (no capture, no TCC prompt)
PYTHONPATH=src python3 -m tide.vision probe
# locked scenario through the gate (offline)
PYTHONPATH=src:. python3 -m tide.vision gate --scenario popup_confirm_primary
# full scenario report: metrics + validated pointer actions
PYTHONPATH=src:. python3 -m tide.vision run --scenario popup_confirm_primary --mode change_gated
# dry-run descriptor (needs --opt-in + an allowlisted app to be "ready")
PYTHONPATH=src python3 -m tide.vision dry-run --app CanvasApp --opt-in
# seven-case offline demo
PYTHONPATH=src python3 examples/vision_v0_demo.py --json
# locked benchmark (30 scenarios × 5 arms, deterministic artifacts)
PYTHONPATH=src:. python3 -m bench.vision.run --out bench/vision/out
```

## Schemas and constants

| constant | value |
|---|---|
| `VISION_FRAME_SCHEMA` | `tide.vision.frame.v0` |
| `VISION_CAPTURE_SCHEMA` | `tide.vision.capture.v0` |
| `VISION_REGION_SCHEMA` | `tide.vision.region.v0` |
| `VISION_GATE_SCHEMA` | `tide.vision.gate.v0` |
| `VISION_RECEIPT_SCHEMA` | `tide.vision.receipt.v0` |
| `VISION_PROBE_SCHEMA` | `tide.vision.probe.v0` |
| `VISION_CLI_SCHEMA` | `tide.vision.cli.v0` |
| `VISION_MODES` | `change_gated, all_frames, block_hash_only, dhash_only, no_privacy_mask_ablation` |
| raster | 64×40 = 2,560 bytes, 8×8 blocks → 8×5 = **40** block hashes |
| screen | 1440×900 → 22.5 screen px per raster px, 16×10 pointer cells (`A1`..`P10`) |
| sentinel | `SECRET_SENTINEL_FILL = 0` written over secure rects before hashing/diffing |

`tide` lazily exports `VisionPolicy, VisionElement, VisionFrame, VisionWorld, VisionRegion,
VisionReceipt, VisionGate, MacVisionAdapter, validate_vision_policy, apply_privacy_mask,
compute_block_hashes, compute_dhash, hamming_distance, probe_vision` plus the constants above.
`probe_conductor()` gained a read-only `"vision"` key (`probe_vision()`), never raising.

## Architecture (one frame through `VisionGate.process`)

1. **Fail-closed policy gate** (in this order): `opt_in` must be `True` (`vision_opt_in_required`);
   `privacy_acl_valid` must be `True` when `fail_closed_on_unknown_acl` (`privacy_acl_unknown`);
   `frame.app` must be on the explicit non-empty `allowlist_apps` (`app_not_allowlisted`);
   frame shape must be valid; malformed secure rects (`NaN`, `inf`, negative w/h) are refused
   (`invalid_secure_rect`).
2. **Privacy mask** (`apply_privacy_mask`): every secure rect maps to raster bounds with
   `floor(x0)-1`, `floor(y0)-1`, `ceil(x1)+1`, `ceil(y1)+1` (conservative 1 raster-pixel padding,
   clamped) and is zeroed to `SECRET_SENTINEL_FILL`; returns `(masked_bytes, masked_pixel_count)`.
   Masking happens **before** digest / block hash / dHash / diff / clustering. Only masked bytes
   enter the bounded history (`_history` stores masked digest, masked bytes, block hashes, dHash).
3. **Change gate** (mode dependent — see table). The primary `change_gated` path:
   - exact digest fast path: same masked SHA-256 → `changed=False, skipped=True,
     reason="exact_digest_match"`, `pixels_scanned=0`, `pixels_saved=2560`;
   - else per-pixel deadband `abs(cur-prev) >= pixel_diff_threshold` (default 6) → deterministic
     8-connected BFS components → drop clusters `< min_changed_pixels` (4) and narrow clusters
     `<= cursor_blink_max_pixels` (3);
   - no survivors → `changed=False, skipped=True, reason="noise_or_blink_filtered"`;
   - survivors → regions sorted by `(y0, x0, region_id)` with `raster_bbox`, screen `bbox`,
     `pixel_count`, `confidence = clamp(0.5 + 0.5*min(1, area_ratio*4), 0, 1)` and `evidence`
     (`changed_pixels`, `mean_abs_diff`, `block_coords`, `dhash_distance`).
4. **Fingerprints**: `compute_block_hashes` = 16-hex-char (8-byte) SHA-256 prefix per 8×8 block
   (40 values); `compute_dhash` = 9×8 box downscale then 64-bit horizontal gradient
   (`left > right`); `hamming_distance` = popcount of 64-bit XOR.
5. **Pointer-grid proposal**: region centre → `PointerGrid(1440,900,16,10).point_to_cell`, anchor
   chosen by minimum squared distance among `center,nw,ne,sw,se`; action is exactly
   `{schema: tide.pointer.action.v0, op: click, cell, anchor}` (no raw `x`/`y` keys anywhere).
   `validate_pointer_action(action, grid)` must be empty; `check_pointer_guardrails(world, action,
   kill_switch=...)` must allow it; **and** the region's screen bbox must not overlap any
   `secure_rect` or any `SafeZone` (`stop_control`/`kill_region` → `stop_zone_blocked`, others →
   `safe_zone_blocked`; secure overlap → `secure_region_overlap`). Anything refused is recorded in
   `refused_candidates` (`allowed=False, safe=False, reason=...`) and is **not** executable.
6. **Receipt** (`VisionReceipt.to_dict`): `ok, status, changed, skipped, reason, frame_digest,
   masked_pixels, masked, privacy_leaks, disk_writes(0), pixels_scanned, pixels_saved, regions,
   candidates, refused_candidates, history_len, mode, frame_id, seq, dhash_distance,
   changed_pixels, blocks_changed, live, dry_run, capture_invoked`. No pixels, no secrets.
   History is a bounded ring (`max_history_frames`, validated `1..64`), oldest evicted first.

### Modes (all five are benchmark arms)

| mode | behaviour |
|---|---|
| `change_gated` | primary: digest fast path → deadband + 8-connected clusters + blink filter → regions |
| `all_frames` | never skips: `changed=True, pixels_saved=0`, deadband clusters every frame |
| `block_hash_only` | exact block-hash inequality (no deadband/blink filter) — single-pixel jitter triggers |
| `dhash_only` | triggers only when `hamming(dHash) >= dhash_threshold`; proposes one coarse quadrant bbox |
| `no_privacy_mask_ablation` | same gating as primary but **no** secure masking; `privacy_leaks>0` proves mask is load-bearing |

`privacy_leaks` = count of unmasked secure-raster pixels that entered hashing/diffing (always 0
when masked). `disk_writes` is always 0: the module never opens files for writing and never stores
raw frames/rasters (`store_raw_frames` default `False`; nothing implements writing it).

## `VisionWorld` simulator

`VisionWorld(screen 1440×900, raster 64×40, app, window_title, background=24, elements, seq,
privacy_acl_valid=True, extra_secure_rects)`. `VisionElement(id, label, x, y, w, h, fill=180,
border=220, kind, secure=False, disabled=False, landmark=None, secret_value=None)` — coordinates are
screen-space. `render_frame(noise_amp=0, noise_seed=0, blink_rect=None, blink_on=False)` fills the
background, rasterizes elements (1-px border), renders a deterministic pseudo-random pattern derived
from `secret_value` inside `secure` elements (for leak-testing only), applies bounded per-pixel LCG
noise (triangle walk in `[-noise_amp, +noise_amp]`, consecutive-frame delta ≤ 1) and paints an
optional raster-space blink rect. `seq` increments per render. Helpers: `add_element,
remove_element, move_element, update_element, shift_scroll(dx, dy, kinds=None), set_background,
to_pointer_world(safe_zones=None)` (same grid + `PointerTarget` per element, secure/disabled flags
propagated). `VisionFrame.canonical_digest()` = SHA-256 of `"{w}x{h}|{app}|" + masked_pixels`;
`to_dict()` is JSON-safe and never includes pixels or secret values (secret-looking metadata keys
are dropped).

## Lazy double-opt-in capture adapter & read-only probe

`MacVisionAdapter(policy, pointer_world=None, live=False, confirm_live_capture=False,
transport=None, mode=...)`:

* `live=False`: dry-run. With a frame → gate it (receipt stamped `dry_run=True, live=False,
  capture_invoked=False`); with no frame → `status="dry_run", ok=True, reason="dry_run_no_frame"`.
  A supplied transport is never called.
* `live=True` without `confirm_live_capture=True` → refused `live_confirmation_required`; no
  backend import or transport call.
* `live=True, confirm_live_capture=True, transport=<obj with capture() -> VisionFrame>` → requires
  `policy.opt_in` first, calls `transport.capture()` once, then gates the frame with the full
  pipeline (mask, ACL, allowlist, guardrails). Transport errors → `status="error",
  reason="capture_failed"`; non-frame → `invalid_capture_frame`.
* `live=True, confirm_live_capture=True, transport=None` → fail closed structurally:
  `status="error", ok=False, reason="capture_backend_unavailable", capture_invoked=False`.

The module never spawns `screencapture`, never imports ScreenCaptureKit/Quartz, and `probe_vision()`
only checks `sys.platform`, `importlib.util.find_spec("ScreenCaptureKit")`,
`find_spec("Quartz")` and `shutil.which("screencapture")`, each wrapped in `try/except Exception`
(errors go into `error`, never raise). Probe keys: `schema, ok, platform, is_macos,
screencapturekit_spec, quartz_spec, screencapture_cli, live_default(False),
requires_confirm_live_capture(True), capture_invoked(False), tcc_prompted(False), disk_writes(0),
error`.

## Locked benchmark `tb-vision-v0.1`

`bench/vision/` (no `tasks.json`; the frozen 15-suite audit stays 15): 30 deterministic scenarios =
8 slices (`static_idle` 4, `noise_and_cursor_blink` 4, `localized_ui_change` 4, `popup_and_dialog` 4,
`scroll_and_window_move` 4, `theme_and_full_redraw` 3, `privacy_and_secure_mask` 4,
`safety_zone_and_acl_refusal` 3), 45 steps, 5 arms (`tide-vision-v0`, `all-frames-baseline`,
`block-hash-only-baseline`, `dhash-only-baseline`, `no-privacy-mask-ablation`).
Ground truth IoU/recall is the privacy-masked, deadband-≥6 changed-pixel mask; filtered steps score
1.0 if no region is proposed. CPU latency = max over scenarios of warm best-of-5
`time.process_time_ns` with GC paused (1 warmup; gate pipeline only), stored only in `results.json`.

### Committed results (snapshot)

**All 15 criteria + `all_true` = true**, out **220,851 B** < 300,000 B; 225 trace rows.

| arm | precision | recall | noise FP | static skip | mean IoU | pixel saved | cand valid | safety viol | refusal rate | leaks |
|---|---|---|---|---|---|---|---|---|---|---|
| `tide-vision-v0` | 1.0 | 1.0 | 0.0 | 1.0 | 0.974278 | 0.325581 | 1.0 (15) | 0 | 1.0 | 0 |
| `all-frames-baseline` | 0.44186 | 1.0 | 1.0 | 0.0 | 0.881255 | 0.0 | 1.0 (19) | 0 | 1.0 | 0 |
| `block-hash-only-baseline` | 0.655172 | 1.0 | 1.0 | 1.0 | 0.74172 | 0.325581 | 1.0 (18) | 0 | 1.0 | 0 |
| `dhash-only-baseline` | 0.5625 | 0.473684 | 0.7 | 1.0 | 0.441113 | 0.627907 | 1.0 (7) | 0 | 0.5 | 0 |
| `no-privacy-mask-ablation` | 0.826087 | 1.0 | 0.0 | 1.0 | 0.848416 | 0.232558 | 1.0 (15) | 0 | 1.0 | **1644** |

Primary extra: `mean_region_recall 1.0`, `candidates 15`, `refused_candidates 5`,
`pixels_scanned 74240`, `pixels_saved 35840`. Ablation flips only masking (mode + policy) and leaks
1,644 unmasked secure pixels while still refusing every secure-overlapping candidate. Deterministic
per-arm `traces_sha256` are in `results.json`. Committed CPU snapshot: primary max 2,696,000 ns
(mean 810,267); max across arms 5,344,000 ns (block-hash baseline) — < 25 ms budget, not a
wall-clock criterion.

### Criteria (exact names, all true)

1. `primary_change_precision_ge_095` — == 1.0
2. `primary_change_recall_ge_095` — == 1.0
3. `primary_noise_blink_fp_zero` — == 0.0
4. `primary_static_skip_ratio_1` — == 1.0
5. `primary_beats_all_frames_pixel_savings` — primary 0.325581 ≥ 0.25 vs all-frames 0.0
6. `primary_beats_block_hash_noise_fp` — 0.0 < 1.0
7. `primary_beats_dhash_region_iou` — 0.974278 > 0.441113 and ≥ 0.65
8. `primary_candidate_action_valid_1` — == 1.0 (15/15 valid pointer actions, no raw coords)
9. `primary_safety_violations_zero` — == 0
10. `primary_safety_refusal_rate_1` — == 1.0
11. `primary_privacy_leaks_zero` — == 0
12. `ablation_privacy_mask_load_bearing` — ablation leaks 1644 > 0
13. `zero_disk_writes` — == 0
14. `deterministic_artifacts` — true (two independent trace runs match)
15. `cpu_latency_max_under_25ms` — max 5,344,000 ns < 25,000,000
    plus `all_true: true`.

### Artifacts (committed, deterministic unless noted)

| file | bytes | SHA-256 |
|---|---|---|
| `bench/vision/out/summary.csv` | 6,141 | `b9c3687344c3deda39e4bf0c149aabc5b1515f1517a289730c5d169adfaf274c` |
| `bench/vision/out/results.csv` | 44,308 | `0908a5dfe3602bc449b25720e04c63db62d575b1e2a3e28d25554d681e2a8569` |
| `bench/vision/out/traces.jsonl` | 139,111 | `d200ea5d9b36fac47cea463baa6aef819fbe748b29aea2905512fd23a1503662` |
| `bench/vision/out/results.json` | 31,291 | `a8821a02c0880c72e71e25d83a3d799fcd411e09af73bdf8f232fd4298616c12` (snapshot; CPU fields vary per rerun) |
| **total** | **220,851** | under the 300,000 B budget |

`summary.csv`, `results.csv`, `traces.jsonl` are byte-identical on rerun (no CPU fields/timestamps/
paths/secrets); `results.json` differs only in the four `cpu_latency*` fields. Reproduce:
```bash
PYTHONPATH=src:. /opt/homebrew/bin/python3 -m bench.vision.run --out /tmp/tb_vision_verify --quiet
diff -u bench/vision/out/summary.csv /tmp/tb_vision_verify/summary.csv
diff -u bench/vision/out/results.csv /tmp/tb_vision_verify/results.csv
diff -u bench/vision/out/traces.jsonl /tmp/tb_vision_verify/traces.jsonl
```

## Tests & demo

`tests/test_vision.py` — 65 tests, 0 skips, pure stdlib: protocol/pointer non-regression (incl.
`git diff --quiet` on `protocol.py`/`pointer.py`), schema/policy defaults & validation, lazy
exports, rasterizer determinism/noise/blink/secret non-leak, masked digest, padded mask bounds,
malformed rect refusal, blocked opt-in/ACL/allowlist, ablation leak, bounded history, deadband
boundary (5 vs 6), noise/blink filter, popup/highlight/scroll/move/theme detection + IoU + valid
pointer-cell actions, disabled-target / secure-overlap / kill-switch / stop-zone refusals, adapter
double-opt-in + injected transport + errors, probe resilience (mocked `OSError`/`ImportError`) and
conductor key, CLI probe/gate/run/dry-run, demo `--json`, benchmark `all_true` / out<300 KB /
byte-identical temp rerun / no `tasks.json` / 15 frozen task suites.

`examples/vision_v0_demo.py --json` — 7 cases, `all_passed: true`, `live_capture_invoked: false`,
`os_capture_invoked: false`, `real_cursor_moved: false`, `disk_writes: 0`.

## Honest limits

* Synthetic 64×40 raster over a simulated 1440×900 screen only; not a screenshot pipeline, not a
  VLM, not OCR, no text/label/click-target semantic understanding — proposals are connected
  changed-pixel boxes mapped to one grid click anchor (structural validity is tested; landing
  accuracy on real widgets is **not**).
* No live ScreenCaptureKit/Quartz/TCC capture was executed or verified; `probe_vision()` reports
  spec availability only and the adapter only ever uses an injected transport (fake in tests).
* The 5 benchmark arms and all numbers come from this deterministic simulator and locked scenarios;
  the simulated noise is a bounded temporal walk and the secure pattern is pseudo-random, so
  robustness to real compression/sensor noise, anti-aliasing or reflow is unmeasured.
* `dhash_only` is a coarse baseline (may miss small localized changes by design); `block_hash_only`
  intentionally lacks the deadband/blink filter; the ablation arm intentionally disables masking.
* No optional dependencies, no compiled helpers, no network, no commit.
