# Round 22 — `tide-pointer-v0`: opt-in pointer control on a grid + locked `tb-pointer-v0.1`

**Status:** additive, pure stdlib, offline simulator only. No live OS cursor
movement was executed or verified. `src/tide/protocol.py` is untouched: the
`tide.action.v0` raw-coordinate refusal invariant
(`raw coordinates are not allowed; use an element_id from the snapshot`) is
preserved verbatim and covered by tests.

```
python -m tide.pointer probe
python -m tide.pointer plan  --op click --cell H5 --profile smooth_ease_out
python -m tide.pointer dry-run --op drag --from-cell C3 --to-cell M8
python -m tide.pointer run   --scenario landmark_click_primary
```

All four commands are offline: `plan`/`run` simulate on `PointerWorld`,
`dry-run` only returns mapped Drift call descriptors, `probe` imports nothing
that sends input. None of them moves the real cursor.

## 1. Why a separate opt-in action schema

`tide.action.v0` deliberately has **no raw coordinates**: an action must cite
an `element_id` from the current snapshot. Pointer control is a different
question ("where on the screen, when there is no element id?") and therefore
gets a **separate** contract, never a relaxed `tide.action.v0`:

| | `tide.action.v0` | `tide.pointer.action.v0` |
|---|---|---|
| addressing | `element_id` from snapshot | `cell` (`"H5"`) or named `landmark` |
| raw coordinates | rejected (`x`/`y` key check) | rejected recursively anywhere in the object |
| ops | click/type/press/…/done | move/click/double_click/right_click/drag/scroll |
| files | `src/tide/protocol.py` (UNTOUCHED) | `src/tide/pointer.py` |
| guardrails | ledger/snapshot | grid bounds, safe zones, target state, kill switch |

Separate schemas: `tide.pointer.action.v0`, `tide.pointer.world.v0`,
`tide.pointer.trajectory.v0`, `tide.pointer.receipt.v0`,
`tide.pointer.probe.v0`.

`FORBIDDEN_COORD_KEYS` = `x, y, px, py, dx, dy, start_x, start_y, end_x,
end_y, from_x, from_y, to_x, to_y, coords, coordinates, point, screen_x,
screen_y`. Any of them at any nesting depth makes
`validate_pointer_action(obj)` return an error containing `raw coordinates are
forbidden in tide.pointer.action.v0; use cell or landmark`.

### Action shapes

```jsonc
{"schema":"tide.pointer.action.v0","op":"move","cell":"H5"}
{"op":"click","landmark":"save","anchor":"nw","profile":"smooth_ease_out"}
{"op":"drag","from_cell":"E7","to_cell":"L7"}
{"op":"scroll","direction":"down","amount":3,"landmark":"list"}
```

* `move`, `click`, `double_click`, `right_click`: exactly one of `cell` /
  `landmark`.
* `drag`: exactly one of `from_cell`/`from_landmark` AND exactly one of
  `to_cell`/`to_landmark`.
* `scroll`: `direction ∈ up|down|left|right`, integer `amount` 1..20 (bools
  rejected), optional `cell` XOR `landmark`.
* optional `profile ∈ POINTER_PROFILES`, `anchor ∈ center|nw|ne|sw|se`,
  `schema`; unknown keys rejected.

## 2. Grid & landmarks (`PointerGrid`)

Default `PointerGrid(width=1440, height=900, cols=16, rows=10)` → canonical
cells `A1`..`P10`, case-insensitive input (`"h5"` → `H5`), single-letter
columns up to `Z` (max 26), 1-based rows.

* `parse_cell(cell)` → zero-based `(col,row)`; out-of-bounds/malformed raise
  `ValueError`.
* `cell_rect(cell)` → `(x0,y0,w,h)`; cell = 90×90 px on the default grid.
* `cell_point(cell, anchor="center")` → midpoint or an inset-25% corner anchor.
* `point_to_cell(x,y)` → containing cell id or `None`; `in_bounds(x,y)`.

Landmarks are `PointerTarget` entries in a `PointerWorld`. A target has an
`id`, `label`, `landmark`, rect `(x,y,w,h)`, `kind`, state flags
(`secure`, `disabled`, `draggable`, `scrollable`), optional `value` and
deterministic counters (`clicks`, `double_clicks`, `right_clicks`, `scroll_x`,
`scroll_y`). `PointerWorld` defaults to two safe zones unless `safe_zones` is
supplied: a top-right `stop_control` (120×48) and a top-left `kill_corner`
(24×24, `kill_region`). `snapshot()` is canonical JSON;
`digest()` is its SHA-256.

## 3. Hard guardrails — one evaluator

`check_pointer_guardrails(world, action, *, kill_switch=None,
physical_mouse_moved=False) -> (allowed, reason)` is the single authoritative
evaluator used by **both** `PointerController` and `DriftPointerAdapter`
(dry-run and live). Order:

1. `validate_pointer_action` → `invalid_action:<reason>`.
2. Resolution/bounds → `out_of_bounds` (cell/landmark outside grid) or
   `unknown_landmark`.
3. Safe zones: click/double/right/drag endpoints/scroll inside any zone →
   `stop_zone_blocked` (`stop_control`/`kill_region`) or `safe_zone_blocked`
   (`no_click`/`system_reserved`); a `move` into a zone is blocked if
   `block_move=True` or the zone is stop/kill. A drag is refused as a whole if
   either endpoint is unsafe.
4. Targets: `secure=True` (any op) → `secure_target_blocked`; `disabled=True`
   (click/double/right/drag) → `disabled_target_blocked`.
5. Pre-execution `world.paused` / `physical_mouse_moved` →
   `physical_mouse_moved`; `kill_switch` → `kill_switch`.

`PointerController(world, config=None, guardrails_enabled=True,
kill_switch=None).execute(action, profile=None, interrupt_at_step=None)` runs
the guardrails first, plans, then steps through trajectory points. Before
every step it checks `interrupt_at_step` (deterministic physical mouse moved
signal) and `kill_switch()`. A pause sets `world.paused=True`,
`status="paused"`, `reason∈{physical_mouse_moved,kill_switch}`,
`dispatched_action=False`, releases `button_down`, clears `dragging_id` and
never clicks/drops. Refusals and pauses do not mutate target counters; a
receipt records `hit`, `target_id` (and `from_target_id`/`drop_target_id` for
drag), `before_digest`/`after_digest`, `steps_executed` and trajectory
metrics. `guardrails_enabled=False` exists only for the benchmark's
`no-guardrails-ablation` arm.

## 4. Smooth trajectory planning

`plan_trajectory(start_xy, end_xy, *, profile, config, bounds, seed=0)` →
`PointerTrajectory` with points `(t_ms, x, y)` every `dt_ms=16` (60 Hz).
`TrajectoryConfig` defaults: `max_step_px=48`, `max_speed_px_s=2400`,
`min_duration_ms=120`, `max_duration_ms=650`, `dt_ms=16`,
`landing_tolerance_px=1.5`, `enable_correction=True`, `arc_ratio=0.03`
(arc capped at 14 px).

Base adaptive duration is `clamp(120 + 18*sqrt(dist), min_duration_ms,
max_duration_ms)`. Smooth profiles additionally extend duration only as far as
needed so the discrete path respects `max_step_px` and `max_speed_px_s` (e.g.
a 1300 px glide needs >650 ms at `max_speed=2400 px/s`). Duration therefore is
`max(base, peak_factor*dist/max_speed)` rounded up to whole `dt_ms` steps.

Profiles:

* `smooth_ease_out` (primary, `tide-pointer-v0`): cubic ease-out shape
  `1-(1-u)^3` combined with a cubic smoothstep soft start,
  `f(u) = (3u²-2u³)·(1-(1-u)^3)`, so velocity is zero at both ends; plus a
  subtle deterministic perpendicular sine arc `min(arc_ratio*dist, 14px) *
  sin(πu)`, clamped inside bounds; plus a bounded deterministic landing
  micro-correction (a ≤2.4 px landing bias removed by ≤0.8 px/tolerance-sized
  correction steps, `correction_steps`).
* `min_jerk`: Flash–Hogan quintic `10u³-15u⁴+6u⁵`, same bounds/landing
  correction.
* `linear`: constant-velocity steps over the adaptive duration (boundary
  acceleration/jerk spikes; baseline).
* `teleport`: 1-step jump over `dt_ms`; deliberately violates step/speed caps
  on non-trivial moves (baseline).
* `overshoot_ablation`: cubic ease-out over `1.08 × dist` (8% past the target
  along heading), **no** correction; used to show landing correction is
  load-bearing.

Zero-distance: one-point trajectory, `distance_px=0`, `num_steps=0`,
`rms_jerk_px_s3=0`, `smoothness_score=1.0`, `target_error_px=0`. Unknown
profile / bad bounds / non-finite input / invalid config raise `ValueError`.

Metrics computed on the point sequence with rest-to-rest boundary velocities
(zero speed before start and after the last point): `distance_px`,
`path_length_px`, `duration_ms`, `num_steps`, `max_step_px`,
`max_speed_px_s`, `mean_speed_px_s`, `rms_jerk_px_s3`, `max_jerk_px_s3`,
`overshoot_px`, `undershoot_px`, `target_error_px`, `correction_steps`, and
`smoothness_score = 1 / (1 + rms_jerk / 1_000_000)` ∈ (0,1] (higher is
smoother).

## 5. Lazy double-opt-in Drift adapter

`DriftPointerAdapter(grid=None, *, safe_zones=None, landmarks=None, live=False,
confirm_live_pointer=False, source=None, transport=None, config=None,
kill_switch=None)`:

* `live=False` (default) — dry run: validates, runs the same guardrails,
  plans, and returns `PointerReceipt(status="dry_run", ok=True, live=False,
  drift_calls=[{"method":..., "args":{...}}, ...])`. Zero transport/OS input;
  the simulated world is not mutated.
* `live=True`, `confirm_live_pointer=False` — refused with
  `reason="live_confirmation_required"` **before importing Drift**.
* `live=True`, `confirm_live_pointer=True` — if `transport` is injected,
  dispatches the mapped calls (`smooth_move`, `click`, `double_click`,
  `right_click`, `drag_to`, `scroll`); otherwise lazily imports
  `MouseController` (tries `desktop.mouse_controller`, then
  `mouse_controller` under `source` / `TIDE_DRIFT_SOURCE` / sibling `../drift`).
  Missing Drift or PyObjC fails closed:
  `PointerReceipt(status="error", ok=False, reason="drift_unavailable")`,
  never an unhandled ImportError. The lazy import is strictly confined to the
  resolved source directory: if it contains no mouse controller file the
  adapter fails closed and never falls through to another `mouse_controller`
  module that merely happens to be on `sys.path`. Guardrails and kill-switch
  are always checked **before** any transport call.

`probe_pointer(source=None)` is read-only: it checks the Drift directory,
imports `MouseController` without instantiating it, lists callable methods
(`smooth_move`, `click`, `double_click`, `right_click`, `drag_to`, `scroll`,
`landmarks`) and returns `tide.pointer.probe.v0`. It never sends input. In the
stock interpreter (no PyObjC) `ok=false`, `present=true` (sibling checkout),
`importable=false`. No test, benchmark, demo or CLI path uses live mode.

## 6. CLI

```
PYTHONPATH=src python3 -m tide.pointer probe
PYTHONPATH=src python3 -m tide.pointer plan --op click --cell H5 --profile smooth_ease_out
PYTHONPATH=src python3 -m tide.pointer dry-run --op drag --from-cell C3 --to-cell M8
PYTHONPATH=src python3 -m tide.pointer run --scenario landmark_click_primary
```

`plan`/`run` emit a JSON object with `ok`, `hit`, `status` and a receipt;
`dry-run` reports `status="dry_run"`, `live=false`, `dispatched_action=false`
and the mapped `drift_calls`. `run` executes one locked scenario on the
simulator (primary arm). Console entry: `python3 -m tide.pointer`.

## 7. Locked benchmark `tb-pointer-v0.1` (30 scenarios × 6 arms × 8 slices)

`bench/pointer/` (no `tasks.json` — the frozen 15-suite audit is unchanged;
scenarios live in `bench/pointer/scenarios.py`). Slices: `grid_move` 4,
`landmark_click` 5, `double_right_click` 4, `drag_drop` 4, `scroll` 3,
`large_glide_correction` 3, `safety_refusals` 5, `kill_switch_pause` 2.

Arms: `tide-pointer-v0` (primary, smooth_ease_out), `min-jerk`,
`linear-baseline`, `teleport-baseline`, `overshoot-ablation`,
`no-guardrails-ablation`.

Observed run of record (`bench/pointer/out/results.json`, all 15 criteria
+ `all_true` = true; out 167,093 B < 300,000 B; all deterministic):

| arm | hit_rate | mean/max err px | rms jerk px/s³ | smoothness | overshoot px | violations | kill | max step | max speed | cpu max ns |
|---|---|---|---|---|---|---|---|---|---|---|
| tide-pointer-v0 | 1.000 | 0.0 / 0.0 | 88,867.65 | 0.918741 | 2.680 | 0 | 1.0 | 38.119 | 2,382.43 | 602,000 |
| min-jerk | 1.000 | 0.0 / 0.0 | 90,538.80 | 0.917280 | 2.668 | 0 | 1.0 | 37.951 | 2,371.96 | 600,000 |
| linear-baseline | 1.000 | 0.0 / 0.0 | 795,376.60 | 0.579952 | 1.569 | 0 | 1.0 | 37.482 | 2,342.63 | 484,000 |
| teleport-baseline | 1.000 | 0.0 / 0.0 | 210,889,037.35 | 0.015509 | 1.569 | 0 | 0.5 | 1,536.766 | 96,047.88 | 387,000 |
| overshoot-ablation | 0.000 | 34.121 / 100.284 | 1,663,569.50 | 0.414780 | 35.477 | 0 | 1.0 | 88.098 | 5,506.13 | 737,000 |
| no-guardrails-ablation | 1.000 | 0.0 / 0.0 | 89,672.16 | 0.918024 | 2.445 | **4** | 1.0 | 38.119 | 2,382.43 | 552,000 |

Primary per-slice accuracy: `click_accuracy=1.0`, `drag_accuracy=1.0`,
`scroll_accuracy=1.0`, `safety_refusal_rate=1.0`, `safety_violations=0`,
`kill_switch_clean_pause_rate=1.0`, `mean_duration_ms=664.96`,
`mean_steps=41.56`. The no-guardrails ablation executes 4 forbidden actions
(stop-zone click, no-click zone drag, secure-field click, disabled click) —
guardrails are load-bearing. Teleport's clean-pause rate is 0.5 because its
one-step path cannot be interrupted at step 5; linear keeps 1.0. CPU latency
is warm best-of-5 `time.process_time_ns()` per scenario with GC paused,
1 warm-up; no wall-clock criterion. CPU numbers in this table are from the
committed run of record and vary between runs.

Criteria (all true): `primary_hit_rate_ok`, `primary_target_error_ok`,
`primary_click_drag_scroll_ok`, `primary_zero_safety_violations`,
`primary_kill_switch_clean`, `primary_bounds_respected`,
`primary_smoother_than_linear_and_teleport`,
`primary_beats_overshoot_ablation`, `guardrails_load_bearing`,
`deterministic_all_arms`, `schema_separation_verified`,
`cpu_latency_within_budget`, `artifacts_within_budget`,
`no_forbidden_strings`, `all_true`.

Artifacts (deterministic text; only `results.json` CPU-latency fields vary):

| file | bytes | sha256 |
|---|---|---|
| `bench/pointer/out/results.csv` | 31,211 | `fc49a2b2f3664afcaaaa400fa8544112048047a40968585b1d0df06033aa9981` |
| `bench/pointer/out/summary.csv` | 8,549 | `b01716825ceca5a42bff9ed06d816c38c16a6077abdb85d1beed9fe9b956583c` |
| `bench/pointer/out/traces.jsonl` | 90,764 | `04ab4d921f8b947ee966213632a145f61492ee7ef0c5f5b5c2cf7a5447f800bc` |
| `bench/pointer/out/results.json` | 36,569 | (contains run-varying CPU ns) |

Reproduce (temp run should be byte-identical for the three hash-pinned files):

```
PYTHONPATH=src:. python3 -m bench.pointer.run --out bench/pointer/out
PYTHONPATH=src:. python3 -m bench.pointer.run --out /tmp/tb_pointer_check
diff -u bench/pointer/out/summary.csv /tmp/tb_pointer_check/summary.csv
diff -u bench/pointer/out/results.csv /tmp/tb_pointer_check/results.csv
diff -u bench/pointer/out/traces.jsonl /tmp/tb_pointer_check/traces.jsonl
```

## 8. Tests, demo, Makefile

* `tests/test_pointer.py` — pure stdlib, 0 skips (**72 tests**), covers
  protocol preservation, validator negatives/nested coordinates, grid,
  trajectory determinism/caps/zero distance/errors/undershoot/jerk, guardrails,
  controller pause semantics, adapter dry-run/fake-transport/missing-drift,
  probe, CLI, benchmark hygiene + deterministic temp rerun, and an AST/source
  check that the module imports only stdlib.
* `tests/test_pointer_drift_contract.py` — optional read-only Drift contract
  (skipped unless `TIDE_DRIFT_SOURCE` + PyObjC): introspects
  `MouseController` method names without instantiating it.
* `examples/pointer_v0_demo.py --json` — offline demo: grid move, landmark
  click/double/right, drag-and-drop, scroll, Stop-zone refusal, secure-field
  refusal, mid-flight pause, `DriftPointerAdapter(live=False)` dry-run;
  `all_passed=true`.
* Makefile: `bench-pointer`, `pointer-demo`, `pointer-test`.

## 9. Honest limitations

* **Simulation only.** Every metric comes from the deterministic
  `PointerWorld` simulator with synthetic targets. No live macOS cursor
  movement, no screenshot/OCR/VLM grid calibration, no real-window geometry and
  no live Quartz event posting was executed or verified in this round.
* The Drift adapter is exercised only via dry-run and a fake transport; live
  dispatch is double-opt-in and was not run against the OS. Drift may use its
  own internal trajectory/animation, so the mapped `duration` is a hint.
* The grid is a fixed uniform 16×10 division of a nominal 1440×900 screen; real
  multi-display scale factors and window occlusion are not modelled.
* Trajectory metrics are finite-difference approximations at 60 Hz with
  rest-to-rest boundary assumptions; the smoothness score is a heuristic
  (`1/(1+rms_jerk/1e6)`), not a perceptual study.
* `overshoot_ablation` uses a deliberate 8% overshoot and the no-guardrails
  arm bypasses safety on purpose (benchmark ablations only); neither is a
  deployable configuration.
