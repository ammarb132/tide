# d7_world — Round 14 world-model transition & plan dataset

Deterministic pure-stdlib dataset for `tide-world-v0` (the tiny sparse-linear
forward-dynamics model). **Not** a neural / vision / 1–2B world-model corpus:
every row is a replay of the local synthetic worlds `TideSim`, `MultiAppWorld`
(latency_scale=0) and `BrowserWorld(FakeBrowserTransport(op_delay_ms=0))`.

## Files

| file | rows | purpose |
| --- | --- | --- |
| `states.jsonl` | 66 | compact secure-value-free pre-state pool (`tide.world.state.compact.v0`) |
| `transitions.jsonl` | 674 | single-step transition + counterfactual rows (`label.ok/changed/delta_class/undo_class/external_interference/expect_satisfied`) |
| `plans.jsonl` | 270 | multi-step plan candidates (clean vs corrupted/suboptimal on identical state + ledger context) |
| `meta.json` | — | counts, hashes, split isolation audit, class counts, limitations |

## Generator & ground truth

- Command: `PYTHONPATH=src python3 -m tide.generate_world --out data/d7_world --seed 0`
- Every action is executed on a real `Ledger`; labels come from the real `Outcome`,
  sanitised state-diff (`delta_class`), `goal_ok(expect, world.goal_view())`, and a
  fresh-ledger inverse-action replay (`compute_inverse_action`, or `undo` after `notes.new`).
- `undo_class`: `exact_reversible` = inverse ok and restored state hash equals the pre-state;
  `partial_reversible` = inverse ok but pre-state not exactly restored; `irreversible` = no
  safe inverse / failed inverse; `noop` = no semantic change or failed action.
- `changed` is literal snapshot-digest change; `delta_class` is semantic (bookkeeping
  counters such as `mutation_count` do not make a delta non-noop).
- External-event counterfactuals inject real `ledger.ingest_event(cause='external', key=...)`
  events; external interference is labelled only for the matching actor/surface key.

## Worlds, families, splits

- Transitions: 674 rows in 237 scenario groups;
  plans: 270 rows in 90 plan groups.
- Split sizes — train/val/test_heldout:
  transitions 497/95/82;
  plans 180/45/45.
- Families: `boundary_and_noop` (115), `clean_state_dynamics` (200), `expect_and_target_errors` (148), `external_interference` (72), `safety_walls` (55), `undo_and_reversibility` (84).
- Worlds (transitions/plans): TideSim 199/90; MultiAppWorld 234/90; BrowserWorld 241/90.
- Splits are assigned per `(world, family)` stratum and per plan world; a scenario
  group (with all its counterfactual variants) lives entirely in one split.

## Leakage audit (computed, not asserted)

- scenario-group overlap across splits: **0**
- payload / payload-token overlap across splits: **0**
- template overlap across splits: **0**
- secure-value leaks: **0** (secure element values are
  never read/copied; the state pool stores `value: null` for `secure: true` elements).

## Class coverage

- delta_class: app_focus=14, error=150, focus_elem=49, noop=65, note_clear=12, open_app=33, page_nav=114, placement=57, scroll=88, state_flag=3, text_append=71, undo_restore=18
- undo_class: exact_reversible=121, irreversible=276, noop=215, partial_reversible=62
- plan_ok: False=144, True=126

## Honest limitations

- Synthetic deterministic worlds only (TideSim, MultiAppWorld, BrowserWorld).
- Undo ground truth replays compute_inverse_action (or undo after notes.new) on a fresh ledger.
- BrowserWorld never restores exact hashes because bookkeeping counters change; its inverse cases are partial_reversible.
- Undo stack depth is estimated from recent ledger history (5-transition window).
- Plan labels use key-aware stale-rev semantics; the strict conductor executor is globally rev-based unless own-action events reconcile.
