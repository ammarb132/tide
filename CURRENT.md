# Tide — current state (2026-12-17, V2 full-control milestone)

**Public repo:** https://github.com/ammarb132/tide
**Read first:** [docs/V2_FULL_CONTROL.md](docs/V2_FULL_CONTROL.md) · [docs/PROTOCOL.md](docs/PROTOCOL.md) · [bench/parallel/README.md](bench/parallel/README.md)

**Phase:** P0–P1 + the V2 full-control milestone — evented multi-surface ledger,
ledger-backed DAG executor, locked `tb-parallel-v0.1`, verified `tide-d1-dag-v0`,
the first learned DAG planner `tide-plan-v0`, and the Tide ⇄ Drift engine bridge.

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
4. **Live loop landed in round 3** (`tide.live` + `tide.stream`): dry-run default, grounded
   L0 → tide-plan-v0 L2 cascade, guards, receipts, undo, six clocks; the only live dispatch
   was the opt-in safe-Calculator demo (verified; destructive refusal zero dispatch).
   Next: live microphone/ASR (not landed), DOM MutationObserver bridge, Playwright parallel
   Chromium harness, and a real SFT (1.5B–4B) planner.
5. Publishing the new dataset/weights cards + commit/push; CI runs 232 tests.

## Environment notes

- Machine: M3 Pro 18 GB, disk nearly full (3.6 GB free as of Dec 17) → keep artifacts small
  (weights 120 KB; d1_dag ~1.2 MB; bench out ~1.5 MB incl. traces).
- Python 3.15 stdlib only for tests (no numpy needed for the V2 modules).
- Playwright: `~/forgotten-sky-sanctuary/node_modules/playwright` (unchanged).
- Drift live source: `~/Library/Application Support/Ghosthand/source` (READ-ONLY).
