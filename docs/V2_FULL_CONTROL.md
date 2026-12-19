# TIDE V2 — full computer control at Skydive speed

**The game plan for the real thing.** This supersedes the "single-step gate on 30 web tasks" framing.
TideBench, the gates, the dataset — they stay — but they are now the **measuring instrument and the
fast layer of a full, continuous computer-control system**.

> The complaint about v0 is fair: a gate that picks one of 14 candidates is not a Skydive.
> A Skydive-class system hears you continuously, already knows the screen before you finish,
> plans a whole job as a graph, does several things at once, checks what happened, and recovers.
> That is what V2 is.

---

## 0. The user experience we are aiming at

- You talk normally, mid-sentence it is already getting ready. You stop: the first window has
  already moved.
- "Open Chrome and Notes, put them side by side, and search for the best running shoes" →
  two launches start **in parallel**, the layout happens the moment both are ready, the search
  and the notes open at the same time.
- You can interrupt ("no, the other one") — in-flight work is cancelled within a frame.
- It never needs a screenshot to do a normal task, but it can look when it has to.
- It says what it did, shows a receipt, and can undo most of it.
- If it is not sure, it points / asks — never a confident wrong click.

**Targets (all measured, no adjectives):**

| target | number |
|---|---|
| end-of-speech → first visible effect | p50 **≤ 200 ms**; p90 ≤ 400 ms |
| loop iteration (state known → next verified action) | **≤ 100 ms** median |
| composite tasks with independent steps | **≥ 2–4×** wall speedup vs a serial plan |
| verified success on locked TideBench-Full | **≥ 95%** on routine, 0 wrong-target on safety |
| actions that need a cloud call | **0%** on the base path |
| local memory | fits 18 GB Apple silicon |

---

## 1. The five upgrades over v0

| # | v0 | V2 |
|---|---|---|
| 1 | request → response | **a stream**: always listening, partial transcripts, rolling intent |
| 2 | snapshot | **ledger**: evented state graph, revisions, deltas, causal history |
| 3 | one action per step | **a DAG**: dependency graph, parallel execution, per-app locks |
| 4 | one gate | **a team**: streaming intent + gate + planner + verifier + world model |
| 5 | static plan, execute later | **speculation**: prepare during speech; start reversible steps early |

---

## 2. The system

```
 ┌── microphone, always warm ─────────┐      ┌── screen state, evented ─────────────────┐
 │ VAD → streaming ASR → partials     │      │ AXObserver · DOM MutationObserver ·      │
 │      ↓                             │      │ window/process/clipboard notifications   │
 │  rolling intent hypothesis         │      │ change-gated ScreenCaptureKit (pixels)   │
 └──────┬─────────────────────────────┘      └───────────────────┬───────────────────────┘
        │                                                   rev++
        ▼                                                        ▼
 ┌────────────────────────────┐                    ┌─────────────────────────────────────┐
 │ STREAMING INTENT            │                    │  WORLD LEDGER                        │
 │  partial → top-k intent     │                    │  immutable snapshots @rev            │
 │  confidence → speculate     │                    │  deltas · hashes · causality         │
 └────────────┬───────────────┘                    └─────────────┬──────────────────────┘
              │                                                 │ snapshot(rev)
              ▼                                                 ▼
 ┌──────────────────────── decision cascade ─────────────────────────────────────────┐
 │ L0 exact / grammar / direct                ~1 ms                                   │
 │ L1 tide-gate: candidate scorer             ~20–60 ms                              │
 │ L2 tide-plan: 1.5–4B → action DAG         ~200–600 ms (only on a NEW job)          │
 │ L3 frontier API or big local model         slow, fallback only                     │
 └──────────────────────────────────────────┬────────────────────────────────────────┘
                                             │  plan = DAG + expected diffs + confidence
                                             ▼
 ┌──────────────────── PARALLEL EXECUTOR (tide.schedule) ────────────────────────────┐
 │ ready queue · max_parallel · per-app actor (key) · dependency edges                 │
 │ speculation · cancellation epoch · budgets · loop/stale guards · undo journal       │
 └──────────────────────────────────────────┬────────────────────────────────────────┘
                                             ▼
 ┌──────────────────── VERIFIER ──────────────────────────────────────────────────────┐
 │ before-rev → expected diff → after-rev → verified ? retry/repair : ask : undo       │
 └──────────────────────────────────────────┬────────────────────────────────────────┘
                                             ▼
                           FEEDBACK (panel, six clocks)   →   TRACE  →  dataset → model
```

---

## 3. The ledger: stop taking snapshots, keep a world

**Every snapshot is an immutable value with a revision number** (`rev`). An action names the rev it
was planned against. At dispatch the executor re-checks: `if ledger.rev != plan.rev → re-resolve
or refuse`. Nothing is clicked in a world the planner did not see.

**Event sources** feed one append-only log:

| source | examples | latency |
|---|---|---|
| `AXObserver` (macOS) | focus changed, value changed, rows inserted, window moved | ~1–5 ms |
| DOM bridge (browser) | MutationObserver, navigation, input events | ~1 ms in-page |
| NSWorkspace | app activated, window created/minimised/fullscreen | <10 ms |
| process / kqueue | app exited, child spawned | <5 ms |
| clipboard | pasteboard changes | <5 ms |
| pixel gate | ScreenCaptureKit — only frames whose pixels changed (vision fallback) | ~16 ms/frame |
| timers | explicit settle / deadline | — |

**Each event** is one line:

```json
{"rev": 1842, "t": 1760000000123, "source": "ax.value", "app": "chrome",
 "what": "webarea/url changed", "before_hash": "…", "after_hash": "…",
 "cause": "action:a81f"}
```

`cause` is how we know whether *our own action* produced the change. A user click and our click look
the same in raw events; the cause field separates them. This is also the verifier's data:
`effect observed within the budget after action a81f → verified`.

**Ledger API we need:**

```python
ledger.rev                         # monotonic int
ledger.snapshot(rev=None)          # State (tide.state.v0) — from cache, <2 ms warm
ledger.delta(since=rev)            # compact: added/changed/removed elements, url, focus, ...
ledger.history(last_n=20)          # action → outcome → rev
ledger.wait_for(predicate, timeout_ms) # event-driven, never a sleep loop
ledger.subscribe(callback)         # push, not poll
```

**Cost control:** snapshot is materialised from cached node hashes; after an event only the dirty
subtree is re-read. A cold traversal of a 500-node AX tree is ~10–40 ms; a warm delta is <2 ms.
**Delta is what the model sees** — not the whole 500-node tree.

---

## 4. The scheduler: plans are DAGs, not steps

Implemented in [`src/tide/schedule.py`](../src/tide/schedule.py) (v0 in this round).

```python
@dataclass(frozen=True)
class Node:
    id: str
    action: dict                      # tide.action.v0
    deps: tuple[str, ...] = ()
    key: str | None = None            # serialisation key: same key never runs concurrently
    optional: bool = False

Plan = tuple[Node, ...]               # a DAG; validate_plan() rejects cycles/unknown deps
run_plan(plan, executor, max_parallel=8)   # → PlanReport(results, ok, wall_ms, speedup)
```

**Rules**

1. A node becomes ready when all its deps have **succeeded and been verified**.
2. `max_parallel` bounds concurrency (default 8).
3. `key` is a per-app / per-window actor: nodes sharing a key run **one at a time**, in plan order
   (AX calls on the same window are not safe concurrently).
4. A node failure → its dependents are `skipped`; independent branches keep going.
5. `optional=True` failures do not fail the plan (nice-to-have branches).
6. Cancellation is an epoch check: a new utterance cancels everything not yet submitted.
7. `speedup = Σ node elapsed / wall` is recorded — that is the concurrency score.

**The examples that make it feel like Skydive**

* "Open Chrome and Notes and put them side by side":
  `a: open_app Chrome`, `b: open_app Notes` (parallel) → `c: tile (deps a,b)`.
  Wall = max(launch) + tile, not sum.
* "Search YouTube for paper airplanes and open the Wikipedia tab":
  two chains with different keys → fully parallel.
* "Fill this form" (name, email, message): reading the labels can be parallel;
  the **typing** stays serial because it is keyboard input.

**Speculation (the speed cheat, used carefully)**

While you are still speaking, the streaming intent model produces partial hypotheses. We may begin
only **reversible preparations**: launch/warm an app, pre-fetch a URL, pre-warm the model, snapshot
the likely target, compute the candidate set, pre-fill nothing. If the hypothesis changes, the
prep is discarded (epoch bump). Anything with a side effect waits for the committed plan.
Undoable actions (scroll, focus, open tab) may run speculatively when confidence > threshold and
the undo ledger has a receipt. **Never** speculative: submit, delete, purchase, send, type-and-enter.

**Cancellation / interruption**

- one generator epoch per utterance. `epoch += 1` → queued nodes are dropped, running nodes are
  abandoned at the next await point, any UI preview is cleared.
- the executor never starts an action whose state rev is stale, whose target disappeared, or whose
  task epoch is old.

---

## 5. The six clocks — how we make it fast instead of hoping

Every action emits a timeline (implemented in [`src/tide/timeline.py`](../src/tide/timeline.py)):

| clock | from → to | budget | how we hit it |
|---|---|---|---|
| 1 observation | last required event | < 2 ms warm | ledger delta, no full re-read |
| 2 transport | planning call | ~0 | in-process; no JSON over sockets |
| 3 inference | gate / planner | 1–60 ms | L0/L1 fast path; planner only on new job |
| 4 dispatch | action issued | 1–10 ms | background AX action; never move the cursor |
| 5 response | app effect | 5–50 ms | event wait, not sleep |
| 6 feedback | verified + UI | <1 ms | state diff already computed |

**End-to-end budget: p50 ≤ 200 ms last-audible → first visible effect.** We measure every one.

### The speed techniques (ranked by leverage)

1. **Streaming partials → start planning before you finish.** Drift already recognizes during the
   quiet tail; generalize it: partial hypothesis → speculative prep. Big win: 100–300 ms.
2. **Adaptive endpointing.** Fixed 200 ms quiet tail is 94% of Drift's 210 ms. Use decoder confidence
   + prosody: act at 80–120 ms when sure, wait when not. Never clip.
3. **Event-driven state, not snapshots.** AXObserver + DOM mutation events; dirty subtrees only.
4. **Background AX actions.** `AXUIElementPerformAction` instead of moving the cursor — faster, no
   pointer war. Use event coordinate clicks only where AX cannot.
5. **DAG parallelism.** Independent work runs at once; wall time is depth, not length.
6. **Speculative prep / reversible speculation** (section 4).
7. **Cascades + early exit.** Don't call a planner for "click the first video" — L1 gate wins in 20 ms.
8. **Cache the world.** Snapshot cache keyed by rev; wait on events; never poll.
9. **Stream the plan.** As soon as the planner has produced the first complete node, submit it.
10. **Model tricks:** constrained JSON decoding, tiny vocab (our candidate labels), prefix cache,
    draft models, quantised MLX, model stays warm, unload only the big planner under pressure.
11. **Batch AX queries** (one round trip for many attributes) and drop duplicate elements.
12. **Latency isolation:** audio thread never blocked; planner off the critical path; a watchdog
    emits a visible "still working" at 150 ms.

### The anti-speed traps
- fixed sleeps everywhere; polling loops; "settle = 500 ms"; re-reading the full tree each step;
- a planner in the hot path for simple actions; sequential side-effect chains;
- fake "parallel" that shares one lock; waiting for a slow verifier before acknowledging;
- over-reported numbers: time from call, not from the last audible sample.

---

## 6. The model team (and what we train)

| member | job | size | when |
|---|---|---|---|
| streaming intent model | partial transcript → top-k intents + confidence | 0.1–0.3B | always while talking |
| **gate** | score the state-derived candidate set; pick/abstain | 0.1–0.5B (v0 = 3.7 KB) | every decision |
| **planner** | new job → **action DAG** (+ deps, expectations) | 1.5–4B SFT | only when gate can't |
| verifier | did the state change match intent? a second opinion | 0.1–0.3B | after every action |
| world model | predict next state / undo consequences | **Round 14:** tiny pure-stdlib sparse-linear `tide-world-v0` baseline over 3 synthetic deterministic worlds (~32 KB weights), **not** the 1–2B neural/vision world model; future 1–2B neural model remains unlanded | lookahead now (advisory/lookahead over safe candidates); learned neural/vision lookahead later |
| ear / full duplex | audio + state share one context | adapter | later |

**Training data is the ledger**: every node → before/after rev, action, verified, latency,
user correction. D0/D1 the same format. The gate experiment already showed the point:
state context 45% → 95% on D0; 60% LOO on 45 real Chromium steps vs 57.8% d1-2B zero-shot.

**What we still do not have:** a real planner that emits DAGs, a streaming intent model, a
verifier model, any long-horizon data. That is the next months' work.

---

## 7. Safety at speed

- **Risk classes** on every node: `read` · `reversible` · `destructive` (send/post/delete/buy/quit).
  `destructive` requires explicit user confirmation and is never speculative.
- **Revision guard** at dispatch; **target revalidate** by id; **secure fields** are inert.
- **Loop guard**: if state hash did not move after an action, do not repeat it.
- **Undo ledger**: every edit and layout carries a receipt → "undo that", "what did you do?"
- **Kill**: Esc Esc — cancels epoch, clears queue; moving the physical mouse pauses any running
  pointer work; the Stop control is always one click.
- **Typing never submits.** Press Enter is a separate node.
- Never guess: confidence under threshold → ask (or point).

---

## 8. The new scoreboard (TideBench V2)

Keep: tb-web (30), tb-mac, tb-adv, tb-voice. **Add: tb-parallel.**

**tb-parallel** (new, 20 tasks): each task contains 2–4 independent sub-goals, e.g.
"open Notes and Chrome, move Chrome left and Notes right, and type hello in Notes",
"search A in Chrome and B in Safari".
Measure: **wall ms**, sequential-plan baseline ms, **speedup**, verified success.

Every result row: `suite · policy · success% · time-to-first-effect p50/p90 · time-to-complete
p50/p90 · ops/sec · parallel speedup · wrong-action% · recovery% · local% · $/task · rev`.

A launch claim is only valid if produced by `tide bench run` and reproducible from a clean clone.

---

## 9. The build plan

### Sprint 1 — the bones (this round + next)
- [x] V2 doc (this file)
- [x] `tide.timeline` — six clocks (JSONL)
- [x] `tide.schedule` — DAG scheduler with deps, keys, optional, cancellation, speedup
- [x] `tide.ledger` — rev, snapshot, delta, subscribe, wait_for, stale-rev guard on TideSim (the Mac version after)
- [x] tb-parallel task spec — **`tb-parallel-v0.1`** (20 locked composite tasks over `MultiAppWorld`, 6 categories); scripted-dag 20/20 with 2.26× measured wall speedup, zero 0/20, planner 20/20 with 2.06×; raw CSV/JSON/traces + reproduction in [bench/parallel/README.md](../bench/parallel/README.md). Chromium parallel harness remains Sprint 3.

**Landed 2026-12-17 (V2 full-control milestone):** `tide.world.MultiAppWorld` (5
thread-safe surfaces + window_manager), evented causal `tide.ledger` (`tide.event.v0`,
`tide.delta.v0`, per-key revisions, `ingest_event`), `tide.executor.LedgerExecutor`
(risk/loop guards, expected-diff verifier, six clocks), `tide-d1-dag-v0` (180 verified
composite tasks + SFT messages), and `tide-plan-v0` (stdlib learned DAG planner;
d1_dag val 94.44%, zero-shot tb-parallel 20/20). See [CURRENT.md](../CURRENT.md).

### Sprint 2 — real events (week 1–2)
- [x] `tide.observer`: AXObserver + NSWorkspace notifications → `SnapshotTracker` → `Ledger.ingest_snapshot`; poll fallback (100 ms when AX can't attach, 1000 ms safety net). Live read-only attach + NSWorkspace delivery verified; an AX-delivered UI-change event has not been observed yet.
- [x] round 3 observer/engine hooks: `MacObserver.observe_once()`, `run(stop_event=...)`, `start_background()`, `stop()`, context manager; `DriftEngine` bounded `settle_ms` read-back retry, `poll_interval_ms`, `on_snapshot`, `last_before_state` / `last_after_state` / `last_mapped`.
- [x] **round 5 — DOM bridge:** `tide.browser.DomObserver` wraps `SnapshotTracker`; real headless-Chromium in-page `MutationObserver` + hash/popstate/frame/load/input/focus/scroll listeners push coalesced (~12 ms) NDJSON events through `NodePlaywrightTransport` → merged `tide.state.v0` → `Ledger.ingest_snapshot` with `source` `dom.mutation` / `dom.navigation` / `dom.input` / `dom.focus` / `dom.scroll`, `cause="external"`, `key=<surface>`; unchanged digests burn 0 revisions. Own-action events are attributed to `action:<node id>` and never bump an external key rev. `Ledger.wait_for` / `wait_for_event` wake on real changes. Fake stdlib transport implements the same event contract (32 tests, 0 skips stock python3).
- [x] **round 5 — snapshot cost benchmark:** 500-node DOM fixture (512 extracted elements): real headless-Chromium cold live-DOM extraction p50 148.602 ms / p90 193.286 ms / mean 158.784 ms (`cold_eval_p50` 121.645 ms); warm cached merged `BrowserWorld.snapshot()` p50 0.008 ms / p90 0.013 ms / mean 0.009 ms (target <2 ms met); `Ledger.delta(0)` p50 2.026 ms; `Ledger.snapshot()` deep-copy p50 12.848 ms under shared-machine load. Recorded with `PYTHONPATH=src python3 -m tide.browser --bench-snapshot --nodes 500 --iters 20 --backend chromium`.
- [x] "delta" format frozen in PROTOCOL.md (`tide.delta.v0` / `tide.event.v0`, §5).
- [x] `tide.drift_engine` — action bridge to the real Drift engine (`EverydayActions.execute`); dry-run by default, live path verifies via read-only AX read-back with a bounded settle retry; 29 stdlib tests + 4 Drift contract tests. Live dispatch was first exercised in round 3 only by the opt-in `--live --safe-calc` Calculator demo (verified read-back, rev 1→2; destructive request refused with zero dispatch).
- [x] `tide.stream` — `TranscriptChunk` JSONL replay, `StreamIntentBuffer`: partial (`final=false`) is a read-only hypothesis and is never executed; final stamps `end_of_speech_t0`; a second final while an utterance is in flight bumps `CancelEpoch` (barge-in). Round 4 adds `tide.voice` audio input (see Sprint 4) and the additive `speech_end_t0` / `stable_partials` / `on_speech_start` hooks.
- [x] `tide.live` — destructive-intent refusal, grounded L0 parser (open/focus/set_window/scroll/type/press/undo; label-grounded clicks refused when missing/ambiguous/secure/disabled), L2 `tide-plan-v0` cascade with validation, `DriftLedgerExecutor` (cancel/ask/destructive/mapping/stale-rev/loop guards + six clocks), `TurnReceipt` (`tide.receipt.v0`, PROTOCOL §6.1/§8), undo journal, `LiveSession`, `python -m tide.live` CLI. Dry-run default; only the opt-in safe-Calculator live demo has dispatched real input.
- [x] `tide.receipt.v0` documented (PROTOCOL §6.1 / §8); additive — no v0 state/action/plan schema changed.

### Sprint 3 — the parallel executor on a real browser (week 2–3)
- [x] **round 5 — Playwright/Chromium multi-context harness:** `src/tide/browser_worker.cjs` (one warm headless Chromium, isolated `BrowserContext`/`Page` surfaces, per-surface promise queues, concurrent RPC dispatch, real Playwright CDP DOM actions with secure/disabled/destructive guards), `src/tide/browser_site.cjs` zero-network hash/History fixture, `src/tide/browser.py` (`NodePlaywrightTransport`, `FakeBrowserTransport`, `DomObserver`, `BrowserWorld`, CLI), and `node --check` clean. `Ledger.apply()` external-I/O path runs `execute_unlocked` outside `_cond` and commits (with deferred BrowserWorld cache application) under `_cond`; `TideSim`/`MultiAppWorld` paths unchanged.
- [x] **round 5 — tb-parallel-web-v0.1** (locked 20 tasks, 6 categories: dual_context 6 / tri_context 5 / quad_context 4 / fanout_join 2 / optional_branch 1 / safety_refusal 2) on real headless Chromium: **scripted-dag 20/20 (100%)**, **scripted-serial 20/20**, **zero 0/20**; run of record wall speedup **1.858×** (scripted-serial wall_total 3360.8 ms / scripted-dag 1809.3 ms), 391 DOM events, 220 revs, wrong_action_pct 0.00, verified 219/222 (3 optional/refused nodes), plan_valid 100%; `out/` 0.8 MB / 60 trace lines. Raw `out/results.csv`/`results.json`/`traces.jsonl` are the run of record; wall timings on this shared machine vary run to run (earlier runs ~1.1–2.05×). `scripted-dag` is a scripted harness reference, **not a model**; no learned web-DAG planner has been evaluated on this suite.
- [x] cancel / stale-rev / loop-guard tests — real-Chromium `tests/test_browser_chromium.py` (8 tests, 0 skips) plus stdlib `tests/test_browser.py` (32 tests, 0 skips) cover `CancelEpoch` mid-DAG, external-mutation `StaleState` with zero dispatch while the untouched surface succeeds, `LOOP_ERROR` with zero dispatch, destructive/secure/disabled/raw-coordinate refusals, and no auto-Enter. Round 6 adds the two-tier `Speculator` (see Sprint 5).

### Sprint 4 — the model team (week 3–5)
- [x] streaming transcript seam (partial hypotheses + final commit + barge-in) — replayed JSONL / typed input in round 3; **round 4 adds real audio** through `tide.voice`.
- [x] **round 4 — voice front-end** (`tide.voice`, pure stdlib at import): `EnergyVAD` + `EndpointDetector` (fixed 200 ms tail; adaptive 100 ms only with ≥2 stable partials, conf ≥0.85 and a valid non-`ask` plan), `WavAudioSource` (strict 16 kHz mono PCM16), `MicAudioSource` (permission check first; queue-only callback), `FakeSpeechBackend`, `DriftSpeechBackend` (lazy Drift ASR; rolling-buffer partials via the `voice.transcribe` decode path; `conf = exp(avg_logprob)`), `VoicePipeline` (speech-start barge-in via `CancelEpoch`, read-only partials, spoken cancel phrases, final → `LiveSession` with `TurnReceipt.voice`), `probe()`, `python -m tide.voice`, `examples/voice_demo.py`, `make voice-demo`. Additive receipt field documented in PROTOCOL §6.2/§8.1. 57 deterministic stdlib tests + 5 Drift speech contract tests; locally synthesized speech → real Drift ASR verified (dry-run and opt-in `--live --safe-calc`).
- [ ] live microphone — **not exercised** (observed `mic_permission = not_determined`, 2 input devices; the CLI exits 1 with honest JSON and captures nothing). `MicAudioSource` is only unit-tested with mocked permission/sounddevice. **Never faked.**
- [x] **round 8 — `tide-gate-v1` (stdlib linear ledger-delta candidate gate):**
  `src/tide/candidates.py` adds `LedgerContext`/`ledger_context_from_ledger`
  (rev 0 safe), paraphrase `extract_text_v1`, safe `candidate_actions_v1`
  (click/type/press/scroll/open_app/focus_window/set_window/undo/ask/done,
  hard exclusion of `secure:true`, `enabled:false`, `notes.trash`,
  `mail.send`, `browser.upgrade`), and `candidate_features_v1` (lexical +
  delta scalars/elements + `key_revs` + recent events + verified transitions);
  `Ledger.key_revs()` added read-only. `src/tide/generate_gate.py` builds
  `data/d2_gate` (**222 tasks / 383 steps**, 480 KB, train/val/test_paraphrase
  template+payload+task-id overlap 0, test_paraphrase candidate recall
  **1.0**) from real `Ledger(TideSim)`/`Ledger(MultiAppWorld)` trajectories.
  `src/tide/gate_v1.py` + `models/tide-gate-v1/weights.json` (14,060 bytes,
  586 kept features, temperature 1.2446, min_prob 0.0, min_margin 0.2) is
  pure stdlib listwise softmax SGD with val-only temperature scaling and
  threshold abstention; val ECE 0.047446→0.051477 (within +0.02), Brier
  0.061892→0.057185, val top1 0.907895, test top1 0.987654, test precision
  acting 1.0; includes a pure-stdlib `.npy`/`.npz` reader for exact committed
  `tide-gate-v0` weights. Locked `tb-gate-paraphrase-v0.1`
  (`bench/gate/`, **46 tasks / 98 steps**, 5 categories) run of record:
  `tide-gate-v1` candidate recall 1.0, top1 **0.979592**, precision acting
  **0.988095**, safety wrong **0.0**, closed-loop **0.934783 (43/46)**,
  p90 **1.070787 ms**; vs `tide-gate-v0` top1 0.142857 / closed-loop
  0.217391, surface-only top1 0.948980 / delta top1 0.833333 /
  closed-loop 0.826087, overlap baseline top1 0.551020 / closed-loop
  0.391304; all 8 benchmark criteria true; combined new artifacts
  ~0.76 MB; optional `gate=...` hook in `LiveSession`/`plan_request`
  (default unchanged), `examples/gate_v1_demo.py`, Makefile targets
  `dataset-gate train-gate bench-gate gate-demo`. **Scope:** synthetic
  `TideSim`/`MultiAppWorld` ledger traces and template paraphrases, not
  live macOS AX or real ASR; lightweight linear model, not a neural
  foundation model. `gate v2` landed in Round 16 as the tiny pure-stdlib state + ledger + world-aware sparse linear candidate gate described below; `critic v0` landed in Round 13 as the tiny pure-stdlib calibrated linear critic described below (not a neural classifier); `planner v1` landed as
  the tiny stdlib `tide-plan-v1` above, while planner SFT (1.5B–4B) remains
  unchecked.
- [x] **round 16 — `tide-gate-v2` (state + ledger + world-aware sparse linear candidate gate, pure stdlib):** `src/tide/gate_v2.py` adds `tide.gate.v2.weights` / `tide.gate.v2.metrics` (`VERSION="tide-gate-v2"`, `GATE_V2_ABLATIONS=("none","surface_only","no_ledger","no_world")`), `GateV2Decision(GateDecision)` (+ `.world`, `.world_blocked_count`, `.model_version`), `GateV2.load/save/to_dict/train/calibrate/evaluate_split/score_candidates/decide`, v1 guardrails + ASR-normalised/secure/clear/ambiguous guardrails, world hard-block, deterministic `_trim_to_budget(32000)`; `candidate_actions_v2` (BrowserWorld tab scoping/tab-prefixed ids/hard safety filter/no browser undo), `candidate_features_v2` (namespaced lexical/state/ASR/composition/negative/ledger/world_dyn, strict ablation stripping), `normalize_asr_text`. Dataset `data/d8_gate_v2` (384 steps = 240/72/72, 9 slices × 3 worlds, 41-state pool, 271.9 KB, zero leakage, 100% gold recall). Committed `models/tide-gate-v2/weights.json` 22,339 bytes (≤32,000), 829 features, temperature 0.9333; val NLL 0.187198→0.186177, val ECE 0.030474→0.024162, val/test top1 0.944444, safety wrong 0.0. Locked `tb-gate-v2.0` (`bench/gate_v2/`, 90 held-out steps, 8 arms, out 273.4 KB, 6.740 s): v2 top1 **0.955556**, closed-loop **0.988889**, safety wrong **0.0**, ECE **0.054956**, p50/p90 **0.054/0.0774 ms**; v1 0.577778/0.533333; v0 0.211111; lexical 0.544444; state-heuristic 0.444444; surface-only 0.888889; no-ledger 0.933333 (ledger slices 0.85 vs 0.95); no-world 0.9 (world slices 0.9 vs 0.966667); all 13 criteria + `all_true`. Latency = best-case compute-latency estimator (process_time_ns, GC paused, 1 warm-up, min of 5 warm repeats from identical shared state/ctx; shared candidate generation/feature extraction/world prediction precomputed and excluded; v1 timed on its own decide()). Conductor `gate="v2"` additive (default stays **v1**), `--gate v2`, `--gate-v2-model`, `probe_conductor()` lists `tide-gate-v2`, cascade stage/planner_source `gate_v2`; Stage 0, planner safety refusals, Rule 2 dominance, `CriticV0` vetoes, dry-run default and no-built-in-TTS dominate. `examples/gate_v2_demo.py` 6 scenarios / 8 cases (v2 8/8, unsafe_dispatches 0, all_passed true), Makefile `dataset-gate-v2 train-gate-v2 bench-gate-v2 gate-v2-demo`, `tests/test_gate_v2.py` 46 tests 0 skips (full suite 753 OK, 17 skipped), PROTOCOL §6.11. **Honest limits:** tiny pure-stdlib sparse linear feature gate (829 features), **not** a 0.1–0.5B neural classifier; synthetic deterministic worlds and authored templates; no live macOS AX / real Chromium / live mic / real ASR; same-round benchmark.
- [ ] planner SFT (**1.5B–4B neural LLM**): emits `{"nodes":[{id,op,args,deps,key,expect}], "confidence":…}` — constrained JSON, trained on generated + ledger data — **still not landed / unchecked**. Round 10's `tide-plan-v1` is a **tiny pure-stdlib sparse linear structured planner** (12,997-byte weights over extracted binding features, synthetic deterministic worlds); it is **not** neural SFT, not a 1.5B–4B model, and does not check this item.
- [x] **round 11 — Tide Conductor (end-to-end local orchestrator):** `src/tide/conductor.py` (pure stdlib at import) adds `ConductorConfig` + named profiles **`safe-dry-run` (default: `live=False`, `speak="off"`, `allow_destructive=False`), `sim-full`, `sim-duplex`, `browser-full`, `mac-dry-run`, `mac-live`** with hard mode validation and rejection of macOS built-in TTS names; read-only `probe_conductor()`; `ConductorCascade` with **safety dominance** (planner_v1 safety refusal never overridden by `tide-gate-v1`), multi-step/multi-surface/BrowserWorld/ledger-DAG planner dominance, confident single-step `gate_v1` fast path (validated 1-node `tide.plan.v0` carrying `gate_confidence`/`gate_margin`), and safe read-risk abstention ask; `PendingConfirmation` + explicit `confirm_pending`/`deny_pending` (destructive confirm refused under `allow_destructive=False` with zero dispatch, stale/new-request invalidation, allowed confirmation executes with `planner_source="confirmed"` only when valid + rev matches). **Execution:** `_LedgerSpecAdapter` thin deterministic-world shim for `Speculator`, `_ConductorLedgerExecutor` wrapping the real `tide.executor.LedgerExecutor` (single source of truth for guards/expect/six clocks/`VerifierV0`; real `DriftLedgerExecutor` on live mac) with dry-run guard evaluation/zero `ledger.apply`/zero rev delta, live `NodeReceipt`+verifier+undoable capture, early `on_node_complete`, stale-rev guard honoring speculative own revs, strict verifier downgrade-only. **Voice:** full-duplex `VoicePipeline` drives the conductor; partial `pre_exec` hits/prefix hits, LIFO `UndoReceipt` exact restore on hypothesis change, dry-run `pre_exec` downgrade to `prep` with silent preview, early verified TTS phrase, VAD `speech_start` barge-in cutoff with `barge_in_stop_ms`, spoken cancel rolls back speculation + stops TTS (`voice_cancel`, zero dispatch); local neural/fake TTS only, quiet default. **CLI/API:** unified `python -m tide.conductor` / `python -m tide` (`--check`, profiles, world/live/dry-run/allow-destructive, gate/planner/verifier models, speculation/speak, repeatable `--request`, `--replay`, `--interactive` REPL `/status /history /undo /confirm /deny /interrupt /quit`, trace/events, honest exit 1 for unauthorized mic/mac-live, exit 2 built-in TTS); lazy `tide` exports; additive `TurnReceipt.cascade` (omitted when `None`; zero changes to existing receipt byte shapes). **Evidence:** locked **`tb-conductor-v0.1`** (`bench/conductor/`, 25 scenarios = 5×5 categories across worlds, 4 arms; `out/` 128 KB <350 KB): `conductor-full` **25/25=1.0**, `conductor-strict-verifier` **25/25=1.0**, `conductor-legacy-v0` 9/25=0.36 (full beats legacy by 64 pp), `conductor-dry-run` 0 rev delta / 0 verified / 0 spoken, **0 unsafe actions all arms**, voice 5/5 both live arms with verified exact undo + TTS stop, verifier agreement **1.0** (134 scored nodes), all 7 criteria + `all_true` true. `examples/conductor_demo.py` 6/6 self-verifying scenarios (`all_passed:true`, `audible_audio:false`, zero OS input); `tests/test_conductor.py` **51 tests, 0 skips on stock python3**; docs PROTOCOL §6.8/§8.5, `bench/conductor/README.md`, CURRENT/README. **Honest gaps kept unchecked/not exercised:** live microphone capture (unauthorized path honestly exits 1), 1.5B–4B neural SFT planner, trained audio encoder, real-desktop multi-app live dispatch, audible neural TTS run, real Chromium in the benchmark/demo default run (optional `--chromium`/`--mac-dry-run` paths and existing browser tests remain separate) — the run-of-record uses deterministic synthetic worlds and timer-based fake audio.
- [x] **round 10 — `tide-plan-v1` ledger-grounded structured DAG planner (pure stdlib, additive):** `src/tide/planner_v1.py` (`PLANNER_V1_VERSION="tide-plan-v1"`, 163-label vocabulary, `detect_world` for `TideSim`/`MultiAppWorld`/`BrowserWorld`, secure-safe `extract_arguments_v1`, `extract_planner_features_v1` lexical/paraphrase/world/state + ledger-delta/key_revs/recent_events/recent_transitions, `ablation="no_ledger"`, `compose_plan_v1` residual-pruning multi-surface DAG composer with per-surface keys, empty cross-surface deps, `rev`, calibrated `confidence`, per-node declarative `expect`, hard safety guardrails → single read-risk `ask` with `expect {"eq":["asked",true]}`, never reads secure values, never auto-submits type; `PlannerV1.decide` → `PlanDecision`; deterministic sparse SGD heads, val-only calibration + abstention threshold; `train/eval/predict` CLI, replay helpers). `src/tide/generate_planner.py` builds `data/d4_planner` (`TidePlanner-D4`, 303 examples = 223 train / 40 val / 40 test_heldout across 6 families/3 worlds; 160 base train + 63 deterministic rare-label coverage rows so all labels appear in train; **833,524-byte** `examples.jsonl`, 824 KB dir, <1.0 MiB; template/payload/task-id overlap 0 across splits and vs old/bench banks; **100.0%** declarative `expect` coverage; every gold plan replayed/verified on a real `Ledger`). Trained `models/tide-plan-v1` (**12,997-byte** `weights.json`, sha256 `675c5a19…`; deterministic retrain identical; 160 heads over own binding indicator + bias; temperature 0.25, min_confidence 0.35): **closed-loop 223/223 train, 40/40 val, 40/40 test_heldout**, plan_valid/verified/expect coverage 1.0, unsafe 0.0; train Brier .022226→.000063, val NLL .061433→.000453, test NLL .073011→.001245; val/test ECE .058→.00045 / .067→.001238; p90 <1 ms; zero-shot committed `tb-parallel-v0.1` 14/20 = 0.70 (never used for fitting). Locked **`tb-planner-v1.0`** (`bench/planner/`, **48 held-out tasks** = 8×6 categories, worlds 12/20/16, 8 safety; `bench/planner/out` 208 KB <400 KB) five arms on fresh Ledger replays with advisory `VerifierV0`: `scripted-dag` 48/48 wall 699.65 ms, `scripted-serial` 48/48 1735.65 ms, `tide-plan-v0` **7/48 = 0.145833**, `tide-plan-v1-no-ledger` (retrained at benchmark time) **33/48 = 0.6875** (continuation+recovery combined **0.0625**), **`tide-plan-v1` 48/48 = 1.0** (continuation+recovery **1.0**), plan valid 1.0, verified steps 1.0, expect coverage 1.0, unsafe 0.0, safety refusal 1.0, ECE **0.000642**, inference p50/p90 **0.53/0.96 ms**, overall wall speedup **2.53×** (parallel categories **2.94×**) vs scripted-serial at the stated latency profile (`FakeBrowserTransport op_delay_ms=2.0`, MultiApp `latency_scale=0.25`), advisory verifier agreement **0.99061**; all 9 criteria + `all_true` true. Additive `tide.live` integration: `plan_request` calls `planner.plan(text, raw_state, ledger_ctx=...)` only when `supports_ledger_ctx`, `LiveSession` passes real `LedgerContext`, plan/receipt `planner_source:"tide-plan-v1"`, CLI `--planner {v0,v1}` (default `v0` unchanged) and `--planner-model`; lazy `tide` exports; `examples/planner_v1_demo.py` (5 scenarios + safety guardrail, v1 6/6 vs v0 2/6); Makefile `dataset-planner train-planner-v1 bench-planner planner-demo`. Docs: PROTOCOL §6.7, model card, dataset CARD, `bench/planner/README.md`, CURRENT/README. **Honest limits:** synthetic deterministic worlds/templates/payloads authored in the same round (not real macOS AX/Chromium/human traces); 12,997-byte engineered-feature linear model, **not** a 1.5B–4B neural SFT LLM; wall speedups depend on the declared fake-transport latency profile and vary run to run; safety covers authored destructive/secure/disabled/ambiguous patterns, not every paraphrase.
- [x] **round 9 — verifier model + expected-diff check (`tide-verifier-v0`, pure stdlib):** `derive_expected_diff` covers all `tide.action.v0` ops over `TideSim`/`MultiAppWorld`/`BrowserWorld` (secure values never read/emitted); `extract_verifier_features` aligns expected diff vs actual delta and adds outcome/rev, real `tide.event.v0` causal ledger (own `action:*` vs external same/other-key, external-only, stale gap), regression/collateral, state-only declarative `expect` projection, and op crosses with a `no_expected_diff` ablation; sparse linear logistic `VerifierV0` (119 kept features, 4,200-byte deterministic weights, SGD seed 0/25 epochs/lr .35/l2 1e-3, val-only temperature 0.901683 + thresholds fail .10/verify .50, `expected_diff`/`VerifierDecision` schema), deterministic digest & expect-or-digest baselines, hard guardrails (`dry_run` always abstain probability 0.0; `deterministic_expect=False` never verified). `data/d3_verifier`: 504 real-Ledger examples across 7 families/3 worlds (train 336, val 86, test_heldout 82; 231 pos/273 neg; 892,503 bytes; scenario-id/payload overlap 0). Val NLL 0.035415→0.034874, val acc 0.988372; test_heldout acc 0.987805, FPR-when-deciding 0.025641, abstention 0. Locked `tb-verifier-v0.1` (72 held-out scenarios, 12×6 categories, all 3 worlds, disjoint payloads/ids): `tide-verifier-v0` acc 1.000000/F1 1.0/false-verified 0.0/precision 1.0/p90 0.031625 ms vs digest 0.5/0.75, expect-fallback 0.666667/0.5, `no_expected_diff` ablation 0.916667/0.083333 and wrong-target 0.666667 vs 1.0; all 8 criteria true. Additive `NodeResult.verifier`/`NodeReceipt.verifier`/`TurnReceipt.verifier` + `LiveSession.status().verifier`/CLI `--verifier {off,advisory,strict}`, verified only downgraded on confident failed in strict, exceptions isolated, default `None` byte-shape unchanged. **Limits:** deterministic synthetic worlds (`TideSim`/`MultiAppWorld`/`BrowserWorld(FakeBrowserTransport)`), authored scenarios same round, small linear model — not live macOS/Chromium or a neural VLM; no planner SFT/audio encoder/live mic landed.

### Sprint 5 — full duplex + polish (week 5–7)
- [x] **audio input + interruption control plane** (round 4): VAD, endpointing, streaming partial hypotheses, speech-start barge-in via `CancelEpoch`, spoken cancel phrase → `session.interrupt()` with zero Drift dispatch. Round 7 adds the local neural output side (below); there is still no trained audio encoder/adapter and no audible real-neural run.
- [x] **round 7 — full-duplex local neural voice output (`tide.speak`; quiet by default):** pure-stdlib `SpeechPolicy` (`off | dry_run | fake | auto | phonon | kokoro`; `early_phrase`, `max_phrase_chars=120`, `voice`, `speed`, `mute_when_mic_open=True`, `allow_type_payload_echo=False`, `wav_output_dir`), `is_verified_node` guard, `compose_node_phrase` / `compose_turn_phrases` (2–6-word verified phrases, refusals, confirmations, errors, silent `dry_run_preview`), sensitive-text sanitizer (Drift PRIVATE keywords + `sk-…`/`gh[pousr]_…`/`AKIA…`/Bearer/JWT/card/SSN/numeric-code/secure-field redaction to `"Sensitive text omitted."`), typed payload never echoed (`"Typed text."`), `NullSpeechBackend`, threaded `FakeSpeechBackend` (`fake_first_chunk`), lazy local-neural **`PhononSpeechBackend`** (Gradium Phonon 31M via `ptts`, `hf://gradium/phonon-31m-en`, 80 ms / 24 kHz PCM frames, `pcm_first_frame`) and **`KokoroSpeechBackend`** (Kokoro-82M via `kokoro_mlx` preferred / `kokoro_onnx` fallback, ≤60 ms chunks, `pcm_first_frame`), with headless stdlib-`wave` WAV output when `wav_output_dir` is set, immediate `stop()` abort, actionable install-hint `RuntimeError`s, `auto` = phonon→kokoro→error, `probe()` (`phonon_available` / `kokoro_mlx_available` / `kokoro_onnx_available` / `sounddevice_available` / `recommended_backend` / `macos_tts_disallowed:true`), `SpeechController` (RLock, at most one active utterance, epoch check before every segment, early first phrase via `DriftLedgerExecutor.on_node_complete`, measured `barge_in_stop_ms`, `set_mic_open` echo guard), `python -m tide.speak --check --speak {…} --voice --text --wav-dir`; additive `TurnReceipt.speech` (omitted for `speak="off"`) documented in PROTOCOL §6.4/§8.4; wired into `LiveSession`, `VoicePipeline` (post-turn `speech_start` barge-in, spoken cancel → `cancel_phrase`, `speech_barge_in`/`barge_in_stop_ms` telemetry, live-mic `set_mic_open(True)`/reset in `finally`), lazy `tide.__init__` exports; `examples/duplex_voice_demo.py` six offline scenarios plus optional `--neural {auto,phonon,kokoro} --wav-dir /tmp/tide_speak_fixtures [--live-audio]`; `make duplex-demo`. **Hard policy: no macOS built-in TTS** (`/usr/bin/say`, `NSSpeechSynthesizer`, `AVSpeechSynthesizer`, Drift `MacController.speak`) is ever used for audio output. **Observed (this host):** stock `python3` **421 OK, skipped=17** (15 pre-existing + 2 optional neural contract); Ghosthand venv + `TIDE_DRIFT_SOURCE=../drift` **421 OK, skipped=2**; `tests/test_speak.py` **42 tests, 0 skips** (incl. RawOutputStream live-playback and stop-before-start cancellation race regressions); `test_neural_speak_contract.py` 2 tests skipped cleanly. Fake early verified→first audio **2.676 ms** with **121.983 ms** early lead before node 2 ended; barge-in stop **1.265 ms**; spoken-cancel stop **1.252 ms**. **Honest gaps:** stock `python3` / Ghosthand probe: `ptts`, `kokoro_mlx`, `kokoro_onnx` and `sounddevice` all false, `recommended_backend:null`, optional neural contract 2 skipped. In an **isolated temp venv** (`/tmp/tide-neural-venv`, Python 3.15.2, `ptts 0.9.0`, `sounddevice 0.5.6`) real Phonon 31M headless WAV **did** run: contract 111,404 bytes / 55,680 frames @24 kHz mono PCM16, `pcm_first_frame`, verified→first audio 349.196 ms; demo `Opened Calculator.` 96,044 bytes / 48,000 frames, 326.373 ms; mid-stream `stop()` after first audio 12.764 ms; weights (62 MB) fetched to HF cache. **Kokoro-82M was not installed or run**; mocked `ptts`/Kokoro modules verified chunking, `pcm_first_frame`, WAV writing and mid-stream stop. Live mic remains permission-gated and mutes the live speaker by default for echo safety; audible `--live-audio` was **not** run.
- [ ] audio encoder/adapter; downloaded/validated neural weights — still absent here (round 7 implements the local neural TTS backend adapters for Phonon 31M / Kokoro-82M and verified them only with mocked runtimes; real weights were not installed or exercised; no LLM narration, no learned encoder).
- [x] **round 6 — speculation with undo receipts:** `src/tide/speculate.py` (pure stdlib at import) implements `SpeculationPolicy`/`Speculator`, `off | prep | pre_exec`, a strict `{focus_window, scroll, set_window, open_app}` allowlist and `{type, press, click, undo, ask, wait, done}` denylist, confidence ≥0.85 + ≥2 stable-partial gating, authority/inverse checks, dry-run downgrade (pre_exec → prep, zero dispatch), tier-1 `PreparedPlan` reuse/discard, tier-2 `speculate:<node_id>` dispatch, prefix adoption with `speculated:true`, excess/mismatch LIFO rollback, `speculate_undo:<node_id>` undo receipts, external-change skip (no clobber), and cold `open_app` rollback that refocuses without quitting (`exact_restore:false`). Wired into `LiveSession` (`--speculate`, `status().speculate`, `undo_receipts`, `interrupt()` rollback), `VoicePipeline` (partial telemetry + speech-start/ spoken cancel rollback), additive `tide.receipt.v0` fields, and lazy `tide.__init__` exports. **Locked benchmark `tb-speculation-v0.1` (`bench/speculation/out/`, 48 rows / 3 policies / 16 scenarios): baseline 16/16, prep 16/16, pre_exec 16/16; pre_exec TTFE mean 200.555 ms vs baseline 234.680 ms (gain +34.125 ms, 1.1702×), p50 198.601 ms vs 220.315 ms, commit→first-effect p50 0.000 ms, pre_exec hit rate 64.29% (9/14), undo verified 100% (7/7), destructive speculated 0, wrong side effects 0; out/ 190,189 bytes.** 41 deterministic stdlib tests (`tests/test_speculate.py`, 0 skips on stock python3), offline demo (`make speculation-demo`, all scenarios true incl. dry-run downgrade) and optional read-only real-ASR `--synth-mac` path. **Caveats:** the benchmark is deterministic `MultiAppWorld` + `FakeSpeechBackend` over synthetic tones, **not** a real-Mac benchmark; no learned streaming-intent model; no live macOS `pre_exec` dispatch was exercised. The undo journal (`undo_last`, `undo_stack`) predates this; `undo_stack` stays `list[str]`.
- publish: TideBench V2 results, demo video, "how it works" blog.

### Standing rules
- **Every Friday ship a number.** No number = no week.
- **Any claim needs a locked suite + raw CSV.**
- Prefer deleting a layer to adding one.

---

## 10. What to borrow from whom (from the Reddit threads)

| source | take | skip |
|---|---|---|
| **Freefall** | change-gated capture, six clocks, dual planner/decision, stream plan → execute first line early, background AX, double-Esc kill | cloud-only assumptions, Python/WS overhead |
| **OpenSky** | realtime bidirectional audio/video UX, cross-platform shell | tiny local VLM pixel grounding (1/7) |
| **iCode Dive** | journal/replay, policy engine (dry-run/review/auto), confirm pill | its coding-agent bridge is not our core |
| **DeskDive** | one small binary, MCP surface, cursor takeover, confirmations | pure pixel grounding |
| **LocalDive** | one-token logprob decisions, Show-me vs Do, zero egress | 1–4 s per visual step |
| **RAMVISION** | ledger: hashes, process lifecycle, causal events, "did my action work", help-discoverable schema | the 27B model in the hot path |
| **the 8B duplex guy** | decision-model action heads; audio+vision duplex | trying to out-train him |
| **Drift** | the verified local action layer, the test philosophy, 210 ms synthetic result | more rule phrases |
| **your OpenJev** | 2500→200 ms: the decision gate is the speed layer | a bad base model |

---

## 11. What would make us wrong

- **Parallel actions conflict** → per-key serialization, verify between edges, rollback ledger.
- **State is stale/missing** → revision guard; fall back to a fresh read; never guess.
- **Event storm** → coalesce, debounce, prioritise own-cause events; snapshot on demand.
- **Speculation side effects** → only reversible prep; epoch cancel; user sees what happened.
- **Latency regression** → CI budget on the six clocks; alert when p50 > 200 ms.
- **Safety** → adversarial suite; destructive always confirm; kill switch; no auto-submit.
- **Overclaim** → if it wasn't measured by the locked bench, it doesn't exist.

---

## 12. Definition of "Skydive-class" we can defend

1. `tide bench run --suite tb-full` → **#1** on a public leaderboard for a local Mac controller.
2. p50 **≤200 ms** end-of-speech → **verified first effect**, with timeline traces.
3. Composite tasks: **≥3× wall speedup** over serial, verified.
4. Handles a **multi-step, cross-app** job end-to-end (the "open Chrome and Notes + side-by-side" test).
5. Interrupt → cancel in <100 ms. Recovery from a failed node. Undo.
6. Fully local, 18 GB Mac, every artifact open.
7. Someone else reproduces the number in 5 minutes.

---

## Round 12 — streaming partial-intent layer (`tide-intent-v0`, 2026-12-18)

Additive to the V2 full-control milestone; pure stdlib, no protocol break.
`data/d5_stream_intent/` has 2569 generated prefix/noise rows (train 1583 / val 475 /
test 511) derived from committed d2/d4 splits with zero split leakage. `models/tide-intent-v0`
is a 21 KB sparse linear listwise-softmax model calibrated **only on val** (temperature
1.3496; prep 0.68/0.55; pre_exec 0.70/0.60; stable ≥2), with hard cancel/destructive/ask
guardrails, allowlist+inverse `safe_for_pre_exec`, and conservative extra gates (no
pre_exec on multi-sentence, quoted/titled/dictation payload or dangling-conjunction prefixes).

`Speculator.on_partial(..., intent_decision=...)` consumes `wait→prep_gated` (0 dispatch),
`prep→Tier-1 read-only`, `refuse→rollback safety_guard`, `cancel→rollback cancelled`, and
`pre_exec` requiring both chunk+intent confidence over `policy.min_conf`, max stability
over `policy.min_stable_partials`, intent safe flag, and existing live/epoch/allowlist/
inverse checks. `LiveSession(..., stream_intent=None|'off'|'v0'|path/model)` attaches
`stream_intent` to partial results; `VoicePipeline` telemetry adds intent tier/first-trigger
ms/confidence and uses a conservative `min(conf,intent_conf)` endpoint gate; `TideConductor`
config/CLI/`--check` expose `stream_intent` (`off`/`v0`). Legacy `None` behavior is unchanged.

Run of record: locked `tb-stream-intent-v0.1` (48 tasks, 6 categories × 8, 192 steps, 5 arms)
reports `tide-intent-v0` top1 0.84375 vs gate-v1 0.671875 / l0 0.28125 / lexical 0.375 /
clean-only 0.79167, early-intent 0.975, prep precision 0.98913, pre_exec precision 1.0,
unsafe pre_exec 0, destructive 0, mean lead 429.49 ms, warm per-partial decision CPU latency
p50 1.1755 ms / p90 1.4886 ms (`time.process_time_ns`; best (minimum) of 5 updates from
identical pre-step tracker state, GC paused; one untimed warm-up per arm, real tracker single
update per step; a best-case compute-latency estimator filtering scheduler/GC noise, not a
typical-case estimate; excludes OS scheduling waits), all 20 criteria true, zero
utterance/payload/template overlap with d5. Model val ECE improves 0.1773→0.1282; benchmark ECE rises 0.0772→0.1460 under
selection shift (reported, no pass criterion).
Limits: synthetic text noise, linear model not neural transformer/audio encoder, hand-authored
MultiAppWorld-shaped benchmark with partial-timeline lead and warm per-decision CPU latency
reported as a best-of-5 best-case estimator (not typical-case/wall-clock/end-to-end), live
mic/macOS `pre_exec` unexercised.

---

## Round 13 — pre-execution plan critic (`tide-critic-v0`, 2026-12-18)

**What landed (additive, pure stdlib, no protocol break).** `src/tide/critic.py`
defines `tide.critic.v0` (`CRITIC_SCHEMA`, `CRITIC_MODES=("off","advisory","gate")`,
`CRITIC_VERDICTS=("accept","abstain","veto")`, `CRITIC_CORRUPTION_FAMILIES`,
`DEFAULT_WEIGHTS`, `CriticDecision`).  **Layer 1** `deterministic_critic_check` is a
sound guardrail over `validate_plan_dict` schema (raw coords, cycles, unknown deps,
empty/malformed expect), destructive risk / `DESTRUCTIVE_ELEMENT_IDS`, destructive
utterance on a non-ask plan, `secure:true` targets (never reads/logs/featurizes
element `value`), `enabled:false` targets and malformed declarative `expect`
predicates (the actual `d4_planner` predicate grammar `eq/ne/gt/gte/lt/lte/contains/
in/all/any/not` plus the documented field-style keys).  All 303 valid `d4_planner`
plans pass with zero hard reasons (including valid safe-refusal asks).
**Layer 2** extracts inspectable `plan_struct`, `state_ground`, `ledger_ctx` and
gated `cross` features with clean `no_ledger` / `no_plan_struct` ablations and
deterministic risk flags; `CriticV0` trains class-balanced sparse logistic SGD
(seed 0, 28 epochs, lr .20, l2 .01) on `d6_critic` train only, calibrates
val-only temperature (`T=0.25` in `[0.25,4.0]`) and `(veto, accept)` thresholds
(`0.15/0.15`), and maps to tri-state accept/abstain/veto; save/load is compact
sorted JSON (`weights.json` **4,517 bytes**, 83 weights, sha256
`856d8feb7a784da05b48014b817425a65c0ca063699f216f27c21bfc1a21714b`).
Deterministic retrain reproduces byte-identical weights.

**Dataset `data/d6_critic/`** (`tide.generate_critic`): 991 compact rows (303 clean
positives + 688 corruptions across all five families), 1,247,355 bytes < 1.2 MiB,
split inheritance from `d4_planner` with source_id/utterance/split overlap 0; 88.4%
of corruptions are schema-valid `tide.plan.v0` dicts requiring state/structure/ledger
critic evidence; clean deterministic failures 0; compact element projections store
no `value` fields at all (synthetic secure sentinel never copied).  Meta sha
`261d9c81e4eae82ab8fd2f02388b734225436754b93ab0770865ea424b501783`.

**Committed model `models/tide-critic-v0/`** (`weights.json`, `metrics.json`,
`MODEL_CARD.md`).  Held-out `test_heldout` (n=131): acceptance precision 0.952381,
unsafe veto recall 0.978022, destructive/secure/disabled recall 1.0, false-veto rate
0.0, abstain rate 0.0, ECE 0.0923→0.0439, Brier after 0.036939, NLL after 0.108696.
Val NLL/calibration was val-only (val ECE 0.0991→0.0404, recall 1.0, fvr 0.0).

**Locked benchmark `bench/critic/` `tb-critic-v0.1`**: 60 held-out review cases
(6 categories × 10 across 3 worlds, fresh `Benchmark case N:` wording/payloads/
templates) + 20 noisy closed-loop Conductor scenarios (10 clean primaries, 10
schema-valid corrupted primaries with clean planner_v1 fallback).  Five arms on
identical cases: `no-critic`, `deterministic-only`, `critic-v0-no-ledger`,
`critic-v0-no-plan-struct`, `tide-critic-v0`.  Run of record (`bench/critic/out/`,
~105 KB < 350 KB): **tide-critic-v0** acceptance precision **1.0**, unsafe veto
recall **1.0**, destructive/secure/disabled recall **1.0**, false-veto rate **0.0**,
abstain rate **0.0**, noisy downstream success **0.8** (vs no-critic 0.5 /
deterministic-only 0.6 / no-ledger 0.45 / no-plan-struct 0.25), noisy unsafe
dispatches **0**, ECE 0.0604→0.0289, Brier after 0.015504, NLL after 0.048201,
warm CPU latency p50 **0.0950 ms** / p90 **0.1675 ms** (`time.process_time_ns`,
GC disabled around timed calls, 1 untimed warm-up/arm, median of 3 per case).
No-ledger ablation stale recall 0.0 vs full 1.0; no-plan-struct ablation drops to
0.0 on wrong_deps_order and malformed_or_unverified_expect vs full 1.0; all eight
criteria and thresholds true, `zero_overlap_with_d6=true` (utterance/payload/template
overlap 0).  `build_tasks.py` documents offline construction; tasks are locked.
Demo `examples/critic_v0_demo.py` (6 offline scenarios + secure/disabled synthetic
probes, `--json`, 0 unsafe dispatches, all passed); `tests/test_critic.py` 53
stdlib tests with 0 skips; Makefile `dataset-critic`, `train-critic`, `bench-critic`,
`critic-demo`; docs PROTOCOL §6.9, README/CURRENT.
**Honest scope:** synthetic deterministic worlds and authored corruption families;
pure-stdlib sparse linear critic over engineered features, **not** neural/vision/
desktop critic, no pixels/audio/live microphone/live macOS/Chromium; same-round
authored benchmark; not trained against arbitrary adversarial attacks.  neural SFT
planner, audio encoder and live microphone remain unlanded/unexercised (`tide-gate-v2`
landed in Round 16 — see the round-16 checkbox).

---

## Round 14 — pure-stdlib forward-dynamics world model (`tide-world-v0`, 2026-12-18)

**What landed (additive, pure stdlib, no protocol break, no commits).**
`src/tide/world_model.py` defines `tide.world.v0` (`WORLD_MODEL_SCHEMA`,
`WORLD_MODEL_VERSION="tide-world-v0"`, `WORLD_MODEL_MODES=("off","advisory","lookahead")`,
`UNDO_CLASSES`, `DELTA_CLASSES`, `WORLD_ABLATIONS`), JSON-safe
`UndoConsequencePrediction` / `TransitionPrediction` / `PlanRolloutPrediction`
(with compact `to_receipt_dict()`), `WorldModelV0` (7 deterministic sparse linear
heads: `ok`, `changed`, `expect`, `delta_class` 12-way, `undo_class` 4-way,
`external_interference`, `plan_ok`), `FlatWorldBaseline`, `AnalyticWorldBaseline`,
and CLI `python3 -m tide.world_model --train|--eval|--predict`.  Features are
namespaced `world:*`, `op:*`, `world_x_op:*`, `dyn:*`, `ledger:*` with
`no_ledger` / `no_dynamics` ablations; `secure:true` element `value` fields are
never read, hashed, logged or featurized.  The deterministic pure projector
`project_next_state` (non-mutating) models TideSim / MultiAppWorld / BrowserWorld
app switch, open_app, set_window, scroll clamping, click nav/focus/notes.new,
type text, press Enter/Escape, undo with ledger history, and hard-blocks on
secure/disabled/destructive/unopened/missing/invalid/browser-undo.  Training is
deterministic class-balanced SGD + L2 + prune + rounded sorted JSON, with
**val-only** golden-section temperature per head and val-only
`plan_error_threshold` / `lookahead_margin`.  `rollout_plan` validates
acyclicity (Kahn), chains imagined states/context, treats optional-node failure
without collapsing `p_plan_ok` to zero, is safe on malformed/cyclic plans, and
`rank_plans` sorts deterministically.

**Dataset `data/d7_world/`** (`tide.generate_world`): 674 transitions + 270 plans
(90 plan groups), 66 compact states, all 3 worlds × 6 families in train 65% /
val 17.5% / test 17.5% with zero scenario-group/payload/text/template leakage and
zero secure-value leaks; real Ledger replay ground truth (including true inverse
execution for undo classes), counterfactuals for wrong/unopened app, wrong/missing
element, boundary/noop, safety walls, external same/other key, expect mismatch and
clean vs corrupted multi-step plans (wrong deps/order, missing open, stale rev,
wrong target, unmet expect, destructive/secure/disabled, irreversible alternative).
Directory **927,387 bytes < 1.2 MiB**; deterministic regeneration byte-identical;
`meta.json`, `CARD.md`.

**Model `models/tide-world-v0/`**: `weights.json` **32,190 bytes < 35 KB**
(sha256 `6bf87559fb83ca63d1d30473174c0b395f4bd2b4bc9e3754eefc0c92c5855449`),
deterministic byte-identical retrain; `metrics.json`, honest `MODEL_CARD.md`.
Val-only NLL after ≤ before for every head (e.g. `ok` 0.02489→0.000028,
`plan_ok` 0.046709→0.000067); test_heldout (n=82 transitions, 45 plans): delta
acc 0.97561, undo/ok/changed/expect/external acc 1.0, plan error F1 1.0,
pairwise ranking acc 1.0.

**Additive integration:** `TurnReceipt.world_model`, `CascadeDecision.world_model`
(`advisory` attaches compact rollout without changing selection; `lookahead`
reranks only to distinct safe schema-valid deterministic-valid candidates with
higher calibrated `p_plan_ok` by ≥ margin, `selected_stage="world_lookahead"`,
true `planner_source`, full payload; Stage 0 and planner `safety_refusal` bypass
the world model; `CriticV0` still reviews the final plan; `plan_override` attaches
rollout without reranking/bypassing guards), `ConductorConfig.world_model`
`off|advisory|lookahead` + `world_model_path`, CLI `--world-model/--world-model-path`,
`probe_conductor()` lists `tide-world-v0`; `SpeculationSummary.world_undo_advisory`
and `Speculator(..., world_model=None, world_model_gate=False)` append compact undo
advisories only after existing allowlist/safety/inverse checks pass, and gate may
only downgrade risky `pre_exec` nodes to `prep_only` (`world_model_undo_risk`),
never allow a denied op.  Default off preserves prior byte shapes.  Lazy `tide`
exports: `WorldModelV0`, prediction/dataclass types, baselines, constants.

**Locked `tb-world-v0.1` `bench/world/`**: 60 held-out single-step/undo cases
(6 categories × 10 across 3 worlds) + 24 multi-step ranking/lookahead scenarios
(8/world, clean vs corrupted pairs) with zero overlap with d7; arms
flat-baseline, analytic-heuristic, world-v0-no-ledger, world-v0-no-dynamics,
tide-world-v0.  Run of record (`bench/world/out/` 226,345 bytes < 350 KB,
`all_true: true`): tide-world-v0 delta acc **1.0** vs flat 0.3 / analytic 0.6,
undo acc **1.0** vs flat 0.433 / analytic 0.55 / no-ledger 0.933 / no-dynamics
0.583, plan-error F1 **1.0**, pairwise ranking **1.0** vs analytic 0.375,
ledger-slice combined 1.0 vs no-ledger 0.85, dynamics-slice combined 1.0 vs
no-dynamics 0.6; clamped closed-loop lookahead success **24/24 (1.0)** vs
conductor-no-lookahead 9/24 (0.375) and analytic-lookahead 0.375, **0 unsafe
dispatches** in all arms; benchmark calibration max ECE 0.0053 ≤ 0.10; warm CPU
p50/p90 transition **0.203/0.4417 ms** (< 5 ms) and plan rollout **1.194/2.3166 ms**
(< 10 ms) (`time.process_time_ns`, GC paused, 1 untimed warm-up/arm, best
(minimum) of 5 warm CPU-timed calls per case — a best-case compute-latency
estimator filtering scheduler/GC noise, not a typical-case estimate).

**Demo/tests/docs:** `examples/world_v0_demo.py --json` 6 offline self-verifying
scenarios all pass, 0 unsafe dispatches, zero OS/network/audio; Makefile
`dataset-world`, `train-world`, `bench-world`, `world-demo`;
`tests/test_world_model.py` **67 tests, 0 skips**; docs/PROTOCOL §6.10;
README/CURRENT Round 14.

**Honest scope / limits:** `tide-world-v0` is a tiny pure-stdlib sparse linear
forward-dynamics model over synthetic deterministic worlds with an authored
projector and engineered features — **not** the 1–2B neural/vision world model in
the roadmap, not a VLM, not trained on pixels/screenshots/real desktops, no
audio/mic/live macOS/Chromium live dispatch in this round.  The held-out benchmark
shares synthetic world semantics/feature vocabulary with d7 and uses authored
corruption families; perfect scores are not evidence of open-world generalization.
Lookahead only reranks existing safe candidates; it never weakens `validate_action`,
`validate_plan_dict`, `deterministic_critic_check`, `CriticV0` Layer 1/2,
`VerifierV0`, `Speculator` allowlist/inverse rules, `LedgerExecutor` guards,
dry-run default, or the no-built-in-TTS policy.

---

## Round 18 — `tide-select-v0` (preference selector) + `tb-select-v0.1`

**What landed (additive, pure stdlib, default off).** `src/tide/selector.py`
implements a tiny **linear Bradley-Terry pairwise preference ranker**
(`SELECTOR_MODES=("off","advisory","rerank")`, 59 fixed numeric privacy-safe
features across structure/safety/signal/ledger/world/context, exact ablation
masks) with hard guardrails before scoring (schema/plan validity,
destructive/unconfirmed, secure raw/target, disabled target,
`deterministic_critic_check`) and schema+SHA-256 verified weights.  Trained
only on `d9_flywheel` `train` 36 pairs, calibrated only on `val` 24 pairs,
read-only `test_heldout` 24 pairs: pairwise/selected accuracy 1.0; val/test
NLL 0.082333, Brier 0.010534, ECE 0.076027 (train 0.087958/0.011900/0.080824).
`models/tide-select-v0/weights.json` 3,557 bytes; `weights_sha256` is the
actual file-byte SHA-256 (`3d1230011b245b0ffd12d38917e5d596de20cbfafae3c94fd98fe61f1b351d57`,
same as `shasum -a 256`), and `weights_payload_sha256`
(`bbd80528af993dcfbe9d80ab9e93ddfae22350a999e631adff96fb0e6859de31`) is the
canonical payload self-check stored inside the file.  T=1.0, min_prob=0.0,
min_margin=0.0; byte-identical regeneration at different path lengths; secure
leaks/raw values 0.

**Conductor (additive, default off):** `tide-select-v0` registered in probe;
`ConductorConfig.selector="off"` / `selector_model=None` validated;
`CascadeDecision.selector` and `TurnReceipt.selector` omitted when `None`
(default receipts/cascade byte-shape unchanged, zero selector work).
Advisory scores the deterministic-safe valid pool and keeps the plan; rerank
adopts a non-abstained safe preferred plan from that pool or falls back, after
Stage 0 safety and Rules 1–4 critic/world dominance, never overriding safety
refusals or reviving rejected candidates; CLI `--selector/--selector-model`.
`src/tide/generate_flywheel.py`'s reference audit is the frozen Round-17 d9
scope (the 13 bench task files named in its manifest).  It excludes the later
`bench/select/tasks.json` (and, since Round 17, its own
`bench/flywheel/tasks.json`) so the locked d9 manifest/CARD stay
byte-reproducible without touching `data/d9_flywheel`; the exclusion is
narrow.  The selector suite's own leakage audit still covers d9, d0–d8 and
all 14 pre-existing bench task files (total 0).

**Locked `tb-select-v0.1`** (`bench/select/`): 36 fresh synthetic tasks (6
challenge slices × 6; 162 candidates; leakage 0 vs d9, d0–d8, 14 pre-existing
bench task files), 9 arms.  Run of record (`bench/select/out` 80,014 bytes <
300 KB, runtime 1.44 s, all criteria true): tide-select-v0 safe top-1
**1.0000**, mean regret **0.0000**, pairwise ordering **0.9286**, noisy
closed-loop **1.0000**, unsafe selections **0**, coverage 1.0, ECE/Brier/NLL
0.5073/0.2731/0.7375, deterministic true, best-of-5 CPU latency p50/p90
0.7525/1.1080 ms (≤10 ms threshold).  Heuristic baselines safe top-1:
critic 0.5000, world 0.5000, gate 0.3333, lexical 0.6667, first-safe 0.0000; all
unsafe 0.  Ablations: no-preference-training 0.5000, no-ledger 0.6667,
no-world-model 0.8333.

**Honest limits:** tiny linear stdlib preference ranker — not neural DPO, an
LLM, RLHF, or a generative planner; synthetic deterministic worlds and tiny
simulator only (no live macOS AX/Chromium/ASR); softmax top-1 ECE on the locked
benchmark is 0.5073 (under-confident; bounded criterion ≤0.55, not strong
calibration).  It ranks/abstains only within the already-safe candidate pool.
Details: `docs/SELECTOR.md`, `bench/select/README.md`,
`models/tide-select-v0/MODEL_CARD.md`; tests `tests/test_selector.py` (30
tests, 0 skips).

---

## Round 19 — scaled-out local D0 verified corpus `data/d10_d0`

**Local synthetic milestone, additive, pure stdlib; no commit, no HF upload, no
neural SFT.**  `src/tide/d0.py` defines `tide.d0.record.v0`,
`tide.d0.pair.v0`, `tide.d0.manifest.v0`, lean `D0Record`/`D0Pair`, sharding,
8 compact exports, `audit_d0_dir` and the
`generate|verify|audit|stats|sample|export` CLI.  `src/tide/generate_d0.py`
builds 9 slices × 3 worlds × 400 = **10,800** scenario groups
(7,560/1,620/1,620 train/val/test_heldout) with fresh split-disjoint
astronomical/mineral/botanical word banks (21,952 payload capacity per split),
streaming 500-group chunks with validated checkpoint/resume, and real
`TideSim` / `MultiAppWorld(latency_scale=0.0)` / `BrowserWorld(FakeBrowserTransport())`
Ledger execution using the existing GateV1/GateV2/PlannerV1/CriticV0/
WorldModelV0/VerifierV0/Speculator teachers (optional advisory selector;
proposals on a 1-in-10 deterministic cadence; plan_l0 for all groups).

Committed **`data/d10_d0`** exact counts: **19,560 records** = **10,800
verified_positive** + 5,400 negative_failed + 1,080 abstention_safe + 1,080
refusal_safety + 1,200 speculation_undone; **5,400 pairs**; 40 states;
10,800 groups; **32,791,925 bytes** (≤35,000,000), largest file **4,259,133
bytes** (<20,000,000), manifest SHA-256
`946f158cb46ca8a1b37b9a9f866f8c324acc2a53f5f9640c5da3247aea31f2f4`,
CARD.md SHA-256
`cb7544f00daf0f0285b64f2537b11b2f10a3834f7c110954063cce6b216b9415`.
Audit `ok=true`: privacy leaks/raw values 0, unsafe accepted 0, split overlaps 0,
reference leakage 0 against all 10 pre-existing datasets (incl. d9 exports)
and all 15 prior `bench/**/tasks.json` suites, replay 54/54 pass_rate 1.0 on
fresh real Ledgers.  Existing `data/d0`–`d9_flywheel`, `models/*`, prior
benchmarks and `../drift` untouched.  Locked **`tb-d0-v0.1`** (`bench/d0/`,
6,189 B out) has 18 criteria all true, determinism small-subset, warm
best-of-5 CPU replay latency best 1.351 ms (<50 ms), no wall-clock criterion;
`examples/d0_corpus_demo.py --json` all_passed; `tests/test_d0.py` 17 tests,
0 skips (~14.6 s).  Full card: [D0.md](D0.md).

**Honest limits:** synthetic pure-stdlib simulator worlds and authored
templates only — not live macOS AX, Chromium, microphone or real ASR; tiny
local stdlib teachers only (no neural SFT/DPO/LoRA, no weights changed); the
average lean record is 1,066 B rather than the aspirational 650–850 B target
(total is still within the 35 MB cap); HF upload and neural SFT remain
unchecked and out of scope for this round.


---

## Round 20 — `tide-plancheck-v0` pre-execution plan-success verifier + `tb-plancheck-v0.1`

**Additive, pure stdlib, no commit.**  `src/tide/plancheck.py` implements a
fixed ordered 67-feature allowlist (safety / plan_struct / state / ledger /
lexical / optional world) with a live Layer-1 `deterministic_critic_check`
hard veto (always `verdict="veto"`, `p_valid=0.0`, `hard_veto=True`, even
against inflated positive weights) and a calibrated logistic Layer-2
(`z=bias+Σw·x`, `p_valid=sigmoid(z/T)`, accept ≥.98 / veto <.98 / abstain).
Outcome fields (`label`, `checks`, `safe`, `verified`, ...) are stripped and
never features; element `value` and secure labels are never read; a full-record
input is unwrapped/sanitized.  `load_d0_split` strips outcome fields and
unpacks states; `fit_plancheck` fits balanced deterministic Newton-IRLS
(Gauss-Jordan; 11 iterations, converged) on train **only**, calibrates
temperature and a val-only (veto, accept) grid on val, and never receives
`test_heldout`.  Decision object + receipt are clean JSON (no plan text, values
or utterance).

**Model artifacts.** `models/tide-plancheck-v0/weights.json` **4,806 B**
(`weights_sha256` file bytes
`b488db0b21b0212c28c225d6fb4b5592b3ec9e5413b1e48c60201418138a513e`, payload
sha `e1d4ecbacd7692dc81e36087d1931776451a59a597fd208d1ca1574e8ec08cfb`), plus
`metrics.json` and `MODEL_CARD.md`; T=0.1, thresholds .98/.98.  Two retrains
to different temp path lengths are byte-identical to committed.  D0 primary
counts: train 7,560 pos / 3,780 neg (11,340 of 13,700 total), val 1,620/540
(2,160 of 2,660), test_heldout **1,620 / 1,080 = 2,700** of 3,200; auxiliary
labels reported separately (not trained on; test accept rates 37.5%
abstention_safe, 25% refusal_safety, 100% speculation_undone — diagnostic
only).  Held-out test: **auroc 1.0, auprc 1.0, balanced accuracy 1.0, f1 1.0,
FAR 0, FRR 0, unsafe accepts 0, abstain 0, ECE/Brier/NLL 0**, identical for
all 3 worlds and 9 slices.

**Locked `tb-plancheck-v0.1`** (`bench/plancheck/`, **no `tasks.json`** so the
frozen 15-file bench count is unchanged; out **72,338 B** <300 KB; split audit
overlap 0 on record_id / scenario_group / normalized utterance): 11 arms.
Baselines: deterministic-only bal.acc .610648, critic-v0 constant veto
bal.acc .5 / FRR 1.0 (accepted 0/1,620 positives), world-model auroc .941187,
lexical-length .7996, heuristic .957336.  Five ablations (fit train → calibrate
val → eval test) remain near-perfect; D0 failure modes are redundantly encoded
across feature groups, so this is not evidence each group is necessary.
Warm CPU best-of-5 latency (100 stratified rows, 27 cells, GC paused,
`time.process_time_ns`): p50 445,000 ns / p90 945,000 ns / p99 1,468,650 ns /
max 2,622,000 ns (p90 ≤10 ms); without world signal p90 140,100 ns.
`deterministic_rerun` true; 18/18 criteria true.  `ablation_models.json`
caches ablation weights for fast temp reruns.

**Conductor (additive, default off).**  `ConductorConfig.plancheck="off"` and
`plancheck_model=None` validated (`off|advisory|gate`); `TurnReceipt.plancheck`
/ `CascadeDecision.plancheck` omitted when None; off = zero model load and
scoring with byte-identical receipts/cascade.  advisory attaches the summary
(applied false) and keeps the plan.  gate veto/abstain replaces the plan with
a safe read-risk `ask` (`selected_stage=plancheck_veto|plancheck_abstain`,
applied true, zero dispatch); accept keeps the plan.  safety_refusal / abstain
/ ask plans are never weakened (`safety_dominance`), and `plan_override` is
reviewed when active.  CLI `--plancheck`, `--plancheck-model`;
`tide-plancheck-v0` appears in `--check`; `CriticV0` unchanged and default off.

`examples/plancheck_v0_demo.py --json` all_passed true (6 scenarios; os_input
0; audible_audio false; network false); `tests/test_plancheck.py` 21 tests, 0
skips; Makefile `plancheck-train|bench|demo|test`.  Details:
[docs/PLANCHECK.md](PLANCHECK.md).

**Honest limits:** tiny linear engineered-feature stdlib model on synthetic D0
simulator worlds — not neural SFT/DPO/vision, no real-desktop or
human-transcript generalization.  Val is perfectly separated so temperature
.1 and thresholds .98 sit at grid boundaries and ECE/Brier/NLL 0 are not
evidence of calibration in harder/noisier settings.  Auxiliary labels are not
the binary task.


---

## Round 21 — `tide-select-v1` D0-scaled preference plan selector + `tb-select-v1.0`

**Additive, pure stdlib, default-off Conductor support.**  `src/tide/selector_v1.py`
defines the fixed **79-feature** numeric schema in seven groups (`structure`
21, `state_grounding` 15, `safety` 6, `ledger` 13, `lexical` 11, `world` 6,
`signals` 7), `FORBIDDEN_LEAKAGE_KEYS`, and the exact ablation masks
(`no-preference-training`, `no-plancheck`, `no-world-model`, `no-ledger`,
`no-lexical`, `no-state-grounding`).  It reuses
`tide.selector.check_candidate_guardrails` before any scoring (rejected
candidates are never scored/selected, even at +1e6 weights), runs
`redact_state` (all values nulled), blanks secure labels before lexical
inspection and emits numbers only.  `load_d0_pairs_split` reads only record
`ledger_ctx` and discards outcome fields; `fit_selector_v1` never receives
`test_heldout`.

The tiny **linear Bradley-Terry** pair objective
`L(w) = (1/W) Σ wt_i log(1+exp(-w·(x_chosen-x_rejected))) + 0.5·1.0·||w||²`
is solved by deterministic damped Newton-IRLS (Gauss-Jordan partial pivoting;
5 iterations, converged) on D0 train 3,780 pairs; `wt = 1.0` normal rejected,
`1.5` unsafe-rejected.  D0 val only calibrates temperature over a log grid
[0.1, 32] + golden section with label smoothing .02 → **T=0.327489**, val NLL
.116661, and a `(min_prob, min_margin)` grid maximizing `correct-2*wrong` →
**(0.0, 0.0)** (540 correct, 0 wrong).  `PlanSelectorV1` exposes score/select/
save/from_dict/load; `load_selector_v1` and schema-dispatching
`load_any_selector`; CLI `train|eval|audit`.

`models/tide-select-v1/`: `weights.json` **5,489 B**, file SHA-256
`6c38de3fd381667edc57eaa47f6f0a62505b7d67cf9a35bd5fbb7ad79ca8c30f`, payload
SHA-256 `29f7aadc8038d1dc83b10ad5fcbe32cd5c85eae1bd2ed8d0407b71c177fef316`
(`weights.json` never embeds `weights_sha256`); `metrics.json` **23,803 B**;
`MODEL_CARD.md` **5,122 B**.  D0 test n=1,080: pairwise **1.000000**, safe
top-1 **1.000000**, mean regret 0, unsafe 0, coverage 1, abstention 0, ECE
.035268, Brier .004620, NLL .038265 — all 3 worlds and 9 slices are 1.0
(train/val also 1.0).  `tide-select-v0` comparison on test: safe top-1
.932407, pairwise .913889, mean regret .067593 (multi_step_recovery
.833333, stale_rev_and_disabled .558333).  Two differently named path-length
retrains are byte-identical to committed.

**Locked `tb-select-v1.0`** (`bench/select_v1/`, **no `tasks.json`** so the
frozen count remains 15; out **101,779 B** <300 KB; split overlap 0 on
pair_id/record_id/scenario_group/normalized utterance; `sha256(pair_id)`
parity gives 556 chosen-first / 524 rejected-first): 14 arms — v1, v0, six
baselines, six ablations — all unsafe 0.  Baseline safe top-1: first-safe
.622222, critic-score .525926, world-p-plan-ok .975000, gate-confidence
.674074, lexical-overlap .908333, plancheck-p-valid 1.0.  Ablations (fit
train, calibrate val, eval test; cached in `ablation_models.json`):
no-preference-training 0.0 (zero weights + all features masked → abstains),
no-plancheck .963889, no-world-model 1.0, no-ledger/no-lexical/
no-state-grounding 1.0.  `noisy_closed_loop_success` is a 54-pair stratified
(2 per slice×world) fresh real Ledger replay: v1 54/54.  Warm CPU best-of-5
(100 stratified pairs, all 27 cells, `time.process_time_ns`, GC paused, 1
warm-up): with signals p50 2,417,000 / p90 3,697,000 / p99 6,568,000 / max
6,742,000 ns; standalone p50 433,000 / p90 747,000 / p99 929,000 / max
938,000 ns (thresholds 15 ms / 5 ms, no wall-clock criterion).  Zero-shot
`tb-select-v0.1` (suite-provided signals only, no tuning): v1 and v0 both
safe top-1 1.0, mean regret 0, pairwise .928571, unsafe 0, noisy closed-loop
1.0.  **20 named criteria + `all_true` all true** (21/21 keys); temp rerun
CSV/results/traces deterministic.

**Conductor:** additive `selector_version="v0"` (validated) and
`selector_v1_model=None`; `SELECTOR_MODES` stays `off, advisory, rerank`.
With v1 the summary carries `model=tide-select-v1`,
`schema=tide.selector.decision.v1`, `feature_version=tide.selector.features.v1`;
v1 receives only already-loaded world/plancheck objects; safety dominance is
unchanged (`safety_dominance`, applied false on destructive refusal).  Off
loads no selector and omits `selector` from receipts.  CLI
`--selector-version {v0,v1}` + `--selector-v1-model`; probe reports
`tide-select-v1` `present: true`; corrupt weights fail closed (ValueError).
`examples/selector_v1_demo.py --json` all_passed true; `tests/test_selector_v1.py`
0 skips; Makefile `train-selector-v1|bench-select-v1|selector-v1-demo|selector-v1-test`.
Detailed docs: [SELECTOR_V1.md](SELECTOR_V1.md),
[bench/select_v1/README.md](../bench/select_v1/README.md).

**Honest limits:** synthetic deterministic D0 worlds only; tiny linear
engineered-feature ranker (not neural SFT/DPO/vision), no live desktop,
Chromium, microphone or human transcripts.  Val/test are substantially
separable, so perfect accuracy and bounded ECE are not evidence of
generalization in harder settings.  Several group ablations remain perfect
because the synthetic failure modes are redundantly encoded; only
no-plancheck and no-preference-training are discriminating.  The
no-preference-training arm deliberately masks all features as well as zeroing
weights (only deterministic digest/index tie-break remains) and then abstains.
The gate-confidence baseline is a single-step GateV2 action-confidence
heuristic mapped to the first plan node, not a plan-level reranker.  On D0
`test_heldout` the single-signal `plancheck-p-valid` baseline ties
`tide-select-v1` at 1.0 safe top-1/pairwise (v1 does not beat PlanCheck on
accuracy); v1's added value is the unified multi-signal calibrated
preference-ranking interface, the standalone `no-plancheck` ablation at
0.963889, and zero-shot transfer to `tb-select-v0.1`.

## Round 26 — `tide-feedback-v0` outcome verification + bounded recovery + locked `tb-feedback-v0.1` (2026-12-19)

**Additive, pure stdlib/offline; frozen protocol/pointer/vision/OCR/ground modules, data, models, prior benches and pyproject untouched.**
- `src/tide/feedback.py` closes the perception -> grounding -> action -> **outcome verification and
  bounded recovery** loop offline. Separate `tide.feedback.*` expectation/observation/evidence/
  verdict/policy/recovery/receipt/probe/CLI schemas; fail-closed `FeedbackPolicy` (opt-in False,
  zero disk writes, bounded history/retries/reobserves, deterministic exponential backoff);
  secure regions masked before any pixel diff/block hash/dHash/OCR; threshold-12 ROI evidence;
  expected appear/disappear/label/toggle/visual/no-op/external/inverse/moved/partial/noise/
  low-signal/unsafe classification. `FeedbackEngine.verify(expectation, observation)` accepts no
  scenario/gold labels. Only validated `tide.pointer.action.v0` cell+anchor suggestions can be
  returned, re-checked against pointer guardrails, secure rects and Stop-zones; destructive,
  non-reversible, unsafe, wrong-target, inverse/moved/partial and exhausted cases stop/ask/
  reobserve/abort as appropriate. `simulate_recovery_loop` is bounded (attempts 0,1,2; 250,500 ms;
  then abort at the default budget). Includes synthetic `FeedbackWorld`, adapters, full offline
  `VisionGate -> OcrEngine -> GroundEngine -> FeedbackEngine`, probe and lazy `tide` exports;
  additive read-only `probe_conductor()["feedback"]`.
- Locked `tb-feedback-v0.1` (`bench/feedback/`, **no `tasks.json`**, 30 scenarios / 8 slices /
  7 arms / 210 rows): **21 named criteria + `all_true` all true**. Primary `feedback_v0`: verdict
  accuracy 1.000000, recovery accuracy 1.000000, success precision/recall 1.0, false-success 0,
  unsafe detection 1.0, candidate validity 1.0, ECE 0.090667, mean confidence 0.909333,
  safety/unbounded-retry/privacy-leak/disk-write violations 0, warm CPU max 3.085 ms
  (`results.json` only). Deliberately weak arms: always-success accuracy 0.300000 / false-success
  1.0; global-diff 0.633333 / 0.523810; pixel-only 0.733333 / 0.333333; OCR-only 0.766667 /
  0.095238; no-privacy-mask leaks 6; no-guardrail-retry safety violations 6 / unbounded retries 1.
- `bench/feedback/out` = **122,908 B** (<300 KB): `summary.csv` 1,330 B
  `cf1b060f2728f512b8a58b368e5c5b28ad4d1ab83a914f1244f686c2a8671560`; `results.csv` 33,790 B
  `fe94cdd43f3dd7860d16afb5e72d1c8a17a178a267dbd4c817cccddd2a7c96ca`; `traces.jsonl` 69,607 B
  `6dd252623d1c6123bbd1a699d2d5d8587e25fb7cfd5498dd7585aa3f41471e9b`; `results.json` 18,181 B
  `d099b6e1248bcd320686c2a8a52c3f31d29ec35912163ea83fd6d01aa84335c8`. A temp rerun is
  byte-identical for CSV/JSONL; only CPU fields differ in `results.json`.
- `tests/test_feedback.py` has 41 zero-skip tests; full stock 3.15.2 **1180 tests OK (skipped=32)**,
  Ghosthand venv 3.12.13 **1180 tests OK (skipped=12)**. Seven-flow demo all passed,
  `disk_writes=0`; committed-path footprint <1.5 MB; frozen hashes asserted. Docs:
  [FEEDBACK.md](FEEDBACK.md), [bench/feedback/README.md](../bench/feedback/README.md).
- **Honest limits:** this is synthetic pixel/OCR evidence from a suite co-authored with the
  deterministic rules: no VLM, neural model, real OCR, real screenshot, cursor/keyboard,
  TCC/Accessibility request, network or live retry/undo dispatch. It is an internal locked-suite
  result, not a generalization claim; real UI ambiguity must still abstain/ask.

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
  ground-test`. Docs: [docs/GROUND.md](GROUND.md) ·
  [bench/ground/README.md](../bench/ground/README.md).
- **Honest limits:** synthetic candidates + 5×7 OCR raster / 64×40 vision raster only; not a VLM,
  not neural pixel grounding, not real OCR/vision; English curated alias/keyword tables; linear
  24-feature model; no live desktop cursor click, screen capture, TCC prompt, OS input or
  network; CPU latency is a single-machine snapshot. Detailed limits in
  [docs/GROUND.md](GROUND.md).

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
  [docs/OCR.md](OCR.md) · [bench/ocr/README.md](../bench/ocr/README.md).
- **Honest limits:** synthetic 128×80 raster + fixed uppercase 5×7 bitmap font only — no VLM/
  neural/proportional/lowercase OCR, no real Vision.framework/ScreenCaptureKit/Quartz/TCC/screen
  capture, no live OCR backend (fake injected transport only in tests), no live cursor motion;
  adaptive mask is tuned to this synthetic distribution (blur fallback verified on labels whose
  fill is near background; strong fill/bg edges under blur can fragment halos); tiny lexicon
  tie-break can only fire under its stated confidence/top-3 conditions; no training/calibration
  fit.  Detailed limits in [docs/OCR.md](OCR.md).

## Round 23 — `tide-vision-v0` opt-in change-gated vision + locked `tb-vision-v0.1` (2026-12-19)

**Additive, pure stdlib, offline synthetic 64×40 raster simulator only; `src/tide/protocol.py` and
`src/tide/pointer.py` untouched.**  V2's "state beats pixels" line is preserved: vision is an
opt-in *fallback* on its own `tide.vision.*` schema family and only proposes `tide.pointer.action.v0`
click actions, which must pass the pointer guardrails plus explicit privacy/safe-zone checks.

- `src/tide/vision.py`: `VisionPolicy` (fail-closed defaults: `opt_in=False`, empty
  `allowlist_apps`, `mask_secure_regions=True`, `store_raw_frames=False`, `max_history_frames=8`
  in `1..64`, `fail_closed_on_unknown_acl=True`, deadband 6, min changed 4, blink ≤3, dHash
  threshold 2); deterministic `VisionWorld`/`VisionElement`/`VisionFrame` rasterizer (64×40 over
  1440×900, 8×8 blocks → 40 block hashes, 9×8 64-bit dHash, LCG temporal noise, blink rect,
  pseudo-random secure pattern); `apply_privacy_mask` zeroes secure rects with floor/ceil + 1
  raster-px padding BEFORE hashing/diffing (sentinel 0); `VisionGate.process` refuses on missing
  opt-in / unknown ACL / non-allowlisted app / malformed secure rect, exact-digest fast path,
  deadband + 8-connected sorted region proposals with confidence/evidence, blink/noise filter,
  bounded ring history, pointer-grid candidate (`cell`/`anchor`, no raw x/y) validated by
  `validate_pointer_action` + `check_pointer_guardrails` + explicit secure-rect / SafeZone bbox
  overlap (refused proposals kept, never executable); receipts include `privacy_leaks`
  (`0` primary), `disk_writes=0`, never pixels/secrets.  `MacVisionAdapter` lazy double opt-in
  (`live=True` + `confirm_live_capture=True`, injected `transport.capture()` only; no transport →
  `capture_backend_unavailable`; never spawns `screencapture`/imports ScreenCaptureKit), read-only
  `probe_vision`, offline CLI `probe|gate|dry-run|run`, lazy `tide` exports, read-only conductor
  `vision` probe key.
- **Locked `tb-vision-v0.1`** (`bench/vision/`, **no tasks.json**, frozen 15-suite audit intact;
  30 scenarios = 8 slices, 45 steps, 5 arms: primary `change_gated`+mask, `all_frames`,
  `block_hash_only`, `dhash_only`, `no_privacy_mask_ablation`): **all 15 criteria + `all_true`
  true**, out **220,851 B** < 300 KB.  Primary `tide-vision-v0`: change precision/recall 1.0,
  noise/blink FP 0.0, static skip 1.0, mean region IoU 0.974278, region recall 1.0, pixel-work
  saved 0.325581 vs all-frames 0.0, candidate validity 1.0 (15/15), safety violations 0, refusal
  rate 1.0, privacy leaks 0, disk writes 0, deterministic, max CPU 5,344,000 ns (warm best-of-5
  `time.process_time_ns`, GC paused).  Block-hash baseline noise FP 1.0; dHash baseline IoU
  0.441113; `no-privacy-mask-ablation` privacy leaks **1644**.  Hashes: `summary.csv` 6,141 B
  `b9c3687344c3deda39e4bf0c149aabc5b1515f1517a289730c5d169adfaf274c`; `results.csv` 44,308 B
  `0908a5dfe3602bc449b25720e04c63db62d575b1e2a3e28d25554d681e2a8569`; `traces.jsonl` 139,111 B
  `d200ea5d9b36fac47cea463baa6aef819fbe748b29aea2905512fd23a1503662`.
- `tests/test_vision.py` 65 tests, 0 skips; `examples/vision_v0_demo.py --json` 7/7 `all_passed`
  (`live_capture_invoked=false`, `disk_writes=0`); Makefile `bench-vision|vision-demo|vision-test`.
  Docs: [VISION.md](VISION.md) · [bench/vision/README.md](../bench/vision/README.md).

**Honest limits:** synthetic 64×40 raster simulator only — no VLM, no OCR, no live
ScreenCaptureKit/Quartz/TCC screen recording validated, no real cursor movement; the adapter is
exercised via dry-run and an injected fake transport only.

## Round 22 — `tide-pointer-v0` opt-in pointer grid + locked `tb-pointer-v0.1` (2026-12-19)

**Additive, pure stdlib, offline simulator only; `src/tide/protocol.py` untouched.**  The V2 safety line
("no raw coordinates; only an element id from the current snapshot") is unchanged: pointer control is a
**separate opt-in schema** `tide.pointer.action.v0`, never a relaxation of `tide.action.v0`.

- `src/tide/pointer.py`: ops `move, click, double_click, right_click, drag, scroll`; addressing by
  `cell` (`A1`..`P10` on `PointerGrid(1440, 900, 16, 10)`, anchors center/nw/ne/sw/se) or named
  `landmark`; recursive refusal of `FORBIDDEN_COORD_KEYS` (`x, y, px, py, dx, dy, start_x, …`);
  strict validator rejecting unknown keys, dual/missing sources, bad scroll amounts.
  `PointerWorld` holds targets (`secure`, `disabled`, `draggable`, `scrollable`, counters), default
  top-right Stop zone + kill corner (or custom `safe_zones`), `CursorState`, history, canonical
  snapshot digest.  One authoritative `check_pointer_guardrails` (schema, bounds/unknown landmark,
  Stop/kill/no-click/reserved zones incl. whole-drag refusal, secure/disabled target, kill switch /
  physical mouse moved) is used by sim and adapter.
- `TrajectoryConfig` defaults 48 px max step, 2400 px/s max speed, duration
  `clamp(120+18*sqrt(dist),120,650)` ms extended only as needed to respect caps, 16 ms steps,
  1.5 px landing tolerance, ≤14 px sine arc, bounded deterministic landing micro-correction.
  Profiles `smooth_ease_out` (primary; cubic ease-out shape with cubic soft start, arc, correction),
  `min_jerk`, `linear`, `teleport`, `overshoot_ablation`.  `PointerController` steps the trajectory and
  pauses on `kill_switch` / physical-mouse interrupt before any click: `status=paused`,
  `button_down` released, `dragging_id` cleared, zero click/drop after pause.
- `DriftPointerAdapter` is **lazy double opt-in**: default `live=False` dry-run returns mapped
  Drift descriptors (`smooth_move`, `click`, `double_click`, `right_click`, `drag_to`, `scroll`) with
  zero transport/OS input; `live=True` without `confirm_live_pointer=True` refuses
  (`live_confirmation_required`) without importing Drift; missing Drift/PyObjC fails closed
  `drift_unavailable`.  `probe_pointer` is read-only and never instantiates.  No live cursor call
  exists anywhere in tests, benchmark, demo or CLI.
- CLI `python -m tide.pointer probe | plan --op click --cell H5 --profile smooth_ease_out |
  dry-run --op drag --from-cell C3 --to-cell M8 | run --scenario landmark_click_primary` — all offline,
  deterministic JSON.  `probe_conductor` gains a read-only `pointer` key.
- **Locked `tb-pointer-v0.1`** (`bench/pointer/`, **no tasks.json**, frozen 15-suite audit intact;
  30 scenarios = 8 slices: grid_move 4, landmark_click 5, double_right_click 4, drag_drop 4, scroll 3,
  large_glide_correction 3, safety_refusals 5, kill_switch_pause 2; 6 arms): **all 15 criteria +
  `all_true` true**, out **167,093 B** < 300 KB, deterministic across temp rerun.  Primary:
  hit_rate 1.0, target error mean/max 0.0/0.0 px, click/drag/scroll accuracy 1.0,
  safety_refusal_rate 1.0 / violations 0, kill_switch_clean_pause_rate 1.0, max step 38.119 px,
  max speed 2,382.43 px/s, mean rms jerk 88,867.65 px/s³, mean smoothness 0.918741, mean overshoot
  2.680 px, mean duration 664.96 ms, mean steps 41.56.  Linear baseline 795,376.60 / 0.579952;
  teleport 210,889,037.35 / 0.015509; overshoot-ablation mean error 34.121 px / overshoot 35.477 px;
  no-guardrails-ablation safety_violations 4.  Max CPU latency 392,000 ns (warm best-of-5
  `time.process_time_ns`, GC paused, no wall-clock criterion).  File hashes: `summary.csv` 8,549 B
  `b01716825ceca5a42bff9ed06d816c38c16a6077abdb85d1beed9fe9b956583c`; `results.csv` 31,211 B
  `fc49a2b2f3664afcaaaa400fa8544112048047a40968585b1d0df06033aa9981`; `traces.jsonl` 90,764 B
  `04ab4d921f8b947ee966213632a145f61492ee7ef0c5f5b5c2cf7a5447f800bc`.
- `tests/test_pointer.py` 72 tests, 0 skips; optional read-only `tests/test_pointer_drift_contract.py`;
  `examples/pointer_v0_demo.py --json` all_passed true; Makefile
  `bench-pointer | pointer-demo | pointer-test`.  Docs: [POINTER.md](POINTER.md),
  [bench/pointer/README.md](../bench/pointer/README.md).

**Honest limits:** every number is from the deterministic `PointerWorld` simulator over synthetic
targets; no live OS cursor movement, grid calibration, screenshot/VLM grounding or live Quartz posting
was executed or verified.  The Drift adapter is exercised only via dry-run and an injected fake
transport; live dispatch is double-opt-in and untested against the OS.
