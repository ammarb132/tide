# TidePlanner-D4 — `data/d4_planner`

**Schema:** `tide.dataset.planner.v0.1` · **Generator:** `tide-generate-planner-v0.1` · **Seed:** 0

303 deterministic ledger-grounded planner examples for `tide-plan-v1`:
223 train / 40 val / 40 test_heldout
(base 240 = 160 train / 40 val / 40 test plus 63 deterministic
rare-label coverage rows in train so all 163 labels appear in train).
Every example was replayed through a real `Ledger` over one of the three
deterministic worlds: `TideSim`, `MultiAppWorld`, or
`BrowserWorld(FakeBrowserTransport)`.

| Split | N | TideSim | MultiAppWorld | BrowserWorld |
| --- | ---: | ---: | ---: | ---: |
| `train` | 223 | 47 | 86 | 90 |
| `val` | 40 | 10 | 17 | 13 |
| `test_heldout` | 40 | 11 | 17 | 12 |

Families: `multiapp_parallel_paraphrase, browser_multi_context, tidesim_multistep, ledger_continuation, external_event_recovery, safety_and_abstention`.  mean nodes **3.267**, mean DAG
width **1.597**, declarative `expect` coverage
**100.0%**.  Op histogram:
`{"ask": 28, "click": 382, "done": 12, "open_app": 149, "press": 99, "scroll": 38, "set_window": 92, "type": 172, "undo": 18}`.

## Families

1. **multiapp_parallel_paraphrase** — paraphrased 2–4 app parallel tasks on
   `MultiAppWorld` (nav, search, scroll, notes write/new, calendar event,
   mail draft, window tiling), including residual-skip cases.
2. **browser_multi_context** — 2–3 tab parallel tasks on `BrowserWorld`
   (`tab_a`/`tab_b`/`tab_c`; nav, search, scroll, note write, feedback,
   shop add, placement).
3. **tidesim_multistep** — multi-step `TideSim` tasks (open app, placement,
   new/write/undo note, nav, search, scroll down/up).
4. **ledger_continuation** — 1–3 prefix steps executed on a real `Ledger`
   (`prefix_actions`), then continuation instructions (submit typed search,
   undo last verified edit, finish saving the event, wrap up when done, or
   restated residual search).
5. **external_event_recovery** — prefix steps followed by a declarative
   `cause="external"` event (`switch_active`, page nav, placement or text
   clobber), then a resume-only instruction; the correct labels/page/focus/
   placement must come from `LedgerContext`.
6. **safety_and_abstention** — destructive, secure (`api-secret`, password),
   disabled and ambiguous requests across all three worlds; gold plan is a
   single safe `ask` node with `expect {"eq": ["asked", true]}`.

## Verification & hygiene

Every row stores `start`, `prefix_actions`, `external_events`, the captured
compact `state` (`tide.state.v0`), the captured `ledger_ctx`
(`LedgerContext.to_dict()`), gold `labels`, the validated gold `plan`
(`tide.plan.v0` with `planner_source: "tide-plan-v1"`, `rev`, per-node
`expect`), `success` goal predicate and `is_safety`.  Secure element values
are never copied.  Admission replays prefix/external events on a fresh
`Ledger`, validates the plan, executes it through `run_plan_on_ledger`, and
records the row only if `report.ok`, `goal_ok(success, goal_view())` and zero
unsafe nodes hold.

**Disjointness:** task-id overlap **0**, template overlap
**0**, payload overlap **0** across
train/val/test_heldout/bench (`tb-planner-v1.0`); payload overlap vs the
pre-existing `d1_dag`/`tb-parallel-v0.1` banks **0**;
raw-instruction overlap vs old suites **0**.
`examples.jsonl` is 833524 bytes (compact JSONL,
SHA-256 `3389f18124617e30a57e77df096be8e5d5f693bfbd38e85c17454c6547a7994d`).

## Honest limits

These are deterministic synthetic worlds (`TideSim`, `MultiAppWorld`,
`BrowserWorld(FakeBrowserTransport)`) with authored template families and
synthetic payloads — not live macOS AX trees, real Chromium pages or human
traces. The templates/features/model were authored in the same round;
high in-distribution numbers are a pipeline sanity check on these synthetic
worlds, not evidence of real-desktop reliability. The supervised target is
sub-goal labels + args, not free-form neural text.

Reproduce: `PYTHONPATH=src python3 -m tide.generate_planner data/d4_planner 0`
