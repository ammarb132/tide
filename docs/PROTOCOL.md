# Tide protocol v0 — state · action · outcome

This is the contract between *anything that can see a desktop* (a simulator, a macOS adapter,
a benchmark fixture), *anything that can decide* (a rule, a classifier, an LLM) and *anything
that can prove what happened* (the verifier).

**Version:** `tide.state.v0` / `tide.action.v0` · additive changes are minor; incompatible
changes must bump `schema`.

Code: [`src/tide/protocol.py`](../src/tide/protocol.py).

---

## 1. State (`tide.state.v0`)

One JSON snapshot of what the controller may know at decision time.

```json
{
  "schema": "tide.state.v0",
  "ts": 1760000000.0,
  "app": "browser",
  "bundle": "com.tide.Browser",
  "window": {"id": "w1", "title": "Home — Tide", "bounds": [0, 0, 1440, 900], "focused": true},
  "url": "https://tide.test/",
  "title": "Home — Tide",
  "scroll": 0,
  "focused_id": "browser.search",
  "elements": [
    {"id": "browser.nav.docs", "role": "link", "label": "Docs",
     "bounds": [90, 20, 60, 24], "enabled": true, "focused": false,
     "actions": ["click"], "value": null, "secure": false},
    {"id": "browser.search", "role": "textbox", "label": "Search",
     "bounds": [600, 20, 300, 30], "enabled": true, "focused": true,
     "actions": ["type", "click"], "value": "ti", "secure": false}
  ],
  "windows": [
    {"id": "w1", "app": "browser", "title": "Home — Tide", "bounds": [0, 0, 1440, 900], "focused": true}
  ],
  "history": [
    {"i": 0, "op": "click", "ok": true, "verified": true, "state_hash": "…"}
  ]
}
```

| field | meaning |
|---|---|
| `app`, `bundle` | frontmost application (name + bundle id when known) |
| `window` | foreground window: id, title, bounds `[x, y, w, h]` in screen points/px as the adapter defines |
| `elements[]` | **the whole action surface**. `id` is the only way to name a target |
| `elements[].role` | `link`, `button`, `textbox`, `tab`, `menuitem`, `checkbox`, `window`, … |
| `elements[].actions` | what the state says is possible on it (subset of `["click","type","focus"]`) |
| `elements[].value` | current text value (null if not a field). **never for secure fields** |
| `elements[].secure` | if true the field is inert: cannot read, type or click |
| `focused_id` | element with keyboard focus (or null) |
| `url`, `title`, `scroll` | browser/page context when available |
| `windows[]` | other windows, for "focus X", "move it left" etc. |
| `history[]` | the last few action outcomes in this session (the causal trace) |
| `ts` | wall time. **Excluded from the state hash** |
| `digest()` | not serialized — `sha1(json(state minus ts and history))`, the verifier's anchor |

**No screenshot, no pixels, no OCR text is required.** An adapter may add a `text` field to an
element if OCR was used; that's a fallback detail, not the contract.

### Invariants

1. **Element ids are stable across snapshots for the same logical control.** Use a hash of
   (role, label, ordinal) or the toolkit's own stable id. Never hand out ids that change every
   frame — the model can't reason about them.
2. **Ids only mean something in the snapshot they came from.** The executor re-validates the
   id against the *live* state immediately before dispatch. A stale id → action refused.
3. **`secure: true` is a hard wall.** No type, no click, no value.
4. **`history` is append-only, bounded, and excluded from the hash.**

---

## 2. Actions (`tide.action.v0`)

Every legal action. Nothing else can be emitted by a policy or a model.

| op | args | meaning |
|---|---|---|
| `click` | `element_id`; optional `button` (`left`/`right`), `count` (1/2) | click an element from the snapshot |
| `type` | `text`; optional `element_id` | append literal text into a text field (need not be focused; the action focuses it) |
| `press` | `key` | one key: `Enter`, `Escape`, `Tab`, `Space` … |
| `open_app` | `app` | bring an app forward (launch if needed) |
| `focus_window` | `app`; optional `title` | focus a named window |
| `scroll` | `direction` (`up`/`down`), `amount` (1–50) | scroll the current page |
| `set_window` | `where` ∈ `left,right,top-left,top-right,bottom-left,bottom-right,fill,center` | place the active window |
| `wait` | `ms` (0–5000) | let the world settle |
| `ask` | `question` | stop and ask the user (a clarification, not a failure) |
| `undo` | — | undo the last Tide edit (if the adapter supports it) |
| `done` | optional `summary` | the policy is finished |

**Rules that are part of the protocol:**

- **No raw coordinates.** `{"op":"click","x":10,"y":20}` is rejected by validation. If no
  element exists, use `ask` — or an explicit opt-in pointing action in a future minor version.
- **No implicit submit.** `type` never presses Enter. Submitting is a separate `press`.
- **Unknown key → invalid.** Extra fields are errors, not ignored.
- **`ask` and `done` end the turn.** They are success states for "correct refusal" / "I'm done",
  not automatic failures (task predicates decide).

Examples:

```json
{"op": "click", "element_id": "browser.nav.docs"}
{"op": "type", "text": "tide", "element_id": "browser.search"}
{"op": "set_window", "where": "left"}
{"op": "ask", "question": "There are two 'Share' buttons. Which one?"}
```

`validate_action(action) -> list[str]` returns `[]` for a valid action. It is called by the
runner *before* dispatch, in addition to the live-state revalidation.

---

## 3. Outcome

```json
{"ok": true, "verified": true, "effect": "page → docs",
 "state_hash": "…", "latency_ms": 12.4, "error": null}
```

- `ok` — did the adapter accept and execute the action?
- **`verified`** — did the post-state actually show the expected change? A click that fired but
  cannot be read back is `verified:false`, never a success.
- `effect` — short human text for the panel / logs.
- `error` — the failure text when `ok:false`.

A task's success is a declarative predicate evaluated on the world state after the run, e.g.:

```json
{"all": [{"eq": ["app", "notes"]}, {"contains": ["note", "hello world"]}]}
```

Supported: `eq`, `ne`, `contains`, `gt`, `gte`, `lt`, `lte`, `in`, `all`, `any`, `not` over dotted
paths of the goal view (TideSim: `app`, `note`, `page`, `scroll`, `query`, `asked`,
`placement.*`, `focused_id`).

---

## 4. TideTrace (`tide.trace.v0`) — the data atom

One JSONL line per turn. Everything we train on and every number we publish comes from these.

```json
{
  "trace_id": "sess7-00012",
  "task": "seed.type_note",
  "utterance": "open notes and type hello world",
  "asr": {"text": "open notes and type hello world", "conf": 0.94, "alts": []},
  "state": { "…the state the policy saw…" },
  "candidates": [{"op": "open_app", "app": "notes"}, "…"],
  "action": {"op": "open_app", "app": "notes"},
  "outcome": {"ok": true, "verified": true, "effect": "app → notes", "latency_ms": 11},
  "latency": {"plan_ms": 0.4, "exec_ms": 9.0, "verify_ms": 1.2, "total_ms": 10.6},
  "user": {"feedback": null, "retry_of": null}
}
```

- one file per session; `state` may be replaced by `state_hash` + a `state_path` for big runs;
- `user.feedback` ∈ `null | "good" | "bad" | "retry"`;
- **never log secure field values, passwords, or raw audio without explicit consent**;
- public datasets strip `app` titles that could identify a person; keep element labels only.

---

## 5. World events & deltas (`tide.event.v0`, `tide.delta.v0`)

The ledger keeps an **append-only causal event log** in addition to immutable snapshots.
One committed state change = one event = one revision bump.

```json
{
  "schema": "tide.event.v0",
  "rev": 1842,
  "t_ms": 1760000000123,
  "source": "action",
  "app": "chrome",
  "what": "page → docs",
  "before_hash": "…",
  "after_hash": "…",
  "cause": "action:n3",
  "key": "chrome"
}
```

| field | meaning |
|---|---|
| `schema` | always `tide.event.v0` |
| `rev` | global revision this change produced (monotonic, starts at 3 → 4 …) |
| `t_ms` | monotonic milliseconds since the ledger was created |
| `source` | `action` \| `external` \| an adapter name |
| `app` | the mutated surface (`chrome`, `safari`, `notes`, `calendar`, `mail`, `window_manager`) |
| `what` | short human-readable effect |
| `before_hash`, `after_hash` | content hashes of the full state before/after |
| `cause` | `action:<node id>` for our own action, `external` for a user/OS event |
| `key` | optional actor key / surface that owns the change |

`ledger.events(since_rev=0)` returns the events with `rev > since_rev`;
`ledger.export_events_jsonl(path)` writes them as JSONL.
`ledger.subscribe_events(fn)` pushes event dicts; `ledger.wait_for_event(predicate)` waits
on them. `ledger.ingest_event(source, app, what, cause="external", mutator=…)` records an
external change and bumps both the global revision and that surface's key revision.

**Per-key revisions.** Every surface has its own revision: `ledger.key_rev("notes")`.
Concurrent actors on different surfaces advance the global `rev` but do not invalidate each
other's plans (`expect_key_rev`), while an external event on `notes` does invalidate a
`notes` plan. A no-op action does not bump `rev` and appends no event.

### 5.1 DOM event sources (round 5, additive — `tide.event.v0` unchanged)

The real-browser DOM bridge (`tide.browser.DomObserver`, backed by in-page
`MutationObserver` + hash/navigation/input/focus/scroll listeners in headless Chromium) records
externally observed DOM changes through `Ledger.ingest_snapshot(..., cause="external", key=surface)`
with `source` one of these names (frozen list `tide.browser.DOM_SOURCES`):

| `source` | in-page trigger | coalescing / semantics |
|---|---|---|
| `dom.mutation` | `MutationObserver` on `document.documentElement` (`childList`, `subtree`, `attributes`, `characterData`) | leading-window ~12 ms timer; one event per burst; digest-deduped by `SnapshotTracker` |
| `dom.navigation` | `hashchange`, `popstate`, page `framenavigated`/`load`, and the fixture's History-API `tide:navigate` route hook | coalesced ~12 ms; external `location.hash` changes push `dom.navigation` |
| `dom.input` | `input` / `change` events (text fields, textareas) | coalesced; typing that does not submit stays on the same page |
| `dom.focus` | `focusin` events | coalesced; the snapshot's `focused_id` changes |
| `dom.scroll` | `scroll` listener | coalesced; the snapshot's `scroll` changes |

`cause` distinguishes our own action from an external observer event:

- `cause="action:<node id>"` / events pushed while that surface is executing one of our actions
  are attributed to the active cause; they count as DOM telemetry but never burn an external
  key revision. Own-action events travel with `own:true` and no snapshot payload (the action
  response already carries the authoritative post-action state).
- `cause="external"` events (external DOM mutation, external navigation, timer/user change)
  carry `snapshot` + `goal_view`; `DomObserver` merges the surface cache into the full
  `tide.state.v0` world snapshot, runs it through `SnapshotTracker.feed(..., source=f"dom.{kind}")`,
  and only when the digest changes calls `Ledger.ingest_snapshot(..., key=surface)`.
  Unchanged digests return `None` and burn zero revisions.
- `Ledger.wait_for` / `Ledger.wait_for_event` are woken by the condition variable on the new
  revision (event-driven, no polling sleep loop).

The merge keeps the existing state schema; per-surface `windows[]` entries carry additive
`url`, `scroll`, `focused_id` and `goal` fields so a change on any surface (including a
non-active one) changes the merged content digest.

The delta between two retained revisions is compact and frozen as:

```json
{
  "schema": "tide.delta.v0",
  "changed": true,
  "since": 3,
  "rev": 4,
  "scalars": {"url": ["https://tide.test/", "https://tide.test/docs"]},
  "elements": {"added": ["…"], "removed": ["…"], "changed": ["…"]},
  "window": [{"…before…"}, {"…after…"}],
  "windows": {"changed": ["chrome"], "added": [], "removed": []}
}
```

`changed` is `true` iff anything visible moved. `scalars`, `elements` and `window`
appear only when that category changed; `windows` appears only when the multi-window
layout changed. `since` is the base revision and `rev` is the current revision at the
time of the read.

---

## 6. Action DAG plans (`tide.plan.v0`)

A plan is a DAG of protocol actions with explicit dependencies, per-app actor keys,
risk classes and optional post-conditions. It is the unit the planner emits and the
scheduler executes.

```json
{
  "schema": "tide.plan.v0",
  "rev": 0,
  "confidence": 0.93,
  "nodes": [
    {"id": "n1", "action": {"op": "open_app", "app": "chrome"}, "deps": [], "key": "chrome",
     "risk": "read", "optional": false, "expect": {"eq": ["chrome.opened", true]}},
    {"id": "n2", "action": {"op": "open_app", "app": "notes"}, "deps": [], "key": "notes",
     "risk": "read"},
    {"id": "n3", "action": {"op": "set_window", "where": "left"},
     "deps": ["n1"], "key": "chrome", "risk": "reversible",
     "expect": {"eq": ["chrome.placement", "left"]}},
    {"id": "n4", "action": {"op": "set_window", "where": "right"},
     "deps": ["n2"], "key": "notes"},
    {"id": "n5", "action": {"op": "click", "element_id": "notes.body"},
     "deps": ["n4"], "key": "notes"},
    {"id": "n6", "action": {"op": "type", "text": "hello", "element_id": "notes.body"},
     "deps": ["n5"], "key": "notes", "expect": {"contains": ["notes.note", "hello"]}}
  ]
}
```

| field | meaning |
|---|---|
| `schema` | optional in a dict, if present must equal `tide.plan.v0` |
| `rev` | optional non-negative integer: the ledger revision the plan was built against |
| `nodes[]` | non-empty list; each node has `id` (unique, non-empty), `action` (valid `tide.action.v0`) |
| `nodes[].deps` | optional list of node ids; all must exist; no self-dependency; acyclic (Kahn) |
| `nodes[].key` | optional actor key; nodes sharing a key are never concurrent |
| `nodes[].optional` | optional bool; an optional failure does not fail the plan |
| `nodes[].risk` | optional: `read` \| `reversible` \| `destructive` (default `reversible`) |
| `nodes[].expect` | optional declarative predicate (same language as task `success`) checked after execution |
| `confidence` | optional number in `[0.0, 1.0]` |
| `notes` | optional string |
| `planner_source` | optional string (round 8 additive): e.g. `gate_v1` on a gate-produced plan |
| `gate_confidence` / `gate_margin` | optional numbers in `[0.0, 1.0]` (round 8 additive): calibrated gate top-1 probability and margin recorded on a `gate_v1` plan |

Unknown **top-level** keys are rejected, as are unknown node keys. `validate_plan_dict(obj)`
returns a list of problems (`[]` = valid); `plan_json_schema()` returns a Draft 2020-12
JSON Schema whose `$defs.action` is `action_json_schema()`. A plan can be converted to
and from scheduler nodes with `tide.schedule.plan_from_dict()` / `plan_to_dict()`.

Plan rules: actions are only `tide.action.v0`; nothing uses raw coordinates; `type` never
submits (a `press` is a separate node); `destructive` nodes require explicit confirmation;
stale revisions are refused with `StaleState` (per-key revisions let independent actors
commit concurrently).

### 6.1 Receipts (`tide.receipt.v0`) — additive (round 3)

`tide.receipt.v0` (`RECEIPT_SCHEMA` in `tide.protocol`) is an **output** record emitted by
`tide.live`. It is not an input to the world, and no state/action/plan schema changed.
`LiveSession.handle_request()` appends one `TurnReceipt` per final utterance (or undo turn).

```json
{
  "schema": "tide.receipt.v0", "turn_id": "turn-0001",
  "utterance": "open Calculator and move it left", "mode": "dry-run",
  "epoch": 0, "cancelled": false, "ok": true,
  "rev_before": 1, "rev_after": 1, "planner_source": "l0",
  "plan": {"schema": "tide.plan.v0", "nodes": ["..."]},
  "nodes": [{
    "id": "open_calculator", "op": "open_app", "risk": "read", "key": "calculator",
    "status": "dry_run", "ok": true, "verified": false,
    "effect": "dry-run: launch_app:Calculator", "error": "dry-run (no input sent)",
    "refusal_reason": null,
    "drift_calls": [{"action_type": "launch_app", "target": "Calculator", "media": "none"}],
    "before_hash": "…", "after_hash": "…", "rev": 1, "elapsed_ms": 0.34,
    "undoable": false
  }],
  "refusals": [], "undo_stack": [],
  "clock": {"label": "...", "events": ["..."], "summary": {"..." : "..."}},
  "end_of_speech_to_first_effect_ms": 1.07, "partials_seen": 2
}
```

| field | meaning |
|---|---|
| `mode` | `dry-run` (default: mapping preview, `verified:false`, zero input) or `live` |
| `planner_source` | `l0` \| `planner` \| `refusal` \| `override` \| `undo` \| `voice_cancel` \| `gate_v1` (round 8 additive) |
| `nodes[].status` | `ok` \| `dry_run` \| `refused` \| `ask` \| `error` \| `skipped` \| `cancelled` |
| `nodes[].verified` | a live read-back proved the change (never true in dry-run) |
| `nodes[].drift_calls` | the exact Drift `Decision`s the map produced (the dry-run preview) |
| `nodes[].undoable` | verified reversible non-local node; its id is pushed to `undo_stack` |
| `refusals[]` | `{"id","status","reason"}` for refused / ask / cancelled nodes |
| `clock` | `tide.timeline.Clock.to_record()` for the turn (six phase marks per node) |
| `end_of_speech_to_first_effect_ms` | monotonic ms from the final chunk's `end_of_speech_t0` to the first `response.end` (dry-run: `dispatch.end`); `null` without a speech time |
| `partials_seen` | count of read-only partial hypotheses for the utterance (never executed) |

A destructive text request is a single read-risk `ask` node: `ok:false`, non-empty
`refusals`, zero dispatch. `undo_stack` lists node ids; the `undo` turn itself is not pushed.
Unknown receipt fields are additive and must be ignored by consumers.

### 6.5 Additive round-8 `gate_v1` metadata (no schema break)

Round 8 adds an **opt-in** L1 candidate-gate path to `tide.live.plan_request(...)`
(`gate=None` default; active only when a caller passes `gate=...`). When the
gate returns a confident non-`ask`/non-`done` action after `plan_l0` does not
match, the returned `tide.plan.v0` is a one-node plan whose top level
additively carries `planner_source: "gate_v1"`, `gate_confidence` (calibrated
top-1 probability) and `gate_margin` (`p_top1 - p_top2`), and the tuple source
is `"gate_v1"`. `TurnReceipt` exposes the same `planner_source`, additive
`gate_confidence`/`gate_margin` fields (omitted when absent), and keeps the
plan under `receipt.plan`. If the gate abstains, `plan_request` falls through
to an explicitly provided L2 planner or returns an `ask` refusal plan; it
never emits an unconfident action. Existing state/action/receipt shapes are
otherwise unchanged, and `validate_plan_dict` accepts the three additive plan
keys. `docs/PROTOCOL.md` §6 only grows fields; it does not change v0
semantics.

### 6.6 Additive round-9 learned verifier fields (no schema break)

Round 9 adds an **opt-in** stdlib verifier hook. Defaults (`verifier=None`,
`verifier_mode="advisory"`, CLI `--verifier off`) leave every existing
behaviour and serialized byte shape unchanged: the additive `verifier` field
is omitted whenever it is `None`.

**`NodeResult.verifier`** (`dict | None`) appears only when a verifier was
active for that node; `NodeResult.to_dict()` includes `"verifier"` only when
not `None`. `run_plan` propagates the executor outcome's `verifier` dict.
`LedgerExecutor(..., verifier=None, verifier_mode="advisory")` and
`run_plan_on_ledger(..., verifier=None, verifier_mode="advisory")` accept the
model and mode. `verifier_mode` is one of `"off" | "advisory" | "strict"`.
Before-state snapshots are captured only when a verifier is active. After the
deterministic `expect` check, the executor calls `verifier.verify(...)` with
the real `tide.delta.v0`, `tide.event.v0` events and (when available)
`goal_view`; verifier exceptions are isolated and recorded as an abstaining
`verifier_exception` decision without aborting the DAG.

**`NodeReceipt.verifier`** and **`TurnReceipt.verifier`** (`dict | None`) are
additive on `tide.receipt.v0`. `NodeReceipt.to_dict()` omits `"verifier"` when
`None`; `TurnReceipt.to_dict()` does the same. In live turns, only live
executed nodes are scored (never dry-run, refused, `ask`, or cancelled nodes):
the executed node result/receipt receives the `VerifierDecision.to_dict()`
including `expected_diff`, `checks`, `verdict`, `probability`, `confidence`,
`abstained`, `reason`, and `latency_ms`. When a verifier is active,
`LiveSession` aggregates scored node decisions into `TurnReceipt.verifier`:

```json
"verifier": {
  "mode": "advisory", "version": "tide-verifier-v0",
  "scored_nodes": 1, "verified_count": 1, "failed_count": 0,
  "abstained_count": 0, "mean_probability": 0.999903,
  "mean_latency_ms": 0.04, "deterministic_disagreements": 0
}
```

`LiveSession.status()` adds `"verifier": self.verifier_mode` when a verifier
is configured, else `"off"`. CLI `python -m tide.live` accepts
`--verifier {off,advisory,strict}` (default `off`) and
`--verifier-model` (default `models/tide-verifier-v0`).

**`VerifierDecision`** schema (`tide.verifier.VerifierDecision.to_dict()`):

```json
{
  "verdict": "verified | failed | abstain",
  "probability": 0.9999,
  "confidence": 0.9999,
  "abstained": false,
  "reason": "probability_above_verify_threshold | probability_below_fail_threshold | uncertain_band | dry_run_unverified | deterministic_expect_failed",
  "expected_diff": {
    "op": "type", "target_surface": "notes", "expect_changed": true,
    "expected_app": null, "expected_page_or_url": null,
    "expected_element_id": "notes.body", "expected_focus_id": "notes.body",
    "expected_text_append": "hello", "expected_scroll_dir": null,
    "expected_scroll_amount": null, "expected_placement": null,
    "expected_bounds": null, "expect_predicate": null
  },
  "checks": { "primary_match": true, "actual_changed": true, "expect_state_ok": true, "...": "..." },
  "latency_ms": 0.04
}
```

`confidence` is `max(probability, 1 - probability)` for model decisions (the
dry-run guardrail reports `probability: 0.0`, `confidence: 1.0`); probabilities
are temperature-scaled `P(verified)`. `verdict` is `"abstain"` (and
`abstained: true`) in the uncertain band between the calibrated fail/verify
thresholds. Expected-diff synthesis (`derive_expected_diff`) covers all
`tide.action.v0` ops over `TideSim`, `MultiAppWorld`, and `BrowserWorld`.
`extract_verifier_features(..., ablation="no_expected_diff")` strips expected-diff
features and primary-match/mismatch op crosses. Secure (`secure: true`)
element values are never read into, emitted by, or embedded in expected
diffs, features, checks, or decisions.

**Mode semantics.**

- `off`: no before-state capture, no verifier call, no additive field.
- `advisory`: the verifier runs and its decision is attached (`NodeResult`,
  `NodeReceipt`, `TurnReceipt`), but it **never** changes `out.verified`,
  `out.ok`, `rec.verified`, node status, or errors.
- `strict`: **downgrade-only**. If deterministic/read-back verification left
  `out.verified` (or `rec.verified`) `True`, and the learned verifier returned
  a non-abstained `"failed"`, set `verified=False` and
  `error = error or "learned verifier rejected state delta"` (and receipt
  status `"error"`, `undoable=False`). It never upgrades a failed
  deterministic `expect` or a dry-run node to verified; abstaining never
  downgrades.

**Dry-run invariant.** A dry-run node is never verified and never scored by
the learned verifier: `mode: "dry-run"`, node `status: "dry_run"`,
`verified: false`, no `NodeReceipt.verifier`, and an active
`TurnReceipt.verifier` reports `scored_nodes: 0`. The verifier itself also
hard-guardrails `dry_run=True` to `verdict="abstain"`,
`reason="dry_run_unverified"`, `probability=0.0`; and
`deterministic_expect=False` to `verdict="failed"`,
`reason="deterministic_expect_failed"`, never `"verified"`.

### 6.7 Additive round-10 `tide-plan-v1` planner (no schema break)

Round 10 adds an **opt-in** ledger-grounded structured planner to the L2 planner
slot. No state/action/event/delta/plan/receipt schema changes: a `tide-plan-v1`
plan is a normal `tide.plan.v0` DAG that uses only already-frozen additive plan
fields — `planner_source: "tide-plan-v1"`, `rev` (the ledger revision the plan
was built against), calibrated `confidence` in `[0,1]`, node `key`/`risk`/`deps`
and per-node declarative `expect` predicates (evaluated by the executor through
`goal_ok` against the live `goal_view`, never destructive). The **default**
`plan_request(..., planner=None)` / `LiveSession(planner=None)` path keeps the
committed `tide-plan-v0` behaviour and the receipt `planner_source: "planner"`
(or `"l0"` when the L0 parser matches).

**Model input (in-process, not serialized).** `PlannerV1.plan(instruction,
state, ledger_ctx=None)` / `.decide(...)` accept the raw `tide.state.v0`
snapshot and an optional `LedgerContext` (`rev`, `delta`, `key_revs`,
`recent_events`, `recent_transitions`, from `ledger_context_from_ledger`);
`LiveSession` / `plan_request` pass it automatically when the planner exposes
`supports_ledger_ctx=True` (checked with `getattr`, so older/custom planners are
called with the legacy `(text, state_for_planner(state))` signature unchanged).
`PlanDecision` (`to_dict()`) is `{plan, planner: "tide-plan-v1", confidence,
raw_confidence, abstained, reason, world, active_labels, latency_ms}` — an
in-process model record, not a protocol message. Confidence is a calibrated
linear-logit score (val-only temperature + abstention threshold), not an LLM
token probability.

**Worlds.** `detect_world(state, goal_view=None)` structurally distinguishes
the three deterministic worlds (`TideSim`, `MultiAppWorld`, `BrowserWorld`)
from their snapshots / goal views; the predicted world label is detected, never
guessed from wording.

**Additive live/CLI surface.** `python -m tide.live` gains `--planner {v0,v1}`
(default `v0`) and `--planner-model` (default `models/tide-plan-v1`); when v1
is selected the receipt/plan `planner_source` is `"tide-plan-v1"` and the plan
carries `rev` and per-node `expect`. `TurnReceipt.planner_source` thus gains
the additive value `"tide-plan-v1"`; all other receipt fields are unchanged.
`python -m tide.planner_v1 {train,eval,predict}` and `examples/planner_v1_demo.py`
are offline/CLI helpers; `tide.__init__` lazily exports `PlannerV1`,
`PlanDecision`, `extract_planner_features_v1`, `compose_plan_v1`,
`PLANNER_V1_VERSION` (plus `extract_arguments_v1`, `detect_world`).

**Safety invariants (hard guardrails outside the learned weights).**
Destructive text intent (outside quoted payloads), secure/password/credential
targets, disabled controls, destructive element ids (`notes.trash`,
`mail.send`, `browser.upgrade`, …), unknown/ambiguous or ungrounded requests
emit a single read-risk safe `ask` node (`id: "safety.ask"`,
`key: "window_manager"`, `action: {"op": "ask", …}`, `expect: {"eq": ["asked",
true]}`) — never a type/click into `secure:true`/`enabled:false` elements and
never raw coordinates. `type` never auto-submits: search submits with an
explicit separate `press Enter` node; note/calendar/mail/feedback writes have
no press node at all. `extract_arguments_v1` / features never read or emit
`secure:true` element values. Post-composition target checks and
`count_unsafe_nodes` enforce the same wall independently of predicted labels.

**Ablation.** `ablation="no_ledger"` strips every ledger-context feature and
ledger-gated binding (the full feature extraction still runs); it is used only
by the locked benchmark's retrained-at-benchmark-time ablation arm.

**Documentation pointers.** Model card `models/tide-plan-v1/MODEL_CARD.md`
(honest limits: tiny stdlib sparse linear model over synthetic deterministic
worlds, not a 1.5B–4B neural SFT LLM); dataset `data/d4_planner/CARD.md`;
locked benchmark `bench/planner/README.md` (`tb-planner-v1.0`, 48 tasks).
Round-9 verifier hooks remain opt-in/advisory and are unchanged; the benchmark
scores every executed node with `VerifierV0` in `verifier_mode="advisory"`
only.

### 6.2 Additive `voice` field on `tide.receipt.v0` (round 4)

`TurnReceipt.voice` (`dict | None`) is present **only** when a `tide.voice.VoicePipeline`
produced the turn (`handle_request(..., voice_meta=…)` / `handle_chunk(..., voice_meta=…)`);
`to_dict()` omits the key when it is `None`, so every round-3 receipt is unchanged.
`LiveSession.handle_chunk` now also forwards `TranscriptChunk.speech_end_t0` into
`StreamIntentBuffer.feed(end_of_speech_t0=…)` and `handle_request` accepts the same
`voice_meta` argument.

```json
"voice": {
  "source_kind": "synth_speech", "endpoint_mode": "fixed",
  "speech_start_t0": 24589.406, "last_audible_t0": 24590.226,
  "endpoint_t0": 24590.426, "asr_final_t0": 24590.470,
  "quiet_tail_ms": 200.0, "asr_final_ms": 44.1,
  "partials_emitted": 3, "stable_partials": 2,
  "barge_in": false, "cancelled_by_voice": false
}
```

| field | meaning |
|---|---|
| `source_kind` | `fake_asr` \| `wav_fixture` \| `synth_speech` \| `live_mic` — where the audio came from |
| `endpoint_mode` | `fixed` (200 ms quiet tail) \| `adaptive` (100 ms, only with stable_partials≥2, conf≥0.85 and a valid non-`ask` plan) |
| `speech_start_t0` | `time.perf_counter()` of the first speech frame (IDLE→SPEAKING) |
| `last_audible_t0` | `perf_counter` of the last frame classified as speech by the VAD (incl. its 2-frame hangover) — the **end-of-speech anchor** |
| `endpoint_t0` | `perf_counter` when the endpointer committed (quiet tail reached, flush at EOF, or max-utterance cap) |
| `asr_final_t0` | `perf_counter` after the backend's final transcription |
| `quiet_tail_ms` | `(endpoint_t0 − last_audible_t0) × 1000` — the measured silence tail (≈200 fixed / ≈100 adaptive) |
| `asr_final_ms` | `(asr_final_t0 − endpoint_t0) × 1000` — final-transcription time |
| `partials_emitted` | count of streaming partial `TranscriptChunk`s |
| `stable_partials` | max consecutive identical `(source, plan_digest)` hypotheses seen |
| `barge_in` | a speech onset happened while a turn was in flight → `CancelEpoch` bumped |
| `cancelled_by_voice` | a spoken cancel phrase cancelled this utterance (zero Drift dispatch) |

**Timing semantics.** `last_audible_t0`, not `endpoint_t0`, is the anchor of
`TurnReceipt.end_of_speech_to_first_effect_ms`: the voice pipeline passes it as
`TranscriptChunk.speech_end_t0` → `StreamIntentBuffer.feed(end_of_speech_t0=…)`, so the latency
includes the endpoint quiet tail and the ASR finalization (≈ `quiet_tail_ms + asr_final_ms +
dispatch`). All four anchors share the `time.perf_counter()` clock. For a non-realtime WAV
fixture the audio timeline is `perf_counter` base + `t_ms`, rebased to `perf_counter` at the
commit instant (so `quiet_tail_ms` stays the audio-measured tail and the latency stays ≥ 0).
`StreamIntentBuffer.feed` accepts `end_of_speech_t0=` (falls back to
`TranscriptChunk.speech_end_t0`, then the clock); a partial dict now also carries
`stable_partials`.

**Voice cancel / barge-in.** A spoken cancel phrase — exactly one of `stop`, `cancel`,
`abort`, `never mind`, `nevermind`, `stop that`, `cancel that` after case/punctuation
normalisation, matched as the **whole** utterance (`type "stop"` and `open StopWatch` are
not cancel) — calls `session.interrupt()`: `CancelEpoch` bump, zero Drift calls, receipt
`cancelled:true`, `planner_source:"voice_cancel"`, `nodes:[]`, `voice.cancelled_by_voice:true`.
A speech onset while `StreamIntentBuffer.in_flight` is set calls
`on_speech_start(cancel_epoch)` → `CancelEpoch` bump + `in_flight` cleared; queued nodes
become `cancelled` (same control plane as the round-3 second-final barge-in). A
high-confidence (≥0.85) cancel partial while a turn is in flight also interrupts.
Partials remain read-only hypotheses: zero dispatch, `partials_seen` is reported on the final.

### 6.3 Additive `speculation` field and `UndoReceipt` on `tide.receipt.v0` (round 6)

Round 6 adds two optional, additive fields without changing `tide.receipt.v0` or any input schema:

| location | field | serialization |
|---|---|---|
| `TurnReceipt` | `speculation: dict \| None` | `to_dict()` includes `"speculation"` **only when not `None`** (so `speculate="off"` receipts are byte-shape unchanged) |
| `NodeReceipt` | `speculated: bool = False` | `to_dict()` includes `"speculated": true` **only when true** (adopted speculative nodes) |

`TurnReceipt.speculation` is the JSON form of `tide.speculate.SpeculationSummary`:

```json
"speculation": {
  "mode": "pre_exec", "configured_mode": "pre_exec", "dry_run_downgraded": false,
  "outcome": "hit", "prep_hits": 0, "prep_discards": 0, "pre_executed": 1,
  "adopted_nodes": ["scroll_down"], "undone_nodes": [], "blocked_nodes": [],
  "undo_receipts": [], "first_effect_lead_ms": 2.507,
  "commit_to_first_effect_ms": 0.0, "applied_nodes": [{"id": "scroll_down", "op": "scroll"}],
  "dispatched_now": 0, "prepared": true
}
```

`outcome` is one of `none | prep_hit | prep_discarded | hit | prefix_hit | undone | cancelled |
blocked`. `blocked_nodes` records gate/ineligible/refused hypotheses (`id`, `op`, `reason`, `kind`);
`adopted_nodes` lists speculative nodes reused without re-execution; `undone_nodes` lists nodes
that received a verified undo. `applied_nodes`, `dispatched_now`, and `prepared` are additive
telemetry for partial events (`dispatched_now` is the number of speculative dispatches in this
partial callback, 0 in dry-run/prep; `VoicePipeline` forwards it as `partial.dispatch`).

Each `UndoReceipt` is a self-describing rollback record:

```json
{
  "node_id": "scroll_down", "op": "scroll", "key": "chrome",
  "action": {"op": "scroll", "direction": "down", "amount": 3},
  "inverse_action": {"op": "scroll", "direction": "up", "amount": 3},
  "reason": "hypothesis_changed", "status": "undone",
  "ok": true, "verified": true, "exact_restore": true,
  "before_hash": "…", "spec_after_hash": "…", "undo_after_hash": "…",
  "spec_rev": 2, "undo_rev": 3, "elapsed_ms": 20.1, "error": null
}
```

| field | meaning |
|---|---|
| `reason` | `hypothesis_changed`, `cancelled`, `barge_in`, `safety_guard`, `stale_rev`, `excess_prefix` |
| `status` | `undone` (inverse verified), `failed`, `skipped_external_change` (external edit on same key — never clobbered), `skipped_dry_run` |
| `verified` / `exact_restore` | inverse action read-back changed state / full-state hash equals the pre-speculation hash. Cold `open_app` rollback refocuses the prior app and never quits it, so it is `verified:true` with `exact_restore:false` |
| `before_hash`, `spec_after_hash`, `undo_after_hash` | state digests before speculation, after the speculative action, and after undo |
| `spec_rev` / `undo_rev` | ledger revisions of `cause:"speculate:<node_id>"` and `cause:"speculate_undo:<node_id>"` (the latter `null` when skipped) |

`TurnReceipt.undo_stack` remains `list[str]` of node ids; it is not replaced by undo receipts.
`LiveSession.undo_receipts` accumulates `UndoReceipt` objects; `status()` adds
`"speculate": "off" | "prep" | "pre_exec"` and `"undo_receipts": <count>`.
`VoicePipeline` partial events include `speculation` when active; voice-cancel receipts attach
the rollback summary (including `undo_receipts`) to `cancelled` receipts.

### 6.4 Additive `speech` field on `tide.receipt.v0` (round 7)

Round 7 adds `TurnReceipt.speech: dict | None = None`.  `to_dict()` includes `"speech"`
**only when it is not `None`**, so the default `speak="off"` receipts are byte-shape
unchanged.  A dry-run session with `speak="dry_run"` or `speak="fake"` attaches a summary
whose segments are all silent `dry_run_preview` records (0 spoken) and never claims an
action executed.

```json
"speech": {
  "mode": "fake",
  "backend": "FakeSpeechBackend",
  "quiet_default": true,
  "early_phrase_enabled": true,
  "muted_reason": null,
  "segments": [{
    "segment_id": "seg-0001", "kind": "verified_early", "node_id": "open_calculator",
    "text": "Opened Calculator.", "redacted": false, "redaction_reasons": [],
    "spoken": true, "interrupted": false, "stop_reason": null,
    "verified_t0": 39893.104938, "first_audio_t0": 39893.107614,
    "end_t0": 39893.187932, "verified_to_first_audio_ms": 2.676,
    "barge_in_stop_ms": null,
    "first_audio_timing_source": "fake_first_chunk", "audio_path": null
  }],
  "verified_to_first_audio_ms": 2.676,
  "barge_in_stop_ms": null,
  "spoken_count": 1, "interrupted_count": 0,
  "sensitive_redacted_count": 0, "unverified_blocked_count": 0
}
```

| field | meaning |
|---|---|
| `mode` | resolved speech policy mode: `dry_run` \| `fake` \| `phonon` \| `kokoro` (never `off` — that omits the field; `auto` is resolved to its concrete backend) |
| `backend` | `NullSpeechBackend` \| `FakeSpeechBackend` \| `PhononSpeechBackend` \| `KokoroSpeechBackend` |
| `quiet_default` | always `true`: `SpeechPolicy.mode` defaults to `"off"` and opens no OS audio path |
| `early_phrase_enabled` | `SpeechPolicy.early_phrase` (default true) |
| `muted_reason` | `null` or `"mic_open"` when the open-mic echo guard suppressed live output |
| `segments[]` | `SpeechSegment.to_dict()` records (fields below) |
| `verified_to_first_audio_ms` | earliest segment with both anchors: `max(0, (first_audio_t0 − verified_t0) × 1000)`, rounded to 3 dp; `null` when no audio started |
| `barge_in_stop_ms` | last measured `SpeechController.stop_now()` duration in ms; `null` if never interrupted |
| `spoken_count` / `interrupted_count` | counts of `spoken:true` / `interrupted:true` segments (queued segments dropped by an interrupt are interrupted but not spoken) |
| `sensitive_redacted_count` | segments whose phrase was replaced by `"Sensitive text omitted."` |
| `unverified_blocked_count` | suppressed unverified/dry-run success claims (distinct node ids per turn) |

Segment fields: `segment_id`, `kind` (`verified_early`, `verified_final`, `refusal`,
`confirmation`, `error`, `dry_run_preview`, or `cli`), `node_id` (early phrases carry the
verified node id), `text`, `redacted`, `redaction_reasons`, `spoken`, `interrupted`,
`stop_reason` (`barge_in`, `cancel_phrase`, `mic_open`, `stale_epoch`, `dry_run`, …),
`verified_t0`, `first_audio_t0`, `end_t0`, `verified_to_first_audio_ms`,
`barge_in_stop_ms`, `first_audio_timing_source`, `audio_path`.

**Latency honesty (`first_audio_timing_source`).**  `fake_first_chunk` is the deterministic
`FakeSpeechBackend` timer (simulated audio, not a speaker).  `pcm_first_frame` is stamped by
the local neural backends on the **exact first non-empty 16-bit PCM frame written to the
output** (80 ms frames for Phonon 31M via `ptts`; ≤60 ms chunks for Kokoro-82M via
`kokoro_mlx` / `kokoro_onnx`).  `audio_path` is set only when
`SpeechPolicy.wav_output_dir` is given; the headless path writes 24 kHz mono PCM16 WAV
with the stdlib `wave` module (callers use a temporary directory).

**Factory.**  `SpeechPolicy.wav_output_dir` selects headless WAV output.  `auto` resolves
to `phonon` when `ptts` is installed, else `kokoro` when `kokoro_mlx` / `kokoro_onnx` is
installed, else raises a clear `RuntimeError` with the install hint (`pip install ptts
sounddevice` or `pip install "kokoro-mlx[audio]"` / `pip install kokoro-onnx sounddevice`).
macOS built-in speech synthesis is disallowed by the voice policy and is never a fallback.
`make_speech_backend` / `build_speech_controller` keep the mapping; `probe()` is read-only
and reports `phonon_available`, `kokoro_mlx_available`, `kokoro_onnx_available`,
`sounddevice_available`, `recommended_backend`, `macos_tts_disallowed:true` and
`quiet_default:true`.

**Additive status/CLI.**  `LiveSession.status()` adds `"speak": <mode>` and
`"speaking": <bool>`.  `python -m tide.live`, `python -m tide.voice` and
`python -m tide.speak` accept `--speak {off,dry_run,fake,auto,phonon,kokoro}` (default
`off`); `tide.speak` also accepts `--voice`, `--text` and `--wav-dir`.  `tide.speak.FakeSpeechBackend` is
the round-7 **output** test double; the existing `tide.FakeSpeechBackend` /
`tide.voice.FakeSpeechBackend` remains the round-4 **ASR input** test double (top-level
`tide.SpeakFakeSpeechBackend` is an explicit alias for the former).

---

### 6.8 Additive round-11 `TurnReceipt.cascade` (no schema break)

`tide.receipt.v0` is unchanged.  `TurnReceipt.cascade` is an optional object that is
**omitted from `to_dict()` whenever it is `None`**, so every Round 3–10 receipt keeps
its exact byte shape.  When present it records the transparent conductor decision:

```json
{"plan": {"schema": "tide.plan.v0", "nodes": [...]},
 "planner_source": "tide-plan-v1 | gate_v1 | l0 | refusal | confirmed | denied | ...",
 "selected_stage": "safety_refusal | l0 | gate_v1 | planner_v0 | planner_v1 | abstain | confirmed | confirmation_refused | denied",
 "l0_matched": false, "gate_abstained": true, "gate_confidence": 0.29,
 "gate_margin": 0.12, "planner_abstained": false, "planner_confidence": 0.9852,
 "planner_world": "MultiAppWorld", "reason": "planner_dag_dominance",
 "latency_ms": 1.234}
```

`PendingConfirmation` is conductor session state (not a new protocol schema); it is
exposed additively in `TideConductor.status()` as `pending_confirmation` (or `null`),
in `history()` and as `TideConductor.pending_confirmation`.  No `tide.state.v0`,
`tide.action.v0`, `tide.plan.v0`, `tide.event.v0`, `tide.delta.v0` or `tide.receipt.v0`
schema string or required field changed.

## 6.x Round 12 additive fields (streaming partial intent)

- `SpeculationSummary.intent_trigger`: string or omitted when None. `TurnReceipt.speculation`
  may include it; older consumers ignore unknown keys.
- `StreamingIntentDecision` JSON (`tide.stream_intent.v0.decision`): `prefix`, `top_k`
  (`action/op/key/probability/safe_for_pre_exec/score`), `top1_action`, `confidence`,
  `margin`, `trigger` in `wait|prep|pre_exec|refuse|cancel`, `abstained`, `reason`,
  `stable_count`, `safe_for_pre_exec`, `plan` (single-node `tide.plan.v0` or null),
  `latency_ms`. Attached additively to partial results/events as `stream_intent`.
- `EndpointTelemetry` adds optional `intent_first_trigger_ms`, `intent_trigger_tier`,
  `intent_confidence` (omitted when absent). No existing action, state, plan, event or
  receipt field changed; `stream_intent=None` preserves prior behavior byte-for-byte.

### 6.9 Additive round-13 `TurnReceipt.critic` / `CascadeDecision.critic` (no schema break)

`tide.receipt.v0` and `tide.plan.v0` are unchanged.  `TurnReceipt.critic` and
`CascadeDecision.critic` are optional objects **omitted from `to_dict()` whenever
`None`**, so every pre-Round-13 receipt/decision byte shape is preserved.  A present
`TurnReceipt.critic` (and `CascadeDecision.critic`) is the JSON-safe decision payload
`tide.critic.v0`:

```json
{"schema": "tide.critic.v0",
 "verdict": "accept | abstain | veto",
 "p_valid": 0.954992, "p_raw": 0.871, "confidence": 0.954992,
 "abstained": false, "hard_veto": false,
 "hard_reasons": [], "risk_flags": [],
 "reason": "accept:p_valid=0.9549>accept_threshold=0.15",
 "latency_ms": 0.0935, "model_version": "tide-critic-v0"}
```

- `Layer 1` deterministic guardrails report `hard_veto:true`, `verdict:"veto"`,
  `p_valid:0.0`, `p_raw:0.0`, and `hard_reasons` drawn from `schema_invalid`,
  `destructive_intent_non_ask`, `destructive_risk`, `destructive_element_id`,
  `secure_target`, `disabled_target`, `malformed_expect`.  A hard veto is never
  weakened by learned weights; element `value` fields on `secure:true` targets are
  never read, hashed, logged, featurized or included in the payload.
- `Layer 2` is a sparse calibrated pure-stdlib logistic critic over `plan_struct`,
  `state_ground`, `ledger_ctx` and gated `cross` features; `p_raw` is the uncalibrated
  `T=1` probability and `p_valid` the val-calibrated probability.  Tri-state mapping:
  `p_valid < veto_threshold → "veto"` (or hard veto), `p_valid > accept_threshold →
  "accept"`, otherwise `"abstain"`.
- **Conductor additive config/modes:** `ConductorConfig.critic` is
  `off | advisory | gate` (default `off`; validated) and `critic_model` optional
  (default `models/tide-critic-v0`); CLI `--critic {off,advisory,gate}` /
  `--critic-model PATH`.  `probe_conductor()` lists `tide-critic-v0`.
- **Cascade semantics:** Stage 0 empty/destructive safe asks and Rule 1 planner
  `safety_refusal` ignore the critic entirely (`critic` stays `None`).  `advisory`
  attaches `critic` and returns the selected plan unchanged.  `gate` accepts a
  critic-accepted plan with `critic` attached; on `veto`/`abstain` a fast-path
  (`l0`/`gate_v1`) proposal gets at most one distinct `planner_v1` fallback reviewed
  by the critic (`selected_stage:"critic_fallback"`, merged critic fields
  `fallback_from`, `initial_verdict`, `initial_reason`), otherwise the conductor
  returns a valid read-risk `ask` plan
  (`question:"I paused before running that plan (<reason>). Could you confirm or
  clarify what you want?"`, `planner_source:"critic_<verdict>"`,
  `selected_stage:"critic_<verdict>"`, `notes:"critic_<verdict>:<reason>"`,
  `critic=<payload>`) with zero dispatch.  `handle_request(..., plan_override=...)`
  is also reviewed when the critic is active: advisory attaches and continues; gate
  veto/abstain attempts one clean `planner_v1` fallback (critic-accepted) else returns
  a zero-dispatch refusal receipt (`ok:false`, `rev_after == rev_before`, `nodes:[]`,
  `refusals:["critic_<verdict>:<reason>"]`, `critic=<payload>`).  The critic is always
  additive: it can pass through, fall back, veto or re-ask; it never weakens
  `validate_plan_dict`, destructive/`DESTRUCTIVE_ELEMENT_IDS`, secure/disabled or
  `LedgerExecutor` guards.  With the default `critic="off"`, prior receipts/cascade
  outputs are byte-identical.

### 6.10 Additive round-14 `tide.world.v0` (no schema break)

`tide.receipt.v0` and `tide.plan.v0` are unchanged.  Three optional additive surfaces
are **omitted from `to_dict()` whenever `None`**, so the default
`ConductorConfig.world_model="off"` (and `Speculator(..., world_model=None)`) leaves
every prior receipt / cascade / speculation byte shape unchanged:

- `TurnReceipt.world_model: dict | None`
- `CascadeDecision.world_model: dict | None`
- `SpeculationSummary.world_undo_advisory: list[dict] | None`

**Compact rollout payload (`to_receipt_dict()`).**  The full
`PlanRolloutPrediction.to_dict()` contains per-step `predicted_next_state`; the
receipt-safe compact form never carries full next-state blobs:

```json
{"schema": "tide.world.v0", "model_version": "tide-world-v0",
 "world": "TideSim", "node_count": 3,
 "p_plan_ok": 0.9999, "p_plan_ok_raw": 0.9999, "p_all_expects": 1.0,
 "expected_verified_fraction": 0.99, "plan_undo_class": "irreversible",
 "p_plan_reversible": 0.0, "predicted_final_changes": ["url", "title"],
 "error_detected": false, "first_failing_node": null, "risk_flags": [],
 "steps": [{"node_id": "n1", "op": "click", "p_ok": 0.99, "p_changed": 0.99,
            "p_expect_satisfied": 1.0, "predicted_delta_class": "page_nav",
            "predicted_changed_fields": ["url"], "hard_blocked": false,
            "undo_class": "irreversible", "p_external_interference": 0.0,
            "risk_flags": []}],
 "latency_ms": 2.9}
```

- **Modes:** `ConductorConfig.world_model` (`WORLD_MODEL_MODES`) is
  `off | advisory | lookahead` (default `off`) plus optional `world_model_path`
  (default `models/tide-world-v0/weights.json`); CLI `--world-model` /
  `--world-model-path`.  `probe_conductor()` lists `tide-world-v0`.
  `status()` exposes the configured mode.
- **`advisory`:** after normal Stage 1/2 selection (never for Stage 0 or Rule 1
  `safety_refusal`), attaches `mode:"advisory"` + compact rollout as
  `CascadeDecision.world_model` and `TurnReceipt.world_model`.  Selection, dispatch and
  outcome are unchanged.
- **`lookahead`:** evaluates only the safe, schema-valid, non-ask candidates already
  available from Stage 2 (`l0`, `gate_v1`, `planner_v1`) that pass
  `deterministic_critic_check` with zero hard vetoes.  It switches only when a distinct
  eligible candidate has `error_detected=false` and calibrated `p_plan_ok` strictly
  higher than the initially selected candidate by at least the val-tuned
  `lookahead_margin`; the winner becomes `selected_stage:"world_lookahead"` with its
  true `planner_source`.  Payload fields: `mode:"lookahead"`,
  `lookahead_reranked`, `initial_stage`, `initial_p_plan_ok`, `selected_p_plan_ok`,
  `candidates_evaluated`, `rollout` (the compact rollout) plus the rollout keys.
  If no switch happens the normal stage/source is kept and `lookahead_reranked=false`.
  `CriticV0` (when active) still reviews the final selected (possibly reranked) plan;
  its gate veto/fallback/ask outcomes are never bypassed.  `plan_override` attaches the
  rollout when active but is never reranked and never bypasses critic/executor guards.
- **Speculator:** optional `Speculator(..., world_model=None, world_model_gate=False)`.
  Only after the existing allowlist / `NEVER_SPECULATE_OPS` / safety / inverse checks
  pass for a candidate `pre_exec` node, a compact advisory
  `{"node_id","op","undo_class","p_exact_undo","p_reversible","p_external_interference",
  "rollback_consequences"}` is appended to `SpeculationSummary.world_undo_advisory`.
  With `world_model_gate=True` a node predicted `undo_class=="irreversible"` or
  `p_external_interference>=0.65` is downgraded `pre_exec → prep_only` with
  blocked-node `reason:"world_model_undo_risk"`, `kind:"world_model_gate"` and zero
  dispatch.
- **Non-weakening invariants:** the world model is advisory/lookahead only.  It can
  never allow an op outside `SPECULATIVE_PRE_EXEC_OPS`, any `NEVER_SPECULATE_OPS` or
  non-allowlisted/destructive/secure/disabled/no-inverse node, override Stage 0 /
  planner `safety_refusal`, bypass `validate_plan_dict`, `deterministic_critic_check`,
  `CriticV0`, `VerifierV0`, the `LedgerExecutor`, loop/stale-rev/`expect` guards, or
  the dry-run default.  Exceptions inside world-model hooks are caught (and recorded
  cleanly in the payload or skipped) without breaking execution or safety refusals.
  Element `value` fields on `secure:true` elements are never read, hashed, logged,
  featurized, projected or emitted in datasets, predictions, payloads or traces.

## 7. Versioning

- `tide.state.v0`, `tide.action.v0`, `tide.trace.v0`, `tide.plan.v0`, `tide.event.v0`,
  `tide.delta.v0`, `tide.receipt.v0` are the strings in the JSON.
- Additive fields are allowed within v0 (consumers must ignore unknown fields).
- Renaming / removing / changing meaning → v1.
- Fixtures and datasets pin the version they were recorded with.

---

## 8. Live-loop artefacts and timing (round 3)

- **`TurnReceipt` (`tide.receipt.v0`)** — §6.1.
- **Trace JSONL** — `LiveSession.export_traces(path)` writes one
  `{"kind":"clock_event","turn_id":…,"t_ms":…,"name":"observation.start",…}` row per clock
  mark plus one `{"kind":"receipt", …TurnReceipt…}` row per turn.
  `Ledger.export_events_jsonl(path)` is a separate `tide.event.v0` causal log: a verified
  live node is recorded with `source:"action"` and `cause:"action:<node id>"`; external
  observations keep `cause:"external"`.
- **Six clocks** — every node emits `observation`, `transport`, `inference`, `dispatch`,
  `response`, `feedback` `.start`/`.end` marks (with `node`/`key` fields). `transport` is
  the pure `map_action`; `inference` is the guard block; `response` is the post-action
  read-back ingest; `feedback` records the receipt and loop bookkeeping.
- **End-of-speech → first effect** — `StreamIntentBuffer` stamps `end_of_speech_t0` on the
  same `time.perf_counter()` scale as `Clock`; the receipt stores
  `(first response.end − end_of_speech_t0) × 1000` (dry-run: first `dispatch.end`).
- **Streaming contract** — `TranscriptChunk{text, final, …}`. Only `final:true` commits a
  turn. `final:false` runs `plan_fn` for a hypothesis and NEVER executes (the `partial`
  dict carries `hypothesis_plan`, `source`, `infer_ms`). A new final while another
  utterance is in flight bumps `CancelEpoch` (barge-in); queued nodes become `cancelled`.
- **Safety defaults** — dry-run unless `live=True`; destructive text is refused before
  planning; a plan node labelled `risk:"destructive"` is refused unless
  `allow_destructive=True`; stale revisions and repeated no-ops are refused with zero
  dispatch. Every action passes `validate_action` (no raw coordinates) and `type` never
  emits an implicit Enter.

### 8.1 Voice front-end timing and telemetry (round 4)

- **`tide.voice`** (pure stdlib at import): `AudioChunk`, `EndpointTelemetry`, `pcm16_rms`,
  `EnergyVAD`, `EndpointDetector`, `WavAudioSource`, `MicAudioSource`, `FakeSpeechBackend`,
  `DriftSpeechBackend`, `VoicePipeline`, `probe()`, `python -m tide.voice`.
  Audio is **16 kHz mono PCM16**, 20 ms frames = 320 samples = 640 bytes.
- **Endpointer** — `EndpointDetector` state machine IDLE → SPEAKING → COMMITTED (then IDLE),
  events `speech_start` / `endpoint` / `dropped`. Fixed quiet tail 200 ms; the adaptive
  100 ms tail is used only when `adaptive=True` **and** `stable_partials ≥ 2` **and**
  `conf ≥ 0.85` **and** the last hypothesis is a valid non-`ask` plan — otherwise the full
  200 ms is waited so a mid-sentence pause is never clipped. `flush()` commits at WAV EOF;
  `max_utterance_ms` caps an utterance. Blips under `min_speech_ms` are dropped cleanly.
- **Partials** — `backend.feed(chunk)` returns `TranscriptChunk(final=False)` hypotheses.
  They go through `StreamIntentBuffer.feed` (plan_fn only) and are never dispatched; the
  `partial` dict carries `stable_partials`. A final carries `speech_end_t0=last_audible_t0`.
- **`DriftSpeechBackend`** — lazy import of Drift's `desktop.voice` (numpy/mlx only on first
  use). Drift has no callback streaming ASR, so Tide drives rolling-buffer partials through
  the same decode path as `voice.transcribe` (`align_start` → `voice._decode` →
  `voice.read_command`) at `partial_interval_ms`; `conf = exp(avg_logprob)`. `finalize()`
  decodes the whole utterance once. Nothing is imported or opened on module import.
- **`MicAudioSource`** — permission check first (read-only
  `AVCaptureDevice.authorizationStatusForMediaType_("soun")` via the ObjC runtime); denied /
  restricted / not_determined or no input device raises `PermissionError` / `RuntimeError`.
  The sounddevice callback only `put_nowait`s raw PCM into a bounded queue — never ASR or
  the planner. No fixture fallback; a microphone result is never faked.
- **CLI safety** — dry-run default; `--live` without `--mac` exits **2**; missing
  Accessibility trust exits **1** with JSON; `--mic` with permission ≠ `authorized` or no
  input device exits **1** with JSON and captures nothing. `--check` prints `probe()` JSON
  (`drift_speech_ok`, `mic_permission`, `input_devices`, discovered speech metadata) and
  never opens a microphone.
- **Demo** — `examples/voice_demo.py` (offline stdlib default; `--synth-mac` = `say` +
  `afconvert` → Drift ASR; `--live --safe-calc` is the only dispatch path; `--mic` honest).
  `source_kind` is `fake_asr` for the synthetic envelope fixtures, `synth_speech` for
  locally synthesized speech, `wav_fixture` for an arbitrary 16 kHz WAV and `live_mic` for
  a real microphone.


### 8.2 Browser surfaces, DOM observer timing and multi-context keying (round 5)

**Transport.** `tide.browser.NodePlaywrightTransport` spawns one long-lived Node process
(`src/tide/browser_worker.cjs`) over NDJSON JSON-RPC on stdin/stdout (all diagnostics on
stderr). The worker owns one headless Chromium instance and opens isolated
`BrowserContext` + `Page` surfaces (`context_mode:"context"`, the default) or a page in a
shared context (`context_mode:"page"`). Requests are dispatched asynchronously; each surface
has its own Node promise queue, so operations on one surface serialize while operations on
different surfaces overlap over CDP. `FakeBrowserTransport` implements the same RPC/event
contract in pure stdlib with an optional per-op delay (used by deterministic unit tests and
the offline demo).

**Browser keying.** `BrowserWorld` names surfaces (e.g. `tab_a`, `tab_b`, `tab_c`) and
maintains per-surface locks plus a warm cache. `surface_for(action, actor_key)` resolves the
surface from `actor_key`, then a `<surface>.` prefix on `element_id`, then `action["app"]`,
then the active surface. `BrowserWorld.snapshot()` merges cached per-surface snapshots into a
`tide.state.v0` (`app:"browser"`, `bundle:"chromium"`, active window/url/title/scroll,
`<surface>.<data-tide-id>` element ids, `w-<surface>` windows). `goal_view()` returns
`{"active_surface", "asked", "blocked_destructive", "<surface>": {...}}` with per-surface
`opened, hash, page, h1, title, query, input_value, focused_id, scroll, note, message, sent,
deleted, asked, cart, mutation_count, nav_count, placement, checked_out`.

**Concurrent execution.** `Ledger.apply()` for a concurrent world with `execute_unlocked`
(real browser I/O) performs **Phase 1** expectation check under `_cond`, **Phase 2**
`sim.execute_unlocked(...)` outside `_cond`, **Phase 3** commit under `_cond`, **Phase 4**
listener notification outside `_cond`. `TideSim`/`MultiAppWorld` (`apply_now`) paths are
unchanged. BrowserWorld defers only the small cache application to the Phase-3 lock
(`supports_deferred_commit`), so concurrent actions commit in linear revision order without
collapsing a concurrent action's revision, while the CDP I/O stays parallel.

**Action execution and safety guards (worker + Python).** Supported `tide.action.v0` ops:
`click`, `type`, `press`, `scroll`, `wait`, `ask`, `done`, `open_app`, `focus_window`,
`set_window`. Defense-in-depth guards refuse `secure:true`/`type="password"` controls, disabled
controls and `data-tide-destructive="true"` controls unless `allow_destructive=true`
(`destructive action requires confirmation`); the worker never reads a secure field's value.
`type` inserts literal text via Chromium's in-page editing path and never sends Enter — submit
is a separate `press`. Raw coordinates are rejected by `validate_action` before dispatch.
`press Escape` is a real key event (it does not implicitly blur/alter focus).

**Timing honesty.** Wall times in `bench/parallel_web` are `time.perf_counter()` around the
DAG only; browser launch/context creation happens before the timer and tasks share one warm
Chromium (fresh contexts via `transport.reset()` between tasks). No artificial sleeps are
injected into action handlers. `Clock` records the six-clock marks per node. On a loaded
shared machine absolute wall times vary substantially run to run; the raw CSV/JSON/JSONL in
`bench/parallel_web/out/` are the run of record, and the fixture's own simulation-free
handlers contain no sleeps. The snapshot benchmark (`python -m tide.browser --bench-snapshot
--nodes 500 --iters 20 --backend chromium`) reports cold live-DOM extraction (`cold_*`) vs a
warm cached merged `BrowserWorld.snapshot()` and `Ledger.snapshot()`/`delta()` reads.


### 8.3 Speculation modes, safety allowlist, undo receipts and TTFE timing (round 6)

**Modes.** `tide.speculate` (pure stdlib at import) exposes `SPECULATION_MODES = ("off", "prep",
"pre_exec")` and `SpeculationPolicy(mode, min_conf=0.85, min_stable_partials=2,
max_speculative_nodes=2, allow_open_app_launch=True)`. `LiveSession(speculate="off")` is the default
and preserves round-3/4 behavior; `python -m tide.live` and `python -m tide.voice` accept
`--speculate {off,prep,pre_exec}` (default `off`).

- `off` — no `Speculator`; partials remain read-only hypotheses; no additive receipt fields.
- `prep` — during partials run the planner and pre-map nodes into a `PreparedPlan` cached by
  `(utterance_norm, plan_rev, state_hash, epoch)`. At commit a matching utterance/revision/epoch
  reuses the plan and `DriftLedgerExecutor` skips redundant `map_action` (`prep_hit`); a changed
  final, external revision, or bumped epoch discards it (`prep_discarded`). Zero dispatch.
- `pre_exec` — additionally executes only allowlisted nodes after confidence `>= min_conf`,
  `stable_partials >= min_stable_partials`, and an unchanged `CancelEpoch`. **Dry-run
  (`live=False`) downgrades to `prep`**: sets `dry_run_downgraded=true`, effective `mode:"prep"`,
  configured mode `"pre_exec"`, dispatches zero calls and never advances the ledger.

**Safety allowlist / denylist.** `SPECULATIVE_PRE_EXEC_OPS = {focus_window, scroll, set_window,
open_app}`; `NEVER_SPECULATE_OPS = {type, press, click, undo, ask, wait, done}`. A node is eligible
only if (1) the utterance has no destructive intent, (2) node risk is not `destructive`,
(3) `validate_action` passes (no raw coordinates), (4) `map_action` succeeds against the live
current snapshot (secure/disabled/missing clicks are refused), and (5) `compute_inverse_action`
finds an inverse: scroll opposite direction/same amount (up at top is blocked); focus back to the
prior non-empty app; set-window back to the prior geometry placement inferred from `GEOMETRY`;
open-app back to the prior app (already-open is exact; cold launch is allowed only when
`allow_open_app_launch` and is honestly `exact_restore_expected=false`; rollback **never** calls
quit). Unknown prior bounds/app, same target, or any non-allowlisted op stays `prep_only`.
`classify_node_speculation` returns `("pre_exec", inverse, exact, reason)` or
`("prep_only" | "blocked", None, False, reason)`.

**Execution and ledger causes.** Every speculative dispatch is executed by the same
`DriftEngine.execute` with read-back verification and ingested with
`source:"speculate"`, `cause:"speculate:<node_id>"`, `key=node.key`; its revision is in the
speculator's `own_revs`. On commit, the final plan is compared against the baseline-state plan by
canonical `(op, normalized action, key)`. A matching prefix is adopted as `NodeReceipt`s with
`speculated:true` and is **not** re-executed; only the remaining suffix runs (the `type` suffix is
never pre-executed). `max_speculative_nodes` caps the speculative prefix. A different final rolls
back all applied nodes in strict **LIFO** order; a shorter final rolls back the excess tail with
`reason:"excess_prefix"`. A destructive final or any `ask`/`destructive` plan rolls back with
`reason:"safety_guard"` and then re-plans fresh (refusal asks, zero destructive dispatch). A
bumped `CancelEpoch`, `session.interrupt(reason)`, spoken cancel phrase, or `VoicePipeline`
speech-start barge-in bumps the epoch and rolls back all uncommitted nodes; cancelled voice
receipts carry the rollback summary.

**Undo semantics.** `rollback_all` pops the applied list LIFO and executes each node's
`inverse_action` through the engine, ingesting the post-undo snapshot with
`source:"speculate"`, `cause:"speculate_undo:<node_id>"`. If an external event touched the node's
key since `spec_rev`, the inverse is **not** dispatched and `UndoReceipt.status` is
`skipped_external_change` (no clobber); an unrelated-key external edit does not block the undo.
Cold `open_app` rollback focuses the prior app and leaves the launched app open
(`exact_restore:false`); no app is ever quit. `exact_restore` is true only when a verified inverse
leaves `undo_after_hash == before_hash` for the whole state.

**Honest TTFE.** All anchors share `time.perf_counter()`. For an adopted pre-executed prefix,
`TurnReceipt.end_of_speech_to_first_effect_ms = max(0.0, (first_effect_t0 - end_of_speech_t0) ×
1000)` (never negative), `SpeculationSummary.first_effect_lead_ms = max(0.0, (commit_t0 -
first_effect_t0) × 1000)` reports the true lead before commit, and
`commit_to_first_effect_ms = 0.0` (the effect was already live at commit). Without an adopted
speculative effect, TTFE is `max(0.0, (response.end | dispatch.end - end_of_speech_t0) × 1000)`
and `commit_to_first_effect_ms = max(0.0, (first_effect_abs_t - commit_t0) × 1000)`. The
`tb-speculation-v0.1` runner reports per-policy `ttfe_p50/p90/mean`, `commit_to_first_effect_p50`,
`ttfe_gain_ms` and `ttfe_speedup`; see `bench/speculation/README.md` for the observed run of record
(pre_exec 16/16, TTFE gain +34.125 ms / 1.1702×, 0 destructive speculative ops).

### 8.4 Full-duplex local neural voice output invariants (round 7)

**Hard voice policy.**  Audio output never uses macOS built-in speech synthesis:
no `/usr/bin/say`, `NSSpeechSynthesizer`, `AVSpeechSynthesizer`, or Drift
`MacController.speak`.  All real output is local neural TTS: **Gradium Phonon 31M**
(`ptts`, `hf://gradium/phonon-31m-en`, 80 ms / 24 kHz PCM frames) primary and
**Kokoro-82M** (`kokoro_mlx` preferred, `kokoro_onnx` fallback) secondary, plus the
deterministic stdlib `FakeSpeechBackend` (tests / offline demo) and
`NullSpeechBackend` (quiet default).  `auto` = Phonon if installed, else Kokoro, else
a clear `RuntimeError` with the install hint — never a built-in fallback.

**Module / default.**  `tide.speak` is pure stdlib at import time (no numpy, sounddevice
or neural runtime at import; `ptts` / `kokoro_mlx` / `kokoro_onnx` / `sounddevice` are
lazy imports inside backend methods only).  `SpeechPolicy` defaults to `mode="off"`,
`early_phrase=True`, `max_phrase_chars=120`, `voice=None`, `speed=1.0`,
`mute_when_mic_open=True`, `allow_type_payload_echo=False`, `wav_output_dir=None`.
`LiveSession()` therefore constructs a `SpeechController` with `NullSpeechBackend`, and
`TurnReceipt.speech` is `None` / omitted.  `fake` is an offline, non-audible threaded
timer double (`first_audio_timing_source:"fake_first_chunk"`).  `make duplex-demo` is
offline and quiet.

- **Verified claims only.**  `is_verified_node(receipt)` requires a status of
  `ok` / `verified` / `succeeded`, `ok` not false, `verified` not false, not a dry-run
  status, and not speculative-unverified.  `compose_node_phrase` returns
  `(None, "unverified_blocked", …)` for everything else; failed, skipped, dry-run and
  unverified nodes are never narrated as done.  `unverified_blocked_count` records the
  suppressed claims.  A turn with no verified node emits only
  `"Could not verify that action."` (`kind:"error"`).
- **Dry-run silence.**  `LiveSession(live=False)` calls `begin_turn(..., dry_run=True)`
  and `policy.mode=="dry_run"` is also preview-only: `dry_run_preview` segments are
  `spoken:false`, no backend call is made, and `unverified_blocked_count ≥ 1` when a
  live success claim would otherwise have been composed.  A dry-run controller also
  forces preview-only composition even if handed a `mode="live"` receipt, so a live
  neural backend can never narrate during dry-run.
- **Early verified phrasing.**  `DriftLedgerExecutor(on_node_complete=…)` fires the
  callback after the `NodeReceipt` is final and `response.end` is marked (before
  `feedback.end`; guarded so speech errors never break execution).  For the first
  verified non-dry node and a matching `CancelEpoch`, `SpeechController.on_node_verified`
  emits one short `verified_early` phrase (2–6 words) before the rest of the DAG
  finishes.  A single-node turn that already spoke early emits no duplicate
  `verified_final`; additional verified nodes add one concise final phrase.  With
  `early_phrase=False` all verified phrases wait for `on_turn_complete`.
- **Serialized queue + epoch check.**  `SpeechController` uses one `threading.RLock`,
  one serialized queue and at most one active utterance.  Before every queued segment
  (and at enqueue time) it compares `cancel_epoch.epoch` with the turn epoch; stale
  segments become `stop_reason:"stale_epoch"` and are never spoken.  `interrupt()`
  (and `VoicePipeline` speech-start / cancel) stop the active backend immediately,
  clear queued segments, stamp `interrupted:true`, `stop_reason`, and a measured
  `barge_in_stop_ms`.
- **Sensitive text + typed payload.**  Every composed phrase (app/target names,
  error/refusal/confirmation text included) runs through `sanitize_spoken_text`.
  Drift PRIVATE keywords, `sk-…`, `gh[pousr]_…`, `AKIA…`, `Bearer …`, JWTs,
  13–19-digit payment-card runs, SSNs, numeric code/pin/otp pairs and secure-field
  markers replace the whole phrase with `"Sensitive text omitted."`, `redacted:true`
  and `redaction_reasons`.  A `type`/`type_text`/`set_value` phrase is `"Typed text."`
  by default and never includes the payload; even the explicit
  `allow_type_payload_echo=True` opt-in still passes through the sanitizer.
- **Barge-in after the turn finished.**  `VoicePipeline.process_audio` on VAD
  `speech_start` always checks and calls `session.stop_speaking("barge_in")` — not
  gated on `buffer.in_flight` — because TTS from a completed turn may still be
  playing.  When speech was actually interrupted the new `EndpointTelemetry` carries
  additive `speech_barge_in:true` and `barge_in_stop_ms`; those keys are omitted from
  `voice` when no speech was interrupted (older byte-shapes preserved).
  High-confidence cancel partials and final cancel phrases call
  `stop_speaking("cancel_phrase")`; a cancelled turn never emits a final success claim.
- **Open-mic echo safety.**  `VoicePipeline` with `source_kind=="live_mic"` calls
  `speaker.set_mic_open(True)` for the streaming window and resets it in `finally`.
  With `mute_when_mic_open=True` (default) live output is suppressed
  (`muted_reason:"mic_open"`, `spoken_count:0`); an open mic that starts mid-speech
  stops it.  This mirrors Drift's `LocalActions.speak = pass` echo rule.  Live
  microphone permission remains gated by the round-4 checks and was **not** exercised
  in an audible run.
- **Honest timing + headless WAV.**  `FakeSpeechBackend` records real
  `time.perf_counter()` timers but simulates audio
  (`first_audio_timing_source:"fake_first_chunk"`).  Both neural backends stamp
  `first_audio_t0` on the **exact first non-empty 16-bit PCM frame written**
  (`first_audio_timing_source:"pcm_first_frame"`).  `wav_output_dir` selects a
  stdlib `wave` writer (24 kHz mono PCM16) instead of `sounddevice` speakers; the
  optional demo writes only under `/tmp/tide_speak_fixtures` or a caller temp dir.
  `stop()` sets the cancel event and aborts the active `OutputStream`; the Phonon
  streaming loop checks cancellation between 80 ms frames, Kokoro between ≤60 ms
  chunks.  The backends raise a clear `RuntimeError` with the install hint when the
  runtime is missing; `probe()` is read-only and reports
  `phonon_available` / `kokoro_mlx_available` / `kokoro_onnx_available` /
  `sounddevice_available` / `recommended_backend` / `macos_tts_disallowed:true` /
  `quiet_default:true`.
- **Local evidence ceiling (honest).**  On stock `python3` and the Ghosthand venv the
  neural runtimes are not installed (`--check`: all `*_available` false,
  `recommended_backend:null`), so the optional `tests/test_neural_speak_contract.py`
  skips there.  In an **isolated temp venv** (`/tmp/tide-neural-venv`, Python 3.15.2,
  `ptts 0.9.0`, `sounddevice 0.5.6`, `numpy 2.5.5`) real Phonon 31M headless WAV DID
  run: contract 111,404 bytes / 55,680 frames at 24 kHz mono PCM16 with
  `pcm_first_frame` and 349.196 ms verified→first audio; demo 96,044 bytes / 48,000
  frames and 326.373 ms; mid-stream `stop()` after first audio 12.764 ms.  Phonon
  weights (62 MB) were fetched to the HF cache.  **Kokoro-82M was not installed or
  run**, and no audible `--live-audio`/live-mic speech was exercised.  Mocked unit
  tests inject fake `ptts` / `kokoro_mlx` / `kokoro_onnx` modules to verify chunked
  PCM streaming, `pcm_first_frame` timestamping, headless WAV writing and mid-stream
  stop.  See `CURRENT.md` / `README.md` Round 7 for the observed numbers and the
  explicit list of what was not exercised.

### 8.5 Conductor orchestration, profile and confirmation invariants (round 11)

- **Single safe-by-default entry point.**  `tide.conductor.TideConductor` wires the
  Round 1–10 modules behind one session/CLI (`python -m tide.conductor` and
  `python -m tide`).  Import is pure stdlib.  Default profile **`safe-dry-run`** is
  `live=False` (dry-run, zero dispatch, zero rev delta), `speak="off"` (quiet), and
  `allow_destructive=False`.  Named profiles: `safe-dry-run`, `sim-full`, `sim-duplex`,
  `browser-full`, `mac-dry-run`, `mac-live`.  `ConductorConfig` hard-validates world /
  browser backend / gate / planner / verifier / speculate / speak modes.  macOS built-in
  TTS names (`say`, `macos`, `mac_say`, `nsspeech`, `avspeech`, `system`) are rejected
  with `ValueError` (CLI exit `2`); no built-in TTS is invoked anywhere in the conductor.
- **Decision cascade.**  Stage 0 refuses empty or destructive-intent utterances with a
  read-risk `ask` (`{"op":"ask"}`, `expect {"eq":["asked",true]}`, no dispatch).  Stage 1
  is the grounded `plan_l0` fast path (skipped for multi-tab `BrowserWorld`).  Stage 2
  arbitrates `tide-gate-v1` and `tide-plan-v0/v1` using the real `LedgerContext`:
  (1) **safety dominance** — a planner safety refusal (`reason=="safety_refusal"` or a
  safe ask with a `destructive_intent`/`secure_target`/`disabled_target` note) always
  wins and is never overridden by the gate; (2) **DAG/multi-surface dominance** — a
  confident non-abstained planner plan wins when it has >1 node, the world is
  `BrowserWorld`, or the gate is absent/abstained/below `gate_fastpath_min_conf`
  (default 0.75); (3) **single-step gate fast path** — a confident non-ask/non-done gate
  action at/above the threshold is wrapped as a validated one-node `tide.plan.v0` with
  `gate_confidence`/`gate_margin`; (4) **fallback** — confident planner, then gate, else
  a safe read-risk abstention ask.  Ask/refusal nodes are never sent to a world and
  never change the ledger (`refusals` is non-empty in the receipt).
- **Confirmation state machine.**  A safety-refusal turn records `PendingConfirmation`
  (`turn_id`, `utterance`, `reason`, `risk`, `rev`, `plan`, `created_at`); destructive
  intent uses `risk="destructive"`.  `confirm_pending()` / `"confirm"` /
  `"yes, proceed"` with `risk=="destructive"` and `allow_destructive=False` returns a
  clean refusal (`planner_source="confirmation_refused"`,
  `error="destructive action requires allow_destructive=True"`) with zero dispatch and
  keeps the pending guard intact.  `deny_pending()` / `"no"` / `"cancel"`, any new
  unrelated request, or an external revision advance clears/invalidates the pending
  confirmation with zero dispatch.  If the pending plan is valid and the ledger
  revision still matches and destructive execution is allowed, it executes with
  `planner_source="confirmed"`, then clears; a stale revision is refused, never replayed.
- **Execution backends.**  `_LedgerSpecAdapter` is a thin deterministic-world shim for
  `tide.speculate.Speculator` only (allowlisted speculative pre-execution + verified
  inverse rollback; `last_mapped=None`).  Committed execution goes through
  `_ConductorLedgerExecutor`, which delegates to the real
  `tide.executor.LedgerExecutor` for `TideSim`/`MultiAppWorld`/`BrowserWorld` (single
  source of truth for risk/loop/key-rev/`expect`/six-clock/`VerifierV0` logic) and to
  `DriftLedgerExecutor` for live mac (`MacObserver` + `DriftEngine`; `mac-live` requires
  `tide.mac.trust()`, otherwise refused with exit `1` and zero dispatch).  Dry-run
  evaluates cancel/ask/destructive/stale-rev guards and emits `dry_run` NodeReceipts
  (`verified=False`) without calling `ledger.apply` or the world (zero rev delta).  Live
  execution captures `NodeReceipt` + verifier + undoable, fires `on_node_complete` for
  early verified speech, and honors seeded speculative own revisions in the stale-rev
  guard.  `VerifierV0` `advisory` never changes outcome; `strict` may only downgrade
  `verified=True→False` on a confident non-abstained failed verdict and never upgrades
  a failed deterministic `expect`.
- **Full-duplex voice.**  `VoicePipeline` drives the conductor: streaming partials go
  through `StreamIntentBuffer` + `Speculator`; finals commit through the cascade;
  VAD `speech_start` always calls `stop_speaking("barge_in")` even when
  `buffer.in_flight is None` (TTS from a completed turn may still be playing), stamping
  `barge_in_stop_ms`; spoken cancel/final `stop` rolls back active speculation, stops
  TTS and emits a cancelled `voice_cancel` receipt with zero dispatch.  TTS output is
  local (`fake`/`phonon`/`kokoro`) or silent (`off`/`dry_run`); macOS built-in speech
  synthesis is disallowed.
- **Evidence and honest scope.**  Locked `tb-conductor-v0.1` (`bench/conductor/`, 25
  scenarios, 4 arms) and `examples/conductor_demo.py` (6 self-verifying offline
  scenarios) report run-of-record numbers in `CURRENT.md`/`README.md` and
  `bench/conductor/README.md`.  Those runs use deterministic in-process worlds and
  timer-based fake audio; real headless Chromium is only an optional separately
  exercised path, and live microphone, neural SFT planners and real-desktop multi-app
  live dispatch remain unexercised.

### 6.11 Additive round-16 `tide-gate-v2` gate / weights (no schema break)

`tide.receipt.v0`, `tide.plan.v0` and `tide.gate.v1.weights` are unchanged.  The default
`ConductorConfig.gate` stays `"v1"` and every profile still requires `gate="v1"`, so
Round 1–15 receipts/cascade shapes are byte-identical.

**Weights (`tide.gate.v2.weights`).**  `models/tide-gate-v2/weights.json` is a tiny
pure-stdlib sparse linear candidate scorer — **not** a 0.1–0.5B neural classifier:
22,339 bytes (budget ≤ 32,000 via deterministic `_trim_to_budget(32000)`), sha256
`4f0dca53f1ae02669891756b3e9f9029bc5c2b2225585de8a69b07121e7d1e6a`, 829 kept features
(1,491 raw; prune |w| < 1e-4), temperature 0.9333, `min_prob = 0.0`,
`min_margin = 0.0`, `ablation = "none"`, seed 0.  Top-level keys: `schema`,
`version="tide-gate-v2"`, `weights` (feature-name → float), `temperature`, `min_prob`,
`min_margin`, `ablation`, `seed`, `feature_count`, `train_meta` (epochs 22, lr 0.45,
l2 2e-3, 5,280 updates).  `metrics.json` (schema `tide.gate.v2.metrics`) records
weights sha256/bytes, val-only temperature + threshold calibration (`nll_before
0.187198 → nll_after 0.186177`, ECE 0.030474 → 0.024162) and per-split/per-slice
top1/ECE/Brier/NLL/precision/safety metrics (`val` top1 0.944444, `test_heldout`
top1 0.944444, safety wrong 0.0 both).  Load/save: `GateV2.load/save/to_dict`,
`GateV2.train`, `.calibrate`, `.evaluate_split`, `.score_candidates`, `.decide`.
Malformed schema/version/weights/temperature/ablation raise `ValueError`.

**Decision.**  `GateV2.decide(instruction, state, ledger_ctx=None)` builds
`candidate_actions_v2(...)`, scores with one sparse linear weight set, softmaxes
logits / temperature, then on the top-1: (1) `_guardrail_reason_v2` (v1 guardrails,
then ASR-normalised text without quoted literals, plus secure/clear-cue/ambiguous
checks) → `{"op":"ask"}` abstained; (2) top-1 is `ask` → `ask_selected`;
(3) `WorldModelV0` hard-block (`world_hard_blocked`); (4) `p1 < min_prob`
(`low_probability`); (5) `margin < min_margin` (`low_margin`); else `confident` top-1.
`GateV2Decision(GateDecision)` is duck-compatible with the v1 decision (`.action`,
`.abstained`, `.reason`, `.confidence`, `.margin`, `.candidates_count`, `.top_k`,
`.latency_ms`) and adds `.world` (`TideSim`/`MultiAppWorld`/`BrowserWorld`),
`.world_blocked_count`, `.model_version="tide-gate-v2"`.

**Candidates (`candidate_actions_v2`) / features (`candidate_features_v2`).**
`GATE_V2_ABLATIONS = ("none", "surface_only", "no_ledger", "no_world")`.
`candidate_actions_v2` adds BrowserWorld tab scoping (only the active tab is always
eligible; other tabs only when named in the instruction or in the last 3 external
events), tab-prefixed element ids, a hard `_safe_control_v2` filter (never `secure:true`,
`enabled:false`, destructive ids/suffixes such as `delete`, `trash`, `send`, `checkout`,
`api-secret`, `disabled`), and **no `undo` candidate for BrowserWorld**.  Features are
namespaced: always-kept `bias`, `op:*`, `w:*`, `st:*`, `c:*`, `cst:*`, `c3:*`, `ov:*`,
`grp:*`, `grp_op:*`, `state:*`, `world:*`, `cand_surface:*`, `asr:*`, `comp:*`, `neg:*`
plus the strippable `ledger:*` and `world_dyn:*` families.  `surface_only` strips both
ledger and world_dyn; `no_ledger` strips `ledger:*`; `no_world` strips `world_dyn:*`.
A `secure:true` element `value` is never read, hashed, logged or featurized (canary
test in `tests/test_gate_v2.py`).  `world_dyn:*` supports an optional
`WorldModelV0.predict_transition` prediction or lightweight safe hints when no world
model is supplied.

**Dataset.**  `data/d8_gate_v2/` (schema `tide.dataset.gate.v2`): 384 steps =
240 train / 72 val / 72 test_heldout across 9 slices and 3 worlds, 41-state compact
state pool, 272.8 KB total, zero-leakage audit (`meta.json`; overlap 0 across splits
and vs prior datasets/bench banks), 100% gold in `candidate_actions_v2`.
`src/tide/generate_gate_v2.py` reproduces it byte-identically (`--seed 0`).

**Conductor `gate="v2"` (additive).**  `ConductorConfig.gate` now accepts
`off | v1 | v2` (default **`v1`**); optional `ConductorConfig.gate_v2_model` and CLI
`--gate v2` / `--gate-v2-model PATH`; `_MODELS` includes
`("tide-gate-v2","models/tide-gate-v2/weights.json")` so `probe_conductor()` reports
`tide-gate-v2.present = true`.  When v2's gate decision wins the single-step fast path,
the cascade sets `selected_stage="gate_v2"`, `planner_source="gate_v2"`, the validated
one-node plan id/planner_source `"gate_v2"` (v1 still emits `"gate_v1"` so v1 receipts
are byte-identical).  Precedence is unchanged: Stage 0 `safety_refusal`, planner
`safety_refusal`, multi-step/BrowserWorld/ledger DAG dominance, `CriticV0` veto, the
dry-run default, `LedgerExecutor` guards and the no-built-in-TTS policy all still
dominate `gate_v2` (tests in `tests/test_gate_v2.py`).

**Benchmark (`tb-gate-v2.0`) & latency.**  `bench/gate_v2/` holds a locked 90-step
held-out set and 8 arms; run `PYTHONPATH=src:. python3 -m bench.gate_v2.run --out
bench/gate_v2/out`.  Latency is a **best-case compute-latency estimator**: `time.
process_time_ns()`, GC paused, 1 untimed warm-up per arm, best (min) of 5 warm reps
per step from identical shared inputs, p50/p90 across 90 steps.  Shared candidate
generation, feature extraction and world prediction are precomputed once and excluded
from the timed call (the timed scope is the per-arm decision over the shared
candidates/features/world_pred); `tide-gate-v1` is timed on its own committed
`decide()` pipeline.  It is **not** typical wall-clock latency.  Committed v2:
top1 0.955556, closed-loop 0.988889, safety wrong 0.0, ECE 0.054956, p50/p90
0.054/0.0795 ms; all 13 criteria + `all_true` true.

## Round 17 additive records — `tide.experience.v0` / `tide.flywheel.pair.v0`

The flywheel adds optional local JSONL records; it does **not** change
`tide.state.v0`, `tide.plan.v0`, `tide.action.v0`, `tide.receipt.v0` or any
ledger/event schema.  `TurnReceipt`/`NodeReceipt` serialized fields are unchanged
even when `ConductorConfig.flywheel_record=True`.

- `tide.experience.v0`: canonical redacted turn/outcome record (`scenario_group`,
  `split`, `world`, `slice`, `provenance`, `utterance`, compact state ids,
  `delta`, `ledger_ctx`, `plan`, `planner_source`, `node_receipts`,
  `verifier_verdict`, `critic_decision`, `world_model_prediction`,
  `undo_receipts`, `label`, `safe`, `verified`, `ok`, `reason`, `content_hash`,
  `timestamp_bucket`).  Labels: `verified_positive | negative_failed |
  abstention_safe | refusal_safety | speculation_undone`.
- `tide.flywheel.pair.v0`: preference pair (`chosen`, `rejected`, `reason`,
  numeric `margin`, safety/verified flags, `content_hash`); chosen must be
  safe+verified and distinct from rejected.
- `tide.flywheel.manifest.v0`: counts, per-file SHA-256/size, lineage,
  `split_audit`, `reference_leakage_audit`, `privacy_audit` and caps.
  `sizes.total_bytes` includes `manifest.json` and `CARD.md` and equals the
  total reported in `CARD.md`.
- Privacy invariant: element `value` is never stored in the compact state pool,
  records or exports; `secure:true` `type` payloads are replaced by
  `<REDACTED_SECURE>` with `redacted:true`.  Recording is opt-in/local-only;
  deleting the output directory erases all recorded flywheel data.
