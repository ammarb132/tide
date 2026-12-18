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
| `planner_source` | `l0` \| `planner` \| `refusal` \| `override` \| `undo` |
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

---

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
