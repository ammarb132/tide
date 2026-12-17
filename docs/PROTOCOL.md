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

## 5. Versioning

- `tide.state.v0`, `tide.action.v0`, `tide.trace.v0` are the strings in the JSON.
- Additive fields are allowed within v0 (consumers must ignore unknown fields).
- Renaming / removing / changing meaning → v1.
- Fixtures and datasets pin the version they were recorded with.
