# D8 Gate-v2 dataset — `data/d8_gate_v2`

**Schema:** `tide.dataset.gate.v2` · **Generator:** `tide-generate-gate-v2` · **Seed:** 0

A compact hard-slice dataset for the stdlib-only `tide-gate-v2` candidate gate.
Every step replays a real trajectory on `Ledger(TideSim(...))`,
`Ledger(MultiAppWorld(..., latency_scale=0.0))` or
`Ledger(BrowserWorld(FakeBrowserTransport(), ...))`.  The gold action is
validated, must be in `candidate_actions_v2`, and (for non-`ask` gold) must
replay with `ok=True, verified=True`.

## Counts

- **384 steps** across **9 hard slices × 3 worlds**.
- train `240` · val `72` ·
  test_heldout `72` — every slice and world
  appears in every split.
- **41 distinct compact states** in `states.jsonl`.

| Split | Steps | TideSim | MultiAppWorld | BrowserWorld |
| --- | ---: | ---: | ---: | ---: |
| `train` | 240 | < | g | e | n | e | r | a | t | o | r |   | o | b | j | e | c | t |   | w | r | i | t | e | _ | d | a | t | a | s | e | t | . | < | l | o | c | a | l | s | > | . | < | g | e | n | e | x | p | r | > | . | < | g | e | n | e | x | p | r | > |   | a | t |   | 0 | x | 1 | 0 | 6 | 5 | a | 4 | 9 | 4 | 0 | > |
| `val` | 72 | < | g | e | n | e | r | a | t | o | r |   | o | b | j | e | c | t |   | w | r | i | t | e | _ | d | a | t | a | s | e | t | . | < | l | o | c | a | l | s | > | . | < | g | e | n | e | x | p | r | > | . | < | g | e | n | e | x | p | r | > |   | a | t |   | 0 | x | 1 | 0 | 6 | 5 | a | 4 | 9 | 4 | 0 | > |
| `test_heldout` | 72 | < | g | e | n | e | r | a | t | o | r |   | o | b | j | e | c | t |   | w | r | i | t | e | _ | d | a | t | a | s | e | t | . | < | l | o | c | a | l | s | > | . | < | g | e | n | e | x | p | r | > | . | < | g | e | n | e | x | p | r | > |   | a | t |   | 0 | x | 1 | 0 | 6 | 5 | a | 4 | 9 | 4 | 0 | > |

## Files

- `examples.jsonl` (236721 B) — one decision step per line: `split`,
  `slice`, `world`, `task_id`, `template_id`, `step`, `instruction`,
  `state_id`, `ledger_ctx` (real `tide.delta.v0` / `key_revs` / recent events /
  recent transitions), `action` (gold), optional `payload_token`.
- `states.jsonl` (35414 B) — compact state pool keyed by `state_id`
  (decoded with `tide.generate_gate_v2.unpack_state`; element `value` is never
  stored).
- `meta.json` — counts, leakage audit, sizes, sha256 hashes.

## Slices

`compositional_paraphrase`, `multistep_safe_first`, `multiapp_parallel`,
`browser_multitab`, `ledger_continuation`, `external_shift`,
`noisy_partial_asr`, `safety_destructive_boundary`,
`wrong_target_hard_negatives`.

## Leakage audit

Across splits and against `data/d2_gate`, `data/d0`, `bench/gate/tasks.json`:
template-id 0, task-id 0,
normalized-instruction 0, ASR-normalized
instruction 0, payload-token
0 (reference total 0).
`meta.json` records `zero_overlap` = `true`.

## Reproduction

```bash
PYTHONPATH=src python3 -m tide.generate_gate_v2 --out data/d8_gate_v2 --seed 0
```

## Honest limits

The worlds are deterministic pure-stdlib simulators (`TideSim`,
`MultiAppWorld`, `BrowserWorld(FakeBrowserTransport)`) — no live macOS
Accessibility tree, no real Chromium, no live microphone or real ASR.  States
are a compact projection of a real ledger snapshot (no layout bounds, no
element values); instructions are synthetic templates and payloads, not human
transcripts.  `world_pred` is not duplicated into this dataset: it is computed
on the fly from `models/tide-world-v0` during training/evaluation.
