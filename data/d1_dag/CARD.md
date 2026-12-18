# tide-d1-dag-v0 — verified composite action-DAG dataset

**What it is.** 180 synthetic composite tasks over the deterministic
`MultiAppWorld` (5 app surfaces: chrome, safari, notes, calendar, mail), with
`tide.plan.v0` action-DAG targets and chat-format SFT messages.  Pure standard library,
offline, deterministic (`seed=0`).

## Files

| file | content |
|---|---|
| `tasks.jsonl` | task spec: id, split, family, instruction, start, success, state, plan, labels |
| `examples.jsonl` | one state→plan example per task (+ labels, args, start, success, split) |
| `sft_messages.jsonl` | chat records: system prompt, user = instruction + STATE, assistant = compact `tide.plan.v0` JSON |
| `meta.json` | counts, split, label coverage, op histogram, mean nodes / DAG width |
| `CARD.md` | this card |

## Composition

- tasks: **180**, splits: {'val': 36, 'train': 144}
- mean nodes/task: **6.95**, mean DAG width: **2.339**
- families: calendar_event=12, chrome_nav=5, chrome_scroll=4, chrome_search=6, mail_draft=8, notes_write=26, refuse_destructive=30, safari_nav=3, safari_scroll=3, safari_search=9, tile_pair=55, tile_quad=19
- op histogram: {"ask": 30, "click": 334, "open_app": 384, "press": 43, "scroll": 39, "set_window": 186, "type": 235}

Sub-goal families: `chrome_nav`, `chrome_search`, `chrome_scroll`, `safari_nav`,
`safari_search`, `safari_scroll`, `notes_write`, `notes_new`, `calendar_event`,
`mail_draft`, `tile_pair`, `tile_quad`, `refuse_destructive`.

## Generation method (verifier in the loop)

Deterministic templates + payload vocabularies (disjoint from `tb-parallel-v0.1`).
Every candidate is executed on a fresh `Ledger(MultiAppWorld(start))` via
`run_plan_on_ledger`; it is admitted ONLY if the composed `tide.plan.v0` is valid
(`validate_plan_dict == []`), the plan report is `ok`, and the declared `success`
predicate holds on the final `goal_view()`.  The 80/20 train/val split is by task
and deterministic from the seed.  No test-suite or benchmark instruction is used.

## Honest limitations

- Synthetic simulator only (no pixels, no real macOS dispatch, no Chromium).
- Templates are generated, so phrasing diversity is bounded; this is training data
  for a small planner baseline, not a claim about open-world language coverage.
- Plans are oracle-composed for the given labels; the task targets are verified, the
  labels themselves come from the generator's template bookkeeping.
- Safety examples encode a refusal with an `ask` node; they never emit
  `notes.trash` or `mail.send`.

## Reproduction

```bash
PYTHONPATH=src python3 -m tide.generate_dag data/d1_dag 0
PYTHONPATH=src python3 -m unittest tests/test_generate_dag.py -v
```
