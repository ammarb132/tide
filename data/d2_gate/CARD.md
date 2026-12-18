# D2 Gate Dataset — `data/d2_gate`

**Schema:** `tide.dataset.gate.v0.1` · **Generator:** `tide-generate-gate-v1` · **Seed:** 0

This dataset trains and evaluates the stdlib-only `tide-gate-v1` listwise
candidate gate. Every decision step comes from replaying a real trajectory on
`Ledger(TideSim(...))` or `Ledger(MultiAppWorld(..., latency_scale=0.0))`:
the gold action is validated, applied to the ledger, and required to succeed
and verify. `ledger_ctx` holds the real `tide.delta.v0` delta, `key_revs`,
recent events (`cause="external"` for injected shifts), and recent ledger
transitions (last 1 entries). Secure/disabled-control examples use
`Ledger.ingest_snapshot` to observe a derived snapshot with that control marked
`secure: true` or `enabled: false`; ambiguous and destructive examples are
ordinary ledger tasks whose gold is `ask`.

## Counts

| Split | Tasks | Steps | Candidate recall |
| --- | ---: | ---: | ---: |
| `train` | 125 | 226 | 1.0000 |
| `val` | 47 | 76 | 1.0000 |
| `test_paraphrase` | 50 | 81 | 1.0000 |

Total: **222 tasks / 383 steps**.

## Split isolation

`TRAIN_TEMPLATES`, `VAL_TEMPLATES` and `TEST_PARAPHRASE_TEMPLATES` in
`tide.generate_gate` are pairwise disjoint phrasing-template banks, and
`TRAIN_PAYLOADS`, `VAL_PAYLOADS`, `TEST_PAYLOADS` are pairwise disjoint payload
lists. `meta.json` records the per-split template ids and payloads used; the
observed overlap counts are template `0`, template text
`0`, task-id `0`, payload
`0`. `test_paraphrase` uses unseen colloquial templates,
filler words, lower-case ASR-style punctuation, and some quoted payloads.

## Reproduction

```bash
PYTHONPATH=src python3 -m tide.generate_gate data/d2_gate 0
```

## Honest limits

The worlds are deterministic simulators (`TideSim` and `MultiAppWorld`), not a
live macOS desktop. States are a protocol-relevant projection of each ledger
snapshot (volatile `ts`/`history` and UI layout bounds are omitted); payloads
and instructions are synthetic templates, not real user transcripts. The
dataset contains no human data and makes no claim about real-world desktop
generalisation.
