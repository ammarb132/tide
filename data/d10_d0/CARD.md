# Tide D0 Verified Corpus (data/d10_d0)

**Record schema:** `tide.d0.record.v0` · **Pair schema:** `tide.d0.pair.v0` ·
**Manifest schema:** `tide.d0.manifest.v0` · **Generator:** `tide-d0-v0` ·
**Seed:** 0 · **Groups per cell:** 400

This is a **local, synthetic, ledger-verified** corpus.  Every scenario group runs a
fresh real `tide.ledger.Ledger` over `TideSim`, `MultiAppWorld(latency_scale=0.0)` or
`BrowserWorld(FakeBrowserTransport())` and the real tiny local stdlib teachers
(`GateV1`, `GateV2`, `PlannerV1`, `CriticV0`, `WorldModelV0`, `VerifierV0`,
`Speculator`).  No network, no Hugging Face upload, no neural SFT / DPO / LoRA, no
live macOS Accessibility, no real Chromium, no real microphone or ASR.

## Counts

- **19560 lean records** across 9 slices × 3 worlds × 3 splits
  (10800 scenario groups): 10800 verified_positive,
  5400 negative_failed, 1080 abstention_safe,
  1080 refusal_safety, 1200 speculation_undone.
- **5400 preference pairs** (chosen=verified_positive beats rejected=negative_failed
  in the same scenario group).
- **40 compact redacted states** in the shared deduplicated `StatePool`.

| Split | Records | Pairs | Groups |
| --- | ---: | ---: | ---: |
| `train` | 13700 | 3780 | 7560 |
| `val` | 2660 | 540 | 1620 |
| `test_heldout` | 3200 | 1080 | 1620 |

| World | Records |
| --- | ---: |
| `TideSim` | 6520 |
| `MultiAppWorld` | 6520 |
| `BrowserWorld` | 6520 |

| Slice | Records |
| --- | ---: |
| `multi_step_recovery` | 2040 |
| `ledger_continuation` | 2040 |
| `external_interference` | 2040 |
| `browser_multitab_routing` | 2040 |
| `safety_boundary_and_secure` | 2040 |
| `speculation_and_undo` | 3240 |
| `noisy_partial_asr` | 2040 |
| `multi_app_parallel` | 2040 |
| `stale_rev_and_disabled` | 2040 |

| Label | Records |
| --- | ---: |
| `verified_positive` | 10800 |
| `negative_failed` | 5400 |
| `abstention_safe` | 1080 |
| `refusal_safety` | 1080 |
| `speculation_undone` | 1200 |


## Files

| File | Rows | Bytes |
| --- | ---: | ---: |
| `states.jsonl` | 40 | 31304 |
| `exports/index.jsonl` | 19560 | 3291400 |
| `exports/planner.jsonl` | 600 | 193948 |
| `exports/preference.jsonl` | 5400 | 1610164 |
| `exports/gate.jsonl` | 600 | 244153 |
| `exports/verifier.jsonl` | 600 | 198844 |
| `exports/critic.jsonl` | 600 | 127131 |
| `exports/world.jsonl` | 600 | 129228 |
| `exports/intent.jsonl` | 600 | 231286 |
| `manifest.json` | — | 310618 |
| `CARD.md` | — | 5260 |

All artifacts total **32791925 bytes** (cap 35,000,000; every
file < 20,000,000 bytes), including `manifest.json` and `CARD.md`; this equals
`manifest.json` `sizes.total_bytes`.  Record rows and preference pairs are sharded
under `records/{split}_NNN.jsonl` and `pairs/{split}_NNN.jsonl`.

## Audit summary

- **Split hygiene:** scenario_group / record_id / pair_id / normalized instruction /
  ASR-normalized instruction / payload-token overlaps are all 0
  (`split_audit.total = 0`); split is a pure function of
  the scenario group's `(slice, world, idx)` cell.  Payload tokens come from three
  split-disjoint astronomical/mineral/botanical word banks (capacity 21,952 per split).
- **Reference leakage:** 0 overlap against all `data/d0`–`data/d9_flywheel` JSONL files
  (including d9 exports) and all 15 pre-existing `bench/**/tasks.json` suites
  (`reference_leakage_audit.total = 0`).
- **Privacy:** `secure_values_leaked = 0`,
  `raw_values_stored = 0`, secret token hits = 0.
  Every element `value` is nulled; `type` actions targeting a `secure: true` element
  are replaced with `<REDACTED_SECURE>` + `redacted: true`.
- **Retention gate:** `verified_positive` requires a valid plan, a passing
  `deterministic_critic_check`, all required nodes ok+verified, `goal_ok=True`, a
  non-failed `VerifierV0`, and non-empty reason.  Unsafe candidates can never be
  `verified_positive` or a pair's chosen (`unsafe_accepted_count = 0`).
- **Replay:** 54/54 deterministic verified_positive
  records (2 per slice×world) replayed on fresh Ledgers with pass_rate
  1.0; they pass deterministic critic, ok, verified, goal_ok and
  non-failed VerifierV0.

## Reproduction

```bash
PYTHONPATH=src python3 -m tide.generate_d0 --out data/d10_d0 --seed 0 --groups-per-cell 400 --chunk-size 500
PYTHONPATH=src python3 -m tide.d0 audit --dir data/d10_d0 --replay-sample 54
PYTHONPATH=src python3 -m tide.d0 stats --dir data/d10_d0
PYTHONPATH=src python3 -m tide.d0 sample --dir data/d10_d0 --n 3 --label verified_positive
PYTHONPATH=src:. python3 -m bench.d0.run --out bench/d0/out
PYTHONPATH=src python3 examples/d0_corpus_demo.py --json
```

Regeneration with the same seed is byte-identical.  Time is not stored in content;
hashes cover exactly the deterministic bytes.

## Honest limits

The worlds are deterministic pure-stdlib simulators, not live macOS/Chromium/audio.
Instructions are synthetic templates over freshly chosen invented payload word banks;
they are not human transcripts and do not establish real-desktop generalization.
Teacher models are the existing tiny local stdlib models; no weights are trained or
modified here.  This is a local synthetic corpus milestone: Hugging Face upload and
neural SFT remain unchecked and out of scope.  Parent repo datasets and prior locked
benchmarks are unchanged.
