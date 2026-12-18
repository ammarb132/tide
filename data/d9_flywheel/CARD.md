# Tide Flywheel D9 dataset (`data/d9_flywheel`)

**Manifest schema:** `tide.flywheel.manifest.v0` · **Experience schema:** `tide.experience.v0` ·
**Pair schema:** `tide.flywheel.pair.v0` · **Generator:** `tide-flywheel-v0` · **Seed:** 0

This is a compact, deterministic, **synthetic teacher/rejection-sampling** dataset for
verified-experience flywheel work.  Every scenario group replays on a fresh real
`tide.ledger.Ledger` over a deterministic pure-stdlib simulator (`TideSim`,
`MultiAppWorld(latency_scale=0.0)` or `BrowserWorld(FakeBrowserTransport())`),
using the real local tiny models (`GateV1`, `GateV2`, `PlannerV1`, `VerifierV0`,
`CriticV0`, `WorldModelV0`) and the real `Speculator` inverse-action helpers.
No network, no live macOS Accessibility automation, no real Chromium, no live
microphone or real ASR, and no neural training takes place.

## Counts

- **252 redacted experience records** across six fresh slices
  × three worlds × three splits (84 scenario groups), strictly split by
  `scenario_group`.
- **84 preference pairs** (safe+verified chosen strictly beats a
  distinct rejected alternative on the safety -> verified -> world-score hierarchy).
- **30 compact redacted states** in the shared `StatePool`.
- train `108` · val `72` ·
  test_heldout `72` records.

| Split | Records | Pairs | Groups (deduped) |
| --- | ---: | ---: | ---: |
| `train` | 108 | 36 | 36 |
| `val` | 72 | 24 | 24 |
| `test_heldout` | 72 | 24 | 24 |

| World | Records |
| --- | ---: |
| `TideSim` | 108 |
| `MultiAppWorld` | 72 |
| `BrowserWorld` | 72 |

| Label | Records |
| --- | ---: |
| `verified_positive` | 84 |
| `negative_failed` | 98 |
| `abstention_safe` | 28 |
| `refusal_safety` | 28 |
| `speculation_undone` | 14 |


## Files

| File | Rows | Bytes |
| --- | ---: | ---: |
| `states.jsonl` | 30 | 23291 |
| `experiences.jsonl` | 252 | 841418 |
| `preferences.jsonl` | 84 | 170622 |
| `exports/gate.jsonl` | 252 | 196838 |
| `exports/planner.jsonl` | 252 | 259731 |
| `exports/verifier.jsonl` | 252 | 129085 |
| `exports/intent.jsonl` | 252 | 123153 |
| `exports/critic.jsonl` | 252 | 276515 |
| `exports/world.jsonl` | 252 | 124607 |
| `exports/preference.jsonl` | 84 | 108062 |
| `manifest.json` | — | 11988 |
| `CARD.md` | — | 5456 |

All artifacts total **2270766 bytes** (< 2.5 MiB cap),
including `manifest.json` and `CARD.md`; this equals `manifest.json`
`sizes.total_bytes`.

## Audit summary

- **Split hygiene:** scenario_group / experience_id / pair_id / normalized
  instruction / ASR-normalized instruction / payload-token overlaps are all 0
  (`split_audit.total = 0`).  Splits are a pure function of
  `scenario_group`.
- **Reference leakage:** 0 overlap against all `data/d0`–`data/d8_gate_v2` JSONL
  files and the 13 pre-existing `bench/**/tasks.json` suites
  (`reference_leakage_audit.total = 0`).
- **Privacy:** `secure_values_leaked = 0`,
  `raw_values_stored = 0`.  Every element
  `value` is forced to `null`/omitted; `type` actions targeting a `secure: true`
  element are replaced with `<REDACTED_SECURE>` and `redacted: true`; synthetic
  secure fixture secrets are checked absent from every artifact.
- **Retention gate:** `verified_positive` requires valid plan + passing
  deterministic Layer-1 critic + `ok=True` + `verified=True` + `goal_ok=True` +
  non-failed verifier; unsafe plans are blocked from acceptance (`unsafe_accepted_count = 0`).

## Reproduction

```bash
PYTHONPATH=src python3 -m tide.flywheel sample --out data/d9_flywheel --seed 0
PYTHONPATH=src python3 -m tide.flywheel audit --dir data/d9_flywheel
PYTHONPATH=src python3 -m tide.flywheel stats --dir data/d9_flywheel
PYTHONPATH=src:. python3 -m bench.flywheel.run --out bench/flywheel/out
```

Regenerating with the same seed produces byte-identical files (SHA-256 of every
artifact is recorded in `manifest.json`; `meta_bytes` is converged to a fixed point).

## Privacy & retention (GDPR-style scope)

- **Local-only storage:** all recording and lineage artifacts are local files under
  `data/d9_flywheel` / the configured `--flywheel-dir`; no telemetry, cloud upload or
  network transfer exists.  This dataset itself is synthetic and contains no personal
  data.
- **Opt-in capture:** `ConductorConfig.flywheel_record` defaults to `False`;
  `ExperienceRecorder(enabled=False)` is an immediate no-op with zero disk I/O.
  Capture is enabled explicitly per conductor/demo invocation.
- **Data minimisation / redaction:** element values (secure or not) never enter the
  state pool, records or exports; plaintext for secure targets is redacted before
  storage/hashing; run timings/timestamps are excluded from content hashes.
- **Right to erasure:** deleting the output directory removes all recorded
  experience, preferences, exports and state pool entries; there is no hidden copy
  or index elsewhere.  Recorded turns can be disabled at any time by turning the
  flag back off.

## Honest limits

The worlds are deterministic pure-stdlib simulators, not live macOS/Chromium/audio.
Instructions are synthetic templates with fresh invented payload words; they are
not human transcripts.  Teacher models are the existing tiny local stdlib models
(`GateV1`/`GateV2`/`PlannerV1`/`VerifierV0`/`CriticV0`/`WorldModelV0`), not neural
foundation models, and no model weights are trained or modified by this round.
Best-of-five CPU latency benchmarks measure compute only and are not wall-clock
end-user latency guarantees.
