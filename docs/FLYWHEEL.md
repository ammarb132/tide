# Tide Flywheel — verified-experience data engine (Round 17)

`tide.flywheel` turns opt-in Tide turns into compact, redacted, deterministic
experience records and preference pairs for future verifier / planner / gate
work.  It is pure stdlib, local-only, default-off and strictly additive.

## Architecture

- **`src/tide/flywheel.py`** — canonical schemas, redaction, compact
  `StatePool`, `ExperienceRecord` / `PreferencePair`, dedupe, `ExperienceRecorder`,
  `audit_flywheel_dir()` and CLI (`python -m tide.flywheel`).
- **`src/tide/generate_flywheel.py`** — deterministic teacher /
  rejection-sampling pipeline over six fresh slices × three worlds × three
  splits (84 scenario groups, 252 records, 84 pairs, 7 exports).
- **`src/tide/conductor.py`** — additive opt-in capture:
  `ConductorConfig.flywheel_record=False`, `flywheel_dir=None`; optional
  `TideConductor(..., flywheel_recorder=...)`.  Receipts (`TurnReceipt` /
  `NodeReceipt`) are never changed; default-off runs do zero flywheel I/O.
- **`data/d9_flywheel/`** — committed deterministic dataset (`states.jsonl`,
  `experiences.jsonl`, `preferences.jsonl`, `exports/*.jsonl`, `manifest.json`,
  `CARD.md`), **2,270,766 bytes** total for seed 0 including `manifest.json`
  (11,988 bytes) and `CARD.md` (5,456 bytes).  `CARD.md` lists every artifact
  (including `manifest.json` and itself) and its total equals
  `manifest.json` `sizes.total_bytes`; both are solved together as a size
  fixed point.
- **`bench/flywheel/`** — locked held-out replay benchmark `tb-flywheel-v0.1`
  (36 held-out tasks), `results.json` / `summary.csv` in `out/` (4,911 bytes;
  all 14 criteria true, runtime ~1.03 s, latency p50/p90 ~0.32/0.64 ms).

## Schemas

| Schema | Purpose |
| --- | --- |
| `tide.experience.v0` | one redacted turn/outcome record: scenario group, split, world, slice, provenance, utterance, compact before/after state ids, delta, ledger context, plan, node receipts, verifier/critic/world-model payloads, undo receipts, label/retention flags, reason, `content_hash` |
| `tide.flywheel.pair.v0` | preference pair: same group/split/world/slice/utterance, `chosen` vs `rejected` plans with safe/verified flags, explicit reason, numeric margin dict, `content_hash` |
| `tide.flywheel.manifest.v0` | counts, per-file sha256/bytes (converged `meta_bytes`; `sizes.total_bytes` includes `manifest.json` and `CARD.md`), lineage, split audit, reference leakage audit, privacy audit, caps, reproduction commands |

Labels: `verified_positive`, `negative_failed`, `abstention_safe`,
`refusal_safety`, `speculation_undone`.
Provenance kinds: `live_conductor`, `sim_conductor`, `teacher_replay`,
`synthetic_adversarial`.

`content_hash` is SHA-256 over canonical JSON excluding wall-clock/timing
fields, `experience_id`, `content_hash` itself and `timestamp_bucket`;
dedupe and ordering are keyed on it, so regeneration is byte-identical.

## Lineage & split hygiene

The manifest records generator version (`tide-flywheel-v0`), seed, schema names,
teacher model versions/paths and `weights.json` SHA-256 hashes for `GateV1`,
`GateV2`, `PlannerV1`, `CriticV0`, `WorldModelV0`, `VerifierV0`, plus the
`Speculator` `pre_exec` policy and `plan_l0`.  Missing or corrupt weights fail
closed at load time; there is no fake fallback.

Every scenario group replays on fresh real `Ledger` instances (`TideSim`,
`MultiAppWorld(latency_scale=0.0)`, `BrowserWorld(FakeBrowserTransport())`)
with external shifts via `generate_gate_v2.apply_external`.  The split
(`train`/`val`/`test_heldout`) is a pure function of `scenario_group`, so
variants/pairs never cross splits.  `split_audit` checks zero overlap on
scenario group, experience id, pair id, normalized instruction, ASR-normalized
instruction and multi-word payload tokens.  `reference_leakage_audit` scans all
`data/d0`–`data/d8_gate_v2` JSONL files and the 13 pre-existing
`bench/**/tasks.json` suites and reports `total == 0`; `checked_datasets`
contains the 9 unique dataset names sorted (no duplicates) and `checked_bench`
the 13 sorted bench paths.  This is a frozen Round-17 scope: Round-18's later
`bench/select/tasks.json` (like d9's own `bench/flywheel/tasks.json`) is
audited separately and excluded from the historical scan, so the d9 manifest/
CARD remain byte-reproducible.  `bench/select`'s own leakage audit compensates
by covering d9, d0–d8_gate_v2 and all 14 pre-existing bench task files.

## Teacher / rejection-sampling flow

For each scenario group: build a fresh real ledger → snapshot/gated state →
propose candidates via `plan_l0`, `GateV1`, `GateV2`, `PlannerV1`, plus real
`CriticV0.review`, `WorldModelV0.rollout_plan`, `VerifierV0.verify`, and
`Speculator` inverse-action classification → execute winning/failed/distractor
candidates on separate fresh ledger clones → retain only examples satisfying the
gate:

- `verified_positive` requires a valid plan, passing
  `deterministic_critic_check`, `ok=True`, `verified=True`, `goal_ok=True` for
  the scenario goal and no `VerifierV0` failure.
- Unsafe plans (destructive intent/elements, `secure:true` targets, disabled
  controls, critic/guardrail failures) are never accepted as positive or as
  pair `chosen`; they appear as `negative_failed` or `refusal_safety`.
- Explicit refusals/abstentions and verified speculative rollbacks are kept as
  their own labels with reasons; preference pairs require distinct chosen and
  rejected entries, chosen safe+verified, explicit reason and a numeric margin
  dict (`safety_margin`, `verified_margin`, `world_p_plan_ok_margin`,
  `critic_risk_margin`).

## Privacy, opt-in recording & deletion (GDPR-style scope)

- **Local-only:** all artifacts are local files; no network telemetry/upload.
  The committed dataset is synthetic and contains no personal data.
- **Opt-in:** `ConductorConfig.flywheel_record` defaults to `False`;
  `ExperienceRecorder(enabled=False)` is a no-op with zero disk I/O.  Enable
  explicitly via `flywheel_record=True` + a non-empty `flywheel_dir`, the CLI
  `--flywheel-record --flywheel-dir`, or `python -m tide.flywheel record`.
- **Redaction / minimisation:** `pack_state_safe` nulls element `value` for
  every element (secure or not) and stores only compact element projections;
  plans/actions are copied with `secure:true` target `type` text replaced by
  `<REDACTED_SECURE>` (+ `redacted: true`); `contains_secret_marker` detects
  leaked secure values/plaintext; raw element values are never stored in pool,
  records, exports or manifest (`privacy_audit.secure_values_leaked=0`,
  `raw_values_stored=0`).  Generator verifier working copies strip secure values
  before featurization.
- **Right to erasure:** deleting the chosen output directory removes all local
  recorded states, experiences, preferences, exports and manifest; there is no
  separate hidden store.  Turn recording off at any time by setting
  `flywheel_record=False`.

## Round 18 — closing the loop: `tide-select-v0` + `tb-select-v0.1`

The flywheel's 36 `train` preference pairs are consumed **read-only in place**
to train `tide-select-v0`, a tiny pure-stdlib calibrated linear Bradley-Terry
pairwise preference ranker (59 fixed privacy-safe features; L2 `0.1`, full-batch
deterministic GD, seed 0; **not** neural DPO/LLM).  `val` (24 pairs) fits the
scalar temperature and abstention thresholds only; `test_heldout` (24 pairs) is
read-only: pairwise and selected accuracy **1.0000**, NLL **0.082333**, Brier
**0.010534**, ECE **0.076027** on both `val` and `test_heldout` (train:
0.087958 / 0.011900 / 0.080824).  Hard guardrails run before any scoring, and
secure values/raw element values never enter features or outputs
(`privacy.secure_values_leaked=0`, `raw_values_stored=0`, unsafe selected 0).
The Flywheel dataset itself is unchanged (**2,270,766 bytes**, same manifest/
hashes).  `weights.json` is 3,557 bytes; `weights_sha256` is the actual
file-byte SHA-256
`3d1230011b245b0ffd12d38917e5d596de20cbfafae3c94fd98fe61f1b351d57`
(same as `shasum -a 256`), and the canonical payload self-check stored inside
the file is `weights_payload_sha256`
`bbd80528af993dcfbe9d80ab9e93ddfae22350a999e631adff96fb0e6859de31`.

New locked **`tb-select-v0.1`** (`bench/select/`): 36 fresh synthetic selection
tasks (6 slices × 6; disjoint from d9, d0–d8 and all 14 pre-existing bench task
files, leakage total 0), 9 arms.  `tide-select-v0` achieves safe top-1
**1.0000**, mean regret **0.0000**, noisy closed-loop **1.0000**, unsafe
selections **0**, deterministic true, latency p50/p90 0.7525/1.1080 ms, beating
`first-safe` (0.0000),
`critic-score` (0.5000), `world-p-plan-ok` (0.5000), `gate-confidence` (0.3333)
and `lexical-overlap` (0.6667); ablations no-preference-training 0.5000,
no-ledger 0.6667, no-world-model 0.8333.  Softmax top-1 ECE on this locked
multi-candidate set is 0.5073 (under-confident; bounded check ≤ 0.55, not a
claim of strong calibration).  Default-off Conductor advisory/rerank
integration never overrides safety dominance or revives rejected candidates.
Full details: [SELECTOR.md](SELECTOR.md), `bench/select/README.md`,
`models/tide-select-v0/MODEL_CARD.md`; commands `make train-selector`,
`make bench-select`, `make selector-demo`, and
`PYTHONPATH=src python3 -m tide.selector audit --model models/tide-select-v0/weights.json --flywheel-dir data/d9_flywheel`.

## Honest limits

These are deterministic pure-stdlib simulator worlds and synthetic templates
with fresh invented payload words — **not** live macOS Accessibility
automation, real Chromium, live microphone capture or real ASR, and not human
transcripts.  Teachers are the existing tiny local stdlib models (sparse linear
feature models, not neural foundation models); nothing is trained or downloaded
by this round.  Latency numbers are best-case compute-time estimators
(`time.process_time_ns`, GC paused, one warm-up, min of five repeats), not
wall-clock latency guarantees.

## Commands

```bash
PYTHONPATH=src python3 -m tide.flywheel sample --out data/d9_flywheel --seed 0
PYTHONPATH=src python3 -m tide.flywheel audit --dir data/d9_flywheel
PYTHONPATH=src python3 -m tide.flywheel stats --dir data/d9_flywheel
PYTHONPATH=src python3 -m tide.flywheel export --in data/d9_flywheel --out data/d9_flywheel/exports
PYTHONPATH=src python3 -m tide.flywheel record --request "open notes" --out /tmp/fw_record
PYTHONPATH=src python3 examples/flywheel_demo.py --json
PYTHONPATH=src:. python3 -m bench.flywheel.run --out bench/flywheel/out
```
