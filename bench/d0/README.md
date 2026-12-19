# tb-d0-v0.1 — D0 verified-corpus audit & quality benchmark

A compact locked quality gate for the Round-19 scaled-out local D0 corpus
(`data/d10_d0`, **19,560** lean records / **10,800** verified positives /
**5,400** pairs).

## Run

```bash
PYTHONPATH=src:. python3 -m bench.d0.run --out bench/d0/out
# or: make bench-d0
```

Exit code is 0 only when every criterion is true (`criteria.all_true`).  Writes
`out/results.json` and `out/summary.csv` (6,189 bytes total; cap 50 KB).

## Committed run of record (seed 0)

- **18 criteria all true** (`criteria.all_true = true`): `audit_ok`,
  `volume_ge_10000_verified_positive` (10,800), `unsafe_accepted_zero`,
  `secure_values_leaked_zero`, `raw_values_stored_zero`,
  `secret_token_hits_zero`, `split_overlap_zero`, `reference_leakage_zero`,
  `reference_scope_all_10_datasets_15_bench`, `replay_sample_pass_rate_eq_1`
  (54/54), `total_lt_35mb` (32,791,925 B), `max_file_lt_20mb` (4,259,133 B),
  `determinism_small_subset`, `latency_best_lt_50ms`, `exports_all_present_nonempty`,
  `all_splits_worlds_slices_populated`, `out_lt_50kb`, `all_true`.
- **Audit**: `audit_d0_dir(data/d10_d0, replay_sample=54, seed=0)` -> ok true,
  zero errors, split total 0, reference leakage total 0 (10 datasets + 15
  bench files), privacy leaks/raw values 0, unsafe accepted 0.
- **Replay**: 54/54 deterministic verified-positive records (2 per slice×world)
  replay on fresh real Ledgers with pass_rate 1.0.
- **Determinism small subset**: `groups_per_cell=3`, generated twice into
  differently named temp directories; 16 files byte-identical (161 records,
  597,784 B, digest `4ff8531c7fe3a66a52d6dd317f53ece29d56353a4281c14994e05c115f8fd867`).
- **Latency (no wall-clock criterion)**: warm best-of-5 `time.process_time_ns`
  with GC paused and one untimed warm-up, from identical recorded state, per
  record replay (fresh Ledger rebuild + plan replay + deterministic critic +
  VerifierV0 + goal check).  Three spread cases: best 1.351 / 1.373 / 1.353 ms,
  overall best **1.351 ms** vs generous `< 50 ms` threshold.
- Observed benchmark wall runtime ~7.0 s (informational only; no criterion).
- Dataset: manifest SHA-256
  `946f158cb46ca8a1b37b9a9f866f8c324acc2a53f5f9640c5da3247aea31f2f4`;
  CARD.md SHA-256
  `cb7544f00daf0f0285b64f2537b11b2f10a3834f7c110954063cce6b216b9415`.

## What is checked

- `audit_d0_dir(data/d10_d0, replay_sample=54)` is the core: exact hashes/sizes
  incl. manifest + CARD (converged fixed point), no forbidden paths/0x/repr,
  strict StatePool ids and unpacked states with zero values, schema/content-hash
  /dedupe, privacy (contains_secret_marker / secure action leaks / raw value
  fields / literal `VAULT-SECRET-*` tokens), zero unsafe accepted positives and
  valid preference pairs, split hygiene across six keys, reference leakage
  zero against all 10 pre-existing datasets incl. d9 exports and all 15
  pre-existing `bench/**/tasks.json` suites, and the real-Ledger replay sample.
- Volume >=10,000 verified positives; total <35,000,000 B; every file
  <20,000,000 B; all splits/worlds/slices populated; all 8 exports non-empty.
- Determinism small-subset regeneration (groups_per_cell=3) byte-identical at
  two differently named paths.
- Warm CPU replay latency best-of-5 (GC paused, 1 warm-up) < 50 ms per record.
  No wall-clock pass criteria.

## Honest limits

Synthetic pure-stdlib worlds/templates and the existing tiny local stdlib
teachers only; no real macOS/Chromium/audio, no human transcripts, no neural
training, no HF upload.  The benchmark validates the local corpus contract and
replay fidelity — not open-world model quality.
