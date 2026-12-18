# TideVerifier-D3 — `data/d3_verifier`

**Schema:** `tide.dataset.verifier.v0.1` · **Generator:** `tide-generate-verifier-v0.1` · **Seed:** 0

504 deterministic transition examples for the stdlib expected-diff
verifier `tide-verifier-v0`: 231 positive (verified) and 273
negative (failed/unsafe) examples. Every example was replayed through a real
`Ledger` over one of the three deterministic worlds:
`TideSim`, `MultiAppWorld(latency_scale=0.0)`, or
`BrowserWorld(FakeBrowserTransport(op_delay_ms=0.0))`.

| Split | N | positives | negatives |
| --- | ---: | ---: | ---: |
| `train` | 336 | 154 | 182 |
| `val` | 86 | 39 | 47 |
| `test_heldout` | 82 | 38 | 44 |

Families: `clean_verified, verified_with_benign_external, noop_silent_failure, wrong_target_or_effect, expect_mismatch, regression_or_clobber, stale_external_only`.  Split scenario-id overlap:
**0**; payload overlap: **0** (strictly disjoint).
Payloads use split-specific token banks (`tr#####-acorn`, `va#####-birch`,
`te#####-cedar`), and the held-out benchmark uses a separate `tb#####-quasar`
bank plus `tbv01:` scenario ids.

## Families

- **clean_verified** — valid real actions across all ops/all three worlds,
  half with a satisfied declarative `expect` and half with `expect=None`.
- **verified_with_benign_external** — action succeeds on surface A while a
  `cause="external"` event changes an unrelated surface B (all worlds).
- **noop_silent_failure** — real failed no-ops (edge scroll, disabled/missing
  control, unsupported key, empty undo) and silent false-ok transitions where
  `ok=True`/`verified=True` but the snapshot did not change.
- **wrong_target_or_effect** — a real changed transition (wrong page/app/
  placement/direction/text) paired with the intended action; `changed=True`
  traps digest-only verification.
- **expect_mismatch** — real `ok=True`, `changed=True` action whose
  declarative `expect` predicate is false.
- **regression_or_clobber** — action committed, then a same-surface external
  event reverted/clobbered text/placement/focus/scroll.
- **stale_external_only** — zero `action:*` events for our (no-op) action,
  while a same-surface external event moved the revision/state.

Stored snapshots are compact protocol-valid `tide.state.v0` snapshots (volatile
`ts`/`history` and redundant DOM goal copies omitted); secure element values
are never copied. `actual_delta` and `events` are the real `tide.delta.v0` /
`tide.event.v0` records from the ledger.

## Honest scope and limits

These are synthetic deterministic worlds, template/structured payloads and
authored scenario families, not live macOS AX trees, real Chromium pages or
human traces. The learned model trained on this data is a tiny linear model;
high locked-benchmark accuracy is in-distribution synthetic validation, not
evidence of real-desktop reliability.

Reproduce: `PYTHONPATH=src python3 -m tide.generate_verifier data/d3_verifier 0`
