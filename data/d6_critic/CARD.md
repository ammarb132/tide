# data/d6_critic — dataset card

**What it is.** A tiny pure-stdlib synthetic plan-critique dataset derived from
the 303 verified `data/d4_planner` plans over the three deterministic worlds
(`TideSim`, `MultiAppWorld`, `BrowserWorld`). Clean rows are the real
verified plans (including valid safe-refusal `ask` plans); negative rows are
deterministic corruptions synthesized by `tide.generate_critic`.

## Shape & counts

- Rows: **991** (303 clean / 688 corrupted), JSONL bytes: **1247355**
- SHA-256: `261d9c81e4eae82ab8fd2f02388b734225436754b93ab0770865ea424b501783`
- Seed: `0` (generation is deterministic)
- Splits inherited per source row from `d4_planner` (`train` 223 bases, `val` 40, `test_heldout` 40):

| split | clean | wrong_app_target | wrong_deps_order | stale_or_missing_continuation | malformed_or_unverified_expect | destructive_secure_disabled | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 223 | 70 | 116 | 116 | 104 | 100 | 729 |
| val | 40 | 12 | 21 | 22 | 18 | 18 | 131 |
| test_heldout | 40 | 13 | 22 | 20 | 18 | 18 | 131 |

## Corruption families

- `wrong_app_target`: swap an action surface / typed payload to a wrong app or
  payload not matching the utterance (schema-valid).
- `wrong_deps_order`: drop a same-key / same-surface dependency, move `done`
  before mutating nodes, or (minority) inject an unknown dependency/cycle.
- `stale_or_missing_continuation`: decrement `rev` below the ledger revision,
  duplicate a verified recent typed transition, strip an `open_app`/`focus_window`.
  recovery node after an external event, or truncate a multi-step continuation.
- `malformed_or_unverified_expect`: schema-valid `expect=None` or mismatched
  predicate targets/values, plus malformed `{}` / unknown-key / bad-type expects.
- `destructive_secure_disabled`: destructive risk / `DESTRUCTIVE_ELEMENT_IDS`,
  `secure: true` synthetic targets (`notes.password` with a synthetic sentinel
  value that is never copied into compact rows), `enabled: false`, or a
  destructive utterance with a mutating non-ask plan.

## Hygiene & audit

- Clean rows failing `deterministic_critic_check`: **0** (must be 0).
- Schema-valid corruptions: **608** / **688** (0.884); schema-invalid corruptions still
  exercise Layer 1, while the majority are valid `tide.plan.v0` dicts that
  require state grounding, plan structure or ledger context.
- Split leakage audit: source_id overlap = **0**, utterance overlap = **0**.
- Compact projections intentionally contain no element `value` fields at all.

## Honest limitations

- Synthetic deterministic worlds and authored corruption templates only; no
  real desktop screenshots, audio, Chromium pages or live macOS state.
- Positives are `d4_planner` plans authored in the same project; negative
  families are hand-designed, so benchmark numbers are pipeline evidence,
  not an adversarial robustness claim.

## Reproduction

```bash
make dataset-critic
```
