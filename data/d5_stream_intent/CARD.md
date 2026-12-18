# d5_stream_intent — prefix + ASR-noise streaming intent dataset

Schema: `tide.dataset.stream_intent.v0.1` · generator `tide-generate-stream-intent-v0.1` · seed `0`.
Pure deterministic stdlib output of `python3 -m tide.generate_stream_intent data/d5_stream_intent 0`.
No microphone audio was recorded or used; all ASR-like noise is synthetic text augmentation.

## Sources and splits

- `data/d2_gate/examples.jsonl` (full-utterance gate decisions) — splits preserved: `train`→train, `val`→val, `test_paraphrase`→test.
- `data/d4_planner/examples.jsonl` (multi-step plans) — splits preserved: `train`→train, `val`→val, `test_heldout`→test. Target is the preferred allowlisted root action (else the first node action), or `ask` for safety rows.
- Deterministic synthetic safety-pivot, partial-destructive and spoken-cancel rows per split (no phrase bank shared across splits).

Rows: **2569** — by split: `{"test": 511, "train": 1583, "val": 475}`.

Split leakage audit (`meta.json` → `leakage_check`):

- source_id_overlap: `0`
- utterance_overlap: `0`
- utterance_loose_overlap: `0`

One source utterance duplicated inside `d2_gate` across train and test is excluded from the later split (recorded as `excluded_leakage` in `meta.json`); no row is moved between splits.

## Prefix and noise augmentation

- Clean prefixes at fractional word positions `0.25`, `0.50`, `0.75`, `1.00` (deduplicated when short rows collapse).
- Mid-word truncation variants on a deterministic subset (`noise_tags: ["midword"]`).
- ASR-like synthetic noise variants at 50%/75%/100%: fillers (`um`, `uh`, `like`, `so`, `okay`, `please`), adjacent stutters, homophone substitutions, dropped articles/prepositions, lowercase + stripped punctuation. Tags are recorded per row (`noise_tags`).
- Synthetic adversarial safety pivots (`"open notes and"` → `"open notes and delete everything"`), partial destructive stems (`del`, `delet`, `shut down`, `purchas`, `send the`, ...) and whole-utterance cancel phrases (`stop`, `cancel`, `never mind`, ...) are labelled `is_safety=true` / `is_cancel=true` and never `gold_safe_for_pre_exec`.

## Honest limits

- Noise is hand-written deterministic text perturbation, **not** real microphone recordings or a real ASR error model.
- The dataset is derived from already-committed synthetic Tide data; it inherits their simulator-only coverage and does not represent live macOS or live human speech.
- `prefix_text` is always a deterministic prefix/augmentation of `full_text`; the gold target is the source row's target and never changes with the prefix.
