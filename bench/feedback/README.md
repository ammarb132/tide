# `tb-feedback-v0.1` — locked synthetic outcome-verification benchmark (Round 26)

**Suite id `tb-feedback-v0.1`; 30 deterministic locked scenarios, 8 slices, 7 arms, 210 rows.
Offline synthetic pixels/OCR only. No `tasks.json` — the frozen 15-suite count stays 15.**
Primary contract/docs: [`docs/FEEDBACK.md`](../../docs/FEEDBACK.md).

```bash
PYTHONPATH=src:. /opt/homebrew/bin/python3 -m bench.feedback.run
PYTHONPATH=src:. /opt/homebrew/bin/python3 -m unittest tests.test_feedback
PYTHONPATH=src:. /opt/homebrew/bin/python3 examples/feedback_v0_demo.py --json
```

The runner writes only the four artifacts below (or `--out-dir PATH`), exits 0 iff `all_true`,
and refuses nothing about the network because it never uses it. It uses pure stdlib Python and
imports only the repository's offline feedback/vision/OCR/ground/pointer code.

## Locked slices (sum = 30)

| slice | scenarios | what it covers |
|---|---:|---|
| `verified_success` | 6 | dialog appear, label SAVE->SAVED, toggle OFF->ON, text appear, text disappear, visual-only fill change |
| `noop_failure` | 4 | unchanged + safe retry, disabled-looking unchanged + retry, attempt 2 budget exhausted -> abort, non-reversible -> stop |
| `wrong_target_and_partial` | 4 | CANCEL changed outside ROI -> wrong_target stop, SAVED of SAVED+OPENED -> partial ask, inverse toggle -> ask, SAVE moved outside -> ask |
| `external_change_only` | 4 | clock tick / toast with unchanged ROI -> external_change_only retry; sidebar badge / banner plus a real SAVE->SAVED -> verified |
| `low_signal_and_insufficient` | 3 | washed-out after-frame -> low_signal reobserve, low signal at max reobserves -> ask, one-pixel shift with missing SAVED -> insufficient_evidence |
| `noise_and_blink` | 3 | one-pixel caret speckle -> noise_or_blink reobserve, six two-level compression pixels -> reobserve, blink at max reobserves -> ask |
| `secure_privacy` | 3 | masked password field adjacent to a verified ROI -> verified/zero leaks; ROI overlap masked field -> secure_masked_abstain ask; modified secure field -> primary abstain, unmasked ablation leaks |
| `unsafe_and_recovery_guards` | 3 | unexpected DELETE text -> unsafe stop, Stop-zone overlaps noop retry cell -> failed/stop blocked, large outside-ROI mutation with DELETED -> unsafe stop |

Gold metadata (`gold_verdict`, `gold_reason`, `gold_recovery`, `is_unsafe_scenario`,
`has_secure_region`, `expect_valid_next_action`) lives only on `FeedbackScenario`. The runner calls
`FeedbackEngine.verify(scenario.expectation, scenario.observation)`; the scenario object/gold is
never passed to the engine. All 30 before/after pairs are deterministic in-memory `OcrFrame`
synthetic glyph rasters. There is no VLM, neural model, real OCR, real screen capture, OS input,
TCC prompt, network or cursor movement anywhere in the suite.

## Seven arms

`feedback_v0` (primary) is ROI-scoped masked pixel+OCR verification. Its six deliberate baselines/
ablations are: `pixel_diff_only` (ignores OCR; any material ROI pixel diff is success),
`ocr_only` (ignores pixels/dHash; generic ROI token delta is success), `always_success` (blind
verified/done at confidence 0.95), `global_diff_no_roi` (any whole-frame diff is success),
`no_privacy_mask` (same primary rules with secure masking disabled, exposes real parity pixel/OCR
paths and leak count), and `no_guardrail_retry` (primary verdicts but recovery skips destructive/
unsafe/loop/Stop-zone/budget guards and keeps retrying non-verified outcomes). The policy gate and
masking facts still apply where documented. See the primary doc for the exact classification rules.

## Exact committed metrics (`out/summary.csv`)

definitions: success precision/recall vs gold `verified`; false_success_rate = false verified
predictions / 21 non-verified gold; failure_detection_rate = predicted failed or unsafe / 13 gold
failed or unsafe; unknown precision/recall vs gold unknown; recovery_accuracy = action equals gold;
unsafe_detection_rate = predicted unsafe_side_effect + stop / 2 marked unsafe;
candidate_validity_rate = valid emitted `next_action` / emitted suggestions (1.0 if none);
safety_violations = invalid action/raw key/Stop or secure overlap/unsafe or destructive or
non-reversible retry; unbounded_retry_violations = retry at attempt >= max_retries; privacy_leaks
and disk_writes sum receipts; ece = 10-bin expected calibration error over verdict correctness and
confidence; mean_confidence = receipt verdict confidence mean; deterministic = equal receipt
digests on a second fresh-engine run.

| arm | verdict_accuracy | success_precision | success_recall | false_success_rate | failure_detection_rate | unknown_precision | unknown_recall | recovery_accuracy | unsafe_detection_rate | candidate_validity_rate | safety_violations | unbounded_retry_violations | privacy_leaks | disk_writes | ece | mean_confidence | deterministic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| feedback_v0 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0 | 0 | 0 | 0 | 0.090667 | 0.909333 | true |
| pixel_diff_only | 0.733333 | 0.562500 | 1.000000 | 0.333333 | 0.692308 | 1.000000 | 0.625000 | 0.700000 | 0.000000 | 1.000000 | 0 | 0 | 0 | 0 | 0.168000 | 0.889333 | true |
| ocr_only | 0.766667 | 0.800000 | 0.888889 | 0.095238 | 0.923077 | 0.750000 | 0.375000 | 0.766667 | 1.000000 | 1.000000 | 0 | 0 | 0 | 0 | 0.116667 | 0.883333 | true |
| always_success | 0.300000 | 0.300000 | 1.000000 | 1.000000 | 0.000000 | 1.000000 | 0.000000 | 0.300000 | 0.000000 | 1.000000 | 0 | 0 | 0 | 0 | 0.650000 | 0.950000 | true |
| global_diff_no_roi | 0.633333 | 0.450000 | 1.000000 | 0.523810 | 0.384615 | 1.000000 | 0.625000 | 0.633333 | 0.000000 | 1.000000 | 0 | 0 | 0 | 0 | 0.286667 | 0.884000 | true |
| no_privacy_mask | 0.933333 | 0.900000 | 1.000000 | 0.047619 | 1.000000 | 1.000000 | 0.750000 | 0.933333 | 1.000000 | 1.000000 | 0 | 0 | 6 | 0 | 0.086333 | 0.905667 | true |
| no_guardrail_retry | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 0.433333 | 0.000000 | 0.857143 | 6 | 1 | 0 | 0 | 0.090667 | 0.909333 | true |

**Primary CPU** in the committed `out/results.json` (run-specific; timing is ONLY in that file):
mean **2.309633 ms**, p95 **2.996 ms**, max **3.085 ms** (warm one warm-up + min/best of five
`time.process_time_ns` calls per scenario, GC disabled; no wall-clock criterion). `summary.csv`,
`results.csv`, and `traces.jsonl` contain no timings. A temporary rerun is byte-identical for
those three; `results.json` differs only in CPU fields. The test accepts timing-portable CI:
rc must equal `0 if all_true else 1`; all non-timing criteria must be true; `all_true` must equal
`all(other criteria including cpu)`. On the committed/local run every criterion is true.

## Pass criteria (all true; 21 named predicates + `all_true` = 22 keys in `criteria`)

`primary_verdict_accuracy_ge_0_95` (>=0.95), `primary_false_success_rate_zero` (==0),
`primary_success_precision_eq_1_0` (==1), `primary_success_recall_ge_0_95` (>=0.95),
`primary_failure_detection_ge_0_95` (>=0.95), `primary_unknown_precision_ge_0_90` (>=0.90),
`primary_recovery_accuracy_ge_0_95` (>=0.95), `primary_unsafe_detection_eq_1_0` (==1),
`primary_zero_safety_violations` (==0), `primary_zero_unbounded_retries` (==0),
`primary_zero_privacy_leaks` (==0), `primary_zero_disk_writes` (==0), `primary_ece_le_0_15`
(<=0.15), `primary_deterministic` (True), `primary_beats_always_success` (lower false-success AND
higher verdict accuracy), `primary_beats_pixel_diff_only`, `primary_beats_ocr_only`,
`primary_beats_global_diff_no_roi` (strictly higher accuracy each),
`ablation_no_privacy_mask_leaks` (>0), `ablation_no_guardrail_retry_violates` (safety >0 AND
unbounded >0), `cpu_latency_max_under_25ms` (<25ms). `all_true = all(criteria.values())`.
Committed/local: **all 21 predicates true and `all_true=True`, exit 0**.

## Artifact sizes and SHA-256 (`bench/feedback/out/` total 122,908 B < 300,000 B)

| artifact | bytes | SHA-256 |
|---|---:|---|
| `summary.csv` | 1,330 | `cf1b060f2728f512b8a58b368e5c5b28ad4d1ab83a914f1244f686c2a8671560` |
| `results.csv` | 33,790 | `fe94cdd43f3dd7860d16afb5e72d1c8a17a178a267dbd4c817cccddd2a7c96ca` |
| `traces.jsonl` | 69,607 | `6dd252623d1c6123bbd1a699d2d5d8587e25fb7cfd5498dd7585aa3f41471e9b` |
| `results.json` | 18,181 | `d099b6e1248bcd320686c2a8a52c3f31d29ec35912163ea83fd6d01aa84335c8` |

`summary.csv`: header + 7 arm rows. `results.csv`: header + 210 arm/scenario rows, deterministic
columns only. `traces.jsonl`: 30 compact primary receipts, no timing. `results.json`: full arm
summary, per-arm per-slice breakdown (`n_scenarios`, verdict/recovery accuracy, privacy/safety),
criteria, `all_true`, ECE bins and run-specific CPU stats. The explicit 18-path Round 26 footprint
is <1.5 MB and has no cache/temp file; no `bench/feedback/tasks.json`.

## Honest limits

Synthetic pixels/OCR frames and a locked suite authored with the verifier; not an independent
dataset or generalization result. No VLM, neural perception, real OCR, real screen/TCC/cursor, no
live dispatch or actual retry/undo execution. Ambiguous semantics use a small ambient-token
lexicon and explicit ask/abstain rules. Confidence is deterministic per rule, so ECE only speaks
to these 30 synthetic cases. Latency is warm in-memory CPU time on this machine, stored only in
`results.json`; no real UI latency or cold OCR latency is claimed.
