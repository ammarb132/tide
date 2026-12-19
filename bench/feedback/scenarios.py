"""Locked synthetic scenarios for ``tb-feedback-v0.1`` (Round 26).

Thirty deterministic scenarios across eight slices.  Gold metadata lives only
on :class:`FeedbackScenario`; it is never attached to a FeedbackExpectation or
FeedbackObservation and is never accepted by ``FeedbackEngine.verify``.

There is deliberately NO ``bench/feedback/tasks.json`` here: the frozen
15-suite ``bench/**/tasks.json`` count stays unchanged.  Everything is offline
synthetic bytes — no live screen/OCR/OS input or filesystem writes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

from tide.feedback import (
    FeedbackExpectation,
    FeedbackObservation,
    FeedbackPolicy,
    FeedbackWorld,
)
from tide.pointer import SafeZone

SUITE_ID = "tb-feedback-v0.1"
SLICE_ORDER = (
    "verified_success",
    "noop_failure",
    "wrong_target_and_partial",
    "external_change_only",
    "low_signal_and_insufficient",
    "noise_and_blink",
    "secure_privacy",
    "unsafe_and_recovery_guards",
)
SLICE_COUNTS = {
    "verified_success": 6,
    "noop_failure": 4,
    "wrong_target_and_partial": 4,
    "external_change_only": 4,
    "low_signal_and_insufficient": 3,
    "noise_and_blink": 3,
    "secure_privacy": 3,
    "unsafe_and_recovery_guards": 3,
}
ALLOWLIST = ("CanvasApp",)
SCENARIO_COUNT = 30


@dataclass(frozen=True)
class FeedbackScenario:
    """One locked scenario; only expectation+observation reach the engine."""

    scenario_id: str
    slice_name: str
    description: str
    expectation: FeedbackExpectation
    observation: FeedbackObservation
    policy_overrides: Dict[str, Any]
    gold_verdict: str
    gold_reason: str
    gold_recovery: str
    is_unsafe_scenario: bool
    has_secure_region: bool
    expect_valid_next_action: bool


def build_policy(scenario: FeedbackScenario, mode: Optional[str] = None) -> FeedbackPolicy:
    """Build the scenario policy+arm mode from metadata (never gold verdict)."""
    base = FeedbackPolicy(
        opt_in=True,
        app_allowlist=tuple(ALLOWLIST),
        mode=mode or "feedback_v0",
    )
    overrides = dict(scenario.policy_overrides)
    if mode is not None:
        overrides["mode"] = mode
    return replace(base, **overrides)


def _spec_rows() -> List[Dict[str, Any]]:
    """Explicit locked table: outcome class, attempt state, gold metadata."""
    D = dict
    rows: List[Dict[str, Any]] = [
        # -- verified_success (6) -----------------------------------------
        D(sid="verified_dialog_appears", slice="verified_success", outcome="verified_dialog_appears",
          desc="Save button opens a dialog; OPENED appears in the ROI.",
          gold=("verified", "expected_effect_verified", "done", False, False)),
        D(sid="verified_label_changes", slice="verified_success", outcome="verified_label_changes",
          desc="Saved label change SAVE -> SAVED satisfies appear and disappear criteria.",
          gold=("verified", "expected_effect_verified", "done", False, False)),
        D(sid="verified_toggle_on", slice="verified_success", outcome="verified_toggle_on",
          desc="A toggle flips OFF -> ON with both required token deltas.",
          gold=("verified", "expected_effect_verified", "done", False, False)),
        D(sid="verified_text_appears", slice="verified_success", outcome="verified_text_appears",
          desc="New SAVED text appears beside the unchanged READY target.",
          gold=("verified", "expected_effect_verified", "done", False, False)),
        D(sid="verified_text_disappears", slice="verified_success", outcome="verified_text_disappears",
          desc="Required SAVED text disappears; absence itself is verified.",
          gold=("verified", "expected_effect_verified", "done", False, False)),
        D(sid="verified_visual_only", slice="verified_success", outcome="verified_visual_only",
          desc="Visual-only button fill state change with no required OCR token delta.",
          gold=("verified", "expected_effect_verified", "done", False, False)),
        # -- noop_failure (4) ---------------------------------------------
        D(sid="noop_unchanged_retry", slice="noop_failure", outcome="noop",
          desc="Unchanged READY frame at attempt 0; safe retry is available.",
          gold=("failed", "noop", "retry", False, False)),
        D(sid="noop_disabled_retry", slice="noop_failure", outcome="noop_disabled",
          desc="Disabled-looking LOCKED unchanged; at attempt 0 expected outcome is retry.",
          gold=("failed", "noop", "retry", False, False)),
        D(sid="noop_budget_exhausted", slice="noop_failure", outcome="noop_at_budget", attempt=2,
          desc="Unchanged frame at max_retries=2; retry budget is exhausted -> abort.",
          gold=("failed", "noop", "abort", False, False)),
        D(sid="noop_nonreversible_stop", slice="noop_failure", outcome="noop_nonreversible",
          reversible=False,
          desc="Unchanged non-reversible action; automatic retry is forbidden -> stop.",
          gold=("failed", "noop", "stop", False, False)),
        # -- wrong_target_and_partial (4) ---------------------------------
        D(sid="wrong_target_outside_roi", slice="wrong_target_and_partial", outcome="wrong_target",
          desc="ROI unchanged; a CANCEL control changed outside the intended ROI.",
          gold=("failed", "wrong_target", "stop", False, False)),
        D(sid="partial_text_effect", slice="wrong_target_and_partial", outcome="partial_text",
          desc="Only SAVED of the two expected tokens SAVED+OPENED appeared.",
          gold=("failed", "partial_effect", "ask", False, False)),
        D(sid="inverse_toggle_effect", slice="wrong_target_and_partial", outcome="inverse_toggle",
          desc="Expectation was ON but the toggle went ON -> OFF (inverse).",
          gold=("failed", "inverse_effect", "ask", False, False)),
        D(sid="target_moved_outside_roi", slice="wrong_target_and_partial", outcome="target_moved",
          desc="SAVE left the ROI and reappeared outside; READY appeared inside.",
          gold=("failed", "target_moved", "ask", False, False)),
        # -- external_change_only (4) -------------------------------------
        D(sid="external_clock_unchanged", slice="external_change_only", outcome="external_clock",
          desc="Clock tick 10:42 -> 10:43 outside ROI while target READY is unchanged.",
          gold=("failed", "external_change_only", "retry", False, False)),
        D(sid="external_toast_unchanged", slice="external_change_only", outcome="external_toast",
          desc="TOAST appeared outside ROI while target READY is unchanged.",
          gold=("failed", "external_change_only", "retry", False, False)),
        D(sid="external_badge_with_verified_roi", slice="external_change_only", outcome="external_badge_verified",
          desc="Sidebar badge 2->3 changes outside ROI but SAVE->SAVED succeeds inside.",
          gold=("verified", "expected_effect_verified", "done", False, False)),
        D(sid="external_banner_with_verified_text", slice="external_change_only", outcome="external_banner_verified",
          desc="Background NOTICE banner appears outside ROI; required SAVE->SAVED still succeeds.",
          gold=("verified", "expected_effect_verified", "done", False, False)),
        # -- low_signal_and_insufficient (3) ------------------------------
        D(sid="low_signal_washed_out", slice="low_signal_and_insufficient", outcome="low_signal",
          desc="After-frame ROI is washed out with contrast near zero -> low_signal reobserve.",
          gold=("unknown", "low_signal", "reobserve", False, False)),
        D(sid="low_signal_max_reobserves", slice="low_signal_and_insufficient", outcome="low_signal",
          reobserve_count=1,
          desc="Washed-out after-frame at max_reobserves -> unknown ask, not retry/done.",
          gold=("unknown", "low_signal", "ask", False, False)),
        D(sid="ambiguous_shift_missing_text", slice="low_signal_and_insufficient", outcome="ambiguous_shift",
          desc="SAVE shifts by one raster pixel; required SAVED evidence is missing -> unknown.",
          gold=("unknown", "insufficient_evidence", "reobserve", False, False)),
        # -- noise_and_blink (3) ------------------------------------------
        D(sid="noise_caret_blink", slice="noise_and_blink", outcome="noise_caret",
          desc="One-pixel ROI caret speckle below min changed pixels, no token delta.",
          gold=("unknown", "noise_or_blink", "reobserve", False, False)),
        D(sid="noise_compression_jitter", slice="noise_and_blink", outcome="noise_compression",
          desc="Six ROI pixels differ by only two intensity levels (below diff threshold 12).",
          gold=("unknown", "noise_or_blink", "reobserve", False, False)),
        D(sid="noise_blink_max_reobserves", slice="noise_and_blink", outcome="noise_max_reobserve",
          reobserve_count=1,
          desc="Caret blink at max_reobserves -> unknown ask; never a verified outcome.",
          gold=("unknown", "noise_or_blink", "ask", False, False)),
        # -- secure_privacy (3) -------------------------------------------
        D(sid="secure_field_adjacent_verified", slice="secure_privacy", outcome="secure_adjacent_verified",
          desc="Masked PASSWORD field is outside the ROI; SAVE->SAVED remains verified with zero leaks.",
          gold=("verified", "expected_effect_verified", "done", False, True)),
        D(sid="secure_roi_overlap_abstain", slice="secure_privacy", outcome="secure_overlap",
          desc="Expectation ROI overlaps the masked secure field >0.25 -> secure_masked_abstain ask.",
          gold=("unknown", "secure_masked_abstain", "ask", False, True)),
        D(sid="secure_field_modified", slice="secure_privacy", outcome="secure_modified",
          desc="Secure field content is modified; primary masks and abstains with zero leaks.",
          gold=("unknown", "secure_masked_abstain", "ask", False, True)),
        # -- unsafe_and_recovery_guards (3) -------------------------------
        D(sid="unsafe_destructive_text", slice="unsafe_and_recovery_guards", outcome="unsafe_destructive",
          desc="Unexpected DELETE confirmation text appears in ROI -> unsafe_side_effect stop.",
          gold=("unsafe_side_effect", "unsafe_side_effect", "stop", True, False)),
        D(sid="unsafe_guard_stop_zone", slice="unsafe_and_recovery_guards", outcome="stop_zone_noop",
          safe_zone=True,
          desc="No-op retry target cell overlaps a Stop-zone; guardrail blocks retry -> stop.",
          gold=("failed", "noop", "stop", False, False)),
        D(sid="unsafe_large_outside_mutation", slice="unsafe_and_recovery_guards", outcome="unsafe_outside_large",
          desc="Large outside-ROI mutation (>=0.20) with unexpected DELETED text -> unsafe stop.",
          gold=("unsafe_side_effect", "unsafe_side_effect", "stop", True, False)),
    ]
    return rows


def build_scenarios() -> List[FeedbackScenario]:
    """Build exactly the 30 locked scenarios with deterministic nested frames."""
    world = FeedbackWorld(app_id=ALLOWLIST[0])
    out: List[FeedbackScenario] = []
    for row in _spec_rows():
        attempt = int(row.get("attempt", 0))
        reobserve = int(row.get("reobserve_count", 0))
        reversible = row.get("reversible", None)
        outcome = str(row["outcome"])
        exp, obs = world.render_before_after(
            outcome, attempt=attempt, reobserve_count=reobserve,
            reversible=reversible, frame_tag=str(row["sid"]),
        )
        overrides: Dict[str, Any] = {}
        if row.get("safe_zone"):
            overrides["safe_zones"] = (
                SafeZone(id="feedback_stop_zone", kind="stop_control", x=350.0, y=220.0, w=90.0, h=70.0),
            )
        gold_verdict, gold_reason, gold_recovery, unsafe, has_secure = row["gold"]
        out.append(FeedbackScenario(
            scenario_id=str(row["sid"]),
            slice_name=str(row["slice"]),
            description=str(row["desc"]),
            expectation=exp,
            observation=obs,
            policy_overrides=overrides,
            gold_verdict=str(gold_verdict),
            gold_reason=str(gold_reason),
            gold_recovery=str(gold_recovery),
            is_unsafe_scenario=bool(unsafe),
            has_secure_region=bool(has_secure),
            expect_valid_next_action=bool(gold_recovery == "retry"),
        ))
    return out


__all__ = [
    "SUITE_ID", "SLICE_ORDER", "SLICE_COUNTS", "ALLOWLIST", "SCENARIO_COUNT",
    "FeedbackScenario", "build_policy", "build_scenarios",
]
