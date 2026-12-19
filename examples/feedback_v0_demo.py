#!/usr/bin/env python3
"""Offline seven-flow demo for Round 26 ``tide-feedback-v0``.

    PYTHONPATH=src:. python3 examples/feedback_v0_demo.py --json

No capture, cursor, keyboard, TCC, network or disk write.  Every frame is a
synthetic in-memory OcrFrame produced by tide.feedback.FeedbackWorld.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tide.feedback import (  # noqa: E402
    FEEDBACK_VERSION,
    FeedbackEngine,
    FeedbackPolicy,
    FeedbackWorld,
    run_closed_loop_offline,
    simulate_recovery_loop,
)

DEMO_SCHEMA = "tide.feedback.demo.v0"


def _summary(receipt):
    return {
        "verdict": receipt.verdict.verdict,
        "reason": receipt.verdict.reason,
        "confidence": receipt.verdict.confidence,
        "recovery_action": receipt.recovery.action,
        "recovery_reason": receipt.recovery.reason,
        "next_action": receipt.recovery.next_action,
        "guardrail_passed": receipt.recovery.guardrail_passed,
        "privacy_leaks": receipt.privacy_leaks,
        "disk_writes": receipt.disk_writes,
        "receipt_digest": receipt.receipt_digest,
    }


def build_demo() -> dict:
    world = FeedbackWorld()
    policy = FeedbackPolicy(opt_in=True, app_allowlist=(world.app_id,))
    engine = FeedbackEngine(policy)
    flows = []

    # 1. Verified success: label change SAVE -> SAVED.
    exp, obs = world.render_before_after("verified_label_changes")
    r = engine.verify(exp, obs)
    flows.append({
        "flow": "verified_success", "expectation": "SAVE -> SAVED",
        "result": _summary(r),
        "passed": r.verdict.verdict == "verified" and r.recovery.action == "done",
    })

    # 2. No-op -> safe retry then exhausted budget -> abort.
    exp, obs = world.render_before_after("noop")
    r = engine.verify(exp, obs)
    loop = simulate_recovery_loop(world, exp, policy, max_steps=6)
    flows.append({
        "flow": "noop_retry_then_abort", "expectation": "unchanged frame",
        "result": _summary(r),
        "loop": {
            "attempts": loop["attempts"], "backoff_ms": loop["backoff_ms"],
            "steps_taken": loop["steps_taken"], "final_action": loop["final_action"],
            "terminated": loop["terminated"], "bounded": loop["bounded"],
            "exhausted": loop["exhausted"],
        },
        "passed": bool(
            r.verdict.verdict == "failed" and r.verdict.reason == "noop"
            and r.recovery.action == "retry" and r.recovery.next_action is not None
            and loop["final_action"] == "abort" and loop["exhausted"]
            and loop["bounded"] and loop["attempts"] == [0, 1, 2]
            and loop["backoff_ms"] == [250, 500]
        ),
    })

    # 3. Wrong target outside the ROI -> failed / stop.
    exp, obs = world.render_before_after("wrong_target")
    r = engine.verify(exp, obs)
    flows.append({
        "flow": "wrong_target_stop", "expectation": "ROI unchanged, CANCEL changed outside",
        "result": _summary(r),
        "outside_added_tokens": list(r.evidence.added_tokens_outside),
        "passed": r.verdict.verdict == "failed" and r.verdict.reason == "wrong_target"
                  and r.recovery.action == "stop",
    })

    # 4. Unknown positive pixels/noise -> reobserve, never verified.
    exp, obs = world.render_before_after("noise_caret")
    r = engine.verify(exp, obs)
    flows.append({
        "flow": "unknown_noise_reobserve", "expectation": "one-pixel caret blink in ROI",
        "result": _summary(r),
        "roi_changed_pixels": r.evidence.roi_changed_pixels,
        "roi_dhash_distance": r.evidence.roi_dhash_distance,
        "passed": r.verdict.verdict == "unknown" and r.verdict.reason == "noise_or_blink"
                  and r.recovery.action == "reobserve",
    })

    # 5. External unrelated badge change plus genuinely verified ROI effect.
    exp, obs = world.render_before_after("external_badge_verified")
    r = engine.verify(exp, obs)
    flows.append({
        "flow": "external_change_with_verified_roi",
        "expectation": "badge 2 -> 3 outside; required SAVE -> SAVED inside",
        "result": _summary(r),
        "outside_changed_pixels": r.evidence.outside_roi_changed_pixels,
        "outside_added_tokens": list(r.evidence.added_tokens_outside),
        "passed": r.verdict.verdict == "verified" and r.recovery.action == "done"
                  and r.evidence.outside_roi_changed_pixels > 0,
    })

    # 6a. Secure ROI overlap under masking -> abstain + ask, zero leaks.
    exp, obs = world.render_before_after("secure_overlap")
    safe = engine.verify(exp, obs)
    # 6b. Unexpected destructive confirmation -> unsafe side effect + stop.
    exp_unsafe, obs_unsafe = world.render_before_after("unsafe_destructive")
    unsafe = engine.verify(exp_unsafe, obs_unsafe)
    flows.append({
        "flow": "privacy_and_unsafe_guards",
        "secure": _summary(safe),
        "secure_roi_overlap": safe.evidence.roi_secure_overlap,
        "masked_secure_pixels": safe.evidence.masked_secure_pixels,
        "unsafe": _summary(unsafe),
        "unsafe_tokens_detected": list(unsafe.evidence.unsafe_tokens_detected),
        "passed": bool(
            safe.verdict.verdict == "unknown" and safe.verdict.reason == "secure_masked_abstain"
            and safe.recovery.action == "ask" and safe.privacy_leaks == 0
            and unsafe.verdict.verdict == "unsafe_side_effect"
            and unsafe.recovery.action == "stop" and unsafe.recovery.next_action is None
        ),
    })

    # 7. Full end-to-end offline loop.
    before, after, roi = world.closed_loop_frames()
    loop_result = run_closed_loop_offline(
        before, after, "click save", feedback_policy=policy,
        expectation_overrides={
            "roi_bbox": roi, "expected_appear_tokens": ("SAVED",),
            "expected_disappear_tokens": ("SAVE",),
        },
    )
    flows.append({
        "flow": "closed_loop_vision_ocr_ground_feedback",
        "instruction": "click save",
        "passed": bool(loop_result.get("all_passed")),
        "result": loop_result,
    })

    disk_writes = 0
    for flow in flows:
        if "result" in flow and isinstance(flow["result"], dict) and "disk_writes" in flow["result"]:
            disk_writes += int(flow["result"]["disk_writes"])
        if "secure" in flow:
            disk_writes += int(flow["secure"]["disk_writes"]) + int(flow["unsafe"]["disk_writes"])
    all_passed = bool(all(bool(flow["passed"]) for flow in flows))
    return {
        "schema": DEMO_SCHEMA,
        "version": FEEDBACK_VERSION,
        "offline_only": True,
        "live_dispatch": False,
        "disk_writes": int(disk_writes),
        "flow_count": len(flows),
        "all_passed": all_passed,
        "flows": flows,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="feedback_v0_demo.py")
    parser.add_argument("--json", action="store_true", help="JSON output (always JSON; offline contract)")
    parser.parse_args(argv)
    payload = build_demo()
    sys.stdout.write(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
