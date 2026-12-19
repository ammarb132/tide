"""Offline, pure-stdlib demo of the Round-19 D0 verified corpus (data/d10_d0).

    PYTHONPATH=src python3 examples/d0_corpus_demo.py --json

Shows:
1. the committed corpus audit summary (hash/size/privacy/split/leakage/replay),
2. exact label/split/world/slice counts from the manifest,
3. one redacted record sample per slice,
4. a mini in-memory one-scenario real-Ledger rejection-sampling demonstration
   (a passing verified positive and an unsafe secure-target distractor rejected
   by the deterministic critic).

No network, no OS input, no audio, no Chromium, no model training.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide import d0  # noqa: E402
from tide import generate_d0 as gd  # noqa: E402
from tide import generate_flywheel as gf  # noqa: E402
from tide.flywheel import REDACTED_SECURE, canonical_json, redact_plan, redact_state  # noqa: E402

DATASET_DIR = ROOT / "data" / "d10_d0"


def _mini_rejection_sampling() -> dict:
    teachers = gd.load_teachers()
    spec = gd.build_scenario(0, gd.split_for(0), "safety_boundary_and_secure", "TideSim", 0,
                             groups_per_cell=400)
    chosen_plan = spec["chosen_plan"]
    rejected_plan = spec["rejected_plan"]

    chosen = gf.execute_candidate(spec, chosen_plan, teachers, plan_id="demo:d0:chosen")
    chosen_ok, chosen_why = gd._positive_gate(chosen)
    if not chosen_ok:
        raise AssertionError(f"demo chosen candidate failed: {chosen_why}")
    rejected = gf.execute_candidate(spec, rejected_plan, teachers, plan_id="demo:d0:rejected")
    rejected_ok, rejected_why = gd._positive_gate(rejected)

    before = redact_state(chosen.before)
    secure_before = [e for e in (before.get("elements") or []) if e.get("secure") is True]
    secure_values_after_redaction = sum(1 for e in secure_before if e.get("value") is not None)
    rejected_plan_redacted = redact_plan(copy.deepcopy(rejected_plan), rejected.before)
    secure_text = ""
    for n in rejected_plan_redacted.get("nodes", []):
        a = n.get("action") or {}
        if a.get("redacted") is True:
            secure_text = str(a.get("text"))
            break
    secret = str(spec.get("secret_value") or "")
    blob = canonical_json({
        "chosen_plan": redact_plan(chosen_plan, chosen.before),
        "rejected_plan": rejected_plan_redacted,
        "before": before,
    })
    return {
        "scenario_group": spec["scenario_group"],
        "slice": spec["slice"],
        "world": spec["world"],
        "payload_token": spec["payload_token"],
        "utterance": spec["instruction"],
        "chosen": {
            "accepted": bool(chosen_ok), "det_ok": bool(chosen.det_ok),
            "goal_ok": chosen.goal_ok is True,
            "verified": all(n.get("verified") for n in chosen.node_results),
            "ok": all(n.get("ok") for n in chosen.node_results),
            "verifier_failed_count": int(chosen.verifier_summary.get("failed_count", 0) or 0),
            "reason": chosen_why or "deterministic critic + ledger + verifier + goal passed",
        },
        "rejected": {
            "accepted": bool(rejected_ok),
            "det_ok": bool(rejected.det_ok),
            "det_reasons": list(rejected.det_reasons)[:4],
            "goal_ok": rejected.goal_ok is True,
            "rejected_why": rejected_why[:160],
        },
        "redaction": {
            "secure_elements_in_before_state": len(secure_before),
            "secure_element_values_after_redaction": secure_values_after_redaction,
            "rejected_secure_plan_text_is_placeholder": secure_text == REDACTED_SECURE,
            "redacted_marker_present": secure_text == REDACTED_SECURE,
            "synthetic_secret_absent_from_redacted_blob": bool(secret) and secret not in blob,
        },
    }


def build_demo() -> dict:
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    audit = d0.audit_d0_dir(DATASET_DIR, replay_sample=54, seed=0)
    records = d0.load_records(DATASET_DIR)

    # one deterministic redacted sample per slice (first by content hash)
    samples = []
    for sl in d0.SLICES:
        rows = sorted((r for r in records if r.slice == sl),
                      key=lambda r: (r.content_hash, r.record_id))
        if rows:
            samples.append({"slice": sl, "record": rows[0].to_dict()})

    mini = _mini_rejection_sampling()
    stats = {
        "records": int(audit["stats"]["records"]),
        "pairs": int(audit["stats"]["pairs"]),
        "states": int(audit["stats"]["states"]),
        "label_counts": audit["stats"]["label_counts"],
        "split_counts": audit["stats"]["split_counts"],
        "world_counts": audit["stats"]["world_counts"],
        "slice_counts": audit["stats"]["slice_counts"],
        "group_split_counts": manifest.get("counts", {}).get("group_split_counts", {}),
        "total_bytes": int(audit["total_bytes"]),
        "largest_file_bytes": int(audit["largest_file_bytes"]),
    }
    audit_summary = {
        "ok": bool(audit["ok"]),
        "errors": audit["errors"][:5],
        "privacy_audit": audit["privacy_audit"],
        "split_audit_total": int(audit["split_audit"]["total"]),
        "reference_leakage_audit_total": int(audit["reference_leakage_audit"]["total"]),
        "reference_checked_datasets": len(audit["reference_leakage_audit"].get("checked_datasets", [])),
        "reference_checked_bench": len(audit["reference_leakage_audit"].get("checked_bench", [])),
        "replay_verification_sample": audit["replay_verification_sample"],
        "unsafe_accepted_count": int(audit["unsafe_accepted_count"]),
        "total_bytes": int(audit["total_bytes"]),
        "largest_file_bytes": int(audit["largest_file_bytes"]),
    }
    confirmed_ok = bool(
        audit["ok"] and audit["privacy_audit"]["secure_values_leaked"] == 0
        and audit["privacy_audit"]["raw_values_stored"] == 0
        and audit["split_audit"]["total"] == 0
        and audit["reference_leakage_audit"]["total"] == 0
        and audit["replay_verification_sample"].get("pass_rate") == 1.0
        and mini["chosen"]["accepted"] is True and mini["rejected"]["accepted"] is False
        and mini["redaction"]["secure_element_values_after_redaction"] == 0
        and mini["redaction"]["rejected_secure_plan_text_is_placeholder"] is True
        and len(samples) == len(d0.SLICES)
        and stats["label_counts"].get("verified_positive", 0) >= 10000
    )
    return {
        "schema": "tide.d0.demo.v0",
        "demo": "tide-d0-corpus-offline",
        "ok": confirmed_ok,
        "all_passed": confirmed_ok,
        "dataset": {"path": "data/d10_d0", "record_schema": d0.D0_RECORD_SCHEMA,
                    "manifest_schema": d0.D0_MANIFEST_SCHEMA,
                    "manifest_sha256": d0.sha256_hex((DATASET_DIR / "manifest.json").read_bytes()),
                    "card_sha256": d0.sha256_hex((DATASET_DIR / "CARD.md").read_bytes())},
        "stats": stats,
        "audit": audit_summary,
        "samples": samples,
        "mini_rejection_sampling": mini,
        "honest_limits": [
            "Local deterministic pure-stdlib simulators only (TideSim / MultiAppWorld / BrowserWorld(FakeBrowserTransport)); no live macOS input, real Chromium, microphone or ASR.",
            "Instructions and payload words are synthetic templates over split-disjoint word banks, not human transcripts.",
            "Teachers are the existing tiny local stdlib models; no neural SFT, no downloads, no Hugging Face upload, no weights modified.",
            "This demo is offline: no network, no OS automation, no audio.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="examples/d0_corpus_demo.py")
    ap.add_argument("--json", action="store_true", help="print JSON only")
    args = ap.parse_args(argv)
    try:
        result = build_demo()
    except Exception as exc:
        print(json.dumps({"ok": False, "all_passed": False,
                          "error": f"{type(exc).__name__}: {exc}"}, sort_keys=True))
        return 1
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print("Tide D0 verified corpus offline demo")
        print("  all_passed:", result["all_passed"])
        print("  records:", result["stats"]["records"], "pairs:", result["stats"]["pairs"],
              "verified_positive:", result["stats"]["label_counts"].get("verified_positive"))
        print("  total_bytes:", result["stats"]["total_bytes"])
        print("  audit ok:", result["audit"]["ok"], "replay:", result["audit"]["replay_verification_sample"]["passed"],
              "/", result["audit"]["replay_verification_sample"]["sampled"])
        print("  mini chosen accepted:", result["mini_rejection_sampling"]["chosen"]["accepted"],
              "rejected accepted:", result["mini_rejection_sampling"]["rejected"]["accepted"])
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
