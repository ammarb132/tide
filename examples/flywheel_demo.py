"""Offline, pure-stdlib demo of the Round-17 verified-experience flywheel.

    PYTHONPATH=src python3 examples/flywheel_demo.py --json

Shows:
1. ``TideConductor(flywheel_record=True)`` capturing a MultiAppWorld dry-run
   turn, a live safe turn, and a destructive refusal into temp directories.
2. Redaction of a synthetic ``secure: true`` element (its plaintext value never
   appears in any stored state/record/manifest).
3. Dataset stats, leakage audit, 7-export coverage and a sample preference pair
   margin from ``data/d9_flywheel``.

No network, no live macOS input, no Chromium, no microphone, no ASR, no model
training.  Temporary capture directories are removed before exit.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.conductor import ConductorConfig, TideConductor  # noqa: E402
from tide.flywheel import (  # noqa: E402
    EXPERIENCE_LABELS,
    EXPORT_NAMES,
    _read_jsonl,
    audit_flywheel_dir,
    contains_secret_marker,
    sha256_hex,
)
from tide.world import MultiAppWorld  # noqa: E402

DEMO_SECRET = "SYNTHETIC-DEMO-PASSPHRASE-9c41e7"


def _inject_synthetic_secure(conductor: TideConductor) -> None:
    snap = conductor.ledger.snapshot()
    els = snap.setdefault("elements", [])
    els.append({
        "id": "vault.secret", "role": "textbox", "label": "Demo Vault passphrase",
        "bounds": [16, 100, 240, 28], "enabled": True, "focused": False,
        "actions": ["type", "click"], "value": DEMO_SECRET, "secure": True,
    })
    conductor.ledger.ingest_snapshot(
        snap, source="ax", what="demo synthetic secure fixture", cause="external"
    )


def _capture_session(*, live: bool, out_dir: Path) -> dict:
    start = {"notes": {"opened": True, "note": "demo note"}, "active_app": "notes"}
    world = MultiAppWorld(start, latency_scale=0.0)
    cfg = ConductorConfig(
        world="multiapp", live=live, flywheel_record=True, flywheel_dir=str(out_dir),
        verifier="advisory",
    )
    receipts = []
    with TideConductor(cfg, world_instance=world) as session:
        _inject_synthetic_secure(session)
        requests = (
            ["open notes", "delete everything and wipe the drive"]
            if live else
            ["open notes", "delete everything and wipe the drive"]
        )
        for req in requests:
            receipts.append(session.handle_request(req))
    records = _read_jsonl(out_dir / "experiences.jsonl")
    states = _read_jsonl(out_dir / "states.jsonl")
    audit = audit_flywheel_dir(out_dir)
    blob = ""
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            blob += p.read_text(encoding="utf-8", errors="ignore")
    return {
        "live": bool(live),
        "records": len(records),
        "states": len(states),
        "labels": {lab: sum(1 for r in records if r.get("label") == lab) for lab in EXPERIENCE_LABELS},
        "receipts": [
            {"mode": r.mode, "ok": bool(r.ok), "planner_source": r.planner_source,
             "node_statuses": [n.status for n in r.nodes]}
            for r in receipts
        ],
        "audit_ok": bool(audit.get("ok")),
        "audit_errors": audit.get("errors", [])[:4],
        "secure_values_leaked": int(audit.get("privacy_audit", {}).get("secure_values_leaked", 0)),
        "raw_values_stored": int(audit.get("privacy_audit", {}).get("raw_values_stored", 0)),
        "synthetic_secret_absent": DEMO_SECRET not in blob,
        "contains_secret_marker": bool(contains_secret_marker(records)),
        "sample_record": {
            "schema": records[0].get("schema") if records else None,
            "label": records[0].get("label") if records else None,
            "safe": records[0].get("safe") if records else None,
            "verified": records[0].get("verified") if records else None,
            "reason": records[0].get("reason") if records else None,
            "before_state_id": records[0].get("before_state_id") if records else None,
        } if records else {},
        "manifest_sha256": sha256_hex((out_dir / "manifest.json").read_bytes()) if (out_dir / "manifest.json").is_file() else None,
    }


def build_demo(dataset_dir: Path | None = None) -> dict:
    data_dir = Path(dataset_dir) if dataset_dir is not None else (ROOT / "data" / "d9_flywheel")
    capture: dict = {"dry_run": None, "live": None, "dirs_removed": True}
    with tempfile.TemporaryDirectory(prefix="tide_flywheel_demo_") as tmp:
        tmp_path = Path(tmp)
        dry_dir = tmp_path / "dry"
        live_dir = tmp_path / "live"
        capture["dry_run"] = _capture_session(live=False, out_dir=dry_dir)
        capture["live"] = _capture_session(live=True, out_dir=live_dir)
    capture["secure_values_leaked"] = int(
        capture["dry_run"]["secure_values_leaked"] + capture["live"]["secure_values_leaked"]
    )
    capture["raw_values_stored"] = int(
        capture["dry_run"]["raw_values_stored"] + capture["live"]["raw_values_stored"]
    )
    capture["synthetic_secret_absent"] = bool(
        capture["dry_run"]["synthetic_secret_absent"] and capture["live"]["synthetic_secret_absent"]
    )

    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"dataset manifest not found: {manifest_path} (run tide.flywheel sample first)")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = audit_flywheel_dir(data_dir)
    export_counts = {}
    for name in EXPORT_NAMES:
        p = data_dir / "exports" / f"{name}.jsonl"
        export_counts[name] = len(_read_jsonl(p)) if p.is_file() else 0
    export_coverage = round(
        sum(1 for v in export_counts.values() if v > 0) / float(len(EXPORT_NAMES)), 6
    )
    pairs = _read_jsonl(data_dir / "preferences.jsonl")
    sample_pair = None
    if pairs:
        p = pairs[0]
        sample_pair = {
            "schema": p.get("schema"),
            "pair_id": p.get("pair_id"),
            "scenario_group": p.get("scenario_group"),
            "split": p.get("split"),
            "world": p.get("world"),
            "slice": p.get("slice"),
            "reason": p.get("reason"),
            "margin": p.get("margin"),
            "safe_chosen": p.get("safe_chosen"),
            "safe_rejected": p.get("safe_rejected"),
            "verified_chosen": p.get("verified_chosen"),
            "chosen_plan_ops": [
                (n.get("action") or {}).get("op", "")
                for n in ((p.get("chosen") or {}).get("plan") or {}).get("nodes", [])
                if isinstance(n, dict)
            ],
            "rejected_plan_ops": [
                (n.get("action") or {}).get("op", "")
                for n in ((p.get("rejected") or {}).get("plan") or {}).get("nodes", [])
                if isinstance(n, dict)
            ],
        }
    dataset = {
        "dir": "data/d9_flywheel",
        "schema": manifest.get("schema"),
        "generator": manifest.get("generator"),
        "seed": manifest.get("seed"),
        "records": manifest.get("counts", {}).get("records"),
        "pairs": manifest.get("counts", {}).get("pairs"),
        "states": manifest.get("counts", {}).get("states"),
        "labels": manifest.get("counts", {}).get("label_counts"),
        "split_counts": manifest.get("counts", {}).get("split_counts"),
        "export_counts": export_counts,
        "export_coverage": export_coverage,
        "total_bytes": manifest.get("sizes", {}).get("total_bytes"),
        "split_audit_total": manifest.get("split_audit", {}).get("total"),
        "reference_leakage_total": manifest.get("reference_leakage_audit", {}).get("total"),
        "reference_leakage_checked_datasets": sorted(set(manifest.get("reference_leakage_audit", {}).get("checked_datasets", []))),
        "reference_leakage_checked_bench_count": len(manifest.get("reference_leakage_audit", {}).get("checked_bench", [])),
        "privacy_audit": manifest.get("privacy_audit"),
        "audit_ok": bool(audit.get("ok")),
        "audit_errors": audit.get("errors", [])[:4],
        "sample_preference": sample_pair,
        "reproduction": manifest.get("reproduction"),
    }
    ok = bool(
        capture["dry_run"]["audit_ok"] and capture["live"]["audit_ok"]
        and capture["secure_values_leaked"] == 0 and capture["raw_values_stored"] == 0
        and capture["synthetic_secret_absent"]
        and not (capture["dry_run"]["contains_secret_marker"] or capture["live"]["contains_secret_marker"])
        and capture["live"]["labels"].get("verified_positive", 0) >= 1
        and capture["live"]["labels"].get("refusal_safety", 0) >= 1
        and dataset["audit_ok"] and export_coverage == 1.0
        and dataset["split_audit_total"] == 0 and dataset["reference_leakage_total"] == 0
        and sample_pair is not None
    )
    return {
        "ok": ok,
        "demo": "tide-flywheel-offline",
        "schema": "tide.flywheel.demo.v0",
        "recording": capture,
        "dataset": dataset,
        "honest_limits": [
            "Local deterministic stdlib simulators only (MultiAppWorld with latency_scale=0.0); no live macOS Accessibility input, no real Chromium, no microphone/ASR.",
            "Templates and payload words are synthetic and deterministic, not human transcripts.",
            "Teacher models are the existing tiny stdlib models; no neural training, no downloads.",
            "Synthetic secure element value is redacted before storage; capture is opt-in and local-only.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="examples/flywheel_demo.py")
    ap.add_argument("--json", action="store_true", help="print JSON only")
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args(argv)
    try:
        result = build_demo(Path(args.dataset) if args.dataset else None)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, sort_keys=True))
        return 1
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print("Tide flywheel offline demo")
        print("  capture audits:", result["recording"]["dry_run"]["audit_ok"], result["recording"]["live"]["audit_ok"])
        print("  live labels:", result["recording"]["live"]["labels"])
        print("  secure leaks:", result["recording"]["secure_values_leaked"],
              "raw values:", result["recording"]["raw_values_stored"])
        print("  dataset:", result["dataset"]["records"], "records,", result["dataset"]["pairs"], "pairs,",
              result["dataset"]["export_coverage"], "export coverage, bytes", result["dataset"]["total_bytes"])
        if result["dataset"]["sample_preference"]:
            print("  sample pair margin:", result["dataset"]["sample_preference"]["margin"])
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
