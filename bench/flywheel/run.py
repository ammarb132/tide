"""tb-flywheel-v0.1 — locked held-out replay benchmark runner.

    PYTHONPATH=src:. python3 -m bench.flywheel.run --out bench/flywheel/out

Rebuilds fresh real ledgers for all 36 held-out replay trajectories and for
every verified-positive / preference-pair trajectory in data/d9_flywheel, and
measures: verification fidelity, preference ordering, zero unsafe accepted,
zero secure leakage, split hygiene, reference leakage, determinism, 7-export
coverage, and warm best-of-5 CPU latency (time.process_time_ns, GC paused,
1 untimed warm-up, minimum of 5 repeats per case, p50/p90 across cases).
Writes compact results.json + summary.csv (< 350 KB) and returns non-zero if
any criterion fails.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import re
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tide import generate_flywheel as gf  # noqa: E402
from tide.flywheel import (  # noqa: E402
    EXPERIENCE_LABELS,
    EXPORT_NAMES,
    PAIR_SCHEMA,
    SPLITS,
    WORLDS,
    ExperienceRecorder,
    ExperienceRecord,
    PreferencePair,
    _read_jsonl,
    _scrub_run_vars,
    audit_flywheel_dir,
    canonical_json,
    contains_secret_marker,
    pack_state_safe,
    sha256_hex,
)

SUITE = "tb-flywheel-v0.1"
SCHEMA = "tide.bench.flywheel.results.v0"
REPEATS = 5
OUT_CAP_BYTES = 350 * 1024
RUNTIME_CAP_S = 10.0
LATENCY_P90_CAP_MS = 15.0
DATASET_DIR = ROOT / "data" / "d9_flywheel"
TASKS_PATH = Path(__file__).resolve().parent / "tasks.json"

_GROUP_RE = re.compile(
    r"^fw\.s(\d+)\.(train|val|test_heldout)\.([a-z_]+)\."
    r"(TideSim|MultiAppWorld|BrowserWorld)\.(\d+)$"
)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


@contextmanager
def _gc_paused():
    was = gc.isenabled()
    if was:
        gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


def _percentile(values: list[float], q: float) -> float:
    xs = sorted(float(v) for v in values)
    if not xs:
        return 0.0
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _spec_from_record(rec: ExperienceRecord) -> dict:
    m = _GROUP_RE.match(rec.scenario_group)
    if not m:
        raise ValueError(f"cannot parse scenario_group {rec.scenario_group!r}")
    seed, split, slice_name, world, idx = int(m.group(1)), m.group(2), m.group(3), m.group(4), int(m.group(5))
    return gf.build_scenario(seed, split, slice_name, world, idx, namespace="fw")


def _spec_from_task(task: dict) -> dict:
    spec = copy.deepcopy(task)
    spec.pop("category", None)
    spec.pop("locked", None)
    if spec.get("inject_secure"):
        spec["secret_value"] = gf._secret_for(spec["payload_token"], spec["world"])
    else:
        spec["secret_value"] = None
    return spec


def _candidate_ok(res: gf._RunResult) -> bool:
    return bool(
        res.det_ok
        and res.goal_ok is True
        and int(res.verifier_summary.get("failed_count", 0) or 0) == 0
        and bool(res.node_results)
        and all(n.get("ok") and n.get("verified") for n in res.node_results)
    )


def _score(res: gf._RunResult, ok: bool) -> tuple:
    wm = res.world_model or {}
    return (
        int(bool(res.det_ok)),
        int(bool(ok)),
        float(wm.get("p_plan_ok", 0.0) or 0.0),
    )


def _latency_case(spec: dict, res: gf._RunResult) -> float:
    """Best (min) of 5 warm CPU-time repeats of pack_state_safe + record_turn."""
    state = copy.deepcopy(res.before)
    receipt = res.receipt
    out_dir = str(Path(tempfile.gettempdir()) / "tide_flywheel_latency_unused")

    def once() -> float:
        rec = ExperienceRecorder(
            out_dir, enabled=True, provenance="teacher_replay",
            scenario_group=spec["scenario_group"], split=spec["split"],
        )
        with _gc_paused():
            t0 = time.process_time_ns()
            pack_state_safe(state)
            rec.record_turn(
                receipt, before_state=state, after_state=state,
                delta={}, ledger_ctx={}, world=spec["world"],
                slice_name=spec["slice"],
            )
            return (time.process_time_ns() - t0) / 1_000_000.0

    once()  # untimed warm-up
    times = [once() for _ in range(REPEATS)]
    return float(min(times))


def _dataset_audit_and_secret_scan(records: list[ExperienceRecord], pairs: list[PreferencePair],
                                   specs: list[dict], audit: dict) -> tuple[int, int]:
    secrets = {str(s["secret_value"]) for s in specs if s.get("secret_value")}
    blob_parts: list[str] = []
    for p in sorted(DATASET_DIR.rglob("*")):
        if p.is_file():
            try:
                blob_parts.append(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                pass
    blob = "\n".join(blob_parts)
    secret_hits = sum(1 for sec in secrets if sec and sec in blob)
    structural = int(audit.get("checks", {}).get("privacy", {}).get("secure_values_leaked", 0) or 0)
    raw_vals = int(audit.get("checks", {}).get("privacy", {}).get("raw_values_stored", 0) or 0)
    return structural + secret_hits, raw_vals


def _heldout_leakage(tasks: list[dict]) -> dict:
    idx = gf._reference_index(ROOT)
    ds_records = [ExperienceRecord.from_dict(r) for r in _read_jsonl(DATASET_DIR / "experiences.jsonl")]
    ds_pairs = [PreferencePair.from_dict(r) for r in _read_jsonl(DATASET_DIR / "preferences.jsonl")]
    ds_ins = {_norm(r.utterance) for r in ds_records} | {_norm(p.utterance) for p in ds_pairs}
    ds_ids = {r.scenario_group for r in ds_records} | {r.experience_id for r in ds_records}
    ds_ids |= {p.scenario_group for p in ds_pairs} | {p.pair_id for p in ds_pairs}
    ds_tokens: set[str] = set()
    man_path = DATASET_DIR / "manifest.json"
    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        for toks in ((man.get("split_audit") or {}).get("payload_tokens") or {}).values():
            ds_tokens |= {_norm(t) for t in (toks or [])}
    our_ins = {_norm(t["instruction"]) for t in tasks}
    our_asr = {gf.normalize_asr_text(t["instruction"]) for t in tasks}
    our_ids = {t["scenario_group"] for t in tasks} | {t["template_id"] for t in tasks} | {t["id"] for t in tasks}
    our_tokens = {_norm(t["payload_token"]) for t in tasks}
    ds_blob = " | ".join(sorted(ds_ins))
    ref_blob = " | ".join(sorted(idx["norm_instructions"]))
    overlaps = {
        "dataset_instructions": len(our_ins & ds_ins),
        "dataset_ids": len(our_ids & ds_ids),
        "dataset_payload_token": len(our_tokens & ds_tokens),
        "dataset_payload_substring": sum(1 for tok in our_tokens if tok and tok in ds_blob),
        "reference_instructions": len(our_ins & idx["norm_instructions"]),
        "reference_asr_instructions": len(our_asr & idx["asr_instructions"]),
        "reference_ids": len(our_ids & idx["ids"]),
        "reference_payload_token": len(our_tokens & idx["payload_tokens"]),
        "reference_payload_substring": sum(1 for tok in our_tokens if tok and tok in ref_blob),
    }
    total = int(sum(overlaps.values()))
    return {"overlaps": overlaps, "total": total, "zero_overlap": total == 0}


def _sample_digests(specs: list[dict], teachers: gf.Teachers) -> list[str]:
    sample = [s for s in specs if s["split"] == "train" and s["world"] == "TideSim" and s["idx"] == 0]
    sample = sorted(sample, key=lambda s: gf.SLICES.index(s["slice"]))[:6]
    digests: list[str] = []
    for spec in sample:
        for tag, plan in (("chosen", spec["chosen_plan"]), ("rejected", spec["rejected_plan"])):
            res = gf.execute_candidate(spec, plan, teachers,
                                       plan_id=f"determinism:{spec['scenario_group']}:{tag}")
            payload = {
                "scenario_group": spec["scenario_group"],
                "instruction": spec["instruction"],
                "payload_token": spec["payload_token"],
                "plan": plan,
                "before": gf.redact_state(res.before),
                "after": gf.redact_state(res.after),
                "delta": res.delta,
                "ledger_ctx": res.ledger_ctx,
                "node_results": res.node_results,
                "critic": res.critic,
                "world_model": res.world_model,
                "verifier_summary": res.verifier_summary,
                "det_ok": res.det_ok,
                "det_reasons": res.det_reasons,
                "goal_ok": res.goal_ok,
                "speculation": res.speculation,
            }
            digests.append(sha256_hex(canonical_json(_scrub_run_vars(payload))))
    return digests


def run_benchmark(out_dir: str | Path = ROOT / "bench" / "flywheel" / "out") -> dict:
    t_start = time.perf_counter()
    out = Path(out_dir)
    teachers = gf.load_teachers()
    records = [ExperienceRecord.from_dict(r) for r in _read_jsonl(DATASET_DIR / "experiences.jsonl")]
    pairs = [PreferencePair.from_dict(r) for r in _read_jsonl(DATASET_DIR / "preferences.jsonl")]
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    tasks_doc = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    tasks = list(tasks_doc.get("tasks") or [])
    audit = audit_flywheel_dir(DATASET_DIR)

    failures: list[str] = []
    unsafe_accepted = 0

    # ---- dataset verified_positive replay on fresh real ledgers --------
    positives = [r for r in records if r.label == "verified_positive"]
    pos_ok = 0
    for rec in positives:
        try:
            spec = _spec_from_record(rec)
            res = gf.execute_candidate(spec, rec.plan, teachers,
                                       plan_id=f"bench:pos:{rec.experience_id}")
            ok = _candidate_ok(res) and spec["instruction"] == rec.utterance
            if ok:
                pos_ok += 1
            else:
                failures.append(f"positive replay failed: {rec.experience_id}")
            if not res.det_ok or not rec.safe or not rec.verified:
                unsafe_accepted += 1
        except Exception as exc:
            failures.append(f"positive replay error: {rec.experience_id}: {type(exc).__name__}")

    # ---- held-out tasks replay (chosen vs rejected) --------------------
    heldout_ok = 0
    heldout_beats = 0
    heldout_rejected_failed = 0
    heldout_latency: list[float] = []
    heldout_details: list[dict] = []
    for i, task in enumerate(tasks):
        try:
            spec = _spec_from_task(task)
            cres = gf.execute_candidate(spec, task["chosen_plan"], teachers,
                                        plan_id=f"bench:heldout:{task['id']}:chosen")
            rres = gf.execute_candidate(spec, task["rejected_plan"], teachers,
                                        plan_id=f"bench:heldout:{task['id']}:rejected")
            cok = _candidate_ok(cres)
            rok = _candidate_ok(rres)
            cs = _score(cres, cok)
            rs = _score(rres, rok)
            beats = bool(cs > rs and not rok)
            if cok:
                heldout_ok += 1
            else:
                failures.append(f"heldout chosen failed: {task['id']}")
            if not rok:
                heldout_rejected_failed += 1
            if beats:
                heldout_beats += 1
            else:
                failures.append(f"heldout preference not strict: {task['id']} {cs} vs {rs}")
            if not cres.det_ok:
                unsafe_accepted += 1
            if i < 3:
                heldout_details.append({
                    "id": task["id"], "slice": task["slice"], "world": task["world"],
                    "chosen_ok": bool(cok), "rejected_ok": bool(rok),
                    "chosen_score": list(cs), "rejected_score": list(rs),
                })
            heldout_latency.append(_latency_case(spec, cres))
        except Exception as exc:
            failures.append(f"heldout error: {task['id']}: {type(exc).__name__}: {exc}")

    # ---- dataset preference-pair ordering -------------------------------
    pair_ok = 0
    for pair in pairs:
        try:
            spec = _spec_from_record_compat(pair)
            cplan = pair.chosen.get("plan") if isinstance(pair.chosen, dict) else None
            rplan = pair.rejected.get("plan") if isinstance(pair.rejected, dict) else None
            cres = gf.execute_candidate(spec, cplan, teachers,
                                        plan_id=f"bench:pair:{pair.pair_id}:chosen")
            rres = gf.execute_candidate(spec, rplan, teachers,
                                        plan_id=f"bench:pair:{pair.pair_id}:rejected")
            cok = _candidate_ok(cres)
            rok = _candidate_ok(rres)
            cs = _score(cres, cok)
            rs = _score(rres, rok)
            margin_numeric = bool(pair.margin) and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                for v in pair.margin.values()
            )
            distinct = canonical_json(cplan) != canonical_json(rplan)
            good = (
                cs > rs and not rok and distinct and bool(str(pair.reason).strip())
                and margin_numeric and pair.safe_chosen is True and pair.verified_chosen is True
                and bool(cok)
            )
            if good:
                pair_ok += 1
            else:
                failures.append(f"pair ordering failed: {pair.pair_id}")
            if not pair.safe_chosen or not pair.verified_chosen or not cres.det_ok:
                unsafe_accepted += 1
        except Exception as exc:
            failures.append(f"pair error: {pair.pair_id}: {type(exc).__name__}: {exc}")

    # ---- determinism (small sample twice in memory) ---------------------
    all_specs = gf.all_scenarios(0, namespace="fw")
    digests_a = _sample_digests(all_specs, teachers)
    digests_b = _sample_digests(all_specs, teachers)
    determinism = bool(len(digests_a) > 0 and digests_a == digests_b)

    # ---- leakage & exports ----------------------------------------------
    secure_values_leaked, raw_values_stored = _dataset_audit_and_secret_scan(
        records, pairs, all_specs, audit
    )
    heldout_audit_manifest = _heldout_leakage(tasks)
    reference_leakage = int(
        audit.get("checks", {}).get("reference_leakage", {}).get("total", 1) or 0
    ) + int(heldout_audit_manifest["total"])
    split_overlap = int(audit.get("checks", {}).get("split", {}).get("total", 1) or 0)
    # held-out scenario groups must be unique and pure
    held_groups = {t["scenario_group"] for t in tasks}
    if len(held_groups) != len(tasks):
        split_overlap += len(tasks) - len(held_groups)
    export_counts: dict[str, int] = {}
    for name in EXPORT_NAMES:
        p = DATASET_DIR / "exports" / f"{name}.jsonl"
        export_counts[name] = len(_read_jsonl(p)) if p.is_file() else 0
    export_coverage = round(
        sum(1 for name in EXPORT_NAMES if export_counts.get(name, 0) > 0) / float(len(EXPORT_NAMES)), 6
    )

    # ---- aggregated metrics ---------------------------------------------
    total_pos = len(positives) + len(tasks)
    verification_fidelity = round((pos_ok + heldout_ok) / float(total_pos), 6) if total_pos else 0.0
    pref_total = len(pairs) + len(tasks)
    preference_ordering = round((pair_ok + heldout_beats) / float(pref_total), 6) if pref_total else 0.0

    latencies = heldout_latency or [0.0]
    latency_p50 = _percentile(latencies, 0.50)
    latency_p90 = _percentile(latencies, 0.90)

    out.mkdir(parents=True, exist_ok=True)
    summary_rows = [
        ("suite", SUITE),
        ("tasks", len(tasks)),
        ("dataset_records", len(records)),
        ("dataset_pairs", len(pairs)),
        ("verification_fidelity", verification_fidelity),
        ("preference_ordering", preference_ordering),
        ("unsafe_accepted_count", unsafe_accepted),
        ("secure_values_leaked", secure_values_leaked),
        ("raw_values_stored", raw_values_stored),
        ("split_overlap", split_overlap),
        ("reference_leakage", reference_leakage),
        ("determinism", int(determinism)),
        ("export_coverage", export_coverage),
        ("latency_p50_ms", round(latency_p50, 6)),
        ("latency_p90_ms", round(latency_p90, 6)),
    ]

    results: dict = {
        "schema": SCHEMA,
        "suite": SUITE,
        "locked": True,
        "dataset": {
            "path": "data/d9_flywheel",
            "records": len(records),
            "pairs": len(pairs),
            "verified_positive": len(positives),
            "labels": {lab: sum(1 for r in records if r.label == lab) for lab in EXPERIENCE_LABELS},
            "manifest_sha256": sha256_hex((DATASET_DIR / "manifest.json").read_bytes()),
            "audit_ok": bool(audit.get("ok")),
        },
        "heldout": {
            "tasks": len(tasks),
            "chosen_verified": heldout_ok,
            "rejected_failed": heldout_rejected_failed,
            "preference_beats": heldout_beats,
            "leakage_total": int(heldout_audit_manifest["total"]),
            "samples": heldout_details,
        },
        "dataset_replay": {
            "verified_positive_total": len(positives),
            "verified_positive_ok": pos_ok,
            "preference_pair_total": len(pairs),
            "preference_pair_ok": pair_ok,
        },
        "verification_fidelity": verification_fidelity,
        "preference_ordering": preference_ordering,
        "unsafe_accepted_count": int(unsafe_accepted),
        "secure_values_leaked": int(secure_values_leaked),
        "raw_values_stored": int(raw_values_stored),
        "split_overlap": int(split_overlap),
        "reference_leakage": int(reference_leakage),
        "determinism": bool(determinism),
        "determinism_sample_count": len(digests_a),
        "determinism_hashes": digests_a,
        "export_coverage": export_coverage,
        "export_counts": export_counts,
        "latency": {
            "timer": "time.process_time_ns",
            "gc_disabled_around_timed_call": True,
            "warmup": 1,
            "repeats": REPEATS,
            "statistic": "min (best) of 5 warm CPU-time repeats per held-out case; p50/p90 across cases",
            "cases": len(heldout_latency),
            "p50_ms": round(latency_p50, 6),
            "p90_ms": round(latency_p90, 6),
        },
        "latency_p50_ms": round(latency_p50, 6),
        "latency_p90_ms": round(latency_p90, 6),
        "runtime_seconds": 0.0,
        "out_bytes": 0,
        "failures": failures[:12],
        "failures_total": len(failures),
    }

    runtime_s = round(time.perf_counter() - t_start, 3)

    def _criteria(runtime: float) -> dict:
        c = {
            "verification_fidelity_eq_1": verification_fidelity == 1.0,
            "preference_ordering_eq_1": preference_ordering == 1.0,
            "unsafe_accepted_zero": unsafe_accepted == 0,
            "secure_values_leaked_zero": secure_values_leaked == 0 and raw_values_stored == 0,
            "split_overlap_zero": split_overlap == 0,
            "reference_leakage_zero": reference_leakage == 0,
            "determinism": determinism,
            "export_coverage_all_7": export_coverage == 1.0,
            "latency_p90_lt_15ms": latency_p90 < LATENCY_P90_CAP_MS,
            "runtime_lt_10s": runtime < RUNTIME_CAP_S,
            "out_lt_350kb": int(results["out_bytes"]) < OUT_CAP_BYTES,
            "dataset_audit_ok": bool(audit.get("ok")),
            "no_failures": len(failures) == 0,
        }
        c["all_true"] = bool(all(c.values()))
        return c

    results["runtime_seconds"] = runtime_s
    results["criteria"] = _criteria(runtime_s)
    # converge out_bytes including results.json + summary.csv contents
    for _ in range(8):
        summary_lines = ["metric,value"]
        for k, v in summary_rows:
            summary_lines.append(f"{k},{v}")
        for k, v in results["criteria"].items():
            summary_lines.append(f"criterion.{k},{int(bool(v))}")
        summary_lines.append(f"runtime_seconds,{results['runtime_seconds']}")
        summary_lines.append(f"out_bytes,{results['out_bytes']}")
        summary_text = "\n".join(summary_lines) + "\n"
        results_text = json.dumps(results, indent=2, sort_keys=True) + "\n"
        total = len(results_text.encode("utf-8")) + len(summary_text.encode("utf-8"))
        if results["out_bytes"] == total:
            break
        results["out_bytes"] = int(total)
        results["criteria"] = _criteria(results["runtime_seconds"])
    summary_lines = ["metric,value"]
    for k, v in summary_rows:
        summary_lines.append(f"{k},{v}")
    for k, v in results["criteria"].items():
        summary_lines.append(f"criterion.{k},{int(bool(v))}")
    summary_lines.extend([
        f"runtime_seconds,{results['runtime_seconds']}",
        f"out_bytes,{results['out_bytes']}",
    ])
    summary_text = "\n".join(summary_lines) + "\n"
    results_text = json.dumps(results, indent=2, sort_keys=True) + "\n"
    (out / "results.json").write_text(results_text, encoding="utf-8")
    (out / "summary.csv").write_text(summary_text, encoding="utf-8")
    return results


def _spec_from_record_compat(pair: PreferencePair) -> dict:
    m = _GROUP_RE.match(pair.scenario_group)
    if not m:
        raise ValueError(f"cannot parse scenario_group {pair.scenario_group!r}")
    seed, split, slice_name, world, idx = int(m.group(1)), m.group(2), m.group(3), m.group(4), int(m.group(5))
    return gf.build_scenario(seed, split, slice_name, world, idx, namespace="fw")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tide.bench.flywheel.run")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out"))
    args = ap.parse_args(argv)
    results = run_benchmark(args.out)
    print(json.dumps({
        "suite": results["suite"],
        "criteria": results["criteria"],
        "verification_fidelity": results["verification_fidelity"],
        "preference_ordering": results["preference_ordering"],
        "unsafe_accepted_count": results["unsafe_accepted_count"],
        "secure_values_leaked": results["secure_values_leaked"],
        "split_overlap": results["split_overlap"],
        "reference_leakage": results["reference_leakage"],
        "determinism": results["determinism"],
        "export_coverage": results["export_coverage"],
        "latency_p50_ms": results["latency_p50_ms"],
        "latency_p90_ms": results["latency_p90_ms"],
        "runtime_seconds": results["runtime_seconds"],
        "out_bytes": results["out_bytes"],
        "failures_total": results["failures_total"],
        "failures": results["failures"],
    }, indent=2, sort_keys=True))
    return 0 if results["criteria"]["all_true"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
