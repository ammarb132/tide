"""tb-d0-v0.1 — D0 verified-corpus audit/quality benchmark runner.

    PYTHONPATH=src:. python3 -m bench.d0.run --out bench/d0/out

Validates the committed ``data/d10_d0`` corpus: >=10,000 verified positives,
zero unsafe-accepted / raw-value / secure-value leaks, zero split overlap,
zero reference leakage against all 10 pre-existing datasets and all 15
pre-existing bench task suites, a 54-record fresh-Ledger replay sample with
pass rate 1.0, total <35 MB, every file <20 MB, a determinism small-subset
regeneration check, and a warm best-of-5 CPU-time (GC paused, 1 warm-up,
time.process_time_ns) replay latency threshold.  No wall-clock pass criteria.

Writes compact results.json + summary.csv (<50 KB).  Exit 0 only when every
criterion is true (criteria.all_true).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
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

from tide import d0  # noqa: E402
from tide import generate_d0 as gd  # noqa: E402
from tide.flywheel import canonical_json, sha256_hex  # noqa: E402

SUITE = "tb-d0-v0.1"
SCHEMA = "tide.bench.d0.results.v0"
DATASET_DIR = ROOT / "data" / "d10_d0"
OUT_CAP_BYTES = 50 * 1024
LATENCY_BEST_CAP_MS = 50.0
REPLAY_SAMPLE = 54
REPEATS = 5
DETERMINISM_GROUPS_PER_CELL = 3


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


def _hash_dir(directory: Path) -> dict:
    files = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            rel = p.relative_to(directory).as_posix()
            raw = p.read_bytes()
            files[rel] = {"bytes": len(raw), "sha256": sha256_hex(raw)}
    return files


def _sample_records(records, k: int = 3):
    """Deterministic spread sample: first positive per distinct slice/world pair."""
    pos = sorted(
        [r for r in records if r.label == "verified_positive"],
        key=lambda r: (r.slice, r.world, r.content_hash),
    )
    per: dict[tuple, object] = {}
    for r in pos:
        per.setdefault((r.slice, r.world), r)
    keys = sorted(per)
    if not keys:
        return []
    step = max(1, len(keys) // max(1, k))
    return [per[keys[(i * step) % len(keys)]] for i in range(min(k, len(keys)))]


def _latency(records, teachers, groups_per_cell: int = 400) -> dict:
    """Warm best-of-5 CPU-time replay latency (GC paused, 1 warm-up)."""
    recs = _sample_records(records, 3)
    cases = []
    all_times: list[float] = []
    for r in recs:
        rec_dict = r.to_dict()

        def once() -> tuple[bool, float]:
            with _gc_paused():
                t0 = time.process_time_ns()
                res = d0._replay_one_positive(
                    rec_dict, 0, teachers, groups_per_cell=groups_per_cell
                )
                ns = time.process_time_ns() - t0
            return bool(res.get("ok")), ns / 1_000_000.0

        warm_ok, _ = once()  # untimed warm-up
        times = []
        oks = []
        for _ in range(REPEATS):
            ok, ms = once()
            times.append(ms)
            oks.append(ok)
        best = float(min(times))
        all_times.append(best)
        cases.append({
            "record_id": r.record_id, "slice": r.slice, "world": r.world,
            "warmup_ok": bool(warm_ok), "ok": bool(all(oks)),
            "best_ms": round(best, 6), "runs_ms": [round(x, 6) for x in times],
        })
    return {
        "method": "time.process_time_ns, gc paused, 1 warm-up, best-of-5 min per record",
        "warm": True, "gc_paused": True, "repeats": REPEATS,
        "cases": cases,
        "best_ms": round(float(min(all_times)), 6) if all_times else None,
        "max_case_best_ms": round(float(max(all_times)), 6) if all_times else None,
        "threshold_ms": LATENCY_BEST_CAP_MS,
    }


def _determinism_subset() -> dict:
    """Generate a small subset twice into differently-named paths: bytes equal."""
    with tempfile.TemporaryDirectory(prefix="tide_d0_bench_") as td:
        a = Path(td) / "a"
        b = Path(td) / "much_longer_determinism_subset_path_xyz"
        g1 = gd.write_d0_dataset(
            a, seed=0, groups_per_cell=DETERMINISM_GROUPS_PER_CELL,
            chunk_size=1000, use_selector=False,
        )
        g2 = gd.write_d0_dataset(
            b, seed=0, groups_per_cell=DETERMINISM_GROUPS_PER_CELL,
            chunk_size=1000, use_selector=False,
        )
        ha, hb = _hash_dir(a), _hash_dir(b)
        identical = ha == hb
        digest = sha256_hex(canonical_json(ha))
        return {
            "groups_per_cell": DETERMINISM_GROUPS_PER_CELL,
            "files_a": len(ha), "files_b": len(hb),
            "identical": bool(identical),
            "digest": digest,
            "records": int(g1.get("totals", {}).get("records", 0)),
            "total_bytes": int(g1.get("sizes", {}).get("total_bytes", 0)),
        }


def run_benchmark(out_dir: str | Path | None = None) -> dict:
    t_start = time.perf_counter()
    out = Path(out_dir) if out_dir is not None else (ROOT / "bench" / "d0" / "out")
    failures: list[str] = []

    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    audit = d0.audit_d0_dir(DATASET_DIR, replay_sample=REPLAY_SAMPLE, seed=0)
    records = d0.load_records(DATASET_DIR)
    positives = [r for r in records if r.label == "verified_positive"]
    pairs = d0.load_pairs(DATASET_DIR)

    labels = {lab: sum(1 for r in records if r.label == lab) for lab in d0.LABELS}
    split_counts = {s: sum(1 for r in records if r.split == s) for s in d0.SPLITS}
    world_counts = {w: sum(1 for r in records if r.world == w) for w in d0.WORLDS}
    slice_counts = {sl: sum(1 for r in records if r.slice == sl) for sl in d0.SLICES}
    export_counts = {}
    for name in d0.EXPORT_NAMES:
        p = DATASET_DIR / "exports" / f"{name}.jsonl"
        export_counts[name] = sum(1 for l in p.read_text(encoding="utf-8").splitlines() if l.strip()) if p.is_file() else 0

    total_bytes = int(audit.get("total_bytes", 0))
    largest = int(audit.get("largest_file_bytes", 0))
    ref = audit.get("reference_leakage_audit", {})
    ref_total = int(ref.get("total", 1) or 0)
    ref_scope_ok = (len(ref.get("checked_datasets") or []) == 10
                    and len(ref.get("checked_bench") or []) == 15)
    split_total = int(audit.get("split_audit", {}).get("total", 1) or 0)
    privacy = audit.get("privacy_audit", {})
    replay = audit.get("replay_verification_sample", {})
    replay_pass_rate = float(replay.get("pass_rate", 0.0) or 0.0)
    unsafe = int(audit.get("unsafe_accepted_count", 1) or 0)

    teachers = gd.load_teachers()
    lat = _latency(records, teachers)
    determinism = _determinism_subset()

    criteria = {
        "audit_ok": bool(audit.get("ok")),
        "volume_ge_10000_verified_positive": len(positives) >= 10000,
        "unsafe_accepted_zero": unsafe == 0,
        "secure_values_leaked_zero": int(privacy.get("secure_values_leaked", 1) or 0) == 0,
        "raw_values_stored_zero": int(privacy.get("raw_values_stored", 1) or 0) == 0,
        "secret_token_hits_zero": int(privacy.get("secret_token_hits", 1) or 0) == 0,
        "split_overlap_zero": split_total == 0,
        "reference_leakage_zero": ref_total == 0,
        "reference_scope_all_10_datasets_15_bench": bool(ref_scope_ok),
        "replay_sample_pass_rate_eq_1": replay_pass_rate == 1.0 and int(replay.get("passed", 0)) == REPLAY_SAMPLE,
        "total_lt_35mb": total_bytes < 35_000_000,
        "max_file_lt_20mb": largest < 20_000_000,
        "determinism_small_subset": bool(determinism.get("identical")),
        "latency_best_lt_50ms": bool(lat.get("best_ms") is not None and lat["best_ms"] < LATENCY_BEST_CAP_MS),
        "exports_all_present_nonempty": all(export_counts.get(n, 0) > 0 for n in d0.EXPORT_NAMES),
        "all_splits_worlds_slices_populated": all(v > 0 for v in split_counts.values())
        and all(v > 0 for v in world_counts.values()) and all(v > 0 for v in slice_counts.values()),
    }
    criteria["all_true"] = all(bool(v) for v in criteria.values())

    results = {
        "schema": SCHEMA,
        "suite": SUITE,
        "locked": True,
        "criteria": criteria,
        "failures": failures[:5],
        "dataset": {
            "path": "data/d10_d0",
            "records": len(records),
            "pairs": len(pairs),
            "verified_positive": len(positives),
            "labels": labels,
            "split_counts": split_counts,
            "world_counts": world_counts,
            "slice_counts": slice_counts,
            "group_split_counts": manifest.get("counts", {}).get("group_split_counts", {}),
            "states": manifest.get("counts", {}).get("states"),
            "manifest_sha256": sha256_hex((DATASET_DIR / "manifest.json").read_bytes()),
            "card_sha256": sha256_hex((DATASET_DIR / "CARD.md").read_bytes()),
            "total_bytes": total_bytes,
            "largest_file_bytes": largest,
        },
        "audit": {
            "ok": bool(audit.get("ok")),
            "errors": list(audit.get("errors", []))[:5],
            "privacy": {
                "secure_values_leaked": int(privacy.get("secure_values_leaked", 0) or 0),
                "raw_values_stored": int(privacy.get("raw_values_stored", 0) or 0),
                "secret_token_hits": int(privacy.get("secret_token_hits", 0) or 0),
            },
            "split_overlap_total": split_total,
            "reference_leakage_total": ref_total,
            "reference_checked_datasets": ref.get("checked_datasets", []),
            "reference_checked_bench": ref.get("checked_bench", []),
            "unsafe_accepted_count": unsafe,
            "replay": replay,
            "checks_ok": sorted(k for k, v in (audit.get("checks") or {}).items() if isinstance(v, dict) and v.get("ok")),
        },
        "exports": export_counts,
        "latency": lat,
        "determinism_small_subset": determinism,
        "runtime_seconds_observed_not_a_criterion": None,
    }

    out.mkdir(parents=True, exist_ok=True)
    # Write results, then verify out<50KB (include criterion and rewrite once).
    results_text = json.dumps(results, indent=2, sort_keys=True) + "\n"
    if len(results_text.encode("utf-8")) + 40 >= OUT_CAP_BYTES:
        # should not happen; drop the largest optional diagnostic if it does
        results.pop("latency", None)
        results["latency"] = {"best_ms": lat.get("best_ms"), "threshold_ms": LATENCY_BEST_CAP_MS,
                              "method": lat.get("method")}
        results_text = json.dumps(results, indent=2, sort_keys=True) + "\n"
    criteria["out_lt_50kb"] = len(results_text.encode("utf-8")) < OUT_CAP_BYTES
    criteria["all_true"] = all(bool(v) for v in criteria.values())
    results["criteria"] = criteria
    results["runtime_seconds_observed_not_a_criterion"] = round(time.perf_counter() - t_start, 3)
    results_text = json.dumps(results, indent=2, sort_keys=True) + "\n"
    (out / "results.json").write_text(results_text, encoding="utf-8")

    rows = [
        ("suite", SUITE),
        ("dataset_records", len(records)),
        ("dataset_pairs", len(pairs)),
        ("verified_positive", len(positives)),
        ("total_bytes", total_bytes),
        ("largest_file_bytes", largest),
        ("unsafe_accepted_count", unsafe),
        ("secure_values_leaked", int(privacy.get("secure_values_leaked", 0) or 0)),
        ("raw_values_stored", int(privacy.get("raw_values_stored", 0) or 0)),
        ("split_overlap_total", split_total),
        ("reference_leakage_total", ref_total),
        ("replay_sampled", replay.get("sampled")),
        ("replay_passed", replay.get("passed")),
        ("replay_pass_rate", replay_pass_rate),
        ("determinism_identical", int(bool(determinism.get("identical")))),
        ("latency_best_ms", lat.get("best_ms")),
        ("latency_threshold_ms", LATENCY_BEST_CAP_MS),
    ] + [(f"criterion.{k}", int(bool(v))) for k, v in criteria.items()]
    summary = "metric,value\n" + "".join(f"{k},{v}\n" for k, v in rows)
    (out / "summary.csv").write_text(summary, encoding="utf-8")

    out_bytes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {"results": results, "out_bytes": out_bytes,
            "out_dir": str(out), "all_true": bool(criteria["all_true"])}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m bench.d0.run")
    p.add_argument("--out", default=str(ROOT / "bench" / "d0" / "out"))
    args = p.parse_args(argv)
    res = run_benchmark(args.out)
    print(json.dumps({
        "suite": SUITE,
        "criteria": res["results"]["criteria"],
        "dataset": {k: res["results"]["dataset"][k] for k in
                    ("records", "pairs", "verified_positive", "total_bytes", "largest_file_bytes")},
        "latency": {"best_ms": res["results"]["latency"].get("best_ms"),
                    "threshold_ms": LATENCY_BEST_CAP_MS},
        "out_bytes": res["out_bytes"],
        "out_dir": "bench/d0/out",
        "all_true": res["all_true"],
    }, indent=2, sort_keys=True))
    return 0 if res["all_true"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
