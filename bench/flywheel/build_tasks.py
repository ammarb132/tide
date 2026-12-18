"""Build the locked held-out tb-flywheel-v0.1 task set (36 scenarios).

    PYTHONPATH=src:. python3 -m bench.flywheel.build_tasks

Every task is a fresh held-out replay scenario spanning the six flywheel
slices x three worlds (two variants per cell), using a distinct payload bank,
lead words and ``tbfw`` scenario-group/template namespace so it is strictly
disjoint from data/d9_flywheel, data/d0-d8_gate_v2 and all 13 prior
bench/**/tasks.json suites.  The check fails closed on any overlap.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tide import generate_flywheel as gf  # noqa: E402
from tide.flywheel import canonical_json, sha256_hex  # noqa: E402

TASKS_PATH = Path(__file__).resolve().parent / "tasks.json"
TASKS_SCHEMA = "tide.bench.flywheel.tasks.v0"
SUITE = "tb-flywheel-v0.1"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def _load_dataset_texts() -> tuple[set[str], set[str], set[str]]:
    data_dir = ROOT / "data" / "d9_flywheel"
    ins: set[str] = set()
    ids: set[str] = set()
    tokens: set[str] = set()
    rec_path = data_dir / "experiences.jsonl"
    if rec_path.is_file():
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                ins.add(_norm(r.get("utterance", "")))
                ids.add(str(r.get("scenario_group", "")))
                ids.add(str(r.get("experience_id", "")))
    pair_path = data_dir / "preferences.jsonl"
    if pair_path.is_file():
        for line in pair_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                p = json.loads(line)
                ins.add(_norm(p.get("utterance", "")))
                ids.add(str(p.get("scenario_group", "")))
                ids.add(str(p.get("pair_id", "")))
    man_path = data_dir / "manifest.json"
    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        sa = man.get("split_audit") or {}
        for split_tokens in (sa.get("payload_tokens") or {}).values():
            for t in split_tokens or []:
                tokens.add(_norm(t))
    return ins, ids, tokens


def _audit(tasks: list[dict]) -> dict:
    ds_ins, ds_ids, ds_tokens = _load_dataset_texts()
    idx = gf._reference_index(ROOT)
    our_ins = {_norm(t["instruction"]) for t in tasks}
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
        "reference_asr_instructions": len({gf.normalize_asr_text(t["instruction"]) for t in tasks} & idx["asr_instructions"]),
        "reference_ids": len(our_ids & idx["ids"]),
        "reference_payload_token": len(our_tokens & idx["payload_tokens"]),
        "reference_payload_substring": sum(1 for tok in our_tokens if tok and tok in ref_blob),
    }
    total = int(sum(overlaps.values()))
    return {"overlaps": overlaps, "total": total, "zero_overlap": total == 0,
            "dataset_records": 84, "reference_files": len(idx["bench_files"]) + len(idx["dataset_files"])}


def build_tasks(seed: int = 0) -> dict:
    tasks: list[dict] = []
    n = 0
    for slice_name in gf.SLICES:
        for world in gf.WORLDS:
            for idx in (0, 1):
                spec = gf.build_scenario(seed, "test_heldout", slice_name, world, idx, namespace="tbfw")
                task = copy.deepcopy(spec)
                task.pop("secret_value", None)  # derived at replay time, never stored
                task["id"] = f"tbfw.{n:02d}.{slice_name}.{world}"
                task["category"] = slice_name
                task["locked"] = True
                tasks.append(task)
                n += 1
    audit = _audit(tasks)
    if audit["total"] != 0:
        raise AssertionError(f"tb-flywheel-v0.1 leakage audit failed: {audit['overlaps']}")
    payload = {
        "schema": TASKS_SCHEMA,
        "suite": SUITE,
        "locked": True,
        "seed": int(seed),
        "name": "TideFlywheel held-out replay benchmark",
        "description": "36 held-out replay scenarios: 6 slices x 3 worlds x 2 variants; fresh real ledgers; disjoint from d0-d9 and prior bench suites.",
        "slices": list(gf.SLICES),
        "worlds": list(gf.WORLDS),
        "count": len(tasks),
        "audit": audit,
        "tasks": tasks,
    }
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tide.bench.flywheel.build_tasks")
    ap.add_argument("--out", default=str(TASKS_PATH))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    payload = build_tasks(int(args.seed))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = canonical_json(payload) + "\n"
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out)
    print(json.dumps({
        "ok": True, "suite": payload["suite"], "count": payload["count"],
        "audit_total": payload["audit"]["total"],
        "sha256": sha256_hex(text.encode("utf-8")), "bytes": len(text.encode("utf-8")),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
