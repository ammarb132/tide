#!/usr/bin/env python3
"""Score TideBench-Web traces against the declarative task predicates."""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tide.tasks import goal_ok  # noqa: E402


def main(traces_path: str | None = None, out_path: str | None = None) -> int:
    here = pathlib.Path(__file__).resolve().parent
    traces_path = traces_path or str(here / "out" / "traces.json")
    out_path = out_path or str(here / "out" / "results.json")

    spec = json.loads((here / "tasks.json").read_text())
    tasks = {t["id"]: t for t in spec["tasks"]}
    payload = json.loads(pathlib.Path(traces_path).read_text())
    traces = payload["traces"]

    for tr in traces:
        task = tasks.get(tr["task_id"])
        if task is None:
            raise KeyError(f"trace for unknown task {tr['task_id']}")
        tr["success"] = bool(goal_ok(task["success"], tr.get("final", {})))

    n = len(traces)
    ok = sum(1 for t in traces if t["success"])
    total_steps = sum(len(t["steps"]) for t in traces)
    verified = sum(1 for t in traces for s in t["steps"] if s.get("verified"))
    results = {
        "suite": payload.get("suite", spec.get("suite")),
        "policy": "scripted demo_plan (harness sanity only — not a model result)",
        "n": n,
        "success": ok,
        "success_pct": round(100.0 * ok / n, 1) if n else 0.0,
        "steps_total": total_steps,
        "steps_verified": verified,
        "traces": traces,
    }
    pathlib.Path(out_path).write_text(json.dumps(results, indent=2) + "\n")

    print(f"TideBench-Web · {results['suite']} · scripted demo_plan")
    print(f"  success {ok}/{n}  ({results['success_pct']}%)   verified steps {verified}/{total_steps}\n")
    for tr in traces:
        mark = "✓" if tr["success"] else "✗"
        bad = [s for s in tr["steps"] if not s.get("verified")]
        print(f"  {mark} {tr['task_id']:26s} steps={len(tr['steps'])}  "
              + ("" if tr["success"] else f"final={json.dumps(tr['final'])[:140]}"))
        if tr["success"] and bad:
            print(f"      note: {len(bad)} unverified step(s): {bad[0].get('effect')}")
    return 0 if ok == n else 1


if __name__ == "__main__":
    raise SystemExit(main(*(sys.argv[1:3])))
