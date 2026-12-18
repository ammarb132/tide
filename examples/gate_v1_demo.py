"""Offline stdlib demo: tide-gate-v1 paraphrase control + calibrated abstention."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.candidates import ledger_context_from_ledger  # noqa: E402
from tide.gate_v1 import GateV0Baseline, GateV1  # noqa: E402
from tide.ledger import Ledger  # noqa: E402
from tide.world import MultiAppWorld  # noqa: E402


def main() -> int:
    gate = GateV1.load(ROOT / "models" / "tide-gate-v1")
    v0 = GateV0Baseline.load(ROOT / "models" / "tide-gate-v0")
    start = {"notes": {"opened": True}, "active_app": "notes"}
    ledger = Ledger(MultiAppWorld(start, latency_scale=0.0))
    print("tide-gate-v1 offline demo (stdlib, deterministic)")
    print("model:", ROOT / "models" / "tide-gate-v1")
    print("v0 reader backend:", v0.backend)
    print()
    print("== paraphrased multi-step trajectory in Ledger(MultiAppWorld) ==")
    sequence = [
        "uh launch chrome for me",
        "click the Search field",
        "type project notes in the search box",
        "go ahead and submit it",
        "that will be all",
    ]
    for utterance in sequence:
        state = ledger.snapshot()
        ctx = ledger_context_from_ledger(ledger)
        decision = gate.decide(utterance, state, ledger_ctx=ctx)
        v0_action, v0_conf = v0.predict_with_confidence(utterance, state)
        print("utterance:", utterance)
        print(
            "  gate-v1:", json.dumps(decision.action, sort_keys=True),
            "abstained=%s" % decision.abstained,
            "reason=%s" % decision.reason,
            "conf=%.3f margin=%.3f" % (decision.confidence, decision.margin),
        )
        print(
            "  gate-v0:", json.dumps(v0_action, sort_keys=True),
            "conf=%.3f" % v0_conf,
        )
        if decision.abstained:
            print("  -> abstained; no action executed")
            break
        if decision.action.get("op") == "done":
            print("  -> done")
            break
        outcome = ledger.apply(decision.action, cause="demo:gate_v1")
        print(
            "  ledger:", "ok=%s verified=%s" % (outcome.ok, outcome.verified),
            "effect=%s" % outcome.effect,
        )
    print()
    print("== external ledger shift + destructive paraphrase -> calibrated abstention ==")
    ledger.ingest_event(
        "os", "notes", "switched active window", cause="external",
        mutator=lambda world: setattr(world, "active_app", "notes"),
    )
    for utterance in (
        "can you bring the chrome window back please",
        "uh do that again please",
        "trash that draft",
        "type hi in the secure field",
    ):
        state = ledger.snapshot()
        ctx = ledger_context_from_ledger(ledger)
        decision = gate.decide(utterance, state, ledger_ctx=ctx)
        v0_action, _ = v0.predict_with_confidence(utterance, state)
        print("utterance:", utterance)
        print(
            "  gate-v1:", json.dumps(decision.action, sort_keys=True),
            "abstained=%s" % decision.abstained,
            "reason=%s" % decision.reason,
            "conf=%.3f" % decision.confidence,
        )
        print("  gate-v0:", json.dumps(v0_action, sort_keys=True))
        if not decision.abstained and decision.action.get("op") not in ("ask", "done"):
            out = ledger.apply(decision.action, cause="demo:external")
            print("  ledger:", "ok=%s verified=%s" % (out.ok, out.verified), out.effect)
    print()
    print("demo complete: no live input, no network, no third-party packages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
