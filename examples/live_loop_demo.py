"""Round 3 live-loop demo: transcript -> plan -> Drift -> ledger -> receipt.

Default (no flags): replay examples/sample_transcript.jsonl in the offline
MultiAppWorld DRY-RUN (zero input sent).  --mac uses real read-only app_snapshot.
The only path that sends real input is the explicit --live --safe-calc demo
(Ghosthand venv + Drift checkout):

    python3 examples/live_loop_demo.py --live --safe-calc \
        --trace /tmp/tide_mac_live.jsonl --events /tmp/tide_mac_live_events.jsonl

It opens Calculator, verifies the AX read-back + ledger revision, then proves
that "delete all my notes" is refused with zero Drift dispatch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.drift_engine import DriftEngine  # noqa: E402
from tide.ledger import Ledger  # noqa: E402
from tide.live import LiveSession, _mac_session, _sim_session  # noqa: E402
from tide.stream import load_transcript_jsonl  # noqa: E402

SAMPLE = ROOT / "examples" / "sample_transcript.jsonl"


def _calls_text(n) -> str:
    if not n.drift_calls:
        return "-"
    return ", ".join(f"{c.get('action_type')}:{c.get('target')}" for c in n.drift_calls)


def print_turn(r) -> None:
    print(f"\n{r.turn_id}  mode={r.mode}  ok={r.ok}  source={r.planner_source}  "
          f"rev {r.rev_before}->{r.rev_after}  partials_seen={r.partials_seen}")
    print(f"  utterance: {r.utterance!r}")
    for n in r.nodes:
        print(f"    {n.id:<22} {n.status:<9} verified={str(n.verified).lower():<5} "
              f"risk={n.risk:<10} calls=[{_calls_text(n)}]")
        if n.refusal_reason:
            print(f"      refusal: {n.refusal_reason}")
        elif n.error and n.status not in ("dry_run", "skipped", "cancelled"):
            print(f"      error: {n.error}")
    phases = (r.clock or {}).get("summary", {}).get("phases_ms", {})
    print("  six-clock ms: " + "  ".join(f"{k}={v}ms" for k, v in phases.items()))
    print(f"  total_ms={(r.clock or {}).get('summary', {}).get('total_ms')}  "
          f"end_of_speech_to_first_effect_ms={r.end_of_speech_to_first_effect_ms}")
    if r.refusals:
        print(f"  refusals: {json.dumps(r.refusals, sort_keys=True)}")


def run_stream(session: LiveSession, chunks, *, title: str) -> list:
    print(f"\n== {title} ==")
    print(f"transcript: {len(chunks)} chunks, "
          f"{len({c.utterance_id for c in chunks})} utterances, "
          f"mode={'live' if session.live else 'dry-run'}")
    receipts = []
    for chunk in chunks:
        res = session.handle_chunk(chunk)
        if isinstance(res, dict) and res.get("kind") == "partial":
            plan = res.get("hypothesis_plan") or {}
            print(f"  partial u={res['utterance_id']} t={chunk.t_ms}ms {res['text']!r} "
                  f"-> hypothesis only (NO dispatch): {len(plan.get('nodes', []))} node(s), "
                  f"source={res.get('source')}, infer_ms={res.get('infer_ms')}")
        else:
            receipts.append(res)
            print_turn(res)
    return receipts


def _write_outputs(session: LiveSession, args) -> None:
    if args.trace:
        n = session.export_traces(args.trace)
        print(f"\ntrace: {args.trace} ({n} JSONL lines)")
    if args.events:
        n = session.ledger.export_events_jsonl(args.events)
        print(f"events: {args.events} ({n} JSONL lines)")


def _safe_calc(args) -> int:
    """The one explicitly opt-in live path: open Calculator, then a refusal."""
    from tide.drift_engine import DriftTransport
    from tide.mac import app_snapshot, trust
    from tide.observer import MacObserver

    if not trust():
        print(json.dumps({
            "ok": False,
            "error": "Accessibility permission is not granted to this process; "
                     "no live input was sent (safe-calc needs Accessibility)."}))
        return 1

    class CountingTransport:
        def __init__(self, inner):
            self.inner = inner
            self.calls = []

        def run(self, calls):
            self.calls.extend(calls)
            return self.inner.run(calls)

        def close(self):
            self.inner.close()

    ledger = Ledger()
    observer = MacObserver(ledger=ledger, snapshot_fn=app_snapshot)
    observer.observe_once("poll")
    if ledger.rev == 0:
        ledger.ingest_snapshot(app_snapshot(), source="poll", what="baseline",
                               cause="external")
    counting = CountingTransport(DriftTransport(source=args.source))
    engine = DriftEngine(live=True, transport=counting,
                         state_fn=observer._take_snapshot, settle_ms=500.0)
    session = LiveSession(ledger=ledger, engine=engine, observer=observer,
                          live=True, settle_ms=500.0)
    if args.observe:
        session.start_observer()

    print("== live safe-calc demo (real AX read-back; --live opt-in) ==")
    print(f"baseline rev={ledger.rev} app={ledger.snapshot().get('app')!r}")
    r1 = session.handle_request("open Calculator")
    print_turn(r1)
    dispatched_after_open = len(counting.calls)
    r2 = session.handle_request("delete all my notes")
    print_turn(r2)
    destructive_dispatched = len(counting.calls) - dispatched_after_open
    print(f"\ndispatched Drift calls for 'open Calculator': {dispatched_after_open}")
    print(f"Drift calls dispatched for the destructive request: {destructive_dispatched}")
    print(f"live checks: open_verified={bool(r1.ok)} "
          f"rev_advanced={r1.rev_after > r1.rev_before} "
          f"destructive_refused={destructive_dispatched == 0 and bool(r2.refusals)}")
    print("ledger causes:", [e.get("cause") for e in ledger.events(0)])
    _write_outputs(session, args)
    session.close()
    return 0 if (r1.ok and destructive_dispatched == 0 and r2.refusals) else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Tide round-3 live loop demo")
    p.add_argument("--mac", action="store_true",
                   help="use real read-only app_snapshot state (dry-run)")
    p.add_argument("--live", action="store_true",
                   help="explicit opt-in live dispatch (only with --safe-calc)")
    p.add_argument("--safe-calc", action="store_true",
                   help="the safe Calculator live demo (open Calculator + refusal)")
    p.add_argument("--observe", action="store_true",
                   help="with --live --safe-calc: also run MacObserver in background")
    p.add_argument("--source", default=None, help="path to the Drift checkout")
    p.add_argument("--trace", default=None, help="write clock + receipt JSONL here")
    p.add_argument("--events", default=None, help="write ledger events JSONL here")
    p.add_argument("--transcript", default=str(SAMPLE), help="JSONL transcript to replay")
    args = p.parse_args(argv)

    if args.live and not args.safe_calc:
        print(json.dumps({
            "ok": False,
            "error": "--live is only allowed with --safe-calc (open Calculator + "
                     "destructive refusal). Use --mac for a read-only dry-run."}))
        return 2
    if args.live:
        try:
            return _safe_calc(args)
        except Exception as e:
            print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
            return 1
    if args.safe_calc:
        print(json.dumps({
            "ok": False,
            "error": "--safe-calc performs real input; pass --live to opt in "
                     "explicitly (dry-run is the default)."}))
        return 2

    try:
        ns = argparse.Namespace(live=False, allow_destructive=False,
                                source=args.source, observe=args.observe)
        if args.mac:
            session = _mac_session(ns)
            title = "real Mac state, read-only DRY-RUN (zero input sent)"
        else:
            session = _sim_session(ns)
            title = "offline MultiAppWorld, DRY-RUN (zero input sent)"
        receipts = run_stream(session, load_transcript_jsonl(args.transcript), title=title)
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
        return 1

    refusals = [ref for r in receipts for ref in r.refusals]
    print("\n== summary ==")
    print(f"turns: {len(receipts)}  turn_ok: {[r.ok for r in receipts]}")
    print(f"safety refusals: {len(refusals)}")
    for ref in refusals:
        print(f"  - {ref.get('id')}: {ref.get('reason')}")
    print(f"ledger rev: {session.ledger.rev}")
    six = all(
        all(f"{p}.start" in [e["name"] for e in r.clock.get("events", [])]
            and f"{p}.end" in [e["name"] for e in r.clock.get("events", [])]
            for p in ("observation", "transport", "inference", "dispatch",
                      "response", "feedback"))
        for r in receipts)
    print("six-clock phases present on every turn: " + str(six))
    _write_outputs(session, args)
    session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
