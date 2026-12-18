"""tide.executor — execute a tide.plan.v0 DAG on a Ledger.

`LedgerExecutor` is the bridge between the scheduler and the evented world
ledger.  Every node gets:

* a **risk guard**    — destructive nodes are refused without confirmation;
* a **loop guard**    — an exact repeated no-op on the same before-state is refused;
* a **revision guard**— the per-key revision seen at observation is passed as
  `expect_key_rev` (independent surfaces commit concurrently);
* an **expected-diff verifier** — `node.expect` is checked against goal_view();
* **six clocks**     — observation → transport → inference → dispatch → response → feedback.

The convenience function `run_plan_on_ledger(plan, ledger, ...)` wires it to
`tide.schedule.run_plan`.
"""

from __future__ import annotations

import threading
import time

from .protocol import Outcome, digest
from .schedule import Node, PlanReport, plan_from_dict, run_plan
from .tasks import goal_ok
from .timeline import Clock

VERIFIER_ERROR = "learned verifier rejected state delta"
_VERIFIER_MODES = ("off", "advisory", "strict")

DESTRUCTIVE_ERROR = "destructive action requires confirmation"
LOOP_ERROR = "loop guard: repeated no-op action"
EXPECT_ERROR = "expected post-condition not met"


class LedgerExecutor:
    """Callable node executor with safety guards and six-clock recording."""

    def __init__(self, ledger, *, allow_destructive: bool = False,
                 check_key_rev: bool = True, loop_guard: bool = True,
                 clock: Clock | None = None, verifier=None,
                 verifier_mode: str = "advisory"):
        if verifier_mode not in _VERIFIER_MODES:
            raise ValueError(f"verifier_mode must be one of {', '.join(_VERIFIER_MODES)}")
        self.ledger = ledger
        self.allow_destructive = allow_destructive
        self.check_key_rev = check_key_rev
        self.loop_guard = loop_guard
        self.clock = clock
        self.verifier = verifier
        self.verifier_mode = verifier_mode
        self._lock = threading.Lock()
        # (key, action_digest) -> before_hash of the last no-op application
        self._noop: dict[tuple, str] = {}

    @staticmethod
    def _as_node(node) -> Node:
        if isinstance(node, Node):
            return node
        if isinstance(node, dict):
            if "action" in node and "id" in node:
                return Node(
                    id=str(node["id"]), action=node["action"],
                    deps=tuple(node.get("deps") or ()), key=node.get("key"),
                    optional=bool(node.get("optional", False)),
                    risk=node.get("risk", "reversible"), expect=node.get("expect"),
                )
            return Node(id=str(node.get("id", "node")), action=node)
        raise TypeError(f"expected Node or dict, got {type(node).__name__}")

    def __call__(self, node) -> Outcome:
        node = self._as_node(node)
        clock = self.clock

        def mark(name: str, **kw) -> None:
            if clock is not None:
                clock.mark(name, node=node.id, key=node.key, **kw)

        # ---- observation ------------------------------------------------
        mark("observation.start", rev=self.ledger.rev)
        before_rev = self.ledger.rev
        before_key = self.ledger.key_rev(node.key) if node.key is not None else None
        before_hash = self.ledger.digest()
        verifier_active = self.verifier is not None and self.verifier_mode != "off"
        before_state = self.ledger.snapshot() if verifier_active else None
        mark("observation.end")

        # ---- transport (in-process; recorded for completeness) ----------
        mark("transport.start")
        act_digest = digest(node.action)
        mark("transport.end")

        # ---- inference: safety guards -----------------------------------
        mark("inference.start")
        refusal: str | None = None
        if node.risk == "destructive" and not self.allow_destructive:
            refusal = DESTRUCTIVE_ERROR
        elif self.loop_guard:
            with self._lock:
                if self._noop.get((node.key, act_digest)) == before_hash:
                    refusal = LOOP_ERROR
        mark("inference.end")

        if refusal is not None:
            out = Outcome(ok=False, verified=False, effect="", error=refusal)
            mark("dispatch.start"); mark("dispatch.end")
            mark("response.start"); mark("response.end")
            mark("feedback.start"); mark("feedback.end")
            out.rev = self.ledger.rev  # type: ignore[attr-defined]
            out.verified_expect = (False if node.expect is not None else None)  # type: ignore[attr-defined]
            return out

        # ---- dispatch -> response ---------------------------------------
        mark("dispatch.start")
        expect_key = before_key if (self.check_key_rev and node.key is not None) else None
        try:
            out = self.ledger.apply(
                node.action, actor_key=node.key, expect_key_rev=expect_key,
                cause=f"action:{node.id}", allow_destructive=self.allow_destructive,
            )
        except Exception as e:  # StaleState or an executor failure -> node error
            out = Outcome(ok=False, verified=False, effect="",
                          error=f"{type(e).__name__}: {e}")
        mark("dispatch.end")

        mark("response.start")
        rev_after = self.ledger.rev
        key_after = self.ledger.key_rev(node.key) if node.key is not None else None
        if node.key is not None:
            changed = key_after != before_key
        else:
            changed = rev_after != before_rev
        mark("response.end")

        # ---- feedback: expected-diff verifier + loop bookkeeping --------
        mark("feedback.start")
        verified_expect: bool | None = None
        if node.expect is not None:
            try:
                verified_expect = bool(goal_ok(node.expect, self.ledger.sim.goal_view()))
            except Exception:
                verified_expect = False
            if not verified_expect:
                out.verified = False
                if not out.error:
                    out.error = EXPECT_ERROR
        out.rev = rev_after  # type: ignore[attr-defined]
        out.verified_expect = verified_expect  # type: ignore[attr-defined]

        if verifier_active:
            vt0 = time.perf_counter()
            try:
                after_rev = self.ledger.rev
                try:
                    actual_delta = self.ledger.delta(before_rev)
                except Exception:
                    actual_delta = None
                try:
                    after_state = self.ledger.snapshot()
                except Exception:
                    after_state = None
                events = self.ledger.events(before_rev)
                try:
                    goal_view = self.ledger.sim.goal_view()
                except Exception:
                    goal_view = None
                decision = self.verifier.verify(
                    before_state or {},
                    after_state if after_state is not None else (before_state or {}),
                    node.action,
                    actual_delta=actual_delta,
                    expect=node.expect,
                    outcome=out,
                    events=events,
                    actor_key=node.key,
                    before_rev=before_rev,
                    after_rev=after_rev,
                    key_rev_before=before_key,
                    key_rev_after=key_after,
                    goal_view=goal_view,
                    deterministic_expect=(verified_expect if node.expect is not None else None),
                    dry_run=False,
                )
                decision_dict = (
                    decision.to_dict() if hasattr(decision, "to_dict") else dict(decision)
                )
            except Exception as e:  # verifier failures never abort DAG execution
                decision_dict = {
                    "verdict": "abstain", "probability": 0.0,
                    "confidence": 0.0, "abstained": True,
                    "reason": "verifier_exception",
                    "error": f"{type(e).__name__}: {e}",
                    "expected_diff": {}, "checks": {},
                    "latency_ms": round((time.perf_counter() - vt0) * 1000.0, 6),
                }
            out.verifier = decision_dict  # type: ignore[attr-defined]
            if (
                self.verifier_mode == "strict"
                and out.verified is True
                and isinstance(decision_dict, dict)
                and not decision_dict.get("abstained", True)
                and decision_dict.get("verdict") == "failed"
            ):
                out.verified = False
                if not out.error:
                    out.error = VERIFIER_ERROR

        with self._lock:
            if out.ok and out.verified and not changed:
                self._noop[(node.key, act_digest)] = before_hash
            elif changed or not out.ok:
                self._noop.pop((node.key, act_digest), None)
        mark("feedback.end")
        return out

    def execute(self, node) -> Outcome:
        """Alias for the callable interface: execute one Node."""
        return self(node)


def run_plan_on_ledger(plan, ledger, *, max_parallel: int = 8,
                       is_cancelled=None, allow_destructive: bool = False,
                       clock: Clock | None = None, verifier=None,
                       verifier_mode: str = "advisory") -> PlanReport:
    """Run a Node plan (or a tide.plan.v0 dict) against a Ledger."""
    if isinstance(plan, dict):
        plan = plan_from_dict(plan)
    plan = list(plan)
    ex = LedgerExecutor(ledger, allow_destructive=allow_destructive, clock=clock,
                        verifier=verifier, verifier_mode=verifier_mode)
    return run_plan(plan, ex, max_parallel=max_parallel, is_cancelled=is_cancelled,
                    clock=clock, pass_node=True)


__all__ = ["LedgerExecutor", "run_plan_on_ledger", "DESTRUCTIVE_ERROR",
           "LOOP_ERROR", "EXPECT_ERROR", "VERIFIER_ERROR"]
