"""tide.schedule — the parallel executor: a plan is a DAG, not a list of steps.

Nodes become ready when their dependencies have succeeded. Independent nodes run at once;
nodes sharing a `key` (an app / window actor) are serialised. A failure skips only the
dependents; optional branches cannot fail the plan. Cancellation is a caller-provided check.

    report = run_plan(plan, executor, max_parallel=8)
    report.ok, report.wall_ms, report.speedup, report.results[node_id]

This is the V2 concurrency layer. It runs on top of the same action protocol and can be
backed by TideSim (tests, data) or a real macOS executor (later).
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from .protocol import PLAN_SCHEMA, digest, validate_plan_dict


@dataclass(frozen=True)
class Node:
    id: str
    action: dict
    deps: tuple[str, ...] = ()
    key: str | None = None  # serialisation key: same key ⇒ never concurrent
    optional: bool = False
    risk: str = "reversible"  # read | reversible | destructive
    expect: dict | None = None  # declarative goal_ok predicate checked post-action


@dataclass
class NodeResult:
    id: str
    status: str  # ok | error | skipped | cancelled
    ok: bool
    verified: bool
    effect: str = ""
    error: str | None = None
    elapsed_ms: float = 0.0
    rev: int | None = None
    verified_expect: bool | None = None
    verifier: dict | None = None

    def to_dict(self) -> dict:
        out = {
            "id": self.id, "status": self.status, "ok": self.ok, "verified": self.verified,
            "effect": self.effect, "error": self.error, "elapsed_ms": round(self.elapsed_ms, 3),
            "rev": self.rev, "verified_expect": self.verified_expect,
        }
        if self.verifier is not None:
            out["verifier"] = self.verifier
        return out


@dataclass
class PlanReport:
    results: dict[str, NodeResult]
    ok: bool
    wall_ms: float
    serial_ms: float
    speedup: float
    cancelled: bool = False

    def to_dict(self) -> dict:
        return {
            "ok": self.ok, "wall_ms": round(self.wall_ms, 3),
            "serial_ms": round(self.serial_ms, 3), "speedup": round(self.speedup, 3),
            "cancelled": self.cancelled,
            "results": {k: v.to_dict() for k, v in self.results.items()},
        }


def validate_plan(plan) -> list[str]:
    """Return [] if the plan is a valid DAG; otherwise readable errors."""
    errors: list[str] = []
    ids = [n.id for n in plan]
    if len(ids) != len(set(ids)):
        errors.append("duplicate node ids")
    idset = set(ids)
    for n in plan:
        for d in n.deps:
            if d not in idset:
                errors.append(f"{n.id}: unknown dependency {d!r}")
            if d == n.id:
                errors.append(f"{n.id}: depends on itself")
    # Kahn's algorithm for cycles
    indeg = {n.id: 0 for n in plan}
    adj: dict[str, list[str]] = {n.id: [] for n in plan}
    for n in plan:
        for d in n.deps:
            if d in idset:
                adj[d].append(n.id)
                indeg[n.id] += 1
    stack = [i for i, v in indeg.items() if v == 0]
    seen = 0
    while stack:
        cur = stack.pop()
        seen += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                stack.append(nxt)
    if seen != len(plan):
        errors.append("dependency cycle")
    return errors


def plan_from_dict(d: dict) -> tuple[Node, ...]:
    """Convert a ``tide.plan.v0`` JSON dict to scheduler Nodes."""
    errs = validate_plan_dict(d)
    if errs:
        raise ValueError("invalid plan dict: " + "; ".join(errs))
    nodes: list[Node] = []
    for n in d["nodes"]:
        nodes.append(Node(
            id=n["id"],
            action=dict(n["action"]),
            deps=tuple(n.get("deps") or ()),
            key=n.get("key"),
            optional=bool(n.get("optional", False)),
            risk=n.get("risk", "reversible"),
            expect=n.get("expect"),
        ))
    return tuple(nodes)


def plan_to_dict(plan, *, rev: int | None = None, confidence: float = 1.0) -> dict:
    """Convert scheduler Nodes to a validated ``tide.plan.v0`` JSON dict."""
    out: dict = {
        "schema": PLAN_SCHEMA,
        "nodes": [
            {
                "id": n.id,
                "action": dict(n.action),
                "deps": list(n.deps),
                "key": n.key,
                "optional": bool(n.optional),
                "risk": n.risk,
                "expect": n.expect,
            }
            for n in plan
        ],
        "confidence": float(confidence),
    }
    if rev is not None:
        out["rev"] = int(rev)
    errs = validate_plan_dict(out)
    if errs:
        raise ValueError("invalid plan: " + "; ".join(errs))
    return out


class CancelEpoch:
    """Cancellation epoch: a token from an old epoch returns True after bump()."""

    def __init__(self) -> None:
        self._epoch = 0
        self._lock = threading.Lock()

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def bump(self) -> int:
        with self._lock:
            self._epoch += 1
            return self._epoch

    def token(self):
        captured = self.epoch

        def cancelled() -> bool:
            return self.epoch != captured

        return cancelled


def _fields(out) -> tuple[bool, bool, str, str | None]:
    """Normalise a Tide Outcome / dict / simple object to (ok, verified, effect, error)."""
    if isinstance(out, dict):
        ok = bool(out.get("ok", True))
        return ok, bool(out.get("verified", ok)), str(out.get("effect", "")), out.get("error")
    ok = bool(getattr(out, "ok", True))
    verified = bool(getattr(out, "verified", ok))
    effect = str(getattr(out, "effect", "") or "")
    error = getattr(out, "error", None)
    return ok, verified, effect, error


def _extras(out) -> tuple[int | None, bool | None]:
    """Optional (rev, verified_expect) returned by a LedgerExecutor outcome."""
    if isinstance(out, dict):
        return out.get("rev"), out.get("verified_expect")
    return getattr(out, "rev", None), getattr(out, "verified_expect", None)


def _verifier(out) -> dict | None:
    """Optional additive verifier decision carried by an executor outcome."""
    if isinstance(out, dict):
        return out.get("verifier")
    return getattr(out, "verifier", None)


def run_plan(plan, executor, *, max_parallel: int = 8, is_cancelled=None,
             clock=None, pass_node: bool = False) -> PlanReport:
    """Execute a DAG.

    `executor(action_dict) -> Outcome | dict` (thread-safe; concurrent calls are allowed for
    different keys). `is_cancelled() -> bool` is polled before every submission.
    With `pass_node=True` the executor receives the whole Node (so it can see id,
    key, risk and expect).  With `clock`, dispatch/response/feedback marks are recorded.
    """
    plan = list(plan)
    errors = validate_plan(plan)
    if errors:
        raise ValueError("invalid plan: " + "; ".join(errors))
    if max_parallel < 1:
        raise ValueError("max_parallel must be >= 1")

    nodes = {n.id: n for n in plan}
    order = [n.id for n in plan]
    status: dict[str, str] = {}
    results: dict[str, NodeResult] = {}
    running: dict = {}  # future -> node id
    submit_at: dict[str, float] = {}
    cancelled = False
    started = time.perf_counter()

    def timed(n):
        t0 = time.perf_counter()
        out = executor(n) if pass_node else executor(n.action)
        return out, (time.perf_counter() - t0) * 1000.0

    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        while True:
            if not cancelled and is_cancelled is not None and is_cancelled():
                cancelled = True

            changed = True
            while changed:
                changed = False
                active_keys = {nodes[nid].key for nid in running.values()
                               if nodes[nid].key is not None}
                for nid in order:
                    if nid in status or nid in running.values():
                        continue
                    n = nodes[nid]
                    # a terminal non-success dependency skips this node
                    if any(d in status and status[d] != "ok" for d in n.deps):
                        status[nid] = "skipped"
                        results[nid] = NodeResult(nid, "skipped", False, False, "",
                                                  "dependency failed")
                        changed = True
                        continue
                    if not all(d in status and status[d] == "ok" for d in n.deps):
                        continue
                    if cancelled:
                        continue
                    if len(running) >= max_parallel:
                        continue
                    if n.key is not None and n.key in active_keys:
                        continue
                    if clock is not None:
                        clock.mark("dispatch.start", node=nid, key=n.key)
                    fut = pool.submit(timed, n)
                    running[fut] = nid
                    submit_at[nid] = time.perf_counter()
                    if n.key is not None:
                        active_keys.add(n.key)
                    changed = True

            if not running:
                break

            done, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for fut in done:
                nid = running.pop(fut)
                try:
                    out, ms = fut.result()
                    ok, verified, effect, error = _fields(out)
                    rev, verified_expect = _extras(out)
                    verifier = _verifier(out)
                except Exception as e:  # executor crashed
                    ok, verified, effect, error, ms = False, False, "", f"{type(e).__name__}: {e}", 0.0
                    rev, verified_expect = None, None
                    verifier = None
                success = bool(ok and verified)
                status[nid] = "ok" if success else "error"
                results[nid] = NodeResult(nid, status[nid], bool(ok), bool(verified),
                                          effect, error, ms, rev, verified_expect, verifier)
                if clock is not None:
                    clock.mark("dispatch.end", node=nid, elapsed_ms=round(ms, 3))
                    clock.mark("response.start", node=nid)
                    clock.mark("response.end", node=nid)
                    clock.mark("feedback.start", node=nid)
                    clock.mark("feedback.end", node=nid)

    # anything never run is cancelled (or skipped if it simply had no path to run)
    for nid in order:
        if nid not in status:
            status[nid] = "cancelled" if cancelled else "skipped"
            results[nid] = NodeResult(nid, status[nid], False, False, "")

    wall_ms = (time.perf_counter() - started) * 1000.0
    serial_ms = sum(r.elapsed_ms for r in results.values())
    required_ok = all(results[n.id].status == "ok" for n in plan if not n.optional)
    return PlanReport(
        results=results,
        ok=bool(required_ok and not cancelled),
        wall_ms=wall_ms,
        serial_ms=serial_ms,
        speedup=(serial_ms / wall_ms) if wall_ms > 0 else 0.0,
        cancelled=cancelled,
    )
