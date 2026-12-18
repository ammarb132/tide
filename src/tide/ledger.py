"""tide.ledger — the revisioned world ledger (V2 state layer) over TideSim.

Every state is an immutable snapshot at a revision.  An action may name the revision it was
planned against (`expect_rev`); a stale plan raises `StaleState` instead of acting on a world
the planner did not see.  Events are delivered by condition variable — `wait_for` is
event-driven (plus a short poll for the simulator), never a bare sleep loop.

    ledger = Ledger(TideSim({"app": "browser", "page": "home"}))
    out = ledger.apply({"op": "click", "element_id": "browser.nav.docs"}, expect_rev=ledger.rev)
    ledger.delta(0)                 # what changed since rev 0
    ledger.wait_for(lambda s: "docs" in (s.get("url") or ""), timeout_ms=1000)
"""

from __future__ import annotations

import copy
import threading
import time

from .protocol import Outcome, state_digest
from .sim import TideSim

SCALARS = ("app", "url", "title", "scroll", "focused_id")


class StaleState(RuntimeError):
    """A caller planned against a revision that is no longer current."""


def _diff(before: dict, after: dict) -> dict:
    """A compact delta between two state dicts."""
    out: dict = {"changed": False}
    for k in SCALARS:
        if before.get(k) != after.get(k):
            out.setdefault("scalars", {})[k] = [before.get(k), after.get(k)]
            out["changed"] = True
    be = {e["id"]: e for e in before.get("elements", []) or []}
    ae = {e["id"]: e for e in after.get("elements", []) or []}
    added = sorted(set(ae) - set(be))
    removed = sorted(set(be) - set(ae))
    changed = sorted(i for i in set(ae) & set(be) if ae[i] != be[i])
    if added or removed or changed:
        out["elements"] = {"added": added, "removed": removed, "changed": changed}
        out["changed"] = True
    if before.get("window") != after.get("window"):
        out["window"] = [before.get("window"), after.get("window")]
        out["changed"] = True
    return out


class Ledger:
    """Revisions, deltas, history and event-driven waits over one TideSim world."""

    def __init__(self, sim: TideSim | None = None, *, max_snapshots: int = 256):
        self.sim = sim if sim is not None else TideSim()
        self._max = max_snapshots
        self._rev = 0
        self._snaps: dict[int, dict] = {0: self.sim.snapshot().to_dict()}
        self._steps: list[tuple[int, dict]] = []
        self._listeners: list = []
        self._cond = threading.Condition(threading.RLock())
        self.history: list[dict] = []

    # -- read ----------------------------------------------------------------
    @property
    def rev(self) -> int:
        return self._rev

    def snapshot(self, rev: int | None = None) -> dict:
        with self._cond:
            r = self._rev if rev is None else int(rev)
            if r not in self._snaps:
                raise KeyError(f"rev {r} is no longer retained (current {self._rev})")
            return copy.deepcopy(self._snaps[r])

    def delta(self, since: int) -> dict:
        with self._cond:
            if since not in self._snaps:
                raise KeyError(f"rev {since} is no longer retained (current {self._rev})")
            d = _diff(self._snaps[since], self._snaps[self._rev])
            d["since"] = since
            d["rev"] = self._rev
            return d

    def digest(self, rev: int | None = None) -> str:
        return state_digest(self.snapshot(rev))

    # -- write ---------------------------------------------------------------
    def apply(self, action: dict, *, expect_rev: int | None = None) -> Outcome:
        """Execute one action. With expect_rev, refuse if the world moved on."""
        with self._cond:
            if expect_rev is not None and expect_rev != self._rev:
                raise StaleState(
                    f"plan was for rev {expect_rev}; ledger is at rev {self._rev}"
                )
            out = self.sim.step(action)
            st = self.sim.snapshot().to_dict()
            before = self._snaps[self._rev]
            changed = state_digest(st) != state_digest(before)
            if changed:
                self._rev += 1
                self._snaps[self._rev] = st
                self._steps.append((self._rev, action))
                if len(self._snaps) > self._max:
                    drop = min(self._snaps)
                    self._snaps.pop(drop, None)
            self.history.append({
                "rev": self._rev, "action": action, "ok": out.ok,
                "verified": out.verified, "effect": out.effect,
                "state_hash": out.state_hash,
            })
            self.history = self.history[-200:]
            listeners = list(self._listeners)
            cur = self._snaps[self._rev]
            self._cond.notify_all()
        # notify listeners outside the lock
        for fn in listeners:
            try:
                fn(copy.deepcopy(cur), self._rev)
            except Exception:
                pass
        return out

    # -- events ----------------------------------------------------------------
    def subscribe(self, fn) -> None:
        """fn(state_dict, rev) will be called on every state-changing apply."""
        with self._cond:
            self._listeners.append(fn)

    def wait_for(self, predicate, timeout_ms: float = 1000.0) -> dict | None:
        """Block until predicate(snapshot) is true. Returns the snapshot or None on timeout."""
        deadline = time.monotonic() + timeout_ms / 1000.0
        with self._cond:
            while True:
                snap = self._snaps[self._rev]
                if predicate(snap):
                    return copy.deepcopy(snap)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(min(remaining, 0.05))
