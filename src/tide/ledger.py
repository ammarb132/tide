"""tide.ledger — the revisioned world ledger (V2 state layer).

Works over the single-surface `TideSim` and the concurrent `MultiAppWorld`.

Every state is an immutable snapshot at a revision.  An action may name the
revision it was planned against (`expect_rev`) or the per-surface revision it
was planned against (`expect_key_rev`); a stale plan raises `StaleState`.

The ledger also keeps an append-only causal event log (`LedgerEvent`).  The
`cause` field separates our own actions (`action:<node id>`) from external
user/OS events (`ingest_event`).  `wait_for` / `wait_for_event` are delivered
by condition variable — event-driven, never a bare sleep loop.

    ledger = Ledger(MultiAppWorld(start))
    out = ledger.apply({"op": "open_app", "app": "chrome"}, actor_key="chrome")
    ledger.delta(0)                       # what changed since rev 0
    ledger.events(0)                      # causal log lines
    ledger.wait_for(lambda s: s["app"] == "chrome", timeout_ms=1000)
"""

from __future__ import annotations

import copy
import json
import threading
import time
from pathlib import Path

from .protocol import DELTA_SCHEMA, Action, LedgerEvent, Outcome, state_digest
from .sim import TideSim

SCALARS = ("app", "url", "title", "scroll", "focused_id")
_WINDOW_SCALARS = ("windows",)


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
    bw = before.get("windows", []) or []
    aw = after.get("windows", []) or []
    if bw != aw:
        bid = {w.get("id"): w for w in bw if isinstance(w, dict)}
        aid = {w.get("id"): w for w in aw if isinstance(w, dict)}
        wdiff = {
            "added": sorted(set(aid) - set(bid)),
            "removed": sorted(set(bid) - set(aid)),
            "changed": sorted(i for i in set(aid) & set(bid) if aid[i] != bid[i]),
        }
        out["windows"] = wdiff
        out["changed"] = True
    return out


class Ledger:
    """Revisions, deltas, causal events, history and event-driven waits."""

    def __init__(self, sim=None, *, max_snapshots: int = 256, max_events: int = 2000):
        self.sim = sim if sim is not None else TideSim()
        self._max = max_snapshots
        self._max_events = max_events
        self._rev = 0
        self._snaps: dict[int, dict] = {0: self.sim.snapshot().to_dict()}
        self._steps: list[tuple[int, dict]] = []
        self._listeners: list = []
        self._event_listeners: list = []
        self._cond = threading.Condition(threading.RLock())
        self._key_revs: dict[str, int] = {}
        self._events: list[LedgerEvent] = []
        self._t0 = time.monotonic()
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
            d["schema"] = DELTA_SCHEMA
            d["since"] = since
            d["rev"] = self._rev
            return d

    def digest(self, rev: int | None = None) -> str:
        with self._cond:
            if rev is None:
                return state_digest(self._snaps[self._rev])
            if rev not in self._snaps:
                raise KeyError(f"rev {rev} is no longer retained (current {self._rev})")
            return state_digest(self._snaps[rev])

    def key_rev(self, key: str | None) -> int:
        """Revision of one surface/actor key (0 means untouched)."""
        with self._cond:
            return self._key_revs.get(str(key), 0) if key is not None else 0

    def key_revs(self) -> dict[str, int]:
        """Read-only snapshot of the per-surface revision map."""
        with self._cond:
            return dict(self._key_revs)

    # -- event log -----------------------------------------------------------
    def events(self, since_rev: int = 0) -> list[dict]:
        with self._cond:
            return [e.to_dict() for e in self._events if e.rev > since_rev]

    def export_events_jsonl(self, path: str | Path, *, append: bool = False) -> int:
        rows = self.events(0)
        p = Path(path)
        if p.parent and not p.parent.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with open(p, mode) as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        return len(rows)

    # -- helpers -------------------------------------------------------------
    def _surface_for(self, action, actor_key: str | None = None) -> str:
        if hasattr(self.sim, "surface_for"):
            try:
                return str(self.sim.surface_for(action, actor_key))
            except Exception:
                pass
        app = getattr(self.sim, "app", "")
        return str(app or "world")

    def _check_expected(self, expect_rev, expect_key_rev, actor_key, surface) -> None:
        if expect_rev is not None and expect_rev != self._rev:
            raise StaleState(
                f"plan was for rev {expect_rev}; ledger is at rev {self._rev}"
            )
        if expect_key_rev is not None:
            key = actor_key if actor_key is not None else surface
            cur = self._key_revs.get(key, 0)
            if cur != expect_key_rev:
                raise StaleState(
                    f"key {key!r} is at rev {cur}; plan expected {expect_key_rev}"
                )

    def _commit_locked(self, action, out, actor_key, cause, source):
        """Commit one executed action.  Caller holds self._cond."""
        before = self._snaps[self._rev]
        before_hash = state_digest(before)
        after = self.sim.snapshot().to_dict()
        after_hash = state_digest(after)
        try:
            out.state_hash = after_hash
        except Exception:
            pass
        changed = after_hash != before_hash
        rev = self._rev
        event: LedgerEvent | None = None
        surface = self._surface_for(action, actor_key)
        if changed:
            self._rev += 1
            rev = self._rev
            self._snaps[rev] = after
            self._steps.append((rev, action))
            if len(self._snaps) > self._max:
                self._snaps.pop(min(self._snaps), None)
            self._key_revs[surface] = rev
            if actor_key is not None:
                self._key_revs[actor_key] = rev
            event = LedgerEvent(
                rev=rev,
                t_ms=int((time.monotonic() - self._t0) * 1000.0),
                source=source,
                app=surface,
                what=out.effect,
                before_hash=before_hash,
                after_hash=after_hash,
                cause=cause or "action:unknown",
                key=actor_key,
            )
            self._events.append(event)
            if len(self._events) > self._max_events:
                self._events = self._events[-self._max_events:]
        self.history.append({
            "rev": rev, "action": action, "ok": out.ok,
            "verified": out.verified, "effect": out.effect,
            "state_hash": out.state_hash, "app": surface,
            "cause": cause or "action:unknown",
        })
        self.history = self.history[-200:]
        self._cond.notify_all()
        return event

    def _notify(self, listeners, event_listeners, snap, event) -> None:
        if event is None:
            return
        for fn in listeners:
            try:
                fn(copy.deepcopy(snap), event.rev)
            except Exception:
                pass
        ed = event.to_dict()
        for fn in event_listeners:
            try:
                fn(copy.deepcopy(ed))
            except Exception:
                pass

    # -- write ---------------------------------------------------------------
    def apply(self, action, *, expect_rev: int | None = None,
              expect_key_rev: int | None = None, actor_key: str | None = None,
              cause: str | None = None, source: str = "action",
              allow_destructive: bool = False) -> Outcome:
        """Execute one action; optionally refuse if the world moved on.

        For a concurrent world the artificial latency is waited *outside* the
        ledger lock; the mutation + snapshot commit is a tiny critical section.
        """
        if isinstance(action, Action):
            action = action.to_dict()
        concurrent = bool(getattr(self.sim, "concurrent", False))

        if not concurrent:
            with self._cond:
                surface = self._surface_for(action, actor_key)
                self._check_expected(expect_rev, expect_key_rev, actor_key, surface)
                out = self.sim.step(action)
                event = self._commit_locked(action, out, actor_key, cause, source)
                listeners = list(self._listeners)
                elisteners = list(self._event_listeners)
                snap = copy.deepcopy(self._snaps[self._rev]) if listeners else None
            self._notify(listeners, elisteners, snap, event)
            return out

        # Phase 1: validate the expectation (briefly, under the lock).
        with self._cond:
            surface = self._surface_for(action, actor_key)
            self._check_expected(expect_rev, expect_key_rev, actor_key, surface)

        # External-I/O concurrent worlds (e.g. BrowserWorld over real
        # Chromium/CDP) execute the action outside the ledger lock; only the
        # commit is serialised.  TideSim/MultiAppWorld (apply_now) paths are
        # unchanged below.
        if hasattr(self.sim, "execute_unlocked"):
            if getattr(self.sim, "supports_deferred_commit", False):
                out = self.sim.execute_unlocked(
                    action, actor_key=actor_key,
                    allow_destructive=allow_destructive, cause=cause,
                    defer_commit=True)
            else:
                try:
                    out = self.sim.execute_unlocked(
                        action, actor_key=actor_key,
                        allow_destructive=allow_destructive, cause=cause)
                except TypeError:
                    out = self.sim.execute_unlocked(
                        action, actor_key=actor_key,
                        allow_destructive=allow_destructive)
            with self._cond:
                pending = getattr(out, "_deferred_commit", None)
                if callable(pending):
                    pending()
                    try:
                        del out._deferred_commit
                    except Exception:
                        pass
                event = self._commit_locked(action, out, actor_key, cause, source)
                listeners = list(self._listeners)
                elisteners = list(self._event_listeners)
                snap = copy.deepcopy(self._snaps[self._rev]) if listeners else None
            self._notify(listeners, elisteners, snap, event)
            return out

        # Phase 2: deterministic latency outside the lock so different
        # surfaces genuinely overlap in wall-clock time.
        delay_ms = 0.0
        if hasattr(self.sim, "latency_ms"):
            try:
                delay_ms = float(self.sim.latency_ms(action))
            except Exception:
                delay_ms = 0.0
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)

        # Phase 3: re-check, mutate and commit (no sleeping in this section).
        with self._cond:
            surface = self._surface_for(action, actor_key)
            self._check_expected(expect_rev, expect_key_rev, actor_key, surface)
            if hasattr(self.sim, "apply_now"):
                out = self.sim.apply_now(action, actor_key=actor_key,
                                         allow_destructive=allow_destructive)
            else:  # duck-typed world with concurrent=True
                try:
                    out = self.sim.step(action, actor_key=actor_key,
                                        allow_destructive=allow_destructive)
                except TypeError:
                    out = self.sim.step(action)
            event = self._commit_locked(action, out, actor_key, cause, source)
            listeners = list(self._listeners)
            elisteners = list(self._event_listeners)
            snap = copy.deepcopy(self._snaps[self._rev]) if listeners else None

        # Phase 4: push listeners outside the lock.
        self._notify(listeners, elisteners, snap, event)
        return out

    def ingest_event(self, source: str, app: str, what: str, *,
                     cause: str = "external", key: str | None = None,
                     mutator=None) -> LedgerEvent:
        """Record an external user/OS event; bumps global + per-key revision.

        `mutator` (optional) is called with the world to model the change the
        event describes, e.g. ``lambda w: setattr(w, "active_app", "notes")``.
        """
        with self._cond:
            before = self._snaps[self._rev]
            before_hash = state_digest(before)
            if mutator is not None:
                try:
                    mutator(self.sim)
                except TypeError:
                    mutator()
            after = self.sim.snapshot().to_dict()
            after_hash = state_digest(after)
            self._rev += 1
            rev = self._rev
            self._snaps[rev] = after
            self._steps.append((rev, {"op": "ingest_event", "source": source, "what": what}))
            if len(self._snaps) > self._max:
                self._snaps.pop(min(self._snaps), None)
            self._key_revs[app] = rev
            if key is not None:
                self._key_revs[key] = rev
            event = LedgerEvent(
                rev=rev,
                t_ms=int((time.monotonic() - self._t0) * 1000.0),
                source=source,
                app=app,
                what=what,
                before_hash=before_hash,
                after_hash=after_hash,
                cause=cause,
                key=key,
            )
            self._events.append(event)
            if len(self._events) > self._max_events:
                self._events = self._events[-self._max_events:]
            self._cond.notify_all()
            snap = copy.deepcopy(after)
            listeners = list(self._listeners)
            elisteners = list(self._event_listeners)
        self._notify(listeners, elisteners, snap, event)
        return event

    def ingest_snapshot(self, snapshot, *, source: str = "ax", what: str = "state",
                        cause: str = "external", key: str | None = None,
                        t_ms: int | None = None) -> LedgerEvent | None:
        """Record an observed ``tide.state.v0`` snapshot as a new revision.

        Unlike ``ingest_event`` (which mutates the simulated world), this accepts a
        state observed from outside the world (e.g. the read-only AX observer).
        Returns the new LedgerEvent, or None when the snapshot digest equals the
        current revision (no revision is burned for an unchanged snapshot).
        """
        after = snapshot.to_dict() if hasattr(snapshot, "to_dict") else snapshot
        after = copy.deepcopy(after)
        if not isinstance(after, dict):
            raise TypeError("snapshot must be a dict or tide.protocol.State")
        with self._cond:
            before = self._snaps[self._rev]
            before_hash = state_digest(before)
            after_hash = state_digest(after)
            if after_hash == before_hash:
                return None
            self._rev += 1
            rev = self._rev
            self._snaps[rev] = after
            self._steps.append((rev, {"op": "ingest_snapshot", "source": source}))
            if len(self._snaps) > self._max:
                self._snaps.pop(min(self._snaps), None)
            app = str(after.get("app", "") or "")
            self._key_revs[app] = rev
            if key is not None:
                self._key_revs[key] = rev
            event = LedgerEvent(
                rev=rev,
                t_ms=int((time.monotonic() - self._t0) * 1000.0) if t_ms is None else int(t_ms),
                source=source,
                app=app,
                what=what,
                before_hash=before_hash,
                after_hash=after_hash,
                cause=cause,
                key=key,
            )
            self._events.append(event)
            if len(self._events) > self._max_events:
                self._events = self._events[-self._max_events:]
            self._cond.notify_all()
            snap = copy.deepcopy(after)
            listeners = list(self._listeners)
            elisteners = list(self._event_listeners)
        self._notify(listeners, elisteners, snap, event)
        return event

    # -- subscriptions -------------------------------------------------------
    def subscribe(self, fn):
        """fn(state_dict, rev) on every state-changing commit. Returns unsubscribe."""
        with self._cond:
            self._listeners.append(fn)

        def unsubscribe():
            with self._cond:
                try:
                    self._listeners.remove(fn)
                except ValueError:
                    pass

        return unsubscribe

    def subscribe_events(self, fn):
        """fn(event_dict) on every committed LedgerEvent. Returns unsubscribe."""
        with self._cond:
            self._event_listeners.append(fn)

        def unsubscribe():
            with self._cond:
                try:
                    self._event_listeners.remove(fn)
                except ValueError:
                    pass

        return unsubscribe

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

    def wait_for_event(self, predicate, timeout_ms: float = 1000.0) -> dict | None:
        """Block until predicate(event_dict) is true. Returns the event or None."""
        deadline = time.monotonic() + timeout_ms / 1000.0
        with self._cond:
            while True:
                for ev in self._events:
                    d = ev.to_dict()
                    if predicate(d):
                        return d
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(min(remaining, 0.05))


__all__ = ["Ledger", "StaleState"]
