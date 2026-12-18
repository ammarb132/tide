"""tide.observer — read-only macOS state events into the Tide ledger.

Sprint 2 of docs/V2_FULL_CONTROL.md.  This module NEVER sends input.  It only
subscribes to notifications and reads accessibility state:

    AXObserver (focused window / focus / title / move / resize / layout)
        + NSWorkspace DidActivateApplication
        + a slow poll as a safety net (or the fallback when AX is unavailable)
    -> snapshot via tide.mac.app_snapshot (read-only)
    -> SnapshotTracker: digest-compare, emit an event only when the state changed
    -> optional Ledger.ingest_snapshot: every changed snapshot becomes a revision
       with cause="external" and a causal LedgerEvent (tide.event.v0)

Stdlib-only imports at module load.  PyObjC is imported lazily inside
``MacObserver.run`` so the tracker and ledger parts are testable everywhere.

    parser = python -m tide.observer --seconds 3 [--events out.jsonl] [--ledger]

    observer = MacObserver(ledger=Ledger())
    stats = observer.run(seconds=2)
"""

from __future__ import annotations

import copy
import json
import threading
import time
from pathlib import Path

from .ledger import Ledger, _diff
from .protocol import state_digest

__all__ = [
    "DEFAULT_AX_NOTIFICATIONS",
    "SnapshotTracker",
    "MacObserver",
    "mac_observer_available",
    "main",
]

# Notifications are attached on the frontmost application's AX element.
DEFAULT_AX_NOTIFICATIONS = (
    "kAXFocusedWindowChangedNotification",
    "kAXFocusedUIElementChangedNotification",
    "kAXTitleChangedNotification",
    "kAXWindowMovedNotification",
    "kAXWindowResizedNotification",
    "kAXLayoutChangedNotification",
)


def _as_dict(snapshot) -> dict:
    if hasattr(snapshot, "to_dict"):
        snapshot = snapshot.to_dict()
    if not isinstance(snapshot, dict):
        raise TypeError("snapshot must be a state dict or a tide.protocol.State")
    return snapshot


def _describe(delta: dict, initial: bool) -> str:
    """Short label of what changed, derived from a ledger delta."""
    if initial:
        return "baseline"
    parts = list((delta.get("scalars") or {}).keys())
    for key in ("elements", "window", "windows"):
        if key in delta:
            parts.append(key)
    return "+".join(parts) if parts else "changed"


class SnapshotTracker:
    """Turn a stream of snapshots into deduped change events.

    Pure stdlib.  ``feed`` returns an event dict only when the content digest
    changed since the previous snapshot; it also exposes the latest ``state``.
    """

    def __init__(self, *, on_change=None, clock=time.time):
        self.on_change = on_change
        self._clock = clock
        self._lock = threading.Lock()
        self._state: dict | None = None
        self._digest: str | None = None
        self.snapshots = 0
        self.events = 0
        self.last_event: dict | None = None
        self.history: list[dict] = []

    @property
    def state(self) -> dict | None:
        return self._state

    @property
    def digest(self) -> str | None:
        return self._digest

    def feed(self, snapshot, *, source: str = "ax", t_ms: int | None = None) -> dict | None:
        """Observe one snapshot; return an event dict if it differs from the last."""
        snap = copy.deepcopy(_as_dict(snapshot))
        digest = state_digest(snap)
        with self._lock:
            self.snapshots += 1
            if digest == self._digest:
                return None
            before = self._state
            before_hash = self._digest or ""
            delta = (
                _diff(before, snap)
                if before is not None
                else {"changed": True, "initial": True}
            )
            event = {
                "schema": "tide.observer.v0",
                "source": source,
                "app": str(snap.get("app", "") or ""),
                "what": _describe(delta, before is None),
                "before_hash": before_hash,
                "after_hash": digest,
                "t_ms": int(self._clock() * 1000) if t_ms is None else int(t_ms),
                "delta": delta,
                "state": snap,
            }
            self._state = snap
            self._digest = digest
            self.events += 1
            self.last_event = event
            self.history.append(event)
            if len(self.history) > 1000:
                self.history = self.history[-1000:]
        cb = self.on_change
        if cb is not None:
            cb(event)
        return event


def mac_observer_available() -> bool:
    """True when PyObjC's AXObserver + NSWorkspace bindings are importable."""
    try:
        import AppKit  # noqa: F401
        import ApplicationServices as AX
        import objc  # noqa: F401

        return all(
            hasattr(AX, name)
            for name in (
                "AXObserverCreate",
                "AXObserverAddNotification",
                "AXObserverGetRunLoopSource",
                "CFRunLoopAddSource",
                "CFRunLoopRunInMode",
            )
        )
    except Exception:
        return False


class MacObserver:
    """Event-driven, read-only observer of the frontmost Mac app.

    - AXObserver on the frontmost pid + NSWorkspace activation notifications.
    - Poll fallback: every ``poll_ms`` when no AXObserver could attach,
      otherwise a slow 1000 ms safety-net poll.
    - Each changed snapshot is optionally recorded on ``ledger`` via
      ``Ledger.ingest_snapshot`` (cause ``external``).

    ``snapshot_fn`` is injectable for tests; default is ``tide.mac.app_snapshot``.
    """

    def __init__(
        self,
        tracker: SnapshotTracker | None = None,
        *,
        ledger: Ledger | None = None,
        poll_ms: int = 100,
        snapshot_fn=None,
        max_nodes: int = 500,
        time_budget: float = 1.2,
        cause: str = "external",
    ):
        self.tracker = tracker if tracker is not None else SnapshotTracker()
        self.ledger = ledger
        self.poll_ms = max(10, int(poll_ms))
        self._snapshot_fn = snapshot_fn
        self.max_nodes = int(max_nodes)
        self.time_budget = float(time_budget)
        self.cause = cause
        self._lock = threading.Lock()
        self.counts = {"ax": 0, "workspace": 0, "poll": 0}
        self.last_error: str | None = None
        self._snapshots_seen = 0
        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._bg_stats: dict | None = None

    # -- state ---------------------------------------------------------------
    def _take_snapshot(self) -> dict:
        if self._snapshot_fn is not None:
            return self._snapshot_fn()
        from .mac import app_snapshot

        return app_snapshot(max_nodes=self.max_nodes, time_budget=self.time_budget)

    def _observe(self, source: str) -> dict | None:
        """Take one snapshot; record it; returns the change event if any."""
        try:
            snap = self._take_snapshot()
        except Exception as e:
            self.last_error = f"snapshot failed: {type(e).__name__}: {e}"
            return None
        try:
            with self._lock:
                ev = self.tracker.feed(snap, source=source)
        except Exception as e:
            self.last_error = f"tracker failed: {type(e).__name__}: {e}"
            return None
        if ev is not None and self.ledger is not None:
            try:
                self.ledger.ingest_snapshot(
                    ev["state"],
                    source=source,
                    what=ev["what"],
                    cause=self.cause,
                    key=ev["app"] or None,
                )
            except Exception as e:
                self.last_error = f"ledger failed: {type(e).__name__}: {e}"
        if ev is not None:
            self._snapshots_seen += 1
        return ev

    def observe_once(self, source: str = "poll") -> dict | None:
        """Take one synchronous snapshot through the same tracker/ledger path.

        Used by the live loop for a baseline or a clean post-action read.  The
        snapshot is deduped by ``SnapshotTracker``; an unchanged snapshot
        returns ``None`` and never burns a ledger revision.
        """
        return self._observe(source)

    # -- run loop ------------------------------------------------------------
    def run(self, seconds: float | None = None, *,
            stop_event: threading.Event | None = None) -> dict:
        """Block for ``seconds`` (or until interrupted) and return run stats.

        ``stop_event`` lets a caller stop a foreground or background run within
        one 50 ms run-loop tick.  ``run(seconds=...)`` stays backwards
        compatible.
        """
        try:
            import AppKit
            import ApplicationServices as AX
            import objc
        except Exception as e:  # pragma: no cover - non-macOS
            raise RuntimeError(
                "MacObserver needs PyObjC (AppKit + ApplicationServices + objc); "
                "run with a Python that has it, e.g. the Ghosthand venv, on macOS."
            ) from e

        ws = AppKit.NSWorkspace.sharedWorkspace()
        rl = AX.CFRunLoopGetCurrent()
        counts = self.counts
        self.last_error = None
        started = time.monotonic()
        rx = {"obs": None, "cb": None, "pid": None, "src": None}

        @objc.callbackFor(AX.AXObserverCreate)
        def on_ax(observer, element, notification, refcon):
            counts["ax"] += 1
            self._observe("ax")

        def detach() -> None:
            if rx["obs"] is not None:
                try:
                    AX.CFRunLoopRemoveSource(rl, rx["src"], AX.kCFRunLoopDefaultMode)
                except Exception:
                    pass
                rx.update(obs=None, cb=None, pid=None, src=None)

        def attach(pid: int) -> bool:
            detach()
            try:
                err, obs = AX.AXObserverCreate(int(pid), on_ax, None)
            except Exception as e:
                self.last_error = f"AXObserverCreate: {type(e).__name__}: {e}"
                return False
            if err != 0 or obs is None:
                self.last_error = f"AXObserverCreate returned {err}"
                return False
            try:
                src = AX.AXObserverGetRunLoopSource(obs)
                AX.CFRunLoopAddSource(rl, src, AX.kCFRunLoopDefaultMode)
                app_el = AX.AXUIElementCreateApplication(int(pid))
                for name in DEFAULT_AX_NOTIFICATIONS:
                    try:
                        AX.AXObserverAddNotification(obs, app_el, getattr(AX, name), None)
                    except Exception:
                        pass
            except Exception as e:
                self.last_error = f"AXObserver attach: {type(e).__name__}: {e}"
                return False
            rx.update(obs=obs, cb=on_ax, pid=int(pid), src=src)
            return True

        def on_activate(note) -> None:
            counts["workspace"] += 1
            self._observe("workspace")
            try:
                app = ws.frontmostApplication()
                if app is not None:
                    attach(app.processIdentifier())
            except Exception as e:
                self.last_error = f"workspace handler: {type(e).__name__}: {e}"

        token = None
        try:
            token = ws.notificationCenter().addObserverForName_object_queue_usingBlock_(
                AppKit.NSWorkspaceDidActivateApplicationNotification, None, None, on_activate
            )
        except Exception as e:
            self.last_error = f"NSWorkspace observe: {type(e).__name__}: {e}"

        ax_attached = False
        try:
            app = ws.frontmostApplication()
            if app is not None:
                ax_attached = attach(app.processIdentifier())
        except Exception as e:
            self.last_error = f"frontmost app: {type(e).__name__}: {e}"

        # baseline snapshot (emits "baseline" on first observation)
        counts["poll"] += 1
        self._observe("poll")
        last_poll = time.monotonic()
        deadline = None if seconds is None else started + float(seconds)

        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    break
                step = 0.05
                if deadline is not None:
                    step = min(step, max(0.001, deadline - now))
                AX.CFRunLoopRunInMode(AX.kCFRunLoopDefaultMode, step, False)
                now = time.monotonic()
                # AXObserver gives us events; the poll is only a safety net.
                cadence = (self.poll_ms if not ax_attached else max(self.poll_ms, 1000)) / 1000.0
                if now - last_poll >= cadence:
                    last_poll = now
                    counts["poll"] += 1
                    self._observe("poll")
        finally:
            if token is not None:
                try:
                    ws.notificationCenter().removeObserver_(token)
                except Exception:
                    pass
            detach()

        return {
            "seconds": round(time.monotonic() - started, 3),
            "ax_attached": bool(ax_attached),
            "workspace_attached": token is not None,
            "counts": dict(counts),
            "snapshots": self.tracker.snapshots,
            "events": self.tracker.events,
            "ledger_rev": None if self.ledger is None else self.ledger.rev,
            "last_error": self.last_error,
        }

    # -- background lifecycle ------------------------------------------------
    def start_background(self) -> threading.Thread:
        """Start ``run(seconds=None)`` on a daemon thread; returns the thread."""
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        stop_event = threading.Event()
        self._stop_event = stop_event
        self._bg_stats = None

        def _runner() -> None:
            try:
                self._bg_stats = self.run(seconds=None, stop_event=stop_event)
            except BaseException as e:  # keep a failure readable from stop()
                self.last_error = f"background observer failed: {type(e).__name__}: {e}"
                self._bg_stats = {
                    "seconds": 0.0,
                    "ax_attached": False,
                    "workspace_attached": False,
                    "counts": dict(self.counts),
                    "snapshots": self.tracker.snapshots,
                    "events": self.tracker.events,
                    "ledger_rev": None if self.ledger is None else self.ledger.rev,
                    "last_error": self.last_error,
                }

        thread = threading.Thread(target=_runner, name="tide-mac-observer", daemon=True)
        self._thread = thread
        thread.start()
        return thread

    def stop(self, timeout: float = 2.0) -> dict | None:
        """Stop a background run; returns its stats or ``None`` if never started."""
        thread = self._thread
        if thread is None:
            return None
        stop_event = self._stop_event
        if stop_event is not None:
            stop_event.set()
        if thread.is_alive():
            thread.join(timeout)
        stats = self._bg_stats
        if thread.is_alive():
            # Timed out joining: keep the handle so a later stop() can retry.
            return stats
        self._thread = None
        self._stop_event = None
        return stats

    def __enter__(self) -> "MacObserver":
        return self

    def __exit__(self, *exc) -> bool:
        self.stop()
        return False


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m tide.observer")
    p.add_argument("--seconds", type=float, default=2.0, help="observe for this long")
    p.add_argument("--poll-ms", type=int, default=100)
    p.add_argument("--events", default=None, help="write change events as JSONL here")
    p.add_argument("--ledger", action="store_true", help="record snapshots on a fresh Ledger")
    args = p.parse_args(argv)

    tracker = SnapshotTracker()
    ledger = Ledger() if args.ledger else None
    observer = MacObserver(tracker, ledger=ledger, poll_ms=args.poll_ms)
    stats = observer.run(seconds=args.seconds)

    if args.events:
        out = Path(args.events)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            for ev in tracker.history:
                f.write(json.dumps(ev, sort_keys=True) + "\n")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
