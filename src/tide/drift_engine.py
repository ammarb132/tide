"""tide.drift_engine — execute Tide actions on the Drift local Mac engine.

Tide is the brain: plans (``tide.plan.v0``), a causal ledger, risk labels and
verification.  Drift — the local voice controller in the sibling ``drift`` checkout —
is the hands: ``desktop.actions.EverydayActions.execute(Decision)`` knows how to
launch apps, place windows, type, press keys and click accessibility targets on a
real Mac, with its own safety checks.  This module is the seam between them.

Use::

    engine = DriftEngine(live=True, source="/path/to/drift")
    outcome = engine.execute({"op": "open_app", "app": "notes"})
    # outcome.ok        Drift reported success
    # outcome.verified  the read-only AX snapshot changed (or `expect` matched)
    # or under the DAG scheduler (serialised on the one Drift engine):
    report = run_plan(plan, engine.execute, max_parallel=4)

Safety rules:
- ``live=False`` is the default: the action is mapped and returned as a dry run,
  nothing is sent to the Mac.
- Mapping is pure, stdlib-only and refuses anything it cannot express with a
  Drift decision (no raw coordinates, no guessing a target).
- A live action is only attempted if the state can be read first.  After Drift
  runs, state is re-read (``tide.mac.app_snapshot``) and the node is ``verified``
  only if the snapshot digest changed or the caller's ``expect`` predicate holds.
  Drift's own success flag is necessary, never sufficient.
- One Drift engine has mutable controller state, so live calls are serialised.

Requires Drift's own environment (PyObjC and its checkout) only when actually
executing; importing this module is stdlib-only.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .protocol import Outcome, state_digest, validate_action
from .tasks import goal_ok

__all__ = [
    "DriftCall",
    "MappedAction",
    "map_action",
    "CallResult",
    "DriftTransport",
    "DriftEngine",
    "probe",
    "main",
]

# ---------------------------------------------------------------------------
# The mapping table (pure, stdlib only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DriftCall:
    """One Drift Decision: action_type, target_entity, media_command."""

    action_type: str
    target: str
    media: str = "none"

    def to_dict(self) -> dict:
        return {"action_type": self.action_type, "target": self.target, "media": self.media}


@dataclass(frozen=True)
class MappedAction:
    calls: tuple[DriftCall, ...] = ()
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.calls)

    def describe(self) -> str:
        return "; ".join(f"{c.action_type}:{c.target}" for c in self.calls)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "calls": [c.to_dict() for c in self.calls],
            "error": self.error,
        }


def _unsupported(msg: str) -> MappedAction:
    return MappedAction((), msg)


# Tide `set_window.where` -> Drift `window_mgmt` target (see MacController.execute).
_WINDOW_TARGETS = {
    "left": "left",
    "right": "right",
    "top": "top",
    "bottom": "bottom",
    "top-left": "top_left",
    "top-right": "top_right",
    "bottom-left": "bottom_left",
    "bottom-right": "bottom_right",
    "fill": "maximize",
    "center": "center",
}

# Tide `press.key` -> Drift keystroke targets (see MacController.execute).
_KEYS = {
    "enter": "enter",
    "return": "enter",
    "escape": "esc",
    "esc": "esc",
    "tab": "tab",
    "space": "space",
    "backspace": "backspace",
}

# Tide element role -> Drift target kind for `target("click", kind, query)`.
_CLICK_KINDS = {
    "link": "link",
    "button": "button",
    "textbox": "field",
    "tab": "tab",
    "menuitem": "label",
    "checkbox": "label",
    "radio": "label",
    "popup": "label",
}


def _state_dict(state: Any) -> dict:
    if state is None:
        return {}
    if hasattr(state, "to_dict"):
        state = state.to_dict()
    return state if isinstance(state, dict) else {}


def _element(state: Any, element_id: str) -> tuple[dict | None, str | None]:
    """Find an element in a state dict; returns (element, error)."""
    st = _state_dict(state)
    for e in st.get("elements") or []:
        if isinstance(e, dict) and e.get("id") == element_id:
            return e, None
    return None, f"element {element_id!r} is not in the current state"


def _click_call(element: dict, mode: str = "click") -> tuple[DriftCall | None, str | None]:
    if element.get("enabled") is False:
        return None, f"element {element.get('id')!r} is disabled"
    if element.get("secure"):
        return None, f"element {element.get('id')!r} is a secure field"
    role = str(element.get("role", ""))
    kind = _CLICK_KINDS.get(role)
    if kind is None:
        return None, f"clicking role {role!r} is not mapped by the Drift engine"
    label = str(element.get("label", "") or "").strip()
    if not label:
        return None, f"element {element.get('id')!r} has no label to target"
    if "|" in label:
        # Drift splits target strings on '|'; never let a label forge a target.
        return None, "label contains '|' which Drift's target syntax cannot carry"
    return DriftCall("target", f"{mode}|{kind}|{label}"), None


def map_action(action: dict, state: Any = None) -> MappedAction:
    """Map one validated ``tide.action.v0`` dict to Drift decision(s).

    Pure and deterministic.  ``state`` is only needed for actions that name an
    element (``click``, ``type`` with ``element_id``).  Unsupported actions return
    ``ok=False`` with a reason — they are never approximated.
    """
    errs = validate_action(action)
    if errs:
        return _unsupported("invalid action: " + "; ".join(errs))
    op = action["op"]

    if op == "open_app":
        return MappedAction((DriftCall("launch_app", str(action["app"]).strip()),))
    if op == "focus_window":
        if action.get("title"):
            return _unsupported("focus_window with a title is not mapped (Drift focuses by app)")
        return MappedAction((DriftCall("focus_app", str(action["app"]).strip()),))
    if op == "set_window":
        return MappedAction((DriftCall("window_mgmt", _WINDOW_TARGETS[action["where"]]),))
    if op == "type":
        text = action["text"]
        if "element_id" not in action:
            return MappedAction((DriftCall("keystroke", "type:" + text),))
        el, err = _element(state, action["element_id"])
        if err:
            return _unsupported(err)
        click, err = _click_call(el)
        if err:
            return _unsupported(err)
        return MappedAction((click, DriftCall("keystroke", "type:" + text)))
    if op == "click":
        if action.get("button", "left") != "left" or action.get("count", 1) != 1:
            return _unsupported("click with button='right' or count=2 is not mapped")
        el, err = _element(state, action["element_id"])
        if err:
            return _unsupported(err)
        call, err = _click_call(el)
        if err:
            return _unsupported(err)
        return MappedAction((call,))
    if op == "press":
        target = _KEYS.get(str(action["key"]).strip().lower())
        if target is None:
            return _unsupported(f"press key {action['key']!r} is not mapped by the Drift engine")
        return MappedAction((DriftCall("keystroke", target),))
    if op == "scroll":
        amount = int(action.get("amount", 1))
        count = "small" if amount == 1 else str(amount)
        return MappedAction((DriftCall("scroll", f"{action['direction']}|{count}"),))
    if op == "undo":
        return MappedAction((DriftCall("keystroke", "undo"),))
    if op == "ask":
        return _unsupported("'ask' is not an executable action (it needs a UI); refuse it")
    if op in ("wait", "done"):
        return _unsupported(f"{op!r} is handled locally by DriftEngine, not by Drift")
    return _unsupported(f"op {op!r} has no Drift mapping")


# ---------------------------------------------------------------------------
# Transport: Drift's EverydayActions on a private event loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CallResult:
    ok: bool
    effect: str = ""
    error: str | None = None


def _default_drift_source() -> Path:
    """Sibling ``drift`` checkout next to the Tide repo (no machine paths)."""
    root = Path(__file__).resolve().parents[2]       # .../tide
    return root.parent / "drift"


class DriftTransport:
    """Run ``DriftCall`` objects through Drift's real engine.

    Imports Drift lazily from ``source`` (default ``$TIDE_DRIFT_SOURCE`` or the
    sibling ``drift`` checkout).  Needs Drift's environment (PyObjC); tests inject a
    fake transport instead.
    """

    def __init__(self, source: str | Path | None = None, *, timeout_ms: float = 20000.0):
        self.source = Path(source).expanduser() if source else None
        self.timeout_ms = timeout_ms
        self._engine = None
        self._decision = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()

    def _ensure(self) -> None:
        with self._lock:
            if self._engine is not None:
                return
            src = self.source or (
                Path(os.environ["TIDE_DRIFT_SOURCE"]).expanduser()
                if os.environ.get("TIDE_DRIFT_SOURCE")
                else _default_drift_source()
            )
            src = src.resolve()
            if not (src / "desktop" / "actions.py").exists():
                raise FileNotFoundError(f"Drift checkout not found at {src}")
            if str(src) not in sys.path:
                sys.path.insert(0, str(src))
            from desktop.actions import EverydayActions  # type: ignore
            from decision_engine import Decision  # type: ignore

            self._decision = Decision
            self._engine = EverydayActions()
            loop = asyncio.new_event_loop()
            thread = threading.Thread(
                target=loop.run_forever, name="tide-drift-loop", daemon=True
            )
            thread.start()
            self._loop, self._thread = loop, thread

    def run(self, calls) -> list[CallResult]:
        """Execute calls in order; stop at the first failure."""
        self._ensure()
        out: list[CallResult] = []
        timeout = self.timeout_ms / 1000.0
        for call in calls:
            decision = self._decision(
                action_type=call.action_type,
                target_entity=call.target,
                media_command=call.media,
                confidence=1.0,
                requires_confirmation=0.0,
                latency_ms=0.0,
                used_fallback=True,
            )
            try:
                future = asyncio.run_coroutine_threadsafe(
                    self._engine.execute(decision), self._loop
                )
                res = future.result(timeout=timeout)
                ok = bool(getattr(res, "success", False))
                out.append(CallResult(
                    ok,
                    str(getattr(res, "output", "") or ""),
                    getattr(res, "error", None) if not ok else None,
                ))
            except Exception as e:  # timeout, import-time engine error, user error
                out.append(CallResult(False, "", f"{type(e).__name__}: {e}"))
            if not out[-1].ok:
                break
        return out

    def close(self) -> None:
        with self._lock:
            loop, thread = self._loop, self._thread
            self._loop = self._thread = None
            self._engine = None
        if loop is not None:
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# The Tide-facing engine
# ---------------------------------------------------------------------------


def _default_state() -> dict:
    from .mac import app_snapshot  # needs PyObjC (Ghosthand venv)

    return app_snapshot()


def _check_expect(expect, after: dict) -> bool:
    if expect is None:
        return True
    if isinstance(expect, dict):
        return bool(goal_ok(expect, after))
    return bool(expect(after))


class DriftEngine:
    """Synchronous Tide-facing facade over the Drift engine, with verification.

    ``execute(action, expect=...) -> tide.protocol.Outcome`` and can be passed
    directly to ``tide.schedule.run_plan(plan, engine.execute)``.  ``expect`` is a
    ``goal_ok`` expression over the post-action snapshot or a predicate callable.
    """

    def __init__(
        self,
        *,
        live: bool = False,
        source: str | Path | None = None,
        transport: Any = None,
        state_fn: Callable[[], dict] | None = None,
        timeout_ms: float = 20000.0,
        settle_ms: float = 0.0,
        poll_interval_ms: float = 25.0,
        on_snapshot: Callable[[dict, str], None] | None = None,
    ):
        self.live = bool(live)
        self._transport = transport if transport is not None else DriftTransport(
            source, timeout_ms=timeout_ms
        )
        self._state_fn = state_fn or _default_state
        self._dispatch = threading.Lock()
        self.settle_ms = max(0.0, float(settle_ms))
        self.poll_interval_ms = max(5.0, float(poll_interval_ms))
        self._on_snapshot = on_snapshot
        # Populated on every execute() call (None for local/dry-run operations).
        self.last_before_state: dict | None = None
        self.last_after_state: dict | None = None
        self.last_mapped: MappedAction | None = None

    # -- snapshot callback ---------------------------------------------------
    def _emit_snapshot(self, snapshot: dict | None, phase: str) -> None:
        cb = self._on_snapshot
        if cb is None or snapshot is None:
            return
        try:
            cb(snapshot, phase)
        except Exception:
            # A listener must never abort verification.
            pass

    # -- helpers -------------------------------------------------------------
    def _map(self, action: dict, *, needs_state: bool) -> tuple[MappedAction | None, dict | None, str | None]:
        state = None
        if needs_state:
            try:
                state = self._state_fn()
            except Exception as e:
                return None, None, f"cannot read state for mapping: {type(e).__name__}: {e}"
        mapped = map_action(action, state)
        if not mapped.ok:
            return None, state, mapped.error or "unmapped action"
        return mapped, state, None

    # -- main entry ----------------------------------------------------------
    def execute(self, action: dict, *, expect=None, settle_ms: float | None = None) -> Outcome:
        """Run one Tide action on Drift; verified only by read-back state.

        ``settle_ms`` optionally extends the post-action read-back window: the
        immediate read always happens first; only when it does not verify does
        a bounded retry loop re-read every ``poll_interval_ms``.
        """
        t0 = time.perf_counter()
        self.last_before_state = None
        self.last_after_state = None
        self.last_mapped = None

        effective_settle_ms = self.settle_ms if settle_ms is None else max(0.0, float(settle_ms))

        def done(ok, verified, effect="", state_hash="", error=None) -> Outcome:
            return Outcome(
                ok=bool(ok), verified=bool(verified), effect=effect,
                state_hash=state_hash, latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=error,
            )

        errs = validate_action(action)
        if errs:
            return done(False, False, error="invalid action: " + "; ".join(errs))
        op = action["op"]

        # Local, side-effect-free operations do not go to Drift.
        if op == "wait":
            ms = int(action["ms"])
            time.sleep(ms / 1000.0)
            return done(True, True, f"waited {ms} ms")
        if op == "done":
            return done(True, True, str(action.get("summary") or "done"))

        needs_state = op == "click" or (op == "type" and "element_id" in action)

        if not self.live:
            mapped, _state, err = self._map(action, needs_state=needs_state)
            if err is not None:
                return done(False, False, error=err)
            self.last_mapped = mapped
            return done(
                True, False, "dry-run: " + mapped.describe(),
                error="dry-run (no input sent)",
            )

        # Live: serialise on the one engine; read before; act; read after.
        with self._dispatch:
            try:
                before = self._state_fn()
            except Exception as e:
                return done(
                    False, False,
                    error=f"cannot read state before action: {type(e).__name__}: {e}",
                )
            mapped = map_action(action, before)
            if not mapped.ok:
                return done(False, False, error=mapped.error or "unmapped action")
            self.last_before_state = before
            self.last_mapped = mapped
            self._emit_snapshot(before, "before")
            desc = mapped.describe()

            results = self._transport.run(mapped.calls)
            ok = len(results) == len(mapped.calls) and all(r.ok for r in results)
            failed = next((r for r in results if not r.ok), None)
            if failed is not None and failed.error:
                return done(False, False, desc, error=failed.error)
            if not ok:
                return done(False, False, desc, error="Drift action failed")

            before_hash = state_digest(before)

            def read_back() -> tuple[dict | None, str, bool, str | None, bool]:
                """Return (after, sha, verified, error, fatal)."""
                try:
                    snap = self._state_fn()
                except Exception as e:
                    return (None, "", False,
                            f"cannot read state after action: {type(e).__name__}: {e}", True)
                sha = state_digest(snap)
                try:
                    if expect is None:
                        ok_v = sha != before_hash
                    else:
                        ok_v = _check_expect(expect, snap)
                except Exception as e:
                    return snap, sha, False, f"expectation error: {type(e).__name__}: {e}", True
                if expect is None and not ok_v:
                    err = "Drift reported success but no state change was observed"
                elif not ok_v:
                    err = "expectation not met"
                else:
                    err = None
                return snap, sha, bool(ok_v), err, False

            after, sha, verified, verr, fatal = read_back()
            if after is not None:
                self.last_after_state = after
            if not verified and fatal:
                # expect() raised or the state could not be read: do not retry.
                self._emit_snapshot(after, "after")
                return done(False, False, desc, sha, error=verr)
            if not verified and effective_settle_ms > 0:
                deadline = time.perf_counter() + effective_settle_ms / 1000.0
                while True:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    time.sleep(min(self.poll_interval_ms / 1000.0, remaining))
                    after, sha, verified, verr, fatal = read_back()
                    if after is not None:
                        self.last_after_state = after
                    if verified or fatal:
                        break
            self._emit_snapshot(self.last_after_state, "after")
            if not verified:
                return done(False, False, desc, sha, error=verr)

            effect = desc
            outputs = [r.effect for r in results if r.effect]
            if outputs:
                effect += " → " + "; ".join(outputs)
            return done(True, True, effect, sha)

    def close(self) -> None:
        close = getattr(self._transport, "close", None)
        if callable(close):
            close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def probe(source: str | Path | None = None) -> dict:
    """Report whether a Drift checkout is importable.  Read-only; sends nothing."""
    src = source or (
        Path(os.environ["TIDE_DRIFT_SOURCE"]).expanduser()
        if os.environ.get("TIDE_DRIFT_SOURCE")
        else _default_drift_source()
    )
    src = Path(src).expanduser().resolve()
    info: dict[str, Any] = {"source": str(src), "ok": False}
    if not (src / "desktop" / "actions.py").exists():
        info["error"] = "drift checkout not found (desktop/actions.py missing)"
        return info
    try:
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        import dataclasses

        from desktop.actions import EverydayActions  # type: ignore
        from decision_engine import Decision  # type: ignore

        info["ok"] = True
        info["engine"] = "desktop.actions.EverydayActions"
        info["decision"] = "decision_engine.Decision"
        info["execute"] = callable(getattr(EverydayActions, "execute", None))
        info["decision_fields"] = [f.name for f in dataclasses.fields(Decision)]
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m tide.drift_engine")
    p.add_argument("--source", default=None, help="path to the Drift checkout")
    p.add_argument("--check", action="store_true",
                   help="can Drift's engine be imported here? (sends nothing)")
    p.add_argument("--map", dest="map_json", default=None,
                   help="map one tide.action.v0 JSON object to Drift calls (dry run)")
    args = p.parse_args(argv)
    rc = 0
    if args.map_json is not None:
        try:
            action = json.loads(args.map_json)
        except json.JSONDecodeError as e:
            print(json.dumps({"ok": False, "error": f"bad JSON: {e}"}))
            return 2
        m = map_action(action)
        print(json.dumps(m.to_dict(), indent=2))
        rc = 0 if m.ok else 1
    if args.check:
        info = probe(args.source)
        print(json.dumps(info, indent=2))
        rc = 0 if info.get("ok") else 1
    if args.map_json is None and not args.check:
        p.print_help()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
