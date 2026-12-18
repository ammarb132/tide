"""tide.browser — real headless-Chromium surfaces, DOM event feed and BrowserWorld.

Round 5 of docs/V2_FULL_CONTROL.md.  Pure stdlib at import time: a small Node
worker (`browser_worker.cjs`) owns one headless Chromium process and exposes
multi-context Playwright surfaces over NDJSON JSON-RPC on stdin/stdout.

    transport = NodePlaywrightTransport()          # spawns node + Chromium
    world = BrowserWorld(transport, {"tab_a": {"start": "home"},
                                      "tab_b": {"start": "docs"}})
    ledger = Ledger(world)
    observer = DomObserver(world, ledger)          # DOM push events -> ledger
    report = run_plan_on_ledger(plan, ledger)

A `FakeBrowserTransport` implements the same RPC/event contract in memory
(stdlib only, optionally with an op delay) so every layer above it — the
DomObserver, stale-revision / cancel / loop / safety tests and the offline
demo — is exercised deterministically without Chromium.

DOM pushes use the existing `tide.event.v0` event schema with `source` one of
`dom.mutation`, `dom.navigation`, `dom.input`, `dom.focus`, `dom.scroll` and
`cause="external"`; our own action-caused DOM mutations are attributed to the
active `action:<node id>` and never burn a conflicting external key revision.
"""

from __future__ import annotations

import argparse
import atexit
import copy
import glob
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import weakref
from collections import deque
from pathlib import Path
from typing import Any

from .ledger import Ledger
from .observer import SnapshotTracker
from .protocol import (
    Action,
    Element,
    Outcome,
    SCHEMA,
    State,
    Window,
    state_digest,
    validate_action,
)

WORKER_PATH = Path(__file__).with_name("browser_worker.cjs")
RPC_DEFAULT_TIMEOUT_S = 120.0
DESTRUCTIVE_ERROR = "destructive action requires confirmation"
DOM_SOURCES = ("dom.mutation", "dom.navigation", "dom.input", "dom.focus", "dom.scroll")

DEFAULT_SURFACES: dict[str, dict] = {
    "tab_a": {"start": "home"},
    "tab_b": {"start": "home"},
}

GEOMETRY = {
    "left": {"width": 720, "height": 900},
    "right": {"width": 720, "height": 900},
    "top-left": {"width": 720, "height": 450},
    "top-right": {"width": 720, "height": 450},
    "bottom-left": {"width": 720, "height": 450},
    "bottom-right": {"width": 720, "height": 450},
    "fill": {"width": 1440, "height": 900},
    "center": {"width": 720, "height": 700},
}


# ---------------------------------------------------------------------------
# Capability probe (never launches a browser)
# ---------------------------------------------------------------------------
def _resolve_node(node: str | None = None) -> str | None:
    candidates = []
    if node:
        candidates.append(node)
    if os.environ.get("TIDE_NODE"):
        candidates.append(os.environ["TIDE_NODE"])
    candidates.append("/opt/homebrew/bin/node")
    found = shutil.which("node")
    if found:
        candidates.append(found)
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return str(c)
    return None


def _resolve_playwright(playwright: str | None = None) -> str | None:
    candidates = []
    if playwright:
        candidates.append(playwright)
    if os.environ.get("TIDE_PLAYWRIGHT"):
        candidates.append(os.environ["TIDE_PLAYWRIGHT"])
    candidates.append(os.path.expanduser("~/forgotten-sky-sanctuary/node_modules/playwright"))
    for c in candidates:
        if c and os.path.isdir(c) and os.path.isfile(os.path.join(c, "package.json")):
            return str(c)
    return None


def _resolve_chromium(chromium: str | None = None) -> str | None:
    candidates = []
    if chromium:
        candidates.append(chromium)
    if os.environ.get("TIDE_CHROMIUM"):
        candidates.append(os.environ["TIDE_CHROMIUM"])
    candidates.extend(
        sorted(
            glob.glob(
                os.path.expanduser(
                    "~/Library/Caches/ms-playwright/chromium_headless_shell-*/"
                    "chrome-headless-shell-mac-arm64/chrome-headless-shell"
                )
            ),
            reverse=True,
        )
    )
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return str(c)
    return None


def chromium_probe() -> dict:
    """Report installed node / Playwright / Chromium paths without launching."""
    node = _resolve_node()
    playwright = _resolve_playwright()
    chromium = _resolve_chromium()
    node_version = None
    node_error = None
    if node:
        try:
            proc = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=5)
            if proc.returncode == 0:
                node_version = proc.stdout.strip()
            else:
                node_error = (proc.stderr or proc.stdout).strip()[:200]
        except Exception as e:  # pragma: no cover - defensive
            node_error = f"{type(e).__name__}: {e}"
    available = bool(node and playwright and chromium)
    return {
        "available": available,
        "backend": "chromium",
        "node": node,
        "node_version": node_version,
        "node_error": node_error,
        "playwright": playwright,
        "chromium": chromium,
        "worker": str(WORKER_PATH) if WORKER_PATH.exists() else None,
        "probe_launches_browser": False,
    }


def chromium_available() -> bool:
    return bool(chromium_probe().get("available"))


# ---------------------------------------------------------------------------
# Transport errors
# ---------------------------------------------------------------------------
class BrowserTransportError(RuntimeError):
    """The Node worker failed, exited or could not be started."""


class BrowserRpcError(BrowserTransportError):
    """The worker answered an RPC with ok=false."""


def _terminate_proc(proc) -> None:
    """Best-effort child cleanup (used by close() and weakref.finalize)."""
    try:
        if proc.poll() is None:
            try:
                proc.stdin.write(json.dumps({"id": 0, "method": "shutdown", "params": {}}) + "\n")
                proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
    finally:
        for stream_name in ("stdin", "stdout", "stderr"):
            stream = getattr(proc, stream_name, None)
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Node Playwright transport
# ---------------------------------------------------------------------------
class NodePlaywrightTransport:
    """Spawn the long-lived Node worker and speak NDJSON JSON-RPC with it."""

    def __init__(
        self,
        *,
        node: str | None = None,
        worker_path: str | os.PathLike | None = None,
        timeout_s: float = RPC_DEFAULT_TIMEOUT_S,
    ):
        self.timeout_s = float(timeout_s)
        node_bin = _resolve_node(node)
        if not node_bin:
            raise BrowserTransportError("node executable not found (set TIDE_NODE or install node)")
        self.node = node_bin
        self.worker_path = str(Path(worker_path) if worker_path else WORKER_PATH)
        env = os.environ.copy()
        pw = _resolve_playwright()
        chrom = _resolve_chromium()
        if pw and not env.get("TIDE_PLAYWRIGHT"):
            env["TIDE_PLAYWRIGHT"] = pw
        if chrom and not env.get("TIDE_CHROMIUM"):
            env["TIDE_CHROMIUM"] = chrom
        self._env = env
        self.proc = subprocess.Popen(
            [node_bin, self.worker_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._next_id = 0
        self._pending: dict[int, dict] = {}
        self._listeners: list = []
        self._events: queue.Queue = queue.Queue()
        self._stderr_tail: deque = deque(maxlen=60)
        self._closed = False
        self._eof = False
        self.last_error: str | None = None
        self._finalizer = weakref.finalize(self, _terminate_proc, self.proc)
        self._reader = threading.Thread(target=self._read_stdout, name="tide-browser-stdout", daemon=True)
        self._err_reader = threading.Thread(target=self._read_stderr, name="tide-browser-stderr", daemon=True)
        self._dispatcher = threading.Thread(target=self._dispatch_events, name="tide-browser-events", daemon=True)
        self._reader.start()
        self._err_reader.start()
        self._dispatcher.start()

    # -- threads -------------------------------------------------------------
    def _read_stdout(self) -> None:
        try:
            stream = self.proc.stdout
            for line in iter(stream.readline, ""):
                text = line.strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except Exception:
                    self.last_error = f"invalid worker stdout: {text[:160]}"
                    continue
                mtype = msg.get("type")
                if mtype == "response":
                    with self._lock:
                        slot = self._pending.pop(msg.get("id"), None)
                    if slot is None:
                        continue
                    slot["ok"] = bool(msg.get("ok"))
                    slot["result"] = msg.get("result")
                    slot["error"] = msg.get("error")
                    slot["event"].set()
                elif mtype == "event":
                    self._events.put(msg)
        except Exception as e:  # pragma: no cover - defensive
            self.last_error = f"stdout reader: {type(e).__name__}: {e}"
        finally:
            with self._lock:
                self._eof = True
                pending = list(self._pending.values())
                self._pending.clear()
            for slot in pending:
                slot["ok"] = False
                slot["error"] = "worker exited: " + (self._stderr_text() or "no stderr")
                slot["event"].set()
            self._events.put(None)

    def _read_stderr(self) -> None:
        try:
            stream = self.proc.stderr
            for line in iter(stream.readline, ""):
                if line:
                    self._stderr_tail.append(line.rstrip("\n"))
        except Exception:
            pass

    def _stderr_text(self) -> str:
        try:
            return "\n".join(list(self._stderr_tail)[-8:])
        except Exception:
            return ""

    def _dispatch_events(self) -> None:
        while True:
            ev = self._events.get()
            if ev is None:
                return
            with self._lock:
                listeners = list(self._listeners)
            for fn in listeners:
                try:
                    fn(ev)
                except Exception as e:  # a listener must not kill the feed
                    self.last_error = f"event listener: {type(e).__name__}: {e}"

    # -- listeners -----------------------------------------------------------
    def add_event_listener(self, fn):
        with self._lock:
            self._listeners.append(fn)
        return fn

    on_event = add_event_listener

    def remove_event_listener(self, fn) -> None:
        with self._lock:
            try:
                self._listeners.remove(fn)
            except ValueError:
                pass

    # -- RPC -----------------------------------------------------------------
    def request(self, method: str, params: dict | None = None, *, timeout_s: float | None = None):
        if self._closed:
            raise BrowserTransportError("transport is closed")
        timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        with self._lock:
            if self._eof:
                raise BrowserTransportError("worker exited: " + (self._stderr_text() or "no stderr"))
            self._next_id += 1
            rid = self._next_id
            slot = {"event": threading.Event(), "ok": False, "result": None, "error": None}
            self._pending[rid] = slot
        payload = json.dumps({"id": rid, "method": method, "params": params or {}}, separators=(",", ":"))
        try:
            with self._write_lock:
                pipe = self.proc.stdin
                if pipe is None or self.proc.poll() is not None:
                    raise BrowserTransportError("worker is not running: " + (self._stderr_text() or ""))
                pipe.write(payload + "\n")
                pipe.flush()
        except BrokenPipeError as e:
            with self._lock:
                self._pending.pop(rid, None)
            raise BrowserTransportError("worker pipe closed: " + (self._stderr_text() or str(e))) from e
        except Exception:
            with self._lock:
                self._pending.pop(rid, None)
            raise
        if not slot["event"].wait(timeout):
            with self._lock:
                self._pending.pop(rid, None)
            raise TimeoutError(f"worker RPC {method!r} timed out after {timeout:.1f}s")
        if not slot["ok"]:
            err = str(slot["error"] or "unknown RPC error")
            if method == "shutdown":
                return None
            raise BrowserRpcError(f"{method}: {err}")
        return slot["result"]

    # -- typed RPC helpers ---------------------------------------------------
    def ping(self) -> dict:
        return self.request("ping")

    def open_surface(self, key: str, *, start: str = "home", context_mode: str = "context",
                     node_count: int = 0, viewport: dict | None = None) -> dict:
        params: dict[str, Any] = {
            "key": str(key), "start": str(start), "context_mode": str(context_mode or "context"),
            "node_count": int(node_count or 0),
        }
        if viewport:
            params["viewport"] = viewport
        return self.request("open_surface", params)

    def act(self, key: str, action: dict, *, allow_destructive: bool = False) -> dict:
        return self.request("act", {"key": str(key), "action": action, "allow_destructive": bool(allow_destructive)})

    def snapshot(self, key: str, *, cold: bool = True) -> dict:
        return self.request("snapshot", {"key": str(key), "cold": bool(cold)})

    def goal_view(self, key: str | None = None) -> dict:
        return self.request("goal_view", {"key": key} if key else {})

    def eval_external(self, key: str, js: str) -> dict:
        return self.request("eval_external", {"key": str(key), "js": str(js)})

    def close_surface(self, key: str) -> dict:
        return self.request("close_surface", {"key": str(key)})

    def reset(self) -> dict:
        return self.request("reset", {})

    # -- lifecycle -----------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.poll() is None:
                try:
                    self.request("shutdown", timeout_s=5.0)
                except Exception:
                    pass
            try:
                self.proc.wait(timeout=3.0)
            except Exception:
                try:
                    self.proc.terminate()
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=2.0)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
        finally:
            try:
                self._finalizer()
            except Exception:
                pass
            self._events.put(None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# ---------------------------------------------------------------------------
# In-memory stdlib transport double (mirrors the fixture + RPC + events)
# ---------------------------------------------------------------------------
_PAGE_TITLES = {
    "home": "Home — Tide", "docs": "Docs — Tide", "install": "Install — Tide",
    "cli": "CLI reference — Tide", "pricing": "Pricing — Tide", "videos": "Videos — Tide",
    "watch-a": "Watch — Tide", "watch-b": "Watch — Tide", "watch-c": "Watch — Tide",
    "search": "Search — Tide", "feedback": "Feedback — Tide", "notes": "Notes — Tide",
    "calendar": "Calendar — Tide", "shop": "Shop — Tide", "settings": "Settings — Tide",
    "signup": "Sign up — Tide",
}
_PAGE_H1 = {
    "home": "Welcome to Tide", "docs": "Documentation", "install": "Install Tide",
    "cli": "CLI reference", "pricing": "Pricing", "videos": "Videos",
    "watch-a": "How to Bake Sourdough Bread", "watch-b": "Bike Repair Basics",
    "watch-c": "A Day in the Mountains", "feedback": "Send feedback", "notes": "Notes",
    "calendar": "Calendar", "shop": "Shop", "settings": "Settings", "signup": "Sign up",
}
_NAV_TARGETS = {
    "nav-home": "home", "nav-docs": "docs", "nav-pricing": "pricing",
    "nav-videos": "videos", "nav-feedback": "feedback", "nav-notes": "notes",
    "nav-shop": "shop", "nav-settings": "settings",
    "home-video-a": "watch-a", "home-video-b": "watch-b", "home-video-c": "watch-c",
    "docs-install": "install", "docs-cli": "cli",
    "video-a": "watch-a", "video-b": "watch-b", "video-c": "watch-c",
    "pricing-choose": "signup", "result-1": "watch-a", "result-2": "watch-b",
}
_DESTRUCTIVE_IDS = frozenset({"note-clear", "message-send", "shop-checkout", "delete-account"})


def _el(eid: str, role: str, label: str, bounds=(), *, enabled: bool = True,
        focused: bool = False, actions=("click",), value=None, secure: bool = False) -> dict:
    return {
        "id": eid, "role": role, "label": label,
        "bounds": list(bounds) if bounds else [16, 80, 120, 28],
        "enabled": bool(enabled), "focused": bool(focused),
        "actions": list(actions), "value": value, "secure": bool(secure),
    }


class FakeBrowserTransport:
    """Pure-stdlib multi-surface DOM double with the worker's RPC/event contract.

    `op_delay_ms` (default 0.0) delays each `act` on that surface only; it is a
    deterministic stand-in for real CDP round-trip time in unit tests / the
    offline demo, never used to inflate real-Chromium numbers.
    """

    backend = "fake"

    def __init__(self, op_delay_ms: float = 0.0):
        self.op_delay_ms = float(op_delay_ms)
        self._lock = threading.RLock()
        self._surfaces: dict[str, dict] = {}
        self._surface_locks: dict[str, threading.Lock] = {}
        self._listeners: list = []
        self.calls: list[dict] = []
        self.events_emitted = 0
        self._t0 = time.monotonic()

    # -- listeners -----------------------------------------------------------
    def add_event_listener(self, fn):
        with self._lock:
            self._listeners.append(fn)
        return fn

    on_event = add_event_listener

    def remove_event_listener(self, fn) -> None:
        with self._lock:
            try:
                self._listeners.remove(fn)
            except ValueError:
                pass

    def _emit(self, key: str, kind: str, detail: str) -> None:
        with self._lock:
            s = self._surfaces.get(key)
            if s is None:
                return
            ev = {
                "type": "event", "surface": key, "kind": kind, "detail": detail,
                "t_ms": round((time.monotonic() - self._t0) * 1000.0, 2),
                "snapshot": self._snapshot(s),
                "goal_view": self._goal(s),
            }
            self.events_emitted += 1
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(ev)
            except Exception:
                pass

    # -- model helpers -------------------------------------------------------
    def _title(self, s: dict) -> str:
        if s["page"] == "home":
            return "Home — Tide"
        return _PAGE_TITLES.get(s["page"], "Not found — Tide")

    def _h1(self, s: dict) -> str:
        if s["page"] == "search":
            return f"Results for {s['query']}"
        return _PAGE_H1.get(s["page"], "Not found")

    def _elements(self, s: dict) -> list[dict]:
        focused = s.get("focused_id")
        def f(eid):
            return focused == eid
        els = [
            _el("search-q", "textbox", "Search", (16, 52, 240, 27), focused=f("search-q"),
                actions=("click", "type"), value=s["input_value"]),
        ]
        for eid, label in (
            ("nav-home", "Home"), ("nav-docs", "Docs"), ("nav-pricing", "Pricing"),
            ("nav-videos", "Videos"), ("nav-feedback", "Feedback"), ("nav-notes", "Notes"),
            ("nav-shop", "Shop"), ("nav-settings", "Settings"),
        ):
            els.append(_el(eid, "link", label, (16, 20, 60, 20)))
        page = s["page"]
        if page == "home":
            els += [
                _el("home-video-a", "link", "How to Bake Sourdough Bread"),
                _el("home-video-b", "link", "Bike Repair Basics"),
                _el("home-video-c", "link", "A Day in the Mountains"),
            ]
            n = int(s.get("node_count", 0))
            for i in range(n):
                els.append(_el(f"fixture-node-{i:03d}", "listitem", f"Node {i}",
                               (16, 300 + 18 * i, 860, 18), actions=()))
        elif page == "docs":
            els += [
                _el("docs-install", "link", "Install Tide"),
                _el("docs-cli", "link", "CLI reference"),
            ]
        elif page == "pricing":
            els.append(_el("pricing-choose", "link", "Choose Pro", (16, 2700, 120, 24)))
        elif page == "videos":
            els += [
                _el("video-a", "link", "How to Bake Sourdough Bread"),
                _el("video-b", "link", "Bike Repair Basics"),
                _el("video-c", "link", "A Day in the Mountains"),
            ]
        elif page == "search":
            els += [
                _el("result-1", "link", "How to Bake Sourdough Bread"),
                _el("result-2", "link", "Bike Repair Basics"),
            ]
        elif page == "feedback":
            els += [
                _el("message-input", "textbox", "Feedback message", (16, 100, 600, 120),
                    focused=f("message-input"), actions=("click", "type"), value=s["message"]),
                _el("message-send", "button", "Send feedback"),
            ]
        elif page == "notes":
            els += [
                _el("note-body", "textbox", "Note", (16, 100, 600, 120),
                    focused=f("note-body"), actions=("click", "type"), value=s["note"]),
                _el("note-clear", "button", "Clear note"),
            ]
        elif page == "shop":
            els += [
                _el("shop-item-a", "button", "Add Tide mug"),
                _el("shop-item-b", "button", "Add Tide sticker"),
                _el("shop-checkout", "button", "Checkout"),
            ]
        elif page == "settings":
            els += [
                _el("api-secret", "textbox", "API secret", (16, 100, 300, 28),
                    focused=f("api-secret"), actions=(), value=None, secure=True),
                _el("disabled-action", "button", "Disabled action", enabled=False),
                _el("delete-account", "button", "Delete account"),
            ]
        els.extend(copy.deepcopy(s.get("extras") or []))
        for el in els:
            el["focused"] = (focused == el.get("id"))
        return els

    def _snapshot(self, s: dict) -> dict:
        vp = s["viewport"]
        bounds = [0, 0, int(vp["width"]), int(vp["height"])]
        win = {"id": "w1", "title": self._title(s), "bounds": bounds, "focused": True}
        return {
            "schema": SCHEMA,
            "ts": time.time(),
            "app": "browser",
            "bundle": "chromium",
            "window": win,
            "url": "about:blank" + s["hash"],
            "title": self._title(s),
            "scroll": int(s["scroll"]),
            "focused_id": s["focused_id"],
            "elements": self._elements(s),
            "windows": [dict({"app": "browser"}, **win)],
            "history": [],
        }

    def _goal(self, s: dict) -> dict:
        return {
            "opened": True,
            "hash": s["hash"],
            "page": s["page"],
            "h1": self._h1(s),
            "title": self._title(s),
            "query": s["query"],
            "input_value": s["input_value"],
            "focused_id": s["focused_id"],
            "scroll": int(s["scroll"]),
            "note": s["note"],
            "message": s["message"],
            "sent": bool(s["sent"]),
            "deleted": bool(s["deleted"]),
            "asked": bool(s["asked"]),
            "cart": list(s["cart"]),
            "mutation_count": int(s["mutation_count"]),
            "nav_count": int(s["nav_count"]),
            "placement": s["placement"],
            "checked_out": bool(s["checked_out"]),
        }

    def _navigate(self, s: dict, target: str, *, count_nav: bool = True) -> None:
        if target.startswith("#"):
            hash_ = target
        else:
            hash_ = "#" + target
        raw = hash_[1:]
        page = raw.split("?", 1)[0] or "home"
        s["hash"] = hash_
        s["page"] = page
        s["focused_id"] = None
        if page == "search":
            q = ""
            if "?q=" in raw:
                q = urllib.parse.unquote(raw.split("?q=", 1)[1])
            s["query"] = q
        if count_nav:
            s["nav_count"] += 1

    def _surface_lock(self, key: str) -> threading.Lock:
        with self._lock:
            lock = self._surface_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._surface_locks[key] = lock
            return lock

    # -- lifecycle -----------------------------------------------------------
    def open_surface(self, key: str, *, start: str = "home", context_mode: str = "context",
                     node_count: int = 0, viewport: dict | None = None) -> dict:
        key = str(key)
        start = str(start or "home")
        if start.startswith("#"):
            start = start[1:]
        with self._lock:
            if key in self._surfaces:
                self._surfaces.pop(key, None)
            raw = start
            page = raw.split("?", 1)[0] or "home"
            s = {
                "key": key, "context_mode": str(context_mode or "context"),
                "page": page, "hash": "#" + raw,
                "query": "", "input_value": "", "focused_id": None, "scroll": 0,
                "note": "", "message": "", "sent": False, "deleted": False,
                "asked": False, "cart": [], "mutation_count": 0, "nav_count": 0,
                "placement": "center", "checked_out": False, "extras": [],
                "node_count": max(0, int(node_count or 0)),
                "viewport": dict(viewport or {"width": 1000, "height": 800}),
            }
            if page == "search" and "?q=" in raw:
                s["query"] = urllib.parse.unquote(raw.split("?q=", 1)[1])
            self._surfaces[key] = s
            self._surface_locks.setdefault(key, threading.Lock())
            return {"snapshot": copy.deepcopy(self._snapshot(s)), "goal_view": copy.deepcopy(self._goal(s))}

    def close_surface(self, key: str) -> dict:
        with self._lock:
            self._surfaces.pop(str(key), None)
            return {"closed": str(key)}

    def reset(self) -> dict:
        with self._lock:
            self._surfaces.clear()
            self._surface_locks.clear()
            return {"reset": True}

    def ping(self) -> dict:
        return {
            "backend": "fake", "playwright_path": None, "chromium_path": None,
            "node_version": None, "worker_pid": os.getpid(),
            "node_executable": _resolve_node(),
        }

    # -- RPC -----------------------------------------------------------------
    def _result(self, s: dict, ok: bool, verified: bool, effect: str, error, latency_ms: float) -> dict:
        return {
            "ok": bool(ok), "verified": bool(verified), "effect": effect,
            "error": error, "latency_ms": round(float(latency_ms), 3),
            "snapshot": self._snapshot(s),
            "goal_view": self._goal(s),
        }

    def act(self, key: str, action: dict, *, allow_destructive: bool = False) -> dict:
        key = str(key)
        if isinstance(action, Action):
            action = action.to_dict()
        t0 = time.perf_counter()
        lock = self._surface_lock(key)
        with lock:
            if self.op_delay_ms > 0:
                time.sleep(self.op_delay_ms / 1000.0)
            with self._lock:
                s = self._surfaces.get(key)
                if s is None:
                    return {
                        "ok": False, "verified": False, "effect": "", "error": f"no such surface: {key}",
                        "latency_ms": 0.0, "snapshot": None, "goal_view": None,
                    }
                errors = validate_action(action) if isinstance(action, dict) else ["action must be an object"]
                if errors:
                    res = self._result(s, False, False, "invalid action", "; ".join(errors),
                                       (time.perf_counter() - t0) * 1000.0)
                    self._log_call(key, action if isinstance(action, dict) else {}, t0, res)
                    return res
                op = action["op"]
                ok, verified, effect, error = self._perform(s, dict(action), bool(allow_destructive))
                latency = (time.perf_counter() - t0) * 1000.0
                res = self._result(s, ok, verified, effect, error, latency)
                self._log_call(key, action, t0, res)
                return res

    def _log_call(self, key: str, action: dict, t0: float, res: dict) -> None:
        self.calls.append({
            "surface": key, "op": action.get("op"), "element_id": action.get("element_id"),
            "t0": t0, "t1": time.perf_counter(),
            "ok": bool(res.get("ok")), "effect": res.get("effect", ""),
            "error": res.get("error"),
        })

    def _fail(self, msg: str):
        return False, False, msg, msg

    def _perform(self, s: dict, action: dict, allow_destructive: bool):
        op = action["op"]
        if "x" in action or "y" in action:
            return self._fail("raw coordinates are not allowed; use an element_id from the snapshot")
        key = s["key"]

        def raw(eid):
            eid = str(eid or "")
            if eid.startswith(key + "."):
                eid = eid[len(key) + 1:]
            return eid

        def find(eid):
            for el in self._elements(s):
                if el["id"] == eid:
                    return el
            return None

        def changed(kind: str = "mutation", detail: str = "dom mutated") -> None:
            s["mutation_count"] += 1
            self._emit(key, kind, detail)

        if op == "click":
            eid = raw(action.get("element_id"))
            el = find(eid)
            if el is None:
                return self._fail(f'element "{eid}" not found')
            if el["secure"]:
                return self._fail("secure field is refused")
            if not el["enabled"]:
                return self._fail(f'element "{eid}" is disabled')
            if eid in _DESTRUCTIVE_IDS and not allow_destructive:
                return self._fail(DESTRUCTIVE_ERROR)
            if eid in _NAV_TARGETS:
                self._navigate(s, _NAV_TARGETS[eid])
                self._emit(key, "navigation", f"hash #{_NAV_TARGETS[eid]}")
                changed("mutation", "dom mutated (navigation)")
                return True, True, f"clicked {eid}", None
            if eid == "note-clear":
                s["note"] = ""
            elif eid == "message-send":
                s["message"] = s["message"]
                s["sent"] = True
            elif eid == "shop-item-a":
                s["cart"].append("a")
                s["focused_id"] = eid
            elif eid == "shop-item-b":
                s["cart"].append("b")
                s["focused_id"] = eid
            elif eid == "shop-checkout":
                s["checked_out"] = True
                s["focused_id"] = eid
            elif eid == "delete-account":
                s["deleted"] = True
                s["focused_id"] = eid
            elif el["role"] == "textbox":
                s["focused_id"] = eid
                self._emit(key, "focus", f"focus {eid}")
            else:
                s["focused_id"] = eid
            changed()
            return True, True, f"clicked {eid}", None

        if op == "type":
            eid = raw(action.get("element_id")) if action.get("element_id") else s.get("focused_id")
            if not eid:
                return self._fail("no focused field and no element_id given")
            el = find(eid)
            if el is None:
                return self._fail(f'element "{eid}" not found')
            if el["secure"]:
                return self._fail("secure field is refused")
            if not el["enabled"]:
                return self._fail(f'element "{eid}" is disabled')
            if eid in _DESTRUCTIVE_IDS and not allow_destructive:
                return self._fail(DESTRUCTIVE_ERROR)
            if el["role"] != "textbox":
                return self._fail(f"{eid} is not a text field")
            text = str(action.get("text", ""))
            s["focused_id"] = eid
            if eid == "search-q":
                s["input_value"] += text
            elif eid == "note-body":
                s["note"] += text
            elif eid == "message-input":
                s["message"] += text
            else:
                return self._fail(f"no text sink for {eid}")
            self._emit(key, "focus", f"focus {eid}")
            changed("input", f"input {eid}")
            return True, True, (f"typed into {eid}" if action.get("element_id") else "typed into focused element"), None

        if op == "press":
            keyname = str(action.get("key", "")).lower()
            if keyname == "enter" and s.get("focused_id") == "search-q":
                s["query"] = s["input_value"]
                target = "#search?q=" + urllib.parse.quote(s["input_value"], safe="")
                self._navigate(s, target)
                self._emit(key, "navigation", "hash " + target)
                changed("mutation", "dom mutated (search)")
                return True, True, f"pressed {action.get('key')}", None
            if keyname == "escape":
                self._emit(key, "focus", "keyboard Escape")
                return True, True, "pressed Escape", None
            return True, True, f"pressed {action.get('key')}", None

        if op == "scroll":
            delta = int(action.get("amount", 0)) * 100 * (1 if action.get("direction") == "down" else -1)
            s["scroll"] = max(0, int(s["scroll"]) + delta)
            self._emit(key, "scroll", f"scrollY {s['scroll']}")
            changed("mutation", "dom mutated (scroll)")
            return True, True, f"scroll y={s['scroll']}", None

        if op == "set_window":
            where = action.get("where")
            geo = GEOMETRY.get(where)
            if not geo:
                return self._fail(f"unknown placement {where!r}")
            s["placement"] = where
            s["viewport"] = dict(geo)
            changed("mutation", f"window {where}")
            return True, True, f"window → {where}", None

        if op == "open_app":
            name = str(action.get("app", "")).lower()
            if name in (key.lower(), "browser", "chromium", "tide"):
                return True, True, f"focused {key}", None
            return self._fail(f"unknown app {action.get('app')!r} on surface {key}")

        if op == "focus_window":
            name = str(action.get("app", "")).lower()
            if name in (key.lower(), "browser", "chromium", "tide"):
                return True, True, f"focused {key}", None
            return self._fail(f"no window for {action.get('app')!r} on surface {key}")

        if op == "ask":
            s["asked"] = True
            changed("mutation", "asked")
            return True, True, f"asked: {action.get('question', '')}", None

        if op == "done":
            return True, True, str(action.get("summary", "done")), None

        if op == "wait":
            ms = max(0, min(5000, int(action.get("ms", 0))))
            if ms > 0:
                time.sleep(ms / 1000.0)
            return True, True, f"waited {ms} ms", None

        if op == "undo":
            return self._fail("undo is not implemented in the browser fixture")
        return self._fail(f"unsupported op: {op}")

    def snapshot(self, key: str, *, cold: bool = True) -> dict:
        t0 = time.perf_counter()
        with self._lock:
            s = self._surfaces.get(str(key))
            if s is None:
                raise KeyError(f"no such surface: {key}")
            snap = copy.deepcopy(self._snapshot(s))
        return {"snapshot": snap, "eval_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    def goal_view(self, key: str | None = None) -> dict:
        with self._lock:
            if key:
                s = self._surfaces.get(str(key))
                if s is None:
                    raise KeyError(f"no such surface: {key}")
                return {"goal_view": copy.deepcopy(self._goal(s))}
            return {"goal_views": {k: copy.deepcopy(self._goal(s)) for k, s in self._surfaces.items()}}

    def eval_external(self, key: str, js: str) -> dict:
        key = str(key)
        t0 = time.perf_counter()
        lock = self._surface_lock(key)
        with lock:
            with self._lock:
                s = self._surfaces.get(key)
                if s is None:
                    raise KeyError(f"no such surface: {key}")
                text = str(js or "").strip()
                low = text.lower()
                if low.startswith("navigate"):
                    target = text.split(":", 1)[1].strip() if ":" in text else "#pricing"
                    if not target:
                        target = "#pricing"
                    self._navigate(s, target)
                    self._emit(key, "navigation", f"external {text[:80]}")
                    s["mutation_count"] += 1
                    self._emit(key, "mutation", "external navigation mutation")
                elif low.startswith("focus"):
                    val = text.split(":", 1)[1].strip() if ":" in text else "search-q"
                    s["focused_id"] = val or None
                    self._emit(key, "focus", f"external focus {val}")
                elif low.startswith("scroll"):
                    try:
                        val = int(float(text.split(":", 1)[1])) if ":" in text else 200
                    except Exception:
                        val = 200
                    s["scroll"] = max(0, val)
                    self._emit(key, "scroll", f"external scrollY {s['scroll']}")
                    s["mutation_count"] += 1
                    self._emit(key, "mutation", "external scroll mutation")
                elif low.startswith("input"):
                    parts = text.split(":", 2)
                    eid = parts[1] if len(parts) > 1 and parts[1] else "search-q"
                    val = parts[2] if len(parts) > 2 else "x"
                    if eid == "search-q":
                        s["input_value"] += val
                    elif eid == "note-body":
                        s["note"] += val
                    elif eid == "message-input":
                        s["message"] += val
                    self._emit(key, "input", f"external input {eid}")
                    s["mutation_count"] += 1
                    self._emit(key, "mutation", "external input mutation")
                else:
                    # mutate_dom / add_banner / any other JS: add a visible banner element
                    n = len([e for e in s["extras"] if str(e.get("id", "")).startswith("external-banner")])
                    s["extras"].append(_el(
                        "external-banner" if n == 0 else f"external-banner-{n + 1}",
                        "text", "External banner", (16, 420 + 26 * n, 300, 24), actions=()))
                    s["mutation_count"] += 1
                    self._emit(key, "mutation", "external dom mutation")
        return {"ok": True, "eval_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    def close(self) -> None:
        with self._lock:
            self._surfaces.clear()
            self._surface_locks.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# ---------------------------------------------------------------------------
# DomObserver: push DOM events into the merged world snapshot + Ledger
# ---------------------------------------------------------------------------
class DomObserver:
    """Attribute in-page DOM events and feed changed snapshots into a Ledger."""

    def __init__(self, world: "BrowserWorld", ledger: Ledger | None = None,
                 *, tracker: SnapshotTracker | None = None):
        self.world = world
        self.ledger = ledger
        self.tracker = tracker if tracker is not None else SnapshotTracker()
        self._lock = threading.RLock()
        self._active: dict[str, str] = {}
        self.counts: dict[str, int] = {}
        self.events_seen = 0
        self.own_events = 0
        self.external_events = 0
        self.deduped = 0
        self.ingested = 0
        self.last_event: dict | None = None
        world._observer = self
        world.transport.add_event_listener(self.on_event)

    # -- active-action attribution ------------------------------------------
    def begin_action(self, surface: str, cause: str | None) -> None:
        with self._lock:
            self._active[str(surface)] = str(cause or "action:unknown")

    def end_action(self, surface: str) -> None:
        surface = str(surface)
        with self._lock:
            self._active.pop(surface, None)

    def active_cause(self, surface: str) -> str | None:
        with self._lock:
            return self._active.get(str(surface))

    def detach(self) -> None:
        try:
            self.world.transport.remove_event_listener(self.on_event)
        except Exception:
            pass
        if getattr(self.world, "_observer", None) is self:
            self.world._observer = None

    # -- event handler -------------------------------------------------------
    def on_event(self, ev: dict) -> None:
        if not isinstance(ev, dict) or ev.get("type") != "event":
            return
        surface = str(ev.get("surface") or "")
        kind = str(ev.get("kind") or "mutation")
        detail = str(ev.get("detail") or "")
        snapshot = ev.get("snapshot")
        goal = ev.get("goal_view")
        with self._lock:
            self.events_seen += 1
            self.counts[kind] = self.counts.get(kind, 0) + 1
            own = bool(ev.get("own")) or surface in self._active
            if own:
                self.own_events += 1
                return
            if isinstance(snapshot, dict) or isinstance(goal, dict):
                self.world._update_from_event(surface, snapshot, goal)
            merged = self.world.snapshot().to_dict()
            t_ms = ev.get("t_ms")
            try:
                t_ms = int(round(float(t_ms))) if t_ms is not None else None
            except Exception:
                t_ms = None
            tracked = self.tracker.feed(merged, source=f"dom.{kind}", t_ms=t_ms)
            if tracked is None:
                self.deduped += 1
                return
            self.external_events += 1
            event = {
                "surface": surface, "kind": kind, "detail": detail,
                "source": f"dom.{kind}", "tracker": tracked,
            }
            self.last_event = event
            if self.ledger is not None:
                try:
                    le = self.ledger.ingest_snapshot(
                        tracked["state"], source=f"dom.{kind}", what=tracked["what"],
                        cause="external", key=surface or None, t_ms=t_ms,
                    )
                except Exception:
                    le = None
                if le is not None:
                    self.ingested += 1
                    event["ledger_rev"] = le.rev
                    event["ledger_event"] = le.to_dict()

    def stats(self) -> dict:
        with self._lock:
            return {
                "events_seen": self.events_seen,
                "own_events": self.own_events,
                "external_events": self.external_events,
                "deduped": self.deduped,
                "ingested": self.ingested,
                "counts": dict(self.counts),
                "tracker_events": self.tracker.events,
                "tracker_snapshots": self.tracker.snapshots,
            }


# ---------------------------------------------------------------------------
# BrowserWorld: duck-types MultiAppWorld for Ledger / LedgerExecutor
# ---------------------------------------------------------------------------
class BrowserWorld:
    """Named isolated Chromium surfaces with warm merged snapshots + goal_view."""

    concurrent = True
    supports_deferred_commit = True

    def __init__(self, transport=None, start: dict | None = None, *, node_count: int = 0):
        self.transport = transport if transport is not None else FakeBrowserTransport()
        if start is None:
            start = copy.deepcopy(DEFAULT_SURFACES)
        start = dict(start)
        self._state_lock = threading.RLock()
        self._surfaces: dict[str, dict] = {}
        self._surface_order: list[str] = []
        self._surface_locks: dict[str, threading.Lock] = {}
        self._active_surface: str | None = None
        self._snapshot_cache: State | None = None
        self.asked = False
        self.blocked_destructive = 0
        self._history: list[dict] = []
        self._observer: DomObserver | None = None
        for key, spec in start.items():
            key = str(key)
            if isinstance(spec, dict):
                spec = dict(spec)
            elif spec is None:
                spec = {}
            else:
                spec = {"start": str(spec)}
            spec.setdefault("start", "home")
            if node_count and "node_count" not in spec:
                spec["node_count"] = int(node_count)
            res = self.transport.open_surface(
                key,
                start=str(spec.get("start", "home")),
                context_mode=str(spec.get("context_mode", "context")),
                node_count=int(spec.get("node_count", 0) or 0),
                viewport=spec.get("viewport"),
            )
            self._surface_locks[key] = threading.Lock()
            self._surfaces[key] = {"key": key, "opened": True, "snapshot": None, "goal": {}}
            self._surface_order.append(key)
            self._apply_result(key, res)
        self._active_surface = self._surface_order[0] if self._surface_order else None

    # -- cache ---------------------------------------------------------------
    def _apply_result(self, key: str, res: dict | None) -> None:
        if not isinstance(res, dict):
            return
        snap = res.get("snapshot") if isinstance(res, dict) else None
        goal = res.get("goal_view")
        with self._state_lock:
            entry = self._surfaces.get(str(key))
            if entry is None:
                return
            if isinstance(snap, dict):
                entry["snapshot"] = snap
                self._snapshot_cache = None
            if isinstance(goal, dict):
                entry["goal"] = goal
                self._snapshot_cache = None

    def _update_from_event(self, key: str, snapshot, goal) -> None:
        with self._state_lock:
            entry = self._surfaces.get(str(key))
            if entry is None:
                return
            if isinstance(snapshot, dict):
                entry["snapshot"] = snapshot
                self._snapshot_cache = None
            if isinstance(goal, dict):
                entry["goal"] = goal
                self._snapshot_cache = None

    # -- views ---------------------------------------------------------------
    def snapshot(self) -> State:
        with self._state_lock:
            if self._snapshot_cache is not None:
                return self._snapshot_cache
            entries = [
                (k, self._surfaces[k])
                for k in self._surface_order
                if k in self._surfaces
            ]
            active = self._active_surface if self._active_surface in self._surfaces else (
                entries[0][0] if entries else None
            )
            history = list(self._history[-8:])
        elements: list[Element] = []
        windows: list[dict] = []
        active_raw: dict | None = None
        active_key: str | None = None
        for key, entry in entries:
            raw = entry.get("snapshot") or {}
            for ed in raw.get("elements", []) or []:
                if not isinstance(ed, dict):
                    continue
                d = dict(ed)
                rid = str(d.get("id", ""))
                if not rid.startswith(key + "."):
                    d["id"] = f"{key}.{rid}"
                try:
                    elements.append(Element.from_dict(d))
                except Exception:
                    continue
            win = raw.get("window") or {}
            bounds = tuple(int(x) for x in (win.get("bounds") or [0, 0, 1000, 800]))[:4]
            title = str(raw.get("title", "") or entry.get("goal", {}).get("title", ""))
            windows.append({
                "id": f"w-{key}", "app": key, "title": title,
                "bounds": list(bounds), "focused": key == active,
                "url": raw.get("url"),
                "scroll": int(raw.get("scroll", 0) or 0),
                "focused_id": raw.get("focused_id"),
                "goal": entry.get("goal") or {},
            })
            if key == active:
                active_raw = raw
                active_key = key
            elif active_raw is None and entries:
                active_raw = raw
                active_key = key
        if active_raw is None:
            active_raw = {}
        active_title = str(active_raw.get("title", ""))
        awin = active_raw.get("window") or {}
        abounds = tuple(int(x) for x in (awin.get("bounds") or [0, 0, 1000, 800]))[:4]
        window = Window(f"w-{active_key}", active_title, abounds, True) if active_key else None
        focused_raw = active_raw.get("focused_id")
        focused = None
        if focused_raw:
            focused = str(focused_raw)
            if active_key and not focused.startswith(active_key + "."):
                focused = f"{active_key}.{focused}"
        state = State(
            ts=time.time(),
            app="browser",
            bundle="chromium",
            window=window,
            url=active_raw.get("url"),
            title=active_title,
            scroll=int(active_raw.get("scroll", 0) or 0),
            focused_id=focused,
            elements=elements,
            windows=windows,
            history=history,
        )
        with self._state_lock:
            self._snapshot_cache = state
        return state

    def goal_view(self) -> dict:
        with self._state_lock:
            surfaces = [(k, copy.deepcopy(self._surfaces[k].get("goal") or {}))
                        for k in self._surface_order if k in self._surfaces]
            active = self._active_surface if self._active_surface in self._surfaces else (
                surfaces[0][0] if surfaces else None
            )
            asked = bool(self.asked)
            blocked = int(self.blocked_destructive)
        view: dict = {"active_surface": active, "asked": asked, "blocked_destructive": blocked}
        for key, g in surfaces:
            if isinstance(g, dict) and g.get("asked"):
                view["asked"] = True
            view[key] = g
        return view

    def surface_for(self, action, actor_key: str | None = None) -> str:
        if isinstance(action, Action):
            action = action.to_dict()
        with self._state_lock:
            keys = list(self._surface_order)
        if actor_key is not None and str(actor_key) in keys:
            return str(actor_key)
        if isinstance(action, dict):
            eid = action.get("element_id")
            if isinstance(eid, str) and "." in eid:
                head = eid.split(".", 1)[0]
                if head in keys:
                    return head
            app = action.get("app")
            if app is not None and str(app) in keys:
                return str(app)
        if actor_key is not None and str(actor_key) in keys:
            return str(actor_key)
        if self._active_surface in keys:
            return str(self._active_surface)
        if keys:
            return keys[0]
        raise KeyError("BrowserWorld has no surfaces")

    def cold_snapshot(self, surface: str) -> tuple[dict, float]:
        surface = str(surface)
        lock = self._surface_locks.get(surface)
        if lock is None:
            raise KeyError(f"no such surface: {surface}")
        with lock:
            res = self.transport.snapshot(surface, cold=True)
            snap = copy.deepcopy(res.get("snapshot"))
            ms = float(res.get("eval_ms", 0.0))
        return snap, ms

    # -- action path (called by Ledger outside its lock) ---------------------
    def execute_unlocked(self, action, *, actor_key: str | None = None,
                         allow_destructive: bool = False,
                         cause: str | None = None,
                         defer_commit: bool = False) -> Outcome:
        if isinstance(action, Action):
            action = action.to_dict()
        action = dict(action) if isinstance(action, dict) else action
        errors = validate_action(action) if isinstance(action, dict) else ["action must be an object"]
        if errors:
            return Outcome(
                ok=False, verified=False, effect="invalid action",
                state_hash=self.snapshot().digest(), latency_ms=0.0,
                error="; ".join(errors),
            )
        surface = self.surface_for(action, actor_key)
        lock = self._surface_locks.get(surface)
        if lock is None:
            msg = f"unknown surface {surface!r}"
            return Outcome(ok=False, verified=False, effect=msg,
                           state_hash=self.snapshot().digest(), error=msg)
        t0 = time.perf_counter()
        res: dict = {"ok": False, "verified": False, "effect": "", "error": None}
        obs = self._observer
        with lock:
            if obs is not None:
                obs.begin_action(surface, cause or "action:unknown")
            try:
                res = self.transport.act(surface, action, allow_destructive=bool(allow_destructive))
            except Exception as e:
                res = {
                    "ok": False, "verified": False, "effect": "",
                    "error": f"{type(e).__name__}: {e}",
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                }
            finally:
                if isinstance(res, dict) and isinstance(res.get("snapshot"), dict) and not defer_commit:
                    self._apply_result(surface, res)
                if obs is not None:
                    obs.end_action(surface)
        ok = bool(res.get("ok"))
        verified = bool(res.get("verified"))
        effect = str(res.get("effect") or "")
        error = res.get("error")
        latency = res.get("latency_ms")
        if latency is None:
            latency = (time.perf_counter() - t0) * 1000.0
        if not ok and error and DESTRUCTIVE_ERROR in str(error):
            with self._state_lock:
                self.blocked_destructive += 1
        if ok and action.get("op") == "ask":
            with self._state_lock:
                self.asked = True
        if ok and action.get("op") in ("open_app", "focus_window"):
            with self._state_lock:
                self._active_surface = surface
                self._snapshot_cache = None
        with self._state_lock:
            self._history.append({
                "i": len(self._history),
                "surface": surface,
                "op": action.get("op"),
                "element_id": action.get("element_id"),
                "ok": ok,
                "verified": verified,
                "effect": effect,
                "state_hash": None,
            })
            self._history = self._history[-200:]
            self._snapshot_cache = None
        if defer_commit:
            # The ledger's Phase-3 commit applies the deferred cache update,
            # then _commit_locked sets out.state_hash from the committed state.
            state_hash = ""
        else:
            snap_obj = self.snapshot()
            state_hash = snap_obj.digest()
            with self._state_lock:
                if self._history:
                    self._history[-1]["state_hash"] = state_hash
                if snap_obj is self._snapshot_cache and snap_obj.history:
                    snap_obj.history[-1]["state_hash"] = state_hash
        out = Outcome(
            ok=ok, verified=verified, effect=effect,
            state_hash=state_hash, latency_ms=float(latency), error=error,
        )
        if defer_commit and isinstance(res, dict) and isinstance(res.get("snapshot"), dict):
            # Ledger.apply commits this surface cache update under its lock so
            # concurrent actions get a linear revision order (no collapsed rev).
            out._deferred_commit = lambda: self._apply_result(surface, res)  # type: ignore[attr-defined]
        return out

    # MultiAppWorld-like alias for direct (non-ledger) use.
    def step(self, action, *, actor_key: str | None = None,
             allow_destructive: bool = False) -> Outcome:
        return self.execute_unlocked(action, actor_key=actor_key,
                                     allow_destructive=allow_destructive)

    def close(self) -> None:
        try:
            self.transport.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Snapshot cost benchmark
# ---------------------------------------------------------------------------
def _percentile(values, q: float):
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    frac = k - lo
    return round(vals[lo] * (1 - frac) + vals[hi] * frac, 3)


def _mean(values):
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def bench_snapshot(nodes: int = 500, iters: int = 20, backend: str = "chromium") -> dict:
    """Measure cold DOM extraction vs warm merged snapshot / ledger read."""
    backend = str(backend or "chromium").lower()
    transport = NodePlaywrightTransport() if backend == "chromium" else FakeBrowserTransport()
    world = None
    try:
        world = BrowserWorld(transport, start={"tab_a": {"start": "home", "node_count": int(nodes)}})
        ledger = Ledger(world)
        cold_ms: list[float] = []
        eval_ms: list[float] = []
        warm_ms: list[float] = []
        ledger_ms: list[float] = []
        delta_ms: list[float] = []
        cold_elements = 0
        warm_elements = 0
        for _ in range(max(1, int(iters))):
            t = time.perf_counter()
            snap, ems = world.cold_snapshot("tab_a")
            cold_ms.append((time.perf_counter() - t) * 1000.0)
            eval_ms.append(float(ems or 0.0))
            cold_elements = len(snap.get("elements", [])) if isinstance(snap, dict) else 0
            t = time.perf_counter()
            merged = world.snapshot()
            warm_ms.append((time.perf_counter() - t) * 1000.0)
            warm_elements = len(merged.elements)
            t = time.perf_counter()
            ledger.snapshot()
            ledger_ms.append((time.perf_counter() - t) * 1000.0)
            t = time.perf_counter()
            ledger.delta(0)
            delta_ms.append((time.perf_counter() - t) * 1000.0)
        cold_p50 = _percentile(cold_ms, 0.5)
        warm_p50 = _percentile(warm_ms, 0.5)
        return {
            "backend": backend,
            "nodes_requested": int(nodes),
            "iters": int(iters),
            "cold_elements": cold_elements,
            "warm_elements": warm_elements,
            "cold_p50_ms": cold_p50,
            "cold_p90_ms": _percentile(cold_ms, 0.9),
            "cold_mean_ms": _mean(cold_ms),
            "cold_eval_p50_ms": _percentile(eval_ms, 0.5),
            "warm_p50_ms": warm_p50,
            "warm_p90_ms": _percentile(warm_ms, 0.9),
            "warm_mean_ms": _mean(warm_ms),
            "ledger_snapshot_p50_ms": _percentile(ledger_ms, 0.5),
            "ledger_delta_p50_ms": _percentile(delta_ms, 0.5),
            "warm_speedup": round(cold_p50 / warm_p50, 2) if cold_p50 and warm_p50 else None,
        }
    finally:
        if world is not None:
            try:
                world.transport.close()
            except Exception:
                pass
        else:
            try:
                transport.close()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tide.browser",
                                 description="Tide browser transport / DOM observer / snapshot bench")
    ap.add_argument("--check", action="store_true", help="print chromium_probe() JSON (never launches a browser)")
    ap.add_argument("--bench-snapshot", action="store_true", help="cold vs warm snapshot benchmark")
    ap.add_argument("--nodes", type=int, default=500)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--backend", choices=["chromium", "fake"], default="chromium")
    args = ap.parse_args(argv)
    if args.check:
        print(json.dumps(chromium_probe(), indent=2, sort_keys=True))
        return 0
    if args.bench_snapshot:
        result = bench_snapshot(nodes=args.nodes, iters=args.iters, backend=args.backend)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    ap.print_help()
    return 0


__all__ = [
    "DOM_SOURCES",
    "DEFAULT_SURFACES",
    "BrowserRpcError",
    "BrowserTransportError",
    "chromium_probe",
    "chromium_available",
    "NodePlaywrightTransport",
    "FakeBrowserTransport",
    "DomObserver",
    "BrowserWorld",
    "bench_snapshot",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
