"""tide.world — a thread-safe, multi-surface deterministic desktop.

`MultiAppWorld` is the concurrent sibling of `TideSim`: five independent app
surfaces (chrome, safari, notes, calendar, mail) plus a logical window_manager
surface.  Each app has its own lock, so actions on different apps genuinely
overlap in wall-clock time while actions on the same app are serialised.  The
deterministic per-op latency profile makes parallel speedups measurable and
reproducible.

    world = MultiAppWorld({"chrome": {"opened": True}}, latency_scale=1.0)
    out = world.step({"op": "click", "element_id": "chrome.nav.docs"}, actor_key="chrome")

The world is a simulator double: it never touches the network and never sends
real input.  Destructive controls (`notes.trash`, `mail.send`) fail unless the
caller explicitly passes `allow_destructive=True`.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any

from .protocol import (
    Action,
    Element,
    Outcome,
    State,
    WINDOW_PLACES,
    Window,
    validate_action,
)
from .sim import GEOMETRY

APPS = ("chrome", "safari", "notes", "calendar", "mail")
BROWSERS = ("chrome", "safari")
PAGES = ("home", "docs", "pricing", "search", "news", "shop")
NAV_PAGES = ("home", "docs", "pricing", "news", "shop")
SURFACES = tuple(sorted(APPS + ("window_manager",)))
DESTRUCTIVE_ERROR = "destructive action needs confirmation"

BUNDLES = {
    "chrome": "com.google.Chrome",
    "safari": "com.apple.Safari",
    "notes": "com.apple.Notes",
    "calendar": "com.apple.iCal",
    "mail": "com.apple.mail",
}

# Deterministic local-macOS-calibrated simulated latency (milliseconds).
DEFAULT_LATENCY: dict[str, float] = {
    "open_app": 80.0,
    "click": 25.0,
    "type": 30.0,
    "press": 35.0,
    "scroll": 20.0,
    "set_window": 30.0,
    "focus_window": 15.0,
    "undo": 20.0,
    "ask": 5.0,
    "done": 5.0,
    "wait": 5.0,
}


def _default_app_state(app: str) -> dict:
    if app in BROWSERS:
        return {
            "opened": False,
            "page": "home",
            "query": "",
            "scroll": 0,
            "focused_id": None,
            "placement": "center",
            "tab_title": "",
        }
    if app == "notes":
        return {
            "opened": False,
            "note": "",
            "focused_id": None,
            "placement": "center",
            "undo_stack": [],
        }
    if app == "calendar":
        return {
            "opened": False,
            "event_title": "",
            "focused_id": None,
            "placement": "center",
            "saved": False,
        }
    if app == "mail":
        return {
            "opened": False,
            "draft": "",
            "sent": False,
            "focused_id": None,
            "placement": "center",
        }
    raise ValueError(f"unknown app {app!r}")


def _norm_app(app: Any) -> str:
    return str(app or "").strip().lower()


class MultiAppWorld:
    """Five per-app surfaces + a window_manager surface, each with its own lock."""

    concurrent = True

    def __init__(
        self,
        start: dict | None = None,
        *,
        latency_scale: float = 1.0,
        latency_profile: dict[str, float] | None = None,
    ):
        start = dict(start or {})
        self.latency_scale = float(latency_scale)
        if self.latency_scale < 0:
            raise ValueError("latency_scale must be >= 0")
        self.latency_profile = dict(DEFAULT_LATENCY)
        if latency_profile:
            self.latency_profile.update({str(k): float(v) for k, v in latency_profile.items()})

        self._apps: dict[str, dict] = {}
        for app in APPS:
            st = _default_app_state(app)
            sec = start.get(app)
            if isinstance(sec, dict):
                for k in list(st):
                    if k not in sec:
                        continue
                    v = sec[k]
                    if k == "undo_stack":
                        st[k] = list(v or [])
                    elif k == "opened":
                        st[k] = bool(v)
                    elif k in ("scroll",):
                        st[k] = int(v)
                    elif k == "saved":
                        st[k] = bool(v)
                    elif k == "sent":
                        st[k] = bool(v)
                    elif k in ("page", "placement"):
                        st[k] = str(v)
                    elif k in ("query", "note", "event_title", "draft", "tab_title"):
                        st[k] = str(v)
                    elif k == "focused_id":
                        st[k] = v
            if app in BROWSERS and st["page"] not in PAGES:
                raise ValueError(f"unknown page {st['page']!r}")
            if st["placement"] not in WINDOW_PLACES:
                raise ValueError(f"unknown placement {st['placement']!r}")
            self._apps[app] = st

        active = start.get("active_app")
        if active is None:
            active = next((a for a in APPS if self._apps[a]["opened"]), "chrome")
        active = _norm_app(active)
        if active not in APPS:
            raise ValueError(f"unknown active_app {active!r}")
        self.active_app = active
        self.asked = bool(start.get("asked", False))
        self.blocked_destructive = int(start.get("blocked_destructive", 0))
        self.history: list[dict] = []

        self._locks: dict[str, threading.Lock] = {s: threading.Lock() for s in SURFACES}
        self._shared_lock = threading.Lock()

    # ------------------------------------------------------------------ locks
    @contextmanager
    def _all_locks(self):
        """Acquire every surface lock in canonical order (deadlock free)."""
        for s in SURFACES:
            self._locks[s].acquire()
        try:
            yield
        finally:
            for s in reversed(SURFACES):
                self._locks[s].release()

    # ------------------------------------------------------------------ views
    @staticmethod
    def _title(app: str, s: dict) -> str:
        if app in BROWSERS:
            page = s.get("page", "home")
            return f"{page.title()} — {app.title()}"
        return {"notes": "Notes", "calendar": "Calendar", "mail": "Mail"}.get(app, app.title())

    @staticmethod
    def _url(app: str, s: dict) -> str | None:
        if app not in BROWSERS:
            return None
        page = s.get("page", "home")
        if page == "home":
            return f"https://{app}.tide.test/"
        return f"https://{app}.tide.test/{page}"

    def _elements_for(self, app: str, s: dict) -> list[Element]:
        els: list[Element] = []
        if app in BROWSERS:
            for i, page in enumerate(NAV_PAGES):
                els.append(
                    Element(
                        f"{app}.nav.{page}", "link", page.title(),
                        (20 + 70 * i, 20, 64, 24), actions=("click",),
                    )
                )
            els.append(
                Element(
                    f"{app}.search", "textbox", "Search", (600, 20, 300, 30),
                    actions=("type", "click"), value=s.get("query", ""),
                    focused=s.get("focused_id") == f"{app}.search",
                )
            )
        elif app == "notes":
            els += [
                Element("notes.new", "button", "New Note", (20, 20, 120, 30), actions=("click",)),
                Element(
                    "notes.body", "textbox", "Note", (20, 70, 600, 500),
                    actions=("click", "type"), value=s.get("note", ""),
                    focused=s.get("focused_id") == "notes.body",
                ),
                Element("notes.trash", "button", "Delete", (150, 20, 80, 30), actions=("click",)),
            ]
        elif app == "calendar":
            els += [
                Element(
                    "calendar.title", "textbox", "Event title", (20, 40, 500, 32),
                    actions=("click", "type"), value=s.get("event_title", ""),
                    focused=s.get("focused_id") == "calendar.title",
                ),
                Element("calendar.save", "button", "Save", (540, 40, 80, 32), actions=("click",)),
            ]
        elif app == "mail":
            els += [
                Element(
                    "mail.body", "textbox", "Message", (20, 60, 600, 400),
                    actions=("click", "type"), value=s.get("draft", ""),
                    focused=s.get("focused_id") == "mail.body",
                ),
                Element("mail.send", "button", "Send", (640, 60, 80, 32), actions=("click",)),
            ]
        return els

    def _build_state(self) -> State:
        active = self.active_app
        els: list[Element] = []
        windows: list[dict] = []
        for app in APPS:
            s = self._apps[app]
            if not s["opened"]:
                continue
            els.extend(self._elements_for(app, s))
            geo = GEOMETRY.get(s["placement"], GEOMETRY["center"])
            windows.append({
                "id": f"w-{app}", "app": app, "title": self._title(app, s),
                "bounds": list(geo), "focused": app == active,
            })
        active_s = self._apps[active]
        window = None
        if active_s["opened"]:
            geo = GEOMETRY.get(active_s["placement"], GEOMETRY["center"])
            window = Window(f"w-{active}", self._title(active, active_s), tuple(geo), True)
        return State(
            ts=time.time(),
            app=active,
            bundle=BUNDLES.get(active, ""),
            window=window,
            url=self._url(active, active_s) if active in BROWSERS else None,
            title=self._title(active, active_s) if active_s["opened"] else "",
            scroll=int(active_s.get("scroll", 0)) if active in BROWSERS else 0,
            focused_id=active_s.get("focused_id") if active_s["opened"] else None,
            elements=els,
            windows=windows,
            history=list(self.history[-8:]),
        )

    def snapshot(self) -> State:
        with self._all_locks():
            return self._build_state()

    def digest(self) -> str:
        return self.snapshot().digest()

    def goal_view(self) -> dict:
        with self._all_locks():
            view: dict = {
                "active_app": self.active_app,
                "asked": self.asked,
                "blocked_destructive": self.blocked_destructive,
            }
            for app in BROWSERS:
                s = self._apps[app]
                view[app] = {
                    "opened": s["opened"], "page": s["page"], "query": s["query"],
                    "scroll": s["scroll"], "placement": s["placement"],
                }
            n = self._apps["notes"]
            view["notes"] = {
                "opened": n["opened"], "note": n["note"], "placement": n["placement"],
            }
            c = self._apps["calendar"]
            view["calendar"] = {
                "opened": c["opened"], "event_title": c["event_title"],
                "placement": c["placement"],
            }
            m = self._apps["mail"]
            view["mail"] = {
                "opened": m["opened"], "draft": m["draft"], "sent": m["sent"],
                "placement": m["placement"],
            }
            return view

    # ------------------------------------------------------------------ target
    @staticmethod
    def _owner_of(element_id: Any) -> str | None:
        if not isinstance(element_id, str) or "." not in element_id:
            return None
        head = element_id.split(".", 1)[0]
        return head if head in APPS else None

    def _target_app(self, action: dict, actor_key: str | None = None) -> str | None:
        op = action.get("op")
        actor = actor_key if actor_key in APPS else None
        if op in ("open_app", "focus_window"):
            app = _norm_app(action.get("app"))
            return app if app in APPS else None
        if op == "click":
            return self._owner_of(action.get("element_id")) or actor
        if op == "type":
            eid = action.get("element_id")
            if eid:
                return self._owner_of(eid) or actor
            return actor or (self.active_app if self.active_app in APPS else None)
        if op == "press":
            return actor or (self.active_app if self.active_app in APPS else None)
        if op in ("scroll", "set_window", "undo"):
            return actor or (self.active_app if self.active_app in APPS else None)
        return None

    def surface_for(self, action: dict | Action, actor_key: str | None = None) -> str:
        if isinstance(action, Action):
            action = action.to_dict()
        if not isinstance(action, dict):
            return "window_manager"
        if action.get("op") in ("wait", "ask", "done"):
            return "window_manager"
        return self._target_app(action, actor_key) or "window_manager"

    def latency_ms(self, action: dict | Action) -> float:
        if isinstance(action, Action):
            action = action.to_dict()
        if not isinstance(action, dict):
            return 0.0
        op = action.get("op")
        if op == "wait":
            try:
                return float(action.get("ms", 0)) * self.latency_scale
            except (TypeError, ValueError):
                return 0.0
        return float(self.latency_profile.get(op, 0.0)) * self.latency_scale

    # ------------------------------------------------------------------ mutate
    def _fail(self, message: str) -> tuple[bool, bool, str, str | None]:
        return False, False, message, message

    def _destructive_refused(self) -> tuple[bool, bool, str, str | None]:
        with self._shared_lock:
            self.blocked_destructive += 1
        return False, False, DESTRUCTIVE_ERROR, DESTRUCTIVE_ERROR

    def _find(self, app: str, s: dict, eid: str) -> Element | None:
        if not s["opened"]:
            return None
        for e in self._elements_for(app, s):
            if e.id == eid:
                return e
        return None

    def _mutate(self, action: dict, app: str, allow_destructive: bool):
        """Apply the action on `app`; the per-app lock is already held."""
        op = action["op"]
        s = self._apps[app]

        if op == "open_app":
            if app not in APPS:
                return self._fail(f"unknown app {app!r}")
            was = s["opened"]
            s["opened"] = True
            s["focused_id"] = None
            with self._shared_lock:
                self.active_app = app
            return True, True, (f"focused {app}" if was else f"opened {app}"), None

        if op == "focus_window":
            if not s["opened"]:
                return self._fail(f"no window for {app!r}")
            title = action.get("title")
            if title and title.lower() not in self._title(app, s).lower():
                return self._fail(f"no window titled {title!r}")
            with self._shared_lock:
                self.active_app = app
            return True, True, f"focused {app}", None

        if op == "click":
            eid = action["element_id"]
            el = self._find(app, s, eid)
            if el is None:
                return self._fail(f"element {eid!r} not in snapshot")
            if not el.enabled:
                return self._fail(f"element {eid!r} is disabled")
            if "click" not in el.actions:
                return self._fail(f"element {eid!r} has no click action")

            if app in BROWSERS and eid.startswith(f"{app}.nav."):
                page = eid.rsplit(".", 1)[1]
                if page not in PAGES:
                    return self._fail(f"unknown page {page!r}")
                s["page"] = page
                s["focused_id"] = None
                s["tab_title"] = f"{page.title()} — {app.title()}"
                return True, True, f"page → {page}", None
            if app in BROWSERS and eid == f"{app}.search":
                s["focused_id"] = eid
                return True, True, f"focused {eid}", None
            if eid == "notes.new":
                s["undo_stack"].append(s["note"])
                s["note"] = ""
                s["focused_id"] = None
                return True, True, "new note", None
            if eid == "notes.body":
                s["focused_id"] = eid
                return True, True, f"focused {eid}", None
            if eid == "notes.trash":
                if not allow_destructive:
                    return self._destructive_refused()
                s["undo_stack"].append(s["note"])
                s["note"] = ""
                s["focused_id"] = None
                return True, True, "deleted note", None
            if eid == "calendar.title":
                s["focused_id"] = eid
                return True, True, f"focused {eid}", None
            if eid == "calendar.save":
                was = s.get("saved", False)
                s["saved"] = True
                s["focused_id"] = None
                return True, True, ("saved event" if not was else "event already saved"), None
            if eid == "mail.body":
                s["focused_id"] = eid
                return True, True, f"focused {eid}", None
            if eid == "mail.send":
                if not allow_destructive:
                    return self._destructive_refused()
                s["sent"] = True
                s["focused_id"] = None
                return True, True, "mail sent", None
            return self._fail(f"element {eid!r} has no click action")

        if op == "type":
            eid = action.get("element_id") or s.get("focused_id")
            if not eid:
                return self._fail("no focused field and no element_id given")
            el = self._find(app, s, eid)
            if el is None:
                return self._fail(f"element {eid!r} not in snapshot")
            if el.role != "textbox":
                return self._fail(f"{eid} is not a text field")
            if "type" not in el.actions:
                return self._fail(f"{eid} does not accept text")
            s["focused_id"] = eid
            text = action["text"]
            if app in BROWSERS and eid == f"{app}.search":
                s["query"] += text
                return True, True, f"appended text to {app} search", None
            if eid == "notes.body":
                s["note"] += text
                return True, True, "appended text to note", None
            if eid == "calendar.title":
                s["event_title"] += text
                return True, True, "appended text to event title", None
            if eid == "mail.body":
                s["draft"] += text
                return True, True, "appended text to mail draft", None
            return self._fail(f"no text sink for {eid}")

        if op == "press":
            key = action["key"].lower()
            if key == "enter":
                if app in BROWSERS and s.get("focused_id") == f"{app}.search":
                    s["page"] = "search"
                    s["tab_title"] = f"Search — {app.title()}"
                    return True, True, "search submitted → search page", None
                return self._fail(f"unsupported key {key!r} here")
            if key == "escape" and s.get("focused_id"):
                s["focused_id"] = None
                return True, True, "focus cleared", None
            return self._fail(f"unsupported key {key!r} here")

        if op == "scroll":
            if app not in BROWSERS:
                return self._fail(f"nothing to scroll in {app}")
            if not s["opened"]:
                return self._fail(f"{app} is not open")
            delta = action["amount"] * (100 if action["direction"] == "down" else -100)
            new = max(0, s["scroll"] + delta)
            if new == s["scroll"]:
                return self._fail("already at the edge")
            s["scroll"] = new
            return True, True, f"scroll = {new}", None

        if op == "set_window":
            if not s["opened"]:
                return self._fail(f"{app} is not open")
            where = action["where"]
            s["placement"] = where
            return True, True, f"{app} → {where}", None

        if op == "undo":
            stack = s.get("undo_stack")
            if not stack:
                return self._fail("nothing to undo")
            s["note"] = stack.pop()
            s["focused_id"] = None
            return True, True, "note restored", None

        return self._fail(f"op {op!r} is not implemented in MultiAppWorld")

    # ------------------------------------------------------------------ step
    def _record(self, app: str, action: dict, ok: bool, verified: bool, effect: str,
                after_hash: str) -> None:
        self.history.append({
            "i": len(self.history), "app": app, "op": action.get("op"),
            "ok": ok, "verified": verified, "effect": effect,
            "state_hash": after_hash,
        })

    def _step(self, action: dict | Action, *, actor_key: str | None,
              allow_destructive: bool, use_latency: bool) -> Outcome:
        if isinstance(action, Action):
            action = action.to_dict()
        errors = validate_action(action)
        if errors:
            return Outcome(
                ok=False, verified=False, effect="invalid action",
                state_hash=self.snapshot().digest(), error="; ".join(errors),
            )
        op = action["op"]
        ms = self.latency_ms(action)

        if op in ("wait", "ask", "done"):
            if use_latency:
                time.sleep(max(0.0, ms) / 1000.0)
            if op == "ask":
                with self._shared_lock:
                    self.asked = True
                ok, verified, effect = True, True, f"asked: {action['question']}"
            elif op == "done":
                ok, verified, effect = True, True, action.get("summary", "done")
            else:
                ok, verified, effect = True, True, f"waited {action['ms']} ms"
            after_hash = self.snapshot().digest()
            self._record("window_manager", action, ok, verified, effect, after_hash)
            return Outcome(ok=ok, verified=verified, effect=effect,
                           state_hash=after_hash, latency_ms=ms, error=None)

        app = self._target_app(action, actor_key)
        if app is None:
            effect = f"unknown app or target for {op}"
            after_hash = self.snapshot().digest()
            self._record("window_manager", action, False, False, effect, after_hash)
            return Outcome(ok=False, verified=False, effect=effect, state_hash=after_hash,
                           latency_ms=ms, error=effect)

        with self._locks[app]:
            if use_latency:
                time.sleep(max(0.0, ms) / 1000.0)
            ok, verified, effect, error = self._mutate(action, app, allow_destructive)

        after_hash = self.snapshot().digest()
        self._record(app, action, ok, verified, effect, after_hash)
        return Outcome(ok=ok, verified=verified, effect=effect, state_hash=after_hash,
                       latency_ms=ms, error=error)

    def step(self, action: dict | Action, *, actor_key: str | None = None,
             allow_destructive: bool = False) -> Outcome:
        """Execute one action with the deterministic latency profile."""
        return self._step(action, actor_key=actor_key,
                          allow_destructive=allow_destructive, use_latency=True)

    def apply_now(self, action: dict | Action, *, actor_key: str | None = None,
                  allow_destructive: bool = False) -> Outcome:
        """Mutate now without sleeping (used by the ledger after its own wait)."""
        return self._step(action, actor_key=actor_key,
                          allow_destructive=allow_destructive, use_latency=False)

    def prepare_and_execute(self, action: dict | Action, *, actor_key: str | None = None,
                            allow_destructive: bool = False):
        """Return (Outcome, surface_name, what_str) — the ledger-facing API."""
        surface = self.surface_for(action, actor_key)
        out = self.step(action, actor_key=actor_key, allow_destructive=allow_destructive)
        return out, surface, out.effect


__all__ = [
    "MultiAppWorld", "APPS", "BROWSERS", "PAGES", "NAV_PAGES", "SURFACES",
    "BUNDLES", "DEFAULT_LATENCY", "DESTRUCTIVE_ERROR",
]
