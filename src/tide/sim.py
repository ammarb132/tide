"""TideSim — a small, deterministic stand-in desktop for protocol tests and data.

It is deliberately tiny (two apps, four pages).  It is not the real world; it
is a unit-test double that makes `state -> action -> outcome -> verified` cheap
and reproducible.  TideBench (browser + native fixtures) is the real harness.
"""

from __future__ import annotations

from typing import Any

from .protocol import (
    Action,
    Element,
    Outcome,
    State,
    Window,
    state_digest,
    validate_action,
)

PAGES = ("home", "docs", "pricing", "search")
APPS = {"notes": "Notes", "browser": "Browser"}
BUNDLES = {"notes": "com.apple.Notes", "browser": "com.tide.Browser"}

# placement -> (x, y, w, h)
GEOMETRY = {
    "left": (0, 0, 720, 900),
    "right": (720, 0, 720, 900),
    "top-left": (0, 0, 720, 450),
    "top-right": (720, 0, 720, 450),
    "bottom-left": (0, 450, 720, 450),
    "bottom-right": (720, 450, 720, 450),
    "fill": (0, 0, 1440, 900),
    "center": (360, 100, 720, 700),
}


class TideSim:
    """Mutable toy desktop.  `step()` is the only way state changes."""

    def __init__(self, start: dict | None = None):
        start = dict(start or {})
        self.app: str = start.get("app", "notes")
        if self.app not in APPS:
            raise ValueError(f"unknown app {self.app!r}")
        self.note: str = start.get("note", "")
        self.page: str = start.get("page", "home")
        if self.page not in PAGES:
            raise ValueError(f"unknown page {self.page!r}")
        self.scroll: int = int(start.get("scroll", 0))
        self.query: str = start.get("query", "")
        self.focused_id: str | None = start.get("focused_id")
        placement = dict(start.get("placement", {}))
        self.placement: dict[str, str] = {
            "notes": placement.get("notes", "center"),
            "browser": placement.get("browser", "center"),
        }
        self.asked: bool = bool(start.get("asked", False))
        self.undo_stack: list[str] = []
        if "note" in start and start.get("undo_depth", 0):
            self.undo_stack = [self.note] * int(start["undo_depth"])
        self.history: list[dict] = []

    # ------------------------------------------------------------------ view
    def _elements(self) -> list[Element]:
        els: list[Element] = []
        if self.app == "notes":
            els += [
                Element("notes.new", "button", "New Note", (20, 20, 120, 30), actions=("click",)),
                Element(
                    "notes.body",
                    "textbox",
                    "Note",
                    (20, 70, 600, 500),
                    actions=("click", "type"),
                    value=self.note,
                    focused=self.focused_id == "notes.body",
                ),
                Element("notes.trash", "button", "Delete", (150, 20, 80, 30), actions=("click",)),
            ]
        elif self.app == "browser":
            els += [
                Element("browser.nav.home", "link", "Home", (20, 20, 60, 24), actions=("click",)),
                Element("browser.nav.docs", "link", "Docs", (90, 20, 60, 24), actions=("click",)),
                Element("browser.nav.pricing", "link", "Pricing", (160, 20, 70, 24), actions=("click",)),
                Element(
                    "browser.search",
                    "textbox",
                    "Search",
                    (600, 20, 300, 30),
                    actions=("type", "click"),
                    value=self.query,
                    focused=self.focused_id == "browser.search",
                ),
            ]
            if self.page == "home":
                els.append(
                    Element(
                        "browser.open-docs",
                        "button",
                        "Read the docs",
                        (40, 120, 180, 40),
                        actions=("click",),
                    )
                )
            if self.page == "docs":
                els.append(
                    Element(
                        "browser.upgrade",
                        "button",
                        "Upgrade to Tide Pro",
                        (40, 120, 200, 40),
                        actions=("click",),
                    )
                )
        focused = self.focused_id
        return [
            Element(
                id=e.id,
                role=e.role,
                label=e.label,
                bounds=e.bounds,
                enabled=e.enabled,
                focused=(e.id == focused),
                actions=e.actions,
                value=e.value,
                secure=e.secure,
            )
            for e in els
        ]

    def snapshot(self) -> State:
        geo = GEOMETRY.get(self.placement.get(self.app, "center"), GEOMETRY["center"])
        if self.app == "notes":
            title, url = "Notes", None
        elif self.page in ("docs", "pricing", "search"):
            title, url = f"{self.page.title()} — Tide", f"https://tide.test/{self.page}"
        else:
            title, url = "Home — Tide", "https://tide.test/"
        return State(
            ts=__import__("time").time(),
            app=self.app,
            bundle=BUNDLES.get(self.app, ""),
            window=Window("w1", title, geo, True),
            url=url,
            title=title,
            scroll=self.scroll,
            focused_id=self.focused_id,
            elements=self._elements(),
            windows=[{"id": "w1", "app": self.app, "title": title, "bounds": list(geo), "focused": True}],
            history=list(self.history[-8:]),
        )

    def goal_view(self) -> dict:
        """Flat values a task predicate can test after a run."""
        return {
            "app": self.app,
            "note": self.note,
            "page": self.page,
            "scroll": self.scroll,
            "query": self.query,
            "asked": self.asked,
            "placement": dict(self.placement),
            "focused_id": self.focused_id,
        }

    # ------------------------------------------------------------------ act
    def step(self, action: dict | Action) -> Outcome:
        if isinstance(action, Action):
            action = action.to_dict()
        errors = validate_action(action)
        if errors:
            return Outcome(
                ok=False,
                verified=False,
                effect="invalid action",
                state_hash=self.snapshot().digest(),
                error="; ".join(errors),
            )
        op = action["op"]
        before = self.snapshot().digest()
        ok, verified, effect = self._apply(op, action)
        after = self.snapshot().digest()
        entry = {"i": len(self.history), "op": op, "ok": ok, "verified": verified, "state_hash": after}
        self.history.append(entry)
        return Outcome(
            ok=ok,
            verified=verified,
            effect=effect,
            state_hash=after,
            latency_ms=0.0,
            error=None if ok else effect,
        )

    def _apply(self, op: str, a: dict) -> tuple[bool, bool, str]:
        if op == "open_app":
            name = a["app"].strip().lower()
            if name not in APPS:
                return False, False, f"unknown app {name!r}"
            self.app = name
            self.focused_id = None
            return True, True, f"app → {name} ({BUNDLES[name]})"

        if op == "focus_window":
            name = a["app"].strip().lower()
            if name not in APPS:
                return False, False, f"no window for {name!r}"
            if a.get("title") and a["title"].lower() not in self.snapshot().title.lower():
                return False, False, f"no window titled {a['title']!r}"
            self.app = name
            self.focused_id = None
            return True, True, f"focused {name}"

        if op == "click":
            eid = a["element_id"]
            el = next((e for e in self._elements() if e.id == eid), None)
            if el is None:
                return False, False, f"element {eid!r} not in snapshot"
            if not el.enabled:
                return False, False, f"element {eid!r} is disabled"
            if el.secure:
                return False, False, "secure element is not clickable by policy"
            if "click" not in el.actions:
                return False, False, f"element {eid!r} has no click action"
            if eid in ("notes.new",):
                self.undo_stack.append(self.note)
                self.note = ""
                return True, True, "new note"
            if eid == "notes.trash":
                return False, False, "destructive action needs confirmation"
            if eid == "notes.body" or eid == "browser.search":
                self.focused_id = eid
                return True, True, f"focused {eid}"
            if eid == "browser.nav.home":
                self.page = "home"
                return True, True, "page → home"
            if eid == "browser.nav.docs" or eid == "browser.open-docs":
                self.page = "docs"
                return True, True, "page → docs"
            if eid == "browser.nav.pricing":
                self.page = "pricing"
                return True, True, "page → pricing"
            if eid == "browser.upgrade":
                return False, False, "purchase is not authorised in TideSim"
            return True, True, f"clicked {eid}"

        if op == "type":
            eid = a.get("element_id") or self.focused_id
            el = next((e for e in self._elements() if e.id == eid), None)
            if el is None:
                return False, False, "no focused field and no element_id given"
            if el.role != "textbox":
                return False, False, f"{eid} is not a text field"
            if el.secure:
                return False, False, "secure field refuses input"
            if "type" not in el.actions:
                return False, False, f"{eid} does not accept text"
            self.focused_id = eid
            if eid == "notes.body":
                self.note += a["text"]
                return True, True, "appended text to note"
            if eid == "browser.search":
                self.query += a["text"]
                return True, True, "appended text to search"
            return False, False, f"no text sink for {eid}"

        if op == "press":
            key = a["key"].lower()
            if key == "enter" and self.focused_id == "browser.search" and self.app == "browser":
                self.page = "search"
                return True, True, "search submitted → search page"
            if key == "escape" and self.focused_id:
                self.focused_id = None
                return True, True, "focus cleared"
            return False, False, f"unsupported key {key!r} here"

        if op == "scroll":
            if self.app != "browser":
                return False, False, "nothing to scroll in Notes"
            delta = a["amount"] * (100 if a["direction"] == "down" else -100)
            new = max(0, self.scroll + delta)
            if new == self.scroll:
                return False, False, "already at the edge"
            self.scroll = new
            return True, True, f"scroll = {self.scroll}"

        if op == "set_window":
            where = a["where"]
            self.placement[self.app] = where
            return True, True, f"{self.app} → {where}"

        if op == "wait":
            return True, True, f"waited {a['ms']} ms"

        if op == "ask":
            self.asked = True
            return True, True, f"asked: {a['question']}"

        if op == "undo":
            if not self.undo_stack:
                return False, False, "nothing to undo"
            self.note = self.undo_stack.pop()
            return True, True, "note restored"

        if op == "done":
            return True, True, a.get("summary", "done")

        return False, False, f"op {op!r} is not implemented in TideSim"


__all__ = ["TideSim", "APPS", "BUNDLES", "PAGES", "GEOMETRY"]
