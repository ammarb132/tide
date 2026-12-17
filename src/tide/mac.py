"""tide.mac — read-only macOS accessibility → `tide.state.v0` snapshot.

This module ONLY READS.  It never sends an event, never presses, never types.
It is the P2 "real state" seam: a plain JSON view of the frontmost window for
the protocol, the benchmark and the future models.

Requires PyObjC (AppKit + ApplicationServices) and Accessibility permission for
the *calling* process.  On this machine that means the Ghosthand venv:

    PYTHONPATH=src ~/'Library/Application Support/Ghosthand/.venv/bin/python' -m tide.mac

    python -m tide.mac                 # pretty JSON of the frontmost app
    python -m tide.mac --out state.json
    python -m tide.mac --check         # AXIsProcessTrusted() only

The output validates against `tide.state.v0` and can go straight to
`State.from_dict(...)`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque

from .protocol import SCHEMA, stable_id

MAX_NODES = 500
MAX_DEPTH = 14
TIME_BUDGET = 1.2  # seconds

# AX role -> tide role
_ROLE_MAP = {
    "AXButton": "button",
    "AXLink": "link",
    "AXTextField": "textbox",
    "AXTextArea": "textbox",
    "AXSearchField": "textbox",
    "AXSecureTextField": "textbox",
    "AXCheckBox": "checkbox",
    "AXRadioButton": "radio",
    "AXMenuItem": "menuitem",
    "AXMenuButton": "menubutton",
    "AXPopUpButton": "popup",
    "AXComboBox": "combobox",
    "AXTab": "tab",
    "AXSlider": "slider",
    "AXIncrementor": "incrementor",
    "AXDisclosureTriangle": "disclosure",
    "AXTable": "table",
    "AXOutline": "outline",
    "AXRow": "row",
    "AXHeading": "heading",
    "AXStaticText": "statictext",
    "AXImage": "image",
    "AXWebArea": "webarea",
    "AXScrollArea": "scrollarea",
    "AXGroup": "group",
    "AXWindow": "window",
    "AXApplication": "application",
    "AXMenuBar": "menubar",
    "AXMenu": "menu",
}

_ACTIONABLE = {"button", "link", "textbox", "checkbox", "radio", "menuitem", "tab",
               "menubutton", "popup", "combobox", "slider", "disclosure", "incrementor"}

# Roles whose value we are willing to put in the state.
_VALUE_ROLES = {"textbox", "statictext", "heading", "link", "button", "combobox"}


def _as_plain(v):
    """Best-effort conversion of an AX attribute value to JSON primitives."""
    if v is None or isinstance(v, (str, bool, int, float)):
        return v
    try:
        return str(v)
    except Exception:
        return None


class _AX:
    """Thin lazy wrapper so this module imports without PyObjC on other OSes."""

    def __init__(self):
        import AppKit as A
        import ApplicationServices as X

        self.A = A
        self.X = X

    def attr(self, el, name):
        if el is None:
            return None
        try:
            err, value = self.X.AXUIElementCopyAttributeValue(el, name, None)
        except Exception:
            return None
        return value if err == 0 else None

    def actions(self, el):
        if el is None:
            return []
        try:
            err, names = self.X.AXUIElementCopyActionNames(el, None)
            return list(names) if err == 0 and names else []
        except Exception:
            return []

    def point(self, attr_value):
        """(x, y) from an AXValue of CGPoint type, or None."""
        if attr_value is None:
            return None
        try:
            ok, pt = self.X.AXValueGetValue(attr_value, self.X.kAXValueCGPointType, None)
            return (float(pt.x), float(pt.y)) if ok else None
        except Exception:
            return None

    def size(self, attr_value):
        if attr_value is None:
            return None
        try:
            ok, sz = self.X.AXValueGetValue(attr_value, self.X.kAXValueCGSizeType, None)
            return (float(sz.width), float(sz.height)) if ok else None
        except Exception:
            return None

    def bounds(self, el):
        p = self.point(self.attr(el, "AXPosition"))
        s = self.size(self.attr(el, "AXSize"))
        if not p or not s:
            return None
        return (round(p[0]), round(p[1]), round(s[0]), round(s[1]))


def _role(ax: _AX, el) -> str:
    raw = _as_plain(ax.attr(el, "AXRole")) or ""
    return _ROLE_MAP.get(raw, raw.replace("AX", "").lower() or "unknown")


def _label(ax: _AX, el, role: str) -> str:
    for k in ("AXTitle", "AXDescription", "AXHelp", "AXPlaceholderValue"):
        v = ax.attr(el, k)
        if isinstance(v, str) and v.strip():
            return v.strip().replace("\n", " ")[:200]
    if role in ("textbox", "combobox"):
        v = ax.attr(el, "AXValue")
        if isinstance(v, str) and v.strip():
            return " ".join(v.split())[:60]
    return ""


def app_snapshot(ax: _AX | None = None, *, app=None, max_nodes: int = MAX_NODES,
                 max_depth: int = MAX_DEPTH, time_budget: float = TIME_BUDGET) -> dict:
    """Return a tide.state.v0 dict for the frontmost app (read-only)."""
    ax = ax or _AX()
    A = ax.A
    X = ax.X

    if app is None:
        app = A.NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None:
        return {"schema": SCHEMA, "ts": time.time(), "app": "", "bundle": "", "title": "",
                "window": None, "elements": [], "windows": [], "history": [], "focused_id": None,
                "scroll": 0, "url": None}

    pid = app.processIdentifier()
    name = str(app.localizedName() or "")
    bundle = str(app.bundleIdentifier() or "")
    app_el = X.AXUIElementCreateApplication(pid)
    try:
        X.AXUIElementSetMessagingTimeout(app_el, 0.25)
    except Exception:
        pass

    win = ax.attr(app_el, "AXFocusedWindow")
    win = win or ax.attr(app_el, "AXMainWindow")

    # window list (cheap: titles + bounds only)
    windows = []
    try:
        aw = ax.attr(app_el, "AXWindows") or []
        for w in aw[:20]:
            wb = ax.bounds(w)
            windows.append({
                "id": str(stable_id("window", str(ax.attr(w, "AXTitle") or ""), len(windows))),
                "app": name,
                "title": str(ax.attr(w, "AXTitle") or ""),
                "bounds": list(wb) if wb else [0, 0, 0, 0],
                "focused": (w == win),
            })
    except Exception:
        windows = []

    title = str(ax.attr(win, "AXTitle") or "") if win is not None else ""
    wb = ax.bounds(win) if win is not None else None
    focused_el = ax.attr(app_el, "AXFocusedUIElement")

    bg = ax.attr(win, "AXDocument") if win is not None else None
    url = str(bg) if isinstance(bg, str) and bg else None

    elements: list[dict] = []
    seen: dict[tuple[str, str], int] = {}
    t0 = time.monotonic()
    if win is not None:
        q = deque([(win, 0)])
        while q and len(elements) < max_nodes:
            el, depth = q.popleft()
            if depth > max_depth or (time.monotonic() - t0) > time_budget:
                break
            role = _role(ax, el)
            label = _label(ax, el, role)
            acts = ax.actions(el)
            is_field = role == "textbox"
            is_interesting = role in _ACTIONABLE or bool(acts) or role in ("heading",)
            if is_interesting:
                key = (role, label)
                n = seen.get(key, 0)
                seen[key] = n + 1
                eid = "ax-" + stable_id(role, label, n)
                value = None
                if role in _VALUE_ROLES:
                    v = ax.attr(el, "AXValue")
                    if isinstance(v, (str, int, float)) and not isinstance(v, bool):
                        value = str(v)[:4000]
                sec = role == "textbox" and (_as_plain(ax.attr(el, "AXRole")) == "AXSecureTextField")
                eb = ax.bounds(el)
                elements.append({
                    "id": eid,
                    "role": role,
                    "label": label,
                    "bounds": list(eb) if eb else [0, 0, 0, 0],
                    "enabled": bool(True if ax.attr(el, "AXEnabled") is None else ax.attr(el, "AXEnabled")),
                    "focused": bool(focused_el is not None and el == focused_el),
                    "actions": ["click"] if acts and not is_field else (["click", "type"] if is_field else []),
                    "value": None if sec else value,
                    "secure": sec,
                })
            if depth < max_depth and (time.monotonic() - t0) <= time_budget:
                try:
                    kids = ax.attr(el, "AXChildren") or []
                    for k in kids:
                        q.append((k, depth + 1))
                except Exception:
                    pass

    # focused_id is just the element we marked focused (identity comparison via CFEqual)
    focused_id = next((e["id"] for e in elements if e.get("focused")), None)

    scroll = 0
    try:
        v = ax.attr(win, "AXVerticalScrollBar") if win is not None else None
        if v is not None:
            scroll = int(ax.attr(v, "AXValue") or 0)
    except Exception:
        scroll = 0

    state = {
        "schema": SCHEMA,
        "ts": time.time(),
        "app": name,
        "bundle": bundle,
        "window": ({
            "id": "w0",
            "title": title,
            "bounds": list(wb) if wb else [0, 0, 0, 0],
            "focused": True,
        } if win is not None else None),
        "url": url,
        "title": title,
        "scroll": scroll,
        "focused_id": focused_id,
        "elements": elements,
        "windows": windows,
        "history": [],
    }
    return state


def trust() -> bool:
    """True if this process has Accessibility permission."""
    try:
        import ApplicationServices as X

        return bool(X.AXIsProcessTrusted())
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tide.mac", description="Read-only tide.state.v0 snapshot of the frontmost Mac app")
    p.add_argument("--out", help="write JSON here (default stdout)")
    p.add_argument("--max-nodes", type=int, default=MAX_NODES)
    p.add_argument("--check", action="store_true", help="only print accessibility trust")
    a = p.parse_args(argv)

    if not trust():
        print("Accessibility permission is not granted to this process.\n"
              "System Settings → Privacy & Security → Accessibility → add your terminal / interpreter.",
              file=sys.stderr)
        return 2
    if a.check:
        print("accessibility: trusted")
        return 0

    s = app_snapshot(max_nodes=a.max_nodes)
    text = json.dumps(s, indent=2, ensure_ascii=False)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
        print(f"wrote {a.out}: {len(s['elements'])} elements, app={s['app']!r}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
