"""Round 22 — ``tide-pointer-v0``: opt-in pointer actions over a 16x10 grid.

This module is a **separate, opt-in** pointer runtime.  It does not change
``tide.action.v0`` (see :mod:`tide.protocol`), which still refuses raw
coordinates and addresses elements by snapshot id only.

Public contract:

* ``tide.pointer.action.v0`` — actions address a ``cell`` (``"H5"``) or a
  ``landmark`` (a named target in the world).  Coordinate keys are forbidden
  anywhere in the object.
* ``tide.pointer.world.v0`` — deterministic simulator world with targets and
  safe zones.
* ``tide.pointer.trajectory.v0`` — planned smooth trajectories + metrics.
* ``tide.pointer.receipt.v0`` — one receipt per attempted action.
* ``tide.pointer.probe.v0`` — read-only Drift capability probe.

Pure Python standard library.  Nothing in this module imports Quartz/AppKit or
moves the real cursor.  Real Drift dispatch is lazy and needs **both**
``live=True`` and ``confirm_live_pointer=True``; ``live=False`` is the dry-run
default and returns mapped Drift call descriptors without touching anything.

Use::

    from tide.pointer import PointerWorld, PointerController

    world = PointerWorld(targets=[...])
    controller = PointerController(world)
    receipt = controller.execute({"op": "click", "cell": "H5"})
    receipt.to_dict()
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

# ---------------------------------------------------------------------------
# Separate opt-in schemas and constants
# ---------------------------------------------------------------------------

POINTER_ACTION_SCHEMA = "tide.pointer.action.v0"
POINTER_WORLD_SCHEMA = "tide.pointer.world.v0"
POINTER_RECEIPT_SCHEMA = "tide.pointer.receipt.v0"
POINTER_TRAJECTORY_SCHEMA = "tide.pointer.trajectory.v0"
POINTER_PROBE_SCHEMA = "tide.pointer.probe.v0"
POINTER_CLI_SCHEMA = "tide.pointer.cli.v0"

POINTER_OPS = ("move", "click", "double_click", "right_click", "drag", "scroll")
POINTER_PROFILES = (
    "smooth_ease_out",
    "min_jerk",
    "linear",
    "teleport",
    "overshoot_ablation",
)
POINTER_ANCHORS = ("center", "nw", "ne", "sw", "se")
SCROLL_DIRECTIONS = ("up", "down", "left", "right")
SAFE_ZONE_KINDS = ("stop_control", "kill_region", "no_click", "system_reserved")

FORBIDDEN_COORD_KEYS = frozenset(
    {
        "x",
        "y",
        "px",
        "py",
        "dx",
        "dy",
        "start_x",
        "start_y",
        "end_x",
        "end_y",
        "from_x",
        "from_y",
        "to_x",
        "to_y",
        "coords",
        "coordinates",
        "point",
        "screen_x",
        "screen_y",
    }
)
FORBIDDEN_COORD_MESSAGE = (
    "raw coordinates are forbidden in tide.pointer.action.v0; use cell or landmark"
)

DEFAULT_PROFILE = "smooth_ease_out"

__all__ = [
    "POINTER_ACTION_SCHEMA",
    "POINTER_WORLD_SCHEMA",
    "POINTER_RECEIPT_SCHEMA",
    "POINTER_TRAJECTORY_SCHEMA",
    "POINTER_PROBE_SCHEMA",
    "POINTER_OPS",
    "POINTER_PROFILES",
    "POINTER_ANCHORS",
    "SCROLL_DIRECTIONS",
    "SAFE_ZONE_KINDS",
    "FORBIDDEN_COORD_KEYS",
    "FORBIDDEN_COORD_MESSAGE",
    "PointerGrid",
    "SafeZone",
    "PointerTarget",
    "CursorState",
    "PointerWorld",
    "TrajectoryConfig",
    "PointerTrajectory",
    "PointerReceipt",
    "PointerController",
    "DriftPointerAdapter",
    "validate_pointer_action",
    "check_pointer_guardrails",
    "plan_trajectory",
    "probe_pointer",
    "main",
]


# ---------------------------------------------------------------------------
# 16x10 grid and landmark addressing
# ---------------------------------------------------------------------------

_CELL_RE = re.compile(r"^([A-Za-z])([0-9]+)$")


@dataclass
class PointerGrid:
    """A screen grid with canonical cell ids ``A1`` .. ``P10`` (16x10 default)."""

    width: float = 1440.0
    height: float = 900.0
    cols: int = 16
    rows: int = 10

    def __post_init__(self) -> None:
        if not (isinstance(self.cols, int) and not isinstance(self.cols, bool)):
            raise ValueError("cols must be an int")
        if not (isinstance(self.rows, int) and not isinstance(self.rows, bool)):
            raise ValueError("rows must be an int")
        if not (1 <= self.cols <= 26):
            raise ValueError("cols must be between 1 and 26")
        if self.rows < 1:
            raise ValueError("rows must be >= 1")
        if not (math.isfinite(self.width) and self.width > 0):
            raise ValueError("width must be positive and finite")
        if not (math.isfinite(self.height) and self.height > 0):
            raise ValueError("height must be positive and finite")

    # -- cells ------------------------------------------------------------
    def parse_cell(self, cell: str) -> tuple[int, int]:
        """Return ``(col, row)`` zero-based indices; raise ``ValueError``."""
        if not isinstance(cell, str):
            raise ValueError("cell must be a string like 'H5'")
        text = cell.strip()
        m = _CELL_RE.match(text)
        if not m:
            raise ValueError(f"malformed cell: {cell!r}")
        col = ord(m.group(1).upper()) - ord("A")
        row = int(m.group(2)) - 1
        if col >= self.cols or row >= self.rows or row < 0:
            raise ValueError(f"cell out of bounds: {cell!r} for {self.cols}x{self.rows} grid")
        return col, row

    def cell_id(self, col: int, row: int) -> str:
        if not (0 <= col < self.cols and 0 <= row < self.rows):
            raise ValueError(f"cell index out of bounds: {(col, row)}")
        return f"{chr(ord('A') + col)}{row + 1}"

    def all_cells(self) -> list[str]:
        return [self.cell_id(c, r) for r in range(self.rows) for c in range(self.cols)]

    def cell_rect(self, cell: str) -> tuple[float, float, float, float]:
        """Return ``(x0, y0, w, h)`` for the cell."""
        col, row = self.parse_cell(cell)
        w = self.width / self.cols
        h = self.height / self.rows
        return col * w, row * h, w, h

    def cell_point(self, cell: str, anchor: str = "center") -> tuple[float, float]:
        """Cell midpoint, or a corner anchor inset 25% inside the cell."""
        if anchor not in POINTER_ANCHORS:
            raise ValueError(f"unknown anchor: {anchor!r}")
        x0, y0, w, h = self.cell_rect(cell)
        ax = {"nw": 0.25, "ne": 0.75, "center": 0.5, "sw": 0.25, "se": 0.75}[anchor]
        ay = {"nw": 0.25, "ne": 0.25, "center": 0.5, "sw": 0.75, "se": 0.75}[anchor]
        return x0 + ax * w, y0 + ay * h

    def in_bounds(self, x: float, y: float) -> bool:
        try:
            return (
                math.isfinite(x)
                and math.isfinite(y)
                and 0.0 <= x <= self.width
                and 0.0 <= y <= self.height
            )
        except TypeError:
            return False

    def point_to_cell(self, x: float, y: float) -> str | None:
        if not self.in_bounds(x, y):
            return None
        w = self.width / self.cols
        h = self.height / self.rows
        col = int(x / w)
        row = int(y / h)
        if col >= self.cols:  # exact right edge
            col = self.cols - 1
        if row >= self.rows:  # exact bottom edge
            row = self.rows - 1
        return self.cell_id(col, row)


# ---------------------------------------------------------------------------
# Strict action validator (tide.pointer.action.v0)
# ---------------------------------------------------------------------------

_COMMON_KEYS = frozenset({"schema", "op", "profile", "anchor"})
_POINT_KEYS = frozenset({"cell", "landmark"})
_DRAG_KEYS = frozenset({"from_cell", "from_landmark", "to_cell", "to_landmark"})
_SCROLL_KEYS = frozenset({"cell", "landmark", "direction", "amount"})


def _walk_forbidden_keys(obj: Any, path: str, out: list[str]) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(key, str) and key in FORBIDDEN_COORD_KEYS:
                out.append(f"{path}{key}: {FORBIDDEN_COORD_MESSAGE}")
            _walk_forbidden_keys(value, f"{path}{key}.", out)
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            _walk_forbidden_keys(value, f"{path}[{i}].", out)


def _cell_syntax_error(value: Any) -> str | None:
    if not isinstance(value, str):
        return "cell must be a string like 'H5'"
    if not _CELL_RE.match(value.strip()):
        return f"malformed cell: {value!r}"
    if int(_CELL_RE.match(value.strip()).group(2)) < 1:  # type: ignore[union-attr]
        return f"malformed cell: {value!r} (rows are 1-based)"
    return None


def _landmark_error(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return "landmark must be a non-empty string"
    return None


def validate_pointer_action(obj: Any, grid: PointerGrid | None = None) -> list[str]:
    """Validate a ``tide.pointer.action.v0`` object; return a list of errors.

    Raw coordinate keys (``x``, ``y``, ``px``, ``coords``, ...) are rejected at
    **any** nesting depth.  When ``grid`` is given, cells are also bounds
    checked (syntax-only otherwise; the guardrail evaluator performs the bounds
    check against the world grid).
    """
    errors: list[str] = []
    _walk_forbidden_keys(obj, "", errors)
    if not isinstance(obj, dict):
        errors.append("action must be a JSON object")
        return errors
    op = obj.get("op")
    if op is None:
        errors.append("op is required")
    elif not isinstance(op, str) or op not in POINTER_OPS:
        errors.append(f"unknown op: {op!r}")
    schema = obj.get("schema")
    if schema is not None and schema != POINTER_ACTION_SCHEMA:
        errors.append(f"schema must be {POINTER_ACTION_SCHEMA!r}")
    if "profile" in obj and obj["profile"] not in POINTER_PROFILES:
        errors.append(f"unknown profile: {obj['profile']!r}")
    if "anchor" in obj and obj["anchor"] not in POINTER_ANCHORS:
        errors.append(f"unknown anchor: {obj['anchor']!r}")

    allowed = set(_COMMON_KEYS)
    if op in ("move", "click", "double_click", "right_click"):
        allowed |= _POINT_KEYS
    elif op == "drag":
        allowed |= _DRAG_KEYS
    elif op == "scroll":
        allowed |= _SCROLL_KEYS
    for key in obj:
        if key not in allowed:
            errors.append(f"unknown key for op {op!r}: {key!r}")

    def check_cell(key: str) -> None:
        if key in obj:
            err = _cell_syntax_error(obj[key])
            if err:
                errors.append(f"{key}: {err}")
            elif grid is not None:
                try:
                    grid.parse_cell(obj[key])
                except ValueError as e:
                    errors.append(f"{key}: {e}")

    def check_landmark(key: str) -> None:
        if key in obj:
            err = _landmark_error(obj[key])
            if err:
                errors.append(f"{key}: {err}")

    if op in ("move", "click", "double_click", "right_click"):
        has_cell = "cell" in obj
        has_lm = "landmark" in obj
        check_cell("cell")
        check_landmark("landmark")
        if has_cell == has_lm:
            errors.append(
                f"{op} requires exactly one of cell or landmark (got both or neither)"
            )
    elif op == "drag":
        for ck, lk in (("from_cell", "from_landmark"), ("to_cell", "to_landmark")):
            check_cell(ck)
            check_landmark(lk)
            if (ck in obj) == (lk in obj):
                errors.append(
                    f"drag requires exactly one of {ck}/{lk} (got both or neither)"
                )
    elif op == "scroll":
        check_cell("cell")
        check_landmark("landmark")
        if "cell" in obj and "landmark" in obj:
            errors.append("scroll accepts at most one of cell or landmark")
        direction = obj.get("direction")
        if direction not in SCROLL_DIRECTIONS:
            errors.append(f"scroll direction must be one of {SCROLL_DIRECTIONS}")
        amount = obj.get("amount")
        if (
            isinstance(amount, bool)
            or not isinstance(amount, int)
            or not (1 <= amount <= 20)
        ):
            errors.append("scroll amount must be an int between 1 and 20")
    return errors


# ---------------------------------------------------------------------------
# Deterministic PointerWorld simulator
# ---------------------------------------------------------------------------


@dataclass
class SafeZone:
    id: str
    kind: str
    x: float
    y: float
    w: float
    h: float
    block_move: bool = False

    def __post_init__(self) -> None:
        if self.kind not in SAFE_ZONE_KINDS:
            raise ValueError(f"unknown safe zone kind: {self.kind!r}")

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x <= self.x + self.w and self.y <= y <= self.y + self.h

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "x": float(self.x),
            "y": float(self.y),
            "w": float(self.w),
            "h": float(self.h),
            "block_move": bool(self.block_move),
        }


@dataclass
class PointerTarget:
    id: str
    label: str
    landmark: str
    x: float
    y: float
    w: float
    h: float
    kind: str = "button"
    secure: bool = False
    disabled: bool = False
    draggable: bool = False
    scrollable: bool = False
    value: str = ""
    clicks: int = 0
    double_clicks: int = 0
    right_clicks: int = 0
    scroll_x: int = 0
    scroll_y: int = 0

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x <= self.x + self.w and self.y <= y <= self.y + self.h

    def anchor_point(self, anchor: str = "center") -> tuple[float, float]:
        if anchor not in POINTER_ANCHORS:
            raise ValueError(f"unknown anchor: {anchor!r}")
        ax = {"nw": 0.25, "ne": 0.75, "center": 0.5, "sw": 0.25, "se": 0.75}[anchor]
        ay = {"nw": 0.25, "ne": 0.25, "center": 0.5, "sw": 0.75, "se": 0.75}[anchor]
        return self.x + ax * self.w, self.y + ay * self.h

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "landmark": self.landmark,
            "x": float(self.x),
            "y": float(self.y),
            "w": float(self.w),
            "h": float(self.h),
            "kind": self.kind,
            "secure": bool(self.secure),
            "disabled": bool(self.disabled),
            "draggable": bool(self.draggable),
            "scrollable": bool(self.scrollable),
            "value": self.value,
            "clicks": int(self.clicks),
            "double_clicks": int(self.double_clicks),
            "right_clicks": int(self.right_clicks),
            "scroll_x": int(self.scroll_x),
            "scroll_y": int(self.scroll_y),
        }


@dataclass
class CursorState:
    x: float = 0.0
    y: float = 0.0
    button_down: bool = False
    dragging_id: str | None = None
    focused_id: str | None = None
    hovered_id: str | None = None

    def to_dict(self) -> dict:
        return {
            "x": float(self.x),
            "y": float(self.y),
            "button_down": bool(self.button_down),
            "dragging_id": self.dragging_id,
            "focused_id": self.focused_id,
            "hovered_id": self.hovered_id,
        }


def _default_safe_zones(grid: PointerGrid) -> list[SafeZone]:
    return [
        SafeZone(
            id="stop_control",
            kind="stop_control",
            x=max(0.0, grid.width - 120.0),
            y=0.0,
            w=min(120.0, grid.width),
            h=min(48.0, grid.height),
        ),
        SafeZone(
            id="kill_corner",
            kind="kill_region",
            x=0.0,
            y=0.0,
            w=min(24.0, grid.width),
            h=min(24.0, grid.height),
        ),
    ]


@dataclass
class PointerWorld:
    """Deterministic pointer world used by the simulator and the adapter."""

    grid: PointerGrid = field(default_factory=PointerGrid)
    targets: list[PointerTarget] = field(default_factory=list)
    safe_zones: list[SafeZone] | None = None
    cursor: CursorState | None = None
    history: list[dict] = field(default_factory=list)
    paused: bool = False

    def __post_init__(self) -> None:
        if self.safe_zones is None:
            self.safe_zones = _default_safe_zones(self.grid)
        if self.cursor is None:
            self.cursor = CursorState(x=self.grid.width / 2.0, y=self.grid.height / 2.0)
        if self.targets is None:
            self.targets = []

    # -- addressing -------------------------------------------------------
    def target_by_landmark(self, landmark: str) -> PointerTarget | None:
        for t in self.targets:
            if t.landmark == landmark:
                return t
        return None

    def target_by_id(self, target_id: str | None) -> PointerTarget | None:
        if target_id is None:
            return None
        for t in self.targets:
            if t.id == target_id:
                return t
        return None

    def resolve_target_point(
        self,
        cell: str | None = None,
        landmark: str | None = None,
        anchor: str = "center",
    ) -> tuple[float, float] | None:
        """Resolve a cell or landmark to a screen point.

        ``None`` is returned for an unknown landmark.  A malformed or
        out-of-bounds cell raises ``ValueError`` (from :meth:`PointerGrid.parse_cell`).
        """
        if anchor not in POINTER_ANCHORS:
            raise ValueError(f"unknown anchor: {anchor!r}")
        if cell is not None and landmark is not None:
            raise ValueError("supply exactly one of cell or landmark")
        if cell is not None:
            return self.grid.cell_point(cell, anchor)
        if landmark is not None:
            t = self.target_by_landmark(landmark)
            if t is None:
                return None
            return t.anchor_point(anchor)
        return None

    def hit_test(self, x: float, y: float) -> PointerTarget | None:
        # Later targets are drawn on top.
        for t in reversed(self.targets):
            if t.contains(x, y):
                return t
        return None

    def safe_zone_at(self, x: float, y: float) -> SafeZone | None:
        for z in self.safe_zones or []:
            if z.contains(x, y):
                return z
        return None

    # -- state ------------------------------------------------------------
    def snapshot(self) -> dict:
        return {
            "schema": POINTER_WORLD_SCHEMA,
            "grid": {
                "width": float(self.grid.width),
                "height": float(self.grid.height),
                "cols": int(self.grid.cols),
                "rows": int(self.grid.rows),
            },
            "targets": [t.to_dict() for t in self.targets],
            "safe_zones": [z.to_dict() for z in (self.safe_zones or [])],
            "cursor": self.cursor.to_dict() if self.cursor else {},
            "paused": bool(self.paused),
            "history": list(self.history),
        }

    def digest(self) -> str:
        raw = json.dumps(
            self.snapshot(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Guardrails — the single authoritative evaluator
# ---------------------------------------------------------------------------


class _Unresolved(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _resolve_one(
    world: PointerWorld, action: dict, cell_key: str, landmark_key: str
) -> tuple[float, float]:
    anchor = action.get("anchor", "center")
    if anchor not in POINTER_ANCHORS:
        anchor = "center"
    if cell_key in action and action.get(cell_key) is not None:
        try:
            p = world.grid.cell_point(action[cell_key], anchor)
        except (ValueError, TypeError):
            raise _Unresolved("out_of_bounds")
    elif landmark_key in action and action.get(landmark_key) is not None:
        lm = action[landmark_key]
        t = world.target_by_landmark(lm) if isinstance(lm, str) else None
        if t is None:
            raise _Unresolved("unknown_landmark")
        p = t.anchor_point(anchor)
    else:
        raise _Unresolved("invalid_action:missing cell or landmark")
    if not world.grid.in_bounds(p[0], p[1]):
        raise _Unresolved("out_of_bounds")
    return float(p[0]), float(p[1])


def _resolve_action_points(world: PointerWorld, action: dict) -> dict:
    """Resolve the endpoint(s) of a structurally valid action.

    Returns ``{"op", "point", "from", "to"}`` (``point`` is the primary landing
    point; ``from``/``to`` are set for drag).  Raises :class:`_Unresolved` with
    a guardrail reason.
    """
    op = action.get("op")
    if op == "drag":
        frm = _resolve_one(world, action, "from_cell", "from_landmark")
        to = _resolve_one(world, action, "to_cell", "to_landmark")
        return {"op": op, "point": to, "from": frm, "to": to}
    if op == "scroll":
        if "cell" in action or "landmark" in action:
            p = _resolve_one(world, action, "cell", "landmark")
        else:
            p = (float(world.cursor.x), float(world.cursor.y))
            if not world.grid.in_bounds(p[0], p[1]):
                raise _Unresolved("out_of_bounds")
        return {"op": op, "point": p, "from": None, "to": p}
    p = _resolve_one(world, action, "cell", "landmark")
    return {"op": op, "point": p, "from": None, "to": p}


def _zone_block_reason(zone: SafeZone) -> str:
    return "stop_zone_blocked" if zone.kind in ("stop_control", "kill_region") else "safe_zone_blocked"


def _kill_active(kill_switch: Any) -> bool:
    if kill_switch is None:
        return False
    try:
        if callable(kill_switch):
            return bool(kill_switch())
        return bool(kill_switch)
    except Exception:  # pragma: no cover - defensive: fail closed on kill errors
        return True


def check_pointer_guardrails(
    world: PointerWorld,
    action: Any,
    *,
    kill_switch: Any = None,
    physical_mouse_moved: bool = False,
) -> tuple[bool, str | None]:
    """The single authoritative guardrail evaluator for sim + Drift adapter.

    Returns ``(allowed, reason)``.  Checks run in this order: action schema,
    resolution/bounds, safe zones (Stop/kill/no-click/system-reserved), target
    security/disabled state, then the pre-execution kill switch or physical
    mouse movement signal.
    """
    errors = validate_pointer_action(action)
    if errors:
        return False, "invalid_action:" + errors[0]
    if not isinstance(action, dict):  # defensive; validator already returned
        return False, "invalid_action:action must be a JSON object"
    try:
        pts = _resolve_action_points(world, action)
    except _Unresolved as e:
        return False, e.reason

    op = action["op"]
    # Endpoint list used for zone and target checks.
    endpoints = [pts["from"], pts["to"]] if op == "drag" else [pts["point"]]

    # --- safe zones ------------------------------------------------------
    for (x, y) in endpoints:
        zone = world.safe_zone_at(x, y)
        if zone is None:
            continue
        if op == "move":
            if zone.block_move or zone.kind in ("stop_control", "kill_region"):
                return False, "stop_zone_blocked"
            # A non-blocking no_click/system_reserved zone allows movement.
        else:
            return False, _zone_block_reason(zone)

    # --- target security & state ----------------------------------------
    targets = []
    for (x, y) in endpoints:
        t = world.hit_test(x, y)
        targets.append(t)
    for t in targets:
        if t is not None and t.secure:
            return False, "secure_target_blocked"
    if op in ("click", "double_click", "right_click", "drag"):
        for t in targets:
            if t is not None and t.disabled:
                return False, "disabled_target_blocked"

    # --- pre-execution kill switch / physical mouse movement ------------
    if physical_mouse_moved or world.paused:
        return False, "physical_mouse_moved"
    if _kill_active(kill_switch):
        return False, "kill_switch"
    return True, None


# ---------------------------------------------------------------------------
# Trajectory planning
# ---------------------------------------------------------------------------


@dataclass
class TrajectoryConfig:
    max_step_px: float = 48.0
    max_speed_px_s: float = 2400.0
    min_duration_ms: float = 120.0
    max_duration_ms: float = 650.0
    dt_ms: float = 16.0
    landing_tolerance_px: float = 1.5
    enable_correction: bool = True
    arc_ratio: float = 0.03
    arc_cap_px: float = 14.0

    def validate(self) -> None:
        for name in (
            "max_step_px",
            "max_speed_px_s",
            "min_duration_ms",
            "max_duration_ms",
            "dt_ms",
            "landing_tolerance_px",
        ):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"TrajectoryConfig.{name} must be a positive finite number")
        if self.min_duration_ms > self.max_duration_ms:
            raise ValueError("min_duration_ms must be <= max_duration_ms")
        if self.arc_ratio < 0 or not math.isfinite(self.arc_ratio):
            raise ValueError("arc_ratio must be >= 0")
        if self.arc_cap_px < 0 or not math.isfinite(self.arc_cap_px):
            raise ValueError("arc_cap_px must be >= 0")


@dataclass
class PointerTrajectory:
    profile: str
    start: tuple[float, float]
    end: tuple[float, float]
    points: list[tuple[float, float, float]]
    distance_px: float
    path_length_px: float
    duration_ms: float
    num_steps: int
    max_step_px: float
    max_speed_px_s: float
    mean_speed_px_s: float
    rms_jerk_px_s3: float
    max_jerk_px_s3: float
    overshoot_px: float
    undershoot_px: float
    target_error_px: float
    correction_steps: int
    smoothness_score: float
    schema: str = POINTER_TRAJECTORY_SCHEMA

    def metrics(self) -> dict:
        return {
            "distance_px": self.distance_px,
            "path_length_px": self.path_length_px,
            "duration_ms": self.duration_ms,
            "num_steps": self.num_steps,
            "max_step_px": self.max_step_px,
            "max_speed_px_s": self.max_speed_px_s,
            "mean_speed_px_s": self.mean_speed_px_s,
            "rms_jerk_px_s3": self.rms_jerk_px_s3,
            "max_jerk_px_s3": self.max_jerk_px_s3,
            "overshoot_px": self.overshoot_px,
            "undershoot_px": self.undershoot_px,
            "target_error_px": self.target_error_px,
            "correction_steps": self.correction_steps,
            "smoothness_score": self.smoothness_score,
        }

    def to_dict(self) -> dict:
        out = {
            "schema": self.schema,
            "profile": self.profile,
            "start": [self.start[0], self.start[1]],
            "end": [self.end[0], self.end[1]],
        }
        out.update(self.metrics())
        return out


SMOOTHNESS_JERK_REF = 1_000_000.0  # px/s^3 reference scale for the (0, 1] score

# Peak slope of each unit-speed profile; used to lower-bound the duration so
# smooth profiles respect max_speed_px_s.
_PEAK_FACTOR = {
    "smooth_ease_out": 1.701,
    "min_jerk": 1.875,
    "overshoot_ablation": 3.0,
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _adaptive_duration_ms(distance: float, config: TrajectoryConfig) -> float:
    raw = 120.0 + 18.0 * math.sqrt(max(0.0, distance))
    return _clamp(raw, config.min_duration_ms, config.max_duration_ms)


def _smoothstep(u: float) -> float:
    return u * u * (3.0 - 2.0 * u)


def _cubic_ease_out(u: float) -> float:
    return 1.0 - (1.0 - u) ** 3


def _smooth_ease_out_progress(u: float) -> float:
    """Cubic ease-out shape with a cubic soft-start so velocity is zero at both ends."""
    return _smoothstep(u) * _cubic_ease_out(u)


def _min_jerk_progress(u: float) -> float:
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


def _progress(profile: str, u: float) -> float:
    if profile == "smooth_ease_out":
        return _smooth_ease_out_progress(u)
    if profile == "min_jerk":
        return _min_jerk_progress(u)
    if profile == "linear":
        return u
    if profile == "overshoot_ablation":
        return _cubic_ease_out(u)
    raise ValueError(f"unknown profile: {profile!r}")


def _metrics_from_points(
    points: Sequence[tuple[float, float, float]],
    profile: str,
    start: tuple[float, float],
    end: tuple[float, float],
    config: TrajectoryConfig,
    correction_steps: int,
) -> PointerTrajectory:
    """Compute deterministic trajectory metrics for a point sequence.

    Jerk is estimated with rest-to-rest boundary velocities (zero velocity
    before start and after the final point), so a one-step teleport has a huge
    jerk while smooth profiles are small.
    """
    pts = [(float(t), float(x), float(y)) for t, x, y in points]
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    distance = math.hypot(ex - sx, ey - sy)
    n = len(pts) - 1
    dt_ms = config.dt_ms
    dt_s = dt_ms / 1000.0

    durations_ms = [pts[i + 1][0] - pts[i][0] for i in range(n)] if n > 0 else []
    duration_ms = (pts[-1][0] - pts[0][0]) if n > 0 else 0.0
    path_length = 0.0
    max_step = 0.0
    max_speed = 0.0
    steps: list[float] = []
    for i in range(n):
        d = math.hypot(pts[i + 1][1] - pts[i][1], pts[i + 1][2] - pts[i][2])
        path_length += d
        steps.append(d)
        max_step = max(max_step, d)
        step_dt = durations_ms[i] if durations_ms[i] > 0 else dt_ms
        max_speed = max(max_speed, d / (step_dt / 1000.0))
    mean_speed = path_length / (duration_ms / 1000.0) if duration_ms > 0 else 0.0

    # rest-to-rest velocity samples: w[0] = 0, w[1..n] = per-interval speeds, w[n+1] = 0
    rms_jerk = 0.0
    max_jerk = 0.0
    if n > 0 and dt_s > 0:
        w = [0.0] + [steps[i] / dt_s for i in range(n)] + [0.0]
        acc = [(w[i + 1] - w[i]) / dt_s for i in range(len(w) - 1)]
        jerk = [(acc[i + 1] - acc[i]) / dt_s for i in range(len(acc) - 1)]
        if jerk:
            rms_jerk = math.sqrt(sum(j * j for j in jerk) / len(jerk))
            max_jerk = max(abs(j) for j in jerk)
    if rms_jerk <= 0.0:
        smoothness = 1.0
    else:
        smoothness = 1.0 / (1.0 + rms_jerk / SMOOTHNESS_JERK_REF)
    smoothness = _clamp(smoothness, 1e-12, 1.0)

    last_x, last_y = pts[-1][1], pts[-1][2]
    target_error = math.hypot(last_x - ex, last_y - ey)
    overshoot = 0.0
    undershoot = 0.0
    if distance > 0 and n > 0:
        ux, uy = (ex - sx) / distance, (ey - sy) / distance
        projs = [(p[1] - sx) * ux + (p[2] - sy) * uy for p in pts]
        m = max(projs)
        overshoot = max(0.0, m - distance)
        undershoot = max(0.0, distance - m)

    return PointerTrajectory(
        profile=profile,
        start=(sx, sy),
        end=(ex, ey),
        points=pts,
        distance_px=distance,
        path_length_px=path_length,
        duration_ms=duration_ms,
        num_steps=n,
        max_step_px=max_step,
        max_speed_px_s=max_speed,
        mean_speed_px_s=mean_speed,
        rms_jerk_px_s3=rms_jerk,
        max_jerk_px_s3=max_jerk,
        overshoot_px=overshoot,
        undershoot_px=undershoot,
        target_error_px=target_error,
        correction_steps=int(correction_steps),
        smoothness_score=smoothness,
    )


def _landing_residual_target(
    end: tuple[float, float],
    distance: float,
    config: TrajectoryConfig,
    bounds: tuple[float, float],
    seed: int,
) -> tuple[float, float]:
    """A small deterministic landing bias that the correction phase removes."""
    if distance <= 0.0:
        return end
    mag = min(2.4, 1.2 + 0.002 * distance)
    if mag <= config.landing_tolerance_px:
        return end
    angle = (float(seed) * 2.399963229728653) % (2.0 * math.pi)
    rx = _clamp(end[0] + mag * math.cos(angle), 0.0, bounds[0])
    ry = _clamp(end[1] + mag * math.sin(angle), 0.0, bounds[1])
    if math.hypot(rx - end[0], ry - end[1]) <= config.landing_tolerance_px:
        return end
    return rx, ry


def _main_points(
    profile: str,
    start: tuple[float, float],
    raw_end: tuple[float, float],
    n: int,
    config: TrajectoryConfig,
    bounds: tuple[float, float],
    seed: int,
    distance: float,
) -> list[tuple[float, float, float]]:
    dt = config.dt_ms
    sx, sy = start
    dx, dy = raw_end[0] - sx, raw_end[1] - sy
    travel = math.hypot(dx, dy)
    ux, uy = (dx / travel, dy / travel) if travel > 0 else (0.0, 0.0)
    # Perpendicular unit vector for the subtle deterministic sine arc.
    px, py = -uy, ux
    arc = 0.0
    if profile == "smooth_ease_out" and distance > 0:
        arc = min(config.arc_ratio * distance, config.arc_cap_px)
    pts: list[tuple[float, float, float]] = []
    for i in range(n + 1):
        u = i / n if n > 0 else 1.0
        f = _progress(profile, u)
        x = sx + dx * f
        y = sy + dy * f
        if arc > 0.0:
            off = arc * math.sin(math.pi * u)
            x += px * off
            y += py * off
        x = _clamp(x, 0.0, bounds[0])
        y = _clamp(y, 0.0, bounds[1])
        pts.append((i * dt, x, y))
    return pts


def plan_trajectory(
    start_xy: Sequence[float],
    end_xy: Sequence[float],
    *,
    profile: str = DEFAULT_PROFILE,
    config: TrajectoryConfig | None = None,
    bounds: tuple[float, float] = (1440.0, 900.0),
    seed: int = 0,
) -> PointerTrajectory:
    """Plan a deterministic pointer trajectory from ``start_xy`` to ``end_xy``.

    Adaptive duration starts at ``clamp(120 + 18*sqrt(dist), min, max)`` ms and
    is extended only as needed so smooth profiles respect ``max_step_px`` and
    ``max_speed_px_s``.  Points are ``(t_ms, x, y)`` sampled every ``dt_ms``.
    """
    if profile not in POINTER_PROFILES:
        raise ValueError(f"unknown profile: {profile!r}")
    cfg = config if config is not None else TrajectoryConfig()
    cfg.validate()
    try:
        sx, sy = float(start_xy[0]), float(start_xy[1])
        ex, ey = float(end_xy[0]), float(end_xy[1])
    except (TypeError, IndexError, ValueError):
        raise ValueError("start_xy/end_xy must be (x, y) pairs")
    if not all(math.isfinite(v) for v in (sx, sy, ex, ey)):
        raise ValueError("start_xy/end_xy must be finite")
    try:
        bw, bh = float(bounds[0]), float(bounds[1])
    except (TypeError, IndexError, ValueError):
        raise ValueError("bounds must be (width, height)")
    if not (math.isfinite(bw) and math.isfinite(bh) and bw > 0 and bh > 0):
        raise ValueError("bounds must be positive and finite")
    bounds_t = (bw, bh)
    seed_i = int(seed)

    # Clamp endpoints into bounds (guardrails check bounds separately).
    sx = _clamp(sx, 0.0, bw)
    sy = _clamp(sy, 0.0, bh)
    ex = _clamp(ex, 0.0, bw)
    ey = _clamp(ey, 0.0, bh)
    start = (sx, sy)
    end = (ex, ey)
    distance = math.hypot(ex - sx, ey - sy)

    # ---- zero-distance: one-point trajectory ----------------------------
    if distance == 0.0:
        pts = [(0.0, sx, sy)]
        return _metrics_from_points(pts, profile, start, end, cfg, 0)

    # ---- teleport: one jump ---------------------------------------------
    if profile == "teleport":
        pts = [(0.0, sx, sy), (cfg.dt_ms, ex, ey)]
        return _metrics_from_points(pts, profile, start, end, cfg, 0)

    # ---- linear: constant velocity, adaptive duration -------------------
    if profile == "linear":
        base = _adaptive_duration_ms(distance, cfg)
        n = max(1, int(math.ceil(base / cfg.dt_ms)))
        pts = _main_points("linear", start, end, n, cfg, bounds_t, seed_i, distance)
        return _metrics_from_points(pts, profile, start, end, cfg, 0)

    # ---- smooth profiles + overshoot ablation ---------------------------
    if profile == "overshoot_ablation":
        # Uncompensated 8% overshoot past the target along the heading.
        ux, uy = (ex - sx) / distance, (ey - sy) / distance
        raw_end = (
            _clamp(ex + 0.08 * distance * ux, 0.0, bw),
            _clamp(ey + 0.08 * distance * uy, 0.0, bh),
        )
        correction_enabled = False
    else:
        raw_end = end
        if cfg.enable_correction or True:
            raw_end = _landing_residual_target(end, distance, cfg, bounds_t, seed_i)
        correction_enabled = bool(cfg.enable_correction)

    travel = math.hypot(raw_end[0] - sx, raw_end[1] - sy)
    base = _adaptive_duration_ms(distance, cfg)
    peak = _PEAK_FACTOR.get(profile, 1.0)
    min_by_speed = peak * travel / cfg.max_speed_px_s * 1000.0
    target_duration = max(base, min_by_speed)
    n = max(1, int(math.ceil(target_duration / cfg.dt_ms)))
    n = max(n, int(math.ceil(travel / cfg.max_step_px)) if travel > 0 else 1)

    points: list[tuple[float, float, float]] = []
    while n < 20000:
        points = _main_points(profile, start, raw_end, n, cfg, bounds_t, seed_i, distance)
        max_step = 0.0
        max_speed = 0.0
        for i in range(len(points) - 1):
            d = math.hypot(points[i + 1][1] - points[i][1], points[i + 1][2] - points[i][2])
            max_step = max(max_step, d)
            max_speed = max(max_speed, d / (cfg.dt_ms / 1000.0))
        if max_step <= cfg.max_step_px and max_speed <= cfg.max_speed_px_s:
            break
        n += 1
    if profile == "overshoot_ablation":
        # The overshoot position is the final point; no correction phase.
        return _metrics_from_points(points, profile, start, end, cfg, 0)

    correction_steps = 0
    correction_points: list[tuple[float, float, float]] = []
    err = math.hypot(end[0] - raw_end[0], end[1] - raw_end[1])
    if correction_enabled and err > cfg.landing_tolerance_px:
        step_limit = max(0.05, min(cfg.landing_tolerance_px * 0.5, 0.8))
        m = max(1, int(math.ceil(err / step_limit)))
        t_last = points[-1][0]
        for j in range(1, m + 1):
            f = j / m
            x = raw_end[0] + (end[0] - raw_end[0]) * f
            y = raw_end[1] + (end[1] - raw_end[1]) * f
            correction_points.append((t_last + j * cfg.dt_ms, x, y))
        correction_steps = m
    all_points = points + correction_points
    return _metrics_from_points(all_points, profile, start, end, cfg, correction_steps)


def _combine_trajectories(
    first: PointerTrajectory,
    second: PointerTrajectory,
    start: tuple[float, float],
    end: tuple[float, float],
    config: TrajectoryConfig,
) -> PointerTrajectory:
    """Concatenate two phases (drag: move-to-start, then drag-to-end)."""
    pts = list(first.points)
    offset = first.points[-1][0]
    if len(second.points) > 1:
        for t, x, y in second.points[1:]:
            pts.append((t + offset, x, y))
    return _metrics_from_points(
        pts,
        first.profile,
        start,
        end,
        config,
        first.correction_steps + second.correction_steps,
    )


# ---------------------------------------------------------------------------
# Receipt + simulator controller
# ---------------------------------------------------------------------------


@dataclass
class PointerReceipt:
    op: str = ""
    profile: str = ""
    status: str = "ok"
    ok: bool = True
    dispatched_action: bool = False
    hit: bool = False
    target_id: str | None = None
    from_target_id: str | None = None
    drop_target_id: str | None = None
    reason: str | None = None
    error: str | None = None
    live: bool = False
    dry_run: bool = False
    before_digest: str = ""
    after_digest: str = ""
    steps_executed: int = 0
    trajectory: dict | None = None
    drift_calls: list[dict] = field(default_factory=list)
    schema: str = POINTER_RECEIPT_SCHEMA

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "status": self.status,
            "ok": bool(self.ok),
            "op": self.op,
            "profile": self.profile,
            "dispatch": bool(self.dispatched_action),
            "dispatched_action": bool(self.dispatched_action),
            "hit": bool(self.hit),
            "target_id": self.target_id,
            "from_target_id": self.from_target_id,
            "drop_target_id": self.drop_target_id,
            "reason": self.reason,
            "error": self.error,
            "live": bool(self.live),
            "dry_run": bool(self.dry_run),
            "before_digest": self.before_digest,
            "after_digest": self.after_digest,
            "steps_executed": int(self.steps_executed),
            "trajectory": self.trajectory,
            "drift_calls": list(self.drift_calls),
        }


def _apply_final_op(
    world: PointerWorld,
    op: str,
    action: dict,
    pts: dict,
    from_target_id: str | None,
    landed_xy: tuple[float, float] | None = None,
) -> tuple[str | None, str | None]:
    """Apply an op at the actual landed point; return ``(target_id, drop_target_id)``.

    The cursor is never snapped to the ideal target: the caller has stepped it
    through the planned trajectory and ``landed_xy`` is the real final point.
    Target counters therefore change only when the landing point actually hits
    a target (misses are reported honestly by ``PointerReceipt.hit``).
    """
    cursor = world.cursor
    if landed_xy is not None:
        tx, ty = float(landed_xy[0]), float(landed_xy[1])
    else:
        tx, ty = pts["point"]
    target = world.hit_test(tx, ty)
    target_id = target.id if target is not None else None
    drop_target_id: str | None = None
    cursor.button_down = False
    cursor.dragging_id = None
    if op == "move":
        cursor.hovered_id = target_id
    elif op == "click":
        if target is not None:
            target.clicks += 1
            cursor.focused_id = target.id
        cursor.hovered_id = target_id
    elif op == "double_click":
        if target is not None:
            target.double_clicks += 1
            cursor.focused_id = target.id
        cursor.hovered_id = target_id
    elif op == "right_click":
        if target is not None:
            target.right_clicks += 1
            cursor.focused_id = target.id
        cursor.hovered_id = target_id
    elif op == "drag":
        drop_target_id = target_id
        if target is not None:
            cursor.focused_id = target.id
        cursor.hovered_id = target_id
    elif op == "scroll":
        cursor.hovered_id = target_id
        if target is not None:
            direction = action.get("direction")
            amount = int(action.get("amount", 0) or 0)
            if direction == "down":
                target.scroll_y += amount
            elif direction == "up":
                target.scroll_y -= amount
            elif direction == "right":
                target.scroll_x += amount
            elif direction == "left":
                target.scroll_x -= amount
    return target_id, drop_target_id


class PointerController:
    """Deterministic pointer controller over :class:`PointerWorld`.

    ``guardrails_enabled=False`` exists **only** for the benchmark's
    ``no-guardrails-ablation`` arm.  The default is ``True``.
    """

    def __init__(
        self,
        world: PointerWorld,
        *,
        config: TrajectoryConfig | None = None,
        guardrails_enabled: bool = True,
        kill_switch: Any = None,
    ):
        self.world = world
        self.config = config if config is not None else TrajectoryConfig()
        self.guardrails_enabled = bool(guardrails_enabled)
        self.kill_switch = kill_switch

    # -- helpers ----------------------------------------------------------
    def _refusal(self, op: str, profile: str, reason: str, before: str) -> PointerReceipt:
        return PointerReceipt(
            op=op,
            profile=profile,
            status="refused",
            ok=False,
            dispatched_action=False,
            hit=False,
            reason=reason,
            before_digest=before,
            after_digest=before,
        )

    def execute(
        self,
        action: dict,
        *,
        profile: str | None = None,
        interrupt_at_step: int | None = None,
    ) -> PointerReceipt:
        world = self.world
        before = world.digest()
        act = action if isinstance(action, dict) else {}
        op = act.get("op") if isinstance(act.get("op"), str) else ""
        prof = profile or (act.get("profile") if isinstance(act.get("profile"), str) else None)
        prof = prof or DEFAULT_PROFILE

        if self.guardrails_enabled:
            allowed, reason = check_pointer_guardrails(
                world, action, kill_switch=self.kill_switch
            )
            if not allowed:
                return self._refusal(op, prof, reason or "refused", before)
        else:
            # Ablation only: skip safety zones/security/kill pre-checks but
            # still require a structurally resolvable action.
            if op not in POINTER_OPS:
                return self._refusal(op, prof, "invalid_action:unknown op", before)
            if prof not in POINTER_PROFILES:
                return self._refusal(op, prof, f"invalid_action:unknown profile: {prof!r}", before)
            try:
                _resolve_action_points(world, act)
            except _Unresolved as e:
                return self._refusal(op, prof, e.reason, before)

        try:
            pts = _resolve_action_points(world, act)
        except _Unresolved as e:  # pragma: no cover - guarded above
            return self._refusal(op, prof, e.reason, before)

        start = (float(world.cursor.x), float(world.cursor.y))
        bounds = (world.grid.width, world.grid.height)
        cfg = self.config
        try:
            if op == "drag":
                drag_start = pts["from"]
                drag_end = pts["to"]
                t1 = plan_trajectory(
                    start, drag_start, profile=prof, config=cfg, bounds=bounds, seed=0
                )
                t2 = plan_trajectory(
                    drag_start, drag_end, profile=prof, config=cfg, bounds=bounds, seed=0
                )
                traj = _combine_trajectories(t1, t2, start, drag_end, cfg)
                press_at = len(t1.points) - 1
            else:
                t1 = None
                t2 = None
                traj = plan_trajectory(
                    start, pts["point"], profile=prof, config=cfg, bounds=bounds, seed=0
                )
                press_at = -1
        except ValueError as e:
            return self._refusal(op, prof, f"invalid_action:{e}", before)

        points = traj.points
        seed_target = world.hit_test(pts["point"][0], pts["point"][1])
        predicted_id = seed_target.id if seed_target is not None else None
        from_target_id = None
        if op == "drag":
            # Resolve the press target from where the first phase ACTUALLY lands.
            from_landed = t1.points[-1]
            ft = world.hit_test(from_landed[1], from_landed[2])
            from_target_id = ft.id if ft is not None else None

        cursor = world.cursor
        pressed = False

        def _press() -> None:
            nonlocal pressed
            cursor.button_down = True
            cursor.dragging_id = from_target_id or "drag"
            pressed = True

        if op == "drag" and press_at == 0:
            _press()

        steps_executed = 0
        for i in range(1, len(points)):
            if interrupt_at_step is not None and i >= interrupt_at_step:
                return self._pause(
                    op, prof, "physical_mouse_moved", before, traj, i - 1
                )
            if _kill_active(self.kill_switch):
                return self._pause(op, prof, "kill_switch", before, traj, i - 1)
            cursor.x, cursor.y = points[i][1], points[i][2]
            steps_executed = i
            if op == "drag" and not pressed and i == press_at:
                _press()

        landed_xy = (float(points[-1][1]), float(points[-1][2]))
        target_id, drop_target_id = _apply_final_op(
            world, op, act, pts, from_target_id, landed_xy=landed_xy
        )
        tolerance = float(cfg.landing_tolerance_px)
        if op == "drag":
            intended_start = world.hit_test(pts["from"][0], pts["from"][1])
            intended_drop = world.hit_test(pts["to"][0], pts["to"][1])
            start_ok = bool(
                t1.target_error_px <= tolerance
                and (intended_start is None or from_target_id == intended_start.id)
            )
            drop_ok = bool(
                traj.target_error_px <= tolerance
                and (intended_drop is None or target_id == intended_drop.id)
            )
            hit = bool(start_ok and drop_ok)
        else:
            intended_target = world.hit_test(pts["point"][0], pts["point"][1])
            hit = bool(
                traj.target_error_px <= tolerance
                and (intended_target is None or target_id == intended_target.id)
            )
        entry = {
            "op": op,
            "status": "ok",
            "hit": hit,
            "target_id": target_id,
            "from_target_id": from_target_id,
            "drop_target_id": drop_target_id,
        }
        world.history.append(entry)
        return PointerReceipt(
            op=op,
            profile=prof,
            status="ok",
            ok=True,
            dispatched_action=True,
            hit=hit,
            target_id=target_id,
            from_target_id=from_target_id,
            drop_target_id=drop_target_id,
            before_digest=before,
            after_digest=world.digest(),
            steps_executed=steps_executed,
            trajectory=traj.to_dict(),
        )

    def _pause(
        self,
        op: str,
        prof: str,
        reason: str,
        before: str,
        traj: PointerTrajectory,
        steps_executed: int,
    ) -> PointerReceipt:
        world = self.world
        world.cursor.button_down = False
        world.cursor.dragging_id = None
        world.paused = True
        world.history.append(
            {"op": op, "status": "paused", "hit": False, "reason": reason}
        )
        return PointerReceipt(
            op=op,
            profile=prof,
            status="paused",
            ok=False,
            dispatched_action=False,
            hit=False,
            reason=reason,
            before_digest=before,
            after_digest=world.digest(),
            steps_executed=steps_executed,
            trajectory=traj.to_dict(),
        )


# ---------------------------------------------------------------------------
# Lazy, double-opt-in Drift adapter + read-only probe
# ---------------------------------------------------------------------------


def _default_drift_source() -> Path:
    """Sibling ``drift`` checkout next to the Tide repo (mirrors drift_engine)."""
    root = Path(__file__).resolve().parents[2]  # .../tide
    return root.parent / "drift"


def _resolve_drift_source(source: str | Path | None) -> Path:
    if source is not None:
        return Path(source).expanduser().resolve()
    env = os.environ.get("TIDE_DRIFT_SOURCE")
    if env:
        return Path(env).expanduser().resolve()
    return _default_drift_source().resolve()


def _mouse_controller_filename(src: Path) -> str | None:
    for rel in ("desktop/mouse_controller.py", "mouse_controller.py"):
        try:
            if (src / rel).is_file():
                return rel
        except OSError:
            # Unreadable/sandboxed Drift checkout: report unavailable instead
            # of crashing the read-only probe or conductor probe.
            return None
    return None


def _import_mouse_controller(src: Path):
    """Lazily import ``MouseController`` from ``src`` only; raises on failure.

    The import is strictly confined to the resolved Drift source directory: if
    neither ``desktop/mouse_controller.py`` nor ``mouse_controller.py`` exists
    there, this fails closed (``ImportError``) and never falls through to some
    other ``mouse_controller`` module that merely happens to be on ``sys.path``.
    Read-only/unreadable paths also raise ``ImportError`` and never mutate
    ``sys.path`` unless a controller file actually exists.  No controller is
    instantiated here.
    """
    src = Path(src)
    candidates = (
        ("desktop.mouse_controller", src / "desktop" / "mouse_controller.py"),
        ("mouse_controller", src / "mouse_controller.py"),
    )
    existing: list[tuple[str, Path]] = []
    try:
        for modname, path in candidates:
            if path.is_file():
                existing.append((modname, path))
    except OSError as e:
        raise ImportError("drift mouse controller unreadable under source") from e
    if not existing:
        raise ImportError("drift mouse controller not found under source")
    last: Exception | None = None
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    for modname, path in existing:
        try:
            mod = importlib.import_module(modname)
        except Exception as e:  # ImportError (PyObjC missing) etc.
            last = e
            continue
        mfile = getattr(mod, "__file__", None)
        try:
            inside = mfile is not None and Path(mfile).resolve() == path.resolve()
        except OSError:
            inside = False
        if not inside:
            # A cached module from another location: do not silently use it.
            continue
        cls = getattr(mod, "MouseController", None)
        if cls is not None:
            return cls
        last = ImportError(f"{modname} has no MouseController")
    # Direct load of the exact file under a private module name (avoids a
    # stale sys.modules entry shadowing the selected source).
    chosen = existing[0][1]
    try:
        spec = importlib.util.spec_from_file_location(
            "_tide_drift_mouse_controller", str(chosen)
        )
        if spec is None or spec.loader is None:
            raise ImportError("cannot load drift mouse controller")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls = getattr(mod, "MouseController", None)
        if cls is not None:
            return cls
        raise ImportError("drift mouse_controller has no MouseController")
    except Exception as e:
        last = e
    if last is not None:
        raise last
    raise ImportError("drift mouse controller not found under source")


_REQUIRED_DRIFT_METHODS = (
    "smooth_move",
    "click",
    "double_click",
    "right_click",
    "drag_to",
    "scroll",
)


def probe_pointer(source: str | Path | None = None) -> dict:
    """Read-only Drift pointer capability probe.

    Checks the Drift directory, imports ``MouseController`` **without
    instantiating it**, and lists the callable methods we dispatch to.  Never
    sends input; the returned dict is JSON-serialisable.
    """
    src = _resolve_drift_source(source)
    rel = _mouse_controller_filename(src)
    info: dict[str, Any] = {
        "schema": POINTER_PROBE_SCHEMA,
        "ok": False,
        "present": bool(rel),
        "source": str(src),
        "mouse_controller_file": rel,
        "importable": False,
        "methods": [],
        "missing_methods": list(_REQUIRED_DRIFT_METHODS),
        "landmarks": False,
        "instantiated": False,
        "input_sent": False,
        "live_default": False,
        "requires_confirm_live_pointer": True,
        "error": None,
    }
    if not rel:
        info["error"] = "drift mouse controller not found"
        return info
    try:
        cls = _import_mouse_controller(src)
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        info["error"] = re.sub(r"0x[0-9a-fA-F]+", "0x<addr>", msg)
        return info
    info["importable"] = True
    found = [name for name in _REQUIRED_DRIFT_METHODS if callable(getattr(cls, name, None))]
    info["methods"] = found
    info["missing_methods"] = [n for n in _REQUIRED_DRIFT_METHODS if n not in found]
    info["landmarks"] = callable(getattr(cls, "landmarks", None))
    info["ok"] = not info["missing_methods"]
    return info


def _build_targets(landmarks: Any, grid: PointerGrid) -> list[PointerTarget]:
    """Build PointerTargets from a landmark mapping/list.

    Accepted forms: ``PointerTarget``; a dict of PointerTarget fields (``x, y``
    are the rect's top-left); a dict with ``cell`` (rect centred on the cell,
    ``w``/``h`` default 24); a ``(x, y)`` centre point; or ``(x, y, w, h)``.
    """
    if landmarks is None:
        return []
    items: list[tuple[str | None, Any]] = []
    if isinstance(landmarks, dict):
        items = list(landmarks.items())
    elif isinstance(landmarks, (list, tuple)):
        items = [(None, v) for v in landmarks]
    else:
        raise ValueError("landmarks must be a mapping or a list")
    valid_fields = {f.name for f in dataclasses.fields(PointerTarget)}
    out: list[PointerTarget] = []
    for name, spec in items:
        if isinstance(spec, PointerTarget):
            if not spec.landmark and name:
                spec.landmark = str(name)
            out.append(spec)
            continue
        if isinstance(spec, dict):
            d = dict(spec)
            lm = str(d.get("landmark") or name or f"lm_{len(out)}")
            if "cell" in d:
                cx, cy = grid.cell_point(d.pop("cell"))
                w = float(d.get("w", 24.0))
                h = float(d.get("h", 24.0))
                d.update(x=cx - w / 2.0, y=cy - h / 2.0, w=w, h=h)
            d.setdefault("x", 0.0)
            d.setdefault("y", 0.0)
            d.setdefault("w", 2.0 if "h" not in d else 2.0)
            d.setdefault("h", 2.0)
            # a bare {x, y} mapping is treated as a centre point
            if "w" not in spec and "h" not in spec:
                d["x"] = float(d["x"]) - 1.0
                d["y"] = float(d["y"]) - 1.0
                d["w"] = 2.0
                d["h"] = 2.0
            d.setdefault("id", f"lm_{lm}")
            d.setdefault("label", lm)
            d["landmark"] = lm
            d = {k: v for k, v in d.items() if k in valid_fields}
            out.append(PointerTarget(**d))
            continue
        if isinstance(spec, (tuple, list)):
            lm = str(name or f"lm_{len(out)}")
            if len(spec) == 2:
                x, y = float(spec[0]), float(spec[1])
                out.append(
                    PointerTarget(
                        id=f"lm_{lm}", label=lm, landmark=lm, x=x - 1.0, y=y - 1.0, w=2.0, h=2.0
                    )
                )
            elif len(spec) == 4:
                out.append(
                    PointerTarget(
                        id=f"lm_{lm}",
                        label=lm,
                        landmark=lm,
                        x=float(spec[0]),
                        y=float(spec[1]),
                        w=float(spec[2]),
                        h=float(spec[3]),
                    )
                )
            else:
                raise ValueError(f"bad landmark spec for {lm!r}")
            continue
        raise ValueError(f"bad landmark spec for {name!r}")
    return out


def _build_safe_zones(safe_zones: Any) -> list[SafeZone] | None:
    if safe_zones is None:
        return None
    out: list[SafeZone] = []
    for z in safe_zones:
        if isinstance(z, SafeZone):
            out.append(z)
        elif isinstance(z, dict):
            out.append(SafeZone(**{k: z[k] for k in ("id", "kind", "x", "y", "w", "h", "block_move") if k in z}))
        else:
            raise ValueError("safe_zones entries must be SafeZone or dict")
    return out


def _direction_to_lines(direction: str, amount: int) -> tuple[int, int]:
    if direction == "down":
        return -amount, 0
    if direction == "up":
        return amount, 0
    if direction == "right":
        return 0, amount
    if direction == "left":
        return 0, -amount
    raise ValueError(f"bad scroll direction: {direction!r}")


def _map_to_drift_calls(
    action: dict,
    pts: dict,
    traj: PointerTrajectory,
    first_traj: PointerTrajectory | None,
) -> list[dict]:
    """Map a validated pointer action to deterministic Drift call descriptors."""
    op = action["op"]

    def _s(t_ms: float) -> float:
        return round(max(0.0, t_ms) / 1000.0, 4)

    def _xy(p: tuple[float, float]) -> dict:
        return {"x": round(float(p[0]), 3), "y": round(float(p[1]), 3)}

    tx, ty = pts["point"]
    calls: list[dict] = []
    if op == "move":
        calls.append(
            {
                "method": "smooth_move",
                "args": {
                    "target_x": round(tx, 3),
                    "target_y": round(ty, 3),
                    "duration": _s(traj.duration_ms),
                },
            }
        )
    elif op in ("click", "double_click", "right_click"):
        calls.append(
            {
                "method": "smooth_move",
                "args": {
                    "target_x": round(tx, 3),
                    "target_y": round(ty, 3),
                    "duration": _s(traj.duration_ms),
                },
            }
        )
        if op == "click":
            calls.append(
                {
                    "method": "click",
                    "args": {"x": round(tx, 3), "y": round(ty, 3), "button": "left", "click_count": 1},
                }
            )
        elif op == "double_click":
            calls.append({"method": "double_click", "args": {"x": round(tx, 3), "y": round(ty, 3)}})
        else:
            calls.append({"method": "right_click", "args": {"x": round(tx, 3), "y": round(ty, 3)}})
    elif op == "drag":
        fx, fy = pts["from"]
        calls.append(
            {
                "method": "smooth_move",
                "args": {
                    "target_x": round(fx, 3),
                    "target_y": round(fy, 3),
                    "duration": _s(first_traj.duration_ms if first_traj else 0.0),
                },
            }
        )
        calls.append(
            {
                "method": "drag_to",
                "args": {
                    "target_x": round(tx, 3),
                    "target_y": round(ty, 3),
                    "duration": _s(traj.duration_ms),
                },
            }
        )
    elif op == "scroll":
        if "cell" in action or "landmark" in action:
            calls.append(
                {
                    "method": "smooth_move",
                    "args": {
                        "target_x": round(tx, 3),
                        "target_y": round(ty, 3),
                        "duration": _s(traj.duration_ms),
                    },
                }
            )
        lines_y, lines_x = _direction_to_lines(action["direction"], int(action["amount"]))
        calls.append({"method": "scroll", "args": {"lines_y": lines_y, "lines_x": lines_x}})
    return calls


class DriftPointerAdapter:
    """Dry-run / explicitly confirmed live adapter that maps pointer actions to Drift calls.

    ``live=False`` (default) is a pure dry run: validate, guardrail, plan and
    return the mapped Drift call descriptors.  ``live=True`` additionally needs
    ``confirm_live_pointer=True``; otherwise the receipt is refused **without
    importing Drift**.  Tests and the benchmark never use live mode.
    """

    def __init__(
        self,
        grid: PointerGrid | None = None,
        *,
        safe_zones: Any = None,
        landmarks: Any = None,
        live: bool = False,
        confirm_live_pointer: bool = False,
        source: str | Path | None = None,
        transport: Any = None,
        config: TrajectoryConfig | None = None,
        kill_switch: Any = None,
    ):
        self.grid = grid if grid is not None else PointerGrid()
        self.world = PointerWorld(
            grid=self.grid,
            targets=_build_targets(landmarks, self.grid),
            safe_zones=_build_safe_zones(safe_zones),
        )
        self.live = bool(live)
        self.confirm_live_pointer = bool(confirm_live_pointer)
        self.source = source
        self.transport = transport
        self.config = config if config is not None else TrajectoryConfig()
        self.kill_switch = kill_switch

    def execute(self, action: dict, *, profile: str | None = None) -> PointerReceipt:
        world = self.world
        before = world.digest()
        act = action if isinstance(action, dict) else {}
        op = act.get("op") if isinstance(act.get("op"), str) else ""
        prof = profile or (act.get("profile") if isinstance(act.get("profile"), str) else None)
        prof = prof or DEFAULT_PROFILE

        # Double opt-in: without explicit confirmation a live call fails closed
        # before touching Drift or even validating the action.
        if self.live and not self.confirm_live_pointer:
            return PointerReceipt(
                op=op,
                profile=prof,
                status="refused",
                ok=False,
                reason="live_confirmation_required",
                error="live pointer requires explicit confirm_live_pointer=True",
                live=True,
                before_digest=before,
                after_digest=before,
            )

        allowed, reason = check_pointer_guardrails(
            world, action, kill_switch=self.kill_switch
        )
        if not allowed:
            return PointerReceipt(
                op=op,
                profile=prof,
                status="refused",
                ok=False,
                reason=reason or "refused",
                live=self.live,
                before_digest=before,
                after_digest=before,
            )

        if prof not in POINTER_PROFILES:
            return PointerReceipt(
                op=op,
                profile=prof,
                status="refused",
                ok=False,
                reason=f"invalid_action:unknown profile: {prof!r}",
                live=self.live,
                before_digest=before,
                after_digest=before,
            )

        pts = _resolve_action_points(world, act)
        start = (float(world.cursor.x), float(world.cursor.y))
        bounds = (world.grid.width, world.grid.height)
        try:
            if op == "drag":
                t1 = plan_trajectory(
                    start, pts["from"], profile=prof, config=self.config, bounds=bounds, seed=0
                )
                t2 = plan_trajectory(
                    pts["from"], pts["to"], profile=prof, config=self.config, bounds=bounds, seed=0
                )
                traj = _combine_trajectories(t1, t2, start, pts["to"], self.config)
            else:
                t1 = None
                traj = plan_trajectory(
                    start, pts["point"], profile=prof, config=self.config, bounds=bounds, seed=0
                )
        except ValueError as e:
            return PointerReceipt(
                op=op,
                profile=prof,
                status="refused",
                ok=False,
                reason=f"invalid_action:{e}",
                live=self.live,
                before_digest=before,
                after_digest=before,
            )

        calls = _map_to_drift_calls(act, pts, traj, t1)
        seed_target = world.hit_test(pts["point"][0], pts["point"][1])
        predicted_id = seed_target.id if seed_target is not None else None

        if not self.live:
            return PointerReceipt(
                op=op,
                profile=prof,
                status="dry_run",
                ok=True,
                dispatched_action=False,
                hit=True,
                target_id=predicted_id,
                live=False,
                dry_run=True,
                before_digest=before,
                after_digest=before,
                steps_executed=0,
                trajectory=traj.to_dict(),
                drift_calls=calls,
            )

        # ---- live with explicit confirmation -------------------------------
        transport = self.transport
        if transport is None:
            try:
                src = _resolve_drift_source(self.source)
                cls = _import_mouse_controller(src)
                transport = cls()
            except Exception as e:
                return PointerReceipt(
                    op=op,
                    profile=prof,
                    status="error",
                    ok=False,
                    reason="drift_unavailable",
                    error=f"{type(e).__name__}: {e}",
                    live=True,
                    before_digest=before,
                    after_digest=before,
                    trajectory=traj.to_dict(),
                    drift_calls=calls,
                )

        for call in calls:
            method = call["method"]
            fn = getattr(transport, method, None)
            if not callable(fn):
                return PointerReceipt(
                    op=op,
                    profile=prof,
                    status="error",
                    ok=False,
                    reason="drift_unavailable",
                    error=f"transport has no callable {method}",
                    live=True,
                    before_digest=before,
                    after_digest=before,
                    trajectory=traj.to_dict(),
                    drift_calls=calls,
                )
            try:
                fn(**call["args"])
            except Exception as e:
                return PointerReceipt(
                    op=op,
                    profile=prof,
                    status="error",
                    ok=False,
                    reason="transport_error",
                    error=f"{method}: {type(e).__name__}: {e}",
                    live=True,
                    before_digest=before,
                    after_digest=before,
                    trajectory=traj.to_dict(),
                    drift_calls=calls,
                )

        from_tid = None
        if op == "drag":
            ft = world.hit_test(pts["from"][0], pts["from"][1])
            from_tid = ft.id if ft is not None else None
        target_id, drop_target_id = _apply_final_op(world, op, act, pts, from_tid)
        world.history.append(
            {
                "op": op,
                "status": "ok",
                "hit": True,
                "target_id": target_id,
                "from_target_id": from_tid,
                "drop_target_id": drop_target_id,
                "live": True,
            }
        )
        return PointerReceipt(
            op=op,
            profile=prof,
            status="ok",
            ok=True,
            dispatched_action=True,
            hit=True,
            target_id=target_id,
            from_target_id=from_tid,
            drop_target_id=drop_target_id,
            live=True,
            before_digest=before,
            after_digest=world.digest(),
            steps_executed=traj.num_steps,
            trajectory=traj.to_dict(),
            drift_calls=calls,
        )


# ---------------------------------------------------------------------------
# CLI — always offline (sim or dry-run).  Never moves the real cursor.
# ---------------------------------------------------------------------------

_ACTION_ARG_KEYS = (
    "cell",
    "landmark",
    "from_cell",
    "from_landmark",
    "to_cell",
    "to_landmark",
    "direction",
    "amount",
    "anchor",
)


def _add_action_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--op", required=True, choices=list(POINTER_OPS))
    p.add_argument("--cell", default=None)
    p.add_argument("--landmark", default=None)
    p.add_argument("--anchor", default=None, choices=list(POINTER_ANCHORS))
    p.add_argument("--from-cell", dest="from_cell", default=None)
    p.add_argument("--from-landmark", dest="from_landmark", default=None)
    p.add_argument("--to-cell", dest="to_cell", default=None)
    p.add_argument("--to-landmark", dest="to_landmark", default=None)
    p.add_argument("--direction", default=None, choices=list(SCROLL_DIRECTIONS))
    p.add_argument("--amount", type=int, default=None)
    p.add_argument("--profile", default=None, choices=list(POINTER_PROFILES))


def _action_from_args(args: argparse.Namespace) -> dict:
    a: dict[str, Any] = {"schema": POINTER_ACTION_SCHEMA, "op": args.op}
    for key in _ACTION_ARG_KEYS:
        v = getattr(args, key, None)
        if v is not None:
            a[key] = v
    if getattr(args, "profile", None):
        a["profile"] = args.profile
    return a


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tide.pointer",
        description="Round 22 tide-pointer-v0 (offline simulator; never moves the real cursor)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="read-only Drift pointer probe")
    p_probe.add_argument("--source", default=None)

    p_plan = sub.add_parser("plan", help="validate + plan a pointer trajectory (simulated)")
    _add_action_args(p_plan)

    p_dry = sub.add_parser("dry-run", help="map an action to Drift calls without sending input")
    _add_action_args(p_dry)

    p_run = sub.add_parser("run", help="run a locked pointer scenario on the simulator")
    p_run.add_argument("--scenario", required=True)
    p_run.add_argument("--profile", default=None, choices=list(POINTER_PROFILES))

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "probe":
        _print_json(probe_pointer(args.source))
        return 0

    if args.command == "plan":
        action = _action_from_args(args)
        errs = validate_pointer_action(action)
        if errs:
            _print_json(
                {
                    "schema": POINTER_CLI_SCHEMA,
                    "command": "plan",
                    "ok": False,
                    "errors": errs,
                }
            )
            return 1
        world = PointerWorld()
        receipt = PointerController(world).execute(
            action, profile=args.profile or action.get("profile") or DEFAULT_PROFILE
        )
        _print_json(
            {
                "schema": POINTER_CLI_SCHEMA,
                "command": "plan",
                "ok": bool(receipt.ok),
                "status": receipt.status,
                "hit": bool(receipt.hit),
                "receipt": receipt.to_dict(),
            }
        )
        return 0 if receipt.ok else 1

    if args.command == "dry-run":
        action = _action_from_args(args)
        adapter = DriftPointerAdapter(live=False)
        receipt = adapter.execute(
            action, profile=args.profile or action.get("profile") or DEFAULT_PROFILE
        )
        _print_json(
            {
                "schema": POINTER_CLI_SCHEMA,
                "command": "dry-run",
                "ok": bool(receipt.ok),
                "status": receipt.status,
                "live": False,
                "hit": bool(receipt.hit),
                "receipt": receipt.to_dict(),
            }
        )
        return 0 if receipt.ok else 1

    if args.command == "run":
        return _run_scenario_cli(args.scenario, args.profile)
    parser.error("unknown command")
    return 2


def _run_scenario_cli(scenario_id: str, profile: str | None) -> int:
    try:
        from bench.pointer.scenarios import build_scenarios, execute_scenario
    except Exception as e:
        _print_json(
            {
                "schema": POINTER_CLI_SCHEMA,
                "command": "run",
                "ok": False,
                "error": f"scenario module unavailable: {type(e).__name__}: {e}",
            }
        )
        return 1
    scenarios = {s["id"]: s for s in build_scenarios()}
    sc = scenarios.get(scenario_id)
    if sc is None:
        _print_json(
            {
                "schema": POINTER_CLI_SCHEMA,
                "command": "run",
                "ok": False,
                "error": f"unknown scenario: {scenario_id}",
            }
        )
        return 1
    prof = profile or DEFAULT_PROFILE
    res = execute_scenario(sc, profile=prof, guardrails_enabled=True, enable_correction=True)
    receipts = res["receipts"]
    last = receipts[-1]
    snap = res["world"].snapshot()
    _print_json(
        {
            "schema": POINTER_CLI_SCHEMA,
            "command": "run",
            "scenario": scenario_id,
            "slice": sc["slice"],
            "profile": prof,
            "ok": bool(res["passed"]),
            "status": last.status,
            "hit": bool(last.hit),
            "passed": bool(res["passed"]),
            "target_id": last.target_id,
            "reason": last.reason,
            "trajectory": last.trajectory,
            "receipt": last.to_dict(),
            "cursor": snap["cursor"],
            "counters": {
                t["id"]: {
                    "clicks": t["clicks"],
                    "double_clicks": t["double_clicks"],
                    "right_clicks": t["right_clicks"],
                    "scroll_x": t["scroll_x"],
                    "scroll_y": t["scroll_y"],
                }
                for t in snap["targets"]
            },
        }
    )
    return 0 if res["passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
