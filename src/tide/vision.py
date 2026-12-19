"""Tide Vision v0 - change-gated, privacy-safe, opt-in pixel fallback.

Round 23.  Pure Python stdlib, Python 3.9+, deterministic, offline by default.

This module deliberately lives in its own ``tide.vision.*`` schema family and
never relaxes ``tide.action.v0`` (which still refuses raw coordinates) or the
Round 22 pointer contract.  Vision proposals are *suggestions*: they are
mapped to ``tide.pointer.action.v0`` click actions on the fixed 16x10 grid and
must pass the authoritative pointer guardrails plus an explicit bounding-box
check against secure rects and safe zones before they are executable.

Privacy model (fail closed):
  * ``VisionPolicy.opt_in`` must be True.
  * the app must be on an explicitly configured allowlist;
  * ``privacy_acl_valid`` must be exactly True unless that check is disabled;
  * every secure rect is zeroed (conservatively padded by one raster pixel)
    BEFORE hashing / diffing when ``mask_secure_regions`` is True;
  * no raw pixels, screenshot files or unmasked secure bytes are ever stored
    on disk or emitted in receipts/traces (``disk_writes`` is always 0).

Capture is never performed here.  :class:`MacVisionAdapter` is lazy and double
opt-in (``live=True`` AND ``confirm_live_capture=True``) and only ever uses an
injected ``transport``; without one it fails closed structurally
(``capture_backend_unavailable``).  It never spawns ``screencapture`` and never
imports ScreenCaptureKit/Quartz by itself.  ``probe_vision`` only inspects
module specs / PATH.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import sys
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Sequence

from .pointer import (
    POINTER_ACTION_SCHEMA,
    POINTER_ANCHORS,
    PointerGrid,
    PointerTarget,
    PointerWorld,
    check_pointer_guardrails,
    validate_pointer_action,
)

# ---------------------------------------------------------------------------
# Separate opt-in schemas & constants
# ---------------------------------------------------------------------------

VISION_FRAME_SCHEMA = "tide.vision.frame.v0"
VISION_CAPTURE_SCHEMA = "tide.vision.capture.v0"
VISION_REGION_SCHEMA = "tide.vision.region.v0"
VISION_GATE_SCHEMA = "tide.vision.gate.v0"
VISION_RECEIPT_SCHEMA = "tide.vision.receipt.v0"
VISION_PROBE_SCHEMA = "tide.vision.probe.v0"
VISION_CLI_SCHEMA = "tide.vision.cli.v0"

VISION_MODES = (
    "change_gated",
    "all_frames",
    "block_hash_only",
    "dhash_only",
    "no_privacy_mask_ablation",
)

DEFAULT_RASTER_WIDTH = 64
DEFAULT_RASTER_HEIGHT = 40
DEFAULT_BLOCK_SIZE = 8          # 64x40 -> 8x5 = 40 blocks of 8x8 raster pixels
DEFAULT_SCREEN_WIDTH = 1440.0
DEFAULT_SCREEN_HEIGHT = 900.0
DEFAULT_GRID_COLS = 16
DEFAULT_GRID_ROWS = 10
SECRET_SENTINEL_FILL = 0        # value written over secure regions before hashing
MAX_HISTORY_FRAMES = 64
DEFAULT_MAX_HISTORY_FRAMES = 8

# Keys that must never appear in frame/receipt JSON (raw pixels / secrets).
_FRAME_PRIVATE_META_KEYS = frozenset(
    {"pixels", "raw", "raw_pixels", "secret", "secret_value", "password", "screenshot"}
)

_META_MAX_DEPTH = 4


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


@dataclass
class VisionPolicy:
    """Capture / privacy / change-gate policy.  Defaults are fail-closed."""

    opt_in: bool = False
    allowlist_apps: tuple[str, ...] = ()
    mask_secure_regions: bool = True
    store_raw_frames: bool = False
    max_history_frames: int = DEFAULT_MAX_HISTORY_FRAMES
    fail_closed_on_unknown_acl: bool = True
    pixel_diff_threshold: int = 6
    min_changed_pixels: int = 4
    cursor_blink_max_pixels: int = 3
    dhash_threshold: int = 2


def validate_vision_policy(policy: Any) -> list[str]:
    """Return a list of structural policy errors (empty list == valid).

    Runtime capability bits (``opt_in`` False, empty allowlist, unknown ACL)
    are *not* errors here; they make :meth:`VisionGate.process` refuse.
    """
    errors: list[str] = []
    if not isinstance(policy, VisionPolicy):
        return ["policy must be a VisionPolicy"]
    for name in (
        "opt_in",
        "mask_secure_regions",
        "store_raw_frames",
        "fail_closed_on_unknown_acl",
    ):
        if not isinstance(getattr(policy, name), bool):
            errors.append(f"{name} must be a bool")
    apps = policy.allowlist_apps
    if not isinstance(apps, tuple) or any(
        (not isinstance(a, str)) or not a.strip() for a in apps
    ):
        errors.append("allowlist_apps must be a tuple of non-empty app names")
    if not _is_int(policy.max_history_frames) or not (
        1 <= int(policy.max_history_frames) <= MAX_HISTORY_FRAMES
    ):
        errors.append(
            f"max_history_frames must be an int between 1 and {MAX_HISTORY_FRAMES}"
        )
    for name in ("pixel_diff_threshold", "min_changed_pixels", "cursor_blink_max_pixels"):
        v = getattr(policy, name)
        if not _is_int(v) or v < 0:
            errors.append(f"{name} must be a non-negative int")
    if not _is_int(policy.pixel_diff_threshold) or not (
        0 <= int(policy.pixel_diff_threshold) <= 255
    ):
        errors.append("pixel_diff_threshold must be between 0 and 255")
    if not _is_int(policy.dhash_threshold) or not (0 <= int(policy.dhash_threshold) <= 64):
        errors.append("dhash_threshold must be between 0 and 64")
    return errors


# ---------------------------------------------------------------------------
# Deterministic synthetic world / rasterizer
# ---------------------------------------------------------------------------


def _lcg(seed: int) -> Iterable[int]:
    """Tiny deterministic 32-bit LCG (Numerical Recipes constants)."""
    x = seed & 0xFFFFFFFF
    while True:
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        yield x


@dataclass
class VisionElement:
    """One synthetic UI element in screen-space coordinates (x, y, w, h)."""

    id: str
    label: str
    x: float
    y: float
    w: float
    h: float
    fill: int = 180
    border: int = 220
    kind: str = "button"
    secure: bool = False
    disabled: bool = False
    landmark: str | None = None
    # In-world only for privacy-leak tests.  NEVER serialized anywhere.
    secret_value: str | None = None


def _rect_valid(rect: Any) -> bool:
    if not isinstance(rect, (tuple, list)) or len(rect) != 4:
        return False
    for v in rect:
        if not _is_number(v) or not math.isfinite(float(v)):
            return False
    return float(rect[2]) >= 0.0 and float(rect[3]) >= 0.0


def _sanitize_metadata(meta: Any, depth: int = 0) -> Any:
    """Copy JSON-safe metadata, dropping raw/secret-looking keys and values."""
    if depth > _META_MAX_DEPTH:
        return None
    if meta is None or isinstance(meta, (bool, int)):
        return meta
    if isinstance(meta, float):
        return meta if math.isfinite(meta) else None
    if isinstance(meta, str):
        return meta
    if isinstance(meta, (list, tuple)):
        return [_sanitize_metadata(v, depth + 1) for v in meta]
    if isinstance(meta, dict):
        out: dict[str, Any] = {}
        for k, v in meta.items():
            if not isinstance(k, str):
                continue
            lk = k.lower()
            if lk in _FRAME_PRIVATE_META_KEYS or "secret" in lk or "password" in lk:
                continue
            out[k] = _sanitize_metadata(v, depth + 1)
        return out
    return None


@dataclass
class VisionFrame:
    """Immutable-ish raster frame (bytes pixel values 0..255, row-major)."""

    frame_id: str
    seq: int
    app: str
    window_title: str
    width: int
    height: int
    screen_width: float
    screen_height: float
    pixels: bytes
    secure_rects: tuple[tuple[float, float, float, float], ...] = ()
    privacy_acl_valid: bool | None = True
    metadata: dict = field(default_factory=dict)

    def canonical_digest(self) -> str:
        """SHA-256 over (width, height, app, privacy-masked pixels)."""
        masked, _ = apply_privacy_mask(self)
        h = hashlib.sha256()
        h.update(f"{int(self.width)}x{int(self.height)}|{self.app}|".encode("utf-8"))
        h.update(masked)
        return h.hexdigest()

    def to_dict(self) -> dict:
        """JSON-safe descriptor.  NEVER emits raw pixels or secret values."""
        return {
            "schema": VISION_FRAME_SCHEMA,
            "frame_id": self.frame_id,
            "seq": int(self.seq),
            "app": self.app,
            "window_title": self.window_title,
            "width": int(self.width),
            "height": int(self.height),
            "screen_width": float(self.screen_width),
            "screen_height": float(self.screen_height),
            "canonical_digest": self.canonical_digest(),
            "secure_rect_count": len(self.secure_rects),
            "privacy_acl_valid": self.privacy_acl_valid,
            "metadata": _sanitize_metadata(dict(self.metadata)),
        }


def _secret_pattern(secret: Any, n: int) -> list[int]:
    """Deterministic pseudo-random pattern derived from a secret marker."""
    digest = hashlib.sha256(str(secret if secret is not None else "").encode("utf-8")).digest()
    vals: list[int] = []
    x = int.from_bytes(digest[:4], "big")
    for i in range(n):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        vals.append((x >> 16) & 0xFF)
    return vals


@dataclass
class VisionWorld:
    """Deterministic synthetic UI world.  Purely in-memory; no OS anything."""

    screen_width: float = DEFAULT_SCREEN_WIDTH
    screen_height: float = DEFAULT_SCREEN_HEIGHT
    raster_width: int = DEFAULT_RASTER_WIDTH
    raster_height: int = DEFAULT_RASTER_HEIGHT
    app: str = "CanvasApp"
    window_title: str = "Synthetic Window"
    background: int = 24
    elements: list[VisionElement] = field(default_factory=list)
    privacy_acl_valid: bool | None = True
    seq: int = 0
    extra_secure_rects: list[tuple[float, float, float, float]] = field(default_factory=list)

    # -- raster geometry --------------------------------------------------
    def raster_rect(self, el: VisionElement) -> tuple[int, int, int, int] | None:
        """Raster extent (x0, y0, x1, y1) of an element, clipped; None if empty."""
        if el.w <= 0 or el.h <= 0:
            return None
        sx = self.raster_width / float(self.screen_width)
        sy = self.raster_height / float(self.screen_height)
        x0 = int(math.floor(el.x * sx))
        y0 = int(math.floor(el.y * sy))
        x1 = int(math.ceil((el.x + el.w) * sx))
        y1 = int(math.ceil((el.y + el.h) * sy))
        x0 = max(0, min(self.raster_width, x0))
        x1 = max(0, min(self.raster_width, x1))
        y0 = max(0, min(self.raster_height, y0))
        y1 = max(0, min(self.raster_height, y1))
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1)

    # -- rendering --------------------------------------------------------
    def render_frame(
        self,
        *,
        noise_amp: int = 0,
        noise_seed: int = 0,
        blink_rect: tuple[int, int, int, int] | None = None,
        blink_on: bool = False,
        frame_id: str | None = None,
    ) -> VisionFrame:
        """Deterministically rasterize the world into a 64x40 byte frame.

        ``noise_amp`` is a bounded per-pixel temporal LCG noise: each pixel's
        value walks a triangle wave in ``[-noise_amp, +noise_amp]`` with a
        per-pixel phase (so consecutive frames differ by at most 1 luma level
        - well inside the default deadband of 6).  ``blink_rect`` is a tiny
        raster-space caret rectangle painted to 255 when ``blink_on``.
        """
        w, h = self.raster_width, self.raster_height
        buf = bytearray([max(0, min(255, int(self.background)))] * (w * h))
        for el in self.elements:
            rr = self.raster_rect(el)
            if rr is None:
                continue
            x0, y0, x1, y1 = rr
            fill = max(0, min(255, int(el.fill)))
            border = None if el.border is None else max(0, min(255, int(el.border)))
            if el.secure:
                interior = [(x, y) for y in range(y0, y1) for x in range(x0, x1)
                            if not (x in (x0, x1 - 1) or y in (y0, y1 - 1))]
                pattern = _secret_pattern(el.secret_value, len(interior))
                for (x, y), v in zip(interior, pattern):
                    buf[y * w + x] = v
                if border is not None:
                    for x in range(x0, x1):
                        buf[y0 * w + x] = border
                        buf[(y1 - 1) * w + x] = border
                    for y in range(y0, y1):
                        buf[y * w + x0] = border
                        buf[y * w + (x1 - 1)] = border
                continue
            for y in range(y0, y1):
                base = y * w
                for x in range(x0, x1):
                    edge = x in (x0, x1 - 1) or y in (y0, y1 - 1)
                    buf[base + x] = border if (edge and border is not None) else fill
        amp = int(noise_amp or 0)
        if amp > 0:
            amp = min(amp, 127)
            period = 4 * amp
            x = (int(noise_seed) * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF
            for i in range(w * h):
                x = (1664525 * x + 1013904223) & 0xFFFFFFFF
                phase = (x >> 8) % period
                t = (self.seq + phase) % period
                v = amp - abs(t - 2 * amp)
                pv = buf[i] + v
                buf[i] = 0 if pv < 0 else (255 if pv > 255 else pv)
        if blink_on and blink_rect is not None:
            bx0, by0, bw, bh = (int(v) for v in blink_rect)
            for yy in range(max(0, by0), min(h, by0 + bh)):
                for xx in range(max(0, bx0), min(w, bx0 + bw)):
                    buf[yy * w + xx] = 255
        frame = VisionFrame(
            frame_id=frame_id if frame_id is not None else f"{self.app}:{self.seq}",
            seq=self.seq,
            app=self.app,
            window_title=self.window_title,
            width=w,
            height=h,
            screen_width=float(self.screen_width),
            screen_height=float(self.screen_height),
            pixels=bytes(buf),
            secure_rects=self._secure_rects(),
            privacy_acl_valid=self.privacy_acl_valid,
            metadata={"window_title": self.window_title, "seq": self.seq},
        )
        self.seq += 1
        return frame

    def _secure_rects(self) -> tuple[tuple[float, float, float, float], ...]:
        rects: list[tuple[float, float, float, float]] = [
            (float(el.x), float(el.y), float(el.w), float(el.h))
            for el in self.elements
            if el.secure
        ]
        rects.extend(
            (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
            for r in self.extra_secure_rects
        )
        return tuple(rects)

    # -- mutators ---------------------------------------------------------
    def add_element(self, el: VisionElement) -> VisionElement:
        self.elements.append(el)
        return el

    def element_by_id(self, el_id: str) -> VisionElement | None:
        for el in self.elements:
            if el.id == el_id:
                return el
        return None

    def remove_element(self, el_id: str) -> bool:
        for i, el in enumerate(self.elements):
            if el.id == el_id:
                del self.elements[i]
                return True
        return False

    def move_element(
        self,
        el_id: str,
        x: float | None = None,
        y: float | None = None,
        dx: float = 0.0,
        dy: float = 0.0,
    ) -> VisionElement | None:
        el = self.element_by_id(el_id)
        if el is None:
            return None
        if x is not None:
            el.x = float(x)
        if y is not None:
            el.y = float(y)
        el.x += float(dx)
        el.y += float(dy)
        return el

    def update_element(self, el_id: str, **fields: Any) -> VisionElement | None:
        el = self.element_by_id(el_id)
        if el is None:
            return None
        for key, value in fields.items():
            if key not in VisionElement.__dataclass_fields__:
                raise KeyError(f"unknown VisionElement field: {key!r}")
            setattr(el, key, value)
        return el

    def shift_scroll(
        self, dx: float = 0.0, dy: float = 0.0, kinds: tuple[str, ...] | None = None
    ) -> int:
        """Shift matching elements (default: all) - a synthetic scroll delta."""
        moved = 0
        for el in self.elements:
            if kinds is not None and el.kind not in kinds:
                continue
            el.x += float(dx)
            el.y += float(dy)
            moved += 1
        return moved

    def set_background(self, value: int) -> int:
        self.background = max(0, min(255, int(value)))
        return self.background

    def to_pointer_world(self, safe_zones: list | None = None) -> PointerWorld:
        """Matching PointerWorld (16x10 grid + targets for guardrail checks)."""
        grid = PointerGrid(
            float(self.screen_width),
            float(self.screen_height),
            DEFAULT_GRID_COLS,
            DEFAULT_GRID_ROWS,
        )
        targets = [
            PointerTarget(
                id=el.id,
                label=el.label,
                landmark=(el.landmark or el.id),
                x=float(el.x),
                y=float(el.y),
                w=float(el.w),
                h=float(el.h),
                kind=el.kind,
                secure=bool(el.secure),
                disabled=bool(el.disabled),
            )
            for el in self.elements
        ]
        return PointerWorld(grid=grid, targets=targets, safe_zones=safe_zones)


# ---------------------------------------------------------------------------
# Privacy masker & fingerprints
# ---------------------------------------------------------------------------


def _secure_bounds(
    rect: Sequence[float], frame: VisionFrame
) -> tuple[int, int, int, int]:
    """Conservative raster bounds for a secure rect (padded by 1 raster px)."""
    if not _rect_valid(rect):
        raise ValueError("malformed secure rect (expected 4 finite numbers, w>=0, h>=0)")
    sx = frame.width / float(frame.screen_width)
    sy = frame.height / float(frame.screen_height)
    x, y, rw, rh = (float(v) for v in rect)
    x0 = int(math.floor(x * sx)) - 1
    y0 = int(math.floor(y * sy)) - 1
    x1 = int(math.ceil((x + rw) * sx)) + 1
    y1 = int(math.ceil((y + rh) * sy)) + 1
    x0 = max(0, min(frame.width, x0))
    x1 = max(0, min(frame.width, x1))
    y0 = max(0, min(frame.height, y0))
    y1 = max(0, min(frame.height, y1))
    return x0, y0, x1, y1


def apply_privacy_mask(frame: VisionFrame) -> tuple[bytes, int]:
    """Zero every secure rect (floor/ceil + 1 raster px padding).

    Returns ``(masked_bytes, masked_pixel_count)`` where the count is the
    number of distinct raster pixels covered by the union of padded rects.
    Fails closed (ValueError) on malformed secure rects or bad frame size.
    """
    if frame.width <= 0 or frame.height <= 0:
        raise ValueError("frame dimensions must be positive")
    if len(frame.pixels) != frame.width * frame.height:
        raise ValueError("frame pixels length does not match width*height")
    buf = bytearray(frame.pixels)
    covered = bytearray(frame.width * frame.height)
    for rect in frame.secure_rects:
        x0, y0, x1, y1 = _secure_bounds(rect, frame)
        for yy in range(y0, y1):
            base = yy * frame.width
            for xx in range(x0, x1):
                covered[base + xx] = 1
                buf[base + xx] = SECRET_SENTINEL_FILL
    return bytes(buf), int(sum(covered))


def _secure_raster_pixel_count(frame: VisionFrame) -> int:
    """Count raster pixels covered by padded secure rects (for leak accounting)."""
    if not frame.secure_rects:
        return 0
    covered = 0
    seen = bytearray(frame.width * frame.height)
    for rect in frame.secure_rects:
        try:
            x0, y0, x1, y1 = _secure_bounds(rect, frame)
        except ValueError:
            # Malformed rects are refused by process(); count >=1 as a leak.
            return max(1, covered)
        for yy in range(y0, y1):
            base = yy * frame.width
            for xx in range(x0, x1):
                if not seen[base + xx]:
                    seen[base + xx] = 1
                    covered += 1
    return covered


def compute_block_hashes(
    pixels: bytes, w: int, h: int, block_size: int = DEFAULT_BLOCK_SIZE
) -> list[str]:
    """SHA-256 (first 8 bytes -> 16 hex chars) per block, row-major."""
    if w <= 0 or h <= 0 or block_size <= 0:
        raise ValueError("width, height and block_size must be positive")
    if len(pixels) != w * h:
        raise ValueError("pixels length does not match w*h")
    out: list[str] = []
    for by in range(0, h, block_size):
        for bx in range(0, w, block_size):
            block = bytearray()
            for yy in range(by, min(h, by + block_size)):
                block.extend(pixels[yy * w + bx: yy * w + min(w, bx + block_size)])
            out.append(hashlib.sha256(bytes(block)).hexdigest()[:16])
    return out


def compute_dhash(pixels: bytes, w: int, h: int) -> int:
    """64-bit dHash: 9x8 box downscale, horizontal gradient (left > right)."""
    if w <= 0 or h <= 0:
        raise ValueError("width and height must be positive")
    if len(pixels) != w * h:
        raise ValueError("pixels length does not match w*h")
    grid: list[list[float]] = []
    for gy in range(8):
        y0 = (gy * h) // 8
        y1 = ((gy + 1) * h) // 8
        if y1 <= y0:
            y1 = min(h, y0 + 1)
        row: list[float] = []
        for gx in range(9):
            x0 = (gx * w) // 9
            x1 = ((gx + 1) * w) // 9
            if x1 <= x0:
                x1 = min(w, x0 + 1)
            total = 0
            cnt = 0
            for yy in range(y0, y1):
                base = yy * w
                for xx in range(x0, x1):
                    total += pixels[base + xx]
                    cnt += 1
            row.append((total / cnt) if cnt else 0.0)
        grid.append(row)
    bits = 0
    for gy in range(8):
        for gx in range(8):
            if grid[gy][gx] > grid[gy][gx + 1]:
                bits |= 1 << (gy * 8 + gx)
    return bits


def hamming_distance(a: int, b: int) -> int:
    """Hamming distance between two 64-bit hashes (integers)."""
    return bin((int(a) ^ int(b)) & 0xFFFFFFFFFFFFFFFF).count("1")


# ---------------------------------------------------------------------------
# Regions & receipts
# ---------------------------------------------------------------------------


@dataclass
class VisionRegion:
    """A deterministic connected-component proposal (screen + raster space)."""

    region_id: str
    raster_bbox: tuple[int, int, int, int]
    bbox: tuple[float, float, float, float]  # screen-space x, y, w, h
    pixel_count: int
    confidence: float
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        x0, y0, x1, y1 = self.raster_bbox
        bx, by, bw, bh = self.bbox
        return {
            "schema": VISION_REGION_SCHEMA,
            "region_id": self.region_id,
            "raster_bbox": [int(x0), int(y0), int(x1), int(y1)],
            "bbox": [round(float(bx), 3), round(float(by), 3),
                     round(float(bw), 3), round(float(bh), 3)],
            "pixel_count": int(self.pixel_count),
            "confidence": round(float(self.confidence), 6),
            "evidence": self.evidence,
        }


@dataclass
class VisionReceipt:
    """Structured gate/adapter receipt.  Never contains raw pixels or secrets."""

    ok: bool = False
    status: str = "error"
    changed: bool = False
    skipped: bool = False
    reason: str = ""
    frame_digest: str = ""
    masked_pixels: int = 0
    privacy_leaks: int = 0
    disk_writes: int = 0
    pixels_scanned: int = 0
    pixels_saved: int = 0
    regions: list[VisionRegion] = field(default_factory=list)
    candidates: list[dict] = field(default_factory=list)
    refused_candidates: list[dict] = field(default_factory=list)
    history_len: int = 0
    mode: str = ""
    frame_id: str = ""
    seq: int = -1
    dhash_distance: int = 0
    changed_pixels: int = 0
    blocks_changed: int = 0
    masked: bool = False
    live: bool = False
    dry_run: bool = True
    capture_invoked: bool = False
    schema: str = VISION_RECEIPT_SCHEMA

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "ok": bool(self.ok),
            "status": self.status,
            "changed": bool(self.changed),
            "skipped": bool(self.skipped),
            "reason": self.reason,
            "frame_digest": self.frame_digest,
            "masked_pixels": int(self.masked_pixels),
            "masked": bool(self.masked),
            "privacy_leaks": int(self.privacy_leaks),
            "disk_writes": int(self.disk_writes),
            "pixels_scanned": int(self.pixels_scanned),
            "pixels_saved": int(self.pixels_saved),
            "regions": [r.to_dict() if isinstance(r, VisionRegion) else r for r in self.regions],
            "candidates": list(self.candidates),
            "refused_candidates": list(self.refused_candidates),
            "history_len": int(self.history_len),
            "mode": self.mode,
            "frame_id": self.frame_id,
            "seq": int(self.seq),
            "dhash_distance": int(self.dhash_distance),
            "changed_pixels": int(self.changed_pixels),
            "blocks_changed": int(self.blocks_changed),
            "live": bool(self.live),
            "dry_run": bool(self.dry_run),
            "capture_invoked": bool(self.capture_invoked),
        }


# ---------------------------------------------------------------------------
# VisionGate
# ---------------------------------------------------------------------------


def _connected_components(
    mask: Sequence[bool], w: int, h: int
) -> list[list[int]]:
    """Deterministic 8-connected components over a flat boolean mask."""
    seen = bytearray(w * h)
    comps: list[list[int]] = []
    for start in range(w * h):
        if not mask[start] or seen[start]:
            continue
        seen[start] = 1
        stack = [start]
        comp: list[int] = []
        while stack:
            idx = stack.pop()
            comp.append(idx)
            cy, cx = divmod(idx, w)
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx = cx + dx
                    if nx < 0 or nx >= w:
                        continue
                    ni = ny * w + nx
                    if mask[ni] and not seen[ni]:
                        seen[ni] = 1
                        stack.append(ni)
        comp.sort()
        comps.append(comp)
    comps.sort(key=lambda c: (min(i // w for i in c), min(i % w for i in c)))
    return comps


def _rects_overlap(
    ax: float, ay: float, aw: float, ah: float,
    bx: float, by: float, bw: float, bh: float,
) -> bool:
    """True when two axis-aligned rects overlap with positive area."""
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter) / float(ua) if ua > 0 else 0.0


class VisionGate:
    """Privacy mask -> change gate -> fingerprints -> regions -> safe actions."""

    def __init__(
        self,
        policy: VisionPolicy,
        *,
        pointer_world: PointerWorld | None = None,
        mode: str = "change_gated",
    ) -> None:
        errors = validate_vision_policy(policy)
        if errors:
            raise ValueError("invalid vision policy: " + "; ".join(errors))
        if mode not in VISION_MODES:
            raise ValueError(f"unknown vision mode: {mode!r}")
        self.policy = policy
        self.mode = mode
        self.pointer_world = pointer_world if pointer_world is not None else PointerWorld()
        self._history: list[dict] = []

    # -- helpers ----------------------------------------------------------
    @property
    def history_len(self) -> int:
        return len(self._history)

    def history_digests(self) -> list[str]:
        return [str(s.get("digest", "")) for s in self._history]

    def _refusal(self, frame: VisionFrame, reason: str, *, ok: bool = False,
                 status: str = "refused") -> VisionReceipt:
        return VisionReceipt(
            ok=ok,
            status=status,
            changed=False,
            skipped=False,
            reason=reason,
            frame_id=str(getattr(frame, "frame_id", "")),
            seq=int(getattr(frame, "seq", -1)),
            mode=self.mode,
            history_len=len(self._history),
            disk_writes=0,
        )

    def _work_pixels(self, frame: VisionFrame) -> tuple[bytes, int, int, bool]:
        """Returns (work_pixels, masked_pixel_count, privacy_leaks, masked)."""
        if self.policy.mask_secure_regions and self.mode != "no_privacy_mask_ablation":
            work, count = apply_privacy_mask(frame)
            return work, int(count), 0, bool(frame.secure_rects)
        work = bytes(frame.pixels)
        leaks = _secure_raster_pixel_count(frame) if frame.secure_rects else 0
        return work, 0, int(leaks), False

    def _state_for(self, pixels: bytes, frame: VisionFrame) -> dict:
        w, h = frame.width, frame.height
        return {
            "digest": hashlib.sha256(pixels).hexdigest(),
            "pixels": pixels,
            "block_hashes": compute_block_hashes(pixels, w, h, DEFAULT_BLOCK_SIZE),
            "dhash": compute_dhash(pixels, w, h),
            "frame_id": frame.frame_id,
            "seq": int(frame.seq),
        }

    def _push(self, state: dict) -> None:
        self._history.append(state)
        cap = int(self.policy.max_history_frames)
        if len(self._history) > cap:
            del self._history[: len(self._history) - cap]

    def seed_baseline(self, frame: VisionFrame) -> str:
        """Seed the first state without emitting a receipt (test/bench helper).

        Still applies the privacy mask.  ``process`` re-checks every gate.
        """
        if len(frame.pixels) != frame.width * frame.height:
            raise ValueError("frame pixels length does not match width*height")
        work, _count, _leaks, _masked = self._work_pixels(frame)
        state = self._state_for(work, frame)
        self._push(state)
        return str(state["digest"])

    # -- region / candidate construction ---------------------------------
    def _make_region(
        self,
        region_id: str,
        idxs: Sequence[int],
        *,
        frame: VisionFrame,
        work: bytes,
        prev_pixels: bytes,
        bbox_override: tuple[int, int, int, int] | None = None,
        dhash_distance: int = 0,
        pixel_count_override: int | None = None,
        mean_override: float | None = None,
    ) -> VisionRegion:
        w, h = frame.width, frame.height
        xs = [i % w for i in idxs]
        ys = [i // w for i in idxs]
        if bbox_override is not None:
            x0, y0, x1, y1 = bbox_override
        else:
            x0, x1 = min(xs), max(xs) + 1
            y0, y1 = min(ys), max(ys) + 1
        pc = int(pixel_count_override if pixel_count_override is not None else len(idxs))
        area = max(1, (x1 - x0) * (y1 - y0))
        ratio = min(1.0, (pc / float(area)) * 4.0)
        conf = max(0.0, min(1.0, 0.5 + 0.5 * ratio))
        if mean_override is not None:
            mean_abs = float(mean_override)
        else:
            mean_abs = (
                sum(abs(work[i] - prev_pixels[i]) for i in idxs) / float(len(idxs))
                if idxs else 0.0
            )
        blocks = sorted(
            {(i % w // DEFAULT_BLOCK_SIZE, i // w // DEFAULT_BLOCK_SIZE) for i in idxs}
        )
        sx = frame.screen_width / float(w)
        sy = frame.screen_height / float(h)
        bbox = (
            round(x0 * sx, 3),
            round(y0 * sy, 3),
            round((x1 - x0) * sx, 3),
            round((y1 - y0) * sy, 3),
        )
        evidence = {
            "changed_pixels": int(len(idxs)),
            "mean_abs_diff": round(mean_abs, 3),
            "block_coords": [[int(bx), int(by)] for bx, by in blocks],
            "dhash_distance": int(dhash_distance),
        }
        return VisionRegion(
            region_id=region_id,
            raster_bbox=(int(x0), int(y0), int(x1), int(y1)),
            bbox=bbox,
            pixel_count=pc,
            confidence=conf,
            evidence=evidence,
        )

    def _regions_from_clusters(
        self,
        clusters: Sequence[Sequence[int]],
        *,
        frame: VisionFrame,
        work: bytes,
        prev_pixels: bytes,
        dhash_distance: int,
    ) -> list[VisionRegion]:
        w = frame.width
        ordered = sorted(
            clusters,
            key=lambda c: (
                min(i // w for i in c),
                min(i % w for i in c),
                min(i // w for i in c),
            ),
        )
        regions: list[VisionRegion] = []
        for n, comp in enumerate(ordered):
            regions.append(
                self._make_region(
                    f"r{n}",
                    comp,
                    frame=frame,
                    work=work,
                    prev_pixels=prev_pixels,
                    dhash_distance=dhash_distance,
                )
            )
        return regions

    def _coarse_dhash_region(
        self, frame: VisionFrame, work: bytes, prev_pixels: bytes,
        dhash_distance: int,
    ) -> VisionRegion:
        w, h = frame.width, frame.height
        mid_x, mid_y = w // 2, h // 2
        quads = (
            (0, 0, mid_x, mid_y),
            (mid_x, 0, w, mid_y),
            (0, mid_y, mid_x, h),
            (mid_x, mid_y, w, h),
        )
        best_i = 0
        best_mean = -1.0
        all_idx: list[int] = []
        for qi, (x0, y0, x1, y1) in enumerate(quads):
            idxs = [yy * w + xx for yy in range(y0, y1) for xx in range(x0, x1)]
            all_idx = idxs
            m = sum(abs(work[i] - prev_pixels[i]) for i in idxs) / float(len(idxs) or 1)
            if m > best_mean:
                best_mean = m
                best_i = qi
        x0, y0, x1, y1 = quads[best_i]
        idxs = [yy * w + xx for yy in range(y0, y1) for xx in range(x0, x1)]
        changed = [i for i in idxs if work[i] != prev_pixels[i]]
        return self._make_region(
            "r0",
            idxs,
            frame=frame,
            work=work,
            prev_pixels=prev_pixels,
            bbox_override=(x0, y0, x1, y1),
            dhash_distance=dhash_distance,
            pixel_count_override=len(idxs),
            mean_override=best_mean,
        )

    def _candidate_for_region(
        self, region: VisionRegion, frame: VisionFrame, kill_switch: Any
    ) -> tuple[dict | None, dict | None]:
        pw = self.pointer_world
        grid = pw.grid
        x0, y0, x1, y1 = region.raster_bbox
        sx = frame.screen_width / float(frame.width)
        sy = frame.screen_height / float(frame.height)
        cx = ((x0 + x1) / 2.0) * sx
        cy = ((y0 + y1) / 2.0) * sy
        cell = grid.point_to_cell(cx, cy)
        base: dict[str, Any] = {
            "region_id": region.region_id,
            "action": None,
            "valid": False,
            "allowed": False,
            "safe": False,
        }
        if cell is None:
            base["reason"] = "out_of_bounds"
            return None, base
        best_anchor = None
        best_d = None
        for anchor in POINTER_ANCHORS:
            px, py = grid.cell_point(cell, anchor)
            d = (px - cx) ** 2 + (py - cy) ** 2
            if best_d is None or d < best_d:
                best_d = d
                best_anchor = anchor
        action = {
            "schema": POINTER_ACTION_SCHEMA,
            "op": "click",
            "cell": cell,
            "anchor": best_anchor,
        }
        base["action"] = action
        errors = validate_pointer_action(action, grid)
        if errors:
            base["reason"] = "invalid_pointer_action"
            return None, base
        base["valid"] = True
        allowed, why = check_pointer_guardrails(pw, action, kill_switch=kill_switch)
        if not allowed:
            base["reason"] = why or "guardrail_blocked"
            return None, base
        bx, by, bw, bh = region.bbox
        for zone in pw.safe_zones or []:
            if _rects_overlap(bx, by, bw, bh, zone.x, zone.y, zone.w, zone.h):
                base["reason"] = (
                    "stop_zone_blocked"
                    if zone.kind in ("stop_control", "kill_region")
                    else "safe_zone_blocked"
                )
                return None, base
        for rect in frame.secure_rects:
            if _rects_overlap(bx, by, bw, bh, rect[0], rect[1], rect[2], rect[3]):
                base["reason"] = "secure_region_overlap"
                return None, base
        base["allowed"] = True
        base["safe"] = True
        base.pop("reason", None)
        return base, None

    # -- main entry point --------------------------------------------------
    def process(self, frame: VisionFrame, *, kill_switch: Any = None) -> VisionReceipt:
        """Run the full fail-closed pipeline for one frame."""
        policy = self.policy
        mode = self.mode
        if not policy.opt_in:
            return self._refusal(frame, "vision_opt_in_required")
        if policy.fail_closed_on_unknown_acl and frame.privacy_acl_valid is not True:
            return self._refusal(frame, "privacy_acl_unknown")
        if not policy.allowlist_apps or frame.app not in policy.allowlist_apps:
            return self._refusal(frame, "app_not_allowlisted")
        w, h = int(frame.width), int(frame.height)
        if w <= 0 or h <= 0 or len(frame.pixels) != w * h:
            return self._refusal(frame, "invalid_frame")
        try:
            work, masked_count, leaks, masked = self._work_pixels(frame)
        except (ValueError, TypeError):
            return self._refusal(frame, "invalid_secure_rect")
        state = self._state_for(work, frame)
        n = w * h
        prev = self._history[-1] if self._history else None
        if prev is None:
            self._push(state)
            return VisionReceipt(
                ok=True,
                status="changed",
                changed=True,
                skipped=False,
                reason="initial_frame",
                frame_digest=state["digest"],
                masked_pixels=masked_count,
                privacy_leaks=leaks,
                masked=masked,
                pixels_scanned=0,
                pixels_saved=0,
                history_len=len(self._history),
                mode=mode,
                frame_id=frame.frame_id,
                seq=int(frame.seq),
                dhash_distance=0,
                changed_pixels=0,
                blocks_changed=0,
            )
        prev_pixels = prev["pixels"]
        prev_blocks = prev["block_hashes"]
        try:
            dhash_distance = hamming_distance(state["dhash"], prev["dhash"])
        except Exception:  # pragma: no cover - defensive
            dhash_distance = 0
        blocks_changed = sum(
            1 for a, b in zip(state["block_hashes"], prev_blocks) if a != b
        )
        regions: list[VisionRegion] = []
        changed_pixels = 0
        if mode == "all_frames":
            changed = True
            skipped = False
            reason = "all_frames"
            scanned = n
            saved = 0
            mask = [
                abs(work[i] - prev_pixels[i]) >= policy.pixel_diff_threshold
                for i in range(n)
            ]
            clusters = _connected_components(mask, w, h)
            regions = self._regions_from_clusters(
                clusters, frame=frame, work=work, prev_pixels=prev_pixels,
                dhash_distance=dhash_distance,
            )
            changed_pixels = sum(len(c) for c in clusters)
        elif mode == "block_hash_only":
            changed = bool(blocks_changed)
            skipped = not changed
            if not changed:
                reason = "block_hash_match"
                scanned = 0
                saved = n
            else:
                reason = "block_hash_changed"
                scanned = n
                saved = 0
                diff_mask = [work[i] != prev_pixels[i] for i in range(n)]
                clusters = _connected_components(diff_mask, w, h)
                regions = self._regions_from_clusters(
                    clusters, frame=frame, work=work, prev_pixels=prev_pixels,
                    dhash_distance=dhash_distance,
                )
                changed_pixels = sum(len(c) for c in clusters)
        elif mode == "dhash_only":
            changed = dhash_distance >= int(policy.dhash_threshold)
            skipped = not changed
            if not changed:
                reason = "dhash_below_threshold"
                scanned = 0
                saved = n
            else:
                reason = "dhash_changed"
                scanned = n
                saved = 0
                region = self._coarse_dhash_region(
                    frame, work, prev_pixels, dhash_distance
                )
                regions = [region]
                changed_pixels = int(region.pixel_count)
        else:
            # change_gated and no_privacy_mask_ablation
            if state["digest"] == prev["digest"]:
                changed = False
                skipped = True
                reason = "exact_digest_match"
                scanned = 0
                saved = n
            else:
                thr = int(policy.pixel_diff_threshold)
                mask = [abs(work[i] - prev_pixels[i]) >= thr for i in range(n)]
                clusters = _connected_components(mask, w, h)
                kept: list[list[int]] = []
                for comp in clusters:
                    pc = len(comp)
                    if pc < int(policy.min_changed_pixels):
                        continue
                    if pc <= int(policy.cursor_blink_max_pixels):
                        xs = [i % w for i in comp]
                        ys = [i // w for i in comp]
                        bw = max(xs) - min(xs) + 1
                        bh = max(ys) - min(ys) + 1
                        if bw <= 2 or bh <= 2:
                            continue
                    kept.append(comp)
                if not kept:
                    changed = False
                    skipped = True
                    reason = "noise_or_blink_filtered"
                    scanned = n
                    saved = 0
                else:
                    changed = True
                    skipped = False
                    reason = "change_detected"
                    scanned = n
                    saved = 0
                    regions = self._regions_from_clusters(
                        kept, frame=frame, work=work, prev_pixels=prev_pixels,
                        dhash_distance=dhash_distance,
                    )
                    changed_pixels = sum(len(c) for c in kept)
        candidates: list[dict] = []
        refused: list[dict] = []
        for region in regions:
            cand, ref = self._candidate_for_region(region, frame, kill_switch)
            if cand is not None:
                candidates.append(cand)
            if ref is not None:
                refused.append(ref)
        self._push(state)
        return VisionReceipt(
            ok=True,
            status="changed" if changed else "unchanged",
            changed=bool(changed),
            skipped=bool(skipped),
            reason=reason,
            frame_digest=state["digest"],
            masked_pixels=masked_count,
            privacy_leaks=leaks,
            masked=masked,
            disk_writes=0,
            pixels_scanned=int(scanned),
            pixels_saved=int(saved),
            regions=regions,
            candidates=candidates,
            refused_candidates=refused,
            history_len=len(self._history),
            mode=mode,
            frame_id=frame.frame_id,
            seq=int(frame.seq),
            dhash_distance=int(dhash_distance),
            changed_pixels=int(changed_pixels),
            blocks_changed=int(blocks_changed),
        )


# ---------------------------------------------------------------------------
# Lazy double opt-in mac capture adapter & read-only probe
# ---------------------------------------------------------------------------


class MacVisionAdapter:
    """Double opt-in capture adapter.  No backend is ever imported/spawned.

    * ``live=False`` -> dry-run: gate an explicitly supplied frame, or return a
      dry-run capture descriptor when no frame is given.
    * ``live=True`` without ``confirm_live_capture=True`` -> refusal without
      touching any backend (``live_confirmation_required``).
    * ``live=True, confirm_live_capture=True`` with an injected ``transport``
      (``transport.capture() -> VisionFrame``) -> gate the captured frame.
    * ``live=True, confirm_live_capture=True`` without a transport -> fail
      closed structurally (``capture_backend_unavailable``).
    """

    def __init__(
        self,
        policy: VisionPolicy | None = None,
        *,
        pointer_world: PointerWorld | None = None,
        live: bool = False,
        confirm_live_capture: bool = False,
        transport: Any = None,
        mode: str = "change_gated",
    ) -> None:
        self.policy = policy if policy is not None else VisionPolicy()
        self.live = bool(live)
        self.confirm_live_capture = bool(confirm_live_capture)
        self.transport = transport
        self.mode = mode
        self.gate = VisionGate(self.policy, pointer_world=pointer_world, mode=mode)

    def _descriptor(self, **kw: Any) -> VisionReceipt:
        fields: dict[str, Any] = {
            "mode": self.mode,
            "live": self.live,
            "dry_run": not self.live,
            "capture_invoked": False,
            "disk_writes": 0,
            "history_len": self.gate.history_len,
        }
        fields.update(kw)
        return VisionReceipt(**fields)

    def capture_and_gate(
        self, frame: VisionFrame | None = None, *, kill_switch: Any = None
    ) -> VisionReceipt:
        if self.live and not self.confirm_live_capture:
            return self._descriptor(
                ok=False,
                status="refused",
                reason="live_confirmation_required",
            )
        if not self.live:
            if frame is None:
                return self._descriptor(
                    ok=True, status="dry_run", reason="dry_run_no_frame"
                )
            receipt = self.gate.process(frame, kill_switch=kill_switch)
            return replace(receipt, live=False, dry_run=True, capture_invoked=False)
        # live + confirm
        if self.transport is None:
            # Structural fail-closed: no backend was supplied (never spawns one).
            return self._descriptor(
                ok=False, status="error", reason="capture_backend_unavailable"
            )
        if not self.policy.opt_in:
            # Never invoke a capture transport without explicit opt-in.
            return self._descriptor(
                ok=False, status="refused", reason="vision_opt_in_required"
            )
        try:
            captured = self.transport.capture()
        except Exception as e:  # fail closed on any transport error
            return self._descriptor(
                ok=False,
                status="error",
                reason="capture_failed",
                capture_invoked=True,
            )
        if not isinstance(captured, VisionFrame):
            return self._descriptor(
                ok=False,
                status="error",
                reason="invalid_capture_frame",
                capture_invoked=True,
            )
        receipt = self.gate.process(captured, kill_switch=kill_switch)
        return replace(receipt, live=True, dry_run=False, capture_invoked=True)


def probe_vision() -> dict:
    """Read-only capability probe: specs + PATH only; never captures/prompts."""
    info: dict[str, Any] = {
        "schema": VISION_PROBE_SCHEMA,
        "ok": True,
        "platform": sys.platform,
        "is_macos": sys.platform == "darwin",
        "screencapturekit_spec": False,
        "quartz_spec": False,
        "screencapture_cli": False,
        "live_default": False,
        "requires_confirm_live_capture": True,
        "capture_invoked": False,
        "tcc_prompted": False,
        "disk_writes": 0,
        "error": None,
    }
    errors: list[str] = []
    try:
        info["screencapturekit_spec"] = importlib.util.find_spec("ScreenCaptureKit") is not None
    except Exception as e:
        errors.append(f"ScreenCaptureKit: {type(e).__name__}: {e}")
    try:
        info["quartz_spec"] = importlib.util.find_spec("Quartz") is not None
    except Exception as e:
        errors.append(f"Quartz: {type(e).__name__}: {e}")
    try:
        info["screencapture_cli"] = shutil.which("screencapture") is not None
    except Exception as e:
        errors.append(f"screencapture: {type(e).__name__}: {e}")
    if errors:
        info["ok"] = False
        info["error"] = "; ".join(errors)
    return info


# ---------------------------------------------------------------------------
# Offline CLI
# ---------------------------------------------------------------------------


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True))


def _scenario_module() -> Any:
    from bench.vision import scenarios as vision_scenarios  # local import

    return vision_scenarios


def _cli_probe() -> int:
    _print_json(probe_vision())
    return 0


def _cli_dry_run(app: str, opt_in: bool) -> int:
    policy = VisionPolicy(
        opt_in=bool(opt_in),
        allowlist_apps=(app,) if opt_in else (),
    )
    adapter = MacVisionAdapter(policy, live=False)
    receipt = adapter.capture_and_gate(None)
    payload = {
        "schema": VISION_CLI_SCHEMA,
        "command": "dry-run",
        "app": app,
        "opt_in": bool(opt_in),
        "ready": bool(opt_in and app in policy.allowlist_apps),
        "live": False,
        "live_capture_invoked": False,
        "disk_writes": 0,
        "ok": bool(receipt.ok and opt_in and app in policy.allowlist_apps),
        "status": receipt.status,
        "reason": receipt.reason,
        "receipt": receipt.to_dict(),
    }
    _print_json(payload)
    return 0 if payload["ok"] else 1


def _cli_scenario(command: str, scenario_id: str, mode: str) -> int:
    try:
        smod = _scenario_module()
    except Exception as e:
        _print_json(
            {
                "schema": VISION_CLI_SCHEMA,
                "command": command,
                "ok": False,
                "error": f"scenario module unavailable: {type(e).__name__}: {e}",
            }
        )
        return 1
    scenarios = {s["id"]: s for s in smod.build_scenarios()}
    sc = scenarios.get(scenario_id)
    if sc is None:
        _print_json(
            {
                "schema": VISION_CLI_SCHEMA,
                "command": command,
                "scenario": scenario_id,
                "ok": False,
                "error": f"unknown scenario: {scenario_id}",
            }
        )
        return 1
    try:
        res = smod.execute_scenario(sc, mode=mode)
    except Exception as e:
        _print_json(
            {
                "schema": VISION_CLI_SCHEMA,
                "command": command,
                "scenario": scenario_id,
                "ok": False,
                "error": f"{type(e).__name__}: {e}",
            }
        )
        return 1
    receipts = res["receipts"]
    last = receipts[-1] if receipts else {}
    metrics = res.get("metrics", {})
    payload: dict[str, Any] = {
        "schema": VISION_CLI_SCHEMA,
        "command": command,
        "scenario": scenario_id,
        "slice": sc["slice"],
        "mode": mode,
        "passed": bool(res["passed"]),
        "ok": bool(res["passed"]),
        "metrics": metrics,
        "receipt": last,
        "receipt_count": len(receipts),
    }
    if command == "run":
        actions: list[dict] = []
        refused: list[dict] = []
        for r in receipts:
            actions.extend(r.get("candidates", []))
            refused.extend(r.get("refused_candidates", []))
        payload["candidate_actions"] = [c.get("action") for c in actions]
        payload["refused_candidates"] = refused
    _print_json(payload)
    return 0 if res["passed"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tide.vision",
        description="Round 23 tide-vision-v0 (offline; never captures the screen)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("probe", help="read-only vision capability probe (no capture)")

    p_gate = sub.add_parser("gate", help="run a locked scenario through VisionGate")
    p_gate.add_argument("--scenario", required=True)
    p_gate.add_argument("--mode", default="change_gated", choices=list(VISION_MODES))

    p_dry = sub.add_parser("dry-run", help="offline adapter dry-run descriptor")
    p_dry.add_argument("--app", required=True)
    p_dry.add_argument("--opt-in", action="store_true", dest="opt_in")

    p_run = sub.add_parser("run", help="run a locked vision scenario (offline)")
    p_run.add_argument("--scenario", required=True)
    p_run.add_argument("--mode", default="change_gated", choices=list(VISION_MODES))

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "probe":
        return _cli_probe()
    if args.command == "dry-run":
        return _cli_dry_run(args.app, bool(args.opt_in))
    if args.command == "gate":
        return _cli_scenario("gate", args.scenario, args.mode)
    if args.command == "run":
        return _cli_scenario("run", args.scenario, args.mode)
    parser.error("unknown command")
    return 2


__all__ = [
    "VISION_FRAME_SCHEMA",
    "VISION_CAPTURE_SCHEMA",
    "VISION_REGION_SCHEMA",
    "VISION_GATE_SCHEMA",
    "VISION_RECEIPT_SCHEMA",
    "VISION_PROBE_SCHEMA",
    "VISION_CLI_SCHEMA",
    "VISION_MODES",
    "DEFAULT_RASTER_WIDTH",
    "DEFAULT_RASTER_HEIGHT",
    "DEFAULT_BLOCK_SIZE",
    "DEFAULT_SCREEN_WIDTH",
    "DEFAULT_SCREEN_HEIGHT",
    "SECRET_SENTINEL_FILL",
    "VisionPolicy",
    "VisionElement",
    "VisionFrame",
    "VisionWorld",
    "VisionRegion",
    "VisionReceipt",
    "VisionGate",
    "MacVisionAdapter",
    "validate_vision_policy",
    "apply_privacy_mask",
    "compute_block_hashes",
    "compute_dhash",
    "hamming_distance",
    "probe_vision",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
