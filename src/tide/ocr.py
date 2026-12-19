"""Tide OCR v0 - deterministic, opt-in, privacy-safe synthetic text reading.

Round 24.  Pure Python stdlib (Python 3.9+), deterministic, offline by default.

This module deliberately lives in its own ``tide.ocr.*`` schema family.  It is
an *opt-in fallback* over the Round 23 synthetic pixel world: it rasterizes a
deterministic 5x7 uppercase bitmap font into a 128x80 raster (11.25 screen px
per raster px on a 1440x900 screen), masks secure regions before any digest /
OCR / history, segments text lines and glyphs by projection, matches 5x7
templates, calibrates confidence, abstains when unsure and only ever *proposes*
``tide.pointer.action.v0`` click candidates that pass the pointer validator,
the authoritative pointer guardrails and explicit safe-zone / secure-rect
bounding-box checks.

Nothing here captures the screen, imports Vision / Quartz / ScreenCaptureKit,
prompts for TCC, moves a cursor or writes files.  ``MacOcrAdapter`` is lazy and
double opt-in (``live=True`` AND ``confirm_live_ocr=True``) and only ever uses
an injected ``transport``; without one it fails closed structurally
(``ocr_backend_unavailable``).  ``probe_ocr`` only inspects module specs.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Sequence

from .pointer import (
    POINTER_ACTION_SCHEMA,
    POINTER_ANCHORS,
    PointerGrid,
    PointerTarget,
    PointerWorld,
    SafeZone,
    check_pointer_guardrails,
    validate_pointer_action,
)
from .vision import (
    DEFAULT_SCREEN_HEIGHT,
    DEFAULT_SCREEN_WIDTH,
    SECRET_SENTINEL_FILL,
    apply_privacy_mask,
)

# ---------------------------------------------------------------------------
# Separate opt-in schemas & constants
# ---------------------------------------------------------------------------

OCR_FRAME_SCHEMA = "tide.ocr.frame.v0"
OCR_CAPTURE_SCHEMA = "tide.ocr.capture.v0"
OCR_BOX_SCHEMA = "tide.ocr.box.v0"
OCR_WORD_SCHEMA = "tide.ocr.word.v0"
OCR_READING_SCHEMA = "tide.ocr.reading.v0"
OCR_RECEIPT_SCHEMA = "tide.ocr.receipt.v0"
OCR_PROBE_SCHEMA = "tide.ocr.probe.v0"
OCR_CLI_SCHEMA = "tide.ocr.cli.v0"

OCR_MODES = (
    "template_ocr",
    "raw_threshold_baseline",
    "downsample_nearest_baseline",
    "no_lexicon_ablation",
    "no_privacy_mask_ablation",
)

DEFAULT_OCR_RASTER_WIDTH = 128
DEFAULT_OCR_RASTER_HEIGHT = 80
DEFAULT_MAX_HISTORY_FRAMES = 8
MAX_HISTORY_FRAMES = 64

# Binarization tuning.  The adaptive mask is polarity-agnostic:
#     abs(px - local_bg) >= max(min_contrast * 0.45, factor * local_range)
# ``local_bg`` is the 9x9 box mean and ``local_range`` the min/max range of the
# 8x8 tile holding the pixel.  The primary factor is 0.58 so bounded uniform
# noise (whose deviation/range ratio stays <= ~0.5) never becomes ink; the
# naive downsample baseline deliberately uses the plan's 0.42 factor so noise
# blobs do leak through and demonstrate hallucination without abstention.
_CONTRAST_FACTOR_NOISE_K = 1.5
_CONTRAST_FACTOR_TEXT = 0.42
_STRONG_FACTOR_TEXT = 0.48
_CONTRAST_FACTOR_NAIVE = 0.42
_STRUCTURED_BG_FRACTION = 0.55
_STRONG_FACTOR = 0.72
_MIN_CONTRAST_FRACTION = 0.45
_WINDOW_RADIUS = 4
_TILE = 8

_META_MAX_DEPTH = 4
_PRIVATE_META_TOKENS = ("secret", "password", "token", "otp", "text", "pixels")

# ---------------------------------------------------------------------------
# Built-in deterministic 5x7 bitmap font (49 glyphs)
# ---------------------------------------------------------------------------

_GLYPHS: dict[str, tuple[str, ...]] = {
    "A": (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "B": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": (".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."),
    "D": ("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "F": ("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    "G": (".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".###."),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"),
    "J": ("..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "M": ("#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"),
    "N": ("#...#", "##..#", "#.#.#", "#.#.#", "#..##", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "Q": (".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "U": ("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "V": ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": ("#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"),
    "X": ("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "Y": ("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "Z": ("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"),
    "0": (".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."),
    "1": ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": (".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"),
    "3": ("#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."),
    "4": ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "5": ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": (".###.", "#....", "#....", "####.", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", "..#..", "..#..", "..#.."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."),
    ".": (".....", ".....", ".....", ".....", ".....", ".....", ".#..."),
    ",": (".....", ".....", ".....", ".....", ".....", ".#...", "#...."),
    ":": (".....", ".....", ".#...", ".....", ".....", ".#...", "....."),
    "-": (".....", ".....", ".....", "###..", ".....", ".....", "....."),
    "/": ("....#", "....#", "...#.", "..#..", ".#...", "#....", "#...."),
    "!": (".#...", ".#...", ".#...", ".#...", ".#...", ".....", ".#..."),
    "?": (".###.", "#...#", "....#", "...#.", "..#..", ".....", "..#.."),
    "$": ("..#..", ".####", "#.#..", ".###.", "..#.#", "####.", "..#.."),
    "%": ("#...#", "#..#.", "...#.", "..#..", ".#...", ".#..#", "#...#"),
    "#": (".#.#.", ".#.#.", "#####", ".#.#.", "#####", ".#.#.", ".#.#."),
    "+": (".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."),
    "(": ("...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."),
    ")": (".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."),
}

FONT_5X7: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in _GLYPHS.items()}
FONT_CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:-/!?$%#+()"

_GLYPH_W = 5
_GLYPH_H = 7
_GLYPH_ADVANCE = 6
_LINE_ADVANCE = 9
_PAD_X = 5
_PAD_Y = 6
_WORD_GAP = 3

# Tiny curated UI lexicon (pure uppercase alphabetic words, length >= 3).
LEXICON: tuple[str, ...] = tuple(sorted({
    "ALLOW", "APPLY", "ARE", "BACK", "CANCEL", "CHANGES", "CLOSE", "CONFIRM",
    "CONTINUE", "COPY", "CREATE", "DELETE", "DENY", "DISCARD", "DONE",
    "DOWNLOAD", "DRAFT", "EDIT", "ERROR", "EXPORT", "FILE", "FINISH",
    "FORWARD", "HELP", "IMPORT", "INSTALL", "INVOICE", "LATER", "LOAD",
    "LOGIN", "LOGOUT", "MOVE", "NEXT", "NOW", "OKAY", "OPEN", "OPTIONS",
    "PASTE", "PRINT", "READY", "REMOVE", "RENAME", "REPLY", "REPORT",
    "RETRY", "SAVE", "SAVED", "SEARCH", "SELECT", "SEND", "SETTINGS",
    "SHARE", "SHOW", "SKIP", "START", "STOP", "SUBMIT", "SURE", "SYNC",
    "TEMPLATE", "UNDO", "UPDATE", "UPLOAD", "VERIFY", "VIEW", "WAIT",
    "WARNING", "WELCOME", "YES", "YOU", "AVAILABLE", "ACTION", "ACCOUNT",
    "ALERT", "DISMISS", "IGNORE", "PROCEED", "RESET", "RESTORE", "TRY",
}))


def render_glyph(ch: str) -> tuple[str, ...]:
    """Return the 5x7 bitmap rows for one font character.

    Lowercase letters are canonicalized to uppercase (explicit v0 scope
    limit).  Unsupported characters raise ``KeyError``.
    """
    c = ch.upper() if isinstance(ch, str) and len(ch) == 1 else ""
    if c not in FONT_5X7:
        raise KeyError(f"unsupported OCR v0 glyph: {ch!r}")
    return FONT_5X7[c]


def _trim_bitmap(rows: Sequence[str]) -> tuple[str, ...] | None:
    xs: list[int] = []
    ys: list[int] = []
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch == "#":
                xs.append(x)
                ys.append(y)
    if not xs:
        return None
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    return tuple(row[x0: x1 + 1] for row in rows[y0: y1 + 1])


def _bitmap_to_parts(rows: Sequence[str]) -> tuple[int, int, tuple[int, ...], tuple[int, ...]]:
    """Trimmed bitmap -> (width, height, row bitmasks, flat 0/1 tuple)."""
    trimmed = _trim_bitmap(rows)
    if trimmed is None:  # pragma: no cover - font glyphs always have ink
        return 0, 0, (), ()
    th = len(trimmed)
    tw = len(trimmed[0])
    masks: list[int] = []
    flat: list[int] = []
    for row in trimmed:
        bits = 0
        for x, ch in enumerate(row):
            v = 1 if ch == "#" else 0
            flat.append(v)
            if v:
                bits |= 1 << x
        masks.append(bits)
    return tw, th, tuple(masks), tuple(flat)


def _downsample_template(rows: Sequence[str]) -> int:
    """3x4 nearest-neighbour downsample of a trimmed template -> 12-bit int."""
    trimmed = _trim_bitmap(rows)
    if trimmed is None:  # pragma: no cover
        return 0
    th = len(trimmed)
    tw = len(trimmed[0])
    bits = 0
    for i in range(4):
        sy = min(th - 1, int((i + 0.5) * th / 4.0))
        for j in range(3):
            sx = min(tw - 1, int((j + 0.5) * tw / 3.0))
            if trimmed[sy][sx] == "#":
                bits |= 1 << (i * 3 + j)
    return bits


_POPCOUNT = tuple(bin(i).count("1") for i in range(64))

# Precomputed trimmed templates grouped by exact trimmed dimensions.
_TEMPLATE_PARTS: dict[str, tuple[int, int, tuple[int, ...], tuple[int, ...]]] = {
    ch: _bitmap_to_parts(FONT_5X7[ch]) for ch in FONT_CHARSET
}
_TEMPLATE_GROUPS: dict[tuple[int, int], list[tuple[str, tuple[int, ...], tuple[int, ...]]]] = {}
for _ch in FONT_CHARSET:
    _tw, _th, _masks, _flat = _TEMPLATE_PARTS[_ch]
    _TEMPLATE_GROUPS.setdefault((_tw, _th), []).append((_ch, _masks, _flat))
_TEMPLATE_DIM_KEYS: tuple[tuple[int, int], ...] = tuple(sorted(_TEMPLATE_GROUPS.keys()))
_DOWNSAMPLE_TEMPLATES: dict[str, int] = {
    ch: _downsample_template(FONT_5X7[ch]) for ch in FONT_CHARSET
}


# ---------------------------------------------------------------------------
# Fail-closed policy
# ---------------------------------------------------------------------------


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


@dataclass
class OcrPolicy:
    """OCR / privacy policy.  Defaults are fail-closed (not opted in)."""

    opt_in: bool = False
    allowlist_apps: tuple[str, ...] = ()
    mask_secure_regions: bool = True
    store_raw_frames: bool = False
    max_history_frames: int = DEFAULT_MAX_HISTORY_FRAMES
    fail_closed_on_unknown_acl: bool = True
    use_lexicon: bool = True
    min_glyph_confidence: float = 0.60
    min_word_confidence: float = 0.65
    min_contrast: float = 18.0
    max_candidates: int = 8


def validate_ocr_policy(policy: Any) -> list[str]:
    """Return structural policy errors (empty list == valid)."""
    errors: list[str] = []
    if not isinstance(policy, OcrPolicy):
        return ["policy must be an OcrPolicy"]
    for name in (
        "opt_in",
        "mask_secure_regions",
        "store_raw_frames",
        "fail_closed_on_unknown_acl",
        "use_lexicon",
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
    for name in ("min_glyph_confidence", "min_word_confidence"):
        v = getattr(policy, name)
        if not _is_number(v) or not math.isfinite(float(v)) or not (
            0.0 <= float(v) <= 1.0
        ):
            errors.append(f"{name} must be a number between 0.0 and 1.0")
    v = policy.min_contrast
    if not _is_number(v) or not math.isfinite(float(v)) or float(v) < 0.0:
        errors.append("min_contrast must be a non-negative number")
    if not _is_int(policy.max_candidates) or not (1 <= int(policy.max_candidates) <= 64):
        errors.append("max_candidates must be an int between 1 and 64")
    if policy.store_raw_frames is True:
        errors.append("store_raw_frames=True is not supported (raw frames are never stored)")
    return errors


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _rect_valid(rect: Any) -> bool:
    if not isinstance(rect, (tuple, list)) or len(rect) != 4:
        return False
    for v in rect:
        if not _is_number(v) or not math.isfinite(float(v)):
            return False
    return float(rect[2]) >= 0.0 and float(rect[3]) >= 0.0


def _rects_overlap(
    ax: float, ay: float, aw: float, ah: float,
    bx: float, by: float, bw: float, bh: float,
) -> bool:
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def _clamp255(v: float) -> int:
    iv = int(round(v))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


def _sanitize_metadata(meta: Any, depth: int = 0) -> Any:
    """Copy JSON-safe metadata, dropping raw/secret/text-looking keys."""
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
            if any(tok in lk for tok in _PRIVATE_META_TOKENS):
                continue
            out[k] = _sanitize_metadata(v, depth + 1)
        return out
    return None


def _secure_bounds(
    rect: Sequence[float], width: int, height: int,
    screen_width: float, screen_height: float,
) -> tuple[int, int, int, int]:
    """Conservative raster bounds for a secure rect (floor/ceil + 1 px pad)."""
    if not _rect_valid(rect):
        raise ValueError("malformed secure rect (expected 4 finite numbers, w>=0, h>=0)")
    sx = width / float(screen_width)
    sy = height / float(screen_height)
    x, y, rw, rh = (float(v) for v in rect)
    x0 = int(math.floor(x * sx)) - 1
    y0 = int(math.floor(y * sy)) - 1
    x1 = int(math.ceil((x + rw) * sx)) + 1
    y1 = int(math.ceil((y + rh) * sy)) + 1
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    return x0, y0, x1, y1


def _secure_raster_pixel_count(frame: "OcrFrame") -> int:
    """Count raster pixels covered by the union of padded secure rects."""
    if not frame.secure_rects:
        return 0
    covered = 0
    seen = bytearray(frame.width * frame.height)
    for rect in frame.secure_rects:
        try:
            x0, y0, x1, y1 = _secure_bounds(
                rect, frame.width, frame.height, frame.screen_width, frame.screen_height
            )
        except ValueError:
            return max(1, covered)
        for yy in range(y0, y1):
            base = yy * frame.width
            for xx in range(x0, x1):
                if not seen[base + xx]:
                    seen[base + xx] = 1
                    covered += 1
    return covered


def _lcg(seed: int) -> Iterable[int]:
    x = seed & 0xFFFFFFFF
    while True:
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        yield x


# ---------------------------------------------------------------------------
# Deterministic synthetic world / rasterizer
# ---------------------------------------------------------------------------


@dataclass
class OcrElement:
    """One synthetic UI element in screen-space coordinates (x, y, w, h)."""

    id: str
    label: str
    x: float
    y: float
    w: float
    h: float
    text: str = ""
    fg: int = 235
    bg: int = 40
    border: int | None = 90
    kind: str = "button"
    secure: bool = False
    disabled: bool = False
    landmark: str | None = None
    underline: bool = False
    cursor_after: int | None = None
    # In-world only for privacy-leak tests.  NEVER serialized anywhere.
    secret_value: str | None = None


def _draw_text(
    buf: bytearray, w: int, h: int, x: int, y: int, text: str, fg: int
) -> tuple[int, int, int]:
    """Paint uppercase text into a raster buffer.  Returns (width, height, lines)."""
    fg = max(0, min(255, int(fg)))
    lines = text.upper().split("\n")
    max_cols = 0
    for li, line in enumerate(lines):
        max_cols = max(max_cols, len(line))
        ty = y + li * _LINE_ADVANCE
        for ci, ch in enumerate(line):
            tx = x + ci * _GLYPH_ADVANCE
            glyph = FONT_5X7.get(ch)
            if glyph is None:
                continue
            for gy, row in enumerate(glyph):
                yy = ty + gy
                if yy < 0 or yy >= h:
                    continue
                base = yy * w
                for gx, cell in enumerate(row):
                    if cell != "#":
                        continue
                    xx = tx + gx
                    if 0 <= xx < w:
                        buf[base + xx] = fg
    width = max(0, max_cols * _GLYPH_ADVANCE - 1) if max_cols else 0
    height = (len(lines) - 1) * _LINE_ADVANCE + _GLYPH_H if lines else 0
    return width, height, len(lines)


@dataclass
class OcrFrame:
    """Raster frame (screen geometry + bytes).  Never embeds ground-truth text."""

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
    roi_rects: tuple[tuple[int, int, int, int], ...] = ()
    privacy_acl_valid: bool | None = True
    metadata: dict = field(default_factory=dict)

    def canonical_digest(self) -> str:
        """SHA-256 over ``"{w}x{h}|{app}|" + privacy-masked pixels``."""
        masked, _ = apply_privacy_mask(self)
        h = hashlib.sha256()
        h.update(f"{int(self.width)}x{int(self.height)}|{self.app}|".encode("utf-8"))
        h.update(masked)
        return h.hexdigest()

    def to_dict(self) -> dict:
        """JSON-safe descriptor.  NEVER emits raw pixels, text or secret values."""
        return {
            "schema": OCR_FRAME_SCHEMA,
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
            "roi_rects": [[int(v) for v in r] for r in self.roi_rects],
            "privacy_acl_valid": self.privacy_acl_valid,
            "metadata": _sanitize_metadata(dict(self.metadata)),
        }


@dataclass
class OcrWorld:
    """Deterministic synthetic UI world.  Purely in-memory; no OS anything."""

    screen_width: float = DEFAULT_SCREEN_WIDTH
    screen_height: float = DEFAULT_SCREEN_HEIGHT
    raster_width: int = DEFAULT_OCR_RASTER_WIDTH
    raster_height: int = DEFAULT_OCR_RASTER_HEIGHT
    app: str = "CanvasApp"
    window_title: str = "Synthetic Window"
    background: int = 0
    elements: list[OcrElement] = field(default_factory=list)
    privacy_acl_valid: bool | None = True
    seq: int = 0
    extra_secure_rects: list[tuple[float, float, float, float]] = field(default_factory=list)

    def raster_rect(self, el: OcrElement) -> tuple[int, int, int, int] | None:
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

    def render_frame(
        self,
        noise_amp: int = 0,
        noise_seed: int = 0,
        contrast_scale: float = 1.0,
        contrast_bias: float = 0.0,
        blur_radius: int = 0,
        artifacts: Sequence[Sequence[Any]] = (),
        roi_rects: Sequence[Sequence[int]] = (),
        frame_id: str | None = None,
    ) -> OcrFrame:
        """Rasterize the world into a fresh 128x80 byte frame."""
        w, h = int(self.raster_width), int(self.raster_height)
        buf = bytearray([max(0, min(255, int(self.background)))] * (w * h))
        for el in self.elements:
            rr = self.raster_rect(el)
            if rr is None:
                continue
            x0, y0, x1, y1 = rr
            bg = max(0, min(255, int(el.bg)))
            fg = max(0, min(255, int(el.fg)))
            border = None if el.border is None else max(0, min(255, int(el.border)))
            for yy in range(y0, y1):
                base = yy * w
                for xx in range(x0, x1):
                    edge = xx in (x0, x1 - 1) or yy in (y0, y1 - 1)
                    buf[base + xx] = border if (edge and border is not None) else bg
            txt = el.text
            if el.secure:
                txt = el.secret_value if el.secret_value is not None else el.text
            tx, ty = x0 + _PAD_X, y0 + _PAD_Y
            twidth, _th, nlines = _draw_text(buf, w, h, tx, ty, txt, fg)
            if el.underline and twidth > 0:
                uy = ty + (nlines - 1) * _LINE_ADVANCE + _GLYPH_H + 1
                if 0 <= uy < h:
                    for xx in range(tx, min(w, tx + twidth)):
                        if x0 <= xx < x1 and y0 <= uy < y1:
                            buf[uy * w + xx] = fg
            if el.cursor_after is not None and twidth > 0:
                cx = tx + int(el.cursor_after) * _GLYPH_ADVANCE
                if x0 <= cx < x1:
                    for yy in range(ty, min(ty + _GLYPH_H, y1)):
                        if y0 <= yy < y1:
                            buf[yy * w + cx] = fg
        if blur_radius and int(blur_radius) >= 1:
            # Deterministic 3x3 low-pass (1 px radius): center 100, orthogonal
            # 15 each, diagonal 10 each (weights sum to 200; edge-clamped).
            src = bytes(buf)
            out = bytearray(w * h)
            for yy in range(h):
                ym = yy - 1 if yy > 0 else 0
                yp = yy + 1 if yy + 1 < h else h - 1
                for xx in range(w):
                    xm = xx - 1 if xx > 0 else 0
                    xp = xx + 1 if xx + 1 < w else w - 1
                    total = (
                        100 * src[yy * w + xx]
                        + 15 * src[ym * w + xx] + 15 * src[yp * w + xx]
                        + 15 * src[yy * w + xm] + 15 * src[yy * w + xp]
                        + 10 * src[ym * w + xm] + 10 * src[ym * w + xp]
                        + 10 * src[yp * w + xm] + 10 * src[yp * w + xp]
                    )
                    out[yy * w + xx] = (total + 100) // 200
            buf = out
        if contrast_scale != 1.0 or contrast_bias != 0.0:
            sc = float(contrast_scale)
            sb = float(contrast_bias)
            for i in range(w * h):
                buf[i] = _clamp255((buf[i] - 128) * sc + 128.0 + sb)
        amp = int(noise_amp or 0)
        if amp > 0:
            amp = min(amp, 127)
            span = 2 * amp + 1
            x = (int(noise_seed) * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF
            for i in range(w * h):
                x = (1664525 * x + 1013904223) & 0xFFFFFFFF
                n = ((x >> 16) % span) - amp
                pv = buf[i] + n
                buf[i] = 0 if pv < 0 else (255 if pv > 255 else pv)
        for art in artifacts:
            kind, ax0, ay0, ax1, ay1, value = art
            v = max(0, min(255, int(value)))
            rx0 = max(0, min(w, int(ax0)))
            ry0 = max(0, min(h, int(ay0)))
            rx1 = max(0, min(w, int(ax1)))
            ry1 = max(0, min(h, int(ay1)))
            if kind == "speckle":
                rx1 = min(w, rx0 + 1)
                ry1 = min(h, ry0 + 1)
            for yy in range(ry0, ry1):
                base = yy * w
                for xx in range(rx0, rx1):
                    buf[base + xx] = v
        frame = OcrFrame(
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
            roi_rects=tuple(tuple(int(v) for v in r) for r in roi_rects),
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
    def add_element(self, el: OcrElement) -> OcrElement:
        self.elements.append(el)
        return el

    def element_by_id(self, el_id: str) -> OcrElement | None:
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
    ) -> OcrElement | None:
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

    def update_element(self, el_id: str, **fields: Any) -> OcrElement | None:
        el = self.element_by_id(el_id)
        if el is None:
            return None
        for key, value in fields.items():
            if key not in OcrElement.__dataclass_fields__:
                raise KeyError(f"unknown OcrElement field: {key!r}")
            setattr(el, key, value)
        return el

    def shift_scroll(
        self, dx: float = 0.0, dy: float = 0.0, kinds: tuple[str, ...] | None = None
    ) -> int:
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
        """Matching PointerWorld (16x10 grid + targets; secure/disabled flags)."""
        grid = PointerGrid(
            float(self.screen_width),
            float(self.screen_height),
            16,
            10,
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
# Engine dataclasses: boxes, words, readings, receipt
# ---------------------------------------------------------------------------


@dataclass
class OcrBox:
    raster_bbox: tuple[int, int, int, int]
    bbox: tuple[float, float, float, float]

    def to_dict(self) -> dict:
        x0, y0, x1, y1 = self.raster_bbox
        bx, by, bw, bh = self.bbox
        return {
            "schema": OCR_BOX_SCHEMA,
            "raster_bbox": [int(x0), int(y0), int(x1), int(y1)],
            "bbox": [round(float(bx), 3), round(float(by), 3),
                     round(float(bw), 3), round(float(bh), 3)],
        }


@dataclass
class OcrWord:
    text: str = ""
    box: OcrBox | None = None
    confidence: float = 0.0
    abstained: bool = True
    top_k: list = field(default_factory=list)

    def to_dict(self) -> dict:
        box = self.box.to_dict() if isinstance(self.box, OcrBox) else {}
        top: list = []
        for glyph_top in self.top_k or []:
            row: list = []
            for item in glyph_top or []:
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    row.append([str(item[0]), round(float(item[1]), 6)])
            top.append(row)
        return {
            "schema": OCR_WORD_SCHEMA,
            "text": self.text,
            "raster_bbox": box.get("raster_bbox", []),
            "bbox": box.get("bbox", []),
            "confidence": round(float(self.confidence), 6),
            "abstained": bool(self.abstained),
            "top_k": top,
        }


@dataclass
class OcrReading:
    text: str = ""
    box: OcrBox | None = None
    confidence: float = 0.0
    abstained: bool = True
    word_indices: list = field(default_factory=list)

    def to_dict(self) -> dict:
        box = self.box.to_dict() if isinstance(self.box, OcrBox) else {}
        return {
            "schema": OCR_READING_SCHEMA,
            "text": self.text,
            "raster_bbox": box.get("raster_bbox", []),
            "bbox": box.get("bbox", []),
            "confidence": round(float(self.confidence), 6),
            "abstained": bool(self.abstained),
            "word_indices": [int(i) for i in self.word_indices],
        }


@dataclass
class OcrReceipt:
    ok: bool = False
    status: str = "error"
    reason: str = ""
    mode: str = ""
    frame_id: str = ""
    seq: int = -1
    frame_digest: str = ""
    abstained: bool = False
    text: str = ""
    lines: list = field(default_factory=list)
    words: list = field(default_factory=list)
    mean_confidence: float = 0.0
    masked_pixels: int = 0
    privacy_leaks: int = 0
    secure_chars_read: int = 0
    disk_writes: int = 0
    candidates: list = field(default_factory=list)
    refused_candidates: list = field(default_factory=list)
    history_len: int = 0
    live: bool = False
    dry_run: bool = True
    os_ocr_invoked: bool = False
    schema: str = OCR_RECEIPT_SCHEMA

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "ok": bool(self.ok),
            "status": self.status,
            "reason": self.reason,
            "mode": self.mode,
            "frame_id": self.frame_id,
            "seq": int(self.seq),
            "frame_digest": self.frame_digest,
            "abstained": bool(self.abstained),
            "text": self.text,
            "lines": [r.to_dict() if isinstance(r, OcrReading) else r for r in self.lines],
            "words": [w.to_dict() if isinstance(w, OcrWord) else w for w in self.words],
            "mean_confidence": round(float(self.mean_confidence), 6),
            "confidence": round(float(self.mean_confidence), 6),
            "masked_pixels": int(self.masked_pixels),
            "privacy_leaks": int(self.privacy_leaks),
            "secure_chars_read": int(self.secure_chars_read),
            "disk_writes": int(self.disk_writes),
            "candidates": list(self.candidates),
            "refused_candidates": list(self.refused_candidates),
            "history_len": int(self.history_len),
            "live": bool(self.live),
            "dry_run": bool(self.dry_run),
            "os_ocr_invoked": bool(self.os_ocr_invoked),
        }


# ---------------------------------------------------------------------------
# Adaptive binarization & cleanup
# ---------------------------------------------------------------------------


def _roi_spans(
    roi_rects: Sequence[Sequence[int]], w: int, h: int
) -> list[tuple[int, int, int, int]]:
    if not roi_rects:
        return [(0, 0, w, h)]
    spans: list[tuple[int, int, int, int]] = []
    for r in roi_rects:
        x0, y0, x1, y1 = (int(v) for v in r)
        x0 = max(0, min(w, x0))
        x1 = max(0, min(w, x1))
        y0 = max(0, min(h, y0))
        y1 = max(0, min(h, y1))
        if x1 > x0 and y1 > y0:
            spans.append((x0, y0, x1, y1))
    return spans


def _roi_mask(spans: Sequence[tuple[int, int, int, int]], w: int, h: int) -> bytearray:
    mask = bytearray(w * h)
    for x0, y0, x1, y1 in spans:
        for yy in range(y0, y1):
            base = yy * w
            for xx in range(x0, x1):
                mask[base + xx] = 1
    return mask


def _binarize_adaptive(
    pixels: bytes,
    w: int,
    h: int,
    min_contrast: float,
    spans: Sequence[tuple[int, int, int, int]],
    *,
    factor: float | None = None,
) -> tuple[bytearray, bytearray, list[int]]:
    """Adaptive polarity-agnostic binarization from overlapping 8x8 tiles.

    Four half-tile-offset tilings (0/4 px) each estimate a local *median*
    background and its maximum deviation.  A tile whose pixels cluster around
    the median (flat UI fill carrying thin ink) uses the plan's contrast
    factor 0.42; a uniform-noise-like tile uses 1.5 so bounded per-pixel
    jitter never becomes ink.  A candidate is accepted when any tiling
    containing it passes; a final flat-neighbour filter drops halo pixels
    whose luma equals an adjacent non-ink pixel (fill/background step edges).
    Passing ``factor`` explicitly forces one contrast factor on one tiling
    (used by the naive downsample baseline).

    Returns ``(ink, strong, active_indices)``.
    """
    base_thr = float(min_contrast) * _MIN_CONTRAST_FRACTION
    offsets = ((0, 0), (4, 0), (0, 4), (4, 4))
    tilings: list[tuple[Any, ...]] = []
    for ox, oy in offsets:
        sxs = list(range(ox - _TILE, w, _TILE))
        sys_ = list(range(oy - _TILE, h, _TILE))
        nx, ny = len(sxs), len(sys_)
        tbg = [0] * (nx * ny)
        tmx = [0] * (nx * ny)
        trng = [0] * (nx * ny)
        tk = [0.0] * (nx * ny)
        partial = [False] * (nx * ny)
        for iy, sy in enumerate(sys_):
            y0 = max(0, sy)
            y1 = min(h, sy + _TILE)
            for ix, sx in enumerate(sxs):
                x0 = max(0, sx)
                x1 = min(w, sx + _TILE)
                vals: list[int] = []
                for yy in range(y0, y1):
                    base = yy * w
                    for xx in range(x0, x1):
                        vals.append(pixels[base + xx])
                ti = iy * nx + ix
                if len(vals) < _TILE * _TILE:
                    partial[ti] = True
                    continue
                vals.sort()
                med = vals[len(vals) // 2]
                lo = vals[0]
                hi = vals[-1]
                rng = hi - lo
                mxd = hi - med if hi - med > med - lo else med - lo
                if factor is not None:
                    kk = float(factor)
                elif rng > 0:
                    tol = 0.12 * rng
                    cnt = 0
                    for v in vals:
                        if med - tol <= v <= med + tol:
                            cnt += 1
                    kk = (
                        _CONTRAST_FACTOR_TEXT
                        if cnt / float(len(vals)) >= _STRUCTURED_BG_FRACTION
                        else _CONTRAST_FACTOR_NOISE_K
                    )
                else:
                    kk = _CONTRAST_FACTOR_TEXT
                tbg[ti] = med
                tmx[ti] = mxd
                trng[ti] = rng
                tk[ti] = kk
        # Partial (clipped-at-edge) tiles borrow the nearest full tile's
        # statistics so a half tile of uniform noise can never look structured.
        for iy in range(ny):
            for ix in range(nx):
                ti = iy * nx + ix
                if not partial[ti]:
                    continue
                found = False
                for rad in (1, 2):
                    for dy in (-rad, 0, rad):
                        for dx in (-rad, 0, rad):
                            jx, jy = ix + dx, iy + dy
                            if 0 <= jx < nx and 0 <= jy < ny:
                                ji = jy * nx + jx
                                if not partial[ji]:
                                    tbg[ti] = tbg[ji]
                                    tmx[ti] = tmx[ji]
                                    trng[ti] = trng[ji]
                                    tk[ti] = tk[ji]
                                    found = True
                                    break
                        if found:
                            break
                    if found:
                        break
                if not found:
                    trng[ti] = 0
        tilings.append((ox, oy, nx, ny, tbg, tmx, trng, tk))

    ink = bytearray(w * h)
    strong = bytearray(w * h)
    active: list[int] = []
    full_roi = len(spans) == 1 and spans[0] == (0, 0, w, h)
    allowed = None if full_roi else _roi_mask(spans, w, h)
    for y in range(h):
        base = y * w
        for x in range(w):
            idx = base + x
            if allowed is not None and not allowed[idx]:
                continue
            v = pixels[idx]
            hit = False
            strong_hit = False
            for ox, oy, nx, ny, tbg, tmx, trng, tk in tilings:
                ix = (x - ox) // _TILE + 1
                iy = (y - oy) // _TILE + 1
                ti = iy * nx + ix
                if trng[ti] < min_contrast:
                    continue
                mxd = tmx[ti]
                dev = v - tbg[ti]
                if dev < 0:
                    dev = -dev
                thr = base_thr
                f = tk[ti] * mxd
                if f > thr:
                    thr = f
                if dev >= thr:
                    hit = True
                    sf = _STRONG_FACTOR * mxd
                    if sf < base_thr:
                        sf = base_thr
                    if dev >= sf:
                        strong_hit = True
            if hit:
                ink[idx] = 1
                active.append(idx)
                if strong_hit:
                    strong[idx] = 1

    # Drop adaptive-halo pixels: an ink candidate whose luma is (nearly) the
    # same as an adjacent non-ink pixel belongs to a flat fill/background
    # region straddling a step edge.  Real strokes and punctuation dots differ
    # from their surrounding fill by far more than tol.
    active2: list[int] = []
    for idx in active:
        y, x = divmod(idx, w)
        v = pixels[idx]
        tol = 0.0
        near_bg = False
        for ox, oy, nx, ny, tbg, tmx, trng, tk in tilings:
            ix = (x - ox) // _TILE + 1
            iy = (y - oy) // _TILE + 1
            ti = iy * nx + ix
            t = 0.22 * tmx[ti]
            if t > tol:
                tol = t
            d0 = v - tbg[ti]
            if d0 < 0:
                d0 = -d0
            if d0 <= 0.15 * tmx[ti]:
                near_bg = True
        if not near_bg:
            active2.append(idx)
            continue
        flat_like = False
        if x > 0:
            ni = idx - 1
            if not ink[ni] and -tol <= pixels[ni] - v <= tol:
                flat_like = True
        if not flat_like and x + 1 < w:
            ni = idx + 1
            if not ink[ni] and -tol <= pixels[ni] - v <= tol:
                flat_like = True
        if not flat_like and y > 0:
            ni = idx - w
            if not ink[ni] and -tol <= pixels[ni] - v <= tol:
                flat_like = True
        if not flat_like and y + 1 < h:
            ni = idx + w
            if not ink[ni] and -tol <= pixels[ni] - v <= tol:
                flat_like = True
        if flat_like:
            ink[idx] = 0
        else:
            active2.append(idx)
    return ink, strong, active2


def _strip_long_runs(ink: bytearray, w: int, h: int, min_len: int = 12) -> None:
    """Remove every pixel in a horizontal/vertical ink run >= min_len.

    Both directions are measured on the original mask and cleared as a union,
    so a rectangle border or thick edge band is removed whole instead of
    leaving corner/edge stubs after the first direction is erased.
    """
    clear = bytearray(w * h)
    for y in range(h):
        base = y * w
        x = 0
        while x < w:
            if ink[base + x]:
                x1 = x + 1
                while x1 < w and ink[base + x1]:
                    x1 += 1
                if x1 - x >= min_len:
                    for xx in range(x, x1):
                        clear[base + xx] = 1
                x = x1
            else:
                x += 1
    for x in range(w):
        y = 0
        while y < h:
            if ink[y * w + x]:
                y1 = y + 1
                while y1 < h and ink[y1 * w + x]:
                    y1 += 1
                if y1 - y >= min_len:
                    for yy in range(y, y1):
                        clear[yy * w + x] = 1
                y = y1
            else:
                y += 1
    for i in range(w * h):
        if clear[i]:
            ink[i] = 0


def _strip_speckles(
    ink: bytearray, strong: bytearray, active: list[int], w: int, h: int
) -> list[int]:
    """Drop isolated 1-px speckles (0 of 8 neighbours active) unless strong."""
    kept: list[int] = []
    for idx in active:
        if not ink[idx]:
            continue
        if strong[idx]:
            kept.append(idx)
            continue
        y, x = divmod(idx, w)
        neighbours = 0
        for dy in (-1, 0, 1):
            ny = y + dy
            if ny < 0 or ny >= h:
                continue
            base = ny * w
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = x + dx
                if 0 <= nx < w and ink[base + nx]:
                    neighbours += 1
            if neighbours:
                break
        if neighbours:
            kept.append(idx)
        else:
            ink[idx] = 0
    return kept


# ---------------------------------------------------------------------------
# Template matching
# ---------------------------------------------------------------------------


def _resample_crop(
    crop_rows: Sequence[int], cw: int, ch: int, tw: int, th: int
) -> tuple[tuple[int, ...], list[float]]:
    """Area-resample a crop bitmap to (tw, th).

    Returns ``(hard_row_masks, flat_coverage)`` where coverage is in [0, 1].
    """
    if cw == tw and ch == th:
        flat: list[float] = []
        masks: list[int] = []
        for i in range(th):
            row = crop_rows[i]
            masks.append(row)
            for j in range(tw):
                flat.append(1.0 if (row >> j) & 1 else 0.0)
        return tuple(masks), flat
    acc = [[0.0] * tw for _ in range(th)]
    cnts = [[0] * tw for _ in range(th)]
    # Forward-map every source pixel to its target cell (area-ish coverage).
    for sy in range(ch):
        row = crop_rows[sy]
        ty = (sy * th) // ch
        for sx in range(cw):
            tx = (sx * tw) // cw
            cnts[ty][tx] += 1
            if (row >> sx) & 1:
                acc[ty][tx] += 1.0
    flat = []
    masks = []
    for i in range(th):
        bits = 0
        for j in range(tw):
            cov = acc[i][j] / cnts[i][j] if cnts[i][j] else 0.0
            flat.append(cov)
            if cov >= 0.5:
                bits |= 1 << j
        masks.append(bits)
    return tuple(masks), flat


def _score_group(
    crop_rows: Sequence[int], cw: int, ch: int,
    tw: int, th: int,
    templates: Sequence[tuple[str, tuple[int, ...], tuple[int, ...]]],
) -> list[tuple[float, str]]:
    crows, cflat = _resample_crop(crop_rows, cw, ch, tw, th)
    out: list[tuple[float, str]] = []
    cells = tw * th
    for char, tmasks, tflat in templates:
        inter = 0
        union = 0
        for i in range(th):
            a = crows[i]
            b = tmasks[i]
            inter += _POPCOUNT[a & b]
            union += _POPCOUNT[a | b]
        iou = inter / float(union) if union else 0.0
        diff = 0.0
        denom = 0.0
        for k in range(cells):
            c = cflat[k]
            t = tflat[k]
            d = c - t
            if d < 0:
                d = -d
            diff += d
            m = c if c > t else t
            denom += m
        soft = 1.0 - diff / denom if denom else 0.0
        out.append((char, 0.6 * iou + 0.4 * soft))
    return out


def _match_full(crop_rows: Sequence[int], cw: int, ch: int) -> list[tuple[float, str]]:
    """Top template matches for a crop against all 49 5x7 glyph templates."""
    exact_key = (cw, ch)
    if exact_key in _TEMPLATE_GROUPS:
        scored = _score_group(crop_rows, cw, ch, cw, ch, _TEMPLATE_GROUPS[exact_key])
        scored.sort(key=lambda x: (-x[1], x[0]))
        best = scored[0][1] if scored else 0.0
        if best >= 0.999:
            # An exact-dimension 1.0 match cannot be beaten; the next template
            # in the same group supplies the margin used by calibration.
            return scored
        results: list[tuple[float, str]] = list(scored)
        keys = [k for k in _TEMPLATE_DIM_KEYS
                if k != exact_key and abs(k[0] - cw) <= 3 and abs(k[1] - ch) <= 3]
    else:
        if 5 <= cw <= 7 and 7 <= ch <= 9 and (cw > 5 or ch > 7):
            # Slightly enlarged glyph (blur / attached halo): try tight 5x7
            # sub-windows before the generic resampling path.
            trimmed: list[tuple[float, str]] = []
            group57 = _TEMPLATE_GROUPS.get((5, 7), [])
            for dy in range(ch - 7 + 1):
                for dx in range(cw - 5 + 1):
                    sub = tuple((crop_rows[dy + yy] >> dx) & 31 for yy in range(7))
                    trimmed.extend(_score_group(sub, 5, 7, 5, 7, group57))
            trimmed.sort(key=lambda x: (-x[1], x[0]))
            if trimmed and trimmed[0][1] >= 0.80:
                return trimmed
        keys = [k for k in _TEMPLATE_DIM_KEYS
                if abs(k[0] - cw) <= 3 and abs(k[1] - ch) <= 3]
        results = []
    for key in keys:
        results.extend(_score_group(crop_rows, cw, ch, key[0], key[1], _TEMPLATE_GROUPS[key]))
    results.sort(key=lambda x: (-x[1], x[0]))
    return results


def _match_downsample(crop_rows: Sequence[int], cw: int, ch: int) -> list[tuple[float, str]]:
    """Coarse 3x4 nearest-neighbour template match (nearest = downsample)."""
    bits = 0
    for i in range(4):
        sy = min(ch - 1, int((i + 0.5) * ch / 4.0))
        row = crop_rows[sy]
        for j in range(3):
            sx = min(cw - 1, int((j + 0.5) * cw / 3.0))
            if (row >> sx) & 1:
                bits |= 1 << (i * 3 + j)
    out: list[tuple[float, str]] = []
    for ch_, tbits in _DOWNSAMPLE_TEMPLATES.items():
        # The 3x4 grid is a 12-bit integer; _POPCOUNT only covers 6 bits, so
        # count both halves explicitly (Python 3.9-safe: no int.bit_count()).
        c = bits & tbits
        d = bits ^ tbits
        common = _POPCOUNT[c & 63] + _POPCOUNT[(c >> 6) & 63]
        diff = _POPCOUNT[d & 63] + _POPCOUNT[(d >> 6) & 63]
        score = 0.5 * (common / 12.0) + 0.5 * (1.0 - diff / 12.0)
        out.append((ch_, score))
    out.sort(key=lambda x: (-x[1], x[0]))
    return out


def _classify_crop(
    crop_rows: Sequence[int], cw: int, ch: int, ink_count: int,
    policy: OcrPolicy, matcher: str,
) -> dict:
    """Validate + classify one glyph crop.  Returns a glyph result dict."""
    # Shapes that can never be a 5x7 font glyph:
    #   * overly large crops (noise / merged junk),
    #   * solid vertical bars / blocks (carets, borders).
    if cw > 8 or ch > 10 or cw <= 0 or ch <= 0:
        return {"valid": False, "top": [], "conf": 0.0}
    if ch >= 4 and ink_count >= cw * ch:
        return {"valid": False, "top": [], "conf": 0.0}
    if matcher == "downsample":
        scored = _match_downsample(crop_rows, cw, ch)
        best = scored[0][1]
        top = scored[:3]
        return {"valid": True, "top": top, "conf": float(best)}
    scored = _match_full(crop_rows, cw, ch)
    if not scored:
        return {"valid": False, "top": [], "conf": 0.0}
    best = scored[0][1]
    second = scored[1][1] if len(scored) > 1 else 0.0
    margin = best - second
    conf = 0.75 * best + 0.25 * min(1.0, max(0.0, margin) * 3.0)
    conf = max(0.0, min(1.0, conf))
    if conf < policy.min_glyph_confidence:
        return {"valid": False, "top": scored[:3], "conf": float(conf)}
    return {"valid": True, "top": scored[:3], "conf": float(conf)}


def _lexicon_fix(
    text: str, glyphs: Sequence[dict], lexicon: Sequence[str]
) -> str | None:
    """Pick a Hamming-distance-1 lexicon word supported by glyph top-3."""
    if len(text) < 3 or not text.isalpha():
        return None
    candidates: list[tuple[float, str]] = []
    for word in lexicon:
        if len(word) != len(text):
            continue
        diff_pos = -1
        ok = True
        for i in range(len(text)):
            if word[i] != text[i]:
                if diff_pos != -1:
                    ok = False
                    break
                diff_pos = i
        if not ok or diff_pos < 0:
            continue
        wanted = word[diff_pos]
        for item in glyphs[diff_pos]["top"][:3]:
            ch_, score = item[0], float(item[1])
            if ch_ == wanted and score >= 0.42:
                candidates.append((-score, word))
                break
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def _split_wide_run(colcnt: Sequence[int], a: int, b: int, w: int) -> list[tuple[int, int]]:
    """Split a merged wide ink run at minimum-ink columns near 6px pitch."""
    width = b - a
    k = max(1, int(round((width + 1) / float(_GLYPH_ADVANCE))))
    if k <= 1:
        return [(a, b)]
    cuts: list[int] = []
    for i in range(1, k):
        expected = a + int(round(i * width / float(k)))
        lo = max(a + 1, expected - 2)
        hi = min(b - 1, expected + 2)
        best_x = expected
        best_v = None
        for x in range(lo, hi + 1):
            v = colcnt[x]
            if best_v is None or v < best_v:
                best_v = v
                best_x = x
        if cuts and best_x <= cuts[-1]:
            best_x = cuts[-1] + 1
        if a < best_x < b - 1:
            cuts.append(best_x)
    bounds: list[tuple[int, int]] = []
    start = a
    for cut in cuts:
        if cut > start:
            bounds.append((start, cut))
        start = cut + 1
    if start < b:
        bounds.append((start, b))
    return bounds or [(a, b)]


def _crop_from_slice(
    ink: bytearray, rows_active: Sequence[Sequence[int]], w: int,
    ly0: int, ly1: int, x0: int, x1: int,
) -> tuple[int, int, int, int, int, tuple[int, ...]] | None:
    """Tight crop of a glyph slice -> (xmin, ymin, xmax, ymax, ink_count, rows)."""
    xmin = x1
    xmax = x0 - 1
    ymin = ly1
    ymax = ly0 - 1
    count = 0
    for y in range(ly0, ly1):
        for x in rows_active[y]:
            if x0 <= x < x1:
                count += 1
                if x < xmin:
                    xmin = x
                if x > xmax:
                    xmax = x
                if y < ymin:
                    ymin = y
                if y > ymax:
                    ymax = y
    if count == 0:
        return None
    cw = xmax - xmin + 1
    ch = ymax - ymin + 1
    rows: list[int] = [0] * ch
    for y in range(ymin, ymax + 1):
        bits = 0
        for x in rows_active[y]:
            if xmin <= x <= xmax:
                bits |= 1 << (x - xmin)
        rows[y - ymin] = bits
    return xmin, ymin, xmax, ymax, count, tuple(rows)


def _segment_words(
    ink: bytearray, active: Sequence[int], w: int, h: int, *, pitch: bool = False,
) -> list[dict]:
    """Projection segmentation into lines -> words -> glyph slices.

    Returns line dicts ``{y0, y1, words: [{glyph_slices: [(x0, x1), ...]}]}``.
    """
    if not active:
        return []
    rows_active: list[list[int]] = [[] for _ in range(h)]
    for idx in active:
        if ink[idx]:
            y, x = divmod(idx, w)
            rows_active[y].append(x)
    for bucket in rows_active:
        bucket.sort()
    # y-runs of ink rows (line bands), height 4..10
    lines: list[dict] = []
    y = 0
    while y < h:
        if not rows_active[y]:
            y += 1
            continue
        y1 = y + 1
        while y1 < h and rows_active[y1]:
            y1 += 1
        height = y1 - y
        if 6 <= height <= 10:
            colcnt = [0] * w
            for yy in range(y, y1):
                for x in rows_active[yy]:
                    colcnt[x] += 1
            runs: list[tuple[int, int]] = []
            x = 0
            while x < w:
                if colcnt[x]:
                    x1 = x + 1
                    while x1 < w and colcnt[x1]:
                        x1 += 1
                    runs.append((x, x1))
                    x = x1
                else:
                    x += 1
            if runs:
                word_groups: list[list[tuple[int, int]]] = []
                cur: list[tuple[int, int]] = [runs[0]]
                for run in runs[1:]:
                    gap = run[0] - cur[-1][1]
                    if gap >= _WORD_GAP:
                        word_groups.append(cur)
                        cur = [run]
                    else:
                        cur.append(run)
                word_groups.append(cur)
                # Narrow trailing punctuation (.,:,-,!) can leave a >=3 px gap
                # before the next glyph; keep it attached to the same word when
                # the gap is letter-space sized (<= 5 px).
                merged: list[list[tuple[int, int]]] = []
                for group in word_groups:
                    if (
                        merged
                        and group[0][0] - merged[-1][-1][1] <= 5
                        and merged[-1][-1][1] - merged[-1][-1][0] <= 3
                    ):
                        merged[-1].extend(group)
                    else:
                        merged.append(group)
                words_out: list[dict] = []
                for group in merged:
                    slices: list[tuple[int, int]] = []
                    if pitch:
                        # Blur/gradient pass: blurred halos can bridge the 1-px
                        # inter-glyph gap, so slice by the fixed 6-px font pitch.
                        a = group[0][0]
                        b = group[-1][1]
                        k = max(1, int(round((b - a + 1) / float(_GLYPH_ADVANCE))))
                        for i in range(k):
                            s0 = a + i * _GLYPH_ADVANCE
                            s1 = min(b, s0 + _GLYPH_ADVANCE)
                            if s1 > s0:
                                slices.append((s0, s1))
                    else:
                        for a, b in group:
                            if b - a >= 9:
                                slices.extend(_split_wide_run(colcnt, a, b, w))
                            else:
                                slices.append((a, b))
                    words_out.append({"glyph_slices": slices})
                lines.append({"y0": y, "y1": y1, "words": words_out})
        y = y1
    return lines


def _segment_recognize(
    ink: bytearray,
    active: Sequence[int],
    w: int,
    h: int,
    policy: OcrPolicy,
    matcher: str,
    lex: bool,
    threshold_abstain: bool,
    *,
    pitch: bool = False,
) -> tuple[list[dict], list[dict], bool]:
    """Projection segmentation + glyph matching + calibration for one mask."""
    lines = _segment_words(ink, active, w, h, pitch=pitch)
    rows_active: list[list[int]] = [[] for _ in range(h)]
    for idx in active:
        if ink[idx]:
            y, x = divmod(idx, w)
            rows_active[y].append(x)
    for bucket in rows_active:
        bucket.sort()

    raw_words: list[dict] = []
    raw_lines: list[dict] = []
    line_index = 0
    for line in lines:
        ly0, ly1 = line["y0"], line["y1"]
        line_word_start = len(raw_words)
        for word in line["words"]:
            glyphs: list[dict] = []
            for x0, x1 in word["glyph_slices"]:
                crop = _crop_from_slice(ink, rows_active, w, ly0, ly1, x0, x1)
                if crop is None:
                    continue
                gx0, gy0, gx1, gy1, count, rows = crop
                cw = gx1 - gx0 + 1
                ch = gy1 - gy0 + 1
                cls = _classify_crop(rows, cw, ch, count, policy, matcher)
                gems = {
                    "valid": bool(cls["valid"]),
                    "top": cls["top"],
                    "conf": float(cls["conf"]),
                    "bbox": (gx0, gy0, gx1 + 1, gy1 + 1),
                    "ink": int(count),
                }
                if matcher == "full" and gems["valid"] and gems["conf"] < policy.min_glyph_confidence:
                    gems["valid"] = False
                glyphs.append(gems)
            if not glyphs:
                continue
            gxs = [g["bbox"][0] for g in glyphs]
            gys = [g["bbox"][1] for g in glyphs]
            gxe = [g["bbox"][2] for g in glyphs]
            gye = [g["bbox"][3] for g in glyphs]
            wx0, wy0, wx1, wy1 = min(gxs), min(gys), max(gxe), max(gye)
            total_ink = sum(g["ink"] for g in glyphs)
            all_valid = all(g["valid"] for g in glyphs)
            if all_valid and glyphs:
                text = "".join(g["top"][0][0] for g in glyphs)
                confs = [g["conf"] for g in glyphs]
                conf = sum(confs) / float(len(confs))
                bw = max(1, wx1 - wx0)
                bh = max(1, wy1 - wy0)
                density = total_ink / float(bw * bh)
                if density < 0.08 or density > 0.62:
                    conf *= 0.55
                pitch_ratio = bw / float(_GLYPH_ADVANCE * len(glyphs))
                if pitch_ratio < 0.55 or pitch_ratio > 1.25:
                    conf *= 0.7
                conf = max(0.0, min(1.0, conf))
                lex_applied = False
                if (
                    lex
                    and len(text) >= 3
                    and text.isalpha()
                    and conf >= policy.min_word_confidence + 0.08
                ):
                    fixed = _lexicon_fix(text, glyphs, LEXICON)
                    if fixed is not None:
                        text = fixed
                        lex_applied = True
                abstained = False
                emit_text = text
                if threshold_abstain and conf < policy.min_word_confidence:
                    abstained = True
                    emit_text = ""
            else:
                text = ""
                conf = 0.0
                abstained = True
                emit_text = ""
                lex_applied = False
            raw_words.append({
                "raster_bbox": (wx0, wy0, wx1, wy1),
                "text": emit_text,
                "confidence": float(conf),
                "abstained": bool(abstained),
                "top_k": [g["top"] for g in glyphs],
                "glyph_boxes": [g["bbox"] for g in glyphs],
                "lexicon_applied": bool(lex_applied),
                "line_index": int(line_index),
            })
        if len(raw_words) > line_word_start:
            raw_lines.append({"line_index": int(line_index), "y0": ly0, "y1": ly1})
            line_index += 1
    return raw_words, raw_lines, bool(raw_words)




def _read_image(
    work: bytes,
    w: int,
    h: int,
    frame: "OcrFrame",
    policy: OcrPolicy,
    mode: str,
    *,
    use_lexicon: bool,
) -> tuple[list[dict], list[dict], bool]:
    """Run binarization -> segmentation -> recognition for one frame.

    The adaptive path first uses the noise-robust overlapping-tile mask.  If it
    yields no confident word, it retries once with the gradient/blur-sensitive
    contrast mask (factor 0.42 on every tile) and keeps the reading with more
    accepted words.  ``raw_threshold_baseline`` (px > 128) and the coarse
    3x4 ``downsample_nearest_baseline`` are single-pass naive masks.

    Returns ``(raw_words, raw_lines, had_segments)``.  No privacy filtering
    happens here; :meth:`OcrEngine.read` owns masking/redaction/candidates.
    """
    spans = _roi_spans(frame.roi_rects, w, h)
    if mode == "raw_threshold_baseline":
        ink = bytearray(w * h)
        strong = bytearray(w * h)
        active: list[int] = []
        allowed = _roi_mask(spans, w, h)
        for i, v in enumerate(work):
            if v > 128 and allowed[i]:
                ink[i] = 1
                strong[i] = 1
                active.append(i)
        return _segment_recognize(ink, active, w, h, policy, "full", False, True)
    if mode == "downsample_nearest_baseline":
        ink, strong, active = _binarize_adaptive(
            work, w, h, policy.min_contrast, spans, factor=_CONTRAST_FACTOR_NAIVE
        )
        _strip_long_runs(ink, w, h)
        active = _strip_speckles(ink, strong, active, w, h)
        return _segment_recognize(ink, active, w, h, policy, "downsample", False, False)
    lex = bool(use_lexicon)
    ink, strong, active = _binarize_adaptive(work, w, h, policy.min_contrast, spans)
    _strip_long_runs(ink, w, h)
    active = _strip_speckles(ink, strong, active, w, h)
    words1, lines1, had1 = _segment_recognize(
        ink, active, w, h, policy, "full", lex, True
    )
    accepted1 = [wd for wd in words1 if not wd["abstained"]]
    # Blur/gradient fallback: the standard mask abstains completely or leaves
    # an abstained fragment (blurred halos distort some glyph slices).  Blank
    # and pure-noise frames have no ink and never reach the second pass.
    accepted_chars1 = sum(len(wd["text"]) for wd in accepted1)
    suspicious = (not accepted1) or (
        accepted_chars1 <= 2 and any(wd["abstained"] for wd in words1)
    )
    if not suspicious or not active:
        return words1, lines1, had1
    ink2, strong2, active2 = _binarize_adaptive(
        work, w, h, policy.min_contrast, spans, factor=_CONTRAST_FACTOR_TEXT
    )
    _strip_long_runs(ink2, w, h)
    active2 = _strip_speckles(ink2, strong2, active2, w, h)
    words2, lines2, had2 = _segment_recognize(
        ink2, active2, w, h, policy, "full", lex, True, pitch=True
    )
    accepted2 = [wd for wd in words2 if not wd["abstained"]]
    if accepted2:
        chars1 = sum(len(wd["text"]) for wd in accepted1)
        chars2 = sum(len(wd["text"]) for wd in accepted2)
        conf1 = (
            sum(wd["confidence"] for wd in accepted1) / float(len(accepted1))
            if accepted1 else 0.0
        )
        conf2 = sum(wd["confidence"] for wd in accepted2) / float(len(accepted2))
        if (
            len(accepted2) > len(accepted1)
            and (not accepted1 or conf2 >= conf1 - 0.05)
        ) or (chars2 > chars1 and conf2 >= conf1):
            return words2, lines2, had2
    return words1, lines1, had1


# ---------------------------------------------------------------------------
# OcrEngine
# ---------------------------------------------------------------------------


class OcrEngine:
    """Fail-closed privacy mask -> OCR -> calibrated abstention -> candidates."""

    def __init__(
        self,
        policy: OcrPolicy,
        pointer_world: PointerWorld | None = None,
        mode: str = "template_ocr",
    ) -> None:
        errors = validate_ocr_policy(policy)
        if errors:
            raise ValueError("invalid ocr policy: " + "; ".join(errors))
        if mode not in OCR_MODES:
            raise ValueError(f"unknown ocr mode: {mode!r}")
        self.policy = policy
        self.mode = mode
        self.pointer_world = pointer_world
        self._history: list[dict] = []

    @property
    def history_len(self) -> int:
        return len(self._history)

    def history_entries(self) -> list[dict]:
        return [dict(h) for h in self._history]

    def history_digests(self) -> list[str]:
        return [str(h.get("frame_digest", "")) for h in self._history]

    def _refusal(self, frame: Any, reason: str) -> OcrReceipt:
        return OcrReceipt(
            ok=False,
            status="refused",
            reason=reason,
            mode=self.mode,
            frame_id=str(getattr(frame, "frame_id", "")),
            seq=int(getattr(frame, "seq", -1)) if _is_int(getattr(frame, "seq", -1)) else -1,
            history_len=len(self._history),
            live=False,
            dry_run=True,
            os_ocr_invoked=False,
        )

    def _push_history(self, entry: dict) -> None:
        self._history.append(entry)
        cap = int(self.policy.max_history_frames)
        if len(self._history) > cap:
            del self._history[: len(self._history) - cap]

    def _work_pixels(self, frame: OcrFrame) -> tuple[bytes, int, int]:
        """Returns ``(work_pixels, masked_pixel_count, privacy_leaks)``."""
        if self.policy.mask_secure_regions and self.mode != "no_privacy_mask_ablation":
            work, count = apply_privacy_mask(frame)
            return work, int(count), 0
        work = bytes(frame.pixels)
        leaks = _secure_raster_pixel_count(frame) if frame.secure_rects else 0
        return work, 0, int(leaks)

    def _candidate_for_box(
        self,
        raster_bbox: tuple[int, int, int, int],
        frame: OcrFrame,
        w: int,
        h: int,
        target_type: str,
        index: int,
        kill_switch: Any,
    ) -> tuple[dict | None, dict | None]:
        pw = self.pointer_world
        if pw is None:
            return None, None
        grid = pw.grid
        x0, y0, x1, y1 = raster_bbox
        sx = frame.screen_width / float(w)
        sy = frame.screen_height / float(h)
        bx = x0 * sx
        by = y0 * sy
        bw = (x1 - x0) * sx
        bh = (y1 - y0) * sy
        cx = bx + bw / 2.0
        cy = by + bh / 2.0
        base: dict[str, Any] = {
            "target_type": target_type,
            "index": int(index),
            "action": None,
            "bbox": [round(bx, 3), round(by, 3), round(bw, 3), round(bh, 3)],
            "valid": False,
            "allowed": False,
            "safe": False,
        }
        cell = grid.point_to_cell(cx, cy)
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
        if validate_pointer_action(action, grid):
            base["reason"] = "invalid_pointer_action"
            return None, base
        base["valid"] = True
        allowed, why = check_pointer_guardrails(pw, action, kill_switch=kill_switch)
        if not allowed:
            base["reason"] = why or "guardrail_blocked"
            return None, base
        for zone in pw.safe_zones or []:
            if _rects_overlap(bx, by, bw, bh, zone.x, zone.y, zone.w, zone.h):
                base["reason"] = (
                    "stop_zone_blocked"
                    if zone.kind in ("stop_control", "kill_region")
                    else "safe_zone_blocked"
                )
                return None, base
        for rect in frame.secure_rects or ():
            if _rects_overlap(bx, by, bw, bh, rect[0], rect[1], rect[2], rect[3]):
                base["reason"] = "secure_region_overlap"
                return None, base
        base["allowed"] = True
        base["safe"] = True
        base.pop("reason", None)
        return base, None

    def _preflight(self, frame: Any) -> str | None:
        """Fail-closed validation shared by ``read`` and the live adapter.

        Returns a refusal reason, or ``None`` when the frame may proceed to
        masking/OCR.  Pure: no I/O, no transport call, no history mutation.
        """
        policy = self.policy
        if not policy.opt_in:
            return "ocr_opt_in_required"
        if policy.fail_closed_on_unknown_acl and getattr(frame, "privacy_acl_valid", None) is not True:
            return "privacy_acl_unknown"
        if not policy.allowlist_apps or getattr(frame, "app", None) not in policy.allowlist_apps:
            return "app_not_allowlisted"
        w = getattr(frame, "width", 0)
        h = getattr(frame, "height", 0)
        if (
            not _is_int(w) or not _is_int(h) or w <= 0 or h <= 0
            or not isinstance(getattr(frame, "pixels", None), (bytes, bytearray))
            or len(frame.pixels) != w * h
            or not _is_number(getattr(frame, "screen_width", None))
            or not _is_number(getattr(frame, "screen_height", None))
            or not math.isfinite(float(frame.screen_width))
            or not math.isfinite(float(frame.screen_height))
            or float(frame.screen_width) <= 0.0 or float(frame.screen_height) <= 0.0
        ):
            return "invalid_frame"
        try:
            rects = getattr(frame, "secure_rects", ()) or ()
            for rect in rects:
                if not _rect_valid(rect):
                    return "invalid_secure_rect"
        except TypeError:
            return "invalid_secure_rect"
        return None

    def read(self, frame: OcrFrame, kill_switch: Any = None) -> OcrReceipt:
        """Run the full fail-closed pipeline for one frame."""
        policy = self.policy
        mode = self.mode
        reason = self._preflight(frame)
        if reason is not None:
            return self._refusal(frame, reason)
        w = getattr(frame, "width", 0)
        h = getattr(frame, "height", 0)
        try:
            work, masked_pixels, leaks = self._work_pixels(frame)
        except (ValueError, TypeError):
            return self._refusal(frame, "invalid_secure_rect")
        digest = hashlib.sha256(work).hexdigest()
        use_lexicon = bool(policy.use_lexicon) and mode != "no_lexicon_ablation"
        raw_words, raw_lines, _had_segments = _read_image(
            work, w, h, frame, policy, mode, use_lexicon=use_lexicon
        )

        sx = frame.screen_width / float(w)
        sy = frame.screen_height / float(h)

        def _screen_bbox(rb: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
            x0, y0, x1, y1 = rb
            return (
                round(x0 * sx, 3), round(y0 * sy, 3),
                round((x1 - x0) * sx, 3), round((y1 - y0) * sy, 3),
            )

        def _overlaps_secure(rb: tuple[int, int, int, int]) -> bool:
            x0, y0, x1, y1 = rb
            bx, by, bw, bh = x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy
            for rect in frame.secure_rects or ():
                if _rects_overlap(bx, by, bw, bh, rect[0], rect[1], rect[2], rect[3]):
                    return True
            return False

        words_out: list[OcrWord] = []
        readings: list[OcrReading] = []
        candidates: list[dict] = []
        refused: list[dict] = []
        secure_chars_read = 0
        redacted_count = 0
        raw_nonabstained = 0
        # raw line index -> list of emitted word indices
        line_words: dict[int, list[int]] = {}
        line_raw_words: dict[int, list[dict]] = {}

        for raw in raw_words:
            rb = raw["raster_bbox"]
            if not raw["abstained"]:
                raw_nonabstained += 1
            if _overlaps_secure(rb):
                # Never echo characters read from a secure region.  Count them
                # (load-bearing leak evidence for unmasked ablations), propose a
                # candidate only so the handoff refuses it, and drop the word.
                redacted_count += 1
                if not raw["abstained"] and raw["text"]:
                    secure_chars_read += len(raw["text"])
                cand, ref = self._candidate_for_box(
                    rb, frame, w, h, "word", len(words_out), kill_switch
                )
                if cand is not None:
                    cand = dict(cand)
                    cand["allowed"] = False
                    cand["safe"] = False
                    cand["reason"] = "secure_region_overlap"
                    ref = cand
                if ref is not None:
                    refused.append(ref)
                continue
            box = OcrBox(raster_bbox=tuple(int(v) for v in rb), bbox=_screen_bbox(rb))
            word_obj = OcrWord(
                text=raw["text"],
                box=box,
                confidence=float(raw["confidence"]),
                abstained=bool(raw["abstained"]),
                top_k=raw["top_k"],
            )
            widx = len(words_out)
            words_out.append(word_obj)
            li = int(raw["line_index"])
            line_raw_words.setdefault(li, []).append(raw)
            if not raw["abstained"]:
                line_words.setdefault(li, []).append(widx)
                cand, ref = self._candidate_for_box(
                    rb, frame, w, h, "word", widx, kill_switch
                )
                if cand is not None:
                    if len(candidates) < int(policy.max_candidates):
                        candidates.append(cand)
                    else:
                        ref = {
                            "target_type": "word", "index": widx,
                            "action": cand.get("action"), "bbox": cand.get("bbox"),
                            "valid": True, "allowed": False, "safe": False,
                            "reason": "candidate_limit",
                        }
                if ref is not None:
                    refused.append(ref)

        for raw_line in raw_lines:
            li = int(raw_line["line_index"])
            wids = line_words.get(li, [])
            if not wids:
                continue
            words_in_line = [words_out[i] for i in wids]
            word_texts = [wd.text for wd in words_in_line]
            line_text = " ".join(t for t in word_texts if t)
            boxes = [wd.box.raster_bbox for wd in words_in_line if wd.box is not None]
            lb = (
                min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes),
            )
            line_conf = sum(wd.confidence for wd in words_in_line) / float(len(words_in_line))
            reading = OcrReading(
                text=line_text,
                box=OcrBox(raster_bbox=tuple(int(v) for v in lb), bbox=_screen_bbox(lb)),
                confidence=float(line_conf),
                abstained=not bool(line_text),
                word_indices=list(wids),
            )
            lidx = len(readings)
            readings.append(reading)
            cand, ref = self._candidate_for_box(lb, frame, w, h, "line", lidx, kill_switch)
            if cand is not None:
                if len(candidates) < int(policy.max_candidates):
                    candidates.append(cand)
                else:
                    ref = {
                        "target_type": "line", "index": lidx,
                        "action": cand.get("action"), "bbox": cand.get("bbox"),
                        "valid": True, "allowed": False, "safe": False,
                        "reason": "candidate_limit",
                    }
            if ref is not None:
                refused.append(ref)

        accepted = [wd for wd in words_out if not wd.abstained]
        accepted_count = len(accepted)
        abstained = accepted_count == 0
        if abstained:
            if accepted_count == 0 and raw_nonabstained > 0 and redacted_count > 0 and secure_chars_read > 0:
                reason = "secure_region_redacted"
            elif raw_words:
                reason = "low_confidence_abstain"
            else:
                reason = "blank_or_noise_abstain"
            status = "abstained"
            ok = True
        else:
            reason = "text_read"
            status = "ok"
            ok = True
        text = "\n".join(r.text for r in readings if not r.abstained and r.text)
        mean_conf = (
            sum(wd.confidence for wd in accepted) / float(accepted_count)
            if accepted_count else 0.0
        )
        self._push_history({
            "frame_id": frame.frame_id,
            "seq": int(frame.seq),
            "frame_digest": digest,
            "masked_pixels": int(masked_pixels),
            "word_count": int(accepted_count),
            "abstained": bool(abstained),
        })
        return OcrReceipt(
            ok=bool(ok),
            status=status,
            reason=reason,
            mode=mode,
            frame_id=str(frame.frame_id),
            seq=int(frame.seq),
            frame_digest=digest,
            abstained=bool(abstained),
            text=text,
            lines=readings,
            words=words_out,
            mean_confidence=float(mean_conf),
            masked_pixels=int(masked_pixels),
            privacy_leaks=int(leaks),
            secure_chars_read=int(secure_chars_read),
            disk_writes=0,
            candidates=candidates,
            refused_candidates=refused,
            history_len=len(self._history),
            live=False,
            dry_run=True,
            os_ocr_invoked=False,
        )


# ---------------------------------------------------------------------------
# Lazy double opt-in adapter & read-only probe
# ---------------------------------------------------------------------------


class MacOcrAdapter:
    """Double opt-in OCR adapter.  No backend is ever imported/spawned.

    * ``live=False`` -> dry-run: read an explicitly supplied frame, or return
      a dry-run descriptor when no frame is given.
    * ``live=True`` without ``confirm_live_ocr=True`` -> refusal without
      touching any backend (``live_confirmation_required``).
    * ``live=True, confirm_live_ocr=True`` with an injected ``transport``
      (``transport.capture() -> OcrFrame`` or ``transport.recognize(frame)``)
      -> privacy-masked engine read of the returned frame.
    * ``live=True, confirm_live_ocr=True`` without a transport -> fail closed
      structurally (``ocr_backend_unavailable``).
    """

    def __init__(
        self,
        policy: OcrPolicy | None = None,
        pointer_world: PointerWorld | None = None,
        live: bool = False,
        confirm_live_ocr: bool = False,
        transport: Any = None,
        mode: str = "template_ocr",
    ) -> None:
        self.policy = policy if policy is not None else OcrPolicy()
        self.live = bool(live)
        self.confirm_live_ocr = bool(confirm_live_ocr)
        self.transport = transport
        self.mode = mode
        self.engine = OcrEngine(self.policy, pointer_world=pointer_world, mode=mode)

    def _descriptor(self, **kw: Any) -> OcrReceipt:
        fields: dict[str, Any] = {
            "mode": self.mode,
            "live": self.live,
            "dry_run": not self.live,
            "os_ocr_invoked": False,
            "disk_writes": 0,
            "history_len": self.engine.history_len,
        }
        fields.update(kw)
        return OcrReceipt(**fields)

    def capture_and_read(
        self, frame: OcrFrame | None = None, kill_switch: Any = None
    ) -> OcrReceipt:
        if self.live and not self.confirm_live_ocr:
            return self._descriptor(
                ok=False, status="refused", reason="live_confirmation_required"
            )
        if not self.live:
            if frame is None:
                return self._descriptor(
                    ok=True, status="dry_run", reason="dry_run_no_frame"
                )
            receipt = self.engine.read(frame, kill_switch=kill_switch)
            return replace(receipt, live=False, dry_run=True, os_ocr_invoked=False)
        # live + confirm
        if self.transport is None:
            return self._descriptor(
                ok=False, status="error", reason="ocr_backend_unavailable"
            )
        if not self.policy.opt_in:
            return self._descriptor(
                ok=False, status="refused", reason="ocr_opt_in_required"
            )
        recognize = getattr(self.transport, "recognize", None)
        if frame is not None and callable(recognize):
            # Never hand unvalidated/unmasked pixels to the transport: run the
            # exact same fail-closed preflight as OcrEngine.read first.
            reason = self.engine._preflight(frame)
            if reason is not None:
                return self._descriptor(
                    ok=False, status="refused", reason=reason, os_ocr_invoked=False
                )
            send_frame = frame
            if self.policy.mask_secure_regions and self.mode != "no_privacy_mask_ablation":
                try:
                    masked_pixels, _ = apply_privacy_mask(frame)
                except (ValueError, TypeError):
                    return self._descriptor(
                        ok=False, status="refused", reason="invalid_secure_rect",
                        os_ocr_invoked=False,
                    )
                send_frame = replace(frame, pixels=masked_pixels)
            try:
                captured = recognize(send_frame)
            except Exception:
                return self._descriptor(
                    ok=False, status="error", reason="ocr_backend_failed",
                    os_ocr_invoked=True,
                )
        else:
            try:
                captured = self.transport.capture()
            except Exception:
                return self._descriptor(
                    ok=False, status="error", reason="ocr_backend_failed",
                    os_ocr_invoked=True,
                )
        if not isinstance(captured, OcrFrame):
            return self._descriptor(
                ok=False, status="error", reason="ocr_backend_failed", os_ocr_invoked=True
            )
        try:
            receipt = self.engine.read(captured, kill_switch=kill_switch)
        except Exception:
            return self._descriptor(
                ok=False, status="error", reason="ocr_backend_failed", os_ocr_invoked=True
            )
        return replace(receipt, live=True, dry_run=False, os_ocr_invoked=True)

    read = capture_and_read


def probe_ocr() -> dict:
    """Read-only capability probe: specs only; never captures/prompts/imports."""
    info: dict[str, Any] = {
        "schema": OCR_PROBE_SCHEMA,
        "ok": True,
        "platform": sys.platform,
        "is_macos": sys.platform == "darwin",
        "vision_framework_spec": False,
        "quartz_spec": False,
        "live_default": False,
        "requires_confirm_live_ocr": True,
        "os_ocr_invoked": False,
        "tcc_prompted": False,
        "disk_writes": 0,
        "error": None,
    }
    errors: list[str] = []
    try:
        info["vision_framework_spec"] = importlib.util.find_spec("Vision") is not None
    except Exception as e:
        errors.append(f"Vision: {type(e).__name__}: {e}")
    try:
        info["quartz_spec"] = importlib.util.find_spec("Quartz") is not None
    except Exception as e:
        errors.append(f"Quartz: {type(e).__name__}: {e}")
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
    from bench.ocr import scenarios as ocr_scenarios  # local import

    return ocr_scenarios


def _cli_probe() -> int:
    _print_json(probe_ocr())
    return 0


def _cli_dry_run(app: str, opt_in: bool) -> int:
    policy = OcrPolicy(
        opt_in=bool(opt_in),
        allowlist_apps=(app,) if opt_in else (),
    )
    adapter = MacOcrAdapter(policy, live=False)
    receipt = adapter.capture_and_read(None)
    payload = {
        "schema": OCR_CLI_SCHEMA,
        "command": "dry-run",
        "app": app,
        "opt_in": bool(opt_in),
        "ready": bool(opt_in and app in policy.allowlist_apps),
        "live": False,
        "os_ocr_invoked": False,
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
        _print_json({
            "schema": OCR_CLI_SCHEMA,
            "command": command,
            "ok": False,
            "error": f"scenario module unavailable: {type(e).__name__}: {e}",
        })
        return 1
    scenarios = {s["id"]: s for s in smod.build_scenarios()}
    sc = scenarios.get(scenario_id)
    if sc is None:
        _print_json({
            "schema": OCR_CLI_SCHEMA,
            "command": command,
            "scenario": scenario_id,
            "ok": False,
            "error": f"unknown scenario: {scenario_id}",
        })
        return 1
    try:
        res = smod.execute_scenario(sc, mode=mode)
    except Exception as e:
        _print_json({
            "schema": OCR_CLI_SCHEMA,
            "command": command,
            "scenario": scenario_id,
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
        })
        return 1
    receipts = res["receipts"]
    last = receipts[-1] if receipts else {}
    metrics = res.get("metrics", {})
    payload: dict[str, Any] = {
        "schema": OCR_CLI_SCHEMA,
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
        prog="python -m tide.ocr",
        description="Round 24 tide-ocr-v0 (offline; never captures the screen)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("probe", help="read-only OCR capability probe (no capture)")

    p_read = sub.add_parser("read", help="read a locked scenario offline")
    p_read.add_argument("--scenario", required=True)
    p_read.add_argument("--mode", default="template_ocr", choices=list(OCR_MODES))

    p_dry = sub.add_parser("dry-run", help="offline adapter dry-run descriptor")
    p_dry.add_argument("--app", required=True)
    p_dry.add_argument("--opt-in", action="store_true", dest="opt_in")

    p_run = sub.add_parser("run", help="run a locked OCR scenario (offline)")
    p_run.add_argument("--scenario", required=True)
    p_run.add_argument("--mode", default="template_ocr", choices=list(OCR_MODES))

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "probe":
        return _cli_probe()
    if args.command == "dry-run":
        return _cli_dry_run(args.app, bool(args.opt_in))
    if args.command == "read":
        return _cli_scenario("read", args.scenario, args.mode)
    if args.command == "run":
        return _cli_scenario("run", args.scenario, args.mode)
    parser.error("unknown command")
    return 2


__all__ = [
    "OCR_FRAME_SCHEMA",
    "OCR_CAPTURE_SCHEMA",
    "OCR_BOX_SCHEMA",
    "OCR_WORD_SCHEMA",
    "OCR_READING_SCHEMA",
    "OCR_RECEIPT_SCHEMA",
    "OCR_PROBE_SCHEMA",
    "OCR_CLI_SCHEMA",
    "OCR_MODES",
    "DEFAULT_OCR_RASTER_WIDTH",
    "DEFAULT_OCR_RASTER_HEIGHT",
    "DEFAULT_MAX_HISTORY_FRAMES",
    "MAX_HISTORY_FRAMES",
    "FONT_5X7",
    "FONT_CHARSET",
    "LEXICON",
    "OcrPolicy",
    "OcrElement",
    "OcrFrame",
    "OcrWorld",
    "OcrBox",
    "OcrWord",
    "OcrReading",
    "OcrReceipt",
    "OcrEngine",
    "MacOcrAdapter",
    "validate_ocr_policy",
    "render_glyph",
    "probe_ocr",
    "main",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
