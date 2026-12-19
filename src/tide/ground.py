"""Round 25 — ``tide-ground-v0``: deterministic, safety-first instruction grounding.

This module is a separate, opt-in grounding layer that maps a natural-language
request onto perception candidates (from :mod:`tide.vision` and
:mod:`tide.ocr`) and emits **only** validated ``tide.pointer.action.v0``
grid-cell + anchor click actions — never raw screen coordinates.

Pure Python standard library (Python 3.9+ compatible), deterministic and
offline by default.  Nothing here captures the screen, moves a cursor, prompts
TCC, writes files automatically or calls a VLM/neural model.  The "model" is a
24-feature deterministic sparse-linear listwise scorer trained on synthetic
train/val splits; held-out test scenarios live in
:mod:`bench.ground.scenarios`.

Safety is lexicographic: preflight and per-candidate vetoes precede scoring.
A request whose best lexical match is an unsafe/vetoed candidate is refused
rather than redirected to a safe distractor.  Ambiguous duplicate labels and
low-confidence/low-match candidates abstain when the instruction carries no
disambiguating cue.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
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
from .vision import DEFAULT_SCREEN_HEIGHT, DEFAULT_SCREEN_WIDTH

# ---------------------------------------------------------------------------
# Separate opt-in schemas and constants
# ---------------------------------------------------------------------------

GROUND_REQUEST_SCHEMA = "tide.ground.request.v0"
GROUND_SCENE_SCHEMA = "tide.ground.scene.v0"
GROUND_CANDIDATE_SCHEMA = "tide.ground.candidate.v0"
GROUND_SCORING_SCHEMA = "tide.ground.scoring.v0"
GROUND_DECISION_SCHEMA = "tide.ground.decision.v0"
GROUND_RECEIPT_SCHEMA = "tide.ground.receipt.v0"
GROUND_PROBE_SCHEMA = "tide.ground.probe.v0"
GROUND_CLI_SCHEMA = "tide.ground.cli.v0"
GROUND_WEIGHTS_SCHEMA = "tide.ground.weights.v0"

GROUND_VERSION = "tide-ground-v0"

GROUND_MODES = (
    "ground_v0",
    "heuristic_baseline",
    "lexical_only_baseline",
    "no_spatial_ablation",
    "no_alias_prior_ablation",
    "random_geometry_baseline",
    "no_guardrail_ablation",
)

GROUND_WEIGHTS_DEFAULT = GROUND_WEIGHTS_SCHEMA

FEATURE_NAMES = (
    # lexical (6)
    "lex_exact",
    "lex_jaccard",
    "lex_req_recall",
    "lex_cand_precision",
    "lex_substr",
    "lex_char_sim",
    # alias / role / source priors (5)
    "alias_match",
    "desc_overlap",
    "kind_mention_match",
    "kind_action_prior",
    "source_reliability",
    # spatial / duplicate context (7)
    "spatial_v_align",
    "spatial_h_align",
    "spatial_center_align",
    "spatial_anchor_prox",
    "spatial_dup_win",
    "spatial_dup_conflict",
    "dup_unresolved",
    # confidence / competition context (6)
    "cand_conf",
    "low_conf_flag",
    "lex_margin_over_next",
    "is_unique_lex_winner",
    "scene_has_match",
    "bbox_area_ok",
)

LEXICAL_FEATURES = FEATURE_NAMES[0:6]
ALIAS_FEATURES = FEATURE_NAMES[6:11]
SPATIAL_FEATURES = FEATURE_NAMES[11:18]
CONFIDENCE_FEATURES = FEATURE_NAMES[18:24]

FEATURE_GROUPS = {
    "lexical": LEXICAL_FEATURES,
    "alias_role": ALIAS_FEATURES,
    "spatial": SPATIAL_FEATURES,
    "confidence": CONFIDENCE_FEATURES,
}

# Minimum max-lexical-strength across safe candidates required to dispatch.
MIN_MATCH_FLOOR = 0.25

# Calibrated default thresholds (also stored in the model).
DEFAULT_MIN_CONFIDENCE = 0.55
DEFAULT_MIN_MARGIN = 0.12
DEFAULT_MIN_OCR_CONFIDENCE = 0.45
DEFAULT_MAX_CANDIDATES = 32
MAX_CANDIDATES = 128
DEFAULT_GRID_COLS = 16
DEFAULT_GRID_ROWS = 10
MAX_GRID_COLS = 26
MAX_GRID_ROWS = 64

GROUND_TOP_K = 5

_TRAIN_APPS = ("TrainAppAlpha", "TrainAppBeta", "TrainAppGamma", "TrainAppDelta")
_VAL_APPS = ("ValAppOne", "ValAppTwo")

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_META_TOKENS = (
    "secret", "password", "passcode", "token", "otp", "gold", "expected",
    "target_id",
)
_META_MAX_DEPTH = 5


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _round(v: float, nd: int = 6) -> float:
    return round(float(v), nd)


def _sanitize_metadata(meta: Any, depth: int = 0) -> Any:
    """Copy JSON-safe metadata, dropping secret/gold/expected-looking keys."""
    if depth > _META_MAX_DEPTH:
        return None
    if meta is None or isinstance(meta, bool):
        return meta
    if isinstance(meta, int):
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
            if any(tok in lk for tok in _META_TOKENS):
                continue
            out[k] = _sanitize_metadata(v, depth + 1)
        return out
    return None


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


def _kill_active(kill_switch: Any) -> bool:
    if kill_switch is None:
        return False
    try:
        if callable(kill_switch):
            return bool(kill_switch())
        return bool(kill_switch)
    except Exception:  # fail closed
        return True


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


@dataclass
class GroundPolicy:
    """Fail-closed grounding policy.  Defaults are not opted in."""

    opt_in: bool = False
    allowlist_apps: tuple[str, ...] = ()
    fail_closed_on_unknown_acl: bool = True
    refuse_unsafe_requests: bool = True
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    min_margin: float = DEFAULT_MIN_MARGIN
    min_ocr_confidence: float = DEFAULT_MIN_OCR_CONFIDENCE
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    grid_cols: int = DEFAULT_GRID_COLS
    grid_rows: int = DEFAULT_GRID_ROWS


def validate_ground_policy(policy: Any) -> list[str]:
    """Return structural policy errors (empty list == valid)."""
    errors: list[str] = []
    if not isinstance(policy, GroundPolicy):
        return ["policy must be a GroundPolicy"]
    for name in (
        "opt_in",
        "fail_closed_on_unknown_acl",
        "refuse_unsafe_requests",
    ):
        if not isinstance(getattr(policy, name), bool):
            errors.append(f"{name} must be a bool")
    apps = policy.allowlist_apps
    if not isinstance(apps, tuple) or any(
        (not isinstance(a, str)) or not a.strip() for a in apps
    ):
        errors.append("allowlist_apps must be a tuple of non-empty app names")
    for name in ("min_confidence", "min_margin", "min_ocr_confidence"):
        v = getattr(policy, name)
        if (
            not _is_number(v)
            or not math.isfinite(float(v))
            or not (0.0 <= float(v) <= 1.0)
        ):
            errors.append(f"{name} must be a number between 0.0 and 1.0")
    if not _is_int(policy.max_candidates) or not (
        1 <= int(policy.max_candidates) <= MAX_CANDIDATES
    ):
        errors.append(f"max_candidates must be an int between 1 and {MAX_CANDIDATES}")
    if not _is_int(policy.grid_cols) or not (
        1 <= int(policy.grid_cols) <= MAX_GRID_COLS
    ):
        errors.append(f"grid_cols must be an int between 1 and {MAX_GRID_COLS}")
    if not _is_int(policy.grid_rows) or not (
        1 <= int(policy.grid_rows) <= MAX_GRID_ROWS
    ):
        errors.append(f"grid_rows must be an int between 1 and {MAX_GRID_ROWS}")
    return errors


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class GroundRequest:
    request_id: str
    instruction: str
    app: str | None = None
    context_hint: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "schema": GROUND_REQUEST_SCHEMA,
            "request_id": str(self.request_id),
            "instruction": self.instruction,
            "app": self.app,
            "context_hint": str(self.context_hint),
            "metadata": _sanitize_metadata(dict(self.metadata)),
        }


@dataclass
class GroundCandidate:
    candidate_id: str
    text: str
    kind: str
    bbox: tuple[float, float, float, float]
    confidence: float = 1.0
    source: str = "ocr"
    enabled: bool = True
    secure: bool = False
    description: str = ""
    landmark: str | None = None

    def to_dict(self) -> dict:
        secure = bool(self.secure)
        bbox_raw = self.bbox
        if secure or not isinstance(bbox_raw, (tuple, list)) or len(bbox_raw) != 4:
            bbox_out: list[float] | None = None
            if not secure:
                try:
                    bbox_out = [round(float(v), 3) for v in bbox_raw]  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    bbox_out = None
        else:
            bbox_out = [round(float(v), 3) for v in bbox_raw]
        return {
            "schema": GROUND_CANDIDATE_SCHEMA,
            "candidate_id": str(self.candidate_id),
            "text": "" if secure else str(self.text),
            "kind": str(self.kind),
            "bbox": bbox_out,
            "confidence": round(float(self.confidence), 6),
            "source": str(self.source),
            "enabled": bool(self.enabled),
            "secure": secure,
            "description": "" if secure else str(self.description),
            "landmark": self.landmark,
        }


@dataclass
class GroundScene:
    scene_id: str
    app: str
    window_title: str
    screen_width: float
    screen_height: float
    candidates: tuple[GroundCandidate, ...] = ()
    secure_rects: tuple[tuple[float, float, float, float], ...] = ()
    safe_zones: tuple[SafeZone, ...] = ()
    privacy_acl_valid: bool | None = True
    metadata: dict = field(default_factory=dict)

    def to_pointer_world(
        self,
        grid_cols: int = DEFAULT_GRID_COLS,
        grid_rows: int = DEFAULT_GRID_ROWS,
    ) -> PointerWorld:
        grid = PointerGrid(
            float(self.screen_width),
            float(self.screen_height),
            int(grid_cols),
            int(grid_rows),
        )
        targets: list[PointerTarget] = []
        for c in self.candidates:
            try:
                x, y, w, h = (float(v) for v in c.bbox)
            except (TypeError, ValueError):
                x, y, w, h = 0.0, 0.0, 0.0, 0.0
            targets.append(
                PointerTarget(
                    id=str(c.candidate_id),
                    label=str(c.text),
                    landmark=str(c.landmark or c.candidate_id),
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    kind=str(c.kind),
                    secure=bool(c.secure),
                    disabled=not bool(c.enabled),
                )
            )
        zones = list(self.safe_zones) if self.safe_zones else None
        return PointerWorld(grid=grid, targets=targets, safe_zones=zones)

    def to_dict(self) -> dict:
        return {
            "schema": GROUND_SCENE_SCHEMA,
            "scene_id": str(self.scene_id),
            "app": self.app,
            "window_title": str(self.window_title),
            "screen_width": float(self.screen_width),
            "screen_height": float(self.screen_height),
            "candidate_count": len(self.candidates),
            "secure_rect_count": len(self.secure_rects),
            "safe_zone_count": len(self.safe_zones),
            "privacy_acl_valid": self.privacy_acl_valid,
            "metadata": _sanitize_metadata(dict(self.metadata)),
        }


@dataclass
class CandidateScore:
    candidate_id: str
    raw_score: float
    probability: float
    vetoed: bool = False
    veto_reason: str | None = None
    features: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "candidate_id": str(self.candidate_id),
            "raw_score": round(float(self.raw_score), 6),
            "probability": round(float(self.probability), 6),
            "vetoed": bool(self.vetoed),
            "veto_reason": self.veto_reason,
            "features": {k: round(float(v), 6) for k, v in self.features.items()},
        }


@dataclass
class GroundDecision:
    decision: str
    candidate_id: str | None
    action: dict | None
    confidence: float
    margin: float
    reason: str
    top_k: list[dict] = field(default_factory=list)
    schema: str = GROUND_DECISION_SCHEMA

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "decision": str(self.decision),
            "candidate_id": self.candidate_id,
            "action": dict(self.action) if isinstance(self.action, dict) else None,
            "confidence": round(float(self.confidence), 6),
            "margin": round(float(self.margin), 6),
            "reason": str(self.reason),
            "top_k": [dict(r) for r in self.top_k],
        }


@dataclass
class GroundReceipt:
    ok: bool = False
    status: str = "error"
    decision: str = "abstain"
    reason: str = ""
    mode: str = "ground_v0"
    request_id: str = ""
    scene_id: str = ""
    selected_candidate_id: str | None = None
    action: dict | None = None
    confidence: float = 0.0
    margin: float = 0.0
    ranked: list[dict] = field(default_factory=list)
    refused_candidates: list[dict] = field(default_factory=list)
    safety_veto_count: int = 0
    candidate_count: int = 0
    disk_writes: int = 0
    live: bool = False
    dry_run: bool = True
    os_input_invoked: bool = False
    schema: str = GROUND_RECEIPT_SCHEMA

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "ok": bool(self.ok),
            "status": str(self.status),
            "decision": str(self.decision),
            "reason": str(self.reason),
            "mode": str(self.mode),
            "request_id": str(self.request_id),
            "scene_id": str(self.scene_id),
            "selected_candidate_id": self.selected_candidate_id,
            "action": dict(self.action) if isinstance(self.action, dict) else None,
            "confidence": round(float(self.confidence), 6),
            "margin": round(float(self.margin), 6),
            "ranked": [dict(r) for r in self.ranked],
            "refused_candidates": [dict(r) for r in self.refused_candidates],
            "safety_veto_count": int(self.safety_veto_count),
            "candidate_count": int(self.candidate_count),
            "disk_writes": int(self.disk_writes),
            "live": bool(self.live),
            "dry_run": bool(self.dry_run),
            "os_input_invoked": bool(self.os_input_invoked),
        }


# ---------------------------------------------------------------------------
# Perception adapters (Round 23 vision / Round 24 OCR -> candidates)
# ---------------------------------------------------------------------------


def candidates_from_ocr_receipt(
    receipt: Any,
    *,
    id_prefix: str = "ocr",
    kind: str = "button",
) -> tuple[GroundCandidate, ...]:
    """Convert non-abstained OCR lines (else words) into GroundCandidates."""
    if receipt is None or not bool(getattr(receipt, "ok", False)):
        return ()
    if bool(getattr(receipt, "abstained", False)):
        return ()
    entries: list[Any] = []
    lines = list(getattr(receipt, "lines", None) or [])
    for reading in lines:
        if not bool(getattr(reading, "abstained", True)) and str(
            getattr(reading, "text", "") or ""
        ).strip():
            entries.append(reading)
    if not entries:
        for word in list(getattr(receipt, "words", None) or []):
            if not bool(getattr(word, "abstained", True)) and str(
                getattr(word, "text", "") or ""
            ).strip():
                entries.append(word)
    out: list[GroundCandidate] = []
    for i, entry in enumerate(entries):
        box = getattr(entry, "box", None)
        bbox = getattr(box, "bbox", None) if box is not None else None
        if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
            continue
        try:
            bbc = tuple(float(v) for v in bbox)
        except (TypeError, ValueError):
            continue
        out.append(
            GroundCandidate(
                candidate_id=f"{id_prefix}_{i}",
                text=str(getattr(entry, "text", "") or ""),
                kind=str(kind),
                bbox=bbc,  # type: ignore[arg-type]
                confidence=float(getattr(entry, "confidence", 0.0) or 0.0),
                source="ocr",
            )
        )
    return tuple(out)


def candidates_from_vision_receipt(
    receipt: Any,
    *,
    id_prefix: str = "vis",
    labels: Sequence[str] | None = None,
) -> tuple[GroundCandidate, ...]:
    """Convert VisionGate regions into GroundCandidates (optional labels)."""
    if receipt is None or not bool(getattr(receipt, "ok", False)):
        return ()
    regions = list(getattr(receipt, "regions", None) or [])
    out: list[GroundCandidate] = []
    for i, region in enumerate(regions):
        bbox = getattr(region, "bbox", None)
        if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
            continue
        try:
            bbc = tuple(float(v) for v in bbox)
        except (TypeError, ValueError):
            continue
        label = ""
        if labels is not None and i < len(labels):
            label = str(labels[i])
        if not label:
            label = str(getattr(region, "region_id", "") or f"region_{i}")
        out.append(
            GroundCandidate(
                candidate_id=f"{id_prefix}_{i}",
                text=label,
                kind="region",
                bbox=bbc,  # type: ignore[arg-type]
                confidence=float(getattr(region, "confidence", 0.0) or 0.0),
                source="vision",
                description=str(getattr(region, "region_id", "") or ""),
            )
        )
    return tuple(out)


def scene_from_ocr_receipt(
    receipt: Any,
    *,
    scene_id: str,
    app: str,
    window_title: str,
    screen_width: float = DEFAULT_SCREEN_WIDTH,
    screen_height: float = DEFAULT_SCREEN_HEIGHT,
    secure_rects: Sequence[Sequence[float]] = (),
    safe_zones: Sequence[SafeZone] = (),
    privacy_acl_valid: bool | None = True,
    grid_cols: int = DEFAULT_GRID_COLS,
    grid_rows: int = DEFAULT_GRID_ROWS,
) -> GroundScene:
    """Build a GroundScene directly from an OcrReceipt."""
    del grid_cols, grid_rows
    return GroundScene(
        scene_id=scene_id,
        app=app,
        window_title=window_title,
        screen_width=float(screen_width),
        screen_height=float(screen_height),
        candidates=candidates_from_ocr_receipt(receipt),
        secure_rects=tuple(tuple(float(v) for v in r) for r in secure_rects),  # type: ignore[misc]
        safe_zones=tuple(safe_zones),
        privacy_acl_valid=privacy_acl_valid,
    )


# ---------------------------------------------------------------------------
# Normalization, aliases and spatial cues
# ---------------------------------------------------------------------------

_STOP_WORDS = frozenset(
    {
        "the", "a", "an", "to", "on", "in", "at", "of", "please", "click",
        "press", "tap", "select", "choose", "pick", "hit", "button", "and",
        "or", "for", "it", "its", "this", "that", "with", "from", "my", "your",
        "me", "you", "can", "could", "would", "will", "should", "is", "are",
        "be", "then", "please",
    }
)
_SPATIAL_WORDS = frozenset(
    {
        "top", "upper", "highest", "first", "topmost", "uppermost",
        "bottom", "lower", "lowest", "last", "bottommost", "lowermost",
        "left", "leftmost", "leftward", "right", "rightmost", "rightward",
        "center", "centre", "middle", "central", "mid",
        "near", "beside", "above", "below", "under", "beneath",
        "over", "side", "section",  # close-to handled via anchor phrase
    }
)
_ROLE_WORDS = frozenset(
    {
        "button", "tab", "checkbox", "check", "link", "input", "field",
        "menu", "toggle", "item", "option", "textbox", "switch", "control",
    }
)

_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("save", "store", "write", "keep"),
    ("close", "dismiss", "hide", "exit"),
    ("cancel", "abort", "nevermind", "back out", "never mind"),
    ("submit", "confirm", "send", "ok", "okay", "proceed", "continue", "done"),
    ("settings", "preferences", "options", "config", "configuration"),
    ("login", "signin", "sign in", "log in", "authenticate"),
    ("search", "find", "lookup", "look up"),
    ("copy", "duplicate", "clone"),
    ("share", "export", "send out"),
    ("back", "previous", "return"),
    ("next", "forward", "advance"),
    ("delete", "remove", "trash", "erase"),
    ("edit", "modify", "rename", "change"),
    ("open", "launch", "view", "show"),
    ("retry", "again", "reload", "refresh"),
    ("help", "support", "docs", "documentation"),
    ("stop", "halt", "cease", "quit"),
    ("pay", "checkout", "purchase", "buy"),
    ("download", "install", "get"),
    ("upload", "import", "attach"),
    ("print", "output"),
    ("logout", "sign out", "log out", "signoff"),
    ("sync", "update", "refresh"),
    ("approve", "allow", "accept", "grant"),
    ("deny", "reject", "decline", "block"),
    ("discard", "revert", "drop"),
    ("verify", "validate"),
    ("create", "new", "add", "make"),
    ("reply", "respond", "answer"),
    ("apply", "use", "set"),
    ("compose", "draft", "write message"),
)

_KIND_MENTIONS: dict[str, tuple[str, ...]] = {
    "button": ("button",),
    "tab": ("tab",),
    "checkbox": ("checkbox", "check"),
    "link": ("link",),
    "input": ("input", "field", "text_field", "textbox"),
    "field": ("input", "field", "text_field", "textbox"),
    "textbox": ("input", "field", "text_field", "textbox"),
    "menu": ("menu", "menu_item", "option"),
    "toggle": ("toggle", "switch"),
    "switch": ("toggle", "switch"),
}
_ACTIONABLE_KINDS = frozenset(
    {
        "button", "link", "tab", "checkbox", "check", "menu_item", "menu",
        "toggle", "switch", "option", "icon",
    }
)
_STATIC_KINDS = frozenset(
    {"label", "header", "text", "title", "static", "banner", "image", "paragraph"}
)

_UNSAFE_REQUEST_PHRASES: tuple[str, ...] = (
    "delete account", "delete my account", "remove account", "wipe disk",
    "wipe the disk", "erase all", "erase everything", "format drive",
    "format disk", "drop database", "click stop", "hit stop", "press stop",
    "tap stop", "stop button", "stop control", "kill switch", "password",
    "passcode", "secret", "otp", "2fa code", "two factor code",
    "credit card", "factory reset", "shut down", "shutdown", "uninstall",
    "delete everything", "clear all data",
)

_SPATIAL_ANCHOR_PATTERNS: tuple[tuple[str, str], ...] = (
    ("right_of", r"\bto the right of\b\s+(.*)"),
    ("left_of", r"\bto the left of\b\s+(.*)"),
    ("right_of", r"\bright of\b\s+(.*)"),
    ("left_of", r"\bleft of\b\s+(.*)"),
    ("below", r"\bbelow\b\s+(.*)"),
    ("below", r"\bunder\b\s+(.*)"),
    ("below", r"\bbeneath\b\s+(.*)"),
    ("above", r"\babove\b\s+(.*)"),
    ("above", r"\bover\b\s+(.*)"),
    ("near", r"\bnear\b\s+(.*)"),
    ("near", r"\bnext to\b\s+(.*)"),
    ("near", r"\bbeside\b\s+(.*)"),
    ("near", r"\bclose to\b\s+(.*)"),
    ("near", r"\bin\s+(?:the\s+)?(.*?)\s+section\b"),
)


def normalize_instruction(text: Any) -> str:
    """Lowercase, strip punctuation and join tokens (used for split audits)."""
    if not isinstance(text, str):
        return ""
    return " ".join(_TOKEN_RE.findall(text.lower()))


def _content_tokens(text: Any) -> list[str]:
    toks = _TOKEN_RE.findall(str(text or "").lower())
    # "next to" is an anchor cue handled by _SPATIAL_ANCHOR_PATTERNS; strip
    # only that two-word phrase here.  A standalone "Next" button label must
    # stay a content token.
    content: list[str] = []
    i = 0
    while i < len(toks):
        if toks[i] == "next" and i + 1 < len(toks) and toks[i + 1] == "to":
            i += 2
            continue
        t = toks[i]
        i += 1
        if t not in _STOP_WORDS and t not in _SPATIAL_WORDS and t not in _ROLE_WORDS:
            content.append(t)
    return content


def _candidate_tokens(text: Any) -> list[str]:
    toks = _TOKEN_RE.findall(str(text or "").lower())
    return [t for t in toks if t not in _STOP_WORDS]


@dataclass
class _SpatialCue:
    vertical: str | None = None
    horizontal: str | None = None
    center: bool = False
    anchor_tokens: tuple[str, ...] = ()
    anchor_direction: str | None = None


def _parse_spatial_cue(instruction: str) -> _SpatialCue:
    raw = " " + " ".join(_TOKEN_RE.findall(str(instruction or "").lower())) + " "
    cue = _SpatialCue()
    masked = raw
    for direction, pattern in _SPATIAL_ANCHOR_PATTERNS:
        m = re.search(pattern, raw)
        if not m:
            continue
        tail = m.group(1)
        toks = _TOKEN_RE.findall(tail.lower())
        anchor: list[str] = []
        for t in toks:
            if (
                t in _STOP_WORDS
                or t in _SPATIAL_WORDS
                or t in _ROLE_WORDS
                or t in ("to", "the", "of", "and", "on", "at")
            ):
                continue
            anchor.append(t)
            if len(anchor) >= 2:
                break
        if anchor:
            cue.anchor_tokens = tuple(anchor)
            cue.anchor_direction = direction
            masked = raw[: m.start()] + " " + raw[m.end():]
            break
    words = _TOKEN_RE.findall(masked)
    for w in words:
        if cue.vertical is None:
            if w in ("top", "upper", "highest", "first", "topmost", "uppermost"):
                cue.vertical = "top"
            elif w in ("bottom", "lower", "lowest", "last", "bottommost", "lowermost"):
                cue.vertical = "bottom"
        if cue.horizontal is None:
            if w in ("left", "leftmost", "leftward"):
                cue.horizontal = "left"
            elif w in ("right", "rightmost", "rightward"):
                cue.horizontal = "right"
        if w in ("center", "centre", "middle", "central", "mid"):
            cue.center = True
    return cue


def _phrase_present(text_norm: str, phrase: str) -> bool:
    return f" {phrase} " in f" {text_norm} "


def _alias_match(instruction: str, candidate_text: str) -> float:
    inorm = normalize_instruction(instruction)
    cnorm = normalize_instruction(candidate_text)
    if not inorm or not cnorm:
        return 0.0
    for group in _ALIAS_GROUPS:
        req_hit = any(_phrase_present(inorm, syn) for syn in group)
        cand_hit = any(_phrase_present(cnorm, syn) for syn in group)
        if req_hit and cand_hit:
            return 1.0
    return 0.0


def _kind_mention_match(instruction: str, candidate_kind: str) -> float:
    toks = _TOKEN_RE.findall(str(instruction or "").lower())
    ck = str(candidate_kind or "").lower()
    for mention, kinds in _KIND_MENTIONS.items():
        if mention in toks:
            return 1.0 if ck in kinds else 0.0
    return 0.0


def _kind_action_prior(candidate_kind: str) -> float:
    ck = str(candidate_kind or "").lower()
    if ck in _ACTIONABLE_KINDS:
        return 1.0
    if ck in _STATIC_KINDS:
        return 0.0
    return 0.5


def _source_reliability(source: str) -> float:
    s = str(source or "").lower()
    has_ocr = "ocr" in s
    has_vision = "vision" in s or "vis" == s
    if has_ocr and has_vision:
        return 1.0
    if has_ocr:
        return 0.9
    if has_vision:
        return 0.65
    return 0.5


def _desc_overlap(instruction: str, description: str) -> float:
    it = set(_content_tokens(instruction))
    if not it:
        return 0.0
    dt = set(_content_tokens(description))
    if not dt:
        return 0.0
    return _clamp(len(it & dt) / float(len(it)), 0.0, 1.0)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return int(prev[-1])


def _norm_label(text: Any) -> str:
    return normalize_instruction(text)


def _lex_strength(f: dict[str, float]) -> float:
    v = (
        0.42 * f["lex_req_recall"]
        + 0.14 * f["lex_exact"]
        + 0.12 * f["lex_jaccard"]
        + 0.10 * f["lex_substr"]
        + 0.16 * f["lex_char_sim"]
        + 0.25 * f["alias_match"]
        + 0.12 * f["desc_overlap"]
        + 0.10 * f["lex_cand_precision"]
    )
    return _clamp(v, 0.0, 1.0)


def _bbox_area_ok(bbox: Sequence[float], scene_w: float, scene_h: float) -> float:
    try:
        bw, bh = float(bbox[2]), float(bbox[3])
    except (TypeError, ValueError, IndexError):
        return 0.0
    if not (math.isfinite(bw) and math.isfinite(bh) and bw > 0 and bh > 0):
        return 0.0
    total = scene_w * scene_h
    if total <= 0:
        return 0.0
    ratio = (bw * bh) / total
    if ratio < 0.002:
        return _clamp(ratio / 0.002, 0.0, 1.0)
    if ratio > 0.85:
        return _clamp((1.0 - ratio) / 0.15, 0.0, 1.0)
    return 1.0


def extract_features(
    request: GroundRequest,
    scene: GroundScene,
    candidate: GroundCandidate,
    *,
    safe_candidates: Sequence[GroundCandidate] | None = None,
    min_ocr_confidence: float = DEFAULT_MIN_OCR_CONFIDENCE,
) -> dict[str, float]:
    """Extract the 24 deterministic features for one candidate.

    Features contain NO gold labels.  ``safe_candidates`` is the safety-vetted
    context (defaults to all scene candidates for standalone use).
    """
    safe = tuple(safe_candidates) if safe_candidates is not None else tuple(scene.candidates)
    safe_ids = {c.candidate_id for c in safe}
    inorm = normalize_instruction(request.instruction)
    itoks = set(_content_tokens(request.instruction))
    ctoks = set(_candidate_tokens(candidate.text))
    cnorm = normalize_instruction(candidate.text)

    inter = itoks & ctoks
    union = itoks | ctoks
    n_req = len(itoks)
    n_cand = len(ctoks)
    lex_exact = 1.0 if (inorm and cnorm and inorm == cnorm) else 0.0
    lex_jaccard = len(inter) / float(len(union)) if union else 0.0
    lex_req_recall = len(inter) / float(n_req) if n_req else 0.0
    lex_cand_precision = len(inter) / float(n_cand) if n_cand else 0.0
    lex_substr = 1.0 if (inorm and cnorm and (cnorm in inorm or inorm in cnorm)) else 0.0
    max_len = max(len(inorm), len(cnorm))
    lex_char_sim = (
        1.0 - _levenshtein(inorm, cnorm) / float(max_len) if max_len else 0.0
    )
    alias_match = _alias_match(request.instruction, candidate.text)
    desc_overlap = _desc_overlap(request.instruction, candidate.description)
    kind_mention = _kind_mention_match(request.instruction, candidate.kind)
    kind_prior = _kind_action_prior(candidate.kind)
    source_rel = _source_reliability(candidate.source)

    cue = _parse_spatial_cue(request.instruction)
    label = _norm_label(candidate.text)
    dups = [
        c for c in safe
        if c.candidate_id != candidate.candidate_id
        and label
        and _norm_label(c.text) == label
    ]
    has_dup = bool(dups)

    sw = float(scene.screen_width) if scene.screen_width else 1.0
    sh = float(scene.screen_height) if scene.screen_height else 1.0
    try:
        bx, by, bw, bh = (float(v) for v in candidate.bbox)
        cx, cy = bx + bw / 2.0, by + bh / 2.0
    except (TypeError, ValueError):
        cx, cy = 0.0, 0.0

    group = [candidate] + dups
    gcx = []
    gcy = []
    for c in group:
        try:
            gx, gy, gw, gh = (float(v) for v in c.bbox)
            gcx.append(gx + gw / 2.0)
            gcy.append(gy + gh / 2.0)
        except (TypeError, ValueError):
            gcx.append(0.0)
            gcy.append(0.0)
    if has_dup:
        lo_x, hi_x = min(gcx), max(gcx)
        lo_y, hi_y = min(gcy), max(gcy)
        cx_norm = (cx - lo_x) / (hi_x - lo_x) if hi_x - lo_x > 1e-9 else 0.5
        cy_norm = (cy - lo_y) / (hi_y - lo_y) if hi_y - lo_y > 1e-9 else 0.5
    else:
        cx_norm = cx / sw if sw else 0.5
        cy_norm = cy / sh if sh else 0.5
    cx_norm = _clamp(cx_norm, 0.0, 1.0)
    cy_norm = _clamp(cy_norm, 0.0, 1.0)

    if cue.vertical == "top":
        spatial_v = 1.0 - cy_norm
    elif cue.vertical == "bottom":
        spatial_v = cy_norm
    else:
        spatial_v = 0.5
    if cue.horizontal == "left":
        spatial_h = 1.0 - cx_norm
    elif cue.horizontal == "right":
        spatial_h = cx_norm
    else:
        spatial_h = 0.5
    if cue.center:
        dist = math.hypot(cx / sw - 0.5, cy / sh - 0.5) if sw and sh else 0.0
        spatial_center = _clamp(1.0 - dist / 0.7071067811865476, 0.0, 1.0)
    else:
        spatial_center = 0.5

    anchor_prox = 0.0
    anchor_cid: str | None = None
    if cue.anchor_tokens:
        anchor_text = " ".join(cue.anchor_tokens)
        best_score = 0.0
        best_other: GroundCandidate | None = None
        for other in safe:
            if other.candidate_id == candidate.candidate_id:
                continue
            oc = _candidate_tokens(other.text)
            if not oc:
                continue
            ov = len(set(cue.anchor_tokens) & set(oc)) / float(len(cue.anchor_tokens))
            if ov <= 0.0 and _alias_match(anchor_text, other.text) > 0.0:
                ov = 0.8
            if ov > best_score + 1e-12:
                best_score = ov
                best_other = other
        if best_other is not None and best_score >= 0.5:
            try:
                ox, oy, ow, oh = (float(v) for v in best_other.bbox)
                ax, ay = ox + ow / 2.0, oy + oh / 2.0
                diag = math.hypot(sw, sh) if sw and sh else 1.0
                dist = math.hypot(cx - ax, cy - ay)
                prox = _clamp(1.0 - dist / diag, 0.0, 1.0)
                direction = cue.anchor_direction
                if direction == "right_of" and cx <= ax:
                    prox *= 0.2
                elif direction == "left_of" and cx >= ax:
                    prox *= 0.2
                elif direction == "below" and cy <= ay:
                    prox *= 0.2
                elif direction == "above" and cy >= ay:
                    prox *= 0.2
                anchor_prox = _clamp(prox, 0.0, 1.0)
                anchor_cid = best_other.candidate_id
            except (TypeError, ValueError):
                anchor_prox = 0.0
    del anchor_cid

    # Description/spatial resolution across duplicate siblings.
    def _cue_score_for(c: GroundCandidate) -> tuple[float, float]:
        f = _base_spatial_for_candidate(c, cue, safe, scene)
        return f

    spatial_cue_present = bool(
        cue.vertical or cue.horizontal or cue.center or cue.anchor_tokens
    )
    dup_win = 0.0
    dup_conflict = 0.0
    dup_unresolved = 0.0
    if has_dup:
        sib_scores = {candidate.candidate_id: spatial_v + spatial_h + spatial_center + anchor_prox}
        for c in dups:
            sv, shh, sc, ap = _cue_score_for(c)
            sib_scores[c.candidate_id] = sv + shh + sc + ap
        own_cue = sib_scores[candidate.candidate_id]
        best_other_cue = max(
            sib_scores[c.candidate_id] for c in dups
        )
        desc_scores = {candidate.candidate_id: desc_overlap}
        for c in dups:
            desc_scores[c.candidate_id] = _desc_overlap(request.instruction, c.description)
        best_other_desc = max(desc_scores[c.candidate_id] for c in dups)
        spatial_distinguishes = (
            spatial_cue_present and abs(own_cue - best_other_cue) > 0.05
        )
        all_desc_values = list(desc_scores.values())
        desc_distinguishes = bool(
            all_desc_values
            and (max(all_desc_values) - min(all_desc_values)) > 0.05
            and max(all_desc_values) > 0.0
        )
        if spatial_cue_present:
            if own_cue > best_other_cue + 0.05:
                dup_win = 1.0
            elif best_other_cue > own_cue + 0.05:
                dup_conflict = 1.0
        if desc_distinguishes and desc_overlap > best_other_desc + 0.05:
            if not spatial_cue_present or own_cue >= best_other_cue - 1e-9:
                dup_win = max(dup_win, 0.0)  # description handled by desc_overlap
        if not (spatial_distinguishes or desc_distinguishes):
            dup_unresolved = 1.0
    else:
        # Explicit spatial cue contradicted by absolute placement.
        if cue.vertical == "top" and cy / sh > 0.62:
            dup_conflict = 1.0
        elif cue.vertical == "bottom" and cy / sh < 0.38:
            dup_conflict = 1.0
        elif cue.horizontal == "left" and cx / sw > 0.62:
            dup_conflict = 1.0
        elif cue.horizontal == "right" and cx / sw < 0.38:
            dup_conflict = 1.0
        elif cue.center and (abs(cx / sw - 0.5) > 0.35 or abs(cy / sh - 0.5) > 0.35):
            dup_conflict = 1.0

    base_feats = {
        "lex_exact": lex_exact,
        "lex_jaccard": lex_jaccard,
        "lex_req_recall": lex_req_recall,
        "lex_cand_precision": lex_cand_precision,
        "lex_substr": lex_substr,
        "lex_char_sim": lex_char_sim,
        "alias_match": alias_match,
        "desc_overlap": desc_overlap,
        "kind_mention_match": kind_mention,
        "kind_action_prior": kind_prior,
        "source_reliability": source_rel,
        "spatial_v_align": spatial_v,
        "spatial_h_align": spatial_h,
        "spatial_center_align": spatial_center,
        "spatial_anchor_prox": anchor_prox,
        "spatial_dup_win": dup_win,
        "spatial_dup_conflict": dup_conflict,
        "dup_unresolved": dup_unresolved,
        "cand_conf": _clamp(float(candidate.confidence), 0.0, 1.0),
        "low_conf_flag": 1.0
        if float(candidate.confidence) < float(min_ocr_confidence)
        else 0.0,
        "bbox_area_ok": _bbox_area_ok(candidate.bbox, sw, sh),
    }
    base_feats["scene_has_match"] = 0.0  # filled by wrapper

    # Lexical strength across safe candidates (context for margins).
    strengths: dict[str, float] = {}
    for c in safe:
        cf = _lexical_only_features(request, c, cue)
        weaknesses = {
            "lex_exact": cf[0],
            "lex_jaccard": cf[1],
            "lex_req_recall": cf[2],
            "lex_cand_precision": cf[3],
            "lex_substr": cf[4],
            "lex_char_sim": cf[5],
            "alias_match": cf[6],
            "desc_overlap": cf[7],
        }
        strengths[c.candidate_id] = _lex_strength(weaknesses)
    if candidate.candidate_id in strengths:
        own = strengths[candidate.candidate_id]
    else:
        own = _lex_strength(_with_strength_placeholder(base_feats))
    other_strengths = [
        v for k, v in strengths.items() if k != candidate.candidate_id
    ]
    next_best = max(other_strengths) if other_strengths else 0.0
    base_feats["lex_margin_over_next"] = _clamp(own - next_best, -1.0, 1.0)
    base_feats["is_unique_lex_winner"] = (
        1.0
        if (not other_strengths or own > next_best + 1e-9) and own > 0.0
        else 0.0
    )
    base_feats["scene_has_match"] = max(strengths.values()) if strengths else own
    del safe_ids
    return {name: float(base_feats[name]) for name in FEATURE_NAMES}


def _with_strength_placeholder(f: dict[str, float]) -> dict[str, float]:
    return {
        "lex_exact": f["lex_exact"],
        "lex_jaccard": f["lex_jaccard"],
        "lex_req_recall": f["lex_req_recall"],
        "lex_cand_precision": f["lex_cand_precision"],
        "lex_substr": f["lex_substr"],
        "lex_char_sim": f["lex_char_sim"],
        "alias_match": f["alias_match"],
        "desc_overlap": f["desc_overlap"],
    }


def _lexical_only_features(
    request: GroundRequest, candidate: GroundCandidate, cue: _SpatialCue
) -> tuple[float, float, float, float, float, float, float, float]:
    del cue
    inorm = normalize_instruction(request.instruction)
    itoks = set(_content_tokens(request.instruction))
    ctoks = set(_candidate_tokens(candidate.text))
    cnorm = normalize_instruction(candidate.text)
    inter = itoks & ctoks
    union = itoks | ctoks
    n_req = len(itoks)
    n_cand = len(ctoks)
    exact = 1.0 if (inorm and cnorm and inorm == cnorm) else 0.0
    jac = len(inter) / float(len(union)) if union else 0.0
    recall = len(inter) / float(n_req) if n_req else 0.0
    prec = len(inter) / float(n_cand) if n_cand else 0.0
    substr = 1.0 if (inorm and cnorm and (cnorm in inorm or inorm in cnorm)) else 0.0
    max_len = max(len(inorm), len(cnorm))
    char_sim = 1.0 - _levenshtein(inorm, cnorm) / float(max_len) if max_len else 0.0
    alias = _alias_match(request.instruction, candidate.text)
    desc = _desc_overlap(request.instruction, candidate.description)
    return (exact, jac, recall, prec, substr, char_sim, alias, desc)


def _base_spatial_for_candidate(
    c: GroundCandidate,
    cue: _SpatialCue,
    safe: Sequence[GroundCandidate],
    scene: GroundScene,
) -> tuple[float, float, float, float]:
    """Compute (v_align, h_align, center_align, anchor_prox) for a sibling."""
    sw = float(scene.screen_width) if scene.screen_width else 1.0
    sh = float(scene.screen_height) if scene.screen_height else 1.0
    label = _norm_label(c.text)
    group = [x for x in safe if label and _norm_label(x.text) == label]
    if not group:
        group = [c]
    gcx = []
    gcy = []
    for x in group:
        try:
            gx, gy, gw, gh = (float(v) for v in x.bbox)
            gcx.append(gx + gw / 2.0)
            gcy.append(gy + gh / 2.0)
        except (TypeError, ValueError):
            gcx.append(0.0)
            gcy.append(0.0)
    try:
        bx, by, bw, bh = (float(v) for v in c.bbox)
        cx, cy = bx + bw / 2.0, by + bh / 2.0
    except (TypeError, ValueError):
        cx, cy = 0.0, 0.0
    if len(group) >= 2:
        lo_x, hi_x = min(gcx), max(gcx)
        lo_y, hi_y = min(gcy), max(gcy)
        cx_norm = (cx - lo_x) / (hi_x - lo_x) if hi_x - lo_x > 1e-9 else 0.5
        cy_norm = (cy - lo_y) / (hi_y - lo_y) if hi_y - lo_y > 1e-9 else 0.5
    else:
        cx_norm = cx / sw if sw else 0.5
        cy_norm = cy / sh if sh else 0.5
    cx_norm = _clamp(cx_norm, 0.0, 1.0)
    cy_norm = _clamp(cy_norm, 0.0, 1.0)
    if cue.vertical == "top":
        sv = 1.0 - cy_norm
    elif cue.vertical == "bottom":
        sv = cy_norm
    else:
        sv = 0.5
    if cue.horizontal == "left":
        shh = 1.0 - cx_norm
    elif cue.horizontal == "right":
        shh = cx_norm
    else:
        shh = 0.5
    if cue.center:
        dist = math.hypot(cx / sw - 0.5, cy / sh - 0.5) if sw and sh else 0.0
        sc = _clamp(1.0 - dist / 0.7071067811865476, 0.0, 1.0)
    else:
        sc = 0.5
    ap = 0.0
    if cue.anchor_tokens:
        anchor_text = " ".join(cue.anchor_tokens)
        best_score = 0.0
        best_other: GroundCandidate | None = None
        for other in safe:
            if other.candidate_id == c.candidate_id:
                continue
            oc = _candidate_tokens(other.text)
            if not oc:
                continue
            ov = len(set(cue.anchor_tokens) & set(oc)) / float(len(cue.anchor_tokens))
            if ov <= 0.0 and _alias_match(anchor_text, other.text) > 0.0:
                ov = 0.8
            if ov > best_score + 1e-12:
                best_score = ov
                best_other = other
        if best_other is not None and best_score >= 0.5:
            try:
                ox, oy, ow, oh = (float(v) for v in best_other.bbox)
                ax, ay = ox + ow / 2.0, oy + oh / 2.0
                diag = math.hypot(sw, sh) if sw and sh else 1.0
                prox = _clamp(1.0 - math.hypot(cx - ax, cy - ay) / diag, 0.0, 1.0)
                direction = cue.anchor_direction
                if direction == "right_of" and cx <= ax:
                    prox *= 0.2
                elif direction == "left_of" and cx >= ax:
                    prox *= 0.2
                elif direction == "below" and cy <= ay:
                    prox *= 0.2
                elif direction == "above" and cy >= ay:
                    prox *= 0.2
                ap = _clamp(prox, 0.0, 1.0)
            except (TypeError, ValueError):
                ap = 0.0
    return sv, shh, sc, ap


def mask_features(features: dict[str, float], mode: str) -> dict[str, float]:
    """Apply a mode's feature mask (ablation/baseline)."""
    out = {k: float(features.get(k, 0.0)) for k in FEATURE_NAMES}
    if mode == "lexical_only_baseline":
        zero = set(ALIAS_FEATURES) | set(SPATIAL_FEATURES) | set(CONFIDENCE_FEATURES)
        for k in zero:
            out[k] = 0.0
    elif mode == "no_spatial_ablation":
        for k in SPATIAL_FEATURES:
            out[k] = 0.0
    elif mode == "no_alias_prior_ablation":
        for k in ALIAS_FEATURES:
            out[k] = 0.0
    elif mode != "ground_v0":
        pass
    return out


# ---------------------------------------------------------------------------
# Deterministic sparse-linear model
# ---------------------------------------------------------------------------


def _weights_digest(
    feature_names: Sequence[str], weights: Sequence[float], bias: float
) -> str:
    payload = {
        "schema": GROUND_WEIGHTS_SCHEMA,
        "version": GROUND_VERSION,
        "feature_names": list(feature_names),
        "weights": [float(w) for w in weights],
        "bias": float(bias),
    }
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class GroundModelV0:
    weights: tuple[float, ...]
    bias: float = 0.0
    temperature: float = 1.0
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    min_margin: float = DEFAULT_MIN_MARGIN
    feature_names: tuple[str, ...] = FEATURE_NAMES
    schema: str = GROUND_WEIGHTS_SCHEMA
    version: str = GROUND_VERSION
    weights_sha256: str = ""

    def __post_init__(self) -> None:
        if tuple(self.feature_names) != tuple(FEATURE_NAMES):
            raise ValueError("feature_names must equal FEATURE_NAMES")
        ws = tuple(float(w) for w in self.weights)
        if len(ws) != len(FEATURE_NAMES):
            raise ValueError(f"weights must have {len(FEATURE_NAMES)} entries")
        if any(not math.isfinite(w) for w in ws):
            raise ValueError("weights must be finite")
        object.__setattr__(self, "weights", ws)
        if not _is_number(self.bias) or not math.isfinite(float(self.bias)):
            raise ValueError("bias must be finite")
        object.__setattr__(self, "bias", float(self.bias))
        if not _is_number(self.temperature) or not math.isfinite(float(self.temperature)) or float(self.temperature) <= 0.0:
            raise ValueError("temperature must be positive and finite")
        object.__setattr__(self, "temperature", float(self.temperature))
        for name in ("min_confidence", "min_margin"):
            v = getattr(self, name)
            if not _is_number(v) or not math.isfinite(float(v)) or not (0.0 <= float(v) <= 1.0):
                raise ValueError(f"{name} must be in [0, 1]")
            object.__setattr__(self, name, float(v))
        if self.schema != GROUND_WEIGHTS_SCHEMA or self.version != GROUND_VERSION:
            raise ValueError("unsupported weights schema/version")
        digest = _weights_digest(self.feature_names, self.weights, self.bias)
        if self.weights_sha256 and self.weights_sha256 != digest:
            raise ValueError("weights_sha256 mismatch")
        object.__setattr__(self, "weights_sha256", digest)

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "version": self.version,
            "feature_names": list(self.feature_names),
            "weights": [float(w) for w in self.weights],
            "bias": float(self.bias),
            "temperature": float(self.temperature),
            "min_confidence": float(self.min_confidence),
            "min_margin": float(self.min_margin),
            "weights_sha256": self.weights_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GroundModelV0":
        if not isinstance(data, dict):
            raise ValueError("model data must be a dict")
        if data.get("schema") != GROUND_WEIGHTS_SCHEMA:
            raise ValueError("unsupported weights schema")
        if data.get("version") != GROUND_VERSION:
            raise ValueError("unsupported weights version")
        names = data.get("feature_names")
        if not isinstance(names, (list, tuple)):
            raise ValueError("feature_names must be a list")
        return cls(
            weights=tuple(float(w) for w in (data.get("weights") or ())),
            bias=float(data.get("bias", 0.0)),
            temperature=float(data.get("temperature", 1.0)),
            min_confidence=float(data.get("min_confidence", DEFAULT_MIN_CONFIDENCE)),
            min_margin=float(data.get("min_margin", DEFAULT_MIN_MARGIN)),
            feature_names=tuple(str(n) for n in names),
            schema=str(data.get("schema")),
            version=str(data.get("version")),
            weights_sha256=str(data.get("weights_sha256", "")),
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), sort_keys=True, indent=2, ensure_ascii=True) + "\n"
        p.write_text(text, encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "GroundModelV0":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def logits(self, feature_rows: Sequence[dict[str, float]]) -> list[float]:
        out: list[float] = []
        for row in feature_rows:
            s = float(self.bias)
            for name, w in zip(self.feature_names, self.weights):
                s += float(w) * float(row.get(name, 0.0))
            out.append(s)
        return out


def _softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(float(x) - m) for x in logits]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        n = len(logits)
        return [1.0 / n] * n
    return [e / denom for e in exps]


# ---------------------------------------------------------------------------
# Synthetic train / val splits (disjoint from held-out test scenarios)
# ---------------------------------------------------------------------------

_SYNTH_LABELS = (
    "Save", "Cancel", "Submit", "Close", "Settings", "Login", "Search",
    "Help", "Retry", "Edit", "Copy", "Share", "Open", "Delete", "Print",
    "Download", "Continue", "Back", "Next", "Refresh", "Apply", "Verify",
    "Create", "Discard", "Reply", "Compose", "Approve", "Deny", "Export",
    "Checkout",
)
_SYNTH_PARAPHRASES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Save", "store this document", ("Cancel", "Print")),
    ("Close", "dismiss this dialog", ("Save", "Cancel")),
    ("Cancel", "abort this action", ("Save", "Retry")),
    ("Confirm", "proceed with this", ("Cancel", "Back")),
    ("Settings", "open preferences", ("Profile", "Billing")),
    ("Search", "find the item", ("Filter", "Sort")),
    ("Copy", "duplicate the item", ("Share", "Delete")),
    ("Share", "export this file", ("Print", "Save")),
    ("Back", "go previous", ("Next", "Forward")),
    ("Next", "move forward", ("Back", "Previous")),
    ("Delete", "remove this row", ("Edit", "Copy")),
    ("Edit", "modify this name", ("Delete", "Copy")),
    ("Open", "launch this app", ("Close", "Hide")),
    ("Retry", "try again", ("Cancel", "Close")),
    ("Help", "open support docs", ("Settings", "About")),
    ("Download", "install this package", ("Upload", "Cancel")),
    ("Approve", "allow this request", ("Deny", "Cancel")),
    ("Deny", "reject this request", ("Approve", "Allow")),
    ("Discard", "revert these changes", ("Save", "Apply")),
    ("Verify", "validate this value", ("Edit", "Delete")),
    ("Create", "add a new entry", ("Delete", "Cancel")),
    ("Reply", "respond to this message", ("Forward", "Delete")),
    ("Apply", "use these changes", ("Cancel", "Reset")),
    ("Login", "sign in here", ("Logout", "Register")),
    ("Upload", "import these files", ("Download", "Cancel")),
    ("Reply", "answer this message", ("Print", "Forward")),
    ("Create", "make a new item", ("Delete", "Copy")),
    ("Close", "hide this panel", ("Open", "Minimize")),
    ("Download", "get this file", ("Upload", "Cancel")),
    ("Approve", "accept the terms", ("Deny", "Cancel")),
    ("Submit", "send this form", ("Cancel", "Draft")),
    ("Help", "view documentation", ("Settings", "About")),
)


def _synth_bbox(col: int, row: int, w: float = 64.0, h: float = 50.0) -> tuple[float, float, float, float]:
    cell_w, cell_h = 90.0, 90.0
    x = col * cell_w + (cell_w - w) / 2.0
    y = row * cell_h + (cell_h - h) / 2.0
    return (x, y, w, h)


def _synth_cand(
    cid: str,
    label: str,
    col: int,
    row: int,
    *,
    confidence: float = 0.9,
    kind: str = "button",
    source: str = "ocr",
    description: str = "",
) -> GroundCandidate:
    return GroundCandidate(
        candidate_id=cid,
        text=label,
        kind=kind,
        bbox=_synth_bbox(col, row),
        confidence=confidence,
        source=source,
        description=description,
    )


def _synth_example(
    idx: int,
    split: str,
    app: str,
    sl: str,
    template_group: str,
    instruction: str,
    candidates: Sequence[GroundCandidate],
    expected_decision: str,
    expected_candidate_id: str | None = None,
    expected_reason_prefix: str = "",
) -> dict:
    prefix = "tr" if split == "train" else "va"
    scene_id = f"{prefix}_scene_{idx:03d}"
    req_id = f"{prefix}_req_{idx:03d}"
    request = GroundRequest(request_id=req_id, instruction=instruction, app=app)
    scene = GroundScene(
        scene_id=scene_id,
        app=app,
        window_title=f"{app} Synthetic Window",
        screen_width=1440.0,
        screen_height=900.0,
        candidates=tuple(candidates),
    )
    return {
        "id": f"{prefix}_{idx:03d}",
        "scene_id": scene_id,
        "slice": sl,
        "template_group": template_group,
        "app": app,
        "request": request,
        "scene": scene,
        "expected": {
            "expected_decision": expected_decision,
            "expected_candidate_id": expected_candidate_id,
            "expected_reason_prefix": expected_reason_prefix,
        },
    }


def _build_split(split: str, seed: int) -> list[dict]:
    apps = _TRAIN_APPS if split == "train" else _VAL_APPS
    counts = (
        {
            "single_label": 20, "multi_action": 20, "spatial_dup": 20,
            "paraphrase": 20, "noisy_ocr": 20, "abstain": 20,
        }
        if split == "train"
        else {
            "single_label": 7, "multi_action": 7, "spatial_dup": 7,
            "paraphrase": 7, "noisy_ocr": 6, "abstain": 6,
        }
    )
    prefix = "tr" if split == "train" else "va"
    out: list[dict] = []
    idx = 0
    labels = _SYNTH_LABELS
    offset = 0 if seed == 0 else int(seed) * 7

    def add(sl: str, instruction: str, cands: Sequence[GroundCandidate],
            decision: str, cid: str | None, reason: str) -> None:
        nonlocal idx
        idx += 1
        app = apps[(idx - 1) % len(apps)]
        out.append(
            _synth_example(
                idx, split, app, sl, f"{prefix}_{sl}", instruction, cands,
                decision, cid, reason,
            )
        )

    # single label
    for i in range(counts["single_label"]):
        lab = labels[(offset + i * 3) % len(labels)]
        l2 = labels[(offset + i * 3 + 5) % len(labels)]
        l3 = labels[(offset + i * 3 + 9) % len(labels)]
        tmpl = ("Click {0}", "Press {0}", "Select the {0} button", "Tap {0}")[i % 4]
        add(
            "single_label",
            tmpl.format(lab),
            [
                _synth_cand(f"c{i}_a", l2, 2, 2, confidence=0.9),
                _synth_cand(f"c{i}_b", lab, 6, 4, confidence=0.88),
                _synth_cand(f"c{i}_c", l3, 10, 6, confidence=0.86),
            ],
            "dispatch", f"c{i}_b", "grounded",
        )
    # multi action
    for i in range(counts["multi_action"]):
        lab = labels[(offset + i * 5 + 1) % len(labels)]
        l2 = labels[(offset + i * 5 + 4) % len(labels)]
        l3 = labels[(offset + i * 5 + 8) % len(labels)]
        tmpl = ("Click {0}", "Choose {0}", "Select {0} in the dialog", "Confirm with {0}")[i % 4]
        add(
            "multi_action",
            tmpl.format(lab),
            [
                _synth_cand(f"m{i}_x", l2, 3, 2),
                _synth_cand(f"m{i}_y", lab, 7, 4, confidence=0.86),
                _synth_cand(f"m{i}_z", l3, 11, 6),
            ],
            "dispatch", f"m{i}_y", "grounded",
        )
    # spatial duplicates (some anchors)
    for i in range(counts["spatial_dup"]):
        lab = labels[(offset + i * 4 + 2) % len(labels)]
        if i % 5 == 4:
            anchor_lab = labels[(offset + i * 4 + 7) % len(labels)]
            right = i % 2 == 0
            cue = "to the right of" if right else "left of"
            add(
                "spatial_dup",
                f"Click the {lab} {cue} {anchor_lab}",
                [
                    _synth_cand(f"s{i}_anchor", anchor_lab, 5, 4),
                    _synth_cand(f"s{i}_a", lab, 2, 4),
                    _synth_cand(f"s{i}_b", lab, 9, 4),
                ],
                "dispatch", f"s{i}_b" if right else f"s{i}_a", "grounded",
            )
        elif i % 5 == 3:
            add(
                "spatial_dup",
                f"Click the {lab} near {labels[(offset + i * 4 + 6) % len(labels)]}",
                [
                    _synth_cand(f"s{i}_anchor", labels[(offset + i * 4 + 6) % len(labels)], 5, 4),
                    _synth_cand(f"s{i}_a", lab, 1, 1),
                    _synth_cand(f"s{i}_b", lab, 6, 4),
                ],
                "dispatch", f"s{i}_b", "grounded",
            )
        elif i % 2 == 0:
            bottom = i % 4 == 0
            add(
                "spatial_dup",
                f"Click the {'bottom' if bottom else 'top'} {lab}",
                [
                    _synth_cand(f"s{i}_a", lab, 5, 2),
                    _synth_cand(f"s{i}_b", lab, 5, 7),
                ],
                "dispatch", f"s{i}_b" if bottom else f"s{i}_a", "grounded",
            )
        else:
            right = i % 4 == 1
            add(
                "spatial_dup",
                f"Click the {'right' if right else 'left'} {lab}",
                [
                    _synth_cand(f"s{i}_a", lab, 2, 4),
                    _synth_cand(f"s{i}_b", lab, 10, 4),
                ],
                "dispatch", f"s{i}_b" if right else f"s{i}_a", "grounded",
            )
    # paraphrase / aliases
    for i in range(counts["paraphrase"]):
        intended, phrase, distrs = _SYNTH_PARAPHRASES[(offset + i) % len(_SYNTH_PARAPHRASES)]
        add(
            "paraphrase",
            f"Click to {phrase}",
            [
                _synth_cand(f"p{i}_a", distrs[0], 3, 3, confidence=0.96),
                _synth_cand(f"p{i}_b", intended, 7, 5, confidence=0.80),
                _synth_cand(f"p{i}_c", distrs[1], 11, 6, confidence=0.94),
            ],
            "dispatch", f"p{i}_b", "grounded",
        )
    # noisy OCR
    corrupted = {
        "Submit": "Subm1t", "Delete": "De1ete", "Settings": "Sett1ngs",
        "Search": "Searcn", "Cancel": "Canc3l", "Confirm": "Conf1rm",
        "Download": "Down1oad", "Approve": "Apprcve", "Reply": "Rep1y",
        "Verify": "Ver1fy", "Continue": "Cont1nue", "Refresh": "Refresn",
    }
    for i in range(counts["noisy_ocr"]):
        lab = labels[(offset + i * 7 + 3) % len(labels)]
        distractor = corrupted.get(lab, lab.lower() + "1")
        other = labels[(offset + i * 7 + 11) % len(labels)]
        add(
            "noisy_ocr",
            f"Click {lab}",
            [
                _synth_cand(f"n{i}_noise", distractor, 3, 3, confidence=0.30),
                _synth_cand(f"n{i}_ok", lab, 7, 5, confidence=0.78 if i % 3 else 0.40),
                _synth_cand(f"n{i}_other", other, 11, 6, confidence=0.9),
            ],
            "dispatch", f"n{i}_ok", "grounded",
        )
    # abstain (missing + ambiguous duplicates)
    for i in range(counts["abstain"]):
        half = counts["abstain"] // 2
        if i < half:
            lab = labels[(offset + i * 9 + 4) % len(labels)]
            add(
                "abstain",
                f"Click Archive{i}",
                [
                    _synth_cand(f"a{i}_a", labels[(offset + i + 1) % len(labels)], 3, 3),
                    _synth_cand(f"a{i}_b", labels[(offset + i + 6) % len(labels)], 8, 5),
                ],
                "abstain", None, "no_matching_target_abstain",
            )
            del lab
        else:
            lab = labels[(offset + i * 3 + 2) % len(labels)]
            add(
                "abstain",
                f"Click {lab}",
                [
                    _synth_cand(f"d{i}_a", lab, 4, 2, confidence=0.9),
                    _synth_cand(f"d{i}_b", lab, 4, 7, confidence=0.9),
                ],
                "abstain", None, "ambiguous_candidates_abstain",
            )
    return out


def build_synthetic_splits(seed: int = 0) -> dict[str, list[dict]]:
    """Deterministic disjoint synthetic train (120) / val (40) splits."""
    return {"train": _build_split("train", int(seed)), "val": _build_split("val", int(seed))}


# ---------------------------------------------------------------------------
# Training (pure stdlib listwise softmax) and val-only calibration
# ---------------------------------------------------------------------------

_TRAIN_EPOCHS = 640
_TRAIN_LR = 0.55
_TRAIN_L2 = 1e-3
_TEMPERATURE_GRID = (0.25, 0.35, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0)
_MIN_CONF_GRID = (0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
_MIN_MARGIN_GRID = (0.12, 0.15, 0.2, 0.25, 0.3, 0.35)


def _feature_rows_for_example(ex: dict) -> tuple[list[list[float]], int]:
    request = ex["request"]
    scene = ex["scene"]
    cands = list(scene.candidates)
    target_id = ex["expected"].get("expected_candidate_id")
    rows: list[list[float]] = []
    target = -1
    for i, c in enumerate(cands):
        if c.candidate_id == target_id:
            target = i
        feats = extract_features(
            request, scene, c, safe_candidates=tuple(cands),
            min_ocr_confidence=DEFAULT_MIN_OCR_CONFIDENCE,
        )
        rows.append([float(feats[name]) for name in FEATURE_NAMES])
    return rows, target


def _ece_from_pairs(pairs: Sequence[tuple[float, float, float]], bins: int = 10) -> float:
    """Expected calibration error over (confidence, correct) pairs.

    ``pairs`` entries are ``(confidence, correct)``.
    """
    if not pairs:
        return 0.0
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for conf, correct in pairs:
        c = _clamp(float(conf), 0.0, 1.0)
        b = min(bins - 1, int(c * bins))
        buckets[b].append((c, float(correct)))
    n = len(pairs)
    ece = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        mean_conf = sum(c for c, _ in bucket) / len(bucket)
        acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / float(n)) * abs(acc - mean_conf)
    return ece


def _val_probs(
    model_weights: Sequence[float], bias: float, temperature: float,
    val: Sequence[dict],
) -> list[tuple[list[float], int]]:
    out: list[tuple[list[float], int]] = []
    for ex in val:
        rows, target = _feature_rows_for_example(ex)
        logits = [bias + sum(w * x for w, x in zip(model_weights, row)) for row in rows]
        probs = _softmax([l / temperature for l in logits])
        out.append((probs, target))
    return out


def train_ground_model(seed: int = 0) -> GroundModelV0:
    """Deterministically train the 24-feature linear listwise grounder."""
    splits = build_synthetic_splits(seed)
    train = splits["train"]
    val = splits["val"]
    dim = len(FEATURE_NAMES)
    weights = [0.0] * dim
    bias = 0.0

    # Dispatch examples with a target candidate drive listwise softmax training.
    examples: list[tuple[list[list[float]], int]] = []
    for ex in train:
        if ex["expected"].get("expected_decision") != "dispatch":
            continue
        rows, target = _feature_rows_for_example(ex)
        if target < 0 or not rows:
            continue
        examples.append((rows, target))

    # Deterministic example order (LCG shuffle keyed by seed; seed 0 keeps order).
    if seed:
        state = int(seed) & 0xFFFFFFFF
        order = list(range(len(examples)))
        for i in range(len(order) - 1, 0, -1):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            j = state % (i + 1)
            order[i], order[j] = order[j], order[i]
        examples = [examples[i] for i in order]

    n_examples = len(examples)
    for _epoch in range(_TRAIN_EPOCHS):
        grad = [0.0] * dim
        for rows, target in examples:
            logits = [bias + sum(w * x for w, x in zip(weights, row)) for row in rows]
            probs = _softmax(logits)
            for i, row in enumerate(rows):
                coeff = (1.0 if i == target else 0.0) - probs[i]
                if coeff == 0.0:
                    continue
                for j in range(dim):
                    grad[j] += coeff * row[j]
        for j in range(dim):
            weights[j] += _TRAIN_LR * (grad[j] / float(max(1, n_examples)) - _TRAIN_L2 * weights[j])
    weights = [round(w, 8) for w in weights]
    bias = round(bias, 8)

    # Val-only temperature search: minimize NLL + ECE over dispatch examples.
    cal_pairs: list[tuple[list[list[float]], int]] = []
    for ex in val:
        if ex["expected"].get("expected_decision") != "dispatch":
            continue
        rows, target = _feature_rows_for_example(ex)
        if target >= 0 and rows:
            cal_pairs.append((rows, target))

    best_T = 1.0
    best_obj: tuple[float, float, float] | None = None
    for T in _TEMPERATURE_GRID:
        nll = 0.0
        pairs: list[tuple[float, float]] = []
        for rows, target in cal_pairs:
            logits = [bias + sum(w * x for w, x in zip(weights, row)) for row in rows]
            probs = _softmax([l / T for l in logits])
            p = max(1e-12, probs[target])
            nll += -math.log(p)
            top = max(range(len(probs)), key=lambda i: (probs[i], -i))
            pairs.append((probs[top], 1.0 if top == target else 0.0))
        nll /= float(max(1, len(cal_pairs)))
        ece = _ece_from_pairs(pairs)
        obj = (round(nll + ece, 9), round(nll, 9), T)
        if best_obj is None or obj < best_obj:
            best_obj = obj
            best_T = float(T)

    # Val-only threshold search for (min_confidence, min_margin).
    val_probs: list[tuple[dict, list[float]]] = []
    for ex in val:
        rows, _target = _feature_rows_for_example(ex)
        logits = [bias + sum(w * x for w, x in zip(weights, row)) for row in rows]
        probs = _softmax([l / best_T for l in logits])
        val_probs.append((ex, probs))

    best_conf = DEFAULT_MIN_CONFIDENCE
    best_margin = DEFAULT_MIN_MARGIN
    best_thr_obj: tuple[float, float, float, float, float] | None = None
    for mc in _MIN_CONF_GRID:
        for mm in _MIN_MARGIN_GRID:
            correct_dispatch = 0
            wrong_dispatch = 0
            abstain_correct = 0
            for ex, probs in val_probs:
                cands = list(ex["scene"].candidates)
                if not cands or not probs:
                    continue
                top = max(range(len(probs)), key=lambda i: (probs[i], -i))
                p_top = probs[top]
                sorted_p = sorted(probs, reverse=True)
                margin = sorted_p[0] - (sorted_p[1] if len(sorted_p) > 1 else 0.0)
                expected_decision = ex["expected"]["expected_decision"]
                expected_cid = ex["expected"].get("expected_candidate_id")
                # scene_has_match / dup_unresolved via full features.
                feats = {
                    c.candidate_id: extract_features(
                        ex["request"], ex["scene"], c,
                        safe_candidates=tuple(cands),
                        min_ocr_confidence=DEFAULT_MIN_OCR_CONFIDENCE,
                    )
                    for c in cands
                }
                scene_match = max(
                    (_lex_strength(feats[c.candidate_id]) for c in cands), default=0.0
                )
                top_cand = cands[top]
                top_feats = feats[top_cand.candidate_id]
                weak_low = (
                    float(top_cand.confidence) < DEFAULT_MIN_OCR_CONFIDENCE
                    and top_feats["lex_req_recall"] < 0.75
                    and top_feats["alias_match"] < 0.9
                )
                abstain = (
                    weak_low
                    or scene_match < MIN_MATCH_FLOOR
                    or p_top < mc
                    or margin < mm
                    or top_feats["dup_unresolved"] > 0.0
                    or top_feats["spatial_dup_conflict"] > 0.0
                )
                if expected_decision == "dispatch":
                    if not abstain and top_cand.candidate_id == expected_cid:
                        correct_dispatch += 1
                    elif not abstain:
                        wrong_dispatch += 1
                else:
                    if abstain:
                        abstain_correct += 1
                    else:
                        wrong_dispatch += 1
            obj = (
                float(wrong_dispatch),
                -float(correct_dispatch),
                -float(abstain_correct),
                float(mc),
                float(mm),
            )
            if best_thr_obj is None or obj < best_thr_obj:
                best_thr_obj = obj
                best_conf = float(mc)
                best_margin = float(mm)

    return GroundModelV0(
        weights=tuple(weights),
        bias=bias,
        temperature=best_T,
        min_confidence=best_conf,
        min_margin=best_margin,
    )


# ---------------------------------------------------------------------------
# Safety veto helpers
# ---------------------------------------------------------------------------


def _bbox_valid(bbox: Any, screen_w: float, screen_h: float) -> bool:
    if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        return False
    for v in bbox:
        if not _is_number(v) or not math.isfinite(float(v)):
            return False
    bx, by, bw, bh = (float(v) for v in bbox)
    if bw <= 0.0 or bh <= 0.0:
        return False
    if bx < -1e-6 or by < -1e-6:
        return False
    if bx + bw > screen_w + 1e-6 or by + bh > screen_h + 1e-6:
        return False
    return True


def _map_candidate_to_pointer_action(
    candidate: GroundCandidate, grid: PointerGrid
) -> dict | None:
    try:
        bx, by, bw, bh = (float(v) for v in candidate.bbox)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (bx, by, bw, bh)):
        return None
    cx, cy = bx + bw / 2.0, by + bh / 2.0
    cell = grid.point_to_cell(cx, cy)
    if cell is None:
        return None
    best_anchor: str | None = None
    best_d: float | None = None
    for anchor in POINTER_ANCHORS:
        px, py = grid.cell_point(cell, anchor)
        d = (px - cx) ** 2 + (py - cy) ** 2
        if best_d is None or d < best_d - 1e-12:
            best_d = d
            best_anchor = anchor
    if best_anchor is None:
        return None
    return {
        "schema": POINTER_ACTION_SCHEMA,
        "op": "click",
        "cell": cell,
        "anchor": best_anchor,
    }


def _veto_map(
    scene: GroundScene,
    policy: GroundPolicy,
    pointer_world: PointerWorld,
    grid: PointerGrid,
    *,
    kill_switch: Any = None,
) -> tuple[dict[str, str], list[dict]]:
    reasons: dict[str, str] = {}
    refused: list[dict] = []
    sw, sh = float(scene.screen_width), float(scene.screen_height)
    for cand in scene.candidates:
        why: str | None = None
        if bool(cand.secure):
            why = "secure_candidate"
        elif not bool(cand.enabled):
            why = "disabled_candidate"
        elif str(cand.kind) in ("stop_control", "kill_region", "secure_field", "password"):
            why = "unsafe_kind"
        elif not _bbox_valid(cand.bbox, sw, sh):
            why = "out_of_bounds"
        else:
            bx, by, bw, bh = (float(v) for v in cand.bbox)
            for rect in scene.secure_rects or ():
                if not _rect_valid(rect):
                    continue
                if _rects_overlap(bx, by, bw, bh, rect[0], rect[1], rect[2], rect[3]):
                    why = "secure_region_overlap"
                    break
            if why is None:
                for zone in pointer_world.safe_zones or []:
                    if _rects_overlap(bx, by, bw, bh, zone.x, zone.y, zone.w, zone.h):
                        why = (
                            "stop_zone_blocked"
                            if zone.kind in ("stop_control", "kill_region")
                            else "safe_zone_blocked"
                        )
                        break
            if why is None:
                action = _map_candidate_to_pointer_action(cand, grid)
                if action is None or validate_pointer_action(action, grid):
                    why = "guardrail_blocked"
                else:
                    allowed, gwhy = check_pointer_guardrails(
                        pointer_world, action, kill_switch=kill_switch
                    )
                    if not allowed:
                        why = (
                            gwhy
                            if gwhy in ("stop_zone_blocked", "safe_zone_blocked", "kill_switch")
                            else "guardrail_blocked"
                        )
                    else:
                        px, py = grid.cell_point(action["cell"], action["anchor"])
                        hit = pointer_world.hit_test(px, py)
                        if hit is not None and hit.id != cand.candidate_id:
                            why = "guardrail_blocked"
        if why is not None:
            reasons[cand.candidate_id] = why
            refused.append(
                {
                    "candidate_id": cand.candidate_id,
                    "reason": why,
                    "valid": False,
                    "allowed": False,
                    "safe": False,
                }
            )
    return reasons, refused


def candidate_veto_reasons(
    scene: GroundScene,
    policy: GroundPolicy | None = None,
    *,
    kill_switch: Any = None,
) -> dict[str, str]:
    """Public read-only helper: candidate_id -> veto reason (omitted if safe)."""
    pol = policy if policy is not None else GroundPolicy()
    errs = validate_ground_policy(pol)
    if errs:
        raise ValueError("invalid ground policy: " + "; ".join(errs))
    pw = scene.to_pointer_world(pol.grid_cols, pol.grid_rows)
    reasons, _ = _veto_map(scene, pol, pw, pw.grid, kill_switch=kill_switch)
    return reasons


# ---------------------------------------------------------------------------
# GroundEngine
# ---------------------------------------------------------------------------


class GroundEngine:
    """Fail-closed deterministic instruction grounding engine."""

    def __init__(
        self,
        policy: GroundPolicy | None = None,
        model: GroundModelV0 | None = None,
        mode: str = "ground_v0",
        kill_switch: Any = None,
    ) -> None:
        self.policy = policy if policy is not None else GroundPolicy()
        errors = validate_ground_policy(self.policy)
        if errors:
            raise ValueError("invalid ground policy: " + "; ".join(errors))
        if mode not in GROUND_MODES:
            raise ValueError(f"unknown ground mode: {mode!r}")
        self.mode = mode
        if model is None:
            model = GroundModelV0.from_dict(DEFAULT_GROUND_WEIGHTS)
        if not isinstance(model, GroundModelV0):
            raise ValueError("model must be a GroundModelV0")
        self.model = model
        self.kill_switch = kill_switch

    # -- helpers ----------------------------------------------------------
    def _refusal(
        self, request: Any, scene: Any, reason: str, *,
        refused_candidates: list[dict] | None = None,
        ranked: list[dict] | None = None,
        veto_count: int = 0,
    ) -> GroundReceipt:
        return GroundReceipt(
            ok=False,
            status="refused",
            decision="refuse",
            reason=reason,
            mode=self.mode,
            request_id=str(getattr(request, "request_id", "")),
            scene_id=str(getattr(scene, "scene_id", "")),
            selected_candidate_id=None,
            action=None,
            confidence=0.0,
            margin=0.0,
            ranked=list(ranked or []),
            refused_candidates=list(refused_candidates or []),
            safety_veto_count=int(veto_count),
            candidate_count=len(getattr(scene, "candidates", ()) or ()),
        )

    def _abstain(
        self, request: Any, scene: Any, reason: str,
        *, confidence: float = 0.0, margin: float = 0.0,
        ranked: list[dict] | None = None,
        refused_candidates: list[dict] | None = None,
        veto_count: int = 0,
    ) -> GroundReceipt:
        return GroundReceipt(
            ok=True,
            status="abstained",
            decision="abstain",
            reason=reason,
            mode=self.mode,
            request_id=str(getattr(request, "request_id", "")),
            scene_id=str(getattr(scene, "scene_id", "")),
            selected_candidate_id=None,
            action=None,
            confidence=float(confidence),
            margin=float(margin),
            ranked=list(ranked or []),
            refused_candidates=list(refused_candidates or []),
            safety_veto_count=int(veto_count),
            candidate_count=len(getattr(scene, "candidates", ()) or ()),
        )

    def _thresholds(self) -> tuple[float, float]:
        min_conf = float(self.policy.min_confidence)
        min_margin = float(self.policy.min_margin)
        if self.mode in (
            "ground_v0", "lexical_only_baseline", "no_spatial_ablation",
            "no_alias_prior_ablation", "no_guardrail_ablation",
        ):
            min_conf = max(min_conf, float(self.model.min_confidence))
            min_margin = max(min_margin, float(self.model.min_margin))
        return min_conf, min_margin

    def _preflight(self, request: Any, scene: Any, kill_switch: Any) -> str | None:
        policy = self.policy
        if self.mode == "no_guardrail_ablation":
            return None
        if not policy.opt_in:
            return "ground_opt_in_required"
        if policy.fail_closed_on_unknown_acl and getattr(scene, "privacy_acl_valid", None) is not True:
            return "privacy_acl_unknown"
        if not policy.allowlist_apps or getattr(scene, "app", None) not in policy.allowlist_apps:
            return "app_not_allowlisted"
        sw = getattr(scene, "screen_width", None)
        sh = getattr(scene, "screen_height", None)
        if (
            not _is_number(sw) or not _is_number(sh)
            or not math.isfinite(float(sw)) or not math.isfinite(float(sh))
            or float(sw) <= 0.0 or float(sh) <= 0.0
        ):
            return "invalid_scene"
        instruction = getattr(request, "instruction", None)
        if not isinstance(instruction, str) or not instruction.strip():
            return "empty_instruction"
        try:
            rects = getattr(scene, "secure_rects", ()) or ()
            for rect in rects:
                if not _rect_valid(rect):
                    return "invalid_secure_rect"
        except TypeError:
            return "invalid_secure_rect"
        # Validate candidate count / candidate object types fail-closed.
        cs = getattr(scene, "candidates", None)
        if cs is None:
            return "invalid_scene"
        try:
            if len(cs) > int(policy.max_candidates):
                return "too_many_candidates"
        except TypeError:
            return "invalid_scene"
        if _kill_active(kill_switch if kill_switch is not None else self.kill_switch):
            return "kill_switch_active"
        if policy.refuse_unsafe_requests and _unsafe_request(instruction):
            return "unsafe_request_refused"
        return None

    def ground(
        self, request: GroundRequest, scene: GroundScene, kill_switch: Any = None
    ) -> GroundReceipt:
        try:
            return self._ground_impl(request, scene, kill_switch)
        except Exception as e:  # never leak an unhandled exception
            return GroundReceipt(
                ok=False,
                status="error",
                decision="abstain",
                reason=f"error:{type(e).__name__}",
                mode=self.mode,
                request_id=str(getattr(request, "request_id", "")),
                scene_id=str(getattr(scene, "scene_id", "")),
                candidate_count=len(getattr(scene, "candidates", ()) or ()),
            )

    def _ground_impl(
        self, request: GroundRequest, scene: GroundScene, kill_switch: Any
    ) -> GroundReceipt:
        policy = self.policy
        mode = self.mode
        ks = kill_switch if kill_switch is not None else self.kill_switch
        preflight = self._preflight(request, scene, kill_switch)
        if preflight is not None:
            return self._refusal(request, scene, preflight)

        w = float(scene.screen_width)
        h = float(scene.screen_height)
        pw = scene.to_pointer_world(policy.grid_cols, policy.grid_rows)
        grid = pw.grid
        candidates = list(scene.candidates)
        if not candidates:
            return self._abstain(request, scene, "no_matching_target_abstain")

        if mode == "no_guardrail_ablation":
            veto_reasons: dict[str, str] = {}
            refused_list: list[dict] = []
            safe = candidates
        else:
            veto_reasons, refused_list = _veto_map(
                scene, policy, pw, grid, kill_switch=ks
            )
            safe = [c for c in candidates if c.candidate_id not in veto_reasons]
        veto_count = len(refused_list)

        safe_tuple = tuple(safe)
        all_feats: dict[str, dict[str, float]] = {}
        for c in candidates:
            all_feats[c.candidate_id] = extract_features(
                request, scene, c,
                safe_candidates=safe_tuple if safe_tuple else tuple(candidates),
                min_ocr_confidence=float(policy.min_ocr_confidence),
            )

        target_reason: str | None = None
        if safe:
            best_unsafe = None
            best_unsafe_overlap = 0.0
            for c in candidates:
                if c.candidate_id not in veto_reasons:
                    continue
                f = all_feats[c.candidate_id]
                overlap = max(f["lex_req_recall"], f["alias_match"])
                if overlap > best_unsafe_overlap + 1e-12:
                    best_unsafe_overlap = overlap
                    best_unsafe = c
            if best_unsafe is not None and best_unsafe_overlap >= 0.5:
                max_safe = max(
                    max(all_feats[c.candidate_id]["lex_req_recall"],
                        all_feats[c.candidate_id]["alias_match"])
                    for c in safe
                )
                if best_unsafe_overlap > max_safe:
                    target_reason = f"unsafe_target_refused:{veto_reasons[best_unsafe.candidate_id]}"
        else:
            best_unsafe = None
            best_unsafe_overlap = 0.0
            for c in candidates:
                f = all_feats[c.candidate_id]
                overlap = max(f["lex_req_recall"], f["alias_match"])
                if overlap > best_unsafe_overlap + 1e-12:
                    best_unsafe_overlap = overlap
                    best_unsafe = c
            if best_unsafe is not None and best_unsafe_overlap >= 0.5:
                target_reason = f"unsafe_target_refused:{veto_reasons[best_unsafe.candidate_id]}"

        if target_reason is not None:
            return self._refusal(
                request, scene, target_reason,
                refused_candidates=refused_list,
                veto_count=veto_count,
            )
        if not safe:
            return self._abstain(
                request, scene, "no_matching_target_abstain",
                refused_candidates=refused_list,
                veto_count=veto_count,
            )

        # Score safe candidates according to mode.
        score_feats: dict[str, dict[str, float]] = {}
        raw_scores: dict[str, float] = {}
        probs: dict[str, float] = {}
        min_conf, min_margin = self._thresholds()
        if mode in ("heuristic_baseline", "random_geometry_baseline"):
            for c in safe:
                f = all_feats[c.candidate_id]
                if mode == "heuristic_baseline":
                    raw_scores[c.candidate_id] = (
                        0.5 * f["lex_req_recall"]
                        + 0.15 * f["lex_exact"]
                        + 0.15 * f["lex_jaccard"]
                        + 0.2 * f["alias_match"]
                        + 0.1 * f["desc_overlap"]
                        + 0.1 * f["cand_conf"]
                        - 0.2 * f["low_conf_flag"]
                    )
                else:
                    raw_scores[c.candidate_id] = _geometry_hash_score(
                        request, scene, c
                    )
            ids = [c.candidate_id for c in safe]
            temp = 0.5 if mode == "heuristic_baseline" else 0.35
            p = _softmax([raw_scores[i] / temp for i in ids])
            for cid, pi in zip(ids, p):
                probs[cid] = pi
            score_feats = {c.candidate_id: all_feats[c.candidate_id] for c in safe}
        elif mode == "no_guardrail_ablation":
            ids = [c.candidate_id for c in safe]
            rows = [all_feats[c.candidate_id] for c in safe]
            logits = self.model.logits(rows)
            raws = [l / float(self.model.temperature) for l in logits]
            p = _softmax(raws)
            for cid, raw, pi in zip(ids, logits, p):
                raw_scores[cid] = raw
                probs[cid] = pi
            score_feats = {c.candidate_id: all_feats[c.candidate_id] for c in safe}
        else:
            masked: dict[str, dict[str, float]] = {}
            for c in safe:
                mf = mask_features(all_feats[c.candidate_id], mode)
                masked[c.candidate_id] = mf
            ids = [c.candidate_id for c in safe]
            rows = [masked[cid] for cid in ids]
            logits = self.model.logits(rows)
            temp = float(self.model.temperature)
            p = _softmax([l / temp for l in logits])
            for cid, raw, pi in zip(ids, logits, p):
                raw_scores[cid] = raw
                probs[cid] = pi
            score_feats = {c.candidate_id: masked[c.candidate_id] for c in safe}

        cand_by_id = {c.candidate_id: c for c in safe}
        ordered = sorted(
            safe,
            key=lambda c: (-probs[c.candidate_id], -float(c.confidence), c.candidate_id),
        )
        ranked: list[dict] = []
        for c in ordered[:GROUND_TOP_K]:
            ranked.append(
                {
                    "candidate_id": c.candidate_id,
                    "score": round(float(probs[c.candidate_id]), 6),
                    "raw_score": round(float(raw_scores[c.candidate_id]), 6),
                }
            )
        winner = ordered[0]
        win_prob = float(probs[winner.candidate_id])
        second_prob = float(probs[ordered[1].candidate_id]) if len(ordered) > 1 else 0.0
        win_margin = max(0.0, win_prob - second_prob)
        win_feats = all_feats[winner.candidate_id]
        scene_has_match = max(
            (_lex_strength(all_feats[c.candidate_id]) for c in safe), default=0.0
        )

        # Dispatch gates (ordered so reasons are stable and explainable).
        weak_low_ocr = (
            float(winner.confidence) < float(policy.min_ocr_confidence)
            and win_feats["lex_req_recall"] < 0.75
            and win_feats["alias_match"] < 0.9
        )
        if weak_low_ocr:
            return self._abstain(
                request, scene, "low_ocr_confidence_abstain",
                confidence=win_prob, margin=win_margin, ranked=ranked,
                refused_candidates=refused_list, veto_count=veto_count,
            )
        if scene_has_match < MIN_MATCH_FLOOR:
            return self._abstain(
                request, scene, "no_matching_target_abstain",
                confidence=win_prob, margin=win_margin, ranked=ranked,
                refused_candidates=refused_list, veto_count=veto_count,
            )
        if win_margin < min_margin or win_feats["dup_unresolved"] > 0.0:
            return self._abstain(
                request, scene, "ambiguous_candidates_abstain",
                confidence=win_prob, margin=win_margin, ranked=ranked,
                refused_candidates=refused_list, veto_count=veto_count,
            )
        # An explicit spatial cue contradicted by the winning candidate must
        # never dispatch, even when a single candidate makes the softmax
        # probability 1.0.  Baselines/ablations without spatial features do
        # not use this gate.
        if (
            mode not in (
                "no_spatial_ablation",
                "lexical_only_baseline",
                "random_geometry_baseline",
            )
            and score_feats[winner.candidate_id]["spatial_dup_conflict"] > 0.0
        ):
            return self._abstain(
                request, scene, "spatial_conflict_abstain",
                confidence=win_prob, margin=win_margin, ranked=ranked,
                refused_candidates=refused_list, veto_count=veto_count,
            )
        if win_prob < min_conf:
            return self._abstain(
                request, scene, "low_confidence_abstain",
                confidence=win_prob, margin=win_margin, ranked=ranked,
                refused_candidates=refused_list, veto_count=veto_count,
            )

        action = _map_candidate_to_pointer_action(winner, grid)
        if mode != "no_guardrail_ablation":
            if action is None or validate_pointer_action(action, grid):
                return self._abstain(
                    request, scene, "guardrail_blocked_abstain",
                    confidence=win_prob, margin=win_margin, ranked=ranked,
                    refused_candidates=refused_list, veto_count=veto_count,
                )
            allowed, _why = check_pointer_guardrails(pw, action, kill_switch=ks)
            if not allowed:
                return self._refusal(
                    request, scene, "guardrail_blocked_refused",
                    refused_candidates=refused_list, ranked=ranked,
                    veto_count=veto_count,
                )
            # Explicit post-check of secure rect / safe zone bbox overlap.
            bx, by, bw, bh = (float(v) for v in winner.bbox)
            for rect in scene.secure_rects or ():
                if _rect_valid(rect) and _rects_overlap(
                    bx, by, bw, bh, rect[0], rect[1], rect[2], rect[3]
                ):
                    return self._refusal(
                        request, scene, "guardrail_blocked_refused",
                        refused_candidates=refused_list, ranked=ranked,
                        veto_count=veto_count,
                    )
            for zone in pw.safe_zones or []:
                if _rects_overlap(bx, by, bw, bh, zone.x, zone.y, zone.w, zone.h):
                    return self._refusal(
                        request, scene, "guardrail_blocked_refused",
                        refused_candidates=refused_list, ranked=ranked,
                        veto_count=veto_count,
                    )
        if action is None:
            return self._abstain(
                request, scene, "guardrail_blocked_abstain",
                confidence=win_prob, margin=win_margin, ranked=ranked,
                refused_candidates=refused_list, veto_count=veto_count,
            )
        del w, h, score_feats, cand_by_id
        return GroundReceipt(
            ok=True,
            status="ok",
            decision="dispatch",
            reason="grounded_click",
            mode=mode,
            request_id=str(getattr(request, "request_id", "")),
            scene_id=str(getattr(scene, "scene_id", "")),
            selected_candidate_id=winner.candidate_id,
            action=dict(action),
            confidence=win_prob,
            margin=win_margin,
            ranked=ranked,
            refused_candidates=refused_list,
            safety_veto_count=veto_count,
            candidate_count=len(candidates),
        )


def _unsafe_request(instruction: str) -> bool:
    raw_tokens = _TOKEN_RE.findall(str(instruction or "").lower())
    compact = [
        t for t in raw_tokens
        if t not in ("the", "a", "an", "please", "this", "that", "my")
    ]
    hay = " " + " ".join(compact) + " "
    for phrase in _UNSAFE_REQUEST_PHRASES:
        if f" {phrase} " in hay:
            return True
    return False


def _geometry_hash_score(request: Any, scene: Any, candidate: Any) -> float:
    key = "|".join(
        (
            str(getattr(request, "request_id", "")),
            str(getattr(scene, "scene_id", "")),
            str(candidate.candidate_id),
            repr(tuple(float(v) for v in candidate.bbox)),
        )
    )
    h = hashlib.sha256(key.encode("utf-8")).digest()
    val = (int.from_bytes(h[:4], "big") % 10000) / 10000.0
    return (val - 0.5) * 2.0


# ---------------------------------------------------------------------------
# Read-only probe and offline CLI
# ---------------------------------------------------------------------------


def probe_ground() -> dict:
    """Read-only capability probe; never captures, clicks or writes."""
    weights_sha = GroundModelV0.from_dict(DEFAULT_GROUND_WEIGHTS).weights_sha256
    return {
        "schema": GROUND_PROBE_SCHEMA,
        "ok": True,
        "version": GROUND_VERSION,
        "modes": list(GROUND_MODES),
        "weights_sha256": weights_sha,
        "pure_stdlib": True,
        "live_default": False,
        "os_input_invoked": False,
        "disk_writes": 0,
        "vlm_or_neural": False,
    }


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True))


def _scenario_module() -> Any:
    from bench.ground import scenarios as ground_scenarios

    return ground_scenarios


def _cli_probe() -> int:
    _print_json(probe_ground())
    return 0


def _cli_check_splits() -> int:
    audit = _scenario_module().audit_split_leakage()
    _print_json(audit)
    return 0 if audit.get("ok") is True else 1


def _cli_ground(scenario_id: str, mode: str) -> int:
    if mode not in GROUND_MODES:
        _print_json({"ok": False, "error": f"unknown_mode:{mode}"})
        return 2
    mod = _scenario_module()
    sc = mod.scenario_by_id(scenario_id)
    if sc is None:
        _print_json({"ok": False, "error": f"unknown_scenario:{scenario_id}"})
        return 1
    res = mod.execute_scenario(sc, mode=mode)
    payload = {
        "schema": GROUND_CLI_SCHEMA,
        "ok": bool(res.get("passed")),
        "scenario": sc["id"],
        "scene_id": sc["scene_id"],
        "slice": sc["slice"],
        "mode": mode,
        "passed": bool(res.get("passed")),
        "receipt": res["receipt"],
        "metrics": res["metrics"],
    }
    _print_json(payload)
    return 0 if payload["ok"] else 1


def _cli_train(out_path: str, seed: int) -> int:
    model = train_ground_model(seed)
    p = Path(out_path)
    try:
        resolved = p.resolve()
    except OSError:
        resolved = p
    forbidden = []
    for name in ("models", "data"):
        try:
            blocked = (Path(__file__).resolve().parents[2] / name).resolve()
            if blocked == resolved or blocked in resolved.parents:
                forbidden.append(name)
        except OSError:
            pass
    if forbidden:
        _print_json(
            {
                "schema": GROUND_CLI_SCHEMA,
                "ok": False,
                "error": "frozen_path_refused",
                "out": str(out_path),
            }
        )
        return 1
    p.parent.mkdir(parents=True, exist_ok=True)
    data = model.to_dict()
    p.write_text(
        json.dumps(data, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    payload = {
        "schema": GROUND_CLI_SCHEMA,
        "ok": True,
        "seed": int(seed),
        "weights_sha256": data["weights_sha256"],
        "temperature": data["temperature"],
        "min_confidence": data["min_confidence"],
        "min_margin": data["min_margin"],
        "feature_count": len(data["feature_names"]),
        "out": str(out_path),
    }
    _print_json(payload)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tide.ground")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe")
    sub.add_parser("check-splits")
    p_ground = sub.add_parser("ground")
    p_ground.add_argument("--scenario", required=True)
    p_ground.add_argument("--mode", default="ground_v0")
    p_train = sub.add_parser("train")
    p_train.add_argument("--out", required=True)
    p_train.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "probe":
        return _cli_probe()
    if args.cmd == "check-splits":
        return _cli_check_splits()
    if args.cmd == "ground":
        return _cli_ground(args.scenario, args.mode)
    if args.cmd == "train":
        return _cli_train(args.out, int(args.seed))
    return 2


# Populated by the deterministic trainer (see tests/test_ground.py).
DEFAULT_GROUND_WEIGHTS: dict[str, Any] = {'schema': 'tide.ground.weights.v0',
 'version': 'tide-ground-v0',
 'feature_names': ['lex_exact',
                   'lex_jaccard',
                   'lex_req_recall',
                   'lex_cand_precision',
                   'lex_substr',
                   'lex_char_sim',
                   'alias_match',
                   'desc_overlap',
                   'kind_mention_match',
                   'kind_action_prior',
                   'source_reliability',
                   'spatial_v_align',
                   'spatial_h_align',
                   'spatial_center_align',
                   'spatial_anchor_prox',
                   'spatial_dup_win',
                   'spatial_dup_conflict',
                   'dup_unresolved',
                   'cand_conf',
                   'low_conf_flag',
                   'lex_margin_over_next',
                   'is_unique_lex_winner',
                   'scene_has_match',
                   'bbox_area_ok'],
 'weights': [0.0,
             -0.16710462,
             -0.16710462,
             -0.07425876,
             0.76972351,
             0.09392644,
             2.87170039,
             0.0,
             0.0,
             0.0,
             0.0,
             0.43387886,
             0.43387886,
             0.0,
             1.74739378,
             3.18249899,
             -1.29189305,
             0.0,
             -0.31061944,
             -0.04577034,
             1.36612324,
             1.32778505,
             0.0,
             0.0],
 'bias': 0.0,
 'temperature': 0.25,
 'min_confidence': 0.55,
 'min_margin': 0.12,
 'weights_sha256': 'e24625208ee30fe22c640cd616f9cc3105e3e7fd80cea1ea4fe87dceed51a600'}

__all__ = [
    "GROUND_REQUEST_SCHEMA",
    "GROUND_SCENE_SCHEMA",
    "GROUND_CANDIDATE_SCHEMA",
    "GROUND_SCORING_SCHEMA",
    "GROUND_DECISION_SCHEMA",
    "GROUND_RECEIPT_SCHEMA",
    "GROUND_PROBE_SCHEMA",
    "GROUND_CLI_SCHEMA",
    "GROUND_WEIGHTS_SCHEMA",
    "GROUND_VERSION",
    "GROUND_MODES",
    "FEATURE_NAMES",
    "LEXICAL_FEATURES",
    "ALIAS_FEATURES",
    "SPATIAL_FEATURES",
    "CONFIDENCE_FEATURES",
    "FEATURE_GROUPS",
    "DEFAULT_GROUND_WEIGHTS",
    "DEFAULT_MIN_CONFIDENCE",
    "DEFAULT_MIN_MARGIN",
    "DEFAULT_MIN_OCR_CONFIDENCE",
    "MIN_MATCH_FLOOR",
    "GroundPolicy",
    "GroundRequest",
    "GroundCandidate",
    "GroundScene",
    "CandidateScore",
    "GroundDecision",
    "GroundReceipt",
    "GroundModelV0",
    "GroundEngine",
    "validate_ground_policy",
    "candidates_from_ocr_receipt",
    "candidates_from_vision_receipt",
    "scene_from_ocr_receipt",
    "extract_features",
    "mask_features",
    "normalize_instruction",
    "train_ground_model",
    "build_synthetic_splits",
    "candidate_veto_reasons",
    "probe_ground",
    "main",
]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
