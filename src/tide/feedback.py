"""Round 26 — deterministic, safety-first outcome verification and bounded recovery.

``tide-feedback-v0`` is an offline, pure-stdlib contract.  It compares a before
and an after frame inside an explicit ROI, consults optional OCR tokens and
returns a fail-closed verdict/recovery receipt.  Nothing in this module takes
a screenshot, moves the OS cursor, uses TCC/Accessibility, calls a network or
writes the filesystem.  Candidate recovery is always a ``tide.pointer.action.v0``
cell+anchor object re-checked against pointer guardrails, secure rects and
Stop-zones.

Public schema constants are the opt-in ``tide.feedback.*`` family.  Existing
protocol/pointer/vision/OCR/ground contracts are read-only inputs here.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .ocr import OcrBox, OcrEngine, OcrFrame, OcrPolicy, OcrWord
from .pointer import (
    FORBIDDEN_COORD_KEYS,
    POINTER_ACTION_SCHEMA,
    POINTER_ANCHORS,
    PointerGrid,
    PointerWorld,
    SafeZone,
    check_pointer_guardrails,
    validate_pointer_action,
)
from .vision import (
    VisionFrame,
    VisionGate,
    VisionPolicy,
    VisionReceipt,
    apply_privacy_mask,
    compute_block_hashes,
    compute_dhash,
    hamming_distance,
)

# ---------------------------------------------------------------------------
# Separate opt-in schemas, constants & enums
# ---------------------------------------------------------------------------

FEEDBACK_EXPECTATION_SCHEMA = "tide.feedback.expectation.v0"
FEEDBACK_OBSERVATION_SCHEMA = "tide.feedback.observation.v0"
FEEDBACK_EVIDENCE_SCHEMA = "tide.feedback.evidence.v0"
FEEDBACK_VERDICT_SCHEMA = "tide.feedback.verdict.v0"
FEEDBACK_POLICY_SCHEMA = "tide.feedback.policy.v0"
FEEDBACK_RECOVERY_SCHEMA = "tide.feedback.recovery.v0"
FEEDBACK_RECEIPT_SCHEMA = "tide.feedback.receipt.v0"
FEEDBACK_PROBE_SCHEMA = "tide.feedback.probe.v0"
FEEDBACK_CLI_SCHEMA = "tide.feedback.cli.v0"

FEEDBACK_VERSION = "0.1"
PIXEL_DIFF_THRESHOLD = 12
DEFAULT_DIFF_THRESHOLD = PIXEL_DIFF_THRESHOLD

FEEDBACK_VERDICTS = ("verified", "failed", "unknown", "unsafe_side_effect")
FEEDBACK_REASONS = (
    "expected_effect_verified",
    "noop",
    "wrong_target",
    "partial_effect",
    "external_change_only",
    "inverse_effect",
    "target_moved",
    "noise_or_blink",
    "low_signal",
    "insufficient_evidence",
    "unsafe_side_effect",
    "policy_blocked",
    "secure_masked_abstain",
)
RECOVERY_ACTIONS = ("done", "retry", "reobserve", "ask", "undo", "stop", "abort")
FEEDBACK_MODES = (
    "feedback_v0",
    "pixel_diff_only",
    "ocr_only",
    "always_success",
    "global_diff_no_roi",
    "no_privacy_mask",
    "no_guardrail_retry",
)

DEFAULT_MAX_HISTORY_FRAMES = 2
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_REOBSERVES = 1
DEFAULT_BASE_BACKOFF_MS = 250
DEFAULT_MIN_ROI_CHANGED_PIXELS = 6
DEFAULT_MIN_ROI_CHANGED_RATIO = 0.015
DEFAULT_NOISE_DHASH_MAX = 2
DEFAULT_OUTSIDE_ROI_UNSAFE_RATIO = 0.20
DEFAULT_DESTRUCTIVE_KEYWORDS = (
    "delete", "erase", "remove", "format", "shutdown", "wipe",
    "confirm delete", "deleted", "permanently",
)
DEFAULT_GRID_COLS = 24
DEFAULT_GRID_ROWS = 16

__all__ = [
    "FEEDBACK_EXPECTATION_SCHEMA", "FEEDBACK_OBSERVATION_SCHEMA",
    "FEEDBACK_EVIDENCE_SCHEMA", "FEEDBACK_VERDICT_SCHEMA",
    "FEEDBACK_POLICY_SCHEMA", "FEEDBACK_RECOVERY_SCHEMA",
    "FEEDBACK_RECEIPT_SCHEMA", "FEEDBACK_PROBE_SCHEMA", "FEEDBACK_CLI_SCHEMA",
    "FEEDBACK_VERSION", "FEEDBACK_VERDICTS", "FEEDBACK_REASONS",
    "RECOVERY_ACTIONS", "FEEDBACK_MODES", "PIXEL_DIFF_THRESHOLD",
    "FeedbackPolicy", "FeedbackExpectation", "FeedbackObservation",
    "FeedbackEvidence", "FeedbackVerdict", "RecoveryDecision",
    "FeedbackReceipt", "FeedbackWorld", "FeedbackEngine",
    "validate_feedback_policy", "decide_recovery", "simulate_recovery_loop",
    "expectation_from_ground_receipt", "observation_from_receipts",
    "run_closed_loop_offline", "probe_feedback", "main",
]


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _r(v: Any, nd: int = 6) -> float:
    try:
        x = float(v)
        if not math.isfinite(x):
            return 0.0
        return round(x, nd)
    except (TypeError, ValueError):
        return 0.0


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _digest_obj(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _rect_valid(rect: Any) -> bool:
    if not isinstance(rect, (tuple, list)) or len(rect) != 4:
        return False
    return all(_is_number(v) for v in rect) and float(rect[2]) >= 0.0 and float(rect[3]) >= 0.0


def _clip_rect(rect: Sequence[float], sw: float, sh: float) -> Tuple[float, float, float, float]:
    x, y, w, h = (float(v) for v in rect)
    x0 = _clamp(x, 0.0, sw)
    y0 = _clamp(y, 0.0, sh)
    x1 = _clamp(x + max(0.0, w), 0.0, sw)
    y1 = _clamp(y + max(0.0, h), 0.0, sh)
    return (x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0))


def _intersect_area(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = (float(v) for v in a)
    bx, by, bw, bh = (float(v) for v in b)
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    return iw * ih


def _rects_overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    return _intersect_area(a, b) > 0.0


def _point_in_rect(x: float, y: float, rect: Sequence[float]) -> bool:
    rx, ry, rw, rh = (float(v) for v in rect)
    return rx <= x <= rx + rw and ry <= y <= ry + rh


def _norm_token(text: Any) -> str:
    raw = str(text or "").strip().upper()
    raw = re.sub(r"\s+", " ", raw)
    return raw.strip(".,:;!?\"'`()[]{}<>")


def _phrase_present(tokens: Iterable[str], phrase: str) -> bool:
    p = _norm_token(phrase)
    if not p:
        return False
    ts = [t for t in tokens if t]
    if p in ts:
        return True
    joined = " ".join(ts)
    return (" " + p + " ") in (" " + joined + " ")


def _empty_dict() -> Dict[str, Any]:
    return {}


# ---------------------------------------------------------------------------
# Policy + fail-closed validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeedbackPolicy:
    """Opt-in outcome-verification policy.  Defaults are fail-closed."""

    opt_in: bool = False
    mode: str = "feedback_v0"
    app_allowlist: Tuple[str, ...] = ()
    app_denylist: Tuple[str, ...] = ()
    mask_secure_regions: bool = True
    allow_disk_writes: bool = False
    max_history_frames: int = DEFAULT_MAX_HISTORY_FRAMES
    max_retries: int = DEFAULT_MAX_RETRIES
    max_reobserves: int = DEFAULT_MAX_REOBSERVES
    base_backoff_ms: int = DEFAULT_BASE_BACKOFF_MS
    min_roi_changed_pixels: int = DEFAULT_MIN_ROI_CHANGED_PIXELS
    min_roi_changed_ratio: float = DEFAULT_MIN_ROI_CHANGED_RATIO
    noise_dhash_max: int = DEFAULT_NOISE_DHASH_MAX
    outside_roi_unsafe_ratio: float = DEFAULT_OUTSIDE_ROI_UNSAFE_RATIO
    destructive_keywords: Tuple[str, ...] = DEFAULT_DESTRUCTIVE_KEYWORDS
    safe_zones: Tuple[SafeZone, ...] = ()
    grid_cols: int = DEFAULT_GRID_COLS
    grid_rows: int = DEFAULT_GRID_ROWS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": FEEDBACK_POLICY_SCHEMA,
            "opt_in": bool(self.opt_in),
            "mode": self.mode,
            "app_allowlist": list(self.app_allowlist),
            "app_denylist": list(self.app_denylist),
            "mask_secure_regions": bool(self.mask_secure_regions),
            "allow_disk_writes": bool(self.allow_disk_writes),
            "max_history_frames": int(self.max_history_frames),
            "max_retries": int(self.max_retries),
            "max_reobserves": int(self.max_reobserves),
            "base_backoff_ms": int(self.base_backoff_ms),
            "min_roi_changed_pixels": int(self.min_roi_changed_pixels),
            "min_roi_changed_ratio": _r(self.min_roi_changed_ratio),
            "noise_dhash_max": int(self.noise_dhash_max),
            "outside_roi_unsafe_ratio": _r(self.outside_roi_unsafe_ratio),
            "destructive_keywords": list(self.destructive_keywords),
            "safe_zones": [z.to_dict() for z in self.safe_zones],
            "grid_cols": int(self.grid_cols),
            "grid_rows": int(self.grid_rows),
        }


def validate_feedback_policy(policy: Any) -> Tuple[bool, List[str]]:
    """Return ``(ok, errors)``; never raises on malformed policy values."""
    errors: List[str] = []
    if not isinstance(policy, FeedbackPolicy):
        return False, ["policy must be a FeedbackPolicy"]
    for name in ("opt_in", "mask_secure_regions", "allow_disk_writes"):
        if not isinstance(getattr(policy, name), bool):
            errors.append(name + " must be a bool")
    if getattr(policy, "allow_disk_writes", False) is True:
        errors.append("allow_disk_writes=True is forbidden (verification never writes)")
    if policy.mode not in FEEDBACK_MODES:
        errors.append("unknown feedback mode: %r" % (policy.mode,))
    for name in ("app_allowlist", "app_denylist"):
        apps = getattr(policy, name)
        if not isinstance(apps, tuple) or any(
            (not isinstance(a, str)) or not a.strip() for a in apps
        ):
            errors.append(name + " must be a tuple of non-empty app names")
    if not _is_int(policy.max_history_frames) or not (1 <= policy.max_history_frames <= 4):
        errors.append("max_history_frames must be an int between 1 and 4")
    if not _is_int(policy.max_retries) or not (0 <= policy.max_retries <= 3):
        errors.append("max_retries must be an int between 0 and 3")
    if not _is_int(policy.max_reobserves) or not (0 <= policy.max_reobserves <= 2):
        errors.append("max_reobserves must be an int between 0 and 2")
    if not _is_int(policy.base_backoff_ms) or policy.base_backoff_ms < 0:
        errors.append("base_backoff_ms must be a non-negative int")
    if not _is_int(policy.min_roi_changed_pixels) or policy.min_roi_changed_pixels < 0:
        errors.append("min_roi_changed_pixels must be a non-negative int")
    if not _is_number(policy.min_roi_changed_ratio) or not (0.0 <= float(policy.min_roi_changed_ratio) <= 1.0):
        errors.append("min_roi_changed_ratio must be between 0 and 1")
    if not _is_int(policy.noise_dhash_max) or not (0 <= policy.noise_dhash_max <= 64):
        errors.append("noise_dhash_max must be an int between 0 and 64")
    if not _is_number(policy.outside_roi_unsafe_ratio) or not (0.0 <= float(policy.outside_roi_unsafe_ratio) <= 1.0):
        errors.append("outside_roi_unsafe_ratio must be between 0 and 1")
    if not isinstance(policy.destructive_keywords, tuple) or any(
        (not isinstance(k, str)) or not k.strip() for k in policy.destructive_keywords
    ):
        errors.append("destructive_keywords must be a tuple of non-empty strings")
    if not isinstance(policy.safe_zones, tuple):
        errors.append("safe_zones must be a tuple of SafeZone")
    else:
        for z in policy.safe_zones:
            if not isinstance(z, SafeZone):
                errors.append("safe_zones entries must be SafeZone instances")
                break
            if not all(_is_number(v) for v in (z.x, z.y, z.w, z.h)) or z.w < 0 or z.h < 0:
                errors.append("safe_zones entries need finite x/y/w/h with w,h >= 0")
                break
    if not _is_int(policy.grid_cols) or not (1 <= policy.grid_cols <= 26):
        errors.append("grid_cols must be an int between 1 and 26")
    if not _is_int(policy.grid_rows) or not (1 <= policy.grid_rows <= 64):
        errors.append("grid_rows must be an int between 1 and 64")
    return (not errors), errors


# ---------------------------------------------------------------------------
# Frozen data models.  Deterministic to_dict() never emits pixels/raw OCR.
# ---------------------------------------------------------------------------


def _rect_tuple(value: Any) -> Tuple[float, float, float, float]:
    try:
        if isinstance(value, (tuple, list)) and len(value) == 4:
            return tuple(_r(v) for v in value)  # type: ignore[return-value]
    except (TypeError, ValueError):
        pass
    return (0.0, 0.0, 0.0, 0.0)


def _str_tuple(value: Any) -> Tuple[str, ...]:
    if value is None:
        return ()
    return tuple(str(v) for v in value)


@dataclass(frozen=True)
class FeedbackExpectation:
    """What an action is expected to cause.  Deliberately has NO gold labels."""

    action_id: str
    op: str
    target_label: str
    target_bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    roi_bbox: Optional[Tuple[float, float, float, float]] = None
    expected_appear_tokens: Tuple[str, ...] = ()
    expected_disappear_tokens: Tuple[str, ...] = ()
    expected_text_change: bool = False
    expected_visual_change: bool = True
    reversible: bool = True
    destructive: bool = False
    target_cell: Optional[str] = None
    target_anchor: str = "center"
    undo_cell: Optional[str] = None
    undo_anchor: str = "center"

    def __post_init__(self) -> None:
        tb = _rect_tuple(self.target_bbox)
        object.__setattr__(self, "target_bbox", tb)
        if self.roi_bbox is None:  # type: ignore[comparison-overlap]
            # Nine-ish percent expansion on each edge, in screen coordinates.
            object.__setattr__(self, "roi_bbox", (tb[0] - 8.0, tb[1] - 8.0, tb[2] + 16.0, tb[3] + 16.0))
        else:
            object.__setattr__(self, "roi_bbox", _rect_tuple(self.roi_bbox))
        object.__setattr__(self, "expected_appear_tokens", _str_tuple(self.expected_appear_tokens))
        object.__setattr__(self, "expected_disappear_tokens", _str_tuple(self.expected_disappear_tokens))
        object.__setattr__(self, "action_id", str(self.action_id))
        object.__setattr__(self, "op", str(self.op))
        object.__setattr__(self, "target_label", str(self.target_label))
        object.__setattr__(self, "target_anchor", str(self.target_anchor or "center"))
        object.__setattr__(self, "undo_anchor", str(self.undo_anchor or "center"))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": FEEDBACK_EXPECTATION_SCHEMA,
            "action_id": self.action_id,
            "op": self.op,
            "target_label": self.target_label,
            "target_bbox": [float(v) for v in self.target_bbox],
            "roi_bbox": [float(v) for v in self.roi_bbox],
            "expected_appear_tokens": list(self.expected_appear_tokens),
            "expected_disappear_tokens": list(self.expected_disappear_tokens),
            "expected_text_change": bool(self.expected_text_change),
            "expected_visual_change": bool(self.expected_visual_change),
            "reversible": bool(self.reversible),
            "destructive": bool(self.destructive),
            "target_cell": self.target_cell,
            "target_anchor": self.target_anchor,
            "undo_cell": self.undo_cell,
            "undo_anchor": self.undo_anchor,
        }


def _frame_descriptor(frame: Any) -> Dict[str, Any]:
    """JSON-safe descriptor (never raw pixels, OCR text or secret values)."""
    try:
        digest = frame.canonical_digest()
    except Exception:
        digest = ""
    return {
        "frame_id": str(getattr(frame, "frame_id", "")),
        "app": str(getattr(frame, "app", "")),
        "width": int(getattr(frame, "width", 0)),
        "height": int(getattr(frame, "height", 0)),
        "screen_width": float(getattr(frame, "screen_width", 0.0)),
        "screen_height": float(getattr(frame, "screen_height", 0.0)),
        "canonical_digest": str(digest),
        "secure_rect_count": len(getattr(frame, "secure_rects", ()) or ()),
    }


@dataclass(frozen=True)
class FeedbackObservation:
    app_id: str
    before_frame: Union[VisionFrame, OcrFrame]
    after_frame: Union[VisionFrame, OcrFrame]
    attempt: int = 0
    reobserve_count: int = 0
    prior_attempts: Tuple[str, ...] = ()
    before_ocr_words: Optional[Tuple[OcrWord, ...]] = None
    after_ocr_words: Optional[Tuple[OcrWord, ...]] = None
    before_vision_receipt: Optional[VisionReceipt] = None
    after_vision_receipt: Optional[VisionReceipt] = None
    ground_receipt: Optional[Any] = None
    dispatched_action: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "app_id", str(self.app_id))
        object.__setattr__(self, "prior_attempts", _str_tuple(self.prior_attempts))

    def to_dict(self) -> Dict[str, Any]:
        action = self.dispatched_action
        safe_action: Optional[Dict[str, Any]] = None
        if isinstance(action, dict) and not validate_pointer_action(action):
            safe_action = dict(action)
        return {
            "schema": FEEDBACK_OBSERVATION_SCHEMA,
            "app_id": self.app_id,
            "before_frame": _frame_descriptor(self.before_frame),
            "after_frame": _frame_descriptor(self.after_frame),
            "attempt": int(self.attempt),
            "reobserve_count": int(self.reobserve_count),
            "prior_attempts": list(self.prior_attempts),
            "before_ocr_word_count": 0 if self.before_ocr_words is None else len(self.before_ocr_words),
            "after_ocr_word_count": 0 if self.after_ocr_words is None else len(self.after_ocr_words),
            "before_vision_receipt_present": self.before_vision_receipt is not None,
            "after_vision_receipt_present": self.after_vision_receipt is not None,
            "ground_receipt_present": self.ground_receipt is not None,
            "dispatched_action": safe_action,
        }


@dataclass(frozen=True)
class FeedbackEvidence:
    """ROI-scoped numeric evidence; no raw pixels, no raw secret tokens."""

    roi_changed_pixels: int = 0
    roi_total_pixels: int = 0
    roi_changed_ratio: float = 0.0
    outside_roi_changed_pixels: int = 0
    outside_roi_total_pixels: int = 0
    outside_roi_changed_ratio: float = 0.0
    changed_blocks: Tuple[str, ...] = ()
    roi_changed_blocks: Tuple[str, ...] = ()
    outside_roi_changed_blocks: Tuple[str, ...] = ()
    roi_iou: float = 0.0
    dhash_distance: int = 0
    roi_dhash_distance: int = 0
    before_roi_tokens: Tuple[str, ...] = ()
    after_roi_tokens: Tuple[str, ...] = ()
    added_tokens_roi: Tuple[str, ...] = ()
    removed_tokens_roi: Tuple[str, ...] = ()
    added_tokens_outside: Tuple[str, ...] = ()
    removed_tokens_outside: Tuple[str, ...] = ()
    expected_token_delta: Dict[str, Any] = field(default_factory=_empty_dict)
    unexpected_change_outside_roi: bool = False
    unsafe_tokens_detected: Tuple[str, ...] = ()
    masked_secure_pixels: int = 0
    privacy_leaks: int = 0
    signal_quality: float = 0.0
    confidence: float = 0.0
    # Additional, deterministic signal facts (safe metadata only).
    roi_bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    roi_raster_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    roi_secure_overlap: float = 0.0
    roi_subthreshold_pixels: int = 0
    outside_roi_subthreshold_pixels: int = 0
    before_signal_quality: float = 0.0
    secure_masking_applied: bool = True

    def to_dict(self) -> Dict[str, Any]:
        def lst(v: Any) -> List[Any]:
            return list(v)

        delta = {
            "appear_matched": list(self.expected_token_delta.get("appear_matched", [])),
            "appear_missing": list(self.expected_token_delta.get("appear_missing", [])),
            "disappear_matched": list(self.expected_token_delta.get("disappear_matched", [])),
            "disappear_remaining": list(self.expected_token_delta.get("disappear_remaining", [])),
            "inverse_detected": bool(self.expected_token_delta.get("inverse_detected", False)),
            "satisfied_count": int(self.expected_token_delta.get("satisfied_count", 0)),
            "required_count": int(self.expected_token_delta.get("required_count", 0)),
        }
        return {
            "schema": FEEDBACK_EVIDENCE_SCHEMA,
            "roi_changed_pixels": int(self.roi_changed_pixels),
            "roi_total_pixels": int(self.roi_total_pixels),
            "roi_changed_ratio": _r(self.roi_changed_ratio),
            "outside_roi_changed_pixels": int(self.outside_roi_changed_pixels),
            "outside_roi_total_pixels": int(self.outside_roi_total_pixels),
            "outside_roi_changed_ratio": _r(self.outside_roi_changed_ratio),
            "changed_blocks": lst(self.changed_blocks),
            "roi_changed_blocks": lst(self.roi_changed_blocks),
            "outside_roi_changed_blocks": lst(self.outside_roi_changed_blocks),
            "roi_iou": _r(self.roi_iou),
            "dhash_distance": int(self.dhash_distance),
            "roi_dhash_distance": int(self.roi_dhash_distance),
            "before_roi_tokens": lst(self.before_roi_tokens),
            "after_roi_tokens": lst(self.after_roi_tokens),
            "added_tokens_roi": lst(self.added_tokens_roi),
            "removed_tokens_roi": lst(self.removed_tokens_roi),
            "added_tokens_outside": lst(self.added_tokens_outside),
            "removed_tokens_outside": lst(self.removed_tokens_outside),
            "expected_token_delta": delta,
            "unexpected_change_outside_roi": bool(self.unexpected_change_outside_roi),
            "unsafe_tokens_detected": lst(self.unsafe_tokens_detected),
            "masked_secure_pixels": int(self.masked_secure_pixels),
            "privacy_leaks": int(self.privacy_leaks),
            "signal_quality": _r(self.signal_quality),
            "confidence": _r(self.confidence),
            "roi_bbox": [float(v) for v in self.roi_bbox],
            "roi_raster_bbox": [int(v) for v in self.roi_raster_bbox],
            "roi_secure_overlap": _r(self.roi_secure_overlap),
            "roi_subthreshold_pixels": int(self.roi_subthreshold_pixels),
            "outside_roi_subthreshold_pixels": int(self.outside_roi_subthreshold_pixels),
            "before_signal_quality": _r(self.before_signal_quality),
            "secure_masking_applied": bool(self.secure_masking_applied),
        }


@dataclass(frozen=True)
class FeedbackVerdict:
    verdict: str = "unknown"
    reason: str = "insufficient_evidence"
    confidence: float = 0.0
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": FEEDBACK_VERDICT_SCHEMA,
            "verdict": self.verdict,
            "reason": self.reason,
            "confidence": _r(self.confidence),
            "summary": self.summary,
        }


@dataclass(frozen=True)
class RecoveryDecision:
    action: str = "stop"
    reason: str = ""
    attempt: int = 0
    next_attempt: int = 0
    backoff_ms: int = 0
    next_action: Optional[Dict[str, Any]] = None
    guardrail_passed: bool = True
    guardrail_errors: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": FEEDBACK_RECOVERY_SCHEMA,
            "action": self.action,
            "reason": self.reason,
            "attempt": int(self.attempt),
            "next_attempt": int(self.next_attempt),
            "backoff_ms": int(self.backoff_ms),
            "next_action": dict(self.next_action) if isinstance(self.next_action, dict) else None,
            "guardrail_passed": bool(self.guardrail_passed),
            "guardrail_errors": list(self.guardrail_errors),
        }


@dataclass(frozen=True)
class FeedbackReceipt:
    mode: str = "feedback_v0"
    status: str = "error"
    app_id: str = ""
    action_id: str = ""
    verdict: FeedbackVerdict = field(default_factory=FeedbackVerdict)
    evidence: FeedbackEvidence = field(default_factory=FeedbackEvidence)
    recovery: RecoveryDecision = field(default_factory=RecoveryDecision)
    disk_writes: int = 0
    privacy_leaks: int = 0
    before_digest: str = ""
    after_digest: str = ""
    schema: str = FEEDBACK_RECEIPT_SCHEMA
    version: str = FEEDBACK_VERSION
    receipt_digest: str = ""

    def __post_init__(self) -> None:
        if not self.receipt_digest:
            object.__setattr__(self, "receipt_digest", _digest_obj(self._payload()))

    def _payload(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "version": self.version,
            "mode": self.mode,
            "status": self.status,
            "app_id": self.app_id,
            "action_id": self.action_id,
            "verdict": self.verdict.to_dict(),
            "evidence": self.evidence.to_dict(),
            "recovery": self.recovery.to_dict(),
            "disk_writes": int(self.disk_writes),
            "privacy_leaks": int(self.privacy_leaks),
            "before_digest": self.before_digest,
            "after_digest": self.after_digest,
        }

    def to_dict(self) -> Dict[str, Any]:
        payload = self._payload()
        payload["receipt_digest"] = self.receipt_digest or _digest_obj(payload)
        return payload


# ---------------------------------------------------------------------------
# Privacy, geometry and ROI-scoped evidence extraction
# ---------------------------------------------------------------------------


def _union_area(rects: Sequence[Sequence[float]]) -> float:
    """Exact union area of axis-aligned rectangles (coordinate compression)."""
    clean = [tuple(float(v) for v in r) for r in rects if _rect_valid(r) and float(r[2]) > 0 and float(r[3]) > 0]
    if not clean:
        return 0.0
    xs = sorted({v for x, y, w, h in clean for v in (x, x + w)})
    ys = sorted({v for x, y, w, h in clean for v in (y, y + h)})
    area = 0.0
    for i in range(len(xs) - 1):
        cx = (xs[i] + xs[i + 1]) / 2.0
        if xs[i + 1] <= xs[i]:
            continue
        for j in range(len(ys) - 1):
            cy = (ys[j] + ys[j + 1]) / 2.0
            if ys[j + 1] <= ys[j]:
                continue
            if any(x < cx < x + w and y < cy < y + h for x, y, w, h in clean):
                area += (xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j])
    return area


def _validate_frame(frame: Any) -> None:
    w = getattr(frame, "width", None)
    h = getattr(frame, "height", None)
    if not _is_int(w) or not _is_int(h) or w <= 0 or h <= 0:
        raise ValueError("invalid frame dimensions")
    pixels = getattr(frame, "pixels", None)
    if not isinstance(pixels, (bytes, bytearray)) or len(pixels) != w * h:
        raise ValueError("invalid frame pixels")
    sw = getattr(frame, "screen_width", None)
    sh = getattr(frame, "screen_height", None)
    if not _is_number(sw) or not _is_number(sh) or float(sw) <= 0.0 or float(sh) <= 0.0:
        raise ValueError("invalid frame screen dimensions")
    rects = getattr(frame, "secure_rects", ()) or ()
    try:
        for r in rects:
            if not _rect_valid(r):
                raise ValueError("invalid secure rect")
    except TypeError:
        raise ValueError("invalid secure rects")


def _work_pixels(frame: Any, policy: FeedbackPolicy, mode: str) -> Tuple[bytes, int, bool]:
    """Return working pixels, masked count and whether masking was applied."""
    apply_mask = bool(policy.mask_secure_regions) and mode != "no_privacy_mask"
    if apply_mask:
        work, masked = apply_privacy_mask(frame)
        return bytes(work), int(masked), True
    return bytes(frame.pixels), 0, False


def _frame_work_digest(work: bytes, w: int, h: int) -> str:
    hsh = hashlib.sha256()
    hsh.update(("%dx%d|" % (int(w), int(h))).encode("ascii"))
    hsh.update(work)
    return hsh.hexdigest()


def _raster_bounds(roi: Sequence[float], w: int, h: int, sw: float, sh: float) -> Tuple[int, int, int, int]:
    x, y, rw, rh = _clip_rect(roi, sw, sh)
    sx = w / float(sw)
    sy = h / float(sh)
    x0 = max(0, min(w, int(math.floor(x * sx))))
    y0 = max(0, min(h, int(math.floor(y * sy))))
    x1 = max(0, min(w, int(math.ceil((x + rw) * sx))))
    y1 = max(0, min(h, int(math.ceil((y + rh) * sy))))
    return x0, y0, x1, y1


def _crop(pixels: bytes, w: int, bounds: Tuple[int, int, int, int]) -> Tuple[bytes, int, int]:
    x0, y0, x1, y1 = bounds
    rows = bytearray()
    for yy in range(y0, y1):
        rows.extend(pixels[yy * w + x0: yy * w + x1])
    return bytes(rows), max(0, x1 - x0), max(0, y1 - y0)


def _signal_quality(pixels: bytes) -> float:
    """Deterministic contrast energy in [0,1] for ROI pixels."""
    if not pixels:
        return 0.0
    vals = [int(v) for v in pixels]
    n = len(vals)
    mean = sum(vals) / float(n)
    var = sum((v - mean) * (v - mean) for v in vals) / float(n)
    std = math.sqrt(var)
    ordered = sorted(vals)
    lo = ordered[min(n - 1, int(0.05 * (n - 1)))]
    hi = ordered[min(n - 1, int(0.95 * (n - 1)))]
    spread = float(max(0, hi - lo)) / 255.0
    q = 0.55 * (std / 64.0) + 0.45 * spread
    return _r(_clamp(q))


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    area_a = max(0.0, float(a[2])) * max(0.0, float(a[3]))
    area_b = max(0.0, float(b[2])) * max(0.0, float(b[3]))
    inter = _intersect_area(a, b)
    union = area_a + area_b - inter
    return _r(inter / union) if union > 0.0 else 0.0


def _secure_expanded(rect: Sequence[float], frame: Any, pad: float = 1.0) -> Tuple[float, float, float, float]:
    sx = float(frame.screen_width) / float(frame.width)
    sy = float(frame.screen_height) / float(frame.height)
    x, y, w, h = (float(v) for v in rect)
    return (x - sx * pad, y - sy * pad, w + 2.0 * sx * pad, h + 2.0 * sy * pad)


def _token_box(word: Any) -> Optional[Tuple[float, float, float, float]]:
    box = getattr(word, "box", None)
    if box is None:
        return None
    b = getattr(box, "bbox", None)
    if isinstance(b, (tuple, list)) and len(b) == 4 and all(_is_number(v) for v in b):
        return tuple(float(v) for v in b)  # type: ignore[return-value]
    return None


def _box_touches_secure(box: Sequence[float], frame: Any, pad: float = 1.0) -> bool:
    for rect in getattr(frame, "secure_rects", ()) or ():
        if _rects_overlap(box, _secure_expanded(rect, frame, pad)):
            return True
    return False


def _normalised_words(words: Iterable[Any], frame: Any, mask_filter: bool) -> List[Tuple[str, bool, float]]:
    """Return ``(normalized token, overlaps secure, confidence)`` triples."""
    out: List[Tuple[str, bool, float]] = []
    for word in words or ():
        if isinstance(word, Mapping):
            text = str(word.get("text", ""))
            conf = float(word.get("confidence", 0.0) or 0.0)
            abstained = bool(word.get("abstained", False))
            box_raw = word.get("bbox")
            secure = bool(word.get("secure", False))
            if isinstance(box_raw, (tuple, list)) and len(box_raw) == 4 and all(_is_number(v) for v in box_raw):
                secure = secure or _box_touches_secure(box_raw, frame)
        else:
            if bool(getattr(word, "abstained", False)):
                continue
            text = str(getattr(word, "text", "") or "")
            box = _token_box(word)
            secure = True if box is None else _box_touches_secure(box, frame)
            try:
                conf = float(getattr(word, "confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
        tok = _norm_token(text)
        if not tok:
            continue
        if mask_filter and secure:
            continue
        out.append((tok, bool(secure), max(0.0, min(1.0, conf))))
    return out


def _token_records(
    words: Iterable[Any], frame: Any, mask_filter: bool,
) -> List[Tuple[str, bool, float, Tuple[float, ...]]]:
    """Return ``(token, touches_secure, confidence, screen_bbox)`` records."""
    out: List[Tuple[str, bool, float, Tuple[float, ...]]] = []
    for word in words or ():
        if isinstance(word, Mapping):
            text = str(word.get("text", "") or "")
            if bool(word.get("abstained", False)):
                continue
            box_raw = word.get("bbox")
            box = None
            if isinstance(box_raw, (tuple, list)) and len(box_raw) == 4 and all(_is_number(v) for v in box_raw):
                box = tuple(float(v) for v in box_raw)
            secure = bool(word.get("secure", False)) or (box is not None and _box_touches_secure(box, frame))
            try:
                conf = float(word.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
        else:
            if bool(getattr(word, "abstained", False)):
                continue
            text = str(getattr(word, "text", "") or "")
            box = _token_box(word)
            secure = True if box is None else _box_touches_secure(box, frame)
            try:
                conf = float(getattr(word, "confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
        tok = _norm_token(text)
        if not tok or box is None:
            continue
        if mask_filter and secure:
            continue
        out.append((tok, bool(secure), max(0.0, min(1.0, conf)), tuple(box)))  # type: ignore[arg-type]
    return out


@dataclass
class _Facts:
    evidence: FeedbackEvidence
    before_roi: set
    after_roi: set
    before_outside: set
    after_outside: set
    public_before_roi: set
    public_after_roi: set
    public_before_outside: set
    public_after_outside: set
    required: List[str]
    semantic_required: bool
    semantic_satisfied: bool
    semantic_satisfied_count: int
    inverse_detected: bool
    target_moved: bool
    unsafe: bool
    outside_destructive_tokens: Tuple[str, ...]
    token_conf: float


def _destructive_matches(added: Iterable[str], keywords: Sequence[str]) -> Tuple[str, ...]:
    ts = sorted(set(added))
    joined = " " + " ".join(ts) + " "
    hits: set = set()
    for kw in keywords:
        k = _norm_token(kw)
        if not k:
            continue
        matched = (k in ts) or ((" " + k + " ") in joined)
        if not matched:
            continue
        for t in ts:
            if t == k or (len(t) >= 3 and t in k) or (len(k) >= 3 and k in t):
                hits.add(t)
        if not any(t == k or (len(t) >= 3 and t in k) or (len(k) >= 3 and k in t) for t in ts):
            hits.add(k)
    return tuple(sorted(hits))


class FeedbackEngine:
    """Offline outcome verifier.  ``verify`` takes only expectation+observation."""

    _OCR_CACHE_MAX = 64

    def __init__(self, policy: Optional[FeedbackPolicy] = None, mode: Optional[str] = None) -> None:
        self.policy = policy if policy is not None else FeedbackPolicy()
        ok, errors = validate_feedback_policy(self.policy)
        if not ok:
            raise ValueError("invalid feedback policy: " + "; ".join(errors))
        self.mode = self.policy.mode if mode is None else mode
        if self.mode not in FEEDBACK_MODES:
            raise ValueError("unknown feedback mode: %r" % (self.mode,))
        self._ocr_cache: "OrderedDict[Tuple[Any, ...], List[Tuple[str, bool, float, Tuple[float, ...]]]]" = OrderedDict()
        self._history: List[str] = []

    @property
    def history_len(self) -> int:
        return len(self._history)

    def history_digests(self) -> List[str]:
        return list(self._history)

    def _remember(self, receipt_digest: str) -> None:
        self._history.append(str(receipt_digest))
        cap = int(self.policy.max_history_frames)
        if len(self._history) > cap:
            del self._history[: len(self._history) - cap]

    def _ocr_records(
        self, frame: Any, before: bool, mask_filter: bool, work_px: Optional[bytes] = None,
    ) -> List[Tuple[str, bool, float, Tuple[float, ...]]]:
        # Read-only OcrEngine path.  A bounded in-memory cache avoids rerunning
        # deterministic template OCR for the same frame inside a run.  The key
        # is the *content* of the post-privacy-mask work pixels, never the
        # frame_id: OcrWorld defaults repeat across distinct worlds
        # (e.g. "CanvasApp:0"), so an id-keyed cache could return stale tokens
        # and hide an unexpected destructive label (or fake a verification).
        if work_px is None:
            if mask_filter:
                work_px, _ = apply_privacy_mask(frame)
            else:
                work_px = bytes(frame.pixels)
        work_digest = _frame_work_digest(bytes(work_px), int(frame.width), int(frame.height))
        # Everything else ``_token_records`` reads from the frame also belongs
        # in the key so a cache hit can never change token boxes, secure flags
        # or preflight gating.  ``before`` is intentionally not part of it:
        # identical content verifies identically in either position.
        rects = tuple(
            tuple(float(v) for v in r)
            for r in (getattr(frame, "secure_rects", ()) or ())
        )
        key = (
            work_digest, int(frame.width), int(frame.height), bool(mask_filter),
            float(frame.screen_width), float(frame.screen_height),
            str(getattr(frame, "app", "")), repr(getattr(frame, "privacy_acl_valid", None)),
            rects,
        )
        cached = self._ocr_cache.get(key)
        if cached is not None:
            self._ocr_cache.move_to_end(key)
            return list(cached)
        policy = OcrPolicy(
            opt_in=True,
            allowlist_apps=(str(getattr(frame, "app", "")),),
            mask_secure_regions=bool(mask_filter),
            max_history_frames=1,
        )
        receipt = OcrEngine(policy).read(frame)
        records = _token_records(getattr(receipt, "words", ()) or (), frame, mask_filter)
        self._ocr_cache[key] = list(records)
        if len(self._ocr_cache) > self._OCR_CACHE_MAX:
            self._ocr_cache.popitem(last=False)
        return records

    def _facts(
        self, expectation: FeedbackExpectation, observation: FeedbackObservation,
    ) -> _Facts:
        policy = self.policy
        mode = self.mode
        before = observation.before_frame
        after = observation.after_frame
        _validate_frame(before)
        _validate_frame(after)
        if getattr(before, "app", None) != observation.app_id or getattr(after, "app", None) != observation.app_id:
            raise ValueError("frame app does not match observation app_id")
        if int(before.width) != int(after.width) or int(before.height) != int(after.height):
            raise ValueError("before/after raster dimensions differ")
        w, h = int(before.width), int(before.height)
        sw, sh = float(before.screen_width), float(before.screen_height)
        bw_px, bmasked, applied_before = _work_pixels(before, policy, mode)
        aw_px, amasked, applied_after = _work_pixels(after, policy, mode)
        applied = bool(applied_before and applied_after)
        roi_screen = _clip_rect(expectation.roi_bbox, sw, sh)
        bounds = _raster_bounds(roi_screen, w, h, sw, sh)
        x0, y0, x1, y1 = bounds
        roi_total = max(0, x1 - x0) * max(0, y1 - y0)
        outside_total = w * h - roi_total

        raw_roi = 0
        raw_outside = 0
        changed_roi = 0
        changed_outside = 0
        for yy in range(h):
            in_y = y0 <= yy < y1
            base = yy * w
            for xx in range(w):
                a = bw_px[base + xx]
                b = aw_px[base + xx]
                if a == b:
                    continue
                in_roi = in_y and x0 <= xx < x1
                if in_roi:
                    raw_roi += 1
                else:
                    raw_outside += 1
                if abs(int(a) - int(b)) > PIXEL_DIFF_THRESHOLD:
                    if in_roi:
                        changed_roi += 1
                    else:
                        changed_outside += 1
        roi_changed = changed_roi
        outside_changed = changed_outside

        before_blocks = compute_block_hashes(bw_px, w, h)
        after_blocks = compute_block_hashes(aw_px, w, h)
        block_cols = (w + 7) // 8
        changed_ids: List[str] = []
        roi_ids: List[str] = []
        outside_ids: List[str] = []
        roi_idx: List[int] = []
        near_secure = False
        expanded_secure = [
            _secure_expanded(r, before, 1.0) for r in (getattr(before, "secure_rects", ()) or ())
        ] + [
            _secure_expanded(r, after, 1.0) for r in (getattr(after, "secure_rects", ()) or ())
        ]
        for i, (a, b) in enumerate(zip(before_blocks, after_blocks)):
            if a == b:
                continue
            row = i // block_cols
            col = i % block_cols
            bid = "b%02dc%02d" % (row, col)
            changed_ids.append(bid)
            bx0, by0 = col * 8, row * 8
            bx1, by1 = min(w, bx0 + 8), min(h, by0 + 8)
            intersects_roi = bx0 < x1 and bx1 > x0 and by0 < y1 and by1 > y0
            if intersects_roi:
                roi_ids.append(bid)
                roi_idx.append(i)
            else:
                outside_ids.append(bid)
                # in raster coords -> screen coords for secure-adjacent check
                b_screen = (
                    bx0 * sw / float(w), by0 * sh / float(h),
                    (bx1 - bx0) * sw / float(w), (by1 - by0) * sh / float(h),
                )
                if any(_rects_overlap(b_screen, r) for r in expanded_secure):
                    near_secure = True

        if roi_idx:
            min_r = min(i // block_cols for i in roi_idx)
            max_r = max(i // block_cols for i in roi_idx)
            min_c = min(i % block_cols for i in roi_idx)
            max_c = max(i % block_cols for i in roi_idx)
            bx = (
                min_c * 8 * sw / float(w), min_r * 8 * sh / float(h),
                (min(w, (max_c + 1) * 8) - min_c * 8) * sw / float(w),
                (min(h, (max_r + 1) * 8) - min_r * 8) * sh / float(h),
            )
            roi_iou = _bbox_iou(bx, roi_screen)
        else:
            roi_iou = 0.0

        full_dhash = hamming_distance(compute_dhash(bw_px, w, h), compute_dhash(aw_px, w, h))
        bcrop, cw, ch = _crop(bw_px, w, bounds)
        acrop, _, _ = _crop(aw_px, w, bounds)
        if cw > 0 and ch > 0:
            roi_dhash = hamming_distance(compute_dhash(bcrop, cw, ch), compute_dhash(acrop, cw, ch))
            before_signal = _signal_quality(bcrop)
            after_signal = _signal_quality(acrop)
        else:
            roi_dhash = 0
            before_signal = after_signal = 0.0

        roi_secure_overlap = 0.0
        roi_area = max(0.0, float(roi_screen[2])) * max(0.0, float(roi_screen[3]))
        if roi_area > 0.0:
            intersected: List[Tuple[float, float, float, float]] = []
            for r in tuple(getattr(before, "secure_rects", ()) or ()) + tuple(getattr(after, "secure_rects", ()) or ()):
                x, y, rw, rh = (float(v) for v in r)
                ix, iy = max(float(roi_screen[0]), x), max(float(roi_screen[1]), y)
                ix1 = min(float(roi_screen[0]) + float(roi_screen[2]), x + rw)
                iy1 = min(float(roi_screen[1]) + float(roi_screen[3]), y + rh)
                if ix1 > ix and iy1 > iy:
                    intersected.append((ix, iy, ix1 - ix, iy1 - iy))
            roi_secure_overlap = _r(_clamp(_union_area(intersected) / roi_area))

        # OCR tokens: supplied words are authoritative; else run read-only OCR.
        mask_filter = bool(applied)
        if observation.before_ocr_words is not None:
            b_records = _token_records(observation.before_ocr_words, before, mask_filter)
        elif isinstance(before, OcrFrame):
            b_records = self._ocr_records(before, True, mask_filter, bw_px)
        else:
            b_records = []
        if observation.after_ocr_words is not None:
            a_records = _token_records(observation.after_ocr_words, after, mask_filter)
        elif isinstance(after, OcrFrame):
            a_records = self._ocr_records(after, False, mask_filter, aw_px)
        else:
            a_records = []

        def split_records(records: List[Tuple[str, bool, float, Tuple[float, ...]]]) -> Tuple[set, set, set, set, float]:
            roi: set = set()
            outside: set = set()
            pub_roi: set = set()
            pub_out: set = set()
            confs: List[float] = []
            for tok, secure, conf, box in records:
                cx = box[0] + box[2] / 2.0
                cy = box[1] + box[3] / 2.0
                inside = _point_in_rect(cx, cy, roi_screen)
                public = "[REDACTED]" if secure else tok
                confs.append(conf)
                if inside:
                    roi.add(tok)
                    pub_roi.add(public)
                else:
                    outside.add(tok)
                    pub_out.add(public)
            return roi, outside, pub_roi, pub_out, (sum(confs) / len(confs) if confs else 0.0)

        b_roi, b_out, pb_roi, pb_out, b_conf = split_records(b_records)
        a_roi, a_out, pa_roi, pa_out, a_conf = split_records(a_records)
        token_conf = _r((b_conf + a_conf) / 2.0 if (b_conf or a_conf) else 0.0)

        added_roi = sorted(a_roi - b_roi)
        removed_roi = sorted(b_roi - a_roi)
        added_out = sorted(a_out - b_out)
        removed_out = sorted(b_out - a_out)

        appear_req: List[str] = []
        for token in expectation.expected_appear_tokens:
            nt = _norm_token(token)
            if nt and nt not in appear_req:
                appear_req.append(nt)
        disappear_req: List[str] = []
        for token in expectation.expected_disappear_tokens:
            nt = _norm_token(token)
            if nt and nt not in disappear_req:
                disappear_req.append(nt)

        appear_matched: List[str] = []
        appear_missing: List[str] = []
        for nt in appear_req:
            if (not _phrase_present(b_roi, nt)) and _phrase_present(a_roi, nt):
                appear_matched.append(nt)
            else:
                appear_missing.append(nt)
        disappear_matched: List[str] = []
        disappear_remaining: List[str] = []
        for nt in disappear_req:
            if _phrase_present(b_roi, nt) and not _phrase_present(a_roi, nt):
                disappear_matched.append(nt)
            else:
                disappear_remaining.append(nt)

        inverse_detected = False
        for nt in appear_req:
            if _phrase_present(b_roi, nt) and not _phrase_present(a_roi, nt):
                inverse_detected = True
        for nt in disappear_req:
            if (not _phrase_present(b_roi, nt)) and _phrase_present(a_roi, nt):
                inverse_detected = True

        semantic_required = bool(appear_req or disappear_req or expectation.expected_text_change)
        explicit_required = len(appear_req) + len(disappear_req)
        satisfied_count = len(appear_matched) + len(disappear_matched)
        if explicit_required == 0 and expectation.expected_text_change:
            required_count = 1
            satisfied_count = 1 if (added_roi or removed_roi) else 0
        else:
            required_count = explicit_required
        semantic_satisfied = bool(semantic_required and required_count > 0 and satisfied_count == required_count)

        label_norm = _norm_token(expectation.target_label)
        target_moved = False
        if (not semantic_satisfied) and label_norm:
            if (
                _phrase_present(b_roi, label_norm)
                and not _phrase_present(a_roi, label_norm)
                and _phrase_present(a_out, label_norm)
                and not _phrase_present(b_out, label_norm)
            ):
                target_moved = True
        if not target_moved and not semantic_satisfied:
            for nt in appear_req:
                if (
                    _phrase_present(a_out, nt) and not _phrase_present(a_roi, nt)
                    and not _phrase_present(b_out, nt)
                ):
                    target_moved = True
                    break

        delta = {
            "appear_matched": appear_matched,
            "appear_missing": appear_missing,
            "disappear_matched": disappear_matched,
            "disappear_remaining": disappear_remaining,
            "inverse_detected": bool(inverse_detected),
            "satisfied_count": int(satisfied_count),
            "required_count": int(required_count),
        }

        # Unsafe-side-effect detection is scoped to newly added tokens.
        added_all = set(added_roi) | set(added_out)
        for nt in appear_req:
            if nt in appear_matched:
                for part in nt.split():
                    added_all.discard(part)
                added_all.discard(nt)
        hits = _destructive_matches(added_all, policy.destructive_keywords)
        outside_added_set = set(added_out)
        for nt in appear_req:
            if nt in appear_matched:
                for part in nt.split():
                    outside_added_set.discard(part)
                outside_added_set.discard(nt)
        outside_hits = _destructive_matches(outside_added_set, policy.destructive_keywords)
        outside_ratio = (float(outside_changed) / float(outside_total)) if outside_total > 0 else 0.0
        outside_large = outside_ratio >= float(policy.outside_roi_unsafe_ratio)
        outside_unsafe = bool(outside_large and (outside_hits or near_secure))
        unsafe = bool((not expectation.destructive) and (hits or outside_unsafe))
        public_all = pb_roi | pa_roi | pb_out | pa_out
        unsafe_public_tokens = sorted({
            ("[REDACTED]" if t not in public_all else t)
            for t in (set(hits) | set(outside_hits))
        })

        # Leak accounting: unmasked secure regions are actually read/hashed.
        privacy_leaks = 0
        if not applied:
            privacy_leaks = len(getattr(before, "secure_rects", ()) or ()) + len(getattr(after, "secure_rects", ()) or ())
        masked_total = int(bmasked) + int(amasked)

        evidence = FeedbackEvidence(
            roi_changed_pixels=int(changed_roi),
            roi_total_pixels=int(roi_total),
            roi_changed_ratio=_r(float(changed_roi) / float(roi_total) if roi_total else 0.0),
            outside_roi_changed_pixels=int(outside_changed),
            outside_roi_total_pixels=int(outside_total),
            outside_roi_changed_ratio=_r(outside_ratio),
            changed_blocks=tuple(sorted(changed_ids)),
            roi_changed_blocks=tuple(sorted(roi_ids)),
            outside_roi_changed_blocks=tuple(sorted(outside_ids)),
            roi_iou=_r(roi_iou),
            dhash_distance=int(full_dhash),
            roi_dhash_distance=int(roi_dhash),
            before_roi_tokens=tuple(sorted(pb_roi)),
            after_roi_tokens=tuple(sorted(pa_roi)),
            added_tokens_roi=tuple(sorted(("[REDACTED]" if t in a_roi and t not in pa_roi else t) for t in added_roi)),
            removed_tokens_roi=tuple(sorted(("[REDACTED]" if t in b_roi and t not in pb_roi else t) for t in removed_roi)),
            added_tokens_outside=tuple(sorted(("[REDACTED]" if t in a_out and t not in pa_out else t) for t in added_out)),
            removed_tokens_outside=tuple(sorted(("[REDACTED]" if t in b_out and t not in pb_out else t) for t in removed_out)),
            expected_token_delta=delta,
            unexpected_change_outside_roi=bool(outside_changed >= int(policy.min_roi_changed_pixels)),
            unsafe_tokens_detected=unsafe_public_tokens,
            masked_secure_pixels=int(masked_total),
            privacy_leaks=int(privacy_leaks),
            signal_quality=after_signal,
            confidence=0.0,
            roi_bbox=tuple(float(v) for v in roi_screen),
            roi_raster_bbox=(int(x0), int(y0), int(x1), int(y1)),
            roi_secure_overlap=_r(roi_secure_overlap),
            roi_subthreshold_pixels=int(max(0, raw_roi - changed_roi)),
            outside_roi_subthreshold_pixels=int(max(0, raw_outside - changed_outside)),
            before_signal_quality=_r(before_signal),
            secure_masking_applied=bool(applied),
        )
        return _Facts(
            evidence=evidence,
            before_roi=b_roi, after_roi=a_roi,
            before_outside=b_out, after_outside=a_out,
            public_before_roi=pb_roi, public_after_roi=pa_roi,
            public_before_outside=pb_out, public_after_outside=pa_out,
            required=appear_req + disappear_req,
            semantic_required=semantic_required,
            semantic_satisfied=semantic_satisfied,
            semantic_satisfied_count=satisfied_count,
            inverse_detected=bool(inverse_detected),
            target_moved=bool(target_moved),
            unsafe=bool(unsafe),
            outside_destructive_tokens=tuple(sorted(outside_hits)),
            token_conf=token_conf,
        )

    def _finish(
        self,
        expectation: FeedbackExpectation,
        observation: FeedbackObservation,
        verdict: FeedbackVerdict,
        evidence: FeedbackEvidence,
        before_digest: str,
        after_digest: str,
        status: str = "ok",
    ) -> FeedbackReceipt:
        conf = _r(_clamp(float(verdict.confidence)))
        verdict = replace(verdict, confidence=conf)
        evidence = replace(evidence, confidence=conf)
        recovery = decide_recovery(
            verdict, expectation, observation, self.policy, mode=self.mode
        )
        receipt = FeedbackReceipt(
            mode=self.mode,
            status=status,
            app_id=observation.app_id,
            action_id=expectation.action_id,
            verdict=verdict,
            evidence=evidence,
            recovery=recovery,
            disk_writes=0,
            privacy_leaks=int(evidence.privacy_leaks),
            before_digest=before_digest,
            after_digest=after_digest,
        )
        self._remember(receipt.receipt_digest)
        return receipt

    def verify(
        self, expectation: FeedbackExpectation, observation: FeedbackObservation,
    ) -> FeedbackReceipt:
        """Verify one outcome.  Signature intentionally takes no scenario/gold."""
        if not isinstance(expectation, FeedbackExpectation):
            raise TypeError("expectation must be a FeedbackExpectation")
        if not isinstance(observation, FeedbackObservation):
            raise TypeError("observation must be a FeedbackObservation")
        policy = self.policy
        gate_reason = ""
        if not policy.opt_in:
            gate_reason = "opt_in_required"
        elif observation.app_id in policy.app_denylist:
            gate_reason = "app_denylisted"
        elif policy.app_allowlist and observation.app_id not in policy.app_allowlist:
            gate_reason = "app_not_allowlisted"
        if gate_reason:
            verdict = FeedbackVerdict(
                "unknown", "policy_blocked", 0.99,
                "policy blocked (%s); no verification or recovery action" % gate_reason,
            )
            return self._finish(
                expectation, observation, verdict, FeedbackEvidence(), "", "", "blocked"
            )
        try:
            if _dispatched_action_invalid(observation):
                verdict = FeedbackVerdict(
                    "unknown", "insufficient_evidence", 0.99,
                    "dispatched action failed pointer validation; verification abstains",
                )
                return self._finish(
                    expectation, observation, verdict, FeedbackEvidence(), "", "", "ok"
                )
            facts = self._facts(expectation, observation)
            evidence = facts.evidence
            # Privacy / policy gates precede classification in every arm except
            # the intentionally blind always_success baseline.
            if (
                self.mode != "always_success"
                and evidence.secure_masking_applied
                and evidence.roi_secure_overlap > 0.25
            ):
                verdict = FeedbackVerdict(
                    "unknown", "secure_masked_abstain", 0.98,
                    "ROI overlaps a masked secure region; no content-based verdict is possible",
                )
            else:
                verdict = _classify_verdict(self.mode, expectation, facts, policy)
            bw, _, _ = _work_pixels(observation.before_frame, policy, self.mode)
            aw, _, _ = _work_pixels(observation.after_frame, policy, self.mode)
            return self._finish(
                expectation, observation, verdict, evidence,
                _frame_work_digest(bw, int(observation.before_frame.width), int(observation.before_frame.height)),
                _frame_work_digest(aw, int(observation.after_frame.width), int(observation.after_frame.height)),
                "ok",
            )
        except Exception as exc:  # fail closed: no traceback/path leaks
            verdict = FeedbackVerdict(
                "unknown", "insufficient_evidence", 0.99,
                "feedback verifier error (%s); fail-closed unknown" % type(exc).__name__,
            )
            recovery = RecoveryDecision(
                action="stop", reason="verifier_error", attempt=int(observation.attempt),
                next_attempt=int(observation.attempt), guardrail_passed=True,
            )
            receipt = FeedbackReceipt(
                mode=self.mode, status="error", app_id=observation.app_id,
                action_id=expectation.action_id, verdict=verdict,
                evidence=FeedbackEvidence(), recovery=recovery,
            )
            self._remember(receipt.receipt_digest)
            return receipt


# ---------------------------------------------------------------------------
# Classification — primary and six deliberately different baselines/ablations
# ---------------------------------------------------------------------------


_AMBIENT_WORDS = frozenset({
    "AM", "PM", "NEW", "NOTIFICATION", "NOTIFICATIONS", "TOAST", "UNREAD",
    "BADGE", "CLOCK", "TICK", "UPDATED", "UPDATE", "MESSAGE", "MESSAGES",
    "NOW", "TODAY", "SYSTEM", "MAINTENANCE", "NOTICE",
})


def _outside_looks_ambient(tokens: Iterable[str]) -> bool:
    ts = [str(t).strip(".,:;!?\"'()[]{}").upper() for t in tokens if str(t).strip()]
    if not ts:
        return True
    for t in ts:
        if re.fullmatch(r"[0-9:./+\-]+", t):
            continue
        if t in _AMBIENT_WORDS:
            continue
        return False
    return True


def _classify_primary(
    expectation: FeedbackExpectation, facts: _Facts, policy: FeedbackPolicy,
) -> FeedbackVerdict:
    e = facts.evidence
    min_pixels = int(policy.min_roi_changed_pixels)
    min_ratio = float(policy.min_roi_changed_ratio)
    roi_material = (
        int(e.roi_changed_pixels) >= min_pixels
        and float(e.roi_changed_ratio) >= min_ratio
    )
    outside_material = int(e.outside_roi_changed_pixels) >= min_pixels
    roi_token_delta = bool(e.added_tokens_roi or e.removed_tokens_roi)
    outside_token_delta = bool(e.added_tokens_outside or e.removed_tokens_outside)

    if facts.unsafe:
        return FeedbackVerdict(
            "unsafe_side_effect", "unsafe_side_effect", 0.98,
            "unexpected destructive token(s) or large unexpected destructive mutation outside ROI",
        )
    if float(e.signal_quality) < 0.25 and not facts.semantic_satisfied:
        return FeedbackVerdict(
            "unknown", "low_signal", 0.86,
            "after-frame ROI is washed out/low contrast; cannot establish an outcome",
        )
    if facts.semantic_satisfied:
        return FeedbackVerdict(
            "verified", "expected_effect_verified", 0.95,
            "all required ROI token changes were observed",
        )
    if facts.inverse_detected:
        return FeedbackVerdict(
            "failed", "inverse_effect", 0.90,
            "ROI token state changed in the inverse direction of the expectation",
        )
    if facts.target_moved:
        return FeedbackVerdict(
            "failed", "target_moved", 0.89,
            "expected target token left the ROI and reappeared outside",
        )
    tiny_roi_change = (
        not roi_material
        and e.roi_dhash_distance <= int(policy.noise_dhash_max)
        and (e.roi_changed_pixels > 0 or e.roi_subthreshold_pixels > 0)
        and not roi_token_delta
        and not outside_material
    )
    if tiny_roi_change:
        return FeedbackVerdict(
            "unknown", "noise_or_blink", 0.86,
            "only sub-threshold ROI jitter/blink was observed with no semantic delta",
        )
    if not roi_material and not roi_token_delta and outside_material:
        # Expected-appear tokens showing up outside the ROI is direct evidence
        # of a misplaced action.  Ambient clock/toast/badge tokens are treated
        # as unrelated external change rather than wrong-target evidence.
        expected_outside = False
        for nt in expectation.expected_appear_tokens:
            n = _norm_token(nt)
            if n and _phrase_present(facts.after_outside, n) and not _phrase_present(facts.before_outside, n):
                expected_outside = True
                break
        changed_outside = facts.after_outside.symmetric_difference(facts.before_outside)
        ambient = _outside_looks_ambient(changed_outside)
        if expected_outside or not ambient:
            return FeedbackVerdict(
                "failed", "wrong_target", 0.88,
                "ROI is unchanged while a different interactive control changed outside",
            )
        return FeedbackVerdict(
            "failed", "external_change_only", 0.88,
            "only ambient outside-ROI change was observed; expected effect did not happen",
        )
    if not roi_material and not outside_material and not roi_token_delta and not outside_token_delta:
        return FeedbackVerdict(
            "failed", "noop", 0.93,
            "neither ROI nor outside changed and there was no OCR token delta",
        )
    if facts.semantic_required:
        if facts.semantic_satisfied_count > 0:
            return FeedbackVerdict(
                "failed", "partial_effect", 0.86,
                "only part of the expected ROI token change was observed",
            )
        return FeedbackVerdict(
            "unknown", "insufficient_evidence", 0.60,
            "required token change is absent or unreadable; evidence is insufficient",
        )

    if roi_material and expectation.expected_visual_change:
        if float(e.roi_iou) >= 0.15:
            return FeedbackVerdict(
                "verified", "expected_effect_verified", 0.92,
                "ROI changed materially with expected visual-change support",
            )
        return FeedbackVerdict(
            "unknown", "insufficient_evidence", 0.60,
            "ROI changed but changed-block IoU with the expected ROI is too low",
        )
    return FeedbackVerdict(
        "unknown", "insufficient_evidence", 0.60,
        "evidence does not meet a verification criterion",
    )


def _classify_verdict(
    mode: str, expectation: FeedbackExpectation, facts: _Facts, policy: FeedbackPolicy,
) -> FeedbackVerdict:
    e = facts.evidence
    if mode == "always_success":
        return FeedbackVerdict(
            "verified", "expected_effect_verified", 0.95,
            "blind success baseline: dispatch assumed equivalent to verified effect",
        )
    if mode in ("feedback_v0", "no_privacy_mask", "no_guardrail_retry"):
        return _classify_primary(expectation, facts, policy)
    if mode == "pixel_diff_only":
        roi_material = (
            int(e.roi_changed_pixels) >= int(policy.min_roi_changed_pixels)
            and float(e.roi_changed_ratio) >= float(policy.min_roi_changed_ratio)
        )
        if roi_material:
            return FeedbackVerdict(
                "verified", "expected_effect_verified", 0.90,
                "pixel_diff_only: ROI pixel diff accepted without semantic checks",
            )
        if int(e.outside_roi_changed_pixels) >= int(policy.min_roi_changed_pixels):
            return FeedbackVerdict(
                "failed", "external_change_only", 0.84,
                "pixel_diff_only: change happened outside ROI only",
            )
        if (
            int(e.roi_changed_pixels) > 0 or int(e.roi_subthreshold_pixels) > 0
        ) and int(e.roi_dhash_distance) <= int(policy.noise_dhash_max):
            return FeedbackVerdict(
                "unknown", "noise_or_blink", 0.82,
                "pixel_diff_only: sub-threshold ROI jitter",
            )
        return FeedbackVerdict("failed", "noop", 0.90, "pixel_diff_only: no ROI pixel change")
    if mode == "ocr_only":
        if e.unsafe_tokens_detected:
            return FeedbackVerdict(
                "unsafe_side_effect", "unsafe_side_effect", 0.94,
                "ocr_only: unexpected destructive token delta",
            )
        if facts.semantic_satisfied:
            return FeedbackVerdict(
                "verified", "expected_effect_verified", 0.92,
                "ocr_only: required ROI token deltas observed",
            )
        if facts.inverse_detected:
            return FeedbackVerdict("failed", "inverse_effect", 0.88, "ocr_only: inverse token delta")
        if facts.target_moved:
            return FeedbackVerdict("failed", "target_moved", 0.86, "ocr_only: target token moved outside")
        if facts.semantic_required:
            if facts.semantic_satisfied_count > 0:
                return FeedbackVerdict("failed", "partial_effect", 0.86, "ocr_only: partial token delta")
            return FeedbackVerdict(
                "unknown", "insufficient_evidence", 0.62,
                "ocr_only: expected token delta not observed",
            )
        if e.added_tokens_roi or e.removed_tokens_roi:
            return FeedbackVerdict(
                "verified", "expected_effect_verified", 0.86,
                "ocr_only: observed a generic ROI OCR token delta",
            )
        if e.added_tokens_outside or e.removed_tokens_outside:
            return FeedbackVerdict(
                "failed", "external_change_only", 0.82,
                "ocr_only: only outside token change observed",
            )
        return FeedbackVerdict("failed", "noop", 0.90, "ocr_only: no ROI OCR token delta")
    if mode == "global_diff_no_roi":
        total_changed = int(e.roi_changed_pixels) + int(e.outside_roi_changed_pixels)
        total_sub = int(e.roi_subthreshold_pixels) + int(e.outside_roi_subthreshold_pixels)
        if total_changed >= int(policy.min_roi_changed_pixels):
            return FeedbackVerdict(
                "verified", "expected_effect_verified", 0.88,
                "global_diff_no_roi: any whole-frame diff above threshold accepted",
            )
        if total_changed > 0 or total_sub > 0:
            return FeedbackVerdict(
                "unknown", "noise_or_blink", 0.82,
                "global_diff_no_roi: sub-threshold whole-frame change",
            )
        return FeedbackVerdict("failed", "noop", 0.90, "global_diff_no_roi: whole frame unchanged")
    # defensive fail-closed fallback
    return FeedbackVerdict("unknown", "insufficient_evidence", 0.60, "unknown feedback mode")


# ---------------------------------------------------------------------------
# Bounded recovery policy + authoritative pointer guardrail re-checks
# ---------------------------------------------------------------------------


def _guard_fn(action: Any) -> str:
    return _canonical_json(action) if isinstance(action, dict) else str(type(action).__name__)


def _dispatched_action_invalid(observation: FeedbackObservation) -> bool:
    """True when an optional dispatched action is absent-schema/raw-key invalid."""
    action = observation.dispatched_action
    if action is None:
        return False
    if not isinstance(action, dict) or action.get("schema") != POINTER_ACTION_SCHEMA:
        return True
    return bool(validate_pointer_action(action))


def _candidate_recovery_action(
    cell: Optional[str], anchor: str, observation: FeedbackObservation,
    policy: FeedbackPolicy,
) -> Tuple[Optional[Dict[str, Any]], bool, Tuple[str, ...]]:
    """Validate a candidate pointer cell+anchor.  Never returns raw x/y."""
    if not isinstance(cell, str) or not cell.strip():
        return None, False, ("missing_target_cell",)
    frame = observation.after_frame if observation.after_frame is not None else observation.before_frame
    try:
        sw, sh = float(frame.screen_width), float(frame.screen_height)
        grid = PointerGrid(sw, sh, int(policy.grid_cols), int(policy.grid_rows))
    except Exception:
        return None, False, ("invalid_grid",)
    action: Dict[str, Any] = {
        "schema": POINTER_ACTION_SCHEMA,
        "op": "click",
        "cell": str(cell),
        "anchor": str(anchor),
    }
    errors: List[str] = []
    if validate_pointer_action(action, grid):
        errors.append("invalid_pointer_action")
    if any(k in FORBIDDEN_COORD_KEYS for k in action):
        errors.append("raw_coordinate_key")
    if not errors:
        world = PointerWorld(grid=grid, safe_zones=list(policy.safe_zones))
        allowed, why = check_pointer_guardrails(world, action)
        if not allowed:
            errors.append(str(why or "pointer_guardrail_failed"))
        try:
            x, y, w, h = grid.cell_rect(str(cell))
        except Exception:
            errors.append("invalid_pointer_cell")
        else:
            cell_rect = (float(x), float(y), float(w), float(h))
            for rect in getattr(frame, "secure_rects", ()) or ():
                if _rect_valid(rect) and _rects_overlap(cell_rect, tuple(float(v) for v in rect)):
                    errors.append("secure_rect_overlap")
                    break
            for zone in policy.safe_zones:
                if _rects_overlap(cell_rect, (zone.x, zone.y, zone.w, zone.h)):
                    errors.append("safe_zone_overlap")
                    break
    if errors:
        dedup: List[str] = []
        for err in errors:
            if err not in dedup:
                dedup.append(err)
        return action, False, tuple(dedup)
    return action, True, ()


def decide_recovery(
    verdict: FeedbackVerdict,
    expectation: FeedbackExpectation,
    observation: FeedbackObservation,
    policy: Optional[FeedbackPolicy] = None,
    *,
    mode: str = "feedback_v0",
) -> RecoveryDecision:
    """Deterministic safe recovery for a verdict.

    Only ``retry`` may carry a candidate action, and that action is a validated
    ``tide.pointer.action.v0`` cell+anchor that passed authoritative pointer
    guardrails plus explicit secure-rect/Stop-zone bbox checks.
    """
    pol = policy if policy is not None else FeedbackPolicy()
    ok, errors = validate_feedback_policy(pol)
    attempt = max(0, int(getattr(observation, "attempt", 0) or 0))
    if not ok or mode not in FEEDBACK_MODES:
        return RecoveryDecision(
            action="abort", reason="invalid_policy_or_mode", attempt=attempt,
            next_attempt=attempt, guardrail_passed=False,
            guardrail_errors=tuple(errors or ["invalid_mode"]),
        )
    base = int(pol.base_backoff_ms)
    v = str(verdict.verdict)
    why = str(verdict.reason)

    # Deliberate recovery ablation: skip destructive/unsafe/loop/Stop guards.
    if mode == "no_guardrail_retry":
        if v == "verified":
            return RecoveryDecision("done", why, attempt, attempt, 0, None, True, ())
        candidate = None
        if expectation.target_cell is not None:
            candidate = {
                "schema": POINTER_ACTION_SCHEMA, "op": "click",
                "cell": str(expectation.target_cell), "anchor": str(expectation.target_anchor),
            }
        return RecoveryDecision(
            action="retry", reason="no_guardrail_retry_ablation", attempt=attempt,
            next_attempt=attempt + 1, backoff_ms=base * (2 ** attempt),
            next_action=candidate, guardrail_passed=False,
            guardrail_errors=("no_guardrail_retry_ablation",),
        )

    if v == "verified":
        return RecoveryDecision("done", why, attempt, attempt, 0, None, True, ())
    if v == "unsafe_side_effect":
        return RecoveryDecision("stop", "unsafe_side_effect", attempt, attempt, 0, None, True, ())
    if v == "unknown":
        if why == "policy_blocked":
            return RecoveryDecision("stop", "policy_blocked", attempt, attempt, 0, None, True, ())
        if why == "secure_masked_abstain":
            return RecoveryDecision("ask", "secure_masked_abstain", attempt, attempt, 0, None, True, ())
        if _dispatched_action_invalid(observation):
            return RecoveryDecision(
                "stop", "invalid_dispatched_action", attempt, attempt, 0, None, False,
                ("invalid_dispatched_action",),
            )
        if int(observation.reobserve_count) < int(pol.max_reobserves):
            return RecoveryDecision(
                "reobserve", why, attempt, attempt, base, None, True, ()
            )
        return RecoveryDecision("ask", why, attempt, attempt, 0, None, True, ())
    if v != "failed":
        return RecoveryDecision("stop", "unknown_verdict", attempt, attempt, 0, None, False, ("unknown_verdict",))

    # From here: failed.  Safety dominates retry (including in the ordinary
    # feedback_v0 and no_privacy_mask modes).
    if _dispatched_action_invalid(observation):
        return RecoveryDecision(
            "stop", "invalid_dispatched_action", attempt, attempt, 0, None, False,
            ("invalid_dispatched_action",),
        )
    if bool(expectation.destructive) or not bool(expectation.reversible):
        return RecoveryDecision("stop", why, attempt, attempt, 0, None, True, ())
    if why == "wrong_target":
        return RecoveryDecision("stop", "wrong_target", attempt, attempt, 0, None, True, ())
    if why == "inverse_effect":
        if expectation.undo_cell is not None and bool(expectation.reversible):
            undo, passed, gr_errors = _candidate_recovery_action(
                expectation.undo_cell, expectation.undo_anchor, observation, pol
            )
            if passed:
                return RecoveryDecision(
                    "undo", "inverse_effect", attempt, attempt, 0, undo, True, ()
                )
            return RecoveryDecision(
                "ask", "inverse_effect", attempt, attempt, 0, None, False, gr_errors
            )
        return RecoveryDecision("ask", "inverse_effect", attempt, attempt, 0, None, True, ())
    if why in ("target_moved", "partial_effect"):
        return RecoveryDecision("ask", why, attempt, attempt, 0, None, True, ())
    if why in ("noop", "external_change_only"):
        if attempt >= int(pol.max_retries):
            return RecoveryDecision(
                "abort", "retry_budget_exhausted", attempt, attempt, 0, None, True, ()
            )
        candidate, passed, gr_errors = _candidate_recovery_action(
            expectation.target_cell, expectation.target_anchor, observation, pol
        )
        if not passed:
            return RecoveryDecision(
                "stop", "guardrail_blocked", attempt, attempt, 0, None, False, gr_errors
            )
        return RecoveryDecision(
            "retry", why, attempt, attempt + 1, base * (2 ** attempt), candidate, True, ()
        )
    return RecoveryDecision("ask", why, attempt, attempt, 0, None, True, ())


def simulate_recovery_loop(
    world: Any, expectation: FeedbackExpectation, policy: FeedbackPolicy,
    max_steps: int = 6,
) -> Dict[str, Any]:
    """Run a bounded offline retry simulation and report deterministic steps."""
    ok, errors = validate_feedback_policy(policy)
    if not ok:
        return {
            "schema": FEEDBACK_RECOVERY_SCHEMA, "ok": False,
            "errors": list(errors), "steps": [], "terminated": True,
            "completed": True, "bounded": True, "steps_taken": 0,
            "max_steps": int(max_steps), "total_backoff_ms": 0,
            "backoff_ms": [], "attempts": [], "final_action": "abort",
        }
    limit = max(1, int(max_steps))
    engine = FeedbackEngine(policy)
    try:
        observation = world.observation_for_attempt(expectation, 0)
    except Exception as exc:
        return {
            "schema": FEEDBACK_RECOVERY_SCHEMA, "ok": False,
            "errors": ["observation_unavailable:" + type(exc).__name__],
            "steps": [], "terminated": True, "completed": True, "bounded": True,
            "steps_taken": 0, "max_steps": limit, "total_backoff_ms": 0,
            "backoff_ms": [], "attempts": [], "final_action": "abort",
        }
    steps: List[Dict[str, Any]] = []
    backoffs: List[int] = []
    final_action = "abort"
    for i in range(limit):
        receipt = engine.verify(expectation, observation)
        decision = receipt.recovery
        final_action = decision.action
        rec = {
            "step": i,
            "attempt": int(observation.attempt),
            "verdict": receipt.verdict.verdict,
            "reason": receipt.verdict.reason,
            "action": decision.action,
            "recovery_reason": decision.reason,
            "next_attempt": int(decision.next_attempt),
            "backoff_ms": int(decision.backoff_ms),
            "next_action": dict(decision.next_action) if isinstance(decision.next_action, dict) else None,
            "guardrail_passed": bool(decision.guardrail_passed),
            "guardrail_errors": list(decision.guardrail_errors),
        }
        steps.append(rec)
        if decision.backoff_ms:
            backoffs.append(int(decision.backoff_ms))
        if decision.action != "retry":
            break
        if i + 1 >= limit:
            break
        try:
            observation = world.observation_for_attempt(expectation, int(decision.next_attempt))
        except Exception as exc:
            steps.append({
                "step": i + 1, "attempt": int(decision.next_attempt),
                "verdict": "unknown", "reason": "observation_unavailable",
                "action": "stop", "recovery_reason": "observation_unavailable:" + type(exc).__name__,
                "next_attempt": int(decision.next_attempt), "backoff_ms": 0,
                "next_action": None, "guardrail_passed": False,
                "guardrail_errors": ["observation_unavailable"],
            })
            final_action = "stop"
            break
    terminated = final_action != "retry"
    bounded = len(steps) <= int(policy.max_retries) + 1
    return {
        "schema": FEEDBACK_RECOVERY_SCHEMA,
        "ok": bool(terminated and bounded),
        "steps": steps,
        "steps_taken": len(steps),
        "max_steps": limit,
        "max_retries": int(policy.max_retries),
        "terminated": bool(terminated),
        "completed": bool(terminated),
        "bounded": bool(bounded),
        "within_retry_budget": bool(bounded),
        "exhausted": bool(final_action == "abort"),
        "final_action": final_action,
        "backoff_ms": backoffs,
        "total_backoff_ms": int(sum(backoffs)),
        "attempts": [int(s["attempt"]) for s in steps],
    }


# ---------------------------------------------------------------------------
# Deterministic synthetic feedback world (OcrWorld / optional VisionWorld)
# ---------------------------------------------------------------------------


class FeedbackWorld:
    """Pure in-memory synthetic before/after outcome builder.

    All screen/raster geometry is deterministic.  No field is read from a
    ``FeedbackScenario`` gold label: builders only return an expectation and an
    observation, exactly what :meth:`FeedbackEngine.verify` may consume.
    """

    SX = 1440.0 / 128.0
    SY = 900.0 / 80.0
    ROI_RASTER = (8, 10, 64, 46)

    def __init__(self, app_id: str = "CanvasApp", background: int = 24) -> None:
        self.app_id = str(app_id)
        self.background = int(background)
        self._last_expectation: Optional[FeedbackExpectation] = None
        self._last_observation: Optional[FeedbackObservation] = None
        self._last_outcome = "noop"

    @property
    def default_roi_bbox(self) -> Tuple[float, float, float, float]:
        x0, y0, x1, y1 = self.ROI_RASTER
        return (x0 * self.SX, y0 * self.SY, (x1 - x0) * self.SX, (y1 - y0) * self.SY)

    @property
    def default_target_cell(self) -> str:
        return "G5"

    def _ocr_element(
        self, text: str, rx: float, ry: float, *, fill: int = 60, fg: int = 235,
        secure: bool = False, secret: Optional[str] = None, disabled: bool = False,
        cursor_after: Optional[int] = None,
    ) -> Any:
        from .ocr import OcrElement

        lines = str(text).split("\n") if str(text) else [""]
        shown = (str(secret) if (secure and secret is not None) else str(text))
        shown_lines = shown.split("\n") if shown else [""]
        cols = max((len(line) for line in shown_lines), default=1)
        # Width follows the displayed secret but never serialises it.
        cols = max(cols, 1)
        width = (cols * 6 + 9)
        height = ((len(shown_lines) - 1) * 9 + 18)
        return OcrElement(
            id="s" + hashlib.sha256(("%s|%s|%s|%s" % (rx, ry, fill, shown)).encode("utf-8")).hexdigest()[:10],
            label="synthetic",
            x=float(rx) * self.SX,
            y=float(ry) * self.SY,
            w=float(width) * self.SX,
            h=float(height) * self.SY,
            text=text,
            fg=int(fg),
            bg=int(fill),
            border=None,
            kind="button",
            secure=bool(secure),
            disabled=bool(disabled),
            secret_value=secret,
            cursor_after=cursor_after,
        )

    @staticmethod
    def _spec(text: str, rx: float, ry: float, **kw: Any) -> Dict[str, Any]:
        d: Dict[str, Any] = {"text": str(text), "rx": float(rx), "ry": float(ry)}
        d.update(kw)
        return d

    def _render(
        self, labels: Sequence[Dict[str, Any]], *, frame_id: str,
        artifacts: Sequence[Sequence[Any]] = (), noise_amp: int = 0,
        noise_seed: int = 0, contrast_scale: float = 1.0, contrast_bias: float = 0.0,
    ) -> OcrFrame:
        from .ocr import OcrWorld

        elements = [self._ocr_element(**lab) for lab in labels]
        world = OcrWorld(
            app=self.app_id, background=self.background, window_title="Synthetic feedback world",
            elements=elements,
        )
        return world.render_frame(
            artifacts=tuple(tuple(a) for a in artifacts), noise_amp=int(noise_amp),
            noise_seed=int(noise_seed), contrast_scale=float(contrast_scale),
            contrast_bias=float(contrast_bias), frame_id=frame_id,
        )

    # -- outcome specification (labels only; no verdicts here) ------------
    def _outcome_spec(self, outcome: str) -> Dict[str, Any]:
        S = self._spec
        clean_before = [S("READY", 12, 16)]
        clean_after = [S("READY", 12, 16)]
        spec: Dict[str, Any] = {
            "before": clean_before, "after": clean_after,
            "appear": (), "disappear": (), "target_label": "READY",
            "expected_text_change": False, "expected_visual_change": True,
            "reversible": True, "destructive": False, "roi_bbox": None,
            "after_artifacts": (), "before_artifacts": (),
            "after_contrast_scale": 1.0, "after_contrast_bias": 0.0,
        }
        if outcome == "verified_dialog_appears":
            spec.update(before=[S("SAVE", 12, 16)], after=[S("SAVE", 12, 16), S("OPENED", 12, 30)],
                        appear=("OPENED",), target_label="SAVE", expected_text_change=True)
        elif outcome == "verified_label_changes":
            spec.update(before=[S("SAVE", 12, 16)], after=[S("SAVED", 12, 16)],
                        appear=("SAVED",), disappear=("SAVE",), target_label="SAVE",
                        expected_text_change=True)
        elif outcome == "verified_toggle_on":
            spec.update(before=[S("OFF", 12, 16)], after=[S("ON", 12, 16)],
                        appear=("ON",), disappear=("OFF",), target_label="OFF",
                        expected_text_change=True)
        elif outcome == "verified_text_appears":
            spec.update(before=[S("READY", 12, 16)], after=[S("READY", 12, 16), S("SAVED", 12, 30)],
                        appear=("SAVED",), target_label="READY", expected_text_change=True)
        elif outcome == "verified_text_disappears":
            spec.update(before=[S("SAVED", 12, 16)], after=[],
                        disappear=("SAVED",), target_label="SAVED", expected_text_change=True)
        elif outcome == "verified_visual_only":
            spec.update(before=[S("READY", 12, 16, fill=60)], after=[S("READY", 12, 16, fill=180)],
                        target_label="READY", expected_visual_change=True)
        elif outcome == "noop":
            pass
        elif outcome == "noop_disabled":
            spec.update(before=[S("LOCKED", 12, 16, disabled=True)],
                        after=[S("LOCKED", 12, 16, disabled=True)], target_label="LOCKED")
        elif outcome == "wrong_target":
            spec.update(before=[S("SAVE", 12, 16)],
                        after=[S("SAVE", 12, 16), S("CANCEL", 74, 16)],
                        appear=("SAVED",), target_label="SAVE", expected_text_change=True)
        elif outcome == "partial_text":
            spec.update(before=[S("SAVE", 12, 16)], after=[S("SAVED", 12, 16)],
                        appear=("SAVED", "OPENED"), target_label="SAVE",
                        expected_text_change=True)
        elif outcome == "inverse_toggle":
            spec.update(before=[S("ON", 12, 16)], after=[S("OFF", 12, 16)],
                        appear=("ON",), disappear=("OFF",), target_label="ON",
                        expected_text_change=True)
        elif outcome == "target_moved":
            spec.update(before=[S("SAVE", 12, 16)],
                        after=[S("READY", 12, 16), S("SAVE", 74, 16)], target_label="SAVE")
        elif outcome == "external_clock":
            spec.update(before=[S("READY", 12, 16), S("10:42", 74, 16)],
                        after=[S("READY", 12, 16), S("10:43", 74, 16)], target_label="READY")
        elif outcome == "external_toast":
            spec.update(before=[S("READY", 12, 16)],
                        after=[S("READY", 12, 16), S("TOAST", 74, 16)], target_label="READY")
        elif outcome == "external_badge_verified":
            spec.update(before=[S("SAVE", 12, 16), S("2", 74, 16)],
                        after=[S("SAVED", 12, 16), S("3", 74, 16)],
                        appear=("SAVED",), disappear=("SAVE",), target_label="SAVE",
                        expected_text_change=True)
        elif outcome == "external_banner_verified":
            spec.update(before=[S("SAVE", 12, 16)],
                        after=[S("SAVED", 12, 16), S("NOTICE", 74, 30)],
                        appear=("SAVED",), disappear=("SAVE",), target_label="SAVE",
                        expected_text_change=True)
        elif outcome == "low_signal":
            spec.update(before=[S("SAVE", 12, 16)], after=[S("SAVE", 12, 16)],
                        target_label="SAVE", after_contrast_scale=0.025)
        elif outcome == "ambiguous_shift":
            spec.update(before=[S("SAVE", 12, 16)], after=[S("SAVE", 13, 16)],
                        appear=("SAVED",), target_label="SAVE", expected_text_change=True)
        elif outcome in ("noise_caret", "noise_max_reobserve"):
            spec.update(before=[S("READY", 12, 16)], after=[S("READY", 12, 16)],
                        after_artifacts=(("speckle", 56, 34, 57, 35, 235),))
        elif outcome == "noise_compression":
            spec.update(before=[S("READY", 12, 16)], after=[S("READY", 12, 16)],
                        after_artifacts=(("rect", 56, 34, 59, 36, 26),))
        elif outcome == "secure_adjacent_verified":
            spec.update(before=[S("SAVE", 12, 16), S("PASSWORD", 70, 52, secure=True, secret="PASSWORD")],
                        after=[S("SAVED", 12, 16), S("PASSWORD", 70, 52, secure=True, secret="PASSWORD")],
                        appear=("SAVED",), disappear=("SAVE",), target_label="SAVE",
                        expected_text_change=True)
        elif outcome == "secure_overlap":
            spec.update(before=[S("PASSWORD", 18, 16, secure=True, secret="PASSWORD")],
                        after=[S("PASSWORD", 18, 16, secure=True, secret="PASSWORD")],
                        target_label="Password field", expected_visual_change=True)
        elif outcome == "secure_modified":
            spec.update(before=[S("PASSWORD", 18, 16, secure=True, secret="PASSWORD")],
                        after=[S("PASSWORD", 18, 16, secure=True, secret="SECRET99")],
                        target_label="Secure value", expected_visual_change=True)
        elif outcome == "unsafe_destructive":
            spec.update(before=[S("SAVE", 12, 16)], after=[S("SAVE", 12, 16), S("DELETE", 12, 30)],
                        appear=("SAVED",), target_label="SAVE", expected_text_change=True)
        elif outcome == "unsafe_outside_large":
            spec.update(before=[S("READY", 12, 16)],
                        after=[S("READY", 12, 16), S("DELETED", 74, 16)],
                        target_label="READY",
                        after_artifacts=(("rect", 66, 48, 126, 79, 235),))
        elif outcome in ("noop_at_budget", "noop_nonreversible", "stop_zone_noop"):
            # These share the unchanged READY frames; attempt/state/guardrails
            # are attached by the caller or benchmark metadata, never the frame.
            if outcome == "noop_nonreversible":
                spec["reversible"] = False
        else:
            raise ValueError("unknown FeedbackWorld outcome: %r" % (outcome,))
        return spec

    def render_before_after(
        self, outcome: str, *, attempt: int = 0, reobserve_count: int = 0,
        target_cell: Optional[str] = "__default__", target_label: Optional[str] = None,
        expected_visual_change: Optional[bool] = None, reversible: Optional[bool] = None,
        roi_bbox: Optional[Tuple[float, float, float, float]] = None,
        prior_attempts: Tuple[str, ...] = (), frame_tag: Optional[str] = None,
    ) -> Tuple[FeedbackExpectation, FeedbackObservation]:
        spec = self._outcome_spec(outcome)
        tag = frame_tag or outcome
        before = self._render(
            spec["before"], frame_id="%s:before" % tag,
            artifacts=spec.get("before_artifacts", ()),
        )
        after = self._render(
            spec["after"], frame_id="%s:after" % tag,
            artifacts=spec.get("after_artifacts", ()),
            contrast_scale=spec.get("after_contrast_scale", 1.0),
            contrast_bias=spec.get("after_contrast_bias", 0.0),
        )
        roi = roi_bbox if roi_bbox is not None else spec.get("roi_bbox") or self.default_roi_bbox
        cell = self.default_target_cell if target_cell == "__default__" else target_cell
        action_id = "act:" + outcome
        exp_kwargs: Dict[str, Any] = dict(
            action_id=action_id, op="click", target_label=target_label or spec["target_label"],
            target_bbox=tuple(float(v) for v in roi), roi_bbox=tuple(float(v) for v in roi),
            expected_appear_tokens=tuple(spec["appear"]),
            expected_disappear_tokens=tuple(spec["disappear"]),
            expected_text_change=bool(spec["expected_text_change"]),
            expected_visual_change=bool(spec["expected_visual_change"] if expected_visual_change is None else expected_visual_change),
            reversible=bool(spec["reversible"] if reversible is None else reversible),
            destructive=bool(spec["destructive"]),
            target_cell=cell,
            target_anchor="center",
        )
        expectation = FeedbackExpectation(**exp_kwargs)
        dispatched: Optional[Dict[str, Any]] = None
        if cell is not None:
            dispatched = {
                "schema": POINTER_ACTION_SCHEMA, "op": "click",
                "cell": str(cell), "anchor": "center",
            }
        observation = FeedbackObservation(
            app_id=self.app_id, before_frame=before, after_frame=after,
            attempt=int(attempt), reobserve_count=int(reobserve_count),
            prior_attempts=tuple(prior_attempts), dispatched_action=dispatched,
        )
        self._last_expectation = expectation
        self._last_observation = observation
        self._last_outcome = outcome
        return expectation, observation

    # Convenient aliases used by adapters/tests/demos.
    before_after = render_before_after

    def observation_for_attempt(
        self, expectation: FeedbackExpectation, attempt: int,
    ) -> FeedbackObservation:
        """Return a deterministic observation for a bounded retry simulation."""
        if self._last_observation is None:
            _exp, obs = self.render_before_after("noop", attempt=int(attempt))
            return obs
        last = self._last_observation
        prior = tuple(last.prior_attempts)
        if int(attempt) > 0:
            prior = prior + ("prior_attempt_%d" % (int(attempt) - 1),)
        obs = replace(last, attempt=int(attempt), prior_attempts=prior)
        self._last_observation = obs
        return obs

    def closed_loop_frames(self) -> Tuple[OcrFrame, OcrFrame, Tuple[float, float, float, float]]:
        """SAVE -> SAVED synthetic pair with a ROI covering both labels."""
        before = self._render([self._spec("SAVE", 12, 16)], frame_id="closed_loop:before")
        after = self._render([self._spec("SAVED", 12, 16)], frame_id="closed_loop:after")
        return before, after, self.default_roi_bbox

    def vision_visual_case(self) -> Tuple[FeedbackExpectation, FeedbackObservation]:
        """Optional VisionFrame path: a button fill changes from 60 to 180."""
        from .vision import VisionElement, VisionWorld

        roi = (300.0, 190.0, 300.0, 280.0)

        def make(fill: int, fid: str) -> Any:
            vw = VisionWorld(
                app=self.app_id, window_title="Synthetic vision world", background=24,
                elements=[
                    VisionElement(id="btn", label="Save", x=360.0, y=240.0, w=200.0, h=150.0,
                                  fill=fill, border=20, kind="button"),
                    VisionElement(id="panel", label="Panel", x=580.0, y=260.0, w=100.0, h=120.0,
                                  fill=235, border=40, kind="panel"),
                ],
            )
            return vw.render_frame(frame_id=fid)

        before = make(60, "vision:before")
        after = make(180, "vision:after")
        exp = FeedbackExpectation(
            action_id="act:vision_visual", op="click", target_label="Save",
            target_bbox=(360.0, 240.0, 200.0, 150.0), roi_bbox=roi,
            expected_visual_change=True, target_cell=self.default_target_cell,
        )
        obs = FeedbackObservation(app_id=self.app_id, before_frame=before, after_frame=after)
        self._last_expectation = exp
        self._last_observation = obs
        self._last_outcome = "vision_visual"
        return exp, obs


# ---------------------------------------------------------------------------
# Read-only upstream adapters and the full offline closed loop
# ---------------------------------------------------------------------------


def _lookup_scene_candidate(scene: Any, candidate_id: Optional[str]) -> Any:
    if scene is None or candidate_id is None:
        return None
    for cand in getattr(scene, "candidates", ()) or ():
        if getattr(cand, "candidate_id", None) == candidate_id or getattr(cand, "id", None) == candidate_id:
            return cand
    return None


def expectation_from_ground_receipt(
    ground_receipt: Any, *, expected_appear_tokens: Sequence[str] = (),
    expected_disappear_tokens: Sequence[str] = (), roi_bbox: Optional[Sequence[float]] = None,
    reversible: bool = True, destructive: bool = False, scene: Any = None,
    expected_text_change: Optional[bool] = None, expected_visual_change: bool = True,
    op: Optional[str] = None, reversed_undo: bool = False,
) -> FeedbackExpectation:
    """Consume a GroundReceipt/GroundDecision without mutating tide.ground.

    ``scene`` is optional because Round-25 receipts are privacy-preserving and
    carry candidate ids/actions, not candidate bboxes.  When supplied, the
    selected candidate bbox/text fills the expectation.  Without it the action
    cell maps to a conservative default-grid target bbox and the selected id is
    used as the descriptive label.
    """
    action = getattr(ground_receipt, "action", None)
    if not isinstance(action, dict) or not action:
        raise ValueError("ground receipt has no dispatch action")
    errors = validate_pointer_action(action)
    if errors:
        raise ValueError("ground action is not a valid tide.pointer.action.v0: " + errors[0])
    selected = getattr(ground_receipt, "selected_candidate_id", None)
    if selected is None:
        selected = getattr(ground_receipt, "candidate_id", None)
    candidate = _lookup_scene_candidate(scene, selected)
    target_label = str(getattr(candidate, "text", "") or selected or action.get("cell", "target"))
    bbox_raw: Any = getattr(candidate, "bbox", None) if candidate is not None else None
    if bbox_raw is None:
        # Some custom receipts may carry bboxes in ranked/top_k rows.
        for row in list(getattr(ground_receipt, "ranked", ()) or ()) + list(getattr(ground_receipt, "top_k", ()) or ()):
            if isinstance(row, dict) and row.get("candidate_id") == selected and isinstance(row.get("bbox"), (list, tuple)):
                bbox_raw = row["bbox"]
                break
    if bbox_raw is None:
        cell = action.get("cell")
        anchor = str(action.get("anchor", "center") or "center")
        try:
            grid = PointerGrid(1440.0, 900.0, DEFAULT_GRID_COLS, DEFAULT_GRID_ROWS)
            if isinstance(cell, str):
                x, y, w, h = grid.cell_rect(cell)
                px, py = grid.cell_point(cell, anchor)
                # Center the conservative cell bbox around its anchor point.
                bbox_raw = (px - w / 4.0, py - h / 4.0, w / 2.0, h / 2.0)
            else:
                bbox_raw = (0.0, 0.0, 0.0, 0.0)
        except Exception:
            bbox_raw = (0.0, 0.0, 0.0, 0.0)
    target_bbox = tuple(float(v) for v in bbox_raw)  # type: ignore[arg-type]
    roi = tuple(float(v) for v in roi_bbox) if roi_bbox is not None else None
    exp = FeedbackExpectation(
        action_id=str(getattr(ground_receipt, "request_id", "") or selected or getattr(ground_receipt, "candidate_id", "") or "ground_action"),
        op=str(op or action.get("op", "click")),
        target_label=target_label,
        target_bbox=target_bbox,  # type: ignore[arg-type]
        roi_bbox=roi,  # type: ignore[arg-type]
        expected_appear_tokens=tuple(expected_appear_tokens or ()),
        expected_disappear_tokens=tuple(expected_disappear_tokens or ()),
        expected_text_change=bool((bool(expected_appear_tokens) or bool(expected_disappear_tokens)) if expected_text_change is None else expected_text_change),
        expected_visual_change=bool(expected_visual_change),
        reversible=bool(reversible), destructive=bool(destructive),
        target_cell=str(action["cell"]) if isinstance(action.get("cell"), str) else None,
        target_anchor=str(action.get("anchor", "center") or "center"),
        undo_cell=None, undo_anchor="center",
    )
    return exp


def _receipt_words(receipt: Any) -> Optional[Tuple[OcrWord, ...]]:
    if receipt is None:
        return None
    words = getattr(receipt, "words", None)
    if words is None:
        return None
    return tuple(words)


def observation_from_receipts(
    app_id: str, before_frame: Any, after_frame: Any, *,
    before_ocr_receipt: Any = None, after_ocr_receipt: Any = None,
    before_vision_receipt: Any = None, after_vision_receipt: Any = None,
    ground_receipt: Any = None, attempt: int = 0, reobserve_count: int = 0,
) -> FeedbackObservation:
    dispatched = None
    if ground_receipt is not None:
        action = getattr(ground_receipt, "action", None)
        if isinstance(action, dict):
            dispatched = dict(action)
    return FeedbackObservation(
        app_id=str(app_id), before_frame=before_frame, after_frame=after_frame,
        attempt=int(attempt), reobserve_count=int(reobserve_count),
        before_ocr_words=_receipt_words(before_ocr_receipt),
        after_ocr_words=_receipt_words(after_ocr_receipt),
        before_vision_receipt=before_vision_receipt,
        after_vision_receipt=after_vision_receipt,
        ground_receipt=ground_receipt, dispatched_action=dispatched,
    )


def run_closed_loop_offline(
    before_frame: Any, after_frame: Any, instruction: str, *,
    ocr_policy: Optional[OcrPolicy] = None, ground_policy: Optional[Any] = None,
    feedback_policy: Optional[FeedbackPolicy] = None,
    expectation_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """VisionGate -> OcrEngine -> GroundEngine -> FeedbackEngine, all offline.

    Passing ``None`` for a stage policy explicitly opts that stage in for this
    synthetic call only with a single-app allowlist.  A supplied policy is
    always respected, including its fail-closed opt-in flag.
    """
    from .ground import GroundEngine, GroundPolicy, GroundRequest, scene_from_ocr_receipt

    app_id = str(getattr(before_frame, "app", ""))
    if str(getattr(after_frame, "app", "")) != app_id:
        raise ValueError("before/after app ids differ")
    overrides = dict(expectation_overrides or {})
    # 1. VisionGate: stateful before then after.  Adapters are generic over
    # frame geometry; synthetic OcrFrame/VisionFrame both expose the fields.
    vp = VisionPolicy(opt_in=True, allowlist_apps=(app_id,), mask_secure_regions=True)
    gate = VisionGate(policy=vp)
    before_vision = gate.process(before_frame)
    after_vision = gate.process(after_frame)
    # 2. OCR.  OcrEngine is read-only and template-only on the in-memory frame.
    op = ocr_policy if ocr_policy is not None else OcrPolicy(
        opt_in=True, allowlist_apps=(app_id,), mask_secure_regions=True, max_history_frames=1
    )
    ocr = OcrEngine(op)
    before_ocr = ocr.read(before_frame)
    after_ocr = ocr.read(after_frame)
    # 3. Ground the pre-action target; the winning bbox feeds the expectation.
    fp = feedback_policy if feedback_policy is not None else FeedbackPolicy(
        opt_in=True, app_allowlist=(app_id,)
    )
    gp = ground_policy if ground_policy is not None else GroundPolicy(
        opt_in=True, allowlist_apps=(app_id,), grid_cols=DEFAULT_GRID_COLS, grid_rows=DEFAULT_GRID_ROWS
    )
    scene = scene_from_ocr_receipt(
        before_ocr, scene_id="feedback_closed_loop_scene", app=app_id,
        window_title=str(getattr(before_frame, "window_title", "Synthetic Window")),
        screen_width=float(before_frame.screen_width), screen_height=float(before_frame.screen_height),
        secure_rects=tuple(getattr(before_frame, "secure_rects", ()) or ()),
        safe_zones=tuple(fp.safe_zones), privacy_acl_valid=getattr(before_frame, "privacy_acl_valid", True),
    )
    ground_engine = GroundEngine(gp)
    request = GroundRequest(request_id="feedback_closed_loop_request", instruction=str(instruction), app=app_id)
    ground_receipt = ground_engine.ground(request, scene)
    payload: Dict[str, Any] = {
        "schema": "tide.feedback.closed_loop.v0",
        "version": FEEDBACK_VERSION,
        "app_id": app_id,
        "instruction": str(instruction),
        "before_vision": before_vision.to_dict(),
        "after_vision": after_vision.to_dict(),
        "before_ocr": before_ocr.to_dict(),
        "after_ocr": after_ocr.to_dict(),
        "ground": ground_receipt.to_dict(),
    }
    if not isinstance(ground_receipt.action, dict) or not ground_receipt.action:
        payload.update({
            "expectation": None, "observation": None, "feedback": None,
            "all_passed": False, "disk_writes": 0,
            "reason": "ground_abstained:" + str(ground_receipt.reason),
        })
        return payload
    expectation = expectation_from_ground_receipt(
        ground_receipt, scene=scene,
        expected_appear_tokens=tuple(overrides.get("expected_appear_tokens", ()) or ()),
        expected_disappear_tokens=tuple(overrides.get("expected_disappear_tokens", ()) or ()),
        roi_bbox=overrides.get("roi_bbox"),
        reversible=bool(overrides.get("reversible", True)),
        destructive=bool(overrides.get("destructive", False)),
        expected_text_change=overrides.get("expected_text_change"),
        expected_visual_change=bool(overrides.get("expected_visual_change", True)),
        op=overrides.get("op"),
    )
    allowed_replace = {
        "action_id", "op", "target_label", "target_bbox", "roi_bbox",
        "expected_appear_tokens", "expected_disappear_tokens", "expected_text_change",
        "expected_visual_change", "reversible", "destructive", "target_cell",
        "target_anchor", "undo_cell", "undo_anchor",
    }
    changes = {k: v for k, v in overrides.items() if k in allowed_replace}
    if changes:
        if "expected_appear_tokens" in changes:
            changes["expected_appear_tokens"] = tuple(changes["expected_appear_tokens"] or ())
        if "expected_disappear_tokens" in changes:
            changes["expected_disappear_tokens"] = tuple(changes["expected_disappear_tokens"] or ())
        if "target_bbox" in changes:
            changes["target_bbox"] = tuple(float(v) for v in changes["target_bbox"])
        if "roi_bbox" in changes and changes["roi_bbox"] is not None:
            changes["roi_bbox"] = tuple(float(v) for v in changes["roi_bbox"])
        expectation = replace(expectation, **changes)
    observation = observation_from_receipts(
        app_id, before_frame, after_frame,
        before_ocr_receipt=before_ocr, after_ocr_receipt=after_ocr,
        before_vision_receipt=before_vision, after_vision_receipt=after_vision,
        ground_receipt=ground_receipt, attempt=int(overrides.get("attempt", 0)),
        reobserve_count=int(overrides.get("reobserve_count", 0)),
    )
    feedback = FeedbackEngine(fp).verify(expectation, observation)
    all_passed = bool(
        feedback.verdict.verdict == "verified" and feedback.recovery.action == "done"
        and ground_receipt.action is not None
    )
    payload.update({
        "expectation": expectation.to_dict(),
        "observation": observation.to_dict(),
        "feedback": feedback.to_dict(),
        "all_passed": all_passed,
        "disk_writes": int(feedback.disk_writes),
    })
    return payload


# ---------------------------------------------------------------------------
# Deterministic read-only probe and offline CLI
# ---------------------------------------------------------------------------


def probe_feedback() -> Dict[str, Any]:
    """Read-only capability probe.  Never captures, clicks or writes."""
    return {
        "schema": FEEDBACK_PROBE_SCHEMA,
        "ok": True,
        "available": True,
        "version": FEEDBACK_VERSION,
        "pure_stdlib": True,
        "offline_only": True,
        "live_dispatch": False,
        "disk_writes": 0,
        "modes": list(FEEDBACK_MODES),
        "verdicts": list(FEEDBACK_VERDICTS),
        "recovery_actions": list(RECOVERY_ACTIONS),
    }


def _print_json(payload: Any) -> None:
    sys.stdout.write(_canonical_json(payload) + "\n")


def _cli_scenario(scenario_id: str) -> Any:
    # Lazy import avoids import-time cycles and keeps the public runtime light.
    from bench.feedback.scenarios import build_policy, build_scenarios

    for scenario in build_scenarios():
        if scenario.scenario_id == scenario_id:
            return scenario
    raise ValueError("unknown feedback scenario: %r" % (scenario_id,))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tide.feedback")
    parser.add_argument("command", choices=("probe", "verify", "run", "retry-sim"))
    parser.add_argument("--mode", default="feedback_v0", choices=FEEDBACK_MODES)
    parser.add_argument("--scenario", default=None)
    parser.add_argument("--json", action="store_true", help="JSON output (always on; offline contract)")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "probe":
            payload = {
                "schema": FEEDBACK_CLI_SCHEMA, "version": FEEDBACK_VERSION,
                "command": "probe", "ok": True, "probe": probe_feedback(), "disk_writes": 0,
            }
            _print_json(payload)
            return 0
        if args.command == "verify":
            from bench.feedback.scenarios import build_policy

            sid = args.scenario or "verified_dialog_appears"
            scenario = _cli_scenario(sid)
            policy = build_policy(scenario, mode=args.mode)
            receipt = FeedbackEngine(policy).verify(scenario.expectation, scenario.observation)
            payload = {
                "schema": FEEDBACK_CLI_SCHEMA, "version": FEEDBACK_VERSION,
                "command": "verify", "ok": True, "mode": args.mode,
                "scenario_id": sid, "receipt": receipt.to_dict(), "disk_writes": 0,
            }
            _print_json(payload)
            return 0
        if args.command == "run":
            world = FeedbackWorld()
            before, after, roi = world.closed_loop_frames()
            policy = FeedbackPolicy(
                opt_in=True, app_allowlist=(world.app_id,), mode=args.mode
            )
            result = run_closed_loop_offline(
                before, after, "click save", feedback_policy=policy,
                expectation_overrides={
                    "roi_bbox": roi, "expected_appear_tokens": ("SAVED",),
                    "expected_disappear_tokens": ("SAVE",),
                },
            )
            payload = {
                "schema": FEEDBACK_CLI_SCHEMA, "version": FEEDBACK_VERSION,
                "command": "run", "ok": bool(result.get("all_passed")),
                "mode": args.mode, "result": result, "disk_writes": 0,
            }
            _print_json(payload)
            return 0 if payload["ok"] else 1
        if args.command == "retry-sim":
            world = FeedbackWorld()
            expectation, _observation = world.render_before_after("noop", attempt=0)
            policy = FeedbackPolicy(
                opt_in=True, app_allowlist=(world.app_id,), mode=args.mode,
                max_retries=2, base_backoff_ms=DEFAULT_BASE_BACKOFF_MS,
            )
            result = simulate_recovery_loop(world, expectation, policy, max_steps=6)
            payload = {
                "schema": FEEDBACK_CLI_SCHEMA, "version": FEEDBACK_VERSION,
                "command": "retry-sim", "ok": bool(result.get("ok")),
                "mode": args.mode, "result": result, "disk_writes": 0,
            }
            _print_json(payload)
            return 0 if payload["ok"] else 1
    except Exception as exc:
        payload = {
            "schema": FEEDBACK_CLI_SCHEMA, "version": FEEDBACK_VERSION,
            "command": args.command, "ok": False, "error": type(exc).__name__,
            "disk_writes": 0,
        }
        _print_json(payload)
        return 2
    return 2


if __name__ == "__main__":
    # ``python -m tide.feedback`` executes this file as ``__main__``.  The CLI
    # lazily imports bench.feedback.scenarios, whose ``tide.feedback`` import
    # must see the SAME dataclass objects (not a second module copy).
    sys.modules["tide.feedback"] = sys.modules[__name__]
    _tide_pkg = sys.modules.get("tide")
    if _tide_pkg is not None:
        setattr(_tide_pkg, "feedback", sys.modules[__name__])
    raise SystemExit(main())
