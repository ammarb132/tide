"""tide.speak — full-duplex local neural voice output (pure stdlib at import).

Round 7 (Sprint 5) of ``docs/V2_FULL_CONTROL.md``.  Every real audio path here
uses a **local neural TTS** engine; macOS built-in speech synthesis is
explicitly disallowed by the voice policy (see docs/PROTOCOL.md §8.4) and is
never invoked.  The module is pure stdlib at import time: ``ptts`` /
``kokoro_mlx`` / ``kokoro_onnx`` / ``sounddevice`` are imported lazily inside
the optional backends only.  The default policy is ``mode="off"`` (quiet): no
audio, no backend calls, and ``TurnReceipt.speech`` is omitted entirely.

Backends
--------
* ``NullSpeechBackend`` — the ``mode="off"`` / ``"dry_run"`` no-op.
* ``FakeSpeechBackend`` — deterministic stdlib threaded timer double for tests
  and the default offline demo (no OS audio).
* ``PhononSpeechBackend`` — primary: Gradium Phonon 31M via ``ptts``
  (``hf://gradium/phonon-31m-en``), true 80 ms / 24 kHz PCM frame streaming,
  ``first_audio_timing_source="pcm_first_frame"``.
* ``KokoroSpeechBackend`` — secondary: Kokoro-82M via ``kokoro_mlx``
  (preferred) or ``kokoro_onnx`` (fallback), 40–80 ms PCM chunks,
  ``first_audio_timing_source="pcm_first_frame"``.

Design invariants
-----------------
* Only **verified** live node receipts may become spoken success claims.
  Dry-run, failed, blocked, unverified and speculative-unverified receipts are
  never narrated as done (``unverified_blocked_count`` records the suppressions).
* A ``type`` / ``type_text`` / ``set_value`` phrase never includes the typed
  payload by default (``allow_type_payload_echo=False``) and every phrase is
  passed through the sensitive-text sanitizer.
* A new turn only speaks early for the first verified node; a one-node turn
  that already spoke its early phrase emits no duplicate completion phrase.
* ``SpeechController`` is guarded by one ``RLock`` and a single serialized
  playback queue (at most one active utterance).  Every queued segment is
  checked against the shared ``CancelEpoch`` before it starts, so a stale
  worker can never speak after an interrupt.
* ``mute_when_mic_open=True`` follows Drift's open-mic echo rule: live speaker
  playback is suppressed while a live microphone is streaming.
* Latency honesty: ``FakeSpeechBackend`` timings come from its deterministic
  timer (``fake_first_chunk``); both neural backends stamp ``first_audio_t0``
  on the exact first non-empty 16-bit PCM frame written to the output
  (``pcm_first_frame``).

CLI::

    python -m tide.speak --check
    python -m tide.speak --speak fake --text "Hello"
    python -m tide.speak --speak phonon --wav-dir /tmp/tide_speak_fixtures --text "Hello"
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import struct
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

__all__ = [
    "SPEAK_MODES",
    "CLI_SPEAK_MODES",
    "SAFE_SENSITIVE_PHRASE",
    "PHONON_MODEL",
    "PHONON_INSTALL_HINT",
    "KOKORO_INSTALL_HINT",
    "SpeechPolicy",
    "SpeechSegment",
    "SpeechOutputBackend",
    "NullSpeechBackend",
    "FakeSpeechBackend",
    "PhononSpeechBackend",
    "KokoroSpeechBackend",
    "SpeechController",
    "build_speech_controller",
    "make_speech_backend",
    "is_verified_node",
    "contains_sensitive_text",
    "sanitize_spoken_text",
    "compose_node_phrase",
    "compose_turn_phrases",
    "probe",
    "main",
]

SPEAK_MODES = ("off", "dry_run", "fake", "auto", "phonon", "kokoro")
#: Modes exposed by the live/voice/speak CLIs.
CLI_SPEAK_MODES = SPEAK_MODES
SAFE_SENSITIVE_PHRASE = "Sensitive text omitted."
DRY_RUN_PREVIEW_PHRASE = "Dry-run preview. Nothing was executed."
PHONON_MODEL = "hf://gradium/phonon-31m-en"
PHONON_INSTALL_HINT = "pip install ptts sounddevice"
KOKORO_INSTALL_HINT = 'pip install "kokoro-mlx[audio]" or pip install kokoro-onnx sounddevice'


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpeechPolicy:
    """Immutable speech-output policy.  Defaults are quiet and conservative."""

    mode: str = "off"
    early_phrase: bool = True
    max_phrase_chars: int = 120
    voice: str | None = None
    speed: float = 1.0
    mute_when_mic_open: bool = True
    allow_type_payload_echo: bool = False
    wav_output_dir: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in SPEAK_MODES:
            raise ValueError(
                f"unknown speak mode {self.mode!r}; expected one of {', '.join(SPEAK_MODES)}"
            )
        if not isinstance(self.max_phrase_chars, int) or isinstance(self.max_phrase_chars, bool):
            raise ValueError("max_phrase_chars must be an integer")
        if self.max_phrase_chars < 1:
            raise ValueError("max_phrase_chars must be >= 1")
        if isinstance(self.speed, bool) or not isinstance(self.speed, (int, float)) or self.speed <= 0:
            raise ValueError("speed must be a positive number")


# ---------------------------------------------------------------------------
# Sensitive text detection / sanitizing
# ---------------------------------------------------------------------------

# Drift desktop/fields.py PRIVATE keywords + the token/credential words that
# identify secure UI targets (target/label/field names).  Multi-word entries
# allow any run of whitespace or a hyphen.
_PRIVATE_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("password", r"passwords?"),
    ("passcode", r"passcodes?"),
    ("passkey", r"passkeys?"),
    ("security_code", r"security[\s_-]*codes?"),
    ("verification_code", r"verification[\s_-]*codes?"),
    ("one_time_code", r"one[\s_-]*time[\s_-]*codes?"),
    ("otp", r"otps?"),
    ("pin", r"pins?"),
    ("cvv", r"cvvs?"),
    ("cvc", r"cvcs?"),
    ("credit_card", r"credit[\s_-]*cards?"),
    ("card_number", r"card[\s_-]*numbers?"),
    ("secret_key", r"secret[\s_-]*keys?"),
    ("private_key", r"private[\s_-]*keys?"),
    ("api_key", r"api[\s_-]*keys?"),
    ("access_token", r"access[\s_-]*tokens?"),
    ("refresh_token", r"refresh[\s_-]*tokens?"),
    ("recovery_phrase", r"recovery[\s_-]*phrases?"),
    ("seed_phrase", r"seed[\s_-]*phrases?"),
    ("social_security", r"social[\s_-]*security"),
    ("ssn", r"ssns?"),
)
_KEYWORD_RE = re.compile(
    r"\b(?:" + "|".join(f"(?P<{name}>{pattern})" for name, pattern in _PRIVATE_KEYWORDS) + r")\b",
    re.IGNORECASE,
)

# Secure-field target / label / field-name markers (Drift's AXSecureTextField
# and generic credential vocabulary).  Kept separate from the Drift PRIVATE
# list so callers can see why a phrase was redacted.
_SECURE_MARKER_RE = re.compile(
    r"AXSecureTextField|secure[\s_-]*(?:text[\s_-]*)?field|\b(?:credentials?|tokens?|secrets?)\b",
    re.IGNORECASE,
)

_SECRET_SHAPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key_sk", re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
)

_NUMERIC_CODE_RE = re.compile(
    r"\b(?:code|pin|otp|passcode|verify|verification)\b[^\n]{0,24}?\b\d{4,8}\b",
    re.IGNORECASE,
)

_CARD_RUN_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,19}(?!\d)")


def _add_reason(reasons: list[str], reason: str) -> None:
    if reason not in reasons:
        reasons.append(reason)


def _card_number_spans(text: str) -> list[str]:
    spans: list[str] = []
    for match in _CARD_RUN_RE.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19:
            spans.append(match.group(0))
    return spans


def contains_sensitive_text(text: str) -> tuple[bool, list[str]]:
    """Return ``(is_sensitive, reasons)`` for ``text`` (read-only, pure)."""
    if text is None:
        return False, []
    text = str(text)
    reasons: list[str] = []
    if not text:
        return False, reasons
    for match in _KEYWORD_RE.finditer(text):
        _add_reason(reasons, match.lastgroup or "private_keyword")
    if _SECURE_MARKER_RE.search(text):
        _add_reason(reasons, "secure_field_marker")
    for reason, pattern in _SECRET_SHAPE_PATTERNS:
        if pattern.search(text):
            _add_reason(reasons, reason)
    if _card_number_spans(text):
        _add_reason(reasons, "payment_card")
    if _NUMERIC_CODE_RE.search(text):
        _add_reason(reasons, "numeric_code")
    return bool(reasons), reasons


def _cap_text(text: str, max_chars: int) -> str:
    text = " ".join(str(text).split())
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3].rstrip() + "..."


def sanitize_spoken_text(text: str, *, max_chars: int = 120) -> tuple[str, bool, list[str]]:
    """Return ``(safe_text, redacted, reasons)``.

    Sensitive content is replaced as a **whole phrase** by the generic
    :data:`SAFE_SENSITIVE_PHRASE`; callers never stitch an unsafe span back in.
    Non-sensitive text is whitespace-normalized and capped at ``max_chars``.
    """
    if text is None:
        return "", False, []
    raw = str(text)
    sensitive, reasons = contains_sensitive_text(raw)
    if sensitive:
        return _cap_text(SAFE_SENSITIVE_PHRASE, max_chars), True, reasons
    return _cap_text(raw, max_chars), False, []


# ---------------------------------------------------------------------------
# Node receipt interpretation (works with NodeReceipt or plain dicts)
# ---------------------------------------------------------------------------


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _node_id(node: Any) -> str | None:
    value = _field(node, "id", None)
    return None if value is None else str(value)


def _node_status(node: Any) -> str:
    return str(_field(node, "status", "") or "").lower()


def is_verified_node(node_receipt: Any) -> bool:
    """A verified live success — the *only* receipt kind that may be spoken.

    Requires status in ``ok`` / ``verified`` / ``succeeded``, ``ok`` not false,
    ``verified`` not false, not a dry-run status, and not an unverified
    speculative node.  A speculative node that was adopted **verified** is a
    real verified success and is allowed.
    """
    if node_receipt is None:
        return False
    status = _node_status(node_receipt)
    if status not in ("ok", "verified", "succeeded"):
        return False
    if _field(node_receipt, "ok", True) is False:
        return False
    if bool(_field(node_receipt, "dry_run", False)):
        return False
    verified = _field(node_receipt, "verified", None)
    if verified is False:
        return False
    speculative = bool(_field(node_receipt, "speculated", False))
    if speculative and verified is not True:
        return False
    return True


def _counts_as_unverified_blocked(node: Any) -> bool:
    """Whether a non-verified node is a suppressed *success claim*."""
    if is_verified_node(node):
        return False
    status = _node_status(node)
    if status in ("ask", "refused"):
        return False
    return True


def _display_app(node: Any) -> str:
    effect = str(_field(node, "effect", "") or "")
    for prefix in ("launch_app:", "open_app:", "focus_app:", "focus_window:"):
        idx = effect.find(prefix)
        if idx >= 0:
            tail = effect[idx + len(prefix) :]
            tail = re.split(r"\s*(?:;|→|\u2192|->)\s*", tail, maxsplit=1)[0].strip()
            if tail:
                return tail
    key = _field(node, "key", None)
    if isinstance(key, str) and key.strip():
        return key.replace("_", " ").strip().title()
    nid = _node_id(node) or ""
    for prefix in ("open_", "focus_", "launch_"):
        if nid.startswith(prefix) and len(nid) > len(prefix):
            return nid[len(prefix) :].replace("_", " ").strip().title()
    return ""


def _click_target(node: Any) -> str:
    effect = str(_field(node, "effect", "") or "")
    if "target:" in effect:
        tail = effect.split("target:", 1)[1].strip()
        # target:click|button|Save ; target:click|link|Docs Home ; more calls may follow
        tail = re.split(r"\s*(?:;|→|\u2192|->)\s*", tail, maxsplit=1)[0].strip()
        label = tail.split("|")[-1].strip()
        if label:
            return label
    nid = _node_id(node) or ""
    if nid.startswith("click_"):
        return nid[len("click_") :].replace("_", " ").strip()
    return ""


def _typed_payload(node: Any) -> str | None:
    for key in ("text", "value", "payload"):
        value = _field(node, key, None)
        if isinstance(value, str) and value:
            return value
    action = _field(node, "action", None)
    if isinstance(action, dict):
        for key in ("text", "value"):
            value = action.get(key)
            if isinstance(value, str) and value:
                return value
        args = action.get("args")
        if isinstance(args, dict):
            for key in ("text", "value"):
                value = args.get(key)
                if isinstance(value, str) and value:
                    return value
    return None


def compose_node_phrase(node_receipt: Any, *, policy: SpeechPolicy) -> tuple[str | None, str, bool, list[str]]:
    """Compose one concise phrase for a **verified** node receipt.

    Returns ``(phrase, kind, redacted, reasons)``.  Unverified / dry-run /
    failed receipts return ``(None, "unverified_blocked", False, [])`` and are
    never narrated as success.
    """
    if not is_verified_node(node_receipt):
        return None, "unverified_blocked", False, []
    op = str(_field(node_receipt, "op", "") or "").lower()
    app = _display_app(node_receipt)
    if op in ("open_app", "launch_app"):
        candidate = f"Opened {app}." if app else "Opened app."
    elif op in ("focus_window", "focus_app"):
        candidate = f"Switched to {app}." if app else "Switched app."
    elif op == "click":
        target = _click_target(node_receipt)
        candidate = f"Clicked {target}." if target else "Clicked."
    elif op in ("type", "type_text", "set_value"):
        payload = _typed_payload(node_receipt)
        # HARD DEFAULT: never read literal typed text back.  Only an explicit
        # opt-in may include it, and it still goes through the sanitizer below.
        if policy.allow_type_payload_echo and payload:
            candidate = f"Typed: {payload}."
        else:
            candidate = "Typed text."
    elif op in ("press", "press_key", "hotkey"):
        candidate = "Pressed shortcut."
    elif op in ("navigate", "open_url"):
        candidate = "Opened page."
    elif op == "scroll":
        candidate = "Scrolled."
    elif op == "set_window":
        candidate = "Moved the window."
    elif op == "wait":
        candidate = "Waited."
    elif op == "undo":
        candidate = "Undone."
    elif op == "done":
        candidate = "Done."
    else:
        candidate = "Done."
    phrase, redacted, reasons = sanitize_spoken_text(candidate, max_chars=policy.max_phrase_chars)
    return phrase, "verified", redacted, reasons


def _node_reasons(node: Any) -> str:
    for key in ("refusal_reason", "error"):
        value = _field(node, key, None)
        if value:
            return str(value)
    return ""


def _is_destructive_reason(reason: str) -> bool:
    low = str(reason or "").lower()
    return "destruct" in low or "requires confirmation" in low or "requires explicit confirmation" in low


def compose_turn_phrases(
    turn_receipt: Any,
    *,
    policy: SpeechPolicy,
    already_spoken_node_ids: set[str],
) -> list[tuple[str, str, bool, list[str]]]:
    """Compose the remaining phrases for a finished turn.

    Returns a list of ``(phrase, kind, redacted, reasons)`` with ``kind`` one of
    ``verified_final`` / ``refusal`` / ``confirmation`` / ``error`` /
    ``dry_run_preview``.  Early phrases are not repeated: node ids in
    ``already_spoken_node_ids`` are skipped, and a single-node turn that already
    spoke early yields no extra phrase.
    """
    nodes = list(_field(turn_receipt, "nodes", None) or [])
    refusals = list(_field(turn_receipt, "refusals", None) or [])
    mode = str(_field(turn_receipt, "mode", "") or "")
    dry_run = (
        policy.mode == "dry_run"
        or mode == "dry-run"
        or bool(_field(turn_receipt, "dry_run", False))
    )
    out: list[tuple[str, str, bool, list[str]]] = []

    if dry_run:
        # Silent preview only: no success claim, no audio.
        if not nodes:
            return [(DRY_RUN_PREVIEW_PHRASE, "dry_run_preview", False, [])]
        for _node in nodes:
            out.append((DRY_RUN_PREVIEW_PHRASE, "dry_run_preview", False, []))
        return out

    if bool(_field(turn_receipt, "cancelled", False)):
        # A cancelled turn never narrates success after the fact.
        return []

    already = {str(item) for item in (already_spoken_node_ids or set())}
    seen_text: set[str] = set()

    def add(text: str, kind: str) -> None:
        safe, redacted, reasons = sanitize_spoken_text(text, max_chars=policy.max_phrase_chars)
        if safe and safe not in seen_text:
            seen_text.add(safe)
            out.append((safe, kind, redacted, reasons))

    ask_reasons: list[str] = []
    refused_reasons: list[str] = []
    for node in nodes:
        status = _node_status(node)
        if status == "ask" or (status not in ("refused",) and str(_field(node, "op", "") or "") == "ask"):
            ask_reasons.append(_node_reasons(node))
        elif status == "refused":
            refused_reasons.append(_node_reasons(node))
    for ref in refusals:
        if not isinstance(ref, dict):
            continue
        status = str(ref.get("status") or "").lower()
        reason = str(ref.get("reason") or "")
        if status == "ask":
            ask_reasons.append(reason)
        elif status == "refused":
            refused_reasons.append(reason)
        # cancelled / error refusals do not become success claims.

    for reason in ask_reasons:
        if _is_destructive_reason(reason):
            add("Blocked: destructive action requires confirmation.", "refusal")
        else:
            add("Confirm before continuing?", "confirmation")
    for reason in refused_reasons:
        if _is_destructive_reason(reason):
            add("Blocked: destructive action requires confirmation.", "refusal")
        else:
            add("Stopped: action not allowed.", "refusal")

    verified_nodes = [n for n in nodes if is_verified_node(n)]
    unspoken = [n for n in verified_nodes if (_node_id(n) or "") not in already]

    if unspoken:
        if already:
            # Additional verified nodes after the early phrase: one concise final.
            last = unspoken[-1]
            phrase, _kind, redacted, reasons = compose_node_phrase(last, policy=policy)
            if phrase:
                safe, red2, reasons2 = sanitize_spoken_text(phrase, max_chars=policy.max_phrase_chars)
                if safe and safe not in seen_text:
                    seen_text.add(safe)
                    out.append((safe, "verified_final", bool(redacted or red2), reasons or reasons2))
            else:
                add("Finished.", "verified_final")
        else:
            for node in unspoken:
                phrase, _kind, redacted, reasons = compose_node_phrase(node, policy=policy)
                if phrase and phrase not in seen_text:
                    seen_text.add(phrase)
                    out.append((phrase, "verified_final", redacted, reasons))
    elif not verified_nodes and nodes and not ask_reasons and not refused_reasons:
        add("Could not verify that action.", "error")

    return out


# ---------------------------------------------------------------------------
# Segments
# ---------------------------------------------------------------------------


@dataclass
class SpeechSegment:
    """One optional spoken phrase and its timing / redaction facts."""

    segment_id: str
    kind: str
    node_id: str | None = None
    text: str = ""
    redacted: bool = False
    redaction_reasons: list[str] = field(default_factory=list)
    spoken: bool = False
    interrupted: bool = False
    stop_reason: str | None = None
    verified_t0: float | None = None
    first_audio_t0: float | None = None
    end_t0: float | None = None
    verified_to_first_audio_ms: float | None = None
    barge_in_stop_ms: float | None = None
    first_audio_timing_source: str | None = None
    audio_path: str | None = None

    def to_dict(self) -> dict:
        return {
            "segment_id": self.segment_id,
            "kind": self.kind,
            "node_id": self.node_id,
            "text": self.text,
            "redacted": bool(self.redacted),
            "redaction_reasons": list(self.redaction_reasons),
            "spoken": bool(self.spoken),
            "interrupted": bool(self.interrupted),
            "stop_reason": self.stop_reason,
            "verified_t0": self.verified_t0,
            "first_audio_t0": self.first_audio_t0,
            "end_t0": self.end_t0,
            "verified_to_first_audio_ms": self.verified_to_first_audio_ms,
            "barge_in_stop_ms": self.barge_in_stop_ms,
            "first_audio_timing_source": self.first_audio_timing_source,
            "audio_path": self.audio_path,
        }


def _stamp_first_audio(segment: SpeechSegment, *, t0: float | None = None, source: str) -> None:
    segment.first_audio_t0 = time.perf_counter() if t0 is None else float(t0)
    segment.first_audio_timing_source = source
    if segment.verified_t0 is not None:
        segment.verified_to_first_audio_ms = round(
            max(0.0, (segment.first_audio_t0 - segment.verified_t0) * 1000.0), 3
        )


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


class SpeechOutputBackend(Protocol):
    """Minimal duck-typed speech output surface used by SpeechController."""

    def speak_async(self, segment: SpeechSegment, cancel_event: threading.Event | None = None) -> None: ...
    def stop(self) -> float: ...
    def is_speaking(self) -> bool: ...
    def wait_idle(self, timeout_s: float = 2.0) -> bool: ...
    def close(self) -> None: ...


class NullSpeechBackend:
    """No-op backend (``off`` / ``dry_run``)."""

    name = "NullSpeechBackend"

    def __init__(self) -> None:
        self.stop_count = 0

    def speak_async(self, segment: SpeechSegment, cancel_event: threading.Event | None = None) -> None:
        return None

    def stop(self) -> float:
        return 0.0

    def is_speaking(self) -> bool:
        return False

    def wait_idle(self, timeout_s: float = 2.0) -> bool:
        return True

    def close(self) -> None:
        return None


class FakeSpeechBackend:
    """Deterministic, fully offline test double with measurable timings.

    ``first_audio_delay_ms`` delays the simulated first audio after
    ``speak_async``; ``duration_ms`` is the utterance duration after that; and
    ``stop_delay_ms`` is the simulated cost of cancelling.  All timing is real
    ``time.perf_counter()`` on this host, never slept-in fake clocks.
    """

    name = "FakeSpeechBackend"

    def __init__(
        self,
        first_audio_delay_ms: float = 2.0,
        duration_ms: float = 80.0,
        stop_delay_ms: float = 1.0,
        streaming_chunks: int = 4,
        first_audio_timing_source: str = "fake_first_chunk",
    ) -> None:
        self.first_audio_delay_ms = float(first_audio_delay_ms)
        self.duration_ms = float(duration_ms)
        self.stop_delay_ms = float(stop_delay_ms)
        self.streaming_chunks = max(1, int(streaming_chunks))
        self.first_audio_timing_source = str(first_audio_timing_source)
        self.calls: list[dict] = []
        self.spoken_texts: list[str] = []
        self.stop_count = 0
        self._lock = threading.RLock()
        self._threads: list[threading.Thread] = []
        self._thread: threading.Thread | None = None
        self._cancel: threading.Event | None = None

    def speak_async(self, segment: SpeechSegment, cancel_event: threading.Event | None = None) -> None:
        ev = cancel_event if cancel_event is not None else threading.Event()
        with self._lock:
            self.calls.append(
                {
                    "segment_id": segment.segment_id,
                    "kind": segment.kind,
                    "node_id": segment.node_id,
                    "text": segment.text,
                }
            )
            self._cancel = ev
            thread = threading.Thread(
                target=self._run, args=(segment, ev), name="tide-fake-speech", daemon=True
            )
            self._thread = thread
            self._threads.append(thread)
        thread.start()

    def _run(self, segment: SpeechSegment, cancel_event: threading.Event) -> None:
        delay_s = max(0.0, self.first_audio_delay_ms) / 1000.0
        duration_s = max(0.0, self.duration_ms) / 1000.0
        if delay_s > 0 and cancel_event.wait(delay_s):
            segment.end_t0 = time.perf_counter()
            return
        if cancel_event.is_set():
            segment.end_t0 = time.perf_counter()
            return
        _stamp_first_audio(segment, source=self.first_audio_timing_source)
        segment.spoken = True
        with self._lock:
            self.spoken_texts.append(segment.text)
        per_chunk_s = duration_s / float(self.streaming_chunks)
        for _ in range(self.streaming_chunks):
            if per_chunk_s > 0:
                if cancel_event.wait(per_chunk_s):
                    break
            elif cancel_event.is_set():
                break
        segment.end_t0 = time.perf_counter()

    def stop(self) -> float:
        with self._lock:
            ev = self._cancel
            thread = self._thread
            if ev is None or thread is None or not thread.is_alive():
                return 0.0
            t0 = time.perf_counter()
            ev.set()
            self.stop_count += 1
        if self.stop_delay_ms > 0:
            time.sleep(self.stop_delay_ms / 1000.0)
        thread.join(timeout=1.0)
        return round((time.perf_counter() - t0) * 1000.0, 3)

    def is_speaking(self) -> bool:
        with self._lock:
            thread = self._thread
        return bool(thread is not None and thread.is_alive())

    def wait_idle(self, timeout_s: float = 2.0) -> bool:
        deadline = time.perf_counter() + max(0.0, float(timeout_s))
        with self._lock:
            threads = list(self._threads)
        for thread in threads:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            thread.join(timeout=remaining)
        return not self.is_speaking()

    def close(self) -> None:
        try:
            self.stop()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Local neural speech-output backends
# ---------------------------------------------------------------------------


def _module_available(name: str) -> bool:
    """Read-only importlib probe: never imports the module."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


PHONON_MISSING_MESSAGE = (
    "PhononSpeechBackend needs the local neural TTS runtime 'ptts' "
    "(Gradium Phonon 31M, hf://gradium/phonon-31m-en). Install it with: " + PHONON_INSTALL_HINT
)
KOKORO_MISSING_MESSAGE = (
    "KokoroSpeechBackend needs a local Kokoro-82M runtime (kokoro_mlx preferred, "
    "kokoro_onnx fallback). Install it with: " + KOKORO_INSTALL_HINT
)


def _pcm16_from_chunk(chunk: Any) -> bytes:
    """Convert a backend audio chunk to little-endian mono signed 16-bit PCM.

    Neural backends yield float samples in [-1, 1] (numpy arrays for ``ptts`` /
    Kokoro).  Bytes-like chunks are assumed to already be PCM16.  A pure-stdlib
    fallback keeps the tests independent of numpy.
    """
    if chunk is None:
        return b""
    if isinstance(chunk, (bytes, bytearray, memoryview)):
        return bytes(chunk)
    vals = chunk.tolist() if hasattr(chunk, "tolist") else chunk
    try:
        import numpy as np  # type: ignore  # lazy: never imported at module import

        arr = np.asarray(vals)
        if arr.dtype.kind == "i":
            return arr.astype("<i2").tobytes()
        if arr.dtype.kind == "u":
            return (arr.astype("int32") - 32768).astype("<i2").tobytes()
        clipped = np.clip(arr.astype("float32"), -1.0, 1.0)
        return (clipped * 32767.0).astype("<i2").tobytes()
    except Exception:
        pass
    out = bytearray()
    for value in vals:
        f = float(value)
        if f > 1.0:
            f = 1.0
        elif f < -1.0:
            f = -1.0
        out += struct.pack("<h", int(round(f * 32767.0)))
    return bytes(out)


class _PcmSink:
    """PCM16 mono sink: a stdlib ``wave`` file or a ``sounddevice`` RawOutputStream.

    Raw PCM16 ``bytes`` must go through ``sd.RawOutputStream``.  The NumPy
    ``sd.OutputStream.write()`` calls ``np.asarray(data)`` and rejects raw
    bytes (wrong dtype), so it is never used here.
    """

    def __init__(self, *, sample_rate: int, wav_path: str | None = None, sounddevice_module: Any = None) -> None:
        self.sample_rate = int(sample_rate)
        self.wav_path = wav_path
        self._sd = sounddevice_module
        self._wave = None
        self._stream = None
        self._closed = False

    def open(self) -> "_PcmSink":
        if self.wav_path:
            import wave as wave_mod

            directory = os.path.dirname(os.path.abspath(self.wav_path))
            if directory:
                os.makedirs(directory, exist_ok=True)
            wf = wave_mod.open(self.wav_path, "wb")
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            self._wave = wf
        else:
            sd = self._sd
            if sd is None:
                import sounddevice as sd  # type: ignore  # lazy
                self._sd = sd
            # RawOutputStream.write() accepts a plain buffer of PCM16 samples;
            # OutputStream.write() would require a NumPy array.
            stream = sd.RawOutputStream(samplerate=self.sample_rate, channels=1, dtype="int16")
            stream.start()
            self._stream = stream
        return self

    def write(self, pcm: bytes) -> None:
        if not pcm or self._closed:
            return
        if self._wave is not None:
            self._wave.writeframes(pcm)
        elif self._stream is not None:
            self._stream.write(pcm)

    def abort(self) -> None:
        stream = self._stream
        if stream is None:
            return
        try:
            stream.abort()
        except Exception:
            try:
                stream.stop()
            except Exception:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        stream = self._stream
        if stream is not None:
            for name in ("abort", "stop", "close"):
                fn = getattr(stream, name, None)
                if fn is None:
                    continue
                try:
                    fn()
                except Exception:
                    pass
        wf = self._wave
        if wf is not None:
            try:
                wf.close()
            except Exception:
                pass
        self._wave = None
        self._stream = None


class _NeuralSpeechBackendBase:
    """Shared state / stop / timing logic for the two local neural backends."""

    name = "NeuralSpeechBackend"
    sample_rate = 24000
    frame_ms = 80.0

    def _init_state(self, *, wav_output_dir: str | None, sounddevice_module: Any) -> None:
        self.wav_output_dir = os.path.expanduser(str(wav_output_dir)) if wav_output_dir else None
        self._sd = sounddevice_module
        self._lock = threading.RLock()
        self._load_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._threads: list[threading.Thread] = []
        self._cancel: threading.Event | None = None
        self._sink: _PcmSink | None = None
        self._seq = 0
        self._closed = False
        self.stop_count = 0
        self.last_error: str | None = None
        self.calls: list[dict] = []
        if self.wav_output_dir:
            os.makedirs(self.wav_output_dir, exist_ok=True)

    # -- subclasses implement _run(segment, cancel_event) --------------------
    def _run(self, segment: SpeechSegment, cancel_event: threading.Event) -> None:  # pragma: no cover
        raise NotImplementedError

    def _start(self, segment: SpeechSegment, cancel_event: threading.Event | None, prefix: str) -> threading.Event:
        ev = cancel_event if cancel_event is not None else threading.Event()
        with self._lock:
            self._seq += 1
            seq = self._seq
            if self.wav_output_dir:
                segment.audio_path = os.path.join(self.wav_output_dir, f"tide_{prefix}_{seq:04d}.wav")
            self.calls.append(
                {
                    "segment_id": segment.segment_id,
                    "kind": segment.kind,
                    "node_id": segment.node_id,
                    "text": segment.text,
                    "voice": getattr(self, "voice", None),
                    "audio_path": segment.audio_path,
                }
            )
            self._cancel = ev
            thread = threading.Thread(
                target=self._run, args=(segment, ev), name=f"tide-{prefix}-speech", daemon=True
            )
            self._thread = thread
            self._threads.append(thread)
        thread.start()
        return ev

    def _play_pcm(
        self, segment: SpeechSegment, cancel_event: threading.Event, pcm: bytes, sample_rate: int
    ) -> None:
        """Write pre-synthesized PCM16 in <= frame_ms chunks, stamping first audio."""
        frame_bytes = max(2, int(round(sample_rate * self.frame_ms / 1000.0)) * 2)
        sink = _PcmSink(sample_rate=sample_rate, wav_path=segment.audio_path, sounddevice_module=self._sd)
        sink.open()
        with self._lock:
            self._sink = sink
        try:
            first = True
            view = memoryview(pcm)
            for start in range(0, len(view), frame_bytes):
                if cancel_event.is_set():
                    break
                frame = bytes(view[start:start + frame_bytes])
                if not frame:
                    continue
                sink.write(frame)
                if first:
                    _stamp_first_audio(segment, source="pcm_first_frame")
                    segment.spoken = True
                    first = False
        finally:
            try:
                sink.close()
            except Exception:
                pass
            with self._lock:
                if self._sink is sink:
                    self._sink = None

    def stop(self) -> float:
        t0 = time.perf_counter()
        with self._lock:
            ev = self._cancel
            thread = self._thread
            sink = self._sink
            if ev is None or thread is None:
                return 0.0
            if ev.is_set() and not thread.is_alive():
                return 0.0
            if not ev.is_set():
                self.stop_count += 1
            ev.set()
        if sink is not None:
            sink.abort()
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        return round((time.perf_counter() - t0) * 1000.0, 3)

    def is_speaking(self) -> bool:
        with self._lock:
            thread = self._thread
        return bool(thread is not None and thread.is_alive())

    def wait_idle(self, timeout_s: float = 2.0) -> bool:
        deadline = time.perf_counter() + max(0.0, float(timeout_s))
        with self._lock:
            threads = list(self._threads)
        for thread in threads:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            thread.join(timeout=remaining)
        return not self.is_speaking()

    def close(self) -> None:
        try:
            self.stop()
        except Exception:
            pass
        with self._lock:
            self._closed = True
            sink = self._sink
        if sink is not None:
            try:
                sink.abort()
            except Exception:
                pass
        closer = getattr(self, "_close_engine", None)
        if closer is not None:
            try:
                closer()
            except Exception:
                pass


class PhononSpeechBackend(_NeuralSpeechBackendBase):
    """Primary local neural TTS: Gradium Phonon 31M via ``ptts``.

    Lazy: ``ptts`` (and ``sounddevice`` when not writing a WAV) is imported
    only when the backend is first used.  The model handle is loaded once with
    ``ptts.TTS("hf://gradium/phonon-31m-en", lang="en", quant="q8")`` and
    reused.  ``tts.stream(text, voice=...)`` yields float PCM at 24 kHz; this
    backend reframes it into 80 ms PCM16 frames and stamps ``first_audio_t0``
    on the exact first non-empty frame written.
    """

    name = "PhononSpeechBackend"
    sample_rate = 24000
    frame_ms = 80.0

    def __init__(
        self,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        wav_output_dir: str | None = None,
        ptts_module: Any = None,
        sounddevice_module: Any = None,
        model: str = PHONON_MODEL,
        lang: str = "en",
        quant: str = "q8",
    ) -> None:
        self.voice = voice
        self.speed = float(speed)
        self.model = model
        self.lang = lang
        self.quant = quant
        self._ptts = ptts_module
        self._tts: Any = None
        self._init_state(wav_output_dir=wav_output_dir, sounddevice_module=sounddevice_module)

    # -- lazy availability / loading ----------------------------------------
    def _import_ptts(self) -> Any:
        if self._ptts is not None:
            return self._ptts
        if not _module_available("ptts"):
            raise RuntimeError(PHONON_MISSING_MESSAGE)
        try:
            import ptts  # type: ignore
        except Exception as exc:
            raise RuntimeError(f"{PHONON_MISSING_MESSAGE} ({type(exc).__name__}: {exc})") from exc
        self._ptts = ptts
        return ptts

    def warmup(self) -> Any:
        with self._load_lock:
            with self._lock:
                tts = self._tts
            if tts is not None:
                return tts
            ptts = self._import_ptts()
            try:
                tts = ptts.TTS(self.model, lang=self.lang, quant=self.quant)
            except TypeError:
                tts = ptts.TTS(self.model)
            sr = getattr(tts, "sample_rate", None)
            with self._lock:
                self._tts = tts
                if isinstance(sr, (int, float)) and sr > 0:
                    self.sample_rate = int(sr)
            return tts

    def speak_async(self, segment: SpeechSegment, cancel_event: threading.Event | None = None) -> None:
        if self._ptts is None and not _module_available("ptts"):
            raise RuntimeError(PHONON_MISSING_MESSAGE)
        self._start(segment, cancel_event, "phonon")

    def _run(self, segment: SpeechSegment, cancel_event: threading.Event) -> None:
        sink = None
        try:
            if cancel_event.is_set():
                return
            tts = self.warmup()
            sr = int(getattr(tts, "sample_rate", self.sample_rate) or self.sample_rate)
            self.sample_rate = sr
            sink = _PcmSink(sample_rate=sr, wav_path=segment.audio_path, sounddevice_module=self._sd)
            sink.open()
            with self._lock:
                self._sink = sink
            frame_bytes = max(2, int(round(sr * self.frame_ms / 1000.0)) * 2)
            pending = bytearray()
            first = True
            kwargs: dict = {}
            if self.voice:
                kwargs["voice"] = self.voice
            if self.speed != 1.0:
                kwargs["conditions"] = {"duration_delta": round(1.0 / self.speed - 1.0, 3)}
            with tts.stream(segment.text, **kwargs) as audio:
                for chunk in audio:
                    if cancel_event.is_set():
                        break
                    pcm = _pcm16_from_chunk(chunk)
                    if not pcm:
                        continue
                    pending.extend(pcm)
                    while len(pending) >= frame_bytes and not cancel_event.is_set():
                        frame = bytes(pending[:frame_bytes])
                        del pending[:frame_bytes]
                        sink.write(frame)
                        if first:
                            _stamp_first_audio(segment, source="pcm_first_frame")
                            segment.spoken = True
                            first = False
            if pending and not cancel_event.is_set():
                sink.write(bytes(pending))
                if first:
                    _stamp_first_audio(segment, source="pcm_first_frame")
                    segment.spoken = True
                    first = False
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            if segment.stop_reason is None:
                segment.stop_reason = "backend_error"
        finally:
            if sink is not None:
                try:
                    sink.close()
                except Exception:
                    pass
                with self._lock:
                    if self._sink is sink:
                        self._sink = None
            segment.end_t0 = time.perf_counter()


class KokoroSpeechBackend(_NeuralSpeechBackendBase):
    """Secondary local neural TTS: Kokoro-82M via kokoro_mlx or kokoro_onnx.

    ``kokoro_mlx`` (Apple Silicon MLX) is preferred; ``kokoro_onnx`` is the
    fallback.  A full short phrase is synthesized, converted to PCM16, then
    played in <= 60 ms chunks so ``stop()`` cuts playback off immediately.
    """

    name = "KokoroSpeechBackend"
    sample_rate = 24000
    frame_ms = 60.0

    def __init__(
        self,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        wav_output_dir: str | None = None,
        kokoro_mlx_module: Any = None,
        kokoro_onnx_module: Any = None,
        sounddevice_module: Any = None,
        onnx_model_path: str | None = None,
        onnx_voices_path: str | None = None,
        mlx_model: str | None = None,
        lang: str = "en-us",
    ) -> None:
        self.voice = voice
        self.speed = float(speed)
        self.lang = lang
        self._kokoro_mlx = kokoro_mlx_module
        self._kokoro_onnx = kokoro_onnx_module
        self._onnx_model_path = onnx_model_path or os.environ.get("TIDE_KOKORO_ONNX_MODEL")
        self._onnx_voices_path = onnx_voices_path or os.environ.get("TIDE_KOKORO_ONNX_VOICES")
        self._mlx_model = mlx_model
        self._tts: Any = None
        self.engine: str | None = None
        self._init_state(wav_output_dir=wav_output_dir, sounddevice_module=sounddevice_module)

    def _load_engine(self) -> tuple[Any, str]:
        with self._load_lock:
            with self._lock:
                if self._tts is not None:
                    return self._tts, self.engine or ""
            if self._kokoro_mlx is not None or _module_available("kokoro_mlx"):
                mod = self._kokoro_mlx
                if mod is None:
                    import kokoro_mlx as mod  # type: ignore
                cls = getattr(mod, "KokoroTTS", None)
                if cls is None or not hasattr(cls, "from_pretrained"):
                    raise RuntimeError("KokoroSpeechBackend: kokoro_mlx.KokoroTTS.from_pretrained is unavailable")
                tts = cls.from_pretrained(self._mlx_model) if self._mlx_model else cls.from_pretrained()
                engine = "kokoro_mlx"
            elif self._kokoro_onnx is not None or _module_available("kokoro_onnx"):
                mod = self._kokoro_onnx
                if mod is None:
                    import kokoro_onnx as mod  # type: ignore
                cls = getattr(mod, "Kokoro", None)
                if cls is None:
                    raise RuntimeError("KokoroSpeechBackend: kokoro_onnx.Kokoro is unavailable")
                model_path = self._onnx_model_path or "kokoro-v1.0.onnx"
                voices_path = self._onnx_voices_path or "voices-v1.0.bin"
                tts = cls(model_path, voices_path)
                engine = "kokoro_onnx"
            else:
                raise RuntimeError(KOKORO_MISSING_MESSAGE)
            with self._lock:
                self._tts = tts
                self.engine = engine
            return tts, engine

    def warmup(self) -> Any:
        tts, _engine = self._load_engine()
        return tts

    def _synthesize(self, text: str) -> tuple[bytes, int]:
        tts, engine = self._load_engine()
        voice = self.voice or "af_heart"
        if engine == "kokoro_mlx":
            result = tts.generate(text, voice=voice, speed=self.speed, sample_rate=self.sample_rate)
            audio = getattr(result, "audio", None)
            if audio is None and isinstance(result, dict):
                audio = result.get("audio")
            if audio is None and isinstance(result, tuple):
                audio = result[0]
            if audio is None:
                audio = result
            sr = getattr(result, "sample_rate", None)
            if sr is None and isinstance(result, dict):
                sr = result.get("sample_rate")
            if sr is None and isinstance(result, tuple) and len(result) > 1:
                sr = result[1]
            return _pcm16_from_chunk(audio), int(sr or self.sample_rate)
        out = tts.create(text, voice=voice, speed=self.speed, lang=self.lang)
        if isinstance(out, tuple) and len(out) == 2:
            samples, sr = out
        else:
            samples, sr = out, self.sample_rate
        return _pcm16_from_chunk(samples), int(sr or self.sample_rate)

    def speak_async(self, segment: SpeechSegment, cancel_event: threading.Event | None = None) -> None:
        if (
            self._kokoro_mlx is None
            and self._kokoro_onnx is None
            and not (_module_available("kokoro_mlx") or _module_available("kokoro_onnx"))
        ):
            raise RuntimeError(KOKORO_MISSING_MESSAGE)
        self._start(segment, cancel_event, "kokoro")

    def _run(self, segment: SpeechSegment, cancel_event: threading.Event) -> None:
        try:
            if cancel_event.is_set():
                return
            pcm, sr = self._synthesize(segment.text)
            if cancel_event.is_set() or not pcm:
                return
            self._play_pcm(segment, cancel_event, pcm, sr)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            if segment.stop_reason is None:
                segment.stop_reason = "backend_error"
        finally:
            segment.end_t0 = time.perf_counter()

    def _close_engine(self) -> None:
        tts = self._tts
        if tts is not None and hasattr(tts, "close"):
            tts.close()


def _resolve_auto_mode() -> str:
    """``auto`` = Phonon if installed, else Kokoro, else a clear actionable error."""
    if _module_available("ptts"):
        return "phonon"
    if _module_available("kokoro_mlx") or _module_available("kokoro_onnx"):
        return "kokoro"
    raise RuntimeError(
        "No local neural TTS backend is installed. Install Gradium Phonon 31M with: "
        + PHONON_INSTALL_HINT
        + ". Or install Kokoro-82M with: "
        + KOKORO_INSTALL_HINT
        + ". macOS built-in speech synthesis is disallowed and is not a fallback."
    )


def make_speech_backend(policy: SpeechPolicy) -> SpeechOutputBackend:
    """Build the backend named by ``policy.mode`` (lazy imports only on use)."""
    mode = policy.mode
    if mode == "auto":
        mode = _resolve_auto_mode()
    if mode in ("off", "dry_run"):
        return NullSpeechBackend()
    if mode == "fake":
        return FakeSpeechBackend()
    if mode == "phonon":
        return PhononSpeechBackend(
            voice=policy.voice, speed=policy.speed, wav_output_dir=policy.wav_output_dir
        )
    if mode == "kokoro":
        return KokoroSpeechBackend(
            voice=policy.voice, speed=policy.speed, wav_output_dir=policy.wav_output_dir
        )
    raise ValueError(f"unknown speak mode {policy.mode!r}")


# ---------------------------------------------------------------------------
# SpeechController
# ---------------------------------------------------------------------------


@dataclass
class _TurnContext:
    turn_id: str
    epoch: int | None
    dry_run: bool
    clock: Any = None
    active: bool = True
    completed: bool = False
    segments: list[SpeechSegment] = field(default_factory=list)
    early_spoken_ids: set[str] = field(default_factory=set)
    early_phrase_fired: bool = False
    blocked_nodes: set[str] = field(default_factory=set)
    muted_reason: str | None = None
    barge_in_stop_ms: float | None = None
    summary: dict | None = None
    receipt: Any = None


@dataclass
class _Job:
    ctx: _TurnContext
    segment: SpeechSegment
    epoch: int | None
    cancel_event: threading.Event | None = None


class SpeechController:
    """Thread-safe, serialized (at most one active) speech output controller."""

    def __init__(
        self,
        policy: SpeechPolicy,
        backend: SpeechOutputBackend | None = None,
        *,
        cancel_epoch: Any = None,
    ) -> None:
        if policy.mode == "auto":
            policy = replace(policy, mode=_resolve_auto_mode())
        self.policy = policy
        self.backend = backend if backend is not None else make_speech_backend(policy)
        self.cancel_epoch = cancel_epoch
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._queue: deque[_Job] = deque()
        self._active_job: _Job | None = None
        self._turn: _TurnContext | None = None
        self._contexts: dict[str, _TurnContext] = {}
        self._seg_seq = 0
        self._mic_open = False
        self._closed = False
        self._worker: threading.Thread | None = None
        self.last_error: str | None = None

    # -- properties ----------------------------------------------------------
    @property
    def mode(self) -> str:
        return self.policy.mode

    @property
    def backend_name(self) -> str:
        return type(self.backend).__name__

    def set_cancel_epoch(self, cancel_epoch: Any) -> None:
        with self._lock:
            self.cancel_epoch = cancel_epoch

    # -- helpers (call with lock held) --------------------------------------
    def _epoch_now(self) -> int | None:
        if self.cancel_epoch is None:
            return None
        try:
            return int(self.cancel_epoch.epoch)
        except Exception:
            return None

    def _epoch_matches(self, epoch: int | None) -> bool:
        if epoch is None or self.cancel_epoch is None:
            return True
        return self._epoch_now() == int(epoch)

    def _normal_epoch(self, epoch: int | None) -> int | None:
        value = self._epoch_now()
        if epoch is None:
            return value
        return int(epoch)

    def _next_segment_id(self) -> str:
        self._seg_seq += 1
        return f"seg-{self._seg_seq:04d}"

    def _muted_for_mic(self) -> bool:
        return bool(self.policy.mute_when_mic_open and self._mic_open)

    def _ensure_worker_locked(self) -> None:
        if self._closed:
            return
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._worker_main, name="tide-speech", daemon=True)
            self._worker.start()

    def _enqueue_locked(self, ctx: _TurnContext, segment: SpeechSegment) -> None:
        job = _Job(ctx=ctx, segment=segment, epoch=ctx.epoch)
        self._queue.append(job)
        self._ensure_worker_locked()
        self._cv.notify_all()

    # -- public API ----------------------------------------------------------
    def begin_turn(
        self,
        turn_id: str,
        *,
        epoch: int | None = None,
        dry_run: bool = False,
        clock: Any = None,
    ) -> None:
        with self._lock:
            previous = self._turn
            if previous is not None and previous.active:
                previous.active = False
            ctx = _TurnContext(
                turn_id=str(turn_id),
                epoch=self._normal_epoch(epoch),
                dry_run=bool(dry_run),
                clock=clock,
            )
            self._turn = ctx
            self._contexts[str(turn_id)] = ctx

    def on_node_verified(
        self,
        node_receipt: Any,
        *,
        verified_t0: float | None = None,
        clock: Any = None,
        total_nodes: int | None = None,
    ) -> SpeechSegment | None:
        """Handle one completed node; fire the first early phrase if allowed."""
        if self.policy.mode == "off":
            return None
        with self._lock:
            ctx = self._turn
            if ctx is None or not ctx.active or self._closed:
                return None
            if clock is not None:
                ctx.clock = clock
            if not self._epoch_matches(ctx.epoch):
                return None
            if not is_verified_node(node_receipt):
                if _counts_as_unverified_blocked(node_receipt):
                    nid = _node_id(node_receipt) or f"anonymous-{len(ctx.blocked_nodes)}"
                    ctx.blocked_nodes.add(nid)
                self._refresh_locked(ctx)
                return None
            if ctx.dry_run or self.policy.mode == "dry_run":
                nid = _node_id(node_receipt) or f"anonymous-{len(ctx.blocked_nodes)}"
                ctx.blocked_nodes.add(nid)
                self._refresh_locked(ctx)
                return None
            if ctx.early_phrase_fired or not self.policy.early_phrase:
                return None
            phrase, _kind, redacted, reasons = compose_node_phrase(node_receipt, policy=self.policy)
            if not phrase:
                nid = _node_id(node_receipt) or f"anonymous-{len(ctx.blocked_nodes)}"
                ctx.blocked_nodes.add(nid)
                self._refresh_locked(ctx)
                return None
            nid = _node_id(node_receipt)
            v_t0 = float(verified_t0) if verified_t0 is not None else time.perf_counter()
            segment = SpeechSegment(
                segment_id=self._next_segment_id(),
                kind="verified_early",
                node_id=nid,
                text=phrase,
                redacted=bool(redacted),
                redaction_reasons=list(reasons),
                verified_t0=v_t0,
            )
            ctx.segments.append(segment)
            ctx.early_phrase_fired = True
            if nid is not None:
                ctx.early_spoken_ids.add(nid)
            if self._muted_for_mic():
                ctx.muted_reason = "mic_open"
                segment.stop_reason = "mic_open"
            elif self._epoch_matches(ctx.epoch):
                self._enqueue_locked(ctx, segment)
            else:
                segment.stop_reason = "stale_epoch"
            self._refresh_locked(ctx)
            return segment

    def on_turn_complete(
        self,
        turn_receipt: Any,
        *,
        verified_t0: float | None = None,
        clock: Any = None,
    ) -> dict | None:
        """Compose remaining phrases and return the additive speech summary."""
        if self.policy.mode == "off":
            with self._lock:
                ctx = self._turn
                if ctx is not None and ctx.turn_id == str(_field(turn_receipt, "turn_id", "") or ""):
                    ctx.active = False
                    ctx.completed = True
            return None
        with self._lock:
            turn_id = str(_field(turn_receipt, "turn_id", "") or "")
            ctx = self._turn
            if ctx is None or ctx.turn_id != turn_id:
                ctx = self._contexts.get(turn_id)
            if ctx is None:
                receipt_mode = str(_field(turn_receipt, "mode", "") or "")
                epoch = _field(turn_receipt, "epoch", None)
                ctx = _TurnContext(
                    turn_id=turn_id or f"turn-{len(self._contexts) + 1}",
                    epoch=self._normal_epoch(epoch),
                    dry_run=(receipt_mode == "dry-run" or self.policy.mode == "dry_run"),
                    clock=clock,
                )
                self._turn = ctx
                self._contexts[ctx.turn_id] = ctx
            if clock is not None:
                ctx.clock = clock
            ctx.receipt = turn_receipt
            if str(_field(turn_receipt, "mode", "") or "") == "dry-run":
                ctx.dry_run = True
            nodes = list(_field(turn_receipt, "nodes", None) or [])
            if ctx.dry_run or self.policy.mode == "dry_run":
                for node in nodes:
                    nid = _node_id(node) or f"anonymous-{len(ctx.blocked_nodes)}"
                    ctx.blocked_nodes.add(nid)
            else:
                for node in nodes:
                    if not is_verified_node(node) and _counts_as_unverified_blocked(node):
                        nid = _node_id(node) or f"anonymous-{len(ctx.blocked_nodes)}"
                        ctx.blocked_nodes.add(nid)

            compose_policy = self.policy
            if ctx.dry_run and self.policy.mode != "dry_run":
                # A dry-run session must never emit a live success claim, even
                # if a caller supplies a receipt that says mode="live".
                compose_policy = replace(self.policy, mode="dry_run")
            tuples = compose_turn_phrases(
                turn_receipt,
                policy=compose_policy,
                already_spoken_node_ids=set(ctx.early_spoken_ids),
            )
            for phrase, kind, redacted, reasons in tuples:
                if not phrase:
                    continue
                seg = SpeechSegment(
                    segment_id=self._next_segment_id(),
                    kind=kind,
                    node_id=None,
                    text=phrase,
                    redacted=bool(redacted),
                    redaction_reasons=list(reasons),
                )
                if kind == "dry_run_preview":
                    seg.stop_reason = "dry_run"
                    ctx.segments.append(seg)
                    continue
                if kind in ("verified_final", "verified_early"):
                    seg.verified_t0 = float(verified_t0) if verified_t0 is not None else time.perf_counter()
                ctx.segments.append(seg)
                if not self._epoch_matches(ctx.epoch):
                    seg.stop_reason = "stale_epoch"
                    continue
                if self._muted_for_mic():
                    ctx.muted_reason = "mic_open"
                    seg.stop_reason = "mic_open"
                    continue
                self._enqueue_locked(ctx, seg)

            ctx.active = False
            ctx.completed = True
            self._build_summary_locked(ctx)
            self._refresh_locked(ctx)
            return ctx.summary

    def stop_now(self, reason: str = "barge_in", *, clock: Any = None) -> float:
        """Cancel active playback, clear the queue, and return stop latency in ms."""
        with self._lock:
            had_work = bool(self._active_job is not None or self._queue)
            first_queued = self._queue[0].ctx if self._queue else None
            ctx = (
                self._active_job.ctx
                if self._active_job is not None
                else (first_queued if first_queued is not None else self._turn)
            )
            if clock is not None and ctx is not None:
                ctx.clock = clock
            if reason == "mic_open" and ctx is not None:
                ctx.muted_reason = "mic_open"
            # Drop every queued segment; it may never speak.
            queued: list[_Job] = []
            while self._queue:
                job = self._queue.popleft()
                queued.append(job)
            active = self._active_job
            if active is not None and active.cancel_event is not None:
                # The worker may have popped this job but not yet reached
                # backend.speak_async(); its cancel event is the handshake
                # that makes a stop land even before a backend thread exists.
                active.cancel_event.set()
            ms = 0.0
            if active is not None:
                if active.segment.interrupted and active.segment.stop_reason is not None:
                    # A second stop (e.g. stop_speaking("cancel_phrase") followed
                    # immediately by interrupt()'s stop_speaking("cancelled")) can
                    # race the worker clearing the active job.  Never overwrite
                    # the first, truthful stop reason / measured latency.
                    ms = float(active.segment.barge_in_stop_ms or 0.0)
                else:
                    ms = float(self.backend.stop() or 0.0)
                    active.segment.interrupted = True
                    active.segment.stop_reason = reason
                    active.segment.barge_in_stop_ms = round(ms, 3)
                    if active.ctx is not None:
                        active.ctx.barge_in_stop_ms = round(ms, 3)
            elif had_work:
                ms = 0.0
                if ctx is not None:
                    ctx.barge_in_stop_ms = 0.0
            for job in queued:
                if job.cancel_event is not None:
                    job.cancel_event.set()
                job.segment.interrupted = True
                job.segment.stop_reason = reason
                job.segment.barge_in_stop_ms = round(ms, 3)
            self._cv.notify_all()
            if active is not None and ctx is not None and ctx.clock is not None:
                try:
                    ctx.clock.mark(
                        "speech.barge_in",
                        reason=reason,
                        barge_in_stop_ms=round(ms, 3),
                        turn_id=ctx.turn_id,
                        segment_id=active.segment.segment_id,
                    )
                except Exception:
                    pass
            if ctx is not None:
                self._refresh_locked(ctx)
            return round(ms, 3)

    def set_mic_open(self, is_open: bool) -> None:
        was_speaking = False
        with self._lock:
            self._mic_open = bool(is_open)
            if self._mic_open and self.policy.mute_when_mic_open and self.is_speaking():
                was_speaking = True
        if was_speaking:
            self.stop_now("mic_open")

    def is_speaking(self) -> bool:
        with self._lock:
            if self._active_job is not None or self._queue:
                return True
        try:
            return bool(self.backend.is_speaking())
        except Exception:
            return False

    def wait_idle(self, timeout_s: float = 2.0) -> bool:
        deadline = time.perf_counter() + max(0.0, float(timeout_s))
        with self._cv:
            while self._active_job is not None or self._queue:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return False
                self._cv.wait(timeout=remaining)
        try:
            return not self.backend.is_speaking()
        except Exception:
            return True

    def close(self) -> None:
        try:
            self.stop_now("close")
        except Exception:
            pass
        with self._cv:
            self._closed = True
            while self._queue:
                job = self._queue.popleft()
                job.segment.interrupted = True
                job.segment.stop_reason = "close"
            self._cv.notify_all()
            worker = self._worker
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=1.0)
        try:
            self.backend.close()
        except Exception:
            pass

    def __enter__(self) -> "SpeechController":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    # -- summary -------------------------------------------------------------
    def _build_summary_locked(self, ctx: _TurnContext) -> None:
        ctx.summary = {
            "mode": self.policy.mode,
            "backend": self.backend_name,
            "quiet_default": True,
            "early_phrase_enabled": bool(self.policy.early_phrase),
            "muted_reason": ctx.muted_reason,
            "segments": [],
            "verified_to_first_audio_ms": None,
            "barge_in_stop_ms": ctx.barge_in_stop_ms,
            "spoken_count": 0,
            "interrupted_count": 0,
            "sensitive_redacted_count": 0,
            "unverified_blocked_count": 0,
        }
        self._refresh_locked(ctx)

    def _refresh_locked(self, ctx: _TurnContext) -> None:
        if ctx is None or ctx.summary is None:
            return
        summary = ctx.summary
        seg_dicts = [seg.to_dict() for seg in ctx.segments]
        if isinstance(summary.get("segments"), list):
            summary["segments"][:] = seg_dicts
        else:
            summary["segments"] = seg_dicts
        pairs = [
            (seg.first_audio_t0 - seg.verified_t0) * 1000.0
            for seg in ctx.segments
            if seg.first_audio_t0 is not None and seg.verified_t0 is not None
        ]
        summary["verified_to_first_audio_ms"] = round(max(0.0, min(pairs)), 3) if pairs else None
        summary["barge_in_stop_ms"] = ctx.barge_in_stop_ms
        summary["muted_reason"] = ctx.muted_reason
        summary["spoken_count"] = sum(1 for seg in ctx.segments if seg.spoken)
        summary["interrupted_count"] = sum(1 for seg in ctx.segments if seg.interrupted)
        summary["sensitive_redacted_count"] = sum(1 for seg in ctx.segments if seg.redacted)
        summary["unverified_blocked_count"] = len(ctx.blocked_nodes)
        # Keep the receipt's clock snapshot in sync with late speech marks
        # (first audio / barge-in can happen after the turn receipt is built).
        if ctx.receipt is not None and ctx.clock is not None and hasattr(ctx.clock, "to_record"):
            try:
                ctx.receipt.clock = ctx.clock.to_record()
            except Exception:
                pass

    # -- worker --------------------------------------------------------------
    def _worker_main(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._closed:
                    self._cv.wait()
                if self._closed:
                    return
                job = self._queue.popleft()
                self._active_job = job
                job.cancel_event = threading.Event()
            try:
                self._run_job(job)
            except Exception:
                # Speech must never crash the executor.
                pass
            finally:
                with self._cv:
                    if self._active_job is job:
                        self._active_job = None
                    self._cv.notify_all()

    def _run_job(self, job: _Job) -> None:
        seg = job.segment
        with self._lock:
            if self._closed:
                seg.stop_reason = "closed"
                return
            if not self._epoch_matches(job.epoch):
                seg.stop_reason = "stale_epoch"
                self._refresh_locked(job.ctx)
                return
            if self._muted_for_mic():
                job.ctx.muted_reason = "mic_open"
                seg.stop_reason = "mic_open"
                self._refresh_locked(job.ctx)
                return
            ev = job.cancel_event
            if (ev is not None and ev.is_set()) or seg.interrupted:
                # stop_now() ran after _worker_main popped this job but before
                # the backend started: never start already-cancelled audio.
                seg.interrupted = True
                if seg.stop_reason is None:
                    seg.stop_reason = "cancelled"
                self._refresh_locked(job.ctx)
                return
            # Register the backend while still holding the controller lock so
            # stop_now() cannot slip between this check and speak_async();
            # once the lock is released a stop sees the registered thread.
            try:
                self.backend.speak_async(seg, ev)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                seg.stop_reason = "backend_error"
                self._refresh_locked(job.ctx)
                return
        # Wait for this utterance only.  stop_now() calls backend.stop() from
        # another thread; this join then returns promptly (no lock is held
        # while waiting, so barge-in cannot deadlock).
        try:
            self.backend.wait_idle(timeout_s=120.0)
        except Exception:
            pass
        with self._lock:
            if seg.end_t0 is None:
                seg.end_t0 = time.perf_counter()
            if seg.first_audio_t0 is not None and seg.first_audio_timing_source:
                if seg.verified_t0 is not None and seg.verified_to_first_audio_ms is None:
                    seg.verified_to_first_audio_ms = round(
                        max(0.0, (seg.first_audio_t0 - seg.verified_t0) * 1000.0), 3
                    )
                clock = job.ctx.clock
                if clock is not None and not getattr(job, "_first_audio_marked", False):
                    try:
                        clock.mark(
                            "speech.first_audio",
                            turn_id=job.ctx.turn_id,
                            segment_id=seg.segment_id,
                            kind=seg.kind,
                            node_id=seg.node_id,
                            verified_to_first_audio_ms=seg.verified_to_first_audio_ms,
                            first_audio_timing_source=seg.first_audio_timing_source,
                        )
                    except Exception:
                        pass
                    job._first_audio_marked = True
            self._refresh_locked(job.ctx)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_speech_controller(
    speak: str | SpeechPolicy | SpeechController = "off",
    *,
    cancel_epoch: Any = None,
) -> SpeechController:
    """Build a ``SpeechController`` from a mode string, policy or existing one."""
    if isinstance(speak, SpeechController):
        if cancel_epoch is not None and speak.cancel_epoch is None:
            speak.set_cancel_epoch(cancel_epoch)
        return speak
    if isinstance(speak, SpeechPolicy):
        policy = speak
    elif speak is None:
        policy = SpeechPolicy()
    elif isinstance(speak, str):
        policy = SpeechPolicy(mode=speak)
    else:
        raise TypeError("speak must be a mode string, SpeechPolicy or SpeechController")
    return SpeechController(policy, make_speech_backend(policy), cancel_epoch=cancel_epoch)


# ---------------------------------------------------------------------------
# Read-only probe + CLI
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Read-only probe + CLI
# ---------------------------------------------------------------------------


def probe() -> dict:
    """Read-only capability probe: never imports a TTS runtime, never speaks."""
    phonon = _module_available("ptts")
    kokoro_mlx = _module_available("kokoro_mlx")
    kokoro_onnx = _module_available("kokoro_onnx")
    if phonon:
        recommended = "phonon"
    elif kokoro_mlx or kokoro_onnx:
        recommended = "kokoro"
    else:
        recommended = None
    return {
        "ok": True,
        "modes": list(SPEAK_MODES),
        "cli_modes": list(CLI_SPEAK_MODES),
        "quiet_default": True,
        "default_mode": "off",
        "early_phrase_default": True,
        "mute_when_mic_open_default": True,
        "macos_tts_disallowed": True,
        "phonon_available": phonon,
        "kokoro_mlx_available": kokoro_mlx,
        "kokoro_onnx_available": kokoro_onnx,
        "sounddevice_available": _module_available("sounddevice"),
        "recommended_backend": recommended,
        "phonon_model": PHONON_MODEL,
        "install_hints": {"phonon": PHONON_INSTALL_HINT, "kokoro": KOKORO_INSTALL_HINT},
        "first_audio_timing_sources": ["fake_first_chunk", "pcm_first_frame"],
        "note": (
            "Local neural TTS only: Phonon 31M (ptts) primary, Kokoro-82M "
            "(kokoro_mlx/kokoro_onnx) secondary. macOS built-in speech synthesis is "
            "disallowed and is never used. Default mode off is silent."
        ),
    }


def _cli_build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tide.speak",
        description="Tide local neural voice output (quiet by default; no audio unless explicitly requested).",
    )
    p.add_argument("--check", action="store_true", help="read-only capability probe (JSON; never speaks)")
    p.add_argument("--speak", choices=list(CLI_SPEAK_MODES), default="off", help="speech output mode (default off)")
    p.add_argument("--voice", default=None, help="backend voice name (e.g. Easton for Phonon, af_heart for Kokoro)")
    p.add_argument("--text", default=None, help="text to synthesize (requires an explicit --speak mode)")
    p.add_argument("--wav-dir", default=None, help="headless WAV output directory (stdlib wave; no speakers)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _cli_build_parser()
    args = parser.parse_args(argv)
    if args.check or args.text is None:
        info = probe()
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0

    try:
        mode = args.speak
        if mode == "auto":
            mode = _resolve_auto_mode()
        policy = SpeechPolicy(mode=mode, voice=args.voice, wav_output_dir=args.wav_dir)
        backend = make_speech_backend(policy)
        safe_text, redacted, reasons = sanitize_spoken_text(args.text, max_chars=policy.max_phrase_chars)
        segment = SpeechSegment(
            segment_id="cli-0001",
            kind="cli",
            node_id=None,
            text=safe_text,
            redacted=redacted,
            redaction_reasons=reasons,
        )
        if mode not in ("off", "dry_run"):
            ev = threading.Event()
            backend.speak_async(segment, ev)
            backend.wait_idle(timeout_s=300.0 if mode in ("phonon", "kokoro") else 15.0)
        else:
            segment.stop_reason = "quiet_default" if mode == "off" else "dry_run"
        audio_bytes = None
        if segment.audio_path:
            try:
                audio_bytes = os.path.getsize(segment.audio_path)
            except OSError:
                audio_bytes = None
        payload = {
            "ok": True,
            "mode": mode,
            "requested_mode": args.speak,
            "quiet_default": mode == "off",
            "macos_tts_disallowed": True,
            "text": safe_text,
            "redacted": redacted,
            "redaction_reasons": reasons,
            "spoken": bool(segment.spoken),
            "segment": segment.to_dict(),
            "backend": type(backend).__name__,
            "audio_path": segment.audio_path,
            "audio_bytes": audio_bytes,
            "audio_path_present": bool(segment.audio_path and os.path.exists(segment.audio_path)),
            "first_audio_timing_source": segment.first_audio_timing_source,
            "backend_error": getattr(backend, "last_error", None),
        }
        backend.close()
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
