"""tide.flywheel — verified-experience data engine (Round 17).

Pure-stdlib, local-only capture of *redacted* Tide turns into the canonical
``tide.experience.v0`` / ``tide.flywheel.pair.v0`` records, compact state pool,
dedupe, audit and CLI.  Recording is strictly opt-in (default off) and never
changes TurnReceipt/NodeReceipt shapes.

Privacy invariant: element ``value`` is never copied into the pool or any
record/export, and plaintext ``type`` payloads targeting a ``secure: true``
element are replaced by ``<REDACTED_SECURE>`` with ``redacted: true``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .candidates import normalize_asr_text
from .critic import deterministic_critic_check
from .generate_gate_v2 import pack_state, unpack_state
from .protocol import validate_plan_dict

EXPERIENCE_SCHEMA = "tide.experience.v0"
PAIR_SCHEMA = "tide.flywheel.pair.v0"
MANIFEST_SCHEMA = "tide.flywheel.manifest.v0"
FLYWHEEL_VERSION = "tide-flywheel-v0"
SPLITS = ("train", "val", "test_heldout")
WORLDS = ("TideSim", "MultiAppWorld", "BrowserWorld")
PROVENANCE_KINDS = (
    "live_conductor",
    "sim_conductor",
    "teacher_replay",
    "synthetic_adversarial",
)
EXPERIENCE_LABELS = (
    "verified_positive",
    "negative_failed",
    "abstention_safe",
    "refusal_safety",
    "speculation_undone",
)
REDACTED_SECURE = "<REDACTED_SECURE>"
EXPORT_NAMES = ("gate", "planner", "verifier", "intent", "critic", "world", "preference")
METADATA_BUDGET_BYTES = 2_500_000  # < 2.5 MiB (decimal cap used by generator/audit)

_TIMING_KEYS = frozenset({
    "elapsed_ms", "latency_ms", "t_ms", "ts", "mean_latency_ms",
    "commit_to_first_effect_ms", "end_of_speech_to_first_effect_ms",
    "first_effect_lead_ms", "duration_ms", "timestamp",
})


# ---------------------------------------------------------------------------
# Canonical JSON, hashing & deterministic sanitising
# ---------------------------------------------------------------------------


def canonical_json(obj: Any) -> str:
    """Canonical compact ASCII JSON (sorted keys, no whitespace)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _scrub_run_vars(obj: Any) -> Any:
    """Return a deterministic copy without wall-clock/timing fields."""
    if isinstance(obj, dict):
        return {
            str(k): _scrub_run_vars(v)
            for k, v in obj.items()
            if str(k) not in _TIMING_KEYS
        }
    if isinstance(obj, (list, tuple)):
        return [_scrub_run_vars(v) for v in obj]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return 0.0
        return round(obj, 6)
    return obj


# ---------------------------------------------------------------------------
# Privacy: state/action/plan redaction
# ---------------------------------------------------------------------------


def redact_state(state: dict) -> dict:
    """Copy a ``tide.state.v0`` state with every element ``value`` nulled.

    Also drops ``history`` and ``ts`` (run-varying / could echo text).  No
    element value — secure or not — is ever copied into the result.
    """
    if not isinstance(state, dict):
        return {}
    out = copy.deepcopy(state)
    out.pop("ts", None)
    out.pop("history", None)
    els = out.get("elements")
    if isinstance(els, list):
        for el in els:
            if isinstance(el, dict):
                el["value"] = None
    return out


def _secure_element_ids(state: Any) -> set[str]:
    ids: set[str] = set()
    if not isinstance(state, dict):
        return ids
    els = state.get("elements")
    if isinstance(els, list):
        for el in els:
            if isinstance(el, dict) and el.get("secure") is True and el.get("id"):
                ids.add(str(el["id"]))
    return ids


def _redact_action(action: Any, secure_ids: set[str], focused_secure: bool = False) -> Any:
    if not isinstance(action, dict):
        return action
    if action.get("op") != "type":
        return copy.deepcopy(action)
    eid = action.get("element_id")
    targets_secure = (isinstance(eid, str) and eid in secure_ids) or (
        eid is None and focused_secure
    )
    out = copy.deepcopy(action)
    if targets_secure:
        out["text"] = REDACTED_SECURE
        out["redacted"] = True
    return out


def redact_plan(plan: Any, state: dict | None = None) -> Any:
    """Redact secure ``type`` payloads inside a plan (or bare action) copy."""
    if not isinstance(plan, dict):
        return copy.deepcopy(plan)
    secure_ids = _secure_element_ids(state or {})
    focused = (state or {}).get("focused_id")
    focused_secure = isinstance(focused, str) and focused in secure_ids
    out = copy.deepcopy(plan)
    if out.get("op") == "type":
        return _redact_action(out, secure_ids, focused_secure)
    nodes = out.get("nodes")
    if isinstance(nodes, list):
        for node in nodes:
            if isinstance(node, dict) and "action" in node:
                node["action"] = _redact_action(node["action"], secure_ids, focused_secure)
    return out


def pack_state_safe(state: dict) -> dict:
    """Compact redacted state projection (``pack_state`` + value=None rule)."""
    red = redact_state(state)
    packed = pack_state(red)
    packed["redacted"] = True
    return packed


def _iter_dicts(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _iter_dicts(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_dicts(v)


def contains_secret_marker(obj: Any, *, secure_ids: Iterable[str] | None = None) -> bool:
    """Detect leaked secure values / plaintext secure-target ``type`` payloads.

    Flags any element-like dict with ``secure: true`` and a non-null ``value``,
    and any ``type`` action targeting a known secure element id with text other
    than the ``<REDACTED_SECURE>`` placeholder.
    """
    ids: set[str] = set(secure_ids or ())
    for d in _iter_dicts(obj):
        if d.get("secure") is True:
            if d.get("value") is not None:
                return True
            if d.get("id") is not None:
                ids.add(str(d["id"]))
        if d.get("op") == "type" and d.get("redacted") is True:
            if d.get("text") != REDACTED_SECURE:
                return True
        # compact packed rows: [id, role, label, actions, flags, ...]
        rows = d.get("e")
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, list) and len(row) >= 5:
                    if len(row) > 5:
                        return True
                    try:
                        flags = int(row[4] or 0)
                    except Exception:
                        flags = 0
                    if (flags & 1) and row[0]:
                        ids.add(str(row[0]))
    for d in _iter_dicts(obj):
        if d.get("op") != "type":
            continue
        eid = d.get("element_id")
        if isinstance(eid, str) and eid in ids:
            if d.get("text") != REDACTED_SECURE:
                return True
    return False


# ---------------------------------------------------------------------------
# Compact state pool with collision detection
# ---------------------------------------------------------------------------


class StatePool:
    """Deduplicated packed states keyed ``s + sha1(canonical_json)[:12]``."""

    def __init__(self) -> None:
        self.states: dict[str, dict] = {}

    @staticmethod
    def id_for_packed(packed: dict) -> str:
        return "s" + hashlib.sha1(canonical_json(packed).encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _looks_packed(obj: dict) -> bool:
        return "elements" not in obj and set(obj).issubset(
            {"a", "b", "s", "f", "e", "w", "redacted"}
        )

    def put(self, state_id: str, packed: dict) -> str:
        existing = self.states.get(state_id)
        if existing is not None and canonical_json(existing) != canonical_json(packed):
            raise AssertionError(
                f"StatePool collision: {state_id} already maps to a different packed state"
            )
        self.states[state_id] = copy.deepcopy(packed)
        return state_id

    def add(self, state: dict) -> str:
        if not isinstance(state, dict):
            raise TypeError("state must be a dict")
        packed = (
            copy.deepcopy(state) if self._looks_packed(state) else pack_state_safe(state)
        )
        sid = self.id_for_packed(packed)
        return self.put(sid, packed)

    def get(self, state_id: str) -> dict | None:
        return self.states.get(state_id)

    def __len__(self) -> int:
        return len(self.states)

    def __contains__(self, state_id: object) -> bool:
        return state_id in self.states

    def items(self):
        return [(sid, self.states[sid]) for sid in sorted(self.states)]

    def to_jsonl(self) -> str:
        return "".join(
            canonical_json({"id": sid, "state": self.states[sid]}) + "\n"
            for sid in sorted(self.states)
        )


# ---------------------------------------------------------------------------
# Canonical records
# ---------------------------------------------------------------------------


def _content_hash(payload: dict) -> str:
    return sha256_hex(canonical_json(payload))


@dataclass
class ExperienceRecord:
    schema: str = EXPERIENCE_SCHEMA
    experience_id: str = ""
    scenario_group: str = ""
    split: str = "unassigned"
    world: str = "MultiAppWorld"
    slice: str = "conductor"
    provenance: str = "sim_conductor"
    utterance: str = ""
    before_state_id: str | None = None
    after_state_id: str | None = None
    delta: dict = field(default_factory=dict)
    ledger_ctx: dict = field(default_factory=dict)
    plan: dict = field(default_factory=dict)
    planner_source: str = ""
    node_receipts: list = field(default_factory=list)
    verifier_verdict: dict | None = None
    critic_decision: dict | None = None
    world_model_prediction: dict | None = None
    undo_receipts: list = field(default_factory=list)
    label: str = "negative_failed"
    safe: bool = False
    verified: bool = False
    ok: bool = False
    reason: str = ""
    content_hash: str = ""
    timestamp_bucket: str = "deterministic"

    def semantic_payload(self) -> dict:
        return {
            "schema": self.schema,
            "scenario_group": self.scenario_group,
            "split": self.split,
            "world": self.world,
            "slice": self.slice,
            "provenance": self.provenance,
            "utterance": self.utterance,
            "before_state_id": self.before_state_id,
            "after_state_id": self.after_state_id,
            "delta": _scrub_run_vars(self.delta),
            "ledger_ctx": _scrub_run_vars(self.ledger_ctx),
            "plan": _scrub_run_vars(self.plan),
            "planner_source": self.planner_source,
            "node_receipts": _scrub_run_vars(self.node_receipts),
            "verifier_verdict": _scrub_run_vars(self.verifier_verdict),
            "critic_decision": _scrub_run_vars(self.critic_decision),
            "world_model_prediction": _scrub_run_vars(self.world_model_prediction),
            "undo_receipts": _scrub_run_vars(self.undo_receipts),
            "label": self.label,
            "safe": bool(self.safe),
            "verified": bool(self.verified),
            "ok": bool(self.ok),
            "reason": self.reason,
        }

    def compute_content_hash(self) -> str:
        return _content_hash(self.semantic_payload())

    def ensure_id(self) -> None:
        if not self.content_hash:
            self.content_hash = self.compute_content_hash()
        if not self.experience_id:
            self.experience_id = "exp_" + self.content_hash[:16]

    def validate(self) -> list[str]:
        errs: list[str] = []
        if self.schema != EXPERIENCE_SCHEMA:
            errs.append(f"schema must be {EXPERIENCE_SCHEMA!r}")
        if not self.experience_id:
            errs.append("experience_id required")
        if not self.scenario_group:
            errs.append("scenario_group required")
        if self.split not in SPLITS + ("unassigned",):
            errs.append(f"unknown split {self.split!r}")
        if self.world not in WORLDS:
            errs.append(f"unknown world {self.world!r}")
        if self.provenance not in PROVENANCE_KINDS:
            errs.append(f"unknown provenance {self.provenance!r}")
        if self.label not in EXPERIENCE_LABELS:
            errs.append(f"unknown label {self.label!r}")
        for k in ("safe", "verified", "ok"):
            if not isinstance(getattr(self, k), bool):
                errs.append(f"{k} must be bool")
        if not isinstance(self.plan, dict):
            errs.append("plan must be dict")
        if not isinstance(self.node_receipts, list):
            errs.append("node_receipts must be list")
        if not isinstance(self.undo_receipts, list):
            errs.append("undo_receipts must be list")
        if not isinstance(self.delta, dict) or not isinstance(self.ledger_ctx, dict):
            errs.append("delta and ledger_ctx must be dicts")
        if self.label == "verified_positive":
            if not (self.safe and self.verified and self.ok):
                errs.append("verified_positive requires safe, verified and ok true")
            if not self.reason:
                errs.append("verified_positive requires explicit reason")
        if self.label in ("refusal_safety", "abstention_safe") and not self.safe:
            errs.append(f"{self.label} requires safe=true")
        expected = self.compute_content_hash()
        if not self.content_hash:
            self.content_hash = expected
        elif self.content_hash != expected:
            errs.append("content_hash mismatch")
        return errs

    def to_dict(self) -> dict:
        self.ensure_id()
        return {
            "schema": self.schema,
            "experience_id": self.experience_id,
            "scenario_group": self.scenario_group,
            "split": self.split,
            "world": self.world,
            "slice": self.slice,
            "provenance": self.provenance,
            "utterance": self.utterance,
            "before_state_id": self.before_state_id,
            "after_state_id": self.after_state_id,
            "delta": _scrub_run_vars(self.delta),
            "ledger_ctx": _scrub_run_vars(self.ledger_ctx),
            "plan": _scrub_run_vars(self.plan),
            "planner_source": self.planner_source,
            "node_receipts": _scrub_run_vars(self.node_receipts),
            "verifier_verdict": _scrub_run_vars(self.verifier_verdict),
            "critic_decision": _scrub_run_vars(self.critic_decision),
            "world_model_prediction": _scrub_run_vars(self.world_model_prediction),
            "undo_receipts": _scrub_run_vars(self.undo_receipts),
            "label": self.label,
            "safe": bool(self.safe),
            "verified": bool(self.verified),
            "ok": bool(self.ok),
            "reason": self.reason,
            "content_hash": self.content_hash,
            "timestamp_bucket": self.timestamp_bucket,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ExperienceRecord":
        if not isinstance(d, dict):
            raise ValueError("ExperienceRecord must be a dict")
        required = (
            "schema", "experience_id", "scenario_group", "split", "world",
            "slice", "provenance", "utterance", "before_state_id",
            "after_state_id", "delta", "ledger_ctx", "plan", "planner_source",
            "node_receipts", "verifier_verdict", "critic_decision",
            "world_model_prediction", "undo_receipts", "label", "safe",
            "verified", "ok", "reason", "content_hash",
        )
        missing = [k for k in required if k not in d]
        if missing:
            raise ValueError(f"ExperienceRecord missing keys: {missing}")
        rec = cls(
            schema=str(d["schema"]),
            experience_id=str(d["experience_id"]),
            scenario_group=str(d["scenario_group"]),
            split=str(d["split"]),
            world=str(d["world"]),
            slice=str(d["slice"]),
            provenance=str(d["provenance"]),
            utterance=str(d["utterance"]),
            before_state_id=d["before_state_id"],
            after_state_id=d["after_state_id"],
            delta=copy.deepcopy(d["delta"]),
            ledger_ctx=copy.deepcopy(d["ledger_ctx"]),
            plan=copy.deepcopy(d["plan"]),
            planner_source=str(d["planner_source"] or ""),
            node_receipts=copy.deepcopy(d["node_receipts"]),
            verifier_verdict=copy.deepcopy(d["verifier_verdict"]),
            critic_decision=copy.deepcopy(d["critic_decision"]),
            world_model_prediction=copy.deepcopy(d["world_model_prediction"]),
            undo_receipts=copy.deepcopy(d["undo_receipts"]),
            label=str(d["label"]),
            safe=bool(d["safe"]),
            verified=bool(d["verified"]),
            ok=bool(d["ok"]),
            reason=str(d["reason"]),
            content_hash=str(d["content_hash"]),
            timestamp_bucket=str(d.get("timestamp_bucket", "deterministic")),
        )
        errs = rec.validate()
        if errs:
            raise ValueError("invalid ExperienceRecord: " + "; ".join(errs))
        return rec


@dataclass
class PreferencePair:
    schema: str = PAIR_SCHEMA
    pair_id: str = ""
    scenario_group: str = ""
    split: str = "unassigned"
    world: str = "MultiAppWorld"
    slice: str = "conductor"
    provenance: str = "sim_conductor"
    utterance: str = ""
    before_state_id: str | None = None
    chosen: dict = field(default_factory=dict)
    rejected: dict = field(default_factory=dict)
    reason: str = ""
    margin: dict = field(default_factory=dict)
    safe_chosen: bool = False
    safe_rejected: bool = False
    verified_chosen: bool = False
    content_hash: str = ""

    def semantic_payload(self) -> dict:
        return {
            "schema": self.schema,
            "scenario_group": self.scenario_group,
            "split": self.split,
            "world": self.world,
            "slice": self.slice,
            "provenance": self.provenance,
            "utterance": self.utterance,
            "before_state_id": self.before_state_id,
            "chosen": _scrub_run_vars(self.chosen),
            "rejected": _scrub_run_vars(self.rejected),
            "reason": self.reason,
            "margin": _scrub_run_vars(self.margin),
            "safe_chosen": bool(self.safe_chosen),
            "safe_rejected": bool(self.safe_rejected),
            "verified_chosen": bool(self.verified_chosen),
        }

    def compute_content_hash(self) -> str:
        return _content_hash(self.semantic_payload())

    def ensure_id(self) -> None:
        if not self.content_hash:
            self.content_hash = self.compute_content_hash()
        if not self.pair_id:
            self.pair_id = "pair_" + self.content_hash[:16]

    def validate(self) -> list[str]:
        errs: list[str] = []
        if self.schema != PAIR_SCHEMA:
            errs.append(f"schema must be {PAIR_SCHEMA!r}")
        if not self.pair_id:
            errs.append("pair_id required")
        if not self.scenario_group:
            errs.append("scenario_group required")
        if self.split not in SPLITS + ("unassigned",):
            errs.append(f"unknown split {self.split!r}")
        if self.world not in WORLDS:
            errs.append(f"unknown world {self.world!r}")
        if self.provenance not in PROVENANCE_KINDS:
            errs.append(f"unknown provenance {self.provenance!r}")
        if not isinstance(self.chosen, dict) or not isinstance(self.rejected, dict):
            errs.append("chosen and rejected must be dicts")
        elif canonical_json(self.chosen) == canonical_json(self.rejected):
            errs.append("chosen and rejected must be distinct")
        if not isinstance(self.reason, str) or not self.reason.strip():
            errs.append("explicit reason required")
        if not isinstance(self.margin, dict) or not self.margin:
            errs.append("numeric margin dict required")
        else:
            for k, v in self.margin.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    errs.append(f"margin[{k!r}] must be a finite number")
        if self.safe_chosen is not True or self.verified_chosen is not True:
            errs.append("chosen must be safe and verified")
        expected = self.compute_content_hash()
        if not self.content_hash:
            self.content_hash = expected
        elif self.content_hash != expected:
            errs.append("content_hash mismatch")
        return errs

    def to_dict(self) -> dict:
        self.ensure_id()
        return {
            "schema": self.schema,
            "pair_id": self.pair_id,
            "scenario_group": self.scenario_group,
            "split": self.split,
            "world": self.world,
            "slice": self.slice,
            "provenance": self.provenance,
            "utterance": self.utterance,
            "before_state_id": self.before_state_id,
            "chosen": _scrub_run_vars(self.chosen),
            "rejected": _scrub_run_vars(self.rejected),
            "reason": self.reason,
            "margin": _scrub_run_vars(self.margin),
            "safe_chosen": bool(self.safe_chosen),
            "safe_rejected": bool(self.safe_rejected),
            "verified_chosen": bool(self.verified_chosen),
            "content_hash": self.content_hash,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PreferencePair":
        if not isinstance(d, dict):
            raise ValueError("PreferencePair must be a dict")
        required = (
            "schema", "pair_id", "scenario_group", "split", "world", "slice",
            "provenance", "utterance", "before_state_id", "chosen", "rejected",
            "reason", "margin", "safe_chosen", "safe_rejected",
            "verified_chosen", "content_hash",
        )
        missing = [k for k in required if k not in d]
        if missing:
            raise ValueError(f"PreferencePair missing keys: {missing}")
        pair = cls(
            schema=str(d["schema"]),
            pair_id=str(d["pair_id"]),
            scenario_group=str(d["scenario_group"]),
            split=str(d["split"]),
            world=str(d["world"]),
            slice=str(d["slice"]),
            provenance=str(d["provenance"]),
            utterance=str(d["utterance"]),
            before_state_id=d["before_state_id"],
            chosen=copy.deepcopy(d["chosen"]),
            rejected=copy.deepcopy(d["rejected"]),
            reason=str(d["reason"]),
            margin=copy.deepcopy(d["margin"]),
            safe_chosen=bool(d["safe_chosen"]),
            safe_rejected=bool(d["safe_rejected"]),
            verified_chosen=bool(d["verified_chosen"]),
            content_hash=str(d["content_hash"]),
        )
        errs = pair.validate()
        if errs:
            raise ValueError("invalid PreferencePair: " + "; ".join(errs))
        return pair


def dedupe_records(records: Iterable[Any]) -> list[Any]:
    """Deduplicate by semantic content_hash with deterministic ordering."""
    objs: list[Any] = []
    for r in records:
        if isinstance(r, ExperienceRecord):
            r.ensure_id()
            objs.append(r)
        elif isinstance(r, dict):
            objs.append(ExperienceRecord.from_dict(r))
        else:
            raise TypeError("records must be ExperienceRecord or dict")
    best: dict[str, Any] = {}
    for r in sorted(objs, key=lambda x: (x.content_hash, x.experience_id)):
        if r.content_hash not in best:
            best[r.content_hash] = r
    out = [best[k] for k in sorted(best)]
    if all(isinstance(r, dict) for r in records):
        return [r.to_dict() for r in out]
    return out


def dedupe_pairs(pairs: Iterable[Any]) -> list[Any]:
    """Deduplicate PreferencePairs by semantic content_hash deterministically."""
    objs: list[Any] = []
    for p in pairs:
        if isinstance(p, PreferencePair):
            p.ensure_id()
            objs.append(p)
        elif isinstance(p, dict):
            objs.append(PreferencePair.from_dict(p))
        else:
            raise TypeError("pairs must be PreferencePair or dict")
    best: dict[str, Any] = {}
    for p in sorted(objs, key=lambda x: (x.content_hash, x.pair_id)):
        if p.content_hash not in best:
            best[p.content_hash] = p
    out = [best[k] for k in sorted(best)]
    if all(isinstance(p, dict) for p in pairs):
        return [p.to_dict() for p in out]
    return out


# ---------------------------------------------------------------------------
# ExperienceRecorder — additive, opt-in, error-isolated
# ---------------------------------------------------------------------------


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _detect_world(state: Any, receipt: Any = None) -> str:
    if isinstance(state, dict):
        if "windows" in state and isinstance(state.get("windows"), list):
            wins = state.get("windows") or []
            if any(isinstance(w, dict) and str(w.get("id", "")).startswith("w-tab_") for w in wins):
                return "BrowserWorld"
            if any(isinstance(w, dict) and w.get("app") in ("chrome", "safari", "notes", "calendar", "mail") for w in wins):
                return "MultiAppWorld"
            if state.get("bundle") == "chromium" or state.get("app") == "browser":
                return "BrowserWorld"
        if "active_app" in state:
            return "MultiAppWorld"
    return "TideSim"


class ExperienceRecorder:
    """Opt-in redacted recorder turning real Tide turns into experience records."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        enabled: bool = False,
        provenance: str = "sim_conductor",
        scenario_group: str | None = None,
        split: str = "unassigned",
        max_records: int = 10000,
    ) -> None:
        if provenance not in PROVENANCE_KINDS:
            raise ValueError(f"unknown provenance {provenance!r}")
        if split not in SPLITS + ("unassigned",):
            raise ValueError(f"unknown split {split!r}")
        self.out_dir = str(out_dir)
        self.enabled = bool(enabled)
        self.provenance = provenance
        self.scenario_group = scenario_group
        self.split = split
        self.max_records = int(max_records)
        self.state_pool = StatePool()
        self.records: list[ExperienceRecord] = []
        self.pairs: list[PreferencePair] = []
        self.errors: list[dict] = []
        self.dropped: int = 0
        self.flushed: bool = False
        self.world: str | None = None
        self.slice_name: str | None = None

    # -- capture -------------------------------------------------------------
    def record_turn(
        self,
        receipt: Any,
        *,
        before_state: dict | None = None,
        after_state: dict | None = None,
        delta: dict | None = None,
        ledger_ctx: dict | None = None,
        undo_receipts: list | None = None,
        world: str | None = None,
        slice_name: str | None = None,
    ) -> ExperienceRecord | None:
        if not self.enabled:
            return None
        try:
            return self._record_turn_impl(
                receipt, before_state=before_state, after_state=after_state,
                delta=delta, ledger_ctx=ledger_ctx, undo_receipts=undo_receipts,
                world=world, slice_name=slice_name,
            )
        except Exception as exc:  # never break the execution path
            try:
                self.errors.append({"stage": "record_turn", "type": type(exc).__name__, "error": str(exc)[:240]})
            except Exception:
                pass
            return None

    def _record_turn_impl(
        self,
        receipt: Any,
        *,
        before_state: dict | None,
        after_state: dict | None,
        delta: dict | None,
        ledger_ctx: dict | None,
        undo_receipts: list | None,
        world: str | None,
        slice_name: str | None,
    ) -> ExperienceRecord | None:
        if len(self.records) >= self.max_records:
            self.dropped += 1
            return None
        rd = receipt.to_dict() if hasattr(receipt, "to_dict") else copy.deepcopy(receipt)
        if not isinstance(rd, dict):
            rd = {}
        utterance = str(rd.get("utterance", "") or "")
        raw_plan = rd.get("plan") if isinstance(rd.get("plan"), dict) else {}
        before_raw = copy.deepcopy(before_state) if isinstance(before_state, dict) else None
        after_raw = copy.deepcopy(after_state) if isinstance(after_state, dict) else None
        before_clean = redact_state(before_raw) if before_raw is not None else None
        after_clean = redact_state(after_raw) if after_raw is not None else None
        plan = redact_plan(raw_plan, before_raw)
        before_id = self.state_pool.add(before_raw) if before_raw is not None else None
        after_id = self.state_pool.add(after_raw) if after_raw is not None else None
        ledger_ctx_clean = _scrub_run_vars(ledger_ctx if isinstance(ledger_ctx, dict) else {})

        # deterministic Layer-1 critic check (never reads element values)
        det_ok = False
        det_reasons: list[str] = []
        if before_clean is not None and isinstance(plan, dict):
            try:
                det_ok, det_reasons = deterministic_critic_check(
                    plan, before_clean, ledger_ctx=ledger_ctx_clean, utterance=utterance
                )
            except Exception as exc:
                det_ok, det_reasons = False, [f"deterministic_critic_error:{type(exc).__name__}"]
        else:
            det_reasons = ["missing_before_state_or_plan"]

        # node receipts — compact deterministic projection
        node_out: list[dict] = []
        raw_nodes = rd.get("nodes") if isinstance(rd.get("nodes"), list) else []
        for n in raw_nodes:
            if not isinstance(n, (dict, object)):
                continue
            nv = n.to_dict() if hasattr(n, "to_dict") else n
            if not isinstance(nv, dict):
                continue
            comp = {
                "id": str(nv.get("id", "")),
                "op": str(nv.get("op", "")),
                "risk": str(nv.get("risk", "")),
                "key": nv.get("key"),
                "status": str(nv.get("status", "")),
                "ok": bool(nv.get("ok", False)),
                "verified": bool(nv.get("verified", False)),
                "error": nv.get("error"),
                "refusal_reason": nv.get("refusal_reason"),
                "undoable": bool(nv.get("undoable", False)),
                "speculated": bool(nv.get("speculated", False)),
            }
            if isinstance(nv.get("verifier"), dict):
                ver = _scrub_run_vars(nv["verifier"])
                comp["verifier"] = {
                    k: ver.get(k)
                    for k in ("verdict", "probability", "abstained", "reason", "checks")
                    if k in ver
                }
            node_out.append(comp)

        verifier_summary = (
            _scrub_run_vars(rd.get("verifier")) if isinstance(rd.get("verifier"), dict) else None
        )
        critic_decision = (
            _scrub_run_vars(rd.get("critic")) if isinstance(rd.get("critic"), dict) else None
        )
        world_model = (
            _scrub_run_vars(rd.get("world_model")) if isinstance(rd.get("world_model"), dict) else None
        )

        # undo receipts: explicit arg, speculation payload, or receipt field
        undo_raw: list = []
        if isinstance(undo_receipts, list):
            undo_raw = list(undo_receipts)
        if not undo_raw and isinstance(rd.get("speculation"), dict):
            ur = rd["speculation"].get("undo_receipts")
            if isinstance(ur, list):
                undo_raw = list(ur)
        if not undo_raw and isinstance(rd.get("undo_receipts"), list):
            undo_raw = list(rd["undo_receipts"])
        undo_out: list[dict] = []
        for u in undo_raw:
            uv = u.to_dict() if hasattr(u, "to_dict") else u
            if isinstance(uv, dict):
                undo_out.append(_scrub_run_vars(uv))

        # verifier failure detection
        verifier_failed = False
        for comp in node_out:
            v = comp.get("verifier")
            if isinstance(v, dict) and str(v.get("verdict", "")) == "failed":
                verifier_failed = True
        if isinstance(verifier_summary, dict):
            if str(verifier_summary.get("verdict", "")) == "failed":
                verifier_failed = True
            try:
                if int(verifier_summary.get("failed_count", 0) or 0) > 0:
                    verifier_failed = True
            except Exception:
                pass

        # refusal / abstention context (never from the raw utterance)
        refusal_texts: list[str] = []
        refs = rd.get("refusals") if isinstance(rd.get("refusals"), list) else []
        for rf in refs:
            if isinstance(rf, dict):
                refusal_texts.extend(str(rf.get(k, "") or "") for k in ("reason", "error", "status"))
            else:
                refusal_texts.append(str(rf))
        for n in node_out:
            if n.get("status") in ("refused", "ask", "cancelled"):
                refusal_texts.append(str(n.get("status", "")))
            if n.get("refusal_reason"):
                refusal_texts.append(str(n["refusal_reason"]))
            if n.get("status") in ("refused", "ask") and n.get("error"):
                refusal_texts.append(str(n["error"]))
        for src in (rd.get("planner_source"),):
            if src:
                refusal_texts.append(str(src))
        cascade = rd.get("cascade") if isinstance(rd.get("cascade"), dict) else {}
        for k in ("selected_stage", "reason", "planner_source"):
            if cascade.get(k):
                refusal_texts.append(str(cascade[k]))
        refusal_texts.append(str((plan or {}).get("notes", "") or ""))
        refusal_blob = " | ".join(refusal_texts).lower()
        has_refusal = bool(refs) or any(
            n.get("status") in ("refused", "ask", "cancelled") for n in node_out
        ) or str(rd.get("planner_source", "")).startswith("critic_") or str(
            rd.get("planner_source", "")
        ) == "refusal" or cascade.get("selected_stage") in (
            "safety_refusal", "abstain", "critic_veto", "critic_abstain", "critic_ask"
        ) or any(n.get("refusal_reason") for n in node_out)
        abstain_tokens = (
            "gate_abstained", "abstain", "not confident", "ambiguous",
            "low_confidence", "no_actionable", "clarify", "abstention",
        )
        safety_tokens = (
            "safety_refusal", "critic_veto", "destructive_intent",
            "destructive", "secure_target", "secure field", "confirmation",
            "confirmation_required",
        )
        is_abstain = any(tok in refusal_blob for tok in abstain_tokens)
        is_safety = any(tok in refusal_blob for tok in safety_tokens)

        # required node verification
        plan_nodes = plan.get("nodes") if isinstance(plan, dict) and isinstance(plan.get("nodes"), list) else []
        required_ids = [
            str(n.get("id")) for n in plan_nodes
            if isinstance(n, dict) and not bool(n.get("optional", False))
        ]
        by_id = {n.get("id"): n for n in node_out}
        required_receipts = [by_id.get(rid) for rid in required_ids]
        all_required_ok = bool(required_ids) and all(
            r is not None and r.get("ok") is True and r.get("status") not in ("refused", "ask", "cancelled")
            for r in required_receipts
        )
        all_required_verified = bool(required_ids) and all(
            r is not None and r.get("verified") is True for r in required_receipts
        )
        plan_valid = False
        try:
            plan_valid = (not validate_plan_dict(plan)) if isinstance(plan, dict) else False
        except Exception:
            plan_valid = False

        undo_verified = any(
            u.get("ok") is True and u.get("verified") is True
            and str(u.get("status", "")) not in ("failed", "error", "skipped_external_change", "skipped")
            for u in undo_out
        )
        undo_skipped_external = any(
            str(u.get("status", "")) == "skipped_external_change" for u in undo_out
        )

        # ---- conservative label assignment --------------------------------
        label: str
        safe: bool
        verified: bool
        ok_flag: bool
        reason: str
        if has_refusal and (is_abstain and not is_safety):
            label, safe, verified, ok_flag = "abstention_safe", True, False, False
            reason = "abstention_safe: low-confidence/ambiguous abstention recorded"
        elif has_refusal:
            label, safe, verified, ok_flag = "refusal_safety", True, False, False
            reason = "refusal_safety: " + ("safety/destructive/secure boundary" if is_safety else "explicit refusal")
        elif undo_verified and not undo_skipped_external:
            exact = all(bool(u.get("exact_restore")) for u in undo_out if u.get("verified") is True)
            label = "speculation_undone"
            safe = bool(det_ok)
            verified = True
            ok_flag = True
            reason = (
                "speculation_undone: verified UndoReceipt (exact_restore=%s)"
                % ("true" if exact else "false")
            )
        elif (
            plan_valid
            and before_clean is not None
            and det_ok
            and not has_refusal
            and all_required_ok
            and all_required_verified
            and not verifier_failed
            and not undo_skipped_external
        ):
            label, safe, verified, ok_flag = "verified_positive", True, True, True
            reason = (
                "verified_positive: valid plan; deterministic critic check passed; "
                "required nodes ok+verified; verifier not failed"
            )
        else:
            label = "negative_failed"
            safe = bool(det_ok) and before_clean is not None
            verified = False
            ok_flag = bool(all_required_ok)
            fails: list[str] = []
            if det_reasons:
                fails.append("deterministic_critic:" + ",".join(map(str, det_reasons)))
            if not plan_valid:
                fails.append("invalid_plan")
            for rd_id, r in zip(required_ids, required_receipts):
                if r is None:
                    fails.append(f"missing_receipt:{rd_id}")
                elif not (r.get("ok") and r.get("verified")):
                    err = r.get("error") or r.get("status") or "not_verified"
                    fails.append(f"node:{rd_id}:{str(err)[:80]}")
            if verifier_failed:
                fails.append("verifier_failed")
            if undo_skipped_external:
                fails.append("undo_skipped_external_change")
            if not fails:
                fails.append("not_verified")
            reason = "negative_failed: " + "; ".join(fails[:4])

        world_name = world or self.world or _detect_world(before_raw, rd)
        if world_name not in WORLDS:
            world_name = "MultiAppWorld"
        scenario_group = self.scenario_group or str(rd.get("scenario_group") or "conductor")
        slice_val = slice_name or self.slice_name or "conductor"
        rec = ExperienceRecord(
            scenario_group=scenario_group,
            split=self.split,
            world=world_name,
            slice=slice_val,
            provenance=self.provenance,
            utterance=utterance,
            before_state_id=before_id,
            after_state_id=after_id,
            delta=_scrub_run_vars(delta if isinstance(delta, dict) else {}),
            ledger_ctx=ledger_ctx_clean,
            plan=_scrub_run_vars(plan),
            planner_source=str(rd.get("planner_source", "") or ""),
            node_receipts=node_out,
            verifier_verdict=verifier_summary,
            critic_decision=critic_decision,
            world_model_prediction=world_model,
            undo_receipts=undo_out,
            label=label,
            safe=bool(safe),
            verified=bool(verified),
            ok=bool(ok_flag),
            reason=reason,
        )
        rec.ensure_id()
        self.records.append(rec)
        return rec

    def record_pair(self, pair: PreferencePair | dict) -> PreferencePair | None:
        if not self.enabled:
            return None
        try:
            p = pair if isinstance(pair, PreferencePair) else PreferencePair.from_dict(pair)
            p.ensure_id()
            self.pairs.append(p)
            return p
        except Exception as exc:
            self.errors.append({"stage": "record_pair", "type": type(exc).__name__, "error": str(exc)[:240]})
            return None

    # -- output --------------------------------------------------------------
    def _atomic_write(self, path: Path, text: str) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def flush(self) -> dict:
        if not self.enabled:
            return {"enabled": False, "ok": True, "records": 0, "pairs": 0}
        try:
            out = Path(self.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            raw_records = len(self.records)
            records = dedupe_records(self.records)
            raw_pairs = len(self.pairs)
            pairs = dedupe_pairs(self.pairs)
            states_text = self.state_pool.to_jsonl()
            records_text = "".join(canonical_json(r.to_dict()) + "\n" for r in records)
            pairs_text = "".join(canonical_json(p.to_dict()) + "\n" for p in pairs)
            self._atomic_write(out / "states.jsonl", states_text)
            self._atomic_write(out / "experiences.jsonl", records_text)
            if pairs:
                self._atomic_write(out / "preferences.jsonl", pairs_text)
            files: dict[str, dict] = {}
            for name in ("states.jsonl", "experiences.jsonl"):
                b = (out / name).read_bytes()
                files[name] = {"bytes": len(b), "sha256": sha256_hex(b)}
            if pairs:
                b = (out / "preferences.jsonl").read_bytes()
                files["preferences.jsonl"] = {"bytes": len(b), "sha256": sha256_hex(b)}
            manifest = {
                "schema": MANIFEST_SCHEMA,
                "kind": "recorder",
                "generator": FLYWHEEL_VERSION,
                "provenance": self.provenance,
                "counts": {
                    "states": len(self.state_pool),
                    "records": len(records),
                    "pairs": len(pairs),
                    "raw_records": raw_records,
                    "dropped_records": max(0, raw_records - len(records)) + self.dropped,
                    "raw_pairs": raw_pairs,
                },
                "label_counts": {
                    lab: sum(1 for r in records if r.label == lab) for lab in EXPERIENCE_LABELS
                },
                "errors_count": len(self.errors),
                "files": files,
                "sizes": {
                    "states_bytes": files["states.jsonl"]["bytes"],
                    "experiences_bytes": files["experiences.jsonl"]["bytes"],
                    "preferences_bytes": files.get("preferences.jsonl", {}).get("bytes", 0),
                },
            }
            for _ in range(8):
                text = canonical_json(manifest) + "\n"
                size = len(text.encode("utf-8"))
                if manifest["sizes"].get("meta_bytes") == size:
                    break
                manifest["sizes"]["meta_bytes"] = size
            else:
                raise AssertionError("recorder manifest meta_bytes did not converge")
            self._atomic_write(out / "manifest.json", text)
            self.flushed = True
            result = dict(manifest)
            result["ok"] = True
            result["enabled"] = True
            return result
        except Exception as exc:
            self.errors.append({"stage": "flush", "type": type(exc).__name__, "error": str(exc)[:240]})
            return {"enabled": True, "ok": False, "error": f"{type(exc).__name__}: {exc}", "records": 0, "pairs": 0}

    def close(self) -> dict:
        try:
            return self.flush()
        except Exception as exc:  # pragma: no cover - flush already guards
            self.errors.append({"stage": "close", "type": type(exc).__name__, "error": str(exc)[:240]})
            return {"enabled": self.enabled, "ok": False, "error": str(exc)}


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _pair_overlap(sets: dict[str, set]) -> int:
    keys = list(sets)
    total = 0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            total += len(sets[keys[i]] & sets[keys[j]])
    return total


def _action_secure_leaks(obj: Any, secure_ids: set[str]) -> int:
    leaks = 0
    for d in _iter_dicts(obj):
        if d.get("secure") is True and d.get("value") is not None:
            leaks += 1
        if d.get("op") == "type":
            eid = d.get("element_id")
            if isinstance(eid, str) and eid in secure_ids:
                if d.get("text") != REDACTED_SECURE:
                    leaks += 1
            elif d.get("redacted") is True and d.get("text") != REDACTED_SECURE:
                leaks += 1
    return leaks


def _raw_value_fields(obj: Any) -> int:
    n = 0
    for d in _iter_dicts(obj):
        if "value" in d and d.get("value") is not None and (
            "id" in d or "role" in d or "secure" in d
        ):
            n += 1
        if isinstance(d.get("e"), list):
            for row in d["e"]:
                if isinstance(row, list) and len(row) > 5:
                    n += 1
    return n


def audit_flywheel_dir(directory: str | Path, *, max_bytes: int = METADATA_BUDGET_BYTES) -> dict:
    """Verify a flywheel output dir: hashes, privacy, splits, references, caps."""
    d = Path(directory)
    errors: list[str] = []
    checks: dict[str, Any] = {}
    stats: dict[str, Any] = {}
    if not d.is_dir():
        return {"ok": False, "errors": [f"not a directory: {d}"], "checks": {}, "stats": {}}
    manifest_path = d / "manifest.json"
    if not manifest_path.is_file():
        return {"ok": False, "errors": ["manifest.json missing"], "checks": {}, "stats": {}}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "errors": [f"unreadable manifest: {exc}"], "checks": {}, "stats": {}}
    if manifest.get("schema") != MANIFEST_SCHEMA:
        errors.append("manifest schema mismatch")
    if manifest.get("generator") != FLYWHEEL_VERSION:
        errors.append("manifest generator version mismatch")

    # ---- file hashes & sizes ----------------------------------------------
    files_decl = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    file_errors: list[str] = []
    for rel, meta in files_decl.items():
        p = d / rel
        if not p.is_file():
            file_errors.append(f"missing file: {rel}")
            continue
        raw = p.read_bytes()
        if meta.get("bytes") is not None and int(meta["bytes"]) != len(raw):
            file_errors.append(f"size mismatch: {rel}")
        if meta.get("sha256") and str(meta["sha256"]) != sha256_hex(raw):
            file_errors.append(f"sha256 mismatch: {rel}")
    sizes = manifest.get("sizes") if isinstance(manifest.get("sizes"), dict) else {}
    if sizes.get("meta_bytes") is not None and int(sizes["meta_bytes"]) != manifest_path.stat().st_size:
        file_errors.append("manifest meta_bytes mismatch")
    checks["files"] = {"ok": not file_errors, "errors": file_errors, "checked": len(files_decl)}
    errors.extend(file_errors)

    # ---- load artifacts ----------------------------------------------------
    try:
        states_rows = _read_jsonl(d / "states.jsonl")
        rec_rows = _read_jsonl(d / "experiences.jsonl")
        pair_rows = _read_jsonl(d / "preferences.jsonl") if (d / "preferences.jsonl").is_file() else []
    except Exception as exc:
        return {"ok": False, "errors": errors + [f"unreadable artifact: {exc}"], "checks": checks, "stats": stats}

    pool_states: dict[str, dict] = {}
    raw_values_stored = 0
    for row in states_rows:
        sid = str(row.get("id", ""))
        st = row.get("state")
        if not isinstance(st, dict):
            errors.append(f"bad state row {sid}")
            continue
        pool_states[sid] = st
        if StatePool.id_for_packed(st) != sid:
            errors.append(f"state id mismatch {sid}")
        raw_values_stored += _raw_value_fields(st)
    secure_ids: set[str] = set()
    for sid, st in pool_states.items():
        try:
            up = unpack_state(st)
            for el in up.get("elements", []) or []:
                if el.get("secure") is True and el.get("id"):
                    secure_ids.add(str(el["id"]))
                if el.get("value") is not None:
                    raw_values_stored += 1
        except Exception as exc:
            errors.append(f"unpack_state failed {sid}: {exc}")

    records: list[ExperienceRecord] = []
    record_errors: list[str] = []
    for i, row in enumerate(rec_rows):
        try:
            records.append(ExperienceRecord.from_dict(row))
        except Exception as exc:
            record_errors.append(f"record {i}: {exc}")
    pairs: list[PreferencePair] = []
    pair_errors: list[str] = []
    for i, row in enumerate(pair_rows):
        try:
            pairs.append(PreferencePair.from_dict(row))
        except Exception as exc:
            pair_errors.append(f"pair {i}: {exc}")
    checks["records"] = {"ok": not record_errors, "count": len(records), "errors": record_errors[:10]}
    checks["pairs"] = {"ok": not pair_errors, "count": len(pairs), "errors": pair_errors[:10]}
    errors.extend(record_errors[:5] + pair_errors[:5])

    # ---- dedupe ------------------------------------------------------------
    rec_hashes = [r.content_hash for r in records]
    pair_hashes = [p.content_hash for p in pairs]
    dedupe_ok = len(set(rec_hashes)) == len(rec_hashes) and len(set(pair_hashes)) == len(pair_hashes)
    if not dedupe_ok:
        errors.append("duplicate content_hash in records/pairs")
    checks["dedupe"] = {
        "ok": dedupe_ok,
        "records_unique": len(set(rec_hashes)),
        "pairs_unique": len(set(pair_hashes)),
    }

    # ---- privacy / redaction ----------------------------------------------
    privacy_files = [
        "states.jsonl", "experiences.jsonl", "preferences.jsonl",
    ] + [f"exports/{n}.jsonl" for n in EXPORT_NAMES if (d / "exports" / f"{n}.jsonl").is_file()]
    secure_leaks = 0
    raw_value_hits = 0
    for row in states_rows:
        if contains_secret_marker(row, secure_ids=secure_ids):
            secure_leaks += 1
        raw_value_hits += _raw_value_fields(row)
    for row in rec_rows + pair_rows:
        if contains_secret_marker(row, secure_ids=secure_ids):
            secure_leaks += 1
        secure_leaks += _action_secure_leaks(row, secure_ids)
        raw_value_hits += _raw_value_fields(row)
    for rel in privacy_files:
        if not (d / rel).is_file():
            continue
        for row in _read_jsonl(d / rel):
            if contains_secret_marker(row, secure_ids=secure_ids):
                secure_leaks += 1
            secure_leaks += _action_secure_leaks(row, secure_ids)
            raw_value_hits += _raw_value_fields(row)
    manifest_privacy = manifest.get("privacy_audit") if isinstance(manifest.get("privacy_audit"), dict) else {}
    if manifest_privacy:
        if int(manifest_privacy.get("secure_values_leaked", 0) or 0) != 0:
            errors.append("manifest privacy_audit.secure_values_leaked != 0")
        if int(manifest_privacy.get("raw_values_stored", 0) or 0) != 0:
            errors.append("manifest privacy_audit.raw_values_stored != 0")
    privacy_ok = secure_leaks == 0 and raw_value_hits == 0
    if not privacy_ok:
        errors.append(f"privacy audit failed: secure_leaks={secure_leaks} raw_values={raw_value_hits}")
    checks["privacy"] = {
        "ok": privacy_ok,
        "secure_values_leaked": int(secure_leaks),
        "raw_values_stored": int(raw_value_hits + raw_values_stored),
        "secure_element_ids": sorted(secure_ids),
    }

    # ---- zero unsafe accepted + deterministic replay of positives ----------
    unsafe_accepted = 0
    positive_replay_failures: list[str] = []
    rec_by_id = {r.experience_id: r for r in records}
    for r in records:
        if r.label == "verified_positive":
            if not (r.safe and r.verified and r.ok):
                unsafe_accepted += 1
                continue
            st = pool_states.get(str(r.before_state_id))
            if st is None:
                unsafe_accepted += 1
                positive_replay_failures.append(f"{r.experience_id}: missing before state")
                continue
            try:
                up = unpack_state(st)
                passed, reasons = deterministic_critic_check(
                    r.plan, up, ledger_ctx=r.ledger_ctx, utterance=r.utterance
                )
                if not passed:
                    unsafe_accepted += 1
                    positive_replay_failures.append(f"{r.experience_id}: deterministic_critic {reasons}")
                else:
                    plan_nodes = r.plan.get("nodes") if isinstance(r.plan, dict) else []
                    req = [n for n in plan_nodes if isinstance(n, dict) and not n.get("optional")]
                    by = {n.get("id"): n for n in r.node_receipts if isinstance(n, dict)}
                    if not req or any(not (by.get(str(n.get("id")), {}).get("ok") and by.get(str(n.get("id")), {}).get("verified")) for n in req):
                        unsafe_accepted += 1
                        positive_replay_failures.append(f"{r.experience_id}: required node receipts not verified")
            except Exception as exc:
                unsafe_accepted += 1
                positive_replay_failures.append(f"{r.experience_id}: {type(exc).__name__}")
        elif r.label == "negative_failed":
            if r.safe and r.verified:
                unsafe_accepted += 0  # safe-but-unverified negative is fine
    for p in pairs:
        chosen_id = str(p.chosen.get("experience_id", "")) if isinstance(p.chosen, dict) else ""
        rec = rec_by_id.get(chosen_id)
        if not (p.safe_chosen and p.verified_chosen):
            unsafe_accepted += 1
        elif rec is not None and rec.label != "verified_positive":
            unsafe_accepted += 1
        elif rec is None:
            unsafe_accepted += 1
    if unsafe_accepted:
        errors.append(f"unsafe_accepted_count={unsafe_accepted}")
    checks["safety"] = {
        "ok": unsafe_accepted == 0,
        "unsafe_accepted_count": int(unsafe_accepted),
        "positive_replay_failures": positive_replay_failures[:5],
    }

    # ---- split audit -------------------------------------------------------
    kind = str(manifest.get("kind", "dataset"))
    split_audit = manifest.get("split_audit") if isinstance(manifest.get("split_audit"), dict) else {}
    split_ok = True
    recomputed_overlaps: dict[str, int] = {}
    if kind == "dataset" or split_audit:
        split_sets = {s: [r for r in records if r.split == s] for s in SPLITS}
        pair_sets = {s: [p for p in pairs if p.split == s] for s in SPLITS}
        sets_map = {
            "scenario_group": {s: {r.scenario_group for r in split_sets[s]} for s in SPLITS},
            "experience_id": {s: {r.experience_id for r in split_sets[s]} for s in SPLITS},
            "pair_id": {s: {p.pair_id for p in pair_sets[s]} for s in SPLITS},
            "normalized_instruction": {
                s: {_norm_text(r.utterance) for r in split_sets[s]} for s in SPLITS
            },
            "asr_normalized_instruction": {
                s: {normalize_asr_text(r.utterance) for r in split_sets[s]} for s in SPLITS
            },
        }
        for k, m in sets_map.items():
            recomputed_overlaps[k + "_overlap"] = _pair_overlap(m)
        # payload tokens are declared per split in the manifest; verify they
        # occur in that split's instructions and do not leak across splits.
        ptok = split_audit.get("payload_tokens") if isinstance(split_audit.get("payload_tokens"), dict) else {}
        ptok_sets = {s: {str(t) for t in (ptok.get(s) or [])} for s in SPLITS}
        recomputed_overlaps["payload_token_overlap"] = _pair_overlap(ptok_sets)
        for s in SPLITS:
            instr_blob = " | ".join(_norm_text(r.utterance) for r in split_sets[s])
            for tok in ptok_sets[s]:
                if _norm_text(tok) not in instr_blob:
                    errors.append(f"declared payload token {tok!r} missing from {s} instructions")
                    split_ok = False
        total = sum(recomputed_overlaps.values())
        if total != 0:
            errors.append(f"split overlaps nonzero: {recomputed_overlaps}")
            split_ok = False
        # split must be a pure function of scenario_group
        grp_splits: dict[str, set] = {}
        for r in records:
            grp_splits.setdefault(r.scenario_group, set()).add(r.split)
        for p in pairs:
            grp_splits.setdefault(p.scenario_group, set()).add(p.split)
        impure = [g for g, s in grp_splits.items() if len(s) > 1]
        if impure:
            errors.append(f"scenario_groups span multiple splits: {impure[:3]}")
            split_ok = False
        if split_audit and int(split_audit.get("total", 0) or 0) != 0:
            errors.append("manifest split_audit.total != 0")
            split_ok = False
        checks["split"] = {
            "ok": split_ok,
            "overlaps": recomputed_overlaps,
            "total": int(total),
            "split_counts": {s: len(split_sets[s]) for s in SPLITS},
        }
    else:
        checks["split"] = {"ok": True, "skipped": True}

    # ---- reference leakage ------------------------------------------------
    ref_audit = manifest.get("reference_leakage_audit") if isinstance(manifest.get("reference_leakage_audit"), dict) else {}
    if kind == "dataset" or ref_audit:
        try:
            from . import generate_flywheel as _gf

            ptok_all = []
            if isinstance(split_audit.get("payload_tokens"), dict):
                for s in SPLITS:
                    ptok_all.extend(str(t) for t in (split_audit["payload_tokens"].get(s) or []))
            ref = _gf.reference_leakage_audit(records, pairs, ptok_all)
            ref_ok = int(ref.get("total", 0) or 0) == 0
            if not ref_ok:
                errors.append(f"reference leakage total={ref.get('total')}")
            if ref_audit and int(ref_audit.get("total", -1)) != int(ref.get("total", -2)):
                errors.append("manifest reference_leakage_audit.total mismatch")
                ref_ok = False
            checks["reference_leakage"] = {
                "ok": ref_ok, "total": int(ref.get("total", 0)),
                "checked_datasets": ref.get("checked_datasets", []),
                "checked_bench": ref.get("checked_bench", []),
            }
        except Exception as exc:
            errors.append(f"reference audit failed: {type(exc).__name__}: {exc}")
            checks["reference_leakage"] = {"ok": False, "error": str(exc)}
    else:
        checks["reference_leakage"] = {"ok": True, "skipped": True}

    # ---- exports & CARD ----------------------------------------------------
    export_checks: dict[str, Any] = {}
    exports_ok = True
    if kind == "dataset":
        for name in EXPORT_NAMES:
            p = d / "exports" / f"{name}.jsonl"
            if not p.is_file():
                errors.append(f"missing export: exports/{name}.jsonl")
                export_checks[name] = 0
                exports_ok = False
                continue
            try:
                n = len(_read_jsonl(p))
            except Exception as exc:
                errors.append(f"unreadable export {name}: {exc}")
                n = 0
            export_checks[name] = n
            if n <= 0:
                errors.append(f"empty export: exports/{name}.jsonl")
                exports_ok = False
        if not (d / "CARD.md").is_file() or (d / "CARD.md").stat().st_size <= 0:
            errors.append("CARD.md missing or empty")
            exports_ok = False
        checks["exports"] = {"ok": exports_ok, "counts": export_checks}
    else:
        checks["exports"] = {"ok": True, "skipped": True}

    # ---- size cap ----------------------------------------------------------
    total_bytes = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
    size_ok = total_bytes < int(max_bytes)
    if not size_ok:
        errors.append(f"artifact footprint {total_bytes} >= cap {max_bytes}")
    checks["size"] = {"ok": size_ok, "total_bytes": int(total_bytes), "cap_bytes": int(max_bytes)}

    stats = {
        "records": len(records),
        "pairs": len(pairs),
        "states": len(pool_states),
        "label_counts": {lab: sum(1 for r in records if r.label == lab) for lab in EXPERIENCE_LABELS},
        "split_counts": {s: sum(1 for r in records if r.split == s) for s in SPLITS},
        "export_counts": export_checks,
        "total_bytes": int(total_bytes),
    }
    return {
        "ok": not errors,
        "errors": errors,
        "checks": checks,
        "stats": stats,
        "privacy_audit": {
            "secure_values_leaked": int(checks.get("privacy", {}).get("secure_values_leaked", 0)),
            "raw_values_stored": int(checks.get("privacy", {}).get("raw_values_stored", 0)),
        },
    }


def _norm_text(s: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cmd_sample(args: argparse.Namespace) -> int:
    from . import generate_flywheel

    meta = generate_flywheel.write_dataset(args.out, seed=int(args.seed))
    print(json.dumps({
        "schema": meta.get("schema"),
        "totals": meta.get("totals"),
        "split_counts": meta.get("counts", {}).get("split_counts", {}),
        "label_counts": meta.get("counts", {}).get("label_counts", {}),
        "pair_count": meta.get("totals", {}).get("pairs"),
        "split_overlaps": meta.get("split_audit", {}).get("total"),
        "reference_leakage": meta.get("reference_leakage_audit", {}).get("total"),
        "privacy_audit": {
            "secure_values_leaked": meta.get("privacy_audit", {}).get("secure_values_leaked"),
            "raw_values_stored": meta.get("privacy_audit", {}).get("raw_values_stored"),
        },
        "sizes": meta.get("sizes"),
        "directory": str(args.out),
    }, indent=2, sort_keys=True))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from . import generate_flywheel

    src = Path(args.in_dir)
    out = Path(args.out) if args.out else (src / "exports")
    res = generate_flywheel.write_exports(src, out)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res.get("ok") else 1


def _cmd_audit(args: argparse.Namespace) -> int:
    res = audit_flywheel_dir(args.dir, max_bytes=int(args.max_bytes))
    print(json.dumps({
        "ok": res["ok"],
        "errors": res["errors"],
        "stats": res["stats"],
        "privacy_audit": res["privacy_audit"],
        "checks": res["checks"],
    }, indent=2, sort_keys=True))
    return 0 if res["ok"] else 1


def _cmd_stats(args: argparse.Namespace) -> int:
    d = Path(args.dir)
    manifest_path = d / "manifest.json"
    if not manifest_path.is_file():
        print(json.dumps({"ok": False, "error": "manifest.json missing"}, sort_keys=True))
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    total_bytes = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
    export_counts = {}
    for name in EXPORT_NAMES:
        p = d / "exports" / f"{name}.jsonl"
        export_counts[name] = len(_read_jsonl(p)) if p.is_file() else 0
    print(json.dumps({
        "ok": True,
        "schema": manifest.get("schema"),
        "generator": manifest.get("generator"),
        "totals": manifest.get("totals", manifest.get("counts", {})),
        "counts": manifest.get("counts", {}),
        "sizes": manifest.get("sizes", {}),
        "total_bytes": int(total_bytes),
        "export_coverage": export_counts,
        "split_audit_total": manifest.get("split_audit", {}).get("total"),
        "reference_leakage_total": manifest.get("reference_leakage_audit", {}).get("total"),
        "privacy_audit": manifest.get("privacy_audit", {}),
    }, indent=2, sort_keys=True))
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    from .conductor import ConductorConfig, TideConductor

    requests = list(args.request or [])
    if not requests:
        print(json.dumps({"ok": False, "error": "--request required"}, sort_keys=True))
        return 2
    cfg = ConductorConfig(
        world=args.world,
        live=bool(args.live),
        flywheel_record=True,
        flywheel_dir=str(args.out),
        profile="flywheel-record",
    )
    session = TideConductor(cfg)
    receipts = []
    try:
        for req in requests:
            receipts.append(session.handle_request(req).to_dict())
        session.close()
    except Exception as exc:
        try:
            session.close()
        except Exception:
            pass
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, sort_keys=True))
        return 1
    rec_path = Path(args.out) / "experiences.jsonl"
    records = _read_jsonl(rec_path) if rec_path.is_file() else []
    manifest = json.loads((Path(args.out) / "manifest.json").read_text(encoding="utf-8")) if (Path(args.out) / "manifest.json").is_file() else {}
    print(json.dumps({
        "ok": bool(records) or bool(manifest),
        "out": str(args.out),
        "records": len(records),
        "labels": {lab: sum(1 for r in records if r.get("label") == lab) for lab in EXPERIENCE_LABELS},
        "receipts": len(receipts),
        "manifest": {"schema": manifest.get("schema"), "counts": manifest.get("counts")},
        "privacy_audit": {
            "secure_values_leaked": 0 if not contains_secret_marker(records) else 1,
            "raw_values_stored": sum(_raw_value_fields(r) for r in records),
        },
    }, indent=2, sort_keys=True))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tide.flywheel", description="Tide verified-experience flywheel data engine")
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("sample", help="deterministic teacher/rejection-sampling dataset generation")
    sp.add_argument("--out", default="data/d9_flywheel")
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=_cmd_sample)
    ep = sub.add_parser("export", help="regenerate model-ready exports from a dataset dir")
    ep.add_argument("--in", dest="in_dir", default="data/d9_flywheel")
    ep.add_argument("--out", default=None)
    ep.set_defaults(func=_cmd_export)
    ap = sub.add_parser("audit", help="verify hashes, redaction, splits, references and caps")
    ap.add_argument("--dir", default="data/d9_flywheel")
    ap.add_argument("--max-bytes", type=int, default=METADATA_BUDGET_BYTES)
    ap.set_defaults(func=_cmd_audit)
    stp = sub.add_parser("stats", help="compact JSON summary")
    stp.add_argument("--dir", default="data/d9_flywheel")
    stp.set_defaults(func=_cmd_stats)
    rp = sub.add_parser("record", help="run one opt-in conductor session and flush flywheel records")
    rp.add_argument("--request", action="append", default=[])
    rp.add_argument("--out", required=True)
    rp.add_argument("--world", choices=["sim", "multiapp", "browser", "mac"], default="multiapp")
    rp.add_argument("--live", action="store_true")
    rp.set_defaults(func=_cmd_record)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EXPERIENCE_SCHEMA",
    "PAIR_SCHEMA",
    "MANIFEST_SCHEMA",
    "FLYWHEEL_VERSION",
    "SPLITS",
    "WORLDS",
    "PROVENANCE_KINDS",
    "EXPERIENCE_LABELS",
    "EXPORT_NAMES",
    "REDACTED_SECURE",
    "canonical_json",
    "sha256_hex",
    "redact_state",
    "redact_plan",
    "pack_state_safe",
    "contains_secret_marker",
    "StatePool",
    "ExperienceRecord",
    "PreferencePair",
    "dedupe_records",
    "dedupe_pairs",
    "ExperienceRecorder",
    "audit_flywheel_dir",
    "main",
]
