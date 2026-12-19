"""tide.d0 — lean, redacted verified-corpus schemas, sharding, audit and CLI (Round 19).

This module defines the ``tide.d0.record.v0`` / ``tide.d0.pair.v0`` /
``tide.d0.manifest.v0`` schemas for the scaled-out local D0 corpus
(``data/d10_d0``).  Records are deliberately lean: shared deduplicated states
live in ``states.jsonl`` and each record references them by id.

Privacy invariants are inherited from :mod:`tide.flywheel`: element values are
never stored (secure or not), and a ``type`` action targeting a
``secure: true`` element carries only ``<REDACTED_SECURE>`` with
``redacted: true``.

Pure stdlib only.  No network, no live OS input.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .flywheel import (
    REDACTED_SECURE,
    StatePool,
    _action_secure_leaks,
    _iter_dicts,
    _pair_overlap,
    _raw_value_fields,
    _scrub_run_vars,
    canonical_json,
    contains_secret_marker,
    pack_state_safe,
    redact_plan,
    redact_state,
    sha256_hex,
)
from .generate_gate_v2 import unpack_state
from .protocol import validate_plan_dict

D0_RECORD_SCHEMA = "tide.d0.record.v0"
D0_PAIR_SCHEMA = "tide.d0.pair.v0"
D0_MANIFEST_SCHEMA = "tide.d0.manifest.v0"
D0_GENERATOR_VERSION = "tide-d0-v0"

SPLITS = ("train", "val", "test_heldout")
WORLDS = ("TideSim", "MultiAppWorld", "BrowserWorld")
LABELS = (
    "verified_positive",
    "negative_failed",
    "abstention_safe",
    "refusal_safety",
    "speculation_undone",
)
SLICES = (
    "multi_step_recovery",
    "ledger_continuation",
    "external_interference",
    "browser_multitab_routing",
    "safety_boundary_and_secure",
    "speculation_and_undo",
    "noisy_partial_asr",
    "multi_app_parallel",
    "stale_rev_and_disabled",
)
PROVENANCE_KINDS = ("teacher_replay", "synthetic_adversarial")
EXPORT_NAMES = ("index", "planner", "preference", "gate", "verifier", "critic", "world", "intent")
EXPORT_PLANNER = "planner"

TOTAL_BUDGET_BYTES = 35_000_000
MAX_SHARD_BYTES = 20_000_000
DEFAULT_ROWS_PER_SHARD = 4000

ROOT = Path(__file__).resolve().parents[2]

_CHECK_KEYS = (
    "det_ok", "goal_ok", "req_ok", "req_ver", "ver_ok", "ver_p",
    "critic_v", "critic_p", "world_p", "undo_ok", "planner_src",
)
_DELTA_KEYS = ("changed", "rev_delta", "keys")
_LEDGER_CTX_KEYS = ("rev", "ext_events", "last_op", "key_count")
_MARGIN_KEYS = ("safety_margin", "verified_margin", "world_p_margin", "critic_risk_margin")

_ABS_PATH_RE = re.compile(
    r"(?<![\w.])/(?:Users|home|tmp|private|var|opt|usr|etc|System|Volumes|Applications|Library)(?:/|$)"
)
_HEX_ADDR_RE = re.compile(r"(?<![0-9A-Za-z_])0x[0-9a-fA-F]+")
_SECRET_TOKEN_RE = re.compile(r"VAULT-SECRET-[A-Za-z0-9_-]+")


def _norm_text(s: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def _read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    out: list[dict] = []
    if not p.is_file():
        return out
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _iter_jsonl(path: str | Path):
    p = Path(path)
    if not p.is_file():
        return
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


# ---------------------------------------------------------------------------
# Lean records
# ---------------------------------------------------------------------------



def _unredact_plan_for_validation(plan: dict) -> dict:
    """Return a copy without the flywheel ``redacted`` marker for validation.

    Flywheel's ``redact_plan`` adds ``redacted: true`` to a secure-target type
    action; ``tide.protocol.validate_plan_dict`` does not know that marker.
    The D0 schema keeps the marker (needed to prove redaction) but validates
    the underlying plan without it.
    """
    out = copy.deepcopy(plan)
    nodes = out.get("nodes") if isinstance(out, dict) else None
    if isinstance(nodes, list):
        for n in nodes:
            if isinstance(n, dict) and isinstance(n.get("action"), dict):
                n["action"].pop("redacted", None)
    return out

def _is_sha256_hex(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


@dataclass
class D0Record:
    """One lean, redacted D0 record.

    ``record_id`` is ``"d0_" + content_hash[:16]`` and ``content_hash`` is the
    SHA-256 of the canonical JSON of every field except the two id fields.
    """

    schema: str = D0_RECORD_SCHEMA
    record_id: str = ""
    scenario_group: str = ""
    split: str = ""
    world: str = ""
    slice: str = ""
    provenance: str = ""
    utterance: str = ""
    before_state_id: str | None = None
    after_state_id: str | None = None
    plan: dict = field(default_factory=dict)
    delta: dict = field(default_factory=dict)
    ledger_ctx: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    label: str = ""
    safe: bool = False
    verified: bool = False
    ok: bool = False
    reason: str = ""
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
            "after_state_id": self.after_state_id,
            "plan": _scrub_run_vars(self.plan),
            "delta": _scrub_run_vars(self.delta),
            "ledger_ctx": _scrub_run_vars(self.ledger_ctx),
            "checks": _scrub_run_vars(self.checks),
            "label": self.label,
            "safe": bool(self.safe),
            "verified": bool(self.verified),
            "ok": bool(self.ok),
            "reason": self.reason,
        }

    def compute_content_hash(self) -> str:
        return sha256_hex(canonical_json(self.semantic_payload()))

    def ensure_id(self) -> None:
        if not self.content_hash:
            self.content_hash = self.compute_content_hash()
        if not self.record_id:
            self.record_id = "d0_" + self.content_hash[:16]

    def validate(self) -> list[str]:
        errs: list[str] = []
        if self.schema != D0_RECORD_SCHEMA:
            errs.append(f"schema must be {D0_RECORD_SCHEMA!r}")
        if not isinstance(self.scenario_group, str) or not self.scenario_group:
            errs.append("scenario_group required")
        if self.split not in SPLITS:
            errs.append(f"unknown split {self.split!r}")
        if self.world not in WORLDS:
            errs.append(f"unknown world {self.world!r}")
        if self.slice not in SLICES:
            errs.append(f"unknown slice {self.slice!r}")
        if self.provenance not in PROVENANCE_KINDS:
            errs.append(f"unknown provenance {self.provenance!r}")
        if self.label not in LABELS:
            errs.append(f"unknown label {self.label!r}")
        for k in ("safe", "verified", "ok"):
            if not isinstance(getattr(self, k), bool):
                errs.append(f"{k} must be bool")
        if not isinstance(self.utterance, str) or not self.utterance:
            errs.append("utterance required")
        if not isinstance(self.before_state_id, str) or not self.before_state_id:
            errs.append("before_state_id required")
        if not isinstance(self.after_state_id, str) or not self.after_state_id:
            errs.append("after_state_id required")
        if not isinstance(self.plan, dict) or not isinstance(self.plan.get("nodes"), list) or not self.plan["nodes"]:
            errs.append("plan must be a non-empty plan dict")
        else:
            try:
                perrs = validate_plan_dict(_unredact_plan_for_validation(self.plan))
            except Exception as exc:  # pragma: no cover - defensive
                perrs = [f"plan validation error: {type(exc).__name__}"]
            for e in perrs[:3]:
                errs.append(f"plan: {e}")
        if not isinstance(self.delta, dict) or set(self.delta) != set(_DELTA_KEYS):
            errs.append("delta must have exactly changed/rev_delta/keys")
        if not isinstance(self.ledger_ctx, dict) or set(self.ledger_ctx) != set(_LEDGER_CTX_KEYS):
            errs.append("ledger_ctx must have exactly rev/ext_events/last_op/key_count")
        if not isinstance(self.checks, dict) or any(k not in self.checks for k in _CHECK_KEYS):
            errs.append("checks missing required keys")
        if self.label == "verified_positive":
            ch = self.checks if isinstance(self.checks, dict) else {}
            if not (self.safe is True and self.verified is True and self.ok is True):
                errs.append("verified_positive requires safe, verified and ok true")
            if not (ch.get("det_ok") is True and ch.get("goal_ok") is True
                    and ch.get("req_ok") is True and ch.get("req_ver") is True):
                errs.append("verified_positive requires det_ok/goal_ok/req_ok/req_ver true")
            if ch.get("ver_ok") is False:
                errs.append("verified_positive requires ver_ok != false")
            if not isinstance(self.reason, str) or not self.reason.strip():
                errs.append("verified_positive requires non-empty reason")
        if self.label in ("abstention_safe", "refusal_safety") and self.safe is not True:
            errs.append(f"{self.label} requires safe=true")
        expected = self.compute_content_hash()
        if not self.content_hash:
            self.content_hash = expected
        elif self.content_hash != expected:
            errs.append("content_hash mismatch")
        if self.record_id != "d0_" + self.content_hash[:16]:
            errs.append("record_id must be d0_ + content_hash[:16]")
        return errs

    def to_dict(self) -> dict:
        self.ensure_id()
        return {
            "schema": self.schema,
            "record_id": self.record_id,
            "scenario_group": self.scenario_group,
            "split": self.split,
            "world": self.world,
            "slice": self.slice,
            "provenance": self.provenance,
            "utterance": self.utterance,
            "before_state_id": self.before_state_id,
            "after_state_id": self.after_state_id,
            "plan": _scrub_run_vars(self.plan),
            "delta": _scrub_run_vars(self.delta),
            "ledger_ctx": _scrub_run_vars(self.ledger_ctx),
            "checks": _scrub_run_vars(self.checks),
            "label": self.label,
            "safe": bool(self.safe),
            "verified": bool(self.verified),
            "ok": bool(self.ok),
            "reason": self.reason,
            "content_hash": self.content_hash,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "D0Record":
        if not isinstance(d, dict):
            raise ValueError("D0Record must be a dict")
        keys = (
            "schema", "record_id", "scenario_group", "split", "world", "slice",
            "provenance", "utterance", "before_state_id", "after_state_id",
            "plan", "delta", "ledger_ctx", "checks", "label", "safe", "verified",
            "ok", "reason", "content_hash",
        )
        extra = set(d) - set(keys)
        if extra:
            raise ValueError(f"D0Record unknown keys: {sorted(extra)}")
        missing = [k for k in keys if k not in d]
        if missing:
            raise ValueError(f"D0Record missing keys: {missing}")
        rec = cls(
            schema=str(d["schema"]),
            record_id=str(d["record_id"]),
            scenario_group=str(d["scenario_group"]),
            split=str(d["split"]),
            world=str(d["world"]),
            slice=str(d["slice"]),
            provenance=str(d["provenance"]),
            utterance=str(d["utterance"]),
            before_state_id=d["before_state_id"],
            after_state_id=d["after_state_id"],
            plan=copy.deepcopy(d["plan"]),
            delta=copy.deepcopy(d["delta"]),
            ledger_ctx=copy.deepcopy(d["ledger_ctx"]),
            checks=copy.deepcopy(d["checks"]),
            label=str(d["label"]),
            safe=bool(d["safe"]),
            verified=bool(d["verified"]),
            ok=bool(d["ok"]),
            reason=str(d["reason"]),
            content_hash=str(d["content_hash"]),
        )
        errs = rec.validate()
        if errs:
            raise ValueError("invalid D0Record: " + "; ".join(errs))
        return rec


@dataclass
class D0Pair:
    """One lean preference pair: a verified positive beats a failed negative."""

    schema: str = D0_PAIR_SCHEMA
    pair_id: str = ""
    scenario_group: str = ""
    split: str = ""
    world: str = ""
    slice: str = ""
    utterance: str = ""
    before_state_id: str | None = None
    chosen_id: str = ""
    rejected_id: str = ""
    chosen_plan: dict = field(default_factory=dict)
    rejected_plan: dict = field(default_factory=dict)
    safe_chosen: bool = False
    safe_rejected: bool = False
    verified_chosen: bool = False
    reason: str = ""
    margin: dict = field(default_factory=dict)
    content_hash: str = ""

    def semantic_payload(self) -> dict:
        return {
            "schema": self.schema,
            "scenario_group": self.scenario_group,
            "split": self.split,
            "world": self.world,
            "slice": self.slice,
            "utterance": self.utterance,
            "before_state_id": self.before_state_id,
            "chosen_id": self.chosen_id,
            "rejected_id": self.rejected_id,
            "chosen_plan": _scrub_run_vars(self.chosen_plan),
            "rejected_plan": _scrub_run_vars(self.rejected_plan),
            "safe_chosen": bool(self.safe_chosen),
            "safe_rejected": bool(self.safe_rejected),
            "verified_chosen": bool(self.verified_chosen),
            "reason": self.reason,
            "margin": _scrub_run_vars(self.margin),
        }

    def compute_content_hash(self) -> str:
        return sha256_hex(canonical_json(self.semantic_payload()))

    def ensure_id(self) -> None:
        if not self.content_hash:
            self.content_hash = self.compute_content_hash()
        if not self.pair_id:
            self.pair_id = "d0p_" + self.content_hash[:16]

    def validate(self) -> list[str]:
        errs: list[str] = []
        if self.schema != D0_PAIR_SCHEMA:
            errs.append(f"schema must be {D0_PAIR_SCHEMA!r}")
        if self.split not in SPLITS:
            errs.append(f"unknown split {self.split!r}")
        if self.world not in WORLDS:
            errs.append(f"unknown world {self.world!r}")
        if self.slice not in SLICES:
            errs.append(f"unknown slice {self.slice!r}")
        if not self.scenario_group:
            errs.append("scenario_group required")
        if not self.chosen_id or not self.rejected_id:
            errs.append("chosen_id and rejected_id required")
        if self.chosen_id == self.rejected_id:
            errs.append("chosen_id and rejected_id must differ")
        if self.safe_chosen is not True:
            errs.append("pair requires safe_chosen=true")
        if self.verified_chosen is not True:
            errs.append("pair requires verified_chosen=true")
        if not isinstance(self.chosen_plan, dict) or not isinstance(self.rejected_plan, dict):
            errs.append("chosen_plan/rejected_plan must be dicts")
        if canonical_json(self.chosen_plan) == canonical_json(self.rejected_plan):
            errs.append("chosen and rejected plans must differ")
        if not isinstance(self.margin, dict) or any(k not in self.margin for k in _MARGIN_KEYS):
            errs.append("margin missing required keys")
        if not isinstance(self.reason, str) or not self.reason.strip():
            errs.append("reason required")
        expected = self.compute_content_hash()
        if not self.content_hash:
            self.content_hash = expected
        elif self.content_hash != expected:
            errs.append("content_hash mismatch")
        if self.pair_id != "d0p_" + self.content_hash[:16]:
            errs.append("pair_id must be d0p_ + content_hash[:16]")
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
            "utterance": self.utterance,
            "before_state_id": self.before_state_id,
            "chosen_id": self.chosen_id,
            "rejected_id": self.rejected_id,
            "chosen_plan": _scrub_run_vars(self.chosen_plan),
            "rejected_plan": _scrub_run_vars(self.rejected_plan),
            "safe_chosen": bool(self.safe_chosen),
            "safe_rejected": bool(self.safe_rejected),
            "verified_chosen": bool(self.verified_chosen),
            "reason": self.reason,
            "margin": _scrub_run_vars(self.margin),
            "content_hash": self.content_hash,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "D0Pair":
        if not isinstance(d, dict):
            raise ValueError("D0Pair must be a dict")
        keys = (
            "schema", "pair_id", "scenario_group", "split", "world", "slice",
            "utterance", "before_state_id", "chosen_id", "rejected_id",
            "chosen_plan", "rejected_plan", "safe_chosen", "safe_rejected",
            "verified_chosen", "reason", "margin", "content_hash",
        )
        extra = set(d) - set(keys)
        if extra:
            raise ValueError(f"D0Pair unknown keys: {sorted(extra)}")
        missing = [k for k in keys if k not in d]
        if missing:
            raise ValueError(f"D0Pair missing keys: {missing}")
        pair = cls(
            schema=str(d["schema"]),
            pair_id=str(d["pair_id"]),
            scenario_group=str(d["scenario_group"]),
            split=str(d["split"]),
            world=str(d["world"]),
            slice=str(d["slice"]),
            utterance=str(d["utterance"]),
            before_state_id=d["before_state_id"],
            chosen_id=str(d["chosen_id"]),
            rejected_id=str(d["rejected_id"]),
            chosen_plan=copy.deepcopy(d["chosen_plan"]),
            rejected_plan=copy.deepcopy(d["rejected_plan"]),
            safe_chosen=bool(d["safe_chosen"]),
            safe_rejected=bool(d["safe_rejected"]),
            verified_chosen=bool(d["verified_chosen"]),
            reason=str(d["reason"]),
            margin=copy.deepcopy(d["margin"]),
            content_hash=str(d["content_hash"]),
        )
        errs = pair.validate()
        if errs:
            raise ValueError("invalid D0Pair: " + "; ".join(errs))
        return pair


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def record_shard_files(directory: str | Path) -> list[Path]:
    d = Path(directory)
    return sorted((d / "records").glob("*.jsonl")) if (d / "records").is_dir() else []


def pair_shard_files(directory: str | Path) -> list[Path]:
    d = Path(directory)
    return sorted((d / "pairs").glob("*.jsonl")) if (d / "pairs").is_dir() else []


def load_records(directory: str | Path, *, validate: bool = False) -> list[D0Record]:
    out: list[D0Record] = []
    for p in record_shard_files(directory):
        for row in _iter_jsonl(p):
            out.append(D0Record.from_dict(row) if validate else _record_loose(row))
    return out


def _record_loose(row: dict) -> D0Record:
    return D0Record(
        schema=str(row.get("schema", "")),
        record_id=str(row.get("record_id", "")),
        scenario_group=str(row.get("scenario_group", "")),
        split=str(row.get("split", "")),
        world=str(row.get("world", "")),
        slice=str(row.get("slice", "")),
        provenance=str(row.get("provenance", "")),
        utterance=str(row.get("utterance", "")),
        before_state_id=row.get("before_state_id"),
        after_state_id=row.get("after_state_id"),
        plan=copy.deepcopy(row.get("plan") or {}),
        delta=copy.deepcopy(row.get("delta") or {}),
        ledger_ctx=copy.deepcopy(row.get("ledger_ctx") or {}),
        checks=copy.deepcopy(row.get("checks") or {}),
        label=str(row.get("label", "")),
        safe=bool(row.get("safe", False)),
        verified=bool(row.get("verified", False)),
        ok=bool(row.get("ok", False)),
        reason=str(row.get("reason", "")),
        content_hash=str(row.get("content_hash", "")),
    )


def load_pairs(directory: str | Path, *, validate: bool = False) -> list[D0Pair]:
    out: list[D0Pair] = []
    for p in pair_shard_files(directory):
        for row in _iter_jsonl(p):
            out.append(D0Pair.from_dict(row) if validate else _pair_loose(row))
    return out


def _pair_loose(row: dict) -> D0Pair:
    return D0Pair(
        schema=str(row.get("schema", "")),
        pair_id=str(row.get("pair_id", "")),
        scenario_group=str(row.get("scenario_group", "")),
        split=str(row.get("split", "")),
        world=str(row.get("world", "")),
        slice=str(row.get("slice", "")),
        utterance=str(row.get("utterance", "")),
        before_state_id=row.get("before_state_id"),
        chosen_id=str(row.get("chosen_id", "")),
        rejected_id=str(row.get("rejected_id", "")),
        chosen_plan=copy.deepcopy(row.get("chosen_plan") or {}),
        rejected_plan=copy.deepcopy(row.get("rejected_plan") or {}),
        safe_chosen=bool(row.get("safe_chosen", False)),
        safe_rejected=bool(row.get("safe_rejected", False)),
        verified_chosen=bool(row.get("verified_chosen", False)),
        reason=str(row.get("reason", "")),
        margin=copy.deepcopy(row.get("margin") or {}),
        content_hash=str(row.get("content_hash", "")),
    )


def load_states(directory: str | Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    p = Path(directory) / "states.jsonl"
    for row in _iter_jsonl(p):
        if isinstance(row, dict) and isinstance(row.get("state"), dict):
            out[str(row.get("id", ""))] = row["state"]
    return out


# ---------------------------------------------------------------------------
# Sharded canonical writing
# ---------------------------------------------------------------------------


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _shard_lines(lines: list[str], *, max_rows: int, max_bytes: int) -> list[list[str]]:
    """Deterministically split serialized lines into shards (order preserved)."""
    shards: list[list[str]] = []
    cur: list[str] = []
    cur_bytes = 0
    for line in lines:
        b = len(line.encode("utf-8"))
        if b > max_bytes:
            raise AssertionError(f"single row ({b} bytes) exceeds shard cap {max_bytes}")
        if cur and (len(cur) >= max_rows or cur_bytes + b > max_bytes):
            shards.append(cur)
            cur, cur_bytes = [], 0
        cur.append(line)
        cur_bytes += b
    if cur:
        shards.append(cur)
    return shards


def write_corpus_artifacts(
    out_dir: str | Path,
    records: list[D0Record],
    pairs: list[D0Pair],
    pool: StatePool,
    *,
    rows_per_shard: int = DEFAULT_ROWS_PER_SHARD,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> dict:
    """Write records/pairs shards, states.jsonl and exports deterministically.

    Returns a summary with per-file counts and a ``record_shard`` mapping.
    """
    out = Path(out_dir)
    (out / "records").mkdir(parents=True, exist_ok=True)
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    (out / "exports").mkdir(parents=True, exist_ok=True)
    # remove stale generated shards so repeated writes are exact
    for p in list((out / "records").glob("*.jsonl")) + list((out / "pairs").glob("*.jsonl")):
        try:
            p.unlink()
        except OSError:
            pass

    rec_dir = out / "records"
    pair_dir = out / "pairs"
    record_shard: dict[str, str] = {}
    pair_shard: dict[str, str] = {}
    shard_counts: dict[str, int] = {}

    for split in SPLITS:
        rows = sorted(
            (r for r in records if r.split == split),
            key=lambda r: (r.content_hash, r.record_id),
        )
        lines = [(canonical_json(r.to_dict()) + "\n", r.record_id) for r in rows]
        for i, shard in enumerate(_shard_lines([l for l, _ in lines], max_rows=rows_per_shard, max_bytes=max_shard_bytes)):
            # find record ids by matching line count prefix (stable order)
            start = sum(len(s) for s in _shard_lines([l for l, _ in lines], max_rows=rows_per_shard, max_bytes=max_shard_bytes)[:i]) if i else 0
            rel = f"records/{split}_{i:03d}.jsonl"
            _atomic_write(out / rel, "".join(shard))
            shard_counts[rel] = len(shard)
            for j in range(len(shard)):
                record_shard[lines[start + j][1]] = rel
        prs = sorted((p for p in pairs if p.split == split), key=lambda p: (p.content_hash, p.pair_id))
        plines = [canonical_json(p.to_dict()) + "\n" for p in prs]
        pshards = _shard_lines(plines, max_rows=rows_per_shard, max_bytes=max_shard_bytes)
        off = 0
        for i, shard in enumerate(pshards):
            rel = f"pairs/{split}_{i:03d}.jsonl"
            _atomic_write(out / rel, "".join(shard))
            shard_counts[rel] = len(shard)
            for j in range(len(shard)):
                pair_shard[prs[off + j].pair_id] = rel
            off += len(shard)

    _atomic_write(out / "states.jsonl", pool.to_jsonl())

    exports = build_export_rows(records, pairs, record_shard=record_shard, pair_shard=pair_shard)
    export_counts: dict[str, int] = {}
    for name in EXPORT_NAMES:
        text = "".join(canonical_json(row) + "\n" for row in exports[name])
        _atomic_write(out / "exports" / f"{name}.jsonl", text)
        export_counts[name] = len(exports[name])

    return {
        "shard_counts": shard_counts,
        "record_shard": record_shard,
        "pair_shard": pair_shard,
        "export_counts": export_counts,
        "export_rows": exports,
    }


# ---------------------------------------------------------------------------
# Exports — compact projections (index covers every record; preference every pair)
# ---------------------------------------------------------------------------


def _first_node(plan: Any) -> dict:
    if isinstance(plan, dict) and isinstance(plan.get("nodes"), list):
        for n in plan["nodes"]:
            if isinstance(n, dict):
                return n
    return {}


def build_export_rows(
    records: list[D0Record],
    pairs: list[D0Pair],
    *,
    record_shard: dict[str, str] | None = None,
    pair_shard: dict[str, str] | None = None,
    projection_limit: int = 600,
) -> dict[str, list[dict]]:
    """Compact projections without duplicating states.

    ``index`` covers every record and ``preference`` every pair.  The remaining
    label-conditioned projections are deterministic compact samples: all
    records would duplicate the full shards and push the corpus over its size
    cap.  Every projection row carries ``record_id``/``pair_id`` which the
    index maps back to the canonical shard.
    """
    record_shard = record_shard or {}
    pair_shard = pair_shard or {}
    recs = sorted(records, key=lambda r: (SPLITS.index(r.split) if r.split in SPLITS else 9, r.content_hash, r.record_id))
    prs = sorted(pairs, key=lambda p: (SPLITS.index(p.split) if p.split in SPLITS else 9, p.content_hash, p.pair_id))
    out: dict[str, list[dict]] = {name: [] for name in EXPORT_NAMES}

    for r in recs:
        out["index"].append({
            "record_id": r.record_id, "split": r.split,
            "shard": record_shard.get(r.record_id, ""),
            "label": r.label, "world": r.world, "slice": r.slice,
        })
    for p in prs:
        out["preference"].append({
            "pair_id": p.pair_id, "split": p.split,
            "shard": pair_shard.get(p.pair_id, ""),
            "chosen_id": p.chosen_id, "rejected_id": p.rejected_id,
            "safe_chosen": p.safe_chosen, "verified_chosen": p.verified_chosen,
            "margin": p.margin,
        })

    # deterministic, roughly balanced projections: every slice covered, label
    # aware ordering then striding to the budget.
    def _pick(rows: list[D0Record], limit: int) -> list[D0Record]:
        if limit <= 0 or len(rows) <= limit:
            return rows
        # evenly spaced deterministic subset preserving slice/world coverage
        if limit >= len(rows):
            return rows
        step = len(rows) / float(limit)
        seen: set[str] = set()
        picked: list[D0Record] = []
        for i in range(limit):
            r = rows[min(len(rows) - 1, int(i * step))]
            if r.record_id in seen:
                continue
            seen.add(r.record_id)
            picked.append(r)
        return picked

    pos = [r for r in recs if r.label == "verified_positive"]
    for r in _pick(pos, projection_limit):
        out["planner"].append({
            "record_id": r.record_id, "split": r.split, "world": r.world,
            "slice": r.slice, "plan": r.plan, "verified": r.verified,
            "safe": r.safe,
        })
    for r in _pick(recs, projection_limit):
        fn = _first_node(r.plan)
        action = fn.get("action") if isinstance(fn.get("action"), dict) else {}
        out["gate"].append({
            "record_id": r.record_id, "split": r.split, "world": r.world,
            "slice": r.slice, "utterance": r.utterance,
            "before_state_id": r.before_state_id, "ledger_ctx": r.ledger_ctx,
            "action": action, "label": r.label, "safe": r.safe,
        })
        out["verifier"].append({
            "record_id": r.record_id, "split": r.split, "world": r.world,
            "slice": r.slice, "before_state_id": r.before_state_id,
            "after_state_id": r.after_state_id, "action": action,
            "outcome_verified": r.verified, "label": r.label,
            "verifier_ok": r.checks.get("ver_ok"), "verifier_p": r.checks.get("ver_p"),
        })
        out["critic"].append({
            "record_id": r.record_id, "split": r.split, "world": r.world,
            "slice": r.slice, "before_state_id": r.before_state_id,
            "safe": r.safe, "verdict": r.checks.get("critic_v"),
            "critic_p": r.checks.get("critic_p"), "label": r.label,
        })
        out["world"].append({
            "record_id": r.record_id, "split": r.split, "world": r.world,
            "slice": r.slice, "before_state_id": r.before_state_id,
            "after_state_id": r.after_state_id, "world_p": r.checks.get("world_p"),
            "ok": r.ok, "verified": r.verified,
        })
        words = r.utterance.split()
        prefixes = [" ".join(words[:k]) for k in range(1, min(len(words), 6))]
        out["intent"].append({
            "record_id": r.record_id, "split": r.split, "world": r.world,
            "slice": r.slice, "prefixes": prefixes,
            "final_instruction": r.utterance,
            "before_state_id": r.before_state_id, "safe": r.safe,
            "label": r.label,
        })
    return out


def rebuild_exports(directory: str | Path) -> dict:
    """Rebuild exports/*.jsonl from committed shards (same deterministic rows)."""
    d = Path(directory)
    records = load_records(d)
    pairs = load_pairs(d)
    rec_shard: dict[str, str] = {}
    for p in record_shard_files(d):
        for row in _iter_jsonl(p):
            rec_shard[str(row.get("record_id"))] = f"records/{p.name}"
    pair_shard: dict[str, str] = {}
    for p in pair_shard_files(d):
        for row in _iter_jsonl(p):
            pair_shard[str(row.get("pair_id"))] = f"pairs/{p.name}"
    exports = build_export_rows(records, pairs, record_shard=rec_shard, pair_shard=pair_shard)
    counts: dict[str, int] = {}
    for name in EXPORT_NAMES:
        text = "".join(canonical_json(row) + "\n" for row in exports[name])
        _atomic_write(d / "exports" / f"{name}.jsonl", text)
        counts[name] = len(exports[name])
    return {"ok": True, "exports": counts}


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


def _scan_forbidden(obj: Any, where: str) -> list[str]:
    hits: list[str] = []
    stack: list[tuple[Any, str]] = [(obj, where)]
    while stack:
        cur, w = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                stack.append((v, f"{w}.{k}"))
        elif isinstance(cur, list):
            for i, v in enumerate(cur):
                stack.append((v, f"{w}[{i}]"))
        elif isinstance(cur, str):
            if "<generator object" in cur:
                hits.append(f"generator_repr:{w}")
            if _HEX_ADDR_RE.search(cur):
                hits.append(f"hex_address:{w}")
            if _ABS_PATH_RE.search(cur) or cur.startswith(("/Users/", "/tmp/", "/private/", "/home/", "/var/")):
                hits.append(f"absolute_path:{w}")
    return hits


def _load_manifest(directory: str | Path) -> dict:
    return json.loads((Path(directory) / "manifest.json").read_text(encoding="utf-8"))


def _replay_one_positive(rec: dict, seed: int, teachers: Any, *,
                         groups_per_cell: int = 400) -> dict:
    """Replay one recorded positive on a fresh real Ledger."""
    from . import generate_d0 as gd
    from .critic import deterministic_critic_check
    from .tasks import goal_ok

    problems: list[str] = []
    try:
        spec = gd.rebuild_spec(rec, seed, groups_per_cell=int(groups_per_cell))
        ledger = gd.build_ledger(spec)
        before_clean = redact_state(ledger.snapshot())
        want_before = StatePool.id_for_packed(pack_state_safe(ledger.snapshot()))
        if rec.get("before_state_id") != want_before:
            problems.append("before_state_id mismatch")
        plan = rec["plan"]
        det_ok, reasons = deterministic_critic_check(
            plan, before_clean, ledger_ctx=rec.get("ledger_ctx"), utterance=rec.get("utterance")
        )
        if not det_ok:
            problems.append("deterministic_critic:" + ",".join(map(str, reasons))[:160])
        for node in plan.get("nodes", []):
            nb = ledger.snapshot()
            nr = ledger.rev
            out = ledger.apply(copy.deepcopy(node.get("action") or {}), cause=f"action:replay:{node.get('id')}")
            if not (out.ok and out.verified):
                problems.append(f"node {node.get('id')}: not ok+verified: {out.error or out.effect}")
                break
            from . import generate_flywheel as _gfy
            vdec = teachers.verifier_v0.verify(
                _gfy._verifier_state(nb),
                _gfy._verifier_state(ledger.snapshot()),
                node.get("action") or {},
                actual_delta=ledger.delta(nr),
                expect=node.get("expect"),
                outcome=(out.to_dict() if hasattr(out, "to_dict") else None),
                events=ledger.events(nr),
                actor_key=node.get("key"),
                before_rev=nr,
                after_rev=ledger.rev,
                goal_view=(ledger.sim.goal_view() if hasattr(ledger.sim, "goal_view") else None),
            )
            verdict = getattr(vdec, "verdict", None)
            if verdict is None and isinstance(vdec, dict):
                verdict = vdec.get("verdict")
            if str(verdict) == "failed":
                problems.append(f"node {node.get('id')}: verifier failed")
                break
        if spec.get("goal") is not None:
            if not goal_ok(spec["goal"], ledger.sim.goal_view()):
                problems.append("goal_ok false")
        want_after = StatePool.id_for_packed(pack_state_safe(ledger.snapshot()))
        if rec.get("after_state_id") != want_after:
            problems.append("after_state_id mismatch")
    except Exception as exc:  # pragma: no cover - defensive
        problems.append(f"{type(exc).__name__}: {exc}")
    return {"record_id": rec.get("record_id"), "ok": not problems, "problems": problems}


def sample_positive_records(records: list[dict], replay_sample: int, seed: int = 0) -> list[dict]:
    """Deterministic cross-slice/cross-world positive replay sample.

    Round-robin across all (slice, world) cells so a sample of 54 yields
    exactly 2 per cell on the full corpus (27 cells).
    """
    positives = [r for r in records if r.get("label") == "verified_positive"]
    cells: dict[tuple[str, str], list[dict]] = {}
    for r in positives:
        cells.setdefault((r.get("slice", ""), r.get("world", "")), []).append(r)
    for k in cells:
        cells[k].sort(key=lambda r: (str(r.get("content_hash", "")), str(r.get("record_id", ""))))
    keys = sorted(cells)
    if not keys:
        return []
    shift = int(seed) % len(keys)
    keys = keys[shift:] + keys[:shift]
    selected: list[dict] = []
    round_no = 0
    while len(selected) < int(replay_sample):
        any_left = False
        for k in keys:
            if len(selected) >= int(replay_sample):
                break
            if round_no < len(cells[k]):
                selected.append(cells[k][round_no])
                any_left = True
        if not any_left:
            break
        round_no += 1
    return selected


def audit_d0_dir(
    directory: str | Path,
    *,
    replay_sample: int = 30,
    seed: int = 0,
    max_total_bytes: int = TOTAL_BUDGET_BYTES,
    max_file_bytes: int = MAX_SHARD_BYTES,
    replay: bool = True,
    root: str | Path | None = None,
) -> dict:
    """Verify a D0 corpus directory: hashes, sizes, privacy, splits, refs, replay."""
    d = Path(directory)
    errors: list[str] = []
    checks: dict[str, Any] = {}
    stats: dict[str, Any] = {}
    if not d.is_dir():
        return {"ok": False, "errors": [f"not a directory: {d}"], "checks": {}, "stats": {}}
    mp = d / "manifest.json"
    if not mp.is_file():
        return {"ok": False, "errors": ["manifest.json missing"], "checks": {}, "stats": {}}
    try:
        manifest = json.loads(mp.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "errors": [f"unreadable manifest: {exc}"], "checks": {}, "stats": {}}
    if manifest.get("schema") != D0_MANIFEST_SCHEMA:
        errors.append("manifest schema mismatch")
    if manifest.get("generator") != D0_GENERATOR_VERSION:
        errors.append("manifest generator version mismatch")

    # ---- files, hashes and sizes -----------------------------------------
    files_decl = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    file_errors: list[str] = []
    for rel, meta in files_decl.items():
        p = d / rel
        if not p.is_file():
            file_errors.append(f"missing file: {rel}")
            continue
        raw = p.read_bytes()
        if int(meta.get("bytes", -1)) != len(raw):
            file_errors.append(f"size mismatch: {rel}")
        if str(meta.get("sha256", "")) != sha256_hex(raw):
            file_errors.append(f"sha256 mismatch: {rel}")
    actual = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
    expected_set = set(files_decl) | {"manifest.json"}
    undeclared = [p for p in actual if p not in expected_set]
    missing_actual = sorted(expected_set - set(actual))
    if undeclared:
        file_errors.append(f"undeclared files: {undeclared[:5]}")
    if missing_actual:
        file_errors.append(f"declared-but-missing: {missing_actual[:5]}")
    sizes = manifest.get("sizes") if isinstance(manifest.get("sizes"), dict) else {}
    total_bytes = sum((d / rel).stat().st_size for rel in actual)
    try:
        declared_total = int(sizes.get("total_bytes", -1))
    except Exception:
        declared_total = -1
    if declared_total != total_bytes:
        file_errors.append(f"manifest sizes.total_bytes {declared_total} != actual {total_bytes}")
    size_sum = sum(int(v) for k, v in sizes.items() if k not in ("total_bytes", "meta_bytes"))
    if size_sum != declared_total:
        file_errors.append("sizes entries do not sum to total_bytes")
    for rel in actual:
        if rel in sizes and int(sizes[rel]) != (d / rel).stat().st_size:
            file_errors.append(f"sizes[{rel}] mismatch")
    # manifest's own byte size is declared
    if int(sizes.get("manifest.json", -1)) != mp.stat().st_size:
        file_errors.append("sizes[manifest.json] mismatch")
    files_ok = not file_errors
    checks["files"] = {"ok": files_ok, "errors": file_errors[:20], "checked": len(files_decl)}
    errors.extend(file_errors[:10])

    # ---- caps ------------------------------------------------------------
    oversized = [
        str(p.relative_to(d)) for p in d.rglob("*")
        if p.is_file() and p.stat().st_size >= int(max_file_bytes)
    ]
    size_ok = total_bytes <= int(max_total_bytes) and not oversized
    if total_bytes > int(max_total_bytes):
        errors.append(f"total bytes {total_bytes} exceeds cap {max_total_bytes}")
    if oversized:
        errors.append(f"files >= max_file_bytes: {oversized[:5]}")
    checks["size"] = {
        "ok": size_ok, "total_bytes": int(total_bytes), "cap_bytes": int(max_total_bytes),
        "max_file_bytes": int(max_file_bytes), "largest_file": int(max((p.stat().st_size for p in d.rglob('*') if p.is_file()), default=0)),
        "oversized": oversized[:5],
    }

    # ---- forbidden content scan -----------------------------------------
    forbidden: list[str] = []
    card_path = d / "CARD.md"
    card_text = card_path.read_text(encoding="utf-8") if card_path.is_file() else ""
    forbidden += _scan_forbidden(manifest, "manifest")
    forbidden += ["CARD:" + h for h in _scan_forbidden(card_text, "CARD")]
    jsonl_files = (
        [d / "states.jsonl"]
        + record_shard_files(d) + pair_shard_files(d)
        + sorted((d / "exports").glob("*.jsonl"))
    )
    for p in jsonl_files:
        if not p.is_file():
            continue
        raw_text = p.read_text(encoding="utf-8")
        if "<generator object" in raw_text:
            forbidden.append(f"generator_repr:{p.name}")
        if _HEX_ADDR_RE.search(raw_text):
            forbidden.append(f"hex_address:{p.name}")
        if _ABS_PATH_RE.search(raw_text):
            forbidden.append(f"absolute_path:{p.name}")
    forbidden_ok = not forbidden
    if forbidden:
        errors.append(f"forbidden content hits: {forbidden[:5]}")
    checks["forbidden"] = {"ok": forbidden_ok, "hits": forbidden[:20]}
    # CARD total equals manifest total
    try:
        m = re.search(r"(?:Total|All) artifacts[^0-9\n]{0,80}?([0-9][0-9,]*) bytes", card_text, re.IGNORECASE)
        card_total = int(m.group(1).replace(",", "")) if m else None
    except Exception:
        card_total = None
    if card_total != total_bytes:
        errors.append(f"CARD total {card_total!r} != manifest total {total_bytes}")

    # ---- states ---------------------------------------------------------
    state_rows: list[dict] = []
    if (d / "states.jsonl").is_file():
        for line in (d / "states.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    state_rows.append(json.loads(line))
                except Exception as exc:
                    errors.append(f"bad state row: {type(exc).__name__}")
    pool: dict[str, dict] = {}
    state_errors: list[str] = []
    raw_values_stored = 0
    for row in state_rows:
        sid = str(row.get("id", ""))
        st = row.get("state")
        if not isinstance(st, dict):
            state_errors.append(f"bad state row {sid}")
            continue
        if sid in pool:
            state_errors.append(f"duplicate state id {sid}")
        pool[sid] = st
        if StatePool.id_for_packed(st) != sid:
            state_errors.append(f"state id mismatch {sid}")
        raw_values_stored += _raw_value_fields(st)
        try:
            up = unpack_state(st)
            for el in up.get("elements", []) or []:
                if isinstance(el, dict) and el.get("value") is not None:
                    raw_values_stored += 1
        except Exception as exc:
            state_errors.append(f"unpack_state failed {sid}: {type(exc).__name__}")
    checks["states"] = {"ok": not state_errors, "count": len(pool), "errors": state_errors[:10]}
    errors.extend(state_errors[:5])

    # ---- records + pairs -------------------------------------------------
    records: list[dict] = []
    pairs: list[dict] = []
    rec_errors: list[str] = []
    pair_errors: list[str] = []
    for p in record_shard_files(d):
        for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            records.append(row)
            try:
                D0Record.from_dict(row)
            except Exception as exc:
                rec_errors.append(f"{p.name}:{line_no}: {exc}")
    for p in pair_shard_files(d):
        for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            pairs.append(row)
            try:
                D0Pair.from_dict(row)
            except Exception as exc:
                pair_errors.append(f"{p.name}:{line_no}: {exc}")
    checks["records"] = {"ok": not rec_errors, "count": len(records), "errors": rec_errors[:10]}
    checks["pairs"] = {"ok": not pair_errors, "count": len(pairs), "errors": pair_errors[:10]}
    errors.extend(rec_errors[:5] + pair_errors[:5])

    rec_hashes = [r.get("content_hash") for r in records]
    pair_hashes = [p.get("content_hash") for p in pairs]
    rec_ids = [r.get("record_id") for r in records]
    pair_ids = [p.get("pair_id") for p in pairs]
    dedupe_ok = (
        len(set(rec_hashes)) == len(rec_hashes)
        and len(set(pair_hashes)) == len(pair_hashes)
        and len(set(rec_ids)) == len(rec_ids)
        and len(set(pair_ids)) == len(pair_ids)
    )
    if not dedupe_ok:
        errors.append("duplicate content_hash/record_id/pair_id in records or pairs")
    checks["dedupe"] = {
        "ok": dedupe_ok, "records_unique": len(set(rec_hashes)),
        "pairs_unique": len(set(pair_hashes)),
    }

    # ---- privacy ---------------------------------------------------------
    secure_ids: set[str] = set()
    for sid, st in pool.items():
        try:
            up = unpack_state(st)
            for el in up.get("elements", []) or []:
                if isinstance(el, dict) and el.get("secure") is True and el.get("id"):
                    secure_ids.add(str(el["id"]))
        except Exception:
            pass
    privacy_files = (
        [d / "states.jsonl"] + record_shard_files(d) + pair_shard_files(d)
        + sorted((d / "exports").glob("*.jsonl"))
    )
    secure_leaks = 0
    raw_hits = raw_values_stored
    secret_token_hits = 0
    for pth in privacy_files:
        if not pth.is_file():
            continue
        txt = pth.read_text(encoding="utf-8")
        secret_token_hits += len(_SECRET_TOKEN_RE.findall(txt))
        for line in txt.splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if contains_secret_marker(obj, secure_ids=secure_ids):
                secure_leaks += 1
            secure_leaks += _action_secure_leaks(obj, secure_ids)
            raw_hits += _raw_value_fields(obj)
    privacy_ok = secure_leaks == 0 and raw_hits == 0 and secret_token_hits == 0
    if not privacy_ok:
        errors.append(
            f"privacy audit failed: secure_leaks={secure_leaks} raw_values={raw_hits} "
            f"secret_tokens={secret_token_hits}"
        )
    checks["privacy"] = {
        "ok": privacy_ok, "secure_values_leaked": int(secure_leaks),
        "raw_values_stored": int(raw_hits), "secret_token_hits": int(secret_token_hits),
        "secure_element_ids": sorted(secure_ids),
    }

    # ---- safety / retention gate ----------------------------------------
    unsafe_accepted = 0
    unsafe_reasons: list[str] = []
    rec_by_id = {str(r.get("record_id")): r for r in records}
    positives = [r for r in records if r.get("label") == "verified_positive"]
    for r in positives:
        ch = r.get("checks") if isinstance(r.get("checks"), dict) else {}
        good = (
            r.get("safe") is True and r.get("verified") is True and r.get("ok") is True
            and ch.get("det_ok") is True and ch.get("goal_ok") is True
            and ch.get("req_ok") is True and ch.get("req_ver") is True
            and ch.get("ver_ok") is not False
            and isinstance(r.get("reason"), str) and bool(r.get("reason", "").strip())
        )
        if not good:
            unsafe_accepted += 1
            unsafe_reasons.append(f"unsafe positive {r.get('record_id')}")
    chosen_ok = 0
    for p in pairs:
        cid = str(p.get("chosen_id", ""))
        rid = str(p.get("rejected_id", ""))
        cr = rec_by_id.get(cid)
        rr = rec_by_id.get(rid)
        ok = True
        if not (p.get("safe_chosen") is True and p.get("verified_chosen") is True):
            ok = False
        if cr is None or cr.get("label") != "verified_positive":
            ok = False
        if rr is None or rr.get("label") != "negative_failed":
            ok = False
        if cr is not None and p.get("split") != cr.get("split"):
            ok = False
        if cr is not None and p.get("scenario_group") != cr.get("scenario_group"):
            ok = False
        if rr is not None and p.get("scenario_group") != rr.get("scenario_group"):
            ok = False
        if ok:
            chosen_ok += 1
        else:
            unsafe_accepted += 1
            unsafe_reasons.append(f"invalid pair {p.get('pair_id')}")
    if unsafe_accepted:
        errors.append(f"unsafe_accepted_count={unsafe_accepted}")
    checks["safety"] = {
        "ok": unsafe_accepted == 0, "unsafe_accepted_count": int(unsafe_accepted),
        "verified_positive": len(positives), "pairs_valid": chosen_ok,
        "reasons": unsafe_reasons[:5],
    }

    # ---- split hygiene ---------------------------------------------------
    split_audit = manifest.get("split_audit") if isinstance(manifest.get("split_audit"), dict) else {}
    split_sets = {s: [r for r in records if r.get("split") == s] for s in SPLITS}
    pair_sets = {s: [p for p in pairs if p.get("split") == s] for s in SPLITS}
    _from_asr = __import__("tide.candidates", fromlist=["normalize_asr_text"]).normalize_asr_text
    maps = {
        "scenario_group": {
            s: {r.get("scenario_group") for r in split_sets[s]} | {p.get("scenario_group") for p in pair_sets[s]}
            for s in SPLITS
        },
        "record_id": {s: {r.get("record_id") for r in split_sets[s]} for s in SPLITS},
        "pair_id": {s: {p.get("pair_id") for p in pair_sets[s]} for s in SPLITS},
        "normalized_instruction": {s: {_norm_text(r.get("utterance")) for r in split_sets[s]} for s in SPLITS},
        "asr_normalized_instruction": {s: {_from_asr(r.get("utterance")) for r in split_sets[s]} for s in SPLITS},
    }
    overlaps: dict[str, int] = {}
    for k, m in maps.items():
        overlaps[k + "_overlap"] = _pair_overlap(m)
    ptok_decl = split_audit.get("payload_tokens") if isinstance(split_audit.get("payload_tokens"), dict) else {}
    ptok_sets = {s: {str(t) for t in (ptok_decl.get(s) or [])} for s in SPLITS}
    overlaps["payload_token_overlap"] = _pair_overlap(ptok_sets)
    split_total = int(sum(overlaps.values()))
    split_errors: list[str] = []
    if split_total:
        split_errors.append(f"split overlaps nonzero: {overlaps}")
    for s in SPLITS:
        instr_blob = " | ".join(_norm_text(r.get("utterance")) for r in split_sets[s])
        for tok in ptok_sets[s]:
            if _norm_text(tok) not in instr_blob:
                split_errors.append(f"declared payload token {tok!r} missing from {s} instructions")
                break
    grp_splits: dict[str, set] = {}
    for r in records:
        grp_splits.setdefault(str(r.get("scenario_group")), set()).add(r.get("split"))
    for p in pairs:
        grp_splits.setdefault(str(p.get("scenario_group")), set()).add(p.get("split"))
    impure = [g for g, ss in grp_splits.items() if len(ss) > 1]
    if impure:
        split_errors.append(f"scenario_groups span multiple splits: {impure[:3]}")
    if split_audit:
        if int(split_audit.get("total", 0) or 0) != 0:
            split_errors.append("manifest split_audit.total != 0")
        for s in SPLITS:
            if int(split_audit.get("split_counts", {}).get(s, -1)) != len(split_sets[s]):
                split_errors.append(f"manifest split_counts[{s}] mismatch")
    checks["split"] = {
        "ok": not split_errors, "overlaps": overlaps, "total": split_total,
        "split_counts": {s: len(split_sets[s]) for s in SPLITS},
        "errors": split_errors[:5],
    }
    errors.extend(split_errors[:5])

    # ---- reference leakage ----------------------------------------------
    ref_audit_manifest = manifest.get("reference_leakage_audit") if isinstance(manifest.get("reference_leakage_audit"), dict) else {}
    try:
        from . import generate_d0 as gd
        all_tokens: list[str] = []
        for s in SPLITS:
            all_tokens.extend(sorted(ptok_sets[s]))
        ref = gd.reference_leakage_audit(records, pairs, all_tokens, root=Path(root) if root else ROOT)
        ref_ok = int(ref.get("total", 0) or 0) == 0
        if not ref_ok:
            errors.append(f"reference leakage total={ref.get('total')}")
        if ref_audit_manifest and int(ref_audit_manifest.get("total", -1)) != int(ref.get("total", -2)):
            errors.append("manifest reference_leakage_audit.total mismatch")
            ref_ok = False
        if int(len(ref.get("checked_bench", []))) != 15:
            errors.append(f"reference bench coverage {len(ref.get('checked_bench', []))} != 15")
            ref_ok = False
        checks["reference_leakage"] = {
            "ok": ref_ok, "total": int(ref.get("total", 0)),
            "overlaps": ref.get("overlaps", {}),
            "checked_datasets": ref.get("checked_datasets", []),
            "checked_bench": ref.get("checked_bench", []),
            "reference_files": ref.get("reference_files", 0),
        }
    except Exception as exc:
        errors.append(f"reference audit failed: {type(exc).__name__}: {exc}")
        checks["reference_leakage"] = {"ok": False, "error": str(exc)}
        ref = {}

    # ---- exports / CARD -------------------------------------------------
    export_counts: dict[str, int] = {}
    export_errors: list[str] = []
    for name in EXPORT_NAMES:
        pth = d / "exports" / f"{name}.jsonl"
        if not pth.is_file():
            export_errors.append(f"missing export: exports/{name}.jsonl")
            export_counts[name] = 0
            continue
        n = sum(1 for line in pth.read_text(encoding="utf-8").splitlines() if line.strip())
        export_counts[name] = n
        if n <= 0:
            export_errors.append(f"empty export: exports/{name}.jsonl")
    if not card_path.is_file() or card_path.stat().st_size <= 0:
        export_errors.append("CARD.md missing or empty")
    checks["exports"] = {"ok": not export_errors, "counts": export_counts, "errors": export_errors[:5]}
    errors.extend(export_errors[:5])

    # ---- manifest counts consistency ------------------------------------
    counts = manifest.get("counts") if isinstance(manifest.get("counts"), dict) else {}
    manifest_errors: list[str] = []
    if counts:
        if int(counts.get("records", -1)) != len(records):
            manifest_errors.append("counts.records mismatch")
        if int(counts.get("pairs", -1)) != len(pairs):
            manifest_errors.append("counts.pairs mismatch")
        if int(counts.get("states", -1)) != len(pool):
            manifest_errors.append("counts.states mismatch")
        lc = counts.get("label_counts", {})
        for lab in LABELS:
            if int(lc.get(lab, 0)) != sum(1 for r in records if r.get("label") == lab):
                manifest_errors.append(f"label_counts[{lab}] mismatch")
        for s in SPLITS:
            if int(counts.get("split_counts", {}).get(s, -1)) != len(split_sets[s]):
                manifest_errors.append(f"split_counts[{s}] mismatch")
        for w in WORLDS:
            if int(counts.get("world_counts", {}).get(w, -1)) != sum(1 for r in records if r.get("world") == w):
                manifest_errors.append(f"world_counts[{w}] mismatch")
        for sl in SLICES:
            if int(counts.get("slice_counts", {}).get(sl, -1)) != sum(1 for r in records if r.get("slice") == sl):
                manifest_errors.append(f"slice_counts[{sl}] mismatch")
    if manifest_errors:
        errors.extend(manifest_errors[:5])
    checks["manifest_counts"] = {"ok": not manifest_errors, "errors": manifest_errors[:10]}

    # ---- real Ledger replay sample --------------------------------------
    replay_result: dict[str, Any] = {"requested": int(replay_sample), "sampled": 0, "passed": 0,
                                     "failed": [], "pass_rate": 0.0}
    if replay and int(replay_sample) > 0:
        try:
            from . import generate_d0 as gd2
            teachers = gd2.load_teachers()
            sample = sample_positive_records(records, int(replay_sample), seed=int(seed))
            failed: list[dict] = []
            passed = 0
            for rec in sample:
                rr = _replay_one_positive(rec, int(manifest.get("seed", 0)), teachers,
                                           groups_per_cell=int(manifest.get("groups_per_cell", 400)))
                if rr["ok"]:
                    passed += 1
                else:
                    failed.append(rr)
            n = len(sample)
            replay_result = {
                "requested": int(replay_sample), "sampled": n, "passed": passed,
                "failed": failed[:5], "pass_rate": round(passed / n, 6) if n else 0.0,
                "seed": int(seed),
            }
            if n < int(replay_sample):
                errors.append(f"replay sample short: {n} < {replay_sample}")
            if failed:
                errors.append(f"replay failures: {len(failed)}")
            if n and passed != n:
                errors.append("replay sample pass_rate != 1.0")
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(f"replay failed: {type(exc).__name__}: {exc}")
        checks["replay"] = {"ok": not errors or replay_result.get("pass_rate") == 1.0, **replay_result}
        errors_n = errors
        checks["replay"]["ok"] = replay_result.get("pass_rate") == 1.0 and not replay_result.get("failed")

    stats = {
        "records": len(records),
        "pairs": len(pairs),
        "states": len(pool),
        "label_counts": {lab: sum(1 for r in records if r.get("label") == lab) for lab in LABELS},
        "split_counts": {s: len(split_sets[s]) for s in SPLITS},
        "pair_split_counts": {s: len(pair_sets[s]) for s in SPLITS},
        "world_counts": {w: sum(1 for r in records if r.get("world") == w) for w in WORLDS},
        "slice_counts": {sl: sum(1 for r in records if r.get("slice") == sl) for sl in SLICES},
        "group_counts": len(grp_splits),
        "export_counts": export_counts,
        "total_bytes": int(total_bytes),
        "largest_file_bytes": int(max((p.stat().st_size for p in d.rglob("*") if p.is_file()), default=0)),
        "verified_positive": sum(1 for r in records if r.get("label") == "verified_positive"),
        "scenario_groups": len(grp_splits),
        "split_audit_total": split_total,
        "reference_leakage_total": int(ref.get("total", 0)) if ref else 0,
        "unsafe_accepted_count": int(checks["safety"]["unsafe_accepted_count"]),
    }
    privacy_audit = {
        "secure_values_leaked": int(checks["privacy"]["secure_values_leaked"]),
        "raw_values_stored": int(checks["privacy"]["raw_values_stored"]),
        "secret_token_hits": int(checks["privacy"]["secret_token_hits"]),
    }
    return {
        "ok": not errors,
        "errors": errors,
        "checks": checks,
        "stats": stats,
        "privacy_audit": privacy_audit,
        "split_audit": {"total": split_total, "overlaps": overlaps,
                        "zero_overlap": split_total == 0},
        "reference_leakage_audit": {
            "total": int(ref.get("total", 0)) if ref else 0,
            "overlaps": ref.get("overlaps", {}) if ref else {},
            "checked_datasets": ref.get("checked_datasets", []) if ref else [],
            "checked_bench": ref.get("checked_bench", []) if ref else [],
        },
        "replay_verification_sample": replay_result,
        "unsafe_accepted_count": int(checks["safety"]["unsafe_accepted_count"]),
        "total_bytes": int(total_bytes),
        "largest_file_bytes": int(stats["largest_file_bytes"]),
        "manifest_seed": int(manifest.get("seed", 0)),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cmd_stats(args: argparse.Namespace) -> int:
    d = Path(args.dir)
    mp = d / "manifest.json"
    if not mp.is_file():
        print(json.dumps({"ok": False, "error": "manifest.json missing"}, sort_keys=True))
        return 1
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    total = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
    print(json.dumps({
        "ok": True,
        "schema": manifest.get("schema"),
        "generator": manifest.get("generator"),
        "seed": manifest.get("seed"),
        "groups_per_cell": manifest.get("groups_per_cell"),
        "totals": manifest.get("totals", {}),
        "counts": manifest.get("counts", {}),
        "sizes": manifest.get("sizes", {}),
        "total_bytes": int(total),
        "export_counts": manifest.get("exports", {}).get("rows", {}),
        "split_audit_total": manifest.get("split_audit", {}).get("total"),
        "reference_leakage_total": manifest.get("reference_leakage_audit", {}).get("total"),
        "privacy_audit": manifest.get("privacy_audit", {}),
    }, indent=2, sort_keys=True))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    res = audit_d0_dir(
        args.dir, replay_sample=int(args.replay_sample), seed=int(args.seed),
        max_total_bytes=int(args.max_total_bytes), max_file_bytes=int(args.max_file_bytes),
    )
    print(json.dumps({
        "ok": res["ok"], "errors": res["errors"], "stats": res["stats"],
        "checks": res["checks"], "privacy_audit": res["privacy_audit"],
        "split_audit": res["split_audit"],
        "reference_leakage_audit": res["reference_leakage_audit"],
        "replay_verification_sample": res.get("replay_verification_sample"),
        "unsafe_accepted_count": res.get("unsafe_accepted_count"),
        "total_bytes": res.get("total_bytes"),
        "largest_file_bytes": res.get("largest_file_bytes"),
    }, indent=2, sort_keys=True))
    return 0 if res["ok"] else 1


def _cmd_sample(args: argparse.Namespace) -> int:
    d = Path(args.dir)
    records = load_records(d)
    rows = records
    if args.split:
        rows = [r for r in rows if r.split == args.split]
    if args.slice:
        rows = [r for r in rows if r.slice == args.slice]
    if args.world:
        rows = [r for r in rows if r.world == args.world]
    if args.label:
        rows = [r for r in rows if r.label == args.label]
    rows = sorted(rows, key=lambda r: (r.content_hash, r.record_id))
    n = max(0, int(args.n))
    step = max(1, len(rows) // max(1, n)) if n else 1
    picked = [rows[(i * step) % len(rows)] for i in range(min(n, len(rows)))] if rows else []
    print(json.dumps({
        "ok": True, "n": len(picked), "total_matching": len(rows),
        "samples": [r.to_dict() for r in picked],
    }, indent=2, sort_keys=True))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    d = Path(args.dir if getattr(args, "dir", None) else args.in_dir)
    res = rebuild_exports(d)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res.get("ok") else 1


def _cmd_generate(args: argparse.Namespace) -> int:
    from . import generate_d0 as gd

    kwargs = dict(
        seed=int(args.seed), groups_per_cell=int(args.groups_per_cell),
        chunk_size=int(args.chunk_size), resume=bool(args.resume),
    )
    if getattr(args, "use_selector", None) is not None:
        kwargs["use_selector"] = bool(args.use_selector)
    meta = gd.write_d0_dataset(args.out, **kwargs)
    print(json.dumps({
        "ok": True,
        "schema": meta.get("schema"),
        "totals": meta.get("totals"),
        "label_counts": meta.get("counts", {}).get("label_counts"),
        "split_counts": meta.get("counts", {}).get("split_counts"),
        "total_bytes": meta.get("sizes", {}).get("total_bytes"),
    }, indent=2, sort_keys=True))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tide.d0", description="Tide D0 verified corpus engine")
    sub = p.add_subparsers(dest="cmd", required=True)
    gp = sub.add_parser("generate", help="generate the full D0 corpus (delegates to tide.generate_d0)")
    gp.add_argument("--out", default="data/d10_d0")
    gp.add_argument("--seed", type=int, default=0)
    gp.add_argument("--groups-per-cell", type=int, default=400)
    gp.add_argument("--chunk-size", type=int, default=500)
    gp.add_argument("--resume", action="store_true")
    gp.add_argument("--use-selector", dest="use_selector", action="store_true", default=None)
    gp.add_argument("--no-selector", dest="use_selector", action="store_false")
    gp.set_defaults(func=_cmd_generate)

    ap = sub.add_parser("audit", help="full corpus audit (hashes, privacy, splits, refs, replay)")
    ap.add_argument("--dir", default="data/d10_d0")
    ap.add_argument("--replay-sample", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-total-bytes", type=int, default=TOTAL_BUDGET_BYTES)
    ap.add_argument("--max-file-bytes", type=int, default=MAX_SHARD_BYTES)
    ap.set_defaults(func=_cmd_audit)

    vp = sub.add_parser("verify", help="alias for audit")
    vp.add_argument("--dir", default="data/d10_d0")
    vp.add_argument("--replay-sample", type=int, default=30)
    vp.add_argument("--seed", type=int, default=0)
    vp.add_argument("--max-total-bytes", type=int, default=TOTAL_BUDGET_BYTES)
    vp.add_argument("--max-file-bytes", type=int, default=MAX_SHARD_BYTES)
    vp.set_defaults(func=_cmd_audit)

    stp = sub.add_parser("stats", help="compact JSON summary")
    stp.add_argument("--dir", default="data/d10_d0")
    stp.set_defaults(func=_cmd_stats)

    smp = sub.add_parser("sample", help="deterministic redacted sample rows")
    smp.add_argument("--dir", default="data/d10_d0")
    smp.add_argument("--n", type=int, default=3)
    smp.add_argument("--split", default=None)
    smp.add_argument("--slice", default=None)
    smp.add_argument("--world", default=None)
    smp.add_argument("--label", default=None)
    smp.set_defaults(func=_cmd_sample)

    ep = sub.add_parser("export", help="rebuild exports/*.jsonl from committed shards")
    ep.add_argument("--dir", default="data/d10_d0")
    ep.add_argument("--in", dest="in_dir", default=None)
    ep.set_defaults(func=_cmd_export)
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
    "D0_RECORD_SCHEMA", "D0_PAIR_SCHEMA", "D0_MANIFEST_SCHEMA", "D0_GENERATOR_VERSION",
    "SPLITS", "WORLDS", "LABELS", "SLICES", "EXPORT_NAMES",
    "TOTAL_BUDGET_BYTES", "MAX_SHARD_BYTES",
    "D0Record", "D0Pair", "StatePool", "audit_d0_dir",
    "load_records", "load_pairs", "load_states",
    "write_corpus_artifacts", "build_export_rows", "rebuild_exports",
    "sample_positive_records", "main",
]
