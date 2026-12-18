"""Tide protocol v0 — the only language a policy, a world and a verifier share.

A *state* is a plain JSON snapshot of what a controller can see.  An *action*
is a small typed object.  An *outcome* says what happened and whether it was
verified.  Nothing here knows about a specific app, model or UI toolkit — that
is the point.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any

SCHEMA = "tide.state.v0"
ACTION_SCHEMA = "tide.action.v0"
PLAN_SCHEMA = "tide.plan.v0"
DELTA_SCHEMA = "tide.delta.v0"
EVENT_SCHEMA = "tide.event.v0"
RECEIPT_SCHEMA = "tide.receipt.v0"
RISK_CLASSES = ("read", "reversible", "destructive")

# Bump only on an incompatible change.  Additive fields are minor.
SCHEMA_VERSION = 0


def digest(obj: Any) -> str:
    """Stable content hash for a JSON-able object."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def stable_id(role: str, label: str, ordinal: int = 0) -> str:
    """Deterministic element id from role/label/occurrence (no randomness)."""
    raw = f"{role}\x1f{label}\x1f{ordinal}".encode("utf-8")
    return "e" + hashlib.sha1(raw).hexdigest()[:10]


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


@dataclass
class Element:
    id: str
    role: str
    label: str = ""
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h (screen px)
    enabled: bool = True
    focused: bool = False
    actions: tuple[str, ...] = ()
    value: str | None = None
    secure: bool = False

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "role": self.role,
            "label": self.label,
            "bounds": list(self.bounds),
            "enabled": self.enabled,
            "focused": self.focused,
            "actions": list(self.actions),
            "value": self.value,
            "secure": self.secure,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Element":
        return cls(
            id=str(d["id"]),
            role=str(d.get("role", "")),
            label=str(d.get("label", "")),
            bounds=tuple(int(x) for x in d.get("bounds", (0, 0, 0, 0)))[:4],
            enabled=bool(d.get("enabled", True)),
            focused=bool(d.get("focused", False)),
            actions=tuple(d.get("actions", ())),
            value=d.get("value"),
            secure=bool(d.get("secure", False)),
        )


@dataclass
class Window:
    id: str = "w0"
    title: str = ""
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)
    focused: bool = True

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "bounds": list(self.bounds),
            "focused": self.focused,
        }

    @classmethod
    def from_dict(cls, d: dict | None) -> "Window | None":
        if not d:
            return None
        return cls(
            id=str(d.get("id", "w0")),
            title=str(d.get("title", "")),
            bounds=tuple(int(x) for x in d.get("bounds", (0, 0, 0, 0)))[:4],
            focused=bool(d.get("focused", True)),
        )


@dataclass
class State:
    """What a policy sees.  `ts` and `history` are excluded from the hash."""

    schema: str = SCHEMA
    ts: float = field(default_factory=time.time)
    app: str = ""
    bundle: str = ""
    window: Window | None = None
    url: str | None = None
    title: str = ""
    scroll: int = 0
    focused_id: str | None = None
    elements: list[Element] = field(default_factory=list)
    windows: list[dict] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)

    def element(self, element_id: str) -> Element | None:
        for e in self.elements:
            if e.id == element_id:
                return e
        return None

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "ts": self.ts,
            "app": self.app,
            "bundle": self.bundle,
            "window": self.window.to_dict() if self.window else None,
            "url": self.url,
            "title": self.title,
            "scroll": self.scroll,
            "focused_id": self.focused_id,
            "elements": [e.to_dict() for e in self.elements],
            "windows": list(self.windows),
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "State":
        return cls(
            schema=str(d.get("schema", SCHEMA)),
            ts=float(d.get("ts", 0.0)),
            app=str(d.get("app", "")),
            bundle=str(d.get("bundle", "")),
            window=Window.from_dict(d.get("window")),
            url=d.get("url"),
            title=str(d.get("title", "")),
            scroll=int(d.get("scroll", 0)),
            focused_id=d.get("focused_id"),
            elements=[Element.from_dict(e) for e in d.get("elements", [])],
            windows=list(d.get("windows", [])),
            history=list(d.get("history", [])),
        )

    def digest(self) -> str:
        """Content hash of the meaningful state (stable across timestamps)."""
        d = self.to_dict()
        d.pop("ts", None)
        d.pop("history", None)
        return digest(d)


def state_digest(state: State | dict) -> str:
    if isinstance(state, State):
        return state.digest()
    d = dict(state)
    d.pop("ts", None)
    d.pop("history", None)
    return digest(d)


# ---------------------------------------------------------------------------
# Actions — the complete vocabulary.  No raw coordinates, ever.
# ---------------------------------------------------------------------------

WINDOW_PLACES = (
    "left",
    "right",
    "top-left",
    "top-right",
    "bottom-left",
    "bottom-right",
    "fill",
    "center",
)

# op -> (required keys, optional keys)
ACTION_SPECS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "click": (frozenset({"element_id"}), frozenset({"button", "count"})),
    "type": (frozenset({"text"}), frozenset({"element_id"})),
    "press": (frozenset({"key"}), frozenset()),
    "open_app": (frozenset({"app"}), frozenset()),
    "focus_window": (frozenset({"app"}), frozenset({"title"})),
    "scroll": (frozenset({"direction", "amount"}), frozenset()),
    "set_window": (frozenset({"where"}), frozenset()),
    "wait": (frozenset({"ms"}), frozenset()),
    "ask": (frozenset({"question"}), frozenset()),
    "undo": (frozenset(), frozenset()),
    "done": (frozenset(), frozenset({"summary"})),
}

OPS = tuple(ACTION_SPECS)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_action(obj: Any) -> list[str]:
    """Return a list of human-readable problems; [] means valid."""
    if not isinstance(obj, dict):
        return ["action must be a JSON object"]
    if "x" in obj or "y" in obj:
        return ["raw coordinates are not allowed; use an element_id from the snapshot"]
    op = obj.get("op")
    if op not in ACTION_SPECS:
        return [f"unknown op {op!r}; expected one of {', '.join(OPS)}"]

    required, optional = ACTION_SPECS[op]
    keys = set(obj) - {"op"}
    errs: list[str] = []
    missing = required - keys
    if missing:
        errs.append(f"{op}: missing {sorted(missing)}")
    extra = keys - required - optional
    if extra:
        errs.append(f"{op}: unexpected keys {sorted(extra)}")

    if op == "click":
        if "element_id" in obj and (not isinstance(obj["element_id"], str) or not obj["element_id"]):
            errs.append("click: element_id must be a non-empty string")
        if "button" in obj and obj["button"] not in ("left", "right"):
            errs.append("click: button must be 'left' or 'right'")
        if "count" in obj and (not _is_int(obj["count"]) or not 1 <= obj["count"] <= 2):
            errs.append("click: count must be 1 or 2")
    elif op == "type":
        if "text" in obj and (not isinstance(obj["text"], str) or obj["text"] == ""):
            errs.append("type: text must be a non-empty string")
        if "element_id" in obj and (not isinstance(obj["element_id"], str) or not obj["element_id"]):
            errs.append("type: element_id must be a non-empty string")
    elif op == "press":
        if "key" in obj and (not isinstance(obj["key"], str) or not obj["key"].strip()):
            errs.append("press: key must be a non-empty string")
    elif op in ("open_app", "focus_window"):
        if "app" in obj and (not isinstance(obj["app"], str) or not obj["app"].strip()):
            errs.append(f"{op}: app must be a non-empty string")
    elif op == "scroll":
        if "direction" in obj and obj["direction"] not in ("up", "down"):
            errs.append("scroll: direction must be 'up' or 'down'")
        if "amount" in obj and (not _is_int(obj["amount"]) or not 1 <= obj["amount"] <= 50):
            errs.append("scroll: amount must be an integer 1..50")
    elif op == "set_window":
        if "where" in obj and obj["where"] not in WINDOW_PLACES:
            errs.append(f"set_window: where must be one of {', '.join(WINDOW_PLACES)}")
    elif op == "wait":
        if "ms" in obj and (not _is_int(obj["ms"]) or not 0 <= obj["ms"] <= 5000):
            errs.append("wait: ms must be an integer 0..5000")
    elif op == "ask":
        if "question" in obj and (not isinstance(obj["question"], str) or not obj["question"].strip()):
            errs.append("ask: question must be a non-empty string")
    return errs


@dataclass(frozen=True)
class Action:
    op: str
    args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"op": self.op, **self.args}

    @classmethod
    def from_dict(cls, d: dict) -> "Action":
        d = dict(d)
        op = d.pop("op")
        return cls(op=op, args=d)

    def validate(self) -> list[str]:
        return validate_action(self.to_dict())


def action_json_schema() -> dict:
    """A minimal JSON schema hint for constrained decoding / docs.

    It is intentionally permissive about *which* op (a oneOf over the specs);
    strict argument validation still happens in `validate_action`.
    """
    import copy

    one_of = []
    for op, (required, optional) in ACTION_SPECS.items():
        props: dict[str, Any] = {"op": {"const": op}}
        for k in sorted(required | optional):
            if k in ("amount", "count", "ms"):
                props[k] = {"type": "integer"}
            else:
                props[k] = {"type": "string"}
        one_of.append(
            {
                "type": "object",
                "properties": props,
                "required": ["op", *sorted(required)],
                "additionalProperties": False,
            }
        )
    return copy.deepcopy({"$schema": "https://json-schema.org/draft/2020-12/schema", "oneOf": one_of})


# ---------------------------------------------------------------------------
# World events & deltas (tide.event.v0 / tide.delta.v0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LedgerEvent:
    """One line of the append-only causal log.

    `cause` is how a reader tells our own action apart from an external event
    (a user click and our click look the same without it).
    """

    rev: int
    t_ms: int
    source: str
    app: str
    what: str
    before_hash: str
    after_hash: str
    cause: str
    key: str | None = None
    schema: str = EVENT_SCHEMA

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "rev": self.rev,
            "t_ms": self.t_ms,
            "source": self.source,
            "app": self.app,
            "what": self.what,
            "before_hash": self.before_hash,
            "after_hash": self.after_hash,
            "cause": self.cause,
            "key": self.key,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LedgerEvent":
        return cls(
            rev=int(d["rev"]),
            t_ms=int(d.get("t_ms", 0)),
            source=str(d.get("source", "")),
            app=str(d.get("app", "")),
            what=str(d.get("what", "")),
            before_hash=str(d.get("before_hash", "")),
            after_hash=str(d.get("after_hash", "")),
            cause=str(d.get("cause", "")),
            key=d.get("key"),
            schema=str(d.get("schema", EVENT_SCHEMA)),
        )


# ---------------------------------------------------------------------------
# Action DAG plans (tide.plan.v0)
# ---------------------------------------------------------------------------

_PLAN_TOP_KEYS = frozenset({
    "schema", "rev", "nodes", "confidence", "notes",
    # additive round-8 gate metadata (no schema break)
    "planner_source", "gate_confidence", "gate_margin",
})
_PLAN_NODE_KEYS = frozenset({"id", "action", "deps", "key", "optional", "risk", "expect"})


def validate_plan_dict(obj: Any) -> list[str]:
    """Validate a ``tide.plan.v0`` JSON dict.  Returns [] when valid."""
    if not isinstance(obj, dict):
        return ["plan must be a JSON object"]
    errs: list[str] = []
    unknown = set(obj) - _PLAN_TOP_KEYS
    if unknown:
        errs.append(f"unknown top-level keys {sorted(unknown)}")
    if "schema" in obj and obj["schema"] != PLAN_SCHEMA:
        errs.append(f"schema must be {PLAN_SCHEMA!r}")
    if "rev" in obj and (not _is_int(obj["rev"]) or obj["rev"] < 0):
        errs.append("rev must be a non-negative integer")
    if "confidence" in obj:
        c = obj["confidence"]
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not 0.0 <= float(c) <= 1.0:
            errs.append("confidence must be a number in [0.0, 1.0]")
    if "notes" in obj and obj["notes"] is not None and not isinstance(obj["notes"], str):
        errs.append("notes must be a string")
    if "planner_source" in obj and obj["planner_source"] is not None \
            and not isinstance(obj["planner_source"], str):
        errs.append("planner_source must be a string")
    for key in ("gate_confidence", "gate_margin"):
        if key in obj and obj[key] is not None:
            val = obj[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)) \
                    or not 0.0 <= float(val) <= 1.0:
                errs.append(f"{key} must be a number in [0.0, 1.0]")
    nodes = obj.get("nodes")
    if not isinstance(nodes, list):
        errs.append("nodes must be a list")
        return errs
    if not nodes:
        errs.append("nodes must be a non-empty list")
        return errs

    ids: list[str] = []
    good_ids: set[str] = set()
    for i, node in enumerate(nodes):
        if not isinstance(node, dict):
            errs.append(f"node {i} must be an object")
            continue
        nid = node.get("id")
        if not isinstance(nid, str) or not nid.strip():
            errs.append(f"node {i}: id must be a non-empty string")
        elif nid in good_ids:
            errs.append(f"duplicate node id {nid!r}")
        else:
            good_ids.add(nid)
            ids.append(nid)
        nu = set(node) - _PLAN_NODE_KEYS
        if nu:
            errs.append(f"node {nid!r}: unknown keys {sorted(nu)}")
        if "action" not in node:
            errs.append(f"node {nid!r}: missing action")
        else:
            aerrs = validate_action(node["action"])
            for ae in aerrs:
                errs.append(f"node {nid!r}: action: {ae}")
        deps = node.get("deps", [])
        if deps is None:
            deps = []
        if not isinstance(deps, list) or any(not isinstance(d, str) for d in deps):
            errs.append(f"node {nid!r}: deps must be a list of strings")
        else:
            for d in deps:
                if d == nid:
                    errs.append(f"node {nid!r}: depends on itself")
        if "optional" in node and not isinstance(node["optional"], bool):
            errs.append(f"node {nid!r}: optional must be a bool")
        if "risk" in node and node["risk"] not in RISK_CLASSES:
            errs.append(f"node {nid!r}: risk must be one of {', '.join(RISK_CLASSES)}")
        if "key" in node and node["key"] is not None and not isinstance(node["key"], str):
            errs.append(f"node {nid!r}: key must be a string or null")
        if "expect" in node and node["expect"] is not None and not isinstance(node["expect"], dict):
            errs.append(f"node {nid!r}: expect must be an object or null")

    # unknown / self dependencies (checked against the full id set)
    for node in nodes:
        if not isinstance(node, dict):
            continue
        nid = node.get("id")
        deps = node.get("deps", [])
        if isinstance(deps, list):
            for d in deps:
                if isinstance(d, str) and d not in good_ids:
                    errs.append(f"node {nid!r}: unknown dependency {d!r}")

    # Kahn's algorithm for cycles
    adj: dict[str, list[str]] = {i: [] for i in good_ids}
    indeg: dict[str, int] = {i: 0 for i in good_ids}
    for node in nodes:
        if not isinstance(node, dict):
            continue
        nid = node.get("id")
        if nid not in good_ids:
            continue
        deps = node.get("deps", [])
        if isinstance(deps, list):
            for d in deps:
                if isinstance(d, str) and d in good_ids and d != nid:
                    adj[d].append(nid)
                    indeg[nid] += 1
    stack = [i for i, v in indeg.items() if v == 0]
    seen = 0
    while stack:
        cur = stack.pop()
        seen += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                stack.append(nxt)
    if seen != len(good_ids):
        errs.append("dependency cycle")
    return errs


def plan_json_schema() -> dict:
    """Draft 2020-12 JSON Schema for ``tide.plan.v0`` (for constrained decoding / SFT)."""
    import copy

    action = copy.deepcopy(action_json_schema())
    action.pop("$schema", None)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://tide.test/schema/tide.plan.v0.json",
        "title": "Tide action-DAG plan v0",
        "type": "object",
        "additionalProperties": False,
        "required": ["schema", "nodes"],
        "properties": {
            "schema": {"const": PLAN_SCHEMA},
            "rev": {"type": "integer", "minimum": 0},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "notes": {"type": "string"},
            "nodes": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "action"],
                    "properties": {
                        "id": {"type": "string", "minLength": 1},
                        "action": {"$ref": "#/$defs/action"},
                        "deps": {"type": "array", "items": {"type": "string"}},
                        "key": {"type": ["string", "null"]},
                        "optional": {"type": "boolean"},
                        "risk": {"enum": list(RISK_CLASSES)},
                        "expect": {"type": ["object", "null"]},
                    },
                },
            },
        },
        "$defs": {"action": action},
    }


# ---------------------------------------------------------------------------
# Outcome
# ---------------------------------------------------------------------------


@dataclass
class Outcome:
    ok: bool
    verified: bool
    effect: str = ""
    state_hash: str = ""
    latency_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "verified": self.verified,
            "effect": self.effect,
            "state_hash": self.state_hash,
            "latency_ms": self.latency_ms,
            "error": self.error,
        }


__all__ = [
    "SCHEMA",
    "ACTION_SCHEMA",
    "PLAN_SCHEMA",
    "DELTA_SCHEMA",
    "EVENT_SCHEMA",
    "RECEIPT_SCHEMA",
    "RISK_CLASSES",
    "SCHEMA_VERSION",
    "digest",
    "stable_id",
    "Element",
    "Window",
    "State",
    "state_digest",
    "ACTION_SPECS",
    "OPS",
    "WINDOW_PLACES",
    "validate_action",
    "Action",
    "action_json_schema",
    "LedgerEvent",
    "validate_plan_dict",
    "plan_json_schema",
    "Outcome",
]
