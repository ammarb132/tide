"""tide.speculate — streaming-partial speculation with verified undo receipts.

Round 6 / Sprint 5.  Pure stdlib at import time.

Two tiers:

``prep``
    During speech, run the normal planner against a read-only hypothesis and
    pre-map every node.  Nothing is dispatched.  A matching final reuses the
    prepared plan; a changed hypothesis/revision/epoch discards it.

``pre_exec``
    In addition to ``prep``, execute only the small allowlist of reversible or
    read-like actions (focus, scroll, set-window, open) after confidence and
    stable-partial thresholds are met.  Every executed node must have a
    computed inverse and a verified post-state.  Destructive / text-entry /
    click / press / undo / ask / wait / done are never speculative.

Safety invariants:

* dry-run (``live=False``) downgrades ``pre_exec`` to ``prep`` and dispatches
  zero calls;
* every speculative dispatch is ingested with ``cause=speculate:<node_id>``;
* every inverse dispatch is ingested with ``cause=speculate_undo:<node_id>``
  in strict LIFO order;
* an external change on the same key is never clobbered (the undo receipt is
  ``skipped_external_change``);
* rollback never quits an app — a cold ``open_app`` rollback refocuses the
  prior app and honestly reports ``exact_restore=False``.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any

from .drift_engine import CallResult, MappedAction, map_action
from .live import NodeReceipt, detect_destructive_intent
from .protocol import Outcome, state_digest, validate_action, validate_plan_dict
from .schedule import Node, plan_from_dict
from .sim import GEOMETRY

__all__ = [
    "SPECULATION_MODES",
    "SPECULATIVE_PRE_EXEC_OPS",
    "NEVER_SPECULATE_OPS",
    "SpeculationPolicy",
    "UndoReceipt",
    "PreparedPlan",
    "SpeculatedNode",
    "SpeculationSummary",
    "compute_inverse_action",
    "classify_node_speculation",
    "Speculator",
    "MultiAppTransport",
]

SPECULATION_MODES = ("off", "prep", "pre_exec")
SPECULATIVE_PRE_EXEC_OPS = frozenset({"focus_window", "scroll", "set_window", "open_app"})
NEVER_SPECULATE_OPS = frozenset({"type", "press", "click", "undo", "ask", "wait", "done"})


@dataclass(frozen=True)
class SpeculationPolicy:
    mode: str = "off"
    min_conf: float = 0.85
    min_stable_partials: int = 2
    max_speculative_nodes: int = 2
    allow_open_app_launch: bool = True

    def __post_init__(self) -> None:
        if self.mode not in SPECULATION_MODES:
            raise ValueError(f"mode must be one of {SPECULATION_MODES}, got {self.mode!r}")
        try:
            conf = float(self.min_conf)
        except (TypeError, ValueError) as e:
            raise ValueError("min_conf must be a number in [0, 1]") from e
        if not 0.0 <= conf <= 1.0:
            raise ValueError("min_conf must be in [0, 1]")
        try:
            stable = int(self.min_stable_partials)
            cap = int(self.max_speculative_nodes)
        except (TypeError, ValueError) as e:
            raise ValueError("min_stable_partials/max_speculative_nodes must be integers") from e
        if isinstance(self.min_stable_partials, bool) or isinstance(self.max_speculative_nodes, bool):
            raise ValueError("min_stable_partials/max_speculative_nodes must be integers")
        if stable < 1:
            raise ValueError("min_stable_partials must be >= 1")
        if cap < 1:
            raise ValueError("max_speculative_nodes must be >= 1")
        object.__setattr__(self, "min_conf", conf)
        object.__setattr__(self, "min_stable_partials", stable)
        object.__setattr__(self, "max_speculative_nodes", cap)
        object.__setattr__(self, "allow_open_app_launch", bool(self.allow_open_app_launch))


@dataclass
class UndoReceipt:
    node_id: str
    op: str
    key: str | None
    action: dict
    inverse_action: dict | None
    reason: str
    status: str
    ok: bool
    verified: bool
    exact_restore: bool
    before_hash: str
    spec_after_hash: str
    undo_after_hash: str
    spec_rev: int | None
    undo_rev: int | None
    elapsed_ms: float
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "op": self.op,
            "key": self.key,
            "action": copy.deepcopy(self.action),
            "inverse_action": copy.deepcopy(self.inverse_action),
            "reason": self.reason,
            "status": self.status,
            "ok": bool(self.ok),
            "verified": bool(self.verified),
            "exact_restore": bool(self.exact_restore),
            "before_hash": self.before_hash,
            "spec_after_hash": self.spec_after_hash,
            "undo_after_hash": self.undo_after_hash,
            "spec_rev": self.spec_rev,
            "undo_rev": self.undo_rev,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "error": self.error,
        }


@dataclass
class PreparedPlan:
    utterance_norm: str
    utterance_raw: str
    plan: dict
    source: str | None
    plan_digest: str
    plan_rev: int
    state_hash: str
    epoch: int
    prepared_at: float
    mapped_by_node: dict[str, MappedAction] = field(default_factory=dict)
    eligibility_by_node: dict[str, dict] = field(default_factory=dict)


@dataclass
class SpeculatedNode:
    node: Node
    canonical_sig: tuple
    receipt: NodeReceipt
    inverse_action: dict
    exact_restore_expected: bool
    before_hash: str
    after_hash: str
    base_rev: int
    spec_rev: int
    key: str | None
    first_effect_t0: float


@dataclass
class SpeculationSummary:
    mode: str = "off"
    configured_mode: str = "off"
    dry_run_downgraded: bool = False
    outcome: str = "none"
    prep_hits: int = 0
    prep_discards: int = 0
    pre_executed: int = 0
    adopted_nodes: list[str] = field(default_factory=list)
    undone_nodes: list[str] = field(default_factory=list)
    blocked_nodes: list[dict] = field(default_factory=list)
    undo_receipts: list[UndoReceipt] = field(default_factory=list)
    first_effect_lead_ms: float | None = None
    commit_to_first_effect_ms: float | None = None
    applied_nodes: list[dict] = field(default_factory=list)
    dispatched_now: int = 0
    prepared: bool = False
    # Round 12 additive: last streaming-intent trigger (omitted when None so
    # every pre-Round-12 snapshot stays byte-identical).
    intent_trigger: str | None = None
    # Round 14 additive: world-model undo advisories (omitted when None).
    world_undo_advisory: list[dict] | None = None

    def to_dict(self) -> dict:
        out_dict = {
            "mode": self.mode,
            "configured_mode": self.configured_mode,
            "dry_run_downgraded": bool(self.dry_run_downgraded),
            "outcome": self.outcome,
            "prep_hits": int(self.prep_hits),
            "prep_discards": int(self.prep_discards),
            "pre_executed": int(self.pre_executed),
            "adopted_nodes": list(self.adopted_nodes),
            "undone_nodes": list(self.undone_nodes),
            "blocked_nodes": copy.deepcopy(self.blocked_nodes),
            "undo_receipts": [r.to_dict() for r in self.undo_receipts],
            "first_effect_lead_ms": (
                None if self.first_effect_lead_ms is None else round(float(self.first_effect_lead_ms), 3)
            ),
            "commit_to_first_effect_ms": (
                None if self.commit_to_first_effect_ms is None else round(float(self.commit_to_first_effect_ms), 3)
            ),
            "applied_nodes": copy.deepcopy(self.applied_nodes),
            "dispatched_now": int(self.dispatched_now),
            "prepared": bool(self.prepared),
        }
        if self.intent_trigger is not None:
            out_dict["intent_trigger"] = str(self.intent_trigger)
        if self.world_undo_advisory is not None:
            out_dict["world_undo_advisory"] = copy.deepcopy(self.world_undo_advisory)
        return out_dict


def _norm_action(action: dict) -> dict:
    """Canonical, JSON-safe action for prefix comparison (never mutates input)."""
    try:
        out = copy.deepcopy(action)
    except Exception:
        out = dict(action or {})
    if not isinstance(out, dict):
        return {"op": str(out)}
    op = str(out.get("op", ""))
    for field in ("app", "direction", "where", "key", "element_id", "button"):
        if isinstance(out.get(field), str):
            out[field] = out[field].strip().lower()
    return out


def _canonical_sig(node: Node) -> tuple:
    action = node.action if isinstance(node.action, dict) else {}
    key = node.key
    if isinstance(key, str):
        key = key.strip().lower()
    return (
        str(action.get("op", "")),
        json.dumps(_norm_action(action), sort_keys=True, separators=(",", ":"), ensure_ascii=False),
        key,
    )


def _plan_digest(plan: Any) -> str:
    blob = json.dumps(plan, sort_keys=True, separators=(",", ":"), default=str)
    return state_digest({"plan": blob})


def _geometry_where(bounds: Any) -> str | None:
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
        return None
    try:
        b = tuple(int(round(float(v))) for v in bounds)
    except (TypeError, ValueError):
        return None
    for where, geo in GEOMETRY.items():
        if tuple(int(round(float(v))) for v in geo) == b:
            return where
    return None


def _active_window_bounds(before_state: dict) -> Any:
    win = before_state.get("window")
    if isinstance(win, dict):
        if win.get("focused", True) and win.get("bounds") is not None:
            return win.get("bounds")
    active = str(before_state.get("app") or "").strip().lower()
    windows = before_state.get("windows")
    if isinstance(windows, list):
        for w in windows:
            if not isinstance(w, dict):
                continue
            if w.get("focused") is True:
                return w.get("bounds")
        for w in windows:
            if isinstance(w, dict) and str(w.get("app") or "").strip().lower() == active:
                return w.get("bounds")
    if isinstance(win, dict) and win.get("bounds") is not None:
        return win.get("bounds")
    return None


def compute_inverse_action(
    action: dict, before_state: dict, *, allow_open_app_launch: bool = True
) -> tuple[dict | None, bool, str | None]:
    """Return ``(inverse_action, exact_restore_expected, block_reason)``.

    Pure and stdlib-only.  A non-None inverse is a promise that the action is
    eligible for speculative execution; it is not a promise of exact restore
    for a cold ``open_app`` (that rollback only refocuses the prior app).
    """
    if not isinstance(action, dict):
        return None, False, "action must be a dict"
    before_state = before_state if isinstance(before_state, dict) else {}
    op = str(action.get("op", ""))
    if op == "scroll":
        direction = action.get("direction")
        if direction not in ("up", "down"):
            return None, False, f"op 'scroll' has unknown direction {direction!r}"
        try:
            amount = int(action.get("amount", 1))
        except (TypeError, ValueError):
            return None, False, "scroll amount must be an integer"
        if amount < 1:
            return None, False, "scroll amount must be >= 1"
        try:
            current = int(before_state.get("scroll", 0) or 0)
        except (TypeError, ValueError):
            current = 0
        if direction == "up" and current <= 0:
            return None, False, "scroll already at top"
        inverse = {"op": "scroll", "direction": "up" if direction == "down" else "down", "amount": amount}
        return inverse, True, None

    if op == "focus_window":
        if action.get("title"):
            return None, False, "focus_window with a title is not mapped"
        target = str(action.get("app") or "").strip()
        prev_app = str(before_state.get("app") or "").strip()
        if not target:
            return None, False, "focus_window needs an app"
        if not prev_app:
            return None, False, "cannot determine prior app for undo"
        if prev_app.lower() == target.lower():
            return None, False, "window already focused"
        return {"op": "focus_window", "app": prev_app}, True, None

    if op == "set_window":
        where = action.get("where")
        prev_where = _geometry_where(_active_window_bounds(before_state))
        if prev_where is None:
            return None, False, "cannot determine prior window placement for undo"
        if prev_where == where:
            return None, False, "window already at target placement"
        return {"op": "set_window", "where": prev_where}, True, None

    if op == "open_app":
        target = str(action.get("app") or "").strip()
        prev_app = str(before_state.get("app") or "").strip()
        if not target:
            return None, False, "open_app needs an app"
        if not prev_app:
            return None, False, "cannot determine prior app for undo"
        if prev_app.lower() == target.lower():
            return None, False, "app is already active"
        already_open = False
        windows = before_state.get("windows")
        if isinstance(windows, list):
            for w in windows:
                if isinstance(w, dict) and str(w.get("app") or "").strip().lower() == target.lower():
                    already_open = True
                    break
        if already_open:
            return {"op": "focus_window", "app": prev_app}, True, None
        if not allow_open_app_launch:
            return None, False, "cold open_app launch disabled for pre-exec"
        # Never quit on rollback: refocusing the prior app leaves the cold app open.
        return {"op": "focus_window", "app": prev_app}, False, None

    return None, False, f"op {op!r} is never speculative"


def _classify_node(
    node: Node, before_state: dict, *, policy: SpeculationPolicy, utterance_text: str = ""
) -> tuple[str, dict | None, bool, str]:
    reason = detect_destructive_intent(utterance_text)
    if reason is not None:
        return "blocked", None, False, reason
    if node.risk == "destructive":
        return "blocked", None, False, "destructive risk is never speculative"
    action = node.action if isinstance(node.action, dict) else {}
    errs = validate_action(action)
    if errs:
        return "blocked", None, False, "invalid action: " + "; ".join(errs)
    op = str(action.get("op", ""))
    if op in NEVER_SPECULATE_OPS:
        # Secure/disabled/missing click targets and raw coordinates must be
        # reported as blocked, not merely non-speculative.
        if op in ("click", "type", "press", "undo"):
            mapped = map_action(action, before_state)
            if not mapped.ok:
                return "blocked", None, False, mapped.error or "unmappable action"
        if op == "ask":
            return "blocked", None, False, "op 'ask' is never speculative"
        return "prep_only", None, False, f"op {op!r} is never speculative"
    mapped = map_action(action, before_state)
    if not mapped.ok:
        return "blocked", None, False, mapped.error or "unmappable action"
    if op in SPECULATIVE_PRE_EXEC_OPS:
        inverse, exact, why = compute_inverse_action(
            action,
            before_state,
            allow_open_app_launch=policy.allow_open_app_launch,
        )
        if inverse is not None:
            return "pre_exec", inverse, exact, "eligible"
        return "prep_only", None, False, why or "no safe inverse"
    return "prep_only", None, False, f"op {op!r} is not in the speculative allowlist"


def classify_node_speculation(
    node: Node, before_state: dict, *, policy: SpeculationPolicy, utterance_text: str = ""
) -> tuple[str, dict | None, bool, str]:
    """Classify one plan node: pre_exec (with inverse), prep_only, or blocked."""
    if not isinstance(node, Node):
        if isinstance(node, dict):
            payload = {
                "schema": "tide.plan.v0",
                "nodes": [node],
                "confidence": 1.0,
            }
            errs = validate_plan_dict(payload)
            if errs:
                return "blocked", None, False, "invalid action: " + "; ".join(errs)
            node = plan_from_dict(payload)[0]
        else:
            return "blocked", None, False, "node must be a schedule.Node"
    return _classify_node(node, before_state, policy=policy, utterance_text=utterance_text)


class Speculator:
    """Per-utterance two-tier speculation state machine and undo journal."""

    def __init__(self, policy: SpeculationPolicy | None = None, *,
                 world_model: Any = None, world_model_gate: bool = False):
        self.policy = policy if policy is not None else SpeculationPolicy()
        if self.policy.mode not in SPECULATION_MODES:
            raise ValueError(f"unknown speculation mode {self.policy.mode!r}")
        self._world_model = world_model
        self._world_model_gate = bool(world_model_gate)
        self._world_advisories: list[dict] = []
        self.utterance_id: str | None = None
        self.base_state: dict | None = None
        self.base_rev: int = 0
        self.base_epoch: int = 0
        self.prepared: PreparedPlan | None = None
        self.applied: list[SpeculatedNode] = []
        self.undo_receipts: list[UndoReceipt] = []
        self.own_revs: set[int] = set()
        self.prep_hits: int = 0
        self.prep_discards: int = 0
        self.pre_executed: int = 0
        self.blocked_nodes: list[dict] = []
        self._adopted_nodes: list[str] = []
        self._undone_nodes: list[str] = []
        self.dry_run_downgraded: bool = False
        self._intent_trigger: str | None = None

    # -- state helpers -------------------------------------------------------
    def _clear_turn(self, *, clear_dry_run: bool = False) -> None:
        self.utterance_id = None
        self.base_state = None
        self.base_rev = 0
        self.base_epoch = 0
        self.prepared = None
        self.applied = []
        self.undo_receipts = []
        self.own_revs = set()
        self.prep_hits = 0
        self.prep_discards = 0
        self.pre_executed = 0
        self.blocked_nodes = []
        self._adopted_nodes = []
        self._undone_nodes = []
        self._intent_trigger = None
        self._world_advisories = []
        if clear_dry_run:
            self.dry_run_downgraded = False

    def _begin_utterance(self, uid: str | None, state: dict, ledger, cancel_epoch) -> None:
        uid = uid or ""
        if self.utterance_id is None:
            self.utterance_id = uid
            self.base_state = copy.deepcopy(state)
            self.base_rev = int(getattr(ledger, "rev", 0))
            self.base_epoch = int(getattr(cancel_epoch, "epoch", 0))
            return
        if self.utterance_id != uid:
            self._clear_turn()
            self.utterance_id = uid
            self.base_state = copy.deepcopy(state)
            self.base_rev = int(getattr(ledger, "rev", 0))
            self.base_epoch = int(getattr(cancel_epoch, "epoch", 0))

    def has_active(self) -> bool:
        return bool(
            self.prepared is not None
            or self.applied
            or self.utterance_id is not None
            or self.undo_receipts
        )

    def planning_state(self, uid: str, state: dict) -> dict:
        if self.utterance_id is not None and self.utterance_id == (uid or "") and self.base_state is not None:
            return copy.deepcopy(self.base_state)
        return state

    def _summary(
        self,
        outcome: str,
        *,
        first_effect_t0: float | None = None,
        commit_t0: float | None = None,
        dispatched_now: int = 0,
    ) -> SpeculationSummary:
        effective = "prep" if (self.policy.mode == "pre_exec" and self.dry_run_downgraded) else self.policy.mode
        lead = None
        c2e = None
        if first_effect_t0 is not None:
            if commit_t0 is not None:
                lead = round(max(0.0, (commit_t0 - first_effect_t0) * 1000.0), 3)
            c2e = 0.0
        s = SpeculationSummary(
            mode=effective,
            configured_mode=self.policy.mode,
            dry_run_downgraded=bool(self.dry_run_downgraded),
            outcome=outcome,
            prep_hits=self.prep_hits,
            prep_discards=self.prep_discards,
            pre_executed=self.pre_executed,
            adopted_nodes=list(self._adopted_nodes),
            undone_nodes=list(self._undone_nodes),
            blocked_nodes=copy.deepcopy(self.blocked_nodes),
            undo_receipts=list(self.undo_receipts),
            first_effect_lead_ms=lead,
            commit_to_first_effect_ms=c2e,
            applied_nodes=[
                {
                    "id": a.node.id,
                    "op": str(a.node.action.get("op", "")),
                    "key": a.key,
                    "spec_rev": a.spec_rev,
                    "exact_restore_expected": bool(a.exact_restore_expected),
                }
                for a in self.applied
            ],
            dispatched_now=int(dispatched_now),
            prepared=self.prepared is not None,
            intent_trigger=self._intent_trigger,
            world_undo_advisory=(
                list(self._world_advisories) if self._world_model is not None else None
            ),
        )
        return s

    def _world_advisory(self, node: Node, state: dict, ledger) -> dict | None:
        """Compact world-model undo advisory for one candidate pre-exec node.

        Exceptions and malformed predictions are swallowed: the world model is
        advisory and may only tighten (downgrade) speculation, never allow it.
        """
        wm = self._world_model
        if wm is None:
            return None
        try:
            ctx = None
            try:
                from .candidates import ledger_context_from_ledger
                ctx = ledger_context_from_ledger(ledger)
            except Exception:
                ctx = None
            pred = wm.predict_undo_consequence(
                state, node.action, ledger_ctx=ctx, actor_key=node.key,
            )
            ucls = str(getattr(pred, "undo_class", "") or "")
            if not ucls:
                return None
            return {
                "node_id": str(node.id),
                "op": str(node.action.get("op", "") if isinstance(node.action, dict) else ""),
                "undo_class": ucls,
                "p_exact_undo": round(float(getattr(pred, "p_exact_undo", 0.0) or 0.0), 6),
                "p_reversible": round(float(getattr(pred, "p_reversible", 0.0) or 0.0), 6),
                "p_external_interference": round(
                    float(getattr(pred, "p_external_interference", 0.0) or 0.0), 6),
                "rollback_consequences": list(
                    getattr(pred, "rollback_consequences", []) or []),
            }
        except Exception:
            return None

    @staticmethod
    def _call_plan(plan_fn, text: str, state: dict):
        res = plan_fn(text, state)
        if isinstance(res, tuple) and len(res) == 2:
            plan, source = res
        else:
            plan, source = res, None
        return plan, source

    @staticmethod
    def _plan_nodes(plan: Any) -> tuple[list[Node], list[str]]:
        if not isinstance(plan, dict):
            return [], ["plan must be a JSON object"]
        errs = validate_plan_dict(plan)
        if errs:
            return [], errs
        awaitable = plan_from_dict(plan)
        return list(awaitable), []

    @staticmethod
    def _plan_safety(utterance: str, plan: Any, errs: list[str]) -> tuple[str | None, bool]:
        rc = detect_destructive_intent(utterance)
        if rc is not None:
            return rc, True
        if errs:
            return "; ".join(errs), False
        nodes = plan.get("nodes") if isinstance(plan, dict) else None
        if not isinstance(nodes, list):
            return "plan has no nodes", False
        for raw in nodes:
            if not isinstance(raw, dict):
                return "invalid plan node", False
            if str(raw.get("risk", "reversible")) == "destructive":
                return "destructive risk is never speculative", True
            action = raw.get("action")
            if isinstance(action, dict) and action.get("op") == "ask":
                return "plan contains ask", False
        return None, False

    def _make_prepared(
        self,
        *,
        utterance: str,
        plan: dict,
        source: str | None,
        state: dict,
        state_hash: str,
        epoch: int,
    ) -> PreparedPlan:
        nodes, _errs = self._plan_nodes(plan)
        mapped: dict[str, MappedAction] = {}
        eligibility: dict[str, dict] = {}
        for n in nodes:
            m = map_action(n.action, state)
            if m.ok:
                mapped[n.id] = m
            kind, inv, exact, reason = _classify_node(n, state, policy=self.policy, utterance_text=utterance)
            eligibility[n.id] = {
                "kind": kind,
                "inverse_action": inv,
                "exact_restore_expected": exact,
                "reason": reason,
            }
        p = copy.deepcopy(plan)
        if isinstance(p, dict):
            p["rev"] = int(self.base_rev)
        return PreparedPlan(
            utterance_norm=_norm_utterance(utterance),
            utterance_raw=utterance,
            plan=p,
            source=source,
            plan_digest=_plan_digest(p),
            plan_rev=int(self.base_rev),
            state_hash=state_hash,
            epoch=int(epoch),
            prepared_at=time.perf_counter(),
            mapped_by_node=mapped,
            eligibility_by_node=eligibility,
        )

    def _block(self, node_id: str | None, op: str | None, reason: str, kind: str = "blocked") -> None:
        self.blocked_nodes.append({"id": node_id, "op": op, "reason": reason, "kind": kind})

    def _external_changed(self, entry: SpeculatedNode, ledger) -> bool:
        """Whether an external event touched this node's key since speculation.

        ``Ledger.ingest_snapshot`` bumps the active app's key as well as any
        explicit ``key=``.  A snapshot for an unrelated app can therefore move
        ``key_rev(active_app)`` without the app's own state changing.  Prefer
        the event's explicit key/app attribution; fall back to a synthetic
        ``key_rev`` bump only when no event explains it.
        """
        if entry.key is None:
            return False
        key = str(entry.key).strip().lower()
        events = []
        try:
            events = list(ledger.events(entry.spec_rev))
        except Exception:
            events = []
        for ev in events:
            rev = ev.get("rev")
            if rev in self.own_revs:
                continue
            cause = str(ev.get("cause", "") or "")
            if cause.startswith("speculate") or cause.startswith("action:"):
                continue
            ev_key = ev.get("key")
            if ev_key is not None:
                if str(ev_key).strip().lower() == key:
                    return True
                continue
            ev_app = ev.get("app")
            if ev_app is not None and str(ev_app).strip().lower() == key:
                return True
        kr = ledger.key_rev(entry.key)
        if kr != entry.spec_rev and kr not in self.own_revs:
            # If an explicit event at this revision named a different key, this
            # is just the ledger's automatic active-app bump.
            for ev in events:
                if ev.get("rev") == kr:
                    ev_key = ev.get("key")
                    if ev_key is not None and str(ev_key).strip().lower() != key:
                        return False
                    if ev.get("rev") in self.own_revs:
                        return False
                    return True
            # Synthetic/off-ledger key_rev mutation with no event trail.
            return True
        return False

    def _effective_outcome_for_plan(self, plan: Any, errs: list[str]) -> str:
        # A direct refusal (destructive/ask) is "blocked" even without an undo.
        nodes = plan.get("nodes") if isinstance(plan, dict) else None
        if isinstance(nodes, list) and nodes:
            for raw in nodes:
                if not isinstance(raw, dict):
                    continue
                if str(raw.get("risk", "reversible")) == "destructive":
                    return "blocked"
                action = raw.get("action")
                if isinstance(action, dict) and action.get("op") == "ask":
                    return "blocked"
        return "none"

    # -- Tier 1 / Tier 2: partials ------------------------------------------
    def on_partial(
        self,
        chunk,
        partial_res: dict,
        state: dict,
        *,
        ledger,
        executor,
        cancel_epoch,
        live: bool,
        clock=None,
        intent_decision: dict | None = None,
    ) -> dict:
        self._intent_trigger = None
        if self.policy.mode == "off":
            return {"action": "off", "dispatched_now": 0, "speculation": None}
        if intent_decision is None and isinstance(partial_res, dict):
            maybe = partial_res.get("stream_intent")
            if isinstance(maybe, dict):
                intent_decision = maybe
        intent_present = isinstance(intent_decision, dict)
        if intent_present:
            self._intent_trigger = str(intent_decision.get("trigger", "wait") or "wait")
        if self.policy.mode == "pre_exec" and not live:
            self.dry_run_downgraded = True

        uid = str(getattr(chunk, "utterance_id", "") or "")
        text = str(getattr(chunk, "text", "") or "")
        if intent_present and self._intent_trigger in ("refuse", "cancel"):
            rollback_reason = "safety_guard" if self._intent_trigger == "refuse" else "cancelled"
            receipts: list[UndoReceipt] = []
            if self.applied:
                receipts = self.rollback_all(
                    rollback_reason, ledger=ledger, executor=executor, live=live
                )
            self.prepared = None
            self._block(None, None, f"stream_intent:{self._intent_trigger}")
            summary = self._summary("blocked", dispatched_now=0)
            out = {
                "action": "blocked",
                "dispatched_now": 0,
                "speculation": summary.to_dict(),
            }
            if receipts:
                out["undo_receipts"] = list(receipts)
            return out
        if intent_present and self._intent_trigger == "wait":
            self._block(None, None, "stream_intent:wait_below_threshold", kind="gate")
            summary = self._summary("none", dispatched_now=0)
            return {
                "action": "prep_gated",
                "dispatched_now": 0,
                "speculation": summary.to_dict(),
                "applied": [a.node.id for a in self.applied],
            }
        self._begin_utterance(uid, state, ledger, cancel_epoch)
        plan = partial_res.get("hypothesis_plan") if isinstance(partial_res, dict) else None
        source = partial_res.get("source") if isinstance(partial_res, dict) else None
        errs = []
        if isinstance(partial_res, dict) and partial_res.get("error"):
            errs = [str(partial_res["error"])]
        elif not isinstance(plan, dict):
            errs = ["hypothesis plan is not a dict"]
        else:
            errs = validate_plan_dict(plan)
        unsafe_reason, is_safety = self._plan_safety(text, plan if not errs else None, errs)
        if unsafe_reason is not None:
            if self.applied:
                self.rollback_all(
                    "safety_guard" if is_safety else "hypothesis_changed",
                    ledger=ledger,
                    executor=executor,
                    live=live,
                )
            self.prepared = None
            self._block(None, None, unsafe_reason)
            summary = self._summary("blocked", dispatched_now=0)
            return {
                "action": "blocked",
                "dispatched_now": 0,
                "speculation": summary.to_dict(),
            }

        nodes, _ = self._plan_nodes(plan)
        state_hash = state_digest(self.base_state if self.base_state is not None else state)
        prepared = self._make_prepared(
            utterance=text,
            plan=plan,
            source=source,
            state=self.base_state if self.base_state is not None else state,
            state_hash=state_hash,
            epoch=int(getattr(cancel_epoch, "epoch", 0)),
        )
        self.prepared = prepared

        if self.policy.mode != "pre_exec":
            summary = self._summary("none", dispatched_now=0)
            return {"action": "prep", "dispatched_now": 0, "speculation": summary.to_dict()}

        if intent_present and self._intent_trigger == "prep":
            # Tier-1 only: reconcile any already-applied speculative prefix with
            # this hypothesis, but never dispatch new Tier-2 work.
            match = 0
            while (
                match < len(self.applied)
                and match < len(nodes)
                and self.applied[match].canonical_sig == _canonical_sig(nodes[match])
            ):
                self.applied[match].node = nodes[match]
                match += 1
            if match < len(self.applied):
                self.rollback_all(
                    "hypothesis_changed",
                    ledger=ledger,
                    executor=executor,
                    live=live,
                    count=len(self.applied) - match,
                )
            summary = self._summary("none", dispatched_now=0)
            return {
                "action": "prep",
                "dispatched_now": 0,
                "speculation": summary.to_dict(),
                "applied": [a.node.id for a in self.applied],
            }

        if not live:
            self.dry_run_downgraded = True
            summary = self._summary("none", dispatched_now=0)
            return {
                "action": "prep_dry_run_downgraded",
                "dispatched_now": 0,
                "speculation": summary.to_dict(),
            }

        conf = float(getattr(chunk, "conf", 1.0) or 0.0)
        stable = int(partial_res.get("stable_partials", 0) or 0) if isinstance(partial_res, dict) else 0
        if intent_present and self._intent_trigger == "pre_exec":
            intent_conf = float(intent_decision.get("confidence", 0.0) or 0.0)
            intent_stable = int(intent_decision.get("stable_count", 0) or 0)
            intent_safe = bool(intent_decision.get("safe_for_pre_exec", False))
            conf = min(conf, intent_conf)
            stable = max(stable, intent_stable)
            if not intent_safe or conf < self.policy.min_conf or stable < self.policy.min_stable_partials:
                self._block(
                    None,
                    None,
                    f"stream_intent: pre_exec gate safe={intent_safe} conf {conf:.3f} >= {self.policy.min_conf} "
                    f"stable {stable} >= {self.policy.min_stable_partials}",
                    kind="gate",
                )
                summary = self._summary("none", dispatched_now=0)
                return {
                    "action": "prep",
                    "dispatched_now": 0,
                    "speculation": summary.to_dict(),
                    "applied": [a.node.id for a in self.applied],
                }
        epoch_now = int(getattr(cancel_epoch, "epoch", 0))
        if epoch_now != self.base_epoch:
            if self.applied:
                self.rollback_all("cancelled", ledger=ledger, executor=executor, live=live)
            self.prepared = None
            self._block(None, None, "cancel epoch changed before speculative dispatch", kind="gate")
            summary = self._summary("blocked", dispatched_now=0)
            return {"action": "prep_gated", "dispatched_now": 0, "speculation": summary.to_dict()}
        if conf < self.policy.min_conf or stable < self.policy.min_stable_partials:
            self._block(
                None,
                None,
                f"gate: conf {conf:.3f} >= {self.policy.min_conf} and stable {stable} >= {self.policy.min_stable_partials}",
                kind="gate",
            )
            summary = self._summary("none", dispatched_now=0)
            return {"action": "prep_gated", "dispatched_now": 0, "speculation": summary.to_dict()}

        # Reconcile the already-applied prefix with this new hypothesis.
        match = 0
        while (
            match < len(self.applied)
            and match < len(nodes)
            and self.applied[match].canonical_sig == _canonical_sig(nodes[match])
        ):
            # Keep node ids aligned with the newest plan for dependency checks.
            self.applied[match].node = nodes[match]
            match += 1
        if match < len(self.applied):
            self.rollback_all(
                "hypothesis_changed",
                ledger=ledger,
                executor=executor,
                live=live,
                count=len(self.applied) - match,
            )

        executed_here = 0
        while (
            len(self.applied) < self.policy.max_speculative_nodes
            and len(self.applied) < len(nodes)
            and int(getattr(cancel_epoch, "epoch", 0)) == self.base_epoch
        ):
            idx = len(self.applied)
            node = nodes[idx]
            applied_ids = {a.node.id for a in self.applied}
            if not all(dep in applied_ids for dep in node.deps):
                break
            current_state = ledger.snapshot()
            kind, inverse, exact, reason = classify_node_speculation(
                node, current_state, policy=self.policy, utterance_text=text
            )
            if kind != "pre_exec" or inverse is None:
                self._block(node.id, str(node.action.get("op", "")), reason, kind=kind)
                self.prepared = prepared
                break
            # Round 14 additive: world-model undo advisory / conservative gate.
            # Runs only AFTER the existing allowlist/denylist/safety/inverse
            # checks above; it can never allow a node they rejected.
            if self._world_model is not None:
                advisory = self._world_advisory(node, current_state, ledger)
                if advisory is not None:
                    self._world_advisories.append(advisory)
                    if self._world_model_gate and (
                        advisory["undo_class"] == "irreversible"
                        or advisory["p_external_interference"] >= 0.65
                    ):
                        self._block(node.id, advisory["op"], "world_model_undo_risk",
                                    kind="world_model_gate")
                        self.prepared = prepared
                        break
            before_hash = state_digest(current_state)
            engine = executor.engine
            out = engine.execute(node.action, expect=node.expect, settle_ms=executor.settle_ms)
            after_state = getattr(engine, "last_after_state", None)
            if not bool(getattr(out, "ok", False)) or not isinstance(after_state, dict):
                self._block(
                    node.id,
                    str(node.action.get("op", "")),
                    str(getattr(out, "error", None) or "speculative dispatch failed"),
                    kind="failed",
                )
                break
            after_hash = state_digest(after_state)
            if after_hash == before_hash:
                self._block(
                    node.id,
                    str(node.action.get("op", "")),
                    "speculative action produced no verified change",
                    kind="no_effect",
                )
                break
            # We did execute it, so it must be tracked and undoable from here on.
            effect_t0 = time.perf_counter()
            event = ledger.ingest_snapshot(
                after_state,
                source="speculate",
                what=str(getattr(out, "effect", "") or node.action.get("op", "")),
                cause=f"speculate:{node.id}",
                key=node.key,
            )
            if event is None:
                break
            self.own_revs.add(int(event.rev))
            verified = bool(getattr(out, "ok", False) and getattr(out, "verified", False))
            test_after = getattr(engine, "last_after_state", None)
            after_hash = state_digest(test_after) if isinstance(test_after, dict) else after_hash
            lm = getattr(engine, "last_mapped", None)
            if lm is not None and getattr(lm, "ok", False):
                drift_calls = [c.to_dict() for c in lm.calls]
            else:
                drift_calls = []
            op = str(node.action.get("op", ""))
            undoable = bool(node.risk == "reversible" and verified and op not in ("wait", "done", "undo"))
            rec = NodeReceipt(
                id=node.id,
                op=op,
                risk=node.risk,
                key=node.key,
                status="ok" if verified else "error",
                ok=bool(getattr(out, "ok", False)),
                verified=verified,
                effect=str(getattr(out, "effect", "") or ""),
                error=getattr(out, "error", None),
                refusal_reason=None,
                drift_calls=drift_calls,
                before_hash=before_hash,
                after_hash=after_hash,
                rev=int(event.rev),
                elapsed_ms=float(getattr(out, "latency_ms", 0.0) or 0.0),
                undoable=undoable,
                speculated=True,
            )
            entry = SpeculatedNode(
                node=node,
                canonical_sig=_canonical_sig(node),
                receipt=rec,
                inverse_action=copy.deepcopy(inverse),
                exact_restore_expected=bool(exact),
                before_hash=before_hash,
                after_hash=after_hash,
                base_rev=self.base_rev,
                spec_rev=int(event.rev),
                key=node.key,
                first_effect_t0=effect_t0,
            )
            self.applied.append(entry)
            self.pre_executed += 1
            executed_here += 1
            if not verified:
                # The world moved, but verification failed: immediately put it back.
                self.rollback_all(
                    "hypothesis_changed",
                    ledger=ledger,
                    executor=executor,
                    live=live,
                    count=1,
                )
                break

        summary = self._summary("none", dispatched_now=executed_here)
        return {
            "action": "pre_exec" if executed_here else "prep",
            "dispatched_now": executed_here,
            "speculation": summary.to_dict(),
            "applied": [a.node.id for a in self.applied],
        }

    # -- rollback ------------------------------------------------------------
    def rollback_all(
        self,
        reason: str,
        *,
        ledger,
        executor,
        live: bool,
        count: int | None = None,
    ) -> list[UndoReceipt]:
        old_len = len(self.applied)
        if count is None:
            take = old_len
        else:
            try:
                take = max(0, min(old_len, int(count)))
            except (TypeError, ValueError):
                take = 0
        to_undo = list(reversed(self.applied[old_len - take :])) if take else []
        if take:
            del self.applied[old_len - take :]
        if count is None or not self.applied:
            self.prepared = None

        receipts: list[UndoReceipt] = []
        engine = executor.engine
        for entry in to_undo:
            op = str(entry.node.action.get("op", ""))
            ext = self._external_changed(entry, ledger)
            if ext:
                r = UndoReceipt(
                    node_id=entry.node.id,
                    op=op,
                    key=entry.key,
                    action=copy.deepcopy(entry.node.action),
                    inverse_action=copy.deepcopy(entry.inverse_action),
                    reason=str(reason),
                    status="skipped_external_change",
                    ok=False,
                    verified=False,
                    exact_restore=False,
                    before_hash=entry.before_hash,
                    spec_after_hash=entry.after_hash,
                    undo_after_hash=state_digest(ledger.snapshot()),
                    spec_rev=entry.spec_rev,
                    undo_rev=None,
                    elapsed_ms=0.0,
                    error="external change on key; refusing to clobber",
                )
                self.undo_receipts.append(r)
                receipts.append(r)
                continue

            t0 = time.perf_counter()
            try:
                out = engine.execute(entry.inverse_action, expect=None, settle_ms=executor.settle_ms)
                err = getattr(out, "error", None)
                out_ok = bool(getattr(out, "ok", False))
                out_verified = bool(getattr(out, "verified", False))
            except Exception as e:
                out = None
                out_ok = False
                out_verified = False
                err = f"{type(e).__name__}: {e}"
            elapsed = (time.perf_counter() - t0) * 1000.0
            after = getattr(engine, "last_after_state", None)
            if isinstance(after, dict):
                undo_hash = state_digest(after)
            else:
                undo_hash = state_digest(ledger.snapshot())
            verified = bool(out_ok and out_verified)
            event = None
            if isinstance(after, dict) and (out_ok or verified):
                try:
                    event = ledger.ingest_snapshot(
                        after,
                        source="speculate",
                        what=f"undo {op}",
                        cause=f"speculate_undo:{entry.node.id}",
                        key=entry.key,
                    )
                except Exception as e:
                    event = None
                    if err is None:
                        err = f"ledger ingest failed: {type(e).__name__}: {e}"
                    verified = False
            if event is not None:
                self.own_revs.add(int(event.rev))
                undo_rev = int(event.rev)
            else:
                undo_rev = None
            exact_restore = bool(verified and undo_hash == entry.before_hash)
            status = "undone" if verified else "failed"
            r = UndoReceipt(
                node_id=entry.node.id,
                op=op,
                key=entry.key,
                action=copy.deepcopy(entry.node.action),
                inverse_action=copy.deepcopy(entry.inverse_action),
                reason=str(reason),
                status=status,
                ok=bool(out_ok),
                verified=verified,
                exact_restore=exact_restore,
                before_hash=entry.before_hash,
                spec_after_hash=entry.after_hash,
                undo_after_hash=undo_hash,
                spec_rev=entry.spec_rev,
                undo_rev=undo_rev,
                elapsed_ms=elapsed,
                error=err,
            )
            self.undo_receipts.append(r)
            receipts.append(r)
            if status == "undone":
                self._undone_nodes.append(entry.node.id)
        return receipts

    def cancel_turn(self, reason: str, *, ledger, executor, live: bool):
        """Roll back the whole active turn and return ``(summary, receipts, had_active)``."""
        had_active = self.has_active()
        receipts = self.rollback_all(reason, ledger=ledger, executor=executor, live=live)
        outcome = "cancelled" if str(reason) in ("cancelled", "barge_in") else "undone"
        summary = self._summary(outcome, dispatched_now=0)
        self._clear_turn()
        return summary, receipts, had_active

    # -- commit reconciliation ----------------------------------------------
    def reconcile_commit(
        self,
        utterance: str,
        *,
        plan_fn,
        ledger,
        executor,
        cancel_epoch,
        live: bool,
        clock=None,
    ) -> dict:
        """Reconcile the committed utterance with prepared/pre-executed work."""
        commit_t0 = time.perf_counter()

        def fresh_bundle(outcome: str | None = None):
            plan, source = self._call_plan(plan_fn, utterance, ledger.snapshot())
            errs = [] if isinstance(plan, dict) else ["plan is not an object"]
            if isinstance(plan, dict):
                errs = validate_plan_dict(plan)
            safety_reason, _is_safety = self._plan_safety(utterance, plan if not errs else None, errs)
            if safety_reason is not None:
                out = "blocked"
            elif outcome is not None:
                out = outcome
            else:
                out = self._effective_outcome_for_plan(plan, errs)
            own = set(self.own_revs)
            summary = self._summary(out, dispatched_now=0)
            self._clear_turn()
            return {
                "plan": plan,
                "source": source,
                "adopted_receipts": [],
                "remaining_nodes": [n.id for n in plan_from_dict(plan)] if isinstance(plan, dict) and not errs else [],
                "adopted_ids": [],
                "own_revs": own,
                "mapped_cache": None,
                "mapped_state_hash": None,
                "first_effect_t0": None,
                "summary": summary,
                "undo_receipts": list(summary.undo_receipts),
                "outcome": out,
            }

        if not self.applied:
            # Tier-1 prep reuse/discard path (or no hypothesis at all).
            plan = None
            source = None
            mapped_cache = None
            mapped_hash = None
            outcome = "none"
            if self.prepared is not None:
                p = self.prepared
                matches = (
                    _norm_utterance(utterance) == p.utterance_norm
                    and int(ledger.rev) == p.plan_rev
                    and int(cancel_epoch.epoch) == p.epoch
                )
                if matches:
                    self.prep_hits += 1
                    plan = copy.deepcopy(p.plan)
                    source = p.source
                    mapped_cache = copy.deepcopy(p.mapped_by_node)
                    mapped_hash = p.state_hash
                    outcome = "prep_hit"
                else:
                    self.prep_discards += 1
                    self.prepared = None
                    plan, source = self._call_plan(plan_fn, utterance, ledger.snapshot())
                    outcome = "prep_discarded"
            else:
                plan, source = self._call_plan(plan_fn, utterance, ledger.snapshot())
                outcome = "none"
            errs = [] if isinstance(plan, dict) else ["plan is not an object"]
            if isinstance(plan, dict):
                errs = validate_plan_dict(plan)
            safety_reason, _is_safety = self._plan_safety(utterance, plan if not errs else None, errs)
            if safety_reason is not None:
                outcome = "blocked"
            own = set(self.own_revs)
            summary = self._summary(outcome, dispatched_now=0)
            self._clear_turn()
            remaining = [n.id for n in plan_from_dict(plan)] if isinstance(plan, dict) and not errs else []
            return {
                "plan": plan,
                "source": source,
                "adopted_receipts": [],
                "remaining_nodes": remaining,
                "adopted_ids": [],
                "own_revs": own,
                "mapped_cache": mapped_cache,
                "mapped_state_hash": mapped_hash,
                "first_effect_t0": None,
                "summary": summary,
                "undo_receipts": list(summary.undo_receipts),
                "outcome": outcome,
            }

        # Active pre-executed prefix: first refuse to reason over a stale key.
        external = any(self._external_changed(entry, ledger) for entry in self.applied)
        if external:
            self.rollback_all("hypothesis_changed", ledger=ledger, executor=executor, live=live)
            return fresh_bundle("undone")

        base_state = self.base_state if self.base_state is not None else ledger.snapshot()
        final_plan, source = self._call_plan(plan_fn, utterance, base_state)
        errs = [] if isinstance(final_plan, dict) else ["plan is not an object"]
        if isinstance(final_plan, dict):
            errs = validate_plan_dict(final_plan)
        safety_reason, is_safety = self._plan_safety(utterance, final_plan if not errs else None, errs)
        if safety_reason is not None:
            # A safe partial may not survive a destructive / invalid final.
            self.rollback_all(
                "safety_guard" if is_safety else "hypothesis_changed",
                ledger=ledger,
                executor=executor,
                live=live,
            )
            self._block(None, None, safety_reason)
            return fresh_bundle("blocked")

        final_nodes = list(plan_from_dict(final_plan))
        match = 0
        while (
            match < len(self.applied)
            and match < len(final_nodes)
            and self.applied[match].canonical_sig == _canonical_sig(final_nodes[match])
        ):
            match += 1
        if match == 0:
            self.rollback_all("hypothesis_changed", ledger=ledger, executor=executor, live=live)
            return fresh_bundle("undone")

        old_applied_len = len(self.applied)
        excess = old_applied_len > match
        if excess:
            self.rollback_all(
                "excess_prefix",
                ledger=ledger,
                executor=executor,
                live=live,
                count=old_applied_len - match,
            )

        # Only the matched prefix is adopted; everything after it runs at commit.
        adopted_receipts: list[NodeReceipt] = []
        for i in range(match):
            entry = self.applied[i]
            final_node = final_nodes[i]
            rec = entry.receipt
            adopted_receipts.append(
                NodeReceipt(
                    id=final_node.id,
                    op=str(final_node.action.get("op", "")),
                    risk=final_node.risk,
                    key=final_node.key,
                    status="ok",
                    ok=bool(rec.ok),
                    verified=bool(rec.verified),
                    effect=rec.effect,
                    error=rec.error,
                    refusal_reason=None,
                    drift_calls=list(rec.drift_calls),
                    before_hash=rec.before_hash,
                    after_hash=rec.after_hash,
                    rev=rec.rev,
                    elapsed_ms=rec.elapsed_ms,
                    undoable=rec.undoable,
                    speculated=True,
                )
            )
            self._adopted_nodes.append(final_node.id)

        if match == len(final_nodes) and not excess:
            outcome = "hit"
        else:
            outcome = "prefix_hit"
        first_effect_t0 = self.applied[0].first_effect_t0 if match and self.applied else None
        # Copy the adopted state metadata before resetting the turn journal.
        selected = list(self.applied[:match])
        own = set(self.own_revs)
        summary = self._summary(
            outcome,
            first_effect_t0=first_effect_t0,
            commit_t0=commit_t0,
            dispatched_now=0,
        )
        self._clear_turn()
        return {
            "plan": final_plan,
            "source": source,
            "adopted_receipts": adopted_receipts,
            "remaining_nodes": [n.id for n in final_nodes[match:]],
            "adopted_ids": [n.id for n in final_nodes[:match]],
            "own_revs": own,
            "mapped_cache": None,
            "mapped_state_hash": None,
            "first_effect_t0": first_effect_t0,
            "summary": summary,
            "undo_receipts": list(summary.undo_receipts),
            "outcome": outcome,
            "adopted_state": selected,
        }


# ---------------------------------------------------------------------------
# Deterministic Drift transport over MultiAppWorld
# ---------------------------------------------------------------------------


def _window_where(target: str) -> str | None:
    target = str(target or "")
    direct = {
        "left": "left",
        "right": "right",
        "top": "top",
        "bottom": "bottom",
        "top_left": "top-left",
        "top_right": "top-right",
        "bottom_left": "bottom-left",
        "bottom_right": "bottom-right",
        "maximize": "fill",
        "center": "center",
    }
    return direct.get(target)


class MultiAppTransport:
    """DriftTransport-shaped adapter over a deterministic :class:`MultiAppWorld`.

    It maps Drift's ``DriftCall`` vocabulary back onto Tide ``tide.action.v0``
    dicts and calls ``MultiAppWorld.step``.  This is a simulator double for
    offline live-loop tests, the demo and the locked benchmark; it never talks
    to macOS.
    """

    def __init__(self, world: Any):
        self.world = world
        self.calls = 0

    def _to_action(self, call) -> tuple[dict | None, str | None]:
        action_type = str(getattr(call, "action_type", "") or "")
        target = str(getattr(call, "target", "") or "")
        if action_type == "launch_app":
            return {"op": "open_app", "app": target.strip()}, None
        if action_type == "focus_app":
            return {"op": "focus_window", "app": target.strip()}, None
        if action_type == "window_mgmt":
            where = _window_where(target)
            if where is None:
                return None, f"unsupported window_mgmt target {target!r}"
            return {"op": "set_window", "where": where}, None
        if action_type == "scroll":
            direction, sep, count = target.partition("|")
            if not sep or direction not in ("up", "down") or not count:
                return None, f"unsupported scroll target {target!r}"
            try:
                amount = 1 if count == "small" else int(count)
            except ValueError:
                return None, f"unsupported scroll count {count!r}"
            return {"op": "scroll", "direction": direction, "amount": amount}, None
        if action_type == "keystroke":
            if target.startswith("type:"):
                return {"op": "type", "text": target[5:]}, None
            if target == "undo":
                return {"op": "undo"}, None
            keymap = {"enter": "enter", "esc": "escape", "tab": "tab", "space": "space", "backspace": "backspace"}
            if target in keymap:
                return {"op": "press", "key": keymap[target]}, None
            return None, f"unsupported keystroke target {target!r}"
        if action_type == "target":
            mode, sep, rest = target.partition("|")
            kind, sep2, label = rest.partition("|")
            if not sep or not sep2 or mode != "click":
                return None, f"unsupported target call {target!r}"
            try:
                state = self.world.snapshot().to_dict()
            except Exception as e:
                return None, f"cannot read state for target: {type(e).__name__}: {e}"
            roles = {"field": {"textbox"}, "link": {"link"}, "button": {"button"}}
            wanted = roles.get(kind)
            for el in state.get("elements") or []:
                if not isinstance(el, dict):
                    continue
                if str(el.get("label", "") or "") != label:
                    continue
                if wanted is not None and str(el.get("role", "")) not in wanted:
                    continue
                if el.get("secure") or el.get("enabled") is False:
                    continue
                eid = el.get("id")
                if isinstance(eid, str) and eid:
                    return {"op": "click", "element_id": eid}, None
            return None, f"no unique click target {label!r}"
        return None, f"unsupported Drift call {action_type!r}"

    def run(self, calls) -> list[CallResult]:
        out: list[CallResult] = []
        for call in calls:
            self.calls += 1
            action, err = self._to_action(call)
            if err is not None or action is None:
                out.append(CallResult(False, "", err or "unsupported Drift call"))
                break
            try:
                outcome = self.world.step(action)
            except Exception as e:
                out.append(CallResult(False, "", f"{type(e).__name__}: {e}"))
                break
            ok = bool(getattr(outcome, "ok", False))
            out.append(
                CallResult(
                    ok,
                    str(getattr(outcome, "effect", "") or ""),
                    getattr(outcome, "error", None) if not ok else None,
                )
            )
            if not ok:
                break
        return out

    def close(self) -> None:
        return None


def _norm_utterance(text: str) -> str:
    s = " ".join(str(text or "").strip().lower().split())
    return s.strip(" \t\r\n.,!?;:\"'")
