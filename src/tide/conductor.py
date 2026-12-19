"""tide.conductor — Round 11 end-to-end local conductor.

One safe-by-default entry point that wires the verified Rounds 1-10 pieces
together: named profiles, a transparent L0 / ``tide-gate-v1`` /
``tide-plan-v1`` decision cascade with safety dominance, multi-world
execution (``TideSim``, ``MultiAppWorld``, ``BrowserWorld``, optional macOS
``DriftEngine``), learned verification (off / advisory / strict), streaming
speculation with verified rollback, and quiet full-duplex voice I/O.

Pure stdlib at import time.  No macOS built-in speech synthesis is ever
invoked; local neural TTS modes only.  Defaults are dry-run (``live=False``),
quiet (``speak='off'``), and ``allow_destructive=False``.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .browser import (
    BrowserWorld,
    DomObserver,
    FakeBrowserTransport,
    NodePlaywrightTransport,
    chromium_probe,
)
from .candidates import ledger_context_from_ledger
from .critic import CRITIC_MODES, CriticV0, deterministic_critic_check
from .drift_engine import DriftEngine
from .executor import (
    DESTRUCTIVE_ERROR,
    EXPECT_ERROR,
    LOOP_ERROR,
    VERIFIER_ERROR,
    LedgerExecutor,
)
from .gate_v1 import GateV1
from .gate_v2 import GateV2
from .selector import (
    DEFAULT_SELECTOR_MODEL_PATH,
    SELECTOR_MODES,
    PlanSelectorV0,
    check_candidate_guardrails,
)
from .selector_v1 import (
    DEFAULT_SELECTOR_V1_MODEL_PATH,
    SELECTOR_VERSIONS,
    PlanSelectorV1,
    load_any_selector,
)
from .plancheck import PLANCHECK_DECISION_SCHEMA, PLANCHECK_MODES, PLANCHECK_VERSION
from .ledger import Ledger
from .live import (
    DriftLedgerExecutor,
    LiveSession as _LiveSessionBase,
    NodeReceipt,
    TurnReceipt,
    _ask_plan,
    _plan_dict,
    _node,
    detect_destructive_intent,
    plan_l0,
    plan_request,
    state_for_planner,
)
from .planner import Planner
from .planner_v1 import (
    PlannerV1,
    apply_external_event,
    detect_world,
    is_safe_ask_plan,
)
from .protocol import PLAN_SCHEMA, Outcome, digest, state_digest, validate_plan_dict
from .schedule import CancelEpoch, Node, plan_from_dict, run_plan
from .sim import TideSim
from .speak import (
    SPEAK_MODES,
    SpeechController,
    SpeechPolicy,
    build_speech_controller,
    probe as speak_probe,
)
from .speculate import SPECULATION_MODES, SpeculationPolicy
from .stream import load_transcript_jsonl, replay_chunks
from .tasks import goal_ok
from .timeline import Clock
from .verifier import VERIFIER_MODES, VerifierV0
from .voice import WavAudioSource, mic_permission, probe as voice_probe
from .world import MultiAppWorld
from .world_model import WORLD_MODEL_MODES, WorldModelV0

__all__ = [
    "DEFAULT_PROFILE",
    "CONDUCTOR_PROFILES",
    "ConductorConfig",
    "profile_config",
    "probe_conductor",
    "CascadeDecision",
    "ConductorCascade",
    "PendingConfirmation",
    "TideConductor",
    "PlanSelectorV0",
    "SELECTOR_MODES",
    "PlanSelectorV1",
    "SELECTOR_VERSIONS",
    "PLANCHECK_MODES",
    "main",
]

DEFAULT_PROFILE = "safe-dry-run"
_MODELS = (
    ("tide-gate-v1", "models/tide-gate-v1/weights.json"),
    ("tide-gate-v2", "models/tide-gate-v2/weights.json"),
    ("tide-plan-v1", "models/tide-plan-v1/weights.json"),
    ("tide-verifier-v0", "models/tide-verifier-v0/weights.json"),
    ("tide-intent-v0", "models/tide-intent-v0/weights.json"),
    ("tide-critic-v0", "models/tide-critic-v0/weights.json"),
    ("tide-world-v0", "models/tide-world-v0/weights.json"),
    ("tide-select-v0", "models/tide-select-v0/weights.json"),
    ("tide-plancheck-v0", "models/tide-plancheck-v0/weights.json"),
    ("tide-select-v1", "models/tide-select-v1/weights.json"),
)
# Hard policy: local neural TTS only.  These are never spoken by Tide.
BUILTIN_TTS_NAMES = ("say", "macos", "mac_say", "nsspeech", "avspeech", "system")
_BUILTIN_TTS_POLICY = (
    "macOS built-in speech synthesis is disallowed; use local neural TTS modes "
    "fake/auto/phonon/kokoro or quiet off/dry_run"
)
_SAFETY_NOTES = ("destructive_intent", "secure_target", "disabled_target")
_SNAPSHOT_KEYS = ("app", "elements", "windows", "schema")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _model_path(raw: str | None, default_rel: str) -> Path:
    if raw:
        p = Path(raw).expanduser()
        if not p.is_absolute() and not p.exists():
            cand = _repo_root() / p
            if cand.exists():
                return cand
        return p
    return _repo_root() / default_rel


def _norm_speak(value: Any) -> str:
    return str(value or "").strip().lower()


def _reject_builtin_tts(value: Any) -> None:
    s = _norm_speak(value)
    if s in BUILTIN_TTS_NAMES:
        raise ValueError(f"speak mode {value!r} rejected: {_BUILTIN_TTS_POLICY}")


@dataclass(frozen=True)
class ConductorConfig:
    world: str = "multiapp"
    browser_backend: str = "fake"
    live: bool = False
    speak: str = "off"
    speculate: str = "off"
    gate: str = "v1"
    planner: str = "v1"
    verifier: str = "advisory"
    allow_destructive: bool = False
    max_parallel: int = 8
    l0_enabled: bool = True
    gate_fastpath_min_conf: float = 0.75
    gate_model: str | None = None
    gate_v2_model: str | None = None
    planner_model: str | None = None
    verifier_model: str | None = None
    stream_intent: str = "off"
    stream_intent_model: str | None = None
    critic: str = "off"
    critic_model: str | None = None
    world_model: str = "off"
    world_model_path: str | None = None
    # Round 17 additive: opt-in verified-experience flywheel capture (default off)
    flywheel_record: bool = False
    flywheel_dir: str | None = None
    # Round 18 additive: calibrated preference selector (default off; zero work)
    selector: str = "off"
    selector_model: str | None = None
    # Round 21 additive: opt-in selector v1 schema + separate model path
    selector_version: str = "v0"
    selector_v1_model: str | None = None
    # Round 20 additive: pre-execution plancheck verifier (default off, zero work)
    plancheck: str = "off"
    plancheck_model: str | None = None
    profile: str | None = None

    def __getitem__(self, key: str) -> Any:
        if key not in _FIELDS:
            raise KeyError(key)
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __post_init__(self) -> None:
        # Hard built-in TTS wall first (explicit policy error).
        _reject_builtin_tts(self.speak)
        if self.world not in ("sim", "multiapp", "browser", "mac"):
            raise ValueError("world must be one of sim, multiapp, browser, mac")
        if self.browser_backend not in ("fake", "chromium"):
            raise ValueError("browser_backend must be one of fake, chromium")
        if self.gate not in ("off", "v1", "v2"):
            raise ValueError("gate must be one of off, v1, v2")
        if self.planner not in ("v0", "v1"):
            raise ValueError("planner must be one of v0, v1")
        if self.verifier not in VERIFIER_MODES:
            raise ValueError(f"verifier must be one of {', '.join(VERIFIER_MODES)}")
        if self.speculate not in SPECULATION_MODES:
            raise ValueError(f"speculate must be one of {', '.join(SPECULATION_MODES)}")
        if _norm_speak(self.speak) not in SPEAK_MODES:
            raise ValueError(f"speak must be one of {', '.join(SPEAK_MODES)}")
        if _norm_speak(self.stream_intent) not in ("off", "v0"):
            raise ValueError("stream_intent must be one of off, v0")
        object.__setattr__(self, "stream_intent", _norm_speak(self.stream_intent))
        if _norm_speak(self.critic) not in CRITIC_MODES:
            raise ValueError(f"critic must be one of {', '.join(CRITIC_MODES)}")
        object.__setattr__(self, "critic", _norm_speak(self.critic))
        if _norm_speak(self.world_model) not in WORLD_MODEL_MODES:
            raise ValueError(f"world_model must be one of {', '.join(WORLD_MODEL_MODES)}")
        object.__setattr__(self, "world_model", _norm_speak(self.world_model))
        if isinstance(self.max_parallel, bool) or not isinstance(self.max_parallel, int) or self.max_parallel < 1:
            raise ValueError("max_parallel must be an integer >= 1")
        try:
            conf = float(self.gate_fastpath_min_conf)
        except (TypeError, ValueError) as exc:
            raise ValueError("gate_fastpath_min_conf must be in [0, 1]") from exc
        if not 0.0 <= conf <= 1.0:
            raise ValueError("gate_fastpath_min_conf must be in [0, 1]")
        object.__setattr__(self, "speak", _norm_speak(self.speak))
        object.__setattr__(self, "gate_fastpath_min_conf", conf)
        fw_record = bool(self.flywheel_record)
        object.__setattr__(self, "flywheel_record", fw_record)
        if self.flywheel_dir is not None:
            if not isinstance(self.flywheel_dir, (str, os.PathLike)):
                raise ValueError("flywheel_dir must be a path string or None")
            object.__setattr__(self, "flywheel_dir", os.fspath(self.flywheel_dir))
        if fw_record and (not isinstance(self.flywheel_dir, str) or not self.flywheel_dir.strip()):
            raise ValueError("flywheel_record=True requires a non-empty flywheel_dir")
        sel = _norm_speak(self.selector)
        if sel not in SELECTOR_MODES:
            raise ValueError(f"selector must be one of {', '.join(SELECTOR_MODES)}")
        object.__setattr__(self, "selector", sel)
        if self.selector_model is not None:
            if not isinstance(self.selector_model, (str, os.PathLike)):
                raise ValueError("selector_model must be a path string or None")
            object.__setattr__(self, "selector_model", os.fspath(self.selector_model))
        sv = _norm_speak(self.selector_version)
        if sv not in SELECTOR_VERSIONS:
            raise ValueError(f"selector_version must be one of {', '.join(SELECTOR_VERSIONS)}")
        object.__setattr__(self, "selector_version", sv)
        if self.selector_v1_model is not None:
            if not isinstance(self.selector_v1_model, (str, os.PathLike)):
                raise ValueError("selector_v1_model must be a path string or None")
            object.__setattr__(self, "selector_v1_model", os.fspath(self.selector_v1_model))
        pc = _norm_speak(self.plancheck)
        if pc not in PLANCHECK_MODES:
            raise ValueError(f"plancheck must be one of {', '.join(PLANCHECK_MODES)}")
        object.__setattr__(self, "plancheck", pc)
        if self.plancheck_model is not None:
            if not isinstance(self.plancheck_model, (str, os.PathLike)):
                raise ValueError("plancheck_model must be a path string or None")
            object.__setattr__(self, "plancheck_model", os.fspath(self.plancheck_model))


_PROFILE_SPECS: dict[str, dict[str, Any]] = {
    "safe-dry-run": {
        "world": "multiapp", "live": False, "speak": "off", "speculate": "off",
        "gate": "v1", "planner": "v1", "verifier": "advisory",
        "allow_destructive": False, "max_parallel": 8, "l0_enabled": True,
    },
    "sim-full": {
        "world": "multiapp", "live": True, "speak": "off", "speculate": "prep",
        "gate": "v1", "planner": "v1", "verifier": "advisory",
        "allow_destructive": False, "max_parallel": 8, "l0_enabled": True,
    },
    "sim-duplex": {
        "world": "multiapp", "live": True, "speak": "fake", "speculate": "pre_exec",
        "gate": "v1", "planner": "v1", "verifier": "strict",
        "allow_destructive": False, "max_parallel": 8, "l0_enabled": True,
    },
    "browser-full": {
        "world": "browser", "browser_backend": "fake", "live": True, "speak": "off",
        "speculate": "off", "gate": "v1", "planner": "v1", "verifier": "advisory",
        "allow_destructive": False, "max_parallel": 8, "l0_enabled": True,
    },
    "mac-dry-run": {
        "world": "mac", "live": False, "speak": "off", "speculate": "prep",
        "gate": "v1", "planner": "v1", "verifier": "advisory",
        "allow_destructive": False, "max_parallel": 1, "l0_enabled": True,
    },
    "mac-live": {
        "world": "mac", "live": True, "speak": "off", "speculate": "prep",
        "gate": "v1", "planner": "v1", "verifier": "advisory",
        "allow_destructive": False, "max_parallel": 1, "l0_enabled": True,
    },
}
CONDUCTOR_PROFILES: dict[str, ConductorConfig] = {
    _name: ConductorConfig(**_spec, profile=_name) for _name, _spec in _PROFILE_SPECS.items()
}
_FIELDS = {f.name for f in ConductorConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]


def profile_config(name: str = DEFAULT_PROFILE, **overrides: Any) -> ConductorConfig:
    """Build a validated ``ConductorConfig`` for a named profile."""
    key = str(name or DEFAULT_PROFILE)
    if key not in _PROFILE_SPECS:
        raise ValueError(
            f"unknown conductor profile {key!r}; expected one of {', '.join(_PROFILE_SPECS)}"
        )
    values = dict(_PROFILE_SPECS[key])
    for k, v in overrides.items():
        if k not in _FIELDS:
            raise ValueError(f"unknown ConductorConfig field {k!r}")
        values[k] = v
    values["profile"] = key
    return ConductorConfig(**values)


def _weight_info(rel: str) -> dict[str, Any]:
    p = _repo_root() / rel
    try:
        exists = p.is_file()
        size = int(p.stat().st_size) if exists else 0
    except OSError:
        exists, size = False, 0
    return {"path": rel, "present": bool(exists), "bytes": size}


def _mac_accessibility() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": sys.platform, "available": False, "trust": False}
    if sys.platform != "darwin":
        return info
    info["available"] = True
    try:
        from .mac import trust

        info["trust"] = bool(trust())
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def probe_conductor(source: str | Path | None = None) -> dict[str, Any]:
    """Read-only capability report; never opens a mic, browser, or audio."""
    models = {f"tide-{name.split('tide-')[1]}": _weight_info(rel) for name, rel in _MODELS}
    # Stable, explicit keys requested by operators/tests.
    try:
        vp = voice_probe(source)
    except Exception as e:
        vp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    try:
        tp = speak_probe()
    except Exception as e:
        tp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    try:
        cp = chromium_probe()
    except Exception as e:
        cp = {"available": False, "error": f"{type(e).__name__}: {e}"}
    try:
        # Round 22: read-only pointer capability report (never imports OS input).
        from .pointer import probe_pointer

        pp = probe_pointer(source)
    except Exception as e:
        pp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    try:
        # Round 23: read-only vision capability report (never captures or prompts TCC).
        from .vision import probe_vision

        vis = probe_vision()
    except Exception as e:
        vis = {"schema": "tide.vision.probe.v0", "ok": False, "error": f"{type(e).__name__}: {e}"}
    try:
        # Round 24: read-only OCR capability report (never captures or prompts TCC).
        from .ocr import probe_ocr

        ocr = probe_ocr()
    except Exception as e:
        ocr = {"schema": "tide.ocr.probe.v0", "ok": False, "error": f"{type(e).__name__}: {e}"}
    try:
        # Round 25: read-only grounding capability report (never clicks or captures).
        from .ground import probe_ground

        ground = probe_ground()
    except Exception as e:
        ground = {"schema": "tide.ground.probe.v0", "ok": False, "error": f"{type(e).__name__}: {e}"}
    try:
        # Round 26: read-only feedback/verification capability report (never
        # captures the screen, clicks, or writes a frame).
        from .feedback import probe_feedback

        feedback = probe_feedback()
    except Exception as e:
        feedback = {"schema": "tide.feedback.probe.v0", "ok": False, "error": f"{type(e).__name__}: {e}"}
    return {
        "schema": "tide.conductor.probe.v0",
        "ok": True,
        "models": models,
        "model_weights": models,
        "voice": vp,
        "tts": tp,
        "chromium": cp,
        "macos_accessibility": _mac_accessibility(),
        "profiles": list(CONDUCTOR_PROFILES.keys()),
        "default_profile": DEFAULT_PROFILE,
        "dry_run_default": True,
        "quiet_default": True,
        "macos_tts_disallowed": True,
        "builtin_tts_names_rejected": list(BUILTIN_TTS_NAMES),
        "pointer": pp,
        "vision": vis,
        "ocr": ocr,
        "ground": ground,
        "feedback": feedback,
    }


# ---------------------------------------------------------------------------
# Cascade: L0 -> gate v1 -> planner v0/v1 with safety dominance
# ---------------------------------------------------------------------------


@dataclass
class CascadeDecision:
    plan: dict
    planner_source: str
    selected_stage: str
    l0_matched: bool = False
    gate_abstained: bool | None = None
    gate_confidence: float | None = None
    gate_margin: float | None = None
    planner_abstained: bool | None = None
    planner_confidence: float | None = None
    planner_world: str | None = None
    reason: str = ""
    latency_ms: float = 0.0
    # Round 13 additive: critic decision (omitted when None).
    critic: dict | None = None
    # Round 14 additive: world-model payload (omitted when None).
    world_model: dict | None = None
    # Round 18 additive: preference-selector summary (omitted when None).
    selector: dict | None = None
    # Round 20 additive: pre-execution plancheck summary (omitted when None).
    plancheck: dict | None = None

    def to_dict(self) -> dict:
        out = {
            "plan": copy.deepcopy(self.plan),
            "planner_source": self.planner_source,
            "selected_stage": self.selected_stage,
            "l0_matched": bool(self.l0_matched),
            "gate_abstained": self.gate_abstained,
            "gate_confidence": self.gate_confidence,
            "gate_margin": self.gate_margin,
            "planner_abstained": self.planner_abstained,
            "planner_confidence": self.planner_confidence,
            "planner_world": self.planner_world,
            "reason": self.reason,
            "latency_ms": round(float(self.latency_ms), 3),
        }
        if self.critic is not None:
            out["critic"] = copy.deepcopy(self.critic)
        if self.world_model is not None:
            out["world_model"] = copy.deepcopy(self.world_model)
        if self.selector is not None:
            out["selector"] = copy.deepcopy(self.selector)
        if self.plancheck is not None:
            out["plancheck"] = copy.deepcopy(self.plancheck)
        return out


def _is_ask_only(plan: Any) -> bool:
    if not isinstance(plan, dict):
        return False
    nodes = plan.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        return False
    for n in nodes:
        if not isinstance(n, dict):
            return False
        act = n.get("action")
        if not isinstance(act, dict) or act.get("op") != "ask":
            return False
    return True


def _safe_ask(question: str, *, rev: int | None, notes: str) -> dict:
    node = {
        "id": "safety.ask",
        "action": {"op": "ask", "question": str(question)},
        "deps": [], "key": "window_manager", "optional": False,
        "risk": "read", "expect": {"eq": ["asked", True]},
    }
    plan: dict = {
        "schema": PLAN_SCHEMA,
        "nodes": [node],
        "confidence": 0.0,
        "planner_source": "refusal",
        "notes": str(notes),
    }
    if rev is not None:
        plan["rev"] = int(rev)
    errs = validate_plan_dict(plan)
    if errs:
        raise ValueError("invalid safe ask plan: " + "; ".join(errs))
    return plan


def _gate_plan(gd: Any, state: dict, rev: int | None) -> tuple[dict | None, list[str]]:
    action = gd.action if isinstance(getattr(gd, "action", None), dict) else None
    if action is None or action.get("op") in ("ask", "done"):
        return None, ["gate action not executable"]
    # GateV2 advertises model_version="tide-gate-v2": label its plans gate_v2.
    gate_src = ("gate_v2" if str(getattr(gd, "model_version", "") or "") == "tide-gate-v2"
                else "gate_v1")
    app_key = None
    eid = action.get("element_id")
    if isinstance(eid, str) and "." in eid:
        app_key = eid.split(".", 1)[0].lower()
    elif action.get("op") in ("open_app", "focus_window"):
        app_key = str(action.get("app") or "").strip().lower() or None
    else:
        app_key = str(state.get("app") or "").strip().lower() or None
    node = _node(gate_src, copy.deepcopy(action), risk="reversible", key=app_key)
    try:
        plan = _plan_dict(
            [node], rev=rev, confidence=float(gd.confidence),
            notes=f"{gate_src} candidate gate",
        )
    except Exception as e:
        return None, [f"{type(e).__name__}: {e}"]
    plan["planner_source"] = gate_src
    plan["gate_confidence"] = round(float(gd.confidence), 6)
    plan["gate_margin"] = round(float(gd.margin), 6)
    errs = validate_plan_dict(plan)
    if errs:
        return None, errs
    return plan, []


@dataclass
class _PlannerView:
    plan: dict
    confidence: float = 0.0
    abstained: bool = True
    reason: str = ""
    world: str = ""
    is_v1: bool = False


class ConductorCascade:
    """Transparent L0 -> gate_v1 + planner_v0/v1 arbitration.

    Rule 1 safety dominance: a planner_v1 *safety_refusal* (or safe ask with a
    destructive_intent / secure_target / disabled_target note) always wins and
    is never overridden by the gate.
    Rule 2 multi-step/multi-surface/BrowserWorld/ledger DAG dominance: a
    confident non-abstained multi-node planner plan, any BrowserWorld plan, or
    a planner plan against an abstained/low-confidence gate wins.
    Rule 3 single-step gate fast path: a confident gate action >=
    ``gate_fastpath_min_conf`` is wrapped as a validated one-node tide.plan.v0.
    Rule 4 fallback: confident planner, then confident gate, else safe ask.
    """

    def __init__(self, gate=None, planner=None, *, l0_enabled: bool = True,
                 gate_fastpath_min_conf: float = 0.75,
                 critic_mode: str = "off", critic=None,
                 world_model=None, world_model_mode: str = "off",
                 selector_mode: str = "off", selector=None,
                 plancheck_mode: str = "off", plancheck=None):
        if critic_mode not in CRITIC_MODES:
            raise ValueError(f"critic_mode must be one of {', '.join(CRITIC_MODES)}")
        if critic_mode != "off" and critic is None:
            raise ValueError("critic mode requires a loaded CriticV0 model")
        wm_mode = str(world_model_mode or "off").strip().lower()
        if wm_mode not in WORLD_MODEL_MODES:
            raise ValueError(f"world_model_mode must be one of {', '.join(WORLD_MODEL_MODES)}")
        sel_mode = str(selector_mode or "off").strip().lower()
        if sel_mode not in SELECTOR_MODES:
            raise ValueError(f"selector_mode must be one of {', '.join(SELECTOR_MODES)}")
        self.gate = gate
        self.planner = planner
        self.l0_enabled = bool(l0_enabled)
        self.gate_fastpath_min_conf = float(gate_fastpath_min_conf)
        self.critic_mode = critic_mode
        self.critic = critic
        self.world_model = world_model
        self.world_model_mode = wm_mode
        self.selector_mode = sel_mode
        self.selector = selector
        pc_mode = str(plancheck_mode or "off").strip().lower()
        if pc_mode not in PLANCHECK_MODES:
            raise ValueError(f"plancheck_mode must be one of {', '.join(PLANCHECK_MODES)}")
        if pc_mode != "off" and plancheck is None:
            raise ValueError("plancheck mode requires a loaded PlanCheckV0 model")
        self.plancheck_mode = pc_mode
        self.plancheck = plancheck

    def _planner_v1(self) -> bool:
        pl = self.planner
        return bool(pl is not None and (getattr(pl, "supports_ledger_ctx", False) or hasattr(pl, "decide")))

    def decide(self, utterance: str, state: dict, *, rev: int | None = None,
               ledger=None, ledger_ctx=None) -> CascadeDecision:
        t0 = time.perf_counter()
        text = (utterance or "").strip()
        state = state if isinstance(state, dict) else {}
        ctx = ledger_ctx
        if ctx is None and ledger is not None:
            try:
                ctx = ledger_context_from_ledger(ledger)
            except Exception:
                ctx = None
        world = detect_world(state)
        lookahead = bool(self.world_model is not None and self.world_model_mode == "lookahead")
        wm_active = bool(self.world_model is not None and self.world_model_mode != "off")

        critic_state: dict[str, Any] = {"pd": None}

        def _plan_distinct(a: Any, b: Any) -> bool:
            try:
                return json.dumps(a, sort_keys=True, separators=(",", ":")) != json.dumps(b, sort_keys=True, separators=(",", ":"))
            except Exception:
                return a is not b

        # Round 18: deterministic-safe candidates generated by this decide()
        # call.  Never populated in selector off mode (zero selector work).
        candidate_pool: list[dict[str, Any]] = []

        def finish(plan: dict, source: str, stage: str, reason: str, **kw: Any) -> CascadeDecision:
            def _finalize(dec: CascadeDecision) -> CascadeDecision:
                dec = self._selector_postprocess(dec, state, text, ctx, candidate_pool)
                return self._plancheck_postprocess(dec, state, text, ctx, rev)
            wm_meta = kw.pop("world_model", None)
            wm_mode = self.world_model_mode if self.world_model is not None else "off"

            def _wm_attach(plan_obj: Any, stage_name: str, meta: Any) -> dict | None:
                if not wm_active or stage_name == "safety_refusal":
                    return None
                m = dict(meta or {})
                if wm_mode == "lookahead" and stage_name != "world_lookahead":
                    m["lookahead_reranked"] = False
                return self._world_payload(state, plan_obj, ctx, mode=wm_mode, meta=m)

            critic_meta: dict[str, Any] | None = None
            if (self.critic is not None and self.critic_mode != "off"
                    and stage != "safety_refusal"):
                dec = self.critic.review(plan, state, ledger_ctx=ctx, utterance=text)
                if self.critic_mode == "advisory":
                    critic_meta = dec.to_dict()
                elif dec.verdict == "accept":
                    critic_meta = dec.to_dict()
                else:
                    # gate veto/abstain: at most one distinct planner_v1 fallback
                    # when the rejected proposal came from a fast path.
                    pd_ = critic_state.get("pd")
                    if stage in ("l0", "gate_v1", "gate_v2") and pd_ is not None:
                        fb_plan = copy.deepcopy(pd_.plan)
                        if _plan_distinct(fb_plan, plan):
                            fb_dec = self.critic.review(fb_plan, state, ledger_ctx=ctx, utterance=text)
                            if fb_dec.verdict == "accept":
                                critic_meta = dict(fb_dec.to_dict())
                                critic_meta["fallback_from"] = stage
                                critic_meta["initial_verdict"] = dec.verdict
                                critic_meta["initial_reason"] = dec.reason
                                fb_source = str(fb_plan.get("planner_source") or (
                                    "tide-plan-v1" if getattr(pd_, "is_v1", False) else "planner"))
                                return _finalize(CascadeDecision(
                                    plan=fb_plan, planner_source=fb_source,
                                    selected_stage="critic_fallback", reason="critic_fallback",
                                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                                    critic=critic_meta,
                                    world_model=_wm_attach(fb_plan, "critic_fallback", wm_meta),
                                    **kw,
                                ))
                    q = (f"I paused before running that plan ({dec.reason}). "
                         "Could you confirm or clarify what you want?")
                    notes = f"critic_{dec.verdict}:{dec.reason}"
                    ask_plan = _safe_ask(q, rev=rev, notes=notes)
                    ask_source = f"critic_{dec.verdict}"
                    ask_plan["planner_source"] = ask_source
                    return _finalize(CascadeDecision(
                        plan=ask_plan, planner_source=ask_source,
                        selected_stage=ask_source, reason=dec.reason,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        critic=dec.to_dict(),
                        world_model=_wm_attach(ask_plan, "critic_veto", wm_meta),
                        **kw,
                    ))
            return _finalize(CascadeDecision(
                plan=plan, planner_source=source, selected_stage=stage,
                reason=reason, latency_ms=(time.perf_counter() - t0) * 1000.0,
                critic=critic_meta,
                world_model=_wm_attach(plan, stage, wm_meta),
                **kw,
            ))

        # Stage 0 — safety pre-check: empty utterance or destructive intent.
        if not text:
            plan = _safe_ask("I didn't catch a request. What should I do?", rev=rev, notes="empty_utterance")
            return finish(plan, "refusal", "safety_refusal", "empty_utterance")
        dreason = detect_destructive_intent(text)
        if dreason is not None:
            plan = _safe_ask(
                f"{dreason}. I did not do anything. State exactly what you want and confirm it explicitly first.",
                rev=rev, notes="destructive_intent",
            )
            return finish(plan, "refusal", "safety_refusal", "destructive_intent")

        # Stage 1 — L0 grounded fast path (skipped for multi-tab BrowserWorld).
        l0_cand: dict | None = None
        if self.l0_enabled and world != "BrowserWorld":
            l0 = plan_l0(text, state, rev=rev)
            if isinstance(l0, dict) and not validate_plan_dict(l0) and not _is_ask_only(l0):
                l0 = copy.deepcopy(l0)
                l0["planner_source"] = "l0"
                if self.selector_mode != "off" and not _is_ask_only(l0) and not is_safe_ask_plan(l0):
                    candidate_pool.append(copy.deepcopy(l0))
                if not lookahead:
                    return finish(l0, "l0", "l0", "l0_grounded", l0_matched=True)
                l0_cand = l0

        # Stage 2 — gate v1 and planner v0/v1 with real LedgerContext.
        gd = None
        gate_error = None
        if self.gate is not None:
            try:
                gd = self.gate.decide(text, state, ledger_ctx=ctx)
            except Exception as e:
                gate_error = f"{type(e).__name__}: {e}"
                gd = None
        pd: _PlannerView | None = None
        planner_error = None
        if self.planner is not None:
            try:
                if self._planner_v1():
                    if hasattr(self.planner, "decide"):
                        raw = self.planner.decide(text, state, ledger_ctx=ctx)
                        if hasattr(raw, "plan"):
                            pd = _PlannerView(
                                plan=copy.deepcopy(raw.plan),
                                confidence=float(getattr(raw, "confidence", 0.0) or 0.0),
                                abstained=bool(getattr(raw, "abstained", True)),
                                reason=str(getattr(raw, "reason", "") or ""),
                                world=str(getattr(raw, "world", "") or world),
                                is_v1=True,
                            )
                        elif isinstance(raw, dict):
                            pd = _PlannerView(plan=copy.deepcopy(raw), world=world, is_v1=True)
                    else:
                        raw_plan = self.planner.plan(text, state, ledger_ctx=ctx)
                        pd = _PlannerView(plan=copy.deepcopy(raw_plan), world=world, is_v1=True)
                else:
                    raw_plan = self.planner.plan(text, state_for_planner(state))
                    if isinstance(raw_plan, dict):
                        conf = float(raw_plan.get("confidence", 0.0) or 0.0)
                        ask_only = _is_ask_only(raw_plan) or is_safe_ask_plan(raw_plan)
                        pd = _PlannerView(
                            plan=copy.deepcopy(raw_plan), confidence=conf,
                            abstained=bool(ask_only), reason="planner_v0" if not ask_only else "abstention",
                            world=world, is_v1=False,
                        )
            except Exception as e:
                planner_error = f"{type(e).__name__}: {e}"
                pd = None
        critic_state["pd"] = pd
        if pd is not None:
            try:
                errs = validate_plan_dict(pd.plan)
            except Exception as e:
                errs = [f"{type(e).__name__}: {e}"]
            if errs:
                pd = _PlannerView(
                    plan=_safe_ask("I could not build a valid plan for that. What should I do?",
                                   rev=rev, notes="invalid_planner_plan"),
                    confidence=0.0, abstained=True, reason="invalid_plan",
                    world=world, is_v1=pd.is_v1,
                )

        if (self.selector_mode != "off" and pd is not None
                and not _is_ask_only(pd.plan) and not is_safe_ask_plan(pd.plan)):
            candidate_pool.append(copy.deepcopy(pd.plan))
        planner_ask = bool(pd is not None and (_is_ask_only(pd.plan) or is_safe_ask_plan(pd.plan)))
        planner_confident = bool(pd is not None and not pd.abstained and not planner_ask)
        safety_notes = str(pd.plan.get("notes", "") or "") if pd is not None else ""
        planner_safety = bool(
            pd is not None and pd.is_v1 and (
                str(pd.reason or "") == "safety_refusal"
                or (planner_ask and any(n in safety_notes for n in _SAFETY_NOTES))
            )
        )
        gate_confident = bool(
            gd is not None and not bool(getattr(gd, "abstained", True))
            and str((getattr(gd, "action", None) or {}).get("op", "")) not in ("ask", "done")
            and float(getattr(gd, "confidence", 0.0) or 0.0) >= self.gate_fastpath_min_conf
        )
        gate_abstained = None if gd is None else bool(getattr(gd, "abstained", True))
        gate_confidence = None if gd is None else float(getattr(gd, "confidence", 0.0) or 0.0)
        gate_margin = None if gd is None else float(getattr(gd, "margin", 0.0) or 0.0)
        gate_src = ("gate_v2" if str(getattr(gd, "model_version", "") or "") == "tide-gate-v2"
                    else "gate_v1")
        p_meta = dict(
            l0_matched=False,
            gate_abstained=gate_abstained,
            gate_confidence=gate_confidence,
            gate_margin=gate_margin,
            planner_abstained=None if pd is None else bool(pd.abstained),
            planner_confidence=None if pd is None else round(pd.confidence, 6),
            planner_world=(pd.world if pd is not None else world),
        )

        # Rule 1 — safety dominance (never overridden by the gate).
        if planner_safety:
            plan = copy.deepcopy(pd.plan)
            plan["planner_source"] = "refusal"
            return finish(plan, "refusal", "safety_refusal",
                          f"planner_safety:{pd.reason or safety_notes or 'safety_refusal'}", **p_meta)

        # Rule 2 — multi-step / multi-surface / BrowserWorld / ledger DAG dominance.
        g_op = (str((getattr(gd, "action", None) or {}).get("op", ""))
                if gd is not None else "")
        gplan_cand = None
        if gd is not None and not gate_abstained and g_op not in ("ask", "done"):
            gp, _gerrs = _gate_plan(gd, state, rev)
            if gp is not None:
                gplan_cand = gp
                if (self.selector_mode != "off" and not _is_ask_only(gp)
                        and not is_safe_ask_plan(gp)):
                    candidate_pool.append(copy.deepcopy(gp))
        initial: tuple[dict, str, str, str] | None = None
        # Round 14 additive: in lookahead mode keep the L0 candidate as the
        # initially selected plan but still evaluate the Stage-2 proposals.
        if lookahead and l0_cand is not None:
            initial = (l0_cand, "l0", "l0", "l0_grounded")
        if initial is None and planner_confident:
            nodes = pd.plan.get("nodes") if isinstance(pd.plan.get("nodes"), list) else []
            gate_low = bool(gd is None or gate_abstained or (gate_confidence or 0.0) < self.gate_fastpath_min_conf)
            if len(nodes) > 1 or pd.world == "BrowserWorld" or gate_low:
                plan = copy.deepcopy(pd.plan)
                plan.setdefault("planner_source", "tide-plan-v1" if pd.is_v1 else "planner")
                src = str(plan.get("planner_source") or ("tide-plan-v1" if pd.is_v1 else "planner"))
                stage = "planner_v1" if pd.is_v1 else "planner_v0"
                if not lookahead:
                    return finish(plan, src, stage, "planner_dag_dominance", **p_meta)
                initial = (plan, src, stage, "planner_dag_dominance")

        # Rule 3 — single-step paraphrase gate fast path.
        if initial is None and gate_confident and gplan_cand is not None:
            if not lookahead:
                return finish(gplan_cand, gate_src, gate_src, "gate_fastpath", **p_meta)
            initial = (gplan_cand, gate_src, gate_src, "gate_fastpath")

        # Rule 4 — fallback: confident planner, then confident gate, then abstain.
        if initial is None and planner_confident:
            plan = copy.deepcopy(pd.plan)
            plan.setdefault("planner_source", "tide-plan-v1" if pd.is_v1 else "planner")
            src = str(plan.get("planner_source") or ("tide-plan-v1" if pd.is_v1 else "planner"))
            stage = "planner_v1" if pd.is_v1 else "planner_v0"
            if not lookahead:
                return finish(plan, src, stage, "planner_fallback", **p_meta)
            initial = (plan, src, stage, "planner_fallback")
        if initial is None and gplan_cand is not None:
            if not lookahead:
                return finish(gplan_cand, gate_src, gate_src, "gate_fallback", **p_meta)
            initial = (gplan_cand, gate_src, gate_src, "gate_fallback")
        if initial is None:
            reason = "gate_abstained" if gate_abstained else ("gate_off" if gd is None else "low_confidence")
            if gate_error:
                reason += f":{gate_error}"
            if planner_error:
                reason += f":planner_error:{planner_error}"
            plan = _safe_ask("I am not confident enough to act on that. What should I do?", rev=rev,
                             notes="abstention")
            if not lookahead:
                return finish(plan, "refusal", "abstain", reason, **p_meta)
            return finish(plan, "refusal", "abstain", reason, **p_meta)

        plan0, source0, stage0, reason0 = initial
        wm_meta: dict[str, Any] | None = None
        if lookahead:
            initial_stage0 = stage0
            raw: list[tuple[dict, str, str]] = [(plan0, source0, stage0)]
            if l0_cand is not None:
                raw.append((l0_cand, "l0", "l0"))
            if pd is not None and planner_confident and isinstance(pd.plan, dict):
                pp = copy.deepcopy(pd.plan)
                pp.setdefault("planner_source", "tide-plan-v1" if pd.is_v1 else "planner")
                raw.append((pp, str(pp.get("planner_source")),
                            "planner_v1" if pd.is_v1 else "planner_v0"))
            if gplan_cand is not None:
                raw.append((copy.deepcopy(gplan_cand), gate_src, gate_src))
            cands: list[dict[str, Any]] = []
            seen: set[str] = set()
            for p, s, stg in raw:
                try:
                    key = json.dumps(p, sort_keys=True, separators=(",", ":"))
                except Exception:
                    continue
                if key in seen:
                    continue
                seen.add(key)
                safe = False
                try:
                    safe = bool(
                        isinstance(p, dict) and not _is_ask_only(p) and not is_safe_ask_plan(p)
                        and not validate_plan_dict(p)
                        and deterministic_critic_check(
                            p, state, ledger_ctx=ctx, utterance=text)[0]
                    )
                except Exception:
                    safe = False
                cands.append({"plan": p, "source": s, "stage": stg, "safe": safe})
            try:
                ranked = self.world_model.rank_plans(
                    state, [c["plan"] for c in cands], ledger_ctx=ctx)
                pred_by = {i: pr for i, pr in ranked}
                init_pred = pred_by[0]
                margin = float(getattr(self.world_model, "lookahead_margin", 0.05) or 0.0)
                chosen = 0
                for i, pr in ranked:
                    if i == 0 or not cands[i]["safe"]:
                        continue
                    if pr.error_detected:
                        continue
                    gain = float(pr.p_plan_ok) - float(init_pred.p_plan_ok)
                    if gain > 0.0 and gain + 1e-9 >= margin:
                        chosen = i
                        break
                if chosen != 0:
                    plan0 = cands[chosen]["plan"]
                    source0 = cands[chosen]["source"]
                    stage0 = "world_lookahead"
                    reason0 = "world_lookahead_reranked"
                sel_pred = pred_by[chosen]
                wm_meta = {
                    "mode": "lookahead",
                    "lookahead_reranked": bool(chosen != 0),
                    "initial_stage": str(initial_stage0),
                    "initial_p_plan_ok": round(float(init_pred.p_plan_ok), 6),
                    "selected_p_plan_ok": round(float(sel_pred.p_plan_ok), 6),
                    "candidates_evaluated": len(cands),
                }
                if chosen == 0 and source0 == "l0":
                    p_meta["l0_matched"] = True
            except Exception as exc:
                # Isolated failure: keep the normal selection untouched.
                wm_meta = {"mode": "lookahead", "error": f"{type(exc).__name__}: {exc}"}
        return finish(plan0, source0, stage0, reason0, world_model=wm_meta, **p_meta)

    def _selector_postprocess(self, dec: CascadeDecision, state: dict,
                              text: str, ctx: Any,
                              candidate_pool: list[dict[str, Any]]) -> CascadeDecision:
        """Round 18: additive selector hook after existing deterministic dominance.

        ``off`` returns immediately (zero selector work, ``selector`` stays
        None).  ``advisory`` runs over the deterministic-safe valid pool and
        attaches a summary while keeping the chosen plan.  ``rerank`` adopts
        the selector's safe preferred plan only when it is non-abstained and
        still passes hard guardrails inside the already-safe valid pool.
        """
        mode = self.selector_mode
        if mode == "off":
            return dec
        plan = dec.plan if isinstance(dec.plan, dict) else {}

        def _sha(obj: Any) -> str:
            try:
                raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            except Exception:
                raw = ""
            return hashlib.sha256(raw.encode("utf-8")).hexdigest()

        prev_hash = _sha(plan)
        summary: dict[str, Any] = {
            "schema": str(getattr(self.selector, "decision_schema", "tide.selector.decision.v0"))
            if self.selector is not None else "tide.selector.decision.v0",
            "mode": mode,
            "model": str(getattr(self.selector, "version", "tide-select-v0")),
            "feature_version": str(getattr(self.selector, "feature_version",
                                           "tide.selector.features.v0")),
            "weights_sha256": "",
            "applied": False,
            "abstained": True,
            "reason": "not_run",
            "selected_plan_sha256": None,
            "previous_plan_sha256": prev_hash,
            "selected_plan_unchanged": True,
            "safe_count": 0,
            "rejected_count": 0,
            "excluded_count": 0,
            "candidates_considered": 0,
            "score": 0.0,
            "calibrated_prob": 0.0,
            "margin": 0.0,
            "runner_up_margin": 0.0,
        }
        # Safety refusals, asks and critic safety dominance are never overridden
        # or reranked; advisory still attaches an explicit skipped summary.
        safety_locked = bool(
            dec.selected_stage in ("safety_refusal", "critic_veto", "critic_abstain", "abstain")
            or _is_ask_only(plan) or is_safe_ask_plan(plan)
        )
        if self.selector is None:
            summary["reason"] = "selector_unavailable"
            dec.selector = summary
            return dec
        try:
            summary["weights_sha256"] = str(getattr(self.selector, "weights_sha256", "") or "")
        except Exception:
            pass
        if safety_locked:
            summary["reason"] = "safety_dominance"
            dec.selector = summary
            return dec

        # Build the deterministic-safe valid pool.  Never revive a candidate
        # rejected by guardrails, plan validation, deterministic critic checks,
        # critic gate dominance, or that is an ask/abstention.
        pool: list[dict[str, Any]] = []
        seen: set[str] = set()
        excluded = 0
        for p in candidate_pool:
            if not isinstance(p, dict):
                continue
            key = _sha(p)
            if key in seen:
                continue
            seen.add(key)
            try:
                allowed, _g_reason = check_candidate_guardrails(p, state, ledger=ctx)
            except Exception:
                allowed = False
            if not allowed or _is_ask_only(p) or is_safe_ask_plan(p):
                excluded += 1
                continue
            try:
                if validate_plan_dict(p):
                    excluded += 1
                    continue
            except Exception:
                excluded += 1
                continue
            try:
                ok_c, _c_reasons = deterministic_critic_check(
                    p, state, ledger_ctx=ctx, utterance=text)
            except Exception:
                ok_c = False
            if not ok_c:
                excluded += 1
                continue
            if self.critic is not None and self.critic_mode != "off":
                try:
                    cdec = self.critic.review(p, state, ledger_ctx=ctx, utterance=text)
                    if str(getattr(cdec, "verdict", "")) != "accept":
                        excluded += 1
                        continue
                except Exception:
                    excluded += 1
                    continue
            if self.world_model is not None and self.world_model_mode == "lookahead":
                try:
                    rollout = self.world_model.rollout_plan(state, p, ledger_ctx=ctx)
                    if bool(getattr(rollout, "error_detected", False)):
                        excluded += 1
                        continue
                except Exception:
                    excluded += 1
                    continue
            pool.append(copy.deepcopy(p))
        summary["excluded_count"] = int(excluded)
        if not pool:
            summary["reason"] = "no_safe_pool"
            dec.selector = summary
            return dec
        try:
            if isinstance(self.selector, PlanSelectorV1):
                res = self.selector.select(
                    state, text, pool, ledger=ctx, signals=None,
                    world_model=self.world_model, plancheck=self.plancheck)
            else:
                res = self.selector.select(state, text, pool, ledger=ctx, signals=None)
        except Exception as exc:
            summary["reason"] = f"selector_error:{type(exc).__name__}"
            dec.selector = summary
            return dec
        safe_hashes = {_sha(p): p for p in pool}
        summary.update({
            "safe_count": int(res.safe_count),
            "rejected_count": int(res.rejected_count),
            "abstained": bool(res.abstained),
            "reason": str(res.reason or ""),
            "score": round(float(res.score), 6),
            "calibrated_prob": round(float(res.calibrated_prob), 6),
            "margin": round(float(res.margin), 6),
            "runner_up_margin": round(float(res.runner_up_margin), 6),
            "candidates_considered": len(pool),
        })
        sel_hash = None
        if isinstance(res.selected, dict):
            sel_hash = _sha(res.selected)
            if sel_hash not in safe_hashes:
                sel_hash = None
        if sel_hash is not None:
            summary["selected_plan_sha256"] = sel_hash
        if mode == "rerank" and (not res.abstained) and sel_hash is not None:
            try:
                allowed_sel, _rs = check_candidate_guardrails(res.selected, state, ledger=ctx)
            except Exception:
                allowed_sel = False
            if allowed_sel:
                if sel_hash != prev_hash:
                    chosen = copy.deepcopy(res.selected)
                    dec.plan = chosen
                    dec.planner_source = str(chosen.get("planner_source") or dec.planner_source or "selector")
                    dec.selected_stage = "selector_rerank"
                    dec.reason = "selector_reranked"
                    summary["applied"] = True
                    summary["selected_plan_unchanged"] = False
        dec.selector = summary
        return dec

    # -- Round 20 pre-execution plancheck (default off; zero work) ----------
    def _plancheck_postprocess(self, dec: CascadeDecision, state: Any, text: str,
                               ctx: Any, rev: Any = None) -> CascadeDecision:
        """Attach/apply the learned plancheck after selector/safety dominance.

        ``off`` returns immediately (zero scoring, ``plancheck`` stays None).
        Safety refusals and abstain/ask plans are never weakened: they get an
        applied=False ``safety_dominance`` summary.  In advisory mode the
        decision summary is attached and the plan is unchanged.  In gate mode a
        veto/abstain replaces the plan with a safe read-risk ``ask`` plan (zero
        dispatch) while an accept keeps the plan unchanged.
        """
        mode = self.plancheck_mode
        if mode == "off":
            return dec
        stage = str(getattr(dec, "selected_stage", "") or "")
        try:
            askish = bool(is_safe_ask_plan(dec.plan)) or _is_ask_only(dec.plan)
        except Exception:
            askish = False
        if stage in ("safety_refusal", "abstain") or askish:
            if stage == "safety_refusal" or "veto" in stage:
                v = "veto"
            else:
                v = "abstain"
            dec.plancheck = {
                "schema": PLANCHECK_DECISION_SCHEMA,
                "mode": mode, "applied": False, "reason": "safety_dominance",
                "verdict": v, "hard_veto": stage == "safety_refusal",
                "model_version": PLANCHECK_VERSION,
            }
            return dec
        obj = self.plancheck
        if obj is None:
            dec.plancheck = {
                "schema": PLANCHECK_DECISION_SCHEMA, "mode": mode,
                "applied": False, "reason": "plancheck_unavailable",
                "verdict": "abstain", "model_version": PLANCHECK_VERSION,
            }
            return dec
        try:
            d = obj.review(dec.plan, state, ledger_ctx=ctx, utterance=text,
                           world_model=self.world_model)
        except Exception as exc:
            dec.plancheck = {
                "schema": PLANCHECK_DECISION_SCHEMA, "mode": mode,
                "applied": False, "reason": f"plancheck_error:{type(exc).__name__}",
                "verdict": "abstain", "model_version": PLANCHECK_VERSION,
            }
            return dec
        summary = d.to_dict()
        summary["mode"] = mode
        if mode == "advisory":
            summary["applied"] = False
            dec.plancheck = summary
            return dec
        if d.verdict == "accept":
            summary["applied"] = False
            dec.plancheck = summary
            return dec
        v = d.verdict if d.verdict in ("veto", "abstain") else "abstain"
        q = (f"I paused before running that plan (plancheck {v}: {d.reason}). "
             "Could you confirm or clarify what you want?")
        notes = f"plancheck_{v}:{d.reason}"
        try:
            ask = _safe_ask(q, rev=(None if rev is None else int(rev)), notes=notes)
        except Exception:
            summary["applied"] = False
            dec.plancheck = summary
            return dec
        src = f"plancheck_{v}"
        ask["planner_source"] = src
        summary["applied"] = True
        dec.plan = ask
        dec.planner_source = src
        dec.selected_stage = src
        dec.reason = str(d.reason)
        dec.plancheck = summary
        return dec

    def _world_payload(self, state: Any, plan: Any, ctx: Any, *,
                       mode: str | None = None, meta: dict[str, Any] | None = None) -> dict | None:
        """Compact, JSON-safe world-model receipt payload (never raises)."""
        wm_mode = self.world_model_mode if mode is None else str(mode)
        if self.world_model is None or wm_mode == "off":
            return None
        try:
            rollout = self.world_model.rollout_plan(state, plan, ledger_ctx=ctx,
                                                    include_steps=True)
            payload = rollout.to_receipt_dict()
            payload["mode"] = wm_mode
            if wm_mode == "lookahead":
                payload.setdefault("lookahead_reranked", False)
                payload["initial_stage"] = str((meta or {}).get("initial_stage") or "selected")
                payload["initial_p_plan_ok"] = round(
                    float((meta or {}).get("initial_p_plan_ok", payload.get("p_plan_ok", 0.0))), 6)
                payload["selected_p_plan_ok"] = round(float(rollout.p_plan_ok), 6)
                payload["candidates_evaluated"] = int((meta or {}).get("candidates_evaluated", 1) or 1)
                payload["rollout"] = rollout.to_receipt_dict()
            if meta:
                for k, v in meta.items():
                    if v is not None:
                        payload[k] = copy.deepcopy(v)
            return payload
        except Exception as exc:
            base: dict[str, Any] = {
                "schema": "tide.world.v0", "model_version": "tide-world-v0",
                "mode": wm_mode, "error": f"{type(exc).__name__}: {exc}",
            }
            if meta:
                for k, v in meta.items():
                    if v is not None:
                        base[k] = copy.deepcopy(v)
            return base


@dataclass
class PendingConfirmation:
    turn_id: str
    utterance: str
    reason: str
    risk: str
    rev: int
    plan: dict
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "turn_id": self.turn_id,
            "utterance": self.utterance,
            "reason": self.reason,
            "risk": self.risk,
            "rev": int(self.rev),
            "plan": copy.deepcopy(self.plan),
            "created_at": float(self.created_at),
        }


# ---------------------------------------------------------------------------
# Speculation adapter + conductor ledger executor
# ---------------------------------------------------------------------------


class _LedgerSpecAdapter:
    """Thin deterministic-world shim with the DriftEngine execute shape.

    Used only by ``tide.speculate.Speculator`` for speculative pre-execution
    on in-process worlds (``TideSim`` / ``MultiAppWorld`` / ``BrowserWorld``).
    Committed execution never goes through this adapter: it goes through the
    real ``tide.executor.LedgerExecutor``.
    """

    live = False

    def __init__(self, world: Any):
        self.world = world
        self.last_before_state: dict | None = None
        self.last_after_state: dict | None = None
        self.last_mapped = None

    def execute(self, action: dict, *, expect=None, settle_ms: float = 0.0) -> Outcome:
        self.last_mapped = None
        action = copy.deepcopy(action) if isinstance(action, dict) else action
        try:
            before = self.world.snapshot()
            self.last_before_state = before.to_dict() if hasattr(before, "to_dict") else copy.deepcopy(before)
        except Exception:
            self.last_before_state = None
        try:
            res = self.world.step(action)
        except Exception as e:
            self.last_after_state = None
            return Outcome(ok=False, verified=False, effect="", error=f"{type(e).__name__}: {e}")
        try:
            after = self.world.snapshot()
            self.last_after_state = after.to_dict() if hasattr(after, "to_dict") else copy.deepcopy(after)
        except Exception:
            self.last_after_state = None
        ok = bool(getattr(res, "ok", False))
        verified = bool(ok and getattr(res, "verified", False))
        if verified and expect is not None:
            try:
                verified = bool(goal_ok(expect, self.world.goal_view()))
            except Exception:
                verified = False
            if not verified and not getattr(res, "error", None):
                res.error = EXPECT_ERROR
        return Outcome(
            ok=ok, verified=verified,
            effect=str(getattr(res, "effect", "") or ""),
            state_hash=state_digest(self.last_after_state) if isinstance(self.last_after_state, dict) else "",
            latency_ms=float(getattr(res, "latency_ms", 0.0) or 0.0),
            error=getattr(res, "error", None),
        )

    def close(self) -> None:
        return None


class _ConductorLedgerExecutor:
    """VoicePipeline/Speculator-compatible executor over real LedgerExecutor.

    * dry-run (``live=False``): evaluates cancel / ask / destructive /
      stale-revision guards, emits ``dry_run`` NodeReceipts, never calls
      ``ledger.apply`` or the world, zero rev delta.
    * live in-process (sim / multiapp / browser): delegates every node to
      ``tide.executor.LedgerExecutor`` (single source of truth for guards,
      six clocks, expect and VerifierV0); captures NodeReceipt + verifier +
      undoable and fires ``on_node_complete`` after each verified node.
    * live mac: delegates to the real ``DriftLedgerExecutor``.
    """

    def __init__(self, ledger: Ledger, *, world: Any = None, spec_engine: Any = None,
                 inner: Any = None, mode: str = "world", allow_destructive: bool = False,
                 verifier: Any = None, verifier_mode: str = "advisory",
                 on_node_complete: Any = None, settle_ms: float = 0.0,
                 loop_guard: bool = True):
        self.ledger = ledger
        self.world = world
        self.engine = spec_engine
        self.mode = mode
        self.allow_destructive = bool(allow_destructive)
        self.check_rev = True
        self.loop_guard = bool(loop_guard)
        self.settle_ms = float(settle_ms)
        self.on_node_complete = on_node_complete
        self.verifier = verifier
        self.verifier_mode = str(verifier_mode)
        self.clock: Clock | None = None
        self.cancel_token = None
        self.plan_rev: int | None = None
        self.live = False
        self.node_receipts: list[NodeReceipt] = []
        self._own_revs: set[int] = set()
        self._lock = threading.RLock()
        if mode == "mac" and inner is not None:
            self.inner = inner
        else:
            self.inner = LedgerExecutor(
                ledger, allow_destructive=self.allow_destructive,
                check_key_rev=True, loop_guard=self.loop_guard, clock=None,
                verifier=self.verifier if self.verifier is not None else None,
                verifier_mode=self.verifier_mode if self.verifier is not None else "off",
            )

    # -- lifecycle -----------------------------------------------------------
    def reset_turn(self, *, clock: Clock | None, cancel_token, plan_rev: int | None,
                   live: bool, pre_mapped: dict | None = None,
                   seed_own_revs: set[int] | None = None,
                   mapped_state_hash: str | None = None) -> None:
        with self._lock:
            self.clock = clock
            self.cancel_token = cancel_token
            self.plan_rev = plan_rev
            self.live = bool(live)
            self.node_receipts = []
            self._own_revs = set(seed_own_revs or ())
        if self.mode == "mac" and hasattr(self.inner, "reset_turn"):
            self.inner.reset_turn(
                clock=clock, cancel_token=cancel_token, plan_rev=plan_rev,
                live=bool(live), pre_mapped=pre_mapped,
                seed_own_revs=set(seed_own_revs or ()),
                mapped_state_hash=mapped_state_hash,
            )
        elif hasattr(self.inner, "clock"):
            self.inner.clock = clock

    @staticmethod
    def _as_node(node) -> Node:
        if isinstance(node, Node):
            return node
        if isinstance(node, dict):
            if "action" in node and "id" in node:
                return Node(
                    id=str(node["id"]), action=node["action"],
                    deps=tuple(node.get("deps") or ()), key=node.get("key"),
                    optional=bool(node.get("optional", False)),
                    risk=node.get("risk", "reversible"), expect=node.get("expect"),
                )
            return Node(id=str(node.get("id", "node")), action=node)
        raise TypeError(f"expected Node or dict, got {type(node).__name__}")

    def _mark(self, name: str, node: Node, **kw: Any) -> None:
        clock = self.clock
        if clock is not None:
            try:
                clock.mark(name, node=node.id, key=node.key, **kw)
            except Exception:
                pass

    def _record(self, node: Node, *, op: str, status: str, ok: bool, verified: bool,
                effect: str, error: str | None, refusal_reason: str | None,
                drift_calls: list, before_hash: str, after_hash: str,
                rev: int | None, elapsed_ms: float, undoable: bool,
                verifier: dict | None = None) -> NodeReceipt:
        rec = NodeReceipt(
            id=node.id, op=op, risk=node.risk, key=node.key, status=status,
            ok=bool(ok), verified=bool(verified), effect=effect or "", error=error,
            refusal_reason=refusal_reason, drift_calls=list(drift_calls or []),
            before_hash=before_hash, after_hash=after_hash, rev=rev,
            elapsed_ms=float(elapsed_ms), undoable=bool(undoable),
            verifier=verifier,
        )
        with self._lock:
            self.node_receipts.append(rec)
        return rec

    def _notify(self, rec: NodeReceipt, t0: float) -> None:
        cb = self.on_node_complete
        if cb is None:
            return
        try:
            cb(rec, t0)
        except Exception:
            pass

    def _stale(self, rev: int) -> bool:
        if not self.check_rev or self.plan_rev is None:
            return False
        if rev == self.plan_rev or rev in self._own_revs:
            return False
        if rev > self.plan_rev:
            try:
                events = self.ledger.events(self.plan_rev)
            except Exception:
                events = []
            if events and all(
                str(e.get("cause", "") or "").startswith(("action:", "speculate"))
                for e in events
            ):
                return False
        return True

    def _refusal(self, node: Node, op: str, status: str, reason: str, *,
                 before_hash: str, t0: float, calls: list | None = None,
                 before_rev: int | None = None, before_key: int | None = None) -> Outcome:
        self._mark("dispatch.start", node)
        self._mark("dispatch.end", node)
        self._mark("response.start", node)
        self._mark("response.end", node, rev=self.ledger.rev)
        self._mark("feedback.start", node)
        rec = self._record(
            node, op=op, status=status, ok=False, verified=False, effect="",
            error=reason, refusal_reason=reason, drift_calls=list(calls or []),
            before_hash=before_hash, after_hash=before_hash, rev=self.ledger.rev,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0, undoable=False,
        )
        out = Outcome(ok=False, verified=False, effect="", error=reason)
        out.rev = self.ledger.rev  # type: ignore[attr-defined]
        out.verified_expect = False if node.expect is not None else None  # type: ignore[attr-defined]
        out.node_status = status  # type: ignore[attr-defined]
        out.receipt = rec  # type: ignore[attr-defined]
        self._notify(rec, time.perf_counter())
        self._mark("feedback.end", node)
        return out

    def __call__(self, node) -> Outcome:
        node = self._as_node(node)
        if self.mode == "mac" and self.live:
            # Delegate committed mac execution to the real DriftLedgerExecutor.
            if hasattr(self.inner, "clock"):
                self.inner.clock = self.clock
            n0 = len(getattr(self.inner, "node_receipts", []))
            out = self.inner(node)
            for rec in list(getattr(self.inner, "node_receipts", []))[n0:]:
                with self._lock:
                    self.node_receipts.append(rec)
            return out

        clock = self.clock
        t0 = time.perf_counter()
        op = str(node.action.get("op", "")) if isinstance(node.action, dict) else ""
        act_digest = digest(node.action)
        self._mark("observation.start", node)
        before_rev = self.ledger.rev
        before_key = self.ledger.key_rev(node.key) if node.key is not None else None
        before_hash = self.ledger.digest()
        self._mark("observation.end", node, rev=before_rev)
        self._mark("transport.start", node)
        self._mark("transport.end", node)
        self._mark("inference.start", node)

        status: str | None = None
        refusal: str | None = None
        if self.cancel_token is not None and self.cancel_token():
            status, refusal = "cancelled", "cancelled: newer request or interrupt"
        elif op == "ask":
            status = "refused" if node.id == "safety.ask" else "ask"
            refusal = str(node.action.get("question") or "clarification required")
        elif node.risk == "destructive" and not self.allow_destructive:
            status, refusal = "refused", DESTRUCTIVE_ERROR
        elif self._stale(before_rev):
            status = "refused"
            refusal = f"stale state: plan was for rev {self.plan_rev}; ledger is at rev {before_rev}"
        elif self.loop_guard and op not in ("ask", "wait", "done"):
            with self._lock:
                if getattr(self.inner, "_noop", {}).get((node.key, act_digest)) == before_hash:
                    status, refusal = "refused", LOOP_ERROR
        self._mark("inference.end", node, refused=status is not None)
        if status is not None:
            return self._refusal(node, op, status, refusal or "refused",
                                 before_hash=before_hash, t0=t0)

        if not self.live:
            self._mark("dispatch.start", node)
            if op in ("wait", "done"):
                effect = f"dry-run: {op}"
            else:
                effect = f"dry-run: {op}"
            self._mark("dispatch.end", node)
            self._mark("response.start", node)
            rec = self._record(
                node, op=op, status="dry_run", ok=True, verified=False,
                effect=effect, error="dry-run (no input sent)", refusal_reason=None,
                drift_calls=[], before_hash=before_hash, after_hash=before_hash,
                rev=self.ledger.rev,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0, undoable=False,
            )
            self._mark("response.end", node, rev=self.ledger.rev)
            self._mark("feedback.start", node)
            out = Outcome(ok=True, verified=False, effect=effect, error="dry-run (no input sent)")
            out.rev = self.ledger.rev  # type: ignore[attr-defined]
            out.verified_expect = None  # type: ignore[attr-defined]
            out.node_status = "dry_run"  # type: ignore[attr-defined]
            out.receipt = rec  # type: ignore[attr-defined]
            self._notify(rec, time.perf_counter())
            self._mark("feedback.end", node)
            return out

        # Committed live in-process execution: real LedgerExecutor guards.
        if hasattr(self.inner, "clock"):
            self.inner.clock = clock
        self._mark("dispatch.start", node)
        try:
            out = self.inner(node)
        except Exception as e:
            out = Outcome(ok=False, verified=False, effect="",
                          error=f"{type(e).__name__}: {e}")
        self._mark("dispatch.end", node)
        self._mark("response.start", node)
        rev_after = self.ledger.rev
        with self._lock:
            for r in range(before_rev + 1, rev_after + 1):
                self._own_revs.add(r)
        self._mark("response.end", node, rev=rev_after)
        try:
            after_hash = self.ledger.digest()
        except Exception:
            after_hash = before_hash
        verified = bool(getattr(out, "ok", False) and getattr(out, "verified", False))
        rec_status = "ok" if verified else "error"
        undoable = bool(
            node.risk == "reversible" and verified
            and op not in ("wait", "done", "undo", "ask")
        )
        self._mark("feedback.start", node)
        vdict = getattr(out, "verifier", None) if isinstance(getattr(out, "verifier", None), dict) else None
        rec = self._record(
            node, op=op, status=rec_status, ok=bool(getattr(out, "ok", False)),
            verified=verified, effect=str(getattr(out, "effect", "") or ""),
            error=getattr(out, "error", None), refusal_reason=None, drift_calls=[],
            before_hash=before_hash, after_hash=after_hash, rev=rev_after,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0, undoable=undoable,
            verifier=vdict,
        )
        out.rev = rev_after  # type: ignore[attr-defined]
        out.verified_expect = bool(verified) if node.expect is not None else None  # type: ignore[attr-defined]
        out.node_status = rec_status  # type: ignore[attr-defined]
        out.receipt = rec  # type: ignore[attr-defined]
        self._notify(rec, time.perf_counter())
        self._mark("feedback.end", node)
        return out

    def execute(self, node) -> Outcome:
        return self(node)

    def refuse_node(self, node, status: str, reason: str) -> Outcome:
        """Emit a refusal/dry receipt without touching the world or ledger."""
        node = self._as_node(node)
        t0 = time.perf_counter()
        op = str(node.action.get("op", "")) if isinstance(node.action, dict) else ""
        self._mark("observation.start", node)
        before_rev = self.ledger.rev
        before_hash = self.ledger.digest()
        self._mark("observation.end", node, rev=before_rev)
        self._mark("transport.start", node)
        self._mark("transport.end", node)
        self._mark("inference.start", node)
        self._mark("inference.end", node, refused=True)
        return self._refusal(node, op, status, reason, before_hash=before_hash, t0=t0)


# ---------------------------------------------------------------------------
# TideConductor — multi-world VoicePipeline-compatible session
# ---------------------------------------------------------------------------


_CONFIRM_PHRASES = {"confirm", "yes, proceed", "yes proceed", "yes. proceed"}
_DENY_PHRASES = {"no", "cancel", "deny", "no, cancel", "no cancel"}


def _norm_verb(text: str) -> str:
    s = " ".join(str(text or "").strip().lower().rstrip("!.").split())
    return s


def _confirmation_verb(text: str) -> str | None:
    s = _norm_verb(text)
    if s in _CONFIRM_PHRASES:
        return "confirm"
    if s in _DENY_PHRASES:
        return "deny"
    return None


class TideConductor(_LiveSessionBase):
    """One safe-by-default conductor for all Tide worlds.

    Exposes the full ``VoicePipeline``/``LiveSession`` session interface plus
    multi-turn helpers: ``confirm_pending``, ``deny_pending``,
    ``observe_external``, ``undo_last``, ``history``, ``status``,
    ``export_traces``, ``export_events`` and ``close``.
    """

    def __init__(self, config: ConductorConfig | None = None, *,
                 world_instance: Any = None, ledger: Ledger | None = None,
                 gate: Any = None, planner: Any = None, verifier: Any = None,
                 engine: Any = None, observer: Any = None, speak: Any = None,
                 speculate: Any = None, world_start: dict | None = None,
                 latency_scale: float = 1.0, op_delay_ms: float = 0.0,
                 source: str | Path | None = None, live: bool | None = None,
                 allow_destructive: bool | None = None,
                 max_parallel: int | None = None,
                 browser_transport: Any = None,
                 stream_intent: Any = None,
                 world_model: Any = None,
                 flywheel_recorder: Any = None,
                 selector: Any = None,
                 plancheck: Any = None):
        cfg = config if config is not None else profile_config(DEFAULT_PROFILE)
        if not isinstance(cfg, ConductorConfig):
            raise TypeError("config must be a ConductorConfig")
        over: dict[str, Any] = {}
        if live is not None:
            over["live"] = bool(live)
        if allow_destructive is not None:
            over["allow_destructive"] = bool(allow_destructive)
        if max_parallel is not None:
            over["max_parallel"] = int(max_parallel)
        if over:
            cfg = replace(cfg, **over)
        self.config = cfg
        self.source = None if source is None else str(source)
        self.pending_confirmation: PendingConfirmation | None = None
        self._last_cascade: CascadeDecision | None = None
        self._last_cascade_text: str | None = None
        self._observer_started = False

        # ---- build world / ledger / observer / engine --------------------
        world: Any = None
        platform_observer: Any = observer
        obs = observer
        world_kind = cfg.world
        ledger_obj = ledger
        engine_obj = engine
        state_fn = None
        if world_instance is not None:
            world = world_instance
            try:
                if hasattr(world, "snapshot"):
                    snap = world.snapshot()
                    wd = snap.to_dict() if hasattr(snap, "to_dict") else snap
                    world_kind = {"TideSim": "sim", "MultiAppWorld": "multiapp",
                                  "BrowserWorld": "browser"}.get(detect_world(wd), cfg.world)
            except Exception:
                world_kind = cfg.world
            ledger_obj = ledger_obj if ledger_obj is not None else Ledger(world)
            if world_kind == "browser" and obs is None:
                obs = DomObserver(world, ledger_obj)
        elif cfg.world == "sim":
            world = TideSim(world_start or {})
            ledger_obj = ledger_obj if ledger_obj is not None else Ledger(world)
        elif cfg.world == "multiapp":
            world = MultiAppWorld(world_start or {}, latency_scale=float(latency_scale))
            ledger_obj = ledger_obj if ledger_obj is not None else Ledger(world)
        elif cfg.world == "browser":
            if browser_transport is not None:
                transport = browser_transport
            elif cfg.browser_backend == "chromium":
                transport = NodePlaywrightTransport()
            else:
                transport = FakeBrowserTransport(op_delay_ms=float(op_delay_ms))
            world = BrowserWorld(transport, world_start)
            ledger_obj = ledger_obj if ledger_obj is not None else Ledger(world)
            if obs is None:
                obs = DomObserver(world, ledger_obj)
        else:  # mac
            if cfg.live:
                trusted = False
                try:
                    from .mac import trust as _mac_trust
                    trusted = bool(_mac_trust())
                except Exception:
                    trusted = False
                if not trusted:
                    raise RuntimeError(
                        "mac live requires macOS Accessibility trust; grant "
                        "Accessibility in System Settings or use mac-dry-run "
                        "(read-only, zero OS input)"
                    )
            ledger_obj = ledger_obj if ledger_obj is not None else Ledger()
            if obs is None:
                try:
                    from .mac import app_snapshot
                    from .observer import MacObserver
                    obs = MacObserver(ledger=ledger_obj, snapshot_fn=app_snapshot)
                except Exception:
                    obs = None
            if obs is not None:
                try:
                    obs.observe_once("poll")
                except Exception as e:
                    self._mac_seed_error = f"{type(e).__name__}: {e}"
            if ledger_obj.rev == 0 and obs is not None:
                try:
                    take = getattr(obs, "_take_snapshot", None)
                    snap = take() if callable(take) else None
                    if isinstance(snap, dict):
                        ledger_obj.ingest_snapshot(snap, source="baseline", what="baseline", cause="external")
                except Exception as e:
                    self._mac_seed_error = f"{type(e).__name__}: {e}"
            if engine_obj is None:
                state_fn = getattr(obs, "_take_snapshot", None) if obs is not None else None
                engine_obj = DriftEngine(live=bool(cfg.live), source=source, state_fn=state_fn, settle_ms=250.0)
        self.world = world
        self.world_kind = world_kind
        self.ledger = ledger_obj
        if ledger_obj is None:
            raise ValueError("ledger could not be constructed")
        self.observer = obs
        if self.world_kind == "mac" and self.observer is None:
            # keep attribute for LiveSession status/seed compatibility
            self.observer = None
        if self.world_kind != "mac":
            self.world_kind = world_kind
            self._world_obj = world
        else:
            self._world_obj = None
        if isinstance(self.observer, DomObserver):
            self.observer.ledger = self.ledger

        # ---- models ------------------------------------------------------
        # Forward-dynamics world model (Round 14; off by default so legacy
        # behaviour and receipt shapes stay byte-identical).  Loaded before the
        # gate so a GateV2 can receive the world-model object when available.
        world_model_obj: Any = None
        if cfg.world_model != "off":
            world_model_obj = (
                world_model if world_model is not None else
                WorldModelV0.load(_model_path(
                    cfg.world_model_path, "models/tide-world-v0/weights.json"))
            )
        self._world_model_obj = world_model_obj
        if cfg.gate == "v1":
            if gate is None:
                gate = GateV1.load(_model_path(cfg.gate_model, "models/tide-gate-v1"))
        elif cfg.gate == "v2":
            if gate is None:
                gate = GateV2.load(
                    _model_path(cfg.gate_v2_model, "models/tide-gate-v2"),
                    world_model=world_model_obj)
        else:
            gate = None
        if planner is None:
            if cfg.planner == "v1":
                planner = PlannerV1.load(_model_path(cfg.planner_model, "models/tide-plan-v1"))
            else:
                v0_path = _model_path(cfg.planner_model, "models/tide-plan-v0/weights.json")
                if v0_path.is_dir():
                    v0_path = v0_path / "weights.json"
                planner = Planner.load(v0_path)
        if cfg.verifier == "off":
            verifier_obj = None
        else:
            verifier_obj = verifier if verifier is not None else VerifierV0.load(
                _model_path(cfg.verifier_model, "models/tide-verifier-v0")
            )
        # Streaming partial-intent model (off by default; additive).
        intent_obj: Any = None
        if stream_intent is not None:
            if isinstance(stream_intent, str):
                key = _norm_speak(stream_intent)
                if key == "v0":
                    from .stream_intent import StreamingIntentModel as _SIM
                    intent_obj = _SIM.load(_model_path(cfg.stream_intent_model, "models/tide-intent-v0"))
                elif key not in ("", "off"):
                    raise ValueError("stream_intent must be one of off, v0")
            else:
                intent_obj = stream_intent
        elif cfg.stream_intent == "v0":
            from .stream_intent import StreamingIntentModel as _SIM
            intent_obj = _SIM.load(_model_path(cfg.stream_intent_model, "models/tide-intent-v0"))
        self._intent_obj = intent_obj
        self._gate_obj = gate
        self._planner_obj = planner
        self._verifier_obj = verifier_obj
        # Pre-execution critic (Round 13; off by default so legacy behaviour is
        # byte-identical).  Missing weights fail closed at construction time.
        critic_obj: Any = None
        if cfg.critic != "off":
            critic_obj = CriticV0.load(_model_path(cfg.critic_model, "models/tide-critic-v0"))
        self._critic_obj = critic_obj
        # Round 18 additive preference selector (default off; zero work / zero
        # model loads when off).  Loaded only when selector != off and not
        # injected; corrupt/missing weights fail closed (ValueError).
        selector_obj: Any = None
        if cfg.selector != "off":
            if selector is not None:
                selector_obj = selector
            elif cfg.selector_version == "v1" or cfg.selector_v1_model is not None:
                selector_obj = PlanSelectorV1.load(
                    _model_path(cfg.selector_v1_model or cfg.selector_model,
                                "models/tide-select-v1/weights.json"))
            elif cfg.selector_model is not None:
                selector_obj = load_any_selector(
                    _model_path(cfg.selector_model, "models/tide-select-v0/weights.json"))
            else:
                selector_obj = PlanSelectorV0.load(
                    _model_path(None, "models/tide-select-v0/weights.json"))
        self._selector_obj = selector_obj
        # Round 20 additive pre-execution plancheck (default off: zero load /
        # zero scoring).  Loaded only when config.plancheck != "off".
        plancheck_obj: Any = None
        if cfg.plancheck != "off":
            if plancheck is not None:
                plancheck_obj = plancheck
            else:
                from .plancheck import PlanCheckV0
                plancheck_obj = PlanCheckV0.load(
                    _model_path(cfg.plancheck_model, "models/tide-plancheck-v0/weights.json"))
        self._plancheck_obj = plancheck_obj
        self.cascade = ConductorCascade(
            gate=gate, planner=planner, l0_enabled=bool(cfg.l0_enabled),
            gate_fastpath_min_conf=float(cfg.gate_fastpath_min_conf),
            critic_mode=cfg.critic, critic=critic_obj,
            world_model=world_model_obj, world_model_mode=cfg.world_model,
            selector_mode=cfg.selector, selector=selector_obj,
            plancheck_mode=cfg.plancheck, plancheck=plancheck_obj,
        )

        # ---- super (LiveSession) for voice/speculation base --------------
        spec_arg = speculate if speculate is not None else cfg.speculate
        speak_arg = speak if speak is not None else cfg.speak
        if self.world_kind == "mac":
            super_engine = engine_obj
            super_observer = obs
            sf = state_fn if state_fn is not None else getattr(obs, "_take_snapshot", None)
        else:
            super_engine = _LedgerSpecAdapter(world)
            super_observer = obs
            sf = self.ledger.snapshot
        _LiveSessionBase.__init__(
            self,
            ledger=self.ledger, engine=super_engine, observer=super_observer,
            planner=None, live=bool(cfg.live),
            allow_destructive=bool(cfg.allow_destructive),
            check_rev=True, loop_guard=True,
            max_parallel=int(cfg.max_parallel), settle_ms=250.0 if self.world_kind == "mac" else 0.0,
            state_fn=sf, speculate=spec_arg, speak=speak_arg, gate=None,
            verifier=verifier_obj, verifier_mode=cfg.verifier,
            stream_intent=intent_obj,
        )
        self.planner = planner
        self.gate = gate
        self.config = cfg
        # The wrapper is the single executor used by handle_request/speculation.
        if self.world_kind == "mac":
            self.executor = _ConductorLedgerExecutor(
                self.ledger, mode="mac", inner=self.executor,
                spec_engine=engine_obj, allow_destructive=bool(cfg.allow_destructive),
                on_node_complete=self._on_node_complete,
                verifier=verifier_obj, verifier_mode=cfg.verifier if verifier_obj is not None else "off",
            )
            self.executor.engine = engine_obj
        else:
            spec_adapter = _LedgerSpecAdapter(world)
            self.executor = _ConductorLedgerExecutor(
                self.ledger, world=world, spec_engine=spec_adapter, mode="world",
                allow_destructive=bool(cfg.allow_destructive),
                verifier=verifier_obj,
                verifier_mode=cfg.verifier if verifier_obj is not None else "off",
                on_node_complete=self._on_node_complete,
            )
        # LiveSession set these; make sure the conductor-facing speculator uses
        # the wrapper's engine (already set on the wrapper itself).
        self.engine = engine_obj if self.world_kind == "mac" else super_engine
        if self.speculator is not None and world_model_obj is not None:
            self.speculator._world_model = world_model_obj
            self.speculator._world_model_gate = bool(cfg.world_model == "lookahead")
        # Round 17 additive: opt-in flywheel recorder (default off, no receipt change).
        self._flywheel_recorder: Any = None
        if flywheel_recorder is not None:
            self._flywheel_recorder = flywheel_recorder
        elif cfg.flywheel_record:
            from .flywheel import ExperienceRecorder

            self._flywheel_recorder = ExperienceRecorder(
                cfg.flywheel_dir,
                enabled=True,
                provenance=("live_conductor" if self.world_kind == "mac" else "sim_conductor"),
            )

    # -- additive flywheel capture helpers (zero effect when not recording) --
    def _flywheel_active(self) -> bool:
        rec = getattr(self, "_flywheel_recorder", None)
        return rec is not None and bool(getattr(rec, "enabled", True))

    def _flywheel_before(self) -> tuple[Any, int, dict] | None:
        if not self._flywheel_active():
            return None
        try:
            snap = self.ledger.snapshot()
            rev = self.ledger.rev
            ctx = ledger_context_from_ledger(self.ledger, window=3).to_dict()
            return (snap, rev, ctx)
        except Exception:
            return None

    def _flywheel_record(self, receipt: Any, captured: Any) -> None:
        if not self._flywheel_active() or captured is None:
            return
        try:
            before_raw, before_rev, ctx_before = captured
            after_raw = self.ledger.snapshot()
            try:
                delta = self.ledger.delta(before_rev)
            except Exception:
                delta = {}
            world_name = {"sim": "TideSim", "multiapp": "MultiAppWorld",
                          "browser": "BrowserWorld", "mac": "MultiAppWorld"}.get(
                getattr(self, "world_kind", "multiapp"), "MultiAppWorld")
            rec = self._flywheel_recorder
            rec.record_turn(
                receipt,
                before_state=before_raw,
                after_state=after_raw,
                delta=delta,
                ledger_ctx=ctx_before,
                undo_receipts=None,
                world=world_name,
                slice_name=None,
            )
        except Exception:
            # capture must never break execution
            pass

    # -- cascade planning hooks used by StreamIntentBuffer/Speculator -----
    def _cascade_decide(self, text: str, state: dict, *, rev: int | None = None,
                        ledger_ctx: Any = None) -> CascadeDecision:
        ctx = ledger_ctx
        if ctx is None:
            try:
                ctx = ledger_context_from_ledger(self.ledger)
            except Exception:
                ctx = None
        r = self.ledger.rev if rev is None else int(rev)
        return self.cascade.decide(text, state, rev=r, ledger_ctx=ctx)

    def _cascade_plan(self, text: str, state: dict) -> tuple[dict, str]:
        dec = self._cascade_decide(text, state, rev=self.ledger.rev)
        self._last_cascade = dec
        self._last_cascade_text = (text or "").strip()
        return copy.deepcopy(dec.plan), dec.planner_source

    def _plan_hypothesis(self, text: str, state: dict):
        return self._cascade_plan(text, state)

    def _spec_plan_fn(self, text: str, state: dict):
        return self._cascade_plan(text, state)

    # -- receipts helpers ---------------------------------------------------
    def _verifier_summary(self, node_receipts: list[NodeReceipt]) -> dict | None:
        if self.verifier is None or self.verifier_mode == "off":
            return None
        scored = [r for r in node_receipts if isinstance(getattr(r, "verifier", None), dict)]
        verified_count = failed_count = abstained_count = disagreements = 0
        probs: list[float] = []
        lats: list[float] = []
        for r in scored:
            d = r.verifier or {}
            verdict = str(d.get("verdict") or "")
            if verdict == "verified":
                verified_count += 1
            elif verdict == "failed":
                failed_count += 1
            elif verdict == "abstain":
                abstained_count += 1
            try:
                probs.append(float(d.get("probability", 0.0)))
            except (TypeError, ValueError):
                probs.append(0.0)
            try:
                lats.append(float(d.get("latency_ms", 0.0)))
            except (TypeError, ValueError):
                lats.append(0.0)
            checks = d.get("checks") if isinstance(d.get("checks"), dict) else {}
            det = checks.get("deterministic_expect")
            outv = checks.get("outcome_verified")
            if (det is False and verdict == "verified") or (
                det is True and verdict == "failed"
            ) or (det is None and outv is True and verdict == "failed"):
                disagreements += 1
        return {
            "mode": self.verifier_mode,
            "version": str(getattr(self.verifier, "version", getattr(self.verifier, "VERSION", "tide-verifier-v0"))),
            "scored_nodes": len(scored),
            "verified_count": verified_count,
            "failed_count": failed_count,
            "abstained_count": abstained_count,
            "mean_probability": round(sum(probs) / len(probs), 6) if probs else 0.0,
            "mean_latency_ms": round(sum(lats) / len(lats), 6) if lats else 0.0,
            "deterministic_disagreements": disagreements,
        }

    def _terminal_turn(self, *, turn_id: str, clock: Clock, utterance: str,
                       planner_source: str, refusals: list,
                       epoch: int, rev: int, error: str | None = None,
                       plan: dict | None = None, cascade: dict | None = None,
                       risk: str | None = None,
                       critic: dict | None = None) -> TurnReceipt:
        fw_captured = self._flywheel_before()
        clock.mark("planning.start")
        clock.mark("planning.end", source=planner_source)
        for name in ("observation", "transport", "inference", "dispatch", "response"):
            clock.mark(f"{name}.start")
            clock.mark(f"{name}.end")
        clock.mark("feedback.start")
        clock.mark("feedback.end")
        try:
            self.speaker.begin_turn(turn_id, epoch=epoch, dry_run=not self.live, clock=clock)
        except Exception:
            pass
        refs = [dict(r) if isinstance(r, dict) else r for r in refusals]
        if error and not any(isinstance(r, dict) and r.get("error") for r in refs):
            for r in refs:
                if isinstance(r, dict):
                    r.setdefault("error", error)
        receipt = TurnReceipt(
            turn_id=turn_id, utterance=utterance, mode="live" if self.live else "dry-run",
            epoch=epoch, cancelled=False, ok=False, rev_before=rev, rev_after=rev,
            planner_source=planner_source, plan=copy.deepcopy(plan) if isinstance(plan, dict) else {},
            nodes=[], refusals=refs, undo_stack=list(self.undo_stack), clock=clock.to_record(),
            end_of_speech_to_first_effect_ms=None, partials_seen=0, voice=None,
            speculation=None, speech=None, cascade=cascade, critic=critic,
            world_model=(
                copy.deepcopy(cascade.get("world_model"))
                if isinstance(cascade, dict) and cascade.get("world_model") is not None
                else None
            ),
        )
        try:
            speech = self.speaker.on_turn_complete(receipt, verified_t0=time.perf_counter(), clock=clock)
            if speech is not None:
                receipt.speech = speech
        except Exception:
            pass
        self.receipts.append(receipt)
        self._flywheel_record(receipt, fw_captured)
        return receipt

    def _looks_like_snapshot(self, d: Any) -> bool:
        if not isinstance(d, dict):
            return False
        schema = str(d.get("schema", "") or "")
        if schema.startswith("tide.state"):
            return True
        if "kind" in d:
            return False
        return any(k in d for k in ("app", "active_app", "elements", "windows"))

    def observe_external(self, spec_or_snapshot: Any) -> dict | None:
        """Apply an external shift (event dict) or raw snapshot to the ledger.

        Returns the recorded ledger event dict (or None when unchanged).  An
        open pending confirmation becomes stale (cleared) when the ledger moves.
        """
        if self.ledger.rev == 0:
            # ensure a baseline exists before applying a shift
            try:
                self.seed_state()
            except Exception:
                pass
        before = self.ledger.rev
        event = None
        if isinstance(spec_or_snapshot, dict) and self._looks_like_snapshot(spec_or_snapshot):
            snapshot = copy.deepcopy(spec_or_snapshot)
            event = self.ledger.ingest_snapshot(
                snapshot, source="external", what="external snapshot", cause="external",
            )
        elif isinstance(spec_or_snapshot, dict):
            apply_external_event(self.ledger, copy.deepcopy(spec_or_snapshot))
        else:
            raise TypeError("observe_external expects an event dict or a tide.state.v0 snapshot dict")
        after = self.ledger.rev
        if self.pending_confirmation is not None and after != self.pending_confirmation.rev:
            self.pending_confirmation = None
        if event is not None:
            return event.to_dict() if hasattr(event, "to_dict") else dict(event)
        if after > before:
            evs = self.ledger.events(before)
            if evs:
                return evs[-1]
        return None

    # -- confirmation state machine ----------------------------------------
    def _derive_confirmed_plan(self, pending: PendingConfirmation) -> dict | None:
        """Best-effort grounded executable plan for an explicitly confirmed turn."""
        utt = str(pending.utterance or "")
        low = utt.lower()
        if not re.search(r"\b(delete|erase|remove|wipe|clear|trash|destroy|discard)\b", low):
            return None
        if not re.search(r"\bnotes?\b", low):
            return None
        # MultiAppWorld notes delete is the grounded trash control.
        state = self.ledger.snapshot()
        rev = self.ledger.rev
        nodes: list[dict] = []
        if self.world_kind == "multiapp" or isinstance(self.world, MultiAppWorld):
            nodes = [
                _node("notes_open", {"op": "open_app", "app": "notes"}, risk="read", key="notes"),
                _node("notes_delete", {"op": "click", "element_id": "notes.trash"},
                      deps=["notes_open"], risk="destructive", key="notes"),
            ]
        if not nodes:
            return None
        try:
            plan = _plan_dict(nodes, rev=rev, confidence=1.0, notes="confirmed destructive plan")
        except Exception:
            return None
        plan["planner_source"] = "confirmed"
        return plan

    def confirm_pending(self, utterance: str = "confirm") -> TurnReceipt:
        self._turn_no += 1
        turn_id = f"turn-{self._turn_no:04d}"
        clock = Clock(label=turn_id)
        if self.ledger.rev == 0:
            try:
                self.seed_state()
            except Exception:
                pass
        rev_before = self.ledger.rev
        epoch = self.cancel_epoch.epoch
        pending = self.pending_confirmation

        def refuse(reason: str, *, status: str = "refused", error: str | None = None,
                   source: str = "confirmation_refused", risk: str | None = None,
                   keep_pending: bool = False, plan: dict | None = None) -> TurnReceipt:
            if not keep_pending:
                self.pending_confirmation = None
            return self._terminal_turn(
                turn_id=turn_id, clock=clock, utterance=utterance,
                planner_source=source,
                refusals=[{
                    "id": "pending_confirmation", "status": status,
                    "reason": reason, "error": error or reason, "risk": risk,
                }],
                epoch=epoch, rev=rev_before, error=error or reason,
                plan=plan if plan is not None else (pending.plan if pending else {}),
                risk=risk,
                cascade={"selected_stage": "confirmation_refused", "planner_source": source,
                         "reason": error or reason},
            )

        if pending is None:
            return refuse("no pending confirmation", source="confirmation_refused")
        if int(pending.rev) != int(rev_before):
            return refuse(
                f"pending confirmation is stale: ledger moved from rev {pending.rev} to rev {rev_before}",
                source="confirmation_refused", error="stale pending confirmation",
            )
        if pending.risk == "destructive" and not self.allow_destructive:
            return refuse(
                "destructive action requires allow_destructive=True",
                source="confirmation_refused", risk="destructive", keep_pending=True,
            )
        plan = copy.deepcopy(pending.plan) if isinstance(pending.plan, dict) else None
        if plan is None or _is_ask_only(plan) or is_safe_ask_plan(plan):
            plan = self._derive_confirmed_plan(pending)
        if plan is None:
            return refuse("pending confirmation has no executable plan",
                          source="confirmation_refused", risk=pending.risk)
        errs = validate_plan_dict(plan)
        if errs:
            return refuse("invalid pending confirmation plan: " + "; ".join(errs),
                          source="confirmation_refused", risk=pending.risk)
        plan = copy.deepcopy(plan)
        plan["rev"] = int(rev_before)
        self.pending_confirmation = None
        # Execute with planner_source="confirmed" through the normal turn path.
        state = self.ledger.snapshot()
        return self._execute_turn(
            utterance, plan, "confirmed", turn_id=turn_id, clock=clock,
            rev_before=rev_before, state=state, epoch_at_start=epoch,
            end_of_speech_t0=None, partials_seen=0, voice_meta=None,
            bundle=None, decision=None, planning_marked=False,
            cascade_extra={"selected_stage": "confirmed", "planner_source": "confirmed",
                           "reason": "explicit_confirmation"},
        )

    def deny_pending(self, utterance: str = "deny") -> TurnReceipt:
        self._turn_no += 1
        turn_id = f"turn-{self._turn_no:04d}"
        clock = Clock(label=turn_id)
        rev = self.ledger.rev
        epoch = self.cancel_epoch.epoch
        pending = self.pending_confirmation
        self.pending_confirmation = None
        reason = "denied by user" if pending is not None else "no pending confirmation"
        return self._terminal_turn(
            turn_id=turn_id, clock=clock, utterance=utterance,
            planner_source="denied",
            refusals=[{"id": "pending_confirmation", "status": "denied", "reason": reason}],
            epoch=epoch, rev=rev,
            cascade={"selected_stage": "denied", "planner_source": "denied", "reason": reason},
        )

    # -- turn execution -----------------------------------------------------
    def _execute_turn(self, utterance: str, plan: dict, source: str, *,
                      turn_id: str, clock: Clock, rev_before: int, state: dict,
                      epoch_at_start: int, end_of_speech_t0: float | None = None,
                      partials_seen: int = 0, voice_meta: dict | None = None,
                      bundle: dict | None = None,
                      decision: CascadeDecision | None = None,
                      planning_marked: bool = False,
                      cascade_extra: dict | None = None,
                      critic_meta: dict | None = None) -> TurnReceipt:
        fw_captured = self._flywheel_before()
        commit_t0 = time.perf_counter()
        errs = validate_plan_dict(plan)
        if errs:
            raise ValueError("invalid plan: " + "; ".join(errs))
        plan = copy.deepcopy(plan)
        if not planning_marked:
            clock.mark("planning.start")
            clock.mark("planning.end", source=source)
        nodes = plan_from_dict(plan)
        plan_rev = plan.get("rev", rev_before)
        if not isinstance(plan_rev, int) or isinstance(plan_rev, bool):
            plan_rev = rev_before
        summary = None
        adopted_by_id: dict[str, NodeReceipt] = {}
        own_revs: set[int] = set()
        mapped_cache = None
        mapped_state_hash = None
        first_effect_t0 = None
        if bundle is not None:
            adopted_by_id = {r.id: r for r in (bundle.get("adopted_receipts") or [])}
            own_revs = set(bundle.get("own_revs") or ())
            mapped_cache = bundle.get("mapped_cache")
            mapped_state_hash = bundle.get("mapped_state_hash")
            first_effect_t0 = bundle.get("first_effect_t0")
            summary = bundle.get("summary")
        if self.speculator is not None and summary is None:
            if self.speculator.policy.mode == "pre_exec" and not self.live:
                self.speculator.dry_run_downgraded = True
            summary = self.speculator._summary("none")

        self.speaker.begin_turn(turn_id, epoch=epoch_at_start, dry_run=not self.live, clock=clock)
        token = self.cancel_epoch.token()
        ex = self.executor
        ex.reset_turn(
            clock=clock, cancel_token=token, plan_rev=plan_rev, live=self.live,
            pre_mapped=mapped_cache, seed_own_revs=own_revs,
            mapped_state_hash=mapped_state_hash,
        )

        def run_node(node):
            adopted = adopted_by_id.get(node.id)
            if adopted is not None:
                out = Outcome(ok=True, verified=True, effect=adopted.effect,
                              state_hash=adopted.after_hash)
                out.rev = adopted.rev  # type: ignore[attr-defined]
                out.verified_expect = None  # type: ignore[attr-defined]
                out.node_status = "ok"  # type: ignore[attr-defined]
                return out
            return ex(node)

        node_executor = run_node if adopted_by_id else ex
        if self.live:
            report = run_plan(nodes, node_executor, max_parallel=self.max_parallel,
                              is_cancelled=token, pass_node=True)
            results = report.results
            cancelled = bool(report.cancelled)
        else:
            results, cancelled = self._run_dry(nodes, node_executor, token)
        by_id = {r.id: r for r in ex.node_receipts}
        node_receipts: list[NodeReceipt] = []
        for n in nodes:
            r = by_id.get(n.id) or adopted_by_id.get(n.id)
            if r is None:
                nr = results.get(n.id) if isinstance(results, dict) else None
                st = getattr(nr, "status", "skipped") if nr is not None else "skipped"
                if st not in ("skipped", "cancelled", "error"):
                    st = "error"
                r = NodeReceipt(
                    id=n.id, op=str(n.action.get("op", "")), risk=n.risk, key=n.key,
                    status=st, ok=False, verified=False, effect="",
                    error=getattr(nr, "error", None) if nr is not None else "not evaluated",
                    refusal_reason=None, drift_calls=[],
                    elapsed_ms=float(getattr(nr, "elapsed_ms", 0.0) or 0.0) if nr is not None else 0.0,
                    undoable=False,
                )
            node_receipts.append(r)
        cancelled = cancelled or any(r.status == "cancelled" for r in node_receipts)
        by_receipt = {r.id: r for r in node_receipts}
        required = [by_receipt[n.id] for n in nodes if not n.optional]
        if self.live:
            ok = not cancelled and all(r.status == "ok" for r in required)
        else:
            ok = not cancelled and all(r.status in ("dry_run", "ok") for r in required)
        refusals = [
            {"id": r.id, "status": r.status, "reason": r.refusal_reason or r.error}
            for r in node_receipts
            if r.status in ("refused", "ask", "cancelled") or r.refusal_reason
        ]
        for r in node_receipts:
            if r.undoable and r.status == "ok":
                self.undo_stack.append(r.id)
        verifier_summary = self._verifier_summary(node_receipts)

        eot_ms: float | None = None
        commit_to_first: float | None = None
        first_effect_lead: float | None = None
        if first_effect_t0 is not None:
            if end_of_speech_t0 is not None:
                eot_ms = round(max(0.0, (first_effect_t0 - end_of_speech_t0) * 1000.0), 3)
            commit_to_first = 0.0
            first_effect_lead = round(max(0.0, (commit_t0 - first_effect_t0) * 1000.0), 3)
        else:
            target_name = "response.end" if self.live else "dispatch.end"
            ev = next((e for e in clock.events if e["name"] == target_name), None)
            if ev is not None:
                abs_t = clock.t0 + ev["t_ms"] / 1000.0
                if end_of_speech_t0 is not None:
                    eot_ms = round(max(0.0, (abs_t - end_of_speech_t0) * 1000.0), 3)
                commit_to_first = round(max(0.0, (abs_t - commit_t0) * 1000.0), 3)
        speculation_dict = None
        if summary is not None:
            try:
                summary.first_effect_lead_ms = first_effect_lead
                summary.commit_to_first_effect_ms = commit_to_first
                speculation_dict = summary.to_dict()
            except Exception:
                speculation_dict = None
        gate_conf = plan.get("gate_confidence") if isinstance(plan, dict) else None
        gate_margin = plan.get("gate_margin") if isinstance(plan, dict) else None
        cascade_dict = None
        if decision is not None:
            cascade_dict = decision.to_dict()
        elif cascade_extra is not None:
            cascade_dict = dict(cascade_extra)
        receipt = TurnReceipt(
            turn_id=turn_id, utterance=utterance, mode="live" if self.live else "dry-run",
            epoch=epoch_at_start, cancelled=bool(cancelled), ok=bool(ok),
            rev_before=rev_before, rev_after=self.ledger.rev, planner_source=source,
            plan=plan, nodes=node_receipts, refusals=refusals,
            undo_stack=list(self.undo_stack), clock=clock.to_record(),
            end_of_speech_to_first_effect_ms=eot_ms, partials_seen=int(partials_seen),
            voice=voice_meta, speculation=speculation_dict,
            gate_confidence=(float(gate_conf) if isinstance(gate_conf, (int, float)) and not isinstance(gate_conf, bool) else None),
            gate_margin=(float(gate_margin) if isinstance(gate_margin, (int, float)) and not isinstance(gate_margin, bool) else None),
            verifier=verifier_summary, cascade=cascade_dict,
            critic=(copy.deepcopy(critic_meta) if critic_meta is not None else None),
            world_model=(
                copy.deepcopy(decision.world_model)
                if decision is not None and decision.world_model is not None else None
            ),
            selector=(
                copy.deepcopy(decision.selector)
                if decision is not None and decision.selector is not None else None
            ),
            plancheck=(
                copy.deepcopy(decision.plancheck)
                if decision is not None and decision.plancheck is not None else None
            ),
        )
        verified_t0 = time.perf_counter()
        speech_summary = self.speaker.on_turn_complete(receipt, verified_t0=verified_t0, clock=clock)
        if speech_summary is not None:
            receipt.speech = speech_summary
        self.receipts.append(receipt)
        self._last_cancel_speculation = None
        self._flywheel_record(receipt, fw_captured)
        return receipt

    def handle_request(self, utterance: str, *, end_of_speech_t0: float | None = None,
                       plan_override: dict | None = None, partials_seen: int = 0,
                       planner_source: str | None = None,
                       voice_meta: dict | None = None,
                       _speculation_bundle: dict | None = None) -> TurnReceipt:
        text = (utterance or "").strip()
        # Explicit confirmation / denial turns are handled first (works even
        # when a streaming bundle arrives for the final confirmation phrase).
        if plan_override is None:
            verb = _confirmation_verb(text)
            if verb == "confirm":
                return self.confirm_pending(utterance=text)
            if verb == "deny":
                return self.deny_pending(utterance=text)

        self._turn_no += 1
        turn_id = f"turn-{self._turn_no:04d}"
        clock = Clock(label=turn_id)
        if self.ledger.rev == 0:
            try:
                self.seed_state()
            except Exception:
                pass
        rev_before = self.ledger.rev
        state = self.ledger.snapshot()
        epoch_at_start = self.cancel_epoch.epoch

        # A new, unrelated request clears any stale pending confirmation.
        if self.pending_confirmation is not None:
            self.pending_confirmation = None

        planning_marked = False
        bundle = _speculation_bundle
        decision: CascadeDecision | None = None
        critic_meta: dict[str, Any] | None = None
        if bundle is None and plan_override is None and self.speculator is not None:
            bundle = self.speculator.reconcile_commit(
                text, plan_fn=self._spec_plan_fn, ledger=self.ledger,
                executor=self.executor, cancel_epoch=self.cancel_epoch, live=self.live,
            )
            self.undo_receipts.extend(bundle.get("undo_receipts") or [])
        clock.mark("planning.start")
        planning_marked = True
        if bundle is not None:
            plan = copy.deepcopy(bundle["plan"])
            errs = validate_plan_dict(plan)
            if errs:
                raise ValueError("invalid speculative plan: " + "; ".join(errs))
            source = bundle.get("source") or planner_source or "speculation"
            if planner_source:
                source = planner_source
            # Re-use the cascade decision produced while reconciling if it is
            # for this exact utterance; otherwise compute one for the receipt.
            if self._last_cascade is not None and self._last_cascade_text == text:
                decision = self._last_cascade
            else:
                try:
                    decision = self._cascade_decide(text, state, rev=rev_before)
                except Exception:
                    decision = None
            if decision is not None:
                source = planner_source or decision.planner_source or source
                if decision.selected_stage == "safety_refusal":
                    notes = str(plan.get("notes", "") or "")
                    risk = "destructive" if (
                        detect_destructive_intent(text) is not None
                        or "destructive_intent" in notes
                    ) else "safety"
                    self.pending_confirmation = PendingConfirmation(
                        turn_id=turn_id, utterance=text,
                        reason=notes or decision.reason or "safety_refusal",
                        risk=risk, rev=int(rev_before), plan=copy.deepcopy(plan),
                    )
        elif plan_override is not None:
            errs = validate_plan_dict(plan_override)
            if errs:
                raise ValueError("invalid plan_override: " + "; ".join(errs))
            plan = copy.deepcopy(plan_override)
            source = planner_source or "override"
            # Round 13: an overriding proposal is also reviewed when the critic
            # is active.  advisory attaches; gate may execute one clean
            # planner_v1 fallback or return a zero-dispatch refusal.
            if self._critic_obj is not None and self.config.critic != "off":
                try:
                    ctx_override = ledger_context_from_ledger(self.ledger)
                except Exception:
                    ctx_override = None
                dec = self._critic_obj.review(
                    plan, state, ledger_ctx=ctx_override, utterance=text)
                if self.config.critic == "advisory" or dec.verdict == "accept":
                    critic_meta = dec.to_dict()
                else:
                    fb_plan = None
                    fb_source = "tide-plan-v1"
                    fb_dec = None
                    if text:
                        try:
                            pl = getattr(self, "planner", None) or getattr(self, "_planner_obj", None)
                            raw = None
                            if pl is not None:
                                if hasattr(pl, "decide"):
                                    raw = pl.decide(text, state, ledger_ctx=ctx_override)
                                elif hasattr(pl, "plan"):
                                    raw = pl.plan(text, state_for_planner(state))
                            cand = getattr(raw, "plan", raw) if raw is not None else None
                            if isinstance(cand, dict) and not validate_plan_dict(cand):
                                try:
                                    same = (json.dumps(cand, sort_keys=True, separators=(",", ":"))
                                            == json.dumps(plan, sort_keys=True, separators=(",", ":")))
                                except Exception:
                                    same = False
                                if not same:
                                    fdec = self._critic_obj.review(
                                        cand, state, ledger_ctx=ctx_override, utterance=text)
                                    if fdec.verdict == "accept":
                                        fb_plan = copy.deepcopy(cand)
                                        fb_source = str(fb_plan.get("planner_source") or "tide-plan-v1")
                                        fb_dec = fdec
                        except Exception:
                            fb_plan = None
                            fb_dec = None
                    if fb_plan is not None and fb_dec is not None:
                        plan = fb_plan
                        source = fb_source
                        merged = dict(fb_dec.to_dict())
                        merged["fallback_from"] = "plan_override"
                        merged["initial_verdict"] = dec.verdict
                        merged["initial_reason"] = dec.reason
                        critic_meta = merged
                        decision = CascadeDecision(
                            plan=copy.deepcopy(fb_plan), planner_source=fb_source,
                            selected_stage="critic_fallback", reason="critic_fallback",
                            critic=copy.deepcopy(merged),
                        )
                    else:
                        verdict_s = dec.verdict
                        q = (f"I paused before running that plan ({dec.reason}). "
                             "Could you confirm or clarify what you want?")
                        notes = f"critic_{verdict_s}:{dec.reason}"
                        ask_plan = _safe_ask(q, rev=rev_before, notes=notes)
                        ask_source = f"critic_{verdict_s}"
                        ask_plan["planner_source"] = ask_source
                        refusal_dec = CascadeDecision(
                            plan=copy.deepcopy(ask_plan), planner_source=ask_source,
                            selected_stage=ask_source, reason=dec.reason,
                            critic=dec.to_dict(),
                        )
                        if (self._world_model_obj is not None
                                and self.config.world_model != "off"):
                            try:
                                ctx_w = ledger_context_from_ledger(self.ledger)
                            except Exception:
                                ctx_w = None
                            wm_meta = None
                            if self.config.world_model == "lookahead":
                                wm_meta = {"lookahead_reranked": False,
                                           "initial_stage": "plan_override_critic_veto"}
                            refusal_dec.world_model = self.cascade._world_payload(
                                state, ask_plan, ctx_w,
                                mode=self.config.world_model, meta=wm_meta)
                        return self._terminal_turn(
                            turn_id=turn_id, clock=clock, utterance=utterance,
                            planner_source=ask_source,
                            refusals=[f"critic_{verdict_s}:{dec.reason}"],
                            epoch=epoch_at_start, rev=rev_before,
                            error=dec.reason, plan=ask_plan,
                            cascade=refusal_dec.to_dict(), critic=dec.to_dict(),
                        )
            if self._world_model_obj is not None and self.config.world_model != "off":
                try:
                    ctx_wm = ledger_context_from_ledger(self.ledger)
                except Exception:
                    ctx_wm = None
                stage_guess = decision.selected_stage if decision is not None else "override"
                wm_meta = None
                if self.config.world_model == "lookahead":
                    wm_meta = {"lookahead_reranked": False,
                               "initial_stage": str(stage_guess)}
                payload = self.cascade._world_payload(
                    state, plan, ctx_wm, mode=self.config.world_model, meta=wm_meta)
                if decision is None:
                    decision = CascadeDecision(
                        plan=copy.deepcopy(plan), planner_source=source,
                        selected_stage="override", reason="plan_override",
                        world_model=payload,
                    )
                else:
                    decision.world_model = payload
            if self.cascade.plancheck_mode != "off":
                if decision is None:
                    decision = CascadeDecision(
                        plan=copy.deepcopy(plan), planner_source=source,
                        selected_stage="override", reason="plan_override",
                    )
                try:
                    ctx_pc = ledger_context_from_ledger(self.ledger)
                except Exception:
                    ctx_pc = None
                decision = self.cascade._plancheck_postprocess(
                    decision, state, text, ctx_pc, rev_before)
                plan = copy.deepcopy(decision.plan)
                source = decision.planner_source or source
        else:
            decision = self._cascade_decide(text, state, rev=rev_before)
            plan = copy.deepcopy(decision.plan)
            source = planner_source or decision.planner_source
            # Pending confirmation for safety refusals.
            if decision.selected_stage == "safety_refusal":
                notes = str(plan.get("notes", "") or "")
                risk = "destructive" if (
                    detect_destructive_intent(text) is not None
                    or "destructive_intent" in notes
                ) else "safety"
                self.pending_confirmation = PendingConfirmation(
                    turn_id=turn_id, utterance=text,
                    reason=notes or decision.reason or "safety_refusal",
                    risk=risk, rev=int(rev_before), plan=copy.deepcopy(plan),
                )
        if decision is not None and decision.critic is not None and critic_meta is None:
            critic_meta = decision.critic
        clock.mark("planning.end", source=source)
        return self._execute_turn(
            text, plan, source, turn_id=turn_id, clock=clock, rev_before=rev_before,
            state=state, epoch_at_start=epoch_at_start,
            end_of_speech_t0=end_of_speech_t0, partials_seen=partials_seen,
            voice_meta=voice_meta, bundle=bundle, decision=decision,
            planning_marked=planning_marked, critic_meta=critic_meta,
        )

    # -- full-duplex audio --------------------------------------------------
    def run_audio(self, audio_iter, *, backend, endpointer=None,
                  source_kind: str = "fake_asr", on_event=None,
                  stop_event: threading.Event | None = None) -> list[TurnReceipt]:
        from .voice import VoicePipeline

        pipeline = VoicePipeline(
            self, backend, endpointer=endpointer, source_kind=source_kind,
            on_event=on_event,
        )
        self._last_pipeline = pipeline
        try:
            return pipeline.process_audio(audio_iter, stop_event=stop_event)
        finally:
            try:
                pipeline.close()
            except Exception:
                pass

    def run_wav(self, path: str | Path, *, backend, realtime: bool = False,
                speed: float = 1.0, source_kind: str = "fake_asr",
                endpointer=None, on_event=None,
                stop_event: threading.Event | None = None) -> list[TurnReceipt]:
        audio = WavAudioSource(path, realtime=realtime, speed=speed)
        return self.run_audio(audio, backend=backend, endpointer=endpointer,
                              source_kind=source_kind, on_event=on_event,
                              stop_event=stop_event)

    # -- extras -------------------------------------------------------------
    def history(self) -> list[dict]:
        return [r.to_dict() for r in self.receipts]

    def status(self) -> dict:
        base = _LiveSessionBase.status(self)
        base.update({
            "profile": self.config.profile,
            "world": self.world_kind,
            "live": bool(self.live),
            "dry_run": not bool(self.live),
            "l0_enabled": bool(self.config.l0_enabled),
            "gate": self.config.gate,
            "planner": self.config.planner,
            "world_model": self.config.world_model,
            "thinking": False,
            "pending_confirmation": (
                self.pending_confirmation.to_dict()
                if self.pending_confirmation is not None else None
            ),
            "pending_confirmation_count": 1 if self.pending_confirmation is not None else 0,
            "config": {
                "world": self.config.world, "browser_backend": self.config.browser_backend,
                "live": bool(self.live), "speak": self.config.speak,
                "speculate": self.speculator.policy.mode if self.speculator is not None else "off",
                "gate": self.config.gate, "planner": self.config.planner,
                "verifier": self.config.verifier, "allow_destructive": bool(self.allow_destructive),
                "max_parallel": int(self.max_parallel),
                "l0_enabled": bool(self.config.l0_enabled),
                "stream_intent": self.config.stream_intent,
                "critic": self.config.critic,
                "world_model": self.config.world_model,
                "world_model_path": self.config.world_model_path,
                "selector": self.config.selector,
                "selector_model": self.config.selector_model,
                "selector_version": self.config.selector_version,
                "selector_v1_model": self.config.selector_v1_model,
                "plancheck": self.config.plancheck,
                "plancheck_model": self.config.plancheck_model,
            },
        })
        return base

    def export_events(self, path: str | Path) -> int:
        return int(self.ledger.export_events_jsonl(path))

    def close(self) -> None:
        rec = getattr(self, "_flywheel_recorder", None)
        if rec is not None:
            try:
                close_fn = getattr(rec, "close", None)
                if callable(close_fn):
                    close_fn()
            except Exception:
                pass
        try:
            self.speaker.close()
        except Exception:
            pass
        if self.observer is not None and self._observer_started:
            try:
                self.observer.stop()
            except Exception:
                pass
            self._observer_started = False
        for obj in (self.executor, self.engine, self.world):
            close = getattr(obj, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def __enter__(self) -> "TideConductor":
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False


# ---------------------------------------------------------------------------
# Unified CLI
# ---------------------------------------------------------------------------


def _receipt_summary(r: TurnReceipt) -> dict:
    out = {
        "turn_id": r.turn_id,
        "utterance": r.utterance,
        "mode": r.mode,
        "ok": bool(r.ok),
        "cancelled": bool(r.cancelled),
        "planner_source": r.planner_source,
        "rev_before": int(r.rev_before),
        "rev_after": int(r.rev_after),
        "rev_delta": int(r.rev_after) - int(r.rev_before),
        "refusals": list(r.refusals),
        "nodes": [],
        "partials_seen": int(r.partials_seen),
        "end_of_speech_to_first_effect_ms": r.end_of_speech_to_first_effect_ms,
    }
    for n in r.nodes:
        nd = {
            "id": n.id, "op": n.op, "risk": n.risk, "key": n.key,
            "status": n.status, "ok": bool(n.ok), "verified": bool(n.verified),
            "effect": n.effect, "error": n.error, "refusal_reason": n.refusal_reason,
            "undoable": bool(n.undoable), "rev": n.rev, "elapsed_ms": round(float(n.elapsed_ms), 3),
        }
        if n.speculated:
            nd["speculated"] = True
        if isinstance(n.verifier, dict):
            nd["verifier"] = n.verifier
        out["nodes"].append(nd)
    if r.speculation is not None:
        out["speculation"] = r.speculation
    if r.speech is not None:
        out["speech"] = r.speech
    if r.verifier is not None:
        out["verifier"] = r.verifier
    if r.cascade is not None:
        out["cascade"] = r.cascade
    if r.voice is not None:
        out["voice"] = r.voice
    if r.gate_confidence is not None:
        out["gate_confidence"] = r.gate_confidence
    if r.gate_margin is not None:
        out["gate_margin"] = r.gate_margin
    if getattr(r, "world_model", None) is not None:
        out["world_model"] = r.world_model
    if getattr(r, "selector", None) is not None:
        out["selector"] = r.selector
    if getattr(r, "plancheck", None) is not None:
        out["plancheck"] = r.plancheck
    return out


def _emit_session_summary(session: TideConductor, receipts: list[TurnReceipt],
                          *, trace_lines: int | None = None,
                          events_lines: int | None = None) -> dict:
    first_rev = receipts[0].rev_before if receipts else session.ledger.rev
    summary: dict[str, Any] = {
        "ok": True,
        "mode": "live" if session.live else "dry-run",
        "world": session.world_kind,
        "profile": session.config.profile,
        "turns": len(receipts),
        "all_ok": all(r.ok for r in receipts),
        "rev_before": int(first_rev),
        "rev_after": int(session.ledger.rev),
        "rev_delta": int(session.ledger.rev) - int(first_rev),
        "refusals": [ref for r in receipts for ref in r.refusals],
        "pending_confirmation": (
            session.pending_confirmation.to_dict()
            if session.pending_confirmation is not None else None
        ),
        "planner_source": receipts[-1].planner_source if receipts else None,
        "receipts": [_receipt_summary(r) for r in receipts],
    }
    if trace_lines is not None:
        summary["trace_lines"] = int(trace_lines)
    if events_lines is not None:
        summary["events_lines"] = int(events_lines)
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return summary


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tide.conductor",
        description="Tide conductor: safe-by-default multi-world local computer-control agent (dry-run and quiet by default).",
    )
    p.add_argument("--profile", default=None, help="named profile (default safe-dry-run)")
    p.add_argument("--world", choices=["sim", "multiapp", "browser", "mac"], default=None)
    p.add_argument("--browser-backend", choices=["fake", "chromium"], default=None)
    p.add_argument("--live", action="store_true", help="explicit opt-in to committed execution (in-process worlds; mac requires Accessibility trust)")
    p.add_argument("--dry-run", action="store_true", help="force dry-run (zero dispatch, zero rev delta)")
    p.add_argument("--allow-destructive", action="store_true", help="allow plan nodes explicitly marked destructive (still requires confirmation)")
    p.add_argument("--gate", choices=["off", "v1", "v2"], default=None)
    p.add_argument("--gate-model", default=None)
    p.add_argument("--gate-v2-model", default=None,
                   help="gate-v2 weights.json or model directory")
    p.add_argument("--planner", choices=["v0", "v1"], default=None)
    p.add_argument("--planner-model", default=None)
    p.add_argument("--verifier", choices=["off", "advisory", "strict"], default=None)
    p.add_argument("--verifier-model", default=None)
    p.add_argument("--speculate", choices=["off", "prep", "pre_exec"], default=None)
    p.add_argument("--stream-intent", choices=["off", "v0"], default=None,
                   help="additive streaming partial-intent model (default off)")
    p.add_argument("--stream-intent-model", default=None,
                   help="streaming intent model directory or weights.json")
    p.add_argument("--critic", choices=list(CRITIC_MODES), default=None,
                   help="pre-execution plan critic mode (off/advisory/gate)")
    p.add_argument("--critic-model", default=None,
                   help="critic weights.json or model directory")
    p.add_argument("--world-model", choices=list(WORLD_MODEL_MODES), default=None,
                   help="forward-dynamics world model mode (off/advisory/lookahead; default off)")
    p.add_argument("--world-model-path", default=None,
                   help="world-model weights.json or model directory")
    p.add_argument("--flywheel-record", action="store_true",
                   help="opt-in: record redacted tide.experience.v0 turns to --flywheel-dir")
    p.add_argument("--flywheel-dir", default=None,
                   help="local output directory for opt-in flywheel recording")
    p.add_argument("--selector", choices=list(SELECTOR_MODES), default=None,
                   help="additive calibrated preference selector mode (off/advisory/rerank; default off)")
    p.add_argument("--selector-model", default=None,
                   help="selector weights.json or model directory")
    p.add_argument("--selector-version", choices=list(SELECTOR_VERSIONS), default=None,
                   help="selector weights schema version (v0/v1; default v0)")
    p.add_argument("--selector-v1-model", default=None,
                   help="tide-select-v1 weights.json or model directory")
    p.add_argument("--plancheck", choices=list(PLANCHECK_MODES), default="off",
                   help="Round 20 pre-execution plancheck mode (default off)")
    p.add_argument("--plancheck-model", default=None,
                   help="tide-plancheck-v0 weights.json or model directory")
    p.add_argument("--speak", default=None, help="local voice output: off/dry_run/fake/auto/phonon/kokoro (macOS built-in TTS rejected)")
    p.add_argument("--request", action="append", default=[], help="typed request (repeatable for multi-turn)")
    p.add_argument("--replay", default=None, help="replay a transcript JSONL")
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--wav", default=None, help="audio input WAV (requires a configured real speech backend; offline CLI reports honestly when unavailable)")
    p.add_argument("--mic", action="store_true", help="check microphone permission and capture (never fakes audio)")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--max-turns", type=int, default=None)
    p.add_argument("--interactive", action="store_true", help="stdin REPL: /status /history /undo /confirm /deny /interrupt /quit")
    p.add_argument("--source", default=None, help="path to a local Drift checkout (read-only)")
    p.add_argument("--trace", default=None, help="write clock + receipt JSONL here")
    p.add_argument("--events", default=None, help="write ledger events JSONL here")
    p.add_argument("--check", action="store_true", help="read-only capability probe JSON")
    return p


def _repl(session: TideConductor, *, max_turns: int | None = None) -> list[TurnReceipt]:
    receipts: list[TurnReceipt] = []
    for raw in sys.stdin:
        text = raw.strip()
        if not text:
            continue
        if text in ("/quit", "/exit", "quit", "exit"):
            break
        if max_turns is not None and len(receipts) >= max_turns:
            break
        if text == "/status":
            print(json.dumps(session.status(), sort_keys=True, default=str))
            continue
        if text == "/history":
            print(json.dumps(session.history(), sort_keys=True, default=str))
            continue
        if text == "/undo":
            r = session.undo_last()
            if r is None:
                print(json.dumps({"undo": None, "reason": "nothing to undo"}, sort_keys=True))
            else:
                receipts.append(r)
                print(json.dumps(_receipt_summary(r), sort_keys=True, default=str))
            continue
        if text == "/confirm":
            r = session.confirm_pending()
            receipts.append(r)
            print(json.dumps(_receipt_summary(r), sort_keys=True, default=str))
            continue
        if text == "/deny":
            r = session.deny_pending()
            receipts.append(r)
            print(json.dumps(_receipt_summary(r), sort_keys=True, default=str))
            continue
        if text == "/interrupt":
            print(json.dumps({"epoch": session.interrupt()}, sort_keys=True))
            continue
        r = session.handle_request(text)
        receipts.append(r)
        print(json.dumps(_receipt_summary(r), sort_keys=True, default=str))
    return receipts


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    # --check is 100% read-only and independent of a session.
    if args.speak is not None:
        sp = _norm_speak(args.speak)
        if sp in BUILTIN_TTS_NAMES:
            print(json.dumps({"ok": False, "error": f"speak mode {args.speak!r} rejected: {_BUILTIN_TTS_POLICY}"}))
            return 2
        if sp not in SPEAK_MODES:
            print(json.dumps({"ok": False, "error": f"invalid speak mode {args.speak!r}; expected one of {', '.join(SPEAK_MODES)}"}))
            return 2
    if args.check:
        print(json.dumps(probe_conductor(args.source), indent=2, sort_keys=True, default=str))
        return 0

    if args.live and args.dry_run:
        print(json.dumps({"ok": False, "error": "--live and --dry-run are mutually exclusive"}))
        return 2

    # Build config from profile + explicit overrides.
    profile_name = args.profile or DEFAULT_PROFILE
    overrides: dict[str, Any] = {}
    if args.world is not None:
        overrides["world"] = args.world
    if args.browser_backend is not None:
        overrides["browser_backend"] = args.browser_backend
    if args.live:
        overrides["live"] = True
    if args.dry_run:
        overrides["live"] = False
    if args.allow_destructive:
        overrides["allow_destructive"] = True
    if args.gate is not None:
        overrides["gate"] = args.gate
    if args.gate_model is not None:
        overrides["gate_model"] = args.gate_model
    if getattr(args, "gate_v2_model", None) is not None:
        overrides["gate_v2_model"] = args.gate_v2_model
    if args.planner is not None:
        overrides["planner"] = args.planner
    if args.planner_model is not None:
        overrides["planner_model"] = args.planner_model
    if args.verifier is not None:
        overrides["verifier"] = args.verifier
    if args.verifier_model is not None:
        overrides["verifier_model"] = args.verifier_model
    if args.speculate is not None:
        overrides["speculate"] = args.speculate
    if args.speak is not None:
        overrides["speak"] = args.speak
    if args.stream_intent is not None:
        overrides["stream_intent"] = args.stream_intent
    if args.stream_intent_model is not None:
        overrides["stream_intent_model"] = args.stream_intent_model
    if args.critic is not None:
        overrides["critic"] = args.critic
    if args.critic_model is not None:
        overrides["critic_model"] = args.critic_model
    if args.world_model is not None:
        overrides["world_model"] = args.world_model
    if args.world_model_path is not None:
        overrides["world_model_path"] = args.world_model_path
    if getattr(args, "flywheel_record", False):
        overrides["flywheel_record"] = True
    if getattr(args, "flywheel_dir", None) is not None:
        overrides["flywheel_dir"] = args.flywheel_dir
    if getattr(args, "selector", None) is not None:
        overrides["selector"] = args.selector
    if getattr(args, "selector_model", None) is not None:
        overrides["selector_model"] = args.selector_model
    if getattr(args, "selector_version", None) is not None:
        overrides["selector_version"] = args.selector_version
    if getattr(args, "selector_v1_model", None) is not None:
        overrides["selector_v1_model"] = args.selector_v1_model
    if getattr(args, "plancheck", None) is not None:
        overrides["plancheck"] = args.plancheck
    if getattr(args, "plancheck_model", None) is not None:
        overrides["plancheck_model"] = args.plancheck_model
    try:
        cfg = profile_config(profile_name, **overrides)
    except ValueError as e:
        msg = str(e)
        print(json.dumps({"ok": False, "error": msg}))
        return 2 if ("TTS" in msg or "speak" in msg or "must be one of" in msg or "flywheel" in msg) else 1

    if not (args.request or args.replay or args.interactive or args.wav or args.mic):
        parser.print_help()
        return 0

    # Safety: mac live requires Accessibility trust (read-only check).
    if cfg.world == "mac" and cfg.live:
        trusted = False
        try:
            from .mac import trust as _mac_trust
            trusted = bool(_mac_trust())
        except Exception:
            trusted = False
        if not trusted:
            print(json.dumps({
                "ok": False,
                "error": "Accessibility permission is not granted to this process; no live input was sent. "
                         "Grant Accessibility in System Settings, or run with --world mac without --live for a read-only dry-run.",
                "macos_accessibility": False, "dispatch": 0,
            }))
            return 1

    # Safety: live microphone never faked; unauthorized/unavailable exits 1.
    if args.mic:
        try:
            permission = mic_permission()
        except Exception:
            permission = "unavailable"
        if permission != "authorized":
            print(json.dumps({
                "ok": False,
                "error": "microphone permission is not authorized; no audio was captured or faked. "
                         "Grant microphone permission in System Settings or use text/--replay input.",
                "mic_permission": permission, "audio_captured": False, "dispatch": 0,
            }))
            return 1
        print(json.dumps({
            "ok": False,
            "error": "live microphone capture requires a configured real ASR backend; "
                     "this offline conductor CLI never substitutes fake audio/transcripts.",
            "mic_permission": permission, "audio_captured": False, "dispatch": 0,
        }))
        return 1

    if args.wav:
        print(json.dumps({
            "ok": False,
            "error": "--wav needs a configured real ASR backend (offline CLI does not fake transcripts); "
                     "use --replay for a deterministic transcript or tide.voice for backend-specific audio input.",
            "audio_captured": False, "dispatch": 0,
        }))
        return 1

    if args.replay and not Path(args.replay).exists():
        print(json.dumps({"ok": False, "error": f"transcript not found: {args.replay}"}))
        return 1
    if args.max_turns is not None and args.max_turns < 1:
        print(json.dumps({"ok": False, "error": "--max-turns must be >= 1"}))
        return 2

    session: TideConductor | None = None
    receipts: list[TurnReceipt] = []
    try:
        session = TideConductor(cfg, source=args.source)
        if args.max_turns is not None:
            try:
                session.max_parallel = int(session.max_parallel)
            except Exception:
                pass
        for request_text in args.request or []:
            if args.max_turns is not None and len(receipts) >= args.max_turns:
                break
            receipts.append(session.handle_request(request_text))
        if args.replay:
            chunks = load_transcript_jsonl(args.replay)
            budget = None if args.max_turns is None else max(0, args.max_turns - len(receipts))
            for chunk in replay_chunks(chunks, realtime=args.realtime, speed=args.speed):
                if budget is not None and len(receipts) >= args.max_turns:
                    break
                res = session.handle_chunk(chunk)
                if isinstance(res, TurnReceipt):
                    receipts.append(res)
        if args.interactive:
            budget = None if args.max_turns is None else max(0, args.max_turns - len(receipts))
            receipts.extend(_repl(session, max_turns=budget))
        trace_lines = session.export_traces(args.trace) if args.trace else None
        events_lines = session.export_events(args.events) if args.events else None
        _emit_session_summary(session, receipts, trace_lines=trace_lines, events_lines=events_lines)
        session.close()
        return 0
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
        try:
            if session is not None:
                session.close()
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
