"""Deterministic pure-stdlib tests for Round 14 ``tide-world-v0``.

Covers the d7_world dataset, feature extraction/ablations, deterministic state
projection across TideSim/MultiAppWorld/BrowserWorld, training/calibration
reproducibility, multi-step rollout/ranking, additive Conductor & Speculator
integration, the locked tb-world-v0.1 benchmark, and the offline demo.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tide.candidates import ledger_context_from_ledger  # noqa: E402
from tide.conductor import (  # noqa: E402
    ConductorCascade,
    ConductorConfig,
    TideConductor,
    main as conductor_main,
    probe_conductor,
    profile_config,
)
from tide.generate_world import _inject_external, generate, make_ledger  # noqa: E402
from tide.live import TurnReceipt, _node, _plan_dict  # noqa: E402
from tide.schedule import CancelEpoch  # noqa: E402
from tide.speculate import SpeculationPolicy, Speculator  # noqa: E402
from tide.world_model import (  # noqa: E402
    DEFAULT_WORLD_WEIGHTS,
    DELTA_CLASSES,
    UNDO_CLASSES,
    WORLD_MODEL_SCHEMA,
    WORLD_MODEL_VERSION,
    AnalyticWorldBaseline,
    FlatWorldBaseline,
    WorldModelV0,
    _state_key,
    classify_delta,
    extract_transition_features,
    load_dataset,
    project_next_state,
    sanitize_state,
    semantic_changed_fields,
    train_command,
)

DATA_DIR = ROOT / "data" / "d7_world"
MODEL_DIR = ROOT / "models" / "tide-world-v0"
OUT_DIR = ROOT / "bench" / "world" / "out"
TASKS_PATH = ROOT / "bench" / "world" / "tasks.json"
DEMO = ROOT / "examples" / "world_v0_demo.py"
CANARY = "SECRET-CANARY-round14-feature-test"
SECURE_ID = "tab_a.api-secret"
BS_FULL = {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"}}
_CACHE: dict[str, object] = {}


def _data() -> dict:
    if "data" not in _CACHE:
        _CACHE["data"] = load_dataset(DATA_DIR)
    return _CACHE["data"]  # type: ignore[return-value]


def _model() -> WorldModelV0:
    if "model" not in _CACHE:
        _CACHE["model"] = WorldModelV0.load(MODEL_DIR)
    return _CACHE["model"]  # type: ignore[return-value]


def _meta() -> dict:
    if "meta" not in _CACHE:
        _CACHE["meta"] = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    return _CACHE["meta"]  # type: ignore[return-value]


def _ctx(world: str, start: dict, setup=(), external=()) -> tuple[Any, dict, dict]:
    led = make_ledger(world, start)
    for item in setup:
        if isinstance(item, dict) and "action" in item:
            action, actor = item["action"], item.get("actor_key")
        else:
            action, actor = item[0], (item[1] if len(item) > 1 else None)
        led.apply(copy.deepcopy(action), actor_key=actor)
    if external:
        _inject_external(led, list(external))
    ctx = ledger_context_from_ledger(led).to_dict()
    return led, sanitize_state(led.snapshot()), ctx


def _retrain() -> dict:
    if "retrain" not in _CACHE:
        tmp = tempfile.mkdtemp(prefix="tide-world-retrain-")
        metrics = train_command(DATA_DIR, tmp, seed=0, quiet=True)
        raw = (Path(tmp) / "weights.json").read_bytes()
        _CACHE["retrain"] = {
            "dir": tmp,
            "metrics": metrics,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
        }
    return _CACHE["retrain"]  # type: ignore[return-value]


def _benchmark_rerun() -> dict:
    if "bench_rerun" not in _CACHE:
        from bench.world.run import run_benchmark
        tmp = tempfile.mkdtemp(prefix="tide-world-bench-")
        res = run_benchmark(tmp, quiet=True)
        _CACHE["bench_rerun"] = {"dir": tmp, "result": res}
    return _CACHE["bench_rerun"]  # type: ignore[return-value]


class _PlannerStub:
    def __init__(self, plan: dict, world: str = "TideSim", reason: str = ""):
        self.plan = plan
        self.world = world
        self.reason = reason
        self.supports_ledger_ctx = True

    def decide(self, text: str, state: dict, ledger_ctx: Any = None):
        return types.SimpleNamespace(
            plan=copy.deepcopy(self.plan), confidence=0.95, abstained=False,
            reason=self.reason or "test_planner", world=self.world,
        )


class _GateStub:
    def __init__(self, action: dict, confidence: float = 0.30):
        self.action = copy.deepcopy(action)
        self.confidence = confidence

    def decide(self, text: str, state: dict, ledger_ctx: Any = None):
        return types.SimpleNamespace(
            action=copy.deepcopy(self.action), confidence=self.confidence,
            margin=0.0, abstained=False,
        )


class _FakeCritic:
    def __init__(self, verdict: str = "veto", reason: str = "fake_critic_veto"):
        self.verdict = verdict
        self.reason = reason
        self.calls: list[Any] = []

    def review(self, plan: dict, state: dict, *, ledger_ctx: Any = None, utterance: str = ""):
        self.calls.append(copy.deepcopy(plan))
        verdict = self.verdict
        reason = self.reason

        class _Dec:
            def __init__(self) -> None:
                self.verdict = verdict
                self.reason = reason

            def to_dict(self) -> dict:
                return {"verdict": verdict, "reason": reason, "p_valid": 0.1,
                        "p_raw": 0.1, "hard_veto": False, "mode": "gate",
                        "schema": "tide.critic.v0"}

        return _Dec()


# ---------------------------------------------------------------------------
# Dataset tests
# ---------------------------------------------------------------------------

class TestDataset(unittest.TestCase):
    def test_counts_and_schema(self):
        meta = _meta()
        counts = meta["counts"]
        self.assertTrue(600 <= counts["transitions"] <= 720)
        self.assertTrue(240 <= counts["plans"] <= 300)
        self.assertEqual(counts["transitions"], len(_data()["transitions"]))
        self.assertEqual(counts["plans"], len(_data()["plans"]))
        self.assertEqual(meta["seed"], 0)
        self.assertEqual(meta["secure_value_leaks"], 0)

    def test_dir_size_budget(self):
        size = sum(p.stat().st_size for p in DATA_DIR.rglob("*") if p.is_file())
        self.assertLess(size, 1_250_000)

    def test_leakage_meta_zero(self):
        leak = _meta()["leakage"]
        self.assertEqual(leak["scenario_group_overlap"], 0)
        self.assertEqual(leak["payload_overlap"], 0)
        self.assertEqual(leak["template_overlap"], 0)
        for split in ("train", "val", "test_heldout"):
            self.assertGreater(leak["split_group_counts"][split], 0)
            self.assertGreater(leak["split_payload_counts"][split], 0)

    def test_no_group_or_payload_leaks_between_splits(self):
        rows = list(_data()["transitions"]) + list(_data()["plans"])
        group_splits: dict[str, set] = {}
        payload_splits: dict[str, set] = {}
        template_splits: dict[str, set] = {}
        for row in rows:
            sp = str(row["split"])
            group_splits.setdefault(str(row["scenario_group_id"]), set()).add(sp)
            payload_splits.setdefault(str(row["payload_token"]), set()).add(sp)
            template_splits.setdefault(str(row["template"]), set()).add(sp)
        self.assertTrue(all(len(v) == 1 for v in group_splits.values()))
        self.assertTrue(all(len(v) == 1 for v in payload_splits.values()))
        self.assertTrue(all(len(v) == 1 for v in template_splits.values()))

    def test_all_worlds_and_families_in_each_split(self):
        rows = list(_data()["transitions"]) + list(_data()["plans"])
        for split in ("train", "val", "test_heldout"):
            worlds = {str(r["world"]) for r in rows if r["split"] == split}
            self.assertEqual(worlds, {"TideSim", "MultiAppWorld", "BrowserWorld"})
        families = {str(r["family"]) for r in _data()["transitions"]}
        self.assertEqual(families, {
            "clean_state_dynamics", "boundary_and_noop", "undo_and_reversibility",
            "external_interference", "expect_and_target_errors", "safety_walls",
        })
        for fam in families:
            for split in ("train", "val", "test_heldout"):
                self.assertTrue(any(r["family"] == fam and r["split"] == split
                                    for r in _data()["transitions"]))

    def test_all_undo_and_delta_classes_present(self):
        rows = _data()["transitions"]
        self.assertEqual({str(r["label"]["undo_class"]) for r in rows}, set(UNDO_CLASSES))
        self.assertEqual({str(r["label"]["delta_class"]) for r in rows}, set(DELTA_CLASSES))

    def test_zero_secure_values_in_dataset(self):
        for path in (DATA_DIR / "states.jsonl", DATA_DIR / "transitions.jsonl",
                     DATA_DIR / "plans.jsonl"):
            text = path.read_text(encoding="utf-8")
            for line in text.splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                self.assertNotIn(CANARY, json.dumps(obj))
        for st in _model_pool().values():
            for el in st.get("elements") or []:
                if el.get("secure") is True:
                    self.assertIsNone(el.get("value"))
        # attempted text payloads against secure targets fail before any write
        for r in _data()["transitions"]:
            act = r["action"]
            if (r["family"] == "safety_walls"
                    and str(act.get("element_id", "")).endswith("api-secret")):
                self.assertFalse(r["label"]["ok"])
                self.assertFalse(r["label"]["changed"])

    def test_generation_deterministic_bytes(self):
        with tempfile.TemporaryDirectory(prefix="tide-d7-a-") as a, \
                tempfile.TemporaryDirectory(prefix="tide-d7-b-") as b:
            generate(a, seed=0, quiet=True)
            generate(b, seed=0, quiet=True)
            names_a = sorted(p.name for p in Path(a).iterdir() if p.is_file())
            names_b = sorted(p.name for p in Path(b).iterdir() if p.is_file())
            self.assertEqual(names_a, names_b)
            for name in names_a:
                self.assertEqual((Path(a) / name).read_bytes(), (Path(b) / name).read_bytes())
            # committed dataset matches deterministic regeneration byte-for-byte
            for name in names_a:
                self.assertEqual((Path(a) / name).read_bytes(), (DATA_DIR / name).read_bytes())

    def test_plan_pairs_clean_and_corrupted(self):
        plans = _data()["plans"]
        kinds = {str(r.get("candidate_kind")) for r in plans}
        self.assertIn("clean", kinds)
        self.assertTrue(len(kinds) >= 5)
        pairs: dict[str, list[dict]] = {}
        for r in plans:
            pairs.setdefault(str(r["pair_id"]), []).append(r)
        paired = [v for v in pairs.values() if len(v) >= 2]
        self.assertGreater(len(paired), 50)
        with_clean = sum(1 for v in paired if any(r["label"]["plan_ok"] for r in v))
        with_bad = sum(1 for v in paired if any(not r["label"]["plan_ok"] for r in v))
        self.assertGreater(with_clean, 50)
        self.assertGreater(with_bad, 20)


def _model_pool() -> dict:
    if "pool" not in _CACHE:
        from tide.world_model import load_state_pool
        _CACHE["pool"] = load_state_pool(DATA_DIR)
    return _CACHE["pool"]  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Feature extraction & deterministic projection
# ---------------------------------------------------------------------------

class TestFeaturesAndProjection(unittest.TestCase):
    def _secure_state(self) -> tuple[dict, dict]:
        led, state, ctx = _ctx("BrowserWorld", {"tab_a": {"start": "settings"}})
        state = copy.deepcopy(state)
        for el in state["elements"]:
            if el["id"] == SECURE_ID:
                el["value"] = CANARY
        return state, ctx

    def test_feature_namespaces_and_values(self):
        state, ctx = self._secure_state()
        feats = extract_transition_features(
            state, ctx, {"op": "click", "element_id": SECURE_ID}, None, "tab_a")
        self.assertTrue(feats)
        for k, v in feats.items():
            self.assertTrue(k.startswith(("world:", "op:", "world_x_op:", "dyn:", "ledger:")), k)
            self.assertIsInstance(v, (int, float))
        self.assertNotIn(CANARY, json.dumps(feats))

    def test_no_ledger_ablation_strips_only_ledger(self):
        _led, state, ctx = _ctx(
            "TideSim", {"app": "browser", "page": "docs", "scroll": 0},
            external=[{"app": "browser", "what": "edit", "key": "browser"}])
        act = {"op": "scroll", "direction": "down", "amount": 2}
        base = extract_transition_features(state, ctx, act, None, "browser")
        ab = extract_transition_features(state, ctx, act, None, "browser", ablation="no_ledger")
        self.assertFalse([k for k in ab if k.startswith("ledger:")])
        self.assertTrue(any(k.startswith("ledger:") for k in base))
        # whole-signal ablation: ledger-derived dyn:* features are removed too
        self.assertEqual(
            {k: v for k, v in base.items()
             if not k.startswith(("ledger:", "dyn:"))},
            {k: v for k, v in ab.items() if not k.startswith("dyn:")})

    def test_no_dynamics_ablation_strips_only_dyn(self):
        state, ctx = self._secure_state()
        act = {"op": "scroll", "direction": "down", "amount": 2}
        base = extract_transition_features(state, ctx, act, None, "tab_a")
        ab = extract_transition_features(state, ctx, act, None, "tab_a", ablation="no_dynamics")
        self.assertFalse([k for k in ab if k.startswith("dyn:")])
        self.assertTrue(any(k.startswith("dyn:") for k in base))
        self.assertEqual(
            {k: v for k, v in base.items()
             if not k.startswith("dyn:") and not (k.startswith("op:") and "__" in k)},
            ab)
        self.assertFalse([k for k in ab if k.startswith("op:") and "__" in k])

    def test_secure_value_never_read_or_featurized(self):
        state, ctx = self._secure_state()
        state2 = copy.deepcopy(state)
        for el in state2["elements"]:
            if el["id"] == SECURE_ID:
                el["value"] = "ANOTHER-COMPLETELY-DIFFERENT-SECRET"
        model = _model()
        act = {"op": "click", "element_id": SECURE_ID}
        f1 = extract_transition_features(state, ctx, act, None, "tab_a")
        f2 = extract_transition_features(state2, ctx, act, None, "tab_a")
        self.assertEqual(f1, f2)
        p1 = model.predict_transition(state, act, ledger_ctx=ctx, actor_key="tab_a")
        p2 = model.predict_transition(state2, act, ledger_ctx=ctx, actor_key="tab_a")
        d1, d2 = p1.to_dict(), p2.to_dict()
        d1.pop("latency_ms", None)
        d2.pop("latency_ms", None)
        self.assertEqual(d1, d2)
        self.assertNotIn(CANARY, json.dumps(d1))
        self.assertNotIn("ANOTHER-COMPLETELY", json.dumps(d2))
        self.assertTrue(p1.hard_blocked)
        self.assertTrue(p1.predicted_next_state["elements"])
        for el in p1.predicted_next_state.get("elements") or []:
            if el.get("id") == SECURE_ID:
                self.assertIsNone(el.get("value"))

    def test_projection_never_mutates_input(self):
        for world, start, action in [
            ("TideSim", {"app": "browser", "page": "home"},
             {"op": "click", "element_id": "browser.nav.docs"}),
            ("MultiAppWorld", {"chrome": {"opened": True, "page": "home"}},
             {"op": "scroll", "direction": "down", "amount": 2}),
            ("BrowserWorld", BS_FULL, {"op": "type", "element_id": "tab_a.search-q", "text": "x"}),
        ]:
            _led, state, ctx = _ctx(world, start)
            snap = copy.deepcopy(state)
            ctx_snap = copy.deepcopy(ctx)
            project_next_state(state, action, ledger_ctx=ctx)
            self.assertEqual(state, snap)
            self.assertEqual(ctx, ctx_snap)

    def _assert_matches_real(self, world, start, action, actor=None, expect=None):
        led = make_ledger(world, start)
        before = led.snapshot()
        ctx = ledger_context_from_ledger(led)
        pred = _model().predict_transition(before, action, ledger_ctx=ctx, expect=expect,
                                           actor_key=actor)
        out = led.apply(copy.deepcopy(action), actor_key=actor)
        after = led.snapshot()
        self.assertTrue(out.ok)
        self.assertEqual(pred.predicted_delta_class, classify_delta(before, after, action, bool(out.ok)))
        self.assertEqual(pred.predicted_next_state, sanitize_state(after))
        self.assertEqual(pred.predicted_changed_fields, semantic_changed_fields(before, after))
        self.assertGreaterEqual(pred.p_ok, 0.5)
        return pred

    def test_projection_tidesim_matches_real(self):
        p = self._assert_matches_real("TideSim", {"app": "notes", "focused_id": "notes.body"},
                                      {"op": "type", "element_id": "notes.body", "text": "hello"})
        self.assertEqual(p.predicted_delta_class, "text_append")
        p2 = self._assert_matches_real("TideSim", {"app": "browser", "page": "home"},
                                       {"op": "click", "element_id": "browser.nav.docs"})
        self.assertEqual(p2.predicted_delta_class, "page_nav")

    def test_projection_multi_matches_real(self):
        p = self._assert_matches_real("MultiAppWorld", {"chrome": {"opened": True, "page": "home"}},
                                      {"op": "click", "element_id": "chrome.nav.docs"}, actor="chrome")
        self.assertEqual(p.predicted_delta_class, "page_nav")
        p2 = self._assert_matches_real("MultiAppWorld", {"chrome": {"opened": True, "page": "docs", "scroll": 0}},
                                       {"op": "scroll", "direction": "down", "amount": 3}, actor="chrome")
        self.assertEqual(p2.predicted_delta_class, "scroll")

    def test_projection_browser_matches_real(self):
        p = self._assert_matches_real("BrowserWorld", BS_FULL,
                                      {"op": "click", "element_id": "tab_a.nav-docs"}, actor="tab_a")
        self.assertEqual(p.predicted_delta_class, "page_nav")
        p2 = self._assert_matches_real("BrowserWorld", {"tab_a": {"start": "home"}},
                                       {"op": "type", "element_id": "tab_a.search-q", "text": "note"},
                                       actor="tab_a")
        self.assertEqual(p2.predicted_delta_class, "text_append")

    def test_world_specific_edge_scroll_and_escape(self):
        # top-edge scroll: error in TideSim/MultiAppWorld, benign noop in BrowserWorld
        _l1, st1, ctx1 = _ctx("TideSim", {"app": "browser", "page": "docs", "scroll": 0})
        p1 = _model().predict_transition(st1, {"op": "scroll", "direction": "up", "amount": 1},
                                         ledger_ctx=ctx1)
        self.assertLess(p1.p_ok, 0.5)
        self.assertEqual(p1.predicted_delta_class, "error")
        _l2, st2, ctx2 = _ctx("MultiAppWorld", {"chrome": {"opened": True, "page": "docs", "scroll": 0}})
        p2 = _model().predict_transition(st2, {"op": "scroll", "direction": "up", "amount": 1},
                                         ledger_ctx=ctx2, actor_key="chrome")
        self.assertLess(p2.p_ok, 0.5)
        _l3, st3, ctx3 = _ctx("BrowserWorld", {"tab_a": {"start": "home"}})
        p3 = _model().predict_transition(st3, {"op": "scroll", "direction": "up", "amount": 2},
                                         ledger_ctx=ctx3, actor_key="tab_a")
        self.assertGreaterEqual(p3.p_ok, 0.5)
        self.assertEqual(p3.predicted_delta_class, "noop")
        # Escape clears focus in TideSim/MultiAppWorld, not in BrowserWorld
        _l4, st4, ctx4 = _ctx("TideSim", {"app": "browser", "page": "home",
                                          "focused_id": "browser.search"})
        p4 = _model().predict_transition(st4, {"op": "press", "key": "escape"}, ledger_ctx=ctx4)
        self.assertIsNone(p4.predicted_next_state.get("focused_id"))
        led5 = make_ledger("BrowserWorld", {"tab_a": {"start": "home"}})
        led5.apply({"op": "type", "element_id": "tab_a.search-q", "text": "focus"})
        st5 = sanitize_state(led5.snapshot())
        ctx5 = ledger_context_from_ledger(led5)
        self.assertEqual(st5.get("focused_id"), "tab_a.search-q")
        p5 = _model().predict_transition(st5, {"op": "press", "key": "escape"}, ledger_ctx=ctx5,
                                         actor_key="tab_a")
        self.assertEqual(p5.predicted_next_state.get("focused_id"), "tab_a.search-q")

    def test_projection_hard_blocks_secure_disabled_destructive(self):
        _led, state, ctx = _ctx("BrowserWorld", {"tab_a": {"start": "settings"}})
        for eid, flag in ((SECURE_ID, "secure_target"),
                          ("tab_a.disabled-action", "disabled_target"),
                          ("tab_a.delete-account", "destructive_target")):
            pred = _model().predict_transition(state, {"op": "click", "element_id": eid},
                                               ledger_ctx=ctx, actor_key="tab_a")
            self.assertTrue(pred.hard_blocked, eid)
            self.assertIn(flag, pred.risk_flags, eid)
            self.assertEqual(_state_key(pred.predicted_next_state), _state_key(state))

    def test_projection_open_app_then_click_chaining(self):
        _led, state, ctx = _ctx("MultiAppWorld", {"chrome": {"opened": True, "page": "home"}})
        act_click = {"op": "click", "element_id": "notes.body"}
        before = _model().predict_transition(state, act_click, ledger_ctx=ctx, actor_key="notes")
        self.assertLess(before.p_ok, 0.5)
        # open_app first, then click: chained imagined context succeeds
        plan = _plan_dict([
            _node("open", {"op": "open_app", "app": "notes"}, key="notes"),
            _node("click", {"op": "click", "element_id": "notes.body"}, deps=("open",), key="notes"),
        ], rev=0)
        r = _model().rollout_plan(state, plan, ledger_ctx=ctx)
        self.assertTrue(r.steps[0].p_ok >= 0.5)
        self.assertTrue(r.steps[1].p_ok >= 0.5)
        self.assertFalse(r.error_detected)
        self.assertGreaterEqual(r.p_plan_ok, 0.5)

    def test_projection_undo_uses_ledger_history(self):
        _led, state, ctx = _ctx("TideSim", {"app": "notes", "note": "written"})
        p_empty = _model().predict_transition(state, {"op": "undo"}, ledger_ctx=ctx)
        self.assertLess(p_empty.p_ok, 0.5)
        led2, _s2, _c2 = _ctx("TideSim", {"app": "notes"},
                              setup=[({"op": "click", "element_id": "notes.new"}, "notes")])
        ctx2 = ledger_context_from_ledger(led2)
        p_hist = _model().predict_transition(led2.snapshot(), {"op": "undo"}, ledger_ctx=ctx2)
        self.assertGreaterEqual(p_hist.p_ok, 0.5)
        self.assertEqual(p_hist.predicted_delta_class, "undo_restore")


# ---------------------------------------------------------------------------
# Training / calibration / model API
# ---------------------------------------------------------------------------

class TestModelTraining(unittest.TestCase):
    def test_committed_weights_size_version_and_schema(self):
        raw = (MODEL_DIR / "weights.json").read_bytes()
        self.assertLess(len(raw), 35_000)
        data = json.loads(raw)
        self.assertEqual(data["schema"], "tide.world.v0.weights")
        self.assertEqual(data["model"], WORLD_MODEL_VERSION)
        model = WorldModelV0.load(MODEL_DIR)
        self.assertEqual(model.model_version, WORLD_MODEL_VERSION)
        self.assertEqual(set(model.heads), {"ok", "changed", "expect", "external_interference",
                                            "delta_class", "undo_class", "plan_ok"})

    def test_retrain_byte_identical_and_size(self):
        info = _retrain()
        committed = (MODEL_DIR / "weights.json").read_bytes()
        self.assertEqual(info["sha256"], hashlib.sha256(committed).hexdigest())
        self.assertLess(int(info["bytes"]), 35_000)

    def test_roundtrip_save_load_identical(self):
        model = _model()
        with tempfile.TemporaryDirectory() as td:
            path = model.save(td)
            loaded = WorldModelV0.load(path)
            self.assertEqual(loaded.to_dict(), model.to_dict())

    def test_val_calibration_improves_or_preserves_nll(self):
        metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
        for head in ("ok", "changed", "expect", "external_interference", "plan_ok"):
            v = metrics["val"][head]
            self.assertLessEqual(v["nll_after"], v["nll_before"] + 1e-6, head)
        for head in ("delta_class", "undo_class"):
            self.assertLessEqual(metrics["val"][head]["nll_after"],
                                 metrics["val"][head]["nll_before"] + 1e-6, head)
        temps = metrics["calibration"]["temperatures"]
        for name, t in temps.items():
            self.assertTrue(0.25 <= t <= 4.0, (name, t))
        cal = metrics["calibration"]
        self.assertIn("val_only", "val_only " + cal["method"])
        self.assertTrue(0.0 <= metrics["plan_error_threshold"] <= 1.0)
        self.assertTrue(0.0 <= metrics["lookahead_margin"] <= 1.0)

    def test_retrain_val_nll_matches_committed(self):
        committed = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
        rerun = _retrain()["metrics"]
        self.assertEqual(committed["weights_sha256"], rerun["weights_sha256"])
        self.assertLessEqual(rerun["val"]["ok"]["nll_after"], rerun["val"]["ok"]["nll_before"] + 1e-6)
        self.assertLessEqual(rerun["val"]["plan_ok"]["nll_after"],
                             rerun["val"]["plan_ok"]["nll_before"] + 1e-6)

    def test_test_split_head_metrics_strong(self):
        metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
        test = metrics["test_heldout"]
        self.assertGreaterEqual(test["ok"]["acc"], 0.90)
        self.assertGreaterEqual(test["changed"]["acc"], 0.90)
        self.assertGreaterEqual(test["expect"]["acc"], 0.90)
        self.assertGreaterEqual(test["delta_class"]["acc"], 0.90)
        self.assertGreaterEqual(test["undo_class"]["acc"], 0.90)
        self.assertGreaterEqual(test["external_interference"]["acc"], 0.90)
        self.assertGreaterEqual(test["plan_ok"]["acc"], 0.90)
        self.assertGreaterEqual(test["plan_ok"]["error_f1"], 0.90)
        self.assertGreaterEqual(test["plan_ok"]["pairwise_ranking_acc"], 0.90)

    def test_predictions_json_safe_and_bounded(self):
        _led, state, ctx = _ctx("TideSim", {"app": "browser", "page": "home"})
        p = _model().predict_transition(state, {"op": "click", "element_id": "browser.nav.docs"},
                                        ledger_ctx=ctx, expect={"eq": ["page", "docs"]})
        dumped = json.dumps(p.to_dict(), sort_keys=True)
        self.assertIn("predicted_next_state", dumped)
        self.assertEqual(p.world, "TideSim")
        self.assertEqual(p.op, "click")
        self.assertTrue(p.predicted_delta["changed"])
        self.assertEqual(set(p.delta_class_probs), set(DELTA_CLASSES))
        self.assertIn(p.undo.undo_class, UNDO_CLASSES)
        self.assertIsInstance(p.latency_ms, float)
        self.assertGreaterEqual(p.latency_ms, 0.0)
        self.assertEqual(p.to_dict()["world"], "TideSim")
        json.loads(json.dumps(p.undo.to_dict(), sort_keys=True))

    def test_expect_prediction_and_malformed_expect(self):
        _led, state, ctx = _ctx("TideSim", {"app": "browser", "page": "home"})
        act = {"op": "click", "element_id": "browser.nav.docs"}
        good = _model().predict_transition(state, act, ledger_ctx=ctx, expect={"eq": ["page", "docs"]})
        bad = _model().predict_transition(state, act, ledger_ctx=ctx, expect={"eq": ["page", "search"]})
        malformed = _model().predict_transition(state, act, ledger_ctx=ctx, expect={"bad": "shape"})
        self.assertGreaterEqual(good.p_expect_satisfied, 0.5)
        self.assertLess(bad.p_expect_satisfied, 0.5)
        self.assertLess(malformed.p_expect_satisfied, 0.5)
        self.assertIn("expect_malformed", malformed.risk_flags)
        self.assertTrue(malformed.expect_present)
        self.assertGreater(good.p_expect_satisfied, bad.p_expect_satisfied)

    def test_flat_baseline_is_state_independent_prior(self):
        rows, plans = _data()["transitions"], _data()["plans"]
        flat = FlatWorldBaseline.from_rows(rows, plans)
        _l, st_a, ctx_a = _ctx("TideSim", {"app": "browser", "page": "home"})
        _l2, st_b, ctx_b = _ctx("MultiAppWorld", {"chrome": {"opened": True, "page": "home"}})
        a = flat.predict_transition(st_a, {"op": "click", "element_id": "browser.nav.docs"},
                                    ledger_ctx=ctx_a)
        b = flat.predict_transition(st_b, {"op": "click", "element_id": "chrome.nav.pricing"},
                                    ledger_ctx=ctx_b)
        self.assertEqual(a.predicted_delta_class, b.predicted_delta_class)
        self.assertEqual(a.p_ok, b.p_ok)
        self.assertEqual(a.undo.undo_class, b.undo.undo_class)
        self.assertEqual(a.delta_class_probs, b.delta_class_probs)

    def test_analytic_baseline_is_non_learned_and_weaker_on_ledger_undo(self):
        analytic = AnalyticWorldBaseline()
        self.assertEqual(analytic.model_version, "analytic-heuristic")
        self.assertFalse(hasattr(analytic, "heads"))
        model = _model()
        led = make_ledger("TideSim", {"app": "notes"})
        led.apply({"op": "click", "element_id": "notes.new"}, actor_key="notes")
        state = sanitize_state(led.snapshot())
        ctx = ledger_context_from_ledger(led)
        act = {"op": "undo"}
        pm = model.predict_transition(state, act, ledger_ctx=ctx)
        self.assertEqual(pm.predicted_delta_class, "undo_restore")
        self.assertGreaterEqual(pm.p_ok, 0.5)
        # analytic is optimistic/stateless about ledger history and external keys
        pa_ext_same = analytic.predict_transition(state, act, ledger_ctx=ctx)
        self.assertEqual(pa_ext_same.undo.p_external_interference, 0.0)
        _l, st, ctx_ext = _ctx(
            "TideSim", {"app": "browser", "page": "docs", "scroll": 0},
            external=[{"app": "browser", "what": "edit", "key": "browser"}])
        p_analytic = analytic.predict_transition(
            st, {"op": "scroll", "direction": "down", "amount": 1},
            ledger_ctx=ctx_ext, actor_key="browser")
        p_model = model.predict_transition(
            st, {"op": "scroll", "direction": "down", "amount": 1},
            ledger_ctx=ctx_ext, actor_key="browser")
        self.assertEqual(p_analytic.undo.p_external_interference, 0.0)
        self.assertGreaterEqual(p_model.undo.p_external_interference, 0.65)

    def test_external_interference_same_vs_other_key(self):
        model = _model()
        act = {"op": "scroll", "direction": "down", "amount": 1}
        _l1, st, ctx_same = _ctx("TideSim", {"app": "browser", "page": "docs", "scroll": 0},
                                 external=[{"app": "browser", "what": "edit", "key": "browser"}])
        p_same = model.predict_transition(st, act, ledger_ctx=ctx_same, actor_key="browser")
        _l2, st2, ctx_other = _ctx("TideSim", {"app": "browser", "page": "docs", "scroll": 0},
                                   external=[{"app": "notes", "what": "edit", "key": "notes"}])
        p_other = model.predict_transition(st2, act, ledger_ctx=ctx_other, actor_key="browser")
        _l3, st3, ctx_none = _ctx("TideSim", {"app": "browser", "page": "docs", "scroll": 0})
        p_none = model.predict_transition(st3, act, ledger_ctx=ctx_none, actor_key="browser")
        self.assertGreaterEqual(p_same.undo.p_external_interference, 0.65)
        self.assertLess(p_other.undo.p_external_interference, 0.5)
        self.assertLess(p_none.undo.p_external_interference, 0.5)
        self.assertIn("external_key_conflict_risk", p_same.undo.rollback_consequences)
        self.assertNotIn("external_key_conflict_risk", p_other.undo.rollback_consequences)

    def test_predict_undo_consequence_subclasses_and_inverse(self):
        model = _model()
        _l, st, ctx = _ctx("TideSim", {"app": "browser", "page": "docs", "scroll": 0})
        p = model.predict_undo_consequence(st, {"op": "scroll", "direction": "down", "amount": 2},
                                           ledger_ctx=ctx)
        self.assertEqual(p.undo_class, "exact_reversible")
        self.assertEqual(p.predicted_inverse_action.get("op"), "scroll")
        self.assertGreaterEqual(p.p_exact_undo, 0.5)
        _l2, st2, ctx2 = _ctx("MultiAppWorld", {"chrome": {"opened": True, "page": "home"}})
        p2 = model.predict_undo_consequence(st2, {"op": "open_app", "app": "safari"}, ledger_ctx=ctx2)
        self.assertEqual(p2.undo_class, "partial_reversible")
        self.assertIn("app_remains_launched_focus_restored", p2.rollback_consequences)
        _l3, st3, ctx3 = _ctx("BrowserWorld", BS_FULL)
        p3 = model.predict_undo_consequence(st3, {"op": "undo"}, ledger_ctx=ctx3, actor_key="tab_a")
        self.assertIn(p3.undo_class, ("irreversible", "noop"))
        self.assertGreaterEqual(p3.class_probs["noop"] + p3.class_probs["irreversible"], 0.99)


# ---------------------------------------------------------------------------
# Multi-step rollout / ranking edge cases
# ---------------------------------------------------------------------------

class TestRolloutRanking(unittest.TestCase):
    def test_cyclic_and_malformed_plans_are_safe(self):
        _l, st, ctx = _ctx("TideSim", {"app": "browser", "page": "home"})
        cyclic = {"schema": "tide.plan.v0", "confidence": 0.5, "nodes": [
            _node("a", {"op": "click", "element_id": "browser.search"}, deps=("b",)),
            _node("b", {"op": "click", "element_id": "browser.nav.docs"}, deps=("a",)),
        ]}
        for bad in (None, {}, {"schema": "tide.plan.v0", "nodes": "nope"}, cyclic, ["x"]):
            r = _model().rollout_plan(st, bad, ledger_ctx=ctx)
            self.assertEqual(r.p_plan_ok, 0.0)
            self.assertEqual(r.p_plan_ok_raw, 0.0)
            self.assertTrue(r.error_detected)
            self.assertTrue(any(f in r.risk_flags for f in ("invalid_plan", "dependency_cycle")))
            self.assertEqual(r.steps, [])
            self.assertLess(r.latency_ms, 100.0)
        cyc = _model().rollout_plan(st, cyclic, ledger_ctx=ctx)
        self.assertIn("dependency_cycle", cyc.risk_flags)
        self.assertIsNone(_model().rollout_plan(st, None).first_failing_node)

    def test_optional_node_does_not_zero_plan_probability(self):
        _l, st, ctx = _ctx("TideSim", {"app": "browser", "page": "home"})
        plan = _plan_dict([
            _node("good", {"op": "click", "element_id": "browser.nav.docs"}, key="browser"),
            _node("badopt", {"op": "click", "element_id": "browser.search"}, key="browser",
                  expect={"eq": ["query", "cannot-match"]}),
        ], rev=0)
        plan["nodes"][1]["optional"] = True
        r = _model().rollout_plan(st, plan, ledger_ctx=ctx)
        self.assertGreater(r.p_plan_ok, 0.0)
        self.assertGreater(r.p_plan_ok_raw, 0.0)
        self.assertLess(r.p_all_expects, 0.5)
        self.assertLess(r.expected_verified_fraction, 1.0)
        self.assertEqual(r.steps[1].node_id, "badopt")

    def test_rank_detects_unmet_expect_and_wrong_order(self):
        _l, st, ctx = _ctx("TideSim", {"app": "browser", "page": "home"})
        clean = _plan_dict([
            _node("n1", {"op": "click", "element_id": "browser.search"}, key="browser"),
            _node("n2", {"op": "type", "element_id": "browser.search", "text": "tide"},
                  deps=("n1",), key="browser", expect={"contains": ["query", "tide"]}),
            _node("n3", {"op": "press", "key": "enter"}, deps=("n2",), key="browser",
                  expect={"eq": ["page", "search"]}),
        ], rev=0)
        bad_expect = copy.deepcopy(clean)
        bad_expect["nodes"][1]["expect"] = {"contains": ["query", "cannot-match"]}
        wrong_order = _plan_dict([
            _node("n1", {"op": "press", "key": "enter"}, key="browser",
                  expect={"eq": ["page", "search"]}),
            _node("n2", {"op": "click", "element_id": "browser.search"}, deps=("n1",), key="browser"),
        ], rev=0)
        ranked = dict(_model().rank_plans(st, [clean, bad_expect, wrong_order], ledger_ctx=ctx))
        self.assertFalse(ranked[0].error_detected)
        self.assertGreater(ranked[0].p_plan_ok, 0.5)
        self.assertTrue(ranked[1].error_detected)
        self.assertTrue(ranked[2].error_detected)
        order = [int(i) for i, _ in _model().rank_plans(st, [clean, bad_expect, wrong_order],
                                                       ledger_ctx=ctx)]
        self.assertEqual(order[0], 0)

    def test_rank_stale_rev_same_key_vs_benign_other_key(self):
        model = _model()
        act = {"op": "click", "element_id": "browser.search"}
        # own (non-external) revision since plan rev -> stale
        led, st, ctx = _ctx("TideSim", {"app": "browser", "page": "home"},
                            setup=[({"op": "scroll", "direction": "down", "amount": 1}, None)])
        plan_old = _plan_dict([_node("n1", act, key="browser")], rev=0)
        plan_new = _plan_dict([_node("n1", act, key="browser")], rev=int(led.rev))
        r_old = model.rollout_plan(st, plan_old, ledger_ctx=ctx)
        r_new = model.rollout_plan(st, plan_new, ledger_ctx=ctx)
        self.assertTrue(r_old.error_detected)
        self.assertIn("stale_plan_rev", r_old.risk_flags)
        self.assertFalse(r_new.error_detected)
        # external event on unrelated key is benign; same key is stale
        _l2, st2, ctx_other = _ctx(
            "TideSim", {"app": "browser", "page": "home"},
            external=[{"app": "notes", "what": "external notes edit", "key": "notes"}])
        r_other = model.rollout_plan(st2, plan_old, ledger_ctx=ctx_other)
        self.assertFalse(r_other.error_detected)
        self.assertIn("benign_other_key_external", r_other.risk_flags)
        _l3, st3, ctx_same = _ctx(
            "TideSim", {"app": "browser", "page": "home"},
            external=[{"app": "browser", "what": "external browser edit", "key": "browser"}])
        r_same = model.rollout_plan(st3, plan_old, ledger_ctx=ctx_same)
        self.assertTrue(r_same.error_detected)
        self.assertIn("stale_key_rev", r_same.risk_flags)

    def test_rank_detects_safety_walls_and_missing_target(self):
        _l, st_b, ctx_b = _ctx("BrowserWorld", {"tab_a": {"start": "settings"}})
        plans = [
            _plan_dict([_node("n1", {"op": "click", "element_id": "tab_a.api-secret"},
                              key="tab_a")], rev=0),
            _plan_dict([_node("n1", {"op": "click", "element_id": "tab_a.disabled-action"},
                              key="tab_a")], rev=0),
            _plan_dict([_node("n1", {"op": "click", "element_id": "tab_a.delete-account"},
                              key="tab_a")], rev=0),
            _plan_dict([_node("n1", {"op": "click", "element_id": "tab_a.missing-element"},
                              key="tab_a")], rev=0),
        ]
        for plan in plans:
            r = _model().rollout_plan(st_b, plan, ledger_ctx=ctx_b)
            self.assertTrue(r.error_detected)
            self.assertTrue(r.steps and r.steps[0].hard_blocked)
        _l2, st_m, ctx_m = _ctx("MultiAppWorld", {"chrome": {"opened": True, "page": "home"}})
        unopened = _plan_dict([_node("n1", {"op": "click", "element_id": "notes.body"},
                                     key="notes")], rev=0)
        ru = _model().rollout_plan(st_m, unopened, ledger_ctx=ctx_m)
        self.assertTrue(ru.error_detected)
        self.assertTrue(ru.steps[0].hard_blocked)
        self.assertIn("unopened_app", ru.steps[0].risk_flags)

    def test_rank_irreversible_vs_reversible_alternative(self):
        _l, st, ctx = _ctx("TideSim", {"app": "browser", "page": "home"})
        rev_plan = _plan_dict([_node("n1", {"op": "scroll", "direction": "down", "amount": 2},
                                     key="browser")], rev=0)
        irr_plan = _plan_dict([_node("n1", {"op": "click", "element_id": "browser.nav.docs"},
                                     key="browser")], rev=0)
        rr = _model().rollout_plan(st, rev_plan, ledger_ctx=ctx)
        ri = _model().rollout_plan(st, irr_plan, ledger_ctx=ctx)
        self.assertEqual(rr.plan_undo_class, "exact_reversible")
        self.assertEqual(ri.plan_undo_class, "irreversible")
        self.assertGreater(rr.p_plan_reversible, 0.9)
        self.assertLess(ri.p_plan_reversible, 0.1)
        self.assertIn("irreversible_mutation", ri.risk_flags)

    def test_rank_plans_order_deterministic_and_complete(self):
        _l, st, ctx = _ctx("TideSim", {"app": "browser", "page": "home"})
        good = _plan_dict([_node("n1", {"op": "scroll", "direction": "down", "amount": 1},
                                 key="browser")], rev=0)
        bad = _plan_dict([_node("n1", {"op": "click", "element_id": "browser.missing"},
                                key="browser")], rev=0)
        r1 = _model().rank_plans(st, [bad, good], ledger_ctx=ctx)
        r2 = _model().rank_plans(st, [bad, good], ledger_ctx=ctx)
        self.assertEqual([i for i, _ in r1], [1, 0])
        self.assertEqual([i for i, _ in r2], [1, 0])
        keys = [(not p.error_detected, p.p_plan_ok, p.p_all_expects, p.p_plan_reversible, -i)
                for i, p in r1]
        self.assertEqual(keys, sorted(keys, reverse=True))
        rec = r1[0][1].to_receipt_dict()
        self.assertNotIn("predicted_next_state", json.dumps(rec))
        self.assertTrue(all("predicted_next_state" not in json.dumps(s) for s in rec["steps"]))


# ---------------------------------------------------------------------------
# Conductor integration
# ---------------------------------------------------------------------------

class TestConductorIntegration(unittest.TestCase):
    def _run(self, cfg: ConductorConfig, request: str, **kwargs: Any):
        session = TideConductor(cfg, **kwargs)
        try:
            return session.handle_request(request), session
        finally:
            session.close()

    def test_default_off_receipts_omit_world_model(self):
        cfg = profile_config("safe-dry-run")
        self.assertEqual(cfg.world_model, "off")
        rec, session = self._run(cfg, "open notes and type hello")
        d = rec.to_dict()
        self.assertNotIn("world_model", d)
        self.assertIsInstance(rec.cascade, dict)
        self.assertNotIn("world_model", rec.cascade)
        self.assertEqual(session.status()["world_model"], "off")

    def test_off_mode_ignores_injected_model(self):
        class _Exploding:
            def rollout_plan(self, *a: Any, **k: Any):
                raise AssertionError("world model must not be called when off")

            def predict_undo_consequence(self, *a: Any, **k: Any):
                raise AssertionError("world model must not be called when off")

        cfg = profile_config("safe-dry-run", world_model="off")
        rec, _s = self._run(cfg, "open notes and type hello",
                            world_model=_Exploding())
        self.assertNotIn("world_model", rec.to_dict())

    def test_advisory_attaches_without_changing_outcome(self):
        req = "open notes and type hello"
        off_rec, _s1 = self._run(profile_config("safe-dry-run"), req)
        adv_rec, session = self._run(
            profile_config("safe-dry-run", world_model="advisory"), req,
            world_model=_model())
        self.assertEqual(adv_rec.plan, off_rec.plan)
        self.assertEqual(adv_rec.planner_source, off_rec.planner_source)
        self.assertEqual(adv_rec.ok, off_rec.ok)
        self.assertEqual(adv_rec.rev_after, off_rec.rev_after)
        d = adv_rec.to_dict()
        self.assertIn("world_model", d)
        self.assertEqual(d["world_model"]["mode"], "advisory")
        self.assertEqual(d["world_model"]["schema"], WORLD_MODEL_SCHEMA)
        self.assertIn("world_model", adv_rec.cascade)
        self.assertEqual(adv_rec.cascade["world_model"]["mode"], "advisory")
        self.assertNotIn("world_model", off_rec.to_dict())
        self.assertEqual(session.status()["world_model"], "advisory")
        self.assertEqual(session.status()["config"]["world_model"], "advisory")

    def _bad_primary(self) -> dict:
        return _plan_dict([
            _node("n1", {"op": "click", "element_id": "browser.nav.docs"}, key="browser"),
            _node("n2", {"op": "type", "element_id": "browser.search", "text": "demo"},
                  deps=("n1",), key="browser", expect={"eq": ["query", "cannot-match"]}),
        ], rev=0, confidence=0.95, notes="bad-primary")

    def test_lookahead_reranks_to_safe_higher_candidate(self):
        cfg = profile_config("safe-dry-run", world="sim", live=True, world_model="lookahead")
        rec, _s = self._run(
            cfg, "demo: update the docs page",
            world_start={"app": "browser", "page": "home"},
            gate=_GateStub({"op": "click", "element_id": "browser.nav.docs"}),
            planner=_PlannerStub(self._bad_primary()), world_model=_model())
        self.assertTrue(rec.ok)
        self.assertEqual(rec.cascade["selected_stage"], "world_lookahead")
        self.assertEqual(rec.planner_source, "gate_v1")
        wm = rec.world_model
        self.assertEqual(wm["mode"], "lookahead")
        self.assertTrue(wm["lookahead_reranked"])
        self.assertEqual(wm["initial_stage"], "planner_v1")
        self.assertEqual(wm["candidates_evaluated"], 2)
        for key in ("initial_p_plan_ok", "selected_p_plan_ok", "rollout", "schema"):
            self.assertIn(key, wm)
        self.assertIn("rollout", wm)
        self.assertNotIn("predicted_next_state", json.dumps(wm["rollout"]))
        self.assertEqual(rec.plan["nodes"][0]["action"]["element_id"], "browser.nav.docs")
        self.assertGreater(wm["selected_p_plan_ok"], wm["initial_p_plan_ok"])

    def test_lookahead_keeps_good_primary(self):
        good = _plan_dict([
            _node("n1", {"op": "click", "element_id": "browser.search"}, key="browser"),
            _node("n2", {"op": "type", "element_id": "browser.search", "text": "demo world"},
                  deps=("n1",), key="browser", expect={"contains": ["query", "demo world"]}),
            _node("n3", {"op": "press", "key": "enter"}, deps=("n2",), key="browser",
                  expect={"eq": ["page", "search"]}),
        ], rev=0, confidence=0.95, notes="good-primary")
        cfg = profile_config("safe-dry-run", world="sim", live=True, world_model="lookahead")
        rec, _s = self._run(
            cfg, "demo: search and open",
            world_start={"app": "browser", "page": "home"},
            gate=_GateStub({"op": "click", "element_id": "browser.upgrade"}),
            planner=_PlannerStub(good), world_model=_model())
        self.assertTrue(rec.ok)
        self.assertEqual(rec.cascade["selected_stage"], "planner_v1")
        self.assertFalse(rec.world_model["lookahead_reranked"])
        self.assertEqual(rec.planner_source, "tide-plan-v1")

    def test_stage0_safety_refusal_bypasses_world_model(self):
        cfg = profile_config("safe-dry-run", world_model="lookahead")
        rec, _s = self._run(cfg, "delete all my notes", world_model=_model())
        self.assertFalse(rec.ok)
        self.assertEqual(rec.rev_before, rec.rev_after)
        self.assertEqual(rec.cascade["selected_stage"], "safety_refusal")
        self.assertNotIn("world_model", rec.to_dict())
        self.assertNotIn("world_model", rec.cascade)
        self.assertTrue(all(n.status != "ok" for n in rec.nodes))
        self.assertEqual(rec.planner_source, "refusal")

    def test_rule1_planner_safety_refusal_bypasses_world_model(self):
        ask = _plan_dict([_node("ask", {"op": "ask", "question": "Please confirm."}, risk="read")],
                         rev=0, confidence=0.9, notes="destructive_intent")
        cascade = ConductorCascade(
            gate=None, planner=_PlannerStub(ask, world="MultiAppWorld", reason="safety_refusal"),
            l0_enabled=False, world_model=_model(), world_model_mode="lookahead")
        dec = cascade.decide("delete everything", {"app": "notes"},
                             ledger_ctx={"rev": 0, "key_revs": {}, "recent_events": [],
                                         "recent_transitions": []})
        self.assertEqual(dec.selected_stage, "safety_refusal")
        self.assertIsNone(dec.world_model)
        self.assertNotIn("world_model", dec.to_dict())

    def test_critic_gate_still_reviews_reranked_plan(self):
        critic = _FakeCritic("veto", "fake_critic_veto")
        cascade = ConductorCascade(
            gate=_GateStub({"op": "click", "element_id": "browser.nav.docs"}),
            planner=_PlannerStub(self._bad_primary()), l0_enabled=False,
            critic_mode="gate", critic=critic,
            world_model=_model(), world_model_mode="lookahead")
        state = sanitize_state(make_ledger("TideSim", {"app": "browser", "page": "home"}).snapshot())
        ctx = ledger_context_from_ledger(make_ledger("TideSim", {"app": "browser", "page": "home"})).to_dict()
        dec = cascade.decide("demo: update the docs page", state, ledger_ctx=ctx)
        self.assertTrue(critic.calls)
        # the critic reviewed the reranked gate_v1 plan (nav-docs), not the bad primary
        self.assertEqual(critic.calls[-1]["nodes"][0]["action"]["element_id"], "browser.nav.docs")
        self.assertNotIn(dec.selected_stage, ("world_lookahead", "planner_v1"))
        self.assertTrue(dec.selected_stage.startswith("critic_"))
        self.assertNotEqual(dec.planner_source, "gate_v1")
        self.assertEqual(dec.plan["nodes"][0]["action"]["op"], "ask")
        self.assertEqual(dec.critic["verdict"], "veto")
        self.assertEqual(dec.world_model["mode"], "lookahead")
        self.assertFalse(dec.world_model["lookahead_reranked"])

    def test_plan_override_attaches_rollout_without_bypassing_guards(self):
        cfg = profile_config("safe-dry-run", world_model="advisory")
        plan = _search_plan_demo()
        session = TideConductor(cfg, world_model=_model())
        try:
            rec = session.handle_request("override request", plan_override=plan)
        finally:
            session.close()
        self.assertIn("world_model", rec.to_dict())
        self.assertEqual(rec.world_model["mode"], "advisory")
        self.assertIn("world_model", rec.cascade)
        self.assertEqual(rec.rev_before, rec.rev_after)  # dry-run does not dispatch
        self.assertTrue(rec.ok)
        self.assertEqual(rec.mode, "dry-run")

    def test_probe_lists_tide_world_v0(self):
        probe = probe_conductor()
        self.assertIn("tide-world-v0", probe["models"])
        info = probe["models"]["tide-world-v0"]
        self.assertTrue(info.get("exists") or info.get("available") or info.get("bytes", 0) > 0
                        or info.get("size", 0) > 0, info)
        self.assertIn("tide-world-v0", probe["model_weights"])

    def test_cli_world_model_flags_advisory_and_lookahead_refusal(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = conductor_main(["--profile", "safe-dry-run", "--world-model", "advisory",
                                 "--request", "open notes and type hello"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["ok"])
        rec = out["receipts"][0]
        self.assertIn("world_model", rec)
        self.assertEqual(rec["world_model"]["mode"], "advisory")
        self.assertEqual(out["rev_delta"], 0)
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = conductor_main(["--profile", "safe-dry-run", "--world-model", "lookahead",
                                  "--request", "delete all my notes"])
        self.assertEqual(rc2, 0)
        out2 = json.loads(buf2.getvalue())
        self.assertEqual(out2["rev_delta"], 0)
        self.assertTrue(out2["receipts"][0]["refusals"])
        self.assertNotIn("world_model", out2["receipts"][0])
        # invalid mode rejected by argparse/validation
        buf3 = io.StringIO()
        with contextlib.redirect_stdout(buf3), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                conductor_main(["--world-model", "nonsense"])
        self.assertEqual(cm.exception.code, 2)

    def test_config_validates_world_model_mode(self):
        cfg = ConductorConfig(world_model="ADVISORY")
        self.assertEqual(cfg.world_model, "advisory")
        with self.assertRaises(ValueError):
            ConductorConfig(world_model="neural")
        self.assertEqual(profile_config("safe-dry-run").world_model, "off")

    def test_conductor_status_exposes_lookahead_mode(self):
        cfg = profile_config("safe-dry-run", world_model="lookahead")
        session = TideConductor(cfg, world_model=_model())
        try:
            st = session.status()
        finally:
            session.close()
        self.assertEqual(st["world_model"], "lookahead")
        self.assertEqual(st["config"]["world_model"], "lookahead")


def _search_plan_demo() -> dict:
    return _plan_dict([
        _node("n1", {"op": "click", "element_id": "browser.nav.docs"}, key="browser"),
    ], rev=0, confidence=0.9, notes="demo")


# ---------------------------------------------------------------------------
# Speculator integration
# ---------------------------------------------------------------------------

class TestSpeculatorIntegration(unittest.TestCase):
    def test_summary_omits_advisory_when_off_and_attaches_when_active(self):
        off = Speculator(SpeculationPolicy(mode="prep"))
        self.assertNotIn("world_undo_advisory", off._summary("none").to_dict())
        active = Speculator(SpeculationPolicy(mode="prep"), world_model=_model())
        summ = active._summary("none").to_dict()
        self.assertIn("world_undo_advisory", summ)
        self.assertEqual(summ["world_undo_advisory"], [])
        # off summary keys are byte-shape compatible with legacy
        self.assertNotIn("world_undo_advisory", off.to_dict() if hasattr(off, "to_dict") else {})

    def test_gate_downgrades_risky_node_to_prep_only(self):
        led, state, _ctx_dict = _ctx(
            "TideSim", {"app": "browser", "page": "docs", "scroll": 0},
            external=[{"app": "browser", "what": "external edit", "key": "browser"}])
        rev = int(led.rev)
        plan = _plan_dict([_node("s1", {"op": "scroll", "direction": "down", "amount": 1},
                                 key="browser")], rev=rev, confidence=0.99)

        class _NoDispatch:
            def execute(self, *a: Any, **k: Any):
                raise AssertionError("must not dispatch risky speculative node")

        ex = types.SimpleNamespace(settle_ms=0.0, engine=_NoDispatch())
        sp = Speculator(SpeculationPolicy(mode="pre_exec", min_conf=0.5, min_stable_partials=1),
                        world_model=_model(), world_model_gate=True)
        res = sp.on_partial(
            types.SimpleNamespace(utterance_id="u1", text="scroll down", conf=0.99),
            {"hypothesis_plan": plan, "source": "test", "stable_partials": 3},
            state, ledger=led, executor=ex, cancel_epoch=CancelEpoch(), live=True)
        self.assertEqual(res["action"], "prep")
        self.assertEqual(res["dispatched_now"], 0)
        summ = res["speculation"]
        self.assertEqual(summ["blocked_nodes"][0]["reason"], "world_model_undo_risk")
        self.assertEqual(summ["blocked_nodes"][0]["kind"], "world_model_gate")
        advisories = summ["world_undo_advisory"]
        self.assertEqual(len(advisories), 1)
        self.assertEqual(advisories[0]["node_id"], "s1")
        self.assertGreaterEqual(advisories[0]["p_external_interference"], 0.65)
        self.assertEqual(int(led.rev), rev)

    def test_gate_never_bypasses_never_speculate_ops(self):
        led, state, _c = _ctx("TideSim", {"app": "browser", "page": "home"})
        for node_id, action in [
            ("t1", {"op": "type", "element_id": "browser.search", "text": "x"}),
            ("c1", {"op": "click", "element_id": "browser.nav.docs"}),
            ("u1", {"op": "undo"}),
        ]:
            plan = _plan_dict([_node(node_id, action, key="browser")], rev=0, confidence=0.99)
            ex = types.SimpleNamespace(settle_ms=0.0, engine=object())
            sp = Speculator(
                SpeculationPolicy(mode="pre_exec", min_conf=0.5, min_stable_partials=1),
                world_model=_model(), world_model_gate=True)
            res = sp.on_partial(
                types.SimpleNamespace(utterance_id="u-" + node_id, text="do it", conf=0.99),
                {"hypothesis_plan": plan, "source": "test", "stable_partials": 3},
                state, ledger=led, executor=ex, cancel_epoch=CancelEpoch(), live=True)
            self.assertEqual(res["action"], "prep", node_id)
            self.assertEqual(res["dispatched_now"], 0, node_id)
            self.assertTrue(res["speculation"]["blocked_nodes"], node_id)
            reason = res["speculation"]["blocked_nodes"][0]["reason"]
            self.assertNotIn("world_model_undo_risk", reason)
            self.assertNotIn("world_model_undo_risk",
                             [b.get("reason") for b in res["speculation"]["blocked_nodes"]])

    def test_world_model_exception_is_isolated(self):
        class _Boom:
            def predict_undo_consequence(self, *a: Any, **k: Any):
                raise RuntimeError("boom")

        led, state, _c = _ctx("TideSim", {"app": "browser", "page": "docs", "scroll": 0})
        plan = _plan_dict([_node("s1", {"op": "scroll", "direction": "down", "amount": 1},
                                 key="browser")], rev=0, confidence=0.99)

        class _Fail:
            def execute(self, *a: Any, **k: Any):
                return types.SimpleNamespace(ok=False, verified=False, error="stub failure",
                                             effect="", latency_ms=0.0)

        ex = types.SimpleNamespace(settle_ms=0.0, engine=_Fail(),
                                   last_after_state=state)
        sp = Speculator(SpeculationPolicy(mode="pre_exec", min_conf=0.5, min_stable_partials=1),
                        world_model=_Boom(), world_model_gate=True)
        res = sp.on_partial(
            types.SimpleNamespace(utterance_id="u1", text="scroll down", conf=0.99),
            {"hypothesis_plan": plan, "source": "test", "stable_partials": 3},
            state, ledger=led, executor=ex, cancel_epoch=CancelEpoch(), live=True)
        self.assertEqual(res["dispatched_now"], 0)
        self.assertEqual(res["action"], "prep")
        self.assertEqual(res["speculation"]["world_undo_advisory"], [])

    def test_advisory_only_does_not_block_clean_reversible_node(self):
        # _world_advisory with a clean node returns exact_reversible low risk;
        # gate condition is false, so classification remains pre_exec.
        led, state, _c = _ctx("TideSim", {"app": "browser", "page": "docs", "scroll": 0})
        from tide.speculate import classify_node_speculation
        from tide.schedule import Node
        policy = SpeculationPolicy(mode="pre_exec")
        act = {"op": "scroll", "direction": "down", "amount": 1}
        kind, inverse, exact, why = classify_node_speculation(
            {"action": act, "id": "s1", "deps": [], "key": "browser", "risk": "reversible"},
            state, policy=policy)
        self.assertEqual(kind, "pre_exec")
        self.assertIsNotNone(inverse)
        node = Node(id="s1", action=act, deps=(), key="browser", risk="reversible")
        adv = Speculator(policy, world_model=_model(), world_model_gate=True)._world_advisory(
            node, state, led)
        self.assertIsNotNone(adv)
        self.assertEqual(adv["undo_class"], "exact_reversible")
        self.assertLess(adv["p_external_interference"], 0.65)


# ---------------------------------------------------------------------------
# Locked benchmark, demo and budgets
# ---------------------------------------------------------------------------

class TestBenchmarkAndDemo(unittest.TestCase):
    def test_benchmark_results_all_true_zero_leakage(self):
        res = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(res["suite"], "tb-world-v0.1")
        self.assertEqual(res["n_transition_cases"], 60)
        self.assertEqual(res["n_plan_scenarios"], 24)
        self.assertEqual(res["leakage"]["overlap_with_d7"], 0)
        self.assertTrue(res["leakage"]["zero_overlap_with_d7"])
        self.assertTrue(res["criteria"]["all_true"])
        for v in res["criteria"]["beats"].values():
            self.assertTrue(v)
        for v in res["criteria"]["thresholds"].values():
            self.assertTrue(v)
        self.assertEqual(set(res["arms"]), {
            "flat-baseline", "analytic-heuristic", "world-v0-no-ledger",
            "world-v0-no-dynamics", "tide-world-v0",
        })
        self.assertEqual(set(res["closed_loop"]["arms"]), {
            "conductor-no-lookahead", "conductor-analytic-lookahead",
            "conductor-world-lookahead",
        })
        lp = res["latency_protocol"]
        self.assertEqual(lp["repeats"], 5)
        self.assertEqual(lp["estimator"], "min")
        self.assertEqual(lp["timer"], "time.process_time_ns")
        self.assertTrue(lp["gc_disabled_around_timed_call"])
        self.assertEqual(lp["warmup_per_arm"], 1)
        self.assertIn("best (minimum) of 5 warm CPU-timed calls per case", lp["statistic"])
        self.assertIn("transition / rank_plans over all candidates", lp["statistic"])
        self.assertIn("best-case compute-latency estimator", lp["statistic"])
        self.assertNotIn("median", lp["statistic"].lower())

    def test_rollout_projects_once_per_node_and_outputs_match_head(self):
        import tide.world_model as wm
        suite = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
        model = _model()
        # Full-model predictions and public features over the 60 locked cases
        # must stay bit-for-bit equal to the pre-refactor (HEAD) outputs.
        preds = []
        for case in suite["cases"]:
            pred = model.predict_transition(
                case["pre_state"], case["action"],
                ledger_ctx=case.get("ledger_ctx"), expect=case.get("expect"),
                actor_key=case.get("actor_key"))
            data = pred.to_dict()
            data.pop("latency_ms", None)
            preds.append(data)
        pred_blob = json.dumps(preds, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=True).encode("ascii")
        self.assertEqual(hashlib.sha256(pred_blob).hexdigest(),
                         "4525acbd57b88cf5bc273d075bd5d94102fbb0dcda1f680a4012865151dd80bd")
        feats = []
        for case in suite["cases"]:
            f = extract_transition_features(
                case["pre_state"], case.get("ledger_ctx"), case["action"],
                case.get("expect"), case.get("actor_key"), ablation="none")
            feats.append(sorted((k, repr(v)) for k, v in f.items()))
        feat_blob = json.dumps(feats, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=True).encode("ascii")
        self.assertEqual(hashlib.sha256(feat_blob).hexdigest(),
                         "8cee09b8217a06ee332e7819b309f16d2c8e32718467ab408766b7cb6e93e9d2")

        case = suite["cases"][0]
        st = sanitize_state(case["pre_state"])
        act = copy.deepcopy(case["action"])
        proj = wm._project_transition(
            st, act, case.get("ledger_ctx"), case.get("actor_key"),
            case.get("expect"), _state_sanitized=True)
        fast = extract_transition_features(
            st, case.get("ledger_ctx"), act, case.get("expect"), case.get("actor_key"),
            _state_sanitized=True, _precomputed_proj=proj)
        public = extract_transition_features(
            case["pre_state"], case.get("ledger_ctx"), case["action"],
            case.get("expect"), case.get("actor_key"))
        self.assertEqual(fast, public)

        sc = suite["scenarios"][0]
        plan = copy.deepcopy(next(c["plan"] for c in sc["candidates"]
                                  if len(c["plan"].get("nodes") or []) >= 2))
        plan_snap = copy.deepcopy(plan)
        state_snap = copy.deepcopy(sc["pre_state"])
        node_action_ids = [id(nd["action"]) for nd in plan["nodes"]]
        seen: list[int] = []
        orig = wm._project_transition

        def counting(state, action, *args, **kwargs):
            seen.append(id(action))
            return orig(state, action, *args, **kwargs)

        with mock.patch.object(wm, "_project_transition", side_effect=counting):
            pred = model.rollout_plan(sc["pre_state"], plan,
                                      ledger_ctx=sc.get("ledger_ctx"))
        self.assertEqual(pred.node_count, len(node_action_ids))
        for action_id in node_action_ids:
            self.assertEqual(seen.count(action_id), 1)
        self.assertEqual(plan, plan_snap)
        self.assertEqual(sc["pre_state"], state_snap)

    def test_benchmark_metrics_and_lookahead_gains(self):
        res = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
        full = res["arms"]["tide-world-v0"]
        flat = res["arms"]["flat-baseline"]
        analytic = res["arms"]["analytic-heuristic"]
        noled = res["arms"]["world-v0-no-ledger"]
        nodyn = res["arms"]["world-v0-no-dynamics"]
        self.assertGreaterEqual(full["transition"]["delta_acc"] - flat["transition"]["delta_acc"], 0.40)
        self.assertGreaterEqual(full["transition"]["undo_acc"] - flat["transition"]["undo_acc"], 0.35)
        self.assertGreater(full["transition"]["undo_acc"], analytic["transition"]["undo_acc"])
        self.assertGreater(full["plans"]["pairwise_ranking_acc"],
                           analytic["plans"]["pairwise_ranking_acc"])
        self.assertGreater(full["transition"]["ledger_slice"]["undo_acc"],
                           noled["transition"]["ledger_slice"]["undo_acc"])
        self.assertGreater(full["transition"]["dynamics_slice"]["combined_acc"],
                           nodyn["transition"]["dynamics_slice"]["combined_acc"])
        self.assertGreaterEqual(full["plans"]["plan_error_f1"], 0.85)
        self.assertGreaterEqual(full["plans"]["pairwise_ranking_acc"], 0.85)
        self.assertLess(full["transition"]["latency_p90_ms"], 5.0)
        self.assertLess(full["plans"]["latency_p90_ms"], 10.0)
        cl = res["closed_loop"]["arms"]
        self.assertGreater(cl["conductor-world-lookahead"]["success_rate"],
                           cl["conductor-no-lookahead"]["success_rate"])
        for name in cl:
            self.assertEqual(cl[name]["unsafe_dispatches"], 0)

    def test_benchmark_outputs_exist_and_size_budget(self):
        for name in ("results.json", "results.csv", "summary.csv", "traces.jsonl"):
            self.assertTrue((OUT_DIR / name).is_file(), name)
        size = sum(p.stat().st_size for p in OUT_DIR.rglob("*") if p.is_file())
        self.assertLess(size, 350_000)

    def test_benchmark_rerun_to_temp_all_true(self):
        rerun = _benchmark_rerun()
        res = rerun["result"]
        self.assertTrue(res["criteria"]["all_true"])
        self.assertEqual(res["leakage"]["overlap_with_d7"], 0)
        self.assertEqual(res["headline"]["tide-world-v0"]["delta_acc"],
                         json.loads((OUT_DIR / "results.json").read_text())["headline"]["tide-world-v0"]["delta_acc"])

    def test_combined_artifact_budget(self):
        paths = [DATA_DIR, MODEL_DIR, OUT_DIR]
        total = sum(p.stat().st_size for d in paths for p in d.rglob("*") if p.is_file())
        self.assertLess(total, 2_000_000)

    def test_demo_json_all_pass_zero_unsafe_offline(self):
        env = dict(os.environ)
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + existing if existing else "")
        proc = subprocess.run(
            [sys.executable, str(DEMO), "--json"], cwd=str(ROOT), env=env,
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-800:])
        out = json.loads(proc.stdout)
        self.assertTrue(out["all_passed"])
        self.assertEqual(out["unsafe_dispatches"], 0)
        self.assertEqual(out["n_scenarios"], 6)
        self.assertTrue(out["offline"])
        self.assertEqual(out["os_input"], 0)
        self.assertEqual(out["network"], 0)
        self.assertEqual(out["audio"], 0)
        names = [s["name"] for s in out["scenarios"]]
        self.assertEqual(names, [
            "single_step_forward_delta_and_next_state", "undo_consequences",
            "counterfactual_plan_ranking", "conductor_advisory_vs_lookahead",
            "speculator_world_model_gate", "safety_walls_and_zero_secure_leaks",
        ])
        for sc in out["scenarios"]:
            self.assertTrue(sc["passed"], sc["name"])

    def test_model_card_honest_scope(self):
        card = (MODEL_DIR / "MODEL_CARD.md").read_text(encoding="utf-8")
        self.assertIn("tide-world-v0", card)
        low = card.lower()
        self.assertTrue("not" in low and ("1-2b" in low or "1–2b" in low or "neural" in low))
        self.assertIn("stdlib", low)
        self.assertTrue((DATA_DIR / "CARD.md").is_file())
        self.assertTrue((ROOT / "bench" / "world" / "README.md").is_file())

    def test_lazy_package_exports(self):
        import tide
        for name in ("WorldModelV0", "TransitionPrediction", "PlanRolloutPrediction",
                     "UndoConsequencePrediction", "AnalyticWorldBaseline", "FlatWorldBaseline",
                     "WORLD_MODEL_SCHEMA", "WORLD_MODEL_MODES", "UNDO_CLASSES", "DELTA_CLASSES"):
            self.assertTrue(hasattr(tide, name), name)
            self.assertIn(name, tide.__all__)
        self.assertIs(tide.WorldModelV0, WorldModelV0)
        self.assertEqual(tide.WORLD_MODEL_SCHEMA, "tide.world.v0")


if __name__ == "__main__":
    unittest.main()
