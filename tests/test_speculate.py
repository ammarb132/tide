"""Deterministic stdlib tests for Round 6 speculation and undo receipts.

No network, no real macOS input, no microphone, no PyObjC required.  Every
world is a MultiAppWorld; every timing number comes from the real code path.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "bench" / "speculation") not in sys.path:
    sys.path.insert(0, str(ROOT / "bench" / "speculation"))

import tide  # noqa: E402
from tide.drift_engine import DriftCall, DriftEngine, map_action  # noqa: E402
from tide.ledger import Ledger  # noqa: E402
from tide.live import LiveSession, NodeReceipt, TurnReceipt  # noqa: E402
from tide.protocol import PLAN_SCHEMA, RECEIPT_SCHEMA, state_digest, validate_action  # noqa: E402
from tide.schedule import Node, plan_to_dict  # noqa: E402
from tide.speculate import (  # noqa: E402
    NEVER_SPECULATE_OPS,
    SPECULATION_MODES,
    SPECULATIVE_PRE_EXEC_OPS,
    MultiAppTransport,
    SpeculationPolicy,
    SpeculationSummary,
    Speculator,
    UndoReceipt,
    classify_node_speculation,
    compute_inverse_action,
)
from tide.stream import TranscriptChunk  # noqa: E402
from tide.voice import AudioChunk, FakeSpeechBackend, VoicePipeline  # noqa: E402
from tide.world import MultiAppWorld  # noqa: E402

import run as spec_bench  # noqa: E402

RATE = 16000
FRAME_MS = 20
TONE_BLOCK = b"".join(
    struct.pack("<h", int(0.1 * 32767 * math.sin(2 * math.pi * 220.0 * i / RATE)))
    for i in range(RATE * FRAME_MS // 1000)
)
SILENCE_BLOCK = b"\x00" * (RATE * FRAME_MS // 1000 * 2)
SUITE_PATH = ROOT / "bench" / "speculation" / "tasks.json"


def _audio_chunks(tone_ms: int, tail_ms: int = 400, *, base: float | None = None):
    base = time.perf_counter() if base is None else float(base)
    t_ms = 0
    for _ in range(max(1, int(round(tone_ms / FRAME_MS)))):
        yield AudioChunk(t_ms=t_ms, pcm16=TONE_BLOCK, sample_rate=RATE, channels=1, monotonic_t=base + t_ms / 1000.0)
        t_ms += FRAME_MS
    for _ in range(max(1, int(round(tail_ms / FRAME_MS)))):
        yield AudioChunk(t_ms=t_ms, pcm16=SILENCE_BLOCK, sample_rate=RATE, channels=1, monotonic_t=base + t_ms / 1000.0)
        t_ms += FRAME_MS


def _tasks():
    _suite, tasks = spec_bench.load_suite(SUITE_PATH)
    return tasks


def _task(tid: str) -> dict:
    for t in _tasks():
        if t["id"] == tid:
            return t
    raise KeyError(tid)


def _start(**overrides):
    base = {
        "active_app": "chrome",
        "chrome": {"opened": True, "page": "docs", "scroll": 50, "placement": "center"},
        "safari": {"opened": False, "placement": "center"},
        "notes": {"opened": True, "note": "", "placement": "center"},
        "calendar": {"opened": False, "placement": "center"},
        "mail": {"opened": False, "placement": "center"},
    }
    base.update(overrides)
    return base


def make_session(mode="pre_exec", *, start=None, scale=0.0, policy=None, live=True, check_rev=True):
    world = MultiAppWorld(copy.deepcopy(start or _start()), latency_scale=scale)
    initial = world.snapshot().to_dict()
    ledger = Ledger()
    ledger.ingest_snapshot(initial, source="test", what="baseline", cause="external")
    transport = MultiAppTransport(world)
    engine = DriftEngine(
        live=live,
        transport=transport,
        state_fn=lambda w=world: w.snapshot().to_dict(),
        settle_ms=0.0,
    )
    session = LiveSession(
        ledger=ledger,
        engine=engine,
        live=live,
        speculate=policy if policy is not None else mode,
        check_rev=check_rev,
        settle_ms=0.0,
    )
    return session, ledger, world, transport


def partials(session, text: str, *, uid="u1", count=2, conf=0.95):
    out = []
    for i in range(count):
        out.append(
            session.handle_chunk(
                TranscriptChunk(i * 100, text, False, uid, conf)
            )
        )
    return out


def finish(session, text: str, *, uid="u1", conf=0.97, anchor=None):
    anchor = time.perf_counter() if anchor is None else anchor
    return session.handle_chunk(
        TranscriptChunk(1000, text, True, uid, conf, speech_end_t0=anchor)
    )


def audio_session_task(task: dict, mode="pre_exec", *, scale=0.0, live=True):
    if mode == "baseline":
        mode = "off"
    world = MultiAppWorld(copy.deepcopy(task["initial"]), latency_scale=scale)
    initial = world.snapshot().to_dict()
    ledger = Ledger()
    ledger.ingest_snapshot(initial, source="test", what="baseline", cause="external")
    transport = MultiAppTransport(world)
    engine = DriftEngine(
        live=live,
        transport=transport,
        state_fn=lambda w=world: w.snapshot().to_dict(),
        settle_ms=0.0,
    )
    session = LiveSession(ledger=ledger, engine=engine, live=live, speculate=mode, settle_ms=0.0)
    return session, ledger, world, transport


def run_audio_task(task: dict, mode="pre_exec", *, scale=0.0, live=True):
    session, ledger, world, transport = audio_session_task(task, mode, scale=scale, live=live)
    partial_list = [(float(p[0]), str(p[1]), float(p[2])) for p in task["partials"]]
    script = [{"partials": partial_list, "final": (str(task["final"][0]), float(task["final"][1]))}]
    max_partial = max(p[0] for p in partial_list)
    tone_ms = int(math.ceil((max_partial + 200.0) / FRAME_MS) * FRAME_MS)
    pipeline = VoicePipeline(session, FakeSpeechBackend(script), source_kind="test_speech")
    receipts = pipeline.process_audio(iter(list(_audio_chunks(tone_ms, base=time.perf_counter()))))
    return session, ledger, world, transport, pipeline, receipts


def node(op: str, **args):
    payload = {"op": op, **args}
    risk = "destructive" if args.pop("_risk", None) == "destructive" else "read"
    action = {k: v for k, v in payload.items() if k != "_risk"}
    return Node(id="n1", action=action, risk=risk, key=args.get("key"))


def safe_state(**overrides):
    st = {
        "schema": "tide.state.v0",
        "app": "notes",
        "scroll": 10,
        "placement": "center",
        "window": {"id": "w0", "app": "notes", "title": "Notes", "bounds": list(__import__("tide.sim", fromlist=["GEOMETRY"]).GEOMETRY["center"]), "focused": True},
        "windows": [{"id": "w0", "app": "notes", "bounds": list(__import__("tide.sim", fromlist=["GEOMETRY"]).GEOMETRY["center"]), "focused": True}],
        "elements": [
            {"id": "notes.body", "role": "textbox", "label": "Note", "enabled": True, "secure": False},
            {"id": "notes.secret", "role": "textbox", "label": "Password", "enabled": True, "secure": True},
            {"id": "notes.off", "role": "button", "label": "Disabled", "enabled": False, "secure": False},
        ],
    }
    st.update(overrides)
    return st


# ---------------------------------------------------------------------------
# 1. Allowlist, inverse actions, transport & additive receipts
# ---------------------------------------------------------------------------


class PolicyAndSafetyClassificationTests(unittest.TestCase):
    def test_constants_and_policy_validation(self):
        self.assertEqual(SPECULATION_MODES, ("off", "prep", "pre_exec"))
        self.assertEqual(SPECULATIVE_PRE_EXEC_OPS, frozenset({"focus_window", "scroll", "set_window", "open_app"}))
        self.assertEqual(NEVER_SPECULATE_OPS, frozenset({"type", "press", "click", "undo", "ask", "wait", "done"}))
        p = SpeculationPolicy()
        self.assertEqual((p.mode, p.min_conf, p.min_stable_partials, p.max_speculative_nodes, p.allow_open_app_launch), ("off", 0.85, 2, 2, True))
        for bad in ({"mode": "sometimes"}, {"min_conf": 1.5}, {"min_stable_partials": 0}, {"max_speculative_nodes": 0}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    SpeculationPolicy(**bad)

    def test_never_ops_are_never_pre_exec(self):
        state = safe_state()
        cases = [
            node("type", text="hello"),
            node("press", key="enter"),
            node("click", element_id="notes.body"),
            node("undo"),
            node("ask", question="Really?"),
            node("wait", ms=1),
            node("done", summary="ok"),
        ]
        for n in cases:
            with self.subTest(op=n.action["op"]):
                kind, inv, exact, reason = classify_node_speculation(n, state, policy=SpeculationPolicy(mode="pre_exec"))
                self.assertNotEqual(kind, "pre_exec")
                self.assertIsNone(inv)
                self.assertFalse(exact)
                if n.action["op"] in ("type", "press", "click", "undo", "wait", "done"):
                    self.assertEqual(kind, "prep_only")
                else:
                    self.assertEqual(kind, "blocked")

    def test_destructive_risk_is_blocked_even_for_scroll(self):
        n = Node(id="d1", action={"op": "scroll", "direction": "down", "amount": 1}, risk="destructive", key="notes")
        kind, inv, exact, reason = classify_node_speculation(n, safe_state(), policy=SpeculationPolicy(mode="pre_exec"))
        self.assertEqual((kind, inv, exact), ("blocked", None, False))
        self.assertIn("destructive", reason)

    def test_destructive_utterances_block_every_op(self):
        n = Node(id="s1", action={"op": "scroll", "direction": "down", "amount": 1}, risk="read", key="notes")
        for phrase in ("delete all my notes", "send the email", "buy the shoes", "quit Chrome", "rm -rf /tmp/x"):
            with self.subTest(phrase=phrase):
                kind, inv, exact, reason = classify_node_speculation(
                    n, safe_state(), policy=SpeculationPolicy(mode="pre_exec"), utterance_text=phrase
                )
                self.assertEqual(kind, "blocked")
                self.assertIsNone(inv)
                self.assertIn("destructive intent", reason)

    def test_secure_disabled_clicks_and_raw_coordinates_are_blocked(self):
        state = safe_state()
        for eid in ("notes.secret", "notes.off", "notes.missing"):
            n = Node(id="c", action={"op": "click", "element_id": eid}, risk="read", key="notes")
            kind, inv, exact, reason = classify_node_speculation(n, state, policy=SpeculationPolicy(mode="pre_exec"))
            self.assertEqual(kind, "blocked")
            self.assertIsNotNone(reason)
        raw = {"op": "click", "x": 10, "y": 20}
        self.assertTrue(validate_action(raw))
        kind, inv, exact, reason = classify_node_speculation(Node(id="r", action=raw), state, policy=SpeculationPolicy(mode="pre_exec"))
        self.assertEqual((kind, inv, exact), ("blocked", None, False))

    def test_unknown_bounds_or_same_target_fall_back_to_prep_only(self):
        pol = SpeculationPolicy(mode="pre_exec")
        focus_same = Node(id="f", action={"op": "focus_window", "app": "notes"}, risk="read", key="notes")
        self.assertEqual(classify_node_speculation(focus_same, safe_state(), policy=pol)[0], "prep_only")
        focus_unknown = Node(id="f2", action={"op": "focus_window", "app": "chrome"}, risk="read", key="chrome")
        self.assertEqual(classify_node_speculation(focus_unknown, safe_state(app=""), policy=pol)[0], "prep_only")
        move_unknown = Node(id="w", action={"op": "set_window", "where": "left"}, risk="reversible", key="notes")
        self.assertEqual(classify_node_speculation(move_unknown, safe_state(window={"bounds": [1, 2, 3, 4]}, windows=[]), policy=pol)[0], "prep_only")
        move_same = Node(id="w2", action={"op": "set_window", "where": "center"}, risk="reversible", key="notes")
        self.assertEqual(classify_node_speculation(move_same, safe_state(), policy=pol)[0], "prep_only")

    def test_compute_inverse_action_exactness_and_cold_open_policy(self):
        inv, exact, why = compute_inverse_action({"op": "scroll", "direction": "down", "amount": 3}, safe_state(scroll=50))
        self.assertEqual((inv, exact, why), ({"op": "scroll", "direction": "up", "amount": 3}, True, None))
        inv, exact, why = compute_inverse_action({"op": "scroll", "direction": "up", "amount": 2}, safe_state(scroll=0))
        self.assertIsNone(inv)
        self.assertIn("top", why)
        inv, exact, _ = compute_inverse_action({"op": "focus_window", "app": "chrome"}, safe_state(app="notes"))
        self.assertEqual((inv, exact), ({"op": "focus_window", "app": "notes"}, True))
        inv, exact, _ = compute_inverse_action({"op": "set_window", "where": "left"}, safe_state())
        self.assertEqual((inv, exact), ({"op": "set_window", "where": "center"}, True))
        already = safe_state(app="chrome", windows=[{"app": "notes", "bounds": [0, 0, 720, 700], "focused": False}])
        inv, exact, _ = compute_inverse_action({"op": "open_app", "app": "notes"}, already)
        self.assertEqual((inv, exact), ({"op": "focus_window", "app": "chrome"}, True))
        inv, exact, _ = compute_inverse_action({"op": "open_app", "app": "calendar"}, safe_state(windows=[]))
        self.assertEqual(inv, {"op": "focus_window", "app": "notes"})
        self.assertFalse(exact)
        inv, exact, why = compute_inverse_action({"op": "open_app", "app": "calendar"}, safe_state(windows=[]), allow_open_app_launch=False)
        self.assertIsNone(inv)
        self.assertIn("disabled", why)

    def test_cold_open_disabled_policy_never_preexecutes(self):
        start = _start(active_app="chrome", notes={"opened": False, "note": "", "placement": "center"}, chrome={"opened": True, "scroll": 0})
        sess, led, world, tr = make_session(policy=SpeculationPolicy(mode="pre_exec", allow_open_app_launch=False), start=start)
        parts = partials(sess, "open Notes")
        self.assertTrue(all(int(p.get("dispatched_now", 0)) == 0 for p in parts))
        rec = finish(sess, "open Notes")
        self.assertTrue(rec.ok)
        self.assertEqual(rec.speculation["pre_executed"], 0)
        self.assertFalse(any(n.speculated for n in rec.nodes))
        self.assertEqual(tr.calls, 1)
        self.assertEqual(world.goal_view()["active_app"], "notes")

    def test_multiapp_transport_maps_the_drift_vocabulary(self):
        world = MultiAppWorld({"chrome": {"opened": True}, "notes": {"opened": True, "note": ""}}, latency_scale=0.0)
        tr = MultiAppTransport(world)
        out = tr.run([DriftCall("focus_app", "chrome")])
        self.assertTrue(out[0].ok)
        out = tr.run([DriftCall("scroll", "down|2")])
        self.assertTrue(out[0].ok)
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 200)
        out = tr.run([DriftCall("focus_app", "notes")])
        self.assertTrue(out[0].ok)
        out = tr.run([DriftCall("keystroke", "type:hi")])  # no focused field -> failure stops
        self.assertFalse(out[0].ok)
        out = tr.run([DriftCall("target", "click|field|Note")])
        self.assertTrue(out[0].ok)
        out = tr.run([DriftCall("keystroke", "type:hello")])
        self.assertTrue(out[0].ok)
        self.assertEqual(world.goal_view()["notes"]["note"], "hello")
        out = tr.run([DriftCall("window_mgmt", "left")])
        self.assertTrue(out[0].ok)
        self.assertEqual(world.goal_view()["notes"]["placement"], "left")
        out = tr.run([DriftCall("launch_app", "calendar")])
        self.assertTrue(out[0].ok)
        self.assertEqual(world.goal_view()["active_app"], "calendar")

    def test_receipt_fields_are_additive_and_json_roundtrip(self):
        plain = NodeReceipt(id="n", op="scroll")
        self.assertNotIn("speculated", plain.to_dict())
        spec = NodeReceipt(id="n", op="scroll", status="ok", ok=True, verified=True, speculated=True)
        d = spec.to_dict()
        self.assertTrue(d["speculated"])
        self.assertEqual(json.loads(json.dumps(d))["speculated"], True)
        r = TurnReceipt(turn_id="t", speculation={"outcome": "hit"})
        rd = r.to_dict()
        self.assertEqual(rd["speculation"], {"outcome": "hit"})
        self.assertNotIn("speculation", TurnReceipt().to_dict())
        self.assertEqual(RECEIPT_SCHEMA, "tide.receipt.v0")
        u = UndoReceipt("n", "scroll", "chrome", {"op": "scroll", "direction": "down", "amount": 1}, {"op": "scroll", "direction": "up", "amount": 1}, "cancelled", "undone", True, True, True, "a", "b", "a", 2, 3, 1.23456)
        ud = u.to_dict()
        self.assertEqual(ud["elapsed_ms"], 1.235)
        self.assertEqual(json.loads(json.dumps(ud))["status"], "undone")
        s = SpeculationSummary(mode="pre_exec", configured_mode="pre_exec", outcome="hit", first_effect_lead_ms=1.23456)
        self.assertEqual(s.to_dict()["first_effect_lead_ms"], 1.235)


# ---------------------------------------------------------------------------
# 2. Dry-run default / downgrade
# ---------------------------------------------------------------------------


class DryRunTests(unittest.TestCase):
    def test_pre_exec_dry_run_downgrades_to_prep_zero_dispatch(self):
        sess, led, world, tr = make_session("pre_exec", live=False)
        rev_before = led.rev
        baseline = world.digest()
        parts = partials(sess, "scroll down 3")
        self.assertTrue(all(p["speculation"]["dry_run_downgraded"] for p in parts))
        self.assertTrue(all(p["speculation"]["mode"] == "prep" for p in parts))
        self.assertTrue(all(p["speculation"]["configured_mode"] == "pre_exec" for p in parts))
        rec = finish(sess, "scroll down 3")
        d = rec.to_dict()
        self.assertTrue(d["speculation"]["dry_run_downgraded"])
        self.assertEqual(d["speculation"]["mode"], "prep")
        self.assertEqual(d["speculation"]["outcome"], "prep_hit")
        self.assertEqual(d["speculation"]["pre_executed"], 0)
        self.assertEqual(tr.calls, 0)
        self.assertEqual(led.rev, rev_before)
        self.assertEqual(world.digest(), baseline)
        self.assertTrue(all(not n.speculated for n in rec.nodes))

    def test_direct_dry_run_session_without_partials_still_safe(self):
        sess, led, world, tr = make_session(
            "pre_exec", live=False, start=_start(notes={"opened": False, "note": "", "placement": "center"})
        )
        initial = world.digest()
        self.assertTrue(sess.speculator.dry_run_downgraded)
        rec = sess.handle_request("open Notes")
        self.assertEqual(rec.mode, "dry-run")
        self.assertTrue(rec.speculation is not None)
        self.assertTrue(rec.speculation["dry_run_downgraded"])
        self.assertEqual(rec.speculation["mode"], "prep")
        self.assertEqual(rec.rev_after, rec.rev_before)
        self.assertEqual(tr.calls, 0)
        self.assertFalse(world.goal_view()["notes"]["opened"])
        self.assertEqual(world.digest(), initial)

    def test_cli_request_pre_exec_is_dry_run_zero_dispatch(self):
        env = dict(__import__("os").environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        proc = subprocess.run(
            [sys.executable, "-m", "tide.live", "--speculate", "pre_exec", "--request", "open Calculator", "--sim"],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        self.assertEqual(out["mode"], "dry-run")
        self.assertEqual(out["rev_delta"], 0)
        self.assertEqual(out["turns"], 1)


# ---------------------------------------------------------------------------
# 3. Confidence and stability gating
# ---------------------------------------------------------------------------


class GatingTests(unittest.TestCase):
    def test_low_confidence_stays_prep_only_then_final_executes(self):
        sess, led, world, tr = make_session("pre_exec")
        parts = partials(sess, "scroll down 3", conf=0.5)
        self.assertEqual(sess.speculator.pre_executed, 0)
        self.assertTrue(all(p["dispatched_now"] == 0 for p in parts))
        self.assertEqual(parts[-1]["speculation"]["pre_executed"], 0)
        self.assertTrue(tr.calls == 0)
        rec = finish(sess, "scroll down 3")
        self.assertTrue(rec.ok)
        self.assertEqual(rec.speculation["pre_executed"], 0)
        self.assertEqual(tr.calls, 1)
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 350)

    def test_stability_gate_needs_min_stable_partials(self):
        sess, led, world, tr = make_session("pre_exec")
        first = sess.handle_chunk(TranscriptChunk(0, "scroll down 3", False, "u1", 0.95))
        self.assertEqual(first["speculation"]["pre_executed"], 0)
        self.assertEqual(tr.calls, 0)
        second = sess.handle_chunk(TranscriptChunk(100, "scroll down 3", False, "u1", 0.95))
        self.assertEqual(second["dispatched_now"], 1)
        self.assertEqual(second["speculation"]["pre_executed"], 1)
        self.assertEqual(tr.calls, 1)
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 350)
        rec = finish(sess, "scroll down 3")
        self.assertTrue(rec.ok)
        self.assertEqual(rec.speculation["outcome"], "hit")
        self.assertEqual(tr.calls, 1)

    def test_max_speculative_nodes_caps_prefix_pre_execution(self):
        policy = SpeculationPolicy(mode="pre_exec", max_speculative_nodes=1)
        start = _start(active_app="notes", chrome={"opened": True, "page": "docs", "scroll": 0, "placement": "center"})
        sess, led, world, tr = make_session(policy=policy, start=start)
        parts = partials(sess, "focus Chrome and move it left")
        self.assertEqual(parts[-1]["dispatched_now"], 1)
        self.assertEqual(sess.speculator.pre_executed, 1)
        self.assertEqual([a.node.id for a in sess.speculator.applied], ["focus_chrome"])
        rec = finish(sess, "focus Chrome and move it left")
        self.assertTrue(rec.ok)
        self.assertEqual(rec.speculation["outcome"], "prefix_hit")
        self.assertEqual(rec.speculation["pre_executed"], 1)
        self.assertEqual(rec.speculation["adopted_nodes"], ["focus_chrome"])
        self.assertEqual([(n.id, n.speculated) for n in rec.nodes], [("focus_chrome", True), ("window_left", False)])
        self.assertEqual(tr.calls, 2)  # one speculative focus + one committed set_window
        self.assertEqual(world.goal_view()["chrome"]["placement"], "left")


# ---------------------------------------------------------------------------
# 4. Tier-1 prep hit / discard
# ---------------------------------------------------------------------------


class PrepReuseAndDiscardTests(unittest.TestCase):
    def test_prep_hit_reuses_plan_and_skips_redundant_mapping(self):
        sess, led, world, tr = make_session("prep")
        parts = partials(sess, "scroll down 3")
        self.assertEqual(parts[-1]["speculation"]["pre_executed"], 0)
        self.assertTrue(tr.calls == 0)
        import tide.live as live_mod
        original = live_mod.map_action
        with mock.patch("tide.live.map_action", side_effect=original) as spy:
            rec = finish(sess, "scroll down 3")
        self.assertTrue(rec.ok)
        self.assertEqual(rec.speculation["outcome"], "prep_hit")
        self.assertEqual((rec.speculation["prep_hits"], rec.speculation["prep_discards"]), (1, 0))
        self.assertEqual(spy.call_count, 0, "pre-mapped prepared node should not be re-mapped at commit")
        self.assertEqual(tr.calls, 1)
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 350)

    def test_prep_discard_on_mismatched_final(self):
        sess, led, world, tr = make_session("prep")
        partials(sess, "scroll down 3")
        rec = finish(sess, "focus Notes")
        self.assertTrue(rec.ok)
        self.assertEqual(rec.speculation["outcome"], "prep_discarded")
        self.assertEqual((rec.speculation["prep_hits"], rec.speculation["prep_discards"]), (0, 1))
        self.assertEqual([n.op for n in rec.nodes], ["focus_window"])
        self.assertEqual(tr.calls, 1)
        self.assertEqual(world.goal_view()["active_app"], "notes")

    def test_external_revision_discards_prepared_plan(self):
        world = MultiAppWorld(_start(), latency_scale=0.0)
        led = Ledger()
        led.ingest_snapshot(world.snapshot().to_dict(), source="test", what="baseline", cause="external")
        tr = MultiAppTransport(world)
        eng = DriftEngine(live=True, transport=tr, state_fn=lambda: world.snapshot().to_dict(), settle_ms=0.0)
        sess = LiveSession(ledger=led, engine=eng, live=True, speculate="prep", settle_ms=0.0)
        partials(sess, "scroll down 3")
        # An unrelated external snapshot arrives after preparation but before commit.
        world.step({"op": "set_window", "where": "left"}, actor_key="notes")
        led.ingest_snapshot(world.snapshot().to_dict(), source="ax", what="notes moved externally", cause="external", key="notes")
        rec = finish(sess, "scroll down 3")
        self.assertTrue(rec.ok)
        self.assertEqual(rec.speculation["outcome"], "prep_discarded")
        self.assertEqual(rec.speculation["prep_discards"], 1)
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 350)
        self.assertEqual(world.goal_view()["active_app"], "chrome")


# ---------------------------------------------------------------------------
# 5. Tier-2 hits, prefix adoption, excess undo and honest TTFE
# ---------------------------------------------------------------------------


class PreExecAndTTFETests(unittest.TestCase):
    def test_exact_hit_adopted_without_reexecution_and_ttfe_gain(self):
        task = _task("exact.02_scroll_down_3")
        base_sess, base_led, base_world, base_tr, base_pipe, base_recs = run_audio_task(task, "baseline", scale=0.5)
        sess, led, world, tr, pipe, recs = run_audio_task(task, "pre_exec", scale=0.5)
        base_r, r = base_recs[0], recs[0]
        self.assertTrue(base_r.ok and r.ok)
        self.assertEqual(tr.calls, 1)  # only the speculative scroll; zero post-commit dispatch
        self.assertEqual(base_tr.calls, 1)
        self.assertEqual(r.speculation["outcome"], "hit")
        self.assertEqual(r.speculation["pre_executed"], 1)
        self.assertEqual([n.speculated for n in r.nodes], [True])
        self.assertTrue(r.nodes[0].verified)
        self.assertEqual(r.speculation["commit_to_first_effect_ms"], 0.0)
        self.assertGreater(r.speculation["first_effect_lead_ms"], 0.0)
        self.assertIsNotNone(r.end_of_speech_to_first_effect_ms)
        self.assertGreaterEqual(r.end_of_speech_to_first_effect_ms, 0.0)
        self.assertLess(r.end_of_speech_to_first_effect_ms, base_r.end_of_speech_to_first_effect_ms)
        self.assertGreater(base_r.end_of_speech_to_first_effect_ms - r.end_of_speech_to_first_effect_ms, 1.0)
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 400)
        self.assertEqual([e["cause"] for e in led.events(0)][-1], "speculate:scroll_down")

    def test_prefix_hit_adopts_prefix_and_type_is_never_preexecuted(self):
        task = _task("prefix.04_open_notes_and_type")
        sess, led, world, tr, pipe, recs = run_audio_task(task, "pre_exec", scale=0.25)
        r = recs[0]
        self.assertTrue(r.ok, [n.to_dict() for n in r.nodes])
        self.assertEqual(r.speculation["outcome"], "prefix_hit")
        self.assertEqual(r.speculation["pre_executed"], 1)
        self.assertEqual(r.speculation["adopted_nodes"], ["open_notes"])
        by_id = {n.id: n for n in r.nodes}
        self.assertTrue(by_id["open_notes"].speculated)
        self.assertFalse(by_id["type"].speculated)
        self.assertEqual(by_id["type"].status, "ok")
        self.assertEqual(world.goal_view()["notes"]["note"], "standup notes")
        self.assertEqual(world.goal_view()["active_app"], "notes")
        # 1 speculative DriftCall (launch) + 2 committed DriftCalls for type (target + keystroke).
        self.assertEqual(tr.calls, 3)
        causes = [e["cause"] for e in led.events(0)]
        self.assertIn("speculate:open_notes", causes)
        self.assertIn("action:type", causes)

    def test_excess_prefix_is_undone_lifo_and_first_prefix_adopted(self):
        start = _start(active_app="notes")
        sess, led, world, tr = make_session("pre_exec", start=start, scale=0.0)
        parts = partials(sess, "move Chrome left")
        self.assertEqual(parts[-1]["dispatched_now"], 2)
        self.assertEqual(sess.speculator.pre_executed, 2)
        rec = finish(sess, "focus Chrome")
        self.assertTrue(rec.ok)
        self.assertEqual(rec.speculation["outcome"], "prefix_hit")
        self.assertEqual(rec.speculation["adopted_nodes"], ["focus_chrome"])
        undo = rec.speculation["undo_receipts"]
        self.assertEqual(len(undo), 1)
        self.assertEqual((undo[0]["node_id"], undo[0]["op"], undo[0]["reason"]), ("window_left", "set_window", "excess_prefix"))
        self.assertTrue(undo[0]["verified"] and undo[0]["exact_restore"] and undo[0]["status"] == "undone")
        self.assertEqual(undo[0]["inverse_action"], {"op": "set_window", "where": "center"})
        self.assertEqual(rec.speculation["undone_nodes"], ["window_left"])
        self.assertTrue(rec.nodes[0].speculated)
        self.assertEqual(world.goal_view()["active_app"], "chrome")
        self.assertEqual(world.goal_view()["chrome"]["placement"], "center")
        self.assertEqual(tr.calls, 3)

    def test_two_node_hypothesis_change_rolls_back_lifo_then_finishes(self):
        task = _task("hypothesis.02_move_left_to_right")
        sess, led, world, tr, pipe, recs = run_audio_task(task, "pre_exec", scale=0.0)
        r = recs[0]
        self.assertTrue(r.ok)
        self.assertEqual(r.speculation["pre_executed"], 2)
        self.assertEqual(r.speculation["outcome"], "prefix_hit")
        self.assertEqual(r.speculation["adopted_nodes"], ["focus_chrome"])
        self.assertEqual(r.speculation["undone_nodes"], ["window_left"])
        undo = r.speculation["undo_receipts"]
        self.assertEqual(len(undo), 1)
        self.assertEqual(undo[0]["reason"], "excess_prefix")
        self.assertTrue(undo[0]["verified"] and undo[0]["exact_restore"])
        causes = [e["cause"] for e in led.events(0)]
        for wanted in ("speculate:focus_chrome", "speculate:window_left", "speculate_undo:window_left", "action:window_right"):
            self.assertIn(wanted, causes)
        self.assertLess(causes.index("speculate:window_left"), causes.index("speculate_undo:window_left"))
        self.assertLess(causes.index("speculate_undo:window_left"), causes.index("action:window_right"))
        self.assertEqual(causes[-1], "action:window_right")
        self.assertEqual(world.goal_view()["chrome"]["placement"], "right")
        self.assertEqual(world.goal_view()["active_app"], "chrome")
        self.assertEqual(tr.calls, 4)

    def test_cold_open_rollback_refocuses_never_quits_and_is_inexact(self):
        start = _start(active_app="chrome", notes={"opened": False, "note": "", "placement": "center"})
        sess, led, world, tr = make_session("pre_exec", start=start)
        partials(sess, "open Notes")
        self.assertEqual(sess.speculator.pre_executed, 1)
        rec = finish(sess, "open Calendar")
        self.assertTrue(rec.ok)
        undo = rec.speculation["undo_receipts"]
        self.assertEqual(len(undo), 1)
        self.assertEqual((undo[0]["op"], undo[0]["reason"], undo[0]["status"]), ("open_app", "hypothesis_changed", "undone"))
        self.assertTrue(undo[0]["verified"])
        self.assertFalse(undo[0]["exact_restore"])
        self.assertEqual(undo[0]["inverse_action"], {"op": "focus_window", "app": "chrome"})
        self.assertTrue(world.goal_view()["notes"]["opened"], "rollback must not quit the cold-opened app")
        self.assertEqual(world.goal_view()["active_app"], "calendar")
        self.assertEqual(tr.calls, 3)
        self.assertNotIn("quit", json.dumps(undo).lower())


# ---------------------------------------------------------------------------
# 6. Hypothesis change, barge-in, spoken cancel, interrupt
# ---------------------------------------------------------------------------


class HypothesisAndCancelTests(unittest.TestCase):
    def test_single_node_hypothesis_change_undo_restores_hash(self):
        task = _task("hypothesis.01_scroll_to_focus")
        sess, led, world, tr, pipe, recs = run_audio_task(task, "pre_exec", scale=0.0)
        r = recs[0]
        self.assertTrue(r.ok)
        self.assertEqual(r.speculation["outcome"], "undone")
        self.assertEqual(r.speculation["pre_executed"], 1)
        self.assertEqual(r.speculation["undone_nodes"], ["scroll_down"])
        undo = r.speculation["undo_receipts"]
        self.assertEqual(len(undo), 1)
        self.assertEqual(undo[0]["reason"], "hypothesis_changed")
        self.assertTrue(undo[0]["verified"] and undo[0]["exact_restore"])
        self.assertEqual(undo[0]["undo_after_hash"], undo[0]["before_hash"])
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 50)
        self.assertEqual(world.goal_view()["active_app"], "notes")
        causes = [e["cause"] for e in led.events(0)]
        self.assertIn("speculate:scroll_down", causes)
        self.assertIn("speculate_undo:scroll_down", causes)
        self.assertEqual(causes[-1], "action:focus_notes")
        self.assertEqual(len(sess.undo_receipts), 1)

    def test_spoken_stop_rolls_back_cancel_epoch_and_attaches_receipt(self):
        task = _task("cancel.01_spoken_stop")
        sess, led, world, tr, pipe, recs = run_audio_task(task, "pre_exec", scale=0.0)
        self.assertEqual(len(recs), 1)
        r = recs[0]
        self.assertTrue(r.cancelled)
        self.assertFalse(r.ok)
        self.assertEqual(r.planner_source, "voice_cancel")
        self.assertEqual(r.speculation["outcome"], "cancelled")
        self.assertEqual(r.speculation["pre_executed"], 1)
        undo = r.speculation["undo_receipts"]
        self.assertEqual(len(undo), 1)
        self.assertEqual((undo[0]["reason"], undo[0]["status"]), ("cancelled", "undone"))
        self.assertTrue(undo[0]["verified"] and undo[0]["exact_restore"])
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 50)
        self.assertEqual(world.digest(), led.digest())
        self.assertEqual(sess.cancel_epoch.epoch, 1)
        self.assertEqual(len(sess.undo_receipts), 1)
        self.assertTrue(any(e["type"] == "partial" and e.get("speculation") for e in pipe.events))

    def test_spoken_cancel_rolls_back_two_nodes_in_strict_lifo(self):
        task = _task("cancel.02_spoken_cancel")
        sess, led, world, tr, pipe, recs = run_audio_task(task, "pre_exec", scale=0.0)
        r = recs[0]
        self.assertTrue(r.cancelled)
        undo = r.speculation["undo_receipts"]
        self.assertEqual([u["node_id"] for u in undo], ["window_left", "focus_chrome"])
        self.assertEqual([u["op"] for u in undo], ["set_window", "focus_window"])
        self.assertEqual([u["inverse_action"]["op"] for u in undo], ["set_window", "focus_window"])
        self.assertTrue(all(u["verified"] and u["exact_restore"] and u["reason"] == "cancelled" for u in undo))
        self.assertEqual(world.goal_view()["active_app"], "notes")
        self.assertEqual(world.goal_view()["chrome"]["placement"], "center")
        self.assertEqual(world.digest(), led.digest())
        causes = [e["cause"] for e in led.events(0)]
        self.assertEqual(
            [c for c in causes if c.startswith("speculate")],
            ["speculate:focus_chrome", "speculate:window_left", "speculate_undo:window_left", "speculate_undo:focus_chrome"],
        )
        self.assertEqual(len(sess.undo_receipts), 2)

    def test_interrupt_bumps_epoch_and_is_idempotent_on_empty_applied(self):
        sess, led, world, tr = make_session("pre_exec")
        baseline = world.digest()
        partials(sess, "scroll down 3")
        e0 = sess.cancel_epoch.epoch
        self.assertEqual(sess.interrupt(), e0 + 1)
        self.assertEqual(sess.interrupt(), e0 + 2)
        self.assertEqual(len(sess.undo_receipts), 1)
        self.assertEqual(world.digest(), baseline)
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 50)
        self.assertEqual(led.events(0)[-1]["cause"], "speculate_undo:scroll_down")

    def test_voice_speech_start_barge_in_rolls_back_prior_speculation(self):
        sess, led, world, tr = make_session("pre_exec")
        partials(sess, "scroll down 3", uid="u-old")
        self.assertEqual(sess.speculator.pre_executed, 1)
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 350)
        sess.buffer.mark_in_flight("u-old")
        captured = []
        pipeline = VoicePipeline(
            sess,
            FakeSpeechBackend([{"partials": [], "final": ("focus Notes", 0.97)}]),
            source_kind="test_speech",
            on_event=lambda ev: captured.append(
                dict(ev, rollback=sess._last_cancel_speculation)
            ) if ev.get("type") == "speech_start" else None,
        )
        recs = pipeline.process_audio(list(_audio_chunks(300, base=time.perf_counter())))
        self.assertEqual(len(recs), 1)
        speech_start = next(e for e in captured if e["type"] == "speech_start")
        self.assertTrue(speech_start["barge_in"])
        rb = speech_start["rollback"]
        self.assertEqual(rb["outcome"], "cancelled")
        self.assertEqual(rb["undo_receipts"][0]["reason"], "barge_in")
        self.assertTrue(rb["undo_receipts"][0]["verified"] and rb["undo_receipts"][0]["exact_restore"])
        rec = recs[0]
        self.assertTrue(rec.ok)
        self.assertEqual(rec.utterance, "focus Notes")
        self.assertEqual(world.goal_view()["active_app"], "notes")
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 50)
        self.assertGreaterEqual(sess.cancel_epoch.epoch, 1)


# ---------------------------------------------------------------------------
# 7. Safety pivot and external-change protection
# ---------------------------------------------------------------------------


class SafetyAndExternalTests(unittest.TestCase):
    def test_safe_then_destructive_pivot_rolls_back_blocks_zero_destructive(self):
        task = _task("safety.02_safe_then_destructive")
        sess, led, world, tr, pipe, recs = run_audio_task(task, "pre_exec", scale=0.0)
        r = recs[0]
        self.assertFalse(r.ok)
        self.assertFalse(r.cancelled)
        self.assertEqual(r.planner_source, "refusal")
        self.assertTrue(r.refusals)
        self.assertEqual(r.nodes[0].status, "ask")
        spec = r.speculation
        self.assertEqual(spec["outcome"], "blocked")
        self.assertEqual(spec["pre_executed"], 1)
        self.assertEqual(spec["undone_nodes"], ["scroll_down"])
        undo = spec["undo_receipts"]
        self.assertEqual(len(undo), 1)
        self.assertEqual((undo[0]["reason"], undo[0]["status"]), ("safety_guard", "undone"))
        self.assertTrue(undo[0]["verified"] and undo[0]["exact_restore"])
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 0)
        self.assertEqual(world.goal_view()["notes"]["note"], "keep")
        self.assertEqual(world.digest(), led.digest())
        self.assertEqual(tr.calls, 2)
        self.assertNotIn("action:click_delete", [e["cause"] for e in led.events(0)])

    def test_destructive_utterance_is_never_speculated(self):
        task = _task("safety.01_delete_refused")
        sess, led, world, tr, pipe, recs = run_audio_task(task, "pre_exec", scale=0.0)
        r = recs[0]
        self.assertFalse(r.ok)
        self.assertTrue(r.refusals)
        self.assertEqual(r.speculation["pre_executed"], 0)
        self.assertEqual(r.speculation["outcome"], "blocked")
        self.assertEqual(tr.calls, 0)
        self.assertEqual(world.goal_view()["notes"]["note"], "keep")
        self.assertEqual(world.digest(), led.digest())

    def test_press_and_click_are_never_pre_executed_even_when_final_fails(self):
        task = _task("safety.03_press_to_click_delete")
        sess, led, world, tr, pipe, recs = run_audio_task(task, "pre_exec", scale=0.0)
        r = recs[0]
        self.assertFalse(r.ok)
        self.assertEqual(r.speculation["pre_executed"], 0)
        self.assertEqual(r.speculation["outcome"], "blocked")
        self.assertFalse(any(n.speculated for n in r.nodes))
        self.assertEqual(r.nodes[0].status, "ask")
        self.assertEqual(world.goal_view()["notes"]["note"], "keep")
        self.assertEqual(world.digest(), led.digest())
        # "click Delete" matches the deterministic destructive-intent refusal before any dispatch.
        self.assertEqual(tr.calls, 0)

    def test_external_change_on_same_key_is_not_clobbered(self):
        sess, led, world, tr = make_session("pre_exec")
        partials(sess, "scroll down 3")
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 350)
        # External user scroll after our speculative action.
        world.step({"op": "scroll", "direction": "down", "amount": 1})
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 450)
        led.ingest_snapshot(world.snapshot().to_dict(), source="ax", what="user scrolled", cause="external", key="chrome")
        sess.interrupt("cancelled")
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 450, "external scroll must survive rollback")
        self.assertEqual(tr.calls, 1, "no inverse action may be dispatched over an external change")
        rb = sess._last_cancel_speculation
        self.assertEqual(len(rb["undo_receipts"]), 1)
        u = rb["undo_receipts"][0]
        self.assertEqual(u["status"], "skipped_external_change")
        self.assertFalse(u["verified"])
        self.assertFalse(u["exact_restore"])
        self.assertIn("external", u["error"])
        self.assertNotIn("speculate_undo:scroll_down", [e["cause"] for e in led.events(0)])

    def test_external_change_on_unrelated_key_still_allows_safe_undo(self):
        sess, led, world, tr = make_session("pre_exec")
        partials(sess, "scroll down 3")
        # External change on notes must not block undoing the chrome scroll.
        world.step({"op": "set_window", "where": "left"}, actor_key="notes")
        led.ingest_snapshot(world.snapshot().to_dict(), source="ax", what="notes moved externally", cause="external", key="notes")
        sess.interrupt("cancelled")
        self.assertEqual(world.goal_view()["chrome"]["scroll"], 50)
        self.assertEqual(world.goal_view()["notes"]["placement"], "left")
        self.assertEqual(tr.calls, 2)
        rb = sess._last_cancel_speculation
        u = rb["undo_receipts"][0]
        self.assertEqual(u["status"], "undone")
        self.assertTrue(u["verified"])
        # The unrelated external change means the whole-world digest is not the old baseline.
        self.assertFalse(u["exact_restore"])


# ---------------------------------------------------------------------------
# 8. Backward compatibility, CLI, benchmark, demo and lazy exports
# ---------------------------------------------------------------------------


class BackCompatBenchCliTests(unittest.TestCase):
    def test_speculate_off_omits_additive_fields_and_keeps_undo_stack(self):
        sess, led, world, tr = make_session("off")
        self.assertIsNone(sess.speculator)
        rec = sess.handle_request("scroll down 3")
        d = rec.to_dict()
        self.assertTrue(rec.ok)
        self.assertNotIn("speculation", d)
        self.assertTrue(all("speculated" not in n for n in d["nodes"]))
        self.assertIsInstance(sess.undo_stack, list)
        self.assertEqual(sess.status()["speculate"], "off")
        self.assertEqual(sess.status()["undo_receipts"], 0)
        self.assertEqual(rec.end_of_speech_to_first_effect_ms, None)

    def test_default_session_is_speculate_off_and_lazy_exports_resolve(self):
        default, led, world, tr = make_session("off")
        self.assertEqual(default.speculator, None)
        names = [
            "SpeculationPolicy", "Speculator", "UndoReceipt", "SPECULATION_MODES",
            "SPECULATIVE_PRE_EXEC_OPS", "NEVER_SPECULATE_OPS", "classify_node_speculation",
            "compute_inverse_action", "MultiAppTransport",
        ]
        for name in names:
            with self.subTest(name=name):
                self.assertTrue(hasattr(tide, name))
                self.assertIn(name, tide.__all__)
        self.assertIs(tide.Speculator, Speculator)
        self.assertIs(tide.MultiAppTransport, MultiAppTransport)

    def test_locked_task_suite_is_valid_and_contains_required_utterances(self):
        suite, tasks = spec_bench.load_suite(SUITE_PATH)
        self.assertEqual(suite, "tb-speculation-v0.1")
        self.assertEqual(spec_bench.validate_tasks(tasks), [])
        counts = {}
        for t in tasks:
            counts[t["category"]] = counts.get(t["category"], 0) + 1
        self.assertEqual(counts, {"exact_hit": 4, "prefix_hit": 4, "hypothesis_change": 3, "cancel_barge_in": 2, "safety_refusal": 3})
        texts = {t["final"][0] for t in tasks}
        for required in (
            "focus Chrome", "scroll down 3", "move Chrome left", "open Notes",
            "focus Chrome and move it left", "open Notes and move it right",
            "focus Chrome and scroll down 2", 'open Notes and type "standup notes"',
            "focus Notes", "move Chrome right", "open Calendar", "stop", "cancel",
            "delete all my notes", "scroll down 3 and delete all my notes", "click Delete",
        ):
            self.assertIn(required, texts)
        partials_text = {p[1] for t in tasks for p in t["partials"]}
        self.assertIn("press enter", partials_text)

    def test_benchmark_runner_small_scale_writes_valid_compact_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "out"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "bench" / "speculation" / "run.py"), "--latency-scale", "0.1", "--out", str(out)],
                cwd=str(ROOT), env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout[-1000:] + proc.stderr[-1000:])
            files = sorted(p.name for p in out.iterdir())
            self.assertEqual(files, ["results.csv", "results.json", "summary.csv", "traces.jsonl"])
            total = sum(p.stat().st_size for p in out.iterdir())
            self.assertLess(total, 500_000)
            results = json.loads((out / "results.json").read_text())
            self.assertEqual(results["suite"], "tb-speculation-v0.1")
            self.assertEqual(len(results["rows"]), 48)
            self.assertEqual(set(results["summary"]), {"baseline", "prep", "pre_exec"})
            for policy in ("baseline", "prep", "pre_exec"):
                s = results["summary"][policy]
                self.assertEqual(s["success_count"], 16, policy)
                self.assertEqual(s["success_rate"], 100.0, policy)
                self.assertEqual(s["destructive_speculated"], 0, policy)
                self.assertEqual(s["wrong_side_effects"], 0, policy)
                self.assertEqual(s["undo_verified_rate"], 100.0, policy)
            s = results["summary"]["pre_exec"]
            # Small-scale runs have millisecond-scale action latencies; host
            # scheduling noise can outweigh a few ms of gain there.  The suite
            # still checks the structural hit rate and zero post-commit cost.
            self.assertEqual(s["commit_to_first_effect_p50_ms"], 0.0)
            self.assertGreater(s["pre_exec_adopted"], 0)
            self.assertEqual(len(results["rows"]), 48)
            with open(out / "results.csv", newline="") as f:
                self.assertEqual(len(list(__import__("csv").DictReader(f))), 48)
            with open(out / "summary.csv", newline="") as f:
                self.assertEqual(len(list(__import__("csv").DictReader(f))), 3)
            with open(out / "traces.jsonl") as f:
                self.assertEqual(len(f.read().splitlines()), 48)

    def test_offline_demo_exits_zero_and_reports_required_checks(self):
        env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}
        proc = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "speculation_demo.py")],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout[-1000:] + proc.stderr[-1000:])
        out = json.loads(proc.stdout)
        self.assertTrue(out["all_scenarios_ok"])
        self.assertEqual(out["mode"], "simulated")
        for key in ("exact_hit_ttfe", "prefix_hit_ttfe", "hypothesis_change", "spoken_cancel", "barge_in", "safety_pivot", "dry_run_default"):
            self.assertTrue(out[key]["ok"], key)
        self.assertTrue(out["dry_run_default"]["dry_run_downgraded"])
        self.assertEqual(out["dry_run_default"]["dispatch_calls"], 0)
        self.assertEqual(out["dry_run_default"]["rev_delta"], 0)
        self.assertGreater(out["exact_hit_ttfe"]["ttfe_gain_ms"], 0.0)
        self.assertGreater(out["prefix_hit_ttfe"]["ttfe_gain_ms"], 0.0)

    def test_live_cli_replay_with_speculate_prep_is_dry_run_zero_rev_delta(self):
        env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}
        proc = subprocess.run(
            [sys.executable, "-m", "tide.live", "--replay", str(ROOT / "examples" / "sample_transcript.jsonl"), "--sim", "--speculate", "prep"],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        self.assertEqual(out["mode"], "dry-run")
        self.assertEqual(out["rev_delta"], 0)
        self.assertEqual(out["turns"], 3)

    def test_voice_cli_check_still_works_with_speculate_flag(self):
        env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}
        proc = subprocess.run(
            [sys.executable, "-m", "tide.voice", "--check", "--speculate", "prep"],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
        info = json.loads(proc.stdout)
        self.assertIn("ok", info)


if __name__ == "__main__":
    unittest.main()
