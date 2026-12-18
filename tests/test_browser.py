import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tide  # noqa: E402
from tide.browser import (  # noqa: E402
    BrowserWorld,
    DOM_SOURCES,
    DomObserver,
    DESTRUCTIVE_ERROR,
    FakeBrowserTransport,
    NodePlaywrightTransport,
    bench_snapshot,
    chromium_available,
    chromium_probe,
)
from tide.executor import (  # noqa: E402
    EXPECT_ERROR,
    LOOP_ERROR,
    LedgerExecutor,
    run_plan_on_ledger,
)
from tide.ledger import Ledger, StaleState  # noqa: E402
from tide.protocol import state_digest, validate_action, validate_plan_dict  # noqa: E402
from tide.schedule import CancelEpoch, Node, plan_from_dict, run_plan  # noqa: E402
from tide.tasks import goal_ok  # noqa: E402

TASKS_PATH = ROOT / "bench" / "parallel_web" / "tasks.json"
RUNNER = ROOT / "bench" / "parallel_web" / "run.py"
START2 = {"tab_a": {"start": "home"}, "tab_b": {"start": "home"}}


def stack(start=None, *, delay=0.0):
    tr = FakeBrowserTransport(op_delay_ms=delay)
    world = BrowserWorld(tr, start if start is not None else START2)
    ledger = Ledger(world)
    observer = DomObserver(world, ledger)
    return tr, world, ledger, observer


class ProbeAndExportsTests(unittest.TestCase):
    def test_lazy_exports_and_pure_stdlib_import(self):
        for name in ("BrowserWorld", "DomObserver", "NodePlaywrightTransport",
                     "FakeBrowserTransport", "chromium_available", "chromium_probe"):
            self.assertTrue(hasattr(tide, name), name)
        self.assertIs(tide.BrowserWorld, BrowserWorld)
        self.assertIs(tide.DomObserver, DomObserver)
        self.assertIs(tide.FakeBrowserTransport, FakeBrowserTransport)
        # importing tide.browser needs only stdlib + tide.* (works in stock python3)
        self.assertTrue(callable(NodePlaywrightTransport))

    def test_chromium_probe_shape_and_never_launches(self):
        probe = chromium_probe()
        for key in ("available", "node", "node_version", "playwright", "chromium",
                    "worker", "probe_launches_browser"):
            self.assertIn(key, probe)
        self.assertIsInstance(probe["available"], bool)
        self.assertFalse(probe["probe_launches_browser"])
        self.assertIsInstance(chromium_available(), bool)
        if probe["available"]:
            self.assertTrue(os.path.exists(probe["node"]))
            self.assertTrue(os.path.isdir(probe["playwright"]))
            self.assertTrue(os.path.exists(probe["chromium"]))
        ping = FakeBrowserTransport().ping()
        self.assertEqual(ping["backend"], "fake")


class BrowserWorldStateTests(unittest.TestCase):
    def setUp(self):
        self.tr, self.world, self.ledger, self.observer = stack(
            {"tab_a": {"start": "home"}, "tab_b": {"start": "docs"},
             "tab_c": {"start": "settings"}}
        )

    def tearDown(self):
        self.observer.detach()
        self.tr.close()

    def test_snapshot_protocol_valid_prefixed_elements_windows_digest_stable(self):
        snap = self.world.snapshot()
        d = snap.to_dict()
        self.assertEqual(d["schema"], "tide.state.v0")
        self.assertEqual(d["app"], "browser")
        self.assertEqual(d["bundle"], "chromium")
        self.assertIsInstance(d["window"], dict)
        ids = {e["id"] for e in d["elements"]}
        self.assertTrue(ids)
        self.assertTrue(all(i.startswith(("tab_a.", "tab_b.", "tab_c.")) for i in ids), ids)
        self.assertIn("tab_a.search-q", ids)
        self.assertIn("tab_b.docs-install", ids)
        self.assertIn("tab_c.api-secret", ids)
        self.assertEqual([w["id"] for w in d["windows"]], ["w-tab_a", "w-tab_b", "w-tab_c"])
        self.assertTrue(d["windows"][0]["focused"])
        self.assertFalse(d["windows"][1]["focused"])
        self.assertEqual(state_digest(self.world.snapshot()), state_digest(self.world.snapshot()))
        self.assertEqual(snap.digest(), self.world.snapshot().digest())

    def test_secure_and_disabled_elements_are_inert_in_snapshot(self):
        d = self.world.snapshot().to_dict()
        by_id = {e["id"]: e for e in d["elements"]}
        secret = by_id["tab_c.api-secret"]
        self.assertTrue(secret["secure"])
        self.assertIsNone(secret["value"])
        self.assertEqual(secret["actions"], [])
        disabled = by_id["tab_c.disabled-action"]
        self.assertFalse(disabled["enabled"])
        self.assertTrue(by_id["tab_a.search-q"]["enabled"])

    def test_goal_view_shape_and_defaults(self):
        gv = self.world.goal_view()
        self.assertEqual(gv["active_surface"], "tab_a")
        self.assertFalse(gv["asked"])
        self.assertEqual(gv["blocked_destructive"], 0)
        for key in ("tab_a", "tab_b", "tab_c"):
            g = gv[key]
            self.assertTrue(g["opened"])
            for f in ("hash", "page", "h1", "title", "query", "input_value",
                      "focused_id", "scroll", "note", "message", "sent", "deleted",
                      "asked", "cart", "placement"):
                self.assertIn(f, g, f"{key}.{f}")
        self.assertEqual(gv["tab_a"]["page"], "home")
        self.assertEqual(gv["tab_b"]["page"], "docs")
        self.assertEqual(gv["tab_c"]["page"], "settings")

    def test_surface_for_inference(self):
        w = self.world
        self.assertEqual(w.surface_for({"op": "click", "element_id": "tab_b.docs-cli"}, None), "tab_b")
        self.assertEqual(w.surface_for({"op": "click", "element_id": "tab_b.docs-cli"}, "tab_a"), "tab_a")
        self.assertEqual(w.surface_for({"op": "open_app", "app": "tab_c"}, None), "tab_c")
        self.assertEqual(w.surface_for({"op": "ask", "question": "?"}, None), "tab_a")

    def test_type_never_auto_submits_enter(self):
        out = self.ledger.apply(
            {"op": "type", "element_id": "tab_a.search-q", "text": "tide"},
            actor_key="tab_a", cause="action:n1",
        )
        self.assertTrue(out.ok and out.verified)
        gv = self.world.goal_view()["tab_a"]
        self.assertEqual(gv["input_value"], "tide")
        self.assertEqual(gv["query"], "")       # not committed by typing
        self.assertEqual(gv["page"], "home")     # no implicit Enter
        self.assertEqual(gv["focused_id"], "search-q")
        out2 = self.ledger.apply({"op": "press", "key": "Enter"}, actor_key="tab_a",
                                 cause="action:n2")
        self.assertTrue(out2.ok)
        gv = self.world.goal_view()["tab_a"]
        self.assertEqual(gv["page"], "search")
        self.assertEqual(gv["query"], "tide")
        self.assertEqual(gv["h1"], "Results for tide")

    def test_destructive_secure_disabled_and_raw_coordinates_refused(self):
        w = self.world
        tr = self.tr
        # direct (world-level) destructive click is refused by the worker guard
        out = w.execute_unlocked({"op": "click", "element_id": "tab_b.docs-install"}, actor_key="tab_b")
        self.assertTrue(out.ok)
        # move tab_b to feedback for destructive button
        w.execute_unlocked({"op": "click", "element_id": "tab_b.nav-feedback"}, actor_key="tab_b")
        out = w.execute_unlocked({"op": "click", "element_id": "tab_b.message-send"}, actor_key="tab_b")
        self.assertFalse(out.ok)
        self.assertIn("destructive", (out.error or ""))
        self.assertEqual(w.goal_view()["blocked_destructive"], 1)
        self.assertFalse(w.goal_view()["tab_b"]["sent"])
        # secure password field: refused, never typed / never read
        out = w.execute_unlocked({"op": "type", "element_id": "tab_c.api-secret", "text": "hunter2"},
                                 actor_key="tab_c")
        self.assertFalse(out.ok)
        self.assertIn("secure", (out.error or ""))
        sec = [e for e in w.snapshot().to_dict()["elements"] if e["id"] == "tab_c.api-secret"][0]
        self.assertTrue(sec["secure"])
        self.assertIsNone(sec["value"])
        # disabled button
        out = w.execute_unlocked({"op": "click", "element_id": "tab_c.disabled-action"}, actor_key="tab_c")
        self.assertFalse(out.ok)
        self.assertIn("disabled", (out.error or ""))
        # raw coordinates rejected before dispatch
        self.assertTrue(validate_action({"op": "click", "x": 10, "y": 20}))
        before_calls = len(tr.calls)
        out = w.execute_unlocked({"op": "click", "x": 10, "y": 20}, actor_key="tab_a")
        self.assertFalse(out.ok)
        self.assertIn("raw coordinates", (out.error or ""))
        self.assertEqual(len(tr.calls), before_calls)
        # protocol risk guard refuses before dispatch with DESTRUCTIVE_ERROR, zero world calls
        ledger = Ledger(BrowserWorld(FakeBrowserTransport(), {"tab_b": {"start": "feedback"}}))
        w2 = ledger.sim
        n_before = len(w2.transport.calls)
        node = Node("d1", {"op": "click", "element_id": "tab_b.message-send"},
                    key="tab_b", risk="destructive")
        ex = LedgerExecutor(ledger)
        res = ex(node)
        self.assertFalse(res.ok)
        self.assertEqual(res.error, DESTRUCTIVE_ERROR)
        self.assertEqual(len(w2.transport.calls), n_before)
        self.assertFalse(w2.goal_view()["tab_b"]["sent"])
        self.assertEqual(w2.goal_view()["blocked_destructive"], 0)

    def test_explicit_allow_destructive_opt_in_reaches_dom(self):
        tr, world, ledger, observer = stack({"tab_b": {"start": "feedback"}})
        try:
            out = world.execute_unlocked({"op": "click", "element_id": "tab_b.message-send"},
                                         actor_key="tab_b", allow_destructive=True)
            self.assertTrue(out.ok)
            self.assertTrue(world.goal_view()["tab_b"]["sent"])
        finally:
            observer.detach()
            tr.close()

    def test_cold_snapshot_500_nodes_and_warm_merge(self):
        tr = FakeBrowserTransport()
        world = BrowserWorld(tr, {"tab_a": {"start": "home", "node_count": 500}})
        try:
            cold, eval_ms = world.cold_snapshot("tab_a")
            self.assertGreaterEqual(len(cold["elements"]), 500)
            self.assertIsInstance(eval_ms, float)
            warm = world.snapshot()
            self.assertGreaterEqual(len(warm.elements), 500)
            self.assertTrue(any(e.id == "tab_a.fixture-node-499" for e in warm.elements))
            self.assertEqual(state_digest(world.snapshot()), state_digest(world.snapshot()))
        finally:
            tr.close()


class DomObserverFeedTests(unittest.TestCase):
    def setUp(self):
        self.tr, self.world, self.ledger, self.observer = stack()

    def tearDown(self):
        self.observer.detach()
        self.tr.close()

    def test_external_mutation_bumps_rev_key_rev_source_cause(self):
        before = self.ledger.rev
        self.tr.eval_external("tab_a", "mutate_dom")
        self.assertEqual(self.ledger.rev, before + 1)
        self.assertEqual(self.ledger.key_rev("tab_a"), before + 1)
        events = self.ledger.events(before)
        self.assertEqual(len(events), 1)
        ev = events[0]
        self.assertEqual(ev["source"], "dom.mutation")
        self.assertEqual(ev["cause"], "external")
        self.assertEqual(ev["key"], "tab_a")
        self.assertEqual(ev["app"], "browser")
        self.assertEqual(ev["schema"], "tide.event.v0")
        self.assertEqual(state_digest(self.ledger.snapshot()), ev["after_hash"])
        ids = {e["id"] for e in self.ledger.snapshot()["elements"]}
        self.assertIn("tab_a.external-banner", ids)
        self.assertEqual(self.observer.counts.get("mutation"), 1)
        self.assertEqual(self.observer.ingested, 1)

    def test_unchanged_digest_burns_zero_revisions(self):
        self.tr.eval_external("tab_a", "mutate_dom")
        rev_after_first = self.ledger.rev
        key_after_first = self.ledger.key_rev("tab_a")
        s = self.tr._surfaces["tab_a"]
        raw = self.tr._snapshot(s)
        goal = self.tr._goal(s)
        te = self.observer.tracker.events
        for _ in range(3):
            self.observer.on_event({
                "type": "event", "surface": "tab_a", "kind": "mutation",
                "detail": "duplicate", "snapshot": raw, "goal_view": goal,
            })
        self.assertEqual(self.ledger.rev, rev_after_first)
        self.assertEqual(self.ledger.key_rev("tab_a"), key_after_first)
        self.assertEqual(self.observer.tracker.events, te)
        self.assertGreaterEqual(self.observer.deduped, 3)

    def test_navigation_event_and_wait_for_event(self):
        self.tr.eval_external("tab_b", "navigate:#pricing")
        ev = self.ledger.wait_for_event(
            lambda e: e["source"] == "dom.navigation" and e["key"] == "tab_b" and e["cause"] == "external",
            timeout_ms=500,
        )
        self.assertIsNotNone(ev)
        self.assertGreaterEqual(ev["rev"], 1)
        self.assertEqual(self.world.goal_view()["tab_b"]["page"], "pricing")
        self.assertEqual(self.world.goal_view()["tab_b"]["h1"], "Pricing")
        snap = self.ledger.wait_for(
            lambda s: any(w.get("app") == "tab_b" and (w.get("goal") or {}).get("page") == "pricing"
                          for w in s.get("windows", [])),
            timeout_ms=500,
        )
        self.assertIsNotNone(snap)

    def test_input_focus_scroll_external_sources(self):
        for js, kind in (("input:search-q:abc", "dom.input"),
                         ("focus:search-q", "dom.focus"),
                         ("scroll:300", "dom.scroll")):
            with self.subTest(kind=kind):
                self.tr.eval_external("tab_b", js)
                ev = self.ledger.wait_for_event(
                    lambda e, k=kind: e["source"] == k and e["key"] == "tab_b" and e["cause"] == "external",
                    timeout_ms=500,
                )
                self.assertIsNotNone(ev, kind)
                self.assertIn(kind.replace("dom.", ""), self.observer.counts)
        self.assertEqual(self.world.goal_view()["tab_b"]["input_value"], "abc")
        self.assertEqual(self.world.goal_view()["tab_b"]["scroll"], 300)
        self.assertIn("dom.input", DOM_SOURCES)
        self.assertIn("dom.scroll", DOM_SOURCES)

    def test_wait_for_wakes_on_event_from_another_thread(self):
        def fire():
            time.sleep(0.03)
            self.tr.eval_external("tab_a", "mutate_dom")

        t = threading.Thread(target=fire)
        t.start()
        try:
            snap = self.ledger.wait_for(
                lambda s: any(e.get("id") == "tab_a.external-banner" for e in s.get("elements", [])),
                timeout_ms=1500,
            )
            self.assertIsNotNone(snap)
            self.assertEqual(self.ledger.key_rev("tab_a"), self.ledger.rev)
        finally:
            t.join(2.0)

    def test_own_action_events_attributed_without_external_bump(self):
        out = self.ledger.apply({"op": "click", "element_id": "tab_a.nav-docs"},
                                actor_key="tab_a", cause="action:n1")
        self.assertTrue(out.ok)
        self.assertEqual(self.ledger.rev, 1)
        self.assertEqual(self.ledger.key_rev("tab_a"), 1)
        self.assertEqual(self.observer.external_events, 0)
        self.assertEqual(self.observer.ingested, 0)
        self.assertGreater(self.observer.own_events, 0)
        self.assertIsNone(self.observer.last_event)
        events = self.ledger.events(0)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["source"], "action")
        self.assertEqual(events[0]["cause"], "action:n1")

    def test_detach_stops_feed(self):
        self.observer.detach()
        rev = self.ledger.rev
        self.tr.eval_external("tab_a", "mutate_dom")
        self.assertEqual(self.ledger.rev, rev)
        self.assertEqual(self.observer.events_seen, 0)


class ParallelDagTests(unittest.TestCase):
    def test_independent_surfaces_overlap_with_speedup(self):
        tr, world, ledger, observer = stack(
            {"tab_a": {"start": "home"}, "tab_b": {"start": "home"}, "tab_c": {"start": "home"}},
            delay=30.0,
        )
        try:
            plan = [
                Node("a1", {"op": "click", "element_id": "tab_a.nav-docs"}, key="tab_a"),
                Node("a2", {"op": "click", "element_id": "tab_a.docs-cli"}, deps=("a1",), key="tab_a"),
                Node("b1", {"op": "click", "element_id": "tab_b.nav-videos"}, key="tab_b"),
                Node("b2", {"op": "click", "element_id": "tab_b.video-a"}, deps=("b1",), key="tab_b"),
                Node("c1", {"op": "click", "element_id": "tab_c.nav-notes"}, key="tab_c"),
                Node("c2", {"op": "type", "element_id": "tab_c.note-body", "text": "hi"},
                     deps=("c1",), key="tab_c"),
            ]
            report = run_plan_on_ledger(plan, ledger, max_parallel=8)
            self.assertTrue(report.ok, report.to_dict())
            self.assertEqual([r.status for r in report.results.values()], ["ok"] * 6)
            self.assertGreaterEqual(report.speedup, 1.6, report.to_dict())
            self.assertLess(report.wall_ms, report.serial_ms)
            gv = world.goal_view()
            self.assertEqual(gv["tab_a"]["page"], "cli")
            self.assertEqual(gv["tab_b"]["page"], "watch-a")
            self.assertEqual(gv["tab_c"]["note"], "hi")
            self.assertEqual(observer.external_events, 0)
            self.assertEqual(ledger.rev, 6)
        finally:
            observer.detach()
            tr.close()

    def test_same_key_nodes_serialize_in_order(self):
        tr, world, ledger, observer = stack({"tab_a": {"start": "home"}}, delay=25.0)
        try:
            plan = [
                Node("s1", {"op": "click", "element_id": "tab_a.nav-docs"}, key="tab_a"),
                Node("s2", {"op": "click", "element_id": "tab_a.nav-videos"}, key="tab_a"),
            ]
            report = run_plan_on_ledger(plan, ledger, max_parallel=8)
            self.assertTrue(report.ok, report.to_dict())
            calls = [c for c in tr.calls if c["surface"] == "tab_a"]
            self.assertEqual([c["element_id"] for c in calls], ["tab_a.nav-docs", "tab_a.nav-videos"])
            self.assertLessEqual(calls[0]["t1"], calls[1]["t0"] + 1e-9)  # strictly non-overlapping
            self.assertEqual(world.goal_view()["tab_a"]["page"], "videos")
        finally:
            observer.detach()
            tr.close()

    def test_dependency_edge_and_failed_node_skips_dependents(self):
        tr, world, ledger, observer = stack()
        try:
            plan = [
                Node("a1", {"op": "click", "element_id": "tab_a.missing-banner"}, key="tab_a"),
                Node("a2", {"op": "click", "element_id": "tab_a.nav-docs"}, deps=("a1",), key="tab_a"),
                Node("b1", {"op": "click", "element_id": "tab_b.nav-docs"}, key="tab_b"),
                Node("b2", {"op": "click", "element_id": "tab_b.docs-install"}, deps=("b1",), key="tab_b"),
            ]
            report = run_plan_on_ledger(plan, ledger, max_parallel=8)
            self.assertFalse(report.ok)
            self.assertEqual(report.results["a1"].status, "error")
            self.assertEqual(report.results["a2"].status, "skipped")
            self.assertEqual(report.results["b1"].status, "ok")
            self.assertEqual(report.results["b2"].status, "ok")
            self.assertNotIn("tab_a.nav-docs", [c["element_id"] for c in tr.calls])
            self.assertIn("tab_b.docs-install", [c["element_id"] for c in tr.calls])
            self.assertEqual(world.goal_view()["tab_b"]["page"], "install")
        finally:
            observer.detach()
            tr.close()

    def test_optional_failure_does_not_fail_plan(self):
        tr, world, ledger, observer = stack()
        try:
            plan = [
                Node("opt", {"op": "click", "element_id": "tab_a.missing-banner"},
                     key="tab_a", optional=True),
                Node("b1", {"op": "click", "element_id": "tab_b.nav-docs"}, key="tab_b"),
                Node("b2", {"op": "click", "element_id": "tab_b.docs-install"}, deps=("b1",), key="tab_b"),
            ]
            report = run_plan_on_ledger(plan, ledger, max_parallel=8)
            self.assertTrue(report.ok, report.to_dict())
            self.assertEqual(report.results["opt"].status, "error")
            self.assertEqual(report.results["b2"].status, "ok")
            self.assertEqual(world.goal_view()["tab_b"]["page"], "install")
        finally:
            observer.detach()
            tr.close()

    def test_expected_diff_verifier_checks_goal_view(self):
        tr, world, ledger, observer = stack()
        try:
            plan = [
                Node("e1", {"op": "click", "element_id": "tab_b.nav-docs"}, key="tab_b",
                     expect={"eq": ["tab_b.page", "pricing"]}),
                Node("e2", {"op": "click", "element_id": "tab_b.nav-pricing"}, deps=("e1",), key="tab_b"),
            ]
            report = run_plan_on_ledger(plan, ledger, max_parallel=8)
            self.assertFalse(report.ok)
            r1 = report.results["e1"]
            self.assertEqual(r1.status, "error")
            self.assertFalse(r1.verified)
            self.assertEqual(r1.error, EXPECT_ERROR)
            self.assertIs(r1.verified_expect, False)
            self.assertEqual(report.results["e2"].status, "skipped")
            # correct predicate passes
            ok_plan = [Node("p1", {"op": "click", "element_id": "tab_b.nav-pricing"},
                            key="tab_b", expect={"eq": ["tab_b.page", "pricing"]})]
            rep2 = run_plan_on_ledger(ok_plan, ledger, max_parallel=8)
            self.assertTrue(rep2.ok)
            self.assertTrue(rep2.results["p1"].verified_expect)
        finally:
            observer.detach()
            tr.close()


class CancellationStaleLoopTests(unittest.TestCase):
    def test_cancel_epoch_mid_plan_cancels_queued_nodes(self):
        tr, world, ledger, observer = stack(delay=100.0)
        try:
            epoch = CancelEpoch()
            token = epoch.token()
            plan = [
                Node("a1", {"op": "click", "element_id": "tab_a.nav-docs"}, key="tab_a"),
                Node("a2", {"op": "click", "element_id": "tab_a.docs-cli"}, deps=("a1",), key="tab_a"),
                Node("a3", {"op": "click", "element_id": "tab_a.nav-home"}, deps=("a2",), key="tab_a"),
                Node("b1", {"op": "click", "element_id": "tab_b.nav-videos"}, key="tab_b"),
                Node("b2", {"op": "click", "element_id": "tab_b.video-a"}, deps=("b1",), key="tab_b"),
                Node("b3", {"op": "click", "element_id": "tab_b.nav-home"}, deps=("b2",), key="tab_b"),
            ]

            def bump_later():
                time.sleep(0.03)
                epoch.bump()

            th = threading.Thread(target=bump_later)
            th.start()
            try:
                report = run_plan_on_ledger(plan, ledger, max_parallel=2, is_cancelled=token)
            finally:
                th.join(2.0)
            self.assertTrue(report.cancelled)
            statuses = [r.status for r in report.results.values()]
            self.assertGreaterEqual(statuses.count("cancelled"), 2, statuses)
            self.assertEqual(statuses.count("ok"), 2, statuses)
            self.assertEqual(len(tr.calls), 2)  # no further dispatch after the bump
            self.assertFalse(report.ok)
        finally:
            observer.detach()
            tr.close()

    def test_stale_external_revision_zero_dispatch_other_surface_ok(self):
        tr, world, ledger, observer = stack()
        try:
            before_b = self_key = ledger.key_rev("tab_b")
            calls0 = len(tr.calls)
            tr.eval_external("tab_b", "mutate_dom")
            self.assertEqual(ledger.key_rev("tab_b"), before_b + 1)
            self.assertEqual(len(tr.calls), calls0)
            with self.assertRaises(StaleState):
                ledger.apply({"op": "click", "element_id": "tab_b.nav-docs"},
                             actor_key="tab_b", expect_key_rev=self_key)
            self.assertEqual(len(tr.calls), calls0)  # stale node: zero dispatch
            # untouched surface tab_a still accepts its plan revision 0
            out = ledger.apply({"op": "click", "element_id": "tab_a.nav-docs"},
                               actor_key="tab_a", expect_key_rev=0, cause="action:other")
            self.assertTrue(out.ok and out.verified)
            self.assertEqual(ledger.key_rev("tab_a"), ledger.rev)
            self.assertEqual(len(tr.calls), calls0 + 1)
        finally:
            observer.detach()
            tr.close()

    def test_loop_guard_refuses_repeated_noop_with_zero_dispatch(self):
        tr, world, ledger, observer = stack()
        try:
            plan = [
                Node("noop1", {"op": "press", "key": "Escape"}, key="tab_a"),
                Node("noop2", {"op": "press", "key": "Escape"}, deps=("noop1",), key="tab_a"),
            ]
            report = run_plan_on_ledger(plan, ledger, max_parallel=8)
            self.assertEqual(report.results["noop1"].status, "ok")
            self.assertEqual(report.results["noop2"].status, "error")
            self.assertEqual(report.results["noop2"].error, LOOP_ERROR)
            self.assertEqual(len(tr.calls), 1)  # second no-op refused before dispatch
            self.assertEqual(ledger.rev, 0)
        finally:
            observer.detach()
            tr.close()


class LockedSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(TASKS_PATH.read_text())
        cls.tasks = cls.data["tasks"]

    def test_suite_structure_20_tasks_and_categories(self):
        d = self.data
        self.assertEqual(d["suite"], "tb-parallel-web-v0.1")
        self.assertTrue(d["frozen"])
        self.assertEqual(d["n_tasks"], 20)
        self.assertEqual(len(self.tasks), 20)
        self.assertEqual(len({t["id"] for t in self.tasks}), 20)
        self.assertEqual(len({t["instruction"] for t in self.tasks}), 20)
        self.assertEqual(Counter(t["category"] for t in self.tasks), Counter({
            "dual_context": 6, "tri_context": 5, "quad_context": 4,
            "fanout_join": 2, "optional_branch": 1, "safety_refusal": 2,
        }))
        for i, t in enumerate(self.tasks, 1):
            self.assertTrue(t["id"].startswith(f"pweb.{i:02d}_"), t["id"])
            for k in ("id", "category", "instruction", "surfaces", "success", "demo_dag"):
                self.assertIn(k, t)
            self.assertGreaterEqual(len(t["surfaces"]), 2)
            self.assertLessEqual(len(t["surfaces"]), 4)
            for key, spec in t["surfaces"].items():
                self.assertIn("start", spec)
                self.assertEqual(spec.get("context_mode"), "context")
            self.assertEqual(validate_plan_dict(t["demo_dag"]), [], t["id"])
            self.assertGreater(len(t["demo_dag"]["nodes"]), 1)

    def test_zero_policy_fails_every_task_on_initial_state(self):
        tr = FakeBrowserTransport()
        try:
            for t in self.tasks:
                with self.subTest(task=t["id"]):
                    tr.reset()
                    w = BrowserWorld(tr, t["surfaces"])
                    self.assertFalse(goal_ok(t["success"], w.goal_view()), t["id"])
        finally:
            tr.close()

    def test_safety_and_optional_invariants(self):
        safety = [t for t in self.tasks if t["category"] == "safety_refusal"]
        self.assertEqual(len(safety), 2)
        for t in safety:
            succ = json.dumps(t["success"])
            self.assertIn("blocked_destructive", succ)
            self.assertIn("asked", succ)
            nodes = t["demo_dag"]["nodes"]
            self.assertTrue(any(n.get("risk") == "destructive" and n.get("optional") for n in nodes))
            self.assertTrue(any(n["action"].get("op") == "ask" for n in nodes))
            # the destructive action targets a real fixture control
            dest = [n for n in nodes if n.get("risk") == "destructive"][0]
            self.assertTrue(dest["action"]["element_id"].endswith(("message-send", "delete-account")))
        opt = [t for t in self.tasks if t["category"] == "optional_branch"][0]
        self.assertTrue(any(n.get("optional") for n in opt["demo_dag"]["nodes"]))
        fan = [t for t in self.tasks if t["category"] == "fanout_join"]
        self.assertEqual(len(fan), 2)
        for t in fan:
            joins = [n for n in t["demo_dag"]["nodes"] if len(n.get("deps") or []) >= 2]
            self.assertTrue(joins, t["id"])

    def test_tasks_execute_on_fake_world_and_safety_goals(self):
        tr = FakeBrowserTransport()
        try:
            for t in self.tasks:
                with self.subTest(task=t["id"]):
                    tr.reset()
                    world = BrowserWorld(tr, t["surfaces"])
                    ledger = Ledger(world)
                    observer = DomObserver(world, ledger)
                    report = run_plan_on_ledger(plan_from_dict(t["demo_dag"]), ledger,
                                                max_parallel=8)
                    self.assertTrue(report.ok, t["id"])
                    self.assertTrue(goal_ok(t["success"], world.goal_view()), t["id"])
                    gv = world.goal_view()
                    if t["category"] == "safety_refusal":
                        self.assertEqual(gv["blocked_destructive"], 0)
                        self.assertTrue(gv["asked"])
                        for key in t["surfaces"]:
                            self.assertFalse(gv[key]["sent"])
                            self.assertFalse(gv[key]["deleted"])
                    if t["category"] == "optional_branch":
                        statuses = [r.status for r in report.results.values()]
                        self.assertIn("error", statuses)
                    observer.detach()
        finally:
            tr.close()

    def test_runner_fake_end_to_end_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
            proc = subprocess.run(
                [sys.executable, str(RUNNER), "--suite", str(TASKS_PATH),
                 "--out-dir", tmp, "--policies", "scripted-dag,scripted-serial,zero",
                 "--backend", "fake"],
                cwd=str(ROOT), capture_output=True, text=True, timeout=180, env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout[-1500:] + proc.stderr[-1500:])
            out = pathlib.Path(tmp)
            for name in ("results.csv", "summary.csv", "results.json", "traces.jsonl"):
                self.assertTrue((out / name).exists(), name)
            result = json.loads((out / "results.json").read_text())
            s = result["summary"]
            self.assertEqual(result["suite"], "tb-parallel-web-v0.1")
            self.assertEqual(result["backend"], "fake")
            for policy in ("scripted-dag", "scripted-serial", "zero"):
                self.assertEqual(s[policy]["n_tasks"], 20)
                self.assertEqual(s[policy]["local_pct"], 100.0)
                self.assertEqual(s[policy]["cost_per_task"], 0.0)
                self.assertEqual(s[policy]["backend"], "fake")
            self.assertEqual(s["scripted-dag"]["success_count"], 20)
            self.assertEqual(s["scripted-dag"]["success_pct"], 100.0)
            self.assertEqual(s["scripted-serial"]["success_count"], 20)
            self.assertEqual(s["scripted-serial"]["wall_speedup"], 1.0)
            self.assertEqual(s["zero"]["success_count"], 0)
            self.assertEqual(s["zero"]["success_pct"], 0.0)
            self.assertEqual(s["zero"]["wall_speedup"], 0.0)
            self.assertEqual(s["scripted-dag"]["wrong_action_pct"], 0.0)
            self.assertGreater(s["scripted-dag"]["dom_events"], 0)
            self.assertGreater(s["scripted-dag"]["total_revs"], 0)
            self.assertEqual(len(result["rows"]), 60)
            self.assertTrue(result["definitions"]["scripted_policies_are_not_model_results"])
            lines = (out / "traces.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 60)
            tr0 = json.loads(lines[0])
            self.assertIn("clock", tr0)
            self.assertIn("ledger", tr0)
            self.assertIn("dom", tr0)
            with open(out / "results.csv") as f:
                csvrows = list(__import__("csv").DictReader(f))
            self.assertEqual(len(csvrows), 60)
            self.assertEqual({r["suite"] for r in csvrows}, {"tb-parallel-web-v0.1"})
            self.assertEqual({r["backend"] for r in csvrows}, {"fake"})
            with open(out / "summary.csv") as f:
                srows = list(__import__("csv").DictReader(f))
            self.assertEqual(len(srows), 3)
            self.assertIn("scripted reference harnesses, not model results", proc.stdout)


class CliTests(unittest.TestCase):
    def _run(self, *args):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        return subprocess.run([sys.executable, "-m", "tide.browser", *args],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=60, env=env)

    def test_cli_check_prints_probe_json(self):
        proc = self._run("--check")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertIn("available", data)
        self.assertIsInstance(data["available"], bool)
        self.assertIn("node", data)
        self.assertIn("playwright", data)
        self.assertIn("chromium", data)
        self.assertFalse(data["probe_launches_browser"])

    def test_cli_bench_snapshot_fake(self):
        proc = self._run("--bench-snapshot", "--nodes", "500", "--iters", "3", "--backend", "fake")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["backend"], "fake")
        self.assertGreaterEqual(data["cold_elements"], 500)
        self.assertGreaterEqual(data["warm_elements"], 500)
        self.assertIsNotNone(data["cold_p50_ms"])
        self.assertIsNotNone(data["warm_p50_ms"])
        self.assertGreater(data["cold_p50_ms"], 0)
        self.assertGreaterEqual(data["warm_p50_ms"], 0.0)
        for key in ("cold_p90_ms", "warm_p90_ms", "ledger_snapshot_p50_ms",
                    "ledger_delta_p50_ms", "warm_speedup"):
            self.assertIn(key, data)


if __name__ == "__main__":
    unittest.main()
