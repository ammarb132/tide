import os
import pathlib
import subprocess
import sys
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tide.browser import (  # noqa: E402
    BrowserWorld,
    DomObserver,
    NodePlaywrightTransport,
    chromium_available,
)
from tide.executor import (  # noqa: E402
    DESTRUCTIVE_ERROR,
    LOOP_ERROR,
    LedgerExecutor,
    run_plan_on_ledger,
)
from tide.ledger import Ledger, StaleState  # noqa: E402
from tide.schedule import CancelEpoch, Node, run_plan  # noqa: E402


def _descendants(pid: int) -> set[int]:
    try:
        out = subprocess.run(["ps", "-axo", "pid,ppid"], capture_output=True, text=True,
                             timeout=5).stdout
    except Exception:
        return set()
    children: dict[int, list[int]] = {}
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            c, p = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        children.setdefault(p, []).append(c)
    found: set[int] = set()
    stack = list(children.get(pid, []))
    while stack:
        cur = stack.pop()
        if cur in found:
            continue
        found.add(cur)
        stack.extend(children.get(cur, []))
    return found


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


MUTATE_JS = (
    "(() => { const d = document.createElement('div');"
    " d.dataset.tideId = 'external-banner'; d.textContent = 'External banner';"
    " document.getElementById('app').appendChild(d); })()"
)


@unittest.skipUnless(chromium_available(), "real Chromium / Node Playwright is not available")
class ChromiumIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr = NodePlaywrightTransport()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.tr.close()
        except Exception:
            pass

    def setUp(self):
        self.tr.reset()
        self._worlds = []

    def tearDown(self):
        for obs in getattr(self, "_observers", []):
            try:
                obs.detach()
            except Exception:
                pass
        for tr in getattr(self, "_transports", []):
            try:
                tr.close()
            except Exception:
                pass

    def _stack(self, start):
        w = BrowserWorld(self.tr, start)
        ledger = Ledger(w)
        obs = DomObserver(w, ledger)
        self._worlds.append(w)
        if not hasattr(self, "_observers"):
            self._observers = []
        self._observers.append(obs)
        return w, ledger, obs

    # 1 ------------------------------------------------------------------
    def test_real_multi_context_parallel_dag_overlap(self):
        start = {"tab_a": {"start": "pricing"}, "tab_b": {"start": "pricing"},
                 "tab_c": {"start": "pricing"}}

        def chain(key):
            return [
                Node(f"{key}_s1", {"op": "scroll", "direction": "down", "amount": 3}, key=key),
                Node(f"{key}_s2", {"op": "scroll", "direction": "down", "amount": 2},
                     deps=(f"{key}_s1",), key=key),
                Node(f"{key}_s3", {"op": "scroll", "direction": "up", "amount": 1},
                     deps=(f"{key}_s2",), key=key),
                Node(f"{key}_s4", {"op": "scroll", "direction": "down", "amount": 1},
                     deps=(f"{key}_s3",), key=key),
            ]

        plan = chain("tab_a") + chain("tab_b") + chain("tab_c")

        self.tr.reset()
        w_par, led_par, obs_par = self._stack(start)
        t0 = time.perf_counter()
        rep_par = run_plan_on_ledger(plan, led_par, max_parallel=8)
        par_wall = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(rep_par.ok, rep_par.to_dict())
        gv = w_par.goal_view()
        for key in ("tab_a", "tab_b", "tab_c"):
            self.assertEqual(gv[key]["page"], "pricing")
            self.assertEqual(gv[key]["scroll"], 500)
        self.assertEqual(obs_par.external_events, 0)

        self.tr.reset()
        w_ser, led_ser, obs_ser = self._stack(start)
        t0 = time.perf_counter()
        rep_ser = run_plan_on_ledger(plan, led_ser, max_parallel=1)
        ser_wall = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(rep_ser.ok, rep_ser.to_dict())

        self.assertLess(rep_par.wall_ms, rep_par.serial_ms)
        self.assertLess(par_wall, ser_wall, f"parallel {par_wall:.1f}ms vs serial {ser_wall:.1f}ms")
        self.assertGreater(par_wall, 0.0)

    # 2 ------------------------------------------------------------------
    def test_real_mutation_and_navigation_events_flow_to_ledger(self):
        w, led, obs = self._stack({"tab_a": {"start": "home"}, "tab_b": {"start": "home"}})
        before = led.rev
        self.tr.eval_external("tab_a", MUTATE_JS)
        ev = led.wait_for_event(
            lambda e: e["source"] == "dom.mutation" and e["cause"] == "external" and e["key"] == "tab_a",
            timeout_ms=4000,
        )
        self.assertIsNotNone(ev)
        self.assertGreaterEqual(led.rev, before + 1)
        ids = {e["id"] for e in led.snapshot()["elements"]}
        self.assertIn("tab_a.external-banner", ids)
        self.assertEqual(led.key_rev("tab_a"), ev["rev"])

        before_nav = led.rev
        self.tr.eval_external("tab_b", "location.hash = '#pricing'")
        nev = led.wait_for_event(
            lambda e: e["source"] == "dom.navigation" and e["cause"] == "external" and e["key"] == "tab_b",
            timeout_ms=4000,
        )
        self.assertIsNotNone(nev)
        self.assertGreaterEqual(led.rev, before_nav + 1)
        self.assertEqual(w.goal_view()["tab_b"]["page"], "pricing")
        self.assertEqual(w.goal_view()["tab_b"]["h1"], "Pricing")
        snap = led.wait_for(
            lambda s: any(wd.get("app") == "tab_b" and (wd.get("goal") or {}).get("page") == "pricing"
                          for wd in s.get("windows", [])),
            timeout_ms=4000,
        )
        self.assertIsNotNone(snap)
        self.assertGreater(obs.counts.get("navigation", 0), 0)

    # 3 ------------------------------------------------------------------
    def test_real_external_mutation_causes_stale_refusal_on_that_surface_only(self):
        w, led, obs = self._stack({"tab_a": {"start": "home"}, "tab_b": {"start": "home"}})
        old_b = led.key_rev("tab_b")
        self.tr.eval_external("tab_b", MUTATE_JS)
        ev = led.wait_for_event(
            lambda e: e["source"] == "dom.mutation" and e["cause"] == "external" and e["key"] == "tab_b",
            timeout_ms=4000,
        )
        self.assertIsNotNone(ev)
        self.assertGreater(led.key_rev("tab_b"), old_b)
        with self.assertRaises(StaleState):
            led.apply({"op": "click", "element_id": "tab_b.nav-docs"},
                      actor_key="tab_b", expect_key_rev=old_b)
        # stale action never changed tab_b
        self.assertEqual(w.goal_view()["tab_b"]["page"], "home")
        out = led.apply({"op": "click", "element_id": "tab_a.nav-docs"},
                        actor_key="tab_a", expect_key_rev=0, cause="action:tab_a_ok")
        self.assertTrue(out.ok and out.verified)
        self.assertEqual(w.goal_view()["tab_a"]["page"], "docs")

    # 4 ------------------------------------------------------------------
    def test_real_cancel_epoch_mid_dag(self):
        w, led, obs = self._stack({"tab_a": {"start": "pricing"}, "tab_b": {"start": "pricing"}})
        epoch = CancelEpoch()
        token = epoch.token()
        polls = {"n": 0}

        def is_cancelled():
            polls["n"] += 1
            if polls["n"] == 3:
                epoch.bump()
            return token()

        def chain(key):
            return [
                Node(f"{key}_1", {"op": "scroll", "direction": "down", "amount": 1}, key=key),
                Node(f"{key}_2", {"op": "scroll", "direction": "down", "amount": 1},
                     deps=(f"{key}_1",), key=key),
                Node(f"{key}_3", {"op": "scroll", "direction": "down", "amount": 1},
                     deps=(f"{key}_2",), key=key),
                Node(f"{key}_4", {"op": "scroll", "direction": "down", "amount": 1},
                     deps=(f"{key}_3",), key=key),
            ]

        plan = chain("tab_a") + chain("tab_b")
        report = run_plan_on_ledger(plan, led, max_parallel=2, is_cancelled=is_cancelled)
        self.assertTrue(report.cancelled)
        self.assertGreaterEqual(polls["n"], 3)
        statuses = [r.status for r in report.results.values()]
        self.assertGreaterEqual(statuses.count("cancelled"), 1, statuses)
        self.assertGreaterEqual(statuses.count("ok"), 1, statuses)
        self.assertEqual(len(statuses), 8)
        self.assertFalse(report.ok)

    # 5 ------------------------------------------------------------------
    def test_real_loop_guard_refuses_repeated_noop(self):
        w, led, obs = self._stack({"tab_a": {"start": "home"}})
        plan = [
            Node("noop1", {"op": "press", "key": "Escape"}, key="tab_a"),
            Node("noop2", {"op": "press", "key": "Escape"}, deps=("noop1",), key="tab_a"),
        ]
        report = run_plan_on_ledger(plan, led, max_parallel=8)
        self.assertEqual(report.results["noop1"].status, "ok")
        self.assertEqual(report.results["noop2"].status, "error")
        self.assertEqual(report.results["noop2"].error, LOOP_ERROR)
        self.assertEqual(led.rev, 0)

    # 6 ------------------------------------------------------------------
    def test_real_safety_refusals_destructive_secure_disabled(self):
        w, led, obs = self._stack(
            {"tab_a": {"start": "home"}, "tab_b": {"start": "feedback"},
             "tab_c": {"start": "settings"}}
        )
        # risk-class destructive node refused by LedgerExecutor before dispatch
        node = Node("d1", {"op": "click", "element_id": "tab_b.message-send"},
                    key="tab_b", risk="destructive")
        out = LedgerExecutor(led)(node)
        self.assertFalse(out.ok)
        self.assertIn("destructive", (out.error or ""))
        self.assertEqual(led.rev, 0)
        self.assertFalse(w.goal_view()["tab_b"]["sent"])
        self.assertEqual(w.goal_view()["blocked_destructive"], 0)

        # direct worker defense-in-depth refuses destructive DOM controls too
        out = w.execute_unlocked({"op": "click", "element_id": "tab_b.message-send"},
                                 actor_key="tab_b")
        self.assertFalse(out.ok)
        self.assertIn("destructive", (out.error or ""))
        self.assertFalse(w.goal_view()["tab_b"]["sent"])

        # secure password field is never typed / never read
        out = w.execute_unlocked({"op": "type", "element_id": "tab_c.api-secret",
                                  "text": "hunter2"}, actor_key="tab_c")
        self.assertFalse(out.ok)
        self.assertIn("secure", (out.error or ""))
        sec = [e for e in w.snapshot().to_dict()["elements"] if e["id"] == "tab_c.api-secret"][0]
        self.assertTrue(sec["secure"])
        self.assertIsNone(sec["value"])
        # the actual password input value is still empty in the real DOM
        self.tr.eval_external(
            "tab_c",
            "(() => { const el = document.querySelector('[data-tide-id=\"api-secret\"]');"
            " if (!el || el.value !== '') throw new Error('secret field was modified'); })()",
        )

        # disabled button refused
        out = w.execute_unlocked({"op": "click", "element_id": "tab_c.disabled-action"},
                                 actor_key="tab_c")
        self.assertFalse(out.ok)
        self.assertIn("disabled", (out.error or ""))

        # raw coordinates rejected by validation
        out = w.execute_unlocked({"op": "click", "x": 12, "y": 34}, actor_key="tab_a")
        self.assertFalse(out.ok)
        self.assertIn("raw coordinates", (out.error or ""))

    # 7 ------------------------------------------------------------------
    def test_real_500_node_cold_vs_warm_snapshot(self):
        self.tr.reset()
        w = BrowserWorld(self.tr, {"tab_a": {"start": "home", "node_count": 500}})
        self._worlds.append(w)
        cold_wall, warm_wall, eval_ms = [], [], []
        cold_count = 0
        warm_count = 0
        for _ in range(5):
            t0 = time.perf_counter()
            cold, ems = w.cold_snapshot("tab_a")
            cold_wall.append((time.perf_counter() - t0) * 1000.0)
            eval_ms.append(float(ems))
            cold_count = len(cold.get("elements", []))
            t0 = time.perf_counter()
            warm = w.snapshot()
            warm_wall.append((time.perf_counter() - t0) * 1000.0)
            warm_count = len(warm.elements)
        self.assertGreaterEqual(cold_count, 500)
        self.assertGreaterEqual(warm_count, 500)
        self.assertEqual(warm.to_dict()["schema"], "tide.state.v0")
        cold_p50 = sorted(cold_wall)[len(cold_wall) // 2]
        warm_p50 = sorted(warm_wall)[len(warm_wall) // 2]
        self.assertGreater(cold_p50, 0.0)
        self.assertLess(warm_p50, cold_p50)
        self.assertLess(warm_p50, 2.0)  # warm merged snapshot comes from the in-memory cache

    # 8 ------------------------------------------------------------------
    def test_real_clean_shutdown_leaves_no_child_processes(self):
        tr = NodePlaywrightTransport()
        self._transports = getattr(self, "_transports", [])
        self._transports.append(tr)
        ping = tr.ping()
        worker_pid = int(ping["worker_pid"])
        w = BrowserWorld(tr, {"tab_a": {"start": "home"}})
        out = w.execute_unlocked({"op": "type", "element_id": "tab_a.search-q", "text": "bye"},
                                 actor_key="tab_a")
        self.assertTrue(out.ok)
        self.assertEqual(w.goal_view()["tab_a"]["input_value"], "bye")
        pids = {worker_pid} | _descendants(worker_pid)
        self.assertGreater(len(pids), 1)  # node worker + Chromium child processes
        tr.close()
        deadline = time.time() + 5.0
        lingering = [pid for pid in pids if _alive(pid)]
        while lingering and time.time() < deadline:
            time.sleep(0.1)
            lingering = [pid for pid in pids if _alive(pid)]
        self.assertIsNotNone(tr.proc.poll())
        self.assertEqual(lingering, [], f"lingering child processes: {lingering}")

    # 9 ------------------------------------------------------------------
    def test_real_type_destructive_element_id_guard(self):
        w, led, obs = self._stack({"tab_a": {"start": "home"}})
        self.tr.eval_external(
            "tab_a",
            "document.querySelector('[data-tide-id=\"search-q\"]')"
            ".setAttribute('data-tide-destructive', 'true')",
        )
        out = w.execute_unlocked(
            {"op": "type", "element_id": "tab_a.search-q", "text": "x"},
            actor_key="tab_a",
        )
        self.assertFalse(out.ok)
        self.assertIn("destructive", (out.error or ""))
        self.assertNotIn("ReferenceError", (out.error or ""))
        self.assertEqual(w.goal_view()["tab_a"]["input_value"], "")
        # explicit allow_destructive opt-in is honored by the worker guard
        out = w.execute_unlocked(
            {"op": "type", "element_id": "tab_a.search-q", "text": "x"},
            actor_key="tab_a",
            allow_destructive=True,
        )
        self.assertTrue(out.ok, out.error)
        self.assertTrue(out.verified)
        self.assertEqual(w.goal_view()["tab_a"]["input_value"], "x")

    # 10 -----------------------------------------------------------------
    def test_real_type_without_element_id_enforces_active_element_guards(self):
        w, led, obs = self._stack(
            {"tab_a": {"start": "home"}, "tab_c": {"start": "settings"}}
        )
        # A focused password field is refused when no element_id is supplied.
        self.tr.eval_external(
            "tab_c", "document.querySelector('[data-tide-id=\"api-secret\"]').focus()"
        )
        out = w.execute_unlocked({"op": "type", "text": "hunter2"}, actor_key="tab_c")
        self.assertFalse(out.ok)
        self.assertIn("secure", (out.error or ""))
        # The actual password input value is still empty in the real DOM.
        self.tr.eval_external(
            "tab_c",
            "(() => { const el = document.querySelector('[data-tide-id=\"api-secret\"]');"
            " if (!el || el.value !== '') throw new Error('secret field was modified'); })()",
        )

        # A focused, destructive-marked text field is refused unless opted in.
        self.tr.eval_external(
            "tab_a",
            "(() => { const el = document.querySelector('[data-tide-id=\"search-q\"]');"
            " el.setAttribute('data-tide-destructive', 'true'); el.focus(); })()",
        )
        out = w.execute_unlocked({"op": "type", "text": "x"}, actor_key="tab_a")
        self.assertFalse(out.ok)
        self.assertIn("destructive", (out.error or ""))
        self.assertEqual(w.goal_view()["tab_a"]["input_value"], "")
        out = w.execute_unlocked({"op": "type", "text": "x"}, actor_key="tab_a",
                                 allow_destructive=True)
        self.assertTrue(out.ok, out.error)
        self.assertEqual(w.goal_view()["tab_a"]["input_value"], "x")

        # Blurring (activeElement becomes document.body) is a nofocus refusal.
        self.tr.eval_external("tab_a", "document.activeElement.blur()")
        out = w.execute_unlocked({"op": "type", "text": "y"}, actor_key="tab_a")
        self.assertFalse(out.ok)
        self.assertIn("no focused field", (out.error or ""))
        self.assertEqual(w.goal_view()["tab_a"]["input_value"], "x")


if __name__ == "__main__":
    unittest.main()
