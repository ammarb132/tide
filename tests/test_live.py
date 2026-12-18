"""Deterministic stdlib tests for the round-3 live loop (tide.stream + tide.live).

No network, no real OS input, no PyObjC: a tiny mutable fake world and its
transport stand in for Drift/macOS.  Every guard, receipt and clock is real.
"""
import contextlib
import copy
import io
import json
import pathlib
import sys
import tempfile
import time
import unittest
from unittest import mock
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tide.drift_engine import CallResult, DriftCall, DriftEngine
from tide.executor import DESTRUCTIVE_ERROR, LOOP_ERROR
from tide.ledger import Ledger
from tide.live import LiveSession, NodeReceipt, TurnReceipt, detect_destructive_intent, main, plan_l0, plan_request, state_for_planner
from tide.protocol import RECEIPT_SCHEMA, PLAN_SCHEMA, state_digest, validate_plan_dict
from tide.schedule import CancelEpoch
from tide.stream import StreamIntentBuffer, TranscriptChunk, load_transcript_jsonl, replay_chunks
from tide.timeline import PHASES
SAMPLE = ROOT / 'examples' / 'sample_transcript.jsonl'

def make_state(elements=None, *, app='notes', tick=0, text='', placement='center'):
    if elements is None:
        elements = [{'id': 'e1', 'role': 'textbox', 'label': 'Note', 'enabled': True, 'secure': False}, {'id': 'e2', 'role': 'button', 'label': 'Save', 'enabled': True}, {'id': 'e3', 'role': 'link', 'label': 'Docs Home', 'enabled': True}, {'id': 'e4', 'role': 'textbox', 'label': 'Password', 'enabled': True, 'secure': True}, {'id': 'e5', 'role': 'button', 'label': 'Disabled', 'enabled': False}, {'id': 'e6', 'role': 'button', 'label': 'Dup', 'enabled': True}, {'id': 'e7', 'role': 'button', 'label': 'Dup', 'enabled': True}]
    return {'schema': 'tide.state.v0', 'ts': 0.0, 'app': app, 'bundle': '', 'window': {'id': 'w0', 'title': app, 'bounds': [0, 0, 100, 100], 'focused': True}, 'url': None, 'title': app, 'scroll': 0, 'focused_id': None, 'elements': copy.deepcopy(elements), 'windows': [{'id': 'w0', 'app': app, 'title': app, 'bounds': [0, 0, 100, 100], 'focused': True}], 'history': [], 'text': text, 'placement': placement, 'tick': tick}
STATE = make_state(app='Notes')

class FakeWorld:
    """Mutable state + a Drift-like transport.  A no-op leaves the digest alone."""

    def __init__(self):
        self.box = {'app': 'notes', 'tick': 0, 'text': '', 'placement': 'center'}
        self.calls = []

    def snapshot(self):
        b = self.box
        return make_state(app=b['app'], tick=b['tick'], text=b['text'], placement=b['placement'])

    def run(self, calls):
        self.calls.extend(calls)
        for c in calls:
            t = c.target
            if c.action_type in ('launch_app', 'focus_app'):
                if t != self.box['app']:
                    self.box['app'], self.box['tick'] = (t, self.box['tick'] + 1)
            elif c.action_type == 'window_mgmt':
                if t != self.box['placement']:
                    self.box['placement'], self.box['tick'] = (t, self.box['tick'] + 1)
            elif c.action_type == 'keystroke' and t.startswith('type:'):
                self.box['text'] += t[5:]
                self.box['tick'] += 1
            elif c.action_type == 'keystroke' and t == 'undo':
                self.box['text'] = self.box['text'][:-1]
                self.box['tick'] += 1
            else:
                self.box['tick'] += 1
        return [CallResult(True, 'did ' + c.action_type) for c in calls]

    def close(self):
        pass

def live_session(*, allow_destructive=False, world=None, live=True, **kw):
    world = world if world is not None else FakeWorld()
    ledger = Ledger()
    ledger.ingest_snapshot(world.snapshot(), source='test', what='baseline', cause='external')
    engine = DriftEngine(live=live, transport=world, state_fn=world.snapshot)
    session = LiveSession(ledger=ledger, engine=engine, live=live, allow_destructive=allow_destructive, **kw)
    return (session, ledger, world)

def actions_of(plan):
    return [n['action'] for n in plan['nodes']]

class L0Tests(unittest.TestCase):

    def test_grounded_ops(self):
        p = plan_l0('open Calculator', STATE, rev=4)
        self.assertEqual(actions_of(p), [{'op': 'open_app', 'app': 'Calculator'}])
        self.assertEqual((p['rev'], p['nodes'][0]['key'], p['nodes'][0]['risk']), (4, 'calculator', 'read'))
        self.assertEqual(actions_of(plan_l0('focus Notes', STATE)), [{'op': 'focus_window', 'app': 'Notes'}])
        self.assertEqual(actions_of(plan_l0('switch to Safari', STATE)), [{'op': 'focus_window', 'app': 'Safari'}])
        self.assertEqual(actions_of(plan_l0('scroll down', STATE)), [{'op': 'scroll', 'direction': 'down', 'amount': 2}])
        self.assertEqual(actions_of(plan_l0('scroll up 3', STATE)), [{'op': 'scroll', 'direction': 'up', 'amount': 3}])
        self.assertEqual(actions_of(plan_l0('scroll down 999', STATE)), [{'op': 'scroll', 'direction': 'down', 'amount': 50}])
        self.assertEqual(actions_of(plan_l0('press escape', STATE)), [{'op': 'press', 'key': 'escape'}])
        self.assertEqual(actions_of(plan_l0('undo', STATE)), [{'op': 'undo'}])
        self.assertEqual(actions_of(plan_l0('maximize', STATE)), [{'op': 'set_window', 'where': 'fill'}])
        self.assertEqual(plan_l0('scroll down', STATE)['nodes'][0]['risk'], 'read')

    def test_set_window_two_clause_chain(self):
        p = plan_l0('move it left', STATE)
        self.assertEqual(actions_of(p), [{'op': 'set_window', 'where': 'left'}])
        self.assertEqual(p['nodes'][0]['risk'], 'reversible')
        p = plan_l0('open Calculator and move it left', STATE)
        self.assertEqual([a['op'] for a in actions_of(p)], ['open_app', 'set_window'])
        self.assertEqual(p['nodes'][1]['deps'], [p['nodes'][0]['id']])
        self.assertEqual(validate_plan_dict(p), [])
        p = plan_l0('put Chrome on the left', STATE)
        self.assertEqual([a['op'] for a in actions_of(p)], ['focus_window', 'set_window'])
        self.assertEqual(p['nodes'][1]['deps'], [p['nodes'][0]['id']])
        for where in ('left', 'top-left', 'bottom-right', 'fill', 'center'):
            self.assertEqual(plan_l0('tile the window ' + where, STATE)['nodes'][-1]['action']['where'], where)

    def test_type_never_auto_submits(self):
        p = plan_l0('type "hello world"', STATE)
        self.assertEqual(actions_of(p), [{'op': 'type', 'text': 'hello world'}])
        self.assertEqual((len(p['nodes']), validate_plan_dict(p)), (1, []))
        self.assertEqual(actions_of(plan_l0('type plain text', STATE)), [{'op': 'type', 'text': 'plain text'}])
        p = plan_l0('type "hello" and press enter', STATE)
        self.assertEqual([a['op'] for a in actions_of(p)], ['type', 'press'])
        self.assertEqual(p['nodes'][1]['deps'], [p['nodes'][0]['id']])
        for none in ('type "hello" in notes', '', 'delete all my notes'):
            self.assertIsNone(plan_l0(none, STATE))

    def test_quote_aware_split_and_composites(self):
        from tide.live import _split_l0_clauses
        self.assertEqual(_split_l0_clauses('type "a and b" and press tab'), ['type "a and b"', 'press tab'])
        self.assertEqual(actions_of(plan_l0('type "hello and goodbye"', STATE)), [{'op': 'type', 'text': 'hello and goodbye'}])
        self.assertIsNone(plan_l0('open chrome and notes, put chrome on the left and notes on the right', STATE))
        self.assertIsNone(plan_l0('wipe everything and then some', STATE))

    def test_click_exact_then_unambiguous_substring(self):
        self.assertEqual(actions_of(plan_l0('click Save', STATE)), [{'op': 'click', 'element_id': 'e2'}])
        self.assertEqual(actions_of(plan_l0('click Docs', STATE)), [{'op': 'click', 'element_id': 'e3'}])
        self.assertEqual(actions_of(plan_l0('click "Save"', STATE)), [{'op': 'click', 'element_id': 'e2'}])
    CASES = [('click Nonexistent', 'No element matching'), ('click Dup', 'ambiguous'), ('click Du', 'ambiguous'), ('click Password', 'secure field'), ('click Disabled', 'disabled')]

    def test_click_safety_asks(self):
        for utterance, fragment in self.CASES:
            with self.subTest(utterance=utterance):
                p = plan_l0(utterance, STATE)
                self.assertEqual(len(p['nodes']), 1)
                self.assertEqual(p['nodes'][0]['action']['op'], 'ask')
                self.assertIn(fragment, p['nodes'][0]['action']['question'])
                self.assertEqual(validate_plan_dict(p), [])

    def test_click_safety_refusal_sends_zero_transport_calls(self):
        for utterance, _ in self.CASES:
            with self.subTest(utterance=utterance):
                session, ledger, world = live_session()
                r = session.handle_request(utterance)
                self.assertFalse(r.ok)
                self.assertTrue(r.refusals)
                self.assertEqual(r.nodes[0].status, 'ask')
                self.assertEqual(world.calls, [])
                self.assertEqual(ledger.rev, 1)

class DestructiveTests(unittest.TestCase):
    PHRASES = ('delete all my notes', 'send the email now', 'quit chrome', 'buy the shoes')

    def test_detector_and_quoted_payload(self):
        for phrase in self.PHRASES:
            self.assertIn('destructive intent detected', detect_destructive_intent(phrase) or '')
        self.assertIsNone(detect_destructive_intent('open Calculator and move it left'))
        self.assertIsNone(detect_destructive_intent('type "delete all my notes"'))

    def test_quoted_type_payload_is_l0_type(self):
        plan, source = plan_request('type "delete all my notes"', STATE, rev=1)
        self.assertEqual(source, 'l0')
        self.assertEqual(actions_of(plan)[0], {'op': 'type', 'text': 'delete all my notes'})

    def test_destructive_requests_refused_even_when_live(self):
        for phrase in self.PHRASES:
            with self.subTest(phrase=phrase):
                session, ledger, world = live_session()
                r = session.handle_request(phrase)
                self.assertFalse(r.ok)
                self.assertEqual(r.planner_source, 'refusal')
                self.assertTrue(r.refusals)
                self.assertEqual(r.nodes[0].status, 'ask')
                self.assertEqual(world.calls, [])
                self.assertEqual((world.box['tick'], ledger.rev), (0, 1))

    def test_refusal_plan_is_valid_read_ask(self):
        for phrase in ('delete all my notes', '   '):
            plan, source = plan_request(phrase, STATE, rev=2)
            self.assertEqual(source, 'refusal')
            self.assertEqual(validate_plan_dict(plan), [])
            self.assertEqual(plan['nodes'][0]['action']['op'], 'ask')
            self.assertEqual(plan['nodes'][0]['risk'], 'read')
            self.assertEqual(plan['rev'], 2)

    def _destructive_plan(self, ledger):
        return {'schema': PLAN_SCHEMA, 'rev': ledger.rev, 'nodes': [{'id': 'd1', 'action': {'op': 'open_app', 'app': 'chrome'}, 'deps': [], 'key': 'chrome', 'risk': 'destructive'}]}

    def test_risk_destructive_override_refused_by_default(self):
        session, ledger, world = live_session()
        r = session.handle_request('x', plan_override=self._destructive_plan(ledger))
        self.assertFalse(r.ok)
        self.assertEqual(r.nodes[0].status, 'refused')
        self.assertEqual(r.nodes[0].refusal_reason, DESTRUCTIVE_ERROR)
        self.assertTrue(r.refusals)
        self.assertEqual((world.calls, ledger.rev), ([], 1))

    def test_risk_destructive_runs_only_with_allow_destructive(self):
        session, ledger, world = live_session(allow_destructive=True)
        r = session.handle_request('x', plan_override=self._destructive_plan(ledger))
        self.assertTrue(r.ok, [n.to_dict() for n in r.nodes])
        self.assertTrue(r.nodes[0].verified)
        self.assertEqual(world.calls, [DriftCall('launch_app', 'chrome')])
        self.assertFalse(r.nodes[0].undoable)

    def test_allow_destructive_does_not_bypass_text_refusal(self):
        session, ledger, world = live_session(allow_destructive=True)
        r = session.handle_request('delete all my notes')
        self.assertFalse(r.ok)
        self.assertTrue(r.refusals)
        self.assertEqual(world.calls, [])

class PlannerFallbackTests(unittest.TestCase):

    def test_composite_utterance_falls_through_to_tide_plan_v0(self):
        plan, source = plan_request('open chrome and notes, put chrome on the left and notes on the right', STATE, rev=9)
        self.assertEqual(source, 'planner')
        self.assertEqual(validate_plan_dict(plan), [])
        self.assertEqual(plan['rev'], 9)
        self.assertGreaterEqual(len(plan['nodes']), 3)
        self.assertTrue(any((n['deps'] for n in plan['nodes'])))
        self.assertIn('set_window', [n['action']['op'] for n in plan['nodes']])
        self.assertIn('open_app', [n['action']['op'] for n in plan['nodes']])

    def test_state_for_planner_marks_open_apps_and_does_not_mutate(self):
        state = make_state(app='Google Chrome')
        before = copy.deepcopy(state)
        out = state_for_planner(state)
        self.assertEqual(state, before)
        self.assertTrue(out['chrome']['opened'])
        self.assertFalse(out['notes']['opened'])
        self.assertEqual(set(out), {'chrome', 'safari', 'notes', 'calendar', 'mail'})
        state = make_state(app='Calculator')
        state['windows'].append({'id': 'w1', 'app': 'Notes', 'title': 'x', 'bounds': [0, 0, 1, 1], 'focused': False})
        out = state_for_planner(state)
        self.assertTrue(out['notes']['opened'])
        self.assertFalse(out['chrome']['opened'])

    def test_empty_multiapp_world_does_not_look_open(self):
        from tide.world import MultiAppWorld
        out = state_for_planner(MultiAppWorld({}).snapshot().to_dict())
        self.assertFalse(any((v['opened'] for v in out.values())))

    def test_l2_element_ids_missing_from_live_state_are_refused_not_guessed(self):
        plan, source = plan_request('open chrome and search for "tide" in chrome', STATE, rev=1)
        self.assertEqual(source, 'planner')
        self.assertTrue([n for n in plan['nodes'] if n['action'].get('element_id', '').startswith('chrome.')])
        session, ledger, world = live_session()
        r = session.handle_request('x', plan_override={**plan, 'rev': ledger.rev})
        self.assertFalse(r.ok)
        refused = [n for n in r.nodes if n.status == 'refused']
        self.assertTrue(refused, [n.to_dict() for n in r.nodes])
        self.assertTrue(all(('element' in (n.refusal_reason or '') for n in refused)))

class DryRunTests(unittest.TestCase):

    def test_default_session_is_dry_run_and_previews_mappings(self):
        world = FakeWorld()
        session, ledger, _ = live_session(world=world, live=False)
        self.assertFalse(session.live)
        r = session.handle_request('open Calculator and move it left')
        self.assertEqual(r.mode, 'dry-run')
        self.assertTrue(r.ok)
        self.assertEqual([n.status for n in r.nodes], ['dry_run', 'dry_run'])
        for n in r.nodes:
            self.assertTrue(n.ok)
            self.assertFalse(n.verified)
            self.assertTrue(n.drift_calls)
        self.assertEqual(r.nodes[0].drift_calls[0], {'action_type': 'launch_app', 'target': 'Calculator', 'media': 'none'})
        self.assertEqual(r.nodes[1].drift_calls[0]['action_type'], 'window_mgmt')
        self.assertEqual((world.calls, world.box['tick'], ledger.rev), ([], 0, 1))

    def test_dry_run_refuses_destructive_and_does_not_advance_ledger(self):
        session, ledger, world = live_session(live=False)
        r = session.handle_request('delete all my notes')
        self.assertFalse(r.ok)
        self.assertTrue(r.refusals)
        self.assertEqual(world.calls, [])
        session.handle_request('open Calculator')
        session.handle_request('scroll down')
        self.assertEqual(ledger.rev, 1)
        self.assertEqual(ledger.events(0)[-1]['cause'], 'external')

class LiveLoopTests(unittest.TestCase):

    def test_live_type_verified_ledger_cause_and_undo(self):
        session, ledger, world = live_session()
        r = session.handle_request('type hello')
        self.assertTrue(r.ok, [n.to_dict() for n in r.nodes])
        self.assertEqual((r.mode, r.planner_source), ('live', 'l0'))
        self.assertTrue(r.nodes[0].verified)
        self.assertEqual(r.nodes[0].status, 'ok')
        self.assertEqual(world.box['text'], 'hello')
        self.assertEqual(world.calls[0], DriftCall('keystroke', 'type:hello'))
        self.assertEqual(ledger.rev, 2)
        ev = ledger.events(0)[-1]
        self.assertEqual((ev['cause'], ev['source']), ('action:type', 'action'))
        self.assertEqual((r.rev_after, r.undo_stack), (2, ['type']))
        self.assertTrue(r.nodes[0].undoable)
        u = session.undo_last()
        self.assertIsInstance(u, TurnReceipt)
        self.assertTrue(u.ok, [n.to_dict() for n in u.nodes])
        self.assertEqual((u.mode, u.planner_source), ('live', 'undo'))
        self.assertEqual(world.calls[-1], DriftCall('keystroke', 'undo'))
        self.assertTrue(u.nodes[0].verified)
        self.assertEqual(ledger.rev, 3)
        self.assertEqual(ledger.events(0)[-1]['cause'], 'action:undo')
        self.assertEqual((world.box['text'], session.undo_stack), ('hell', []))

    def test_undo_with_empty_stack_returns_none(self):
        session, ledger, world = live_session()
        self.assertIsNone(session.undo_last())

    def test_open_app_then_set_window_is_verified_twice(self):
        session, ledger, world = live_session()
        r = session.handle_request('open Calculator and move it left')
        self.assertTrue(r.ok, [n.to_dict() for n in r.nodes])
        self.assertEqual([n.status for n in r.nodes], ['ok', 'ok'])
        self.assertEqual((world.box['app'], world.box['placement']), ('Calculator', 'left'))
        self.assertEqual(ledger.rev, 3)
        self.assertEqual([e['cause'] for e in ledger.events(0)][-2:], ['action:open_calculator', 'action:window_left'])
        self.assertEqual(session.undo_stack, ['window_left'])

    def test_receipt_is_serializable_and_hash_chain(self):
        session, ledger, world = live_session()
        r = session.handle_request('type hi')
        d = r.to_dict()
        self.assertEqual((d['schema'], d['mode']), (RECEIPT_SCHEMA, 'live'))
        self.assertEqual(RECEIPT_SCHEMA, 'tide.receipt.v0')
        self.assertIsInstance(d['nodes'][0], dict)
        self.assertTrue(set(NodeReceipt(id='x', op='type').to_dict()) >= {'id', 'op', 'risk', 'key', 'status', 'ok', 'verified', 'effect', 'error', 'refusal_reason', 'drift_calls', 'before_hash', 'after_hash', 'rev', 'elapsed_ms', 'undoable'})
        json.dumps(d)
        n = r.nodes[0]
        self.assertEqual(n.before_hash, state_digest(ledger.snapshot(r.rev_before)))
        self.assertEqual(n.after_hash, state_digest(ledger.snapshot()))
        self.assertNotEqual(n.before_hash, n.after_hash)

class StaleTests(unittest.TestCase):

    def test_external_snapshot_between_planning_and_dispatch_refuses(self):
        session, ledger, world = live_session()
        plan, source = plan_request('open Chrome', ledger.snapshot(), rev=ledger.rev)
        self.assertEqual(source, 'l0')
        world.box.update(tick=99, app='safari')
        ledger.ingest_snapshot(world.snapshot(), source='ax', what='changed', cause='external')
        r = session.handle_request('open Chrome', plan_override=plan)
        self.assertFalse(r.ok)
        self.assertEqual(r.nodes[0].status, 'refused')
        self.assertIn('stale', (r.nodes[0].refusal_reason or '').lower())
        self.assertEqual((world.calls, ledger.rev), ([], 2))

    def test_last_moment_move_between_observation_and_dispatch_refuses(self):
        session, ledger, world = live_session()
        original = __import__('tide.live', fromlist=['map_action']).map_action

        def sneaky(action, state=None):
            if world.box['tick'] == 0:
                world.box['tick'] = 77
                ledger.ingest_snapshot(world.snapshot(), source='ax', what='changed', cause='external')
            return original(action, state)
        with mock.patch('tide.live.map_action', side_effect=sneaky):
            r = session.handle_request('open Calculator')
        self.assertFalse(r.ok)
        self.assertEqual(r.nodes[0].status, 'refused')
        self.assertIn('stale', (r.nodes[0].refusal_reason or '').lower())
        self.assertEqual(world.calls, [])

    def test_check_rev_false_allows_override(self):
        session, ledger, world = live_session(check_rev=False)
        plan, _ = plan_request('open Chrome', ledger.snapshot(), rev=ledger.rev)
        world.box['tick'] = 99
        ledger.ingest_snapshot(world.snapshot(), source='ax', what='changed', cause='external')
        r = session.handle_request('open Chrome', plan_override=plan)
        self.assertTrue(r.ok)
        self.assertEqual(world.box['app'], 'Chrome')

class LoopGuardTests(unittest.TestCase):

    def _noop_plan(self, rev):
        return {'schema': PLAN_SCHEMA, 'rev': rev, 'nodes': [{'id': 'n1', 'action': {'op': 'open_app', 'app': 'notes'}, 'deps': [], 'key': 'notes', 'risk': 'read', 'expect': {'eq': ['app', 'notes']}}]}

    def test_repeated_noop_is_refused_with_loop_error(self):
        session, ledger, world = live_session()
        plan = self._noop_plan(ledger.rev)
        r1 = session.handle_request('x', plan_override=plan)
        self.assertTrue(r1.ok, [n.to_dict() for n in r1.nodes])
        self.assertTrue(r1.nodes[0].verified)
        self.assertEqual(ledger.rev, 1)
        r2 = session.handle_request('x', plan_override=plan)
        self.assertFalse(r2.ok)
        self.assertEqual((r2.nodes[0].status, r2.nodes[0].refusal_reason), ('refused', LOOP_ERROR))
        self.assertEqual(len(world.calls), 1)

    def test_loop_guard_can_be_disabled(self):
        session, ledger, world = live_session(loop_guard=False)
        plan = self._noop_plan(ledger.rev)
        session.handle_request('x', plan_override=plan)
        r2 = session.handle_request('x', plan_override=plan)
        self.assertTrue(r2.ok, [n.to_dict() for n in r2.nodes])
        self.assertEqual(len(world.calls), 2)

class StreamUnitTests(unittest.TestCase):

    def test_chunk_roundtrip_load_and_sample(self):
        c = TranscriptChunk(70, 'open Calculator', False, 'u1', 0.9)
        self.assertEqual(TranscriptChunk.from_dict(c.to_dict()), c)
        with self.assertRaises(ValueError):
            TranscriptChunk.from_dict({'t_ms': 0, 'final': True})
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 't.jsonl'
            p.write_text('# comment\n\n{"t_ms": 20, "text": "b"}\n{"t_ms": 10, "text": "a"}\n')
            chunks = load_transcript_jsonl(p)
            self.assertEqual([c.text for c in chunks], ['a', 'b'])
            self.assertTrue(all((c.final for c in chunks)))
        chunks = load_transcript_jsonl(SAMPLE)
        self.assertEqual(len(chunks), 5)
        self.assertEqual([c.utterance_id for c in chunks], ['u1', 'u1', 'u1', 'u2', 'u3'])
        self.assertEqual([c.final for c in chunks], [False, False, True, True, True])
        self.assertLess(SAMPLE.stat().st_size, 1500)

    def test_replay_is_immediate_by_default_and_paced_when_realtime(self):
        chunks = [TranscriptChunk(0, 'a'), TranscriptChunk(20, 'b'), TranscriptChunk(40, 'c')]
        t0 = time.perf_counter()
        self.assertEqual([c.text for c in replay_chunks(chunks)], ['a', 'b', 'c'])
        self.assertLess(time.perf_counter() - t0, 0.1)
        with mock.patch('tide.stream.time.sleep') as sl:
            list(replay_chunks(chunks, realtime=True, speed=2.0))
        self.assertEqual([round(c.args[0], 4) for c in sl.call_args_list], [0.01, 0.01])
        with self.assertRaises(ValueError):
            list(replay_chunks(chunks, realtime=True, speed=0))

    def test_partial_is_a_read_only_hypothesis_and_final_counts_partials(self):
        buf = StreamIntentBuffer()
        seen = []

        def plan_fn(text, state):
            seen.append(text)
            return ({'schema': PLAN_SCHEMA, 'nodes': []}, 'l0')
        res = buf.feed(TranscriptChunk(0, 'open Calc', False, 'u1'), STATE, plan_fn=plan_fn)
        self.assertEqual(res['kind'], 'partial')
        self.assertEqual((res['utterance_id'], res['text'], res['source']), ('u1', 'open Calc', 'l0'))
        self.assertIn('hypothesis_plan', res)
        self.assertGreaterEqual(res['infer_ms'], 0.0)
        self.assertEqual(seen, ['open Calc'])
        self.assertEqual(buf.last_hypothesis, {'schema': PLAN_SCHEMA, 'nodes': []})
        buf.feed(TranscriptChunk(10, 'open Calc', False, 'u1'), STATE, plan_fn=plan_fn)
        t_before = time.perf_counter()
        res = buf.feed(TranscriptChunk(20, 'open Calculator', True, 'u1'), STATE, plan_fn=plan_fn)
        self.assertEqual((res['kind'], res['partials_seen']), ('final', 2))
        self.assertGreaterEqual(res['end_of_speech_t0'], t_before)
        self.assertLessEqual(res['end_of_speech_t0'], time.perf_counter())
        self.assertIsNone(buf.last_hypothesis)
        self.assertEqual(buf.partials_seen('u1'), 0)

    def test_barge_in_and_explicit_interrupt(self):
        buf = StreamIntentBuffer()
        epoch = CancelEpoch()
        old_token = epoch.token()
        buf.mark_in_flight('u1')
        res = buf.feed(TranscriptChunk(5, 'undo', True, 'u2'), STATE, plan_fn=lambda t, s: None, cancel_epoch=epoch)
        self.assertTrue(res.get('barge_in'))
        self.assertEqual(epoch.epoch, 1)
        self.assertTrue(old_token())
        buf = StreamIntentBuffer()
        epoch = CancelEpoch()
        buf.feed(TranscriptChunk(0, 'open', False, 'u1'), STATE, plan_fn=lambda t, s: None)
        self.assertEqual(buf.interrupt(epoch), 1)
        self.assertIsNone(buf.last_hypothesis)
        self.assertEqual(buf.partials_seen('u1'), 0)

class StreamingReplayTests(unittest.TestCase):

    def test_sample_replay_partials_never_dispatch_and_six_clocks_are_recorded(self):
        session, ledger, world = live_session()
        receipts = []
        for c in load_transcript_jsonl(SAMPLE):
            calls_before = len(world.calls)
            res = session.handle_chunk(c)
            if not c.final:
                self.assertIsInstance(res, dict)
                self.assertEqual(res['kind'], 'partial')
                self.assertIn('hypothesis_plan', res)
                self.assertEqual(len(world.calls), calls_before)
            else:
                self.assertIsInstance(res, TurnReceipt)
                receipts.append(res)
        self.assertEqual(len(receipts), 3)
        self.assertEqual(receipts[0].partials_seen, 2)
        self.assertEqual([r.planner_source for r in receipts], ['l0', 'planner', 'refusal'])
        self.assertTrue(receipts[0].ok, [n.to_dict() for n in receipts[0].nodes])
        self.assertFalse(receipts[2].ok)
        self.assertTrue(receipts[2].refusals)
        for r in receipts:
            self.assertIsNotNone(r.end_of_speech_to_first_effect_ms)
            self.assertGreaterEqual(r.end_of_speech_to_first_effect_ms, 0.0)
            names = [e['name'] for e in r.clock['events']]
            for phase in PHASES:
                self.assertIn(phase + '.start', names)
                self.assertIn(phase + '.end', names)
            self.assertIn('summary', r.clock)
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / 'traces.jsonl'
            n = session.export_traces(path)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(n, len(rows))
            self.assertEqual(sum((1 for r in rows if r['kind'] == 'receipt')), 3)
            self.assertTrue(all((r['kind'] in ('receipt', 'clock_event') for r in rows)))
            self.assertEqual([r for r in rows if r['kind'] == 'receipt'][0]['schema'], RECEIPT_SCHEMA)
            self.assertTrue(all(('turn_id' in r for r in rows)))

    def test_run_transcript_returns_one_receipt_per_final(self):
        session, ledger, world = live_session()
        receipts = session.run_transcript(load_transcript_jsonl(SAMPLE))
        self.assertEqual(len(receipts), 3)
        self.assertEqual(receipts[0].utterance, 'open Calculator and move it left')
        self.assertGreaterEqual(len(world.calls), 1)

class BargeInTests(unittest.TestCase):

    def test_interrupt_mid_execution_cancels_remaining_queued_nodes(self):
        session, ledger, world = live_session()
        plan = {'schema': PLAN_SCHEMA, 'rev': ledger.rev, 'nodes': [{'id': 'w1', 'action': {'op': 'wait', 'ms': 120}, 'deps': [], 'key': None, 'risk': 'reversible'}, {'id': 'w2', 'action': {'op': 'wait', 'ms': 120}, 'deps': ['w1'], 'key': None, 'risk': 'reversible'}, {'id': 'w3', 'action': {'op': 'wait', 'ms': 120}, 'deps': ['w2'], 'key': None, 'risk': 'reversible'}]}

        epoch = session.cancel_epoch
        original = epoch.token
        calls = [0]

        def token():
            base = original()

            def check():
                calls[0] += 1
                if calls[0] >= 3:  # w1 has run; the loop is about to queue w2
                    session.interrupt()
                    return True
                return base()
            return check

        epoch.token = token
        r = session.handle_request('x', plan_override=plan)
        self.assertTrue(r.cancelled)
        self.assertFalse(r.ok)
        self.assertEqual([n.status for n in r.nodes], ['ok', 'cancelled', 'cancelled'])
        self.assertEqual(world.calls, [])
        self.assertEqual(r.epoch, 0)
        self.assertGreaterEqual(session.cancel_epoch.epoch, 1)

    def test_second_final_bumps_epoch_and_interrupt_returns_new_epoch(self):
        session, ledger, world = live_session()
        session.buffer.mark_in_flight('u1')
        epoch_before = session.cancel_epoch.epoch
        res = session.buffer.feed(TranscriptChunk(50, 'undo', True, 'u2'), ledger.snapshot(), plan_fn=session._plan_hypothesis, cancel_epoch=session.cancel_epoch)
        self.assertTrue(res.get('barge_in'))
        self.assertEqual(session.cancel_epoch.epoch, epoch_before + 1)
        self.assertEqual(session.interrupt(), 2)
        self.assertEqual(session.interrupt(), 3)

class CliTests(unittest.TestCase):

    def test_cli_sim_replay_writes_valid_jsonl_and_exits_zero(self):
        with tempfile.TemporaryDirectory() as td:
            trace = pathlib.Path(td) / 'trace.jsonl'
            events = pathlib.Path(td) / 'events.jsonl'
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(['--replay', str(SAMPLE), '--sim', '--trace', str(trace), '--events', str(events)])
            self.assertEqual(rc, 0, buf.getvalue()[-2000:])
            summary = json.loads(buf.getvalue())
            self.assertEqual((summary['mode'], summary['turns']), ('dry-run', 3))
            trace_rows = [json.loads(x) for x in trace.read_text().splitlines()]
            self.assertTrue(any((r['kind'] == 'receipt' for r in trace_rows)))
            self.assertTrue(all(('turn_id' in r for r in trace_rows)))
            event_rows = [json.loads(x) for x in events.read_text().splitlines()]
            self.assertTrue(all(('cause' in r for r in event_rows)))
            self.assertEqual(summary['trace_lines'], len(trace_rows))
            self.assertEqual(summary['receipts'][2]['planner_source'], 'refusal')

    def test_cli_single_request_and_live_boundary(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(['--request', 'open Calculator', '--sim'])
        self.assertEqual(rc, 0)
        summary = json.loads(buf.getvalue())
        self.assertEqual((summary['turns'], summary['mode']), (1, 'dry-run'))
        for argv in (['--request', 'open Calculator', '--sim', '--live'], ['--request', 'open Calculator', '--live']):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    main(argv)
            self.assertEqual(cm.exception.code, 2)

    def test_lazy_exports(self):
        import tide
        self.assertIs(tide.LiveSession, LiveSession)
        self.assertIs(tide.TurnReceipt, TurnReceipt)
        self.assertIs(tide.plan_request, plan_request)
        self.assertIs(tide.StreamIntentBuffer, StreamIntentBuffer)
        self.assertIn('LiveSession', tide.__all__)
        self.assertIn('StreamIntentBuffer', tide.__all__)
if __name__ == '__main__':
    unittest.main()
