"""tide.live — the end-to-end live loop: transcript -> plan -> Drift -> ledger.

Round 3 of docs/V2_FULL_CONTROL.md.  Pure stdlib at import time (PyObjC and the
Drift checkout are only touched when a live engine actually runs).

    utterance / transcript chunk
        -> detect_destructive_intent       (refuse before anything moves)
        -> plan_l0  (grounded single/two-clause parser on tide.state.v0)
        -> tide-plan-v0 L2 planner (validated tide.plan.v0 DAG)
        -> DriftLedgerExecutor on run_plan (guards + six clocks)
        -> DriftEngine -> Drift -> read-back snapshot -> Ledger.ingest_snapshot
        -> TurnReceipt (tide.receipt.v0) + Clock JSONL + undo stack

Safety: dry-run is the default, ``type`` never presses Enter by itself, every
action passes validate_action (no raw coordinates), destructive asks are
refused with zero dispatch unless a *plan* node is explicitly labelled
destructive and the caller opted in with ``allow_destructive``.
"""
from __future__ import annotations
import argparse
import copy
import json
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from .drift_engine import DriftEngine, map_action
from .executor import DESTRUCTIVE_ERROR, LOOP_ERROR, VERIFIER_ERROR
from .ledger import Ledger
from .protocol import PLAN_SCHEMA, RECEIPT_SCHEMA, Outcome, digest, state_digest, validate_plan_dict
from .schedule import CancelEpoch, Node, NodeResult, plan_from_dict, run_plan
from .stream import StreamIntentBuffer, TranscriptChunk, load_transcript_jsonl, replay_chunks
from .timeline import Clock
from .speak import SPEAK_MODES, SpeechController, SpeechPolicy, build_speech_controller
from .verifier import VERIFIER_MODES
__all__ = ['RECEIPT_SCHEMA', 'detect_destructive_intent', 'state_for_planner', 'plan_l0', 'plan_request', 'NodeReceipt', 'TurnReceipt', 'DriftLedgerExecutor', 'LiveSession', 'main']
_PLANNER_APPS = ('chrome', 'safari', 'notes', 'calendar', 'mail')
_QUOTED_RE = re.compile('"[^"]*"|\\\'[^\\\']*\\\'')
_DESTRUCTIVE_RULES: tuple[tuple[re.Pattern[str], str], ...] = ((re.compile('\\b(delete|deleting|remove|removing|erase|erasing|trash|trashing|wipe|wiping|discard|destroy|destroying)\\b', re.IGNORECASE), 'delete/trash requires explicit confirmation'), (re.compile('\\b(send|sending|post|posting|publish|publishing|tweet|tweeting|submit|submitting|reply|replying|forward|forwarding|share|sharing)\\b', re.IGNORECASE), 'sending/posting requires explicit confirmation'), (re.compile('^(?:please\\s+)?(?:email|mail|text|message|dm)\\b', re.IGNORECASE), 'sending a message requires explicit confirmation'), (re.compile('\\b(buy|buying|purchase|purchasing|checkout|check\\s+out|pay|paying|order|ordering|subscribe|subscribing)\\b', re.IGNORECASE), 'buying/checkout requires explicit confirmation'), (re.compile('\\b(quit|quitting|kill|killing|terminate|force\\s+quit)\\b', re.IGNORECASE), 'quitting an app requires explicit confirmation'), (re.compile('\\b(shut\\s*down|shutdown|reboot|rebooting|restart|restarting|log\\s*out|logout|sign\\s*out|power\\s+off)\\b', re.IGNORECASE), 'system power changes require explicit confirmation'), (re.compile('\\b(rm\\s+-[a-z]*[rf]|sudo|mkfs|dd\\s+if=|chmod|chown|pkill|killall|diskutil\\s+erase|curl\\s+[^|]+\\|\\s*(?:sh|bash))\\b', re.IGNORECASE), 'destructive shell command requires explicit confirmation'))

def detect_destructive_intent(text: str) -> str | None:
    if not text:
        return None
    stripped = _QUOTED_RE.sub(' ', text)
    for pattern, label in _DESTRUCTIVE_RULES:
        if pattern.search(stripped):
            return f'destructive intent detected: {label}'
    return None

def _planner_app(name) -> str | None:
    s = str(name or '').strip().lower()
    if not s:
        return None
    if s in _PLANNER_APPS:
        return s
    if 'chrome' in s:
        return 'chrome'
    if 'safari' in s:
        return 'safari'
    if 'notes' in s:
        return 'notes'
    if 'calendar' in s or s == 'ical':
        return 'calendar'
    if 'mail' in s:
        return 'mail'
    return None

def state_for_planner(state: dict) -> dict:
    state = state if isinstance(state, dict) else {}
    out: dict = {}
    for app in _PLANNER_APPS:
        sub = state.get(app)
        if isinstance(sub, dict) and any((k in sub for k in ('opened', 'page', 'placement', 'query', 'scroll'))):
            item = {'opened': bool(sub.get('opened', False))}
            for k in ('page', 'placement'):
                if k in sub:
                    item[k] = sub[k]
            out[app] = item
    names: list = []
    if state.get('window') is not None:
        names.append(state.get('app'))
    for w in state.get('windows') or []:
        if isinstance(w, dict):
            names.append(w.get('app'))
    for nm in names:
        app = _planner_app(nm)
        if app is not None:
            out.setdefault(app, {'opened': False})['opened'] = True
    for app in _PLANNER_APPS:
        out.setdefault(app, {'opened': False})
    return out

def _node(nid: str, action: dict, *, deps=(), key=None, risk='reversible', expect=None) -> dict:
    return {'id': nid, 'action': action, 'deps': list(deps), 'key': key, 'optional': False, 'risk': risk, 'expect': expect}

def _plan_dict(nodes: list[dict], *, rev: int | None=None, confidence: float=1.0, notes: str | None=None) -> dict:
    plan: dict = {'schema': PLAN_SCHEMA, 'nodes': nodes, 'confidence': round(float(confidence), 4)}
    if rev is not None:
        plan['rev'] = int(rev)
    if notes:
        plan['notes'] = notes
    errs = validate_plan_dict(plan)
    if errs:
        raise ValueError('invalid plan: ' + '; '.join(errs))
    return plan

def _ask_plan(question: str, *, rev: int | None=None, notes: str | None=None) -> dict:
    node = _node('ask', {'op': 'ask', 'question': question}, risk='read', expect=None)
    return _plan_dict([node], rev=rev, confidence=0.0, notes=notes)

def _slug(s, limit: int=24) -> str:
    out = re.sub('[^a-z0-9]+', '_', str(s or '').lower()).strip('_')
    return out[:limit] or 'x'

class _NodeIds:

    def __init__(self) -> None:
        self.used: set[str] = set()

    def make(self, base: str) -> str:
        base = _slug(base)
        cand = base
        k = 2
        while cand in self.used:
            cand = f'{base}_{k}'
            k += 1
        self.used.add(cand)
        return cand

def _split_l0_clauses(text: str) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        m = re.match('\\s+(?:and|then)\\s+', text[i:], re.IGNORECASE)
        if m:
            out.append(''.join(buf).strip())
            buf = []
            i += m.end()
            continue
        buf.append(ch)
        i += 1
    out.append(''.join(buf).strip())
    return [c for c in out if c]

def _strip_quotes(s: str) -> str:
    s = (s or '').strip()
    if len(s) >= 2 and s[0] == s[-1] and (s[0] in ('"', "'")):
        return s[1:-1]
    return s

def _clean_app_name(text: str) -> str:
    s = _strip_quotes(text).strip().strip(' .,!?')
    s = re.sub('^(?:the|my)\\s+', '', s, flags=re.IGNORECASE)
    s = re.sub('\\s+(?:app|application|window)$', '', s, flags=re.IGNORECASE)
    return s.strip()

def _norm_where(word: str) -> str:
    w = word.strip().lower()
    if w in ('maximize', 'maximise'):
        return 'fill'
    if w == 'centre':
        return 'center'
    return w
_OPEN_RE = re.compile('^(?:please\\s+)?(?:open|launch|start)\\s+(?P<app>.+?)\\s*$', re.I)
_FOCUS_RE = re.compile('^(?:please\\s+)?(?:focus(?:\\s+on)?|switch\\s+to)\\s+(?P<app>.+?)\\s*$', re.I)
_SCROLL_RE = re.compile('^(?:please\\s+)?scroll\\s+(?P<dir>up|down)(?:\\s+(?:by\\s+)?(?P<amount>\\d+))?$', re.I)
_TYPE_RE = re.compile('^(?:please\\s+)?type\\s+(?P<text>.+)$', re.I)
_PRESS_RE = re.compile('^(?:please\\s+)?press\\s+(?:the\\s+)?(?P<key>enter|return|escape|esc|tab|space|backspace)(?:\\s+key)?$', re.I)
_CLICK_RE = re.compile('^(?:please\\s+)?click\\s+(?:on\\s+)?(?P<target>.+?)\\s*$', re.I)
_SET_RE = re.compile("^(?:please\\s+)?(?:move|put|tile|snap|place)\\s+(?:(?P<app>[a-z0-9][a-z0-9 .'\\-]*?)\\s+)?(?:(?:on|to|at|into|in)\\s+)?(?:the\\s+)?(?P<where>top-left|top-right|bottom-left|bottom-right|left|right|fill|maximize|center)(?:\\s+(?:side|half|screen))?$", re.I)
_MAX_RE = re.compile('^(?:please\\s+)?(?P<where>maximize|fill|center|centre)(?:\\s+(?P<app>.+?))?$', re.I)

def _type_payload(raw: str) -> str | None:
    raw = raw.strip()
    if not raw:
        return None
    if raw[0] in ('"', "'"):
        q = raw[0]
        end = raw.find(q, 1)
        if end == -1:
            return None
        if raw[end + 1:].strip():
            return None
        return raw[1:end]
    return raw

def _set_app_token(raw: str | None) -> str | None:
    if raw is None:
        return None
    t = _strip_quotes(raw).strip()
    low = t.lower()
    if not low:
        return None
    if low in ('it', 'this', 'that', 'window', 'the window', 'the current window', 'current window', 'this window', 'that window', 'the app', 'the active window'):
        return None
    return _clean_app_name(t) or None

def _click_refusal(target: str, reason: str, ids: _NodeIds) -> list[dict]:
    return [_node(ids.make('ask'), {'op': 'ask', 'question': reason}, risk='read')]

def _parse_click(clause: str, state: dict, ids: _NodeIds, ctx: dict) -> list[dict] | None:
    m = _CLICK_RE.match(clause)
    if not m:
        return None
    target = _strip_quotes(m.group('target')).strip()
    if not target:
        return None
    tl = target.lower()
    elements = [e for e in state.get('elements') or [] if isinstance(e, dict)]

    def label(e: dict) -> str:
        return str(e.get('label', '') or '').strip()
    exact = [e for e in elements if label(e).lower() == tl]
    if len(exact) == 1:
        matched = exact[0]
    elif len(exact) > 1:
        names = ', '.join((repr(label(e)) for e in exact[:5]))
        return _click_refusal(target, f'Click target {target!r} is ambiguous: {len(exact)} elements match {names}. Which one should I click?', ids)
    else:
        subs = [e for e in elements if tl in label(e).lower()]
        if len(subs) == 0:
            return _click_refusal(target, f'No element matching {target!r} is in the current state. Which element should I click?', ids)
        if len(subs) > 1:
            names = ', '.join((repr(label(e)) for e in subs[:5]))
            return _click_refusal(target, f'Click target {target!r} is ambiguous: it matches {names}. Which one should I click?', ids)
        matched = subs[0]
    if matched.get('secure'):
        return _click_refusal(target, f'Element {label(matched)!r} is a secure field; clicking it is not allowed. I did not click anything.', ids)
    if matched.get('enabled') is False:
        return _click_refusal(target, f'Element {label(matched)!r} is disabled; clicking it is not allowed. I did not click anything.', ids)
    eid = str(matched.get('id') or '')
    if not eid:
        return _click_refusal(target, f'Element {label(matched)!r} has no id.', ids)
    nid = ids.make('click_' + target)
    return [_node(nid, {'op': 'click', 'element_id': eid}, risk='read', key=_app_key(state.get('app')))]

def _app_key(app) -> str | None:
    s = str(app or '').strip().lower()
    return s or None

def _set_window_nodes(raw_app: str | None, where: str, state: dict, ids: _NodeIds, ctx: dict) -> list[dict]:
    app = _set_app_token(raw_app)
    last_app = ctx.get('last_app')
    last_node = ctx.get('last_app_node')
    nodes: list[dict] = []
    dep: str | None = None
    if app and (not last_app or app.lower() != last_app.lower()):
        fid = ids.make('focus_' + app)
        nodes.append(_node(fid, {'op': 'focus_window', 'app': app}, risk='read', key=app.lower()))
        ctx['last_app'] = app
        ctx['last_app_node'] = fid
        dep = fid
    elif last_node is not None:
        dep = last_node
    key = _app_key(app or ctx.get('last_app') or state.get('app'))
    wid = ids.make('window_' + where)
    nodes.append(_node(wid, {'op': 'set_window', 'where': where}, deps=[dep] if dep else [], key=key, risk='reversible'))
    return nodes

def _parse_l0_clause(clause: str, state: dict, ids: _NodeIds, ctx: dict) -> list[dict] | None:
    c = clause.strip().strip(' .,!?').strip()
    if not c:
        return None
    low = c.lower()
    m = _OPEN_RE.match(c)
    if m:
        app = _clean_app_name(m.group('app'))
        if not app:
            return None
        nid = ids.make('open_' + app)
        ctx['last_app'] = app
        ctx['last_app_node'] = nid
        return [_node(nid, {'op': 'open_app', 'app': app}, risk='read', key=app.lower())]
    m = _FOCUS_RE.match(c)
    if m:
        app = _clean_app_name(m.group('app'))
        if not app:
            return None
        nid = ids.make('focus_' + app)
        ctx['last_app'] = app
        ctx['last_app_node'] = nid
        return [_node(nid, {'op': 'focus_window', 'app': app}, risk='read', key=app.lower())]
    m = _SCROLL_RE.match(c)
    if m:
        amount = int(m.group('amount')) if m.group('amount') is not None else 2
        amount = max(1, min(50, amount))
        nid = ids.make('scroll_' + m.group('dir').lower())
        return [_node(nid, {'op': 'scroll', 'direction': m.group('dir').lower(), 'amount': amount}, risk='read', key=_app_key(state.get('app')))]
    m = _TYPE_RE.match(c)
    if m:
        text = _type_payload(m.group('text'))
        if not text:
            return None
        action = {'op': 'type', 'text': text}
        last_app = ctx.get('last_app')
        if last_app:
            prefix = str(last_app).strip().lower() + '.'
            for el in state.get('elements') or []:
                if not isinstance(el, dict):
                    continue
                eid = str(el.get('id') or '')
                if (
                    eid.lower().startswith(prefix)
                    and el.get('role') == 'textbox'
                    and el.get('enabled') is not False
                    and not el.get('secure')
                ):
                    action['element_id'] = eid
                    break
        return [_node(ids.make('type'), action, risk='reversible', key=_app_key(state.get('app')))]
    m = _PRESS_RE.match(c)
    if m:
        key = m.group('key').lower()
        return [_node(ids.make('press_' + key), {'op': 'press', 'key': key}, risk='reversible', key=_app_key(state.get('app')))]
    if low in ('undo', 'undo that', 'undo it', 'undo last'):
        return [_node(ids.make('undo'), {'op': 'undo'}, risk='reversible', key=_app_key(state.get('app')))]
    if low.startswith('click ') or low.startswith('click\t'):
        parsed = _parse_click(c, state, ids, ctx)
        if parsed is not None:
            return parsed
    m = _SET_RE.match(c)
    if m:
        where = _norm_where(m.group('where'))
        return _set_window_nodes(m.group('app'), where, state, ids, ctx)
    m = _MAX_RE.match(c)
    if m:
        where = _norm_where(m.group('where'))
        return _set_window_nodes(m.group('app'), where, state, ids, ctx)
    return None

def plan_l0(utterance: str, state: dict, *, rev: int | None=None) -> dict | None:
    text = (utterance or '').strip()
    if not text:
        return None
    clauses = _split_l0_clauses(text)
    if not clauses or len(clauses) > 2:
        return None
    ids = _NodeIds()
    ctx: dict = {'last_app': None, 'last_app_node': None}
    nodes: list[dict] = []
    prev: str | None = None
    for clause in clauses:
        made = _parse_l0_clause(clause, state, ids, ctx)
        if made is None:
            return None
        first = made[0]
        if prev is not None and prev not in first['deps']:
            first['deps'] = [prev] + list(first['deps'])
        nodes.extend(made)
        prev = made[-1]['id']
    if not nodes:
        return None
    return _plan_dict(nodes, rev=rev, confidence=1.0, notes='l0 grounded parser')
_DEFAULT_PLANNER = None

def _default_planner():
    global _DEFAULT_PLANNER
    if _DEFAULT_PLANNER is None:
        from .planner import Planner
        _DEFAULT_PLANNER = Planner.load()
    return _DEFAULT_PLANNER

def plan_request(utterance: str, state: dict, *, rev: int | None=None, planner=None, gate=None, ledger_ctx=None) -> tuple[dict, str]:
    text = (utterance or '').strip()
    if not text:
        return (_ask_plan("I didn't catch a request. What should I do?", rev=rev, notes='empty utterance'), 'refusal')
    reason = detect_destructive_intent(text)
    if reason is not None:
        return (_ask_plan(f'{reason}. I did not do anything. State exactly what you want and confirm it explicitly first.', rev=rev, notes='destructive intent refusal'), 'refusal')
    plan = plan_l0(text, state, rev=rev)
    if plan is not None:
        errs = validate_plan_dict(plan)
        if not errs:
            return (plan, 'l0')
    if gate is not None:
        try:
            decision = gate.decide(text, state, ledger_ctx=ledger_ctx)
        except Exception:
            decision = None
        if decision is not None and not decision.abstained:
            action = decision.action if isinstance(decision.action, dict) else None
            if action is not None and action.get('op') not in ('ask', 'done'):
                app_key = None
                eid = action.get('element_id')
                if isinstance(eid, str) and '.' in eid:
                    app_key = eid.split('.', 1)[0].lower()
                elif action.get('op') in ('open_app', 'focus_window'):
                    app_key = str(action.get('app') or '').strip().lower() or None
                else:
                    app_key = _app_key(state.get('app'))
                node = _node('gate_v1', copy.deepcopy(action), risk='reversible', key=app_key)
                try:
                    gate_plan = _plan_dict(
                        [node], rev=rev, confidence=float(decision.confidence),
                        notes='gate_v1 candidate gate')
                    gate_plan['planner_source'] = 'gate_v1'
                    gate_plan['gate_confidence'] = round(float(decision.confidence), 6)
                    gate_plan['gate_margin'] = round(float(decision.margin), 6)
                    errs = validate_plan_dict(gate_plan)
                except Exception:
                    errs = ['gate plan construction failed']
                if not errs:
                    return (gate_plan, 'gate_v1')
        if planner is None:
            return (_ask_plan('I am not confident enough to act on that. What should I do?', rev=rev, notes='gate_v1 abstention'), 'refusal')
    try:
        pl = planner if planner is not None else _default_planner()
        if bool(getattr(pl, 'supports_ledger_ctx', False)):
            # additive round-10 path: pass the raw tide.state.v0 snapshot and the
            # captured LedgerContext (delta/key_revs/events/transitions) to the
            # ledger-grounded planner; its planner_source names the model.
            plan = pl.plan(text, state, ledger_ctx=ledger_ctx)
        else:
            plan = pl.plan(text, state_for_planner(state))
        source = 'planner'
        if isinstance(plan, dict):
            plan = dict(plan)
            if rev is not None:
                plan['rev'] = int(rev)
            if plan.get('planner_source'):
                source = str(plan['planner_source'])
        errs = validate_plan_dict(plan)
        if errs:
            raise ValueError('; '.join(errs))
        return (plan, source)
    except Exception as e:
        return (_ask_plan(f'I could not build a valid plan for that request ({type(e).__name__}: {e}). What should I do?', rev=rev, notes='planner refusal'), 'refusal')

@dataclass
class NodeReceipt:
    id: str
    op: str
    risk: str = 'reversible'
    key: str | None = None
    status: str = 'error'
    ok: bool = False
    verified: bool = False
    effect: str = ''
    error: str | None = None
    refusal_reason: str | None = None
    drift_calls: list = field(default_factory=list)
    before_hash: str = ''
    after_hash: str = ''
    rev: int | None = None
    elapsed_ms: float = 0.0
    undoable: bool = False
    speculated: bool = False
    verifier: dict | None = None

    def to_dict(self) -> dict:
        out = {'id': self.id, 'op': self.op, 'risk': self.risk, 'key': self.key, 'status': self.status, 'ok': bool(self.ok), 'verified': bool(self.verified), 'effect': self.effect, 'error': self.error, 'refusal_reason': self.refusal_reason, 'drift_calls': list(self.drift_calls), 'before_hash': self.before_hash, 'after_hash': self.after_hash, 'rev': self.rev, 'elapsed_ms': round(float(self.elapsed_ms), 3), 'undoable': bool(self.undoable)}
        if self.speculated:
            out['speculated'] = True
        if self.verifier is not None:
            out['verifier'] = self.verifier
        return out

@dataclass
class TurnReceipt:
    schema: str = RECEIPT_SCHEMA
    turn_id: str = ''
    utterance: str = ''
    mode: str = 'dry-run'
    epoch: int = 0
    cancelled: bool = False
    ok: bool = False
    rev_before: int = 0
    rev_after: int = 0
    planner_source: str = ''
    plan: dict = field(default_factory=dict)
    nodes: list = field(default_factory=list)
    refusals: list = field(default_factory=list)
    undo_stack: list = field(default_factory=list)
    clock: dict = field(default_factory=dict)
    end_of_speech_to_first_effect_ms: float | None = None
    partials_seen: int = 0
    voice: dict | None = None
    speculation: dict | None = None
    speech: dict | None = None
    gate_confidence: float | None = None
    gate_margin: float | None = None
    verifier: dict | None = None
    # Round 11 additive: conductor cascade decision (omitted when None so
    # every pre-existing receipt byte shape is unchanged).
    cascade: dict | None = None
    # Round 13 additive: pre-execution critic decision (omitted when None).
    critic: dict | None = None
    # Round 14 additive: forward-dynamics world-model payload (omitted when None).
    world_model: dict | None = None
    # Round 18 additive: preference-selector decision summary (omitted when None).
    selector: dict | None = None
    # Round 20 additive: pre-execution plancheck decision summary (omitted when None).
    plancheck: dict | None = None

    def to_dict(self) -> dict:
        out = {'schema': self.schema, 'turn_id': self.turn_id, 'utterance': self.utterance, 'mode': self.mode, 'epoch': self.epoch, 'cancelled': bool(self.cancelled), 'ok': bool(self.ok), 'rev_before': self.rev_before, 'rev_after': self.rev_after, 'planner_source': self.planner_source, 'plan': self.plan, 'nodes': [n.to_dict() if hasattr(n, 'to_dict') else n for n in self.nodes], 'refusals': list(self.refusals), 'undo_stack': list(self.undo_stack), 'clock': self.clock, 'end_of_speech_to_first_effect_ms': self.end_of_speech_to_first_effect_ms, 'partials_seen': int(self.partials_seen)}
        if self.voice is not None:
            out['voice'] = self.voice
        if self.speculation is not None:
            out['speculation'] = self.speculation
        if self.speech is not None:
            out['speech'] = self.speech
        if self.gate_confidence is not None:
            out['gate_confidence'] = self.gate_confidence
        if self.gate_margin is not None:
            out['gate_margin'] = self.gate_margin
        if self.verifier is not None:
            out['verifier'] = self.verifier
        if self.cascade is not None:
            out['cascade'] = self.cascade
        if self.critic is not None:
            out['critic'] = self.critic
        if self.world_model is not None:
            out['world_model'] = self.world_model
        if self.selector is not None:
            out['selector'] = self.selector
        if self.plancheck is not None:
            out['plancheck'] = self.plancheck
        return out

class DriftLedgerExecutor:

    def __init__(self, ledger: Ledger, engine: DriftEngine, *, observer=None, allow_destructive: bool=False, check_rev: bool=True, loop_guard: bool=True, clock: Clock | None=None, cancel_token=None, settle_ms: float=250.0, on_node_complete=None, verifier=None, verifier_mode: str='advisory'):
        if verifier_mode not in VERIFIER_MODES:
            raise ValueError(f"verifier_mode must be one of {', '.join(VERIFIER_MODES)}")
        self.ledger = ledger
        self.engine = engine
        self.observer = observer
        self.allow_destructive = bool(allow_destructive)
        self.check_rev = bool(check_rev)
        self.loop_guard = bool(loop_guard)
        self.clock = clock
        self.cancel_token = cancel_token
        self.settle_ms = float(settle_ms)
        self.on_node_complete = on_node_complete
        self.verifier = verifier
        self.verifier_mode = verifier_mode
        self.live = bool(getattr(engine, 'live', False))
        self.plan_rev: int | None = None
        self.node_receipts: list[NodeReceipt] = []
        self._own_revs: set[int] = set()
        self._pre_mapped: dict[str, object] = {}
        self._pre_mapped_state_hash: str | None = None
        self._noop: dict[tuple, str] = {}
        self._lock = threading.Lock()

    def _notify_node_complete(self, rec: NodeReceipt, t0: float) -> None:
        """Speech hook: called after the node receipt is final and response.end
        is marked, before feedback.end.  Speech must never break execution."""
        cb = self.on_node_complete
        if cb is None:
            return
        try:
            cb(rec, t0)
        except Exception:
            pass

    @staticmethod
    def _as_node(node) -> Node:
        if isinstance(node, Node):
            return node
        if isinstance(node, dict):
            if 'action' in node and 'id' in node:
                return Node(id=str(node['id']), action=node['action'], deps=tuple(node.get('deps') or ()), key=node.get('key'), optional=bool(node.get('optional', False)), risk=node.get('risk', 'reversible'), expect=node.get('expect'))
            return Node(id=str(node.get('id', 'node')), action=node)
        raise TypeError(f'expected Node or dict, got {type(node).__name__}')

    def _record(self, node: Node, *, op, status, ok, verified, effect, error, refusal_reason, drift_calls, before_hash, after_hash, rev, elapsed_ms, undoable) -> NodeReceipt:
        rec = NodeReceipt(id=node.id, op=op, risk=node.risk, key=node.key, status=status, ok=bool(ok), verified=bool(verified), effect=effect or '', error=error, refusal_reason=refusal_reason, drift_calls=list(drift_calls or []), before_hash=before_hash, after_hash=after_hash, rev=rev, elapsed_ms=round(elapsed_ms, 3), undoable=bool(undoable))
        with self._lock:
            self.node_receipts.append(rec)
        return rec

    def _rev_is_own_or_planned(self, rev: int) -> bool:
        if self.plan_rev is None:
            return True
        return rev == self.plan_rev or rev in self._own_revs

    def reset_turn(
        self,
        *,
        clock: Clock | None,
        cancel_token,
        plan_rev: int | None,
        live: bool,
        pre_mapped: dict | None = None,
        seed_own_revs: set[int] | None = None,
        mapped_state_hash: str | None = None,
    ) -> None:
        with self._lock:
            self.clock = clock
            self.cancel_token = cancel_token
            self.plan_rev = plan_rev
            self.live = bool(live)
            self.node_receipts = []
            self._own_revs = set(seed_own_revs or ())
            self._pre_mapped = dict(pre_mapped or {})
            self._pre_mapped_state_hash = mapped_state_hash

    def __call__(self, node) -> Outcome:
        node = self._as_node(node)
        clock = self.clock
        lock = self._lock

        def mark(name: str, **kw):
            if clock is not None:
                clock.mark(name, node=node.id, key=node.key, **kw)
        t0 = time.perf_counter()
        mark('observation.start')
        before_state = self.ledger.snapshot()
        before_rev = self.ledger.rev
        before_key_rev = self.ledger.key_rev(node.key) if node.key is not None else None
        before_hash = state_digest(before_state)
        mark('observation.end', rev=before_rev)
        mark('transport.start')
        action = node.action if isinstance(node.action, dict) else {}
        op = str(action.get('op', ''))
        act_digest = digest(node.action)
        mapped = None
        mapped_error = None
        if op not in ('wait', 'done', 'ask'):
            try:
                cached = self._pre_mapped.get(node.id)
                if (
                    cached is not None
                    and self._pre_mapped_state_hash is not None
                    and state_digest(before_state) == self._pre_mapped_state_hash
                ):
                    mapped = cached
                else:
                    mapped = map_action(action, before_state)
            except Exception as e:
                mapped_error = f'map_action failed: {type(e).__name__}: {e}'
            else:
                if not mapped.ok:
                    mapped_error = mapped.error or 'unmapped action'
        calls = [c.to_dict() for c in mapped.calls] if mapped is not None and mapped.ok else []
        mark('transport.end')

        def finish_refusal(status: str, reason: str) -> Outcome:
            mark('dispatch.start')
            mark('dispatch.end')
            mark('response.start')
            mark('response.end')
            mark('feedback.start')
            rec = self._record(node, op=op, status=status, ok=False, verified=False, effect='', error=reason, refusal_reason=reason, drift_calls=calls, before_hash=before_hash, after_hash=before_hash, rev=self.ledger.rev, elapsed_ms=(time.perf_counter() - t0) * 1000.0, undoable=False)
            out = Outcome(ok=False, verified=False, effect='', error=reason)
            out.rev = self.ledger.rev
            out.verified_expect = False if node.expect is not None else None
            out.node_status = status
            out.receipt = rec
            self._notify_node_complete(rec, time.perf_counter())
            mark('feedback.end')
            return out
        mark('inference.start')
        status: str | None = None
        refusal: str | None = None
        if self.cancel_token is not None and self.cancel_token():
            status, refusal = ('cancelled', 'cancelled: newer request or interrupt')
        elif op == 'ask':
            status = 'ask'
            refusal = str(action.get('question') or 'clarification required')
        elif node.risk == 'destructive' and (not self.allow_destructive):
            status, refusal = ('refused', DESTRUCTIVE_ERROR)
        elif mapped_error is not None:
            status, refusal = ('refused', mapped_error)
        elif self.check_rev and (not self._rev_is_own_or_planned(before_rev)):
            status = 'refused'
            refusal = f'stale state: plan was for rev {self.plan_rev}; ledger is at rev {before_rev}'
        elif self.loop_guard:
            with lock:
                if self._noop.get((node.key, act_digest)) == before_hash:
                    status, refusal = ('refused', LOOP_ERROR)
        if status is None and self.check_rev:
            now_rev = self.ledger.rev
            now_key_rev = self.ledger.key_rev(node.key) if node.key is not None else None
            if now_rev != before_rev or (node.key is not None and now_key_rev != before_key_rev):
                status = 'refused'
                refusal = f'stale state: ledger moved from rev {before_rev} to rev {now_rev} before dispatch'
        mark('inference.end', refused=status is not None)
        if status is not None:
            return finish_refusal(status, refusal or 'refused')
        mark('dispatch.start')
        if not self.live:
            if op in ('wait', 'done'):
                effect = f'dry-run: {op}'
            else:
                effect = 'dry-run: ' + mapped.describe()
            mark('dispatch.end')
            mark('response.start')
            rec = self._record(node, op=op, status='dry_run', ok=True, verified=False, effect=effect, error='dry-run (no input sent)', refusal_reason=None, drift_calls=calls, before_hash=before_hash, after_hash=before_hash, rev=self.ledger.rev, elapsed_ms=(time.perf_counter() - t0) * 1000.0, undoable=False)
            mark('response.end', rev=self.ledger.rev)
            mark('feedback.start')
            out = Outcome(ok=True, verified=False, effect=effect, error='dry-run (no input sent)')
            out.rev = self.ledger.rev
            out.verified_expect = None
            out.node_status = 'dry_run'
            out.receipt = rec
            self._notify_node_complete(rec, time.perf_counter())
            mark('feedback.end')
            return out
        engine_live = bool(getattr(self.engine, 'live', False))
        out = self.engine.execute(action, expect=node.expect, settle_ms=self.settle_ms if engine_live else 0.0)
        mark('dispatch.end')
        mark('response.start')
        after_state = getattr(self.engine, 'last_after_state', None)
        if isinstance(after_state, dict):
            try:
                event = self.ledger.ingest_snapshot(after_state, source='action', what=out.effect or op, cause=f'action:{node.id}', key=node.key)
            except Exception as e:
                event = None
                if not out.error:
                    out.error = f'ledger ingest failed: {type(e).__name__}: {e}'
            if event is not None:
                with lock:
                    self._own_revs.add(event.rev)
        after_hash = state_digest(after_state) if isinstance(after_state, dict) else ''
        rev_after = self.ledger.rev
        mark('response.end', rev=rev_after)
        executed_calls = calls
        lm = getattr(self.engine, 'last_mapped', None)
        if lm is not None and getattr(lm, 'ok', False):
            executed_calls = [c.to_dict() for c in lm.calls]
        mark('feedback.start')
        verified = bool(out.ok and out.verified)
        rec_status = 'ok' if verified else 'error'
        undoable = bool(node.risk == 'reversible' and verified and (op not in ('wait', 'done', 'undo')))
        no_change = bool(verified and after_hash and (after_hash == before_hash))
        with lock:
            if no_change:
                self._noop[node.key, act_digest] = before_hash
            elif verified:
                self._noop.pop((node.key, act_digest), None)
        rec = self._record(node, op=op, status=rec_status, ok=bool(out.ok), verified=bool(out.verified), effect=out.effect, error=out.error, refusal_reason=None, drift_calls=executed_calls, before_hash=before_hash, after_hash=after_hash, rev=rev_after, elapsed_ms=(time.perf_counter() - t0) * 1000.0, undoable=undoable)
        out.rev = rev_after
        out.verified_expect = bool(out.verified) if node.expect is not None else None
        out.node_status = rec_status
        out.receipt = rec
        if self.verifier is not None and self.verifier_mode != 'off':
            vt0 = time.perf_counter()
            try:
                after_for_verifier = after_state if isinstance(after_state, dict) else self.ledger.snapshot()
                try:
                    actual_delta = self.ledger.delta(before_rev)
                except Exception:
                    actual_delta = None
                events = self.ledger.events(before_rev)
                try:
                    goal_view = self.ledger.sim.goal_view()
                except Exception:
                    goal_view = None
                decision = self.verifier.verify(
                    before_state,
                    after_for_verifier,
                    action,
                    actual_delta=actual_delta,
                    expect=node.expect,
                    outcome=out,
                    events=events,
                    actor_key=node.key,
                    before_rev=before_rev,
                    after_rev=rev_after,
                    key_rev_before=before_key_rev,
                    key_rev_after=(self.ledger.key_rev(node.key) if node.key is not None else None),
                    goal_view=goal_view,
                    deterministic_expect=(bool(out.verified) if node.expect is not None else None),
                    dry_run=False,
                )
                decision_dict = decision.to_dict() if hasattr(decision, 'to_dict') else dict(decision)
            except Exception as e:
                decision_dict = {
                    'verdict': 'abstain', 'probability': 0.0, 'confidence': 0.0,
                    'abstained': True, 'reason': 'verifier_exception',
                    'error': f'{type(e).__name__}: {e}',
                    'expected_diff': {}, 'checks': {},
                    'latency_ms': round((time.perf_counter() - vt0) * 1000.0, 6),
                }
            rec.verifier = decision_dict
            out.verifier = decision_dict
            if (
                self.verifier_mode == 'strict'
                and out.verified is True
                and not decision_dict.get('abstained', True)
                and decision_dict.get('verdict') == 'failed'
            ):
                out.verified = False
                if not out.error:
                    out.error = VERIFIER_ERROR
                rec.verified = False
                if not rec.error:
                    rec.error = out.error
                rec.status = 'error'
                rec.undoable = False
                out.node_status = 'error'
        self._notify_node_complete(rec, time.perf_counter())
        mark('feedback.end')
        return out

    def execute(self, node) -> Outcome:
        return self(node)

def _plan_is_actionable(plan) -> bool:
    """True when a hypothesis plan is valid and its first node is not an ask."""
    if not isinstance(plan, dict) or validate_plan_dict(plan):
        return False
    nodes = plan.get("nodes") or []
    if not nodes or not isinstance(nodes[0], dict):
        return False
    action = nodes[0].get("action") if isinstance(nodes[0].get("action"), dict) else {}
    return str(action.get("op") or "") not in ("", "ask")


class LiveSession:

    def __init__(self, *, ledger: Ledger | None=None, engine: DriftEngine | None=None, observer=None, planner=None, live: bool | None=None, allow_destructive: bool=False, check_rev: bool=True, loop_guard: bool=True, max_parallel: int=1, settle_ms: float=250.0, state_fn=None, source=None, transport=None, start_observer: bool=False, speculate: str | 'SpeculationPolicy' = 'off', speak: str | SpeechPolicy | SpeechController = 'off', gate=None, verifier=None, verifier_mode: str='advisory', stream_intent=None):
        if verifier_mode not in VERIFIER_MODES:
            raise ValueError(f"verifier_mode must be one of {', '.join(VERIFIER_MODES)}")
        self.ledger = ledger if ledger is not None else Ledger()
        self.observer = observer
        if self.observer is not None and getattr(self.observer, 'ledger', None) is None:
            self.observer.ledger = self.ledger
        self.planner = planner
        self.gate = gate
        self.verifier = verifier
        self.verifier_mode = verifier_mode
        self.allow_destructive = bool(allow_destructive)
        self.check_rev = bool(check_rev)
        self.loop_guard = bool(loop_guard)
        self.max_parallel = max(1, int(max_parallel))
        self.settle_ms = float(settle_ms)
        if engine is None:
            live_flag = bool(live) if live is not None else False
            if state_fn is None:
                if observer is not None:
                    state_fn = observer._take_snapshot
                elif not live_flag:
                    state_fn = self.ledger.snapshot
            engine = DriftEngine(live=live_flag, source=source, transport=transport, state_fn=state_fn, settle_ms=settle_ms)
            self.live = live_flag
        else:
            self.live = bool(engine.live) if live is None else bool(live)
        self.engine = engine
        self._state_fn = state_fn if state_fn is not None else getattr(engine, '_state_fn', None)
        self.cancel_epoch = CancelEpoch()
        self.buffer = StreamIntentBuffer()
        self.undo_stack: list[str] = []
        from .speculate import SpeculationPolicy, Speculator
        policy = speculate if isinstance(speculate, SpeculationPolicy) else SpeculationPolicy(mode=str(speculate))
        self.speculation_policy = policy
        self.speculator = Speculator(policy) if policy.mode != 'off' else None
        if self.speculator is not None and policy.mode == 'pre_exec' and not self.live:
            self.speculator.dry_run_downgraded = True
        self.undo_receipts: list = []
        self._last_cancel_speculation: dict | None = None
        self.receipts: list[TurnReceipt] = []
        self._turn_no = 0
        self.last_error: str | None = None
        self._observer_started = False
        self.speaker = build_speech_controller(speak, cancel_epoch=self.cancel_epoch)
        # Round 12 additive streaming-intent hook. None / "off" keeps the
        # pre-Round-12 code path byte-for-byte identical.
        self.stream_intent_model = None
        self._intent_tracker = None
        if stream_intent is not None:
            from .stream_intent import (
                DEFAULT_WEIGHTS as _SI_DEFAULT_WEIGHTS,
                StreamingIntentModel as _SIModel,
                StreamingIntentTracker as _SITracker,
            )
            si = stream_intent
            model = None
            if isinstance(si, str):
                key = si.strip()
                if key not in ("", "off"):
                    if key == "v0":
                        model = _SIModel.load(_SI_DEFAULT_WEIGHTS)
                    else:
                        path = Path(key).expanduser()
                        if path.is_dir():
                            path = path / "weights.json"
                        if not path.is_file():
                            raise ValueError(f"unknown stream_intent {stream_intent!r}; expected 'off', 'v0' or a model path")
                        model = _SIModel.load(path)
            elif hasattr(si, "predict") and hasattr(si, "weights"):
                model = si
            else:
                raise ValueError("stream_intent must be None, 'off', 'v0', a model path or StreamingIntentModel")
            if model is not None:
                self.stream_intent_model = model
                self._intent_tracker = _SITracker(model)
        self.executor = DriftLedgerExecutor(self.ledger, self.engine, observer=self.observer, allow_destructive=self.allow_destructive, check_rev=self.check_rev, loop_guard=self.loop_guard, clock=None, cancel_token=None, settle_ms=self.settle_ms, on_node_complete=self._on_node_complete, verifier=self.verifier, verifier_mode=self.verifier_mode)
        self.executor.live = self.live
        if start_observer and self.observer is not None:
            self.start_observer()

    def _on_node_complete(self, node_receipt: NodeReceipt, t0: float) -> None:
        """Wire a finished node receipt into early speech (never raises)."""
        try:
            clock = getattr(self.executor, 'clock', None)
            self.speaker.on_node_verified(node_receipt, verified_t0=t0, clock=clock)
        except Exception:
            pass

    def stop_speaking(self, reason: str = 'barge_in', *, clock: Clock | None = None) -> float:
        """Immediately cancel active TTS playback and clear queued phrases."""
        try:
            return float(self.speaker.stop_now(reason=reason, clock=clock))
        except Exception:
            return 0.0

    def start_observer(self):
        if self.observer is not None and (not self._observer_started):
            self.observer.start_background()
            self._observer_started = True
        return self._observer_started

    def close(self) -> None:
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
        close = getattr(self.engine, 'close', None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def __enter__(self) -> 'LiveSession':
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def seed_state(self) -> dict:
        if self.ledger.rev > 0:
            return self.ledger.snapshot()
        if self.observer is not None:
            try:
                self.observer.observe_once('poll')
            except Exception as e:
                self.last_error = f'observer baseline failed: {type(e).__name__}: {e}'
        if self.ledger.rev == 0 and self._state_fn is not None:
            try:
                snap = self._state_fn()
            except Exception as e:
                self.last_error = f'state_fn baseline failed: {type(e).__name__}: {e}'
            else:
                if isinstance(snap, dict):
                    self.ledger.ingest_snapshot(snap, source='baseline', what='baseline', cause='external')
        return self.ledger.snapshot()

    def _plan_hypothesis(self, text: str, state: dict):
        if self.gate is not None or bool(getattr(self.planner, 'supports_ledger_ctx', False)):
            from .candidates import ledger_context_from_ledger
            return plan_request(text, state, rev=self.ledger.rev, planner=self.planner, gate=self.gate, ledger_ctx=ledger_context_from_ledger(self.ledger))
        return plan_request(text, state, rev=self.ledger.rev, planner=self.planner)

    def _run_dry(self, nodes, executor, token):
        status: dict[str, str] = {}
        results: dict[str, NodeResult] = {}
        pending = {n.id: n for n in nodes}
        cancelled = False
        while pending:
            if token is not None and token():
                cancelled = True
                break
            progressed = False
            for nid in list(pending):
                n = pending[nid]
                if any((d in status and status[d] != 'ok' for d in n.deps)):
                    status[nid] = 'skipped'
                    results[nid] = NodeResult(nid, 'skipped', False, False, '', 'dependency failed')
                    del pending[nid]
                    progressed = True
                elif all((d in status and status[d] == 'ok' for d in n.deps)):
                    t0 = time.perf_counter()
                    out = executor(n)
                    dt = (time.perf_counter() - t0) * 1000.0
                    ok = bool(getattr(out, 'ok', False))
                    status[nid] = 'ok' if ok else 'error'
                    results[nid] = NodeResult(nid, status[nid], ok, bool(getattr(out, 'verified', False)), str(getattr(out, 'effect', '') or ''), getattr(out, 'error', None), dt, getattr(out, 'rev', None), getattr(out, 'verified_expect', None), getattr(out, 'verifier', None))
                    del pending[nid]
                    progressed = True
            if not progressed:
                break
        for nid in pending:
            st = 'cancelled' if cancelled else 'skipped'
            status[nid] = st
            results[nid] = NodeResult(nid, st, False, False, '', 'cancelled' if cancelled else 'not evaluated')
        if token is not None and token():
            cancelled = True
        return (results, cancelled)

    def _spec_plan_fn(self, text: str, state: dict):
        if self.gate is not None or bool(getattr(self.planner, 'supports_ledger_ctx', False)):
            from .candidates import ledger_context_from_ledger
            return plan_request(text, state, rev=self.ledger.rev, planner=self.planner, gate=self.gate, ledger_ctx=ledger_context_from_ledger(self.ledger))
        return plan_request(text, state, rev=self.ledger.rev, planner=self.planner)

    def handle_request(self, utterance: str, *, end_of_speech_t0: float | None=None, plan_override: dict | None=None, partials_seen: int=0, planner_source: str | None=None, voice_meta: dict | None=None, _speculation_bundle: dict | None=None) -> TurnReceipt:
        commit_t0 = time.perf_counter()
        self._turn_no += 1
        turn_id = f'turn-{self._turn_no:04d}'
        clock = Clock(label=turn_id)
        if self.ledger.rev == 0:
            self.seed_state()
        rev_before = self.ledger.rev
        state = self.ledger.snapshot()
        epoch_at_start = self.cancel_epoch.epoch
        bundle = _speculation_bundle
        if bundle is None and self.speculator is not None and plan_override is None:
            bundle = self.speculator.reconcile_commit(
                utterance,
                plan_fn=self._spec_plan_fn,
                ledger=self.ledger,
                executor=self.executor,
                cancel_epoch=self.cancel_epoch,
                live=self.live,
            )
            self.undo_receipts.extend(bundle.get('undo_receipts') or [])
        summary = bundle.get('summary') if bundle is not None else None
        if self.speculator is not None and summary is None:
            if self.speculator.policy.mode == 'pre_exec' and not self.live:
                self.speculator.dry_run_downgraded = True
            summary = self.speculator._summary('none')
        clock.mark('planning.start')
        if bundle is not None:
            plan = copy.deepcopy(bundle['plan'])
            errs = validate_plan_dict(plan)
            if errs:
                raise ValueError('invalid speculative plan: ' + '; '.join(errs))
            source = bundle.get('source') or planner_source or 'speculation'
            if planner_source:
                source = planner_source
        elif plan_override is not None:
            errs = validate_plan_dict(plan_override)
            if errs:
                raise ValueError('invalid plan_override: ' + '; '.join(errs))
            plan = copy.deepcopy(plan_override)
            source = planner_source or 'override'
        else:
            if self.gate is not None:
                from .candidates import ledger_context_from_ledger
                plan, source = plan_request(utterance, state, rev=rev_before, planner=self.planner, gate=self.gate, ledger_ctx=ledger_context_from_ledger(self.ledger))
            elif bool(getattr(self.planner, 'supports_ledger_ctx', False)):
                from .candidates import ledger_context_from_ledger
                plan, source = plan_request(utterance, state, rev=rev_before, planner=self.planner, gate=self.gate, ledger_ctx=ledger_context_from_ledger(self.ledger))
            else:
                plan, source = plan_request(utterance, state, rev=rev_before, planner=self.planner)
            if planner_source:
                source = planner_source
        clock.mark('planning.end', source=source)
        nodes = plan_from_dict(plan)
        plan_rev = plan.get('rev', rev_before)
        if not isinstance(plan_rev, int) or isinstance(plan_rev, bool):
            plan_rev = rev_before
        adopted_by_id: dict[str, NodeReceipt] = {}
        own_revs: set[int] = set()
        mapped_cache = None
        mapped_state_hash = None
        first_effect_t0 = None
        if bundle is not None:
            adopted_by_id = {r.id: r for r in (bundle.get('adopted_receipts') or [])}
            own_revs = set(bundle.get('own_revs') or ())
            mapped_cache = bundle.get('mapped_cache')
            mapped_state_hash = bundle.get('mapped_state_hash')
            first_effect_t0 = bundle.get('first_effect_t0')
        # Full-duplex voice output: an explicit no-op for speak="off".  The
        # controller's turn epoch is the CancelEpoch captured at request start;
        # dry-run sessions pass dry_run=True so no live backend can narrate.
        self.speaker.begin_turn(turn_id, epoch=epoch_at_start, dry_run=not self.live, clock=clock)
        token = self.cancel_epoch.token()
        ex = self.executor
        ex.reset_turn(
            clock=clock,
            cancel_token=token,
            plan_rev=plan_rev,
            live=self.live,
            pre_mapped=mapped_cache,
            seed_own_revs=own_revs,
            mapped_state_hash=mapped_state_hash,
        )

        def run_node(node):
            adopted = adopted_by_id.get(node.id)
            if adopted is not None:
                out = Outcome(
                    ok=True,
                    verified=True,
                    effect=adopted.effect,
                    state_hash=adopted.after_hash,
                )
                out.rev = adopted.rev
                out.verified_expect = None
                return out
            return ex(node)

        node_executor = run_node if adopted_by_id else ex
        if self.live:
            report = run_plan(nodes, node_executor, max_parallel=self.max_parallel, is_cancelled=token, pass_node=True)
            results = report.results
            cancelled = bool(report.cancelled)
        else:
            results, cancelled = self._run_dry(nodes, node_executor, token)
        by_id = {r.id: r for r in ex.node_receipts}
        node_receipts: list[NodeReceipt] = []
        for n in nodes:
            r = by_id.get(n.id) or adopted_by_id.get(n.id)
            if r is None:
                nr = results.get(n.id)
                st = nr.status if nr is not None else 'skipped'
                if st not in ('skipped', 'cancelled', 'error'):
                    st = 'error'
                r = NodeReceipt(id=n.id, op=str(n.action.get('op', '')), risk=n.risk, key=n.key, status=st, ok=False, verified=False, effect='', error=nr.error if nr is not None else 'not evaluated', refusal_reason=None, drift_calls=[], elapsed_ms=nr.elapsed_ms if nr is not None else 0.0, undoable=False)
            node_receipts.append(r)
        cancelled = cancelled or any((r.status == 'cancelled' for r in node_receipts))
        by_receipt = {r.id: r for r in node_receipts}
        required = [by_receipt[n.id] for n in nodes if not n.optional]
        if self.live:
            ok = not cancelled and all((r.status == 'ok' for r in required))
        else:
            ok = not cancelled and all((r.status in ('dry_run', 'ok') for r in required))
        refusals = [{'id': r.id, 'status': r.status, 'reason': r.refusal_reason or r.error} for r in node_receipts if r.status in ('refused', 'ask', 'cancelled') or r.refusal_reason]
        for r in node_receipts:
            if r.undoable and r.status == 'ok':
                self.undo_stack.append(r.id)
        verifier_summary = None
        if self.verifier is not None and self.verifier_mode != 'off':
            scored = [r for r in node_receipts if isinstance(getattr(r, 'verifier', None), dict)]
            verified_count = failed_count = abstained_count = disagreements = 0
            probs: list[float] = []
            lats: list[float] = []
            for r in scored:
                d = r.verifier or {}
                verdict = str(d.get('verdict') or '')
                if verdict == 'verified':
                    verified_count += 1
                elif verdict == 'failed':
                    failed_count += 1
                elif verdict == 'abstain':
                    abstained_count += 1
                try:
                    probs.append(float(d.get('probability', 0.0)))
                except (TypeError, ValueError):
                    probs.append(0.0)
                try:
                    lats.append(float(d.get('latency_ms', 0.0)))
                except (TypeError, ValueError):
                    lats.append(0.0)
                checks = d.get('checks') if isinstance(d.get('checks'), dict) else {}
                det = checks.get('deterministic_expect')
                outv = checks.get('outcome_verified')
                if (det is False and verdict == 'verified') or (
                    det is True and verdict == 'failed'
                ) or (det is None and outv is True and verdict == 'failed'):
                    disagreements += 1
            verifier_summary = {
                'mode': self.verifier_mode,
                'version': str(getattr(self.verifier, 'version', getattr(self.verifier, 'VERSION', 'tide-verifier-v0'))),
                'scored_nodes': len(scored),
                'verified_count': verified_count,
                'failed_count': failed_count,
                'abstained_count': abstained_count,
                'mean_probability': round(sum(probs) / len(probs), 6) if probs else 0.0,
                'mean_latency_ms': round(sum(lats) / len(lats), 6) if lats else 0.0,
                'deterministic_disagreements': disagreements,
            }
        eot_ms: float | None = None
        commit_to_first: float | None = None
        first_effect_lead: float | None = None
        if first_effect_t0 is not None:
            # The first effect was already live before commit.  Report the
            # truthful lead separately and keep the end-of-speech metric >= 0.
            if end_of_speech_t0 is not None:
                eot_ms = round(max(0.0, (first_effect_t0 - end_of_speech_t0) * 1000.0), 3)
            commit_to_first = 0.0
            first_effect_lead = round(max(0.0, (commit_t0 - first_effect_t0) * 1000.0), 3)
        else:
            target_name = 'response.end' if self.live else 'dispatch.end'
            ev = next((e for e in clock.events if e['name'] == target_name), None)
            if ev is not None:
                abs_t = clock.t0 + ev['t_ms'] / 1000.0
                if end_of_speech_t0 is not None:
                    eot_ms = round(max(0.0, (abs_t - end_of_speech_t0) * 1000.0), 3)
                commit_to_first = round(max(0.0, (abs_t - commit_t0) * 1000.0), 3)
        speculation_dict = None
        if summary is not None:
            summary.first_effect_lead_ms = first_effect_lead
            summary.commit_to_first_effect_ms = commit_to_first
            speculation_dict = summary.to_dict()
        gate_conf = plan.get('gate_confidence') if isinstance(plan, dict) else None
        gate_margin = plan.get('gate_margin') if isinstance(plan, dict) else None
        receipt = TurnReceipt(turn_id=turn_id, utterance=utterance, mode='live' if self.live else 'dry-run', epoch=epoch_at_start, cancelled=bool(cancelled), ok=bool(ok), rev_before=rev_before, rev_after=self.ledger.rev, planner_source=source, plan=plan, nodes=node_receipts, refusals=refusals, undo_stack=list(self.undo_stack), clock=clock.to_record(), end_of_speech_to_first_effect_ms=eot_ms, partials_seen=int(partials_seen), voice=voice_meta, speculation=speculation_dict, gate_confidence=(float(gate_conf) if isinstance(gate_conf, (int, float)) and not isinstance(gate_conf, bool) else None), gate_margin=(float(gate_margin) if isinstance(gate_margin, (int, float)) and not isinstance(gate_margin, bool) else None), verifier=verifier_summary)
        verified_t0 = time.perf_counter()
        speech_summary = self.speaker.on_turn_complete(receipt, verified_t0=verified_t0, clock=clock)
        if speech_summary is not None:
            receipt.speech = speech_summary
        self.receipts.append(receipt)
        self._last_cancel_speculation = None
        return receipt

    def handle_chunk(self, chunk: TranscriptChunk, *, voice_meta: dict | None=None):
        if self.ledger.rev == 0:
            self.seed_state()
        state = self.ledger.snapshot()
        if not chunk.final:
            # A new utterance onset (typed or from speech_start) that arrives
            # while the previous turn's TTS is still playing is a barge-in.
            if self.speaker.is_speaking():
                self.stop_speaking('barge_in')
            if self.speculator is not None:
                uid_now = chunk.utterance_id or ''
                if self.speculator.utterance_id is not None and self.speculator.utterance_id != uid_now and self.speculator.has_active():
                    self.cancel_epoch.bump()
                    csum, creceipts, had_active = self.speculator.cancel_turn(
                        'barge_in',
                        ledger=self.ledger,
                        executor=self.executor,
                        live=self.live,
                    )
                    self.undo_receipts.extend(creceipts)
                    if had_active or creceipts:
                        self._last_cancel_speculation = csum.to_dict()
                state = self.speculator.planning_state(uid_now, state)
            intent_decision = None
            plan_fn = self._plan_hypothesis
            if self._intent_tracker is not None:
                try:
                    from .candidates import ledger_context_from_ledger as _ledger_ctx_fn
                    ledger_ctx = _ledger_ctx_fn(self.ledger)
                    # A baseline seed snapshot (rev<=1, no action transition) is
                    # not user history: do not let its delta distract a fresh
                    # first utterance.  Real prior turns keep full ledger context.
                    if int(self.ledger.rev) <= 1 and not getattr(ledger_ctx, "recent_transitions", None):
                        ledger_ctx = {}
                except Exception:
                    ledger_ctx = {}
                decision = self._intent_tracker.update(
                    chunk.utterance_id or "", chunk.text, state,
                    ledger_ctx=ledger_ctx, t_ms=chunk.t_ms,
                )
                intent_decision = decision.to_dict()
                if decision.trigger == "cancel":
                    self._intent_tracker.reset()
                base_plan_fn = self._plan_hypothesis

                def plan_fn(text, st, _base=base_plan_fn, _decision=intent_decision):
                    _trig = _decision.get("trigger")
                    if _trig in ("refuse", "cancel"):
                        return None
                    base_res = _base(text, st)
                    plan_obj = base_res[0] if isinstance(base_res, tuple) and len(base_res) == 2 else base_res
                    if _trig in ("prep", "pre_exec") and isinstance(_decision.get("plan"), dict):
                        if not _plan_is_actionable(plan_obj):
                            return (copy.deepcopy(_decision["plan"]), "stream_intent_v0")
                    return base_res
            res = self.buffer.feed(chunk, state, plan_fn=plan_fn)
            if intent_decision is not None:
                res["stream_intent"] = intent_decision
            if self.speculator is not None:
                out = self.speculator.on_partial(
                    chunk,
                    res,
                    state,
                    ledger=self.ledger,
                    executor=self.executor,
                    cancel_epoch=self.cancel_epoch,
                    live=self.live,
                    intent_decision=intent_decision,
                )
                res['dispatched_now'] = int(out.get('dispatched_now', 0))
                if out.get('speculation') is not None:
                    res['speculation'] = out['speculation']
                if out.get('applied') is not None:
                    res['applied'] = out['applied']
                if out.get('undo_receipts'):
                    self.undo_receipts.extend(out.get('undo_receipts') or [])
            return res
        res = self.buffer.feed(chunk, state, plan_fn=self._plan_hypothesis, cancel_epoch=self.cancel_epoch, end_of_speech_t0=chunk.speech_end_t0)
        if self._intent_tracker is not None:
            self._intent_tracker.reset()
        if res.get('barge_in') or self.speaker.is_speaking():
            self.stop_speaking('barge_in')
        uid = res.get('utterance_id') or '__utterance__'
        self.buffer.mark_in_flight(uid)
        try:
            bundle = None
            if self.speculator is not None:
                if res.get('barge_in') and self.speculator.has_active():
                    csum, creceipts, had_active = self.speculator.cancel_turn(
                        'barge_in',
                        ledger=self.ledger,
                        executor=self.executor,
                        live=self.live,
                    )
                    self.undo_receipts.extend(creceipts)
                    if had_active or creceipts:
                        self._last_cancel_speculation = csum.to_dict()
                bundle = self.speculator.reconcile_commit(
                    res['text'],
                    plan_fn=self._spec_plan_fn,
                    ledger=self.ledger,
                    executor=self.executor,
                    cancel_epoch=self.cancel_epoch,
                    live=self.live,
                )
                self.undo_receipts.extend(bundle.get('undo_receipts') or [])
            return self.handle_request(res['text'], end_of_speech_t0=res['end_of_speech_t0'], partials_seen=int(res.get('partials_seen', 0)), voice_meta=voice_meta, _speculation_bundle=bundle)
        finally:
            self.buffer.mark_complete(uid)

    def run_transcript(self, chunks, *, realtime: bool=False, speed: float=1.0) -> list[TurnReceipt]:
        out: list[TurnReceipt] = []
        for chunk in replay_chunks(chunks, realtime=realtime, speed=speed):
            res = self.handle_chunk(chunk)
            if isinstance(res, TurnReceipt):
                out.append(res)
        return out

    def interrupt(self, reason: str = 'cancelled') -> int:
        self.stop_speaking(reason)
        self.buffer.interrupt()
        if self._intent_tracker is not None:
            self._intent_tracker.reset()
        epoch = self.cancel_epoch.bump()
        if self.speculator is not None:
            csum, creceipts, had_active = self.speculator.cancel_turn(
                reason,
                ledger=self.ledger,
                executor=self.executor,
                live=self.live,
            )
            self.undo_receipts.extend(creceipts)
            if had_active or creceipts:
                self._last_cancel_speculation = csum.to_dict()
        return epoch

    def undo_last(self) -> TurnReceipt | None:
        if not self.undo_stack:
            return None
        state = self.ledger.snapshot()
        plan = plan_l0('undo', state, rev=self.ledger.rev)
        if plan is None:
            plan = _plan_dict([_node('undo', {'op': 'undo'}, risk='reversible')], rev=self.ledger.rev, notes='undo')
        entry = self.undo_stack[-1]
        receipt = self.handle_request('undo', plan_override=plan, planner_source='undo')
        if receipt.ok and self.undo_stack and (self.undo_stack[-1] == entry):
            self.undo_stack.pop()
        return receipt

    def export_traces(self, path: str | Path) -> int:
        p = Path(path)
        if p.parent and (not p.parent.exists()):
            p.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(p, 'w', encoding='utf-8') as f:
            for r in self.receipts:
                evs = (r.clock or {}).get('events', [])
                for ev in evs:
                    row = {'kind': 'clock_event', 'turn_id': r.turn_id, **ev}
                    f.write(json.dumps(row, sort_keys=True) + '\n')
                    n += 1
                row = {'kind': 'receipt', **r.to_dict()}
                f.write(json.dumps(row, sort_keys=True) + '\n')
                n += 1
        return n

    def status(self) -> dict:
        out = {'mode': 'live' if self.live else 'dry-run', 'rev': self.ledger.rev, 'turns': len(self.receipts), 'undo_stack': list(self.undo_stack), 'epoch': self.cancel_epoch.epoch, 'allow_destructive': self.allow_destructive, 'observer': self._observer_started, 'speculate': self.speculator.policy.mode if self.speculator is not None else 'off', 'undo_receipts': len(self.undo_receipts), 'speak': self.speaker.mode, 'speaking': self.speaker.is_speaking(), 'verifier': self.verifier_mode if self.verifier is not None else 'off'}
        if self._intent_tracker is not None:
            out['stream_intent'] = 'v0'
            out['stream_intent_version'] = 'tide-intent-v0'
        return out

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='python -m tide.live', description='Tide live loop (dry-run by default; --live is explicit).')
    p.add_argument('--request', default=None, help='run one typed request')
    p.add_argument('--replay', default=None, help='replay a JSONL transcript')
    p.add_argument('--realtime', action='store_true', help='pace --replay by t_ms')
    p.add_argument('--speed', type=float, default=1.0, help='replay speed multiplier')
    p.add_argument('--interactive', action='store_true', help='stdin REPL: /undo /status /interrupt /quit')
    p.add_argument('--live', action='store_true', help='explicit opt-in to real Drift dispatch (default: dry-run)')
    p.add_argument('--allow-destructive', action='store_true', help='allow plan nodes explicitly labelled risk=destructive')
    p.add_argument('--sim', action='store_true', help='offline MultiAppWorld snapshot adapter (default)')
    p.add_argument('--mac', action='store_true', help='real tide.mac.app_snapshot read of the frontmost app')
    p.add_argument('--observe', action='store_true', help='with --mac: run MacObserver in the background')
    p.add_argument('--source', default=None, help='path to the Drift checkout')
    p.add_argument('--trace', default=None, help='write clock + receipt JSONL here')
    p.add_argument('--events', default=None, help='write ledger events JSONL here')
    p.add_argument('--speculate', choices=['off', 'prep', 'pre_exec'], default='off', help='streaming-partial speculation mode (dry-run stays zero-dispatch; pre_exec downgrades to prep)')
    p.add_argument('--speak', choices=list(SPEAK_MODES), default='off', help='local neural voice output mode (default off: no audio)')
    p.add_argument('--verifier', choices=list(VERIFIER_MODES), default='off', help='additive learned verifier mode (default off; strict only downgrades verified)')
    p.add_argument('--verifier-model', default='models/tide-verifier-v0', help='verifier model directory or weights.json')
    p.add_argument('--planner', choices=['v0', 'v1'], default='v0', help='planner model family (default v0: tide-plan-v0; v1: ledger-grounded tide-plan-v1)')
    p.add_argument('--planner-model', default='models/tide-plan-v1', help='planner v1 model directory or weights.json')
    p.add_argument('--stream-intent', choices=['off', 'v0'], default='off', help='additive streaming partial-intent model (default off)')
    p.add_argument('--stream-intent-model', default=None, help='streaming intent model directory or weights.json')
    return p

def _load_live_verifier(args):
    mode = getattr(args, 'verifier', 'off')
    if mode == 'off':
        return None
    from .verifier import DEFAULT_WEIGHTS, VerifierV0
    raw = getattr(args, 'verifier_model', 'models/tide-verifier-v0')
    path = Path(raw)
    if not path.exists() and raw == 'models/tide-verifier-v0' and DEFAULT_WEIGHTS.exists():
        path = DEFAULT_WEIGHTS
    return VerifierV0.load(path)

def _load_live_planner(args):
    if getattr(args, 'planner', 'v0') != 'v1':
        return None
    from .planner_v1 import DEFAULT_WEIGHTS, PlannerV1
    raw = getattr(args, 'planner_model', 'models/tide-plan-v1')
    path = Path(raw)
    if not path.exists() and raw == 'models/tide-plan-v1' and DEFAULT_WEIGHTS.exists():
        path = DEFAULT_WEIGHTS
    return PlannerV1.load(path)

def _load_live_stream_intent(args):
    mode = getattr(args, 'stream_intent', 'off') or 'off'
    if mode == 'off':
        return None
    from .stream_intent import DEFAULT_WEIGHTS, StreamingIntentModel
    raw = getattr(args, 'stream_intent_model', None)
    path = Path(raw).expanduser() if raw else DEFAULT_WEIGHTS
    if path.is_dir():
        path = path / 'weights.json'
    return StreamingIntentModel.load(path)


def _sim_session(args) -> LiveSession:
    from .world import MultiAppWorld
    world = MultiAppWorld({})
    snap = world.snapshot().to_dict()
    ledger = Ledger()
    ledger.ingest_snapshot(snap, source='sim', what='baseline', cause='external')
    engine = DriftEngine(live=False, state_fn=ledger.snapshot)
    verifier_mode = getattr(args, 'verifier', 'off')
    return LiveSession(ledger=ledger, engine=engine, planner=_load_live_planner(args), live=False, allow_destructive=args.allow_destructive, settle_ms=250.0, speculate=getattr(args, 'speculate', 'off'), speak=getattr(args, 'speak', 'off'), verifier=_load_live_verifier(args), verifier_mode=verifier_mode, stream_intent=_load_live_stream_intent(args))

def _mac_session(args) -> LiveSession:
    from .mac import app_snapshot
    from .observer import MacObserver
    ledger = Ledger()
    observer = MacObserver(ledger=ledger, snapshot_fn=app_snapshot, cause='external')
    observer.observe_once('poll')
    if ledger.rev == 0:
        ledger.ingest_snapshot(app_snapshot(), source='poll', what='baseline', cause='external')
    state_fn = observer._take_snapshot
    engine = DriftEngine(live=bool(args.live), source=args.source, state_fn=state_fn, settle_ms=250.0)
    verifier_mode = getattr(args, 'verifier', 'off')
    session = LiveSession(ledger=ledger, engine=engine, observer=observer, planner=_load_live_planner(args), live=bool(args.live), allow_destructive=args.allow_destructive, state_fn=state_fn, settle_ms=250.0, speculate=getattr(args, 'speculate', 'off'), speak=getattr(args, 'speak', 'off'), verifier=_load_live_verifier(args), verifier_mode=verifier_mode, stream_intent=_load_live_stream_intent(args))
    if args.observe:
        session.start_observer()
    return session

def _turn_summary(r: TurnReceipt) -> dict:
    phases = (r.clock or {}).get('summary', {}).get('phases_ms', {})
    out = {'turn_id': r.turn_id, 'utterance': r.utterance, 'mode': r.mode, 'ok': r.ok, 'cancelled': r.cancelled, 'planner_source': r.planner_source, 'rev_before': r.rev_before, 'rev_after': r.rev_after, 'partials_seen': r.partials_seen, 'end_of_speech_to_first_effect_ms': r.end_of_speech_to_first_effect_ms, 'six_clock_ms': phases, 'total_ms': (r.clock or {}).get('summary', {}).get('total_ms'), 'refusals': r.refusals, 'nodes': [{'id': n.id, 'op': n.op, 'status': n.status, 'ok': n.ok, 'verified': n.verified, 'risk': n.risk, 'drift_calls': n.drift_calls, 'undoable': n.undoable, **({'speculated': True} if n.speculated else {})} for n in r.nodes]}
    if r.speculation is not None:
        out['speculation'] = r.speculation
    if r.speech is not None:
        out['speech'] = r.speech
    if r.verifier is not None:
        out['verifier'] = r.verifier
    out['nodes'] = [
        {**n, **({'verifier': node.verifier} if node.verifier is not None else {})}
        for n, node in zip(out['nodes'], r.nodes)
    ]
    return out

def _emit_summary(session: LiveSession, receipts: list[TurnReceipt], *, trace_lines: int | None=None, events_lines: int | None=None) -> dict:
    first_rev = receipts[0].rev_before if receipts else session.ledger.rev
    summary = {'mode': 'live' if session.live else 'dry-run', 'turns': len(receipts), 'all_ok': all((r.ok for r in receipts)), 'rev_before': first_rev, 'rev_after': session.ledger.rev, 'rev_delta': session.ledger.rev - first_rev, 'refusals': [ref for r in receipts for ref in r.refusals], 'receipts': [_turn_summary(r) for r in receipts]}
    if trace_lines is not None:
        summary['trace_lines'] = trace_lines
    if events_lines is not None:
        summary['events_lines'] = events_lines
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary

def _interactive(session: LiveSession) -> list[TurnReceipt]:
    receipts: list[TurnReceipt] = []
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        if text in ('/quit', '/exit', 'quit', 'exit'):
            break
        if text == '/undo':
            r = session.undo_last()
            if r is None:
                print(json.dumps({'undo': None, 'reason': 'nothing to undo'}))
            else:
                receipts.append(r)
                print(json.dumps(_turn_summary(r), sort_keys=True))
            continue
        if text == '/status':
            print(json.dumps(session.status(), sort_keys=True))
            continue
        if text == '/interrupt':
            print(json.dumps({'epoch': session.interrupt()}))
            continue
        r = session.handle_request(text)
        receipts.append(r)
        print(json.dumps(_turn_summary(r), sort_keys=True))
    return receipts

def main(argv: list[str] | None=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.sim and args.mac:
        parser.error('choose one state source: --sim or --mac')
    if args.replay and (not Path(args.replay).exists()):
        parser.error(f'transcript not found: {args.replay}')
    if args.live and (not args.mac):
        parser.error('--live requires --mac (real Drift dispatch is never simulated)')
    if not (args.request or args.replay or args.interactive):
        parser.print_help()
        return 0
    session: LiveSession | None = None
    receipts: list[TurnReceipt] = []
    try:
        if args.mac:
            if args.live:
                try:
                    from .mac import trust
                    trusted = bool(trust())
                except Exception:
                    trusted = False
                if not trusted:
                    print(json.dumps({'ok': False, 'error': 'Accessibility permission is not granted to this process; no live input was sent. Grant Accessibility in System Settings, or run without --live for a read-only dry-run.'}))
                    return 1
            session = _mac_session(args)
        else:
            session = _sim_session(args)
        if args.request:
            receipts.append(session.handle_request(args.request))
        if args.replay:
            chunks = load_transcript_jsonl(args.replay)
            receipts.extend(session.run_transcript(chunks, realtime=args.realtime, speed=args.speed))
        if args.interactive:
            receipts.extend(_interactive(session))
        trace_lines = session.export_traces(args.trace) if args.trace else None
        events_lines = None
        if args.events:
            events_lines = session.ledger.export_events_jsonl(args.events)
        _emit_summary(session, receipts, trace_lines=trace_lines, events_lines=events_lines)
        session.close()
        return 0
    except Exception as e:
        print(json.dumps({'ok': False, 'error': f'{type(e).__name__}: {e}'}))
        try:
            if session is not None:
                session.close()
        except Exception:
            pass
        return 1
if __name__ == '__main__':
    raise SystemExit(main())
