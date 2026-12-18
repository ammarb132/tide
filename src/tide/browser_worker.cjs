'use strict';

// Tide real-browser worker (round 5).
//
// Long-lived Node process speaking NDJSON JSON-RPC on stdin/stdout.  One
// headless Chromium process; multiple isolated BrowserContext / Page surfaces.
// Requests on different surfaces are dispatched concurrently; requests on the
// same surface are queued in arrival order.  All diagnostics go to stderr —
// stdout is protocol-only.
//
// RPC methods: ping, open_surface, act, snapshot, goal_view, eval_external,
// close_surface, reset, shutdown.

const fs = require('fs');
const os = require('os');
const path = require('path');
const readline = require('readline');
const { buildSurfaceHtml } = require('./browser_site.cjs');

const startedAt = process.hrtime.bigint();
function elapsedMs() {
  return Math.round(Number(process.hrtime.bigint() - startedAt) / 1e4) / 100; // 2 decimals
}
function round3(n) { return Math.round(Number(n) * 1000) / 1000; }

let pwInfo = null;
let browser = null;
let sharedContext = null;
const surfaces = new Map();
const surfaceQueues = new Map();
const contextBindings = new Set();
const pageToSurface = new Map();
let shuttingDown = false;

const DESTRUCTIVE_ERROR = 'destructive action requires confirmation';
const GEOMETRY = {
  'left': { width: 720, height: 900 },
  'right': { width: 720, height: 900 },
  'top-left': { width: 720, height: 450 },
  'top-right': { width: 720, height: 450 },
  'bottom-left': { width: 720, height: 450 },
  'bottom-right': { width: 720, height: 450 },
  'fill': { width: 1440, height: 900 },
  'center': { width: 720, height: 700 },
};

function writeLine(obj) {
  try {
    process.stdout.write(JSON.stringify(obj) + '\n');
  } catch (e) {
    console.error('stdout write failed:', e && e.message);
  }
}

function logErr(message, err) {
  console.error('[' + elapsedMs() + 'ms] ' + message + (err ? ': ' + (err.stack || err.message || err) : ''));
}

function loadPlaywright() {
  const candidates = [];
  if (process.env.TIDE_PLAYWRIGHT) candidates.push(process.env.TIDE_PLAYWRIGHT);
  candidates.push(path.join(os.homedir(), 'forgotten-sky-sanctuary', 'node_modules', 'playwright'));
  candidates.push('playwright');
  const errors = [];
  for (const cand of candidates) {
    try {
      const mod = require(cand);
      return { pw: mod, path: cand };
    } catch (e) {
      errors.push(cand + ': ' + (e && e.message));
    }
  }
  throw new Error('Cannot load playwright. Set TIDE_PLAYWRIGHT to its node_modules path.\n' + errors.join('\n'));
}

function findChromium() {
  if (process.env.TIDE_CHROMIUM && fs.existsSync(process.env.TIDE_CHROMIUM)) {
    return process.env.TIDE_CHROMIUM;
  }
  const base = path.join(os.homedir(), 'Library', 'Caches', 'ms-playwright');
  try {
    const dirs = fs.readdirSync(base)
      .filter((d) => d.startsWith('chromium_headless_shell-'))
      .sort()
      .reverse();
    for (const d of dirs) {
      const p = path.join(base, d, 'chrome-headless-shell-mac-arm64', 'chrome-headless-shell');
      if (fs.existsSync(p)) return p;
    }
  } catch (e) { /* fall through */ }
  return null; // let Playwright resolve its bundled browser
}

// ---------------------------------------------------------------------------
// In-page runtime: DOM extractor, goal view, observers/event push.  It is
// installed via page.addInitScript and re-asserted after setContent; the
// cleanup guard makes reinstalling on the same document idempotent.
// ---------------------------------------------------------------------------
function tideRuntime() {
  try {
    if (typeof window.__tideRuntimeCleanup === 'function') window.__tideRuntimeCleanup();
  } catch (e) { /* ignore */ }

  let disconnected = false;
  let timers = {};
  let mo = null;

  function extract() {
    const visible = (el) => {
      const r = el.getBoundingClientRect();
      const s = getComputedStyle(el);
      return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none';
    };
    const roleOf = (el) => {
      if (el.dataset && el.dataset.tideRole) return el.dataset.tideRole;
      const tag = el.tagName.toLowerCase();
      if (tag === 'a') return 'link';
      if (tag === 'button') return 'button';
      if (tag === 'textarea') return 'textbox';
      if (tag === 'input') {
        return (el.type === 'search' || el.type === 'text' || el.type === 'password') ? 'textbox' : 'button';
      }
      return tag;
    };
    const labelOf = (el) => String(
      el.getAttribute('aria-label') || el.getAttribute('placeholder') || (el.innerText || '').trim() || ''
    ).trim().slice(0, 160);

    const elements = Array.from(document.querySelectorAll('[data-tide-id]')).filter(visible).map((el) => {
      const r = el.getBoundingClientRect();
      const role = roleOf(el);
      const secure = (el.type === 'password') || el.getAttribute('data-tide-secure') === 'true';
      let actions;
      if (secure) actions = [];
      else if (role === 'textbox') actions = ['click', 'type'];
      else actions = ['click'];
      return {
        id: el.getAttribute('data-tide-id'),
        role: role,
        label: secure ? String(el.getAttribute('aria-label') || '').slice(0, 160) : labelOf(el),
        bounds: [Math.round(r.x), Math.round(r.y), Math.round(r.width), Math.round(r.height)],
        enabled: !el.disabled,
        focused: document.activeElement === el,
        actions: actions,
        // secure fields are never read
        value: secure ? null : (typeof el.value === 'string' ? el.value : null),
        secure: secure,
      };
    });
    const active = document.activeElement;
    const focused = (active && active.getAttribute) ? active.getAttribute('data-tide-id') : null;
    const win = {
      id: 'w1', title: document.title,
      bounds: [0, 0, window.innerWidth, window.innerHeight], focused: true,
    };
    return {
      schema: 'tide.state.v0',
      ts: Date.now() / 1000,
      app: 'browser', bundle: 'chromium',
      window: win,
      url: location.href,
      title: document.title,
      scroll: Math.round(window.scrollY),
      focused_id: focused,
      elements: elements,
      windows: [Object.assign({ app: 'browser' }, win)],
      history: [],
    };
  }

  function goal() {
    const app = window.__tide || (window.__tide = {});
    const q = document.querySelector('[data-tide-id="search-q"]');
    const note = document.querySelector('[data-tide-id="note-body"]');
    const msg = document.querySelector('[data-tide-id="message-input"]');
    const h1 = document.querySelector('main h1') || document.querySelector('h1');
    const active = document.activeElement;
    const rawHash = location.hash || '#home';
    const body = rawHash.slice(1);
    const page = (body.split('?')[0] || 'home');
    if (q) app.input_value = q.value;
    if (note) app.note = note.value;
    if (msg) app.message = msg.value;
    app.hash = rawHash;
    app.page = page;
    app.h1 = h1 ? h1.innerText.trim() : '';
    app.title = document.title;
    app.focused_id = (active && active.getAttribute) ? active.getAttribute('data-tide-id') : null;
    app.scroll = Math.round(window.scrollY);
    return {
      opened: true,
      hash: app.hash,
      page: app.page,
      h1: app.h1,
      title: app.title,
      query: app.query || '',
      input_value: app.input_value || '',
      focused_id: app.focused_id,
      scroll: app.scroll,
      note: app.note || '',
      message: app.message || '',
      sent: !!app.sent,
      deleted: !!app.deleted,
      asked: !!app.asked,
      cart: Array.isArray(app.cart) ? app.cart.slice() : [],
      mutation_count: app.mutation_count || 0,
      nav_count: app.nav_count || 0,
      placement: app.placement || 'center',
      checked_out: !!app.checked_out,
    };
  }

  window.__tideExtract = extract;
  window.__tideGoal = goal;

  function fireEvent(kind, detail, own) {
    if (disconnected) return;
    if (!window.__tideEventsEnabled) return;
    try {
      // Own-action events are telemetry only: skip the expensive DOM
      // extraction.  External events carry snapshot + goal_view for the
      // DomObserver -> SnapshotTracker -> Ledger path.
      const payload = {
        kind: kind, detail: detail, own: !!own,
        snapshot: own ? null : extract(),
        goal_view: own ? null : goal(),
      };
      if (typeof window.__tideDomEvent === 'function') {
        const r = window.__tideDomEvent(payload);
        if (r && typeof r.catch === 'function') r.catch(function () {});
      }
    } catch (e) { /* observer must never break the page */ }
  }

  function schedule(kind, detail, ownOverride) {
    if (disconnected) return;
    if (timers[kind]) return; // leading-window coalescing (~12 ms)
    const own = (ownOverride !== undefined) ? !!ownOverride : !!(window.__tideActionDepth > 0);
    const entry = { detail: detail, own: own };
    timers[kind] = entry;
    setTimeout(function () {
      if (timers[kind] !== entry) return;
      delete timers[kind];
      fireEvent(kind, entry.detail, entry.own);
    }, 12);
  }

  function flush() {
    const kinds = Object.keys(timers);
    for (let i = 0; i < kinds.length; i++) {
      const entry = timers[kinds[i]];
      delete timers[kinds[i]];
      if (entry && entry !== true) fireEvent(kinds[i], entry.detail, entry.own);
    }
  }
  window.__tideFlushPending = flush;

  if (typeof MutationObserver !== 'undefined') {
    mo = new MutationObserver(function (records) {
      if (window.__tide) window.__tide.mutation_count = (window.__tide.mutation_count || 0) + 1;
      schedule('mutation', 'dom mutated (' + records.length + ')');
    });
    try {
      mo.observe(document.documentElement || document, {
        childList: true, subtree: true, attributes: true, characterData: true,
      });
    } catch (e) { /* ignore */ }
  }

  function onHashChange() { schedule('navigation', 'hash ' + location.hash); }
  function onTideNavigate() { schedule('navigation', 'route ' + location.hash); }
  function onPopState() { schedule('navigation', 'popstate ' + location.hash); }
  function onInput(e) {
    const t = e && e.target;
    const id = t && t.getAttribute ? t.getAttribute('data-tide-id') : '';
    schedule('input', 'input ' + (id || ''));
  }
  function onChange(e) { onInput(e); }
  function onFocusIn(e) {
    const t = e && e.target;
    const id = t && t.getAttribute ? t.getAttribute('data-tide-id') : '';
    schedule('focus', 'focus ' + (id || ''));
  }
  function onScroll() {
    const own = window.__tideScrollOwned === true || (window.__tideActionDepth > 0);
    window.__tideScrollOwned = false;
    schedule('scroll', 'scrollY ' + Math.round(window.scrollY), own);
  }

  window.addEventListener('hashchange', onHashChange);
  window.addEventListener('popstate', onPopState);
  window.addEventListener('tide:navigate', onTideNavigate);
  window.addEventListener('scroll', onScroll, true);
  document.addEventListener('input', onInput, true);
  document.addEventListener('change', onChange, true);
  document.addEventListener('focusin', onFocusIn, true);

  window.__tideRuntimeCleanup = function () {
    disconnected = true;
    var keys = Object.keys(timers);
    for (var i = 0; i < keys.length; i++) {
      try { clearTimeout(timers[keys[i]]); } catch (e) { /* ignore */ }
    }
    timers = {};
    try { if (mo) mo.disconnect(); } catch (e) { /* ignore */ }
    try { window.removeEventListener('hashchange', onHashChange); } catch (e) { /* ignore */ }
    try { window.removeEventListener('popstate', onPopState); } catch (e) { /* ignore */ }
    try { window.removeEventListener('tide:navigate', onTideNavigate); } catch (e) { /* ignore */ }
    try { window.removeEventListener('scroll', onScroll, true); } catch (e) { /* ignore */ }
    try { document.removeEventListener('input', onInput, true); } catch (e) { /* ignore */ }
    try { document.removeEventListener('change', onChange, true); } catch (e) { /* ignore */ }
    try { document.removeEventListener('focusin', onFocusIn, true); } catch (e) { /* ignore */ }
  };
}

// ---------------------------------------------------------------------------
// Event emission
// ---------------------------------------------------------------------------
async function attachContextBinding(context) {
  if (contextBindings.has(context)) return;
  contextBindings.add(context);
  await context.exposeBinding('__tideDomEvent', (source, payload) => {
    const s = pageToSurface.get(source.page);
    if (!s || s.closed) return;
    const p = payload || {};
    if (p.goal_view && p.goal_view.hash) s.lastInPageHash = p.goal_view.hash;
    emitSurfaceEvent(s, p);
  });
}

function emitSurfaceEvent(s, payload) {
  if (!s || s.closed || !s.ready) return;
  const own = payload.own === true;
  const ev = {
    type: 'event',
    surface: s.key,
    kind: String(payload.kind || 'mutation'),
    detail: String(payload.detail || ''),
    own: own,
    t_ms: elapsedMs(),
  };
  // Own-action events are telemetry only (no ledger/cache update), so they
  // travel without the full DOM snapshot; external events carry snapshot +
  // goal_view for DomObserver -> SnapshotTracker -> Ledger.ingest_snapshot.
  if (!own) {
    ev.snapshot = payload.snapshot || null;
    ev.goal_view = payload.goal_view || null;
  }
  writeLine(ev);
}

function onPageNavigation(s, url) {
  if (!s || s.closed || !s.ready) return;
  if (url && url === s.lastNavUrl) return;
  if (url) s.lastNavUrl = url;
  const hashAt = url ? url.indexOf('#') : -1;
  const hash = hashAt >= 0 ? url.slice(hashAt) : '';
  if (hash && s.lastInPageHash === hash) return; // in-page hashchange already pushed it
  const own = !!s.inAction || (Date.now() - (s.lastActionAt || 0) < 100);
  s.page.evaluate(() => ({
    snapshot: window.__tideExtract ? window.__tideExtract() : null,
    goal_view: window.__tideGoal ? window.__tideGoal() : null,
  })).then((got) => {
    if (!got || !got.snapshot || s.closed) return;
    const ev = {
      type: 'event', surface: s.key, kind: 'navigation', own: own,
      detail: 'page ' + (url || ''), t_ms: elapsedMs(),
    };
    if (!own) { ev.snapshot = got.snapshot; ev.goal_view = got.goal_view; }
    writeLine(ev);
  }).catch(() => {});
}

// ---------------------------------------------------------------------------
// Surface lifecycle
// ---------------------------------------------------------------------------
async function openSurface(params) {
  const key = String(params.key || '');
  if (!key) throw new Error('open_surface requires key');
  if (surfaces.has(key)) await closeSurface(key);
  const start = String(params.start || 'home');
  const nodeCount = Number(params.node_count || params.nodeCount || 0);
  const viewport = params.viewport || { width: 1000, height: 800 };
  let context;
  let ownsContext;
  if (params.context_mode === 'page') {
    if (!sharedContext) {
      sharedContext = await browser.newContext({ viewport });
      await attachContextBinding(sharedContext);
    }
    context = sharedContext;
    ownsContext = false;
  } else {
    context = await browser.newContext({ viewport });
    ownsContext = true;
    await attachContextBinding(context);
  }
  const page = await context.newPage();
  const s = { key, context, page, ownsContext, closed: false, lastNavUrl: '', ready: false, inAction: false, lastActionAt: 0 };
  pageToSurface.set(page, s);
  page.on('framenavigated', (frame) => {
    try { if (frame === page.mainFrame()) onPageNavigation(s, frame.url()); } catch (e) { /* ignore */ }
  });
  page.on('load', () => { try { onPageNavigation(s, page.url()); } catch (e) { /* ignore */ } });
  await page.addInitScript(tideRuntime);
  await page.goto('about:blank').catch(() => {});
  await page.setContent(buildSurfaceHtml({ nodeCount }), { waitUntil: 'load' });
  await page.evaluate(tideRuntime);
  await page.evaluate((h) => {
    if (window.__tideGo) window.__tideGo('#' + h);
    else location.hash = '#' + h;
  }, start);
  // Drop coalesced events from initial fixture construction, then enable push.
  await page.evaluate(() => {
    if (typeof window.__tideFlushPending === 'function') window.__tideFlushPending();
  });
  await page.evaluate(() => { window.__tideEventsEnabled = true; });
  s.ready = true;
  surfaces.set(key, s);
  const got = await page.evaluate(() => ({
    snapshot: window.__tideExtract ? window.__tideExtract() : null,
    goal_view: window.__tideGoal ? window.__tideGoal() : null,
  }));
  return got;
}

async function closeSurface(key) {
  const s = surfaces.get(key);
  if (!s) return { closed: null };
  s.closed = true;
  s.ready = false;
  surfaces.delete(key);
  pageToSurface.delete(s.page);
  try {
    if (s.ownsContext) { await s.context.close(); contextBindings.delete(s.context); }
    else await s.page.close();
  } catch (e) { logErr('close surface ' + key, e); }
  return { closed: key };
}

// ---------------------------------------------------------------------------
// Action execution with defense-in-depth guards
// ---------------------------------------------------------------------------
function rawElementId(key, eid) {
  let s = String(eid || '');
  if (s.startsWith(key + '.')) s = s.slice(key.length + 1);
  return s;
}

function cssAttrValue(v) {
  return String(v).replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

async function targetInfo(s, rawId) {
  const sel = '[data-tide-id="' + cssAttrValue(rawId) + '"]';
  const loc = s.page.locator(sel).first();
  const count = await loc.count();
  if (count === 0) return { loc: null };
  const info = await loc.evaluate((el) => ({
    secure: (el.type === 'password') || el.getAttribute('data-tide-secure') === 'true',
    disabled: !!el.disabled,
    destructive: el.getAttribute('data-tide-destructive') === 'true',
    tag: el.tagName,
  }));
  return { loc, info };
}

function failRes(effect) {
  return { ok: false, verified: false, effect: effect, error: effect };
}

async function performAction(s, action) {
  const page = s.page;
  if (!action || typeof action !== 'object') return failRes('action must be an object');
  if ('x' in action || 'y' in action) return failRes('raw coordinates are not allowed; use an element_id from the snapshot');
  const op = action.op;
  const key = s.key;

  try {
    if (op === 'wait') {
      const ms = Math.max(0, Math.min(5000, Number(action.ms || 0)));
      if (ms > 0) await page.waitForTimeout(ms);
      return { ok: true, verified: true, effect: 'waited ' + ms + ' ms', error: null };
    }

    if (op === 'done') {
      return { ok: true, verified: true, effect: String(action.summary || 'done'), error: null };
    }

    if (op === 'open_app') {
      const name = String(action.app || '').toLowerCase();
      if (name === key.toLowerCase() || name === 'browser' || name === 'chromium' || name === 'tide') {
        return { ok: true, verified: true, effect: 'focused ' + key, error: null };
      }
      return failRes('unknown app ' + JSON.stringify(action.app) + ' on surface ' + key);
    }

    if (op === 'focus_window') {
      const name = String(action.app || '').toLowerCase();
      if (name === key.toLowerCase() || name === 'browser' || name === 'chromium' || name === 'tide') {
        return { ok: true, verified: true, effect: 'focused ' + key, error: null };
      }
      return failRes('no window for ' + JSON.stringify(action.app) + ' on surface ' + key);
    }

    if (op === 'set_window') {
      const where = action.where;
      const geo = GEOMETRY[where];
      if (!geo) return failRes('unknown placement ' + JSON.stringify(where));
      await page.setViewportSize({ width: geo.width, height: geo.height });
      await page.evaluate((w) => { if (window.__tide) window.__tide.placement = w; }, where);
      return { ok: true, verified: true, effect: 'window → ' + where, error: null };
    }

    if (op === 'undo') return failRes('undo is not implemented in the browser fixture');
    return failRes('unsupported op: ' + op);
  } catch (e) {
    return failRes(String((e && e.message) || e).slice(0, 240));
  }
}

async function actOn(key, action, allowDestructive) {
  const s = surfaces.get(key);
  if (!s || s.closed) throw new Error('no such surface: ' + key);
  const t0 = process.hrtime.bigint();
  const op = action && typeof action === 'object' ? action.op : null;
  const finishLatency = () => round3(Number(process.hrtime.bigint() - t0) / 1e6);
  s.inAction = true;
  s.lastActionAt = Date.now();
  try {

  if (action && typeof action === 'object' && !('x' in action) && !('y' in action)) {
    // Fast paths for click / scroll / ask / type / press.  The in-page
    // depth counter is released ~30 ms after the action so coalesced
    // MutationObserver/navigation events remain attributed to our own action;
    // eval_external clears the depth counter before external JS runs.
    if (op === 'click') {
      const raw = rawElementId(key, action.element_id);
      const evRes = await s.page.evaluate(({ rawId, allowDestructive: allow }) => {
        const esc = (v) => String(v).replace(/\\/g, '\\\\').replace(/"/g, '\\"');
        window.__tideActionDepth = (window.__tideActionDepth || 0) + 1;
        setTimeout(() => { window.__tideActionDepth = Math.max(0, (window.__tideActionDepth || 1) - 1); }, 30);
        let status = 'ok';
        try {
          const el = document.querySelector('[data-tide-id="' + esc(rawId) + '"]');
          if (!el) status = 'missing';
          else if (el.type === 'password' || el.getAttribute('data-tide-secure') === 'true') status = 'secure';
          else if (el.disabled) status = 'disabled';
          else if (el.getAttribute('data-tide-destructive') === 'true' && !allow) status = 'destructive';
          else el.click();
        } catch (e) { status = 'exception:' + String((e && e.message) || e); }
        let snapshot = null, goalView = null;
        try { snapshot = window.__tideExtract(); goalView = window.__tideGoal(); } catch (e) { /* ignore */ }
        return { status: status, snapshot: snapshot, goal_view: goalView };
      }, { rawId: raw, allowDestructive: !!allowDestructive });
      let ok = true, error = null, effect = 'clicked ' + raw;
      if (evRes.status === 'missing') { ok = false; error = effect = 'element ' + JSON.stringify(raw) + ' not found'; }
      else if (evRes.status === 'secure') { ok = false; error = effect = 'secure field is refused'; }
      else if (evRes.status === 'disabled') { ok = false; error = effect = 'element ' + JSON.stringify(raw) + ' is disabled'; }
      else if (evRes.status === 'destructive') { ok = false; error = effect = DESTRUCTIVE_ERROR; }
      else if (String(evRes.status).startsWith('exception:')) { ok = false; error = effect = String(evRes.status).slice(10); }
      return {
        ok: ok, verified: ok, effect: effect, error: error, latency_ms: finishLatency(),
        snapshot: evRes.snapshot, goal_view: evRes.goal_view,
      };
    }

    if (op === 'scroll') {
      const dy = Number(action.amount || 0) * 100 * (action.direction === 'down' ? 1 : -1);
      const evRes = await s.page.evaluate((d) => {
        window.__tideScrollOwned = true;
        window.__tideActionDepth = (window.__tideActionDepth || 0) + 1;
        setTimeout(() => { window.__tideActionDepth = Math.max(0, (window.__tideActionDepth || 1) - 1); }, 30);
        try { window.scrollBy(0, d); } catch (e) { /* ignore */ }
        let snapshot = null, goalView = null;
        try { snapshot = window.__tideExtract(); goalView = window.__tideGoal(); } catch (e) { /* ignore */ }
        return { snapshot: snapshot, goal_view: goalView };
      }, dy);
      return {
        ok: true, verified: true, effect: 'scrolled ' + dy, error: null,
        latency_ms: finishLatency(), snapshot: evRes.snapshot, goal_view: evRes.goal_view,
      };
    }

    if (op === 'ask') {
      const evRes = await s.page.evaluate(() => {
        if (window.__tide) window.__tide.asked = true;
        let snapshot = null, goalView = null;
        try { snapshot = window.__tideExtract(); goalView = window.__tideGoal(); } catch (e) { /* ignore */ }
        return { snapshot: snapshot, goal_view: goalView };
      });
      return {
        ok: true, verified: true, effect: 'asked: ' + String(action.question || ''), error: null,
        latency_ms: finishLatency(), snapshot: evRes.snapshot, goal_view: evRes.goal_view,
      };
    }

    if (op === 'type') {
      let raw = null;
      let fail = null;
      if (action.element_id) {
        raw = rawElementId(key, action.element_id);
        const evRes = await s.page.evaluate(({ rawId, allowDestructive: allow }) => {
          const esc = (v) => String(v).replace(/\\/g, '\\\\').replace(/"/g, '\\"');
          const el = document.querySelector('[data-tide-id="' + esc(rawId) + '"]');
          if (!el) return { status: 'missing' };
          if (el.type === 'password' || el.getAttribute('data-tide-secure') === 'true') return { status: 'secure' };
          if (el.disabled) return { status: 'disabled' };
          if (el.getAttribute('data-tide-destructive') === 'true' && !allow) return { status: 'destructive' };
          window.__tideActionDepth = (window.__tideActionDepth || 0) + 1;
          el.focus();
          if (typeof el.value === 'string' && typeof el.setSelectionRange === 'function') {
            try { el.setSelectionRange(el.value.length, el.value.length); } catch (e) { /* ignore */ }
          }
          return { status: 'ok' };
        }, { rawId: raw, allowDestructive: !!allowDestructive });
        if (evRes.status === 'missing') fail = 'element ' + JSON.stringify(raw) + ' not found';
        else if (evRes.status === 'secure') fail = 'secure field is refused';
        else if (evRes.status === 'disabled') fail = 'element ' + JSON.stringify(raw) + ' is disabled';
        else if (evRes.status === 'destructive') fail = DESTRUCTIVE_ERROR;
      } else {
        // Typing without an explicit element_id targets document.activeElement,
        // so it must pass the same defense-in-depth guards before any text is
        // inserted.  Non-editable active elements are refused as 'nofocus'.
        const evRes = await s.page.evaluate(({ allowDestructive: allow }) => {
          const el = document.activeElement;
          if (!el || el === document.body || el === document.documentElement) return { status: 'nofocus' };
          const tag = String(el.tagName || '').toUpperCase();
          const type = String(el.type || '').toLowerCase();
          const nonTextTypes = ['button', 'checkbox', 'radio', 'submit', 'reset', 'file', 'image', 'range', 'color', 'hidden'];
          const editable = tag === 'TEXTAREA' || el.isContentEditable === true
            || (tag === 'INPUT' && !nonTextTypes.includes(type));
          if (!editable) return { status: 'nofocus' };
          if (el.type === 'password' || el.getAttribute('data-tide-secure') === 'true') return { status: 'secure' };
          if (el.disabled) return { status: 'disabled' };
          if (el.getAttribute('data-tide-destructive') === 'true' && !allow) return { status: 'destructive' };
          window.__tideActionDepth = (window.__tideActionDepth || 0) + 1;
          if (typeof el.value === 'string' && typeof el.setSelectionRange === 'function') {
            try { el.setSelectionRange(el.value.length, el.value.length); } catch (e) { /* ignore */ }
          }
          return { status: 'ok' };
        }, { allowDestructive: !!allowDestructive });
        if (evRes.status === 'nofocus') fail = 'no focused field and no element_id given';
        else if (evRes.status === 'secure') fail = 'secure field is refused';
        else if (evRes.status === 'disabled') fail = 'focused element is disabled';
        else if (evRes.status === 'destructive') fail = DESTRUCTIVE_ERROR;
      }
      if (fail) {
        const got = await s.page.evaluate(() => ({
          snapshot: window.__tideExtract ? window.__tideExtract() : null,
          goal_view: window.__tideGoal ? window.__tideGoal() : null,
        }));
        return { ok: false, verified: false, effect: fail, error: fail,
                 latency_ms: finishLatency(), snapshot: got.snapshot, goal_view: got.goal_view };
      }
      // Literal text insertion via CDP Input.insertText (real Chromium input
      // event, one round trip).  type never presses Enter — submit is always
      // a separate `press` action.
      await s.page.keyboard.insertText(String(action.text));
      const got = await s.page.evaluate(() => {
        setTimeout(() => { window.__tideActionDepth = Math.max(0, (window.__tideActionDepth || 1) - 1); }, 30);
        return {
          snapshot: window.__tideExtract ? window.__tideExtract() : null,
          goal_view: window.__tideGoal ? window.__tideGoal() : null,
        };
      });
      return {
        ok: true, verified: true,
        effect: raw ? 'typed into ' + raw : 'typed into focused element', error: null,
        latency_ms: finishLatency(), snapshot: got.snapshot, goal_view: got.goal_view,
      };
    }

    if (op === 'press') {
      await s.page.evaluate(() => { window.__tideActionDepth = (window.__tideActionDepth || 0) + 1; });
      await s.page.keyboard.press(String(action.key));
      const got = await s.page.evaluate(() => {
        setTimeout(() => { window.__tideActionDepth = Math.max(0, (window.__tideActionDepth || 1) - 1); }, 30);
        return {
          snapshot: window.__tideExtract ? window.__tideExtract() : null,
          goal_view: window.__tideGoal ? window.__tideGoal() : null,
        };
      });
      return {
        ok: true, verified: true, effect: 'pressed ' + action.key, error: null,
        latency_ms: finishLatency(), snapshot: got.snapshot, goal_view: got.goal_view,
      };
    }
  }

  // Generic path: wait / done / open_app / focus_window / set_window / undo /
  // invalid actions, with the same guards and snapshot extraction.
  s.inAction = true;
  try { await s.page.evaluate(() => { window.__tideActionDepth = (window.__tideActionDepth || 0) + 1; }); } catch (e) { /* ignore */ }
  let res;
  try {
    res = await performAction(s, action);
  } finally {
    try { await s.page.evaluate(() => { window.__tideActionDepth = Math.max(0, (window.__tideActionDepth || 1) - 1); }); } catch (e) { /* ignore */ }
  }
  let snapshot = null;
  let goalView = null;
  try {
    const got = await s.page.evaluate(() => ({
      snapshot: window.__tideExtract ? window.__tideExtract() : null,
      goal_view: window.__tideGoal ? window.__tideGoal() : null,
    }));
    snapshot = got.snapshot;
    goalView = got.goal_view;
  } catch (e) { logErr('post-action extraction ' + key, e); }
  s.inAction = false;
  return {
    ok: !!res.ok,
    verified: !!res.verified,
    effect: res.effect || '',
    error: res.error || null,
    latency_ms: finishLatency(),
    snapshot: snapshot,
    goal_view: goalView,
  };
  } finally {
    s.inAction = false;
    s.lastActionAt = Date.now();
  }
}

async function snapshotOn(key) {
  const s = surfaces.get(key);
  if (!s || s.closed) throw new Error('no such surface: ' + key);
  const t0 = process.hrtime.bigint();
  const snapshot = await s.page.evaluate(() => window.__tideExtract());
  const ms = Number(process.hrtime.bigint() - t0) / 1e6;
  return { snapshot: snapshot, eval_ms: round3(ms) };
}

async function goalViewRpc(params) {
  if (params && params.key) {
    const s = surfaces.get(params.key);
    if (!s || s.closed) throw new Error('no such surface: ' + params.key);
    return { goal_view: await s.page.evaluate(() => window.__tideGoal()) };
  }
  const entries = Array.from(surfaces.values()).filter((s) => !s.closed);
  const views = {};
  for (const s of entries) {
    try {
      views[s.key] = await s.page.evaluate(() => window.__tideGoal());
    } catch (e) {
      views[s.key] = null;
    }
  }
  return { goal_views: views };
}

async function evalExternal(key, js) {
  const s = surfaces.get(key);
  if (!s || s.closed) throw new Error('no such surface: ' + key);
  const t0 = process.hrtime.bigint();
  // External JS is not our action: clear attribution so its DOM events are
  // pushed with own=false and become external ledger revisions.
  s.lastActionAt = 0;
  await s.page.evaluate(() => { window.__tideActionDepth = 0; window.__tideScrollOwned = false; });
  await s.page.evaluate((src) => { return (0, eval)(src); }, String(js));
  const ms = Number(process.hrtime.bigint() - t0) / 1e6;
  return { ok: true, eval_ms: round3(ms) };
}

function pingInfo() {
  return {
    playwright_path: pwInfo ? pwInfo.path : null,
    chromium_path: chromiumPath,
    node_version: process.version,
    worker_pid: process.pid,
    node_executable: process.execPath,
  };
}

// ---------------------------------------------------------------------------
// RPC dispatch
// ---------------------------------------------------------------------------
let chromiumPath = null;

function enqueueSurface(key, fn) {
  const k = String(key);
  const prev = surfaceQueues.get(k) || Promise.resolve();
  const run = prev.then(fn, fn);
  surfaceQueues.set(k, run.catch(() => {}));
  return run;
}

async function resetAllSafe() {
  // close surfaces one by one (contexts tracked through surface objects)
  const entries = Array.from(surfaces.values());
  for (const s of entries) {
    try { await closeSurface(s.key); } catch (e) { /* ignore */ }
  }
  try {
    if (sharedContext) { await sharedContext.close().catch(() => {}); sharedContext = null; }
  } catch (e) { /* ignore */ }
  contextBindings.clear();
  return { reset: true };
}

function handleRequest(msg) {
  const id = msg.id;
  const method = msg.method;
  const params = msg.params || {};
  let work;
  try {
    if (method === 'ping') work = Promise.resolve(pingInfo());
    else if (method === 'open_surface') work = enqueueSurface(params.key, () => openSurface(params));
    else if (method === 'act') work = enqueueSurface(params.key, () => actOn(params.key, params.action, !!params.allow_destructive));
    else if (method === 'snapshot') work = enqueueSurface(params.key, () => snapshotOn(params.key));
    else if (method === 'goal_view') work = goalViewRpc(params);
    else if (method === 'eval_external') work = enqueueSurface(params.key, () => evalExternal(params.key, params.js));
    else if (method === 'close_surface') work = enqueueSurface(params.key, () => closeSurface(params.key));
    else if (method === 'reset') work = resetAllSafe();
    else if (method === 'shutdown') {
      work = (async () => {
        await resetAllSafe();
        await browser.close().catch(() => {});
        return { closed: true };
      })();
    } else work = Promise.reject(new Error('unknown method: ' + method));
  } catch (e) {
    work = Promise.reject(e);
  }
  work.then(
    (result) => {
      writeLine({ type: 'response', id: id, ok: true, result: result === undefined ? null : result });
      if (method === 'shutdown') {
        setTimeout(() => process.exit(0), 5);
      }
    },
    (err) => {
      writeLine({ type: 'response', id: id, ok: false, error: String((err && err.message) || err) });
      if (method === 'shutdown') setTimeout(() => process.exit(0), 5);
    }
  );
}

async function gracefulClose() {
  if (shuttingDown) return;
  shuttingDown = true;
  try { await resetAllSafe(); } catch (e) { /* ignore */ }
  try { if (browser) await browser.close(); } catch (e) { /* ignore */ }
  process.exit(0);
}

(async function main() {
  pwInfo = loadPlaywright();
  chromiumPath = findChromium();
  const launchOpts = { headless: true, args: ['--disable-background-timer-throttling', '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding', '--disable-features=CalculateNativeWinOcclusion'] };
  if (chromiumPath) launchOpts.executablePath = chromiumPath;
  browser = await pwInfo.pw.chromium.launch(launchOpts);
  browser.on('disconnected', () => {
    if (!shuttingDown) { logErr('browser disconnected'); setTimeout(() => process.exit(1), 10); }
  });

  const rl = readline.createInterface({ input: process.stdin, terminal: false });
  rl.on('line', (line) => {
    const text = String(line || '').trim();
    if (!text) return;
    let msg;
    try { msg = JSON.parse(text); } catch (e) {
      logErr('invalid JSON line: ' + text.slice(0, 120));
      return;
    }
    if (!msg || typeof msg !== 'object' || typeof msg.method !== 'string') {
      logErr('invalid RPC envelope');
      return;
    }
    handleRequest(msg);
  });
  rl.on('close', () => { gracefulClose().catch(() => process.exit(0)); });
})().catch((err) => {
  logErr('worker startup failed', err);
  process.exit(1);
});

process.on('SIGTERM', () => { gracefulClose().catch(() => process.exit(0)); });
process.on('SIGINT', () => { gracefulClose().catch(() => process.exit(0)); });
process.on('uncaughtException', (err) => { logErr('uncaughtException', err); });
process.on('unhandledRejection', (err) => { logErr('unhandledRejection', err); });

