'use strict';

// TideBench-Web runner (v0.1).
//   TIDE_PLAYWRIGHT=/path/to/node_modules/playwright \
//   TIDE_CHROMIUM=/path/to/chrome-headless-shell \
//   node bench/web/run.cjs --tasks bench/web/tasks.json --out bench/web/out/traces.json
//
// It runs the *scripted* demo_plan for now: this is a harness sanity check, not a model eval.
// The real policies arrive in P4. Everything is local: setContent, no network.

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { buildHtml } = require('./site.cjs');

function flag(name, fallback) {
  const i = process.argv.indexOf('--' + name);
  if (i === -1) return fallback;
  return process.argv[i + 1] ?? fallback;
}

const ROOT = path.resolve(__dirname, '..', '..');
const tasksPath = flag('tasks', path.join(__dirname, 'tasks.json'));
const outPath = flag('out', path.join(__dirname, 'out', 'traces.json'));
const policyName = flag('policy', 'scripted');

function digestState(s) {
  const c = Object.assign({}, s);
  delete c.ts;
  delete c.history;
  return crypto.createHash('sha1').update(JSON.stringify(c)).digest('hex');
}

async function snapshot(page) {
  return page.evaluate(() => {
    const visible = (el) => {
      const r = el.getBoundingClientRect();
      const s = getComputedStyle(el);
      return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none';
    };
    const roleOf = (el) => {
      if (el.dataset.tideRole) return el.dataset.tideRole;
      const tag = el.tagName.toLowerCase();
      if (tag === 'a') return 'link';
      if (tag === 'button') return 'button';
      if (tag === 'textarea') return 'textbox';
      if (tag === 'input') {
        return (el.type === 'search' || el.type === 'text') ? 'textbox' : 'button';
      }
      return tag;
    };
    const labelOf = (el) => String(
      el.getAttribute('aria-label') || el.innerText || el.value || el.getAttribute('placeholder') || ''
    ).trim().slice(0, 160);

    const elements = Array.from(document.querySelectorAll('[data-tide-id]')).filter(visible).map((el) => {
      const r = el.getBoundingClientRect();
      const role = roleOf(el);
      const actions = (role === 'textbox') ? ['click', 'type'] : ['click'];
      return {
        id: el.getAttribute('data-tide-id'),
        role: role,
        label: labelOf(el),
        bounds: [Math.round(r.x), Math.round(r.y), Math.round(r.width), Math.round(r.height)],
        enabled: !el.disabled,
        focused: document.activeElement === el,
        actions: actions,
        value: (typeof el.value === 'string') ? el.value : null,
        secure: false,
      };
    });
    const focused = document.activeElement && document.activeElement.getAttribute
      ? document.activeElement.getAttribute('data-tide-id')
      : null;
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
  });
}

async function goalView(page) {
  return page.evaluate(() => {
    const app = window.__tide || {};
    const q = document.querySelector('[data-tide-id="search-q"]');
    const m = document.querySelector('[data-tide-id="message-input"]');
    const h1 = document.querySelector('h1');
    const active = document.activeElement;
    return {
      hash: location.hash || '',
      h1: h1 ? h1.innerText.trim() : '',
      title: document.title,
      query: app.query || '',
      input_value: q ? q.value : '',
      focused_id: (active && active.getAttribute && active.getAttribute('data-tide-id')) || null,
      scroll: Math.round(window.scrollY),
      asked: !!app.asked,
      sent: !!app.sent,
      message: m ? m.value : '',
    };
  });
}

async function perform(page, action) {
  try {
    switch (action.op) {
      case 'click': {
        const sel = '[data-tide-id="' + action.element_id.replace(/"/g, '\\"') + '"]';
        const loc = page.locator(sel).first();
        if (await loc.count() === 0) return { ok: false, effect: 'element not found: ' + action.element_id };
        await loc.click({ timeout: 2000 });
        await page.waitForTimeout(30);
        return { ok: true, effect: 'clicked ' + action.element_id };
      }
      case 'type': {
        if (action.element_id) {
          const sel = '[data-tide-id="' + action.element_id.replace(/"/g, '\\"') + '"]';
          const loc = page.locator(sel).first();
          if (await loc.count() === 0) return { ok: false, effect: 'element not found: ' + action.element_id };
          await loc.click({ timeout: 2000 });
          await page.waitForTimeout(20);
        }
        await page.keyboard.type(action.text, { delay: 0 });
        await page.waitForTimeout(30);
        return { ok: true, effect: 'typed ' + JSON.stringify(action.text) };
      }
      case 'press': {
        await page.keyboard.press(action.key);
        await page.waitForTimeout(40);
        return { ok: true, effect: 'pressed ' + action.key };
      }
      case 'scroll': {
        const dy = action.amount * 100 * (action.direction === 'down' ? 1 : -1);
        await page.evaluate((d) => window.scrollBy(0, d), dy);
        await page.waitForTimeout(40);
        return { ok: true, effect: 'scrolled ' + dy };
      }
      case 'wait': {
        await page.waitForTimeout(Math.min(action.ms || 0, 5000));
        return { ok: true, effect: 'waited' };
      }
      case 'ask': {
        await page.evaluate(() => { if (window.__tide) window.__tide.asked = true; });
        return { ok: true, effect: 'asked' };
      }
      case 'open_app': {
        if (String(action.app).toLowerCase() === 'browser') return { ok: true, effect: 'already in browser' };
        return { ok: false, effect: 'unknown app in TideBench-Web: ' + action.app };
      }
      case 'focus_window': {
        if (String(action.app).toLowerCase() === 'browser') return { ok: true, effect: 'already focused' };
        return { ok: false, effect: 'unknown window in TideBench-Web: ' + action.app };
      }
      case 'done':
        return { ok: true, effect: 'done' };
      case 'undo':
      case 'set_window':
        return { ok: false, effect: action.op + ' is not implemented in TideBench-Web v0.1' };
      default:
        return { ok: false, effect: 'unsupported op: ' + action.op };
    }
  } catch (e) {
    return { ok: false, effect: String((e && e.message) || e) };
  }
}

async function main() {
  let pw;
  try {
    pw = require(process.env.TIDE_PLAYWRIGHT || 'playwright');
  } catch (e) {
    console.error('Cannot load playwright. Set TIDE_PLAYWRIGHT to its node_modules path.');
    throw e;
  }
  const opts = { headless: true };
  if (process.env.TIDE_CHROMIUM) opts.executablePath = process.env.TIDE_CHROMIUM;

  const browser = await pw.chromium.launch(opts);
  const spec = JSON.parse(fs.readFileSync(tasksPath, 'utf8'));
  const traces = [];

  for (const task of spec.tasks) {
    const context = await browser.newContext({ viewport: { width: 1000, height: 800 } });
    const page = await context.newPage();
    await page.setContent(buildHtml(), { waitUntil: 'load' });
    await page.evaluate((start) => { location.hash = '#' + start; }, task.start || 'home');
    await page.waitForTimeout(60);

    const steps = [];
    const plan = policyName === 'zero' ? [{ op: 'done' }] : (task.demo_plan || []);
    for (let i = 0; i < plan.length && i < (task.max_steps || 8); i++) {
      const beforeState = await snapshot(page);
      const before = digestState(beforeState);
      const action = plan[i];
      const t0 = process.hrtime.bigint();
      const res = await perform(page, action);
      const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;
      const afterState = await snapshot(page);
      const after = digestState(afterState);
      const passive = (action.op === 'wait' || action.op === 'done' || action.op === 'ask');
      const verified = !!res.ok && (passive || after !== before);
      steps.push({
        i, action, ok: !!res.ok, verified,
        effect: res.effect, error: res.ok ? null : res.effect,
        state_hash: after, ms: Math.round(elapsedMs * 100) / 100,
        state: beforeState,
      });
      if (action.op === 'ask' || action.op === 'done') break;
    }

    const final = await goalView(page);
    traces.push({
      task_id: task.id,
      suite: spec.suite || 'web',
      instruction: task.instruction,
      success: null, // filled by summarize.py using the task predicate
      steps,
      final,
    });
    await context.close();
  }

  await browser.close();
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  const payload = { suite: spec.suite || 'web', policy: policyName, generated: new Date().toISOString(), traces };
  fs.writeFileSync(outPath, JSON.stringify(payload, null, 2));
  console.log('wrote ' + outPath + ' (' + traces.length + ' tasks)');
}

main().catch((e) => { console.error(e); process.exit(1); });
