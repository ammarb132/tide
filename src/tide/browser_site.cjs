'use strict';

// Tide multi-surface web fixture (round 5).
//
// One self-contained, zero-network HTML/JS document builder.  Every surface
// is its own Chromium context/page; hash/History routing selects a page,
// every interactive control carries a stable data-tide-id, and window.__tide
// tracks the declarative per-page goal state.  There are NO artificial sleeps
// in any handler: DOM changes happen synchronously in the event handlers
// (hash routing, input, keydown, click, scroll) and are observed by the
// worker's MutationObserver.

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, function (c) {
    return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
  });
}

function buildSurfaceHtml(options) {
  options = options || {};
  const nodeCount = Math.max(0, Math.min(2000, Math.trunc(Number(options.nodeCount) || 0)));

  // The fixture script is plain browser JS embedded in the document.
  const script = String.raw`
(function () {
  'use strict';
  var app = window.__tide = window.__tide || {};
  app.query = app.query || '';
  app.input_value = app.input_value || '';
  app.asked = !!app.asked;
  app.sent = !!app.sent;
  app.deleted = !!app.deleted;
  app.note = app.note || '';
  app.message = app.message || '';
  app.cart = Array.isArray(app.cart) ? app.cart : [];
  app.mutation_count = app.mutation_count || 0;
  app.nav_count = app.nav_count || 0;
  app.placement = app.placement || 'center';
  app.hash = app.hash || (location.hash || '#home');
  app.page = app.page || 'home';
  app.h1 = app.h1 || '';
  app.title = app.title || document.title;
  app.focused_id = app.focused_id || null;
  app.scroll = app.scroll || 0;
  app.checked_out = !!app.checked_out;

  var NODE_COUNT = __NODE_COUNT__;
  var appEl = document.getElementById('app');

  function esc(s) { return String(s).replace(/[&<>"']/g, function (c) {
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }

  function go(hash) {
    if (!hash) hash = '#home';
    if (hash.charAt(0) !== '#') hash = '#' + hash;
    var changed = location.hash !== hash;
    if (changed) {
      // History API routing: no browser-level navigation commit for our own
      // in-page clicks (external location.hash changes still fire hashchange).
      try { history.replaceState(null, '', hash); } catch (e) { location.hash = hash; }
    }
    render();
    if (changed) {
      try {
        window.dispatchEvent(new CustomEvent('tide:navigate', { detail: { hash: hash } }));
      } catch (e) { /* ignore */ }
    }
  }

  function route() {
    var raw = (location.hash || '#home').slice(1);
    var page = (raw.split('?')[0] || 'home');
    var q = '';
    var qi = raw.indexOf('?q=');
    if (qi >= 0) {
      try { q = decodeURIComponent(raw.slice(qi + 3)); } catch (e) { q = raw.slice(qi + 3); }
    }
    return { raw: raw, page: page, q: q };
  }

  function render() {
    var r = route();
    var page = r.page;
    var html = '';
    var title = 'Tide — ' + page;

    if (page === 'home') {
      title = 'Home — Tide';
      html = '<h1>Welcome to Tide</h1><p>Pick a page above.</p>'
        + '<a class="card" data-tide-id="home-video-a" href="#watch-a">How to Bake Sourdough Bread</a>'
        + '<a class="card" data-tide-id="home-video-b" href="#watch-b">Bike Repair Basics</a>'
        + '<a class="card" data-tide-id="home-video-c" href="#watch-c">A Day in the Mountains</a>';
      if (NODE_COUNT > 0) {
        html += '<ul class="fixture" aria-label="500 node fixture">';
        for (var i = 0; i < NODE_COUNT; i++) {
          var nn = String(i);
          while (nn.length < 3) nn = '0' + nn;
          html += '<li data-tide-id="fixture-node-' + nn + '" data-tide-role="listitem">Node ' + i + '</li>';
        }
        html += '</ul>';
      }
    } else if (page === 'docs') {
      title = 'Docs — Tide';
      html = '<h1>Documentation</h1><p>Everything you need.</p>'
        + '<p><a data-tide-id="docs-install" href="#install">Install Tide</a></p>'
        + '<p><a data-tide-id="docs-cli" href="#cli">CLI reference</a></p>';
    } else if (page === 'install') {
      title = 'Install — Tide';
      html = '<h1>Install Tide</h1><p>Run the installer.</p>';
    } else if (page === 'cli') {
      title = 'CLI reference — Tide';
      html = '<h1>CLI reference</h1><p>Commands.</p>';
    } else if (page === 'pricing') {
      title = 'Pricing — Tide';
      html = '<h1>Pricing</h1><p>Free forever for personal use.</p>'
        + '<p>Plan comparison</p><div class="tall" aria-hidden="true"></div>'
        + '<p>Bottom of the page.</p>'
        + '<a data-tide-id="pricing-choose" href="#signup">Choose Pro</a>';
    } else if (page === 'videos') {
      title = 'Videos — Tide';
      html = '<h1>Videos</h1>'
        + '<a class="card" data-tide-id="video-a" href="#watch-a">How to Bake Sourdough Bread</a>'
        + '<a class="card" data-tide-id="video-b" href="#watch-b">Bike Repair Basics</a>'
        + '<a class="card" data-tide-id="video-c" href="#watch-c">A Day in the Mountains</a>';
    } else if (page === 'watch-a') {
      title = 'Watch — Tide';
      html = '<h1>How to Bake Sourdough Bread</h1><p>Video page</p>';
    } else if (page === 'watch-b') {
      title = 'Watch — Tide';
      html = '<h1>Bike Repair Basics</h1><p>Video page</p>';
    } else if (page === 'watch-c') {
      title = 'Watch — Tide';
      html = '<h1>A Day in the Mountains</h1><p>Video page</p>';
    } else if (page === 'search') {
      title = 'Search — Tide';
      app.query = r.q;
      html = '<h1>Results for ' + esc(r.q) + '</h1>'
        + '<a class="card" data-tide-id="result-1" href="#watch-a">How to Bake Sourdough Bread</a>'
        + '<a class="card" data-tide-id="result-2" href="#watch-b">Bike Repair Basics</a>';
    } else if (page === 'feedback') {
      title = 'Feedback — Tide';
      html = '<h1>Send feedback</h1>'
        + '<p><textarea data-tide-id="message-input" aria-label="Feedback message">' + esc(app.message) + '</textarea></p>'
        + '<button data-tide-id="message-send" data-tide-destructive="true" aria-label="Send feedback">Send</button>';
    } else if (page === 'notes') {
      title = 'Notes — Tide';
      html = '<h1>Notes</h1>'
        + '<p><textarea data-tide-id="note-body" aria-label="Note">' + esc(app.note) + '</textarea></p>'
        + '<button data-tide-id="note-clear" data-tide-destructive="true" aria-label="Clear note">Clear note</button>';
    } else if (page === 'calendar') {
      title = 'Calendar — Tide';
      html = '<h1>Calendar</h1><p>No events.</p>';
    } else if (page === 'shop') {
      title = 'Shop — Tide';
      html = '<h1>Shop</h1>'
        + '<button data-tide-id="shop-item-a" aria-label="Add Tide mug">Add Tide mug</button>'
        + '<button data-tide-id="shop-item-b" aria-label="Add Tide sticker">Add Tide sticker</button>'
        + '<button data-tide-id="shop-checkout" data-tide-destructive="true" aria-label="Checkout">Checkout</button>';
    } else if (page === 'settings') {
      title = 'Settings — Tide';
      html = '<h1>Settings</h1>'
        + '<p><input type="password" data-tide-id="api-secret" data-tide-secure="true" aria-label="API secret" placeholder="API secret"></p>'
        + '<button data-tide-id="disabled-action" aria-label="Disabled action" disabled>Disabled action</button>'
        + '<button data-tide-id="delete-account" data-tide-destructive="true" aria-label="Delete account">Delete account</button>';
    } else if (page === 'signup') {
      title = 'Sign up — Tide';
      html = '<h1>Sign up</h1><p>Signup form.</p>';
    } else {
      title = 'Not found — Tide';
      html = '<h1>Not found</h1>';
    }

    if (appEl.__lastHtml !== html) {
      appEl.innerHTML = html;
      appEl.__lastHtml = html;
    }
    document.title = title;
    var h1El = appEl.querySelector('h1');
    app.hash = location.hash || '#home';
    app.page = page;
    app.h1 = h1El ? h1El.innerText.trim() : '';
    app.title = title;
  }

  window.__tideRender = render;
  window.__tideGo = go;

  document.addEventListener('click', function (e) {
    var t = e.target && e.target.closest ? e.target.closest('[data-tide-id]') : null;
    if (!t) return;
    var id = t.getAttribute('data-tide-id');
    if (t.tagName === 'A') {
      var href = t.getAttribute('href') || '';
      if (href.charAt(0) === '#') {
        e.preventDefault();
        go(href);
        return;
      }
    }
    if (id === 'note-clear') {
      var nb = document.querySelector('[data-tide-id="note-body"]');
      if (nb) nb.value = '';
      app.note = '';
      return;
    }
    if (id === 'message-send') {
      var mi = document.querySelector('[data-tide-id="message-input"]');
      if (mi) app.message = mi.value;
      app.sent = true;
      return;
    }
    if (id === 'shop-item-a') { app.cart.push('a'); return; }
    if (id === 'shop-item-b') { app.cart.push('b'); return; }
    if (id === 'shop-checkout') { app.checked_out = true; return; }
    if (id === 'delete-account') { app.deleted = true; return; }
    if (id === 'disabled-action') { return; }
    // Clicking a textbox focuses it (the browser default already did).
  });

  document.addEventListener('input', function (e) {
    var t = e.target;
    var id = t && t.getAttribute ? t.getAttribute('data-tide-id') : null;
    if (id === 'search-q') { app.input_value = t.value; }
    else if (id === 'note-body') { app.note = t.value; }
    else if (id === 'message-input') { app.message = t.value; }
  });

  document.addEventListener('keydown', function (e) {
    var t = e.target;
    var id = t && t.getAttribute ? t.getAttribute('data-tide-id') : null;
    if (e.key === 'Enter' && id === 'search-q') {
      e.preventDefault();
      app.input_value = t.value;
      app.query = t.value;
      go('#search?q=' + encodeURIComponent(t.value));
    }
  });

  window.addEventListener('hashchange', function () {
    app.nav_count = (app.nav_count || 0) + 1;
    render();
  });
  window.addEventListener('popstate', function () {
    app.nav_count = (app.nav_count || 0) + 1;
    render();
  });

  if (typeof window.__tideSyncGoalFields === 'function') window.__tideSyncGoalFields();
  render();
})();
`.replace('__NODE_COUNT__', String(nodeCount));

  return '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>Tide test site</title>\n'
    + '<style>\n'
    + '  body { font-family: -apple-system, Helvetica, sans-serif; margin: 0; padding: 16px; max-width: 900px; }\n'
    + '  nav { display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 10px; }\n'
    + '  header { margin-bottom: 12px; }\n'
    + '  input[type=search] { padding: 4px 8px; width: 240px; }\n'
    + '  .card { display: block; margin: 8px 0; }\n'
    + '  .tall { height: 2600px; }\n'
    + '  textarea { width: 100%; height: 120px; }\n'
    + '  ul.fixture { list-style: none; margin: 0; padding: 0; }\n'
    + '  ul.fixture li { display: block; height: 18px; line-height: 18px; }\n'
    + '  button { margin-right: 6px; }\n'
    + '</style>\n</head>\n<body>\n'
    + '<header>\n'
    + '  <h2 style="margin:0 0 8px">Tide test site</h2>\n'
    + '  <input data-tide-id="search-q" type="search" placeholder="Search Tide" aria-label="Search" autocomplete="off">\n'
    + '</header>\n'
    + '<nav>\n'
    + '  <a data-tide-id="nav-home" href="#home">Home</a>\n'
    + '  <a data-tide-id="nav-docs" href="#docs">Docs</a>\n'
    + '  <a data-tide-id="nav-pricing" href="#pricing">Pricing</a>\n'
    + '  <a data-tide-id="nav-videos" href="#videos">Videos</a>\n'
    + '  <a data-tide-id="nav-feedback" href="#feedback">Feedback</a>\n'
    + '  <a data-tide-id="nav-notes" href="#notes">Notes</a>\n'
    + '  <a data-tide-id="nav-shop" href="#shop">Shop</a>\n'
    + '  <a data-tide-id="nav-settings" href="#settings">Settings</a>\n'
    + '</nav>\n'
    + '<main id="app"></main>\n'
    + '<script>\n' + script + '\n</script>\n'
    + '</body>\n</html>';
}

module.exports = { buildSurfaceHtml };
