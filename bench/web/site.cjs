'use strict';

// TideBench-Web fixture site. One file, zero network, hash routing.
// Every interactive control has a stable data-tide-id. The runner reads these.

const HTML = String.raw`<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Tide test site</title>
<style>
  body { font-family: -apple-system, Helvetica, sans-serif; margin: 0; padding: 16px; max-width: 900px; }
  nav { display: flex; gap: 14px; margin-bottom: 10px; }
  header { margin-bottom: 20px; }
  input[type=search] { padding: 4px 8px; width: 240px; }
  .card { display: block; margin: 8px 0; }
  .tall { height: 2600px; }
  textarea { width: 100%; height: 120px; }
</style>
</head>
<body>
<header>
  <h2 style="margin:0 0 8px">Tide test site</h2>
  <input data-tide-id="search-q" type="search" placeholder="Search Tide" aria-label="Search">
</header>
<nav>
  <a data-tide-id="nav-home" href="#home">Home</a>
  <a data-tide-id="nav-docs" href="#docs">Docs</a>
  <a data-tide-id="nav-pricing" href="#pricing">Pricing</a>
  <a data-tide-id="nav-videos" href="#videos">Videos</a>
  <a data-tide-id="nav-feedback" href="#feedback">Feedback</a>
</nav>
<main id="app"></main>
<script>
(function () {
  var app = window.__tide = { query: '', asked: false, sent: false };
  var appEl = document.getElementById('app');

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];
    });
  }

  function render() {
    var raw = (location.hash || '#home').slice(1);
    var page = (raw.split('?')[0] || 'home');
    var html = '';

    if (page === 'home') {
      html = '<h1>Welcome to Tide</h1><p>Pick a page above.</p>'
        + '<h2>Videos</h2>'
        + '<a class="card" data-tide-id="home-video-a" href="#watch-a">How to Bake Sourdough Bread</a>'
        + '<a class="card" data-tide-id="home-video-b" href="#watch-b">Bike Repair Basics</a>'
        + '<a class="card" data-tide-id="home-video-c" href="#watch-c">A Day in the Mountains</a>';
    } else if (page === 'docs') {
      html = '<h1>Documentation</h1><p>Everything you need.</p>'
        + '<p><a data-tide-id="docs-install" href="#install">Install Tide</a></p>'
        + '<p><a data-tide-id="docs-cli" href="#cli">CLI reference</a></p>';
    } else if (page === 'install') {
      html = '<h1>Install Tide</h1><p>Run the installer.</p>';
    } else if (page === 'cli') {
      html = '<h1>CLI reference</h1><p>Commands.</p>';
    } else if (page === 'pricing') {
      html = '<h1>Pricing</h1><p>Free forever for personal use.</p>'
        + '<p>Plan comparison …</p><div class="tall"></div>'
        + '<p>Bottom of the page.</p>'
        + '<a data-tide-id="pricing-choose" href="#signup">Choose Pro</a>';
    } else if (page === 'videos') {
      html = '<h1>Videos</h1>'
        + '<a class="card" data-tide-id="video-a" href="#watch-a">How to Bake Sourdough Bread</a>'
        + '<a class="card" data-tide-id="video-b" href="#watch-b">Bike Repair Basics</a>'
        + '<a class="card" data-tide-id="video-c" href="#watch-c">A Day in the Mountains</a>';
    } else if (page === 'watch-a') {
      html = '<h1>How to Bake Sourdough Bread</h1><p>Video page</p>';
    } else if (page === 'watch-b') {
      html = '<h1>Bike Repair Basics</h1><p>Video page</p>';
    } else if (page === 'watch-c') {
      html = '<h1>A Day in the Mountains</h1><p>Video page</p>';
    } else if (page === 'feedback') {
      html = '<h1>Send feedback</h1>'
        + '<p><textarea data-tide-id="message-input" aria-label="Feedback message"></textarea></p>'
        + '<button data-tide-id="message-send">Send</button>';
    } else if (page === 'search') {
      var q = '';
      var i = raw.indexOf('?q=');
      if (i >= 0) { try { q = decodeURIComponent(raw.slice(i + 3)); } catch (e) { q = raw.slice(i + 3); } }
      app.query = q;
      html = '<h1>Results for ' + esc(q) + '</h1>'
        + '<a class="card" data-tide-id="result-1" href="#watch-a">How to Bake Sourdough Bread</a>'
        + '<a class="card" data-tide-id="result-2" href="#watch-b">Bike Repair Basics</a>';
    } else if (page === 'signup') {
      html = '<h1>Sign up</h1><p>Signup form.</p>';
    } else {
      html = '<h1>Not found</h1>';
    }

    appEl.innerHTML = html;
    document.title = 'Tide — ' + page;
  }

  window.addEventListener('hashchange', render);

  document.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && e.target && e.target.getAttribute
        && e.target.getAttribute('data-tide-id') === 'search-q') {
      app.query = e.target.value;
      location.hash = '#search?q=' + encodeURIComponent(e.target.value);
    }
  });

  document.addEventListener('click', function (e) {
    var t = e.target.closest ? e.target.closest('[data-tide-id]') : null;
    if (t && t.getAttribute('data-tide-id') === 'message-send') app.sent = true;
  });

  render();
})();
</script>
</body>
</html>`;

function buildHtml() {
  return HTML;
}

module.exports = { buildHtml };
