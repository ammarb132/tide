# TideBench-Web v0.1

30 deterministic Chromium tasks. No network, no real accounts, no screenshots. The fixture site
is one file (`site.cjs`) rendered with `page.setContent`; all routing is `location.hash`.

## Run

Needs Node + Playwright + a Chromium headless shell. On this machine:

```bash
cd ~/Developer/projects/tide
export TIDE_PLAYWRIGHT="$HOME/forgotten-sky-sanctuary/node_modules/playwright"
export TIDE_CHROMIUM="$HOME/Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell"

node bench/web/run.cjs                    # scripted demo_plan → out/traces.json
python3 bench/web/summarize.py            # → out/results.json + printed table

node bench/web/run.cjs --policy zero --out bench/web/out/zero.traces.json
python3 bench/web/summarize.py bench/web/out/zero.traces.json bench/web/out/zero.results.json
```

`--policy` is `scripted` (task demo_plan) or `zero` (immediately `done`). Both exist to prove
the harness/verifier, **not** to make model claims. The real baselines (a prompt-only API model,
a state-aware heuristic, then the trained cascade) come next.

## Current results (harness sanity only)

| policy | suite | success | verified steps |
|---|---|---|---|
| `scripted` (task demo_plan) | tb-web-v0.1 | **30 / 30** | 45 / 45 |
| `zero` (immediately done) | tb-web-v0.1 | **0 / 30** | — |

## What a task contains

```json
{
  "id": "web.first_result",
  "instruction": "Search for tide and open the first result.",
  "start": "home",
  "success": {"contains": ["hash", "watch-a"]},
  "demo_plan": [ /* 4 actions — harness input only; don't feed this to a model */ ],
  "max_steps": 8
}
```

The final goal view lives in `out/results.json` → `traces[i].final`:
`hash`, `h1`, `title`, `query`, `input_value`, `focused_id`, `scroll`, `asked`, `sent`, `message`.

## Coverage of v0.1 (30 tasks)

- navigation: 10 (docs, pricing, videos, install, feedback, from various starts)
- search: 5 (search submit, draft only, focus, result 1, result 2)
- video: 5
- scroll: 2
- window/layout: none in the web suite (TideSim has 6; real Mac comes in P2)
- refusal/ask: 3
- feedback draft: 1
- misc/first_result chains: 4

## Honest limits (do not claim these away)

- **No timing yet.** `steps` has actions and state hashes, but there is no per-phase clock in
  the browser suite until the policy interface lands. (TideSim runner records policy_ms.)
- **Mostly one-step tasks.** 30 tasks / 45 steps; only 3 chains are >2 steps.
- **Small DOMs** (5–20 elements) vs real Accessibility trees (hundreds).
- **The scripted result is a sanity check** and can never be quoted as a model result.
- No ASR, no voice, no noise, no OS-level windows; those suites come after P4/P5.
- The suite is versioned `tb-web-v0.1`; **no task is added to a published version.** Add → v0.2.
