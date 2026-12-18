# Tide

**An open, state-first computer-control protocol, benchmark and model family.**

> **Status: Phase 0–1 + V2 foundations.** Working protocol, simulator, TideBench-Web v0.1 (30 tasks), tide-d0 dataset, tide-gate v0 + tide-gate-web v0, d1-2B baseline, read-only macOS state, and the V2 concurrency layer (scheduler + six-clock timeline).

Tide is the answer to one question: *can a small, local model reliably do what you ask on your Mac,
prove it happened, and feel instant — without a screenshot, a cloud call, or a chat reply?*

It is not another harness around someone else's model. It is a bet on three things:

1. **State beats pixels** for routine desktop control: an accessibility/DOM state graph is exact, cheap, hash-able and verifiable.
2. **A cascade beats a monolith**: a tiny gate picks among candidates in <100 ms; a small trained planner handles the rest; a frontier model is a last resort.
3. **The verifier is the data engine**: before-hash → action → after-hash → *verified*. Verified outcomes are free labels; corrections are preference pairs.

Read: **[V2 full-control plan](docs/V2_FULL_CONTROL.md)** · [the master plan](docs/MASTER_PLAN.md) · [the protocol](docs/PROTOCOL.md)

---

## The protocol in 20 seconds

```python
from tide import TideSim, validate_action

sim = TideSim({"app": "browser", "page": "home"})
state = sim.snapshot().to_dict()     # what a policy sees
print([e["id"] for e in state["elements"]])

out = sim.step({"op": "click", "element_id": "browser.nav.docs"})
print(out.ok, out.verified, out.effect)   # True True  page → docs

validate_action({"op": "click", "x": 10, "y": 20})  # ['raw coordinates are not allowed…']
```

Everything is JSON. There is no raw-coordinate action and no auto-submit. `type` never presses Enter.
`element_id` is revalidated against the live snapshot before dispatch. `verified:false` is a first-class
result — an action that can't be read back is not a success.

## Quickstart (this repo, right now)

```bash
cd ~/Developer/projects/tide
export PYTHONPATH=src
python3 examples/demo.py                    # seed suite: scripted vs zero vs dumb heuristic
python3 -m unittest discover -s tests -v    # protocol + simulator + runner tests
```

It needs only the Python standard library. No API keys, no network, no screenshots.

## What is in here today

| Path | What it is |
|---|---|
| `docs/MASTER_PLAN.md` | the thesis, the "best by far" definition, architecture, roadmap, budget, pre-mortem |
| `docs/PROTOCOL.md` | state / action / outcome / trace contract (`tide.state.v0`, `tide.action.v0`) |
| `src/tide/protocol.py` | dataclasses + strict action validation + stable content hash |
| `src/tide/sim.py` | `TideSim`: a tiny deterministic stand-in desktop (Notes + Browser, 4 pages) |
| `src/tide/tasks.py` | task spec + declarative success predicates |
| `src/tide/runner.py` | run a policy, collect per-step outcomes, summarise |
| `src/tide/policies.py` | `ScriptedPolicy`, `zero_policy`, a deliberately dumb keyword baseline |
| `bench/tasks.json` | **seed-v0**: 8 protocol-smoke tasks (NOT the real benchmark) |
| `bench/web/` | **TideBench-Web v0.1**: 30 deterministic Chromium tasks + Playwright runner + scorer |
| `src/tide/generate.py` | deterministic D0 task + example generator (templates → verified plans) |
| `src/tide/mac.py` | **read-only** macOS AX snapshot → `tide.state.v0` (P2 seed; never sends input) |
| `data/d0/` | **tide-d0** dataset card + 68 tasks / 102 examples (synthetic, seed 0) |
| `src/tide/gate.py` | **tide-gate-v0**: the first learned baseline (state-aware bag-of-words softmax) |
| `models/tide-gate-v0/` | weights (11 KB), metrics, model card |
| `src/tide/candidates.py` | candidate action generator + features (state → candidate list) |
| `src/tide/candidate_gate.py` | **tide-gate-web-v0**: logistic candidate scorer on real Chromium traces |
| `models/tide-gate-web-v0/` | weights (3.7 KB), LOO metrics, model card |
| `tests/` | protocol, simulator, runner, generator, ... tests — stdlib `unittest` only |
| `examples/demo.py` | runs the seed suite and prints a trace |
| `docs/V2_FULL_CONTROL.md` | **the Skydive-class game plan**: ledger, DAG scheduler, streaming, six clocks |
| `src/tide/schedule.py` | parallel DAG executor: deps, per-app keys, optional, cancellation, speedup |
| `src/tide/timeline.py` | six-clock monotonic timeline (JSONL) for latency claims |
| `src/tide/ledger.py` | **V2 ledger**: revs, immutable snapshots, deltas, subscribe, wait_for, stale-rev guard |
| `examples/schedule_demo.py` | 2 launches + tile → 1.81× wall speedup over serial |

### TideBench-Web v0.1 — the harness sanity check

30 hash-routed Chromium tasks on one fixture site, `setContent`, zero network. The runner reads the state
snapshot from the live DOM and executes the task's `demo_plan`.

```bash
export TIDE_PLAYWRIGHT="$HOME/forgotten-sky-sanctuary/node_modules/playwright"
export TIDE_CHROMIUM="$HOME/Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell"
node bench/web/run.cjs                       # writes bench/web/out/traces.json
python3 bench/web/summarize.py               # scores with the task predicates
```

Current result: **30/30 tasks, 45/45 verified steps for the scripted demo_plan**; zero policy 0/30 — that only
proves the harness, protocol and verifier work end to end. **It is not a model result.**
The real baseline (prompt-only model / zero / heuristic) and the locked 30-task suite are next.

### First learned model: tide-gate-v0

A 97×23 linear softmax over instruction words + **state context tokens** (app, URL tail, focus,
last op, element ids/labels). Trained on D0's 80 train examples with numpy.

| metric | value |
|---|---|
| val examples (22) | **21/22 = 95.45%** |
| same model, **instruction only** (no state) | 10/22 = 45.45% |
| closed-loop val tasks (gate acts, state updates) | **14/14** |

This is a pipeline smoke-test on a tiny synthetic set — not a real benchmark claim.
The point: state context is what turns 45% into 95%. See `models/tide-gate-v0/MODEL_CARD.md`.

### First candidate gate on Chromium state: tide-gate-web-v0

Generates ~14 candidates per step from the live state (clicks, type text, Enter, scroll, ask, done),
then scores them with a 3.7 KB logistic model. Evaluated leave-one-task-out over the 30
TideBench-Web tasks (45 steps): **27/45 steps = 60.0%**, **16/30 tasks fully correct**;
max-word-overlap baseline 28.9%, first-candidate 15.6%. Candidate coverage 45/45.
Again: tiny template suite, not a real-world claim. See `models/tide-gate-web-v0/MODEL_CARD.md`.

**Prompt-only baseline (same 45 steps, same candidate labels):** Liquid d1-2B MLX 4-bit via the
Drift local choice API, no tools -> **26/45 = 57.8%**, 14/30 tasks fully correct
(`bench/web/out/d1-baseline.json`, `bench/web/baseline_d1.py`). The learned gate's LOO 60.0%
is only ~1 step ahead of this 2B zero-shot baseline. Next: stronger prompt, smaller candidates,
gate v1 features. See the d1 rows in the model card.

### Read-only macOS state (P2 seed)

`tide.mac` turns the frontmost app's accessibility tree into a `tide.state.v0` dict.
It only reads attributes. It never presses, types or posts an event.

```bash
PYTHONPATH=src ~/'Library/Application Support/Ghosthand/.venv/bin/python' -m tide.mac --check
PYTHONPATH=src ~/'Library/Application Support/Ghosthand/.venv/bin/python' -m tide.mac --out state.json
```

On this machine: Calculator gave 28 elements and the DSH Electron window 4 (Chromium AX is
disabled unless accessibility is on — exactly the coverage hole the plan expects). PyObjC
is in the Ghosthand venv; a stock python just reports "not trusted".

### Roadmap in one line each

- **P1 — the ruler:** TideBench-Web, 30 deterministic Chromium/Playwright tasks, one-command runner, published table.
- **P2 — real state:** `tide.mac.state()` — read-only accessibility snapshot → `tide.state.v0`; verified dispatch.
- **P3 — the data engine:** simulator + teacher + verifier → 10k+ verified examples (D0), published dataset.
- **P4 — the models:** `tide-gate` (candidate scorer) + `tide-plan` (1.5–4B planner, SFT, constrained JSON).
- **P5 — the flywheel:** DPO → GRPO with the verifier as reward; locked benchmark; public release.

## What makes it different

- **State-first, not pixel-first.** Drift proved a Mac voice controller can be 210 ms median on synthetic voices; RAMVISION proved the world-state ledger. Tide combines both and opens them.
- **Small trained models, not a prompt chain.** A gate, a planner and a verifier; each replaceable; all open weights.
- **A public ruler.** Nobody in this space quotes numbers measured the same way. TideBench fixes that: locked tasks, seeds, raw CSV, failures in the denominator, `p50/p90` end-of-speech → verified effect.
- **A verifier-based data flywheel.** This is the part that compounds.

## What comes from where (credit)

Drift (this project's local Mac baseline), Freefall (per-phase clocks, streaming), iCode Dive (journal/replay),
DeskDive (single-binary, MCP), LocalDive (one-token decisions), OpenSky (realtime duplex), RAMVISION (state ledger),
and your OpenJev decision-gate measurement (2500 → 200 ms).

## Licence

Apache-2.0 (see `LICENSE`). Datasets and weights will get their own cards when published.
