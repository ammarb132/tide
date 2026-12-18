# Tide — current state (2026-12-17)

**Public repo:** https://github.com/ammarb132/tide (pushed; CI: unit tests workflow).
**Live links:** [README](../README.md) · [benchmark](../bench/web/README.md) · [plan](../docs/MASTER_PLAN.md)

**Phase:** P0–P1 + V2 foundations. **Read [docs/V2_FULL_CONTROL.md](docs/V2_FULL_CONTROL.md) first** — it supersedes the narrow gate framing: ledger, DAG scheduler, streaming intent, six clocks, TideBench V2.

## Landed

- `docs/MASTER_PLAN.md` — thesis, "best by far" definition, architecture, roadmap, budget, pre-mortem.
- `docs/PROTOCOL.md` + `src/tide/protocol.py` — `tide.state.v0` / `tide.action.v0`; strict action
  validation (no raw coordinates, no auto-submit, secure fields); stable content hash; JSON schema helper.
- `src/tide/sim.py` — `TideSim` (Notes + Browser, 4 pages) deterministic world with verified `step()`.
- `src/tide/tasks.py`, `runner.py`, `policies.py` — declarative success predicates, per-step trace, baselines.
- `bench/tasks.json` — seed-v0: 8 protocol-smoke tasks. Scripted 8/8; zero 0/8; dumb heuristic 5/8.
- `bench/web/` — **TideBench-Web v0.1**: **30** Chromium fixture tasks, Playwright runner, scorer.
  Scripted demo_plan = **30/30 tasks, 45/45 steps verified**; zero policy 0/30. Harness check, not a model result.
- `src/tide/generate.py` — deterministic D0 generator: 68 tasks, 102 state→action examples, 54/14 split.
  `data/d0/` (card + tasks.jsonl + examples.jsonl + meta.json).
- `src/tide/mac.py` — **read-only** macOS AX snapshot → `tide.state.v0`. Verified live: Calculator 28 elements; Electron DSH 4 elements (Chromium AX hole). Never sends input.
- **First learned model `tide-gate-v0`** (numpy softmax over instruction+state tokens): val 21/22 = 95.45%; instruction-only ablation 10/22 = 45.45%; closed-loop val 14/14. Card: models/tide-gate-v0/MODEL_CARD.md.
- **`tide-gate-web-v0`** (candidate scorer on 30 TideBench-Web Chromium tasks): LOO 27/45 = 60.0% step acc, 16/30 tasks fully correct; coverage 45/45; baselines 28.9%/15.6%. Card: models/tide-gate-web-v0/MODEL_CARD.md.
- **Prompt-only baseline**: Liquid d1-2B MLX 4-bit choice API over the same 45 steps/candidates → 26/45 = 57.8%, 14/30 tasks. (`bench/web/baseline_d1.py`, `bench/web/out/d1-baseline.json`). Gate 60% ≈ d1 57.8% — tiny data.
- **V2**: docs/V2_FULL_CONTROL.md; `tide.schedule` DAG scheduler (deps, per-app keys, optional, cancellation, speedup) + `tide.timeline` six clocks; demo: 2 launches+tile 1.81× speedup; +12 tests.
- **Prompt-only baseline** d1-2B: 26/45=57.8% vs gate-web LOO 60.0%.
- **V2 ledger**: `tide.ledger` — revisions, immutable snapshots, delta, subscribe, event-driven wait_for, StaleState guard; +9 tests.
- Tests: **73** — all pass with numpy in the Ghosthand venv; plain python3: 67 pass + 6 skips under the Ghosthand venv (with PyObjC); plain python3 runs 39 + 1 skip (`PYTHONPATH=src python3 -m unittest discover -s tests`).

## Open issues / next (in order)

1. **Real baseline for TideBench-Web:** a prompt-only plan generator (any API model, JSON schema) and
   a zero/noop baseline; record latency. Until then, only the scripted harness is measured.
2. **Grow TideBench-Web to 30 tasks + adversarial negatives**; add per-phase timings and a results.json recommender; freeze suite v1.
3. **P2 (seed done)**: mac snapshot works (read-only). Next: `tide.mac` verified dispatch with live re-validation + the trace recorder.
4. **P3**: teacher-generation pipeline + D1 (10k+ verified), scenario sampler.
5. **P4**: first model (`tide-gate` or `tide-plan`) + card + locked eval.
6. **Publish**: commit → GitHub (ammarb132), README + diff, then HF model/dataset.

## Environment notes

- Machine: M3 Pro 18 GB, disk nearly full (3.6 GB free as of Dec 17) → clean up before large model work.
- Playwright: `~/forgotten-sky-sanctuary/node_modules/playwright`; Chromium headless shell
  `~/Library/Caches/ms-playwright/chromium_headless_shell-1243/...`. Set `TIDE_PLAYWRIGHT`, `TIDE_CHROMIUM`.
- Python 3.15 stdlib only for tests. No API keys in env (web search down).
- Drift live source: `~/Library/Application Support/Ghosthand/source` (READ-ONLY reference; it is the running app).
