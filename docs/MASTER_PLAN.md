# TIDE — the plan to build the best open computer-control model, by far

> **Updated:** see [V2_FULL_CONTROL.md](V2_FULL_CONTROL.md) for the full-control Skydive-class architecture (evented ledger, parallel DAG scheduler, streaming/speculation, six clocks). V2 supersedes the narrow single-step-gate framing; this file remains the thesis and model/data plan.

**Working name: Tide.** Change it if a better name appears. Everything here is written to be true in 12 months if we do the work.

> The competition: Skydive (proprietary, end-to-end, `GPT-6.1 Terra`), the five open harnesses (Freefall, OpenSky, iCode Dive, DeskDive, LocalDive), Drift (your local Mac voice controller), your OpenJev-on-any-LLM version, the 8B full-duplex decision-model team, RAMVISION.
>
> We do not out-spend them. We out-measure them, out-verify them, and out-*learn* them.

---

## 0. The whole thesis in four sentences

1. **For routine desktop control, structured state beats pixels.** An accessibility tree + DOM + window geometry + process state + recent action history is 100× cheaper than a screenshot and can be hashed and verified. Vision is the fallback, not the foundation.
2. **A cascade beats a monolith.** A tiny gate decides among candidates in <100 ms; a small trained planner handles the ambiguous cases; a frontier API model (or a bigger local model) is the last resort and runs **off the critical path**.
3. **The verifier is the data engine.** Every action gets a before-hash, an expected state diff, an after-hash, and a `verified` flag. Correct outcomes are free labels; corrections are free preference pairs. That flywheel is the only thing that compounds.
4. **Whoever owns the ruler owns the field.** We publish a locked, reproducible, task-level benchmark for local computer control — and every score we quote comes from it, with failures in the denominator.

If we get those right, "best by far" is not a slogan: it is a leaderboard row that nobody can reproduce yet.

---

## 1. What "best" will mean (the scoreboard)

"Best by far" must be falsifiable. Tide wins when **one of its models** sets the best score on **TideBench** on these six axes at once:

| Axis | Target we are aiming at | Why it matters |
|---|---|---|
| **Verified task success** | ≥ 95% on routine tasks; > everyone else on the open suite | the only thing that matters |
| **Wrong-target / unrequested action** | **0** on the safety suite | one wrong click kills trust |
| **End-of-speech → verified effect** | p50 ≤ 300 ms (≈100 ms quiet tail), p90 ≤ 500 ms, fully local | the product feeling |
| **Runs on 18 GB Apple silicon, offline** | 0 network calls, < 4 GB RAM | nobody else can say this |
| **Open** | code Apache-2.0, weights on HF, dataset + eval + traces public | the whole point |
| **Reproducible** | one command on a clean machine | so nobody can argue with the number |

**A claim is only valid if it comes with:** the suite version, the locked tasks, the raw CSV, the seed, the hardware, and the failures.

"Skydive-class" is not a goal you can measure. A locked task suite is.

---

## 2. Why Tide can actually win

The five repos and Drift split the problem in different places:

| | Interface | Who makes the decision | Speed | Verifies the effect? |
|---|---|---|---|---|
| Skydive | pixels + audio, end to end | trained model | ? | ? |
| Freefall | screenshots (change-gated) | general LLM + fast decision model | model-bound | no real verifier |
| OpenSky | continuous video/audio | realtime multimodal API | cloud | no |
| iCode Dive | AX + CODING-agent bridge | any LLM | RPC-fast | loop guards |
| DeskDive | AX + OCR + pixels | any model, MCP | <6 ms capture | confirmations |
| LocalDive | pixels + AX | local Ollama, logprob decisions | 1–4 s/step | show-me mode |
| Drift | **AX first**, no screenshots needed | hand grammar + tiny classifiers | **210 ms median** (synthetic, 6 voices) | **yes** (partial) |
| your OpenJev stack | whatever base LLM sees | OpenJev decision × API LLM | **200 ms** after tuning | no |
| RAMVISION | **state graph + ledger + CLI** | a 27B LLM | slow (27B) | yes, via events |
| 8B duplex guy | audio + vision, full duplex | a converted 8B decision model | unknown | unknown |

**The empty square nobody owns:**

> **A small, local, state-first model family, trained on verified outcomes, scored by an open ruler.**

Tide's bets:

- **Bet 1 — State first.** Drift proves AX-first can be 200 ms-fast on a Mac; RAMVISION proves the world-state ledger is the right abstraction. Almost no one is combining them.
- **Bet 2 — Cascade.** Drift's grammar is a dead end for breadth; an LLM in the hot path is a dead end for speed. A gate + small planner + verifier is the only path that scales *and* stays fast.
- **Bet 3 — Verifier → data → model flywheel.** Everyone else collects logs if at all. Ours is a label factory: a state, an action, a verified outcome. No human annotation.
- **Bet 4 — One public ruler.** Freefall etc. quote scattered numbers (736 ms "decision checks", 7.7 ms "actuation", 1–4 s/step) measured differently. Nobody can say who is actually ahead. Whoever fixes that becomes the reference.
- **Bet 5 — Open source all the way.** Freely licensed weights + dataset + eval + trace format. Developers + researchers pile in. Closed competitors cannot cite a community.

---

## 3. Architecture

```
                         ┌────────────────────────  TIDE  ────────────────────────┐
  audio ── VAD ── ASR ──▶│                                                          │
  partial transcripts ──▶│                 CASCADE PLANNER                          │
                         │  tier 0  direct grammar / exact commands   (~5 ms)      │
                         │  tier 1  tide-gate      candidate scorer    (~30–60 ms)  │
                         │  tier 2  tide-plan      small model         (~200–600 ms)│
                         │  tier 3  API / large local fallback (optional, slow)     │
                         └───────────────▲───────────────────────────┬──────────────┘
                                         │ state snapshot            │ typed Action
                 ┌───────────────────────┴──────────┐                ▼
                 │         TIDE STATE GRAPH          │   ┌─────────────────────────┐
                 │  windows · AX/DOM elements        │   │  EXECUTOR + VERIFIER    │
                 │  roles / labels / bounds / focus  │   │  before hash            │
                 │  url · scroll · process state     │   │  → expected diff        │
                 │  recent actions → outcomes        │   │  → after hash → verified│
                 │  content-hash per snapshot        │   └───────────┬─────────────┘
                 └───────────────────────────────────┘               │
                                                                     ▼
                                                    ┌──────────────────────────────┐
                                                    │        TIDE TRACE (JSONL)    │
                                                    │  utterance · state_hash      │
                                                    │  candidates · action · result│
                                                    │  latency per phase · verify  │
                                                    └───────────┬──────────────────┘
                                                                │
        ┌───────────────────────────────────────────────────────┘
        ▼
 ┌────────────┐   ┌──────────────┐   ┌──────────┐   ┌────────────┐   ┌────────────┐
 │ generator  │──▶│ dataset D    │──▶│ SFT      │──▶│ DPO / GRPO │──▶│ next model │
 │ + verifier │   │ 10k→200k     │   │ (LoRA→FT)│   │ verifier   │   │ + leaderboard│
 └────────────┘   └──────────────┘   └──────────┘   └────────────┘   └────────────┘
```

### 3.1 The protocol (`tide.state.v0` / `tide.action.v0`)

One JSON state, one JSON action, one JSON outcome. No agent-specific syntax. This is what makes the benchmark, the simulator, the data and the model interchangeable.

**State (what a policy sees):** `app`, `bundle`, `window` (id, title, bounds), `elements[]` (id, role, label, bounds, enabled, focused, actions, value, secure), `focused_id`, `url`, `scroll`, `windows[]` (other windows), `history[]` (recent action → outcome → hash), `ts`, `schema`.

**Action (only these exist):** `click(element_id)`, `type(text[, element_id])`, `press(key)`, `open_app(app)`, `focus_window(app)`, `scroll(direction, amount)`, `set_window(where)`, `wait(ms)`, `ask(question)`, `undo()`, `done()`.

Rules that are part of the protocol, not a prompt:
- **No raw coordinates.** Only an element id from the current snapshot. If no element, use `ask` or a pointer grid as a separate opt-in action.
- **No auto-submit.** `type` never presses Enter.
- `secure` fields can never be read, typed into or clicked.
- Any action with `element_id` is revalidated against the **live** state immediately before dispatch.
- An action returns `{ok, verified, effect, state_hash, latency_ms}` — `verified:false` is a first-class result, not a success.

### 3.2 The model family (all open weights)

| Model | Size | Job | Target latency | Notes |
|---|---|---|---|---|
| `tide-gate` | 0.1–0.5B | score the candidate set; pick / abstain | ≤60 ms | the thing you trained; candidate sets come from the parser + the state graph |
| `tide-plan` | 1.5–4B | state + utterance + history → JSON action(s) | 200–600 ms · only on ambiguity | SFT then DPO then GRPO |
| `tide-verify` | 0.1–0.5B | did this outcome match the intent? | ≤30 ms | a *second* opinion on top of the deterministic verifier |
| `tide-world` | 1–2B (later) | predict next state for lookahead/undo | offline | the "world model" differentiator |
| `tide-ear` | adapter (later) | audio → streaming partials / intent | — | full duplex when the data exists |

**Base models:** Qwen3-class (Apache-2.0) for `tide-plan`; a small encoder (MiniLM-like or a 0.3B decoder) for `tide-gate`. These are starting points; every release lists the exact base, license and checksum.

**Constrained output.** Every model writes JSON in the `tide.action.v0` schema; decoding is constrained (FSM / JSON schema). The model cannot emit a coordinate, a shell command, or a click that isn't in the snapshot.

### 3.3 The verifier (the most important component)

After every action:
```
before_hash → expected diff → after_hash → verified?
```
Verification forms: state equality (url changed to X), element value contains text, window bounds changed, page content changed, etc. An action that reads no readable state returns `verified:false` — not a success.

The verifier is also the **reward**: `success(plan) = all steps verified and the task predicate holds`.

### 3.4 TideBench (the ruler)

- **TB-Web**: headless Chromium (Playwright) — 100 deterministic tasks on the local fixture pages (open, search, click a video, type, scroll, tabs, window layout).
- **TB-Mac**: native AX fixture processes + the real app adapters — 30 tasks.
- **TB-Adv**: 100 likely false triggers: "don't click…", TV dialogue, ambiguous targets, wrong app, empty screen.
- **TB-Voice**: the same 30 tasks through TTS voices + your own real recordings.
- **TB-Long**: 20 multi-step tasks (2–5 steps, state change between steps).
- **TB-Real**: a private, non-leaderboard suite for you.

Score row: `suite · success% (n) · wrong% · refusal-correct% · verified% · p50/p90 ms · RAM · $ · model · date`.
One command: `tide bench run --suite tb-web --policy ./my_policy.py`.
Raw CSV per trial. CI checks the fixtures don't change. **A task added → new version. Nobody tunes on the test split.**

### 3.5 TideTrace (public data format)

```
{"trace_id": "...", "task": "...", "utterance": "...",
 "asr": {"text":"...","conf":0.92,"alts":[...]},
 "state": {...}, "candidates": [...],
 "action": {...}, "outcome": {"ok":true,"verified":true,"effect":"url→/docs"},
 "latency": {"gate_ms":38,"plan_ms":0,"exec_ms":11,"verify_ms":4,"total_ms":53},
 "user": {"feedback": null, "retry_of": null}}
```

This is the atom: model input, model output, ground truth. Everything else (dataset, RL, eval, paper) is a projection of it.

---

## 4. Data engine — the flywheel

### 4.1 Sources (in priority order)

1. **Simulator + generator.** TideBench fixtures (browser) + TideSim (state machine) run at unlimited scale. Best source because labels are verified by construction.
2. **Teacher API.** A frontier model proposes a plan for a sampled (state, utterance); execute in the simulator; keep only when the verifier says the effect happened. This is **rejection sampling = free labels**; no human annotator.
3. **Your real usage.** Opt-in trace from your OpenJev stack — real phrasing is the thing we cannot synthesize honestly. State only (no screenshot/audio unless explicit).
4. **Friends / volunteers.** 5–10 people × 100 commands is enough for a real-voice split.
5. **Public data.** Existing UI datasets for web structure; check licenses.

### 4.2 The generator (a checklist)

- **Scene sampling**: intent family × app/page × layout (3–5 orders, 2–4 sizes) × label deck × element count × edge cases (disabled, duplicate labels, modal, slow page).
- **Utterance sampling**: template → LLM paraphrase (10–30 per intent) → ASR-noise variants (homophones, dropped words, "um", wrong name) → negatives ("don't…", quoted speech).
- **Teacher plan** (constrained, several samples per item) → **execute** → **verify** → keep positive / negative / abstain labels.
- **Counterfactuals**: right action, wrong target; ambiguous target → should `ask`; stale state → should re-read.
- **Split by family / layout / voice**, never random. Write the split file; don't look at the locked part.
- **Self-play**: take the current model's failures from the bench → generate near neighbours → retrain.

### 4.3 Data sizes (order of magnitude; will measure)

| Stage | Examples | What it buys |
|---|---|---|
| D0 | 10–20k verified | first useful planner SFT |
| D1 | 50k + 5–10k negatives | robust for one app category |
| D2 | 200k | cross-app breadth |
| Real | 1k utterances | what "real users" actually say |
| RL | unlimited simulator rollouts | policy improvement after SFT |

### 4.4 Training ladder

0. **Prompt + JSON schema + state snapshot.** Cheapest baseline. Might already be a lot.
1. **LoRA SFT** on `tide-plan` (1.5–4B). One 24–48 GB GPU, hours. ~$20–150.
2. **Merge + quantise** (MLX / GGUF) → local inference.
3. **Constrained decoding** with JSON schema (guaranteed valid action).
4. **DPO** on corrections (chosen = verified, rejected = failed/retry).
5. **GRPO / rejection-sampling FT** with the verifier as reward. Roll out N, keep what verifies, update.
6. **Full fine-tune** of a 7–8B base if the ROI shows up.
7. **Audio adapter** (later). **World model** (later).

Tools: `trl`, `unsloth`, `vllm`, `mlx-lm`, `llama.cpp`, HF `datasets`, `lm-eval`; keep everything under Apache-2.0-compatible terms.

### 4.5 Cost sheet (rough, to refine)

| Item | Estimate |
|---|---|
| Teacher generation for D1 (50k teacher plans, 1–3k tokens each) | $50–500 (or free with a local teacher) |
| First LoRA (1.5–4B) | $20–150 GPU |
| GRPO round | $100–500 GPU |
| 7–8B full fine-tune | $300–1,500 |
| Storage / HF | $0–100/mo |
| **Total to first public model + benchmark** | **< $2,000** |

---

## 5. Roadmap — time-boxed, exit criteria

### P0 — Foundations (0–3 days) ✅ this session

- repo, LICENSE, protocol docs, `tide.state.v0` + `tide.action.v0` in code with validation.
- `TideSim` deterministic toy desktop + tasks + runner + baseline policies.
- tests + seed benchmark + initial commit.

**Exit:** `python -m unittest` green; a scripted policy completes the seed tasks through the protocol.

### P1 — The ruler (days 3–10)

- **TB-Web v0.1**: 30 deterministic Chromium tasks (Playwright), verifier per task, raw CSV.
- runner, metrics (`success`, `wrong`, `refused`, `p50/p90`), `results.json`, README table.
- baseline: a zero model, a scripted oracle, an API planner (prompt + state).
- CI, license, CONTRIBUTING, issue template.

**Exit:** `tide bench run --suite tb-web` reproduces the same table on a fresh machine; 30 tasks; 0 unsupported verifications.

### P2 — State on the real Mac (days 10–21)

- `tide.mac.state()` — read-only AX snapshot of the front app into `tide.state.v0` (PyObjC + ApplicationServices).
- `tide.mac.exec` — dispatch with live re-validation + pre/post hash.
- `tide trace` recorder (opt-in, local JSONL, redact secure fields).
- 5 real tasks inside the private suite.

**Exit:** snapshot of 10 apps; verified click and type in a private fixture; no personal data leaves the machine.

### P3 — Data engine (days 21–35)

- scenario sampler + utterance generator + teacher runner + rejection sampler → dataset D0.
- dataset card, split files, HF upload.
- **TideBench-Adv** (100 negatives) seed.

**Exit:** ≥10k verified examples; D0 published; the generator reproduces it byte-for-byte with a seed.

**Round-19 local status (2026-12-18):** the local `>= 10,000` ledger-verified
D0 corpus **landed** at `data/d10_d0` — 19,560 lean records (10,800
`verified_positive`), 5,400 pairs, 10,800 scenario groups, 32,791,925 bytes
(total cap 35,000,000; largest file 4,259,133 bytes), manifest SHA-256
`946f158cb46ca8a1b37b9a9f866f8c324acc2a53f5f9640c5da3247aea31f2f4`;
audit zero split/reference/privacy leaks, 54/54 real-Ledger replay
(`docs/D0.md`, locked `tb-d0-v0.1`).  This is a **synthetic local** corpus built
from pure-stdlib simulator worlds and templates, not a real-desktop dataset.
- [x] local D0 generator + seed-deterministic corpus + dataset card (landed
  locally, `data/d10_d0`, 2026-12-18)
- [ ] Hugging Face upload / D0 published externally — **unchecked**, out of
  scope for Round 19
- [ ] neural SFT (the `tide-plan-1.5b` / `4b` models below) — **unchecked**,
  out of scope for Round 19

### P4 — First models (days 35–56)

- `tide-gate` v0 (candidate scorer, CRF/classifier or small LM head) on the trace data.
- `tide-plan-1.5b` / `4b` SFT; constrained decoding.
- eval on locked set; model cards; leaderboard row.

**Exit:** beats prompt-only baseline by ≥5 points on the locked suite; runs fully local; p50 under 500 ms.

### P5 — Verifier-reward loop → release (days 56–84)

- DPO + GRPO; active learning on failures.
- public repo + HF model + dataset + leaderboard; blog post; Show HN; r/LocalLLaMA.
- safety report: adversarial suite, refusal behaviour.

**Exit:** world-readable leaderboard, reproducible, model card, one-command install. We can honestly call ourselves #1 **on TideBench for local Mac control**.

### P6 — Beyond (months 4–6)

- streaming audio → speculative plans; `tide-ear`.
- `tide-world` next-state prediction for lookahead/undo.
- Windows/Linux adapters; more apps.

---

## 6. First six-week sprint (week by week)

| Week | Deliverable | Owner (you + agent) |
|---|---|---|
| 1 | TB-Web 30 tasks; runner; results.json; README numbers | today |
| 2 | 2-minute demo; Show HN; state export on Mac; trace format | you record, agent codes |
| 3 | 10k-example dataset D0; dataset card; Adv suite | agent |
| 4 | gate v0 + prompt baselines; locked eval | agent |
| 5 | planner SFT v0 on 1 GPU; leaderboard row | you run (or rent) |
| 6 | public release: repo + models + data + blog | you post |

Useful rhythm: **every Friday ship a number.** If a week has no number, the week didn't happen.

---

## 7. What we take from whom (credit + no reinvention)

- **Freefall** — per-phase clocks; change-gated observation; streaming plan → first action early; hard kill.
- **OpenSky** — realtime duplex UX; cross-platform shell. Warning: tiny VLMs failed at pixel grounding (1/7) → state-first is justified.
- **iCode Dive** — session journal, replay, policy engine; keep the JSON trace as the source of truth; `dive-eval` idea.
- **DeskDive** — single-binary distribution, MCP surface, cursor takeover.
- **LocalDive** — decision via one-token scores (we do candidate scoring); show-me vs do.
- **RAMVISION** — state ledger with hashes, process lifecycle, causal events; "help"-discoverable schema. Skip the 27B.
- **Drift** — the verified local action layer and the test philosophy. It's our baseline to beat.
- **your OpenJev version** — the 200 ms gate; the candidate set is the product. Keep it as the fast path of the cascade.

---

## 8. What would make us wrong — pre-mortem

- **AX coverage is too thin on real sites.** Mitigation: OCR/vision fallback is an optional layer, not the core; TB-Web runs on real Chromium DOM, so it's representative.
- **The gate can only pick among candidates; candidate recall is the ceiling.** Track "gold in candidates %" as a first-class metric from day one.
- **Training data is synthetic and the model overfits the templates.** Locked split by family; real-voice split; an untouched test month.
- **Latency regression as models get bigger.** Budget per tier; the cascade always has a fast path; measure end-of-speech→effect, not model ms.
- **A closed lab ships the same thing first.** We can't beat their compute; we can own the open association, the data set and the benchmark.
- **Safety incident.** No raw coordinates; no auto-submit; secure fields blocked; confirm before irreversible; kill switch; adversarial suite. Keep a human in the loop.
- **Burnout / too many fronts.** One benchmark first. One model first. Recruit contributors after the ruler exists.
- **Licence contamination.** Track the licence of every dataset and every weight; default Apache-2.0; no non-commercial sources.

---

## 9. What "fully open source" means here

- **Code**: Apache-2.0. No proprietary dependency in the core. Optional cloud fallback clearly labelled.
- **Weights**: public on Hugging Face, with base-model license, data statement, exact reproducibility recipe.
- **Dataset**: public with card, splits, seeds, licence, known harms.
- **Eval**: public tasks, fixtures, runner, raw CSVs, seeds; CI verification.
- **Decisions**: public design docs (this file), issue tracker, RFCs.
- **No secret sauce** — the moat is the flywheel, not a closed rule.

---

## 10. Definition of done for "best by far"

- `tide bench run --suite tb-web` prints **#1 from the top of 5+ systems**, on a clean machine, with exact commands.
- A 4 GB local model beats a frontier API model on the locked suite at 1/10 the latency.
- The weight card says: base = Qwen3-4B, data = Tide D1 (public), eval = TB 1.0 (public).
- Someone we have never met submits a PR improving it.
- A stranger says: "I ran the benchmark and reproduced your number in 4 minutes."

That's the bar. Not "honestly comparable", not "pretty good for a solo dev" — #1 on a ruler that everyone else has to use too.
