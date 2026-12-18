# Generalist Gaming Agent â€” Technical Documentation

- **Author:** Ashish Gautam
- **Kaggle Profile:** `ashish gautam` (`ashishgx`)
- **Competition:** Generalist Gaming Agent (GARC / Kaggle)
- **Public Leaderboard Score:** **0.381** (`ver3.0`)
- **Version Progression:** `ver1.0` (**0.366**) â†’ `ver2.0` (**0.379**) â†’ `ver3.0` (**0.381**)

---

## 1. Problem Overview and Competition Constraints

The Kaggle **Generalist Gaming Agent (GGA)** competition tests whether a single offline agent can play **32 browser games across 10 genres** (action, racing, shooters, platformers, puzzles, clickers, tower defense, and roguelikes) for 10 game-minutes per episode.

- **Unseen Games (Zero-Shot Play):** Only 4 sample games (`asteroid_capitalist`, `blarglike`, `cavebots`, `off_line`) are provided for local development. The remaining **28 evaluation games**â€”including all 16 Private Leaderboard gamesâ€”are hidden. At test time, the agent receives only raw screenshots and a short text note describing the goal and controls.
- **Non-Stop 20 fps Clock:** Games run in lockstep at **20 fps** with decision points every **4 frames (200 ms)**. The game never pauses while the model thinks; if inference takes 400 ms, two decision ticks pass before the action takes effect.
- **Browser Action Space:** All games share 11 browser input tools: `click`, `move`, `drag`, `scroll`, `press_key`, `hold_keys`, `key_down`, `key_up`, `wait`, `skip`, and multi-step timed `sequence` programs (up to 200 steps).
- **Offline Hardware Limits:** Runs on a single NVIDIA RTX Pro 6000 (96 GB VRAM) with internet disabled, a â‰¤ 15 min startup limit, a â‰¤ 90 s per-step timeout, and a â‰¤ 9 h total runtime limit across all games.

---

## 2. Solution Architecture

A model that takes several seconds to reason cannot dodge bullets at 20 fps, while a fast reflex model cannot figure out puzzle rules or upgrade menus on its own. Our agent solves this by running **three speed tiers in parallel**:

1. **Async Thinking Coach (`COACH_THINK=2400`):** Runs in the background every 6â€“12 s (or on major scene changes) to learn rules, read scores, plan 30-second tactics, and write Python `control(s)` code.
2. **Fast VLM Actor (~0.25 s):** Runs greedy decoding on the cropped, 0â€“999 gridded frame using the Coach's latest notes and outputs one short command line.
3. **Closed-Loop Pixel Controller (200 ms, 0 VLM latency):** AST-sandboxed Python `control(s)` code that plays fast real-time arcade games directly from tracked NumPy pixel blobs.

```mermaid
flowchart TD
    H["Playwright Lockstep Harness<br/>20 fps stream, 200 ms decision grid"] -->|Observation| R["Agent Router (router.py)"]
    R -->|Known sample| S["Sample Pixel Solvers<br/>4 sample games (src/solvers/)"]
    R -->|Unseen game| SS["StartStepAgent (start_step.py)<br/>Opening click & learned game-over escape"]
    SS --> P["Perception & Visual Tracking<br/>Margin crop, 0-999 grid, CtlTracker"]
    P -.->|6-15 s diff| C["Async Thinking Coach<br/>Qwen3.8-Flash-Next (COACH_THINK=2400)"]
    P -->|200 ms pixels| A["Fast VLM Actor<br/>~0.25 s greedy DSL output"]
    P -->|Grid / quiet| T["2048 / Turn Mode<br/>Expectimax / settle"]
    C -.->|PLAN / ACT| A
    C -.->|"control(s)"| SB["AST Sandbox & Trial<br/>ctl_compile + ctl_trial"]
    SB -->|Verified| CTL["Closed-Loop Controller<br/>200 ms pixel control(s)"]
    S -->|Direct actions| COMP["DSL -> 20 fps Frame-Aligned Sequence Compiler (actions.py)<br/>1.5 s commit window, chord repair, anti-noop, reload recovery"]
    CTL --> COMP
    A --> COMP
    T --> COMP
    COMP -->|Action / skip| H
```

---

## 3. Code Structure

All source code is organized into small, focused Python modules under `src/`, tested locally with `pytest`, and packed into a single offline submission notebook (`dist/gga_submission.ipynb`) by a deterministic build script:

| Module / File | Responsibility |
|---|---|
| `agent.py` | Competition entrypoint that exposes the `Agent` class to the Kaggle evaluation server. |
| `src/config.py` | Central configuration: offline dataset paths, server parameters, `COACH_TEMP=0.32`, `COACH_THINK=2400`. |
| `src/backends/sglang_server.py` | Starts the offline SGLang server, links the draft model, restores precompiled GPU kernels, and warms up vision shapes. |
| `src/backends/flashnext.py` | HTTP inference client, multi-turn `CoachConvo` memory manager, and non-blocking `BackendManager`. |
| `src/backends/mock.py` | Lightweight mock model backend so tests and browser smoke runs work locally without a 96 GB GPU. |
| `src/perception/crop.py` | Crops empty borders around the game canvas, overlays a 0â€“999 coordinate grid, and draws debug boxes. |
| `src/perception/scene.py` | Computes fast `96x60` color thumbnails (`Scene`) to recognize repeated title or Game-Over screens. |
| `src/perception/controller_vision.py` | Tracks color blobs, moving objects, player position (`CtlTracker`), bullets, and road lanes in NumPy. |
| `src/controller/sandbox.py` | Checks Coach-written Python via an AST whitelist, enforces a 20k-line trace cap, and dry-runs it (`ctl_trial`). |
| `src/controller/runtime.py` | Runs the active `control(s)` function every 200 ms and stops it if it lags, crashes, or freezes the screen. |
| `src/controller/tile2048.py` | Reads 2048 boards directly from pixels and picks moves using a cached 2-ply Expectimax search. |
| `src/agent/actions.py` | Parses short text commands (`parse_program`), fixes key typos, and compiles 20 fps `sequence` actions. |
| `src/agent/coach.py`, `prompts.py` | Runs the single background Coach thread, holds Actor/Coach prompts, and defines fallback `UNSTICK` probes. |
| `src/agent/generalist.py` | Main `QwenAgent` loop: coordinates Actor, Coach, Controller, commit windows, and anti-`noop` recovery. |
| `src/agent/start_step.py`, `router.py` | Handles opening clicks, blank-screen page reloads, instant Game-Over escape, and sample-game routing. |
| `src/solvers/*.py` | Fast NumPy/PIL pixel solvers for the 4 known sample games (`asteroid_capitalist`, `blarglike`, `cavebots`, `off_line`). |
| `scripts/build_kaggle_notebook.py` | Packs all 31 files plus RTX Pro 6000 accelerator metadata into `dist/gga_submission.ipynb`. |
| `scripts/record_demo.py`, `tests/` | Records Playwright gameplay videos and runs 19 automated unit and integration tests. |

---

## 4. Tools and Models Used

### 4.1 Models and Runtime Stack
- **Vision-Language Model:** `Qwen3.8-Flash-Next` (125B Mixture-of-Experts with only **6B active parameters** per token, quantized to 4-bit Intel AutoRound `W4A16`), paired with `albucino-qwen3-8-flash-next-drafter` (`INT4` Multi-Token Prediction drafter, `SPEC_STEPS=3`).
- **Inference Server:** Offline Pennyroyal `SGLang` (v2.5.3) using `flashinfer`, `fp8_e4m3` KV cache (`64K` context, `MEMFRAC=0.94`), `extra_buffer` Mamba radix prefix caching, and CUDA graphs (`MAXREQ=2`).
- **Browser Harness:** `Playwright 1.60.0` driving headless Chromium on `Xvfb` via the Kaggle `gga` API 1.3 gateway.

### 4.2 Hardware and Latency Budget Justification
- **Large-Model Reasoning at Small-Model Speed:** A dense 70B+ VLM is too slow for a 200 ms game loop, whereas small 7B dense models struggle to infer unfamiliar game rules and write reliable Python code. Because `Qwen3.8-Flash-Next` activates only 6B of its 125B parameters per tokenâ€”and 3-step MTP speculative decoding speeds up token generation 2â€“3xâ€”greedy Actor calls finish in ~0.25 s while still sharing weights with a strong reasoning Coach.
- **Two-Slot Non-Blocking Concurrency (`MAXREQ=2`):** SGLang serves up to 2 requests at once, and the Coach pool (`BackgroundCoach`) uses a single worker thread (`max_workers=1`). At most one long Coach thinking request (`COACH_THINK=2400` tokens) can run at any moment, guaranteeing that the second GPU slot always remains open for real-time Actor queries.
- **Fast Cold Start & Bounded Memory:** Restoring precompiled SM120 Blackwell kernels (`dot_tilelang`) and pre-warming four common vision resolutions (`1024x640`, `1024x576`, `1024x768`, `768x768`) keeps server startup well below the 15-minute cap. During long 10-minute games, `CoachConvo` trims older image turns once context reaches `44,000` tokens (`CONVO_TRIM_AT`), keeping the last 3 turn pairs plus a compact text journal so VRAM never overflows.

---

## 5. Agent Design and Orchestration Workflow

### 5.1 Per-Step Decision Priority (200 ms Grid)
At every 200 ms observation, the agent evaluates tiers in strict priority order so fast, reliable actions always take precedence over slower model calls:

1. **Sample Routing & Zero-Latency Guards (`router.py`, `start_step.py`):** The 4 known sample IDs route directly to `src/solvers/`. All unseen games pass through `StartStepAgent`, which reloads blank/crashed pages, sends an initial focus click, and checks `96x60` scene signaturesâ€”replaying a previously successful Game-Over escape action in **0 ms** whenever the same retry screen reappears.
2. **Pixel 2048 Solver (`tile2048.py`):** If the game title or Coach notes identify a 2048 board and pixel parsing succeeds, the cached 2-ply Expectimax solver returns the best arrow tap immediately without calling the VLM.
3. **Non-Blocking Coach Poll & Trigger (`coach.py`):** The agent checks whether an in-flight Coach reply has finished (discarding stale replies older than `75 s` or from a previous game) and launches a new background Coach turn every `6â€“12 s`, after a major scene change (`>22%` pixel delta), or when the screen freezes for 3+ replies.
4. **Active Python Controller (`runtime.py`):** If a verified `control(s)` function is active, it runs directly on the cropped NumPy frame in `<180 ms` and outputs the next command with zero VLM latency.
5. **Turn-Based Mode (`MODE: turns`):** In quiet puzzle, card, or grid games where nothing moves without player input (verified across 5+ idle intervals), the Actor stays silent; only the Coach's deliberate `ACT` move runs once, followed by `skip` until animations settle.
6. **Screen-Verified Menu `ACT` & 1.5 s Commit Window:** In live games, if the Coach detected a title/pause/retry menu (or stalled screen) and the screen signature still matches, its `ACT` line executes immediately. Next, if a timed sequence from an earlier step is still running (up to `1.5 s`, or `2.5 s` for drags), the agent replies `skip` so combos finish cleanly.
7. **Fast VLM Actor & Anti-`noop` Fallback (`generalist.py`):** Otherwise, the greedy Actor reads the cropped, 0â€“999 gridded screenshot plus the Coach's latest `NOTES` and emits one DSL line. If that exact command already produced zero screen change on the current screen (`noop` table), or if the game stays frozen for 6+ steps, the agent overrides it with an untested `UNSTICK` key or click probe (prioritizing keys named in the game's controls text).

### 5.2 Coach-to-Actor Communication Protocol and DSL Compilation
Instead of emitting verbose JSON tool calls token-by-token, both VLM tiers communicate through a compact plain-text protocol that `Compiler` (`actions.py`) translates into 20 fps frame-aligned browser events:

```text
[1] Async Coach Reply (parsed by markdown-tolerant regex every 6-12 s):
SCREEN: Arena wave 3; white player ship at (500,520), red drones approaching from left.
SCORE: 420   |   MODE: live
LEARNED: WASD moves ship; holding left mouse aims and fires toward cursor; touching red drones loses 1 HP.
PLAN: Kite away from nearest red drone while holding Mouse fire on its center; grab green health drops.
ACT: hold d+Mouse 340 480 400
CODE: ```python
def control(s):
    p = s.me() or s.nearest(s.find((240,240,240)), 500, 500)
    foes = [f for f in s.find((200,40,40), tol=50) if not f.static]
    if not p or not foes: return "hold Mouse 500 500"
    f = s.nearest(foes, p.x, p.y); away = "a" if f.x > p.x else "d"
    return f"hold {away}+Mouse {f.x} {f.y}"
```

[2] Fast Actor / Controller 1-Line DSL -> [3] Compiled 20 fps gga Sequence (50 ms frame grid):
"hold ArrowRight 400; tap Space" -> sequence([key_down(ArrowRight), wait(400ms), press_key(Space), key_up(ArrowRight)])
```

### 5.3 Sandboxed Code Synthesis and Controller Fallback
To prevent crashes or infinite loops, every Coach-written `control(s)` program must pass three safety gates:

- **Static AST Whitelist (`sandbox.py`):** Rejects `import`, `while`, `async`/`yield`, `__dunder__` access, and unsafe builtins (`eval`, `exec`, `open`, `getattr`). Calls run under a `sys.settrace` hook capped at **20,000 lines**.
- **Historical Frame Dry-Run (`ctl_trial`):** Before going live, the compiled function is tested against buffered recent frames. It is rejectedâ€”with the exact error fed back to the Coachâ€”if it crashes, returns invalid DSL syntax, or outputs the exact same static action on every frame while pixels are changing.
- **Live Runtime Demotion (`runtime.py`):** During play, the controller is automatically paused or dropped back to the VLM Actor if any call takes `>180 ms` (`CTL_SLOW_S`), raises `3` errors (`CTL_MAX_ERR`), leaves the screen motionless for `12` ticks (`CTL_STILL`), goes `110 s` without Coach renewal (`CTL_MAX_S`), or encounters a `>22%` scene change (such as a level menu or Game Over).

---

## 6. Key Design Decisions, Development, and Evaluation

### 6.1 Key Design Decisions
1. **1.5 s Commit Window (`COMMIT_MAX_S=1.5`):** Early single-step agents constantly interrupted their own movement holds, drags, and multi-click combos 200 ms later. Returning `skip` while a timed sequence finishes lets multi-step maneuvers complete cleanly.
2. **Next-Tick Input Attribution:** Because an action returned at tick $t$ only starts executing at tick $t+1$, screen changes measured at tick $t+1$ belong to the *previous* command. Fixing this off-by-one attribution stopped working moves from being falsely blacklisted in the per-screen `noop` table.
3. **Margin Cropping with 3-Frame Hysteresis & Conditional Debug Overlays:** Cropping flat black/colored borders enlarges small sprites and saves vision tokens, while requiring 3 consecutive full-frame readings before disabling the crop prevents 1-frame flash transitions from resetting coordinates. Colored bounding boxes (`ME`, `F1`, `T`, `P/M`) are drawn onto the Coach screenshot *only* when a controller stalls or misses targets, keeping normal screenshots clean.
4. **20 fps Frame-Aligned Chained Clicks:** Browser Canvas and DOM buttons often ignore sub-frame click bursts. Aligning chained clicks to discrete 50 ms frame ticks (`50 ms` pointer hover + `90 ms` mouse-down hold) made shop purchases and menu clicks reliable in `ver3.0`.

### 6.2 Development and Evaluation
Because Kaggle hides the score readers (`data/gga/readers/__init__.py`) and all 28 evaluation games, every iteration followed a strict two-stage check before spending Kaggle GPU quota:

- **Stage 1 â€” Automated Local Suite:** **19/19 `pytest` tests pass** (`3.59 s`), covering `gga.protocol.validate` schema compliance, 20 fps `gga.inputs.schedule` timing, AST sandbox escapes, forgiving `CtlState` helper arguments, learned Game-Over escape, and offline notebook unpacking.
- **Stage 2 â€” Live Headless Browser Smoke & Demo Runs:** End-to-end Playwright + Chromium episodes across all 4 sample games completed **103â€“104 decision steps** per game with **0 refused actions** and **0 dropped frames** (`runs/demo_videos/demo_summary.json`).

| Version | Public Score | Changes Tested & Outcome |
|---|---:|---|
| `ver1.0` | **0.366** | Extracted monolithic v21 notebook into 31 modular files under `src/` with automated notebook building; verified baseline parity on the Kaggle RTX Pro 6000. |
| `ver2.0` | **0.379** | Lowered Coach temperature (`0.6 -> 0.25`) for steadier code synthesis, reduced controller replan churn (`6 s -> 12 s`) and raised slow-call tolerance (`120 ms -> 180 ms`), enabled live Coach menu `ACT`, and required 5 quiet intervals before entering keyboard turn mode. |
| `ver3.0` | **0.381** | Added markdown-tolerant Coach field parsing, screen-verified menu/stall `ACT` execution, 0 ms learned Game-Over escape in `StartStepAgent`, 20 fps frame-aligned chained clicks (`50 ms`/`90 ms`), controls-aware anti-`noop` probes, forgiving `CtlState` signatures, and 3-frame crop hysteresis (`COACH_TEMP=0.32`, `COACH_THINK=2400`). |

### 6.3 Limitations and Future Work
- **Single-Run Variance:** Each Kaggle version reflects one full evaluation pass across stochastic games (`0.366 -> 0.379 -> 0.381`), so small score differences include run-to-run noise and cannot be isolated per genre without local score readers.
- **Fast Arcade Failure Mode:** When a fast real-time game uses textured sprites or irregular camera motion that causes the Coach's `control(s)` candidate to fail `ctl_trial`, gameplay falls back to the ~0.25 s VLM Actor, which is playable but suboptimal for tight bullet dodging.
- **Planned Next Improvements:** Add structured per-game telemetry summaries to notebook logs to pinpoint which genres reject controllers most often, run multi-seed Kaggle checks on top candidates, and provide pre-tested controller templates (shooter kiting, lane steering, paddle tracking) in the Coach prompt.
