# Generalist Gaming Agent (GGA)

A modular, offline Vision-Language and closed-loop pixel-control agent built for the Kaggle **Generalist Gaming Agent (GARC)** competition—designed to play **32 real-time browser games across 10 genres** at **20 fps** (200 ms decision grid) without pausing while the model thinks.

- **Public Leaderboard Progression:** `0.366` (`ver1.0`) → `0.379` (`ver2.0`) → **`0.381`** (`ver3.0`)
- **Hardware Envelope:** Single NVIDIA RTX Pro 6000 (96 GB VRAM), internet disabled, ≤ 15 min startup, ≤ 90 s per decision, ≤ 9 h total evaluation runtime.
- **Full Writeup:** [docs/technical_documentation.md](docs/technical_documentation.md) | [docs/Technical_Documentation.pdf](docs/Technical_Documentation.pdf)

---

## Architecture Overview

A reasoning VLM is too slow to dodge projectiles at 20 fps, while a fast reflex model cannot infer unfamiliar puzzle mechanics or upgrade loops alone. This agent runs **three speed tiers in parallel**:

| Tier | Latency | Responsibility | Key Modules |
|---|---|---|---|
| **1. Async Thinking Coach** | 6–12 s (background) | Learns game rules, tracks score/progress, maintains a rolling `LEARNED`/`PLAN` journal, and synthesizes Python `control(s)` code (`Qwen3.8-Flash-Next`, `COACH_THINK=2400`, `COACH_TEMP=0.32`). | `src/agent/coach.py`, `src/agent/prompts.py`, `src/backends/flashnext.py` |
| **2. Fast VLM Actor** | ~0.25 s (greedy) | Reads the margin-cropped, 0–999 gridded frame plus the Coach's latest notes and outputs a compact 1-line command DSL compiled into 20 fps frame-aligned browser `sequence` actions. | `src/agent/generalist.py`, `src/agent/actions.py`, `src/perception/crop.py` |
| **3. Closed-Loop Pixel Controller** | < 180 ms (0 VLM latency) | Executes Coach-written Python `control(s)` directly on NumPy pixel blobs after passing an AST whitelist, 20k-line trace cap, and historical-frame dry-run (`ctl_trial`). Includes a built-in 2-ply Expectimax solver for 2048 boards. | `src/controller/sandbox.py`, `src/controller/runtime.py`, `src/perception/controller_vision.py`, `src/controller/tile2048.py` |

```mermaid
flowchart TD
    H["Playwright Lockstep Harness (20 fps, 200 ms grid)"] --> R["Agent Router (src/agent/router.py)"]
    R -->|4 known sample games| S["Sample Pixel Solvers (src/solvers/)"]
    R -->|28 unseen games| SS["StartStepAgent (src/agent/start_step.py)<br/>Opening click & 0 ms Game-Over escape"]
    SS --> P["Perception & Tracking (src/perception/)"]
    P -.->|6-12 s diff| C["Async Thinking Coach (Qwen3.8-Flash-Next)"]
    P -->|200 ms pixels| A["Fast VLM Actor (~0.25 s DSL)"]
    P -->|Grid / quiet| T["2048 Expectimax / Turn Mode"]
    C -.->|PLAN / ACT| A
    C -.->|"control(s)"| SB["AST Sandbox & Dry-Run Trial"]
    SB -->|Verified| CTL["Closed-Loop Pixel Controller (200 ms)"]
    S --> COMP["20 fps Frame-Aligned Sequence Compiler (actions.py)"]
    CTL --> COMP
    A --> COMP
    T --> COMP
    COMP -->|Action / skip| H
```

---

## Repository Layout

```text
.
├── agent.py                          # Competition entrypoint exposing `Agent`
├── requirements.txt                  # Local development & testing dependencies
├── scripts/
│   └── build_kaggle_notebook.py      # Compiles src/ + agent.py into an offline Kaggle .ipynb
├── src/
│   ├── config.py                     # Paths, SGLang config, Coach temperature & context budgets
│   ├── agent/
│   │   ├── router.py                 # Routes known sample games vs. unseen generalist pipeline
│   │   ├── start_step.py             # Opening-screen probes, reload recovery, learned Game-Over escape
│   │   ├── generalist.py             # Main QwenAgent loop (Actor, Coach polling, commit windows, anti-noop)
│   │   ├── coach.py                  # Single-worker background Coach thread (preserves GPU slot for Actor)
│   │   ├── actions.py                # Compact DSL parser, chord repair, 20 fps sequence compiler
│   │   ├── prompts.py                # Actor/Coach system prompts & controls-aware UNSTICK probes
│   │   ├── o1_agent.py               # Scene-memory two-tier menu/escape base logic
│   │   └── o1_actions.py             # Starter input options & input state tracking
│   ├── backends/
│   │   ├── sglang_server.py          # Offline Pennyroyal SGLang launcher, MTP drafter link, SM120 cache
│   │   ├── flashnext.py              # OpenAI-compatible HTTP client & CoachConvo token-trimmed memory
│   │   └── mock.py                   # Lightweight mock backend for GPU-free local testing
│   ├── controller/
│   │   ├── sandbox.py                # AST whitelist, 20k-line trace cap, historical-frame `ctl_trial`
│   │   ├── runtime.py                # Live execution & automatic demotion on lag, errors, or stalls
│   │   └── tile2048.py               # Pixel-parsed 2048 board reader + cached 2-ply Expectimax
│   ├── perception/
│   │   ├── crop.py                   # Margin border cropping with 3-frame hysteresis & 0-999 grid overlay
│   │   ├── scene.py                  # Fast 96x60 thumbnail signatures for menu/Game-Over recognition
│   │   └── controller_vision.py      # NumPy blob tracking, CtlTracker, projectiles, and lane detection
│   └── solvers/                      # Fast pixel solvers for the 4 public sample games
├── tests/                            # 19 unit & integration tests (protocol, sandbox, builder, upgrades)
└── docs/
    ├── technical_documentation.md    # Detailed engineering writeup
    ├── Technical_Documentation.tex   # LaTeX source
    └── Technical_Documentation.pdf   # Compiled technical report
```

---

## Key Engineering Highlights

- **Non-Blocking Two-Slot Concurrency (`MAXREQ=2`):** SGLang serves `Qwen3.8-Flash-Next` (125B MoE, 6B active, 4-bit AutoRound `W4A16` + 3-step MTP speculative drafter) with a single-worker `BackgroundCoach` thread (`max_workers=1`), guaranteeing the second GPU slot stays free for ~0.25 s Actor queries.
- **Sandboxed Code Synthesis:** Every Coach-generated `control(s)` function passes static AST filtering (blocking imports, `while` loops, dunder access, and unsafe builtins), a 20,000-line `sys.settrace` cap, and a dry-run on buffered recent frames before going live—with automatic fallback to the Actor on lag (`> 180 ms`), errors (`3`), stalls (`12` ticks), or scene transitions (`> 22%` delta).
- **1.5 s Commit Window & Next-Tick Input Attribution:** Returns `skip` while timed multi-step sequences finish, and attributes pixel deltas to the *previous* tick's command so working inputs are never falsely blacklisted in the per-screen `noop` table.
- **20 fps Frame-Aligned Chained Clicks:** Aligns chained clicks to discrete 50 ms frame ticks (50 ms hover + 90 ms press) so Canvas/DOM shop and menu buttons register reliably.
- **0 ms Learned Game-Over Escape:** `StartStepAgent` hashes `96x60` scene thumbnails and replays previously successful retry actions immediately whenever the same Game-Over screen reappears.

---

## Local Setup & Testing

```bash
pip install -r requirements.txt
```

To run the full automated test suite (requires the Kaggle GGA harness under `data/`):

```bash
pytest tests/ -v
```

The test suite (`19` tests) verifies:
- Action-grammar and `gga.protocol.validate` schema compliance
- 20 fps `gga.inputs.schedule` timing and frame-aligned chained clicks
- AST sandbox escape prevention and `ctl_trial` dry-run guards
- Learned Game-Over menu recovery and crop hysteresis
- Offline Kaggle notebook compilation and isolated unpack/import smoke execution

---

## Building the Offline Kaggle Submission Notebook

```bash
python scripts/build_kaggle_notebook.py --out dist/gga_submission.ipynb
```

This deterministically compiles all 31 modules (`src/` + `agent.py`) into `%%writefile /kaggle/working/...` cells with offline Playwright/Chromium setup, background SGLang serving, and `GGAInferenceServer().run()`.

**Kaggle Notebook Requirements:**
- **Accelerator:** NVIDIA RTX Pro 6000 (96 GB)
- **Internet:** Disabled
- **Attached Inputs:** Competition dataset (`generalist-gaming-agent`), `dfranzen/pennyroyal-v253`, `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround`, and `dfranzen/albucino-qwen3-8-flash-next-drafter`
