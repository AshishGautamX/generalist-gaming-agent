"""Compile modular `src/` package + `agent.py` into a self-contained offline Kaggle notebook.

Usage:
    python scripts/build_kaggle_notebook.py
    python scripts/build_kaggle_notebook.py --out dist/gga_submission.ipynb
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Deterministic ordered list of repository modules materialized into /kaggle/working
MODULE_ORDER = [
    "src/__init__.py",
    "src/config.py",
    "src/backends/__init__.py",
    "src/backends/sglang_server.py",
    "src/backends/flashnext.py",
    "src/backends/mock.py",
    "src/perception/__init__.py",
    "src/perception/crop.py",
    "src/perception/scene.py",
    "src/perception/controller_vision.py",
    "src/controller/__init__.py",
    "src/controller/sandbox.py",
    "src/controller/runtime.py",
    "src/controller/tile2048.py",
    "src/agent/__init__.py",
    "src/agent/actions.py",
    "src/agent/prompts.py",
    "src/agent/coach.py",
    "src/agent/generalist.py",
    "src/agent/o1_actions.py",
    "src/agent/o1_agent.py",
    "src/agent/start_step.py",
    "src/agent/router.py",
    "src/solvers/__init__.py",
    "src/solvers/dispatch.py",
    "src/solvers/asteroid_capitalist.py",
    "src/solvers/blarglike.py",
    "src/solvers/cavebots.py",
    "src/solvers/generic.py",
    "src/solvers/off_line.py",
    "agent.py",
]


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def _cell_intro_md() -> str:
    return """# Generalist Gaming Agent

Offline submission notebook for the Generalist Gaming Agent competition (NVIDIA RTX Pro 6000, internet disabled).
"""


def _cell_setup_code() -> str:
    return """# 1. Common setup (GGA kit, Chromium, Xvfb, working directory layout). Nothing touches the GPU.
import os, sys, time, random, subprocess, warnings
from pathlib import Path

NOTEBOOK_START_TIME = time.time()
os.environ["GGA_START_TIME"] = str(NOTEBOOK_START_TIME)
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in {"1", "true"}
FULL_COMMIT = True   # True: start model server on commit run too (full smoke test + SM120 cache pack)
WORKING_DIR = Path("/kaggle/working")
WORKING_DIR.mkdir(parents=True, exist_ok=True)
for sub in ("src", "src/backends", "src/perception", "src/controller", "src/agent", "src/solvers"):
    (WORKING_DIR / sub).mkdir(parents=True, exist_ok=True)

if str(WORKING_DIR) not in sys.path:
    sys.path.insert(0, str(WORKING_DIR))

root = Path("/kaggle/input")
harness = next(root.rglob("gga/protocol.py")).parents[1]
kit = next(root.rglob("kit/wheels")).parent

chromium = subprocess.Popen(
    f"cp -r {kit}/browsers /tmp && chmod -R +x /tmp/browsers && dpkg -i {kit}/debs/*.deb > /dev/null 2>&1",
    shell=True,
)
subprocess.run(
    f"pip install -q --no-index --find-links {kit}/wheels playwright",
    shell=True,
    check=True,
)
subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1920x1080x24"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
sys.path.insert(0, str(harness))
os.environ.update(GGA_ROOT=str(harness), GGA_SEED="0", DISPLAY=":99", PLAYWRIGHT_BROWSERS_PATH="/tmp/browsers")

import numpy as np
random.seed(0)
np.random.seed(0)
warnings.filterwarnings("ignore")
print(f"common setup done at {time.time() - NOTEBOOK_START_TIME:.0f}s (rerun={RERUN})")
"""


def _cell_launch_code() -> str:
    return """# 3. Launch Qwen3.8-Flash-Next (Pennyroyal SGLang, background) and register BackendManager.
from src import config
from src.backends import BackendManager, SGLangServer, set_manager

INPUTS = config.discover_kaggle_inputs("/kaggle/input")
WHEELHOUSE_DIR = INPUTS["wheelhouse"]
FLASH_MODEL_DIR = INPUTS["flash_model"]
FLASH_DRAFT_DIR = INPUTS["flash_draft"]
print(f"rerun={RERUN}\\nwheelhouse={WHEELHOUSE_DIR}\\nflash={FLASH_MODEL_DIR}\\ndraft={FLASH_DRAFT_DIR}")
if not (WHEELHOUSE_DIR and FLASH_MODEL_DIR):
    raise RuntimeError("Attach dfranzen/pennyroyal-v253 and dfranzen/intel-qwen3.8-flash-next-w4a16-autoround")
if FLASH_DRAFT_DIR is None:
    print("warning: MTP drafter not attached -> no speculative decoding (slower replies)")

SERVER = SGLangServer(
    cfg=config.default_sglang_cfg(has_draft=FLASH_DRAFT_DIR is not None),
    notebook_start_time=NOTEBOOK_START_TIME,
)
if not (RERUN or FULL_COMMIT):
    print("commit run (not a competition rerun): the model server starts only in the rerun")
else:
    SERVER.start_background(FLASH_MODEL_DIR, FLASH_DRAFT_DIR, WHEELHOUSE_DIR)

MANAGER = BackendManager(server=SERVER, notebook_start_time=NOTEBOOK_START_TIME)
set_manager(MANAGER)
"""


def _cell_submit_code() -> str:
    return """# 4. Wait for SGLang warmup (up to SERVE_AT_S), optionally pack SM120 cache, and serve Agent.
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
from src import config

if chromium.wait():
    print("warning: Chromium install returned an error")
if RERUN or FULL_COMMIT:
    MANAGER.wait_until(config.SERVE_AT_S)
if not RERUN and FULL_COMMIT and MANAGER.ready():
    SERVER.pack_prebuilt_cache(WORKING_DIR)

print(f"serving at {time.time() - NOTEBOOK_START_TIME:.0f}s, model={MANAGER.state}")
GGAInferenceServer().run()
"""


def build_notebook(repo_root: Path = REPO_ROOT, out_path: Path | None = None) -> Path:
    """Build a deterministic offline Kaggle submission `.ipynb` from `src/` + `agent.py`."""
    cells: list[dict] = [
        _md_cell(_cell_intro_md()),
        _md_cell("## 1. Setup"),
        _code_cell(_cell_setup_code()),
        _md_cell("## 2. Agent modules"),
    ]
    for rel in MODULE_ORDER:
        src_path = repo_root / rel
        if not src_path.is_file():
            raise FileNotFoundError(f"Expected module not found: {src_path}")
        body = src_path.read_text(encoding="utf-8")
        cells.append(_code_cell(f"%%writefile /kaggle/working/{rel}\n{body}"))

    cells.extend(
        [
            _md_cell("## 3. Model server"),
            _code_cell(_cell_launch_code()),
            _md_cell("## 4. Run & submit"),
            _code_cell(_cell_submit_code()),
        ]
    )

    notebook = {
        "cells": cells,
        "metadata": {
            "kaggle": {
                "accelerator": "nvidiaRtxPro6000",
                "dataSources": [
                    {"sourceType": "competition", "sourceId": 165501},
                    {"sourceType": "datasetVersion", "sourceId": 20134793},
                    {"sourceType": "datasetVersion", "sourceId": 23761727},
                    {"sourceType": "modelInstanceVersion", "sourceId": 1007009},
                    {"sourceType": "modelInstanceVersion", "sourceId": 1007514},
                ],
                "dockerImageVersionId": 31499,
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
                "isGpuEnabled": False,
            },
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target = out_path or (repo_root / "dist" / "gga_submission.ipynb")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline Kaggle submission notebook from modular src/.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "dist" / "gga_submission.ipynb")
    args = parser.parse_args()
    out = build_notebook(REPO_ROOT, args.out)
    print(f"Built Kaggle submission notebook: {out} ({out.stat().st_size / 1024:.1f} KB, {len(MODULE_ORDER)} modules)")


if __name__ == "__main__":
    main()
