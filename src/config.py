"""Centralized configuration and path discovery for Kaggle and local runs."""
from __future__ import annotations

import os
import time
from pathlib import Path

NOTEBOOK_START_TIME: float = float(os.environ.get("GGA_START_TIME", str(time.time())))

# ---- Kaggle runtime flags ---------------------------------------------------------------------
RERUN: bool = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in {"1", "true"}
FULL_COMMIT: bool = os.getenv("GGA_FULL_COMMIT", "1").strip().lower() in {"1", "true"}
WORKING_DIR: Path = Path(os.getenv("GGA_WORKING_DIR", "/kaggle/working"))
SERVE_AT_S: float = float(os.getenv("GGA_SERVE_AT_S", str(14.0 * 60)))

# ---- Model serving & backend selection --------------------------------------------------------
BACKEND_MODE: str = os.getenv("GGA_BACKEND", "flashnext").strip().lower()
BYPASS_SOLVERS: bool = os.getenv("GGA_BYPASS_SOLVERS", "0").strip().lower() in {"1", "true"}

SERVED_MODEL_NAME: str = os.getenv("GGA_MODEL_NAME", "flashnext")
SERVED_MODEL_PORT: int = int(os.getenv("GGA_MODEL_PORT", "8001"))
FLASH_URL: str = os.getenv("GGA_FLASH_URL", f"http://127.0.0.1:{SERVED_MODEL_PORT}")

# ---- Coach & conversation sizing (exact v21 parity) -------------------------------------------
COACH_THINK: int = int(os.getenv("GGA_COACH_THINK", "2400"))
CONVO_TRIM_AT: int = int(os.getenv("GGA_CONVO_TRIM_AT", "44000"))
CONVO_KEEP_PAIRS: int = int(os.getenv("GGA_CONVO_KEEP_PAIRS", "3"))
# Sampling temperature of the thinking coach (v21 used 0.6). Lower = steadier plans and controller code.
COACH_TEMP: float = float(os.getenv("GGA_COACH_TEMP", "0.32"))

# ---- SGLang Pennyroyal v2.5.3 runtime config --------------------------------------------------
SGLANG_PREFIX: str = os.getenv("GGA_SGLANG_PREFIX", "/tmp/sgl-intel")
TOKEN_MAP_SHA: str = "becfa41d394b86c26c632bea8f3c6ea64bbb76d7b238d8673c06afae21269f25"
TOKENIZER_SHA: str = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"
EXPERT_TARGET: str = r"re:^mtp\.layers\.0\.mlp\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$"
DENSE_IGNORE: str = r"re:^(?!mtp\.layers\.0\.mlp\.experts(?:\.|$)).*"


def default_sglang_cfg(has_draft: bool = True) -> dict:
    """Return the exact v21 Pennyroyal SGLang server configuration."""
    return dict(
        CTX=64 * 1024,
        MEMFRAC=0.94,
        MAXREQ=2,
        CUDAGRAPH_MAXBS=2,
        MAMBA_CACHE=16,
        CHUNK=8192,
        MAX_PREFILL=16384,
        SPEC=bool(has_draft),
        FRSPEC=True,
        AUTOTUNE=True,
        PREFETCH_CHECKPOINTS=True,
        DROP_CACHE_AFTER_LOAD=True,
        LINEAR_BACKEND="flashinfer",
        KVDTYPE="fp8_e4m3",
        SSM_DTYPE="bfloat16",
        MAMBA_RADIX="extra_buffer",
        GDN_MTP_CACHE_MODE="none",
        SERVED_NAME=SERVED_MODEL_NAME,
        SPEC_ACCEPT_SINGLE=1.0,
        SPEC_ACCEPT_ACC=1.0,
        SPEC_STEPS=3,
    )


def find_dir(root: Path, preferred: str | None, *patterns: str) -> Path | None:
    """Locate a preferred Kaggle input directory, falling back to glob patterns under `root`."""
    if preferred and Path(preferred).is_dir():
        return Path(preferred)
    if not root.is_dir():
        return None
    for pat in patterns:
        hits = sorted({p.parent for p in root.rglob(pat)})
        if hits:
            return hits[0]
    return None


def discover_kaggle_inputs(input_root: Path | str = "/kaggle/input") -> dict[str, Path | None]:
    """Locate Pennyroyal wheelhouse, Flash-Next model, MTP drafter, GGA harness, and kit."""
    root = Path(input_root)
    wheelhouse = find_dir(root, "/kaggle/input/datasets/dfranzen/pennyroyal-v253")
    if wheelhouse is None and root.is_dir():
        wheelhouse = next(
            (
                p
                for p in sorted(root.glob("**/*pennyroyal*"))
                if p.is_dir() and any(p.rglob("requirements.lock"))
            ),
            None,
        )
    flash_model = find_dir(
        root,
        "/kaggle/input/models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1",
        "*flash-next-w4a16*/**/model.safetensors.index.json",
    )
    flash_draft = find_dir(
        root,
        "/kaggle/input/models/dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1",
        "*flash-next-drafter*/**/model.safetensors.index.json",
    )
    harness = None
    kit = None
    if root.is_dir():
        proto = next(root.rglob("gga/protocol.py"), None)
        if proto is not None:
            harness = proto.parents[1]
        kit_wheels = next(root.rglob("kit/wheels"), None)
        if kit_wheels is not None:
            kit = kit_wheels.parent
    return {
        "wheelhouse": wheelhouse,
        "flash_model": flash_model,
        "flash_draft": flash_draft,
        "harness": harness,
        "kit": kit,
    }
