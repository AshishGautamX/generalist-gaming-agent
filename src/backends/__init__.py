"""Model backend registry and factory."""
from __future__ import annotations

import os
from typing import Any

from .flashnext import BackendManager, COACH_STATS, CoachConvo, FlashNextBackend
from .mock import MockBackendManager
from .sglang_server import SGLangServer, flash_healthy

_GLOBAL_MANAGER: Any = None


def get_manager() -> Any:
    """Return the active process-wide backend manager (lazy-initialized)."""
    global _GLOBAL_MANAGER
    if _GLOBAL_MANAGER is None:
        mode = os.getenv("GGA_BACKEND", "flashnext").strip().lower()
        if mode == "mock":
            _GLOBAL_MANAGER = MockBackendManager()
        else:
            _GLOBAL_MANAGER = BackendManager()
    return _GLOBAL_MANAGER


def set_manager(manager: Any) -> Any:
    """Install a specific backend manager (used by Kaggle launch cells and tests)."""
    global _GLOBAL_MANAGER
    _GLOBAL_MANAGER = manager
    return manager


__all__ = [
    "BackendManager",
    "COACH_STATS",
    "CoachConvo",
    "FlashNextBackend",
    "MockBackendManager",
    "SGLangServer",
    "flash_healthy",
    "get_manager",
    "set_manager",
]
