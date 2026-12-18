"""Single-in-flight background thread pool for async Coach planning."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from src.backends import FlashNextBackend, get_manager

COACH_STALE_S = 75.0


class BackgroundCoach:
    """One outstanding planner request across games; the second SGLang slot stays for the actor."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.current: Future | None = None

    def available(self) -> bool:
        return self.current is None or self.current.done()

    def start(self, request: tuple[Any, ...]) -> Future:
        self.current = self.pool.submit(self.client.generate, *request)
        return self.current


_BACKGROUND_COACH: BackgroundCoach | None = None


def get_background_coach(manager: Any = None) -> BackgroundCoach:
    """Return a shared BackgroundCoach bound to the active backend client."""
    global _BACKGROUND_COACH
    if manager is not None:
        client = getattr(manager, "flash", manager)
        return BackgroundCoach(client)
    if _BACKGROUND_COACH is None:
        mgr = get_manager()
        client = getattr(mgr, "flash", None) or (
            mgr if hasattr(mgr, "generate") else FlashNextBackend()
        )
        _BACKGROUND_COACH = BackgroundCoach(client)
    return _BACKGROUND_COACH
