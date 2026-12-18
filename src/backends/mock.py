"""Deterministic GPU-free mock backend for local tests and Playwright smoke runs."""
from __future__ import annotations

from typing import Any

from .flashnext import CoachConvo, FlashNextBackend


class MockBackendManager:
    """Drop-in replacement for BackendManager that replies immediately without a GPU."""

    def __init__(self, actor_reply: str = "ACT: hold ArrowRight", plan_reply: str | None = None) -> None:
        self.state = "ready"
        self.backend = self
        self.timing = dict(FlashNextBackend.timing, ACT_SECONDS=0.0, PLAN_SECONDS=0.0)
        self.actor_reply = actor_reply
        self.plan_reply = plan_reply or (
            "SCREEN: active gameplay\n"
            "SCORE: 0\n"
            "LEARNED: arrow keys move\n"
            "PLAN: move right and explore\n"
            "MODE: live\n"
            "CODE: none"
        )
        self.calls: list[dict[str, Any]] = []

    def ready(self) -> bool:
        return True

    def wait_until(self, deadline_s: float, poll: float = 0.0) -> bool:
        return True

    def generate(
        self,
        system: str,
        images: list[Any],
        text: str,
        prefill: str,
        max_new: int,
        mode: str,
        budget: Any = None,
        convo: CoachConvo | None = None,
    ) -> str:
        self.calls.append({"mode": mode, "n_images": len(images), "text_len": len(text)})
        if mode == "plan":
            out = self.plan_reply
            if convo is not None:
                convo.add({"role": "user", "content": text}, out, "", 512)
            return out
        return self.actor_reply
