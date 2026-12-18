"""Top-level competition Agent router: sample solvers vs. StartStepAgent(QwenAgent)."""
from __future__ import annotations

import os
from typing import Any

from src.agent.generalist import QwenAgent
from src.agent.start_step import StartStepAgent
from src.solvers.dispatch import Agent as DispatchAgent


class Agent(DispatchAgent):
    """Sample games -> scripted pixel solvers (unless GGA_BYPASS_SOLVERS=1); unseen games -> StartStep + QwenAgent."""

    def __init__(self, manager: Any = None, bypass_solvers: bool | None = None) -> None:
        self._bypass_solvers = (
            os.getenv("GGA_BYPASS_SOLVERS", "0").strip().lower() in {"1", "true"}
            if bypass_solvers is None
            else bool(bypass_solvers)
        )
        super().__init__(fallback=StartStepAgent(QwenAgent(manager=manager)))

    def _new_solver(self, obs):
        if self._bypass_solvers:
            return self.fallback
        return super()._new_solver(obs)
