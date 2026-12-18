"""Start-step menu-escape wrapper placed in front of QwenAgent (Cell 19 exact parity)."""
from __future__ import annotations

import time
from typing import Any

from gga.protocol import Action
from src.agent.generalist import QwenAgent
from src.agent.o1_actions import InputState, starter_options
from src.agent.o1_agent import MAX_LEARNED_MENUS, MENU_MATCH, START_PATIENCE_S, STATIC_DISTANCE, TwoTierAgent
from src.agent.prompts import PROBE_OPEN_S, coach_reads_menu
from src.perception.scene import MIN_INK, Scene


class _NoPicker:
    def new_game(self) -> None:
        pass


class StartStepAgent(TwoTierAgent):
    """Plays opening/menu probes from pixels until gameplay starts, then delegates to `model_agent`."""

    def __init__(self, model_agent: Any = None) -> None:
        super().__init__(None, _NoPicker(), options=starter_options())
        self.gemma = model_agent if model_agent is not None else QwenAgent()

    def reset_game(self) -> None:
        self.last_elapsed = float("inf")
        self._new_game(None)

    def _new_game(self, info) -> None:
        self.forgotten_menus: list[Scene] = []
        super()._new_game(info)
        if getattr(self, "gemma", None) is not None:
            if hasattr(self.gemma, "reset_game"):
                self.gemma.reset_game()
            else:
                self.gemma.last_action = "none"

    def step(self, obs, tools) -> Action:
        began = time.time()
        la = getattr(obs, "last_action", None) or {}
        restarted = any(d.get("code") in ("reload", "relaunch") for d in (la.get("dropped") or []))
        new_game = obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not la and self.steps > 0)
        if new_game:
            self._new_game(obs.info)
        elif restarted:
            self.inputs = InputState()
            self.previous = "none"
            self.static_steps = 0
            self.last_scene = None
            self.menus = []
            self.learned = 0
            self.menu_now = None
            self.opening = None
            self.on_menu = False
            self.menu_since = obs.elapsed_s
            self.start_index = 0
            self.worked = None
            self.last_candidate = None
            self.forgotten_menus = []
            if hasattr(self.gemma, "on_reload"):
                self.gemma.on_reload(obs.elapsed_s)
        self.last_elapsed = obs.elapsed_s
        self.steps += 1
        scene = Scene(obs.image)
        self.static_steps = (
            self.static_steps + 1
            if (self.last_scene is not None and scene.distance(self.last_scene) < STATIC_DISTANCE)
            else 0
        )
        self.last_scene = scene
        self._maybe_learn_menu(scene)
        prev_menus = list(self.menus)
        self._menu_state(obs, scene)
        for m in prev_menus:
            if m is not self.opening and m not in self.menus:
                self.forgotten_menus.append(m)
        ctl = getattr(self.gemma, "ctl", None)
        if (
            self.on_menu
            and not (ctl is not None and ctl.on)
            and not getattr(self.gemma, "turn_hold", False)
            and (
                obs.elapsed_s <= PROBE_OPEN_S
                or (self.menu_now is not None and self.menu_now is not self.opening)
                or coach_reads_menu(getattr(self.gemma, "notes", ""))
            )
        ):
            option = self._start_candidate(obs)
            if option is not None:
                self.previous = option.label
                self.step_s = time.time() - began
                return self.inputs.play(
                    option,
                    int((obs.info or {}).get("width") or 640),
                    int((obs.info or {}).get("height") or 640),
                    scene,
                    self.world,
                )
            if obs.elapsed_s - self.menu_since < START_PATIENCE_S:
                self.step_s = time.time() - began
                return Action("skip")
        action = self.gemma.step(obs, tools)
        self.previous = self.gemma.last_action
        self.step_s = time.time() - began
        return action

    def _maybe_learn_menu(self, scene: Scene) -> None:
        """Remember a static game-over/menu screen confirmed by the coach for 0-ms future recovery."""
        ctl = getattr(self.gemma, "ctl", None)
        if (ctl is not None and ctl.on) or getattr(self.gemma, "turn_hold", False):
            return
        if self.static_steps < 4 or getattr(self.gemma, "frozen", 0) < 2:
            return
        if not coach_reads_menu(getattr(self.gemma, "notes", "")):
            return
        if self.learned >= MAX_LEARNED_MENUS or len(scene.ink()) < MIN_INK * len(scene.buckets):
            return
        if any(scene.ink_match(m) >= MENU_MATCH for m in self.menus):
            return
        if any(scene.ink_match(m) >= MENU_MATCH for m in self.forgotten_menus):
            return
        self.menus.append(scene)
        self.learned += 1

    last_action = property(lambda self: self.previous)
    thought_s = property(lambda self: self.step_s)
