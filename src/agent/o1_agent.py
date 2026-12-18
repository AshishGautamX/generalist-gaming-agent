"""Two-tier O1 agent base class providing pixel-based menu/start-screen escape.

Extracted from Cell 18 (o1_agent.py) of gga-sglang-cache-builder.ipynb (v21).
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from gga.protocol import Action
from src.agent.o1_actions import (
    MAX_OPTIONS,
    InputState,
    Plan,
    default_options,
    movement_keys,
    parse_option,
    start_candidates,
)
from src.perception.scene import MIN_INK, Scene

REFRESH_S = 25.0
MIN_GAP_S = 4.0
CHANGE_DISTANCE = 0.30
STATIC_DISTANCE = 0.004
STALL_STEPS = 15
MENU_MATCH = 0.6
OPENING_WINDOW_S = 3.0
START_EVERY = 2
START_PATIENCE_S = 10.0
MENU_STATIC_STEPS = 3
MAX_LEARNED_MENUS = 2
NOTES_CHARS = 600


class TwoTierAgent:
    def __init__(self, orchestrator, picker, options=None, start: bool = True) -> None:
        self.orchestrator, self.picker, self.start = orchestrator, picker, start
        self.fixed_options = options
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="orchestrator") if orchestrator else None
        self.trace_path = os.environ.get("O1_TRACE")
        self.last_elapsed = float("inf")
        self.step_s = 0.0
        self.game = 0
        self._new_game(None)

    def _new_game(self, info) -> None:
        self.game += 1
        self.inputs = InputState()
        self.previous = "none"
        self.steps = 0
        self.static_steps = 0
        self.last_scene = None
        self.pending = None
        self.asked_at = None
        self.retry = False
        self.asked_on_menu = None
        self.plan_scene = None
        self.plan = None
        self.menus = []
        self.learned = 0
        self.menu_now = None
        self.opening = None
        self.on_menu = False
        self.menu_since = 0.0
        self.start_index = 0
        self.start_option = None
        self.worked = None
        self.last_candidate = None
        self.notes = ""
        self.targets = {}
        self.world = {"keys4": movement_keys(info["controls"] if info else ""), "player": None, "player_at": None}
        self.candidates = start_candidates(info["controls"]) if info else []
        if info is not None:
            if callable(self.fixed_options):
                options = self.fixed_options(info["controls"])
            else:
                options = self.fixed_options or default_options(info["controls"])
            self.plan = Plan(None, options, "fixed" if self.fixed_options else "default")
            self._trace({"event": "plan", "t": 0.0, "source": self.plan.source, "options": [o.label for o in options]})
        self.picker.new_game()

    def _trace(self, record: dict) -> None:
        if self.trace_path:
            with open(self.trace_path, "a", encoding="utf-8") as file:
                file.write(json.dumps({"game": self.game, **record}) + "\n")

    def _take(self, plan, asked_scene, asked_static, t, asked_at) -> None:
        if plan.screen and plan.screen not in self.notes:
            self.notes = (self.notes + " / " + plan.screen).strip(" /")[:NOTES_CHARS]
        if plan.player:
            self.world["player"] = plan.player
        self.targets.update(plan.targets)
        if plan.phase in ("menu", "gameover"):
            self.start_option = plan.options[0]
            known = any(asked_scene.ink_match(menu) >= MENU_MATCH for menu in self.menus)
            if (
                not known
                and asked_static
                and self.learned < MAX_LEARNED_MENUS
                and len(asked_scene.ink()) >= MIN_INK * len(asked_scene.buckets)
            ):
                self.menus.append(asked_scene)
                self.learned += 1
                self._trace({"event": "menu_learned", "t": t})
        labels = {option.label for option in plan.options}
        extra = []
        for colour, role in self.targets.items():
            option = parse_option(f"{'away' if role == 'avoid' else 'toward'} {colour} | {role}")
            if option and option.label not in labels:
                extra.append(option)
        plan.options = (plan.options[:1] + extra + plan.options[1:])[:MAX_OPTIONS]
        self.plan, self.plan_scene = plan, asked_scene
        self._trace(
            {
                "event": "plan",
                "t": t,
                "asked_t": round(asked_at, 2),
                "source": plan.source,
                "latency_s": round(plan.latency_s, 2),
                "phase": plan.phase,
                "goal": plan.goal,
                "screen": plan.screen,
                "player": plan.player,
                "targets": plan.targets,
                "options": [o.label for o in plan.options],
                "rejected": plan.rejected,
            }
        )

    def _orchestrate(self, obs, scene) -> None:
        t = round(obs.elapsed_s, 2)
        if self.pending is not None:
            future, game, asked_at, asked_scene, asked_static = self.pending
            if not future.done():
                return
            self.pending = None
            if game == self.game:
                try:
                    self._take(future.result(), asked_scene, asked_static, t, asked_at)
                except Exception as exc:
                    self.plan_scene = asked_scene
                    self.asked_at, self.retry = obs.elapsed_s, True
                    self._trace(
                        {
                            "event": "plan_failed",
                            "t": t,
                            "asked_t": round(asked_at, 2),
                            "error": f"{type(exc).__name__}: {exc}"[:400],
                        }
                    )
        since = float("inf") if self.asked_at is None else obs.elapsed_s - self.asked_at
        why = None
        if since >= REFRESH_S:
            why = "timer"
        elif since >= MIN_GAP_S:
            if self.retry:
                why = "retry after a failure"
            elif self.asked_on_menu is not None and self.on_menu != self.asked_on_menu:
                why = "menu appeared" if self.on_menu else "menu left"
            elif self.plan_scene is not None and scene.distance(self.plan_scene) > CHANGE_DISTANCE:
                why = "screen changed"
            elif self.static_steps >= STALL_STEPS:
                why = "screen stalled"
        if why:
            self.retry = False
            self.asked_at, self.asked_on_menu = obs.elapsed_s, self.on_menu
            future = self.pool.submit(
                self.orchestrator.propose,
                obs.info["description"],
                obs.info["controls"],
                obs.image,
                self.plan.goal,
                self.notes,
            )
            self.pending = (future, self.game, obs.elapsed_s, scene, self.static_steps >= MENU_STATIC_STEPS)
            self._trace({"event": "ask", "t": t, "why": why})

    def _menu_state(self, obs, scene) -> None:
        if not self.menus and obs.elapsed_s <= OPENING_WINDOW_S and len(scene.ink()) >= MIN_INK * len(scene.buckets):
            self.menus.append(scene)
            self.opening = scene
        self.menu_now = next((menu for menu in self.menus if scene.ink_match(menu) >= MENU_MATCH), None)
        if (
            self.menu_now is not None
            and self.menu_now is not self.opening
            and self.on_menu
            and obs.elapsed_s - self.menu_since >= START_PATIENCE_S
        ):
            self.menus.remove(self.menu_now)
            self.menu_now = None
            self._trace({"event": "menu_forgotten", "t": round(obs.elapsed_s, 2)})
        on_menu = self.menu_now is not None
        if on_menu and not self.on_menu:
            self.menu_since, self.start_index = obs.elapsed_s, 0
            self._trace({"event": "menu", "t": round(obs.elapsed_s, 2)})
        if self.on_menu and not on_menu:
            self.worked = self.last_candidate
            self._trace(
                {
                    "event": "menu_left",
                    "t": round(obs.elapsed_s, 2),
                    "after_s": round(obs.elapsed_s - self.menu_since, 2),
                    "last_candidate": self.worked.label if self.worked else None,
                }
            )
        self.on_menu = on_menu

    def _start_candidate(self, obs):
        waited = obs.elapsed_s - self.menu_since
        if self.steps % (START_EVERY if waited < START_PATIENCE_S else 5):
            return None
        seen, ordered = set(), []
        for option in [self.worked, self.start_option, *self.candidates]:
            if option is not None and option.label not in seen:
                seen.add(option.label)
                ordered.append(option)
        option = ordered[self.start_index % len(ordered)]
        self.start_index += 1
        self.last_candidate = option
        return option

    def step(self, obs, tools) -> Action:
        began = time.time()
        if obs.elapsed_s < self.last_elapsed:
            self._new_game(obs.info)
        self.last_elapsed = obs.elapsed_s
        self.steps += 1
        scene = Scene(obs.image)
        if self.last_scene is not None and scene.distance(self.last_scene) < STATIC_DISTANCE:
            self.static_steps += 1
        else:
            self.static_steps = 0
        self.last_scene = scene
        self._menu_state(obs, scene)
        if self.orchestrator is not None:
            self._orchestrate(obs, scene)
        if self.world["player"]:
            self.world["player_at"] = scene.player(self.world["player"], self.world["player_at"])
        options = self.plan.options
        mode, option = "pick", None
        if self.start and self.on_menu:
            option = self._start_candidate(obs)
            mode = "start" if option else "pick"
            if option is None and obs.elapsed_s - self.menu_since < START_PATIENCE_S:
                mode = "hold"
        if mode == "pick":
            try:
                index = self.picker.pick(
                    options,
                    {
                        "jpeg": obs.image,
                        "scene": scene,
                        "description": obs.info["description"],
                        "controls": obs.info["controls"],
                        "goal": self.plan.goal,
                        "notes": self.notes,
                        "previous": self.previous,
                        "static_steps": self.static_steps,
                        "targets": self.targets,
                        "player": self.world["player"],
                        "player_at": self.world["player_at"],
                    },
                )
            except Exception:
                print(traceback.format_exc(), file=sys.stderr, flush=True)
                self._trace({"event": "pick_failed", "t": round(obs.elapsed_s, 2), "error": traceback.format_exc()[-400:]})
                index = 0
            option = options[index]
        if option is None:
            action, label = Action("skip"), "skip"
        else:
            action = self.inputs.play(option, obs.info["width"], obs.info["height"], scene, self.world)
            label = self.previous = option.label
        last = obs.last_action or {}
        self._trace(
            {
                "event": "step",
                "t": round(obs.elapsed_s, 2),
                "mode": mode,
                "pick": label,
                "n": len(options),
                "menu": self.on_menu,
                "ms": round(1000 * (time.time() - began), 1),
                "last_ok": last.get("ok"),
                "last_error": last.get("error"),
                "lat": last.get("wall_latency_s"),
            }
        )
        self.step_s = time.time() - began
        return action
