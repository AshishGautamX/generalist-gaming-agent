"""Tests for the second-round agent changes (coach temperature, timing, menu actions, turn guard)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "data"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from gga import protocol
from src import config
from src.agent import generalist
from src.agent.actions import parse_program
from src.agent.generalist import QwenAgent
from src.backends.flashnext import CoachConvo, FlashNextBackend
from src.backends.mock import MockBackendManager
from src.controller import runtime
from test_core_parity import _make_obs

MENU_REPLY = (
    "SCREEN: title screen with a play button\n"
    "SCORE: ?\n"
    "LEARNED: click play to start\n"
    "PLAN: press play\n"
    "MODE: live\n"
    "ACT: click 500 600\n"
    "CODE: none"
)


def _agent(plan_reply: str = MENU_REPLY) -> QwenAgent:
    return QwenAgent(manager=MockBackendManager(plan_reply=plan_reply))


def test_coach_temperature_is_configurable_and_lower():
    assert config.COACH_TEMP == 0.32
    seen = {}

    def fake_post_full(self, body, timeout):
        seen["temperature"] = body["temperature"]
        return {"message": {"content": "SCREEN: ok", "reasoning_content": ""}, "finish_reason": "stop"}, {}

    backend = FlashNextBackend("http://127.0.0.1:1", "m")
    backend._post_full = fake_post_full.__get__(backend)
    backend._converse(CoachConvo(), "sys", [], "hello", "SCREEN:", 50)
    assert seen["temperature"] == config.COACH_TEMP


def test_timing_constants():
    assert generalist.CTL_PLAN_EVERY_S == 12.0
    assert runtime.CTL_SLOW_S == 0.18


def test_menu_act_queued_only_for_menu_click_and_tap():
    a = _agent()
    a.last_elapsed = 10.0

    a._read_advice(MENU_REPLY, 9.0, allow_actions=True)
    assert a.pending_act and a.pending_act[0]["op"] == "click"

    gameplay = MENU_REPLY.replace("title screen with a play button", "arena gameplay with enemies")
    a._read_advice(gameplay, 9.0, allow_actions=True)
    assert a.pending_act is None

    held = MENU_REPLY.replace("ACT: click 500 600", "ACT: hold ArrowRight 300")
    a._read_advice(held, 9.0, allow_actions=True)
    assert a.pending_act is None

    a.last_elapsed = 40.0   # reply is 31 s old
    a._read_advice(MENU_REPLY, 9.0, allow_actions=True)
    assert a.pending_act is None

    a.last_elapsed = 10.0
    a._read_advice(MENU_REPLY, 9.0, allow_actions=False)
    assert a.pending_act is None


def test_menu_act_is_played_by_step_and_cleared_on_reload():
    a = _agent()
    tools = protocol.tools(640, 480)
    a.step(_make_obs(0.2), tools)
    time.sleep(0.3)   # let the mock coach future finish
    act = a.step(_make_obs(0.4), tools)
    protocol.validate(act.tool, act.params, 640, 480)
    assert a.mode == "coach-act"
    assert a.pending_act is None

    a.pending_act = parse_program("click 500 500")
    a.on_reload(1.0)
    assert a.pending_act is None


def test_keyboard_turn_mode_needs_more_quiet_samples():
    a = _agent()
    a.desc = "A turn-based roguelike dungeon crawl."
    a.last_elapsed = 5.0
    fields = {"MODE": "turns", "ACT": "tap ArrowRight"}

    a.idle_samples, a.idle_live_streak, a.turn_live_prev, a.turn_live = 3, 0, 0.0, 0.0
    a._turn_advice(fields)
    assert a.turn_hold is False

    a.idle_samples, a.idle_live_streak, a.turn_live_prev, a.turn_live = 5, 0, 0.0, 0.0
    a._turn_advice(fields)
    assert a.turn_hold is True
