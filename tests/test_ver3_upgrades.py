"""Verification tests for ver3.0 high-safety generalist upgrades."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "data"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from gga import inputs as gga_inputs
from gga import protocol
from src import config
from src.agent.actions import Compiler, ToolTable, fmt_program, parse_program
from src.agent.generalist import QwenAgent, build_game_unstick
from src.agent.start_step import StartStepAgent
from src.backends.mock import MockBackendManager
from src.controller import ctl_compile, ctl_trial, runtime
from src.perception.controller_vision import CtlTracker, ctl_view
from test_core_parity import _make_jpeg, _make_obs


def _flat_canvas_jpeg(width=640, height=480, fg=(220, 60, 60)) -> bytes:
    arr = np.full((height, width, 3), 24, dtype=np.uint8)
    arr[100:380, 140:500] = fg
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _full_bleed_jpeg(width=640, height=480) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, : width // 2] = (200, 40, 40)
    arr[:, width // 2 :] = (40, 200, 40)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _menu_jpeg(width=640, height=480, bg=(18, 22, 30), accent=(240, 200, 40)) -> bytes:
    arr = np.full((height, width, 3), bg, dtype=np.uint8)
    arr[180:250, 220:420] = accent
    arr[280:310, 260:380] = (230, 230, 230)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_ver3_config_and_runtime_limits():
    assert config.COACH_THINK == 2400
    assert config.COACH_TEMP == 0.32
    assert runtime.CTL_MAX_S == 110.0
    assert runtime.CTL_STILL == 12


def test_markdown_coach_parsing_and_screen_verified_menu_stall_act():
    a = QwenAgent(manager=MockBackendManager())
    a.last_elapsed = 25.0

    bold_menu = (
        "- **SCREEN:** Game Over! Press Retry\n"
        "**SCORE**: 120\n"
        "**LEARNED:** enemies spawn from top\n"
        "**PLAN**: click retry button\n"
        "**MODE**: live\n"
        "- **ACT**: click 400 500\n"
        "CODE: none"
    )
    # Same screen allows up to 30s age
    a._read_advice(bold_menu, 5.0, allow_actions=True, asked_skey="abc", current_skey="abc")
    assert "SCREEN: Game Over!" in a.notes
    assert a.pending_act and a.pending_act[0]["op"] == "click"

    # Different screen with age > 4s blocks stale menu ACT
    a._read_advice(bold_menu, 18.0, allow_actions=True, asked_skey="abc", current_skey="xyz")
    assert a.pending_act is None

    # Frozen non-menu stall on same screen allows drag/click/tap/type/clear
    a.frozen = 3
    stall_reply = (
        "SCREEN: puzzle board\n"
        "SCORE: 0\n"
        "LEARNED: swap adjacent tiles\n"
        "PLAN: drag tile right\n"
        "MODE: live\n"
        "ACT: drag 200 200 400 200\n"
        "CODE: none"
    )
    a._read_advice(stall_reply, 10.0, allow_actions=True, asked_skey="abc", current_skey="abc")
    assert a.pending_act and a.pending_act[0]["op"] == "drag"

    # Still rejects hold in stall ACT
    hold_reply = stall_reply.replace("ACT: drag 200 200 400 200", "ACT: hold ArrowRight 300")
    a._read_advice(hold_reply, 10.0, allow_actions=True, asked_skey="abc", current_skey="abc")
    assert a.pending_act is None


def test_chained_clicks_frame_aligned_and_valid():
    W, H = 800, 600
    tools = protocol.tools(W, H)
    comp = Compiler(W, H, ToolTable(tools), None)

    act_pair = comp.compile(parse_program("click 200 200; click 600 600"), use_sequence=True)
    assert act_pair.tool == "sequence"
    protocol.validate(act_pair.tool, act_pair.params, W, H)
    steps = act_pair.params["steps"]
    assert steps[0]["duration_ms"] == 50 and steps[0]["buttons"] == []
    assert steps[1]["duration_ms"] == 90 and steps[1]["buttons"] == ["left"]
    assert steps[2]["duration_ms"] == 50 and steps[2]["buttons"] == []
    starts, end, _ = gga_inputs.schedule(steps, f0=0, keys=set(), buttons=set())
    assert len(set(starts[:3])) == 3 and starts[-1] > starts[0] and end >= starts[-1]

    act_burst = comp.compile(parse_program("clicks 500 500 5"), use_sequence=True)
    assert act_burst.tool == "sequence"
    protocol.validate(act_burst.tool, act_burst.params, W, H)
    assert act_burst.params["steps"][0]["duration_ms"] == 50
    assert act_burst.params["steps"][1]["duration_ms"] == 45


def test_controls_aware_unstick_and_anti_noop_override():
    unstick = build_game_unstick("Use WASD to move. Press 'R' to restart! Press Z to confirm.")
    assert unstick[0] == "tap r"
    assert unstick[1] == "tap z"

    mock_mgr = MockBackendManager(actor_reply="ACT: tap x")
    a = QwenAgent(manager=mock_mgr)
    tools = protocol.tools(640, 480)
    obs_img = _make_jpeg()
    obs1 = _make_obs(0.2, image=obs_img, controls="Press R to restart.")
    a.step(obs1, tools)
    # Simulate tap x previously proving to be a no-op on current screen
    from src.perception.crop import screen_key, small_gray

    skey = screen_key(small_gray(Image.open(io.BytesIO(obs_img)).convert("RGB")))
    a.noop[skey] = {fmt_program(parse_program("tap x"))}
    a.frozen = 2
    act = a.step(_make_obs(0.4, image=obs_img, controls="Press R to restart."), tools)
    protocol.validate(act.tool, act.params, 640, 480)
    assert a.mode == "noop-escape"


def test_ctl_state_forgiving_signatures():
    src = """def control(s):
    _ = s.width + s.height
    p = s.pixel((500, 500))
    foes = s.find(220, 40, 40, 40)
    if foes and p:
        return f'hold Mouse {foes[0].x} {foes[0].y}'
    return 'hold ArrowRight'
"""
    fn, err = ctl_compile(src)
    assert fn is not None and err == ""
    im1 = Image.open(io.BytesIO(_make_jpeg(rect=(180, 150, 240, 210))))
    im2 = Image.open(io.BytesIO(_make_jpeg(rect=(220, 150, 280, 210))))
    v1, v2 = ctl_view(im1), ctl_view(im2)
    tracker = CtlTracker()
    tracker.update(v1, 0.2, "hold d")
    tracker.update(v2, 0.4, "hold d")
    assert ctl_trial(fn, src, [(0.2, v1), (0.4, v2)], tracker) == ""


def test_crop_hysteresis_requires_three_full_bleed_frames():
    a = QwenAgent(manager=MockBackendManager())
    tools = protocol.tools(640, 480)

    # 1 full-bleed flash frame must NOT lock self.full
    a.step(_make_obs(0.2, image=_full_bleed_jpeg()), tools)
    assert a.full is False and a.full_streak == 1

    # Next centered canvas resets streak and enables crop
    a.step(_make_obs(0.4, image=_flat_canvas_jpeg()), tools)
    assert a.full is False and a.full_streak == 0 and a.box is not None

    # 3 consecutive full-bleed frames lock self.full
    for i in range(3):
        a.step(_make_obs(0.6 + 0.2 * i, image=_full_bleed_jpeg()), tools)
    assert a.full is True


def test_start_step_learns_and_escapes_game_over_menu():
    mock_mgr = MockBackendManager(actor_reply="ACT: hold ArrowRight 200")
    qwen = QwenAgent(manager=mock_mgr)
    agent = StartStepAgent(model_agent=qwen)
    tools = protocol.tools(640, 480)

    opening_img = _menu_jpeg(bg=(10, 10, 40), accent=(250, 250, 250))
    play_img = _flat_canvas_jpeg(fg=(40, 180, 80))
    gameover_img = _menu_jpeg(bg=(40, 10, 10), accent=(240, 120, 20))

    # Step 1 registers opening menu, then step 2 enters gameplay
    agent.step(_make_obs(0.2, image=opening_img), tools)
    assert len(agent.menus) == 1
    agent.step(_make_obs(0.4, image=play_img), tools)
    assert agent.on_menu is False

    # Game-over screen appears at t=20s (after PROBE_OPEN_S=15s) and stays static
    mock_mgr.plan_reply = (
        "SCREEN: Game Over - click Retry\nSCORE: 0\nLEARNED: avoid red\nPLAN: click retry\nMODE: live\nACT: click 320 220\nCODE: none"
    )
    qwen.notes = "SCREEN: Game Over - click Retry\nLEARNED: avoid red\nPLAN: retry"
    for i in range(8):
        agent.step(_make_obs(20.0 + 0.2 * i, image=gameover_img), tools)
    assert agent.learned == 1 and len(agent.menus) == 2

    # Leave game-over back to gameplay, then return to exact game-over at t=120s
    mock_mgr.plan_reply = (
        "SCREEN: playing level 2\nSCORE: 10\nLEARNED: avoid red\nPLAN: keep moving\nMODE: live\nACT: hold ArrowRight 200\nCODE: none"
    )
    agent.step(_make_obs(30.0, image=play_img), tools)
    assert agent.on_menu is False
    qwen.notes = "SCREEN: playing level 2"
    agent.step(_make_obs(120.0, image=gameover_img), tools)
    assert agent.on_menu is True
    assert agent.menu_now is not None and agent.menu_now is not agent.opening

    # If the learned menu cannot be left within START_PATIENCE_S, it is forgotten and not re-learned
    for j in range(1, 15):
        agent.step(_make_obs(120.0 + j * 1.0, image=gameover_img), tools)
    assert len(agent.forgotten_menus) == 1
    assert len(agent.menus) == 1
    qwen.notes = "SCREEN: Game Over - click Retry"
    qwen.frozen = 3
    for k in range(5):
        agent.step(_make_obs(140.0 + 0.2 * k, image=gameover_img), tools)
    assert len(agent.menus) == 1
