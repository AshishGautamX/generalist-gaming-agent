"""Parity and safety tests for the modular GGA v21 implementation."""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
for p in (str(REPO_ROOT), str(DATA_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from gga import protocol
from gga.protocol import Observation
from src.agent.actions import Compiler, ToolTable, fmt_program, parse_program
from src.agent.generalist import QwenAgent
from src.agent.prompts import SYSTEM_ACT, SYSTEM_PLAN
from src.agent.router import Agent
from src.backends.mock import MockBackendManager
from src.controller import Controller, ctl_compile, ctl_source, ctl_trial, tile_move
from src.perception.controller_vision import CtlState, CtlTracker, ctl_view
from src.perception.crop import content_box, ctl_debug_overlay, grid_overlay


def _make_jpeg(size=(640, 480), bg=(20, 24, 30), rect_color=(220, 40, 40), rect=(200, 150, 260, 210)) -> bytes:
    im = Image.new("RGB", size, bg)
    arr = np.asarray(im).copy()
    x0, y0, x1, y1 = rect
    arr[y0:y1, x0:x1] = rect_color
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_obs(
    elapsed_s: float = 0.2,
    *,
    width: int = 640,
    height: int = 480,
    game_id: str | None = None,
    description: str = "Survive and score points in a real-time arena.",
    controls: str = "Use WASD or arrow keys to move and left click to fire.",
    image: bytes | None = None,
    last_action: dict | None = None,
) -> Observation:
    info = {
        "description": description,
        "controls": controls,
        "remaining_s": max(0.0, 600.0 - elapsed_s),
        "width": width,
        "height": height,
        "fps": 20,
        "grid_frames": 4,
        "watchdog_frames": 200,
        "max_keys": 8,
        "max_steps": 200,
    }
    if game_id is not None:
        info["game_id"] = game_id
    jpg = image or _make_jpeg((width, height))
    return Observation(
        image=jpg,
        elapsed_s=elapsed_s,
        info=info,
        frames=[(elapsed_s, jpg)],
        held={"keys": [], "buttons": [], "pointer": None},
        program_left_s=0.0,
        last_action=last_action or {},
        frame=int(round(elapsed_s * 20)),
        program=[],
        history=[],
    )


def test_action_grammar_and_protocol_validation():
    W, H = 800, 600
    tools = protocol.tools(W, H)
    table = ToolTable(tools)
    comp = Compiler(W, H, table, None)

    commands = [
        "click 500 500",
        "rclick 250 750",
        "clicks 400 300 5",
        "move 100 200",
        "drag 100 100 800 500",
        "scroll 500 500 300",
        "tap Space",
        "tap 1",
        "hold 2 200",
        "hold as 250",
        "hold ArrowRight+Mouse 600 400 300; tap Space",
        "clear; type hello",
        "wait 150",
    ]
    for cmd in commands:
        ops = parse_program(cmd)
        assert ops, f"Failed to parse: {cmd}"
        act = comp.compile(ops, use_sequence=True)
        protocol.validate(act.tool, act.params, W, H)

    # Verify digit hotkey and chord repair specifics
    assert parse_program("tap 1")[0] == {"op": "tap", "key": "1", "n": 1}
    hold_digit = parse_program("hold 2 200")[0]
    assert hold_digit["keys"] == ["2"] and hold_digit["ms"] == 200
    chord = parse_program("hold as 200")[0]
    assert chord["keys"] == ["a", "s"]
    assert fmt_program(chord_ops := parse_program("hold a+s 200")) == "hold a+s 200"
    assert chord_ops[0]["keys"] == ["a", "s"]


def test_crop_grid_and_debug_overlay():
    # Centered canvas inside flat gray margins
    arr = np.full((600, 1000, 3), 30, dtype=np.uint8)
    arr[100:500, 250:750] = (180, 90, 40)
    im = Image.fromarray(arr)
    box = content_box(im)
    assert box is not None
    x0, y0, x1, y1 = box
    assert 240 <= x0 <= 260 and 740 <= x1 <= 760
    assert 90 <= y0 <= 110 and 490 <= y1 <= 510

    gridded = grid_overlay(im.resize((512, 320)))
    assert gridded.size == (512, 320)
    dbg = ctl_debug_overlay(gridded, {("me",): []})
    assert dbg.size == (512, 320)


def test_controller_sandbox_vision_and_trial_guard():
    # Reject unsafe constructs
    for bad in (
        "import os\ndef control(s):\n    return 'wait 100'",
        "def control(s):\n    while True:\n        pass",
        "def control(s):\n    return eval('1')",
        "def control(s):\n    return s.__class__.__name__",
    ):
        fn, err = ctl_compile(bad)
        assert fn is None and err

    # Extract & compile valid controller using Lopure APIs
    raw = """```python
def control(s):
    foes = s.find((220, 40, 40), tol=40)
    _ = s.projectiles()
    _ = s.lane_center(500)
    if foes:
        f = s.nearest(foes, 500, 500)
        return f'hold Mouse {f.x} {f.y}'
    return 'hold ArrowRight'
```"""
    src = ctl_source(raw)
    fn, err = ctl_compile(src)
    assert fn is not None and err == ""

    im1 = Image.open(io.BytesIO(_make_jpeg(rect=(180, 150, 240, 210))))
    im2 = Image.open(io.BytesIO(_make_jpeg(rect=(220, 150, 280, 210))))
    v1, v2 = ctl_view(im1), ctl_view(im2)
    tracker = CtlTracker()
    tracker.update(v1, 0.2, "hold d")
    tracker.update(v2, 0.4, "hold d")

    assert ctl_trial(fn, src, [(0.2, v1), (0.4, v2)], tracker) == ""

    # Immediate-DONE guard must reject controllers that always return DONE
    done_src = "def control(s):\n    return 'DONE'"
    done_fn, done_err = ctl_compile(done_src)
    assert done_fn is not None and done_err == ""
    t_err = ctl_trial(done_fn, done_src, [(0.2, v1), (0.4, v2)], tracker)
    assert "DONE" in t_err

    # Verify live Controller.call and CtlState.template
    ctl = Controller(fn, src, 0.4)
    line, fail = ctl.call(v2, v1, 0.4, tracker)
    assert fail == "" and line.startswith("hold Mouse")
    state = CtlState(v2, v1, ctl.mem, 0.2, 1, line, tracker)
    assert isinstance(state.template(350, 350), list)


def test_pixel_2048_expectimax():
    board = (1, 1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    mv = tile_move(board)
    assert mv in ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")


def test_qwen_agent_loop_reload_and_router():
    mock_mgr = MockBackendManager(
        actor_reply="ACT: hold ArrowRight 200",
        plan_reply=(
            "SCREEN: arena gameplay\n"
            "SCORE: 10\n"
            "LEARNED: red blobs are enemies\n"
            "PLAN: dodge and shoot\n"
            "MODE: live\n"
            "ACT: hold ArrowRight 200\n"
            "CODE: none"
        ),
    )
    agent = QwenAgent(manager=mock_mgr)
    tools = protocol.tools(640, 480)

    # First two steps trigger async coach and execute actor
    a1 = agent.step(_make_obs(0.2), tools)
    protocol.validate(a1.tool, a1.params, 640, 480)
    time.sleep(0.05)  # allow mock background coach thread to resolve
    a2 = agent.step(_make_obs(0.4, image=_make_jpeg(rect=(240, 150, 300, 210))), tools)
    protocol.validate(a2.tool, a2.params, 640, 480)
    assert "LEARNED: red blobs are enemies" in agent.notes

    # Reload preserves LEARNED while clearing SCREEN/PLAN
    agent.on_reload(1.0)
    assert agent.notes == "LEARNED: red blobs are enemies"

    # Top-level Router: sample game dispatches to scripted solver unless bypassed
    router_default = Agent(manager=mock_mgr, bypass_solvers=False)
    sample_obs = _make_obs(0.2, width=640, height=640, game_id="off_line")
    a_sample = router_default.step(sample_obs, protocol.tools(640, 640))
    protocol.validate(a_sample.tool, a_sample.params, 640, 640)
    assert router_default.solver is not router_default.fallback

    router_bypass = Agent(manager=mock_mgr, bypass_solvers=True)
    a_gen = router_bypass.step(sample_obs, protocol.tools(640, 640))
    protocol.validate(a_gen.tool, a_gen.params, 640, 640)
    assert router_bypass.solver is router_bypass.fallback


def test_prompt_parity_with_v21_notebook():
    nb_path = REPO_ROOT / "gga-sglang-cache-builder.ipynb"
    if not nb_path.is_file():
        return
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell13 = "".join(nb["cells"][13]["source"])
    assert "Do NOT click Restart, Reset, or New Game buttons while a run is active" in SYSTEM_ACT
    assert "Do NOT click Restart, Reset, or New Game buttons while a run is active" in cell13
    assert "SCORE: the CURRENT run's score, money or level shown (never a best/high record), or ?" in SYSTEM_PLAN
    assert "SCORE: the CURRENT run's score, money or level shown (never a best/high record), or ?" in cell13
    assert "s.template(x, y, w=48, h=48)" in SYSTEM_PLAN
    assert "s.projectiles()" in SYSTEM_PLAN
    assert "s.lane_center(y=650)" in SYSTEM_PLAN
