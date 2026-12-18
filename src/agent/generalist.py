"""Generalist VLM planner/actor + closed-loop controller agent (exact v21 QwenAgent parity)."""
from __future__ import annotations

import io
import json
import re
import time
from collections import deque
from typing import Any

import numpy as np
from PIL import Image

from gga.protocol import Action
from src.agent.actions import Compiler, ToolTable, clamp, fmt_program, norm_key, parse_program, refusal_text
from src.agent.coach import COACH_STALE_S, BackgroundCoach, get_background_coach
from src.agent.prompts import SYSTEM_ACT, SYSTEM_PLAN, UNSTICK, coach_reads_menu
from src.backends import COACH_STATS, CoachConvo, get_manager
from src.backends.flashnext import CONVO_KEEP_PAIRS, CONVO_TRIM_AT
from src.controller import (
    CTL_MAX_ERR,
    CTL_MAX_S,
    CTL_RESEND_S,
    CTL_STILL,
    Controller,
    ctl_compile,
    ctl_source,
    ctl_trial,
    read_tiles,
    tile_move,
)
from src.perception.controller_vision import CtlTracker, ctl_palette, ctl_still, ctl_view
from src.perception.crop import (
    CROP,
    CROP_MARGIN,
    CROP_MIN_CUT,
    CROP_MIN_SIDE,
    GRID_OVERLAY,
    UPSCALE_TO,
    content_box,
    ctl_debug_overlay,
    grid_overlay,
    jpeg_of,
    screen_key,
    small_gray,
)

CTL_PLAN_EVERY_S = 12.0
SCENE_PLAN_GAP_S = 3.0
LIVE_FREEZE_UNSTICK = 12
MENU_ACT_MAX_AGE_S = 12.0   # a coach reply older than this (game time) is not played as a menu action
MENU_ACT_SAME_SCREEN_MAX_AGE_S = 30.0
KB_TURN_MIN_IDLE = 5        # quiet intervals needed before keyboard turn mode is allowed
_ADVICE_RE = re.compile(r"^\s*[-*#]*\s*\**\s*(SCREEN|SCORE|LEARNED|PLAN|MODE|ACT)\s*\**\s*:\s*(.*)", re.I)
_MOVE_KEYS = frozenset({"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "w", "a", "s", "d"})
_IGNORE_UNSTICK_WORDS = frozenset({"any", "a", "the", "this", "that", "to", "or", "and", "of", "on", "in"})


def build_game_unstick(controls: str) -> list[str]:
    """Prepend non-movement keys named in `controls` before generic UNSTICK probes."""
    text = controls or ""
    extra: list[str] = []
    seen = set(UNSTICK)

    def _add_tok(tok: str) -> None:
        if len(extra) >= 6:
            return
        if tok.lower() in _IGNORE_UNSTICK_WORDS:
            return
        nk = norm_key(tok)
        if not nk or nk in _MOVE_KEYS:
            return
        cmd = f"tap {nk}"
        if cmd not in seen:
            seen.add(cmd)
            extra.append(cmd)

    for m in re.finditer(r"\b(?:press|tap|hit|push|key)\s+['\"]?([A-Za-z0-9]+)['\"]?\b", text, re.I):
        _add_tok(m.group(1))
    for m in re.finditer(r"(?<![A-Za-z'])([A-Z])(?![A-Za-z'])", text):
        letter = m.group(1)
        if letter not in ("A", "I", "W", "S", "D"):
            _add_tok(letter)
    return extra + list(UNSTICK)
IMG_SIDE = 1024
FROZEN_EPS = 0.004
BIG_CHANGE = 0.22
UNSTICK_AFTER = 6
COMMIT_MAX_S = 1.5
TURN_SETTLE_S = 0.8
TURN_SETTLE_MAX_S = 3.0
TURN_QUIET_S = 3.0
TURN_LIVE_EPS = 0.008
JOURNAL_N = 8
JOURNAL_FIELD_MAX = 400
JOURNAL_MAX_CHARS = 4000
JOURNAL_NOTE_MAX = 450
DIFF_EPS = 24
DIFF_MIN_SHARE = 0.0005


class QwenAgent:
    """Planner/actor + synthesized controller generalist gaming agent (exact v21 parity)."""

    def __init__(self, manager: Any = None, coach: BackgroundCoach | None = None) -> None:
        self._manager = manager
        self._coach = coach
        self.last_elapsed = float("inf")
        self.desc: str | None = None
        self.game_epoch = 0
        self.table, self._tools_id = ToolTable([]), None
        self._new_game()

    @property
    def manager(self) -> Any:
        return self._manager if self._manager is not None else get_manager()

    @property
    def coach(self) -> BackgroundCoach:
        if self._coach is None:
            self._coach = get_background_coach(self._manager)
        return self._coach

    def _T(self, key: str) -> Any:
        return self.manager.timing[key]

    def reset_game(self) -> None:
        self.last_elapsed = float("inf")
        self.desc = None
        self._new_game()

    def _new_game(self) -> None:
        self.game_epoch = getattr(self, "game_epoch", 0) + 1
        print("coach thinking so far:", COACH_STATS)
        self.steps = 0
        self.notes = ""
        self.big_before = None
        self.convo = CoachConvo()
        self.journal: list[tuple[float, dict[str, str]]] = []
        self.turn_hold, self.turn_ops, self.turn_until, self.turn_t = False, None, None, 0.0
        self.turn_live, self.turn_live_prev, self.turn_moves, self.turn_still = 0.0, 0.0, 0, 0
        self.idle_live_streak, self.idle_samples, self.idle_max_active = 0, 0, 0.0
        self.calm_tail_samples, self.turn_live_frames = 0, 0
        self._reloaded_step = False
        self.last_prog_s = 0.0
        self.tile_board, self.tile_sent, self.tile_attempts = None, -1.0, 0
        self.plan_t: float | None = None
        self.pending_plan = None
        self.pending_act: list[dict[str, Any]] | None = None
        self.coach_reply_can_act = False
        self.log: deque[dict[str, Any]] = deque(maxlen=8)
        self.frames: deque[tuple[float, bytes]] = deque(maxlen=48)
        self.prev_small: np.ndarray | None = None
        self.frozen = 0
        self.scores: deque[tuple[float, str]] = deque(maxlen=6)
        self.pointer: tuple[int, int] | None = None
        self.use_sequence = True
        self.seq_refusals = 0
        self.last_tool: str | None = None
        self.noop: dict[str, set[str]] = {}
        self.unstick_i = 0
        self.last_action = "none"
        self.thought_s = 0.0
        self.mode = ""
        self.run_entry: dict[str, Any] | None = None
        self.next_entry: dict[str, Any] | None = None
        self.commit_until = -1.0
        self.lat_est = 0.4
        self.win_active = 0.0
        self.union = None
        self.full = False
        self.full_streak = 0
        self.last_big_change_t = -1e9
        self.controls_text: str | None = None
        self.game_unstick: list[str] = list(UNSTICK)
        self.box = self.fbox = None
        self.view_box = None
        self.ctl: Controller | None = None
        self.ctl_cur = self.ctl_prev = None
        self.ctl_note = ""
        self.ctl_events: list[str] = []
        self.ctl_track = CtlTracker()
        self.ctl_vnow = None
        self.ctl_plan_view = None
        self.ctl_samples: deque[tuple[float, Any]] = deque(maxlen=3)

    def on_reload(self, el: float = 0.0) -> None:
        """Browser reload/relaunch within same game: clear transient timers while keeping LEARNED notes."""
        self.pointer = None
        self.prev_small = None
        self.last_tool = None
        self.run_entry = None
        self.next_entry = None
        self.commit_until = -1.0
        self.last_prog_s = 0.0
        self.tile_board, self.tile_sent, self.tile_attempts = None, -1.0, 0
        self.turn_hold = False
        self.turn_ops = None
        self.turn_until = None
        self.turn_still = 0
        self.turn_live = 0.0
        self.turn_live_prev = 0.0
        self.coach_reply_can_act = False
        self.pending_plan = None
        self.pending_act = None
        self.game_epoch += 1
        self.frozen = 0
        self.full_streak = 0
        self.last_big_change_t = -1e9
        self.win_active = 0.0
        self.frames.clear()
        self.ctl_samples.clear()
        self.big_before = None
        self.ctl_prev = self.ctl_cur = self.ctl_vnow = None
        self.ctl_track.reset()
        if self.ctl is not None:
            self._ctl_stop("reload", el)
        self.plan_t = None
        self.last_action = "none"
        self.notes = "\n".join(s for s in self.notes.splitlines() if s.startswith("LEARNED:"))
        self.idle_live_streak, self.idle_samples, self.idle_max_active = 0, 0, 0.0
        self.calm_tail_samples, self.turn_live_frames = 0, 0
        self.ctl_plan_view = None
        self._reloaded_step = True

    def step(self, obs, tools) -> Action:
        t0 = time.time()
        pad = self._T("ACT_SECONDS")
        try:
            action, pad = self._step(obs, tools)
        except Exception as e:
            print("agent error:", repr(e)[:300])
            action = Action("skip")
        self.thought_s = time.time() - t0
        time.sleep(max(0.0, pad - self.thought_s))
        return action

    def _step(self, obs, tools) -> tuple[Action, float]:
        el = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
        info = getattr(obs, "info", None) or {}
        desc = str(info.get("description", ""))
        controls = str(info.get("controls", ""))
        receipt = getattr(obs, "last_action", None) or {}
        restarted = any(d.get("code") in ("reload", "relaunch") for d in (receipt.get("dropped") or []))
        already_reloaded = self._reloaded_step
        self._reloaded_step = False
        if (
            (not already_reloaded and restarted)
            or el < self.last_elapsed - 0.5
            or (self.desc is not None and desc != self.desc)
        ):
            self._new_game()
        self.desc = desc
        if controls != self.controls_text:
            self.controls_text = controls
            self.game_unstick = build_game_unstick(controls)
        self.last_elapsed = el
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)

        frame = Image.open(io.BytesIO(obs.image)).convert("RGB")
        W = int(info.get("width") or frame.size[0])
        H = int(info.get("height") or frame.size[1])

        small = small_gray(frame)
        delta = 1.0 if self.prev_small is None else float(np.abs(small - self.prev_small).mean())
        motion = 0.0
        recent = list(getattr(obs, "frames", None) or [])
        if len(recent) >= 2:
            a, b = jpeg_of(recent[0]), jpeg_of(recent[-1])
            if a and b:
                motion = float(np.abs(small_gray(Image.open(io.BytesIO(b))) - small_gray(Image.open(io.BytesIO(a)))).mean())
        active = max(delta, motion) if self.prev_small is not None else 1.0
        if self.run_entry is not None and self.prev_small is not None:
            e = self.run_entry
            e["change"] = max(e["change"] or 0.0, delta)
            e["active"] = max(e["active"], active)
        ran = self.run_entry
        if self.next_entry is not None:
            self._finish(self.run_entry)
            self.run_entry, self.next_entry = self.next_entry, None
            self.lat_est = clamp(0.7 * self.lat_est + 0.3 * (el - self.run_entry["t"]), 0.2, 1.5)
            self.commit_until = el + self.run_entry["commit"]
        self.win_active = max(self.win_active, active)
        self.turn_still = self.turn_still + 1 if active < FROZEN_EPS else 0
        is_idle_interval = (
            ran is None
            or ran["cmd"] in ("skip", "wait")
            or (el > self.commit_until + 0.35 and "hold " not in ran["cmd"].lower())
        )
        if is_idle_interval and self.steps > 1 and delta <= BIG_CHANGE:
            self.idle_samples += 1
            self.idle_max_active = max(self.idle_max_active, active)
            self.idle_live_streak = self.idle_live_streak + 1 if active >= TURN_LIVE_EPS else 0
        if len(recent) >= 2:
            if self.steps == 1 and len(recent) >= 4:
                tail_jpegs = [jpeg_of(recent[k]) for k in range(len(recent) - 4, len(recent))]
                if all(tail_jpegs):
                    pairs = [
                        float(
                            np.abs(
                                small_gray(Image.open(io.BytesIO(tail_jpegs[i + 1])))
                                - small_gray(Image.open(io.BytesIO(tail_jpegs[i])))
                            ).mean()
                        )
                        for i in range(len(tail_jpegs) - 1)
                    ]
                    if pairs and max(pairs) < FROZEN_EPS:
                        self.calm_tail_samples += len(pairs)
            else:
                j_prev, j_cur = jpeg_of(recent[-2]), jpeg_of(recent[-1])
                if j_prev and j_cur:
                    tail_m = float(
                        np.abs(small_gray(Image.open(io.BytesIO(j_cur))) - small_gray(Image.open(io.BytesIO(j_prev)))).mean()
                    )
                    if tail_m < FROZEN_EPS:
                        self.calm_tail_samples += 1
                    else:
                        self.calm_tail_samples = max(0, self.calm_tail_samples - 1)
        self.prev_small = small
        skey = screen_key(small)

        refused = refusal_text(getattr(obs, "last_action", None))
        if refused and self.last_tool == "sequence":
            self.seq_refusals += 1
            if self.seq_refusals >= 3:
                self.use_sequence = False
        elif self.last_tool == "sequence":
            self.seq_refusals = 0

        self._update_crop(frame, W, H)
        if delta > BIG_CHANGE:
            self.coach_reply_can_act = False
            self.last_big_change_t = el
            if self.frames and self.steps > 2:
                self.big_before = (self.frames[-1][0], self.frames[-1][1], el)
        self.frames.append((el, obs.image))
        try:
            held = ran["cmd"] if ran is not None and el - ran["t"] < 2.0 else None
            self.ctl_vnow = ctl_view(frame, self.fbox)
            self.ctl_samples.append((el, self.ctl_vnow))
            self.ctl_track.update(self.ctl_vnow, el, held, scene_change=delta > BIG_CHANGE)
        except Exception as e:
            print("ctl tracker error:", repr(e)[:160])
            self.ctl_vnow = None
        self.steps += 1

        if (
            not self.turn_hold
            and not (self.ctl is not None and self.ctl.on)
            and re.search(r"\b2048\b", str(info.get("title", "")) + " " + desc + " " + self.notes)
            and (self.table.has("press_key") or (self.use_sequence and self.table.has("sequence")))
        ):
            board = read_tiles(frame)
            if board is not None:
                if board != self.tile_board:
                    self.tile_board, self.tile_attempts = board, 0
                if self.tile_attempts and el - self.tile_sent < 0.45 and not refused:
                    return Action("skip"), 0.0
                if self.tile_attempts < 2 and not refused:
                    key = tile_move(board)
                    if key:
                        self.tile_sent, self.tile_attempts = el, self.tile_attempts + 1
                        self.mode = "tile-search"
                        return self._send(parse_program("tap " + key), W, H, el, skey), 0.0

        if not self.manager.ready():
            self.mode = "no-model"
            ops = parse_program(self.game_unstick[self.unstick_i % len(self.game_unstick)])
            self.unstick_i += 1
            return self._send(ops, W, H, el, None), 1.0

        since = None if self.plan_t is None else el - self.plan_t
        need_plan = (
            since is None
            or since >= (CTL_PLAN_EVERY_S if self.ctl is not None and self.ctl.on else self._T("PLAN_EVERY_S"))
            or (self.frozen >= 3 and since >= self._T("PLAN_MIN_GAP_S"))
            or ((delta > BIG_CHANGE or (el - self.last_big_change_t <= 4.0 and self.frozen >= 2)) and since >= SCENE_PLAN_GAP_S)
            or (self._looping() and since >= self._T("PLAN_MIN_GAP_S"))
        )

        if self.pending_plan is not None:
            if len(self.pending_plan) == 3:
                fut, fut_epoch, asked_skey = self.pending_plan
            else:
                fut, fut_epoch = self.pending_plan
                asked_skey = None
            if fut.done():
                try:
                    advice = fut.result()
                except Exception as e:
                    print("coach error:", repr(e)[:200])
                    advice = ""
                self.pending_plan = None
                if (
                    fut_epoch == self.game_epoch
                    and advice
                    and self.plan_t is not None
                    and el - self.plan_t <= COACH_STALE_S
                ):
                    self._read_advice(
                        advice,
                        self.plan_t,
                        allow_actions=self.coach_reply_can_act,
                        asked_skey=asked_skey,
                        current_skey=skey,
                    )

        if self.turn_hold and not (self.ctl is not None and self.ctl.on):
            need_plan = (
                self.turn_ops is None
                and self.turn_until is not None
                and el >= self.turn_until
                and (self.turn_still >= 3 or el >= self.turn_until + TURN_SETTLE_MAX_S)
            )
        if need_plan and self.pending_plan is None and self.coach.available():
            self.coach_reply_can_act = True
            self.pending_plan = (self.coach.start(self._plan_request(info, el, refused)), self.game_epoch, skey)
            self.plan_t = el

        if self.ctl is not None and self.ctl.on:
            res = self._ctl_step(frame, el, delta, refused, W, H, skey)
            if res is not None:
                return res

        if self.turn_hold and not (self.ctl is not None and self.ctl.on):
            if el - self.turn_t > COACH_STALE_S + 15.0:
                self.turn_hold, self.turn_ops = False, None
            elif self.turn_ops:
                ops, self.turn_ops = self.turn_ops, None
                self.mode = "turn"
                self.turn_moves += 1
                act = self._send(ops, W, H, el, skey)
                self.turn_until = el + self.lat_est + self.last_prog_s + TURN_SETTLE_S
                return act, 0.0
            else:
                if self.turn_until is not None and el >= self.turn_until + 0.6:
                    self.turn_live = max(self.turn_live, active)
                    self.turn_live_frames = self.turn_live_frames + 1 if delta >= TURN_LIVE_EPS else 0
                    if self.turn_live_frames >= 3 or (active >= TURN_LIVE_EPS and self.idle_live_streak >= 2):
                        self.turn_live_prev = max(self.turn_live_prev, active)
                        self.turn_hold, self.turn_ops, self.turn_until = False, None, None
                        self.turn_live_frames = 0
                        self.plan_t = min(self.plan_t or el, el - self._T("PLAN_MIN_GAP_S"))
                        self.mode = "turn-abort"
                        return Action("skip"), 0.0
                self.mode = "turn-wait"
                return Action("skip"), 0.0

        if self.pending_act is not None:
            ops, self.pending_act = self.pending_act, None
            if delta <= BIG_CHANGE and not (self.ctl is not None and self.ctl.on):
                self.mode = "coach-act"
                return self._send(ops, W, H, el, skey), self._T("ACT_SECONDS")

        if (
            self.run_entry is not None
            and el + self.lat_est < self.commit_until - 0.05
            and delta <= BIG_CHANGE
            and not refused
        ):
            self.mode = "commit"
            return Action("skip"), 0.0

        self.frozen = self.frozen + 1 if self.win_active < FROZEN_EPS else 0
        self.win_active = 0.0

        if (
            self.frozen >= UNSTICK_AFTER
            and self.frozen % 2 == 0
            and (coach_reads_menu(self.notes) or (self.frozen >= LIVE_FREEZE_UNSTICK and self.frozen % 4 == 0))
        ):
            self.mode = "unstick"
            text = self.game_unstick[self.unstick_i % len(self.game_unstick)]
            self.unstick_i += 1
        else:
            self.mode = "act"
            img = self._view(frame)
            try:
                text = self.manager.generate(
                    SYSTEM_ACT,
                    [img],
                    self._act_prompt(info, el, refused, skey),
                    "",
                    self._T("ACT_MAX_TOKENS"),
                    "line",
                )
            except Exception as e:
                print("actor error:", repr(e)[:160])
                text = ""

        ops = parse_program(text)
        if self.mode == "act" and ops and self.frozen >= 2 and skey:
            dead_set = self.noop.get(skey, ())
            if fmt_program(ops) in dead_set:
                pool = self.game_unstick
                chosen = None
                for offset in range(len(pool)):
                    cand = pool[(self.unstick_i + offset) % len(pool)]
                    cand_ops = parse_program(cand)
                    if cand_ops and fmt_program(cand_ops) not in dead_set:
                        self.unstick_i += offset + 1
                        chosen = cand_ops
                        break
                if chosen is None:
                    chosen = parse_program(pool[self.unstick_i % len(pool)])
                    self.unstick_i += 1
                if chosen:
                    ops, self.mode = chosen, "noop-escape"
        if self.mode == "act" and not ops and self.frozen < 3:
            good = self._last_good()
            if good:
                ops, self.mode = good, "repeat"
        return self._send(ops, W, H, el, skey), self._T("ACT_SECONDS")

    def _send(self, ops, W: int, H: int, el: float, skey: str | None) -> Action:
        comp = Compiler(W, H, self.table, self.pointer, self.box)
        action = comp.compile(ops, self.use_sequence)
        self.last_prog_s = comp.committed_ms / 1000.0
        self.pointer = (comp.px, comp.py)
        self.last_tool = action.tool
        cmd = fmt_program(ops) or "skip"
        self.last_action = f"[{self.mode}] {cmd}"
        entry = {
            "t": el,
            "cmd": cmd,
            "change": None,
            "active": 0.0,
            "key": skey if ops else None,
            "ops": ops if self.mode in ("act", "repeat") and ops else None,
            "commit": (
                min(comp.committed_ms / 1000.0, 2.5 if action.tool == "drag" else COMMIT_MAX_S)
                if action.tool in ("sequence", "drag") and comp.committed_ms > 0
                else 0.0
            ),
        }
        self.log.append(entry)
        self.next_entry = entry
        return action

    def _finish(self, e: dict[str, Any] | None) -> None:
        if e is not None and e["key"] and e["change"] is not None and e["active"] < FROZEN_EPS:
            self.noop.setdefault(e["key"], set()).add(e["cmd"])

    def _last_good(self):
        for entry in reversed(list(self.log)[-5:]):
            if self.last_elapsed - entry["t"] > 1.5:
                break
            if entry["change"] is not None and entry["change"] >= BIG_CHANGE:
                break
            if entry["change"] is None:
                continue
            ops = entry["ops"] or []
            if len(ops) != 1 or entry["active"] < FROZEN_EPS:
                continue
            op = ops[0]
            movement = {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "w", "a", "s", "d"}
            if op["op"] == "tap" and op["key"] in movement and op["n"] == 1:
                return ops
            if (
                op["op"] == "hold"
                and op["keys"]
                and set(op["keys"]) <= movement
                and not op["buttons"]
                and op["xy"] is None
                and 0 < (op["ms"] or 0) <= 350
            ):
                return ops
        return None

    def _update_crop(self, frame: Image.Image, W: int, H: int) -> None:
        if not CROP or self.full:
            self.box = self.fbox = None
            return
        b = content_box(frame)
        if b is None:
            self.full_streak += 1
            if self.full_streak >= 3:
                self.full = True
            self.box = self.fbox = None
            return
        self.full_streak = 0
        u = self.union
        self.union = b if u is None else (min(u[0], b[0]), min(u[1], b[1]), max(u[2], b[2]), max(u[3], b[3]))
        fw, fh = frame.size
        x0, y0, x1, y1 = self.union
        x0, y0 = max(0.0, x0 - CROP_MARGIN * fw), max(0.0, y0 - CROP_MARGIN * fh)
        x1, y1 = min(float(fw), x1 + CROP_MARGIN * fw), min(float(fh), y1 + CROP_MARGIN * fh)
        if (
            x1 - x0 < CROP_MIN_SIDE * fw
            or y1 - y0 < CROP_MIN_SIDE * fh
            or (x1 - x0) * (y1 - y0) > (1 - CROP_MIN_CUT) * fw * fh
        ):
            self.box = self.fbox = None
            return
        self.fbox = tuple(int(round(v)) for v in (x0, y0, x1, y1))
        sx, sy = W / fw, H / fh
        self.box = (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))

    def _view(self, frame: Image.Image, debug_seen=None) -> Image.Image:
        im = frame.crop(self.fbox) if self.fbox else frame.copy()
        side = max(im.size)
        if side < UPSCALE_TO:
            k = min(3, -(-UPSCALE_TO // side))
            im = im.resize((im.size[0] * k, im.size[1] * k), Image.NEAREST)
        im.thumbnail((IMG_SIDE, IMG_SIDE))
        self.view_box = self.box
        if debug_seen:
            im = ctl_debug_overlay(im, debug_seen)
        return grid_overlay(im) if GRID_OVERLAY else im

    def _ctl_needs_debug(self) -> bool:
        c = self.ctl
        if c is None or not c.last_seen:
            return False
        if c.errors > 0 or c.still >= 4 or not c.on:
            return True
        return any(q[0] in ("find", "template") and not blobs for q, blobs in c.last_seen.items())

    def _looping(self) -> bool:
        if len(self.log) < 4:
            return False
        last = list(self.log)[-4:]
        same = len({e["cmd"] for e in last}) == 1
        changes = [e["change"] for e in last if e["change"] is not None]
        return same and bool(changes) and max(changes) < 0.02

    def _brief(self, info: dict[str, Any]) -> str:
        parts = []
        for key in ("title", "genre"):
            if info.get(key):
                parts.append(f"{key.capitalize()}: {info[key]}")
        parts.append(f"Brief: {info.get('description', '')}")
        parts.append(f"Controls: {info.get('controls', '')}")
        return "\n".join(parts)

    def _log_text(self, n: int) -> str:
        rows = []
        for e in list(self.log)[-n:]:
            ch = "not seen yet" if e["change"] is None else f"{100 * e['change']:.1f}%"
            rows.append(f"  t={e['t']:.0f}s: {e['cmd'][:90]} -> screen change while it ran: {ch}")
        return "\n".join(rows) if rows else "  (none yet)"

    def _warnings(self, refused: str, skey: str) -> str:
        w = []
        if refused:
            w.append(f"The game refused your previous input: {refused}")
        if self.frozen >= 3:
            w.append(
                f"The screen has not changed for {self.frozen} replies: your inputs are not working. "
                "Try something different (click a visible button, Enter, Space, other keys)."
            )
        if self._looping():
            w.append("You repeated the same input 4 times with almost no effect. Change it.")
        dead = sorted(self.noop.get(skey, ()))[:5]
        if dead:
            w.append("On this screen these inputs did nothing: " + " | ".join(d[:60] for d in dead))
        return "\n".join(w)

    def _time(self, info: dict[str, Any], el: float) -> str:
        rem = info.get("remaining_s")
        return f"Game time: {el:.0f} s played" + (f", {float(rem):.0f} s left." if rem is not None else ".")

    def _act_prompt(self, info: dict[str, Any], el: float, refused: str, skey: str) -> str:
        text = [self._brief(info), self._time(info, el)]
        if self.notes:
            text.append("NOTES from your coach:\n" + self.notes)
        text.append("Recent inputs (oldest first):\n" + self._log_text(4))
        w = self._warnings(refused, skey)
        if w:
            text.append("WARNING: " + w)
        text.append("The screenshot is NOW. Your commands:")
        return "\n".join(text)

    def _plan_request(self, info: dict[str, Any], el: float, refused: str):
        self.ctl_plan_view = self.ctl_vnow
        imgs = self._plan_images(el)
        if self.convo.turns:
            imgs = imgs[-2:]
        text = ([] if self.convo.turns else [self._brief(info)]) + [self._time(info, el)]
        if self.convo.turns:
            pass
        elif self.journal:
            text.append(self._journal_text(el))
        elif self.notes:
            text.append("Your previous notes:\n" + self.notes)
        if self.scores:
            text.append("Score readings so far: " + ", ".join(f"{t:.0f}s: {s}" for t, s in self.scores))
        text.append("Recent inputs (oldest first):\n" + self._log_text(8))
        w = self._warnings(refused, screen_key(self.prev_small))
        if w:
            text.append("WARNING: " + w)
        if self.turn_hold:
            t = (
                f"MODE turns: only your ACT lines play ({self.turn_moves} moves so far); nothing else touched "
                "the game since your last reply."
            )
            if self.turn_live_prev >= TURN_LIVE_EPS:
                t += (
                    f" But with no input the screen kept changing by itself (up to "
                    f"{100 * self.turn_live_prev:.1f}% a step): if things move on their own, the game is live."
                )
            text.append(t)
        text.append(self._ctl_brief(el))
        bb = self.big_before
        if bb is not None and (self.plan_t is None or bb[2] > self.plan_t):
            if all(abs(t - bb[0]) > 0.5 for t, _ in imgs):
                try:
                    imgs = [(bb[0], self._view(Image.open(io.BytesIO(bb[1])).convert("RGB")))] + imgs
                    text.append(
                        f"The screen changed completely at t={bb[2]:.0f}s (a game over, a new level or a "
                        f"menu?). The FIRST image is the screen just before that, at t={bb[0]:.0f}s: "
                        "check it for what happened - what ended the run, or what was completed."
                    )
                except Exception as e:
                    print("death frame error:", repr(e)[:120])
            self.big_before = None
        ages = ", ".join(f"{el - t:.0f} s ago" for t, _ in imgs[:-1])
        diff = self._diff_image(imgs[-2][1], imgs[-1][1]) if len(imgs) >= 2 else None
        if diff is not None:
            text.append(
                f"Screenshots: {ages + ', ' if ages else ''}and NOW, then a CHANGES image: the pixels "
                "that changed from the screenshot before NOW to NOW in their own colours, everything "
                "unchanged dark grey."
            )
            imgs = imgs + [(el, diff)]
        else:
            text.append(
                f"Screenshots: {ages + ', ' if ages else ''}and NOW (last)."
                + (" Nothing changed between the last two." if len(imgs) >= 2 else "")
            )
        self._convo_trim(info, el)
        return (
            SYSTEM_PLAN,
            [im for _, im in imgs],
            "\n".join(text),
            "SCREEN:",
            self._T("PLAN_MAX_TOKENS"),
            "plan",
            None,
            self.convo,
        )

    def _turn_advice(self, fields: dict[str, str]) -> None:
        mode = re.sub(r"[^a-z]", " ", fields.get("MODE", "").lower()).split()
        ops = parse_program("ACT: " + fields["ACT"]) if fields.get("ACT") else []
        busy = self.ctl is not None and self.ctl.on
        self.turn_live_prev, self.turn_live = self.turn_live, 0.0
        self.turn_live_frames = 0
        mouse = any(
            o.get("op") in ("click", "clicks", "drag") or (o.get("op") == "hold" and o.get("buttons")) for o in ops
        )
        kb_tap = all(o.get("op") in ("tap", "wait") for o in ops)
        ctx = ((self.desc or "") + " " + self.notes).lower()
        turn_cue = bool(
            re.search(r"\b(turn[- ]?based|roguelike|sokoban|turn[- ]?grid|steps?\s*left|moves?\s*left|\d+\s+moves)\b", ctx)
        )
        rush_or_action = bool(
            re.search(
                r"\b(2048|merge|combine|slide\s*tiles|runner|platform|shoot|dodge|rac(?:e|ing)|catch|arcade|rhythm|collect|avoid|survive|real[- ]?time|timer)\b",
                ctx,
            )
        )
        world_calm = (
            self.idle_live_streak == 0
            and self.turn_live_prev < TURN_LIVE_EPS
            and self.idle_samples >= KB_TURN_MIN_IDLE
        )
        allow_kb_turn = kb_tap and turn_cue and not rush_or_action and world_calm
        if mode and mode[0].startswith("turn") and ops and (mouse or allow_kb_turn) and not busy:
            self.turn_hold, self.turn_ops, self.turn_until = True, ops, None
            self.turn_t = self.last_elapsed
        else:
            self.turn_hold, self.turn_ops, self.turn_until = False, None, None

    def _queue_menu_act(
        self,
        fields: dict[str, str],
        el: float,
        *,
        asked_skey: str | None = None,
        current_skey: str | None = None,
    ) -> None:
        """Live mode: play coach ACT once for menus (up to 30s if screen unchanged) or stuck states."""
        self.pending_act = None
        if self.turn_hold or (self.ctl is not None and self.ctl.on):
            return
        age = self.last_elapsed - el
        has_screens = asked_skey is not None and current_skey is not None
        same_screen = has_screens and asked_skey == current_skey
        is_menu = coach_reads_menu(self.notes)
        is_stuck = self.frozen >= 3 or self._looping()
        if is_menu:
            if has_screens and not same_screen and age > 4.0:
                return
            max_age = MENU_ACT_SAME_SCREEN_MAX_AGE_S if same_screen else MENU_ACT_MAX_AGE_S
            if age > max_age:
                return
            allowed_ops = {"click", "clicks", "tap", "wait"}
        elif is_stuck and same_screen and age <= MENU_ACT_SAME_SCREEN_MAX_AGE_S:
            allowed_ops = {"click", "clicks", "drag", "tap", "type", "clear", "wait"}
        else:
            return
        ops = parse_program("ACT: " + fields["ACT"]) if fields.get("ACT") else []
        if ops and len(ops) <= 4 and all(o.get("op") in allowed_ops for o in ops):
            self.pending_act = ops

    def _convo_trim(self, info: dict[str, Any], el: float) -> None:
        c = self.convo
        if c.tokens < CONVO_TRIM_AT or len(c.messages) < 2 * (CONVO_KEEP_PAIRS + 1):
            return
        kept = [json.loads(json.dumps(m)) for m in c.messages[-2 * CONVO_KEEP_PAIRS :]]
        for m in kept[:-2]:
            if m["role"] == "user" and isinstance(m["content"], list):
                m["content"] = [p for p in m["content"] if p.get("type") == "text"]
        head = (
            self._brief(info)
            + "\n"
            + self._journal_text(el)
            + "\n(The earlier turns of this game were dropped to save memory; the replies listed above are yours from them.)\n\n"
        )
        first = kept[0]
        if isinstance(first["content"], list):
            for p in first["content"]:
                if p.get("type") == "text":
                    p["text"] = head + p["text"]
                    break
        else:
            first["content"] = head + str(first["content"])
        c.messages, c.tokens = kept, 0
        c.trims += 1
        COACH_STATS["trims"] += 1

    def _diff_image(self, prev: Image.Image, cur: Image.Image) -> Image.Image | None:
        try:
            a = np.asarray(prev.convert("RGB"), dtype=np.int16)
            b = np.asarray(cur.convert("RGB"), dtype=np.int16)
            if a.shape != b.shape:
                return None
            mask = np.abs(a - b).max(axis=2) > DIFF_EPS
            if mask.mean() < DIFF_MIN_SHARE:
                return None
            out = (b.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.18 + 12).astype(np.uint8)
            out[mask] = b[mask].astype(np.uint8)
            return Image.fromarray(out)
        except Exception as e:
            print("diff image error:", repr(e)[:120])
            return None

    def _journal_text(self, el: float) -> str:
        rows = []
        for t, f in self.journal:
            parts = [f"{k}: {f[k]}" for k in ("SCREEN", "SCORE", "LEARNED", "PLAN", "MODE", "ACT") if f.get(k)]
            rows.append(f"[{max(0.0, el - t):.0f} s ago] " + " | ".join(parts))
        while len(rows) > 1 and sum(len(r) + 1 for r in rows) > JOURNAL_MAX_CHARS:
            rows.pop(0)
        return (
            "Your replies so far in this game (oldest first; this is your memory of the game: build on "
            "what you established, and change it where the screenshots now contradict it):\n" + "\n".join(rows)
        )

    def _read_advice(
        self,
        out: str,
        el: float,
        *,
        allow_actions: bool = True,
        asked_skey: str | None = None,
        current_skey: str | None = None,
    ) -> None:
        fields: dict[str, str] = {}
        for line in out.splitlines():
            m = _ADVICE_RE.match(line)
            if m:
                fields[m.group(1).upper()] = m.group(2).strip().strip("*").strip()
        notes = [f"{k}: {fields[k][:JOURNAL_NOTE_MAX]}" for k in ("SCREEN", "LEARNED", "PLAN") if fields.get(k)]
        kept = {
            k: fields[k][:JOURNAL_FIELD_MAX]
            for k in ("SCREEN", "SCORE", "LEARNED", "PLAN", "MODE", "ACT")
            if fields.get(k)
        }
        if kept:
            self.journal.append((el, kept))
            del self.journal[:-JOURNAL_N]
        if notes:
            self.notes = "\n".join(notes)
        if allow_actions:
            self._ctl_advice(out)
            self._turn_advice(fields)
            self._queue_menu_act(fields, el, asked_skey=asked_skey, current_skey=current_skey)
        sc = fields.get("SCORE", "").strip()
        if sc and sc != "?":
            self.scores.append((el, sc[:24]))

    def _ctl_step(self, frame: Image.Image, el: float, delta: float, refused: str, W: int, H: int, skey: str):
        c = self.ctl
        assert c is not None
        why = (
            "scene change"
            if delta > BIG_CHANGE
            else "input refused: " + refused[:60]
            if refused
            else "not renewed by the coach"
            if el - c.renewed > CTL_MAX_S
            else ""
        )
        if not why:
            self.ctl_prev, self.ctl_cur = self.ctl_cur, (
                self.ctl_vnow if self.ctl_vnow is not None else ctl_view(frame, self.fbox)
            )
            c.still = c.still + 1 if ctl_still(self.ctl_cur, self.ctl_prev) else 0
            self.frozen, self.win_active = c.still, 0.0
            if c.still >= CTL_STILL:
                why = "frozen screen"
        if not why:
            text, fail = c.call(self.ctl_cur, self.ctl_prev, el, self.ctl_track)
            self.mode = "ctl"
            if fail:
                if c.errors < CTL_MAX_ERR:
                    self.last_action = "[ctl] error: " + fail[:100]
                    return Action("skip"), 0.0
                why = "error: " + fail
            elif text.upper().startswith("DONE"):
                why = "it returned DONE"
            elif not text and el - max(c.t0, c.last_t) > 5.0:
                why = "no command for five seconds"
            elif not text or (
                text == c.last
                and el - c.last_t < CTL_RESEND_S
                and text.lower().startswith(("hold ", "keys ", "move "))
                and len(parse_program(text)) == 1
                and not parse_program(text)[0].get("ms")
            ):
                self.last_action = "[ctl] (keep) " + c.last
                return Action("skip"), 0.0
            else:
                ops = parse_program(text)
                if ops:
                    if text == c.last and self.run_entry and el + 0.20 < self.commit_until - 0.05:
                        self.last_action = "[ctl] (commit) " + c.last
                        return Action("skip"), 0.0
                    c.last, c.last_t = text, el
                    return self._send(ops, W, H, el, skey), 0.0
                c.errors += 1
                c.err = "unreadable command " + repr(text[:60])
                if c.errors < CTL_MAX_ERR:
                    self.last_action = "[ctl] " + c.err
                    return Action("skip"), 0.0
                why = "error: " + c.err
        self._ctl_stop(why, el, drop=why.startswith("error"))
        return None

    def _ctl_stop(self, why: str, el: float, drop: bool = False) -> None:
        c = self.ctl
        if c is None:
            return
        if c.on:
            self.ctl_events.append(f"stop {el:.1f}s after {c.n} calls: {why}")
        c.on, c.stopped, c.stop_t = False, why, el
        self.ctl_cur = self.ctl_prev = None
        if drop:
            self.ctl_note = f"your last controller was dropped: {why}"
            self.ctl = None

    def _ctl_advice(self, out: str) -> None:
        m = re.search(r"(?im)^[ \t*#]*CODE[ \t*]*:", out)
        if not m:
            return
        rest = out[m.end() :]
        head = rest.strip().lower()
        el = self.last_elapsed
        if "def control" not in rest:
            if head.startswith("keep") and self.ctl is not None:
                if not self.ctl.on:
                    self.ctl_events.append(f"resume {el:.1f}s")
                    self.ctl.still = 0
                self.ctl.on, self.ctl.renewed, self.ctl.errors = True, el, 0
            elif head.startswith(("none", "no", "stop", "n/a", "-")) and self.ctl is not None:
                self._ctl_stop("the coach said none", el)
                self.ctl = None
            return
        code = ctl_source(rest)
        fn, err = ctl_compile(code)
        if fn is not None and (self.ctl is None or self.ctl.src != code):
            t_err = ctl_trial(fn, code, list(self.ctl_samples), self.ctl_track)
            if t_err:
                fn, err = None, t_err
        if fn is None:
            self.ctl_note = f"your last controller was rejected: {err}"
            self.ctl_events.append(f"reject {el:.1f}s: {err}\n{code[:1500]}")
            return
        if self.ctl is not None and self.ctl.src == code:
            if not self.ctl.on:
                self.ctl_events.append(f"resume {el:.1f}s (same code)")
                self.ctl.still = 0
            self.ctl.on, self.ctl.renewed, self.ctl.errors = True, el, 0
            return
        self.ctl = Controller(fn, code, el)
        if self.ctl_plan_view is not None:
            self.ctl.mem["_plan_view"] = self.ctl_plan_view
        self.ctl_note = ""
        self.ctl_cur = self.ctl_prev = None
        self.ctl_events.append(f"start {el:.1f}s:\n{code}")

    def _ctl_brief(self, el: float) -> str:
        parts = []
        try:
            tr = self.ctl_track
            if tr.view is not None:
                cur, prev = tr.view, tr.prev
            else:
                tr = None
                fr = list(self.frames)
                cur = ctl_view(Image.open(io.BytesIO(fr[-1][1])).convert("RGB"), self.fbox)
                prev = ctl_view(Image.open(io.BytesIO(fr[-2][1])).convert("RGB"), self.fbox) if len(fr) >= 2 else None
            parts.append(
                "COLOURS now (approximate rgb, share of the game area, largest blobs as x,y wxh on the "
                "0-999 grid; static = unchanged for 5 s):\n" + ctl_palette(cur, prev, tracker=tr)
            )
        except Exception as e:
            print("ctl palette error:", repr(e)[:160])
        if self.ctl is not None:
            dbg_hdr = (
                " (debug boxes drawn on NOW: ME=green, F1..=cyan/yellow, T=orange, P/M=red)"
                if self._ctl_needs_debug()
                else ""
            )
            parts.append("CONTROLLER" + dbg_hdr + ": " + self.ctl.status(el) + "\n" + self.ctl.src)
        else:
            parts.append("CONTROLLER: none" + (f" ({self.ctl_note})" if self.ctl_note else ""))
        return "\n".join(parts)

    def _plan_images(self, el: float) -> list[tuple[float, Image.Image]]:
        frames = list(self.frames)
        now = frames[-1]
        chosen = []
        for age in (8.0, 3.0):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != c[0] for c in chosen):
                chosen.append(older[-1])
        seq = chosen + [now]
        seen = self.ctl.last_seen if self._ctl_needs_debug() else None
        return [
            (
                t,
                self._view(
                    Image.open(io.BytesIO(j)).convert("RGB"),
                    debug_seen=(seen if idx == len(seq) - 1 else None),
                ),
            )
            for idx, (t, j) in enumerate(seq)
        ]
