"""Compact command language parser and GGA Action compiler.

Exact modular extraction from Cell 13 of gga-sglang-cache-builder.ipynb (v21),
including 0..9 digit hotkeys, 2-letter chord repair, and V34_DRAG_FIX.
"""
from __future__ import annotations

import dataclasses
import math as _math
import re
from typing import Any

from gga.protocol import Action

try:
    from gga.protocol import NAMED_KEYS as _NAMED_KEYS
    NAMED_KEYS = {str(k) for k in _NAMED_KEYS}
except Exception:
    NAMED_KEYS = set()
NAMED_LOWER = {k.lower(): k for k in NAMED_KEYS}

TRAIL_HOLD_MS = 1600
MAX_PROGRAM_MS = 5000
V34_DRAG_FIX = True
OURS_STATS: dict[str, int] = {"dsl_repair": 0}

_ALIAS = {
    "space": "Space",
    "spacebar": "Space",
    "enter": "Enter",
    "return": "Enter",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "shift": "Shift",
    "shiftleft": "Shift",
    "lshift": "Shift",
    "ctrl": "Control",
    "control": "Control",
    "controlleft": "Control",
    "alt": "Alt",
    "backspace": "Backspace",
    "delete": "Delete",
    "del": "Delete",
    "up": "ArrowUp",
    "arrowup": "ArrowUp",
    "uparrow": "ArrowUp",
    "down": "ArrowDown",
    "arrowdown": "ArrowDown",
    "downarrow": "ArrowDown",
    "left": "ArrowLeft",
    "arrowleft": "ArrowLeft",
    "leftarrow": "ArrowLeft",
    "right": "ArrowRight",
    "arrowright": "ArrowRight",
    "rightarrow": "ArrowRight",
    "pageup": "PageUp",
    "pagedown": "PageDown",
    "home": "Home",
    "end": "End",
    "insert": "Insert",
    "\u2191": "ArrowUp",
    "\u2193": "ArrowDown",
    "\u2190": "ArrowLeft",
    "\u2192": "ArrowRight",
}
_LMB = {"mouse", "lmb", "mouseleft", "leftmouse", "leftclick", "mouse1", "leftbutton", "lclick"}
_RMB = {"rmb", "mouseright", "rightmouse", "rightclick", "mouse2", "rightbutton"}
_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
_VERBS = {
    "click",
    "lclick",
    "rclick",
    "rightclick",
    "dblclick",
    "doubleclick",
    "clicks",
    "move",
    "hover",
    "aim",
    "drag",
    "swipe",
    "scroll",
    "wheel",
    "tap",
    "press",
    "key",
    "hold",
    "keys",
    "wait",
    "sleep",
    "idle",
    "clear",
    "type",
    "skip",
    "noop",
}


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def norm_key(tok: str) -> str | None:
    t = tok.strip().strip("\"'`.,:[]{}()")
    if not t:
        return None
    low = t.lower()
    if low in _ALIAS:
        k: str | None = _ALIAS[low]
    elif len(t) == 1:
        k = low if t.isalpha() else t
    elif low in NAMED_LOWER:
        k = NAMED_LOWER[low]
    elif re.fullmatch(r"f\d{1,2}", low):
        k = low.upper()
    elif re.fullmatch(r"key[a-z]", low):
        k = low[3]
    elif re.fullmatch(r"digit\d", low):
        k = low[5]
    else:
        return None
    if NAMED_KEYS and k and len(k) > 1 and k not in NAMED_KEYS:
        return NAMED_LOWER.get(k.lower())
    return k


def _key_tokens(w: str) -> list[str]:
    """Split key word or 2-letter single-key chord ('as' -> a+s, 'wd' -> w+d)."""
    out: list[str] = []
    repaired = False
    for k in w.split("+"):
        nk = norm_key(k)
        if nk:
            out.append(nk)
        elif len(k) == 2 and all(norm_key(ch) for ch in k):
            out.extend(nk2 for ch in k if (nk2 := norm_key(ch)))
            repaired = True
    if repaired:
        OURS_STATS["dsl_repair"] = OURS_STATS.get("dsl_repair", 0) + 1
    return out


def _pick_line(text: str) -> str:
    text = text.replace("`", " ").replace("*", " ")
    m = re.search(r"ACT\s*:\s*([^\n]*)", text)
    if m and m.group(1).strip():
        return m.group(1)
    for line in text.splitlines():
        words = line.replace(";", " ").split()
        if words and words[0].lower().rstrip(":") in _VERBS:
            return line
    return text.splitlines()[0] if text.strip() else ""


def parse_program(text: str) -> list[dict[str, Any]]:
    ops: list[dict[str, Any]] = []
    for part in re.split(r"[;|]", _pick_line(text)):
        toks = re.sub(r"[,()=]", " ", part).split()
        if not toks:
            continue
        verb = toks[0].lower().rstrip(":")
        args = toks[1:]
        numeric_key = verb in ("tap", "press", "key", "hold", "keys") and args and re.fullmatch(r"[0-9]", args[0])
        numeric_args = args[1:] if numeric_key else args
        nums = [float(a) for a in numeric_args if _NUM.match(a)]
        words = ([args[0]] if numeric_key else []) + [a for a in numeric_args if not _NUM.match(a)]
        xy = lambda i=0: (int(clamp(int(nums[i]), 0, 999)), int(clamp(int(nums[i + 1]), 0, 999)))
        try:
            if verb in ("click", "lclick") and len(nums) >= 2:
                ops.append({"op": "click", "xy": xy(), "b": "left"})
            elif verb in ("rclick", "rightclick") and len(nums) >= 2:
                ops.append({"op": "click", "xy": xy(), "b": "right"})
            elif verb in ("dblclick", "doubleclick") and len(nums) >= 2:
                ops.append({"op": "clicks", "xy": xy(), "n": 2})
            elif verb == "clicks" and len(nums) >= 2:
                n = int(nums[2]) if len(nums) >= 3 else 10
                ops.append({"op": "clicks", "xy": xy(), "n": int(clamp(n, 1, 40))})
            elif verb in ("move", "hover", "aim") and len(nums) >= 2:
                ms = int(nums[2]) if len(nums) >= 3 else 0
                ops.append({"op": "move", "xy": xy(), "ms": int(clamp(ms, 0, 3000))})
            elif verb in ("drag", "swipe") and len(nums) >= 4:
                ops.append({"op": "drag", "xy": xy(0), "xy2": xy(2)})
            elif verb in ("scroll", "wheel") and len(nums) >= 3:
                dy = int(clamp(int(nums[2]), -2000, 2000))
                if dy != 0:
                    ops.append({"op": "scroll", "xy": xy(0), "dy": dy})
            elif verb in ("tap", "press", "key") and words:
                keys = [k for w in words for k in _key_tokens(w)]
                n = int(clamp(int(nums[0]), 1, 20)) if nums else 1
                if len(keys) == 1:
                    ops.append({"op": "tap", "key": keys[0], "n": n})
                elif keys:
                    ops.append({"op": "hold", "keys": keys, "buttons": [], "xy": None, "ms": 120})
            elif verb in ("hold", "keys") or (verb not in _VERBS and norm_key(toks[0]) and len(toks[0]) > 1):
                if verb not in ("hold", "keys"):
                    words = [toks[0]] + words
                keys, buttons = [], []
                for w in words:
                    for k in w.split("+"):
                        lk = k.lower().strip()
                        if lk in _LMB:
                            buttons.append("left")
                        elif lk in _RMB:
                            buttons.append("right")
                        else:
                            for nk in _key_tokens(k):
                                if nk and nk not in keys:
                                    keys.append(nk)
                pos, ms = None, None
                if len(nums) >= 3:
                    pos, ms = xy(), int(nums[2])
                elif len(nums) == 2:
                    pos = xy()
                elif len(nums) == 1:
                    ms = int(nums[0])
                if keys or buttons:
                    ops.append(
                        {
                            "op": "hold",
                            "keys": keys,
                            "buttons": sorted(set(buttons)),
                            "xy": pos,
                            "ms": None if ms is None else int(clamp(ms, 0, 3000)),
                        }
                    )
            elif verb in ("wait", "sleep", "idle"):
                ops.append({"op": "wait", "ms": int(clamp(int(nums[0]) if nums else 300, 0, 3000))})
            elif verb == "clear":
                ops.append({"op": "clear"})
            elif verb == "type":
                txt = part.split(None, 1)[1].strip().strip("\"'") if len(part.split(None, 1)) > 1 else ""
                if txt:
                    ops.append({"op": "type", "text": txt[:30]})
            elif verb in ("skip", "noop"):
                ops.append({"op": "wait", "ms": 300})
        except (ValueError, IndexError):
            continue
        if len(ops) >= 12:
            break
    return ops


def fmt_program(ops: list[dict[str, Any]]) -> str:
    out: list[str] = []
    for o in ops:
        k = o["op"]
        if k == "click":
            out.append(f"{'click' if o['b'] == 'left' else 'rclick'} {o['xy'][0]} {o['xy'][1]}")
        elif k == "clicks":
            out.append(f"clicks {o['xy'][0]} {o['xy'][1]} {o['n']}")
        elif k == "move":
            out.append(f"move {o['xy'][0]} {o['xy'][1]}" + (f" {o['ms']}" if o["ms"] else ""))
        elif k == "drag":
            out.append(f"drag {o['xy'][0]} {o['xy'][1]} {o['xy2'][0]} {o['xy2'][1]}")
        elif k == "scroll":
            out.append(f"scroll {o['xy'][0]} {o['xy'][1]} {o['dy']}")
        elif k == "clear":
            out.append("clear")
        elif k == "tap":
            out.append(f"tap {o['key']}" + (f" {o['n']}" if o["n"] > 1 else ""))
        elif k == "hold":
            ks = "+".join(o["keys"] + (["Mouse"] if "left" in o["buttons"] else []))
            s = f"hold {ks}"
            if o["xy"]:
                s += f" {o['xy'][0]} {o['xy'][1]}"
            if o["ms"] is not None:
                s += f" {o['ms']}"
            out.append(s)
        elif k == "wait":
            out.append(f"wait {o['ms']}")
        elif k == "type":
            out.append(f"type {o['text']}")
    return "; ".join(out)


def _as_dict(t: Any) -> dict[str, Any]:
    if isinstance(t, dict):
        return t
    if hasattr(t, "model_dump"):
        return t.model_dump()
    if dataclasses.is_dataclass(t):
        return dataclasses.asdict(t)
    return dict(getattr(t, "__dict__", {}))


def refusal_text(last: Any) -> str:
    """Error text if the previous reply was refused, else ''."""
    if last is None:
        return ""
    d = last if isinstance(last, dict) else _as_dict(last)
    if not d:
        s = str(last)
        return s[:160] if re.search(r"refus|invalid|error", s, re.I) else ""
    ok = d.get("ok", True)
    err = d.get("error") or d.get("reason") or ""
    if ok is False or err:
        return str(err or "refused")[:160]
    return ""


class ToolTable:
    def __init__(self, tools: Any) -> None:
        self.schemas: dict[str, dict[str, Any]] = {}
        for t in tools or []:
            d = _as_dict(t)
            name = d.get("name") or getattr(t, "name", None)
            schema = d.get("parameters") or d.get("input_schema") or d.get("schema") or d.get("params") or {}
            if name:
                self.schemas[str(name)] = schema if isinstance(schema, dict) else {}
        self.has = lambda n: (not self.schemas) or n in self.schemas
        seq = self.schemas.get("sequence", {})
        steps = (seq.get("properties") or {}).get("steps") or {}
        items = steps.get("items") or {}
        self.step_fields = set((items.get("properties") or {}).keys())
        self.max_steps = int(steps.get("maxItems") or 200)
        dur = (items.get("properties") or {}).get("duration_ms") or {}
        self.max_dur = int(dur.get("maximum") or 10000)

    def props(self, name: str) -> set[str]:
        return set(((self.schemas.get(name) or {}).get("properties") or {}).keys())


class Compiler:
    def __init__(self, W: int, H: int, table: ToolTable, pointer: tuple[int, int] | None, box=None) -> None:
        self.W, self.H, self.t = W, H, table
        self.box = box or (0, 0, W, H)
        px, py = pointer if pointer else (W // 2, H // 2)
        self.px = int(clamp(px, 0, max(0, W - 1)))
        self.py = int(clamp(py, 0, max(0, H - 1)))
        self.committed_ms = 0

    def pix(self, xy: tuple[int, int]) -> tuple[int, int]:
        x0, y0, x1, y1 = self.box
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        rx = int(round(x0 + xy[0] * (bw - 1) / 999))
        ry = int(round(y0 + xy[1] * (bh - 1) / 999))
        return (int(clamp(rx, 0, max(0, self.W - 1))), int(clamp(ry, 0, max(0, self.H - 1))))

    def single(self, o: dict[str, Any]) -> Action | None:
        t = self.t
        if o["op"] == "click" and t.has("click"):
            x, y = self.pix(o["xy"])
            p: dict[str, Any] = {"x": x, "y": y}
            if o["b"] != "left":
                if "button" not in t.props("click"):
                    return None
                p["button"] = o["b"]
            self.px, self.py = x, y
            return Action("click", p)
        if o["op"] == "tap" and o["n"] == 1 and t.has("press_key"):
            return Action("press_key", {"key": o["key"]})
        if o["op"] == "move" and not o["ms"] and t.has("move"):
            x, y = self.pix(o["xy"])
            self.px, self.py = x, y
            return Action("move", {"x": x, "y": y})
        if o["op"] == "drag" and t.has("drag"):
            props = t.props("drag")
            (x1, y1), (x2, y2) = self.pix(o["xy"]), self.pix(o["xy2"])
            if V34_DRAG_FIX and (not props or {"x", "y", "x2", "y2"} <= props):
                self.px, self.py = x2, y2
                dist_px = _math.hypot(x2 - x1, y2 - y1)
                self.committed_ms = min(2500, int(dist_px / 20.0 * 55 + 150))
                return Action("drag", {"x": x1, "y": y1, "x2": x2, "y2": y2})
            if {"x1", "y1", "x2", "y2"} <= props:
                self.px, self.py = x2, y2
                return Action("drag", {"x1": x1, "y1": y1, "x2": x2, "y2": y2})
        if o["op"] == "scroll" and t.has("scroll"):
            if V34_DRAG_FIX and int(o["dy"]) == 0:
                return None
            props = t.props("scroll")
            req = set((t.schemas.get("scroll") or {}).get("required") or ())
            x, y = self.pix(o["xy"])
            p = {}
            if not props or "x" in props:
                p["x"], p["y"] = x, y
            if "dy" in props:
                p["dy"] = int(o["dy"])
            elif not props or "delta_y" in props:
                p["delta_y"] = int(o["dy"])
            if "delta_x" in req:
                p["delta_x"] = 0
            elif "dx" in req:
                p["dx"] = 0
            if p:
                self.px, self.py = x, y
                return Action("scroll", p)
        return None

    def sequence(self, ops: list[dict[str, Any]]) -> Action:
        steps: list[dict[str, Any]] = []
        total, open_ms = 0, 0
        cap = max(4, self.t.max_steps) - 1

        def add(keys: list[str], buttons: list[str], ms: int, pos: tuple[int, int] | None = None) -> None:
            nonlocal total
            if len(steps) >= cap:
                return
            if pos is not None:
                self.px, self.py = pos
            ms = int(clamp(ms, 0, self.t.max_dur))
            steps.append({"keys": list(keys), "buttons": list(buttons), "x": self.px, "y": self.py, "duration_ms": ms})
            total += ms

        for i, o in enumerate(ops):
            if total >= MAX_PROGRAM_MS or len(steps) >= cap:
                break
            last = i == len(ops) - 1
            k = o["op"]
            if k == "click":
                add([], [], 50, self.pix(o["xy"]))
                add([], [o["b"]], 90)
                add([], [], 50)
            elif k == "clicks":
                add([], [], 50, self.pix(o["xy"]))
                for _ in range(o["n"]):
                    add([], ["left"], 45)
                    add([], [], 45)
            elif k == "move":
                add([], [], max(40, o["ms"]), self.pix(o["xy"]))
            elif k == "drag":
                (x1, y1), (x2, y2) = self.pix(o["xy"]), self.pix(o["xy2"])
                nseg = int(clamp(_math.hypot(x2 - x1, y2 - y1) / 35.0, 6, 16)) if V34_DRAG_FIX else 6
                add([], [], 30, (x1, y1))
                add([], ["left"], 60, (x1, y1))
                for j in range(1, nseg + 1):
                    add([], ["left"], 30, (x1 + (x2 - x1) * j // nseg, y1 + (y2 - y1) * j // nseg))
                add([], ["left"], 60, (x2, y2))
                add([], [], 30)
            elif k == "tap":
                for _ in range(o["n"]):
                    add([o["key"]], [], 70)
                    add([], [], 40)
            elif k == "hold":
                ms = o["ms"] if o["ms"] is not None else (TRAIL_HOLD_MS if last else 300)
                if last and o["ms"] is None:
                    open_ms = ms
                add(o["keys"], o["buttons"], ms, self.pix(o["xy"]) if o["xy"] else None)
            elif k == "wait":
                add([], [], o["ms"])
            elif k == "scroll":
                add([], [], 30, self.pix(o["xy"]))
                skey = "PageDown" if o["dy"] >= 0 else "PageUp"
                if not NAMED_KEYS or skey in NAMED_KEYS:
                    add([skey], [], 60)
                    add([], [], 30)
            elif k == "clear":
                ctrl = "Control" if (not NAMED_KEYS or "Control" in NAMED_KEYS) else None
                bs = "Backspace" if (not NAMED_KEYS or "Backspace" in NAMED_KEYS) else None
                if ctrl and bs:
                    add([ctrl, "a"], [], 45)
                    add([], [], 20)
                    add([bs], [], 45)
                    add([], [], 20)
                if bs:
                    for _ in range(8):
                        add([bs], [], 25)
                        add([], [], 15)
            elif k == "type":
                for ch in o["text"]:
                    key = "Space" if ch == " " else (ch.lower() if ch.isalpha() else ch)
                    add([key], [], 50)
                    add([], [], 30)
        steps.append({"keys": [], "buttons": [], "x": self.px, "y": self.py, "duration_ms": 0})
        self.committed_ms = max(0, total - open_ms)
        if self.t.step_fields:
            steps = [{k: v for k, v in s.items() if k in self.t.step_fields} for s in steps]
        return Action("sequence", {"steps": steps})

    def fallback(self, o: dict[str, Any]) -> Action:
        a = self.single(o)
        if a is not None:
            return a
        t = self.t
        if o["op"] in ("click", "clicks") and t.has("click"):
            x, y = self.pix(o["xy"])
            self.px, self.py = x, y
            return Action("click", {"x": x, "y": y})
        if o["op"] == "tap" and t.has("press_key"):
            return Action("press_key", {"key": o["key"]})
        if o["op"] == "hold" and o["keys"]:
            props = t.props("hold_keys")
            if "hold_keys" in t.schemas and "keys" in props:
                p: dict[str, Any] = {"keys": o["keys"]}
                for name in ("duration_ms", "ms", "duration"):
                    if name in props:
                        p[name] = o["ms"] if o["ms"] is not None else TRAIL_HOLD_MS
                return Action("hold_keys", p)
            if t.has("press_key"):
                return Action("press_key", {"key": o["keys"][0]})
        if o["op"] == "hold" and o["xy"] and t.has("click"):
            x, y = self.pix(o["xy"])
            return Action("click", {"x": x, "y": y})
        return Action("skip")

    def compile(self, ops: list[dict[str, Any]], use_sequence: bool) -> Action:
        if not ops:
            return Action("skip")
        if len(ops) == 1 or any(o["op"] == "scroll" for o in ops):
            target_op = next((o for o in ops if o["op"] == "scroll"), ops[0])
            a = self.single(target_op)
            if a is not None:
                return a
        if use_sequence and self.t.has("sequence"):
            return self.sequence(ops)
        return self.fallback(ops[0])
