"""Generic action library and input state for the O1 start-step wrapper.

Extracted from Cell 16 (o1_actions.py) of gga-sglang-cache-builder.ipynb (v21).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from gga.protocol import Action, normalize_key, valid_key
from src.perception.scene import COLOURS, PLAYER_HOLE, direction_keys

MAX_OPTIONS = 16
REGIONS = {
    "top-left": (1 / 6, 1 / 6),
    "top": (1 / 2, 1 / 6),
    "top-right": (5 / 6, 1 / 6),
    "left": (1 / 6, 1 / 2),
    "center": (1 / 2, 1 / 2),
    "right": (5 / 6, 1 / 2),
    "bottom-left": (1 / 6, 5 / 6),
    "bottom": (1 / 2, 5 / 6),
    "bottom-right": (5 / 6, 5 / 6),
}
SALIENT = ("salient-near", "salient-big")
MOUSE_KINDS = ("aim", "fire", "click")


@dataclass(frozen=True)
class Option:
    label: str
    kind: str
    keys: tuple = ()
    target: object = None
    note: str = ""


@dataclass
class Plan:
    goal: str | None
    options: list
    source: str
    latency_s: float = 0.0
    raw: str = ""
    rejected: list = field(default_factory=list)
    screen: str = ""
    phase: str = ""
    player: str = ""
    targets: dict = field(default_factory=dict)


def parse_option(line: str) -> Option | None:
    text = line.strip().strip("-*\u2022`'\" \t")
    text = re.sub(r"^\d+[.)]\s*", "", text)
    note = ""
    if "|" in text:
        text, note = (part.strip() for part in text.split("|", 1))
    words = text.split(None, 1)
    if not words:
        return None
    kind = words[0].lower().rstrip(":")
    kind = {"press": "tap", "move": "toward", "avoid": "away", "shoot": "fire"}.get(kind, kind)
    rest = words[1].strip() if len(words) > 1 else ""
    if kind == "wait" and not rest:
        return Option("wait", "wait", note=note[:80])
    if kind in ("hold", "tap"):
        keys = [normalize_key(k) for k in re.split(r"\s*\+\s*|\s+and\s+|\s*,\s*", rest) if k.strip()]
        if not keys or len(keys) > (1 if kind == "tap" else 3) or not all(valid_key(k) for k in keys):
            return None
        if len(set(keys)) != len(keys):
            return None
        return Option(f"{kind} {'+'.join(keys)}", kind, keys=tuple(keys), note=note[:80])
    if kind in ("toward", "away"):
        colour = rest.lower().replace("the ", "").strip()
        colour = {"gray": "white", "grey": "white", "violet": "purple", "magenta": "pink"}.get(colour, colour)
        return Option(f"{kind} {colour}", kind, target=colour, note=note[:80]) if colour in COLOURS else None
    if kind in MOUSE_KINDS:
        target = rest.lower().replace(" ", "")
        if target in ("centre", "middle"):
            target = "center"
        if target in REGIONS or target in SALIENT:
            return Option(f"{kind} {target}", kind, target=REGIONS.get(target, target), note=note[:80])
        match = re.fullmatch(r"(\d{1,3})%?,(\d{1,3})%?", target)
        if match:
            x, y = (min(max(int(v), 2), 98) for v in match.groups())
            return Option(f"{kind} {x}%,{y}%", kind, target=(x / 100, y / 100), note=note[:80])
    return None


def parse_options(lines: list[str]) -> list[Option]:
    seen, out = set(), []
    for line in lines:
        option = parse_option(line)
        if option and option.label not in seen:
            seen.add(option.label)
            out.append(option)
        if len(out) == MAX_OPTIONS:
            break
    return out


_KEY_WORDS = {
    "space": ["Space"],
    "spacebar": ["Space"],
    "enter": ["Enter"],
    "return": ["Enter"],
    "shift": ["Shift"],
    "escape": ["Escape"],
    "tab": ["Tab"],
    "ctrl": ["Control"],
    "control": ["Control"],
}
_DIRECTION_SETS = {"arrow": ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"], "wasd": ["a", "d", "w", "s"]}


def default_options(controls: str) -> list[Option]:
    text = controls or ""
    low = text.lower()
    start, moves, mouse = [], [], []
    for word, keys in _KEY_WORDS.items():
        if re.search(rf"\b{word}\b", low):
            start += [f"tap {k}" for k in keys]
    if "any key" in low and "tap Space" not in start:
        start.append("tap Space")
    for letter in re.findall(r"(?<![A-Za-z'])([A-Z])(?![A-Za-z'])", text):
        if letter not in "AI" or re.search(rf"\b(press|key)\s+{letter}\b", text):
            start.append(f"tap {letter.lower()}")
    direction_sets = [keys for word, keys in _DIRECTION_SETS.items() if word in low]
    if "arrow" in low and "wasd" in low:
        direction_sets = direction_sets[:1]
    for keys in direction_sets:
        moves += [f"hold {k}" for k in keys]
    has_mouse = bool(re.search(r"\b(click|mouse|pointer|hover|drag|cursor)", low))
    if has_mouse:
        mouse += ["click salient-big", "click center"]
        if re.search(r"\b(aim|fire|shoot|hold the left)", low):
            mouse += ["fire salient-near", "fire left", "fire right", "fire top", "fire bottom"]
        else:
            mouse += ["click salient-near", "click left", "click right", "click top", "click bottom"]
    lines = start[:4] + moves + mouse + start[4:] + ["wait"]
    if len(parse_options(lines)) < 3:
        lines = [
            "tap Space",
            "tap Enter",
            "click center",
            "hold ArrowLeft",
            "hold ArrowRight",
            "hold ArrowUp",
            "hold ArrowDown",
            "wait",
        ]
    options = parse_options(lines)
    if options[-1].kind != "wait":
        options[-1] = Option("wait", "wait")
    return options


def movement_keys(controls: str) -> tuple[str, str, str, str]:
    low = (controls or "").lower()
    if "wasd" in low and "arrow" not in low:
        return ("a", "d", "w", "s")
    return ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")


START_CLICK_GRID = [(x, y) for x in (50, 30, 70) for y in range(20, 93, 6)]


def start_candidates(controls: str) -> list[Option]:
    text = controls or ""
    lines = []
    for sentence in re.split(r"(?<=[.;])\s+", text):
        low = sentence.lower()
        if not re.search(r"\b(start|begin|play|restart|again|continue)", low):
            continue
        for word, keys in _KEY_WORDS.items():
            if re.search(rf"\b{word}\b", low):
                lines += [f"tap {k}" for k in keys]
        if "any key" in low:
            lines.append("tap Space")
        for letter in re.findall(r"(?<![A-Za-z'])([A-Z])(?![A-Za-z'])", sentence):
            lines.append(f"tap {letter.lower()}")
        if "click" in low:
            lines += [f"click {x}%,{y}%" for x, y in START_CLICK_GRID]
    if not lines:
        lines = ["tap Space", "tap Enter"] + [f"click {x}%,{y}%" for x, y in START_CLICK_GRID[:13]]
    seen, out = set(), []
    for line in lines:
        option = parse_option(line)
        if option and option.label not in seen:
            seen.add(option.label)
            out.append(option)
    return out


STARTER_KEYS = [
    ["Space"],
    ["Enter"],
    ["ArrowLeft"],
    ["ArrowRight"],
    ["ArrowUp"],
    ["ArrowDown"],
    ["w"],
    ["a"],
    ["s"],
    ["d"],
    ["Shift"],
    ["Control"],
    ["Escape"],
    ["Tab"],
    ["Backspace"],
    *[[k] for k in "bcefghijklmnopqrtuvxyz0123456789"],
    *[[v, h] for v in ["ArrowUp", "ArrowDown"] for h in ["ArrowLeft", "ArrowRight"]],
    *[[v, h] for v in "ws" for h in "ad"],
    *[[k, "Space"] for k in ["ArrowLeft", "ArrowRight", "a", "d"]],
]
STARTER_GRID = 15, 13


def starter_options() -> list[Option]:
    cells = [((c + 0.5) / STARTER_GRID[0], (r + 0.5) / STARTER_GRID[1]) for r in range(STARTER_GRID[1]) for c in range(STARTER_GRID[0])]
    options = [Option("wait", "wait")]
    options += [Option("hold " + " and ".join(keys), "starter_hold", keys=tuple(keys)) for keys in STARTER_KEYS]
    options += [Option(f"click {x:.0%} {y:.0%}", "starter_click", target=(x, y)) for x, y in cells]
    assert len(options) == 255
    return options


class InputState:
    """Tracks held keys, mouse buttons, and pointer across start-step options."""

    def __init__(self) -> None:
        self.keys: list[str] = []
        self.buttons: list[str] = []
        self.pointer: tuple[float, float] | None = None

    def _step(self, width: int, height: int, duration_ms: int, keys=None, buttons=None) -> dict:
        step: dict = {
            "keys": list(self.keys if keys is None else keys),
            "buttons": list(self.buttons if buttons is None else buttons),
            "duration_ms": duration_ms,
        }
        if self.pointer is not None:
            step["x"] = round(self.pointer[0] * (width - 1))
            step["y"] = round(self.pointer[1] * (height - 1))
        return step

    def play(self, option: Option, width: int, height: int, scene, world: dict) -> Action:
        kind = option.kind
        if kind == "wait":
            self.keys, self.buttons = [], []
            return Action("wait", {"duration_ms": 1, "release_inputs": True})
        if kind == "starter_hold":
            self.keys, self.buttons = list(option.keys), []
            return Action("sequence", {"steps": [{"keys": [], "duration_ms": 50}, {"keys": list(option.keys), "duration_ms": 0}]})
        if kind == "starter_click":
            x, y = option.target
            return Action("click", {"x": round(x * (width - 1)), "y": round(y * (height - 1))})
        if kind == "hold":
            self.keys = list(option.keys)
            return Action("sequence", {"steps": [self._step(width, height, 0)]})
        if kind in ("toward", "away"):
            found = scene.nearest(
                option.target,
                world["player_at"] or (0.5, 0.5),
                PLAYER_HOLE if option.target == world["player"] else 0.0,
            )
            if found is not None:
                sign = 1 if kind == "toward" else -1
                dx, dy = sign * found[1] * width, sign * found[2] * height
                scale = max(width, height)
                if kind == "away":
                    scale = ((dx * dx + dy * dy) ** 0.5) or 1.0
                    dx = dx or (scale if dy == 0 else 0.0)
                self.keys = direction_keys(dx / scale, dy / scale, world["keys4"])
            return Action("sequence", {"steps": [self._step(width, height, 0)]})
        if kind == "tap":
            key = option.keys[0]
            others = [k for k in self.keys if k != key]
            steps = [self._step(width, height, 100, keys=others + [key])]
            if key in self.keys:
                steps.insert(0, self._step(width, height, 50, keys=others))
            self.keys = others
            return Action("sequence", {"steps": steps + [self._step(width, height, 0)]})
        target = option.target
        if isinstance(target, str):
            target = scene.salient().get(target)
        if target is not None:
            self.pointer = (min(max(target[0], 0.0), 1.0), min(max(target[1], 0.0), 1.0))
        elif self.pointer is None:
            self.pointer = (0.5, 0.5)
        if kind == "aim":
            self.buttons = []
            return Action("sequence", {"steps": [self._step(width, height, 0)]})
        if kind == "fire":
            self.buttons = ["left"]
            return Action("sequence", {"steps": [self._step(width, height, 0)]})
        if kind == "click":
            self.buttons = []
            return Action(
                "sequence",
                {
                    "steps": [
                        self._step(width, height, 50),
                        self._step(width, height, 100, buttons=["left"]),
                        self._step(width, height, 0),
                    ]
                },
            )
        raise ValueError(f"unknown option kind {kind!r}")
