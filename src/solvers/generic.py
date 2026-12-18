"""Fallback for unseen games: the starter template's opener, then hold right."""
from gga.protocol import Action

OPENING = ("Space", "Enter", "click")


class Solver:
    def __init__(self):
        self.turn = 0

    def step(self, obs, tools):
        self.turn += 1
        if self.turn <= len(OPENING):
            opener = OPENING[self.turn - 1]
            if opener == "click":
                return Action("click", {"x": obs.info["width"] // 2, "y": obs.info["height"] // 2})
            return Action("press_key", {"key": opener})
        return Action("sequence", {"steps": [{"keys": ["ArrowRight"], "duration_ms": 0}]})
