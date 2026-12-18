"""Compiled controller execution state, latency/error guards, and trace reporter."""
from __future__ import annotations

import collections as _collections
import time as _time

from src.agent.actions import parse_program
from src.perception.controller_vision import CtlState
from .sandbox import limited_call

CTL_MAX_S = 110.0
CTL_MAX_ERR = 3
CTL_SLOW_S = 0.18
CTL_RESEND_S = 1.0
CTL_STILL = 12
CTL_TRACE = 50


class Controller:
    """A compiled controller and its run state."""

    def __init__(self, fn, src: str, el: float) -> None:
        self.fn, self.src = fn, src
        self.t0 = self.renewed = el
        self.mem: dict = {}
        self.n = 0
        self.errors = 0
        self.still = 0
        self.last = ""
        self.last_t = -1e9
        self.err = ""
        self.on = True
        self.stopped = ""
        self.trace = _collections.deque(maxlen=CTL_TRACE)
        self.last_seen: dict = {}

    def call(self, cur, prev, el: float, tracker=None):
        """Return (command_line, '') or (None, error_reason). Empty string keeps current input."""
        s = CtlState(cur, prev, self.mem, el - self.t0, self.n, self.last, tracker)
        t0 = _time.perf_counter()
        why = ""
        try:
            out = limited_call(self.fn, (s,))
        except BaseException as e:
            out, why = None, f"{type(e).__name__}: {str(e)[:100]}"
        dt = _time.perf_counter() - t0
        self.n += 1
        if not why and dt > CTL_SLOW_S:
            why = f"call took {dt * 1000:.0f} ms"
        if not why and out is not None and not isinstance(out, str):
            why = f"returned {type(out).__name__}, not a command line"
        self.last_seen = s.seen
        if why:
            self.errors += 1
            self.err = why
            self.trace.append(("(error)", {q: len(b) for q, b in s.seen.items()}))
            return None, why
        out = (out or "").strip()
        line = out.splitlines()[0].strip() if out else ""
        if not line or line.upper().startswith("DONE") or parse_program(line):
            self.errors = 0
        self.trace.append((line, {q: len(b) for q, b in s.seen.items()}))
        return line, ""

    def status(self, el: float) -> str:
        """Summary for the coach: state, per-query hit counts, recent commands, last error."""
        if self.on:
            head = f"running for {el - self.t0:.0f} s ({self.n} calls)"
        else:
            head = f"paused ({self.stopped}) after {self.n} calls; CODE: keep resumes it"
        out = [head]
        if self.trace:
            hits, total = _collections.Counter(), _collections.Counter()
            for _, seen in self.trace:
                for q, k in seen.items():
                    total[q] += 1
                    hits[q] += k > 0
            for q in list(total)[:8]:
                name = (
                    f"s.find({q[1]}, tol={q[2]})"
                    if q[0] == "find"
                    else f"s.template({q[1]}, {q[2]})"
                    if q[0] == "template"
                    else "s.projectiles()"
                    if q[0] == "projectiles"
                    else "s.me()"
                    if q[0] == "me"
                    else f"s.moving(tol={q[1]})"
                )
                last = self.last_seen.get(q)
                shown = (
                    " ".join(f"{b!r} rgb({b.r},{b.g},{b.b})" for b in last[:4])
                    + (f" +{len(last) - 4}" if len(last) > 4 else "")
                    if last
                    else "nothing"
                )
                out.append(f"  {name}: found something in {hits[q]} of the last {total[q]} calls; last call: {shown}")
            cmds = _collections.Counter(c for c, _ in self.trace)
            out.append(
                f"  commands (last {len(self.trace)} calls): "
                + ", ".join(f"{(c or '(keep)')[:60]} x{k}" for c, k in cmds.most_common(4))
            )
        if self.err:
            out.append(f"  last error: {self.err}")
        return "\n".join(out)
