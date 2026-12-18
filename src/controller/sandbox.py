"""AST-restricted sandbox, source extractor, and dry-run trial validator for `control(s)`."""
from __future__ import annotations

import ast as _ast
import builtins as _builtins
import math as _math
import random as _random
import re as _re
import sys as _sys

from src.agent.actions import parse_program
from src.perception.controller_vision import Blob, make_point

CTL_MAX_LINES = 20000
CTL_SRC_MAX = 3000
_CTL_FILE = "<controller>"

_SAFE_BUILTINS = {
    k: getattr(_builtins, k)
    for k in (
        "abs",
        "min",
        "max",
        "len",
        "range",
        "sorted",
        "enumerate",
        "zip",
        "int",
        "float",
        "round",
        "sum",
        "any",
        "all",
        "list",
        "dict",
        "tuple",
        "set",
        "bool",
        "str",
        "isinstance",
        "reversed",
        "map",
        "filter",
        "divmod",
        "pow",
        "hasattr",
        "callable",
        "next",
        "iter",
        "ord",
        "chr",
        "repr",
        "format",
        "frozenset",
        "slice",
        "hex",
        "bin",
        "Exception",
        "ValueError",
        "IndexError",
        "KeyError",
        "ZeroDivisionError",
        "TypeError",
    )
}
_SAFE_BUILTINS["print"] = lambda *a, **k: None

_BAD_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
    "exit",
    "quit",
    "help",
    "memoryview",
    "type",
    "object",
    "super",
    "dir",
}
_BAD_NODES = (
    _ast.Import,
    _ast.ImportFrom,
    _ast.While,
    _ast.AsyncFunctionDef,
    _ast.Await,
    _ast.Yield,
    _ast.YieldFrom,
    _ast.Global,
    _ast.Nonlocal,
    _ast.ClassDef,
    _ast.With,
    _ast.AsyncWith,
    _ast.AsyncFor,
)
_MATH_NAMES = {k: getattr(_math, k) for k in dir(_math) if not k.startswith("_")}
_IMPORT_OK = _re.compile(r"^\s*(import\s+(math|random)(\s+as\s+\w+)?|from\s+(math|random)\s+import\s+[\w\s,*]+)\s*$")
_FIELD = _re.compile(r"^\s*\**\s*(SCREEN|SCORE|LEARNED|PLAN|MODE|ACT|CODE)\s*\**\s*:", _re.I)


class BudgetExceeded(Exception):
    pass


def limited_call(fn, args, max_lines: int = CTL_MAX_LINES):
    """Run fn(*args), counting only executed lines of controller code."""
    left = [max_lines]

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != _CTL_FILE:
            return None
        if event == "line":
            left[0] -= 1
            if left[0] < 0:
                raise BudgetExceeded("too many steps (a loop that does not end?)")
        return tracer

    old = _sys.gettrace()
    _sys.settrace(tracer)
    try:
        return fn(*args)
    finally:
        _sys.settrace(old)


def ctl_source(text: str) -> str:
    """Extract controller code after 'CODE:', without fences or trailing prose."""
    t = text.strip()
    in_fence = "```" in t
    if in_fence:
        parts = t.split("```")
        if len(parts) >= 2:
            t = parts[1]
            if _re.match(r"^(python|py)\b", t.lstrip(), _re.I):
                t = _re.sub(r"^\s*(?:python|py)\b", "", t, count=1, flags=_re.I)
    lines = [l.rstrip() for l in t.splitlines()]
    ctrl_idx = next((i for i, l in enumerate(lines) if l.lstrip().startswith("def control")), None)
    if ctrl_idx is None:
        return ""
    if in_fence:
        start = next((i for i, l in enumerate(lines[: ctrl_idx + 1]) if l.strip()), ctrl_idx)
    else:
        start = ctrl_idx
        while start > 0 and (
            not lines[start - 1].strip()
            or _re.match(r"^([A-Za-z_][A-Za-z0-9_]*\s*=|def\s+\w+|\s+|#)", lines[start - 1])
        ):
            if not _re.match(r"^([A-Za-z_][A-Za-z0-9_]*\s*=|def\s+\w+|#)", lines[start - 1]):
                if start < 2 or not lines[start - 1].startswith((" ", "\t")):
                    break
            start -= 1
    end = next((i for i in range(ctrl_idx + 1, len(lines)) if _FIELD.match(lines[i])), len(lines))
    body = lines[start:end]
    lead_indent = min((len(l) - len(l.lstrip()) for l in body if l.strip()), default=0)
    body = [l[lead_indent:] for l in body]
    while body and not body[-1].strip():
        body.pop()
    for cut in range(min(12, len(body))):
        src = "\n".join(body[: len(body) - cut]).rstrip()
        try:
            _ast.parse(src)
            return src
        except SyntaxError:
            continue
    return "\n".join(body)


def ctl_compile(src: str):
    """Return (control_fn, '') or (None, error_reason) after static AST checks and sandboxed exec."""
    if not src or "def control" not in src:
        return None, "no def control(s)"
    src = "\n".join(l for l in src.splitlines() if not _IMPORT_OK.match(l) and not l.lstrip().startswith("#"))
    if len(src) > CTL_SRC_MAX:
        return None, f"too long ({len(src)} characters)"
    try:
        tree = _ast.parse(src)
    except SyntaxError as e:
        return None, f"syntax error line {e.lineno}: {e.msg}"
    for node in _ast.walk(tree):
        if isinstance(node, _BAD_NODES):
            return None, f"{type(node).__name__} is not allowed"
        if isinstance(node, _ast.Attribute) and node.attr.startswith("_"):
            return None, f"attribute {node.attr} is not allowed"
        if isinstance(node, _ast.Name) and (node.id in _BAD_NAMES or node.id.startswith("__")):
            return None, f"{node.id} is not allowed"
    g = dict(_MATH_NAMES)
    g.update({"__builtins__": _SAFE_BUILTINS, "math": _math, "random": _random, "Point": make_point, "Blob": Blob})
    try:
        limited_call(exec, (compile(tree, _CTL_FILE, "exec"), g), 5000)
    except BaseException as e:
        return None, f"{type(e).__name__}: {str(e)[:80]}"
    fn = g.get("control")
    if not callable(fn):
        return None, "no def control(s)"
    return fn, ""


def ctl_trial(fn, src: str, samples, tracker) -> str:
    """Dry-run compiled controller on recent pixel frames before live activation."""
    from .runtime import Controller

    if not samples:
        return ""
    shadow = Controller(fn, src, samples[0][0])
    prev = None
    error = ""
    outs = []
    for t, view in samples:
        text, error = shadow.call(view, prev, t, tracker)
        if text and not text.upper().startswith("DONE") and not parse_program(text):
            error = "unreadable command " + text[:60]
        if error:
            shadow = Controller(fn, src, t)
        else:
            outs.append(text or "")
            if text:
                shadow.last = text
        prev = view
    if error:
        return error
    if len(outs) >= 2 and all(o.upper().startswith("DONE") for o in outs):
        return "controller immediately returned DONE on all trial frames"
    return ""
