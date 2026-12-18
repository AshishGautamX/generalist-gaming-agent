"""Pixel-based 2048 board detector and Expectimax solver (Stage-2 solver from v21)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

_TILE_COLORS = np.array(
    [
        (205, 193, 180),
        (238, 228, 218),
        (237, 224, 200),
        (242, 177, 121),
        (245, 149, 99),
        (246, 124, 95),
        (246, 94, 59),
        (237, 207, 114),
        (237, 204, 97),
        (237, 200, 80),
        (237, 197, 63),
        (237, 194, 46),
    ],
    dtype=np.int16,
)
_TILE_KEYS = ("ArrowLeft", "ArrowDown", "ArrowRight", "ArrowUp")
_TILE_ROWS = tuple(
    tuple(tuple((4 * r + c, 4 * (3 - c) + r, 4 * r + 3 - c, 4 * c + r)[direction] for c in range(4)) for r in range(4))
    for direction in range(4)
)


def _tile_runs(line: np.ndarray) -> list[tuple[int, int]]:
    line = line.copy()
    gaps = np.flatnonzero(np.diff(np.r_[True, line, True])).reshape(-1, 2)
    for a, b in gaps:
        if a and b < len(line) and b - a <= 4:
            line[a:b] = True
    ends = np.flatnonzero(np.diff(np.r_[False, line, False]))
    return [(int(a), int(b)) for a, b in ends.reshape(-1, 2) if b - a >= 30]


def read_tiles(frame: Image.Image) -> tuple[int, ...] | None:
    """Detect a standard 2048 4x4 board from pixels and return its 16 log2 tile exponents."""
    ratio = min(1.0, 480 / max(frame.size))
    image = frame.resize(tuple(max(1, round(v * ratio)) for v in frame.size), Image.Resampling.NEAREST)
    rgb = np.asarray(image, dtype=np.int16)
    border = np.max(np.abs(rgb - (187, 173, 160)), axis=2) <= 12
    tested = set()
    for y in np.argsort(-border.sum(axis=1), kind="stable")[:16]:
        for x0, x1 in _tile_runs(border[y]):
            side = x1 - x0
            if side < 44:
                continue
            for y0, y1 in _tile_runs(border[:, x0 + side // 2]):
                if not y0 <= y < y1 or abs(y1 - y0 - side) > max(4, side * 0.05):
                    continue
                rect = (x0, x1, y0, y1)
                if rect in tested:
                    continue
                tested.add(rect)
                if len(tested) > 20:
                    return None
                height = y1 - y0
                xs = [x0 + round(side * x) for x in (0.255, 0.5, 0.745)]
                ys = [y0 + round(height * v) for v in (0.255, 0.5, 0.745)]
                if sum(border[v - 1 : v + 2, u - 1 : u + 2].any() for v in ys for u in xs) < 8:
                    continue
                centers = np.array([0.149, 0.383, 0.617, 0.851])
                votes = []
                for dx, dy in ((-0.055, -0.052), (0.055, -0.052), (-0.055, 0.052), (0.055, 0.052)):
                    xx = x0 + np.rint(side * (centers + dx)).astype(int)
                    yy = y0 + np.rint(height * (centers + dy)).astype(int)
                    colors = np.median(
                        [rgb[np.ix_(yy + j, xx + k)] for j, k in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))],
                        axis=0,
                    ).reshape(16, 3)
                    distances = np.abs(colors[:, None] - _TILE_COLORS).max(axis=-1)
                    labels = distances.argmin(axis=1)
                    labels[distances.min(axis=1) > 10] = -1
                    votes.append(labels)
                votes_arr = np.stack(votes)
                match = (votes_arr[:, None] == votes_arr[None, :]).sum(axis=1)
                if match.max(axis=0).min() < 3:
                    continue
                board = votes_arr[match.argmax(axis=0), np.arange(16)]
                if board.min() >= 0 and np.count_nonzero(board) >= 2:
                    return tuple(map(int, board))
    return None


@lru_cache(maxsize=8192)
def _collapse_tiles(row: tuple[int, ...]) -> tuple[int, ...]:
    tiles = [v for v in row if v]
    out, i = [], 0
    while i < len(tiles):
        value = tiles[i]
        if i + 1 < len(tiles) and tiles[i + 1] == value:
            value += 1
            i += 1
        out.append(value)
        i += 1
    return tuple(out + [0] * (4 - len(out)))


def _slide_tiles(board: tuple[int, ...], direction: int) -> tuple[int, ...]:
    out = list(board)
    for line in _TILE_ROWS[direction]:
        for i, value in zip(line, _collapse_tiles(tuple(board[j] for j in line))):
            out[i] = value
    return tuple(out)


@lru_cache(maxsize=16384)
def _tile_line_value(row: tuple[int, ...]) -> int:
    a = b = 0
    for x, y in zip(row, row[1:]):
        delta = x * x - y * y
        a += max(0, delta)
        b += max(0, -delta)
    return 7 * sum(x == 0 for x in row) - min(a, b) + 3 * sum(x == y and x != 0 for x, y in zip(row, row[1:]))


@lru_cache(maxsize=16384)
def _tile_value(board: tuple[int, ...]) -> int:
    peak = max(board)
    corner = max(board[i] for i in (0, 3, 12, 15))
    return sum(_tile_line_value(board[i : i + 4]) + _tile_line_value(board[i // 4 :: 4]) for i in (0, 4, 8, 12)) - 3 * (
        peak * peak - corner * corner
    )


def tile_move(board: tuple[int, ...]) -> str | None:
    """Return the best Arrow key for a 2048 board via 2-ply Expectimax, or None if game over."""
    best = None
    for d in range(4):
        after = _slide_tiles(board, d)
        if after == board:
            continue
        value = 0.0
        holes = [i for i, x in enumerate(after) if not x]
        for i in holes:
            for tile, probability in ((1, 0.9), (2, 0.1)):
                spawned = after[:i] + (tile,) + after[i + 1 :]
                future = [_tile_value(child) for k in range(4) if (child := _slide_tiles(spawned, k)) != spawned]
                value += probability * max(future, default=-500)
        candidate = (value / max(1, len(holes)) + 0.2 * _tile_value(after), -d)
        if best is None or candidate > best:
            best = candidate
    return None if best is None else _TILE_KEYS[-best[1]]
