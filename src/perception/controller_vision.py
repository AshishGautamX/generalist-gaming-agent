"""Closed-loop controller pixel perception: blobs, scene shift, player tracker, CtlState.

Exact modular extraction from Cell 13 of gga-sglang-cache-builder.ipynb (v21),
including Lopure 0.409 upgrades (FFT template tracker, projectiles, lane_center,
camera_follow, and 0.96 inertia player detection).
"""
from __future__ import annotations

import collections as _collections
import math as _math
import re as _re

import numpy as _np

from src.agent.actions import clamp as _clamp

CTL_SIDE = 256
CTL_CELL = 4
CTL_TOL = 30
CTL_STILL_PX = 4
CTL_STATIC_S = 5.0
CTL_TRACK_R = 120
CTL_ME_N = 10
CTL_ME_EV = 3
CTL_ME_R = 0.75
CTL_SHIFT_MIN = 0.12

_DIRS = {
    "a": (-1, 0),
    "arrowleft": (-1, 0),
    "left": (-1, 0),
    "d": (1, 0),
    "arrowright": (1, 0),
    "right": (1, 0),
    "w": (0, -1),
    "arrowup": (0, -1),
    "up": (0, -1),
    "s": (0, 1),
    "arrowdown": (0, 1),
    "down": (0, 1),
}
_WIN: dict[tuple[int, int], _np.ndarray] = {}
_COORD_CACHE: dict[tuple[int, int], tuple[_np.ndarray, _np.ndarray]] = {}


def make_point(x, y, w=1, h=1):
    ix, iy = int(round(float(x))), int(round(float(y)))
    iw, ih = max(1, int(round(float(w)))), max(1, int(round(float(h))))
    return Blob(ix, iy, iw, ih, 1, ix, iy, ix + iw - 1, iy + ih - 1)


class Blob:
    """A connected patch of pixels on the 0-999 grid."""

    __slots__ = ("x", "y", "w", "h", "n", "x0", "y0", "x1", "y1", "r", "g", "b", "static")

    def __init__(self, x, y, w, h, n, x0, y0, x1, y1, r=0, g=0, b=0, static=False):
        self.x, self.y, self.w, self.h, self.n = x, y, w, h, n
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.r, self.g, self.b = r, g, b
        self.static = static

    @property
    def rgb(self):
        return (self.r, self.g, self.b)

    def __repr__(self):
        return f'({self.x},{self.y} {self.w}x{self.h}{" static" if self.static else ""})'

    def __getitem__(self, k):
        if isinstance(k, str):
            if k not in Blob.__slots__ and k != "rgb":
                raise KeyError(k)
            return getattr(self, k)
        return (self.x, self.y, self.w, self.h)[k]

    def __iter__(self):
        return iter((self.x, self.y))


def ctl_view(frame, fbox=None):
    """Keep the most distinct RGB pixel per block, with bounded scratch temporaries."""
    im = frame.crop(fbox) if fbox else frame
    pixels = _np.asarray(im.convert("RGB"))
    h, w, _ = pixels.shape
    k = max(1, min(h, w, -(-max(w, h) // CTL_SIDE)))
    if k == 1:
        return pixels.astype(_np.int16)
    H2, W2 = (h // k) * k, (w // k) * k
    pixels = pixels[:H2, :W2]
    sample = pixels[:: 2 * k, :: 2 * k].reshape(-1, 3).astype(_np.int16)
    q = sample >> 4
    code = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    vals, counts = _np.unique(code, return_counts=True)
    bg = sample[code == vals[counts.argmax()]].mean(0).astype(_np.int16)
    distance = _np.empty((H2, W2), dtype=_np.int16)
    scratch = _np.empty_like(distance)
    _np.subtract(pixels[..., 0], bg[0], dtype=_np.int16, out=distance)
    _np.abs(distance, out=distance)
    for channel in (1, 2):
        _np.subtract(pixels[..., channel], bg[channel], dtype=_np.int16, out=scratch)
        _np.abs(scratch, out=scratch)
        _np.maximum(distance, scratch, out=distance)
    blocks = distance.reshape(H2 // k, k, W2 // k, k).transpose(0, 2, 1, 3).reshape(H2 // k, W2 // k, k * k)
    by, bx = _np.divmod(blocks.argmax(-1), k)
    yy = _np.arange(H2 // k)[:, None] * k + by
    xx = _np.arange(W2 // k)[None, :] * k + bx
    return pixels[yy, xx].astype(_np.int16)


def ctl_blobs(mask, limit=40, min_n=1, img=None, static=None):
    h, w = mask.shape
    C = CTL_CELL
    H2, W2 = -(-h // C) * C, -(-w // C) * C
    m = _np.zeros((H2, W2), bool)
    m[:h, :w] = mask
    cm = m.reshape(H2 // C, C, W2 // C, C).any(axis=(1, 3))
    ys, xs = _np.nonzero(cm)
    if len(ys) == 0:
        return []
    on = set(zip(ys.tolist(), xs.tolist()))
    lab = _np.zeros(cm.shape, _np.int32)
    n = 0
    for cell in list(on):
        if cell not in on:
            continue
        n += 1
        on.discard(cell)
        stack = [cell]
        while stack:
            cy, cx = stack.pop()
            lab[cy, cx] = n
            for nb in (
                (cy - 1, cx - 1),
                (cy - 1, cx),
                (cy - 1, cx + 1),
                (cy, cx - 1),
                (cy, cx + 1),
                (cy + 1, cx - 1),
                (cy + 1, cx),
                (cy + 1, cx + 1),
            ):
                if nb in on:
                    on.discard(nb)
                    stack.append(nb)
    plab = _np.repeat(_np.repeat(lab, C, 0), C, 1)[:h, :w]
    plab = _np.where(mask, plab, 0).ravel()
    cnt = _np.bincount(plab, minlength=n + 1)
    order = [int(i) for i in _np.argsort(-cnt[1:], kind="stable") + 1 if cnt[i] >= min_n][:limit]
    if not order:
        return []
    xy_key = (h, w)
    if xy_key not in _COORD_CACHE:
        if len(_COORD_CACHE) > 8:
            _COORD_CACHE.clear()
        _COORD_CACHE[xy_key] = (_np.tile(_np.arange(w), h), _np.repeat(_np.arange(h), w))
    X, Y = _COORD_CACHE[xy_key]
    sx = _np.bincount(plab, weights=X, minlength=n + 1)
    sy = _np.bincount(plab, weights=Y, minlength=n + 1)
    sel = plab > 0
    lb, xb, yb = plab[sel], X[sel], Y[sel]
    x0 = _np.full(n + 1, w)
    y0 = _np.full(n + 1, h)
    x1 = _np.zeros(n + 1, int)
    y1 = _np.zeros(n + 1, int)
    _np.minimum.at(x0, lb, xb)
    _np.minimum.at(y0, lb, yb)
    _np.maximum.at(x1, lb, xb)
    _np.maximum.at(y1, lb, yb)
    if img is not None and img.shape[:2] == (h, w):
        px = img.reshape(-1, 3)[sel]
        col = [_np.bincount(lb, weights=px[:, j], minlength=n + 1) for j in range(3)]
    else:
        col = None
    stc = (
        _np.bincount(lb, weights=static.ravel()[sel].astype(_np.float64), minlength=n + 1)
        if static is not None and static.shape == (h, w)
        else None
    )
    gx, gy = 1000.0 / w, 1000.0 / h
    out = []
    for i in order:
        c = cnt[i]
        rgb = (int(col[0][i] / c), int(col[1][i] / c), int(col[2][i] / c)) if col is not None else (0, 0, 0)
        out.append(
            Blob(
                int((sx[i] / c + 0.5) * gx),
                int((sy[i] / c + 0.5) * gy),
                max(1, int((x1[i] - x0[i] + 1) * gx)),
                max(1, int((y1[i] - y0[i] + 1) * gy)),
                int(c),
                int(x0[i] * gx),
                int(y0[i] * gy),
                int((x1[i] + 1) * gx) - 1,
                int((y1[i] + 1) * gy) - 1,
                *rgb,
                static=bool(stc is not None and stc[i] >= 0.9 * c),
            )
        )
    return out


def ctl_still(cur, prev) -> bool:
    if cur is None or prev is None or cur.shape != prev.shape:
        return False
    return int((_np.abs(cur - prev).max(-1) > CTL_TOL).sum()) < CTL_STILL_PX


def ctl_keys_dir(cmd):
    if not cmd:
        return None
    dirs = {_DIRS[t] for t in _re.split(r"[\s;+,]+", str(cmd).lower()) if t in _DIRS}
    ux, uy = sum(d[0] for d in dirs), sum(d[1] for d in dirs)
    if ux == 0 and uy == 0:
        return None
    m = _math.hypot(ux, uy)
    return (ux / m, uy / m)


def _near_rgb(a, b, tol=48) -> bool:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) <= tol


def _gray(v):
    return v[..., 0] * 0.299 + v[..., 1] * 0.587 + v[..., 2] * 0.114


def ctl_scene_shift(prev, cur, static=None):
    if prev is None or cur is None or prev.shape != cur.shape:
        return 0, 0, 0.0
    h, w = cur.shape[:2]
    area = h * w
    live = _np.ones((h, w), bool) if static is None or static.shape != (h, w) else ~static
    c0 = int(((_np.abs(cur - prev).max(-1) > CTL_TOL) & live).sum())
    if c0 < max(20, 0.03 * area):
        return 0, 0, 1.0
    big = 0.0 if c0 >= 0.25 * area else 1.0
    a, b = _gray(prev).astype(_np.float32), _gray(cur).astype(_np.float32)
    if not live.all():
        a[~live] = a[live].mean()
        b[~live] = b[live].mean()
    win = _WIN.get((h, w))
    if win is None:
        win = _WIN[(h, w)] = _np.outer(_np.hanning(h), _np.hanning(w)).astype(_np.float32)
    F = _np.fft.rfft2((a - a.mean()) * win)
    G = _np.fft.rfft2((b - b.mean()) * win)
    R = G * _np.conj(F)
    R /= _np.abs(R) + 1e-9
    r = _np.fft.irfft2(R, s=(h, w))
    r[0, 0] = -1.0
    best = None
    for i in _np.argpartition(r.ravel(), -5)[-5:]:
        dy, dx = divmod(int(i), w)
        dy, dx = (dy - h if dy > h // 2 else dy), (dx - w if dx > w // 2 else dx)
        if abs(dx) >= w // 3 or abs(dy) >= h // 3:
            continue
        ys, xs = slice(max(0, dy), h + min(0, dy)), slice(max(0, dx), w + min(0, dx))
        ys0, xs0 = slice(max(0, -dy), h + min(0, -dy)), slice(max(0, -dx), w + min(0, -dx))
        c, m = cur[ys, xs], live[ys, xs]
        cg = int(((_np.abs(c - prev[ys0, xs0]).max(-1) > CTL_TOL) & m).sum())
        cz = int(((_np.abs(c - prev[ys, xs]).max(-1) > CTL_TOL) & m).sum())
        if cg <= 0.5 * cz and cz - cg >= 0.03 * area and (best is None or cz - cg > best[0]):
            best = (cz - cg, dx, dy, 1.0 - cg / max(1, cz))
    if best is None:
        return 0, 0, big
    return best[1], best[2], best[3]


def _key_events(h):
    return sum(1 for p, q in zip(h, list(h)[1:]) if (p[0], p[1]) != (q[0], q[1]))


def _responses(h):
    h = list(h)
    n = 0
    for i in range(1, len(h)):
        ux, uy = h[i][0], h[i][1]
        if (ux, uy) == (h[i - 1][0], h[i - 1][1]) or (ux, uy) == (0.0, 0.0):
            continue
        for j in (i, i + 1):
            if j < len(h) and (h[j][0], h[j][1]) == (ux, uy):
                vx, vy = h[j][2], h[j][3]
                dvx, dvy = vx - h[j - 1][2], vy - h[j - 1][3]
                if vx * ux + vy * uy >= max(2.5, abs(vx * uy - vy * ux)) or dvx * ux + dvy * uy >= max(
                    2.5, 0.8 * abs(dvx * uy - dvy * ux)
                ):
                    n += 1
                    break
    return n


def _sprite(b):
    return max(b.w, b.h) <= 3.5 * min(b.w, b.h) and max(b.w, b.h) <= 180


def _worldly(h):
    mov = [s for s in h if abs(s[2]) + abs(s[3]) >= 3]
    shr = sum(1 for s in mov if len(s) > 6 and s[6])
    return shr >= 3 and shr >= 0.4 * len(mov)


def update_motion(track, blob, t, ambiguous):
    """Measure screen velocity only across two consistent, short matches."""
    dt = t - track["seen"]
    last = track.pop("sample_velocity", None)
    track.pop("velocity", None)
    if ambiguous or dt < 0.08 or dt > 0.85:
        return
    v = ((blob.x - track["x"]) / dt, (blob.y - track["y"]) / dt)
    track["sample_velocity"] = v
    if last and _math.dist(v, last) <= max(24, 0.55 * _math.hypot(*v)):
        track["velocity"] = tuple((2 * x + y) / 3 for x, y in zip(v, last))


def lead(state, blob, seconds=0.2):
    """Aim at predicted future position for moving targets; fallback to current center."""
    point = state._xy(blob)
    tracker = state._tracker
    if not tracker or not isinstance(blob, Blob):
        return point
    matches = [
        tr
        for tr in tracker.tracks
        if tr["seen"] == tracker.t
        and _near_rgb(tr["rgb"], blob.rgb)
        and abs(tr["x"] - blob.x) + abs(tr["y"] - blob.y) <= 14
    ]
    if len(matches) != 1 or not matches[0].get("velocity"):
        return point
    dt = min(0.45, max(0.0, float(seconds)))
    return tuple(int(_clamp(round(q + _clamp(dt * v, -100, 100)), 0, 999)) for q, v in zip(point, matches[0]["velocity"]))


class CtlTracker:
    """Tracks objects across observations, estimates camera scroll, and identifies the player."""

    def __init__(self):
        self.prior = None
        self.reset()

    def reset(self):
        self.view = self.prev = None
        self.changed_t = None
        self.tracks = []
        self.t = 0.0
        self.moves = 0
        self.u_prev = (0.0, 0.0)
        self.shift = (0.0, 0.0, 0.0)
        self.ghist = _collections.deque(maxlen=40)
        self.follow = False
        self.follow_known = False
        self.me_ref = None
        self._me = (None, None)

    def static_mask(self):
        if self.changed_t is None:
            return None
        return (self.t - self.changed_t) >= CTL_STATIC_S

    def update(self, view, t, cmd=None, scene_change=False):
        if view is None:
            return
        if self.view is not None and view.shape != self.view.shape:
            self.reset()
        static = self.static_mask()
        self.prev, self.view, self.t = self.view, view, float(t)
        if self.changed_t is None:
            self.changed_t = _np.full(view.shape[:2], self.t, _np.float32)
        elif self.prev is not None:
            self.changed_t[_np.abs(view - self.prev).max(-1) > CTL_TOL] = self.t
        if scene_change:
            self.tracks = []
            self.ghist.clear()
            self.follow = self.follow_known = False
        self.last_cmd, self.last_scene = cmd, bool(scene_change)
        u = ctl_keys_dir(cmd) or (0.0, 0.0)
        self.moves += u != (0.0, 0.0)
        h, w = view.shape[:2]
        if self.prev is not None and not scene_change:
            dx, dy, pk = ctl_scene_shift(self.prev, view, static)
            self.shift = (dx * 1000.0 / w, dy * 1000.0 / h, pk)
        else:
            self.shift = (0.0, 0.0, 0.0)
        gx, gy, pk = self.shift
        if pk >= CTL_SHIFT_MIN:
            self.ghist.append((u[0], u[1], -gx, -gy, self.u_prev[0], self.u_prev[1]))
            if len(self.ghist) >= 10 and _key_events(self.ghist) >= CTL_ME_EV:
                r, gain = self._fit(self.ghist)
                self.follow = (r >= 0.6 and gain >= 2.0) or (self.follow and r >= 0.35)
                self.follow_known = True
        self._match(self._objects(view), u)
        self.u_prev = u

    def _objects(self, view):
        h, w, _ = view.shape
        q = (view >> 5).astype(_np.int32)
        code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
        counts = _np.bincount(code.ravel(), minlength=512)
        total = float(h * w)
        order = _np.argsort(-counts, kind="stable")
        out, static = [], self.static_mask()
        for c in order[:24]:
            nc = counts[c]
            if nc < 3:
                break
            if nc > 0.2 * total:
                continue
            out.extend(
                b
                for b in ctl_blobs(code == c, limit=12, min_n=2, img=view, static=static)
                if b.n <= 0.04 * total and b.w <= 300 and b.h <= 300
            )
            if len(out) >= 80:
                break
        return out

    def _match(self, objs, u):
        t, cand = self.t, {}
        gx, gy, pk = self.shift
        known_shift = pk >= CTL_SHIFT_MIN
        for i, tr in enumerate(self.tracks):
            for j, b in enumerate(objs):
                r = b.n / max(1, tr["n"])
                if 0.5 <= r <= 2.0 and _near_rgb(b.rgb, tr["rgb"]):
                    d = _math.hypot(b.x - tr["x"], b.y - tr["y"])
                    if known_shift:
                        d = min(d, _math.hypot(b.x - tr["x"] - gx, b.y - tr["y"] - gy))
                    if d <= CTL_TRACK_R:
                        cand.setdefault(i, []).append((d, j))
        pairs = []
        for i, lst in cand.items():
            lst.sort()
            pairs.extend((d, i, j) for d, j in lst)
        pairs.sort()
        ti, oj = set(), set()
        matched = []
        for d, i, j in pairs:
            if i in ti or j in oj:
                continue
            ti.add(i)
            oj.add(j)
            lst = cand[i]
            amb = len(lst) > 1 and lst[1][0] < max(1.5 * lst[0][0], lst[0][0] + 15)
            matched.append((self.tracks[i], objs[j], amb))
        mv = [(b.x, b.y, b.x - tr["x"], b.y - tr["y"], max(b.w, b.h)) for tr, b, amb in matched if not b.static]
        mv = _np.array(mv, _np.float32).reshape(-1, 5)
        for tr, b, amb in matched:
            if not amb and known_shift:
                dx, dy = b.x - tr["x"], b.y - tr["y"]
                rx, ry = dx - gx, dy - gy
                shared = False
                m = _math.hypot(dx, dy)
                if m >= 4 and len(mv) > 2:
                    far = _np.hypot(mv[:, 0] - b.x, mv[:, 1] - b.y) > _np.maximum(
                        120.0, 0.75 * (mv[:, 4] + max(b.w, b.h))
                    )
                    same = _np.hypot(mv[:, 2] - dx, mv[:, 3] - dy) <= max(5.0, 0.25 * m)
                    shared = int((far & same).sum()) >= 2
                tr["hist"].append((u[0], u[1], rx, ry, self.u_prev[0], self.u_prev[1], shared))
                if u != (0.0, 0.0) and rx * u[0] + ry * u[1] >= 3:
                    tr["mt"] = t
            update_motion(tr, b, t, amb)
            tr.update(x=b.x, y=b.y, n=b.n, rgb=b.rgb, blob=b, seen=t)
        pr = self.prior
        for j, b in enumerate(objs):
            if j in oj:
                continue
            known = pr is not None and _near_rgb(b.rgb, pr[0]) and 0.5 <= b.n / max(1, pr[1]) <= 2.0
            self.tracks.append(
                {
                    "x": b.x,
                    "y": b.y,
                    "n": b.n,
                    "rgb": b.rgb,
                    "blob": b,
                    "seen": t,
                    "known": known,
                    "hist": _collections.deque(maxlen=24),
                    "mt": -1e9,
                }
            )
        self.tracks = [tr for tr in self.tracks if t - tr["seen"] <= 1.0][-150:]

    @staticmethod
    def _fit(h):
        hl = list(h)
        n = len(hl)
        best = (0.0, 0.0)
        for k in (0, 4):
            mux = sum(s[k] for s in hl) / n
            muy = sum(s[k + 1] for s in hl) / n
            mdx = sum(s[2] for s in hl) / n
            mdy = sum(s[3] for s in hl) / n
            cov = vu = vd = 0.0
            for s in hl:
                ax, ay, bx, by = s[k] - mux, s[k + 1] - muy, s[2] - mdx, s[3] - mdy
                cov += ax * bx + ay * by
                vu += ax * ax + ay * ay
                vd += bx * bx + by * by
            if vu >= 0.5 and vd >= 1e-6 and cov / _math.sqrt(vu * vd) > best[0]:
                r = cov / _math.sqrt(vu * vd)
                best = (r, cov / vu)
        if n >= 4:
            dvx = [hl[i][2] - hl[i - 1][2] for i in range(1, n)]
            dvy = [hl[i][3] - hl[i - 1][3] for i in range(1, n)]
            m = len(dvx)
            for k in (0, 4):
                mux = sum(hl[i][k] for i in range(1, n)) / m
                muy = sum(hl[i][k + 1] for i in range(1, n)) / m
                mdx = sum(dvx) / m
                mdy = sum(dvy) / m
                cov = vu = vd = 0.0
                for idx, i in enumerate(range(1, n)):
                    ax, ay = hl[i][k] - mux, hl[i][k + 1] - muy
                    bx, by = dvx[idx] - mdx, dvy[idx] - mdy
                    cov += ax * bx + ay * by
                    vu += ax * ax + ay * ay
                    vd += bx * bx + by * by
                if vu >= 0.5 and vd >= 1e-6:
                    r = 0.96 * (cov / _math.sqrt(vu * vd))
                    gain = max(abs(cov / vu), _math.sqrt(vd / m))
                    if r > best[0]:
                        best = (r, gain)
        return best

    def me_track(self):
        if self._me[0] == self.t:
            return self._me[1]
        best = None
        scrolls = sum(1 for g in self.ghist if g[2] or g[3])
        if not self.follow and (self.follow_known or scrolls < 2):
            cands = []
            for tr in self.tracks:
                h, kn, b = tr["hist"], tr["known"], tr["blob"]
                tr["r"] = 0.0
                min_n_obs = 4 if kn else 6
                if (
                    tr["seen"] != self.t
                    or b.static
                    or len(h) < min_n_obs
                    or _key_events(h) < (1 if kn else 2)
                    or _responses(h) < (1 if kn else 2)
                    or not _sprite(b)
                    or _worldly(h)
                ):
                    continue
                r, gain = self._fit(h)
                tr["r"] = r
                req_r = (CTL_ME_R - 0.1) if kn else (0.85 if len(h) < CTL_ME_N else CTL_ME_R)
                req_ev = 1 if kn else (2 if len(h) < CTL_ME_N else CTL_ME_EV)
                if r >= req_r and _key_events(h) >= req_ev and gain >= 2.0:
                    cands.append(tr)
            if cands:
                best = max(cands, key=lambda tr: tr["r"])
                near = [tr for tr in cands if _math.hypot(tr["x"] - best["x"], tr["y"] - best["y"]) < 60]
                best = max(near, key=lambda tr: tr["n"])
                self.prior = (best["rgb"], best["n"])
            else:
                last = self.me_ref
                if (
                    last is not None
                    and self.t - last["seen"] <= 0.6
                    and not last["blob"].static
                    and _sprite(last["blob"])
                    and not _worldly(last["hist"])
                    and any(tr is last for tr in self.tracks)
                ):
                    h = last["hist"]
                    if _key_events(h) < CTL_ME_EV or self._fit(h)[0] >= 0.3:
                        best = last
        self.me_ref = best
        self._me = (self.t, best)
        return best

    def me(self):
        tr = self.me_track()
        return tr["blob"] if tr is not None else None

    def describe(self) -> str:
        tr = self.me_track()
        if tr is not None:
            b = tr["blob"]
            return (
                f'  player (its motion followed your movement keys over {len(tr["hist"])} observations): {b!r} '
                f"rgb({b.r},{b.g},{b.b}) = s.me()"
            )
        if self.moves < 8:
            return "  player: not identified yet (s.me() is None until movement keys have moved it)"
        if self.follow:
            return (
                "  player: the scene scrolls against your movement keys, so the camera follows the player, who "
                "keeps its place on screen (usually near the middle; s.me() is None: steer by the scene)"
            )
        return "  player: no object followed the movement keys (s.me() is None; find it by colour)"


def ctl_palette(cur, prev=None, k=9, tracker=None) -> str:
    h, w, _ = cur.shape
    static = tracker.static_mask() if tracker is not None else None
    q = (cur >> 5).astype(_np.int32)
    code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
    counts = _np.bincount(code.ravel(), minlength=512)
    total = float(h * w)
    lines, shown, bg = [], 0, None
    for c in _np.argsort(-counts, kind="stable"):
        nc = counts[c]
        if nc < max(4, total * 0.0002) or shown >= k:
            break
        mask = code == c
        r, g, b = (int(v) for v in cur[mask].mean(0))
        share = nc / total
        if not lines and share >= 0.25:
            lines.append(f"  background ({r},{g},{b}) {share:.0%}")
            bg = (r, g, b)
            continue
        if bg is not None and max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) < CTL_TOL:
            continue
        bl = ctl_blobs(mask, limit=999, min_n=2, static=static)
        if not bl:
            continue
        shown += 1
        more = f" (+{len(bl) - 6} more)" if len(bl) > 6 else ""
        lines.append(f"  ({r},{g},{b}) {100 * share:.1f}%: " + " ".join(map(repr, bl[:6])) + more)
    if prev is not None and prev.shape == cur.shape:
        mv = ctl_blobs(_np.abs(cur - prev).max(-1) > CTL_TOL, limit=6, min_n=2)
        lines.append("  moving now: " + (" ".join(map(repr, mv)) if mv else "nothing"))
    if tracker is not None:
        lines.append(tracker.describe())
    return "\n".join(lines)


def ctl_motion_mask(current, previous, tolerance):
    moving = _np.abs(current[..., 0] - previous[..., 0]) > tolerance
    for band in (1, 2):
        moving |= _np.abs(current[..., band] - previous[..., band]) > tolerance
    return moving


class CtlState:
    """State object handed to synthesized `control(s)` functions."""

    def __init__(self, cur, prev, mem, t, n, last, tracker=None):
        self._cur, self._prev, self._cache = cur, prev, {}
        self.mem, self.t, self.n, self.last = mem, t, n, last
        self.W = self.H = self.width = self.height = 1000
        self.seen = {}
        self._tracker = tracker if tracker is not None and tracker.view is cur else None
        self._static = self._tracker.static_mask() if self._tracker is not None else None
        sh = self._tracker.shift if self._tracker is not None else (0.0, 0.0, 0.0)
        self.shift = (int(round(sh[0])), int(round(sh[1]))) if sh[2] >= CTL_SHIFT_MIN else (0, 0)
        self.camera_follow = bool(self._tracker.follow) if self._tracker is not None else False

    def find(self, rgb, *args, tol=CTL_TOL, min_n=1):
        if isinstance(rgb, (int, float)) and len(args) >= 2:
            rgb_t = (int(rgb), int(args[0]), int(args[1]))
            rest = args[2:]
        else:
            rgb_t = tuple(int(v) for v in list(rgb)[:3])
            rest = args
        if len(rest) >= 1:
            tol = rest[0]
        if len(rest) >= 2:
            min_n = rest[1]
        tol_i, min_n_i = int(tol), int(min_n)
        key = ("f", rgb_t, tol_i, min_n_i)
        if key not in self._cache:
            d = _np.abs(self._cur - _np.array(key[1], dtype=_np.int16)).max(-1)
            self._cache[key] = ctl_blobs(d <= tol_i, min_n=min_n_i, img=self._cur, static=self._static)
        if len(self.seen) < 12:
            self.seen[("find", key[1], key[2])] = self._cache[key]
        return list(self._cache[key])

    def moving(self, tol=CTL_TOL, min_n=1):
        key = ("m", int(tol), int(min_n))
        if key not in self._cache:
            if self._prev is None or self._prev.shape != self._cur.shape:
                self._cache[key] = []
            else:
                self._cache[key] = ctl_blobs(
                    ctl_motion_mask(self._cur, self._prev, tol), min_n=min_n, img=self._cur, static=self._static
                )
        if len(self.seen) < 12:
            self.seen[("moving", key[1])] = self._cache[key]
        return list(self._cache[key])

    def me(self):
        if "me" not in self._cache:
            self._cache["me"] = self._tracker.me() if self._tracker is not None else None
        if len(self.seen) < 12:
            b = self._cache["me"]
            self.seen[("me",)] = [b] if b is not None else []
        return self._cache["me"]

    @staticmethod
    def _xy(a):
        return (a.x, a.y) if isinstance(a, Blob) else (float(a[0]), float(a[1]))

    def dist(self, a, b):
        (ax, ay), (bx, by) = self._xy(a), self._xy(b)
        return _math.hypot(ax - bx, ay - by)

    def nearest(self, blobs, x, y=None):
        p = self._xy(x) if y is None else (float(x), float(y))
        blobs = [b for b in (blobs or []) if isinstance(b, Blob)]
        return min(blobs, key=lambda b: (b.x - p[0]) ** 2 + (b.y - p[1]) ** 2) if blobs else None

    def lead(self, blob, seconds=0.2):
        return lead(self, blob, seconds)

    def pixel(self, x, y=None):
        if y is None:
            x, y = self._xy(x)
        h, w, _ = self._cur.shape
        px = int(min(w - 1, max(0, float(x) * w / 1000.0)))
        py = int(min(h - 1, max(0, float(y) * h / 1000.0)))
        return tuple(int(v) for v in self._cur[py, px])

    def template(self, x, y, w=48, h=48, thresh=0.58, limit=8):
        key = ("tpl", int(x), int(y), int(w), int(h), round(float(thresh), 2))
        if key in self._cache:
            return list(self._cache[key])
        ih, iw, _ = self._cur.shape
        pw = max(4, min(28, int(round(w * iw / 1000.0))))
        ph = max(4, min(28, int(round(h * ih / 1000.0))))
        mkey = ("_tpl_patch", int(x), int(y), int(w), int(h))
        tpl = self.mem.get(mkey)

        def _smooth(arr):
            g = _gray(arr).astype(_np.float32)
            if g.shape[0] >= 4 and g.shape[1] >= 4:
                return 0.25 * (g[:-1, :-1] + g[:-1, 1:] + g[1:, :-1] + g[1:, 1:])
            return g

        gray = _smooth(self._cur)
        if tpl is None:
            ref_img = self.mem.get("_plan_view")
            if ref_img is None or ref_img.shape != self._cur.shape:
                ref_img = self._cur
            ref_gray = _smooth(ref_img)
            rh, rw = ref_gray.shape
            cx = int(min(rw - pw // 2 - 1, max(pw // 2, round(x * rw / 1000.0))))
            cy = int(min(rh - ph // 2 - 1, max(ph // 2, round(y * rh / 1000.0))))
            patch = ref_gray[cy - ph // 2 : cy - ph // 2 + ph, cx - pw // 2 : cx - pw // 2 + pw]
            if patch.shape != (ph, pw) or float(patch.std()) < 3.0:
                self._cache[key] = []
                return []
            tpl = patch.copy()
            self.mem[mkey] = tpl
        th, tw = tpl.shape
        gh, gw = gray.shape
        if gh < th or gw < tw:
            self._cache[key] = []
            return []
        t0 = tpl - float(tpl.mean())
        tnorm = float(_np.sqrt((t0 * t0).sum()))
        if tnorm < 1e-3:
            self._cache[key] = []
            return []
        fh, fw = gh, gw
        t_pad = _np.zeros((fh, fw), dtype=_np.float32)
        t_pad[:th, :tw] = t0
        num_full = _np.fft.irfft2(_np.fft.rfft2(gray) * _np.conj(_np.fft.rfft2(t_pad)), s=(fh, fw))
        num = num_full[: fh - th + 1, : fw - tw + 1]
        s1 = _np.zeros((fh + 1, fw + 1), dtype=_np.float64)
        s2 = _np.zeros((fh + 1, fw + 1), dtype=_np.float64)
        s1[1:, 1:] = _np.cumsum(_np.cumsum(gray, axis=0), axis=1)
        s2[1:, 1:] = _np.cumsum(_np.cumsum(gray * gray, axis=0), axis=1)
        win_sum = s1[th:, tw:] - s1[:-th, tw:] - s1[th:, :-tw] + s1[:-th, :-tw]
        win_sq = s2[th:, tw:] - s2[:-th, tw:] - s2[th:, :-tw] + s2[:-th, :-tw]
        area_t = float(th * tw)
        var = _np.maximum(0.0, win_sq - (win_sum * win_sum) / area_t)
        den = _np.sqrt(var).astype(_np.float32) * tnorm + 1e-5
        corr = _np.where(var > area_t * 4.0, num / den, 0.0)
        ys, xs = _np.nonzero(corr >= thresh)
        out = []
        if len(ys):
            scores = corr[ys, xs]
            order = _np.argsort(-scores)
            gx, gy = 1000.0 / iw, 1000.0 / ih
            bw, bh = max(1, int(tw * gx)), max(1, int(th * gy))
            min_sep2 = max(12.0, 0.65 * max(bw, bh)) ** 2
            for idx in order[:120]:
                ry, rx = int(ys[idx]), int(xs[idx])
                cx_g = int((rx + tw * 0.5) * gx)
                cy_g = int((ry + th * 0.5) * gy)
                if any((b.x - cx_g) ** 2 + (b.y - cy_g) ** 2 < min_sep2 for b in out):
                    continue
                patch_rgb = self._cur[ry : min(ih, ry + th), rx : min(iw, rx + tw)].mean(axis=(0, 1))
                x0g, y0g = int(rx * gx), int(ry * gy)
                is_st = bool(
                    self._static is not None and self._static[ry : min(ih, ry + th), rx : min(iw, rx + tw)].mean() >= 0.9
                )
                out.append(
                    Blob(
                        cx_g,
                        cy_g,
                        bw,
                        bh,
                        th * tw,
                        x0g,
                        y0g,
                        x0g + bw - 1,
                        y0g + bh - 1,
                        int(patch_rgb[0]),
                        int(patch_rgb[1]),
                        int(patch_rgb[2]),
                        static=is_st,
                    )
                )
                if len(out) >= limit:
                    break
        self._cache[key] = out
        if len(self.seen) < 12:
            self.seen[("template", int(x), int(y))] = out
        return list(out)

    def projectiles(self, max_size=55, tol=CTL_TOL, min_n=1):
        key = ("proj", int(max_size), int(tol), int(min_n))
        if key not in self._cache:
            mv = self.moving(tol=tol, min_n=min_n)
            me = self.me()
            out = []
            for b in mv:
                if b.static or max(b.w, b.h) > max_size:
                    continue
                if me is not None and (b.x - me.x) ** 2 + (b.y - me.y) ** 2 <= max(36, max(me.w, me.h)) ** 2:
                    continue
                out.append(b)
            self._cache[key] = out
        if len(self.seen) < 12:
            self.seen[("projectiles",)] = self._cache[key]
        return list(self._cache[key])

    def lane_center(self, y=650, tol=28):
        key = ("lane", int(y), int(tol))
        if key in self._cache:
            return self._cache[key]
        ih, iw, _ = self._cur.shape
        py = int(min(ih - 1, max(0, y * ih / 1000.0)))
        y0, y1 = max(0, py - 3), min(ih, py + 4)
        strip = self._cur[y0:y1].mean(axis=0)
        edge_n = max(3, iw // 12)
        border = _np.concatenate([strip[:edge_n], strip[-edge_n:]], axis=0)
        bg = _np.median(border, axis=0)
        road_mask = (_np.abs(strip - bg).max(axis=1) > tol).astype(_np.int8)
        padded = _np.concatenate(([0], road_mask, [0]))
        diff = _np.diff(padded)
        starts = _np.flatnonzero(diff == 1)
        ends = _np.flatnonzero(diff == -1)
        res = None
        if len(starts):
            lens = ends - starts
            idx = int(_np.argmax(lens))
            best_len = int(lens[idx])
            if 0.06 * iw <= best_len <= 0.85 * iw:
                mid = 0.5 * (starts[idx] + ends[idx] - 1)
                res = int(round(mid * 1000.0 / max(1, iw - 1)))
        self._cache[key] = res
        return res
