"""Game-area crop detection, pixel hashing, axis-grid overlay, and controller debug overlay."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CROP = True
CROP_TOL = 20
CROP_MIN_CUT = 0.15
CROP_MIN_SIDE = 0.2
CROP_MARGIN = 0.03
UPSCALE_TO = 448
GRID_OVERLAY = True

_GRID_CACHE: dict[tuple[int, int], Image.Image] = {}


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def ctl_debug_overlay(img: Image.Image, seen: dict[Any, list[Any]] | None) -> Image.Image:
    """Draw thin color-coded bounding boxes for controller detections onto Coach NOW frame."""
    if not seen:
        return img
    im = img.copy()
    d = ImageDraw.Draw(im)
    w, h = im.size
    sx, sy = (w - 1) / 999.0, (h - 1) / 999.0
    palette = [(0, 220, 255), (255, 220, 0), (255, 140, 0), (200, 120, 255)]
    f_idx = 0
    for q, blobs in seen.items():
        if not blobs:
            continue
        kind = q[0]
        if kind == "me":
            col, tag = (0, 255, 80), "ME"
        elif kind in ("projectiles", "moving"):
            col, tag = (255, 60, 60), "P" if kind == "projectiles" else "M"
        elif kind == "template":
            col, tag = (255, 140, 0), f"T{f_idx + 1}"
            f_idx += 1
        else:
            col = palette[f_idx % len(palette)]
            tag = f"F{f_idx + 1}"
            f_idx += 1
        for b in blobs[:6]:
            x0, y0 = int(round(b.x0 * sx)), int(round(b.y0 * sy))
            x1, y1 = int(round(b.x1 * sx)), int(round(b.y1 * sy))
            d.rectangle([x0, y0, max(x0 + 2, x1), max(y0 + 2, y1)], outline=col, width=2)
            d.text((x0 + 2, max(0, y0 - 11)), tag, fill=col)
    return im


def grid_overlay(img: Image.Image) -> Image.Image:
    """Faint lines every 100 units of the 0-999 action grid with edge labels (cached per resolution)."""
    im = img.convert("RGBA")
    w, h = im.size
    layer = _GRID_CACHE.get((w, h))
    if layer is None:
        if len(_GRID_CACHE) >= 8:
            _GRID_CACHE.pop(next(iter(_GRID_CACHE)))
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        fs = max(10, min(w, h) // 45)
        font = _font(fs)
        for v in range(100, 1000, 100):
            x = round(v * (w - 1) / 999)
            y = round(v * (h - 1) / 999)
            d.line([(x, 0), (x, h)], fill=(255, 0, 255, 46), width=1)
            d.line([(0, y), (w, y)], fill=(255, 0, 255, 46), width=1)
            for tx, ty in ((x + 2, 1), (1, y + 1)):
                d.rectangle([tx - 1, ty - 1, tx + 3 * fs * 0.62, ty + fs + 1], fill=(0, 0, 0, 120))
                d.text((tx, ty), str(v), fill=(255, 255, 255, 220), font=font)
        _GRID_CACHE[(w, h)] = layer
    return Image.alpha_composite(im, layer).convert("RGB")


def small_gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L").resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0


def screen_key(small: np.ndarray) -> str:
    q = (small[::6, ::6] * 7).astype(np.uint8)
    return hashlib.md5(q.tobytes()).hexdigest()[:12]


def jpeg_of(item: Any) -> bytes | None:
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, (tuple, list)):
        for v in item:
            if isinstance(v, (bytes, bytearray)):
                return bytes(v)
    for name in ("image", "jpeg", "data"):
        v = getattr(item, name, None)
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
    return None


def content_box(frame: Image.Image) -> tuple[float, float, float, float] | None:
    """Bounding box (frame px) of everything differing from a flat page colour around the frame."""
    fw, fh = frame.size
    k = 4 if min(fw, fh) >= 400 else 1
    a = np.asarray(frame.reduce(k) if k > 1 else frame, dtype=np.int16)
    h, w, _ = a.shape
    ring = np.concatenate(
        [
            a[:2].reshape(-1, 3),
            a[-2:].reshape(-1, 3),
            a[:, :2].reshape(-1, 3),
            a[:, -2:].reshape(-1, 3),
        ]
    )
    bg = np.median(ring, axis=0)
    if (np.abs(ring - bg).max(1) > CROP_TOL).mean() > 0.03:
        return None
    mask = np.abs(a - bg).max(2) > CROP_TOL
    rows = np.flatnonzero(mask.sum(1) >= 2)
    cols = np.flatnonzero(mask.sum(0) >= 2)
    if rows.size == 0 or cols.size == 0:
        return (fw * 0.5, fh * 0.5, fw * 0.5, fh * 0.5)
    sx, sy = fw / w, fh / h
    return (cols[0] * sx, rows[0] * sy, (cols[-1] + 1) * sx, (rows[-1] + 1) * sy)
