"""Mask rendering: subject/background (AI), radial, linear, brush, with refinements."""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import tone

# Adjustments a mask can carry. All are additive on top of the global values.
LOCAL_KEYS = ["exposure", "contrast", "highlights", "shadows", "whites", "blacks", "temp", "tint",
              "saturation", "vibrance", "hue_shift", "clarity", "texture", "dehaze", "sharpness", "glow", "noise"]

MASK_TYPES = ["subject", "support", "background", "depth_bg", "depth_fg", "radial", "linear", "brush", "luminance"]


def hue_vector(hue_deg: float) -> np.ndarray:
    """Zero-luma chroma direction for a hue (display RGB)."""
    h = (hue_deg % 360) / 60.0
    c, x = 1.0, 1.0 - abs(h % 2 - 1)
    rgb = [(c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x)][int(h) % 6]
    v = np.array(rgb, np.float32)
    v -= v @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    n = np.abs(v).max()
    return v / (n + 1e-6)


def new_mask(kind: str, **kw) -> dict:
    m = {"id": kw.pop("id", f"m{np.random.randint(1e6)}"), "name": kw.pop("name", kind.title()),
         "type": kind, "enabled": True, "invert": False, "opacity": 100, "feather": 50,
         "expand": 0, "intersect": None, "range": None, "adj": {}, "color": None}
    if kind == "radial":
        m["geom"] = {"cx": 0.5, "cy": 0.5, "rx": 0.25, "ry": 0.3, "angle": 0}
    elif kind == "linear":
        m["geom"] = {"x1": 0.5, "y1": 0.0, "x2": 0.5, "y2": 0.4}
    elif kind == "brush":
        m["geom"] = {"strokes": []}
    elif kind == "luminance":
        m["range"] = {"lo": 60, "hi": 100, "soft": 15}
    m.update(kw)
    return m


def _subject_alpha(ctx, mask, H, W) -> np.ndarray:
    a = ctx.subject(H, W)
    exp = float(mask.get("expand", 0) or 0)
    if abs(exp) >= 1:
        r = max(1, int(abs(exp) / 100 * 0.025 * max(H, W)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        a = cv2.dilate(a, k) if exp > 0 else cv2.erode(a, k)
    f = float(mask.get("feather", 35) or 0)
    if f > 0:
        # Edge-aware guided-filter matting already softens feather edges accurately;
        # keep Gaussian feather tight so local edits never bleed halos into the background.
        a = tone.gauss(a, f / 100 * 0.0022 * max(H, W))
    return a


def render_mask(mask: dict, H: int, W: int, ctx) -> np.ndarray:
    kind = mask.get("type")
    g = mask.get("geom") or {}
    feather = float(mask.get("feather", 50) or 0) / 100.0
    if kind == "subject":
        a = _subject_alpha(ctx, mask, H, W)
    elif kind == "support":
        a = ctx.support(H, W, feather)
    elif kind == "background":
        a = 1.0 - _subject_alpha(ctx, mask, H, W)
    elif kind == "depth_bg":
        a = ctx.depth_bg(H, W, feather)
    elif kind == "depth_fg":
        a = ctx.depth_fg(H, W, feather)
    elif kind == "radial":
        cx, cy = g.get("cx", .5) * W, g.get("cy", .5) * H
        rx, ry = max(1.0, g.get("rx", .25) * W), max(1.0, g.get("ry", .25) * H)
        ang = math.radians(g.get("angle", 0))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        dx, dy = xx - cx, yy - cy
        ca, sa = math.cos(ang), math.sin(ang)
        u = (dx * ca + dy * sa) / rx
        v = (-dx * sa + dy * ca) / ry
        d = np.sqrt(u * u + v * v)
        inner = 1.0 - max(0.02, feather)
        a = 1.0 - tone.smoothstep(inner, 1.0, d)
    elif kind == "linear":
        x1, y1 = g.get("x1", .5) * W, g.get("y1", 0) * H
        x2, y2 = g.get("x2", .5) * W, g.get("y2", .4) * H
        vx, vy = x2 - x1, y2 - y1
        ll = vx * vx + vy * vy + 1e-6
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        t = ((xx - x1) * vx + (yy - y1) * vy) / ll
        a = 1.0 - tone.smoothstep(0.0, 1.0, t)
    elif kind == "brush":
        a = np.zeros((H, W), np.float32)
        for st in g.get("strokes", []):
            pts = np.array(st.get("pts", []), np.float32)
            if len(pts) == 0:
                continue
            pts = (pts * [W, H]).astype(np.int32)
            r = max(1, int(st.get("size", 0.03) * W))
            layer = np.zeros((H, W), np.float32)
            if len(pts) > 1:
                cv2.polylines(layer, [pts], False, 1.0, thickness=2 * r, lineType=cv2.LINE_AA)
            for p in pts:
                cv2.circle(layer, (int(p[0]), int(p[1])), r, 1.0, -1, lineType=cv2.LINE_AA)
            sf = st.get("feather", 50) / 100.0 * r * 0.6
            if sf > 0.5:
                layer = tone.gauss(layer, sf)
            flow = st.get("flow", 100) / 100.0
            if st.get("erase"):
                a *= 1.0 - layer * flow
            else:
                a = np.maximum(a, layer * flow)
    elif kind == "luminance":
        a = np.ones((H, W), np.float32)
    else:
        a = np.zeros((H, W), np.float32)

    if mask.get("invert"):
        a = 1.0 - a

    rng = mask.get("range")
    if rng:
        # measure brightness on a slightly smoothed image and soften the selection, so a bright patch is
        # taken whole (no outlined rims) and the range never draws edges (Lightroom's "smoothness")
        lum = tone.gauss(ctx.orig_luma(H, W), max(1.0, 0.004 * max(H, W))) * 100.0
        soft = max(1.0, float(rng.get("soft", 10)))
        lo, hi = float(rng.get("lo", 0)), float(rng.get("hi", 100))
        r = tone.smoothstep(lo - soft, lo + 0.01, lum) * (1.0 - tone.smoothstep(hi - 0.01, hi + soft, lum))
        if lo <= 0:
            r = 1.0 - tone.smoothstep(hi - 0.01, hi + soft, lum)
        if hi >= 100:
            r = tone.smoothstep(lo - soft, lo + 0.01, lum) if lo > 0 else np.ones_like(lum)
        r = tone.gauss(r.astype(np.float32), max(1.0, 0.006 * max(H, W)))
        a = a * r

    hr = mask.get("hue_range")   # colour range: {"hue": deg, "width": deg, "min_sat": 0-1}
    if hr and hasattr(ctx, "orig_hue_sat"):
        hue, sat = ctx.orig_hue_sat(H, W)
        c, wdt = float(hr.get("hue", 0)) % 360, max(5.0, float(hr.get("width", 30)))
        d = np.abs((hue - c + 180) % 360 - 180)
        r = 1.0 - tone.smoothstep(wdt * 0.5, wdt * 0.5 + max(6.0, wdt * 0.35), d)
        ms = float(hr.get("min_sat", 0.12))
        r = r * tone.smoothstep(ms * 0.6, ms + 0.04, sat)
        a = a * tone.gauss(r.astype(np.float32), 1.2)

    inter = mask.get("intersect")
    if inter == "subject":
        a = a * ctx.subject(H, W)
    elif inter == "support":
        a = a * ctx.support(H, W, 0.50)
    elif inter == "background":
        a = a * (1.0 - ctx.subject(H, W))
    elif inter == "depth_bg":
        a = a * ctx.depth_bg(H, W, 0.55)
    elif inter == "depth_fg":
        a = a * ctx.depth_fg(H, W, 0.50)
    return np.clip(a, 0, 1).astype(np.float32)
