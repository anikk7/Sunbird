"""The develop pipeline: scene-linear RAW -> finished display image.

Every adjustment that a mask can touch is evaluated as a per-pixel *parameter map*
(global value + sum of mask alpha * mask value), so any number of masks costs one pass.
"""
from __future__ import annotations

import copy

import cv2
import numpy as np

from . import depth as D, masks as M
from . import photoio, segment, tone

HSL_BANDS = ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"]
HSL_CENTERS = [0, 30, 60, 120, 180, 225, 270, 315]


def defaults() -> dict:
    return {
        "temp": 0, "tint": 0, "exposure": 0.0, "contrast": 0, "highlights": 0, "shadows": 0,
        "whites": 0, "blacks": 0, "texture": 0, "clarity": 0, "dehaze": 0, "vibrance": 0,
        "saturation": 0, "glow": 0, "sharpness": 0,
        "tone_curve": {"highlights": 0, "lights": 0, "darks": 0, "shadows": 0, "black_crush": 0},
        "calibration": {"red_hue": 0, "red_sat": 0, "green_hue": 0, "green_sat": 0,
                        "blue_hue": 0, "blue_sat": 0, "shadow_tint": 0},
        "hsl": {b: [0, 0, 0] for b in HSL_BANDS},
        "grade": {"shadows": [210, 0], "midtones": [30, 0], "highlights": [45, 0], "balance": 0},
        "detail": {"sharpen": 35, "radius": 1.0, "masking": 20, "nr_luma": 0, "nr_color": 25},
        "vignette": {"amount": 0, "midpoint": 50, "feather": 60},
        "crop": None,
        "masks": [],
    }


def normalize(P: dict | None) -> dict:
    """Fill missing keys with defaults (deep for nested dicts)."""
    D = defaults()
    if not P:
        return D
    out = copy.deepcopy(P)
    for k, v in D.items():
        if k not in out or out[k] is None and k != "crop":
            out[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(out[k], dict):
            for kk, vv in v.items():
                out[k].setdefault(kk, copy.deepcopy(vv))
    return out


class Ctx:
    """Per-render context: lazy subject matte & original luminance at any size."""

    def __init__(self, path: str, lin: np.ndarray, baseline: float, full_w: int, base_sat: float = 1.0):
        self.path, self.lin, self.baseline, self.full_w = path, lin, baseline, full_w
        self.base_sat = base_sat
        self.animals = None
        self._subj = None
        self._depth = None
        self._cache = {}

    def subject(self, H, W):
        k = ("s", H, W)
        if k not in self._cache:
            if self._subj is None:
                self._subj = segment.subject_mask(self.path, animals=self.animals)
            m = cv2.resize(self._subj, (W, H), interpolation=cv2.INTER_LINEAR)
            # Edge-aware guided refinement at render resolution eliminates feather/fur halos
            if max(H, W) >= 480:
                m = segment.refine_matte(m, self.orig_luma(H, W), radius_frac=0.008, eps=0.002)
            self._cache[k] = m
        return self._cache[k]

    def depth(self, H, W):
        k = ("d", H, W)
        if k not in self._cache:
            if self._depth is None:
                self._depth = D.depth_map(self.path)
            self._cache[k] = cv2.resize(self._depth, (W, H), interpolation=cv2.INTER_LINEAR)
        return self._cache[k]

    def depth_bg(self, H, W, feather: float = 0.55):
        fk = round(float(feather), 2)
        k = ("dbg", H, W, fk)
        if k not in self._cache:
            self._cache[k] = D.depth_bg_mask(self.depth(H, W), self.subject(H, W), feather=fk)
        return self._cache[k]

    def depth_fg(self, H, W, feather: float = 0.50):
        fk = round(float(feather), 2)
        k = ("dfg", H, W, fk)
        if k not in self._cache:
            self._cache[k] = D.depth_fg_mask(self.depth(H, W), self.subject(H, W), feather=fk)
        return self._cache[k]

    def orig_rgb(self, H, W):
        k = ("rgb", H, W)
        if k not in self._cache:
            rgb = np.clip(tone.curve(self.lin * 2 ** self.baseline), 0, 1).astype(np.float32)
            self._cache[k] = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA) if rgb.shape[:2] != (H, W) else rgb
        return self._cache[k]

    def support(self, H, W, feather: float = 0.50):
        fk = round(float(feather), 2)
        k = ("sup", H, W, fk)
        if k not in self._cache:
            self._cache[k] = D.support_mask(self.depth(H, W), self.subject(H, W), feather=fk, rgb_disp=self.orig_rgb(H, W))
        return self._cache[k]

    def orig_luma(self, H, W):
        k = ("l", H, W)
        if k not in self._cache:
            y = tone.curve(tone.luma(self.lin) * 2 ** self.baseline)
            self._cache[k] = cv2.resize(y, (W, H), interpolation=cv2.INTER_AREA) if y.shape != (H, W) else y
        return self._cache[k]

    def orig_hue_sat(self, H, W):
        """Hue (degrees) and saturation (0-1) of the unedited photo, for colour-range masks."""
        k = ("hs", H, W)
        if k not in self._cache:
            rgb = np.clip(tone.curve(self.lin * 2 ** self.baseline), 0, 1).astype(np.float32)
            if rgb.shape[:2] != (H, W):
                rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            self._cache[k] = (hsv[..., 0], hsv[..., 1])
        return self._cache[k]


# ------------------------------------------------------------------ parameter maps

def build_maps(P: dict, H: int, W: int, ctx) -> tuple[dict, np.ndarray | None]:
    maps = {k: float(P.get(k, 0) or 0) for k in M.LOCAL_KEYS}
    tint_rgb = None
    for m in P.get("masks", []):
        if not m.get("enabled", True):
            continue
        adj = {k: float(v) for k, v in (m.get("adj") or {}).items() if k in M.LOCAL_KEYS and v}
        col = m.get("color") or None
        if not adj and not (col and col.get("amount")):
            continue
        a = M.render_mask(m, H, W, ctx) * np.float32(float(m.get("opacity", 100)) / 100.0)
        for k, v in adj.items():
            maps[k] = maps[k] + a * v
        if col and col.get("amount"):
            vec = M.hue_vector(col.get("hue", 0)) * (col["amount"] / 100.0 * 0.22)
            t = a[..., None] * vec
            tint_rgb = t if tint_rgb is None else tint_rgb + t
    return maps, tint_rgb


def _f32(a):
    return np.asarray(a, dtype=np.float32)


def _nz(v) -> bool:
    return isinstance(v, np.ndarray) or abs(v) > 1e-6


def _px(v):
    return v[..., None] if isinstance(v, np.ndarray) else v


# ------------------------------------------------------------------ stages

def _noise_reduction(x, det, scale):
    nl, nc = det.get("nr_luma", 0), det.get("nr_color", 0)
    if nl <= 0 and nc <= 0:
        return x
    Y = np.maximum(tone.luma(x), 1e-6)
    if nc > 0:
        sig = nc / 100.0 * 12.0 * scale
        if sig > 0.4:
            c = x / Y[..., None]
            c = tone.gauss(c, sig)
            x = c * Y[..., None]
    if nl > 0:
        r = max(1.0, 3.0 * scale)
        Ys = np.sqrt(Y)
        eps = (nl / 100.0) ** 2 * 0.0015
        Yd = np.maximum(tone.guided_filter(Ys, Ys, r, eps), 0) ** 2
        x = x * (Yd / Y)[..., None]
    return x


def _local_nr(x, amt, scale):
    """Extra noise reduction where a mask asks for it (e.g. the out-of-focus background only)."""
    if not isinstance(amt, np.ndarray):
        if amt <= 0:
            return x
        amt = np.full(x.shape[:2], amt, np.float32)
    a = np.clip(amt / 100.0, 0, 1)
    if float(a.max()) < 0.02:
        return x
    Y = np.maximum(tone.luma(x), 1e-6)
    c = tone.gauss(x / Y[..., None], max(0.6, 10.0 * scale))
    Ys = np.sqrt(Y)
    Yd = np.maximum(tone.guided_filter(Ys, Ys, max(2.0, 6.0 * scale), 0.004), 0) ** 2
    smooth = c * Yd[..., None]
    return x + (smooth - x) * a[..., None]


def _white_balance(x, temp, tint):
    if not (_nz(temp) or _nz(tint)):
        return x
    rg = np.exp2(temp * 0.0030)
    bg = np.exp2(-temp * 0.0045)
    gg = np.exp2(-tint * 0.0030)
    n = 0.2126 * rg + 0.7152 * gg + 0.0722 * bg
    x = x.copy()
    x[..., 0] *= rg / n
    x[..., 1] *= gg / n
    x[..., 2] *= bg / n
    return x


def _dehaze(x, d):
    if not _nz(d):
        return x
    H, W = x.shape[:2]
    dark = x.min(axis=2)
    s = 256 / max(H, W)
    small = cv2.resize(dark, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA)
    small = cv2.erode(small, np.ones((7, 7), np.uint8))
    small = tone.gauss(small, 4)
    A = max(0.05, float(np.percentile(small, 99.5)))
    dk = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    k = np.clip(d / 100.0, -1, 1)
    kp = np.maximum(k, 0)
    t = np.clip(1.0 - 0.92 * kp * np.clip(dk / A, 0, 1), 0.12, 1.0)
    out = (x - A * (1 - _px(t))) / _px(t)
    kn = np.maximum(-k, 0)
    if _nz(kn) and (not isinstance(kn, np.ndarray) or kn.max() > 0):
        out = out * (1 - _px(kn) * 0.5) + A * _px(kn) * 0.5
    return np.maximum(out, 0)


def _local_tone(x, mp):
    keys = ("contrast", "highlights", "shadows", "whites", "blacks", "clarity", "texture")
    if not any(_nz(mp[k]) for k in keys):
        return x
    Y = np.maximum(tone.luma(x), 1e-6)
    L = np.log2(Y)
    s = L - tone.LOG_MID

    def _at(v, shape):
        if shape is not None and isinstance(v, np.ndarray) and v.shape != shape:
            return cv2.resize(v.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
        return v

    def tone_fn(val, shape=None):
        delta = 0.0
        if _nz(mp["shadows"]):
            ws = tone.smoothstep(1.0, -3.0, val) * (1 - 0.6 * tone.smoothstep(-6.0, -10.0, val))
            delta = delta + _at(mp["shadows"], shape) / 100.0 * 1.55 * ws
        if _nz(mp["highlights"]):
            wh = tone.smoothstep(-1.5, 2.5, val)
            delta = delta + _at(mp["highlights"], shape) / 100.0 * 1.45 * wh
        if _nz(mp["whites"]):
            delta = delta + _at(mp["whites"], shape) / 100.0 * 0.90 * tone.smoothstep(0.5, 3.0, val)
        if _nz(mp["blacks"]):
            delta = delta + _at(mp["blacks"], shape) / 100.0 * 1.30 * tone.smoothstep(-2.5, -6.5, val)
        k = _at(mp["contrast"], shape) / 100.0 * 0.45
        return val * (1.0 + k) + delta

    s2 = tone.fast_local_laplacian_tone(s, tone_fn, mp["clarity"], mp["texture"], n_samples=6, sigma_r=0.85)
    L2 = tone.LOG_MID + s2
    gain = np.exp2(np.clip(L2 - L, -8, 8)).astype(np.float32)
    return x * gain[..., None]


def _calibration(x, cal):
    """Lightroom-style Camera Calibration: primary hue & saturation shifts in scene-linear space.
    Shifting blue primary toward cyan (-15..-25) and green toward olive/emerald (+10..+20)
    yields cohesive, filmic wildlife palettes (rich amber/rufous wildlife, deep olive foliage)
    that global HSL alone cannot produce."""
    if not cal:
        return x
    rh = float(cal.get("red_hue", 0) or 0) / 100.0
    rs = float(cal.get("red_sat", 0) or 0) / 100.0
    gh = float(cal.get("green_hue", 0) or 0) / 100.0
    gs = float(cal.get("green_sat", 0) or 0) / 100.0
    bh = float(cal.get("blue_hue", 0) or 0) / 100.0
    bs = float(cal.get("blue_sat", 0) or 0) / 100.0
    st = float(cal.get("shadow_tint", 0) or 0) / 100.0
    if not any(abs(v) > 1e-4 for v in (rh, rs, gh, gs, bh, bs, st)):
        return x
    # Build a luminance-preserving chromaticity matrix where each row sums to 1 (greys stay neutral!)
    # Red primary hue+: warmer/orange (+G, -B); hue-: magenta (-G, +B)
    # Green primary hue+: emerald/teal (-R, +B); hue-: yellow-olive (+R, -B)
    # Blue primary hue-: teal/cyan (+G, -R) — classic cinema/wildlife look; hue+: violet (+R, -G)
    M = np.eye(3, dtype=np.float32)
    # Hue rotations along primary axes (column vectors = transformed primaries)
    M[:, 0] += np.array([-0.14 * rh,  0.22 * rh, -0.08 * rh], dtype=np.float32)
    M[:, 1] += np.array([-0.24 * gh,  0.04 * gh,  0.20 * gh], dtype=np.float32)
    M[:, 2] += np.array([ 0.22 * bh, -0.26 * bh,  0.04 * bh], dtype=np.float32)
    # Primary saturation boosts (pull primary away from grey = [1/3,1/3,1/3] along its own column)
    for idx, sat in ((0, rs), (1, gs), (2, bs)):
        if abs(sat) > 1e-4:
            k = 0.45 * sat
            v = np.array([-0.5, -0.5, -0.5], dtype=np.float32)
            v[idx] = 1.0
            M[:, idx] += k * v
    # Re-normalize each row to sum to 1.0 so neutral greys (R=G=B) are 100% preserved
    M = M / np.maximum(M.sum(axis=1, keepdims=True), 1e-4)
    out = np.tensordot(x, M.T, axes=1).astype(np.float32)
    if abs(st) > 1e-4:
        # Shadow tint (green/magenta balance in deep linear shadows)
        Y = np.maximum(tone.luma(out), 1e-6)
        w = (1.0 - tone.smoothstep(0.01, 0.14, Y)) * tone.smoothstep(0.0005, 0.008, Y)
        out[..., 1] *= (1.0 - 0.18 * st * w)
    return np.maximum(out, 0.0)


def _tone_curve(y, tc):
    """Parametric display-space S-curve + velvety black-point anchor (Lightroom Tone Curve).
    Preserves hue/chroma cleanly by applying luminance gain + gentle filmic contrast."""
    if not tc:
        return y
    hi = float(tc.get("highlights", 0) or 0) / 100.0
    li = float(tc.get("lights", 0) or 0) / 100.0
    dk = float(tc.get("darks", 0) or 0) / 100.0
    sh = float(tc.get("shadows", 0) or 0) / 100.0
    bc = float(tc.get("black_crush", 0) or 0) / 100.0
    if not any(abs(v) > 1e-4 for v in (hi, li, dk, sh, bc)):
        return y
    Y = np.clip(tone.luma(y), 0.0, 1.0)
    # Smooth overlapping tonal region bells anchored cleanly at 0 and 1
    w_sh = np.exp(-((Y - 0.16) / 0.13) ** 2) * tone.smoothstep(0.0, 0.06, Y)
    w_dk = np.exp(-((Y - 0.34) / 0.17) ** 2) * tone.smoothstep(0.0, 0.08, Y)
    w_li = np.exp(-((Y - 0.68) / 0.18) ** 2) * (1.0 - tone.smoothstep(0.92, 1.0, Y))
    w_hi = np.exp(-((Y - 0.86) / 0.13) ** 2) * (1.0 - tone.smoothstep(0.95, 1.0, Y))
    dY = 0.14 * sh * w_sh + 0.16 * dk * w_dk + 0.16 * li * w_li + 0.12 * hi * w_hi
    if abs(bc) > 1e-4:
        # Positive black_crush anchors the hazy logistic toe into velvety true black;
        # negative lifts blacks into matte film fade.
        toe = (1.0 - tone.smoothstep(0.0, 0.22, Y)) ** 1.5
        if bc > 0:
            dY -= bc * 0.075 * toe * tone.smoothstep(0.0, 0.04, Y + 0.015)
        else:
            dY -= bc * 0.06 * toe
    Y2 = np.clip(Y + dY, 0.0, 1.0)
    # Blend ratio-preserving luma scaling with mild per-channel curve for crisp, natural saturation
    ratio = (Y2 + 1e-4) / (Y + 1e-4)
    # Prevent extreme chroma explosion when darkening shadows
    sat_damp = np.where(ratio < 1.0, 0.75 + 0.25 * ratio, 1.0)
    y_luma = y * ratio[..., None]
    out = Y2[..., None] + (y_luma - Y2[..., None]) * sat_damp[..., None]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _hsl(y, hsl):
    vals = [hsl.get(b, [0, 0, 0]) for b in HSL_BANDS]
    if not any(any(abs(c) > 0 for c in v) for v in vals):
        return y
    hsv = cv2.cvtColor(np.clip(y, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # Protect pure blacks from hue/saturation noise blotches
    vis = tone.smoothstep(0.02, 0.12, v)
    dh = np.zeros_like(h)
    ds = np.zeros_like(h)
    dl = np.zeros_like(h)
    n = len(HSL_CENTERS)
    for i, (c, val) in enumerate(zip(HSL_CENTERS, vals)):
        if not any(val):
            continue
        prev_c = HSL_CENTERS[i - 1] - (360 if i == 0 else 0)
        next_c = HSL_CENTERS[(i + 1) % n] + (360 if i == n - 1 else 0)
        d = (h - c + 180) % 360 - 180
        w = np.where(d < 0, 1 + d / (c - prev_c), 1 - d / (next_c - c))
        w = np.clip(w, 0, 1)
        w = w * w * (3 - 2 * w) * vis
        dh += w * val[0] / 100.0 * 30.0
        ds += w * val[1] / 100.0
        dl += w * val[2] / 100.0
    hsv[..., 0] = (h + dh) % 360
    hsv[..., 1] = np.clip(s * (1 + ds), 0, 1)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    gain = np.exp2(dl * 0.75 * np.sqrt(np.clip(s, 0, 1)))
    return out * gain[..., None]


def _mask_hue_shift(y, dh_map):
    """Per-pixel hue shift from masks (degrees, -180..180). Allows shifting background foliage
    greens toward deep olive-emerald without touching green feathers on the animal."""
    if not _nz(dh_map):
        return y
    hsv = cv2.cvtColor(np.clip(y, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
    vis = tone.smoothstep(0.03, 0.12, hsv[..., 2]) * tone.smoothstep(0.04, 0.15, hsv[..., 1])
    hsv[..., 0] = (hsv[..., 0] + dh_map * vis) % 360.0
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def _saturation(y, sat, vib):
    if not (_nz(sat) or _nz(vib)):
        return y
    Y = tone.luma(y)[..., None]
    c = y - Y
    f = 1.0 + _px(sat) / 100.0
    if _nz(vib):
        mx, mn = y.max(axis=2), y.min(axis=2)
        cur = (mx - mn) / (mx + 1e-4)
        vw = 1.0 - tone.smoothstep(0.0, 0.85, cur)
        v = vib / 100.0
        f = f * (1.0 + _px(v * np.where(np.asarray(v) > 0, vw * 1.3, 1.0)))
    return Y + c * np.maximum(f, 0)


def _grade(y, g):
    zones = [(g.get("shadows", [0, 0])), (g.get("midtones", [0, 0])), (g.get("highlights", [0, 0]))]
    if not any(z[1] for z in zones):
        return y
    Y = np.clip(tone.luma(y), 0, 1)
    b = g.get("balance", 0) / 100.0
    piv = 0.5 - b * 0.3
    # CRITICAL: roll shadow tint cleanly to 0 near pure black (Y < 0.11) so deep blacks stay
    # rich velvety black instead of lifting into milky teal/blue fog!
    black_protect = tone.smoothstep(0.015, 0.12, Y)
    white_protect = 1.0 - tone.smoothstep(0.92, 1.0, Y)
    ws = (np.clip(1 - Y / piv, 0, 1) ** 1.5) * black_protect
    wh = (np.clip((Y - piv) / (1 - piv), 0, 1) ** 1.5) * white_protect
    wm = np.clip(1 - (np.clip(1 - Y / piv, 0, 1) ** 1.5) - (np.clip((Y - piv) / (1 - piv), 0, 1) ** 1.5), 0, 1) * 4 * Y * (1 - Y)
    out = y.copy()
    for (hue, sat), w in zip(zones, (ws, wm, wh)):
        if sat:
            out += w[..., None] * (M.hue_vector(hue) * sat / 100.0 * 0.20)
    return out


def _glow(y, amt):
    """Cinema-grade dual-scale highlight halation / Orton atmospheric glow.
    Works globally or locally via directional light masks."""
    if not _nz(amt):
        return y
    H, W = y.shape[:2]
    long = max(H, W)
    Y = tone.luma(y)
    # Tight highlight halation + wide atmospheric canopy bloom
    hi = y * tone.smoothstep(0.28, 0.90, Y)[..., None]
    bl_tight = tone.blur_fast(hi, 0.012 * long)
    bl_wide = tone.blur_fast(hi, 0.040 * long)
    bl = 0.45 * bl_tight + 0.55 * bl_wide
    # Protect dark subjects/silhouettes so bright background bloom never bleeds milky grey fog over dark plumage
    dark_protect = tone.smoothstep(0.08, 0.34, Y)[..., None]
    k = np.clip(_px(amt) / 100.0, 0, 1.5) * 0.72
    return 1 - (1 - y) * (1 - np.clip(bl * k * dark_protect, 0, 1))


def _crop(y, crop):
    H, W = y.shape[:2]
    cx, cy = (crop["x"] + crop["w"] / 2) * W, (crop["y"] + crop["h"] / 2) * H
    cw, ch = max(4, int(round(crop["w"] * W))), max(4, int(round(crop["h"] * H)))
    Mx = cv2.getRotationMatrix2D((cx, cy), float(crop.get("angle", 0) or 0), 1.0)
    Mx[0, 2] += cw / 2 - cx
    Mx[1, 2] += ch / 2 - cy
    return cv2.warpAffine(y, Mx, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def crop_rect_px(crop, H, W):
    return crop["x"] * W, crop["y"] * H, crop["w"] * W, crop["h"] * H


def _vignette(y, vg):
    amt = vg.get("amount", 0)
    if not amt:
        return y
    H, W = y.shape[:2]
    yy, xx = np.ogrid[0:H, 0:W]
    nx = (xx - W / 2) / (W / 2)
    ny = (yy - H / 2) / (H / 2)
    d = np.sqrt(nx * nx + ny * ny).astype(np.float32)
    start = 0.35 + vg.get("midpoint", 50) / 100.0 * 0.85
    width = 0.15 + vg.get("feather", 50) / 100.0 * 0.9
    f = tone.smoothstep(start - width * 0.5, start + width * 0.5, d)[..., None]
    a = amt / 100.0
    if a < 0:
        return y * (1 + a * 0.85 * f)
    return y + a * 0.9 * f * (1 - y)


def _sharpen(y, amt, det, scale):
    if not isinstance(amt, np.ndarray) and amt <= 0:
        return y
    r = float(det.get("radius", 1.0)) * max(scale, 0.35)
    Y = tone.luma(y)
    detail = Y - tone.gauss(Y, max(0.5, r))
    # Suppress sharpening in deep noisy shadows & specular white rims (halo-free crisp feathers)
    lum_gate = tone.smoothstep(0.04, 0.14, Y) * (1.0 - 0.65 * tone.smoothstep(0.88, 0.98, Y))
    k = np.maximum(amt, 0) / 100.0 * 1.45 * min(1.0, scale * 1.5 + 0.25) * lum_gate
    msk = det.get("masking", 0)
    if msk > 0:
        Yb = tone.gauss(Y, 1.0)
        g = cv2.magnitude(cv2.Sobel(Yb, cv2.CV_32F, 1, 0), cv2.Sobel(Yb, cv2.CV_32F, 0, 1))
        t = msk / 100.0 * 0.25
        k = k * tone.smoothstep(t * 0.5, t * 1.5 + 1e-3, g)
    # Soft-clamp detail impulse so high-contrast edges never form white crunchy halos
    imp = np.tanh(detail * 8.0) / 8.0
    return y + (np.clip(k, 0, 4) * imp)[..., None]


# ------------------------------------------------------------------ main entry

def render(lin: np.ndarray, P: dict, ctx: Ctx, apply_crop: bool = True) -> np.ndarray:
    """Return a float32 display-referred RGB image in [0,1]."""
    P = normalize(P)
    H, W = lin.shape[:2]
    scale = W / max(1, ctx.full_w)            # this render vs full-res pixels
    if ctx.animals != P.get("_animals"):
        ctx._subj = None
        ctx._cache.clear()
        ctx.animals = P.get("_animals")
    mp, tint_rgb = build_maps(P, H, W, ctx)
    # At 24 MP a single plane takes 98 MB. Release intermediates as soon
    # as the final operation needing them finishes.
    ctx._cache.clear()
    det = P["detail"]

    f = _f32
    x = f(_noise_reduction(lin, det, scale))
    if _nz(mp.get("noise", 0)):
        x = f(_local_nr(x, mp["noise"], scale))
    mp.pop("noise",None)
    x = f(_white_balance(x, mp.pop("temp"), mp.pop("tint")))
    x = f(_calibration(x, P.get("calibration")))
    ev = ctx.baseline + mp.pop("exposure")
    x = f(x * (np.exp2(ev)[..., None] if isinstance(ev, np.ndarray) else 2.0 ** ev))
    del ev
    x = f(_dehaze(x, mp.pop("dehaze")))
    x = f(_local_tone(x, mp))
    mp = {key:mp[key] for key in ("hue_shift","saturation","vibrance","glow","sharpness")}
    y = tone.curve(x)
    del x
    y = f(_tone_curve(y, P.get("tone_curve")))
    if abs(ctx.base_sat - 1) > 0.01:
        Yd = tone.luma(y)[..., None]
        y = f(Yd + (y - Yd) * np.float32(ctx.base_sat))
    y = f(_hsl(y, P["hsl"]))
    if _nz(mp.get("hue_shift", 0)):
        y = f(_mask_hue_shift(y, mp["hue_shift"]))
    mp.pop("hue_shift")
    y = f(_saturation(y, mp.pop("saturation"), mp.pop("vibrance")))
    y = f(_grade(y, P["grade"]))
    if tint_rgb is not None:
        y = f(y + tint_rgb * (tone.smoothstep(0.03, 0.45, tone.luma(y)))[..., None])
    y = f(_glow(np.clip(y, 0, 1), mp["glow"]))
    sh = det.get("sharpen", 0) + mp["sharpness"]
    if apply_crop and P.get("crop"):
        y = _crop(y, P["crop"])
        if isinstance(sh, np.ndarray):
            sh = _crop(sh.astype(np.float32), P["crop"])
    y = f(_vignette(y, P["vignette"]))
    y = f(_sharpen(y, sh, det, scale))
    return np.clip(y, 0, 1).astype(np.float32)


def to_u8(y: np.ndarray) -> np.ndarray:
    return (np.clip(y, 0, 1) * 255 + 0.5).astype(np.uint8)


def make_ctx(path: str, lin: np.ndarray) -> Ctx:
    full_w = _full_width(path)
    b = photoio.baseline(path)
    return Ctx(path, lin, b["baseline"], full_w, b["sat"])


_fw_cache: dict = {}


def _full_width(path: str) -> int:
    if path not in _fw_cache:
        if photoio.is_raw(path):
            import rawpy
            with rawpy.imread(path) as r:
                s = r.sizes
                w, h = s.width, s.height
                _fw_cache[path] = h if s.flip in (5, 6) else w
        else:
            from PIL import Image, ImageOps
            with Image.open(path) as im:
                _fw_cache[path] = ImageOps.exif_transpose(im).size[0]
    return _fw_cache[path]


def render_path(path: str, P: dict, size: int | None, apply_crop: bool = True) -> np.ndarray:
    lin = photoio.load_linear(path, size)
    return render(lin, P, make_ctx(path, lin), apply_crop)
