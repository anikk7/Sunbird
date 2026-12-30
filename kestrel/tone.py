"""Tone-curve and filtering primitives shared by the pipeline, auto-edit and culling."""
from __future__ import annotations

import cv2
import numpy as np

MID_GREY = 0.18
LOG_MID = float(np.log2(MID_GREY))
_LN_B = float(np.log(0.46 / 0.54))   # display mid-grey ~0.46 (sRGB-encoded)


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def _slope(s):
    return 0.45 + 0.45 / (1.0 + np.exp(-1.5 * s))


def curve(x: np.ndarray) -> np.ndarray:
    """Scene-linear -> display (sRGB-encoded) filmic curve.

    A logistic in log-exposure with a long, gentle toe and a soft highlight
    shoulder (~5 stops of headroom above mid-grey before reaching white)."""
    s = np.log2(np.maximum(x, 1e-7) * (1.0 / MID_GREY))
    arg = _slope(s) * s + _LN_B
    return (1.0 / (1.0 + np.exp(-arg))).astype(np.float32)


_S_LUT = np.linspace(-16, 10, 26001, dtype=np.float64)
_Y_LUT = 1.0 / (1.0 + np.exp(-(_slope(_S_LUT) * _S_LUT + _LN_B)))


def display_to_scene(y: np.ndarray) -> np.ndarray:
    """Inverse of `curve`: lets JPEG/PNG sources render unchanged at default settings."""
    s = np.interp(np.clip(y, 0, 1).ravel(), _Y_LUT, _S_LUT).reshape(y.shape)
    return (MID_GREY * np.exp2(s)).astype(np.float32)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def box(img: np.ndarray, r: int) -> np.ndarray:
    r = max(1, int(r))
    return cv2.boxFilter(img, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(I: np.ndarray, p: np.ndarray, r: float, eps: float, sub: int = 1) -> np.ndarray:
    """Self/cross guided filter (He et al.), with optional subsampling for speed (fast GF)."""
    h, w = I.shape[:2]
    if sub > 1:
        Is = cv2.resize(I, (max(1, w // sub), max(1, h // sub)), interpolation=cv2.INTER_AREA)
        ps = Is if p is I else cv2.resize(p, (Is.shape[1], Is.shape[0]), interpolation=cv2.INTER_AREA)
        rs = max(1, int(round(r / sub)))
    else:
        Is, ps, rs = I, p, max(1, int(round(r)))
    mI = box(Is, rs)
    mp = mI if ps is Is else box(ps, rs)
    cIp = box(Is * ps, rs) - mI * mp
    vI = box(Is * Is, rs) - mI * mI
    a = cIp / (vI + eps)
    b = mp - a * mI
    ma, mb = box(a, rs), box(b, rs)
    if sub > 1:
        ma = cv2.resize(ma, (w, h), interpolation=cv2.INTER_LINEAR)
        mb = cv2.resize(mb, (w, h), interpolation=cv2.INTER_LINEAR)
    return ma * I + mb


def gauss(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05:
        return img
    return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def blur_fast(img: np.ndarray, sigma: float) -> np.ndarray:
    """Large gaussian approximated by downsample-blur-upsample."""
    h, w = img.shape[:2]
    if sigma < 8:
        return gauss(img, sigma)
    f = int(min(8, sigma // 4))
    small = cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    small = gauss(small, sigma / f)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _gauss_pyr(img: np.ndarray, levels: int) -> list[np.ndarray]:
    gp = [img]
    cur = img
    for _ in range(levels - 1):
        if min(cur.shape[:2]) <= 8:
            break
        cur = cv2.pyrDown(cur)
        gp.append(cur)
    return gp


def _lap_pyr(img: np.ndarray, levels: int) -> list[np.ndarray]:
    gp = _gauss_pyr(img, levels)
    lp = []
    for i in range(len(gp) - 1):
        up = cv2.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
        lp.append(gp[i] - up)
    lp.append(gp[-1])
    return lp


def _collapse_lap(lp: list[np.ndarray]) -> np.ndarray:
    cur = lp[-1]
    for i in range(len(lp) - 2, -1, -1):
        up = cv2.pyrUp(cur, dstsize=(lp[i].shape[1], lp[i].shape[0]))
        cur = up + lp[i]
    return cur


def fast_local_laplacian_tone(
    s: np.ndarray,
    tone_fn,
    clarity_map,
    texture_map,
    n_samples: int = 6,
    sigma_r: float = 0.85,
) -> np.ndarray:
    """Fast Local Laplacian Filter (Aubry et al. / Lightroom Classic architecture) in log2-exposure space.

    Applies smooth tonal remapping (`tone_fn`: highlights/shadows/whites/blacks/contrast) and
    multi-scale edge-aware detail (`clarity`, `texture`) with ZERO bright/dark edge halos
    even across extreme high-contrast boundaries (e.g. dark branches against bright sky).
    """
    H, W = s.shape[:2]
    long = max(H, W)
    # Build up to 6 pyramid levels (covering fine texture up to ~64px broad local contrast)
    levels = int(np.clip(round(np.log2(max(32, long)) - 4), 4, 6))
    gp = _gauss_pyr(s.astype(np.float32), levels)
    L_n = len(gp)

    lo = float(np.percentile(s, 0.5))
    hi = float(np.percentile(s, 99.5))
    if hi - lo < 0.25:
        return tone_fn(s, None).astype(np.float32)

    refs = np.linspace(lo, hi, n_samples, dtype=np.float32)
    step = float(refs[1] - refs[0]) + 1e-6

    # Pre-build per-level clarity & texture weight pyramids (supports both scalar and per-pixel maps!)
    def _map_pyr(m):
        if isinstance(m, np.ndarray):
            return _gauss_pyr(m.astype(np.float32), L_n)
        return [float(m)] * L_n

    cl_p = _map_pyr(clarity_map)
    tx_p = _map_pyr(texture_map)

    # Precompute remapped base & detail Laplacian pyramids for each reference intensity g_k
    # Base remapping applies tone_fn across strong edges while preserving fine local detail inside edges
    out_lp = [np.zeros_like(g, dtype=np.float32) for g in gp]

    # Precompute interpolation indices & fractional weights at every pyramid level
    idx_list = []
    frac_list = []
    for g in gp:
        t = np.clip((g - lo) / step, 0.0, n_samples - 1.0001)
        idx = np.floor(t).astype(np.int32)
        idx_list.append(idx)
        frac_list.append((t - idx).astype(np.float32))

    # For each reference level k, compute remapped image R_k and accumulate its weighted contribution
    # into the output Laplacian pyramid wherever pixels fall near refs[k].
    inv_2s2 = np.float32(-0.5 / (sigma_r * sigma_r))
    # Evaluate global/spatial tone remapping: tone_fn(x, shape=None) supports both scalar and 2D per-pixel maps
    Ts = tone_fn(s, None).astype(np.float32)

    for k in range(n_samples):
        gk = float(refs[k])
        Tgk = tone_fn(gk, None)
        diff = s - gk
        # Smooth edge-stopping weight: 1 for details on the same side of an edge, 0 across strong edges
        w_in = np.exp((diff * diff) * inv_2s2).astype(np.float32)
        # Edge-preserving remapping: inside the edge keep crisp unflattened contrast around T(gk);
        # outside the edge smoothly transition to T(s) so large edges never overshoot or halo!
        Rk = w_in * (Tgk + diff) + (1.0 - w_in) * Ts
        lp_k = _lap_pyr(Rk, L_n)
        for lvl in range(L_n - 1):
            idx = idx_list[lvl]
            fr = frac_list[lvl]
            w0 = np.where(idx == k, 1.0 - fr, 0.0)
            w1 = np.where(idx == k - 1, fr, 0.0)
            wk = (w0 + w1).astype(np.float32)
            if wk.any():
                out_lp[lvl] += wk * lp_k[lvl]

    # Coarsest residual uses the smooth tonal curve directly (at coarse resolution)
    out_lp[-1] = tone_fn(gp[-1], gp[-1].shape).astype(np.float32)

    # Apply halo-free multi-scale Texture (finest 2 bands) and Clarity (mid 2 bands)
    # Soft tanh clamping prevents strong silhouette edges from ever forming crunchy white/black rings!
    for lvl in range(L_n - 1):
        band = out_lp[lvl]
        # Texture targets fine feather/fur scales (levels 0..1); Clarity targets mid-structure (levels 2..3)
        if lvl <= 1:
            t_amt = tx_p[lvl] / 100.0 * (0.95 if lvl == 0 else 0.55)
            # Suppress texture boost on extreme edge jumps (|band| > 0.6 stops)
            edge_safe = np.exp(-((band / 0.55) ** 2)).astype(np.float32)
            out_lp[lvl] = band * np.maximum(0.0, 1.0 + t_amt * (0.35 + 0.65 * edge_safe))
        else:
            c_amt = cl_p[lvl] / 100.0 * (0.90 if lvl == 2 else 0.65)
            edge_safe = np.exp(-((band / 0.75) ** 2)).astype(np.float32)
            out_lp[lvl] = band * np.maximum(0.0, 1.0 + c_amt * (0.25 + 0.75 * edge_safe))

    return _collapse_lap(out_lp).astype(np.float32)
