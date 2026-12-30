"""Monocular 3D relative depth estimation (Depth Anything V2 Small, ONNX) with:
  - Aspect-preserving letterbox padding into the fixed 518x518 ONNX input (no 3:2 squash!)
  - Optical 3D depth masks: `depth_bg` (far background), `depth_fg` (near clutter), and
    `support` (perch/branch/ground at the animal's focal plane that shares the animal's light!)
  - Multi-scale depth boundary confidence estimation so uncertain depth boundaries automatically
    dial back depth tonal darkening while keeping smooth background denoising intact.
"""
from __future__ import annotations

import threading
import warnings

import cv2
import numpy as np

from .config import CACHE_DIR, MODELS_DIR
from . import photoio, segment, tone

MODEL = MODELS_DIR / "depth_anything_v2_vits.onnx"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

_session = None
_lock = threading.Lock()


def available() -> bool:
    return MODEL.exists()


def _get_session():
    global _session
    with _lock:
        if _session is None and MODEL.exists():
            import onnxruntime as ort
            ort.set_default_logger_severity(3)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 6
                _session = ort.InferenceSession(str(MODEL), sess_options=opts, providers=["CPUExecutionProvider"])
    return _session


def _fallback_depth(rgb_u8: np.ndarray) -> np.ndarray:
    """Graceful fallback if ONNX model is unavailable: optical focus/sharpness gradient proxy."""
    h, w = rgb_u8.shape[:2]
    g = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lap = tone.blur_fast(np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3)), 0.03 * max(h, w))
    lo, hi = float(np.percentile(lap, 5)), float(np.percentile(lap, 98))
    return np.clip((lap - lo) / (hi - lo + 1e-5), 0.0, 1.0).astype(np.float32)


def _infer_letterbox(rgb_u8: np.ndarray, size: int = 518) -> np.ndarray:
    """Aspect-preserving letterbox resize + reflect padding into fixed 518x518 ONNX input,
    then unpad output back to exact input aspect ratio (zero 3:2 geometry distortion)."""
    sess = _get_session()
    if sess is None:
        return _fallback_depth(rgb_u8)
    h, w = rgb_u8.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA)
    pad_top = (size - nh) // 2
    pad_bot = size - nh - pad_top
    pad_left = (size - nw) // 2
    pad_right = size - nw - pad_left
    padded = cv2.copyMakeBorder(resized, pad_top, pad_bot, pad_left, pad_right, cv2.BORDER_REFLECT_101)
    x = padded.astype(np.float32) / 255.0
    x = x.transpose(2, 0, 1)[None]
    x = (x - _MEAN) / _STD
    with _lock:
        out = np.squeeze(sess.run(None, {sess.get_inputs()[0].name: x})[0])
        if out.shape != (size, size):
            raise ValueError(f"Unexpected depth map dimensions {out.shape}")
    # Unpad back to the exact active region
    unpadded = out[pad_top:size - pad_bot if pad_bot > 0 else size,
                   pad_left:size - pad_right if pad_right > 0 else size]
    lo, hi = float(np.percentile(unpadded, 1.0)), float(np.percentile(unpadded, 99.0))
    d = np.clip((unpadded - lo) / (hi - lo + 1e-6), 0.0, 1.0).astype(np.float32)
    return cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)


def predict(rgb_u8: np.ndarray) -> np.ndarray:
    """Relative closeness map in [0, 1] (1.0 = closest foreground, 0.0 = farthest background)."""
    if _get_session() is None:
        return _fallback_depth(rgb_u8)
    h, w = rgb_u8.shape[:2]
    inp = segment._normalize_for_seg(rgb_u8)
    d = _infer_letterbox(inp, 518)
    guide = cv2.cvtColor(inp, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    r = max(3.0, 0.014 * max(h, w))
    d = tone.guided_filter(guide, d, r, 0.010, sub=2 if max(h, w) > 800 else 1)
    return np.clip(d, 0.0, 1.0).astype(np.float32)


def depth_map(path: str, preview: np.ndarray | None = None) -> np.ndarray:
    """Cached 16-bit aspect-preserved relative depth map (long side 768) for a photo."""
    tag = "d3" if available() else "d3_fallback"
    f = CACHE_DIR / "depth" / f"{photoio.file_key(path)}_{tag}.png"
    if f.exists():
        m = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if m is not None:
            return (m.astype(np.float32) / 65535.0) if m.dtype == np.uint16 else (m.astype(np.float32) / 255.0)
    if preview is None:
        lin = photoio.load_linear(path, 1024)
        disp = tone.curve(lin * 2 ** photoio.baseline_ev(path))
        preview = (np.clip(disp, 0, 1) * 255).astype(np.uint8)
    preview = photoio.fit(preview, 768)
    d = predict(preview)
    tmp = f.with_suffix(f".{threading.get_ident()}.tmp.png")
    quantized = np.clip(d * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    if cv2.imwrite(str(tmp), quantized):
        tmp.replace(f)
    return quantized.astype(np.float32) / 65535.0


def depth_confidence(depth: np.ndarray, subj: np.ndarray) -> dict:
    """Estimate how trustworthy the monocular depth boundary is around the animal.
    Checks:
      1) Clear depth gap between animal focal plane and distant background (`depth_gap`).
      2) Internal depth coherence on the animal (`subj_iqr` — wild jumps inside the animal mean noisy depth!).
      3) Boundary stability (`ring_grad` — extreme abrupt depth cliff right at thin twigs/feathers predicts halos!).
      4) Multi-scale consistency (comparing full depth vs smooth half-scale depth around the animal boundary).
    Returns {confidence: 0..1, depth_gap: float, profile: shallow_clean|layered|compressed|uncertain}."""
    H, W = depth.shape[:2]
    core = subj > 0.60
    bg = subj < 0.20
    if core.sum() < 60 or bg.sum() < 200:
        return {"confidence": 0.35, "depth_gap": 0.0, "profile": "uncertain"}

    z_sub_lo = float(np.percentile(depth[core], 18))
    z_sub_med = float(np.median(depth[core]))
    z_sub_hi = float(np.percentile(depth[core], 82))
    z_bg_far = float(np.percentile(depth[bg], 15))
    z_bg_med = float(np.median(depth[bg]))
    gap = float(max(0.0, z_sub_lo - z_bg_far))
    subj_iqr = float(z_sub_hi - z_sub_lo)

    # Boundary ring around subject
    su8 = (subj > 0.5).astype(np.uint8)
    r_out = max(3, int(0.018 * max(H, W)))
    ring = (cv2.dilate(su8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_out + 1, 2 * r_out + 1))) > 0) & (su8 == 0)
    # Multi-scale stability: how much does the boundary depth shift under moderate spatial smoothing?
    d_coarse = tone.blur_fast(depth, max(4.0, 0.025 * max(H, W)))
    scale_diff = float(np.mean(np.abs(depth[ring] - d_coarse[ring]))) if ring.sum() > 40 else 0.10
    # Steepness of depth drop right at the animal's immediate outer edge (predicts halos on small birds in twigs!)
    ring_med = float(np.median(depth[ring])) if ring.sum() > 40 else z_bg_med
    edge_cliff = float(max(0.0, z_sub_med - ring_med))

    # Confidence scoring:
    # - Good gap (0.18..0.55), low internal animal variance, and smooth non-cliff boundary -> high confidence (0.85..1.0)
    # - Tiny gap (<0.10), noisy internal depth (>0.28), or harsh sudden cliff (>0.40) -> lower confidence (0.25..0.60)
    c_gap = float(tone.smoothstep(0.06, 0.26, gap))
    c_cohere = float(1.0 - 0.65 * tone.smoothstep(0.14, 0.38, subj_iqr))
    c_scale = float(1.0 - 0.60 * tone.smoothstep(0.07, 0.22, scale_diff))
    c_cliff = float(1.0 - 0.45 * tone.smoothstep(0.32, 0.60, edge_cliff))
    conf = float(np.clip(c_gap * c_cohere * c_scale * c_cliff, 0.15, 1.0))

    # Depth profile tag for orthogonal scene attributes
    if conf < 0.40:
        profile = "uncertain"
    elif gap < 0.15:
        profile = "compressed"
    elif z_bg_med < z_sub_lo - 0.18 and edge_cliff < 0.35:
        profile = "shallow_clean"
    else:
        profile = "layered"
    return {"confidence": round(conf, 3), "depth_gap": round(gap, 3), "edge_cliff": round(edge_cliff, 3), "profile": profile}


def depth_bg_mask(depth: np.ndarray, subj: np.ndarray, feather: float = 0.55) -> np.ndarray:
    """Optical 3D background falloff mask in [0, 1]:
      - 0.0 at the animal AND at everything on its focal plane (perch, branch, ground under paws)
      - smoothly ramps toward 1.0 for foliage/background farther behind the focal plane."""
    H, W = depth.shape[:2]
    core = subj > 0.60
    bg_area = subj < 0.20
    if core.sum() < 80 or bg_area.sum() < 200:
        return np.clip((1.0 - depth) * (1.0 - subj), 0.0, 1.0).astype(np.float32)

    z_sub_lo = float(np.percentile(depth[core], 18))
    z_bg_far = float(np.percentile(depth[bg_area], 15))
    z_gap = z_sub_lo - z_bg_far

    # Wider optical feather band when feather is high or when depth cliff is steep (prevents edge halos!)
    band = max(0.16, 0.12 + 0.38 * float(np.clip(feather, 0.0, 1.0)) * max(z_gap, 0.24))
    edge_hi = z_sub_lo - 0.025
    edge_lo = edge_hi - band
    a = 1.0 - tone.smoothstep(edge_lo, edge_hi, depth)

    if z_gap < 0.12:
        dist = cv2.distanceTransform((subj < 0.4).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        dist = dist / max(1.0, 0.18 * max(H, W))
        soft_dist = tone.smoothstep(0.15, 1.0, dist)
        blend = float(np.clip(z_gap / 0.12, 0.2, 1.0))
        a = blend * a + (1.0 - blend) * soft_dist

    # Unstable depth around thin anatomy needs a wider transition; hold
    # confident subject pixels at zero even after the final optical blur.
    unstable = np.abs(depth - tone.blur_fast(depth, max(2, .006*max(H,W))))
    a *= 1 - .55 * tone.smoothstep(.04,.20,unstable)
    core_prot = tone.blur_fast((subj > 0.55).astype(np.float32), max(3.0, 0.016 * max(H, W)))
    a = a * (1.0 - 0.88 * core_prot)
    a = tone.blur_fast(a.astype(np.float32), max(3.0, 0.015 * max(H, W)))
    return np.clip(a * (1 - tone.smoothstep(.12,.82,subj)), 0.0, 1.0).astype(np.float32)


def depth_fg_mask(depth: np.ndarray, subj: np.ndarray, feather: float = 0.5) -> np.ndarray:
    """Optical 3D foreground mask in [0, 1] for out-of-focus leaves/grass closer than the animal."""
    H, W = depth.shape[:2]
    core = subj > 0.60
    if core.sum() < 80:
        return np.zeros((H, W), np.float32)
    z_sub_hi = float(np.percentile(depth[core], 88))
    band = max(0.10, 0.08 + 0.20 * float(np.clip(feather, 0.0, 1.0)))
    a = tone.smoothstep(z_sub_hi + 0.03, z_sub_hi + 0.03 + band, depth)
    core_prot = tone.blur_fast((subj > 0.50).astype(np.float32), max(3.0, 0.012 * max(H, W)))
    a = a * (1.0 - core_prot)
    a = tone.blur_fast(a.astype(np.float32), max(2.0, 0.010 * max(H, W)))
    return np.clip(a, 0.0, 1.0).astype(np.float32)


def _sky_exclusion(rgb_disp: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """Return a soft non-sky weight in [0, 1] (0.0 on blue or pale bright sky, 1.0 on physical surfaces)."""
    if rgb_disp is None:
        return np.ones(shape, np.float32)
    h, w = shape
    rgb = cv2.resize(np.clip(rgb_disp, 0, 1).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) if rgb_disp.shape[:2] != (h, w) else np.clip(rgb_disp, 0, 1).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S = hsv[..., 0], hsv[..., 1]
    Y = tone.luma(rgb)
    # Saturated blue/cyan sky OR bright pale overcast sky
    blue_sky = ((H >= 182) & (H <= 252) & (S >= 0.12) & (Y >= 0.24)).astype(np.float32)
    pale_sky = ((Y >= 0.65) & (S <= 0.22)).astype(np.float32)
    sky = np.clip(np.maximum(blue_sky, pale_sky), 0.0, 1.0)
    sky = tone.gauss(sky, max(1.5, 0.005 * max(h, w)))
    return np.clip(1.0 - sky, 0.0, 1.0).astype(np.float32)


def support_mask(depth: np.ndarray, subj: np.ndarray, feather: float = 0.50,
                 rgb_disp: np.ndarray | None = None) -> np.ndarray:
    """Contact-aware focal-plane support mask in [0, 1]:
    Identifies physical branches, perches, rocks and ground actually supporting the animal:
      1) Excludes blue/pale sky explicitly.
      2) Anchors depth continuity to the animal's feet / lower-body contact zone.
      3) Keeps only connected focal-plane structures within a natural distance decay from the animal."""
    H, W = depth.shape[:2]
    core = subj > 0.55
    if core.sum() < 60:
        return np.zeros((H, W), np.float32)

    non_sky = _sky_exclusion(rgb_disp, (H, W))
    dbg = depth_bg_mask(depth, subj, feather=feather)
    dfg = depth_fg_mask(depth, subj, feather=feather)
    focal = np.clip(1.0 - dbg - dfg, 0.0, 1.0)

    # Identify lower-body / foot contact depth band (bottom 40% of the animal silhouette)
    ys, xs = np.nonzero(core)
    y_bot_cut = ys.min() + 0.60 * (ys.max() - ys.min())
    contact_px = core & (np.arange(H)[:, None] >= y_bot_cut)
    z_contact = float(np.median(depth[contact_px])) if contact_px.sum() > 20 else float(np.median(depth[core]))
    depth_match = np.exp(-((depth - z_contact) / 0.18) ** 2).astype(np.float32)

    # Spatial connectivity from the animal's perimeter: keep only focal-plane non-sky structures
    # that actually touch (or sit within close contact of) the animal!
    cand = (focal > 0.30) & (non_sky > 0.45) & (depth_match > 0.30) & (~core)
    su8 = core.astype(np.uint8)
    touch_r = max(4, int(0.020 * max(H, W)))
    touch_ring = cv2.dilate(su8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * touch_r + 1, 2 * touch_r + 1))) > 0
    n, lab, _, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
    connected = np.zeros((H, W), np.float32)
    if n > 1:
        touch_labels = set(np.unique(lab[touch_ring])) - {0}
        if touch_labels:
            connected = np.isin(lab, list(touch_labels)).astype(np.float32)

    # Smooth distance-dependent falloff away from the animal so far-away frame edges don't dominate support
    dist = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    sigma_d = max(16.0, 0.28 * max(H, W))
    dist_decay = np.exp(-0.5 * (dist / sigma_d) ** 2).astype(np.float32)

    sup = focal * depth_match * non_sky * connected * dist_decay * np.clip(1.0 - subj, 0.0, 1.0)
    sup = tone.blur_fast(sup.astype(np.float32), max(2.0, 0.008 * max(H, W)))
    return np.clip(sup, 0.0, 1.0).astype(np.float32)
