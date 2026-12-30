"""Class-agnostic two-pass subject segmentation (IS-Net, ONNX on CoreML/CPU).

Multi-candidate two-pass architecture (prevents losing small birds or chopping off long tails/beaks):
  - Candidate A (Pass 1): full-frame 1024px exposure-normalized IS-Net matte.
  - Candidate B (Pass 2): zoomed high-res crop centred on Pass 1's strongest SMOOTHED
    PROBABILITY PEAK (the dense body of the bird, not thin branch extremities!).
  - Agreement & Anatomy Preservation Gate:
      * Verifies Pass 2 retains Pass 1's peak animal core.
      * Never runs destructive morphological erosion that chops off slender beaks or hornbill tails.
      * Preserves compact secondary subjects outside the Pass 2 crop (multi-animal scenes)
        while discarding sprawling thin branch contamination.
"""
from __future__ import annotations

import hashlib
import json
import threading
import warnings

import cv2
import numpy as np

from .config import CACHE_DIR, MODELS_DIR
from . import photoio, tone

MODEL = MODELS_DIR / "isnet-general-use.onnx"
_session = None
_lock = threading.Lock()


def _get_session():
    global _session
    with _lock:
        if _session is None and MODEL.exists():
            import onnxruntime as ort
            ort.set_default_logger_severity(3)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    _session = ort.InferenceSession(str(MODEL), providers=["CoreMLExecutionProvider", "CPUExecutionProvider"])
                except Exception:
                    _session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    return _session


def available() -> bool:
    return MODEL.exists()


def _fallback(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    g = cv2.cvtColor(cv2.resize(rgb, (128, 128)), cv2.COLOR_RGB2GRAY).astype(np.float32)
    f = np.fft.fft2(g)
    la = np.log(np.abs(f) + 1e-6)
    sr = la - cv2.blur(la, (3, 3))
    sal = np.abs(np.fft.ifft2(np.exp(sr + 1j * np.angle(f)))) ** 2
    sal = cv2.GaussianBlur(sal.astype(np.float32), (0, 0), 3)
    yy, xx = np.mgrid[0:128, 0:128]
    sal *= np.exp(-(((xx - 64) / 50) ** 2 + ((yy - 64) / 50) ** 2))
    sal = (sal - sal.min()) / (np.ptp(sal) + 1e-6)
    return cv2.resize(sal, (w, h))


def _normalize_for_seg(rgb_u8: np.ndarray) -> np.ndarray:
    """Lift very dark jungle frames before IS-Net so dark birds/mammals separate cleanly."""
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32) / 255.0
    med = float(np.median(L))
    if med >= 0.28:
        return rgb_u8
    gamma = float(np.clip(np.log(0.38) / np.log(max(med, 0.04)), 0.38, 0.85))
    L_lifted = np.clip((L ** gamma) * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(L_lifted)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def refine_matte(matte: np.ndarray, guide_luma: np.ndarray, radius_frac: float = 0.012, eps: float = 0.0025) -> np.ndarray:
    """Edge-aware guided-filter matte refinement."""
    h, w = guide_luma.shape[:2]
    m = cv2.resize(matte.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) if matte.shape[:2] != (h, w) else matte.astype(np.float32)
    r = max(2.0, radius_frac * max(h, w))
    sub = 2 if max(h, w) > 1200 else 1
    ref = tone.guided_filter(guide_luma.astype(np.float32), m, r, eps, sub=sub)
    ref = np.clip(ref, 0.0, 1.0)
    core = np.clip((m - 0.85) / 0.15, 0.0, 1.0)
    far_bg = np.clip((0.10 - m) / 0.10, 0.0, 1.0)
    ref = ref * (1.0 - far_bg * 0.65)
    ref = np.maximum(ref, core * 0.96)
    return np.clip(ref, 0.0, 1.0).astype(np.float32)


def _infer_raw(rgb_u8: np.ndarray) -> np.ndarray:
    sess = _get_session()
    if sess is None:
        return _fallback(rgb_u8)
    h, w = rgb_u8.shape[:2]
    inp = _normalize_for_seg(rgb_u8)
    x = cv2.resize(inp, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - 0.5).transpose(2, 0, 1)[None]
    with _lock:
        out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    lo, hi = float(out.min()), float(out.max())
    out = (out - lo) / (hi - lo + 1e-6) if hi - lo > 0.2 else np.clip(out, 0, 1)
    return np.clip(cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1).astype(np.float32)


def _focus_peak_box(rgb_u8: np.ndarray) -> tuple[float, float, float, float] | None:
    h, w = rgb_u8.shape[:2]
    g = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    energy = tone.blur_fast(lap, 0.025 * max(h, w))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cw = np.exp(-(((xx / w - 0.5) / 0.42) ** 2 + ((yy / h - 0.5) / 0.42) ** 2))
    score = energy * cw
    if float(score.max()) < 0.015:
        return None
    iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
    cx, cy = ix / w, iy / h
    half = 0.20
    return (max(0.0, cx - half), max(0.0, cy - half), min(1.0, cx + half), min(1.0, cy + half))


def _peak_centered_crop_box(m1: np.ndarray, rgb_hires: np.ndarray) -> tuple[tuple[float, float, float, float] | None, bool, np.ndarray]:
    """Build a Pass-2 zoom crop centred on Pass 1's STRONGEST SMOOTHED PROBABILITY PEAK
    (and return (crop_box, branch_contaminated, peak_core_mask)).

    Smoothing suppresses thin branches while preserving compact anatomy
    inside the crop."""
    h, w = m1.shape[:2]
    hard = m1 > 0.45
    area = float(hard.mean())

    if area < 0.0015:
        return _focus_peak_box(photoio.fit(rgb_hires, 1024)), False, np.zeros((h, w), bool)
    if area > 0.28:
        # Large subject: Pass 1 already has ample resolution (and preserves full wings/tails!)
        return None, False, hard

    # Smooth probability density at ~2% of image size: compact animal bodies peak strongly,
    # thin twigs/branches drop drastically!
    sig = max(4.0, 0.022 * max(h, w))
    prob_smooth = tone.blur_fast((m1 ** 1.5).astype(np.float32), sig)
    peak_val = float(prob_smooth.max())
    if peak_val < 0.10:
        return None, False, hard

    py, px = np.unravel_index(int(np.argmax(prob_smooth)), prob_smooth.shape)
    peak_cx, peak_cy = px / w, py / h
    # Core anchor around the peak (pixels within strong smoothed probability around the peak)
    peak_blob = prob_smooth >= 0.45 * peak_val
    n_p, lab_p, st_p, _ = cv2.connectedComponentsWithStats(peak_blob.astype(np.uint8), 8)
    pk_lbl = int(lab_p[py, px])
    peak_core = (lab_p == pk_lbl) & (m1 > 0.35) if pk_lbl > 0 else (m1 > 0.65)
    if peak_core.sum() < 20:
        peak_core = hard

    # Inspect the connected component of `hard` containing the peak
    n, lab, st, _ = cv2.connectedComponentsWithStats(hard.astype(np.uint8), 8)
    comp_lbl = int(lab[py, px])
    if comp_lbl == 0:
        # Peak fell just beside hard threshold -> take largest component closest to peak
        if n <= 1:
            return None, False, peak_core
        comp_lbl = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    main_comp = lab == comp_lbl
    ys, xs = np.nonzero(main_comp)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = (x1 - x0) / w, (y1 - y0) / h
    fill = float(main_comp[y0:y1, x0:x1].mean())

    # Detect sprawling thin-branch contamination vs a normal bird (even a long-tailed hornbill!)
    # A long horizontal branch spanning >42% width with tiny fill (<0.18) and thin width away from peak
    branch_contaminated = bool((bw > 0.42 or bh > 0.42) and fill < 0.18 and area < 0.10)

    if branch_contaminated:
        # Zoom tightly around the dense probability peak (the bird's body, leaving the long twig outside!)
        pys, pxs = np.nonzero(peak_core)
        pbw = max(0.05, (pxs.max() - pxs.min() + 1) / w)
        pbh = max(0.05, (pys.max() - pys.min() + 1) / h)
        cx, cy = float(pxs.mean() / w), float(pys.mean() / h)
        span_x = float(np.clip(pbw * 3.0, 0.22, 0.48))
        span_y = float(np.clip(pbh * 3.0, 0.22, 0.52))
    else:
        # Include the ENTIRE main component (preserving long tails, beaks, wings!) centred generously
        cx, cy = (x0 + x1) / (2.0 * w), (y0 + y1) / (2.0 * h)
        span_x = float(np.clip(bw * 2.2, 0.24, 0.72))
        span_y = float(np.clip(bh * 2.2, 0.24, 0.76))

    ar = w / max(1.0, h)
    if span_x / max(span_y, 1e-4) < 0.65 * ar:
        span_x = min(0.76, span_y * 0.75 * ar)
    elif span_y < 0.65 * span_x / ar:
        span_y = min(0.80, span_x * 0.75 / ar)
    if span_x >= 0.78 and span_y >= 0.78:
        return None, False, peak_core

    cx0 = float(np.clip(cx - span_x / 2, 0.0, 1.0 - span_x))
    cy0 = float(np.clip(cy - span_y / 2, 0.0, 1.0 - span_y))
    # Guarantee the peak stays comfortably inside the crop box
    if not (cx0 <= peak_cx <= cx0 + span_x and cy0 <= peak_cy <= cy0 + span_y):
        cx0 = float(np.clip(peak_cx - span_x / 2, 0.0, 1.0 - span_x))
        cy0 = float(np.clip(peak_cy - span_y / 2, 0.0, 1.0 - span_y))
    return (cx0, cy0, min(1.0, cx0 + span_x), min(1.0, cy0 + span_y)), branch_contaminated, peak_core


def _preserve_connected_anatomy(m2_full: np.ndarray, m1: np.ndarray, branch_contaminated: bool) -> np.ndarray:
    """Protect high-confidence slender appendages (hornbill tail, long beak, legs) from Pass 1
    that are directly connected to Pass 2's animal body, while NEVER re-importing thin branches."""
    if branch_contaminated:
        return m2_full
    # High-confidence Pass 1 pixels (>0.88) that sit within the same connected component as Pass 2's core
    union_hi = (m2_full > 0.45) | (m1 > 0.88)
    n, lab, st, _ = cv2.connectedComponentsWithStats(union_hi.astype(np.uint8), 8)
    if n <= 1:
        return m2_full
    m2_core = m2_full > 0.60
    keep = np.zeros_like(union_hi)
    for lbl in range(1, n):
        comp = lab == lbl
        if (comp & m2_core).sum() >= 25:
            # Verify the rescued component isn't suddenly turning into a sprawling thin branch
            ys, xs = np.nonzero(comp)
            bw = (xs.max() - xs.min() + 1) / m1.shape[1]
            bh = (ys.max() - ys.min() + 1) / m1.shape[0]
            fill = float(comp[ys.min():ys.max() + 1, xs.min():xs.max() + 1].mean())
            if not ((bw > 0.45 or bh > 0.45) and fill < 0.16):
                keep |= comp
    if not keep.any():
        return m2_full
    rescued = np.where(keep, np.maximum(m2_full, m1 * 0.95), m2_full)
    return rescued.astype(np.float32)


def _keep_secondary_animals(m_out: np.ndarray, m1: np.ndarray, crop_box: tuple[float, float, float, float]) -> np.ndarray:
    """Preserve compact, high-confidence secondary animals outside the Pass-2 crop window
    (multi-subject frames) while ignoring faint branch extensions."""
    h, w = m1.shape[:2]
    mx0, my0 = int(round(crop_box[0] * w)), int(round(crop_box[1] * h))
    mx1, my1 = int(round(crop_box[2] * w)), int(round(crop_box[3] * h))
    outside = np.ones((h, w), bool)
    outside[my0:my1, mx0:mx1] = False
    cand = (m1 > 0.65) & outside
    if cand.sum() < 80:
        return m_out
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
    main_area = max(1, int((m_out > 0.5).sum()))
    for lbl in range(1, n):
        area = int(st[lbl, cv2.CC_STAT_AREA])
        if area < max(80, 0.18 * main_area):
            continue
        bw = st[lbl, cv2.CC_STAT_WIDTH] / w
        bh = st[lbl, cv2.CC_STAT_HEIGHT] / h
        fill = area / max(1, st[lbl, cv2.CC_STAT_WIDTH] * st[lbl, cv2.CC_STAT_HEIGHT])
        # Only preserve compact animal-like secondary components (skip sprawling thin branches!)
        if fill >= 0.25 and bw < 0.45 and bh < 0.55:
            comp = lab == lbl
            m_out = np.where(comp, np.maximum(m_out, m1), m_out)
    return m_out.astype(np.float32)


def predict(rgb_u8: np.ndarray, rgb_hires: np.ndarray | None = None) -> np.ndarray:
    """Two-pass soft subject matte in [0, 1] with peak-centred zoom & Pass-1 agreement verification."""
    h, w = rgb_u8.shape[:2]
    m1 = _infer_raw(rgb_u8)
    src_hi = rgb_hires if rgb_hires is not None else rgb_u8
    box, branch_contaminated, peak_core = _peak_centered_crop_box(m1, src_hi)
    m = m1

    if box is not None and _get_session() is not None:
        hh, hw = src_hi.shape[:2]
        x0, y0 = int(round(box[0] * hw)), int(round(box[1] * hh))
        x1, y1 = int(round(box[2] * hw)), int(round(box[3] * hh))
        if (x1 - x0) >= 64 and (y1 - y0) >= 64:
            crop = src_hi[y0:y1, x0:x1]
            m2_crop = _infer_raw(crop)
            p2_area = float((m2_crop > 0.5).mean())
            if 0.006 <= p2_area <= 0.88:
                mx0, my0 = int(round(box[0] * w)), int(round(box[1] * h))
                mx1, my1 = int(round(box[2] * w)), int(round(box[3] * h))
                tw, th = max(1, mx1 - mx0), max(1, my1 - my0)
                m2_resized = cv2.resize(m2_crop, (tw, th), interpolation=cv2.INTER_LINEAR)
                full_m2 = np.zeros((h, w), np.float32)
                full_m2[my0:my0 + th, mx0:mx0 + tw] = m2_resized

                # CRITICAL AGREEMENT GATE: verify Pass 2 actually retains Pass 1's strongest animal peak!
                # Protect the original subject if the zoom pass shifts onto a branch.
                if peak_core.sum() >= 25:
                    peak_retention = float((full_m2[peak_core] > 0.35).mean())
                else:
                    peak_retention = 1.0  # Pass 1 was blank (tiny-bird rescue mode)

                if peak_retention >= 0.45:
                    m2_safe = _preserve_connected_anatomy(full_m2, m1, branch_contaminated)
                    if not branch_contaminated:
                        m2_safe = _keep_secondary_animals(m2_safe, m1, box)
                    m = m2_safe
                # Else: Pass 2 disagreed with Pass 1's animal peak -> keep Pass 1 safely!

    inp = _normalize_for_seg(rgb_u8)
    guide = cv2.cvtColor(inp, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return refine_matte(m, guide, radius_frac=0.010, eps=0.002)


def grounded_mask(base, hires, animals):
    """Re-segment disputed boxes on the source, preserving nearby connected anatomy."""
    H, W = base.shape
    h, w = hires.shape[:2]
    combined = np.zeros_like(base)
    for animal in animals[:4]:
        x, y, r, b = animal["box"]
        if not (0 <= x < r <= 1 and 0 <= y < b <= 1):
            continue
        dx, dy = max(.025, .28*(r-x)), max(.025, .28*(b-y))
        l,t,u,v = max(0,x-dx), max(0,y-dy), min(1,r+dx), min(1,b+dy)
        sx,sy,ex,ey = round(l*W),round(t*H),round(u*W),round(v*H)
        target = np.zeros_like(base, dtype=bool)
        target[int(y*H):round(b*H),int(x*W):round(r*W)] = True
        if not target.any() or min(ex-sx,ey-sy) < 8:
            continue
        def matching(m):
            n,labels,stats,_ = cv2.connectedComponentsWithStats((m>.45).astype(np.uint8))
            hits = np.bincount(labels[target], minlength=n)
            size = stats[:,cv2.CC_STAT_AREA]
            keep = (hits >= max(5,.005*target.sum())) & (hits >= .28*size)
            keep[0] = False
            return m * cv2.dilate(keep[labels].astype(np.uint8), np.ones((9,9),np.uint8))
        part = matching(base)
        # A partial body can fill most of the box while omitting a narrow
        # bill or tail. Check both axes before accepting the first pass.
        yy,xx=np.nonzero(part>.5)
        if ((part[target]>.5).mean() < .18 or not len(xx)
                or np.ptp(xx)<.76*(r-x)*W or np.ptp(yy)<.76*(b-y)*H):
            tile = hires[round(t*h):round(v*h),round(l*w):round(u*w)]
            if tile.size:
                zoom = np.zeros_like(base)
                zoom[sy:ey,sx:ex] = cv2.resize(_infer_raw(tile), (ex-sx,ey-sy))
                alt = matching(zoom)
                if .06 < (alt[target]>.5).mean() < .96:
                    part = np.maximum(part,alt)
        # A tall animal can continue past the detector's torso box. Try a
        # full-height view and accept only a connected extension anchored
        # to the same body. Keep unrelated trees and perches out.
        body = part > .5
        bw, bh = r-x, b-y
        if .44 < bh < .88 and bh > 1.3*bw and body.any():
            cx = (r+x)/2
            left, right = max(0, cx-bw), min(1, cx+bw)
            lo, hi = round(left*W), round(right*W)
            tile = hires[:, round(left*w):round(right*w)]
            if tile.size and hi-lo >= 8:
                wide = np.zeros_like(base)
                wide[:, lo:hi] = cv2.resize(_infer_raw(tile), (hi-lo, H))
                n, labels, stats, _ = cv2.connectedComponentsWithStats((wide > .45).astype(np.uint8))
                hits = np.bincount(labels[body], minlength=n)
                hits[0] = 0
                i = int(hits.argmax())
                left_px, _, width, height, area = stats[i]
                if (hits[i] >= .72*body.sum() and area < 1.9*body.sum()
                        and height > 1.12*bh*H and left_px >= (x-.2*bw)*W
                        and left_px+width <= (r+.2*bw)*W):
                    support = cv2.dilate((labels == i).astype(np.uint8), np.ones((5,5),np.uint8))
                    part = np.maximum(part, wide*support)
        combined = np.maximum(combined,part)
    # No agreement is safer than selectively brightening the wrong object.
    return combined


def subject_mask(path: str, preview: np.ndarray | None = None, for_edit: bool = True,
                 hires: np.ndarray | None = None, animals=None) -> np.ndarray:
    """Cached two-pass subject matte (long side 1024) for a photo."""
    tag = "e6" if for_edit else "c6"
    if not available():
        tag += "_fallback"
    if animals:
        tag += "_ground3_" + hashlib.sha256(json.dumps(animals,sort_keys=True).encode()).hexdigest()[:16]
    f = CACHE_DIR / "masks" / f"{photoio.file_key(path)}_{tag}.png"
    if f.exists():
        m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            return m.astype(np.float32) / 255.0
    if hires is None:
        if for_edit:
            lin = photoio.load_linear(path, 2400)
            disp = tone.curve(lin * 2 ** photoio.baseline_ev(path))
            hires = (np.clip(disp, 0, 1) * 255).astype(np.uint8)
        else:
            hires = photoio.embedded_preview(path, 2400)
    if preview is None:
        preview = photoio.fit(hires, 1024)
    else:
        preview = photoio.fit(preview, 1024)
    if animals:
        base = subject_mask(path, preview, for_edit, hires)
        m = grounded_mask(base, hires, animals)
    else:
        m = predict(preview, rgb_hires=hires)
    tmp = f.with_suffix(f".{threading.get_ident()}.tmp.png")
    if cv2.imwrite(str(tmp), (m * 255).astype(np.uint8)):
        tmp.replace(f)
    return (m * 255).astype(np.uint8).astype(np.float32) / 255.0
