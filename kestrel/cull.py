"""Culling: find the keepers in a card full of bursts.

Per photo (from the camera's full-size embedded JPEG + EXIF, so it's fast):
  * exposure-normalized subject matte (IS-Net + guided refinement) -> clean animal bounds even in dark jungle
  * Immerkaer lowest-variance noise floor + EXIF ISO awareness (never mistakes feathers for noise)
  * multi-scale acutance (fine/coarse edge frequency ratio) on the HEAD lobe + overall subject
  * perch-aware subject vs background focus ratio (doesn't misfire on sharp branches under feet)
  * shutter- & acutance-aware motion-blur detector (catches 1/30s telephoto blur!)
  * Three-channel preview clipping estimate
  * two-tier scene + subject pose embeddings for smart burst grouping and pose-diversity picking
Batch level: relative + absolute acutance ranking, scene-aware burst grouping, burst contact strips for AI.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from . import photoio, segment, tone, scenes
from .config import CACHE_DIR

VERSION = 11

_IMMERKAER_K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def _largest_component(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Main subject(s) and how many animal-sized blobs there are (2+ hints at an interaction)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask, int(mask.any())
    areas = stats[1:, cv2.CC_STAT_AREA]
    i = int(np.argmax(areas))
    keep = areas >= 0.25 * areas[i]
    n_big = int((areas >= 0.35 * areas[i]).sum())
    return np.isin(lab, np.nonzero(keep)[0] + 1), n_big


def _p(vals, q, default=0.0):
    return float(np.percentile(vals, q)) if vals.size > 20 else default


def _estimate_noise(gray: np.ndarray, iso: float | None = None) -> float:
    """Immerkaer fast noise estimator on the smoothest 15% blocks so fine feather texture
    never inflates the noise estimate."""
    h, w = gray.shape[:2]
    resp = np.abs(cv2.filter2D(gray, cv2.CV_32F, _IMMERKAER_K))
    # Split into up to 8x8 blocks and take the 15th percentile block noise (smooth bokeh/sky/shadow)
    bh, bw = max(16, h // 8), max(16, w // 8)
    blocks = []
    for y in range(0, max(1, h - bh + 1), bh):
        for x in range(0, max(1, w - bw + 1), bw):
            patch = resp[y:y + bh, x:x + bw]
            if patch.size >= 64:
                # Sigma estimate from Immerkaer filter: sqrt(pi/2)/6 * mean(|resp|)
                blocks.append(float(np.mean(patch)) * 0.2089)
    est = float(np.percentile(blocks, 15)) if blocks else float(np.mean(resp)) * 0.2089
    # Floor slightly by ISO (Nikon Z6II is very clean up to ISO 1600, grain rises noticeably at 6400+)
    iso_floor = 0.002 + max(0.0, ((iso or 400) - 800) / 12800.0) * 0.012
    return float(max(est, iso_floor, 1e-4))


def _acutance_metrics(g: np.ndarray, mc: np.ndarray, noise: float) -> tuple[float, float, float]:
    """Compute (fine_sharp, peak_sharp, acutance_ratio) on native-resolution grayscale crop.
    Acutance = fine Laplacian / medium-blurred Laplacian at the strongest edges:
    immune to contrast saturation (a blurry high-contrast edge has low acutance;
    a crisp low-contrast feather has high acutance)."""
    lap_fine = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    g_med = cv2.GaussianBlur(g, (0, 0), 2.0)
    lap_med = np.abs(cv2.Laplacian(g_med, cv2.CV_32F, ksize=3))
    vals_f = lap_fine[mc]
    vals_m = lap_med[mc]
    if vals_f.size < 30:
        return 0.0, 0.0, 0.0
    # Evaluate acutance specifically on the strongest 5% edges inside the mask
    thr_m = float(np.percentile(vals_m, 92))
    edge_sel = vals_m >= max(thr_m, 0.008)
    noise_cut = 3.5 * noise
    fine_p99 = max(0.0, float(np.percentile(vals_f, 99.2)) - noise_cut)
    fine_peak = max(0.0, float(np.percentile(vals_f, 99.8)) - noise_cut)
    if edge_sel.sum() >= 15:
        ef = max(0.0, float(np.percentile(vals_f[edge_sel], 85)) - noise_cut)
        em = float(np.percentile(vals_m[edge_sel], 85)) + 0.012
        acutance = ef / em
    else:
        acutance = fine_p99 / (float(np.percentile(vals_m, 99.0)) + 0.015)
    return float(fine_p99), float(fine_peak), float(acutance)


def _find_head_region(g: np.ndarray, mc: np.ndarray, bbox: list[float], crop_box: tuple[int, int, int, int],
                      H: int, W: int, noise: float) -> dict:
    """Locate the likeliest head/eye lobe inside the subject silhouette instead of blindly
    guessing the center of the top 25% (which misses horizontal animals & perched birds looking aside).
    Returns normalized head_xy, head_sharp, head_acutance, and eye_signal."""
    bx0, by0, bx1, by1 = crop_box
    gh, gw = g.shape[:2]
    ys, xs = np.nonzero(mc)
    if ys.size < 60:
        hx = (bbox[0] + bbox[2]) / 2
        hy = bbox[1] + 0.25 * (bbox[3] - bbox[1])
        return {"head_xy": [float(hx), float(hy)], "head_sharp": 0.0, "head_acutance": 0.0, "eye_signal": 0.0}

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = max(1, y1 - y0), max(1, x1 - x0)
    aspect = bw / bh

    # Candidate head zones in crop coords:
    # - Top-center (upright bird/mammal)
    # - Upper-left & Upper-right (birds/leopards facing left or right)
    # - Mid-left & Mid-right if the animal is strongly horizontal (leopard on branch, bird in flight)
    zones = [
        (x0 + int(0.15 * bw), y0, x0 + int(0.85 * bw), y0 + int(0.36 * bh), 1.12),   # top crown
        (x0, y0, x0 + int(0.45 * bw), y0 + int(0.45 * bh), 1.05),                   # top-left
        (x0 + int(0.55 * bw), y0, x1, y0 + int(0.45 * bh), 1.05),                   # top-right
    ]
    if aspect > 1.25:
        zones += [
            (x0, y0 + int(0.15 * bh), x0 + int(0.38 * bw), y0 + int(0.70 * bh), 1.0),  # mid-left
            (x0 + int(0.62 * bw), y0 + int(0.15 * bh), x1, y0 + int(0.70 * bh), 1.0),  # mid-right
        ]

    # Precompute local contrast / catchlight response (dark pupil next to crisp highlight)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    g_med = cv2.GaussianBlur(g, (0, 0), 2.0)
    lap_m = np.abs(cv2.Laplacian(g_med, cv2.CV_32F, ksize=3))
    local_min = cv2.erode(g, np.ones((7, 7), np.uint8))
    local_max = cv2.dilate(g, np.ones((7, 7), np.uint8))
    # Eye catchlight signature: very dark pixel neighborhood (<0.18) with sharp bright pinpoint nearby
    eye_map = ((local_min < 0.18) & ((local_max - local_min) > 0.30)).astype(np.float32) * lap

    best = None
    for zx0, zy0, zx1, zy1, prior in zones:
        sub_m = mc[zy0:zy1, zx0:zx1]
        if sub_m.sum() < 40:
            continue
        sub_lf = lap[zy0:zy1, zx0:zx1][sub_m]
        sub_lm = lap_m[zy0:zy1, zx0:zx1][sub_m]
        sub_ey = eye_map[zy0:zy1, zx0:zx1][sub_m]
        sh = max(0.0, float(np.percentile(sub_lf, 99.0)) - 3.5 * noise)
        ac = sh / (float(np.percentile(sub_lm, 98.5)) + 0.015)
        ey = float(np.percentile(sub_ey, 99.5)) if sub_ey.size > 20 else 0.0
        # Prefer regions that have real subject pixels, strong crisp detail, and eye contrast
        score = prior * (0.55 * ac + 0.30 * min(sh, 1.5) + 0.60 * min(ey, 1.0))
        if best is None or score > best["score"]:
            # Center inside the subject pixels of this winning zone
            zys, zxs = np.nonzero(sub_m)
            # Weight slightly toward high-detail pixels inside the head lobe
            wts = np.maximum(lap[zy0:zy1, zx0:zx1][sub_m], 0.01) ** 1.5
            hx_c = zx0 + float(np.average(zxs, weights=wts))
            hy_c = zy0 + float(np.average(zys, weights=wts))
            hx_n = (bx0 + (hx_c / max(1, gw)) * (bx1 - bx0)) / W
            hy_n = (by0 + (hy_c / max(1, gh)) * (by1 - by0)) / H
            best = {
                "score": score,
                "head_xy": [float(np.clip(hx_n, 0.02, 0.98)), float(np.clip(hy_n, 0.02, 0.98))],
                "head_sharp": float(sh),
                "head_acutance": float(ac),
                "eye_signal": float(ey),
            }
    if best is None:
        hx = (bbox[0] + bbox[2]) / 2
        hy = bbox[1] + 0.25 * (bbox[3] - bbox[1])
        return {"head_xy": [float(hx), float(hy)], "head_sharp": 0.0, "head_acutance": 0.0, "eye_signal": 0.0}
    best.pop("score", None)
    return best


def analyze(path: str, animals=None, mode="animal", faces=None) -> dict:
    cache_f = CACHE_DIR / "focus" / f"{photoio.file_key(path)}.json"
    if cache_f.exists():
        try:
            d = json.loads(cache_f.read_text())
            if d.get("mode") == mode and d.get("faces") == (faces or []) and d.get("v") == VERSION and d.get("model") == segment.available() and d.get("animals") == (animals or []):
                return d
        except Exception:
            pass

    exif = photoio.read_exif(path)
    iso = exif.get("iso")
    et = exif.get("exposure_time")
    focal = exif.get("focal")

    full = photoio.embedded_preview(path)
    H, W = full.shape[:2]
    small = photoio.fit(full, 1024)
    sh, sw = small.shape[:2]
    if mode in ("landscape","portrait"):
        subj = np.ones((sh,sw),bool)
        if faces:
            subj[:] = False
            for l,t,r,b in faces:
                subj[int(t*sh):round(b*sh),int(l*sw):round(r*sw)] = True
    else:
        matte = segment.subject_mask(path, preview=small, for_edit=False, hires=photoio.fit(full, 2400), animals=animals)
        subj = cv2.resize(matte, (sw, sh)) > .5
    area = float(subj.mean())
    no_subject = area < 0.002
    n_subjects = 0
    if no_subject:
        yy, xx = np.mgrid[0:sh, 0:sw]
        subj = ((xx - sw / 2) / (sw * 0.25)) ** 2 + ((yy - sh / 2) / (sh * 0.25)) ** 2 < 1
    elif mode in ("portrait","landscape"):
        n_subjects = len(faces or [])
    else:
        subj, n_subjects = _largest_component(subj)
    ys, xs = np.nonzero(subj)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    cx, cy = float(xs.mean() / sw), float(ys.mean() / sh)
    bbox = [float(x0 / sw), float(y0 / sh), float(x1 / sw), float(y1 / sh)]

    # cut off by the frame?
    band = max(2, int(0.01 * max(sh, sw)))
    edges = [subj[:band].mean(), subj[-band:].mean(), subj[:, :band].mean(), subj[:, -band:].mean()]
    cut = bool(max(edges) > 0.12 and area < 0.5)
    edge_px = (subj[:band].any(0).sum() + subj[-band:].any(0).sum() + subj[:, :band].any(1).sum()
               + subj[:, -band:].any(1).sum())
    cut_frac = float(edge_px / max(1.0, np.sqrt(subj.sum()) * 2))

    # ---- focus & acutance at 100% native pixels inside the subject bbox
    s = W / sw
    pad = 0.08
    bx0 = int(max(0, (x0 - pad * (x1 - x0)) * s))
    bx1 = int(min(W, (x1 + pad * (x1 - x0)) * s))
    by0 = int(max(0, (y0 - pad * (y1 - y0)) * s))
    by1 = int(min(H, (y1 + pad * (y1 - y0)) * s))
    crop = full[by0:by1, bx0:bx1]
    f = 1.0
    if max(crop.shape[:2]) > 2200:
        f = 2200 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # Slice subj mask to the exact crop bbox (FIXES alignment when pad touches image borders!)
    sx0 = int(np.clip(round(bx0 / s), 0, sw - 1))
    sx1 = int(np.clip(round(bx1 / s), sx0 + 1, sw))
    sy0 = int(np.clip(round(by0 / s), 0, sh - 1))
    sy1 = int(np.clip(round(by1 / s), sy0 + 1, sh))
    subj_crop = subj[sy0:sy1, sx0:sx1].astype(np.uint8)
    mc = cv2.resize(subj_crop, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    mc = cv2.erode(mc, np.ones((5, 5), np.uint8)).astype(bool)
    if mc.sum() < 50:
        mc = np.ones_like(mc, bool)

    noise = _estimate_noise(g, iso)
    sharp_raw, sharp_peak_raw, acutance = _acutance_metrics(g, mc, noise)
    sharp = float(sharp_raw / (f ** 0.5))
    sharp_peak = float(sharp_peak_raw / (f ** 0.5))

    # Head/eye lobe priority sharpness
    if mode in ("portrait","landscape"):
        cut,cut_frac = False,0.
        point = [.5,.5]
        if faces:
            l,t,r,b = faces[0]
            point = [(l+r)/2,t+(b-t)*.4]
        head_info = dict(head_xy=point, head_sharp=sharp, head_acutance=acutance, eye_signal=0.)
    else:
        head_info = _find_head_region(g, mc, bbox, (bx0, by0, bx1, by1), H, W, noise)

    # Measure at the detected landmark, never award an eye bonus for an unseen eye.
    if animals and not no_subject:
        n_subjects = max(n_subjects, len(animals))
        primary = animals[0]
        point = primary.get("eye") or primary.get("head")
        head_info["eye_signal"] = 0.
        if point:
            mx,my = round(point[0]*(sw-1)),round(point[1]*(sh-1))
            if not subj[max(my-5,0):my+6,max(mx-5,0):mx+6].any():
                point=None
        if point:
            px, py = round(point[0]*W), round(point[1]*H)
            radius = max(18, min(96, int(.06 * min((x1-x0)*s, (y1-y0)*s))))
            roi = full[max(0, py-radius):py+radius, max(0, px-radius):px+radius]
            if roi.size:
                native = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32)/255
                hs, _, ha = _acutance_metrics(native, np.ones_like(native, bool), noise)
                head_info.update(head_xy=point, head_sharp=hs, head_acutance=ha,
                                 eye_signal=min(1.,hs) if primary.get("eye") else 0.)
    # Motion blur: structure-tensor coherence on medium-scale edges + EXIF telephoto risk
    g_sm = cv2.GaussianBlur(g, (0, 0), 1.2)
    gx = cv2.Sobel(g_sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_sm, cv2.CV_32F, 0, 1, ksize=3)
    mag = gx * gx + gy * gy
    strong = mc & (mag > np.percentile(mag[mc], 80))
    if strong.sum() > 20:
        jxx = float(gx[strong].dot(gx[strong]))
        jyy = float(gy[strong].dot(gy[strong]))
        jxy = float(gx[strong].dot(gy[strong]))
        coherence = float(np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-9))
    else:
        coherence = 0.0
    # Handhold / subject-motion risk from EXIF: >1.0 means slower than 1/focal_length
    blur_risk = float(et * (focal or 200.0)) if et and et > 0 else 0.0

    # ---- perch-aware subject vs background focus on a common scale (2048 long side)
    mid = photoio.fit(full, 2048)
    gm = cv2.cvtColor(mid, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lm = np.abs(cv2.Laplacian(gm, cv2.CV_32F, ksize=3))
    sm = cv2.resize(subj.astype(np.uint8), (gm.shape[1], gm.shape[0]), interpolation=cv2.INTER_NEAREST)
    s_in = cv2.erode(sm, np.ones((9, 9), np.uint8)).astype(bool)
    # Exclude the immediate halo AND the perch zone directly under the animal's feet
    bg_excl = cv2.dilate(sm, np.ones((27, 27), np.uint8))
    mh, mw = gm.shape[:2]
    px0, px1 = int(bbox[0] * mw), int(bbox[2] * mw)
    py_bot = int(bbox[3] * mh)
    perch_h = int(0.18 * (bbox[3] - bbox[1]) * mh)
    bg_excl[max(0, py_bot - perch_h // 2):min(mh, py_bot + perch_h), max(0, px0 - 20):min(mw, px1 + 20)] = 1
    s_out = (bg_excl == 0)
    subj_s = _p(lm[s_in], 98, 0.0)
    # 92nd percentile on background so a single sharp twig doesn't trigger false missed-focus
    bg_s = _p(lm[s_out], 92, 0.0)
    bg_s98 = _p(lm[s_out], 98, 0.0)
    focus_ratio = float(subj_s / (bg_s + 1e-3)) if s_out.sum() > 500 else 2.5

    # focus map for the loupe overlay
    fmap = tone.gauss(np.abs(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, cv2.CV_32F)), 3)
    fmap = np.clip(fmap / (np.percentile(fmap, 99.7) + 1e-6), 0, 1)
    cv2.imwrite(str(CACHE_DIR / "focus" / f"{photoio.file_key(path)}.png"), (fmap * 255).astype(np.uint8))

    # ---- Exposure estimated from the embedded preview
    sm8 = small.astype(np.float32) / 255.0
    Y = tone.luma(sm8)
    mx = small.max(axis=2)
    mn = small.min(axis=2)
    clipped = float((mx >= 254).mean())
    # All three channels near white are stronger evidence than one clipped channel.
    subj_clipped = float(((mx[subj] >= 254) & (mn[subj] >= 245)).mean())
    crushed = float((Y < 0.02).mean())
    mean_y = float(Y.mean())
    subj_y = float(Y[subj].mean())

    # background calm/cleanliness
    bg_busy = float((lm[s_out] > 0.35 * max(subj_s, 0.05)).mean()) if s_out.sum() > 500 and subj_s > 0 else 0.1

    # ---- scene embedding (burst grouping) + subject pose embedding (duplicate-pose detection)
    t = cv2.resize(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (24, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t = (t - t.mean()) / (t.std() + 1e-3)
    hsv = cv2.cvtColor(cv2.resize(small, (64, 48)), cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
    hist = hist / (np.linalg.norm(hist) + 1e-6)
    emb = np.concatenate([t / (np.sqrt(len(t)) * 1.25), hist * 0.6]).astype(np.float32)
    emb = emb / (np.linalg.norm(emb) + 1e-6)

    # Subject-only pose embedding (normalized silhouette + grayscale inside subject bbox)
    sb = small[y0:y1, x0:x1]
    if sb.size > 0:
        sg = cv2.resize(cv2.cvtColor(sb, cv2.COLOR_RGB2GRAY), (20, 20), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        sg = (sg - sg.mean()) / (sg.std() + 1e-3)
        sm_p = cv2.resize(subj[y0:y1, x0:x1].astype(np.float32), (20, 20), interpolation=cv2.INTER_AREA).ravel()
        sm_p = (sm_p - sm_p.mean()) / (sm_p.std() + 1e-3)
        pose_emb = np.concatenate([sg * 0.65, sm_p * 0.75]).astype(np.float32)
        pose_emb = pose_emb / (np.linalg.norm(pose_emb) + 1e-6)
    else:
        pose_emb = emb[:64]

    d = {
        "mode": mode, "faces": faces or [], "tonal_span": float(np.ptp(np.percentile(Y,[5,95]))),
        "v": VERSION, "model":segment.available(), "animals": animals or [], "w": W, "h": H, "area": area, "no_subject": bool(no_subject), "cut": cut,
        "cut_frac": cut_frac, "n_subjects": n_subjects, "bg_busy": bg_busy,
        "bbox": bbox, "center": [cx, cy],
        "head_xy": head_info["head_xy"],
        "sharp": sharp, "sharp_peak": sharp_peak, "acutance": acutance,
        "head_sharp": head_info["head_sharp"], "head_acutance": head_info["head_acutance"],
        "eye_signal": head_info["eye_signal"],
        "noise": noise, "focus_ratio": focus_ratio, "bg_s98": bg_s98,
        "coherence": coherence, "blur_risk": blur_risk,
        "iso": iso, "shutter": exif.get("shutter"), "focal": focal,
        "clipped": clipped, "subj_clipped": subj_clipped,
        "crushed": crushed, "mean_y": mean_y, "subj_y": subj_y,
        "emb": [round(float(v), 4) for v in emb],
        "pose_emb": [round(float(v), 4) for v in pose_emb],
    }
    import threading
    tmp = cache_f.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(cache_f)
    return d


def head_crop(path: str, m: dict, size: int = 768) -> np.ndarray:
    """A true 1:1 pixel crop around the detected head/eye lobe (falls back to top of subject)."""
    hi = photoio.embedded_preview(path)
    H, W = hi.shape[:2]
    hxy = m.get("head_xy")
    if hxy and len(hxy) == 2:
        cx, cy = float(hxy[0]) * W, float(hxy[1]) * H
    else:
        x0, y0, x1, y1 = m["bbox"]
        cx = (x0 + x1) / 2 * W
        cy = (y0 + 0.25 * (y1 - y0)) * H
    s = min(size, W, H)
    left = int(np.clip(cx - s / 2, 0, W - s))
    top = int(np.clip(cy - s / 2, 0, H - s))
    return np.ascontiguousarray(hi[top:top + s, left:left + s])


def judge_view(path: str, size: int = 1600) -> np.ndarray:
    """The frame as the AI judge should see it: exposure roughly normalised (RAW has the latitude),
    so an underexposed but good frame isn't judged on its darkness."""
    img = photoio.embedded_preview(path, size).astype(np.float32) / 255.0
    lin = img ** 2.2
    hi = float(np.percentile(tone.luma(lin), 99.5))
    gain = float(np.clip(0.82 / max(hi, 1e-3), 1.0, 4.5))   # up to +2.2 EV, never darken
    out = np.clip(lin * gain, 0, 1) ** (1 / 2.2)
    return (out * 255 + 0.5).astype(np.uint8)


def burst_contact_strip(cands: list[dict], path_fn) -> np.ndarray:
    """Build a labeled side-by-side contact strip for burst comparison AI judging:
    top row = exposure-normalized full frame, bottom row = 1:1 head/eye crop, labeled A, B, C, D."""
    cell_w, top_h, bot_h = 420, 290, 420
    pad = 8
    n = len(cands)
    canvas = np.full((top_h + bot_h + pad * 3, n * (cell_w + pad) + pad, 3), 24, np.uint8)
    for idx, b in enumerate(cands):
        label = chr(ord("A") + idx)
        p = path_fn(b)
        ov = judge_view(p, cell_w)
        hc = head_crop(p, b["m"], cell_w)
        # Fit overview into (cell_w, top_h)
        oh, ow = ov.shape[:2]
        sc = min(cell_w / ow, top_h / oh)
        ov_r = cv2.resize(ov, (max(1, int(ow * sc)), max(1, int(oh * sc))), interpolation=cv2.INTER_AREA)
        hc_r = np.full((bot_h, cell_w, 3), 24, np.uint8)
        dy, dx = (bot_h-hc.shape[0])//2, (cell_w-hc.shape[1])//2
        hc_r[dy:dy+hc.shape[0], dx:dx+hc.shape[1]] = hc
        x = pad + idx * (cell_w + pad)
        oy = pad + (top_h - ov_r.shape[0]) // 2
        ox = x + (cell_w - ov_r.shape[1]) // 2
        canvas[oy:oy + ov_r.shape[0], ox:ox + ov_r.shape[1]] = ov_r
        canvas[pad * 2 + top_h:pad * 2 + top_h + bot_h, x:x + cell_w] = hc_r
        # Crisp label badge
        cv2.rectangle(canvas, (x + 6, pad + 6), (x + 54, pad + 42), (0, 0, 0), -1)
        cv2.putText(canvas, label, (x + 18, pad + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 210, 80), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{label} detail", (x + 8, pad * 2 + top_h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 220, 100), 2, cv2.LINE_AA)
    return canvas


def _technical(m: dict, rel: float, n: int, flags: list) -> float:
    """0..1: how much of the frame is unrecoverable. Calibrated to Nikon Z6II 24MP optics:
    uses multi-scale acutance (immune to contrast saturation), head-lobe sharpness priority,
    shutter-aware motion blur, perch-aware focus ratio, and preview highlight estimates."""
    ac = float(m.get("acutance", 0.0))
    hac = float(m.get("head_acutance", ac))
    sh = float(m.get("sharp", 0.0))
    hsh = float(m.get("head_sharp", sh))

    # Acutance (fine/coarse ratio): <1.8 soft/blurry, 3.0 good, 5.2+ razor crisp on 24MP Nikon Z6II
    ac_score = float(tone.smoothstep(1.75, 5.4, 0.55 * hac + 0.45 * ac))
    # Fine edge magnitude (calibrated for 24MP embedded JPEGs: 0.28 soft -> 1.35 crisp)
    mag_score = float(tone.smoothstep(0.28, 1.35, 0.55 * hsh + 0.45 * sh))
    abs_f = 0.52 * ac_score + 0.48 * mag_score
    focus = abs_f if n < 6 else 0.85 * abs_f + 0.15 * rel

    big = m["area"] >= 0.55
    # Perch-aware focus check: only flag missed focus when background is clearly sharper AND subject isn't crisp
    if m["focus_ratio"] < 0.85 and ac_score < 0.72 and not m["no_subject"] and not big:
        focus *= 0.45
        flags.append("Focus missed (background sharper)")
    elif m["focus_ratio"] < 1.15 and ac_score < 0.60 and not m["no_subject"] and not big:
        focus *= 0.82

    # Shutter- & acutance-aware motion-blur detector (no longer bypassed on high-contrast blurry shots!)
    coh = float(m.get("coherence", 0.0))
    risk = float(m.get("blur_risk", 0.0))
    motion_blur = (
        (coh > 0.68 and ac_score < 0.78)
        or (coh > 0.52 and risk > 2.5 and ac_score < 0.85)
        or (risk > 6.0 and ac_score < 0.65)
    )
    if motion_blur:
        severity = 0.52 if (coh > 0.75 or risk > 5.0) else 0.72
        focus *= severity
        flags.append("Motion blur")

    if abs_f >= 0.76 and not motion_blur and m["focus_ratio"] > 1.25:
        flags.append("Tack sharp")
    elif abs_f < 0.42:
        flags.append("Soft")

    if m.get("eye_signal", 0.0) > 0.35 and abs_f >= 0.60:
        flags.append("Crisp eye" if m.get("animals") else "Crisp detail")

    # Penalize three-channel subject clipping more than general clipping.
    expo = 1.0
    if m["subj_clipped"] > 0.035:
        expo -= min(0.55, (m["subj_clipped"] - 0.02) * 3.0)
        flags.append("Blown highlights on subject")
    elif m["clipped"] > 0.12:
        expo -= 0.08
    if m["subj_y"] < 0.02 and m["mean_y"] < 0.04:
        expo -= 0.25
        flags.append("Severely underexposed")
    elif m["mean_y"] < 0.08:
        flags.append("Dark: recoverable")
    elif m["mean_y"] > 0.90:
        expo -= 0.25
        flags.append("Overexposed")
    return float(np.clip(focus, 0, 1)) * (0.65 + 0.35 * max(0.0, expo))


def intent_for(m, ai):
    kind = ai.get("keeper_type")
    if kind in ("action", "flight"):
        return "action"
    if kind in ("interaction", "behaviour") or m.get("n_subjects",1) > 1:
        return "behaviour"
    if kind in ("environmental", "artistic") or (kind != "portrait" and m["area"] < .03):
        return "environmental"
    return "portrait"


def _heuristic_appeal(m: dict, flags: list, intent="portrait") -> tuple[float, float]:
    """Taste without a model: can this frame become a strong fine-art wildlife picture?"""
    if m["no_subject"]:
        flags.append("No subject")
        return 0.1, 0.1
    a = m["area"]
    struct = 0.28 + 0.72 * float(tone.smoothstep(0.004, 0.030, a))
    if intent == "environmental":
        # Reward context and recognizable detail, not just frame occupancy.
        struct = .77 + .23 * float(tone.smoothstep(.002, .012, a))
    elif intent in ("action","behaviour"):
        struct = .66 + .34 * float(tone.smoothstep(.002, .018, a))
    if a < 0.008:
        flags.append("Tiny subject")
    if m["cut"]:
        cf = m.get("cut_frac", 1.0)
        struct *= 0.85 if cf < 0.25 else 0.62
        flags.append("Subject cut off" if cf >= 0.25 else "Touches frame edge")
    bonus = 0.0
    if m.get("n_subjects", 1) >= 2:
        bonus += 0.10
        flags.append(f"{m['n_subjects']} subjects: interaction?")
    if m.get("eye_signal", 0.0) > 0.35 and intent != "environmental":
        bonus += 0.06
    busy = m.get("bg_busy", 0.1)
    if m["focus_ratio"] > 2.2 and busy < 0.05:
        bonus += 0.08
        flags.append("Clean background")
    elif busy > 0.28:
        bonus -= 0.08
        flags.append("Busy background")
    return float(np.clip(0.64 * struct + bonus, 0, 1)), struct


def score_batch(items: list[dict]) -> list[dict]:
    """items: [{id, timestamp, m: metrics, ai: optional}] -> adds score, flags, burst info in place."""
    valid = [it for it in items if it.get("m")]
    if not valid:
        return items
    # Rank by combined head+subject acutance so relative rank rewards genuine crispness
    ac_vals = np.array([0.6 * it["m"].get("head_acutance", it["m"]["sharp"]) + 0.4 * it["m"].get("acutance", it["m"]["sharp"])
                        for it in valid])
    order = np.searchsorted(np.sort(ac_vals), ac_vals)
    n = len(valid)
    for it, rk in zip(valid, order):
        m = it["m"]
        flags: list = []
        if m.get("mode") in ("landscape","portrait"):
            tech, appeal = scenes.score(m,it.get("ai") or {},flags)
            it.update(intent=m["mode"], score=round(100*tech*(.28+.72*appeal),1),
                      tech=round(100*tech), appeal=round(100*appeal), flags=flags)
            continue
        tech = _technical(m, rk / max(1, n - 1), n, flags)
        ai = it.get("ai") or {}
        intent = it["intent"] = intent_for(m, ai)
        heur, struct = _heuristic_appeal(m, flags, intent)
        appeal = heur
        if ai.get("aesthetic") is not None and not m["no_subject"]:
            rub = ai.get("rubric") or {}
            aq = float(np.clip(ai["aesthetic"], 1, 10)) / 10
            appeal = aq * struct + 0.45 * (heur - 0.64 * struct)
            # Peak action / interaction forgives slight softness (but not missed focus or heavy motion blur)
            if (rub.get("moment", 0) >= 8 and 0.32 < tech < 0.85
                    and "Focus missed (background sharper)" not in flags):
                tech += 0.35 * (1 - tech)
                flags.append("Great moment: softness forgiven")
            elif rub.get("moment", 0) >= 7:
                flags.append("AI: great moment")
            if rub.get("subject", 0) >= 8:
                flags.append("AI: stunning subject")
            if rub.get("light", 0) >= 8:
                flags.append("AI: beautiful light")
            if ai.get("keeper_type") in ("action", "interaction", "behaviour", "flight"):
                flags.append(f"AI: {ai['keeper_type']}")
            if ai.get("eye_visible") is False and intent == "portrait":
                appeal *= 0.86
                flags.append("Eye not visible")
            if ai.get("burst_winner"):
                appeal = min(1.0, appeal + 0.08)
                flags.append("AI: burst pick")
            # Eye sharpness check from vision judge
            if ai.get("subject_sharp") is False or (intent == "portrait" and rub.get("eye", 10) <= 3):
                tech *= (0.78 if ai.get("engine") == "claude" else 0.88)
                flags.append("AI: eye/head soft")
        # A credible visual judgment can rescue a low-contrast frame. Keep
        # penalties for known missed focus and blur, and retain the raw score.
        if (ai.get("subject_sharp") and (ai.get("rubric") or {}).get("technical",0) >= 7
                and not any(f in flags for f in ("Motion blur","Focus missed (background sharper)"))):
            tech = max(tech, .6 * tech + .4 * ai["rubric"]["technical"]/10)
        score = tech * (0.28 + 0.72 * min(1.,appeal))
        if m["no_subject"]:
            score = min(score, 0.15)
        it["score"] = round(100 * float(np.clip(score, 0, 1)), 1)
        it["tech"] = round(100 * tech)
        it["appeal"] = round(100 * min(1.,appeal))
        it["flags"] = flags

    # Two-tier scene- & time-aware burst grouping:
    # 1) Rapid bursts (dt <= 3.5s and reasonable scene continuity), OR
    # 2) Static-perch sequences (same bird on same stump within 25s, high visual similarity >= 0.78)
    valid.sort(key=lambda it: (it.get("timestamp", 0),str(it["id"])))
    burst, prev = 0, None
    for it in valid:
        if prev is not None:
            dt = abs(it.get("timestamp", 0) - prev.get("timestamp", 0))
            sim = float(np.dot(it["m"]["emb"], prev["m"]["emb"]))
            same_rapid = dt <= 3.5 and sim >= 0.42
            same_perch = dt <= 25.0 and sim >= 0.78
            if it["m"].get("mode") != prev["m"].get("mode") or not (same_rapid or same_perch):
                burst += 1
        it["burst"] = burst
        prev = it
    groups: dict = {}
    for it in valid:
        groups.setdefault(it["burst"], []).append(it)
    for g in groups.values():
        g.sort(key=rank_key)
        for r, it in enumerate(g):
            it["burst_rank"] = r
            it["burst_size"] = len(g)
            if r == 0 and len(g) > 1:
                it["flags"].append("Best of burst")
    return items


def _pose_sim(a: dict, b: dict) -> float:
    pa = a.get("m", {}).get("pose_emb")
    pb = b.get("m", {}).get("pose_emb")
    if pa and pb and len(pa) == len(pb):
        return float(np.dot(pa, pb))
    ea, eb = a.get("m", {}).get("emb"), b.get("m", {}).get("emb")
    if ea and eb and len(ea) == len(eb):
        return float(np.dot(ea, eb))
    return 0.0


def auto_select(items: list[dict], threshold: float = 55, per_burst: int = 2) -> list[str]:
    """Pick the best keepers per burst with pose-diversity filtering so near-identical frames
    of a static bird aren't duplicated."""
    out = []
    groups: dict = {}
    for it in items:
        if "score" in it:
            groups.setdefault(it.get("burst", 0), []).append(it)
    for g in groups.values():
        g.sort(key=rank_key)
        best = g[0]["score"]
        picked: list[dict] = []
        for it in g:
            if len(picked) >= per_burst:
                break
            if it["score"] < threshold or it["score"] < best - 9 or "No subject" in it["flags"]:
                continue
            # Pose-diversity gate: skip near-identical duplicates of an already-picked frame
            if picked and any(_pose_sim(it, p) > 0.93 for p in picked):
                continue
            picked.append(it)
            out.append(it["id"])
    return sorted(out)


def rank_key(it):
    return (-it["score"], str(it["id"]))


def annotate_duplicates(batch):
    groups = {}
    for b in batch:
        groups.setdefault(b["burst"], []).append(b)
    for group in groups.values():
        group.sort(key=rank_key)
        for i, b in enumerate(group):
            b["duplicates"] = [p["id"] for p in group[:i] if _pose_sim(b,p) > .93]


def judge_tasks(batch, limit=120):
    # First seat per distinct scene, then buy pose diversity in round-robin order.
    # A positive explicit limit is a hard opt-in cap. Zero means cover every scene.
    groups = {}
    for b in batch:
        m = b["m"]
        if (m.get("mean_y",.5) < .003 or m.get("clipped",0) > .995):
            continue
        groups.setdefault(b["burst"], []).append(b)
    groups = list(groups.values())
    for g in groups:
        g.sort(key=lambda b: (b["m"]["no_subject"], -b["score"], -b["tech"], str(b["id"])))
    groups.sort(key=lambda g:rank_key(g[0]))
    budget = max(len(groups),120) if limit <= 0 else limit
    tasks = [[g[0]] for g in groups[:budget]]
    budget -= len(tasks)
    for _ in range(2):
        for t,g in zip(tasks, groups):
            if not budget:
                return tasks
            remaining = [b for b in g if b not in t and not b["m"]["no_subject"]]
            if remaining:
                t.append(max(remaining, key=lambda b:b["score"] + 12*(1-max(_pose_sim(b,p) for p in t))))
                budget -= 1
    return tasks
