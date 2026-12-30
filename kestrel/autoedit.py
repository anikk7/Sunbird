"""Auto-edit: two-pass subject/support/depth analysis -> orthogonal scene attributes ->
spatially-informed AI / algorithmic Lightroom-grade edit -> adaptive halo backoff & quality guard.

Phase 1 + Phase 2 architecture:
  1. Three Distinct Masks: `subject` (two-pass refined animal matte for detail/colour),
     `support` (focal-plane perch/branch/ground sharing the animal's light), and
     `depth_bg` / `depth_fg` (aspect-preserved 3D depth masks with boundary confidence).
  2. Decoupled Depth Lighting: background bokeh/NR is separated from background darkening,
     scaled by `depth_confidence`, and adaptively backed off if any halo is detected.
  3. Orthogonal Scene Attributes: independent lighting, habitat (with fixed blue-sky detector),
     tonality, colour temperature, subject tonality, depth profile, and composition — each
     dimension controls ONLY its own sliders (no cool-sky backlit birds forced warm!).
  4. Spatially-Informed AI Architect: receives (1) Original, (2) 1:1 High-Res Subject Crop,
     and (3) Labeled 2x2 Spatial Diagnostic Sheet (Mask+Support | 3D Depth | Hotspots | Crop).
  5. Post-Guard Reviewer Sync: reviewer receives the EXACT post-guard recipe matching Image 2,
     judges strictly against the target style/attributes, and can keep the first edit unchanged.
"""
from __future__ import annotations

import copy
import json
import math
import time

import cv2
import numpy as np

from . import ai, depth as D, masks as M, photoio, pipeline, prompts, segment, tone, wildlife, taste, choices, scenes

LOOKS = ["auto", "signature", "natural", "moody", "golden", "high_key", "low_key", "cinematic", "bw"]
DEFAULT_LOOK = "signature"
LOOK_NAMES = {
    "signature": "Light & shadow",
    "natural": "Natural",
    "moody": "Moody spotlight",
    "golden": "Golden light",
    "high_key": "High key",
    "low_key": "Low key (black bg)",
    "cinematic": "Cinematic teal/amber",
    "bw": "Fine-art B&W",
}


# ------------------------------------------------------------------ analysis & attributes

def _weighted_pct(v, w, q):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, q * cw[-1])])


def _looks_like_flower_or_non_animal(disp: np.ndarray, hard: np.ndarray) -> bool:
    """Quick colour/foliage guard so rose/flower subjects
    don't get false heuristic eye masks when AI is off."""
    if hard.sum() < 100:
        return False
    hsv = cv2.cvtColor(np.clip(disp, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0][hard], hsv[..., 1][hard], hsv[..., 2][hard]
    floral_pink = (((H >= 315) | (H <= 8)) & (S > 0.55) & (V > 0.22)).mean()
    leaf_green = ((H >= 65) & (H <= 155) & (S > 0.16) & (V > 0.08)).mean()
    return bool(floral_pink > 0.06 and (floral_pink > 0.25 or leaf_green > 0.25))


def _auto_head_eye(disp: np.ndarray, hard: np.ndarray, bbox: list[float]) -> tuple[list[float], list[float] | None, str]:
    """Locate the likeliest head lobe and (only with strict confidence!) a crisp dark-pupil +
    bright-catchlight eye candidate inside the subject."""
    H, W = hard.shape
    ys, xs = np.nonzero(hard)
    if ys.size < 80:
        return [0.5, 0.4], None, "unknown"
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    cx_m = float(xs.mean() / W)

    y_cut = y0 + 0.30 * bh
    top_x = xs[ys <= y_cut]
    top_y = ys[ys <= y_cut]
    hx = float(top_x.mean() / W) if top_x.size else cx_m
    hy = float(top_y.mean() / H) if top_y.size else (y0 + 0.22 * bh) / H

    g = cv2.cvtColor((np.clip(disp, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    lmin = cv2.erode(g, np.ones((7, 7), np.uint8))
    lmax = cv2.dilate(g, np.ones((7, 7), np.uint8))
    # Strict dark-pupil (< 0.11) + bright specular catchlight (> 0.40) + crisp contrast (> 0.34)
    eye_resp = ((lmin < 0.11) & (lmax > 0.40) & ((lmax - lmin) > 0.34)).astype(np.float32) * lap

    if bw / bh > 1.25:
        zones = [
            (x0, y0, x0 + int(0.42 * bw), y0 + int(0.55 * bh)),
            (x0 + int(0.58 * bw), y0, x1, y0 + int(0.55 * bh)),
        ]
        best_s, best_xy = -1.0, (hx, hy)
        for zx0, zy0, zx1, zy1 in zones:
            zm = hard[zy0:zy1, zx0:zx1]
            if zm.sum() < 40:
                continue
            sc = float(np.percentile(lap[zy0:zy1, zx0:zx1][zm], 98)) + 0.8 * float(np.percentile(eye_resp[zy0:zy1, zx0:zx1][zm], 99.5))
            if sc > best_s:
                best_s = sc
                zys, zxs = np.nonzero(zm)
                best_xy = ((zx0 + float(zxs.mean())) / W, (zy0 + float(zys.mean())) / H)
        hx, hy = best_xy

    dx = (hx - cx_m) / max(1e-3, bbox[2] - bbox[0])
    facing = "right" if dx > 0.06 else "left" if dx < -0.06 else "unknown"

    eye_pt = None
    if not _looks_like_flower_or_non_animal(disp, hard):
        rx_px = max(8, int(0.16 * bw))
        ry_px = max(8, int(0.16 * bh))
        ex0, ex1 = max(0, int(hx * W) - rx_px), min(W, int(hx * W) + rx_px)
        ey0, ey1 = max(0, int(hy * H) - ry_px), min(H, int(hy * H) + ry_px)
        em = hard[ey0:ey1, ex0:ex1]
        if em.sum() > 25:
            er = eye_resp[ey0:ey1, ex0:ex1] * em
            # Strict peak threshold — skip eye mask rather than placing a false bright dot!
            if float(er.max()) > 0.36:
                iy, ix = np.unravel_index(int(np.argmax(er)), er.shape)
                eye_pt = [float((ex0 + ix) / W), float((ey0 + iy) / H)]
    return [hx, hy], eye_pt, facing


def _animal_light_vector(Yd: np.ndarray, hard: np.ndarray, bg_xy: list[float], bg_med: float) -> tuple[list[float], str]:
    """Measure the REAL physical light direction hitting the animal itself."""
    H, W = Yd.shape
    ys, xs = np.nonzero(hard)
    if ys.size < 120:
        return bg_xy, "diffuse"
    cx = float(xs.mean())
    cy = float(ys.mean())
    bw = max(4.0, float(xs.max() - xs.min()))
    bh = max(4.0, float(ys.max() - ys.min()))

    vals = Yd[hard]
    er = cv2.erode(hard.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    rim = hard & ~er
    if er.sum() > 50 and rim.sum() > 35:
        rim_y = float(np.percentile(Yd[rim], 85))
        core_y = float(np.median(Yd[er]))
        if rim_y > core_y + 0.14 and bg_med > core_y + 0.18:
            return [cx / W, max(0.08, (cy - 0.35 * bh) / H)], "back"

    thr = float(np.percentile(vals, 75))
    lit = hard & (Yd >= thr)
    if lit.sum() < 25:
        return bg_xy, "diffuse"
    lys, lxs = np.nonzero(lit)
    w = np.maximum(Yd[lit] - thr + 0.02, 0.01)
    lit_x = float(np.average(lxs, weights=w))
    lit_y = float(np.average(lys, weights=w))

    dx = (lit_x - cx) / bw
    dy = (lit_y - cy) / bh
    if abs(dx) >= 0.075 and abs(dx) >= abs(dy) * 0.85:
        side = "right" if dx > 0 else "left"
        lx = float(np.clip(cx / W + (0.38 if dx > 0 else -0.38), 0.06, 0.94))
        ly = float(np.clip(cy / H + np.clip(dy * 1.4, -0.35, 0.15), 0.08, 0.55))
        return [lx, ly], side
    if dy <= -0.075:
        return [float(np.clip(cx / W + dx * 0.8, 0.15, 0.85)), max(0.06, float(cy / H - 0.38))], "top"
    return bg_xy, "diffuse"


def _find_bright_spots(Yd: np.ndarray, hard: np.ndarray, bg_med: float) -> list[list[float]]:
    H, W = Yd.shape
    bg = ~cv2.dilate(hard.astype(np.uint8), np.ones((19, 19), np.uint8)).astype(bool)
    if bg.sum() < 500:
        return []
    thr = max(0.52, min(0.82, bg_med + 0.28))
    hot = (Yd > thr) & bg
    if hot.mean() < 0.002 or hot.mean() > 0.35:
        return []
    hot_u8 = cv2.morphologyEx(hot.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(hot_u8, 8)
    spots = []
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        frac = area / (H * W)
        if not (0.0012 <= frac <= 0.12):
            continue
        cx, cy = float(cen[i][0] / W), float(cen[i][1] / H)
        rw = float(np.clip(st[i, cv2.CC_STAT_WIDTH] / W * 0.85, 0.05, 0.24))
        rh = float(np.clip(st[i, cv2.CC_STAT_HEIGHT] / H * 0.85, 0.05, 0.28))
        bright = float(Yd[lab == i].mean())
        spots.append((bright * math.sqrt(frac), [cx, cy, rw, rh]))
    spots.sort(key=lambda x: -x[0])
    return [s[1] for s in spots[:2]]


def analyze_attributes(a: dict) -> dict:
    """Classify the photograph along 7 INDEPENDENT orthogonal photographic dimensions
    so every dimension controls ONLY its own sliders (fixing e.g. cool blue-sky backlit birds!)."""
    bg_med = a["bg_med_d"]
    bg_p90 = a["bg_p90_d"]
    sky = a["bg_sky_frac"]
    blue_sky = a["bg_blue_sky_frac"]
    green = a["bg_green_frac"]
    earth = a["bg_earth_frac"]
    warm_bg = a["bg_warm_frac"]
    ls = a["log_std"]
    side = a.get("animal_light_side", "diffuse")

    # 1) Lighting
    if side == "back" or (bg_p90 > 0.72 and a["subj_L50"] < 40 and bg_med > a["subj_med_d"] + 0.16):
        lighting = "rim_backlit"
    elif sky > 0.08 and bg_med > 0.25 and ls > 1.70:
        lighting = "dappled"
    elif side == "left":
        lighting = "directional_left"
    elif side == "right":
        lighting = "directional_right"
    elif side == "top":
        lighting = "top_canopy"
    else:
        lighting = "diffuse"

    # 2) Habitat (fixed blue-sky detection: saturated mid-tone blue sky counts as sky!)
    if sky > 0.30 or blue_sky > 0.18:
        habitat = "sky"
    elif bg_med < 0.12 and green < 0.08 and earth < 0.08:
        habitat = "dark_void"
    elif green >= 0.10 and green >= earth * 0.8:
        habitat = "forest_foliage"
    elif earth >= 0.16:
        habitat = "warm_earth"
    elif bg_med > 0.55 and a["sat_mean"] < 0.18:
        habitat = "water_bright"
    else:
        habitat = "mixed"

    # 3) Tonality (check silhouette BEFORE high_key so dark birds against bright sky stay silhouettes!)
    if a["subj_L50"] < 24 and bg_med > 0.45:
        tonality = "silhouette"
    elif bg_med > 0.56 or (sky > 0.45 and bg_med > 0.42):
        tonality = "high_key"
    elif bg_med <= 0.24:
        tonality = "low_key"
    else:
        tonality = "balanced"

    # 4) Colour temperature (independent of backlight; avoid double-counting blue_sky inside bg_cool_frac!)
    cool_frac = max(blue_sky, a.get("bg_cool_frac", 0.0))
    if cool_frac > 0.16 and warm_bg < 0.18:
        color_temp = "cool"
    elif warm_bg > 0.28 and cool_frac < 0.12:
        color_temp = "warm"
    elif warm_bg > 0.18 and cool_frac > 0.14:
        color_temp = "mixed"
    else:
        color_temp = "neutral"

    # 5) Subject tonality
    if a["subj_L50"] > 68 and a.get("subj_sat", 0) < 0.20:
        subject_tonality = "bright_white"
    elif a["subj_L50"] < 24 and a.get("subj_sat", 0) < 0.28:
        subject_tonality = "dark_plumage"
    elif a.get("subj_sat", 0) >= 0.34:
        subject_tonality = "colorful"
    else:
        subject_tonality = "mid_toned"

    # 6) Depth profile (from confidence-aware depth estimator)
    depth_profile = a.get("depth_profile", "uncertain")

    # 7) Composition
    if a.get("n_subjects", 1) >= 2:
        composition = "multi_subject"
    elif a["area"] >= 0.14:
        composition = "portrait"
    else:
        composition = "environmental"

    # 8) Overarching photographic intent (governs editing priority above measured attributes)
    if tonality == "silhouette" or (lighting == "rim_backlit" and subject_tonality == "dark_plumage" and habitat == "sky"):
        intent = "graphic_silhouette"
    elif tonality == "high_key":
        intent = "high_key_minimalism"
    elif composition == "multi_subject":
        intent = "behavioural_moment"
    elif tonality == "low_key" and subject_tonality != "bright_white" and lighting != "diffuse" and ls >= 1.45 and a["subj_L90"] > 38:
        intent = "chiaroscuro"
    elif composition == "portrait":
        intent = "species_portrait"
    else:
        intent = "environmental_portrait"

    return {
        "intent": intent,
        "lighting": lighting,
        "habitat": habitat,
        "tonality": tonality,
        "color_temp": color_temp,
        "subject_tonality": subject_tonality,
        "depth_profile": depth_profile,
        "composition": composition,
    }


def _attr_label(attrs: dict) -> str:
    it = attrs.get("intent", attrs["tonality"]).replace("_", " ")
    h = attrs["habitat"].replace("_", " ")
    return f"Auto · {it} ({h})"


def analyze(path: str, animals=None) -> dict:
    lin = photoio.load_linear(path, 1024)
    b = photoio.baseline(path)
    H, W = lin.shape[:2]
    S = cv2.resize(segment.subject_mask(path, animals=animals), (W, H))
    dm = cv2.resize(D.depth_map(path), (W, H), interpolation=cv2.INTER_LINEAR)
    x = lin * 2 ** b["baseline"]
    Y = np.maximum(tone.luma(x), 1e-6)
    L = np.log2(Y)
    hard = S > 0.5
    area = float(hard.mean())
    if area < 0.002:
        hard = np.zeros_like(hard)
    disp = tone.curve(x)
    Yd = tone.luma(disp)

    eye_auto = None
    n_subjects = 0
    if hard.sum() > 0:
        n, lab, st, cen = cv2.connectedComponentsWithStats(hard.astype(np.uint8), 8)
        areas = st[1:, cv2.CC_STAT_AREA]
        top_i = int(np.argmax(areas))
        n_subjects = int((areas >= 0.35 * areas[top_i]).sum())
        # For composition bbox, include all major animals in multi-animal frames
        keep = np.isin(lab, np.nonzero(areas >= 0.28 * areas[top_i])[0] + 1)
        ys, xs = np.nonzero(keep)
        bbox = [xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H]
        centroid = [float(xs.mean() / W), float(ys.mean() / H)]
        # Locate head/eye on the primary animal component
        comp = lab == (top_i + 1)
        head, eye_auto, facing = _auto_head_eye(disp, comp, bbox)
        head_x, head_y = head
    else:
        bbox, centroid, head_x, head_y, facing = [0.3, 0.3, 0.7, 0.7], [0.5, 0.5], 0.5, 0.4, "unknown"

    if animals and hard.any():
        primary = animals[0]
        n_subjects = max(n_subjects,len(animals))
        head_x, head_y = primary.get("head", [head_x, head_y])
        eye_auto = primary.get("eye")
        if eye_auto:
            ex, ey = int(eye_auto[0]*(W-1)),int(eye_auto[1]*(H-1))
            if not hard[max(0,ey-4):ey+5,max(0,ex-4):ex+5].any():
                eye_auto = None
        for animal in animals:
            left,top,right,bottom = animal["box"]
            bbox = [min(left,bbox[0]),min(top,bbox[1]),max(right,bbox[2]),max(bottom,bbox[3])]
    bg = ~hard
    bgw = bg.astype(np.float32) + 1e-6
    bl = tone.blur_fast(Yd * bg, 0.08 * max(H, W)) / (tone.blur_fast(bgw, 0.08 * max(H, W)) + 1e-3)
    bl = bl * (1 - cv2.resize(cv2.dilate(hard.astype(np.uint8), np.ones((31, 31), np.uint8)), (W, H)) * 0.7)
    iy, ix = np.unravel_index(int(np.argmax(bl)), bl.shape)
    bg_light_xy = [float(ix / W), float(iy / H)]

    bg_med_d = float(np.median(Yd[bg])) if bg.any() else float(np.median(Yd))
    bg_p90_d = float(np.percentile(Yd[bg], 90)) if bg.sum() > 100 else float(np.percentile(Yd, 90))
    light_xy, animal_light_side = _animal_light_vector(Yd, hard, bg_light_xy, bg_med_d)

    # Confidence-aware 3D depth metrics & contact-aware sky-excluded support mask
    dc = D.depth_confidence(dm, S)
    fg_mask = D.depth_fg_mask(dm, S) if hard.sum() > 80 else np.zeros((H, W), np.float32)
    has_depth_fg = bool((fg_mask > 0.35).mean() > 0.035)
    sup_mask = D.support_mask(dm, S, rgb_disp=disp) if hard.sum() > 80 else np.zeros((H, W), np.float32)
    support_area = float((sup_mask > 0.35).mean())

    # Scene colour composition (with FIXED blue-sky detector: catches mid-tone saturated blue sky too!)
    hsv = cv2.cvtColor(np.clip(disp, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bg_cnt = max(1, bg.sum())
    bg_green_frac = float(((hh >= 58) & (hh <= 165) & (ss >= 0.14) & (vv >= 0.06) & bg).sum() / bg_cnt)
    bg_blue_sky_frac = float(((hh >= 185) & (hh <= 250) & (ss >= 0.14) & (Yd >= 0.28) & bg).sum() / bg_cnt)
    bg_pale_sky_frac = float(((Yd > 0.62) & (ss < 0.26) & bg).sum() / bg_cnt)
    bg_sky_frac = float(min(1.0, bg_blue_sky_frac + bg_pale_sky_frac))
    bg_cool_frac = float(((hh >= 170) & (hh <= 255) & (ss >= 0.12) & (vv >= 0.12) & bg).sum() / bg_cnt)
    subj_warm_frac = float((((hh <= 52) | (hh >= 340)) & (ss >= 0.18) & (vv >= 0.08) & hard).sum() / max(1, hard.sum())) if hard.any() else 0.0
    bg_earth_frac = float(((hh >= 12) & (hh <= 48) & (ss >= 0.12) & (vv >= 0.05) & (vv <= 0.55) & bg).sum() / bg_cnt)
    bg_warm_frac = float(((hh >= 15) & (hh <= 55) & (ss >= 0.22) & (vv >= 0.25) & bg).sum() / bg_cnt)

    if hard.sum() > 100:
        sy_pct = Yd[hard] * 100.0
        subj_y_p35 = float(np.percentile(sy_pct, 35))
        subj_y_p55 = float(np.percentile(sy_pct, 55))
    else:
        subj_y_p35, subj_y_p55 = 30.0, 55.0

    lab = cv2.cvtColor(np.clip(disp, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    L_cie = lab[..., 0]
    subj_L50 = float(np.median(L_cie[hard])) if hard.sum() > 100 else float(np.median(L_cie))
    subj_L90 = float(np.percentile(L_cie[hard], 90)) if hard.sum() > 100 else float(np.percentile(L_cie, 90))

    mx, mn = x.max(axis=2), x.min(axis=2)
    sat = (mx - mn) / (mx + 1e-4)
    sel = (Yd > 0.08) & (Yd < 0.85) & (sat < 0.5)
    if sel.sum() < 500:
        sel = (Yd > 0.05) & (Yd < 0.95)
    rgb = x[sel].mean(axis=0) + 1e-6

    bright_spots = _find_bright_spots(Yd, hard, bg_med_d)
    exif = photoio.read_exif(path)
    out = {
        "W": W, "H": H, "area": area, "n_subjects": n_subjects, "bbox": [float(v) for v in bbox],
        "centroid": centroid, "head": [head_x, head_y], "eye_auto": eye_auto, "facing": facing,
        "light_xy": light_xy, "animal_light_side": animal_light_side,
        "L": L, "S": S, "D": dm, "SUP": sup_mask, "support_area": support_area,
        "Y": Y, "Yd": Yd, "hard": hard,
        "depth_gap": dc["depth_gap"], "depth_conf": dc["confidence"],
        "depth_profile": dc["profile"], "has_depth_fg": has_depth_fg,
        "subj_med_d": float(np.median(Yd[hard])) if hard.any() else float(np.median(Yd)),
        "subj_L50": subj_L50, "subj_L90": subj_L90,
        "subj_y_p35": subj_y_p35, "subj_y_p55": subj_y_p55,
        "bg_med_d": bg_med_d, "bg_p90_d": bg_p90_d,
        "bg_mean_d": float(Yd[bg].mean()) if bg.any() else float(Yd.mean()),
        "bg_green_frac": bg_green_frac, "bg_sky_frac": bg_sky_frac, "bg_blue_sky_frac": bg_blue_sky_frac,
        "bg_cool_frac": bg_cool_frac, "bg_earth_frac": bg_earth_frac, "bg_warm_frac": bg_warm_frac,
        "subj_warm_frac": subj_warm_frac, "bright_spots": bright_spots,
        "rgb_cast": [float(v) for v in rgb], "sat_mean": float(np.mean(sat)),
        "subj_sat": float(np.median(sat[hard & (Yd > 0.03)])) if (hard & (Yd > 0.03)).sum() > 100 else 0.0,
        "log_std": float(np.std(L)), "iso": exif.get("iso") or 0, "disp": disp,
    }
    out["animals"] = animals or []
    out["attrs"] = analyze_attributes(out)
    return out


def _facts(a: dict) -> str:
    at = a["attrs"]
    return (f"attributes: lighting={at['lighting']}, habitat={at['habitat']}, tonality={at['tonality']}, "
            f"color_temp={at['color_temp']}, subject={at['subject_tonality']}, depth={at['depth_profile']} (conf {a['depth_conf']:.2f}); "
            f"subject covers {a['area']*100:.1f}%, bbox {np.round(a['bbox'], 2).tolist()}, ISO {a['iso']:.0f}")


# ------------------------------------------------------------------ building blocks

def _base_tone(a: dict) -> dict:
    P: dict = {}
    L = a["L"]
    flat_L = L.ravel()
    med = float(np.median(flat_L))
    scene_ev = float(np.clip(math.log2(0.14) - med, -1.0, 1.0)) * 0.40
    subj_ev = 0.0
    if a["area"] >= 0.002 and a["subj_L90"] < 52:
        target_L = 46.0 if (a["subj_L50"] < 18 and a.get("subj_sat", 0) < 0.22) else 58.0
        if a["subj_L90"] < target_L:
            subj_ev = float(np.clip(math.log2(_lin(target_L) / max(_lin(a["subj_L90"]), 1e-4)) * 0.58, 0.0, 0.85))
    ev = max(scene_ev, subj_ev) if subj_ev > 0 else scene_ev
    p995 = float(np.percentile(flat_L, 99.5))
    ev = min(ev, math.log2(4.8) - p995)
    ev = float(np.clip(ev, -1.2, 1.25))
    P["exposure"] = round(ev, 2)
    Yx = a["Y"] * 2 ** ev
    hi_frac = float((Yx > 2.0).mean())
    P["highlights"] = -int(np.clip(22 + hi_frac * 900, 22, 78))
    lo_frac = float((Yx < 0.015).mean())
    P["shadows"] = int(np.clip(4 + lo_frac * 60, 4, 22))
    d = tone.curve(Yx)
    p_hi, p_lo = float(np.percentile(d, 99.8)), float(np.percentile(d, 0.5))
    P["whites"] = int(np.clip((0.94 - p_hi) * 150, -20, 35))
    P["blacks"] = int(np.clip(-(p_lo - 0.025) * 320, -35, 10))
    P["blacks"] = min(P["blacks"], -int(P["shadows"] * 0.45))
    ls = a["log_std"]
    P["contrast"] = int(np.clip((1.95 - ls) * 18, 4, 24)) + 8
    if ls < 1.35 and p_lo > 0.07:
        P["dehaze"] = int(np.clip((p_lo - 0.05) * 180, 6, 20))
    r, g, b = a["rgb_cast"]
    strength = 0.18 if a["sat_mean"] < 0.3 else 0.08
    P["temp"] = int(np.clip(-math.log2(r / b) / 0.0075 * strength, -10, 10))
    P["tint"] = int(np.clip(math.log2(g / ((r + b) / 2)) / 0.003 * strength, -6, 6))
    P["vibrance"] = int(np.clip(24 - a["sat_mean"] * 50, 8, 24))
    P["texture"] = 8
    P["clarity"] = 5
    iso = a["iso"] or 0
    nr = 0 if iso < 1600 else 16 if iso < 3200 else 28 if iso < 6400 else 42
    P["detail"] = {"sharpen": 20, "radius": 1.0, "masking": 35, "nr_luma": nr, "nr_color": 30 if iso >= 1600 else 20}
    return P


# ------------------------------------------------------------------ composition

def _crop_anatomy_coverage(hard: np.ndarray, crop: dict) -> float:
    """Fraction of detected animal pixels comfortably inside the crop rectangle."""
    tot = int(hard.sum())
    if tot < 20:
        return 1.0
    H, W = hard.shape
    x0 = max(0, int(round(crop["x"] * W)))
    y0 = max(0, int(round(crop["y"] * H)))
    x1 = min(W, int(round((crop["x"] + crop["w"]) * W)))
    y1 = min(H, int(round((crop["y"] + crop["h"]) * H)))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(hard[y0:y1, x0:x1].sum() / tot)


def auto_crop(a: dict, facing: str, head: list | None, aspect: float | None = None) -> dict | None:
    """Rule-of-thirds crop with lead room and strict anatomy validation.
    Guarantees the full detected animal (including tails, beaks, and secondary subjects)
    remains inside the crop with breathing room — if not, expands or keeps full frame."""
    W, H = a["W"], a["H"]
    if a["area"] < 0.002:
        return None
    hard = a.get("hard")
    if hard is not None and hard.sum() >= 20:
        # Union bounding box of ALL detected animal pixels so no tail/beak/partner is ever cut
        ys, xs = np.nonzero(hard)
        hx0, hy0, hx1, hy1 = xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H
        bx0, by0, bx1, by1 = a["bbox"]
        x0, y0, x1, y1 = min(bx0, hx0), min(by0, hy0), max(bx1, hx1), max(by1, hy1)
    else:
        x0, y0, x1, y1 = a["bbox"]
    ar = aspect or (W / H)
    bw, bh = (x1 - x0) * W, (y1 - y0) * H
    fill = 0.50
    ch = max(bh / fill, bw / fill / ar)
    minimum = .63 if a.get("attrs",{}).get("intent") == "environmental_portrait" else .50
    ch = max(ch, H * minimum, (W * minimum) / ar)
    # Ensure crop is always large enough to hold the complete animal + 5% margin on each side
    min_h_for_animal = max(bh / 0.88, (bw / 0.88) / ar)
    ch = max(ch, min_h_for_animal)
    ch = min(ch, H, W / ar)
    cw = ch * ar
    anchor_x = (head[0] if head else a["centroid"][0]) * W
    anchor_y = (head[1] if head else a["centroid"][1]) * H
    body_x = a["centroid"][0] * W
    if facing == "right":
        fx = 1 / 3
        ax = 0.5 * anchor_x + 0.5 * body_x
    elif facing == "left":
        fx = 2 / 3
        ax = 0.5 * anchor_x + 0.5 * body_x
    else:
        fx = 0.5
        ax = body_x
    left = ax - fx * cw
    if head:
        top = anchor_y - (1 / 3) * ch
    else:
        top = (y0 + y1) / 2 * H - 0.5 * ch
    m = 0.045
    left = min(left, x0 * W - m * cw)
    left = max(left, x1 * W + m * cw - cw)
    top = min(top, y0 * H - m * ch)
    top = max(top, y1 * H + m * ch - ch)
    left = float(np.clip(left, 0, W - cw))
    top = float(np.clip(top, 0, H - ch))
    if cw > 0.95 * W and ch > 0.95 * H:
        return None
    cand = {"x": left / W, "y": top / H, "w": cw / W, "h": ch / H, "angle": 0}
    # Final anatomy safety gate: NEVER return a crop that drops > 3% of the animal mask or omits the head
    if not choices.safe_crop(a, cand):
        return None
    if hard is not None and _crop_anatomy_coverage(hard, cand) < 0.97:
        return None
    if head and not (cand["x"] + 0.03 * cand["w"] <= head[0] <= cand["x"] + 0.97 * cand["w"]
                     and cand["y"] + 0.03 * cand["h"] <= head[1] <= cand["y"] + 0.97 * cand["h"]):
        return None
    return cand


# ------------------------------------------------------------------ helpers & safety rails

def _point(v, a: dict, on_subject: bool | None, pad: float = 0.03):
    if not (isinstance(v, (list, tuple)) and len(v) >= 2 and all(isinstance(t, (int, float)) for t in v[:2])):
        return None
    x, y = float(v[0]), float(v[1])
    if not (0 <= x <= 1 and 0 <= y <= 1):
        return None
    if on_subject is None:
        return [x, y]
    S = a["S"]
    H, W = S.shape
    r = max(1, int(pad * max(H, W)))
    xi, yi = int(x * (W - 1)), int(y * (H - 1))
    patch = S[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1]
    hit = float(patch.max()) if patch.size else 0.0
    if on_subject and hit < 0.3:
        return None
    if on_subject is False and float(S[yi, xi]) > 0.2:
        return None
    return [x, y]


def _limit_separation(subj: dict, bg: dict, look: str, notes: list | None = None):
    cap = {"low_key": 0.9, "moody": 0.65, "signature": 0.55, "high_key": 9}.get(look, 0.45)
    s, b = subj.get("exposure", 0), bg.get("exposure", 0)
    if s - b > cap:
        f = cap / (s - b)
        subj["exposure"], bg["exposure"] = round(s * f, 2), round(b * f, 2)
        if notes is not None:
            notes.append(f"2D separation capped at {cap:.1f} EV to avoid a cutout look")
    for key in ("clarity", "texture"):
        if bg.get(key, 0) < -28:
            bg[key] = -28


GEMMA_TRUSTED = ("subject", "subject_type", "facing", "light_quality", "light_from", "background_type",
                 "limbs_cut", "catchlight", "keeper", "notes", "eye", "head", "distractions")

STYLE_TEXT = {
    "signature": prompts.SIGNATURE_STYLE,
    "natural": "Natural: the photographer's own light and colours, made cleaner, richer and more three-dimensional using 3D depth separation (zero sticker effect).",
    "moody": "Moody: darker and richer via confidence-aware 3D depth_bg falloff into velvety shadow while keeping animal and support united.",
    "golden": "Golden light: warm light aligned with the real light hitting the animal, warm glowing highlights, soft volumetric glow.",
    "high_key": "High key: bright and airy, luminous background, delicate tones, crisp eye and feather detail, zero dark vignette.",
    "low_key": "Low key: the animal and its focal-plane support emerge from a near-black velvety depth background.",
    "cinematic": "Cinematic: rich contrast, subtle emerald-teal lower-midtone shadows and warm amber highlights, film-like 3D depth.",
    "bw": "Fine-art black and white: global saturation -100; use HSL luminance and 3D depth_bg to sculpt strong velvety contrast.",
}

WARMTH_TEXT = {"neutral": "white balance true to the light", "warm": "the photographer likes a slightly warmer rendering",
               "cool": "the photographer likes a slightly cooler rendering"}

CL_GLOBAL = {"temp": (-30, 30), "tint": (-20, 20), "exposure": (-1.5, 1.6), "contrast": (-20, 50),
             "highlights": (-95, 30), "shadows": (-30, 55), "whites": (-40, 50), "blacks": (-55, 25),
             "texture": (-15, 40), "clarity": (-15, 35), "dehaze": (-15, 40), "vibrance": (-30, 50),
             "saturation": (-100, 35), "glow": (0, 55)}
CL_CURVE = {"highlights": (-40, 40), "lights": (-40, 40), "darks": (-40, 40), "shadows": (-40, 40), "black_crush": (-25, 45)}
CL_CAL = {"red_hue": (-45, 45), "red_sat": (-45, 45), "green_hue": (-45, 45), "green_sat": (-45, 45),
          "blue_hue": (-45, 45), "blue_sat": (-45, 45), "shadow_tint": (-30, 30)}
CL_MASK = {"exposure": (-1.4, 1.0), "contrast": (-40, 45), "highlights": (-85, 40), "shadows": (-40, 55),
           "whites": (-45, 45), "blacks": (-45, 40), "temp": (-25, 25), "tint": (-20, 20),
           "saturation": (-65, 45), "vibrance": (-40, 45), "hue_shift": (-40, 40), "clarity": (-30, 35),
           "texture": (-40, 40), "dehaze": (-35, 30), "sharpness": (0, 65), "glow": (0, 60), "noise": (0, 80)}
CL_EYE = {"exposure": (0, 0.55), "clarity": (0, 38), "saturation": (0, 22), "sharpness": (0, 55)}
TONES = {"shadows": (0, 30, 12), "midtones": (25, 70, 12), "highlights": (55, 100, 12)}

VALID_BASES = ("subject", "support", "background", "depth_bg", "depth_fg", "radial", "linear", "whole")
VALID_WITHIN = ("subject", "support", "background", "depth_bg", "depth_fg")
MAX_MASKS = 20


def _num(v, default=0.0) -> float:
    try:
        v = float(v)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _clamp(d: dict | None, table: dict) -> dict:
    d = d or {}
    return {k: round(float(np.clip(_num(d.get(k)), lo, hi)), 3) for k, (lo, hi) in table.items()}


def _clean_mask(m: dict) -> dict | None:
    if not isinstance(m, dict) or m.get("base") not in VALID_BASES:
        return None
    q = {"name": str(m.get("name") or m["base"])[:48], "base": m["base"],
         "invert": bool(m.get("invert")) and m["base"] in ("radial", "linear"),
         "within": m.get("within") if m.get("within") in VALID_WITHIN else "none",
         "tones": m.get("tones") if m.get("tones") in ("all", "shadows", "midtones", "highlights", "custom") else "all"}
    for k in ("cx", "cy", "x1", "y1", "x2", "y2"):
        q[k] = round(float(np.clip(_num(m.get(k)), -0.3, 1.3)), 3)
    q["rx"] = round(float(np.clip(_num(m.get("rx"), 0.3), 0.01, 1.5)), 3)
    q["ry"] = round(float(np.clip(_num(m.get("ry"), 0.3), 0.01, 1.5)), 3)
    q["feather"] = round(float(np.clip(_num(m.get("feather"), 80), 0, 100)), 0)
    q["lum_lo"] = round(float(np.clip(_num(m.get("lum_lo")), 0, 100)), 1)
    q["lum_hi"] = round(float(np.clip(_num(m.get("lum_hi"), 100), 0, 100)), 1)
    h = _num(m.get("hue"), -1)
    q["hue"] = round(h % 360, 1) if h >= 0 else -1
    q["hue_width"] = round(float(np.clip(_num(m.get("hue_width"), 40), 10, 120)), 1)
    q["min_sat"] = round(float(np.clip(_num(m.get("min_sat"), 0.12), 0.02, 0.6)), 3)
    q.update(_clamp(m, CL_MASK))
    if q["base"] == "linear" and math.hypot(q["x2"] - q["x1"], q["y2"] - q["y1"]) < 0.05:
        return None
    if not any(q[k] for k in CL_MASK):
        return None
    return q


def clean_plan(plan: dict) -> dict:
    p = dict(plan)
    p["global"] = _clamp(plan.get("global"), CL_GLOBAL)
    p["tone_curve"] = _clamp(plan.get("tone_curve"), CL_CURVE)
    p["calibration"] = _clamp(plan.get("calibration"), CL_CAL)
    p["eye_adj"] = _clamp(plan.get("eye_adj"), CL_EYE)
    p["vignette"] = round(float(np.clip(_num(plan.get("vignette")), -45, 25)), 1)
    hsl = []
    for h in (plan.get("hsl") or [])[:8]:
        if isinstance(h, dict) and h.get("band") in pipeline.HSL_BANDS:
            hsl.append({"band": h["band"], **{k: round(float(np.clip(_num(h.get(k)), -65, 65)), 1)
                                              for k in ("hue", "sat", "lum")}})
    p["hsl"] = hsl
    g = plan.get("grade") or {}
    p["grade"] = {k: (round(_num(g.get(k)) % 360, 1) if k.endswith("_hue") else
                      round(float(np.clip(_num(g.get(k)), -50, 50)), 1) if k == "balance" else
                      round(float(np.clip(_num(g.get(k)), 0, 30)), 1)) for k in prompts.EDIT_GRADE_KEYS}
    p["masks"] = [q for q in (_clean_mask(m) for m in (plan.get("masks") or [])[:MAX_MASKS]) if q]
    return p


def _mk(name, base, **kw) -> dict:
    m = {"name": name, "base": base, "invert": False, "within": "none", "tones": "all", "cx": 0, "cy": 0,
         "rx": 0.3, "ry": 0.3, "x1": 0, "y1": 0, "x2": 0, "y2": 0, "feather": 80, "lum_lo": 0, "lum_hi": 100,
         "hue": -1, "hue_width": 40, "min_sat": 0.12}
    m.update({k: 0 for k in CL_MASK})
    m.update(kw)
    return m


def _dominant_subject_hues(a: dict, n: int = 2) -> list:
    disp, hard = a["disp"], a["hard"]
    if hard.sum() < 200:
        return []
    hsv = cv2.cvtColor(np.clip(disp, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0][hard], hsv[..., 1][hard], hsv[..., 2][hard]
    sel = (S > 0.22) & (V > 0.08)
    if sel.sum() < 80:
        return []
    hist, edges = np.histogram(H[sel], bins=24, range=(0, 360), weights=S[sel])
    out = []
    for i in np.argsort(hist)[::-1]:
        c = float((edges[i] + edges[i + 1]) / 2)
        if hist[i] < 0.08 * hist.sum() or any(abs((c - o + 180) % 360 - 180) < 40 for o in out):
            continue
        out.append(c)
        if len(out) == n:
            break
    return out


# ------------------------------------------------------------------ attribute-driven algorithmic engine

_INTENT_BRIEF = {
    "environmental_portrait": "Environmental portrait — preserve habitat atmosphere, negative space, and organic light harmony between animal and environment.",
    "species_portrait": "Species portrait — prioritize accurate plumage/coat colour, tactile micro-detail, eye clarity, and clean separation.",
    "behavioural_moment": "Behavioural / multi-subject moment — keep ALL subjects clearly lit, readable, and balanced with room for interaction.",
    "graphic_silhouette": "Graphic silhouette — protect clean negative space, sky/rim luminosity, and bold contour; open face shadows only gently if readable.",
    "chiaroscuro": "Chiaroscuro — strong light hierarchy with a luminous focal-plane animal/perch and deliberate, velvety shadow falloff.",
    "high_key_minimalism": "High-key minimalism — luminous whites/bright background, restrained contrast, zero dark vignette, crisp eye and feather detail.",
}


def _attribute_style_brief(attrs: dict, a: dict) -> str:
    """Build a crisp, non-prescriptive brief from photographic intent + independent attributes."""
    intent = attrs.get("intent", "environmental_portrait")
    lines = [
        f"PHOTOGRAPHIC INTENT: {_INTENT_BRIEF.get(intent, _INTENT_BRIEF['environmental_portrait'])}",
        "MEASURED SCENE ATTRIBUTES (use as factual context — tailor every choice to what this specific photograph needs):",
        f"- Lighting: {attrs['lighting']} (light on animal from {a['animal_light_side']})",
        f"- Habitat: {attrs['habitat']} (green foliage {a['bg_green_frac']*100:.0f}%, sky {a['bg_sky_frac']*100:.0f}%, earth {a['bg_earth_frac']*100:.0f}%)",
        f"- Tonality: {attrs['tonality']} · Natural colour temperature: {attrs['color_temp']}",
        f"- Subject tonality: {attrs['subject_tonality']} · Composition: {attrs['composition']}",
        f"- 3D depth profile: {attrs['depth_profile']} (confidence {a['depth_conf']:.2f}; contact-aware support covers {a.get('support_area', 0)*100:.1f}%)",
    ]
    if attrs["color_temp"] == "cool" or attrs["habitat"] == "sky":
        lines.append("COLOUR NOTE: Preserve clean natural/cool sky tones rather than forcing warm amber onto a cool scene.")
    elif attrs["subject_tonality"] == "bright_white":
        lines.append("EXPOSURE NOTE: Protect delicate white feather/fur highlight texture above all else.")
    return "\n".join(lines)


def _algorithmic_plan(a: dict, d: dict, ai_used: bool = False) -> dict:
    """Zero-sticker, confidence-aware 3D-depth base plan with DECOUPLED bokeh NR vs tonal darkening."""
    b = _base_tone(a)
    g = {k: float(b.get(k, 0)) for k in prompts.EDIT_GLOBAL_KEYS}
    Yd = a["Yd"]
    at = a["attrs"]
    dconf = float(a.get("depth_conf", 0.5))

    p_lo = float(np.percentile(Yd, 0.5))
    if p_lo > 0.055:
        g["dehaze"] = max(g["dehaze"], float(np.clip((p_lo - 0.04) * 140, 5, 20)))
    g["vibrance"] = max(g["vibrance"], 12)

    lx, ly = a["light_xy"]
    cx, cy = a["centroid"]
    lf = d.get("light_from") if d.get("light_from") in ("left", "right", "top", "back") else a.get("animal_light_side", "diffuse")
    if lf == "left":
        lx = min(lx, 0.22)
    elif lf == "right":
        lx = max(lx, 0.78)
    elif lf == "top":
        ly = min(ly, 0.14)
    light_right = lx >= cx

    head_pt = _point(d.get("head"), a, True, 0.05) or a["head"]
    # Respect explicit AI no-eye decision! Only use heuristic eye_auto when AI did not run.
    if ai_used:
        eye_pt = _point(d.get("eye"), a, True, 0.03)
    else:
        eye_pt = a.get("eye_auto")
    dark_animal = at["subject_tonality"] == "dark_plumage"
    bright_animal = at["subject_tonality"] == "bright_white"

    masks = []
    if a["area"] >= 0.002:
        dodge_lo = round(float(np.clip(a.get("subj_y_p55", 50.0) * 0.90, 8.0, 62.0)), 1)
        burn_hi = round(float(np.clip(a.get("subj_y_p35", 30.0) * 1.15, 14.0, 48.0)), 1)
        dim_need = float(np.clip((56.0 - a.get("subj_L90", 50.0)) / 36.0, 0.0, 1.0))

        # 1) ANIMAL MASK: detail, sharpening & colour ONLY (near-zero plain exposure -> ZERO sticker!)
        masks += [
            _mk("Animal feather/fur detail", "subject", texture=24, clarity=10, sharpness=38,
                exposure=0.03, vibrance=8, temp=2 if at["color_temp"] != "cool" else 0),
            _mk("Dodge lit plumage/coat", "subject", tones="custom", lum_lo=dodge_lo, lum_hi=100.0,
                exposure=0.06 if bright_animal else round(0.16 + 0.14 * dim_need, 2),
                highlights=-18 if bright_animal else 0, whites=4 if bright_animal else 14,
                contrast=8, temp=3 if at["color_temp"] != "cool" else 0),
            _mk("Open dark feather detail" if dark_animal else "Sculpt shaded side", "subject",
                tones="custom", lum_lo=0.0, lum_hi=burn_hi,
                **({"shadows": 24, "exposure": 0.10, "contrast": 6, "texture": 12}
                   if dark_animal else {"exposure": -0.10, "blacks": -8})),
        ]
        hx, hy = head_pt
        bw = a["bbox"][2] - a["bbox"][0]
        r = float(np.clip(bw * 0.30, 0.045, 0.18))
        masks.append(_mk("Head & face light", "radial", within="subject", cx=hx, cy=hy,
                         rx=r, ry=r * a["W"] / a["H"], feather=75,
                         exposure=round(0.14 + 0.10 * dim_need, 2), whites=6 if bright_animal else 10,
                         clarity=8, temp=3 if at["color_temp"] != "cool" else 0))
        for hue in _dominant_subject_hues(a):
            masks.append(_mk(f"Plumage/coat glow ({int(hue)}°)", "whole", within="subject", hue=hue, hue_width=45,
                             min_sat=0.16, saturation=14, vibrance=8))

        # 1b) CONTACT-AWARE PERCH / SUPPORT MASK: unite the animal with its immediate perch/branch/ground!
        if a.get("support_area", 0.0) >= 0.012:
            masks.append(_mk("Perch & support harmony", "support", feather=55,
                             exposure=0.05 if at["tonality"] != "high_key" else 0.0,
                             texture=6, temp=2 if at["color_temp"] != "cool" else 0))

        # 2) DECOUPLED 3D BACKGROUND MASKS:
        #    a) Bokeh & NR mask (NO exposure -> always stays creamy even if tonal backoff triggers!)
        #    b) Tonal falloff mask (scaled by depth_confidence so uncertain depth boundaries never halo!)
        masks.append(_mk("3D bokeh & NR", "depth_bg", feather=60, texture=-22, clarity=-14, noise=44))
        depth_tonal_ev = round(-0.22 * (0.35 + 0.65 * dconf), 2)
        bg_temp = -3 if (at["habitat"] == "forest_foliage" and a["bg_earth_frac"] < 0.22) else 0
        masks.append(_mk("3D depth tonal falloff", "depth_bg", feather=65,
                         exposure=depth_tonal_ev, saturation=-4, temp=bg_temp))

        # Bright-spot / sky-hole burn (scaled gently by confidence)
        has_sky = a["bg_sky_frac"] > 0.08
        masks.append(_mk("Burn distant bright spots", "depth_bg", feather=55, tones="highlights",
                         exposure=round((-0.68 if has_sky else -0.45) * (0.45 + 0.55 * dconf), 2),
                         highlights=-52 if has_sky else -34,
                         whites=-20 if has_sky else -12,
                         saturation=-12))

        if a.get("has_depth_fg"):
            masks.append(_mk("3D foreground anchor", "depth_fg", feather=55,
                             exposure=-0.24, blacks=-8, texture=-12, saturation=-5))

        # Targeted distraction burns
        ai_dists = d.get("distractions") or []
        spots = []
        for dd in ai_dists[:2]:
            if isinstance(dd, (list, tuple)) and len(dd) >= 3:
                pt = _point(dd[:2], a, False)
                if pt:
                    rad = float(np.clip(_num(dd[2], 0.10), 0.05, 0.22))
                    spots.append([pt[0], pt[1], rad, rad * a["W"] / a["H"]])
        if not spots:
            spots = a.get("bright_spots") or []
        for idx, sp in enumerate(spots[:2]):
            masks.append(_mk(f"Burn distraction {idx + 1}", "radial", within="depth_bg", tones="highlights",
                             cx=sp[0], cy=sp[1], rx=sp[2], ry=sp[3], feather=90,
                             exposure=-0.45, highlights=-34, saturation=-12))

    # Directional light ONLY when real directional/top/rim light is detected on the animal
    if lf in ("left", "right", "top", "back"):
        warm_l = 8 if at["color_temp"] == "warm" else (4 if at["color_temp"] != "cool" else 0)
        # Skip atmospheric glow & negative dehaze when a dark subject sits against a bright background/sky (avoids haze washout)
        bright_bg_dark_subj = (a.get("bg_med_d", 0.0) > 0.45 and dark_animal) or at["tonality"] == "silhouette"
        glow_amt = 0 if bright_bg_dark_subj else (10 if at["color_temp"] != "cool" else 6)
        masks.append(_mk("Natural directional light", "radial", cx=float(np.clip(lx, 0.05, 0.95)),
                         cy=float(np.clip(ly, 0.06, 0.58)), rx=0.62, ry=0.72, feather=100,
                         exposure=0.20, temp=warm_l, glow=glow_amt, dehaze=0 if bright_bg_dark_subj else -6))
        if lf in ("left", "right"):
            masks.append(_mk("Opposite shadow falloff", "linear", x1=0.0 if light_right else 1.0, y1=0.5,
                             x2=0.42 if light_right else 0.58, y2=0.5,
                             exposure=-0.22, blacks=-8, highlights=-10))

    return {
        "subject": d.get("subject"), "facing": d.get("facing"),
        "eye": eye_pt or [-1, -1], "eyes": [eye_pt] if eye_pt else [], "head": head_pt,
        "limbs_cut": bool(d.get("limbs_cut")), "light_quality": d.get("light_quality"),
        "light_from": lf, "background_type": d.get("background_type"),
        "intent": None, "global": g,
        "tone_curve": {"highlights": 3, "lights": 9, "darks": -7, "shadows": -6, "black_crush": 10},
        "calibration": {"red_hue": 3, "red_sat": 3, "green_hue": 5, "green_sat": 0,
                        "blue_hue": -6, "blue_sat": 5, "shadow_tint": 0},
        "hsl": [],
        "grade": {"shadows_hue": 190, "shadows_amt": 5, "midtones_hue": 40, "midtones_amt": 0,
                  "highlights_hue": 40, "highlights_amt": 7, "balance": 0},
        "vignette": -14, "masks": masks,
        "eye_adj": {"exposure": 0.30, "clarity": 24, "saturation": 10, "sharpness": 38},
    }


def _apply_orthogonal_attributes(p: dict, a: dict, warmth: str):
    """Apply INDEPENDENT orthogonal attribute adjustments — each dimension touches ONLY its own sliders!"""
    g, Ms, gr = p["global"], p["masks"], p["grade"]
    tc, cal = p["tone_curve"], p["calibration"]
    at = a["attrs"]
    dconf = float(a.get("depth_conf", 0.5))
    x0, y0, x1, y1 = a.get("bbox", [0.3, 0.3, 0.7, 0.7])
    hx, hy = a.get("head", [(x0 + x1) / 2, (y0 + y1) / 2])
    scx = 0.55 * ((x0 + x1) / 2) + 0.45 * hx
    scy = 0.55 * ((y0 + y1) / 2) + 0.45 * hy
    dim_need = float(np.clip((60.0 - a.get("subj_L90", 50.0)) / 38.0, 0.0, 1.0))

    def by_name(prefix):
        return next((m for m in Ms if m["name"].startswith(prefix)), None)

    dt = by_name("3D depth tonal falloff")
    bnr = by_name("3D bokeh & NR")
    bs = by_name("Burn distant bright spots")
    dl = by_name("Natural directional light")

    # ---- Dimension 1: INTENT & TONALITY (blacks, chiaroscuro falloff, vignette)
    intent = at.get("intent", "environmental_portrait")
    if intent == "chiaroscuro" or (at["tonality"] == "low_key" and intent not in ("high_key_minimalism", "graphic_silhouette")):
        strong_drama = intent == "chiaroscuro"
        g.update(contrast=g["contrast"] + (10 if strong_drama else 7),
                 blacks=g["blacks"] - (10 if strong_drama else 6),
                 highlights=g["highlights"] - 16,
                 saturation=g["saturation"] - 4, vibrance=max(g["vibrance"], 12),
                 glow=8 if strong_drama else 4)
        tc.update(highlights=4, lights=15 if strong_drama else 11,
                  darks=-13 if strong_drama else -9, shadows=-12 if strong_drama else -8,
                  black_crush=20 if strong_drama else 12)
        # Broad focal-plane canopy light (animal + support share it!) + soft outer corner falloff
        Ms.append(_mk("Focal-plane canopy light", "radial", invert=False, cx=scx, cy=scy,
                      rx=float(np.clip((x1 - x0) * 0.90 + 0.14, 0.22, 0.62)),
                      ry=float(np.clip((y1 - y0) * 0.90 + 0.16, 0.24, 0.68)),
                      feather=100, exposure=round((0.20 if strong_drama else 0.14) + 0.26 * dim_need, 2), whites=10,
                      temp=4 if at["color_temp"] != "cool" else 0, glow=8 if strong_drama else 4))
        Ms.append(_mk("Outer corner falloff", "radial", invert=True, cx=scx, cy=scy,
                      rx=float(np.clip((x1 - x0) * 0.95 + 0.20, 0.28, 0.85)),
                      ry=float(np.clip((y1 - y0) * 0.95 + 0.22, 0.30, 0.92)),
                      feather=100, exposure=-0.48 if strong_drama else -0.32,
                      blacks=-12 if strong_drama else -8, highlights=-20, saturation=-6))
        if dt:
            # Confidence-scaled depth falloff!
            dt.update(exposure=round((-0.40 if strong_drama else -0.28) * (0.30 + 0.70 * dconf), 2),
                      blacks=-10 if strong_drama else -6)
        if bnr:
            bnr.update(texture=-24, clarity=-14, noise=46)
        p["vignette"] = -24 if strong_drama else -16
        p["eye_adj"] = {"exposure": 0.38, "clarity": 26, "saturation": 12, "sharpness": 40}

    elif at["tonality"] == "high_key" or intent == "high_key_minimalism":
        g.update(exposure=g["exposure"] + 0.14, highlights=g["highlights"] - 22, whites=g["whites"] + 8,
                 contrast=g["contrast"] + 4, blacks=max(g["blacks"], -6))
        tc.update(highlights=6, lights=10, darks=-4, shadows=4, black_crush=0)
        if dt:
            dt.update(exposure=0.0, blacks=0, temp=0, saturation=0)
        if bs:
            bs.update(exposure=-0.12, highlights=-22, whites=0)
        p["masks"] = [m for m in Ms if not m["name"].startswith("Opposite shadow")]
        p["vignette"] = 0

    elif at["tonality"] == "silhouette" or intent == "graphic_silhouette":
        g.update(highlights=g["highlights"] - 24, shadows=g["shadows"] + 12, contrast=g["contrast"] + 6)
        tc.update(highlights=4, lights=10, darks=-6, shadows=-4, black_crush=8)
        if dt:
            dt.update(exposure=round(-0.18 * (0.35 + 0.65 * dconf), 2))
        p["vignette"] = -12

    else:  # balanced (species_portrait / environmental_portrait / behavioural_moment)
        g.update(contrast=g["contrast"] + 7, blacks=g["blacks"] - 6, vibrance=max(g["vibrance"], 14))
        tc.update(highlights=4, lights=11, darks=-8, shadows=-6, black_crush=10)
        if dt:
            dt.update(exposure=round(-0.24 * (0.30 + 0.70 * dconf), 2), blacks=-5)
        p["vignette"] = -14 if intent == "environmental_portrait" else -16

    # ---- Dimension 2: HABITAT (green foliage olive shift vs sky luminance control vs warm earth protection)
    hsl_map: dict[str, list[float]] = {}
    if at["habitat"] == "forest_foliage" or a["bg_green_frac"] > 0.08:
        Ms.append(_mk("Olive-emerald forest greens", "whole", within="depth_bg", hue=105, hue_width=85,
                      min_sat=0.08, hue_shift=-14, saturation=-28,
                      exposure=round(-0.22 * (0.40 + 0.60 * dconf), 2), blacks=-6, temp=4))
        hsl_map["yellow"] = [-6, -10, -6]
        hsl_map["green"] = [-6, -10, -10]
    if at["habitat"] == "sky" or a["bg_sky_frac"] > 0.10:
        if at["tonality"] != "high_key":
            hsl_map["blue"] = [-4, -14 if at["color_temp"] == "cool" else -22, -20]
            hsl_map["aqua"] = [-4, -14, -16]
            if bs:
                bs.update(exposure=round(-0.72 * (0.40 + 0.60 * dconf), 2), highlights=-62, whites=-24)
    p["hsl"] = [{"band": k, "hue": v[0], "sat": v[1], "lum": v[2]} for k, v in hsl_map.items()]

    # ---- Dimension 3: COLOUR TEMPERATURE (never forces warm amber onto a cool blue-sky bird!)
    if at["color_temp"] == "cool":
        cal.update(red_hue=2, red_sat=4, green_hue=4, green_sat=0, blue_hue=-6, blue_sat=6, shadow_tint=0)
        gr.update(shadows_hue=205, shadows_amt=5, midtones_hue=40, midtones_amt=0,
                  highlights_hue=42, highlights_amt=5, balance=0)
    elif at["color_temp"] == "warm":
        g["temp"] += 6
        cal.update(red_hue=8, red_sat=10, green_hue=10, green_sat=0, blue_hue=-14, blue_sat=12, shadow_tint=0)
        gr.update(shadows_hue=190, shadows_amt=6, midtones_hue=38, midtones_amt=5,
                  highlights_hue=38, highlights_amt=15, balance=4)
    else:  # neutral / mixed -> signature earthy-olive calibration only when not high-key
        if at["tonality"] != "high_key":
            has_g = a["bg_green_frac"] > 0.05
            cal.update(red_hue=7, red_sat=9 if a["subj_warm_frac"] > 0.15 else 5,
                       green_hue=13 if has_g else 6, green_sat=-5 if has_g else 0,
                       blue_hue=-16 if has_g else -10, blue_sat=12, shadow_tint=0)
            gr.update(shadows_hue=186, shadows_amt=8, midtones_hue=38, midtones_amt=2,
                      highlights_hue=40, highlights_amt=12, balance=-6)
        else:
            cal.update(red_hue=2, red_sat=3, green_hue=3, green_sat=0, blue_hue=-4, blue_sat=4, shadow_tint=0)
            gr.update(shadows_hue=200, shadows_amt=3, midtones_hue=40, midtones_amt=0,
                      highlights_hue=42, highlights_amt=5, balance=10)

    # ---- Dimension 4: LIGHTING (backlight rim glow vs dappled contrast)
    if at["lighting"] == "rim_backlit":
        g["glow"] = max(g.get("glow", 0), 12 if at["color_temp"] == "warm" else 6)
        tc["black_crush"] = min(tc["black_crush"], 10)
        if dl:
            dl.update(exposure=0.26, glow=22 if at["color_temp"] == "warm" else 12, dehaze=-12)
    elif at["lighting"] == "dappled":
        g["highlights"] = min(g["highlights"], -42)
        g["contrast"] = min(40, g["contrast"] + 4)

    # User explicit warmth override
    if warmth == "warm":
        g["temp"] += 10
    elif warmth == "cool":
        g["temp"] -= 10


def _apply_style(p: dict, look: str, warmth: str, a: dict | None = None):
    """Apply an EXPLICIT user-chosen look while respecting depth_confidence & zero-sticker architecture."""
    g, Ms, gr = p["global"], p["masks"], p["grade"]
    tc, cal = p["tone_curve"], p["calibration"]
    a = a or {}
    dconf = float(a.get("depth_conf", 0.5))

    def by_name(prefix):
        return next((m for m in Ms if m["name"].startswith(prefix)), None)

    dt = by_name("3D depth tonal falloff")
    if look == "signature":
        a_sig = copy.copy(a)
        a_sig["attrs"] = {**a["attrs"], "tonality": "low_key" if a.get("bg_sky_frac", 0) < 0.25 else "balanced"}
        _apply_orthogonal_attributes(p, a_sig, warmth)
        return
    elif look == "natural":
        a_nat = copy.copy(a)
        a_nat["attrs"] = {**a["attrs"], "intent":"species_portrait", "tonality": "high_key" if a["attrs"]["tonality"] == "high_key" else "balanced"}
        _apply_orthogonal_attributes(p, a_nat, warmth)
        return
    elif look == "moody":
        g.update(exposure=g["exposure"] - 0.10, contrast=g["contrast"] + 10, blacks=g["blacks"] - 14)
        tc.update(highlights=2, lights=12, darks=-14, shadows=-16, black_crush=22)
        if dt:
            dt.update(exposure=round(-0.48 * (0.30 + 0.70 * dconf), 2), blacks=-12)
        p["vignette"] = -30
    elif look == "golden":
        a_g = copy.copy(a)
        a_g["attrs"] = {**a["attrs"], "color_temp": "warm", "lighting": "rim_backlit"}
        _apply_orthogonal_attributes(p, a_g, warmth)
        return
    elif look == "high_key":
        a_h = copy.copy(a)
        a_h["attrs"] = {**a["attrs"], "tonality": "high_key"}
        _apply_orthogonal_attributes(p, a_h, warmth)
        return
    elif look == "low_key":
        g.update(contrast=g["contrast"] + 16, blacks=g["blacks"] - 22)
        tc.update(highlights=4, lights=16, darks=-20, shadows=-22, black_crush=30)
        if dt:
            dt.update(exposure=round(-0.78 * (0.35 + 0.65 * dconf), 2), blacks=-18)
        p["vignette"] = -38
    elif look == "cinematic":
        tc.update(highlights=4, lights=14, darks=-12, shadows=-12, black_crush=18)
        cal.update(red_hue=10, red_sat=8, green_hue=16, green_sat=-6, blue_hue=-24, blue_sat=18, shadow_tint=0)
        gr.update(shadows_hue=195, shadows_amt=15, highlights_hue=38, highlights_amt=15)
        g["contrast"] += 10
        if dt:
            dt.update(exposure=round(-0.34 * (0.35 + 0.65 * dconf), 2))
    elif look == "bw":
        g["saturation"] = -100
        tc.update(highlights=6, lights=16, darks=-14, shadows=-16, black_crush=22)
        cal.update(red_hue=0, red_sat=0, green_hue=0, green_sat=0, blue_hue=0, blue_sat=0, shadow_tint=0)
        p["hsl"] = [{"band": "orange", "hue": 0, "sat": 0, "lum": 20}, {"band": "yellow", "hue": 0, "sat": 0, "lum": 10},
                    {"band": "blue", "hue": 0, "sat": 0, "lum": -25}, {"band": "green", "hue": 0, "sat": 0, "lum": -18}]
        gr.update(shadows_amt=0, highlights_amt=0, midtones_amt=0)
    if look != "bw":
        if warmth == "warm":
            g["temp"] += 10
        elif warmth == "cool":
            g["temp"] -= 10


def _collect_eyes(plan: dict, a: dict, d: dict | None = None, ai_used: bool = False) -> list[list[float]]:
    """Collect validated visible animal eyes.
    FIX: If an AI vision model ran and explicitly returned no visible eye (eye=[-1,-1], eyes=[])
    or a non-animal subject, NEVER override it with the heuristic eye detector!"""
    src = d if d else plan
    if ai_used and src.get("subject_type") in ("none", "other"):
        return []
    raw = []
    if isinstance(src.get("eyes"), list):
        raw.extend(src["eyes"])
    if src.get("eye") is not None:
        raw.append(src["eye"])
    out = []
    for pt in raw:
        v = _point(pt, a, True, 0.035)
        if v and not any(math.hypot(v[0] - o[0], v[1] - o[1]) < 0.035 for o in out):
            out.append(v)
        if len(out) >= 4:
            break
    if out:
        return out
    # Only fall back to heuristic eye detection when NO AI vision model ran!
    if not ai_used and a.get("eye_auto"):
        return [a["eye_auto"]]
    return []


def plan_to_params(plan: dict, a: dict, d: dict | None = None, ai_used: bool = False) -> dict:
    p = clean_plan(plan)
    P = pipeline.defaults()
    P["detail"] = _base_tone(a)["detail"]
    if a.get("animals"):
        P["_animals"] = a["animals"]
    for k, v in p["global"].items():
        P[k] = v
    P["tone_curve"] = dict(p["tone_curve"])
    P["calibration"] = dict(p["calibration"])
    for h in p["hsl"]:
        P["hsl"][h["band"]] = [h["hue"], h["sat"], h["lum"]]
    gr = p["grade"]
    P["grade"] = {
        "shadows": [gr["shadows_hue"], gr["shadows_amt"]],
        "midtones": [gr["midtones_hue"], gr["midtones_amt"]],
        "highlights": [gr["highlights_hue"], gr["highlights_amt"]],
        "balance": gr["balance"],
    }
    P["vignette"] = {"amount": p["vignette"], "midpoint": 38, "feather": 78}

    has_subject = a["area"] >= 0.002
    masks = []
    for i, m in enumerate(p["masks"]):
        if m["base"] in ("subject", "support", "background", "depth_bg", "depth_fg") and not has_subject:
            continue
        adj = {k: m[k] for k in CL_MASK if m[k]}
        kind = {"whole": "luminance"}.get(m["base"], m["base"])
        kw = {"id": f"auto_{m['base']}{i}", "name": f"{m['name']} ✨", "adj": adj, "invert": m["invert"]}
        if kind == "radial":
            kw["geom"] = {"cx": m["cx"], "cy": m["cy"], "rx": m["rx"], "ry": m["ry"], "angle": 0}
            kw["feather"] = m["feather"]
        elif kind == "linear":
            kw["geom"] = {"x1": m["x1"], "y1": m["y1"], "x2": m["x2"], "y2": m["y2"]}
        elif kind in ("subject", "background"):
            kw["feather"] = 30 if kind == "subject" else 40
        elif kind in ("depth_bg", "depth_fg", "support"):
            kw["feather"] = m["feather"] if m["feather"] else 55
        if m["within"] != "none" and has_subject:
            kw["intersect"] = m["within"]
        if m["tones"] in TONES:
            lo, hi, soft = TONES[m["tones"]]
            kw["range"] = {"lo": lo, "hi": hi, "soft": soft}
        elif m["tones"] == "custom" and m["lum_hi"] > m["lum_lo"]:
            kw["range"] = {"lo": m["lum_lo"], "hi": m["lum_hi"], "soft": 10}
        new = M.new_mask(kind, **kw)
        if kind == "luminance" and "range" not in kw:
            new["range"] = None
        if m["hue"] >= 0:
            new["hue_range"] = {"hue": m["hue"], "width": m["hue_width"], "min_sat": m["min_sat"]}
        masks.append(new)

    if has_subject:
        eyes = _collect_eyes(plan, a, d, ai_used=ai_used)
        ea = {k: v for k, v in p["eye_adj"].items() if v}
        if eyes and ea:
            ea_full = dict(ea)
            ea_full.setdefault("whites", 14)
            bw = a["bbox"][2] - a["bbox"][0]
            r = float(np.clip(bw * 0.045, 0.008, 0.028))
            for idx, eye in enumerate(eyes):
                nm = "Eye ✨" if len(eyes) == 1 else f"Eye {idx + 1} ✨"
                mid = "auto_eye" if idx == 0 else f"auto_eye{idx}"
                masks.append(M.new_mask(
                    "radial", id=mid, name=nm, feather=75,
                    geom={"cx": eye[0], "cy": eye[1], "rx": r, "ry": r * a["W"] / a["H"], "angle": 0},
                    adj=dict(ea_full),
                ))
    P["masks"] = masks
    return P


def _params_to_plan_view(P: dict, orig_plan: dict) -> dict:
    """Convert the EXACT post-guard rendered parameters `P` back into the schema-shaped recipe
    dict so EDITOR_REVIEW always sees the exact settings that rendered Image 2 (never stale!)."""
    out = dict(clean_plan(orig_plan))
    out["global"] = {k: round(float(P.get(k, 0)), 3) for k in prompts.EDIT_GLOBAL_KEYS}
    out["tone_curve"] = {k: round(float(P.get("tone_curve", {}).get(k, 0)), 2) for k in prompts.EDIT_CURVE_KEYS}
    out["calibration"] = {k: round(float(P.get("calibration", {}).get(k, 0)), 2) for k in prompts.EDIT_CAL_KEYS}
    out["vignette"] = round(float(P.get("vignette", {}).get("amount", 0)), 1)
    gr = P.get("grade", {})
    out["grade"] = {
        "shadows_hue": round(float(gr.get("shadows", [210, 0])[0]), 1),
        "shadows_amt": round(float(gr.get("shadows", [210, 0])[1]), 1),
        "midtones_hue": round(float(gr.get("midtones", [30, 0])[0]), 1),
        "midtones_amt": round(float(gr.get("midtones", [30, 0])[1]), 1),
        "highlights_hue": round(float(gr.get("highlights", [45, 0])[0]), 1),
        "highlights_amt": round(float(gr.get("highlights", [45, 0])[1]), 1),
        "balance": round(float(gr.get("balance", 0)), 1),
    }
    hsl = []
    for b in pipeline.HSL_BANDS:
        v = P.get("hsl", {}).get(b, [0, 0, 0])
        if any(abs(c) > 0.1 for c in v):
            hsl.append({"band": b, "hue": round(float(v[0]), 1), "sat": round(float(v[1]), 1), "lum": round(float(v[2]), 1)})
    out["hsl"] = hsl
    ms = []
    for m in P.get("masks", []):
        if str(m.get("id", "")).startswith("auto_eye"):
            continue
        base = "whole" if m.get("type") == "luminance" else m.get("type")
        if base not in VALID_BASES:
            continue
        g = m.get("geom") or {}
        rng = m.get("range")
        hr = m.get("hue_range")
        adj = m.get("adj") or {}
        row = _mk(str(m.get("name", base)).replace(" ✨", ""), base,
                  invert=bool(m.get("invert")),
                  within=m.get("intersect") or "none",
                  tones="custom" if rng else "all",
                  lum_lo=float(rng.get("lo", 0)) if rng else 0.0,
                  lum_hi=float(rng.get("hi", 100)) if rng else 100.0,
                  hue=float(hr.get("hue", -1)) if hr else -1,
                  hue_width=float(hr.get("width", 40)) if hr else 40.0,
                  min_sat=float(hr.get("min_sat", 0.12)) if hr else 0.12,
                  feather=float(m.get("feather", 60)),
                  cx=float(g.get("cx", 0)), cy=float(g.get("cy", 0)),
                  rx=float(g.get("rx", 0.3)), ry=float(g.get("ry", 0.3)),
                  x1=float(g.get("x1", 0)), y1=float(g.get("y1", 0)),
                  x2=float(g.get("x2", 0)), y2=float(g.get("y2", 0)))
        for k in CL_MASK:
            if k in adj:
                row[k] = round(float(adj[k]), 3)
        ms.append(row)
    out["masks"] = ms
    return out


# ------------------------------------------------------------------ 3-ring halo detector & adaptive backoff guard

COLOR_KEYS = ("temp", "tint")


def _scale_color(P: dict, base_wb: tuple, f: float):
    bt, bn = base_wb
    P["temp"] = round(bt + (P.get("temp", 0) - bt) * f, 2)
    P["tint"] = round(bn + (P.get("tint", 0) - bn) * f, 2)
    for z in ("shadows", "midtones", "highlights"):
        if z in P.get("grade", {}):
            P["grade"][z][1] = round(P["grade"][z][1] * f, 2)
    for band, v in P.get("hsl", {}).items():
        P["hsl"][band] = [round(v[0] * f, 2), v[1], v[2]]
    for m in P.get("masks", []):
        if m.get("color"):
            m["color"]["amount"] = round(m["color"].get("amount", 0) * f, 1)
        for k in COLOR_KEYS:
            if k in (m.get("adj") or {}):
                m["adj"][k] = round(m["adj"][k] * f, 2)


def _stats(img_u8: np.ndarray, S: np.ndarray, in_ring: np.ndarray, out_ring: np.ndarray, far_ring: np.ndarray) -> dict:
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = lab[..., 0] / 2.55, lab[..., 1] - 128, lab[..., 2] - 128
    lit = L > 8
    C = np.hypot(A, B)
    out = {
        "a": float(A[lit].mean()) if lit.any() else 0.0,
        "b": float(B[lit].mean()) if lit.any() else 0.0,
        "L": float(L.mean()), "Lstd": float(L.std()),
        "Lp02": float(np.percentile(L, 2)),
        "clip": float((img_u8.max(axis=2) >= 254).mean() * 100),
    }
    for name, m in (("s", S), ("g", ~S), ("i", in_ring), ("r", out_ring), ("f", far_ring)):
        mm = m & lit
        if m.sum() > 80:
            out[name + "L"] = float(np.median(L[m]))
            out[name + "L90"] = float(np.percentile(L[m], 90))
        if mm.sum() > 100:
            out[name + "C"] = float(C[mm].mean())
            out[name + "a"], out[name + "b"] = float(A[mm].mean()), float(B[mm].mean())
    return out


def _lin(L: float) -> float:
    f = (L + 16) / 116
    return f ** 3 if f > 6 / 29 else (f - 4 / 29) * 3 * (6 / 29) ** 2


def _sep_ev(st: dict, k1: str = "sL", k2: str = "rL") -> float:
    return float(np.log2(max(_lin(st[k1]), 1e-4) / max(_lin(st[k2]), 1e-4)))


def _halo_delta(o: dict, e: dict) -> float:
    """Objective 3-ring halo metric (CIE L* units): measures outer-vs-far ring profile shift
    plus extra weight when the outer ring forms a non-monotonic overshoot/undershoot halo."""
    if not all(k in o and k in e for k in ("rL", "fL")):
        return 0.0
    diff = float(abs((e["rL"] - e["fL"]) - (o["rL"] - o["fL"])))
    # Extra sensitivity when outer ring creates a non-monotonic bright/dark ring relative to BOTH inner and far
    if "iL" in e and "iL" in o:
        e_overshoot = (e["rL"] > max(e["iL"], e["fL"]) + 2.5) or (e["rL"] < min(e["iL"], e["fL"]) - 2.5)
        o_overshoot = (o["rL"] > max(o["iL"], o["fL"]) + 2.5) or (o["rL"] < min(o["iL"], o["fL"]) - 2.5)
        if e_overshoot and not o_overshoot:
            diff *= 1.25
    return diff


class _Meter:
    """Renders an edit next to the untouched photo and measures 3-ring boundary halo & tone stats."""

    def __init__(self, path: str, size: int = 640, animals=None):
        self.path, self.size = path, size
        self.orig = pipeline.to_u8(pipeline.render_path(path, pipeline.defaults(), size, apply_crop=False))
        H, W = self.orig.shape[:2]
        self.S = cv2.resize(segment.subject_mask(path, animals=animals), (W, H)) > 0.5
        long = max(H, W)
        r_in = max(2, int(0.012 * long))
        r_out = max(3, int(0.015 * long))
        r_far0 = max(5, int(0.025 * long))
        r_far1 = max(10, int(0.065 * long))
        su8 = self.S.astype(np.uint8)
        k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        self.in_ring = self.S & ~(cv2.erode(su8, k(r_in)) > 0)
        self.out_ring = (cv2.dilate(su8, k(r_out)) > 0) & ~self.S
        self.far_ring = (cv2.dilate(su8, k(r_far1)) > 0) & ~(cv2.dilate(su8, k(r_far0)) > 0)
        self.o = _stats(self.orig, self.S, self.in_ring, self.out_ring, self.far_ring)

    def measure(self, P: dict) -> tuple[dict, np.ndarray]:
        img = pipeline.to_u8(pipeline.render_path(self.path, P, self.size, apply_crop=False))
        return _stats(img, self.S, self.in_ring, self.out_ring, self.far_ring), img

    def facts(self, e: dict, e_no2d: dict | None = None) -> str:
        o = self.o
        hd = _halo_delta(o, e)
        parts = [
            f"overall lightness {o['L']:.0f} -> {e['L']:.0f} (0-100)",
            f"darkest 2% blacks L* {o['Lp02']:.1f} -> {e['Lp02']:.1f}",
            f"tonal spread {o['Lstd']:.1f} -> {e['Lstd']:.1f}",
            f"clipped pixels {o['clip']:.1f}% -> {e['clip']:.1f}%",
            f"3-ring edge halo_delta: {hd:.1f} L* (keep <= 3.2 L*)",
        ]
        if "iL" in o and "rL" in o and "iL" in e and "rL" in e:
            parts.append(f"silhouette inner vs outer ring: {_sep_ev(o, 'iL', 'rL'):+.2f} EV -> {_sep_ev(e, 'iL', 'rL'):+.2f} EV")
            if e_no2d and "iL" in e_no2d and "rL" in e_no2d:
                seam = _sep_ev(e, "iL", "rL") - _sep_ev(e_no2d, "iL", "rL")
                parts.append(f"2D mask seam_cliff: {seam:+.2f} EV (keep <= +0.28 EV)")
        if "sL90" in o and "sL90" in e:
            parts.append(f"animal lightness median / lit 10%: {o['sL']:.0f}/{o['sL90']:.0f} -> {e['sL']:.0f}/{e['sL90']:.0f}")
        if "gC" in o and "gC" in e:
            parts.append(f"background chroma {o['gC']:.1f} -> {e['gC']:.1f}")
        return "; ".join(parts)


_DEPTH_TONAL_KEYS = ("exposure", "blacks", "highlights", "whites", "shadows", "contrast")


def _scale_depth_tonal(P: dict, factor: float):
    """Scale ONLY tonal adjustments on `depth_bg` masks while keeping background NR & bokeh smoothing at 100%!"""
    for m in P.get("masks", []):
        if m.get("type") == "depth_bg" or m.get("intersect") == "depth_bg":
            adj = m.get("adj") or {}
            for k in _DEPTH_TONAL_KEYS:
                if k in adj and adj[k]:
                    adj[k] = round(adj[k] * factor, 3)


def guard(path: str, P: dict, a: dict | None = None, strict: bool = True, warmth: str = "neutral",
          notes: list | None = None, size: int = 640, meter: _Meter | None = None,
          look: str = DEFAULT_LOOK) -> dict:
    """Zero-sticker, adaptive-halo-backoff quality guard:
    - NEVER adds more darkening to `depth_bg` when a halo is detected!
    - Instead, tests stepped `depth_bg` tonal strengths (0.65 -> 0.40 -> 0.25 -> 0.12) while keeping
      background bokeh/NR untouched, retaining the strongest depth lighting that passes the halo check."""
    P = pipeline.normalize(copy.deepcopy(P))
    notes = notes if notes is not None else []
    base = _base_tone(a) if a else {"temp": 0, "tint": 0}
    base_wb = (base.get("temp", 0), base.get("tint", 0))
    mt = meter or _Meter(path, size, P.get("_animals"))
    o = mt.o
    dramatic = look in ("signature", "moody", "low_key", "cinematic", "golden")
    cast_lim_a = 4.5 if strict else (10.0 if dramatic else 8.5)
    cast_lim_b = 4.5 if strict else (14.0 if dramatic else 9.0)
    seam_cap = 0.24 if strict else 0.30
    halo_lim = 3.2
    fixed = set()

    def is_2d(m, kind):
        return m.get("type") == kind or m.get("intersect") == kind

    plain = lambda m: not m.get("range") and not m.get("hue_range")
    subj_ms = [m for m in P["masks"] if is_2d(m, "subject")]
    bg_2d_ms = [m for m in P["masks"] if is_2d(m, "background")]
    has_depth_tonal = any((m.get("type") == "depth_bg" or m.get("intersect") == "depth_bg")
                          and any((m.get("adj") or {}).get(k, 0) for k in _DEPTH_TONAL_KEYS)
                          for m in P["masks"])
    subj = next((m for m in subj_ms if m.get("type") == "subject" and plain(m)), None)
    mono = P.get("saturation", 0) <= -60

    for _ in range(3):
        e, _img = mt.measure(P)
        changed = False
        # 1) Unintended colour cast
        da, db = e["a"] - o["a"], e["b"] - o["b"]
        lim_pos = cast_lim_b + (6 if warmth == "warm" else 0)
        lim_neg = cast_lim_b + (6 if warmth == "cool" else 0)
        over = max(abs(da) / cast_lim_a, (db / lim_pos) if db > 0 else (-db / lim_neg))
        if over > 1.08 and not mono:
            _scale_color(P, base_wb, max(0.35, 1 / over))
            fixed.add("colour cast")
            changed = True

        # 2) Objective 2D seam-cliff check + adaptive depth-tonal halo backoff
        if all(k in o and k in e for k in ("iL", "rL")):
            hd = _halo_delta(o, e)
            seam = 0.0
            if subj_ms or bg_2d_ms:
                P_no2d = copy.deepcopy(P)
                P_no2d["masks"] = [m for m in P_no2d["masks"]
                                   if not (is_2d(m, "subject") or is_2d(m, "background"))]
                e0, _ = mt.measure(P_no2d)
                seam = _sep_ev(e, "iL", "rL") - _sep_ev(e0, "iL", "rL") if "iL" in e0 and "rL" in e0 else 0.0

            if seam > seam_cap:
                for m in subj_ms:
                    for k in ("exposure", "shadows", "whites"):
                        if m["adj"].get(k, 0) > 0:
                            m["adj"][k] = round(m["adj"][k] * 0.65, 3)
                for m in bg_2d_ms:
                    if m["adj"].get("exposure", 0) < 0 and not m.get("range"):
                        m["adj"]["exposure"] = round(m["adj"]["exposure"] * 0.50, 3)
                fixed.add("2D cutout seam")
                changed = True

            if hd > halo_lim and "depth halo backoff" not in fixed:
                # Dampen 2D clarity/exposure slightly AND test stepped depth_bg tonal multipliers,
                # keeping the strongest version that clears halo_lim (never worsening depth halos!).
                for m in subj_ms:
                    if m["adj"].get("clarity", 0) > 8:
                        m["adj"]["clarity"] = round(m["adj"]["clarity"] * 0.72, 1)
                    if m["adj"].get("exposure", 0) > 0.12:
                        m["adj"]["exposure"] = round(m["adj"]["exposure"] * 0.72, 3)
                if has_depth_tonal:
                    best_P = P
                    best_hd = hd
                    for mult in (0.65, 0.40, 0.25, 0.12):
                        cand = copy.deepcopy(P)
                        _scale_depth_tonal(cand, mult)
                        ec, _ = mt.measure(cand)
                        chd = _halo_delta(o, ec)
                        if chd < best_hd:
                            best_hd = chd
                            best_P = cand
                        if chd <= halo_lim:
                            break
                    if best_P is not P:
                        P = best_P
                        # Refresh mask refs after replacing P
                        subj_ms = [m for m in P["masks"] if is_2d(m, "subject")]
                        bg_2d_ms = [m for m in P["masks"] if is_2d(m, "background")]
                        subj = next((m for m in subj_ms if m.get("type") == "subject" and plain(m)), None)
                fixed.add("depth halo backoff")
                changed = True

        # 3) Never make the animal duller than original
        if not mono and subj is not None and "sC" in o and "sC" in e and o["sC"] > 4 and e["sC"] < 0.90 * o["sC"]:
            subj["adj"]["saturation"] = round(min(28, subj["adj"].get("saturation", 0) + (0.98 - e["sC"] / o["sC"]) * 90), 1)
            fixed.add("subject colour")
            changed = True

        # 4) Keep animal luminous via broad focal-plane radial / gentle global lift
        if ("sL90" in e and e["sL90"] < 48 and e["sL90"] <= o.get("sL90", 0) + 22 and "dim animal" not in fixed
                and not mono and P.get("exposure", 0) < 2.0 and look != "silhouette"):
            ev = float(np.clip(np.log2(_lin(54) / max(_lin(e["sL90"]), 1e-4)), 0.12, 0.42))
            spot = next((m for m in P["masks"] if m.get("type") == "radial" and not m.get("invert")
                         and not m.get("intersect") and (m.get("adj") or {}).get("exposure", 0) > 0), None)
            if spot is not None:
                spot["adj"]["exposure"] = round(min(0.80, spot["adj"].get("exposure", 0) + ev * 0.65), 2)
                P["exposure"] = round(P.get("exposure", 0) + ev * 0.35, 2)
            else:
                P["exposure"] = round(P.get("exposure", 0) + ev * 0.85, 2)
            fixed.add("dim animal")
            changed = True

        # 5) Never flatter than original
        if e["Lstd"] < 0.95 * o["Lstd"]:
            P["contrast"] = round(min(50, P.get("contrast", 0) + 10), 1)
            P["tone_curve"]["black_crush"] = round(min(36, P["tone_curve"].get("black_crush", 0) + 4), 1)
            P["shadows"] = round(P.get("shadows", 0) * 0.75, 1)
            fixed.add("flatness")
            changed = True

        # 6) Don't blow out highlights that weren't blown
        if e["clip"] > o["clip"] + 1.0:
            P["highlights"] = round(max(-100, P.get("highlights", 0) - 16), 1)
            P["whites"] = round(P.get("whites", 0) - 10, 1)
            fixed.add("clipped highlights")
            changed = True

        if not changed:
            break
    # A later exposure correction can reintroduce a halo. Recheck the final
    # recipe and back off only as far as necessary on difficult edges.
    final_stats = mt.measure(P)[0] if changed else e
    residual = _halo_delta(o,final_stats)
    if residual > halo_lim:
        best = P
        for strength in (.85,.7,.5,.3):
            candidate=scale_params(P,strength)
            delta=_halo_delta(o,mt.measure(candidate)[0])
            if delta < residual:
                residual,best=delta,candidate
            if delta <= halo_lim:
                break
        if best is not P:
            P=best
            fixed.add("residual halo")
        if residual>halo_lim:
            notes.append("Check subject edges at full size")
    if fixed:
        notes.append("Quality guard refined: " + ", ".join(sorted(fixed)))
    return P


# ------------------------------------------------------------------ spatial visual inputs for the architect

def _subject_crop(path: str, P: dict, a: dict, size: int = 900) -> np.ndarray:
    """A ~1:1 view of the animal + immediate perch/boundary (used both for original architect input & review)."""
    full = pipeline.render_path(path, P, 2400, apply_crop=False)
    H, W = full.shape[:2]
    x0, y0, x1, y1 = a["bbox"]
    cx, cy = (x0 + x1) / 2 * W, (y0 + y1) / 2 * H
    side = int(np.clip(max((x1 - x0) * W, (y1 - y0) * H) * 1.35, 340, min(H, W)))
    l = int(np.clip(cx - side / 2, 0, W - side))
    t = int(np.clip(cy - side / 2, 0, H - side))
    crop = pipeline.to_u8(full[t:t + side, l:l + side])
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA) if side > size else crop


def _spatial_diagnostic_sheet(a: dict, crop_box: dict | None = None) -> np.ndarray:
    """Build a crisp 2x2 labeled spatial diagnostic image so the AI architect actually SEES:
      - Top-Left: Two-pass Animal Mask (RED) + Focal-Plane Support Mask (CYAN) overlay
      - Top-Right: Colour-Coded 3D Depth Map (Inferno) + depth confidence badge
      - Bottom-Left: Exposure & Distraction Hotspots (YELLOW = competing brights, BLUE = deep shadows)
      - Bottom-Right: Proposed Composition Crop Box on full frame (for framing awareness)."""
    disp_u8 = pipeline.to_u8(a["disp"])
    H, W = disp_u8.shape[:2]
    cw = 512
    ch = max(128, int(round(cw * H / max(1, W))))
    base = cv2.resize(disp_u8, (cw, ch), interpolation=cv2.INTER_AREA)

    # Panel 1: Subject (RED) + Support (CYAN) overlay
    s = cv2.resize(a["S"], (cw, ch), interpolation=cv2.INTER_LINEAR)[..., None]
    sup = cv2.resize(a["SUP"], (cw, ch), interpolation=cv2.INTER_LINEAR)[..., None]
    p1 = base.astype(np.float32) * 0.65
    p1 += s * np.array([235, 35, 35], np.float32) * 0.55
    p1 += sup * np.array([30, 210, 235], np.float32) * 0.42
    p1 = np.clip(p1, 0, 255).astype(np.uint8)

    # Panel 2: Inferno 3D Depth Map
    dm = cv2.resize(a["D"], (cw, ch), interpolation=cv2.INTER_LINEAR)
    p2 = cv2.cvtColor(cv2.applyColorMap((np.clip(dm, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    # Panel 3: Exposure & Distraction Hotspots
    yd = cv2.resize(a["Yd"], (cw, ch), interpolation=cv2.INTER_AREA)
    hard_s = cv2.resize(a["hard"].astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
    bg_s = ~hard_s
    bg_thr = max(0.48, float(np.percentile(yd[bg_s], 90))) if bg_s.sum() > 100 else 0.70
    hot_bg = (yd >= bg_thr) & bg_s
    crushed = yd <= 0.04
    p3 = (base.astype(np.float32) * 0.50).astype(np.uint8)
    p3[hot_bg] = np.clip(p3[hot_bg].astype(np.float32) * 0.35 + np.array([255, 210, 30]) * 0.65, 0, 255).astype(np.uint8)
    p3[crushed] = np.clip(p3[crushed].astype(np.float32) * 0.5 + np.array([40, 110, 255]) * 0.5, 0, 255).astype(np.uint8)
    for sp in a.get("bright_spots", []):
        cv2.ellipse(p3, (int(sp[0] * cw), int(sp[1] * ch)),
                    (max(4, int(sp[2] * cw)), max(4, int(sp[3] * ch))), 0, 0, 360, (255, 80, 30), 2)

    # Panel 4: Proposed Composition Crop Overlay
    p4 = base.copy()
    if crop_box:
        cx0 = int(round(crop_box["x"] * cw))
        cy0 = int(round(crop_box["y"] * ch))
        cx1 = int(round((crop_box["x"] + crop_box["w"]) * cw))
        cy1 = int(round((crop_box["y"] + crop_box["h"]) * ch))
        dim = (p4.astype(np.float32) * 0.45).astype(np.uint8)
        dim[cy0:cy1, cx0:cx1] = p4[cy0:cy1, cx0:cx1]
        p4 = dim
        cv2.rectangle(p4, (cx0, cy0), (cx1, cy1), (255, 230, 120), 2)
        for t in (1 / 3, 2 / 3):
            tx = int(cx0 + (cx1 - cx0) * t)
            ty = int(cy0 + (cy1 - cy0) * t)
            cv2.line(p4, (tx, cy0), (tx, cy1), (255, 255, 255), 1)
            cv2.line(p4, (cx0, ty), (cx1, ty), (255, 255, 255), 1)

    labels = [
        f"1. Animal (RED) + Support (CYAN) | {a['area']*100:.1f}%",
        f"2. 3D Depth Map | conf {a['depth_conf']:.2f} ({a['depth_profile']})",
        "3. Hotspots (YELLOW=distractions, BLUE=shadows)",
        "4. Proposed Crop Frame" if crop_box else "4. Full Frame (no crop)",
    ]
    for img, lbl in zip((p1, p2, p3, p4), labels):
        cv2.rectangle(img, (0, 0), (cw, 26), (12, 12, 12), -1)
        cv2.putText(img, lbl, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 225, 120), 1, cv2.LINE_AA)

    vsep = np.full((ch, 4, 3), 230, np.uint8)
    top = np.hstack([p1, vsep, p2])
    bot = np.hstack([p3, vsep, p4])
    hsep = np.full((4, top.shape[1], 3), 230, np.uint8)
    return np.vstack([top, hsep, bot])


def _editor_facts(a: dict) -> str:
    at = a["attrs"]
    x0, y0, x1, y1 = a["bbox"]
    p_lo = float(np.percentile(a["Yd"], 0.5))
    spots = a.get("bright_spots") or []
    sp_txt = (f"; distracting bright background spots near {[[round(v, 2) for v in s[:2]] for s in spots]}" if spots else "")
    return (f"intent={at.get('intent', 'environmental_portrait')}; "
            f"attributes: lighting={at['lighting']}, habitat={at['habitat']}, tonality={at['tonality']}, "
            f"color_temp={at['color_temp']}, subject_tonality={at['subject_tonality']}, "
            f"depth_profile={at['depth_profile']} (conf {a['depth_conf']:.2f}, gap {a['depth_gap']:.2f}), "
            f"composition={at['composition']}; "
            f"subject box x {x0:.2f}-{x1:.2f}, y {y0:.2f}-{y1:.2f} ({a['area'] * 100:.1f}% of frame), "
            f"contact-aware support {a.get('support_area', 0)*100:.1f}%; "
            f"key light on animal from {a['animal_light_side']} near ({a['light_xy'][0]:.2f}, {a['light_xy'][1]:.2f}); "
            f"foreground clutter closer than subject: {a['has_depth_fg']}; "
            f"bg green {a['bg_green_frac']*100:.0f}%, bg blue/pale sky {a['bg_sky_frac']*100:.0f}%, "
            f"bg earth {a['bg_earth_frac']*100:.0f}%; darkest 0.5% at {p_lo:.2f}; ISO {a['iso']:.0f}"
            + _animal_lightness(a) + sp_txt)


def _animal_lightness(a: dict) -> str:
    if a["hard"].sum() < 200:
        return ""
    return f"; animal CIE L* median / lit 10%: {a['subj_L50']:.0f}/{a['subj_L90']:.0f}"


def _style_text(look: str, a: dict, warmth: str) -> str:
    if look == "auto":
        base = _attribute_style_brief(a["attrs"], a)
    else:
        base = STYLE_TEXT.get(look, STYLE_TEXT["natural"]) + "\n" + _attribute_style_brief(a["attrs"], a)
    return base + "\nColour preference: " + WARMTH_TEXT.get(warmth, WARMTH_TEXT["neutral"]) + "."


def _frontier_usable(engine: str | None) -> bool:
    if engine in ai.FRONTIER_PROVIDERS:
        return True
    if engine not in (None, "auto"):
        return False
    for p in ai.FRONTIER_PROVIDERS:
        if not ai.provider_installed(p):
            continue
        if ai.limit_info(p) is not None:
            continue
        st = ai._state.get(p)
        if not st or not (st["ok"] is False and time.time() - st["checked"] < 600):
            return True
    return False


def _single(path: str, look: str = "auto", warmth: str = "neutral", engine: str | None = None,
              crop: bool = True, aspect: float | None = None, review: bool = True,
              architect_model: str | None = None, reviewer_engine: str | None = None,
              reviewer_model: str | None = None, animals=None, examples=(), direction="", mode="animal") -> dict:
    """Photo-adaptive edit using two-pass segmentation, orthogonal attributes, confidence-aware
    decoupled 3D depth masks, spatial diagnostic sheet, and independent Architect + Reviewer providers/models."""
    arch_prov, arch_mod = ai.resolve_role("architect", engine, architect_model)
    a = analyze(path, animals)
    # The upper-lobe heuristic is specific to perched birds. Avoid
    # local brightening and eye masks on fur, ears, and whiskers.
    if mode=="animal" and not animals:
        a["eye_auto"] = None
        a["head"] = a["centroid"]
        a["facing"] = "unknown"
    at = a["attrs"]
    notes: list = []
    explicit_look = look if look in LOOK_NAMES else None
    effective_look = explicit_look or at["tonality"]
    look_label = LOOK_NAMES[explicit_look] if explicit_look else _attr_label(at)
    notes.append(
        f"Attributes: {at['tonality']} · {at['habitat']} · {at['lighting']} · {at['color_temp']} · "
        f"depth {at['depth_profile']} ({a['depth_conf']:.2f})"
    )

    proposed_crop = auto_crop(a, a["facing"], a.get("eye_auto") or a["head"], aspect) if (crop and a["area"] >= 0.002) else None

    plan, used, err, d = None, "off", None, {}
    used_arch_model = ""
    disp = pipeline.to_u8(a["disp"])
    style_brief = _style_text("auto" if not explicit_look else explicit_look, a, warmth)

    style_brief += taste.brief(examples) + direction
    if examples:
        notes.append(f"Style guidance from {len(examples)} similar rated photos")
    if arch_prov != "off" and _frontier_usable(arch_prov):
        prompt = prompts.EDITOR.replace("{style}", style_brief).replace("{facts}", _editor_facts(a))
        orig_crop = _subject_crop(path, pipeline.defaults(), a, size=768)
        diag = _spatial_diagnostic_sheet(a, proposed_crop)
        plan, used, err = ai.ask(
            prompt, [disp, orig_crop, diag], arch_prov, prompts.EDITOR_SCHEMA,
            model=arch_mod or None, allow_failover=True, status_notes=notes, frontier_only=True,
        )
        if plan is not None:
            used_arch_model = (arch_mod if used == arch_prov else "") or ai.default_model(used)

    if plan is None and arch_prov in ("auto", "gemma"):
        g_mod = (arch_mod if arch_prov == "gemma" else "") or ai.default_model("gemma")
        d, used, err2 = ai.ask(prompts.ART_DIRECTOR.replace("{facts}", _facts(a)), [disp], "gemma",
                               prompts.ART_SCHEMA, model=g_mod)
        d = {k: v for k, v in (d or {}).items() if k in GEMMA_TRUSTED}
        err = err2 if not d else err
        if d:
            used_arch_model = g_mod
            notes.append(f"Scene directed by local AI ({g_mod}) + confidence-aware 3D depth engine")

    if plan:
        corrected = choices.corrections(plan, a)
        if corrected:
            retry = analyze(path, corrected)
            if retry["area"] >= .002:
                animals, a, at = corrected, retry, retry["attrs"]
                effective_look = explicit_look or at["tonality"]
                look_label = LOOK_NAMES[explicit_look] if explicit_look else _attr_label(at)
                notes.append("Architect corrected animal selection. Rebuilt masks and depth.")
            else:
                plan["limbs_cut"] = True
                notes.append("Uncertain subject. Retained the full composition.")
    frontier_made = plan is not None
    ai_used = frontier_made or bool(d)
    if frontier_made:
        d = plan
    else:
        plan = _algorithmic_plan(a, d, ai_used=bool(d))
        if explicit_look:
            _apply_style(plan, explicit_look, warmth, a)
        else:
            _apply_orthogonal_attributes(plan, a, warmth)

    if mode=="animal" and not frontier_made:
        if not animals and not _point(d.get("head"),a,True,.05):
            plan["masks"] = [m for m in plan["masks"] if not m["name"].startswith("Head & face")]
        for mask in plan["masks"]:
            mask["name"] = (mask["name"].replace("feather/fur","surface").replace("plumage/coat","detail")
                            .replace("Plumage/coat","Subject").replace("feather detail","detail")
                            .replace("Perch & support","Ground & support"))
    meter = _Meter(path, 640, animals)
    P = plan_to_params(plan, a, d=d if not frontier_made else None, ai_used=ai_used)
    if not frontier_made:
        taste.adapt(P, examples)
    strict = not frontier_made and (explicit_look == "natural" or at["tonality"] == "high_key")
    P = guard(path, P, a, strict=strict, warmth=warmth, notes=notes, meter=meter, look=effective_look)

    has_subject = a["area"] >= 0.002

    def _compute_crop(cur_d: dict, cur_plan: dict, cur_ai_used: bool) -> tuple[dict | None, str, list | None, list]:
        fac = cur_d.get("facing") if cur_d.get("facing") in ("left", "right", "toward", "away", "unknown") else a["facing"]
        ey_list = _collect_eyes(cur_plan, a, d=cur_d if not frontier_made else None, ai_used=cur_ai_used)
        ey = ey_list[0] if ey_list else None
        hd = _point(cur_d.get("head"), a, True, 0.05) or a["head"]
        if not crop or not has_subject or cur_d.get("limbs_cut"):
            return None, fac, ey, hd
        return auto_crop(a, fac, ey or hd, aspect), fac, ey, hd

    # Compute & attach the proposed final crop BEFORE review so the reviewer sees the ACTUAL exported composition!
    init_crop, init_facing, init_eye, init_head = _compute_crop(d, plan, ai_used)
    init_limbs_cut = bool(d.get("limbs_cut"))
    facing, eye, head = init_facing, init_eye, init_head
    P["crop"] = init_crop

    if d.get("limbs_cut"):
        P["_keep_frame"] = True
    # Independent visual Reviewer (can be same as Architect, a different frontier provider, or off!)
    rev_prov, rev_mod = ai.resolve_role("reviewer", reviewer_engine, reviewer_model,
                                        fallback_provider=used if frontier_made else "off",
                                        fallback_model=used_arch_model)
    review_info = None
    if review and rev_prov not in ("off", "none", None):
        # Only run automatic full-recipe review with frontier providers (or if explicitly requested as gemma)
        can_review = (rev_prov in ai.FRONTIER_PROVIDERS) or (rev_prov == "auto" and frontier_made) or (reviewer_engine == "gemma")
        if can_review:
            try:
                if init_crop:
                    init_crop = choices.compose(path, P, a, rev_prov, rev_mod, notes, aspect)
                    P["crop"] = init_crop
                e, img = meter.measure(P)
                P0 = copy.deepcopy(P)
                P0["masks"] = [m for m in P0["masks"] if m.get("type") not in ("subject", "background")
                               and m.get("intersect") not in ("subject", "background")]
                e0, _ = meter.measure(P0)
                post_guard_plan = _params_to_plan_view(P, plan)
                crop_fact = (f"; active crop box x={init_crop['x']:.2f}..{init_crop['x']+init_crop['w']:.2f}, "
                             f"y={init_crop['y']:.2f}..{init_crop['y']+init_crop['h']:.2f} (facing={facing}; set limbs_cut=true to keep full frame)"
                             if init_crop else f"; full frame kept (facing={facing}, limbs_cut={bool(d.get('limbs_cut'))})")
                rp = (prompts.EDITOR_REVIEW.replace("{style}", style_brief)
                      .replace("{facts}", meter.facts(e, e0) + crop_fact)
                      .replace("{plan}", json.dumps(post_guard_plan, separators=(",", ":"))))
                orig_full = pipeline.to_u8(pipeline.render_path(path, pipeline.defaults(), 1024, apply_crop=False))
                edited_final = pipeline.to_u8(pipeline.render_path(path, P, 1024, apply_crop=True))
                plan2, used2, err2 = ai.ask(
                    rp, [orig_full, edited_final, _subject_crop(path, P, a)],
                    rev_prov, prompts.EDITOR_REVIEW_SCHEMA, model=rev_mod or None,
                    allow_failover=True, status_notes=notes, frontier_only=(rev_prov != "gemma"),
                )
                if plan2:
                    rev_mod_actual = (rev_mod if used2 == rev_prov else "") or ai.default_model(used2)
                    review_info = {
                        "provider": used2, "model": rev_mod_actual,
                        "critique": plan2.get("verdict"), "issues": plan2.get("issues") or [],
                        "kept_unchanged": bool(plan2.get("keep_unchanged")),
                    }
                    r_lbl = f"{used2} ({rev_mod_actual})"
                    if plan2.get("keep_unchanged"):
                        notes.append(f"Reviewed by {r_lbl} & kept unchanged: " + str(plan2.get("verdict") or "")[:180])
                    else:
                        notes.append(f"Reviewed & refined by {r_lbl}: " + str(plan2.get("verdict") or "")[:180])
                        merged = {k: v for k, v in plan2.items() if k not in ("verdict", "issues", "keep_unchanged")}
                        plan = {**plan, **merged}
                        # Sync reviewer's anatomy/composition corrections into `d` so final crop honors them!
                        d = {**d, **{k: merged[k] for k in ("subject", "facing", "eye", "eyes", "head",
                                                            "limbs_cut", "light_quality", "light_from", "background_type")
                                     if k in merged}}
                        frontier_made = True
                        ai_used = True
                        P = guard(path, plan_to_params(plan, a, ai_used=True), a, strict=False, warmth=warmth,
                                  notes=notes, meter=meter, look=effective_look)
                elif err2:
                    notes.append(f"Review ({rev_prov}) skipped: {err2}"[:160])
            except Exception as ex:
                notes.append(f"Review ({rev_prov}) skipped: {ex}"[:160])

    P["_look_name"] = look_label
    P["_look"] = effective_look
    final_crop, facing, eye, head = _compute_crop(d, plan, ai_used)
    comp_changed = (
        facing != init_facing
        or head != init_head
        or eye != init_eye
        or bool(d.get("limbs_cut")) != init_limbs_cut
    )
    if d.get("limbs_cut"):
        P["_keep_frame"] = True
        final_crop = None
    else:
        P.pop("_keep_frame", None)
        if init_crop is not None and not comp_changed:
            final_crop = init_crop
    P["crop"] = final_crop
    if not has_subject:
        notes.append("No clear subject found: global edit and light shaping only")
    if crop and has_subject:
        if d.get("limbs_cut"):
            notes.append("Full frame kept (wingtip, tail, limb, or reviewer composition preference)")
        elif final_crop:
            notes.append(f"Crop retains {100*final_crop['w']*final_crop['h']:.0f}% of source pixels")

    summary = {
        "look": explicit_look or "auto", "attributes": at, "look_name": look_label, "warmth": warmth,
        "engine": used, "architect_model": used_arch_model, "ai_error": err,
        "review": review_info, "subject": d.get("subject"),
        "facing": facing, "light_from": d.get("light_from") or a["animal_light_side"],
        "light_quality": d.get("light_quality"), "background_type": d.get("background_type"),
        "depth_confidence": a["depth_conf"],
        "ai_notes": plan.get("intent") or d.get("notes"), "notes": notes,
        "masks": [m["name"] for m in P["masks"]],
    }
    return {"params": P, "summary": summary}


# ------------------------------------------------------------------ strength & refine

GLOBAL_SCALABLE = ["temp", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "texture",
                   "clarity", "dehaze", "vibrance", "saturation", "glow", "sharpness"]


def scale_params(P: dict, k: float) -> dict:
    """Blend an edit with neutral: k=0 -> untouched, 1 -> as is, 1.5 -> stronger."""
    P = copy.deepcopy(pipeline.normalize(P))
    for key in GLOBAL_SCALABLE:
        P[key] = round(P[key] * k, 3)
    for key in P.get("tone_curve", {}):
        P["tone_curve"][key] = round(P["tone_curve"][key] * k, 2)
    for key in P.get("calibration", {}):
        P["calibration"][key] = round(P["calibration"][key] * k, 2)
    for band in P["hsl"]:
        P["hsl"][band] = [round(v * k, 2) for v in P["hsl"][band]]
    for z in ("shadows", "midtones", "highlights"):
        P["grade"][z][1] = round(P["grade"][z][1] * k, 2)
    P["vignette"]["amount"] = round(P["vignette"]["amount"] * k, 1)
    for m in P["masks"]:
        m["adj"] = {kk: round(v * k, 3) for kk, v in (m.get("adj") or {}).items()}
        if m.get("color"):
            m["color"]["amount"] = round(m["color"].get("amount", 0) * k, 1)
    return P


def _edit_facts(path: str, P: dict, after: np.ndarray) -> str:
    H, W = after.shape[:2]
    S = cv2.resize(segment.subject_mask(path,animals=P.get("_animals")), (W, H)) > 0.5 if not P.get("crop") else None
    y = tone.luma(after.astype(np.float32) / 255.0)
    mx = after.max(axis=2)
    parts = [f"overall brightness {y.mean():.2f}", f"clipped highlights {100 * (mx >= 254).mean():.1f}%",
             f"crushed blacks {100 * (y < 0.02).mean():.1f}%"]
    if S is not None and S.any() and (~S).any():
        ys, yb = float(np.median(y[S])), float(np.median(y[~S]))
        parts += [f"subject median {ys:.2f} vs background median {yb:.2f}",
                  f"subject clipped {100 * (mx[S] >= 254).mean():.1f}%"]
    for m in P.get("masks", []):
        if m.get("type") in ("subject", "background", "depth_bg") and not m.get("range") and not m.get("hue_range"):
            parts.append(f"{m['name']} exposure {m.get('adj', {}).get('exposure', 0):+.2f} EV")
    parts.append(f"vignette {P.get('vignette', {}).get('amount', 0)}")
    return "; ".join(parts)


def refine(path: str, P: dict, engine: str | None = None, model: str | None = None) -> dict:
    P = pipeline.normalize(P)
    rev_prov, rev_mod = ai.resolve_role("reviewer", engine, model)
    if rev_prov in ("off", "none", None):
        return {"params": P, "summary": {"engine": "off", "ai_error": "Reviewer is set to Off — no AI call was made."}}
    before = pipeline.to_u8(pipeline.render_path(path, pipeline.defaults(), 1024, apply_crop=True))
    after = pipeline.to_u8(pipeline.render_path(path, P, 1024))
    mode = P.get("_subject_mode")
    if mode in ("portrait", "landscape"):
        used, error, reason = scenes.adjust(P, mode, [before,after], rev_prov, rev_mod, "Review the second image against the first.")
        return {"params": P, "summary": {"engine": used,"ai_error": error,"critique": reason}}
    look = P.get("_look") or DEFAULT_LOOK
    style = P.get("_look_name") or LOOK_NAMES.get(look, "Light & shadow")
    prompt = prompts.CRITIC.replace("{facts}", _edit_facts(path, P, after)).replace("{style}", style)
    d, used, err = ai.ask(prompt, [before, after], rev_prov, prompts.CRITIC_SCHEMA, model=rev_mod or None)
    if not d:
        return {"params": P, "summary": {"engine": used, "ai_error": err}}
    adj = d.get("adjustments") or {}
    trust = 1.0 if used in ai.FRONTIER_PROVIDERS else 0.65

    def val(k):
        v = adj.get(k)
        if not isinstance(v, (int, float)):
            return 0.0
        lim = prompts.CRITIC_LIMITS[k]
        return round(float(np.clip(v, -lim, lim)) * trust, 3)

    for k in ("exposure", "contrast", "highlights", "shadows", "whites", "blacks", "temp", "tint",
              "vibrance", "saturation", "clarity"):
        if val(k):
            lo = -5 if k == "exposure" else -100
            P[k] = round(float(np.clip(P.get(k, 0) + val(k), lo, -lo)), 2)
    if val("vignette"):
        P["vignette"]["amount"] = float(np.clip(P["vignette"]["amount"] + val("vignette"), -100, 100))
    by_id = {m.get("id"): m for m in P["masks"]}
    plain = lambda m: not m.get("range") and not m.get("hue_range") and not m.get("intersect")
    for alias, test in (("auto_subject", lambda m: m.get("type") == "subject" and plain(m)),
                        ("auto_bg", lambda m: m.get("type") in ("depth_bg", "background") and plain(m)
                         and (m.get("adj") or {}).get("exposure", 0) != 0),
                        ("auto_glow", lambda m: m.get("type") == "radial" and not m.get("invert")
                         and (m.get("adj") or {}).get("exposure", 0) > 0 and not m.get("intersect"))):
        if alias not in by_id:
            hit = next((m for m in P["masks"] if test(m)), None)
            if hit:
                by_id[alias] = hit

    def bump(mid, key, v):
        if mid in by_id and v:
            a_ = by_id[mid].setdefault("adj", {})
            a_[key] = round(a_.get(key, 0) + v, 2)

    bump("auto_subject", "exposure", val("subject_exposure"))
    bump("auto_subject", "texture", val("subject_texture"))
    bump("auto_eye", "exposure", val("eye_exposure"))
    bump("auto_bg", "exposure", val("background_exposure"))
    bump("auto_bg", "saturation", val("background_saturation"))
    bump("auto_bg", "clarity", val("background_clarity"))
    bump("auto_glow", "exposure", val("glow_exposure"))
    if "auto_subject" in by_id and "auto_bg" in by_id and by_id["auto_bg"].get("type") == "background":
        _limit_separation(by_id["auto_subject"]["adj"], by_id["auto_bg"]["adj"], look)
    notes: list = []
    P = guard(path, P, None, strict=False, notes=notes, look=look)
    return {"params": P, "summary": {"engine": used, "critique": d.get("verdict"), "issues": d.get("issues", []),
                                     "deltas": {k: v for k, v in adj.items() if v}}}


def auto_edit(path, look="auto", warmth="neutral", engine=None, crop=True, aspect=None,
              review=True, architect_model=None, reviewer_engine=None, reviewer_model=None,
              compare=False, detect=True, personalize=True, subject_mode="animal"):
    """One guarded recipe, or three independent recipes judged against the original."""
    provider,model = ai.resolve_role("architect",engine,architect_model)
    mode, boxes = scenes.resolve(path, subject_mode)
    if mode in ("portrait","landscape"):
        examples=taste.nearest(path) if personalize else []
        return scenes.edit(path,mode,boxes,look,warmth,provider,model,review,reviewer_engine,reviewer_model,compare,examples)
    animals,notes = [],[]
    if detect and provider != "off":
        detector=wildlife.local_model()
        if detector:
            try:
                animals=wildlife.locate(path,detector,mode)
                notes.append(f"Local animal locator: {len(animals)} detections")
            except Exception as exc:
                notes.append(f"Local detection unavailable: {str(exc)[:100]}")
        else:
            notes.append("No local vision model available. Using segmentation.")
    examples=taste.nearest(path) if personalize else []

    def make(style, do_review, direction=""):
        return _single(path,style,warmth,provider,crop,aspect,do_review,model,
                       reviewer_engine,reviewer_model,animals,examples,direction+"\n"+scenes.GUIDE[mode],mode)

    if not compare or not review or reviewer_engine=="off" or (provider=="off" and reviewer_engine in ("same",None)):
        result=make(look,review)
        if compare:
            notes.append("Comparison needs a Reviewer. Used a single recipe.")
    else:
        first=make("natural",False,"\nRestrained documentary colour. Preserve natural detail and lighting.")
        summary=first["summary"]
        used=summary["engine"]
        reviewer,rm=ai.resolve_role("reviewer",reviewer_engine,reviewer_model,
                        used if used in (*ai.FRONTIER_PROVIDERS,"gemma") else "off",summary["architect_model"])
        if reviewer=="off":
            notes.append("Comparison needs a Reviewer. Used a single recipe.")
            result=make(look,False) if look!="natural" else first
        else:
            dramatic=make("signature",False,"\nSculpt the available directional light with shadow. Keep plumage believable.")
            habitat=make("auto",False,"\nEnvironmental story. Preserve habitat colour, negative space and tonal context.")
            if crop:
                habitat["params"]["crop"]=None
            if provider in ai.FRONTIER_PROVIDERS and any(
                    v["summary"]["engine"] not in ai.FRONTIER_PROVIDERS for v in (first,dramatic,habitat)):
                raise RuntimeError("Incomplete comparison. One or more architecture calls failed.")
            neutral={"params":pipeline.defaults(),"summary":{**summary,"look_name":"Original",
                     "look":"original","notes":[],"masks":[],"ai_notes":None}}
            variants=[first,dramatic,habitat,neutral]
            images=[pipeline.to_u8(pipeline.render_path(path,v["params"],1200)) for v in variants]
            decision=choices.vote(images,"Blind wildlife print comparison. One option is unedited. Pick the strongest "
                "credible photograph, including the original if processing adds nothing. Penalize halos, "
                "false colour, clipped anatomy and overprocessing. Consider the requested style "+look+
                taste.brief(examples),reviewer,rm,notes)
            if decision:
                idx,judge,reason=decision
                result=variants[idx]
                result["summary"]["comparison"]={"winner":idx,"provider":judge,"reason":reason}
                result["alternatives"]=[{"name":name,"params":v["params"]} for name,v in
                    zip(("Documentary","Light and shadow","Habitat","Original"),variants)]
                p=result["params"]
                if crop and idx!=3 and not p.get("_keep_frame"):
                    a=analyze(path,p.get("_animals"))
                    if not p.get("crop"):
                        p["crop"]=auto_crop(a,a["facing"],a["head"],aspect)
                    p["crop"]=choices.compose(path,p,a,reviewer,rm,notes,aspect)
                result["summary"]["notes"] = [note for note in result["summary"]["notes"]
                    if not note.startswith("Crop retains ")]
                if p.get("crop"):
                    notes.append(f"Final crop retains {p['crop']['w'] * p['crop']['h']:.0%} of source pixels")
                else:
                    notes.append("Final composition uses the full frame")
            else:
                result=first
                notes.append("Showing the documentary candidate.")
    result["summary"]["subject_mode"] = mode
    if result["params"] != pipeline.defaults():
        result["params"]["_subject_mode"] = mode
    result["summary"]["notes"].extend(notes)
    return result


def inspect_native(path, params, rgb):
    """Inspect feather contrast and overshoot on the actual native pixel grid before JPEG resizing."""
    if params.get("_subject_mode") in ("portrait", "landscape"):
        return {"status": "full frame", "highlight_clip": round(float((rgb.min(axis=2)>=254).mean()),5)}
    mask=segment.subject_mask(path,animals=params.get("_animals"))
    if params.get("crop"):
        mask=pipeline._crop(mask,params["crop"])
    H,W=rgb.shape[:2]
    hard=(cv2.resize(mask,(W,H))>.5).astype(np.uint8)
    if hard.sum()<100 or not (hard==0).any():
        return {"status":"no boundary"}
    # Native-resolution edge tiles, bounded memory even on 45 MP originals.
    border=cv2.morphologyEx(hard,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    ys,xs=np.nonzero(border)
    if not len(xs):
        return {"status":"no boundary"}
    halos,detail=[],[]
    for i in np.linspace(0,len(xs)-1,min(32,len(xs)),dtype=int):
        y,x=int(ys[i]),int(xs[i])
        sl=np.s_[max(y-80,0):y+80,max(x-80,0):x+80]
        m=hard[sl]
        g=cv2.cvtColor(rgb[sl],cv2.COLOR_RGB2GRAY).astype(np.float32)
        d=cv2.distanceTransform(1-m,cv2.DIST_L2,3)
        inside=cv2.distanceTransform(m,cv2.DIST_L2,3)
        rings=[g[(inside>3)&(inside<10)],g[(d>0)&(d<=4)],g[(d>9)&(d<18)]]
        if min(map(len,rings))<24:
            continue
        inner,edge,outer=map(float,map(np.median,rings))
        halos.append(max(0,edge-max(inner,outer),min(inner,outer)-edge))
        detail.append(float(np.percentile(np.abs(cv2.Laplacian(g,cv2.CV_32F))[inside>3],90)))
    if not halos:
        return {"status":"insufficient edge samples"}
    peak=round(float(np.percentile(halos,90)),1)
    return {"status":"check edges" if peak>12 else "inspected","tiles":len(halos),
            "edge_overshoot":peak,"feather_detail":round(float(np.median(detail)),1),
            "width":W,"height":H}
