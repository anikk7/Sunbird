"""Anatomy-safe composition candidates and anonymized visual comparisons."""

import math
import random
import cv2
import numpy as np

from . import ai, pipeline


def corrections(plan, scene):
    def valid(v, n):
        return (
            isinstance(v, list)
            and len(v) == n
            and all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in v)
        )

    boxes = plan.get("corrected_boxes")
    out = []
    if isinstance(boxes, list):
        for box in boxes[:4]:
            if valid(box, 4) and min(box[2] - box[0], box[3] - box[1]) > 0.01:
                out.append({"box": box})
    point = next((plan.get(k) for k in ("head", "eye") if valid(plan.get(k), 2)), None)
    if point and not out:
        x, y = point
        l, t, r, b = scene["bbox"]
        if not (l - 0.04 <= x <= r + 0.04 and t - 0.04 <= y <= b + 0.04):
            out.append({"box": [max(0, x - 0.13), max(0, y - 0.1), min(1, x + 0.13), min(1, y + 0.22)]})
    if out:
        for k in ("head", "eye"):
            v = plan.get(k)
            if valid(v, 2):
                out[0][k] = v
    return out


def safe_crop(scene, crop):
    if not crop:
        return True
    x, y, w, h = (crop[k] for k in ("x", "y", "w", "h"))
    if min(w, h) < 0.49 or min(x, y) < -1e-5 or max(x + w, y + h) > 1.00001:
        return False
    l, t, r, b = scene["bbox"]
    if x > l or y > t or x + w < r or y + h < b:
        return False
    mask = scene.get("hard")
    if mask is not None and mask.any():
        H, W = mask.shape
        if (
            mask[round(y * H) : round((y + h) * H), round(x * W) : round((x + w) * W)].sum()
            < 0.97 * mask.sum()
        ):
            return False
    return True


def candidates(scene, proposed, aspect=None):
    opts = [None]
    if not proposed:
        return opts

    def add(c):
        if (
            safe_crop(scene, c)
            and c["w"] * c["h"] < 0.98
            and all(not p or max(abs(p[k] - c[k]) for k in "xywh") > 0.035 for p in opts)
        ):
            opts.append(c)

    add(proposed)
    l, t, r, b = scene["bbox"]
    cx, cy = (l + r) / 2, (t + b) / 2
    native = scene["W"] / scene["H"]
    for fraction, ratio in [(0.82, aspect or native), (0.52, aspect or native), (0.72, aspect or 1.0)]:
        k = native / ratio
        w = max(fraction, (r - l) * 1.25, (b - t) * 1.25 / k, 0.50 / k)
        if w > 1 or w * k > 1:
            continue
        h = w * k
        x = float(np.clip(cx - w / 2, 0, 1 - w))
        y = float(np.clip(cy - h / 2, 0, 1 - h))
        add(dict(x=x, y=y, w=w, h=h, angle=0))
    return opts


def vote(images, prompt, engine, model, notes, labels=None):
    if engine in (None, "off") or len(images) < 2:
        return None
    order = list(range(len(images)))
    random.SystemRandom().shuffle(order)
    letters = "ABCDE"[: len(order)]
    # One sheet preserves the exact association between letter and image on every provider.
    cols = 2 if len(order) <= 4 else 3
    side = 1020 // cols
    sheet = np.full((((len(order) + cols - 1) // cols) * side, side * cols, 3), 24, np.uint8)
    for i, j in enumerate(order):
        image = images[j]
        h, w = image.shape[:2]
        f = min((side - 8) / w, (side - 34) / h)
        tile = cv2.resize(image, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
        h, w = tile.shape[:2]
        x, y = i % cols * side, i // cols * side
        xx, yy = x + (side - w) // 2, y + 28 + (side - 28 - h) // 2
        sheet[yy : yy + h, xx : xx + w] = tile
        cv2.putText(
            sheet,
            letters[i] + ("  " + labels[j] if labels else ""),
            (x + 9, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    schema = {
        "type": "object",
        "properties": {"winner": {"type": "string", "enum": list(letters)}, "reason": {"type": "string"}},
        "required": ["winner", "reason"],
    }
    result, used, error = ai.ask(
        prompt + " Choose one letter from " + letters + " and give one short reason.",
        [sheet],
        engine,
        schema,
        model=model or None,
        frontier_only=engine != "gemma",
    )
    if not result or result.get("winner") not in list(letters):
        notes.append("Comparison unavailable. " + str(error or "No valid choice")[:140])
        return None
    idx = order[letters.index(result["winner"])]
    notes.append(f"{used} comparison: {result.get('reason', '')}")
    return idx, used, result.get("reason", "")


def compose(path, params, scene, provider, model, notes, aspect=None):
    frames = candidates(scene, params.get("crop"), aspect)
    if len(frames) < 2 or provider in (None, "off"):
        return params.get("crop")
    # Framing only. The final review sees the actual vignette and sharpening.
    img = pipeline.to_u8(pipeline.render_path(path, params, 1400, apply_crop=False))
    views = [pipeline._crop(img, c) if c else img for c in frames]
    pixels = pipeline._full_width(path) ** 2 * scene["H"] / scene["W"]
    labels = [f"{pixels * (c['w'] * c['h'] if c else 1) / 1e6:.1f} MP" for c in frames]
    choice = vote(
        views,
        "Select the strongest wildlife composition. Respect anatomy, story, habitat, "
        "gaze, clutter, negative space and remaining resolution. Prefer extra space if tied. "
        "Intent: " + scene["attrs"]["intent"],
        provider,
        model,
        notes,
        labels,
    )
    return frames[choice[0]] if choice else params.get("crop")
