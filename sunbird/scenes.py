"""Local scene routing and subject-specific edits for people and landscapes."""

import math
import numpy as np
import cv2

from . import ai, choices, masks, photoio, pipeline, segment, taste, tone
from .config import MODELS_DIR, SUBJECTS

FACE_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
GUIDE = {
    "portrait": "Human portrait. Respect expression, skin hue, texture, natural catchlights, group focus and framing. Do not identify people or infer personal traits.",
    "landscape": "Landscape. Evaluate light, depth, horizon, negative space, foreground detail and recoverable skies. No animal, eye or isolated subject is required.",
    "animal": "Animal or pet, including non-birds. Prioritize gesture, pose, context and visible eyes. Respect ears, horns, paws, fins, legs, tail and fur or scale texture. Never assume a bird.",
    "bird": "Bird. Respect beak, feet, wingtips, tail, flight and gaze.",
}


def faces(rgb):
    if not FACE_MODEL.is_file():
        return []
    h, w = rgb.shape[:2]
    detector = cv2.FaceDetectorYN.create(str(FACE_MODEL), "", (w, h), 0.86)
    rows = detector.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1]
    if rows is None:
        return []
    result = []
    for x, y, width, height, *_ in rows.tolist():
        box = [max(0.0, x / w), max(0.0, y / h), min(1.0, (x + width) / w), min(1.0, (y + height) / h)]
        if box[2] - box[0] > 0.035 and box[3] - box[1] > 0.045:
            result.append(box)
    return sorted(result, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:8]


def resolve(path, requested):
    if requested not in SUBJECTS:
        raise ValueError("Unknown subject mode")
    if requested in ("animal", "bird", "landscape"):
        return requested, []
    rgb = photoio.embedded_preview(path, 960)
    boxes = faces(rgb)
    if requested == "portrait" or boxes:
        return "portrait", boxes
    # A broad vista or a frame with no compact subject. Stay conservative
    # without segmentation, where saliency is an unreliable classifier.
    if segment.available() and rgb.shape[1] >= rgb.shape[0]:
        hard = segment.subject_mask(path, for_edit=False) > 0.5
        # A thin, frame-spanning band is more likely a horizon than a
        # compact subject. Do not misclassify wide close-ups by area alone.
        if hard.mean() < 0.001:
            return "landscape", []
        if hard.any(axis=0).mean() > 0.9:
            vertical = np.ptp(np.percentile(np.nonzero(hard)[0], [1, 99])) / hard.shape[0]
            focal = photoio.read_exif(path).get("focal")
            if vertical < 0.22 and (not focal or focal < 100):
                return "landscape", []
    return "animal", []


def judge(mode, count):
    if mode not in ("landscape", "portrait"):
        return None
    return (
        GUIDE[mode]
        + (
            f" Compare {count} labeled frames. Return winner letter and frames with label and scores."
            if count > 1
            else " Inspect the full photo and detail crop."
        )
        + """ Use the supplied JSON schema. Rate composition, light, technical quality, potential,
    subject strength, moment and background on 1–10. For landscapes score the scene as subject,
    timing of the light as moment, set eye=5 and eye_visible=false. Use environmental for landscapes
    and portrait for people. Set species to an empty string. Give a short photographic reason."""
    )


def score(m, review, flags):
    landscape = m["mode"] == "landscape"
    detail = m["acutance"] if landscape else m["head_acutance"]
    sharp = m["sharp"] if landscape else m["head_sharp"]
    focus = 0.55 * tone.smoothstep(1.4, 4.5, detail) + 0.45 * tone.smoothstep(0.18, 1.05, sharp)
    penalty = min(0.75, m["subj_clipped"] * 3 + m["crushed"] * 0.55)
    if focus < 0.3:
        flags.append("Low detail" if landscape else "Check face focus")
    if penalty > 0.2:
        flags.append("Check clipping")
    tech = (0.28 + 0.72 * float(focus)) * (1 - penalty)
    if m["mean_y"] < 0.008 or m["mean_y"] > 0.992:
        tech = 0
    appeal = 0.7 + 0.12 * min(1.0, m.get("tonal_span", 0))
    if review.get("aesthetic") is not None:
        appeal = 0.25 * appeal + 0.75 * float(np.clip(review["aesthetic"] / 10, 0, 1))
        if review.get("burst_winner"):
            appeal += 0.07
    return tech, min(1.0, appeal)


def recipe(path, mode, boxes, look, warmth):
    rgb = pipeline.to_u8(pipeline.render_path(path, pipeline.defaults(), 900))
    y = tone.luma(rgb.astype(np.float32) / 255)
    h, w = y.shape
    low, med, high = np.percentile(y, [10, 50, 98]).tolist()
    p = pipeline.defaults()
    p.update(
        _subject_mode=mode,
        _look=look,
        _keep_frame=True,
        exposure=round(float(np.clip((0.44 - med) * 1.15, -0.32, 0.42)), 3),
        contrast=5 if high - low < 0.72 else 1,
        highlights=-round(max(0, high - 0.73) * 100),
        shadows=round(max(0, 0.24 - low) * 65),
        vibrance=5,
        temp={"warm": 5, "cool": -5}.get(warmth, 0),
    )
    if mode == "portrait":
        p["detail"].update(sharpen=22, masking=65)
        for idx, (l, t, r, b) in enumerate(boxes):
            face = y[
                int(t * h) : max(int(t * h) + 1, int(b * h)), int(l * w) : max(int(l * w) + 1, int(r * w))
            ]
            # Lift faces in shade relative to their surroundings, never target an absolute skin tone.
            lift = min(0.28, max(0.0, float(med - np.median(face)) * 0.8))
            p["masks"].append(
                masks.new_mask(
                    "radial",
                    name=f"Face {idx + 1} · soft light",
                    geom=dict(cx=(l + r) / 2, cy=(t + b) / 2, rx=(r - l) * 0.72, ry=(b - t) * 0.73, angle=0),
                    feather=75,
                    adj=dict(exposure=round(lift, 3), highlights=-6, clarity=-2),
                )
            )
    else:
        p.update(texture=9, clarity=5, dehaze=5 if high - low < 0.68 else 1, vibrance=10)
        if np.percentile(y[: max(1, h // 2)], 90) > 0.68:
            p["masks"].append(
                masks.new_mask(
                    "linear",
                    name="Upper highlights",
                    range=dict(lo=60, hi=100, soft=18),
                    geom=dict(x1=0.5, y1=0, x2=0.5, y2=0.68),
                    adj=dict(highlights=-18, exposure=-0.12),
                )
            )
        if np.percentile(y[h // 2 :], 35) < 0.33:
            p["masks"].append(
                masks.new_mask(
                    "linear",
                    name="Foreground shadows",
                    range=dict(lo=0, hi=42, soft=18),
                    geom=dict(x1=0.5, y1=1, x2=0.5, y2=0.35),
                    adj=dict(shadows=13, texture=4),
                )
            )
    for key, delta in {
        "natural": {"contrast": -3, "vibrance": -4},
        "signature": {"contrast": 11, "blacks": -6},
        "moody": {"exposure": -0.15, "blacks": -8},
        "golden": {"temp": 6, "vibrance": 4},
        "high_key": {"exposure": 0.25, "shadows": 12},
        "low_key": {"exposure": -0.25, "blacks": -10},
        "cinematic": {"temp": -4, "contrast": 8, "saturation": -6},
        "bw": {"saturation": -100, "contrast": 10},
    }.get(look, {}).items():
        p[key] += delta
    if look == "cinematic":
        p["grade"].update(shadows=[195, 6], highlights=[36, 5])
    return p, rgb


LIMITS = dict(exposure=0.3, contrast=12, highlights=18, shadows=18, temp=5, vibrance=8)
SCHEMA = {
    "type": "object",
    "properties": {**{k: {"type": "number"} for k in LIMITS}, "reason": {"type": "string"}},
    "required": [*LIMITS, "reason"],
}


def adjust(p, mode, images, provider, model, brief):
    prompt = (
        GUIDE[mode]
        + " "
        + brief
        + (
            " Return small numeric deltas to the current edit. Exposure in stops, others in slider units. "
            "Zero means unchanged. Give one short reason. Limits are plus/minus " + str(LIMITS)
        )
    )
    data, used, error = ai.ask(prompt, images, provider, SCHEMA, model=model or None)
    if data:
        for key, bound in LIMITS.items():
            v = data.get(key)
            if type(v) in (float, int) and math.isfinite(v):
                p[key] = round(float(p[key] + np.clip(v, -bound, bound)), 3)
    return used, error, (data or {}).get("reason", "")


def protect(path, p, before):
    if p.get("_subject_mode") == "portrait":
        for key, bound in [("temp", 10), ("contrast", 18), ("vibrance", 14)]:
            p[key] = float(np.clip(p[key], -bound, bound))
    if p.get("_look") == "bw":
        p["saturation"] = -100
    # Back off the exposure if added highlight clipping is visible.
    limit = (before.min(axis=2) >= 252).mean() + 0.004
    for _ in range(3):
        after = pipeline.to_u8(pipeline.render_path(path, p, 900))
        if (after.min(axis=2) >= 252).mean() <= limit:
            break
        p["exposure"] = round(p["exposure"] - 0.12, 3)


def edit(path, mode, boxes, look, warmth, provider, model, review, reviewer, rm, compare, examples):
    p, before = recipe(path, mode, boxes, look, warmth)
    taste.adapt(p, examples)
    notes = ["Full frame preserved. Use Crop to reframe manually."]
    if mode == "portrait":
        notes.append(
            f"{len(boxes)} faces located locally."
            if boxes
            else "No clear face. Applied gentle global tone only."
        )
    used, error, reason = "off", None, ""
    if provider != "off":
        initial = pipeline.to_u8(pipeline.render_path(path, p, 900))
        used, error, reason = adjust(
            p,
            mode,
            [before, initial],
            provider,
            model,
            "Original and proposed " + look + " edit." + taste.brief(examples),
        )
    protect(path, p, before)
    rp, rm = ai.resolve_role("reviewer", reviewer, rm, used, model)
    summary = {
        "engine": used,
        "architect_model": model,
        "ai_error": error,
        "ai_notes": reason,
        "look": look,
        "look_name": mode.title() + " · " + look,
        "subject": mode,
        "subject_mode": mode,
        "notes": notes,
        "attributes": {"intent": mode},
        "review": None,
    }
    result = {"params": p, "summary": summary}
    if review and rp != "off" and compare:
        variants = [p]
        names = [look.title()]
        for alt in [v for v in ("natural", "signature", "high_key") if v != look][:2]:
            q, _ = recipe(path, mode, boxes, alt, warmth)
            protect(path, q, before)
            variants.append(q)
            names.append(alt.replace("_", " ").title())
        variants.append(pipeline.defaults())
        names.append("Original")
        images = [pipeline.to_u8(pipeline.render_path(path, q, 1000)) for q in variants]
        choice = choices.vote(
            images, GUIDE[mode] + " Choose the best edit, including the unedited option.", rp, rm, notes
        )
        if choice:
            idx, judge, why = choice
            summary["comparison"] = dict(winner=idx, provider=judge, reason=why)
            result["alternatives"] = [dict(name=n, params=q) for n, q in zip(names, variants)]
            result["params"] = variants[idx]
            summary["look_name"] = mode.title() + " · " + names[idx]
    elif review and rp != "off":
        after = pipeline.to_u8(pipeline.render_path(path, p, 900))
        judge, err, why = adjust(
            p,
            mode,
            [before, after],
            rp,
            rm,
            "Review the second frame against the first. Preserve the requested " + look + " look.",
        )
        summary["review"] = dict(provider=judge, model=rm, critique=why or err)
        protect(path, p, before)
    elif compare:
        notes.append("Comparison needs a Reviewer.")
    summary["masks"] = [m["name"] for m in result["params"]["masks"]]
    return result
