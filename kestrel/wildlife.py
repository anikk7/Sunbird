"""Locate animals in the full photograph, independently of IS-Net's saliency."""

from __future__ import annotations

import json
import math
import threading
from urllib.parse import urlparse

import httpx
import cv2
import numpy as np

from . import ai, photoio, segment
from .config import CACHE_DIR, load_settings

_PROMPT = """Locate actual animals in this photograph, including pets, mammals, reptiles, birds,
amphibians and marine life. Respect the actual anatomy. Ignore rocks,
flowers, trunks, branches and reflections. Return up to four animals in order of photographic
importance. Use integer coordinates 0..1000 relative to the entire image, origin top left.
box = [ymin,xmin,ymax,xmax] tightly enclosing the whole animal including horns, ears, muzzle, paws, legs, bill, tail, fins, wings and feet.
head = [y,x] at centre of head. eye = [y,x] at visible pupil or [-1,-1] when hidden.
Return an empty animals array when no animal is identifiable."""
_NUMS = {"type": "array", "items": {"type": "integer"}}
_SCHEMA = {
    "type": "object",
    "properties": {
        "species": {"type": "string"},
        "animals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"box": _NUMS, "head": _NUMS, "eye": _NUMS},
                "required": ["box", "head", "eye"],
            },
        },
    },
    "required": ["species", "animals"],
}
_lock = threading.Lock()


def normalize(data):
    """Normalized xy coordinates throughout Kestrel. Discard invalid landmarks."""

    def valid(v, n):
        return (
            isinstance(v, list)
            and len(v) == n
            and all(type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1000 for x in v)
        )

    out = []
    for obj in (data.get("animals") or [])[:4]:
        if not isinstance(obj, dict) or not valid(obj.get("box"), 4):
            continue
        t, l, b, r = (x / 1000 for x in obj["box"])
        if min(r - l, b - t) < 0.012 or (r - l) * (b - t) > 0.98:
            continue
        animal = {"box": [l, t, r, b]}
        for key in ("head", "eye"):
            v = obj.get(key)
            if valid(v, 2):
                y, x = (z / 1000 for z in v)
                if l <= x <= r and t <= y <= b:
                    animal[key] = [x, y]
        out.append(animal)
    return out


def local_model():
    # Automatic preflight is local only. Never use a cloud alias or remote Ollama host.
    settings = load_settings()
    url = settings["ollama_url"]
    model = settings["gemma_model"]
    if urlparse(url).hostname not in {"127.0.0.1", "localhost", "::1"} or "cloud" in model:
        return None
    try:
        models = httpx.get(url.rstrip("/") + "/api/tags", timeout=1, trust_env=False).json()["models"]
        if any(
            m.get("name") == model
            and m.get("size", 0) > 100000000
            and "vision" in m.get("capabilities", ["vision"])
            for m in models
        ):
            return model
    except (ValueError, KeyError, httpx.HTTPError):
        pass
    return None


def align_landmarks(image, animals):
    """Use a wider search region than the proposed box. Map rather than copy
    landmarks when the model offsets the box, especially on landscape photos."""
    if not animals or not segment.available():
        return animals
    h, w = image.shape[:2]
    results = []
    for animal in animals:
        l, t, r, b = animal["box"]
        cx, cy = (l + r) / 2, (t + b) / 2
        bw, bh = r - l, b - t
        dx, dy = max(0.11, bw * 0.90), max(0.215, bh * 0.90)
        # When the detector sees only a long-tailed bird's torso, allow
        # the zoom pass to recover the whole vertical extent.
        if bh > 0.45 and bh > bw * 1.3:
            dy = 1.0
        x0, y0 = int(max(cx - dx, 0) * w), int(max(cy - dy, 0) * h)
        x1, y1 = int(min(cx + dx, 1) * w), int(min(cy + dy, 1) * h)
        tile = image[y0:y1, x0:x1]
        soft = segment._infer_raw(tile)
        _, labels, stats, _ = cv2.connectedComponentsWithStats((soft > 0.5).astype(np.uint8))
        candidates = []
        for i, (x, y, ww, hh, area) in enumerate(stats[1:], 1):
            if area < 50 or area / (ww * hh) < 0.10:
                continue
            u, v = ww / w, hh / h
            X, Y = (x0 + x + ww / 2) / w, (y0 + y + hh / 2) / h
            if not (0.40 < u / bw < 2.2 and 0.35 < v / bh < 2.5 and abs(X - cx) < max(0.04, 0.5 * bw)):
                continue
            loss = abs(math.log(u / bw)) + abs(math.log(v / bh)) + abs(cx - X) / dx + abs(cy - Y) / dy
            candidates.append((loss, i, float(X - u / 2), float(Y - v / 2), float(u), float(v)))
        if not candidates:
            results.append(animal)
            continue
        loss, label, x0n, y0n, width, height = min(candidates)
        if loss > 1.9:
            results.append(animal)
            continue
        fitted = {"box": [x0n, y0n, x0n + width, y0n + height]}
        for key in ("head", "eye"):
            if key not in animal:
                continue
            px, py = animal[key]
            nx = x0n + width * (px - l) / bw
            ny = y0n + height * (py - t) / bh
            ix, iy = round(nx * w) - x0, round(ny * h) - y0
            if (labels[max(0, iy - 4) : iy + 5, max(0, ix - 4) : ix + 5] == label).any():
                fitted[key] = [nx, ny]
        if fitted.get("eye") and any(
            old.get("eye")
            and math.dist(old["eye"], fitted["eye"]) < 0.014
            and max(old["box"][0], x0n) < min(old["box"][2], x0n + width)
            for old in results
        ):
            continue
        if any(
            abs(x0n - old["box"][0]) < 0.12 * width
            and abs(y0n - old["box"][1]) < 0.12 * height
            and abs(old["box"][2] - x0n - width) < 0.12 * width
            for old in results
        ):
            continue
        results.append(fitted)
    return results


def locate(path, model, mode="animal"):
    if not model:
        return []
    from hashlib import sha256

    prompt = ("Find even small distant birds first. " if mode=="bird" else "") + _PROMPT
    key = sha256((photoio.file_key(path) + model + "aligned-v2" + prompt).encode()).hexdigest()
    f = CACHE_DIR / "ai" / ("animals-" + key + ".json")
    with _lock:
        if f.exists():
            return json.loads(f.read_text())
        img = photoio.embedded_preview(path, 1280)
        data = ai.ask_gemma(prompt, [img], model=model, schema=_SCHEMA, timeout=90)
        animals = align_landmarks(photoio.embedded_preview(path, 2400), normalize(data))
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(animals))
        tmp.replace(f)
        return animals
