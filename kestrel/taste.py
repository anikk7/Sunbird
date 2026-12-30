"""Explicit feedback only. Nearby reference photos stay local."""

import json
import sqlite3
import time
from contextlib import closing

import cv2
import numpy as np

from . import photoio
from .config import DATA_DIR

ACTIONS = ("keep", "tweak", "reject", "prefer", "publish", "forget")


def signature(rgb):
    small = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
    tones = cv2.resize(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (6, 6), interpolation=cv2.INTER_AREA)
    return np.r_[np.sqrt(hist / hist.sum()), tones.ravel() / 1530].tolist()


def connect():
    db = sqlite3.connect(DATA_DIR / "taste.sqlite3", timeout=10)
    db.execute(
        "CREATE TABLE IF NOT EXISTS examples (photo TEXT PRIMARY KEY, action TEXT, features TEXT, recipe TEXT, updated REAL)"
    )
    return db


def feedback(path, action, params):
    if action not in ACTIONS:
        raise ValueError("Unknown feedback")
    key = photoio.file_key(path)
    with closing(connect()) as db, db:
        if action == "forget":
            db.execute("DELETE FROM examples WHERE photo=?", (key,))
        else:
            features = signature(photoio.embedded_preview(path, 480))
            db.execute(
                "INSERT OR REPLACE INTO examples VALUES (?,?,?,?,?)",
                (key, action, json.dumps(features), json.dumps(params), time.time()),
            )


def nearest(path):
    if not (DATA_DIR / "taste.sqlite3").exists():
        return []
    query = np.array(signature(photoio.embedded_preview(path, 480)))
    with closing(connect()) as db:
        rows = db.execute(
            "SELECT action,features,recipe FROM examples WHERE photo != ? ORDER BY updated DESC LIMIT 1500",
            (photoio.file_key(path),),
        ).fetchall()
    out = []
    for action, features, recipe in rows:
        dist = float(np.linalg.norm(query - np.array(json.loads(features))))
        if dist < 0.82:
            out.append((dist, action, json.loads(recipe)))
    return sorted(out, key=lambda x: x[0])[:4]


def brief(examples):
    if not examples:
        return ""
    lines = ["Personal taste from similar photos. Use as weak guidance only. Avoid rejected treatments."]
    for _, action, p in examples:
        line = {k: p.get(k, 0) for k in ("contrast", "blacks", "vibrance", "saturation", "temp", "glow")}
        line["crop_fraction"] = round((p.get("crop") or {}).get("w", 1), 2)
        lines.append(action + " " + json.dumps(line))
    return "\n" + "\n".join(lines)


def adapt(params, examples):
    # Local path: gently borrow style, never copy another scene's exposure, masks or geometry.
    weights = {"keep": 1, "prefer": 1.5, "publish": 2, "tweak": 1, "reject": -0.55}
    for key in ("contrast", "blacks", "saturation", "vibrance", "temp", "glow"):
        total = delta = 0
        for dist, action, p in examples:
            weight = weights[action] * (1 - dist / 0.82)
            delta += weight * np.clip(p.get(key, 0) - params[key], -20, 20)
            total += abs(weight)
        if total:
            params[key] = round(
                float(np.clip(params[key] + 0.20 * delta / max(1, total), 0 if key == "glow" else -100, 100)),
                2,
            )
    return params
