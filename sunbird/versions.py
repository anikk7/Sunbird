"""Separate the generated recipe, active adjustments and exact exported revision."""

import hashlib
import json
from pathlib import Path

from . import ai, photoio, pipeline
from .config import load_settings

RECIPE_VERSION = 4
RENDER_VERSION = 2


def digest(value):
    # Browser round trips serialize 1.0 as 1.
    def canonical(v):
        if isinstance(v, dict):
            return {k: canonical(x) for k, x in v.items()}
        if isinstance(v, list):
            return [canonical(x) for x in v]
        if isinstance(v, float) and v.is_integer():
            return int(v)
        return v

    return hashlib.sha256(json.dumps(canonical(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def request_key(path, body):
    a, m = ai.resolve_role("architect", body.get("engine"), body.get("architect_model"))
    s = load_settings()
    r = body.get("reviewer_engine") or s["reviewer_provider"]
    rm = ai.resolve_role("reviewer", r, body.get("reviewer_model"), a, m)[1]
    options = {
        k: body.get(k, v)
        for k, v in {
            "subject_mode": "auto",
            "look": "auto",
            "warmth": "neutral",
            "crop": True,
            "aspect": None,
            "review": True,
            "compare": False,
            "detect": True,
            "personalize": True,
        }.items()
    }
    return digest(
        [
            RECIPE_VERSION,
            photoio.file_key(path),
            a,
            m,
            r,
            rm,
            options,
            [ai.default_model(p) for p in (*ai.FRONTIER_PROVIDERS, "gemma")],
        ]
    )


def generated(path, result, key):
    p = result["params"]
    return photoio.write_sidecar(
        path,
        {
            "params": p,
            "auto": result["summary"],
            "source": "generated",
            "generated": {
                "params": p,
                "summary": result["summary"],
                "request": key,
                "alternatives": result.get("alternatives", []),
            },
        },
    )


def manual_patch(sc, body):
    p = body["params"]
    g = sc.get("generated") or {}
    reset = body.get("reset") or (body.get("auto", 1) is None and p == pipeline.defaults())
    patch = {"params": p}
    if reset:
        patch.update(source="reset", auto=None)
    else:
        if "auto" in body:
            patch["auto"] = body["auto"]
        if g and digest(p) == digest(g["params"]):
            patch.update(source="generated", auto=g["summary"])
        elif digest(p) != digest(sc.get("params") or pipeline.defaults()):
            patch["source"] = "manual"
    if "rating" in body:
        patch["rating"] = body["rating"]
    return patch


def export_key(path, params, quality=None, long_edge=None):
    s = load_settings()
    return digest(
        [
            RENDER_VERSION,
            photoio.file_key(path),
            pipeline.normalize(params),
            s["export_quality"] if quality is None else int(quality),
            s["export_long_edge"] if long_edge is None else int(long_edge),
        ]
    )


def stamp(out):
    st = Path(out).stat()
    return [str(Path(out).resolve()), st.st_size, st.st_mtime_ns]


def current(path, sc, out, quality=None, long_edge=None):
    exp = sc.get("export") or {}
    try:
        return exp.get("file") == stamp(out) and exp.get("key") == export_key(
            path, sc.get("params"), quality, long_edge
        )
    except OSError:
        return False


def resume_mode(path, sc, key, out, export, quality, long_edge):
    # Never silently overwrite manual work. Explicitly re-editing bypasses resume.
    if not sc.get("generated") and (sc.get("auto") or (export and Path(out).exists())):
        # Existing unversioned JPEGs may contain edits from another app.
        return "protected"
    if sc.get("source") == "reset":
        return "protected"
    generated = sc.get("generated") or {}
    matches = generated.get("request") == key
    custom = sc.get("source") == "manual" or (
        not generated and sc.get("params") and sc["params"] != pipeline.defaults()
    )
    if custom and not matches:
        return "protected"
    if not matches or not sc.get("params"):
        return "edit"
    if not export or current(path, sc, out, quality, long_edge):
        return "skipped"
    return "export_only"
