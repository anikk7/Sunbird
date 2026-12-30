"""Reading photos: EXIF, embedded previews, scene-linear decoding, sidecars."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import os
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rawpy
from PIL import Image, ExifTags, ImageOps

from .config import CACHE_DIR, EDITS_DIR, RAW_EXT, SIDECAR_SUFFIX
from . import tone

cv2.setNumThreads(max(2, (os.cpu_count() or 4) - 2))


# ---------------------------------------------------------------- basics

def is_raw(path: str | Path) -> bool:
    return Path(path).suffix.lower() in RAW_EXT


def file_key(path: str | Path) -> str:
    p = Path(path)
    st = p.stat()
    return hashlib.sha1(f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:20]


# ---------------------------------------------------------------- EXIF

_EXIF_IFD = 0x8769


def _num(v):
    try:
        return float(v)
    except Exception:
        return None


def read_exif(path: str | Path) -> dict:
    """Small, robust EXIF summary. Works on NEF (TIFF-based) and JPEG."""
    out: dict = {}
    try:
        try:
            with Image.open(path) as im:
                ex = im.getexif()
                sub = ex.get_ifd(_EXIF_IFD)
        except (OSError, ValueError):
            if not is_raw(path):
                raise
            # Some RAW containers (e.g. CR3) expose metadata only in the embedded JPEG.
            with rawpy.imread(str(path)) as raw:
                thumb = raw.extract_thumb()
                with Image.open(io.BytesIO(thumb.data)) as im:
                    ex = im.getexif()
                    sub = ex.get_ifd(_EXIF_IFD)
    except (rawpy.LibRawError, OSError, TypeError, ValueError, KeyError, SyntaxError):
        ts = Path(path).stat().st_mtime
        return {"timestamp": ts, "datetime": datetime.fromtimestamp(ts).isoformat()}
    tags = {ExifTags.TAGS.get(k, k): v for k, v in ex.items()}
    st = {ExifTags.TAGS.get(k, k): v for k, v in sub.items()}
    out["make"] = str(tags.get("Make", "")).strip()
    out["model"] = str(tags.get("Model", "")).strip()
    out["lens"] = str(st.get("LensModel", "") or "").strip()
    out["iso"] = _num(st.get("ISOSpeedRatings") or st.get("PhotographicSensitivity"))
    et = _num(st.get("ExposureTime"))
    out["exposure_time"] = et
    out["shutter"] = (f"1/{round(1/et)}" if et and et < 0.5 else (f"{et:g}s" if et else None))
    out["fnumber"] = _num(st.get("FNumber"))
    out["focal"] = _num(st.get("FocalLength"))
    out["bias"] = _num(st.get("ExposureBiasValue"))
    dto = st.get("DateTimeOriginal") or tags.get("DateTime")
    sub_s = str(st.get("SubsecTimeOriginal") or "0").strip() or "0"
    ts = None
    if dto:
        try:
            dt = datetime.strptime(str(dto).strip(), "%Y:%m:%d %H:%M:%S")
            ts = dt.timestamp() + float("0." + "".join(c for c in sub_s if c.isdigit()) or 0)
            out["datetime"] = dt.isoformat()
        except Exception:
            pass
    if ts is None:
        ts = Path(path).stat().st_mtime
        out["datetime"] = datetime.fromtimestamp(ts).isoformat()
    out["timestamp"] = ts
    out["orientation"] = int(tags.get("Orientation", 1) or 1)
    return out


def exif_bytes_for_export(path: str | Path) -> bytes | None:
    """Fresh, clean EXIF block (camera + exposure data) for exported JPEGs."""
    try:
        with Image.open(path) as im:
            src = im.getexif()
            sub = src.get_ifd(_EXIF_IFD)
    except Exception:
        return None
    ex = Image.Exif()
    for tag in (0x010F, 0x0110, 0x0132, 0x013B, 0x8298):  # make, model, datetime, artist, copyright
        if tag in src:
            ex[tag] = src[tag]
    ex[0x0112] = 1
    ex[0x0131] = "Kestrel"
    ifd = ex.get_ifd(_EXIF_IFD)
    for tag in (0x829A, 0x829D, 0x8827, 0x9003, 0x9004, 0x920A, 0xA405, 0xA434, 0x9204, 0x9291):
        if tag in sub:
            ifd[tag] = sub[tag]
    try:
        return ex.tobytes()
    except Exception:
        return None


# ---------------------------------------------------------------- previews

_FLIP_TO_ROT = {3: cv2.ROTATE_180, 5: cv2.ROTATE_90_COUNTERCLOCKWISE, 6: cv2.ROTATE_90_CLOCKWISE}


def embedded_preview(path: str | Path, max_side: int | None = None) -> np.ndarray:
    """Fast sRGB uint8 preview: the camera's embedded JPEG for RAW files."""
    path = str(path)
    if is_raw(path):
        with rawpy.imread(path) as raw:
            flip = raw.sizes.flip
            try:
                th = raw.extract_thumb()
            except Exception:
                th = None
            if th is not None and th.format == rawpy.ThumbFormat.JPEG:
                im = Image.open(io.BytesIO(th.data))
                if max_side:
                    im.draft("RGB", (max_side, max_side))
                arr = np.asarray(im.convert("RGB"))
            elif th is not None and th.format == rawpy.ThumbFormat.BITMAP:
                arr = np.asarray(th.data)
            else:
                arr = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
                flip = 0  # postprocess already oriented
        if flip in _FLIP_TO_ROT:
            arr = cv2.rotate(np.ascontiguousarray(arr), _FLIP_TO_ROT[flip])
    else:
        im = Image.open(path)
        if max_side:
            im.draft("RGB", (max_side, max_side))
        im = ImageOps.exif_transpose(im)
        arr = np.asarray(im.convert("RGB"))
    if max_side:
        arr = fit(arr, max_side)
    return np.ascontiguousarray(arr)


def fit(arr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = arr.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return arr
    return cv2.resize(arr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def thumbnail_jpeg(path: str | Path, size: int = 480) -> bytes:
    key = file_key(path)
    f = CACHE_DIR / "thumbs" / f"{key}_{size}.jpg"
    if f.exists():
        return f.read_bytes()
    arr = embedded_preview(path, size)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    data = buf.tobytes()
    f.write_bytes(data)
    return data


# ---------------------------------------------------------------- scene-linear decode

def _decode_raw(path: str, half: bool) -> np.ndarray:
    with rawpy.imread(path) as raw:
        rgb = raw.postprocess(
            half_size=half,
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=16,
            gamma=(1, 1),
            output_color=rawpy.ColorSpace.sRGB,
            highlight_mode=rawpy.HighlightMode.Blend,
            demosaic_algorithm=None if half else rawpy.DemosaicAlgorithm.AHD,
        )
    return rgb.astype(np.float32) * (1.0 / 65535.0)


def _decode_display(path: str) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(im).astype(np.float32) / 255.0


def _sat(img):
    mx, mn = img.max(axis=2), img.min(axis=2)
    return float(np.mean((mx - mn) / (mx + 1e-3)))


def baseline(path: str) -> dict:
    """Calibrate RAW defaults against the camera's own JPEG: exposure offset and
    saturation, so 'no edits' looks like what you saw on the back of the camera."""
    meta_f = CACHE_DIR / "meta" / f"{file_key(path)}.json"
    if meta_f.exists():
        try:
            d = json.loads(meta_f.read_text())
            if "sat" in d:
                return d
        except Exception:
            pass
    d = {"baseline": 0.0, "sat": 1.0}
    if is_raw(path):
        lin = fit(_decode_raw(path, True), 384)
        jpg = embedded_preview(path, 384).astype(np.float32) / 255.0
        y_lin = tone.luma(lin)
        target = np.median(tone.luma(jpg))
        lo, hi = -2.0, 4.0
        for _ in range(22):
            mid = (lo + hi) / 2
            if np.median(tone.curve(y_lin * 2 ** mid)) < target:
                lo = mid
            else:
                hi = mid
        b = float(np.clip((lo + hi) / 2, -1.0, 3.5))
        ours = tone.curve(lin * 2 ** b)
        sat = _sat(jpg) / max(1e-3, _sat(ours))
        d = {"baseline": b, "sat": float(np.clip(sat, 1.0, 1.6))}
    meta_f.write_text(json.dumps(d))
    return d


def baseline_ev(path: str) -> float:
    return baseline(path)["baseline"]


class _LRU:
    def __init__(self, n):
        self.n, self.d, self.lock = n, OrderedDict(), threading.Lock()

    def get(self, k):
        with self.lock:
            if k in self.d:
                self.d.move_to_end(k)
                return self.d[k]
        return None

    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            self.d.move_to_end(k)
            while len(self.d) > self.n:
                self.d.popitem(last=False)


_base_cache = _LRU(6)
_decode_locks: dict = {}
_decode_locks_lock = threading.Lock()


def load_linear(path: str | Path, max_side: int | None = None) -> np.ndarray:
    """Scene-linear float32 RGB (sRGB primaries). max_side=None -> full resolution."""
    path = str(path)
    ck = (path, max_side)
    hit = _base_cache.get(ck)
    if hit is not None:
        return hit
    with _decode_locks_lock:
        lk = _decode_locks.setdefault(ck, threading.Lock())
    with lk:
        hit = _base_cache.get(ck)
        if hit is not None:
            return hit
        if is_raw(path):
            half = bool(max_side and max_side <= 3000)
            lin = _decode_raw(path, half)
            if max_side:
                lin = fit(lin, max_side)
        else:
            disp = _decode_display(path)
            if max_side:
                disp = fit(disp, max_side)
            lin = tone.display_to_scene(disp)
        lin = np.ascontiguousarray(lin, dtype=np.float32)
        if max_side:  # only cache previews; full-res is for one-shot export
            _base_cache.put(ck, lin)
        return lin


# ---------------------------------------------------------------- edit files ("sidecars")
#
# Edits live in ~/.kestrel/edits/, mirroring the photo's absolute path:
#   ~/Pictures/Kestrel/Trip/example.NEF  ->  ~/.kestrel/edits/Users/<you>/Pictures/Kestrel/Trip/example.NEF.json
# so the photo folders contain only photos. Files left next to photos by older versions
# (example.NEF.kestrel.json) are moved into the store the first time they're read.

_sc_lock = threading.RLock()


def legacy_sidecar_path(path: str | Path) -> Path:
    p = Path(path)
    return p.with_name(p.name + SIDECAR_SUFFIX)


def sidecar_path(path: str | Path) -> Path:
    p = Path(path).expanduser().resolve()
    return EDITS_DIR.joinpath(*p.parts[1:]).with_name(p.name + ".json")


def _migrate_legacy(path: str | Path) -> None:
    old = legacy_sidecar_path(path)
    if not old.exists():
        return
    new = sidecar_path(path)
    new.parent.mkdir(parents=True, exist_ok=True)
    try:
        if new.exists() and new.stat().st_mtime >= old.stat().st_mtime:
            old.unlink()                       # the store already has a newer copy
        else:
            json.loads(old.read_text())        # only move valid files
            shutil.move(str(old), str(new))    # works across volumes (photos on an external drive)
    except Exception:
        pass                                   # unreadable legacy file: leave it alone


def read_sidecar(path: str | Path) -> dict:
    with _sc_lock:
        _migrate_legacy(path)
        f = sidecar_path(path)
        if f.exists():
            try:
                return json.loads(f.read_text())
            except Exception:
                return {}
        return {}


def write_sidecar(path: str | Path, patch: dict) -> dict:
    with _sc_lock:
        d = read_sidecar(path)
        d.update(patch)
        d["version"] = 2
        d["updated"] = time.time()
        d["photo"] = str(Path(path).expanduser().resolve())
        f = sidecar_path(path)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1))
        os.replace(tmp, f)
    return d


def migrate_folder(folder: str | Path) -> int:
    """Move every legacy edit file under a folder into the store. Returns how many were moved."""
    n = 0
    for old in Path(folder).expanduser().rglob("*" + SIDECAR_SUFFIX):
        photo = old.with_name(old.name[: -len(SIDECAR_SUFFIX)])
        with _sc_lock:
            _migrate_legacy(photo)
        n += not old.exists()
    return n
