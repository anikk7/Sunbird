"""SD-card discovery, scanning, background jobs (analyze / import / export / batch edit)."""
from __future__ import annotations

import os
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import photoio
from .config import ALL_EXT, CAMERAS, IMG_EXT, RAW_EXT

JOBS: dict[str, dict] = {}
_pool = ThreadPoolExecutor(max_workers=4)


# ------------------------------------------------------------------ sources

def list_sources() -> list[dict]:
    out = []
    vol = Path("/Volumes")
    if vol.exists():
        for v in sorted(vol.iterdir()):
            try:
                if v.name == "Macintosh HD" or v.is_symlink():
                    continue
                dcim = v / "DCIM"
                if dcim.is_dir():
                    st = shutil.disk_usage(v)
                    out.append({"name": v.name, "path": str(dcim), "kind": "card",
                                "free_gb": round(st.free / 1e9, 1), "total_gb": round(st.total / 1e9, 1)})
            except Exception:
                continue
    return out


def scan(root: str, camera: str = "all") -> list[dict]:
    """List photos under root; RAW+JPEG pairs collapse into one item (RAW primary)."""
    rootp = Path(root).expanduser()
    files = []
    allowed = CAMERAS[camera] | IMG_EXT
    for dp, dn, fn in os.walk(rootp):
        dn[:] = [d for d in dn if not d.startswith(".")]
        for f in fn:
            if f.startswith("."):
                continue
            p = Path(dp) / f
            if p.suffix.lower() in allowed:
                files.append(p)
    by_stem = {}
    for p in sorted(files):
        group = by_stem.setdefault(str(p.with_suffix("")).lower(), ([], []))
        group[0 if p.suffix.lower() in RAW_EXT else 1].append(p)
    items = []
    for raws, other in by_stem.values():
        pair = next((p for p in other if p.suffix.lower() in (".jpg", ".jpeg")), None) if raws else None
        for primary in raws + [p for p in other if p != pair]:
            items.append({"id": str(primary), "path": str(primary), "name": primary.name,
                          "pair": str(pair) if pair and primary == raws[0] else None,
                          "size": primary.stat().st_size, "is_raw": primary in raws})

    def fill(it):
        ex = photoio.read_exif(it["path"])
        it["timestamp"] = ex.get("timestamp")
        it["datetime"] = ex.get("datetime")
        it["exif"] = {k: ex.get(k) for k in ("model", "lens", "iso", "shutter", "fnumber", "focal")}
        return it

    with ThreadPoolExecutor(8) as ex:
        items = list(ex.map(fill, items))
    items.sort(key=lambda it: (it.get("timestamp") or 0, it["name"]))
    return items


# ------------------------------------------------------------------ jobs

def new_job(kind: str, total: int) -> dict:
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"id": jid, "kind": kind, "total": total, "done": 0, "status": "running",
                 "results": {}, "errors": [], "started": time.time(), "message": ""}
    return JOBS[jid]


def run_job(job: dict, items: list, fn, workers: int = 4, finish=None):
    def worker():
        lock = threading.Lock()

        def one(it):
            if job.get("cancel"):
                return
            try:
                key, res = fn(it)
                with lock:
                    job["results"][key] = res
            except Exception as ex:
                lbl = it if isinstance(it, str) else (it.get("name", it) if isinstance(it, dict) else str(it[0] if isinstance(it, tuple) and it else it))
                with lock:
                    job["errors"].append(f"{lbl}: {ex}")
                traceback.print_exc()
            finally:
                with lock:
                    job["done"] += 1

        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, items))
        try:
            if finish:
                finish(job)
        except Exception as ex:
            job["errors"].append(str(ex))
            job["status"] = "failed"
            job["finished"] = time.time()
            return
        job["status"] = "cancelled" if job.get("cancel") else "done"
        job["finished"] = time.time()

    threading.Thread(target=worker, daemon=True).start()
    return job


# ------------------------------------------------------------------ import

def dest_folder(root: str, template: str, event: str, ts: float | None) -> Path:
    dt = datetime.fromtimestamp(ts or time.time())
    rel = template.format(year=dt.strftime("%Y"), month=dt.strftime("%m"), day=dt.strftime("%d"),
                          date=dt.strftime("%Y-%m-%d"), event=event or "").strip()
    rel = "/".join(part.strip() for part in rel.split("/") if part.strip())
    base = Path(root).expanduser().resolve()
    folder = (base / rel).resolve()
    if not folder.is_relative_to(base):
        raise ValueError("Import folder must be inside the library")
    return folder


def copy_one(src: str, dest_dir: Path) -> tuple[str, str]:
    """Copy with verification; returns (status, dest)."""
    s = Path(src)
    dest_dir.mkdir(parents=True, exist_ok=True)
    import filecmp
    import tempfile
    if not s.is_file() or s.suffix.lower() not in ALL_EXT:
        raise ValueError("Choose a photo to import")
    with tempfile.TemporaryDirectory(dir=dest_dir) as work:
        tmp = Path(work) / "photo"
        shutil.copy2(s, tmp)
        if not filecmp.cmp(s, tmp, shallow=False):
            raise IOError("Copy verification failed")
        i = 0
        while True:
            d = dest_dir / (s.name if not i else f"{s.stem}_{i}{s.suffix}")
            try:
                os.link(tmp, d)
                return "copied", str(d)
            except FileExistsError:
                if d.is_file() and filecmp.cmp(s, d, shallow=False):
                    return "skipped", str(d)
                i += 1


def list_folders(root: str) -> list[dict]:
    rootp = Path(root).expanduser()
    out = []
    if not rootp.exists():
        return out
    for dp, dn, fn in os.walk(rootp):
        dn[:] = sorted(d for d in dn if not d.startswith(".") and d != "Edited")
        n = sum(1 for f in fn if Path(f).suffix.lower() in ALL_EXT and not f.startswith("."))
        if n:
            out.append({"path": dp, "name": os.path.relpath(dp, rootp), "count": n})
        if dp.count(os.sep) - str(rootp).count(os.sep) >= 4:
            dn[:] = []
    out.sort(key=lambda f: f["name"], reverse=True)
    return out


def list_folder(folder: str) -> list[dict]:
    items = scan(folder) if Path(folder).exists() else []
    items = [it for it in items if Path(it["path"]).parent == Path(folder)]
    edited_dir = Path(folder) / "Edited"
    for it in items:
        sc = photoio.read_sidecar(it["path"])
        from . import pipeline
        it["edited"] = bool(sc.get("params") and sc["params"] != pipeline.defaults() and sc.get("source") != "reset")
        exp_f = edited_dir / (Path(it["path"]).stem + ".jpg")
        try:
            it["exported"] = exp_f.is_file() and exp_f.stat().st_size > 1024
        except Exception:
            it["exported"] = False
        it["rating"] = sc.get("rating", 0)
        it["score"] = (sc.get("cull") or {}).get("score")
        it["flags"] = (sc.get("cull") or {}).get("flags", [])
        it["look"] = (sc.get("auto") or {}).get("look_name")
    return items
