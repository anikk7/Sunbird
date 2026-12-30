"""Kestrel HTTP API + static UI."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import Body, FastAPI, HTTPException, Request
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import ai, autoedit, cull, depth as D, importer, masks as M, photoio, pipeline, prompts, segment, wildlife, versions, taste
from . import scenes
from .config import ALL_EXT, CAMERAS, SUBJECTS, CACHE_DIR, WEB_DIR, load_settings, save_settings

app = FastAPI(title="Kestrel")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


@app.middleware("http")
async def local_only(request: Request, call_next):
    origin = request.headers.get("origin")
    if ((origin and origin != f"{request.url.scheme}://{request.url.netloc}")
            or request.headers.get("sec-fetch-site") == "cross-site"):
        return Response("Open Kestrel directly on this computer.", status_code=403)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
        "frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


def _subject(body):
    mode = body.get("subject_mode", load_settings()["subject_mode"])
    if mode not in SUBJECTS:
        raise HTTPException(422, "Unknown subject mode")
    return mode


@app.on_event("startup")
def _move_legacy_edit_files():
    """Older versions saved DSC_xxxx.NEF.kestrel.json next to each photo; move them into ~/.kestrel/edits."""
    import threading

    def run():
        try:
            n = photoio.migrate_folder(load_settings()["library_root"])
            if n:
                print(f"Kestrel: moved {n} edit files out of the photo folders into ~/.kestrel/edits")
        except Exception as ex:
            print("Kestrel: edit-file migration skipped:", ex)

    threading.Thread(target=run, daemon=True).start()
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _jpeg(arr_u8: np.ndarray, q=90) -> Response:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(arr_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def _check(path: str) -> str:
    if not path or Path(path).suffix.lower() not in ALL_EXT or not Path(path).is_file():
        raise HTTPException(404, f"not found: {path}")
    return path


@app.get("/")
def index():
    # stamp asset links with their modification time so an updated app.js / style.css is never served stale
    import re
    v = int(max((WEB_DIR / f).stat().st_mtime for f in ("app.js", "style.css")))
    html = re.sub(r"\?v=\w+", f"?v={v}", (WEB_DIR / "index.html").read_text())
    return Response(html, media_type="text/html", headers={"Cache-Control": "no-store"})


# ------------------------------------------------------------------ settings / status

@app.get("/api/status")
def status():
    return {"settings": load_settings(), "ai": ai.status(), "segmenter": segment.available(),
            "depth": D.available(), "faces": scenes.FACE_MODEL.exists(), "looks": autoedit.LOOK_NAMES}


@app.post("/api/settings")
def settings(patch: dict = Body(...)):
    if patch.get("camera","all") not in tuple(CAMERAS) or patch.get("subject_mode","auto") not in SUBJECTS:
        raise HTTPException(422, "Choose a supported camera and subject")
    if "ollama_url" in patch and patch["ollama_url"] not in ("http://localhost:11434","http://127.0.0.1:11434"):
        raise HTTPException(422, "Use a local Ollama server")
    return save_settings(patch)


@app.post("/api/ai/test")
async def ai_test(body: dict = Body(default={})):
    prov = body.get("provider") or "claude"
    mod = body.get("model") or None
    return await run_in_threadpool(ai.test_provider, prov, mod)


# ------------------------------------------------------------------ import / cull

@app.get("/api/sources")
def sources():
    return {"cards": importer.list_sources(), "recent": load_settings().get("recent_sources", [])}


@app.post("/api/pick-folder")
async def pick_folder(body: dict = Body(default={})):
    """Open a native macOS Finder folder-picker dialog and return the chosen POSIX path."""
    import subprocess
    kind = body.get("kind") or "source"
    prompt = (
        "Choose your Kestrel library folder"
        if kind == "library"
        else "Choose a folder of photos to import"
    )
    initial = (body.get("initial") or "").strip()
    init_dir = Path(initial).expanduser() if initial else None
    if not init_dir or not init_dir.is_dir():
        init_dir = Path.home() / "Pictures"
        if not init_dir.is_dir():
            init_dir = Path.home()

    def _ask():
        script = (
            "on run argv\n"
            "  set p to item 1 of argv\n"
            "  set d to POSIX file (item 2 of argv)\n"
            "  activate\n"
            "  POSIX path of (choose folder with prompt p default location d)\n"
            "end run\n"
        )
        r = subprocess.run(
            ["/usr/bin/osascript", "-e", script, "--", prompt, str(init_dir)],
            capture_output=True, text=True, timeout=300,
        )
        if r.returncode != 0:
            return None
        chosen = r.stdout.strip().rstrip("/")
        return chosen or "/"

    chosen = await run_in_threadpool(_ask)
    return {"path": chosen, "cancelled": chosen is None}


@app.post("/api/scan")
async def scan(body: dict = Body(...)):
    root = str(Path(body["path"]).expanduser())
    if not Path(root).is_dir():
        raise HTTPException(404, "folder not found")
    rec = [r for r in load_settings().get("recent_sources", []) if r != root]
    save_settings({"recent_sources": [root] + rec[:7]})
    items = await run_in_threadpool(importer.scan, root, load_settings()["camera"])
    return {"items": items, "root": root}


@app.get("/api/thumb")
async def thumb(path: str, size: int = 480):
    data = await run_in_threadpool(photoio.thumbnail_jpeg, _check(path), size)
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.get("/api/preview")
async def preview(path: str, size: int = 1800):
    arr = await run_in_threadpool(photoio.embedded_preview, _check(path), size)
    return _jpeg(arr, 88)


@app.get("/api/focusmap")
def focusmap(path: str):
    f = CACHE_DIR / "focus" / f"{photoio.file_key(_check(path))}.png"
    if not f.exists():
        raise HTTPException(404)
    m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    rgba = np.zeros(m.shape + (4,), np.uint8)
    hot = np.clip((m - 0.25) / 0.6, 0, 1)
    rgba[..., 0] = 40
    rgba[..., 1] = 255
    rgba[..., 2] = 120
    rgba[..., 3] = (hot * 220).astype(np.uint8)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    return Response(buf.tobytes(), media_type="image/png")


@app.post("/api/analyze")
def analyze(body: dict = Body(...)):
    items = body["items"]                     # [{id, path, timestamp}]
    use_ai = body.get("ai", False)
    job = importer.new_job("analyze", len(items))
    meta = {it["id"]: it for it in items}

    engine, j_model = ai.resolve_role("judge", body.get("engine"), body.get("model")) if use_ai else ("off", "")
    subject = _subject(body)
    detector = wildlife.local_model() if subject not in ("portrait","landscape") and engine != "off" and body.get("detect",True) else None
    def fn(it):
        animals = []
        mode, faces = scenes.resolve(it["path"],subject)
        if detector and mode in ("animal","bird"):
            try:
                animals = wildlife.locate(it["path"], detector, mode)
            except Exception as exc:
                job["errors"].append(f"Local locator skipped: {str(exc)[:100]}")
        m = cull.analyze(it["path"], animals, mode, faces)
        return it["id"], {"m": m}

    def finish(job):
        batch = [{"id": k, "timestamp": meta[k].get("timestamp") or 0, "m": v["m"]} for k, v in job["results"].items()]
        cull.score_batch(batch)

        if engine != "off":
            tasks = cull.judge_tasks(batch, int(body.get("ai_limit", 0)))
            budget = sum(map(len, tasks))
            job["message"] = f"AI comparing {len(tasks)} bursts ({budget} finalists)…"
            job["total"] += len(tasks)
            job["judging"] = {"scheduled": budget, "scenes": len(tasks)}
            for cands in tasks:
                if job.get("cancel"):
                    break
                try:
                    mode = cands[0]["m"].get("mode","animal")
                    custom = scenes.judge(mode,len(cands))
                    if len(cands) >= 2:
                        strip = cull.burst_contact_strip(cands, lambda b: meta[b["id"]]["path"])
                        prompt = custom or scenes.GUIDE[mode] + " " + prompts.BURST_JUDGE.replace("{n}", str(len(cands)))
                        res, used, err = ai.ask(prompt, [strip], engine, prompts.BURST_JUDGE_SCHEMA, model=j_model or None)
                        if res and isinstance(res.get("frames"), list):
                            winner = str(res.get("winner") or "").strip().upper()
                            by_lbl = {str(f.get("label") or "").strip().upper(): f for f in res["frames"] if isinstance(f, dict)}
                            for idx, b in enumerate(cands):
                                lbl = chr(ord("A") + idx)
                                f = by_lbl.get(lbl) or (res["frames"][idx] if idx < len(res["frames"]) else None)
                                if not isinstance(f, dict):
                                    continue
                                rub = {k: float(np.clip(_num(f.get(k)) or 5, 1, 10)) for k in prompts.JUDGE_KEYS}
                                b["ai"] = {
                                    "aesthetic": prompts.judge_appeal(rub, res.get("keeper_type")), "rubric": rub,
                                    "keeper_type": res.get("keeper_type"), "eye_visible": f.get("eye_visible"),
                                    "engine": used, "subject_sharp": f.get("subject_sharp"),
                                    "species": res.get("species"), "comment": f.get("comment"),
                                    "burst_winner": (lbl == winner),
                                }
                    else:
                        b = cands[0]
                        full = cull.judge_view(meta[b["id"]]["path"], 1600)
                        crop = cull.head_crop(meta[b["id"]]["path"], b["m"])
                        res, used, err = ai.ask(custom or scenes.GUIDE[mode]+" "+prompts.JUDGE, [full, crop], engine, prompts.JUDGE_SCHEMA, model=j_model or None)
                        if res:
                            rub = {k: float(np.clip(_num(res.get(k)) or 5, 1, 10)) for k in prompts.JUDGE_KEYS}
                            b["ai"] = {
                                "aesthetic": prompts.judge_appeal(rub, res.get("keeper_type")), "rubric": rub,
                                "keeper_type": res.get("keeper_type"), "subjects": res.get("subjects"),
                                "eye_visible": res.get("eye_visible"), "engine": used,
                                "subject_sharp": res.get("subject_sharp"), "species": res.get("species"),
                                "comment": res.get("comment"),
                            }
                    if not res:
                        job["errors"].append(str(err or "Judge returned no scores")[:240])
                except Exception as ex:
                    job["errors"].append(str(ex))
                job["done"] += 1
            cull.score_batch(batch)
        cull.annotate_duplicates(batch)
        for b in batch:
            job["results"][b["id"]] = {k: v for k, v in b.items() if k != "m"} | {
                "m": {k: v for k, v in b["m"].items() if k not in ("emb", "pose_emb")}}
        job["selected"] = cull.auto_select(batch, body.get("threshold", 55), body.get("per_burst", 2))

    importer.run_job(job, items, fn, workers=4, finish=finish)
    return {"job": job["id"]}


def _num(v):
    try:
        return float(v)
    except Exception:
        return None


@app.get("/api/jobs/{jid}")
def job(jid: str, results: bool = True):
    j = importer.JOBS.get(jid)
    if not j:
        raise HTTPException(404)
    if results:
        return j
    return {k: v for k, v in j.items() if k != "results"}


@app.post("/api/jobs/{jid}/cancel")
def cancel(jid: str):
    if jid in importer.JOBS:
        importer.JOBS[jid]["cancel"] = True
    return {"ok": True}


@app.post("/api/import")
def do_import(body: dict = Body(...)):
    s = load_settings()
    root = body.get("dest_root") or s["library_root"]
    template = body.get("template") or s["folder_template"]
    event = body.get("event", "")
    pairs = body.get("pairs", s.get("import_jpeg_pairs", True))
    save_settings({"library_root": root, "folder_template": template})
    items = body["items"]                 # [{path, pair, timestamp, cull}]
    job = importer.new_job("import", len(items))
    job["dest"] = []

    def fn(it):
        dest = importer.dest_folder(root, template, event, it.get("timestamp"))
        st, d = importer.copy_one(it["path"], dest)
        if pairs and it.get("pair"):
            importer.copy_one(it["pair"], dest)
        if it.get("cull") and st == "copied":
            photoio.write_sidecar(d, {"cull": it["cull"]})
        if str(dest) not in job["dest"]:
            job["dest"].append(str(dest))
        return it["path"], {"status": st, "dest": d}

    importer.run_job(job, items, fn, workers=3)
    return {"job": job["id"]}


# ------------------------------------------------------------------ library

@app.get("/api/folders")
def folders(root: str | None = None):
    root = root or load_settings()["library_root"]
    return {"root": root, "folders": importer.list_folders(root)}


@app.get("/api/folder")
async def folder(path: str):
    return {"items": await run_in_threadpool(importer.list_folder, path)}


# ------------------------------------------------------------------ develop

@app.get("/api/edit")
async def edit_load(path: str):
    _check(path)
    sc = photoio.read_sidecar(path)
    ex = await run_in_threadpool(photoio.read_exif, path)
    params = pipeline.normalize(sc.get("params"))
    return {"params": params, "auto": sc.get("auto") if params != pipeline.defaults() else None,
            "generated": sc.get("generated"), "source":sc.get("source"),"feedback":sc.get("feedback"), "rating": sc.get("rating", 0),
            "cull": sc.get("cull"), "exif": ex, "defaults": pipeline.defaults()}


@app.post("/api/edit/save")
def edit_save(body: dict = Body(...)):
    path = _check(body["path"])
    sc = photoio.read_sidecar(path)
    photoio.write_sidecar(path, versions.manual_patch(sc, body))
    return {"ok": True}


@app.post("/api/feedback")
def feedback(body: dict = Body(...)):
    path = _check(body["path"])
    action = body["action"]
    if action not in taste.ACTIONS:
        raise HTTPException(400, "Unknown feedback")
    sc = photoio.read_sidecar(path)
    taste.feedback(path, action, sc.get("params") or pipeline.defaults())
    photoio.write_sidecar(path, {"feedback":None if action=="forget" else action})
    return {"ok":True}


@app.post("/api/render")
async def render(body: dict = Body(...)):
    path = _check(body["path"])
    size = int(body.get("size", 1600))
    t = time.time()
    y = await run_in_threadpool(pipeline.render_path, path, body.get("params") or {}, size, bool(body.get("crop", True)))
    r = _jpeg(pipeline.to_u8(y), 90)
    r.headers["X-Render-Ms"] = str(int((time.time() - t) * 1000))
    return r


@app.post("/api/mask")
async def mask_preview(body: dict = Body(...)):
    path = _check(body["path"])
    size = int(body.get("size", 1000))

    def run():
        lin = photoio.load_linear(path, size)
        ctx = pipeline.make_ctx(path, lin)
        ctx.animals = body.get("animals")
        H, W = lin.shape[:2]
        return M.render_mask(body["mask"], H, W, ctx)

    a = await run_in_threadpool(run)
    rgba = np.zeros(a.shape + (4,), np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = 40
    rgba[..., 2] = 60
    rgba[..., 3] = (a * 170).astype(np.uint8)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    return Response(buf.tobytes(), media_type="image/png", headers={"Cache-Control": "no-store"})


def _exported_path(path: str, subfolder: str = "Edited", dest: str | None = None) -> Path:
    out_dir = Path(dest or (Path(path).parent / subfolder))
    if not dest and (Path(subfolder).is_absolute() or ".." in Path(subfolder).parts):
        raise ValueError("Use a relative export subfolder")
    out = out_dir / (Path(path).stem + ".jpg")
    if out.resolve() == Path(path).resolve():
        raise ValueError("Select a different export folder to protect the original")
    return out


_export_lock = threading.Lock()


def _export_photo(path: str, P: dict, **kwargs) -> str:
    # A second job (or Develop) can start while a batch is rendering.
    with _export_lock:
        return _render_export(path, P, **kwargs)


def _render_export(path: str, P: dict, quality: int | None = None, long_edge: int | None = None,
                  subfolder: str = "Edited", dest: str | None = None) -> str:
    """Render and atomically save an edited photo as a high-quality JPEG with EXIF.
    Writes to a .part temp file first so interrupted exports never leave corrupted JPEGs."""
    s = load_settings()
    q = int(s.get("export_quality", 92) if quality is None else quality)
    le = int((s.get("export_long_edge", 0) if long_edge is None else long_edge) or 0)
    y = pipeline.render_path(path, P, None)
    u8 = pipeline.to_u8(y)
    del y
    try:
        inspection = autoedit.inspect_native(path, P, u8)
    except (RuntimeError, ValueError, OSError, cv2.error) as exc:
        inspection = {"status":"inspection unavailable","reason":str(exc)[:150]}
    if le and max(u8.shape[:2]) > le:
        u8 = photoio.fit(u8, le)
    out = _exported_path(path, subfolder=subfolder, dest=dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    from PIL import Image
    try:
        Image.fromarray(u8).save(tmp, format="JPEG", quality=q, subsampling=0, exif=photoio.exif_bytes_for_export(path) or b"")
        tmp.replace(out)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    photoio.write_sidecar(path, {"export": {
        "key":versions.export_key(path,P,q,le), "file":versions.stamp(out),
        "quality":q,"long_edge":le,"params":P,"inspection":inspection}})
    return str(out)


def _require_provider(engine: str | None):
    if engine in ai.FRONTIER_PROVIDERS:
        ok, _active, err = ai.any_frontier_ready(engine)
        if not ok:
            raise HTTPException(409, err or f"{engine} is not available")


@app.post("/api/autoedit")
async def autoedit_ep(body: dict = Body(...)):
    path = _check(body["path"])
    body["subject_mode"] = _subject(body)
    arch_prov = body.get("engine")
    if arch_prov in ai.FRONTIER_PROVIDERS:
        await run_in_threadpool(_require_provider, arch_prov)
    res = await run_in_threadpool(
        autoedit.auto_edit, path, body.get("look", "auto"), body.get("warmth", "neutral"),
        arch_prov, bool(body.get("crop", True)), body.get("aspect"), bool(body.get("review", True)),
        body.get("architect_model"), body.get("reviewer_engine"), body.get("reviewer_model"),
        bool(body.get("compare",False)),bool(body.get("detect",True)),bool(body.get("personalize",True)), body["subject_mode"],
    )
    if arch_prov in ai.FRONTIER_PROVIDERS and res["summary"].get("engine") not in ai.FRONTIER_PROVIDERS:
        raise HTTPException(503, res["summary"].get("ai_error") or "Architect unavailable")
    await run_in_threadpool(versions.generated,path,res,versions.request_key(path,body))
    if body.get("auto_export"):
        def _save_and_export():
            return _export_photo(
                path, res["params"],
                quality=body.get("export_quality"),
                long_edge=body.get("export_long_edge"),
                subfolder=body.get("subfolder", "Edited"),
                dest=body.get("dest"),
            )

        out = await run_in_threadpool(_save_and_export)
        res["exported"] = out
        res["summary"]["inspection"] = photoio.read_sidecar(path)["export"]["inspection"]
        res["summary"].setdefault("notes", []).append(f"Auto-exported → {Path(out).parent.name}/{Path(out).name}")
    return res


@app.post("/api/autoedit/refine")
async def refine_ep(body: dict = Body(...)):
    return await run_in_threadpool(
        autoedit.refine, _check(body["path"]), body["params"], body.get("engine"), body.get("model")
    )


@app.post("/api/autoedit/scale")
def scale_ep(body: dict = Body(...)):
    return {"params": autoedit.scale_params(body["params"], float(body.get("k", 1)))}


@app.post("/api/auto/basic")
async def auto_basic(body: dict = Body(...)):
    """Auto for the Basic panel only (tone + WB), no masks."""
    path = _check(body["path"])

    def run():
        mode, boxes = scenes.resolve(path,_subject(body))
        if mode in ("portrait","landscape"):
            b = scenes.recipe(path,mode,boxes,"auto","neutral")[0]
        else:
            b = autoedit._base_tone(autoedit.analyze(path))
        return {k: b[k] for k in ("exposure", "contrast", "highlights", "shadows", "whites", "blacks", "temp", "tint", "vibrance") if k in b}

    return await run_in_threadpool(run)


@app.post("/api/auto/crop")
async def auto_crop_ep(body: dict = Body(...)):
    path = _check(body["path"])

    def run():
        mode,_ = scenes.resolve(path,_subject(body))
        if mode in ("portrait","landscape"):
            return {"crop": None, "facing": "unknown"}
        a = autoedit.analyze(path,body.get("animals"))
        facing = body.get("facing") or a["facing"]
        return {"crop": autoedit.auto_crop(a, facing, None, body.get("aspect")), "facing": facing}

    return await run_in_threadpool(run)


@app.post("/api/batch/autoedit")
def batch_autoedit(body: dict = Body(...)):
    paths = [_check(p) for p in body["paths"]]
    body["subject_mode"] = _subject(body)
    arch_prov, arch_mod = ai.resolve_role("architect", body.get("engine"), body.get("architect_model"))
    rev_prov = body.get("reviewer_engine")
    rev_mod = body.get("reviewer_model")
    auto_export = bool(body.get("auto_export", True))
    resume = bool(body.get("resume", True))
    exp_q = body.get("export_quality")
    exp_le = body.get("export_long_edge")
    exp_sub = body.get("subfolder", "Edited")

    # Pre-scan for resume: separate already-finished photos, edit-saved-but-unexported photos, and pending photos
    skipped: list[tuple[str, dict]] = []
    work_items: list[dict] = []
    for p in dict.fromkeys(paths):
        key = versions.request_key(p,body)
        sc = photoio.read_sidecar(p)
        out_f = _exported_path(p,subfolder=exp_sub)
        mode = versions.resume_mode(p,sc,key,out_f,auto_export,exp_q,exp_le) if resume else "edit"
        if mode in ("skipped","protected"):
            info = {"status":"skipped","protected":mode=="protected"}
            if mode == "skipped" and auto_export:
                info["exported"] = str(out_f)
            skipped.append((p,info))
            continue
        work_items.append({"name":Path(p).name,"path":p,"mode":mode,"sc":sc,"key":key})

    needs_ai = any(it["mode"] == "edit" for it in work_items)
    if needs_ai:
        _require_provider(arch_prov)

    job = importer.new_job("autoedit", len(skipped)+len(work_items))
    job["skipped"] = len(skipped)
    for p, info in skipped:
        job["results"][p] = info
    job["done"] = len(skipped)

    if not work_items:
        job["status"] = "done"
        job["finished"] = time.time()
        job["message"] = f"All {len(paths)} photos already done (uncheck Resume to re-edit)"
        return {"job": job["id"]}

    if skipped:
        job["message"] = f"Resuming from {len(skipped)}/{len(paths)} ({len(work_items)} remaining)…"

    def fn(item):
        p, mode, sc = item["path"], item["mode"], item["sc"]
        if mode == "export_only" and sc is not None:
            # AI edit was already saved before interruption — export directly without spending AI calls!
            P = pipeline.normalize(sc.get("params"))
            out_path = _export_photo(p, P, quality=exp_q, long_edge=exp_le, subfolder=exp_sub)
            summary = dict(sc.get("auto") or {})
            summary["exported"] = out_path
            summary["status"] = "exported_existing"
            summary["inspection"] = photoio.read_sidecar(p)["export"]["inspection"]
            job["message"] = f"Exported saved edit {job['done'] + 1}/{job['total']} (resumed)"
            return p, summary

        r = autoedit.auto_edit(
            p, body.get("look", "auto"), body.get("warmth", "neutral"), arch_prov,
            bool(body.get("crop", True)), None, bool(body.get("review", True)),
            arch_mod or None, rev_prov, rev_mod,
            bool(body.get("compare",False)),bool(body.get("detect",True)),bool(body.get("personalize",True)), body["subject_mode"],
        )
        used_eng = r["summary"].get("engine")
        if arch_prov in ai.FRONTIER_PROVIDERS and used_eng not in ai.FRONTIER_PROVIDERS:
            raise RuntimeError(f"{Path(p).name}: AI providers unavailable ({r['summary'].get('ai_error')}); edit not saved")
        # Save sidecar BEFORE export so even if export is interrupted, the AI edit is never lost
        versions.generated(p,r,item["key"])
        if auto_export:
            out_path = _export_photo(p, r["params"], quality=exp_q, long_edge=exp_le, subfolder=exp_sub)
            r["summary"]["exported"] = out_path
            r["summary"].setdefault("notes", []).append(f"Auto-exported → {Path(out_path).parent.name}/{Path(out_path).name}")
            r["summary"]["inspection"] = photoio.read_sidecar(p)["export"]["inspection"]
        li = ai.limit_info(arch_prov) if arch_prov in ai.FRONTIER_PROVIDERS else None
        lim_tag = f" · {arch_prov} resets {li['reset_str']}" if li else ""
        verb = "Edited & exported" if auto_export else "Edited"
        job["message"] = f"{verb} {job['done'] + 1}/{job['total']} · using {used_eng}{lim_tag}"
        return p, r["summary"]

    importer.run_job(job, work_items, fn, workers=1)
    return {"job": job["id"]}


@app.post("/api/export")
def export(body: dict = Body(...)):
    paths = [_check(p) for p in body["paths"]]
    q = body.get("quality")
    long_edge = body.get("long_edge")
    sub = body.get("subfolder", "Edited")
    dest = body.get("dest")
    resume = bool(body.get("resume", False))
    job = importer.new_job("export", len(paths))
    todo = []
    for p in paths:
        out_f = _exported_path(p, subfolder=sub, dest=dest)
        if resume and versions.current(p,photoio.read_sidecar(p),out_f,q,long_edge):
            job["results"][p] = {"out": str(out_f), "status": "skipped"}
            job["done"] += 1
        else:
            todo.append(p)
    if not todo:
        job["status"] = "done"
        job["finished"] = time.time()
        return {"job": job["id"]}

    def fn(p):
        P = photoio.read_sidecar(p).get("params") or pipeline.defaults()
        out = _export_photo(p, P, quality=q, long_edge=long_edge, subfolder=sub, dest=dest)
        return p, {"out": out, "inspection":photoio.read_sidecar(p)["export"]["inspection"]}

    importer.run_job(job, todo, fn, workers=1)
    return {"job": job["id"]}


@app.post("/api/reveal")
def reveal(body: dict = Body(...)):
    import subprocess
    p = str(Path(body["path"]).resolve())
    if Path(p).exists():
        subprocess.Popen(["open", "-R", p] if Path(p).is_file() else ["open", p])
    return {"ok": True}
