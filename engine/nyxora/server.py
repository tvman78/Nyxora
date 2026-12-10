"""Local engine API (FastAPI) used by the desktop shell and the web UI.

Silent security layer (never shown to the user):
  * binds to 127.0.0.1 only
  * per-session random token required on every request (header, or query for media/websocket)
  * Host header allow-list blocks DNS-rebinding attacks from web pages
  * uploads are size-limited, renamed and stored only in the inbox folder
  * preview files are served only from their own temp workspace
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse

from . import __version__, logs, naming, pipeline, qualitypack, video
from .audio import FORMATS, NATIVE_READ, probe, save
from .config import paths
from .hardware import detect
from .jobs import JobQueue
from .separation.registry import available_backends
from .settings import MODES, PRESETS, WORKFLOWS, JobSettings, preset
from .tempfiles import TempWorkspace, sweep_stale

log = logs.get("server")
WEB_DIR = Path(os.environ.get("NYXORA_WEB", Path(__file__).resolve().parents[2] / "app" / "web"))
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
MAX_UPLOAD = 4 * 1024 ** 3  # 4 GB
AUDIO_EXT = NATIVE_READ | {".m4a", ".aac", ".opus", ".wma", ".alac", ".ac3"} | video.VIDEO_EXT


def create_app(token: str | None = None) -> FastAPI:
    logs.setup()
    paths.ensure()
    sweep_stale()
    sweep_stale(max_age_hours=24.0, root=paths.inbox)  # uploaded copies are only needed while the app is open
    token = token or os.environ.get("NYXORA_TOKEN") or secrets.token_urlsafe(24)
    queue = JobQueue()
    previews: "OrderedDict[str, TempWorkspace]" = OrderedDict()
    stills: "OrderedDict[str, TempWorkspace]" = OrderedDict()  # before/after video frames

    @asynccontextmanager
    async def lifespan(_app):
        yield
        queue.shutdown()
        for w in [*previews.values(), *stills.values()]:
            w.cleanup()
        shutil.rmtree(paths.temp, ignore_errors=True)

    app = FastAPI(title="Nyxora Engine", version=__version__, docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.token = token
    app.state.queue = queue

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = (request.headers.get("host") or "").rsplit(":", 1)[0]
        if host not in ALLOWED_HOSTS:
            return JSONResponse({"error": "forbidden"}, status_code=403)
        if request.url.path.startswith("/api/") and request.url.path != "/api/health":
            supplied = request.headers.get("x-nyxora-token") or request.query_params.get("token")
            if not supplied or not secrets.compare_digest(supplied, token):
                return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)

    def settings_from(body: dict) -> JobSettings:
        try:
            if body.get("preset") and body["preset"] != "custom":
                return preset(body["preset"], body.get("settings"))
            return JobSettings.from_dict(body.get("settings"))
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc))

    def check_source(src: str) -> str:
        p = Path(src).expanduser()
        if not p.is_file():
            raise HTTPException(400, f"file not found: {src}")
        if p.suffix.lower() not in AUDIO_EXT:
            raise HTTPException(400, f"unsupported file type: {p.suffix}")
        return str(p.resolve())

    # ---- info ---------------------------------------------------------
    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__}

    @app.get("/api/hardware")
    def hardware():
        from .separation import runtime

        data = detect().to_dict()
        best = data["best"]
        usable = runtime.gpu_usable()
        if usable:
            reason = "gpu"
        elif best["kind"] != "cpu" and not data["torch_available"]:
            reason = "gpu_needs_pack"     # a GPU is present, the Quality Pack (torch) is not installed
        elif best["kind"] != "cpu":
            reason = "gpu_low_memory"     # too little GPU memory: the CPU is safer
        else:
            reason = "cpu"
        data["compute"] = {"device": runtime.device(), "gpu_usable": usable, "reason": reason}
        return data

    @app.post("/api/estimate")
    def estimate_time(body: dict):
        """Planned processing time for files of the given durations (seconds) with these settings."""
        from .estimate import estimate_files

        settings = settings_from(body)
        raw = body.get("durations") or []
        vids = list(body.get("videos") or []) + [None] * len(raw)
        pairs = [(float(d), v if isinstance(v, dict) else None) for d, v in zip(raw, vids) if d and float(d) > 0][:500]
        return estimate_files([d for d, _ in pairs], settings, [v for _, v in pairs])

    @app.get("/api/info")
    def info():
        # GPU detection imports torch (seconds on a cold start), so the UI gets it from /api/hardware
        # and can show the settings at once; it is included here only once it is known.
        return {
            "version": __version__,
            "hardware": detect().to_dict() if detect.cache_info().currsize else None,
            "models": available_backends(),
            "workflows": WORKFLOWS, "modes": MODES,
            "presets": {k: {"label": v["label"], "settings": v["settings"]} for k, v in PRESETS.items()},
            "formats": list(FORMATS), "naming_variables": naming.VARIABLES,
            "defaults": JobSettings().to_dict(), "output_dir": str(paths.output),
        }

    @app.post("/api/probe")
    def probe_file(body: dict):
        src = Path(check_source(body.get("source", "")))
        vinfo = None
        if src.suffix.lower() in video.VIDEO_EXT:
            v = video.probe_video(src)
            vinfo = v.to_dict() if v else None
        try:
            info = probe(src)
        except Exception as exc:
            if vinfo:  # a video without sound: still fine for HD upscaling
                return {"sr": 0, "channels": 0, "duration": vinfo["duration"], "subtype": "", "format": "video",
                        "video": vinfo, "no_audio": True}
            log.warning("probe failed for %s: %s", src, exc)
            raise HTTPException(400, "The file could not be read (damaged or unsupported format)")
        if not info.get("duration"):
            raise HTTPException(400, "The file contains no audio")
        if vinfo:
            info["video"] = vinfo
        return info

    # ---- restore & HD -------------------------------------------------
    @app.get("/api/restore/status")
    def restore_status():
        """What the video side can do on this computer, and what is missing (with the fix)."""
        from . import upscale

        cap = video.capabilities()
        hw = video.hardware_encoder() if cap["ok"] else None
        return {"ffmpeg": {"ok": cap["ok"], "error": cap["error"], "version": cap["version"].split(" Copyright")[0]},
                "encoder": hw or ("libx264" if cap["ok"] else None),
                "encoder_hint": "" if hw or not cap["ok"] else video.hardware_hint(), "ai": upscale.status()}

    @app.post("/api/restore/still")
    def restore_still(body: dict):
        """One frame before and after the HD chain, for a side-by-side check."""
        src = Path(check_source(body.get("source", "")))
        settings = settings_from(body)
        try:
            video.require_ffmpeg()
        except video.MediaError as exc:
            raise HTTPException(400, str(exc))
        info = video.probe_video(src)
        if info is None:
            raise HTTPException(400, f"This file has no picture to upscale: {src.name}")
        at = float(body.get("at", info.duration / 3))
        ws = TempWorkspace("still").__enter__()
        notes: list[str] = []
        try:
            plan, upscaler = pipeline.video_plan(info, settings, notes)
            files = video.still_frames(src, info, plan, at, ws.dir, upscaler)
        except video.MediaError as exc:
            ws.cleanup()
            raise HTTPException(400, str(exc))
        except Exception as exc:
            ws.cleanup()
            log.exception("still frame failed")
            raise HTTPException(500, f"preview failed: {exc}")
        pid = uuid.uuid4().hex[:12]
        stills[pid] = ws
        while len(stills) > 3:
            stills.popitem(last=False)[1].cleanup()
        return {"urls": {k: f"/api/restore/still/{pid}/{k}" for k in files}, "at": at, "ai": plan.ai,
                "width": plan.out_w, "height": plan.out_h, "source": [info.width, info.height], "notes": notes}

    @app.get("/api/restore/still/{pid}/{name}")
    def restore_still_file(pid: str, name: str):
        ws = stills.get(pid)
        if not ws or name not in ("before", "after"):
            raise HTTPException(404, "preview expired")
        return FileResponse(ws.dir / f"{name}.png", media_type="image/png")

    @app.post("/api/naming/preview")
    def naming_preview(body: dict):
        tpl = body.get("template", naming.DEFAULT_TEMPLATE)
        unknown = naming.validate(tpl)
        sample = naming.render(tpl, name="My Song", stem="vocals", mode="max", preset="clean-vocals",
                               workflow="vocals", format="flac", sr=44100, bits="PCM_24", index=1)
        return {"valid": not unknown, "unknown": unknown, "example": sample}

    # ---- uploads (browser drag & drop) -------------------------------
    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...)):
        ext = Path(file.filename or "").suffix.lower()
        if ext not in AUDIO_EXT:
            raise HTTPException(400, f"unsupported file type: {ext}")
        safe = naming.sanitize(Path(file.filename).stem)
        dest = naming.unique_path(paths.inbox / f"{safe}{ext}")
        size = 0
        with dest.open("wb") as fh:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    fh.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, "file too large")
                fh.write(chunk)
        return {"path": str(dest), "name": file.filename, "size": size}

    # ---- queue --------------------------------------------------------
    @app.get("/api/jobs")
    def list_jobs():
        return {"jobs": queue.list(), "paused": queue.paused}

    @app.post("/api/jobs")
    def add_jobs(body: dict):
        sources = body.get("sources") or []
        if not sources:
            raise HTTPException(400, "no sources")
        settings = settings_from(body)
        return {"jobs": [queue.add(check_source(s), settings).to_dict() for s in sources]}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        return {"ok": queue.cancel(job_id)}

    @app.delete("/api/jobs/{job_id}")
    def remove_job(job_id: str):
        return {"ok": queue.remove(job_id)}

    @app.post("/api/jobs/{job_id}/move")
    def move_job(job_id: str, body: dict):
        queue.move(job_id, int(body.get("delta", 0)))
        return {"ok": True}

    @app.post("/api/jobs/reorder")
    def reorder(body: dict):
        queue.reorder(list(body.get("order", [])))
        return {"ok": True}

    @app.post("/api/jobs/clear")
    def clear():
        return {"removed": queue.clear_finished()}

    @app.post("/api/queue/pause")
    def pause():
        queue.pause()
        return {"paused": True}

    @app.post("/api/queue/resume")
    def resume():
        queue.resume()
        return {"paused": False}

    # ---- A/B preview --------------------------------------------------
    @app.post("/api/preview")
    def make_preview(body: dict):
        src = check_source(body.get("source", ""))
        settings = settings_from(body)
        start = float(body.get("start", 0.0))
        end = float(body.get("end", start + 20.0))
        if end - start > 120:
            end = start + 120.0
        ws = TempWorkspace("preview").__enter__()
        try:
            data = pipeline.preview(src, settings, start, end, ws.dir)
        except pipeline.JobError as exc:
            ws.cleanup()
            raise HTTPException(400, str(exc))
        except Exception as exc:
            ws.cleanup()
            log.exception("preview failed")
            raise HTTPException(500, f"preview failed: {exc}")
        pid = uuid.uuid4().hex[:12]
        previews[pid] = ws
        while len(previews) > 4:  # keep only the latest previews on disk
            previews.popitem(last=False)[1].cleanup()
        data["urls"] = {k: f"/api/preview/{pid}/{k}" for k in data.pop("files")}
        data["id"] = pid
        return data

    @app.get("/api/preview/{pid}/{stem}")
    def preview_file(pid: str, stem: str):
        ws = previews.get(pid)
        if not ws:
            raise HTTPException(404, "preview expired")
        f = (ws.dir / f"{naming.sanitize(stem)}.wav").resolve()
        if ws.dir.resolve() not in f.parents or not f.is_file():
            raise HTTPException(404, "not found")
        return FileResponse(f, media_type="audio/wav")

    @app.get("/api/file")
    def local_file(path: str):
        """Stream a local audio file (original input or a finished output) for playback."""
        return FileResponse(check_source(path))

    # ---- audio editor -------------------------------------------------
    def edit_project(body: dict) -> dict:
        project = body.get("project") or {}
        for c in project.get("clips") or []:
            c["source"] = check_source(str(c.get("source", "")))
        return project

    @app.post("/api/edit/preview")
    def edit_preview(body: dict):
        """Render the edited timeline for listening; the reply carries the waveform of the result."""
        from . import editor
        from .audio import ExportSpec

        project = edit_project(body)
        ws = TempWorkspace("edit").__enter__()
        try:
            out = editor.render(project, ws.dir)
            # 24-bit is plenty for listening and keeps long previews quick to write and load.
            save(out, ws.dir / "edit.wav", ExportSpec(format="wav", bit_depth="24"))
        except editor.EditError as exc:
            ws.cleanup()
            raise HTTPException(400, str(exc))
        except Exception as exc:
            ws.cleanup()
            log.exception("edit preview failed")
            raise HTTPException(500, f"preview failed: {exc}")
        pid = uuid.uuid4().hex[:12]
        previews[pid] = ws
        while len(previews) > 4:
            previews.popitem(last=False)[1].cleanup()
        return {"url": f"/api/preview/{pid}/edit", "duration": out.duration, "sr": out.sr,
                "channels": out.channels, "peaks": editor.peaks(out.data)}

    @app.post("/api/edit/save")
    def edit_save(body: dict):
        """Write the edited timeline with the export settings (format, bit depth, folder, file name)."""
        from . import editor
        from .audio import LOSSY

        project = edit_project(body)
        settings = settings_from(body)
        ceiling = -1.0 if settings.export.format in LOSSY else -0.1
        try:
            with TempWorkspace("edit-save") as ws:
                out = editor.render(project, ws.dir, ceiling_db=ceiling)
                first = Path(project["clips"][0]["source"])
                out_dir = pipeline.resolve_output_dir(settings, first)
                bits = settings.export.resolve_subtype(out.subtype) or settings.export.format
                name = naming.render(settings.naming, name=first.stem, stem="edit", mode="edit", preset="edit",
                                     workflow="edit", format=settings.export.format, sr=out.sr, bits=bits, index=1)
                target = naming.unique_path(out_dir / (name + FORMATS[settings.export.format][0]))
                written = save(out, target, settings.export)
        except editor.EditError as exc:
            raise HTTPException(400, str(exc))
        log.info("edit saved: %s (%.1fs, %d clip(s))", written.name, out.duration, len(project["clips"]))
        return {"path": str(written), "duration": out.duration}

    # ---- quality pack -------------------------------------------------
    @app.get("/api/qualitypack")
    def qp_status():
        return qualitypack.status()

    @app.post("/api/qualitypack/install")
    def qp_install():
        return qualitypack.install()

    @app.post("/api/qualitypack/cancel")
    def qp_cancel():
        return {"ok": qualitypack.cancel()}

    # ---- logs ---------------------------------------------------------
    @app.get("/api/logs", response_class=PlainTextResponse)
    def get_logs():
        return logs.report()

    @app.post("/api/logs/export")
    def export_logs():
        target = naming.unique_path(paths.logs / f"nyxora-report-{naming.render('{date}_{time}')}.txt")
        return {"path": str(logs.export(target))}

    # ---- events -------------------------------------------------------
    @app.websocket("/api/events")
    async def events(ws: WebSocket):
        host = (ws.headers.get("host") or "").rsplit(":", 1)[0]
        supplied = ws.query_params.get("token", "")
        if host not in ALLOWED_HOSTS or not secrets.compare_digest(supplied, token):
            await ws.close(code=1008)
            return
        await ws.accept()
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)

        def listener(event: dict) -> None:
            loop.call_soon_threadsafe(lambda: q.full() or q.put_nowait(event))

        queue.subscribe(listener)
        try:
            await ws.send_text(json.dumps({"type": "list", "jobs": queue.list(), "paused": queue.paused}))
            while True:
                event = await q.get()
                if event["type"] == "list":
                    event = {"type": "list", "jobs": queue.list(), "paused": queue.paused}
                await ws.send_text(json.dumps(event))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            queue.unsubscribe(listener)

    # ---- web UI -------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def index():
        html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        return html.replace("__NYXORA_TOKEN__", token)

    @app.get("/{asset:path}")
    def asset(asset: str):
        f = (WEB_DIR / asset).resolve()
        if WEB_DIR.resolve() not in f.parents or not f.is_file():
            raise HTTPException(404)
        return FileResponse(f)


    return app


def _warm_up() -> None:
    """Loads the heavy libraries in the background after the UI is up, so the first job starts quickly."""
    try:
        detect()
        import scipy.ndimage  # noqa: F401
        import scipy.signal  # noqa: F401
    except Exception as exc:  # warm-up is only an optimisation
        log.warning("warm-up failed: %s", exc)


def serve(port: int = 47800, open_browser: bool = False) -> None:
    import uvicorn

    app = create_app()
    url = f"http://127.0.0.1:{port}/"
    print(f"NYXORA_READY {url} token={app.state.token}", flush=True)
    import threading

    warm = threading.Timer(1.5, _warm_up)
    warm.daemon = True
    warm.start()
    if open_browser:
        import webbrowser

        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
