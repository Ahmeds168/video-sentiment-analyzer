"""FastAPI server: upload a video, poll the job, get the detailed report."""
from __future__ import annotations

import base64
import json
import secrets
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import get_settings, load_taxonomy, load_visual_config
from .jobs import JobManager

ALLOWED_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpeg", ".mpg", ".3gp",
               ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}
STATIC = Path(__file__).parent / "static"


class TextIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=20_000)
    mode: str = "thorough"


class RescoreIn(BaseModel):
    report: dict
    overrides: dict[str, str] = Field(default_factory=dict)   # {segment_id: quoted | own | auto}


def create_app(analyzer_factory=None) -> FastAPI:
    settings = get_settings()
    taxonomy = load_taxonomy(settings.categories_path)
    visual_cfg = load_visual_config(settings.visual_content_path) if settings.enable_visual_content else None

    if analyzer_factory is None:
        def analyzer_factory():
            from .pipeline.analyzer import VideoAnalyzer
            return VideoAnalyzer(settings, taxonomy)

    jobs = JobManager(settings, analyzer_factory)
    app = FastAPI(title="Video Sentiment Analyzer", version="1.0.0",
                  description="Multimodal, multi-category sentiment and harmful-speech analysis of spoken video.")
    app.state.jobs = jobs

    if settings.password:
        expected = settings.password.encode()

        @app.middleware("http")
        async def require_password(request: Request, call_next):
            """HTTP Basic auth for the whole app (any user name, the configured password)."""
            if request.url.path == "/api/health":
                return await call_next(request)
            header = request.headers.get("authorization", "")
            if header.lower().startswith("basic "):
                try:
                    _, _, given = base64.b64decode(header[6:]).decode().partition(":")
                    if secrets.compare_digest(given.encode(), expected):
                        return await call_next(request)
                except Exception:
                    pass
            return Response("Password required", status_code=401,
                            headers={"WWW-Authenticate": 'Basic realm="Spectra"'})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "models": settings.model_names(), "mode": settings.mode,
                "license_profile": settings.license_profile}

    @app.get("/api/credits")
    def credits():
        """Models in use, their licences, and required attributions."""
        return {"license_profile": settings.license_profile, "models": settings.credits()}

    @app.get("/api/categories")
    def categories():
        out = taxonomy.public()
        if visual_cfg:
            out["visual"] = [{"id": c["id"], "label": c.get("label", c["id"]), "prompts": c["prompts"]}
                             for c in visual_cfg.get("categories", [])]
        return out

    @app.post("/api/analyze")
    async def analyze(file: UploadFile = File(...), mode: str = Form("thorough"),
                      num_speakers: int = Form(0), language: str = Form("auto")):
        ext = Path(file.filename or "").suffix.lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXT))}")
        if mode not in ("thorough", "fast"):
            raise HTTPException(400, "mode must be 'thorough' or 'fast'")
        if not 0 <= num_speakers <= 20:
            raise HTTPException(400, "num_speakers must be between 0 (auto) and 20")
        from .pipeline.transcribe import LANGUAGES
        if language != "auto" and language not in LANGUAGES:
            raise HTTPException(400, f"language must be auto or one of {', '.join(LANGUAGES)}")
        dest = settings.upload_dir / f"{uuid.uuid4().hex}{ext}"
        limit = settings.max_upload_mb * 1024 * 1024
        size = 0
        with open(dest, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB")
                out.write(chunk)
        job = jobs.submit(dest, file.filename or dest.name, mode, num_speakers or None,
                          None if language == "auto" else language)
        return {"job_id": job.id, "status": job.status}

    @app.get("/api/jobs")
    def recent_jobs():
        """Recent analyses on this server, newest first (without full reports)."""
        return {"jobs": jobs.recent()}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str, include_result: bool = True):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Job not found")
        return job.public(include_result=include_result)

    @app.get("/api/jobs/{job_id}/media", include_in_schema=False)
    def job_media(job_id: str):
        job = jobs.get(job_id)
        if job is None or not job.path or not Path(job.path).exists():
            raise HTTPException(404, "Media not found")
        return FileResponse(job.path)

    @app.post("/api/rescore")
    def rescore(body: RescoreIn):
        """Apply reviewer corrections (e.g. 'this sentence is a quote') and rebuild the report."""
        from .pipeline.fusion import rescore_report

        try:
            new = rescore_report(body.report, body.overrides, taxonomy.categories, taxonomy.groups,
                                 taxonomy.scoring, visual_cfg=visual_cfg)
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(400, f"Could not re-score this report: {exc}")
        job_id = (new.get("meta") or {}).get("job_id")
        job = jobs.get(job_id) if job_id else None
        if job is not None and job.status == "done":       # keep the saved copy in sync
            job.result = new
            (settings.results_dir / f"{job.id}.json").write_text(json.dumps(new), encoding="utf-8")
        return new

    @app.post("/api/analyze-text")
    def analyze_text(body: TextIn):
        """Run only the text models - useful for quickly testing the categories."""
        with jobs.model_lock:
            return jobs.analyzer.analyze_text(body.text, mode=body.mode)

    return app


app = create_app()
