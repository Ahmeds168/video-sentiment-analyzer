"""FastAPI server: upload a video, poll the job, get the detailed report."""
from __future__ import annotations

import base64
import json
import secrets
import uuid
from urllib.parse import urlparse
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import get_settings, load_taxonomy, load_visual_config
from .jobs import JobManager
from .share import ShareStore, TOKEN_RE
from .intake import CODE_RE as INTAKE_CODE_RE, IntakeStore

ALLOWED_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpeg", ".mpg", ".3gp",
               ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}
STATIC = Path(__file__).parent / "static"


class LinkIn(BaseModel):
    """A video to analyse from a link (YouTube, X, ...); start/end like 1:30 to fetch only part of it."""
    url: str = Field(..., max_length=2000)
    mode: str = "thorough"
    num_speakers: int = 0
    language: str = "auto"
    genre: str = "auto"
    start: str | None = Field(None, max_length=12)
    end: str | None = Field(None, max_length=12)
    audio_only: bool = False


class TextIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=20_000)
    mode: str = "thorough"


class ShareIn(BaseModel):
    job_id: str | None = None                  # share a finished analysis on this server...
    report: dict | None = None                 # ...or a report opened from a JSON file (no video)
    expires_in_minutes: int = Field(3 * 24 * 60, ge=5, le=366 * 24 * 60)
    include_video: bool = True
    allow_download: bool = False
    title: str | None = Field(None, max_length=120)
    recipient: str | None = Field(None, max_length=80)     # shown as "Prepared for …" in the shared view
    kind: Literal["full", "transcript", "analysis"] = "full"   # transcript: no scores · analysis: no full transcript


class CodeIn(BaseModel):
    client: str = Field(..., min_length=1, max_length=80)
    days: float = Field(7, gt=0, le=90)
    max_files: int = Field(5, ge=1, le=50)
    max_mb: int = Field(2048, ge=1, le=4096)


class AnalyzeUploadIn(BaseModel):
    mode: str | None = None            # default: what the customer chose on the upload page


class PdfIn(BaseModel):
    report: dict
    title: str | None = Field(None, max_length=160)
    recipient: str | None = Field(None, max_length=80)
    transcript_only: bool = False
    analysis_only: bool = False


class ExtendIn(BaseModel):
    expires_in_minutes: int = Field(..., ge=5, le=366 * 24 * 60)


class ReverifyIn(BaseModel):
    report: dict


class RescoreIn(BaseModel):
    report: dict
    overrides: dict[str, str] = Field(default_factory=dict)   # {segment_id: quoted | own | auto}


def create_app(analyzer_factory=None, share_client=None, job_manager=None) -> FastAPI:
    """job_manager: run jobs somewhere else (deploy/modal_app.py passes a RemoteJobManager)."""
    settings = get_settings()
    taxonomy = load_taxonomy(settings.categories_path)
    visual_cfg = load_visual_config(settings.visual_content_path) if settings.enable_visual_content else None

    if analyzer_factory is None:
        def analyzer_factory():
            from .pipeline.analyzer import VideoAnalyzer
            return VideoAnalyzer(settings, taxonomy)

    jobs = job_manager(settings) if job_manager else JobManager(settings, analyzer_factory)
    app = FastAPI(title="Video Sentiment Analyzer", version="1.0.0",
                  description="Multimodal, multi-category sentiment and harmful-speech analysis of spoken video.")
    app.state.jobs = jobs
    shares = ShareStore(settings, client=share_client)
    app.state.shares = shares
    intake = IntakeStore(settings, shares)
    app.state.intake = intake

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

    def _versioned_index() -> str:
        """index.html with ?v=<content hash> on our scripts and styles, so phones fetch the new
        files after an update instead of a cached old copy."""
        import hashlib
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        for name in ("style.css", "report.js", "app.js"):
            digest = hashlib.sha1((STATIC / name).read_bytes()).hexdigest()[:10]
            html = html.replace(f'"/static/{name}"', f'"/static/{name}?v={digest}"')
        return html

    index_html = _versioned_index()

    @app.get("/", include_in_schema=False)
    def index():
        return HTMLResponse(index_html, headers={"Cache-Control": "no-cache"})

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
                      num_speakers: int = Form(0), language: str = Form("auto"), genre: str = Form("auto")):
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
        from .pipeline.verify import GENRES
        if genre not in GENRES:
            raise HTTPException(400, f"genre must be one of {', '.join(GENRES)}")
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
                          None if language == "auto" else language, genre=None if genre == "auto" else genre)
        return {"job_id": job.id, "status": job.status}

    @app.post("/api/analyze-url")
    def analyze_url(body: LinkIn):
        """Analyse a video from a link: the server downloads it (only the start–end part if given)."""
        from .fetch_url import LinkError, check_range, check_url, download
        from .pipeline.transcribe import LANGUAGES
        from .pipeline.verify import GENRES
        if body.mode not in ("thorough", "fast"):
            raise HTTPException(400, "mode must be 'thorough' or 'fast'")
        if not 0 <= body.num_speakers <= 20:
            raise HTTPException(400, "num_speakers must be between 0 (auto) and 20")
        if body.language != "auto" and body.language not in LANGUAGES:
            raise HTTPException(400, f"language must be auto or one of {', '.join(LANGUAGES)}")
        if body.genre not in GENRES:
            raise HTTPException(400, f"genre must be one of {', '.join(GENRES)}")
        try:
            url = check_url(body.url)
            start, end = check_range(body.start, body.end)
        except LinkError as exc:
            raise HTTPException(400, str(exc))
        host = (urlparse(url).hostname or "link").removeprefix("www.")
        link = {"url": url, "start": start, "end": end, "audio_only": body.audio_only}

        def fetch(progress=None):
            try:
                return download(url, settings.upload_dir, start=start, end=end, audio_only=body.audio_only,
                                max_mb=settings.max_upload_mb, progress=progress)
            except LinkError as exc:
                raise RuntimeError(str(exc)) from None
        fetch.wants_progress = True
        fetch.stage = "Downloading from the link"
        job = jobs.submit(None, f"Link from {host}", body.mode, body.num_speakers or None,
                          None if body.language == "auto" else body.language, fetch=fetch,
                          source={"link": link}, genre=None if body.genre == "auto" else body.genre)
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

    @app.post("/api/jobs/{job_id}/stop")
    def stop_job(job_id: str, force: bool = False):
        """Stop a queued or running analysis (force: shut the GPU worker down if it doesn't stop)."""
        job = jobs.stop(job_id, force=force)
        if job is None:
            raise HTTPException(404, "Job not found")
        return job.public(include_result=False)

    @app.get("/api/jobs/{job_id}/media", include_in_schema=False)
    def job_media(job_id: str):
        job = jobs.get(job_id)
        if job is None or not job.path or not Path(job.path).is_file():
            raise HTTPException(404, "Media not found")
        return FileResponse(job.path)

    @app.post("/api/reverify")
    def reverify(body: ReverifyIn):
        """Re-run the second check on a report (after describing the video and speakers). Poll /api/jobs/{id}."""
        if settings.enable_verify is False:      # None = decided by the GPU when the model loads
            raise HTTPException(400, "The second check is off on this server: tick SECOND_CHECK in Colab cell 2.")
        segs = body.report.get("segments") or []
        if not segs or "zero_shot" not in segs[0]:
            raise HTTPException(400, "This report has no stored model scores, so it can't be checked again. Analyse the video again.")
        job = jobs.submit_reverify(body.report)
        return {"job_id": job.id, "status": job.status}

    @app.get("/api/labels/export")
    def export_labels():
        """Every labelled or second-checked moment in the saved reports, one JSON object per line."""
        import time as _time
        from .labels import collect

        rows = collect(settings.results_dir, taxonomy.categories, taxonomy.scoring)
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        name = f"spectra-labels-{_time.strftime('%Y%m%d')}.jsonl"
        return Response(body, media_type="application/x-ndjson",
                        headers={"Content-Disposition": f'attachment; filename="{name}"', "X-Rows": str(len(rows))})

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

    # ------------------------------------------------------- customer share links
    def _need_shares():
        if not shares.enabled:
            raise HTTPException(503, "Sharing is not set up yet. Missing: " + ", ".join(shares.missing()))

    @app.get("/api/shares/config")
    def share_config():
        return {"enabled": shares.enabled, "missing": shares.missing(), "base_url": settings.share_base_url}

    @app.post("/api/shares")
    def create_share(body: ShareIn):
        """Publish a read-only copy of a report (and its video) for a customer, until it expires."""
        _need_shares()
        media = None
        if body.job_id:
            job = jobs.get(body.job_id)
            if job is None or job.status != "done" or not job.result:
                raise HTTPException(404, "That analysis isn't finished or no longer exists")
            report, media = job.result, job.path
        elif body.report:
            report = body.report
            if body.include_video:
                raise HTTPException(400, "A report opened from a file has no video on the server; share it without the video")
        else:
            raise HTTPException(400, "Give job_id or report")
        if not isinstance(report.get("overall"), dict) or not isinstance(report.get("segments"), list):
            raise HTTPException(400, "That isn't a Spectra report")
        try:
            return shares.create(report, media, body.expires_in_minutes, body.include_video,
                                 body.allow_download, body.title, body.job_id, body.recipient, body.kind)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/shares")
    def list_shares(job_id: str | None = None):
        _need_shares()
        return {"shares": shares.list(job_id)}

    @app.get("/api/shares/{token}")
    def share_status(token: str):
        _need_shares()
        rec = shares.get(token)
        if rec is None:
            raise HTTPException(404, "Link not found")
        return rec

    @app.get("/api/shares/{token}/report")
    def share_report(token: str):
        """Open a shared link's report in the dashboard, e.g. after Colab restarted and the analysis is gone."""
        _need_shares()
        rep = shares.report(token)
        if rep is None:
            raise HTTPException(404, "This link's report is no longer stored (expired links are cleared hourly)")
        return rep

    @app.get("/api/shares/{token}/media")
    def share_media(token: str):
        _need_shares()
        url = shares.video_url(token)
        if not url:
            raise HTTPException(404, "This link has no video")
        return RedirectResponse(url, status_code=302)

    @app.patch("/api/shares/{token}")
    def extend_share(token: str, body: ExtendIn):
        _need_shares()
        try:
            return shares.extend(token, body.expires_in_minutes)
        except KeyError:
            raise HTTPException(404, "Link not found")

    @app.delete("/api/shares/{token}")
    def revoke_share(token: str):
        _need_shares()
        if not TOKEN_RE.fullmatch(token):
            raise HTTPException(404, "Link not found")
        shares.revoke(token)
        return {"revoked": token}

    # ---------------------------------------------------------- customer uploads
    def _need_intake():
        if not intake.enabled:
            raise HTTPException(503, "Customer uploads aren't set up yet. Missing: " + ", ".join(intake.missing()))

    @app.get("/api/intake/config")
    def intake_config():
        return {"enabled": intake.enabled, "missing": intake.missing(), "portal_url": settings.portal_url}

    @app.get("/api/intake/codes")
    def intake_codes():
        _need_intake()
        return {"codes": intake.list_codes()}

    @app.post("/api/intake/codes")
    def intake_new_code(body: CodeIn):
        """An upload code for one customer: who it is for, how long it works, how many files."""
        _need_intake()
        try:
            return intake.create_code(body.client, body.days, body.max_files, body.max_mb)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.delete("/api/intake/codes/{code}")
    def intake_revoke_code(code: str):
        _need_intake()
        if not INTAKE_CODE_RE.fullmatch(code) or not intake.revoke_code(code):
            raise HTTPException(404, "Code not found")
        return {"revoked": code}

    @app.get("/api/intake/submissions")
    def intake_submissions():
        """Files customers have uploaded, with the state of their analysis."""
        _need_intake()
        rows = intake.list_submissions()
        for r in rows:
            job = jobs.get(r["job_id"]) if r.get("job_id") else None
            if job is not None:
                r["job_status"] = job.status
        return {"submissions": rows}

    @app.post("/api/intake/submissions/{sub_id}/analyze")
    def intake_analyze(sub_id: str, body: AnalyzeUploadIn):
        _need_intake()
        rec = intake.get(sub_id)
        if rec is None:
            raise HTTPException(404, "Upload not found")
        mode = body.mode or rec.get("mode") or "thorough"
        if mode not in ("thorough", "fast"):
            raise HTTPException(400, "mode must be 'thorough' or 'fast'")
        language = rec.get("language") if rec.get("language") not in (None, "", "auto") else None
        job = jobs.submit(None, f"{rec.get('client') or 'Customer'} — {rec.get('filename') or 'upload'}",
                          mode, rec.get("speakers") or None, language,
                          fetch=lambda: intake.download(sub_id, settings.upload_dir),
                          source={"intake": sub_id, "client": rec.get("client"),
                                  "email": (rec.get("contact") or {}).get("email"),
                                  "name": (rec.get("contact") or {}).get("name"),
                                  "order": (rec.get("contact") or {}).get("order")},
                          genre=rec.get("genre") if rec.get("genre") not in (None, "", "auto") else None)
        intake.mark(sub_id, status="analysing", job_id=job.id)
        return {"job_id": job.id}

    @app.delete("/api/intake/submissions/{sub_id}")
    def intake_delete(sub_id: str):
        _need_intake()
        if not intake.delete(sub_id):
            raise HTTPException(404, "Upload not found")
        return {"deleted": sub_id}

    @app.post("/api/report/pdf")
    def report_pdf(body: PdfIn):
        """A PDF summary of a report, for clients who need a file (e.g. a Fiverr or Upwork delivery)."""
        from .pdf_report import build_pdf

        if not isinstance(body.report.get("overall"), dict):
            raise HTTPException(400, "That isn't a Spectra report")
        try:
            pdf = build_pdf(body.report, body.title, body.recipient, transcript_only=body.transcript_only,
                            analysis_only=body.analysis_only)
        except Exception as exc:
            raise HTTPException(400, f"Could not make the PDF: {exc}")
        name = "".join(ch for ch in (body.title or "spectra-report") if ch.isalnum() or ch in " -_")[:80].strip() or "spectra-report"
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{name}.pdf"'})

    @app.post("/api/analyze-text")
    def analyze_text(body: TextIn):
        """Run only the text models - useful for quickly testing the categories."""
        with jobs.model_lock:
            result = jobs.analyzer.analyze_text(body.text, mode=body.mode)
        jobs.save_text(result, body.text)
        return result

    return app


app = create_app()
