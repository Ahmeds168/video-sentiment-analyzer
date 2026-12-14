"""Background job queue. Models are large, so jobs run one at a time on a worker thread."""
from __future__ import annotations

import json
import re
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

STOPPED_MSG = "Stopped by you. Nothing was saved; start it again whenever you like."


class JobStopped(Exception):
    """Raised from the progress callback when someone pressed Stop."""


@dataclass
class Job:
    id: str
    path: Path | None
    filename: str
    mode: str
    num_speakers: int | None = None
    language: str | None = None
    status: str = "queued"          # queued | running | done | error | stopped
    progress: float = 0.0
    stage: str = "Waiting in queue"
    error: str | None = None
    result: dict | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    fetch: object | None = field(default=None, repr=False)   # callable that downloads the media first
    source: dict | None = None                                # e.g. {"intake": id} for a customer upload
    genre: str | None = None                                  # type of video, context for the second check
    report: dict | None = field(default=None, repr=False)     # set for a "re-run the second check" job
    stop_requested: float | None = None                       # when Stop was pressed

    def public(self, include_result: bool = True) -> dict:
        d = {"id": self.id, "filename": self.filename, "mode": self.mode, "num_speakers": self.num_speakers,
             "status": self.status,
             "progress": round(self.progress, 3), "stage": self.stage, "error": self.error,
             "created": self.created, "finished": self.finished, "stopping": bool(self.stop_requested)}
        if include_result and self.result is not None:
            d["result"] = self.result
        return d


class JobManager:
    def __init__(self, settings, analyzer_factory):
        self.s = settings
        self._factory = analyzer_factory
        self._analyzer = None
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self.model_lock = threading.Lock()   # one inference at a time
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vsa-worker")

    @property
    def analyzer(self):
        with self._lock:
            if self._analyzer is None:
                self._analyzer = self._factory()
            return self._analyzer

    def submit(self, path: Path | None, filename: str, mode: str, num_speakers: int | None = None,
               language: str | None = None, fetch=None, source: dict | None = None, genre: str | None = None) -> Job:
        """fetch: optional callable returning the media path, run on the worker before analysis
        (customer uploads are downloaded from R2 there, so the request returns at once)."""
        job = Job(id=uuid.uuid4().hex[:12], path=path, filename=filename, mode=mode, num_speakers=num_speakers,
                  language=language, fetch=fetch, source=source, genre=genre)
        with self._lock:
            self._jobs[job.id] = job
        self._pool.submit(self._run, job)
        return job

    def submit_reverify(self, report: dict) -> Job:
        """Run the second check again on a finished report (in the background: it takes minutes)."""
        name = (report.get("meta") or {}).get("filename") or "report"
        job = Job(id=uuid.uuid4().hex[:12], path=None, filename=f"Second check · {name}", mode="reverify", report=report)
        job.stage = "Waiting for the second check"
        with self._lock:
            self._jobs[job.id] = job
        self._pool.submit(self._run, job)
        return job

    def save_text(self, result: dict, text: str) -> str:
        """Keep a text analysis like a finished job, so it shows in Recent analyses and can be reopened."""
        job_id = uuid.uuid4().hex[:12]
        words = " ".join(text.split())
        title = "Text: " + (words[:60] + "…" if len(words) > 60 else words)
        result["meta"].update({"job_id": job_id, "filename": title, "source": "text"})
        (self.s.results_dir / f"{job_id}.json").write_text(json.dumps(result), encoding="utf-8")
        job = Job(id=job_id, path=None, filename=title, mode=result["meta"].get("mode", ""), status="done",
                  progress=1.0, stage="Done", result=result, finished=time.time())
        with self._lock:
            self._jobs[job_id] = job
        return job_id

    def recent(self, limit: int = 30) -> list[dict]:
        """Jobs from this server run plus reports saved earlier, newest first (no full results)."""
        rows: dict[str, dict] = {}
        for f in sorted(self.s.results_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
            if not re.fullmatch(r"[0-9a-f]{12}", f.stem):
                continue
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            m, o = r.get("meta", {}), r.get("overall", {})
            rows[f.stem] = {"id": f.stem, "filename": m.get("filename", ""), "status": "done",
                            "created": f.stat().st_mtime, "duration": m.get("duration"),
                            "risk_score": o.get("risk_score"), "risk_level": o.get("risk_level"),
                            "language": m.get("language"), "source": m.get("source", "video")}
        with self._lock:
            live = [j for j in self._jobs.values() if j.report is None]   # re-checks update an existing report
        for j in live:
            row = rows.get(j.id, {})
            row.update({"id": j.id, "filename": j.filename, "status": j.status, "created": j.created,
                        "progress": round(j.progress, 3), "stage": j.stage})
            if j.result:
                row["source"] = j.result["meta"].get("source", "video")
                row.update({"risk_score": j.result["overall"].get("risk_score"),
                            "risk_level": j.result["overall"].get("risk_level"),
                            "duration": j.result["meta"].get("duration")})
            rows[j.id] = row
        return sorted(rows.values(), key=lambda r: -float(r.get("created") or 0))[:limit]

    def get(self, job_id: str) -> Job | None:
        if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{12}", job_id):
            return None            # ids are 12 hex chars; anything else could be a path trick
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:  # finished in an earlier server run?
            saved = self.s.results_dir / f"{job_id}.json"
            if saved.exists():
                result = json.loads(saved.read_text(encoding="utf-8"))
                stored = result.get("meta", {}).get("stored_path")
                job = Job(id=job_id, path=Path(stored) if stored else None,
                          filename=result.get("meta", {}).get("filename", ""),
                          mode=result.get("meta", {}).get("mode", ""), status="done", progress=1.0,
                          stage="Done", result=result)
        return job

    def stop(self, job_id: str, force: bool = False) -> Job | None:
        """Stop a queued or running analysis. A running one stops at its next progress step
        (within seconds); a queued one never starts."""
        job = self.get(job_id)
        if job is None or job.status not in ("queued", "running"):
            return job
        job.stop_requested = job.stop_requested or time.time()
        if job.status == "queued":
            self._mark_stopped(job)
        else:
            job.stage = "Stopping…"
        return job

    def _mark_stopped(self, job: Job) -> None:
        job.status, job.stage, job.error, job.finished = "stopped", "Stopped", STOPPED_MSG, time.time()
        print(f"[job {job.id}] stopped", flush=True)

    def _run(self, job: Job) -> None:
        last = {"stage": None}
        if job.stop_requested:          # stopped while it waited in the queue
            return

        def progress(frac: float, stage: str) -> None:
            if job.stop_requested:
                raise JobStopped()
            job.progress = max(job.progress, min(1.0, frac))
            job.stage = stage
            base = stage.split(" · ")[0]   # don't log every percentage tick
            if base != last["stage"]:
                last["stage"] = base
                print(f"[job {job.id}] {job.progress * 100:5.1f}%  {base}", flush=True)

        job.status = "running"
        if job.report is not None:
            return self._run_reverify(job, progress)
        try:
            if job.fetch is not None:
                job.stage = getattr(job.fetch, "stage", "Downloading the customer's file")
                print(f"[job {job.id}] {job.stage.lower()}", flush=True)
                got = job.fetch(progress) if getattr(job.fetch, "wants_progress", False) else job.fetch()
                if isinstance(got, tuple):          # (path, title) from a link
                    got, job.filename = got
                job.path = Path(got)
                job.progress = 0.02
            job.stage = "Loading models (first run downloads them)"
            with self.model_lock:
                result = self.analyzer.analyze(job.path, mode=job.mode, filename=job.filename,
                                               progress=progress, num_speakers=job.num_speakers,
                                               language=job.language, genre=job.genre)
            result["meta"]["job_id"] = job.id
            result["meta"]["stored_path"] = str(job.path)
            if job.source:
                result["meta"]["source_upload"] = job.source
            (self.s.results_dir / f"{job.id}.json").write_text(json.dumps(result), encoding="utf-8")
            job.result, job.status, job.progress, job.stage = result, "done", 1.0, "Done"
            print(f"[job {job.id}] done in {result['meta'].get('processing_seconds', '?')}s", flush=True)
        except Exception as exc:  # report the failure to the UI instead of dying silently
            if job.stop_requested:          # Stop pressed (a download may wrap our signal in its own error)
                return self._mark_stopped(job)
            traceback.print_exc()
            job.status, job.error, job.stage = "error", str(exc), "Failed"
        finally:
            job.finished = time.time()

    def _run_reverify(self, job: Job, progress) -> None:
        try:
            job.stage = "Loading the second-check model"
            with self.model_lock:
                result = self.analyzer.reverify(job.report, progress=progress)
            orig = (result.get("meta") or {}).get("job_id")
            if orig and re.fullmatch(r"[0-9a-f]{12}", str(orig)):     # keep the saved report in step
                (self.s.results_dir / f"{orig}.json").write_text(json.dumps(result), encoding="utf-8")
                with self._lock:
                    if orig in self._jobs and self._jobs[orig].status == "done":
                        self._jobs[orig].result = result
            job.result, job.status, job.progress, job.stage = result, "done", 1.0, "Done"
            job.report = {}            # free the copy; keeps it out of Recent analyses
        except Exception as exc:
            if job.stop_requested:
                job.report = {}
                return self._mark_stopped(job)
            traceback.print_exc()
            job.status, job.error, job.stage = "error", str(exc), "Failed"
        finally:
            job.finished = time.time()
