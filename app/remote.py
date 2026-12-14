"""Jobs that run on a separate GPU worker (Modal) instead of inside the web server.

The dashboard runs on a small CPU container that sleeps when nobody uses it; the analysis runs
on a GPU container that starts only for a job. They share:

  * a volume mounted at VSA_DATA_DIR (uploads and finished reports, as on Colab), and
  * a small key-value store of job states, so progress shows while the GPU works.

RemoteJobManager has the same methods main.py uses on JobManager, so the rest of the app
doesn't know where the work happens. The Modal objects are passed in (deploy/modal_app.py),
which keeps this module importable and testable without Modal.
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path

from .jobs import STOPPED_MSG, Job

ID_RE = re.compile(r"[0-9a-f]{12}")
ACTIVE = ("queued", "running")
STALE_AFTER = 6 * 3600      # a job with no word from the worker for this long is reported as failed


def new_job_id() -> str:
    return uuid.uuid4().hex[:12]


def job_state(job_id: str, filename: str, mode: str, **extra) -> dict:
    return {"id": job_id, "filename": filename, "mode": mode, "status": "queued", "progress": 0.0,
            "stage": "Waiting for the GPU (starting it can take a minute)", "error": None,
            "created": time.time(), "updated": time.time(), "finished": None, **extra}


def intake_spec(rec: dict, mode: str | None = None) -> dict:
    """The job for a customer upload, with the choices they made on the upload page."""
    mode = mode or rec.get("mode") or "thorough"
    if mode not in ("thorough", "fast"):
        raise ValueError("mode must be 'thorough' or 'fast'")
    lang = rec.get("language")
    genre = rec.get("genre")
    contact = rec.get("contact") or {}
    return {"kind": "analyze", "intake_id": rec["id"],
            "filename": f"{rec.get('client') or 'Customer'} — {rec.get('filename') or 'upload'}",
            "mode": mode, "num_speakers": rec.get("speakers") or None,
            "language": lang if lang not in (None, "", "auto") else None,
            "genre": genre if genre not in (None, "", "auto") else None,
            "source": {"intake": rec["id"], "client": rec.get("client"), "email": contact.get("email"),
                       "name": contact.get("name"), "order": contact.get("order")}}


class _TextProxy:
    """jobs.analyzer.analyze_text(...) for the text tester, answered by the GPU worker."""

    def __init__(self, call_text):
        self._call = call_text

    def analyze_text(self, text: str, mode: str = "thorough") -> dict:
        return self._call(text, mode)


class RemoteJobManager:
    def __init__(self, settings, *, states, spawn, call_text, reload=None, commit=None, cancel=None):
        """states: dict-like shared store (modal.Dict); spawn(spec): start a GPU job (may return a
        call handle with .object_id); cancel(call_id, force): cancel that call, force=True also
        shuts down the worker running it;
        call_text(text, mode): run the text models on the GPU and return the result;
        reload()/commit(): sync the shared volume (no-ops in tests)."""
        self.s = settings
        self.states = states
        self._spawn = spawn
        self._reload = reload or (lambda: None)
        self._commit = commit or (lambda: None)
        self._cancel = cancel
        self.model_lock = threading.Lock()
        self.analyzer = _TextProxy(call_text)

    # ------------------------------------------------------------------ starting jobs
    def _start(self, spec: dict) -> Job:
        job_id = new_job_id()
        spec = {**spec, "job_id": job_id}
        self.states[job_id] = job_state(job_id, spec["filename"], spec.get("mode", ""),
                                        source=spec.get("source"))
        self._commit()                 # the worker must see an uploaded file on the volume
        try:
            call = self._spawn(spec)
            call_id = getattr(call, "object_id", None)
            if call_id:
                self.states[job_id] = {**self.states[job_id], "call_id": call_id}
        except Exception as exc:
            self.states[job_id] = {**self.states[job_id], "status": "error", "stage": "Failed",
                                   "error": f"Couldn't start the GPU worker: {exc}", "finished": time.time()}
        return self.get(job_id)

    def submit(self, path: Path | None, filename: str, mode: str, num_speakers: int | None = None,
               language: str | None = None, fetch=None, source: dict | None = None, genre: str | None = None) -> Job:
        spec = {"kind": "analyze", "filename": filename, "mode": mode, "num_speakers": num_speakers,
                "language": language, "genre": genre, "source": source}
        if source and source.get("link"):
            spec["link"] = source["link"]            # the worker downloads it from the site itself
        elif source and source.get("intake"):
            spec["intake_id"] = source["intake"]     # the worker downloads it from R2 itself
        elif path is not None:
            spec["path"] = str(path)
        else:
            raise ValueError("Nothing to analyse")
        return self._start(spec)

    def submit_reverify(self, report: dict) -> Job:
        name = (report.get("meta") or {}).get("filename") or "report"
        return self._start({"kind": "reverify", "filename": f"Second check · {name}", "mode": "reverify",
                            "report": report})

    def save_text(self, result: dict, text: str) -> str:
        job_id = new_job_id()
        words = " ".join(text.split())
        title = "Text: " + (words[:60] + "…" if len(words) > 60 else words)
        result["meta"].update({"job_id": job_id, "filename": title, "source": "text"})
        (self.s.results_dir / f"{job_id}.json").write_text(json.dumps(result), encoding="utf-8")
        self._commit()
        return job_id

    # ------------------------------------------------------------------ stopping jobs
    def _cancel_call(self, st: dict, force: bool) -> None:
        if self._cancel and st.get("call_id"):
            try:
                self._cancel(st["call_id"], force)
            except Exception as exc:
                print(f"couldn't cancel {st['call_id']}: {exc}", flush=True)

    def stop(self, job_id: str, force: bool = False) -> Job | None:
        """Stop a queued or running analysis. Queued: cancelled before the GPU picks it up.
        Running: the worker stops at its next progress step. force (the dashboard sends it if
        the worker hasn't stopped after a while): shut the worker down, which always works."""
        if not isinstance(job_id, str) or not ID_RE.fullmatch(job_id):
            return None
        st = self._state(job_id)
        if st is None or st.get("status") not in ACTIVE:
            return self.get(job_id)
        now = time.time()
        if st.get("status") == "queued" or force:
            self._cancel_call(st, force=st.get("status") != "queued")
            self.states[job_id] = {**st, "status": "stopped", "stage": "Stopped", "error": STOPPED_MSG,
                                   "stop_requested": st.get("stop_requested") or now, "finished": now, "updated": now}
            self._release_intake(st)
        else:
            self.states[job_id] = {**st, "stop_requested": st.get("stop_requested") or now, "stage": "Stopping…"}
        return self.get(job_id)

    def _release_intake(self, st: dict) -> None:
        """A stopped customer upload goes back to the inbox, without being retried automatically."""
        intake_id = (st.get("source") or {}).get("intake")
        if not intake_id:
            return
        try:
            from .intake import IntakeStore
            from .share import ShareStore
            store = IntakeStore(self.s, ShareStore(self.s))
            if store.enabled:
                store.mark(intake_id, status="new", job_id=None, auto_attempts=99, auto_error="Stopped by you")
        except Exception as exc:
            print("couldn't update the upload after stopping:", exc, flush=True)

    # ------------------------------------------------------------------ reading jobs
    def _state(self, job_id: str) -> dict | None:
        try:
            st = self.states.get(job_id)
        except Exception:
            return None
        if st and st.get("status") in ACTIVE and time.time() - float(st.get("updated") or 0) > STALE_AFTER:
            st = {**st, "status": "error", "stage": "Failed",
                  "error": "The GPU worker stopped without finishing (it may have run out of time or memory)."}
        return st

    def _saved(self, job_id: str) -> dict | None:
        f = self.s.results_dir / f"{job_id}.json"
        if not f.exists():
            self._reload()
        if f.exists():
            try:
                return json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def get(self, job_id: str) -> Job | None:
        if not isinstance(job_id, str) or not ID_RE.fullmatch(job_id):
            return None
        st = self._state(job_id)
        result = None
        if st is None or st.get("status") == "done":
            result = self._saved(st.get("result_id", job_id) if st else job_id)
            if result is None and st is None:
                return None
            if result is None:           # done, but the report isn't visible yet: say so instead of failing
                st = {**st, "status": "running", "stage": "Saving the report"}
        if st is None:
            m = result.get("meta", {})
            stored = m.get("stored_path")
            return Job(id=job_id, path=Path(stored) if stored else None, filename=m.get("filename", ""),
                       mode=m.get("mode", ""), status="done", progress=1.0, stage="Done", result=result)
        stored = (result or {}).get("meta", {}).get("stored_path")
        return Job(id=job_id, path=Path(stored) if stored else None, filename=st.get("filename", ""),
                   mode=st.get("mode", ""), status=st["status"], progress=float(st.get("progress") or 0),
                   stage=st.get("stage", ""), error=st.get("error"), result=result,
                   created=float(st.get("created") or time.time()), finished=st.get("finished"),
                   source=st.get("source"), stop_requested=st.get("stop_requested"))

    def recent(self, limit: int = 30) -> list[dict]:
        self._reload()
        rows: dict[str, dict] = {}
        files = sorted(self.s.results_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
        for f in files:
            if not ID_RE.fullmatch(f.stem):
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
        try:
            states = list(self.states.items())
        except Exception:
            states = []
        for job_id, st in states:
            if not ID_RE.fullmatch(str(job_id)):
                continue                       # a long file's helper progress ("<job>.part2"), not a job
            if st.get("mode") == "reverify" or job_id in rows:
                continue
            st = self._state(job_id) or st
            if st.get("status") == "done":
                continue                       # its report is listed above once the volume catches up
            rows[job_id] = {"id": job_id, "filename": st.get("filename", ""), "status": st.get("status"),
                            "created": st.get("created"), "progress": round(float(st.get("progress") or 0), 3),
                            "stage": st.get("stage")}
        return sorted(rows.values(), key=lambda r: -float(r.get("created") or 0))[:limit]
