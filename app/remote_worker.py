"""What the GPU worker does with one job (see app/remote.py and deploy/modal_app.py)."""
from __future__ import annotations

import json
import time
import traceback
import urllib.request
from pathlib import Path


def _update(states, job_id: str, **fields) -> None:
    try:
        st = states.get(job_id) or {"id": job_id}
        states[job_id] = {**st, **fields, "updated": time.time()}
    except Exception:
        traceback.print_exc()        # progress is nice to have; never fail the job over it


def notify(topic: str | None, title: str, message: str) -> None:
    """Phone alert through ntfy, the same app the upload alerts use. No customer details in it:
    ntfy topics are not private."""
    if not topic:
        return
    try:
        req = urllib.request.Request("https://ntfy.sh/", method="POST",
                                     data=json.dumps({"topic": topic, "title": title, "message": message,
                                                      "tags": ["white_check_mark"]}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as exc:
        print("ntfy alert failed:", exc, flush=True)


def run_job(spec: dict, *, analyzer, settings, states, intake=None, commit=lambda: None,
            ntfy_topic: str | None = None) -> dict | None:
    """Run one analysis or second check, keeping the shared job state up to date.
    Returns the report, or None if it failed (the error is in the job state)."""
    from .jobs import STOPPED_MSG, JobStopped
    job_id = spec["job_id"]
    last = {"stage": None, "checked": 0.0, "stop": False}

    def stop_pressed() -> bool:
        """Read the shared state at most every 3 seconds (each read is a network call)."""
        if not last["stop"] and time.time() - last["checked"] >= 3:
            last["checked"] = time.time()
            try:
                st = states.get(job_id) or {}
                last["stop"] = bool(st.get("stop_requested")) or st.get("status") == "stopped"
            except Exception:
                pass
        return last["stop"]

    def progress(frac: float, stage: str) -> None:
        if stop_pressed():
            raise JobStopped()
        frac = max(0.0, min(1.0, float(frac)))
        base = stage.split(" · ")[0]
        if base != last["stage"] or frac - last.get("frac", 0) >= 0.02:
            last.update(stage=base, frac=frac)
            _update(states, job_id, status="running", progress=frac, stage=stage)
            print(f"[job {job_id}] {frac * 100:5.1f}%  {base}", flush=True)

    if stop_pressed():                 # stopped while it waited for the GPU
        print(f"[job {job_id}] stopped before it started", flush=True)
        return None
    _update(states, job_id, status="running", stage="Loading models")
    try:
        if spec["kind"] == "reverify":
            result = analyzer.reverify(spec["report"], progress=progress)
            orig = (result.get("meta") or {}).get("job_id")
            if orig:
                (settings.results_dir / f"{orig}.json").write_text(json.dumps(result), encoding="utf-8")
            commit()
            _update(states, job_id, status="done", progress=1.0, stage="Done", finished=time.time(),
                    result_id=orig or job_id)
            return result

        if spec.get("link"):
            from .fetch_url import download
            link = spec["link"]
            _update(states, job_id, stage="Downloading from the link")
            path, title = download(link["url"], settings.upload_dir, start=link.get("start"), end=link.get("end"),
                                   audio_only=bool(link.get("audio_only")), max_mb=settings.max_upload_mb,
                                   progress=progress)
            spec["filename"] = title
            _update(states, job_id, filename=title)
        elif spec.get("intake_id"):
            if intake is None:
                raise RuntimeError("Customer uploads need the R2 settings on the worker")
            _update(states, job_id, stage="Downloading the customer's file")
            path = Path(intake.download(spec["intake_id"], settings.upload_dir))
            intake.mark(spec["intake_id"], status="analysing", job_id=job_id)
        else:
            path = Path(spec["path"])
            if not path.exists():
                raise FileNotFoundError("The uploaded file isn't on the shared volume")
        result = analyzer.analyze(path, mode=spec.get("mode") or "thorough", filename=spec["filename"],
                                  progress=progress, num_speakers=spec.get("num_speakers"),
                                  language=spec.get("language"), genre=spec.get("genre"))
        result["meta"]["job_id"] = job_id
        result["meta"]["stored_path"] = str(path)
        if spec.get("source"):
            result["meta"]["source_upload"] = spec["source"]
        (settings.results_dir / f"{job_id}.json").write_text(json.dumps(result), encoding="utf-8")
        commit()                     # the report must be on the volume before the dashboard is told
        _update(states, job_id, status="done", progress=1.0, stage="Done", finished=time.time())
        o = result.get("overall", {})
        notify(ntfy_topic, "Spectra: report ready",
               f"An analysis finished ({o.get('risk_level') or '?'} risk). Open the dashboard to review it.")
        return result
    except Exception as exc:
        last["checked"] = 0.0
        if isinstance(exc, JobStopped) or stop_pressed():     # Stop pressed (a download may wrap it)
            print(f"[job {job_id}] stopped", flush=True)
            _update(states, job_id, status="stopped", stage="Stopped", error=STOPPED_MSG, finished=time.time())
            if spec.get("intake_id") and intake is not None:
                try:   # back to the inbox, but not retried automatically
                    intake.mark(spec["intake_id"], status="new", job_id=None, auto_attempts=99,
                                auto_error="Stopped by you")
                except Exception:
                    pass
            return None
        traceback.print_exc()
        _update(states, job_id, status="error", stage="Failed", error=str(exc), finished=time.time())
        if spec.get("intake_id") and intake is not None:
            try:
                intake.mark(spec["intake_id"], status="new", job_id=None, auto_error=str(exc)[:300])
            except Exception:
                pass
        notify(ntfy_topic, "Spectra: analysis failed", "An analysis failed. Open the dashboard for details.")
        return None


def pending_uploads(intake, max_attempts: int = 2) -> list[dict]:
    """Customer uploads that haven't been analysed yet (newest last, so the oldest goes first)."""
    out = []
    for row in intake.list_submissions():
        if row.get("status") != "new" or row.get("job_id"):
            continue
        rec = intake.get(row["id"])
        if rec and int(rec.get("auto_attempts") or 0) < max_attempts:
            out.append(rec)
    return sorted(out, key=lambda r: r.get("uploaded_at") or 0)
