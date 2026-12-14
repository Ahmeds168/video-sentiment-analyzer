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
            ntfy_topic: str | None = None, parts: dict | None = None) -> dict | None:
    """Run one analysis or second check, keeping the shared job state up to date.
    Returns the report, or None if it failed (the error is in the job state).

    parts = {"workers": n, "spawn": start a helper GPU on a task} lets a long file be analysed in
    parts on up to n GPUs at once (app/chunked.py); without it every file is analysed in one pass."""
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
        result = None
        if parts and int(parts.get("workers") or 1) > 1:
            from .chunked import analyze_in_parts, should_split
            from .pipeline.media import probe
            info = probe(path)
            if should_split(info["duration"], settings, int(parts["workers"])):
                try:
                    result = analyze_in_parts(analyzer, path, info, spec=spec, workers=int(parts["workers"]),
                                              spawn=parts["spawn"], progress=progress, commit=commit,
                                              helper_progress=_helper_progress(states, job_id, int(parts["workers"])))
                finally:
                    _forget_helpers(states, job_id, int(parts["workers"]))
        if result is None:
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


def _helper_progress(states, job_id: str, workers: int):
    """How far each helper GPU of a long file is (0..1), read at most every 3 seconds."""
    from .chunked import progress_key
    cache = {"at": 0.0, "values": [0.0] * (workers - 1)}

    def read() -> list[float]:
        if time.time() - cache["at"] >= 3:
            cache["at"] = time.time()
            vals = []
            for w in range(1, workers):
                try:
                    vals.append(float((states.get(progress_key(job_id, w)) or {}).get("progress") or 0.0))
                except Exception:
                    vals.append(0.0)
            cache["values"] = vals
        return cache["values"]
    return read


def _forget_helpers(states, job_id: str, workers: int) -> None:
    from .chunked import progress_key
    for w in range(1, workers):
        try:
            if progress_key(job_id, w) in states:
                states.pop(progress_key(job_id, w))
        except Exception:
            pass


def run_part_task(task: dict, *, analyzer, states) -> list[dict]:
    """What a helper GPU does with its share of a long file's parts (see app/chunked.py): analyse
    them and hand the parts' reports back. It reports progress next to the job and stops when the
    job is stopped."""
    import tempfile

    from .chunked import analyze_parts, progress_key
    from .jobs import JobStopped
    from .pipeline.chunking import Part

    job_id, key = task["job_id"], progress_key(task["job_id"], int(task["worker"]))
    last = {"checked": 0.0, "stop": False}

    def progress(frac: float, stage: str) -> None:
        if time.time() - last["checked"] >= 3:
            last["checked"] = time.time()
            try:
                st = states.get(job_id) or {}
                last["stop"] = bool(st.get("stop_requested")) or st.get("status") in ("stopped", "error")
                states[key] = {"progress": round(float(frac), 4), "stage": stage, "updated": time.time()}
            except Exception:
                pass
        if last["stop"]:
            raise JobStopped()

    path = Path(task["path"])
    if not path.exists():
        raise FileNotFoundError("The file to analyse isn't on the shared volume")
    print(f"[job {job_id}] helper {task['worker']}: parts {[p['index'] + 1 for p in task['parts']]}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        out = analyze_parts(analyzer, path, [Part.from_dict(p) for p in task["parts"]],
                            has_video=bool(task.get("has_video")), mode=task.get("mode"),
                            language=task.get("language"), genre=task.get("genre"),
                            filename=task.get("filename"), progress=progress, workdir=Path(tmp))
    try:
        states[key] = {"progress": 1.0, "stage": "Done", "updated": time.time()}
    except Exception:
        pass
    return out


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
