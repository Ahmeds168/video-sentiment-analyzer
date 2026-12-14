"""The Stop button: stopping a queued or running analysis, on Colab (JobManager) and Modal (RemoteJobManager)."""
import threading
import time
from pathlib import Path

import pytest

from app.jobs import Job, JobManager, JobStopped
from app.remote_worker import run_job
from tests.test_remote import env, _work  # noqa: F401  (fixture)
from tests.test_pipeline import media  # noqa: F401  (fixture)


class SlowAnalyzer:
    """Calls progress in a loop until told to stop (like Whisper reporting each segment)."""
    def __init__(self):
        self.started = threading.Event()

    def analyze(self, path, progress=None, **kw):
        self.started.set()
        for i in range(400):
            progress(i / 400, "Transcribing speech (Whisper)")
            time.sleep(0.01)
        raise AssertionError("should have been stopped")


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path / "data"))
    from app import config
    config.get_settings.cache_clear()
    s = config.get_settings()
    s.results_dir.mkdir(parents=True, exist_ok=True)
    an = SlowAnalyzer()
    yield JobManager(s, lambda: an), an
    config.get_settings.cache_clear()


def _wait(pred, secs=5):
    end = time.time() + secs
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_local_running_job_stops(local, tmp_path):
    jobs, an = local
    f = tmp_path / "a.mp4"; f.write_bytes(b"x")
    job = jobs.submit(f, "a.mp4", "fast")
    queued = jobs.submit(f, "b.mp4", "fast")          # waits behind the first one
    assert an.started.wait(5)
    assert jobs.stop(queued.id).status == "stopped"    # never starts
    assert jobs.stop(job.id).public()["stopping"] is True
    assert _wait(lambda: job.status == "stopped")
    assert "Stopped by you" in job.error and not (jobs.s.results_dir / f"{job.id}.json").exists()
    assert _wait(lambda: queued.finished is not None) and queued.status == "stopped"
    assert jobs.stop("nope") is None


def test_local_stop_wrapped_by_download_error(local, tmp_path):
    """yt-dlp may wrap our stop signal in its own error; it still counts as stopped."""
    jobs, _ = local
    def fetch(progress):
        try:
            progress(0.01, "Downloading from the link")
            time.sleep(0.2)
            progress(0.015, "Downloading from the link")
        except JobStopped as e:
            raise RuntimeError("ERROR: download aborted") from e
    fetch.wants_progress = True
    job = jobs.submit(None, "link", "fast", fetch=fetch)
    time.sleep(0.05)
    jobs.stop(job.id)
    assert _wait(lambda: job.status == "stopped")


def test_api_stop_endpoint(env, media):  # noqa: F811
    c = env["client"]
    with open(media, "rb") as fh:
        job_id = c.post("/api/analyze", files={"file": ("clip.mp4", fh, "video/mp4")}, data={"mode": "fast"}).json()["job_id"]
    assert c.post("/api/jobs/ffffffffffff/stop").status_code == 404
    j = c.post(f"/api/jobs/{job_id}/stop").json()
    assert j["status"] == "stopped"                          # queued: stopped at once
    assert any(r["id"] == job_id and r["status"] == "stopped" for r in c.get("/api/jobs").json()["jobs"])
    assert _work(env, env["spawned"][0]) is None             # the worker skips it if it still arrives
    assert env["states"][job_id]["status"] == "stopped"


class Call:
    def __init__(self, i): self.object_id = f"fc-{i}"


def test_remote_running_job_stops_then_force(env, media):  # noqa: F811
    cancelled = []
    mgr = env["mgr"]
    mgr._spawn = lambda spec: (env["spawned"].append(spec), Call(len(env["spawned"])))[1]
    mgr._cancel = lambda call_id, force: cancelled.append((call_id, force))
    job = mgr.submit(Path(media), "clip.mp4", "fast")
    assert env["states"][job.id]["call_id"] == "fc-1"
    # worker picks it up and reports progress
    env["states"][job.id] = {**env["states"][job.id], "status": "running", "updated": time.time()}
    j = mgr.stop(job.id)
    assert j.status == "running" and j.stop_requested and j.public()["stopping"]
    assert cancelled == []                                   # asks the worker first
    j = mgr.stop(job.id, force=True)                         # dashboard escalates after 45 s
    assert j.status == "stopped" and cancelled == [("fc-1", True)]
    assert mgr.stop(job.id).status == "stopped"              # pressing again does nothing more


def test_remote_queued_job_cancelled_without_killing_worker(env, media):  # noqa: F811
    cancelled = []
    mgr = env["mgr"]
    mgr._spawn = lambda spec: Call(9)
    mgr._cancel = lambda call_id, force: cancelled.append((call_id, force))
    job = mgr.submit(Path(media), "clip.mp4", "fast")
    assert mgr.stop(job.id).status == "stopped" and cancelled == [("fc-9", False)]


def test_worker_stops_at_next_progress_step(env, media):  # noqa: F811
    states = env["states"]
    spec = {"job_id": "abcabcabcabc", "kind": "analyze", "filename": "clip.mp4", "path": str(media), "mode": "fast"}
    states["abcabcabcabc"] = {"id": "abcabcabcabc", "status": "queued", "updated": time.time()}

    class Analyzer:
        def analyze(self, path, progress=None, **kw):
            progress(0.1, "Transcribing")
            states["abcabcabcabc"] = {**states["abcabcabcabc"], "stop_requested": time.time()}
            time.sleep(3.1)                                   # the worker reads the flag every 3 s
            progress(0.2, "Transcribing")
            raise AssertionError("should have been stopped")

    assert run_job(spec, analyzer=Analyzer(), settings=env["s"], states=states) is None
    st = states["abcabcabcabc"]
    assert st["status"] == "stopped" and "Stopped by you" in st["error"]
    assert not (env["s"].results_dir / "abcabcabcabc.json").exists()


def test_stopped_customer_upload_goes_back_to_inbox_without_retry(env, media):  # noqa: F811
    from app.remote import intake_spec
    from app.remote_worker import pending_uploads
    from tests.test_intake import _arrive
    intake, states = env["intake"], env["states"]
    sub_id = _arrive(env["r2"], media)
    spec = {**intake_spec(intake.get(sub_id)), "job_id": "def0def0def0"}
    states["def0def0def0"] = {"id": "def0def0def0", "status": "queued", "updated": time.time()}

    class Analyzer:
        def analyze(self, path, progress=None, **kw):
            states["def0def0def0"] = {**states["def0def0def0"], "stop_requested": time.time()}
            time.sleep(3.1)
            progress(0.5, "Transcribing")

    assert run_job(spec, analyzer=Analyzer(), settings=env["s"], states=states, intake=intake) is None
    rec = intake.get(sub_id)
    assert rec["status"] == "new" and not rec.get("job_id") and rec["auto_error"] == "Stopped by you"
    assert pending_uploads(intake) == []        # not started again by the 5-minute check
