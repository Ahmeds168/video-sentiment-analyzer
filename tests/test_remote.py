"""Spectra on Modal: the dashboard hands jobs to a GPU worker (app/remote.py, app/remote_worker.py).
Modal itself is replaced by a plain dict (job states) and a list (spawned jobs)."""
import time

import pytest
from fastapi.testclient import TestClient

from app.intake import IntakeStore
from app.main import create_app
from app.remote import RemoteJobManager, intake_spec
from app.remote_worker import pending_uploads, run_job
from app.share import ShareStore
from tests.fakes import FakeR2
from tests.test_intake import _arrive
from tests.test_pipeline import media  # noqa: F401  (fixture)
from tests.test_share import _factory


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path / "data"))
    from app import config
    config.get_settings.cache_clear()
    s = config.get_settings()
    s.upload_dir.mkdir(parents=True, exist_ok=True)
    s.results_dir.mkdir(parents=True, exist_ok=True)
    r2, states, spawned = FakeR2(), {}, []
    analyzer = _factory()
    texts = []

    def call_text(text, mode):
        texts.append(text)
        return analyzer.analyze_text(text, mode=mode)

    mgr = RemoteJobManager(s, states=states, spawn=spawned.append, call_text=call_text)
    client = TestClient(create_app(share_client=r2, job_manager=lambda _s: mgr))
    intake = IntakeStore(s, ShareStore(s, client=r2))
    yield {"s": s, "r2": r2, "states": states, "spawned": spawned, "analyzer": analyzer, "client": client,
           "intake": intake, "mgr": mgr, "texts": texts}
    config.get_settings.cache_clear()


def _work(env, spec):
    """What the GPU worker does with a spawned job."""
    return run_job(spec, analyzer=env["analyzer"], settings=env["s"], states=env["states"], intake=env["intake"])


def test_upload_goes_to_the_worker_and_the_report_comes_back(env, media):  # noqa: F811
    c = env["client"]
    with open(media, "rb") as f:
        r = c.post("/api/analyze", files={"file": ("clip.mp4", f, "video/mp4")}, data={"mode": "fast"})
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    spec = env["spawned"][0]
    assert spec["job_id"] == job_id and spec["kind"] == "analyze" and spec["path"].endswith(".mp4")
    j = c.get(f"/api/jobs/{job_id}").json()
    assert j["status"] == "queued" and "GPU" in j["stage"]
    assert any(row["id"] == job_id and row["status"] == "queued" for row in c.get("/api/jobs").json()["jobs"])

    assert _work(env, spec) is not None
    j = c.get(f"/api/jobs/{job_id}").json()
    assert j["status"] == "done" and j["result"]["meta"]["job_id"] == job_id
    rows = [row for row in c.get("/api/jobs").json()["jobs"] if row["id"] == job_id]
    assert len(rows) == 1 and rows[0]["status"] == "done"          # listed once, from the saved report


def test_customer_upload_is_downloaded_by_the_worker(env, media):  # noqa: F811
    sub_id = _arrive(env["r2"], media)
    c = env["client"]
    r = c.post(f"/api/intake/submissions/{sub_id}/analyze", json={"mode": "fast"})
    assert r.status_code == 200
    spec = env["spawned"][0]
    assert spec["intake_id"] == sub_id and "path" not in spec and spec["language"] == "ur"
    assert spec["num_speakers"] == 2 and spec["genre"] == "commentary"
    report = _work(env, spec)
    assert report["meta"]["source_upload"]["email"] == "ali@example.com"
    assert (env["s"].upload_dir / f"intake-{sub_id}.mp4").exists()     # kept for a share link with video
    rows = c.get("/api/intake/submissions").json()["submissions"]
    assert rows[0]["job_status"] == "done"


def test_inbox_check_starts_new_uploads_once(env, media):  # noqa: F811
    old = _arrive(env["r2"], media, sub_id="a" * 24, uploaded_at=1)
    new = _arrive(env["r2"], media, sub_id="b" * 24, uploaded_at=2)
    _arrive(env["r2"], media, sub_id="c" * 24, status="analysing", job_id="0123456789ab")
    todo = pending_uploads(env["intake"])
    assert [r["id"] for r in todo] == [old, new]                       # oldest first, analysed ones skipped
    spec = intake_spec(todo[0])
    assert spec["mode"] == "thorough" and spec["filename"] == "ABC News — Interview 1.mp4"
    job = env["mgr"]._start(spec)
    env["intake"].mark(old, status="analysing", job_id=job.id)
    assert [r["id"] for r in pending_uploads(env["intake"])] == [new]


def test_failed_customer_job_goes_back_to_the_inbox(env, media):  # noqa: F811
    sub_id = _arrive(env["r2"], media)
    rec = env["intake"].get(sub_id)
    env["intake"].mark(sub_id, auto_attempts=1)
    job = env["mgr"]._start(intake_spec(rec))
    env["r2"].objects.pop(rec["key"])                                  # the file vanished
    assert _work(env, env["spawned"][0]) is None
    assert env["mgr"].get(job.id).status == "error"
    back = env["intake"].get(sub_id)
    assert back["status"] == "new" and back["job_id"] is None and back["auto_error"]
    assert [r["id"] for r in pending_uploads(env["intake"])] == [sub_id]    # one more automatic try
    env["intake"].mark(sub_id, auto_attempts=2)
    assert pending_uploads(env["intake"]) == []                         # then it waits for you


def test_worker_that_never_reports_back_is_shown_as_failed(env):
    env["states"]["0123456789ab"] = {"id": "0123456789ab", "filename": "x", "mode": "fast", "status": "running",
                                     "progress": 0.4, "stage": "Transcribing", "created": 1, "updated": time.time() - 7 * 3600}
    j = env["client"].get("/api/jobs/0123456789ab").json()
    assert j["status"] == "error" and "GPU worker" in j["error"]


def test_spawn_failure_is_reported(env, media):  # noqa: F811
    def boom(spec):
        raise RuntimeError("no credits")
    env["mgr"]._spawn = boom
    with open(media, "rb") as f:
        job_id = env["client"].post("/api/analyze", files={"file": ("clip.mp4", f, "video/mp4")}).json()["job_id"]
    j = env["client"].get(f"/api/jobs/{job_id}").json()
    assert j["status"] == "error" and "no credits" in j["error"]


def test_text_tester_and_second_check_use_the_worker(env, media):  # noqa: F811
    c = env["client"]
    r = c.post("/api/analyze-text", json={"text": "You are all wonderful people.", "mode": "fast"})
    assert r.status_code == 200 and env["texts"] == ["You are all wonderful people."]
    with open(media, "rb") as f:
        job_id = c.post("/api/analyze", files={"file": ("clip.mp4", f, "video/mp4")}).json()["job_id"]
    report = _work(env, env["spawned"][0])
    env["s"].enable_verify = None
    env["mgr"].submit_reverify(report)
    spec = env["spawned"][-1]
    assert spec["kind"] == "reverify" and spec["report"]["meta"]["job_id"] == job_id
    assert all(row["id"] != spec["job_id"] for row in c.get("/api/jobs").json()["jobs"])   # not a new row
