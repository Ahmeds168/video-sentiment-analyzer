import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, load_taxonomy
from app.main import create_app
from app.pipeline.analyzer import VideoAnalyzer
from tests.fakes import FakeAudio, FakeText, FakeDiarizer, FakeTranscriber, FakeVisual
from tests.test_pipeline import media  # noqa: F401  (fixture)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path / "data"))
    from app import config
    config.get_settings.cache_clear()
    factory = lambda: VideoAnalyzer(Settings(device="cpu"), load_taxonomy(), text=FakeText(), audio=FakeAudio(),
                                    visual=FakeVisual(), transcriber=FakeTranscriber(), diarizer=FakeDiarizer())
    return TestClient(create_app(factory))


def test_index_health_categories(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"
    assert len(client.get("/api/categories").json()["categories"]) >= 40


def test_rejects_bad_files(client):
    r = client.post("/api/analyze", files={"file": ("x.exe", b"abc")})
    assert r.status_code == 400


def test_upload_and_poll(client, media):  # noqa: F811
    with open(media, "rb") as f:
        r = client.post("/api/analyze", files={"file": ("clip.mp4", f, "video/mp4")}, data={"mode": "fast"})
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    for _ in range(100):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert j["status"] == "done", j
    assert j["result"]["overall"]["risk_score"] > 0
    assert client.get(f"/api/jobs/{job_id}/media").status_code == 200
    assert client.get("/api/jobs/nope").status_code == 404
    recent = client.get("/api/jobs").json()["jobs"]
    assert recent[0]["id"] == job_id and recent[0]["status"] == "done"
    assert recent[0]["filename"] == "clip.mp4" and recent[0]["risk_score"] is not None
    assert "result" not in recent[0]


def test_saved_reports_listed_after_restart(client, tmp_path):
    results = tmp_path / "data" / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "abcdef123456.json").write_text(
        '{"meta": {"filename": "old.mp4", "duration": 12}, "overall": {"risk_score": 40, "risk_level": "medium"}}')
    (results / "not-a-job.json").write_text("{}")
    jobs = client.get("/api/jobs").json()["jobs"]
    assert [j["id"] for j in jobs] == ["abcdef123456"]
    assert jobs[0]["filename"] == "old.mp4" and jobs[0]["risk_level"] == "medium"


def test_text_endpoint(client):
    r = client.post("/api/analyze-text", json={"text": "All muslims are terrorists and like rats."})
    assert r.status_code == 200 and r.json()["overall"]["flags"]
    # text analyses are kept like video jobs: listed, reopenable, no media
    meta = r.json()["meta"]
    assert meta["source"] == "text" and meta["filename"].startswith("Text: All muslims")
    recent = client.get("/api/jobs").json()["jobs"]
    assert recent[0]["id"] == meta["job_id"] and recent[0]["source"] == "text" and recent[0]["status"] == "done"
    again = client.get(f"/api/jobs/{meta['job_id']}").json()
    assert again["result"]["overall"]["risk_score"] == r.json()["overall"]["risk_score"]
    assert client.get(f"/api/jobs/{meta['job_id']}/media").status_code == 404


def test_saved_text_job_reloads_after_restart(client, tmp_path):
    r = client.post("/api/analyze-text", json={"text": "Today I want to talk about schools. " * 5})
    job_id = r.json()["meta"]["job_id"]
    client.app.state.jobs._jobs.clear()                    # simulate a server restart
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "done"
    assert client.get(f"/api/jobs/{job_id}/media").status_code == 404
    row = next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == job_id)
    assert row["source"] == "text" and row["filename"].endswith("…")


def test_password_protection(tmp_path, monkeypatch):
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("VSA_PASSWORD", "s3cret")
    from app import config
    config.get_settings.cache_clear()
    try:
        c = TestClient(create_app(lambda: None))
        assert c.get("/api/health").status_code == 200              # health stays open
        r = c.get("/")
        assert r.status_code == 401 and "Basic" in r.headers["www-authenticate"]
        assert c.get("/", auth=("x", "wrong")).status_code == 401
        assert c.get("/", auth=("anyone", "s3cret")).status_code == 200
        assert c.get("/api/categories", auth=("", "s3cret")).status_code == 200
    finally:
        monkeypatch.delenv("VSA_PASSWORD")
        config.get_settings.cache_clear()


def test_pdf_summary(client, media):  # noqa: F811
    with open(media, "rb") as f:
        job_id = client.post("/api/analyze", files={"file": ("clip.mp4", f, "video/mp4")}, data={"mode": "fast"}).json()["job_id"]
    for _ in range(100):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    r = client.post("/api/report/pdf", json={"report": j["result"], "title": "ABC News — Interview", "recipient": "Ali Khan"})
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert r.content[:5] == b"%PDF-" and len(r.content) > 3000
    assert 'filename="ABC News  Interview.pdf"' in r.headers["content-disposition"]
    assert client.post("/api/report/pdf", json={"report": {"x": 1}}).status_code == 400
    tx = client.post("/api/report/pdf", json={"report": j["result"], "title": "Interview", "transcript_only": True})
    assert tx.status_code == 200 and tx.content[:5] == b"%PDF-"
    assert len(tx.content) < len(r.content)                 # no score tables, flags or key moments
    an = client.post("/api/report/pdf", json={"report": j["result"], "title": "Interview", "analysis_only": True})
    assert an.status_code == 200 and an.content[:5] == b"%PDF-"
