import json
import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, load_taxonomy
from app.main import create_app
from app.pipeline.analyzer import VideoAnalyzer
from app.share import customer_report
from tests.fakes import FakeAudio, FakeDiarizer, FakeR2, FakeText, FakeTranscriber, FakeVisual
from tests.test_pipeline import media  # noqa: F401  (fixture)


def _factory():
    return VideoAnalyzer(Settings(device="cpu"), load_taxonomy(), text=FakeText(), audio=FakeAudio(),
                         visual=FakeVisual(), transcriber=FakeTranscriber(), diarizer=FakeDiarizer())


@pytest.fixture
def r2():
    return FakeR2()


@pytest.fixture
def client(tmp_path, monkeypatch, r2):
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("VSA_SHARE_BASE_URL", "https://spectra-view.example.workers.dev/")
    from app import config
    config.get_settings.cache_clear()
    yield TestClient(create_app(_factory, share_client=r2))
    config.get_settings.cache_clear()


def _analyse(client, media):  # noqa: F811
    with open(media, "rb") as f:
        job_id = client.post("/api/analyze", files={"file": ("clip.mp4", f, "video/mp4")}, data={"mode": "fast"}).json()["job_id"]
    for _ in range(100):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            return job_id, j
        time.sleep(0.1)
    raise AssertionError("analysis did not finish")


def _wait(client, token):
    for _ in range(200):
        s = client.get(f"/api/shares/{token}").json()
        if s["status"] != "uploading":
            return s
        time.sleep(0.05)
    raise AssertionError("share upload did not finish")


def test_share_lifecycle(client, r2, media):  # noqa: F811
    job_id, job = _analyse(client, media)
    assert client.get("/api/shares/config").json()["enabled"]
    r = client.post("/api/shares", json={"job_id": job_id, "expires_in_minutes": 120, "title": "Client A — interview",
                                         "recipient": "  Ali   Khan "})
    assert r.status_code == 200, r.text
    token = r.json()["token"]
    assert len(token) == 32 and r.json()["url"] == f"https://spectra-view.example.workers.dev/r/{token}"
    s = _wait(client, token)
    assert s["status"] == "ready", s
    assert 7100 < s["expires_at"] - time.time() <= 7200

    # bucket holds the record, a customer copy of the report, and a browser-playable video
    rec = json.loads(r2.objects[f"shares/{token}.json"]["body"])
    assert rec["title"] == "Client A — interview" and rec["has_video"] and not rec["allow_download"]
    assert rec["recipient"] == "Ali Khan" and s["recipient"] == "Ali Khan"
    assert r2.objects[f"shares/{token}.json"]["meta"]["expires_at"] == str(rec["expires_at"])
    assert r2.objects[f"videos/{token}.mp4"]["type"] == "video/mp4"
    assert r2.objects[f"videos/{token}.mp4"]["body"][4:8] == b"ftyp"
    rep = json.loads(r2.objects[f"reports/{token}.json"]["body"])
    assert rep["meta"]["filename"] == "Client A — interview"
    assert "stored_path" not in rep["meta"] and "job_id" not in rep["meta"] and "device" not in rep["meta"]
    assert "zero_shot" not in rep["segments"][0] and "visual" not in rep
    assert rep["overall"]["risk_score"] == job["result"]["overall"]["risk_score"]

    listed = client.get(f"/api/shares?job_id={job_id}").json()["shares"]
    assert [x["token"] for x in listed] == [token]
    assert listed[0]["accepted_at"] is None and listed[0]["views"] == 0

    # the Worker logs agreement and views in views/{token}.json; Spectra shows them
    r2.put_object(Bucket="", Key=f"views/{token}.json",
                  Body=json.dumps({"accepted_at": 1793600000, "views": 3, "last_viewed_at": 1793603600}).encode())
    seen = client.get(f"/api/shares/{token}").json()
    assert seen["accepted_at"] == 1793600000 and seen["views"] == 3 and seen["last_viewed_at"] == 1793603600
    assert client.get("/api/shares?job_id=ffffffffffff").json()["shares"] == []

    ext = client.patch(f"/api/shares/{token}", json={"expires_in_minutes": 3 * 1440}).json()
    assert ext["expires_at"] - time.time() > 2.9 * 86400
    assert json.loads(r2.objects[f"shares/{token}.json"]["body"])["expires_at"] == ext["expires_at"]

    assert client.delete(f"/api/shares/{token}").status_code == 200
    assert not [k for k in r2.objects if token in k]
    assert client.get(f"/api/shares/{token}").status_code == 404


def test_share_report_without_video(client, r2, media):  # noqa: F811
    _, job = _analyse(client, media)
    report = job["result"]
    bad = client.post("/api/shares", json={"report": report, "include_video": True})
    assert bad.status_code == 400
    r = client.post("/api/shares", json={"report": report, "include_video": False, "allow_download": True})
    s = _wait(client, r.json()["token"])
    assert s["status"] == "ready" and not s["has_video"] and s["allow_download"]
    assert f"videos/{s['token']}.mp4" not in r2.objects


def test_share_validation(client):
    assert client.post("/api/shares", json={"job_id": "abcdef123456"}).status_code == 404
    assert client.post("/api/shares", json={"report": {"x": 1}, "include_video": False}).status_code == 400
    assert client.post("/api/shares", json={"job_id": "abcdef123456", "expires_in_minutes": 1}).status_code == 422
    assert client.get("/api/shares/not-a-token").status_code == 404
    assert client.delete("/api/shares/../../etc").status_code in (404, 405)


def test_sharing_off_without_config(tmp_path, monkeypatch):
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path / "data"))
    for k in ("VSA_SHARE_BASE_URL", "VSA_R2_ACCOUNT_ID", "VSA_R2_ACCESS_KEY_ID", "VSA_R2_SECRET_ACCESS_KEY"):
        monkeypatch.delenv(k, raising=False)
    from app import config
    config.get_settings.cache_clear()
    c = TestClient(create_app(_factory))
    cfg = c.get("/api/shares/config").json()
    assert not cfg["enabled"] and "VSA_R2_SECRET_ACCESS_KEY" in cfg["missing"]
    assert c.post("/api/shares", json={"job_id": "abcdef123456"}).status_code == 503
    config.get_settings.cache_clear()


def test_customer_report_strips_internals():
    rep = {"meta": {"filename": "a.mp4", "stored_path": "/content/x", "job_id": "abc", "credits": []},
           "overall": {"risk_score": 3}, "segments": [{"id": 0, "text": "hi", "zero_shot": {"x": 1}, "prosody": {}}],
           "visual": {"frames": []}}
    out = customer_report(rep, "Title")
    assert out == {"meta": {"filename": "Title"}, "overall": {"risk_score": 3},
                   "segments": [{"id": 0, "text": "hi"}]}


def test_worker_assets_up_to_date():
    import subprocess, sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "cloudflare" / "build.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_default_expiry_is_three_days():
    from app.main import ShareIn
    assert ShareIn(job_id="abcdef123456").expires_in_minutes == 3 * 24 * 60


def test_upload_site_uses_spectra_styles():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    assert (root / "portal" / "style.css").read_text() == (root / "app" / "static" / "style.css").read_text(), \
        "portal/style.css is out of date: copy app/static/style.css over it"


def test_transcript_only_share_has_no_scores(client, r2, media):  # noqa: F811
    job_id, job = _analyse(client, media)
    r = client.post("/api/shares", json={"job_id": job_id, "kind": "transcript", "include_video": False})
    assert r.status_code == 200, r.text
    s = _wait(client, r.json()["token"])
    assert s["status"] == "ready" and s["kind"] == "transcript" and s["risk_score"] is None
    rep = json.loads(r2.objects[f"reports/{s['token']}.json"]["body"])
    assert rep["meta"]["report_kind"] == "transcript"
    assert rep["overall"]["categories"] == [] and rep["overall"]["flags"] == [] and "risk_score" not in rep["overall"]
    allowed = {"id", "start", "end", "text", "original_text", "speaker", "categories"}
    assert all(set(seg) <= allowed and seg["categories"] == {} for seg in rep["segments"])
    assert [seg["text"] for seg in rep["segments"]] == [seg["text"] for seg in job["result"]["segments"]]
    assert "modalities" not in rep["meta"]
    assert client.post("/api/shares", json={"job_id": job_id, "kind": "scores"}).status_code == 422


def test_transcript_report_keeps_names_only():
    from app.share import transcript_report
    rep = {"meta": {"filename": "a.mp4", "speaker_profiles": {"S1": {"name": "Sahil", "role": "politician"}, "S2": {"role": "anchor"}}},
           "overall": {"risk_score": 80, "speakers": [{"id": "S1", "share": 1, "risk_score": 80, "speaking_time": 5, "segments": 1}]},
           "segments": [{"id": 0, "start": 0, "end": 2, "text": "hi", "speaker": "S1", "categories": {"threat": 0.9}, "valence": -1}]}
    out = transcript_report(rep, "T")
    assert out["meta"] == {"filename": "T", "speaker_profiles": {"S1": {"name": "Sahil"}}, "report_kind": "transcript"}
    assert out["overall"]["speakers"] == [{"id": "S1", "speaking_time": 5, "share": 1, "segments": 1}]
    assert out["segments"] == [{"id": 0, "start": 0, "end": 2, "text": "hi", "speaker": "S1", "categories": {}}]


def test_analysis_only_share_has_no_transcript(client, r2, media):  # noqa: F811
    job_id, job = _analyse(client, media)
    r = client.post("/api/shares", json={"job_id": job_id, "kind": "analysis", "include_video": False})
    assert r.status_code == 200, r.text
    s = _wait(client, r.json()["token"])
    assert s["status"] == "ready" and s["kind"] == "analysis"
    assert s["risk_score"] == job["result"]["overall"]["risk_score"]
    rep = json.loads(r2.objects[f"reports/{s['token']}.json"]["body"])
    assert rep["meta"]["report_kind"] == "analysis"
    assert rep["overall"]["risk_score"] == job["result"]["overall"]["risk_score"]
    assert all(seg["text"] == "" and "original_text" not in seg for seg in rep["segments"])
    assert len(rep["segments"]) == len(job["result"]["segments"])


def test_open_shared_report_and_video(client, r2, media):  # noqa: F811
    job_id, job = _analyse(client, media)
    t = client.post("/api/shares", json={"job_id": job_id, "include_video": True}).json()["token"]
    s = _wait(client, t)
    rep = client.get(f"/api/shares/{t}/report")
    assert rep.status_code == 200 and rep.json()["segments"][0]["text"] == job["result"]["segments"][0]["text"]
    m = client.get(f"/api/shares/{t}/media", follow_redirects=False)
    if s["has_video"]:
        assert m.status_code == 302 and f"videos/{t}.mp4" in m.headers["location"]
    else:
        assert m.status_code == 404
    t2 = client.post("/api/shares", json={"job_id": job_id, "include_video": False}).json()["token"]
    _wait(client, t2)
    assert client.get(f"/api/shares/{t2}/media", follow_redirects=False).status_code == 404
    assert client.get("/api/shares/" + "z" * 32 + "/report").status_code == 404
