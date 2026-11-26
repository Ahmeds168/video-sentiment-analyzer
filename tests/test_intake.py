import json
import time

import pytest
from fastapi.testclient import TestClient

from app.intake import CODE_RE, new_code
from app.main import create_app
from tests.fakes import FakeR2
from tests.test_pipeline import media  # noqa: F401  (fixture)
from tests.test_share import _factory


@pytest.fixture
def r2():
    return FakeR2()


@pytest.fixture
def client(tmp_path, monkeypatch, r2):
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("VSA_PORTAL_URL", "https://spectra-upload.vercel.app/")
    from app import config
    config.get_settings.cache_clear()
    yield TestClient(create_app(_factory, share_client=r2))
    config.get_settings.cache_clear()


def _arrive(r2, media, sub_id="0123456789abcdef01234567", **extra):  # noqa: F811
    """Put a finished upload in the bucket exactly as the Worker leaves it."""
    key = f"intake/files/{sub_id}/interview.mp4"
    r2.objects[key] = {"body": open(media, "rb").read(), "type": "video/mp4", "meta": {}}
    rec = {"id": sub_id, "code": "SPC-ABCDE-FGH23", "client": "ABC News", "key": key, "filename": "Interview 1.mp4",
           "size": len(r2.objects[key]["body"]), "ext": ".mp4", "language": "ur", "speakers": 2, "genre": "commentary", "notes": "Check 02:10",
           "contact": {"name": "Ali", "email": "ali@example.com", "organisation": "ABC"}, "status": "new",
           "uploaded_at": int(time.time()), **extra}
    r2.put_object(Bucket="", Key=f"intake/submissions/{sub_id}.json", Body=json.dumps(rec).encode())
    return sub_id


def test_codes_are_readable_and_unguessable():
    codes = {new_code() for _ in range(500)}
    assert len(codes) == 500 and all(CODE_RE.fullmatch(c) for c in codes)
    assert not any(ch in c[4:] for c in codes for ch in "IO01")


def test_create_list_and_revoke_codes(client, r2):
    assert client.get("/api/intake/config").json()["enabled"]
    r = client.post("/api/intake/codes", json={"client": "  ABC   News ", "days": 3, "max_files": 4, "max_mb": 1024})
    assert r.status_code == 200, r.text
    c = r.json()
    assert CODE_RE.fullmatch(c["code"]) and c["client"] == "ABC News" and c["status"] == "active"
    assert c["link"] == f"https://spectra-upload.vercel.app/?code={c['code']}"
    stored = json.loads(r2.objects[f"intake/codes/{c['code']}.json"]["body"])
    assert stored["max_files"] == 4 and stored["max_mb"] == 1024 and 2.9 * 86400 < stored["expires_at"] - time.time() <= 3 * 86400
    assert [x["code"] for x in client.get("/api/intake/codes").json()["codes"]] == [c["code"]]
    assert client.delete(f"/api/intake/codes/{c['code']}").status_code == 200
    assert client.get("/api/intake/codes").json()["codes"][0]["status"] == "revoked"
    assert client.delete("/api/intake/codes/SPC-ZZZZZ-ZZZZ2").status_code == 404
    assert client.post("/api/intake/codes", json={"client": "x", "days": 365}).status_code == 422
    assert client.post("/api/intake/codes", json={"client": ""}).status_code == 422


def test_inbox_analyse_and_delete(client, r2, media):  # noqa: F811
    sub = _arrive(r2, media)
    rows = client.get("/api/intake/submissions").json()["submissions"]
    assert len(rows) == 1 and rows[0]["client"] == "ABC News" and rows[0]["notes"] == "Check 02:10"
    assert "key" not in rows[0]                       # storage paths stay private

    job_id = client.post(f"/api/intake/submissions/{sub}/analyze", json={"mode": "fast"}).json()["job_id"]
    for _ in range(100):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert j["status"] == "done", j
    meta = j["result"]["meta"]
    assert meta["filename"] == "ABC News — Interview 1.mp4" and meta["source_upload"]["intake"] == sub
    assert meta["source_upload"]["email"] == "ali@example.com" and meta["source_upload"]["name"] == "Ali"
    job = client.app.state.jobs.get(job_id)
    assert job.language == "ur" and job.num_speakers == 2            # the customer's language and speakers are used
    assert job.genre == "commentary"                                 # and the type of video they chose
    assert client.get(f"/api/jobs/{job_id}/media").status_code == 200

    row = client.get("/api/intake/submissions").json()["submissions"][0]
    assert row["status"] == "analysing" and row["job_id"] == job_id and row["job_status"] == "done"

    assert client.delete(f"/api/intake/submissions/{sub}").status_code == 200
    assert not [k for k in r2.objects if sub in k]
    assert client.get("/api/intake/submissions").json()["submissions"] == []
    assert client.post(f"/api/intake/submissions/{sub}/analyze", json={}).status_code == 404


def test_missing_file_fails_cleanly(client, r2, media):  # noqa: F811
    sub = _arrive(r2, media)
    del r2.objects[f"intake/files/{sub}/interview.mp4"]
    job_id = client.post(f"/api/intake/submissions/{sub}/analyze", json={}).json()["job_id"]
    for _ in range(100):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert j["status"] == "error"


def test_bad_ids_and_disabled(client, tmp_path, monkeypatch):
    assert client.post("/api/intake/submissions/../../x/analyze", json={}).status_code == 404
    assert client.delete("/api/intake/submissions/nothex").status_code == 404
    for k in ("VSA_R2_ACCOUNT_ID", "VSA_R2_ACCESS_KEY_ID", "VSA_R2_SECRET_ACCESS_KEY"):
        monkeypatch.delenv(k, raising=False)
    from app import config
    config.get_settings.cache_clear()
    c = TestClient(create_app(_factory))
    assert not c.get("/api/intake/config").json()["enabled"]
    assert c.get("/api/intake/submissions").status_code == 503
