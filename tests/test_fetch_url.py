"""Analyse from a link (app/fetch_url.py, /api/analyze-url). yt-dlp is replaced by a fake: no network."""
import shutil
import time
import types

import pytest
from fastapi.testclient import TestClient

from app import fetch_url
from app.fetch_url import LinkError, check_range, check_url, label, parse_time
from app.main import create_app
from app.remote import RemoteJobManager
from app.remote_worker import run_job
from tests.test_pipeline import media  # noqa: F401  (fixture)
from tests.test_share import _factory


def test_only_video_sites_are_accepted():
    assert check_url(" https://www.youtube.com/watch?v=abc ") == "https://www.youtube.com/watch?v=abc"
    for ok in ["https://youtu.be/abc", "https://m.facebook.com/x/videos/1", "https://x.com/a/status/1",
               "https://www.tiktok.com/@a/video/1", "http://vimeo.com/1"]:
        check_url(ok)
    for bad in ["file:///etc/passwd", "http://localhost:8000/", "http://169.254.169.254/latest/meta-data",
                "https://evil-youtube.com/x", "https://youtube.com.evil.net/x", "ftp://youtube.com/x", "youtube.com/x", ""]:
        with pytest.raises(LinkError):
            check_url(bad)


def test_times():
    assert parse_time("90") == 90 and parse_time("1:30") == 90 and parse_time("1:02:03") == 3723
    assert parse_time("") is None and parse_time(None) is None
    for bad in ["1:75", "abc", "1:2", "-5"]:
        with pytest.raises(LinkError):
            parse_time(bad)
    assert check_range("1:00", "2:00") == (60, 120)
    with pytest.raises(LinkError):
        check_range("2:00", "1:00")
    assert label("Talk", 60, 150) == "Talk (1:00–2:30)" and label("Talk", None, None) == "Talk"
    assert label("Talk", 3600, None) == "Talk (1:00:00–end)"


class FakeYDL:
    """Stands in for yt_dlp.YoutubeDL: 'downloads' by copying the test clip."""
    calls = []
    source = None

    def __init__(self, opts):
        self.opts = opts
        FakeYDL.calls.append(opts)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def extract_info(self, url, download=True):
        for hook in self.opts.get("progress_hooks", []):
            hook({"status": "downloading", "downloaded_bytes": 50, "total_bytes": 100})
        out = self.opts["outtmpl"].replace("%(ext)s", "mp4")
        shutil.copy(FakeYDL.source, out)
        return {"title": "Famous podcast episode", "id": "abc"}


@pytest.fixture
def fake_ytdlp(monkeypatch, media):  # noqa: F811
    import yt_dlp
    FakeYDL.calls, FakeYDL.source = [], media
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    return FakeYDL


def test_download_options(tmp_path, fake_ytdlp, monkeypatch):
    monkeypatch.setenv("VSA_YTDLP_COOKIES", "# Netscape HTTP Cookie File")
    seen = []
    path, title = fetch_url.download("https://youtu.be/abc", tmp_path, start=60, end=150, audio_only=True,
                                     progress=lambda f, s: seen.append(s))
    opts = fake_ytdlp.calls[0]
    assert path.exists() and path.parent == tmp_path and title == "Famous podcast episode (1:00–2:30)"
    assert opts["format"] == "bestaudio/best" and opts["postprocessors"][0]["preferredcodec"] == "m4a"
    assert opts["noplaylist"] and opts["max_filesize"] > 0 and "download_ranges" in opts
    assert opts["cookiefile"] and not __import__("os").path.exists(opts["cookiefile"])   # cookies file removed after
    assert seen and "50%" in seen[0]
    fetch_url.download("https://youtu.be/abc", tmp_path)
    assert "height<=720" in fake_ytdlp.calls[1]["format"] and "download_ranges" not in fake_ytdlp.calls[1]


def test_video_is_required_unless_audio_only(tmp_path, fake_ytdlp):
    """A link imports with its picture: YouTube links ask the players that send video to a signed-in
    account, and the format never ends with a bare 'b' that quietly settles for the sound alone."""
    path, title = fetch_url.download("https://www.youtube.com/watch?v=abc", tmp_path)
    opts = fake_ytdlp.calls[0]
    assert opts["format"] == fetch_url.VIDEO_FORMAT and not opts.get("postprocessors")
    assert not opts["format"].endswith("/b") and "height<=720" in opts["format"]
    assert opts["extractor_args"]["youtube"]["player_client"][0] == "default"
    assert "web_safari" in opts["extractor_args"]["youtube"]["player_client"]
    assert title == "Famous podcast episode" and path.suffix == ".mp4"
    fetch_url.download("https://x.com/a/status/1", tmp_path)                  # other sites: no YouTube settings
    assert "extractor_args" not in fake_ytdlp.calls[1] and fake_ytdlp.calls[1]["format"] == fetch_url.VIDEO_FORMAT
    fetch_url.download("https://soundcloud.com/a/b", tmp_path)                # sound-only site
    assert fake_ytdlp.calls[2]["format"] == fetch_url.AUDIO_FORMAT


def test_video_format_never_picks_sound_alone():
    """The real yt-dlp selector on made-up format lists (no network)."""
    import yt_dlp
    ydl = yt_dlp.YoutubeDL({"quiet": True})
    sel = ydl.build_format_selector(fetch_url.VIDEO_FORMAT)
    audio = [{"format_id": "251", "ext": "webm", "vcodec": "none", "acodec": "opus", "abr": 160, "url": "x", "protocol": "https"}]
    dash = [{"format_id": f, "ext": "mp4", "vcodec": "avc1", "acodec": "none", "height": h, "url": "x", "protocol": "https"}
            for f, h in (("136", 720), ("137", 1080))]
    hls = [{"format_id": "hls-720", "ext": "mp4", "vcodec": "avc1", "acodec": "mp4a", "height": 720, "url": "x",
            "protocol": "m3u8_native"}]
    pick = lambda formats: [f["format_id"] for f in ydl._select_formats(formats, sel)]  # noqa: E731
    assert pick(audio) == []                       # YouTube sent no picture: fail, don't return the sound
    assert pick(audio + dash) == ["136+251"]       # 720p picture + sound, not 1080p
    assert pick(audio + hls) == ["hls-720"]        # a stream with picture and sound already together
    assert pick(audio + dash[1:]) == ["137+251"]   # only 1080p offered: still a video
    old = ydl.build_format_selector("bv*[height<=720]+ba/b[height<=720]/bv*+ba/b")
    assert [f["format_id"] for f in ydl._select_formats(audio, old)] == ["251"]   # the old selector's audio-only result


def test_no_picture_falls_back_to_sound_and_says_so(tmp_path, fake_ytdlp, monkeypatch, capsys):
    import yt_dlp

    class NoVideo(FakeYDL):
        def extract_info(self, url, download=True):
            if self.opts["format"] == fetch_url.VIDEO_FORMAT:
                raise yt_dlp.utils.DownloadError("ERROR: [youtube] abc: Requested format is not available. "
                                                 "Use --list-formats for a list of available formats")
            return super().extract_info(url, download)
    monkeypatch.setattr(yt_dlp, "YoutubeDL", NoVideo)
    path, title = fetch_url.download("https://youtu.be/abc", tmp_path, start=60, end=150)
    assert [c["format"] for c in NoVideo.calls] == [fetch_url.VIDEO_FORMAT, fetch_url.AUDIO_FORMAT]
    assert path.exists() and title == "Famous podcast episode (audio only: the site didn't send the video) (1:00–2:30)"
    assert "no video formats" in capsys.readouterr().out          # traceable in the Modal logs


def test_audio_only_box_still_downloads_only_the_sound(tmp_path, fake_ytdlp):
    _, title = fetch_url.download("https://youtu.be/abc", tmp_path, audio_only=True)
    assert len(fake_ytdlp.calls) == 1 and fake_ytdlp.calls[0]["format"] == fetch_url.AUDIO_FORMAT
    assert "audio only" not in title                               # they asked for it; no note needed


def test_blocked_by_youtube_gives_a_clear_message(tmp_path, monkeypatch):
    import yt_dlp

    class Blocked(FakeYDL):
        def extract_info(self, url, download=True):
            raise yt_dlp.utils.DownloadError("ERROR: [youtube] abc: Sign in to confirm you're not a bot")
    monkeypatch.setattr(yt_dlp, "YoutubeDL", Blocked)
    with pytest.raises(LinkError, match="cookies"):
        fetch_url.download("https://youtu.be/abc", tmp_path)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path / "data"))
    from app import config
    config.get_settings.cache_clear()
    s = config.get_settings()
    s.upload_dir.mkdir(parents=True, exist_ok=True)
    s.results_dir.mkdir(parents=True, exist_ok=True)
    yield s
    config.get_settings.cache_clear()


def test_link_on_colab_runs_the_whole_analysis(settings, fake_ytdlp):
    c = TestClient(create_app(analyzer_factory=_factory))
    r = c.post("/api/analyze-url", json={"url": "https://www.youtube.com/watch?v=abc", "mode": "fast",
                                         "start": "0:10", "end": "1:00", "language": "ur"})
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    for _ in range(200):
        j = c.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert j["status"] == "done", j.get("error")
    assert j["result"]["meta"]["filename"] == "Famous podcast episode (0:10–1:00)"
    assert j["result"]["meta"]["source_upload"]["link"]["start"] == 10
    assert c.get(f"/api/jobs/{job_id}/media").status_code == 200          # the video plays in the report


def test_bad_links_are_refused_before_any_work(settings):
    c = TestClient(create_app(analyzer_factory=_factory))
    for body, msg in [({"url": "http://localhost/x"}, "supported"), ({"url": "https://youtu.be/a", "start": "2:00", "end": "1:00"}, "after"),
                      ({"url": "https://youtu.be/a", "mode": "slow"}, "mode"), ({"url": "https://youtu.be/a", "start": "1:99"}, "valid")]:
        r = c.post("/api/analyze-url", json=body)
        assert r.status_code == 400 and msg in r.json()["detail"], r.text


def test_link_on_modal_is_downloaded_by_the_gpu_worker(settings, fake_ytdlp):
    states, spawned = {}, []
    mgr = RemoteJobManager(settings, states=states, spawn=spawned.append, call_text=None)
    c = TestClient(create_app(job_manager=lambda s: mgr))
    job_id = c.post("/api/analyze-url", json={"url": "https://x.com/a/status/1", "audio_only": True}).json()["job_id"]
    spec = spawned[0]
    assert spec["link"] == {"url": "https://x.com/a/status/1", "start": None, "end": None, "audio_only": True}
    assert "path" not in spec and c.get(f"/api/jobs/{job_id}").json()["filename"] == "Link from x.com"
    report = run_job(spec, analyzer=_factory(), settings=settings, states=states)
    assert report and report["meta"]["filename"] == "Famous podcast episode"
    j = c.get(f"/api/jobs/{job_id}").json()
    assert j["status"] == "done" and j["filename"] == "Famous podcast episode"


def test_dashboard_scripts_are_versioned(settings):
    """After an update, phones must load the new app.js, not a cached copy (old copy = dead buttons)."""
    import re
    r = TestClient(create_app(analyzer_factory=_factory)).get("/")
    assert r.headers["cache-control"] == "no-cache"
    for name in ("app.js", "report.js", "style.css"):
        assert re.search(rf'/static/{re.escape(name)}\?v=[0-9a-f]{{10}}"', r.text), name


def test_cookies_plain_or_gzipped():
    import base64, gzip
    from app.fetch_url import read_cookies
    text = "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tabc"
    assert read_cookies("  " + text + "\n") == text
    assert read_cookies("gz:" + base64.b64encode(gzip.compress(text.encode())).decode()) == text
    assert read_cookies("gz:not-valid") == "" and read_cookies("") == ""
