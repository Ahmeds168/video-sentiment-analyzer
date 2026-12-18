"""Fetch a video or its audio from a link (YouTube, X, Facebook, ...) on the analysis server,
so nobody has to download it to a phone and upload it again.

Only links to known video sites are accepted: yt-dlp can fetch almost any URL, and the
dashboard should not become a way to make the server request internal addresses.
"""
from __future__ import annotations

import os
import re
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlparse

SITES = {
    "youtube.com", "youtu.be", "youtube-nocookie.com",
    "x.com", "twitter.com",
    "facebook.com", "fb.watch",
    "instagram.com", "tiktok.com",
    "dailymotion.com", "dai.ly", "vimeo.com",
    "soundcloud.com", "twitch.tv", "rumble.com",
}
# Sites that only ever have sound: a link there is analysed as audio without looking for a picture.
AUDIO_SITES = {"soundcloud.com"}
YOUTUBE = {"youtube.com", "youtu.be", "youtube-nocookie.com"}
# Pick a picture up to 720p (good enough for analysis and much smaller than 1080p/4K). There is
# deliberately no bare "b" at the end: when a site sends no picture at all, yt-dlp's "b" quietly
# falls back to the sound alone, which is how YouTube links ended up as audio-only reports.
VIDEO_FORMAT = "bv[height<=720]+ba/b[height<=720]/bv+ba/b[vcodec!=none]"
AUDIO_FORMAT = "bestaudio/best"
# With cookies, yt-dlp asks YouTube as a signed-in TV and web player. YouTube now streams the
# picture to the web player only through its own player (SABR), so those answers can carry the
# sound and no picture. These players usually still send the picture to a signed-in account.
YOUTUBE_CLIENTS = ["default", "tv_samsung", "web_safari"]
NO_VIDEO = "Requested format is not available"
TIME_RE = re.compile(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{2})$|^(\d{1,6})$")


class LinkError(ValueError):
    """A link or time range the user should fix (shown as-is in the dashboard)."""


def check_url(url: str) -> str:
    url = (url or "").strip()
    try:
        u = urlparse(url)
    except ValueError:
        raise LinkError("That doesn't look like a link")
    if u.scheme not in ("http", "https") or not u.hostname:
        raise LinkError("Paste a full link starting with https://")
    host = u.hostname.lower().rstrip(".")
    if not any(host == s or host.endswith("." + s) for s in SITES):
        raise LinkError("Links from YouTube, X, Facebook, Instagram, TikTok, Dailymotion, Vimeo, "
                        "SoundCloud, Twitch and Rumble are supported. For other sites, download the file and upload it.")
    return url


def parse_time(value) -> float | None:
    """'90', '1:30' or '1:02:03' -> seconds; empty -> None."""
    if value in (None, ""):
        return None
    m = TIME_RE.match(str(value).strip())
    if not m:
        raise LinkError(f"Times look like 1:30 or 1:02:03 (got '{value}')")
    if m.group(4) is not None:
        return float(m.group(4))
    h, mnt, s = int(m.group(1) or 0), int(m.group(2)), int(m.group(3))
    if mnt > 59 or s > 59:
        raise LinkError(f"'{value}' isn't a valid time")
    return float(h * 3600 + mnt * 60 + s)


def check_range(start, end) -> tuple[float | None, float | None]:
    a, b = parse_time(start), parse_time(end)
    if a is not None and b is not None and b <= a:
        raise LinkError("The end time must be after the start time")
    return a, b


def _fmt(sec: float | None) -> str:
    sec = int(sec or 0)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def _host_in(url: str, sites: set[str]) -> bool:
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    return any(host == s or host.endswith("." + s) for s in sites)


class _Log:
    """yt-dlp's warnings in the server log (Modal logs), so a missing picture can be traced."""
    def debug(self, msg):
        pass

    def info(self, msg):
        pass

    def warning(self, msg):
        print(f"[yt-dlp] {msg}", flush=True)

    def error(self, msg):
        print(f"[yt-dlp] {msg}", flush=True)


def label(title: str, start: float | None, end: float | None) -> str:
    if start is None and end is None:
        return title
    return f"{title} ({_fmt(start)}–{_fmt(end) if end is not None else 'end'})"


def read_cookies(raw: str) -> str:
    """The cookies secret is plain cookies.txt text, or "gz:" + base64 of the gzipped file (GitHub
    secrets are limited to 48 KB, which a full cookies file can exceed)."""
    raw = (raw or "").strip()
    if raw.startswith("gz:"):
        import base64, gzip
        try:
            return gzip.decompress(base64.b64decode(raw[3:])).decode("utf-8", "replace").strip()
        except Exception:
            print("WARNING: YTDLP_COOKIES starts with gz: but could not be decoded", flush=True)
            return ""
    return raw


def download(url: str, dest_dir: Path, *, start: float | None = None, end: float | None = None,
             audio_only: bool = False, max_mb: int = 2000, progress=None) -> tuple[Path, str]:
    """Download the link (or just start–end of it) into dest_dir. Returns (path, title).

    Unless audio_only, the picture is required. If the site sends none, the sound is downloaded
    instead and the title says "audio only", so a report never looks like a video and isn't one."""
    import yt_dlp
    from yt_dlp.utils import download_range_func

    url = check_url(url)
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = f"link-{uuid.uuid4().hex}"
    want_video = not audio_only and not _host_in(url, AUDIO_SITES)
    opts = {
        "outtmpl": str(dest_dir / f"{stem}.%(ext)s"),
        "noplaylist": True,
        "quiet": True, "noprogress": True,
        "logger": _Log(),
        "restrictfilenames": True,
        "max_filesize": max_mb * 1024 * 1024,
        "retries": 3, "fragment_retries": 3,
        "socket_timeout": 30,
        "format": VIDEO_FORMAT if want_video else AUDIO_FORMAT,
        "merge_output_format": "mp4",
    }
    if _host_in(url, YOUTUBE):
        opts["extractor_args"] = {"youtube": {"player_client": list(YOUTUBE_CLIENTS)}}
    if audio_only:
        opts["postprocessors"] = [{"key": "FFmpegExtractAudio", "preferredcodec": "m4a"}]
    if start is not None or end is not None:
        opts["download_ranges"] = download_range_func(None, [(start or 0, end if end is not None else float("inf"))])
        opts["force_keyframes_at_cuts"] = True

    cookie_file = None
    cookies = read_cookies(os.environ.get("VSA_YTDLP_COOKIES", ""))   # Netscape cookies.txt, if YouTube blocks the server
    if cookies:
        fd, cookie_file = tempfile.mkstemp(suffix=".txt")
        with os.fdopen(fd, "w") as f:
            f.write(cookies + "\n")
        opts["cookiefile"] = cookie_file

    if progress:
        def hook(d):
            if d.get("status") == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate")
                done = d.get("downloaded_bytes") or 0
                frac = done / total if total else 0
                progress(0.02 * frac, f"Downloading from the link · {int(frac * 100)}%" if total
                         else f"Downloading from the link · {done / 1048576:.0f} MB")
        opts["progress_hooks"] = [hook]

    def fetch(o):
        with yt_dlp.YoutubeDL(o) as ydl:
            return ydl.extract_info(url, download=True)

    sound_only = False
    try:
        try:
            info = fetch(opts)
        except yt_dlp.utils.DownloadError as exc:
            if not (want_video and NO_VIDEO in str(exc)):
                raise
            # The site sent sound and no picture: analyse the sound rather than fail the job.
            print(f"[yt-dlp] no video formats for {urlparse(url).hostname}; downloading the audio instead", flush=True)
            for f in dest_dir.glob(f"{stem}.*"):
                f.unlink(missing_ok=True)
            info = fetch({**opts, "format": AUDIO_FORMAT})
            sound_only = True
    except yt_dlp.utils.DownloadError as exc:
        msg = str(exc).replace("ERROR: ", "")
        if "Sign in to confirm" in msg or "not a bot" in msg:
            msg = ("YouTube asked the server to sign in. Add YouTube cookies (VSA_YTDLP_COOKIES, see README) "
                   "or download the video and upload it.")
        elif "File is larger than max-filesize" in msg or "max-filesize" in msg:
            msg = f"The video is larger than {max_mb} MB. Pick a start and end time, or choose audio only."
        raise LinkError(msg) from None
    finally:
        if cookie_file:
            Path(cookie_file).unlink(missing_ok=True)

    if info.get("_type") == "playlist" and info.get("entries"):
        info = next(e for e in info["entries"] if e)
    files = sorted(dest_dir.glob(f"{stem}.*"), key=lambda p: p.stat().st_size, reverse=True)
    files = [f for f in files if f.suffix not in (".part", ".ytdl", ".txt", ".json")]
    if not files:
        raise LinkError("Nothing was downloaded from that link")
    title = (info.get("title") or "Linked video").strip()[:150]
    if sound_only:
        title = f"{title} (audio only: the site didn't send the video)"
    return files[0], label(title, start, end)
