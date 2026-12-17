"""Customer share links.

A share is a read-only copy of one report (and optionally its video) placed in a
private Cloudflare R2 bucket. The `spectra-view` Cloudflare Worker (see /cloudflare)
serves it at  {VSA_SHARE_BASE_URL}/r/{token}  until it expires, so customers never
see or reach this app, and links keep working when Colab is off.

Bucket layout (all private):
    shares/{token}.json   share record: title, expiry, flags        (read by the Worker)
    reports/{token}.json  customer copy of the report, internals removed
    videos/{token}.mp4    browser-friendly copy of the video (H.264/AAC, faststart)
    views/{token}.json    written by the Worker: when the customer agreed to the terms, how often it was opened
"""
from __future__ import annotations

import json
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{32}")
MIN_MINUTES, MAX_MINUTES = 5, 366 * 24 * 60

# Only what the customer view needs. Raw model outputs, server paths and internal ids stay private.
META_KEEP = {"filename", "duration", "language", "language_probability", "language_source", "translated",
             "modalities", "speaker_profiles", "genre", "has_video"}     # no model list: customers see results, not the toolkit
SEGMENT_KEEP = {"id", "start", "end", "text", "original_text", "speaker", "sentiment", "valence",
                "emotions_text_top", "emotions", "categories", "attribution", "attribution_source",
                "face_ratio", "tone_mismatch"}


def customer_report(report: dict, title: str | None = None) -> dict:
    meta = {k: v for k, v in (report.get("meta") or {}).items() if k in META_KEEP}
    if title:
        meta["filename"] = title
    return {"meta": meta, "overall": report.get("overall") or {},
            "segments": [{k: v for k, v in s.items() if k in SEGMENT_KEEP} for s in report.get("segments") or []]}


# A "Transcript" order gets the searchable transcript and nothing else: no scores, emotions or flags
# leave this server, so they can't be read from the link or its JSON either.
TRANSCRIPT_META = {"filename", "duration", "language", "language_probability", "language_source", "translated", "has_video"}
TRANSCRIPT_SEGMENT = ("id", "start", "end", "text", "original_text", "speaker")


def analysis_report(report: dict, title: str | None = None) -> dict:
    """An "Analysis" order: scores, flags and the flagged moments (quoted with their timestamps), but not
    the full transcript. Segments keep only timing and scores for the sentiment timeline."""
    out = customer_report(report, title)
    out["meta"]["report_kind"] = "analysis"
    out["segments"] = [{k: s[k] for k in ("id", "start", "end", "speaker", "valence", "sentiment", "categories") if k in s}
                       | {"text": ""} for s in out["segments"]]
    return out


def transcript_report(report: dict, title: str | None = None) -> dict:
    meta = {k: v for k, v in (report.get("meta") or {}).items() if k in TRANSCRIPT_META}
    names = {sid: {"name": p["name"]} for sid, p in ((report.get("meta") or {}).get("speaker_profiles") or {}).items()
             if isinstance(p, dict) and p.get("name")}
    if names:
        meta["speaker_profiles"] = names
    if title:
        meta["filename"] = title
    meta["report_kind"] = "transcript"
    speakers = [{k: sp[k] for k in ("id", "speaking_time", "share", "segments") if k in sp}
                for sp in ((report.get("overall") or {}).get("speakers") or [])]
    return {"meta": meta,
            "overall": {"speakers": speakers, "categories": [], "flags": [], "emotions": {}},
            "segments": [{**{k: s[k] for k in TRANSCRIPT_SEGMENT if k in s}, "categories": {}}
                         for s in report.get("segments") or []]}


# Scale down to at most 1280 px wide, keeping both sides even: H.264 refuses odd sizes (e.g. 853x480).
SCALE = "scale='trunc(min(1280,iw)/2)*2':-2"


def _probe(path: Path) -> dict:
    """The first real video stream and the first audio stream. A cover picture (an MP3's album art,
    or the thumbnail that YouTube downloads embed) is a still image tagged attached_pic, not video."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=index,codec_type,codec_name:stream_disposition=attached_pic",
                          "-of", "json", str(path)], capture_output=True, text=True, timeout=120)
    streams = json.loads(out.stdout or "{}").get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not (s.get("disposition") or {}).get("attached_pic")), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {"video": video and video.get("codec_name"), "video_index": video and video.get("index"),
            "audio": audio and audio.get("codec_name")}


class ConversionError(RuntimeError):
    """The file couldn't be turned into something a browser can play. The message is for the user."""


def browser_copy(src: Path, dst: Path) -> str:
    """Write an MP4 every browser can play and seek in. Returns its content type
    (audio/mp4 when the file has sound but no picture, e.g. an MP3)."""
    info = _probe(src)
    base = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src)]
    if info["video"] is None and info["audio"] is None:
        raise ConversionError("The file has no sound or picture a browser can play. Share without the video.")
    if info["video"] is None:                     # audio only (a cover picture, if any, is left out)
        cmd = base + ["-map", "0:a:0", "-vn", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(dst)]
        ctype = "audio/mp4"
    else:
        v = ["-map", f"0:{info['video_index']}", "-map", "0:a:0?"]
        if info["video"] == "h264" and info["audio"] in (None, "aac") and src.suffix.lower() in (".mp4", ".m4v", ".mov"):
            cmd = base + v + ["-c", "copy", "-movflags", "+faststart", str(dst)]
        else:
            cmd = base + v + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                              "-vf", SCALE, "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(dst)]
        ctype = "video/mp4"
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=6 * 3600)
    if res.returncode != 0 or not dst.exists():
        detail = (res.stderr or "").strip().splitlines()
        raise ConversionError("Couldn't convert the file for the link"
                              + (f": {detail[-1][:200]}" if detail else "") + ". Try sharing without the video.")
    return ctype


class ShareStore:
    def __init__(self, settings, client=None):
        self.s = settings
        self._client = client
        self._lock = threading.Lock()
        self._pending: dict[str, dict] = {}     # token -> record while the upload runs (or failed)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vsa-share")

    # ------------------------------------------------------------------ setup
    def missing(self) -> list[str]:
        need = {"VSA_R2_ACCOUNT_ID": self.s.r2_account_id, "VSA_R2_ACCESS_KEY_ID": self.s.r2_access_key_id,
                "VSA_R2_SECRET_ACCESS_KEY": self.s.r2_secret_access_key, "VSA_SHARE_BASE_URL": self.s.share_base_url}
        return [] if self._client is not None and self.s.share_base_url else [k for k, v in need.items() if not v]

    @property
    def enabled(self) -> bool:
        return not self.missing()

    @property
    def client(self):
        if self._client is None:
            import boto3
            from botocore.config import Config
            self._client = boto3.client(
                "s3", endpoint_url=f"https://{self.s.r2_account_id}.r2.cloudflarestorage.com",
                aws_access_key_id=self.s.r2_access_key_id, aws_secret_access_key=self.s.r2_secret_access_key,
                region_name="auto",
                config=Config(signature_version="s3v4", retries={"max_attempts": 4},
                              # newer boto3 adds checksum headers by default; R2 docs advise this setting
                              request_checksum_calculation="when_required",
                              response_checksum_validation="when_required"))
        return self._client

    def url(self, token: str) -> str:
        return f"{self.s.share_base_url}/r/{token}"

    # ---------------------------------------------------------------- actions
    def create(self, report: dict, media_path: Path | None, minutes: int, include_video: bool,
               allow_download: bool, title: str | None, job_id: str | None,
               recipient: str | None = None, kind: str = "full") -> dict:
        kind = kind if kind in ("full", "transcript", "analysis") else "full"
        if not self.enabled:
            raise RuntimeError("Sharing is not set up: missing " + ", ".join(self.missing()))
        minutes = int(minutes)
        if not MIN_MINUTES <= minutes <= MAX_MINUTES:
            raise ValueError(f"Expiry must be between {MIN_MINUTES} minutes and {MAX_MINUTES // 1440} days")
        if include_video and not (media_path and Path(media_path).exists()):
            raise ValueError("The original video is no longer on this server, so it can't be shared. "
                             "Share without the video, or analyse it again.")
        token = secrets.token_urlsafe(24)       # 32 characters, 192 bits: not guessable
        now = int(time.time())
        title = (title or (report.get("meta") or {}).get("filename") or "Analysis report").strip()[:120]
        recipient = " ".join((recipient or "").split())[:80] or None
        transcript = kind == "transcript"
        record = {"token": token, "title": title, "recipient": recipient, "kind": kind,
                  "created_at": now, "expires_at": now + minutes * 60,
                  "has_video": bool(include_video), "allow_download": bool(allow_download), "job_id": job_id,
                  "risk_score": None if transcript else (report.get("overall") or {}).get("risk_score"),
                  "risk_level": None if transcript else (report.get("overall") or {}).get("risk_level")}
        body = (transcript_report(report, title) if transcript else
                analysis_report(report, title) if kind == "analysis" else customer_report(report, title))
        with self._lock:
            self._pending[token] = {**record, "status": "uploading", "stage": "Preparing"}
        self._pool.submit(self._upload, token, record, body, Path(media_path) if include_video else None)
        return self.public({**record, "status": "uploading", "stage": "Preparing"})

    def _upload(self, token: str, record: dict, body: dict, media: Path | None):
        def stage(text):
            with self._lock:
                if token in self._pending:
                    self._pending[token]["stage"] = text
        try:
            if media is not None:
                stage("Converting the media for browsers")
                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / "share.mp4"
                    # Work from a local copy: on Modal the original sits on a shared volume, and a file
                    # that ffmpeg holds open makes every volume.reload() fail ("open files preventing
                    # the operation"), which broke the dashboard while a link was being made.
                    local = Path(tmp) / f"source{media.suffix.lower()}"
                    shutil.copyfile(media, local)
                    ctype = browser_copy(local, out)
                    local.unlink(missing_ok=True)
                    stage(f"Uploading the {'audio' if ctype.startswith('audio') else 'video'} ({out.stat().st_size / 1048576:.0f} MB)")
                    self.client.upload_file(str(out), self.s.r2_bucket, f"videos/{token}.mp4",
                                            ExtraArgs={"ContentType": ctype})
            stage("Uploading the report")
            self._put(f"reports/{token}.json", body)
            # the share record goes last: the link only starts working once everything is in place
            self._put(f"shares/{token}.json", record, metadata={"expires_at": str(record["expires_at"])})
            with self._lock:
                self._pending.pop(token, None)
            print(f"[share {token[:6]}…] ready, expires {time.ctime(record['expires_at'])}", flush=True)
        except Exception as exc:
            traceback.print_exc()
            with self._lock:
                self._pending[token] = {**record, "status": "error", "stage": "Failed", "error": str(exc)}
            self._delete_objects(token)

    def _put(self, key: str, obj: dict, metadata: dict | None = None):
        extra = {"Metadata": metadata} if metadata else {}
        self.client.put_object(Bucket=self.s.r2_bucket, Key=key, Body=json.dumps(obj).encode(),
                               ContentType="application/json", **extra)

    def _get_record(self, token: str, prefix: str = "shares") -> dict | None:
        try:
            obj = self.client.get_object(Bucket=self.s.r2_bucket, Key=f"{prefix}/{token}.json")
            return json.loads(obj["Body"].read())
        except Exception as exc:
            if "NoSuchKey" in type(exc).__name__ or "NoSuchKey" in str(exc) or "404" in str(exc):
                return None
            raise

    def get(self, token: str) -> dict | None:
        if not TOKEN_RE.fullmatch(token or ""):
            return None
        with self._lock:
            pending = self._pending.get(token)
        if pending:
            return self.public(pending)
        rec = self._get_record(token)
        return self.public({**rec, "status": "ready", "_views": self._views(token)}) if rec else None

    def report(self, token: str) -> dict | None:
        """The copy of the report stored for this link (what the customer sees)."""
        return self._get_record(token, "reports") if TOKEN_RE.fullmatch(token or "") else None

    def video_url(self, token: str, seconds: int = 6 * 3600) -> str | None:
        """A short-lived private link to the link's copy of the video, for the dashboard's player."""
        rec = self._get_record(token) if TOKEN_RE.fullmatch(token or "") else None
        if not rec or not rec.get("has_video"):
            return None
        return self.client.generate_presigned_url(
            "get_object", Params={"Bucket": self.s.r2_bucket, "Key": f"videos/{token}.mp4"}, ExpiresIn=seconds)

    def _views(self, token: str) -> dict:
        try:
            return self._get_record(token, "views") or {}
        except Exception:
            return {}

    def list(self, job_id: str | None = None) -> list[dict]:
        out: dict[str, dict] = {}
        token = None
        while True:
            kw = {"Bucket": self.s.r2_bucket, "Prefix": "shares/"}
            if token:
                kw["ContinuationToken"] = token
            page = self.client.list_objects_v2(**kw)
            for item in page.get("Contents", []):
                t = item["Key"][len("shares/"):-len(".json")]
                if TOKEN_RE.fullmatch(t):
                    rec = self._get_record(t)
                    if rec:
                        out[t] = {**rec, "status": "ready", "_views": self._views(t)}
            if not page.get("IsTruncated"):
                break
            token = page.get("NextContinuationToken")
        with self._lock:
            out.update({t: dict(r) for t, r in self._pending.items()})
        rows = [self.public(r) for r in out.values() if job_id is None or r.get("job_id") == job_id]
        return sorted(rows, key=lambda r: -r["created_at"])

    def extend(self, token: str, minutes: int) -> dict:
        if not MIN_MINUTES <= int(minutes) <= MAX_MINUTES:
            raise ValueError(f"Expiry must be between {MIN_MINUTES} minutes and {MAX_MINUTES // 1440} days")
        rec = self._get_record(token) if TOKEN_RE.fullmatch(token or "") else None
        if rec is None:
            raise KeyError(token)
        rec["expires_at"] = int(time.time()) + int(minutes) * 60
        self._put(f"shares/{token}.json", rec, metadata={"expires_at": str(rec["expires_at"])})
        return self.public({**rec, "status": "ready"})

    def revoke(self, token: str) -> bool:
        if not TOKEN_RE.fullmatch(token or ""):
            return False
        with self._lock:
            self._pending.pop(token, None)
        self._delete_objects(token)
        return True

    def _delete_objects(self, token: str):
        try:
            self.client.delete_objects(Bucket=self.s.r2_bucket, Delete={"Objects": [
                {"Key": f"shares/{token}.json"}, {"Key": f"reports/{token}.json"}, {"Key": f"videos/{token}.mp4"},
                {"Key": f"views/{token}.json"}]})
        except Exception:
            traceback.print_exc()

    def public(self, rec: dict) -> dict:
        now = time.time()
        status = rec.get("status", "ready")
        if status == "ready" and rec["expires_at"] <= now:
            status = "expired"
        return {"token": rec["token"], "url": self.url(rec["token"]), "title": rec.get("title"),
                "recipient": rec.get("recipient"),
                "accepted_at": (rec.get("_views") or {}).get("accepted_at"),
                "views": (rec.get("_views") or {}).get("views", 0),
                "last_viewed_at": (rec.get("_views") or {}).get("last_viewed_at"),
                "created_at": rec["created_at"], "expires_at": rec["expires_at"], "status": status,
                "stage": rec.get("stage"), "error": rec.get("error"), "has_video": rec.get("has_video", False),
                "allow_download": rec.get("allow_download", False), "job_id": rec.get("job_id"),
                "kind": rec.get("kind", "full"),
                "risk_score": rec.get("risk_score"), "risk_level": rec.get("risk_level")}


def ffmpeg_available() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
