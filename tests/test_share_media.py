"""The browser copy made for a share link, for the kinds of file customers actually send.

Needs only ffmpeg/ffprobe (no FastAPI or models), so these run anywhere ffmpeg does.
"""
import json
import subprocess
from pathlib import Path

import pytest

from app.share import ConversionError, _probe, browser_copy, ffmpeg_available

pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason="needs ffmpeg and ffprobe")


def _ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


def _streams(path: Path) -> list[str]:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    return [s["codec_type"] for s in json.loads(out.stdout)["streams"]]


@pytest.fixture
def plain_mp3(tmp_path) -> Path:
    p = tmp_path / "plain.mp3"
    _ff("-f", "lavfi", "-i", "sine=f=440:d=2", "-c:a", "libmp3lame", str(p))
    return p


@pytest.fixture
def mp3_with_cover(tmp_path, plain_mp3) -> Path:
    """An MP3 with album art, like a YouTube download with its thumbnail embedded."""
    cover = tmp_path / "cover.jpg"
    _ff("-f", "lavfi", "-i", "color=red:s=853x480:d=1", "-frames:v", "1", str(cover))
    p = tmp_path / "with cover [oi0Amdct8Ek].mp3"
    _ff("-i", str(plain_mp3), "-i", str(cover), "-map", "0", "-map", "1", "-c", "copy",
        "-id3v2_version", "3", "-disposition:v", "attached_pic", str(p))
    return p


def test_cover_picture_is_not_video(mp3_with_cover):
    info = _probe(mp3_with_cover)
    assert info["video"] is None and info["audio"] == "mp3"


def test_plain_mp3_becomes_audio_only(plain_mp3, tmp_path):
    out = tmp_path / "share.mp4"
    assert browser_copy(plain_mp3, out) == "audio/mp4"
    assert _streams(out) == ["audio"]


def test_mp3_with_cover_becomes_audio_only(mp3_with_cover, tmp_path):
    # This used to map the cover as video and make ffmpeg exit with status 234.
    out = tmp_path / "share.mp4"
    assert browser_copy(mp3_with_cover, out) == "audio/mp4"
    assert _streams(out) == ["audio"]
    assert out.read_bytes()[4:8] == b"ftyp"


def test_odd_width_video_is_converted(tmp_path):
    # libx264 refuses odd sizes; the scale filter keeps both sides even.
    src = tmp_path / "odd.avi"
    _ff("-f", "lavfi", "-i", "testsrc=s=853x480:d=1", "-f", "lavfi", "-i", "sine=d=1", "-shortest",
        "-c:v", "mpeg4", "-c:a", "mp3", str(src))
    out = tmp_path / "share.mp4"
    assert browser_copy(src, out) == "video/mp4"
    assert sorted(_streams(out)) == ["audio", "video"]


def test_file_without_sound_or_picture_gives_a_clear_error(tmp_path):
    src = tmp_path / "notes.txt"
    src.write_text("not media")
    with pytest.raises(ConversionError, match="no sound or picture"):
        browser_copy(src, tmp_path / "share.mp4")
