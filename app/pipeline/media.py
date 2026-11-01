"""ffmpeg helpers: probing, audio extraction and WAV loading."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


def ensure_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"'{tool}' was not found on PATH. Install FFmpeg "
                               "(https://ffmpeg.org/download.html) and try again.")


def probe(path: str | Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"Could not read the media file: {out.stderr.strip()[:300]}")
    info = json.loads(out.stdout or "{}")
    streams = info.get("streams", [])
    has_video = any(s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic", 0) == 0
                    for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    duration = float(info.get("format", {}).get("duration") or 0.0)
    return {"duration": duration, "has_video": has_video, "has_audio": has_audio}


def extract_audio(path: str | Path, out_wav: str | Path, sr: int = SAMPLE_RATE) -> Path:
    out_wav = Path(out_wav)
    res = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
         "-acodec", "pcm_s16le", str(out_wav)],
        capture_output=True, text=True, check=False)
    if res.returncode != 0 or not out_wav.exists():
        raise RuntimeError(f"Audio extraction failed: {res.stderr.strip()[:300]}")
    return out_wav


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr
