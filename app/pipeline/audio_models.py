"""Voice analysis: speech-emotion recognition (wav2vec2) + prosody features (librosa)."""
from __future__ import annotations

import numpy as np

MIN_SECONDS = 0.5
MAX_SER_SECONDS = 15.0


def prosody(y: np.ndarray, sr: int, n_words: int) -> dict:
    import librosa

    duration = len(y) / sr
    hop = 256
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    db = 20.0 * np.log10(rms + 1e-10)
    voiced = db > (db.max() - 35.0)          # frames within 35 dB of the peak = speech
    pause_ratio = float(1.0 - voiced.mean()) if voiced.size else 0.0
    loudness = float(db[voiced].mean()) if voiced.any() else float(db.mean())

    pitch_mean = pitch_std = None
    try:
        f0 = librosa.yin(y, fmin=65, fmax=450, sr=sr, frame_length=2048, hop_length=hop)
        n = min(len(f0), len(voiced))
        f0 = f0[:n][voiced[:n]]
        f0 = f0[(f0 > 66) & (f0 < 449)]
        if f0.size >= 5:
            pitch_mean = float(np.median(f0))
            pitch_std = float(np.std(f0))
    except Exception:  # very short / silent clip
        pass

    return {
        "words": int(n_words),
        "duration": round(duration, 2),
        "speech_rate_wpm": round(n_words / duration * 60.0, 1) if duration > 0 else None,
        "loudness_db": round(loudness, 2),
        "pitch_mean_hz": None if pitch_mean is None else round(pitch_mean, 1),
        "pitch_std_hz": None if pitch_std is None else round(pitch_std, 1),
        "pause_ratio": round(pause_ratio, 3),
    }


class AudioAnalyzer:
    def __init__(self, settings, device: str):
        self.s = settings
        self.device = device
        self._ser = None

    @property
    def ser(self):
        if self._ser is None:
            from transformers import pipeline

            self._ser = pipeline("audio-classification", model=self.s.speech_emotion_model,
                                 device=0 if self.device == "cuda" else -1)
        return self._ser

    def analyze(self, audio: np.ndarray, sr: int, segments) -> list[dict | None]:
        results: list[dict | None] = []
        for seg in segments:
            a, b = int(seg.start * sr), int(seg.end * sr)
            clip = audio[a:b]
            if len(clip) < MIN_SECONDS * sr:
                results.append(None)
                continue
            feats = prosody(clip, sr, seg.n_words)
            ser_clip = clip
            max_len = int(MAX_SER_SECONDS * sr)
            if len(ser_clip) > max_len:  # keep the centre of very long segments
                off = (len(ser_clip) - max_len) // 2
                ser_clip = ser_clip[off:off + max_len]
            emotion = None
            if self.s.enable_voice_emotion:
                emo = self.ser(np.ascontiguousarray(ser_clip, dtype=np.float32), top_k=None)
                emotion = {str(e["label"]).lower(): float(e["score"]) for e in emo}
            results.append({"emotion": emotion, "prosody": feats})
        mark_raised_voice(results)
        return results


def mark_raised_voice(results: list[dict | None], margin_db: float = 6.0) -> None:
    """Flag segments that are clearly louder than the speaker's own median."""
    levels = [r["prosody"]["loudness_db"] for r in results if r]
    if len(levels) < 3:
        for r in results:
            if r:
                r["prosody"]["raised_voice"] = False
        return
    median = float(np.median(levels))
    for r in results:
        if r:
            r["prosody"]["raised_voice"] = bool(r["prosody"]["loudness_db"] >= median + margin_db)
