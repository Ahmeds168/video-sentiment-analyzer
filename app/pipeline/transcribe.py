"""Speech-to-text with faster-whisper (CTranslate2 build of OpenAI Whisper).

For non-English speech we run Whisper twice: once to transcribe the original
language (shown to the user) and once with task="translate" to get English
text, which the English-trained classifiers analyse far more accurately.
Word timestamps are kept so segments can be split at speaker changes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Word:
    start: float
    end: float
    text: str            # includes Whisper's leading space, e.g. " hello"


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    original_text: str | None = None
    words: list[Word] = field(default_factory=list)
    speaker: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def n_words(self) -> int:
        return len(self.text.split())

    def as_dict(self) -> dict:
        d = {"id": self.id, "start": self.start, "end": self.end, "text": self.text}
        if self.original_text:
            d["original_text"] = self.original_text
        if self.speaker:
            d["speaker"] = self.speaker
        return d


def merge_short(segments: list[Segment], min_dur: float = 1.2, min_words: int = 3,
                max_dur: float = 25.0) -> list[Segment]:
    """Glue tiny fragments ("Yes.", "Okay so") onto their neighbour so each
    segment carries enough context for the classifiers. Never merges across
    speakers."""
    merged: list[Segment] = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        seg = Segment(seg.id, seg.start, seg.end, text, seg.original_text, list(seg.words), seg.speaker)
        if merged:
            prev = merged[-1]
            tiny = seg.duration < min_dur or seg.n_words < min_words
            prev_tiny = prev.duration < min_dur or prev.n_words < min_words
            if ((tiny or prev_tiny) and prev.speaker == seg.speaker
                    and (seg.end - prev.start) <= max_dur):
                prev.end = seg.end
                prev.text = f"{prev.text} {seg.text}"
                prev.words.extend(seg.words)
                if prev.original_text or seg.original_text:
                    prev.original_text = f"{prev.original_text or ''} {seg.original_text or ''}".strip()
                continue
        merged.append(seg)
    for i, seg in enumerate(merged):
        seg.id = i
    return merged


def attach_original(analysis: list[Segment], original: list[Segment]) -> None:
    """Attach original-language text to each (translated) analysis segment by time overlap."""
    for seg in analysis:
        parts = [o.text.strip() for o in original
                 if min(seg.end, o.end) - max(seg.start, o.start) > 0.25 * max(o.duration, 0.01)]
        seg.original_text = " ".join(parts) or None


LANGUAGES = {"ur": "Urdu", "hi": "Hindi", "pa": "Punjabi", "sd": "Sindhi", "ps": "Pashto", "en": "English",
             "ar": "Arabic", "fa": "Persian", "bn": "Bengali"}


def resolve_model_size(size: str, device: str) -> str:
    """'auto' = large-v3 on a GPU (far better Urdu/Hindi transcription and translation),
    small on CPU (large-v3 would be ~10x slower there)."""
    if size != "auto":
        return size
    return "large-v3" if device == "cuda" else "small"


class Transcriber:
    def __init__(self, model_size: str = "auto", device: str = "cpu", beam_size: int = 5):
        self.requested = model_size
        self.model_size = resolve_model_size(model_size, device)
        self.device = device
        self.beam_size = beam_size
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            compute = "float16" if self.device == "cuda" else "int8"
            print(f"Loading Whisper '{self.model_size}' on {self.device.upper()} ({compute})", flush=True)
            self._model = WhisperModel(self.model_size, device=self.device, compute_type=compute)
        return self._model

    def _run(self, audio, task: str, language: str | None = None, progress=None):
        try:
            return self._run_once(audio, task, language, progress)
        except (RuntimeError, OSError) as exc:
            # faster-whisper's GPU build needs matching cuDNN/cuBLAS libraries; on hosts
            # where they don't match (common on Colab), fall back to CPU instead of failing.
            msg = str(exc).lower()
            if self.device != "cuda" or not any(k in msg for k in ("cudnn", "cublas", "cuda", "libcu")):
                raise
            print(f"Whisper GPU failed ({exc}); retrying on CPU - this is much slower", flush=True)
            self.device, self._model = "cpu", None
            self.model_size = resolve_model_size(self.requested, "cpu")
            return self._run_once(audio, task, language, progress)

    def _run_once(self, audio, task: str, language: str | None = None, progress=None):
        duration = max(1.0, len(audio) / 16000.0)
        started = time.time()
        segments, info = self.model.transcribe(
            audio, task=task, language=language, beam_size=self.beam_size,
            vad_filter=True, condition_on_previous_text=False, word_timestamps=True)
        segs = []
        for s in segments:   # the generator does the actual decoding
            words = [Word(float(w.start), float(w.end), w.word) for w in (s.words or [])]
            segs.append(Segment(len(segs), float(s.start), float(s.end), s.text.strip(), words=words))
            if progress:
                progress(min(1.0, float(s.end) / duration))
        took = time.time() - started
        print(f"Whisper {task}: {duration:.0f}s of audio in {took:.0f}s on {self.device.upper()} "
              f"({duration / max(took, 0.1):.1f}x real time)", flush=True)
        return [s for s in segs if s.text], info

    def transcribe(self, wav_path: str, translate: bool = True, progress=None, language: str | None = None) -> dict:
        """progress(fraction, stage) is called while decoding, if given.
        language: Whisper code ('ur', 'hi', ...) to skip auto-detection - Pakistani Urdu is often
        detected as Hindi and then written in Devanagari."""
        # Hand Whisper the decoded 16 kHz samples instead of a file path, so it never uses
        # its own PyAV-based decoder (whose API changed in PyAV 14 and breaks on Colab).
        from .media import SAMPLE_RATE, load_wav

        audio, sr = load_wav(wav_path)
        if sr != SAMPLE_RATE:
            raise RuntimeError(f"Expected {SAMPLE_RATE} Hz audio, got {sr} Hz")
        report = progress or (lambda f, stage: None)
        two_pass = translate   # we only know the language after the first pass; assume two passes
        first_share = 0.5 if two_pass else 1.0
        original, info = self._run(audio, "transcribe", language=language or None,
                                   progress=lambda f: report(f * first_share, "Transcribing speech (Whisper)"))
        chosen = language
        language = info.language
        translated = False
        analysis = original
        if translate and language != "en" and original:
            analysis, _ = self._run(audio, "translate", language=language,
                                    progress=lambda f: report(0.5 + 0.5 * f, f"Translating {language} speech to English"))
            translated = True
            if not analysis:  # translation failed -> fall back to original text
                analysis, translated = original, False
        return {
            "language": language,
            "language_probability": round(float(info.language_probability), 3),
            "language_source": "chosen" if chosen else "detected",
            "whisper_model": self.model_size,
            "translated": translated,
            "segments": analysis,        # raw Whisper segments (merged after diarization)
            "original_segments": original if translated else None,
        }


def finalize_segments(result: dict) -> list[Segment]:
    """Merge tiny fragments and attach original-language text."""
    segs = merge_short(result["segments"])
    if result.get("original_segments"):
        attach_original(segs, result["original_segments"])
    return segs
