"""Speech-to-text with faster-whisper (CTranslate2 build of OpenAI Whisper).

For non-English speech we run Whisper twice: once to transcribe the original
language (shown to the user) and once with task="translate" to get English
text, which the English-trained classifiers analyse far more accurately.
Word timestamps are kept so segments can be split at speaker changes.
"""
from __future__ import annotations

import os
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
             "ar": "Arabic", "fa": "Persian", "bn": "Bengali", "gu": "Gujarati", "mr": "Marathi", "ta": "Tamil",
             "te": "Telugu", "ne": "Nepali", "tr": "Turkish", "zh": "Chinese", "es": "Spanish", "fr": "French",
             "de": "German", "ru": "Russian", "ms": "Malay", "id": "Indonesian", "so": "Somali", "sw": "Swahili"}


def language_name(code: str | None) -> str:
    """'hi' -> 'Hindi'. Whisper reports ISO codes; people should see names."""
    if not code:
        return "unknown"
    return LANGUAGES.get(str(code).lower(), str(code))


def resolve_model_size(size: str, device: str) -> str:
    """'auto' = large-v3 on a GPU (far better Urdu/Hindi transcription and translation),
    small on CPU (large-v3 would be ~10x slower there)."""
    if size != "auto":
        return size
    return "large-v3" if device == "cuda" else "small"


# English words that Urdu speakers say all the time. Whisper hears them as Urdu-sounding nonsense
# (cybersecurity -> "فائبر فیکیورٹی", scope -> "فکوپ") unless the prompt shows it how they are written.
# Set VSA_TERM_PROMPT=off to disable, or to your own text to replace it.
TERM_PROMPT = ("ہاں تو بھائی، سائبر سیکیورٹی، اسکوپ، جاب، ایپ، ہیکنگ، ہیکر، کلائنٹ، اے آئی، ایل ایل ایم، "
               "سافٹ ویئر، ویب سائٹ، لنکڈ اِن، یوٹیوب، انٹرویو، فری لانسنگ، ڈیٹا، کمپنی، پروگرامنگ۔")
PROMPT_LANGUAGES = {"ur", "pa"}      # Urdu-script output only; Hindi would turn into Devanagari


def term_prompt(language: str | None) -> str | None:
    raw = os.environ.get("VSA_TERM_PROMPT", "").strip()
    if raw.lower() in ("off", "0", "false", "none") or language not in PROMPT_LANGUAGES:
        return None
    return raw or TERM_PROMPT


class Transcriber:
    def __init__(self, model_size: str = "auto", device: str = "cpu", beam_size: int = 5):
        self.requested = model_size
        self.model_size = resolve_model_size(model_size, device)
        self.device = device
        self.beam_size = beam_size
        self._model = None
        self._prompt = None

    def _detect_language(self, audio) -> str | None:
        """Cheap language check on the first 30 s, so the vocabulary prompt can be chosen before decoding."""
        try:
            lang, _prob, _all = self.model.detect_language(audio[: 30 * 16000])
            return lang
        except Exception as exc:  # older faster-whisper or odd audio: just skip the prompt
            print(f"Language pre-check skipped: {exc}", flush=True)
            return None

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
            audio, task=task, language=language, beam_size=self.beam_size, initial_prompt=self._prompt,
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

    # Whisper skips stretches it can't fit to the chosen language - typically Urdu sentences in a
    # mostly-English clip (or the reverse) - and short isolated names. After the main pass we look for
    # speech the voice detector heard but no transcribed word covers, and decode just those stretches
    # on their own, letting Whisper detect their language.
    GAP_MIN = 1.0          # seconds of uncovered speech worth a second look
    GAP_PAD = 0.25
    HALLUCINATIONS = {"thank you.", "thanks for watching!", "thank you for watching.", "you", ".", "bye.",
                      "subscribe to my channel.", "شکریہ", "شکریہ۔"}

    def _decode(self, chunk, task: str, language: str | None):
        segments, info = self.model.transcribe(
            chunk, task=task, language=language, beam_size=self.beam_size, initial_prompt=self._prompt,
            vad_filter=False, condition_on_previous_text=False, word_timestamps=True)
        out = []
        for s in segments:
            text = s.text.strip()
            if (not text or text.lower() in self.HALLUCINATIONS
                    or getattr(s, "no_speech_prob", 0) > 0.6 or getattr(s, "avg_logprob", 0) < -1.0):
                continue
            out.append((float(s.start), float(s.end), text, [Word(float(w.start), float(w.end), w.word) for w in (s.words or [])]))
        return out, info

    @staticmethod
    def uncovered(speech: list[tuple[float, float]], covered: list[tuple[float, float]],
                  min_len: float = 1.0, tol: float = 0.2) -> list[tuple[float, float]]:
        """Parts of the speech regions that no covered interval touches, at least min_len long."""
        cov = sorted((a - tol, b + tol) for a, b in covered)
        gaps = []
        for s, e in speech:
            cur = s
            for a, b in cov:
                if b <= cur or a >= e:
                    continue
                if a > cur:
                    gaps.append((cur, a))
                cur = max(cur, b)
                if cur >= e:
                    break
            if cur < e:
                gaps.append((cur, e))
        merged = []
        for a, b in gaps:
            if merged and a - merged[-1][1] < 0.5:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        return [(a, b) for a, b in merged if b - a >= min_len]

    def _fill_gaps(self, audio, analysis: list[Segment], original: list[Segment] | None,
                   language: str, translate: bool) -> int:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        sr = 16000
        speech = [(t["start"] / sr, t["end"] / sr) for t in get_speech_timestamps(audio, VadOptions())]
        covered = [(w.start, w.end) for s in analysis for w in s.words] or [(s.start, s.end) for s in analysis]
        gaps = self.uncovered(speech, covered, self.GAP_MIN)
        dur = len(audio) / sr
        added = 0
        for a, b in gaps:
            a, b = max(0.0, a - self.GAP_PAD), min(dur, b + self.GAP_PAD)
            chunk = audio[int(a * sr):int(b * sr)]
            heard, info = self._decode(chunk, "transcribe", None)
            if not heard:
                continue
            lang = info.language
            orig_text = " ".join(t for _, _, t, _ in heard)
            if translate and lang != "en":
                english, _ = self._decode(chunk, "translate", lang)
                if not english:
                    continue
            else:
                english = heard
            words = [Word(w.start + a, w.end + a, w.text) for _, _, _, ws in english for w in ws]
            seg = Segment(0, a + english[0][0], a + english[-1][1], " ".join(t for _, _, t, _ in english),
                          original_text=orig_text if english is not heard else None, words=words)
            analysis.append(seg)
            if original is not None:
                original.append(Segment(0, a + heard[0][0], a + heard[-1][1], orig_text))
            added += 1
            print(f"Gap fill {a:.1f}-{b:.1f}s ({lang}): {seg.text[:80]}", flush=True)
        if added:
            for lst in (analysis, original or []):
                lst.sort(key=lambda s: s.start)
                for i, s in enumerate(lst):
                    s.id = i
        return added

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
        self._prompt = term_prompt(language or self._detect_language(audio))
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
        try:
            filled = self._fill_gaps(audio, analysis, original if translated else None, language, translate)
        except Exception as exc:  # gap-filling is a bonus; never fail a job over it
            print(f"Gap fill skipped: {exc}", flush=True)
            filled = 0
        return {
            "language": language,
            "language_probability": round(float(info.language_probability), 3),
            "gaps_filled": filled,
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
