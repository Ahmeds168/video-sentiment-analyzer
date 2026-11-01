"""End-to-end orchestration: media -> transcript -> text/voice/face models -> report."""
from __future__ import annotations

import re
import tempfile
import time
from pathlib import Path
from typing import Callable

from . import fusion
from .media import SAMPLE_RATE, ensure_ffmpeg, extract_audio, load_wav, probe
from .speakers import attribute_speakers
from .transcribe import Segment, attach_original, merge_short

Progress = Callable[[float, str], None]

# Fast mode: only run the expensive fine-grained zero-shot checks on segments
# that a cheap screening signal finds suspicious.
SCREEN_SIGNALS = {"toxicity": 0.15, "hate": 0.2, "identity_attack": 0.08, "insult": 0.2, "threat": 0.08}


def resolve_device(pref: str) -> str:
    if pref in ("cpu", "cuda"):
        return pref
    try:
        import torch

        # Belt and braces if torch was imported before PYTORCH_JIT was set (see app/__init__.py)
        for switch in ("_jit_override_can_fuse_on_gpu", "_jit_set_texpr_fuser_enabled"):
            try:
                getattr(torch._C, switch)(False)
            except Exception:
                pass
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class VideoAnalyzer:
    def __init__(self, settings, taxonomy, text=None, audio=None, visual=None, transcriber=None,
                 diarizer=None):
        self.s = settings
        self.tax = taxonomy
        self.device = resolve_device(settings.device)
        self._text, self._audio, self._visual, self._transcriber = text, audio, visual, transcriber
        self._diarizer = diarizer

    # -------------------------------------------------------- lazy components
    @property
    def text(self):
        if self._text is None:
            from .text_models import TextAnalyzer
            self._text = TextAnalyzer(self.s, self.device)
        return self._text

    @property
    def audio(self):
        if self._audio is None:
            from .audio_models import AudioAnalyzer
            self._audio = AudioAnalyzer(self.s, self.device)
        return self._audio

    @property
    def visual(self):
        if self._visual is None:
            from .visual_models import VisualAnalyzer
            self._visual = VisualAnalyzer(self.s, self.device)
        return self._visual

    @property
    def transcriber(self):
        if self._transcriber is None:
            from .transcribe import Transcriber
            self._transcriber = Transcriber(self.s.whisper_model, self.device)
        return self._transcriber

    @property
    def diarizer(self):
        if self._diarizer is None:
            from .diarize import Diarizer
            self._diarizer = Diarizer(self.s, self.device)
        return self._diarizer

    # ------------------------------------------------------- speaker stage
    def _speaker_stage(self, tr: dict, audio_np, sr: int, num_speakers: int | None,
                       p: Progress) -> tuple[list[Segment], str | None]:
        raw = tr["segments"]
        backend = None
        segments = merge_short(raw)
        if self.s.diarization != "off" and audio_np is not None and raw:
            p(0.24, "Separating speakers")
            try:
                turns = self.diarizer.diarize(audio_np, sr, raw, num_speakers=num_speakers)
                if turns:
                    segments = attribute_speakers(raw, turns)
                    backend = self.s.diarization_backend_label()
            except Exception as exc:  # speaker separation is optional - never fail the whole job
                import traceback
                traceback.print_exc()
                backend = f"failed: {exc}"
        if tr.get("original_segments"):
            attach_original(segments, tr["original_segments"])
        return segments, backend

    # ------------------------------------------------------------ text stage
    def _screened(self, seg: Segment, sig: dict, sent: dict) -> bool:
        if any(sig.get(k, 0.0) >= t for k, t in SCREEN_SIGNALS.items()):
            return True
        if sent.get("negative", 0.0) >= 0.5:
            return True
        return any(c.mentions_target(seg.text) for c in self.tax.categories if c.pattern is not None)

    def analyze_text_segments(self, segments: list[Segment], mode: str,
                              progress: Progress | None = None) -> list[dict]:
        p = progress or (lambda *_: None)
        texts = [s.text for s in segments]
        p(0.0, "Scoring sentiment")
        sentiments = self.text.sentiment(texts)
        p(0.15, "Detecting 28 emotions")
        emotions = self.text.emotions(texts)
        p(0.3, "Running toxicity, hate-speech and sarcasm models")
        signals = self.text.signals(texts)

        cats = self.tax.categories
        always = fusion.all_hypotheses(cats, groups=["prosocial"])
        detailed = [h for h in fusion.all_hypotheses(cats) if h not in set(always)]
        p(0.45, f"Zero-shot classification across {len(cats)} categories")

        zs = [dict(r) for r in self.text.zero_shot(texts, always)]
        if mode == "fast":
            idx = [i for i, seg in enumerate(segments) if self._screened(seg, signals[i], sentiments[i])]
        else:
            idx = list(range(len(segments)))
        if idx and detailed:
            res = self.text.zero_shot([texts[i] for i in idx], detailed)
            for i, r in zip(idx, res):
                zs[i].update(r)
        picked = set(idx)
        p(1.0, "Text analysis done")
        return [{"sentiment": sentiments[i], "emotions": emotions[i], "signals": signals[i],
                 "zero_shot": zs[i], "zero_shot_skipped": i not in picked}
                for i in range(len(segments))]

    # ------------------------------------------------------------ full video
    def analyze(self, path: str | Path, mode: str | None = None, filename: str | None = None,
                progress: Progress | None = None, num_speakers: int | None = None) -> dict:
        mode = mode if mode in ("fast", "thorough") else self.s.mode
        p = progress or (lambda *_: None)
        t0 = time.time()
        ensure_ffmpeg()
        p(0.02, "Reading media")
        info = probe(path)
        if not info["has_audio"]:
            raise RuntimeError("This file has no audio track, so there is no speech to analyse.")

        with tempfile.TemporaryDirectory() as tmp:
            wav = extract_audio(path, Path(tmp) / "audio.wav")
            p(0.06, "Transcribing speech (Whisper)")
            tr = self.transcriber.transcribe(
                str(wav), translate=self.s.translate,
                progress=lambda f, stage: p(0.06 + 0.17 * f, f"{stage} · {round(f * 100)}%"))
            need_audio = bool(tr["segments"]) and (self.s.enable_audio or self.s.diarization != "off")
            audio_np, sr = load_wav(wav) if need_audio else (None, SAMPLE_RATE)
        segments, speaker_backend = self._speaker_stage(tr, audio_np, sr, num_speakers, p)

        meta = {
            "filename": filename or Path(path).name,
            "duration": round(info["duration"], 2),
            "language": tr["language"],
            "language_probability": tr["language_probability"],
            "translated": tr["translated"],
            "mode": mode,
            "device": self.device,
            "modalities": {"text": True,
                           "voice": bool(self.s.enable_audio),
                           "face": bool(self.s.enable_visual and info["has_video"])},
            "models": self.s.model_names(),
            "speaker_separation": speaker_backend or "off",
            "license_profile": self.s.license_profile,
            "credits": self.s.credits(),
        }
        if not segments:
            meta["processing_seconds"] = round(time.time() - t0, 1)
            return fusion.build_report(meta, [], self.tax.categories, self.tax.groups, self.tax.scoring)

        text_out = self.analyze_text_segments(
            segments, mode, progress=lambda f, st: p(0.30 + 0.40 * f, st))

        audio_out = [None] * len(segments)
        if self.s.enable_audio and audio_np is not None:
            p(0.72, "Analysing voice emotion and prosody")
            audio_out = self.audio.analyze(audio_np, sr, segments)

        face_out = [None] * len(segments)
        if meta["modalities"]["face"]:
            p(0.84, "Analysing facial expressions")
            face_out = self.visual.analyze(str(path), segments)

        p(0.95, "Fusing modalities and building report")
        records = [fusion.build_segment(seg.as_dict(), text_out[i], audio_out[i], face_out[i],
                                        self.tax.categories, self.tax.scoring)
                   for i, seg in enumerate(segments)]
        meta["processing_seconds"] = round(time.time() - t0, 1)
        report = fusion.build_report(meta, records, self.tax.categories, self.tax.groups, self.tax.scoring)
        p(1.0, "Done")
        return report

    # ------------------------------------------------------------- text only
    def analyze_text(self, text: str, mode: str = "thorough") -> dict:
        """Run the text models on raw text (handy for testing the taxonomy)."""
        sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", text) if x.strip()]
        segments, t = [], 0.0
        for i, sent in enumerate(sentences):
            dur = max(1.0, 0.4 * len(sent.split()))
            segments.append(Segment(i, t, t + dur, sent))
            t += dur
        meta = {"filename": None, "duration": round(t, 2), "language": "en", "translated": False,
                "mode": mode, "device": self.device, "source": "text",
                "modalities": {"text": True, "voice": False, "face": False},
                "models": self.s.model_names(), "license_profile": self.s.license_profile,
                "credits": self.s.credits()}
        if not segments:
            return fusion.build_report(meta, [], self.tax.categories, self.tax.groups, self.tax.scoring)
        text_out = self.analyze_text_segments(segments, mode)
        records = [fusion.build_segment(seg.as_dict(), text_out[i], None, None,
                                        self.tax.categories, self.tax.scoring)
                   for i, seg in enumerate(segments)]
        return fusion.build_report(meta, records, self.tax.categories, self.tax.groups, self.tax.scoring)
