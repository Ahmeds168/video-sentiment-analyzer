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
                 diarizer=None, visual_content=None, verifier=None):
        self.s = settings
        self.tax = taxonomy
        self.device = resolve_device(settings.device)
        self._verifier = verifier
        if settings.enable_verify is None or (settings.enable_verify and verifier is None and self.device != "cuda"):
            # a 7B model in 4-bit needs a GPU; on CPU the second check is off
            settings.enable_verify = verifier is not None or self.device == "cuda"
        self._text, self._audio, self._visual, self._transcriber = text, audio, visual, transcriber
        self._diarizer = diarizer
        self._visual_content = visual_content
        self.visual_cfg = None
        if settings.enable_visual_content:
            from ..config import load_visual_config
            self.visual_cfg = load_visual_config(settings.visual_content_path)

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
    def visual_content(self):
        if self._visual_content is None:
            from .visual_content import VisualContentAnalyzer
            self._visual_content = VisualContentAnalyzer(self.s, self.device, self.visual_cfg)
        return self._visual_content

    @property
    def verifier(self):
        if self._verifier is None:
            from .verify import Verifier
            self._verifier = Verifier(self.s, self.device)
        return self._verifier

    def _second_check(self, segments: list, text_out: list[dict], records: list[dict], audio_out, face_out,
                      meta: dict, p: Progress) -> list[dict]:
        """Ask the language model about each flagged passage, then rebuild the records with its verdicts."""
        if not self.s.enable_verify or not records:
            return records
        from .verify import review_passages

        if self.device == "cuda":
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
        seg_dicts = [seg.as_dict() for seg in segments]
        from .verify import context_block
        reviews, n = review_passages(self.verifier, records, seg_dicts, self.tax.categories, self.tax.scoring,
                                     limit=self.s.verify_max, progress=p, context=context_block(meta))
        meta["second_check"] = {"model": self.verifier.model_name, "passages": n, "reviewed": len({id(r) for r in reviews.values()})}
        if not reviews:
            return records
        for i, review in reviews.items():
            text_out[i]["review"] = review
        return [fusion.build_segment(seg_dicts[i], text_out[i], audio_out[i], face_out[i],
                                     self.tax.categories, self.tax.scoring)
                for i in range(len(segments))]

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
        abuse_terms: list[list[dict]] = [[] for _ in segments]
        if self.s.enable_native_abuse:
            from .abuse import load_lexicon

            lexicon = load_lexicon(str(self.s.abuse_lexicon_path))
            for i, seg in enumerate(segments):
                # original-language words first: translation often softens or drops gaalis
                score, matches = lexicon.scan(seg.original_text, seg.text)
                signals[i]["abuse_native"] = score
                abuse_terms[i] = matches

        cats = self.tax.categories
        always = fusion.all_hypotheses(cats, groups=list(self.tax.scoring.non_flag_groups))
        detailed = [h for h in fusion.all_hypotheses(cats) if h not in set(always)]

        # Categories are judged on windows of neighbouring sentences (same speaker), so a
        # fragment like "It is still on its own." is never scored without its context.
        cw = self.tax.scoring.context_window
        windows = fusion.build_windows(segments, int(cw.get("min_words", 25)), int(cw.get("max_segments", 4)),
                                       float(cw.get("max_seconds", 40)))
        wtexts = [fusion.window_text(segments, w) for w in windows]
        p(0.45, f"Zero-shot classification: {len(cats)} categories over {len(windows)} context windows")

        wzs = [dict(r) for r in self.text.zero_shot(wtexts, always)]
        if mode == "fast":
            widx = [j for j, w in enumerate(windows)
                    if any(self._screened(segments[i], signals[i], sentiments[i]) for i in w)]
        else:
            widx = list(range(len(windows)))
        if widx and detailed:
            res = self.text.zero_shot([wtexts[j] for j in widx], detailed)
            for j, r in zip(widx, res):
                wzs[j].update(r)
        picked = set(widx)
        seg_window = {i: j for j, w in enumerate(windows) for i in w}
        p(1.0, "Text analysis done")
        return [{"sentiment": sentiments[i], "emotions": emotions[i], "signals": signals[i],
                 "zero_shot": wzs[seg_window[i]], "zero_shot_skipped": seg_window[i] not in picked,
                 "window": seg_window[i], "context": wtexts[seg_window[i]], "abuse_terms": abuse_terms[i]}
                for i in range(len(segments))]

    # ------------------------------------------------------------ full video
    def reverify(self, report: dict, progress: Progress | None = None) -> dict:
        """Run the second check again on a finished report, e.g. after the reviewer described the video
        and its speakers. No other model runs: first-stage scores come from the stored raw outputs."""
        if not self.s.enable_verify:
            raise RuntimeError("The second check is switched off on this server (SECOND_CHECK in Colab).")
        return self.review_report(report, progress)

    def review_report(self, report: dict, progress: Progress | None = None) -> dict:
        """The second check over a whole report (a re-check, or a long file put back together from
        its parts), then the report rebuilt with its verdicts."""
        p = progress or (lambda *_: None)
        from .verify import context_block, review_passages

        cats, sc = self.tax.categories, self.tax.scoring
        p(0.02, "Preparing the second check")
        first = fusion.rescore_report(report, {}, cats, self.tax.groups, sc, visual_cfg=self.visual_cfg,
                                      replace_reviews={})          # first-stage flags, without old verdicts
        segs = first.get("segments") or []
        seg_dicts = [{k: s[k] for k in ("text", "original_text", "speaker") if k in s} for s in segs]
        meta = dict(report.get("meta") or {})
        reviews, n = review_passages(self.verifier, segs, seg_dicts, cats, sc, limit=self.s.verify_max,
                                     progress=lambda f, st: p(0.05 + 0.9 * f, st), context=context_block(meta))
        by_id = {str(segs[i]["id"]): r for i, r in reviews.items()}
        out = fusion.rescore_report(report, {}, cats, self.tax.groups, sc, visual_cfg=self.visual_cfg,
                                    replace_reviews=by_id)
        out["meta"]["second_check"] = {"model": self.verifier.model_name, "passages": n,
                                       "reviewed": len({id(r) for r in reviews.values()}),
                                       "with_context": bool(context_block(meta))}
        p(1.0, "Done")
        return out

    def _speaker_signatures(self, audio_np, sr: int, segments: list[Segment]) -> dict:
        """Each speaker's voice as one ECAPA embedding, so a long file's parts can be matched up
        (app/pipeline/chunking.py). Empty if there are no speakers or the encoder isn't available."""
        from .chunking import speaker_clips, voice_signature

        embed = getattr(self.diarizer, "embed", None)
        segs = [seg.as_dict() for seg in segments]
        clips = speaker_clips(segs)
        if embed is None or audio_np is None or not clips:
            return {}
        out = {}
        try:
            for spk, spans in clips.items():
                audio = [audio_np[int(a * sr):int(b * sr)] for a, b in spans]
                audio = [c for c in audio if len(c) >= int(0.5 * sr)]
                if not audio:
                    continue
                seconds = sum(float(x["end"]) - float(x["start"]) for x in segs if x.get("speaker") == spk)
                out[spk] = {"embedding": voice_signature(embed(audio, sr)), "seconds": round(seconds, 1)}
        except Exception as exc:     # matching falls back to keeping this part's speakers apart
            print(f"Speaker signatures skipped: {exc}", flush=True)
            return {}
        return out

    def analyze(self, path: str | Path, mode: str | None = None, filename: str | None = None,
                progress: Progress | None = None, num_speakers: int | None = None,
                language: str | None = None, genre: str | None = None,
                second_check: bool = True, speaker_signatures: bool = False) -> dict:
        """second_check=False and speaker_signatures=True are for one part of a long file
        (app/chunked.py): the second check then runs once, on the merged report."""
        mode = mode if mode in ("fast", "thorough") else self.s.mode
        p = progress or (lambda *_: None)
        t0 = time.time()
        ensure_ffmpeg()
        p(0.02, "Reading media")
        info = probe(path)
        scan_frames = bool(self.s.enable_visual_content and info["has_video"])
        if not info["has_audio"] and not scan_frames:
            raise RuntimeError("This file has no audio track, so there is no speech to analyse.")

        if info["has_audio"]:
            with tempfile.TemporaryDirectory() as tmp:
                wav = extract_audio(path, Path(tmp) / "audio.wav")
                p(0.06, "Transcribing speech (Whisper)")
                lang = language or (None if self.s.language in ("", "auto") else self.s.language)
                if lang == "auto":
                    lang = None
                tr = self.transcriber.transcribe(
                    str(wav), translate=self.s.translate, language=lang,
                    progress=lambda f, stage: p(0.06 + 0.17 * f, f"{stage} · {round(f * 100)}%"))
                need_audio = bool(tr["segments"]) and (self.s.enable_audio or self.s.diarization != "off")
                audio_np, sr = load_wav(wav) if need_audio else (None, SAMPLE_RATE)
            segments, speaker_backend = self._speaker_stage(tr, audio_np, sr, num_speakers, p)
            signatures = self._speaker_signatures(audio_np, sr, segments) if speaker_signatures else {}
        else:   # silent video: only the frames can be checked
            tr = {"language": None, "language_probability": 0.0, "translated": False, "segments": []}
            audio_np, sr, segments, speaker_backend = None, SAMPLE_RATE, [], None
            signatures = {}

        meta = {
            "filename": filename or Path(path).name,
            "duration": round(info["duration"], 2),
            "language": tr["language"],
            "language_probability": tr["language_probability"],
            "language_source": tr.get("language_source", "detected"),
            "whisper_model": tr.get("whisper_model"),
            "translated": tr["translated"],
            "mode": mode,
            "device": self.device,
            "has_video": bool(info["has_video"]),
            "modalities": {"text": bool(info["has_audio"]),
                           "voice": bool(self.s.enable_audio and info["has_audio"]),
                           "face": bool(self.s.enable_visual and info["has_video"]),
                           "visual_content": scan_frames},
            "models": self.s.model_names(),
            "speaker_separation": speaker_backend or "off",
            **({"genre": genre} if genre and genre != "auto" else {}),
            "license_profile": self.s.license_profile,
            "credits": self.s.credits(),
        }
        if speaker_signatures:
            meta["speaker_signatures"] = signatures
        def scan(base: float, span: float):
            p(base, "Scanning frames for disturbing content")
            try:
                return self.visual_content.analyze(
                    str(path), info["duration"], self.tax.scoring.low,
                    progress=lambda f: p(base + span * f, f"Scanning frames for disturbing content · {round(f * 100)}%"))
            except Exception as exc:     # a broken OpenCV/vision install shouldn't cost the whole report
                print(f"Frame scan skipped: {exc}", flush=True)
                meta["modalities"]["visual_content"] = False
                meta.setdefault("skipped", []).append(f"On-screen content check: {exc}")
                return None

        if not segments:
            visual = scan(0.25, 0.7) if scan_frames else None
            meta["processing_seconds"] = round(time.time() - t0, 1)
            return fusion.build_report(meta, [], self.tax.categories, self.tax.groups, self.tax.scoring,
                                       visual=visual, visual_cfg=self.visual_cfg)

        text_out = self.analyze_text_segments(
            segments, mode, progress=lambda f, st: p(0.30 + 0.40 * f, st))

        audio_out = [None] * len(segments)
        if self.s.enable_audio and audio_np is not None:
            p(0.72, "Analysing voice emotion and prosody")
            audio_out = self.audio.analyze(audio_np, sr, segments)

        face_out = [None] * len(segments)
        if meta["modalities"]["face"]:
            p(0.84, "Analysing facial expressions")
            try:
                face_out = self.visual.analyze(str(path), segments)
            except Exception as exc:     # e.g. "module 'cv2' has no attribute 'CascadeClassifier'" on Colab
                print(f"Face analysis skipped: {exc}", flush=True)
                face_out = [None] * len(segments)
                meta["modalities"]["face"] = False
                meta.setdefault("skipped", []).append(f"Facial expressions: {exc}")

        visual = scan(0.86, 0.08) if scan_frames else None

        p(0.95, "Fusing modalities and building report")
        records = [fusion.build_segment(seg.as_dict(), text_out[i], audio_out[i], face_out[i],
                                        self.tax.categories, self.tax.scoring)
                   for i, seg in enumerate(segments)]
        if second_check:
            records = self._second_check(segments, text_out, records, audio_out, face_out, meta,
                                         lambda f, st: p(0.95 + 0.04 * f, st))
        meta["processing_seconds"] = round(time.time() - t0, 1)
        report = fusion.build_report(meta, records, self.tax.categories, self.tax.groups, self.tax.scoring,
                                     visual=visual, visual_cfg=self.visual_cfg)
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
        none = [None] * len(segments)
        records = self._second_check(segments, text_out, records, none, none, meta, lambda *_: None)
        return fusion.build_report(meta, records, self.tax.categories, self.tax.groups, self.tax.scoring)
