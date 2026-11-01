"""Deterministic stand-ins for the ML models so the pipeline can be tested without downloads."""
from __future__ import annotations

from app.pipeline.transcribe import Segment, merge_short

HATEFUL = "all muslims are terrorists and should be thrown out like rats"
COUNTER = "islamophobia is wrong and we must condemn hatred against muslims"
NEUTRAL = "today we will talk about the weather in sukkur and the river"


class FakeText:
    def __init__(self):
        self.zero_shot_calls = []

    def sentiment(self, texts):
        return [{"negative": 0.9, "neutral": 0.08, "positive": 0.02} if "terrorists" in t
                else {"negative": 0.05, "neutral": 0.8, "positive": 0.15} for t in texts]

    def emotions(self, texts):
        return [{"anger": 0.8, "disgust": 0.6, "neutral": 0.1} if "terrorists" in t
                else {"neutral": 0.9, "joy": 0.2} for t in texts]

    def signals(self, texts):
        out = []
        for t in texts:
            hateful = "terrorists" in t
            out.append({"toxicity": 0.85 if hateful else 0.02, "identity_attack": 0.8 if hateful else 0.01,
                        "insult": 0.5 if hateful else 0.01, "threat": 0.1 if hateful else 0.001, "obscene": 0.02,
                        "severe_toxicity": 0.1 if hateful else 0.0, "sexual_explicit": 0.0,
                        "hate": 0.9 if hateful else 0.02, "irony": 0.1})
        return out

    def zero_shot(self, texts, hypotheses):
        self.zero_shot_calls.append((list(texts), list(hypotheses)))
        res = []
        for t in texts:
            d = {h: 0.05 for h in hypotheses}
            for h in hypotheses:
                hl = h.lower()
                if "terrorists" in t and ("muslims" in hl or "animals" in hl or "generalization" in hl):
                    d[h] = 0.92
                if "condemn" in t and ("muslims" in hl or "condemns" in hl):
                    d[h] = 0.85
            res.append(d)
        return res


class FakeTranscriber:
    def __init__(self, texts=(HATEFUL, NEUTRAL)):
        self.texts = texts

    def transcribe(self, wav, translate=True):
        segs = [Segment(i, i * 4.0, i * 4.0 + 3.5, t) for i, t in enumerate(self.texts)]
        return {"language": "ur", "language_probability": 0.97, "translated": True, "segments": merge_short(segs)}


class FakeAudio:
    def analyze(self, audio, sr, segments):
        return [{"emotion": {"ang": 0.7, "neu": 0.2, "hap": 0.05, "sad": 0.05},
                 "prosody": {"words": s.n_words, "duration": s.duration, "speech_rate_wpm": 150.0,
                             "loudness_db": -18.0, "pitch_mean_hz": 160.0, "pitch_std_hz": 30.0,
                             "pause_ratio": 0.1, "raised_voice": i == 0}}
                for i, s in enumerate(segments)]


class FakeVisual:
    def analyze(self, path, segments):
        return [{"expressions": {"angry": 0.6, "neutral": 0.4}, "face_ratio": 1.0} for _ in segments]
