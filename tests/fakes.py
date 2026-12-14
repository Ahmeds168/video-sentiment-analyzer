"""Deterministic stand-ins for the ML models so the pipeline can be tested without downloads."""
from __future__ import annotations

from app.pipeline.speakers import Turn
from app.pipeline.transcribe import Segment, Word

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


def words_for(text, start, end):
    toks = text.split()
    step = (end - start) / max(1, len(toks))
    return [Word(start + i * step, start + (i + 1) * step, " " + t) for i, t in enumerate(toks)]


class FakeTranscriber:
    def __init__(self, texts=(HATEFUL, NEUTRAL)):
        self.texts = texts

    def transcribe(self, wav, translate=True, progress=None, language=None):
        self.language = language
        segs = [Segment(i, i * 4.0, i * 4.0 + 3.5, t, words=words_for(t, i * 4.0, i * 4.0 + 3.5))
                for i, t in enumerate(self.texts)]
        orig = [Segment(i, x.start, x.end, f"[ur] {x.text}") for i, x in enumerate(segs)]
        return {"language": "ur", "language_probability": 0.97, "translated": True,
                "segments": segs, "original_segments": orig}


class FakeDiarizer:
    """Alternates speakers per 4-second block (segment 0 -> A, 1 -> B, 2 -> A ...)."""
    def __init__(self, turns=None):
        self.turns = turns
        self.calls = []

    def diarize(self, audio, sr, segments, num_speakers=None):
        self.calls.append(num_speakers)
        if self.turns is not None:
            return self.turns
        return [Turn(i * 4.0, i * 4.0 + 4.0, "A" if i % 2 == 0 else "B") for i in range(len(segments))]

    def embed(self, clips, sr):
        """A 'voice' from how loud each clip is: the test recordings give each speaker their own volume."""
        import numpy as np
        out = []
        for c in clips:
            angle = 10.0 * float(np.sqrt(np.mean(np.square(c))))
            out.append([np.cos(angle), np.sin(angle)])
        return np.asarray(out)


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


class FakeVisualContent:
    """Frames every 2 s; `hot` maps category id -> list of (start, end) seconds where it scores high."""
    def __init__(self, settings=None, device=None, config=None, hot=None, score=0.95):
        self.cfg = config or {}
        self.hot = hot or {}
        self.score = score
        self.calls = 0

    def analyze(self, video_path, duration, low, progress=None):
        self.calls += 1
        ids = [c["id"] for c in self.cfg.get("categories", [])] or list(self.hot)
        frames, thumbs = [], {}
        t = 1.0
        while t < duration:
            scores = {cid: 0.02 for cid in ids}
            for cid, spans in self.hot.items():
                if any(a <= t <= b for a, b in spans):
                    scores[cid] = self.score
            frames.append({"t": t, "scores": scores})
            if max(scores.values()) >= low:
                thumbs[str(t)] = "data:image/jpeg;base64,AAAA"
            t += 2.0
        if progress:
            progress(1.0)
        return {"interval": 2.0, "model": "fake-clip", "frames": frames, "thumbs": thumbs}


class FakeR2:
    """In-memory stand-in for the boto3 S3 client pointed at Cloudflare R2."""

    class NoSuchKey(Exception):
        pass

    def __init__(self):
        self.objects: dict[str, dict] = {}

    def put_object(self, Bucket, Key, Body, ContentType=None, Metadata=None):
        self.objects[Key] = {"body": bytes(Body), "type": ContentType, "meta": Metadata or {}}

    def upload_file(self, Filename, Bucket, Key, ExtraArgs=None):
        with open(Filename, "rb") as f:
            self.objects[Key] = {"body": f.read(), "type": (ExtraArgs or {}).get("ContentType"), "meta": {}}

    def generate_presigned_url(self, op, Params, ExpiresIn=3600):
        return f"https://r2.example/{Params['Bucket']}/{Params['Key']}?sig=x&exp={ExpiresIn}"

    def get_object(self, Bucket, Key):
        import io
        if Key not in self.objects:
            raise FakeR2.NoSuchKey(Key)
        return {"Body": io.BytesIO(self.objects[Key]["body"])}

    def download_file(self, Bucket, Key, Filename):
        if Key not in self.objects:
            raise FakeR2.NoSuchKey(Key)
        with open(Filename, "wb") as f:
            f.write(self.objects[Key]["body"])

    def list_objects_v2(self, Bucket, Prefix="", ContinuationToken=None):
        return {"Contents": [{"Key": k} for k in sorted(self.objects) if k.startswith(Prefix)], "IsTruncated": False}

    def delete_objects(self, Bucket, Delete):
        for o in Delete["Objects"]:
            self.objects.pop(o["Key"], None)
