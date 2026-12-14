"""Speaker diarization ("who spoke when").

Two backends:

* embedding (default, no account needed) - SpeechBrain ECAPA-TDNN speaker
  embeddings on 1.5 s sliding windows over the speech regions, clustered with
  agglomerative clustering (cosine distance). The number of speakers is found
  automatically unless you fix it.
* pyannote (more accurate, especially with overlapping speech) -
  pyannote/speaker-diarization-3.1. Needs `pip install pyannote.audio`, a
  Hugging Face token in VSA_HF_TOKEN and accepting the model's terms on
  huggingface.co.

VSA_DIARIZATION=auto picks pyannote when a token is set, otherwise embedding.
"""
from __future__ import annotations

import numpy as np

from .speakers import Turn, merge_rare_clusters, smooth_labels, windows_to_turns

WINDOW = 1.5
HOP = 0.75


def speech_regions(segments, gap: float = 0.3) -> list[tuple[float, float]]:
    regions: list[list[float]] = []
    for s in sorted(segments, key=lambda s: s.start):
        if regions and s.start - regions[-1][1] <= gap:
            regions[-1][1] = max(regions[-1][1], s.end)
        else:
            regions.append([s.start, s.end])
    return [(a, b) for a, b in regions]


def make_windows(regions, window: float = WINDOW, hop: float = HOP) -> list[tuple[float, float]]:
    wins = []
    for a, b in regions:
        if b - a <= window:
            wins.append((a, b))
            continue
        t = a
        while t + window < b:
            wins.append((t, t + window))
            t += hop
        wins.append((max(a, b - window), b))
    return wins


def cluster(embeddings: np.ndarray, num_speakers: int | None, max_speakers: int,
            threshold: float) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering

    n = len(embeddings)
    if n < 2:
        return np.zeros(n, dtype=int)
    X = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9)
    if num_speakers:
        k = max(1, min(num_speakers, n))
        model = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
        return model.fit_predict(X)
    model = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                    distance_threshold=threshold)
    labels = model.fit_predict(X)
    if len(set(labels)) > max_speakers:
        labels = AgglomerativeClustering(n_clusters=max_speakers, metric="cosine",
                                         linkage="average").fit_predict(X)
    return merge_rare_clusters(labels, X)


class Diarizer:
    def __init__(self, settings, device: str):
        self.s = settings
        self.device = device
        self._encoder = None
        self._pyannote = None

    @property
    def backend(self) -> str:
        b = self.s.diarization
        if b == "auto":
            return "pyannote" if self.s.hf_token else "embedding"
        return b

    def diarize(self, audio: np.ndarray, sr: int, segments, num_speakers: int | None = None) -> list[Turn]:
        num_speakers = num_speakers or self.s.num_speakers or None
        if self.backend == "pyannote":
            return self._pyannote_turns(audio, sr, num_speakers)
        return self._embedding_turns(audio, sr, segments, num_speakers)

    def embed(self, clips: list[np.ndarray], sr: int) -> np.ndarray:
        """ECAPA voice embeddings of audio clips (also used to match speakers across a long file's
        parts, whichever backend separated them)."""
        return self._encode(clips, sr)

    # ------------------------------------------------------------ embedding
    def _encode(self, clips: list[np.ndarray], sr: int) -> np.ndarray:
        import torch

        if self._encoder is None:
            try:
                from speechbrain.inference.speaker import EncoderClassifier
            except ImportError:  # speechbrain < 1.0
                from speechbrain.pretrained import EncoderClassifier
            self._encoder = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=str(self.s.models_dir / "spkrec-ecapa-voxceleb"),
                run_opts={"device": self.device})
        out = []
        for i in range(0, len(clips), 32):
            batch = clips[i:i + 32]
            L = max(len(c) for c in batch)
            wav = np.zeros((len(batch), L), dtype=np.float32)
            lens = np.zeros(len(batch), dtype=np.float32)
            for j, c in enumerate(batch):
                wav[j, :len(c)] = c
                lens[j] = len(c) / L
            with torch.no_grad():
                emb = self._encoder.encode_batch(torch.from_numpy(wav), torch.from_numpy(lens))
            out.append(emb.squeeze(1).cpu().numpy())
        return np.concatenate(out, axis=0)

    def _embedding_turns(self, audio, sr, segments, num_speakers) -> list[Turn]:
        windows = make_windows(speech_regions(segments))
        windows = [(a, b) for a, b in windows if b - a >= 0.4]
        if not windows:
            return []
        clips = [audio[int(a * sr):int(b * sr)] for a, b in windows]
        emb = self._encode(clips, sr)
        labels = cluster(emb, num_speakers, self.s.max_speakers, self.s.diarization_threshold)
        labels = smooth_labels([int(x) for x in labels], k=3)
        return windows_to_turns(windows, labels)

    # ------------------------------------------------------------- pyannote
    def _pyannote_turns(self, audio, sr, num_speakers) -> list[Turn]:
        import torch

        if self._pyannote is None:
            from pyannote.audio import Pipeline

            name = "pyannote/speaker-diarization-3.1"
            try:
                pipe = Pipeline.from_pretrained(name, token=self.s.hf_token)
            except TypeError:  # pyannote.audio < 4
                pipe = Pipeline.from_pretrained(name, use_auth_token=self.s.hf_token)
            if pipe is None:
                raise RuntimeError("Could not load pyannote. Accept the model terms at "
                                   "https://huggingface.co/pyannote/speaker-diarization-3.1 and check VSA_HF_TOKEN.")
            if self.device == "cuda":
                pipe.to(torch.device("cuda"))
            self._pyannote = pipe
        kwargs = {"num_speakers": num_speakers} if num_speakers else {"max_speakers": self.s.max_speakers}
        out = self._pyannote({"waveform": torch.from_numpy(audio).float()[None], "sample_rate": sr}, **kwargs)
        ann = getattr(out, "speaker_diarization", out)   # pyannote 4 wraps the annotation
        turns = [Turn(float(seg.start), float(seg.end), str(label))
                 for seg, _, label in ann.itertracks(yield_label=True)]
        return sorted(turns, key=lambda t: t.start)
