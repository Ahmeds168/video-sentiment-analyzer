"""Runtime settings (environment variables) and category taxonomy loading."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from .pipeline.fusion import Category, ScoringSettings

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.getenv(f"VSA_{name}", default)


def _flag(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    # --- general -----------------------------------------------------------
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))          # auto | cpu | cuda
    mode: str = field(default_factory=lambda: _env("MODE", "thorough"))          # thorough | fast
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT / "data"))))
    categories_path: Path = field(default_factory=lambda: Path(_env("CATEGORIES", str(ROOT / "config" / "categories.yaml"))))
    max_upload_mb: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "500")))
    password: str | None = field(default_factory=lambda: os.getenv("VSA_PASSWORD") or None)   # protects the whole app
    enable_audio: bool = field(default_factory=lambda: _flag("ENABLE_AUDIO", True))
    enable_visual: bool = field(default_factory=lambda: _flag("ENABLE_VISUAL", True))
    translate: bool = field(default_factory=lambda: _flag("TRANSLATE", True))
    batch_size: int = field(default_factory=lambda: int(_env("BATCH_SIZE", "16")))
    frames_per_segment: int = field(default_factory=lambda: int(_env("FRAMES_PER_SEGMENT", "3")))

    # --- speaker separation -------------------------------------------------
    diarization: str = field(default_factory=lambda: _env("DIARIZATION", "auto"))   # auto | embedding | pyannote | off
    hf_token: str | None = field(default_factory=lambda: os.getenv("VSA_HF_TOKEN") or os.getenv("HF_TOKEN") or None)
    num_speakers: int = field(default_factory=lambda: int(_env("NUM_SPEAKERS", "0")))   # 0 = detect automatically
    max_speakers: int = field(default_factory=lambda: int(_env("MAX_SPEAKERS", "8")))
    diarization_threshold: float = field(default_factory=lambda: float(_env("DIARIZATION_THRESHOLD", "0.65")))

    # --- models ------------------------------------------------------------
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "small"))
    sentiment_model: str = field(default_factory=lambda: _env("SENTIMENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest"))
    emotion_model: str = field(default_factory=lambda: _env("EMOTION_MODEL", "SamLowe/roberta-base-go_emotions"))
    irony_model: str = field(default_factory=lambda: _env("IRONY_MODEL", "cardiffnlp/twitter-roberta-base-irony"))
    hate_model: str = field(default_factory=lambda: _env("HATE_MODEL", "facebook/roberta-hate-speech-dynabench-r4-target"))
    detoxify_variant: str = field(default_factory=lambda: _env("DETOXIFY", "unbiased"))
    zero_shot_model: str = field(default_factory=lambda: _env("ZERO_SHOT_MODEL", "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"))
    speech_emotion_model: str = field(default_factory=lambda: _env("SER_MODEL", "superb/wav2vec2-base-superb-er"))
    face_model: str = field(default_factory=lambda: _env("FACE_MODEL", "trpakov/vit-face-expression"))

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"

    def model_names(self) -> dict[str, str]:
        return {
            "transcription": f"faster-whisper/{self.whisper_model}",
            "sentiment": self.sentiment_model,
            "emotion_text": self.emotion_model,
            "irony": self.irony_model,
            "hate_speech": self.hate_model,
            "toxicity": f"detoxify/{self.detoxify_variant}",
            "zero_shot": self.zero_shot_model,
            "emotion_voice": self.speech_emotion_model,
            "emotion_face": self.face_model,
            "speakers": self.diarization_backend_label(),
        }

    def diarization_backend_label(self) -> str:
        backend = self.diarization
        if backend == "auto":
            backend = "pyannote" if self.hf_token else "embedding"
        return {"pyannote": "pyannote/speaker-diarization-3.1",
                "embedding": "speechbrain/spkrec-ecapa-voxceleb + agglomerative clustering",
                "off": "off"}.get(backend, backend)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.upload_dir.mkdir(parents=True, exist_ok=True)
    s.results_dir.mkdir(parents=True, exist_ok=True)
    return s


@dataclass
class Taxonomy:
    categories: list[Category]
    groups: dict[str, str]
    scoring: ScoringSettings

    def public(self) -> dict:
        return {
            "groups": self.groups,
            "categories": [{"id": c.id, "label": c.label, "group": c.group, "source": c.source,
                            "hypotheses": c.hypotheses, "signal": c.signal} for c in self.categories],
            "thresholds": {"low": self.scoring.low, "medium": self.scoring.medium, "high": self.scoring.high},
        }


def load_taxonomy(path: Path | str | None = None) -> Taxonomy:
    path = Path(path or get_settings().categories_path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    group_defaults = raw.get("group_defaults", {}) or {}
    cats = [Category.from_dict(c, group_defaults) for c in raw.get("categories", [])]
    ids = [c.id for c in cats]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate category ids in {path}: {sorted(dupes)}")
    return Taxonomy(categories=cats, groups=raw.get("groups", {}) or {},
                    scoring=ScoringSettings.from_dict(raw.get("settings")))
