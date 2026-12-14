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


def _opt_flag(name: str) -> bool | None:
    """Explicit VSA_<name> wins; None means 'decide from the licence profile'."""
    raw = os.getenv(f"VSA_{name}")
    return None if raw is None else raw.strip().lower() in ("1", "true", "yes", "on")


# Licence notes as published on each model card (checked Nov 2026 - re-check before launch).
# "commercial": True = licence clearly allows paid use; False = unclear / research-only data.
MODEL_LICENSES = {
    "faster-whisper": {"license": "MIT", "commercial": True, "url": "https://github.com/SYSTRAN/faster-whisper"},
    "cardiffnlp/twitter-roberta-base-sentiment-latest": {
        "license": "CC BY 4.0", "commercial": True,
        "url": "https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest",
        "attribution": "Sentiment model by Cardiff NLP (Loureiro et al., 2022), licensed CC BY 4.0"},
    "SamLowe/roberta-base-go_emotions": {"license": "MIT", "commercial": True,
                                         "url": "https://huggingface.co/SamLowe/roberta-base-go_emotions"},
    "detoxify": {"license": "Apache-2.0", "commercial": True, "url": "https://github.com/unitaryai/detoxify"},
    "MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c": {
        "license": "MIT (commercially-friendly training data)", "commercial": True,
        "url": "https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c"},
    "MoritzLaurer/deberta-v3-base-zeroshot-v2.0": {
        "license": "MIT, but partly trained on non-commercial data", "commercial": False,
        "url": "https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0"},
    "facebook/roberta-hate-speech-dynabench-r4-target": {
        "license": "not stated", "commercial": False,
        "url": "https://huggingface.co/facebook/roberta-hate-speech-dynabench-r4-target"},
    "cardiffnlp/twitter-roberta-base-irony": {"license": "not stated", "commercial": False,
                                              "url": "https://huggingface.co/cardiffnlp/twitter-roberta-base-irony"},
    "superb/wav2vec2-base-superb-er": {"license": "trained on IEMOCAP (research licence)", "commercial": False,
                                       "url": "https://huggingface.co/superb/wav2vec2-base-superb-er"},
    "trpakov/vit-face-expression": {"license": "Apache-2.0, trained on FER2013 (licence unclear)",
                                    "commercial": False, "url": "https://huggingface.co/trpakov/vit-face-expression"},
    "speechbrain/spkrec-ecapa-voxceleb": {"license": "Apache-2.0", "commercial": True,
                                          "url": "https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb"},
    "Spectra abuse word list (Urdu/Punjabi/Hindi)": {"license": "own word list (config/abuse_lexicon.yaml)",
                                                      "commercial": True, "url": ""},
    "openai/clip-vit-base-patch32": {"license": "MIT (model card describes research use; review before launch)",
                                     "commercial": True, "url": "https://huggingface.co/openai/clip-vit-base-patch32"},
    "google/shieldgemma-2-4b-it": {"license": "Gemma Terms of Use (commercial use allowed; Gemma Prohibited Use Policy "
                                   "applies; accept the terms on Hugging Face)", "commercial": True,
                                   "url": "https://huggingface.co/google/shieldgemma-2-4b-it"},
    "Falconsai/nsfw_image_detection": {"license": "Apache-2.0", "commercial": True,
                                       "url": "https://huggingface.co/Falconsai/nsfw_image_detection"},
    "Qwen/Qwen2.5-7B-Instruct": {"license": "Apache-2.0", "commercial": True,
                                 "url": "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct"},
    "unsloth/Qwen2.5-7B-Instruct-bnb-4bit": {"license": "Apache-2.0 (4-bit copy of Qwen2.5-7B-Instruct)", "commercial": True,
                                             "url": "https://huggingface.co/unsloth/Qwen2.5-7B-Instruct-bnb-4bit"},
    "Qwen/Qwen3.5-9B": {"license": "Apache-2.0", "commercial": True, "url": "https://huggingface.co/Qwen/Qwen3.5-9B"},
    "google/gemma-4-E4B-it": {"license": "Apache-2.0", "commercial": True, "url": "https://huggingface.co/google/gemma-4-E4B-it"},
    "pyannote/speaker-diarization-3.1": {"license": "MIT", "commercial": True,
                                         "url": "https://huggingface.co/pyannote/speaker-diarization-3.1"},
}
COMMERCIAL_ZERO_SHOT = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c"


@dataclass
class Settings:
    # --- general -----------------------------------------------------------
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))          # auto | cpu | cuda
    mode: str = field(default_factory=lambda: _env("MODE", "thorough"))          # thorough | fast
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT / "data"))))
    # where models that need a folder of their own are kept (speaker embeddings); None = <data_dir>/models.
    # On Modal this is a folder inside the image, so a new container doesn't fetch them again.
    models_dir: Path | None = field(default_factory=lambda: Path(os.environ["VSA_MODELS_DIR"])
                                    if os.getenv("VSA_MODELS_DIR") else None)
    categories_path: Path = field(default_factory=lambda: Path(_env("CATEGORIES", str(ROOT / "config" / "categories.yaml"))))
    abuse_lexicon_path: Path = field(default_factory=lambda: Path(_env("ABUSE_LEXICON", str(ROOT / "config" / "abuse_lexicon.yaml"))))
    enable_native_abuse: bool = field(default_factory=lambda: _flag("ENABLE_NATIVE_ABUSE", True))
    visual_content_path: Path = field(default_factory=lambda: Path(_env("VISUAL_CONTENT", str(ROOT / "config" / "visual_content.yaml"))))
    enable_visual_content: bool = field(default_factory=lambda: _flag("ENABLE_VISUAL_CONTENT", True))
    max_upload_mb: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "500")))
    password: str | None = field(default_factory=lambda: os.getenv("VSA_PASSWORD") or None)   # protects the whole app
    # --- customer share links (Cloudflare R2 + the spectra-view Worker) ----
    r2_account_id: str | None = field(default_factory=lambda: os.getenv("VSA_R2_ACCOUNT_ID") or None)
    r2_access_key_id: str | None = field(default_factory=lambda: os.getenv("VSA_R2_ACCESS_KEY_ID") or None)
    r2_secret_access_key: str | None = field(default_factory=lambda: os.getenv("VSA_R2_SECRET_ACCESS_KEY") or None)
    r2_bucket: str = field(default_factory=lambda: _env("R2_BUCKET", "spectra-reports"))
    share_base_url: str | None = field(default_factory=lambda: (os.getenv("VSA_SHARE_BASE_URL") or "").rstrip("/") or None)
    # customer upload website (portal/ on Vercel); used to build upload links for codes
    portal_url: str | None = field(default_factory=lambda: (os.getenv("VSA_PORTAL_URL") or "").rstrip("/") or None)
    # research (default) = most accurate models; commercial = only models whose licences allow paid use
    license_profile: str = field(default_factory=lambda: _env("LICENSE_PROFILE", "research"))
    enable_audio: bool = field(default_factory=lambda: _flag("ENABLE_AUDIO", True))         # prosody + voice models
    # None = decided by license_profile (on for research, off for commercial)
    enable_visual: bool | None = field(default_factory=lambda: _opt_flag("ENABLE_VISUAL"))
    enable_voice_emotion: bool | None = field(default_factory=lambda: _opt_flag("ENABLE_VOICE_EMOTION"))
    enable_hate_model: bool | None = field(default_factory=lambda: _opt_flag("ENABLE_HATE_MODEL"))
    enable_irony_model: bool | None = field(default_factory=lambda: _opt_flag("ENABLE_IRONY_MODEL"))
    translate: bool = field(default_factory=lambda: _flag("TRANSLATE", True))
    batch_size: int = field(default_factory=lambda: int(_env("BATCH_SIZE", "16")))
    frames_per_segment: int = field(default_factory=lambda: int(_env("FRAMES_PER_SEGMENT", "3")))

    # --- speaker separation -------------------------------------------------
    diarization: str = field(default_factory=lambda: _env("DIARIZATION", "auto"))   # auto | embedding | pyannote | off
    # pyannote only when VSA_HF_TOKEN is set; a plain HF_TOKEN just lets gated models (ShieldGemma) download
    hf_token: str | None = field(default_factory=lambda: os.getenv("VSA_HF_TOKEN") or None)
    num_speakers: int = field(default_factory=lambda: int(_env("NUM_SPEAKERS", "0")))   # 0 = detect automatically
    max_speakers: int = field(default_factory=lambda: int(_env("MAX_SPEAKERS", "8")))
    diarization_threshold: float = field(default_factory=lambda: float(_env("DIARIZATION_THRESHOLD", "0.65")))

    # --- long files in parts (only where several GPUs can take parts at once: Modal) ---------------
    # files longer than this many seconds are cut at pauses and analysed in parts side by side (0 = never)
    split_longer_than: float = field(default_factory=lambda: float(_env("SPLIT_LONGER_THAN", "900")))
    part_seconds: float = field(default_factory=lambda: float(_env("PART_SECONDS", "600")))      # longest part
    part_overlap: float = field(default_factory=lambda: float(_env("PART_OVERLAP", "5")))         # seconds past each cut
    # how alike two parts' voices must be to count as one speaker (cosine distance; lower = stricter)
    speaker_match_threshold: float = field(default_factory=lambda: float(_env("SPEAKER_MATCH_THRESHOLD", "0.55")))

    # --- models ------------------------------------------------------------
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "auto"))   # auto = large-v3 on GPU, small on CPU
    language: str = field(default_factory=lambda: _env("LANGUAGE", "auto"))             # auto or a Whisper code, e.g. ur
    sentiment_model: str = field(default_factory=lambda: _env("SENTIMENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest"))
    emotion_model: str = field(default_factory=lambda: _env("EMOTION_MODEL", "SamLowe/roberta-base-go_emotions"))
    irony_model: str = field(default_factory=lambda: _env("IRONY_MODEL", "cardiffnlp/twitter-roberta-base-irony"))
    hate_model: str = field(default_factory=lambda: _env("HATE_MODEL", "facebook/roberta-hate-speech-dynabench-r4-target"))
    detoxify_variant: str = field(default_factory=lambda: _env("DETOXIFY", "unbiased"))
    zero_shot_model: str | None = field(default_factory=lambda: os.getenv("VSA_ZERO_SHOT_MODEL") or None)
    speech_emotion_model: str = field(default_factory=lambda: _env("SER_MODEL", "superb/wav2vec2-base-superb-er"))
    face_model: str = field(default_factory=lambda: _env("FACE_MODEL", "trpakov/vit-face-expression"))
    visual_content_model: str = field(default_factory=lambda: _env("VISUAL_CONTENT_MODEL", "openai/clip-vit-base-patch32"))
    # second opinion for nudity: CLIP alone confuses skin, close-ups and blur with nudity ("off" to skip)
    nsfw_model: str = field(default_factory=lambda: _env("NSFW_MODEL", "Falconsai/nsfw_image_detection"))
    # image-safety model that must also agree before a frame keeps a nudity, violence, gore or self-harm flag.
    # Gated on Hugging Face: accept Google's terms once and set HF_TOKEN. "off" to skip.
    safety_model: str = field(default_factory=lambda: _env("SAFETY_MODEL", "google/shieldgemma-2-4b-it"))
    safety_max_frames: int = field(default_factory=lambda: int(_env("SAFETY_MAX_FRAMES", "120")))
    # where it downloads (about 8.6 GB): Colab puts it on local disk, not a free Google Drive
    safety_cache_dir: str | None = field(default_factory=lambda: os.getenv("VSA_SAFETY_CACHE") or None)
    # second check of flagged passages by a language model (None = on with a GPU, off on CPU)
    enable_verify: bool | None = field(default_factory=lambda: _opt_flag("ENABLE_VERIFY"))
    verify_model: str = field(default_factory=lambda: _env("VERIFY_MODEL", "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"))
    verify_max: int = field(default_factory=lambda: int(_env("VERIFY_MAX", "40")))   # passages per video
    # run the second check with another Python (its own transformers), e.g. /content/llm-env/bin/python
    verify_python: str | None = field(default_factory=lambda: os.getenv("VSA_VERIFY_PYTHON") or None)
    verify_hf_home: str | None = field(default_factory=lambda: os.getenv("VSA_VERIFY_HF_HOME") or None)
    # or the same Python with newer libraries put first on its path (scripts/setup_llm_env.sh)
    verify_pythonpath: str | None = field(default_factory=lambda: os.getenv("VSA_VERIFY_PYTHONPATH") or None)

    def __post_init__(self):
        if self.license_profile not in ("research", "commercial"):
            raise ValueError("VSA_LICENSE_PROFILE must be 'research' or 'commercial'")
        if self.models_dir is None:
            self.models_dir = self.data_dir / "models"
        research = self.license_profile == "research"
        for name in ("enable_visual", "enable_voice_emotion", "enable_hate_model", "enable_irony_model"):
            if getattr(self, name) is None:
                setattr(self, name, research)
        if self.zero_shot_model is None:
            self.zero_shot_model = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0" if research else COMMERCIAL_ZERO_SHOT

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"

    def model_names(self) -> dict[str, str]:
        voice = self.enable_audio and self.enable_voice_emotion
        return {
            "transcription": f"faster-whisper/{self.whisper_model}" + (" (large-v3 on GPU, small on CPU)" if self.whisper_model == "auto" else ""),
            "sentiment": self.sentiment_model,
            "emotion_text": self.emotion_model,
            "irony": self.irony_model if self.enable_irony_model else "off",
            "hate_speech": self.hate_model if self.enable_hate_model else "off",
            "toxicity": f"detoxify/{self.detoxify_variant}",
            "zero_shot": self.zero_shot_model,
            "emotion_voice": self.speech_emotion_model if voice else "off",
            "prosody": "librosa (pitch, loudness, pauses, speech rate)" if self.enable_audio else "off",
            "emotion_face": self.face_model if self.enable_visual else "off",
            "speakers": self.diarization_backend_label(),
            "native_abuse": "Spectra abuse word list (Urdu/Punjabi/Hindi)" if self.enable_native_abuse else "off",
            "visual_content": self.visual_content_model if self.enable_visual_content else "off",
            "nudity_check": self.nsfw_model if self.enable_visual_content and self.nsfw_model != "off" else "off",
            "frame_safety_check": self.safety_model if self.enable_visual_content and self.safety_model != "off" else "off",
            "flag_check": self.verify_model_id() if self.enable_verify else "off",
        }

    def verify_model_id(self) -> str:
        from .pipeline.verify import resolve_model
        return resolve_model(self.verify_model)

    def credits(self) -> list[dict]:
        """Every model in use, with its licence and any attribution the licence requires."""
        out = []
        for role, name in self.model_names().items():
            if name == "off" or role == "prosody":
                continue
            key = name.split("/")[0] if name.startswith(("faster-whisper", "detoxify")) else name.split(" + ")[0]
            info = MODEL_LICENSES.get(key, {"license": "unknown - check the model card", "commercial": False})
            out.append({"role": role, "model": name, **info})
        return out

    def diarization_backend_label(self) -> str:
        backend = self.diarization
        if backend == "auto":
            backend = "pyannote" if self.hf_token else "embedding"
        return {"pyannote": "pyannote/speaker-diarization-3.1",
                "embedding": "speechbrain/spkrec-ecapa-voxceleb + agglomerative clustering",
                "off": "off"}.get(backend, backend)


def load_visual_config(path: Path | str) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    ids = [c["id"] for c in cfg.get("categories", [])]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate visual category ids in {path}")
    for c in cfg.get("categories", []):
        if not c.get("prompts"):
            raise ValueError(f"Visual category {c['id']} needs prompts")
    return cfg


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
