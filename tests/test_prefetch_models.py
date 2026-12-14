"""The Modal image's model list (deploy/prefetch_models.py) must cover what the app loads by default."""
import importlib.util
from pathlib import Path

from app.config import Settings

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("prefetch_models", ROOT / "deploy" / "prefetch_models.py")
prefetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prefetch)


def _defaults(profile: str) -> Settings:
    return Settings(device="cpu", license_profile=profile, enable_verify=True)


def test_every_default_model_of_both_profiles_is_built_in():
    baked = set(prefetch.HF_MODELS) | set(prefetch.NOT_IN_IMAGE)
    for profile in ("research", "commercial"):
        s = _defaults(profile)
        used = [s.sentiment_model, s.emotion_model, s.irony_model, s.hate_model, s.zero_shot_model,
                s.speech_emotion_model, s.face_model, s.visual_content_model, s.nsfw_model, s.safety_model,
                s.verify_model_id()]
        missing = [m for m in used if m not in baked]
        assert not missing, f"{profile}: add {missing} to deploy/prefetch_models.py"
    assert "large-v3" in prefetch.WHISPER_SIZES                       # what 'auto' picks on a GPU
    assert _defaults("research").detoxify_variant in prefetch.DETOXIFY_VARIANTS


def test_shieldgemma_stays_on_the_volume():
    assert "google/shieldgemma-2-4b-it" not in prefetch.HF_MODELS


def test_other_framework_weights_and_duplicate_bins_are_skipped():
    files = ["config.json", "pytorch_model.bin", "model.safetensors", "tf_model.h5", "flax_model.msgpack",
             "onnx/model.onnx", "tokenizer.json", "training_args.bin"]
    assert prefetch.wanted_files(files) == ["config.json", "model.safetensors", "tokenizer.json"]


def test_bin_weights_are_kept_when_there_are_no_safetensors():
    files = ["config.json", "pytorch_model.bin", "tf_model.h5", "preprocessor_config.json"]
    assert prefetch.wanted_files(files) == ["config.json", "pytorch_model.bin", "preprocessor_config.json"]


def test_models_dir_defaults_to_the_data_folder_and_can_be_moved(monkeypatch, tmp_path):
    monkeypatch.delenv("VSA_MODELS_DIR", raising=False)
    s = Settings(device="cpu", data_dir=tmp_path)
    assert s.models_dir == tmp_path / "models"
    monkeypatch.setenv("VSA_MODELS_DIR", "/models")
    assert Settings(device="cpu", data_dir=tmp_path).models_dir == Path("/models")
