"""Download Spectra's models into the Modal image while it builds.

deploy/modal_app.py runs this as a build step, so every new GPU container starts with the models
already on its disk instead of fetching them (about 14 GB) before the first video can start.

It fetches the models of both licence profiles (research and commercial): downloading a model
doesn't use it, and which ones a job runs is still decided by VSA_LICENSE_PROFILE at run time.
A model changed through a VSA_*_MODEL setting isn't in the image; it downloads at run time as before.

Two models stay out of the image on purpose:
  * google/shieldgemma-2-4b-it (frame safety check): gated, 8.6 GB, and loaded only when CLIP flags
    frames. It keeps downloading once into the Modal volume (VSA_SAFETY_CACHE).
  * pyannote/speaker-diarization-3.1: gated and not installed on Modal (speaker separation there
    uses the SpeechBrain model below).

Run by hand (needs the packages in requirements.txt):
    HF_HOME=/tmp/models/huggingface TORCH_HOME=/tmp/models/torch VSA_MODELS_DIR=/tmp/models \\
        python deploy/prefetch_models.py
"""
from __future__ import annotations

import fnmatch
import os
import sys
import time

WHISPER_SIZES = ["large-v3"]          # what "auto" picks on a GPU
DETOXIFY_VARIANTS = ["unbiased"]
SPEAKER_MODEL = "speechbrain/spkrec-ecapa-voxceleb"

# Hugging Face models loaded through transformers, both licence profiles (see MODEL_LICENSES in app/config.py)
HF_MODELS = [
    "cardiffnlp/twitter-roberta-base-sentiment-latest",   # sentiment
    "SamLowe/roberta-base-go_emotions",                   # emotion in the words
    "cardiffnlp/twitter-roberta-base-irony",              # irony (research profile)
    "facebook/roberta-hate-speech-dynabench-r4-target",   # hate model (research profile)
    "MoritzLaurer/deberta-v3-base-zeroshot-v2.0",         # zero-shot (research profile)
    "MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c",       # zero-shot (commercial profile)
    "superb/wav2vec2-base-superb-er",                     # emotion in the voice (research profile)
    "trpakov/vit-face-expression",                        # facial expression (research profile)
    "openai/clip-vit-base-patch32",                       # visual content
    "Falconsai/nsfw_image_detection",                     # nudity second opinion
    "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",               # second check of flagged passages (GPU)
]

# Kept out of the image on purpose (see the note at the top)
NOT_IN_IMAGE = ["google/shieldgemma-2-4b-it", "pyannote/speaker-diarization-3.1"]

# Weights for other frameworks: transformers on PyTorch never reads these
OTHER_FRAMEWORKS = ["*.h5", "*.msgpack", "*.onnx", "*.ot", "*.tflite", "*.mlmodel", "*.gguf",
                    "onnx/*", "openvino/*", "coreml/*", "tf_model*", "flax_model*", "rust_model*"]


def skip_patterns(files: list[str]) -> list[str]:
    """Files of a repo not worth baking in. When a repo has safetensors weights, transformers loads
    those, so the older PyTorch .bin copies of the same weights are skipped too."""
    patterns = list(OTHER_FRAMEWORKS)
    if any(f.endswith(".safetensors") for f in files):
        patterns.append("*.bin")
    return patterns


def wanted_files(files: list[str]) -> list[str]:
    patterns = skip_patterns(files)
    return [f for f in files if not any(fnmatch.fnmatch(f, p) for p in patterns)]


def _retry(name: str, fn, tries: int = 3):
    for attempt in range(1, tries + 1):
        try:
            start = time.time()
            fn()
            print(f"  {name}: ready ({time.time() - start:.0f}s)", flush=True)
            return
        except Exception as exc:          # network hiccup on the build machine: try again
            print(f"  {name}: attempt {attempt} failed ({type(exc).__name__}: {str(exc)[:200]})", flush=True)
            if attempt == tries:
                raise
            time.sleep(10 * attempt)


def fetch_hf(repo: str) -> None:
    from huggingface_hub import HfApi, snapshot_download

    files = HfApi().list_repo_files(repo)
    snapshot_download(repo, ignore_patterns=skip_patterns(files))


def fetch_whisper(size: str) -> None:
    from faster_whisper.utils import download_model

    download_model(size)        # into the Hugging Face cache (HF_HOME), where WhisperModel looks


def fetch_detoxify(variant: str) -> None:
    from detoxify import Detoxify

    Detoxify(variant, device="cpu")   # checkpoint into TORCH_HOME, its tokenizer into HF_HOME


def fetch_speaker_model(models_dir: str) -> None:
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:  # speechbrain < 1.0
        from speechbrain.pretrained import EncoderClassifier
    # the same folder app/pipeline/diarize.py uses (VSA_MODELS_DIR)
    EncoderClassifier.from_hparams(source=SPEAKER_MODEL, savedir=os.path.join(models_dir, "spkrec-ecapa-voxceleb"),
                                   run_opts={"device": "cpu"})


def main() -> int:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")      # keep the build log short
    models_dir = os.environ.get("VSA_MODELS_DIR")
    if not models_dir:
        sys.exit("Set VSA_MODELS_DIR (and HF_HOME / TORCH_HOME) before running this.")
    print(f"Downloading Spectra's models into the image (HF_HOME={os.environ.get('HF_HOME')})", flush=True)
    started = time.time()
    for size in WHISPER_SIZES:
        _retry(f"faster-whisper {size}", lambda size=size: fetch_whisper(size))
    for repo in HF_MODELS:
        _retry(repo, lambda repo=repo: fetch_hf(repo))
    for variant in DETOXIFY_VARIANTS:
        _retry(f"detoxify {variant}", lambda variant=variant: fetch_detoxify(variant))
    _retry(SPEAKER_MODEL, lambda: fetch_speaker_model(models_dir))
    print(f"All models are in the image ({(time.time() - started) / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
