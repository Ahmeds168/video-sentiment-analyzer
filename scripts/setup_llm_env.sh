#!/usr/bin/env bash
# Newer libraries for the second-check worker, kept apart from the app's own (Spectra is pinned to
# transformers 4; Qwen3.5 and Gemma 4 need transformers 5). Installs into a folder that only the
# worker puts first on its path (VSA_VERIFY_PYTHONPATH), so the rest of Spectra is unaffected.
#   bash scripts/setup_llm_env.sh [/content/llm-libs]
set -euo pipefail
DIR="${1:-/content/llm-libs}"
python3 -m pip -q install --upgrade --no-deps --target "$DIR" \
  "transformers>=5" "huggingface_hub>=1.0" "tokenizers>=0.22" "safetensors>=0.5" "accelerate>=1.0"
PYTHONPATH="$DIR" python3 - <<'PY'
import transformers, huggingface_hub
from transformers import AutoTokenizer  # noqa: F401  (fails here if a dependency is missing)
print(f"second-check libraries ready: transformers {transformers.__version__}, huggingface_hub {huggingface_hub.__version__}")
PY
