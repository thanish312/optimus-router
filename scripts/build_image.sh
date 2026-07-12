#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${1:-optimus-router:v6}"
BASE_IMAGE="${BASE_IMAGE:-optimus-router-base:v6}"
LLAMA_CPP_REF="${LLAMA_CPP_REF:-c92e806d1c81091c9035edce99c35374da1b465e}"

# Prefer the already-prepared WSL assets. Override either path when needed.
DEFAULT_ASSET_ROOT="$HOME/optimus-router-v6"
if [[ -f "$DEFAULT_ASSET_ROOT/models/qwen.gguf" ]]; then
  MODEL_ASSETS="${MODEL_ASSETS:-$DEFAULT_ASSET_ROOT/models}"
  CLASSIFIER_ASSETS="${CLASSIFIER_ASSETS:-$DEFAULT_ASSET_ROOT/assets/classifier}"
else
  MODEL_ASSETS="${MODEL_ASSETS:-$ROOT/models}"
  CLASSIFIER_ASSETS="${CLASSIFIER_ASSETS:-$ROOT/assets/classifier}"
fi

cd "$ROOT"
if ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
  echo "Base image $BASE_IMAGE is missing; building it once (this is the slow build)."
  for file in qwen.gguf deepseek.gguf; do
    test -s "$MODEL_ASSETS/$file" || { echo "Missing model: $MODEL_ASSETS/$file" >&2; exit 1; }
  done
  for file in model.onnx tokenizer.json config.json calibration.json; do
    test -s "$CLASSIFIER_ASSETS/$file" || { echo "Missing classifier asset: $CLASSIFIER_ASSETS/$file" >&2; exit 1; }
  done

  # Present only the two canonical model names to BuildKit. The WSL model
  # directory may contain alternate filenames or duplicate downloads; hard
  # links avoid copying bytes while preventing Docker from scanning them.
  MODEL_CONTEXT="$(mktemp -d "$MODEL_ASSETS/.optimus-build.XXXXXX")"
  cleanup_model_context() { rm -rf -- "$MODEL_CONTEXT"; }
  trap cleanup_model_context EXIT
  ln "$MODEL_ASSETS/qwen.gguf" "$MODEL_CONTEXT/qwen.gguf"
  ln "$MODEL_ASSETS/deepseek.gguf" "$MODEL_CONTEXT/deepseek.gguf"

  DOCKER_BUILDKIT=1 docker build --progress=plain \
    --file Dockerfile.base \
    --build-arg "LLAMA_CPP_REF=$LLAMA_CPP_REF" \
    --build-context "model_assets=$MODEL_CONTEXT" \
    --build-context "classifier_assets=$CLASSIFIER_ASSETS" \
    --tag "$BASE_IMAGE" .
fi

DOCKER_BUILDKIT=1 docker build --progress=plain \
  --build-arg "BASE_IMAGE=$BASE_IMAGE" \
  --tag "$IMAGE" .

echo "Built $IMAGE with llama.cpp ref $LLAMA_CPP_REF"
echo "Reused base image: $BASE_IMAGE"
