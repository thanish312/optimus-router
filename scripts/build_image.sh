#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${1:-optimus-router:v4}"
BASE_IMAGE="${BASE_IMAGE:-optimus-router-base:v4}"
LLAMA_CPP_REF="${LLAMA_CPP_REF:-c92e806d1c81091c9035edce99c35374da1b465e}"

if [[ -s "$HOME/optimus-router-v6/models/qwen.gguf" ]]; then
  MODEL_FILE="${MODEL_FILE:-$HOME/optimus-router-v6/models/qwen.gguf}"
  CLASSIFIER_ASSETS="${CLASSIFIER_ASSETS:-$HOME/optimus-router-v6/assets/classifier}"
elif [[ -s "$HOME/optimus-router-v4/models/model.gguf" ]]; then
  MODEL_FILE="${MODEL_FILE:-$HOME/optimus-router-v4/models/model.gguf}"
  CLASSIFIER_ASSETS="${CLASSIFIER_ASSETS:-$HOME/optimus-router-v4/assets/classifier}"
else
  MODEL_FILE="${MODEL_FILE:-$ROOT/models/model.gguf}"
  CLASSIFIER_ASSETS="${CLASSIFIER_ASSETS:-$ROOT/assets/classifier}"
fi

cd "$ROOT"
if ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
  echo "Base image $BASE_IMAGE is missing; building the runtime once."
  test -s "$MODEL_FILE" || { echo "Missing Qwen model: $MODEL_FILE" >&2; exit 1; }
  for file in model.onnx tokenizer.json config.json calibration.json; do
    test -s "$CLASSIFIER_ASSETS/$file" || { echo "Missing classifier asset: $CLASSIFIER_ASSETS/$file" >&2; exit 1; }
  done

  MODEL_CONTEXT="$(mktemp -d "$(dirname "$MODEL_FILE")/.optimus-build.XXXXXX")"
  cleanup_model_context() { rm -rf -- "$MODEL_CONTEXT"; }
  trap cleanup_model_context EXIT
  ln "$MODEL_FILE" "$MODEL_CONTEXT/model.gguf"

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

echo "Built $IMAGE using reusable base $BASE_IMAGE"
