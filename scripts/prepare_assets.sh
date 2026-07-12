#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 /path/to/qwen.gguf /path/to/deepseek.gguf /path/to/extracted-classifier-directory" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QWEN_SOURCE="$(realpath "$1")"
DEEPSEEK_SOURCE="$(realpath "$2")"
CLASSIFIER_SOURCE="$(realpath "$3")"

for file in model.onnx tokenizer.json config.json calibration.json; do
  if [[ ! -f "$CLASSIFIER_SOURCE/$file" ]]; then
    echo "Missing classifier file: $CLASSIFIER_SOURCE/$file" >&2
    exit 1
  fi
done

for model in "$QWEN_SOURCE" "$DEEPSEEK_SOURCE"; do
  if [[ ! -f "$model" ]]; then
    echo "Missing GGUF model: $model" >&2
    exit 1
  fi
  if [[ "$(head -c 4 "$model")" != "GGUF" ]]; then
    echo "Invalid GGUF header: $model" >&2
    echo "The file may be incomplete, compressed, or a Git-LFS pointer." >&2
    exit 1
  fi
done

mkdir -p "$ROOT/models" "$ROOT/assets/classifier"
cp "$QWEN_SOURCE" "$ROOT/models/qwen.gguf"
cp "$DEEPSEEK_SOURCE" "$ROOT/models/deepseek.gguf"
cp -a "$CLASSIFIER_SOURCE/." "$ROOT/assets/classifier/"

if [[ "$(stat -c %s "$ROOT/models/qwen.gguf")" -le 2000000000 ]]; then
  echo "Qwen GGUF is unexpectedly small; refusing a likely partial/wrong model." >&2
  exit 1
fi
if [[ "$(stat -c %s "$ROOT/models/deepseek.gguf")" -le 900000000 ]]; then
  echo "DeepSeek GGUF is unexpectedly small; refusing a likely partial/wrong model." >&2
  exit 1
fi
if [[ "$(stat -c %s "$ROOT/assets/classifier/model.onnx")" -le 1000000 ]]; then
  echo "Classifier ONNX file is unexpectedly small." >&2
  exit 1
fi

echo "Assets prepared:"
ls -lh "$ROOT/models/qwen.gguf" "$ROOT/models/deepseek.gguf" "$ROOT/assets/classifier/model.onnx"
