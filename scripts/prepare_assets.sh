#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 /path/to/qwen.gguf /path/to/classifier-directory" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_SOURCE="$(realpath "$1")"
CLASSIFIER_SOURCE="$(realpath "$2")"

test -s "$MODEL_SOURCE" || { echo "Missing Qwen GGUF: $MODEL_SOURCE" >&2; exit 1; }
[[ "$(head -c 4 "$MODEL_SOURCE")" == "GGUF" ]] || { echo "Invalid GGUF header" >&2; exit 1; }
for file in model.onnx tokenizer.json config.json calibration.json; do
  test -s "$CLASSIFIER_SOURCE/$file" || { echo "Missing classifier file: $file" >&2; exit 1; }
done

mkdir -p "$ROOT/models" "$ROOT/assets/classifier"
cp "$MODEL_SOURCE" "$ROOT/models/model.gguf"
cp -a "$CLASSIFIER_SOURCE/." "$ROOT/assets/classifier/"

test "$(stat -c %s "$ROOT/models/model.gguf")" -gt 2000000000
test "$(stat -c %s "$ROOT/assets/classifier/model.onnx")" -gt 1000000
echo "Assets prepared successfully."
