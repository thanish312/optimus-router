# Optimus Router v6

Optimus Router is a local-first inference system built for a challenge where only tokens generated
by external APIs count toward the score. Local inference is free, so the default configuration uses
zero outgoing tokens while still routing each task to a model suited to it.

The application reads an input JSON array and writes the required `results.json` array:

```json
[
  {"task_id": "example-1", "prompt": "Calculate 15% of 200."}
]
```

```json
[
  {"task_id": "example-1", "answer": "Final answer: 30"}
]
```

## How it works

1. The input loader validates task IDs and prompts.
2. A fine-tuned MiniLM-L12-H384 classifier, exported to ONNX, assigns one of eight categories.
3. High-confidence routing rules correct obvious classifier mistakes.
4. DeepSeek or Qwen generates the answer with category-specific instructions.
5. Local validators check completeness, formatting, limits, entity spans, and code structure.
6. Invalid DeepSeek results receive a bounded local repair and then fall back to local Qwen.
7. Results are checkpointed atomically and finalized in the required schema.

### Model routing

| Category | Local model |
| --- | --- |
| Factual knowledge | Qwen3-4B-Instruct-2507 Q4_K_M |
| Mathematical reasoning | DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M |
| Sentiment classification | Qwen3-4B-Instruct-2507 Q4_K_M |
| Text summarisation | Qwen3-4B-Instruct-2507 Q4_K_M |
| Named entity recognition | Qwen3-4B-Instruct-2507 Q4_K_M |
| Code debugging | Qwen3-4B-Instruct-2507 Q4_K_M |
| Logical/deductive reasoning | DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M |
| Code generation | Qwen3-4B-Instruct-2507 Q4_K_M |

DeepSeek uses `temperature=0.25` and `top_p=0.90` for stable reasoning without making the distilled
reasoning model completely greedy. Qwen uses `temperature=0`, disables thinking, and returns direct,
structured answers. Both run locally through a pinned native llama.cpp server.

## Token policy

`REMOTE_BUDGET=0` is the default. Fireworks is therefore disabled even when credentials exist, and
a normal run uses zero counted output tokens. It can be explicitly enabled as an emergency fallback
for inputs that exceed local context or answers that remain invalid after local attempts. Remote
responses have small category-specific output ceilings.

## Runtime and memory limits

The target environment is 2 CPU cores, 4 GB RAM, no swap, and a 10-minute end-to-end limit.

- MiniLM runs in a short-lived classifier process.
- DeepSeek processes math and logic, then exits.
- Qwen processes the other categories and local fallbacks, then exits.
- The two GGUF models are never resident together.
- DeepSeek stops starting tasks at 270 seconds.
- Qwen stops starting tasks at 545 seconds.
- Every in-flight request is capped by the remaining finalization budget.
- Eight seconds are reserved to validate and atomically write `results.json`.
- The final target is 575 seconds, leaving approximately 25 seconds of external safety margin.

The model files are memory-mapped, flash attention is enabled, warmup is skipped, and the KV cache
uses Q8_0. These settings improve startup and memory use without lowering model quantization quality.

## Repository and model assets

Do **not** commit the GGUF models to Git. They are multi-gigabyte derived artifacts, make cloning and
code review difficult, may exceed host limits, and can have separate redistribution terms. The ONNX
classifier is also kept outside this source repository by default. The final Docker image contains the
runtime assets; the source repository contains reproducible paths and preparation scripts.

Expected WSL asset layout:

```text
~/optimus-router-v6/
|-- models/
|   |-- qwen.gguf
|   `-- deepseek.gguf
`-- assets/classifier/
    |-- model.onnx
    |-- tokenizer.json
    |-- config.json
    `-- calibration.json
```

To prepare a different asset directory:

```bash
./scripts/prepare_assets.sh \
  /path/to/qwen3-4b-instruct-2507-q4_k_m.gguf \
  /path/to/deepseek-r1-distill-qwen-1.5b-q4_k_m.gguf \
  /path/to/classifier
```

## Docker build

The build is split for fast iteration:

- `Dockerfile.base` contains llama.cpp, Python dependencies, models, and the classifier.
- `Dockerfile` adds only the application code.

The first build creates `optimus-router-base:v6` and embeds the assets. Later code-only builds reuse
that base and rebuild only the small application layer, with no inference-performance reduction.

Run from Ubuntu WSL:

```bash
cd "/mnt/c/Users/Thanish urs/Downloads/optimus-router-v6-llamacpp-source/optimus-router-v6"
chmod +x scripts/*.sh
./scripts/build_image.sh optimus-router:v6
```

The script automatically reads assets from `~/optimus-router-v6`. To use another location:

```bash
MODEL_ASSETS=/path/to/models \
CLASSIFIER_ASSETS=/path/to/classifier \
./scripts/build_image.sh optimus-router:v6
```

To intentionally rebuild dependencies, llama.cpp, or model assets, remove the base image first:

```bash
docker image rm optimus-router-base:v6
./scripts/build_image.sh optimus-router:v6
```

Do not remove the base image for ordinary Python changes.

## Run the image

```bash
mkdir -p output
docker run --rm \
  --cpus=2 \
  --memory=4g \
  --memory-swap=4g \
  --network=none \
  -v "$PWD/input.json:/input/tasks.json:ro" \
  -v "$PWD/output:/output" \
  optimus-router:v6
```

The result is written to `output/results.json`. Operational logs go to stderr and do not change the
submission schema.
