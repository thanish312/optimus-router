# Optimus Router

Optimus Router is a token-efficient, local-first AI task router. It is designed for a constrained
evaluation environment with eight task categories, a 10-minute end-to-end limit, 2 CPU cores, 4 GB
RAM, and a scoring model where external output tokens cost points while local inference is free.

The objective is simple: produce accurate answers for every task while keeping counted outgoing
tokens at zero whenever possible.

## Elevator pitch

Instead of sending every prompt to a large remote model, Optimus Router first identifies the type of
task, then combines one compact local language model with deterministic verification tools. The model
handles language understanding and structured extraction; local code handles arithmetic, constraint
solving, validation, and exact formatting. This produces reliable answers without API cost and avoids
the latency and memory overhead of switching between multiple large models.

## End-to-end flow

```mermaid
flowchart LR
    A[Input JSON] --> B[Validate tasks]
    B --> C[Fine-tuned MiniLM classifier]
    C --> D[Rules confirm or correct category]
    D --> E{Task type}
    E -->|Math, logic, NER| F[Qwen structured extraction]
    F --> G[Deterministic local solver and renderer]
    E -->|Factual, sentiment, summary, code| H[Qwen direct generation]
    G --> I[Category validator]
    H --> I
    I -->|Valid| J[Atomic result checkpoint]
    I -->|Invalid and not truncated| K[Compact local repair]
    K --> J
    I -->|Still invalid and explicitly enabled| L[Bounded Fireworks fallback]
    L --> J
    J --> M[results.json]
```

### 1. Input

The supplied input is a JSON array. Every item contains a unique `task_id` and a natural-language
`prompt`:

```json
[
  {
    "task_id": "t1",
    "prompt": "Calculate 15% of 200."
  }
]
```

The loader rejects malformed entries, empty prompts, and duplicate IDs. It immediately creates the
output structure, then checkpoints answers as tasks finish so completed work survives interruption.

### 2. Classification

Each prompt is passed through a fine-tuned **MiniLM-L12-H384** classifier exported to ONNX for fast
CPU inference. It predicts one of eight categories:

1. Factual knowledge
2. Mathematical reasoning
3. Sentiment classification
4. Text summarisation
5. Named entity recognition
6. Code debugging
7. Logical or deductive reasoning
8. Code generation

High-precision routing rules support the classifier. When a prompt clearly says “summarize,”
“calculate,” “extract entities,” or “fix the bug,” the explicit task signal can correct a misleading
classifier prediction. Weak, uncertain predictions fall back conservatively instead of being trusted.

### 3. Local model

All categories use **Qwen3-4B-Instruct-2507 Q4_K_M** through a pinned native llama.cpp server.

Qwen runs deterministically with temperature `0`, top-p `1`, a fixed seed, and thinking disabled.
This makes responses repeatable, direct, and substantially faster than long chain-of-thought output.
Using one model also avoids loading and unloading a second multi-gigabyte model during the run.

### 4. Hybrid local reasoning

Optimus Router does not ask the model to perform every operation unaided.

- **General math:** Qwen emits restricted arithmetic expressions. A safe local evaluator checks the
  expression tree and calculates the result.
- **Relative motion:** Qwen extracts departure times, positions, and speeds into a JSON schema. Local
  code solves the meeting equation and formats the clock time and distance.
- **Revenue tasks:** Qwen extracts the chronological values. Local code computes averages, percentage
  changes, declines, and the requested projection rule.
- **Assignment logic:** Qwen extracts subjects, values, and direct constraints. A bounded local
  enumerator checks every valid assignment and determines whether the puzzle is unique,
  underdetermined, or inconsistent.
- **NER:** Qwen extracts schema-constrained entities. Local normalization verifies exact source spans,
  restores complete dates, corrects allowed labels, and preserves source order.

These helpers are general task-shape tools, not hard-coded answers. Qwen still interprets unseen
language, while deterministic code performs operations where exactness matters most.

### 5. Direct categories

Factual answers, sentiment, summaries, debugging, and code generation use category-specific prompts:

- Factual responses cover every requested distinction, mechanism, and use concisely.
- Sentiment uses only labels offered by the task and cites explicit evidence.
- Summaries obey exact sentence, bullet, and word limits.
- Debugging preserves the requested language, name, signature, and unaffected behavior.
- Code generation returns one complete code block and respects ordering, mutation, and edge cases.

Python and JavaScript code are both supported. Recognized Python tasks also receive local semantic
checks, not just syntax checks.

### 6. Validation and repair

Every answer passes through a category-specific validator. It checks final-answer structure, summary
limits, sentiment labels, entity spans, code fences, syntax, callable names, and supported behavioral
requirements.

An invalid response may receive one compact local repair only when the first generation ended
normally. A response that already exhausted its output limit is not repeated with the same cap; that
avoids wasting time on a repair that is likely to truncate again.

### 7. External-token policy

Fireworks is an emergency mechanism, not the normal path. `REMOTE_BUDGET=0` is the default, so normal
execution makes no external generation requests and uses zero counted output tokens. If a deployment
explicitly enables a small budget, Fireworks is considered only for an oversized input or an answer
that remains invalid after local processing.

### 8. Output

Only the required schema is written to `/output/results.json`:

```json
[
  {
    "task_id": "t1",
    "answer": "Final answer: percentage: 30"
  }
]
```

Classification decisions, timings, validation outcomes, and model diagnostics go to stderr and do
not affect the submission file.

## Runtime design

The application is tuned for the 10-minute container limit:

- One local model is loaded once.
- Model startup is bounded separately.
- Repairs stop early.
- New local tasks stop at 520 seconds.
- The application targets final output by 545 seconds.
- Every HTTP request is capped by the actual remaining time.
- Eight seconds are reserved for final validation and the durable atomic write.

The model is memory-mapped, flash attention is enabled, warmup is skipped, prompt batching is set to
512/128, and the Q8_0 KV cache reduces memory without changing model-weight quality.

## Repository assets

Do not commit the multi-gigabyte GGUF file or classifier binary to Git. The source repository contains
placeholders and build scripts; the final Docker image embeds the runtime assets.

The current WSL setup is discovered automatically:

```text
~/optimus-router-v6/models/qwen.gguf
~/optimus-router-v6/assets/classifier/
```

Alternatively, prepare assets manually:

```bash
./scripts/prepare_assets.sh /path/to/qwen.gguf /path/to/classifier-directory
```

## Fast Docker builds

The Docker build has two layers:

- `Dockerfile.base` contains llama.cpp, Qwen, the classifier, and Python dependencies.
- `Dockerfile` adds only the application source.

The expensive base is built once. Prompt, routing, validator, or helper changes rebuild only the small
application layer and do not reduce inference performance.

From Ubuntu WSL:

```bash
cd ~/optimus-router-v6
chmod +x scripts/*.sh
./scripts/build_image.sh optimus-router:v4
```

To use explicit asset paths:

```bash
MODEL_FILE=/path/to/qwen.gguf \
CLASSIFIER_ASSETS=/path/to/classifier \
./scripts/build_image.sh optimus-router:v4
```

## Run

```bash
mkdir -p output
docker run --rm \
  --cpus=2 \
  --memory=4g \
  --memory-swap=4g \
  --network=none \
  -v "$PWD/input.json:/input/tasks.json:ro" \
  -v "$PWD/output:/output" \
  optimus-router:v4
```

The completed submission is written to `output/results.json`.

## Presentation summary

The key idea is **model for understanding, deterministic code for precision**. MiniLM decides what
kind of problem arrived. Qwen understands the prompt and either answers directly or translates it
into a compact structured representation. Local solvers verify arithmetic and constraints, validators
enforce the requested contract, and atomic checkpointing protects the final output. The result is a
single-model router that is fast, memory-efficient, accurate, offline by default, and capable of
achieving zero counted external tokens.
