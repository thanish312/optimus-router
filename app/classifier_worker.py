from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


TASK_CUES = re.compile(
    r"\b(explain|compare|difference|why|calculate|compute|determine|find|classify|"
    r"sentiment|summari[sz]e|condense|bullet|extract|entities|debug|fix|bug|"
    r"implement|write|function|deduce|constraint|assignment|return|output)\b",
    re.I,
)


def instruction_view(text: str, max_words: int = 380) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    words = text.split()
    if len(words) <= max_words:
        return text
    cue_lines = [
        line.strip()
        for line in text.splitlines()
        if TASK_CUES.search(line) and len(line.split()) <= 55
    ]
    cues = " ".join(dict.fromkeys(cue_lines))[:1600]
    return (
        " ".join(words[:150])
        + f"\n[OMITTED BODY: {max(0, len(words) - 300)} WORDS]\n"
        + cues
        + "\n"
        + " ".join(words[-150:])
    ).strip()


def main() -> None:
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("input_json")
    args = parser.parse_args()
    model_dir = Path(args.model_dir)
    texts = json.loads(Path(args.input_json).read_text(encoding="utf-8"))

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_dir / "model.onnx"),
        providers=["CPUExecutionProvider"],
        sess_options=options,
    )
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    encodings = tokenizer.encode_batch([instruction_view(text) for text in texts])
    max_len = max(len(encoding.ids) for encoding in encodings)

    def padded(values: list[int]) -> list[int]:
        return values + [0] * (max_len - len(values))

    names = {item.name for item in session.get_inputs()}
    feed = {
        "input_ids": np.asarray([padded(item.ids) for item in encodings], dtype=np.int64),
        "attention_mask": np.asarray([padded(item.attention_mask) for item in encodings], dtype=np.int64),
        "token_type_ids": np.asarray([padded(item.type_ids) for item in encodings], dtype=np.int64),
    }
    feed = {name: value for name, value in feed.items() if name in names}
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    id2label = {int(key): value for key, value in config["id2label"].items()}
    calibration = model_dir / "calibration.json"
    temperature = 1.0
    if calibration.is_file():
        temperature = float(json.loads(calibration.read_text(encoding="utf-8"))["temperature"])
    logits = session.run(None, feed)[0] / max(temperature, 1e-6)
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)

    results = []
    for row in probabilities:
        order = np.argsort(row)[::-1]
        top1, top2 = int(order[0]), int(order[1])
        results.append(
            {
                "category": id2label[top1],
                "confidence": float(row[top1]),
                "margin": float(row[top1] - row[top2]),
                "second_category": id2label[top2],
                "second_confidence": float(row[top2]),
            }
        )
    print(json.dumps(results))


if __name__ == "__main__":
    main()
