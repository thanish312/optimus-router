from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config import Settings


def inspect_gguf(path: Path) -> tuple[int, int]:
    """Return GGUF version and size, rejecting incomplete assets early."""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            header = handle.read(8)
    except OSError as exc:
        raise RuntimeError(f"cannot read model file {path}: {exc}") from exc
    if len(header) != 8 or header[:4] != b"GGUF":
        raise RuntimeError(f"invalid GGUF header in {path}")
    version = int.from_bytes(header[4:8], "little")
    if version not in {2, 3}:
        raise RuntimeError(f"unsupported GGUF version {version} in {path}")
    return version, size


def _post_json(url: str, payload: dict, headers: dict[str, str] | None = None, timeout: float = 45.0) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def chat_completion(
    base_url: str,
    system: str,
    user: str,
    max_tokens: int,
    *,
    model: str = "local",
    api_key: str = "",
    temperature: float = 0.0,
    timeout: float = 45.0,
    local_options: bool = True,
    json_schema: dict | None = None,
) -> tuple[str, str]:
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/v1/chat/completions"):
        if endpoint.endswith("/v1"):
            endpoint += "/chat/completions"
        else:
            endpoint += "/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "stream": False,
        }
    if local_options:
        payload["seed"] = 42
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if json_schema is not None:
        # llama.cpp's OpenAI-compatible endpoint accepts the schema directly
        # under response_format. The system prompt separately describes the
        # compact fields because the grammar itself is not visible to the model.
        payload["response_format"] = {
            "type": "json_object",
            "schema": json_schema,
        }
    response = _post_json(
        endpoint,
        payload,
        headers,
        timeout,
    )
    choice = response["choices"][0]
    content = choice.get("message", {}).get("content", "")
    return str(content), str(choice.get("finish_reason", ""))


def start_llama(settings: Settings) -> subprocess.Popen | None:
    if not settings.manage_llama:
        return None
    version, size = inspect_gguf(settings.model_path)
    command = [
        str(settings.llama_server_path),
        "-m",
        str(settings.model_path),
        "-t",
        str(settings.threads),
        "-tb",
        str(settings.threads),
        "-c",
        str(settings.context_size),
        "-b",
        "512",
        "-ub",
        "128",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-fa",
        "on",
        "-np",
        "1",
        "--no-webui",
        "--no-warmup",
        "--host",
        "127.0.0.1",
        "--port",
        settings.llama_url.rsplit(":", 1)[-1],
    ]
    print(
        f"[optimus] starting Qwen: size={size / 1024**3:.2f}GiB "
        f"gguf=v{version} context={settings.context_size}",
        file=sys.stderr,
    )
    return subprocess.Popen(command, stdout=sys.stderr, stderr=sys.stderr)


def wait_for_llama(settings: Settings, process: subprocess.Popen | None, timeout: float | None = None) -> None:
    timeout = settings.model_startup_timeout if timeout is None else timeout
    deadline = time.monotonic() + timeout
    health = settings.llama_url + "/health"
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {process.returncode}")
        try:
            with urllib.request.urlopen(health, timeout=2.0) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(0.1)
    raise TimeoutError("llama-server did not become healthy")


def stop_process(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=3)


def resolve_model(allowed: tuple[str, ...], category: str) -> str:
    if category in {"code_debug", "code_generation"}:
        preferences = ("kimi-k2p7-code", "minimax-m3", "gemma-4-31b-it")
    else:
        preferences = ("gemma-4-31b-it", "minimax-m3", "gemma-4-31b-it-nvfp4", "gemma-4-26b")
    for preferred in preferences:
        for model in allowed:
            if preferred.lower() in model.lower():
                return model
    if not allowed:
        raise RuntimeError("no allowed Fireworks model was supplied")
    return allowed[0]


def run_classifier(settings: Settings, prompts: list[str], work_dir: Path) -> list[dict | None]:
    if settings.fake_classifier:
        return [None] * len(prompts)
    required = ("model.onnx", "tokenizer.json", "config.json")
    if any(not (settings.classifier_dir / name).is_file() for name in required):
        print("[optimus] classifier assets missing; using rules only", file=sys.stderr)
        return [None] * len(prompts)
    input_path = work_dir / "classifier_input.json"
    input_path.write_text(json.dumps(prompts), encoding="utf-8")
    command = [
        sys.executable,
        "-m",
        "app.classifier_worker",
        str(settings.classifier_dir),
        str(input_path),
    ]
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=25)
        values = json.loads(completed.stdout)
        return values if len(values) == len(prompts) else [None] * len(prompts)
    except Exception as exc:
        print(f"[optimus] classifier failed; using rules only: {exc}", file=sys.stderr)
        return [None] * len(prompts)
