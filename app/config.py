from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    input_path: Path
    output_path: Path
    attempts_path: Path | None
    qwen_model_path: Path
    deepseek_model_path: Path
    classifier_dir: Path
    llama_server_path: Path
    llama_url: str
    manage_llama: bool
    qwen_context_size: int
    deepseek_context_size: int
    threads: int
    batch_size: int
    ubatch_size: int
    kv_cache_type: str
    startup_poll_interval: float
    model_startup_timeout: float
    remote_budget: int
    runtime_budget: float
    deepseek_phase_deadline: float
    repair_deadline: float
    local_deadline: float
    remote_deadline: float
    finalize_deadline: float
    fireworks_api_key: str
    fireworks_base_url: str
    allowed_models: tuple[str, ...]
    fake_classifier: bool
    deepseek_categories: frozenset[str]

    @classmethod
    def from_env(cls) -> "Settings":
        allowed = tuple(
            item.strip()
            for item in os.getenv("ALLOWED_MODELS", "").split(",")
            if item.strip()
        )
        attempts_value = os.getenv("ATTEMPTS_PATH", "").strip()
        deepseek_categories = frozenset(
            item.strip().lower()
            for item in os.getenv("DEEPSEEK_CATEGORIES", "math,logic").split(",")
            if item.strip()
        )
        return cls(
            input_path=Path(os.getenv("INPUT_PATH", "/input/tasks.json")),
            output_path=Path(os.getenv("OUTPUT_PATH", "/output/results.json")),
            attempts_path=Path(attempts_value) if attempts_value else None,
            qwen_model_path=Path(
                os.getenv("QWEN_MODEL_PATH", "/opt/optimus/models/qwen.gguf")
            ),
            deepseek_model_path=Path(
                os.getenv("DEEPSEEK_MODEL_PATH", "/opt/optimus/models/deepseek.gguf")
            ),
            classifier_dir=Path(
                os.getenv("CLASSIFIER_DIR", "/opt/optimus/assets/classifier")
            ),
            llama_server_path=Path(
                os.getenv("LLAMA_SERVER_PATH", "/opt/optimus/bin/llama-server")
            ),
            llama_url=os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8089").rstrip("/"),
            manage_llama=_bool("MANAGE_LLAMA_SERVER", True),
            qwen_context_size=int(os.getenv("QWEN_CONTEXT_SIZE", "2048")),
            deepseek_context_size=int(os.getenv("DEEPSEEK_CONTEXT_SIZE", "3072")),
            threads=max(1, int(os.getenv("LLAMA_THREADS", "2"))),
            batch_size=max(32, int(os.getenv("LLAMA_BATCH_SIZE", "512"))),
            ubatch_size=max(16, int(os.getenv("LLAMA_UBATCH_SIZE", "128"))),
            kv_cache_type=os.getenv("LLAMA_KV_CACHE_TYPE", "q8_0").strip() or "q8_0",
            startup_poll_interval=max(
                0.05, float(os.getenv("LLAMA_STARTUP_POLL_INTERVAL", "0.1"))
            ),
            model_startup_timeout=float(os.getenv("MODEL_STARTUP_TIMEOUT", "180")),
            # Local generations are unmetered in the challenge; remote output
            # tokens are the quantity being minimized. Remote use is therefore
            # opt-in rather than silently spending tokens when credentials exist.
            remote_budget=max(0, min(3, int(os.getenv("REMOTE_BUDGET", "0")))),
            runtime_budget=float(os.getenv("RUNTIME_BUDGET_SECONDS", "585")),
            deepseek_phase_deadline=float(os.getenv("DEEPSEEK_PHASE_DEADLINE_SECONDS", "270")),
            repair_deadline=float(os.getenv("REPAIR_DEADLINE_SECONDS", "485")),
            local_deadline=float(os.getenv("LOCAL_DEADLINE_SECONDS", "545")),
            remote_deadline=float(os.getenv("REMOTE_DEADLINE_SECONDS", "555")),
            finalize_deadline=float(os.getenv("FINALIZE_DEADLINE_SECONDS", "575")),
            fireworks_api_key=os.getenv("FIREWORKS_API_KEY", ""),
            fireworks_base_url=os.getenv("FIREWORKS_BASE_URL", ""),
            allowed_models=allowed,
            fake_classifier=_bool("USE_FAKE_CLASSIFIER", False),
            deepseek_categories=deepseek_categories,
        )

    @property
    def fireworks_available(self) -> bool:
        return bool(
            self.remote_budget
            and self.fireworks_api_key
            and self.fireworks_base_url
            and self.allowed_models
        )
