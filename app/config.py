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
    model_path: Path
    classifier_dir: Path
    llama_server_path: Path
    llama_url: str
    manage_llama: bool
    context_size: int
    threads: int
    model_startup_timeout: float
    remote_budget: int
    runtime_budget: float
    repair_deadline: float
    local_deadline: float
    remote_deadline: float
    finalize_deadline: float
    fireworks_api_key: str
    fireworks_base_url: str
    allowed_models: tuple[str, ...]
    fake_classifier: bool

    @classmethod
    def from_env(cls) -> "Settings":
        allowed = tuple(
            item.strip()
            for item in os.getenv("ALLOWED_MODELS", "").split(",")
            if item.strip()
        )
        return cls(
            input_path=Path(os.getenv("INPUT_PATH", "/input/tasks.json")),
            output_path=Path(os.getenv("OUTPUT_PATH", "/output/results.json")),
            model_path=Path(os.getenv("MODEL_PATH", "/opt/optimus/models/model.gguf")),
            classifier_dir=Path(
                os.getenv("CLASSIFIER_DIR", "/opt/optimus/assets/classifier")
            ),
            llama_server_path=Path(
                os.getenv("LLAMA_SERVER_PATH", "/opt/optimus/bin/llama-server")
            ),
            llama_url=os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8089").rstrip("/"),
            manage_llama=_bool("MANAGE_LLAMA_SERVER", True),
            context_size=int(os.getenv("CONTEXT_SIZE", "2048")),
            threads=max(1, int(os.getenv("LLAMA_THREADS", "2"))),
            model_startup_timeout=float(os.getenv("MODEL_STARTUP_TIMEOUT", "180")),
            remote_budget=max(0, min(3, int(os.getenv("REMOTE_BUDGET", "0")))),
            runtime_budget=float(os.getenv("RUNTIME_BUDGET_SECONDS", "585")),
            repair_deadline=float(os.getenv("REPAIR_DEADLINE_SECONDS", "390")),
            local_deadline=float(os.getenv("LOCAL_DEADLINE_SECONDS", "520")),
            remote_deadline=float(os.getenv("REMOTE_DEADLINE_SECONDS", "530")),
            finalize_deadline=float(os.getenv("FINALIZE_DEADLINE_SECONDS", "545")),
            fireworks_api_key=os.getenv("FIREWORKS_API_KEY", ""),
            fireworks_base_url=os.getenv("FIREWORKS_BASE_URL", ""),
            allowed_models=allowed,
            fake_classifier=_bool("USE_FAKE_CLASSIFIER", False),
        )

    @property
    def fireworks_available(self) -> bool:
        return bool(
            self.remote_budget
            and self.fireworks_api_key
            and self.fireworks_base_url
            and self.allowed_models
        )
