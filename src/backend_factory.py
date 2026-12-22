"""Small factory for optional inference backends used by the app and benchmarks."""

from __future__ import annotations

import os

from src.config import LegalRAGConfig
from src.llm_client import LLMBackend, OllamaClient


DEFAULT_HF_CHAT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_HF_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return default


def create_transformers_backend(
    config: LegalRAGConfig,
    chat_model: str | None = None,
    embed_model: str | None = None,
    load_in_4bit: bool | None = None,
    seed: int = 42,
) -> LLMBackend:
    """Construct the optional Transformers backend from explicit args and HF_* env."""
    from src.backends.transformers_backend import TransformersBackend

    use_4bit = (
        _env_bool("HF_LOAD_IN_4BIT", False) if load_in_4bit is None else load_in_4bit
    )
    return TransformersBackend(
        chat_model=chat_model
        or os.environ.get("HF_CHAT_MODEL", config.chat_model or DEFAULT_HF_CHAT_MODEL),
        embed_model=embed_model
        or os.environ.get(
            "HF_EMBED_MODEL", config.embed_model or DEFAULT_HF_EMBED_MODEL
        ),
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        num_ctx=config.num_ctx,
        batch_size=int(os.environ.get("HF_BATCH_SIZE", "16")),
        embedding_max_length=int(os.environ.get("HF_EMBED_MAX_LENGTH", "512")),
        load_in_4bit=bool(use_4bit),
        seed=seed,
        local_files_only=_env_bool("HF_LOCAL_FILES_ONLY", False),
        trust_remote_code=_env_bool("HF_TRUST_REMOTE_CODE", False),
    )


def create_ollama_backend(
    config: LegalRAGConfig,
    chat_model: str | None = None,
    embed_model: str | None = None,
    client_cls=OllamaClient,
) -> OllamaClient:
    """Build the Ollama client; ``client_cls`` also supports app/test injection."""
    return client_cls(
        base_url=config.ollama_base_url,
        chat_model=chat_model or config.chat_model,
        embed_model=embed_model or config.embed_model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        num_ctx=config.num_ctx,
        keep_alive=config.ollama_keep_alive,
        disable_thinking=config.disable_thinking,
        timeout_sec=config.request_timeout_sec,
    )
