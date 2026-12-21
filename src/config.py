"""Configuration and environment loader for COVTRIS-RAG."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv_file(env_path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE pairs from .env without requiring external dependencies."""
    path = Path(env_path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _env_str(key: str, default: str) -> str:
    raw = os.environ.get(key, "").strip()
    return raw if raw else default


@dataclass(frozen=True)
class LegalRAGConfig:
    """Runtime configuration tailored for local Ollama or OpenAI-compatible client hosts."""

    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "qwen3:4b"
    embed_model: str = "nomic-embed-text:latest"
    temperature: float = 0.0
    max_tokens: int = 768
    max_output_tokens_limit: int = 4096
    strict_token_cap: bool = False
    json_max_tokens: int = 512
    num_ctx: int = 2048
    max_num_ctx_limit: int = 8192
    ollama_keep_alive: str = "10m"
    disable_thinking: bool = True
    request_timeout_sec: int = 300

    # Retrieval & web fallback settings
    top_k_support: int = 4
    top_k_falsify: int = 4
    rrf_k: int = 60
    min_retrieval_score: float = 0.015
    enable_web_fallback: bool = True
    web_fallback_max_results: int = 6
    web_fallback_timeout_sec: int = 8

    # Vector Database & PDF store settings (generous laptop/server defaults)
    vector_db_backend: str = "qdrant"  # "qdrant" or "sqlite"
    qdrant_path: str = "data/qdrant_db"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    pdf_db_path: str = "data/vector_store.db"
    chat_db_path: str = "data/chat_history.db"
    database_url: str = ""  # Optional postgresql://... URL (defaults to SQLite + Qdrant)
    max_pdf_size_mb: int = 50
    max_pdf_pages: int = 500
    max_pdf_chunks: int = 2500
    pdf_chunk_chars: int = 1000
    pdf_chunk_overlap: int = 180

    # Verification & format checking settings
    enable_counterfactual_check: bool = True
    enable_claim_audit: bool = True
    enable_general_answer_review: bool = True
    enable_languagetool_plugin: bool = False
    embedding_cache_path: str = "data/.embed_cache.json"

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> "LegalRAGConfig":
        load_dotenv_file(env_file)
        return cls(
            ollama_base_url=_env_str("OLLAMA_BASE_URL", cls.ollama_base_url),
            chat_model=_env_str("CHAT_MODEL", cls.chat_model),
            embed_model=_env_str("EMBED_MODEL", cls.embed_model),
            temperature=_env_float("TEMPERATURE", cls.temperature),
            num_ctx=_env_int("NUM_CTX", cls.num_ctx),
            max_tokens=_env_int("MAX_TOKENS", cls.max_tokens),
            max_output_tokens_limit=_env_int("MAX_OUTPUT_TOKENS_LIMIT", cls.max_output_tokens_limit),
            strict_token_cap=_env_bool("STRICT_TOKEN_CAP", cls.strict_token_cap),
            enable_general_answer_review=_env_bool("ENABLE_GENERAL_ANSWER_REVIEW", cls.enable_general_answer_review),
            json_max_tokens=_env_int("JSON_MAX_TOKENS", cls.json_max_tokens),
            max_num_ctx_limit=_env_int("MAX_NUM_CTX_LIMIT", cls.max_num_ctx_limit),
            ollama_keep_alive=_env_str("OLLAMA_KEEP_ALIVE", cls.ollama_keep_alive),
            disable_thinking=_env_bool("DISABLE_THINKING", cls.disable_thinking),
            request_timeout_sec=_env_int("REQUEST_TIMEOUT_SEC", cls.request_timeout_sec),
            web_fallback_timeout_sec=_env_int("WEB_FALLBACK_TIMEOUT_SEC", cls.web_fallback_timeout_sec),
            vector_db_backend=_env_str("VECTOR_DB_BACKEND", cls.vector_db_backend),
            qdrant_path=_env_str("QDRANT_PATH", cls.qdrant_path),
            qdrant_url=_env_str("QDRANT_URL", cls.qdrant_url),
            qdrant_api_key=_env_str("QDRANT_API_KEY", cls.qdrant_api_key),
            pdf_db_path=_env_str("PDF_DB_PATH", cls.pdf_db_path),
            chat_db_path=_env_str("CHAT_DB_PATH", cls.chat_db_path),
            database_url=_env_str("DATABASE_URL", cls.database_url),
            enable_languagetool_plugin=_env_bool(
                "ENABLE_LANGUAGETOOL_PLUGIN",
                _env_bool("ENABLE_LANGUATOOL_PLUGIN", cls.enable_languagetool_plugin),
            ),
            max_pdf_size_mb=_env_int("MAX_PDF_SIZE_MB", cls.max_pdf_size_mb),
            max_pdf_pages=_env_int("MAX_PDF_PAGES", cls.max_pdf_pages),
            max_pdf_chunks=_env_int("MAX_PDF_CHUNKS", cls.max_pdf_chunks),
        )
