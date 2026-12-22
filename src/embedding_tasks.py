"""Task-aware input formatting for embedding models used by retrieval."""

from __future__ import annotations

import json
from typing import Literal, Sequence


EmbeddingTask = Literal["document", "query"]


def embedding_model_name(embedder: object) -> str:
    """Return a stable, human-readable model identifier when the backend exposes one."""
    for attribute in ("embed_model", "model_name", "model"):
        value = getattr(embedder, attribute, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return f"{type(embedder).__module__}.{type(embedder).__qualname__}"


def embedding_task_prefixes(embedder: object) -> tuple[str, str]:
    """Return document/query prefixes required by the configured embedding model."""
    model_name = embedding_model_name(embedder).casefold()
    if "nomic-embed-text" in model_name:
        return "search_document: ", "search_query: "
    return "", ""


def prepare_embedding_inputs(
    embedder: object,
    texts: Sequence[str],
    task: EmbeddingTask,
) -> list[str]:
    """Add the embedding task prefix, if the selected model requires one."""
    document_prefix, query_prefix = embedding_task_prefixes(embedder)
    prefix = document_prefix if task == "document" else query_prefix
    return [f"{prefix}{text}" for text in texts]


def embedding_format_signature(embedder: object) -> str:
    """Describe model, backend, and task formatting for persisted-vector migrations."""
    document_prefix, query_prefix = embedding_task_prefixes(embedder)
    return json.dumps(
        {
            "format_version": 1,
            "backend": f"{type(embedder).__module__}.{type(embedder).__qualname__}",
            "model": embedding_model_name(embedder),
            "document_prefix": document_prefix,
            "query_prefix": query_prefix,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
