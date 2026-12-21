"""Universal client-host launcher & CLI runner for COVTRIS-RAG."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import LegalRAGConfig
from src.backend_factory import (
    DEFAULT_HF_CHAT_MODEL,
    DEFAULT_HF_EMBED_MODEL,
    create_ollama_backend,
    create_transformers_backend,
)
from src.llm_client import LLMBackend, OllamaClient
from src.pdf_store import SQLitePDFVectorStore
from src.pipeline import COVTRISRAG, format_source_attribution
from src.retriever import HybridDualPolarityRetriever, load_legal_corpus
from src.web_ui import main as web_main


def run_single_cli_query(
    query: str,
    model: str = "",
    web_fallback: bool = False,
    assistant_fallback: bool = False,
    max_tokens: int = 0,
    strict_token_cap: bool = False,
    num_ctx: int = 0,
) -> None:
    cfg = LegalRAGConfig.from_env(ROOT / ".env")
    overrides: dict = {}
    if model:
        overrides["chat_model"] = model
    if max_tokens > 0:
        overrides["max_tokens"] = max_tokens
    if strict_token_cap:
        overrides["strict_token_cap"] = True
    if num_ctx > 0:
        overrides["num_ctx"] = num_ctx
    if overrides:
        cfg = replace(cfg, **overrides)
    mode = os.environ.get("LLM_MODE", "ollama").strip().lower()
    if mode == "transformers":
        hf_chat_model = os.environ.get("HF_CHAT_MODEL") or (
            cfg.chat_model if "/" in cfg.chat_model else DEFAULT_HF_CHAT_MODEL
        )
        hf_embed_model = os.environ.get("HF_EMBED_MODEL") or (
            cfg.embed_model if "/" in cfg.embed_model else DEFAULT_HF_EMBED_MODEL
        )
        client: LLMBackend = create_transformers_backend(
            cfg,
            chat_model=(model or hf_chat_model),
            embed_model=hf_embed_model,
        )
    else:
        client = create_ollama_backend(
            cfg,
            chat_model=cfg.chat_model,
            embed_model=cfg.embed_model,
            client_cls=OllamaClient,
        )
        client.ping()
    chunks = load_legal_corpus(ROOT / "data" / "multidomain_corpus.json")
    retriever = HybridDualPolarityRetriever(
        chunks=chunks,
        embedder=client,
        rrf_k=cfg.rrf_k,
        cache_path=str(ROOT / "data" / ".embed_cache_multidomain.json"),
    )
    pdf_store = SQLitePDFVectorStore(
        db_path=ROOT / cfg.pdf_db_path,
        embedder=client,
        max_size_mb=cfg.max_pdf_size_mb,
        max_pages=cfg.max_pdf_pages,
        max_chunks=cfg.max_pdf_chunks,
        chunk_chars=cfg.pdf_chunk_chars,
        chunk_overlap=cfg.pdf_chunk_overlap,
        rrf_k=cfg.rrf_k,
        vector_db_backend=cfg.vector_db_backend,
        qdrant_path=ROOT / cfg.qdrant_path,
        qdrant_url=cfg.qdrant_url,
        qdrant_api_key=cfg.qdrant_api_key,
    )
    try:
        engine = COVTRISRAG(retriever=retriever, llm=client, config=cfg, pdf_store=pdf_store)
        res = engine.run(
            query,
            use_web_fallback=web_fallback,
            assistant_fallback=assistant_fallback,
        )
        label = res.source_label or format_source_attribution(
            res.source_tier, res.decision, res.evidence_ids, used_web=res.used_web_fallback
        )
        print(f"\n[Decision: {res.decision} | Source: {res.source_tier} | Attribution: {label} | {res.latency_ms/1000:.2f}s]")
        print("\n=== Final Answer ===")
        print(res.answer)
        if res.evidence_ids:
            print("\n=== Sources ===")
            for eid in res.evidence_ids:
                url = res.web_urls.get(eid, "")
                print(f" - [{eid}]" + (f" ({url})" if url else ""))
    finally:
        pdf_store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="COVTRIS-RAG Strict Evidence-Grounded Client Launcher")
    parser.add_argument("--query", default="", help="Run a single CLI query instead of launching Web UI")
    parser.add_argument("--model", default="", help="Override chat model (e.g., qwen3:4b, qwen2.5:3b)")
    parser.add_argument("--web", action="store_true", help="Enable optional live open-web fallback for CLI query")
    parser.add_argument("--no-web", action="store_true", help="Disable live open-web fallback (default)")
    parser.add_argument("--strict", action="store_true", help="Require retrieved evidence only (default)")
    parser.add_argument(
        "--assistant-fallback",
        "--allow-open-chat",
        dest="assistant_fallback",
        action="store_true",
        help="Explicit opt-in: allow unverified model-memory fallback when retrieved evidence is missing",
    )
    parser.add_argument("--max-tokens", type=int, default=0, help="Override configured output token cap")
    parser.add_argument("--strict-token-cap", action="store_true", help="Enforce max-tokens as a hard generation cap")
    parser.add_argument("--num-ctx", type=int, default=0, help="Override configured context window size")
    args, remainder = parser.parse_known_args()

    if args.query.strip():
        run_single_cli_query(
            args.query.strip(),
            model=args.model,
            web_fallback=(args.web and not args.no_web),
            assistant_fallback=bool(args.assistant_fallback),
            max_tokens=args.max_tokens,
            strict_token_cap=bool(args.strict_token_cap),
            num_ctx=args.num_ctx,
        )
        return

    sys.argv = [sys.argv[0], *remainder]
    if args.model:
        sys.argv.extend(["--model", args.model])
    web_main()


if __name__ == "__main__":
    main()
