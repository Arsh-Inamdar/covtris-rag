"""Reproducible environment setup & pre-warming for TraditionalRAG, BaselineRAG, and COVTRIS-RAG."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.run_eval import build_deterministic_mock_backend
from src.config import LegalRAGConfig
from src.llm_client import LLMBackend, OllamaClient
from src.pipeline import BaselineHybridRAG, COVTRISRAG, TraditionalDenseRAG
from src.retriever import HybridDualPolarityRetriever, load_legal_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup and verify fair 3-system RAG benchmark environment.")
    parser.add_argument("--mode", choices=["mock", "ollama"], default="ollama")
    parser.add_argument("--dataset", choices=["multidomain", "gdpr", "v2"], default="multidomain")
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--embed-model", default="nomic-embed-text:latest")
    parser.add_argument("--num-ctx", type=int, default=1536)
    parser.add_argument("--smoke-test", action="store_true", help="Run 1-query smoke check on all 3 systems")
    args = parser.parse_args()

    config = LegalRAGConfig(
        chat_model=args.model,
        embed_model=args.embed_model,
        num_ctx=args.num_ctx,
    )

    if args.dataset == "v2":
        corpus_file = PROJECT_ROOT / "data" / "corpus_v2.json"
        eval_file = PROJECT_ROOT / "data" / "eval_v2.json"
        cache_file = PROJECT_ROOT / "data" / ".embed_cache_v2.json"
    elif args.dataset == "multidomain":
        corpus_file = PROJECT_ROOT / "data" / "multidomain_corpus.json"
        eval_file = PROJECT_ROOT / "data" / "eval_multidomain.json"
        cache_file = PROJECT_ROOT / "data" / ".embed_cache_multidomain.json"
    else:
        corpus_file = PROJECT_ROOT / "data" / "sample_gdpr.json"
        eval_file = PROJECT_ROOT / "data" / "eval_benchmark.json"
        cache_file = PROJECT_ROOT / config.embedding_cache_path

    chunks = load_legal_corpus(corpus_file)
    cases = json.loads(eval_file.read_text(encoding="utf-8"))

    print(f"[1/4] Python: {platform.python_version()} ({sys.executable})", flush=True)
    print(f"[2/4] Dataset: {args.dataset} ({len(chunks)} corpus chunks, {len(cases)} eval cases)", flush=True)

    backend: LLMBackend
    available_models = []
    cache_path: str | None = None
    if args.mode == "ollama":
        client = OllamaClient(
            base_url=config.ollama_base_url,
            chat_model=config.chat_model,
            embed_model=config.embed_model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            num_ctx=config.num_ctx,
            keep_alive=config.ollama_keep_alive,
            disable_thinking=config.disable_thinking,
            timeout_sec=config.request_timeout_sec,
        )
        available_models = client.ping()
        print(f"[3/4] Ollama online. Models available: {', '.join(available_models)}", flush=True)
        if config.chat_model not in available_models:
            print(f"  WARNING: chat_model '{config.chat_model}' not found in `ollama list`.", flush=True)
        if config.embed_model not in available_models:
            print(f"  WARNING: embed_model '{config.embed_model}' not found in `ollama list`.", flush=True)
        backend = client
        cache_path = str(cache_file)
    else:
        print("[3/4] Running in offline deterministic mock mode.", flush=True)
        backend = build_deterministic_mock_backend()

    print("[4/4] Building & caching shared vector + BM25 index for Traditional, Baseline, and COVTRIS-RAG...", flush=True)
    retriever = HybridDualPolarityRetriever(
        chunks=chunks,
        embedder=backend,
        rrf_k=config.rrf_k,
        cache_path=cache_path,
    )
    embed_dim = len(retriever._embeddings[0]) if retriever._embeddings else 0

    traditional = TraditionalDenseRAG(retriever=retriever, llm=backend, top_k=config.top_k_support)
    baseline = BaselineHybridRAG(retriever=retriever, llm=backend, top_k=config.top_k_support)
    covtris = COVTRISRAG(retriever=retriever, llm=backend, config=config, enable_falsify=True)

    smoke_results = {}
    if args.smoke_test and cases:
        sample = cases[0]
        print(f"Running 1-case smoke test across all 3 systems on '{sample['id']}'...", flush=True)
        for label, runner in [("TraditionalRAG", traditional), ("BaselineRAG", baseline), ("COVTRIS-RAG", covtris)]:
            res = (
                runner.run(sample["query"], use_web_fallback=False)
                if isinstance(runner, COVTRISRAG)
                else runner.run(sample["query"])
            )
            smoke_results[label] = {
                "decision": res.decision,
                "latency_ms": round(res.latency_ms, 1),
                "evidence_ids": res.evidence_ids,
            }
            print(f"  - {label:<16} decision={res.decision:<14} time={res.latency_ms/1000:.2f}s", flush=True)

    manifest = {
        "python_version": platform.python_version(),
        "mode": args.mode,
        "dataset": args.dataset,
        "corpus_chunks": len(chunks),
        "eval_cases": len(cases),
        "chat_model": config.chat_model,
        "embed_model": config.embed_model,
        "embed_dim": embed_dim,
        "num_ctx": config.num_ctx,
        "temperature": config.temperature,
        "systems": ["TraditionalRAG", "BaselineRAG", "COVTRIS-RAG"],
        "smoke_test": smoke_results,
    }
    manifest_path = PROJECT_ROOT / "eval" / "env_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nEnvironment ready! Saved manifest to eval/env_manifest.json")


if __name__ == "__main__":
    main()
