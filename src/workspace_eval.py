"""Small reproducible workspace evaluation. Keyword coverage is a proxy, not factual grading."""
from __future__ import annotations

import argparse
import json
import statistics
import time
import tracemalloc
from pathlib import Path

from src.config import LegalRAGConfig
from src.llm_client import MockLLMClient, OllamaClient
from src.pipeline import COVTRISRAG
from src.retriever import HybridDualPolarityRetriever, LegalChunk

CASES = [
    ("What is your name?", "assistant_chat", ["COVTRIS"]),
    ("Calculate 23 * 45", "assistant_chat", ["1035"]),
    ("Hi whats up", "assistant_chat", []),
    ("Explain how compost helps garden soil", "base_corpus", ["compost", "soil"]),
    ("What are Newton's three laws of motion?", "model_knowledge", ["force", "motion"]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["mock", "ollama"], default="mock")
    parser.add_argument("--cases", type=int, default=len(CASES))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    backend = OllamaClient() if args.backend == "ollama" else MockLLMClient()
    chunks = [LegalChunk("garden", "1", "Garden soil", "rule",
                         "Compost helps garden soil by adding organic matter and retaining moisture.")]
    retriever = HybridDualPolarityRetriever(chunks, backend)
    rag = COVTRISRAG(retriever, backend, LegalRAGConfig(), enable_decomposition=False)
    results = []
    tracemalloc.start()
    for question, expected_tier, terms in CASES[:max(1, args.cases)]:
        start = time.perf_counter()
        events = list(rag.run_stream(question, assistant_fallback=True, use_web_fallback=False))
        answer = next((e["answer"] for e in events if e["type"] == "final_answer"), "")
        tier = next((e["source_tier"] for e in events if e["type"] == "done"), "")
        results.append({"question": question, "tier": tier, "expected_tier": expected_tier,
                        "route_match": tier == expected_tier,
                        "keyword_coverage": sum(t.lower() in answer.lower() for t in terms) / len(terms) if terms else None,
                        "seconds": round(time.perf_counter() - start, 3)})
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    report = {"backend": args.backend, "cases": results,
              "route_match_rate": statistics.mean(r["route_match"] for r in results),
              "median_seconds": statistics.median(r["seconds"] for r in results),
              "peak_python_bytes": peak,
              "note": "Keyword coverage is not factual accuracy. Memory excludes Ollama and native allocations."}
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
