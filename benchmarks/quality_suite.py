"""Small, independent RAG quality smoke suite for local and Kaggle runs.

The fixtures are synthetic. Keyword coverage is a diagnostic, not factual accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import statistics
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from src.backend_factory import create_ollama_backend, create_transformers_backend
from src.config import LegalRAGConfig
from src.pipeline import COVTRISRAG
from src.retriever import HybridDualPolarityRetriever, LegalChunk


ROOT = Path(__file__).resolve().parents[1]

# Original, synthetic passages intended only for a quick regression check.
PASSAGES = [
    (
        "garden",
        "Garden study",
        "In a six-week comparison of twelve plots, compost plots retained more water than ordinary soil.",
    ),
    (
        "library",
        "Library plan",
        "The library proposes longer weekday hours. Two additional staff are budgeted. A three-month trial will measure attendance.",
    ),
    (
        "moon",
        "Moon phases",
        "The Moon's phases occur as the portion of its sunlit half visible from Earth changes over its orbit.",
    ),
    (
        "bread",
        "Bread recipe",
        "For this loaf, mix flour, water, yeast and salt. Let the dough rise until doubled, then bake for 35 minutes.",
    ),
    (
        "music",
        "Music notation",
        "A quarter note has one quarter the duration of a whole note. In 4/4 time, four quarter notes fill a bar.",
    ),
    (
        "rail",
        "Rail timetable",
        "The weekday train leaves Elm Station at 08:10 and arrives at Harbor Station at 08:45. Weekend times are not listed.",
    ),
    (
        "map",
        "Map scale",
        "On a 1:50,000 map, one centimeter represents 500 meters on the ground.",
    ),
    (
        "solar",
        "Solar panels",
        "A photovoltaic panel converts sunlight into electricity. An inverter can convert direct current into alternating current.",
    ),
]


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    relevant: tuple[str, ...]
    answer_terms: tuple[str, ...]
    decision: str = "ANSWER"


CASES = [
    Case(
        "garden_exact",
        "How long did the garden study last and which plots retained more water?",
        ("garden",),
        ("six", "compost"),
    ),
    Case(
        "library_detail",
        "How many additional staff are budgeted for the library trial?",
        ("library",),
        ("two",),
    ),
    Case(
        "moon_paraphrase",
        "Why does the Moon appear to change shape during its orbit?",
        ("moon",),
        ("sunlit", "earth"),
    ),
    Case(
        "bread_steps",
        "What goes into the loaf and how long does it bake?",
        ("bread",),
        ("flour", "yeast", "35"),
    ),
    Case(
        "music_units",
        "How many quarter notes fill a bar in 4/4 time?",
        ("music",),
        ("four",),
    ),
    Case(
        "rail_missing",
        "What time does the train leave Elm Station on weekends?",
        (),
        (),
        "ABSTAIN",
    ),
    Case(
        "map_scale",
        "How far does one centimeter represent on a 1:50,000 map?",
        ("map",),
        ("500",),
    ),
    Case(
        "solar_parts",
        "What does a photovoltaic panel do, and what does an inverter do?",
        ("solar",),
        ("electricity", "alternating"),
    ),
    Case(
        "two_sources",
        "How long are the garden study and the library trial?",
        ("garden", "library"),
        ("six", "three"),
    ),
    Case(
        "unknown_topic",
        "What is the depth of Lake Emerald in the northern mountains?",
        (),
        (),
        "ABSTAIN",
    ),
]


def term_coverage(answer: str, terms: tuple[str, ...]) -> float | None:
    """Literal term coverage, accepting common digit/word variants."""
    if not terms:
        return None
    variants = {
        "two": ("two", "2"),
        "three": ("three", "3"),
        "four": ("four", "4"),
        "six": ("six", "6"),
    }
    text = answer.lower()
    return sum(
        any(
            re.search(r"\b" + re.escape(v) + r"\b", text)
            for v in variants.get(term, (term,))
        )
        for term in terms
    ) / len(terms)


def citation_recall(answer: str, relevant: tuple[str, ...]) -> float | None:
    """Fraction of expected passage IDs explicitly cited in the answer."""
    if not relevant:
        return None
    cited = set(re.findall(r"\[([A-Za-z0-9_-]+)(?:\s*\||\])", answer))
    return len(cited & set(relevant)) / len(relevant)


def summarize(rows: list[dict]) -> dict:
    recalls = [
        r["retrieval_recall"] for r in rows if r.get("retrieval_recall") is not None
    ]
    coverage = [r["term_coverage"] for r in rows if r.get("term_coverage") is not None]
    citations = [
        r["citation_recall"] for r in rows if r.get("citation_recall") is not None
    ]
    latencies = sorted(r["elapsed_seconds"] for r in rows if "elapsed_seconds" in r)
    decisions = [
        r["decision_correct"] for r in rows if r.get("decision_correct") is not None
    ]
    return {
        "cases": len(rows),
        "errors": sum("error" in r for r in rows),
        "retrieval_recall_n": len(recalls),
        "retrieval_recall_mean": statistics.mean(recalls) if recalls else None,
        "term_coverage_n": len(coverage),
        "term_coverage_mean": statistics.mean(coverage) if coverage else None,
        "citation_recall_n": len(citations),
        "citation_recall_mean": statistics.mean(citations) if citations else None,
        "decision_n": len(decisions),
        "decision_accuracy": sum(decisions) / len(decisions) if decisions else None,
        "decision_accuracy_all_attempts": sum(decisions) / len(rows)
        if decisions and rows
        else None,
        "latency_p50_seconds": statistics.median(latencies) if latencies else None,
        "latency_p95_seconds": latencies[max(0, (95 * len(latencies) + 99) // 100 - 1)]
        if latencies
        else None,
        "limitations": "Synthetic smoke cases. Term coverage is lexical, not factual accuracy. "
        "Decision accuracy uses authored labels and does not assess individual claims.",
    }


def fingerprint(settings: dict, cases: list[Case]) -> str:
    files = ["benchmarks/quality_suite.py", "pyproject.toml"]
    files += sorted(
        path.relative_to(ROOT).as_posix() for path in (ROOT / "src").rglob("*.py")
    )
    hashes = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files
    }
    payload = {
        "settings": settings,
        "cases": [asdict(c) for c in cases],
        "passages": PASSAGES,
        "source_hashes": hashes,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_checkpoint(path: Path) -> list[dict]:
    """Recover an interrupted final JSONL write while preserving the partial tail."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    rows = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict) or "id" not in record:
                raise ValueError("Checkpoint record is missing its case ID")
            rows.append(record)
        except json.JSONDecodeError as exc:
            if index != len(lines) - 1 or line.endswith(("\n", "\r")):
                raise ValueError(
                    "Checkpoint contains a damaged complete record"
                ) from exc
            with path.with_suffix(".incomplete-tail.txt").open(
                "a", encoding="utf-8"
            ) as backup:
                backup.write(line + "\n")
            lines = lines[:index]
            break
    if lines and not lines[-1].endswith(("\n", "\r")):
        lines[-1] += "\n"
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(lines), encoding="utf-8")
    temporary.replace(path)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("ollama", "transformers"), default="ollama"
    )
    parser.add_argument("--mode", choices=("retrieval", "rag"), default="rag")
    parser.add_argument("--chat-model")
    parser.add_argument("--embed-model")
    parser.add_argument(
        "--cases", type=int, default=len(CASES), help="Run the first N cases"
    )
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.cases <= len(CASES):
        parser.error(f"--cases must be between 1 and {len(CASES)}")
    if args.resume and not args.run_dir:
        parser.error("--resume requires --run-dir")
    cfg = LegalRAGConfig.from_env(ROOT / ".env")
    chat = args.chat_model or (
        cfg.chat_model if args.backend == "ollama" else "Qwen/Qwen3-4B-Instruct-2507"
    )
    embed = args.embed_model or (
        cfg.embed_model
        if args.backend == "ollama"
        else "sentence-transformers/all-MiniLM-L6-v2"
    )
    cfg = replace(cfg, chat_model=chat, embed_model=embed, enable_web_fallback=False)
    cases = CASES[: args.cases]
    settings = {
        "backend": args.backend,
        "mode": args.mode,
        "chat_model": chat,
        "embed_model": embed,
        "seed": args.seed,
        "cases": args.cases,
        "config": {
            k: getattr(cfg, k)
            for k in (
                "temperature",
                "max_tokens",
                "num_ctx",
                "rrf_k",
                "top_k_support",
                "top_k_falsify",
                "min_retrieval_score",
            )
        },
    }
    digest = fingerprint(settings, cases)
    run_dir = args.run_dir or ROOT / "eval" / "runs" / (
        "quality_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    records_path = run_dir / "results.jsonl"
    rows: list[dict] = []
    if args.resume:
        if (
            not manifest_path.exists()
            or json.loads(manifest_path.read_text(encoding="utf-8")).get("fingerprint")
            != digest
        ):
            parser.error(
                "Run fingerprint differs or manifest is missing; use a new run directory"
            )
        try:
            rows = load_checkpoint(records_path)
        except ValueError as exc:
            parser.error(str(exc))
        if [r["id"] for r in rows] != [c.id for c in cases[: len(rows)]]:
            parser.error("Checkpoint case order does not match this run")
    else:
        if manifest_path.exists() or records_path.exists():
            parser.error(
                "Run directory already contains results; use --resume or a new directory"
            )
        manifest_path.write_text(
            json.dumps(
                {
                    "fingerprint": digest,
                    "settings": settings,
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    backend = (
        create_ollama_backend(cfg)
        if args.backend == "ollama"
        else create_transformers_backend(cfg, chat, embed, seed=args.seed)
    )
    chunks = [
        LegalChunk(id_, "Synthetic " + id_, title, "rule", text)
        for id_, title, text in PASSAGES
    ]
    retriever = HybridDualPolarityRetriever(chunks, backend, rrf_k=cfg.rrf_k)
    engine = COVTRISRAG(retriever, backend, cfg)
    for case in cases[len(rows) :]:
        start = time.perf_counter()
        row: dict = {"id": case.id, "question": case.question}
        try:
            hits = retriever.retrieve_single(case.question, top_k=cfg.top_k_support)
            ids = [hit.chunk.chunk_id for hit in hits]
            row["retrieved_ids"] = ids
            row["retrieval_recall"] = (
                len(set(ids) & set(case.relevant)) / len(case.relevant)
                if case.relevant
                else None
            )
            row["decision_correct"] = None
            row["term_coverage"] = None
            row["citation_recall"] = None
            if args.mode == "rag":
                result = engine.run(
                    case.question, use_web_fallback=False, assistant_fallback=False
                )
                row.update(
                    decision=result.decision,
                    answer=result.answer,
                    decision_correct=result.decision == case.decision,
                    term_coverage=term_coverage(result.answer, case.answer_terms),
                    citation_recall=citation_recall(result.answer, case.relevant),
                )
        except Exception as exc:
            row["error"] = type(exc).__name__ + ": " + str(exc)
        row["elapsed_seconds"] = round(time.perf_counter() - start, 3)
        with records_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows.append(row)
        print(case.id, "ERROR" if "error" in row else "done", flush=True)
    summary = summarize(rows)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("Output:", run_dir)
    if summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
