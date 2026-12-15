"""Zero-GPU diagnostic CLI to test FreeWebFallback endpoints and save a shareable report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.decomposer import fallback_keywords
from src.web_fallback import FreeWebFallback


DEFAULT_QUERIES = [
    "California Consumer Privacy Act consumer rights",
    "AI safety regulation 2026",
    "CRISPR gene editing clinical trials",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose free web fallback endpoints.")
    parser.add_argument("--query", default="", help="Custom query to test (omit to run 3 sample queries)")
    parser.add_argument("--timeout", type=int, default=8)
    args = parser.parse_args()

    queries = [args.query] if args.query.strip() else DEFAULT_QUERIES
    fb = FreeWebFallback(timeout_sec=args.timeout, max_results=5)
    reports = []

    for q in queries:
        kw = fallback_keywords(q)
        print(f"\n=== Web Fallback Check: '{q}' (keywords: '{kw}') ===")
        evidence, urls, report = fb.search_with_report(kw)
        for tr in report.traces:
            err_note = f" | err={tr.error}" if tr.error else ""
            print(
                f"  - {tr.provider:<16} status={tr.status:<6} hits={tr.results_count} "
                f"time={tr.latency_ms:.1f}ms{err_note}"
            )
        for ev in evidence:
            print(f"    -> [{ev.chunk.chunk_id}] {ev.chunk.article}: {ev.chunk.title} ({urls.get(ev.chunk.chunk_id, '')})")
        reports.append(
            {
                "query": q,
                "keywords": kw,
                "report": report.to_dict(),
                "hits": [
                    {
                        "chunk_id": ev.chunk.chunk_id,
                        "article": ev.chunk.article,
                        "title": ev.chunk.title,
                        "url": urls.get(ev.chunk.chunk_id, ""),
                        "snippet": ev.chunk.text[:220],
                    }
                    for ev in evidence
                ],
            }
        )

    out_path = PROJECT_ROOT / "eval" / "web_fallback_report.json"
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print("\nSaved diagnostic report to eval/web_fallback_report.json")


if __name__ == "__main__":
    main()
