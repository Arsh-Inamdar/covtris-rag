"""Validate a new RAG evaluation corpus and its labeled questions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from benchmarks.grouped_splits import group_key, validate_cases

DECISIONS = {"ANSWER", "REFUTE_PREMISE", "ABSTAIN"}


def inspect_dataset(
    corpus_path: Path, cases_path: Path, *, allow_overlap: bool = False
) -> dict:
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(corpus, list) or not corpus:
        raise ValueError("Corpus must be a nonempty JSON array.")
    ids = set()
    for row in corpus:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(k), str) or not row[k].strip()
            for k in ("chunk_id", "article", "title", "text")
        ):
            raise ValueError(
                "Each passage needs nonempty chunk_id, article, title and text strings."
            )
        if row["chunk_id"] in ids:
            raise ValueError("Corpus chunk IDs must be unique.")
        ids.add(row["chunk_id"])
    validate_cases(cases)
    groups = defaultdict(set)
    for case in cases:
        if (
            not isinstance(case["id"], str)
            or not isinstance(case.get("query"), str)
            or not case["query"].strip()
        ):
            raise ValueError("Each case needs a string ID and a nonempty query.")
        if (
            case.get("split") not in {"val", "test"}
            or case.get("expected_decision") not in DECISIONS
        ):
            raise ValueError(
                "Each case needs a val/test split and a supported decision label."
            )
        refs = case.get("supporting_evidence")
        if not isinstance(refs, list) or any(
            not isinstance(ref, str) or ref not in ids for ref in refs
        ):
            raise ValueError(
                "supporting_evidence must contain existing corpus chunk IDs."
            )
        groups[group_key(case)].add(case["split"])
    overlap = sum(len(splits) > 1 for splits in groups.values())
    if overlap and not allow_overlap:
        raise ValueError(
            f"{overlap} declared question groups cross the split boundary."
        )
    if {c["split"] for c in cases} != {"val", "test"}:
        raise ValueError("Both validation and test cases are required.")
    return {
        "passages": len(corpus),
        "cases": len(cases),
        "groups": len(groups),
        "cross_split_groups": overlap,
        "splits": dict(Counter(c["split"] for c in cases)),
        "decisions": dict(Counter(c["expected_decision"] for c in cases)),
        "domains": dict(Counter(c["domain"] for c in cases)),
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "cases_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument(
        "--allow-overlap",
        action="store_true",
        help="Inspect before making a grouped manifest",
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                inspect_dataset(
                    args.corpus, args.cases, allow_overlap=args.allow_overlap
                ),
                indent=2,
            )
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
