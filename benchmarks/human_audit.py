"""Prepare blinded paired claim reviews and score two independent ratings."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random

FIELDS = [
    "review_id",
    "claim",
    "cited_ids",
    "evidence_excerpts",
    "supported",
    "citation_correct",
]
LABELS = {"0", "1", "NA"}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare(
    source: Path, output: Path, systems: list[str], per_domain: int, seed: int
) -> None:
    if len(systems) != 2 or len(set(systems)) != 2 or per_domain < 1:
        raise ValueError(
            "Specify two distinct systems and a positive per-domain count."
        )
    rows = read_csv(source)
    required = {
        "system",
        "case_id",
        "domain",
        "claim_idx",
        "claim",
        "cited_ids",
        "evidence_excerpts",
    }
    if not rows or not required <= set(rows[0]):
        raise ValueError(
            "Input must be an exported human_claim_audit.csv with claim rows."
        )
    by_case = defaultdict(dict)
    seen = set()
    for row in rows:
        if row["system"] not in systems:
            continue
        identity = (row["system"], row["case_id"], row["claim_idx"])
        if identity in seen:
            raise ValueError("Duplicate system, case and claim index in input.")
        seen.add(identity)
        by_case[row["case_id"]].setdefault(row["system"], []).append(row)
    domains = defaultdict(list)
    for case_id, entries in sorted(by_case.items()):
        if set(entries) != set(systems):
            continue
        values = {r["domain"] for rs in entries.values() for r in rs}
        if len(values) != 1:
            raise ValueError("A case has inconsistent domain labels.")
        domains[next(iter(values))].append(case_id)
    if not domains:
        raise ValueError("No cases have claims from both requested systems.")
    rng = random.Random(seed)
    chosen = []
    for domain in sorted(domains):
        population = sorted(domains[domain])
        chosen.extend(rng.sample(population, min(per_domain, len(population))))
    items = []
    for case_id in chosen:
        for system in systems:
            items.extend(by_case[case_id][system])
    rng.shuffle(items)
    sheet, key = [], []
    for index, row in enumerate(items, 1):
        review_id = hashlib.sha256(f"{seed}:{index}".encode()).hexdigest()[:16]
        sheet.append(
            {
                "review_id": review_id,
                **{k: row[k] for k in FIELDS[1:4]},
                "supported": "",
                "citation_correct": "",
            }
        )
        key.append(
            {
                "review_id": review_id,
                "system": row["system"],
                "case_id": row["case_id"],
                "domain": row["domain"],
            }
        )
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "rater_a.csv", FIELDS, sheet)
    write_csv(output / "rater_b.csv", FIELDS, sheet)
    write_csv(
        output / "private_key.csv", ["review_id", "system", "case_id", "domain"], key
    )
    (output / "sampling.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "systems": systems,
                "requested_cases_per_domain": per_domain,
                "eligible_cases_by_domain": {
                    k: len(v) for k, v in sorted(domains.items())
                },
                "selected_cases": len(chosen),
                "claim_rows": len(sheet),
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "scope": "Only cases with claim rows for both systems are eligible.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    a = Counter(x for x, _ in pairs)
    b = Counter(y for _, y in pairs)
    observed = sum(x == y for x, y in pairs) / n
    expected = sum(a[v] * b[v] for v in set(a) | set(b)) / (n * n)
    return round((observed - expected) / (1 - expected), 4) if expected < 1 else None


def score(key_file: Path, a_file: Path, b_file: Path) -> dict:
    key_rows, a_rows, b_rows = map(read_csv, (key_file, a_file, b_file))
    key = {r["review_id"]: r for r in key_rows}
    if len(key) != len(key_rows) or not key:
        raise ValueError("The key must contain unique review IDs.")

    def index(rows):
        result = {r["review_id"]: r for r in rows}
        if len(result) != len(rows) or set(result) != set(key):
            raise ValueError(
                "Each rater sheet must contain exactly the key's review IDs."
            )
        for row in rows:
            for field in ("supported", "citation_correct"):
                if row.get(field, "").strip() not in LABELS | {""}:
                    raise ValueError(f"Invalid {field} label. Use 0, 1, NA or blank.")
        return result

    a, b = index(a_rows), index(b_rows)
    result = {}
    for field in ("supported", "citation_correct"):
        pairs = [
            (a[i].get(field, "").strip(), b[i].get(field, "").strip()) for i in key
        ]
        valid = [(x, y) for x, y in pairs if x in {"0", "1"} and y in {"0", "1"}]
        systems = {}
        for system in sorted({r["system"] for r in key.values()}):
            systems[system] = {}
            for name, ratings in (("rater_a", a), ("rater_b", b)):
                values = [
                    ratings[i].get(field, "").strip()
                    for i in key
                    if key[i]["system"] == system
                ]
                binary = [v for v in values if v in {"0", "1"}]
                systems[system][name] = {
                    "rated": len(binary),
                    "positive": binary.count("1"),
                    "rate": round(binary.count("1") / len(binary), 4)
                    if binary
                    else None,
                    "na": values.count("NA"),
                    "missing": values.count(""),
                }
        result[field] = {
            "paired_binary_ratings": len(valid),
            "cohen_kappa": kappa(valid),
            "agreement": round(sum(x == y for x, y in valid) / len(valid), 4)
            if valid
            else None,
            "disagreements": [i for i, (x, y) in zip(key, pairs) if x and y and x != y],
            "systems": systems,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument(
        "--output", type=Path, required=True, help="New private directory"
    )
    prep.add_argument(
        "--systems", required=True, help="Two comma-separated system names"
    )
    prep.add_argument("--per-domain", type=int, default=5)
    prep.add_argument("--seed", type=int, default=42)
    scoring = sub.add_parser("score")
    for name in ("key", "rater-a", "rater-b"):
        scoring.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(
                args.source,
                args.output,
                [s.strip() for s in args.systems.split(",")],
                args.per_domain,
                args.seed,
            )
        else:
            print(json.dumps(score(args.key, args.rater_a, args.rater_b), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
