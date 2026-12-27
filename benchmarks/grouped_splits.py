"""Create and load reproducible, group-separated evaluation split manifests.

Only identifiers and split metadata are written to the manifest. The input
dataset remains unchanged. Unidentified pairs are treated as singleton groups.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "covtris-grouped-split-v1"


def dataset_hash(path: Path) -> str:
    # Normalize line endings so the same Git checkout works on Windows and Linux.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def group_key(case: dict) -> tuple[str, str]:
    pair = case.get("pair_id")
    return ("pair", str(pair)) if pair not in (None, "") else ("case", str(case["id"]))


def validate_cases(cases: list[dict]) -> None:
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a nonempty list of cases.")
    ids = [str(c["id"]) for c in cases]
    if len(ids) != len(set(ids)) or any(not i for i in ids):
        raise ValueError("Case IDs must be nonempty and unique.")
    if any(not c.get("domain") or not c.get("category") for c in cases):
        raise ValueError("Each case needs a domain and category.")


def make_manifest(cases: list[dict], digest: str, fraction: float, seed: int) -> dict:
    validate_cases(cases)
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between zero and one.")
    groups = defaultdict(list)
    totals = Counter()
    for case in cases:
        groups[group_key(case)].append(case)
        totals[(case["domain"], case["category"])] += 1
    if len(groups) < 2:
        raise ValueError("At least two independent groups are needed.")
    counts = {
        key: Counter((c["domain"], c["category"]) for c in items)
        for key, items in groups.items()
    }

    def score(val: Counter) -> float:
        # Match the desired share of each stratum and the overall size.
        return sum((val[s] - n * fraction) ** 2 / n for s, n in totals.items()) + (
            (sum(val.values()) - len(cases) * fraction) ** 2 / len(cases)
        )

    rng = random.Random(seed)
    keys = sorted(groups)
    best = None
    # Multiple deterministic starts reduce dependence on greedy group ordering.
    for _ in range(12):
        order = list(keys)
        rng.shuffle(order)
        order.sort(key=lambda k: -len(groups[k]))
        selected = set()
        val = Counter()
        for key in order:
            candidate = val + counts[key]
            if score(candidate) < score(val):
                selected.add(key)
                val = candidate
        if not selected:
            key = min(keys, key=lambda k: score(counts[k]))
            selected.add(key)
            val = counts[key].copy()
        if len(selected) == len(keys):
            key = min(selected, key=lambda k: (score(val - counts[k]), k))
            selected.remove(key)
            val.subtract(counts[key])
        # Improve with whole-group moves and swaps until no strict gain remains.
        while True:
            current = score(val)
            improvement = None
            candidate_score = current - 1e-12
            for key in keys:
                if key in selected and len(selected) > 1:
                    trial = val - counts[key]
                    if score(trial) < candidate_score:
                        candidate_score, improvement = score(trial), (key, None, trial)
                elif key not in selected and len(selected) < len(keys) - 1:
                    trial = val + counts[key]
                    if score(trial) < candidate_score:
                        candidate_score, improvement = score(trial), (None, key, trial)
            for old in sorted(selected):
                for new in keys:
                    if new in selected:
                        continue
                    trial = val - counts[old] + counts[new]
                    if score(trial) < candidate_score:
                        candidate_score, improvement = score(trial), (old, new, trial)
            if improvement is None:
                break
            old, new, val = improvement
            if old is not None:
                selected.remove(old)
            if new is not None:
                selected.add(new)
        rank = (score(val), tuple(sorted(selected)))
        if best is None or rank < best:
            best = rank
    selected = set(best[1])
    assignments = {
        str(c["id"]): "val" if group_key(c) in selected else "test" for c in cases
    }
    strata = defaultdict(Counter)
    for case in cases:
        strata[(case["domain"], case["category"])][assignments[str(case["id"])]] += 1
    return {
        "schema": SCHEMA,
        "dataset_sha256_lf": digest,
        "seed": seed,
        "validation_fraction_target": fraction,
        "grouping": "pair_id when present, otherwise unique case id",
        "case_count": len(cases),
        "group_count": len(groups),
        "split_counts": dict(sorted(Counter(assignments.values()).items())),
        "strata": [
            {"domain": d, "category": c, "val": n["val"], "test": n["test"]}
            for (d, c), n in sorted(strata.items())
        ],
        "assignments": dict(sorted(assignments.items())),
    }


def apply_manifest(cases: list[dict], dataset: Path, manifest: Path) -> list[dict]:
    validate_cases(cases)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA or data.get("dataset_sha256_lf") != dataset_hash(
        dataset
    ):
        raise ValueError("Split manifest schema or dataset fingerprint does not match.")
    assignments = data.get("assignments", {})
    if set(assignments) != {str(c["id"]) for c in cases}:
        raise ValueError("Split manifest must assign every dataset case exactly once.")
    group_splits = defaultdict(set)
    for case in cases:
        split = assignments[str(case["id"])]
        if split not in ("val", "test"):
            raise ValueError("Only val and test assignments are allowed.")
        group_splits[group_key(case)].add(split)
    if any(len(splits) != 1 for splits in group_splits.values()):
        raise ValueError("A related group crosses the split boundary.")
    if set(assignments.values()) != {"val", "test"}:
        raise ValueError("Both val and test must contain cases.")
    return [dict(c, split=assignments[str(c["id"])]) for c in cases]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "eval_v2.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(
            "Output already exists. Choose a new path to preserve the frozen split."
        )
    cases = json.loads(args.dataset.read_text(encoding="utf-8"))
    manifest = make_manifest(
        cases, dataset_hash(args.dataset), args.validation_fraction, args.seed
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["split_counts"], sort_keys=True))


if __name__ == "__main__":
    main()
