"""Combine worker records into reproducible, cross-system research artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from benchmarks.metrics import summarize_benchmark
from benchmarks.visualization import write_benchmark_figures


def _csv(path: Path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_combined_research(output: Path, cases: list[dict], seed: int) -> dict:
    records = []
    for worker in range(2):
        with (output / f"worker_{worker}" / "results.jsonl").open(
            encoding="utf-8"
        ) as stream:
            records.extend(json.loads(line) for line in stream if line.strip())
    if not records:
        raise ValueError("No worker records were produced.")
    ids = {str(case["id"]) for case in cases}
    seen = set()
    for record in records:
        key = (record["system"], str(record["id"]))
        if key in seen or key[1] not in ids:
            raise ValueError(f"Duplicate or unknown benchmark record: {key}")
        seen.add(key)
    metrics = summarize_benchmark(records, cases, seed=seed)
    metrics["partial_run"] = any(
        {str(r["id"]) for r in records if r["system"] == name} != ids
        for name in metrics["systems"]
    )
    (output / "combined_research_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    systems = metrics["systems"]
    labels = metrics["labels"]
    _csv(
        output / "combined_confusion_matrices.csv",
        ["system", "expected", *labels],
        (
            [
                name,
                actual,
                *[
                    item["classification"]["confusion_matrix"][actual][p]
                    for p in labels
                ],
            ]
            for name, item in systems.items()
            for actual in labels
        ),
    )
    _csv(
        output / "combined_paired_comparisons.csv",
        [
            "comparison",
            "paired_queries",
            "groups",
            "accuracy_difference",
            "ci95_low",
            "ci95_high",
            "two_sided_p",
        ],
        (
            [
                name,
                value["n_paired_queries"],
                value.get("n_resampled_groups"),
                value.get("difference"),
                *(value.get("ci95") or [None, None]),
                value.get("two_sided_p"),
            ]
            for name, value in metrics["paired_accuracy_bootstrap"].items()
        ),
    )
    _csv(
        output / "combined_retrieval_metrics.csv",
        [
            "system",
            "annotated_queries",
            "excluded_queries",
            "cutoff",
            "precision",
            "recall",
            "hit_rate",
            "ndcg",
            "mrr",
        ],
        (
            [
                name,
                item["retrieval"]["annotated_queries"],
                item["retrieval"]["unlabeled_queries_excluded"],
                cutoff,
                measure["precision"],
                measure["recall"],
                measure["hit_rate"],
                measure["ndcg"],
                item["retrieval"]["mrr"],
            ]
            for name, item in systems.items()
            for cutoff, measure in item["retrieval"]["metrics"].items()
        ),
    )
    write_benchmark_figures(metrics, output / "plots")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"System & N & Accuracy (\%) & Macro F1 \\",
        r"\midrule",
    ]
    for name, item in systems.items():
        label = name.replace("_", r"\_")
        lines.append(
            f"{label} & {item['classification']['n']} & {100 * item['policy_accuracy']:.1f} & {item['classification']['macro_f1']:.3f} "
            + r"\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Decision metrics for the selected cases.}",
            r"\end{table}",
        ]
    )
    (output / "combined_results.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return metrics
