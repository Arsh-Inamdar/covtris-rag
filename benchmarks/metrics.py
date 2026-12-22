"""Ground-truth-aware benchmark metrics with explicit denominators."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Dict, Iterable, List


LABELS = ("ANSWER", "REFUTE_PREMISE", "ABSTAIN")


def _percentile(values: List[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def classification_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    matrix = {actual: {predicted: 0 for predicted in LABELS} for actual in LABELS}
    for row in records:
        actual = str(row.get("expected_decision", ""))
        predicted = str(row.get("decision", ""))
        if actual in matrix and predicted in matrix[actual]:
            matrix[actual][predicted] += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    for label in LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[actual][label] for actual in LABELS if actual != label)
        fn = sum(matrix[label][predicted] for predicted in LABELS if predicted != label)
        support = sum(matrix[label].values())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            (2 * precision * recall / (precision + recall))
            if precision + recall
            else 0.0
        )
        per_class[label] = {
            "support": support,
            "true_positive": tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    n = sum(sum(row.values()) for row in matrix.values())
    correct = sum(matrix[label][label] for label in LABELS)
    return {
        "n": n,
        "accuracy": correct / n if n else None,
        "macro_precision": sum(per_class[label]["precision"] for label in LABELS)
        / len(LABELS),
        "macro_recall": sum(per_class[label]["recall"] for label in LABELS)
        / len(LABELS),
        "macro_f1": sum(per_class[label]["f1"] for label in LABELS) / len(LABELS),
        "labels": list(LABELS),
        "confusion_matrix": matrix,
        "per_class": per_class,
    }


def _dcg(binary_relevance: Iterable[int]) -> float:
    return sum(
        rel / math.log2(rank + 1) for rank, rel in enumerate(binary_relevance, start=1)
    )


def retrieval_metrics(
    records: List[Dict[str, Any]],
    cases_by_id: Dict[str, Dict[str, Any]],
    k_values: tuple[int, ...] = (1, 3, 5),
) -> Dict[str, Any]:
    values: Dict[int, Dict[str, List[float]]] = {
        k: {name: [] for name in ("precision", "recall", "hit_rate", "ndcg")}
        for k in k_values
    }
    reciprocal_ranks: List[float] = []
    eligible = 0
    unlabeled = 0
    for row in records:
        if not row.get("retrieval_applicable", True):
            continue
        case = cases_by_id.get(str(row.get("id", "")), {})
        relevant = {
            str(item) for item in case.get("supporting_evidence", []) if str(item)
        }
        if not relevant:
            unlabeled += 1
            continue
        eligible += 1
        ranked = row.get("candidate_ids") or row.get("evidence_ids") or []
        ranked = [str(item) for item in ranked]
        first_rank = next(
            (rank for rank, item in enumerate(ranked, start=1) if item in relevant),
            None,
        )
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)
        for k in k_values:
            top = ranked[:k]
            rel = [1 if item in relevant else 0 for item in top]
            hits = sum(rel)
            values[k]["precision"].append(hits / k)
            values[k]["recall"].append(hits / len(relevant))
            values[k]["hit_rate"].append(1.0 if hits else 0.0)
            ideal = [1] * min(len(relevant), k)
            ideal_dcg = _dcg(ideal)
            values[k]["ndcg"].append(_dcg(rel) / ideal_dcg if ideal_dcg else 0.0)
    return {
        "annotated_queries": eligible,
        "unlabeled_queries_excluded": unlabeled,
        "metrics": {
            f"@{k}": {
                name: (sum(rows) / len(rows) if rows else None)
                for name, rows in measures.items()
            }
            for k, measures in values.items()
        },
        "mrr": (
            sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else None
        ),
    }


def performance_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    latencies = [float(row.get("latency_ms", 0.0)) for row in records]
    total_seconds = sum(latencies) / 1000.0
    token_counts = [
        float(row["generation_tokens"])
        for row in records
        if row.get("generation_tokens") is not None
    ]
    token_seconds = [
        float(row["generation_seconds"])
        for row in records
        if row.get("generation_seconds") is not None
    ]
    token_pairs = [
        (float(row["generation_tokens"]), float(row["generation_seconds"]))
        for row in records
        if row.get("generation_tokens") is not None
        and row.get("generation_seconds") is not None
        and float(row["generation_seconds"]) > 0
    ]
    gpu_peaks = [
        int(row["gpu_max_memory_allocated_bytes"])
        for row in records
        if row.get("gpu_max_memory_allocated_bytes") is not None
    ]
    return {
        "queries": len(latencies),
        "mean_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        "p50_latency_ms": _percentile(latencies, 0.50),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "query_throughput_per_second": len(latencies) / total_seconds
        if total_seconds > 0
        else None,
        "generation_tokens": sum(token_counts) if token_counts else None,
        "generation_seconds": sum(token_seconds) if token_seconds else None,
        "generation_tokens_per_second": (
            sum(tokens for tokens, _ in token_pairs)
            / sum(seconds for _, seconds in token_pairs)
            if token_pairs
            else None
        ),
        "gpu_peak_memory_allocated_bytes": max(gpu_peaks) if gpu_peaks else None,
    }


def paired_bootstrap_accuracy(
    left_records: List[Dict[str, Any]],
    right_records: List[Dict[str, Any]],
    cases_by_id: Dict[str, Dict[str, Any]],
    seed: int = 42,
    repetitions: int = 4000,
) -> Dict[str, Any]:
    """Bootstrap paired accuracy differences, resampling pair groups as clusters."""
    left = {str(row["id"]): row for row in left_records if row.get("id") is not None}
    right = {str(row["id"]): row for row in right_records if row.get("id") is not None}
    common = sorted(left.keys() & right.keys())
    if not common:
        return {
            "n_paired_queries": 0,
            "difference": None,
            "ci95": None,
            "two_sided_p": None,
        }
    items = []
    for case_id in common:
        a = int(left[case_id].get("decision") == left[case_id].get("expected_decision"))
        b = int(
            right[case_id].get("decision") == right[case_id].get("expected_decision")
        )
        cmeta = cases_by_id.get(case_id, {})
        group = str(cmeta.get("pair_id") or case_id)
        items.append((group, a - b))
    point = sum(diff for _, diff in items) / len(items)
    grouped: Dict[str, List[int]] = defaultdict(list)
    for group, difference in items:
        grouped[group].append(difference)
    clusters = list(grouped.values())
    rng = random.Random(seed)
    samples: List[float] = []
    for _ in range(max(100, repetitions)):
        chosen = [rng.choice(clusters) for _ in clusters]
        flat = [value for cluster in chosen for value in cluster]
        samples.append(sum(flat) / len(flat))
    samples.sort()
    lo = samples[max(0, math.floor(0.025 * len(samples)))]
    hi = samples[min(len(samples) - 1, math.ceil(0.975 * len(samples)) - 1)]
    p_value = min(
        1.0,
        2.0
        * min(
            (sum(value <= 0 for value in samples) + 1) / (len(samples) + 1),
            (sum(value >= 0 for value in samples) + 1) / (len(samples) + 1),
        ),
    )
    return {
        "n_paired_queries": len(common),
        "n_resampled_groups": len(clusters),
        "resampling_unit": "pair_id cluster where available; otherwise query id",
        "difference": point,
        "ci95": [lo, hi],
        "two_sided_p": p_value,
        "seed": seed,
        "bootstrap_repetitions": max(100, repetitions),
    }


def cluster_bootstrap_accuracy(
    records: List[Dict[str, Any]],
    cases_by_id: Dict[str, Dict[str, Any]],
    seed: int = 42,
    repetitions: int = 4000,
) -> Dict[str, Any]:
    """Bootstrap one system's accuracy, resampling pair_id groups as clusters."""
    grouped: Dict[str, List[int]] = defaultdict(list)
    for row in records:
        case_id = str(row.get("id", ""))
        if not case_id:
            continue
        group = str(cases_by_id.get(case_id, {}).get("pair_id") or case_id)
        grouped[group].append(int(row.get("decision") == row.get("expected_decision")))
    clusters = list(grouped.values())
    n_queries = sum(len(cluster) for cluster in clusters)
    if not clusters:
        return {"n_queries": 0, "accuracy": None, "ci95": None, "n_resampled_groups": 0}

    accuracy = sum(sum(cluster) for cluster in clusters) / n_queries
    rng = random.Random(seed)
    samples: List[float] = []
    for _ in range(max(100, repetitions)):
        chosen = [rng.choice(clusters) for _ in clusters]
        sampled = [correct for cluster in chosen for correct in cluster]
        samples.append(sum(sampled) / len(sampled))
    samples.sort()
    low = samples[max(0, math.floor(0.025 * len(samples)))]
    high = samples[min(len(samples) - 1, math.ceil(0.975 * len(samples)) - 1)]
    return {
        "n_queries": n_queries,
        "accuracy": accuracy,
        "ci95": [low, high],
        "n_resampled_groups": len(clusters),
        "resampling_unit": "pair_id cluster where available; otherwise query id",
        "seed": seed,
        "bootstrap_repetitions": max(100, repetitions),
    }


def summarize_benchmark(
    records: List[Dict[str, Any]],
    cases: List[Dict[str, Any]],
    seed: int = 42,
) -> Dict[str, Any]:
    cases_by_id = {str(case["id"]): case for case in cases}
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[str(row.get("system", "unknown"))].append(row)
    systems: Dict[str, Any] = {}
    for name, rows in grouped.items():
        classification = classification_metrics(rows)
        categories = {
            category: [row for row in rows if row.get("category") == category]
            for category in ("grounded_valid", "false_premise", "low_coverage_abstain")
        }
        fp = categories["false_premise"]
        abstain = categories["low_coverage_abstain"]
        valid = categories["grounded_valid"]
        nonanswer = [
            row
            for row in rows
            if row.get("expected_decision") in {"REFUTE_PREMISE", "ABSTAIN"}
        ]
        systems[name] = {
            "classification": classification,
            "policy_accuracy": classification["accuracy"],
            "policy_accuracy_bootstrap": cluster_bootstrap_accuracy(
                rows, cases_by_id, seed=seed
            ),
            "false_premise_refutation_rate": (
                sum(row.get("decision") == "REFUTE_PREMISE" for row in fp) / len(fp)
                if fp
                else None
            ),
            "correct_abstention_rate": (
                sum(row.get("decision") == "ABSTAIN" for row in abstain) / len(abstain)
                if abstain
                else None
            ),
            "valid_answer_rate": (
                sum(row.get("decision") == "ANSWER" for row in valid) / len(valid)
                if valid
                else None
            ),
            "unsupported_answer_rate_by_decision_label": (
                sum(row.get("decision") == "ANSWER" for row in nonanswer)
                / len(nonanswer)
                if nonanswer
                else None
            ),
            "retrieval": retrieval_metrics(rows, cases_by_id),
            "performance": performance_metrics(rows),
            "per_domain_accuracy": {
                domain: classification_metrics(
                    [row for row in rows if row.get("domain") == domain]
                )["accuracy"]
                for domain in sorted(
                    {str(row.get("domain", "unknown")) for row in rows}
                )
            },
        }
    reference = "P1-COVTRIS-RAG" if "P1-COVTRIS-RAG" in grouped else "COVTRIS-RAG"
    comparisons = {}
    if reference in grouped:
        for name, rows in grouped.items():
            if name == reference:
                continue
            comparisons[f"{reference} - {name}"] = paired_bootstrap_accuracy(
                grouped[reference], rows, cases_by_id, seed=seed
            )
    return {
        "seed": seed,
        "labels": list(LABELS),
        "n_records": len(records),
        "n_cases_with_retrieval_annotations": sum(
            bool(case.get("supporting_evidence")) for case in cases
        ),
        "n_cases_without_retrieval_annotations": sum(
            not bool(case.get("supporting_evidence")) for case in cases
        ),
        "systems": systems,
        "paired_accuracy_bootstrap": comparisons,
    }
