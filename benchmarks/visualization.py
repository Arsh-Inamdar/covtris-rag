"""Dependency-free SVG figures for reproducible benchmark reports."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple
from xml.sax.saxutils import escape


PALETTE = ("#147d75", "#4682b4", "#d8902f", "#8257a5", "#c35b67")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "system"


def _svg_start(width: int, height: int, title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#24303c}.title{font-size:22px;font-weight:700}.label{font-size:13px}.small{font-size:11px}.grid{stroke:#d9e0e5;stroke-width:1}.axis{stroke:#65727c;stroke-width:1.2}</style>",
        f'<text x="24" y="32" class="title">{escape(title)}</text>',
    ]


def _write_bar_chart(
    path: Path,
    title: str,
    data: List[Tuple[str, List[Tuple[str, float | None]]]],
    value_suffix: str = "%",
    scale_max: float | None = 1.0,
) -> None:
    filtered = [
        (label, [(name, value) for name, value in series if value is not None])
        for label, series in data
    ]
    filtered = [(label, series) for label, series in filtered if series]
    if not filtered:
        return
    row_h = 34
    gap = 14
    left = 210
    right = 112
    top = 58
    n_bars = sum(len(series) for _, series in filtered)
    height = top + n_bars * row_h + (len(filtered) - 1) * gap + 35
    width = 980
    chart_w = width - left - right
    maximum = (
        scale_max or max(value for _, series in filtered for _, value in series) or 1.0
    )
    maximum = max(maximum, 1e-9)
    parts = _svg_start(width, height, title)
    for tick in range(6):
        x = left + chart_w * tick / 5
        parts.append(
            f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{height - 22}" class="grid"/>'
        )
        tick_value = maximum * tick / 5 * (100 if value_suffix == "%" else 1)
        tick_text = f"{tick_value:.0f}" if tick_value >= 10 else f"{tick_value:.1f}"
        parts.append(
            f'<text x="{x:.1f}" y="{height - 5}" text-anchor="middle" class="small">{tick_text}{value_suffix}</text>'
        )
    y = top
    color_index = 0
    for label, series in filtered:
        if len(series) > 1:
            parts.append(
                f'<text x="22" y="{y + 14}" class="label" font-weight="700">{escape(label)}</text>'
            )
        for metric_name, value in series:
            color = PALETTE[color_index % len(PALETTE)]
            color_index += 1
            parts.append(
                f'<text x="{left - 12}" y="{y + 20}" text-anchor="end" class="label">{escape(metric_name if len(series) > 1 else label)}</text>'
            )
            bar_w = chart_w * max(0.0, min(maximum, value)) / maximum
            parts.append(
                f'<rect x="{left}" y="{y + 4}" width="{bar_w:.2f}" height="20" rx="3" fill="{color}"/>'
            )
            shown = value * 100 if value_suffix == "%" else value
            parts.append(
                f'<text x="{left + bar_w + 8:.1f}" y="{y + 19}" class="small">{shown:.2f}{value_suffix}</text>'
            )
            y += row_h
        if len(series) > 1:
            y += gap
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def _write_confusion(
    path: Path, system: str, matrix: Dict[str, Dict[str, int]], labels: List[str]
) -> None:
    width, height = 660, 390
    parts = _svg_start(width, height, f"Confusion Matrix — {system}")
    x0, y0, cell = 250, 100, 110
    short = {
        "ANSWER": "Answer",
        "REFUTE_PREMISE": "Refute premise",
        "ABSTAIN": "Abstain",
    }
    parts.append(
        f'<text x="{x0 + cell * 1.5}" y="72" text-anchor="middle" class="label">Predicted label</text>'
    )
    parts.append(
        f'<text x="28" y="{y0 + cell * 1.5}" transform="rotate(-90 28 {y0 + cell * 1.5})" text-anchor="middle" class="label">Expected label</text>'
    )
    for j, predicted in enumerate(labels):
        parts.append(
            f'<text x="{x0 + j * cell + cell / 2}" y="{y0 - 12}" text-anchor="middle" class="small">{escape(short.get(predicted, predicted))}</text>'
        )
    max_value = max((matrix[a][p] for a in labels for p in labels), default=1) or 1
    for i, actual in enumerate(labels):
        parts.append(
            f'<text x="{x0 - 14}" y="{y0 + i * cell + cell / 2 + 5}" text-anchor="end" class="small">{escape(short.get(actual, actual))}</text>'
        )
        for j, predicted in enumerate(labels):
            value = matrix[actual][predicted]
            light = 98 - round(50 * value / max_value)
            color = f"hsl(174 64% {light}%)"
            parts.append(
                f'<rect x="{x0 + j * cell}" y="{y0 + i * cell}" width="{cell}" height="{cell}" fill="{color}" stroke="#ffffff" stroke-width="3"/>'
            )
            parts.append(
                f'<text x="{x0 + j * cell + cell / 2}" y="{y0 + i * cell + cell / 2 + 9}" text-anchor="middle" style="font-size:24px;font-weight:700">{value}</text>'
            )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def _write_domain_table(path: Path, systems: Dict[str, Any]) -> None:
    domains = sorted(
        {
            domain
            for item in systems.values()
            for domain in item.get("per_domain_accuracy", {})
        }
    )
    names = list(systems)
    if not domains or not names:
        return
    cell_w, cell_h, left, top = 130, 42, 205, 84
    width, height = left + len(domains) * cell_w + 28, top + len(names) * cell_h + 36
    parts = _svg_start(width, height, "Per-domain policy accuracy")
    for col, domain in enumerate(domains):
        parts.append(
            f'<text x="{left + col * cell_w + cell_w / 2}" y="{top - 16}" text-anchor="middle" class="small">{escape(domain)}</text>'
        )
    for row, name in enumerate(names):
        parts.append(
            f'<text x="{left - 12}" y="{top + row * cell_h + 26}" text-anchor="end" class="small">{escape(name)}</text>'
        )
        for col, domain in enumerate(domains):
            value = systems[name].get("per_domain_accuracy", {}).get(domain)
            if value is None:
                color, text = "#eef1f3", "n/a"
            else:
                light = 96 - round(44 * value)
                color, text = f"hsl(174 64% {light}%)", f"{value * 100:.0f}%"
            x, y = left + col * cell_w, top + row * cell_h
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{color}" stroke="#ffffff" stroke-width="2"/>'
            )
            parts.append(
                f'<text x="{x + cell_w / 2}" y="{y + 26}" text-anchor="middle" class="label">{text}</text>'
            )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def write_benchmark_figures(
    metrics: Dict[str, Any], output_dir: str | Path
) -> List[str]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    systems = metrics.get("systems", {})
    written: List[str] = []

    def bar(
        name: str,
        title: str,
        series: List[Tuple[str, List[Tuple[str, float | None]]]],
        suffix: str = "%",
        maximum: float | None = 1.0,
    ) -> None:
        path = root / name
        _write_bar_chart(path, title, series, value_suffix=suffix, scale_max=maximum)
        if path.exists():
            written.append(path.name)

    bar(
        "policy_accuracy.svg",
        "Policy accuracy",
        [(name, [(name, value["policy_accuracy"])]) for name, value in systems.items()],
    )
    bar(
        "classification_macro_f1.svg",
        "Tri-state macro F1",
        [
            (name, [(name, value["classification"]["macro_f1"])])
            for name, value in systems.items()
        ],
    )
    bar(
        "false_premise_refutation.svg",
        "False-premise refutation rate",
        [
            (name, [(name, value["false_premise_refutation_rate"])])
            for name, value in systems.items()
        ],
    )
    bar(
        "abstention_and_valid_answer.svg",
        "Correct abstention and valid-answer rates",
        [
            (
                name,
                [
                    ("Correct abstention", value["correct_abstention_rate"]),
                    ("Valid answer", value["valid_answer_rate"]),
                ],
            )
            for name, value in systems.items()
        ],
    )
    bar(
        "latency.svg",
        "Latency (seconds; recorded query latency)",
        [
            (
                name,
                [
                    ("Mean", (value["performance"]["mean_latency_ms"] or 0) / 1000),
                    ("P50", (value["performance"]["p50_latency_ms"] or 0) / 1000),
                    ("P95", (value["performance"]["p95_latency_ms"] or 0) / 1000),
                ],
            )
            for name, value in systems.items()
        ],
        suffix="s",
        maximum=max(
            [
                (value["performance"]["p95_latency_ms"] or 0) / 1000
                for value in systems.values()
            ]
            + [1.0]
        ),
    )
    retrieval_series = []
    for name, value in systems.items():
        retrieval = value["retrieval"]["metrics"]
        at5 = retrieval.get("@5", {})
        retrieval_series.append(
            (
                name,
                [
                    ("P@5", at5.get("precision")),
                    ("Recall@5", at5.get("recall")),
                    ("MRR", value["retrieval"].get("mrr")),
                    ("nDCG@5", at5.get("ndcg")),
                ],
            )
        )
    bar(
        "retrieval_metrics.svg",
        "Retrieval metrics (annotated queries only)",
        retrieval_series,
    )
    ablations = [
        (name, [(name, value["policy_accuracy"])])
        for name, value in systems.items()
        if name.startswith(("P1-", "A"))
    ]
    bar("ablation_accuracy.svg", "Full system and ablation policy accuracy", ablations)

    domain_path = root / "per_domain_accuracy.svg"
    _write_domain_table(domain_path, systems)
    if domain_path.exists():
        written.append(domain_path.name)
    for name, value in systems.items():
        matrix = value.get("classification", {}).get("confusion_matrix")
        if matrix:
            path = root / f"confusion_{_slug(name)}.svg"
            _write_confusion(path, name, matrix, value["classification"]["labels"])
            written.append(path.name)
    return written
