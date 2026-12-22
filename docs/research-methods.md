# Research methods

## Evaluation design

The v2 corpus contains 36 chunks and the evaluation set contains 150 author-curated questions. The validation split contains 30 cases. The runner compares five baselines, four ablations and the full COVTRIS-RAG configuration. Both workers use the same selected cases, model settings and seed. Each worker runs a different set of configurations on its assigned GPU.

## Output and interpretation

The combined CSV reports decision accuracy, uncertainty intervals, classification metrics, retrieval metrics and timing. Confusion matrices use reference labels as rows and predicted labels as columns. Retrieval metrics include only questions with supporting-evidence annotations. Paired comparisons resample by question group when available. The unsupported-answer measure is a decision-label proxy and cannot establish claim-level factual accuracy.

SVG figures show policy accuracy, ablation results, domain breakdowns, retrieval, latency and confusion matrices. The ZIP includes per-query records, run metadata, worker logs and LaTeX tables. Concurrent timing reflects contention. Measure isolated runs for a fair latency comparison.

## Publication limitations

Fifteen non-empty question groups cross the existing validation/test boundary, covering 45 cases. Grouping bootstrap samples does not remove that overlap. The dataset lacks independent expert review. Before publication, create a group-separated split, obtain independent source and claim annotations, freeze configurations using validation, then evaluate on the held-out test set. Report sample sizes, uncertainty and all failures.
