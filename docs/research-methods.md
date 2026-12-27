# Research methods

## Reading the results

The [results gallery](results-gallery.md) pairs recorded figures with their source data. The diagram below shows how the measurements relate to the experiment.

```mermaid
flowchart LR
    Q[Selected questions] --> C[Configuration outputs]
    C --> D[Decision agreement]
    C --> R[Retrieval metrics on annotated cases]
    C --> T[Latency and resource measurements]
    D --> P[Paired comparisons and matrices]
```

Decision agreement compares the chosen action with a reference label. Retrieval metrics compare ranked passages with relevance annotations. A separate review of generated claims is needed to measure factual support.

## Evaluation design

The v2 corpus contains 36 chunks and the evaluation set contains 150 author-curated questions. The validation split contains 30 cases. The recorded stratified test uses 48 cases across four domains. The runner compares five baselines, four ablations and the full COVTRIS-RAG configuration. Both workers use the same selected cases, model settings and seed. Each worker runs a different set of configurations on its assigned GPU.

## Output and interpretation

The combined CSV reports decision accuracy, uncertainty intervals, classification metrics, retrieval metrics and timing. Confusion matrices use reference labels as rows and predicted labels as columns. Retrieval metrics include only questions with supporting-evidence annotations. Paired comparisons resample by question group when available. The unsupported-answer measure is a decision-label proxy and cannot establish claim-level factual accuracy.

SVG figures show policy accuracy, ablation results, domain breakdowns, retrieval, latency and confusion matrices. The ZIP includes per-query records, run metadata, worker logs and LaTeX tables. Concurrent timing reflects contention. Measure isolated runs for a fair latency comparison.

## Publication limitations

Fifteen non-empty question groups cross the existing validation/test boundary, covering 45 cases. Grouping bootstrap samples does not remove that overlap. The dataset lacks independent expert review. Before publication, create a group-separated split, obtain independent source and claim annotations, freeze configurations using validation, then evaluate on the held-out test set. Report sample sizes, uncertainty and all failures.

An opt-in [group-separated diagnostic manifest and review protocol](grouped-evaluation.md) are available. A [three-case local validation diagnostic](../reports/local-grouped-science-validation.md) checks the new path. The manifest reuses existing questions and no independent human ratings have been recorded.

## Stratified test evaluation

The test notebook selects 48 cases across four specified domains, with four cases per decision category in each domain. The two workers run concurrently with a 150-minute evaluation deadline per worker. Model loading and export add time. The sample and settings are recorded in selection.json. The original test split has been examined previously and overlaps related validation groups, so the results remain exploratory.

## Recorded runs

The [validation report](../reports/kaggle-validation-2026-12-22.md) and [stratified test report](../reports/kaggle-test-2026-12-22.md) link to the complete archives, tables and figures. The full system agreed with 28 of 30 validation labels and 42 of 48 selected test labels. The claim-audit ablation tied the full system on both samples.

The [answer reliability run](../reports/kaggle-reliability-2026-12-22.md) used a later revision. It passed four regression groups and completed four synthetic model cases and three live checks. These checks do not establish general factual accuracy. Keep their results separate from the earlier stratified test.
