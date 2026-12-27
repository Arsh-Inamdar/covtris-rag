# Results gallery

The charts below come from the recorded Kaggle runs. Each chart is accompanied by its source report or data. The validation and test results describe different selections and code revisions.

## Stratified test

The test evaluated ten configurations on 48 selected questions across legal, clinical, finance and science domains. Each domain contributed 12 cases. The full system matched 42 reference decisions, and the variant without claim auditing also matched 42.

![Decision agreement across ten configurations on the 48-case test](../reports/artifacts/test-2026-12-22/plots/policy_accuracy.svg)

The chart measures agreement with the reference action. It does not establish factual accuracy for every claim in the generated answer. See the [test report](../reports/kaggle-test-2026-12-22.md) and [combined metrics](../reports/artifacts/test-2026-12-22/combined_metrics.csv).

### Component comparisons

![Ablation results for the stratified test](../reports/artifacts/test-2026-12-22/plots/ablation_accuracy.svg)

Removing decomposition or counter-evidence search yielded 39 correct decisions in each case. Removing the coverage check yielded 38. The paired results are exploratory because related questions cross the original split. [Paired comparisons](../reports/artifacts/test-2026-12-22/combined_paired_comparisons.csv)

### Decision errors

![COVTRIS-RAG confusion matrix for the 48-case test](../reports/artifacts/test-2026-12-22/plots/confusion_p1_covtris_rag.svg)

The matrix uses reference decisions as rows and predicted decisions as columns. Of 16 answerable cases, two were corrected as premises. Of 16 false-premise cases, four received abstentions. All 16 insufficient-evidence cases received abstentions. [Confusion matrix data](../reports/artifacts/test-2026-12-22/combined_confusion_matrices.csv)

## Validation

The validation run covered 30 cases across ten configurations. The full system matched 28 reference decisions. The variants without counter-evidence search and claim auditing also matched 28.

![Decision agreement on the 30-case validation run](../reports/artifacts/validation-2026-12-22/plots/policy_accuracy.svg)

See the [validation report](../reports/kaggle-validation-2026-12-22.md) and [validation metrics](../reports/artifacts/validation-2026-12-22/combined_metrics.csv).

## Later reliability checks

The later revision ran four synthetic model cases and three live or direct source checks. The model matched all four reference decisions. The live checks exercised selected routes and do not measure model generation quality.

![Diagnostics for the later answer reliability checks](../reports/artifacts/reliability-2026-12-22/diagnostics.png)

See the [reliability report](../reports/kaggle-reliability-2026-12-22.md) for the scope, run summary and archive. The small check cannot establish accuracy on a broad workload.

## Read the data

| Artifact | Use |
| --- | --- |
| [Test selection](../reports/artifacts/test-2026-12-22/selection.json) | Identify the cases included in the test |
| [Retrieval metrics](../reports/artifacts/test-2026-12-22/combined_retrieval_metrics.csv) | Compare ranking measures on annotated cases |
| [Test archive](../reports/artifacts/test-2026-12-22/test-2026-12-22.zip) | Inspect saved records, logs and figures |
| [Research methods](research-methods.md) | Understand sampling, metrics and limitations |
