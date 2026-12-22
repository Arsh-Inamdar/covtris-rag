# Kaggle stratified test results — 22 December 2026

The [committed Kaggle notebook](https://www.kaggle.com/code/arshinamdar/covtris-rag-budgeted-test-sample) completed run `20261222T114108Z` with exit code 0. Both workers reported `partial_run: false`. The archive contains 480 distinct configuration–case records across 48 unique cases and ten configurations. Each of the four selected domains contributed 12 cases.

## Decision agreement

| Configuration | Correct / cases | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| B0-LLMOnly | 16 / 48 | 33.3% | 0.167 |
| B1-BM25 | 16 / 48 | 33.3% | 0.167 |
| TraditionalRAG | 16 / 48 | 33.3% | 0.167 |
| BaselineRAG | 16 / 48 | 33.3% | 0.167 |
| FVA-RAG | 31 / 48 | 64.6% | 0.607 |
| A1-NoDecomposition | 39 / 48 | 81.2% | 0.801 |
| A2-NoCounterEvidence | 39 / 48 | 81.2% | 0.807 |
| A3-NoCoverage | 38 / 48 | 79.2% | 0.786 |
| A4-NoClaimAudit | 42 / 48 | 87.5% | 0.874 |
| P1-COVTRIS-RAG | 42 / 48 | 87.5% | 0.874 |

P1's reported 95% accuracy interval is 78.7–95.6%. P1 and A4 have identical decision agreement on this sample. The paired comparison does not establish an accuracy benefit from claim auditing. P1 exceeded FVA-RAG by 22.9 percentage points, with a reported clustered bootstrap interval of 5.7–42.2 points. These are exploratory comparisons across multiple configurations.

## Files

- [Accuracy](artifacts/test-2026-12-22/plots/policy_accuracy.svg), [ablations](artifacts/test-2026-12-22/plots/ablation_accuracy.svg), [P1 confusion matrix](artifacts/test-2026-12-22/plots/confusion_p1_covtris_rag.svg)
- [Metrics](artifacts/test-2026-12-22/combined_metrics.csv), [confusion matrices](artifacts/test-2026-12-22/combined_confusion_matrices.csv), [paired comparisons](artifacts/test-2026-12-22/combined_paired_comparisons.csv), [retrieval metrics](artifacts/test-2026-12-22/combined_retrieval_metrics.csv)
- [LaTeX table](artifacts/test-2026-12-22/combined_results.tex), [selection](artifacts/test-2026-12-22/selection.json), [complete archive](artifacts/test-2026-12-22/test-2026-12-22.zip)

## Scope and limitations

- The run used two Tesla T4 GPUs, Qwen/Qwen3-4B-Instruct-2507 in 4-bit mode, all-MiniLM-L6-v2, seed 42, context 4096 and maximum output 768. Model revisions and hardware details are recorded in the archive.
- The 48 cases are a selected subset of the author-curated test split. The four selected domains omit other domains. Related question groups cross splits, so this is not an independent external test. Retrieval metrics cover 32 annotated cases.
- Decision agreement measures agreement with reference labels. It does not establish factual accuracy for every generated claim. The run disabled web fallback and NLI auditing. Human claim review and independent annotation remain necessary.
- Latency was measured with concurrent workers. P1 mean latency was 29.8 seconds under these conditions. Isolated runs are needed for fair speed comparisons.
- The run used revision `833b6240420cc38e908ad6e066cde08e760492a8`. It does not evaluate the later workspace and live-information improvements. See [answer reliability analysis](answer-reliability-2026-12-22.md).

## Output size

The ZIP is 748,014 bytes and expands to 4,257,916 bytes across 90 entries, including text records, metrics and vector figures. The model weights are downloaded for execution and are not included in the result archive. Archive size cannot measure evaluation quality or coverage.
