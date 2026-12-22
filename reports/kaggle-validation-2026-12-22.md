# Kaggle validation results — 22 December 2026

The [committed validation notebook](https://www.kaggle.com/code/arshinamdar/covtris-rag-two-gpu-validation) completed run `20261222T112720Z` with exit code 0. The two workers evaluated the same 30 validation cases across ten configurations, producing 300 system–query records. The recorded project revision was `67af3e0b0d49e1777f481e8601d2391e5fe28c01`.

## Decision agreement

| Configuration | Correct / cases | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| B0-LLMOnly | 10 / 30 | 33.3% | 0.167 |
| B1-BM25 | 10 / 30 | 33.3% | 0.167 |
| TraditionalRAG | 10 / 30 | 33.3% | 0.167 |
| BaselineRAG | 10 / 30 | 33.3% | 0.167 |
| FVA-RAG | 16 / 30 | 53.3% | 0.462 |
| A1-NoDecomposition | 27 / 30 | 90.0% | 0.900 |
| A2-NoCounterEvidence | 28 / 30 | 93.3% | 0.933 |
| A3-NoCoverage | 25 / 30 | 83.3% | 0.828 |
| A4-NoClaimAudit | 28 / 30 | 93.3% | 0.933 |
| P1-COVTRIS-RAG | 28 / 30 | 93.3% | 0.933 |

P1 achieved 28/30 (93.3%) decision agreement. Its reported 95% interval is 83.9–100.0%. A2 and A4 also achieved 28/30. The paired comparisons do not establish an advantage over those ablations. These scores measure reference decision agreement and do not establish factual accuracy for every generated claim.

## Figures and data

- [Policy accuracy](artifacts/validation-2026-12-22/plots/policy_accuracy.svg)
- [Ablation accuracy](artifacts/validation-2026-12-22/plots/ablation_accuracy.svg)
- [COVTRIS-RAG confusion matrix](artifacts/validation-2026-12-22/plots/confusion_p1_covtris_rag.svg)
- [Metrics](artifacts/validation-2026-12-22/combined_metrics.csv), [confusion matrices](artifacts/validation-2026-12-22/combined_confusion_matrices.csv), [paired comparisons](artifacts/validation-2026-12-22/combined_paired_comparisons.csv), [retrieval metrics](artifacts/validation-2026-12-22/combined_retrieval_metrics.csv)
- [LaTeX table](artifacts/validation-2026-12-22/combined_results.tex), [selection](artifacts/validation-2026-12-22/selection.json), [complete archive](artifacts/validation-2026-12-22/validation-2026-12-22.zip)

## Run details and limitations

- Two Tesla T4 GPUs, concurrent workers, seed 42, context 4096, maximum output 768 tokens, temperature 0.
- Generator `Qwen/Qwen3-4B-Instruct-2507`, embedding model `sentence-transformers/all-MiniLM-L6-v2`. Resolved model revisions and dataset fingerprints are recorded in the archive metadata.
- Retrieval metrics cover 20 annotated validation cases. Concurrent latency includes device contention.
- The dataset is author-curated. Fifteen related question groups cross the validation/test boundary. Independent annotation and a group-separated split are needed for stronger publication claims.
- The separate [stratified test run](https://www.kaggle.com/code/arshinamdar/covtris-rag-budgeted-test-sample) was still running when this report was written. Its planned 48 cases cover four selected domains. Report completed test results separately after checking the saved outputs.
