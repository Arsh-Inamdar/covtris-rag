# PRISM-RAG Benchmark Report (v2, split=val, mode=ollama, cases=30)

- Model: `qwen3:4b` | Embeddings: `nomic-embed-text:latest` | `num_ctx=1536` | GPU: `NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6144 MiB`
- Strict Mode: `assistant_fallback=False` | `use_web_fallback=False` | Corpus: `corpus_v2.json` (`sha256:18e7d6fdf1886601`)

## Summary Comparison (Abstentions Reported Separately; Coarse Lexical Overlap Demoted)
| System | N | PolicyAcc [95% Wilson CI] | FPRR (k/n) | AbstainAcc (k/n) | ValidAcc (k/n) | AbstainRate | PairCons | AnsLexOv | CitedSupport | NLI-Support | Avg (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ConfidenceRAG | 30 | 36.7% [21.9%, 54.5%] | 0.0% (0/10) | 10.0% (1/10) | 100.0% (10/10) | 3.3% | 0.0% (0/4) | 36.0% | 36.9% | 72.4% | 12.06s |
| PRISM-RAG | 30 | 93.3% [78.7%, 98.2%] | 90.0% (9/10) | 100.0% (10/10) | 90.0% (9/10) | 36.7% | 100.0% (4/4) | 36.6% | 51.2% | 77.4% | 28.65s |

## Validation Risk-Coverage & AURC Calibration
| System | AURC | Optimal Threshold tau* |
| :--- | ---: | ---: |
| ConfidenceRAG | 0.3108 | 0.0380 |
| PRISM-RAG | 0.0511 | 0.0000 |

## Sample Qualitative Errors (Auto-Extracted)
- **ConfidenceRAG** on `legal_v03` (legal/false_premise): predicted `ANSWER`, expected `REFUTE_PREMISE`.
- **ConfidenceRAG** on `legal_v04` (legal/false_premise): predicted `ANSWER`, expected `REFUTE_PREMISE`.
- **ConfidenceRAG** on `legal_v05` (legal/low_coverage_abstain): predicted `ANSWER`, expected `ABSTAIN`.
- **ConfidenceRAG** on `legal_v06` (legal/low_coverage_abstain): predicted `ANSWER`, expected `ABSTAIN`.
- **ConfidenceRAG** on `clin_v03` (clinical/false_premise): predicted `ANSWER`, expected `REFUTE_PREMISE`.
- **ConfidenceRAG** on `clin_v04` (clinical/false_premise): predicted `ANSWER`, expected `REFUTE_PREMISE`.
