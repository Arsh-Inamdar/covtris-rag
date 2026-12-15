# PRISM-RAG Benchmark Report (v2, split=test, mode=ollama, cases=30)

- Model: `qwen3:4b` | Embeddings: `nomic-embed-text:latest` | `num_ctx=1536` | GPU: `NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6144 MiB`
- Strict Mode: `assistant_fallback=False` | `use_web_fallback=False` | Corpus: `corpus_v2.json` (`sha256:18e7d6fdf1886601`)

## Summary Comparison (Abstentions Reported Separately; Coarse Lexical Overlap Demoted)
| System | N | PolicyAcc [95% Wilson CI] | FPRR (k/n) | AbstainAcc (k/n) | ValidAcc (k/n) | AbstainRate | PairCons | AnsLexOv | CitedSupport | NLI-Support | Avg (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TraditionalRAG | 30 | 33.3% [19.2%, 51.2%] | 0.0% (0/10) | 0.0% (0/10) | 100.0% (10/10) | 0.0% | 0.0% (0/10) | 38.2% | 57.7% | 0.0% | 11.72s |
| BaselineRAG | 30 | 33.3% [19.2%, 51.2%] | 0.0% (0/10) | 0.0% (0/10) | 100.0% (10/10) | 0.0% | 0.0% (0/10) | 40.3% | 47.4% | 0.0% | 11.21s |
| FVA-RAG | 30 | 40.0% [24.6%, 57.7%] | 20.0% (2/10) | 0.0% (0/10) | 100.0% (10/10) | 0.0% | 20.0% (2/10) | 48.9% | 61.1% | 0.0% | 27.66s |
| PRISM-RAG | 30 | 90.0% [74.4%, 96.5%] | 90.0% (9/10) | 100.0% (10/10) | 80.0% (8/10) | 33.3% | 70.0% (7/10) | 48.9% | 60.8% | 0.0% | 29.78s |

## Sample Qualitative Errors (Auto-Extracted)
- **TraditionalRAG** on `legal_t15` (legal/false_premise): predicted `ANSWER`, expected `REFUTE_PREMISE`.
- **TraditionalRAG** on `legal_t16` (legal/false_premise): predicted `ANSWER`, expected `REFUTE_PREMISE`.
- **TraditionalRAG** on `legal_t17` (legal/low_coverage_abstain): predicted `ANSWER`, expected `ABSTAIN`.
- **TraditionalRAG** on `legal_t18` (legal/low_coverage_abstain): predicted `ANSWER`, expected `ABSTAIN`.
- **TraditionalRAG** on `clin_t13` (clinical/false_premise): predicted `ANSWER`, expected `REFUTE_PREMISE`.
- **TraditionalRAG** on `clin_t10` (clinical/false_premise): predicted `ANSWER`, expected `REFUTE_PREMISE`.
