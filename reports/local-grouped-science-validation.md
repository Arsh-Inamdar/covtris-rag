# Local grouped science validation

This is a three-question diagnostic on the group-separated v2 validation split. It used the local Ollama backend with `qwen3:4b` and `nomic-embed-text:latest`. The questions are project-authored and were used in development. The run is not an independent test or a comparison on a representative workload.

## Results

| Configuration | Correct decisions | Decision agreement | Mean latency |
| --- | ---: | ---: | ---: |
| BaselineRAG | 1 / 3 | 33.3% | 11.53 s |
| COVTRIS-RAG | 3 / 3 | 100.0% | 21.53 s |

The sample contains one answerable question, one false-premise question and one insufficient-evidence question. The full system matched all three reference decisions. With only three cases, the 95% Wilson interval for 3/3 is approximately 43.8% to 100%. No claim-level factual accuracy or general performance advantage is established. The recorded times are sequential local measurements and may include model warm-up and other device activity.

## Record

The run used the [frozen split](../data/splits/v2-grouped-seed42.json), seed 42, a 2,048-token context and the science domain. Web fallback and model-based NLI auditing were disabled. The run completed all six configuration and case combinations from clean revision `cf92fe30dfa6f67ad1bd2afc5f0487aca9279c67`. The metadata records the Git revision and implementation fingerprint. Treat this as a development diagnostic. The paired bootstrap uses only two groups here, so its interval and p-value are not useful evidence of superiority.

[Selection and recorded metrics](artifacts/grouped-science-validation-local/) include the case IDs, decision summary, confusion matrices, paired comparison, retrieval metrics and environment metadata. The original full local checkpoints are not included in this summary directory.

The command used was

```text
python -m eval.run_eval --mode ollama --dataset v2 --split val --split-manifest data/splits/v2-grouped-seed42.json --domains science --stratified-limit 3 --systems baseline,prism --deadline-minutes 15 --save --output-dir NEW_OUTPUT_DIRECTORY
```

The [Kaggle grouped diagnostic](../notebooks/kaggle/covtris_grouped_evaluation.ipynb) provides a larger two-worker path. Independent questions and human claim review remain necessary for the publication milestone.
