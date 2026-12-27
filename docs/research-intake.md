# Prepare an independent evaluation

The existing results are exploratory. The [grouped split](grouped-evaluation.md) reuses questions seen during development. A stronger study needs new source material and questions prepared independently of system tuning.

## Collect and freeze the inputs

1. Choose a permission-cleared corpus and record each passage's origin, version, date and permitted use. Keep the provenance record with the study materials.
2. Ask independent authors to write answerable questions, contradicted-premise questions and questions the corpus cannot settle. Include similar but irrelevant passages and related question variants.
3. Assign related questions to the same `pair_id`. Split whole groups into validation and test. Review shared sources and paraphrases for overlap beyond the declared IDs.
4. Have independent reviewers label the expected decision, supporting passages and reference answer. Record disagreements and adjudication. Keep test questions and answers away from tuning.
5. Freeze the files and record their hashes, reviewer procedure, model revision, settings and analysis plan before evaluating the test set.

## File format

The [fictional example](../examples/research-intake/) contains a `corpus.json` array and a `cases.json` array. It demonstrates the format and is not an independent benchmark.

Each passage requires `chunk_id`, `article`, `title` and `text` strings. `clause_type` is optional. Each question requires a unique string `id`, `split` of `val` or `test`, `domain`, `category`, `query`, `expected_decision` and a `supporting_evidence` array of passage IDs. Decisions are `ANSWER`, `REFUTE_PREMISE` and `ABSTAIN`. Use `pair_id` for related questions and `null` for an ungrouped question. Record `gold_answer`, source provenance and annotation status when available.

Validate the files from the repository root

```text
python -m benchmarks.dataset_intake --corpus examples/research-intake/corpus.json --cases examples/research-intake/cases.json
```

The validator checks required fields, IDs, evidence references and declared group separation. It cannot establish factual correctness, permission or independent authorship. If existing split labels overlap, use `--allow-overlap` only to inspect the input, then create a [grouped manifest](grouped-evaluation.md) and pass it to the runner.

## Run a custom study

The single-worker runner accepts `--dataset custom` with `--corpus-file` and `--eval-file`. The two-worker runner accepts the same file arguments without `--dataset`. Use a new output directory for each run. For a quick wiring check with the fictional example

```text
python -m benchmarks.dual_gpu --mode mock --split test --corpus-file examples/research-intake/corpus.json --eval-file examples/research-intake/cases.json --limit 3 --deadline 0 --output reports/custom_demo_run
```

For a real study, select the intended model backend and hardware, record the configuration and use validation for tuning. The Transformers two-worker path requires two suitable GPUs. Evaluate the frozen test set after tuning. Review decision agreement, retrieval metrics, paired uncertainty and the actual answers. Follow the [two-rater claim review](grouped-evaluation.md#independent-claim-review) for claim and citation judgments.

Report the study's sample sizes and exclusions. The example and mock outputs cannot support performance claims. Record isolated timings separately if making latency comparisons.
