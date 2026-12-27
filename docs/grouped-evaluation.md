# Group-separated evaluation and human review

## Scope

The [frozen manifest](../data/splits/v2-grouped-seed42.json) assigns all 150 existing v2 questions to 30 validation and 120 test cases. Every declared `pair_id` stays in one split. Cases without a pair ID are treated as singletons. Each domain/category stratum has two validation and eight test cases.

This is a diagnostic resplit of previously used questions. It does not create an unseen test set or establish independent annotation. Undeclared paraphrases and shared source passages may still cross the boundary. The original v2 split and all recorded results remain unchanged.

## Reproduce the split

From the repository root, create a new manifest at a fresh path with

```text
python -m benchmarks.grouped_splits --output data/splits/my-grouped-split.json --seed 42 --validation-fraction 0.2
```

The generator preserves whole groups and balances domain/category counts. It refuses to overwrite an existing file. The manifest binds to the dataset using a SHA-256 digest with normalized line endings. The runner rejects changed datasets, incomplete assignments and groups that cross splits.

## Run the diagnostic

The split is opt-in. The following example uses the science domain for a small preliminary run. Replace the output directory for each new run.

```text
python -m benchmarks.dual_gpu --mode transformers --split val --split-manifest data/splits/v2-grouped-seed42.json --domains science --stratified-limit 4 --deadline 30 --output reports/grouped_val_run
```

The two workers require two supported GPUs. Use `python -m eval.run_eval --help` for the single-worker options. After choosing and recording settings using validation, evaluate the test split in a new output directory. A limited run is a sample, not the entire split. Concurrent timings reflect contention. Measure latency separately on an otherwise idle device before making speed claims.

The manifest hash is included in run metadata and resume fingerprints. The original recorded results use the original split. Do not combine their scores with results from this diagnostic.

## Independent claim review

Use outputs from the same cases and model settings for the two systems being compared. The runner exports `human_claim_audit.csv` when claim rows are available. Confirm both systems have claim rows before preparing a review. The following command creates a new private directory outside the repository.

```text
python -m benchmarks.human_audit prepare --source PATH_TO/human_claim_audit.csv --output PRIVATE_REVIEW_DIRECTORY --systems COVTRIS-RAG,FVA-RAG --per-domain 5 --seed 42
```

The sampler selects cases with claim rows from both systems, then includes their claims. This excludes cases without claims from either system. Report that exclusion, abstention rates and the number of eligible cases. The sampling record gives counts by domain. Reviewers should use full cited passages from the matching corpus and the original answer when needed. The exported excerpts are truncated and may be insufficient.

Give each independent reviewer one rater file. Keep the key and sampling record separate until both reviews are complete. For `supported`, enter 1 when the claim is supported by the available evidence, 0 when it is unsupported, or NA when it cannot be judged. For `citation_correct`, enter 1 when the cited passage supports the claim, 0 when it does not or a required citation is absent, or NA when no citation is applicable. Leave unfinished judgments blank. Record reasons and resolve disagreements separately after independent review.

```text
python -m benchmarks.human_audit score --key PRIVATE_REVIEW_DIRECTORY/private_key.csv --rater-a PRIVATE_REVIEW_DIRECTORY/rater_a.csv --rater-b PRIVATE_REVIEW_DIRECTORY/rater_b.csv
```

The output reports each rater's binary rates, missing and NA counts, paired binary agreement and Cohen's kappa. Kappa is undefined when expected agreement is one. Disagreement IDs include differences involving NA. Report both raters and any adjudication procedure. Claim counts vary by answer, so also report case-level coverage and avoid treating claims from one answer as independent observations.

## Next study

Collect new questions from independent authors against a larger, permission-cleared corpus. Include plausible distractors and independently label decisions, supporting passages and counter-evidence. Group related questions and shared source material before splitting. Freeze the test set and settings before evaluation. The existing resplit and audit tooling do not supply those new data or human judgments.
