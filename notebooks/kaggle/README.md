# Kaggle benchmark setup

Open [`covtris_rag_benchmark.ipynb`](covtris_rag_benchmark.ipynb) in a Kaggle Notebook, enable **Internet** for the first run, and select a GPU accelerator. Kaggle provisions different GPUs over time and free GPU availability can be queued, so the notebook records the actual device and treats its five-hour budget as a ceiling for planning rather than a runtime promise. See [Kaggle notebook setup](https://www.kaggle.com/docs/notebooks).

## What the notebook runs

- A one-case validation pilot across B0–B4, P1, and four ablations by default.
- Optional complete validation calibration followed by a separate 15-case stratified test sample when `COVTRIS_FULL_RUN=1` (`COVTRIS_TEST_CASES` can be increased, subject to the deadline).
- A Transformers backend using Qwen3-4B-Instruct-2507 on GPU, 4-bit loading when CUDA is present, and Qwen3-0.6B on CPU. The embedding model defaults to `sentence-transformers/all-MiniLM-L6-v2`.
- A unique run directory with per-query JSONL checkpoints, resume fingerprints, metrics, hardware/software metadata, and plots.

Qwen3 model cards: [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B). Model downloads require internet unless the weights are attached as a Kaggle input. The code branch must also be public and available from GitHub; change `COVTRIS_PROJECT_REF` in the notebook if you select another published branch.

## Run controls

Set these environment variables in a setup cell before the notebook's configuration cell:

| Variable | Default | Purpose |
|---|---:|---|
| `COVTRIS_PROJECT_REF` | `codex/covtris-rag-engineering-20261216` | Public git branch to clone |
| `COVTRIS_FULL_RUN` | `0` | `1` runs validation calibration and then test |
| `COVTRIS_PILOT_CASES` | `1` | Number of validation cases for each system in pilot mode |
| `COVTRIS_TEST_CASES` | `15` | Stratified test cases in full mode (minimum 15 to cover the five domains and three labels) |
| `COVTRIS_BUDGET_MINUTES` | `300` | Shared notebook time budget; 20 minutes are reserved for saving/review |
| `COVTRIS_RUN_ID` | current UTC timestamp | Reuse the same ID to write to the same run folder |
| `COVTRIS_RESUME` | `0` | `1` resumes from checkpoints after confirming the run fingerprint |
| `HF_CHAT_MODEL` | hardware-based | Override the generator model or use a mounted model directory |
| `HF_EMBED_MODEL` | MiniLM | Override the embedding model or use a mounted model directory |
| `HF_LOCAL_FILES_ONLY` | `0` | `1` prevents model downloads and requires all weights to be attached |

Do not resume after changing the model, data, systems, context size, seed, or generation settings. The runner checks a configuration fingerprint and rejects incompatible checkpoints. A fresh `COVTRIS_RUN_ID` creates a separate output folder.

## Offline or pre-attached inputs

The benchmark dataset is committed under `data/`; no private workstation file is required. If Kaggle Internet is disabled, attach a dataset containing a checkout of the project and set `COVTRIS_PROJECT_INPUT_DIR` to its mounted root (the notebook copies it to writable `/kaggle/working`). Attach model weights too, set `HF_CHAT_MODEL` and `HF_EMBED_MODEL` to their mounted directories, and set `HF_LOCAL_FILES_ONLY=1`. The notebook cannot fetch the GitHub branch or model weights when Internet is disabled.

## Interpreting results

The `eval_v2.json` cases are preliminary author-curated labels without external expert review. The validation and test data share 15 non-empty `pair_id` groups, covering 45 cases (18 validation and 27 test); some related groups contain more than two cases. Only 100 cases have supporting-evidence IDs. Retrieval metrics exclude the other 50 cases and state their denominator. Paired bootstrap intervals resample by pair group where available, but clustering does not remove cross-split leakage. The unsupported-answer rate is a proxy based on expected decision labels, not a human evaluation of answer claims. Use the figures and reports for exploratory comparisons; do not present the benchmark as independent or publication-grade validation.

On the local RTX 3050 + Qwen3-4B pilot, one validation case across all 10 systems took about 5.8 minutes in aggregate. A full 30-case validation run plus the default 15-case test sample extrapolates to roughly 4 hours 22 minutes before query variation, model startup, and Kaggle hardware differences. This is a low-confidence feasibility estimate from one grounded-valid case; the notebook enforces deadlines and marks partial runs explicitly.

`--calibrate` is permitted only on validation data. Choose a deployment threshold using validation, then run test once; avoid repeated test-set tuning. Preserve historical results in `eval/v2_val` and `eval/v2_test` as separate 2026-12-09 artifacts.

## Kaggle references

- [Kaggle notebook environment, Internet, inputs, and accelerators](https://www.kaggle.com/docs/notebooks)
- [Qwen3 Transformers usage and compatibility](https://huggingface.co/Qwen/Qwen3-0.6B)

## Two-GPU validation pilot

Open covtris_dual_gpu_pilot.ipynb and choose T4 x2 when available. It launches two independent workers on the same selected validation cases. Each worker evaluates a different group of systems. The output includes individual reports and a combined metrics table. The default is two cases, with a 45-minute per-worker evaluation deadline. Model loading can add time.

Set COVTRIS_DUAL_LIMIT=0 for the full split and increase COVTRIS_DUAL_MINUTES as needed. Use COVTRIS_DUAL_SPLIT=test only after freezing settings on validation, with COVTRIS_VALIDATION_FROZEN=1. This runner does not calibrate thresholds automatically. Use isolated runs for latency comparisons. Kaggle availability and quota vary.
