# Kaggle notebooks

## Two-GPU validation

Open `covtris_dual_gpu_validation.ipynb` in Kaggle, enable Internet and select a two-GPU accelerator. Use **Save & Run All (Commit)** for a saved version with files. Quick Save does not execute the notebook from scratch.

The default uses the validation split, all cases, two workers, Qwen3-4B-Instruct-2507 and MiniLM embeddings. The notebook prints the Git revision and GPU names. It renders selected combined tables and SVG figures and writes a ZIP under `/kaggle/working/covtris-results/`. Open the completed version's Output tab to download the archive.

Set the following variables in the first cell before running when needed.

| Variable | Default | Purpose |
| --- | --- | --- |
| `COVTRIS_PROJECT_REF` | `codex/covtris-rag-engineering-20261216` | Git branch to clone |
| `COVTRIS_PROJECT_INPUT_DIR` | `/kaggle/input/covtris-rag-project` | Optional attached checkout |
| `COVTRIS_DUAL_LIMIT` | `0` | Full split, or a positive number of leading cases |
| `COVTRIS_DUAL_MINUTES` | `120` | Evaluation deadline per worker |
| `COVTRIS_DUAL_SPLIT` | `val` | Validation or test |
| `COVTRIS_VALIDATION_FROZEN` | unset | Set to `1` only after freezing settings for test |
| `COVTRIS_RUN_ID` | UTC timestamp | Unique output directory name |
| `COVTRIS_RESUME` | unset | Set to `1` to resume the same run and configuration |
| `HF_CHAT_MODEL` | Qwen3-4B-Instruct-2507 | Generator model or attached model directory |
| `HF_EMBED_MODEL` | all-MiniLM-L6-v2 | Embedding model or attached model directory |

The leading-case limit is useful for wiring checks and is not a representative sample. Model loading adds time beyond the evaluation deadline. For an offline run, attach the project and model weights and point the variables to their mounted paths. Internet access or a complete set of attached inputs is required for installation and model loading.

## Other notebooks

- `covtris_rag_benchmark.ipynb` runs the single-device checkpointed benchmark.
- `covtris_quality_smoke.ipynb` runs a small synthetic answer-quality regression set.

The dataset is author-curated and related cases cross the current validation/test split. Report results as exploratory. Retrieval metrics exclude cases without evidence annotations. Concurrent latency includes contention. Review the underlying answers and obtain independent annotations before making publication claims.
