# Kaggle notebooks

## Run and download

```mermaid
flowchart LR
    A[Choose notebook and settings] --> B[Select accelerator]
    B --> C[Save and run all]
    C --> D[Wait for committed version]
    D --> E[Open Output]
    E --> F[Download result archive]
```

The committed version retains its output after the notebook session ends. Check the run status and the archive's selection and metadata before interpreting metrics. The [results gallery](../../docs/results-gallery.md) shows charts from the recorded runs.

## Notebook map

| Notebook | Purpose |
| --- | --- |
| [Two GPU validation](covtris_dual_gpu_validation.ipynb) | Compare configurations on the validation split |
| [Stratified evaluation](covtris_dual_gpu_evaluation.ipynb) | Run the selected test sample with a recorded deadline |
| [Group-separated diagnostic](covtris_grouped_evaluation.ipynb) | Run the opt-in grouped split, starting with validation |
| [Answer reliability](covtris_answer_reliability.ipynb) | Check selected model and live routes |
| [Quality smoke](covtris_quality_smoke.ipynb) | Run a small synthetic regression set |
| [Single device benchmark](covtris_rag_benchmark.ipynb) | Run the checkpointed benchmark on one device |

## Two-GPU validation

Open `covtris_dual_gpu_validation.ipynb` in Kaggle, enable Internet and select a two-GPU accelerator. Use **Save & Run All (Commit)** for a saved version with files. Quick Save does not execute the notebook from scratch.

The notebook pins the code revision used for the recorded validation run. The default uses the validation split, all cases, two workers, Qwen3-4B-Instruct-2507 and MiniLM embeddings. The notebook prints the Git revision and GPU names. It renders selected combined tables and SVG figures and writes a ZIP under `/kaggle/working/covtris-results/`. Open the completed version's Output tab to download the archive.

Set the following variables in the first cell before running when needed.

| Variable | Default | Purpose |
| --- | --- | --- |
| `COVTRIS_PROJECT_REF` | `main` | Git branch to clone |
| `COVTRIS_PROJECT_INPUT_DIR` | `/kaggle/input/covtris-rag-project` | Optional attached Git checkout containing the pinned revision |
| `COVTRIS_DUAL_LIMIT` | `0` | Full split, or a positive number of leading cases |
| `COVTRIS_DUAL_MINUTES` | `120` | Evaluation deadline per worker |
| `COVTRIS_DUAL_SPLIT` | `val` | Validation or test |
| `COVTRIS_VALIDATION_FROZEN` | unset | Set to `1` only after freezing settings for test |
| `COVTRIS_RUN_ID` | UTC timestamp | Unique output directory name |
| `COVTRIS_RESUME` | unset | Set to `1` to resume the same run and configuration |
| `HF_CHAT_MODEL` | Qwen3-4B-Instruct-2507 | Generator model or attached model directory |
| `HF_EMBED_MODEL` | all-MiniLM-L6-v2 | Embedding model or attached model directory |

The leading-case limit is useful for wiring checks and is not a representative sample. Model loading adds time beyond the evaluation deadline. For an offline run, attach a Git checkout containing the pinned revision and the model weights, then point the variables to their mounted paths. Internet access or a complete set of attached inputs is required for installation and model loading.

## Stratified test evaluation

Open `covtris_dual_gpu_evaluation.ipynb` and use **Save & Run All (Commit)** with T4 x2 and Internet. The configuration cell defaults to 48 cases, four selected domains, seed 42 and 150 minutes of evaluation per worker. The two workers run concurrently. Model loading and export add time, so three hours is an estimate. Change `TEST_CASES` and `EVALUATION_MINUTES` before committing if needed. The default selection balances the three decision categories within each selected domain. The ZIP includes `selection.json` with the planned IDs. A deadline-limited result is labeled partial and is saved for inspection.

Freeze model and evaluation settings using validation before testing. The original split has related cases across validation and test, and some test results have already been examined. Treat this sample as exploratory.

## Group-separated diagnostic

Open `covtris_grouped_evaluation.ipynb`, select two GPUs and use **Save & Run All**. The default runs 24 validation cases across four domains with a 150-minute deadline per worker. Set `COVTRIS_PROJECT_REF` to a full commit hash to repeat an exact code revision. To run the test split, set `SPLIT = "test"`, choose `CASES` and set `VALIDATION_FROZEN = True` after freezing settings. The existing questions have already been used in development, so this is a diagnostic study.

The committed Output includes the selected cases, worker records, tables, plots and a ZIP when the run completes. Check the exit status and partial-run flag. See [grouped evaluation](../../docs/grouped-evaluation.md) for interpretation.

## Other notebooks

- `covtris_answer_reliability.ipynb` runs targeted regression checks, live-source checks and a four-case Qwen model smoke run. Enable Internet and a GPU, then use **Save & Run All**. The output includes a diagnostic chart, answers, logs and a ZIP. Live-source availability can vary.
- `covtris_rag_benchmark.ipynb` runs the single-device checkpointed benchmark.
- `covtris_quality_smoke.ipynb` runs a small synthetic answer-quality regression set.

The dataset is author-curated and related cases cross the current validation/test split. Report results as exploratory. Retrieval metrics exclude cases without evidence annotations. Concurrent latency includes contention. Review the underlying answers and obtain independent annotations before making publication claims.

## Recorded results

- [Validation](../../reports/kaggle-validation-2026-12-22.md) covers 30 cases across ten configurations.
- [Stratified test](../../reports/kaggle-test-2026-12-22.md) covers 48 selected cases across ten configurations.
- [Answer reliability](../../reports/kaggle-reliability-2026-12-22.md) covers four synthetic model cases and three live checks on a later revision.

Each report links to its saved archive and tables. Compare results using the recorded revision, model and selection. The runs have different scopes and do not establish claim-level accuracy.
