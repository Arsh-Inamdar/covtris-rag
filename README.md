# COVTRIS-RAG

COVTRIS-RAG is a local-first retrieval-augmented generation workspace for evidence-based question answering and research evaluation. It retrieves supporting and counter-evidence, checks coverage, and returns an answer, a premise correction, or an abstention. The workspace also supports document summaries and clearly labeled general or web-assisted responses.

## Capabilities

- **Evidence-grounded answers** with source citations and coverage checks.
- **Document workspace** for uploaded-file summaries and conversation history.
- **Local model integration** with optional web-assisted responses.
- **Research evaluation** with configurable baselines, ablations, metrics, and exportable figures.

## Local setup

Install Python 3.10 or newer, Git, and [Ollama](https://ollama.com/download). Start Ollama before launching. The setup script offers to download the default models, which requires an internet connection and several gigabytes of disk space.

```powershell
git clone https://github.com/Arsh-Inamdar/covtris-rag.git
Set-Location covtris-rag
.\setup.ps1
```

On macOS or Linux, run `bash setup.sh` from the checkout. Use `.\setup.ps1 --mock` or `bash setup.sh --mock` to preview the interface without a live model. Use `--no-launch --skip-models` to install Python dependencies only.

The local browser opens when the workspace is ready. The first-run screen sets the workspace name, data folder and model limits. Local workspace data remains on the device. Restart a directly launched server after changing storage or token settings.

## Research evaluation

| Notebook | Purpose |
| --- | --- |
| [Two-GPU validation](notebooks/kaggle/covtris_dual_gpu_validation.ipynb) | Compare configurations on the validation split. |
| [Two-GPU stratified evaluation](notebooks/kaggle/covtris_dual_gpu_evaluation.ipynb) | Evaluate a balanced selection of test cases. |
| [Single-device benchmark](notebooks/kaggle/covtris_rag_benchmark.ipynb) | Run the checkpointed benchmark on one device. |
| [Answer quality checks](notebooks/kaggle/covtris_quality_smoke.ipynb) | Run a small synthetic regression set. |
| [Answer reliability evaluation](notebooks/kaggle/covtris_answer_reliability.ipynb) | Check workspace routing, live sources and four model cases. |

Open [the two-GPU validation notebook](notebooks/kaggle/covtris_dual_gpu_validation.ipynb) in Kaggle. Select T4 x2 when available and enable Internet for the repository and model downloads. Choose **Save & Run All (Commit)** to execute and retain the outputs. **Quick Save** only saves the notebook state and can finish in seconds without running the benchmark or retaining working-directory files.

The default runs all 30 validation cases across ten configurations. A prior run took about 82 minutes on two T4 GPUs. Availability and runtime vary. The committed version includes a ZIP in Output, CSV tables, SVG figures, confusion matrices, paired comparisons, run metadata and a LaTeX table. The notebook also renders selected tables and figures inline.

For the stratified test evaluation, open [the two-GPU evaluation notebook](notebooks/kaggle/covtris_dual_gpu_evaluation.ipynb). Its default is 48 stratified cases across four selected domains with a 150-minute evaluation deadline per worker. Model loading and export add time. Use Save & Run All to retain the output. The test remains exploratory because related cases cross the original split.

For a short wiring check set `COVTRIS_DUAL_LIMIT=2` in the setup cell. Set `COVTRIS_DUAL_MINUTES` to change the per-worker deadline. Run the test split only after freezing settings on validation. Set `COVTRIS_DUAL_SPLIT=test` and `COVTRIS_VALIDATION_FROZEN=1` to acknowledge that freeze. Use a new run ID for each run unless resuming the exact configuration.

A local orchestration check needs no GPU or model.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.dual_gpu --mode mock --limit 2 --output reports/validation_mock_example
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

See [Kaggle setup](notebooks/kaggle/README.md), [the completed validation results](reports/kaggle-validation-2026-12-22.md), [the completed stratified test](reports/kaggle-test-2026-12-22.md) and [earlier validation report](reports/kaggle-validation-progress-2026-12-21.md), and [research methods](docs/research-methods.md).

See [Kaggle reliability checks](reports/kaggle-reliability-2026-12-22.md) and [answer reliability analysis](reports/answer-reliability-2026-12-22.md) for workspace and live-information checks.

## Project layout

- `src/` contains the application, retrieval, verification, storage and model integrations.
- `benchmarks/` and `eval/` contain metrics, orchestration and evaluation runners.
- `data/` contains the versioned corpus and evaluation datasets.
- `notebooks/kaggle/` contains executable Kaggle notebooks.
- `research/` contains the working manuscript and bibliography.
- `reports/` contains evaluation reports and research findings.
- `docs/` describes the architecture and research methods.
- `tests/` contains automated checks and `web/` contains the workspace interface.

## Research limitations

The current dataset is author-curated. Fifteen related question groups cross the validation and test boundary. The prior validation result of 28/30 for P1 is decision agreement, with ties for two ablations. It does not establish claim-level factual accuracy or superiority. Independent annotation, a group-separated split, isolated latency measurements and a frozen test evaluation remain necessary.

The manuscript is a working draft. Review its claims, citations and dataset rights before submission. See [LICENSE](LICENSE) for the current terms.
