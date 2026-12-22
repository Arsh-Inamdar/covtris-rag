# COVTRIS-RAG

COVTRIS-RAG is a local-first retrieval-augmented generation workspace for answering questions with evidence, summarizing documents and comparing retrieval and verification methods. It can answer, correct a supported false premise or abstain when evidence is insufficient. General and web-assisted responses are labeled by source.

## Quick start

Install Git, Python 3.10 or newer and [Ollama](https://ollama.com/download). Start Ollama, then clone the project and run the setup script.

```powershell
git clone https://github.com/Arsh-Inamdar/covtris-rag.git
Set-Location covtris-rag
.\setup.ps1
```

On macOS or Linux, run `bash setup.sh` from the checkout. Setup creates a local Python environment, installs the project dependencies and offers to download `qwen3:4b` and `nomic-embed-text`. Model downloads require internet access and several gigabytes of storage.

The workspace opens in your browser. Choose a workspace name, local data folder and token limits on first use. Saved settings take effect after the managed server restarts. Existing data stays in its original folder.

For a model-free interface preview, run `.\setup.ps1 --mock` on Windows or `bash setup.sh --mock` on macOS or Linux. For setup without launching, use `--no-launch --skip-models`.

## Use the workspace

Ask a question in the chat, inspect the displayed sources and upload a document for a summary. Workspace settings control the storage location, context budget, output ceiling and default web-search preference. A higher ceiling does not guarantee a longer answer. Response time depends on the model, hardware and retrieval work.

For a single command-line query on Windows after setup

```powershell
.\.venv\Scripts\python.exe run.py --query "What does reciprocal rank fusion add?"
.\.venv\Scripts\python.exe run.py --query "Explain hybrid retrieval" --web
```

The CLI uses retrieved evidence by default. Add `--assistant-fallback` to allow labeled model-memory responses when evidence is missing. Use `run.py --help` for options. On macOS or Linux, use `.venv/bin/python` in place of the Windows interpreter path.

## Documentation

- [Local setup and troubleshooting](docs/local-setup.md) covers installation, workspace settings and common startup issues.
- [Architecture](docs/architecture.md) explains the application, retrieval and evaluation components.
- [Kaggle instructions](notebooks/kaggle/README.md) explain committed runs, configuration and saved outputs.
- [Research methods](docs/research-methods.md) defines the evaluation design and its limitations.
- [Research manuscript](research/README.md) describes the current IEEE LaTeX draft and its status.

## Evaluation results

| Run | Scope | Results |
| --- | --- | --- |
| Validation | 30 cases across 10 configurations | [Report and tables](reports/kaggle-validation-2026-12-22.md) |
| Stratified test | 48 cases across 10 configurations | [Report and tables](reports/kaggle-test-2026-12-22.md) |
| Answer reliability | 4 synthetic model cases and 3 live checks | [Report and outputs](reports/kaggle-reliability-2026-12-22.md) |

The stratified test recorded 42/48 correct reference decisions for the full system. It used an earlier revision than the answer-reliability checks. Decision agreement does not measure factual accuracy of every claim. The author-curated dataset contains related questions across splits. Independent annotation and a group-separated evaluation remain necessary for stronger research claims.

## Project layout

- `src/` contains the workspace, retrieval, verification, storage and model integrations.
- `web/` contains the browser interface.
- `benchmarks/` and `eval/` contain evaluation runners and historical evaluation outputs.
- `data/` contains the versioned corpus and evaluation datasets.
- `notebooks/kaggle/` contains executable evaluation notebooks.
- `reports/` contains run reports, metrics, figures and archives.
- `research/` contains the working IEEE manuscript and bibliography.
- `tests/` contains automated checks.

## Local checks

After setup, run the automated suite

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

A small orchestration check without a GPU or model

```powershell
.\.venv\Scripts\python.exe -m benchmarks.dual_gpu --mode mock --limit 2 --output reports/validation_mock_example
```

Use a new output directory for each run. Local workspace files and model weights are created separately from the source checkout. See [LICENSE](LICENSE) for project terms.
