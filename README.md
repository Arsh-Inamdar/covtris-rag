# COVTRIS-RAG

![COVTRIS-RAG evidence decision overview](docs/assets/covtris-overview.svg)

COVTRIS-RAG is a local workspace for evidence based question answering, document summaries and retrieval experiments. It combines lexical and semantic retrieval with a coverage check that can answer a question, correct a contradicted premise or abstain when the selected evidence cannot resolve the request.

## Start the workspace

Install Git, Python 3.10 or newer and [Ollama](https://ollama.com/download). Start Ollama, then run the setup command for your platform.

### Windows PowerShell

```powershell
git clone https://github.com/Arsh-Inamdar/covtris-rag.git
Set-Location covtris-rag
.\setup.ps1
```

### macOS or Linux

```bash
git clone https://github.com/Arsh-Inamdar/covtris-rag.git
cd covtris-rag
bash setup.sh
```

Setup creates a Python environment and offers to download `qwen3:4b` and `nomic-embed-text`. Model downloads need internet access and several gigabytes of storage. The workspace opens in your browser. On first use, choose a workspace name and local data folder. Saved settings take effect after the server restarts.

For a preview without models, use `.\setup.ps1 --mock` on Windows or `bash setup.sh --mock` on macOS and Linux. Add `--no-launch --skip-models` to install the Python environment without launching the workspace.

## How a question is handled

```mermaid
flowchart LR
    Q[Question and context] --> R{Select source}
    R --> W[Workspace or document]
    R --> L[Live sources when enabled]
    R --> C[Local corpus]
    R --> G[General response]
    C --> H[Hybrid retrieval]
    H --> V[Check coverage and premises]
    V --> D{Decision}
    D --> A[Answer]
    D --> F[Correct premise]
    D --> N[Abstain]
    W --> O[Response with source label]
    L --> O
    G --> O
    A --> O
    F --> O
    N --> O
```

The workspace can use a selected document, active settings, live sources or a labeled general response when the route allows it. Corpus retrieval combines BM25 and dense rankings, searches for supporting and counter-evidence, then checks the selected passages. Source labels help you inspect the route and evidence. [Read the architecture guide](docs/architecture.md) for the full flow.

## Use it

Ask a question in the browser, inspect the sources, or upload a document for a summary. Workspace settings control the data folder, context budget, output ceiling and default web-search preference. Changing the folder affects future data. Existing records remain in their original folder.

For a single command on Windows after setup

```powershell
.\.venv\Scripts\python.exe run.py --query "What does reciprocal rank fusion add?"
.\.venv\Scripts\python.exe run.py --query "Explain hybrid retrieval" --web
```

The CLI uses evidence by default. Add `--assistant-fallback` to permit a labeled model-memory response when evidence is missing. Run `run.py --help` for options. On macOS and Linux use `.venv/bin/python`.

## Explore the evaluation

The recorded stratified test compared ten configurations on 48 selected questions. The full system matched 42 reference decisions, as did the variant without claim auditing. These are decision labels from an author-curated collection. Related questions cross the original split, and the result does not measure factual accuracy of every generated claim.

[![Decision agreement for the stratified test](reports/artifacts/test-2026-12-22/plots/policy_accuracy.svg)](docs/results-gallery.md)

See the [results gallery](docs/results-gallery.md) for the confusion matrix, ablations and links to the underlying CSV files. The [Kaggle guide](notebooks/kaggle/README.md) explains how to run and download outputs.

| Run | Scope | Records |
| --- | --- | --- |
| [Validation](reports/kaggle-validation-2026-12-22.md) | 30 cases, 10 configurations | 300 configuration and case records |
| [Stratified test](reports/kaggle-test-2026-12-22.md) | 48 cases, 10 configurations | 480 configuration and case records |
| [Answer reliability](reports/kaggle-reliability-2026-12-22.md) | 4 synthetic model cases and 3 live checks | Later revision, reported separately |

## Find your way around

| Guide | What you will find |
| --- | --- |
| [Local setup](docs/local-setup.md) | Installation, workspace settings and startup help |
| [Architecture](docs/architecture.md) | Request routes, retrieval, verification and storage |
| [Results gallery](docs/results-gallery.md) | Recorded charts, metrics and interpretation |
| [Research methods](docs/research-methods.md) | Dataset, comparison design and limitations |
| [Group-separated evaluation](docs/grouped-evaluation.md) | Frozen diagnostic split and independent claim review |
| [Kaggle notebooks](notebooks/kaggle/README.md) | Run settings, saved outputs and downloads |
| [Research manuscript](research/README.md) | IEEE draft, build instructions and revision status |
| [Publication checklist](docs/publication-checklist.md) | Remaining decisions and research work before submission |

The source lives in `src/` and the browser interface in `web/`. Evaluation code is in `benchmarks/` and `eval/`, datasets in `data/`, and recorded outputs in `reports/`. Automated checks live in `tests/`.

## Local checks

After setup, run the automated suite on Windows

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

For a model-free runner check

```powershell
.\.venv\Scripts\python.exe -m benchmarks.dual_gpu --mode mock --limit 2 --output reports/validation_mock_example
```

Use `.venv/bin/python` on macOS or Linux and choose a new output directory for each run. Mock checks exercise the runner and do not measure model quality. See [LICENSE](LICENSE) for the project terms.
