<p align="center">
  <img src="docs/assets/covtris-banner.svg" alt="COVTRIS-RAG research workspace, showing question, evidence review and decision" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Arsh-Inamdar/covtris-rag/actions/workflows/install.yml"><img src="https://github.com/Arsh-Inamdar/covtris-rag/actions/workflows/install.yml/badge.svg" alt="Clean installation workflow"></a>
  <a href="https://github.com/Arsh-Inamdar/covtris-rag/actions/workflows/tests.yml"><img src="https://github.com/Arsh-Inamdar/covtris-rag/actions/workflows/tests.yml/badge.svg" alt="Test workflow"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="#request-flow">Request flow</a> · <a href="#recorded-results">Results</a> · <a href="#project-guide">Project guide</a> · <a href="docs/publication-checklist.md">Publication checklist</a>
</p>

COVTRIS-RAG is a local research workspace for question answering, document summaries and retrieval experiments. It combines lexical and semantic retrieval with coverage and premise checks. The corpus route can answer, correct a contradicted premise or abstain when the evidence is insufficient.

## Quick start

Install Git, Python 3.10 or newer and [Ollama](https://ollama.com/download). Start Ollama for live model answers. The setup script creates a local Python environment and offers to download `qwen3:4b` and `nomic-embed-text`. Model downloads require internet access and several gigabytes of free storage.

**Windows PowerShell**

```powershell
git clone https://github.com/Arsh-Inamdar/covtris-rag.git
Set-Location covtris-rag
.\setup.ps1
```

**macOS or Linux**

```bash
git clone https://github.com/Arsh-Inamdar/covtris-rag.git
cd covtris-rag
bash setup.sh
```

The launcher opens the workspace in your browser. Choose a workspace name and local data folder on first use, save the settings and let the launcher restart the workspace. Changing the folder affects future data and does not move existing records.

### Preview without a model

Use `.\setup.ps1 --mock` on Windows or `bash setup.sh --mock` on macOS and Linux. Mock mode exercises the interface with deterministic responses. It does not measure model quality.

### Check an installation

Run `.\setup.ps1 --doctor` on Windows or `bash setup.sh --doctor` on macOS and Linux. The check reports the local Python environment, dependencies and default Ollama models without installing anything. Add `--mock` to skip the model check. For installation options and troubleshooting, see the [local setup guide](docs/local-setup.md).

## Request flow

![Corpus request flow from source routing through retrieval and verification to the response decision](docs/assets/request-flow.svg)

The workspace can route a request to an uploaded document, active settings, live sources when enabled, the local corpus or a labeled general response. Corpus retrieval combines BM25 and dense rankings, searches for support and counter-evidence, then checks coverage. Source labels make the route and evidence inspectable. The [architecture guide](docs/architecture.md) describes the full flow.

## Recorded results

The recorded stratified test compared ten configurations on 48 selected questions. The full system matched 42 reference decisions, as did the variant without claim auditing. These are decision labels from an author-curated collection. Related questions cross the original split, and the result does not measure factual accuracy of every generated claim.

[![Decision agreement for the 48-case stratified test](reports/artifacts/test-2026-12-22/plots/policy_accuracy.svg)](docs/results-gallery.md)

| Run | Scope | Evidence |
| --- | --- | --- |
| [Validation](reports/kaggle-validation-2026-12-22.md) | 30 cases, 10 configurations | 300 configuration and case records |
| [Stratified test](reports/kaggle-test-2026-12-22.md) | 48 cases, 10 configurations | 480 configuration and case records |
| [Answer reliability](reports/kaggle-reliability-2026-12-22.md) | 4 synthetic model cases, 3 live or direct checks | Later revision, reported separately |

The [results gallery](docs/results-gallery.md) links the matrices, ablations and underlying data. A [local grouped diagnostic](reports/local-grouped-science-validation.md) covers three science validation cases. The [grouped evaluation workflow](docs/grouped-evaluation.md) reuses existing questions. Independent questions and human claim ratings remain outstanding.

## Project guide

| Explore | Contents |
| --- | --- |
| [Local setup](docs/local-setup.md) | Installation, diagnostics and startup help |
| [Architecture](docs/architecture.md) | Request routes, retrieval, verification and storage |
| [Results gallery](docs/results-gallery.md) | Recorded charts, metrics and interpretation |
| [Research methods](docs/research-methods.md) | Evaluation design and limitations |
| [Group-separated evaluation](docs/grouped-evaluation.md) | Frozen diagnostic split and two-rater review |
| [Research intake](docs/research-intake.md) | Prepare and validate a new evaluation dataset |
| [Kaggle notebooks](notebooks/kaggle/README.md) | Run settings, saved outputs and downloads |
| [IEEE manuscript](research/README.md) | Editable paper, PDF and build instructions |
| [Publication checklist](docs/publication-checklist.md) | Evidence, ownership and submission milestones |

## Run locally

After setup, a single query can be run from the command line

```powershell
.\.venv\Scripts\python.exe run.py --query "What does reciprocal rank fusion add?"
```

Use `.venv/bin/python` on macOS or Linux. The CLI defaults to evidence-based responses. See `run.py --help` for optional web and general-response settings.

For a model-free installation check, run `.\.venv\Scripts\python.exe scripts/smoke_install.py` on Windows or `.venv/bin/python scripts/smoke_install.py` on macOS and Linux. The check starts an isolated mock workspace and exercises its page, health response and a query. Add `--live` to exercise the installed Ollama models.

The application is in `src/`, the interface in `web/`, evaluation code in `benchmarks/` and `eval/`, and recorded outputs in `reports/`.

## Project terms

See [LICENSE](LICENSE) for the current rights and redistribution terms. The repository does not yet provide a general redistribution license. Confirm ownership and permissions before distributing copies or publishing third-party material.
