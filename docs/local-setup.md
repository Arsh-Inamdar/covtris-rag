# Local setup and use

## Setup overview

```mermaid
flowchart LR
    A[Clone repository] --> B[Run setup script]
    B --> C[Install Python environment]
    C --> D[Prepare Ollama models]
    D --> E[Open workspace]
    E --> F[Choose local data folder]
    F --> G[Save settings and restart]
```

Use the mock option for a model-free preview. The live workspace requires the models and a running Ollama service.

## Installation check

Run `.\setup.ps1 --doctor` on Windows or `bash setup.sh --doctor` on macOS and Linux. The check makes no installations. It checks the environment, dependency consistency and the two default models. Add `--mock` to skip the model check. A nonzero exit code means the check needs attention.

To exercise the workspace in an isolated temporary copy, run

```powershell
.\.venv\Scripts\python.exe scripts/smoke_install.py
```

Use `.venv/bin/python scripts/smoke_install.py` on macOS or Linux. Add `--live` to load the installed Ollama models and submit one corpus question. The first live run can take several minutes while passages are indexed. The smoke check verifies startup and response delivery. It does not establish answer accuracy.

The [clean installation workflow](../.github/workflows/install.yml) runs the setup and mock smoke check on Windows, macOS and Linux with Python 3.10 and 3.12. Its GitHub Actions results provide the current status for those environments. Ollama installation and model availability depend on the device.

## Requirements

Install Python 3.10 or newer, Git and Ollama. Start Ollama before launching live mode. The default models are `qwen3:4b` for answers and `nomic-embed-text` for embeddings. Allow several gigabytes for models and additional space for the Python environment and workspace data.

## Windows

Open PowerShell in a directory where you want the project checkout.

```powershell
git clone https://github.com/Arsh-Inamdar/covtris-rag.git
Set-Location covtris-rag
.\setup.ps1
```

The script creates `.venv`, installs requirements and checks for the default models. Confirm the model downloads when prompted. The workspace opens in the browser after startup. To start it again from the checkout, run `.\start-covtris.cmd` or `.\setup.ps1`.

## macOS and Linux

```bash
git clone https://github.com/Arsh-Inamdar/covtris-rag.git
cd covtris-rag
bash setup.sh
```

Use `bash setup.sh --mock` for a model-free preview. Use `bash setup.sh --no-launch --skip-models` to install Python dependencies only. Windows accepts the same flags with `.\setup.ps1`.

On Linux, install your distribution's Python virtual-environment package if `venv` or `ensurepip` is unavailable. On Windows, the launcher checks `python` and the Python launcher for a supported interpreter.

## Workspace settings

On first use, choose a workspace name and an absolute local folder. The context setting controls how much input can be supplied to the model. The output setting is a ceiling. The answer planner may use fewer tokens for a short request. Web search can be enabled by default for current questions. Changing the folder affects future data and does not move existing records.

Save the settings and restart the server when prompted. The managed launcher handles the restart. If you start the web server directly, stop it and start it again.

## Command-line queries

With the environment installed and Ollama running

```powershell
.\.venv\Scripts\python.exe run.py --query "Explain reciprocal rank fusion"
.\.venv\Scripts\python.exe run.py --query "Explain hybrid retrieval" --web
.\.venv\Scripts\python.exe run.py --help
```

On macOS or Linux use `.venv/bin/python`. The CLI defaults to evidence-based responses. The optional `--assistant-fallback` permits labeled model-memory answers. The `--web` flag enables web fallback for CLI queries.

## Common startup issues

- If Python is missing, install Python 3.10 or newer and reopen the terminal.
- If Ollama is unavailable, open the Ollama application and check that `ollama list` works.
- If a model is missing, run `ollama pull qwen3:4b` and `ollama pull nomic-embed-text`, then launch again.
- If the browser does not open, use the local address printed by the launcher. Stop the running launcher with Ctrl+C before starting another instance.
- If an answer takes a long time, try a smaller context budget and check available memory. The first request can take longer while the model loads.
- If a document is unavailable after changing folders, select its original workspace folder. Existing data is not moved automatically.

## Verification

Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` on Windows or `.venv/bin/python -m unittest discover -s tests -v` on macOS or Linux. For research runs, follow the [Kaggle instructions](../notebooks/kaggle/README.md).

## Where to go next

- [Architecture](architecture.md) shows how requests and evidence move through the workspace.
- [Results gallery](results-gallery.md) explains the recorded charts and where to find their data.
- [Research methods](research-methods.md) describes the evaluation design and its limits.
