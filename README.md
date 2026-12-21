# COVTRIS-RAG

**COVerage-First TRI-State Verification, Dual-Polarity Retrieval & Grounded Chat Platform**

A local-first Retrieval-Augmented Generation workspace engineered for consumer laptops (6 GB VRAM via Ollama) and client hosts. It combines a minimalist ChatGPT/Claude-style conversational interface (dark graphite + light paper themes), persistent chat & query-vector storage (**Qdrant + SQLite / optional PostgreSQL**), free answer-format & repetition plugins, dual-polarity hybrid retrieval, and automatic multi-tier routing from uploaded documents and general knowledge to live open-web & RDAP search.

---

## Local workspace setup and document summaries

For Windows, extract the release ZIP and double-click start-covtris.cmd. For macOS or Linux, run bash setup.sh from the extracted folder. A source checkout can use the same launchers.

Install Python 3.10 or newer and Ollama first. Open Ollama before launching. The launcher creates a local Python environment, installs dependencies and offers to download the two default models if they are missing. Model downloads need internet access and several GB of free space. The browser opens the local workspace when the server is ready. No account is required.

The first-run setup has three steps for a local workspace name, a storage folder and model limits, then review. Goals, the document library and workspace settings each have their own screen. A launcher-managed session restarts automatically after settings are saved. If you start the server directly, restart it yourself to apply storage or model-limit changes.

Use bash setup.sh --mock or .\setup.ps1 --mock to preview the interface without Ollama. The preview still installs Python dependencies. To install dependencies only, pass --no-launch --skip-models.

Upload a PDF, TXT or Markdown file and ask “Summarize this PDF in detail.” The summary processes extracted text in page order and saves sections in the document library. Ask “Make it longer” to start a more detailed version. With multiple files, include the filename. Open the document library to pause, resume or export a summary. A longer request can take considerably more time and the model may still omit details. Scanned pages, diagrams and tables require separate extraction or review. The page-coverage note reports how many pages supplied substantial text.

To rebuild a local source ZIP, run python -m src.package_release. It includes the launchers, source, sample corpus and Kaggle notebooks. It excludes local workspace data and installed environments. The ZIP is intended for source installation and requires the prerequisites above. Before sharing publicly, review the repository license and the rights to all included material.

## Research and release checklist

1. Create an independently reviewed evaluation set with questions, expected claims, source passages and cases where the system should abstain. Split related questions together. The existing v2 validation and test splits share 15 non-empty `pair_id` groups (45 cases: 18 validation and 27 test), so current results are exploratory.
2. Compare dense-only, BM25-only, hybrid retrieval and the complete system using the same model, documents and generation settings. Report retrieval recall, claim accuracy, citation support, abstention and latency with sample sizes and uncertainty.
3. Evaluate document summaries separately. Check coverage across pages, missing key claims, citation accuracy and performance on long documents. Scans, figures and complex tables need additional extraction and separate evaluation.
4. Run the Kaggle pilot before a full benchmark. Record the hardware, model versions, dataset revision and configuration. Preserve outputs and disclose incomplete runs.
5. Before public distribution, resolve the license owner placeholder and review rights for the corpus, datasets and dependencies. Create a versioned GitHub Release with the rebuilt ZIP and installation instructions. Test installation on a clean device first.

For the included offline checks, run python -m unittest tests.test_workspace_features tests.test_workspace_http tests.test_source_workspace tests.test_general_answers tests.test_rag_answer_quality tests.test_document_summary_flow from the extracted project folder after installing dependencies.

## Workspace settings and current answers

For Qwen3:4b, start with 8,192 context tokens and a 2,048-token output ceiling. Measure memory use and answer quality before increasing either. The workspace name and folder do not improve factual accuracy. Enable web search for current questions and use Agent Assist for clearly labeled general knowledge. Time-sensitive questions require relevant live evidence. If search is unavailable or fails, the system reports that it could not verify the answer.

The application uses the local clock for the current date. It rejects unrelated live results and requires a matching year and trend language for trend questions. These checks are conservative heuristics and can still reject useful sources or accept weak ones.

## Two-GPU Kaggle pilot

Open notebooks/kaggle/covtris_dual_gpu_pilot.ipynb and select T4 x2 if available. Enable Internet for the first run or attach the project and model files. The default runs two validation cases with one process per GPU and disjoint groups of systems. Download the results ZIP from Kaggle Output.

For a larger validation run set COVTRIS_DUAL_LIMIT=0 and increase COVTRIS_DUAL_MINUTES. Freeze settings using validation before setting COVTRIS_DUAL_SPLIT=test and COVTRIS_VALIDATION_FROZEN=1. Concurrent latency is not comparable to isolated latency. The runner does not calibrate thresholds automatically.

Local orchestration smoke test

    python -m benchmarks.dual_gpu --mode mock --limit 1 --output reports/dual_gpu_smoke

## Quality checks and Kaggle

The new [quality smoke notebook](notebooks/kaggle/covtris_quality_smoke.ipynb) runs ten original, synthetic cases covering retrieval, multi-source questions and missing evidence. Start with two cases to estimate runtime. Set `COVTRIS_PROJECT_REF` to the branch containing these changes, or attach a project checkout as a Kaggle input. The notebook installs the optional dependencies and exports a ZIP of the run results.

Run the same checks from a project checkout with Ollama available.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.quality_suite --backend ollama --mode rag --cases 2
```

Use `--mode retrieval` for retrieval diagnostics only, and `--cases 10` for the full smoke set. Each run saves a manifest, JSONL results and a summary under `eval/runs/`. To resume, supply the same `--run-dir`, settings and `--resume`. Source or setting changes require a new run directory.

The smoke set is intended for regression checks. Its literal term coverage does not establish factual correctness, and ten authored cases cannot establish general reliability. Review individual answers and use the larger benchmark described in [Kaggle benchmark guidance](notebooks/kaggle/README.md) for exploratory comparisons.

## Workspace controls

The interface includes a light and dark ink-blue theme, saved-chat filtering, Markdown conversation export, prompt reuse and browser-local answer ratings. Evidence chips distinguish cited passages from other retrieved candidates. Open the Inspector to view all retrieved passages. Press `Ctrl+K` or `Cmd+K` to focus the composer.

## Publication note

The repository currently includes a proprietary license with an unresolved owner placeholder. Confirm ownership and the intended license before making the repository public. The benchmark labels and source material also require independent review before publication claims.

---

## Core Architecture

1. **Tier 1 — Uploaded Documents Vector Store (`src/vector_db.py`, `src/pdf_store.py`)**:
   - Embedded **Qdrant** (`data/qdrant_db`, `covtris_documents` collection) + SQLite metadata registry with `pypdf` extraction (up to **50 MB / 500 pages / 2,500 chunks** per `.pdf`, `.txt`, or `.md` file).
   - Document-scoped queries lock cleanly onto uploaded files, while unrelated questions route automatically to Tier 2 or Tier 3.
2. **Tier 2 — Dual-Polarity Hybrid Corpus (`src/retriever.py`, `data/multidomain_corpus.json`)**:
   - Combines Okapi BM25 + 768-dim dense cosine similarity via Reciprocal Rank Fusion (RRF), lexical specificity weighting, batch query-vector caching, and balanced rule/exception evidence packing across web protocols, software/DevOps, AI/ML, science, biomedical, cybersecurity, finance, and law.
3. **Tier 3 — Smart Live Open-Web & RDAP Fallback (`src/web_fallback.py`)**:
   - Enabled by default in the Web UI (`Live Web & RDAP` + `Docs + Web Enrichment`) and opt-in via `--web` in the CLI.
   - Concurrently queries free zero-API-key web search (**Bing Web RSS** & DuckDuckGo HTML fallback), **GitHub Users** (`per_page=5` with website/location extraction), Wikipedia, DuckDuckGo Instant Answers, Wikidata, Google News RSS, OpenAlex, arXiv, Federal Register, and authoritative **RDAP** domain registration registries—filtered by prompt-injection sanitization, credibility scoring, and query relevance gates.
4. **Coverage-First Verifier & Free Format Plugins (`src/verifier.py`, `src/llm_client.py`, `src/format_plugins.py`)**:
   - Evaluates coverage prior to premise contradiction (`ANSWER`, `REFUTE_PREMISE`, `ABSTAIN`).
   - Filters untagged internal model planning preambles in both live SSE token streams and completed answers, applies token-level `repeat_penalty=1.18` in Ollama, and formats answers using **RepetitionGuard** + **MarkdownStructure** + optional zero-key **LanguageToolFreePlugin**.
5. **Persistent Chats & Query Vector DB (`src/chat_store.py`, `src/vector_db.py`)**:
   - Saves conversations, verified answers, gate telemetry, and embedded query vectors in SQLite (`data/chat_history.db`, or PostgreSQL via `DATABASE_URL`) + Qdrant (`covtris_queries`).

---

## Prerequisites

- **Python** 3.10+ and **Git**
- **Ollama** ([ollama.com/download](https://ollama.com/download)) with models:
  - `qwen3:4b` (chat / verification)
  - `nomic-embed-text:latest` (768-dim dense embeddings)
- Optional: **Docker** (`docker compose up --build`) or **PostgreSQL** (`DATABASE_URL`).
- No GPU? You can still run the Web UI & test suite immediately in mock mode (`--mode mock`).

---

## Quick Installation & Launch

### 1. Clone the Repository
```bash
git clone https://github.com/<YOUR_USERNAME>/COVTRIS-RAG.git
cd COVTRIS-RAG
```

### 2. One-Command Setup
- **Windows (PowerShell):**
  > If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or call `.\.venv\Scripts\python.exe` directly (never required to run `Activate.ps1`).
  ```powershell
  .\setup.ps1
  ```
- **macOS / Linux:**
  ```bash
  chmod +x setup.sh && ./setup.sh
  ```

### 3. Manual Setup (All Platforms)
```bash
python -m venv .venv
```
Install packages and pull Ollama models:
```powershell
# Windows (no Activate.ps1 needed)
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```
```bash
# macOS / Linux
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```
Pull the local models and start Ollama (if not already running as a background service):
```bash
ollama pull qwen3:4b
ollama pull nomic-embed-text:latest
ollama serve
```
*(If `ollama serve` prints `bind: Only one usage of each socket address...`, Ollama is already running on `127.0.0.1:11434` — keep using it directly.)*

### 4. Start the Web App
```powershell
# Windows
.\.venv\Scripts\python.exe run.py
```
```bash
# macOS / Linux
./.venv/bin/python run.py
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

For UI exploration without Ollama:
```bash
python -m src.web_ui --mode mock
```

---

## Web UI Navigation Guide

- **Left Sidebar (`+ New Chat`, History, Files, Settings & Plugins)**:
  - **`+ New Chat`** starts a clean thread; **`Light mode` / `Dark mode`** switches themes (`#themeBtn`).
  - **History** reloads any persisted conversation from SQLite/PostgreSQL.
  - **Files (`+ Upload PDF / TXT / MD`)** uploads and embeds documents into persistent Qdrant (`covtris_documents`) up to `50 MB / 500 pages / 2,500 chunks`.
  - **Settings & Plugins** (essential plugins enabled by default):
    - *Pipeline*: choose `COVTRIS-RAG (Default)`, `Hybrid Baseline`, or `Dense Baseline`.
    - *Live Web & RDAP* (**On by default**): searches Bing Web RSS, GitHub Users, Wikipedia, Wikidata, Google News, OpenAlex, and RDAP automatically when local files/corpus lack coverage.
    - *Docs + Web Enrichment* (**On by default**): blends uploaded document chunks with supplementary web sources.
    - *LanguageTool Plugin (Free)* (**On by default**): grammar/style checking via free zero-key `api.languagetool.org` alongside built-in *Format & Repetition Guard*.
    - *Model Memory Fallback* (**Optional opt-in**): allows unverified assistant answers when neither local docs nor live web search verify a query.
- **Main Chat Canvas**:
  - Clicking any welcome starter chip pre-fills the prompt box cleanly so you can finish typing your question before sending (`Enter` sends & clears the input immediately; `Shift+Enter` adds a newline).
  - Click `Stop` while streaming if you want to cancel a slow generation cleanly.
- **Right Inspector Drawer (`Inspector` & `DB & Vectors`)**:
  - **Evidence**: displays exact retrieved passages, relevance scores, and clickable live web source links.
  - **Gate & NLI**: inspects presupposition checks, `lexical_specificity`, and `disagreement_entropy`.
  - **Format**: inspects RepetitionGuard, MarkdownStructure, LanguageTool notes, and grounding score.
  - **Database**: shows live SQLite/PostgreSQL + Qdrant counts, searches semantically similar past queries, and lets you index custom knowledge snippets manually.

---

## Single-Query CLI & Docker Usage

CLI defaults to strict evidence-grounded behavior (safe for scripts & verification):
```bash
# Strict local corpus query
python run.py --query "What is the World Wide Web (WWW)?"

# Enable live open-web / RDAP fallback
python run.py --web --query "When was example.com registered?"

# Explicit opt-in unverified model memory when sources are absent
python run.py --assistant-fallback --query "Draft a quick study plan for Python"

# Adjust response budget / hard token cap
python run.py --max-tokens 2000 --query "Explain REST vs GraphQL in 500 words"
python run.py --max-tokens 400 --strict-token-cap --query "Explain DNS in 1500 words"
```

Docker deployment (uses `.env.example` and exposes port `8000`):
```bash
docker compose up --build
```

---

## REST API Endpoints

- `GET /api/health` — Engine status, active model, vector backend, and live `db_stats`.
- `GET /api/conversations` & `GET /api/conversations/<id>` — List & reload persisted chat threads.
- `POST /api/conversations/delete` — Delete a saved conversation.
- `GET /api/queries` & `POST /api/queries/similar` — Inspect stored query logs & semantic similarity over Qdrant/SQLite vectors.
- `GET /api/db/stats` — Live SQLite/PostgreSQL and Qdrant collection metrics.
- `GET /api/documents`, `POST /api/documents/upload`, `POST /api/documents/delete` — Manage `.pdf`, `.txt`, and `.md` files.
- `POST /api/query` & `POST /api/chat/stream` — Synchronous JSON & SSE streaming execution (`stage`, `evidence`, `verification`, `format_report`, `audit`, `db_persisted`, `done`).

---

## Repository Layout

```text
COVTRIS-RAG/
├── run.py                  # Main CLI & Web UI entrypoint
├── setup.ps1 / setup.sh    # Automated venv, dependency & Ollama model setup scripts
├── .env.example            # Client-host environment configuration template
├── requirements.txt        # Core Python dependencies (qdrant-client, pypdf, optional psycopg)
├── Dockerfile / docker-compose.yml
├── src/                    # Core engine (config, pipeline, retriever, verifier, web_fallback, llm_client, format_plugins, chat_store, vector_db, pdf_store, web_ui)
├── web/index.html          # Minimalist ChatGPT-style responsive frontend
├── data/                   # Multi-domain corpus & benchmark datasets (multidomain_corpus.json, corpus_v2.json, eval_v2.json)
├── eval/                   # Reproducible benchmark harness & held-out reports
├── tests/                  # Automated unittest suite
└── paper/                  # Manuscript PDF and research summary notes
```

---

## Tests & Benchmarks

Run the full automated unit & integration test suite:
```bash
python -m unittest discover -s tests -v
```
Run reproducible evaluation benchmarks (requires Ollama):
```bash
python eval/run_eval.py --mode ollama --dataset v2 --split val --suite paper --calibrate --nli-audit --save --num-ctx 1536 --output-dir eval/runs/v2-val-review
```

New runs require a fresh output directory. The harness refuses to overwrite historical results unless `--resume` is used with the original configuration and matching run fingerprint. `--mode mock` supports quick offline execution; `--mode transformers` uses the optional Hugging Face backend. Install the latter with `python -m pip install -e ".[kaggle]"` (PowerShell: `python -m pip install -e '.[kaggle]'`). Kaggle provides PyTorch in its GPU runtime; for other machines, install a PyTorch build compatible with the machine's CPU/CUDA setup before selecting Transformers mode.

The all-systems suite includes:

| ID | System | Comparison |
|---|---|---|
| B0 | LLM-only | Generator answer without retrieved context |
| B1 | BM25 | Sparse-only retrieval and answer generation |
| B2 | Dense | Dense-only retrieval and answer generation |
| B3 | Hybrid | Existing BM25 + dense reciprocal-rank-fusion baseline |
| B4 | FVA-RAG-style | Existing adversarial-query / falsification-inspired baseline |
| P1 | COVTRIS-RAG | Full dual-polarity retrieval and tri-state verification |
| A1 | No decomposition | Uses direct query keywords in place of premise decomposition |
| A2 | No counter-evidence | Turns off the falsifying retrieval branch |
| A3 | No coverage gate | Bypasses coverage abstention while retaining contradiction checks |
| A4 | No claim audit | Disables the post-answer claim-audit setting; interpret its effect on audit metrics only |

Run a tiny deterministic pilot across the suite:

```bash
python eval/run_eval.py --mode mock --dataset v2 --split val --suite all --limit 1 --save --output-dir eval/runs/mock-pilot
```

### Benchmark data and interpretation

`eval_v2.json` has 150 author-curated cases marked as preliminary and not externally expert-reviewed. It is class-balanced across five domains, with 30 validation and 120 test cases. Fifteen non-empty `pair_id` groups cross the split boundary, covering 45 cases (18 validation and 27 test), so the splits are not fully independent at the pair/concept level. Some related groups contain more than two cases. One hundred cases have supporting-evidence IDs; the remaining 50 cannot contribute to retrieval relevance metrics. The benchmark reports annotation denominators and excludes unlabeled cases from retrieval metrics.

Decision-label metrics (including false-premise refutation and correct abstention) use the current dataset labels. The “unsupported answer” measure is explicitly a proxy: an answer on a case whose expected decision is REFUTE_PREMISE or ABSTAIN. It is not a human review of each generated factual claim. Paired bootstrap comparisons resample pair groups where available; they do not fix the cross-split pair overlap.

The checked-in `eval/v2_val` and `eval/v2_test` folders are historical 2026-12-09 Ollama artifacts, recorded before the current hardening work. Keep them separate from new run-stamped outputs. Do not cite preliminary pilot results as publication findings. See [ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md), [PROJECT_IMPLEMENTATION_ROADMAP.md](PROJECT_IMPLEMENTATION_ROADMAP.md), and [PROJECT_STATUS.md](PROJECT_STATUS.md) for implementation details and known gaps.

### Kaggle GPU benchmark

The notebook starts with a one-case-per-system pilot, detects the current runtime, and supports checkpointing, resume fingerprints, optional 4-bit model loading, deadline control, and separate validation/test output directories. Its full mode calibrates on all validation cases and then evaluates a 15-case stratified test sample by default. On the local RTX 3050 pilot, that workload extrapolates to about 4 hours 22 minutes before hardware and query variation; this is a low-confidence estimate from one grounded-valid case. Enable Kaggle Internet for repository and model downloads and select a GPU accelerator. The default model choices are Qwen3-4B-Instruct-2507 on GPU and Qwen3-0.6B for CPU fallback. Kaggle hardware, quotas, and GPU availability vary; use the pilot and deadline markers before expanding the test sample.

See the [Kaggle setup guide](notebooks/kaggle/README.md) and [Kaggle notebook](notebooks/kaggle/covtris_rag_benchmark.ipynb). The notebook's configured branch must exist publicly on GitHub before Kaggle can clone it.

Run CI checks locally with:
```bash
python -m compileall -q src eval benchmarks run.py
python -m unittest discover -s tests -v
python -m pip check
```

---

## Troubleshooting

- **`running scripts is disabled on this system` on Windows**: Invoke Python directly via `.\.venv\Scripts\python.exe run.py` without `Activate.ps1`, or run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` for the current shell.
- **`bind: Only one usage of each socket address` on `ollama serve`**: Ollama is already running on port `11434` (likely started by the desktop app/service); simply run `.\.venv\Scripts\python.exe run.py`.
- **`ABSTAIN` on open-web or person lookups**: Ensure **Live Web & RDAP** is checked under `Settings & Plugins` (or pass `--web` in CLI). Note that public web search can only find indexed public profiles or pages, and strict mode abstains rather than fabricating unverified details.

---

## Copyright

Copyright (c) 2026 COVTRIS-RAG Authors. All Rights Reserved. See [LICENSE](LICENSE) and [COPYRIGHT_AND_PUBLICATION_GUIDE.md](COPYRIGHT_AND_PUBLICATION_GUIDE.md).


## Local workspace and document jobs

On first launch, COVTRIS offers a workspace setup dialog. You can choose an absolute local folder, a name, context and output budgets, and the default web setting. Close the dialog to keep the existing defaults. Changes take effect after restarting the server. Changing folders does not move existing chats, documents, or goals. Workspace goals are shared within the local server. The local workspace_settings.json file contains the chosen path and should be kept out of public submissions. Back up or copy the old workspace separately if needed.

Install the updated dependencies and start the interface from the project folder.

    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m src.web_ui

Open Workspace to manage goals, milestones, and document jobs. In chat, try “Create a goal to finish the project with 3 milestones”, “Show my goals”, “Mark milestone Review complete”, or “What did we accomplish yesterday”. Generated milestones are suggestions. If the model cannot produce a valid plan, COVTRIS creates clearly labeled starter titles that you can edit. Activity summaries reflect recorded workspace changes.

Upload a PDF, TXT, or Markdown file and start a summary in Document jobs. Large summary requests for a single uploaded document also start a resumable job. Each section is saved locally. Pause or resume from the panel, and download Markdown, Word, or PDF. The target word count is approximate. Source length and model limits can make a requested length impractical. Exports support headings and paragraphs with basic Markdown formatting.

Use the chat search field to search saved message text as well as titles. The Export control on an answer offers Markdown, Word, and PDF. The existing model selector shows the active model. Ask “List available models” to see locally installed models when using Ollama.

Context and output settings are upper bounds. Larger values can increase memory use and latency, and the model may have its own limits. The application may use a smaller output budget for ordinary questions. Web searches are attempted when explicitly requested or when current information is needed. If sources cannot support a reliable answer, inspect the sources and the status shown in the interface.

### Workspace evaluation

Run a small synthetic routing check with the local model.

    .\.venv\Scripts\python.exe -m src.workspace_eval --backend ollama --output reports/workspace-evaluation.json

Use `--backend mock` for an offline wiring check. The mock does not measure answer quality. The report records route matches, keyword coverage, latency, and peak traced Python memory. Keyword coverage is not factual grading, and Python memory excludes Ollama and native allocations. The five cases are a smoke check. Use the existing benchmark workflows for broader evaluation.
