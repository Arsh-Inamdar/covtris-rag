# COVTRIS-RAG

**COVerage-First TRI-State Verification, Dual-Polarity Retrieval & Grounded Chat Platform**

A local-first Retrieval-Augmented Generation workspace engineered for consumer laptops (6 GB VRAM via Ollama) and client hosts. It combines a minimalist ChatGPT/Claude-style conversational interface (dark graphite + light paper themes), persistent chat & query-vector storage (**Qdrant + SQLite / optional PostgreSQL**), free answer-format & repetition plugins, dual-polarity hybrid retrieval, and automatic multi-tier routing from uploaded documents and general knowledge to live open-web & RDAP search.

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
python eval/run_eval.py --mode ollama --dataset v2 --split val --suite paper --calibrate --nli-audit --save --num-ctx 1536 --output-dir eval/v2_val
```
See [COVTRIS_RAG_Final.pdf](paper/COVTRIS_RAG_Final.pdf) and [MENTOR_PROGRESS_BRIEF.md](paper/MENTOR_PROGRESS_BRIEF.md) for current empirical metrics and limitations.

---

## Troubleshooting

- **`running scripts is disabled on this system` on Windows**: Invoke Python directly via `.\.venv\Scripts\python.exe run.py` without `Activate.ps1`, or run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` for the current shell.
- **`bind: Only one usage of each socket address` on `ollama serve`**: Ollama is already running on port `11434` (likely started by the desktop app/service); simply run `.\.venv\Scripts\python.exe run.py`.
- **`ABSTAIN` on open-web or person lookups**: Ensure **Live Web & RDAP** is checked under `Settings & Plugins` (or pass `--web` in CLI). Note that public web search can only find indexed public profiles or pages, and strict mode abstains rather than fabricating unverified details.

---

## Copyright

Copyright (c) 2026 COVTRIS-RAG Authors. All Rights Reserved. See [LICENSE](LICENSE) and [COPYRIGHT_AND_PUBLICATION_GUIDE.md](COPYRIGHT_AND_PUBLICATION_GUIDE.md).
