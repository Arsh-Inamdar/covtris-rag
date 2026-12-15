# COVTRIS-RAG

**COVerage-First TRI-State Verification, Dual-Polarity Retrieval & Grounded Chat Platform**

A local-first Retrieval-Augmented Generation workspace engineered for consumer laptops (6 GB VRAM via Ollama) and client servers. It combines a minimalist ChatGPT/Claude-style conversational UI (neutral dark graphite + light paper toggle), persistent chat & query-vector storage (**Qdrant + SQLite / optional PostgreSQL**), free answer-format & anti-repetition plugins, dual-polarity retrieval, and strict closed-corpus abstention guarantees.

---

## Core Architecture

1. **Tier 1 — Persistent Document Vector DB (`src/vector_db.py`, `src/pdf_store.py`)**:
   - Embedded **Qdrant** (`data/qdrant_db`, `covtris_documents` collection) + SQLite metadata registry and `pypdf` extraction (up to **50 MB / 500 pages / 2,500 chunks** per file).
   - Relevance-gated: explicit document questions lock to uploaded files, while unrelated questions route cleanly to the corpus or optional live web fallback.
2. **Tier 2 — Dual-Polarity Hybrid Retrieval (`src/retriever.py`)**:
   - Okapi BM25 + 768-dim dense cosine similarity fused via Reciprocal Rank Fusion (RRF), adaptive lexical specificity weighting, batch query-vector caching, and balanced support/exception context packing.
3. **Tier 3 — Parallel Open-Web & RDAP Fallback (`src/web_fallback.py`)**:
   - Zero-API-key concurrent search across Wikipedia, DuckDuckGo Instant Answers, Wikidata, Google News RSS, OpenAlex, arXiv, GitHub, Federal Register, and authoritative **RDAP** domain registration lookups, filtered by prompt-injection sanitization and credibility scoring.
4. **Coverage-First Verifier, Structured Synthesis & Free Format Plugins (`src/verifier.py`, `src/pipeline.py`, `src/format_plugins.py`)**:
   - Verifies corpus coverage prior to premise contradiction (`ANSWER`, `REFUTE_PREMISE`, `ABSTAIN`).
   - Enforces token-level `repeat_penalty=1.18` in Ollama and ChatGPT/Claude-structured Markdown prompts (`###` headings, concise `- **Lead-in:**` bullets, inline citations).
   - Automatically runs local free format plugins (**RepetitionGuard** + **MarkdownStructure**) plus optional opt-in **LanguageToolFreePlugin** (free zero-key `api.languagetool.org` check).
5. **Persistent Conversations & Query Vector DB (`src/chat_store.py`, `src/vector_db.py`)**:
   - Persists every multi-turn conversation, answer, telemetry, and embedded user query vector in SQLite (`data/chat_history.db`, or optional PostgreSQL via `DATABASE_URL`) and Qdrant (`covtris_queries`), powering persistent chat reload and semantic similar-query lookup.

---

## Clone & Run Locally (Quick Start)

### Option A: One-Command Setup Script
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd covtris-rag
```
- **Windows (PowerShell):**
  ```powershell
  .\setup.ps1
  ollama serve
  .\.venv\Scripts\python.exe run.py
  ```
- **macOS / Linux:**
  ```bash
  chmod +x setup.sh && ./setup.sh
  ollama serve
  ./.venv/bin/python run.py
  ```

### Option B: Manual Setup
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3:4b
ollama pull nomic-embed-text:latest
ollama serve
python run.py
```
Open `http://127.0.0.1:8000` in your browser. (You can also test immediately without GPU/Ollama via `python -m src.web_ui --mode mock`.)

### Option C: Single-Query CLI or Docker
```bash
python run.py --query "Within how many hours must GDPR Article 33 breaches be reported?"
# Optional flags: --web  --assistant-fallback  --max-tokens 2000  --strict-token-cap

docker compose up --build
```

---

## REST API Endpoints

- `GET /api/health` — Engine status, model, vector backend, and live DB counts (`db_stats`).
- `GET /api/conversations` & `GET /api/conversations/<id>` — List & reload persisted chat threads.
- `POST /api/conversations/delete` — Delete a saved conversation.
- `GET /api/queries` & `POST /api/queries/similar` — Inspect stored query logs & semantic similarity over query vectors.
- `GET /api/db/stats` — Live SQLite/PostgreSQL and Qdrant collection statistics.
- `GET /api/documents`, `POST /api/documents/upload`, `POST /api/documents/delete` — Manage `.pdf`, `.txt`, `.md` files.
- `POST /api/query` & `POST /api/chat/stream` — Synchronous & SSE streaming query execution (`stage`, `evidence`, `verification`, `format_report`, `audit`, `db_persisted`, `done`).

---

## Tests & Research Benchmarks

```bash
python -m unittest discover -s tests -v
python eval/run_eval.py --mode ollama --dataset v2 --split val --suite paper --calibrate --nli-audit --save --num-ctx 1536 --output-dir eval/v2_val
```

See [COVTRIS_RAG_Final.pdf](paper/COVTRIS_RAG_Final.pdf) and [MENTOR_PROGRESS_BRIEF.md](paper/MENTOR_PROGRESS_BRIEF.md) for current experimental metrics and limitations.

---

## Copyright

Copyright (c) 2026 COVTRIS-RAG Authors. All Rights Reserved. See [LICENSE](LICENSE) and [COPYRIGHT_AND_PUBLICATION_GUIDE.md](COPYRIGHT_AND_PUBLICATION_GUIDE.md).
