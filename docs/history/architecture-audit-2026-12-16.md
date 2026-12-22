# COVTRIS-RAG Architecture and Research Audit

Audit date: 2026-12-16
Inspected revision: `2ef8b82df08a254c0a9423f0873371cab7d9425c` (`main`, also the observed `origin/main` head)
Audit branch: `codex/covtris-rag-engineering-20261216`

This audit describes the checked-in implementation and artifacts. It does not treat README statements or historical measurements as proof of current behavior.

## Repository and environment

- The repository is a Python project with a flat `src/` package, CLI/Web UI entry points, local JSON corpora, a large integrated unittest module, evaluation scripts, and a LaTeX manuscript plus archived drafts and PDFs.
- The initial working tree was clean. A development branch was created before tracked project-file changes. Local `main` and remote `main` matched during inspection; the GitHub repository API reports the repository is public. No remote changes were made.
- Host: Windows 11, Python 3.14.3, 12 logical CPUs, 15.7 GiB RAM (3.5 GiB available at inspection), 178.5 GiB free on C:, and an NVIDIA GeForce RTX 3050 Laptop GPU with 6 GiB VRAM.
- The project `.venv` has `qdrant-client`, `pypdf`, and NumPy. It does not have PyTorch, Transformers, pytest, matplotlib, SciPy, or psutil. Ollama is running and has `qwen3:4b` and `nomic-embed-text:latest` available.
- `git ls-remote origin` succeeded. Opening the repository in the web viewer failed, but the GitHub REST API returned public-repository metadata.

## Existing architecture

1. **Entry and configuration.** `run.py` starts the CLI or local HTTP app. `src/config.py` loads `.env` without an extra dependency. Ollama and OpenAI-compatible backends are in `src/llm_client.py`; the benchmark has a deterministic mock backend.
2. **Query analysis.** `src/decomposer.py` uses an LLM JSON prompt to extract a neutral question, premise list, and supportive/adversarial queries, with a fast path for simple requests.
3. **Retrieval.** `src/retriever.py` implements local Okapi BM25, dense cosine retrieval, weighted RRF, lexical reranking, dual-polarity selection, context packing, and document-embedding cache. `src/pdf_store.py` builds per-session document indexes; `src/vector_db.py` persists document/query vectors through Qdrant.
4. **Verification and generation.** `src/verifier.py` produces `ANSWER`, `REFUTE_PREMISE`, or `ABSTAIN` decisions and a coverage judgment. `src/pipeline.py` implements dense, hybrid, confidence-gated, single-polarity premise, FVA-RAG-style, and COVTRIS variants. COVTRIS checks uploaded documents, then the base corpus, and optionally live web results; strict assistant-memory fallback is off by default.
5. **Answer checks and persistence.** `src/claim_auditor.py` applies a lexical/polarity heuristic and optional LLM audit. `src/format_plugins.py` performs deterministic formatting cleanup. `src/chat_store.py` stores conversations and query vectors in SQLite or optional PostgreSQL. `src/web_fallback.py` searches public sources and filters/ranks results.
6. **User interface.** `src/web_ui.py` serves `web/index.html` and API/SSE routes. The default host is loopback; the host can be configured to bind to all interfaces.
7. **Evaluation and paper.** `eval/run_eval.py` selects systems, runs queries, checkpoints JSONL, computes policy/class-stratified summaries and validation risk-coverage, and writes CSV, JSON, Markdown, LaTeX, and human-audit rows. `eval/run_45min_benchmark.py` sequences validation and test. The manuscript is `paper/COVTRIS_RAG_Manuscript.tex`; multiple archived versions and PDFs remain in the repository.

## Verified strengths

- There is meaningful implementation to preserve: the system is not a blank RAG scaffold. It already has document-scoped routing, dual-polarity retrieval, deterministic abstention gates, premise verification, source IDs, streaming cleanup, checkpointed evaluation, and several comparator pipelines.
- Existing tests exercise many high-value behaviors: premise correction, abstention, retrieval balance, web filtering, uploaded-file routing, streaming, persistence, API endpoints, and benchmark-data traceability.
- The project venv executed the complete checked-in suite on this revision: **37 tests passed in 7.665 seconds**. One `ResourceWarning` reported an unclosed SQLite connection during a test; the test itself passed. This is a baseline test result, not a test of future changes.
- Corpus and evaluation files have reproducible SHA-256 hashes and the 150-case evaluation set is class-balanced overall (50 cases per label; five domains). Of these, 100 cases have a `supporting_evidence` annotation that refers to IDs in the 36-chunk `corpus_v2.json`; 50 cases lack retrieval relevance labels.
- Ollama models and the local GPU are available for a real, small pilot, subject to runtime and memory measurements.

## Findings and risks

### Architecture and runtime

- `src/pipeline.py` is about 1,150 lines and contains all baseline implementations as well as the main pipeline. `src/llm_client.py` is about 986 lines. This is manageable for now, but changes to benchmark runners and optional backends should not add more unrelated responsibility to these modules.
- There is no Hugging Face Transformers backend or benchmark backend factory. `eval/run_eval.py` only accepts `mock` and `ollama`; the existing project is not directly runnable on Kaggle without an Ollama service.
- The package has no benchmark extras, CI workflow, dedicated `benchmarks/` package, or `notebooks/kaggle/` notebook. `tests/` has one approximately 2,000-line test module.
- The current user-facing docs assume Ollama and list no tested Transformers install path.

### Retrieval and cache correctness

- The local BM25 and dense implementations are present, but the published comparison harness does not yet expose BM25-only. Dense-only and hybrid pipelines do exist.
- The persistent corpus embedding cache validates ordered chunk IDs, embedding model name, and count, but not the chunk text. An edited chunk with the same ID can therefore reuse a stale vector. Cache writes are direct rather than atomic, and embedding dimensions/count are not fully validated before use.
- Dual-polarity evidence selection and clause-aware reranking are implemented, but retrieval quality is not summarized against the dataset's `supporting_evidence` annotations.

### Evaluation validity and missing metrics

- Existing results in `eval/v2_val/` and `eval/v2_test/` are Ollama runs from 2026-12-09, not results generated on this branch. The project brief labels the measured system a pre-hardening prototype. Keep them historical.
- `eval_v2.json` labels every item `preliminary_author_curated_no_external_expert_review`. It is not an independently annotated or expert-validated benchmark.
- Validation and test share **15 non-empty `pair_id` groups**, covering 45 cases (18 validation and 27 test). Some related groups contain more than two cases. That overlap crosses splits, so test performance is not fully independent at the concept/pair level; calibration and model/prompt choices should not be tuned on this test set.
- The saved test is a deterministic 30-case subset of a 120-case test partition. It has 10 examples of each category across five domains. The complete test partition has not been run on the current code.
- Only 100/150 cases have retrieval labels, so retrieval metrics can only be computed on that subset. Report the denominator and exclude unlabeled cases; do not count unlabeled cases as retrieval misses.
- The harness reports policy accuracy/Wilson intervals, class-specific refutation/abstention/valid rates, some answer/citation heuristic rates, latency mean, per-domain summaries, and AURC. It does not currently produce the requested macro-F1/confusion matrices, P50/P95 and throughput, standard P@K/Recall@K/HitRate/MRR/nDCG, paired bootstrap comparisons, or comparison plots.
- The existing `--resume` implementation reads saved rows into a `completed_keys` set, but progress is flushed once per record and is useful on interruption. The run configuration is not part of the resume key, so stale rows can be mixed if a user reuses an output directory with changed data/model/settings. The runner should fingerprint configuration and refuse incompatible resumes.
- Existing AURC/calibration is a coarse threshold sweep over saved retrieval scores. Calibration must be confined to validation and must not silently fall back to a slice of test or other records.

### Baselines and ablations

- Existing systems include dense-only, hybrid BM25+dense, confidence threshold, a Qin-inspired premise-check reproduction, an FVA-RAG-style reproduction, COVTRIS without falsification, and full COVTRIS.
- The required LLM-only and BM25-only baselines are missing. Historical TraditionalRAG is dense retrieval, not LLM-only.
- The requested ablations without query decomposition, without coverage verification, and without claim-level auditing are not implemented. Only disabling falsifying retrieval is directly supported. A claim audit that is purely post-generation is a measurement, not a causal generation ablation; the paper must describe that distinction.
- FVA-RAG is a local, prompt-based reproduction; it is not official FVA-RAG code. Qin25-Premise is likewise an inspired baseline. Name these accurately and disclose pipeline differences.
- Ensure all baseline systems use the same corpus, generator, evidence budget, decoding configuration, and source policies where feasible. An LLM-only run should use the same generator and prompts as its intended comparator.

### Data, security, and publication

- The corpus files include source URLs, but no audit in this pass validated every source's authority, effective date, or licensing. Expert source review remains required, especially for legal/clinical claims.
- `eval_v2.json` has valid corpus evidence IDs where those labels are present, but this alone does not establish correctness of the labels or gold answers.
- Web text is sanitized for prompt injection and results are relevance/credibility scored. The Web UI's session ID is client supplied; the code provides namespace separation, not authentication. Binding the server beyond loopback does not by itself provide user authentication or protection from a client spoofing another session ID. Keep the host loopback unless a real access-control layer is added.
- Upload size/page/chunk limits are present. Review PDF parser/resource limits and output escaping as part of security hardening; do not claim a security audit is complete.
- `.env` and local DB/vector data are ignored; no credentials were observed in the checked-in config. The repository is already public; do not change visibility.
- `LICENSE` is proprietary and retains an unresolved `[COVTRIS-RAG Authors]` ownership placeholder. The publication checklist also recommends private repository hygiene, which conflicts with the current public GitHub visibility. Neither the license nor repository visibility was changed. Resolve ownership and redistribution/review terms with the rights holders before publication.
- The manuscript and bibliography contain several current 2026 citations. Searches confirmed several cited records (Legal RAG Bench, Das et al., FVA-RAG, Qin et al., CoBiT, SIRG, ReDeEP, and the uncertainty study), but the referenced CertaGate-RAG item and every manuscript claim/reference have not been fully verified. Do not create new bibliography entries or treat an unverified reference as evidence.
- The manuscript describes historical measurements and pending work. It must not be revised to imply new results until the benchmark has run on the current revision and the table figures are regenerated from raw outputs.

## Baseline execution status

- `python -m unittest discover -s tests -v`: **37 passed**, run 2026-12-16, 7.665 s; one SQLite `ResourceWarning` noted above.
- Ollama API: reachable; models `qwen3:4b` and `nomic-embed-text:latest` are installed.
- Local GPU: RTX 3050 Laptop, 6 GiB VRAM; `nvidia-smi` reported about 6,001 MiB free at inspection.
- Live benchmark pilot: not yet run on this branch.
- Static analysis, formatting, dependency vulnerability scan, CI, Kaggle execution, and full/ablation benchmark runs: not yet run.
