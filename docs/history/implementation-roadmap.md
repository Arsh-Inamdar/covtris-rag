# COVTRIS-RAG Implementation Roadmap

Created: 2026-12-16
Basis: repository audit at `2ef8b82`; branch `codex/covtris-rag-engineering-20261216`.

This roadmap prioritizes corrections to measurement validity, reproducibility, and the explicitly missing backends/baselines. Existing retrieval, verifier, document, web, and UI work should be extended rather than replaced.

## P0 — Protect experiment validity and document actual state

1. Preserve the 2026-12-09 evaluation folders as historical artifacts.
2. Record the validation/test shared-pair limitation and author-curated labels in all run manifests and reports.
3. Add a configuration fingerprint to checkpoint files and refuse a resume when model, corpus, evaluation, system list, or generation settings differ.
4. Repair embedding cache invalidation using content hashes; validate vector counts/dimensions and write the cache atomically.
5. Add a genuinely independent, group-aware evaluation split only after reassigning/validating pair groups; do not relabel existing `val`/`test` data silently.

## P1 — Make backend and baselines reproducible

1. Add an optional Transformers backend behind lazy imports so normal Ollama installs stay lightweight.
2. Share a backend factory between the benchmark CLI and Kaggle runner; expose model, embedding model, quantization, batch size, context, generation, seed, and cache settings.
3. Implement the missing B0 LLM-only and B1 BM25-only systems. Retain the existing B2 dense, B3 hybrid, B4 FVA-style reproduction, and P1 COVTRIS systems.
4. Give COVTRIS explicit switches for decomposition, counter-evidence retrieval, coverage gating, and answer claim audit. Describe no-claim-audit as disabling a post-answer measurement unless implementation evidence shows it changes the answer.
5. Keep web retrieval disabled for all closed-corpus comparison runs unless a separate web-enabled track is explicitly declared.

## P2 — Measure only what annotations support

1. Add retrieval `P@K`, `Recall@K`, hit rate, MRR, and nDCG on the 100 annotated queries; report the denominator for every retrieval metric.
2. Add tri-state confusion matrices, per-class precision/recall/F1 and macro-F1, false-premise refutation rate, correct abstention rate, and unsupported-answer rate when a human or validated automatic label supports it.
3. Add average/P50/P95 latency, throughput, and peak GPU/RAM measurements with clear sampling and warmup rules.
4. Add deterministic paired bootstrap intervals for aligned systems; resample by query or pair group and state the unit. Do not treat cross-split shared pairs as independent evidence.
5. Write machine-readable metrics and query records, a Markdown summary, and reproducible PNG plots. Keep historical and new outputs in distinct run-stamped directories.

## P3 — Kaggle pilot and five-hour plan

1. Add a public-repository Kaggle notebook that clones a chosen public branch and reads only committed benchmark data; no private workstation paths, tokens, or local-only files.
2. Detect Python, CPU/RAM, accelerator model/VRAM, library versions, git SHA, data hashes, and effective runtime. Record that model downloads require Kaggle Internet or a pre-attached model dataset.
3. Load the generator and embedder once; use batched embedding, persistent fingerprinted cache, 4-bit loading only when dependencies/hardware support it, and a CPU fallback with a practical reduced workload.
4. Checkpoint each system/query result atomically, support resume, and enforce a configurable deadline with time reserved for report writing.
5. Run a 1-query pilot across systems, then estimate model load, embedding, retrieval/pipeline/query time, peak VRAM, and a safe query budget. Keep the 5-hour target configurable; never claim it is guaranteed.
6. Run the complete baseline/ablation suite only after the pilot confirms the estimated budget and the split/annotation caveats are accepted in the report.

## P4 — Quality, security, docs, and paper

1. Retain and expand the existing 37-test suite; add focused tests for cache freshness, resume mismatch, backend fallback, metrics, baselines, and ablations.
2. Add GitHub Actions for supported Python versions and CPU/mock tests. Add formatting/static checks only after choosing and documenting the tool configuration.
3. Review Web UI session trust boundaries, upload limits, static serving, output escaping, and outbound web behavior. Do not expose a multi-user service without authentication.
4. Document installation, Ollama and Transformers setup, corpus/evaluation provenance, exact benchmark invocations, hardware capture, known limitations, and data/license conditions.
5. Update the existing manuscript and bibliography only after validating citations and regenerating all new results from raw records. Preserve old PDFs/archive files until regenerated artifacts are reviewed.
6. Keep the existing proprietary license and public/private repository setting unchanged. Resolve the copyright owner placeholder with the rights holders rather than guessing a legal name.

## Current next actions

- Complete the cache-freshness fix and common benchmark metrics/backend scaffolding.
- Add a Kaggle notebook and setup guide that run against the public repository.
- Add the missing baseline and ablation switches.
- Run the full test suite, mock benchmark, real Ollama pilot, and focused regression checks; record exact outcomes and time/memory observations.
- Reassess the remaining five-hour work budget from measured pilot data before starting longer GPU runs.
