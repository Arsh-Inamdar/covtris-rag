# COVTRIS-RAG Project Progress Report
## Implementation, verification, real-answer review, and pilot status

**Date:** 16 December 2026
**Status:** Internal progress report
**Branch:** `codex/covtris-rag-engineering-20261216`

## Executive summary

This report records engineering work completed on the COVTRIS-RAG development branch, checks already run, and evidence available from real local-model pilots. The RAG pipeline has been extended with additional baselines, an optional Transformers backend, safer embedding-cache behavior, expanded evaluation reporting, checkpoint safeguards, hardware capture, and a Kaggle execution path. Answer-generation prompts were revised after review of saved real outputs that used a rigid opening-plus-headings format.

The evidence does not support a broad performance claim. A completed timing pilot covered one query across ten systems; a separate five-case pilot was interrupted. The 47-test suite and static checks passed before today's prompt-only edit. A live retest of the revised prompt is pending because the local Ollama service became unavailable after a timed-out custom query. Longer test and benchmark work is deferred as requested.

| Item | Current state |
|---|---|
| Development branch | `codex/covtris-rag-engineering-20261216` |
| Evaluation corpus / set | 36 corpus chunks; 150 preliminary cases; retrieval labels on 100 |
| Previous full test run | 47 passed; before today's answer-prompt edit |
| Completed real timing pilot | 1 case × 10 systems; 349.529 seconds measured evaluation time |
| Partial multiclass pilot | 5 cases; interrupted during A3; not a complete benchmark |
| Live prompt retest | Pending restoration of local Ollama service |

## 1. Work implemented

### RAG engines and evaluation systems

- Added an optional Hugging Face Transformers generation backend and a shared backend factory so the evaluation path can use Transformers or Ollama while keeping optional dependencies lazy.
- Added LLM-only and BM25-only comparators, and switches for decomposition, counter-evidence, coverage, and claim-audit ablations.
- Retained dense, hybrid, confidence-gated, premise-verification-inspired, FVA-RAG-style, and COVTRIS systems in the benchmark harness.

### Retrieval, cache, and experiment integrity

- Embedding-cache records now incorporate chunk content hashes, validate stored vectors, and use atomic writes to reduce stale or partial cache reuse.
- Evaluation reporting now includes class-level metrics and confusion matrices, retrieval P@K/Recall@K/HitRate/MRR/nDCG where relevance labels exist, latency percentiles, paired cluster-bootstrap intervals, and comparison plots.
- Checkpoint resume fingerprints the effective run configuration; hardware and GPU details are recorded with run metadata.
- Added a Kaggle notebook and setup guidance, plus CI and static-analysis configuration.

### Answer completeness and formatting

The grounded, web, general-assistant, and premise-correction prompts were edited on 16 December. They now ask the generator to answer every requested subpart, include supported scope and conditions, cite claims near each claim, and choose a paragraph for simple answers or short headings/lists for genuinely multi-part answers. They discourage repeating the same fact in an opening, section, and closing sentence. The deterministic format plugin remains a cleanup/checking layer; it does not add missing answer content.

## 2. Real-answer review

The saved real COVTRIS-RAG answer for validation case `legal_v01` asks: “What is the standard deadline and maximum extension period for a controller to answer a GDPR data subject request under Article 12(3)?” The answer correctly gives one month from receipt and up to two further months for complexity or volume, with notice and reasons within the initial month. It repeats the one-month deadline in the opening and again in a heading/bullet, and omits the provision's “without undue delay” qualifier from the opening.

The inspector returned four evidence IDs: `gdpr_art12_3`, `gdpr_art17_3`, `gdpr_art83_5`, and `gdpr_art15_1`. The first supports the answer; the other three were not relevant to this deadline question. The answer should use only relevant evidence from the candidate list rather than summarize every retrieved passage.

**Illustrative target after the prompt change (not a newly generated live answer):**

> A controller must respond without undue delay and within one month of receiving the request. If necessary because of the request’s complexity or volume, the period may be extended by up to two further months (three months total); the controller must tell the requester about the extension and its reasons within the first month. [gdpr_art12_3]

A separate custom multi-part live query timed out, after which the local Ollama endpoint was unavailable. The prompt change has therefore not yet been validated with a fresh model response. The saved real answer and evidence were inspected; no claim is made that the new prompt has already improved measured answer quality.

## 3. Tests and verification to date

| Check | Observed result | Scope note |
|---|---|---|
| Unit tests | 47 passed | Before today's prompt edit; one SQLite `ResourceWarning` from the Qdrant client's in-memory collection path |
| Ruff lint | Passed | Selected project, evaluation, benchmark, runner, and test files |
| Ruff formatting | Passed | Backend, benchmark, and related test files |
| Python `compileall` | Passed | Syntax/bytecode compilation on the modified Python tree |
| `pip check` | Passed | Installed dependency consistency |
| Latest prompt edit | Not yet rerun | The broader test program is deferred; the edit changes prompt strings |

A baseline run on the untouched checkout had 37 passing tests. The current 47-pass result includes implementation and benchmark-regression additions on this branch. No new full test run is reported after today's prompt text change.

The recorded unit-test invocation was `python -m unittest discover -s tests -v`. The Ruff checks were `ruff check --select F src eval benchmarks run.py tests` and `ruff format --check src/backend_factory.py src/backends benchmarks tests/test_benchmark_extensions.py`.

## 4. Real pilot status

### Completed one-case timing pilot

The completed local Ollama pilot used `qwen3:4b` with `nomic-embed-text:latest` on an RTX 3050 Laptop GPU with 6 GB VRAM. It ran one annotated grounded-valid case through each of ten systems, for ten total records. Evaluation time was 349.529 seconds; model loading took 2.756 seconds and index construction 11.630 seconds. P1 COVTRIS-RAG took 52.09 seconds on that case. These measurements describe this run and must not be generalized to full-dataset latency.

A single case cannot evaluate false-premise refutation, abstention, per-class F1, or answer quality across domains. Any accuracy or F1 computed over this one row is not a meaningful system comparison.

### Interrupted multiclass pilot

A separate pilot selected five cases across grounded-valid, false-premise, and low-coverage classes. It was interrupted partway through A3; the output is partial and must not be presented as a complete benchmark. Its observations are exploratory and are not used here to claim comparative effectiveness.

<!-- PAGE BREAK -->

## 5. Evaluation caveats

- The 150 evaluation cases are preliminary, author-curated, and not externally expert-reviewed. Retrieval relevance annotations are available for 100 cases.
- Fifteen non-empty `pair_id` groups cross the current validation/test split, covering 45 cases (18 validation and 27 test). Some groups contain more than two related cases, so it is not independent at the pair/concept level.
- Historical 30-case results dated 9 December predate this branch's changes and remain historical evidence only.
- The completed one-case and interrupted five-case runs are pilots and cannot support publication-level claims.

## 6. Work remaining

1. Restore Ollama, run a small set of real questions through the updated answer format, and inspect completeness, citations, verbosity, and abstention/refutation behavior.
2. Continue the longer test and benchmark program later, with full checkpoints and an explicit run budget.
3. Obtain independent expert review of corpus sources and evaluation labels; retain denominators for retrieval metrics.
4. Verify every manuscript citation and result against source records, and resolve the proprietary license's rights-holder placeholder before publication.
5. Update the temporary paper only after full evaluation and citation review; retain historical artifacts until regenerated outputs are reviewed.

## Reproducibility references

Primary project records: `PROJECT_STATUS.md`; `ARCHITECTURE_AUDIT.md`; `PROJECT_IMPLEMENTATION_ROADMAP.md`; `eval/runs/ollama-pilot-20261216/run_metadata.json` and `results.jsonl`; `eval/runs/ollama-pilot-multiclass-20261216/results.jsonl`. The raw pilot outputs are retained in the repository's ignored `eval/runs/` folders.
