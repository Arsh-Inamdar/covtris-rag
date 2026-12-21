# COVTRIS-RAG Project Status

Last updated: 2026-12-21
Branch: `codex/covtris-rag-engineering-20261216`
Base revision: `2ef8b82df08a254c0a9423f0873371cab7d9425c`

## Completed implementation

- Added an optional Hugging Face Transformers generation backend and a shared backend factory while preserving Ollama support.
- Added LLM-only and BM25-only evaluation comparators, plus switches for the planned COVTRIS ablations.
- Hardened the corpus embedding cache with content hashes, vector validation, and atomic writes.
- Expanded evaluation reporting with class metrics and confusion matrices, retrieval metrics on labeled cases, latency percentiles, paired cluster-bootstrap comparisons, plots, and run metadata.
- Added configuration-aware checkpoint/resume handling, hardware and GPU telemetry, and Kaggle notebook/setup guidance.
- Added CI/static-analysis configuration and additional benchmark regression coverage.
- Updated grounded, web, universal, and premise-correction answer prompts to answer every requested part, include supported conditions and exceptions, cite each claim, and use headings/lists only when useful. This addresses the observed repeated opening/heading/bullet format.
- Preserved the existing audit and roadmap documents.

## Verification completed before the latest answer-prompt edit

- `python -m unittest discover -s tests -v`: **47 passed**. One SQLite `ResourceWarning` originated from the Qdrant client's in-memory collection path; the suite passed.
- Ruff lint and formatting checks passed for the changed Python modules, evaluation scripts, and benchmark tests.
- `compileall` and `pip check` passed.
- The complete suite and longer benchmark are intentionally deferred at the user's request. The latest prompt-only edit has not yet been rerun through the suite.

## Real-answer review and live pilots

- Reviewed the saved real Ollama output for the GDPR Article 12(3) deadline question. The grounded answer had the correct one-month deadline and two-further-month extension, but repeated the facts across its opening and Markdown sections and omitted the “without undue delay” qualifier. The retrieved evidence panel contained additional unrelated candidates; only `gdpr_art12_3` supported the gold answer.
- A completed one-case timing pilot ran all 10 evaluation systems on `qwen3:4b` with `nomic-embed-text:latest`: 10 records over 349.529 evaluation seconds; P1 COVTRIS-RAG took 52.09 seconds on that case. This is timing telemetry only, not a meaningful quality comparison.
- A five-case multiclass pilot was interrupted during A3. It is partial and must not be reported as a complete benchmark.
- The local Ollama service became unavailable after a custom real query timed out. The new answer prompt therefore still needs a live response review when the service is restored.

## Dataset and publication limitations

- The evaluation data has 150 preliminary, author-curated cases across three classes; it has not received external expert review. Retrieval annotations exist for 100 cases.
- Fifteen minimal-pair groups cross the current validation/test split, limiting independent test interpretation.
- The recorded full suite and pilots are exploratory; no new benchmark-quality claim is supported by the one-case or interrupted runs.
- The proprietary license still has an unresolved rights-holder placeholder. Citation review, external annotations, and publication readiness remain open.

## Current written deliverables

- Progress report: `reports/COVTRIS_RAG_Progress_Report_2026-12-16.docx` and `.pdf`, with a Markdown source beside them.
- Temporary research paper: `paper/COVTRIS_RAG_Temporary_Research_Paper_2026-12-16.docx` and `.pdf`, with a Markdown source beside them.
- Both documents distinguish completed implementation from incomplete pilots and state that the revised answer prompt has not yet received a fresh live-model review.
- `reports/build_progress_documents.py` regenerates the Word and PDF versions from the Markdown sources.

## Remaining work

- Restore Ollama and review real answers after the prompt change, including multi-part questions and premise corrections.
- Continue the longer test/benchmark program later, with full logs, dataset limitations, and model/hardware configuration recorded.
- Complete expert review of the corpus and evaluation labels, verify manuscript references, and resolve license ownership before publication.
- Review the updated report and temporary paper against subsequent benchmark results before treating them as final.

## Current working-tree state

- Project changes and these documents are uncommitted and have not been pushed.
- Pilot outputs are retained under ignored `eval/runs/` folders.

---

# Answer reliability and Kaggle setup — 2026-12-21

## Changes in this update

- Added direct workspace-settings guidance for the actual controls. It explains the name and folder, context size, output ceiling and web-search toggle. Suggested starting values are 8,192 context and 2,048 output tokens for Qwen3:4b, with device-specific measurement required.
- Added the local date and time zone to general-answer prompts. Current and trending questions now route to web first, include the requested year in search, reject unrelated sources, and abstain when relevant current evidence is unavailable. A correction such as “now it is 2026” reuses the prior current question.
- Added consistency checks for conflicting deadline claims. A model review that cannot express a verified contradiction can no longer erase the contradiction decision. The fallback states which premise is contradicted and avoids inventing an unsupported fine amount.
- Fixed local Ollama requests to bypass host HTTP proxies. Saved evaluation runs now keep embedding caches in their run output folders.
- Added a two-worker benchmark runner and Kaggle T4 x2 pilot notebook. The workers evaluate disjoint system groups on the same selected cases and save individual logs plus combined metrics.

## Checks and measured results

- **All 97 tests passed**, including current-information routing, settings guidance, premise correction, web lookup, workspace APIs, document summaries, benchmark metrics, and CLI/integration tests.
- Repository-wide Ruff unused-code checks (`ruff check --select F src eval benchmarks run.py tests`) passed. The new tests isolate local workspace databases and mock the Ollama transport at its current request boundary.
- A local mock benchmark ran six selected validation cases. P1 COVTRIS-RAG scored **6/6 policy decisions**. Baseline RAG scored **2/6**. This is a deterministic mock check on six cases and does not measure live-model answer quality.
- The two-worker mock runner completed a one-case orchestration smoke test across ten systems. Each system scored 1/1. This verifies runner wiring only.
- A three-case Qwen3:4b validation pilot scored **2/3 policy decisions** and averaged about **22.6 seconds per query**. The false-premise case remained inconsistent across repeated runs. The latest deterministic correction fallback was added after that run, so it still needs a live Qwen rerun.
- A real current-games web lookup found only two results. One unrelated result was rejected, leaving too little evidence for a trustworthy list. Current trending claims remain unverified.
- The local Ollama endpoint stopped responding during the latest rerun attempt, while `ollama serve` reported the port as already bound. The post-fix Qwen pilot did not complete.

## Kaggle and publication state

- The dual-GPU notebook and runner are prepared. They have not been executed on Kaggle in this session.
- Commit `c693da1` is pushed to `codex/covtris-rag-engineering-20261216` on GitHub.
- A hosted Kaggle run is blocked in this session because the Kaggle CLI and API credentials are not configured, and local browser access is unavailable. Kaggle's current documentation lists a T4 x2 accelerator and requires account credentials for CLI notebook pushes; GPU quota and availability depend on the account and current capacity.
- The evaluation dataset remains author-curated and the existing validation/test pairs overlap. Small pilot scores are not publication evidence.
- The existing copyright-owner placeholder remains unresolved. Review it before making a public release.

## Remaining milestone work

1. Restore the local model connection and rerun live settings, current-information and false-premise examples.
2. Finish the broader relevant test and static-check suite.
3. Authenticate Kaggle in a session with CLI or browser access, run the two-GPU validation pilot, inspect outputs and freeze choices on validation.
4. Run the held-out test once under the frozen settings and write a report that includes exact sample counts, model versions, hardware and limitations.

---

# Quality and release update — 2026-12-19

## Implemented

- Added a ten-case synthetic quality suite with retrieval, decision, literal term and citation-recall diagnostics, latency, source fingerprints and resumable JSONL output. An interrupted final record is preserved separately during recovery.
- Added a Kaggle quality-smoke notebook and a focused GitHub Actions quality workflow for Python 3.10 and 3.12.
- Added missing-evidence classification, a bounded Ollama retry for token-repeat failures, numeric grouping repair when supplied context has one unambiguous match, and source-ID selection for otherwise uncited local answers.
- Updated the interface with ink-blue and warm-accent light/dark themes, chat filtering, Markdown export, prompt reuse, browser-local ratings and links to retrieved evidence.

## Local verification

- Live qwen3:4b / nomic-embed-text:latest run on Windows completed all 10 cases with zero execution errors.
- Decision accuracy was 10/10. Retrieval recall averaged 1.0 across 8 annotated answerable cases. Literal term coverage averaged 1.0 across 8 cases. Citation recall averaged 0.875 across those 8 cases.
- End-to-end case latency was 17.30s at p50 and 27.87s at p95. These measurements include retrieval and answer generation and are specific to this run.
- Run fingerprint: 49d06b27b5c219900117fc215f1223f426d30f13c64db1065b74b05238fc7ca2. A resume check and interrupted-record unit test passed.
- Focused unit tests, repository-wide unused-code lint, selected formatting checks, notebook and JavaScript syntax checks passed. An editable install and the focused tests passed in a fresh local environment.
- The interface was reviewed in a temporary local browser session with the mock backend. Theme switching, prompt reuse, ratings and chat filtering were checked.

## Limits and publication

The synthetic cases are authored examples. Literal term coverage and citation recall cannot establish whether every claim is supported. The larger benchmark still has annotation and split limitations described in the Kaggle guidance. The full historical test suite and a hosted Kaggle run have not been verified in this session. Review real uploaded documents, independently reviewed labels and claim-level accuracy before making publication claims.

The repository remains uncommitted and has not been pushed. The proprietary license contains an owner placeholder. Confirm ownership and the intended license before making the repository public. The Kaggle notebook needs a published branch containing these files or an attached project checkout.


## General answer quality update (2026-12-19)

- Added direct handling for greetings, workspace identity, and bounded exact arithmetic, including common chained percentage requests.
- Resolved shorthand and answer-repair requests against prior user topics. Interruption explanations avoid guessing the cause.
- Reduced off-topic local evidence matches and strengthened web guidance for official or time-sensitive claims.
- Added completion checks and an optional general-knowledge review for complex requests. Set `ENABLE_GENERAL_ANSWER_REVIEW=false` to skip that extra model call.
- Updated the source panel to identify local calculations and workspace identity accurately.
- Focused checks passed: 7 general-answer tests and 8 answer-quality tests. Python compilation passed.
- Live Qwen smoke checks covered greetings, identity, arithmetic, Newton's laws, a follow-up, and a repair request using a small synthetic local corpus. Testing revealed notation errors and drafting notes. Added targeted correction and cleanup regressions. A final live Newton follow-up returned all three laws and examples without the drafting notes in that run.
- Review remains model-based and can add latency or make mistakes. Live web coverage and full benchmark performance have not been established by these checks.


## Workspace and assistant milestone

Implemented first-run workspace settings, persistent goals and milestone actions, activity summaries, full-text chat search, source-routing improvements, and resumable section-based document jobs. Answers and jobs export to Markdown, Word, and PDF. Settings apply on restart and changing folders does not migrate existing data.

Validation included focused unit and HTTP integration tests, a temporary browser preview of setup and goal creation, a live Qwen goal plan and document job, and a five-case live Ollama routing smoke check. The routing check matched 5/5 expected tiers. Results are in reports/workspace-evaluation.json. This small check does not establish general factual accuracy. Web results and generated examples can still be incomplete, and long-document word targets are approximate.

Final focused checks passed 28 tests, Python compilation, JavaScript syntax validation, and static checks on the changed modules. A live quality-management web query returned seven items with illustrative examples and some source IDs. Generated claims and citations still require human review. A full Kaggle run and publication review remain separate from this smoke check.
