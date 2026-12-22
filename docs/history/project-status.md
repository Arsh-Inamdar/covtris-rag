# COVTRIS-RAG Project Status

## Latest validation and reliability update

- Kaggle T4 x2 completed all 30 validation cases for ten systems. P1 matched 28/30 policy decisions, tying A2 and A4. The paired comparisons do not establish a significant advantage. See [the validation report](reports/COVTRIS_Kaggle_Validation_Progress_2026-12-21.md) for matrices, metrics and limitations.
- The saved notebook version succeeded on Kaggle. The repository notebook now displays generated tables and SVG plots inline on future runs. The live file proxy returned 404, so the complete archive has not been copied into this repository.
- Workspace advice now uses the active model and loaded settings. The saved web preference is applied at startup and used as the API default. Current officeholder and software-version questions are routed to live search.
- The local suite passed 100 tests. A SQLite resource warning appeared during the run. The notebook code also parsed successfully.
- The validation data is small and author-curated. Related cases cross the validation/test boundary, and independent claim review remains outstanding. The project is not ready for final publication claims.

The sections below retain earlier milestones and their original status at the time.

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

## Verification status

- The final local full-suite run passed **98 tests**, including the evidence-aware fallback wording change.
- Repository-wide Ruff unused-code checks, the selected Ruff formatting check, source/notebook parsing and `git diff --check` passed.
- The refreshed source release passed **43 packaged regression tests**.

## Real-answer review and live pilots

- The latest same-case Qwen3:4b validation pilot scored **3/3 policy decisions** over one answerable, one false-premise and one insufficient-evidence example; average latency was **27.36 seconds** (p50 26.33, p95 36.99). This is exploratory only.
- The lexical claim-overlap audit scored 100% for the valid answer and 50% for the false-premise correction. The false-premise response now says it cannot verify the fine from available evidence; the lexical auditor still flags this uncertainty statement because it has little wording overlap with the statute. No NLI or human claim audit was run.
- A live current-games question correctly abstained because the retrieved web records did not substantiate a current ranking. A workspace-settings question received direct, non-corpus guidance.
- These checks and their limitations are recorded in `reports/answer_reliability_pilot_2026-12-21.md`.

## Dataset and publication limitations

- The evaluation data has 150 preliminary, author-curated cases across three classes; it has not received external expert review. Retrieval annotations exist for 100 cases.
- Fifteen non-empty `pair_id` groups cross the current validation/test split, covering 45 cases (18 validation and 27 test). This limits independent test interpretation; some groups contain more than two related cases.
- The recorded full suite and pilots are exploratory; no new benchmark-quality claim is supported by the one-case or interrupted runs.
- The proprietary license still has an unresolved rights-holder placeholder. Citation review, external annotations, and publication readiness remain open.

## Current written deliverables

- Progress report: `reports/COVTRIS_RAG_Progress_Report_2026-12-16.docx` and `.pdf`, with a Markdown source beside them.
- Temporary research paper: `paper/COVTRIS_RAG_Temporary_Research_Paper_2026-12-16.docx` and `.pdf`, with a Markdown source beside them.
- Latest answer-reliability pilot: `reports/answer_reliability_pilot_2026-12-21.md`.
- Both documents distinguish completed implementation from incomplete pilots. Their older date and metrics predate the latest answer-reliability check and should be reconciled before final academic submission.
- `reports/build_progress_documents.py` regenerates the Word and PDF versions from the Markdown sources.

## Remaining work

- Extend real-model review beyond the three-case pilot and use a human or NLI claim audit to assess the lexical auditor's false flag on an uncertainty statement.
- Authenticate Kaggle, run the T4 x2 validation pilot, then repair split leakage before any held-out test or publication-quality claim.
- Complete expert review of corpus/evaluation labels, verify manuscript references, and resolve license ownership before public release.
- Reconcile the older progress report and temporary paper with the current measurements before academic submission.

## Current working-tree state

- The answer-reliability and strict trend-freshness fixes, pilot report, and refreshed ZIP are the verified follow-up for the existing branch.
- Pilot outputs are retained under ignored `reports/qwen_*` folders and are not staged for publication.

---

# Answer reliability and Kaggle setup — 2026-12-21

## Changes in this update

- Added direct workspace-settings guidance for the actual controls. It explains the name and folder, context size, output ceiling and web-search toggle. Suggested starting values are 8,192 context and 2,048 output tokens for Qwen3:4b, with device-specific measurement required.
- Added the local date and time zone to general-answer prompts. Current and trending questions route to web first and include the requested year in search. Trend claims now require an explicit current-period statement with ranking or player-activity evidence; historical counts and unrelated current news are rejected. A correction such as “now it is 2026” reuses the prior current question.
- Added consistency checks for conflicting deadline claims. A model review that cannot express a verified contradiction can no longer erase the contradiction decision. The fallback cites the conflicting deadline inline and avoids inventing a fine amount.
- Fixed local Ollama requests to bypass host HTTP proxies. Saved evaluation runs now keep embedding caches in their run output folders.
- Added a two-worker benchmark runner and Kaggle T4 x2 pilot notebook. The workers evaluate disjoint system groups on the same selected cases and save individual logs plus combined metrics.

## Checks and measured results

- **All 98 tests passed**, including current-information routing, settings guidance, premise correction, web lookup, workspace APIs, document summaries, benchmark metrics, and CLI/integration tests.
- Repository-wide Ruff unused-code checks (`ruff check --select F src eval benchmarks run.py tests`) passed. The new tests isolate local workspace databases and mock the Ollama transport at its current request boundary.
- A local mock benchmark ran six selected validation cases. P1 COVTRIS-RAG scored **6/6 policy decisions**. Baseline RAG scored **2/6**. This is a deterministic mock check on six cases and does not measure live-model answer quality.
- The two-worker mock runner completed a one-case orchestration smoke test across ten systems. Each system scored 1/1. This verifies runner wiring only.
- The final same-case Qwen3:4b validation sample scored **3/3 policy decisions** and averaged **27.36 seconds per query**. The claim-overlap audit scored 100% on the valid answer and 50% on the false-premise response (75% across answerable cases). The lexical auditor also flags the carefully worded statement that the available evidence cannot verify a fine; no NLI or human claim audit was run. This three-case validation run is exploratory, not evidence of general accuracy.
- The exact current-games query was checked through Qwen plus live web search. Two web records did not establish a current online-game ranking; the new freshness gate rejected them and the system abstained in 2.73 seconds rather than presenting historical player counts as current trends.
- The workspace-settings example returns a direct settings explanation without corpus retrieval, with the saved 8,192 context / 4,096 output values and measured Qwen3:4b starting advice of 8,192 / 2,048.

## Kaggle and publication state

- The dual-GPU notebook and runner are prepared. They have not been executed on Kaggle in this session.
- The earlier baseline commit `9f869b6` is pushed to `codex/covtris-rag-engineering-20261216`; this follow-up adds the final answer-reliability changes and refreshed ZIP to that branch.
- A hosted Kaggle run is blocked in this session because the Kaggle CLI and API credentials are not configured, and local browser access is unavailable. Kaggle's current documentation lists a T4 x2 accelerator and requires account credentials for CLI notebook pushes; GPU quota and availability depend on the account and current capacity.
- The evaluation dataset remains author-curated and the existing validation/test pairs overlap. Small pilot scores are not publication evidence.
- The existing copyright-owner placeholder remains unresolved. Review it before making a public release.

## Remaining milestone work

1. Extend real-model validation beyond three cases and investigate claim-grounding failures, especially statements about missing fine amounts.
2. Authenticate Kaggle in a session with CLI or browser access, run the two-GPU validation pilot, inspect outputs and freeze choices on validation.
3. Run the held-out test once under frozen settings and write a report with exact sample counts, model versions, hardware and limitations. The existing split leakage must be fixed before publication-grade claims.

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
