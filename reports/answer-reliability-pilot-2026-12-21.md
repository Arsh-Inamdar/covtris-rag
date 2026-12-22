# COVTRIS-RAG Answer Reliability Pilot

**Date:** 21 December 2026
**Branch:** `codex/covtris-rag-engineering-20261216`
**Purpose:** Record the latest real-model answer checks and the limits of what they establish.

## Setup

- Model: local Ollama `qwen3:4b` (Q4_K_M)
- Embedding model: `nomic-embed-text:latest`
- Machine: Windows 11, NVIDIA GeForce RTX 3050 Laptop GPU with 6 GiB VRAM
- Evaluation data: `data/eval_v2.json`, validation split
- Sample: three stratified cases, one each for a valid answer, a false premise, and insufficient evidence
- Average end-to-end case latency: 27.36 seconds (p50 26.33 seconds; p95 36.99 seconds)
- No NLI or human claim audit was run.

## Three-case validation result

| Case | Expected decision | Result | Claim overlap audit |
|---|---|---|---:|
| `legal_v02` — GDPR reporting deadline and exception | ANSWER | Correct | 100% |
| `legal_v04` — false 24-hour premise and requested fine | REFUTE_PREMISE | Correct | 50% |
| `legal_v05` — Singapore PDPA penalty cap missing from corpus | ABSTAIN | Correct | Not applicable |

Policy decisions matched in **3/3 cases**. The false-premise answer corrected the deadline and cited `gdpr_art33_1`, then said it could not verify the requested fine from available evidence. The lexical auditor marked that uncertainty sentence ungrounded because its wording has little lexical overlap with the statute. This remains a limitation of claim-level evaluation; no NLI or human audit was run, so the 100% decision score is not a claim-accuracy score.

The valid GDPR answer included the 72-hour deadline and risk-based exception, both marked grounded by the lexical auditor. The out-of-scope Singapore question abstained.

This is a tiny validation sample. Two cases share the same pair group, the dataset is author-curated, and the claim auditor is a coarse lexical check. The score does not establish general answer quality.

## Current-information smoke check

The question “What online games are currently trending in 2026?” was tested through the local Qwen model and live web providers. The search returned a general Roblox list with player counts from earlier periods and a recent PC Gamer “best PC games” result. Neither established current online-game rankings. The freshness gate rejected both, and the system abstained rather than repeating historical player counts as current trends.

Answer returned:

> I couldn't verify current information for this question from relevant live sources. Try a more specific source or time range. I won't present older model knowledge as a current result.

The UI workspace-settings route was also checked with the saved values of 8,192 context tokens, 4,096 maximum output tokens, and live web enabled. It returned direct settings advice without corpus retrieval, recommending 8,192 context and 2,048 output tokens as starting values for Qwen3:4b and explaining that larger limits do not guarantee longer or more accurate answers.

## Automated checks

- Full local unit and integration suite after the final fallback wording change: **98 passed**.
- Refreshed release ZIP regression suite: **43 passed**.
- Repository-wide Ruff unused-code check: passed.
- CI-selected Ruff formatting check: passed.
- Python source and all three Kaggle notebook code cells parsed successfully.
- The two-worker mock benchmark is an orchestration smoke check only; it is not a GPU result.

## Kaggle and publication status

The T4 x2 Kaggle notebook and runner are prepared, but no Kaggle execution has completed. This environment has no Kaggle CLI, account credentials, or browser access. The local three-case run is not a substitute for the planned two-GPU validation and held-out evaluation.

The dataset still needs independent expert review and has pair groups crossing the validation/test split. The repository license owner placeholder is unresolved. Do not present this pilot as publication-grade evidence or treat the project as ready for public release.
