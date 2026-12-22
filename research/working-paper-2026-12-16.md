# COVTRIS-RAG
## Coverage-First Tri-State Verification with Balanced Counter-Evidence Retrieval for Resource-Constrained RAG

**Temporary research draft**
**Engineering status as of 16 December 2026**

> **WORKING DRAFT** — This document describes an evolving software implementation and preliminary engineering pilots. It is not camera-ready. The available live evaluation is too small and incomplete to support comparative performance claims.

## Abstract

Retrieval-augmented generation (RAG) can ground language-model responses in external passages, but retrieval alone does not ensure that evidence covers the user's question, addresses premises embedded in it, or supports a complete answer. This working paper describes COVTRIS-RAG, a local-first RAG system that combines hybrid lexical/dense retrieval, dual-polarity evidence selection, a coverage-first tri-state verifier, source-tier routing, and post-generation claim and format checks. The system issues one of three decisions: answer when retrieved evidence covers the request, refute a contradicted premise when evidence supports a correction, or abstain when coverage is insufficient.

The engineering work documented here adds optional Transformers support, LLM-only and BM25-only comparison systems, cache-integrity safeguards, configuration-fingerprinted evaluation checkpoints, expanded retrieval/classification/performance reporting, GPU metadata, and a Kaggle execution path. A completed one-case Ollama timing pilot and an interrupted five-case multiclass pilot are reported only as engineering observations. The 150-case evaluation set is preliminary and author-curated, retrieval annotations cover 100 cases, and 15 non-empty `pair_id` groups (45 cases: 18 validation and 27 test) cross validation and test. Accordingly, no general efficacy claim is made. An inspected GDPR response illustrates a separate answer-quality issue: the model gave the key deadline and extension but repeated itself and omitted a material qualifier, motivating a revised prompt that favors complete, cited answers without forced headings.

**Keywords:** retrieval-augmented generation; evidence coverage; premise verification; selective prediction; abstention; hybrid retrieval; answer completeness; reproducible evaluation.

## 1. Introduction

RAG augments a language model with retrieved passages at generation time and is widely used for knowledge-intensive question answering [1]. In evidence-sensitive settings, the important question is not simply whether a passage was retrieved. Evidence must cover what was asked, distinguish a supported premise from a false one, and support each factual statement in the response. A model can still answer beyond the retrieved material, overstate an exception, or produce an answer that is accurate but incomplete.

COVTRIS-RAG investigates a coverage-first formulation for this problem. It separates retrieval from a tri-state decision policy: `ANSWER`, `REFUTE_PREMISE`, or `ABSTAIN`. The intended policy is conservative. A query that lacks adequate evidence should not be answered merely because a plausible passage is nearby. A false premise should be corrected only when retrieved evidence supports that correction. When coverage is sufficient, the system should generate a response that answers each requested component and cites the supporting evidence.

This manuscript is a temporary record of implementation and evaluation scaffolding as of 16 December 2026. Earlier project notes include measurements from a pre-hardening prototype; those results are not reused here as new findings. The current branch has substantial engineering changes, but only a one-query completed timing pilot and a partially completed multiclass pilot are available for the new harness. The distinction between implementation and empirical validation is central to this draft.

## 2. Objectives and research questions

The system is designed to make evidence coverage, premise handling, and uncertainty visible in a laptop-scale RAG workflow. The following questions guide planned evaluation; they remain open empirical questions.

1. **RQ1:** Does coverage-first tri-state verification reduce unsupported answers compared with retrieval-only and confidence-threshold baselines?
2. **RQ2:** Does dual-polarity retrieval improve correction of false premises without increasing false refutations of valid questions?
3. **RQ3:** What latency and memory costs are associated with decomposition, counter-evidence retrieval, coverage verification, and claim auditing on a 6 GB laptop GPU?
4. **RQ4:** Does answer-level guidance that prioritizes all requested components and relevant qualifiers improve completeness without producing unnecessary verbosity?

These questions are not answered by the pilots described here. The ablation and benchmark infrastructure has been added to make them testable; the evaluation remains pending.

## 3. System overview

COVTRIS-RAG is a Python application with a local web interface, command-line entry point, JSON corpus and evaluation data, and optional persistent stores. Its pipeline can route among uploaded documents, a local knowledge corpus, and optional live-web sources. The closed-corpus benchmark disables live-web fallback to keep retrieval controlled.

### 3.1 Query analysis

The query-analysis stage identifies a neutral question and candidate presuppositions, and can create supportive and adversarial retrieval queries. The goal is to make an embedded assumption visible rather than letting it pass silently into generation. A lightweight path handles simple queries, while the configured language model handles more complex decomposition. Decomposition is a generation aid; extracted premises must still be checked against evidence.

### 3.2 Hybrid retrieval and evidence packing

The local corpus retriever combines Okapi BM25 with dense cosine similarity using reciprocal-rank fusion, lexical-specificity weighting, and cached query embeddings. The retrieval layer includes a dual-polarity strategy intended to balance supporting and contradicting evidence. Clause-aware selection and evidence packing constrain context supplied to the verifier and generator. Uploaded documents use a separate store and can be scoped to a particular file. The evidence inspector preserves passage identifiers and scores for review.

Retrieval results are candidate passages, not a set of facts that must all appear in the answer. A relevant answer should select only evidence that directly supports the requested claims. The prompt update described in Section 8 makes this distinction explicit because the right-side evidence inspector can contain more material than the answer needs.

### 3.3 Coverage-first tri-state verification

The verifier evaluates whether retrieved material covers the request before deciding whether an asserted premise is contradicted. `ANSWER` means evidence is judged sufficient to answer. `REFUTE_PREMISE` means one or more assumptions are contradicted by evidence, so the system should correct them and state the evidence-supported rule. `ABSTAIN` means coverage is insufficient for a grounded answer. This ordering is intended to prevent a local contradiction from being mistaken for a complete answer when the broader question remains unsupported.

The decision is distinct from the generated prose. A correct policy label does not guarantee that the answer includes every important qualifier, and a fluent answer does not prove that its claims are grounded. The evaluation framework therefore tracks decision outcomes, citation and claim heuristics, retrieval relevance where labeled, and timing separately.

### 3.4 Source routing and grounded generation

The main pipeline can consult uploaded-document evidence, then the base corpus, and optionally live web results according to routing and configuration. Model-memory fallback is an explicit opt-in path and is labeled unverified. Web sources pass through sanitization and relevance/credibility checks before use. Closed-corpus comparisons disable web retrieval unless a separate web-enabled experiment is declared.

The generator receives the user question, decision context, and selected evidence with source identifiers. It is instructed to cite material claims and avoid unsupported model memory. A claim-audit component provides heuristic or optional model-assisted review. Repetition and Markdown plugins clean formatting and report issues; they do not add facts or guarantee semantic completeness.

### 3.5 Persistence and interface

The web interface exposes conversation history, uploaded files, pipeline selection, and an inspector for evidence, verification/gate telemetry, and output-format diagnostics. SQLite and Qdrant support local persistence; PostgreSQL is optional. The default loopback deployment is intended for a local host. The architecture audit does not treat the interface as authenticated multi-user software.

## 4. Comparison systems and ablations

The benchmark harness exposes the following comparison family. The FVA-RAG-style and premise-verification comparators are local prompt-based reproductions or inspired baselines, not official implementations from the cited papers.

| Label | System | Purpose |
|---|---|---|
| B0 | LLM-only | Generation without retrieval |
| B1 | BM25-only | Lexical retrieval baseline |
| B2 | Dense retrieval | Vector-only retrieval baseline |
| B3 | Hybrid retrieval | BM25 plus dense retrieval |
| B4 | FVA-RAG-style | Local falsification/verification-alignment reproduction |
| P1 | COVTRIS-RAG | Full coverage-first pipeline |
| A1 | No decomposition | Decomposition ablation |
| A2 | No counter-evidence | Dual-polarity/counter-evidence ablation |
| A3 | No coverage gate | Coverage-verification ablation |
| A4 | No claim audit | Disables the post-answer claim-audit component |

The no-claim-audit system is an ablation of a post-generation audit stage; it should not be described as changing generation unless implementation evidence shows the audit result changes the answer. Systems should share corpus, generator, decoding settings, evidence budget, and source policy where feasible. Run fingerprints record effective settings so incompatible checkpoints are not silently combined.

## 5. Evaluation design and data limitations

The project evaluation file contains 150 cases across five domains and three categories: 50 grounded-valid, 50 false-premise, and 50 low-coverage/abstention cases. Cases are marked preliminary and author-curated without external expert review. One hundred cases contain supporting-evidence annotations that refer to the current 36-chunk corpus; 50 have no retrieval relevance labels. Retrieval metrics must therefore be reported only on the labeled subset, with the denominator shown.

The current validation/test split shares 15 non-empty `pair_id` groups, covering 45 cases (18 validation and 27 test); some related groups contain more than two cases. The test cases are not independent at the pair or concept level. This constrains interpretation of uncertainty intervals and makes it important to avoid tuning against test examples. Group-aware resampling can respect aligned pairs within a comparison, but cannot repair cross-split leakage or validate labels.

The expanded evaluation runner reports tri-state classification metrics, confusion matrices, per-category rates, retrieval P@K, Recall@K, hit rate, MRR and nDCG where labels permit, latency mean/P50/P95, paired bootstrap comparisons, and plots. Run manifests include data/config fingerprints, model/backend details, and hardware/GPU snapshots. Unavailable memory fields are reported as unavailable rather than inferred.

## 6. Engineering work completed on the current branch

| Area | Implementation recorded |
|---|---|
| Backends | Optional Hugging Face Transformers backend; shared benchmark backend factory; Ollama retained |
| Comparators | LLM-only and BM25-only baselines, in addition to dense, hybrid, and verification systems |
| Ablations | Switches for decomposition, counter-evidence, coverage, and claim audit |
| Embedding cache | Content-aware hashes, validation, and atomic persistence |
| Evaluation | Classification and retrieval metrics, latency percentiles, plots, paired cluster-bootstrap summaries |
| Resume and telemetry | Configuration-aware checkpoint fingerprints and environment/hardware metadata |
| Execution support | Kaggle notebook/setup guide and CI/static-analysis configuration |
| Answer generation | Updated prompts for complete, evidence-bound answers with flexible, non-repetitive formatting |

The last completed suite had 47 passing tests, up from the 37-test baseline. Ruff lint and formatting checks, Python `compileall`, and `pip check` also passed. Those checks preceded the latest prompt-string edit, which has not yet been rerun through the suite.

## 7. Preliminary real-model pilots

### 7.1 Completed one-case timing pilot

The completed pilot used Ollama `qwen3:4b` for generation and `nomic-embed-text:latest` for embeddings on an NVIDIA RTX 3050 Laptop GPU with 6 GB VRAM. It evaluated one grounded-valid GDPR query through each of ten systems. All ten records completed. Total measured evaluation time was 349.529 seconds, model loading took 2.756 seconds, and index construction took 11.630 seconds. The P1 COVTRIS-RAG record took 52.09 seconds.

This is a single-case timing observation, not a quality comparison. It cannot establish false-premise or abstention behavior, domain robustness, macro-F1, retrieval quality, or a stable latency distribution. The one-case summary's classification values are not interpretable because two of the three outcome classes are absent.

### 7.2 Interrupted multiclass pilot

A separate run selected five examples: two grounded-valid, two false-premise, and one low-coverage case. It completed only part of the planned system-by-case matrix and was interrupted while A3 was in progress. Partial observations are retained for debugging but excluded from complete benchmark claims.

### 7.3 Service availability

A later custom multi-part query did not finish within the local model timeout, after which Ollama was not reachable. The updated answer prompt has not yet been exercised in a fresh real-model response. The next live quality pass should include a short factual question, a multi-part question, a false-premise question, and an insufficient-evidence question. These qualitative checks do not replace the larger evaluation.

## 8. Answer completeness and presentation

The saved P1 answer for `legal_v01` addressed the main question: the standard response period is one month from receipt, and an extension of up to two further months may apply because of complexity or volume if the data subject is informed within the initial month and given reasons. The answer appeared under an opening sentence followed by separate headings and bullets that repeated the same deadline. It cited the relevant chunk but omitted “without undue delay” from its opening statement. The inspector displayed three additional candidate IDs unrelated to this answer.

This example shows two independent answer-quality dimensions. First, the response needs enough content to answer every part, including conditions and notice timing. Second, more words are not automatically better: repeated sections and irrelevant retrieved material make the governing rule harder to find. The target is a complete and appropriately scoped response, neither terse nor padded.

> **Illustrative target output — not a live post-change result:** A controller must respond without undue delay and within one month of receiving the request. If necessary because of the request’s complexity or volume, the period may be extended by up to two further months (three months total); the controller must tell the requester about the extension and its reasons within the first month. [gdpr_art12_3]

The updated prompts tell the generator to identify every requested component, include supported scope/conditions/exceptions, cite material claims close to where they appear, and use a paragraph for simple requests or short headings/lists when they clarify multiple parts. They also instruct it to treat retrieved items as candidates and select only directly relevant passages. This is a prompt-level change; no quantitative before/after result is available.

## 9. Limitations and validity threats

- **Dataset validity:** evaluation labels and corpus have not received independent expert review; legal examples need particular care.
- **Split dependence:** 15 non-empty `pair_id` groups cross validation and test (45 cases: 18 validation and 27 test), limiting independence and calibration interpretation.
- **Retrieval-label coverage:** relevance annotations exist for 100 of 150 cases, so retrieval metrics cannot cover the full set.
- **Pilot scale:** the completed real pilot has one query; the multiclass run is incomplete. Neither supports superiority claims.
- **Model availability:** Ollama became unavailable, preventing a fresh post-prompt answer check.
- **Measurement:** the one-case GPU snapshot is not a systematic peak-memory benchmark; process RSS was unavailable in the saved manifest.
- **Baseline fidelity:** FVA-RAG-style and premise-verification systems are local reproductions/inspired comparisons, not official code. Ablations must be described according to what each switch changes.
- **Publication hygiene:** bibliography records and the proprietary license ownership placeholder require review. This document is not publication-ready.

## 10. Planned work

1. Restore the local model service and inspect the updated prompt on grounded, multi-part, contradicted-premise, and insufficient-evidence questions. Preserve exact questions, answers, evidence IDs, and run settings.
2. Continue focused regression and full-suite testing, then run a staged pilot before committing GPU time to the full comparison matrix.
3. Validate retrieval relevance and decision labels with domain experts; create a group-aware split if claims require independent pair-level evaluation.
4. Run full baselines and ablations under a shared configuration; report denominators, confidence intervals, latency/memory methodology, partial-run status, and failures.
5. Verify sources and references, resolve license ownership, and regenerate the manuscript only from reviewed raw outputs.

## 11. Conclusion

COVTRIS-RAG has progressed from an existing local RAG prototype to a more reproducible engineering framework with additional backends, baselines, cache protections, evaluation metrics, checkpoint safeguards, and execution guidance. Its coverage-first tri-state design remains a testable research hypothesis rather than a demonstrated performance advantage. The first answer-format review exposed an issue that aggregate policy metrics do not capture: answers can be directionally correct yet omit a qualifier or repeat themselves under forced headings. The prompt was revised to target completeness, relevance, and citation placement. A fresh real-model check and a sufficiently powered evaluation remain necessary before drawing conclusions.

## References

The following entries are copied from the project's local bibliography as background pointers. Metadata and manuscript claims must be independently verified before publication.

[1] P. Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,” *Advances in Neural Information Processing Systems*, 2020. arXiv:2005.11401.

[2] Y. Geifman and R. El-Yaniv, “Selective Classification for Deep Neural Networks,” *Advances in Neural Information Processing Systems*, 2017.

[3] Y. Qin et al., “Don’t Let It Hallucinate: Premise Verification via Retrieval-Augmented Logical Reasoning,” *Transactions on Machine Learning Research*, 2026; arXiv:2504.06438. Entry copied from the project bibliography; verification pending.

[4] M. Ravishankara, “FVA-RAG: Falsification-Verification Alignment for Mitigating Sycophantic Hallucinations,” arXiv:2512.07015, 2025. Entry copied from the project bibliography; verification pending.

## Appendix A. Reproducibility record

| Field | Recorded value |
|---|---|
| Branch | `codex/covtris-rag-engineering-20261216` |
| Base commit | `2ef8b82df08a254c0a9423f0873371cab7d9425c` |
| Generation model | `qwen3:4b` |
| Embedding model | `nomic-embed-text:latest` |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 6 GiB |
| Completed pilot directory | `eval/runs/ollama-pilot-20261216` |
| Partial pilot directory | `eval/runs/ollama-pilot-multiclass-20261216` |
| Dataset status | Preliminary, author-curated, no external expert review |
