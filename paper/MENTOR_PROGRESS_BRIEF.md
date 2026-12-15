# COVTRIS-RAG Research Progress & Verification Brief (Mentor Review)

**Working Title:** COVTRIS-RAG: Coverage-First Tri-State Verification with Balanced Counter-Evidence Retrieval for Resource-Constrained RAG  
**Authors:** Arsh Inamdar & Kuldeep Girase (ZEAL College of Engineering & Research, Pune)  
**Primary Deliverables:** [COVTRIS_RAG_Final.pdf](file:///C:/Users/ARSH/PRISM-RAG-PROJECT/paper/COVTRIS_RAG_Final.pdf) (4-page IEEE two-column PDF) & [COVTRIS_RAG_Manuscript.tex](file:///C:/Users/ARSH/PRISM-RAG-PROJECT/paper/COVTRIS_RAG_Manuscript.tex)

---

## 1. Key Engineering & Research Milestones Completed
1. **Globally Unique System Naming (`COVTRIS-RAG`):** Renamed the working prototype (`PRISM-RAG`) to **COVTRIS-RAG** (*COVerage-First TRI-State Retrieval-Augmented Generation*) after web searches revealed pre-existing uses of the PRISM name in RAG literature.
2. **Removal of Lossy Final Summarization:** Removed mid-answer paragraph truncation (`last_meta_idx`) and short trailing `"Final Answer:"` tail replacement in [src/llm_client.py](file:///C:/Users/ARSH/PRISM-RAG-PROJECT/src/llm_client.py) and relaxed sentence-count caps in [src/pipeline.py](file:///C:/Users/ARSH/PRISM-RAG-PROJECT/src/pipeline.py), preserving complete multi-paragraph RAG answers across both live SSE streaming and synchronous runs.
3. **CertaGate-Inspired Robustness Enhancements (Without Altering Baselines):** Integrated Stage-0 adaptive lexical specificity ($\lambda(q)$ + logistic fusion $\alpha$) and temporal-staleness cue flags in [src/retriever.py](file:///C:/Users/ARSH/PRISM-RAG-PROJECT/src/retriever.py), prompt-injection sanitization + multi-factor web credibility ($\kappa(w)$) and peer corroboration in [src/web_fallback.py](file:///C:/Users/ARSH/PRISM-RAG-PROJECT/src/web_fallback.py), and normalized Shannon disagreement entropy ($H$) telemetry in [src/verifier.py](file:///C:/Users/ARSH/PRISM-RAG-PROJECT/src/verifier.py).
4. **Modern Obsidian-Teal 3-Pane Web UI (`web/index.html`):** Redesigned into a clean 3-pane workspace with Document Vault, Pipeline Selector, Complete Grounded Response panel, and Gate & NLI Telemetry inspector. Verified live on mock HTTP server (`http://127.0.0.1:8765`, 0 console/layout errors).

---

## 2. Live Local GPU Benchmark Results (Pre-Rename Prototype Run, `qwen3:4b`, RTX 3050 6 GB, `num_ctx=1536`)
> **Transparency Note:** Tables below report our completed 64.67-min hardware runs (`eval/v2_val` and `eval/v2_test`, SHA-256 corpus `18e7d6fdf1886601`, eval `87fbdb414e6852e7`) captured before post-rename enhancements (adaptive lexical weighting, entropy telemetry, web filtering, and full-answer non-truncation).

### Held-Out Validation (`v2_val`, $N=30$, with `--nli-audit`)
| System | PolicyAcc [95% CI] | FPRR | AbstainAcc | ValidAcc | PairMatch | LLM-NLI Support | Validation AURC | Latency |
|---|---|---|---|---|---|---|---|---|
| ConfidenceRAG | 36.7% [21.9%, 54.5%] | 0/10 (0.0%) | 1/10 (10.0%) | 10/10 (100.0%) | 0/4 (0.0%) | 72.4% (54/94) | 0.3108 | 12.06 s |
| COVTRIS-RAG* (Prototype) | **93.3%** [78.7%, 98.2%] | **9/10** (90.0%) | **10/10** (100.0%) | 9/10 (90.0%) | **4/4** (100.0%) | **77.4%** (37/56) | **0.0511** | 28.65 s |

### Stratified Held-Out Test Subset (`v2_test`, $N=30$, $\tau=0.0150$, 10 intact pairs)
| System | PolicyAcc [95% CI] | FPRR | AbstainAcc | ValidAcc | PairMatch | AnsLexOv / Cited | Latency |
|---|---|---|---|---|---|---|---|
| TraditionalRAG | 33.3% [19.2%, 51.2%] | 0/10 (0.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 0/10 (0.0%) | 38.2% / 57.7% | 11.72 s |
| BaselineRAG | 33.3% [19.2%, 51.2%] | 0/10 (0.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 0/10 (0.0%) | 40.3% / 47.4% | 11.21 s |
| FVA-RAG-style | 40.0% [24.6%, 57.7%] | 2/10 (20.0%) | 0/10 (0.0%) | 10/10 (100.0%) | 2/10 (20.0%) | 48.9% / 61.1% | 27.66 s |
| COVTRIS-RAG* (Prototype) | **90.0%** [74.4%, 96.5%] | **9/10** (90.0%) | **10/10** (100.0%) | 8/10 (80.0%) | **7/10** (70.0%) | 48.9% / 60.8% | 29.78 s |

---

## 3. Open Work Before Journal/Conference Camera-Ready Submission
1. **Live GPU Re-Run Post-Hardening & Full 120-Case `v2_test` Run:** Re-run `eval/run_eval.py` against local Ollama after today's adaptive lexical fusion & full-answer upgrades, plus complete the remaining 90 cases of `eval_v2.json` and GPU `COVTRIS-NoFalsify` / `Qin25-Premise` ablations.
2. **External Legal/Domain Expert Annotations:** Complete `human_claim_audit.csv` and independent validation of `corpus_v2.json` and `eval_v2.json` items.
3. **Contrastive Framing Fix:** Refine presupposition extraction on negative-phrasing valid questions (`sec_v02`, `sec_t02`, `sci_t01`) to eliminate 2/10 over-refutations.
