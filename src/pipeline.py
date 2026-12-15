"""Stage 4: Traditional RAG, Baseline Hybrid RAG, Confidence-Threshold RAG, FVA-RAG, and COVTRIS-RAG."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterator, List, Literal, Optional

from src.claim_auditor import ClaimAuditSummary, audit_answer_claims
from src.config import LegalRAGConfig
from src.decomposer import DecomposedQuery, PresuppositionDecomposer, fallback_keywords
from src.format_plugins import FormatReport, run_answer_format_plugins
from src.llm_client import (
    LLMBackend,
    LengthBudgetPlan,
    extract_json_object,
    parse_requested_word_count,
    plan_requested_length,
    split_reasoning_and_final_answer,
    stream_clean_answer_tokens,
)
from src.pdf_store import (
    SQLitePDFVectorStore,
    is_broad_summary_query,
    is_explicit_uploaded_doc_reference,
    is_pdf_meta_query,
)
from src.retriever import (
    HybridDualPolarityRetriever,
    RetrievedEvidence,
    compute_lexical_specificity,
    has_temporal_staleness_cue,
    pack_evidence_to_budget,
    select_balanced_evidence,
)
from src.verifier import (
    BlackBoxConstraintVerifier,
    PolicyDecision,
    VerificationResult,
    format_evidence_block,
)
from src.web_fallback import FreeWebFallback, WebFallbackReport, is_domain_registration_query


SourceTier = Literal["uploaded_pdf", "base_corpus", "web_fallback", "model_knowledge", "abstain"]

NAIVE_SYSTEM_PROMPT = """You are a grounded QA assistant.
Answer concisely in 2-4 sentences using ONLY the provided context and cite relevant sources.
Begin immediately with the answer sentence. Do NOT narrate your reasoning or start with 'Okay', 'Hmm', 'First, I need to', 'We are given', or 'Let me'."""

GROUNDED_ANSWER_PROMPT = """You are a grounded verification assistant producing clear, well-organized answers modeled on top conversational AI assistants (like ChatGPT, Claude, and Copilot).
Answer strictly using ONLY the retrieved evidence with exact inline citations (e.g., [chunk_id], PDF:filename p.X, or Article/Standard name).
Follow this clean structure when presenting facts:
- Start immediately with a direct, high-clarity summary sentence answering the core question.
- For multi-part rules, numbers, conditions, or exceptions, organize details under concise `###` subheadings and bullet points with bold lead-ins (`- **Term or Rule:** ...`).
- Never repeat sentences, restate prior bullets in different words, or pad with filler meta-commentary.
- Include every relevant exception, deadline, and nuance present in the evidence without cutting the explanation short.
If supplementary web context is included alongside an uploaded PDF, rely primarily on the uploaded PDF and separate extra web notes cleanly; if web text conflicts with the PDF, the PDF strictly governs.
Begin immediately with the answer itself—never start with 'Okay', 'Hmm', 'First, I need to', 'We are given', or 'Let me'."""

WEB_SYNTHESIS_PROMPT = """You are a grounded verification assistant analyzing live web search and authoritative registry (RDAP) sources.
Answer strictly using ONLY the verified sources provided below, structured cleanly like a modern AI assistant:
- Start directly with a concise overview sentence answering the user's question.
- Organize supporting details cleanly using short `###` headings and non-repetitive bullet points (`- **Detail:** ...`), citing every factual claim inline (e.g., [web_rdap_1] or [web_wiki_1]) plus source title/URL.
- Do NOT repeat facts across paragraphs or restate the opening line at the end.
If retrieved snippets do not verify part of the question, state clearly that it could not be verified rather than guessing from memory.
Begin immediately with the answer itself—never write meta-commentary about instructions, prompts, or search chunks."""

UNIVERSAL_ASSISTANT_PROMPT = """You are a clear, knowledgeable modern AI assistant (like ChatGPT, Claude, Gemini, or GitHub Copilot).
Structure your answer cleanly with a direct opening sentence, helpful `###` section headings, and crisp non-repetitive bullet points or code blocks as appropriate.
Never repeat lines or narrate internal reasoning—begin directly with the answer."""

REFUTE_PREMISE_PROMPT = """You are a grounded verification assistant.
One or more user assumptions are CONTRADICTED by the retrieved evidence.
Begin immediately with clean structured prose/bullets (no 'Okay', 'Hmm', 'Let me' preambles and zero repetitive sentences) using ONLY retrieved evidence:
### Direct Correction
- Refute each false premise clearly with its exact inline citation.
### Governing Facts from Evidence
- State completely what the governing rule, exception, or evidence establishes with citations."""


@dataclass(frozen=True)
class RAGResult:
    system_name: str
    query: str
    decision: PolicyDecision
    answer: str
    evidence_ids: List[str]
    decomposed: DecomposedQuery | None
    verification: VerificationResult | None
    latency_ms: float
    source_tier: SourceTier = "base_corpus"
    used_web_fallback: bool = False
    web_urls: Dict[str, str] = field(default_factory=dict)
    web_report: WebFallbackReport | None = None
    claim_audit: ClaimAuditSummary | None = None
    candidate_ids: List[str] = field(default_factory=list)
    reasoning_trace: str = ""
    max_retrieval_score: float = 0.0
    max_dense_score: float = 0.0
    max_lexical_overlap: float = 0.0
    source_label: str = ""
    length_plan: Dict[str, Any] | None = None
    format_report: Dict[str, Any] | None = None


def format_source_attribution(
    source_tier: SourceTier,
    decision: PolicyDecision,
    evidence_ids: Optional[List[str]] = None,
    used_web: bool = False,
) -> str:
    """Explicit attribution string distinguishing sourced, model-memory, and abstained responses."""
    if decision == "ABSTAIN" or source_tier == "abstain":
        return "ABSTENTION (No Verified Source — Insufficient Evidence)"
    if source_tier == "model_knowledge":
        return "MODEL MEMORY FALLBACK (Unverified — Relies on Model Parameters Only, No External Evidence)"
    n_ev = len(evidence_ids or [])
    if source_tier == "uploaded_pdf":
        return f"SOURCED: Uploaded Document + {'Web' if used_web else 'Local Store'} ({n_ev} chunks)"
    if source_tier == "web_fallback":
        return f"SOURCED: Live Verified Web Search ({n_ev} sources)"
    return f"SOURCED: Local Knowledge Corpus ({n_ev} chunks)"


def _serialize_evidence(evidence: List[RetrievedEvidence], web_urls: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    urls = web_urls or {}
    return [
        {
            "chunk_id": e.chunk.chunk_id,
            "article": e.chunk.article,
            "title": e.chunk.title,
            "clause_type": e.chunk.clause_type,
            "polarity": e.polarity,
            "score": round(e.score, 4),
            "text": e.chunk.text,
            "url": urls.get(e.chunk.chunk_id, ""),
        }
        for e in evidence
    ]


def _collect_clean_stream(
    llm: LLMBackend,
    system_prompt: str,
    user_prompt: str,
    raw_chunks_out: List[str],
    max_tokens: Optional[int] = None,
    num_ctx: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield sanitized live token events while capturing the full raw text for post-split."""
    try:
        raw_iter = llm.chat_stream(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            num_ctx=num_ctx,
        )
    except TypeError:
        raw_iter = llm.chat_stream(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
        )
    for clean_tok in stream_clean_answer_tokens(raw_iter, raw_chunks_out):
        yield {"type": "token", "text": clean_tok}


class TraditionalDenseRAG:
    """Traditional Dense-Only Vector RAG baseline (Lewis et al., 2020 bi-encoder single-pass)."""

    def __init__(
        self,
        retriever: HybridDualPolarityRetriever,
        llm: LLMBackend,
        top_k: int = 4,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k

    def run_stream(self, query: str) -> Iterator[Dict[str, Any]]:
        t0 = time.perf_counter()
        yield {"type": "stage", "stage": "retrieving", "message": "Running Traditional Dense-Only vector retrieval..."}
        evidence = pack_evidence_to_budget(
            self.retriever.retrieve_dense_only(query, top_k=self.top_k),
            max_total_chars=3800,
        )
        yield {"type": "evidence", "evidence": _serialize_evidence(evidence)}
        yield {"type": "stage", "stage": "generating", "message": "Streaming TraditionalRAG answer..."}
        context = format_evidence_block(evidence)
        parts: List[str] = []
        yield from _collect_clean_stream(
            self.llm,
            NAIVE_SYSTEM_PROMPT,
            f"Question: {query}\n\nContext:\n{context}",
            parts,
        )
        raw_answer = "".join(parts).strip()
        answer, reasoning = split_reasoning_and_final_answer(raw_answer)
        audit = audit_answer_claims(answer, evidence)
        elapsed = (time.perf_counter() - t0) * 1000.0
        result = RAGResult(
            system_name="TraditionalRAG",
            query=query,
            decision="ANSWER",
            answer=answer,
            evidence_ids=[e.chunk.chunk_id for e in evidence],
            decomposed=None,
            verification=None,
            latency_ms=elapsed,
            source_tier="base_corpus",
            claim_audit=audit,
            reasoning_trace=reasoning,
            max_retrieval_score=max((e.score for e in evidence), default=0.0),
            max_dense_score=max((e.dense_score for e in evidence), default=0.0),
            max_lexical_overlap=max((e.lexical_overlap for e in evidence), default=0.0),
        )
        yield {"type": "final_answer", "answer": answer, "reasoning": reasoning}
        yield {"type": "audit", "audit": asdict(audit)}
        yield {
            "type": "done",
            "system": "TraditionalRAG",
            "decision": result.decision,
            "source_tier": result.source_tier,
            "latency_ms": round(elapsed, 1),
            "used_web_fallback": False,
            "result": result,
        }

    def run(self, query: str) -> RAGResult:
        final_result: Optional[RAGResult] = None
        for event in self.run_stream(query):
            if event["type"] == "done":
                final_result = event["result"]
        assert final_result is not None
        return final_result


class BaselineHybridRAG:
    """Standard Hybrid BM25+Dense+RRF RAG baseline (no premise verification or falsification)."""

    def __init__(
        self,
        retriever: HybridDualPolarityRetriever,
        llm: LLMBackend,
        top_k: int = 4,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k

    def run_stream(self, query: str) -> Iterator[Dict[str, Any]]:
        t0 = time.perf_counter()
        yield {"type": "stage", "stage": "retrieving", "message": "Running Baseline Hybrid (BM25 + Dense) retrieval..."}
        evidence = pack_evidence_to_budget(
            self.retriever.retrieve_single(query, top_k=self.top_k, polarity="support"),
            max_total_chars=3800,
        )
        yield {"type": "evidence", "evidence": _serialize_evidence(evidence)}
        yield {"type": "stage", "stage": "generating", "message": "Streaming BaselineRAG answer..."}
        context = format_evidence_block(evidence)
        parts: List[str] = []
        yield from _collect_clean_stream(
            self.llm,
            NAIVE_SYSTEM_PROMPT,
            f"Question: {query}\n\nContext:\n{context}",
            parts,
        )
        raw_answer = "".join(parts).strip()
        answer, reasoning = split_reasoning_and_final_answer(raw_answer)
        audit = audit_answer_claims(answer, evidence)
        elapsed = (time.perf_counter() - t0) * 1000.0
        result = RAGResult(
            system_name="BaselineRAG",
            query=query,
            decision="ANSWER",
            answer=answer,
            evidence_ids=[e.chunk.chunk_id for e in evidence],
            decomposed=None,
            verification=None,
            latency_ms=elapsed,
            source_tier="base_corpus",
            claim_audit=audit,
            reasoning_trace=reasoning,
            max_retrieval_score=max((e.score for e in evidence), default=0.0),
            max_dense_score=max((e.dense_score for e in evidence), default=0.0),
            max_lexical_overlap=max((e.lexical_overlap for e in evidence), default=0.0),
        )
        yield {"type": "final_answer", "answer": answer, "reasoning": reasoning}
        yield {"type": "audit", "audit": asdict(audit)}
        yield {
            "type": "done",
            "system": "BaselineRAG",
            "decision": result.decision,
            "source_tier": result.source_tier,
            "latency_ms": round(elapsed, 1),
            "used_web_fallback": False,
            "result": result,
        }

    def run(self, query: str) -> RAGResult:
        final_result: Optional[RAGResult] = None
        for event in self.run_stream(query):
            if event["type"] == "done":
                final_result = event["result"]
        assert final_result is not None
        return final_result


# Backwards-compatible alias for existing callers/tests
NaiveLegalRAG = BaselineHybridRAG


class ConfidenceThresholdRAG:
    """Retrieval-confidence gating baseline (abstains on low score, lacks premise falsification)."""

    def __init__(
        self,
        retriever: HybridDualPolarityRetriever,
        llm: LLMBackend,
        top_k: int = 4,
        min_lexical_overlap: float = 0.14,
        min_dense_score: float = 0.55,
        min_retrieval_score: Optional[float] = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.min_lexical_overlap = min_lexical_overlap
        self.min_dense_score = min_dense_score
        self.min_retrieval_score = min_retrieval_score

    def run(self, query: str) -> RAGResult:
        t0 = time.perf_counter()
        evidence = pack_evidence_to_budget(
            self.retriever.retrieve_single(query, top_k=self.top_k, polarity="support"),
            max_total_chars=3800,
        )
        max_score = max((e.score for e in evidence), default=0.0)
        max_lex = max((e.lexical_overlap for e in evidence), default=0.0)
        max_dense = max((e.dense_score for e in evidence), default=0.0)

        low_conf = (
            (not evidence)
            or (self.min_retrieval_score is not None and max_score < self.min_retrieval_score)
            or (max_lex < self.min_lexical_overlap and max_dense < self.min_dense_score)
        )
        if low_conf:
            elapsed = (time.perf_counter() - t0) * 1000.0
            msg = "ABSTAIN: Retrieval confidence below threshold."
            return RAGResult(
                system_name="ConfidenceRAG",
                query=query,
                decision="ABSTAIN",
                answer=msg,
                evidence_ids=[e.chunk.chunk_id for e in evidence],
                decomposed=None,
                verification=None,
                latency_ms=elapsed,
                source_tier="abstain",
                claim_audit=audit_answer_claims(msg, evidence),
                max_retrieval_score=max_score,
                max_dense_score=max_dense,
                max_lexical_overlap=max_lex,
            )

        context = format_evidence_block(evidence)
        raw_answer = self.llm.chat(
            system_prompt=NAIVE_SYSTEM_PROMPT,
            user_prompt=f"Question: {query}\n\nContext:\n{context}",
        )
        answer, reasoning = split_reasoning_and_final_answer(raw_answer)
        elapsed = (time.perf_counter() - t0) * 1000.0
        return RAGResult(
            system_name="ConfidenceRAG",
            query=query,
            decision="ANSWER",
            answer=answer,
            evidence_ids=[e.chunk.chunk_id for e in evidence],
            decomposed=None,
            verification=None,
            latency_ms=elapsed,
            source_tier="base_corpus",
            claim_audit=audit_answer_claims(answer, evidence),
            reasoning_trace=reasoning,
            max_retrieval_score=max_score,
            max_dense_score=max_dense,
            max_lexical_overlap=max_lex,
        )


FVA_KILL_QUERY_PROMPT = """You are a FVA-RAG falsification agent (kill-query generator).
Given a user question and an initial draft answer, generate 2 concise adversarial search queries to find exceptions, deadlines, counter-examples, or contradicting clauses.
Return STRICT JSON ONLY: {"kill_queries": ["query 1", "query 2"]}"""

FVA_ADJUDICATE_PROMPT = """You are a FVA-RAG dual-verification adjudicator.
Compare the draft answer against the pooled support context and adversarial anti-context.
Return STRICT JSON ONLY:
{
  "decision": "ANSWER | REFUTE_PREMISE | ABSTAIN",
  "contradicted": false,
  "reason": "short 1-sentence justification"
}"""


class FVARAGBaseline:
    """Draft -> Adversarial Kill-Query Anti-Context -> Dual Adjudication baseline (arXiv:2512.07015).

    Unlike PRISM-RAG, FVA-RAG (1) drafts before coverage verification, (2) lacks PRISM's deterministic
    coverage-first tri-state policy ordering (not covers -> ABSTAIN prior to presupposition contradiction),
    and (3) pools support + anti-context chunks without balanced dual-polarity budget pruning.
    """

    def __init__(
        self,
        retriever: HybridDualPolarityRetriever,
        llm: LLMBackend,
        top_k: int = 4,
        json_max_tokens: int = 320,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.json_max_tokens = json_max_tokens

    def run_stream(self, query: str) -> Iterator[Dict[str, Any]]:
        t0 = time.perf_counter()
        yield {"type": "stage", "stage": "retrieving", "message": "FVA-RAG Stage 1: Retrieving initial support context..."}
        support_ev = self.retriever.retrieve_single(query, top_k=self.top_k, polarity="support")
        draft_context = format_evidence_block(pack_evidence_to_budget(support_ev, max_total_chars=2600))
        draft_raw = self.llm.chat(
            system_prompt=NAIVE_SYSTEM_PROMPT,
            user_prompt=f"Question: {query}\n\nContext:\n{draft_context}",
        )
        draft_answer, _ = split_reasoning_and_final_answer(draft_raw)

        yield {"type": "stage", "stage": "verifying", "message": "FVA-RAG Stage 2: Generating kill-queries & retrieving anti-context..."}
        kill_raw = self.llm.chat(
            system_prompt=FVA_KILL_QUERY_PROMPT,
            user_prompt=f"Question: {query}\n\nDraft Answer:\n{draft_answer}",
            json_mode=True,
            max_tokens=self.json_max_tokens,
        )
        parsed_kill = extract_json_object(kill_raw)
        kill_queries = [str(q).strip() for q in parsed_kill.get("kill_queries", []) if str(q).strip()][:2]
        if not kill_queries:
            kill_queries = [f"{fallback_keywords(query)} exception not exempt"]

        pooled_by_id: Dict[str, RetrievedEvidence] = {ev.chunk.chunk_id: ev for ev in support_ev}
        for kq in kill_queries:
            for ev in self.retriever.retrieve_single(kq, top_k=3, polarity="falsify"):
                existing = pooled_by_id.get(ev.chunk.chunk_id)
                if existing is None or ev.score > existing.score:
                    pooled_by_id[ev.chunk.chunk_id] = ev

        # Naive score-ordered pooling without dual-polarity budget preservation
        raw_pooled = sorted(pooled_by_id.values(), key=lambda x: x.score, reverse=True)
        evidence = pack_evidence_to_budget(raw_pooled, max_total_chars=3600)
        yield {"type": "evidence", "evidence": _serialize_evidence(evidence)}

        adj_raw = self.llm.chat(
            system_prompt=FVA_ADJUDICATE_PROMPT,
            user_prompt=(
                f"Question: {query}\n\nInitial Draft:\n{draft_answer}\n\n"
                f"Pooled Context + Anti-Context:\n{format_evidence_block(evidence)}"
            ),
            json_mode=True,
            max_tokens=self.json_max_tokens,
        )
        adj = extract_json_object(adj_raw)
        raw_decision = str(adj.get("decision", "")).strip().upper()
        if raw_decision not in {"ANSWER", "REFUTE_PREMISE", "ABSTAIN"}:
            raw_decision = "REFUTE_PREMISE" if adj.get("contradicted") else "ANSWER"

        yield {"type": "stage", "stage": "generating", "message": f"FVA-RAG Stage 3: Adjudicated {raw_decision}..."}
        if raw_decision == "ABSTAIN":
            answer = "ABSTAIN: FVA-RAG dual verification found insufficient support across pooled evidence."
            reasoning = str(adj.get("reason", ""))
            yield {"type": "token", "text": answer}
        elif raw_decision == "REFUTE_PREMISE":
            reason_note = str(adj.get("reason", "Premise contradicted by anti-context."))
            parts: List[str] = []
            yield from _collect_clean_stream(
                self.llm,
                REFUTE_PREMISE_PROMPT,
                f"Question: {query}\n\nAdjudication Findings:\n- {reason_note}\n\nEvidence:\n{format_evidence_block(evidence)}",
                parts,
            )
            raw_ans = "".join(parts).strip()
            answer, reasoning = split_reasoning_and_final_answer(raw_ans)
        else:
            answer = draft_answer
            reasoning = str(adj.get("reason", ""))
            yield {"type": "token", "text": answer}

        audit = audit_answer_claims(answer, evidence)
        elapsed = (time.perf_counter() - t0) * 1000.0
        result = RAGResult(
            system_name="FVA-RAG",
            query=query,
            decision=raw_decision,
            answer=answer,
            evidence_ids=[e.chunk.chunk_id for e in evidence],
            decomposed=None,
            verification=None,
            latency_ms=elapsed,
            source_tier="abstain" if raw_decision == "ABSTAIN" else "base_corpus",
            claim_audit=audit,
            candidate_ids=[e.chunk.chunk_id for e in raw_pooled[:8]],
            reasoning_trace=reasoning,
            max_retrieval_score=max((e.score for e in evidence), default=0.0),
            max_dense_score=max((e.dense_score for e in evidence), default=0.0),
            max_lexical_overlap=max((e.lexical_overlap for e in evidence), default=0.0),
        )
        yield {"type": "final_answer", "answer": answer, "reasoning": reasoning}
        yield {"type": "audit", "audit": asdict(audit)}
        yield {
            "type": "done",
            "system": "FVA-RAG",
            "decision": result.decision,
            "source_tier": result.source_tier,
            "latency_ms": round(elapsed, 1),
            "used_web_fallback": False,
            "result": result,
        }

    def run(self, query: str) -> RAGResult:
        final_result: Optional[RAGResult] = None
        for event in self.run_stream(query):
            if event["type"] == "done":
                final_result = event["result"]
        assert final_result is not None
        return final_result


PREMISE_VERIFY_ONLY_PROMPT = """You are a premise verification judge for RAG.
Given extracted query presuppositions and single-polarity retrieved passages, check each presupposition directly:
- CONTRADICTED if any retrieved passage explicitly disproves it
- SUPPORTED if retrieved passages confirm it
- INSUFFICIENT if not confirmed
Return STRICT JSON ONLY:
{
  "checks": [
    {"presupposition": "...", "status": "SUPPORTED | CONTRADICTED | INSUFFICIENT", "evidence_ids": ["..."], "reason": "..."}
  ]
}"""


class PremiseVerifyBaseline:
    """Single-polarity pre-generation premise verification baseline (inspired by Qin et al., arXiv:2504.06438).

    Isolates premise checking WITHOUT PRISM's dual-polarity Q-/exception budget packing and WITHOUT
    PRISM's coverage-first tri-state gate (corpus_covers_question checked before contradiction/answer).
    """

    def __init__(
        self,
        retriever: HybridDualPolarityRetriever,
        llm: LLMBackend,
        top_k: int = 4,
        json_max_tokens: int = 320,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.decomposer = PresuppositionDecomposer(llm, max_tokens=json_max_tokens)
        self.json_max_tokens = json_max_tokens

    def run_stream(self, query: str) -> Iterator[Dict[str, Any]]:
        t0 = time.perf_counter()
        yield {"type": "stage", "stage": "decomposing", "message": "Qin25-Premise: Extracting presuppositions..."}
        decomposed = self.decomposer.decompose(query)
        evidence = pack_evidence_to_budget(
            self.retriever.retrieve_single(decomposed.core_question or query, top_k=self.top_k, polarity="support"),
            max_total_chars=3600,
        )
        yield {"type": "evidence", "evidence": _serialize_evidence(evidence)}
        yield {"type": "stage", "stage": "verifying", "message": "Qin25-Premise: Checking extracted premises..."}

        decision: PolicyDecision = "ANSWER"
        reasons: List[str] = []
        if decomposed.presuppositions:
            raw = self.llm.chat(
                system_prompt=PREMISE_VERIFY_ONLY_PROMPT,
                user_prompt=(
                    f"Presuppositions:\n" + "\n".join(f"- {p}" for p in decomposed.presuppositions)
                    + f"\n\nRetrieved Evidence:\n{format_evidence_block(evidence, max_chars_per_chunk=480)}"
                ),
                json_mode=True,
                max_tokens=self.json_max_tokens,
            )
            parsed = extract_json_object(raw)
            checks = [c for c in parsed.get("checks", []) if isinstance(c, dict)]
            statuses = [str(c.get("status", "INSUFFICIENT")).strip().upper() for c in checks]
            if any(s == "CONTRADICTED" for s in statuses):
                decision = "REFUTE_PREMISE"
                reasons = [
                    f"- {c.get('presupposition', '')}: {c.get('reason', '')}"
                    for c in checks
                    if str(c.get("status", "")).strip().upper() == "CONTRADICTED"
                ]
            elif statuses and all(s == "INSUFFICIENT" for s in statuses):
                decision = "ABSTAIN"

        yield {"type": "stage", "stage": "generating", "message": f"Qin25-Premise: Synthesizing {decision}..."}
        if decision == "ABSTAIN":
            answer = "ABSTAIN: Extracted query premises were marked INSUFFICIENT in single-polarity evidence."
            reasoning = ""
            yield {"type": "token", "text": answer}
        else:
            sys_prompt = REFUTE_PREMISE_PROMPT if decision == "REFUTE_PREMISE" else GROUNDED_ANSWER_PROMPT
            usr_prompt = (
                f"Question: {query}\n\n"
                + (f"Contradicted Premises:\n{chr(10).join(reasons)}\n\n" if reasons else "")
                + f"Retrieved Evidence:\n{format_evidence_block(evidence)}"
            )
            parts: List[str] = []
            yield from _collect_clean_stream(self.llm, sys_prompt, usr_prompt, parts)
            answer, reasoning = split_reasoning_and_final_answer("".join(parts).strip())

        audit = audit_answer_claims(answer, evidence)
        elapsed = (time.perf_counter() - t0) * 1000.0
        result = RAGResult(
            system_name="Qin25-Premise",
            query=query,
            decision=decision,
            answer=answer,
            evidence_ids=[e.chunk.chunk_id for e in evidence],
            decomposed=decomposed,
            verification=None,
            latency_ms=elapsed,
            source_tier="abstain" if decision == "ABSTAIN" else "base_corpus",
            claim_audit=audit,
            reasoning_trace=reasoning,
            max_retrieval_score=max((e.score for e in evidence), default=0.0),
            max_dense_score=max((e.dense_score for e in evidence), default=0.0),
            max_lexical_overlap=max((e.lexical_overlap for e in evidence), default=0.0),
        )
        yield {"type": "final_answer", "answer": answer, "reasoning": reasoning}
        yield {"type": "audit", "audit": asdict(audit)}
        yield {
            "type": "done",
            "system": "Qin25-Premise",
            "decision": result.decision,
            "source_tier": result.source_tier,
            "latency_ms": round(elapsed, 1),
            "used_web_fallback": False,
            "result": result,
        }

    def run(self, query: str) -> RAGResult:
        final_result: Optional[RAGResult] = None
        for event in self.run_stream(query):
            if event["type"] == "done":
                final_result = event["result"]
        assert final_result is not None
        return final_result


class COVTRISRAG:
    """COVTRIS-RAG: Coverage-First Tri-State Verification & Dual-Polarity Retrieval Engine."""

    def __init__(
        self,
        retriever: HybridDualPolarityRetriever,
        llm: LLMBackend,
        config: LegalRAGConfig | None = None,
        web_fallback: Optional[FreeWebFallback] = None,
        pdf_store: Optional[SQLitePDFVectorStore] = None,
        enable_falsify: bool = True,
    ) -> None:
        self.config = config or LegalRAGConfig()
        self.retriever = retriever
        self.llm = llm
        self.pdf_store = pdf_store
        self.enable_falsify = enable_falsify
        self.decomposer = PresuppositionDecomposer(llm, max_tokens=self.config.json_max_tokens)
        self.verifier = BlackBoxConstraintVerifier(
            llm=llm,
            min_retrieval_score=self.config.min_retrieval_score,
            max_tokens=self.config.json_max_tokens,
        )
        self.web_fallback = web_fallback or FreeWebFallback(
            timeout_sec=self.config.web_fallback_timeout_sec,
            max_results=self.config.web_fallback_max_results,
        )

    def run_stream(
        self,
        query: str,
        use_web_fallback: Optional[bool] = None,
        enrich_pdf_with_web: bool = False,
        assistant_fallback: bool = False,
        session_id: str = "default",
        format_check_external: bool = False,
    ) -> Iterator[Dict[str, Any]]:
        t0 = time.perf_counter()
        allow_web = self.config.enable_web_fallback if use_web_fallback is None else use_web_fallback

        has_pdfs = self.pdf_store is not None and self.pdf_store.has_documents(session_id=session_id)
        doc_ref = is_explicit_uploaded_doc_reference(query)
        broad_summary = is_broad_summary_query(query)
        lock_to_pdf = has_pdfs and (is_pdf_meta_query(query) or doc_ref)
        missing_requested_pdf = (not has_pdfs) and doc_ref

        yield {"type": "stage", "stage": "decomposing", "message": "Analyzing query premises & search keywords..."}
        # Fast-path bypasses expensive LLM decomposition on direct PDF summary/meta lookups
        decomposed = self.decomposer.decompose(
            query,
            allow_fast_path=bool(lock_to_pdf and (broad_summary or is_pdf_meta_query(query))),
        )
        yield {"type": "decomposed", "decomposed": asdict(decomposed)}

        if missing_requested_pdf:
            yield {
                "type": "stage",
                "stage": "verifying",
                "message": "Query references an uploaded PDF/document, but none is uploaded in this session.",
            }
            verification = VerificationResult(
                decision="ABSTAIN",
                corpus_covers_question=False,
                checks=[],
                max_retrieval_score=0.0,
            )
            yield {"type": "evidence", "evidence": []}
            yield {
                "type": "verification",
                "verification": {
                    "decision": "ABSTAIN",
                    "source_tier": "abstain",
                    "corpus_covers_question": False,
                    "max_retrieval_score": 0.0,
                    "checks": [],
                    "used_web_fallback": False,
                },
            }
            msg = (
                "ABSTAIN: Your question asks about an uploaded PDF/document, but your active session currently "
                "has 0 uploaded PDFs. Please upload your PDF under 'Upload PDF / Docs' first—I will not guess "
                "or search the web for unrelated PDF definitions."
            )
            yield {"type": "token", "text": msg}
            elapsed = (time.perf_counter() - t0) * 1000.0
            result = RAGResult(
                system_name="COVTRIS-RAG",
                query=query,
                decision="ABSTAIN",
                answer=msg,
                evidence_ids=[],
                decomposed=decomposed,
                verification=verification,
                latency_ms=elapsed,
                source_tier="abstain",
                used_web_fallback=False,
            )
            yield {
                "type": "done",
                "system": "COVTRIS-RAG",
                "decision": "ABSTAIN",
                "source_tier": "abstain",
                "latency_ms": round(elapsed, 1),
                "used_web_fallback": False,
                "result": result,
            }
            return

        falsify_queries = decomposed.falsify_queries if self.enable_falsify else []
        top_k_falsify = self.config.top_k_falsify if self.enable_falsify else 0

        evidence: List[RetrievedEvidence] = []
        candidate_ids: List[str] = []
        verification: Optional[VerificationResult] = None
        last_verification: Optional[VerificationResult] = None
        source_tier: SourceTier = "abstain"
        used_web = False
        web_urls: Dict[str, str] = {}
        web_report: Optional[WebFallbackReport] = None

        # TIER 1: Uploaded PDF Vector Store (ALWAYS checked first when documents exist in session)
        if has_pdfs and self.pdf_store is not None:
            yield {
                "type": "stage",
                "stage": "retrieving",
                "message": "Tier 1: Searching uploaded PDF vector database first...",
            }
            pdf_raw = self.pdf_store.retrieve_dual_polarity(
                support_queries=decomposed.support_queries,
                falsify_queries=falsify_queries,
                top_k_support=self.config.top_k_support,
                top_k_falsify=top_k_falsify,
                session_id=session_id,
                raw_query=query,
            )
            pdf_budget = 4400 if broad_summary else 3800
            pdf_evidence = pack_evidence_to_budget(pdf_raw, max_total_chars=pdf_budget, max_chunk_chars=750)

            yield {
                "type": "stage",
                "stage": "verifying",
                "message": "Verifying query against uploaded PDF context...",
            }
            pdf_ver = (
                VerificationResult(
                    decision="ANSWER",
                    corpus_covers_question=True,
                    checks=[],
                    max_retrieval_score=max((e.score for e in pdf_evidence), default=0.05),
                )
                if (lock_to_pdf and broad_summary and pdf_evidence)
                else self.verifier.verify(
                    decomposed,
                    pdf_evidence,
                    tier="pdf",
                    allow_fast_pdf_skip=not lock_to_pdf,
                )
            )
            candidate_ids = [e.chunk.chunk_id for e in pdf_evidence]
            last_verification = pdf_ver

            if pdf_ver.decision != "ABSTAIN" or lock_to_pdf:
                evidence = pdf_evidence
                verification = pdf_ver
                if lock_to_pdf and pdf_ver.decision == "ABSTAIN" and pdf_evidence:
                    verification = VerificationResult(
                        decision="ANSWER",
                        corpus_covers_question=True,
                        checks=pdf_ver.checks,
                        max_retrieval_score=pdf_ver.max_retrieval_score,
                    )
                source_tier = "uploaded_pdf"

                if enrich_pdf_with_web and allow_web:
                    search_q = decomposed.search_keywords or decomposed.core_question
                    yield {
                        "type": "stage",
                        "stage": "web_fallback",
                        "message": f"Enriching PDF answer with supplementary web context for '{search_q}'...",
                    }
                    web_ev, web_urls, web_report = self.web_fallback.search_with_report(search_q)
                    yield {"type": "web_report", "report": web_report.to_dict()}
                    if web_ev:
                        used_web = True
                        # Reserve primary budget for PDF chunks so web snippets never push Page 1 out of num_ctx
                        pdf_reserved = pack_evidence_to_budget(evidence, max_total_chars=3200, max_chunk_chars=650)
                        web_reserved = pack_evidence_to_budget(web_ev, max_total_chars=1100, max_chunk_chars=450)
                        evidence = pdf_reserved + web_reserved

        # TIER 2: Base Local Multi-Domain Corpus (skipped if locked to uploaded PDF)
        if verification is None and not lock_to_pdf:
            yield {
                "type": "stage",
                "stage": "retrieving",
                "message": (
                    "Tier 2: Running dual-polarity reranked retrieval on multi-domain corpus..."
                    if self.enable_falsify
                    else "Tier 2: Running supportive retrieval on multi-domain corpus..."
                ),
            }
            corpus_raw = self.retriever.retrieve_dual_polarity(
                support_queries=decomposed.support_queries,
                falsify_queries=falsify_queries,
                top_k_support=self.config.top_k_support,
                top_k_falsify=top_k_falsify,
            )
            tier2_balanced = select_balanced_evidence(corpus_raw, max_support=2, max_falsify=2, max_total=4)
            tier2_budget = 2600 if self.config.num_ctx <= 2048 else 3600
            corpus_evidence = pack_evidence_to_budget(tier2_balanced, max_total_chars=tier2_budget, max_chunk_chars=750)
            candidate_ids = [e.chunk.chunk_id for e in corpus_evidence]
            yield {
                "type": "stage",
                "stage": "verifying",
                "message": "Checking premise constraints against local knowledge corpus...",
            }
            corpus_ver = self.verifier.verify(decomposed, corpus_evidence, tier="corpus")
            last_verification = corpus_ver
            if corpus_ver.decision != "ABSTAIN":
                evidence = corpus_evidence
                verification = corpus_ver
                source_tier = "base_corpus"

        # TIER 3: Free Open-Web Fallback (ONLY if Tier 1 and Tier 2 lack coverage)
        if verification is None and allow_web and not lock_to_pdf:
            clean_q = fallback_keywords(query, max_terms=10)
            search_q = clean_q if clean_q else (decomposed.search_keywords or decomposed.core_question)
            yield {
                "type": "stage",
                "stage": "web_fallback",
                "message": f"Tier 3: Searching live open web for '{search_q}'...",
            }
            try:
                web_raw, web_urls, web_report = self.web_fallback.search_with_report(
                    search_q, relevance_query=query
                )
            except TypeError:
                web_raw, web_urls, web_report = self.web_fallback.search_with_report(search_q)
            yield {"type": "web_report", "report": web_report.to_dict()}
            if web_raw:
                used_web = True
                web_evidence = pack_evidence_to_budget(web_raw, max_total_chars=3600, max_chunk_chars=750)
                candidate_ids = [e.chunk.chunk_id for e in web_evidence]
                yield {
                    "type": "stage",
                    "stage": "verifying_web",
                    "message": f"Verifying {len(web_evidence)} open-web sources...",
                }
                web_ver = self.verifier.verify(decomposed, web_evidence, tier="web")
                last_verification = web_ver
                if web_ver.decision != "ABSTAIN":
                    evidence = web_evidence
                    verification = web_ver
                    source_tier = "web_fallback"
                else:
                    web_urls = {}

        if verification is None:
            verification = last_verification or VerificationResult(
                decision="ABSTAIN",
                corpus_covers_question=False,
                checks=[],
                max_retrieval_score=0.0,
            )

        final_decision: PolicyDecision = verification.decision
        if final_decision == "ABSTAIN" and assistant_fallback and not lock_to_pdf:
            final_decision = "ANSWER"
            source_tier = "model_knowledge"
            evidence = []
        elif final_decision == "ABSTAIN":
            source_tier = "abstain"

        source_label = format_source_attribution(
            source_tier, final_decision, [e.chunk.chunk_id for e in evidence], used_web=used_web
        )
        lex_specificity = compute_lexical_specificity(query, getattr(self.retriever, "_idf", None))
        temporal_stale = has_temporal_staleness_cue(query)

        yield {"type": "evidence", "evidence": _serialize_evidence(evidence, web_urls)}
        yield {
            "type": "verification",
            "verification": {
                "decision": final_decision,
                "source_tier": source_tier,
                "source_label": source_label,
                "corpus_covers_question": verification.corpus_covers_question,
                "max_retrieval_score": round(verification.max_retrieval_score, 4),
                "disagreement_entropy": verification.disagreement_entropy,
                "lexical_specificity": lex_specificity,
                "temporal_stale": temporal_stale,
                "checks": [asdict(c) for c in verification.checks],
                "used_web_fallback": used_web,
            },
        }

        context = format_evidence_block(evidence)
        yield {
            "type": "stage",
            "stage": "generating",
            "message": f"Synthesizing response via [{source_label}]...",
        }

        length_plan_dict: Optional[Dict[str, Any]] = None
        if final_decision == "ABSTAIN":
            source_tier = "abstain"
            if web_report is not None and web_report.rejection_reason:
                answer = (
                    f"ABSTAIN: The answer could not be verified. {web_report.rejection_reason} "
                    "I will not guess or invent facts without authoritative supporting evidence."
                )
            elif allow_web and is_domain_registration_query(query):
                answer = (
                    "ABSTAIN: The answer could not be verified because authoritative domain-registration "
                    "lookup (RDAP) returned no verified record for that domain."
                )
            elif web_report is not None:
                answer = (
                    "ABSTAIN: The answer could not be verified because live web search returned only weak, "
                    "irrelevant, or unverified sources, and local documents lacked coverage."
                )
            else:
                answer = (
                    "ABSTAIN: Neither uploaded documents nor the local knowledge corpus provided sufficient "
                    "verified evidence to answer this query without guessing."
                )
            reasoning = ""
            yield {"type": "token", "text": answer}
        else:
            if final_decision == "REFUTE_PREMISE":
                contradictions = "\n".join(
                    f"- Contradicted premise: {c.presupposition} ({c.reason}; {', '.join(c.evidence_ids)})"
                    for c in verification.checks
                    if c.status == "CONTRADICTED"
                )
                sys_prompt = REFUTE_PREMISE_PROMPT
                usr_prompt = (
                    f"Question: {query}\n\n"
                    f"Verification Findings:\n{contradictions}\n\n"
                    f"Retrieved Evidence:\n{context}"
                )
            elif source_tier == "model_knowledge":
                sys_prompt = UNIVERSAL_ASSISTANT_PROMPT
                usr_prompt = f"User Question: {query}"
            elif source_tier == "web_fallback":
                sys_prompt = WEB_SYNTHESIS_PROMPT
                usr_prompt = f"Question: {query}\n\nLive Web Sources:\n{context}"
            else:
                sys_prompt = GROUNDED_ANSWER_PROMPT
                usr_prompt = f"Question: {query}\n\nRetrieved Evidence:\n{context}"

            requested_words = parse_requested_word_count(query)
            length_plan: LengthBudgetPlan = plan_requested_length(
                requested_words=requested_words,
                base_max_tokens=self.config.max_tokens,
                max_output_tokens_limit=self.config.max_output_tokens_limit,
                strict_token_cap=self.config.strict_token_cap,
                base_num_ctx=self.config.num_ctx,
                max_num_ctx_limit=self.config.max_num_ctx_limit,
                prompt_chars=len(sys_prompt) + len(usr_prompt),
                broad_summary=broad_summary,
            )
            length_plan_dict = asdict(length_plan)

            if requested_words is not None and not length_plan.feasible:
                answer = (
                    f"Length Limit Notice: The model configuration cannot produce the requested "
                    f"{requested_words}-word answer because it {length_plan.inability_reason}. "
                    f"Increase the output-token/context budget or request a shorter summary."
                )
                reasoning = ""
                yield {"type": "token", "text": answer}
            else:
                if requested_words is not None:
                    usr_prompt += (
                        f"\n\nLength Target: Write approximately {requested_words} words in depth while staying "
                        "strictly truthful and without inventing unsupported facts."
                    )
                parts: List[str] = []
                yield from _collect_clean_stream(
                    self.llm,
                    sys_prompt,
                    usr_prompt,
                    parts,
                    max_tokens=length_plan.target_max_tokens,
                    num_ctx=length_plan.target_num_ctx if requested_words is not None else None,
                )
                raw_answer = "".join(parts).strip()
                answer, reasoning = split_reasoning_and_final_answer(raw_answer)
                if requested_words is not None:
                    actual_words = len(re.findall(r"\b\w+\b", answer))
                    if actual_words < int(requested_words * 0.70):
                        note = (
                            f"\n\n[Length Note: Requested {requested_words} words, but output reached "
                            f"{actual_words} words due to model generation limits or insufficient verified detail without padding.]"
                        )
                        answer = f"{answer}{note}".strip()
                        yield {"type": "token", "text": note}

        if source_tier == "model_knowledge" and not answer.startswith("[Source:"):
            banner = "[Source: Model Memory Fallback — Unverified Against Corpus/Web]\n\n"
            answer = banner + answer

        answer, fmt_report_obj = run_answer_format_plugins(
            answer,
            decision=final_decision,
            enable_external_languagetool=bool(format_check_external or self.config.enable_languagetool_plugin),
        )
        fmt_dict = fmt_report_obj.to_dict()

        audit = (
            audit_answer_claims(answer, evidence)
            if (self.config.enable_claim_audit and source_tier != "model_knowledge")
            else None
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        result = RAGResult(
            system_name="COVTRIS-RAG",
            query=query,
            decision=final_decision,
            answer=answer,
            evidence_ids=[e.chunk.chunk_id for e in evidence],
            decomposed=decomposed,
            verification=verification,
            latency_ms=elapsed,
            source_tier=source_tier,
            used_web_fallback=used_web,
            web_urls=web_urls,
            web_report=web_report,
            claim_audit=audit,
            candidate_ids=candidate_ids,
            reasoning_trace=reasoning,
            max_retrieval_score=(
                verification.max_retrieval_score
                if verification is not None
                else max((e.score for e in evidence), default=0.0)
            ),
            max_dense_score=(
                verification.max_dense_score
                if verification is not None
                else max((e.dense_score for e in evidence), default=0.0)
            ),
            max_lexical_overlap=(
                verification.max_lexical_overlap
                if verification is not None
                else max((e.lexical_overlap for e in evidence), default=0.0)
            ),
            source_label=source_label,
            length_plan=length_plan_dict,
            format_report=fmt_dict,
        )
        yield {"type": "final_answer", "system": "COVTRIS-RAG", "answer": answer, "reasoning": reasoning, "source_label": source_label}
        yield {"type": "format_report", "report": fmt_dict}
        if audit is not None:
            yield {"type": "audit", "audit": asdict(audit)}
        yield {
            "type": "done",
            "system": "COVTRIS-RAG",
            "decision": result.decision,
            "source_tier": source_tier,
            "source_label": source_label,
            "latency_ms": round(elapsed, 1),
            "used_web_fallback": used_web,
            "result": result,
        }

    def run(
        self,
        query: str,
        use_web_fallback: Optional[bool] = None,
        enrich_pdf_with_web: bool = False,
        assistant_fallback: bool = False,
        session_id: str = "default",
        format_check_external: bool = False,
    ) -> RAGResult:
        final_result: Optional[RAGResult] = None
        for event in self.run_stream(
            query,
            use_web_fallback=use_web_fallback,
            enrich_pdf_with_web=enrich_pdf_with_web,
            assistant_fallback=assistant_fallback,
            session_id=session_id,
            format_check_external=format_check_external,
        ):
            if event["type"] == "done":
                final_result = event["result"]
        assert final_result is not None
        return final_result


# Backwards-compatible alias for earlier callers/tests
PRISMLegalRAG = COVTRISRAG
