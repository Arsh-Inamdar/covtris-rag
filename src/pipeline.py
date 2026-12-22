"""Stage 4: Traditional RAG, Baseline Hybrid RAG, Confidence-Threshold RAG, FVA-RAG, and COVTRIS-RAG."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterator, List, Literal, Optional

from src.runtime_context import (date_answer, date_context, correction_request, is_live_request,
                                 relevant_live_source, local_now, current_role_answer, ROLE_ANSWER_QUERY)
from src.live_charts import is_broad_game_trend, steam_game_chart
from src.claim_auditor import ClaimAuditSummary, audit_answer_claims
from src.config import LegalRAGConfig
from src.conversation_context import (
    answer_exact_history_query,
    format_conversation_history,
    format_user_turn_history,
    is_answer_repair_query,
    is_contextual_followup,
    is_conversation_history_query,
    is_multi_part_query,
    is_social_message,
    resolve_request_with_history,
)
from src.decomposer import DecomposedQuery, PresuppositionDecomposer, fallback_keywords
from src.format_plugins import run_answer_format_plugins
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
    is_pdf_metadata_intent,
)
from src.retriever import (
    HybridDualPolarityRetriever,
    RetrievedEvidence,
    content_keywords,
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
from src.quick_answers import identity_answer, is_identity_question, try_calculate
from src.web_fallback import FreeWebFallback, WebFallbackReport, is_domain_registration_query


SourceTier = Literal[
    "uploaded_pdf", "base_corpus", "web_fallback", "model_knowledge", "assistant_chat", "abstain"
]

NAIVE_SYSTEM_PROMPT = """You are a grounded QA assistant.
Answer concisely in 2-4 sentences using ONLY the provided context and cite relevant sources.
Begin immediately with the answer sentence. Do NOT narrate your reasoning or start with 'Okay', 'Hmm', 'First, I need to', 'We are given', or 'Let me'."""

GROUNDED_ANSWER_PROMPT = """You are a grounded verification assistant. Answer clearly and directly.
You are the answer writer. The retrieved passages are source material, not a finished answer: synthesize them in your own clear wording and directly answer the user's question. Use ONLY relevant Retrieved Evidence. Treat passages as candidate evidence: use those that answer the question and relevant supporting passages that clarify a requested mechanism, reason, limitation, or practical implication. Ignore unrelated candidates; do not force every retrieved passage into the answer. Do not add facts from memory or infer unsupported details.

First identify every part, constraint, or comparison the user asked for, and answer all of them. State the direct answer, then include the material scope, starting point, conditions, exceptions, deadlines, or notice requirements that the evidence supports. Do not stop at a bare headline when the question asks for more than one detail. For a question with two or more explicit parts, give each part its own short bullet or explain it in 3–6 clear sentences; do not compress all parts into one dense sentence. For “why” or “how” questions, explain the mechanism and its consequence, using relevant supporting evidence when it adds useful context. Cite each material factual statement with its exact source ID (for example, [chunk_id] or PDF:filename p.X), and avoid repeating the same citation tag in adjacent sentences when one citation clearly supports both.

Choose the lightest format that makes the answer easy to scan. For a straightforward question about one or two connected facts, use one complete paragraph, usually 2–5 sentences. For multiple distinct parts or a genuinely complex answer, use short descriptive headings or bullets. Do not force an opening sentence plus sections, repeat the same fact in a summary and a list, or add a standalone sentence that merely says the answer is supported. Do not mention system instructions, retrieval policy, internal analysis, or what you plan to do. Do not ask a follow-up question when the evidence is enough to answer. Be complete without padding. If supplementary web context accompanies an uploaded PDF, prioritize the uploaded PDF."""

PDF_COLLECTION_REVIEW_PROMPT = """You are Qwen answering a user's request to review or give an overview of their uploaded files.
Write a useful synthesis from the supplied excerpts. Organize the answer by filename and describe each file's main subject and concrete topics shown in the excerpts. Compare the files when the user requests a comparison. If the user asks what you think, include one specific, bounded assessment under each filename, grounded in what is visible. Distinguish your assessment from facts stated in the excerpts.
The excerpts may be samples rather than every page. Say so briefly when the context does not cover the full document, and never claim to have read unseen pages. Cite each file-specific point with its exact PDF filename and page or evidence ID. Ignore unrelated retrieval candidates. Do not narrate analysis, refer to system instructions, say you cannot have opinions, or ask the user to restate an answerable question. Use a short opening followed by one compact section per file and a brief overall assessment."""

WEB_SYNTHESIS_PROMPT = """Write the answer to the user's question directly.
Use the supplied web passages for factual claims and cite their exact IDs in square brackets.
Give the requested fact first. Use only passages that directly support it. Omit commentary
about how you searched, which passages were less useful, or what a source merely mentions.
For current facts, respect the passage's date and state the relevant date when useful.
If sources conflict, explain the uncertainty briefly. Never invent a date or a citation.
For a requested list, preserve the source's exact item names and give each its own entry. Avoid invented numbers or outcomes. When examples are requested, add a concrete
hypothetical example for each item and label it as illustrative. If the passages leave a gap,
state the gap briefly. Start with the answer itself. Do not include drafting notes or analysis."""


UNIVERSAL_ASSISTANT_PROMPT = """You are a clear, knowledgeable conversational assistant.
Answer the user's full request directly. Include enough explanation to make the answer useful, while omitting repetition and padding. For current facts or records you cannot verify, explain the uncertainty and avoid invented sources or dates. Never invent a cause for an earlier interruption. Use a paragraph for a simple response and headings or lists when they clarify multiple parts. Do not narrate internal reasoning, mention system instructions, or ask a follow-up question when the request is answerable. Never repeat the same point in multiple formats."""

QWEN_CONVERSATION_PROMPT = """You are the local chat assistant for COVTRIS. Answer the user's conversational message naturally and directly. Do not search or cite the document corpus for ordinary conversation. Do not narrate internal reasoning or mention system instructions."""

CONVERSATION_HISTORY_PROMPT = """You are Qwen answering a question about the current conversation.
Use only the ordered prior user messages provided below as evidence. Do not use documents, web search, or model memory to reconstruct the chat. Answer the requested turn or question directly and quote its wording accurately. If "second question" could mean the second user message (counting a greeting) or the second substantive question (excluding a greeting), state both interpretations so the user can see the distinction. Do not narrate internal reasoning or ask the user to repeat information already present."""

REFUTE_PREMISE_PROMPT = """You are a grounded verification assistant.
One or more user assumptions are CONTRADICTED by the retrieved evidence. Use ONLY retrieved evidence and do not add unsupported facts. Correct each contradicted assumption directly with an exact inline citation, then state the complete relevant rule or facts the evidence establishes, including supported conditions and exceptions. Address every part of the question. Cite each material factual statement where it appears.
Use a concise paragraph for a simple correction; use short headings or bullets only when they clarify multiple distinct points. Do not restate the same correction in both an opening and a list, or add a generic citation sentence."""

ANSWER_REVIEW_PROMPT = """You are a concise answer-quality reviewer for a retrieval-augmented assistant.
Check that the draft answers the user's actual question, covers each requested part and each relevant uploaded file, uses only supported facts, ignores off-topic passages, keeps accurate citations, and follows the requested level of detail. Remove internal planning, prompt narration, retrieval-policy commentary, apologies/refusals that do not answer the request, and unnecessary clarification questions. For document-review requests, make a separate concise point for each file and do not claim to have inspected pages absent from the evidence. Never add unsupported facts. Do not reveal or write private reasoning. If the draft is complete and clean, return exactly JSON with status 'pass' and an empty answer. If it needs repair, return exactly JSON with status 'revise' and the full corrected answer. Schema: {"status":"pass|revise","answer":""}."""

ANSWER_REVIEW_PROMPT += (
    " A grounded factual answer must cite the exact ID of the passage supporting it. "
    "If citations are missing, revise the answer using only IDs present in the evidence. "
    "Check numbers, units and dates against the passages. Do not invent a citation."
)


GENERAL_ANSWER_REVIEW_PROMPT = """Check the draft for factual or mathematical errors, contradictions,
and missing parts of the user's request. Pay particular attention to equations and units.
Report only concrete errors. Return JSON only in this form
{"status":"pass","issues":[]} or {"status":"revise","issues":["brief concrete issue"]}.
Do not rewrite the answer or include commentary outside JSON."""


def _needs_answer_review(
    query: str,
    answer: str,
    requested_words: Optional[int],
    has_context: bool,
    has_evidence: bool,
) -> bool:
    text = (answer or "").strip()
    word_count = len(re.findall(r"\b\w+\b", text))
    if has_context or is_multi_part_query(query) or is_broad_summary_query(query):
        return True
    if requested_words is not None and word_count < int(requested_words * 0.90):
        return True
    if has_evidence and word_count >= 4 and not re.search(r"\[[^\]]+\]|PDF:[^\n]+p\.\s*\d+", text):
        return True
    if text.count("**") % 2 or re.search(r"(?:\*\*|__|[,;:]|\b(?:and|or|because|which|to))\s*$", text, re.I):
        return True
    return False


EXPLICIT_WEB_QUERY_RE = re.compile(
    r"\b(?:search\s+(?:(?:(?:on\s+)?(?:the\s+)?)web|online|the\s+internet)|internet\s+search|"
    r"web\s+search|browse(?:\s+the\s+web)?|"
    r"look\s+(?:this|it|that)?\s*up\s+online|find\s+online|on\s+the\s+internet|"
    r"from\s+(?:the\s+)?web|online\s+sources)\b",
    re.IGNORECASE,
)


def _is_explicit_web_query(query: str) -> bool:
    return bool(EXPLICIT_WEB_QUERY_RE.search(query or ""))



def _web_search_query(query: str, fallback: str) -> str:
    if is_live_request(query):
        from src.runtime_context import local_now
        text = query.strip().strip(" ?.,")
        return text if re.search(r"\b20\d{2}\b", text) else f"{text} {local_now():%B %Y}"
    text = re.sub(
        r"^.*?\b(?:search\s+(?:(?:on\s+)?(?:the\s+)?)web|search\s+online|"
        r"search\s+the\s+internet|browse\s+the\s+web)\s*(?:for|about)?\s*",
        "", query, count=1, flags=re.I,
    )
    text = re.sub(r"\s+and\s+(?:explain|give|provide|include|write)\s+(?:them|each|examples|an example)\b.*$",
                  "", text, flags=re.I).strip(" ?.,")
    return text if text != query and len(text) >= 4 else fallback


def _verified_refutation_fallback(question: str, verification, evidence: List[RetrievedEvidence]) -> str:
    """Compose a short cited correction when the model cannot express a verified contradiction."""
    checks = [check for check in (verification.checks if verification else [])
              if check.status == "CONTRADICTED" and check.evidence_ids]
    if not checks:
        return ""
    check = checks[0]
    source_ids = ", ".join(f"[{source_id}]" for source_id in check.evidence_ids)
    reason = (check.reason or "The stated premise conflicts with the passage.").strip().rstrip(".!? ")
    answer = f"{reason} {source_ids}."
    if re.search(r"\b(?:fine|penalt(?:y|ies)|amount)\b", question, re.I):
        answer += " I can't verify the requested fine amount from the available evidence."
    return answer


def _looks_like_no_coverage_answer(answer: str) -> bool:
    """Catch model refusals that leak into an answer after a false-positive coverage check."""
    text = (answer or "").strip().lower()
    if text.startswith("i couldn't produce a reliable, direct answer"):
        return True
    first_sentence = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
    if re.search(
        r"\b(?:retrieved (?:evidence|sources|passages)|provided (?:evidence|sources|context)) "
        r"(?:does not|do not|doesn't|don't) (?:contain|provide|include|specify) "
        r"(?:any |the |enough )?(?:information|details|evidence|times|dates)\b",
        first_sentence,
    ):
        return True
    return any(
        phrase in text
        for phrase in (
            "zero applicable material",
            "no applicable material",
            "no relevant evidence",
            "no relevant information in the retrieved",
            "cannot answer from the retrieved evidence",
            "cannot answer using the provided evidence",
            "does not contain information about your question",
        )
    )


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
    if source_tier == "assistant_chat":
        return "CONVERSATIONAL RESPONSE (No retrieval needed)"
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


def _direct_web_events(system, query, answer, evidence, urls, label, started):
    elapsed = round((time.perf_counter() - started) * 1000.0, 1)
    result = RAGResult(
        system_name=system, query=query, decision="ANSWER", answer=answer,
        evidence_ids=[e.chunk.chunk_id for e in evidence], decomposed=None,
        verification=None, latency_ms=elapsed, source_tier="web_fallback",
        used_web_fallback=True, web_urls=urls, source_label=label,
    )
    yield {"type": "evidence", "evidence": _serialize_evidence(evidence, urls),
           "source_tier": "web_fallback", "source_label": label}
    yield {"type": "verification", "verification": {
        "decision": "ANSWER", "source_tier": "web_fallback", "source_label": label,
        "used_web_fallback": True, "note": "Answer taken from dated source data."}}
    yield {"type": "token", "text": answer}
    yield {"type": "final_answer", "answer": answer, "source_label": label, "reasoning": ""}
    yield {"type": "done", "system": system, "decision": "ANSWER",
           "source_tier": "web_fallback", "source_label": label, "latency_ms": elapsed,
           "used_web_fallback": True, "result": result}


def _collect_clean_stream(
    llm: LLMBackend,
    system_prompt: str,
    user_prompt: str,
    raw_chunks_out: List[str],
    max_tokens: Optional[int] = None,
    num_ctx: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield sanitized answer tokens and retain the same clean text for the final response."""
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
    captured_raw: List[str] = []
    for clean_tok in stream_clean_answer_tokens(raw_iter, captured_raw):
        raw_chunks_out.append(clean_tok)
        yield {"type": "token", "text": clean_tok}


_DRAFT_COMMENTARY_RE = re.compile(
    r"\b(?:next,\s*\[[^\]]+\]|but this seems more about|"
    r"doesn['’]t directly answer|from the evidence,? I can see|"
    r"important:\s*must cite|the other passages provide context|"
    r"start with direct answer|then what each retrieves|finally explain .*? role|"
    r"none of these passages|the safest approach is|important constraints|"
    r"so (?:my|the) final answer will|need to (?:phrase|emphasize|clarify|stress)|"
    r"they want (?:examples|an? |the )|no fluff|better double.check|"
    r"check if all parts are covered|user (?:said|emphasized)|"
    r"(?:so )?(?:the )?final answer structure|let me draft|clarify time issue|the answer (?:must|should|needs to)|"
    r"we are given|we have retrieved|the user (?:states|asks)|the user['’]s (?:assumption|premise)|"
    r"no markdown per instructions|make sure each explanation|no invented sources|"
    r"I (?:need|have) to (?:analy[sz]e|identify|assess|extract|check|write|consider|ensure|summari[sz]e)|"
    r"I (?:should|will|must) (?:analy[sz]e|identify|assess|extract|check|write|ensure)|"
    r"let me (?:analy[sz]e|think|check|break down)|"
    r"from these sources,? I can (?:identify|see)|I need to provide|"
    r"I['’]ll (?:craft|write|provide|answer)|for (?:a |the )?complete answer,? I should)\b",
    re.IGNORECASE,
)
_ANSWER_HEADING_RE = re.compile(r"(?m)^\s*(?:\*\*[^*\n]+\*\*|#{1,4}\s+\S[^\n]*)")
_INCOMPLETE_ANSWER_RE = re.compile(
    r"\b(?:the rest|remainder|remaining (?:text|answer))\s+(?:is|was|has been)\s+"
    r"(?:cut off|truncated|omitted)\b|\b(?:and|but|because|with|from|for|on|to)\s*$|\b\d+,\d{1,2}:(?=\s|$)|"
    r"\b\d+:\d+,\d{1,2}(?!\d)",
    re.IGNORECASE,
)


_TOPIC_INSTRUCTION_WORDS = set(
    "define explain describe definition example examples detail detailed three four five "
    "each first second third law laws question answer please compare difference differences "
    "tell give show meaning why how what does work works".split()
)


def _topic_terms(text: str) -> set[str]:
    return {
        word[:-1] if word.endswith("s") and len(word) > 4 else word
        for word in content_keywords(text) - _TOPIC_INSTRUCTION_WORDS
    }


def _has_topic_support(question: str, item: RetrievedEvidence) -> bool:
    """Reject weak matches that share only generic question wording."""
    terms = _topic_terms(question)
    if not terms:
        return True
    overlap = terms & _topic_terms(item.chunk.text)
    return bool(overlap) or item.dense_score >= 0.78


def _answer_needs_completion(question: str, answer: str) -> bool:
    text = (answer or "").strip()
    if not text or re.search(r"(?:\.\.\.|\u2026)\s*$", text):
        return True
    if re.search(r"\b(?:and|with|of|the|because|such as|but|on|for|to)\s*$", text, re.I):
        return True
    if len(text) > 160 and not re.search(r"""(?:[.!?]["'’”)]*|\[[^\]\n]+\])\s*$""", text):
        return True
    if re.search(r"\bexamples?\b", question, re.I) and not re.search(
        r"\b(?:examples?|for instance|for example|illustrat(?:ion|ive))\b|e\.g\.", text, re.I
    ):
        return True
    if re.search(r"\b(?:all three|three laws|three principles|three types)\b", question, re.I):
        numbered = re.findall(r"(?im)^\s*(?:\*\*)?(?:[1-3][.)](?=\s)|(?:first|second|third)\s+(?:law|principle|type)\b)", text)
        if numbered and len(numbered) < 3:
            return True
    return False


_REVIEW_META_RE = re.compile(
    r"^\s*(?:the (?:draft|previous|original) answer|here(?: is|['’]s) (?:the |a )?"
    r"(?:revised|corrected|improved) answer|(?:corrections|review notes|additional notes)\s*:)",
    re.I,
)


def _repair_common_formula_errors(question: str, answer: str) -> str:
    """Correct a recurring acceleration/velocity notation mix-up in Newton-law answers."""
    if not re.search(r"\b(?:Newton|newtonian)\b", question, re.I):
        return answer
    if not re.search(r"\b(?:force|acceleration|motion|second law)\b", question + " " + answer, re.I):
        return answer
    return re.sub(
        r"(?:Δ\s*v|\\Delta\s*v|delta\s*v)\s*=\s*(?:F(?:_\{?net\}?)?|\\vec\{F\}(?:_\{?net\}?)?)\s*/\s*m\b",
        "a = F_net / m",
        answer,
    )



def _cite_web_list_items(answer: str, evidence: list[RetrievedEvidence]) -> str:
    """Attach a source ID to list labels only when the exact label appears in a passage."""
    lines = []
    for line in answer.splitlines():
        match = re.match(r"^(\s*(?:\d+[.)]|[-*•])\s+)(.+)$", line)
        if match and not re.search(r"\[web_[^\]]+\]", line):
            label = re.split(r"\s+[-–—]\s+|:\s+", match.group(2), maxsplit=1)[0].strip(" *")
            if 3 <= len(label) <= 80:
                found = next((item for item in evidence if re.search(
                    r"(?<!\w)" + re.escape(label) + r"(?!\w)", item.chunk.text, re.I)), None)
                if found:
                    rest = match.group(2)
                    at = rest.lower().find(label.lower())
                    if at >= 0:
                        end = at + len(label)
                        if rest[end:end+2] == "**":
                            end += 2
                        line = match.group(1) + rest[:end] + f" [{found.chunk.chunk_id}]" + rest[end:]
        lines.append(line)
    return "\n".join(lines)


def _link_web_citations(answer: str, evidence: list[RetrievedEvidence], urls: dict[str, str]) -> str:
    """Turn known web source IDs into usable links in the final answer."""
    for item in evidence:
        source_id = item.chunk.chunk_id
        url = urls.get(source_id, "")
        if not url.startswith(("https://", "http://")):
            continue
        title = item.chunk.title.replace("[", "").replace("]", "")[:70].strip() or source_id
        answer = re.sub(r"\[" + re.escape(source_id) + r"\](?!\s*\()",
                        lambda _: f"[{title}]({url})", answer)
    return answer


def _trim_live_source_commentary(answer: str) -> str:
    """Remove trailing commentary about the search when a direct answer precedes it."""
    return re.sub(
        r"(?<=[.!?])\s+(?:This (?:information|answer|fact) (?:can be found|comes from|is based)|"
        r"Additionally,\s+\[web_|The (?:most direct|best) source (?:is|indicates))[\s\S]*$",
        "", answer, flags=re.I,
    ).strip()

def _clean_final_candidate(text: str) -> str:
    """Discard a planning preamble when a distinct answer section follows it."""
    text = split_reasoning_and_final_answer(text)[0].strip()
    markers = list(_DRAFT_COMMENTARY_RE.finditer(text))
    if markers:
        heading = _ANSWER_HEADING_RE.search(text, markers[-1].end())
        if heading:
            text = text[heading.start():].strip()
    return text


def _normalize_local_citations(answer: str, evidence: List[RetrievedEvidence]) -> str:
    """Shorten verbose local citation labels only for known retrieved IDs."""
    for item in evidence:
        pattern = r"\[" + re.escape(item.chunk.chunk_id) + r"\s*\|[^\]\n]*\]"
        answer = re.sub(pattern, lambda _: "[" + item.chunk.chunk_id + "]", answer)
    return answer


def _repair_numeric_grouping(answer: str, context: str) -> str:
    """Repair an incomplete thousands group only when the context has one match."""
    def replace_group(match: re.Match) -> str:
        prefix = match.group(0)
        candidates = set(re.findall(r"\b" + re.escape(prefix) + r"\d{1,2}\b", context))
        candidates = {value for value in candidates if len(value.rsplit(",", 1)[-1]) == 3}
        return next(iter(candidates)) if len(candidates) == 1 else prefix

    return re.sub(r"\b\d+:\d+,\d{1,2}\b(?!\d)", replace_group, answer)


def _annotate_missing_local_citations(
    llm: LLMBackend, answer: str, evidence: List[RetrievedEvidence]
) -> str:
    if not callable(getattr(llm, "generate_structured_answer", None)) or not evidence:
        return answer
    ids = {item.chunk.chunk_id for item in evidence}
    if any("[" + id_ + "]" in answer for id_ in ids):
        return answer
    passages = "\n".join(f"[{item.chunk.chunk_id}] {item.chunk.text}" for item in evidence)
    try:
        raw = llm.chat(
            system_prompt=(
                "Select the one passage that directly supports the entire draft answer. "
                "Return JSON with source_id set to its exact ID, or null if no single passage supports it. "
                "Do not infer facts beyond the passages."
            ),
            user_prompt=f"Draft answer:\n{answer}\n\nAvailable passages:\n{passages}",
            json_mode=True, max_tokens=100,
        )
        selected = extract_json_object(raw).get("source_id")
        match = next((item for item in evidence if item.chunk.chunk_id == selected), None)
        if not match or len(content_keywords(answer) & content_keywords(match.chunk.text)) < 2:
            return answer
        base = answer.rstrip()
        if base.endswith((".", "!", "?")):
            return base[:-1] + f" [{selected}]" + base[-1]
        return base + f" [{selected}]"
    except Exception:
        return answer


def _buffer_answer(
    llm: LLMBackend,
    system_prompt: str,
    user_prompt: str,
    max_tokens: Optional[int],
    num_ctx: Optional[int],
) -> str:
    """Keep drafts private until answer checks have finished."""
    if system_prompt.startswith((UNIVERSAL_ASSISTANT_PROMPT, WEB_SYNTHESIS_PROMPT, QWEN_CONVERSATION_PROMPT)):
        system_prompt = system_prompt + "\n\n" + date_context()
    structured = getattr(llm, "generate_structured_answer", None)
    if callable(structured):
        raw = structured(system_prompt, user_prompt, max_tokens=max_tokens, num_ctx=num_ctx)
        if raw:
            candidate = _repair_numeric_grouping(_clean_final_candidate(raw), user_prompt)
            if not _DRAFT_COMMENTARY_RE.search(candidate) and not _INCOMPLETE_ANSWER_RE.search(candidate):
                return candidate
            repaired = structured(
                "Answer the user's question directly using the supplied material where relevant. "
                "Give the answer itself, with concise citations when sources are supplied. "
                "Return a complete answer without truncation. Preserve numbers and units exactly. "
                "Omit discussion of how sources were selected or how the answer was written.",
                user_prompt,
                max_tokens=max_tokens,
                num_ctx=num_ctx,
            )
            candidate = _repair_numeric_grouping(_clean_final_candidate(repaired), user_prompt)
            if candidate and not _DRAFT_COMMENTARY_RE.search(candidate) and not _INCOMPLETE_ANSWER_RE.search(candidate):
                return candidate
            return "I couldn't produce a reliable, direct answer to this question. Please try rephrasing it."
    parts: List[str] = []
    for _ in _collect_clean_stream(llm, system_prompt, user_prompt, parts, max_tokens, num_ctx):
        pass
    candidate = _clean_final_candidate("".join(parts))
    if not candidate or _DRAFT_COMMENTARY_RE.search(candidate) or _INCOMPLETE_ANSWER_RE.search(candidate):
        return "I couldn't produce a reliable, direct answer to this question. Please try rephrasing it."
    return candidate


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


class BM25RAGBaseline:
    """Single-pass sparse-only RAG baseline using the local Okapi BM25 ranker."""

    def __init__(
        self,
        retriever: HybridDualPolarityRetriever,
        llm: LLMBackend,
        top_k: int = 4,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k

    def run(self, query: str) -> RAGResult:
        t0 = time.perf_counter()
        evidence = pack_evidence_to_budget(
            self.retriever.retrieve_bm25_only(query, top_k=self.top_k),
            max_total_chars=3800,
        )
        raw_answer = self.llm.chat(
            system_prompt=NAIVE_SYSTEM_PROMPT,
            user_prompt=f"Question: {query}\n\nContext:\n{format_evidence_block(evidence)}",
        )
        answer, reasoning = split_reasoning_and_final_answer(raw_answer)
        return RAGResult(
            system_name="BM25RAG",
            query=query,
            decision="ANSWER",
            answer=answer,
            evidence_ids=[item.chunk.chunk_id for item in evidence],
            decomposed=None,
            verification=None,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            source_tier="base_corpus",
            claim_audit=audit_answer_claims(answer, evidence),
            candidate_ids=[item.chunk.chunk_id for item in evidence],
            reasoning_trace=reasoning,
            max_retrieval_score=max((item.score for item in evidence), default=0.0),
            max_lexical_overlap=max((item.lexical_overlap for item in evidence), default=0.0),
        )


class LLMOnlyBaseline:
    """Generation-only comparator with no retrieved context or citations."""

    def __init__(self, llm: LLMBackend) -> None:
        self.llm = llm

    def run(self, query: str) -> RAGResult:
        t0 = time.perf_counter()
        raw_answer = self.llm.chat(
            system_prompt=UNIVERSAL_ASSISTANT_PROMPT,
            user_prompt=f"User Question: {query}",
        )
        answer, reasoning = split_reasoning_and_final_answer(raw_answer)
        return RAGResult(
            system_name="LLMOnly",
            query=query,
            decision="ANSWER",
            answer=answer,
            evidence_ids=[],
            decomposed=None,
            verification=None,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            source_tier="model_knowledge",
            claim_audit=audit_answer_claims(answer, []),
            reasoning_trace=reasoning,
        )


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
                    "Presuppositions:\n" + "\n".join(f"- {p}" for p in decomposed.presuppositions)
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
        enable_decomposition: bool = True,
        enable_coverage: bool = True,
        system_name: str = "COVTRIS-RAG",
    ) -> None:
        self.config = config or LegalRAGConfig()
        self.retriever = retriever
        self.llm = llm
        self.pdf_store = pdf_store
        self.enable_falsify = enable_falsify
        self.enable_decomposition = enable_decomposition
        self.enable_coverage = enable_coverage
        self.system_name = system_name
        self.use_default_web_sources = web_fallback is None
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

    def _source_label(
        self,
        source_tier: SourceTier,
        decision: PolicyDecision,
        evidence_ids: Optional[List[str]] = None,
        used_web: bool = False,
    ) -> str:
        label = format_source_attribution(source_tier, decision, evidence_ids, used_web=used_web)
        generator = str(getattr(self.llm, "chat_model", "")).strip()
        return f"{label} · Generated by {generator}" if generator else label

    def run_stream(
        self,
        query: str,
        use_web_fallback: Optional[bool] = None,
        enrich_pdf_with_web: bool = False,
        assistant_fallback: bool = False,
        session_id: str = "default",
        format_check_external: bool = False,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> Iterator[Dict[str, Any]]:
        t0 = time.perf_counter()
        corrected = correction_request(query, conversation_history or [])
        if corrected:
            query = corrected
        local_date_answer = date_answer(query)
        if local_date_answer:
            yield {"type": "token", "text": local_date_answer}
            yield {"type": "final_answer", "answer": local_date_answer, "source_label": "Local clock", "reasoning": ""}
            yield {"type": "done", "decision": "ANSWER", "source_tier": "assistant_chat",
                   "source_label": "Local clock", "latency_ms": 0, "used_web_fallback": False}
            return
        live_required = is_live_request(query) and not is_explicit_uploaded_doc_reference(query)
        allow_web = self.config.enable_web_fallback if use_web_fallback is None else use_web_fallback

        # Structured chart data can answer a broad live ranking request directly.
        # If the chart is unavailable, continue through the normal web search.
        if self.use_default_web_sources and allow_web and live_required and is_broad_game_trend(query, local_now()):
            yield {"type": "stage", "stage": "web_fallback", "message": "Checking the current Steam chart."}
            count = re.search(r"\btop\s+(\d+)\b", query, re.I)
            chart = steam_game_chart(
                prefer_rising=bool(re.search(r"\b(?:trending|trends?|rising)\b", query, re.I)),
                limit=int(count.group(1)) if count else 5,
            )
            if chart:
                answer, evidence, urls = chart
                yield from _direct_web_events(self.system_name, query, answer, evidence, urls,
                                              "Steam chart · live web", t0)
                return

        history_intent = is_conversation_history_query(query)
        identity_intent = is_identity_question(query)
        calculation = try_calculate(query)
        web_disabled = _is_explicit_web_query(query) and not allow_web
        if is_social_message(query) or history_intent or identity_intent or calculation is not None or web_disabled:
            if history_intent:
                user_prompt = (
                    f"Current request: {query}\n\n"
                    "Prior user messages, in chronological order (each numbered turn is exactly one user message):\n"
                    f"{format_user_turn_history(conversation_history, query=query)}"
                )
                system_prompt = CONVERSATION_HISTORY_PROMPT
                stage_message = "Qwen is answering from this chat's prior user messages; no document or web search."
            elif identity_intent or calculation is not None:
                user_prompt = query
                system_prompt = QWEN_CONVERSATION_PROMPT
                stage_message = "Preparing a direct response; no document or web search."
            else:
                user_prompt = query
                system_prompt = QWEN_CONVERSATION_PROMPT
                stage_message = "Qwen is replying conversationally; no document or web search."

            yield {"type": "stage", "stage": "responding", "message": stage_message}
            exact_answer = answer_exact_history_query(query, conversation_history) if history_intent else None
            direct_answer = (
                "Web search is disabled. Enable Live Web in Settings to search online." if web_disabled else
                identity_answer(getattr(self.llm, "chat_model", self.config.chat_model))
                if identity_intent else calculation
            )
            answer = direct_answer if direct_answer is not None else exact_answer if exact_answer is not None else _buffer_answer(
                self.llm, system_prompt, user_prompt,
                max_tokens=420 if history_intent else 160,
                num_ctx=min(self.config.num_ctx, 2048),
            )
            answer, fmt_report_obj = run_answer_format_plugins(
                answer,
                decision="ANSWER",
                enable_external_languagetool=False,
            )
            fmt_dict = fmt_report_obj.to_dict()
            elapsed = (time.perf_counter() - t0) * 1000.0
            source_label = (
                "Web search disabled" if web_disabled else
                "COVTRIS workspace identity" if identity_intent else
                "Local calculator" if calculation is not None else
                "Current chat history" if exact_answer is not None else
                self._source_label("assistant_chat", "ANSWER", [])
            )
            if history_intent and exact_answer is None:
                source_label += " · Current chat history"
            result = RAGResult(
                system_name=self.system_name,
                query=query,
                decision="ANSWER",
                answer=answer,
                evidence_ids=[],
                decomposed=None,
                verification=None,
                latency_ms=elapsed,
                source_tier="assistant_chat",
                source_label=source_label,
                format_report=fmt_dict,
            )
            yield {
                "type": "evidence",
                "evidence": [],
                "source_tier": "assistant_chat",
                "conversation_history": history_intent,
                "source_label": source_label,
            }
            yield {
                "type": "verification",
                "verification": {
                    "decision": "CONVERSATION HISTORY" if history_intent else "SKIPPED",
                    "source_tier": "assistant_chat",
                    "direct_reply": not history_intent,
                    "conversation_history": history_intent,
                    "note": (
                        "Matched the requested turn against prior user messages."
                        if exact_answer is not None else
                        "Answer generated using prior user turns only." if history_intent else ""
                    ),
                },
            }
            yield {"type": "token", "text": answer}
            yield {
                "type": "final_answer",
                "system": self.system_name,
                "answer": answer,
                "reasoning": "",
                "source_label": source_label,
            }
            yield {"type": "format_report", "report": fmt_dict}
            yield {
                "type": "done",
                "system": self.system_name,
                "decision": "ANSWER",
                "source_tier": "assistant_chat",
                "source_label": source_label,
                "latency_ms": round(elapsed, 1),
                "used_web_fallback": False,
                "result": result,
            }
            return

        has_pdfs = self.pdf_store is not None and self.pdf_store.has_documents(session_id=session_id)
        doc_ref = is_explicit_uploaded_doc_reference(query)
        broad_summary = is_broad_summary_query(query)
        lock_to_pdf = has_pdfs and (doc_ref or is_pdf_metadata_intent(query))
        temporal_stale = has_temporal_staleness_cue(query) or live_required
        explicit_web_query = _is_explicit_web_query(query)
        prefer_web = allow_web and not lock_to_pdf and (temporal_stale or explicit_web_query)
        missing_requested_pdf = (not has_pdfs) and doc_ref
        contextual_followup = bool(
            conversation_history and is_contextual_followup(query, conversation_history)
        )
        recent_context = (
            format_conversation_history(conversation_history)
            if contextual_followup else ""
        )

        yield {"type": "stage", "stage": "decomposing", "message": "Analyzing query premises & search keywords..."}
        # Simple direct questions use deterministic keywords; complex/follow-up queries
        # retain LLM decomposition so their facets and references are resolved.
        if self.enable_decomposition:
            decomposed = self.decomposer.decompose(
                query,
                allow_fast_path=True,
                conversation_history=conversation_history,
            )
        else:
            plain_keywords = fallback_keywords(query)
            decomposed = DecomposedQuery(
                original_query=query,
                core_question=query.strip(),
                search_keywords=plain_keywords,
                presuppositions=[],
                support_queries=[query.strip()],
                falsify_queries=[],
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
        web_attempted = False
        web_urls: Dict[str, str] = {}
        web_report: Optional[WebFallbackReport] = None

        # Current facts and explicit web requests should use live sources before
        # a static PDF or corpus. Document-locked questions still stay in that PDF.
        if prefer_web:
            clean_q = fallback_keywords(query, max_terms=10)
            search_q = _web_search_query(query, clean_q or decomposed.search_keywords or decomposed.core_question)
            reason = "current information" if temporal_stale else "your request for web sources"
            yield {
                "type": "stage",
                "stage": "web_fallback",
                "message": f"Searching live web first for {reason}: '{search_q}'...",
            }
            web_attempted = True
            try:
                web_raw, web_urls, web_report = self.web_fallback.search_with_report(
                    search_q, relevance_query=search_q
                )
            except TypeError:
                web_raw, web_urls, web_report = self.web_fallback.search_with_report(search_q)
            yield {"type": "web_report", "report": web_report.to_dict()}
            if live_required and ROLE_ANSWER_QUERY.fullmatch(query):
                direct = current_role_answer(query, web_raw, web_urls, local_now())
                if not direct and self.use_default_web_sources:
                    role_match = ROLE_ANSWER_QUERY.fullmatch(query)
                    focused = f"{role_match.group(1)} of {role_match.group(2)} {local_now():%B %Y}"
                    dated, dated_urls = self.web_fallback.search_dated_news(focused)
                    direct = current_role_answer(query, dated, dated_urls, local_now())
                if direct:
                    answer, direct_evidence, direct_urls = direct
                    yield from _direct_web_events(self.system_name, query, answer, direct_evidence,
                                                  direct_urls, "Dated web source", t0)
                    return
                # A current officeholder must be explicitly named by a recent source.
                web_raw = []
            if live_required:
                web_raw = [item for item in web_raw if relevant_live_source(query, item)]
            if web_raw:
                used_web = True
                web_evidence = pack_evidence_to_budget(web_raw, max_total_chars=6000, max_chunk_chars=4000)
                candidate_ids = [e.chunk.chunk_id for e in web_evidence]
                yield {
                    "type": "stage",
                    "stage": "verifying_web",
                    "message": f"Checking {len(web_evidence)} live-web results for direct relevance...",
                }
                web_ver = self.verifier.verify(
                    decomposed,
                    web_evidence,
                    tier="web",
                    enforce_coverage=self.enable_coverage,
                )
                last_verification = web_ver
                if web_ver.decision != "ABSTAIN":
                    evidence = web_evidence
                    verification = web_ver
                    source_tier = "web_fallback"
                else:
                    web_urls = {}

        # TIER 1: Uploaded PDF Vector Store (ALWAYS checked first when documents exist in session)
        if verification is None and has_pdfs and self.pdf_store is not None and not prefer_web and not live_required:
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
                    enforce_coverage=self.enable_coverage,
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

                if (enrich_pdf_with_web or explicit_web_query) and allow_web:
                    search_q = decomposed.search_keywords or decomposed.core_question
                    yield {
                        "type": "stage",
                        "stage": "web_fallback",
                        "message": f"Enriching PDF answer with supplementary web context for '{search_q}'...",
                    }
                    web_ev, web_urls, web_report = self.web_fallback.search_with_report(search_q)
                    yield {"type": "web_report", "report": web_report.to_dict()}
                    if web_ev:
                        web_check = self.verifier.verify(
                            decomposed, web_ev, tier="web", enforce_coverage=self.enable_coverage
                        )
                        if web_check.decision == "ABSTAIN":
                            web_ev, web_urls = [], {}
                    if web_ev:
                        used_web = True
                        # Reserve primary budget for PDF chunks so web snippets never push Page 1 out of num_ctx
                        pdf_reserved = pack_evidence_to_budget(evidence, max_total_chars=3200, max_chunk_chars=650)
                        web_reserved = pack_evidence_to_budget(web_ev, max_total_chars=1100, max_chunk_chars=450)
                        evidence = pdf_reserved + web_reserved

        # TIER 2: Base Local Multi-Domain Corpus (skipped if locked to uploaded PDF)
        if verification is None and not lock_to_pdf and not prefer_web and not live_required:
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
            max_sup = 2 if decomposed.presuppositions else 3
            max_fal = 2 if decomposed.presuppositions else 1
            tier2_balanced = select_balanced_evidence(
                corpus_raw, max_support=max_sup, max_falsify=max_fal, max_total=4
            )
            tier2_budget = 2600 if self.config.num_ctx <= 2048 else 3600
            corpus_evidence = pack_evidence_to_budget(tier2_balanced, max_total_chars=tier2_budget, max_chunk_chars=750)
            candidate_ids = [e.chunk.chunk_id for e in corpus_evidence]
            yield {
                "type": "stage",
                "stage": "verifying",
                "message": "Checking premise constraints against local knowledge corpus...",
            }
            corpus_evidence = [
                item for item in corpus_evidence
                if _has_topic_support(decomposed.core_question, item)
            ]
            corpus_ver = self.verifier.verify(
                decomposed,
                corpus_evidence,
                tier="corpus",
                enforce_coverage=self.enable_coverage,
            )
            last_verification = corpus_ver
            if corpus_ver.decision != "ABSTAIN":
                evidence = corpus_evidence
                verification = corpus_ver
                source_tier = "base_corpus"

        # TIER 3: Free Open-Web Fallback (ONLY if Tier 1 and Tier 2 lack coverage)
        if (verification is None and allow_web and not lock_to_pdf and not web_attempted
                and not (assistant_fallback and not temporal_stale and not explicit_web_query)):
            clean_q = fallback_keywords(query, max_terms=10)
            search_q = _web_search_query(query, clean_q or decomposed.search_keywords or decomposed.core_question)
            yield {
                "type": "stage",
                "stage": "web_fallback",
                "message": f"Tier 3: Searching live open web for '{search_q}'...",
            }
            web_attempted = True
            try:
                web_raw, web_urls, web_report = self.web_fallback.search_with_report(
                    search_q, relevance_query=search_q
                )
            except TypeError:
                web_raw, web_urls, web_report = self.web_fallback.search_with_report(search_q)
            yield {"type": "web_report", "report": web_report.to_dict()}
            if live_required:
                web_raw = [item for item in web_raw if relevant_live_source(query, item)]
            if web_raw:
                used_web = True
                web_evidence = pack_evidence_to_budget(web_raw, max_total_chars=6000, max_chunk_chars=4000)
                candidate_ids = [e.chunk.chunk_id for e in web_evidence]
                yield {
                    "type": "stage",
                    "stage": "verifying_web",
                    "message": f"Verifying {len(web_evidence)} open-web sources...",
                }
                web_ver = self.verifier.verify(
                    decomposed,
                    web_evidence,
                    tier="web",
                    enforce_coverage=self.enable_coverage,
                )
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
        if (
            final_decision == "ABSTAIN"
            and assistant_fallback
            and not live_required
            and not lock_to_pdf
            and (not prefer_web or not explicit_web_query)
        ):
            final_decision = "ANSWER"
            source_tier = "model_knowledge"
            evidence = []
            verification = VerificationResult(
                decision="ANSWER",
                corpus_covers_question=False,
                checks=[],
                max_retrieval_score=verification.max_retrieval_score,
                max_dense_score=verification.max_dense_score,
                max_lexical_overlap=verification.max_lexical_overlap,
            )
        elif final_decision == "ABSTAIN":
            source_tier = "abstain"

        source_label = self._source_label(
            source_tier, final_decision, [e.chunk.chunk_id for e in evidence], used_web=used_web
        )
        lex_specificity = compute_lexical_specificity(query, getattr(self.retriever, "_idf", None))
        temporal_stale = has_temporal_staleness_cue(query)

        yield {
            "type": "evidence",
            "evidence": _serialize_evidence(evidence, web_urls),
            "source_tier": source_tier,
        }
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
                "note": (
                    "No retrieved source passed the coverage check; this answer uses general model knowledge and is not independently verified."
                    if source_tier == "model_knowledge" else ""
                ),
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
            if live_required:
                if allow_web:
                    answer = (
                        "I couldn't verify current information for this question from relevant live sources. "
                        "Try a more specific source or time range. I won't present older model knowledge "
                        "as a current result."
                    )
                else:
                    answer = (
                        "I couldn't verify current information for this question because web search is off. "
                        "Turn on Live Web in Settings or try again with a more specific source or time range. "
                        "I won't present older model knowledge as a current result."
                    )
            elif web_report is not None and web_report.rejection_reason:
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
        else:
            answer_query = resolve_request_with_history(query, conversation_history) or (
                decomposed.core_question if is_answer_repair_query(query) else query
            )
            if final_decision == "REFUTE_PREMISE":
                contradictions = "\n".join(
                    f"- Contradicted premise: {c.presupposition} ({c.reason}; {', '.join(c.evidence_ids)})"
                    for c in verification.checks
                    if c.status == "CONTRADICTED"
                )
                sys_prompt = REFUTE_PREMISE_PROMPT
                usr_prompt = (
                    f"Question: {answer_query}\n\n"
                    f"Verification Findings:\n{contradictions}\n\n"
                    f"Retrieved Evidence:\n{context}"
                )
            elif source_tier == "uploaded_pdf" and broad_summary:
                sys_prompt = PDF_COLLECTION_REVIEW_PROMPT
                usr_prompt = (
                    f"User request: {answer_query}\n\n"
                    f"Uploaded document excerpts and metadata:\n{context}"
                )
            elif source_tier == "model_knowledge":
                model_name = str(getattr(self.llm, "chat_model", self.config.chat_model))
                sys_prompt = (
                    UNIVERSAL_ASSISTANT_PROMPT + "\nYou are COVTRIS, running with model " + model_name +
                    ". Use this information for questions about your identity. Avoid claiming access to tools "
                    "or other models that are not available in this workspace."
                )
                usr_prompt = f"User Question: {answer_query}"
            elif source_tier == "web_fallback":
                sys_prompt = WEB_SYNTHESIS_PROMPT
                usr_prompt = f"Question: {answer_query}\n\nLive Web Sources:\n{context}"
            else:
                sys_prompt = GROUNDED_ANSWER_PROMPT
                usr_prompt = f"Question: {answer_query}\n\nRetrieved Evidence:\n{context}"

            if is_answer_repair_query(query):
                usr_prompt = (
                    "Complete the previous substantive request fully. If the user reports an interruption, "
                    "provide the missing answer without guessing why it happened.\n\n"
                    f"Previous substantive request: {answer_query}\n\n{usr_prompt}"
                )
            elif recent_context:
                usr_prompt = (
                    "Recent conversation (use only to resolve topic and references; previous assistant text is not evidence):\n"
                    f"{recent_context}\n\n{usr_prompt}"
                )

            if source_tier == "uploaded_pdf" and broad_summary and re.search(
                r"\b(?:what\s+do\s+you\s+think|assess(?:ment)?|evaluat(?:e|ion)|opinion|thoughts)\b",
                answer_query, re.IGNORECASE,
            ):
                usr_prompt += (
                    "\n\nUse this structure for EACH file, substituting the actual filename.\n"
                    "**Filename**\n"
                    "- Main points: the concrete points visible in the excerpts.\n"
                    "- Assessment: one specific observation about the file's usefulness, scope, "
                    "or limitations, explaining why, based on the excerpts.\n"
                    "Include a brief overall assessment if useful. Compare files only when requested. "
                    "Avoid unsupported comparisons and do not invent qualities of unseen pages."
                )

            requested_words = parse_requested_word_count(query)
            if requested_words is None and is_answer_repair_query(query):
                requested_words = parse_requested_word_count(answer_query)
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
            else:
                if requested_words is not None:
                    usr_prompt += (
                        f"\n\nLength Target: Write approximately {requested_words} words in depth while staying "
                        "strictly truthful and without inventing unsupported facts."
                    )
                live_max_tokens = length_plan.target_max_tokens
                if requested_words is None and not self.config.strict_token_cap:
                    complexity_floor = 1600 if (is_multi_part_query(query) or broad_summary) else 900
                    live_max_tokens = max(live_max_tokens or self.config.max_tokens, complexity_floor)
                if final_decision == "REFUTE_PREMISE" and requested_words is None:
                    live_max_tokens = min(live_max_tokens or 650, 650)
                generation_ctx = min(
                    length_plan.effective_ctx_cap,
                    max(length_plan.target_num_ctx,
                        int((len(sys_prompt) + len(usr_prompt)) / 3.2) + (live_max_tokens or 768) + 512),
                )
                answer = _buffer_answer(
                    self.llm,
                    sys_prompt,
                    usr_prompt,
                    max_tokens=live_max_tokens,
                    num_ctx=generation_ctx,
                )
                reasoning = ""

                if source_tier == "web_fallback" and _looks_like_no_coverage_answer(answer) and evidence:
                    try:
                        raw = self.llm.chat(
                            system_prompt="Answer the question using the supplied excerpts. Give all requested items and cite the exact source IDs. Return only the answer.",
                            user_prompt=f"Question: {answer_query}\n\nSources:\n{context}",
                            max_tokens=min(live_max_tokens or 900, 1200), num_ctx=generation_ctx,
                        )
                        candidate = _clean_final_candidate(raw)
                        if (candidate and not _DRAFT_COMMENTARY_RE.search(candidate)
                                and not _REVIEW_META_RE.search(candidate)
                                and not _looks_like_no_coverage_answer(candidate)):
                            answer = candidate
                    except Exception:
                        pass
                    if _looks_like_no_coverage_answer(answer):
                        excerpts = []
                        for item in evidence[:3]:
                            url = web_urls.get(item.chunk.chunk_id, "")
                            excerpt = item.chunk.text[:650].strip()
                            label = f"[{item.chunk.title}]({url})" if url else item.chunk.title
                            excerpts.append(f"- **{label}** — {excerpt} [{item.chunk.chunk_id}]")
                        answer = "I found these related web excerpts, but couldn't produce a reliable synthesis:\n\n" + "\n".join(excerpts)

                if final_decision == "REFUTE_PREMISE" and (
                    _looks_like_no_coverage_answer(answer)
                    or _DRAFT_COMMENTARY_RE.search(answer)
                    or _answer_needs_completion(answer_query, answer)
                ):
                    answer = _verified_refutation_fallback(answer_query, verification, evidence) or answer

                if _answer_needs_completion(answer_query, answer):
                    repaired = _buffer_answer(
                        self.llm, sys_prompt,
                        usr_prompt + "\n\nComplete every requested part. Give the full answer from the beginning. "
                        "When examples are requested, label a concrete illustrative example for each item. "
                        "Include exact source IDs for sourced facts. Finish the final sentence.",
                        max_tokens=live_max_tokens, num_ctx=generation_ctx,
                    )
                    if not _answer_needs_completion(answer_query, repaired) and not repaired.startswith("I couldn't produce"):
                        answer = repaired
                    elif _answer_needs_completion(answer_query, answer):
                        answer = (
                            _verified_refutation_fallback(answer_query, verification, evidence)
                            if final_decision == "REFUTE_PREMISE"
                            else "I couldn't complete a reliable answer within the current output limit. Please try again or increase the output limit."
                        )

                # A small local corpus can occasionally be misclassified as relevant.
                # If the grounded draft itself says it found no applicable evidence,
                # replace it with a clearly labeled general answer when that mode is on.
                if (
                    _looks_like_no_coverage_answer(answer)
                    and assistant_fallback
                    and source_tier not in {"model_knowledge", "assistant_chat"}
                    and not lock_to_pdf
                    and not prefer_web
                ):
                    source_tier = "model_knowledge"
                    final_decision = "ANSWER"
                    evidence = []
                    candidate_ids = []
                    verification = VerificationResult(
                        decision="ANSWER",
                        corpus_covers_question=False,
                        checks=[],
                        max_retrieval_score=last_verification.max_retrieval_score if last_verification else 0.0,
                        max_dense_score=last_verification.max_dense_score if last_verification else 0.0,
                        max_lexical_overlap=last_verification.max_lexical_overlap if last_verification else 0.0,
                    )
                    source_label = self._source_label("model_knowledge", "ANSWER", [])
                    context = ""
                    yield {
                        "type": "stage",
                        "stage": "generating",
                        "message": "Local evidence did not cover this question; preparing a clearly marked general answer...",
                    }
                    yield {"type": "evidence", "evidence": [], "source_tier": "model_knowledge"}
                    yield {
                        "type": "verification",
                        "verification": {
                            "replace": True,
                            "decision": "ANSWER",
                            "source_tier": "model_knowledge",
                            "source_label": source_label,
                            "corpus_covers_question": False,
                            "max_retrieval_score": verification.max_retrieval_score,
                            "checks": [],
                            "used_web_fallback": used_web,
                            "note": "The local evidence did not cover the question; the answer uses model knowledge and is not independently verified.",
                        },
                    }
                    memory_prompt = (
                        f"User question: {answer_query}\n\n"
                        "The retrieved local material did not cover this question. Answer from general model knowledge, "
                        "do not invent citations, and clearly qualify uncertainty or fast-changing details."
                    )
                    if recent_context:
                        memory_prompt = (
                            "Recent conversation (use only to resolve topic and references):\n"
                            f"{recent_context}\n\n{memory_prompt}"
                        )
                    answer = _buffer_answer(
                        self.llm,
                        UNIVERSAL_ASSISTANT_PROMPT,
                        memory_prompt,
                        max_tokens=live_max_tokens,
                        num_ctx=length_plan.target_num_ctx,
                    )
                    reasoning = ""

                if (
                    _looks_like_no_coverage_answer(answer)
                    and source_tier not in {"model_knowledge", "assistant_chat"}
                    and final_decision == "ANSWER"
                ):
                    final_decision = "ABSTAIN"
                    source_tier = "abstain"
                    source_label = self._source_label("abstain", "ABSTAIN", [])
                    verification = VerificationResult(
                        decision="ABSTAIN", corpus_covers_question=False, checks=[],
                        max_retrieval_score=last_verification.max_retrieval_score if last_verification else 0.0,
                        max_dense_score=last_verification.max_dense_score if last_verification else 0.0,
                        max_lexical_overlap=last_verification.max_lexical_overlap if last_verification else 0.0,
                    )
                    yield {"type": "verification", "verification": {
                        "replace": True, "decision": "ABSTAIN", "source_tier": "abstain",
                        "source_label": source_label, "corpus_covers_question": False,
                        "max_retrieval_score": verification.max_retrieval_score, "checks": [],
                        "used_web_fallback": used_web,
                        "note": "The generated response identified missing information in the retrieved evidence.",
                    }}

                review_general = self.config.enable_general_answer_review and source_tier == "model_knowledge" and bool(re.search(
                    r"\b(?:explain|why|how|compare|three|four|laws|principles|examples?|formula|calculate)\b",
                    answer_query, re.IGNORECASE,
                ))
                if (
                    final_decision != "ABSTAIN"
                    and (review_general or (
                        source_tier != "model_knowledge"
                        and _needs_answer_review(
                            query, answer, requested_words, contextual_followup, bool(evidence)
                        )
                    ))
                ):
                    yield {
                        "type": "stage",
                        "stage": "reviewing",
                        "message": "Draft ready; checking topic continuity, requested parts, evidence and citations...",
                    }
                    review_context = context[:6500]
                    review_prompt = (
                        f"Current user request:\n{query}\n\n"
                        f"Resolved request, when this is an answer-repair follow-up:\n{answer_query}\n\n"
                        f"Recent conversation (context only; never evidence):\n{recent_context[:2200] or '(none)'}\n\n"
                        f"Retrieved evidence:\n{review_context or '(none)'}\n\n"
                        f"Draft answer to review:\n{answer[:9000]}"
                    )
                    review_tokens = (
                        min(self.config.max_output_tokens_limit, max(768, length_plan.target_max_tokens or 0))
                        if requested_words else 160 if review_general else 900
                    )
                    try:
                        review_raw = self.llm.chat(
                            system_prompt=GENERAL_ANSWER_REVIEW_PROMPT if review_general else ANSWER_REVIEW_PROMPT,
                            user_prompt=review_prompt,
                            json_mode=True,
                            max_tokens=review_tokens,
                            num_ctx=length_plan.target_num_ctx if requested_words is not None else None,
                        )
                        review = extract_json_object(review_raw)
                        if review_general and str(review.get("status", "")).lower() == "revise":
                            issues = review.get("issues", [])
                            if isinstance(issues, list) and issues:
                                correction_prompt = (
                                    usr_prompt + "\n\nPrevious draft:\n" + answer[:9000]
                                    + "\n\nPossible issues to check:\n"
                                    + "\n".join(str(issue)[:350] for issue in issues[:4])
                                    + "\nCorrect only genuine errors. Return the complete answer alone."
                                )
                                corrected = _buffer_answer(
                                    self.llm, sys_prompt, correction_prompt,
                                    max_tokens=live_max_tokens, num_ctx=length_plan.target_num_ctx,
                                )
                                if (not _REVIEW_META_RE.search(corrected)
                                        and not _answer_needs_completion(answer_query, corrected)
                                        and not corrected.startswith("I couldn't produce")):
                                    answer = corrected
                        elif not review_general and str(review.get("status", "")).lower() == "revise":
                            revised = _clean_final_candidate(str(review.get("answer", "")).strip())
                            revised_words = len(re.findall(r"\b\w+\b", revised))
                            # The reviewer is the repair step. Rejecting a shorter
                            # corrected response based only on length preserved
                            # long leaked monologues instead of the actual answer.
                            if (revised and not _DRAFT_COMMENTARY_RE.search(revised)
                                    and not _REVIEW_META_RE.search(revised)
                                    and not _answer_needs_completion(answer_query, revised)
                                    and (requested_words is None or revised_words >= int(requested_words * 0.70))):
                                answer = revised
                        if str(review.get("status", "")).lower() in {"pass", "revise"}:
                            reasoning = (
                                "A general answer-quality review was attempted."
                                if review_general else
                                "Answer check summary: Checked topic continuity, requested parts, "
                                "evidence support, citations, and formatting."
                            )
                    except Exception:
                        # Keep the streamed draft if the optional second pass is unavailable.
                        pass

                if requested_words is not None:
                    actual_words = len(re.findall(r"\b\w+\b", answer))
                    if actual_words < int(requested_words * 0.70):
                        note = (
                            f"\n\n[Length Note: Requested {requested_words} words, but output reached "
                            f"{actual_words} words due to model generation limits or insufficient verified detail without padding.]"
                        )
                        answer = f"{answer}{note}".strip()

        if source_tier == "web_fallback":
            if live_required:
                answer = _trim_live_source_commentary(answer)
            answer = _cite_web_list_items(answer, evidence)
            answer = _link_web_citations(answer, evidence, web_urls)

        if source_tier == "web_fallback" and evidence:
            links = []
            for item in evidence[:2]:
                url = web_urls.get(item.chunk.chunk_id)
                if url and url not in answer:
                    links.append(f"[{item.chunk.title}]({url})")
            if links:
                answer += "\n\nSources consulted: " + " · ".join(dict.fromkeys(links))

        if source_tier == "model_knowledge":
            answer = _repair_common_formula_errors(answer_query, answer)

        if (conversation_history and is_answer_repair_query(query)
                and re.search(r"\bwhy did you (?:stop|quit)\b", query, re.I)
                and resolve_request_with_history(query, conversation_history)
                and final_decision != "ABSTAIN"):
            answer = (
                "I can't determine why the earlier reply appeared incomplete from the chat alone. "
                "Here is the complete answer.\n\n" + answer
            )

        if source_tier == "model_knowledge" and not answer.startswith("[Source:"):
            banner = "[Source: Model Memory Fallback — Unverified Against Corpus/Web]\n\n"
            answer = banner + answer

        if source_tier == "base_corpus":
            if final_decision == "ANSWER":
                answer = _annotate_missing_local_citations(self.llm, answer, evidence)
            answer = _normalize_local_citations(answer, evidence)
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
            system_name=self.system_name,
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
        yield {"type": "token", "text": answer}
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
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> RAGResult:
        final_result: Optional[RAGResult] = None
        for event in self.run_stream(
            query,
            use_web_fallback=use_web_fallback,
            enrich_pdf_with_web=enrich_pdf_with_web,
            assistant_fallback=assistant_fallback,
            session_id=session_id,
            format_check_external=format_check_external,
            conversation_history=conversation_history,
        ):
            if event["type"] == "done":
                final_result = event["result"]
        assert final_result is not None
        return final_result


# Backwards-compatible alias for earlier callers/tests
PRISMLegalRAG = COVTRISRAG
