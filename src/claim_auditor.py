"""Claim-level citation & span faithfulness auditor for UI highlighting and paper metrics."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.retriever import RetrievedEvidence, tokenize


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
ARTICLE_MENTION_RE = re.compile(r"(?:article|section|rule|rfc|nist)\s+[\w.\-()]+", re.IGNORECASE)
STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "shall", "may", "any", "under", "into", "their", "they", "have",
    "has", "been", "which", "such", "where", "when", "does", "what", "how",
}
PRESERVED_POLARITY_TOKENS = {
    "not", "no", "never", "neither", "nor", "cannot", "without", "except", "unless", "only", "exempt",
}
NEGATION_MARKERS_RE = re.compile(
    r"\b(?:not|no|never|neither|nor|cannot|can't|won't|don't|doesn't|isn't|"
    r"aren't|wasn't|weren't|mustn't|shouldn't|couldn't|wouldn't|hasn't|haven't|"
    r"without|prohibit(?:ed|s)?|forbid(?:den|s)?|unlawful|illegal|unable)\b",
    re.IGNORECASE,
)
ANTONYM_PAIRS = (
    ("allowed", "prohibited"),
    ("permitted", "prohibited"),
    ("permitted", "forbidden"),
    ("optional", "mandatory"),
    ("optional", "required"),
    ("valid", "invalid"),
    ("true", "false"),
    ("correct", "incorrect"),
)

NLI_AUDIT_PROMPT = """You are a strict legal & technical claim-level entailment auditor.
Given numbered claims from a generated answer and numbered retrieved evidence chunks, classify each claim independently.
A claim is SUPPORTED ONLY if the retrieved evidence explicitly supports the claim including numbers, exceptions, deadlines, and negation polarity.
If the claim contradicts the evidence, reverses negation, invents facts not in the chunks, or goes beyond the evidence, output UNSUPPORTED.

Return STRICT JSON ONLY:
{
  "assessments": [
    {"idx": 1, "label": "SUPPORTED", "evidence_id": "chunk_id_or_null"}
  ]
}"""


@dataclass(frozen=True)
class ClaimAuditItem:
    claim: str
    grounded: bool
    matched_chunk_id: str | None
    matched_article: str | None
    overlap_score: float
    polarity_mismatch: bool = False
    nli_label: str | None = None
    cited_ids: List[str] = field(default_factory=list)
    citation_faithful: Optional[bool] = None


@dataclass(frozen=True)
class ClaimAuditSummary:
    """Coarse lexical-polarity heuristic + optional NLI/cited-passage faithfulness audit.

    Note: lexical overlap alone is strictly a coarse surface heuristic (`overlap_score`) and
    should be paired with `--nli-audit` or human claim annotations for rigorous evaluation.
    """

    total_claims: int
    grounded_claims: int
    grounding_rate: float | None
    items: List[ClaimAuditItem]
    audited: bool = True
    nli_grounding_rate: float | None = None
    cited_support_rate: float | None = None


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if (len(t) > 2 or t in PRESERVED_POLARITY_TOKENS) and t not in STOPWORDS}


def _normalize_non_negating_idioms(text: str) -> str:
    cleaned = re.sub(r"\bwithout undue delay\b", "promptly", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bnot later than\b", "within", cleaned, flags=re.IGNORECASE)
    return cleaned


def _has_negation(text: str) -> bool:
    return bool(NEGATION_MARKERS_RE.search(_normalize_non_negating_idioms(text)))


def _has_antonym_conflict(claim_tokens: set[str], ev_tokens: set[str]) -> bool:
    for pos, neg in ANTONYM_PAIRS:
        if pos in claim_tokens and neg in ev_tokens and pos not in ev_tokens and neg not in claim_tokens:
            return True
        if neg in claim_tokens and pos in ev_tokens and neg not in ev_tokens and pos not in claim_tokens:
            return True
    return False


def audit_answer_claims(
    answer: str,
    evidence: List[RetrievedEvidence],
    min_overlap: float = 0.18,
) -> ClaimAuditSummary:
    """Split answer into claims and verify span overlap and polarity against retrieved chunks."""
    cleaned = answer.strip()
    if not cleaned or cleaned.startswith("ABSTAIN:"):
        return ClaimAuditSummary(
            total_claims=0,
            grounded_claims=0,
            grounding_rate=None,
            items=[],
            audited=False,
        )

    raw_sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(cleaned) if len(s.strip()) > 12]
    if not raw_sentences:
        raw_sentences = [cleaned]

    items: List[ClaimAuditItem] = []
    for sentence in raw_sentences:
        claim_tokens = _content_tokens(sentence)
        claim_neg = _has_negation(sentence)
        raw_mentions = [m.lower().rstrip(".,;:") for m in ARTICLE_MENTION_RE.findall(sentence)]
        mentioned_articles = {m for m in raw_mentions if any(ch.isdigit() for ch in m)}

        def _ev_matches_article(ev: RetrievedEvidence, mention: str) -> bool:
            ev_art = ev.chunk.article.lower()
            if mention in ev_art:
                return True
            num_id = re.sub(r"^(?:article|section|rule|rfc|nist)\s+", "", mention).strip()
            return bool(num_id and any(ch.isdigit() for ch in num_id) and num_id in ev_art)

        explicit_chunk_mentions = re.findall(r"\[([a-z0-9_]+)\]", sentence.lower())
        cited_evs = [
            ev
            for ev in evidence
            if (ev.chunk.chunk_id.lower() in explicit_chunk_mentions or ev.chunk.chunk_id in sentence)
            or (mentioned_articles and any(_ev_matches_article(ev, art) for art in mentioned_articles))
        ]
        has_explicit_citation = bool(mentioned_articles or explicit_chunk_mentions)
        if has_explicit_citation and not cited_evs:
            # Explicit citation refers to a passage missing from retrieved context -> unfaithful citation
            items.append(
                ClaimAuditItem(
                    claim=sentence,
                    grounded=False,
                    matched_chunk_id=None,
                    matched_article=None,
                    overlap_score=0.0,
                    polarity_mismatch=False,
                    cited_ids=[],
                    citation_faithful=False,
                )
            )
            continue

        search_pool = cited_evs if cited_evs else evidence

        best_score = 0.0
        best_chunk_id: str | None = None
        best_article: str | None = None
        best_polarity_mismatch = False

        for ev in search_pool:
            ev_text = f"{ev.chunk.article} {ev.chunk.title} {ev.chunk.text}"
            ev_tokens = _content_tokens(ev_text)
            if not claim_tokens or not ev_tokens:
                continue
            # Clean token overlap heuristic without artificial article-name score inflation
            overlap = len(claim_tokens & ev_tokens) / max(len(claim_tokens), 1)

            # Pick the best aligned sentence inside the chunk for negation polarity checking
            ev_sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(ev.chunk.text) if s.strip()] or [ev.chunk.text]
            best_sub_tokens = ev_tokens
            best_sub_text = ev.chunk.text
            best_sub_overlap = -1.0
            for es in ev_sents:
                es_tokens = _content_tokens(f"{ev.chunk.article} {es}")
                if not es_tokens:
                    continue
                sub_ov = len(claim_tokens & es_tokens) / max(len(claim_tokens), 1)
                if sub_ov > best_sub_overlap:
                    best_sub_overlap = sub_ov
                    best_sub_tokens = es_tokens
                    best_sub_text = es

            polarity_mismatch = (claim_neg != _has_negation(best_sub_text)) or _has_antonym_conflict(
                claim_tokens, best_sub_tokens
            )
            effective_score = overlap * (0.25 if polarity_mismatch else 1.0)
            if effective_score > best_score:
                best_score = effective_score
                best_chunk_id = ev.chunk.chunk_id
                best_article = ev.chunk.article
                best_polarity_mismatch = polarity_mismatch

        grounded = (best_score >= min_overlap) and (not best_polarity_mismatch)
        cited_ids = [e.chunk.chunk_id for e in cited_evs]
        citation_faithful = grounded if cited_ids else None
        items.append(
            ClaimAuditItem(
                claim=sentence,
                grounded=grounded,
                matched_chunk_id=best_chunk_id if grounded else None,
                matched_article=best_article if grounded else None,
                overlap_score=round(best_score, 3),
                polarity_mismatch=best_polarity_mismatch,
                cited_ids=cited_ids,
                citation_faithful=citation_faithful,
            )
        )

    grounded_count = sum(1 for i in items if i.grounded)
    cited_items = [i for i in items if i.citation_faithful is not None]
    cited_rate = (
        round(sum(1 for i in cited_items if i.citation_faithful) / len(cited_items), 3)
        if cited_items
        else None
    )
    rate = grounded_count / len(items) if items else 0.0
    return ClaimAuditSummary(
        total_claims=len(items),
        grounded_claims=grounded_count,
        grounding_rate=round(rate, 3),
        items=items,
        audited=True,
        cited_support_rate=cited_rate,
    )


def audit_answer_claims_nli(
    answer: str,
    evidence: List[RetrievedEvidence],
    llm: Optional[Any] = None,
    min_overlap: float = 0.18,
) -> ClaimAuditSummary:
    """Run deterministic claim audit plus optional LLM entailment judgment for paper evaluation."""
    base = audit_answer_claims(answer, evidence, min_overlap=min_overlap)
    if not base.audited or not base.items or llm is None or not evidence:
        return base

    claims_block = "\n".join(f"[{idx}] {it.claim}" for idx, it in enumerate(base.items, start=1))
    ev_block = "\n".join(
        f"- id={ev.chunk.chunk_id} | source={ev.chunk.article} | text={ev.chunk.text}"
        for ev in evidence[:8]
    )
    user_prompt = f"Claims:\n{claims_block}\n\nRetrieved Evidence:\n{ev_block}"
    try:
        raw = llm.chat(system_prompt=NLI_AUDIT_PROMPT, user_prompt=user_prompt, json_mode=True)
        parsed = json.loads(raw)
        assessments = parsed.get("assessments", []) if isinstance(parsed, dict) else []
        by_idx = {
            int(a["idx"]): str(a.get("label", "")).strip().upper()
            for a in assessments
            if isinstance(a, dict) and "idx" in a
        }
    except Exception:
        return base

    updated_items: List[ClaimAuditItem] = []
    nli_supported = 0
    nli_total = 0
    for idx, item in enumerate(base.items, start=1):
        label = by_idx.get(idx)
        if label in {"SUPPORTED", "UNSUPPORTED"}:
            nli_total += 1
            if label == "SUPPORTED":
                nli_supported += 1
        updated_items.append(
            ClaimAuditItem(
                claim=item.claim,
                grounded=item.grounded if label is None else (item.grounded and label == "SUPPORTED"),
                matched_chunk_id=item.matched_chunk_id,
                matched_article=item.matched_article,
                overlap_score=item.overlap_score,
                polarity_mismatch=item.polarity_mismatch,
                nli_label=label,
                cited_ids=item.cited_ids,
                citation_faithful=(
                    (item.citation_faithful and label == "SUPPORTED")
                    if (item.citation_faithful is not None and label is not None)
                    else item.citation_faithful
                ),
            )
        )

    grounded_count = sum(1 for i in updated_items if i.grounded)
    rate = grounded_count / len(updated_items) if updated_items else 0.0
    nli_rate = round(nli_supported / nli_total, 3) if nli_total else None
    return ClaimAuditSummary(
        total_claims=len(updated_items),
        grounded_claims=grounded_count,
        grounding_rate=round(rate, 3),
        items=updated_items,
        audited=True,
        nli_grounding_rate=nli_rate,
        cited_support_rate=base.cited_support_rate,
    )


def score_human_audit_rows(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, float]]:
    """Aggregate human-verified binary claim support annotations (`human_supported_0_or_1`) per system."""
    by_sys: Dict[str, List[int]] = {}
    for r in rows:
        val = str(r.get("human_supported_0_or_1", "")).strip()
        if val not in {"0", "1"}:
            continue
        sys_name = str(r.get("system", "unknown")).strip() or "unknown"
        by_sys.setdefault(sys_name, []).append(int(val))
    summary: Dict[str, Dict[str, float]] = {}
    for sys_name, labels in sorted(by_sys.items()):
        total = len(labels)
        supported = sum(labels)
        summary[sys_name] = {
            "audited_claims": total,
            "supported_claims": supported,
            "human_support_rate": round(supported / total, 4) if total else 0.0,
        }
    return summary
