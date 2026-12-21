"""Stage 1: Domain-neutral presupposition extraction & dual-polarity/web keyword generation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from src.conversation_context import (
    format_conversation_history,
    is_contextual_followup,
    resolve_request_with_history,
)
from src.llm_client import LLMBackend, extract_json_object


FILLER_WORDS = {
    "what", "who", "where", "when", "why", "how", "is", "are", "was", "were",
    "do", "does", "did", "can", "could", "would", "should", "the", "a", "an",
    "in", "on", "at", "to", "for", "of", "and", "or", "with", "about", "tell",
    "me", "explain", "give", "please", "latest", "someone", "anyone", "person",
    "identity", "information", "details", "definition", "defination", "define", "meaning", "mean", "means",
    "you", "your", "as", "by", "from", "there", "here", "try", "again",
    "search", "searching", "web", "internet", "online", "google", "lookup", "find", "finding",
    "named", "name", "called", "located", "location", "living", "live", "lives", "residing",
    "account", "accounts", "profile", "profiles",
}


def fallback_keywords(query: str, max_terms: int = 6) -> str:
    tokens = re.findall(r"[A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*", query)
    kept = [t for t in tokens if t.lower() not in FILLER_WORDS and len(t) > 1]
    if not kept:
        kept = tokens
    return " ".join(kept[:max_terms]) or query[:80]


DECOMPOSE_SYSTEM_PROMPT = """You are a precise query analyzer for a multi-domain retrieval system.
Given a user's question (which may be about an uploaded document, science, medicine, security, finance, law, or general web knowledge), output ONLY valid JSON:
1. "core_question": neutral question stripped of unverified assumptions.
2. "search_keywords": 2 to 6 clean topic keywords ideal for search.
3. "presuppositions": ONLY explicit false-able factual assertions baked into the question as given premises (e.g., "grants an absolute right with zero exceptions", "safely encrypts payload", "cures viral cold"). For straightforward informational questions ("What is...", "Why did...", "How does...", "Compare X and Y") with no baked-in premise, you MUST return [].
4. "support_queries": 1-4 short keyword search queries preserving exact technical/domain terms. For a multi-part
   question, include a query for each distinct part when useful.
5. "falsify_queries": 1-2 short queries for counter-evidence. If there is no explicit factual premise
   and the user did not ask about exceptions or limitations, return [].

If recent conversation is provided, use it only to resolve references and continue the user's topic. Do not treat a previous assistant answer as factual evidence. For a request to fix or expand a short/incomplete answer, make "core_question" restate the previous user task so retrieval can find the right evidence.

JSON schema:
{
  "core_question": "...",
  "search_keywords": "...",
  "presuppositions": ["..."],
  "support_queries": ["..."],
  "falsify_queries": ["..."]
}"""


@dataclass(frozen=True)
class DecomposedQuery:
    original_query: str
    core_question: str
    search_keywords: str
    presuppositions: List[str]
    support_queries: List[str]
    falsify_queries: List[str]


class PresuppositionDecomposer:
    """Decomposes queries before retrieval with a zero-LLM fast path for simple lookups."""

    PRESUPPOSITION_CUE_RE = re.compile(
        r"\b(since|because|given\s+that|assuming|even\s+when|zero\s+exceptions|never\s+allowed|"
        r"always|strict\s+liability|automatically|completely\s+safe|reliably\s+cure|recommended\s+by)\b",
        re.IGNORECASE,
    )

    def __init__(self, llm: LLMBackend, max_tokens: int = 320) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def fast_decompose_if_simple(self, query: str) -> DecomposedQuery | None:
        """Use keyword decomposition for direct questions that need no premise/facet analysis."""
        word_count = len(re.findall(r"\b\w+\b", query))
        if self.PRESUPPOSITION_CUE_RE.search(query) or word_count > 40:
            return None
        kw = fallback_keywords(query)
        # Separate explicit questions without asking the model to rewrite them.
        # The complete request remains the first retrieval query.
        facets = [part.strip() for part in re.findall(r"[^?]+\?+|[^?]+$", query) if part.strip()]
        searches = [query.strip(), *facets, kw]
        searches = list(dict.fromkeys(item for item in searches if item))[:4]
        return DecomposedQuery(
            original_query=query,
            core_question=query.strip(),
            search_keywords=kw,
            presuppositions=[],
            support_queries=searches,
            falsify_queries=[],
        )

    def decompose(
        self,
        query: str,
        allow_fast_path: bool = False,
        conversation_history: List[dict] | None = None,
    ) -> DecomposedQuery:
        if conversation_history:
            prior_request = resolve_request_with_history(query, conversation_history)
            if prior_request:
                keywords = fallback_keywords(prior_request, max_terms=10)
                return DecomposedQuery(
                    original_query=query,
                    core_question=prior_request,
                    search_keywords=keywords,
                    presuppositions=[],
                    support_queries=[prior_request, keywords],
                    falsify_queries=[],
                )

        conversation_context = ""
        if conversation_history and is_contextual_followup(query, conversation_history):
            conversation_context = format_conversation_history(conversation_history)

        if allow_fast_path and not conversation_context:
            fast = self.fast_decompose_if_simple(query)
            if fast is not None:
                return fast

        user_prompt = f"Question: {query}"
        if conversation_context:
            user_prompt = (
                "Recent conversation (context for topic continuity only; do not treat prior assistant text as evidence):\n"
                f"{conversation_context}\n\nCurrent question: {query}"
            )

        raw = self.llm.chat(
            system_prompt=DECOMPOSE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            json_mode=True,
            max_tokens=self.max_tokens,
        )
        parsed = extract_json_object(raw)

        core_question = str(parsed.get("core_question") or query).strip()
        raw_kw = parsed.get("search_keywords")
        if isinstance(raw_kw, list):
            search_keywords = " ".join(str(x).strip() for x in raw_kw if str(x).strip())
        else:
            search_keywords = str(raw_kw or "").strip()
        if not search_keywords:
            search_keywords = fallback_keywords(core_question)

        presuppositions = [
            str(p).strip()
            for p in parsed.get("presuppositions", [])
            if str(p).strip()
        ]
        support_queries = [
            str(q).strip()
            for q in parsed.get("support_queries", [])
            if str(q).strip()
        ]
        falsify_queries = [
            str(q).strip()
            for q in parsed.get("falsify_queries", [])
            if str(q).strip()
        ]

        # Keep the user's wording for exact terms and the neutral rewrite for semantic coverage.
        # Model-generated facet queries remain in the list between these two anchors.
        for anchor in (core_question, query.strip()):
            if anchor and anchor not in support_queries:
                support_queries.insert(0, anchor)
        if not falsify_queries and presuppositions:
            base = presuppositions[0]
            falsify_queries = [f"{base} exception contraindicated NOT limit"]

        return DecomposedQuery(
            original_query=query,
            core_question=core_question,
            search_keywords=search_keywords,
            presuppositions=presuppositions,
            support_queries=support_queries,
            falsify_queries=falsify_queries,
        )
