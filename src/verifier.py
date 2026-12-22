"""Stage 3: Black-box premise constraint, PDF-tier, corpus-tier, and web-tier verifier."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Literal, Optional

from src.decomposer import DecomposedQuery
from src.llm_client import LLMBackend, extract_json_object
from src.retriever import RetrievedEvidence, content_keywords


PresuppositionStatus = Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT"]
PolicyDecision = Literal["ANSWER", "REFUTE_PREMISE", "ABSTAIN"]
VerificationTier = Literal["pdf", "corpus", "web"]


COVERS_REGEX = re.compile(r'"corpus_covers_question"\s*:\s*"?(true|false)"?', re.IGNORECASE)


VERIFY_CORPUS_PROMPT = """You are a strict domain-neutral evidence verifier.
Given a user question, its extracted presuppositions, and retrieved reference passages:
1. Set "corpus_covers_question" to true if ANY ONE retrieved passage directly discusses the specific topic, entity, protocol, drug, law, financial rule, or physical mechanism asked about—even if other retrieved passages cover unrelated subjects.
2. Set "corpus_covers_question" to false ONLY if NONE of the retrieved passages address the specific subject, jurisdiction, drug, protocol, or event asked about. Absence of a topic is NOT a contradiction; when no passage covers it, set "corpus_covers_question": false and mark any checks "INSUFFICIENT".
3. Mark a presupposition "CONTRADICTED" when a passage ON THE SAME TOPIC explicitly disproves it (e.g., states NOT safe, contraindicated, exception applies, inverse behavior, or gives a different threshold).
4. Cite exact chunk_ids used and keep each reason to one brief sentence.

Respond ONLY with valid JSON:
{
  "corpus_covers_question": true,
  "checks": [
    {
      "presupposition": "...",
      "status": "SUPPORTED | CONTRADICTED | INSUFFICIENT",
      "evidence_ids": ["..."],
      "reason": "..."
    }
  ]
}"""

VERIFY_PDF_PROMPT = """You are verifying excerpts and metadata retrieved from a user-uploaded document (PDF/text).
1. Set "corpus_covers_question" to true ONLY if the uploaded document excerpts actually answer or directly discuss the specific topic, entity, person, or question asked (set false immediately if the PDF is on a completely different subject—for example a chess manual when asked about a celebrity, news, or another field).
2. For EACH presupposition, evaluate it strictly against the PDF excerpts ("SUPPORTED", "CONTRADICTED", or "INSUFFICIENT").
3. Cite exact chunk_ids used.

Respond ONLY with valid JSON:
{
  "corpus_covers_question": true,
  "checks": [
    {
      "presupposition": "...",
      "status": "SUPPORTED | CONTRADICTED | INSUFFICIENT",
      "evidence_ids": ["..."],
      "reason": "..."
    }
  ]
}"""

VERIFY_WEB_PROMPT = """You are a strict open-web evidence verifier checking retrieved web, registry (RDAP), encyclopedia, news, code, and scholarly snippets.
1. Set "corpus_covers_question" to true if at least one retrieved snippet directly answers or provides verified public facts/profiles for the exact question, person, entity, or domain registration asked about (even when one closed platform like LinkedIn cannot be directly scraped, as long as retrieved snippets verify public details for that exact entity). Set "corpus_covers_question" to false ONLY if snippets are off-topic, tangential, on a different person/acronym/domain, or contain no verifiable facts for the query.
2. For EACH presupposition, evaluate it strictly against the retrieved snippets ("SUPPORTED", "CONTRADICTED", or "INSUFFICIENT").
3. Cite exact chunk_ids used.
4. For a record, official designation, date-sensitive fact, or claim of authority, require a source that actually establishes that claim. A profile or unrelated page mentioning the topic is insufficient. Prefer primary sources and mark coverage false when no snippet establishes the requested fact.

Respond ONLY with valid JSON:
{
  "corpus_covers_question": true,
  "checks": [
    {
      "presupposition": "...",
      "status": "SUPPORTED | CONTRADICTED | INSUFFICIENT",
      "evidence_ids": ["..."],
      "reason": "..."
    }
  ]
}"""


@dataclass(frozen=True)
class PresuppositionCheck:
    presupposition: str
    status: PresuppositionStatus
    evidence_ids: List[str]
    reason: str


@dataclass(frozen=True)
class VerificationResult:
    decision: PolicyDecision
    corpus_covers_question: bool
    checks: List[PresuppositionCheck]
    max_retrieval_score: float
    max_dense_score: float = 0.0
    max_lexical_overlap: float = 0.0
    disagreement_entropy: float = 0.0


_DURATION = re.compile(r"\b(\d+)\s*(hours?|days?|weeks?|months?|years?)\b", re.I)
_CONTRAST = re.compile(r"\b(?:but|however|instead|rather than|explicitly excludes|except|unless)\b", re.I)
_OBLIGATION = re.compile(r"\b(?:requires?|mandates?|must|shall|deadline|within)\b", re.I)


def reconcile_premise_status(status: str, premise: str, reason: str, cited_text: str) -> str:
    """Correct a supported verdict when its own cited explanation conflicts on a deadline."""
    if status != "SUPPORTED" or not cited_text:
        return status
    if not (_CONTRAST.search(reason) and _OBLIGATION.search(premise)):
        return status
    def durations(text):
        return {(int(n), unit.lower().rstrip("s")) for n, unit in _DURATION.findall(text)}
    proposed, cited, explained = durations(premise), durations(cited_text), durations(reason)
    if len(proposed) == 1 and len(cited) == 1 and proposed.isdisjoint(cited) and cited & explained:
        return "CONTRADICTED"
    return status


def explicit_deadline_conflict(question: str, evidence: List[RetrievedEvidence]) -> PresuppositionCheck | None:
    """Check explicit assumed deadlines against a closely matching source."""
    if not re.match(r"^\s*(?:given that|assuming that|since)\b", question, re.I):
        return None
    clause = re.split(r",\s*(?:what|when|why|how|which)\b", question, maxsplit=1, flags=re.I)[0]
    proposed = {(int(n), unit.lower().rstrip("s")) for n, unit in _DURATION.findall(clause)}
    if len(proposed) != 1 or not _OBLIGATION.search(clause):
        return None
    common = {"given", "assuming", "since", "within", "requires", "require", "mandates", "mandate",
              "every", "single", "without", "exception", "exceptions", "hours", "days", "weeks"}
    terms = content_keywords(clause) - common
    for item in evidence:
        text = item.chunk.text
        cited = {(int(n), unit.lower().rstrip("s")) for n, unit in _DURATION.findall(text)}
        if len(cited) != 1 or not proposed.isdisjoint(cited):
            continue
        before, after = next(iter(proposed)), next(iter(cited))
        if before[1] != after[1] or not re.search(r"\b(?:within|later than|deadline)\b", text, re.I):
            continue
        if len(terms & (content_keywords(item.chunk.title + " " + text) - common)) < 3:
            continue
        return PresuppositionCheck(
            presupposition=clause.strip(), status="CONTRADICTED", evidence_ids=[item.chunk.chunk_id],
            reason=f"The passage gives {after[0]} {after[1]}s, while the stated deadline is {before[0]} {before[1]}s.",
        )
    return None


def compute_disagreement_entropy(checks: List[PresuppositionCheck]) -> float:
    """Normalized binary Shannon entropy H(p) over SUPPORTED vs CONTRADICTED premise verdicts."""
    n_sup = sum(1 for c in checks if c.status == "SUPPORTED")
    n_con = sum(1 for c in checks if c.status == "CONTRADICTED")
    tot = n_sup + n_con
    if n_sup == 0 or n_con == 0 or tot == 0:
        return 0.0
    p = n_sup / tot
    return round(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)), 4)


def format_evidence_block(
    evidence: List[RetrievedEvidence],
    max_chars_per_chunk: Optional[int] = None,
) -> str:
    lines: List[str] = []
    for item in evidence:
        c = item.chunk
        txt = c.text
        if max_chars_per_chunk and len(txt) > max_chars_per_chunk:
            txt = txt[: max_chars_per_chunk - 3].rstrip() + "..."
        lines.append(
            f"[{c.chunk_id} | {c.article} | {c.clause_type} | polarity={item.polarity}] "
            f"{c.title}: {txt}"
        )
    return "\n".join(lines)


class BlackBoxConstraintVerifier:
    """Evaluates retrieval coverage & premise contradictions without white-box model weights."""

    def __init__(
        self,
        llm: LLMBackend,
        min_retrieval_score: float = 0.015,
        max_tokens: int = 512,
        min_lexical_gate: float = 0.0,
        min_dense_gate: float = 0.35,
    ) -> None:
        self.llm = llm
        self.min_retrieval_score = min_retrieval_score
        self.max_tokens = max_tokens
        self.min_lexical_gate = min_lexical_gate
        self.min_dense_gate = min_dense_gate

    def verify(
        self,
        decomposed: DecomposedQuery,
        evidence: List[RetrievedEvidence],
        web_mode: bool = False,
        tier: Optional[VerificationTier] = None,
        allow_fast_pdf_skip: bool = False,
        enforce_coverage: bool = True,
    ) -> VerificationResult:
        resolved_tier: VerificationTier = tier or ("web" if web_mode else "corpus")
        max_score = max((e.score for e in evidence), default=0.0)
        max_lex = max((e.lexical_overlap for e in evidence), default=0.0)
        max_dense = max((e.dense_score for e in evidence), default=0.0)

        if not evidence or (
            enforce_coverage
            and resolved_tier == "corpus"
            and max_score < self.min_retrieval_score
        ):
            return VerificationResult(
                decision="ABSTAIN",
                corpus_covers_question=False,
                checks=[],
                max_retrieval_score=max_score,
                max_dense_score=max_dense,
                max_lexical_overlap=max_lex,
            )

        # Fast-path zero-LLM abstention so unrelated general questions never stick on an uploaded PDF or small corpus
        if (
            enforce_coverage
            and resolved_tier == "corpus"
            and max_lex <= self.min_lexical_gate
            and 0.0 < max_dense < self.min_dense_gate
        ):
            return VerificationResult(
                decision="ABSTAIN",
                corpus_covers_question=False,
                checks=[],
                max_retrieval_score=max_score,
                max_dense_score=max_dense,
                max_lexical_overlap=max_lex,
            )

        if (
            enforce_coverage
            and resolved_tier == "pdf"
            and allow_fast_pdf_skip
            and max_lex <= 0.0
            and max_dense < 0.58
        ):
            return VerificationResult(
                decision="ABSTAIN",
                corpus_covers_question=False,
                checks=[],
                max_retrieval_score=max_score,
                max_dense_score=max_dense,
                max_lexical_overlap=max_lex,
            )

        conflict = explicit_deadline_conflict(decomposed.original_query, evidence)
        if conflict:
            return VerificationResult(
                decision="REFUTE_PREMISE", corpus_covers_question=True, checks=[conflict],
                max_retrieval_score=max_score, max_dense_score=max_dense, max_lexical_overlap=max_lex,
            )

        # Compact chunk snippets (<= 480 chars) cut verifier prefill latency without losing rule/exception facts
        evidence_text = format_evidence_block(evidence, max_chars_per_chunk=480)
        presup_lines = (
            "\n".join(f"- {p}" for p in decomposed.presuppositions)
            if decomposed.presuppositions
            else "(none)"
        )
        user_prompt = (
            f"Original Question: {decomposed.original_query}\n"
            f"Core Question: {decomposed.core_question}\n"
            f"Presuppositions:\n{presup_lines}\n\n"
            f"Retrieved Evidence:\n{evidence_text}"
        )

        if resolved_tier == "pdf":
            sys_prompt = VERIFY_PDF_PROMPT
        elif resolved_tier == "web":
            sys_prompt = VERIFY_WEB_PROMPT
        else:
            sys_prompt = VERIFY_CORPUS_PROMPT

        raw = self.llm.chat(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            json_mode=True,
            max_tokens=self.max_tokens,
        )
        parsed = extract_json_object(raw)

        if "corpus_covers_question" in parsed:
            raw_covers = parsed["corpus_covers_question"]
            if isinstance(raw_covers, bool):
                covers = raw_covers
            elif isinstance(raw_covers, str):
                covers = raw_covers.strip().lower() == "true"
            else:
                covers = bool(raw_covers)
        else:
            m = COVERS_REGEX.search(raw)
            covers = m.group(1).lower() == "true" if m else False

        checks: List[PresuppositionCheck] = []
        valid_ids = {e.chunk.chunk_id for e in evidence}

        for entry in parsed.get("checks", []):
            if not isinstance(entry, dict):
                continue
            status_raw = str(entry.get("status", "INSUFFICIENT")).upper().strip()
            if status_raw not in ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT"):
                status_raw = "INSUFFICIENT"
            ev_ids = [
                str(eid) for eid in entry.get("evidence_ids", []) if str(eid) in valid_ids
            ]
            premise = str(entry.get("presupposition", "")).strip()
            reason = str(entry.get("reason", "")).strip()
            cited_text = " ".join(e.chunk.text for e in evidence if e.chunk.chunk_id in ev_ids)
            if not ev_ids and status_raw in {"SUPPORTED", "CONTRADICTED"}:
                status_raw = "INSUFFICIENT"
            status_raw = reconcile_premise_status(status_raw, premise, reason, cited_text)
            checks.append(
                PresuppositionCheck(
                    presupposition=premise,
                    status=status_raw,  # type: ignore[arg-type]
                    evidence_ids=ev_ids,
                    reason=reason,
                )
            )

        decision = self._decide_policy(
            covers if enforce_coverage else True,
            decomposed.presuppositions,
            checks,
        )
        entropy = compute_disagreement_entropy(checks)
        return VerificationResult(
            decision=decision,
            corpus_covers_question=covers,
            checks=checks,
            max_retrieval_score=max_score,
            max_dense_score=max_dense,
            max_lexical_overlap=max_lex,
            disagreement_entropy=entropy,
        )

    @staticmethod
    def _decide_policy(
        covers: bool,
        presuppositions: List[str],
        checks: List[PresuppositionCheck],
    ) -> PolicyDecision:
        # Must check coverage FIRST: unrelated passages can never refute a premise
        if not covers:
            return "ABSTAIN"
        if any(c.status == "CONTRADICTED" for c in checks):
            return "REFUTE_PREMISE"
        if presuppositions and (not checks or all(c.status == "INSUFFICIENT" for c in checks)):
            return "ABSTAIN"
        return "ANSWER"
