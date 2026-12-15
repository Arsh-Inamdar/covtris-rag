"""Pure-Python hybrid (BM25 + dense vector + RRF + lightweight reranker) and context-budget packer."""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.llm_client import LLMBackend


TOKEN_RE = re.compile(r"[a-z0-9]+")
SURFACE_TOKEN_RE = re.compile(r"[A-Za-z0-9\-/\.]+")
TEMPORAL_STALE_RE = re.compile(
    r"\b(?:latest|current|currently|today|recent|recently|now|2025|2026|2027)\b",
    re.IGNORECASE,
)
RERANK_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "shall", "may", "not", "any", "under", "into", "their", "they", "have",
    "has", "been", "which", "such", "where", "when", "does", "what", "how",
    "why", "who", "whom", "whose", "about", "there", "here", "then", "than",
    "only", "also", "more", "most", "some", "each", "both", "very", "much",
    "many", "can", "could", "would", "should", "will", "just", "like",
}


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def content_keywords(text: str) -> set[str]:
    return {
        t
        for t in tokenize(text)
        if (len(t) > 2 or (len(t) >= 2 and t.isdigit())) and t not in RERANK_STOPWORDS
    }


def has_temporal_staleness_cue(query: str) -> bool:
    """Detect explicit temporal recency cues ('latest', 'current', 'today', '2026', etc.)."""
    return bool(TEMPORAL_STALE_RE.search(query or ""))


def compute_lexical_specificity(query: str, idf: Optional[Dict[str, float]] = None) -> float:
    """Compute CertaGate-inspired lexical specificity lambda(q) in [0, 1] from entity/numeric density and IDF."""
    raw_toks = [t.strip(".,;:?()[]") for t in SURFACE_TOKEN_RE.findall(query or "")]
    raw_toks = [t for t in raw_toks if len(t) >= 2]
    if not raw_toks:
        return 0.0
    entity_hits = 0
    for tok in raw_toks:
        if (
            any(ch.isdigit() for ch in tok)
            or (tok.isupper() and len(tok) >= 2)
            or "-" in tok
            or (any(ch.isupper() for ch in tok[1:]) and any(ch.islower() for ch in tok))
        ):
            entity_hits += 1
    entity_ratio = min(1.0, entity_hits / max(len(raw_toks), 1))

    idf_norm = 0.0
    if idf:
        max_idf = max(idf.values(), default=1.0) or 1.0
        q_kw = content_keywords(query)
        if q_kw:
            vals = [idf.get(t, max_idf * 0.65) for t in q_kw]
            idf_norm = min(1.0, (sum(vals) / len(vals)) / max_idf)
    return round(0.5 * entity_ratio + 0.5 * idf_norm, 4)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass(frozen=True)
class LegalChunk:
    chunk_id: str
    article: str
    title: str
    clause_type: str  # e.g., "rule", "exception", "deadline", "penalty", "uploaded_pdf"
    text: str


@dataclass(frozen=True)
class RetrievedEvidence:
    chunk: LegalChunk
    score: float
    polarity: str  # "support", "falsify", or "web_fallback"
    dense_score: float = 0.0
    lexical_overlap: float = 0.0


def pack_evidence_to_budget(
    evidence: List[RetrievedEvidence],
    max_total_chars: int = 4200,
    max_chunk_chars: int = 900,
) -> List[RetrievedEvidence]:
    """Ensure retrieved context stays safely within num_ctx without silently dropping top PDF pages."""
    packed: List[RetrievedEvidence] = []
    used = 0
    for ev in evidence:
        snippet = ev.chunk.text
        if len(snippet) > max_chunk_chars:
            snippet = snippet[: max_chunk_chars - 3].rstrip() + "..."
        overhead = len(ev.chunk.chunk_id) + len(ev.chunk.article) + len(ev.chunk.title) + 40
        needed = len(snippet) + overhead
        if packed and used + needed > max_total_chars:
            remaining = max_total_chars - used - overhead
            if remaining >= 180:
                snippet = snippet[: remaining - 3].rstrip() + "..."
                packed.append(
                    RetrievedEvidence(
                        chunk=LegalChunk(
                            chunk_id=ev.chunk.chunk_id,
                            article=ev.chunk.article,
                            title=ev.chunk.title,
                            clause_type=ev.chunk.clause_type,
                            text=snippet,
                        ),
                        score=ev.score,
                        polarity=ev.polarity,
                        dense_score=ev.dense_score,
                        lexical_overlap=ev.lexical_overlap,
                    )
                )
            break
        packed.append(
            RetrievedEvidence(
                chunk=LegalChunk(
                    chunk_id=ev.chunk.chunk_id,
                    article=ev.chunk.article,
                    title=ev.chunk.title,
                    clause_type=ev.chunk.clause_type,
                    text=snippet,
                ),
                score=ev.score,
                polarity=ev.polarity,
                dense_score=ev.dense_score,
                lexical_overlap=ev.lexical_overlap,
            )
        )
        used += needed
    return packed


def select_balanced_evidence(
    evidence: List[RetrievedEvidence],
    max_support: int = 2,
    max_falsify: int = 2,
    max_total: int = 4,
) -> List[RetrievedEvidence]:
    """Keep highest-scoring support and falsify hits without flooding small context windows."""
    if len(evidence) <= max_total:
        return evidence
    selected: List[RetrievedEvidence] = []
    seen: set[str] = set()
    n_sup = 0
    n_fal = 0

    # Pass 1: preserve top-scoring balanced polarity representation
    for ev in evidence:
        cid = ev.chunk.chunk_id
        if cid in seen:
            continue
        if ev.polarity == "falsify" and n_fal < max_falsify:
            selected.append(ev)
            seen.add(cid)
            n_fal += 1
        elif ev.polarity != "falsify" and n_sup < max_support:
            selected.append(ev)
            seen.add(cid)
            n_sup += 1
        if len(selected) >= max_total:
            return selected

    # Pass 2: fill any remaining slots by overall score
    for ev in evidence:
        if len(selected) >= max_total:
            break
        cid = ev.chunk.chunk_id
        if cid not in seen:
            selected.append(ev)
            seen.add(cid)
    return selected


class HybridDualPolarityRetriever:
    """Combines BM25, dense cosine similarity, RRF, and lexical reranking."""

    def __init__(
        self,
        chunks: List[LegalChunk],
        embedder: LLMBackend,
        rrf_k: int = 60,
        cache_path: Optional[str] = None,
    ) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.cache_path = Path(cache_path) if cache_path else None

        self._doc_tokens: List[List[str]] = [
            tokenize(f"{c.article} {c.title} {c.clause_type} {c.text}") for c in chunks
        ]
        self._doc_keywords: List[set[str]] = [
            content_keywords(f"{c.article} {c.title} {c.text}") for c in chunks
        ]
        self._doc_freqs: List[Counter[str]] = [Counter(toks) for toks in self._doc_tokens]
        self._avg_dl = (
            sum(len(toks) for toks in self._doc_tokens) / len(self._doc_tokens)
            if self._doc_tokens
            else 1.0
        )
        self._idf = self._compute_idf()
        self._cache_lock = threading.Lock()
        self._query_vec_cache: Dict[str, List[float]] = {}
        self._embeddings = self._load_or_build_embeddings()

    def _compute_idf(self) -> Dict[str, float]:
        n_docs = len(self._doc_tokens)
        df: Counter[str] = Counter()
        for freq in self._doc_freqs:
            for term in freq.keys():
                df[term] += 1
        return {
            term: math.log(1.0 + (n_docs - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def _load_or_build_embeddings(self) -> List[List[float]]:
        texts = [f"{c.article} - {c.title} ({c.clause_type}): {c.text}" for c in self.chunks]
        embed_id = getattr(self.embedder, "embed_model", type(self.embedder).__name__)
        if self.cache_path and self.cache_path.exists():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if (
                    isinstance(cached, dict)
                    and cached.get("chunk_ids") == [c.chunk_id for c in self.chunks]
                    and cached.get("embed_model", embed_id) == embed_id
                    and len(cached.get("embeddings", [])) == len(self.chunks)
                ):
                    return cached["embeddings"]
            except (json.JSONDecodeError, OSError):
                pass

        embeddings = self.embedder.embed(texts)
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(
                    {
                        "chunk_ids": [c.chunk_id for c in self.chunks],
                        "embed_model": embed_id,
                        "embeddings": embeddings,
                    }
                ),
                encoding="utf-8",
            )
        return embeddings

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> List[Tuple[int, float]]:
        q_tokens = tokenize(query)
        scores: List[Tuple[int, float]] = []
        for idx, doc_freq in enumerate(self._doc_freqs):
            dl = len(self._doc_tokens[idx]) or 1
            score = 0.0
            for term in q_tokens:
                if term not in doc_freq:
                    continue
                tf = doc_freq[term]
                idf = self._idf.get(term, 0.0)
                denom = tf + k1 * (1.0 - b + b * (dl / self._avg_dl))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            scores.append((idx, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores

    def _prefetch_query_embeddings(self, queries: Sequence[str]) -> None:
        cache = self.__dict__.setdefault("_query_vec_cache", {})
        lock = self.__dict__.setdefault("_cache_lock", threading.Lock())
        clean: List[str] = []
        seen: set[str] = set()
        with lock:
            for q in queries:
                qs = q.strip()
                if qs and qs not in cache and qs not in seen:
                    clean.append(qs)
                    seen.add(qs)
        if not clean:
            return
        vecs = self.embedder.embed(clean)
        with lock:
            if len(cache) > 256:
                cache.clear()
            for q, vec in zip(clean, vecs):
                cache[q] = vec

    def _get_query_embedding(self, query: str) -> List[float]:
        qs = query.strip()
        cache = self.__dict__.setdefault("_query_vec_cache", {})
        lock = self.__dict__.setdefault("_cache_lock", threading.Lock())
        with lock:
            hit = cache.get(qs)
            if hit is not None:
                return hit
        vec = self.embedder.embed([qs])[0]
        with lock:
            if len(cache) > 256:
                cache.clear()
            cache[qs] = vec
        return vec

    def _dense_scores(self, query: str) -> List[Tuple[int, float]]:
        q_vec = self._get_query_embedding(query)
        scores = [(idx, cosine_similarity(q_vec, doc_vec)) for idx, doc_vec in enumerate(self._embeddings)]
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores

    def retrieve_dense_only(self, query: str, top_k: int = 4) -> List[RetrievedEvidence]:
        """Traditional dense-only RAG retrieval (Lewis et al., 2020 style bi-encoder baseline)."""
        if not self.chunks:
            return []
        q_kw = content_keywords(query)
        dense_ranked = self._dense_scores(query)[:top_k]
        results: List[RetrievedEvidence] = []
        for idx, sim in dense_ranked:
            doc_kw = self._doc_keywords[idx] if idx < len(self._doc_keywords) else set()
            overlap = len(q_kw & doc_kw) / max(len(q_kw), 1) if q_kw else 0.0
            results.append(
                RetrievedEvidence(
                    chunk=self.chunks[idx],
                    score=sim,
                    polarity="support",
                    dense_score=sim,
                    lexical_overlap=overlap,
                )
            )
        return results

    def retrieve_single(self, query: str, top_k: int = 4, polarity: str = "support") -> List[RetrievedEvidence]:
        """Hybrid BM25 + Dense RRF retrieval with lightweight lexical-overlap & clause-type reranking."""
        if not self.chunks:
            return []
        bm25_ranked = self._bm25_scores(query)
        dense_ranked = self._dense_scores(query)
        dense_map = {idx: sim for idx, sim in dense_ranked}
        bm25_map = {idx: sc for idx, sc in bm25_ranked}
        max_bm25 = max((sc for _, sc in bm25_ranked), default=0.0)
        q_kw = content_keywords(query)
        lam = compute_lexical_specificity(query, self._idf)
        alpha = 1.0 / (1.0 + math.exp(-(2.0 * lam - 0.5)))

        w_bm25 = 0.85 + 0.50 * alpha
        w_dense = 1.15 - 0.35 * alpha
        rrf_scores: Dict[int, float] = {}
        for rank, (idx, raw_score) in enumerate(bm25_ranked, start=1):
            if raw_score > 0.0:
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + w_bm25 / (self.rrf_k + rank)
        for rank, (idx, raw_score) in enumerate(dense_ranked, start=1):
            if raw_score > 0.0:
                dense_conf = min(1.0, raw_score / 0.35)
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (w_dense * dense_conf) / (self.rrf_k + rank)

        reranked: List[Tuple[int, float, float, float]] = []
        lex_weight = 0.012 + 0.014 * alpha
        for idx, base_rrf in rrf_scores.items():
            doc_kw = self._doc_keywords[idx] if idx < len(self._doc_keywords) else set()
            lex_overlap = len(q_kw & doc_kw) / max(len(q_kw), 1) if q_kw else 0.0
            bm25_norm = (bm25_map.get(idx, 0.0) / max_bm25) if max_bm25 > 0.0 else 0.0
            clause_bonus = (
                0.004
                if polarity == "falsify" and self.chunks[idx].clause_type in ("exception", "limit")
                else 0.0
            )
            combined = base_rrf + lex_weight * lex_overlap + (0.014 * alpha * bm25_norm) + clause_bonus
            reranked.append((idx, combined, dense_map.get(idx, 0.0), lex_overlap))

        reranked.sort(key=lambda item: item[1], reverse=True)
        return [
            RetrievedEvidence(
                chunk=self.chunks[idx],
                score=score,
                polarity=polarity,
                dense_score=d_sim,
                lexical_overlap=lex,
            )
            for idx, score, d_sim, lex in reranked[:top_k]
        ]

    def retrieve_dual_polarity(
        self,
        support_queries: List[str],
        falsify_queries: List[str],
        top_k_support: int = 4,
        top_k_falsify: int = 4,
    ) -> List[RetrievedEvidence]:
        """Retrieve supportive rules AND exception/contradiction evidence without duplicates."""
        self._prefetch_query_embeddings([*support_queries, *falsify_queries])
        merged: Dict[str, RetrievedEvidence] = {}

        for query in support_queries:
            for item in self.retrieve_single(query, top_k=top_k_support, polarity="support"):
                cid = item.chunk.chunk_id
                if cid not in merged or item.score > merged[cid].score:
                    merged[cid] = item

        for query in falsify_queries:
            for item in self.retrieve_single(query, top_k=top_k_falsify, polarity="falsify"):
                cid = item.chunk.chunk_id
                if cid not in merged:
                    merged[cid] = item
                elif item.score > merged[cid].score:
                    keep_pol = (
                        "support"
                        if merged[cid].polarity == "support" and item.chunk.clause_type not in ("exception", "limit")
                        else "falsify"
                    )
                    merged[cid] = RetrievedEvidence(
                        chunk=item.chunk,
                        score=item.score,
                        polarity=keep_pol,
                        dense_score=item.dense_score,
                        lexical_overlap=item.lexical_overlap,
                    )

        results = list(merged.values())
        results.sort(key=lambda item: item.score, reverse=True)
        return results


def load_legal_corpus(path: str | Path) -> List[LegalChunk]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        LegalChunk(
            chunk_id=item["chunk_id"],
            article=item["article"],
            title=item["title"],
            clause_type=item.get("clause_type", "rule"),
            text=item["text"],
        )
        for item in raw
    ]
