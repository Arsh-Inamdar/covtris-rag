"""Persistent Qdrant Vector Database backend with clean embedded/remote support and graceful fallback."""

from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.retriever import LegalChunk, RetrievedEvidence, content_keywords

logger = logging.getLogger(__name__)

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        FieldCondition,
        Filter,
        MatchValue,
        PointStruct,
        VectorParams,
    )

    QDRANT_AVAILABLE = True
except ImportError:  # pragma: no cover - optional fallback when offline/minimal
    QDRANT_AVAILABLE = False
    QdrantClient = None  # type: ignore[assignment,misc]


def _chunk_point_id(session_id: str, chunk_id: str) -> str:
    """Create a deterministic UUID hex string accepted by Qdrant from session + chunk_id."""
    digest = hashlib.md5(f"{session_id}::{chunk_id}".encode("utf-8")).hexdigest()
    return f"{digest[:8]}-{digest[8:12]}-{digest[12:16]}-{digest[16:20]}-{digest[20:32]}"


class QdrantVectorBackend:
    """Thread-safe local embedded or remote Qdrant vector index for documents and corpora."""

    def __init__(
        self,
        path: str | Path = "data/qdrant_db",
        url: str = "",
        api_key: str = "",
        collection_name: str = "covtris_documents",
        query_collection_name: str = "covtris_queries",
    ) -> None:
        self.collection_name = collection_name
        self.query_collection_name = query_collection_name
        self.path = Path(path)
        self.url = url.strip()
        self.api_key = api_key.strip()
        self._lock = threading.Lock()
        self._client: Any = None
        self.enabled = False

        if not QDRANT_AVAILABLE:
            return

        try:
            if self.url:
                self._client = QdrantClient(url=self.url, api_key=self.api_key or None, timeout=15)
            else:
                self.path.mkdir(parents=True, exist_ok=True)
                self._client = QdrantClient(path=str(self.path))
            self.enabled = True
        except Exception as exc:  # pragma: no cover - fallback if local lock held
            logger.warning("Qdrant initialization failed (%s); falling back to SQLite vector scan.", exc)
            self._client = None
            self.enabled = False

    def _ensure_collection(self, vector_dim: int, collection_name: Optional[str] = None) -> None:
        if not self.enabled or self._client is None or vector_dim <= 0:
            return
        target = collection_name or self.collection_name
        if not self._client.collection_exists(target):
            self._client.create_collection(
                collection_name=target,
                vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
            )

    def upsert_document_chunks(
        self,
        doc_id: str,
        session_id: str,
        chunks: Sequence[LegalChunk],
        embeddings: Sequence[Sequence[float]],
        batch_size: int = 64,
    ) -> bool:
        if not self.enabled or self._client is None or not chunks or not embeddings:
            return False
        dim = len(embeddings[0])
        if dim <= 0:
            return False
        with self._lock:
            self._ensure_collection(dim)
            points: List[Any] = []
            for ch, vec in zip(chunks, embeddings):
                points.append(
                    PointStruct(
                        id=_chunk_point_id(session_id, ch.chunk_id),
                        vector=list(vec),
                        payload={
                            "doc_id": doc_id,
                            "session_id": session_id,
                            "chunk_id": ch.chunk_id,
                            "article": ch.article,
                            "title": ch.title,
                            "clause_type": ch.clause_type,
                            "text": ch.text,
                        },
                    )
                )
            for i in range(0, len(points), batch_size):
                self._client.upsert(
                    collection_name=self.collection_name,
                    points=points[i : i + batch_size],
                    wait=True,
                )
        return True

    def search_dense(
        self,
        query_text: str,
        query_vector: Sequence[float],
        top_k: int = 8,
        session_id: Optional[str] = None,
    ) -> List[RetrievedEvidence]:
        if not self.enabled or self._client is None or not query_vector:
            return []
        with self._lock:
            if not self._client.collection_exists(self.collection_name):
                return []
            q_filter = None
            if session_id is not None:
                q_filter = Filter(
                    must=[FieldCondition(key="session_id", match=MatchValue(value=session_id))]
                )
            response = self._client.query_points(
                collection_name=self.collection_name,
                query=list(query_vector),
                query_filter=q_filter,
                limit=top_k,
                with_payload=True,
            )
            hits = getattr(response, "points", response)

        q_kw = content_keywords(query_text)
        results: List[RetrievedEvidence] = []
        for pt in hits:
            pl = getattr(pt, "payload", None) or {}
            score = float(getattr(pt, "score", 0.0) or 0.0)
            chunk = LegalChunk(
                chunk_id=str(pl.get("chunk_id", "")),
                article=str(pl.get("article", "")),
                title=str(pl.get("title", "")),
                clause_type=str(pl.get("clause_type", "uploaded_pdf")),
                text=str(pl.get("text", "")),
            )
            doc_kw = content_keywords(f"{chunk.article} {chunk.title} {chunk.text}")
            overlap = len(q_kw & doc_kw) / max(len(q_kw), 1) if q_kw else 0.0
            results.append(
                RetrievedEvidence(
                    chunk=chunk,
                    score=score,
                    polarity="support",
                    dense_score=score,
                    lexical_overlap=overlap,
                )
            )
        return results

    def delete_document(self, doc_id: str, session_id: Optional[str] = None) -> None:
        if not self.enabled or self._client is None:
            return
        with self._lock:
            if not self._client.collection_exists(self.collection_name):
                return
            conditions = [FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            if session_id:
                conditions.append(FieldCondition(key="session_id", match=MatchValue(value=session_id)))
            self._client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(must=conditions),
                wait=True,
            )

    def count_points(self, session_id: Optional[str] = None) -> int:
        if not self.enabled or self._client is None:
            return 0
        with self._lock:
            if not self._client.collection_exists(self.collection_name):
                return 0
            q_filter = None
            if session_id is not None:
                q_filter = Filter(
                    must=[FieldCondition(key="session_id", match=MatchValue(value=session_id))]
                )
            res = self._client.count(collection_name=self.collection_name, count_filter=q_filter, exact=True)
            return int(getattr(res, "count", 0))

    def upsert_query_vector(
        self,
        query_id: str,
        session_id: str,
        conversation_id: str,
        query_text: str,
        decision: str,
        source_tier: str,
        embedding: Sequence[float],
        created_at: float,
    ) -> bool:
        if not self.enabled or self._client is None or not embedding:
            return False
        dim = len(embedding)
        if dim <= 0:
            return False
        with self._lock:
            self._ensure_collection(dim, self.query_collection_name)
            pt = PointStruct(
                id=_chunk_point_id(session_id, query_id),
                vector=list(embedding),
                payload={
                    "query_id": query_id,
                    "session_id": session_id,
                    "conversation_id": conversation_id,
                    "query_text": query_text,
                    "decision": decision,
                    "source_tier": source_tier,
                    "created_at": created_at,
                },
            )
            self._client.upsert(
                collection_name=self.query_collection_name,
                points=[pt],
                wait=True,
            )
        return True

    def search_similar_queries(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not self.enabled or self._client is None or not query_vector:
            return []
        with self._lock:
            if not self._client.collection_exists(self.query_collection_name):
                return []
            q_filter = None
            if session_id is not None:
                q_filter = Filter(
                    must=[FieldCondition(key="session_id", match=MatchValue(value=session_id))]
                )
            response = self._client.query_points(
                collection_name=self.query_collection_name,
                query=list(query_vector),
                query_filter=q_filter,
                limit=top_k,
                with_payload=True,
            )
            hits = getattr(response, "points", response)
        out: List[Dict[str, Any]] = []
        for pt in hits:
            pl = getattr(pt, "payload", None) or {}
            out.append(
                {
                    "query_id": str(pl.get("query_id", "")),
                    "conversation_id": str(pl.get("conversation_id", "")),
                    "query_text": str(pl.get("query_text", "")),
                    "decision": str(pl.get("decision", "")),
                    "source_tier": str(pl.get("source_tier", "")),
                    "score": round(float(getattr(pt, "score", 0.0) or 0.0), 4),
                    "created_at": float(pl.get("created_at", 0.0) or 0.0),
                }
            )
        return out

    def count_query_points(self, session_id: Optional[str] = None) -> int:
        if not self.enabled or self._client is None:
            return 0
        with self._lock:
            if not self._client.collection_exists(self.query_collection_name):
                return 0
            q_filter = None
            if session_id is not None:
                q_filter = Filter(
                    must=[FieldCondition(key="session_id", match=MatchValue(value=session_id))]
                )
            res = self._client.count(
                collection_name=self.query_collection_name,
                count_filter=q_filter,
                exact=True,
            )
            return int(getattr(res, "count", 0))

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
                self.enabled = False
