"""Persistent chat history, query log, and query-vector database store (SQLite / optional PostgreSQL + Qdrant)."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from src.llm_client import LLMBackend
from src.retriever import cosine_similarity
from src.vector_db import QdrantVectorBackend

logger = logging.getLogger(__name__)


class PersistentChatStore:
    """Stores persistent multi-turn conversations, telemetry, and query vectors."""

    def __init__(
        self,
        db_path: str | Path = "data/chat_history.db",
        database_url: str = "",
        qdrant_backend: Optional[QdrantVectorBackend] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_url = database_url.strip()
        self.qdrant = qdrant_backend
        self.db_engine = "sqlite"
        self._pg_mod: Any = None

        if self.database_url.startswith(("postgres://", "postgresql://")):
            for mod_name in ("psycopg", "psycopg2"):
                try:
                    self._pg_mod = __import__(mod_name)
                    self.db_engine = "postgres"
                    break
                except ImportError:
                    continue
            if self._pg_mod is None:
                logger.warning(
                    "DATABASE_URL is configured for PostgreSQL, but neither psycopg nor psycopg2 is installed; "
                    "using SQLite at %s instead.",
                    self.db_path,
                )

        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        if self.db_engine == "postgres" and self._pg_mod is not None:
            conn = self._pg_mod.connect(self.database_url)
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()
        else:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _ph(self, count: int = 1) -> str:
        token = "%s" if self.db_engine == "postgres" else "?"
        return ", ".join(token for _ in range(count))

    def _sql(self, query: str) -> str:
        return query.replace("?", "%s") if self.db_engine == "postgres" else query

    def _init_schema(self) -> None:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'ollama',
                    model TEXT NOT NULL DEFAULT 'qwen3:4b',
                    created_at DOUBLE PRECISION NOT NULL,
                    updated_at DOUBLE PRECISION NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    decision TEXT NOT NULL DEFAULT '',
                    source_tier TEXT NOT NULL DEFAULT '',
                    source_label TEXT NOT NULL DEFAULT '',
                    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    evidence_json TEXT NOT NULL DEFAULT '[]',
                    verification_json TEXT NOT NULL DEFAULT '{}',
                    audit_json TEXT NOT NULL DEFAULT '{}',
                    format_report_json TEXT NOT NULL DEFAULT '{}',
                    reasoning TEXT NOT NULL DEFAULT '',
                    created_at DOUBLE PRECISION NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS query_vectors (
                    query_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    decision TEXT NOT NULL DEFAULT '',
                    source_tier TEXT NOT NULL DEFAULT '',
                    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    embedding_json TEXT NOT NULL DEFAULT '[]',
                    qdrant_synced INTEGER NOT NULL DEFAULT 0,
                    created_at DOUBLE PRECISION NOT NULL
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_conv_session_updated ON conversations(session_id, updated_at DESC)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_msg_conv_created ON messages(conversation_id, created_at ASC)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_qvec_session_created ON query_vectors(session_id, created_at DESC)"
            )

    @staticmethod
    def _clean_title(text: str) -> str:
        clean = " ".join(text.strip().split())
        if len(clean) <= 60:
            return clean or "New conversation"
        return clean[:57].rstrip() + "..."

    def ensure_conversation(
        self,
        conversation_id: str,
        session_id: str,
        title_hint: str = "New conversation",
        mode: str = "ollama",
        model: str = "qwen3:4b",
    ) -> Dict[str, Any]:
        cid = conversation_id.strip() or f"conv_{uuid.uuid4().hex[:12]}"
        sid = session_id.strip() or "default"
        now = time.time()
        title = self._clean_title(title_hint)

        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                self._sql(
                    "SELECT conversation_id, session_id, title, mode, model, created_at, updated_at "
                    "FROM conversations WHERE conversation_id = ?"
                ),
                (cid,),
            )
            row = cur.fetchone()
            if row is not None:
                cur.execute(
                    self._sql("UPDATE conversations SET updated_at = ?, model = ? WHERE conversation_id = ?"),
                    (now, model, cid),
                )
                return {
                    "conversation_id": cid,
                    "session_id": sid,
                    "title": row[2],
                    "mode": row[3],
                    "model": model,
                    "created_at": float(row[5]),
                    "updated_at": now,
                }

            cur.execute(
                self._sql(
                    "INSERT INTO conversations (conversation_id, session_id, title, mode, model, created_at, updated_at) "
                    f"VALUES ({self._ph(7)})"
                ),
                (cid, sid, title, mode, model, now, now),
            )
        return {
            "conversation_id": cid,
            "session_id": sid,
            "title": title,
            "mode": mode,
            "model": model,
            "created_at": now,
            "updated_at": now,
        }

    def list_conversations(self, session_id: str = "default", limit: int = 50) -> List[Dict[str, Any]]:
        sid = session_id.strip() or "default"
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                self._sql(
                    "SELECT c.conversation_id, c.title, c.mode, c.model, c.created_at, c.updated_at, "
                    "(SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.conversation_id) "
                    "FROM conversations c WHERE c.session_id = ? "
                    "ORDER BY c.updated_at DESC LIMIT ?"
                ),
                (sid, limit),
            )
            rows = cur.fetchall()
        return [
            {
                "conversation_id": r[0],
                "title": r[1],
                "mode": r[2],
                "model": r[3],
                "created_at": float(r[4]),
                "updated_at": float(r[5]),
                "message_count": int(r[6]),
            }
            for r in rows
        ]

    def search_conversations(self, query: str, session_id: str = "default", limit: int = 100) -> List[Dict[str, Any]]:
        term = "%" + query.strip().lower()[:150] + "%"
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(self._sql(
                "SELECT c.conversation_id,c.title,c.mode,c.model,c.created_at,c.updated_at,"
                "(SELECT COUNT(*) FROM messages m WHERE m.conversation_id=c.conversation_id) "
                "FROM conversations c WHERE c.session_id=? AND (LOWER(c.title) LIKE ? OR EXISTS "
                "(SELECT 1 FROM messages m WHERE m.conversation_id=c.conversation_id AND LOWER(m.content) LIKE ?)) "
                "ORDER BY c.updated_at DESC LIMIT ?"
            ), (session_id, term, term, limit))
            rows = cur.fetchall()
        return [dict(conversation_id=r[0], title=r[1], mode=r[2], model=r[3], created_at=float(r[4]),
                     updated_at=float(r[5]), message_count=int(r[6])) for r in rows]

    def get_conversation(self, conversation_id: str, session_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.cursor()
            if session_id:
                cur.execute(
                    self._sql(
                        "SELECT conversation_id, session_id, title, mode, model, created_at, updated_at "
                        "FROM conversations WHERE conversation_id = ? AND session_id = ?"
                    ),
                    (conversation_id, session_id),
                )
            else:
                cur.execute(
                    self._sql(
                        "SELECT conversation_id, session_id, title, mode, model, created_at, updated_at "
                        "FROM conversations WHERE conversation_id = ?"
                    ),
                    (conversation_id,),
                )
            c_row = cur.fetchone()
            if c_row is None:
                return None

            cur.execute(
                self._sql(
                    "SELECT message_id, role, content, decision, source_tier, source_label, latency_ms, "
                    "evidence_json, verification_json, audit_json, format_report_json, reasoning, created_at "
                    "FROM messages WHERE conversation_id = ? ORDER BY created_at ASC"
                ),
                (conversation_id,),
            )
            m_rows = cur.fetchall()

        messages: List[Dict[str, Any]] = []
        for r in m_rows:
            messages.append(
                {
                    "message_id": r[0],
                    "role": r[1],
                    "content": r[2],
                    "decision": r[3],
                    "source_tier": r[4],
                    "source_label": r[5],
                    "latency_ms": float(r[6]),
                    "evidence": json.loads(r[7] or "[]"),
                    "verification": json.loads(r[8] or "{}"),
                    "audit": json.loads(r[9] or "{}"),
                    "format_report": json.loads(r[10] or "{}"),
                    "reasoning": r[11] or "",
                    "created_at": float(r[12]),
                }
            )

        return {
            "conversation_id": c_row[0],
            "session_id": c_row[1],
            "title": c_row[2],
            "mode": c_row[3],
            "model": c_row[4],
            "created_at": float(c_row[5]),
            "updated_at": float(c_row[6]),
            "messages": messages,
        }

    def get_recent_messages(
        self,
        conversation_id: str,
        session_id: Optional[str] = None,
        limit: int = 6,
    ) -> List[Dict[str, str]]:
        """Load a small, text-only history window for query continuity."""
        cid = conversation_id.strip()
        if not cid:
            return []
        bounded_limit = max(1, min(int(limit), 100))
        with self._connect() as conn:
            cur = conn.cursor()
            sql = (
                "SELECT m.role, m.content FROM messages m "
                "JOIN conversations c ON c.conversation_id = m.conversation_id "
                "WHERE m.conversation_id = ?"
            )
            params: List[Any] = [cid]
            if session_id:
                sql += " AND c.session_id = ?"
                params.append(session_id)
            sql += " ORDER BY m.created_at DESC LIMIT ?"
            params.append(bounded_limit)
            cur.execute(self._sql(sql), tuple(params))
            rows = cur.fetchall()
        return [{"role": row[0], "content": row[1]} for row in reversed(rows)]

    def delete_conversation(self, conversation_id: str, session_id: Optional[str] = None) -> bool:
        with self._connect() as conn:
            cur = conn.cursor()
            if session_id:
                cur.execute(
                    self._sql("DELETE FROM conversations WHERE conversation_id = ? AND session_id = ?"),
                    (conversation_id, session_id),
                )
            else:
                cur.execute(
                    self._sql("DELETE FROM conversations WHERE conversation_id = ?"),
                    (conversation_id,),
                )
            return cur.rowcount > 0

    def record_turn_and_query_vector(
        self,
        conversation_id: str,
        session_id: str,
        query_text: str,
        answer_text: str,
        decision: str,
        source_tier: str,
        source_label: str,
        latency_ms: float,
        evidence: Sequence[Dict[str, Any]] | None = None,
        verification: Dict[str, Any] | None = None,
        audit: Dict[str, Any] | None = None,
        format_report: Dict[str, Any] | None = None,
        reasoning: str = "",
        mode: str = "ollama",
        model: str = "qwen3:4b",
        embedder: Optional[LLMBackend] = None,
    ) -> Dict[str, Any]:
        sid = session_id.strip() or "default"
        conv = self.ensure_conversation(
            conversation_id=conversation_id,
            session_id=sid,
            title_hint=query_text,
            mode=mode,
            model=model,
        )
        cid = conv["conversation_id"]
        now = time.time()
        user_msg_id = f"msg_{uuid.uuid4().hex[:14]}"
        asst_msg_id = f"msg_{uuid.uuid4().hex[:14]}"
        query_id = f"qv_{uuid.uuid4().hex[:14]}"

        q_vec: List[float] = []
        if embedder is not None and query_text.strip():
            try:
                vecs = embedder.embed([query_text.strip()])
                if vecs and vecs[0]:
                    q_vec = [float(x) for x in vecs[0]]
            except Exception as exc:
                logger.warning("Query vector embedding skipped (%s).", exc)

        qdrant_synced = 0
        if q_vec and self.qdrant is not None and self.qdrant.enabled:
            try:
                if self.qdrant.upsert_query_vector(
                    query_id=query_id,
                    session_id=sid,
                    conversation_id=cid,
                    query_text=query_text,
                    decision=decision,
                    source_tier=source_tier,
                    embedding=q_vec,
                    created_at=now,
                ):
                    qdrant_synced = 1
            except Exception as exc:
                logger.warning("Qdrant query upsert failed (%s); kept in SQL DB.", exc)

        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                self._sql(
                    "INSERT INTO messages (message_id, conversation_id, session_id, role, content, created_at) "
                    f"VALUES ({self._ph(6)})"
                ),
                (user_msg_id, cid, sid, "user", query_text, now),
            )
            cur.execute(
                self._sql(
                    "INSERT INTO messages (message_id, conversation_id, session_id, role, content, decision, "
                    "source_tier, source_label, latency_ms, evidence_json, verification_json, audit_json, "
                    "format_report_json, reasoning, created_at) "
                    f"VALUES ({self._ph(15)})"
                ),
                (
                    asst_msg_id,
                    cid,
                    sid,
                    "assistant",
                    answer_text,
                    decision,
                    source_tier,
                    source_label,
                    float(latency_ms),
                    json.dumps(list(evidence or [])),
                    json.dumps(verification or {}),
                    json.dumps(audit or {}),
                    json.dumps(format_report or {}),
                    reasoning or "",
                    now + 0.001,
                ),
            )
            cur.execute(
                self._sql(
                    "INSERT INTO query_vectors (query_id, conversation_id, session_id, query_text, decision, "
                    "source_tier, latency_ms, embedding_json, qdrant_synced, created_at) "
                    f"VALUES ({self._ph(10)})"
                ),
                (
                    query_id,
                    cid,
                    sid,
                    query_text,
                    decision,
                    source_tier,
                    float(latency_ms),
                    json.dumps(q_vec),
                    qdrant_synced,
                    now,
                ),
            )

        return {
            "conversation_id": cid,
            "query_id": query_id,
            "user_message_id": user_msg_id,
            "assistant_message_id": asst_msg_id,
            "vector_dim": len(q_vec),
            "qdrant_synced": bool(qdrant_synced),
        }

    def list_recent_queries(self, session_id: Optional[str] = None, limit: int = 25) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.cursor()
            if session_id:
                cur.execute(
                    self._sql(
                        "SELECT query_id, conversation_id, session_id, query_text, decision, source_tier, "
                        "latency_ms, qdrant_synced, created_at FROM query_vectors "
                        "WHERE session_id = ? ORDER BY created_at DESC LIMIT ?"
                    ),
                    (session_id, limit),
                )
            else:
                cur.execute(
                    self._sql(
                        "SELECT query_id, conversation_id, session_id, query_text, decision, source_tier, "
                        "latency_ms, qdrant_synced, created_at FROM query_vectors "
                        "ORDER BY created_at DESC LIMIT ?"
                    ),
                    (limit,),
                )
            rows = cur.fetchall()
        return [
            {
                "query_id": r[0],
                "conversation_id": r[1],
                "session_id": r[2],
                "query_text": r[3],
                "decision": r[4],
                "source_tier": r[5],
                "latency_ms": round(float(r[6]), 1),
                "qdrant_synced": bool(r[7]),
                "created_at": float(r[8]),
            }
            for r in rows
        ]

    def search_similar_queries(
        self,
        query_text: str,
        embedder: LLMBackend,
        top_k: int = 5,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        vecs = embedder.embed([query_text.strip()])
        if not vecs or not vecs[0]:
            return []
        q_vec = [float(x) for x in vecs[0]]

        if self.qdrant is not None and self.qdrant.enabled:
            hits = self.qdrant.search_similar_queries(q_vec, top_k=top_k, session_id=session_id)
            if hits:
                return hits

        with self._connect() as conn:
            cur = conn.cursor()
            if session_id:
                cur.execute(
                    self._sql(
                        "SELECT query_id, conversation_id, query_text, decision, source_tier, embedding_json, created_at "
                        "FROM query_vectors WHERE session_id = ? ORDER BY created_at DESC LIMIT 200"
                    ),
                    (session_id,),
                )
            else:
                cur.execute(
                    self._sql(
                        "SELECT query_id, conversation_id, query_text, decision, source_tier, embedding_json, created_at "
                        "FROM query_vectors ORDER BY created_at DESC LIMIT 200"
                    )
                )
            rows = cur.fetchall()

        scored: List[Dict[str, Any]] = []
        for r in rows:
            emb = json.loads(r[5] or "[]")
            if not emb or len(emb) != len(q_vec):
                continue
            scored.append(
                {
                    "query_id": r[0],
                    "conversation_id": r[1],
                    "query_text": r[2],
                    "decision": r[3],
                    "source_tier": r[4],
                    "score": round(cosine_similarity(q_vec, emb), 4),
                    "created_at": float(r[6]),
                }
            )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def get_stats(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        with self._connect() as conn:
            cur = conn.cursor()
            if session_id:
                cur.execute(self._sql("SELECT COUNT(*) FROM conversations WHERE session_id = ?"), (session_id,))
                n_conv = int(cur.fetchone()[0])
                cur.execute(self._sql("SELECT COUNT(*) FROM messages WHERE session_id = ?"), (session_id,))
                n_msg = int(cur.fetchone()[0])
                cur.execute(self._sql("SELECT COUNT(*) FROM query_vectors WHERE session_id = ?"), (session_id,))
                n_qv = int(cur.fetchone()[0])
            else:
                cur.execute("SELECT COUNT(*) FROM conversations")
                n_conv = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM messages")
                n_msg = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM query_vectors")
                n_qv = int(cur.fetchone()[0])

        qdrant_docs = self.qdrant.count_points(session_id=session_id) if (self.qdrant and self.qdrant.enabled) else 0
        qdrant_queries = self.qdrant.count_query_points(session_id=session_id) if (self.qdrant and self.qdrant.enabled) else 0
        return {
            "db_engine": self.db_engine,
            "db_path": str(self.db_path) if self.db_engine == "sqlite" else "postgresql",
            "vector_backend": "qdrant" if (self.qdrant and self.qdrant.enabled) else self.db_engine,
            "conversations": n_conv,
            "messages": n_msg,
            "query_vectors": n_qv,
            "qdrant_doc_points": qdrant_docs,
            "qdrant_query_points": qdrant_queries,
        }
