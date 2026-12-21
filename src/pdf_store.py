"""Persistent Qdrant + SQLite Vector Database for uploaded PDFs and documents."""

from __future__ import annotations

import io
import json
import logging
import re
import sqlite3
import time
import zlib
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from src.embedding_tasks import (
    EmbeddingTask,
    embedding_format_signature,
    prepare_embedding_inputs,
)
from src.llm_client import LLMBackend
from src.retriever import (
    HybridDualPolarityRetriever,
    LegalChunk,
    RetrievedEvidence,
    content_keywords,
    tokenize,
)
from src.vector_db import QdrantVectorBackend

logger = logging.getLogger(__name__)


PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
PDF_TEXT_OP_RE = re.compile(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj|\[(.*?)\]\s*TJ", re.DOTALL)
PDF_ARRAY_STR_RE = re.compile(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)")
PDF_META_QUERY_RE = re.compile(
    r"\b(pdfs?|documents?|files?|books?|title|author|chapter|section|contents|summary|summarize|overview|page\s+\d+)\b",
    re.IGNORECASE,
)
PDF_SELF_REF_RE = re.compile(
    r"\b(?:(?:the|this|my|uploaded|attached|these|those)\s+(?:pdfs?|documents?|files?|books?)|"
    r"in\s+the\s+(?:pdf|document|file|book)|does\s+the\s+(?:pdf|document|file|book)|"
    r"from\s+the\s+(?:pdf|document|file|book)|"
    r"(?:pdfs?|documents?|files?)\s+(?:that|which)\s+i\s+(?:have\s+)?attached)\b",
    re.IGNORECASE,
)
BROAD_SUMMARY_RE = re.compile(
    r"\b(?:what\s+does\s+the\s+pdf|what\s+is\s+(?:the|this)\s+(?:pdf|document|book|file)\s+about|"
    r"what\s+do\s+you\s+think\s+(?:about|of)\s+(?:(?:these|those|the|my|uploaded|attached)\s+)*(?:pdfs?|documents?|files?|books?)|"
    r"what\s+are\s+(?:these|those|the|my|attached)\s+(?:pdfs?|documents?|files?)|"
    r"(?:review|assess|analy[sz]e)\s+(?:(?:these|those|the|my|uploaded|attached)\s+)*(?:pdfs?|documents?|files?|books?)|"
    r"tell\s+me\s+about\s+(?:(?:these|those|the|my|uploaded|attached)\s+)*(?:pdfs?|documents?|files?|books?)|"
    r"summarize|summary|overview|key\s+points|main\s+topics|entire|whole|all\s+about|in\s+detail|5000\s+words)\b",
    re.IGNORECASE,
)
PDF_METADATA_INTENT_RE = re.compile(
    r"\b(?:what\s+(?:is|are)\s+(?:the\s+)?(?:pdf|document|file|book)\s+"
    r"(?:title|author|filename|page\s+count|number\s+of\s+pages)|"
    r"(?:title|author|filename|page\s+count)\s+of\s+(?:the\s+|this\s+|my\s+|uploaded\s+)?"
    r"(?:pdf|document|file|book)|"
    r"how\s+many\s+pages\s+(?:does|is\s+in)\s+(?:the\s+|this\s+|my\s+|uploaded\s+)?"
    r"(?:pdf|document|file|book)|"
    r"who\s+(?:wrote|is\s+the\s+author\s+of)\s+(?:the\s+|this\s+|my\s+|uploaded\s+)?"
    r"(?:pdf|document|file|book)|"
    r"list\s+(?:the\s+)?(?:uploaded\s+)?(?:pdfs|documents|files))\b",
    re.IGNORECASE,
)


def is_pdf_meta_query(query: str) -> bool:
    return bool(PDF_META_QUERY_RE.search(query))


def is_pdf_metadata_intent(query: str) -> bool:
    """Match requests for metadata about an uploaded document, not generic uses of 'file' or 'chapter'."""
    return bool(PDF_METADATA_INTENT_RE.search(query or ""))


def is_explicit_uploaded_doc_reference(query: str) -> bool:
    return bool(PDF_SELF_REF_RE.search(query))


def is_broad_summary_query(query: str) -> bool:
    return bool(BROAD_SUMMARY_RE.search(query))


def _unescape_pdf_literal(s: str) -> str:
    return (
        s.replace(r"\(", "(")
        .replace(r"\)", ")")
        .replace(r"\\", "\\")
        .replace(r"\n", "\n")
        .replace(r"\r", " ")
        .replace(r"\t", " ")
    )


def extract_pdf_pages_pure_python(pdf_bytes: bytes) -> List[Tuple[int, str]]:
    """Lightweight pure-Python PDF text extractor fallback for uncompressed/FlateDecode streams."""
    pages: List[Tuple[int, str]] = []
    streams = PDF_STREAM_RE.findall(pdf_bytes)
    for raw_stream in streams:
        decoded = None
        for candidate in (raw_stream, raw_stream.strip()):
            try:
                decoded = zlib.decompress(candidate)
                break
            except zlib.error:
                continue
        if decoded is None:
            decoded = raw_stream

        text_data = decoded.decode("latin-1", errors="ignore")
        if "BT" not in text_data and "Tj" not in text_data and "TJ" not in text_data:
            continue

        fragments: List[str] = []
        for match in PDF_TEXT_OP_RE.finditer(text_data):
            tj_str, tj_arr = match.group(1), match.group(2)
            if tj_str is not None:
                fragments.append(_unescape_pdf_literal(tj_str))
            elif tj_arr is not None:
                parts = [_unescape_pdf_literal(m.group(1)) for m in PDF_ARRAY_STR_RE.finditer(tj_arr)]
                if parts:
                    fragments.append("".join(parts))

        cleaned = re.sub(r"\s+", " ", " ".join(fragments)).strip()
        if len(cleaned) >= 20:
            pages.append((len(pages) + 1, cleaned))
    return pages


def extract_pdf_pages(pdf_bytes: bytes, max_pages: int = 500) -> Tuple[List[Tuple[int, str]], int]:
    """Extract (page_number, text) pairs using pypdf (with pure-Python fallback)."""
    if not pdf_bytes.lstrip().startswith(b"%PDF"):
        raise ValueError("Invalid PDF file header (missing %PDF).")

    try:
        import pypdf  # type: ignore

        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes), strict=False)
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")
            except Exception as exc:
                raise ValueError("Uploaded PDF is password-encrypted and cannot be read.") from exc
        total_pages = len(reader.pages)
        if total_pages > max_pages:
            raise ValueError(f"PDF has {total_pages} pages, exceeding the limit of {max_pages} pages.")
        extracted: List[Tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            try:
                txt = (page.extract_text() or "").strip()
            except Exception:
                txt = ""
            if txt:
                extracted.append((idx, re.sub(r"\s+", " ", txt)))
        if extracted:
            return extracted, total_pages
    except ValueError:
        raise
    except Exception:
        pass

    pages = extract_pdf_pages_pure_python(pdf_bytes)
    if len(pages) > max_pages:
        raise ValueError(f"PDF exceeds the limit of {max_pages} extracted text sections.")
    return pages, max(len(pages), 1)


def chunk_pages(
    pages: List[Tuple[int, str]],
    chunk_chars: int = 1000,
    overlap: int = 180,
    max_chunks: int = 2500,
) -> List[Tuple[int, str]]:
    """Split page text into overlapping chunks capped at max_chunks."""
    chunks: List[Tuple[int, str]] = []
    step = max(120, chunk_chars - overlap)
    for page_num, text in pages:
        start = 0
        while start < len(text):
            piece = text[start : start + chunk_chars].strip()
            if len(piece) >= 25:
                chunks.append((page_num, piece))
                if len(chunks) >= max_chunks:
                    return chunks
            if start + chunk_chars >= len(text):
                break
            start += step
    return chunks


@dataclass(frozen=True)
class PDFDocumentInfo:
    doc_id: str
    filename: str
    size_bytes: int
    page_count: int
    chunk_count: int
    uploaded_at: float
    session_id: str = "default"


class SQLitePDFVectorStore:
    """Persistent Qdrant + SQLite vector store partitioned by session_id."""

    def __init__(
        self,
        db_path: str | Path,
        embedder: LLMBackend,
        max_size_mb: int = 50,
        max_pages: int = 500,
        max_chunks: int = 2500,
        chunk_chars: int = 1000,
        chunk_overlap: int = 180,
        rrf_k: int = 60,
        vector_db_backend: str = "qdrant",
        qdrant_path: Optional[str | Path] = None,
        qdrant_url: str = "",
        qdrant_api_key: str = "",
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self.max_pages = max_pages
        self.max_chunks = max_chunks
        self.chunk_chars = chunk_chars
        self.chunk_overlap = chunk_overlap
        self.rrf_k = rrf_k

        self._qdrant: Optional[QdrantVectorBackend] = None
        if vector_db_backend.lower() == "qdrant":
            resolved_qdrant = Path(qdrant_path) if qdrant_path else (self.db_path.parent / "qdrant_db")
            backend = QdrantVectorBackend(
                path=resolved_qdrant,
                url=qdrant_url,
                api_key=qdrant_api_key,
                collection_name="covtris_documents",
            )
            if backend.enabled:
                self._qdrant = backend

        self._init_schema()
        reindexed_embeddings = self._reindex_persisted_embeddings_if_needed()
        self._retrievers: Dict[str, HybridDualPolarityRetriever] = {}
        self._rebuild_all_indices()
        self._sync_existing_to_qdrant(force=reindexed_embeddings)

    @property
    def vector_backend_name(self) -> str:
        return "qdrant" if (self._qdrant is not None and self._qdrant.enabled) else "sqlite"

    def close(self) -> None:
        if self._qdrant is not None:
            self._qdrant.close()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pdf_documents (
                    doc_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL DEFAULT 'default',
                    filename TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    uploaded_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pdf_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    session_id TEXT NOT NULL DEFAULT 'default',
                    filename TEXT NOT NULL,
                    page_num INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES pdf_documents(doc_id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pdf_store_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            for tbl in ("pdf_documents", "pdf_chunks"):
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
                if "session_id" not in cols:
                    conn.execute(f"ALTER TABLE {tbl} ADD COLUMN session_id TEXT NOT NULL DEFAULT 'default'")

    def _build_retriever_for_rows(self, rows: List[Tuple[str, str, int, str, str]]) -> HybridDualPolarityRetriever:
        chunks: List[LegalChunk] = []
        embeddings: List[List[float]] = []
        for chunk_id, filename, page_num, text, emb_json in rows:
            chunks.append(
                LegalChunk(
                    chunk_id=chunk_id,
                    article=f"PDF:{filename} (p.{page_num})",
                    title=filename,
                    clause_type="uploaded_pdf",
                    text=text,
                )
            )
            embeddings.append(json.loads(emb_json))

        retriever = HybridDualPolarityRetriever.__new__(HybridDualPolarityRetriever)
        retriever.chunks = chunks
        retriever.embedder = self.embedder
        retriever.rrf_k = self.rrf_k
        retriever.cache_path = None
        retriever._doc_tokens = [
            tokenize(f"{c.article} {c.title} {c.clause_type} {c.text}") for c in chunks
        ]
        retriever._doc_keywords = [
            content_keywords(f"{c.article} {c.title} {c.text}") for c in chunks
        ]
        retriever._doc_freqs = [Counter(toks) for toks in retriever._doc_tokens]
        retriever._avg_dl = sum(len(t) for t in retriever._doc_tokens) / len(retriever._doc_tokens)
        retriever._idf = retriever._compute_idf()
        retriever._embeddings = embeddings
        return retriever

    def _rebuild_all_indices(self) -> None:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id, chunk_id, filename, page_num, text, embedding_json "
                "FROM pdf_chunks ORDER BY rowid ASC"
            ).fetchall()

        grouped: Dict[str, List[Tuple[str, str, int, str, str]]] = {}
        for session_id, chunk_id, filename, page_num, text, emb_json in rows:
            grouped.setdefault(session_id or "default", []).append(
                (chunk_id, filename, page_num, text, emb_json)
            )

        self._retrievers = {
            sid: self._build_retriever_for_rows(srows)
            for sid, srows in grouped.items()
        }

    def _sync_existing_to_qdrant(self, force: bool = False) -> None:
        if self._qdrant is None or not self._qdrant.enabled:
            return
        if not force and self._qdrant.count_points() > 0:
            return
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, session_id, chunk_id, filename, page_num, text, embedding_json "
                "FROM pdf_chunks ORDER BY rowid ASC"
            ).fetchall()
        if not rows:
            return
        by_doc: Dict[Tuple[str, str], Tuple[List[LegalChunk], List[List[float]]]] = {}
        for doc_id, sid, cid, fname, pg, txt, emb_json in rows:
            bucket = by_doc.setdefault((doc_id, sid or "default"), ([], []))
            bucket[0].append(
                LegalChunk(
                    chunk_id=cid,
                    article=f"PDF:{fname} (p.{pg})",
                    title=fname,
                    clause_type="uploaded_pdf",
                    text=txt,
                )
            )
            bucket[1].append(json.loads(emb_json))
        for (doc_id, sid), (chunks, embs) in by_doc.items():
            self._qdrant.upsert_document_chunks(doc_id, sid, chunks, embs)

    def _embed_batched(
        self,
        texts: List[str],
        batch_size: int = 32,
        task: EmbeddingTask = "document",
    ) -> List[List[float]]:
        all_vecs: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            prepared = prepare_embedding_inputs(self.embedder, batch, task)
            all_vecs.extend(self.embedder.embed(prepared))
        return all_vecs

    def _reindex_persisted_embeddings_if_needed(self) -> bool:
        """Re-embed saved uploads when model or task formatting changes."""
        # The mock backend is for offline UI/tests. Never replace real saved vectors
        # with mock vectors just because someone opened the application in mock mode.
        if type(self.embedder).__name__ == "MockLLMClient":
            return False

        target_signature = embedding_format_signature(self.embedder)
        with self._connect() as conn:
            saved_signature_row = conn.execute(
                "SELECT value FROM pdf_store_meta WHERE key = ?",
                ("embedding_format_signature",),
            ).fetchone()
            rows = conn.execute(
                "SELECT chunk_id, filename, page_num, text FROM pdf_chunks ORDER BY rowid ASC"
            ).fetchall()

        if saved_signature_row and saved_signature_row[0] == target_signature:
            return False

        if not rows:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO pdf_store_meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    ("embedding_format_signature", target_signature),
                )
            return False

        logger.info(
            "Re-embedding %s saved document chunks for the configured embedding model/task format.",
            len(rows),
        )
        texts = [f"PDF:{filename} p.{page_num}: {text}" for _, filename, page_num, text in rows]
        embeddings = self._embed_batched(texts)
        if len(embeddings) != len(rows):
            raise RuntimeError("Embedding model returned mismatched vector count during document reindex.")

        with self._connect() as conn:
            conn.executemany(
                "UPDATE pdf_chunks SET embedding_json = ? WHERE chunk_id = ?",
                [(json.dumps(vector), row[0]) for row, vector in zip(rows, embeddings)],
            )
            conn.execute(
                "INSERT INTO pdf_store_meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                ("embedding_format_signature", target_signature),
            )
        return True

    def list_documents(self, session_id: str = "default") -> List[PDFDocumentInfo]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, filename, size_bytes, page_count, chunk_count, uploaded_at, session_id "
                "FROM pdf_documents WHERE session_id = ? ORDER BY uploaded_at DESC",
                (session_id or "default",),
            ).fetchall()
        return [
            PDFDocumentInfo(
                doc_id=r[0],
                filename=r[1],
                size_bytes=r[2],
                page_count=r[3],
                chunk_count=r[4],
                uploaded_at=r[5],
                session_id=r[6],
            )
            for r in rows
        ]

    def has_documents(self, session_id: str = "default") -> bool:
        ret = self._retrievers.get(session_id or "default")
        return ret is not None and len(ret.chunks) > 0

    def total_chunks(self, session_id: str = "default") -> int:
        ret = self._retrievers.get(session_id or "default")
        return len(ret.chunks) if ret else 0

    def ingest_pdf(self, filename: str, pdf_bytes: bytes, session_id: str = "default") -> PDFDocumentInfo:
        clean_name = Path(filename).name.strip() or "uploaded.pdf"
        if len(pdf_bytes) == 0:
            raise ValueError("Uploaded PDF file is empty.")
        if len(pdf_bytes) > self.max_size_bytes:
            limit_mb = self.max_size_bytes / (1024 * 1024)
            raise ValueError(f"PDF exceeds maximum allowed size of {limit_mb:.1f} MB.")

        pages, total_pages = extract_pdf_pages(pdf_bytes, max_pages=self.max_pages)
        if not pages:
            raise ValueError(
                "No extractable text found in PDF (it may be an image-only scan without embedded text)."
            )
        return self._store_pages(clean_name, len(pdf_bytes), total_pages, pages, session_id=session_id)

    def ingest_text(self, filename: str, text: str, session_id: str = "default") -> PDFDocumentInfo:
        clean_name = Path(filename).name.strip() or "uploaded_doc.txt"
        raw_bytes = text.encode("utf-8")
        if len(raw_bytes) > self.max_size_bytes:
            limit_mb = self.max_size_bytes / (1024 * 1024)
            raise ValueError(f"Document exceeds maximum allowed size of {limit_mb:.1f} MB.")
        paragraphs = [(i + 1, p.strip()) for i, p in enumerate(text.split("\n\n")) if p.strip()]
        if not paragraphs:
            raise ValueError("Document text is empty.")
        return self._store_pages(clean_name, len(raw_bytes), len(paragraphs), paragraphs, session_id=session_id)

    def _store_pages(
        self,
        filename: str,
        size_bytes: int,
        page_count: int,
        pages: List[Tuple[int, str]],
        session_id: str = "default",
    ) -> PDFDocumentInfo:
        sid = session_id.strip() or "default"
        chunk_pairs = chunk_pages(
            pages,
            chunk_chars=self.chunk_chars,
            overlap=self.chunk_overlap,
            max_chunks=self.max_chunks,
        )
        if not chunk_pairs:
            raise ValueError("Could not split document into readable text chunks.")

        texts = [f"PDF:{filename} p.{pg}: {txt}" for pg, txt in chunk_pairs]
        embeddings = self._embed_batched(texts, batch_size=32)
        if len(embeddings) != len(chunk_pairs):
            raise RuntimeError("Embedding model returned mismatched vector count.")

        doc_id = f"doc_{int(time.time() * 1000)}"
        now = time.time()
        qdrant_chunks: List[LegalChunk] = []

        with self._connect() as conn:
            conn.execute(
                "INSERT INTO pdf_documents (doc_id, session_id, filename, size_bytes, page_count, chunk_count, uploaded_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (doc_id, sid, filename, size_bytes, page_count, len(chunk_pairs), now),
            )
            for idx, ((page_num, chunk_text), emb) in enumerate(zip(chunk_pairs, embeddings), start=1):
                chunk_id = f"{doc_id}_c{idx}"
                conn.execute(
                    "INSERT INTO pdf_chunks (chunk_id, doc_id, session_id, filename, page_num, text, embedding_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (chunk_id, doc_id, sid, filename, page_num, chunk_text, json.dumps(emb)),
                )
                qdrant_chunks.append(
                    LegalChunk(
                        chunk_id=chunk_id,
                        article=f"PDF:{filename} (p.{page_num})",
                        title=filename,
                        clause_type="uploaded_pdf",
                        text=chunk_text,
                    )
                )

        if self._qdrant is not None and self._qdrant.enabled:
            self._qdrant.upsert_document_chunks(doc_id, sid, qdrant_chunks, embeddings)

        self._rebuild_all_indices()
        return PDFDocumentInfo(
            doc_id=doc_id,
            filename=filename,
            size_bytes=size_bytes,
            page_count=page_count,
            chunk_count=len(chunk_pairs),
            uploaded_at=now,
            session_id=sid,
        )

    def delete_document(self, doc_id: str, session_id: Optional[str] = None) -> bool:
        with self._connect() as conn:
            if session_id:
                conn.execute("DELETE FROM pdf_chunks WHERE doc_id = ? AND session_id = ?", (doc_id, session_id))
                cur = conn.execute("DELETE FROM pdf_documents WHERE doc_id = ? AND session_id = ?", (doc_id, session_id))
            else:
                conn.execute("DELETE FROM pdf_chunks WHERE doc_id = ?", (doc_id,))
                cur = conn.execute("DELETE FROM pdf_documents WHERE doc_id = ?", (doc_id,))
            deleted = cur.rowcount > 0
        if deleted:
            if self._qdrant is not None and self._qdrant.enabled:
                self._qdrant.delete_document(doc_id, session_id=session_id)
            self._rebuild_all_indices()
        return deleted

    def get_front_matter_evidence(self, session_id: str = "default") -> List[RetrievedEvidence]:
        """Return Page 1 / metadata chunks for each PDF in this session."""
        ret = self._retrievers.get(session_id or "default")
        if not ret:
            return []
        docs = self.list_documents(session_id=session_id)
        front: List[RetrievedEvidence] = []
        for doc in docs:
            first_chunks = [c for c in ret.chunks if c.chunk_id.startswith(f"{doc.doc_id}_c")][:2]
            if not first_chunks:
                continue
            opening = first_chunks[0]
            meta_chunk = LegalChunk(
                chunk_id=opening.chunk_id,
                article=f"PDF:{doc.filename} (Document Metadata & Page 1)",
                title=doc.filename,
                clause_type="uploaded_pdf",
                text=(
                    f"Uploaded PDF file '{doc.filename}' ({doc.page_count} pages, {doc.chunk_count} chunks). "
                    f"Opening Page {opening.article}: {opening.text}"
                ),
            )
            front.append(
                RetrievedEvidence(chunk=meta_chunk, score=0.05, polarity="support", dense_score=1.0, lexical_overlap=1.0)
            )
        return front

    def get_broad_summary_evidence(
        self, session_id: str = "default", max_chunks: int = 12
    ) -> List[RetrievedEvidence]:
        """Sample each uploaded PDF separately so large files cannot hide smaller ones."""
        ret = self._retrievers.get(session_id or "default")
        if not ret or not ret.chunks:
            return []
        front = self.get_front_matter_evidence(session_id=session_id)
        seen = {f.chunk.chunk_id for f in front}
        docs = self.list_documents(session_id=session_id)
        groups = [
            [c for c in ret.chunks if c.chunk_id.startswith(f"{doc.doc_id}_c") and c.chunk_id not in seen]
            for doc in docs
        ]
        groups = [group for group in groups if group]
        if not groups:
            groups = [[c for c in ret.chunks if c.chunk_id not in seen]]
        limit = max(max_chunks, len(front))
        extra_slots = max(0, limit - len(front))
        per_group, remainder = divmod(extra_slots, max(len(groups), 1))
        sampled = []
        for group_idx, group in enumerate(groups):
            quota = per_group + (1 if group_idx < remainder else 0)
            take = min(quota, len(group))
            if take == 0:
                continue
            positions = (
                [0]
                if take == 1
                else [round(i * (len(group) - 1) / (take - 1)) for i in range(take)]
            )
            sampled.extend(group[pos] for pos in positions)

        extra = [
            RetrievedEvidence(chunk=c, score=0.04, polarity="support", dense_score=0.9, lexical_overlap=0.5)
            for c in sampled
        ]
        return front + extra

    def retrieve_dual_polarity(
        self,
        support_queries: List[str],
        falsify_queries: List[str],
        top_k_support: int = 4,
        top_k_falsify: int = 4,
        session_id: str = "default",
        raw_query: str = "",
    ) -> List[RetrievedEvidence]:
        sid = session_id or "default"
        ret = self._retrievers.get(sid)
        if not ret:
            return []
        if raw_query and is_broad_summary_query(raw_query):
            return self.get_broad_summary_evidence(session_id=sid, max_chunks=12)

        # Hybrid BM25 + dense retrieval (accelerated by Qdrant dense index when enabled)
        ret._prefetch_query_embeddings([*support_queries, *falsify_queries])
        qdrant_hits: Dict[str, RetrievedEvidence] = {}
        if self._qdrant is not None and self._qdrant.enabled and support_queries:
            try:
                q_vec = ret._get_query_embedding(support_queries[0])
                for item in self._qdrant.search_dense(
                    raw_query or support_queries[0],
                    q_vec,
                    top_k=max(top_k_support * 2, 6),
                    session_id=sid,
                ):
                    qdrant_hits[item.chunk.chunk_id] = item
            except Exception:
                qdrant_hits = {}

        results = ret.retrieve_dual_polarity(
            support_queries=support_queries,
            falsify_queries=falsify_queries,
            top_k_support=top_k_support,
            top_k_falsify=top_k_falsify,
        )
        if qdrant_hits:
            # Blend Qdrant vector similarity signal cleanly with local RRF ranking
            blended: List[RetrievedEvidence] = []
            seen_ids: set[str] = set()
            for r in results:
                seen_ids.add(r.chunk.chunk_id)
                qh = qdrant_hits.get(r.chunk.chunk_id)
                if qh is not None and qh.dense_score > r.dense_score:
                    blended.append(
                        RetrievedEvidence(
                            chunk=r.chunk,
                            score=r.score + 0.006 * max(qh.dense_score, 0.0),
                            polarity=r.polarity,
                            dense_score=qh.dense_score,
                            lexical_overlap=max(r.lexical_overlap, qh.lexical_overlap),
                        )
                    )
                else:
                    blended.append(r)
            for cid, qh in qdrant_hits.items():
                if cid not in seen_ids:
                    blended.append(
                        RetrievedEvidence(
                            chunk=qh.chunk,
                            score=0.02 + 0.01 * max(qh.dense_score, 0.0),
                            polarity="support",
                            dense_score=qh.dense_score,
                            lexical_overlap=qh.lexical_overlap,
                        )
                    )
            blended.sort(key=lambda item: item.score, reverse=True)
            results = blended[: max(top_k_support + top_k_falsify, 6)]

        if raw_query and is_pdf_meta_query(raw_query):
            front = self.get_front_matter_evidence(session_id=sid)
            seen = {f.chunk.chunk_id for f in front}
            merged = list(front) + [r for r in results if r.chunk.chunk_id not in seen]
            return merged[: max(top_k_support + 2, 6)]
        return results
