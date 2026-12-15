"""Streaming HTTP + SSE web server & REST API with Qdrant Vector DB and multi-model support."""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import sys
import threading
import urllib.parse
from dataclasses import asdict, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List


class _COVTRISHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.run_eval import build_deterministic_mock_backend
from src.chat_store import PersistentChatStore
from src.config import LegalRAGConfig
from src.llm_client import LLMBackend, OllamaClient, OpenAICompatibleClient
from src.pdf_store import SQLitePDFVectorStore
from src.pipeline import BaselineHybridRAG, COVTRISRAG, TraditionalDenseRAG
from src.retriever import HybridDualPolarityRetriever, LegalChunk, load_legal_corpus


class AppState:
    """Thread-safe container for corpus, Qdrant/SQLite vector DB, and RAG pipelines."""

    def __init__(
        self,
        mode: str,
        config: LegalRAGConfig,
        dataset: str = "multidomain",
        multi_user: bool = False,
    ) -> None:
        self.mode = mode
        self.config = config
        self.dataset = dataset
        self.multi_user = multi_user
        self.lock = threading.Lock()
        self.last_web_reports: List[Dict[str, Any]] = []

        if dataset == "gdpr":
            corpus_path = PROJECT_ROOT / "data" / "sample_gdpr.json"
            cache_rel = config.embedding_cache_path
        else:
            corpus_path = PROJECT_ROOT / "data" / "multidomain_corpus.json"
            cache_rel = "data/.embed_cache_multidomain.json"

        self.chunks: List[LegalChunk] = load_legal_corpus(corpus_path)

        if mode == "ollama":
            self.backend: LLMBackend = OllamaClient(
                base_url=config.ollama_base_url,
                chat_model=config.chat_model,
                embed_model=config.embed_model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                num_ctx=config.num_ctx,
                keep_alive=config.ollama_keep_alive,
                disable_thinking=config.disable_thinking,
                timeout_sec=config.request_timeout_sec,
            )
            self.cache_path: str | None = str(PROJECT_ROOT / cache_rel)
        elif mode == "openai":
            base_url = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
            api_key = os.environ.get("LLM_API_KEY", "")
            chat_model = os.environ.get("LLM_CHAT_MODEL", config.chat_model)
            embed_model = os.environ.get("LLM_EMBED_MODEL", "")
            if not api_key:
                raise RuntimeError("LLM_API_KEY environment variable is required when --mode openai.")
            self.backend = OpenAICompatibleClient(
                base_url=base_url,
                api_key=api_key,
                chat_model=chat_model,
                embed_model=embed_model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                timeout_sec=config.request_timeout_sec,
            )
            self.cache_path = str(PROJECT_ROOT / cache_rel)
        else:
            self.backend = build_deterministic_mock_backend()
            self.cache_path = None

        db_path = Path(config.pdf_db_path)
        if not db_path.is_absolute():
            db_path = PROJECT_ROOT / db_path

        qdrant_path = Path(config.qdrant_path) if config.qdrant_path else (db_path.parent / "qdrant_db")
        if not qdrant_path.is_absolute():
            qdrant_path = PROJECT_ROOT / qdrant_path

        self.pdf_store = SQLitePDFVectorStore(
            db_path=db_path,
            embedder=self.backend,
            max_size_mb=config.max_pdf_size_mb,
            max_pages=config.max_pdf_pages,
            max_chunks=config.max_pdf_chunks,
            chunk_chars=config.pdf_chunk_chars,
            chunk_overlap=config.pdf_chunk_overlap,
            rrf_k=config.rrf_k,
            vector_db_backend=config.vector_db_backend,
            qdrant_path=qdrant_path,
            qdrant_url=config.qdrant_url,
            qdrant_api_key=config.qdrant_api_key,
        )
        if config.chat_db_path == "data/chat_history.db" and config.pdf_db_path != "data/vector_store.db":
            chat_db_path = db_path.parent / "chat_history.db"
        else:
            chat_db_path = Path(config.chat_db_path)
            if not chat_db_path.is_absolute():
                chat_db_path = PROJECT_ROOT / chat_db_path
        self.chat_store = PersistentChatStore(
            db_path=chat_db_path,
            database_url=config.database_url,
            qdrant_backend=self.pdf_store._qdrant,
        )
        self._rebuild_pipelines()

    def close(self) -> None:
        self.pdf_store.close()

    def _rebuild_pipelines(self) -> None:
        self.retriever = HybridDualPolarityRetriever(
            chunks=self.chunks,
            embedder=self.backend,
            rrf_k=self.config.rrf_k,
            cache_path=self.cache_path,
        )
        self.covtris = COVTRISRAG(
            retriever=self.retriever,
            llm=self.backend,
            config=self.config,
            pdf_store=self.pdf_store,
        )
        self.prism = self.covtris
        self.baseline = BaselineHybridRAG(
            retriever=self.retriever,
            llm=self.backend,
            top_k=self.config.top_k_support,
        )
        self.traditional = TraditionalDenseRAG(
            retriever=self.retriever,
            llm=self.backend,
            top_k=self.config.top_k_support,
        )

    def set_chat_model(self, model_name: str) -> str:
        clean = model_name.strip()
        if not clean:
            return getattr(self.backend, "chat_model", self.config.chat_model)
        with self.lock:
            if hasattr(self.backend, "chat_model"):
                setattr(self.backend, "chat_model", clean)
            return getattr(self.backend, "chat_model", clean)

    def add_document(self, title: str, article: str, clause_type: str, text: str) -> int:
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 20]
        if not paragraphs and text.strip():
            paragraphs = [text.strip()]
        with self.lock:
            start_idx = len(self.chunks) + 1
            for offset, para in enumerate(paragraphs):
                self.chunks.append(
                    LegalChunk(
                        chunk_id=f"custom_{start_idx + offset}",
                        article=article or f"Custom Section {start_idx + offset}",
                        title=title or "Uploaded Provision",
                        clause_type=clause_type or "rule",
                        text=para,
                    )
                )
            self._rebuild_pipelines()
            return len(paragraphs)


def make_handler(state: AppState):
    html_path = PROJECT_ROOT / "web" / "index.html"

    class RequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _session_id(self, body: Dict[str, Any] | None = None) -> str:
            if not state.multi_user:
                return "default"
            if body and body.get("session_id"):
                return str(body["session_id"]).strip()[:64] or "default"
            hdr = self.headers.get("X-Session-Id", "").strip()
            if hdr:
                return hdr[:64]
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if qs.get("session_id"):
                return str(qs["session_id"][0]).strip()[:64] or "default"
            return "default"

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            clean_path = urllib.parse.urlparse(self.path).path
            sid = self._session_id()

            if clean_path == "/" or clean_path == "/index.html":
                content = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

            if clean_path == "/api/health":
                ollama_ok = state.mode in ("mock", "openai")
                models: List[str] = []
                err = ""
                if isinstance(state.backend, OllamaClient):
                    try:
                        models = state.backend.ping()
                        ollama_ok = True
                    except Exception as exc:
                        err = str(exc)
                docs = state.pdf_store.list_documents(session_id=sid)
                self._send_json(
                    {
                        "status": "ok",
                        "mode": state.mode,
                        "dataset": state.dataset,
                        "chat_model": getattr(state.backend, "chat_model", state.config.chat_model),
                        "embed_model": state.config.embed_model,
                        "vector_backend": state.pdf_store.vector_backend_name,
                        "ollama_reachable": ollama_ok,
                        "available_models": models,
                        "corpus_chunks": len(state.chunks),
                        "pdf_documents": len(docs),
                        "pdf_chunks": state.pdf_store.total_chunks(session_id=sid),
                        "db_stats": state.chat_store.get_stats(session_id=sid),
                        "session_id": sid,
                        "multi_user": state.multi_user,
                        "error": err,
                    }
                )
                return

            if clean_path == "/api/conversations":
                convs = state.chat_store.list_conversations(session_id=sid)
                self._send_json({"session_id": sid, "conversations": convs})
                return

            if clean_path.startswith("/api/conversations/"):
                conv_id = clean_path.split("/api/conversations/", 1)[1].strip("/")
                conv = state.chat_store.get_conversation(conv_id, session_id=sid)
                if conv is None:
                    self._send_json({"error": "Conversation not found"}, status=404)
                else:
                    self._send_json(conv)
                return

            if clean_path == "/api/queries":
                self._send_json({"queries": state.chat_store.list_recent_queries(session_id=sid)})
                return

            if clean_path == "/api/db/stats":
                self._send_json(state.chat_store.get_stats(session_id=sid))
                return

            if clean_path in ("/api/pdfs", "/api/documents"):
                docs = state.pdf_store.list_documents(session_id=sid)
                self._send_json(
                    {
                        "session_id": sid,
                        "vector_backend": state.pdf_store.vector_backend_name,
                        "documents": [asdict(d) for d in docs],
                        "total_chunks": state.pdf_store.total_chunks(session_id=sid),
                        "limits": {
                            "max_size_mb": state.config.max_pdf_size_mb,
                            "max_pages": state.config.max_pdf_pages,
                            "max_chunks": state.config.max_pdf_chunks,
                        },
                    }
                )
                return

            if clean_path == "/api/web-report":
                self._send_json({"reports": state.last_web_reports})
                return

            if clean_path == "/api/corpus":
                self._send_json(
                    {
                        "chunks": [
                            {
                                "chunk_id": c.chunk_id,
                                "article": c.article,
                                "title": c.title,
                                "clause_type": c.clause_type,
                            }
                            for c in state.chunks
                        ]
                    }
                )
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            clean_path = urllib.parse.urlparse(self.path).path

            if clean_path == "/api/model":
                try:
                    data = self._read_json()
                    active = state.set_chat_model(str(data.get("model", "")))
                    self._send_json({"chat_model": active})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if clean_path in ("/api/pdf/upload", "/api/documents/upload"):
                try:
                    data = self._read_json()
                    sid = self._session_id(data)
                    filename = str(data.get("filename", "document.pdf")).strip()
                    b64 = str(data.get("content_base64", "")).strip()
                    if not b64:
                        self._send_json({"error": "Missing file payload."}, status=400)
                        return
                    raw_bytes = base64.b64decode(b64)
                    with state.lock:
                        if filename.lower().endswith(".pdf"):
                            info = state.pdf_store.ingest_pdf(filename, raw_bytes, session_id=sid)
                        else:
                            info = state.pdf_store.ingest_text(
                                filename,
                                raw_bytes.decode("utf-8", errors="replace"),
                                session_id=sid,
                            )
                    self._send_json(
                        {
                            "document": asdict(info),
                            "vector_backend": state.pdf_store.vector_backend_name,
                            "total_pdf_chunks": state.pdf_store.total_chunks(session_id=sid),
                        }
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if clean_path in ("/api/pdf/delete", "/api/documents/delete"):
                try:
                    data = self._read_json()
                    sid = self._session_id(data)
                    doc_id = str(data.get("doc_id", "")).strip()
                    with state.lock:
                        deleted = state.pdf_store.delete_document(doc_id, session_id=sid)
                    self._send_json(
                        {
                            "deleted": deleted,
                            "total_pdf_chunks": state.pdf_store.total_chunks(session_id=sid),
                        }
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if clean_path == "/api/corpus/add":
                try:
                    data = self._read_json()
                    added = state.add_document(
                        title=str(data.get("title", "")).strip(),
                        article=str(data.get("article", "")).strip(),
                        clause_type=str(data.get("clause_type", "rule")).strip(),
                        text=str(data.get("text", "")).strip(),
                    )
                    self._send_json({"added_chunks": added, "total_chunks": len(state.chunks)})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if clean_path == "/api/query":
                try:
                    data = self._read_json()
                    sid = self._session_id(data)
                    query = str(data.get("query", "")).strip()
                    if not query:
                        self._send_json({"error": "Empty query"}, status=400)
                        return
                    if data.get("model"):
                        state.set_chat_model(str(data["model"]))
                    conv_id = str(data.get("conversation_id", "")).strip() or "api_default"
                    system_choice = str(data.get("system", "covtris")).lower()
                    web_fallback = bool(data.get("web_fallback", False))
                    enrich_pdf_with_web = bool(data.get("enrich_pdf_with_web", False))
                    assistant_fallback = bool(data.get("assistant_fallback", False))
                    format_external = bool(data.get("format_check_external", False))
                    if system_choice == "traditional":
                        res = state.traditional.run(query)
                    elif system_choice in ("naive", "baseline"):
                        res = state.baseline.run(query)
                    else:
                        res = state.covtris.run(
                            query,
                            use_web_fallback=web_fallback,
                            enrich_pdf_with_web=enrich_pdf_with_web,
                            assistant_fallback=assistant_fallback,
                            session_id=sid,
                            format_check_external=format_external,
                        )
                    db_meta = state.chat_store.record_turn_and_query_vector(
                        conversation_id=conv_id,
                        session_id=sid,
                        query_text=query,
                        answer_text=res.answer,
                        decision=res.decision,
                        source_tier=res.source_tier,
                        source_label=res.source_label,
                        latency_ms=round(res.latency_ms, 1),
                        verification=asdict(res.verification) if res.verification else {},
                        audit=asdict(res.claim_audit) if res.claim_audit else {},
                        format_report=res.format_report or {},
                        reasoning=res.reasoning_trace,
                        mode=state.mode,
                        model=getattr(state.backend, "chat_model", state.config.chat_model),
                        embedder=state.backend,
                    )
                    self._send_json(
                        {
                            "conversation_id": db_meta["conversation_id"],
                            "query_vector_id": db_meta["query_id"],
                            "system": res.system_name,
                            "decision": res.decision,
                            "source_tier": res.source_tier,
                            "source_label": res.source_label,
                            "answer": res.answer,
                            "reasoning_trace": res.reasoning_trace,
                            "evidence_ids": res.evidence_ids,
                            "used_web_fallback": res.used_web_fallback,
                            "web_urls": res.web_urls,
                            "latency_ms": round(res.latency_ms, 1),
                            "claim_grounding_rate": res.claim_audit.grounding_rate if res.claim_audit else None,
                            "format_report": res.format_report,
                        }
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return

            if clean_path == "/api/conversations/delete":
                try:
                    data = self._read_json()
                    sid = self._session_id(data)
                    cid = str(data.get("conversation_id", "")).strip()
                    deleted = state.chat_store.delete_conversation(cid, session_id=sid)
                    self._send_json({"deleted": deleted})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if clean_path == "/api/queries/similar":
                try:
                    data = self._read_json()
                    sid = self._session_id(data)
                    q = str(data.get("query", "")).strip()
                    if not q:
                        self._send_json({"matches": []})
                        return
                    matches = state.chat_store.search_similar_queries(
                        q, state.backend, top_k=int(data.get("top_k", 5)), session_id=sid
                    )
                    self._send_json({"matches": matches})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if clean_path == "/api/chat/stream":
                try:
                    data = self._read_json()
                    sid = self._session_id(data)
                    query = str(data.get("query", "")).strip()
                    conv_id = str(data.get("conversation_id", "")).strip()
                    system_choice = str(data.get("system", "covtris")).lower()
                    web_fallback = bool(data.get("web_fallback", False))
                    enrich_pdf_with_web = bool(data.get("enrich_pdf_with_web", False))
                    format_external = bool(data.get("format_check_external", False))
                    if data.get("model"):
                        state.set_chat_model(str(data["model"]))
                    if not query:
                        self._send_json({"error": "Empty query"}, status=400)
                        return

                    self.close_connection = True
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    assistant_fallback = bool(data.get("assistant_fallback", False))
                    if system_choice == "traditional":
                        stream = state.traditional.run_stream(query)
                    elif system_choice in ("naive", "baseline"):
                        stream = state.baseline.run_stream(query)
                    else:
                        stream = state.covtris.run_stream(
                            query,
                            use_web_fallback=web_fallback,
                            enrich_pdf_with_web=enrich_pdf_with_web,
                            assistant_fallback=assistant_fallback,
                            session_id=sid,
                            format_check_external=format_external,
                        )

                    ev_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
                    stop_flag = threading.Event()

                    def _pump() -> None:
                        try:
                            for ev in stream:
                                if stop_flag.is_set():
                                    break
                                ev_queue.put(("event", ev))
                        except Exception as exc:
                            ev_queue.put(("error", exc))
                        finally:
                            ev_queue.put(("done", None))

                    worker = threading.Thread(target=_pump, daemon=True)
                    worker.start()

                    captured_ev: List[Dict[str, Any]] = []
                    captured_ver: Dict[str, Any] = {}
                    captured_audit: Dict[str, Any] = {}
                    captured_fmt: Dict[str, Any] = {}
                    captured_ans = ""
                    captured_reason = ""
                    captured_label = ""
                    try:
                        while True:
                            try:
                                kind, item = ev_queue.get(timeout=8.0)
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                continue
                            if kind == "done":
                                break
                            if kind == "error":
                                raise item
                            event = item
                            etype = event.get("type")
                            if etype == "web_report":
                                entry = {"query": query, **event["report"]}
                                with state.lock:
                                    state.last_web_reports.append(entry)
                                    state.last_web_reports = state.last_web_reports[-20:]
                                    report_path = PROJECT_ROOT / "eval" / "web_fallback_report.json"
                                    report_path.write_text(
                                        json.dumps(state.last_web_reports, indent=2),
                                        encoding="utf-8",
                                    )
                            elif etype == "evidence":
                                captured_ev = event.get("evidence", [])
                            elif etype == "verification":
                                captured_ver = event.get("verification", {})
                            elif etype == "audit":
                                captured_audit = event.get("audit", {})
                            elif etype == "format_report":
                                captured_fmt = event.get("report", {})
                            elif etype == "final_answer":
                                captured_ans = event.get("answer", "")
                                captured_reason = event.get("reasoning", "")
                                captured_label = event.get("source_label", "")
                            elif etype == "done":
                                try:
                                    res_obj = event.get("result")
                                    ans_final = captured_ans or (res_obj.answer if res_obj else "")
                                    db_meta = state.chat_store.record_turn_and_query_vector(
                                        conversation_id=conv_id,
                                        session_id=sid,
                                        query_text=query,
                                        answer_text=ans_final,
                                        decision=str(event.get("decision", "")),
                                        source_tier=str(event.get("source_tier", "")),
                                        source_label=str(event.get("source_label", captured_label)),
                                        latency_ms=float(event.get("latency_ms", 0.0)),
                                        evidence=captured_ev,
                                        verification=captured_ver,
                                        audit=captured_audit,
                                        format_report=captured_fmt,
                                        reasoning=captured_reason,
                                        mode=state.mode,
                                        model=getattr(state.backend, "chat_model", state.config.chat_model),
                                        embedder=state.backend,
                                    )
                                    db_line = f"data: {json.dumps({'type': 'db_persisted', 'db': db_meta})}\n\n".encode("utf-8")
                                    self.wfile.write(db_line)
                                    self.wfile.flush()
                                except Exception:
                                    pass

                            payload = {k: v for k, v in event.items() if k != "result"}
                            line = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                            self.wfile.write(line)
                            self.wfile.flush()
                    finally:
                        stop_flag.set()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                except Exception as exc:
                    err_line = f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n".encode("utf-8")
                    try:
                        self.wfile.write(err_line)
                        self.wfile.flush()
                    except Exception:
                        pass
                return

            self._send_json({"error": "Not found"}, status=404)

    return RequestHandler


def main() -> None:
    base_cfg = LegalRAGConfig.from_env(PROJECT_ROOT / ".env")
    default_mode = os.environ.get("LLM_MODE", "ollama")
    default_host = os.environ.get("HOST", "127.0.0.1")
    try:
        default_port = int(os.environ.get("PORT", "8000"))
    except ValueError:
        default_port = 8000

    parser = argparse.ArgumentParser(description="Start COVTRIS-RAG Streaming Web Console & REST API.")
    parser.add_argument("--mode", choices=["ollama", "openai", "mock"], default=default_mode)
    parser.add_argument("--dataset", choices=["multidomain", "gdpr"], default="multidomain")
    parser.add_argument("--host", default=default_host)
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--model", default=base_cfg.chat_model)
    parser.add_argument("--embed-model", default=base_cfg.embed_model)
    parser.add_argument("--vector-db", choices=["qdrant", "sqlite"], default=base_cfg.vector_db_backend)
    parser.add_argument("--multi-user", action="store_true", help="Isolate uploaded documents per browser session")
    args = parser.parse_args()

    config = replace(
        base_cfg,
        chat_model=args.model,
        embed_model=args.embed_model,
        vector_db_backend=args.vector_db,
    )
    print(
        f"Initializing COVTRIS-RAG Console (mode={args.mode}, model={config.chat_model}, "
        f"vector_db={config.vector_db_backend}, timeout={config.request_timeout_sec}s, multi_user={args.multi_user})...",
        flush=True,
    )
    state = AppState(mode=args.mode, config=config, dataset=args.dataset, multi_user=args.multi_user)
    server = _COVTRISHTTPServer((args.host, args.port), make_handler(state))
    print(f"Console & API live at: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()
        state.close()


if __name__ == "__main__":
    main()
