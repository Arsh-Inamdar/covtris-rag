"""Helpers for collecting complete uploaded documents for section-based jobs."""
from __future__ import annotations


def document_sections(store, doc_id: str, session_id: str, max_chars: int = 4500) -> tuple[str, list[str]]:
    docs = store.list_documents(session_id=session_id)
    doc = next((d for d in docs if d.doc_id == doc_id), None)
    if doc is None:
        raise ValueError("Document not found.")
    with store._connect() as db:
        rows = db.execute(
            "SELECT page_num,text FROM pdf_chunks WHERE doc_id=? AND session_id=? ORDER BY rowid",
            (doc_id, session_id),
        ).fetchall()
    sections, current = [], ""
    previous_page, previous_text = None, ""
    max_chars = max(1000, max_chars)
    for page, text in rows:
        if page == previous_page:
            overlap = next((n for n in range(min(500, len(previous_text), len(text)), 49, -1)
                            if previous_text[-n:] == text[:n]), 0)
            previous_text = text
            text = text[overlap:].strip()
        else:
            previous_page, previous_text = page, text
        if not text:
            continue
        label = f"[PDF:{doc.filename} p.{page}] "
        for start in range(0, len(text), max(500, max_chars - len(label) - 10)):
            fragment = label + text[start:start + max(500, max_chars - len(label) - 10)]
            if current and len(current) + len(fragment) + 2 > max_chars:
                sections.append(current)
                current = ""
            current = (current + "\n\n" + fragment).strip()
    if current:
        sections.append(current)
    return doc.filename, sections


def document_coverage(store, doc, session_id: str) -> str:
    with store._connect() as db:
        count = db.execute(
            "SELECT COUNT(DISTINCT page_num) FROM pdf_chunks WHERE doc_id=? AND session_id=? AND length(trim(text))>=30",
            (doc.doc_id, session_id),
        ).fetchone()[0]
    note = f"Substantial text was extracted on {count} of {doc.page_count} pages."
    if doc.filename.lower().endswith(".pdf"):
        note += " Images, diagrams and scanned text may be missing from this text-based summary."
    return note
