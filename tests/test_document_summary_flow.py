"""Checks for document-summary routing and complete page coverage."""
import sqlite3
import tempfile
import time
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from pathlib import Path

from src.document_jobs import document_coverage, document_sections
from src.web_ui import prepare_document_summary, stream_document_summary
from src.workspace import WorkspaceStore


class SummaryBackend:
    def chat(self, **kwargs):
        return "The passage explains the main process."


class SummaryFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE pdf_chunks(doc_id,session_id,page_num,text)")
        self.db.executemany("INSERT INTO pdf_chunks VALUES (?,?,?,?)", [
            ("d", "default", page, f"Page {page} describes a distinct process and its results. " * 25)
            for page in range(1, 21)
        ])
        self.doc = SimpleNamespace(doc_id="d", filename="paper.pdf", page_count=22)

        @contextmanager
        def connect():
            yield self.db

        self.pdf = SimpleNamespace(_connect=connect, list_documents=lambda **kw: [self.doc],
                                   has_documents=lambda **kw: True)
        self.state = SimpleNamespace(pdf_store=self.pdf, workspace=WorkspaceStore(Path(self.temp.name)),
                                     backend=SummaryBackend(),
                                     config=SimpleNamespace(num_ctx=8192, max_output_tokens_limit=4096))

    def tearDown(self):
        self.db.close()
        self.temp.cleanup()

    def test_all_pages_and_coverage(self):
        _, sections = document_sections(self.pdf, "d", "default", max_chars=1500)
        text = "\n".join(sections)
        for page in range(1, 21):
            self.assertIn(f"[PDF:paper.pdf p.{page}]", text)
        self.assertIn("20 of 22", document_coverage(self.pdf, self.doc, "default"))
        self.assertIn("scanned text", document_coverage(self.pdf, self.doc, "default"))

    def test_summary_and_followup_expand(self):
        first = prepare_document_summary(self.state, "Summarize this PDF in detail", "default", [])
        for _ in range(200):
            if self.state.workspace.job(first["id"])["status"] != "running":
                break
            time.sleep(.01)
        events = list(stream_document_summary(self.state, first))
        answer = next(e["answer"] for e in events if e["type"] == "final_answer")
        self.assertIn("20 of 22", answer)
        self.assertIn("Section", answer)
        second = prepare_document_summary(self.state, "Make it longer", "default", [
            {"role": "user", "content": "Summarize this PDF in detail"}])
        self.assertGreater(self.state.workspace.job(second["id"])["target"],
                           self.state.workspace.job(first["id"])["target"])
        for _ in range(200):
            if self.state.workspace.job(second["id"])["status"] != "running":
                break
            time.sleep(.01)

    def test_empty_structured_output_uses_plain_response(self):
        class FallbackBackend(SummaryBackend):
            def generate_structured_answer(self, *args, **kwargs):
                return ""
        store = self.state.workspace
        job = store.create_job("sample", 100, ["[PDF:sample.pdf p.1] A short passage."])
        store.start_job(job, FallbackBackend(), 8192, 4096)
        for _ in range(200):
            if store.job(job)["status"] != "running":
                break
            time.sleep(.01)
        self.assertEqual(store.job(job)["status"], "complete")
        self.assertIn("main process", store.export_markdown(job))

    def test_unrelated_question_does_not_start_job(self):
        self.assertIsNone(prepare_document_summary(self.state, "What is a summary statistic?", "default", []))
        self.assertEqual(self.state.workspace.jobs(), [])


if __name__ == "__main__":
    unittest.main()
