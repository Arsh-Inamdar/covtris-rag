"""HTTP integration checks using a temporary local workspace and mock model."""
import json
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from src.config import LegalRAGConfig
from src.web_ui import AppState, _COVTRISHTTPServer, make_handler


class WorkspaceHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        settings = dict(folder=str(root), name="Test", context_tokens=8192,
                        output_tokens=4096, web_enabled=False)
        with patch("src.web_ui.load_settings", return_value=settings):
            cls.state = AppState("mock", LegalRAGConfig(
                num_ctx=8192, max_num_ctx_limit=8192, max_output_tokens_limit=4096,
                enable_web_fallback=False, vector_db_backend="sqlite", pdf_db_path=str(root / "pdf.db"),
                chat_db_path=str(root / "chat.db"), qdrant_path=str(root / "qdrant")))
        cls.state.settings_path = root / "settings.json"
        cls.server = _COVTRISHTTPServer(("127.0.0.1", 0), make_handler(cls.state))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = "http://127.0.0.1:" + str(cls.server.server_port)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
        cls.state.close()
        cls.tmp.cleanup()

    def request(self, path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(self.base + path, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as response:
            return response.read()

    def test_workspace_and_chat_commands(self):
        self.assertEqual(json.loads(self.request("/api/workspace"))["settings"]["name"], "Test")
        stream = self.request("/api/chat/stream", {"query": "Create a goal to build a garden",
                              "conversation_id": "test", "assistant_fallback": True}).decode()
        self.assertIn("Goal created", stream)
        self.assertIn("build a garden", self.request("/api/goals").decode())
        response = json.loads(self.request("/api/query", {"query": "Show my goals"}))
        self.assertIn("build a garden", response["answer"])
        advice = json.loads(self.request("/api/query", {
            "query": "How can I make workspace settings better for answers?"}))
        self.assertIn("8,192", advice["answer"])
        self.assertIn("4,096", advice["answer"])
        self.assertIn("Web search by default:** **Off**", advice["answer"])

    def test_search_saved_message_content(self):
        self.request("/api/query", {"query": "Create a goal to observe a silver telescope",
                                   "conversation_id": "search-test"})
        result = json.loads(self.request("/api/conversations/search?q=silver%20telescope"))
        self.assertTrue(result["conversations"])

    def test_document_job_and_exports(self):
        doc = self.state.pdf_store.ingest_text("notes.txt", "Garden soil contains organic matter.")
        result = json.loads(self.request("/api/jobs", {"action": "create", "doc_id": doc.doc_id, "target": 500}))
        for _ in range(100):
            jobs = json.loads(self.request("/api/jobs"))["jobs"]
            job = next(j for j in jobs if j["id"] == result["id"])
            if job["status"] != "running":
                break
            time.sleep(.03)
        self.assertEqual(job["status"], "complete", job)
        content = self.request("/api/jobs/" + result["id"] + "/download?format=docx")
        self.assertTrue(content.startswith(b"PK"))
        self.assertTrue(self.request("/api/export", {"text": "# Test\nExample", "format": "pdf"}).startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
