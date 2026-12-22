"""Offline checks for workspace persistence, exports and document jobs."""
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.document_export import export_document
from src.document_jobs import document_sections
from src.web_ui import workspace_reply
from src.workspace import WorkspaceStore, load_settings, save_settings


class Backend:
    chat_model = "test-model"

    def chat(self, system_prompt, user_prompt, **kwargs):
        if "actionable milestones" in system_prompt:
            return "1. Plan\n2. Build\n3. Review"
        return "The section describes the process [PDF:notes.txt p.1]."


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = WorkspaceStore(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_settings_round_trip_and_limits(self):
        path = self.root / "settings.json"
        settings = save_settings(path, {"folder": str(self.root / "files"), "name": "Lab",
                                        "context_tokens": 8192, "output_tokens": 4096})
        self.assertEqual(load_settings(path), settings)
        with self.assertRaises(ValueError):
            save_settings(path, {"folder": "relative", "context_tokens": 8192})
        with self.assertRaises(ValueError):
            save_settings(path, {"folder": str(self.root), "context_tokens": 2048, "output_tokens": 4096})

    def test_goal_commands_persist(self):
        answer = self.store.chat_command("Create a goal to finish the project with 3 milestones", Backend())
        self.assertIn("3 milestones", answer)
        goal = self.store.goals()[0]
        self.assertEqual(len(goal["milestones"]), 3)
        self.assertIn("complete", self.store.chat_command("Mark milestone Build complete"))
        other = WorkspaceStore(self.root)
        self.assertEqual(sum(m["done"] for m in other.goals()[0]["milestones"]), 1)
        self.assertIn("finish the project", other.chat_command("Show my goals"))

    def test_document_job_resume_and_export(self):
        job = self.store.create_job("Notes", 500, ["First section", "Second section"], "reader")
        self.store.require_job_owner(job, "reader")
        with self.assertRaises(ValueError):
            self.store.require_job_owner(job, "other")
        self.store.start_job(job, Backend(), 8192, 4096)
        for _ in range(100):
            if self.store.job(job)["status"] != "running":
                break
            time.sleep(.02)
        self.assertEqual(self.store.job(job)["status"], "complete")
        self.assertEqual(len(self.store.job(job)["parts"]), 2)
        self.assertEqual(self.store.jobs("other"), [])
        text = self.store.export_markdown(job)
        self.assertIn("Section 2", text)
        self.assertTrue(export_document(text, "docx").startswith(b"PK"))
        self.assertTrue(export_document(text, "pdf").startswith(b"%PDF"))
        self.assertIn(b"Notes", export_document(text, "md"))

    def test_workspace_capabilities_and_limits(self):
        state = SimpleNamespace(workspace=self.store, backend=Backend(),
                                config=SimpleNamespace(chat_model="test-model",
                                                       max_output_tokens_limit=4096, num_ctx=8192))
        self.assertIn("4,096", workspace_reply(state, "What is the maximum token capacity?", "default", []))
        self.assertIn("goals", workspace_reply(state, "What can you do?", "default", []))
        self.assertIsNone(workspace_reply(state, "Explain the water cycle", "default", []))

    def test_document_sections_preserve_page_labels(self):
        import sqlite3
        from contextlib import contextmanager
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE pdf_chunks(doc_id,session_id,page_num,text)")
        db.executemany("INSERT INTO pdf_chunks VALUES (?,?,?,?)",
                       [("d", "default", 1, "First page"), ("d", "default", 2, "Second page")])
        @contextmanager
        def connect():
            yield db
        fake = SimpleNamespace(_connect=connect, list_documents=lambda **kw: [
            SimpleNamespace(doc_id="d", filename="notes.txt")])
        title, sections = document_sections(fake, "d", "default")
        self.assertEqual(title, "notes.txt")
        self.assertIn("[PDF:notes.txt p.2]", sections[0])
        db.close()


if __name__ == "__main__":
    unittest.main()
