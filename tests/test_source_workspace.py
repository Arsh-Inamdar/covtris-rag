"""Focused checks for source selection and workspace search."""
import unittest
from unittest.mock import Mock

from src.pipeline import COVTRISRAG, _cite_web_list_items, _is_explicit_web_query, _web_search_query
from src.retriever import LegalChunk, RetrievedEvidence
from src.web_excerpts import _Blocks


class SourceSelectionTests(unittest.TestCase):
    def test_explicit_web_query(self):
        query = "I want you to search on web for quality management principles and explain them with examples"
        self.assertTrue(_is_explicit_web_query(query))
        self.assertEqual(_web_search_query(query, "fallback"), "quality management principles")

    def test_disabled_web_is_reported(self):
        model, retriever = Mock(), Mock()
        rag = COVTRISRAG(retriever, model)
        events = list(rag.run_stream("Search the web for garden compost", use_web_fallback=False,
                                     assistant_fallback=True))
        answer = next(e["answer"] for e in events if e["type"] == "final_answer")
        self.assertIn("disabled", answer)
        self.assertFalse(retriever.mock_calls)

    def test_cites_only_matching_list_labels(self):
        item = RetrievedEvidence(LegalChunk("web_1", "Web", "Guide", "web", "Customer focus is a principle."), 1, "web_fallback")
        result = _cite_web_list_items("1. Customer focus: Listen.\\n2. Other topic: Example.", [item])
        self.assertIn("Customer focus [web_1]", result)
        self.assertNotIn("Other topic [web_1]", result)

    def test_page_blocks(self):
        parser = _Blocks()
        parser.feed("<header>Header</header><h2>Garden principles</h2><p>Compost improves soil quality.</p>")
        self.assertEqual(len(parser.blocks), 2)
        self.assertIn("Compost", parser.blocks[1])


if __name__ == "__main__":
    unittest.main()
