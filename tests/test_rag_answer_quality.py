"""Focused checks for ordinary retrieval questions and final-answer handling."""

import unittest

from src.decomposer import PresuppositionDecomposer
from src.conversation_context import answer_exact_history_query
from src.pipeline import (
    _annotate_missing_local_citations,
    _buffer_answer,
    _clean_final_candidate,
    _looks_like_no_coverage_answer,
    _normalize_local_citations,
    _repair_numeric_grouping,
)
from src.retriever import LegalChunk, RetrievedEvidence


class StructuredBackend:
    def generate_structured_answer(self, system_prompt, user_prompt, **options):
        return "BM25 matches exact terms. Dense retrieval finds paraphrases."


class AnswerQualityTests(unittest.TestCase):
    def test_annotation_rejects_unknown_ids(self):
        evidence = [
            RetrievedEvidence(
                LegalChunk(
                    "garden", "A", "Garden", "rule", "Compost plots retained water."
                ),
                1,
                "support",
            )
        ]

        class Selector:
            def generate_structured_answer(self):
                pass

            def chat(self, **kwargs):
                return '{"source_id":"other"}'

        answer = "Compost plots retained water."
        self.assertEqual(
            _annotate_missing_local_citations(Selector(), answer, evidence), answer
        )

        class ValidSelector(Selector):
            def chat(self, **kwargs):
                return '{"source_id":"garden"}'

        self.assertEqual(
            _annotate_missing_local_citations(ValidSelector(), answer, evidence),
            "Compost plots retained water [garden].",
        )

    def test_numeric_group_repair_requires_unique_context_match(self):
        self.assertEqual(
            _repair_numeric_grouping("Scale 1:50,00.", "A 1:50,000 map."),
            "Scale 1:50,000.",
        )
        self.assertEqual(
            _repair_numeric_grouping("Scale 1:50,00.", "1:50,000 or 1:50,001."),
            "Scale 1:50,00.",
        )

    def test_multipart_question_keeps_each_question(self):
        decomposer = PresuppositionDecomposer(None)
        query = "Why combine BM25 and dense retrieval? What does each retrieve well?"
        result = decomposer.fast_decompose_if_simple(query)
        self.assertIsNotNone(result)
        self.assertEqual(result.support_queries[0], query)
        self.assertIn("What does each retrieve well?", result.support_queries)

    def test_structured_answer_is_returned(self):
        answer = _buffer_answer(
            StructuredBackend(), "Answer clearly", "Explain retrieval", 900, 4096
        )
        self.assertEqual(
            answer, "BM25 matches exact terms. Dense retrieval finds paraphrases."
        )

    def test_planning_before_answer_is_removed(self):
        draft = (
            "Next, [other] provides context, but this seems more general.\n\n"
            "Important: Must cite exactly with the source identifier.\n\n"
            "**Why combine them?**\n\nBM25 matches terms and dense retrieval finds paraphrases."
        )
        self.assertEqual(
            _clean_final_candidate(draft),
            "**Why combine them?**\n\nBM25 matches terms and dense retrieval finds paraphrases.",
        )

    def test_history_distinguishes_messages_and_requests(self):
        history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "Summarize the uploaded documents."},
        ]
        self.assertIn(
            "Summarize the uploaded documents.",
            answer_exact_history_query("What was my second message?", history),
        )
        self.assertIn(
            "1 earlier substantive request",
            answer_exact_history_query("What was my second question?", history),
        )

    def test_missing_requested_information_is_not_a_grounded_answer(self):
        self.assertTrue(
            _looks_like_no_coverage_answer(
                "The retrieved evidence does not contain any information about weekend trains. "
                "The weekday timetable is available."
            )
        )
        self.assertFalse(
            _looks_like_no_coverage_answer(
                "The weekday train leaves Elm Station at 08:10."
            )
        )

    def test_only_known_local_citations_are_shortened(self):
        evidence = [
            RetrievedEvidence(
                LegalChunk("garden", "A", "Garden", "rule", "Text"), 1, "support"
            )
        ]
        self.assertEqual(
            _normalize_local_citations(
                "Fact [garden | Garden]. Other [unknown | Label].", evidence
            ),
            "Fact [garden]. Other [unknown | Label].",
        )


if __name__ == "__main__":
    unittest.main()
