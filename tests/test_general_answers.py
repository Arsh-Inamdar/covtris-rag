import unittest
from unittest.mock import Mock

from src.conversation_context import (
    is_social_message, resolve_request_with_history,
)
from src.pipeline import COVTRISRAG, _answer_needs_completion, _has_topic_support, _repair_common_formula_errors, _clean_final_candidate
from src.quick_answers import is_identity_question, try_calculate
from src.retriever import LegalChunk, RetrievedEvidence


class GeneralAnswerTests(unittest.TestCase):
    def test_greetings_and_identity(self):
        self.assertTrue(is_social_message("hi whats up"))
        self.assertTrue(is_identity_question("ok can you tell me your name?"))
        self.assertFalse(is_identity_question("what is Newton's name?"))

    def test_arithmetic(self):
        self.assertIn("4", try_calculate("what 20478 divided by 468 then the answer multiplied by 2 and then the answers 5 percent"))
        self.assertEqual(try_calculate("what is 25 percent of 80?"), "25 /100 * 80 = 20.")
        self.assertIn("14", try_calculate("calculate 2 + 3 * 4"))
        self.assertIsNone(try_calculate("calculate 1 / 0"))
        self.assertIsNone(try_calculate("calculate 2 ** 99999"))
        self.assertIsNone(try_calculate("what is 2 + open('file')"))

    def test_followup_and_repair(self):
        history = [
            {"role": "user", "content": "What are Newton's three laws?"},
            {"role": "assistant", "content": "The first law is inertia."},
        ]
        followup = "define all three laws with an example and explain each one"
        resolved = resolve_request_with_history(followup, history)
        self.assertIn("Newton", resolved)
        self.assertIn(followup, resolved)
        history.append({"role": "user", "content": followup})
        self.assertIn("Newton", resolve_request_with_history("why did you stop responding?", history))
        self.assertIsNone(resolve_request_with_history("What is a rainbow?", history))

    def test_topic_and_completion(self):
        item = RetrievedEvidence(LegalChunk("a", "1", "Garden", "rule", "Compost helps garden soil."), 0.5, "support", 0.4)
        self.assertFalse(_has_topic_support("Define all three Newton laws", item))
        self.assertTrue(_has_topic_support("How does compost help soil?", item))
        self.assertTrue(_answer_needs_completion("Explain all three laws", "1. First law.\n2. Second law."))
        self.assertFalse(_answer_needs_completion("Explain all three laws", "1. First law.\n2. Second law.\n3. Third law."))
        self.assertTrue(_answer_needs_completion("Explain", "It depends on the"))

    def test_live_drafting_notes_removed(self):
        draft = (
            "Need to phrase it clearly. They want examples for each one.\n\n"
            "Better double-check examples. No markdown per instructions.\n\n"
            "**First Law**\nAn object maintains its velocity without a net force."
        )
        cleaned = _clean_final_candidate(draft)
        self.assertTrue(cleaned.startswith("**First Law**"))
        self.assertNotIn("double-check", cleaned)

    def test_requested_examples_are_checked(self):
        self.assertTrue(_answer_needs_completion("Explain each with examples", "1. Focus on customers."))
        self.assertFalse(_answer_needs_completion("Explain each with examples", "Example: a shop asks for feedback."))

    def test_observed_formula_error(self):
        self.assertEqual(
            _repair_common_formula_errors("Explain Newton's second law", "Acceleration is Δv = F_net / m."),
            "Acceleration is a = F_net / m.",
        )
        self.assertEqual(_repair_common_formula_errors("Other topic", "Δv = F / m"), "Δv = F / m")

    def test_direct_routes_do_not_call_model_or_retriever(self):
        model = Mock()
        model.chat_model = "qwen3:4b"
        retriever = Mock()
        rag = COVTRISRAG(retriever, model)
        for question, expected in [("what is your name?", "COVTRIS"), ("calculate 6 * 7", "42")]:
            events = list(rag.run_stream(question, assistant_fallback=True))
            answer = next(event["answer"] for event in events if event["type"] == "final_answer")
            self.assertIn(expected, answer)
        self.assertFalse(model.mock_calls)
        self.assertFalse(retriever.mock_calls)


if __name__ == "__main__":
    unittest.main()
