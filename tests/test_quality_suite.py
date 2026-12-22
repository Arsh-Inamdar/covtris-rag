import unittest
import tempfile
from pathlib import Path

from benchmarks.quality_suite import (
    CASES,
    PASSAGES,
    citation_recall,
    load_checkpoint,
    summarize,
    term_coverage,
)


class QualitySuiteTests(unittest.TestCase):
    def test_resume_preserves_incomplete_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            path.write_text('{"id":"first"}\n{"id":', encoding="utf-8")
            self.assertEqual(load_checkpoint(path), [{"id": "first"}])
            self.assertEqual(path.read_text(encoding="utf-8"), '{"id":"first"}\n')
            self.assertIn(
                '{"id":',
                path.with_suffix(".incomplete-tail.txt").read_text(encoding="utf-8"),
            )

    def test_fixture_ids_are_unique_and_resolve(self):
        passage_ids = {p[0] for p in PASSAGES}
        self.assertEqual(len(passage_ids), len(PASSAGES))
        self.assertEqual(len({c.id for c in CASES}), len(CASES))
        for case in CASES:
            self.assertTrue(set(case.relevant) <= passage_ids)

    def test_term_coverage_accepts_number_variants(self):
        self.assertEqual(term_coverage("2 staff for 3 months", ("two", "three")), 1.0)
        self.assertIsNone(term_coverage("No answer", ()))

    def test_citation_recall_requires_explicit_ids(self):
        self.assertEqual(
            citation_recall("A [garden | Garden study].", ("garden", "library")), 0.5
        )
        self.assertEqual(citation_recall("The garden is green.", ("garden",)), 0.0)

    def test_summary_uses_explicit_denominators(self):
        result = summarize(
            [
                {
                    "retrieval_recall": 1.0,
                    "term_coverage": 0.5,
                    "decision_correct": True,
                    "elapsed_seconds": 2,
                },
                {
                    "retrieval_recall": None,
                    "term_coverage": None,
                    "decision_correct": False,
                    "elapsed_seconds": 4,
                },
                {"error": "example", "elapsed_seconds": 1},
            ]
        )
        self.assertEqual(result["retrieval_recall_n"], 1)
        self.assertEqual(result["decision_accuracy"], 0.5)
        self.assertEqual(result["errors"], 1)


if __name__ == "__main__":
    unittest.main()
