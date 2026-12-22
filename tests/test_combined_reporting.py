import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.combined_reporting import write_combined_research


class CombinedReportingTests(unittest.TestCase):
    def test_combines_workers_and_preserves_paired_comparisons(self):
        cases = [
            {"id": "a", "pair_id": "group", "supporting_evidence": ["e1"]},
            {"id": "b", "pair_id": "group", "supporting_evidence": []},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for worker, system in enumerate(("B1-BM25", "P1-COVTRIS-RAG")):
                folder = root / f"worker_{worker}"
                folder.mkdir()
                rows = [
                    {
                        "system": system,
                        "id": case["id"],
                        "expected_decision": expected,
                        "decision": expected,
                        "category": category,
                        "domain": "test",
                        "candidate_ids": ["e1"],
                        "latency_ms": 100,
                    }
                    for case, expected, category in zip(
                        cases,
                        ("ANSWER", "ABSTAIN"),
                        ("grounded_valid", "low_coverage_abstain"),
                    )
                ]
                (folder / "results.jsonl").write_text(
                    chr(10).join(map(json.dumps, rows)) + chr(10), encoding="utf-8"
                )
            result = write_combined_research(root, cases, seed=42)
            self.assertFalse(result["partial_run"])
            self.assertEqual(len(result["systems"]), 2)
            self.assertEqual(
                result["paired_accuracy_bootstrap"]["P1-COVTRIS-RAG - B1-BM25"][
                    "n_paired_queries"
                ],
                2,
            )
            for name in (
                "combined_confusion_matrices.csv",
                "combined_results.tex",
                "combined_paired_comparisons.csv",
            ):
                self.assertTrue((root / name).is_file())
            self.assertTrue((root / "plots" / "policy_accuracy.svg").is_file())

    def test_rejects_duplicate_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for worker in range(2):
                folder = root / f"worker_{worker}"
                folder.mkdir()
                (folder / "results.jsonl").write_text(
                    json.dumps({"system": "same", "id": "a"}) + chr(10),
                    encoding="utf-8",
                )
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                write_combined_research(root, [{"id": "a"}], seed=42)


if __name__ == "__main__":
    unittest.main()
