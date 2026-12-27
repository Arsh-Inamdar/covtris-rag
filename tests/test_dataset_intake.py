import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.dataset_intake import inspect_dataset

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "research-intake"


class DatasetIntakeTests(unittest.TestCase):
    def test_example_has_separate_groups(self):
        summary = inspect_dataset(EXAMPLE / "corpus.json", EXAMPLE / "cases.json")
        self.assertEqual(summary["cross_split_groups"], 0)
        self.assertEqual(summary["splits"], {"val": 3, "test": 3})

    def test_rejects_cross_split_group_and_missing_reference(self):
        cases = json.loads((EXAMPLE / "cases.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cases.json"
            cases[0]["pair_id"] = cases[3]["pair_id"]
            path.write_text(json.dumps(cases), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cross the split"):
                inspect_dataset(EXAMPLE / "corpus.json", path)
            cases[0]["pair_id"] = None
            cases[0]["supporting_evidence"] = ["missing"]
            path.write_text(json.dumps(cases), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "existing corpus"):
                inspect_dataset(EXAMPLE / "corpus.json", path)


if __name__ == "__main__":
    unittest.main()
