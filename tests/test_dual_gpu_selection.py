import json
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from benchmarks.dual_gpu import build_commands
from eval.run_eval import select_stratified_cases


class DualGpuSelectionTests(unittest.TestCase):
    def test_worker_commands_share_selection(self):
        args = SimpleNamespace(
            mode="mock",
            split="test",
            num_ctx=4096,
            seed=42,
            domains="a,b",
            stratified_limit=48,
            limit=1,
            deadline=150,
            resume=False,
        )
        commands = build_commands(args, Path("output"))
        for command in commands:
            self.assertEqual(command[command.index("--domains") + 1], "a,b")
            self.assertEqual(command[command.index("--stratified-limit") + 1], "48")
            self.assertNotIn("--limit", command)

    def test_default_test_sample_is_balanced(self):
        path = Path(__file__).resolve().parents[1] / "data" / "eval_v2.json"
        domains = {"legal", "clinical", "finance", "science"}
        cases = [
            c
            for c in json.loads(path.read_text(encoding="utf-8"))
            if c["split"] == "test" and c["domain"] in domains
        ]
        selected = select_stratified_cases(cases, 48)
        self.assertEqual(len(selected), 48)
        counts = Counter((c["domain"], c["category"]) for c in selected)
        self.assertEqual(len(counts), 12)
        self.assertEqual(set(counts.values()), {4})


if __name__ == "__main__":
    unittest.main()
