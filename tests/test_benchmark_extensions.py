"""Regression tests for the reproducible benchmark and optional-backend additions."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.metrics import (
    classification_metrics,
    cluster_bootstrap_accuracy,
    paired_bootstrap_accuracy,
    retrieval_metrics,
)
from src.decomposer import DecomposedQuery
from eval.run_eval import (
    _append_jsonl_checkpoint,
    _process_memory_snapshot,
    _read_jsonl_checkpoint,
)
from src.llm_client import MockLLMClient
from src.pipeline import BM25RAGBaseline, LLMOnlyBaseline
from src.retriever import HybridDualPolarityRetriever, LegalChunk
from src.verifier import BlackBoxConstraintVerifier


class CountingMockBackend(MockLLMClient):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.embed_calls = 0
        self.chat_calls = 0

    def embed(self, texts):
        self.embed_calls += 1
        return super().embed(texts)

    def chat(self, *args, **kwargs):
        self.chat_calls += 1
        return super().chat(*args, **kwargs)


class TestBenchmarkExtensions(unittest.TestCase):
    def test_embedding_cache_invalidates_when_text_changes_under_same_chunk_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            backend = CountingMockBackend(embed_dim=16)
            cache_path = Path(tmpdir) / "embeddings.json"
            first = LegalChunk(
                "stable-id",
                "A1",
                "Orbit treaty",
                "rule",
                "A lunar treaty governs orbital debris.",
            )
            HybridDualPolarityRetriever([first], backend, cache_path=str(cache_path))
            first_hash = json.loads(cache_path.read_text(encoding="utf-8"))[
                "corpus_sha256"
            ]

            changed = LegalChunk(
                "stable-id",
                "A1",
                "Orbit treaty",
                "rule",
                "A lunar treaty governs moon landings.",
            )
            HybridDualPolarityRetriever([changed], backend, cache_path=str(cache_path))
            saved = json.loads(cache_path.read_text(encoding="utf-8"))

            self.assertEqual(backend.embed_calls, 2)
            self.assertEqual(saved["schema_version"], 2)
            self.assertNotEqual(saved["corpus_sha256"], first_hash)
            self.assertEqual(list(cache_path.parent.glob("*.tmp")), [])

    def test_invalid_embedding_cache_is_rebuilt(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "embeddings.json"
            cache_path.write_text(
                json.dumps({"schema_version": 2, "embeddings": None}), encoding="utf-8"
            )
            backend = CountingMockBackend(embed_dim=16)
            chunk = LegalChunk(
                "one", "A1", "Orbit treaty", "rule", "Orbital debris is restricted."
            )

            retriever = HybridDualPolarityRetriever(
                [chunk], backend, cache_path=str(cache_path)
            )

            self.assertEqual(backend.embed_calls, 1)
            self.assertEqual(len(retriever._embeddings), 1)

    def test_bm25_baseline_uses_sparse_ranking_without_query_embedding(self):
        backend = CountingMockBackend(embed_dim=16)
        chunks = [
            LegalChunk(
                "target",
                "A1",
                "Lunar orbital treaty",
                "rule",
                "Lunar orbital debris must be registered.",
            ),
            LegalChunk(
                "other",
                "A2",
                "Coastal fishing license",
                "rule",
                "Coastal fishing permits last one year.",
            ),
        ]
        retriever = HybridDualPolarityRetriever(chunks, backend)
        corpus_embed_calls = backend.embed_calls
        result = BM25RAGBaseline(retriever, backend).run(
            "lunar orbital debris registration"
        )

        self.assertEqual([item for item in result.evidence_ids], ["target"])
        self.assertEqual(backend.embed_calls, corpus_embed_calls)
        self.assertGreater(result.max_retrieval_score, 0)

    def test_llm_only_baseline_has_no_retrieved_evidence(self):
        backend = CountingMockBackend()
        result = LLMOnlyBaseline(backend).run(
            "Explain lunar orbital debris registration."
        )

        self.assertEqual(result.system_name, "LLMOnly")
        self.assertEqual(result.evidence_ids, [])
        self.assertEqual(backend.chat_calls, 1)

    def test_classification_and_retrieval_metrics_report_annotation_denominators(self):
        rows = [
            {
                "expected_decision": "ANSWER",
                "decision": "ANSWER",
                "id": "a",
                "candidate_ids": ["wrong", "right"],
            },
            {
                "expected_decision": "ABSTAIN",
                "decision": "ANSWER",
                "id": "b",
                "candidate_ids": [],
            },
        ]
        metrics = classification_metrics(rows)
        retrieval = retrieval_metrics(
            rows,
            {
                "a": {"supporting_evidence": ["right"]},
                "b": {"supporting_evidence": []},
            },
            k_values=(1, 2),
        )

        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["confusion_matrix"]["ABSTAIN"]["ANSWER"], 1)
        self.assertEqual(retrieval["annotated_queries"], 1)
        self.assertEqual(retrieval["unlabeled_queries_excluded"], 1)
        self.assertEqual(retrieval["metrics"]["@1"]["recall"], 0.0)
        self.assertEqual(retrieval["metrics"]["@2"]["recall"], 1.0)

    def test_bootstrap_resamples_pair_groups_and_is_seeded(self):
        left = [
            {"id": "a", "decision": "ANSWER", "expected_decision": "ANSWER"},
            {"id": "b", "decision": "ANSWER", "expected_decision": "ANSWER"},
        ]
        right = [
            {"id": "a", "decision": "ANSWER", "expected_decision": "ANSWER"},
            {"id": "b", "decision": "ABSTAIN", "expected_decision": "ANSWER"},
        ]
        cases = {"a": {"pair_id": "pair-1"}, "b": {"pair_id": "pair-1"}}

        first = paired_bootstrap_accuracy(left, right, cases, seed=19, repetitions=200)
        second = paired_bootstrap_accuracy(left, right, cases, seed=19, repetitions=200)

        self.assertEqual(first, second)
        self.assertEqual(first["n_resampled_groups"], 1)
        self.assertEqual(first["difference"], 0.5)

        accuracy = cluster_bootstrap_accuracy(left, cases, seed=19, repetitions=200)
        self.assertEqual(accuracy["n_queries"], 2)
        self.assertEqual(accuracy["n_resampled_groups"], 1)
        self.assertEqual(accuracy["ci95"], [1.0, 1.0])

    def test_checkpoint_resume_recovers_an_unterminated_last_record(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "results.jsonl"
            original = {"id": "case-1", "answer": "finished", "run_fingerprint": "abc"}
            partial = {"id": "case-2", "answer": "new", "run_fingerprint": "abc"}
            _append_jsonl_checkpoint(checkpoint, original)
            good_bytes = checkpoint.read_bytes()
            with checkpoint.open("ab") as stream:
                stream.write(b'{"id":"case-2","answer":')

            recovered = _read_jsonl_checkpoint(checkpoint)
            self.assertEqual(recovered, [original])
            self.assertEqual(checkpoint.read_bytes(), good_bytes)

            _append_jsonl_checkpoint(checkpoint, partial)
            self.assertEqual(_read_jsonl_checkpoint(checkpoint), [original, partial])

    def test_process_memory_snapshot_has_a_platform_supported_measure(self):
        memory = _process_memory_snapshot()

        self.assertIsNotNone(memory["current_rss_bytes"] or memory["peak_rss_bytes"])

    def test_coverage_ablation_bypasses_only_coverage_gate(self):
        backend = MockLLMClient(
            chat_handler=lambda *_: json.dumps(
                {
                    "corpus_covers_question": False,
                    "checks": [
                        {
                            "presupposition": "The treaty has no exceptions.",
                            "status": "CONTRADICTED",
                            "evidence_ids": ["exception"],
                            "reason": "The exception passage contradicts the premise.",
                        }
                    ],
                }
            )
        )
        query = DecomposedQuery(
            original_query="The treaty has no exceptions, correct?",
            core_question="Does the treaty have exceptions?",
            search_keywords="treaty exceptions",
            presuppositions=["The treaty has no exceptions."],
            support_queries=["treaty exceptions"],
            falsify_queries=["treaty exceptions"],
        )
        chunk = LegalChunk(
            "exception",
            "A1",
            "Exception",
            "exception",
            "The treaty includes an exception.",
        )
        from src.retriever import RetrievedEvidence

        evidence = [RetrievedEvidence(chunk, 0.001, "support")]
        verifier = BlackBoxConstraintVerifier(backend, min_retrieval_score=0.015)

        full = verifier.verify(query, evidence)
        ablated = verifier.verify(query, evidence, enforce_coverage=False)

        self.assertEqual(full.decision, "ABSTAIN")
        self.assertFalse(full.checks)
        self.assertEqual(ablated.decision, "REFUTE_PREMISE")
        self.assertFalse(ablated.corpus_covers_question)

    @unittest.skipIf(
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None,
        "This regression is specifically for an environment without the optional HF dependencies.",
    )
    def test_transformers_backend_reports_missing_optional_dependencies(self):
        from src.backends.transformers_backend import TransformersBackend

        with self.assertRaisesRegex(
            RuntimeError, "needs PyTorch and Hugging Face Transformers"
        ):
            TransformersBackend(
                chat_model="not-downloaded", embed_model="not-downloaded"
            )


if __name__ == "__main__":
    unittest.main()
