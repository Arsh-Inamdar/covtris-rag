"""Regression cases for workspace advice and current-information routing."""
import unittest
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from src.config import LegalRAGConfig
from src.pipeline import (COVTRISRAG, _web_search_query, _answer_needs_completion,
                          _DRAFT_COMMENTARY_RE, _verified_refutation_fallback)
from src.retriever import LegalChunk, RetrievedEvidence
from src.runtime_context import (correction_request, current_role_answer, date_answer,
                                 is_live_request, local_now, relevant_live_source)
from src.workspace_advice import workspace_settings_answer
from src.verifier import reconcile_premise_status, explicit_deadline_conflict
from src.web_fallback import WebFallbackReport


def source(title, text):
    return RetrievedEvidence(LegalChunk("w", "1", title, "rule", text), 0.9, "web_fallback")


class CurrentInformationTests(unittest.TestCase):
    def test_refutation_fallback_keeps_verified_decision_and_answers_uncovered_part(self):
        from src.verifier import PresuppositionCheck, VerificationResult
        check = PresuppositionCheck("The deadline is 24 hours.", "CONTRADICTED",
                                    ["gdpr_art33_1"], "The passage gives 72 hours, not 24 hours.")
        result = VerificationResult("REFUTE_PREMISE", True, [check], .05)
        answer = _verified_refutation_fallback("What fine applies?", result, [])
        self.assertIn("72 hours", answer)
        self.assertIn("not 24 hours [gdpr_art33_1].", answer)
        self.assertIn("can't verify the requested fine amount", answer)

    def test_workspace_setting_examples(self):
        state = SimpleNamespace(config=LegalRAGConfig(num_ctx=8192), workspace_settings={
            "name": "My workspace", "context_tokens": 8192, "output_tokens": 4096, "web_enabled": True},
            backend=SimpleNamespace(chat_model="qwen3:4b"))
        for query in ("how can i make your workspace setting better to get best answers covtris",
                      "i mean the setting of workspace settings context tokens 8192 maximum output tokens 4096"):
            answer = workspace_settings_answer(query, state)
            self.assertIn("8,192", answer)
            self.assertIn("4,096", answer)
            self.assertIn("qwen3:4b", answer)
            self.assertIn("768", answer)
            self.assertIn("does not force a longer answer", answer)
            self.assertNotIn("2,048 maximum output tokens", answer)
        self.assertIsNone(workspace_settings_answer("Explain workspace ergonomics", state))

    def test_workspace_advice_distinguishes_active_and_pending_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps({"name": "New", "context_tokens": 16384}), encoding="utf-8")
            state = SimpleNamespace(
                config=LegalRAGConfig(num_ctx=8192, max_output_tokens_limit=4096),
                workspace_settings={"name": "Active", "folder": directory},
                workspace_folder=Path(directory), settings_path=path,
                backend=SimpleNamespace(chat_model="qwen3:4b"),
            )
            answer = workspace_settings_answer("How should I configure workspace settings?", state)
            self.assertIn(directory, answer)
            self.assertIn("8,192", answer)
            self.assertIn("New settings have been saved", answer)
            self.assertIn("Restart", answer)
            followup = workspace_settings_answer(
                "What about output tokens?", state,
                [{"role": "user", "content": "How should I configure workspace settings?"}],
            )
            self.assertIn("4,096", followup)
            self.assertIsNone(workspace_settings_answer("What are output tokens?", state, []))

    def test_current_officeholder_and_software_version_queries_use_live_web(self):
        self.assertTrue(is_live_request("Who is the current prime minister of Canada?"))
        self.assertTrue(is_live_request("Who is the current CEO of Example Corp?"))
        self.assertTrue(is_live_request("What is the current version of Qdrant?"))
        self.assertTrue(is_live_request("Who is the prime minister of Canada?"))
        self.assertFalse(is_live_request("Who was the first president of Canada?"))
        self.assertFalse(is_live_request("What is the electric current through this resistor?"))

    def test_current_officeholder_requires_relevant_fresh_statement(self):
        query = "Who is the prime minister of Canada?"
        self.assertFalse(relevant_live_source(query, source(
            "Prime minister of Singapore", "The current prime minister of Singapore visited Canada."
        )))
        self.assertFalse(relevant_live_source(query, source(
            "Canada political history", f"The former prime minister of Canada retired in {local_now().year}."
        )))
        self.assertFalse(relevant_live_source(query, source(
            "Prime minister of Canada", "The prime minister of Canada took office in 2015.")))
        self.assertFalse(relevant_live_source(query, source(
            "Deputy Prime Minister of Canada", "The current prime minister of Canada is named in the cabinet list.")))
        self.assertTrue(relevant_live_source(query, source(
            "List of prime ministers of Canada", "The current prime minister of Canada is the incumbent.")))

    def test_current_role_uses_dated_named_source(self):
        now = datetime(2026, 12, 22, tzinfo=timezone.utc)
        query = "Who is the current prime minister of Canada?"
        item = source("Dinner hosted by Canada PM Mark Carney", "Published: Fri, 18 Dec 2026 00:46:56 GMT")
        urls = {"w": "https://example.com/source"}
        answer, evidence, links = current_role_answer(query, [item], urls, now)
        self.assertIn("Mark Carney", answer)
        self.assertIn("December 18, 2026", answer)
        self.assertEqual(evidence, [item])
        self.assertEqual(links, urls)
        old = source("Canada PM Mark Carney", "Published: Fri, 18 Dec 2020 00:46:56 GMT")
        self.assertIsNone(current_role_answer(query, [old], urls, now))
        former = source("Former Canada PM Mark Carney", "Published: Fri, 18 Dec 2026 00:46:56 GMT")
        self.assertIsNone(current_role_answer(query, [former], urls, now))
        conflicting = source("Canada PM Jane Doe", "Published: Fri, 18 Dec 2026 00:46:56 GMT")
        self.assertIsNone(current_role_answer(query, [item, conflicting], urls, now))

    def test_direct_role_does_not_answer_without_named_recent_source(self):
        web = Mock()
        web.search_with_report.return_value = (
            [source("Canada political history", "A former prime minister retired.")], {"w": "https://example.com"},
            WebFallbackReport("Canada", 1, []),
        )
        model = Mock()
        rag = COVTRISRAG(Mock(_idf={}), model, web_fallback=web)
        events = list(rag.run_stream("Who is the current prime minister of Canada?",
                                     use_web_fallback=True, assistant_fallback=True))
        self.assertEqual(next(e for e in events if e["type"] == "done")["decision"], "ABSTAIN")
        self.assertFalse(model.mock_calls)

    def test_local_date_and_followup(self):
        self.assertIn(str(local_now().year), date_answer("What is the current date?"))
        self.assertIsNone(date_answer("What is the date of the tournament?"))
        previous = "what are the online games which are currently trending in 2026"
        self.assertEqual(correction_request("now its 2026 21st december what are you telling",
                         [{"role": "user", "content": previous}]), previous)

    def test_unrelated_and_old_web_results_rejected(self):
        query = f"What online games are currently trending in {local_now().year}?"
        self.assertFalse(relevant_live_source(query, source("MS NOW", "A television news network.")))
        self.assertFalse(relevant_live_source(query, source("Online games", "Popular online games in 2024.")))
        self.assertFalse(relevant_live_source(query, source(
            "List of Roblox games", "The platform had popularity from 2021 through 2026."
        )))
        actual_source_excerpt = (
            "Some Roblox games have millions of monthly active players. 99 Nights in the Forest "
            "had 14.2 million concurrent users at its peak and 26 billion visits as of April 2026. "
            f"In {local_now():%B %Y}, a film director was announced."
        )
        self.assertFalse(relevant_live_source(query, source("List of Roblox games", actual_source_excerpt)))
        self.assertFalse(relevant_live_source(query, source(
            "Best PC games", f"Published: {local_now():%d %b %Y}. The best PC games to play right now."
        )))
        current_ranking = (
            f"On {local_now():%B} 18, {local_now().year}, the top 10 online games were ranked by "
            "concurrent players."
        )
        self.assertTrue(relevant_live_source(query, source("Online game charts", current_ranking)))
        self.assertIn(str(local_now().year), _web_search_query(query, "games"))

    def test_current_trend_with_only_stale_source_abstains(self):
        query = f"What online games are currently trending in {local_now().year}?"
        item = source(
            "List of Roblox games",
            "99 Nights in the Forest had 14.2 million concurrent users at its peak and 26 billion "
            f"visits as of April {local_now().year}. In {local_now():%B %Y}, a film director was announced.",
        )
        web = Mock()
        web.search_with_report.return_value = (
            [item], {}, WebFallbackReport("games", 1, [])
        )
        model = Mock()
        rag = COVTRISRAG(Mock(_idf={}), model, web_fallback=web, enable_decomposition=False)
        events = list(rag.run_stream(query, use_web_fallback=True, assistant_fallback=True))
        done = next(event for event in events if event["type"] == "done")
        final = next(event for event in events if event["type"] == "final_answer")
        self.assertEqual(done["decision"], "ABSTAIN")
        self.assertIn("couldn't verify current information", final["answer"])
        self.assertNotIn("Enable web search", final["answer"])
        self.assertFalse(model.mock_calls)

    def test_no_stale_fallback_when_web_is_off(self):
        model, retriever = Mock(), Mock(_idf={})
        rag = COVTRISRAG(retriever, model, enable_decomposition=False)
        events = list(rag.run_stream("What online games are currently trending in 2026?",
                                     use_web_fallback=False, assistant_fallback=True))
        self.assertEqual(next(e for e in events if e["type"] == "done")["decision"], "ABSTAIN")
        self.assertIn("web search is off", next(e["answer"] for e in events if e["type"] == "final_answer"))
        self.assertFalse(retriever.mock_calls)
        self.assertFalse(model.mock_calls)

    def test_unrelated_web_result_cannot_become_answer(self):
        web = Mock()
        web.search_with_report.return_value = ([source("MS NOW", "A television news network.")], {},
                                                WebFallbackReport("games", 1, []))
        rag = COVTRISRAG(Mock(_idf={}), Mock(), web_fallback=web, enable_decomposition=False)
        events = list(rag.run_stream("What online games are currently trending in 2026?",
                                     use_web_fallback=True, assistant_fallback=True))
        self.assertEqual(next(e for e in events if e["type"] == "done")["decision"], "ABSTAIN")

    def test_planning_and_truncated_answers_are_detected(self):
        self.assertTrue(_DRAFT_COMMENTARY_RE.search("We are given: the question and evidence."))
        self.assertTrue(_answer_needs_completion("Explain", "A detailed explanation. " * 10 + "The final rule applies when a breach"))
        self.assertFalse(_answer_needs_completion("Explain", "A detailed explanation. " * 10 + "The rule applies."))

    def test_explicit_deadline_conflict_requires_matching_topic(self):
        question = "Given that the garden registry mandates reporting every plant breach within 24 hours, what happens next?"
        evidence = [source("Garden registry", "The garden registry requires reporting a plant breach not later than 72 hours.")]
        check = explicit_deadline_conflict(question, evidence)
        self.assertEqual(check.status, "CONTRADICTED")
        self.assertIsNone(explicit_deadline_conflict(question, [source("Other", "The train arrives within 72 hours.")]))
        self.assertIsNone(explicit_deadline_conflict("What happens if a report is filed within 24 hours?", evidence))

    def test_conflicting_deadline_verdict_is_reconciled(self):
        premise = "The controller must report every event within 24 hours."
        reason = "The rule specifies 72 hours, but explicitly excludes low-risk events."
        cited = "The controller must report within 72 hours unless the event is low risk."
        self.assertEqual(reconcile_premise_status("SUPPORTED", premise, reason, cited), "CONTRADICTED")
        self.assertEqual(reconcile_premise_status("SUPPORTED", premise, reason, ""), "SUPPORTED")
        self.assertEqual(reconcile_premise_status("SUPPORTED", premise, "The rule is similar.", cited), "SUPPORTED")

    def test_date_answer_uses_no_model(self):
        model = Mock()
        rag = COVTRISRAG(Mock(), model)
        events = list(rag.run_stream("What is the current date?"))
        self.assertIn(str(local_now().year), next(e["answer"] for e in events if e["type"] == "final_answer"))
        self.assertFalse(model.mock_calls)


if __name__ == "__main__":
    unittest.main()
