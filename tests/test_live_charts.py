import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

from src.live_charts import CHART_API, is_broad_game_trend, steam_game_chart
from src.pipeline import COVTRISRAG, _link_web_citations, _trim_live_source_commentary


class LiveChartTests(unittest.TestCase):
    now = datetime(2026, 12, 22, tzinfo=timezone.utc)

    def fetch(self, url, timeout):
        if url == CHART_API:
            return {"response": {"rollup_date": int((self.now - timedelta(days=1)).timestamp()),
                                 "ranks": [{"rank": 2, "appid": 22, "last_week_rank": 5},
                                           {"rank": 1, "appid": 11, "last_week_rank": 1}]}}
        appid = "22" if "appids=22" in url else "11"
        return {appid: {"data": {"type": "game", "name": "Game " + appid,
                                 "categories": [{"description": "Online Co-op"}]}}}

    def test_scope(self):
        self.assertTrue(is_broad_game_trend("What online games are currently trending in 2026?", self.now))
        for query in ("What games were trending in 2024?", "What Xbox games are trending now?",
                      "What racing games are trending now?", "What top 20 games are trending now?"):
            self.assertFalse(is_broad_game_trend(query, self.now))

    def test_chart_preserves_date_scope_and_rank(self):
        answer, evidence, urls = steam_game_chart(self.now, self.fetch)
        self.assertIn("December 21, 2026", answer)
        self.assertIn("Game 22", answer)
        self.assertIn("previously #5", answer)
        self.assertNotIn("Game 11", answer)
        self.assertIn("Steam's chart only", answer)
        self.assertIn(evidence[0].chunk.chunk_id, urls)
        popular, _, _ = steam_game_chart(self.now, self.fetch, prefer_rising=False, limit=1)
        self.assertIn("Game 11", popular)
        self.assertNotIn("Game 22", popular)

    def test_stale_or_unavailable_chart_is_not_answered(self):
        self.assertIsNone(steam_game_chart(self.now, lambda *_: {
            "response": {"rollup_date": 1, "ranks": []}}))
        def unavailable(*_):
            raise OSError("offline")
        self.assertIsNone(steam_game_chart(self.now, unavailable))

    def test_pipeline_respects_web_setting_and_injected_search(self):
        chart = steam_game_chart(self.now, self.fetch)
        model = Mock()
        rag = COVTRISRAG(Mock(), model)
        with patch("src.pipeline.steam_game_chart", return_value=chart) as fetch:
            events = list(rag.run_stream("What online games are currently trending?", use_web_fallback=True))
            self.assertEqual(next(e for e in events if e["type"] == "done")["source_tier"], "web_fallback")
            self.assertIn("Game 22", next(e for e in events if e["type"] == "final_answer")["answer"])
            fetch.assert_called_once()
        self.assertFalse(model.mock_calls)
        custom = COVTRISRAG(Mock(), Mock(), web_fallback=Mock())
        self.assertFalse(custom.use_default_web_sources)

    def test_web_citations_and_trailing_commentary(self):
        _, evidence, urls = steam_game_chart(self.now, self.fetch)
        text = "The chart changed [steam_most_played]."
        linked = _link_web_citations(text, evidence, urls)
        self.assertIn("https://store.steampowered.com/charts/mostplayed", linked)
        self.assertEqual(
            _trim_live_source_commentary("The answer is Example. This information can be found in [web_1]."),
            "The answer is Example.",
        )


if __name__ == "__main__":
    unittest.main()
