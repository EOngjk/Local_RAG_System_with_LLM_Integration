"""Phase 2 unit tests: ChromaDB where-filter builder, RRF fusion, and HybridRetriever."""

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finrag.models import Citation, PassageMatch  # noqa: E402
from finrag.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion  # noqa: E402
from finrag.retrieval.vector_store import _build_where_filter  # noqa: E402
from finrag.tools.fact_store import load_reports  # noqa: E402

DEMO = ROOT / "data" / "demo"


def _match(pid: str, score: float, year: int = 2024) -> PassageMatch:
    return PassageMatch(
        passage_id=pid,
        score=score,
        text=f"Sample passage {pid}",
        citation=Citation(
            source_id=f"src-{year}",
            title=f"Report {year}",
            year=year,
            page=10,
            locator="MD&A",
            source_label="Test",
        ),
    )


class Phase2Tests(unittest.TestCase):
    def test_where_filter_handles_zero_one_and_multiple_clauses(self) -> None:
        self.assertIsNone(_build_where_filter())
        self.assertEqual(_build_where_filter(year=2024), {"year": 2024})
        self.assertEqual(
            _build_where_filter(year=2024, ticker="hsbc"),
            {"$and": [{"year": 2024}, {"ticker": "HSBC"}]},
        )

    def test_rrf_boosts_passage_ranked_high_in_both_lists(self) -> None:
        bm25_hits = [_match("p-only-bm25", 15.0), _match("p-both", 12.0)]
        dense_hits = [_match("p-only-dense", 0.90), _match("p-both", 0.85)]

        fused = reciprocal_rank_fusion([bm25_hits, dense_hits], k=60)
        # p-both appears in BOTH lists, so its combined RRF score must beat single-list #1s
        self.assertEqual(fused[0].passage_id, "p-both")
        self.assertEqual(len(fused), 3)

    def test_hybrid_retriever_fuses_bm25_and_dense_without_network(self) -> None:
        reports = load_reports(DEMO / "synthetic_annual_reports.json")
        fake_vs = mock.MagicMock()
        fake_vs.search_dense.return_value = (_match("2024-revenue-drivers", 0.88, year=2024),)

        hr = HybridRetriever(reports=reports, vector_store=fake_vs)
        hits = hr.search(
            "What drove revenue growth and fee income?",
            top_k=2,
            year=2024,
            use_reranker=False,
        )

        self.assertTrue(hits)
        self.assertEqual(hits[0].passage_id, "2024-revenue-drivers")
        fake_vs.search_dense.assert_called_once()


if __name__ == "__main__":
    unittest.main()