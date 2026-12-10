"""Phase 4 unit tests: LangGraph Planner, CRAG retry loop, and safe abstention."""

import sys
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

from langchain_core.runnables import RunnableLambda

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finrag.agent.graph import run_agent
from finrag.agent.state import (
    MetricRequest,
    QueryPlan,
    RetrievalGrade,
    RewrittenQuery,
)
from finrag.config import Settings
from finrag.generation.synthesizer import GroundedResponse
from finrag.models import (
    AnnualReport,
    Citation,
    NarrativePassage,
    PassageMatch,
    ReportFact,
)


class _FakeStructuredLLM:
    """Routes `with_structured_output(Schema)` to deterministic scripted outputs."""

    def __init__(self, handlers: dict) -> None:
        self._handlers = handlers

    def with_structured_output(self, schema):
        handler = self._handlers[schema]
        return RunnableLambda(lambda _inp: handler())


def _bank_reports():
    hsbc = AnnualReport(
        id="hsbc-20f-2025",
        issuer="HSBC Holdings plc",
        ticker="HSBC",
        filing_type="Form 20-F",
        accounting_standard="IFRS",
        title="HSBC 2025",
        year=2025,
        currency="USD",
        scale="million",
        source_label="Test",
        source_url=None,
        facts={
            "revenue": ReportFact(
                "revenue", "Revenue", Decimal("65000.00"), "USD million", 1, "XBRL"
            ),
            "net_profit": ReportFact(
                "net_profit", "Profit", Decimal("20000.00"), "USD million", 1, "XBRL"
            ),
            "total_equity": ReportFact(
                "total_equity", "Equity", Decimal("200000.00"), "USD million", 1, "XBRL"
            ),
        },
        passages=(
            NarrativePassage(
                "hsbc-2025-p10-c0", "Risk", 10, "Expected credit losses rose modestly."
            ),
        ),
    )
    jpm = AnnualReport(
        id="jpm-10k-2025",
        issuer="JPMorgan Chase & Co.",
        ticker="JPM",
        filing_type="Form 10-K",
        accounting_standard="US-GAAP",
        title="JPM 2025",
        year=2025,
        currency="USD",
        scale="million",
        source_label="Test",
        source_url=None,
        facts={
            "revenue": ReportFact(
                "revenue", "Revenue", Decimal("180000.00"), "USD million", 1, "XBRL"
            ),
            "net_profit": ReportFact(
                "net_profit", "Profit", Decimal("54000.00"), "USD million", 1, "XBRL"
            ),
            "total_equity": ReportFact(
                "total_equity", "Equity", Decimal("360000.00"), "USD million", 1, "XBRL"
            ),
        },
        passages=(),
    )
    return (hsbc, jpm)


def _passage(pid: str, text: str) -> PassageMatch:
    return PassageMatch(
        passage_id=pid,
        score=0.9,
        text=text,
        citation=Citation(
            "hsbc-20f-2025", "HSBC 2025", 2025, 10, "Risk", "Test", ticker="HSBC"
        ),
    )


class Phase4AgentTests(unittest.TestCase):
    def test_peer_math_comparison_runs_calculator_and_attaches_ifrs_warning(
        self,
    ) -> None:
        reports = _bank_reports()
        retriever = mock.MagicMock()

        fake_llm = _FakeStructuredLLM(
            {
                QueryPlan: lambda: QueryPlan(
                    metric_requests=[
                        MetricRequest(metric="roe", year=2025, ticker="HSBC"),
                        MetricRequest(metric="roe", year=2025, ticker="JPM"),
                    ],
                    compare_issuers=True,
                    search_query=None,
                ),
                GroundedResponse: lambda: GroundedResponse(
                    answer="HSBC ROE was 10.00% vs JPM ROE of 15.00% (IFRS vs US-GAAP).",
                    cited_passage_ids=[],
                    abstained=False,
                    confidence="high",
                ),
            }
        )

        state = run_agent(
            "Compare HSBC and JPM ROE in 2025",
            reports,
            retriever,
            settings=Settings(max_crag_retries=2),
            llm=fake_llm,
        )

        self.assertEqual(len(state["metrics"]), 2)
        self.assertEqual(state["metrics"][0].value, "10.00")
        self.assertEqual(state["metrics"][1].value, "15.00")
        self.assertTrue(any("IFRS" in w for w in state["metrics"][0].warnings))
        retriever.search.assert_not_called()

    def test_crag_loop_rewrites_query_and_succeeds_on_retry(self) -> None:
        reports = _bank_reports()
        retriever = mock.MagicMock()
        retriever.search.side_effect = [
            (_passage("toc-1", "Table of Contents"),),
            (_passage("hsbc-2025-p10-c0", "Expected credit losses rose modestly."),),
        ]

        grades = iter(
            [
                RetrievalGrade(
                    is_relevant=False, reason="Only Table of Contents retrieved."
                ),
                RetrievalGrade(
                    is_relevant=True, reason="Substantive credit loss details found."
                ),
            ]
        )

        fake_llm = _FakeStructuredLLM(
            {
                QueryPlan: lambda: QueryPlan(
                    search_query="bad loans", search_ticker="HSBC", search_year=2025
                ),
                RetrievalGrade: lambda: next(grades),
                RewrittenQuery: lambda: RewrittenQuery(
                    rewritten_query="expected credit losses ECL allowance"
                ),
                GroundedResponse: lambda: GroundedResponse(
                    answer="Expected credit losses rose modestly [hsbc-2025-p10-c0].",
                    cited_passage_ids=["hsbc-2025-p10-c0"],
                    abstained=False,
                    confidence="high",
                ),
            }
        )

        state = run_agent(
            "What happened to HSBC bad loans in 2025?",
            reports,
            retriever,
            settings=Settings(max_crag_retries=2),
            llm=fake_llm,
        )

        self.assertEqual(state["retry_count"], 1)
        self.assertEqual(retriever.search.call_count, 2)
        self.assertFalse(state["final_response"].abstained)
        self.assertEqual(
            state["final_response"].cited_passage_ids, ["hsbc-2025-p10-c0"]
        )

    def test_crag_caps_retries_and_abstains_safely_when_evidence_never_relevant(
        self,
    ) -> None:
        reports = _bank_reports()
        retriever = mock.MagicMock()
        retriever.search.return_value = (_passage("toc-1", "Cover page boilerplate"),)

        fake_llm = _FakeStructuredLLM(
            {
                QueryPlan: lambda: QueryPlan(
                    search_query="2028 guidance", search_ticker="HSBC"
                ),
                RetrievalGrade: lambda: RetrievalGrade(
                    is_relevant=False, reason="No 2028 guidance found."
                ),
                RewrittenQuery: lambda: RewrittenQuery(
                    rewritten_query="2028 financial outlook"
                ),
            }
        )

        state = run_agent(
            "What is HSBC's 2028 guidance?",
            reports,
            retriever,
            settings=Settings(max_crag_retries=2),
            llm=fake_llm,
        )

        self.assertEqual(state["retry_count"], 2)
        self.assertEqual(retriever.search.call_count, 3)  # 1 initial + 2 retries
        self.assertTrue(state["final_response"].abstained)
        self.assertEqual(state["final_response"].confidence, "low")


if __name__ == "__main__":
    unittest.main()
