"""Phase 3 unit tests: grounded synthesis, citation verification, and safe abstention."""

import sys
import unittest
from pathlib import Path
from unittest import mock

from langchain_core.runnables import RunnableLambda

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finrag.generation.synthesizer import (  # noqa: E402
    GroundedResponse,
    format_evidence_context,
    synthesize_answer,
    verify_citations,
)
from finrag.models import Citation, MetricAnswer, MetricInput, PassageMatch  # noqa: E402


def _sample_passage(pid: str = "hsbc-2025-p3-c1") -> PassageMatch:
    return PassageMatch(
        passage_id=pid,
        score=0.85,
        text="Wealth and personal banking fee income increased during the year.",
        citation=Citation(
            source_id="hsbc-20f-2025",
            title="HSBC Form 20-F (2025)",
            year=2025,
            page=3,
            locator="Financial Performance",
            source_label="SEC EDGAR Form 20-F",
            issuer="HSBC Holdings plc",
            ticker="HSBC",
            accounting_standard="IFRS",
        ),
    )


def _sample_metric() -> MetricAnswer:
    cit = Citation(
        source_id="hsbc-20f-2025",
        title="HSBC Form 20-F (2025)",
        year=2025,
        page=1,
        locator="SEC XBRL",
        source_label="SEC EDGAR Form 20-F",
        ticker="HSBC",
        accounting_standard="IFRS",
    )
    return MetricAnswer(
        metric="roe",
        year=2025,
        value="11.67",
        unit="percent",
        formula="net profit / total shareholders' equity * 100",
        inputs=(MetricInput("Profit for the year", "23131.00", "USD million", cit),),
        warnings=("Cross-standard comparison note",),
    )


class Phase3Tests(unittest.TestCase):
    def test_empty_evidence_abstains_without_calling_llm(self) -> None:
        fake_llm = mock.MagicMock()
        res = synthesize_answer("What was HSBC 2026 forecast?", passages=(), llm=fake_llm)

        self.assertTrue(res.abstained)
        self.assertEqual(res.confidence, "low")
        fake_llm.with_structured_output.assert_not_called()

    def test_verify_citations_filters_out_hallucinated_ids(self) -> None:
        passage = _sample_passage("hsbc-2025-p3-c1")
        raw = GroundedResponse(
            answer="Fee income rose [hsbc-2025-p3-c1] [fake-id-999].",
            cited_passage_ids=["hsbc-2025-p3-c1", "fake-id-999"],
            abstained=False,
            confidence="high",
        )
        verified = verify_citations(raw, [passage])

        self.assertEqual(verified.cited_passage_ids, ["hsbc-2025-p3-c1"])
        self.assertEqual(verified.invalid_citations, ["fake-id-999"])

    def test_format_evidence_context_includes_formula_warnings_and_ids(self) -> None:
        metrics_ctx, passages_ctx = format_evidence_context(
            [_sample_passage()], [_sample_metric()]
        )
        self.assertIn("11.67 percent", metrics_ctx)
        self.assertIn("Cross-standard comparison note", metrics_ctx)
        self.assertIn("[hsbc-2025-p3-c1]", passages_ctx)

    def test_synthesize_answer_runs_chain_and_verifies_citations(self) -> None:
        passage = _sample_passage("hsbc-2025-p3-c1")
        fake_llm = mock.MagicMock()
        fake_llm.with_structured_output.return_value = RunnableLambda(
            lambda _prompt_val: GroundedResponse(
                answer="Fee income grew [hsbc-2025-p3-c1].",
                cited_passage_ids=["hsbc-2025-p3-c1", "invented-p99"],
                abstained=False,
                confidence="high",
            )
        )

        res = synthesize_answer("What drove fee income?", [passage], llm=fake_llm)

        self.assertFalse(res.abstained)
        self.assertEqual(res.cited_passage_ids, ["hsbc-2025-p3-c1"])
        self.assertEqual(res.invalid_citations, ["invented-p99"])


if __name__ == "__main__":
    unittest.main()