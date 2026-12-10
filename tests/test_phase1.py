"""Phase 1 unit tests: structure-aware chunker, expanded calculator, and JSON serialization."""

import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finrag.ingestion.chunker import chunk_markdown_pages
from finrag.ingestion.sec_edgar import save_reports_json
from finrag.models import AnnualReport, NarrativePassage, ReportFact
from finrag.tools.calculator import calculate_metric, compare_peers
from finrag.tools.fact_store import load_reports


def _make_bank_report(
    *,
    ticker: str,
    issuer: str,
    standard: str,
    year: int,
    revenue: str,
    pretax: str,
    net_profit: str,
    equity: str,
) -> AnnualReport:
    return AnnualReport(
        id=f"{ticker.lower()}-{year}",
        issuer=issuer,
        ticker=ticker,
        filing_type="Form 20-F" if standard == "IFRS" else "Form 10-K",
        accounting_standard=standard,
        title=f"{issuer} {year}",
        year=year,
        currency="USD",
        scale="million",
        source_label="Unit test fixture",
        source_url=None,
        facts={
            "revenue": ReportFact(
                "revenue",
                "Revenue",
                Decimal(revenue),
                "USD million",
                1,
                "Income statement",
            ),
            "pretax_profit": ReportFact(
                "pretax_profit",
                "Profit before tax",
                Decimal(pretax),
                "USD million",
                1,
                "Income statement",
            ),
            "net_profit": ReportFact(
                "net_profit",
                "Profit for the year",
                Decimal(net_profit),
                "USD million",
                1,
                "Income statement",
            ),
            "total_equity": ReportFact(
                "total_equity",
                "Total equity",
                Decimal(equity),
                "USD million",
                1,
                "Balance sheet",
            ),
        },
        passages=(
            NarrativePassage(
                id=f"{ticker.lower()}-{year}-p1-c0",
                section="Financial Performance",
                page=1,
                text="Strong net interest income and wealth fee growth supported full-year earnings.",
                chunk_type="narrative",
            ),
        ),
    )


class Phase1Tests(unittest.TestCase):
    # --- Chunker Tests ---

    def test_chunker_preserves_tables_and_carries_section_across_pages(self) -> None:
        pages = [
            (
                22,
                "# Financial Performance\n"
                "Lending balances and wealth management fee income increased during the year.\n\n"
                "| Metric | 2024 |\n"
                "| --- | --- |\n"
                "| Revenue | 65,854 |",
            ),
            (
                23,
                "Operating expenses remained disciplined across retail and commercial banking.",
            ),
        ]
        passages = chunk_markdown_pages(pages, source_prefix="hsbc-2024")

        self.assertEqual(len(passages), 3)
        self.assertEqual(passages[0].chunk_type, "narrative")
        self.assertEqual(passages[0].section, "Financial Performance")
        self.assertEqual(passages[1].chunk_type, "table")
        self.assertIn("| Revenue | 65,854 |", passages[1].text)
        # Page 23 has no heading, so it should inherit "Financial Performance" from page 22
        self.assertEqual(passages[2].page, 23)
        self.assertEqual(passages[2].section, "Financial Performance")

    def test_chunker_splits_long_narrative_with_overlap(self) -> None:
        long_text = " ".join(
            f"Sentence number {i} explains credit risk." for i in range(40)
        )
        passages = chunk_markdown_pages(
            [(10, f"# Risk Management\n{long_text}")],
            source_prefix="jpm-2024",
            chunk_size=250,
            chunk_overlap=50,
        )
        self.assertGreater(len(passages), 2)
        self.assertTrue(all(p.section == "Risk Management" for p in passages))

    # --- Expanded Calculator & Cross-Standard Peer Comparison Tests ---

    def test_pretax_margin_and_roe_calculations(self) -> None:
        hsbc = _make_bank_report(
            ticker="HSBC",
            issuer="HSBC Holdings plc",
            standard="IFRS",
            year=2024,
            revenue="65000.00",
            pretax="32500.00",
            net_profit="22750.00",
            equity="182000.00",
        )
        pretax_margin = calculate_metric("pretax_margin", 2024, (hsbc,), issuer="HSBC")
        roe = calculate_metric("roe", 2024, (hsbc,), issuer="HSBC")

        self.assertEqual(pretax_margin.value, "50.00")
        self.assertEqual(roe.value, "12.50")

    def test_compare_peers_flags_ifrs_vs_us_gaap_warning(self) -> None:
        hsbc = _make_bank_report(
            ticker="HSBC",
            issuer="HSBC Holdings plc",
            standard="IFRS",
            year=2024,
            revenue="65000.00",
            pretax="32500.00",
            net_profit="19500.00",
            equity="195000.00",
        )
        jpm = _make_bank_report(
            ticker="JPM",
            issuer="JPMorgan Chase & Co.",
            standard="US-GAAP",
            year=2024,
            revenue="180000.00",
            pretax="72000.00",
            net_profit="54000.00",
            equity="360000.00",
        )
        comparison = compare_peers("roe", 2024, (hsbc, jpm), issuers=["HSBC", "JPM"])

        self.assertEqual(comparison["results"]["HSBC"].value, "10.00")
        self.assertEqual(comparison["results"]["JPM"].value, "15.00")
        self.assertIn("-5.00 pp", comparison["spread_percentage_points"])
        self.assertTrue(
            any("IFRS" in w and "US-GAAP" in w for w in comparison["warnings"])
        )

    # --- JSON Round-Trip Serialization Test ---

    def test_save_and_reload_reports_json_round_trip(self) -> None:
        hsbc = _make_bank_report(
            ticker="HSBC",
            issuer="HSBC Holdings plc",
            standard="IFRS",
            year=2024,
            revenue="65000.00",
            pretax="32500.00",
            net_profit="22750.00",
            equity="182000.00",
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = save_reports_json([hsbc], Path(tmp_dir) / "filings.json")
            reloaded = load_reports(path)

        self.assertEqual(len(reloaded), 1)
        self.assertEqual(reloaded[0].ticker, "HSBC")
        self.assertEqual(reloaded[0].accounting_standard, "IFRS")
        self.assertEqual(reloaded[0].facts["revenue"].amount, Decimal("65000.00"))


if __name__ == "__main__":
    unittest.main()
