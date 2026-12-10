"""Phase 0 unit tests: config, dual LLM validation, deterministic calculator, and filtered BM25."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finrag.config import Settings, load_settings
from finrag.eval.retrieval_eval import evaluate_search
from finrag.llm import clear_model_caches, get_chat_model
from finrag.retrieval.bm25 import search_passages
from finrag.router import answer_question, route_question
from finrag.tools.calculator import calculate_metric
from finrag.tools.fact_store import load_reports

DEMO = ROOT / "data" / "demo"


class FinragCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reports = load_reports(DEMO / "synthetic_annual_reports.json")
        with (DEMO / "search_evaluation_cases.json").open(
            "r", encoding="utf-8"
        ) as file:
            cls.cases = json.load(file)["cases"]

    def tearDown(self) -> None:
        clear_model_caches()

    # --- Deterministic Calculator Tests ---

    def test_revenue_growth_is_deterministic_and_cites_both_years(self) -> None:
        answer = answer_question("What was revenue growth in 2025?", self.reports)

        self.assertEqual(answer.intent, "revenue_growth")
        self.assertEqual(answer.content.value, "5.00")
        self.assertEqual(answer.content.unit, "percent")
        self.assertEqual(
            [item.citation.year for item in answer.content.inputs], [2024, 2025]
        )
        self.assertTrue(answer.human_review_required)

    def test_net_profit_margin_uses_profit_and_revenue(self) -> None:
        answer = answer_question(
            "Calculate the net profit margin for 2025.", self.reports
        )

        self.assertEqual(answer.intent, "net_profit_margin")
        self.assertEqual(answer.content.value, "8.00")
        self.assertEqual(
            [item.label for item in answer.content.inputs],
            ["Profit for the year", "Revenue"],
        )

    def test_zero_revenue_is_an_explicit_error(self) -> None:
        report = self.reports[-1]
        facts = dict(report.facts)
        facts["revenue"] = replace(facts["revenue"], amount=Decimal(0))
        zero_revenue_report = replace(report, facts=facts)

        with self.assertRaisesRegex(ValueError, "revenue is zero"):
            calculate_metric(
                "net_profit_margin",
                2025,
                self.reports[:-1] + (zero_revenue_report,),
            )

    def test_missing_comparison_year_is_an_explicit_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires a report for 2022"):
            calculate_metric("revenue_growth", 2023, self.reports)

    def test_multi_issuer_requires_explicit_issuer_filter(self) -> None:
        hsbc = replace(
            self.reports[-1], id="hsbc-2025", issuer="HSBC Holdings", ticker="HSBC"
        )
        jpm = replace(
            self.reports[-1], id="jpm-2025", issuer="JPMorgan Chase", ticker="JPM"
        )

        with self.assertRaisesRegex(ValueError, "Multiple issuers"):
            calculate_metric("net_profit_margin", 2025, (hsbc, jpm))

        scoped = calculate_metric("net_profit_margin", 2025, (hsbc, jpm), issuer="HSBC")
        self.assertEqual(scoped.value, "8.00")
        self.assertEqual(scoped.inputs[0].citation.ticker, "HSBC")

    # --- Retrieval & Year Pre-Filtering Tests ---

    def test_qualitative_question_applies_year_pre_filter(self) -> None:
        # Both 2023 and 2025 have cyber resilience passages; asking about 2023 must filter to 2023.
        answer = answer_question(
            "Explain cyber incident response procedures in 2023.", self.reports
        )

        self.assertEqual(answer.intent, "text_search")
        self.assertTrue(answer.content)
        self.assertTrue(all(match.citation.year == 2023 for match in answer.content))
        self.assertEqual(answer.content[0].passage_id, "2023-cyber-resilience")

    def test_router_only_routes_supported_calculations(self) -> None:
        self.assertEqual(route_question("Revenue growth in 2025?")[0], "revenue_growth")
        self.assertEqual(
            route_question("What is the current market price?")[0], "text_search"
        )

    def test_retrieval_evaluation_reports_metrics_including_ndcg(self) -> None:
        metrics = evaluate_search(self.cases, self.reports, top_k=3)

        self.assertEqual(metrics["cases"], 3)
        self.assertGreater(metrics["recall_at_k"], 0.0)
        self.assertGreater(metrics["mean_reciprocal_rank"], 0.0)
        self.assertGreater(metrics["ndcg_at_k"], 0.0)

    def test_search_rejects_invalid_top_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "top_k"):
            search_passages("revenue drivers", self.reports, top_k=0)

    def test_loader_rejects_duplicate_report_year_for_same_issuer(self) -> None:
        source = json.loads(
            (DEMO / "synthetic_annual_reports.json").read_text(encoding="utf-8")
        )
        source["reports"][1]["year"] = source["reports"][0]["year"]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "reports.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate report year"):
                load_reports(path)

    # --- Dual Provider Config & Secret Safety Tests ---

    def test_gemini_validation_fails_cleanly_without_api_key(self) -> None:
        settings = Settings(llm_provider="gemini", gemini_api_key=None)
        with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
            get_chat_model(settings)

    def test_safe_summary_never_exposes_raw_api_key(self) -> None:
        secret = "AIzaSySuperSecretExampleKey12345"
        settings = Settings(llm_provider="gemini", gemini_api_key=secret)
        summary = settings.safe_summary()

        self.assertTrue(summary["gemini_api_key_configured"])
        self.assertNotIn(secret, json.dumps(summary))

    def test_load_settings_switches_to_ollama_from_env(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            env_file = Path(temp_dir) / ".env"
            env_file.write_text(
                "LLM_PROVIDER=ollama\nOLLAMA_MODEL=qwen2.5:7b\nEMBEDDING_PROVIDER=fastembed\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = load_settings(env_file=env_file)

        self.assertEqual(settings.llm_provider, "ollama")
        self.assertEqual(settings.ollama_model, "qwen2.5:7b")
        self.assertEqual(settings.embedding_provider, "fastembed")


if __name__ == "__main__":
    unittest.main()
