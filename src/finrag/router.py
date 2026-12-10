"""Baseline deterministic router & question runner (upgraded to LangGraph in Phase 4)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from finrag.models import AnnualReport, QuestionAnswer
from finrag.retrieval.bm25 import search_passages
from finrag.tools.calculator import calculate_metric

_YEAR_PATTERN = re.compile(r"\b(20\d{2})\b")


def route_question(query: str) -> tuple[str, int | None]:
    """Rule-based baseline router (will be replaced by the LangGraph Planner in Phase 4)."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Question must not be empty")
    lowered = query.casefold()
    year_match = _YEAR_PATTERN.search(query)
    year = int(year_match.group(1)) if year_match else None

    qualitative_cue = re.search(
        r"\b(why|what drove|drivers?|explain|describe|discuss|summari[sz]e)\b",
        lowered,
    )
    if qualitative_cue:
        return "text_search", year

    revenue_query = re.search(r"\b(revenue|sales)\b", lowered)
    growth_query = re.search(r"\b(growth|grew|yoy|year[- ]over[- ]year)\b", lowered)
    profit_query = re.search(r"\b(net profit|net income)\b", lowered)
    margin_query = re.search(r"\bmargin\b", lowered)

    if revenue_query and growth_query:
        return "revenue_growth", year
    if profit_query and margin_query:
        return "net_profit_margin", year
    return "text_search", year


def answer_question(
    query: str,
    reports: Sequence[AnnualReport],
    top_k: int = 3,
    issuer: str | None = None,
) -> QuestionAnswer:
    """Answer a question via deterministic calculation or year-filtered BM25 retrieval."""
    if not reports:
        raise ValueError("At least one annual report is required")

    intent, year = route_question(query)
    notice = (
        "Analytical prototype only. Verify reported figures and citations against "
        "the original filing before relying on them."
    )

    if intent in ("revenue_growth", "net_profit_margin"):
        target_year = (
            year if year is not None else max(report.year for report in reports)
        )
        result = calculate_metric(intent, target_year, reports, issuer=issuer)
        return QuestionAnswer(
            intent=intent,
            content=result,
            human_review_required=True,
            notice=notice,
        )

    matches = search_passages(query, reports, top_k=top_k, year=year, issuer=issuer)
    return QuestionAnswer(
        intent=intent,
        content=matches,
        human_review_required=True,
        notice=notice,
    )
