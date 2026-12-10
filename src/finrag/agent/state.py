"""This file is the shared AgentState + Pydantic schemas for the Planner, Grader and Rewriter."""
"""Typed LangGraph state and structured LLM schemas for the Agentic RAG workflow."""

from typing import List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field

from finrag.generation.synthesizer import GroundedResponse
from finrag.models import MetricAnswer, PassageMatch

SupportedMetric = Literal[
    "revenue_growth",
    "net_profit_margin",
    "pretax_margin",
    "roe",
]


class MetricRequest(BaseModel):
    """One deterministic financial calculation requested by the Planner."""

    metric: SupportedMetric = Field(description="Supported deterministic metric name.")
    year: int = Field(description="4-digit fiscal year (e.g., 2025).")
    ticker: str = Field(description="Company ticker (e.g., 'HSBC' or 'JPM').")


class QueryPlan(BaseModel):
    """Structured execution plan produced by the Planner node."""

    metric_requests: List[MetricRequest] = Field(
        default_factory=list,
        description="Zero or more deterministic calculations to run via calculator.py.",
    )
    compare_issuers: bool = Field(
        default=False,
        description="True if the user wants a side-by-side peer comparison (e.g., HSBC vs JPM).",
    )
    search_query: Optional[str] = Field(
        default=None,
        description="Focused search query for qualitative filing context, or null if pure math.",
    )
    search_ticker: Optional[str] = Field(
        default=None,
        description="Optional ticker filter ('HSBC' or 'JPM') for passage retrieval.",
    )
    search_year: Optional[int] = Field(
        default=None,
        description="Optional 4-digit year filter for passage retrieval.",
    )


class RetrievalGrade(BaseModel):
    """CRAG relevance judgment on retrieved passages."""

    is_relevant: bool = Field(
        description="True if at least one retrieved passage contains substantive evidence for the question."
    )
    reason: str = Field(
        description="Brief 1-sentence explanation of why the passages are or are not sufficient."
    )


class RewrittenQuery(BaseModel):
    """Rewritten search query produced when CRAG grading detects weak retrieval."""

    rewritten_query: str = Field(
        description="Improved search query using formal financial filing terminology."
    )


class AgentState(TypedDict, total=False):
    """Shared state dictionary passed between all LangGraph nodes."""

    # Input
    question: str
    available_tickers: List[str]
    available_years: List[int]

    # Planner output
    plan: QueryPlan

    # Tool execution state
    metrics: List[MetricAnswer]
    peer_warnings: List[str]
    tool_errors: List[str]
    current_search_query: Optional[str]
    passages: List[PassageMatch]

    # CRAG self-reflection loop state
    retrieval_relevant: bool
    grade_reason: str
    retry_count: int
    max_retries: int

    # Final output & observability trace
    final_response: GroundedResponse
    trace: List[str]