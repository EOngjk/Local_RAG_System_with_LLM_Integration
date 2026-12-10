"""LangGraph node implementations for the Agentic Financial Filing RAG."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from finrag.agent.state import (
    AgentState,
    QueryPlan,
    RetrievalGrade,
    RewrittenQuery,
)
from finrag.config import Settings, load_settings
from finrag.generation.synthesizer import synthesize_answer
from finrag.llm import get_chat_model
from finrag.models import AnnualReport, MetricAnswer
from finrag.tools.calculator import calculate_metric, compare_peers

_PLANNER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a financial research planner. Decompose the user's question into:\n"
            "1. `metric_requests`: deterministic calculations from [revenue_growth, net_profit_margin, pretax_margin, roe].\n"
            "2. `compare_issuers`: true if comparing two companies.\n"
            "3. `search_query`: a focused qualitative search query if narrative/reasons/risks are asked, else null.\n"
            "4. `search_ticker` and `search_year`: optional metadata filters when the question targets one company/year.\n"
            "Only use tickers from {available_tickers} and years from {available_years}.",
        ),
        ("human", "Question: {question}"),
    ]
)

_GRADER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval relevance grader (CRAG). "
            "Set `is_relevant=true` ONLY if at least one passage contains substantive facts "
            "that help answer the user's question. Table of Contents, cover pages, or generic "
            "boilerplate must be graded `is_relevant=false`.",
        ),
        (
            "human",
            "Question: {question}\n\nRetrieved Passages:\n{passages_preview}",
        ),
    ]
)

_REWRITER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the search query using formal annual-report / SEC filing terminology "
            "(e.g., 'expected credit losses', 'net interest income', 'operating expenses', "
            "'capital adequacy') to improve retrieval from 10-K / 20-F filings.",
        ),
        (
            "human",
            "Original Question: {question}\n"
            "Previous Query: {previous_query}\n"
            "Why previous retrieval failed: {grade_reason}",
        ),
    ]
)


class AgentNodes:
    """Container holding dependencies (reports, retriever, LLM) for all 5 LangGraph nodes."""

    def __init__(
        self,
        reports: Sequence[AnnualReport],
        retriever: Any,
        *,
        settings: Settings | None = None,
        llm: Any | None = None,
    ) -> None:
        self.reports = tuple(reports)
        self.retriever = retriever
        self.settings = settings or load_settings()
        self._llm = llm

    def _chat_model(self) -> Any:
        return self._llm or get_chat_model(self.settings, temperature=0.0)

    # --- Node 1: Planner ---
    def plan(self, state: AgentState) -> dict:
        trace = list(state.get("trace", []))
        planner_chain = _PLANNER_PROMPT | self._chat_model().with_structured_output(
            QueryPlan
        )
        query_plan: QueryPlan = planner_chain.invoke(
            {
                "question": state["question"],
                "available_tickers": state.get("available_tickers", []),
                "available_years": state.get("available_years", []),
            }
        )
        trace.append(
            f"Planner: {len(query_plan.metric_requests)} metric(s), "
            f"search={query_plan.search_query!r} "
            f"(ticker={query_plan.search_ticker}, year={query_plan.search_year})"
        )
        return {
            "plan": query_plan,
            "current_search_query": query_plan.search_query,
            "metrics": [],
            "peer_warnings": [],
            "tool_errors": [],
            "passages": [],
            "retry_count": 0,
            "trace": trace,
        }

    # --- Node 2: Tool Execution (Deterministic Math + Hybrid Search) ---
    def execute_tools(self, state: AgentState) -> dict:
        trace = list(state.get("trace", []))
        plan = state["plan"]
        metrics: list[MetricAnswer] = list(state.get("metrics", []))
        peer_warnings: list[str] = list(state.get("peer_warnings", []))
        tool_errors: list[str] = list(state.get("tool_errors", []))

        # Run deterministic math only on the first pass (skip during CRAG search retries)
        if state.get("retry_count", 0) == 0 and plan.metric_requests:
            for req in plan.metric_requests:
                try:
                    ans = calculate_metric(
                        req.metric, req.year, self.reports, issuer=req.ticker
                    )
                    metrics.append(ans)
                    trace.append(
                        f"Calculator: {req.ticker} {req.year} {req.metric} = {ans.value}%"
                    )
                except ValueError as err:
                    tool_errors.append(f"{req.ticker} {req.year} {req.metric}: {err}")
                    trace.append(f"Calculator error: {err}")

            # Attach IFRS vs. US-GAAP comparison warning if comparing peers
            if plan.compare_issuers and len(plan.metric_requests) >= 2:
                first = plan.metric_requests[0]
                same_metric_tickers = [
                    r.ticker
                    for r in plan.metric_requests
                    if r.metric == first.metric and r.year == first.year
                ]
                if len(set(same_metric_tickers)) >= 2:
                    try:
                        comp = compare_peers(
                            first.metric,
                            first.year,
                            self.reports,
                            same_metric_tickers[:2],
                        )
                        peer_warnings.extend(comp["warnings"])
                        trace.append(
                            f"Peer compare: {comp['spread_percentage_points']}"
                        )
                    except ValueError:
                        pass

        # Attach any peer warnings onto the first metric so synthesizer sees them
        if peer_warnings and metrics:
            combined_warnings = tuple(
                dict.fromkeys((*metrics[0].warnings, *peer_warnings))
            )
            metrics[0] = replace(metrics[0], warnings=combined_warnings)

        # Run hybrid search if a qualitative query is active
        passages = list(state.get("passages", []))
        search_query = state.get("current_search_query")
        if search_query:
            hits = self.retriever.search(
                search_query,
                top_k=self.settings.rerank_top_n,
                year=plan.search_year,
                ticker=plan.search_ticker,
            )
            passages = list(hits)
            trace.append(f"HybridSearch('{search_query}'): {len(passages)} passage(s)")

        return {
            "metrics": metrics,
            "peer_warnings": peer_warnings,
            "tool_errors": tool_errors,
            "passages": passages,
            "trace": trace,
        }

    # --- Node 3: CRAG Retrieval Grader ---
    def grade_retrieval(self, state: AgentState) -> dict:
        trace = list(state.get("trace", []))

        # Pure-math questions don't need passage grading
        if not state.get("current_search_query"):
            trace.append("CRAG Grader: skipped (no passage search planned)")
            return {
                "retrieval_relevant": True,
                "grade_reason": "No search needed.",
                "trace": trace,
            }

        passages = state.get("passages", [])
        if not passages:
            trace.append("CRAG Grader: irrelevant (0 passages returned)")
            return {
                "retrieval_relevant": False,
                "grade_reason": "No passages were returned for the query.",
                "trace": trace,
            }

        preview = "\n\n".join(
            f"[{p.passage_id}] ({p.citation.locator}, p.{p.citation.page}): {p.text[:400]}"
            for p in passages
        )
        grader_chain = _GRADER_PROMPT | self._chat_model().with_structured_output(
            RetrievalGrade
        )
        grade: RetrievalGrade = grader_chain.invoke(
            {"question": state["question"], "passages_preview": preview}
        )
        status = "RELEVANT" if grade.is_relevant else "IRRELEVANT"
        trace.append(f"CRAG Grader: {status} ({grade.reason})")
        return {
            "retrieval_relevant": grade.is_relevant,
            "grade_reason": grade.reason,
            "trace": trace,
        }

    # --- Node 4: Query Rewriter (CRAG Self-Correction) ---
    def rewrite_query(self, state: AgentState) -> dict:
        trace = list(state.get("trace", []))
        rewriter_chain = _REWRITER_PROMPT | self._chat_model().with_structured_output(
            RewrittenQuery
        )
        result: RewrittenQuery = rewriter_chain.invoke(
            {
                "question": state["question"],
                "previous_query": state.get("current_search_query", ""),
                "grade_reason": state.get("grade_reason", ""),
            }
        )
        next_retry = state.get("retry_count", 0) + 1
        trace.append(f"Query Rewriter (retry {next_retry}): {result.rewritten_query!r}")
        return {
            "current_search_query": result.rewritten_query,
            "retry_count": next_retry,
            "trace": trace,
        }

    # --- Node 5: Grounded Synthesizer ---
    def synthesize(self, state: AgentState) -> dict:
        trace = list(state.get("trace", []))
        # Only feed passages to the synthesizer if CRAG approved them!
        approved_passages = (
            state.get("passages", []) if state.get("retrieval_relevant", False) else []
        )
        metrics = state.get("metrics", [])

        response = synthesize_answer(
            state["question"],
            approved_passages,
            metrics=metrics,
            settings=self.settings,
            llm=self._llm,
        )
        trace.append(
            f"Synthesizer: abstained={response.abstained}, confidence={response.confidence}, "
            f"citations={len(response.cited_passage_ids)}"
        )
        return {"final_response": response, "trace": trace}
