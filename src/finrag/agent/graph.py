"""Compiled LangGraph StateGraph for the Agentic Financial Filing RAG."""

from collections.abc import Sequence
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from finrag.agent.nodes import AgentNodes
from finrag.agent.state import AgentState
from finrag.config import Settings, load_settings
from finrag.models import AnnualReport


def _route_after_grading(state: AgentState) -> Literal["rewrite_query", "synthesize"]:
    """Conditional edge: retry search with a rewritten query, or proceed to synthesis."""
    if state.get("retrieval_relevant", False):
        return "synthesize"
    if state.get("retry_count", 0) < state.get("max_retries", 2):
        return "rewrite_query"
    return "synthesize"


def build_agent_graph(
    reports: Sequence[AnnualReport],
    retriever: Any,
    *,
    settings: Settings | None = None,
    llm: Any | None = None,
):
    """Assemble and compile the 5-node LangGraph Agentic RAG workflow."""
    nodes = AgentNodes(reports, retriever, settings=settings, llm=llm)

    graph = StateGraph(AgentState)
    graph.add_node("plan", nodes.plan)
    graph.add_node("execute_tools", nodes.execute_tools)
    graph.add_node("grade_retrieval", nodes.grade_retrieval)
    graph.add_node("rewrite_query", nodes.rewrite_query)
    graph.add_node("synthesize", nodes.synthesize)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "execute_tools")
    graph.add_edge("execute_tools", "grade_retrieval")
    graph.add_conditional_edges(
        "grade_retrieval",
        _route_after_grading,
        {
            "rewrite_query": "rewrite_query",
            "synthesize": "synthesize",
        },
    )
    graph.add_edge("rewrite_query", "execute_tools")
    graph.add_edge("synthesize", END)

    return graph.compile()


def run_agent(
    question: str,
    reports: Sequence[AnnualReport],
    retriever: Any,
    *,
    settings: Settings | None = None,
    llm: Any | None = None,
) -> AgentState:
    """Run the compiled Agentic RAG graph on a user question and return final state."""
    cfg = settings or load_settings()
    app = build_agent_graph(reports, retriever, settings=cfg, llm=llm)

    available_tickers = sorted({r.ticker for r in reports if r.ticker})
    available_years = sorted({r.year for r in reports})

    initial_state: AgentState = {
        "question": question,
        "available_tickers": available_tickers,
        "available_years": available_years,
        "retry_count": 0,
        "max_retries": cfg.max_crag_retries,
        "trace": [],
    }
    return app.invoke(initial_state)
