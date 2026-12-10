"""Command-line interface for finrag."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict

from finrag.agent.graph import run_agent
from finrag.config import load_settings
from finrag.eval.retrieval_eval import (
    benchmark_retrievers,
    evaluate_search,
    search_passages,
)
from finrag.ingestion.sec_edgar import fetch_sec_reports, save_reports_json
from finrag.retrieval.hybrid import HybridRetriever
from finrag.retrieval.vector_store import FilingVectorStore
from finrag.router import answer_question
from finrag.tools.fact_store import load_reports


def _print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="finrag",
        description="Financial Filing Agentic RAG CLI",
    )
    commands = parser.add_subparsers(dest="command")
    commands.required = True

    ask = commands.add_parser(
        "ask", help="Route a question to deterministic metrics or passage retrieval"
    )
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=3)
    ask.add_argument(
        "--issuer", type=str, default=None, help="Filter by issuer name or ticker"
    )

    evaluate = commands.add_parser(
        "evaluate-search", help="Evaluate qualitative retrieval on labeled cases"
    )
    evaluate.add_argument("--top-k", type=int, default=3)

    commands.add_parser(
        "sources", help="List official HKEX / global source discovery links"
    )
    commands.add_parser(
        "check-config",
        help="Display active LLM and embedding configuration (secrets redacted)",
    )

    ingest = commands.add_parser(
        "ingest",
        help="Fetch SEC EDGAR filings (default: HSBC & JPM, 3 years) into data/processed/",
    )
    ingest.add_argument(
        "--tickers", nargs="+", default=["HSBC", "JPM"], help="Tickers to fetch"
    )
    ingest.add_argument(
        "--years", type=int, default=3, help="Number of fiscal years per ticker"
    )

    commands.add_parser(
        "index",
        help="Embed and index processed filings into ChromaDB (data/index/chroma/)",
    )

    agent_cmd = commands.add_parser(
        "agent", help="Run the LangGraph Agentic RAG workflow over indexed filings"
    )
    agent_cmd.add_argument("question", help="Analyst question to answer")

    bench = commands.add_parser(
        "benchmark",
        help="Compare BM25 vs Dense vs Hybrid RRF vs Hybrid+FlashRank on labeled eval cases",
    )
    bench.add_argument("--top-k", type=int, default=3)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings()

    try:
        if args.command == "ask":
            reports = load_reports(settings.demo_dir / "synthetic_annual_reports.json")
            result = answer_question(
                args.question, reports, top_k=args.top_k, issuer=args.issuer
            )
            _print_json(asdict(result))
        elif args.command == "evaluate-search":
            reports = load_reports(settings.demo_dir / "synthetic_annual_reports.json")
            cases_path = settings.demo_dir / "search_evaluation_cases.json"
            with cases_path.open("r", encoding="utf-8") as file:
                cases = json.load(file)["cases"]
            _print_json(evaluate_search(cases, reports, top_k=args.top_k))
        elif args.command == "check-config":
            _print_json(settings.safe_summary())
        elif args.command == "ingest":
            all_reports = []
            for ticker in args.tickers:
                fetched = fetch_sec_reports(
                    ticker,
                    user_agent=settings.sec_user_agent,
                    years_count=args.years,
                )
                all_reports.extend(fetched)
            out_path = save_reports_json(
                all_reports, settings.processed_dir / "sec_filings.json"
            )
            _print_json(
                {
                    "saved_to": str(out_path),
                    "reports": len(all_reports),
                    "total_passages": sum(len(r.passages) for r in all_reports),
                }
            )
        elif args.command == "index":
            filings_path = settings.processed_dir / "sec_filings.json"
            if not filings_path.is_file():
                raise ValueError(
                    f"No processed filings found at {filings_path}. Run `finrag ingest` first."
                )
            reports = load_reports(filings_path)
            vs = FilingVectorStore(settings=settings)
            _print_json(vs.index_reports(reports))
        elif args.command == "agent":
            filings_path = settings.processed_dir / "sec_filings.json"
            if not filings_path.is_file():
                raise ValueError(
                    f"No processed filings found at {filings_path}. Run `finrag ingest` and `finrag index` first."
                )
            reports = load_reports(filings_path)
            vs = FilingVectorStore(settings=settings)
            if vs.count() == 0:
                raise ValueError("ChromaDB index is empty. Run `finrag index` first.")
            retriever = HybridRetriever(reports, vs)
            state = run_agent(args.question, reports, retriever, settings=settings)
            resp = state["final_response"]
            _print_json(
                {
                    "question": args.question,
                    "answer": resp.answer,
                    "abstained": resp.abstained,
                    "confidence": resp.confidence,
                    "cited_passage_ids": resp.cited_passage_ids,
                    "invalid_citations": resp.invalid_citations,
                    "metrics": [asdict(m) for m in state.get("metrics", [])],
                    "trace": state.get("trace", []),
                }
            )
        elif args.command == "benchmark":
            reports = load_reports(settings.demo_dir / "synthetic_annual_reports.json")
            cases_path = settings.data_dir / "eval" / "retrieval_cases.json"
            with cases_path.open("r", encoding="utf-8") as file:
                cases = json.load(file)["cases"]

            # Use a dedicated eval Chroma collection so we don't mix with SEC filings
            eval_vs = FilingVectorStore(
                persist_dir=settings.index_dir / "chroma_eval",
                settings=settings,
                collection_name="eval_benchmark",
            )
            eval_vs.index_reports(reports)
            hybrid = HybridRetriever(reports, eval_vs)

            results = benchmark_retrievers(
                cases,
                reports,
                retrievers={
                    "BM25 (rank-bm25)": lambda q, r, k: search_passages(q, r, top_k=k),
                    "Dense (ChromaDB)": lambda q, _r, k: eval_vs.search_dense(
                        q, top_k=k
                    ),
                    "Hybrid RRF": lambda q, _r, k: hybrid.search(
                        q, top_k=k, use_reranker=False
                    ),
                    "Hybrid RRF + FlashRank": lambda q, _r, k: hybrid.search(
                        q, top_k=k, use_reranker=True
                    ),
                },
                top_k=args.top_k,
            )
            _print_json(results)
        else:
            with (settings.demo_dir / "source_catalog.json").open(
                "r", encoding="utf-8"
            ) as file:
                _print_json(json.load(file))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
