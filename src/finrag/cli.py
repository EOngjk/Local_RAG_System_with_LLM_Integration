"""Command-line interface for finrag."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from typing import Optional, Sequence

from finrag.config import load_settings
from finrag.eval.retrieval_eval import evaluate_search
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
    ask.add_argument("--issuer", type=str, default=None, help="Filter by issuer name or ticker")

    evaluate = commands.add_parser(
        "evaluate-search", help="Evaluate qualitative retrieval on labeled cases"
    )
    evaluate.add_argument("--top-k", type=int, default=3)

    commands.add_parser("sources", help="List official HKEX / global source discovery links")
    commands.add_parser(
        "check-config", help="Display active LLM and embedding configuration (secrets redacted)"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings()

    try:
        if args.command == "ask":
            reports = load_reports(settings.demo_dir / "synthetic_annual_reports.json")
            result = answer_question(args.question, reports, top_k=args.top_k, issuer=args.issuer)
            _print_json(asdict(result))
        elif args.command == "evaluate-search":
            reports = load_reports(settings.demo_dir / "synthetic_annual_reports.json")
            cases_path = settings.demo_dir / "search_evaluation_cases.json"
            with cases_path.open("r", encoding="utf-8") as file:
                cases = json.load(file)["cases"]
            _print_json(evaluate_search(cases, reports, top_k=args.top_k))
        elif args.command == "check-config":
            _print_json(settings.safe_summary())
        else:
            with (settings.demo_dir / "source_catalog.json").open("r", encoding="utf-8") as file:
                _print_json(json.load(file))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
