"""Validated loader for structured annual report JSON files (single or multi-issuer)."""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

from finrag.models import AnnualReport, NarrativePassage, ReportFact


def _read_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _required_string(record: dict, key: str, context: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must include a non-empty '{key}'")
    return value.strip()


def _optional_string(record: dict, key: str, context: str) -> str | None:
    value = record.get(key)
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{context} has an invalid '{key}'")
    return value.strip() if value is not None else None


def _positive_integer(record: dict, key: str, context: str) -> int:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{context} must have a positive integer '{key}'")
    return value


def _parse_fact(record: dict, context: str) -> ReportFact:
    value = _required_string(record, "value", context)
    try:
        amount = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"{context} has an invalid decimal value") from error
    if not amount.is_finite():
        raise ValueError(f"{context} must have a finite decimal value")
    return ReportFact(
        metric=_required_string(record, "metric", context),
        label=_required_string(record, "label", context),
        amount=amount,
        unit=_required_string(record, "unit", context),
        page=_positive_integer(record, "page", context),
        locator=_required_string(record, "locator", context),
        xbrl_tag=_optional_string(record, "xbrl_tag", context),
    )


def load_reports(path: Path) -> tuple[AnnualReport, ...]:
    """Load and strictly validate annual reports from a JSON file.

    Supports both single-issuer files (top-level `issuer`) and multi-issuer
    files (per-report `issuer` / `ticker`), rejecting duplicate `(issuer, year)`
    pairs or duplicate passage/fact IDs.
    """
    data = _read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("reports"), list):
        raise ValueError("Report data must contain a 'reports' list")

    default_issuer = _optional_string(data, "issuer", "Report data")
    default_ticker = _optional_string(data, "ticker", "Report data") or ""
    default_standard = (
        _optional_string(data, "accounting_standard", "Report data") or "Unknown"
    )

    reports = []
    seen_ids = set()
    seen_issuer_years = set()
    seen_passage_ids = set()

    for index, record in enumerate(data["reports"]):
        context = f"Report {index}"
        if not isinstance(record, dict):
            raise ValueError(f"{context} must be an object")

        report_id = _required_string(record, "id", context)
        if report_id in seen_ids:
            raise ValueError(f"Duplicate report id: {report_id}")
        seen_ids.add(report_id)

        issuer = _optional_string(record, "issuer", context) or default_issuer
        if not issuer:
            raise ValueError(f"{context} must include a non-empty 'issuer'")

        year = _positive_integer(record, "year", context)
        issuer_year_key = (issuer.casefold(), year)
        if issuer_year_key in seen_issuer_years:
            raise ValueError(f"Duplicate report year: {year} for issuer '{issuer}'")
        seen_issuer_years.add(issuer_year_key)

        if not isinstance(record.get("facts"), list) or not record["facts"]:
            raise ValueError(f"{context} must contain financial facts")
        if not isinstance(record.get("passages"), list):
            raise ValueError(f"{context} must contain a 'passages' list")

        facts = {}
        for fact_index, item in enumerate(record["facts"]):
            if not isinstance(item, dict):
                raise ValueError(f"{context} fact {fact_index} must be an object")
            fact = _parse_fact(item, f"{context} fact {fact_index}")
            if fact.metric in facts:
                raise ValueError(f"Duplicate metric '{fact.metric}' in report {year}")
            facts[fact.metric] = fact

        passages = []
        for passage_index, item in enumerate(record["passages"]):
            passage_context = f"{context} passage {passage_index}"
            if not isinstance(item, dict):
                raise ValueError(f"{passage_context} must be an object")
            passage_id = _required_string(item, "id", passage_context)
            if passage_id in seen_passage_ids:
                raise ValueError(f"Duplicate passage id: {passage_id}")
            seen_passage_ids.add(passage_id)
            passages.append(
                NarrativePassage(
                    id=passage_id,
                    section=_required_string(item, "section", passage_context),
                    page=_positive_integer(item, "page", passage_context),
                    text=_required_string(item, "text", passage_context),
                    chunk_type=_optional_string(item, "chunk_type", passage_context)
                    or "narrative",
                )
            )

        reports.append(
            AnnualReport(
                id=report_id,
                issuer=issuer,
                ticker=_optional_string(record, "ticker", context) or default_ticker,
                filing_type=_optional_string(record, "filing_type", context)
                or "Annual Report",
                accounting_standard=(
                    _optional_string(record, "accounting_standard", context)
                    or default_standard
                ),
                title=_required_string(record, "title", context),
                year=year,
                currency=_required_string(record, "currency", context),
                scale=_required_string(record, "scale", context),
                source_label=_required_string(record, "source_label", context),
                source_url=_optional_string(record, "source_url", context),
                facts=facts,
                passages=tuple(passages),
            )
        )

    return tuple(
        sorted(reports, key=lambda report: (report.issuer.casefold(), report.year))
    )
