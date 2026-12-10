"""Deterministic Decimal financial calculator with provenance citations.

LLMs should never perform financial arithmetic directly. Every calculation here
validates issuer, currency, scale, accounting standard, and non-zero denominators,
returning exact `Decimal` results tied to source page citations.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal

from finrag.models import AnnualReport, Citation, MetricAnswer, MetricInput, ReportFact

_PRECISION = Decimal("0.01")


def build_citation(report: AnnualReport, page: int, locator: str) -> Citation:
    return Citation(
        source_id=report.id,
        title=report.title,
        year=report.year,
        page=page,
        locator=locator,
        source_label=report.source_label,
        source_url=report.source_url,
        issuer=report.issuer,
        ticker=report.ticker or None,
        accounting_standard=report.accounting_standard,
    )


def _get_fact(report: AnnualReport, metric: str) -> ReportFact:
    fact = report.facts.get(metric)
    if fact is None:
        raise ValueError(
            f"Metric '{metric}' is unavailable in the {report.year} report"
        )
    return fact


def _metric_input(report: AnnualReport, fact: ReportFact) -> MetricInput:
    return MetricInput(
        label=fact.label,
        value=str(fact.amount),
        unit=fact.unit,
        citation=build_citation(report, fact.page, fact.locator),
    )


def _filter_by_issuer(
    reports: Sequence[AnnualReport], issuer: str | None = None
) -> Sequence[AnnualReport]:
    if not issuer:
        distinct_issuers = {report.issuer for report in reports}
        if len(distinct_issuers) > 1:
            raise ValueError(
                "Multiple issuers found; specify `issuer` or `ticker` to avoid mixing companies."
            )
        return reports

    needle = issuer.casefold().strip()
    matched = [
        report
        for report in reports
        if needle in report.issuer.casefold()
        or (report.ticker and report.ticker.casefold() == needle)
    ]
    if not matched:
        raise ValueError(f"No reports found matching issuer/ticker '{issuer}'")
    return matched


def calculate_metric(
    metric: str,
    year: int,
    reports: Sequence[AnnualReport],
    issuer: str | None = None,
) -> MetricAnswer:
    """Compute a deterministic financial metric for one issuer and fiscal year."""
    scoped = _filter_by_issuer(reports, issuer=issuer)
    reports_by_year = {report.year: report for report in scoped}
    current = reports_by_year.get(year)
    if current is None:
        raise ValueError(f"No report is available for {year}")

    if metric == "revenue_growth":
        previous = reports_by_year.get(year - 1)
        if previous is None:
            raise ValueError(
                f"Revenue growth for {year} requires a report for {year - 1}"
            )
        if (previous.issuer, previous.currency, previous.scale) != (
            current.issuer,
            current.currency,
            current.scale,
        ):
            raise ValueError("Revenue growth inputs must use the same issuer and units")

        previous_revenue = _get_fact(previous, "revenue")
        current_revenue = _get_fact(current, "revenue")
        if previous_revenue.unit != current_revenue.unit:
            raise ValueError("Revenue growth inputs must use the same unit")
        if previous_revenue.amount == 0:
            raise ValueError(
                "Revenue growth is undefined when prior-year revenue is zero"
            )

        value = (
            (current_revenue.amount - previous_revenue.amount)
            / previous_revenue.amount
            * Decimal(100)
        ).quantize(_PRECISION, rounding=ROUND_HALF_UP)

        warnings = ()
        if previous.accounting_standard != current.accounting_standard:
            warnings = (
                f"Accounting standard changed between {year - 1} ({previous.accounting_standard}) "
                f"and {year} ({current.accounting_standard}).",
            )

        return MetricAnswer(
            metric=metric,
            year=year,
            value=str(value),
            unit="percent",
            formula="(current-year revenue - prior-year revenue) / prior-year revenue * 100",
            inputs=(
                _metric_input(previous, previous_revenue),
                _metric_input(current, current_revenue),
            ),
            warnings=warnings,
        )

    if metric == "net_profit_margin":
        revenue = _get_fact(current, "revenue")
        net_profit = _get_fact(current, "net_profit")
        if revenue.amount == 0:
            raise ValueError("Net profit margin is undefined when revenue is zero")
        if revenue.unit != net_profit.unit:
            raise ValueError("Net profit and revenue must use the same unit")

        value = (net_profit.amount / revenue.amount * Decimal(100)).quantize(
            _PRECISION, rounding=ROUND_HALF_UP
        )
        return MetricAnswer(
            metric=metric,
            year=year,
            value=str(value),
            unit="percent",
            formula="net profit / revenue * 100",
            inputs=(
                _metric_input(current, net_profit),
                _metric_input(current, revenue),
            ),
        )

    if metric == "pretax_margin":
        revenue = _get_fact(current, "revenue")
        pretax = _get_fact(current, "pretax_profit")
        if revenue.amount == 0:
            raise ValueError("Pre-tax margin is undefined when revenue is zero")
        if revenue.unit != pretax.unit:
            raise ValueError("Pre-tax profit and revenue must use the same unit")

        value = (pretax.amount / revenue.amount * Decimal(100)).quantize(
            _PRECISION, rounding=ROUND_HALF_UP
        )
        return MetricAnswer(
            metric=metric,
            year=year,
            value=str(value),
            unit="percent",
            formula="profit before tax / revenue * 100",
            inputs=(
                _metric_input(current, pretax),
                _metric_input(current, revenue),
            ),
        )

    if metric == "roe":
        net_profit = _get_fact(current, "net_profit")
        equity = _get_fact(current, "total_equity")
        if equity.amount == 0:
            raise ValueError("ROE is undefined when total equity is zero")
        if net_profit.unit != equity.unit:
            raise ValueError("Net profit and total equity must use the same unit")

        value = (net_profit.amount / equity.amount * Decimal(100)).quantize(
            _PRECISION, rounding=ROUND_HALF_UP
        )
        return MetricAnswer(
            metric=metric,
            year=year,
            value=str(value),
            unit="percent",
            formula="net profit / total shareholders' equity * 100",
            inputs=(
                _metric_input(current, net_profit),
                _metric_input(current, equity),
            ),
        )

    raise ValueError(f"Unsupported metric: {metric}")


def compare_peers(
    metric: str,
    year: int,
    reports: Sequence[AnnualReport],
    issuers: Sequence[str],
) -> dict:
    """Compare a deterministic metric across peer issuers with cross-standard warnings."""
    if len(issuers) < 2:
        raise ValueError("compare_peers requires at least two issuers")

    results = {}
    standards = set()
    for issuer in issuers:
        answer = calculate_metric(metric, year, reports, issuer=issuer)
        results[issuer] = answer
        for inp in answer.inputs:
            if inp.citation.accounting_standard:
                standards.add(inp.citation.accounting_standard)

    warnings = []
    if len(standards) > 1:
        warnings.append(
            f"Cross-standard comparison ({', '.join(sorted(standards))}): "
            "metric definitions may differ between accounting standards."
        )

    first, second = issuers[0], issuers[1]
    spread = (Decimal(results[first].value) - Decimal(results[second].value)).quantize(
        _PRECISION, rounding=ROUND_HALF_UP
    )

    return {
        "metric": metric,
        "year": year,
        "results": results,
        "spread_percentage_points": f"{first} minus {second} = {spread} pp",
        "warnings": tuple(warnings),
    }
