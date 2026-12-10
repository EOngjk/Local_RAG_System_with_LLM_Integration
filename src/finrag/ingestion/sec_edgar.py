"""Automated SEC EDGAR fetcher for global 20-F (IFRS) and 10-K (US-GAAP) filings.

Fetches:
1. Audited numeric facts from the SEC XBRL Company Facts API (in USD millions).
2. Narrative filing text from SEC EDGAR HTML archives, chunked via `chunker.py`.
3. Saves normalized JSON compatible with `finrag.tools.fact_store.load_reports()`.
"""

import json
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

from finrag.ingestion.chunker import chunk_markdown_pages
from finrag.models import AnnualReport, NarrativePassage, ReportFact

_MILLION = Decimal(1000000)
_TWO_DP = Decimal("0.01")


@dataclass(frozen=True)
class IssuerProfile:
    ticker: str
    cik: str
    issuer: str
    form_type: str  # "20-F" (foreign/HK-relevant) or "10-K" (US)
    accounting_standard: str  # "IFRS" or "US-GAAP"
    taxonomy: str  # "ifrs-full" or "us-gaap"


# Pre-configured peers (easily extensible to any SEC-reporting issuer)
KNOWN_ISSUERS: dict[str, IssuerProfile] = {
    "HSBC": IssuerProfile(
        ticker="HSBC",
        cik="0001089113",
        issuer="HSBC Holdings plc",
        form_type="20-F",
        accounting_standard="IFRS",
        taxonomy="ifrs-full",
    ),
    "JPM": IssuerProfile(
        ticker="JPM",
        cik="0000019617",
        issuer="JPMorgan Chase & Co.",
        form_type="10-K",
        accounting_standard="US-GAAP",
        taxonomy="us-gaap",
    ),
}

# Ordered XBRL tag fallbacks per canonical metric and taxonomy
XBRL_TAG_MAP: dict[str, dict[str, tuple[str, ...]]] = {
    "us-gaap": {
        "revenue": (
            "RevenuesNetOfInterestExpense",
            "Revenues",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
        ),
        "net_profit": ("NetIncomeLoss", "ProfitLoss"),
        "pretax_profit": (
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            "OperatingIncomeLoss",
        ),
        "total_equity": (
            "StockholdersEquity",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        ),
    },
    "ifrs-full": {
        "revenue": (
            "Revenue",
            "InterestRevenueExpense",
            "RevenueFromContractsWithCustomers",
        ),
        "net_profit": ("ProfitLossAttributableToOwnersOfParent", "ProfitLoss"),
        "pretax_profit": ("ProfitLossBeforeTax", "ProfitLossFromOperatingActivities"),
        "total_equity": ("EquityAttributableToOwnersOfParent", "Equity"),
    },
}

_METRIC_LABELS = {
    "revenue": "Revenue",
    "net_profit": "Profit for the year",
    "pretax_profit": "Profit before tax",
    "total_equity": "Total shareholders' equity",
}


def _sec_headers(user_agent: str) -> dict[str, str]:
    return {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}


def _extract_annual_xbrl_facts(
    company_facts: dict,
    profile: IssuerProfile,
    target_years: Sequence[int],
) -> dict[int, dict[str, ReportFact]]:
    """Extract latest audited annual XBRL facts (in USD millions) per fiscal year."""
    taxonomy_data = company_facts.get("facts", {}).get(profile.taxonomy, {})
    tag_map = XBRL_TAG_MAP[profile.taxonomy]
    target_set = set(target_years)
    facts_by_year: dict[int, dict[str, ReportFact]] = {
        year: {} for year in target_years
    }

    for metric, candidate_tags in tag_map.items():
        for tag in candidate_tags:
            tag_obj = taxonomy_data.get(tag)
            if not tag_obj:
                continue
            usd_entries = tag_obj.get("units", {}).get("USD", [])
            best_per_year: dict[int, tuple[str, Decimal]] = {}

            for entry in usd_entries:
                if entry.get("form") != profile.form_type:
                    continue
                end_date = entry.get("end", "")
                if len(end_date) < 4:
                    continue
                year = int(end_date[:4])
                if year not in target_set:
                    continue
                # For duration metrics (income statement), require full-year (~300+ days)
                start_date = entry.get("start")
                if start_date and entry.get("fp") not in ("FY", None):
                    continue
                val = entry.get("val")
                filed = entry.get("filed", "")
                if val is None:
                    continue

                prev = best_per_year.get(year)
                if prev is None or filed >= prev[0]:
                    amount_m = (Decimal(str(val)) / _MILLION).quantize(
                        _TWO_DP, rounding=ROUND_HALF_UP
                    )
                    best_per_year[year] = (filed, amount_m)

            for year, (_, amount_m) in best_per_year.items():
                if metric not in facts_by_year[year]:
                    facts_by_year[year][metric] = ReportFact(
                        metric=metric,
                        label=_METRIC_LABELS[metric],
                        amount=amount_m,
                        unit="USD million",
                        page=1,
                        locator=f"SEC XBRL ({profile.taxonomy}:{tag})",
                        xbrl_tag=f"{profile.taxonomy}:{tag}",
                    )

    return facts_by_year


def _html_to_markdown_pages(
    html_text: str, max_pages: int = 80
) -> tuple[tuple[int, str], ...]:
    """Convert SEC filing HTML into clean pseudo-pages of Markdown for chunking."""
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(["script", "style", "noscript", "ix:header"]):
        tag.decompose()

    lines: list[str] = []
    for elem in soup.find_all(["h1", "h2", "h3", "p", "div"]):
        # Skip container divs that wrap other block elements to avoid duplicate text
        if elem.name == "div" and elem.find(["p", "div", "table"]):
            continue
        text = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
        if len(text) < 25:
            continue
        if elem.name in ("h1", "h2", "h3"):
            lines.append(f"## {text}")
        else:
            lines.append(text)

    # Group lines into ~3,000-char virtual pages so citations stay granular
    pages: list[tuple[int, str]] = []
    buffer: list[str] = []
    char_count = 0
    page_num = 1

    for line in lines:
        buffer.append(line)
        char_count += len(line)
        if char_count >= 3000:
            pages.append((page_num, "\n\n".join(buffer)))
            buffer.clear()
            char_count = 0
            page_num += 1
            if page_num > max_pages:
                break

    if buffer and page_num <= max_pages:
        pages.append((page_num, "\n\n".join(buffer)))

    return tuple(pages)


def fetch_sec_reports(
    ticker: str,
    *,
    user_agent: str,
    years_count: int = 3,
    max_pages_per_filing: int = 60,
    max_passages_per_filing: int = 200,
) -> tuple[AnnualReport, ...]:
    """Fetch the latest `years_count` annual filings (20-F or 10-K) for a ticker."""
    key = ticker.strip().upper()
    if key not in KNOWN_ISSUERS:
        raise ValueError(
            f"Unsupported ticker {ticker!r}. Known: {sorted(KNOWN_ISSUERS)}"
        )
    profile = KNOWN_ISSUERS[key]
    headers = _sec_headers(user_agent)

    with httpx.Client(headers=headers, timeout=30.0, follow_redirects=True) as client:
        # 1. Fetch submissions list to locate recent 20-F / 10-K filings
        sub_url = f"https://data.sec.gov/submissions/CIK{profile.cik}.json"
        submissions = client.get(sub_url).raise_for_status().json()
        time.sleep(0.15)

        recent = submissions["filings"]["recent"]
        selected: list[
            tuple[int, str, str]
        ] = []  # (fiscal_year, accession, primary_doc)
        seen_years = set()

        for form, accession, doc, report_date in zip(
            recent["form"],
            recent["accessionNumber"],
            recent["primaryDocument"],
            recent["reportDate"],
        ):
            if form != profile.form_type or not report_date:
                continue
            year = int(report_date[:4])
            if year in seen_years:
                continue
            seen_years.add(year)
            selected.append((year, accession, doc))
            if len(selected) >= years_count:
                break

        target_years = [year for year, _, _ in selected]

        # 2. Fetch audited XBRL Company Facts
        facts_url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{profile.cik}.json"
        company_facts = client.get(facts_url).raise_for_status().json()
        time.sleep(0.15)
        facts_by_year = _extract_annual_xbrl_facts(company_facts, profile, target_years)

        # 3. Fetch filing HTML & chunk narrative passages
        reports: list[AnnualReport] = []
        cik_int = str(int(profile.cik))

        for year, accession, primary_doc in selected:
            acc_nodash = accession.replace("-", "")
            filing_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{primary_doc}"
            html_text = client.get(filing_url).raise_for_status().text
            time.sleep(0.15)

            pages = _html_to_markdown_pages(html_text, max_pages=max_pages_per_filing)
            passages: tuple[NarrativePassage, ...] = chunk_markdown_pages(
                pages, source_prefix=f"{profile.ticker.lower()}-{year}"
            )[:max_passages_per_filing]

            reports.append(
                AnnualReport(
                    id=f"{profile.ticker.lower()}-{profile.form_type.lower()}-{year}",
                    issuer=profile.issuer,
                    ticker=profile.ticker,
                    filing_type=f"Form {profile.form_type}",
                    accounting_standard=profile.accounting_standard,
                    title=f"{profile.issuer} Form {profile.form_type} ({year})",
                    year=year,
                    currency="USD",
                    scale="million",
                    source_label=f"SEC EDGAR Form {profile.form_type}",
                    source_url=filing_url,
                    facts=facts_by_year.get(year, {}),
                    passages=passages,
                )
            )

    return tuple(sorted(reports, key=lambda r: r.year))


def save_reports_json(reports: Sequence[AnnualReport], output_path: Path) -> Path:
    """Serialize `AnnualReport` objects to JSON loadable by `fact_store.load_reports()`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reports": [
            {
                "id": r.id,
                "issuer": r.issuer,
                "ticker": r.ticker,
                "filing_type": r.filing_type,
                "accounting_standard": r.accounting_standard,
                "title": r.title,
                "year": r.year,
                "currency": r.currency,
                "scale": r.scale,
                "source_label": r.source_label,
                "source_url": r.source_url,
                "facts": [
                    {
                        "metric": f.metric,
                        "label": f.label,
                        "value": str(f.amount),
                        "unit": f.unit,
                        "page": f.page,
                        "locator": f.locator,
                        "xbrl_tag": f.xbrl_tag,
                    }
                    for f in r.facts.values()
                ],
                "passages": [asdict(p) for p in r.passages],
            }
            for r in reports
        ]
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output_path
