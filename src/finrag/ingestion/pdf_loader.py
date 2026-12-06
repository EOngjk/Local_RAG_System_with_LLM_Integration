"""Universal local PDF-to-Markdown loader for annual reports (e.g., HKEX / global filings)."""

import pymupdf4llm
import re
from pathlib import Path
from typing import Optional, Sequence, Tuple

from finrag.ingestion.chunker import chunk_markdown_pages
from finrag.models import AnnualReport


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")


def extract_pdf_markdown_pages(
    pdf_path: Path,
    *,
    page_numbers: Optional[Sequence[int]] = None,
) -> Tuple[Tuple[int, str], ...]:
    """Convert a local PDF into `(1_based_page_number, markdown_text)` tuples."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    kwargs = {"page_chunks": True}
    if page_numbers is not None:
        kwargs["pages"] = list(page_numbers)

    raw_pages = pymupdf4llm.to_markdown(str(pdf_path), **kwargs)

    pages = []
    for idx, item in enumerate(raw_pages, start=1):
        metadata = item.get("metadata", {}) if isinstance(item, dict) else {}
        page_num = int(metadata.get("page", idx))
        text = item.get("text", "") if isinstance(item, dict) else str(item)
        if text.strip():
            pages.append((page_num, text))

    return tuple(pages)


def load_pdf_as_report(
    pdf_path: Path,
    *,
    issuer: str,
    year: int,
    ticker: str = "",
    currency: str = "USD",
    scale: str = "million",
    accounting_standard: str = "Unknown",
    filing_type: str = "Annual Report (PDF)",
    page_numbers: Optional[Sequence[int]] = None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> AnnualReport:
    """Load a local annual report PDF into a structured `AnnualReport` with Markdown chunks."""
    pages = extract_pdf_markdown_pages(pdf_path, page_numbers=page_numbers)
    prefix = f"{_slugify(ticker or issuer)}-{year}"
    passages = chunk_markdown_pages(
        pages,
        source_prefix=prefix,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return AnnualReport(
        id=f"{prefix}-annual-report",
        issuer=issuer.strip(),
        ticker=ticker.strip().upper(),
        title=f"{issuer.strip()} Annual Report {year}",
        year=year,
        currency=currency.strip().upper(),
        scale=scale.strip(),
        accounting_standard=accounting_standard.strip(),
        filing_type=filing_type,
        source_label=f"Local PDF: {pdf_path.name}",
        source_url=None,
        facts={},  # Audited numeric facts can be attached via XBRL or verified JSON
        passages=passages,
    )