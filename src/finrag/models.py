"""Core domain models for financial filings, citations, and grounded answers."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class Citation:
    """Verifiable provenance pointer back to an exact filing page and section."""

    source_id: str
    title: str
    year: int
    page: int
    locator: str
    source_label: str
    source_url: str | None = None
    issuer: str | None = None
    ticker: str | None = None
    accounting_standard: str | None = None


@dataclass(frozen=True)
class ReportFact:
    """Audited numeric fact extracted from a financial statement or XBRL tag."""

    metric: str
    label: str
    amount: Decimal
    unit: str
    page: int
    locator: str
    xbrl_tag: str | None = None


@dataclass(frozen=True)
class NarrativePassage:
    """Chunk of narrative filing text with section and page metadata."""

    id: str
    section: str
    page: int
    text: str
    chunk_type: str = "narrative"


@dataclass(frozen=True)
class AnnualReport:
    """Structured representation of one company's annual report for one fiscal year."""

    id: str
    issuer: str
    title: str
    year: int
    currency: str
    scale: str
    source_label: str
    source_url: str | None
    facts: dict[str, ReportFact]
    passages: tuple[NarrativePassage, ...]
    ticker: str = ""
    filing_type: str = "Annual Report"
    accounting_standard: str = "Unknown"


@dataclass(frozen=True)
class PassageMatch:
    """Ranked search hit returned by a retriever."""

    passage_id: str
    score: float
    text: str
    citation: Citation


@dataclass(frozen=True)
class MetricInput:
    """Single audited input feeding a deterministic financial formula."""

    label: str
    value: str
    unit: str
    citation: Citation


@dataclass(frozen=True)
class MetricAnswer:
    """Deterministic Decimal calculation output with formula and input citations."""

    metric: str
    year: int
    value: str
    unit: str
    formula: str
    inputs: tuple[MetricInput, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class QuestionAnswer:
    """Top-level response envelope returned by the analyst pipeline."""

    intent: str
    content: object
    human_review_required: bool
    notice: str
