"""BM25 passage retrieval using `rank-bm25` with metadata pre-filtering."""

import re
from typing import List, Optional, Sequence, Tuple

from rank_bm25 import BM25Plus

from finrag.models import AnnualReport, PassageMatch
from finrag.tools.calculator import build_citation

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> List[str]:
    return _TOKEN_PATTERN.findall(text.casefold())


def search_passages(
    query: str,
    reports: Sequence[AnnualReport],
    top_k: int = 3,
    *,
    year: Optional[int] = None,
    issuer: Optional[str] = None,
) -> Tuple[PassageMatch, ...]:
    """Rank narrative passages using BM25plus with optional metadata pre-filtering."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query must not be empty")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    query_tokens = _tokens(query)
    if not query_tokens:
        return ()

    # 1. Pre-filter candidates by metadata (year / issuer)
    issuer_needle = issuer.casefold().strip() if issuer else None
    candidates = []
    corpus_tokens = []

    for report in reports:
        if year is not None and report.year != year:
            continue
        if issuer_needle and (
            issuer_needle not in report.issuer.casefold()
            and report.ticker.casefold() != issuer_needle
        ):
            continue
        for passage in report.passages:
            tokens = _tokens(f"{passage.section} {passage.text}")
            if tokens:
                candidates.append((report, passage))
                corpus_tokens.append(tokens)

    # 2. Score with rank-bm25 (BM25Plus handles small filtered corpora cleanly)
    bm25 = BM25Plus(corpus_tokens)
    scores = bm25.get_scores(query_tokens)

    ranked = [
        PassageMatch(
            passage_id=passage.id,
            score=float(score),
            text=passage.text,
            citation=build_citation(report, passage.page, passage.section),
        )
        for (report, passage), score in zip(candidates, scores)
        if score > 0.0
    ]

    ranked.sort(key=lambda result: (-result.score, result.citation.year, result.passage_id))
    return tuple(ranked[:top_k])
