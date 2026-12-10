"""Retrieval evaluation metrics: Recall@k, MRR, Precision@k, and NDCG@k."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from finrag.models import AnnualReport, PassageMatch
from finrag.retrieval.bm25 import search_passages


def _ndcg_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_search(
    cases: Sequence[dict],
    reports: Sequence[AnnualReport],
    top_k: int = 3,
    retriever_fn: Callable[[str, Sequence[AnnualReport], int], Sequence[PassageMatch]]
    | None = None,
) -> dict:
    """Evaluate a retriever over labeled `(query, relevant_passage_ids)` cases."""
    if not cases:
        raise ValueError("At least one evaluation case is required")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    search_fn = retriever_fn or search_passages

    recalls = []
    reciprocal_ranks = []
    precisions = []
    ndcgs = []

    for case in cases:
        query = case.get("query")
        relevant_ids = case.get("relevant_passage_ids")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Evaluation cases must include a query")
        if not isinstance(relevant_ids, list) or not relevant_ids:
            raise ValueError("Evaluation cases must list relevant passage ids")

        relevant = set(relevant_ids)
        ranked_ids = [item.passage_id for item in search_fn(query, reports, top_k)]
        hits = [
            index
            for index, passage_id in enumerate(ranked_ids, start=1)
            if passage_id in relevant
        ]

        matched_count = len(set(ranked_ids) & relevant)
        recalls.append(matched_count / float(len(relevant)))
        reciprocal_ranks.append(1.0 / hits[0] if hits else 0.0)
        precisions.append(matched_count / float(top_k))
        ndcgs.append(_ndcg_at_k(ranked_ids, relevant, top_k))

    case_count = float(len(cases))
    return {
        "cases": len(cases),
        "top_k": top_k,
        "recall_at_k": round(sum(recalls) / case_count, 4),
        "mean_reciprocal_rank": round(sum(reciprocal_ranks) / case_count, 4),
        "precision_at_k": round(sum(precisions) / case_count, 4),
        "ndcg_at_k": round(sum(ndcgs) / case_count, 4),
    }


def benchmark_retrievers(
    cases: Sequence[dict],
    reports: Sequence[AnnualReport],
    retrievers: dict,
    *,
    top_k: int = 3,
) -> dict:
    """Run `evaluate_search` across multiple named retrievers for side-by-side comparison."""
    return {
        name: evaluate_search(cases, reports, top_k=top_k, retriever_fn=fn)
        for name, fn in retrievers.items()
    }
