"""Hybrid retriever: BM25 + ChromaDB Dense Search fused via RRF + FlashRank reranking."""

from dataclasses import replace
from typing import Dict, Optional, Sequence, Tuple

from finrag.models import AnnualReport, PassageMatch
from finrag.retrieval.bm25 import search_passages
from finrag.retrieval.reranker import rerank_matches
from finrag.retrieval.vector_store import FilingVectorStore


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[PassageMatch]],
    *,
    k: int = 60,
    weights: Optional[Sequence[float]] = None,
) -> Tuple[PassageMatch, ...]:
    """Fuse multiple ranked match lists into one ranking using Reciprocal Rank Fusion."""
    if not ranked_lists:
        return ()
    active_weights = list(weights) if weights is not None else [1.0] * len(ranked_lists)
    if len(active_weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    rrf_scores: Dict[str, float] = {}
    best_match: Dict[str, PassageMatch] = {}

    for weight, matches in zip(active_weights, ranked_lists):
        for rank, match in enumerate(matches, start=1):
            rrf_scores[match.passage_id] = (
                rrf_scores.get(match.passage_id, 0.0) + weight / float(k + rank)
            )
            if match.passage_id not in best_match:
                best_match[match.passage_id] = match

    fused = [
        replace(best_match[pid], score=score)
        for pid, score in rrf_scores.items()
    ]
    fused.sort(key=lambda m: (-m.score, m.citation.year, m.passage_id))
    return tuple(fused)


class HybridRetriever:
    """Combines sparse BM25 + dense ChromaDB with RRF and optional FlashRank reranking."""

    def __init__(
        self,
        reports: Sequence[AnnualReport],
        vector_store: FilingVectorStore,
    ) -> None:
        self.reports = tuple(reports)
        self.vector_store = vector_store

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        year: Optional[int] = None,
        ticker: Optional[str] = None,
        use_reranker: bool = True,
        candidate_multiplier: int = 3,
    ) -> Tuple[PassageMatch, ...]:
        """Run Hybrid RRF retrieval with optional metadata pre-filtering and reranking."""
        candidate_k = max(top_k * candidate_multiplier, 10)

        sparse_hits = search_passages(
            query,
            self.reports,
            top_k=candidate_k,
            year=year,
            issuer=ticker,
        )
        dense_hits = self.vector_store.search_dense(
            query,
            top_k=candidate_k,
            year=year,
            ticker=ticker,
        )

        fused = reciprocal_rank_fusion([sparse_hits, dense_hits])
        if not fused:
            return ()

        if use_reranker:
            return rerank_matches(query, fused[:candidate_k], top_n=top_k)
        return fused[:top_k]