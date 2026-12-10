"""Retrieval engines (baseline BM25 + Phase 2 hybrid RRF & reranking)."""

from finrag.retrieval.bm25 import search_passages

__all__ = ["search_passages"]
