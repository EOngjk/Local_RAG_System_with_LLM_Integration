"""Lightweight ONNX cross-encoder reranker using FlashRank (no PyTorch required)."""

from dataclasses import replace
from functools import lru_cache
from typing import Sequence, Tuple

from finrag.models import PassageMatch

DEFAULT_RERANKER_MODEL = "ms-marco-MiniLM-L-12-v2"


@lru_cache(maxsize=2)
def _load_ranker(model_name: str):
    try:
        from flashrank import Ranker
    except ImportError as exc:
        raise ImportError(
            "flashrank is not installed. Run: uv pip install flashrank"
        ) from exc
    return Ranker(model_name=model_name)


def rerank_matches(
    query: str,
    matches: Sequence[PassageMatch],
    *,
    top_n: int = 3,
    model_name: str = DEFAULT_RERANKER_MODEL,
) -> Tuple[PassageMatch, ...]:
    """Re-score candidate `PassageMatch`es with a cross-encoder and return top_n."""
    if not matches:
        return ()
    if top_n < 1:
        raise ValueError("top_n must be a positive integer")

    from flashrank import RerankRequest

    ranker = _load_ranker(model_name)
    by_id = {m.passage_id: m for m in matches}
    payload = [
        {"id": m.passage_id, "text": f"{m.citation.locator}: {m.text}"}
        for m in matches
    ]

    ranked = ranker.rerank(RerankRequest(query=query, passages=payload))
    results = []
    for item in ranked[:top_n]:
        original = by_id[item["id"]]
        results.append(replace(original, score=float(item["score"])))

    return tuple(results)