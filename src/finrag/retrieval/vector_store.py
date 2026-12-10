"""
Turns data from chunked Annual Reports (data/processed/sec_filings.json) into a persisten ChromaDB dense vector index at data/index/chroma/

Persistent ChromaDB vector store with metadata pre-filtering and batched indexing.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chromadb

from finrag.config import Settings, load_settings
from finrag.llm import get_embedding_model
from finrag.models import AnnualReport, Citation, PassageMatch

COLLECTION_NAME = "financial_filings"


def _embed_documents(embedding_model: Any, texts: list[str]) -> list[list[float]]:
    """Support both LangChain embedding models and FastEmbed ONNX models."""
    if hasattr(embedding_model, "embed_documents"):
        return embedding_model.embed_documents(texts)
    # FastEmbed TextEmbedding returns an iterator of numpy arrays
    return [vec.tolist() for vec in embedding_model.embed(texts)]


def _embed_query(embedding_model: Any, query: str) -> list[float]:
    if hasattr(embedding_model, "embed_query"):
        return embedding_model.embed_query(query)
    return next(iter(embedding_model.embed([query]))).tolist()


def _build_where_filter(
    *,
    year: int | None = None,
    ticker: str | None = None,
    chunk_type: str | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB `where` clause (uses `$and` when 2+ filters are active)."""
    clauses: list[dict[str, Any]] = []
    if year is not None:
        clauses.append({"year": int(year)})
    if ticker:
        clauses.append({"ticker": ticker.strip().upper()})
    if chunk_type:
        clauses.append({"chunk_type": chunk_type.strip().lower()})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class FilingVectorStore:
    """Thin wrapper over a persistent ChromaDB collection for financial filings."""

    def __init__(
        self,
        persist_dir: Path | None = None,
        settings: Settings | None = None,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.settings = settings or load_settings()
        self.persist_dir = persist_dir or (self.settings.index_dir / "chroma")
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def index_reports(
        self,
        reports: Sequence[AnnualReport],
        *,
        batch_size: int = 50,
    ) -> dict[str, int]:
        """Incrementally embed and upsert new passages into ChromaDB."""
        existing_ids = set(self.collection.get(include=[])["ids"])

        new_ids: list[str] = []
        new_docs: list[str] = []
        new_metas: list[dict[str, Any]] = []

        for report in reports:
            for passage in report.passages:
                if passage.id in existing_ids:
                    continue
                new_ids.append(passage.id)
                # Prepend section context so embeddings capture the heading + text
                new_docs.append(
                    f"[{report.ticker or report.issuer} {report.year} | {passage.section}]\n{passage.text}"
                )
                new_metas.append(
                    {
                        "source_id": report.id,
                        "title": report.title,
                        "issuer": report.issuer,
                        "ticker": report.ticker.upper(),
                        "year": int(report.year),
                        "page": int(passage.page),
                        "section": passage.section,
                        "chunk_type": passage.chunk_type,
                        "source_label": report.source_label,
                        "source_url": report.source_url or "",
                        "accounting_standard": report.accounting_standard,
                        "raw_text": passage.text,
                    }
                )

        if not new_ids:
            return {
                "added": 0,
                "skipped": len(existing_ids),
                "total": len(existing_ids),
            }

        embedding_model = get_embedding_model(self.settings)
        for start in range(0, len(new_ids), batch_size):
            end = start + batch_size
            vectors = _embed_documents(embedding_model, new_docs[start:end])
            self.collection.add(
                ids=new_ids[start:end],
                documents=new_docs[start:end],
                embeddings=vectors,
                metadatas=new_metas[start:end],
            )

        return {
            "added": len(new_ids),
            "skipped": len(existing_ids),
            "total": self.collection.count(),
        }

    def search_dense(
        self,
        query: str,
        *,
        top_k: int = 5,
        year: int | None = None,
        ticker: str | None = None,
        chunk_type: str | None = None,
    ) -> tuple[PassageMatch, ...]:
        """Run cosine similarity search with optional metadata pre-filtering."""
        if not query or not query.strip():
            raise ValueError("Search query must not be empty")
        if self.collection.count() == 0:
            return ()

        embedding_model = get_embedding_model(self.settings)
        query_vector = _embed_query(embedding_model, query)
        where = _build_where_filter(year=year, ticker=ticker, chunk_type=chunk_type)

        result = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, self.collection.count()),
            where=where,
            include=["metadatas", "distances", "documents"],
        )

        ids = result.get("ids", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        documents = result.get("documents", [[]])[0]

        matches: list[PassageMatch] = []
        for passage_id, meta, dist, doc in zip(ids, metadatas, distances, documents):
            similarity = max(0.0, 1.0 - float(dist))
            citation = Citation(
                source_id=meta["source_id"],
                title=meta["title"],
                year=int(meta["year"]),
                page=int(meta["page"]),
                locator=meta["section"],
                source_label=meta["source_label"],
                source_url=meta["source_url"] or None,
                issuer=meta["issuer"],
                ticker=meta["ticker"] or None,
                accounting_standard=meta["accounting_standard"],
            )
            matches.append(
                PassageMatch(
                    passage_id=passage_id,
                    score=similarity,
                    text=meta.get("raw_text") or doc,
                    citation=citation,
                )
            )

        return tuple(matches)
