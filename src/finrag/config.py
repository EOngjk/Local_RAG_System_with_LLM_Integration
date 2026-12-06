"""Environment-driven settings for finrag.

Supports both cloud API execution (Google Gemini, recommended for laptops)
and local offline execution (Ollama / FastEmbed) via a single `.env` file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Validated runtime configuration for LLM, embeddings, paths, and retrieval."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    llm_provider: Literal["gemini", "ollama"] = "gemini"
    embedding_provider: Literal["gemini", "ollama", "fastembed"] = "gemini"

    # Google Gemini API (primary)
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-3.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"

    # Optional local Ollama fallback
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_embedding_model: str = "nomic-embed-text"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"

    # Retrieval & Agentic RAG bounds
    default_top_k: int = Field(default=5, ge=1)
    rerank_top_n: int = Field(default=3, ge=1)
    max_crag_retries: int = Field(default=2, ge=1)

    # SEC EDGAR fair-access header
    sec_user_agent: str = "FinRAG-Portfolio/0.2 (contact@example.com)"

    # Workspace data directories
    data_dir: Path = PROJECT_ROOT / "data"
    demo_dir: Path = PROJECT_ROOT / "data" / "demo"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    raw_pdfs_dir: Path = PROJECT_ROOT / "data" / "raw_pdfs"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"

    def validate_for_llm(self) -> None:
        """Raise a clear actionable error before making an LLM call."""
        if self.llm_provider == "gemini":
            if not self.gemini_api_key:
                raise ValueError(
                    "GEMINI_API_KEY is missing. Copy .env.example to .env and set "
                    "GEMINI_API_KEY, or switch to LLM_PROVIDER=ollama for local mode."
                )

    def validate_for_embeddings(self) -> None:
        """Raise a clear actionable error before generating embeddings."""
        if self.embedding_provider == "gemini":
            if not self.gemini_api_key:
                raise ValueError(
                    "GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini. "
                    "Set GEMINI_API_KEY in .env or switch to EMBEDDING_PROVIDER=fastembed|ollama."
                )

    def safe_summary(self) -> dict:
        """Return a display-safe summary with secrets redacted."""
        has_gemini_key = bool(
            self.gemini_api_key
        )
        return {
            "llm_provider": self.llm_provider,
            "active_chat_model": (
                self.gemini_model if self.llm_provider == "gemini" else self.ollama_model
            ),
            "embedding_provider": self.embedding_provider,
            "active_embedding_model": {
                "gemini": self.gemini_embedding_model,
                "ollama": self.ollama_embedding_model,
                "fastembed": self.fastembed_model,
            }[self.embedding_provider],
            "gemini_api_key_configured": has_gemini_key,
            "ollama_base_url": self.ollama_base_url,
            "default_top_k": self.default_top_k,
            "rerank_top_n": self.rerank_top_n,
            "max_crag_retries": self.max_crag_retries,
        }


def load_settings(env_file: Optional[Path] = None) -> Settings:
    """Load settings from `.env` and environment variables."""
    if env_file is not None:
        return Settings(_env_file=env_file)
    return Settings()
