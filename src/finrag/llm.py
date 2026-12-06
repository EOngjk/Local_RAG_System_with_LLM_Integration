"""Provider-agnostic LLM and Embedding factory (Gemini API primary + Ollama optional).

Design pattern:
- Lazy-imports provider SDKs so unit tests and deterministic tools run without
  requiring every SDK or API key to be present.
- Caches client/model instances by configuration key to avoid reloading models
  on every query (a common latency bug in naive RAG scripts).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

from finrag.config import Settings, load_settings


@lru_cache(maxsize=8)
def _build_chat_model(
    provider: str,
    model_name: str,
    api_key: Optional[str],
    base_url: str,
    temperature: float,
) -> Any:
    if provider == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ImportError(
                "langchain-google-genai is not installed. Run: pip install langchain-google-genai"
            ) from exc
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
        )

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise ImportError(
                "langchain-ollama is not installed. Run: pip install langchain-ollama"
            ) from exc
        return ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM provider: {provider!r}")


@lru_cache(maxsize=8)
def _build_embedding_model(
    provider: str,
    model_name: str,
    api_key: Optional[str],
    base_url: str,
) -> Any:
    if provider == "gemini":
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
        except ImportError as exc:
            raise ImportError(
                "langchain-google-genai is not installed. Run: pip install langchain-google-genai"
            ) from exc
        return GoogleGenerativeAIEmbeddings(
            model=model_name,
            google_api_key=api_key,
        )

    if provider == "ollama":
        try:
            from langchain_ollama import OllamaEmbeddings
        except ImportError as exc:
            raise ImportError(
                "langchain-ollama is not installed. Run: pip install langchain-ollama"
            ) from exc
        return OllamaEmbeddings(
            model=model_name,
            base_url=base_url,
        )

    if provider == "fastembed":
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ImportError(
                "fastembed is not installed. Run: pip install fastembed"
            ) from exc
        return TextEmbedding(model_name=model_name)

    raise ValueError(f"Unsupported embedding provider: {provider!r}")


def get_chat_model(
    settings: Optional[Settings] = None,
    *,
    temperature: float = 0.0,
) -> Any:
    """Return a cached chat model configured from Settings."""
    cfg = settings or load_settings()
    cfg.validate_for_llm()
    model_name = cfg.gemini_model if cfg.llm_provider == "gemini" else cfg.ollama_model
    return _build_chat_model(
        provider=cfg.llm_provider,
        model_name=model_name,
        api_key=cfg.gemini_api_key,
        base_url=cfg.ollama_base_url,
        temperature=temperature,
    )


def get_embedding_model(settings: Optional[Settings] = None) -> Any:
    """Return a cached embedding model configured from Settings."""
    cfg = settings or load_settings()
    cfg.validate_for_embeddings()
    model_name = {
        "gemini": cfg.gemini_embedding_model,
        "ollama": cfg.ollama_embedding_model,
        "fastembed": cfg.fastembed_model,
    }[cfg.embedding_provider]
    return _build_embedding_model(
        provider=cfg.embedding_provider,
        model_name=model_name,
        api_key=cfg.gemini_api_key,
        base_url=cfg.ollama_base_url,
    )


def clear_model_caches() -> None:
    """Clear cached LLM and embedding instances (useful in tests)."""
    _build_chat_model.cache_clear()
    _build_embedding_model.cache_clear()
