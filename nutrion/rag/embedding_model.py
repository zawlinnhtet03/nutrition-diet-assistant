"""Provider-agnostic instrumented embeddings (inspired by atenxion-rag-service)."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.embeddings import Embeddings

from nutrion.config import get_logger, get_settings

logger = get_logger("nutrion.rag.embedding_model")

DEFAULT_EMBEDDING_MODELS = {
    "gemini": "models/gemini-embedding-001",
    "openrouter": "openai/text-embedding-3-small",
    "openai": "text-embedding-3-small",
}


class InstrumentedEmbeddings(Embeddings):
    """Wraps a LangChain Embeddings client with latency logging and Gemini dimensionality support."""

    def __init__(
        self,
        delegate: Embeddings,
        model_name: str,
        *,
        output_dimensionality: int | None = None,
        is_gemini: bool = False,
    ):
        self._delegate = delegate
        self._model_name = model_name
        self._output_dimensionality = output_dimensionality
        self._is_gemini = is_gemini

    def embed_query(self, text: str) -> list[float]:
        start = time.perf_counter()
        try:
            if self._is_gemini and self._output_dimensionality:
                vec = self._delegate.embed_query(
                    text,
                    task_type="retrieval_query",
                    output_dimensionality=self._output_dimensionality,
                )
            else:
                vec = self._delegate.embed_query(text)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.debug(
                "embed_query ok | model=%s | dim=%d | latency_ms=%.1f",
                self._model_name,
                len(vec),
                elapsed_ms,
            )
            return vec
        except Exception as exc:
            logger.error("embed_query failed | model=%s | error=%s", self._model_name, exc)
            raise

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        start = time.perf_counter()
        try:
            if self._is_gemini and self._output_dimensionality:
                vecs = self._delegate.embed_documents(
                    texts,
                    task_type="retrieval_document",
                    output_dimensionality=self._output_dimensionality,
                )
            else:
                vecs = self._delegate.embed_documents(texts)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            dim = len(vecs[0]) if vecs else 0
            logger.info(
                "embed_documents ok | model=%s | count=%d | dim=%d | latency_ms=%.1f",
                self._model_name,
                len(vecs),
                dim,
                elapsed_ms,
            )
            return vecs
        except Exception as exc:
            logger.error("embed_documents failed | model=%s | error=%s", self._model_name, exc)
            raise


def resolve_embedding_provider(explicit_provider: str | None = None) -> str:
    settings = get_settings()
    provider = (
        explicit_provider or settings.embedding_provider or settings.llm_provider or ""
    ).strip().lower()
    if provider in ("google", "googlegenai", "gemini"):
        return "gemini"
    if provider in ("openrouter", "openai"):
        return provider

    if settings.google_api_key:
        return "gemini"
    if settings.openrouter_api_key:
        return "openrouter"
    if settings.openai_api_key:
        return "openai"
    return "gemini"


def _normalize_gemini_embedding_model(model_name: str | None) -> str:
    default = DEFAULT_EMBEDDING_MODELS["gemini"]
    if not model_name:
        return default
    raw = model_name.strip()
    base = raw.removeprefix("models/")
    # Reject foreign OpenRouter/OpenAI IDs and retired text-embedding-004
    if "/" in base or "text-embedding-3" in base or base == "text-embedding-004":
        logger.warning(
            "Embedding model %r is unsupported on Gemini v1beta; using %s", model_name, default
        )
        return default
    return f"models/{base}"


def get_gemini_embeddings(
    model_name: str | None = None,
    api_key: str | None = None,
    dimensions: int | None = None,
) -> InstrumentedEmbeddings:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    settings = get_settings()
    key = api_key or settings.google_api_key
    if not key:
        raise ValueError("GOOGLE_API_KEY is not set.")
    chosen = _normalize_gemini_embedding_model(model_name or settings.embedding_model)
    dim = dimensions if dimensions is not None else settings.embedding_dimensions
    delegate = GoogleGenerativeAIEmbeddings(model=chosen, google_api_key=key)
    return InstrumentedEmbeddings(
        delegate,
        chosen,
        output_dimensionality=dim,
        is_gemini=True,
    )


def get_openrouter_embeddings(
    model_name: str | None = None,
    api_key: str | None = None,
    dimensions: int | None = None,
) -> InstrumentedEmbeddings:
    from langchain_openai import OpenAIEmbeddings

    settings = get_settings()
    key = api_key or settings.openrouter_api_key
    if not key:
        raise ValueError("OPENROUTER_API_KEY is not set.")
    chosen = model_name or settings.embedding_model or DEFAULT_EMBEDDING_MODELS["openrouter"]
    if chosen.startswith("models/gemini"):
        chosen = DEFAULT_EMBEDDING_MODELS["openrouter"]
    dim = dimensions if dimensions is not None else settings.embedding_dimensions
    kwargs: dict[str, Any] = {
        "model": chosen,
        "api_key": key,
        "base_url": settings.openrouter_base_url,
        "check_embedding_ctx_length": False,
    }
    if dim:
        kwargs["dimensions"] = dim
    return InstrumentedEmbeddings(OpenAIEmbeddings(**kwargs), chosen)


def get_openai_embeddings(
    model_name: str | None = None,
    api_key: str | None = None,
    dimensions: int | None = None,
) -> InstrumentedEmbeddings:
    from langchain_openai import OpenAIEmbeddings

    settings = get_settings()
    key = api_key or settings.openai_api_key
    if not key:
        raise ValueError("OPENAI_API_KEY is not set.")
    chosen = model_name or settings.embedding_model or DEFAULT_EMBEDDING_MODELS["openai"]
    if "/" in chosen:
        chosen = DEFAULT_EMBEDDING_MODELS["openai"]
    dim = dimensions if dimensions is not None else settings.embedding_dimensions
    kwargs: dict[str, Any] = {"model": chosen, "api_key": key}
    if dim:
        kwargs["dimensions"] = dim
    return InstrumentedEmbeddings(OpenAIEmbeddings(**kwargs), chosen)


def get_embeddings(
    model_name: str | None = None,
    api_key: str | None = None,
    *,
    provider: str | None = None,
    dimensions: int | None = None,
) -> InstrumentedEmbeddings:
    resolved = resolve_embedding_provider(provider)
    if resolved == "gemini":
        return get_gemini_embeddings(model_name=model_name, api_key=api_key, dimensions=dimensions)
    if resolved == "openai":
        return get_openai_embeddings(model_name=model_name, api_key=api_key, dimensions=dimensions)
    return get_openrouter_embeddings(model_name=model_name, api_key=api_key, dimensions=dimensions)
