"""Provider-agnostic LLM loader supporting Google Gemini, OpenRouter, and OpenAI."""

from __future__ import annotations

from typing import Any

from nutrion.config import get_logger, get_settings

logger = get_logger("nutrion.rag.llm_model")

DEFAULT_LLM_MODELS = {
    "gemini": "gemini-2.5-flash",
    "openrouter": "google/gemini-2.5-flash",
    "openai": "gpt-4o-mini",
}


def resolve_llm_provider(explicit_provider: str | None = None) -> str:
    settings = get_settings()
    provider = (explicit_provider or settings.llm_provider or "").strip().lower()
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


def _sanitize_model_for_provider(model_name: str | None, provider: str) -> str:
    """Avoid passing a foreign provider's model ID (e.g. 'meta-llama/...') to Gemini or OpenAI."""
    default = DEFAULT_LLM_MODELS.get(provider, "gemini-2.5-flash")
    if not model_name:
        return default
    if provider == "gemini" and "/" in model_name and not model_name.startswith("models/"):
        logger.warning("Ignoring non-Gemini LLM model %r; using %s", model_name, default)
        return default
    if provider == "openai" and "/" in model_name:
        logger.warning("Ignoring non-OpenAI LLM model %r; using %s", model_name, default)
        return default
    return model_name


def get_gemini_llm(model_name: str | None = None, api_key: str | None = None) -> Any:
    from langchain_google_genai import ChatGoogleGenerativeAI

    settings = get_settings()
    key = api_key or settings.google_api_key
    if not key:
        raise ValueError("GOOGLE_API_KEY is not set.")
    chosen = _sanitize_model_for_provider(model_name or settings.llm_model, "gemini")
    return ChatGoogleGenerativeAI(
        model=chosen,
        google_api_key=key,
        temperature=0.1,
    )


def get_openrouter_llm(model_name: str | None = None, api_key: str | None = None) -> Any:
    from langchain_openai import ChatOpenAI

    settings = get_settings()
    key = api_key or settings.openrouter_api_key
    if not key:
        raise ValueError("OPENROUTER_API_KEY is not set.")
    chosen = model_name or settings.llm_model or DEFAULT_LLM_MODELS["openrouter"]
    return ChatOpenAI(
        model=chosen,
        api_key=key,
        base_url=settings.openrouter_base_url,
        temperature=0.1,
        max_tokens=800,
    )


def get_openai_llm(model_name: str | None = None, api_key: str | None = None) -> Any:
    from langchain_openai import ChatOpenAI

    settings = get_settings()
    key = api_key or settings.openai_api_key
    if not key:
        raise ValueError("OPENAI_API_KEY is not set.")
    chosen = _sanitize_model_for_provider(model_name or settings.llm_model, "openai")
    return ChatOpenAI(
        model=chosen,
        api_key=key,
        temperature=0.1,
        max_tokens=800,
    )


def get_llm(
    model_name: str | None = None,
    api_key: str | None = None,
    provider: str | None = None,
) -> Any:
    resolved = resolve_llm_provider(provider)
    if resolved == "gemini":
        return get_gemini_llm(model_name=model_name, api_key=api_key)
    if resolved == "openai":
        return get_openai_llm(model_name=model_name, api_key=api_key)
    return get_openrouter_llm(model_name=model_name, api_key=api_key)
