"""Centralized configuration and logging for Nutrion."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


_ENV_LOADED = False


def load_env(dotenv_path: Path | None = None, *, force: bool = False) -> None:
    """Load environment variables from .env once per process (unless force=True)."""
    global _ENV_LOADED
    if _ENV_LOADED and not force and dotenv_path is None:
        return
    target = dotenv_path or (PROJECT_ROOT / ".env")
    load_dotenv(dotenv_path=target if target.is_file() else None)
    if dotenv_path is None:
        _ENV_LOADED = True


def sync_streamlit_secrets(secrets: Any) -> None:
    """Copy flat Streamlit secrets into os.environ without overwriting existing values."""
    if secrets is None:
        return
    try:
        for key, value in secrets.items():
            if isinstance(value, (dict, list)):
                continue
            os.environ.setdefault(str(key), str(value))
    except Exception:
        logging.getLogger("nutrion.config").debug("Streamlit secrets unavailable locally")


def resolve_model_dir() -> Path:
    override = os.getenv("NUTRION_MODEL_DIR")
    if override:
        return Path(override).expanduser().resolve()
    for candidate in (PROJECT_ROOT / "model_weights", Path.cwd() / "model_weights"):
        if candidate.is_dir():
            return candidate
    return PROJECT_ROOT / "model_weights"


def resolve_rag_config_path() -> Path:
    override = os.getenv("NUTRION_RAG_CONFIG")
    if override:
        return Path(override).expanduser().resolve()
    for candidate in (PROJECT_ROOT / "rag" / "config.yaml", Path.cwd() / "rag" / "config.yaml"):
        if candidate.is_file():
            return candidate
    return PROJECT_ROOT / "rag" / "config.yaml"


def get_supabase_url(config_fallback: str | None = None) -> str | None:
    return (
        os.getenv("SUPABASE_URL")
        or os.getenv("NEXT_PUBLIC_SUPABASE_URL")
        or (config_fallback or None)
    )


def get_supabase_public_key(config_fallback: str | None = None) -> str | None:
    """Return client-safe Supabase key (sb_publishable_... preferred; legacy anon supported)."""
    publishable = os.getenv("SUPABASE_PUBLISHABLE_KEY") or os.getenv(
        "NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY"
    )
    if publishable:
        if publishable.startswith("sb_secret_"):
            raise ValueError(
                "SUPABASE_PUBLISHABLE_KEY contains a secret key (sb_secret_...). "
                "Move it to SUPABASE_SECRET_KEY and use your sb_publishable_... key here."
            )
        return publishable

    legacy = (
        os.getenv("SUPABASE_ANON_KEY")
        or os.getenv("NEXT_PUBLIC_SUPABASE_ANON_KEY")
        or os.getenv("SUPABASE_KEY")
        or (config_fallback or None)
    )
    if legacy:
        logging.getLogger("nutrion.config").warning(
            "Using legacy Supabase anon key. Migrate to SUPABASE_PUBLISHABLE_KEY (sb_publishable_...)."
        )
    return legacy


def get_supabase_server_key(config_fallback: str | None = None) -> str | None:
    """Return server-side Supabase key (sb_secret_... preferred; falls back to legacy/public)."""
    secret = os.getenv("SUPABASE_SECRET_KEY")
    if secret:
        return secret

    legacy_service = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if legacy_service:
        logging.getLogger("nutrion.config").warning(
            "Using legacy SUPABASE_SERVICE_ROLE_KEY. Migrate to SUPABASE_SECRET_KEY (sb_secret_...)."
        )
        return legacy_service

    return get_supabase_public_key(config_fallback)


@dataclass(frozen=True)
class Settings:
    supabase_url: str | None
    supabase_public_key: str | None
    supabase_server_key: str | None
    database_url: str | None
    google_api_key: str | None
    openai_api_key: str | None
    openrouter_api_key: str | None
    openrouter_base_url: str
    mistral_api_key: str | None
    mistral_model: str
    fdc_api_key: str
    llm_provider: str
    embedding_provider: str
    llm_model: str | None
    embedding_model: str | None
    embedding_dimensions: int | None
    plan_llm_model: str | None
    extract_llm_model: str | None
    agent_llm_model: str
    rerank_url: str | None
    rerank_model: str | None
    rerank_api_key: str | None
    disable_rag: bool
    session_timeout_minutes: int
    user_agent: str
    model_dir: Path
    rag_config_path: Path


def get_settings() -> Settings:
    """Read current environment into a typed Settings snapshot."""
    load_env()
    try:
        timeout_min = int(os.getenv("SESSION_TIMEOUT_MINUTES", "30"))
    except ValueError:
        timeout_min = 30

    raw_dim = os.getenv("EMBEDDING_DIMENSIONS", "").strip()
    try:
        embedding_dim = int(raw_dim) if raw_dim else None
    except ValueError:
        embedding_dim = None

    return Settings(
        supabase_url=get_supabase_url(),
        supabase_public_key=get_supabase_public_key(),
        supabase_server_key=get_supabase_server_key(),
        database_url=os.getenv("DATABASE_URL") or None,
        google_api_key=os.getenv("GOOGLE_API_KEY") or None,
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
        openrouter_base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        mistral_api_key=(
            os.getenv("MISTRAL_API_KEY")
            or os.getenv("MISTRALAI_API_KEY")
            or os.getenv("MISTRAL_TOKEN")
            or None
        ),
        mistral_model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
        fdc_api_key=os.getenv("FDC_API_KEY", ""),
        llm_provider=(os.getenv("LLM_PROVIDER") or "").strip().lower(),
        embedding_provider=(os.getenv("EMBEDDING_PROVIDER") or "").strip().lower(),
        llm_model=os.getenv("LLM_MODEL") or None,
        embedding_model=os.getenv("EMBEDDING_MODEL") or None,
        embedding_dimensions=embedding_dim,
        plan_llm_model=os.getenv("PLAN_LLM_MODEL") or None,
        extract_llm_model=os.getenv("EXTRACT_LLM_MODEL") or None,
        agent_llm_model=os.getenv("AGENT_LLM_MODEL", "gemini-2.5-flash"),
        rerank_url=os.getenv("RERANK_URL") or None,
        rerank_model=os.getenv("RERANK_MODEL") or None,
        rerank_api_key=os.getenv("RERANK_API_KEY") or os.getenv("COHERE_API_KEY") or None,
        disable_rag=os.getenv("DISABLE_RAG", "").strip().lower() in ("1", "true", "yes"),
        session_timeout_minutes=max(1, timeout_min),
        user_agent=os.getenv(
            "USER_AGENT",
            "Nutrion/0.2 (https://github.com/zawlinnhtet03/nutrition-diet-assistant)",
        ),
        model_dir=resolve_model_dir(),
        rag_config_path=resolve_rag_config_path(),
    )


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logging.getLogger("nutrion").handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        root = logging.getLogger("nutrion")
        root.addHandler(handler)
        root.setLevel(os.getenv("NUTRION_LOG_LEVEL", "INFO").upper())
    return logger
