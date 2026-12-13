"""CLI entrypoint for ingesting nutrition knowledge-base documents into Supabase Vector Store."""

from __future__ import annotations

import os
from pathlib import Path

from nutrion.config import get_logger, get_settings, resolve_rag_config_path
from nutrion.rag.config_loader import load_config
from nutrion.rag.document_loader import load_documents_from_sources
from nutrion.rag.embedding_model import get_embeddings, resolve_embedding_provider
from nutrion.rag.text_splitter import get_text_splitter
from nutrion.rag.vector_store import get_vector_store

logger = get_logger("nutrion.rag.ingest")


def ingest(config_path: str | Path | None = None, api_key: str | None = None) -> int:
    settings = get_settings()
    os.environ.setdefault("USER_AGENT", settings.user_agent)

    cfg_path = Path(config_path) if config_path else resolve_rag_config_path()
    cfg = load_config(cfg_path)

    sources = cfg.get("data_ingestion", {}).get("document_sources", [])
    docs = load_documents_from_sources(sources)
    if not docs:
        logger.warning("No documents found to ingest. Check data_ingestion.document_sources in %s", cfg_path)
        return 0

    chunking = cfg["data_ingestion"]["chunking"]
    splitter = get_text_splitter(
        chunk_size=chunking["chunk_size"],
        chunk_overlap=chunking["chunk_overlap"],
    )
    splits = splitter.split_documents(docs)
    logger.info("Loaded %d docs -> %d chunks", len(docs), len(splits))

    emb_provider = resolve_embedding_provider()
    providers = cfg.get("providers") or {}
    emb_cfg = providers.get(emb_provider) or cfg.get("gemini") or {}
    emb = get_embeddings(
        model_name=emb_cfg.get("embedding_model"),
        api_key=api_key,
        provider=emb_provider,
        dimensions=emb_cfg.get("embedding_dimensions"),
    )
    vs_cfg = cfg["data_ingestion"]["vector_store"]
    vs = get_vector_store(config=vs_cfg, embedding_function=emb, prefer_secret_key=True)
    vs.add_documents(splits)
    logger.info("Ingested %d chunks into %s vector store.", len(splits), vs_cfg.get("type", "supabase"))
    return len(splits)


if __name__ == "__main__":
    ingest()
