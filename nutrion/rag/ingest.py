"""CLI entrypoint for incremental, structure-aware KB ingestion into Supabase pgvector."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from nutrion.config import get_logger, get_settings, resolve_rag_config_path
from nutrion.rag.config_loader import load_config
from nutrion.rag.document_loader import load_documents_from_sources
from nutrion.rag.embedding_model import get_embeddings, resolve_embedding_provider
from nutrion.rag.text_splitter import split_documents
from nutrion.rag.vector_store import get_vector_store

logger = get_logger("nutrion.rag.ingest")


def ingest(
    config_path: str | Path | None = None,
    api_key: str | None = None,
    *,
    cleanup: bool = True,
    chunk_strategy: str | None = None,
) -> dict[str, int]:
    settings = get_settings()
    os.environ.setdefault("USER_AGENT", settings.user_agent)

    cfg_path = Path(config_path) if config_path else resolve_rag_config_path()
    cfg = load_config(cfg_path)

    sources = cfg.get("data_ingestion", {}).get("document_sources", [])
    docs = load_documents_from_sources(sources)
    if not docs:
        logger.warning("No documents found to ingest. Check data_ingestion.document_sources in %s", cfg_path)
        return {"num_added": 0, "num_skipped": 0, "num_deleted": 0}

    chunking = cfg["data_ingestion"]["chunking"]
    strategy = chunk_strategy or chunking.get("strategy", "markdown_header")
    splits = split_documents(
        docs,
        strategy=strategy,
        chunk_size=int(chunking["chunk_size"]),
        chunk_overlap=int(chunking["chunk_overlap"]),
    )
    logger.info(
        "Prepared %d docs -> %d chunks (strategy=%s, size=%d, overlap=%d)",
        len(docs),
        len(splits),
        strategy,
        int(chunking["chunk_size"]),
        int(chunking["chunk_overlap"]),
    )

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
    stats = vs.upsert_documents(splits, cleanup=cleanup)
    logger.info("Ingestion complete | %s", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally ingest nutrition KB into Supabase.")
    parser.add_argument("--config", type=str, default=None, help="Path to rag/config.yaml")
    parser.add_argument(
        "--strategy",
        choices=["markdown_header", "recursive"],
        default=None,
        help="Override chunking strategy",
    )
    parser.add_argument(
        "--no-cleanup",
        action="store_true",
        help="Do not prune stale chunks for re-ingested sources",
    )
    args = parser.parse_args()
    stats = ingest(
        config_path=args.config,
        cleanup=not args.no_cleanup,
        chunk_strategy=args.strategy,
    )
    print(f"Ingestion summary: {stats}")


if __name__ == "__main__":
    main()
