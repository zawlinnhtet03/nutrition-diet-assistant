"""RAG initialization service (provider-aware embeddings, vector store, optional reranker, LCEL pipeline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nutrion.config import get_logger, get_settings, resolve_rag_config_path
from nutrion.rag.config_loader import load_config
from nutrion.rag.embedding_model import get_embeddings, resolve_embedding_provider
from nutrion.rag.llm_model import get_llm, resolve_llm_provider
from nutrion.rag.rag_chain import build_rag_chain
from nutrion.rag.reranker import HttpReranker
from nutrion.rag.vector_store import get_vector_store

logger = get_logger("nutrion.services.rag_service")


def _provider_section(cfg: dict[str, Any], provider: str) -> dict[str, Any]:
    providers = cfg.get("providers") or {}
    if isinstance(providers, dict) and isinstance(providers.get(provider), dict):
        return providers[provider]
    legacy = cfg.get("gemini")
    return legacy if isinstance(legacy, dict) else {}


def _build_optional_reranker(cfg: dict[str, Any]) -> HttpReranker | None:
    settings = get_settings()
    rag_cfg = cfg.get("rag") or {}
    rr_cfg = rag_cfg.get("reranker") or {}
    top_n = int(rag_cfg.get("rerank_top_n", 4))

    url = settings.rerank_url or rr_cfg.get("url") or ""
    model = settings.rerank_model or rr_cfg.get("model") or ""
    enabled = bool(settings.rerank_url and settings.rerank_model) or bool(rr_cfg.get("enabled"))
    if enabled and url and model:
        logger.info("RAG reranker enabled | model=%s | top_n=%d", model, top_n)
        return HttpReranker(
            url=url,
            model=model,
            api_key=settings.rerank_api_key or "",
            top_n=top_n,
        )
    return None


def init_rag(cfg_path: str | Path | None = None) -> dict[str, Any]:
    """Initialize RAG components from config.yaml using the active LLM/embedding provider."""
    path = Path(cfg_path) if cfg_path else resolve_rag_config_path()
    cfg = load_config(path)

    emb_provider = resolve_embedding_provider()
    llm_provider = resolve_llm_provider()
    emb_cfg = _provider_section(cfg, emb_provider)
    llm_cfg = _provider_section(cfg, llm_provider)

    emb = get_embeddings(
        model_name=emb_cfg.get("embedding_model"),
        provider=emb_provider,
        dimensions=emb_cfg.get("embedding_dimensions"),
    )
    vs = get_vector_store(
        config=cfg["data_ingestion"]["vector_store"],
        embedding_function=emb,
        prefer_secret_key=False,
    )

    rag_cfg = cfg.get("rag") or {}
    retrieval_k = int(rag_cfg.get("retrieval_k", 8))
    search_mode = str(rag_cfg.get("search_mode", "hybrid"))
    rrf_k = int(rag_cfg.get("rrf_k", 60))
    retriever = vs.as_retriever(
        search_kwargs={
            "k": retrieval_k,
            "search_mode": search_mode,
            "rrf_k": rrf_k,
        }
    )

    llm = get_llm(model_name=llm_cfg.get("llm_model"), provider=llm_provider)
    reranker = _build_optional_reranker(cfg)
    qa_chain = build_rag_chain(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        reranker=reranker,
    )
    logger.info(
        "RAG initialized | llm_provider=%s | emb_provider=%s | mode=%s | k=%d | reranker=%s",
        llm_provider,
        emb_provider,
        search_mode,
        retrieval_k,
        bool(reranker),
    )
    return {"qa_chain": qa_chain, "llm": llm, "retriever": retriever}
