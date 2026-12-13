"""Supabase pgvector store with incremental hash-based upsert and hybrid RRF search."""

from __future__ import annotations

import hashlib
import os
import uuid
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from supabase import Client, create_client

from nutrion.config import (
    get_logger,
    get_supabase_public_key,
    get_supabase_server_key,
    get_supabase_url,
)

logger = get_logger("nutrion.rag.vector_store")


def compute_source_id(doc: Document) -> str:
    meta = doc.metadata or {}
    for key in ("source_id", "source_path", "url", "source_url", "source", "title"):
        val = meta.get(key)
        if val:
            return str(val).strip()
    return "unknown"


def compute_content_hash(source_id: str, content: str) -> str:
    payload = f"{source_id}\n{(content or '').strip()}".encode()
    return hashlib.sha256(payload).hexdigest()


class SupabasePgVectorRetriever(BaseRetriever):
    """LangChain BaseRetriever backed by SupabasePgVectorStore (dense or hybrid RRF)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vectorstore: Any
    k: int = 8
    filter: dict[str, Any] | None = None
    search_mode: str = "hybrid"
    rrf_k: int = 60

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
    ) -> list[Document]:
        _ = run_manager
        if self.search_mode == "hybrid":
            return self.vectorstore.hybrid_search(
                query,
                k=self.k,
                filter=self.filter,
                rrf_k=self.rrf_k,
            )
        return self.vectorstore.similarity_search(query, k=self.k, filter=self.filter)


class SupabasePgVectorStore:
    """Direct Supabase pgvector wrapper with incremental hash upsert and hybrid RRF search."""

    def __init__(
        self,
        client: Client,
        embedding: Embeddings,
        *,
        table_name: str = "embeddings",
        query_name: str = "match_documents",
        hybrid_query_name: str = "match_documents_hybrid",
    ):
        self.client = client
        self.embedding = embedding
        self.table_name = table_name
        self.query_name = query_name
        self.hybrid_query_name = hybrid_query_name
        self._hybrid_available: bool | None = None

    def _fetch_existing_index(self) -> tuple[dict[str, str], dict[str, list[tuple[str, str]]]]:
        """Return ({content_hash: row_id}, {source_id: [(row_id, content_hash), ...]})."""
        by_hash: dict[str, str] = {}
        by_source: dict[str, list[tuple[str, str]]] = {}
        page_size = 1000
        offset = 0
        while True:
            resp = (
                self.client.table(self.table_name)
                .select("id, metadata")
                .range(offset, offset + page_size - 1)
                .execute()
            )
            rows = resp.data or []
            for row in rows:
                row_id = str(row.get("id"))
                meta = row.get("metadata") or {}
                chash = meta.get("content_hash")
                sid = meta.get("source_id")
                if chash:
                    by_hash[str(chash)] = row_id
                if sid:
                    by_source.setdefault(str(sid), []).append((row_id, str(chash or "")))
            if len(rows) < page_size:
                break
            offset += page_size
        return by_hash, by_source

    def add_documents(self, documents: list[Document], batch_size: int = 64) -> list[str]:
        if not documents:
            return []
        ids: list[str] = []
        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            texts = [d.page_content for d in batch]
            vectors = self.embedding.embed_documents(texts)
            rows = []
            for doc, vec in zip(batch, vectors, strict=True):
                row_id = str(uuid.uuid4())
                sid = compute_source_id(doc)
                chash = compute_content_hash(sid, doc.page_content)
                meta = {**dict(doc.metadata or {}), "source_id": sid, "content_hash": chash}
                ids.append(row_id)
                rows.append(
                    {
                        "id": row_id,
                        "content": doc.page_content,
                        "metadata": meta,
                        "embedding": vec,
                    }
                )
            self.client.table(self.table_name).insert(rows).execute()
        return ids

    def upsert_documents(
        self,
        documents: list[Document],
        *,
        batch_size: int = 64,
        cleanup: bool = True,
    ) -> dict[str, int]:
        """Incrementally ingest chunks: skip unchanged hashes, insert new ones, prune stale chunks per source."""
        if not documents:
            return {"num_added": 0, "num_skipped": 0, "num_deleted": 0}

        existing_by_hash, existing_by_source = self._fetch_existing_index()
        new_docs: list[Document] = []
        seen_hashes: set[str] = set()
        active_hashes_by_source: dict[str, set[str]] = {}
        num_skipped = 0

        for doc in documents:
            sid = compute_source_id(doc)
            chash = compute_content_hash(sid, doc.page_content)
            active_hashes_by_source.setdefault(sid, set()).add(chash)

            if chash in existing_by_hash or chash in seen_hashes:
                num_skipped += 1
                continue

            seen_hashes.add(chash)
            enriched_meta = {**dict(doc.metadata or {}), "source_id": sid, "content_hash": chash}
            new_docs.append(Document(page_content=doc.page_content, metadata=enriched_meta))

        if new_docs:
            self.add_documents(new_docs, batch_size=batch_size)

        stale_ids: list[str] = []
        if cleanup:
            for sid, active_hashes in active_hashes_by_source.items():
                for row_id, old_hash in existing_by_source.get(sid, []):
                    if old_hash and old_hash not in active_hashes:
                        stale_ids.append(row_id)

            for start in range(0, len(stale_ids), 100):
                chunk_ids = stale_ids[start : start + 100]
                self.client.table(self.table_name).delete().in_("id", chunk_ids).execute()

        stats = {
            "num_added": len(new_docs),
            "num_skipped": num_skipped,
            "num_deleted": len(stale_ids),
        }
        logger.info("Incremental upsert complete | %s", stats)
        return stats

    def _rows_to_documents(self, rows: list[dict[str, Any]], k: int) -> list[Document]:
        docs: list[Document] = []
        for row in rows[:k]:
            content = row.get("content") or ""
            meta = dict(row.get("metadata") or {})
            if "similarity" in row:
                meta["similarity"] = row["similarity"]
            if "rrf_score" in row:
                meta["rrf_score"] = row["rrf_score"]
            docs.append(Document(page_content=content, metadata=meta))
        return docs

    def similarity_search(
        self,
        query: str,
        k: int = 8,
        filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        vec = self.embedding.embed_query(query)
        params: dict[str, Any] = {
            "query_embedding": vec,
            "match_count": k,
            "filter": filter or {},
        }
        try:
            response = self.client.rpc(self.query_name, params).execute()
        except Exception as exc:
            logger.debug("RPC with match_count/filter failed (%s); retrying minimal payload", exc)
            try:
                response = self.client.rpc(
                    self.query_name,
                    {"query_embedding": vec, "filter": filter or {}},
                ).execute()
            except Exception:
                response = self.client.rpc(
                    self.query_name,
                    {"query_embedding": vec, "match_count": k},
                ).execute()

        return self._rows_to_documents(response.data or [], k)

    def hybrid_search(
        self,
        query: str,
        k: int = 8,
        filter: dict[str, Any] | None = None,
        *,
        full_text_weight: float = 1.0,
        semantic_weight: float = 1.0,
        rrf_k: int = 60,
    ) -> list[Document]:
        """Hybrid full-text + pgvector RRF search; automatically falls back to dense if RPC is not installed."""
        if self._hybrid_available is False:
            return self.similarity_search(query, k=k, filter=filter)

        vec = self.embedding.embed_query(query)
        params: dict[str, Any] = {
            "query_text": query,
            "query_embedding": vec,
            "match_count": k,
            "full_text_weight": full_text_weight,
            "semantic_weight": semantic_weight,
            "rrf_k": rrf_k,
            "filter": filter or {},
        }
        try:
            response = self.client.rpc(self.hybrid_query_name, params).execute()
            self._hybrid_available = True
            return self._rows_to_documents(response.data or [], k)
        except Exception as exc:
            self._hybrid_available = False
            logger.info(
                "Hybrid RPC '%s' unavailable (%s); falling back to dense '%s'. "
                "Apply docs/supabase_hybrid_search.sql to enable hybrid RRF.",
                self.hybrid_query_name,
                exc,
                self.query_name,
            )
            return self.similarity_search(query, k=k, filter=filter)

    def as_retriever(self, search_kwargs: dict[str, Any] | None = None) -> SupabasePgVectorRetriever:
        kwargs = search_kwargs or {}
        mode = (
            os.getenv("RAG_SEARCH_MODE")
            or kwargs.get("search_mode")
            or "hybrid"
        ).strip().lower()
        return SupabasePgVectorRetriever(
            vectorstore=self,
            k=int(kwargs.get("k", 8)),
            filter=kwargs.get("filter"),
            search_mode=mode,
            rrf_k=int(kwargs.get("rrf_k", 60)),
        )


def get_vector_store(
    config: dict[str, Any],
    embedding_function: Embeddings,
    *,
    prefer_secret_key: bool = False,
) -> SupabasePgVectorStore:
    vector_store_type = (config.get("type") or "").strip().lower()
    if vector_store_type != "supabase":
        raise ValueError(f"Unsupported vector store type: {vector_store_type}")

    supabase_url = get_supabase_url(config.get("supabase_url"))
    if prefer_secret_key:
        supabase_key = get_supabase_server_key(config.get("supabase_key"))
    else:
        supabase_key = get_supabase_public_key(config.get("supabase_key")) or get_supabase_server_key(
            config.get("supabase_key")
        )
    table_name = config.get("table_name", "embeddings")
    query_name = config.get("query_name", "match_documents")
    hybrid_query_name = config.get("hybrid_query_name", "match_documents_hybrid")

    if not supabase_url or not supabase_key:
        raise ValueError(
            "Supabase credentials are missing. Set SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY "
            "(and SUPABASE_SECRET_KEY for ingestion) in .env."
        )

    client = create_client(supabase_url, supabase_key)
    return SupabasePgVectorStore(
        client=client,
        embedding=embedding_function,
        table_name=table_name,
        query_name=query_name,
        hybrid_query_name=hybrid_query_name,
    )
