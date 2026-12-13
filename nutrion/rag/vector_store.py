"""Supabase pgvector store compatible with supabase-py 2.x (postgrest 2.x) and publishable/secret keys."""

from __future__ import annotations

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


class SupabasePgVectorRetriever(BaseRetriever):
    """LangChain BaseRetriever backed by SupabasePgVectorStore."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vectorstore: Any
    k: int = 8
    filter: dict[str, Any] | None = None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
    ) -> list[Document]:
        _ = run_manager
        return self.vectorstore.similarity_search(query, k=self.k, filter=self.filter)


class SupabasePgVectorStore:
    """Direct Supabase pgvector wrapper avoiding langchain-community's postgrest 1.x `.params` bug."""

    def __init__(
        self,
        client: Client,
        embedding: Embeddings,
        *,
        table_name: str = "embeddings",
        query_name: str = "match_documents",
    ):
        self.client = client
        self.embedding = embedding
        self.table_name = table_name
        self.query_name = query_name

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
                ids.append(row_id)
                rows.append(
                    {
                        "id": row_id,
                        "content": doc.page_content,
                        "metadata": dict(doc.metadata or {}),
                        "embedding": vec,
                    }
                )
            self.client.table(self.table_name).insert(rows).execute()
        return ids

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

        rows = response.data or []
        docs: list[Document] = []
        for row in rows[:k]:
            content = row.get("content") or ""
            meta = dict(row.get("metadata") or {})
            if "similarity" in row:
                meta["similarity"] = row["similarity"]
            docs.append(Document(page_content=content, metadata=meta))
        return docs

    def as_retriever(self, search_kwargs: dict[str, Any] | None = None) -> SupabasePgVectorRetriever:
        kwargs = search_kwargs or {}
        return SupabasePgVectorRetriever(
            vectorstore=self,
            k=int(kwargs.get("k", 8)),
            filter=kwargs.get("filter"),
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
    )
