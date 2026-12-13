"""Optional HTTP reranker (Cohere-compatible POST /rerank), modeled on atenxion-rag-service."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from langchain_core.documents import Document

from nutrion.config import get_logger

logger = get_logger("nutrion.rag.reranker")


def _extract_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(payload.get("results"), list):
        return payload["results"]
    if isinstance(payload.get("data"), list):
        return payload["data"]
    output = payload.get("output") or {}
    if isinstance(output.get("results"), list):
        return output["results"]
    raise ValueError("Reranker API did not return 'results' or 'data'")


def _score(item: dict[str, Any]) -> float:
    raw = item.get("relevance_score", item.get("relevanceScore", 0.0))
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


@dataclass
class HttpReranker:
    """Cohere-shaped HTTP reranker with safe fallback to vector ranking on error."""

    url: str
    model: str
    api_key: str = ""
    top_n: int = 4
    timeout_s: float = 15.0

    def rerank(self, query: str, documents: Sequence[Document]) -> list[Document]:
        docs = list(documents)
        if not docs or not self.url or not self.model:
            return docs[: self.top_n]

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "query": query,
            "documents": [d.page_content for d in docs],
            "top_n": self.top_n,
        }
        try:
            resp = httpx.post(self.url, headers=headers, json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            rows = sorted(_extract_rows(resp.json()), key=_score, reverse=True)
            ranked: list[Document] = []
            for row in rows:
                idx = row.get("index")
                if isinstance(idx, int) and 0 <= idx < len(docs):
                    doc = docs[idx]
                    meta = dict(doc.metadata or {})
                    meta["rerank_score"] = round(_score(row), 4)
                    ranked.append(Document(page_content=doc.page_content, metadata=meta))
                if len(ranked) >= self.top_n:
                    break
            return ranked if ranked else docs[: self.top_n]
        except Exception as exc:
            logger.warning("Reranker call failed; falling back to vector order: %s", exc)
            return docs[: self.top_n]
