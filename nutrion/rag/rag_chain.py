"""Modern LCEL-style RAG pipeline with source citations and optional reranking."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from nutrion.config import get_logger
from nutrion.rag.reranker import HttpReranker

logger = get_logger("nutrion.rag.rag_chain")

_SYSTEM_PROMPT = """You are Nutrion, an evidence-based nutrition assistant.
Use the retrieved context below to answer the user's question clearly and concisely.
- Cite supporting facts inline using bracketed numbers like [1], [2] when context is provided.
- Present bullet points if listing multiple distinct facts; otherwise use a concise paragraph.
- Do not fabricate clinical claims or citations not supported by the context.
- If the retrieved context does not cover the question, state that clearly and provide brief general guidance."""


def format_citations(documents: list[Document]) -> tuple[str, list[dict[str, str]]]:
    """Build numbered context text and structured citation entries (inspired by source_citation.py)."""
    context_blocks: list[str] = []
    citations: list[dict[str, str]] = []
    for idx, doc in enumerate(documents, start=1):
        meta = dict(doc.metadata or {})
        raw_source = (
            meta.get("original_source")
            or meta.get("title")
            or meta.get("source")
            or meta.get("source_path")
            or meta.get("url")
            or f"Document {idx}"
        )
        raw_str = " ".join(str(raw_source).split())
        label = (
            Path(raw_str).name
            if "/" in raw_str and not raw_str.startswith("http")
            else raw_str
        )
        source_val = str(meta.get("source") or "")
        url = str(
            meta.get("url")
            or meta.get("source_url")
            or (source_val if source_val.startswith("http") else "")
        ).strip()
        snippet = (doc.page_content or "").strip()
        context_blocks.append(f"[{idx}] Source: {label}\n{snippet}")
        citations.append({"index": str(idx), "label": label, "url": url})
    return "\n\n".join(context_blocks), citations


class NutritionRAGPipeline:
    """Retrieve -> (optional) Rerank -> Grounded LLM Generation with Citations."""

    def __init__(
        self,
        llm: Any,
        retriever: Any,
        *,
        reranker: HttpReranker | None = None,
        return_source_documents: bool = True,
    ):
        self.llm = llm
        self.retriever = retriever
        self.reranker = reranker
        self.return_source_documents = return_source_documents
        self._prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _SYSTEM_PROMPT),
                (
                    "human",
                    "{profile_block}Context:\n{context}\n\nQuestion: {question}",
                ),
            ]
        )

    def retrieve(self, query: str) -> list[Document]:
        docs = (
            self.retriever.invoke(query)
            if hasattr(self.retriever, "invoke")
            else self.retriever.get_relevant_documents(query)
        )
        docs = list(docs or [])
        if self.reranker is not None and docs:
            docs = self.reranker.rerank(query, docs)
        return docs

    def invoke(self, inputs: dict[str, Any]) -> dict[str, Any]:
        start = time.perf_counter()
        query = str(inputs.get("query") or inputs.get("question") or "").strip()
        user_profile = inputs.get("user_profile")
        docs = self.retrieve(query)
        context_text, citations = format_citations(docs)

        profile_block = ""
        if user_profile:
            profile_block = (
                "Personalize the answer to this USER PROFILE (respect allergies, preferences, goals):\n"
                f"{user_profile}\n\n"
            )

        messages = self._prompt.format_messages(
            profile_block=profile_block,
            context=context_text or "(No matching knowledge-base documents retrieved.)",
            question=query,
        )
        response = self.llm.invoke(messages)
        answer = getattr(response, "content", None) or str(response)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 1)
        logger.info("RAG invoke ok | docs=%d | latency_ms=%.1f", len(docs), elapsed_ms)

        out: dict[str, Any] = {
            "result": answer.strip(),
            "citations": citations,
            "latency_ms": elapsed_ms,
        }
        if self.return_source_documents:
            out["source_documents"] = docs
        return out


def build_rag_chain(
    llm: Any,
    retriever: Any,
    chain_type: str = "stuff",
    return_source_documents: bool = True,
    reranker: HttpReranker | None = None,
) -> NutritionRAGPipeline:
    _ = chain_type  # kept for backward signature compatibility
    return NutritionRAGPipeline(
        llm=llm,
        retriever=retriever,
        reranker=reranker,
        return_source_documents=return_source_documents,
    )
