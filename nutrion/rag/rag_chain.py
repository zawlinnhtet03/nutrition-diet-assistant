"""Modern LCEL-style RAG pipeline with source citations and optional reranking."""

from __future__ import annotations

import re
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


def _source_label(meta: dict[str, Any], idx: int) -> str:
    raw_source = (
        meta.get("original_source")
        or meta.get("title")
        or meta.get("source")
        or meta.get("source_path")
        or meta.get("url")
        or f"Document {idx}"
    )
    raw_str = " ".join(str(raw_source).split())
    return Path(raw_str).name if "/" in raw_str and not raw_str.startswith("http") else raw_str


def _page_hint(meta: dict[str, Any]) -> str:
    """Human page reference: prefers loader's 1-based page_label, falls back to 0-based page."""
    label = meta.get("page_label")
    if label not in (None, ""):
        return f"p. {label}"
    page = meta.get("page")
    if isinstance(page, bool) or page in (None, ""):
        return ""
    try:
        return f"p. {int(page) + 1}"
    except (TypeError, ValueError):
        return f"p. {page}"


def _section_hint(meta: dict[str, Any]) -> str:
    parts = [str(meta.get(key) or "").strip() for key in ("section_h1", "section_h2", "section_h3")]
    return " › ".join(part for part in parts if part)


def format_citations(documents: list[Document]) -> tuple[str, list[dict[str, str]]]:
    """Build numbered context text and structured citation entries (inspired by source_citation.py)."""
    context_blocks: list[str] = []
    citations: list[dict[str, str]] = []
    for idx, doc in enumerate(documents, start=1):
        meta = dict(doc.metadata or {})
        label = _source_label(meta, idx)
        page = _page_hint(meta)
        section = _section_hint(meta)
        source_val = str(meta.get("source") or "")
        url = str(
            meta.get("url")
            or meta.get("source_url")
            or (source_val if source_val.startswith("http") else "")
        ).strip()
        snippet = (doc.page_content or "").strip()
        # Locator makes repeated hits from one document distinguishable, for reader and LLM alike.
        locator = " · ".join(part for part in (page, section) if part)
        header = f"{label} ({locator})" if locator else label
        context_blocks.append(f"[{idx}] Source: {header}\n{snippet}")
        citations.append(
            {
                "index": str(idx),
                "label": label,
                "url": url,
                "page": page,
                "section": section,
                "snippet": " ".join(snippet.split())[:240],
            }
        )
    return "\n\n".join(context_blocks), citations


def cited_citations(answer: str, citations: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep only sources the answer actually references inline.

    A greeting or an answer that used no context returns no citations, so the UI never
    shows irrelevant "sources" for a reply that was not grounded in them.
    """
    referenced = {match for match in re.findall(r"\[(\d{1,2})\]", answer or "")}
    if not referenced:
        return []
    kept = [cite for cite in citations if str(cite.get("index")) in referenced]
    # Model cited numbers outside the provided range: show what was retrieved rather than nothing.
    return kept or citations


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
        grounded = cited_citations(answer, citations)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 1)
        logger.info(
            "RAG invoke ok | docs=%d | cited=%d | latency_ms=%.1f",
            len(docs),
            len(grounded),
            elapsed_ms,
        )

        out: dict[str, Any] = {
            "result": answer.strip(),
            "citations": grounded,
            "retrieved_citations": citations,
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
