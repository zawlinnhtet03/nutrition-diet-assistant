"""Structure-aware document chunking (recursive and markdown_header strategies)."""

from __future__ import annotations

from typing import Literal

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

ChunkStrategy = Literal["recursive", "markdown_header"]

_MD_HEADERS = [
    ("#", "section_h1"),
    ("##", "section_h2"),
    ("###", "section_h3"),
]


def get_text_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def _looks_like_markdown(doc: Document) -> bool:
    meta = doc.metadata or {}
    source = str(meta.get("source_path") or meta.get("source") or "").lower()
    if source.endswith(".md") or source.endswith(".markdown"):
        return True
    text = doc.page_content or ""
    return any(line.lstrip().startswith(("# ", "## ", "### ")) for line in text.splitlines()[:40])


def split_documents(
    documents: list[Document],
    *,
    strategy: str = "markdown_header",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split documents with optional Markdown heading preservation before recursive sizing."""
    recursive = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    normalized = (strategy or "recursive").strip().lower()
    if normalized != "markdown_header":
        return recursive.split_documents(documents)

    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_MD_HEADERS,
        strip_headers=False,
    )

    chunks: list[Document] = []
    for doc in documents:
        if _looks_like_markdown(doc):
            header_docs = md_splitter.split_text(doc.page_content or "")
            merged: list[Document] = []
            for hdoc in header_docs:
                combined_meta = {**dict(doc.metadata or {}), **dict(hdoc.metadata or {})}
                merged.append(Document(page_content=hdoc.page_content, metadata=combined_meta))
            chunks.extend(recursive.split_documents(merged))
        else:
            chunks.extend(recursive.split_documents([doc]))
    return chunks
