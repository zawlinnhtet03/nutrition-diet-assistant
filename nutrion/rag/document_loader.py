"""Document loaders for PDF, CSV, text, Markdown (frontmatter), and web pages."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import frontmatter
from langchain_community.document_loaders import (
    CSVLoader,
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document

from nutrion.config import PROJECT_ROOT, get_logger

logger = get_logger("nutrion.rag.document_loader")


def _resolve_source_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.exists() else path


def load_documents_from_sources(sources_config: list[dict[str, Any]]) -> list[Document]:
    docs: list[Document] = []
    for source in sources_config:
        stype = (source.get("type") or "").strip().lower()
        raw_path = source.get("path")
        if stype == "pdf" and raw_path:
            p = _resolve_source_path(raw_path)
            if p.is_dir():
                docs.extend(DirectoryLoader(str(p), glob="*.pdf", loader_cls=PyPDFLoader).load())
            elif p.is_file():
                docs.extend(PyPDFLoader(str(p)).load())
        elif stype == "csv" and raw_path:
            p = _resolve_source_path(raw_path)
            if p.is_file():
                docs.extend(CSVLoader(file_path=str(p), encoding="utf-8").load())
        elif stype == "text" and raw_path:
            p = _resolve_source_path(raw_path)
            if p.is_dir():
                docs.extend(DirectoryLoader(str(p), glob="*.txt", loader_cls=TextLoader).load())
            elif p.is_file():
                docs.extend(TextLoader(str(p)).load())
        elif stype == "markdown" and raw_path:
            p = _resolve_source_path(raw_path)
            file_paths: list[Path] = []
            if p.is_dir():
                for root, _, filenames in os.walk(p):
                    for fn in filenames:
                        if fn.lower().endswith(".md"):
                            file_paths.append(Path(root) / fn)
            elif p.is_file() and p.suffix.lower() == ".md":
                file_paths.append(p)

            for fp in file_paths:
                try:
                    with fp.open("r", encoding="utf-8") as handle:
                        post = frontmatter.load(handle)
                    content = post.content or ""
                    meta = dict(post.metadata or {})
                    meta.setdefault("source_path", str(fp))
                    if "title" in meta:
                        meta["title"] = str(meta["title"]).strip()
                    if "url" in meta:
                        meta["source"] = meta.get("source") or meta.get("domain") or meta.get("publisher")
                    docs.append(Document(page_content=content, metadata=meta))
                except Exception as exc:
                    logger.warning("Skipping malformed markdown file %s: %s", fp, exc)
        elif stype == "website" and (urls := source.get("urls")):
            docs.extend(WebBaseLoader(web_paths=urls).load())
    return docs
