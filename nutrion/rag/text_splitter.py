"""Text splitter helper using langchain-text-splitters."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter


def get_text_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
