"""Tests for the upgraded provider-aware RAG pipeline, embeddings, citations, and reranker."""

from __future__ import annotations

from langchain_core.documents import Document

from nutrion.rag.embedding_model import (
    _normalize_gemini_embedding_model,
    resolve_embedding_provider,
)
from nutrion.rag.llm_model import _sanitize_model_for_provider, resolve_llm_provider
from nutrion.rag.rag_chain import NutritionRAGPipeline, format_citations
from nutrion.rag.reranker import HttpReranker


def test_gemini_embedding_model_sanitization():
    assert _normalize_gemini_embedding_model("openai/text-embedding-3-small") == "models/gemini-embedding-001"
    assert _normalize_gemini_embedding_model("text-embedding-004") == "models/gemini-embedding-001"
    assert _normalize_gemini_embedding_model("gemini-embedding-001") == "models/gemini-embedding-001"
    assert _normalize_gemini_embedding_model("models/gemini-embedding-001") == "models/gemini-embedding-001"


def test_llm_model_sanitization_and_provider_autodetect(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-key")

    assert resolve_llm_provider() == "gemini"
    assert resolve_embedding_provider() == "gemini"
    assert _sanitize_model_for_provider("meta-llama/llama-3.3-70b-instruct:free", "gemini") == "gemini-2.5-flash"
    assert _sanitize_model_for_provider("gemini-2.5-flash", "gemini") == "gemini-2.5-flash"


def test_rag_pipeline_citations_and_user_profile():
    docs = [
        Document(
            page_content="Adults need around 0.8g protein per kg body weight.",
            metadata={"title": "WHO Protein Guide", "url": "https://who.int/protein"},
        ),
        Document(
            page_content="Balanced plates include vegetables, whole grains, and lean protein.",
            metadata={"source_path": "/tmp/harvard_plate.md"},
        ),
    ]

    class _FakeRetriever:
        def invoke(self, _query: str):
            return docs

    class _FakeResp:
        def __init__(self, content: str):
            self.content = content

    class _FakeLLM:
        def __init__(self):
            self.last_messages = None

        def invoke(self, messages):
            self.last_messages = messages
            return _FakeResp("Aim for ~0.8g/kg protein [1].")

    llm = _FakeLLM()
    pipe = NutritionRAGPipeline(llm=llm, retriever=_FakeRetriever())
    out = pipe.invoke({"query": "How much protein?", "user_profile": '{"Allergies": "Peanuts"}'})

    assert "[1]" in out["result"]
    assert len(out["citations"]) == 2
    assert out["citations"][0]["label"] == "WHO Protein Guide"
    assert out["citations"][1]["label"] == "harvard_plate.md"
    assert len(out["source_documents"]) == 2
    assert "Peanuts" in str(llm.last_messages)


def test_format_citations_and_reranker_fallback():
    docs = [Document(page_content="doc1", metadata={"title": "Doc 1"})]
    ctx, cites = format_citations(docs)
    assert "[1] Source: Doc 1" in ctx
    assert cites[0]["label"] == "Doc 1"

    # Unconfigured reranker safely returns docs[:top_n]
    rr = HttpReranker(url="", model="", top_n=1)
    assert len(rr.rerank("q", docs)) == 1
