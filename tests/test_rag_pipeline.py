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
    # Only the source the answer actually cited survives; retrieved-but-unused stays available.
    assert len(out["citations"]) == 1
    assert out["citations"][0]["label"] == "WHO Protein Guide"
    assert len(out["retrieved_citations"]) == 2
    assert out["retrieved_citations"][1]["label"] == "harvard_plate.md"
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


def test_markdown_header_chunking_preserves_sections():
    from nutrion.rag.text_splitter import split_documents

    md_doc = Document(
        page_content=(
            "# WHO Guide\n\n"
            "## Salt\nKeep salt under 5g per day.\n\n"
            "## Sugar\nLimit free sugars to under 10% of energy.\n"
        ),
        metadata={"source_path": "who.md", "title": "WHO"},
    )
    chunks = split_documents([md_doc], strategy="markdown_header", chunk_size=200, chunk_overlap=20)
    assert len(chunks) == 2
    assert chunks[0].metadata["section_h2"] == "Salt"
    assert chunks[1].metadata["section_h2"] == "Sugar"
    assert chunks[0].metadata["title"] == "WHO"


def test_incremental_upsert_skips_unchanged_and_prunes_stale():
    from nutrion.rag.vector_store import SupabasePgVectorStore

    class _FakeResp:
        def __init__(self, data):
            self.data = data

    class _FakeTable:
        def __init__(self, rows):
            self._rows = rows
            self._mode = None
            self._delete_ids = []

        def select(self, _cols):
            self._mode = "select"
            return self

        def range(self, start, end):
            self._range = (start, end)
            return self

        def insert(self, new_rows):
            self._mode = "insert"
            self._pending = new_rows
            return self

        def delete(self):
            self._mode = "delete"
            return self

        def in_(self, _col, vals):
            self._delete_ids = list(vals)
            return self

        def execute(self):
            if self._mode == "select":
                s, e = self._range
                return _FakeResp(self._rows[s : e + 1])
            if self._mode == "insert":
                self._rows.extend(self._pending)
                return _FakeResp(self._pending)
            if self._mode == "delete":
                self._rows[:] = [r for r in self._rows if r["id"] not in self._delete_ids]
                return _FakeResp([])
            return _FakeResp([])

    class _FakeClient:
        def __init__(self):
            self.rows = []
            self.rpc_calls = []

        def table(self, _name):
            return _FakeTable(self.rows)

        def rpc(self, fn_name, params):
            self.rpc_calls.append(fn_name)
            if fn_name == "match_documents_hybrid":
                raise RuntimeError("PGRST202: function not found")

            class _Exec:
                def execute(self_inner):
                    return _FakeResp([{"content": "dense hit", "metadata": {}, "similarity": 0.9}])

            return _Exec()

    class _FakeEmb:
        def embed_documents(self, texts):
            return [[0.1, 0.2] for _ in texts]

        def embed_query(self, _q):
            return [0.1, 0.2]

    client = _FakeClient()
    vs = SupabasePgVectorStore(client=client, embedding=_FakeEmb())

    doc_a = Document(page_content="chunk A", metadata={"source_path": "doc1.md"})
    doc_b = Document(page_content="chunk B", metadata={"source_path": "doc1.md"})
    doc_b_v2 = Document(page_content="chunk B updated", metadata={"source_path": "doc1.md"})

    # First run: adds 2
    s1 = vs.upsert_documents([doc_a, doc_b])
    assert s1 == {"num_added": 2, "num_skipped": 0, "num_deleted": 0}

    # Re-run unchanged: skips 2, adds 0
    s2 = vs.upsert_documents([doc_a, doc_b])
    assert s2 == {"num_added": 0, "num_skipped": 2, "num_deleted": 0}

    # Update chunk B: skips A, adds B_v2, prunes old B
    s3 = vs.upsert_documents([doc_a, doc_b_v2])
    assert s3 == {"num_added": 1, "num_skipped": 1, "num_deleted": 1}
    assert len(client.rows) == 2

    # Hybrid search gracefully falls back to dense RPC when hybrid RPC is missing
    hits = vs.hybrid_search("protein", k=3)
    assert len(hits) == 1
    assert hits[0].page_content == "dense hit"
    assert client.rpc_calls == ["match_documents_hybrid", "match_documents"]
