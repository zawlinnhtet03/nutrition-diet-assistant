"""Citation labelling + grouping: repeated hits must stay distinguishable, per-session scoped."""

from __future__ import annotations

from langchain_core.documents import Document

from nutrion.rag.rag_chain import cited_citations, format_citations
from nutrion.ui.chat_page import _group_citations


def _pdf_chunk(title: str, page_label: str, text: str) -> Document:
    return Document(
        page_content=text,
        metadata={
            "title": title,
            "page": int(page_label) - 1,
            "page_label": page_label,
            "total_pages": 7,
            "source": "/Users/someone/project/data/pdfs/nutrion_icca.pdf",
            "source_id": "/Users/someone/project/data/pdfs/nutrion_icca.pdf",
        },
    )


def test_same_pdf_pages_produce_distinct_citation_entries():
    docs = [
        _pdf_chunk("ICCA2026_Nutrion_VLM_Final", "1", "Abstract text."),
        _pdf_chunk("ICCA2026_Nutrion_VLM_Final", "3", "Added sugar guidance."),
    ]
    ctx, cites = format_citations(docs)

    assert [c["label"] for c in cites] == ["ICCA2026_Nutrion_VLM_Final"] * 2
    assert [c["page"] for c in cites] == ["p. 1", "p. 3"]
    assert "ICCA2026_Nutrion_VLM_Final (p. 1)" in ctx
    assert "ICCA2026_Nutrion_VLM_Final (p. 3)" in ctx
    # Snippet is carried so identical-looking sources stay readable in the UI.
    assert cites[1]["snippet"] == "Added sugar guidance."


def test_web_document_citations_keep_url_and_section():
    docs = [
        Document(
            page_content="Cut free sugars to under 10% of energy.",
            metadata={
                "title": "Healthy diet",
                "source": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
                "section_h1": "Recommendations",
                "section_h2": "Sugars",
            },
        )
    ]
    ctx, cites = format_citations(docs)

    assert cites[0]["url"].startswith("https://www.who.int/")
    assert cites[0]["page"] == ""
    assert cites[0]["section"] == "Recommendations › Sugars"
    assert "[1] Source: Healthy diet (Recommendations › Sugars)" in ctx


def test_group_citations_collapses_same_source_and_page():
    cites = [
        {"index": "1", "label": "Doc", "page": "p. 2", "snippet": "first"},
        {"index": "2", "label": "Doc", "page": "p. 2", "snippet": "second"},
        {"index": "3", "label": "Doc", "page": "p. 5", "snippet": "third"},
        {"index": "4", "label": "Other", "page": "", "url": "https://x.test", "snippet": ""},
    ]
    grouped = _group_citations(cites)

    assert [g["indices"] for g in grouped] == [["1", "2"], ["3"], ["4"]]
    assert grouped[0]["snippet"] == "first"
    assert grouped[1]["page"] == "p. 5"


def test_uncited_answer_shows_no_sources():
    cites = [{"index": "1", "label": "Doc", "page": "p. 2", "snippet": "s"}]
    # A greeting-style reply used none of the retrieved context.
    assert cited_citations("Hello! How can I help you with your nutrition questions?", cites) == []


def test_cited_answer_keeps_only_referenced_sources():
    cites = [
        {"index": "1", "label": "A", "page": "", "snippet": ""},
        {"index": "2", "label": "B", "page": "", "snippet": ""},
        {"index": "3", "label": "C", "page": "", "snippet": ""},
    ]
    kept = cited_citations("Sugars should stay under 10% of energy [2], and salt under 5 g [3].", cites)
    assert [c["index"] for c in kept] == ["2", "3"]

    # Out-of-range reference: fall back to what was retrieved instead of hiding everything.
    assert cited_citations("See [9].", cites) == cites

