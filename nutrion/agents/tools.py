"""Tool factories for AgentOrchestrator."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def make_retrieval_tool(qa_chain: Any) -> Callable[..., dict[str, Any]]:
    def retrieval(query: str) -> dict[str, Any]:
        try:
            result = qa_chain.invoke({"query": query})
            if isinstance(result, dict):
                text = result.get("result") or result.get("answer") or ""
                sources = result.get("source_documents") or []
                citations = result.get("citations") or []
            else:
                text = str(result)
                sources = []
                citations = []
            return {"text": text, "source_count": len(sources), "citations": citations}
        except Exception as exc:
            return {"text": f"Retrieval error: {exc}", "source_count": 0}

    return retrieval


def make_macro_calculator_tool(
    extract_ingredients_fn: Callable[[str], dict[str, Any]],
    compute_nutrition_fn: Callable[[Any], dict[str, Any]],
) -> Callable[..., dict[str, Any]]:
    def macro_calculator(query: str) -> dict[str, Any]:
        ext = extract_ingredients_fn(query) or {}
        items = ext.get("items") or []
        if not items and query.strip():
            items = [{"name": query.strip()[:32], "quantity": 1, "unit": "serving"}]
        if not items:
            return {"totals": {}, "details": [], "note": "no items"}
        return compute_nutrition_fn(items) or {}

    return macro_calculator
