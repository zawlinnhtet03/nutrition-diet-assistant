"""Reproducible RAG retrieval & generation evaluation harness for Nutrion.

Usage:
  # Offline mode (zero API keys): compares recursive vs markdown_header chunking + lexical/RRF scoring
  uv run python evals/run_rag_eval.py --mode offline

  # Live mode (uses .env Supabase + Gemini/OpenRouter): compares dense vs hybrid RRF retrieval
  uv run python evals/run_rag_eval.py --mode live --k 5
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from nutrion.rag.text_splitter import split_documents

EVAL_PATH = Path(__file__).resolve().parent / "nutrition_qa_eval.json"

_OFFLINE_CORPUS = [
    Document(
        page_content=(
            "# WHO Healthy Diet Fact Sheet\n\n"
            "## Fruits and Vegetables\n"
            "Eating at least 400 g, or five portions, of fruit and vegetables per day reduces the risk of NCDs.\n\n"
            "## Fats\n"
            "Total fat intake should be less than 30% of total energy intake. Saturated fats should be less than 10% "
            "and industrially produced trans-fats less than 1% of total energy intake. Prefer unsaturated fats for heart health and cholesterol.\n\n"
            "## Sugars and Salt\n"
            "Limit free sugars to less than 10% of total energy intake (ideally below 5% for additional benefits). "
            "Keep salt intake to less than 5 g per day (equivalent to sodium intake of less than 2 g per day) to prevent hypertension. "
            "Potassium intake helps mitigate the negative effects of elevated sodium on blood pressure.\n\n"
            "## Energy Balance and Infants\n"
            "Energy intake (calories) should be in balance with energy expenditure to avoid unhealthy weight gain. "
            "WHO recommends exclusive breastfeeding for the first 6 months of life.\n\n"
            "## Micronutrients\n"
            "Common micronutrient deficiencies worldwide include iron, vitamin A, and iodine.\n"
        ),
        metadata={"title": "WHO Healthy Diet", "source_path": "who_healthy_diet.md"},
    ),
    Document(
        page_content=(
            "# Harvard Healthy Eating Plate & Protein Guide\n\n"
            "## Vegetables and Fruits\n"
            "Make half (1/2) of your plate vegetables and fruits, aiming for color and variety.\n\n"
            "## Whole Grains\n"
            "Make a quarter (1/4) of your plate whole grains. Dietary fiber supports digestion, cholesterol control, and blood sugar stability.\n\n"
            "## Protein Power\n"
            "Choose fish, poultry, beans, legumes, tofu, and nuts; limit red meat and avoid processed meats like bacon and sausages "
            "due to cardiovascular and cancer risk. The general adult RDA for protein is 0.8 grams per kilogram (kg) of body weight. "
            "Plant-based protein sources provide adequate nutrition.\n\n"
            "## Healthy Plant Oils and Beverages\n"
            "Use healthy unsaturated plant oils like olive and canola oil. Drink water, coffee, or tea and skip sugary drinks. "
            "Stay active with regular physical activity and exercise.\n"
        ),
        metadata={"title": "Harvard Nutrition Source", "source_path": "harvard_plate.md"},
    ),
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9%]+", (text or "").lower())


def _bm25_like_score(query_tokens: list[str], doc_tokens: list[str], avg_len: float) -> float:
    if not doc_tokens:
        return 0.0
    k1, b = 1.5, 0.75
    freq: dict[str, int] = {}
    for tok in doc_tokens:
        freq[tok] = freq.get(tok, 0) + 1
    score = 0.0
    doc_len = len(doc_tokens)
    for qt in set(query_tokens):
        tf = freq.get(qt, 0)
        if tf > 0:
            score += (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (doc_len / max(avg_len, 1.0))))
    return score


def _term_hit(text: str, expected_terms: list[str]) -> bool:
    low = (text or "").lower()
    return any(term.lower() in low for term in expected_terms)


def evaluate_retrieval(
    items: list[dict[str, Any]],
    retrieve_fn,
    *,
    k: int = 5,
) -> dict[str, float]:
    hits = 0
    mrr_sum = 0.0
    latencies: list[float] = []

    for item in items:
        start = time.perf_counter()
        docs = retrieve_fn(item["query"], k)
        latencies.append((time.perf_counter() - start) * 1000.0)

        rank_found = None
        for idx, doc in enumerate(docs[:k], start=1):
            if _term_hit(doc.page_content, item["expected_terms"]):
                rank_found = idx
                break
        if rank_found is not None:
            hits += 1
            mrr_sum += 1.0 / rank_found

    n = max(len(items), 1)
    return {
        "n": float(len(items)),
        f"recall@{k}": round(hits / n, 4),
        f"mrr@{k}": round(mrr_sum / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
    }


def run_offline_eval(items: list[dict[str, Any]], k: int = 5) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    for strategy in ("recursive", "markdown_header"):
        chunks = split_documents(
            _OFFLINE_CORPUS,
            strategy=strategy,
            chunk_size=320,
            chunk_overlap=40,
        )
        tokenized = [_tokenize(c.page_content) for c in chunks]
        avg_len = sum(len(t) for t in tokenized) / max(len(tokenized), 1)

        def _retrieve(query: str, top_k: int, _chunks=chunks, _toks=tokenized, _avg=avg_len):
            q_toks = _tokenize(query)
            scored = [
                (_bm25_like_score(q_toks, dt, _avg) + (0.01 / math.sqrt(len(dt) + 1)), doc)
                for dt, doc in zip(_toks, _chunks, strict=True)
            ]
            scored.sort(key=lambda pair: pair[0], reverse=True)
            return [doc for _, doc in scored[:top_k]]

        metrics = evaluate_retrieval(items, _retrieve, k=k)
        metrics["num_chunks"] = float(len(chunks))
        results[f"offline_{strategy}"] = metrics
    return results


def run_live_eval(items: list[dict[str, Any]], k: int = 5) -> dict[str, dict[str, float]]:
    from nutrion.config import resolve_rag_config_path
    from nutrion.rag.config_loader import load_config
    from nutrion.rag.embedding_model import get_embeddings, resolve_embedding_provider
    from nutrion.rag.vector_store import get_vector_store

    cfg = load_config(resolve_rag_config_path())
    emb_provider = resolve_embedding_provider()
    emb_cfg = (cfg.get("providers") or {}).get(emb_provider) or {}
    emb = get_embeddings(
        model_name=emb_cfg.get("embedding_model"),
        provider=emb_provider,
        dimensions=emb_cfg.get("embedding_dimensions"),
    )
    vs = get_vector_store(
        config=cfg["data_ingestion"]["vector_store"],
        embedding_function=emb,
        prefer_secret_key=False,
    )

    results: dict[str, dict[str, float]] = {}
    results["live_dense"] = evaluate_retrieval(
        items,
        lambda q, top_k: vs.similarity_search(q, k=top_k),
        k=k,
    )
    results["live_hybrid_rrf"] = evaluate_retrieval(
        items,
        lambda q, top_k: vs.hybrid_search(q, k=top_k),
        k=k,
    )
    return results


def print_markdown_table(results: dict[str, dict[str, float]], k: int) -> None:
    print(f"| Configuration | Questions | Recall@{k} | MRR@{k} | Avg Latency (ms) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, m in results.items():
        print(
            f"| `{name}` | {int(m['n'])} | {m[f'recall@{k}']:.2%} | "
            f"{m[f'mrr@{k}']:.4f} | {m['avg_latency_ms']:.2f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Nutrion RAG retrieval benchmark.")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--eval-file", type=str, default=str(EVAL_PATH))
    args = parser.parse_args()

    items = json.loads(Path(args.eval_file).read_text(encoding="utf-8"))
    results = run_offline_eval(items, k=args.k) if args.mode == "offline" else run_live_eval(items, k=args.k)
    print_markdown_table(results, k=args.k)


if __name__ == "__main__":
    main()
