# Nutrion: AI-Powered Nutrition & Diet Assistant

Nutrion is a modular, full-stack AI nutrition assistant built with **Streamlit**, **LangChain**, **PyTorch (Food-101)**, **Google Gemini / OpenRouter**, and **Supabase** (`pgvector` + Row Level Security). It combines hybrid retrieval-augmented generation (RAG), a plan-act-verify agent with medical safety guardrails, personalized macro planning, multimodal meal analysis (free-text + food image classification), and an interactive daily intake dashboard.

## Features

- **Personalized Nutrition Plan (`nutrion/meal_planner.py`)**: Generates daily calorie/macro targets and meal suggestions via Google Gemini (`gemini-2.5-flash`), OpenRouter, OpenAI, or Mistral, with a deterministic Mifflin-St Jeor TDEE fallback when no LLM key is set.
- **Ask Anything — Hybrid RAG, Personal Coach & Agent (`nutrion/ui/chat_page.py`, `nutrion/rag/`, `nutrion/agents/`)**:
  - **General RAG**: Grounded Q&A over WHO, Harvard Nutrition Source, and local nutrition PDFs using Supabase **Hybrid RRF** search (`pgvector` dense + PostgreSQL `tsvector` full-text), optional HTTP reranking (`nutrion/rag/reranker.py`), and inline numbered citations (`[1], [2]`) with a collapsible **Sources & Citations** panel.
  - **User Coach**: Injects the user's saved profile (allergies, goals, health metrics, macro targets) directly into grounded RAG prompts.
  - **Agent Mode**: Plan-act-verify orchestrator with tool routing (macro calculator + RAG retrieval), medical-advice safety verifier, and collapsible execution trace.
- **Multimodal Meal Analyzer (`nutrion/nutrition.py`, `nutrion/vision.py`)**:
  - Parses English and Burmese free-text meals (LLM extraction with deterministic rule-based fallback) and computes nutrition via USDA FoodData Central (with a built-in fallback table).
  - Classifies meal photos using a lazy-loaded ResNet-50 Food-101 classifier (`model_weights/food101_model.pth`) with top-3 candidates.
- **Nutrition Dashboard (`nutrion/ui/dashboard_page.py`)**: Compares today's actual intake against planned targets with Plotly bar/pie charts and goal deltas.
- **Supabase-Native Auth & Persistence (`nutrion/auth.py`, `nutrion/database.py`, `nutrion/chat_manager.py`)**:
  - Uses `SUPABASE_URL` + `SUPABASE_PUBLISHABLE_KEY` (`sb_publishable_...`) over HTTPS with per-session authenticated JWTs and owner-only **Row Level Security (RLS)** on all user tables — no `DATABASE_URL` or `psycopg` required.
  - Runs out-of-the-box in local session-state demo mode (salted PBKDF2 hashing) when Supabase credentials are omitted.

## Quickstart (`uv`)

Requires Python 3.11–3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies (include --extra vision for Food-101 image classification)
uv sync --extra vision

# 2. (Optional) Configure API keys & Supabase
cp .env.example .env

# 3. Launch the app
uv run --extra vision nutrion
```

The app runs locally at `http://127.0.0.1:8501` by default.

> **Zero-config demo**: Run `DISABLE_RAG=1 uv run nutrion`, sign up in local demo mode, generate a deterministic macro plan, analyze meals with the built-in parser/nutrition table, and view the live dashboard immediately.

## Supabase Setup (One-Time SQL)

Run these two idempotent SQL scripts in **Supabase Dashboard → SQL Editor**:
1. `docs/supabase_hybrid_search.sql` — creates `embeddings`, `fts` (`tsvector` + GIN index), `match_documents` (dense), `match_documents_hybrid` (Reciprocal Rank Fusion), and public read RLS on `embeddings`.
2. `docs/supabase_rls_policies.sql` — enables owner-only RLS (`auth.uid() = user_id`) on `users`, `chat_sessions`, `chat_history`, `meal_logs`, `nutrition_analysis`, and `user_preferences`.

## Environment Variables

See `.env.example` for the full template.

| Variable | Purpose | Required? |
| --- | --- | --- |
| `SUPABASE_URL` | Supabase project URL (`https://<ref>.supabase.co`) | Optional (local demo mode if unset) |
| `SUPABASE_PUBLISHABLE_KEY` | Supabase publishable key (`sb_publishable_...`); legacy `SUPABASE_ANON_KEY` supported | Optional |
| `SUPABASE_SECRET_KEY` | Server-side key (`sb_secret_...`) for offline KB ingestion only | Only for `nutrion.rag.ingest` |
| `GOOGLE_API_KEY` | Google Gemini LLM (`gemini-2.5-flash`) & embeddings (`models/gemini-embedding-001` @ 1536 dims) | Recommended |
| `OPENROUTER_API_KEY` / `OPENAI_API_KEY` | Alternative LLM/embedding providers (`LLM_PROVIDER=gemini\|openrouter\|openai`) | Optional |
| `FDC_API_KEY` | Free [USDA FoodData Central](https://fdc.nal.usda.gov/api-key-signup.html) key | Optional (built-in fallback table included) |
| `RERANK_URL`, `RERANK_MODEL`, `RERANK_API_KEY` | Optional Cohere-compatible HTTP `/rerank` second-stage reranker | Optional |
| `DISABLE_RAG` | Set to `1` to disable RAG for offline demos | Optional |
| `NUTRION_LOG_LEVEL` | Logging verbosity (`INFO` default; `DEBUG` includes per-query embedding timings) | Optional |

## RAG Ingestion & Evaluation

### Incremental, Structure-Aware Ingestion
`nutrion.rag.ingest` chunks Markdown documents by heading (`markdown_header` strategy) and uses SHA-256 `content_hash` deduplication per `source_id` — unchanged chunks are skipped with zero embedding API calls, and stale chunks are pruned automatically.

```bash
# Ingest sources configured in rag/config.yaml (WHO, Harvard, data/pdfs/mmfood.pdf)
uv run python -m nutrion.rag.ingest

# Optional: crawl additional guidelines into data/web/
uv sync --extra crawler
uv run python tools/crawl.py --site who --max-pages 10
```

### Retrieval Benchmark (20-Question Nutrition QA Eval)
Evaluated on `evals/nutrition_qa_eval.json` against 126 ingested chunks in Supabase (`models/gemini-embedding-001`, 1536 dims):

| Configuration | Questions | Recall@5 | MRR@5 | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| `live_dense` (`match_documents`) | 20 | 95.00% | 0.9500 | 670.21 |
| `live_hybrid_rrf` (`match_documents_hybrid`) | 20 | 95.00% | 0.9500 | 453.83 |

Reproduce locally:
```bash
# Offline benchmark (zero API keys)
uv run python evals/run_rag_eval.py --mode offline --k 5

# Live Supabase dense vs. hybrid RRF benchmark
uv run python evals/run_rag_eval.py --mode live --k 5
```

## Project Layout

```text
nutrition-diet-assistant/
├── app.py                          # Thin Streamlit entry point
├── pyproject.toml                  # Authoritative uv / PEP 621 config
├── uv.lock                         # Reproducible dependency lockfile
├── requirements.txt                # Pip mirror for Streamlit Cloud
├── nutrion/
│   ├── config.py                   # Typed env/path settings & logging
│   ├── cli.py                      # `nutrion` console entry point (127.0.0.1)
│   ├── auth.py                     # Supabase Auth (JWT/RLS) + PBKDF2 local fallback
│   ├── database.py                 # Supabase REST -> SQLAlchemy -> session_state
│   ├── chat_manager.py             # Chat session CRUD (Supabase REST / fallback)
│   ├── nutrition.py                # BMR/TDEE, meal parser, USDA FDC & fallback lookup
│   ├── meal_planner.py             # Multi-provider LLM + Mifflin-St Jeor planner
│   ├── vision.py                   # Lazy-loaded Food-101 ResNet-50 classifier
│   ├── agents/                     # Plan-act-verify orchestrator, tools, safety verifier
│   ├── rag/                        # Embeddings, vector store, hybrid RRF, reranker, ingest
│   ├── services/                   # RAG & Agent service facades
│   └── ui/                         # Streamlit pages & compatibility helpers
├── evals/
│   ├── nutrition_qa_eval.json      # 20-question nutrition QA benchmark
│   └── run_rag_eval.py             # Offline & live Recall@k / MRR@k runner
├── model_weights/                  # Food-101 weights & 101 class labels
├── rag/config.yaml                 # Provider-aware RAG & chunking config
├── tools/                          # Polite web crawlers (WHO, USDA, Harvard)
├── tests/                          # Unit, regression, vision & AppTest smoke tests
└── docs/
    ├── AUDIT.md                    # Code, security & model audit report
    ├── supabase_hybrid_search.sql  # pgvector + tsvector RRF RPC migration
    └── supabase_rls_policies.sql   # Owner-only RLS policies for app tables
```

## Development & Verification

```bash
uv sync --extra dev --extra vision
uv run --extra dev --extra vision ruff check nutrion app.py tests evals
uv run --extra dev --extra vision pytest -v
```

## Known Limitations

- **Single-image portion estimation**: `NutriNetVision.estimate_portion()` uses a fixed 200 g default because monocular Food-101 classification lacks depth/scale cues.
- **Local demo persistence**: Without Supabase credentials, accounts, meal logs, and chat sessions live in Streamlit `session_state` and reset when the browser session restarts.
