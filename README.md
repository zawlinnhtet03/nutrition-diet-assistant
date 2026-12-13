# Nutrion: AI-Powered Nutrition & Diet Assistant

Nutrion is a modular, full-stack AI nutrition assistant built with Streamlit, LangChain, PyTorch (Food-101), and Supabase. It combines retrieval-augmented generation (RAG), a plan-act-verify agent with medical safety guardrails, personalized macro planning, multimodal meal analysis (free-text + food image classification), and an interactive daily intake dashboard.

## Features

- **Personalized Nutrition Plan (`nutrion/meal_planner.py`)**: Generates daily calorie/macro targets and meal suggestions via OpenRouter, Google Gemini, or Mistral, with a deterministic Mifflin-St Jeor TDEE fallback when no API keys are set.
- **Ask Anything — RAG, Personal Coach & Agent (`nutrion/ui/chat_page.py`, `nutrion/agents/`)**:
  - **General RAG**: Grounded Q&A over ingested WHO/Harvard/PDF nutrition documents stored in Supabase Vector Store.
  - **User Coach**: Personalizes responses using the user's saved profile, allergies, goals, and macro targets.
  - **Agent Mode**: Plan-act-verify orchestrator with tool routing (macro calculator + RAG retrieval), safety verifier, and collapsible execution trace.
- **Multimodal Meal Analyzer (`nutrion/nutrition.py`, `nutrion/vision.py`)**:
  - Parses English and Burmese free-text meals (LLM extraction with rule-based fallback) and computes macros via USDA FoodData Central (with a built-in fallback nutrition table).
  - Classifies meal photos using a ResNet-50 Food-101 classifier (`model_weights/food101_model.pth`).
- **Nutrition Dashboard (`nutrion/ui/dashboard_page.py`)**: Tracks daily intake vs. planned targets with Plotly bar/pie charts and goal deltas.
- **Flexible Storage & Auth (`nutrion/auth.py`, `nutrion/database.py`)**: Supports Supabase Auth + PostgreSQL (SQLAlchemy) in production and runs out-of-the-box in local session-state demo mode with zero external services required.

## Quickstart (`uv`)

Requires Python 3.11–3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install core dependencies (add --extra vision for Food-101 image classification)
uv sync --extra vision

# 2. (Optional) Configure API keys / Supabase
cp .env.example .env

# 3. Launch the app
uv run nutrion
```

The app runs locally at `http://127.0.0.1:8501` by default.

> **No API keys yet?** You can run `DISABLE_RAG=1 uv run nutrion`, sign up in local demo mode, generate a deterministic macro plan, analyze meals using the built-in parser/nutrition table, and view the live dashboard immediately.

## Environment Variables

See `.env.example` for the full template.

| Variable | Purpose | Required? |
| --- | --- | --- |
| `SUPABASE_URL` | Supabase project URL (`https://<ref>.supabase.co`) | Optional (local demo mode if unset) |
| `SUPABASE_PUBLISHABLE_KEY` | New Supabase publishable key (`sb_publishable_...`); `SUPABASE_ANON_KEY` also supported | Optional |
| `SUPABASE_SECRET_KEY` | Server-side key for RAG ingestion (`sb_secret_...`); `SUPABASE_SERVICE_ROLE_KEY` also supported | Only for RAG ingestion |
| `DATABASE_URL` | SQLAlchemy PostgreSQL connection string (`uv sync --extra postgres`) | Optional |
| `OPENROUTER_API_KEY` / `GOOGLE_API_KEY` | LLM & embeddings provider (`LLM_PROVIDER=openrouter\|gemini`) | Optional |
| `MISTRAL_API_KEY` | Optional Mistral meal-planning backend (`MISTRAL_MODEL`) | Optional |
| `FDC_API_KEY` | Free [USDA FoodData Central](https://fdc.nal.usda.gov/api-key-signup.html) key | Optional (built-in fallback table included) |
| `DISABLE_RAG` | Set to `1` to disable RAG initialization for offline demos | Optional |

## RAG Knowledge Base Ingestion

```bash
# Optional: crawl nutrition guidelines into data/web/
uv sync --extra crawler
uv run python tools/crawl.py --site who --max-pages 10

# Ingest documents configured in rag/config.yaml into Supabase Vector Store
uv run python -m nutrion.rag.ingest
```

## Project Layout

```text
nutrition-diet-assistant/
├── app.py                     # Thin Streamlit entry point
├── pyproject.toml             # Authoritative uv/PEP 621 package & dependency config
├── uv.lock                    # Reproducible lockfile
├── requirements.txt           # Pip mirror for Streamlit Cloud
├── nutrion/
│   ├── config.py              # Typed env/path settings & logging
│   ├── cli.py                 # `nutrion` console entry point (localhost-bound)
│   ├── auth.py                # Supabase Auth + PBKDF2 local fallback
│   ├── database.py            # SQLAlchemy + session-state persistence
│   ├── chat_manager.py        # Chat session CRUD
│   ├── nutrition.py           # BMR/TDEE, free-text parser, USDA FDC & fallback lookup
│   ├── meal_planner.py        # LLM + Mifflin-St Jeor daily macro planner
│   ├── vision.py              # Lazy-loaded Food-101 ResNet-50 classifier
│   ├── agents/                # Plan-act-verify orchestrator, tools, safety verifier
│   ├── rag/                   # Config loader, loaders, embeddings, vector store, ingest
│   ├── services/              # RAG & Agent service facades
│   └── ui/                    # Streamlit pages & version-compat helpers
├── model_weights/             # Food-101 weights & 101 class labels
├── rag/config.yaml            # RAG ingestion & retrieval config
├── tools/                     # Polite web crawlers (WHO, USDA, Harvard)
├── tests/                     # Unit, regression, vision & AppTest smoke tests
├── docs/AUDIT.md              # Full code, security & model audit report
└── legacy/                    # Archived pre-refactor scripts & voice prototypes
```

## Development & Verification

```bash
uv sync --extra dev --extra vision
uv run ruff check nutrion app.py tests
uv run pytest -v
```

## Known Limitations

- **Single-image portion estimation**: `NutriNetVision.estimate_portion()` uses a fixed 200 g default because monocular Food-101 classification lacks scale/depth cues.
- **Local demo persistence**: Without `DATABASE_URL` / Supabase, accounts, meal logs, and chat sessions live in Streamlit `session_state` and reset when the browser session restarts.
- **Voice assistant**: Archived in `legacy/` because desktop audio hardware dependencies (`sounddevice`, `pyttsx3`) are incompatible with headless web deployments.
