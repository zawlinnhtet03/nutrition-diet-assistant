# Nutrion: AI-Powered Nutrition & Diet Assistant

Nutrion is a modular, full-stack AI nutrition assistant built with **Streamlit**, **LangChain**, **PyTorch (Food-101)**, **Google Gemini / OpenRouter**, and **Supabase** (`pgvector` + Row Level Security). It combines hybrid retrieval-augmented generation (RAG), a plan-act-verify agent with medical safety guardrails, personalized macro planning, multimodal meal analysis (free-text + food image classification), and an interactive daily intake dashboard.

## Features

- **Personalized Nutrition Plan**: Generates daily calorie/macro targets and meal suggestions via Google Gemini, OpenRouter, OpenAI, or Mistral, with a deterministic Mifflin-St Jeor TDEE fallback when no LLM key is set.
  - **Compliance gate** (`nutrion/compliance.py`): every plan — LLM or deterministic — is checked before display. Hard rules (allergen exclusion, diet compliance, macro/energy consistency, nutrient ceilings), weighted soft scores, justification coverage `J(a)`, greedy minimal-edit repair, and an abstain path that substitutes the deterministic plan when constraints cannot be satisfied.
- **Ask Anything — Hybrid RAG, Personal Coach & Agent**:
  - **General RAG**: Grounded Q&A over WHO, Harvard Nutrition Source, and local nutrition references using Supabase **Hybrid RRF** search (`pgvector` dense + PostgreSQL `tsvector` full-text), optional HTTP reranking, and inline numbered citations (`[1], [2]`) with a collapsible **Sources & Citations** panel.
  - **User Coach**: Personalizes grounded RAG responses using the user's saved profile (allergies, goals, health metrics, and macro targets).
  - **Agent Mode**: Plan-act-verify orchestrator with tool routing (macro calculator + RAG retrieval), medical-advice safety verifier, and collapsible execution trace.
- **Multimodal Meal Analyzer**:
  - Parses English and Burmese free-text meals (LLM extraction with deterministic rule-based fallback) and computes nutrition via USDA FoodData Central (with a built-in fallback table).
  - Classifies meal photos using a lazy-loaded ResNet-50 Food-101 classifier with top-3 candidates.
- **Nutrition Dashboard**: Compares daily intake against planned targets with interactive Plotly bar/pie charts and goal deltas.
- **Supabase-Native Auth & Persistence**:
  - Uses Supabase Auth and REST APIs over HTTPS with per-session authenticated JWTs and owner-only **Row Level Security (RLS)** on all user tables — no direct PostgreSQL driver required.
  - Runs out-of-the-box in local session-state demo mode (salted PBKDF2 hashing) when Supabase credentials are omitted.

## Quickstart (`uv`)

Requires Python 3.11–3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies (include --extra vision for Food-101 image classification)
uv sync --extra vision

# 2. Configure your environment variables (copy the example env template and fill in your keys)

# 3. Launch the app
uv run --extra vision nutrion
```

The app runs locally at `http://127.0.0.1:8501` by default.

> **Zero-config demo**: Run `DISABLE_RAG=1 uv run nutrion`, sign up in local demo mode, generate a deterministic macro plan, analyze meals with the built-in parser/nutrition table, and view the live dashboard immediately.

## Supabase Setup (One-Time SQL)

Run the bundled SQL setup scripts in **Supabase Dashboard → SQL Editor** to:
1. Enable `pgvector`, full-text `tsvector` indexing, dense & Hybrid RRF search RPCs, and public read access on the embeddings table.
2. Enable owner-only Row Level Security (`auth.uid() = user_id`) on all user profile, chat, meal log, analysis, and preference tables.

## Environment Variables

| Variable | Purpose | Required? |
| --- | --- | --- |
| `SUPABASE_URL` | Supabase project URL (`https://<ref>.supabase.co`) | Optional (local demo mode if unset) |
| `SUPABASE_PUBLISHABLE_KEY` | Supabase publishable key (`sb_publishable_...`); legacy `SUPABASE_ANON_KEY` supported | Optional |
| `SUPABASE_SECRET_KEY` | Server-side key (`sb_secret_...`) for offline KB ingestion only | Only for ingestion |
| `GOOGLE_API_KEY` | Google Gemini LLM & embeddings (`models/gemini-embedding-001` @ 1536 dims) | Recommended |
| `OPENROUTER_API_KEY` / `OPENAI_API_KEY` | Alternative LLM/embedding providers (`LLM_PROVIDER=gemini\|openrouter\|openai`) | Optional |
| `FDC_API_KEY` | Free [USDA FoodData Central](https://fdc.nal.usda.gov/api-key-signup.html) key | Optional (built-in fallback table included) |
| `RERANK_URL`, `RERANK_MODEL`, `RERANK_API_KEY` | Optional Cohere-compatible HTTP `/rerank` second-stage reranker | Optional |
| `DISABLE_RAG` | Set to `1` to disable RAG for offline demos | Optional |
| `NUTRION_LOG_LEVEL` | Logging verbosity (`INFO` default; `DEBUG` includes per-query embedding timings) | Optional |

## RAG Ingestion & Evaluation

### Incremental, Structure-Aware Ingestion
The ingestion pipeline chunks Markdown guidelines by section heading (`markdown_header` strategy) and tracks a SHA-256 content hash per source — unchanged chunks are skipped with zero embedding API calls, and stale chunks are pruned automatically.

```bash
uv run python -m nutrion.rag.ingest
```

### Retrieval Benchmark (20-Question Nutrition QA Eval)
Evaluated against 126 ingested nutrition chunks in Supabase (`models/gemini-embedding-001`, 1536 dims):

| Configuration | Questions | Recall@5 | MRR@5 | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| `live_dense` | 20 | 95.00% | 0.9500 | 670.21 |
| `live_hybrid_rrf` | 20 | 95.00% | 0.9500 | 453.83 |

### Plan Compliance Benchmark (ACS / CVS / trust pass rate)
`evals/compliance_cases.json` holds 15 labelled plan cases (allergen, diet, energy-drift, structure, hallucinated calories, declared/computed sodium, CKD stage caps, clinician potassium cap, trusted/untrusted sources). `evals/run_compliance_eval.py` reports the paper's §3.2.4/§4.3 metrics:

```bash
uv run --extra vision python evals/run_compliance_eval.py --repair --verbose
```

| Metric | Value | Cases |
| --- | ---: | ---: |
| ACS (gate agreement) | 100.00% | 15 |
| CVS (high-sodium recall) | 100.00% | 3 |
| Trust pass rate | 100.00% | 2 |
| Mean J(a) | 0.933 | 15 |
| Repair success | 75.00% | 12 |

### Nutrient Audit (Na / K / P ceilings)
Free-text meals carry no numbers, so ceilings are enforced against a computed composition: rule-based ingredient extraction → USDA FDC / local table, cached per meal and re-run after each repair. Coverage is reported per nutrient — a value with no composition data is listed as *skipped*, never treated as zero intake.

```bash
NUTRION_NUTRIENT_AUDIT=1 uv run --extra vision nutrion   # force the audit for any profile
```
The audit also switches on automatically when the profile declares `CKD_Stage` or a kidney-related `Chronic_Disease`. Expect ~15–30 s extra latency per audit pass (one USDA lookup per extracted item).

## Development & Verification

```bash
uv sync --extra dev --extra vision
uv run --extra dev --extra vision ruff check
uv run --extra dev --extra vision pytest -v
```

## Known Limitations

- **Single-image portion estimation**: Monocular Food-101 classification uses a fixed 200 g default because single RGB images lack scale/depth cues.
- **Nutrient audit uses assumed portions**: the plan audit parses meal text with the rule-based extractor and assumes 100 g per unquantified item, so Na/K/P totals are indicative (they can overstate a dish) rather than lab-grade. Treat ceilings as a screening signal, and prefer stated quantities.
- **Potassium/phosphorus caps need clinical input**: KDIGO individualizes these targets, so the engine only enforces them when a clinician supplies `Nutrient_Ceilings`.
- **Local demo persistence**: Without Supabase credentials, accounts, meal logs, and chat sessions live in Streamlit `session_state` and reset when the browser session restarts.
