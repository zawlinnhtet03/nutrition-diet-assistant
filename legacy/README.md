# Legacy Modules & Experimental Code

All superseded root modules and experimental voice-assistant prototypes were preserved here via `git mv` so git history and earlier experiments remain intact while the active codebase lives cleanly under `nutrion/`.

| Legacy Path | Replaced By / Status |
| --- | --- |
| `legacy/auth.py` | `nutrion/auth.py` (salted PBKDF2 hashing, Supabase publishable/anon key support, fixed DB/session fallback mismatch) |
| `legacy/database.py` | `nutrion/database.py` (fixed cross-user analysis deletion, real nutrition summary query, UTC-aware timestamps) |
| `legacy/chat_manager.py` | `nutrion/chat_manager.py` (fixed `chat_sessions_all` vs `chat_sessions` key mismatch, category/pin support in fallback) |
| `legacy/utils.py` | `nutrion/nutrition.py` (fixed interleaved `create_nutrition_charts`/`looks_like_meal_text` bug, `KNOWN_FOODS` NameError, protein unit bug, dynamic `FDC_API_KEY`, restored rule-based/local fallback) |
| `legacy/meal.py` | `nutrion/meal_planner.py` (fixed Mistral fine-tune model ID leaked to OpenRouter/Gemini, lazy client init) |
| `legacy/food_vision.py` | `nutrion/vision.py` (lazy PyTorch imports, config-driven `model_weights/` path, `weights_only=True` safe load) |
| `legacy/agents/` | `nutrion/agents/` |
| `legacy/components/` | `nutrion/ui/agent_trace.py` |
| `legacy/services/` | `nutrion/services/` |
| `legacy/ui_pages/` | `nutrion/ui/` (fixed XSS HTML injection, wired session rename UI, version-compatible `stretch_kwargs()`, lazy vision cache) |
| `legacy/rag_src/` | `nutrion/rag/` (removed `sys.path` hacks, updated deprecated LangChain imports, added Supabase publishable/secret key support) |
| `legacy/voice_utils/` | Archived (previously shadowed `utils.py` at repo root) |
| `legacy/assembly_nutrition_assistant.py` | Archived experimental voice assistant |
| `legacy/voice-dev/` | Archived experimental voice tests (note: contained a hardcoded AssemblyAI key — rotate/revoke) |
| `legacy/realtime_voice_assistant/` | Archived experimental standalone voice subproject (contained tracked Windows `.venv` and duplicate Vosk/JSON models) |
| `legacy/vosk-model-small-en-us-0.15/` | Archived duplicate Vosk acoustic model |
| `legacy/models/` | Archived duplicate voice KB JSON files |
| `legacy/test.py`, `legacy/test_food_vision_simple.py` | Replaced by `tests/` pytest suite |
