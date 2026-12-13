"""Headless Streamlit AppTest smoke tests (welcome + authenticated tabs)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_renders_welcome_and_auth_without_errors(monkeypatch):
    monkeypatch.setenv("DISABLE_RAG", "1")
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_PUBLISHABLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()

    assert not at.exception, [e.value for e in at.exception]
    markdown_text = " ".join(m.value for m in at.markdown)
    assert "Welcome to Nutrion" in markdown_text


def test_app_authenticated_tabs_render_cleanly(monkeypatch):
    monkeypatch.setenv("DISABLE_RAG", "1")
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_PUBLISHABLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.session_state["authenticated"] = True
    at.session_state["user_data"] = {
        "id": "demo-user-1",
        "email": "demo@example.com",
        "full_name": "Demo User",
    }
    at.run()

    assert not at.exception, [e.value for e in at.exception]
    headers = " ".join(h.value for h in at.header)
    assert "AI Nutrition Plan" in headers
    assert "Meal Analyzer" in headers
    assert "Nutrition Dashboard" in headers
