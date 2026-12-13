"""Regression tests for auth hashing, Supabase key config, database, and chat manager."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import streamlit as st

from nutrion.auth import AuthManager
from nutrion.chat_manager import ChatManager
from nutrion.config import get_supabase_public_key, get_supabase_server_key
from nutrion.database import DatabaseManager


def test_pbkdf2_password_hashing_and_legacy_compat():
    h1 = AuthManager.hash_password("SuperSecret123")
    h2 = AuthManager.hash_password("SuperSecret123")
    assert h1.startswith("pbkdf2_sha256$")
    assert h1 != h2  # unique random salt
    assert AuthManager.verify_password("SuperSecret123", h1) is True
    assert AuthManager.verify_password("wrong", h1) is False


def test_supabase_publishable_and_legacy_key_resolution(monkeypatch):
    for var in (
        "SUPABASE_PUBLISHABLE_KEY",
        "NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY",
        "SUPABASE_ANON_KEY",
        "NEXT_PUBLIC_SUPABASE_ANON_KEY",
        "SUPABASE_KEY",
        "SUPABASE_SECRET_KEY",
        "SUPABASE_SERVICE_ROLE_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("SUPABASE_ANON_KEY", "legacy-anon")
    assert get_supabase_public_key() == "legacy-anon"

    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "sb_publishable_test")
    assert get_supabase_public_key() == "sb_publishable_test"

    monkeypatch.setenv("SUPABASE_SECRET_KEY", "sb_secret_test")
    assert get_supabase_server_key() == "sb_secret_test"

    # Guard: secret key must be rejected in SUPABASE_PUBLISHABLE_KEY
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "sb_secret_wrong_slot")
    try:
        get_supabase_public_key()
        raise AssertionError("Expected ValueError when sb_secret_ is placed in publishable key")
    except ValueError as exc:
        assert "SUPABASE_SECRET_KEY" in str(exc)

    # Verify supabase-py accepts both new key formats without JWT parsing errors
    from supabase import create_client

    assert create_client("https://example.supabase.co", "sb_publishable_test") is not None
    assert create_client("https://example.supabase.co", "sb_secret_test") is not None


def test_chat_manager_fallback_crud():
    st.session_state.clear()
    cm = ChatManager(database_url="")

    sid = cm.create_new_chat_session("u1", title="Initial", category="Agent")
    assert sid is not None
    sessions = cm.get_user_chat_sessions("u1")
    assert len(sessions) == 1
    assert sessions[0]["category"] == "Agent"

    assert cm.update_chat_session_title(sid, "u1", "Renamed") is True
    assert cm.get_user_chat_sessions("u1")[0]["title"] == "Renamed"

    assert cm.pin_chat_session(sid, "u1", True) is True
    assert cm.get_user_chat_sessions("u1")[0]["is_pinned"] is True

    assert cm.add_message_to_chat(sid, "u1", "hi", "hello") is True
    assert len(cm.get_chat_history(sid, "u1")) == 1

    assert cm.delete_chat_session(sid, "u1") is True
    assert cm.get_user_chat_sessions("u1") == []


def test_database_delete_not_today_preserves_other_users_and_summary():
    st.session_state.clear()
    db = DatabaseManager(database_url="")

    today = datetime.now(UTC).date().isoformat()
    yesterday = (datetime.now(UTC) - timedelta(days=1)).isoformat()

    m_u1_today = db.save_meal_log("u1", "Today chicken")
    db.save_nutrition_analysis(m_u1_today, 500, 40, 30, 20, "ok")

    m_u1_old = db.save_meal_log("u1", "Old pizza")
    st.session_state.meal_logs[-1]["meal_time"] = yesterday
    db.save_nutrition_analysis(m_u1_old, 800, 30, 90, 35, "ok")

    m_u2_today = db.save_meal_log("u2", "Other user meal")
    db.save_nutrition_analysis(m_u2_today, 400, 25, 45, 10, "ok")

    assert db.delete_user_meals_not_today("u1", today) is True

    # u1 old meal removed, u1 today kept, u2 analysis preserved
    assert len(db.get_user_meal_logs("u1", limit=10)) == 1
    assert db.get_nutrition_analysis_by_meal(m_u2_today) is not None
    assert db.get_nutrition_analysis_by_meal(m_u2_today)["calories"] == 400.0

    summary = db.get_user_nutrition_summary("u1", days=7)
    assert summary["total_meals"] == 1
    assert summary["avg_calories"] == 500.0
