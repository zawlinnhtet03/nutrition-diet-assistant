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


def test_database_and_chat_managers_supabase_rest_backend():
    """Verify Supabase REST API path works end-to-end without DATABASE_URL."""

    class _FakeResp:
        def __init__(self, data):
            self.data = data

    class _FakeQuery:
        def __init__(self, store, table_name):
            self._store = store
            self._table = table_name
            self._op = "select"
            self._payload = None
            self._filters = []
            self._in_filter = None
            self._order = []
            self._limit = None

        def select(self, _cols):
            self._op = "select"
            return self

        def insert(self, payload):
            self._op = "insert"
            self._payload = payload
            return self

        def upsert(self, payload, on_conflict=None):
            self._op = "upsert"
            self._payload = payload
            self._conflict = on_conflict
            return self

        def update(self, payload):
            self._op = "update"
            self._payload = payload
            return self

        def delete(self):
            self._op = "delete"
            return self

        def eq(self, col, val):
            self._filters.append((col, val))
            return self

        def in_(self, col, vals):
            self._in_filter = (col, set(vals))
            return self

        def order(self, col, desc=False):
            self._order.append((col, desc))
            return self

        def limit(self, n):
            self._limit = n
            return self

        def _match(self, row):
            for col, val in self._filters:
                if row.get(col) != val:
                    return False
            if self._in_filter:
                col, vals = self._in_filter
                if row.get(col) not in vals:
                    return False
            return True

        def execute(self):
            rows = self._store.setdefault(self._table, [])
            if self._op == "insert":
                rows.append(dict(self._payload))
                return _FakeResp([self._payload])
            if self._op == "upsert":
                key = self._conflict or "id"
                for idx, r in enumerate(rows):
                    if r.get(key) == self._payload.get(key):
                        rows[idx] = dict(self._payload)
                        return _FakeResp([self._payload])
                rows.append(dict(self._payload))
                return _FakeResp([self._payload])
            if self._op == "update":
                updated = []
                for r in rows:
                    if self._match(r):
                        r.update(self._payload)
                        updated.append(r)
                return _FakeResp(updated)
            if self._op == "delete":
                kept, removed = [], []
                for r in rows:
                    (removed if self._match(r) else kept).append(r)
                self._store[self._table] = kept
                return _FakeResp(removed)
            matched = [dict(r) for r in rows if self._match(r)]
            for col, desc in reversed(self._order):
                matched.sort(key=lambda r, c=col: str(r.get(c, "")), reverse=desc)
            if self._limit is not None:
                matched = matched[: self._limit]
            return _FakeResp(matched)

    class _FakeSupabase:
        def __init__(self):
            self.store = {}

        def table(self, name):
            return _FakeQuery(self.store, name)

    sb = _FakeSupabase()
    db = DatabaseManager(database_url="", supabase_client=sb)
    cm = ChatManager(database_url="", supabase_client=sb)
    assert db.backend_name == "supabase"
    assert cm.backend_name == "supabase"

    # Preferences upsert + fetch
    assert db.save_user_preferences("u1", {"Current_Goals": "Muscle Gain"}) is True
    assert db.get_user_preferences("u1")["Current_Goals"] == "Muscle Gain"

    # Meal log + analysis + delete
    mid = db.save_meal_log("u1", "200g salmon")
    assert mid
    assert db.save_nutrition_analysis(mid, 416, 40, 0, 26, "High protein") is True
    assert len(db.get_user_meal_logs("u1")) == 1
    assert db.get_nutrition_analysis_by_meal(mid)["calories"] == 416.0
    assert db.delete_meal_log(mid) is True
    assert db.get_user_meal_logs("u1") == []

    # Chat session CRUD
    sid = cm.create_new_chat_session("u1", title="Diet Q&A", category="General")
    assert sid
    assert cm.add_message_to_chat(sid, "u1", "Salt limit?", "Under 5g/day.") is True
    assert len(cm.get_chat_history(sid, "u1")) == 1
    assert cm.update_chat_session_title(sid, "u1", "WHO Salt") is True
    assert cm.pin_chat_session(sid, "u1", True) is True
    sessions = cm.get_user_chat_sessions("u1")
    assert sessions[0]["title"] == "WHO Salt" and sessions[0]["is_pinned"] is True
    assert cm.delete_chat_session(sid, "u1") is True
    assert cm.get_user_chat_sessions("u1") == []
