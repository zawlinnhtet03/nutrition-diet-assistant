"""Chat session manager: Supabase REST API (RLS-native) -> SQLAlchemy -> session-state fallback."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import streamlit as st
from sqlalchemy import create_engine, text
from supabase import Client, create_client

from nutrion.config import get_logger, get_settings

logger = get_logger("nutrion.chat_manager")


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ChatManager:
    def __init__(
        self,
        database_url: str | None = None,
        supabase_client: Client | None = None,
    ):
        settings = get_settings()
        self.supabase: Client | None = supabase_client
        self.database_url = database_url if database_url is not None else settings.database_url
        self.engine = None
        # None = not probed yet; keeps older Supabase schemas working without a migration.
        self._citations_column_ok: bool | None = None

        if (
            self.supabase is None
            and database_url is None
            and settings.supabase_url
            and settings.supabase_public_key
        ):
            try:
                self.supabase = create_client(settings.supabase_url, settings.supabase_public_key)
            except Exception as exc:
                logger.warning("Could not initialize Supabase chat client: %s", exc)
                self.supabase = None

        if self.supabase is None and self.database_url:
            try:
                self.engine = create_engine(self.database_url)
            except Exception as exc:
                logger.warning("SQLAlchemy engine unavailable (%s); using session fallback", exc)
                self.engine = None

    @property
    def backend_name(self) -> str:
        if self.supabase is not None:
            return "supabase"
        if self.engine is not None:
            return "sqlalchemy"
        return "session_state"

    @staticmethod
    def _sessions_store() -> dict[str, dict[str, Any]]:
        if "chat_sessions_all" not in st.session_state:
            st.session_state.chat_sessions_all = {}
        return st.session_state.chat_sessions_all

    def create_new_chat_session(
        self, user_id: str, title: str | None = None, category: str | None = None
    ) -> str | None:
        session_id = str(uuid.uuid4())
        now = _utc_now()
        now_iso = now.isoformat()
        cleaned_title = title.strip() if (title and title.strip()) else now.strftime("Chat %Y-%m-%d %H:%M")
        cat = category or "General"

        if self.supabase is not None:
            try:
                self.supabase.table("chat_sessions").insert(
                    {
                        "id": session_id,
                        "user_id": user_id,
                        "title": cleaned_title,
                        "category": cat,
                        "is_pinned": False,
                        "created_at": now_iso,
                        "updated_at": now_iso,
                    }
                ).execute()
                logger.info("Chat session created | backend=supabase | mode=%s | id=%s", cat, session_id)
                return session_id
            except Exception as exc:
                logger.exception("Failed to create chat session (Supabase): %s", exc)
                st.error(f"Failed to create chat session: {exc}")
                return None

        if not self.engine:
            store = self._sessions_store()
            store[session_id] = {
                "user_id": user_id,
                "title": cleaned_title,
                "category": cat,
                "created_at": now,
                "updated_at": now,
                "is_pinned": False,
                "messages": [],
            }
            return session_id

        try:
            with self.engine.connect() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO chat_sessions (id, user_id, title, category, created_at, updated_at)
                        VALUES (:id, :user_id, :title, :category, NOW(), NOW())
                        """
                    ),
                    {
                        "id": session_id,
                        "user_id": user_id,
                        "title": cleaned_title,
                        "category": cat,
                    },
                )
                conn.commit()
                return session_id
        except Exception as exc:
            logger.exception("Failed to create chat session: %s", exc)
            st.error(f"Failed to create chat session: {exc}")
            return None

    def get_user_chat_sessions(self, user_id: str) -> list[dict[str, Any]]:
        if self.supabase is not None:
            try:
                rows = (
                    self.supabase.table("chat_sessions")
                    .select("id, title, category, created_at, updated_at, is_pinned")
                    .eq("user_id", user_id)
                    .order("is_pinned", desc=True)
                    .order("updated_at", desc=True)
                    .execute()
                    .data
                    or []
                )
                return [
                    {
                        "id": str(r["id"]),
                        "title": r.get("title", "Untitled"),
                        "category": r.get("category") or "General",
                        "created_at": r.get("created_at"),
                        "updated_at": r.get("updated_at"),
                        "is_pinned": bool(r.get("is_pinned", False)),
                    }
                    for r in rows
                ]
            except Exception as exc:
                logger.exception("Failed to load chat sessions (Supabase): %s", exc)
                st.error(f"Failed to load chat sessions: {exc}")
                return []

        if not self.engine:
            store = self._sessions_store()
            sessions = [
                {
                    "id": sid,
                    "title": s["title"],
                    "category": s.get("category") or "General",
                    "created_at": s["created_at"],
                    "updated_at": s["updated_at"],
                    "is_pinned": bool(s.get("is_pinned", False)),
                }
                for sid, s in store.items()
                if s["user_id"] == user_id
            ]
            return sorted(
                sessions,
                key=lambda x: (not x["is_pinned"], -x["updated_at"].timestamp()),
            )

        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    text(
                        """
                        SELECT id, title, category, created_at, updated_at, is_pinned
                        FROM chat_sessions
                        WHERE user_id = :user_id
                        ORDER BY is_pinned DESC, updated_at DESC
                        """
                    ),
                    {"user_id": user_id},
                )
                return [
                    {
                        "id": str(row[0]),
                        "title": row[1],
                        "category": row[2] or "General",
                        "created_at": row[3],
                        "updated_at": row[4],
                        "is_pinned": bool(row[5]),
                    }
                    for row in result
                ]
        except Exception as exc:
            logger.exception("Failed to load chat sessions: %s", exc)
            st.error(f"Failed to load chat sessions: {exc}")
            return []

    def _supports_citations_column(self) -> bool:
        """Probe (once) whether chat_history has a `citations` jsonb column."""
        if self._citations_column_ok is not None:
            return self._citations_column_ok
        if self.supabase is None:
            self._citations_column_ok = False
            return False
        try:
            self.supabase.table("chat_history").select("citations").limit(1).execute()
            self._citations_column_ok = True
            logger.info("Chat citations persistence enabled | column=chat_history.citations")
        except Exception as exc:
            self._citations_column_ok = False
            logger.info(
                "Chat citations persistence disabled (no chat_history.citations column): %s", exc
            )
        return self._citations_column_ok

    def get_chat_history(self, session_id: str, user_id: str | None = None) -> list[dict[str, Any]]:
        if self.supabase is not None:
            try:
                columns = "id, user_message, assistant_response, created_at, feedback"
                if self._supports_citations_column():
                    columns += ", citations"
                query = (
                    self.supabase.table("chat_history")
                    .select(columns)
                    .eq("session_id", session_id)
                )
                if user_id:
                    query = query.eq("user_id", user_id)
                rows = query.order("created_at", desc=False).execute().data or []
                return [
                    {
                        "id": str(r.get("id") or uuid.uuid4()),
                        "user_message": r.get("user_message", ""),
                        "assistant_response": r.get("assistant_response", ""),
                        "created_at": r.get("created_at"),
                        "feedback": r.get("feedback"),
                        "citations": r.get("citations") or [],
                    }
                    for r in rows
                ]
            except Exception as exc:
                logger.exception("Failed to load chat history (Supabase): %s", exc)
                st.error(f"Failed to load chat history: {exc}")
                return []

        if not self.engine:
            session = self._sessions_store().get(session_id)
            if session and (user_id is None or session.get("user_id") == user_id):
                return list(session.get("messages", []))
            return []

        try:
            with self.engine.connect() as conn:
                if user_id:
                    result = conn.execute(
                        text(
                            """
                            SELECT user_message, assistant_response, created_at, feedback
                            FROM chat_history
                            WHERE session_id = :session_id AND user_id = :user_id
                            ORDER BY created_at ASC
                            """
                        ),
                        {"session_id": session_id, "user_id": user_id},
                    )
                else:
                    result = conn.execute(
                        text(
                            """
                            SELECT user_message, assistant_response, created_at, feedback
                            FROM chat_history
                            WHERE session_id = :session_id
                            ORDER BY created_at ASC
                            """
                        ),
                        {"session_id": session_id},
                    )
                return [
                    {
                        "id": str(uuid.uuid4()),
                        "user_message": row[0],
                        "assistant_response": row[1],
                        "created_at": row[2],
                        "feedback": row[3],
                    }
                    for row in result
                ]
        except Exception as exc:
            logger.exception("Failed to load chat history: %s", exc)
            st.error(f"Failed to load chat history: {exc}")
            return []

    def add_message_to_chat(
        self,
        session_id: str,
        user_id: str,
        user_message: str,
        assistant_response: str,
        citations: list[dict[str, Any]] | None = None,
    ) -> bool:
        now = _utc_now()
        now_iso = now.isoformat()

        if self.supabase is not None:
            try:
                payload: dict[str, Any] = {
                    "id": str(uuid.uuid4()),
                    "session_id": session_id,
                    "user_id": user_id,
                    "user_message": user_message,
                    "assistant_response": assistant_response,
                    "created_at": now_iso,
                }
                if citations and self._supports_citations_column():
                    payload["citations"] = citations
                self.supabase.table("chat_history").insert(payload).execute()
                self.supabase.table("chat_sessions").update({"updated_at": now_iso}).eq(
                    "id", session_id
                ).eq("user_id", user_id).execute()
                return True
            except Exception as exc:
                logger.exception("Failed to save message (Supabase): %s", exc)
                st.error(f"Failed to save message: {exc}")
                return False

        if not self.engine:
            session = self._sessions_store().get(session_id)
            if not session or session["user_id"] != user_id:
                return False
            session["messages"].append(
                {
                    "id": str(uuid.uuid4()),
                    "user_message": user_message,
                    "assistant_response": assistant_response,
                    "created_at": now,
                    "feedback": None,
                    "citations": citations or [],
                }
            )
            session["updated_at"] = now
            return True

        try:
            with self.engine.connect() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO chat_history (session_id, user_id, user_message, assistant_response, created_at)
                        VALUES (:session_id, :user_id, :user_message, :assistant_response, NOW())
                        """
                    ),
                    {
                        "session_id": session_id,
                        "user_id": user_id,
                        "user_message": user_message,
                        "assistant_response": assistant_response,
                    },
                )
                conn.commit()
                return True
        except Exception as exc:
            logger.exception("Failed to save message: %s", exc)
            st.error(f"Failed to save message: {exc}")
            return False

    def delete_chat_session(self, session_id: str, user_id: str) -> bool:
        if self.supabase is not None:
            try:
                self.supabase.table("chat_history").delete().eq("session_id", session_id).eq(
                    "user_id", user_id
                ).execute()
                res = (
                    self.supabase.table("chat_sessions")
                    .delete()
                    .eq("id", session_id)
                    .eq("user_id", user_id)
                    .execute()
                )
                return bool(res.data)
            except Exception as exc:
                logger.exception("Failed to delete chat session (Supabase): %s", exc)
                st.error(f"Failed to delete chat session: {exc}")
                return False

        if not self.engine:
            store = self._sessions_store()
            session = store.get(session_id)
            if session and session.get("user_id") == user_id:
                del store[session_id]
                return True
            return False

        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    text("DELETE FROM chat_sessions WHERE id = :session_id AND user_id = :user_id"),
                    {"session_id": session_id, "user_id": user_id},
                )
                conn.commit()
                return result.rowcount > 0
        except Exception as exc:
            logger.exception("Failed to delete chat session: %s", exc)
            st.error(f"Failed to delete chat session: {exc}")
            return False

    def update_chat_session_title(self, session_id: str, user_id: str, new_title: str) -> bool:
        cleaned = (new_title or "").strip()
        if not cleaned:
            return False

        if self.supabase is not None:
            try:
                res = (
                    self.supabase.table("chat_sessions")
                    .update({"title": cleaned, "updated_at": _utc_now().isoformat()})
                    .eq("id", session_id)
                    .eq("user_id", user_id)
                    .execute()
                )
                return bool(res.data)
            except Exception as exc:
                logger.exception("Failed to update chat title (Supabase): %s", exc)
                st.error(f"Failed to update chat title: {exc}")
                return False

        if not self.engine:
            store = self._sessions_store()
            session = store.get(session_id)
            if session and session.get("user_id") == user_id:
                session["title"] = cleaned
                session["updated_at"] = _utc_now()
                return True
            return False

        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    text(
                        """
                        UPDATE chat_sessions
                        SET title = :title, updated_at = NOW()
                        WHERE id = :session_id AND user_id = :user_id
                        """
                    ),
                    {"title": cleaned, "session_id": session_id, "user_id": user_id},
                )
                conn.commit()
                return result.rowcount > 0
        except Exception as exc:
            logger.exception("Failed to update chat title: %s", exc)
            st.error(f"Failed to update chat title: {exc}")
            return False

    def pin_chat_session(self, session_id: str, user_id: str, pin: bool = True) -> bool:
        if self.supabase is not None:
            try:
                res = (
                    self.supabase.table("chat_sessions")
                    .update({"is_pinned": bool(pin), "updated_at": _utc_now().isoformat()})
                    .eq("id", session_id)
                    .eq("user_id", user_id)
                    .execute()
                )
                return bool(res.data)
            except Exception as exc:
                logger.exception("Failed to pin/unpin chat (Supabase): %s", exc)
                st.error(f"Failed to pin/unpin chat: {exc}")
                return False

        if not self.engine:
            store = self._sessions_store()
            session = store.get(session_id)
            if session and session.get("user_id") == user_id:
                session["is_pinned"] = bool(pin)
                session["updated_at"] = _utc_now()
                return True
            return False

        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    text(
                        """
                        UPDATE chat_sessions
                        SET is_pinned = :pin, updated_at = NOW()
                        WHERE id = :session_id AND user_id = :user_id
                        """
                    ),
                    {"pin": pin, "session_id": session_id, "user_id": user_id},
                )
                conn.commit()
                return result.rowcount > 0
        except Exception as exc:
            logger.exception("Failed to pin/unpin chat: %s", exc)
            st.error(f"Failed to pin/unpin chat: {exc}")
            return False
