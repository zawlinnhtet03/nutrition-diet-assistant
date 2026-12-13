"""Chat session manager supporting PostgreSQL and Streamlit session-state fallback."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import streamlit as st
from sqlalchemy import create_engine, text

from nutrion.config import get_logger, get_settings

logger = get_logger("nutrion.chat_manager")


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ChatManager:
    def __init__(self, database_url: str | None = None):
        settings = get_settings()
        self.database_url = database_url if database_url is not None else settings.database_url
        self.engine = create_engine(self.database_url) if self.database_url else None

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
        if not title or not title.strip():
            title = now.strftime("Chat %Y-%m-%d %H:%M")

        if not self.engine:
            store = self._sessions_store()
            store[session_id] = {
                "user_id": user_id,
                "title": title.strip(),
                "category": category or "General",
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
                        "title": title.strip(),
                        "category": category or "General",
                    },
                )
                conn.commit()
                return session_id
        except Exception as exc:
            logger.exception("Failed to create chat session: %s", exc)
            st.error(f"Failed to create chat session: {exc}")
            return None

    def get_user_chat_sessions(self, user_id: str) -> list[dict[str, Any]]:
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

    def get_chat_history(self, session_id: str, user_id: str | None = None) -> list[dict[str, Any]]:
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
        self, session_id: str, user_id: str, user_message: str, assistant_response: str
    ) -> bool:
        now = _utc_now()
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
